# SPDX-License-Identifier: Apache-2.0
"""Per-request parents, batch-ordered inputs and graph-stable hybrid verification buffers."""

import numpy as np
import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _apply_parents(src, dst, mapping, qsl, cu, positions, slots: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0)
    node = tl.arange(0, block)
    count = tl.load(cu + row + 1) - tl.load(cu + row)
    end = tl.load(qsl + row + 1)
    req = tl.load(mapping + row)
    parent = tl.load(src + req * slots + node, node < slots, other=-1)
    valid = (node > 0) & (node < count) & (node < slots)
    parent = tl.where(valid & (parent >= 0) & (parent < node), parent, node - 1)
    tl.store(dst + row * slots + node, parent, node < slots)
    # Walk the parent chain in registers. Parents must precede their children.
    cur = tl.where(valid, node, 0)
    depth = tl.zeros((block,), tl.int32)
    for _ in tl.range(0, count - 1):
        depth += (cur > 0).to(tl.int32)
        cur = tl.maximum(tl.gather(parent, cur, 0), 0)
    pos = positions + end - count + node
    tl.store(pos, tl.load(pos, valid, other=0) + depth - node, valid)


# TODO(vllm-project/vllm#71940): Delete this adapter and _apply_parents once upstream
# SpecTreeInputs.apply supports the pinned Triton Ascend runtime.
class AscendSpecTreeInputs:
    def __init__(self, parents_by_req, input_buffers):
        self.parents_by_req = parents_by_req
        rows, slots = parents_by_req.shape
        self.chain = torch.arange(-1, slots - 1, dtype=torch.int32, device=parents_by_req.device).repeat(rows, 1)
        self.parents = self.chain.clone()
        input_buffers.spec_tree_chain = self.chain

    def apply(self, input_batch, dummy_run):
        """Called only after linear positions have been consumed by slot mapping."""
        n = input_batch.num_reqs
        if dummy_run or not input_batch.num_draft_tokens:
            input_batch.spec_tree_parents = self.chain[: input_batch.num_reqs_after_padding]
            return
        slots = self.parents.shape[1]
        _apply_parents[(n,)](
            self.parents_by_req,
            self.parents,
            input_batch.idx_mapping,
            input_batch.query_start_loc,
            input_batch.cu_num_logits,
            input_batch.positions,
            slots,
            triton.next_power_of_2(slots),
        )
        padded = input_batch.num_reqs_after_padding
        if padded > n:
            self.parents[n:padded].copy_(self.chain[n:padded])
        input_batch.spec_tree_parents = self.parents[:padded]


@triton.jit
def _prepare_step_kernel(
    parents,
    mapping,
    qsl,
    lengths,
    packed,
    history,
    columns,
    windows,
    prefix,
    mask,
    mask_width,
    slots: tl.constexpr,
    width: tl.constexpr,
    write_mask: tl.constexpr,
    block: tl.constexpr,
):
    """One program per query. Negative packed row denotes a causal prefill."""
    row = tl.program_id(0)
    node = tl.program_id(1)
    start = tl.load(qsl + row)
    size = tl.load(qsl + row + 1) - start
    if node >= size:
        return
    past = tl.load(lengths + row) - size
    group = tl.load(packed + row * 2)
    offset = tl.load(packed + row * 2 + 1)
    source = parents + row * slots
    if group >= 0:
        req = tl.maximum(0, tl.load(mapping + row))
        prior = history + req * (width - 1)
        if node == 0:
            for h in tl.static_range(width - 1):
                tl.store(prefix + group * (width - 1) + h, tl.load(prior + h))
        parent = tl.load(source + node)
        root = tl.maximum(tl.load(prior + width - 2) - (width - 2), 0)
        tl.store(columns + group * slots + node, tl.where(node == 0, root, parent))
        # Negative taps name committed history, nonnegative taps name packed activations.
        ancestor = node
        for dist in tl.static_range(width):
            tl.store(
                windows + (offset + node) * width + width - 1 - dist,
                tl.where(ancestor >= 0, offset + ancestor, ancestor),
            )
            ancestor = tl.where(ancestor >= 0, tl.load(source + tl.maximum(ancestor, 0)), ancestor - 1)
    if write_mask:
        out = mask + (start + node).to(tl.int64) * mask_width
        for chunk in tl.range(0, tl.cdiv(mask_width, block)):
            k = chunk * block + tl.arange(0, block)
            # Linear rows use a causal mask. For tree rows enable only the root path.
            blocked = k > past + tl.where(group < 0, node, 0)
            tl.store(out + k, blocked.to(tl.int8), k < mask_width)
        if group >= 0:
            cur = node
            while cur > 0:
                tl.store(out + past + cur, 0, mask=(past + cur >= 0) & (past + cur < mask_width))
                cur = tl.load(source + cur)


def packed_rows(counts):
    """Map batch order to the stable partition of decode rows used by GDN."""
    decode = counts >= 0
    rows = np.where(decode, np.cumsum(decode) - 1, -1)
    sizes = np.where(decode, counts + 1, 0)
    return np.stack((rows, np.cumsum(sizes) - sizes), axis=1).astype(np.int32)


class AscendTreeState:
    def __init__(self, config, device, slots):
        scheduler = config.scheduler_config
        n = scheduler.max_num_seqs
        self.slots = slots
        width = config.model_config.hf_text_config.linear_conv_kernel_dim
        self.width = width
        cap = min(scheduler.max_num_batched_tokens, n * slots)
        stride = (config.model_config.max_model_len + 127) // 128 * 128
        self.mask = torch.empty((cap, stride), dtype=torch.int8, device=device)
        self.columns = torch.zeros((n, slots), dtype=torch.int32, device=device)
        self.windows = torch.zeros((cap, width), dtype=torch.int32, device=device)
        self.prefix = torch.zeros((n, width - 1), dtype=torch.int32, device=device)
        self.history = torch.arange(width - 1, dtype=torch.int32, device=device).repeat(n, 1)
        self.initial = self.history[0].clone()
        self.active_mask = None

    def prepare_step(self, batch, counts, num_tokens):
        n = batch.num_reqs
        self.active_mask = None
        counts = counts[:n]
        if not n or not np.any(counts >= 0):
            return
        packed = torch.from_numpy(packed_rows(counts)).to(self.columns.device, non_blocking=True)
        masked = np.any(counts > 0)
        mask = self.mask
        if masked and num_tokens > mask.shape[0]:
            # Mixed prefill can exceed the largest uniform decode graph.
            limit = (int(batch.seq_lens_np.max()) + 127) // 128 * 128
            mask = mask.new_empty((num_tokens, min(limit, mask.shape[1])))
        if masked:
            self.active_mask = mask[:num_tokens]
            self.active_mask[int(batch.query_start_loc_np[n]) :].fill_(1)
        _prepare_step_kernel[(n, int(np.diff(batch.query_start_loc_np[: n + 1]).max()))](
            batch.spec_tree_parents,
            batch.idx_mapping,
            batch.query_start_loc,
            batch.seq_lens,
            packed,
            self.history,
            self.columns,
            self.windows,
            self.prefix,
            mask,
            mask.shape[1],
            self.slots,
            self.width,
            bool(masked),
            256,
        )
