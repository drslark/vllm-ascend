# SPDX-License-Identifier: Apache-2.0
"""Commit the accepted path before the draft model consumes target outputs."""

import torch
from vllm.triton_utils import tl, triton
from vllm.v1.kv_cache_interface import MambaSpec

from vllm_ascend.core.kv_cache_compat import CircularBufferSpec, get_group_layout


def _group_is_linear_token_cache(group) -> bool:
    """Only ordinary token caches participate in slot relocation."""
    if any("state_cache" in name for name in group.layer_names):
        return False
    spec = get_group_layout(group)
    if isinstance(spec, (CircularBufferSpec, MambaSpec)) or getattr(spec, "cache_role", None):
        return False
    inner = getattr(spec, "kv_cache_specs", None)
    for item in inner.values() if inner else [spec]:
        if isinstance(item, (CircularBufferSpec, MambaSpec)) or getattr(item, "cache_role", None):
            return False
        ratio = getattr(item, "tokens_per_state", 1)
        if ratio is not None and ratio > 1:
            return False
    return True


def iter_unique_kv_cache_tensors(kv_cache) -> list[torch.Tensor]:
    """Yield slot-major K/V tensors from a layer ``kv_cache`` binding."""
    if kv_cache is None:
        return []
    if isinstance(kv_cache, (tuple, list)):
        out: list[torch.Tensor] = []
        for item in kv_cache:
            if isinstance(item, torch.Tensor) and item.ndim >= 2:
                out.append(item)
            elif isinstance(item, (tuple, list)):
                out.extend(iter_unique_kv_cache_tensors(item))
        return out
    if isinstance(kv_cache, torch.Tensor) and kv_cache.ndim >= 2:
        if kv_cache.shape[0] == 2 and kv_cache.ndim >= 3:
            return [kv_cache[0], kv_cache[1]]
        return [kv_cache]
    return []


@triton.jit
def _commit_rows(
    cache, slots, starts, path, page_stride, block_size, row_stride, width: tl.constexpr, tile: tl.constexpr
):
    row = tl.program_id(0)
    lane = tl.program_id(1) * tile + tl.arange(0, tile)
    start = tl.load(starts + row)
    # Parent ids increase along a path. Moving in ascending depth never
    # overwrites the source of a later move within this tile.
    for depth in range(1, width):
        node = tl.load(path + row * width + depth)
        if node > depth:
            src = tl.load(slots + start + node).to(tl.int64)
            dst = tl.load(slots + start + depth).to(tl.int64)
            valid = (lane < row_stride) & (src >= 0) & (dst >= 0)
            x = tl.load(cache + src // block_size * page_stride + src % block_size * row_stride + lane, valid, other=0)
            tl.store(cache + dst // block_size * page_stride + dst % block_size * row_stride + lane, x, valid)


class AscendKeyValueCommit:
    def __init__(self, config, kv_config, draft_names):
        ctx = config.compilation_config.static_forward_context
        self.layers = {}
        for i, group in enumerate(kv_config.kv_cache_groups):
            if _group_is_linear_token_cache(group):
                for name in group.layer_names:
                    if name in draft_names:
                        continue
                    for cache in iter_unique_kv_cache_tensors(ctx[name].kv_cache):
                        if not cache[0, 0].is_contiguous() or cache.stride(1) != cache[0, 0].numel():
                            raise ValueError("MegaTree needs contiguous FA3 cache rows")
                        self.layers[cache.data_ptr()] = (i, cache)

    def commit(self, batch, slots):
        path = batch.spec_tree_path
        for group, cache in self.layers.values():
            _commit_rows[(batch.num_reqs, triton.cdiv(cache.stride(1), 256))](
                cache,
                slots[group],
                batch.query_start_loc,
                path,
                cache.stride(0),
                cache.shape[1],
                cache.stride(1),
                path.shape[1],
                256,
            )


class AscendMambaCommit:
    @staticmethod
    def commit(tree, batch, counts):
        # A root-only decode must still advance the previous committed history.
        n = batch.num_reqs
        taps = tree.width - 1
        path = batch.spec_tree_path
        if path is None:
            path = counts.new_zeros((n, 1))
        depth = counts[:n, None] - taps + tree.initial
        nodes = path.gather(1, depth.clamp_min(0).long())
        # The root follows the width-2 surviving prefix columns.
        history = taps - 1 + torch.where(depth >= 0, nodes, depth)
        prefill = torch.from_numpy(batch.is_prefilling_np[:n]).to(history.device, non_blocking=True)
        tree.history[batch.idx_mapping[:n]] = torch.where(
            prefill[:, None] | (counts[:n, None] == 0), tree.initial, history
        ).int()


def compact_draft_inputs(batch, hidden, aux):
    """Gather accepted target rows in path order, leaving prefill untouched."""
    path = batch.spec_tree_path
    tokens = torch.arange(batch.num_tokens, device=path.device)
    starts = batch.query_start_loc[: batch.num_reqs + 1]
    rows = torch.bucketize(tokens, starts[1:].long(), right=True)
    depth = tokens - starts[rows]
    node = path[rows, depth.clamp_max(path.shape[1] - 1)]
    source = torch.where((depth < path.shape[1]) & (node > 0), starts[rows] + node, tokens)
    for tensor in [hidden, *(aux or [])]:
        if tensor is not None:
            tensor[: batch.num_tokens].copy_(tensor.index_select(0, source))
    positions = batch.positions
    positions[: batch.num_tokens].copy_(positions.index_select(0, source))
