# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""DFlash2 draft FA3 on Ascend, as a subclass of the stock FA3 backend.

The draft uses the stock FA3 paged layout, cache write and attention call.
DFlash builds metadata for the active batch before FULL replay. The builder
updates that graph's tiling in place so the captured address stays stable.
The parent module imports the ``flash_attn_npu_3`` extension at module
level, and this module chain loads only in workers that select this backend.
The verify side also runs FA3 here: the target's self-attention selects
this backend too and masks tree verification with ``fa3_custom_mask``
instead of the V1 attention path.
"""

import torch
from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.logger import logger
from vllm.v1.kv_cache_interface import AttentionSpec

from vllm_ascend.attention.flash_attention_v3 import (
    AscendFlashAttentionBackend,
    AscendFlashAttentionImpl,
    AscendFlashAttentionMetadata,
    AscendFlashAttentionMetadataBuilder,
    _get_window_size,
)
from vllm_ascend.attention.tree_attention.common_tree import max_decode_width
from vllm_ascend.attention.utils import AscendCommonAttentionMetadata


def build_tree_visibility_mask(common: AscendCommonAttentionMetadata) -> torch.Tensor:
    """Expand the active parent rows into FA3's blocked mask, leaving padding blocked."""
    parents = common.spec_tree_parents
    assert parents is not None
    num_reqs, slots = parents.shape
    width = int(common.seq_lens_cpu_upper_bound[:num_reqs].max())
    mask = torch.ones((common.num_input_tokens, width), dtype=torch.int8, device=parents.device)
    keys = torch.arange(width, device=parents.device)
    offsets = common.query_start_loc_cpu.tolist()
    for req in range(num_reqs):
        start, end = offsets[req : req + 2]
        size = end - start
        past = common.seq_lens[req] - size
        nodes = torch.arange(size, device=parents.device)
        # Non-draft rows have chain parents. Long prefills extend beyond the table.
        if size > slots or size == 1:
            mask[start:end] = keys > past + nodes[:, None]
            continue

        # Double the ancestor distance each round. The root is its own ancestor.
        jump = parents[req, :size].long().clamp_min(0)
        visible = nodes[:, None] == nodes
        for _ in range((size - 1).bit_length()):
            visible = visible | visible.index_select(0, jump)
            jump = jump.index_select(0, jump)
        rows = mask[start:end]
        rows.copy_(keys >= past)
        rows.scatter_(1, (past + nodes).expand(size, -1), (~visible).to(torch.int8))
    return mask


def _is_draft_loader() -> bool:
    """The loader tag distinguishes draft attention from target verification."""
    from vllm.compilation import backends

    return backends.model_tag == "dflash_head"


class AscendTreeDraftFA3AttentionBackend(AscendFlashAttentionBackend):
    """The stock FA3 backend serving the DFlash2 draft and the tree target.

    The platform seam resolves this one class for both models; the loader
    tag picks the pair: the draft keeps its graph-buffer tiling builder,
    the target gets the verify pair that attaches the FA3 custom mask.
    """

    @staticmethod
    def get_impl_cls() -> type[AscendFlashAttentionImpl]:
        return AscendTreeDraftFA3AttentionImpl if _is_draft_loader() else AscendTreeVerifyFA3AttentionImpl

    @staticmethod
    def get_builder_cls() -> type[AscendFlashAttentionMetadataBuilder]:
        return (
            AscendTreeDraftFA3AttentionMetadataBuilder
            if _is_draft_loader()
            else AscendTreeVerifyFA3AttentionMetadataBuilder
        )


class AscendTreeDraftFA3AttentionMetadata(AscendFlashAttentionMetadata):
    """The stock FA3 metadata; the draft adds no fields."""


class AscendTreeDraftFA3AttentionMetadataBuilder(AscendFlashAttentionMetadataBuilder):
    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        speculative = vllm_config.speculative_config
        self.is_speculative = speculative is not None
        self.use_graph_buffers = (
            self.is_speculative
            and vllm_config.compilation_config.cudagraph_mode.decode_mode() == CUDAGraphMode.FULL
            and not speculative.enforce_eager
        )

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: AscendCommonAttentionMetadata,
        fast_build: bool = False,
    ) -> AscendTreeDraftFA3AttentionMetadata:
        common = common_attn_metadata
        num_reqs = common.num_reqs
        # The runner can append zero-length or dummy requests for graph padding.
        # Its CPU offsets identify the active prefix without a device sync.
        # Keep one empty request for dummy forwards: the operator requires B > 0.
        offsets_cpu = common.query_start_loc_cpu[: num_reqs + 1]
        # Draft token counts can include padding; offsets can include
        # dummy requests. Limit the active prefix by both host-side counts.
        query_extent = min(common.num_actual_tokens, int(offsets_cpu[-1]))
        active_reqs = max(1, int(torch.searchsorted(offsets_cpu, query_extent)))
        # The runner owns graph-stable buffers. Device tiling limits reads to
        # active_reqs, so padding rows need neither copying nor sanitizing.
        query_start_loc = common.query_start_loc[: active_reqs + 1]
        seq_lens = common.seq_lens[:active_reqs]
        block_tables = common.block_table_tensor[:active_reqs]
        num_input_tokens = common.num_input_tokens or common.num_actual_tokens
        # Draft query lengths can produce buckets outside capture_sizes, so
        # graph storage follows use_graph_buffers alone (this builder exists
        # only under speculative decoding) and the tiling sizes to the
        # batch's own query bound.
        is_graph_capture_size = self.use_graph_buffers
        max_query_len = common.max_query_len
        if is_graph_capture_size:
            # Distinct input buffers (including draft steps) and token buckets
            # must retain independent tiling storage even for identical specs.
            source_key = (query_start_loc.data_ptr(), seq_lens.data_ptr(), block_tables.data_ptr())
            graph_key = (source_key, num_input_tokens, max_query_len, common.causal)
            # Select the inner spec -> tensor dictionary. The assignment below
            # to scheduler_metadata[spec] also updates scheduler_buffers[graph_key].
            scheduler_metadata = self.scheduler_buffers.setdefault(graph_key, {})
        else:
            scheduler_metadata = {}
        for spec in self.scheduler_specs:
            # Inactive slots must not participate in FlashDecode's min-Q/task
            # count, even when runner buffers include padding.
            tiling = self._compute_tiling(
                spec, active_reqs, query_start_loc, seq_lens, block_tables, max_query_len, common.causal
            )
            if spec in scheduler_metadata:
                buffer = scheduler_metadata[spec]
                if tiling.numel() * tiling.element_size() > buffer.untyped_storage().nbytes():
                    raise RuntimeError("FA3 scheduler metadata exceeds its graph-stable buffer capacity")
                buffer.resize_(tiling.shape).copy_(tiling)
            elif is_graph_capture_size:
                # Scheduler metadata may append per-request tail entries.
                # Reserve that tail once so changing active batch size keeps
                # the address.
                reserve = self.max_num_reqs * common.seq_lens.element_size()
                buffer = tiling.new_empty(tiling.numel() + reserve)
                scheduler_metadata[spec] = buffer[: tiling.numel()].copy_(tiling)
            else:
                scheduler_metadata[spec] = tiling
        return AscendTreeDraftFA3AttentionMetadata(
            num_actual_tokens=common.num_actual_tokens,
            num_input_tokens=num_input_tokens,
            # MegaTree uses the dense, non-PCP draft cache path.
            num_decode_tokens=0,
            query_start_loc=query_start_loc,
            seq_lens=seq_lens,
            block_tables=block_tables,
            slot_mapping=common.slot_mapping[: common.num_actual_tokens],
            max_query_len=max_query_len,
            causal=common.causal,
            scheduler_metadata=scheduler_metadata,
        )

    def _compute_tiling(
        self,
        spec: tuple,
        batch_size: int,
        query_start_loc: torch.Tensor,
        seq_lens: torch.Tensor,
        block_tables: torch.Tensor,
        max_query_len: int,
        causal: bool,
    ) -> torch.Tensor:
        """AICPU tiling for one layer spec; consumes device lengths async."""
        # Load the optional extension only in workers selecting this backend.
        from flash_attn_npu_3 import get_scheduler_metadata

        num_heads, num_kv_heads, head_size, dtype, scale, softcap, sliding_window = spec
        return get_scheduler_metadata(
            batch_size=batch_size,
            max_seqlen_q=max_query_len,
            max_seqlen_k=block_tables.shape[1] * self.block_size,
            num_heads_q=num_heads,
            num_heads_kv=num_kv_heads,
            headdim=head_size,
            cache_seqlens=seq_lens,
            qkv_dtype=dtype,
            cu_seqlens_q=query_start_loc,
            page_size=self.block_size,
            causal=causal,
            window_size=_get_window_size(sliding_window, causal),
            has_softcap=softcap != 0.0,
            num_splits=0,
        )


class AscendTreeDraftFA3AttentionImpl(AscendFlashAttentionImpl):
    """The stock FA3 impl; the draft overrides nothing but the log line.

    The parent owns the AICPU registration warmup, the HND/dense layout
    plumbing and the FA3 call. The draft always runs the dense layout.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        logger.info_once("Using Ascend FA3 for the MegaTree draft.", scope="process")


class AscendTreeVerifyFA3AttentionMetadataBuilder(AscendFlashAttentionMetadataBuilder):
    """Build a final blocked mask only for target batches that verify a tree."""

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        # Target FA3 verifies the root and the full tree, not just the draft query.
        self.capture_query_len = max_decode_width(vllm_config)
        rows = min(self.max_num_reqs * self.capture_query_len, vllm_config.scheduler_config.max_num_batched_tokens)
        self._mask_shape = (rows, vllm_config.model_config.max_model_len)
        self._verify_mask: torch.Tensor | None = None

    def build_for_cudagraph_capture(self, common_attn_metadata):
        # Dummy batches carry no drafts. Capture the masked FA3 call with a
        # fixed address and KV stride shared by all verification buckets.
        if common_attn_metadata.max_query_len == self.capture_query_len:
            if self._verify_mask is None:
                self._verify_mask = torch.ones(self._mask_shape, dtype=torch.int8, device=self.device)
            metadata = super().build_for_cudagraph_capture(common_attn_metadata.replace(causal=False))
            metadata.fa3_tree_mask = self._verify_mask[: metadata.num_input_tokens]
            return metadata
        return super().build_for_cudagraph_capture(common_attn_metadata)

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        if common_attn_metadata.spec_tree_parents is None:
            return super().build(common_prefix_len, common_attn_metadata, fast_build)
        mask = build_tree_visibility_mask(common_attn_metadata)
        metadata = super().build(common_prefix_len, common_attn_metadata.replace(causal=False), fast_build)
        # Mixed eager prefills may exceed the decode capacity. Keep their
        # temporary mask separate from the storage retained by the graph.
        if self._verify_mask is not None and mask.size(0) <= self._mask_shape[0]:
            self._verify_mask[: mask.size(0), : mask.size(1)].copy_(mask)
            mask = self._verify_mask
        metadata.fa3_tree_mask = mask[: metadata.num_input_tokens]
        return metadata


class AscendTreeVerifyFA3AttentionImpl(AscendFlashAttentionImpl):
    """The stock FA3 impl; verification wraps the call in the tree mask.

    Masked steps carry ``fa3_tree_mask`` on the metadata with causality
    cleared, so the stock call already passes ``causal=False`` and no
    window; this override only enters the ``fa3_custom_mask`` context
    around it. Everything else (KV write, HND view, tiling) is the
    parent's.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        logger.info_once("Using Ascend FA3 with the tree custom mask for the MegaTree target.", scope="process")

    def forward(
        self,
        layer,
        query: torch.Tensor,
        key: torch.Tensor | None,
        value: torch.Tensor | None,
        kv_cache: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        attn_metadata: AscendFlashAttentionMetadata | None,
        output: torch.Tensor | None = None,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        tree_mask = getattr(attn_metadata, "fa3_tree_mask", None) if attn_metadata is not None else None
        if tree_mask is None:
            return super().forward(
                layer, query, key, value, kv_cache, attn_metadata, output, output_scale, output_block_scale
            )
        # Loaded lazily: only workers that selected this backend import it.
        from flash_attn_npu_3.custom_mask import fa3_custom_mask

        with fa3_custom_mask(tree_mask):
            return super().forward(
                layer, query, key, value, kv_cache, attn_metadata, output, output_scale, output_block_scale
            )
