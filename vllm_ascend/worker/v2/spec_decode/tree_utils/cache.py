# SPDX-License-Identifier: Apache-2.0
import math
from dataclasses import replace
from typing import TYPE_CHECKING

from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.utils.torch_utils import get_dtype_size

from vllm_ascend.utils import get_mamba_cache_mode, vllm_version_is

if not vllm_version_is("0.35.0"):
    from vllm.model_executor.layers.mamba.mamba_utils import ConvComponentSpec

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import MambaSpec


_TREE_KERNEL_BLOCK_SIZE = 128


def tree_state_slot_count(vllm_config) -> int | None:
    """Number of GDN state slots needed per request.

    Returns ``None`` when no draft tree is active, i.e. the caller must keep the
    linear-chain layout. Tree verification stores one recurrent snapshot per
    node, so its page table has one root slot plus the non-root node budget.
    """
    from vllm_ascend.attention.tree_attention.common_tree import TreeShape

    shape = TreeShape.from_config(vllm_config)
    if shape is None:
        return None
    if get_mamba_cache_mode(vllm_config.cache_config) == "align":
        # The align pre-copy kernel migrates the running state page and shifts
        # its short-conv window by ``num_accepted_tokens - 1``. A draft tree
        # cannot express that: the cursor is a node id and a node's window is
        # its own root-to-node chain instead of the previous batch entry, so the
        # shifted window would silently corrupt the conv history. The recurrent
        # state does not care: every node keeps its own page.
        raise NotImplementedError(
            "tree_spec_config is not supported with mamba_cache_mode='align' "
            "yet; the align pre-copy shift of the short-conv state has no "
            "draft-tree equivalent. Disable prefix caching or omit tree_spec_config."
        )
    return shape.target_verification_width


def validate_tree_state_slots(slots: int, mamba_type) -> None:
    """Reject draft trees that the current state path cannot serve yet.

    Triton verification accepts the whole tree in one call; the slot count is
    bounded by allocated state memory rather than a kernel token limit.
    """
    from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum

    if slots < 1:
        raise ValueError(f"a draft tree verifies at least one token per request, got slots={slots}.")
    if mamba_type is not MambaAttentionBackendEnum.GDN_ATTN:
        raise NotImplementedError(
            f"tree_spec_config is enabled but mamba_type={mamba_type} does not "
            "support draft-tree state rollback yet; only GDN_ATTN (Qwen GDN) is "
            "wired up. Disable tree_spec_config for this model."
        )


def tree_conv_width(
    mamba_type,
    conv_state_shape: tuple[int, ...],
    num_spec: int,
) -> int | None:
    """Short-conv kernel width behind a GDN conv-state shape.

    The conv state is ``(width - 1 + num_spec) x conv_dim`` and the conv
    dimension (``2 * key_dim + value_dim``) is orders of magnitude larger than
    the state length, so the smaller side of the 2-D state shape is the length
    to undo the speculation width on. Returns ``None`` for layers without a
    short conv (Mamba2, KDA) or an unexpected shape.
    """
    from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum

    if mamba_type is not MambaAttentionBackendEnum.GDN_ATTN:
        return None
    if len(conv_state_shape) != 2:
        return None
    width = min(conv_state_shape) - num_spec + 1
    if width < 2:
        raise ValueError(
            f"cannot recover the short-conv width from the state shape "
            f"{tuple(conv_state_shape)} with num_speculative_tokens={num_spec}."
        )
    return width


def _align_tree_mamba_page_size(page_size: int, spec: "MambaSpec", vllm_config: "VllmConfig") -> int:
    """Round a tree-expanded GDN page to the attention kernel block stride.

    The Ascend CUSTOM attention path uses 128-token kernel blocks. The
    scheduler block may contain several such kernel blocks (for Qwen3.8 it is
    896 tokens, i.e. seven blocks), and the combined Attention view divides
    every padded page by that count. Tree-only GDN columns are appended after
    the platform has selected the scheduler block, so round the expanded page
    here before it is shared with the Attention cache.
    """
    scheduler_block_size = getattr(getattr(vllm_config, "cache_config", None), "block_size", None)
    if not isinstance(scheduler_block_size, int) or scheduler_block_size <= 0:
        scheduler_block_size = _TREE_KERNEL_BLOCK_SIZE
    num_kernel_blocks = max(1, scheduler_block_size // _TREE_KERNEL_BLOCK_SIZE)
    alignment_bytes = math.lcm(num_kernel_blocks * get_dtype_size(spec.dtypes[0]), 4)
    return math.ceil(page_size / alignment_bytes) * alignment_bytes


def widen_mamba_spec_for_tree(spec: "MambaSpec", vllm_config: "VllmConfig", slots: int) -> "MambaSpec":
    """Widen the convolution state layout for tree verification."""
    validate_tree_state_slots(slots, spec.mamba_type)
    num_spec = vllm_config.speculative_config.num_speculative_tokens
    conv_shape = tuple(spec.shapes[0])
    width = tree_conv_width(spec.mamba_type, conv_shape, num_spec)
    extra_columns = slots - num_spec
    if width is None or extra_columns <= 0:
        return spec
    conv_dim = max(conv_shape)
    expected_columns = width - 1 + slots
    conv_shape = (conv_dim, expected_columns) if is_conv_state_dim_first() else (expected_columns, conv_dim)
    expanded = replace(spec, shapes=(conv_shape, *spec.shapes[1:]), page_size_padded=None)
    if not vllm_version_is("0.35.0"):
        # Native vLLM sizes the page from its named components instead of shapes.
        expanded = replace(
            expanded,
            component_specs=tuple(
                (name, replace(component, state_len=expected_columns))
                if isinstance(component, ConvComponentSpec)
                else (name, component)
                for name, component in expanded.component_specs
            ),
        )
    # New conv columns can occupy padding already reserved for shared attention
    # pages. Charge only the bytes beyond that floor, then align the block stride.
    page_size = max(spec.page_size_bytes, expanded.page_size_bytes)
    return replace(expanded, page_size_padded=_align_tree_mamba_page_size(page_size, expanded, vllm_config))


def maybe_widen_mamba_spec(spec, configs, layer_name, vllm_config):
    tree_slots = tree_state_slot_count(vllm_config)
    if tree_slots is None:
        return spec
    tree_blocks = tree_slots - 1
    if vllm_version_is("0.34.0"):
        from vllm_ascend.core.kv_cache_compat import LegacyMambaSpec

        assert isinstance(spec, LegacyMambaSpec)
        if spec.num_speculative_blocks != tree_blocks:
            spec = replace(spec, num_speculative_blocks=tree_blocks)
    else:
        from vllm.v1.core.single_type_kv_cache_manager import MambaManager

        layer_config = configs[layer_name]
        manager = layer_config.manager_config
        params = manager.params
        assert isinstance(params, MambaManager.Params)
        if params.num_speculative_blocks != tree_blocks:
            configs[layer_name] = replace(
                layer_config,
                manager_config=manager.replace_params(num_speculative_blocks=tree_blocks),
            )
    return widen_mamba_spec_for_tree(spec, vllm_config, tree_slots)
