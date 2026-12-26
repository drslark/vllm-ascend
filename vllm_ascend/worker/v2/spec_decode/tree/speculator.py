# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Any

import torch
from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import DFlash2Speculator

from vllm_ascend.attention.tree_attention.common_tree import get_tree_spec_config
from vllm_ascend.worker.v2.spec_decode.dflash.speculator import AscendDFlashSpeculator
from vllm_ascend.worker.v2.spec_decode.tree.builder import DFlash2MegaTreeBuilder


class AscendDFlash2TreeSpeculator(DFlash2Speculator, AscendDFlashSpeculator):
    """DFlash2 with only the MegaTree-specific builder and state hooks."""

    _speculator_name = "DFlash2Tree"

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        super().__init__(vllm_config, device)
        if self.use_local_argmax_reduction:
            raise ValueError("MegaTree requires use_local_argmax_reduction=False")

        tree_cfg = get_tree_spec_config(vllm_config)
        assert tree_cfg is not None
        self.candidate_size = tree_cfg.candidate_size
        budget = tree_cfg.budget or self.num_speculative_steps
        if budget != self.num_speculative_steps:
            self.draft_tokens = self.draft_tokens.new_zeros((self.max_num_reqs, budget))

        self._draft_hidden_buf = torch.empty(
            self.max_num_reqs * self.num_query_per_req,
            self.hidden_size,
            dtype=self.dtype,
            device=device,
        )
        self._parents = torch.full(
            (self.max_num_reqs, budget + 1), -1, dtype=torch.int32, device=device
        )
        self.spec_tree_parents = torch.arange(
            -1, budget, dtype=torch.int32, device=device
        ).repeat(self.max_num_reqs, 1)

    def load_model(self, target_model: torch.nn.Module) -> None:
        super().load_model(target_model)
        self.tree_builder = DFlash2MegaTreeBuilder(self.model)

    def set_attn(self, model_state, *args: Any, **kwargs: Any) -> None:
        super().set_attn(model_state, *args, **kwargs)
        self.model_state = model_state
        if hasattr(model_state, "bind_tree_parents"):
            model_state.bind_tree_parents(self.spec_tree_parents)

    def propose(self, input_batch: InputBatch, *args: Any, **kwargs: Any) -> torch.Tensor:
        tokens = super().propose(input_batch, *args, **kwargs)
        # Keep this adapter positional-compatible with the pinned vLLM call.
        dummy_run = bool(kwargs.get("dummy_run", args[11] if len(args) > 11 else False))
        num_speculative_tokens = kwargs.get(
            "num_speculative_tokens", args[15] if len(args) > 15 else None
        )
        if not dummy_run and num_speculative_tokens != 0:
            self.spec_tree_parents[input_batch.idx_mapping] = self._parents[: input_batch.num_reqs]
        return tokens

    def commit_spec_tree(self, input_batch: InputBatch, num_sampled: torch.Tensor) -> None:
        self.model_state.commit_tree_step(input_batch, num_sampled)

    def _generate_draft(
        self,
        num_reqs: int,
        num_tokens_padded: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
    ) -> None:
        hidden = self._run_model(
            num_tokens_padded,
            attn_metadata,
            slot_mappings,
            num_tokens_across_dp,
            cudagraph_runtime_mode,
        )
        num_sample = num_reqs * self.num_speculative_steps
        draft_hidden = hidden[self.sample_indices[:num_sample]]
        candidate_ids, unary_logits = self.model.compute_candidates(
            draft_hidden, top_k=self.candidate_size
        )
        lattice_shape = (num_reqs, self.num_speculative_steps, self.candidate_size)
        query_ids = self.input_buffers.input_ids[: num_reqs * self.num_query_per_req]
        root_token_ids = query_ids.view(num_reqs, self.num_query_per_req)[:, 0]
        self.tree_builder.build(
            candidate_ids.view(lattice_shape),
            unary_logits.view(lattice_shape),
            draft_hidden.view(num_reqs, self.num_speculative_steps, -1),
            root_token_ids,
            self.draft_tokens[:num_reqs],
            self._parents[:num_reqs],
        )
