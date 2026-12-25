# SPDX-License-Identifier: Apache-2.0
"""Shared preparation for FA3 and recurrent verification."""

import numpy as np
import torch
from vllm.model_executor.layers.mamba.abstract import MambaBase

from vllm_ascend.attention.tree_attention.common_tree import TreeShape

from .commit import AscendKeyValueCommit, AscendMambaCommit
from .tree import AscendTreeState


class AscendTreeVerifyMixin:
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        shape = TreeShape.from_config(self.vllm_config)
        self.tree = AscendTreeState(
            self.vllm_config, self.num_accepted_tokens_gpu.device, shape.target_verification_width
        )
        self.kv_commit = None
        self.draft_names = set()
        for layer in self.vllm_config.compilation_config.static_forward_context.values():
            if isinstance(layer, MambaBase):
                layer.tree_state = self.tree

    def add_request(self, req_index, new_req_data):
        super().add_request(req_index, new_req_data)
        self.tree.history[req_index].copy_(self.tree.initial)

    def record_tree_step(self, batch, prefill, num_reqs, num_tokens, capture, slots, kv_config):
        self.spec_tree.apply(batch, capture or batch.is_dummy)
        counts = np.diff(batch.query_start_loc_np[: num_reqs + 1]).astype(np.int32) - 1
        if capture or batch.is_dummy:
            counts[counts != self.tree.slots - 1] = -1
        else:
            counts[: batch.num_reqs][prefill] = -1
            self.tree.slot_mappings = slots
            if self.kv_commit is None and batch.num_draft_tokens:
                self.kv_commit = AscendKeyValueCommit(self.vllm_config, kv_config, self.draft_names)
        self.tree.prepare_step(batch, counts, num_tokens)
        return torch.from_numpy(counts)

    def commit_tree_step(self, batch, num_sampled):
        if batch.spec_tree_path is not None:
            self.kv_commit.commit(batch, self.tree.slot_mappings)
        AscendMambaCommit.commit(self.tree, batch, num_sampled)
