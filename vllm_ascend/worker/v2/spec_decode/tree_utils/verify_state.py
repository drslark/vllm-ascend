# SPDX-License-Identifier: Apache-2.0
"""Shared preparation for FA3 and recurrent verification."""

import numpy as np
import torch
from vllm.model_executor.layers.mamba.abstract import MambaBase

from .commit import AscendKeyValueCommit, AscendMambaCommit
from .tree import AscendTreeState


class AscendTreeVerifyMixin:
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.tree = AscendTreeState(
            self.vllm_config, self.num_accepted_tokens_gpu.device, self.vllm_config.num_speculative_tokens + 1
        )
        self.kv_commit = None
        self.draft_names = set()
        self._tree_batch = None
        for layer in self.vllm_config.compilation_config.static_forward_context.values():
            if isinstance(layer, MambaBase):
                layer.tree_state = self.tree

    def add_request(self, req_index, new_req_data):
        super().add_request(req_index, new_req_data)
        self.tree.history[req_index].copy_(self.tree.initial)

    def record_tree_step(self, batch, prefill, num_reqs, num_tokens, capture, slots, kv_config):
        counts = np.diff(batch.query_start_loc_np[: num_reqs + 1]).astype(np.int32) - 1
        if capture or batch.is_dummy:
            counts[counts != self.tree.slots - 1] = -1
        else:
            self._tree_batch = batch if batch.num_draft_tokens else None
            counts[: batch.num_reqs][prefill] = -1
            # Root-only batches bypass rejection sampling and have no KV rows to move.
            self.tree.slot_mappings = slots if batch.num_draft_tokens else None
            if self.kv_commit is None and batch.num_draft_tokens:
                self.kv_commit = AscendKeyValueCommit(self.vllm_config, kv_config, self.draft_names)
        self.tree.prepare_step(batch, counts, num_tokens)
        return torch.from_numpy(counts)

    def bind_tree_parents(self, parents):
        self.spec_tree_parents = parents

    def commit_tree_step(self, input_batch, num_sampled):
        idx_mapping = input_batch.idx_mapping
        query_start_loc = input_batch.query_start_loc
        path = input_batch.spec_tree_path
        if path is None:
            return
        slots = self.tree.slot_mappings
        if slots is None:
            # The sampler path still belongs to the previous batch. Convolution
            # has already shifted the history and written the root in place.
            self.tree.history[idx_mapping] = self.tree.initial
            self._tree_batch = None
            return
        path = path[: idx_mapping.shape[0]]
        self.kv_commit.commit(query_start_loc, path, slots)
        AscendMambaCommit.commit(self.tree, idx_mapping, path, num_sampled)
        self._tree_batch = None
