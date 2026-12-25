# SPDX-License-Identifier: Apache-2.0
from vllm_ascend.worker.v2.spec_decode.tree_utils.verify_state import AscendTreeVerifyMixin

from .mamba_hybrid import AscendMambaHybridModelState


class AscendTreeMambaHybridModelState(AscendTreeVerifyMixin, AscendMambaHybridModelState):
    """Qwen hybrid verification shares one tree across attention groups."""
