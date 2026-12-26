# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm_ascend.worker.v2.spec_decode.dflash.speculator import AscendDFlashSpeculator
from vllm_ascend.worker.v2.spec_decode.tree.runtime import MegaTreeSpeculatorMixin


class AscendDFlash2TreeSpeculator(MegaTreeSpeculatorMixin, AscendDFlashSpeculator):
    """Run DFlash2 with the MegaTree builder and vLLM tree hooks."""

    _speculator_name = "DFlash2Tree"
