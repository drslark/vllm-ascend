# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import numpy as np
import torch

from vllm_ascend.worker.v2.spec_decode.tree_utils.commit import AscendMambaCommit, compact_draft_inputs
from vllm_ascend.worker.v2.spec_decode.tree_utils.tree import packed_rows


def test_qwen3_5_tree_model_state_selection(monkeypatch):
    from vllm_ascend.worker.v2 import model_states
    from vllm_ascend.worker.v2.model_states.mamba_hybrid import AscendMambaHybridModelState
    from vllm_ascend.worker.v2.model_states.qwen3_5 import AscendQwen3_5ModelState
    from vllm_ascend.worker.v2.spec_decode.tree_utils.verify_state import AscendTreeVerifyMixin

    config = SimpleNamespace(
        model_config=SimpleNamespace(is_hybrid=True, architectures=["Qwen3_5ForConditionalGeneration"]),
        additional_config={"tree_spec_config": {}},
    )
    monkeypatch.setattr(
        model_states, "get_current_hardware_profile", lambda: SimpleNamespace(supports=lambda cap: True)
    )
    monkeypatch.setattr(model_states, "_has_encoder_only_layers", lambda cfg: False)
    model = torch.nn.Identity()
    assert model_states._resolve_ascend_model_state_cls(config, model) is AscendQwen3_5ModelState
    assert issubclass(AscendQwen3_5ModelState, AscendTreeVerifyMixin)
    config.additional_config.clear()
    assert model_states._resolve_ascend_model_state_cls(config, model) is AscendMambaHybridModelState


def test_tree_budget_only_changes_target_width():
    from vllm_ascend.attention.tree_attention.common_tree import (
        enforce_tree_scheduler,
        get_tree_spec_config,
        max_decode_width,
    )

    class Config(SimpleNamespace):
        @property
        def num_speculative_tokens(self):
            return self.speculative_config.num_speculative_tokens

    for budget in (None, 1, 15, 32, 128):
        config = Config(
            speculative_config=SimpleNamespace(num_speculative_tokens=15),
            scheduler_config=SimpleNamespace(scheduler_cls=None, async_scheduling=True),
            additional_config={"tree_spec_config": {} if budget is None else {"budget": budget}},
        )
        target = get_tree_spec_config(config).target_config(config)
        assert target.num_speculative_tokens == (budget or 15)
        assert config.num_speculative_tokens == 15
        assert max_decode_width(config) == 1 + max(15, budget or 15)
        enforce_tree_scheduler(config)
        if budget in (None, 15):
            assert target is config
            assert config.scheduler_config.scheduler_cls is None
        else:
            assert config.scheduler_config.scheduler_cls.endswith("TreeAsyncScheduler")


def test_invalid_tree_budget():
    import pytest

    from vllm_ascend.attention.tree_attention.common_tree import get_tree_spec_config

    for budget in (0, 129, -1, True, 1.5):
        config = SimpleNamespace(additional_config={"tree_spec_config": {"budget": budget}})
        with pytest.raises(ValueError, match="tree_spec_config"):
            get_tree_spec_config(config)


def test_dummy_and_zero_draft_share_chain():
    from vllm_ascend.worker.v2.spec_decode.tree_utils.tree import AscendSpecTreeInputs

    buffers = SimpleNamespace()
    inputs = AscendSpecTreeInputs(torch.tensor([[-1, 0, 0], [-1, 0, 0]]), buffers)
    batch = SimpleNamespace(num_reqs=1, num_reqs_after_padding=2, num_draft_tokens=0)
    for dummy in (True, False):
        inputs.apply(batch, dummy)
        assert batch.spec_tree_parents.data_ptr() == buffers.spec_tree_chain.data_ptr()
        assert batch.spec_tree_parents.tolist() == [[-1, 0, 1], [-1, 0, 1]]


def test_packed_rows_keep_zero_draft_decodes():
    counts = np.array([-1, 2, -1, 0, 1])
    assert packed_rows(counts).tolist() == [[-1, 0], [0, 0], [-1, 3], [1, 3], [2, 4]]


def test_history_tracks_nodes_not_accepted_length():
    tree = SimpleNamespace(
        width=4, initial=torch.arange(3, dtype=torch.int32), history=torch.zeros(3, 3, dtype=torch.int32)
    )
    idx_mapping = torch.tensor([2, 0, 1])
    path = torch.tensor([[0, 2, 5], [-1, -1, -1], [0, 4, -1]])
    tree.path = path
    AscendMambaCommit(tree).commit(SimpleNamespace(idx_mapping=idx_mapping), torch.tensor([3, 0, 2]))
    assert tree.history.tolist() == [[0, 1, 2], [1, 2, 6], [2, 4, 7]]


def test_sample_commits_current_tree_batch_once():
    from unittest.mock import Mock

    from vllm_ascend.worker.v2.model_runner import NPUModelRunner

    batch = SimpleNamespace(spec_tree_path=None)
    result = (object(), torch.tensor([2]), torch.tensor([1]))

    def sample(hidden_states, input_batch, grammar_output):
        input_batch.spec_tree_path = torch.tensor([[0, 2]])
        return result

    def commit(input_batch, num_sampled):
        assert input_batch is batch
        assert input_batch.spec_tree_path.tolist() == [[0, 2]]
        assert num_sampled is result[1]

    speculator = Mock()
    speculator.commit_spec_tree.side_effect = commit
    runner = SimpleNamespace(spec_tree=object(), speculator=speculator, _sample_impl=sample)
    assert NPUModelRunner.sample(runner, None, batch, None) is result
    runner.spec_tree = None
    assert NPUModelRunner.sample(runner, None, batch, None) is result
    speculator.commit_spec_tree.assert_called_once()


def test_tree_commit_shares_sampler_path_until_next_step():
    from unittest.mock import Mock, patch

    from vllm.model_executor.layers.attention import Attention
    from vllm.model_executor.layers.mamba.abstract import MambaBase

    from vllm_ascend.worker.v2.spec_decode.tree_utils.verify_state import AscendTreeVerifyMixin

    layer = Mock(spec=MambaBase)

    attention = Mock(spec=Attention)
    draft = Mock(spec=Attention)
    attention.kv_cache = (torch.zeros(3, 4, 8), torch.zeros(3, 4, 8))

    class Base:
        def initialize_kv_cache(self, kv_cache_config, block_tables):
            pass

    class State(AscendTreeVerifyMixin, Base):
        model = SimpleNamespace(modules=lambda: [layer, attention])
        num_accepted_tokens_gpu = torch.zeros(2)
        vllm_config = SimpleNamespace(
            num_speculative_tokens=3,
            scheduler_config=SimpleNamespace(max_num_seqs=2, max_num_batched_tokens=8),
            model_config=SimpleNamespace(hf_text_config=SimpleNamespace(linear_conv_kernel_dim=4)),
            compilation_config=SimpleNamespace(static_forward_context={"gdn": layer, "kv": attention, "draft": draft}),
        )

    state = State()
    (kv, kv_names), (mamba, mamba_names) = state._tree_commits
    assert kv_names == ["kv"] and mamba_names == ["gdn"]
    assert layer.tree_state is state.tree is kv.tree is mamba.tree
    group = SimpleNamespace(layer_names=["kv", "draft"])
    state.initialize_kv_cache(SimpleNamespace(kv_cache_groups=[group]), None)
    assert list(kv.layers) == [cache.data_ptr() for cache in attention.kv_cache]
    batch = SimpleNamespace(
        num_reqs=1,
        is_dummy=False,
        num_draft_tokens=3,
        idx_mapping=torch.tensor([1]),
        query_start_loc=torch.tensor([0, 4]),
        query_start_loc_np=np.array([0, 4]),
        seq_lens=torch.tensor([4]),
        spec_tree_parents=torch.tensor([[-1, 0, 0, 2]]),
        spec_tree_path=torch.tensor([[0, 2, 3, -1]]),
    )
    slots = torch.arange(4)[None]
    with patch("vllm_ascend.worker.v2.spec_decode.tree_utils.tree._prepare_step_kernel"):
        state.record_tree_step(batch, np.array([False]), 1, False, slots)
    assert state.tree.slot_mappings is slots
    with patch("vllm_ascend.worker.v2.spec_decode.tree_utils.commit._commit_rows") as move:

        def check_before_mamba(*args):
            assert state.tree.history[1].tolist() == [0, 1, 2]
            assert args[3] is batch.spec_tree_path

        move.__getitem__.return_value.side_effect = check_before_mamba
        state.commit_tree_step(batch, torch.tensor([3]))
        assert move.__getitem__.return_value.call_count == 2
    assert state.tree.path is batch.spec_tree_path
    assert state.tree.history.tolist() == [[0, 1, 2], [2, 4, 5]]

    batch.num_draft_tokens = 0
    batch.spec_tree_path = None
    state.record_tree_step(batch, np.array([True]), 1, False, slots)
    assert state.tree.path is None
    assert state.tree.slot_mappings is None
    assert state.tree.history[1].tolist() == [2, 4, 5]

    State.model = SimpleNamespace(modules=lambda: [layer])
    assert [names for _, names in State()._tree_commits] == [["gdn"]]


def test_root_only_commit_ignores_previous_path():
    from vllm_ascend.worker.v2.spec_decode.tree_utils.verify_state import AscendTreeVerifyMixin

    tree = SimpleNamespace(slot_mappings=None, initial=torch.arange(3), history=torch.tensor([[2, 4, 7], [1, 2, 6]]))
    state = SimpleNamespace(tree=tree)
    AscendTreeVerifyMixin.commit_tree_step(
        state,
        SimpleNamespace(
            idx_mapping=torch.tensor([1]),
            query_start_loc=torch.tensor([0, 1]),
            spec_tree_path=torch.tensor([[0, 2, 5]]),
        ),
        torch.tensor([1]),
    )
    assert tree.history.tolist() == [[2, 4, 7], [0, 1, 2]]


def test_draft_compaction_skips_siblings_and_preserves_long_prefill():
    hidden = torch.arange(40).unsqueeze(1)
    aux = hidden.clone() + 100
    batch = SimpleNamespace(
        num_tokens=40,
        num_reqs=2,
        query_start_loc=torch.tensor([0, 34, 40]),
        positions=torch.tensor([*range(34), 10, 11, 11, 12, 12, 12]),
    )
    compact_draft_inputs(batch, torch.tensor([[0, -1, -1], [0, 2, 5]]), hidden, [aux])
    assert hidden[:37, 0].tolist() == [*range(34), 34, 36, 39]
    assert torch.equal(aux, hidden + 100)
    assert batch.positions.tolist()[:37] == [*range(34), 10, 11, 12]


def test_propose_compacts_before_dflash_and_publishes_new_parents():
    from unittest.mock import patch

    from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import DFlash2Speculator

    from vllm_ascend.worker.v2.spec_decode.tree.speculator import AscendDFlash2TreeSpeculator

    spec = object.__new__(AscendDFlash2TreeSpeculator)
    spec.spec_tree_parents = torch.full((2, 4), -1, dtype=torch.int32)
    spec._parents = torch.tensor([[-1, 0, 0, 2]], dtype=torch.int32)
    batch = SimpleNamespace(
        num_reqs=1,
        num_tokens=4,
        query_start_loc=torch.tensor([0, 4]),
        positions=torch.tensor([7, 8, 8, 9]),
        idx_mapping=torch.tensor([1]),
    )
    spec.model_state = SimpleNamespace(tree=SimpleNamespace(path=torch.tensor([[0, 2, 3, -1]])))

    def propose(batch, metadata, slots, hidden, aux, *args, **kwargs):
        assert hidden[:3].tolist() == [0, 2, 3]
        assert aux[0][:3].tolist() == [10, 12, 13]
        assert batch.positions[:3].tolist() == [7, 8, 9]

    with patch.object(DFlash2Speculator, "propose", side_effect=propose):
        state = torch.zeros(1)
        spec.propose(batch, {}, {}, torch.arange(4), [torch.arange(4) + 10], *([state] * 6), num_speculative_tokens=3)
    assert spec.spec_tree_parents.tolist() == [[-1] * 4, [-1, 0, 0, 2]]


def test_conv_history_fits_standard_dflash_state():
    tree = SimpleNamespace(width=4, initial=torch.arange(3, dtype=torch.int32), history=torch.arange(3).int()[None])
    idx_mapping = torch.tensor([0])
    # 3 initial taps plus 15 speculative columns. The root always survives.
    cache = torch.arange(18)
    expected = cache[:3].clone()
    for step, path in enumerate(([0, 2, 15], [0], [0, 8], list(range(16)), [0])):
        inputs = torch.arange(16) + 100 * (step + 1)
        prefix = cache[tree.history[0].long()]
        cache[:2] = prefix[1:]
        cache[2:] = inputs
        tree.path = torch.tensor([path])
        AscendMambaCommit(tree).commit(SimpleNamespace(idx_mapping=idx_mapping), torch.tensor([len(path)]))
        expected = torch.cat((expected, inputs[path]))[-3:]
        assert torch.equal(cache[tree.history[0].long()], expected)


def test_tree_sampler_reuses_path_without_stale_nodes():
    from unittest.mock import patch

    from vllm_ascend.worker.v2.spec_decode.tree.rejection_sampler import TreeRejectionSampler

    sampler = SimpleNamespace(
        compute_nans=False,
        req_states=SimpleNamespace(prefill_len=SimpleNamespace(gpu=torch.tensor([1]))),
        sampling_states=SimpleNamespace(temperature=SimpleNamespace(np=np.array([0.0]))),
    )
    verify = TreeRejectionSampler(sampler, 8, 33, torch.device("cpu"))
    assert verify.enable_adaptive_verification is False
    batch = SimpleNamespace(
        num_reqs=1,
        idx_mapping_np=np.array([0]),
        idx_mapping=torch.tensor([0]),
        seq_lens=torch.tensor([8]),
        spec_tree_parents=torch.tensor([[-1, 0, 0, 1, 2] + [0] * 28]),
        input_ids=torch.tensor([10, 11, 12, 13, 14]),
        logits_indices=torch.arange(5),
        query_start_loc=torch.tensor([0, 5]),
        cu_num_logits=torch.tensor([0, 5]),
    )
    paths = iter(([0, 2, 4], [0]))

    def walk(parents, tokens, targets, cu, active, path, sampled, sizes, slots, width, block):
        nodes = next(paths)
        path[0, : len(nodes)] = torch.tensor(nodes)
        sizes[0] = len(nodes)

    with patch("vllm_ascend.worker.v2.spec_decode.tree.rejection_sampler._walk") as kernel:
        kernel.__getitem__.return_value.side_effect = walk
        for count in (3, 1):
            result = verify(torch.zeros(5, 16), batch)
            assert result.num_rejected.item() == 5 - count
            assert batch.spec_tree_path.data_ptr() == verify.path.data_ptr()
            assert batch.spec_tree_path[0, count:].tolist() == [-1] * (33 - count)


def test_tree_graph_stages_context_once_before_replay():
    from unittest.mock import Mock

    from vllm_ascend.worker.v2.spec_decode.tree.speculator import AscendDFlash2TreeSpeculator

    spec = object.__new__(AscendDFlash2TreeSpeculator)
    spec.num_speculative_steps = 7
    spec.max_num_tokens = 64
    spec._num_rejected = None
    spec._store_hidden_states = Mock()
    spec._precompute_context_kv = Mock()
    spec.supports_decode_metadata_update = True
    spec._update_draft_decode_metadata = Mock()
    hidden = torch.zeros(16, 2)
    batch = SimpleNamespace(num_reqs=1, num_tokens=16)
    spec._prepare_graph_replay(batch, 1, hidden, None, torch.tensor([10]), False)
    spec._store_hidden_states.assert_called_once_with(16, hidden, None, 0)
    spec._precompute_context_kv.assert_called_once_with(0, 16)
    spec._prepare_graph_forward(1, {})
    spec._update_draft_decode_metadata.assert_called_once_with({}, 1)
    spec._precompute_context_kv.assert_called_once()


def test_tree_draft_fa3_tiling_preserves_active_prefix_and_query_width():
    from unittest.mock import patch

    import pytest

    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("Requires Ascend FA3")
    from vllm_ascend.attention.tree_attention.fa3_tree import AscendTreeDraftFA3AttentionMetadataBuilder

    builder = object.__new__(AscendTreeDraftFA3AttentionMetadataBuilder)
    builder.use_graph_buffers = True
    builder.max_num_reqs = 2
    spec = (4, 1, 128, torch.bfloat16, 0.1, 0.0, None)
    builder.scheduler_specs, builder.scheduler_buffers = {spec}, {}
    builder.block_size = 128
    offsets = torch.tensor([0, 8, 8])
    common = SimpleNamespace(
        num_reqs=2,
        num_actual_tokens=16,
        num_input_tokens=16,
        max_query_len=8,
        query_start_loc_cpu=offsets,
        query_start_loc=offsets,
        seq_lens=torch.tensor([24, 0]),
        block_table_tensor=torch.zeros(2, 1),
        slot_mapping=torch.arange(16),
        causal=False,
        pcp_partitioned=False,
    )
    with patch("vllm_ascend.attention.flash_attention_v3.get_scheduler_metadata") as tiling:
        tiling.return_value = torch.zeros(8)
        first = builder.build(0, common).scheduler_metadata[spec]
        assert tiling.call_args.kwargs["batch_size"] == 1
        assert tiling.call_args.kwargs["max_seqlen_q"] == 8
        offsets[2] = 16
        common.seq_lens[1] = 24
        tiling.return_value = torch.ones(8)
        second = builder.build(0, common).scheduler_metadata[spec]
        assert tiling.call_args.kwargs["batch_size"] == 2
        assert second.data_ptr() == first.data_ptr()
        assert first.all()


def test_tree_fa3_capture_reuses_mask_across_steps_on_npu():
    from dataclasses import dataclass, replace
    from unittest.mock import patch

    import pytest

    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("Requires Ascend FA3")
    from vllm_ascend.attention.flash_attention_v3 import AscendFlashAttentionMetadataBuilder
    from vllm_ascend.attention.tree_attention.fa3_tree import AscendTreeVerifyFA3AttentionMetadataBuilder

    @dataclass
    class Common:
        num_input_tokens: int
        max_query_len: int
        spec_tree_parents: torch.Tensor | None = None
        query_start_loc_cpu: torch.Tensor | None = None
        seq_lens_cpu_upper_bound: torch.Tensor | None = None
        seq_lens: torch.Tensor | None = None
        causal: bool = True

        def replace(self, **kwargs):
            return replace(self, **kwargs)

    def init(builder, kv_cache_spec, layer_names, config, device):
        builder.max_num_reqs = 2
        builder.device = device
        builder.capture_sizes = set()

    def build(prefix, common, fast_build=False):
        return SimpleNamespace(num_input_tokens=common.num_input_tokens, causal=common.causal)

    config = SimpleNamespace(
        speculative_config=SimpleNamespace(num_speculative_tokens=7),
        additional_config={"tree_spec_config": {"budget": 15}},
        scheduler_config=SimpleNamespace(max_num_batched_tokens=64),
        model_config=SimpleNamespace(max_model_len=128),
    )
    with (
        patch.object(AscendFlashAttentionMetadataBuilder, "__init__", init),
        patch.object(AscendFlashAttentionMetadataBuilder, "build", side_effect=build),
    ):
        builder = AscendTreeVerifyFA3AttentionMetadataBuilder(None, [], config, torch.device("npu"))
        assert builder.build_for_cudagraph_capture(Common(8, 8)).causal
        captured = builder.build_for_cudagraph_capture(Common(32, 16))
        assert not captured.causal
        view = captured.fa3_tree_mask
        parents = torch.arange(-1, 15, device=builder.device).view(1, -1)
        for width in (24, 50):
            lengths = torch.tensor([width])
            common = Common(32, 16, parents, torch.tensor([0, 16, 32]), lengths, lengths.to(builder.device))
            replay = builder.build(0, common)
            assert not replay.causal
            assert replay.fa3_tree_mask.data_ptr() == view.data_ptr()
            assert torch.equal(view[:16, :width].cpu(), torch.ones(16, width, dtype=torch.int8).triu(width - 15))
            assert view[16:, :width].all()
        lengths = torch.tensor([60, 50])
        mixed = Common(40, 24, parents.repeat(2, 1), torch.tensor([0, 24, 40]), lengths, lengths.to(builder.device))
        assert builder.build(0, mixed).fa3_tree_mask.data_ptr() != view.data_ptr()
        assert builder.build(0, common).fa3_tree_mask.data_ptr() == view.data_ptr()


def test_verify_mixed_tree_on_npu():
    import pytest

    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("Requires Triton Ascend")
    from vllm_ascend.worker.v2.spec_decode.tree.rejection_sampler import _walk
    from vllm_ascend.worker.v2.spec_decode.tree_utils.tree import AscendSpecTreeInputs, AscendTreeState

    def device(values):
        return torch.tensor(values, device="npu", dtype=torch.int32)

    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=3, max_num_batched_tokens=64),
        model_config=SimpleNamespace(max_model_len=128, hf_text_config=SimpleNamespace(linear_conv_kernel_dim=4)),
    )
    tree = AscendTreeState(config, "npu", 5)
    tree.history[1] = device([0, 2, 4])
    inputs = AscendSpecTreeInputs(device([[-1, 0, 0, 1, 2], [-1, 0, 1, 2, 3], [-1, 0, 1, 2, 3]]), SimpleNamespace())
    batch = SimpleNamespace(
        num_reqs=3,
        num_reqs_after_padding=3,
        num_draft_tokens=4,
        idx_mapping=device([2, 0, 1]),
        query_start_loc_np=np.array([0, 34, 39, 40]),
        query_start_loc=device([0, 34, 39, 40]),
        seq_lens=device([34, 8, 9]),
        seq_lens_np=np.array([34, 8, 9]),
        positions=device([*range(34), 3, 4, 5, 6, 7, 8]),
        cu_num_logits=device([0, 1, 6, 7]),
    )
    inputs.apply(batch, False)
    tree.prepare_step(batch, np.array([-1, 4, 0]), None)
    assert batch.positions[34:].tolist() == [3, 4, 4, 5, 5, 8]
    from vllm_ascend.attention.tree_attention.fa3_tree import build_tree_visibility_mask

    common = SimpleNamespace(
        num_input_tokens=40,
        spec_tree_parents=batch.spec_tree_parents,
        query_start_loc_cpu=torch.from_numpy(batch.query_start_loc_np),
        seq_lens_cpu_upper_bound=torch.tensor([35, 8, 9]),
        seq_lens=batch.seq_lens,
    )
    mask = build_tree_visibility_mask(common)
    assert mask[33, :35].tolist() == [0] * 34 + [1]
    assert mask[38, :8].tolist() == [0, 0, 0, 0, 1, 0, 1, 0]
    assert mask[39, :10].tolist() == [0] * 9 + [1]
    assert tree.columns[1, 0].item() == 2
    assert tree.windows[4].tolist() == [-1, 0, 2, 4]
    sizes = device([0, 0, 0])
    sampled = device([[0] * 4] * 3)
    path = device([[-1] * 4] * 3)
    _walk[(3,)](
        batch.spec_tree_parents,
        device([8, 10, 11, 12, 13, 14, 30]),
        device([9, 12, 90, 14, 91, 15, 31]),
        batch.cu_num_logits,
        device([0, 1, 1]).bool(),
        path,
        sampled,
        sizes,
        5,
        4,
        8,
    )
    assert path.tolist() == [[-1] * 4, [0, 2, 4, -1], [0, -1, -1, -1]]
    assert sizes.tolist() == [0, 3, 1]
    assert sampled[1].tolist() == [12, 14, 15, 0]


def test_tree_budget_independent_of_prediction_rows_on_npu():
    import pytest

    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("Requires Triton Ascend")
    from vllm_ascend.ops.triton.spec_decode.tree.mega_tree import build_tree_from_sorted_child_scores

    # All root children outrank any grandchild. Exercise both sides of depth 15.
    ids = torch.arange(15 * 64, dtype=torch.int64, device="npu").view(1, 15, 64)
    for budget in (7, 32):
        slots = torch.arange(budget, device="npu").expand(1, 15, 64, budget).contiguous()
        scores = -4.0 - slots.float() / 100
        tokens = ids.new_full((1, budget), -1)
        parents = torch.full((1, budget + 1), -1, dtype=torch.int32, device="npu")
        build_tree_from_sorted_child_scores(ids, scores, slots, tokens, parents)
        assert tokens.tolist() == [list(range(budget))]
        assert parents.tolist() == [[-1] + [0] * budget]
