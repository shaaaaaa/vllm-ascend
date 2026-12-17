# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU contract tests; runnable with --confcutdir=tests/ut/compilation."""

import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from sfa_test_support import load_module


@pytest.fixture
def graph_module(monkeypatch):
    context = SimpleNamespace(
        staged_sfa_graph_key="q2",
        cudagraph_runtime_mode="piecewise",
        staged_sfa_graph_dummy_run=True,
        capturing=False,
    )
    counter = SimpleNamespace(num_cudagraph_captured=0)
    validator = Mock()
    modules = {
        "vllm.compilation.counter": {"compilation_counter": counter},
        "vllm.compilation.monitor": {"validate_cudagraph_capturing_enabled": validator},
        "vllm.config": {"CUDAGraphMode": SimpleNamespace(NONE="none")},
        "vllm.forward_context": {"get_forward_context": lambda: context},
        "vllm.platforms": {"current_platform": SimpleNamespace(get_global_graph_pool=lambda: "pool")},
    }
    for name, attrs in modules.items():
        module = ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    captures = []
    stream = SimpleNamespace(synchronize=Mock())
    lifetime = ModuleType("vllm_ascend.compilation.sfa_source_lifetime")
    lifetime.SFASourceLease = Mock(side_effect=lambda sources: SimpleNamespace(close=Mock()))
    monkeypatch.setitem(sys.modules, lifetime.__name__, lifetime)

    @contextmanager
    def capture(graph, pool):
        assert context.sfa_full_graph_active and context.capturing
        captures.append((graph, pool))
        yield

    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(
            NPUGraph=lambda: SimpleNamespace(replay=Mock()),
            graph=capture,
            current_stream=lambda: stream,
            synchronize=Mock(),
            Event=lambda: SimpleNamespace(record=Mock(), query=Mock(return_value=True)),
        ),
        raising=False,
    )
    path = Path(__file__).resolve().parents[3] / "vllm_ascend/compilation/sfa_full_graph.py"
    module = load_module(path, "tested_sfa_full_graph", monkeypatch)
    return module, context, captures, stream


def test_one_replay_without_reentering_target_python(graph_module):
    module, context, captures, stream = graph_module
    wrapper = module.SFAFullGraph()
    x = torch.ones(2)
    target = Mock(side_effect=lambda **kw: kw["input_ids"] + 2)
    out = wrapper.run(target, input_ids=x, positions={"nested": x})
    assert wrapper.seal(("q2",)) == 1
    context.staged_sfa_graph_dummy_run = False
    x.add_(3)
    for _ in range(3):
        assert wrapper.run(target, input_ids=x, positions={"nested": x}) is out
    assert target.call_count == 1
    assert len(captures) == 1
    assert captures[0][0].replay.call_count == 3
    stream.synchronize.assert_not_called()
    assert wrapper.replay_count == 3


def test_miss_counts_attach_to_real_replay_and_skip_startup(graph_module):
    module, context, captures, stream = graph_module
    wrapper = module.SFAFullGraph()
    wrapper.miss_writer = writer = Mock()

    @dataclass(frozen=True)
    class Key:
        request_capacity: int = 2

    context.staged_sfa_graph_key = key = Key()
    counts = torch.tensor([7, 9], dtype=torch.int32)
    transfer = SimpleNamespace(k_bytes=1024, pe_bytes=128, bind_batch=Mock())
    wrapper.register_transfers(2, (transfer,))
    wrapper.bind_sources((), ())

    def target():
        context.sfa_miss_capture.observe(0, counts, transfer, None, "sfa_copy")
        return counts

    wrapper.run(target)
    assert context.sfa_miss_capture is None
    writer.prepare.assert_called_once()
    wrapper.run(target)
    writer.submit.assert_not_called()
    context.staged_sfa_graph_dummy_run = False
    wrapper.seal((key,))
    wrapper.bind_sources((None,), ("req",))
    wrapper.run(target)
    snapshot, used_key, requests, used_stream, timestamp = writer.submit.call_args.args
    assert snapshot.record(snapshot.table, requests)["total_kv_bytes"] == 7 * 1152
    assert (used_key, requests, used_stream) == (key, ("req",), stream)
    assert timestamp > 0 and captures[0][0].replay.call_count == 2


def test_tp_miss_replay_is_per_graph_and_includes_idle_steps(graph_module):
    module, context, _, _ = graph_module
    wrapper = module.SFAFullGraph()
    writer = wrapper.miss_writer = Mock(path=None)

    @dataclass(frozen=True)
    class Key:
        shape: str
        request_capacity: int = 2

    keys = (Key("spec_fixed"), Key("decode_bounded"))
    context.staged_sfa_graph_key = keys[0]
    xfer = SimpleNamespace(k_bytes=1024, pe_bytes=128, bind_batch=Mock())
    groups = {key: {"I": SimpleNamespace(transfers=(SimpleNamespace(transfer=xfer),),
                                        host_dma=SimpleNamespace(job=Mock()))} for key in keys}
    wrapper.retrieval_overlap = SimpleNamespace(
        transfer_tp=object(), indexer_groups=groups, dma_pool=None, multi_layer=True, finish_capture=Mock()
    )
    wrapper.register_transfers(2, (xfer,))
    wrapper.bind_sources((), ())

    def target():
        context.sfa_miss_capture.observe(0, None, xfer, None, "tp_sfa_copy")

    for key in keys:
        context.staged_sfa_graph_key = key
        wrapper.run(target)
        groups[key]["I"].host_dma.job.enable_tp_row_log.assert_called_once()
    wrapper.run(target)  # Idle replay advances just the second graph.
    writer.submit.assert_not_called()
    wrapper.seal(keys)
    context.staged_sfa_graph_dummy_run = False
    wrapper.bind_sources((None,), ("req",))
    for key, expected in ((keys[0], 1), (keys[1], 2), (keys[0], 2)):
        context.staged_sfa_graph_key = key
        wrapper.run(target)
        counts = writer.submit.call_args.args[0]
        assert counts.tp_replay == expected and counts.table is None
        assert counts.tp_jobs == [(groups[key]["I"].host_dma.job, (0,))]


def test_shared_plan_bindings_allow_contents_but_reject_storage_replacement(graph_module):
    module, context, _, _ = graph_module
    manager = module.SFAFullGraph()
    inputs, plan = torch.zeros(2), torch.zeros(2, 4, dtype=torch.int32)
    bindings = {"layer0": {}, "shared_resident_plans": {"producer": (plan,)}}
    manager.run(lambda **kwargs: inputs, input_ids=inputs, graph_inputs=bindings)
    manager.seal((context.staged_sfa_graph_key,))
    context.staged_sfa_graph_dummy_run = False
    plan.fill_(7)
    manager.validate_inputs(input_ids=inputs, graph_inputs=bindings)
    manager.validate_idle_metadata(["layer0"], {})
    with pytest.raises(RuntimeError, match="address or layout"):
        manager.validate_inputs(input_ids=inputs, graph_inputs={
            "layer0": {}, "shared_resident_plans": {"producer": (plan.clone(),)}
        })


def test_uniform_and_bounded_switch_replays_once_and_share_source_tables(graph_module):
    module, context, captures, stream = graph_module

    @dataclass(frozen=True)
    class Key:
        request_capacity: int
        query_profile: str

    keys = (Key(8, "spec_fixed"), Key(8, "decode_bounded"))
    wrapper = module.SFAFullGraph()
    x = torch.ones(16)
    target = Mock(side_effect=lambda **kwargs: kwargs["input_ids"] + 2)
    transfers = tuple(SimpleNamespace(bind_batch=Mock()) for _ in range(8))
    lazy = Mock(return_value=transfers)
    for key in keys:
        context.staged_sfa_graph_key = key
        wrapper.bind_sources((), (), lazy)
        wrapper.run(target, input_ids=x)
    assert wrapper.seal(keys) == 2
    assert len(captures) == target.call_count == 2
    context.staged_sfa_graph_dummy_run = False
    for key in (keys[0], keys[1], keys[0], keys[1], keys[0]):
        context.staged_sfa_graph_key = key
        wrapper.bind_sources((None,) * 8, tuple(map(str, range(8))), lazy)
        assert wrapper.run(target, input_ids=x) is wrapper.entries[key].output
    assert captures[0][0].replay.call_count == 3
    assert captures[1][0].replay.call_count == 2
    assert wrapper.replay_count == 5
    assert target.call_count == 2  # No target Python reentry during live replay.
    assert lazy.call_count == 2  # Empty capture batch, then the live batch only.
    for transfer in transfers:
        assert transfer.bind_batch.call_count == 2
    stream.synchronize.assert_not_called()


def test_no_live_capture_or_changed_keyword_addresses(graph_module):
    module, context, _, _ = graph_module
    wrapper = module.SFAFullGraph()
    x = torch.ones(2)
    wrapper.run(lambda **kw: x, positions=x)
    wrapper.seal(("q2",))
    context.staged_sfa_graph_dummy_run = False
    with pytest.raises(RuntimeError, match="address or layout"):
        wrapper.validate_inputs(positions=x.clone())
    context.staged_sfa_graph_key = "q1"
    with pytest.raises(RuntimeError, match="live capture is prohibited"):
        wrapper.run(Mock(), positions=x)


def test_capture_failure_restores_context_and_profile_reset(graph_module):
    module, context, _, _ = graph_module
    wrapper = module.SFAFullGraph()
    with pytest.raises(ValueError, match="capture failed"):
        wrapper.run(Mock(side_effect=ValueError("capture failed")))
    assert not context.capturing and not context.sfa_full_graph_active
    assert not wrapper.entries
    wrapper.run(lambda: torch.ones(1))
    with pytest.raises(RuntimeError, match="Incomplete"):
        wrapper.seal(("q1", "q2"))
    wrapper.clear()
    assert not wrapper.entries and not wrapper.sealed


def test_eager_warmup_never_captures(graph_module):
    module, context, captures, _ = graph_module
    context.cudagraph_runtime_mode = "none"
    wrapper = module.SFAFullGraph()
    runnable = Mock(return_value="warmup")
    assert wrapper.run(runnable) == "warmup"
    assert not captures


def test_explicit_validation_detects_metadata_storage_replacement(graph_module):
    module, context, _, _ = graph_module
    wrapper = module.SFAFullGraph()
    metadata = torch.zeros(1, dtype=torch.int32)
    wrapper.run(lambda: metadata, graph_inputs={"seq_lens": metadata})
    wrapper.seal(("q2",))
    context.staged_sfa_graph_dummy_run = False
    metadata.fill_(512)
    wrapper.run(Mock(), graph_inputs={"seq_lens": metadata})
    with pytest.raises(RuntimeError, match="address or layout"):
        wrapper.validate_inputs(graph_inputs={"seq_lens": metadata.clone()})


def test_preflight_checks_do_not_capture_or_replay(graph_module):
    module, context, captures, _ = graph_module
    wrapper = module.SFAFullGraph()
    x = torch.zeros(1)
    wrapper.validate_inputs(input_ids=x)
    assert not captures
    wrapper.run(lambda **kw: x, input_ids=x)
    wrapper.seal(("q2",))
    context.staged_sfa_graph_dummy_run = False
    wrapper.validate_inputs(input_ids=x)
    with pytest.raises(RuntimeError, match="address or layout"):
        wrapper.validate_inputs(input_ids=x.clone())
    context.staged_sfa_graph_key = "missing"
    with pytest.raises(RuntimeError, match="live capture is prohibited"):
        wrapper.validate_inputs(input_ids=x)
    captures[0][0].replay.assert_not_called()


@pytest.mark.parametrize("layers", [1, 8, 80])
def test_unchanged_sources_do_not_even_enumerate_layers(graph_module, layers):
    module, context, _, _ = graph_module
    context.staged_sfa_graph_key = SimpleNamespace(request_capacity=2)
    wrapper = module.SFAFullGraph()

    # Equality is intentionally illegal, as for dataclasses containing tensors.
    class Source:
        def __eq__(self, other):
            raise AssertionError("Must compare snapshot identity, not tensor values")

    sources = (Source(), Source())
    transfers = tuple(SimpleNamespace(bind_batch=Mock()) for _ in range(layers))
    enumerate_layers = Mock(return_value=transfers)
    assert wrapper.bind_sources(sources, ("a", "b"), enumerate_layers)
    for step in range(300):
        # Fresh containers, identical immutable snapshots; simulated sequence
        # lengths/top-k changes must not force CPU source-table updates.
        assert not wrapper.bind_sources(tuple(list(sources)), ("a", "b"), enumerate_layers)
    enumerate_layers.assert_called_once()
    for index, transfer in enumerate(transfers):
        transfer.bind_batch.assert_called_once_with(sources, index)
    assert wrapper.source_binding_count == 1


@pytest.mark.parametrize("change", ["new_source", "window", "restore", "reorder", "request", "empty", "remove"])
def test_source_changes_always_rebind_all_layers(graph_module, change):
    module, context, _, _ = graph_module
    context.staged_sfa_graph_key = SimpleNamespace(request_capacity=2)
    wrapper = module.SFAFullGraph()
    source = SimpleNamespace(total_tokens=4096)
    other = SimpleNamespace(total_tokens=4096)
    transfers = tuple(SimpleNamespace(bind_batch=Mock()) for _ in range(8))
    sources, requests = (source, other), ("a", "b")
    wrapper.bind_sources(sources, requests, lambda: transfers)
    if change in ("new_source", "restore"):
        sources = (SimpleNamespace(total_tokens=4096), other)
    elif change == "window":
        sources = (SimpleNamespace(total_tokens=4352), other)
    elif change == "reorder":
        sources, requests = (other, source), ("b", "a")
    elif change == "request":
        requests = ("new-a", "b")  # Even if a shared source object is reused.
    elif change == "empty":
        sources, requests = (), ()
    else:
        sources, requests = (source, None), ("a", "b")
    assert wrapper.bind_sources(sources, requests, lambda: transfers)
    for index, transfer in enumerate(transfers):
        assert transfer.bind_batch.call_count == 2
        transfer.bind_batch.assert_called_with(sources, index)
    assert not wrapper.bind_sources(sources, requests, Mock(side_effect=AssertionError("layer loop")))


def test_bindings_follow_shared_capacity_not_graph_key(graph_module):
    module, context, _, _ = graph_module
    wrapper = module.SFAFullGraph()
    source_a, source_b = object(), object()
    transfer = SimpleNamespace(bind_batch=Mock())
    lazy = Mock(return_value=(transfer,))
    context.staged_sfa_graph_key = SimpleNamespace(request_capacity=1, name="q1")
    assert wrapper.bind_sources((source_a,), ("a",), lazy)
    context.staged_sfa_graph_key = SimpleNamespace(request_capacity=1, name="q2")
    assert not wrapper.bind_sources((source_a,), ("a",), lazy)
    assert wrapper.bind_sources((source_b,), ("b",), lazy)
    context.staged_sfa_graph_key = SimpleNamespace(request_capacity=1, name="q1")
    assert wrapper.bind_sources((source_a,), ("a",), lazy)
    context.staged_sfa_graph_key = SimpleNamespace(request_capacity=2, name="r2")
    assert wrapper.bind_sources((source_a,), ("a",), lazy)
    context.staged_sfa_graph_key = SimpleNamespace(request_capacity=1, name="q1")
    assert not wrapper.bind_sources((source_a,), ("a",), lazy)
    assert lazy.call_count == 4


def test_failed_partial_binding_invalidates_previous_binding(graph_module):
    module, context, _, _ = graph_module
    context.staged_sfa_graph_key = SimpleNamespace(request_capacity=1)
    wrapper = module.SFAFullGraph()
    transfers = tuple(SimpleNamespace(bind_batch=Mock()) for _ in range(3))
    source_a, source_b = object(), object()
    wrapper.bind_sources((source_a,), ("a",), lambda: transfers)
    transfers[1].bind_batch.side_effect = RuntimeError("invalid source layer")
    with pytest.raises(RuntimeError, match="invalid source layer"):
        wrapper.bind_sources((source_b,), ("b",), lambda: transfers)
    assert not wrapper.source_bindings
    transfers[1].bind_batch.side_effect = None
    assert wrapper.bind_sources((source_a,), ("a",), lambda: transfers)
    assert transfers[0].bind_batch.call_count == 3
    assert transfers[2].bind_batch.call_count == 2


def test_capture_reset_forces_rebinding_even_for_identical_sources(graph_module):
    module, context, _, _ = graph_module
    context.staged_sfa_graph_key = SimpleNamespace(request_capacity=1)
    wrapper = module.SFAFullGraph()
    source = object()
    lazy = Mock(return_value=(SimpleNamespace(bind_batch=Mock()),))
    wrapper.bind_sources((source,), ("a",), lazy)
    wrapper.clear()
    assert not wrapper.source_bindings and wrapper.source_binding_count == 0
    assert wrapper.bind_sources((source,), ("a",), lazy)
    assert lazy.call_count == 2


@pytest.mark.parametrize("sources,requests", [((None, None), ("a", "b")), ((None,), ()), ((), ("a",))])
def test_invalid_source_lanes_fail_before_binding(graph_module, sources, requests):
    module, context, _, _ = graph_module
    context.staged_sfa_graph_key = SimpleNamespace(request_capacity=1)
    lazy = Mock()
    with pytest.raises(ValueError, match="source lanes"):
        module.SFAFullGraph().bind_sources(sources, requests, lazy)
    lazy.assert_not_called()


def test_runner_handoff_does_not_walk_inputs_or_fence_on_live_replay(graph_module, monkeypatch):
    module, context, captures, stream = graph_module
    graph = module.SFAFullGraph()
    x = torch.ones(2)
    output = graph.run(lambda **kw: x, input_ids=x)
    graph.seal(("q2",))
    context.staged_sfa_graph_dummy_run = False
    validate = Mock(wraps=graph.validate_inputs)
    monkeypatch.setattr(graph, "validate_inputs", validate)
    for _ in range(20):
        prepared = graph.prepare_run(input_ids=x)
        assert graph.run(Mock(side_effect=AssertionError("target Python")), prepared=prepared) is output
    validate.assert_not_called()
    assert captures[0][0].replay.call_count == 20
    stream.synchronize.assert_not_called()
    with pytest.raises(RuntimeError, match="address or layout"):
        graph.validate_inputs(input_ids=x.clone())
    assert captures[0][0].replay.call_count == 20


@pytest.mark.parametrize(
    "change", ["consume", "owner", "clear", "key", "context", "entry", "kwargs", "eager", "boolean"]
)
def test_prepared_call_cannot_skip_checks_on_other_calls(graph_module, monkeypatch, change):
    module, context, captures, _ = graph_module
    graph = module.SFAFullGraph()
    x = torch.ones(2)
    graph.run(lambda **kw: x, input_ids=x)
    context.staged_sfa_graph_dummy_run = False
    prepared = graph.prepare_run(input_ids=x)
    kwargs = {"prepared": prepared}
    if change == "consume":
        graph.run(Mock(), **kwargs)
    elif change == "owner":
        graph = module.SFAFullGraph()
    elif change == "clear":
        graph.clear()
    elif change == "key":
        context.staged_sfa_graph_key = "other"
    elif change == "context":
        monkeypatch.setattr(module, "get_forward_context", lambda: SimpleNamespace(**vars(context)))
    elif change == "entry":
        graph.entries["q2"] = module.SFAFullGraphEntry(None, None, prepared.signature)
    elif change == "kwargs":
        kwargs["input_ids"] = x.clone()
    elif change == "boolean":
        kwargs["prepared"] = True
    else:
        context.cudagraph_runtime_mode = "none"
    before = captures[0][0].replay.call_count
    with pytest.raises(RuntimeError):
        graph.run(Mock(), **kwargs)
    assert captures[0][0].replay.call_count == before


def test_capture_uses_prevalidated_kwargs_and_cannot_reuse_after_failure(graph_module):
    module, context, _, _ = graph_module
    graph = module.SFAFullGraph()
    x = torch.ones(1)
    prepared = graph.prepare_run(input_ids=x)
    target = Mock(side_effect=ValueError("capture failed"))
    with pytest.raises(ValueError, match="capture failed"):
        graph.run(target, prepared=prepared)
    target.assert_called_once_with(input_ids=x)
    with pytest.raises(RuntimeError, match="consumed"):
        graph.run(target, prepared=prepared)
    assert not context.capturing and not context.sfa_full_graph_active


def test_tensor_signature_memo_is_identity_based_and_only_per_call(graph_module, monkeypatch):
    module, _, _, _ = graph_module

    class Tensor:
        dtype = "float16"
        device = "npu"
        shape = (2, 3)

        def __init__(self, ptr):
            self.ptr, self.reads = ptr, 0

        def data_ptr(self):
            self.reads += 1
            return self.ptr

        def stride(self):
            return (3, 1)

        def __eq__(self, other):
            raise AssertionError("Do not compare device tensor values")

    monkeypatch.setattr(module.torch, "Tensor", Tensor)
    shared, separate_view = Tensor(10), Tensor(10)
    separate_view.shape = (1, 6)
    inputs = {str(i): {"seq": shared, "kv": separate_view} for i in range(8)}
    first = module.tensor_signature(inputs)
    assert shared.reads == separate_view.reads == 1
    assert first[0][1][0][1] != first[0][1][1][1]  # Same address, different layout.
    shared.ptr = 20
    second = module.tensor_signature(inputs)
    assert shared.reads == separate_view.reads == 2
    assert first != second  # No stale identity-only memo across forwards.


@pytest.mark.parametrize("mutation", ["shape", "stride", "storage"])
def test_same_real_tensor_layout_or_storage_mutation_is_rechecked(graph_module, mutation):
    module, context, _, _ = graph_module
    graph = module.SFAFullGraph()
    value = torch.zeros(2, 2)
    inputs = {str(i): {"shared_metadata": value} for i in range(8)}
    graph.run(lambda: value, graph_inputs=inputs)
    graph.seal(("q2",))
    context.staged_sfa_graph_dummy_run = False
    if mutation == "shape":
        value.resize_(4)
    elif mutation == "stride":
        value.transpose_(0, 1)
    else:
        value.set_(torch.ones(2, 2))
    with pytest.raises(RuntimeError, match="address or layout"):
        graph.validate_inputs(graph_inputs=inputs)


def test_empty_retirement_poll_keeps_failure_guard_and_allocates_no_new_list(graph_module):
    module, _, _, _ = graph_module
    graph = module.SFAFullGraph()
    empty = graph.retired_sources
    for _ in range(3):
        graph.collect_retired_sources()
        assert graph.retired_sources is empty
    graph._submission_failed = True
    with pytest.raises(RuntimeError, match="submission failed"):
        graph.collect_retired_sources()


def test_idle_metadata_group_cannot_merge_different_captured_layouts(graph_module):
    module, context, _, _ = graph_module
    graph = module.SFAFullGraph()
    first, second = torch.ones(4), torch.ones(4)
    inputs = {"a": {"slots": first, "kv_caches": ()}, "b": {"slots": second, "kv_caches": ()}}
    graph.run(lambda: None, graph_inputs=inputs)
    graph.seal((context.staged_sfa_graph_key,))
    graph.validate_idle_metadata(["a"], {"slots": first})
    graph.validate_idle_metadata(["b"], {"slots": second})
    with pytest.raises(RuntimeError, match="layer=b"):
        graph.validate_idle_metadata(["a", "b"], {"slots": first})
    # Clear/recapture must replace the expected layout without a stale memo.
    graph.clear()
    graph.run(lambda: None, graph_inputs={"a": {"slots": second, "kv_caches": ()}})
    graph.seal((context.staged_sfa_graph_key,))
    graph.validate_idle_metadata(["a"], {"slots": second})
    with pytest.raises(RuntimeError, match="changed address or layout"):
        graph.validate_idle_metadata(["a"], {"slots": first})


@pytest.mark.parametrize("mixed", [False, True])
def test_full_graph_signature_includes_physical_c8_storage(graph_module, mixed):
    from sfa_test_support import extract

    module, _, _, _ = graph_module
    path = Path(__file__).resolve().parents[3] / "vllm_ascend/attention/sfa_v1.py"
    namespace = {}
    inputs_for = extract(path, "full_graph_metadata_inputs", namespace)

    class Metadata:
        def __getattr__(self, name):
            return None

    metadata = Metadata()
    metadata.indexer_block_table = torch.zeros(3, 4, dtype=torch.int32)
    metadata.indexer_slot_mapping = torch.full((4,), -1, dtype=torch.long)
    if mixed:
        metadata.indexer_c8_block_table = torch.zeros(3, 4, dtype=torch.int32)
        metadata.indexer_c8_slot_mapping = torch.full((4,), -1, dtype=torch.long)
    inputs = inputs_for(metadata)
    assert ("indexer_c8_block_table" in inputs) == mixed
    assert ("indexer_c8_slot_mapping" in inputs) == mixed
    signature = module.tensor_signature(inputs)
    if mixed:
        for name in ("indexer_c8_block_table", "indexer_c8_slot_mapping"):
            old = getattr(metadata, name)
            setattr(metadata, name, old.clone())
            assert module.tensor_signature(inputs_for(metadata)) != signature
            setattr(metadata, name, old)
        assert module.tensor_signature(inputs_for(metadata)) == signature
