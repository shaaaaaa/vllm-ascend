# SPDX-License-Identifier: Apache-2.0
"""Capture and compiler contracts for the qualified GLM decode windows."""

import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch
from sfa_test_support import definitions, extract, load_module
from test_sfa_retrieval_overlap import capture_runtime  # noqa: F401

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def decoder(capture_runtime, monkeypatch):  # noqa: F811
    overlap, calls = capture_runtime
    # These tests explicitly exercise the shape guards for candidate slots.
    gate = overlap.CopyGate("cpu", compute_windows=(
        "qkv", "q_b", "o_proj", "shared_up", "shared_down", "dense_up", "dense_down", "dynamic_quant",
        "rms_norm", "add_rms_norm", "muls_add", "swiglu", "tp_allgather", "k_up",
    ))
    gate.soc, gate.cann = "Ascend910B3", "8.5.1"
    gate.pending, gate.free_aiv, gate.local_tp4 = 3, 20, True
    gate.main_stream = torch.npu.current_stream()
    context = NS(sfa_copy_gate=gate)
    native = NS(get_npu_format=lambda tensor: 29 if tensor.dtype == torch.int8 and tensor.shape == (128, 64) else 2)

    def quantize(x):
        calls.append(("quant", gate.open))
        return x.round().to(torch.int8), torch.ones(x.shape[0])

    def matmul(x, weight, scale, *, pertoken_scale, bias, output_dtype):
        calls.append(("matmul", gate.open))
        assert bias is None and output_dtype == torch.bfloat16
        return ((x.float() @ weight.float()) * scale * pertoken_scale[:, None]).to(output_dtype)

    def reduce(x):
        calls.append(("reduce", gate.open))
        return x * 4

    native.npu_dynamic_quant, native.npu_quant_matmul = quantize, matmul
    monkeypatch.setitem(sys.modules, "torch_npu", native)
    monkeypatch.setitem(
        sys.modules,
        "vllm.forward_context",
        NS(is_forward_context_available=lambda: True, get_forward_context=lambda: context),
    )
    monkeypatch.setitem(sys.modules, "vllm.distributed", NS(tensor_model_parallel_all_reduce=reduce))
    windows = load_module(ROOT / "vllm_ascend/compilation/sfa_copy_windows.py", "decoder_windows_test", monkeypatch)
    calls.clear()
    return windows, gate, calls, native


@pytest.mark.parametrize("name", ["o_proj", "shared_up", "shared_down"])
def test_unqualified_device_leaves_projection_and_reduce_closed(decoder, capture_runtime, name):  # noqa: F811
    windows, _, calls, _ = decoder
    gate = capture_runtime[0].CopyGate("cpu")
    gate.pending, gate.free_aiv = 3, 20
    x = torch.ones((16, 128), dtype=torch.bfloat16)
    weight = torch.ones((128, 64), dtype=torch.int8)
    windows.w8a8_with_gate(gate, x, weight, torch.ones(64, dtype=x.dtype), None, name, True)
    assert calls == [("quant", False), ("matmul", False), ("reduce", False)]
    assert not gate.counts


@pytest.mark.parametrize("name", ["o_proj", "shared_up", "shared_down", "qkv", "q_b", "dense_up"])
def test_serving_policy_opens_only_qualified_gemm_body(decoder, capture_runtime, monkeypatch, name):  # noqa: F811
    windows, gate, calls, _ = decoder
    module = capture_runtime[0]
    assert gate.supports_decoder_windows
    monkeypatch.setattr(module.CopyGate, "supports_decoder_windows", property(lambda self: True))
    gate.compute_windows = module.CopyGate("cpu").compute_windows
    assert {"dcp_all_to_all", "vup", "router", "k_up", "shared_input_waits"} <= gate.compute_windows
    assert gate.compute_windows.isdisjoint({"dynamic_quant", "shared_activation_wait", "swiglu", "tp_allgather"})
    x = torch.ones((32, 128), dtype=torch.bfloat16)
    weight = torch.ones((128, 64), dtype=torch.int8)
    result = windows.sfa_decode_w8a8(x, weight, torch.ones(64, dtype=x.dtype), None, name, True)
    torch.testing.assert_close(result, torch.full((32, 64), 512, dtype=x.dtype))
    admitted = name != "dense_up"
    expected = [("quant", False), ("matmul", admitted), ("reduce", False)]
    assert [e for e in calls if e[0] != "gate"] == expected
    assert [e[1] for e in calls if e[0] == "gate"] == ([1, 0] if admitted else [])


@pytest.mark.parametrize("events_only", [False, True])
def test_eight_piece_benchmark_compares_both_shared_expert_policies(
    decoder, capture_runtime, monkeypatch, events_only,  # noqa: F811
):
    windows, gate, _, native = decoder
    module = capture_runtime[0]
    gate.compute_windows = module.EVENT_WINDOWS if events_only else module.DECODE_WINDOWS
    monkeypatch.setitem(sys.modules, "vllm_ascend.compilation.sfa_copy_windows", windows)
    observed = []
    stream = torch.npu.current_stream()
    events = [torch.npu.Event(enable_timing=False) for _ in range(3)]
    monkeypatch.setattr(stream, "wait_event", lambda event: observed.append((events.index(event), gate.open)))

    def project(name):
        def run(x):
            with gate.window(name):
                observed.append((name, gate.open))
                return x + 1, None
        return run

    monkeypatch.setattr(native, "npu_swiglu", lambda x: observed.append(("swiglu", gate.open)) or x * 2, raising=False)
    pipe = NS(shared_experts=[(project("shared_up"), project("shared_down"))], shared_events=[events])
    run = extract(ROOT / "benchmarks/ops/benchmark_sfa_dcp_grouped_prefetch.py", "shared_expert_forward",
                  {"torch": torch, "nullcontext": nullcontext})
    assert run(pipe, 0, 3) == 9
    assert all(event.recorded for event in events)
    assert observed == [(0, True), (1, True), ("shared_up", not events_only), (2, events_only),
                        ("swiglu", False), ("shared_down", not events_only)]


@pytest.mark.parametrize(
    ("rows", "cap", "local", "events"),
    [
        (16, 20, True, [True, ("quant", True), ("matmul", True), False, ("reduce", False)]),
        (20, 20, True, [True, ("quant", True), ("matmul", True), False, ("reduce", False)]),
        (21, 20, True, [("quant", False), True, ("matmul", True), False, ("reduce", False)]),
        (32, 20, False, [("quant", False), True, ("matmul", True), False, ("reduce", False)]),
        (16, 24, True, [True, ("quant", True), False, ("matmul", False), ("reduce", False)]),
        (28, 40, True, [("quant", False), ("matmul", False), ("reduce", False)]),
    ],
)
@pytest.mark.parametrize("projection", ["o_proj", "dense_down", "shared_down"])
def test_projection_closes_copy_window_before_allreduce(decoder, rows, cap, local, events, projection):
    w, gate, calls, _ = decoder
    gate.free_aiv, gate.local_tp4 = 40 - cap, local
    x = torch.arange(rows * 128).reshape(rows, 128).remainder(5).bfloat16()
    weight = torch.arange(128 * 64).reshape(128, 64).remainder(7).to(torch.int8)
    scale = torch.ones(64, dtype=torch.bfloat16)
    value = w.sfa_decode_w8a8(x, weight, scale, None, projection, True)
    assert [entry[1] if entry[0] == "gate" else entry for entry in calls] == events
    torch.testing.assert_close(value, (x.float() @ weight.float()).bfloat16() * 4)
    assert not gate.open


def test_capture_selection_and_exception_close(decoder):
    w, gate, _, _ = decoder
    assert w.current_gate() is gate
    with torch.npu.stream(torch.npu.Stream()):
        assert w.current_gate() is None
    with pytest.raises(ValueError, match="failed"), w.consecutive_windows(gate) as select:
        select("q_b", True)
        assert w.current_gate() is None
        raise ValueError("failed")
    assert not gate.open
    gate.pending = 0
    assert w.current_gate() is None
    gate.pending = 1
    gate.soc = "Ascend910B4"
    assert w.current_gate() is None
    gate.soc, gate.cann = "Ascend910B3", "9.1.0"
    assert w.current_gate() is None


def test_cann_detection_uses_installed_toolkit_when_runtime_has_no_version(capture_runtime, monkeypatch, tmp_path):  # noqa: F811
    module, _ = capture_runtime
    toolkit = tmp_path / "toolkit"
    info = toolkit / (module.platform.machine() + "-linux") / "ascend_toolkit_install.info"
    info.parent.mkdir(parents=True)
    info.write_text("arch=host\nversion=8.5.1.21\n", encoding="utf-8")
    monkeypatch.setenv("ASCEND_HOME_PATH", str(toolkit))
    monkeypatch.setattr(torch.npu, "get_cann_version", Mock(side_effect=RuntimeError("unavailable")), raising=False)
    assert module._cann_version() == "8.5.1.21"
    monkeypatch.setattr(torch.npu, "get_cann_version", lambda *args: "unknown" if not args else "9.1.0")
    assert module._cann_version() == "9.1.0"


def test_qkv_wait_spans_only_supported_projection_and_padded_rows(decoder):
    w, gate, _, _ = decoder
    layer = type("DeepSeekV2FusedQkvAProjLinear", (torch.nn.Module,), {})()
    layer.tp_size, layer.gather_output, layer.bias = 1, False, None
    layer.weight = torch.ones((128, 64), dtype=torch.int8)
    x = torch.ones((21, 128), dtype=torch.bfloat16)
    assert w.join_through_qkv(layer, x[:20])
    assert not w.join_through_qkv(layer, x)
    hook = layer.register_forward_hook(lambda *_: None)
    assert not w.join_through_qkv(layer, x[:20])
    hook.remove()
    gate.pending = 1
    assert not w.join_through_qkv(layer, x[:20])


@pytest.mark.parametrize(
    ("rows", "expected_rms", "expected_residual"), [(10, True, True), (11, True, False), (28, False, False)]
)
def test_norm_and_residual_respect_actual_padded_shape(decoder, rows, expected_rms, expected_residual):
    w, gate, _, native = decoder
    observed = []

    def rms(x, weight, eps):
        observed.append(("rms", gate.open, x.is_contiguous()))
        return (x * weight).clone(), None

    class Kernel:
        def __getitem__(self, grid):
            def launch(x, y, out, scale, n_elements, num_blocks, **kwargs):
                observed.append(("muls_add", gate.open, grid[0]))
                out.copy_(x * scale + y)

            return launch

    native.npu_rms_norm = rms
    prefetch = NS(maybe_prefetch_mlp_weight_postprocess=lambda x: observed.append(("prefetch", gate.open)))
    scope = dict(
        torch=torch,
        current_gate=w.current_gate,
        nullcontext=nullcontext,
        get_weight_prefetch_method=lambda: prefetch,
        get_vectorcore_num=lambda: 40,
        muls_add_kernel=Kernel(),
    )
    definitions(ROOT / "vllm_ascend/ops/layernorm.py", {"forward_oot"}, scope, class_name="AscendRMSNorm")
    muls_add = extract(ROOT / "vllm_ascend/ops/triton/muls_add.py", "muls_add_triton", scope)
    raw = torch.ones((rows, 12288), dtype=torch.bfloat16)[:, ::2]
    norm = NS(weight=torch.full((6144,), 2, dtype=raw.dtype), variance_epsilon=1e-5, bias_loaded=False)
    x = scope["forward_oot"](norm, raw)
    torch.testing.assert_close(muls_add(x, x, scale=2.0), raw * 6)
    assert observed == [
        ("rms", expected_rms, expected_rms),
        ("prefetch", False),
        ("muls_add", expected_residual, min(2 * rows, 40)),
    ]


@pytest.mark.parametrize(("expert_gate", "combined"), [(False, True), (True, False)])
def test_shared_experts_apply_one_tp_reduction_after_the_optional_gate(decoder, expert_gate, combined):
    w, gate, calls, _ = decoder

    class Down(torch.nn.Module):
        def forward(self, x):
            calls.append(("down", gate.open))
            return x * 2, None

    down = type("AscendRowParallelLinear", (Down,), {})()
    down.tp_size, down.custom_op, down.input_is_parallel = 4, None, True
    down.reduce_results, down.bias, down.sfa_copy_projection = False, None, "shared_down"
    hidden = torch.ones((28, 128), dtype=torch.bfloat16)
    experts = NS(down_proj=down, act_fn=lambda x: x, expert_gate=(lambda x: (x * 0, None)) if expert_gate else None)
    ctx = NS(_shared_experts=experts, multistream_overlap_shared_expert=False,
             multistream_overlap_gate=False, _shared_experts_part1=lambda x: x)

    def projection(layer, x, *, reduce):
        assert reduce and layer is down
        calls.append(("combined", gate.open))
        return x * 8

    scope = dict(
        torch=torch,
        F=torch.nn.functional,
        _EXTRA_CTX=NS(moe_comm_type="mc2", flash_comm_v1_enabled=False),
        MoECommType=NS(ALLTOALL="alltoall", MC2="mc2", FUSED_MC2="fused"),
        shared_expert_dp_enabled=lambda: False,
        npu_stream_switch=lambda *args, **kwargs: nullcontext(),
        shared_experts_calculation_stream=lambda: None,
        tagged_projection=w.tagged_projection,
        tp_fits=w.tp_fits,
        current_gate=w.current_gate,
        nullcontext=nullcontext,
        w8a8_projection=projection,
        tensor_model_parallel_all_reduce=w.tensor_model_parallel_all_reduce,
    )
    definitions(
        ROOT / "vllm_ascend/ops/fused_moe/fused_moe.py",
        {"_shared_experts_part2", "_forward_shared_experts"},
        scope,
        class_name="AscendSharedFusedMoE",
    )
    definitions(
        ROOT / "vllm_ascend/ops/fused_moe/fused_moe.py",
        {"_prepare_shared_expert_input", "_finalize_shared_expert_output"}, scope, class_name="AscendFusedMoE",
    )
    ctx._prepare_shared_expert_input = lambda x: scope["_prepare_shared_expert_input"](ctx, x)
    ctx._finalize_shared_expert_output = lambda x: scope["_finalize_shared_expert_output"](ctx, x)
    ctx._shared_experts_part2 = lambda *args, **kwargs: scope["_shared_experts_part2"](ctx, *args, **kwargs)
    evts = NS(before_routed_experts=NS(recorded=True), before_dispatch=None, before_combine=None)
    out = scope["_forward_shared_experts"](ctx, hidden, evts)
    torch.testing.assert_close(out, hidden * (8 if combined else 4))
    assert ("combined", False) in calls if combined else ("reduce", False) in calls
    assert sum(op[0] in {"combined", "reduce"} for op in calls) == 1


@pytest.mark.parametrize(
    ("pending", "flash", "aux", "both_events", "expected"),
    [(3, False, False, True, (True, True, True)),
     (2, False, False, True, (True, True, True)),
     (1, False, False, True, (True, True, True)),
     (0, False, False, True, (False, False, False)),
     (3, True, False, True, (False, False, False)),
     (3, False, True, True, (False, False, False)),
     (3, False, False, False, (False, False, True))],
)
def test_shared_expert_wait_windows_stop_before_quant_and_activation(
    decoder, monkeypatch, capture_runtime, pending, flash, aux, both_events, expected,  # noqa: F811
):
    w, gate, calls, _ = decoder
    gate.compute_windows = capture_runtime[0].CopyGate("cpu").compute_windows
    gate.group_limit, gate.pending = 3, pending
    states = {}
    monkeypatch.setattr(gate.main_stream, "wait_event", lambda event: states.update({event: gate.open}))

    def foreground(x, name):
        assert not gate.open, name
        return x + 1

    ctx = NS(_shared_experts=NS(down_proj=object()), multistream_overlap_shared_expert=False,
             multistream_overlap_gate=aux, _prepare_shared_expert_input=lambda x: x,
             _shared_experts_part1=lambda x: foreground(x, "up"),
             _shared_experts_part2=lambda x, y, tp_reduce: foreground(y, "activation/down"),
             _finalize_shared_expert_output=lambda x: foreground(x, "reduce"))
    scope = dict(torch=torch, nullcontext=nullcontext, current_gate=w.current_gate,
                 _EXTRA_CTX=NS(moe_comm_type="mc2", flash_comm_v1_enabled=flash),
                 MoECommType=NS(ALLTOALL="alltoall", MC2="mc2", FUSED_MC2="fused"),
                 shared_expert_dp_enabled=lambda: True, npu_stream_switch=lambda *a, **kw: nullcontext(),
                 shared_experts_calculation_stream=lambda: None)
    definitions(ROOT / "vllm_ascend/ops/fused_moe/fused_moe.py", {"_forward_shared_experts"}, scope,
                class_name="AscendSharedFusedMoE")
    events = NS(before_routed_experts="routed", before_dispatch="dispatch" if both_events else None,
                before_combine="combine")
    assert scope["_forward_shared_experts"](ctx, 17, events) == 20
    assert tuple(states.get(evt, False) for evt in ("routed", "dispatch", "combine")) == expected
    assert [entry[1] for entry in calls if entry[0] == "gate"] == [3, 0] * (expected[0] + expected[2])


def test_glm_projection_shapes_and_collective_boundary(decoder):
    w, gate, _, _ = decoder
    for rows in (1, 16, 28, 32, 64):
        for k, n in ((6144, 2112), (1536, 12288), (2048, 6144), (6144, 4096), (512, 6144)):
            assert w.small_w8a8_shape(rows, k, n)
    assert not w.small_w8a8_shape(32, 512, 32768)
    assert not w.small_w8a8_shape(65, 1536, 4096)
    assert not w.small_w8a8_shape(16, 129, 4096)
    assert w.tp_fits(gate, 336 * 1024)
    assert not w.tp_fits(gate, 1024 * 1024)
    assert w.projection_name("model.layers.4.mlp.shared_experts.down_proj") == "shared_down"
    assert w.projection_name("model.layers.4.mlp.experts.1.down_proj") is None


@pytest.mark.parametrize(
    ("projection", "reduce", "expected_value"), [("o_proj", True, 512.0), ("q_b", False, 128.0)]
)
def test_compiler_keeps_custom_op_until_capture(decoder, projection, reduce, expected_value):
    from torch.fx.experimental.proxy_tensor import make_fx

    w, gate, calls, _ = decoder
    op = torch.library.custom_op(f"test_sfa_windows::w8a8_{projection}", mutates_args=())(w.sfa_decode_w8a8)
    op.register_fake(w.sfa_decode_w8a8_fake)
    x = torch.ones((28, 128), dtype=torch.bfloat16)
    weight = torch.ones((128, 64), dtype=torch.int8)
    scale = torch.ones(64, dtype=torch.bfloat16)
    model = make_fx(lambda a, b, c: op(a, b, c, None, projection, reduce), tracing_mode="fake")(x, weight, scale)
    assert not calls
    expected = torch.full((28, 64), expected_value, dtype=torch.bfloat16)
    for pending in (0, 3, 0):
        gate.pending = pending
        calls.clear()
        torch.testing.assert_close(model(x, weight, scale), expected)
        assert ("matmul", bool(pending)) in calls
        assert (("reduce", False) in calls) == reduce


def test_fifo_grant_survives_first_consumer_join(decoder, capture_runtime):  # noqa: F811
    w, gate, _, native = decoder
    module, _ = capture_runtime
    gate.pending = 0
    side = torch.npu.Stream()
    data = torch.ones(1, 8)
    edges = tuple(
        module.RetrievalEdge(
            side, NS(request_capacity=1, load=Mock()), (data.clone(),), max_aiv_cores=20, pieces=4, gate=gate
        )
        for _ in range(3)
    )
    group = module.SharedPrefetchGroup(edges)
    group.launch(data, data, data)
    assert [e.transfer.load.call_count for e in edges] == [1] * 3
    assert gate.free_aiv == 20
    activation = torch.ones((1, 512), dtype=torch.bfloat16)
    observed = []

    def activate(x):
        observed.append(gate.open)
        return x.chunk(2, dim=-1)[0]

    native.npu_swiglu = activate
    for index, edge in enumerate(edges):
        edge.join()
        assert gate.pending == 2 - index
        assert (w.current_gate() is gate) == (index < 2)
        w.sfa_decode_swiglu(activation)
        assert not gate.open
    assert observed == [True, True, False]


@pytest.mark.parametrize("is_ep_comm", [False, True])
def test_maybe_pad_and_reduce_executes_once_with_the_copy_window_closed(decoder, is_ep_comm):
    w, _, calls, _ = decoder
    reduce_op = extract(
        ROOT / "vllm_ascend/ops/register_custom_ops.py",
        "_maybe_pad_and_reduce_impl",
        {
            "get_forward_context": lambda: NS(flash_comm_v1_enabled=False),
            "enable_sp_by_pass": lambda: False,
            "tensor_model_parallel_all_reduce": w.tensor_model_parallel_all_reduce,
        },
    )
    x = torch.ones((16, 128), dtype=torch.bfloat16)
    torch.testing.assert_close(reduce_op(x, is_ep_comm), x * 4)
    assert calls == [("reduce", False)]


@pytest.mark.parametrize(
    ("rows", "width", "free", "admitted"),
    [(28, 1024, 20, True), (32, 4096, 20, True), (64, 16384, 20, False), (16, 513, 20, False), (32, 4096, 0, False)],
)
def test_swiglu_tiling_limit(decoder, rows, width, free, admitted):
    w, gate, _, native = decoder
    seen = []

    def activate(x):
        seen.append(gate.open)
        a, b = x.chunk(2, dim=-1)
        return torch.nn.functional.silu(a) * b

    native.npu_swiglu = activate
    gate.free_aiv = free
    x = torch.ones((rows, width), dtype=torch.bfloat16)
    if width % 2:
        # Real SwiGlu rejects this shape. Verify it reaches the original operator with the gate closed.
        with pytest.raises(RuntimeError):
            w.sfa_decode_swiglu(x)
    else:
        torch.testing.assert_close(w.sfa_decode_swiglu(x), torch.nn.functional.silu(x[:, : width // 2]))
    assert seen == [admitted]


@pytest.mark.parametrize("admitted", [False, True])
def test_k_up_materializes_layout_before_opening(decoder, monkeypatch, admitted):
    w, gate, calls, native = decoder
    scope = dict(torch=torch, torch_npu=native, current_gate=w.current_gate, nullcontext=nullcontext)
    k_up = extract(ROOT / "vllm_ascend/attention/sfa_v1.py", "_q_proj_and_k_up_proj", scope)
    hidden = torch.arange(4 * 2 * 48).reshape(4, -1).remainder(5).half()
    impl = NS(
        local_num_heads=2,
        qk_head_dim=48,
        qk_nope_head_dim=32,
        qk_rope_head_dim=16,
        W_UK_T=torch.ones((2, 32, 512), dtype=torch.float16),
        q_proj=lambda x: (x,),
    )
    reference = k_up(impl, hidden)
    if not admitted:
        gate.compute_windows = frozenset({"shared_input_waits"})
    original_bmm = torch.bmm
    def bmm(x, weight):
        assert x.is_contiguous() == admitted
        assert gate.open == admitted
        return original_bmm(x, weight)
    monkeypatch.setattr(torch, "bmm", bmm)
    result = k_up(impl, hidden, prefetch_pending=True)
    assert calls == ([("gate", True), ("gate", False)] if admitted else [])
    torch.testing.assert_close(result, reference)
    assert not gate.open


@pytest.mark.parametrize(("local", "aux", "enabled", "flat"), [
    (True, False, True, True), (False, False, True, False), (True, True, True, False), (True, False, False, False),
])
def test_post_combine_gathers_exact_tp_shards(decoder, local, aux, enabled, flat):
    w, gate, _, _ = decoder
    gate.local_tp4 = local
    if not enabled:
        gate.compute_windows = frozenset({"shared_input_waits"})
    seen = []

    def gather(output, x, group):
        assert group == "tp4"
        seen.append(("tensor" if isinstance(output, torch.Tensor) else "list", gate.open))
        shards = output.chunk(4) if isinstance(output, torch.Tensor) else output
        for rank, chunk in enumerate(shards):
            chunk.copy_(x + rank)

    ns = dict(
        torch=torch,
        current_gate=w.current_gate,
        tp_fits=w.tp_fits,
        dist=NS(all_gather=gather, all_gather_into_tensor=gather),
        get_ascend_config=lambda: NS(multistream_overlap_shared_expert=aux, multistream_overlap_gate=False),
    )
    definitions(
        ROOT / "vllm_ascend/ops/fused_moe/prepare_finalize.py",
        {"finalize"},
        ns,
        class_name="PrepareAndFinalizeWithAll2All",
    )
    x = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.bfloat16)
    ctx = NS(
        tp_size=4,
        num_tokens=7,
        enable_shared_expert_dp=False,
        replace_allreduce=False,
        moe_config=NS(tp_group=NS(device_group="tp4")),
    )
    actual = ns["finalize"](ctx, x, True, (8, 2))
    torch.testing.assert_close(actual, torch.cat([x + i for i in range(4)])[:7])
    assert seen == [("tensor" if flat else "list", flat)]
