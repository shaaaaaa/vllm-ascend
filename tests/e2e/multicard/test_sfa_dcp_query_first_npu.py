# SPDX-License-Identifier: Apache-2.0
"""Real current-KV, sparse H2D and DCP replay parity for overlap schedules."""

import os
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

pytest.importorskip("torch_npu")


@pytest.fixture(scope="module")
def query_first_world():
    world = int(os.environ.get("WORLD_SIZE", "1"))
    root = Path(os.environ.get("LMCACHE_ASCEND_DIR", "../LMCache-Ascend")).resolve()
    if world not in (2, 4, 8):
        pytest.skip("launch with torchrun and 2, 4 or 8 NPUs")
    if not (root / "benchmark/v1/kv_transfer/load_benchmark_utils.py").is_file():
        pytest.skip("set LMCACHE_ASCEND_DIR to the companion checkout")
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    from vllm_ascend.utils import enable_custom_op

    assert enable_custom_op()
    dist.init_process_group("hccl", timeout=timedelta(seconds=120))
    control = dist.new_group(backend="gloo", timeout=timedelta(seconds=120))
    try:
        yield world, control, root
    finally:
        dist.destroy_process_group()


@torch.inference_mode()
@pytest.mark.parametrize("overlap_retrieval", [False, True])
@pytest.mark.parametrize("layout,padding", [("uniform", 0), ("mixed", 1)])
@pytest.mark.parametrize(
    "comparison,query_first",
    [
        ("query-first", False),
        ("prefetch-after-pack", False),
        ("prefetch-after-pack", True),
    ],
)
def test_query_first_group_replay(
    query_first_world, monkeypatch, overlap_retrieval, layout, padding, comparison, query_first
):
    _check_replay(query_first_world, monkeypatch, overlap_retrieval, layout, padding, comparison, query_first)


@torch.inference_mode()
def test_window_gated_dcp_query_first_replay(query_first_world, monkeypatch):
    _check_replay(query_first_world, monkeypatch, True, "mixed", 1, "query-first", True, gated=True)


@torch.inference_mode()
def test_dcp4_grouped_window_latency(query_first_world, monkeypatch, pytestconfig):
    _run_group_window_latency(query_first_world, monkeypatch, pytestconfig.getoption("--dcp-profile-from"))


@torch.inference_mode()
def test_dcp4_eight_piece_window_pair(query_first_world, monkeypatch):
    """Same four-rank group and eight-piece FIFO, alternating only admission policy."""
    _run_group_window_latency(query_first_world, monkeypatch, window_pair_only=True)


@torch.inference_mode()
def test_dcp4_host_dma_latency(query_first_world, monkeypatch, pytestconfig):
    """Paired TP4/DCP4 graph latency, byte parity and per-layer DMA costs."""
    _run_group_window_latency(query_first_world, monkeypatch, host_dma=True,
                              timing_only=pytestconfig.getoption("--dcp-timing-only"))


@torch.inference_mode()
def test_dcp4_staged_scatter_cost(query_first_world, monkeypatch):
    """Match DCP miss rows and slots for isolated hardware kernels and a full four-layer replay."""
    _run_group_window_latency(query_first_world, monkeypatch, host_dma=True, scatter_cost=True)


@torch.inference_mode()
def test_dcp4_abc_transfer(query_first_world, monkeypatch, pytestconfig):
    """Keep the inline indexer and compare adjacent AIV copy, dummy copy and staged ABC DMA."""
    _run_group_window_latency(query_first_world, monkeypatch, host_dma=True, abc_transfer=True,
                              timing_only=pytestconfig.getoption("--dcp-timing-only"))


@torch.inference_mode()
def test_dcp4_full_topk_vs_resident(query_first_world, monkeypatch, pytestconfig):
    """Compare full top-k reload against miss-only AIV, direct and staged DMA with full scratch."""
    steps = pytestconfig.getoption("--dcp-full-topk-steps")
    if steps < 1:
        pytest.fail("--dcp-full-topk-steps must be positive")
    _run_group_window_latency(query_first_world, monkeypatch, host_dma=True, full_topk_steps=steps,
                              full_topk_pages=pytestconfig.getoption("--dcp-full-topk-pages"))


def _run_group_window_latency(query_first_world, monkeypatch, profile_from=None, *, window_pair_only=False,
                              host_dma=False, timing_only=False, full_topk_steps=None, full_topk_pages="permuted",
                              scatter_cost=False, abc_transfer=False):
    world, control, root = query_first_world
    if world != 4:
        pytest.skip("this comparison uses four TP/DCP ranks")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "benchmarks/ops"))
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools"))
    import torch_npu
    from benchmark_sfa_dcp_grouped_prefetch import run_group_latency

    threads = torch.get_num_threads()
    internal_format = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT")
    try:
        torch.set_num_threads(1)
        torch.npu.config.allow_internal_format = True
        run_group_latency(root, control, profile_from, window_pair_only=window_pair_only, host_dma=host_dma,
                          timing_only=timing_only, full_topk_steps=full_topk_steps, full_topk_pages=full_topk_pages,
                          scatter_cost=scatter_cost, abc_transfer=abc_transfer)
    finally:
        torch.set_num_threads(threads)
        if internal_format in (b"enable", b"disable"):
            torch.npu.config.allow_internal_format = internal_format == b"enable"


def _check_replay(query_first_world, monkeypatch, overlap_retrieval, layout, padding, comparison, query_first,
                  *, gated=False):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "benchmarks/ops"))
    from benchmark_sfa_copy_reduction import measure_case
    from benchmark_sfa_dcp_prefetch import prefetch_pipeline
    from benchmark_sfa_dcp_query_first import QueryFirstPipeline

    world, control, root = query_first_world
    args = SimpleNamespace(
        lmcache_ascend_dir=root,
        dcp_size=world,
        rank=dist.get_rank(),
        device=int(os.environ["LOCAL_RANK"]),
        requests=2,
        heads=64 // world,
        layers=4,
        steps=3,
        warmup_steps=1,
        trials=1,
        iterations=1,
        history=4096,
        live_tokens=127,
        overlap=0.9,
        layout=layout,
        padding=padding,
        seed=19,
        resident=False,
        shared_plan=True,
        overlap_retrieval=overlap_retrieval,
        profile_dir=None,
        hidden_size=256,
        q_rank=128,
        qk_nope=128,
        value_dim=128,
        query_first=query_first,
    )
    # measure_case checks eager and three reset/replay cycles, exact planner,
    # retrieved/current KV, attention and local output-projection parity.
    factory = QueryFirstPipeline if comparison == "query-first" else prefetch_pipeline
    if gated:
        from vllm_ascend.compilation.sfa_retrieval_overlap import CopyGate

        def factory(args, inputs, sources, group, candidate):
            pipeline = QueryFirstPipeline(args, inputs, sources, group, candidate)
            if candidate:
                gate = CopyGate(pipeline.device)
                assert len(pipeline.edges) == args.layers - 1
                for edge in pipeline.edges:
                    edge.gate = gate
                    edge.pieces = 16
            return pipeline

    result = measure_case(args, control, pipeline_factory=factory)
    assert result["parity"] == "passed"
    assert all(value > 0 for value in result["slowest_rank_median"].values())
