# Experimental shared-layer retrieval overlap

On `dev-lmy`, the optional overlap schedule retrieves the next
shared-indexer layer's historical Group-0 misses
while the current layer runs value/output projections and MLP. Newly generated
KV still comes from that layer's ordinary pre-compute. Top-k, resident eviction,
Group-1 loading, Mooncake placement and request admission are unchanged.

## Enable and compare

Use the matching full-graph vLLM/LMCache deployment and existing full-graph
configuration. On every target worker:

```bash
export VLLM_ASCEND_SFA_FULL_GRAPH=1
export VLLM_ASCEND_SFA_SHARED_RESIDENT_PLAN=1
export VLLM_ASCEND_SFA_SHARED_RETRIEVAL_OVERLAP=1
```

Use `VLLM_ASCEND_SFA_SHARED_RETRIEVAL_OVERLAP=0` for the serial baseline. Restart
workers between settings; capture topology cannot change in a running worker.
Keep `VLLM_ASCEND_DSA_RESIDENT_EXACT_KERNELS`, model, TP/DP, capture sizes, GC,
performance logging and request workload identical between runs.

By default, target decode full-graph copies use the automatic AIV grid. The native
launcher bounds each kernel by the device's vector-core count and its row capacity.
To cap each copy at 12 AIV cores, set `VLLM_ASCEND_SFA_COPY_MAX_AIV_CORES=12` on D.
A positive unsigned 32-bit integer applies to serial retrieval, adjacent prefetch
and grouped prefetch. Unsetting the variable, zero, or text such as `auto`
selects the automatic grid. Restart D after changing the setting. Each graph
records the grid during capture. This setting uses the existing `max_aiv_cores`
argument in the `dev-lmy` LMCache-Ascend extension. Updating vLLM-Ascend Python
is sufficient when that extension is already installed.

On one idle NPU, compare the 12-core limit against 24 cores and the automatic grid.
The test uses 16 requests, two query rows per request, 16 pieces per prefetch and
1, 410 or 4,096 distinct misses per request. Each pair replays the same KV rows
in alternating order and checks the copied K and PE values outside the timers.

```bash
python -m pytest -q -s --confcutdir=tests/e2e/singlecard -o addopts= \
  tests/e2e/singlecard/test_sfa_retrieval_overlap.py::test_sfa_copy_core_limit
```

`copy_only` measures one layer's gated copy through its join and reports payload GB/s.
`group_1plus3` measures a four-layer graph with registered-host KV and GLM QKV,
V-up and router projections. Positive `paired_saved_us` means the larger grid
finished sooner. `candidate_faster_pairs` counts the eight pairwise comparisons.

## Schedule and integration

### Pack sparse decode KV on the host and upload with DMA

Enable the experimental backend on D workers using the matching LMCache and
LMCache-Ascend checkouts. Build the LMCache-Ascend native extension with CANN
8.5.1. The default for `VLLM_ASCEND_SFA_PREFETCH_HOST_DMA` is `0`.

```bash
export VLLM_ASCEND_SFA_FULL_GRAPH=1
export VLLM_ASCEND_SFA_SHARED_RESIDENT_PLAN=1
export VLLM_ASCEND_SFA_SHARED_RETRIEVAL_OVERLAP=1
export VLLM_ASCEND_SFA_PREFETCH_MULTI_LAYER=1
export VLLM_ASCEND_SFA_PREFETCH_HOST_DMA=1
export VLLM_ASCEND_SFA_HOST_PACK_THREADS=4
export VLLM_ASCEND_SFA_PREFETCH_MAIN_GATE=0
export VLLM_ASCEND_SFA_PREFETCH_LOW_PRIORITY=0
export VLLM_ASCEND_SFA_PREFETCH_PIECES=1
```

The real indexer layer retrieves its own KV inline. At the indexer fork the
graph downloads the rank-local miss IDs, counts and handles to CPU source
tables. The captured host callback wakes a C++ worker. The worker gathers
the selected K/PE rows and issues a variable-length H2D on its own stream
as soon as each layer is packed. The graph scatters each packet from HBM to
that layer's paged slots and records the existing per-layer completion event.
Empty layers send zero payload bytes. The main stream waits for the layer it
is about to consume. The registered source pages stay leased until the root
graph completes. Only the local scatter uses AIV for the three consumer loads.

`VLLM_ASCEND_SFA_HOST_PACK_THREADS` sets the thread limit per rank, including the DMA
submission thread. The default is 4, capped by the worker's CPU affinity. All capture
sizes and layer groups on a rank share the same helpers. Each helper packs a contiguous
range of the selected rows directly into its final region of the pinned packet.
The ranges contain equal numbers of candidates, including when one request supplies
most of the misses. Each participant needs at least 256 KiB of candidate payload
for parallel packing. Packets below 512 KiB use the submission thread alone.
Setting the limit to 1 selects the single-thread packer.

Staging is reused across indexers on a single graph-side stream. For 16 lanes,
4096 candidate rows per lane, BF16 widths 512/64 and three consumers, one arena
uses 216.75 MiB each of HBM and pinned host KV storage per rank, plus host
metadata. Larger capture buckets can serve smaller keys at the same packed width.

The four-rank unit test compares adjacent AIV prefetch, grouped AIV prefetch,
single-thread grouped DMA and grouped DMA with the configured thread limit.
Both DMA captures use the same pinned buffers, HBM staging, transfers and consumer
joins. Twelve balanced rounds report the slowest rank for each arm.
`[HOST_DMA_PACK]` gives the paired group saving from parallel packing.
Separate marked captures provide host wakeup, packing, H2D submission, device
DMA, HBM scatter, per-layer consumer waits and hardware timeline intersections.
The output directory contains the paired samples, per-rank JSON and native
MindStudio profiles. The graph runs GLM-shaped projections, sparse attention,
shared experts and TP/DCP communication. Measure routed MoE and service TPOT
on the full model.

The CPU microbenchmark uses 1,592 rank-local misses per layer and a one-thread
control with contiguous source token IDs. With no thread setting it compares
1/2/4-thread rounds. Setting `VLLM_ASCEND_SFA_HOST_PACK_THREADS=N` compares one
thread with N on identical inputs. A value of 1 measures just the single-thread
packer. `active_threads` reports the number used after affinity and packet-size limits.
Run it in the companion LMCache-Ascend checkout to measure the D host directly.

```bash
c++ -O3 -std=c++17 -pthread tests/native/test_host_dma_pack.cpp \
  csrc/graph/host_dma_pack_team.cpp -o /tmp/test_host_dma_pack
/tmp/test_host_dma_pack --bench
```

Run the four-rank decode comparison in the vllm-ascend checkout.

```bash
GLOO_SOCKET_IFNAME=lo python -m torch.distributed.run --nnodes=1 --nproc-per-node=4 \
  --master-addr=127.0.0.1 --master-port=29617 --module pytest -q -s --disable-warnings \
  --confcutdir=tests/e2e/multicard -o addopts= \
  tests/e2e/multicard/test_sfa_dcp_query_first_npu.py::test_dcp4_host_dma_latency
```

### Give the main decode path priority on CANN 8.5.1

Enable this setting on D with full target graphs, shared resident planning
and shared retrieval overlap. Restart D to capture the new schedule.

```bash
export VLLM_ASCEND_SFA_PREFETCH_MAIN_GATE=1
```

The earlier `VLLM_ASCEND_SFA_PREFETCH_MOE_GATE=1` spelling also selects this
schedule. An explicit `MAIN_GATE` value takes precedence. Update both
vLLM-Ascend and LMCache-Ascend on `dev-lmy`, rebuild the LMCache-Ascend
native extension and restart D. The gate uses CANN 8.5.1 stream-value writes
and waits.

In the default one-layer schedule, the graph forks after producer SFA. The transfer submits its entire
ordered list of K/PE kernels in one native call at capture. Each replay
balances the current batch's live misses across that list. With the main
gate enabled, the default is 8 pieces per transfer, configurable with
`VLLM_ASCEND_SFA_PREFETCH_PIECES`. An explicit value of 1 selects one
indivisible kernel. The default for ordinary overlap is one.

On 910B3 with CANN 8.5.1, native V-up, K-up, the FP32 router and qualified
W8A8 GEMMs (QKV-A, Q-b, O, shared expert up/down) admit the pending FIFO.
The input quantization, TP collectives and routed experts run with admission
closed. Two adjacent capture-event waits before the shared expert share one
grant. The local TP4/DCP4 BF16 exchange also admits copy for 64 heads and
up to 32 query rows with at least 20 free AIVs. Its vector pack and combine
run outside the grant. Set `VLLM_ASCEND_SFA_COPY_MAX_AIV_CORES=20` on D
for the tested split. A consumer's mandatory drain admits only through its
own layer. On query-first consumers the query AllGather rejoins the main
stream before the KV drain.

The eight-piece four-card test alternates event-only and compute admission
on the same four-layer workload, miss IDs and KV addresses. It includes the
real DCP attention, projections, FP32 router, shared-expert MLP and TP
collectives. Routed-expert dispatch, expert computation and combine are outside
this benchmark. It reports the slowest rank per replay, paired time saved
per group and the count of faster pairs.

```bash
GLOO_SOCKET_IFNAME=lo python -m torch.distributed.run --nnodes=1 --nproc-per-node=4 \
  --master-addr=127.0.0.1 --master-port=29517 --module pytest -q -s \
  --confcutdir=tests/e2e/multicard -o addopts= \
  tests/e2e/multicard/test_sfa_dcp_query_first_npu.py::test_dcp4_eight_piece_window_pair
```

A single graph-owned device word admits the FIFO through a consumer ordinal.
Zero closes admission. Each piece waits for its ordinal before launching.
Closing submits one stream-value write. The next foreground instruction can
run while a previously admitted piece finishes. A single ordered copy stream
bounds that tail to one piece. Each KV read follows the corresponding layer's
done event. Stream-value checks and writes replay on device.

### Producer and consumer

To queue all shared consumers as soon as their indexer has produced the
resident plan, add this setting to the D worker's existing overlap configuration
and restart D.

```bash
export VLLM_ASCEND_SFA_PREFETCH_MULTI_LAYER=1
```

The target graph reads the checkpoint's groups of consecutive shared consumers.
For a producer P followed by A, B and C, it captures this device schedule.

```text
main    P publishes plan → fork → compute P → wait A → QKV A → … → wait B → QKV B → … → wait C → QKV C
copy                        └── A(K,PE) → done A → B(K,PE) → done B → C(K,PE) → done C
```

Each transfer uses the producer's fixed selection buffers and the destination
layer's own source pointers and KV planes. Each layer waits on its own event
before its first QKV write. The next full indexer starts a new group. Each
eligible decode step replays one captured target graph.

With the main gate enabled, the indexer submits A, B and C together. A's
consumer drain writes 1, waits for A, then writes zero. B and C use limits 2
and 3 at their respective consumers. These limits keep future-layer pieces
out of a mandatory drain. Every layer uses its own persistent KV planes.
Partially eligible groups keep their existing adjacent-layer schedule.
Setting `VLLM_ASCEND_SFA_PREFETCH_MULTI_LAYER=0` selects that comparison
for all groups. This switch defaults to 0.

The capture log reports `indexer_groups`, `max_consumers_per_indexer` and `qkv_windows`.
To check early completion and isolated per-layer waits on one card, run
the following in the vLLM-Ascend checkout.

```bash
timeout -k 5s 90s python -m pytest -q --confcutdir=tests/e2e/singlecard -o addopts= \
  tests/e2e/singlecard/test_sfa_retrieval_overlap.py -k shared_indexer_prefetch_joins_only_its_layer
```

The registered-host benchmark compares serial, adjacent-layer and group
prefetch on the same payload and can export their separate MindStudio traces.

```bash
python tools/sfa_retrieval_overlap_benchmark.py --lmcache-ascend-dir ../LMCache-Ascend \
  --main-gate --multi-layer --profile-dir group-prefetch-profile
```

For an eligible edge `L0 -> L1` in the ordinary overlapping schedule:

```text
main:      retrieve L0 -> SFA L0 -> record start -> V projection/O projection/MLP -> wait done -> pre L1
transfer:                              wait start -> retrieve L1 -> record done
```

The consumer waits before *any* pre-compute/cache access. Its later serial
retrieval is suppressed. The first group member still retrieves normally;
the final member launches no prefetch. Edges never cross group boundaries.

Eligibility is established at startup for each graph key: matching prepared
transfers, active shared planning, FP16/BF16 warmed query and destination layout,
and the existing cube-only value-projection path (including its token limit).
Ineligible edges retain serial retrieval. Native, staged and eager fallback
retain serial retrieval even when the switch is enabled. A model with no
eligible shared edges gets no transfer stream and no overlap benefit.

The owner holds one transfer stream and start/done events per eligible edge/key.
It captures dependencies inside the root graph. Warm replay executes no new
Python per-layer work, host wait, event polling, metadata copy or request lookup.
It does execute extra device event dependencies; zero device overhead is not
claimed, particularly on all-hit steps.

Layer cache destinations are checked for overlapping byte ranges before capture;
disjoint views of the same storage remain legal. The prefetch-capable post
operator is selected from the startup flag BEFORE initial model compilation.
It resolves the current prepared edge and its fixed cache destinations inside
the opaque operator, just as the existing retrieval operator resolves its
cache state by layer. Its output mutation preserves the model's computation
order; consumer pre-compute also explicitly waits for the transfer. Cache
buffers must not be traced as late-created Python tensor attributes: vLLM's
initial profile compiles before KV initialization and cached callables can
bypass guards afterward. Resident plan read/write tensors remain explicit,
with their existing AOT buffer-reuse handling unchanged. Payload arguments are
retained through synchronized graph cleanup. No extra KV bank is allocated.

Every edge joins before its consumer, so root completion still covers all KV
transfers and protects source leases/pointer-table replacement. Uncertain
capture or replay failure is fail-stop; cleanup synchronizes before releasing
the stream, events or payload owners. Ownership does not rely on Python GC.

## Native qualification first

Enabling overlap runs a small startup capture probe using the same fork/join
helper. Failure aborts preparation; it does not silently revert after partial
submission. This probe verifies dependency replay, **not useful concurrency**.

Run the standalone probe before loading the model:

```bash
timeout 180s python -m pytest --confcutdir=tests/e2e/singlecard -o addopts= \
  tests/e2e/singlecard/test_sfa_retrieval_overlap.py -k native_capture_contract -q
```

Then qualify registered CPU sources, layer-specific K/PE values, changing
selections, zero/full misses, partial chunks, idle lanes, source replacement,
consumer-boundary visibility, alternating graphs, Q1/Q2 and GC disabled:

```bash
export LMCACHE_ASCEND_SOURCE_DIR=/workspace/sqh/LMCache-Ascend
python -m pytest --confcutdir=tests/e2e/singlecard -o addopts= \
  tests/e2e/singlecard/test_sfa_retrieval_overlap.py -q
```

The native suite requires the deployed vLLM-Ascend and LMCache-Ascend extensions.
It does not substitute an HBM-only copy for the real registered-host transfer.
It covers the transfer contract; model output, actual preemption/resumption,
multi-rank collectives and source-lease retirement still need serving parity
qualification using the existing full-graph harness.

## Initial performance experiment

```bash
python tools/sfa_retrieval_overlap_benchmark.py \
  --lmcache-ascend-dir /workspace/sqh/LMCache-Ascend \
  --requests 8 --query-rows 2 --misses 410 \
  --iterations 100 --repeats 6 \
  --profile-dir overlap-traces --json overlap-r8.json
```

This alternates serial/overlap measurement order, first checks exact transfer
contents, and measures four layers of the real graph retrieval plus the serving
`npu_transpose_batchmatmul` cube projection. It reports median/p95 chain durations,
copied bytes and host enqueue time including timing events. It is **not** a
full-forward or serving benchmark: SFA, O-projection, normalization and MoE are
absent. Event timings may include launch starvation; inspect the exported trace
to confirm side-stream retrieval actually overlaps cube execution. Do not sum
overlapping waits and kernels as if they were serial latency.

Repeat with request counts 1 and 16 and misses 0 and 4096. Then compare actual
serving with the switch off/on, including graph fallback and preemption cases.
Measure full-step median/p95, retrieval waits, projection/MLP slowdown, TPOT,
TTFT, throughput, acceptance rate and copied rows. Keep the feature off unless
paired runs show a repeatable overall gain without correctness or tail-latency
regressions. Memory bandwidth contention can offset the overlap benefit.

## Local validation limits

CPU tests exercise real forward methods, strict event ordering, cleanup,
fixed destinations under both AOT functionalization modes, disjoint shared
storage, immutable payload ownership and GC-disabled lifetime. Native tests and
the benchmark are provided but cannot establish NPU correctness or performance
on a CPU-only development host. No measured serving speedup is claimed here.

## Independent audit — 2026-09-24

**Fixed, reproduced defect:** graph-memory profiling cleanup left temporary KV
alive through the overlap topology (and the original per-layer destination
lists, subsequently removed by the capture dispatch fix). The
regression executes the actual Ascend runner cleanup method and checks tensor
weak references with GC disabled; it failed before the fix. Profiling cleanup
now releases those references after synchronized graph cleanup and before the
parent discards temporary KV. Graph-only resets still retain the real layout
for recapture. Release-before-clear and subsequent layout replacement are tested.

The source and ordering audit confirmed:

- The wrapper resolves `layer.mla_attn.impl`; the new post operator uses the
  Ascend implementation and its existing layer-specific `SparseGraphTransfer`.
  Native retrieval reads the current NPU stream when creating its OpCommand.
- LMCache `prepare_sparse_graph_step` resolves the whole ordered target-layer
  source prefix before replay. Overlap does not advance layerwise generators,
  bypass source readiness, or select another LocalCPU/Mooncake loading policy.
- Existing `SFASourceLease` retains actual allocator objects, not only tensor
  views. Consumer joins preserve the existing root completion/retirement order.
- Group-1 reservation/materialization, remote-fill admission, async stores,
  request scheduling, recovery gates and generation invalidation are unchanged.
  This is an audit of integration with those contracts, not exhaustive native
  qualification of every storage/deployment combination.
- Prepared destinations are resolved inside the opaque operator, including
  after initial compilation without KV. Both AOT functionalization versions,
  payload ownership, inactive/full-graph gating, duplicate suppression,
  partial-capture fail-stop and GC-disabled cleanup have CPU regression coverage.
- Disabled captured execution keeps its original device operator sequence.
  Eager Python does have small new attribute/optional-prefetch checks; zero
  eager overhead is not established. Enabled replay adds device event nodes and
  may contend for memory bandwidth. Full-serving speedup remains unmeasured.

Validation after the fix: **1,025 compilation/graph tests passed, 72 skipped**;
**145 standalone recovery tests passed**; **39 focused overlap cases passed**
(the focused cases are included in the graph suite, not additional passes).
Two compilation modules needing an installed vLLM runtime and the Windows Gloo
device tests were excluded. NPU tests remain unrun on this host. Targeted Ruff,
syntax and whitespace checks passed. Matching sibling source snapshots were
used for CPU tests that inspect the vLLM/LMCache integration contracts.

## Capture dispatch correction — 2026-09-24

A startup log showed `rtStreamWaitEvent` error 107024: a captured consumer wait
had no corresponding event record. The original MLA forward selected the new
operator only when a destination list populated during KV initialization was
nonempty. Initial model profiling runs before that initialization; a cached
compiled callable therefore retained the serial post operator even after edges
were prepared. Consumer pre-compute could then wait for a prefetch never launched.

A regression traces the actual MLA forward before KV setup and executes the
cached graph after setup. It failed on the original dispatch. The choice is now
fixed from the startup knob in the MLA constructor, and destinations are resolved
at opaque-operator execution. There are no KV tensor attributes frozen into the
compiled post call. AOT tests exercise both modes with edges installed only
AFTER initial compilation. Startup/capture bookkeeping also rejects a join with
no matching launch before issuing a native wait; priming events outside capture
is not treated as a record in the captured graph. This bookkeeping never runs
on graph replay. Native recapture still requires qualification on the NPU host.
