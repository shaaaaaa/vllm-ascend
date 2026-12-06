// SPDX-License-Identifier: Apache-2.0
// Ring-specific slot assignment and persistence. Token matching is performed by
// DSAResidentShardedUnionKernel before these launches on the same graph stream.
#include "kernel_operator.h"
#include "dsa_ring_launch.h"
#define DSA_RING_INLINE __aicore__ inline
#include "dsa_ring_index.h"

namespace {
using namespace AscendC;

template <class T> __aicore__ inline GlobalTensor<T> tensor(GM_ADDR p) {
    GlobalTensor<T> t;
    t.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(p));
    return t;
}
template <class T> __aicore__ inline void visible(GlobalTensor<T> t) {
    DataCacheCleanAndInvalid<T, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(t);
}
template <class T> __aicore__ inline T scalar(GlobalTensor<T> t, uint64_t i) {
    visible(t[i]);
    return t.GetValue(i);
}
template <HardEvent event> __aicore__ inline void fence() {
    SetFlag<event>(0);
    WaitFlag<event>(0);
}
template <class T> __aicore__ inline void load(LocalTensor<T> dst, GlobalTensor<T> src, uint32_t n) {
    if (!n) return;
    const uint32_t bytes = n * sizeof(T);
    if ((bytes & 31) == 0) DataCopy(dst, src, n);
    else DataCopyPad(dst, src, DataCopyParams{1, static_cast<uint16_t>(bytes), 0, 0}, {});
}
template <class T> __aicore__ inline void store(GlobalTensor<T> dst, LocalTensor<T> src, uint32_t n) {
    if (!n) return;
    const uint32_t bytes = n * sizeof(T);
    if ((bytes & 31) == 0) DataCopy(dst, src, n);
    else DataCopyPad(dst, src, DataCopyParams{1, static_cast<uint16_t>(bytes), 0, 0});
}
using Buffer = TBuf<TPosition::VECCALC>;

extern "C" __global__ __aicore__ void dsa_ring_plan_assign_slots_kernel(
    GM_ADDR topk, GM_ADDR boundaries, GM_ADDR row_requests, GM_ADDR table, GM_ADDR state_ids, GM_ADDR generations,
    GM_ADDR controls, GM_ADDR ids, GM_ADDR headers, GM_ADDR targets, GM_ADDR origins, GM_ADDR selected_counts,
    GM_ADDR maps, GM_ADDR shard_counts, GM_ADDR prior_slots, uint32_t requests, uint32_t k, uint32_t mtp,
    uint32_t shards, uint32_t table_stride, uint32_t state_capacity, uint32_t block_size, uint32_t world, uint32_t rank) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t width = mtp * k;
    TPipe pipe;
    Buffer qbuf, mbuf, ebuf, ibuf, dbuf;
    pipe.InitBuffer(qbuf, width * sizeof(int32_t));
    pipe.InitBuffer(mbuf, shards * width * sizeof(int16_t));
    pipe.InitBuffer(ebuf, (width + 16 * (shards - 1)) * sizeof(uint16_t));
    pipe.InitBuffer(ibuf, width * sizeof(int32_t));
    pipe.InitBuffer(dbuf, width * sizeof(int64_t));
    auto queries = qbuf.Get<int32_t>(), misses = ibuf.Get<int32_t>();
    auto mapping = mbuf.Get<int16_t>();
    auto assigned = ebuf.Get<uint16_t>();
    auto destinations = dbuf.Get<int64_t>();
    auto counts = tensor<int32_t>(shard_counts), meta = tensor<int32_t>(headers);
    auto control = tensor<int64_t>(controls);
    auto prior = tensor<uint16_t>(prior_slots);
    for (uint32_t r = GetBlockIdx(); r < requests; r += GetBlockNum()) {
        const uint32_t row = r * mtp;
        int32_t split[2] = {}, kept[2] = {};
        bool active[2] = {}, historical = false;
        for (uint32_t q = 0; q < mtp; ++q) {
            active[q] = scalar(tensor<int32_t>(row_requests), row + q) == static_cast<int32_t>(r);
            split[q] = scalar(tensor<int32_t>(boundaries), row + q);
            historical |= active[q] && split[q] > 0;
        }
        const int32_t state = scalar(tensor<int32_t>(state_ids), r);
        const int64_t generation = scalar(tensor<int64_t>(generations), r);
        const bool real = state >= 0 && static_cast<uint32_t>(state) < state_capacity && generation >= 0;
        const uint64_t ctl = static_cast<uint64_t>(real ? state : 0) * 8;
        const bool warm = historical && real && scalar(control, ctl) == generation;
        const uint32_t cursor = warm ? control.GetValue(ctl + 1) : 0;
        const int32_t base = historical ? scalar(tensor<int32_t>(table), static_cast<uint64_t>(r) * table_stride) : 0;
        const int32_t origin = world > 1 ? scalar(tensor<int32_t>(origins), r) : 0;
        const uint64_t offset = static_cast<uint64_t>(r) * width;
        const uint64_t first_shard = static_cast<uint64_t>(r) * shards;
        uint32_t starts[8], sizes[8], shard_misses[8], next = 0;
        load(queries, tensor<int32_t>(topk)[offset], width);
        // A 64 KiB mapping at width=4096/shards=8 exceeds DataCopyPad's uint16 byte length.
        DataCopy(mapping, tensor<int16_t>(maps)[first_shard * width], shards * width);
        for (uint32_t s = 0; s < shards; ++s) {
            starts[s] = next;
            sizes[s] = scalar(counts, (first_shard + s) * 16);
            shard_misses[s] = counts.GetValue((first_shard + s) * 16 + 1);
            if (sizes[s]) load(assigned[next], prior[(first_shard + s) * width], sizes[s]);
            next += dsa_ring::align_slots(sizes[s]);
        }
        fence<HardEvent::MTE2_S>();
        const uint32_t n = dsa_ring::assign_slots(queries, mapping, assigned, misses, destinations, starts, shards,
            k, mtp, cursor, split, active, base, block_size, world, rank, origin, kept);
        const bool update = historical && real && (!warm || n > 0);
        fence<HardEvent::S_MTE3>();
        store(tensor<int32_t>(topk)[offset], queries, width);
        store(tensor<int32_t>(ids)[offset], misses, n);
        store(tensor<int64_t>(targets)[offset], destinations, n);
        if (update) {
            for (uint32_t s = 0; s < shards; ++s)
                if (shard_misses[s]) store(prior[(first_shard + s) * width], assigned[starts[s]], sizes[s]);
            control.SetValue(ctl, generation);
            control.SetValue(ctl + 1, (cursor + n) & (2 * width - 1));
            visible(control[ctl]);
        }
        meta.SetValue(r * 16, n);
        meta.SetValue(r * 16 + 1, cursor);
        meta.SetValue(r * 16 + 2, base);
        meta.SetValue(r * 16 + 3, block_size);
        meta.SetValue(r * 16 + 4, update);
        visible(meta[r * 16]);
        if (world > 1) {
            auto dc = tensor<int32_t>(selected_counts);
            for (uint32_t q = 0; q < mtp; ++q) {
                dc.SetValue((row + q) * 16, kept[q]);
                visible(dc[(row + q) * 16]);
            }
        }
        fence<HardEvent::MTE3_MTE2>();
    }
}

// Build the next sorted half in per-request workspace. A later launch packs
// the prefixes, so updating one shard cannot overwrite a sibling's input.
extern "C" __global__ __aicore__ void dsa_ring_advance_index_kernel(
    GM_ADDR state_ids, GM_ADDR state_tokens, GM_ADDR state_slots, GM_ADDR state_counts, GM_ADDR headers,
    GM_ADDR shard_counts, GM_ADDR prior_slots, GM_ADDR new_tokens, GM_ADDR new_positions, GM_ADDR merge_slots,
    uint32_t requests, uint32_t width, uint32_t shards) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    Buffer ot, os, it, ip, ps, out_t, out_s;
    pipe.InitBuffer(ot, width * sizeof(int32_t));
    pipe.InitBuffer(os, width * sizeof(int16_t));
    pipe.InitBuffer(it, width * sizeof(int32_t));
    pipe.InitBuffer(ip, width * sizeof(int16_t));
    pipe.InitBuffer(ps, width * sizeof(uint16_t));
    pipe.InitBuffer(out_t, width * sizeof(int32_t));
    pipe.InitBuffer(out_s, width * sizeof(int16_t));
    auto counts = tensor<int32_t>(shard_counts), meta = tensor<int32_t>(headers);
    auto resident_counts = tensor<int32_t>(state_counts);
    for (uint32_t b = GetBlockIdx(); b < requests * shards; b += GetBlockNum()) {
        const uint32_t req = b / shards;
        if (!scalar(meta, req * 16 + 4)) continue;
        const uint32_t state = scalar(tensor<int32_t>(state_ids), req);
        const uint64_t entry = (static_cast<uint64_t>(state) * shards + b % shards) * 16;
        const uint32_t current = scalar(counts, b * 16);
        const uint32_t added = counts.GetValue(b * 16 + 1), old = counts.GetValue(b * 16 + 3);
        const uint64_t prior_offset = static_cast<uint64_t>(state) * (width + 16 * (shards - 1))
            + (old ? scalar(resident_counts, entry + 1) : 0);
        const uint64_t offset = static_cast<uint64_t>(b) * width;
        const uint32_t n = meta.GetValue(req * 16), cursor = meta.GetValue(req * 16 + 1);
        auto tokens = ot.Get<int32_t>(), additions = it.Get<int32_t>(), dst = out_t.Get<int32_t>();
        auto slots = os.Get<int16_t>(), positions = ip.Get<int16_t>(), dst_slots = out_s.Get<int16_t>();
        auto resolved = ps.Get<uint16_t>();
        load(tokens, tensor<int32_t>(state_tokens)[prior_offset], old);
        load(slots, tensor<int16_t>(state_slots)[prior_offset], old);
        load(additions, tensor<int32_t>(new_tokens)[offset], added);
        load(positions, tensor<int16_t>(new_positions)[offset], added);
        if (added) load(resolved, tensor<uint16_t>(prior_slots)[offset], current);
        fence<HardEvent::MTE2_S>();
        const uint32_t size = dsa_ring::advance_index(tokens, slots, old, additions, positions, added, resolved,
            width, cursor, n, dst, dst_slots);
        fence<HardEvent::S_MTE3>();
        store(tensor<int32_t>(new_tokens)[offset], dst, size);
        store(tensor<int16_t>(merge_slots)[offset], dst_slots, size);
        counts.SetValue(b * 16 + 4, size);
        visible(counts[b * 16]);
        fence<HardEvent::MTE3_S>();
    }
}

extern "C" __global__ __aicore__ void dsa_ring_store_index_kernel(
    GM_ADDR state_ids, GM_ADDR state_tokens, GM_ADDR state_slots, GM_ADDR state_counts, GM_ADDR headers,
    GM_ADDR shard_counts, GM_ADDR new_tokens, GM_ADDR merge_slots, uint32_t requests, uint32_t width, uint32_t shards) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    Buffer t, s;
    pipe.InitBuffer(t, width * sizeof(int32_t));
    pipe.InitBuffer(s, width * sizeof(int16_t));
    auto counts = tensor<int32_t>(shard_counts), persistent = tensor<int32_t>(state_counts);
    for (uint32_t b = GetBlockIdx(); b < requests * shards; b += GetBlockNum()) {
        const uint32_t req = b / shards, shard = b % shards;
        if (!scalar(tensor<int32_t>(headers), req * 16 + 4)) continue;
        const uint32_t state = scalar(tensor<int32_t>(state_ids), req);
        const uint32_t size = scalar(counts, b * 16 + 4);
        uint32_t start = 0;
        for (uint32_t j = b - shard; j < b; ++j) start += dsa_ring::align_slots(scalar(counts, j * 16 + 4));
        const uint64_t dst = static_cast<uint64_t>(state) * (width + 16 * (shards - 1)) + start;
        const uint64_t offset = static_cast<uint64_t>(b) * width;
        if (size) {
            auto tokens = t.Get<int32_t>();
            auto slots = s.Get<int16_t>();
            load(tokens, tensor<int32_t>(new_tokens)[offset], size);
            load(slots, tensor<int16_t>(merge_slots)[offset], size);
            fence<HardEvent::MTE2_MTE3>();
            store(tensor<int32_t>(state_tokens)[dst], tokens, size);
            store(tensor<int16_t>(state_slots)[dst], slots, size);
            fence<HardEvent::MTE3_MTE2>();
        }
        const uint64_t info = (static_cast<uint64_t>(state) * shards + shard) * 16;
        persistent.SetValue(info, size);
        persistent.SetValue(info + 1, start);
        visible(persistent[info]);
    }
}
}  // namespace

namespace vllm_ascend {
void launch_sorted_ring_plan(void *stream, const RingPlanLaunch &p, const RingIndexLaunch &x, bool assign) {
    const uint32_t width = p.topk_width * p.mtp;
    const uint32_t request_blocks = p.requests < p.cores ? p.requests : p.cores;
    const uint32_t shard_blocks = p.requests * x.shards < p.cores ? p.requests * x.shards : p.cores;
#define GM(p) static_cast<GM_ADDR>(p)
    if (assign) {
        dsa_ring_plan_assign_slots_kernel<<<request_blocks, nullptr, stream>>>(
            GM(p.topk), GM(p.boundaries), GM(p.row_requests), GM(p.block_table), GM(p.indices), GM(p.generations),
            GM(p.control), GM(p.miss_ids), GM(p.headers), GM(p.slots), GM(p.origins), GM(p.selected_counts),
            GM(x.mapping), GM(x.counts), GM(x.prior), p.requests, p.topk_width, p.mtp, x.shards,
            p.table_stride, p.state_capacity, p.block_size, p.world, p.rank);
        return;
    }
    dsa_ring_advance_index_kernel<<<shard_blocks, nullptr, stream>>>(
        GM(p.indices), GM(p.ring), GM(x.state_slots), GM(x.state_counts), GM(p.headers), GM(x.counts),
        GM(x.prior), GM(x.new_tokens), GM(x.new_positions), GM(x.merge_slots), p.requests, width, x.shards);
    dsa_ring_store_index_kernel<<<shard_blocks, nullptr, stream>>>(
        GM(p.indices), GM(p.ring), GM(x.state_slots), GM(x.state_counts), GM(p.headers), GM(x.counts),
        GM(x.new_tokens), GM(x.merge_slots), p.requests, width, x.shards);
#undef GM
}
}  // namespace vllm_ascend
