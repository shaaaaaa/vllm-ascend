// SPDX-License-Identifier: Apache-2.0
// Finish the positional union: emit ordered misses and attention indices together.
// KV and token tags share the same physical ring order.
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

__aicore__ inline void write_tags(GlobalTensor<int32_t> dst, LocalTensor<int32_t> src, uint32_t n) {
    DataCopyPad(dst, src, DataCopyParams{1, static_cast<uint16_t>(n * sizeof(int32_t)), 0, 0});
}

// GM can start at any slot. MTE3 requires an aligned UB source, including
// when the second range of a wrapped append starts in the middle of a UB block.
__aicore__ inline void append_tags(GlobalTensor<int32_t> tags, LocalTensor<int32_t> misses,
    LocalTensor<int32_t> scratch, uint32_t cursor, uint32_t n, uint32_t capacity) {
    if (!n) return;
    const uint32_t first = n < capacity - cursor ? n : capacity - cursor;
    write_tags(tags[cursor], misses, first);
    const uint32_t tail = n - first;
    if (!tail) return;
    uint32_t prefix = (0U - first) & 7U;
    if (prefix > tail) prefix = tail;
    if (prefix) {
        for (uint32_t i = 0; i < prefix; ++i) scratch.SetValue(i, misses.GetValue(first + i));
        fence<HardEvent::S_MTE3>();
        write_tags(tags, scratch, prefix);
    }
    if (tail > prefix) write_tags(tags[prefix], misses[first + prefix], tail - prefix);
}

extern "C" __global__ __aicore__ void dsa_ring_finish_misses_kernel(
    GM_ADDR topk, GM_ADDR boundaries, GM_ADDR row_requests, GM_ADDR table, GM_ADDR state_ids, GM_ADDR generations,
    GM_ADDR ring, GM_ADDR controls, GM_ADDR ids, GM_ADDR headers, GM_ADDR targets, GM_ADDR origins, GM_ADDR selected_counts,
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
        uint32_t starts[8], next = 0;
        load(queries, tensor<int32_t>(topk)[offset], width);
        // A 64 KiB mapping at width=4096/shards=8 exceeds DataCopyPad's uint16 byte length.
        DataCopy(mapping, tensor<int16_t>(maps)[first_shard * width], shards * width);
        for (uint32_t s = 0; s < shards; ++s) {
            starts[s] = next;
            const uint32_t size = scalar(counts, (first_shard + s) * 16);
            if (size) load(assigned[next], prior[(first_shard + s) * width], size);
            next += dsa_ring::align_slots(size);
        }
        fence<HardEvent::MTE2_S>();
        const uint32_t n = dsa_ring::finish_misses(queries, mapping, assigned, misses, destinations, starts, shards,
            k, mtp, cursor, split, active, base, block_size, world, rank, origin, kept);
        const bool update = historical && real && (!warm || n > 0);
        fence<HardEvent::S_MTE3>();
        store(tensor<int32_t>(topk)[offset], queries, width);
        store(tensor<int32_t>(ids)[offset], misses, n);
        store(tensor<int64_t>(targets)[offset], destinations, n);
        if (update) {
            const uint32_t valid = warm ? control.GetValue(ctl + 2) : 0;
            append_tags(tensor<int32_t>(ring)[static_cast<uint64_t>(state) * 2 * width], misses,
                        ebuf.Get<int32_t>(), cursor, n, 2 * width);
            fence<HardEvent::MTE3_S>();
            control.SetValue(ctl, generation);
            control.SetValue(ctl + 1, (cursor + n) & (2 * width - 1));
            control.SetValue(ctl + 2, valid + n < width ? valid + n : width);
            visible(control[ctl]);
        }
        meta.SetValue(r * 16, n);
        meta.SetValue(r * 16 + 1, cursor);
        meta.SetValue(r * 16 + 2, base);
        meta.SetValue(r * 16 + 3, block_size);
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

}  // namespace

namespace vllm_ascend {
void finish_ring_misses(void *stream, const RingPlanLaunch &p, const RingIndexLaunch &x) {
    const uint32_t blocks = p.requests < p.cores ? p.requests : p.cores;
#define GM(p) static_cast<GM_ADDR>(p)
    dsa_ring_finish_misses_kernel<<<blocks, nullptr, stream>>>(
        GM(p.topk), GM(p.boundaries), GM(p.row_requests), GM(p.block_table), GM(p.indices), GM(p.generations),
        GM(p.ring), GM(p.control), GM(p.miss_ids), GM(p.headers), GM(p.slots), GM(p.origins), GM(p.selected_counts),
        GM(x.mapping), GM(x.counts), GM(x.prior), p.requests, p.topk_width, p.mtp, x.shards,
        p.table_stride, p.state_capacity, p.block_size, p.world, p.rank);
#undef GM
}
}  // namespace vllm_ascend
