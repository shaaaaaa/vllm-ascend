// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"
#include "dsa_ring_launch.h"
#define DSA_RING_INLINE __aicore__ inline
#include "dsa_ring_lookup.h"

namespace {
template<class T>
__aicore__ inline AscendC::GlobalTensor<T> global(GM_ADDR address) {
    AscendC::GlobalTensor<T> value;
    value.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(address));
    return value;
}

template<class T>
__aicore__ inline void refresh(AscendC::GlobalTensor<T> &value, uint64_t i) {
    AscendC::DataCacheCleanAndInvalid<T, AscendC::CacheLine::SINGLE_CACHE_LINE,
        AscendC::DcciDst::CACHELINE_OUT>(value[i]);
}

template<class T>
__aicore__ inline T read_scalar(AscendC::GlobalTensor<T> &value, uint64_t i) {
    refresh(value, i);
    return value.GetValue(i);
}

template<AscendC::HardEvent E>
__aicore__ inline void sync_pipe() {
    AscendC::SetFlag<E>(0);
    AscendC::WaitFlag<E>(0);
}

template<class T>
__aicore__ inline void write_prefix(AscendC::GlobalTensor<T> dest, AscendC::LocalTensor<T> src, uint32_t n) {
    if (!n) return;
    const uint32_t bytes = n * sizeof(T);
    if (bytes % 32 == 0) {
        AscendC::DataCopy(dest, src, n);
    } else {
        AscendC::DataCopyParams params{1, static_cast<uint16_t>(bytes), 0, 0};
        AscendC::DataCopyPad(dest, src, params);
    }
}
}  // namespace

extern "C" __global__ __aicore__ void dsa_ring_plan_kernel(
    GM_ADDR topk, GM_ADDR boundaries, GM_ADDR row_requests, GM_ADDR block_table, GM_ADDR indices,
    GM_ADDR generations, GM_ADDR ring, GM_ADDR control, GM_ADDR miss_ids, GM_ADDR headers, GM_ADDR slots,
    GM_ADDR origins, GM_ADDR selected_counts, uint32_t requests, uint32_t k, uint32_t mtp,
    uint32_t table_stride, uint32_t state_capacity, uint32_t block_size, uint32_t world, uint32_t rank) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t width = k * mtp;
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> key_buf, hash_buf, query_buf, miss_buf, slot_buf;
    pipe.InitBuffer(key_buf, 2 * width * sizeof(int32_t));
    pipe.InitBuffer(hash_buf, 4 * width * sizeof(uint16_t));
    pipe.InitBuffer(query_buf, width * sizeof(int32_t));
    pipe.InitBuffer(miss_buf, width * sizeof(int32_t));
    pipe.InitBuffer(slot_buf, width * sizeof(int64_t));
    auto keys = key_buf.Get<int32_t>();
    auto hash = hash_buf.Get<uint16_t>();
    auto queries = query_buf.Get<int32_t>();
    auto misses = miss_buf.Get<int32_t>();
    auto destinations = slot_buf.Get<int64_t>();
    auto top = global<int32_t>(topk), bounds = global<int32_t>(boundaries), rows = global<int32_t>(row_requests);
    auto tables = global<int32_t>(block_table), state_ids = global<int32_t>(indices);
    auto generations_in = global<int64_t>(generations), controls = global<int64_t>(control);
    auto tags = global<int32_t>(ring), tokens = global<int32_t>(miss_ids), meta = global<int32_t>(headers);
    auto physical = global<int64_t>(slots);
    for (uint32_t req = AscendC::GetBlockIdx(); req < requests; req += AscendC::GetBlockNum()) {
        const uint32_t row = req * mtp;
        int32_t split[2] = {}, kept[2] = {};
        bool active[2] = {}, historical = false;
        for (uint32_t q = 0; q < mtp; ++q) {
            active[q] = read_scalar(rows, row + q) == static_cast<int32_t>(req);
            split[q] = read_scalar(bounds, row + q);
            historical |= active[q] && split[q] > 0;
        }
        int32_t state = read_scalar(state_ids, req);
        const int64_t generation = read_scalar(generations_in, req);
        const bool persistent = state >= 0 && static_cast<uint32_t>(state) < state_capacity && generation >= 0;
        const uint64_t state_row = persistent ? static_cast<uint32_t>(state) : state_capacity + req;
        const bool warm = historical && persistent && read_scalar(controls, state_row * 8) == generation;
        const uint32_t cursor = warm ? static_cast<uint32_t>(controls.GetValue(state_row * 8 + 1)) : 0;
        const int32_t base = historical ? read_scalar(tables, static_cast<uint64_t>(req) * table_stride) : 0;
        int32_t origin = 0;
        if (world > 1) {
            auto origin_table = global<int32_t>(origins);
            origin = read_scalar(origin_table, req);
        }
        AscendC::DataCopy(queries, top[static_cast<uint64_t>(req) * width], width);
        if (historical) {
            if (warm) AscendC::DataCopy(keys, tags[state_row * 2 * width], 2 * width);
            else AscendC::Duplicate(keys, static_cast<int32_t>(-1), 2 * width);
            AscendC::Duplicate(hash, static_cast<uint16_t>(0), 4 * width);
            sync_pipe<AscendC::HardEvent::V_S>();
        }
        sync_pipe<AscendC::HardEvent::MTE2_S>();
        const uint32_t n = dsa_ring::plan_rows(keys, hash, queries, misses, destinations, k, mtp, cursor,
            warm, split, active, base, block_size, world, rank, origin, kept);
        sync_pipe<AscendC::HardEvent::S_MTE3>();
        AscendC::DataCopy(top[static_cast<uint64_t>(req) * width], queries, width);
        write_prefix(tokens[static_cast<uint64_t>(req) * width], misses, n);
        write_prefix(physical[static_cast<uint64_t>(req) * width], destinations, n);
        if (historical && persistent && (!warm || n)) {
            AscendC::DataCopy(tags[state_row * 2 * width], keys, 2 * width);
            controls.SetValue(state_row * 8, generation);
            controls.SetValue(state_row * 8 + 1, (cursor + n) % (2 * width));
            refresh(controls, state_row * 8);
        }
        meta.SetValue(req * 16, n);
        meta.SetValue(req * 16 + 1, cursor);
        meta.SetValue(req * 16 + 2, base);
        meta.SetValue(req * 16 + 3, block_size);
        refresh(meta, req * 16);
        if (world > 1) {
            auto counts = global<int32_t>(selected_counts);
            for (uint32_t q = 0; q < mtp; ++q) {
                counts.SetValue((row + q) * 16, kept[q]);
                refresh(counts, (row + q) * 16);
            }
        }
        // Cover every producer that will reuse these buffers on the next request.
        sync_pipe<AscendC::HardEvent::MTE3_MTE2>();
        sync_pipe<AscendC::HardEvent::MTE3_V>();
        sync_pipe<AscendC::HardEvent::MTE3_S>();
    }
}

namespace vllm_ascend {
void launch_dsa_ring_plan(void *stream, const RingPlanLaunch &p) {
    dsa_ring_plan_kernel<<<p.requests < p.cores ? p.requests : p.cores, nullptr, stream>>>(
        static_cast<GM_ADDR>(p.topk), static_cast<GM_ADDR>(p.boundaries), static_cast<GM_ADDR>(p.row_requests),
        static_cast<GM_ADDR>(p.block_table), static_cast<GM_ADDR>(p.indices), static_cast<GM_ADDR>(p.generations),
        static_cast<GM_ADDR>(p.ring), static_cast<GM_ADDR>(p.control), static_cast<GM_ADDR>(p.miss_ids),
        static_cast<GM_ADDR>(p.headers), static_cast<GM_ADDR>(p.slots), static_cast<GM_ADDR>(p.origins),
        static_cast<GM_ADDR>(p.selected_counts), p.requests, p.topk_width, p.mtp, p.table_stride,
        p.state_capacity, p.block_size, p.world, p.rank);
}
}  // namespace vllm_ascend
