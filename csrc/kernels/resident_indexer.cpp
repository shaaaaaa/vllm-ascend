// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"
#include "resident_indexer.h"

namespace {
using I32 = AscendC::LocalTensor<int32_t>;
using G32 = AscendC::GlobalTensor<int32_t>;
constexpr uint32_t kTile = 1024;
constexpr uint32_t kMaxWidth = 1024;
constexpr uint32_t kEntryWords = 4;  // (base, stride) as two int64 values
constexpr uint32_t kMapWords = 2 * kMaxWidth * kEntryWords;
constexpr uint32_t kKeyDim = 128;

template <AscendC::HardEvent event>
__aicore__ inline void Sync()
{
    const int32_t id = static_cast<int32_t>(GetTPipePtr()->FetchEventID(event));
    AscendC::SetFlag<event>(id);
    AscendC::WaitFlag<event>(id);
}

template <typename T>
__aicore__ inline T Fresh(__gm__ T* ptr, uint32_t index)
{
    AscendC::GlobalTensor<T> item;
    item.SetGlobalBuffer(ptr + index, 1);
    // Slots, owners and lengths can change at the same GM address on every replay.
    AscendC::DataCacheCleanAndInvalid<T, AscendC::CacheLine::SINGLE_CACHE_LINE,
        AscendC::DcciDst::CACHELINE_OUT>(item);
    return item.GetValue(0);
}

__aicore__ inline void ReadWords(I32 dst, G32 src, uint32_t count)
{
    AscendC::DataCopyParams params{1, static_cast<uint16_t>(count * sizeof(int32_t)), 0, 0};
    AscendC::DataCopyPad(dst, src, params, {});
}

__aicore__ inline void WriteWords(G32 dst, I32 src, uint32_t count)
{
    AscendC::DataCopyParams params{1, static_cast<uint16_t>(count * sizeof(int32_t)), 0, 0};
    AscendC::DataCopyPad(dst, src, params);
}

// Dense int32 maps are kept for compatibility. The serving map is immutable
// and has just one int64 (base, stride) pair per plane and bundle child.
__aicore__ inline int32_t Page(G32 map, uint32_t block, uint32_t plane,
                               uint32_t pages, uint32_t width)
{
    if (!width) return map.GetValue(plane * pages + block);
    const uint32_t parent = block / width;
    const uint32_t entry = (plane * width + block - parent * width) * kEntryWords;
    return map.GetValue(entry) + static_cast<int32_t>(parent) * map.GetValue(entry + 2);
}

// Each core handles its share of the *live* pages of a request. The fixed
// output stride is only for the downstream attention ABI. Never clear its tail.
class IndexerTable {
public:
    __aicore__ inline void Run(AscendC::TPipe &pipe, G32 table, G32 out, G32 map,
        __gm__ int32_t* lengths, uint32_t batch, uint32_t cols, uint32_t stride,
        uint32_t blockSize, uint32_t pages, uint32_t width, uint32_t planes,
        uint32_t cores, uint32_t multiplier, uint32_t shift)
    {
        const uint32_t id = AscendC::GetBlockIdx();
        const uint32_t lane = id / batch;
        const uint32_t first = id % batch;
        const uint32_t workers = 1 + (cores - 1 - first) / batch;
        pipe.InitBuffer(work_, (10 * kTile + kMapWords) * sizeof(int32_t));
        auto work = work_.Get<int32_t>();
        auto input = work;
        auto key = work[kTile];
        auto scale = work[2 * kTile];
        auto lut = work[10 * kTile];
        bool loaded = false;
        for (uint32_t request = first; request < batch; request += cores) {
            const int32_t seq = Fresh(lengths, request);
            if (seq <= 0) continue;
            const uint32_t used = (static_cast<uint32_t>(seq) - 1) / blockSize + 1;
            const uint32_t count = used < cols ? used : cols;
            // Boundaries are cache-line aligned within a row. A short final
            // piece uses an exact byte count, even with a strided input table.
            const uint32_t share = ((count + workers - 1) / workers + 15) & ~15U;
            const uint32_t begin = lane * share;
            if (begin >= count) continue;
            const uint32_t stop = begin + share < count ? begin + share : count;
            if (multiplier && !loaded) {
                ReadWords(lut, map, planes * width * kEntryWords);
                loaded = true;
            }
            for (uint32_t start = begin; start < stop; start += kTile) {
                const uint32_t n = stop - start < kTile ? stop - start : kTile;
                ReadWords(input, table[request * stride + start], n);
                if (multiplier) {
                    Sync<AscendC::HardEvent::MTE2_V>();
                    Translate(work, lut, width, pages, planes, multiplier, shift, (n + 63) & ~63U);
                    Sync<AscendC::HardEvent::V_MTE3>();
                } else {
                    // Legacy dense map or unusually large layouts outside the
                    // bounded vector divider. Keep the same exact-length limit.
                    Sync<AscendC::HardEvent::MTE2_S>();
                    for (uint32_t i = 0; i < n; ++i) {
                        const int32_t block = input.GetValue(i);
                        const int32_t pad = block < 0 ? block : -1;
                        const bool ok = static_cast<uint32_t>(block) < pages;
                        key.SetValue(i, ok ? Page(map, block, 0, pages, width) : pad);
                        if (planes == 2) scale.SetValue(i, ok ? Page(map, block, 1, pages, width) : pad);
                    }
                    Sync<AscendC::HardEvent::S_MTE3>();
                }
                const uint32_t offset = request * cols + start;
                WriteWords(out[offset], key, n);
                if (planes == 2) WriteWords(out[batch * cols + offset], scale, n);
                // Do not reuse the tile until MTE3 has consumed both outputs.
                if (start + kTile < stop || request + cores < batch) AscendC::PipeBarrier<PIPE_ALL>();
            }
        }
    }

private:
    __aicore__ inline void Translate(I32 work, I32 lut, uint32_t width, uint32_t pages,
        uint32_t planes, uint32_t multiplier, uint32_t shift, uint32_t n)
    {
        auto input = work;
        auto safe = work[3 * kTile];
        auto parent = work[4 * kTile];
        auto offset = work[5 * kTile];
        auto base = work[6 * kTile];
        auto stride = work[7 * kTile];
        auto temp = work[8 * kTile];
        auto valid = work[9 * kTile].ReinterpretCast<uint8_t>();

        // Clamp before gathering even on invalid/padded lanes. Preserve
        // negative sentinels and turn out-of-bounds positive IDs into -1.
        AscendC::Maxs(safe, input, int32_t{0}, n);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mins(safe, safe, static_cast<int32_t>(pages - 1), n);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Compare(valid, input, safe, AscendC::CMPMODE::EQ, n);
        AscendC::Muls(parent, safe, static_cast<int32_t>(multiplier), n);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mins(input, input, int32_t{-1}, n);
        AscendC::ShiftRight(parent, parent, static_cast<int32_t>(shift), n);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(temp, parent, static_cast<int32_t>(width), n);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sub(offset, safe, temp, n);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(offset, offset, static_cast<int32_t>(kEntryWords * sizeof(int32_t)), n);
        AscendC::PipeBarrier<PIPE_V>();
        // K and scale share the quotient and remainder. Offsets for Gather are bytes.
        for (uint32_t p = 0; p < planes; ++p) {
            const uint32_t bytes = p * width * kEntryWords * sizeof(int32_t);
            auto result = work[(p + 1) * kTile];
            AscendC::Gather(base, lut, offset.ReinterpretCast<uint32_t>(), bytes, n);
            AscendC::Gather(stride, lut, offset.ReinterpretCast<uint32_t>(), bytes + 8U, n);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(temp, parent, stride, n);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(temp, temp, base, n);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Select(result.ReinterpretCast<float>(), valid, temp.ReinterpretCast<float>(),
                input.ReinterpretCast<float>(), AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
            AscendC::PipeBarrier<PIPE_V>();
        }
    }

    AscendC::TBuf<AscendC::TPosition::VECCALC> work_;
};

// Each writer handles a few current tokens. MTE3 stores the two-byte scale
// exactly, so adjacent rows written by other cores never share a scalar store.
__aicore__ inline void Store(AscendC::TPipe &pipe, G32 map,
    __gm__ uint8_t* keys, __gm__ uint8_t* scales,
    __gm__ uint8_t* keyCache, __gm__ uint8_t* scaleCache,
    __gm__ int32_t* slots, __gm__ int32_t* owners,
    uint32_t rows, uint32_t keyStride, uint32_t scaleStride, uint32_t blockSize,
    uint32_t pages, uint32_t width, uint32_t first, uint32_t writers,
    bool wideSlots, bool hasScale)
{
    const uint32_t bytes = hasScale ? kKeyDim : kKeyDim * 2;
    AscendC::TBuf<AscendC::TPosition::VECCALC> storage;
    pipe.InitBuffer(storage, 2 * kKeyDim + 32);
    auto key = storage.Get<uint8_t>();
    auto scale = key[2 * kKeyDim];
    AscendC::GlobalTensor<uint8_t> src, dst;
    const AscendC::DataCopyParams halfWord{1, 2, 0, 0};
    for (uint32_t row = first; row < rows; row += writers) {
        if (owners && Fresh(owners, row) < 0) continue;
        const int64_t slot = wideSlots ? Fresh(reinterpret_cast<__gm__ int64_t*>(slots), row)
                                       : static_cast<int64_t>(Fresh(slots, row));
        if (slot < 0 || static_cast<uint64_t>(slot) >= static_cast<uint64_t>(pages) * blockSize) continue;
        const uint32_t block = static_cast<uint32_t>(slot) / blockSize;
        const uint32_t token = static_cast<uint32_t>(slot) % blockSize;
        const int32_t keyPage = Page(map, block, 0, pages, width);
        const int32_t scalePage = hasScale ? Page(map, block, 1, pages, width) : 0;
        if (keyPage < 0 || scalePage < 0) continue;

        src.SetGlobalBuffer(keys + static_cast<uint64_t>(row) * keyStride, bytes);
        AscendC::DataCopy(key, src, bytes);
        if (hasScale) {
            src.SetGlobalBuffer(scales + static_cast<uint64_t>(row) * scaleStride, 2);
            AscendC::DataCopyPad(scale, src, halfWord, {});
        }
        Sync<AscendC::HardEvent::MTE2_MTE3>();
        const uint64_t keyRow = static_cast<uint64_t>(keyPage) * blockSize + token;
        dst.SetGlobalBuffer(keyCache + keyRow * bytes, bytes);
        AscendC::DataCopy(dst, key, bytes);
        if (hasScale) {
            const uint64_t scaleRow = static_cast<uint64_t>(scalePage) * blockSize + token;
            dst.SetGlobalBuffer(scaleCache + scaleRow * 2, 2);
            AscendC::DataCopyPad(dst, scale, halfWord);
        }
        if (row + writers < rows) Sync<AscendC::HardEvent::MTE3_MTE2>();
    }
}
}  // namespace

extern "C" __global__ __aicore__ void dsa_store_indexer_kv_kernel(
    __gm__ uint8_t* keys, __gm__ uint8_t* scales,
    __gm__ uint8_t* keyCache, __gm__ uint8_t* scaleCache,
    __gm__ int32_t* slots, __gm__ int32_t* owners, __gm__ int32_t* table,
    __gm__ int32_t* lengths, __gm__ int32_t* lookup, __gm__ int32_t* output,
    uint32_t batch, uint32_t cols, uint32_t tableStride, uint32_t rows,
    uint32_t keyStride, uint32_t scaleStride, uint32_t blockSize, uint32_t pages,
    uint32_t width, uint32_t tableCores, uint32_t wideSlots, uint32_t hasScale,
    uint32_t multiplier, uint32_t shift)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::TPipe pipe;
    G32 map;
    map.SetGlobalBuffer(lookup, (1 + hasScale) * (width ? width * kEntryWords : pages));
    const uint32_t id = AscendC::GetBlockIdx();
    if (id < tableCores) {
        G32 logical, physical;
        logical.SetGlobalBuffer(table, (batch - 1) * tableStride + cols);
        physical.SetGlobalBuffer(output, (1 + hasScale) * batch * cols);
        IndexerTable op;
        op.Run(pipe, logical, physical, map, lengths, batch, cols, tableStride,
               blockSize, pages, width, 1 + hasScale, tableCores, multiplier, shift);
    } else {
        Store(pipe, map, keys, scales, keyCache, scaleCache, slots, owners,
              rows, keyStride, scaleStride, blockSize, pages, width,
              id - tableCores, AscendC::GetBlockNum() - tableCores, wideSlots, hasScale);
    }
}

namespace vllm_ascend {
void dsa_store_indexer_kv_impl(
    void* stream, void* keys, void* scales, void* keyCache, void* scaleCache,
    void* slots, void* owners, void* table, void* lengths, void* lookup,
    void* output, const ResidentIndexerConfig &cfg)
{
    uint32_t shift = 0;
    const uint32_t multiplier = cfg.bundleWidth <= kMaxWidth
        ? indexer_divisor(cfg.bundleWidth, cfg.logicalPages, shift) : 0;
    dsa_store_indexer_kv_kernel<<<cfg.tableCores + cfg.storeCores, nullptr, stream>>>(
        static_cast<uint8_t*>(keys), static_cast<uint8_t*>(scales),
        static_cast<uint8_t*>(keyCache), static_cast<uint8_t*>(scaleCache),
        static_cast<int32_t*>(slots), static_cast<int32_t*>(owners),
        static_cast<int32_t*>(table), static_cast<int32_t*>(lengths),
        static_cast<int32_t*>(lookup), static_cast<int32_t*>(output),
        cfg.batch, cfg.columns, cfg.tableStride, cfg.rows, cfg.keyStride, cfg.scaleStride,
        cfg.blockSize, cfg.logicalPages, cfg.bundleWidth, cfg.tableCores,
        cfg.wideSlots, cfg.hasScale, multiplier, shift);
}
}  // namespace vllm_ascend
