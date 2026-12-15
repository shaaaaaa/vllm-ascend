// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <stdint.h>

namespace vllm_ascend {

// Only launch-time constants. Sequence lengths and ownership stay on device.
struct ResidentIndexerConfig {
    uint32_t batch, columns, tableStride;
    uint32_t rows, keyStride, scaleStride;
    uint32_t blockSize, logicalPages, bundleWidth;
    uint32_t tableCores, storeCores;
    bool wideSlots, hasScale;
};

// Choose m and s such that (x * m) >> s == x / width for every valid block.
// The first bound keeps the signed product representable. The second keeps
// the reciprocal's rounding error smaller than 1/width, including exact multiples.
inline uint32_t indexer_divisor(uint32_t width, uint32_t pages, uint32_t &shift)
{
    shift = 0;
    if (!width || !pages) return 0;
    const uint64_t last = pages - 1;
    for (uint32_t bits = 1; bits <= 30; ++bits) {
        const uint64_t scale = uint64_t{1} << bits;
        const uint64_t m = (scale + width - 1) / width;
        if (last * m > 0x7fffffffU) break;
        if (last * (m * width - scale) < scale) {
            shift = bits;
            return static_cast<uint32_t>(m);
        }
    }
    return 0;
}

void dsa_store_indexer_kv_impl(
    void* stream, void* keys, void* scales, void* keyCache, void* scaleCache,
    void* slots, void* owners, void* table, void* lengths, void* lookup,
    void* output, const ResidentIndexerConfig &cfg);
}  // namespace vllm_ascend
