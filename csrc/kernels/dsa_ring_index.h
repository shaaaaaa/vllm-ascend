// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

#ifndef DSA_RING_INLINE
#define DSA_RING_INLINE inline
#endif

namespace dsa_ring {
constexpr uint16_t slot_bits = 0x3fff;
constexpr uint16_t unresolved = 0xffff;

DSA_RING_INLINE uint32_t align_slots(uint32_t count) {
    return (count + 15U) & ~15U;
}

// Emit misses in first-appearance order. The same ordinal directly gives the
// attention index, the indexer copy destination, and the CPU DMA destination.
template<class Tokens, class Mapping, class Entries, class Destinations>
DSA_RING_INLINE uint32_t finish_misses(Tokens queries, Mapping mapping, Entries entries,
    Tokens misses, Destinations destinations, const uint32_t *starts, uint32_t shard_count,
    uint32_t k, uint32_t mtp, uint32_t cursor, const int32_t *split, const bool *active,
    int32_t base, uint32_t block_size, uint32_t world, uint32_t rank, int32_t origin,
    int32_t *kept) {
    const uint32_t width = mtp * k, mask = 2 * width - 1;
    uint32_t n = 0;
    for (uint32_t q = 0; q < mtp; ++q) {
        const uint32_t begin = q * k, seen = 1U << (14 + q);
        uint32_t count = 0;
        for (uint32_t i = 0; active[q] && i < k; ++i) {
            int32_t token = queries.GetValue(begin + i);
            if (token < 0) continue;
            const uint32_t block = static_cast<uint32_t>(token) / block_size;
            if (world > 1 && block % world != rank) continue;
            int32_t position = token;
            if (token < split[q]) {
                const uint32_t shard = static_cast<uint32_t>(token) & (shard_count - 1);
                const uint32_t index = starts[shard] + mapping.GetValue(shard * width + begin + i);
                const uint16_t entry = entries.GetValue(index);
                if (entry == unresolved) {
                    position = (cursor + n) & mask;
                    misses.SetValue(n, token);
                    destinations.SetValue(n++, static_cast<int64_t>(base) * block_size + position);
                } else if ((entry & ~slot_bits) == 0) {
                    position = (cursor + width + entry) & mask;
                } else {
                    if (entry & seen) continue;
                    position = entry & slot_bits;
                }
                const uint16_t flags = entry == unresolved ? 0 : entry & ~slot_bits;
                entries.SetValue(index, static_cast<uint16_t>(flags | seen | position));
            } else if (world > 1) {
                position = origin + (block / world) * block_size + token % block_size;
            }
            queries.SetValue(begin + count++, position);
        }
        kept[q] = count;
        for (uint32_t i = count; i < k; ++i) queries.SetValue(begin + i, active[q] || world > 1 ? -1 : 0);
    }
    return n;
}

}  // namespace dsa_ring
