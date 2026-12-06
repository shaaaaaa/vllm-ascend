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

// Union has already matched each original position to a sorted entry and its
// previous logical slot. Assign each miss once, in first-appearance order.
template<class Tokens, class Mapping, class Entries, class Destinations>
DSA_RING_INLINE uint32_t assign_slots(Tokens queries, Mapping mapping, Entries entries,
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

// Moving p by n drops old logical slots [0,n). Old survivors and additions
// are already sorted by token in the original union's two output lists.
template<class Tokens, class Slots, class Assigned>
DSA_RING_INLINE uint32_t advance_index(Tokens old_tokens, Slots old_slots, uint32_t old_count,
    Tokens new_tokens, Slots new_positions, uint32_t new_count, Assigned assigned,
    uint32_t width, uint32_t cursor, uint32_t n, Tokens output_tokens, Slots output_slots) {
    const uint32_t mask = 2 * width - 1;
    uint32_t i = 0, j = 0, out = 0;
    while (true) {
        while (i < old_count && static_cast<uint32_t>(old_slots.GetValue(i)) < n) ++i;
        while (j < new_count && assigned.GetValue(new_positions.GetValue(j)) == unresolved) ++j;
        if (i == old_count && j == new_count) break;
        if (j == new_count || (i < old_count && old_tokens.GetValue(i) < new_tokens.GetValue(j))) {
            output_tokens.SetValue(out, old_tokens.GetValue(i));
            output_slots.SetValue(out++, static_cast<int16_t>(old_slots.GetValue(i++) - n));
        } else {
            const uint32_t physical = assigned.GetValue(new_positions.GetValue(j)) & slot_bits;
            output_tokens.SetValue(out, new_tokens.GetValue(j++));
            output_slots.SetValue(out++, static_cast<int16_t>((physical - (cursor + n + width)) & mask));
        }
    }
    return out;
}
}  // namespace dsa_ring
