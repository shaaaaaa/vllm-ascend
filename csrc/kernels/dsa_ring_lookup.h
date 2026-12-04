// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

#ifndef DSA_RING_INLINE
#define DSA_RING_INLINE inline
#endif

namespace dsa_ring {
// A 16-bit entry holds slot+1 (at most 8192) and the two MTP query membership bits.
constexpr uint32_t slot_mask = 0x3fff;

template<class Keys, class Hash>
DSA_RING_INLINE uint32_t find_token(Keys &keys, Hash &hash, uint32_t mask, int32_t token) {
    uint32_t h = static_cast<uint32_t>(token);
    h = (h ^ (h >> 16)) * 0x7feb352dU;
    h = (h ^ (h >> 15)) & mask;
    while (true) {
        const uint32_t value = hash.GetValue(h) & slot_mask;
        if (!value || keys.GetValue(value - 1) == token) return h;
        h = (h + 1) & mask;
    }
}

// Scratch and hash are local to this request. The caller clears hash before planning.
// Inputs are stable for the duration of the graph and are remapped in place.
template<class Keys, class Hash, class Tokens, class Slots>
DSA_RING_INLINE uint32_t plan_rows(Keys &keys, Hash &hash, Tokens &queries, Tokens &miss_ids,
                                  Slots &miss_slots, uint32_t topk, uint32_t mtp, uint32_t cursor,
                                  bool warm, const int32_t *boundaries, const bool *active,
                                  int32_t first_block, int32_t block_size, uint32_t world, uint32_t rank,
                                  int32_t live_origin, int32_t *kept) {
    const uint32_t width = topk * mtp;
    const uint32_t ring_mask = 2 * width - 1, hash_mask = 4 * width - 1;
    if (warm) {
        for (uint32_t i = 0; i < width; ++i) {
            const uint32_t slot = (cursor + width + i) & ring_mask;
            const int32_t token = keys.GetValue(slot);
            if (token >= 0) hash.SetValue(find_token(keys, hash, hash_mask, token), slot + 1);
        }
    }
    uint32_t misses = 0;
    for (uint32_t q = 0; q < mtp; ++q) {
        int32_t count = 0;
        const uint32_t begin = q * topk, seen = 1U << (14 + q);
        if (active[q]) {
            for (uint32_t i = 0; i < topk; ++i) {
                int32_t token = queries.GetValue(begin + i);
                if (token < 0) continue;
                const uint32_t block = static_cast<uint32_t>(token) / block_size;
                if (world > 1 && block % world != rank) continue;
                int32_t position = token;
                if (token < boundaries[q]) {
                    const uint32_t h = find_token(keys, hash, hash_mask, token);
                    uint32_t entry = hash.GetValue(h);
                    if (entry & seen) continue;
                    if (!entry) {
                        const uint32_t slot = (cursor + misses) & ring_mask;
                        keys.SetValue(slot, token);
                        miss_ids.SetValue(misses, token);
                        miss_slots.SetValue(misses, static_cast<int64_t>(first_block) * block_size + slot);
                        ++misses;
                        entry = slot + 1;
                    }
                    position = (entry & slot_mask) - 1;
                    hash.SetValue(h, entry | seen);
                } else if (world > 1) {
                    position = live_origin + static_cast<int32_t>(block / world) * block_size + token % block_size;
                }
                queries.SetValue(begin + count++, position);
            }
        }
        kept[q] = count;
        for (uint32_t i = count; i < topk; ++i) queries.SetValue(begin + i, active[q] || world > 1 ? -1 : 0);
    }
    return misses;
}
}  // namespace dsa_ring
