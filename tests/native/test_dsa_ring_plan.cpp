// SPDX-License-Identifier: Apache-2.0
// Exercise the same lookup loop as the AscendC kernel against an independent map.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "../../csrc/kernels/dsa_ring_lookup.h"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <map>
#include <random>
#include <set>
#include <vector>

template<class T> struct Buffer : std::vector<T> {
    using std::vector<T>::vector;
    T GetValue(size_t i) const { return this->at(i); }
    void SetValue(size_t i, T v) { this->at(i) = v; }
};

void exercise(int k, int mtp, int world, int rank, int steps) {
    const int width = k * mtp, capacity = 2 * width, block = 8, base = 17, origin = capacity;
    Buffer<int32_t> tags(capacity, -1), previous(width, -1);
    std::vector<int32_t> reference(capacity, -1);
    std::mt19937 rng(991 + mtp + rank);
    int cursor = 0, wraps = 0, all_hits = 0;
    for (int step = 0; step < steps; ++step) {
        const bool warm = step % 521 != 0;
        if (!warm) {
            cursor = 0;
            std::fill(reference.begin(), reference.end(), -1);
            std::fill(tags.begin(), tags.end(), -1);
        }
        const int split[2] = {200000, 200000};
        const bool active[2] = {true, step % 11 != 1};
        Buffer<int32_t> queries(width), misses(width, -1);
        Buffer<int64_t> slots(width, -1);
        Buffer<uint16_t> lookup(4 * width, 0);
        for (int i = 0; i < width; ++i) {
            // Entirely new rows, all hits, local live tokens and MTP duplicates.
            int value = (static_cast<int>(rng() % (7 * width)) + step % 200) * world * block + rank * block;
            if (step % 9 == 1) value = previous[i];
            else if (i % 23 == 3) value = split[0] + i * block;
            else if (i % 13 == 5) value = -1;
            else if (i >= k && i % 3 == 0) value = queries[i-k];
            else if (i > 0 && i % 7 == 0) value = queries[i-1];
            else if (i % 4 == 0) value += block;
            queries[i] = value;
        }
        previous = queries;
        std::map<int, int> eligible;
        for (int j = 0; j < width; ++j) {
            const int s = (cursor + width + j) % capacity;
            if (reference[s] >= 0) eligible[reference[s]] = s;
        }
        std::vector<int> expected_ids, expected_slots, remapped(width, -1);
        int kept[2] = {}, expected_counts[2] = {};
        for (int q = 0; q < mtp; ++q) {
            if (!active[q]) {
                std::fill_n(remapped.begin() + q * k, k, world == 1 ? 0 : -1);
                continue;
            }
            std::set<int> seen;
            for (int col = 0; col < k; ++col) {
                int id = queries[q*k + col];
                if (id < 0 || (id/block) % world != rank) continue;
                int position = id;
                if (id < split[q]) {
                    if (!seen.insert(id).second) continue;
                    auto it = eligible.find(id);
                    if (it == eligible.end()) {
                        position = (cursor + expected_ids.size()) % capacity;
                        eligible.emplace(id, position);
                        reference[position] = id;
                        expected_ids.push_back(id);
                        expected_slots.push_back(base * block + position);
                    } else {
                        position = it->second;
                    }
                } else if (world != 1) {
                    position = origin + id/block/world*block + id%block;
                }
                remapped[q*k + expected_counts[q]++] = position;
            }
        }
        const int n = dsa_ring::plan_rows(tags, lookup, queries, misses, slots, k, mtp, cursor, warm,
                                          split, active, base, block, world, rank, origin, kept);
        assert(size_t(n) == expected_ids.size() && n <= width);
        assert(std::equal(expected_ids.begin(), expected_ids.end(), misses.begin()));
        assert(std::equal(expected_slots.begin(), expected_slots.end(), slots.begin()));
        assert(std::equal(expected_counts, expected_counts+mtp, kept));
        assert(std::equal(remapped.begin(), remapped.end(), queries.begin()));
        assert(std::equal(reference.begin(), reference.end(), tags.begin()));
        wraps += cursor + n > capacity;
        all_hits += n == 0;
        cursor = (cursor + n) % capacity;
    }
    assert(wraps && all_hits);
}

int main() {
    for (int mtp : {1, 2}) {
        exercise(16, mtp, 1, 0, 10000);
        for (int rank = 0; rank < 4; ++rank) exercise(16, mtp, 4, rank, 10000);
    }
    exercise(2048, 2, 1, 0, 72);
    std::puts("PASS circular planning: 10000 decode steps per MTP/rank, wrap, all-hit, reset and production width");
}
