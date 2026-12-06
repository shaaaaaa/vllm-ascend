// SPDX-License-Identifier: Apache-2.0
// Compare the serving half-window adapter with explicit physical ring tags.
// Build with c++ -O2 -std=c++17 tests/native/test_dsa_ring_index.cpp -o /tmp/test_ring_index.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "../../csrc/kernels/dsa_ring_index.h"
#include "../../csrc/kernels/dsa_ring_lookup.h"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <map>
#include <random>
#include <set>
#include <vector>

template<class T> struct View {
    T *p;
    T GetValue(size_t i) const { return p[i]; }
    void SetValue(size_t i, T value) { p[i] = value; }
};
template<class T> View<T> view(std::vector<T> &v) { return {v.data()}; }

static void exercise(int k, int mtp, int shards, int world, int rank, int rounds, int seed) {
    const int width = mtp * k, cap = 2 * width, block = 128, base = 15;
    std::mt19937 gen(seed);
    std::vector<int> tags(cap, -1), physical_tags(cap, -1), previous(width, -1);
    unsigned valid = 0;
    unsigned p = 0, wraps = 0, zero = 0;
    for (int step = 0; step < rounds; ++step) {
        bool warm = step % 89 != 0;
        if (!warm) {
            std::fill(tags.begin(), tags.end(), -1);
            valid = 0;  // The old generation's physical bytes may stay in the ring.
            p = 0;
        }
        const bool active[2] = {step % 23 != 3, step % 11 != 2};
        const int split[2] = {400000, 399991};
        std::vector<int> raw(width);
        for (int i = 0; i < width; ++i) {
            int t = (gen() % (8 * width)) * 2;
            t = t / block * block * world + rank * block + t % block;
            if (step % 13 == 1) t = previous[i];
            else if (i % 23 == 1) t = split[0] + i;
            else if (i % 13 == 3) t = -1;
            else if (i >= k && i % 3 == 2) t = raw[i-k];
            else if (i > 0 && i % 11 == 0) t = raw[i-1];
            else if (i % 7 == 0) t += block;
            raw[i] = t;
        }
        previous = raw;
        auto expected = raw, output = raw;
        std::vector<int> ids(width), ref_ids(width);
        std::vector<int64_t> targets(width), ref_targets(width);
        std::vector<uint16_t> hash(4 * width);
        auto tag_view = view(tags), query = view(expected), miss_view = view(ref_ids);
        auto hash_view = view(hash);
        auto dest_view = view(ref_targets);
        int ref_kept[2] = {}, kept[2] = {};
        const uint32_t ref_n = dsa_ring::plan_rows(tag_view, hash_view, query, miss_view, dest_view,
            k, mtp, p, warm, split, active, base, block, world, rank, cap, ref_kept);

        // This is the positional contract of the original sharded union. Alternate
        // prefiltering ownership and filtering it during assignment for odd DCP layouts.
        std::vector<std::set<int>> selected(shards);
        for (int r = 0; r < mtp; ++r) if (active[r]) {
            for (int i = 0; i < k; ++i) {
                int t = raw[r*k+i];
                if (0 <= t && t < split[r] && (step % 2 || (t/block)%world == rank)) selected[t%shards].insert(t);
            }
        }
        uint32_t starts[8] = {};
        std::vector<int16_t> mappings(shards * width, -1);
        std::vector<uint16_t> assigned(width + 16 * (shards-1), dsa_ring::unresolved);
        std::map<int, int16_t> readable;
        for (unsigned j = width - valid; j < unsigned(width); ++j)
            readable.emplace(physical_tags[(p + width + j) % cap], static_cast<int16_t>(j));
        for (int s = 0; s < shards; ++s) {
            if (s) starts[s] = starts[s-1] + dsa_ring::align_slots(selected[s-1].size());
            int ordinal = 0;
            std::map<int,int> pos;
            for (int t : selected[s]) {
                pos[t] = ordinal;
                if (readable.count(t)) assigned[starts[s] + ordinal] = readable[t];
                ++ordinal;
            }
            for (int i = 0; i < width; ++i) {
                if (active[i/k] && raw[i] >= 0 && raw[i] < split[i/k] && pos.count(raw[i]))
                    mappings[s * width + i] = pos[raw[i]];
            }
        }
        uint32_t n = dsa_ring::finish_misses(view(output), view(mappings), view(assigned), view(ids),
            view(targets), starts, shards, k, mtp, p, split, active, base, block, world, rank, cap, kept);
        assert(n == ref_n && expected == output);
        assert(std::equal(kept, kept + mtp, ref_kept));
        assert(std::equal(ids.begin(), ids.begin()+n, ref_ids.begin()));
        assert(std::equal(targets.begin(), targets.begin()+n, ref_targets.begin()));
        for (unsigned i = 0; i < n; ++i) physical_tags[(p + i) % cap] = ids[i];
        valid = std::min<unsigned>(width, valid + n);
        zero += !n;
        wraps += p + n >= static_cast<unsigned>(cap);
        p = (p+n) % cap;
        for (unsigned j = width - valid; j < unsigned(width); ++j)
            assert(tags[(p + width + j) % cap] == physical_tags[(p + width + j) % cap]);
    }
    assert(wraps && zero);
}

int main() {
    for (int mtp : {1,2})
        for (int world : {1,3,4})
            for (int rank=0; rank<world; ++rank)
                exercise(64,mtp,mtp*4,world,rank,240,991+rank);
    for (int rank=0; rank<4; ++rank)
        exercise(2048,2,8,4,rank,32,181+rank);
    std::puts("PASS 3968 decode steps: half-ring logical hits, ordered misses, attention indices, DCP, MTP, wrap and reset");
}
