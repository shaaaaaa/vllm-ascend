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
    std::vector<int> tags(cap, -1), previous(width, -1);
    using Index = std::map<int, int16_t>;
    std::vector<Index> index(shards);
    unsigned p = 0, wraps = 0, zero = 0;
    for (int step = 0; step < rounds; ++step) {
        bool warm = step % 89 != 0;
        if (!warm) {
            std::fill(tags.begin(), tags.end(), -1);
            index.assign(shards, {});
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
        std::vector<std::vector<int>> new_ids(shards);
        std::vector<std::vector<int16_t>> new_pos(shards);
        for (int s = 0; s < shards; ++s) {
            if (s) starts[s] = starts[s-1] + dsa_ring::align_slots(selected[s-1].size());
            int ordinal = 0;
            std::map<int,int> pos;
            for (int t : selected[s]) {
                pos[t] = ordinal;
                if (index[s].count(t)) assigned[starts[s] + ordinal] = index[s][t];
                else { new_ids[s].push_back(t); new_pos[s].push_back(ordinal); }
                ++ordinal;
            }
            for (int i = 0; i < width; ++i) {
                if (active[i/k] && raw[i] >= 0 && raw[i] < split[i/k] && pos.count(raw[i]))
                    mappings[s * width + i] = pos[raw[i]];
            }
        }
        uint32_t n = dsa_ring::assign_slots(view(output), view(mappings), view(assigned), view(ids),
            view(targets), starts, shards, k, mtp, p, split, active, base, block, world, rank, cap, kept);
        assert(n == ref_n && expected == output);
        assert(std::equal(kept, kept + mtp, ref_kept));
        assert(std::equal(ids.begin(), ids.begin()+n, ref_ids.begin()));
        assert(std::equal(targets.begin(), targets.begin()+n, ref_targets.begin()));
        for (int s = 0; s < shards; ++s) {
            std::vector<int> old_tokens, next_tokens(width);
            std::vector<int16_t> old_slots, next_slots(width);
            for (auto [t,j] : index[s]) { old_tokens.push_back(t); old_slots.push_back(j); }
            const auto size = dsa_ring::advance_index(view(old_tokens), view(old_slots), old_slots.size(),
                view(new_ids[s]), view(new_pos[s]), new_ids[s].size(), View<uint16_t>{assigned.data()+starts[s]},
                width, p, n, view(next_tokens), view(next_slots));
            assert(std::is_sorted(next_tokens.begin(), next_tokens.begin()+size));
            index[s].clear();
            for (size_t i=0; i < size; ++i) assert(index[s].emplace(next_tokens[i],next_slots[i]).second);
        }
        zero += !n;
        wraps += p + n >= static_cast<unsigned>(cap);
        p = (p+n) % cap;
        std::vector<Index> expected_index(shards);
        for (int j=0; j < width; ++j) {
            const int token = tags[(p+width+j)%cap];
            if (token >= 0) expected_index[token%shards][token] = j;
        }
        assert(index == expected_index);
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
