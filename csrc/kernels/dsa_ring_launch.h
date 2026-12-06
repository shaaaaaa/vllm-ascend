// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

namespace vllm_ascend {
struct RingPlanLaunch {
    void *topk, *boundaries, *row_requests, *block_table, *indices, *generations;
    void *ring, *control, *miss_ids, *headers, *slots, *origins, *selected_counts;
    uint32_t requests, topk_width, mtp, table_stride, state_capacity, block_size, world, rank, cores;
};
struct RingIndexLaunch {
    void *mapping, *counts, *prior;
    uint32_t shards, state_rows;
};
void finish_ring_misses(void *stream, const RingPlanLaunch &plan, const RingIndexLaunch &index);
void launch_dsa_ring_plan(void *stream, const RingPlanLaunch &plan);
}  // namespace vllm_ascend
