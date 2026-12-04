// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

namespace vllm_ascend {
struct RingPlanLaunch {
    void *topk, *boundaries, *row_requests, *block_table, *indices, *generations;
    void *ring, *control, *miss_ids, *headers, *slots, *origins, *selected_counts;
    uint32_t requests, topk_width, mtp, table_stride, state_capacity, block_size, world, rank, cores;
};
void launch_dsa_ring_plan(void *stream, const RingPlanLaunch &plan);
}  // namespace vllm_ascend
