# SPDX-License-Identifier: Apache-2.0
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import analyze_decode_copy_contention as contention  # noqa: E402
from analyze_decode_prefetch import Sample, Task  # noqa: E402


def op(lo, hi, name, stream=0, ordinal=0, shape="16"):
    return Task(lo * 1000, hi * 1000, stream, 42, ordinal, name, name, shape)


def make(front, side):
    slots = {(0, task.name, i + 1): task for i, task in enumerate(front)}
    return Sample(0, 100000, {"graph_ms": 0.1}, slots, {}, {}, {}, None, "no join data", (), [], side_tasks=tuple(side))


@pytest.mark.parametrize("observed, expected_net, expected_extra", [(27, 27, 0), (40, 27, 0), (67, 0, 27)])
def test_off_clean_exposed_and_joint_net(observed, expected_net, expected_extra):
    clean = make([op(0, 27, "Dispatch")], [op(40, 80, "Copy", 1)])
    hit = make([op(0, observed, "Dispatch")], [op(0, 40, "Copy", 1)])
    data = contention.graph_contention([clean, hit] * 3)
    timing = data["operators"]["Dispatch"]["at_entry"]
    assert timing["matched_exposed_us"] == observed
    assert timing["matched_clean_us"] == 27
    assert timing["reference_off_n"] == 3
    assert timing["matched_delta_us"] == observed - 27
    win = data["windows"]
    assert win["matched_windows"] == 3
    assert win["matched_pct_of_observed_copy"] == 50
    assert win["net_overlap_ms_per_replay_on_matched_windows"] == pytest.approx(expected_net / 2000)
    assert win["ideal_extra_ms_per_replay_on_matched_windows"] == pytest.approx(expected_extra / 2000)
    assert win["reference_conditioned_local_ceiling_ms_per_replay"] == pytest.approx((40 + expected_extra) / 2000)


def test_connected_window_counted_once_and_late_hit_separate():
    clean = make([op(0, 10, "DQ"), op(10, 27, "Matmul")], [op(40, 80, "Copy", 1)])
    on = make([op(0, 18, "DQ"), op(18, 41, "Matmul")], [op(1, 41, "Copy", 1)])
    data = contention.graph_contention([clean, on] * 3)
    assert data["windows"]["matched_windows"] == 3
    assert data["windows"]["net_overlap_ms_per_replay_on_matched_windows"] == pytest.approx(26 / 2000)
    assert data["operators"]["DQ"]["arrived_during"]["matched_delta_us"] == 8
    assert data["operators"]["Matmul"]["at_entry"]["matched_delta_us"] == 6


def test_fallback_same_shape_and_unmatched_window_kept_unknown():
    hit = make([op(0, 40, "DQ")], [op(0, 40, "Copy", 1)])
    ref = make([op(0, 27, "DQ")], [op(30, 70, "Copy", 1)])
    wrong = make([op(0, 3, "DQ", shape="32")], [])
    data = contention.graph_contention([hit] * 3, [ref, wrong] * 3)
    row = data["operators"]["DQ"]["at_entry"]
    assert row["matched_clean_us"] == 27
    assert row["reference_on_n"] == 3
    assert data["windows"]["net_overlap_ms_per_replay_on_matched_windows"] is None
    assert data["positions"][0]["clean_on_n"] == 3


def test_two_foreground_streams_share_copy_budget():
    hit = make([op(0, 40, "DQ"), op(10, 35, "allgather", stream=2)], [op(0, 40, "Copy", 1)])
    data = contention.graph_contention([hit])
    assert data["local_copy_time_budget_ms"] == 0.040
    assert data["outside_foreground_ms"] == 0
    assert data["operators"]["allgather"]["side_intersection_ms_per_replay"] == 0.025
    assert data["windows"]["total_windows"] == 1
