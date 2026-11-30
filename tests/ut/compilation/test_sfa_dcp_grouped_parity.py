# SPDX-License-Identifier: Apache-2.0
"""CPU regressions for the TP4 group latency benchmark's BF16 parity check."""

from pathlib import Path

import pytest
import torch


@pytest.fixture
def check_sum(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "benchmarks/ops"))
    from benchmark_sfa_dcp_grouped_prefetch import check_tp4_sum

    return check_tp4_sum


def test_rounded_cancellation_and_balanced_sums(check_sum):
    inputs = [torch.tensor([value]).bfloat16() for value in (256, 1, -256, 1)]
    a, b, c, d = inputs
    left = ((a + b) + c) + d
    balanced = (a + c) + (b + d)
    assert left.item() == 1 and balanced.item() == 2
    parts = [x.float() for x in inputs]
    assert check_sum(parts, left) == 1
    assert check_sum(parts, balanced) == 0


def test_four_rank_mixed_precision_and_bad_element(check_sum):
    generator = torch.Generator().manual_seed(644)
    parts = [torch.randn(32, 64, generator=generator).bfloat16().float() for _ in range(4)]
    a, b, c, d = parts
    mixed = ((a + c).bfloat16().float() + (b + d)).bfloat16()
    assert check_sum(parts, mixed) > 0
    # A one-ULP error on an exactly representable sum must still fail.
    for p in parts:
        p[3, 7] = 32
    mixed[3, 7] = 129
    with pytest.raises(AssertionError, match=r"first index=\(3, 7\)"):
        check_sum(parts, mixed)
