# SPDX-License-Identifier: Apache-2.0
"""Compile the resident indexer through Triton's frontend without a device."""

import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

KERNEL = Path(__file__).resolve().parents[2] / "vllm_ascend/ops/triton/spec_decode/resident_indexer.py"


@pytest.mark.parametrize("compact", [True, False])
@pytest.mark.parametrize("c8", [True, False])
@pytest.mark.parametrize("masked", [True, False])
@pytest.mark.parametrize("slot_type", ["*i64", "*i32"])
def test_store_indexer_kv_compiles_both_lane_widths(monkeypatch, compact, c8, masked, slot_type):
    # The interpreter executes one branch at a time and misses invalid SSA
    # merges between the 128-element page table and the 8-row cache update.
    triton = pytest.importorskip("triton")
    from triton._C.libtriton import ir
    from triton.compiler import ASTSource

    monkeypatch.delenv("TRITON_INTERPRET", raising=False)
    monkeypatch.setitem(sys.modules, "vllm.triton_utils", SimpleNamespace(tl=triton.language, triton=triton))
    kernel = runpy.run_path(str(KERNEL))["_store_indexer_kv"]
    key = "*i8" if c8 else "*bf16"
    scale = "*fp16" if c8 else key
    requests = "*i32" if masked else slot_type
    pages = "*i64" if compact else "*i32"
    types = [key, scale, key, scale, slot_type, requests, "*i32", "*i32", pages, "i32", "i32"]
    constants = dict(
        TABLE_COLS=129,
        TABLE_STRIDE=132,
        TABLE_BLOCKS=3,
        PAGE_COUNT=850,
        BUNDLE_WIDTH=25 if compact else 0,
        BLOCK_SIZE=128,
        KEY_DIM=128,
        HAS_SCALE=c8,
        MASK_REQUESTS=masked,
        KEY_STRIDE=128,
        SCALE_STRIDE=1,
    )
    source = ASTSource(kernel, signature=dict(zip(kernel.arg_names, types)), constants=constants)
    context = ir.context()
    ir.load_dialects(context)
    options = SimpleNamespace(debug=False, enable_fp_fusion=True, sanitize_overflow=True)
    module = source.make_ir(options, codegen_fns={}, module_map={}, context=context)
    assert module.verify()
