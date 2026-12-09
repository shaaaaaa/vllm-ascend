# SPDX-License-Identifier: Apache-2.0
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import regex as re

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from check_stream_priority import toolkit  # noqa: E402


def test_resident_host_launchers_match_serving_abi(tmp_path):
    compiler = shlex.split(os.environ.get("CXX", "c++"))
    if not compiler or not shutil.which(compiler[0]):
        pytest.skip("requires a host C++ compiler")

    # The binding and the AscendC launchers compile separately. Compare their actual
    # types without pulling PyTorch or device-only kernel bodies into this CPU test.
    signature = re.compile(r"\bvoid\s+(dsa_resident_\w+_impl)\s*\(([^();{}]*)\)")
    header = (ROOT / "csrc/ops.h").read_text(encoding="utf-8")
    source = (ROOT / "csrc/kernels/resident_sorted_cache.cpp").read_text(encoding="utf-8")
    declared = dict(signature.findall(header))
    defined = dict(signature.findall(source))
    assert "dsa_resident_sorted_plan_no_remap_impl" in defined
    checks = [
        f"using Expected_{name} = void({declared[name]});\n"
        f"void {name}({params});\n"
        f'static_assert(std::is_same_v<Expected_{name}, decltype({name})>, "{name}");'
        for name, params in defined.items()
    ]
    probe = tmp_path / "resident_abi.cpp"
    probe.write_text("#include <stdint.h>\n#include <type_traits>\n" + "\n".join(checks), encoding="utf-8")
    subprocess.run([*compiler, "-std=c++17", "-c", str(probe), "-o", str(tmp_path / "resident_abi.o")], check=True)


@pytest.mark.parametrize("variant", ["exact", "membership", "dcp", "dcp_free_slots"])
def test_generated_resident_kernel_resolves_preload_header(tmp_path, variant):
    cmake = shutil.which("cmake")
    compiler = shlex.split(os.environ.get("CXX", "c++"))
    if not cmake or not compiler or not shutil.which(compiler[0]):
        pytest.skip("requires CMake and a host C++ preprocessor")

    subprocess.run([cmake, "-P", str(ROOT / "cmake/resident_exact.cmake")], cwd=tmp_path, check=True)
    # Only the vendor header is supplied by the test. Local headers must come from the build.
    sdk = tmp_path / "sdk"
    sdk.mkdir()
    (sdk / "kernel_operator.h").touch()
    source = f"resident_sorted_cache_{variant}.cpp"
    deps = subprocess.run([*compiler, "-M", "-I", str(sdk), source], cwd=tmp_path, capture_output=True, text=True)
    assert deps.returncode == 0, deps.stderr
    assert "sfa_preload_boundary.h" in deps.stdout


def test_resident_kernels_build_with_cann(tmp_path):
    # Compile the production sources with the device compiler. This needs the toolkit only.
    try:
        cann_root, ascendc_dir = toolkit()
    except RuntimeError as error:
        pytest.skip(str(error))

    (tmp_path / "CMakeLists.txt").write_text(
        """cmake_minimum_required(VERSION 3.16)
project(resident_build LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
include("${ASCENDC_CMAKE_DIR}/ascendc.cmake")
include("${REPO_ROOT}/cmake/resident_exact.cmake")
ascendc_library(resident_build_check SHARED "${RESIDENT_BASE_SOURCE}" "${RESIDENT_EXACT_SOURCE}"
    "${RESIDENT_MEMBERSHIP_SOURCE}" "${RESIDENT_DCP_SOURCE}" "${RESIDENT_DCP_FREE_SLOTS_SOURCE}")
""",
        encoding="utf-8",
    )
    build = tmp_path / "build"
    subprocess.run(
        [
            "cmake",
            "-S",
            str(tmp_path),
            "-B",
            str(build),
            f"-DREPO_ROOT={ROOT}",
            f"-DASCEND_CANN_PACKAGE_PATH={cann_root}",
            f"-DASCENDC_CMAKE_DIR={ascendc_dir}",
            f"-DASCEND_PYTHON_EXECUTABLE={sys.executable}",
            "-DSOC_VERSION=ascend910b3",
            "-DRUN_MODE=npu",
            "-DCMAKE_BUILD_TYPE=Release",
        ],
        check=True,
    )
    subprocess.run(["cmake", "--build", str(build), "--target", "resident_build_check", "--parallel", "2"], check=True)
