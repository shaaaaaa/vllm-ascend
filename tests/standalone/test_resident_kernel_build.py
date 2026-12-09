# SPDX-License-Identifier: Apache-2.0
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from check_stream_priority import toolkit  # noqa: E402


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
