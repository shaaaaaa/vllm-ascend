# SPDX-License-Identifier: Apache-2.0
import os
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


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
