# SPDX-License-Identifier: Apache-2.0


def pytest_addoption(parser):
    parser.addoption(
        "--dcp-profile-from",
        metavar="CAPTURE_DIRECTORY",
        help="Collect DCP device detail only, reusing the unprofiled samples of the same workload.",
    )
    parser.addoption(
        "--dcp-timing-only", action="store_true",
        help="For the host DMA test, measure paired replays and native DMA counters without collecting MindStudio.",
    )
