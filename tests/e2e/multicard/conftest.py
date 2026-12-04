# SPDX-License-Identifier: Apache-2.0


def pytest_addoption(parser):
    parser.addoption(
        "--dcp-profile-from",
        metavar="CAPTURE_DIRECTORY",
        help="Collect DCP device detail only, reusing the unprofiled samples of the same workload.",
    )
    parser.addoption(
        "--dcp-timing-only", action="store_true",
        help="Skip MindStudio in the host DMA and ABC transfer tests. The host DMA latency test also samples counters.",
    )
    parser.addoption(
        "--dcp-full-topk-steps", type=int, default=64, metavar="REPLAYS",
        help="Consecutive measured decode replays per arm and pass in the saturated full-top-k comparison.",
    )
    parser.addoption(
        "--dcp-full-topk-pages", choices=("permuted", "linear"), default="permuted",
        help="Physical block table shared by all arms of the saturated full-top-k comparison.",
    )
