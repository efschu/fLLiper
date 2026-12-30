# SPDX-License-Identifier: Apache-2.0
"""formhp-v100-bpfix-1106: what a swap plan on ANOTHER thread costs the round engine's ring consumer (GIL convoy), CPU only.

Not a test: ``python bench_formhp_v100gil_1106.py [seconds]``. A consumer thread wakes every 17.5 ms (the bs1 card round), does 0.3 ms of
Python per round and records how late it got the GIL back; beside it the plan thread computes the 230v5i pair plan
(``bench_formhp_v100plan_1106``, V100 hot) back to back ("every boundary") or every 0.25 s (the NOFLIP retry), or not at all. Prints the
consumer's lateness p50 / p90 / max (ms) and the plans per second."""

from __future__ import annotations

import copy
import sys
import threading
import time

import bench_formhp_v100plan_1106 as b
from flliper.srt.layers.moe import formhp_swap_cascade as sc

PERIOD_S = 0.0175


def run(mode: str, secs: float) -> str:
    stop = threading.Event()
    w0 = b.world(True, v100_hot=True)
    plans = [0]

    def planner():
        while not stop.is_set():
            ex = copy.deepcopy(w0)
            sc.CascadeSwapDriver._plan_compute(b.driver(ex), False)
            plans[0] += 1
            if mode == "retry":
                stop.wait(0.25)

    th = threading.Thread(target=planner, daemon=True) if mode != "none" else None
    if th:
        th.start()
    late = []
    t_next = time.perf_counter() + PERIOD_S
    t_end = time.perf_counter() + secs
    while time.perf_counter() < t_end:
        dt = t_next - time.perf_counter()
        if dt > 0:
            time.sleep(dt)
        late.append((time.perf_counter() - t_next) * 1e3)
        x = 0
        t_w = time.perf_counter() + 0.0003
        while time.perf_counter() < t_w:  # 0.3 ms of Python: the consumer's own per-round work
            x += 1
        t_next += PERIOD_S
        if time.perf_counter() > t_next:  # behind: the next round is already due (the ring would fill)
            t_next = time.perf_counter()
    stop.set()
    if th:
        th.join()
    late.sort()
    n = len(late)
    return (f"{mode:6s}: consumer late p50 {late[n // 2]:.2f} p90 {late[int(0.9 * (n - 1))]:.2f} max {late[-1]:.2f} ms "
            f"over {n} rounds; plans/s {plans[0] / secs:.1f}; switchinterval {sys.getswitchinterval() * 1e3:.1f} ms")


if __name__ == "__main__":
    secs = float(sys.argv[1]) if len(sys.argv) > 1 else 8.0
    for mode in ("none", "retry", "every"):
        print(run(mode, secs), flush=True)
