# SPDX-License-Identifier: Apache-2.0
"""formhp-swaprate-1029 (seat T3): the FORMHP-SWAP job line names the bytes the links really moved and why pairs waited.

formb183l (f49a81e1a6, boot_..._1029_065234.D.log), swap-slow "0.50 GB/s, deferred=19": ``mb=`` / ``link_bytes=`` of the
line count the staged (mailbox / pack / convert) bytes only; a BAR1-direct host<->peer move crosses no staged link (job=484:
mb=149.3, host_peer1 215.7 + host_peer2 188.0 + peer_cpu 99.6 = 503.5 MB on the links), and every deferred pair of the sampled
steady-state jobs was a mailbox admission (no spare home), cap 0.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from types import SimpleNamespace

from flliper.srt.layers.moe import formhp_swap_cascade as SC
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def test_real_bytes_sum_every_route_incl_direct():
    # formb183l job=484 LINKS line
    job = SimpleNamespace(route_bytes={"host_peer1": 215_700_000, "host_peer2": 188_000_000, "host_cpu": 0,
                                       "peer_cpu": 99_600_000}, xfer_bytes=149_339_520)
    assert SC.job_real_bytes(job) == 503_300_000
    assert SC.job_real_bytes(job) > 3 * job.xfer_bytes  # the staged figure is a third of it


def test_real_bytes_empty_and_garbage():
    assert SC.job_real_bytes(SimpleNamespace(route_bytes={})) == 0
    assert SC.job_real_bytes(SimpleNamespace()) == 0
    assert SC.job_real_bytes(SimpleNamespace(route_bytes={"a": "x"})) == 0


def test_defer_why_names_the_binding_gate():
    prev = {"cap": 10, "mailbox": 32476, "no_spare": 100, "gap": 5}
    now = {"cap": 10, "mailbox": 32476 + 39, "no_spare": 139, "gap": 53}
    assert SC.defer_why_str(prev, now) == "mailbox:39,no_spare:39"  # formb183l job=719 deferred=39, cap 0
    assert SC.defer_why_str(now, now) == "-"
    assert SC.defer_why_str({}, {"cap": 7}) == "cap:7"
    assert SC.defer_why_str(None or {}, {}) == "-"
