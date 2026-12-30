# SPDX-License-Identifier: Apache-2.0
"""formhp-pfcollect-1027 FORMHP-PULL-AHEAD: a pulled prefill chunk's BAR1 read is queued as soon as its arrival flag is in.

Cause (formb94, boot_..._5e3fb5873b_1027_092407.D.log, round 3005, 9408 rows, wall 1792 ms): FORMHP-PFPY host
seat0=spin:12.9,pull:423.7 seat1=spin:83.3,pull:474.4 -- the 3080s' partials were in when the host came to collect; the host
thread then read them serially inside the collect while its card waited (FORMHP-PFBAL late_ms 467.8; f8e2 round 1246 the same
wait, booked as late 984.9). The read is now queued at the window start (before the host's own MoE), before range A's
hand-off, and while the collect spins on an earlier chunk.

Pinned here (CPU only, one file, plain pytest, never -n), on the pfp2p in-process fabric (three exchanges, pulled partials):
  * a delivered chunk is read ahead, the collect takes the read over: the sum is bit-identical to the collect without it,
    the out-slot comes back with the same use counter, the instruments count it (hit / ready) and the collect's own spin and
    pull are the host's ms of THIS collect (never negative);
  * a chunk whose flag is still out is not read; the collect then issues it itself;
  * while the collect spins on one 3080's chunk k, the other 3080's delivered chunk k+1 starts its read (look-ahead);
  * a read of another window (an epoch that never collected it) is dropped by the next window, counted, never consumed;
  * FLLIPER_FORMHP_PULL_AHEAD=0 issues nothing (env default on); the decode path, the host-staged path and peers never do;
  * the FORMHP-PFPY host line names it: ``pull_ahead=hit:..,ready:..,reads:..,head_ms:..``;
  * end to end the WP11 rig in pull mode (threads as ranks, prefill windows of 5 chunks + a decode window) stays exact.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=40, suite="base-a-test-cpu")

import test_formhp_pfp2p_1026 as p2p  # noqa: E402
from flliper.srt.layers.moe.formhp_exchange import plan_chunks  # noqa: E402

H = p2p.H


def _parts(seed=7, rows=8):
    g = torch.Generator().manual_seed(seed)
    return {r: torch.randn(rows, H, generator=g) * 1e3 for r in (1, 2)}


def _send_all(exs, parts, plan, layer=2, round_no=0, k=0):
    for r in (1, 2):
        exs[r].send_partial(parts[r], round_no, layer, k, plan.n_chunks)


def _reference(parts, plan, k=0, layer=2):
    _g, exs = p2p._three()
    exs[0].pull_ahead_on = False
    _send_all(exs, parts, plan, layer=layer, k=k)
    total = torch.full((16, H), 0.5)
    exs[0].collect_chunk(0, layer, k, plan, total, deadline_s=5.0)
    return total


def test_a_delivered_chunk_is_read_ahead_and_the_collect_takes_the_read_over():
    geo, exs = p2p._three()
    host = exs[0]
    assert host.pull_ahead_on is True
    plan = plan_chunks(16, geo.prefill_sub_chunk_rows)  # 2 chunks of 8: a prefill window
    parts = _parts()
    _send_all(exs, parts, plan)
    assert host.pull_ahead(0, 2, plan, 0, device=torch.device("cpu")) == 2  # chunk 0 from both 3080s; chunk 1 not sent
    assert host.pull_ahead(0, 2, plan, 0, device=torch.device("cpu")) == 0  # queued once
    assert len(host._ahead) == 2
    total = torch.full((16, H), 0.5)
    host.collect_chunk(0, 2, 0, plan, total, deadline_s=5.0)
    assert not host._ahead
    assert torch.equal(total, _reference(parts, plan))
    assert host.stats["pull_ahead"] == 2 and host.stats["pull_ahead_hit"] == 2 and host.stats["pull_ahead_ready"] == 2
    assert host.stats["pulls"] == 2  # the collect issued no second read
    use = host._pull_use(0, 2, 0)
    for r in (1, 2):  # the out-slot comes back exactly as without the look-ahead
        off = geo.peer_out_consumed_flag(0 % geo.pull_depth)
        assert int(exs[r].window[off: off + 4].view(torch.uint32).item()) == use
    wait_ms, read_ms = host.last_collect
    assert wait_ms == 0.0 and read_ms >= 0.0  # its flags were in before the host looked


def test_a_chunk_whose_flag_is_out_is_not_read_and_the_collect_issues_it_itself():
    geo, exs = p2p._three()
    host = exs[0]
    plan = plan_chunks(16, geo.prefill_sub_chunk_rows)
    parts = _parts(3)
    exs[1].send_partial(parts[1], 0, 2, 0, plan.n_chunks)
    assert host.pull_ahead(0, 2, plan, 0) == 1 and [key[1:] for key in host._ahead] == [(0, 0)]
    exs[2].send_partial(parts[2], 0, 2, 0, plan.n_chunks)
    total = torch.full((16, H), 0.5)
    host.collect_chunk(0, 2, 0, plan, total, deadline_s=5.0)
    assert torch.equal(total, _reference(parts, plan))
    assert host.stats["pull_ahead_hit"] == 1 and host.stats["pulls"] == 2


def test_while_one_3080_is_late_the_other_ones_next_chunk_starts_its_read():
    geo, exs = p2p._three()
    host = exs[0]
    plan = plan_chunks(16, geo.prefill_sub_chunk_rows)  # chunks 0, 1 (pull_depth 2: distinct out-slots)
    assert geo.pull_depth >= 2
    p0, p1 = _parts(11), _parts(12)
    exs[1].send_partial(p0[1], 0, 2, 0, plan.n_chunks)
    exs[1].send_partial(p1[1], 0, 2, 1, plan.n_chunks)  # 3080 #1 is a chunk ahead
    seen = {}

    def idle():
        if not seen:
            seen["ahead"] = sorted(k for (_s, k, _seat) in host._ahead)
            exs[2].send_partial(p0[2], 0, 2, 0, plan.n_chunks)

    host.idle = idle
    tot = torch.full((16, H), 0.5)
    host.collect_chunk(0, 2, 0, plan, tot, deadline_s=5.0)
    # the 3080 #1's chunk 1 was queued while the host waited for 3080 #2's chunk 0 (both of chunk 0 may already be taken over)
    assert 1 in seen["ahead"] and [key[1:] for key in host._ahead] == [(1, 0)]
    exs[2].send_partial(p1[2], 0, 2, 1, plan.n_chunks)
    host.idle = None
    host.collect_chunk(0, 2, 1, plan, tot, deadline_s=5.0)
    assert not host._ahead and host.stats["pull_ahead_hit"] >= 1
    # bit for bit the collect without any look-ahead
    _g, ref_ex = p2p._three()
    ref_ex[0].pull_ahead_on = False
    for k, pp in ((0, p0), (1, p1)):
        _send_all(ref_ex, pp, plan, k=k)
    ref = torch.full((16, H), 0.5)
    for k in (0, 1):
        ref_ex[0].collect_chunk(0, 2, k, plan, ref, deadline_s=5.0)
    assert torch.equal(tot, ref)


def test_a_read_of_another_window_is_dropped_by_the_next_window_never_consumed():
    geo, exs = p2p._three()
    host = exs[0]
    plan = plan_chunks(16, geo.prefill_sub_chunk_rows)
    _send_all(exs, _parts(5), plan, layer=2)
    assert host.pull_ahead(0, 2, plan) == 2
    assert host.pull_ahead(0, 3, plan) == 0  # window (0, 3): nothing delivered yet -- window (0, 2)'s reads are stale
    assert not host._ahead and host.stats["pull_ahead_stale"] == 2
    off = geo.peer_out_consumed_flag(0)
    assert int(exs[1].window[off: off + 4].view(torch.uint32).item()) != host._pull_use(0, 2, 0)  # never handed back


def test_switch_off_and_the_paths_that_never_read_ahead(monkeypatch):
    from flliper.srt.environ import envs
    from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeV2

    monkeypatch.delenv("FLLIPER_FORMHP_PULL_AHEAD", raising=False)
    assert envs.FLLIPER_FORMHP_PULL_AHEAD.get() is True
    monkeypatch.setenv("FLLIPER_FORMHP_PULL_AHEAD", "0")
    geo, exs = p2p._three()
    assert exs[0].pull_ahead_on is False
    plan = plan_chunks(16, geo.prefill_sub_chunk_rows)
    _send_all(exs, _parts(1), plan)
    assert exs[0].pull_ahead(0, 2, plan) == 0 and not exs[0]._ahead
    monkeypatch.delenv("FLLIPER_FORMHP_PULL_AHEAD", raising=False)
    geo, exs = p2p._three()
    host = exs[0]
    dec = plan_chunks(3, geo.prefill_sub_chunk_rows)  # a decode window (1 chunk <= max_decode_rows): host-staged, never pulled
    assert not geo.is_prefill_window(3, dec.n_chunks)
    assert host.pull_ahead(0, 2, dec) == 0
    assert exs[1].pull_ahead(0, 2, plan) == 0  # a peer never reads ahead
    host.pull = False  # the host-staged inbox
    assert host.pull_ahead(0, 2, plan) == 0
    host.pull, host.arrival_order = True, False  # the seat-order collect
    assert host.pull_ahead(0, 2, plan) == 0
    assert isinstance(FormhpExchangeV2.pull_ahead.__doc__, str) and "formb94" in FormhpExchangeV2.pull_ahead.__doc__


def test_pfpy_names_the_look_ahead_and_spin_pull_stay_this_collects_ms():
    from flliper.srt.formhp_pfpy import HOST_SECTIONS, PfPyClock

    geo, exs = p2p._three()
    lines = []
    pf = PfPyClock(0, "host", HOST_SECTIONS, emit=lines.append)
    pf.begin(0, 16)
    exs[0].pfpy = pf
    plan = plan_chunks(16, geo.prefill_sub_chunk_rows)
    _send_all(exs, _parts(2), plan)
    exs[0].pull_ahead(0, 2, plan)
    exs[0].collect_chunk(0, 2, 0, plan, torch.zeros(16, H), deadline_s=5.0)
    pf.end()
    line = lines[0]
    assert "pull_ahead=hit:2,ready:2,reads:2,head_ms:" in line
    for s in (0, 1):
        seg = line.split(f"seat{s}=spin:")[1].split(" ")[0]
        spin, pull = (float(x) for x in seg.split(",pull:"))
        assert spin >= 0.0 and pull >= 0.0


def test_rig_in_pull_mode_with_the_look_ahead_stays_exact():
    import test_formhp_worker_forward_wp11 as wp11

    rig = wp11.Rig()
    try:
        assert rig.geo.pull_depth >= 1
        for ex in rig.ex.values():
            tr = ex.transport

            def get(src, offset, out, stream=None, tr=tr):
                flat = out.view(torch.uint8).reshape(-1)
                flat.copy_(tr.fabric.windows[src][offset: offset + flat.numel()])

            tr.get = get
            ex.pull = True
        host_ex = rig.ex[0]
        assert host_ex.pull_ahead_on and host_ex.arrival_order
        rig.forward(12)
        rig.forward(40)  # 5 chunks of 8
        rig.forward(3)   # decode: host-staged
        rig.close()
        assert not host_ex._ahead and host_ex.stats.get("pull_ahead_stale", 0) == 0
        assert host_ex.stats["pulls"] >= 2 * (2 + 5)
    finally:
        rig.stop.set()
        for t in rig.threads:
            t.join(10.0)
