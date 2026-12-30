# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1223:
where every expert lives on the 5090 or a 3080, the exchange between them goes card to card or not at all. Before, three batches the engine did not take sent it
over the host ring until the next boot, with one warning."""
from __future__ import annotations

import logging
import os
import sys
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flliper.srt.layers.moe import formhp_buffer_swap as BS  # noqa: E402
from flliper.srt.layers.moe import formhp_bufswap_exec as BX  # noqa: E402

H, P1, P2, CPU = BX.TIER_HOST, 1, 2, BX.TIER_CPU


@pytest.fixture
def rig(monkeypatch, caplog):
    import test_formhp_k46e_xchg_fast_1221 as K

    BI, r = K._rig(monkeypatch)
    monkeypatch.setenv("FLLIPER_FORMHP_BUFSWAP_DIRECT_ONLY", "1")
    K._fake_engine(monkeypatch)
    lanes = K._FakeLanes(r)
    r.d.mailbox.bar = lanes
    K._booking_peers(BI, r)
    T = np.asarray(r.w.mirror.tier_of)
    host = []
    land = r.bx.host_land
    r.bx.host_land = lambda l, e, row, _f=land: (host.append((int(l), int(e))), _f(l, e, row))[1]
    ring = r.rings[BI.LN.RING_MARLIN]
    lease = ring.lease
    ring.lease = lambda keys, _f=lease: (host.extend((int(l), int(e)) for l, e in keys), _f(keys))[1]
    caplog.set_level(logging.INFO)
    r.BI, r.lanes, r.over_host = BI, lanes, host
    r.hot = [int(e) for e in range(r.E) if (T[:, e] == BI.P1).all()][0]
    # the rig's stand-in world has an expert in host RAM, so the rule leaves it alone (pinned below); its 5090 <-> 3080 pair stands for the 95B's here
    monkeypatch.setattr(BX.BufSwapHost, "_direct_only",
                        lambda self, g, tiers: BX.direct_only_on() and {CPU if m.src_card < 0 else tiers[m.src_card] for m in g.moves} | {tiers[m.dst_card] for m in g.moves} == {BI.H, BI.P1})
    yield r
    BI.ke.install(None)


def _up(r):
    return bool((np.asarray(r.w.mirror.tier_of)[:, r.hot] == r.BI.H).all())


def _said(caplog, what):
    return [x.getMessage() for x in caplog.records if what in x.getMessage()]


def test_the_direct_way_serves_the_exchange(rig):
    rig.heat[:, rig.hot] = 50.0
    rig.settle()
    assert _up(rig) and rig.lanes.jobs and not rig.over_host
    assert not int(BX.STATS.get("xchg_no_direct", 0)) and not rig.violations


def test_the_clock_of_an_exchange_names_its_four_stretches(rig, monkeypatch):
    """c13: a layer exchanged once every six rounds while the link stood at 5 % -- the sums say which stretch the rounds go to."""
    for k in [k for k in BX.STATS if k.startswith("fly_")]:
        monkeypatch.delitem(BX.STATS, k)
    t = [1000.0]
    monkeypatch.setattr(BX, "time", NS(monotonic=lambda: t[0], perf_counter=BX.time.perf_counter, thread_time=BX.time.thread_time, sleep=BX.time.sleep))
    rig.heat[:, rig.hot] = 50.0
    for _ in range(80):
        rig.heat += 1e-6
        t[0] += 0.010                                                                        # a round
        rig.boundary()
    assert _up(rig)
    n, S = int(BX.STATS["fly_n"]), {k: BX.STATS[f"fly_{k}_ms"] / max(1, int(BX.STATS["fly_n"])) for k in ("copy", "book", "slot", "switch")}
    assert n >= int(np.asarray(rig.w.mirror.tier_of).shape[0]) and min(S.values()) >= 0.0
    assert min(S["copy"], S["book"], S["switch"]) > 9.9                                      # each is seen a round later at the earliest
    assert "fly_n=" in rig.bx.line() and "fly_switch_ms=" in rig.bx.line()


@pytest.mark.parametrize("only", ["1", "0"])
def test_a_direct_way_that_fails_stops_the_exchange_aloud_instead_of_going_over_the_host(rig, monkeypatch, caplog, only):
    monkeypatch.setenv("FLLIPER_FORMHP_BUFSWAP_DIRECT_ONLY", only)
    t = [1000.0]
    real = rig.lanes.cross_async
    monkeypatch.setattr(rig.lanes, "cross_async", lambda *a, **k: None)                     # the engine takes nothing
    monkeypatch.setattr(BX, "time", NS(monotonic=lambda: t[0], perf_counter=BX.time.perf_counter, thread_time=BX.time.thread_time, sleep=BX.time.sleep))
    rig.heat[:, rig.hot] = 50.0
    for _ in range(80):
        rig.heat += 1e-6
        t[0] += 0.06
        rig.boundary()
    if only == "0":
        assert rig.over_host and _up(rig)                                                    # MUTANT: as before, over the host, one warning
        return
    assert not rig.over_host and not _up(rig) and not rig.violations
    n = int(BX.STATS["xchg_no_direct"])
    err = _said(caplog, "DIRECT-ONLY: exchange NOT launched")
    assert n >= 4 and len(err) == n.bit_length() and "did not take 3 batches" in err[0]     # 1st, 2nd, 4th, 8th ... refusal
    monkeypatch.setattr(rig.lanes, "cross_async", real)                                      # the way is back: tried again by itself
    t[0] += rig.bx.P2P_RETRY_S
    for _ in range(80):
        rig.heat += 1e-6
        t[0] += 0.06
        rig.boundary()
    assert _said(caplog, "one more try of the direct way") and _up(rig) and not rig.over_host and not rig.violations


# -- where it holds: the 95B's cards, not a rig with experts in host RAM or on a V100 --------------------------------------------------------------------------


def _bx(T, v100=()):
    b = BX.BufSwapHost.__new__(BX.BufSwapHost)
    b.v100 = set(v100)
    b.drv = NS(executor=NS(tables=NS(tier_of=np.asarray(T, np.int8))), commit_ev_stats={})
    return b


def _swap(src, dst):
    return BS.Group(layer=0, moves=[BS.Move(0, 5, src, 0, dst, 1), BS.Move(0, 6, dst, 1, src, 0)], heat=1.0)


@pytest.mark.parametrize("T,v100,tiers,g,want", [
    ([[H, P1, P2]], (), [H, P1, P2], _swap(1, 0), True),
    ([[H, P1, CPU]], (), [H, P1, P2], _swap(1, 0), False),                                    # experts in host RAM (the 422B): as before
    ([[H, P1, P2]], (4,), [H, P1, P2, 4], _swap(1, 0), True),                                 # a V100 in the chain (the Qwen): asked of the group's ends (qwen-uebertrag-1223)
    ([[H, P1, P2]], (4,), [H, P1, P2, 4], _swap(3, 0), False),                                # ... and an end on the V100 lands from its ring
    ([[H, P1, P2]], (), [H, P1, P2], BS.Group(layer=0, moves=[BS.Move(0, 5, -1, BS.NO_ROW, 0, 1)], heat=1.0), False),
])
def test_only_where_every_expert_is_on_the_5090_or_a_3080(monkeypatch, T, v100, tiers, g, want):
    assert "_direct_only" in BX.BufSwapHost.__dict__ and BX.BufSwapHost._direct_only.__name__ == "_direct_only"
    monkeypatch.delenv("FLLIPER_FORMHP_BUFSWAP_DIRECT_ONLY", raising=False)
    assert _bx(T, v100)._direct_only(g, tiers) is want
    monkeypatch.setenv("FLLIPER_FORMHP_BUFSWAP_DIRECT_ONLY", "0")
    assert _bx(T, v100)._direct_only(g, tiers) is False


def test_the_summary_line_counts_the_refusals():
    import inspect

    from flliper.srt.layers.moe import formhp_swap_cascade as SC

    b = _bx([[H, P1, P2]])
    BX.STATS["xchg_no_direct"] = 0
    for _ in range(3):
        b._no_direct()
    assert b.drv.commit_ev_stats["no_direct"] == 3
    assert "no_direct={int(cs.get('no_direct', 0))}" in inspect.getsource(SC.CascadeSwapDriver)
