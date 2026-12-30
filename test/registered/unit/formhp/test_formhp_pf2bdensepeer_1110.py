# SPDX-License-Identifier: Apache-2.0
"""formhp-pfgap-1110 (component "prefill"), PF2b's dense weights go VRAM -> VRAM ONCE per episode onto the stage card and come BACK the same way
(the host pinned mirror stays the emergency path only). Until now the 5090 reloaded its released dense pages from the host mirror (``choose_source`` took the peer only
when faster, and the END2 order had destroyed the stage copies before C3).

Pinned here, CPU, over the fakes of test_formhp_pf2bdensefree_1110 / test_formhp_pf2b_end2_1109:
  * ``choose_source``: a live stage copy is THE source, the host mirror only without one;
  * ``DenseFree.reload``: per tensor the peer, a peer read that raises falls back to the mirror (counted ``peer_failed``), a tensor without a peer copy (V100 stage) uses the mirror;
  * ``PlaceSwap.dense_peer_src``: only while the swap is ACTIVE and the ops can read a peer;
  * ``DeviceXferOps.dense_peer_read``: the bytes of the put's BAR1 address land in the 5090 tensor, a size mismatch is refused by name;
  * the ORDER (executor, END2): with a release open the swap's end waits for C3, the reload reads the stage copies BEFORE it, the booking's account goes back after both;
    without a peer source the swap ends at C1 as before; the swap ends once (a second ``request_end`` would turn it into an abort);
  * MUTANTS in the run script: the swap still ends at C1; the peer is not preferred.
"""

from __future__ import annotations

import logging
import types

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_pf2b_end2_1109 as E2T  # noqa: E402
from test_formhp_pf2b_end2_1109 import _end2_reset  # noqa: E402,F401  (autouse fixture of the END2 harness: resets the module state, patches the digest / fits)
from test_formhp_pf2b_exec_1109 import _reset  # noqa: E402,F401  (autouse fixture of the executor harness)
from test_formhp_pf2bdensefree_1110 import FakeOps, _card_with_layers  # noqa: E402

from flliper.srt import formhp_pf2b_densefree as DF  # noqa: E402
from flliper.srt import formhp_pf2b_xfer as X  # noqa: E402

XT, EV, _until = E2T.XT, E2T.EV, E2T._until


@pytest.fixture(autouse=True)
def _densepeer_reset():
    DF.reset_for_tests()
    yield
    DF.reset_for_tests()


# ---------------------------------------------------------------------------------------------------------------------------
# the source choice and the reload
# ---------------------------------------------------------------------------------------------------------------------------
def test_a_live_stage_copy_is_the_source_whatever_the_rates():
    assert DF.choose_source(1 << 30, peer_alive=True, peer_gbps=1.0, host_gbps=99.0) == "peer"   # RED before: "host" (the peer had to be faster)
    assert DF.choose_source(1 << 30, peer_alive=True) == "peer"
    assert DF.choose_source(1 << 30) == "host" and DF.choose_source(1 << 30, peer_alive=False, peer_gbps=99.0) == "host"


def test_reload_reads_the_peer_where_there_is_one_and_the_mirror_elsewhere():
    c, ts, _o = _card_with_layers()
    df = DF.DenseFree(FakeOps(c))
    df.release(ts, 1)
    got = []
    peers = {k: (lambda t, k=k: got.append(t.name)) for k in ("layers.0/w", "layers.1/w")}      # layers 2, 3: a V100 stage -> no peer copy
    r = df.reload(1, peer_src=peers)
    assert sorted(got) == ["w0", "w1"] and r.source == "host=2/peer=2" and df.resident


def test_a_peer_read_that_raises_falls_back_to_the_mirror_counted_and_named(caplog):
    c, ts, _o = _card_with_layers()
    df = DF.DenseFree(FakeOps(c))
    df.release(ts, 1)

    def bad(_t):
        raise RuntimeError("BAR1 read refused")

    with caplog.at_level(logging.WARNING):
        r = df.reload(1, peer_src={"layers.0/w": bad, "layers.1/w": lambda t: None})
    assert r.source == "host=3/peer=1/peer_failed=1" and df.resident
    assert any("peer read of layers.0/w failed" in x.getMessage() for x in caplog.records)
    assert ts["layers.0/w"].refilled                                  # the mirror landed the bytes the peer could not


def test_no_peer_source_is_todays_mirror_reload():
    c, ts, _o = _card_with_layers()
    df = DF.DenseFree(FakeOps(c))
    df.release(ts, 1)
    assert df.reload(1).source == "host=4/peer=0"


# ---------------------------------------------------------------------------------------------------------------------------
# the place swap hands out the peer sources only while the stage copies exist
# ---------------------------------------------------------------------------------------------------------------------------
class _ReaderOps:
    def dense_peer_read(self, put):
        return lambda t: ("read", put.key)


def _swap(ops, puts):
    plan = types.SimpleNamespace(to_host=[], intra=[], dense=puts, dense_bytes=sum(p.nbytes for p in puts))
    return X.PlaceSwap(plan, ops)


def test_dense_peer_src_only_while_the_swap_is_active_and_the_ops_can_read():
    puts = [X.DensePut(card=1, key="layers.3/w", layer=3, field="w13", byte_off=64, nbytes=16)]
    sw = _swap(_ReaderOps(), puts)
    assert sw.dense_peer_src() == {}                                  # idle
    for st in ("read", "dense", "intra_back", "unlend", "abort", "idle"):
        sw.state = st
        assert sw.dense_peer_src() == {}, st
    sw.state = "active"
    assert list(sw.dense_peer_src()) == ["layers.3/w"] and sw.dense_peer_src()["layers.3/w"](None) == ("read", "layers.3/w")
    assert _swap(types.SimpleNamespace(), puts).__class__ is X.PlaceSwap
    sw2 = _swap(types.SimpleNamespace(), puts)
    sw2.state = "active"
    assert sw2.dense_peer_src() == {}                                 # ops without a peer reader (a V100-only plan): the mirror


def test_dense_peer_read_lands_the_bytes_of_the_puts_address_in_the_5090_tensor():
    peer_mem = torch.arange(256, dtype=torch.uint8)                   # "the 3080's field array" as the 5090 sees it (here: host memory at a raw address)
    base = int(peer_mem.data_ptr())
    lanes = types.SimpleNamespace(ptr=lambda seat, layer, field, slot: base)
    ops = object.__new__(X.DeviceXferOps)
    ops.lanes, ops.seat_of = lanes, {1: 0}
    put = X.DensePut(card=1, key="m/w", layer=2, field="w13", byte_off=100, nbytes=32, field_off=36)   # into the field: 100 - 36 = 64
    dst = torch.zeros(32, dtype=torch.uint8)
    ops.dense_peer_read(put)(dst)
    assert torch.equal(dst, peer_mem[64:96])
    with pytest.raises(X.XferRefused, match="peer read of m/w"):
        ops.dense_peer_read(put)(torch.zeros(16, dtype=torch.uint8))


# ---------------------------------------------------------------------------------------------------------------------------
# the executor's order (END2): the reload reads the stage copies BEFORE the swap's end; the account goes back after both
# ---------------------------------------------------------------------------------------------------------------------------
class PeerSwap(XT.FakeSwap):
    """FakeSwap that records its end in EV and, while not ended, hands out peer sources that record their reads in EV."""

    def __init__(self, peers=True):
        super().__init__()
        self.peers, self.end_calls = peers, 0

    def request_end(self):
        self.end_calls += 1
        EV.append(("swap_end",))
        super().request_end()

    def dense_peer_src(self):
        if not self.peers or self.ended:
            return {}
        return {"layers.0/w": lambda t: EV.append(("peer_read", "layers.0/w")), "layers.1/w": lambda t: EV.append(("peer_read", "layers.1/w"))}


def _episode(monkeypatch, swap):
    E2T._record_book(monkeypatch)
    cfgs, ctl, pg = E2T._host_world(monkeypatch)
    ex, ep, ctl, holder, finals, haus = XT.make([("5090", 0, 4), ("3080a", 4, 8)], swap=swap, control=ctl, boot=cfgs[0])
    assert XT._drive(ex, XT.batch([8])) is not None
    run = ex.run
    c, ts, _o = _card_with_layers()
    df = DF.DenseFree(FakeOps(c))
    run.env.dense_free, run.env.dense_sources = df, (lambda plan, mr: ts)
    run._dense_release(None)
    assert not df.resident and run.end2
    EV.clear()
    ep.ended = True
    ex._on_forward(XT.MR, XT.batch([5]))      # the END goes out (C1); NOT on_forward: its guard would wait for C3 / the fence by itself (own test below)
    ep.pf2b_deferred = True
    return ex, ep, ctl, run, df, haus


def _finish(ctl, run):
    assert _until(lambda: ("stop", 0, run.episode) in EV)
    ctl.peer_stop(1, run.episode)
    ctl.peer_stop(2, run.episode)
    assert _until(lambda: run.close_phase == "C2" or run.close_phase == "C3")
    ctl.peer_free(1, run.episode)
    ctl.peer_free(2, run.episode)
    assert _until(lambda: run.close_phase == "C3")


def test_the_swap_ends_after_the_peer_reload_not_at_c1(monkeypatch):
    sw = PeerSwap(peers=True)
    ex, ep, ctl, run, df, haus = _episode(monkeypatch, sw)
    assert sw.end_calls == 0 and run.swap_end_due, "C1 must leave the swap active: the stage copies are the reload's source"   # RED before: ended at C1
    _finish(ctl, run)
    assert sw.end_calls == 0 and not df.resident                       # C3 is reached, but nobody has run it yet
    assert ex.tick("ack") == 0 and run.close_phase == "done"
    names = [e[0] for e in EV]
    assert names.count("peer_read") == 2 and names.count("swap_end") == 1 and sw.end_calls == 1
    assert max(i for i, n in enumerate(names) if n == "peer_read") < names.index("swap_end")          # read first, tear down after
    assert df.resident and df.last.source == "host=2/peer=2" and run.swap_ended and not run.swap_end_due
    assert ("book_end", "haus") in EV and EV.index(("peer_read", "layers.0/w")) < EV.index(("book_end", "haus"))


def test_without_a_peer_source_the_swap_ends_at_c1_as_before_and_the_mirror_reloads(monkeypatch):
    sw = PeerSwap(peers=False)
    ex, ep, ctl, run, df, haus = _episode(monkeypatch, sw)
    assert sw.end_calls == 1 and not run.swap_end_due and run.swap_ended
    _finish(ctl, run)
    assert ex.tick("ack") == 0 and run.close_phase == "done"
    assert df.resident and df.last.source == "host=4/peer=0" and sw.end_calls == 1


def test_the_swap_end_is_sent_once(monkeypatch):
    sw = PeerSwap(peers=False)
    from flliper.srt import formhp_pf2b_exec as EX

    run = EX.EpisodeRun(types.SimpleNamespace(), EX.HostEnv(), episode=3)
    run.swap = sw
    EV.clear()
    run._swap_end()
    run._swap_end()
    run.swap_end_due = True
    run._swap_end()
    assert sw.end_calls == 1 and run.swap_ended and not run.swap_end_due


def test_a_dead_writer_still_ends_the_swap_at_the_scheduler_thread():
    from flliper.srt import formhp_pf2b_exec as EX

    sw = PeerSwap(peers=True)
    run = EX.EpisodeRun(types.SimpleNamespace(), EX.HostEnv(), episode=4)
    run.swap, run.end2, run.swap_end_due, run.close_phase = sw, True, True, "C3K"
    EV.clear()
    run._close_step()
    assert sw.end_calls == 1 and not run.swap_end_due


def test_the_guards_host_mirror_reload_ends_a_swap_that_is_still_due(monkeypatch):
    from flliper.srt import formhp_pf2b_exec as EX

    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_END_FENCE_S", "0.05")
    c, ts, _o = _card_with_layers()
    df = DF.DenseFree(FakeOps(c))
    sw = PeerSwap(peers=True)
    env = EX.HostEnv(dense_free=df, dense_sources=lambda plan, mr: ts)
    run = EX.EpisodeRun(types.SimpleNamespace(), env, episode=5)
    run.end2, run.plan, run.swap = True, types.SimpleNamespace(stages=[]), sw
    run._dense_release(None)
    run.swap_end_due = True
    ex = EX.HostPassExecutor(env_factory=lambda: env, ep_source=lambda: None)
    ex.run = run
    EV.clear()
    ex._dense_guard()
    assert df.resident and sw.end_calls == 1 and not run.swap_end_due
