# SPDX-License-Identifier: Apache-2.0
"""Review se5-fix-1108: the DEVCOLLECT abort and fallback paths.

CPU only. The "card" is a small simulator thread: a fake link's done event fires once its flag word is not older than ``want`` -- and, for
a chain coupled to another (the compute stream between them), only after the other chain's link fired. That is the coupling the live path
has (a chain's next link waits for the compute stream, which waits for every chain's previous link).

* a dead peer on the SECOND chain while the FIRST chain's last link waits for it: ``watch_all`` releases and raises (the per-chain watch of
  ed8eeacb4 hangs -- the mutant below shows it);
* the round guard frees a host thread blocked on the card elsewhere (not at the round's end);
* the progress deadline (a silent, live peer);
* a chunk whose credit lost its stream-ordered writer, or whose first wait is refused, falls back to the host collect BY NAME -- no half-
  queued chunk, no FormhpTransportUnusable."""

from __future__ import annotations

import os
import sys
import threading
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))

from flliper.srt import formhp_devorder as D
from flliper.srt.layers.moe import formhp_pfcpp
from flliper.srt.layers.moe import formhp_transport as ft
from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeV2, plan_chunks
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


class _Ev:
    def __init__(self):
        self.e = threading.Event()

    def query(self):
        return self.e.is_set()

    def synchronize(self):
        self.e.wait()


class _Card:
    """Fires each fake link's done event in queue order once its flag word is in (and its coupled link fired)."""

    def __init__(self):
        self.items = []   # (word view, want, ev, after-ev or None)
        self.stop = threading.Event()
        self.th = threading.Thread(target=self._run, daemon=True)

    def add(self, chain, flag_view, want, peer, after=None, label=""):
        ev = _Ev()
        chain.links.append(D.Link(flag=D.Word(flag_view), want=want, peer=peer, label=label, done=ev))
        self.items.append((flag_view, want, ev, after))
        return ev

    def _run(self):
        while not self.stop.is_set():
            for view, want, ev, after in self.items:
                if ev.query():
                    continue
                if after is not None and not after.query():
                    continue
                if ((int(view[0]) - want) & 0xFFFFFFFF) < (1 << 31):
                    ev.e.set()
            time.sleep(0.002)

    def __enter__(self):
        self.th.start()
        return self

    def __exit__(self, *a):
        self.stop.set()
        self.th.join(2.0)


def _chains_dead_second():
    """Chain A (peer 1, alive, its flag is in) whose last link is coupled to chain B (peer 2, dead, its flag never comes)."""
    win = torch.zeros(16, dtype=torch.int32)
    a, b = D.DevOrderChain(name="a"), D.DevOrderChain(name="b")
    win[0] = 5            # peer 1's flag: in
    return win, a, b


def _live(dead):
    return lambda p: ("process gone" if p in dead else None)


def test_watch_all_releases_the_dead_seat_that_blocks_a_live_seat_watched_first():
    win, a, b = _chains_dead_second()
    with _Card() as card:
        eb = card.add(b, win[1:2], 5, peer=2, label="b0")           # waits for the dead peer
        card.add(a, win[0:1], 5, peer=1, after=eb, label="a1")      # the live seat's next link behind the compute stream (behind b0)
        t0 = time.monotonic()
        with pytest.raises(D.DevOrderAbort) as ei:
            D.watch_all([a, b], live=_live({2}), deadline_s=30.0, check_every_s=0.05, drain_s=3.0)
        assert time.monotonic() - t0 < 5.0
    assert ei.value.peer == 2 and "gone (process gone)" in ei.value.why and "did NOT drain" not in ei.value.why
    assert int(win[1]) == 5   # the dead peer's word was written by the release


def test_mutant_the_old_per_chain_watch_hangs_on_the_same_round():
    """ed8eeacb4's round end: ``for ch in chains: ch.watch(...)`` -- chain A's watchdog checks only A's peers; A's last event needs B's
    release, which nobody issues. The mutant must not finish (it would block the host thread forever)."""
    win, a, b = _chains_dead_second()
    with _Card() as card:
        eb = card.add(b, win[1:2], 5, peer=2, label="b0")
        card.add(a, win[0:1], 5, peer=1, after=eb, label="a1")
        finished = threading.Event()

        def old_round_end():
            try:
                for ch in (a, b):   # the per-chain loop, each with only its own links in view
                    D.watch_all([ch], live=lambda p, ch=ch: (_live({2})(p) if any(ln.peer == p for ln in ch.links) else None),
                                deadline_s=30.0, check_every_s=0.05, drain_s=0.5)
            except D.DevOrderAbort:
                pass
            finally:
                finished.set()

        threading.Thread(target=old_round_end, daemon=True).start()
        assert not finished.wait(1.5), "the per-chain watch was expected to block on chain A"
        win[1] = 5   # free the mutant's thread (test hygiene)
        assert finished.wait(3.0)


def test_the_round_guard_frees_a_host_block_elsewhere_and_the_round_end_raises():
    win, a, b = _chains_dead_second()
    with _Card() as card:
        eb = card.add(b, win[1:2], 5, peer=2, label="b0")
        ea = card.add(a, win[0:1], 5, peer=1, after=eb, label="a1")
        guard = D.DevOrderGuard(lambda: [a, b], live=_live({2}), deadline_s=30.0, check_every_s=0.05, name="t").start()
        # the host thread blocks on the card somewhere in the middle of the round (a route stream's sync behind chain A)
        assert ea.e.wait(3.0), "the guard did not free the host block"
        with pytest.raises(D.DevOrderAbort) as ei:
            D.watch_all([a, b], live=_live({2}), deadline_s=30.0, check_every_s=0.05, scan=guard.stop())
    assert ei.value.peer == 2 and "released" in ei.value.why


def test_a_silent_live_peer_trips_the_progress_deadline():
    win, a, b = _chains_dead_second()
    with _Card() as card:
        card.add(b, win[1:2], 5, peer=2, label="b0")
        with pytest.raises(D.DevOrderAbort) as ei:
            D.watch_all([a, b], live=_live(set()), deadline_s=0.3, check_every_s=0.05, drain_s=2.0)
    assert ei.value.peer == 2 and "silent" in ei.value.why


def test_a_clean_round_returns():
    win, a, b = _chains_dead_second()
    win[1] = 5
    with _Card() as card:
        eb = card.add(b, win[1:2], 5, peer=2)
        card.add(a, win[0:1], 5, peer=1, after=eb)
        D.watch_all([a, b], live=_live(set()), deadline_s=5.0, check_every_s=0.05)


# ------------------------------------------------------------------------------------------------------------------------------ exchange
H = 16
LAYER = 2
PEERS = (1, 2, 3, 4)


@pytest.fixture(scope="module")
def _cpu_lib():
    formhp_pfcpp.prepare(("cpu",), wait=True)
    if not formhp_pfcpp.se5_available("cpu"):
        pytest.skip(f"cpu stream ops unavailable: {formhp_pfcpp._FAILED.get('cpu')}")


@pytest.fixture
def _dc_on(monkeypatch, _cpu_lib):
    monkeypatch.setattr(FormhpExchangeV2, "DC_ALLOW_CPU", True)
    monkeypatch.setenv("FLLIPER_FORMHP_SE5_DEVCOLLECT", "1")


def _world():
    import test_formhp_se5_devcollect_1108 as dc

    return dc._world(), dc._send


def test_a_credit_word_lost_at_runtime_falls_back_by_name_not_half_queued(monkeypatch, caplog, _dc_on):
    (geo, exs), send = _world()
    host = exs[0]
    plan = plan_chunks(16, geo.prefill_sub_chunk_rows)
    total = torch.zeros(16, H)
    send(exs, geo, plan, 0, 0, PEERS)
    host.collect_chunk(0, LAYER, 0, plan, total, deadline_s=5.0)        # chunk 0: device path (the seats were decided here)
    assert host._dc()["chunks"] == 1
    orig = ft.FabricTransport.flag_word
    monkeypatch.setattr(ft.FabricTransport, "flag_word", lambda self, dst, off: None if dst == 3 else orig(self, dst, off))
    send(exs, geo, plan, 0, 1, PEERS)
    with caplog.at_level("INFO"):
        host.collect_chunk(0, LAYER, 1, plan, total, deadline_s=5.0)    # chunk 1: rank 3's credit has no stream-ordered writer any more
    assert torch.equal(total, torch.full((16, H), 10.0))
    st = host._dc()
    assert st["chunks"] == 1 and st["fallback_chunks"] == 1 and host.stats.get("ready_collects", 0) == 1
    assert len(st["links"]) == len(PEERS)                                  # nothing of chunk 1 was queued
    assert any("FORMHP-SE5-DEVCOLLECT CHUNK-OFF" in r.getMessage() and "rank 3" in r.getMessage() for r in caplog.records)
    line = host.devcollect_round_end()
    assert " links=4 " in line and " fallback_chunks=1 fallback_total=1 " in line


def test_a_refused_first_wait_falls_back_by_name(monkeypatch, caplog, _dc_on):
    (geo, exs), send = _world()
    host = exs[0]
    plan = plan_chunks(8, geo.prefill_sub_chunk_rows)
    send(exs, geo, plan, 0, 0, PEERS)
    monkeypatch.setattr(D.DevOrderChain, "link", lambda self, *a, **k: None)
    total = torch.zeros(8, H)
    with caplog.at_level("INFO"):
        host.collect_chunk(0, LAYER, 0, plan, total, deadline_s=5.0)
    assert torch.equal(total, torch.full((8, H), 10.0))
    st = host._dc()
    assert st["links"] == [] and st["hdr_n"] == 0 and st["fallback_chunks"] == 1
    assert any("CHUNK-OFF" in r.getMessage() and "refused" in r.getMessage() for r in caplog.records)
    line = host.devcollect_round_end()   # ON, every chunk fell back: said per round (the boot A/B must not read it as "ran")
    assert line.startswith("FORMHP-SE5-DEVCOLLECT round=- chunks=0 links=0 ") and " fallback_chunks=1 " in line
    assert host.devcollect_round_end() is None   # the next round without a fallback: nothing


def test_compact_seat_device_path_matches_the_dense_reference_within_tolerance(_dc_on):
    """The compact x4 seat through the device collect against the dense reference, per layer, compared with a tolerance
    (no bit-identity as acceptance; the pfcompact harness also asserts its own reference inside the round)."""
    import test_formhp_pfcompact_1106 as pcm

    tmap = pcm._tier_map4()
    put_cls = pcm._Put
    put_cls.flag_word = lambda self, dst, off: (int(self.fabric.windows[dst].data_ptr()) + int(off), False)
    try:
        comp, _r, host = pcm._run_round(pcm._geo(), tmap, pcm._arenas(tmap), compact=True, pull=False, mode="random")
    finally:
        del put_cls.flag_word
    assert host._dc()["on"] and host._dc()["chunks"] > 0
    for layer, total in comp.items():
        T = total.shape[0]
        ids, wt = pcm._route(layer, T, tmap, "random", 0)
        want = pcm.kit.dense_reference(pcm.kit_weights(), layer, pcm.kit.make_h(0, layer, T), ids, wt, with_shared=False)
        assert torch.allclose(total, want, rtol=1e-3, atol=1e-3), f"layer {layer}"
    assert "hdr_unchecked=0" in host.devcollect_round_end()
