# SPDX-License-Identifier: Apache-2.0
"""A partner's share of a prompt's experts in host RAM: he finds the rows that came into the file while the server runs, and the host knows what became of the share before it takes a window for whole.

WHAT IT IS FOR. A card had left the running server, its experts lived in rows of the file that were not there when the partners first looked. The host gave them those rows, every partner failed on them, and the host was to
compute their shares itself. In three prompts of 264 it did not: it had asked who failed when the answers were only queued on its card, and the partner failed behind that. Six rows of a prompt went without an expert."""

from __future__ import annotations

import os
import sys
import time
from types import MethodType, SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))

import formhp_wp11_kit as kit
import test_formhp_peercold_1026 as PK
from test_formhp_peercold_1026 import rig_factory  # noqa: F401

from flliper.srt import formhp_worker_forward as fw
from flliper.srt.layers.moe import formhp_peer_cold as PC
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

V1 = 4                                                       # (the tier of a card that leaves)


# ---- the rows ---------------------------------------------------------------------------------------------------------------------------------------------
class Alone:
    rank, world = 0, 5

    def gather(self, x):
        return [x]

    def barrier(self):
        pass


@pytest.fixture
def leaving():
    """Twelve experts, eight of them in RAM at the start; ``out()`` = a card leaves, and its four live in rows of the file that have no memory before."""
    import test_formhp_prefill_stream_1026 as ps

    from flliper.srt.layers.moe import formhp_later_rows as LR
    from flliper.srt.layers.moe.formhp_cpu_nvfp4_avx2 import ExpertGGML

    real, need = ps.arena(12), {0: 4}
    cpu = {0: [ExpertGGML(e.gu.clone(), e.down.clone(), e.sg, e.su, e.sd) for e in real[:8]]}
    share, why = PC.open_cold_share(Alone(), cpu, pin=False, later=lambda: {V1: dict(need)})
    assert share is not None, why
    PC.relocate_into_share(share, cpu, threads=1)
    share.publish(cpu)
    later = LR.LaterRows(share, cpu, {}, note=lambda n: None)

    def out():
        later.bring(V1, need)
        assert later.rows(V1, need) == 4
        for r, e in enumerate(real[8:], 8):
            row = cpu[0][r]
            row.gu.copy_(e.gu)
            row.down.copy_(e.down)
            row.sg = row.su = e.sg
            row.sd = e.sd

    def home():
        later.close(V1)
        later.forget(V1, NS(tier_of=np.zeros((1, 12), np.int8), cpu_row=np.full((1, 12), -1, np.int32)), 3)
        later.back(V1)

    yield NS(share=share, real=real, cpu=cpu, out=out, home=home, ps=ps)
    PC.SHARE["share"] = None
    LR._HELD.clear()


def _partner(w):
    return PC.PeerColdExecutor(w.share, 0, device="cpu", wave=4, tier_fn=w.ps.marlin_dense_tier_fn, emit=lambda line: None, ring_max=4)


def _computes(w, ex, mine, seed):
    """His share of a window over these rows, against the exact result of the same experts."""
    for r in mine:                                           # (the host writes a row's scales with its owner, window by window)
        w.share.scales[0, r] = (float(w.real[r].sg), float(w.real[r].sd))
    h, slots, wts = w.ps.window(seed, T=10, cold=12, n_rows=12)
    got = ex.apply(ex.stage(0, mine), h, slots, wts)
    w.ps.assert_near(got, w.ps.dense_reference(w.real, h, *PC.restrict_slots(slots, wts, mine, 12)))


def test_a_partner_computes_the_experts_of_a_card_that_left_behind_his_first_prompt(leaving):
    w, ex = leaving, _partner(leaving)
    _computes(w, ex, [1, 4, 6], 3)                           # his first prompt, every card is in: what he knows of the file is from here
    w.out()
    _computes(w, ex, [1, 9, 11], 4)
    _computes(w, ex, [8, 10], 5)
    w.home()                                                 # .. and the same rows once more: they keep their numbers and their places
    w.out()
    _computes(w, ex, [2, 8, 11], 6)
    assert ex.stats["rows_later"] == 4 and ex.stats["failures"] == 0
    with pytest.raises(ValueError, match="row 12 of layer 0 is not in the shared file"):
        ex.stage(0, [1, 12])


def test_a_partner_whose_first_prompt_comes_with_a_card_out(leaving):
    w, ex = leaving, _partner(leaving)
    w.out()
    _computes(w, ex, [0, 9], 3)


def test_a_row_that_has_no_place_in_the_file_is_no_partners(leaving):
    w, ex = leaving, _partner(leaving)
    _computes(w, ex, [1, 4], 3)
    with pytest.raises(ValueError, match="row 9 of layer 0 is not in the shared file"):
        ex.stage(0, [1, 9])                                  # (no card is out: nobody lives there, and it is not on the board)
    w.out()
    _computes(w, ex, [1, 9], 4)                              # .. which he does not take for its last word


# ---- the word ---------------------------------------------------------------------------------------------------------------------------------------------
def _only_queued(rig):
    """The way of a real card (FORMHP-SE5-DEVCOLLECT): the host has the answers added when they come, and goes on. Here they are added when it has looked who failed, which is as late as they may be."""
    ex, pc, todo = rig.host.exchange, rig.host.peer_cold, []
    collect, failures = ex.collect_chunk, pc.failures

    def queue(*a, put_before_finalize=None, **k):
        todo.append((a, k))
        if put_before_finalize is not None:
            put_before_finalize()

    def look(layer, seq):
        got = failures(layer, seq)
        while todo:
            a, k = todo.pop(0)
            collect(*a, **k)
        return got

    ex.collect_chunk, pc.failures = queue, look


def _late(rig, s=0.05):
    """The partners come to their shares only when the host has long been through with its own part of the window."""
    for peer in rig.peers.values():
        def stager(layer, rows, real=peer.cold.stager):
            time.sleep(s)
            return real(layer, rows)

        peer.cold.stager = stager


@pytest.mark.parametrize("T, sub", [(12, 8), (1000, 512)])
def test_a_share_that_fails_behind_the_hosts_look_is_not_missing(rig_factory, caplog, T, sub):  # noqa: F811
    rig, lines = rig_factory(sub_chunk=sub), []
    PK._wire(rig, fail_seat=1)
    rig.host.prefillclock.emit = lines.append
    _late(rig)
    _only_queued(rig)
    with caplog.at_level("WARNING"):
        rig.forward(T)                                       # (exact against the dense reference, layer 0 and the others)
    rig.close()
    pc = rig.host.peer_cold
    assert pc.stats["fallbacks"] == rig.peers[2].cold.stats["failures"] >= 1, "every share that failed was computed by the host, each once"
    assert pc.stats["said_waits"] >= 1 and pc.stats["said_ms"] > 0
    assert f" peer_shares_failed={pc.stats['fallbacks']}" in lines[0] and f" peer_word_waits={pc.stats['said_waits']} " in lines[0]


def test_shares_that_come_late_and_whole_are_nobody_elses(rig_factory):  # noqa: F811
    rig = rig_factory()
    stream, _sh, _lines = PK._wire(rig)
    rig.host.prefillclock.emit = lambda line: None
    _late(rig)
    _only_queued(rig)
    rig.forward(12)
    rig.close()
    pc = rig.host.peer_cold
    assert pc.stats["fallbacks"] == 0 and pc.stats["peer1"] > 0 and pc.stats["peer2"] > 0
    assert sum(len(r) for _l, _T, r in stream.calls) == pc.stats["host"], "the host computed its own part alone"


def test_a_partner_that_never_says_ends_the_pass_by_name(rig_factory):  # noqa: F811
    """Whatever keeps a partner's word away: an error, never a sum that may be wrong."""
    from flliper.srt.layers.moe.formhp_exchange import FormhpPeerDeadline

    rig = rig_factory()
    PK._wire(rig)
    rig.host.prefillclock.emit = lambda line: None
    rig.host.deadline_s = 0.3
    rig.peers[1].cold.say = lambda *a: None
    with pytest.raises(FormhpPeerDeadline, match="what became of its experts of host RAM"):
        rig.forward(12)
    rig.stop.set()


@pytest.mark.parametrize("seat", [1, 2], ids=["a 3080", "a V100"])
@pytest.mark.parametrize("queued", [False, True], ids=["waited for", "only queued"])
def test_a_recorded_piece_that_breaks_off_ends_the_pass(rig_factory, seat, queued):  # noqa: F811
    """A partner who has no share serves his pieces from a recording, and nobody counts what he computed (formhp_pass_tally). One that breaks off half way has sent the answers of the first layers and never sends another:
    the pass ends with an error by name, and nothing of it gets out."""
    from flliper.srt.layers.moe.formhp_exchange import FormhpPeerDeadline, FormhpPeerGone

    rig = rig_factory()
    rig.host.prefillclock.emit = lambda line: None
    rig.host.deadline_s = 0.5
    ex, host_ex, outs = rig.peers[seat].exchange, rig.host.exchange, []
    send, collect = ex.send_partial, host_ex.collect_chunk

    def until(partial, round_no, layer, k, n_chunks, **kw):
        if layer == 2 and k == 1:
            raise RuntimeError("planted: the piece broke off")
        return send(partial, round_no, layer, k, n_chunks, **kw)

    ex.send_partial = until
    if queued:                                               # (what a card does with an answer that does not come: it waits, and the watchdog of the round names the partner)
        def later(round_no, layer, k, plan, total, *, put_before_finalize=None, **kw):
            if put_before_finalize is not None:
                put_before_finalize()
            return collect(round_no, layer, k, plan, total, **kw)

        host_ex.collect_chunk = later
    with pytest.raises((FormhpPeerDeadline, FormhpPeerGone)):
        for layer in range(4):
            h, (ids, w) = kit.make_h(0, layer, 12), kit.make_route(0, layer, 12)
            outs.append(rig.host.moe_forward(layer, h, ids, w, shared_out=kit.shared_out(rig.W, h)))
    assert len(outs) == 2, "two layers were whole, the third is nobody's"
    rig.stop.set()


def _board(cards=3):
    sh = PC.create_local({"layers": 4, "rows": 3, "gu_shape": (1,), "down_shape": (1,), "size": 4 << 20, "expert_bytes": 128})
    sh.header[3] = 1
    pc = PC.HostPeerCold(sh, layers=4, stream_all_min=1 << 30)
    return sh, pc


def _peer(sh, seat):
    return PC.PeerColdExecutor(sh, seat, device="cpu", wave=8, stager=lambda *a: None, rank=seat + 1, emit=lambda line: None)


def test_what_the_host_knows_of_a_window():
    sh, pc = _board()
    p1, p2 = _peer(sh, 0), _peer(sh, 1)
    pc.last[0], sh.owners[0, 0] = {PC.CARD_HOST: [0], 1: [1], 2: [2]}, 8                       # (window 7)
    assert pc.unsaid(0, 7, 2) == 1
    p1.say(0, 7, -1)
    assert pc.unsaid(0, 7, 1) == 2 and pc.unsaid(0, 7, 2) == 1, "one answer of two"
    p1.say(0, 7, -2)
    p2.say(0, 6, -2)
    assert pc.unsaid(0, 7, 2) == 2, "the last round's word is not this one's"
    p2.fail(0, 7, 1, RuntimeError("planted"))
    assert pc.unsaid(0, 7, 2) is None and pc.failures(0, 7) == [(2, [2], 1)]
    # who has no share says nothing, and nobody waits for him; a pass that deals none stamps none
    pc.last[0] = {PC.CARD_HOST: [0, 1, 2], 1: [], 2: []}
    sh.owners[0, 0] = 9
    assert pc.unsaid(0, 8, 2) is None
    pc.last[0] = {1: [1], 2: [2]}
    assert pc.unsaid(0, 9, 2) is None, "the shares are an older pass's"


@pytest.mark.parametrize("word, k_end, bad", [(-1, 1, False), (-2, 2, False), (0, 1, True), (1, 1, False), (1, 2, True)])
def test_a_range_goes_on_only_with_its_share_known(word, k_end, bad):
    """A prompt's first rows go into the next layer while the others are still under way: not before it is known whether the partner's part is in them."""
    sh, pc = _board()
    p1, asked = _peer(sh, 0), []
    pc.last[0], sh.owners[0, 0] = {1: [1]}, 8

    def spin(ready, **k):
        asked.append(k["counterparty"])
        assert not ready()
        p1.say(0, 7, word)
        assert ready()

    host = NS(peer_cold=pc, exchange=NS(_spin=spin, _seat_rank=lambda s: 10 + s), deadline_s=1.0)
    for name in ("_peer_cold_said", "_pfo_peer_cold_failed"):
        setattr(host, name, MethodType(getattr(fw.FormhpHostRuntime, name), host))
    assert host._pfo_peer_cold_failed(0, NS(seq=7, k_a=1), k_end) is bad and asked == [10]


def test_the_word_is_there_before_its_stamp():
    """Another process reads the two while they are written: it must not take the last round's word for this window's."""
    sh, _pc = _board()
    p1, wrote = _peer(sh, 0), []

    class Row:
        def __setitem__(self, i, v):
            wrote.append((i, v))

    p1.share = NS(fail={(0, 2): Row()})
    p1.say(2, 7, -1)
    assert wrote == [(1, -1), (0, 8)]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
