"""ds41-1227: how a prompt's pass gets its experts of host RAM is settled before its first range deals any, and holds to its end.

The first range opens layer 0's window as a streamed one: the partner cards have their shares, those of layer 1 with them, its rows are out. The policy was asked only in the last range. Wherever its answer contradicted the
threshold the first range had read, the pass went on "by the routes": the processor took experts a partner card was computing, the sums of layers 0 and 1 had them twice. That could be the verdict for the pass's prefix
class and width (any class), or a threshold left behind by a pass that had ended early.

Every pass here is counted by FORMHP-PASS-TALLY: each lookup of every layer computed once."""

from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))

import formhp_wp11_kit as kit
import test_formhp_pfovl_1026 as ov
import test_formhp_worker_forward_wp11 as wp11
from test_v100_pass_tally_1225 import Cold, counted, lib  # noqa: F401

from flliper.srt import formhp_pdconc  # noqa: F401 -- (a policy without it explores nothing)
from flliper.srt import formhp_pass_tally as tally
from flliper.srt import formhp_pf_overlap as pfo
from flliper.srt import formhp_pfpool as PP
from flliper.srt import formhp_worker_forward as fw
from flliper.srt.formhp_placement import TIER_CPU
from flliper.srt.layers.moe import formhp_cold_stream as CS
from flliper.srt.layers.moe import formhp_peer_cold as PC
from flliper.srt.layers.moe.formhp_prefill_cpu_split import PrefillCpuSplit
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

PREFIX = {0: 0, 1: 200_000, 2: 400_000}                  # a pass behind so many tokens is of that prefix class


class Server:
    """Host and two partners, the experts in host RAM split over all three and a processor that is cheap (the rig of test_v100_pass_tally_1225, its sub-chunk ``sub`` rows wide), one text of ``rows`` rows."""

    def __init__(self, monkeypatch, rows=40, sub=8):
        r = self.rig = wp11.Rig(sub_chunk=sub, peer_deadline_s=60.0)
        self.host, self.rows, self.mp, self.lines, n = r.host, rows, monkeypatch, [], kit.COUNTS[TIER_CPU]
        cold = self.host.cold_stream = Cold(r, n)
        cold.all_rows = lambda layer, n_rows, count=False: list(range(n_rows))
        board = PC.create_local({"layers": kit.L, "rows": n, "gu_shape": (1,), "down_shape": (1,), "size": 4 << 20, "expert_bytes": 128})
        board.offs[:], board.rows[:] = 0, n
        board.header[3] = 1
        pc = self.pc = self.host.peer_cold = PC.HostPeerCold(board, layers=kit.L, stream_all_min=1 << 30)
        pc.stream_all_host_only, pc.arenas, pc.pre_assign = False, cold.arenas, True
        self.host.prefillclock.emit = self.host.prefillclock.emit_bw = lambda line: None
        self.host.prefill_nosync, self.host.pfpy, apply = True, None, r.arenas[TIER_CPU].apply
        self.host.cpu_split = PrefillCpuSplit(lambda layer, h, slots, w: fw.reference_masked_partial(apply, layer, h.to(torch.float32), slots, w), cpu_per_expert_us=1.0, cpu_per_row_us=0.1,
                                              rates=lambda: (0.1, 0.01, 0.0))
        for rank, peer in r.peers.items():
            call = types.SimpleNamespace(tier_fn=lambda layer, h, slots, w: fw.reference_masked_partial(apply, layer, h, slots, w))

            def stager(layer, rows_, call=call):
                return (lambda h, slots, w: call.tier_fn(layer, h, *PC.restrict_slots(slots, w, rows_, n))), len(rows_), len(rows_) << 20

            peer.cold = PC.PeerColdExecutor(board, rank - 1, device="cpu", wave=8, stager=stager, rank=rank, emit=lambda line: None, deadline_s=60.0)
            peer.cold._stream = call
        monkeypatch.setattr(CS, "_graph_max_rows", lambda: 0)
        self.toy, self.x = ov.make_toy(r), ov.tokens(rows)

    def policy(self, threshold, **kw):
        pol = CS.StreamAllPolicy(6144, floor=1, grid=1, emit=self.lines.append, **kw)
        pol.threshold = threshold
        for t in (self.host.cold_stream, self.pc):
            pol.add_target(t)
        self.host.cold_stream.policy = pol
        self.mp.setattr(CS, "ACTIVE_POLICY", [pol])
        self.modes, begin = [], pol.begin_round
        pol.begin_round = lambda *a, **k: self.modes.append(begin(*a, **k)) or self.modes[-1]
        return pol

    def run(self, prefix=0):
        """The text as one pass in two ranges -> the answer; the experts of the partner cards in every layer are in ``shares``."""
        self.mp.setattr(PP, "pass_prefix", lambda: prefix)
        self.shares, assign = {}, self.pc.assign

        def dealt(layer, *a, **k):
            out = assign(layer, *a, **k)
            self.shares[layer] = max(self.shares.get(layer, 0), sum(len(self.pc.last[layer].get(c, ())) for c in (1, 2)))
            return out

        self.pc.assign = dealt
        try:
            return ov.wavefront(self.rig, self.toy, self.x, self.host.a_rows(self.rows))[0]
        finally:
            self.pc.assign = assign

    def truth(self, counted):  # noqa: F811
        """The answer of a streamed pass nobody turns, and that there was something to be counted twice in layers 0 and 1."""
        self.policy(1, explore=False)
        y = self.run()
        assert self.modes == ["stream_all"] and self.shares[0] > 0 and self.shares[1] > 0 and once(counted())
        return y

    def close(self):
        self.rig.stop.set()
        for t in self.rig.threads:
            t.join(10.0)


def once(judged):
    """Every lookup of every layer was computed once."""
    p, wrong, n = judged
    assert not p.failed and n["windows"] == kit.L
    return wrong == []


@pytest.fixture
def server(monkeypatch):
    made = []
    yield lambda *a, **k: made.append(Server(monkeypatch, *a, **k)) or made[-1]
    for s in made:
        s.close()


@pytest.mark.parametrize("cls", [0, 1, 2])
def test_a_verdict_against_the_threshold(server, counted, cls):  # noqa: F811
    """The threshold is below the pass's width, its class and width have been measured faster by the routes."""
    s = server()
    want = s.truth(counted)
    pol = s.policy(1, explore=False)
    pol.cell_verdict = lambda pb, c: ("routed", 1.5, 2) if c == cls else None
    for _ in range(2):
        pol.threshold = 1                                   # (a pass by the routes moves it at its end)
        got = s.run(PREFIX[cls])
        assert once(counted()) and torch.equal(got, want) and s.host.cold_stream.stream_all_min == s.pc.stream_all_min == pol.threshold
    assert s.modes == ["routed"] * 2 and s.host.ways_kept == 0
    said = [line for line in s.lines if "against the threshold" in line]
    assert len(said) == 1 and f"class={cls} runs routed" in said[0]


def test_the_other_way_round(server, counted):  # noqa: F811
    """Below the threshold the first range opens no window; told to stream all the same, the pass does from its first window on."""
    s = server()
    want = s.truth(counted)
    for verdict, mode in ((None, "routed"), ("stream_all", "stream_all")):
        s.policy(10_000, explore=False).cell_verdict = lambda pb, c, verdict=verdict: (verdict, 0.5, 2) if verdict else None
        got = s.run()
        assert s.modes == [mode] and once(counted()) and torch.equal(got, want), verdict


@pytest.mark.parametrize("counted", ["calls"], indirect=True)
@pytest.mark.parametrize("rows", [2816, 2943])
def test_behind_a_pass_that_ended_early(server, counted, rows):  # noqa: F811
    """A pass of 256 rows tries out "stream all" and never comes to its end: the threshold stands at 256. The next one is just below the real one."""
    s = server(rows=rows, sub=2048)
    want = s.truth(counted)
    pol = s.policy(2944)
    assert pol.begin_round(256, 0) == "stream_all" and s.host.cold_stream.stream_all_min == s.pc.stream_all_min == 256      # .. and no note_pass
    got = s.run()
    assert once(counted()) and torch.equal(got, want) and s.modes == ["stream_all", "routed"]
    assert s.host.cold_stream.stream_all_min == s.pc.stream_all_min == pol.threshold and s.host.ways_kept == 0


def last_piece(s, first, keep):
    """A prompt's last piece: its rows run in two ranges up to layer ``first``, from there on its last ``keep`` alone, as one (the upper blocks owe the prompt's last tokens and no others)."""
    host, toy, T, m = s.host, s.toy, s.rows, s.host.a_rows(s.rows)
    st, wf, counting = ov.ReqState(T), pfo.Wavefront(T, m), []

    def through(x, start, layers, moe):
        for layer in layers:
            h = ov.dense(toy, st, layer, x, start)
            ids, w = ov.route(toy, layer, h)
            out = moe(layer, h, ids, w, kit.shared_out(toy.W, h))
            x = torch.clamp(torch.round(h.float() + out.float() / 64.0), -3, 3).to(kit.DT)
        return x

    def ranged(layer, h, ids, w, shared):
        wave, child = pfo.current()
        out = host.moe_forward_wavefront(wave, child, layer, h, ids, w, shared)
        if child and layer == first - 1:            # (without greenlets, as here, a range has a thread of its own and the pass that is counted is a thread's: it goes on with the one of the narrower windows)
            counting.append(tally.now())
            tally._HERE.p = None
        return out

    parts = wf.run(*(lambda a=a, e=e: through(s.x[a:e], a, range(first), ranged) for a, e in ((0, m), (m, T))))
    tally._HERE.p = counting[0]
    return through(torch.cat(parts)[-keep:], T - keep, range(first, kit.L), lambda layer, h, ids, w, shared: host.moe_forward(layer, h, ids, w, shared_out=shared))


@pytest.mark.parametrize("keep", [36, 12, 5])
def test_the_narrower_windows_behind_the_ranges(server, counted, keep):  # noqa: F811
    """Every window goes by its OWN width against the one threshold of the pass: above it streamed like those before (36 rows), below it by the routes (12, 5). What the last wide window dealt ahead was for its width:
    it is dealt anew, before the partner cards are asked for anything."""
    s = server()
    s.mp.setattr(PP, "pass_prefix", lambda: 0)
    s.policy(10_000, explore=False)
    answers = []
    for threshold, mode in ((10_000, "routed"), (30, "stream_all"), (30, "stream_all")):
        s.policy(threshold, explore=False)
        ahead = s.pc.stats["pre_assigned"]
        answers.append(last_piece(s, 2, keep))
        assert once(counted()) and s.modes == [mode], (threshold, s.modes)
        assert s.pc.stats["pre_assigned"] - ahead == (0 if mode == "routed" else 3 if keep > 30 else 2)            # layers 1 and 2 (3) were on the board a window early
    assert torch.equal(answers[1], answers[0]) and torch.equal(answers[2], answers[0]) and s.host.ways_kept == 0


@pytest.mark.parametrize("at", ["layer 0", "layer 1", "layer 1, dealt ahead"])
def test_the_net(server, counted, caplog, at):  # noqa: F811
    """Something turns the threshold behind the first range's back all the same: the pass stays what it was dealt as, and one line a start says so."""
    s = server()
    want = s.truth(counted)
    pol = s.policy(1, explore=False)
    host, cold, pc = s.host, s.host.cold_stream, s.pc

    def turn():
        cold.stream_all_min = pc.stream_all_min = s.rows + 1

    assign, refusal = pc.assign, host.split_refusal
    asked = []
    with caplog.at_level("ERROR"):
        for _ in range(2):
            asked.clear()
            if at.endswith("ahead"):                        # between the window that dealt layer 1 ahead and layer 1's first range
                host.split_refusal = lambda T: (asked.append(T), len(asked) == 2 and turn(), refusal(T))[-1]
            else:
                pc.assign = lambda layer, *a, **k: (assign(layer, *a, **k), layer == int(at[-1]) and turn())[0]
            got = s.run()
            pc.assign, host.split_refusal = assign, refusal
            assert once(counted()) and torch.equal(got, want)
            assert cold.stream_all_min == pc.stream_all_min == pol.threshold == 1       # (behind the pass the threshold is the policy's)
    said = [r.getMessage() for r in caplog.records if "WAY KEPT" in r.getMessage()]
    assert len(said) == 1 and f"layer={at[6]} rows={s.rows}" in said[0] and host.ways_kept >= 2
