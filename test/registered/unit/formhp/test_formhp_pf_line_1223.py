# SPDX-License-Identifier: Apache-2.0
"""qwen-uebertrag-1223 (FORMHP-PFLINE): the marks of a wide pass on the REAL host runtime and its real wavefront (the exchange over the fake fabric), and what the line says about a card that is made up."""
from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(__file__))

import pytest

import test_formhp_pfovl_1026 as ovl
from flliper.srt import formhp_denseclock as dc
from flliper.srt import formhp_pf_line as PL

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=20, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

rig_factory = ovl.rig_factory


class Card:
    """A card as slow as told: every event is passed ``work`` ms behind the one before it, never before the thread set it."""

    def __init__(self, clock, work):
        self.clock, self.work, self.t = clock, work, 0.0

    def event(self):
        c = self

        class E:
            def record(self):
                c.t = self.t = max(c.t + c.work(), c.clock() * 1e3)

            def query(self):
                return True

            def elapsed_time(self, other):
                return other.t - self.t

        return E()


@pytest.fixture
def every_pass(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PFLINE", "1")
    monkeypatch.setattr(PL, "WIDE_ROWS", 1)
    monkeypatch.setattr(PL, "_KINDS", [])


def _marked(rig_factory, T, ranges=True):
    import time

    rig = rig_factory()
    card = Card(time.perf_counter, lambda: 0.01)
    said = []
    ln = PL.Line(card.event, emit=said.append)
    rig.host._pf_line = ln
    toy, x = ovl.make_toy(rig), ovl.tokens(T)
    m = rig.host.a_rows(T)
    y, _ = ovl.wavefront(rig, toy, x, m) if ranges else ovl.sequential(rig, toy, x, [0])
    rig.close()
    return ln, said, y, m


def test_the_marks_stand_in_the_order_the_card_runs_them(rig_factory, every_pass):
    ln, said, y, m = _marked(rig_factory, 40)
    assert len(ln.todo) == 1 and not ln.on
    head, marks = ln.todo[0][:2]
    assert f"rows=40 ranges={m}/{40 - m}" in head
    names = [(l, n) for l, n, _h, _e in marks]
    inner = [n for l, n in names[names.index((1, "in")): names.index((1, "out")) + 1]]
    chunks = 5
    assert inner[:3] == ["in", "wire", "put"] and "cold" in inner and [n for n in inner if n[0] == "c" and n[1:].isdigit()] == [f"c{k}" for k in range(chunks)]
    ka = m // ovl.kit.geometry().prefill_sub_chunk_rows
    at = inner.index("hand0")
    assert inner[at - 1] == f"c{ka - 1}" and inner[at: at + 3] == ["hand0", "early0", "back0"] and names[names.index((1, "in")) + at + 1] == (2, "early0") and inner[-1] == "out"
    card_of = [e.t for _l, _n, _h, e in marks]
    assert card_of == sorted(card_of)
    plain = rig_factory()
    y0, _ = ovl.wavefront(plain, ovl.make_toy(plain), ovl.tokens(40), m)
    plain.close()
    assert (y == y0).all()                                                          # the marks change nothing
    ln.collect(now=1e12)
    assert said and all(z.startswith(PL.MARK) for z in said) and "hand0>early0=" in said[0] and "kind=all" in said[0]


def test_a_pass_of_one_range_and_a_switched_off_line(rig_factory, every_pass, monkeypatch):
    ln, _said, _y, _m = _marked(rig_factory, 40, ranges=False)
    names = [n for l, n, _h, _e in ln.todo[0][1] if l == 1]
    assert names[0] == "in" and names[-1] == "out" and not [n for n in names if n.startswith(("hand", "early"))]
    monkeypatch.setenv("FLLIPER_FORMHP_PFLINE", "0")
    ln, _said, _y, _m = _marked(rig_factory, 40)
    assert not ln.todo and not ln.marks


def test_one_pass_in_n_and_wide_ones_only(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PFLINE", "3")
    ln = PL.Line(lambda: None)
    on = []
    for rows in (14336, 2048, 14336, 14336, 14336, 14336, 14336, 14336):
        ln.begin(1, rows, "x")
        on.append(ln.on)
    assert on == [True, False, False, False, True, False, False, True]
    monkeypatch.delenv("FLLIPER_FORMHP_PFLINE")
    from flliper.srt.environ import envs
    from flliper.srt import formhp_pf2b_switches as sw

    assert envs.FLLIPER_FORMHP_PFLINE.get() == PL.EVERY and "FLLIPER_FORMHP_PFLINE" in sw.NAMES


def _made_up(card_ms, host_ms, layers=6):
    """Layers of three steps: in > tier > out > (dense) in ..; the thread needs ``host_ms`` a step, the card ``card_ms``, and never starts before the thread told it to."""
    marks, h, c = [], 0.0, 0.0
    for l in range(layers):
        for n, step in (("in", 2), ("tier", 0), ("out", 1)):
            if marks:
                h += host_ms[step]
                c = max(c, h - host_ms[step]) + card_ms[step]
            e = Card(lambda: 0, lambda: 0).event()
            e.t = max(c, h)
            c = e.t
            marks.append((l, n, h / 1e3, e))
    return marks


def test_the_line_tells_a_card_that_works_from_one_that_waits(monkeypatch):
    monkeypatch.setattr(PL, "_KINDS", ["gdn", "gdn", "attn", "gdn", "gdn", "gdn"])
    busy = PL.report("h", _made_up((5.0, 5.0, 10.0), (1.0, 1.0, 1.0)))
    assert len(busy) == 2 and all("dry=0.0" in z for z in busy) and "in>tier=5.00/1.00/" in busy[0] and "out>in=10.00/1.00/" in busy[0], busy
    assert "kind=gdn layers=3" in busy[0] and "kind=attn layers=1" in busy[1]
    dry = PL.report("h", _made_up((1.0, 1.0, 1.0), (4.0, 4.0, 4.0)))
    assert "(dry 3/3)" in dry[0] and "kind=attn" in dry[1] and "dry=3.0" in dry[1]
    late = _made_up((1.0, 1.0, 1.0), (1.0, 1.0, 1.0))
    late[-1][3].query = lambda: False
    assert PL.report("h", late) == [] and PL.report("h", late[:2]) == []


def test_it_never_breaks_a_pass(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PFLINE", "1")

    def broken():
        raise RuntimeError("no stream")

    ln = PL.Line(broken)
    ln.begin(1, 20000, "x")
    ln.mark(0, "in")
    assert not ln.on and ln.marks == []
    ln.end()
    assert not ln.todo


def _on(monkeypatch, layers=2):
    """A line whose pass runs, installed as the process's one."""
    import time

    monkeypatch.setenv("FLLIPER_FORMHP_PFLINE", "1")
    ln = PL.Line(Card(time.perf_counter, lambda: 0.01).event)
    monkeypatch.setitem(PL._LINE, "obj", ln)
    monkeypatch.setattr(dc, "_ARMED", None)
    return ln


def test_the_steps_between_two_marks_have_their_layer_and_their_range(monkeypatch):
    ln = _on(monkeypatch)
    dc.dense_mark("block")
    PL.step("zero")                                                                     # no pass is marked: nothing
    ln.begin(7, 20000, "6144/8192")
    PL.step("zero")
    assert ln.marks == []                                                               # nothing before the first of the forward's own marks
    for name in ("in", "tier"):
        ln.mark(0, name)
    PL.step("zero")
    ln.mark(0, "cold")
    ln.mark(0, "hand0")
    dc.dense_mark("in", 1, "attn")
    dc.dense_mark("hc_attn")
    PL.step("cells0")
    with dc.paused():
        dc.dense_mark("block")                                                          # on another stream: no mark
    dc.dense_mark("~attn")
    ln.mark(1, "early0")
    ln.mark(0, "back0")
    PL.step("comp")
    ln.mark(0, "out")
    dc.dense_mark("hc_attn")
    ln.mark(1, "in")
    PL.step("zero")
    ln.mark(1, "out")
    assert [(la, n) for la, n, _h, _e in ln.marks] == [
        (0, "in"), (0, "tier"), (0, "zero"), (0, "cold"), (0, "hand0"), (1, "0:in"), (1, "0:hc_attn"), (1, "0:cells0"), (1, "0:~attn"), (1, "early0"), (0, "back0"), (0, "comp"), (0, "out"),
        (1, "L:hc_attn"), (1, "in"), (1, "zero"), (1, "out")]
    ln.end()
    assert dc._ARMED is None and len(ln.todo) == 1
    dc.dense_mark("block")
    PL.step("zero")
    assert ln.marks == []


def test_a_decode_graph_that_is_being_recorded_keeps_its_clock(monkeypatch):
    ln = _on(monkeypatch)
    clock = object()
    monkeypatch.setattr(dc, "_ARMED", clock)
    ln.begin(1, 20000, "x")
    assert ln.on and dc._ARMED is clock
    ln.end()
    assert dc._ARMED is clock


def test_a_pass_that_never_ended_stops_marking(monkeypatch):
    """The pass ends in an exception: what runs next (decode rounds) must not mark for ever, and must find the clock's place free."""
    ln = _on(monkeypatch)
    monkeypatch.setattr(PL, "MAX_MARKS", 10)
    ln.begin(1, 20000, "x")
    ln.mark(0, "in")
    for _ in range(30):
        dc.dense_mark("block")
    assert not ln.on and ln.marks == [] and dc._ARMED is None
    ln.begin(2, 20000, "x")
    ln.mark(0, "in")
    ln.begin(3, 20000, "x")                                                             # the next wide pass begins while the one before is still open
    assert ln.on and ln.marks == [] and dc._ARMED is ln._stand_in
    ln.end()
    assert dc._ARMED is None


def test_the_cold_stream_names_its_steps_and_computes_the_same(monkeypatch):
    """The real stream of a grouped format with scales (the Qwen's), on the CPU: every step once a layer, in order, and not one value changes."""
    import torch

    import test_formhp_coldgroupnvfp4_pkgG as pg

    def layers(ln):
        arenas, cs = pg._cs()
        outs = []
        for layer in range(pg.LAYERS):
            if ln is not None:
                ln.mark(layer, "tier")
            outs.append(cs(layer, *pg.window(10 + layer)))
            if ln is not None:
                ln.mark(layer, "cold")
        assert cs.stats["grouped_calls"] == pg.LAYERS
        return outs

    want = layers(None)
    ln = _on(monkeypatch)
    ln.begin(1, 20000, "x")
    got = layers(ln)
    steps = ["tier", "zero", "plan", "wait", "conv", "slot", "comp", "ahead", "cold"]
    if not torch.cuda.is_available():
        steps.remove("wait") if "wait" not in [n for _l, n, _h, _e in ln.marks] else None
    assert [(la, n) for la, n, _h, _e in ln.marks] == [(la, n) for la in range(pg.LAYERS) for n in steps]
    assert all(torch.equal(a, b) for a, b in zip(want, got))


def test_the_model_names_its_kinds():
    import inspect

    from flliper.srt.models import qwen4_exp as q

    assert '_pf_line.kinds([getattr(layer, "DENSE_KIND", "-") for layer in self.layers])' in inspect.getsource(q.Qwen4ExpModel)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))


def test_a_pass_is_written_down_on_every_card(rig_factory, every_pass, monkeypatch, tmp_path):
    """qwen-1224 (FLLIPER_FORMHP_PFLINE_DUMP): the host's marks with the requests beside them, and each partner's pieces -- the real host runtime, its wavefront and two real partner loops."""
    import json
    import time

    from flliper.srt import formhp_pass_profile as pp
    from flliper.srt.layers.moe import formhp_peer_cardclock as cc

    monkeypatch.setattr(pp, "folder", lambda: str(tmp_path))
    monkeypatch.setattr(PL, "_DUMP", {"want": "", "left": 0})
    monkeypatch.setenv(PL.DUMP_ENV, "3")                                                # (one process here: the host and its two partners count down together)
    rig = rig_factory()
    ln = PL.Line(Card(time.perf_counter, lambda: 0.01).event, emit=lambda s: None)
    rig.host._pf_line = ln
    monkeypatch.setattr(PL, "_LINE", {"obj": ln, "tried": True})
    toy, x = ovl.make_toy(rig), ovl.tokens(40)
    ovl.wavefront(rig, toy, x, rig.host.a_rows(40))
    end = time.monotonic() + 5.0
    while len(list(tmp_path.glob("*-r[12].json"))) < 2 and time.monotonic() < end:
        time.sleep(0.01)
    ln.collect(now=time.monotonic() + 10)
    assert PL._DUMP["left"] == 0
    ln.begin(99, 40, "16/24")                                                            # three were asked for: the next pass is only marked
    assert ln.on and not ln.dump
    ln.side(1, "put0>0")
    ln.end()
    assert not ln.sides
    rig.close()
    data = {int(f.stem.rsplit("-r", 1)[1]): json.loads(f.read_text()) for f in tmp_path.glob("pf-line-*.json")}
    assert sorted(data) == [0, 1, 2] and len({d["round"] for d in data.values()}) == 1
    host, chunks, layers = data[0], 5, ovl.kit.geometry().layers_per_round
    at = {}
    for layer, name, thread, card in host["sides"]:
        at[(layer, name)] = card
        assert card >= thread - 1.0                                                     # (ms since the first mark, both; the card is never ahead)
    for layer in range(1, layers):                                                      # (the first range's first requests go out before the first window opens: the pass is marked from there)
        for k in range(chunks):
            for seat in (0, 1):
                assert at[(layer, f"put{k}>{seat}")] <= at[(layer, f"sent{k}>{seat}")]
    assert len(host["marks"]) > 10 * layers and [m[3] for m in host["marks"]] == sorted(m[3] for m in host["marks"])
    for r in (1, 2):
        d = data[r]
        assert d["seat"] == r - 1 and d["chunks"] == chunks and [p for p, _t in d["marks"]].count("send") == chunks * layers and [p for p, _t in d["marks"]].count("req0") == layers - 1        # (the clock starts with the first request in)
        assert [t for _p, t in d["marks"]] == sorted(t for _p, t in d["marks"])
    assert cc.PHASES[0] == "req0"


def test_when_each_card_s_experts_are_on_the_link(monkeypatch, tmp_path):
    """ds41-1228: five cards share one link to the host, and sums of means do not say what it carried at a moment. The 5090's waves stand beside its marks, a partner's loads in its own file."""
    import json
    import types

    import test_formhp_coldgroup_1031 as G
    from flliper.srt import formhp_pass_profile as pp
    from flliper.srt.layers.moe import formhp_cold_stream as CS
    from flliper.srt.layers.moe import formhp_peer_cardclock as cc

    seen = []
    monkeypatch.setattr(PL, "_LINE", {"obj": types.SimpleNamespace(on=True, dump=True, side=lambda layer, name: seen.append(name), step=lambda name: None), "tried": True})
    arenas, cs = G._cs(ring_slots=12, wave=2, layers=2)
    G._run(cs, arenas)
    assert seen and seen[::2] == ["load:2"] * (len(seen) // 2) and seen[1::2] == ["loaded:2"] * (len(seen) // 2) and len(seen) == 2 * 10       # five waves a layer

    monkeypatch.setattr(pp, "folder", lambda: str(tmp_path))
    spans = CS._Spans(cuda=True)
    lane = object()
    spans.pending += [("h2d", 1.0, 1.04), ("wait_copy", 1.01, 1.02), ("h2d", lane, lane), ("h2d", 1.1, 1.13)]                             # (a lane's job has a length, no place in time)
    clock = cc.CardClock(1, 0, cuda=False)
    clock.cold = types.SimpleNamespace(clock=types.SimpleNamespace(spans=spans))
    clock.round_no, clock.bucket, clock.chunks = 7, 2048, 2
    clock._write([("", 1.0, 0.0), ("mid", 1.02, 0.0)])
    got = json.loads(next(tmp_path.glob("pf-line-*-7-r1.json")).read_text())
    assert got["beside"]["load"] == [[0.0, 40.0], [100.0, 130.0]] and got["beside"]["send"] == []


def test_every_new_value_counts_down_once(monkeypatch):
    monkeypatch.setattr(PL, "_DUMP", {"want": "", "left": 0})
    ask = lambda v: (monkeypatch.setenv(PL.DUMP_ENV, v), [PL.dump_next() for _ in range(3)])[1]  # noqa: E731
    assert ask("2") == [True, True, False] and ask("2") == [False] * 3 and ask("2:again") == [True, True, False] and ask("0") == [False] * 3 and ask("x") == [False] * 3
