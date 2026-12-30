# SPDX-License-Identifier: Apache-2.0
"""formhp-rsrest-1109: the three suspect bare ``record_stream`` places left after F1/F5 are fixed.

  (2) ``formhp_cold_stream.ca_release_slots``: the copy-ahead slot pairs' record_stream AND the drop of their last reference run in the suspended pass route
      (``_outside_route``), also on the re-allocation path of ``_ca_take_slot`` (the old dict is not kept alive by the caller's local until the rebind);
  (5) ``formhp_exchange._pull_finish`` and (7) ``_inbox_to_device``: the buffer is held in formhp_pendfree (``_dc_hold_consumed``) and released by the CALLER once its adds
      are queued (one event per read) -- never before the last consumer, never ``record_stream`` while pendfree is on / not capturing.

CPU only. The model below is the park model of test_formhp_se5_devcollect_1108.py (torch 2.11: a record_stream'd free under a standing route is parked until the pass
ends; a free without stream use goes back at once; the real formhp_pendfree with events that pass one layer behind the host) driven through the real
``_pull_finish`` / ``_inbox_to_device`` on a fake CUDA surface.
"""

from __future__ import annotations

import ast
import contextlib
import os
import sys
import weakref

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(__file__))

import pytest
import torch

from flliper.srt.layers.moe import formhp_exchange as FX
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *([".."] * 4), "python", "flliper", "srt"))
H = 16
ROWS = 8


class _FakeDev:
    type = "cuda"
    index = 0


class _FakeStream:
    def wait_event(self, ev):
        pass


class _FakeEvent:
    def __init__(self, *a, **k):
        pass

    def record(self, st=None):
        pass

    def synchronize(self):
        pass

    def query(self):
        return True


def _fake_cuda(monkeypatch):
    """The CUDA surface ``_pull_finish`` / ``_inbox_to_device`` touch, on CPU: the fake device only redirects ``torch.empty`` to the CPU."""
    cur = _FakeStream()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: cur)
    monkeypatch.setattr(torch.cuda, "stream", lambda st: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "Stream", lambda device=None: _FakeStream())
    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    real_empty = torch.empty

    def empty(*a, **k):
        if isinstance(k.get("device"), _FakeDev):
            k.pop("device")
        return real_empty(*a, **k)

    monkeypatch.setattr(torch, "empty", empty)
    return cur


def _ex():
    ex = FX.FormhpExchangeV2.__new__(FX.FormhpExchangeV2)
    ex.geometry = type("G", (), {"hidden_size": H})()
    ex.stats = {"pulls": 0, "pull_bytes": 0}
    ex.rank = 0
    ex._pf_cpp_on = False
    ex._inbox_async_on = True
    return ex


def _buf(seq, chunk_k, count):
    hdr = torch.tensor([seq, chunk_k, 1, count], dtype=torch.int32).view(torch.uint8)
    return torch.cat([hdr, torch.zeros(count * H * 2, dtype=torch.uint8)])   # bf16 payload


class _Pass:
    """torch 2.11's parking rule under a standing route + the real pendfree (events pass one layer behind the host)."""

    def __init__(self, monkeypatch, pendfree_on):
        import flliper.srt.formhp_pendfree as pfr

        monkeypatch.setenv("FLLIPER_FORMHP_PENDFREE", "1" if pendfree_on else "0")
        self.m = {"L": 0, "alive": {}, "parked": 0, "recorded": set(), "rs_calls": 0}
        m = self.m

        class _Ev:
            def __init__(self, st):
                self.layer = m["L"]

            def query(self):
                return self.layer <= m["L"] - 2

        from flliper.srt import formhp_pfpool as _pp

        monkeypatch.setitem(_pp._PASS, "active", True)   # review H3: a pass pool route STANDS (the only place torch parks record_stream frees)
        pfr.reset_for_tests()
        pfr._PF = pfr.PendFree(event_factory=_Ev, capturing=lambda: False)
        self.pfr = pfr
        S = object()
        real_hold = FX._dc_hold
        monkeypatch.setattr(FX, "_dc_hold", lambda tensors, stream, rows=0: real_hold(tensors, S if stream is None else stream, rows))

        def _rs(t, stream):
            m["rs_calls"] += 1
            m["recorded"].add(id(t))

        monkeypatch.setattr(torch.Tensor, "record_stream", _rs)

    def track(self, t):
        key = id(t)
        nbytes = int(t.numel() * t.element_size())
        self.m["alive"][key] = (self.m["L"], nbytes)

        def _died(key=key, nbytes=nbytes):
            self.m["alive"].pop(key, None)
            if key in self.m["recorded"]:
                self.m["recorded"].discard(key)
                self.m["parked"] += nbytes

        weakref.finalize(t, _died)

    def pinned(self, layer):
        return self.m["parked"] + sum(nb for (lay, nb) in self.m["alive"].values() if lay < layer)

    def close(self):
        self.pfr.reset_for_tests()


def _run_pull_pass(monkeypatch, pendfree_on, layers=4):
    _fake_cuda(monkeypatch)
    P = _Pass(monkeypatch, pendfree_on)
    ex = _ex()
    dev = _FakeDev()
    worst = 0
    try:
        for layer in range(layers + 1):
            P.m["L"] = layer
            P.pfr.window_entry(layer)
            worst = max(worst, P.pinned(layer))
            if layer == layers:
                break
            tickets = []
            dest = torch.zeros(ROWS, H, dtype=torch.bfloat16)
            parts = []
            for seat in range(4):
                buf = _buf(layer, 0, ROWS)
                P.track(buf)
                parts.append(ex._pull_finish(seat, buf, _FakeEvent(), None, ROWS, torch.bfloat16, dev, layer, 0, None, tickets))
                del buf
            for part in parts:
                dest += part
            parts.clear()
            FX._release_all(tickets)
    finally:
        P.close()
    return worst / ROWS, P.m["rs_calls"], H * 2


def _run_inbox_pass(monkeypatch, pendfree_on, layers=4):
    _fake_cuda(monkeypatch)
    P = _Pass(monkeypatch, pendfree_on)
    ex = _ex()
    dev = _FakeDev()
    worst = 0
    try:
        for layer in range(layers + 1):
            P.m["L"] = layer
            P.pfr.window_entry(layer)
            worst = max(worst, P.pinned(layer))
            if layer == layers:
                break
            dest = torch.zeros(ROWS, H, dtype=torch.bfloat16)
            for seat in range(4):
                tks = []
                part = ex._inbox_to_device(torch.ones(ROWS, H, dtype=torch.bfloat16), dev, tks)
                P.track(part)
                dest += part
                del part
                FX._release_all(tks)
    finally:
        P.close()
    return worst / ROWS, P.m["rs_calls"], H * 2


@pytest.mark.parametrize("runner", [_run_pull_pass, _run_inbox_pass])
def test_model_record_stream_parks_every_layer_of_the_pass_with_pendfree_off(monkeypatch, runner):
    per_row, rs, row_b = runner(monkeypatch, pendfree_on=False)
    assert rs > 0
    assert per_row >= 4 * row_b, (per_row, row_b)   # the old path: every layer's buffers parked until the pass ends


@pytest.mark.parametrize("runner", [_run_pull_pass, _run_inbox_pass])
def test_model_pendfree_pins_at_most_two_layers_and_no_record_stream(monkeypatch, runner):
    per_row, rs, row_b = runner(monkeypatch, pendfree_on=True, layers=6)
    assert rs == 0                                   # no buffer carries a stream use
    assert per_row <= 2 * 4 * (row_b + 16 / ROWS) + 1e-9, (per_row, row_b)   # <= two layers' seats, independent of the pass's layer count


def test_pull_finish_header_mismatch_still_raises_and_holds_nothing(monkeypatch):
    _fake_cuda(monkeypatch)
    P = _Pass(monkeypatch, True)
    try:
        ex = _ex()
        tickets = []
        with pytest.raises(FX.FormhpHeaderMismatch):
            ex._pull_finish(1, _buf(5, 0, ROWS), _FakeEvent(), None, ROWS, torch.bfloat16, _FakeDev(), 6, 0, None, tickets)
        assert tickets == [] and P.pfr.get().stats["holds"] == 0
    finally:
        P.close()


def test_without_a_standing_route_record_stream_runs_and_no_ticket_is_made(monkeypatch):
    """review H3: eager decode rounds (no pass route) pay no ticket / event / poll -- the allocator's own event-ordered free is correct there."""
    _fake_cuda(monkeypatch)
    P = _Pass(monkeypatch, True)
    try:
        from flliper.srt import formhp_pfpool as _pp

        monkeypatch.setitem(_pp._PASS, "active", False)
        ex = _ex()
        tickets = []
        ex._inbox_to_device(torch.ones(ROWS, H, dtype=torch.bfloat16), _FakeDev(), tickets)
        assert tickets == [] and P.pfr.get().stats["holds"] == 0 and P.m["rs_calls"] == 1
    finally:
        P.close()


def test_a_caller_without_a_ticket_list_gets_the_old_record_stream_never_an_unreleased_hold(monkeypatch):
    _fake_cuda(monkeypatch)
    P = _Pass(monkeypatch, True)
    try:
        ex = _ex()
        part = ex._inbox_to_device(torch.ones(ROWS, H, dtype=torch.bfloat16), _FakeDev())
        assert P.pfr.get().stats["holds"] == 0 and P.m["rs_calls"] == 1 and part.shape == (ROWS, H)
    finally:
        P.close()


def test_release_all_polls_the_head_once_only_with_the_last_ticket(monkeypatch):
    """7xb integration, review rsrest-1109 H1: ``_release_all`` frees every ticket but the last with poll="none" and the last with poll="head" (one cheap poll per list, not
    one full queue poll per ticket); the list is cleared; an empty list releases nothing."""
    calls = []
    monkeypatch.setattr(FX._pendfree, "release", lambda tk, poll="all": calls.append((tk, poll)))
    tickets = ["a", "b", "c"]
    FX._release_all(tickets)
    assert calls == [("a", "none"), ("b", "none"), ("c", "head")] and tickets == []
    calls.clear()
    FX._release_all(["only"])
    assert calls == [("only", "head")]
    calls.clear()
    FX._release_all([])
    assert calls == []


def test_mutant_release_all_with_the_default_poll_is_red(monkeypatch):
    """The default ("all") on every ticket is the O(n*Q) form H1 removes -- the pin above must see it."""
    calls = []
    monkeypatch.setattr(FX._pendfree, "release", lambda tk, poll="all": calls.append((tk, poll)))
    for tk in ["a", "b", "c"]:   # the pre-H1 body
        FX._pendfree.release(tk)
    assert calls != [("a", "none"), ("b", "none"), ("c", "head")]


# --- the callers release AFTER their adds (source order; the model above pins the semantics) --------------------------------------------------------------------------------------
def _func(rel, qual):
    tree = ast.parse(open(os.path.join(ROOT, rel), encoding="utf-8").read())
    for cls in [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)] + [tree]:
        for n in getattr(cls, "body", []):
            if isinstance(n, ast.FunctionDef) and n.name == qual:
                return n
    raise AssertionError(qual)


def _lines(fn, pred):
    return sorted(n.lineno for n in ast.walk(fn) if pred(n))


def _is_release_all(n):
    return isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "_release_all"


def _is_add(n):
    return isinstance(n, ast.AugAssign) and isinstance(n.op, ast.Add)


def test_collect_seat_read_releases_after_each_add():
    fn = _func("layers/moe/formhp_exchange.py", "_collect_seat_read")
    rel, adds = _lines(fn, _is_release_all), _lines(fn, _is_add)
    assert len(rel) == 2 and len(adds) >= 3
    pull_add = adds[0]
    assert pull_add < rel[0] < adds[1], (adds, rel)           # the pulled branch: add, then release
    dense_add = adds[-1]
    assert dense_add < rel[1], (adds, rel)                     # the dense inbox branch


def test_arrival_collect_releases_after_the_adds_and_compact_read_after_the_scatter():
    fn = _func("layers/moe/formhp_exchange.py", "_collect_chunk_arrival")
    rel = _lines(fn, _is_release_all)
    assert len(rel) == 2   # the raise path (H2) and the normal one after the adds
    total_add = [ln for ln in _lines(fn, _is_add)]
    assert total_add and max(total_add) < rel[-1]
    cr = _func("layers/moe/formhp_exchange.py", "_compact_read")
    scat = [n.lineno for n in ast.walk(cr) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "scatter_dense"]
    assert scat and scat[0] < _lines(cr, _is_release_all)[0]


def test_the_converted_functions_hold_through_dc_hold_not_record_stream():
    src = "layers/moe/formhp_exchange.py"
    for name in ("_pull_finish", "_inbox_to_device"):
        fn = _func(src, name)
        calls = {getattr(n.func, "id", getattr(n.func, "attr", "")) for n in ast.walk(fn) if isinstance(n, ast.Call)}
        assert "_dc_hold_consumed" in calls and "record_stream" not in calls, (name, calls)


def _production_calls():
    """Every call of the four ticket-taking functions in python/flliper: (file, line, call node)."""
    names = {"_pull_partial", "_push_read", "_pull_finish", "_inbox_to_device"}
    base = os.path.dirname(ROOT)
    out = []
    for dp, _dn, fns in os.walk(base):
        for fn in fns:
            if not fn.endswith(".py"):
                continue
            path = os.path.join(dp, fn)
            src = open(path, encoding="utf-8").read()
            if not any(n in src for n in names):
                continue
            for node in ast.walk(ast.parse(src)):
                if isinstance(node, ast.Call) and getattr(node.func, "attr", getattr(node.func, "id", None)) in names:
                    out.append((path, node.lineno, node))
    return out


#: positional index of ``tickets`` (self excluded) per function
_TICKETS_POS = {"_pull_partial": 7, "_push_read": 9, "_pull_finish": 10, "_inbox_to_device": 2}


def _passes_tickets(node):
    name = getattr(node.func, "attr", getattr(node.func, "id", None))
    return any(k.arg == "tickets" for k in node.keywords) or len(node.args) > _TICKETS_POS[name]


def test_every_caller_of_the_ticket_functions_passes_its_ticket_list():
    """review A3: a caller without a list falls back to record_stream silently (the defect class again; the AST rule cannot see it)."""
    calls = _production_calls()
    assert len(calls) >= 7, len(calls)   # _pull_partial x1, _push_read x1, _pull_finish x2, _inbox_to_device x3
    bad = [f"{p}:{ln}" for p, ln, n in calls if not _passes_tickets(n)]
    assert not bad, bad


def test_mutant_a_caller_without_the_list_is_seen():
    node = ast.parse("self._inbox_to_device(part, device)").body[0].value
    assert not _passes_tickets(node)
    assert _passes_tickets(ast.parse("self._inbox_to_device(part, device, tks)").body[0].value)
    assert _passes_tickets(ast.parse("self._pull_finish(a, b, c, d, e, f, g, h, i, j, tickets=t)").body[0].value)


def test_arrival_collect_releases_its_tickets_on_a_raise():
    """review H2: the adds are not queued when the loop raises (deadline / peer gone / header) -- the tickets go back at once, not with the traceback."""
    fn = _func("layers/moe/formhp_exchange.py", "_collect_chunk_arrival")
    tries = [n for n in ast.walk(fn) if isinstance(n, ast.Try)
             and any(isinstance(h.type, ast.Name) and h.type.id == "BaseException" for h in n.handlers)]
    assert tries
    t = tries[0]
    h = next(h for h in t.handlers if isinstance(h.type, ast.Name) and h.type.id == "BaseException")
    assert any(_is_release_all(c) for b in h.body for c in ast.walk(b)) and any(isinstance(b, ast.Raise) for b in h.body)
    assert any(isinstance(c, ast.While) for b in t.body for c in ast.walk(b))   # the wait loop is inside


def test_compact_read_holds_ridx_through_the_ticket_list():
    """review H4"""
    fn = _func("layers/moe/formhp_exchange.py", "_compact_read")
    calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "_dc_hold_consumed"]
    assert any(isinstance(c.args[0], ast.List) and getattr(c.args[0].elts[0], "id", "") == "ridx" for c in calls)
    assert not any(isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "record_stream" for n in ast.walk(fn))


# --- (2) ca_release_slots inside the suspended route ------------------------------------------------------------------------------------------------------------------------------
import test_formhp_prefill_stream_1026 as PS  # noqa: E402
from flliper.srt.layers.moe import formhp_cold_stream as CS  # noqa: E402


def _cs():
    arenas = {l: [PS.expert(100 * l + i) for i in range(10)] for l in range(4)}
    cs = CS.GpuStreamColdWave(arenas, device="cpu", wave=8, stream_all_min=1 << 30, tier_fn=PS.marlin_dense_tier_fn, pin=False, prefetch=False)
    cs.ca_tier_version = lambda: 0                           # (a server's stream has the expert table's: formhp_construct)
    return cs


def _instrument(monkeypatch, cs):
    ev = []

    @contextlib.contextmanager
    def route():
        ev.append("enter")
        try:
            yield True
        finally:
            ev.append("exit")

    monkeypatch.setattr(CS.GpuStreamColdWave, "_ca_outside_route", staticmethod(route))
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda t, s: ev.append("rs"))
    cs.cuda = True
    monkeypatch.setattr(torch.cuda, "stream", lambda st: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: object())

    class _CS:
        def wait_stream(self, st):
            pass

    cs._copy_stream = _CS()
    return ev


def _watch_slots(cs, ev):
    for g, d in cs._ca_slots["bufs"]:
        weakref.finalize(g, ev.append, "free")
        weakref.finalize(d, ev.append, "free")


def test_release_records_and_frees_the_slot_pairs_inside_the_suspended_route(monkeypatch):
    cs = _cs()
    ev = _instrument(monkeypatch, cs)
    cs.copy_ahead_fill(1, [1, 3, 5])
    _watch_slots(cs, ev)
    ev.clear()
    cs.ca_release_slots("round end")
    n = CS.GpuStreamColdWave._CA_SLOTS * 2
    assert ev == ["enter"] + ["rs"] * n + ["free"] * n + ["exit"], ev      # record_stream and the last drop both inside the block


def test_a_reallocation_frees_the_old_pairs_inside_the_route_before_the_new_allocation(monkeypatch):
    cs = _cs()
    ev = _instrument(monkeypatch, cs)
    cs.copy_ahead_fill(1, [1, 3, 5])
    _watch_slots(cs, ev)
    ev.clear()
    cs.copy_ahead_fill(2, list(range(10)))   # n=10 <= cap 32: no re-allocation
    assert "free" not in ev
    cs._ca_slots["cap"] = 2                                                     # force the capacity path: the next take needs a larger pair
    ev.clear()
    cs.copy_ahead_fill(3, [1, 2, 3])
    n = CS.GpuStreamColdWave._CA_SLOTS * 2
    first_exit = ev.index("exit")
    assert ev[:first_exit + 1] == ["enter"] + ["rs"] * n + ["free"] * n + ["exit"], ev   # the old pairs went inside the first block
    assert ev[first_exit + 1:first_exit + 2] == ["enter"]                               # then the new allocation's block


def test_mutant_release_outside_the_route_is_red(monkeypatch):
    """The old code (record_stream in place, the drop at the function's end) would put the frees outside the block."""
    cs = _cs()
    ev = _instrument(monkeypatch, cs)
    cs.copy_ahead_fill(1, [1, 3, 5])
    _watch_slots(cs, ev)
    ev.clear()

    def old_release(self, why="round end"):
        sl, self._ca_slots = self._ca_slots, None
        self._ca_pool.clear()
        self._ca_gen.clear()
        for g, d in sl["bufs"]:
            g.record_stream(self._copy_stream)
            d.record_stream(self._copy_stream)

    monkeypatch.setattr(CS.GpuStreamColdWave, "ca_release_slots", old_release)
    cs.ca_release_slots()
    assert "enter" not in ev and ev.count("free") == CS.GpuStreamColdWave._CA_SLOTS * 2   # outside any block: exactly what the new test above rejects
