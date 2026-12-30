# SPDX-License-Identifier: Apache-2.0
"""formhp-ladder3080b-1110: the review of the 3080 decode ladder (review-ladder3080-1110.md) B1, N1, N2, N3. CPU only.

(B1) the ladder's graphs are booked as their OWN ledger entry ``runtime: peer decode graph ladder`` (phase capture, rungs x the 4 MiB seed) and the collective ``idle plan gap`` is
     lowered by what that entry took over, so the booking of 6 and 8 seats is the SAME as before (no slot falls away) and 16 / 32 seats name their rise;
(N1) ``FORMHP-PEER-LADDER ON`` is written only by a rank whose peer graph is active (``attach_peer_graph`` succeeded), never by the host;
(N2) the capture runs the LARGEST rung first (round graphs and arm graphs), the pool is shared and every rung still has its own warm-up before its capture;
(N3) ``per_rung`` of FORMHP-PEERGRAPH-POOL is the capture alone, the warm-ups are named apart.
Mutants (a danger direction each): the entry missing, the gap not lowered (a double booking), an ascending capture, a warm-up inside per_rung, the ON line on the host.
"""
from __future__ import annotations

import contextlib
import inspect
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest
import torch

from flliper.srt import formhp_construct as fc
from flliper.srt import formhp_model_geometry as fmg
from flliper.srt import formhp_peer_graph as pg
from flliper.srt import formhp_plan as fp
from flliper.srt import formhp_rows as fr
from flliper.srt import formhp_vram_ledger as fvl
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

TPB = 8
MIB = 1 << 20
#: seats -> rungs of the one decode ladder (formhp_rows.decode_ladder docstring: 6 x 8 -> 48, 8 x 8 -> 64, 16 x 8 -> 64 + 80, 96, 128, 32 x 8 -> 64 + 7 more)
RUNGS = {6: 48, 8: 64, 16: 67, 32: 71}
GAP = fp.PEER_RUNTIME_GAP_1028_MIB


def _sa(seats):
    return types.SimpleNamespace(speculative_algorithm="DFLASH", speculative_num_draft_tokens=TPB, max_running_requests=seats, cuda_graph_bs_decode=list(fr.seat_ladder(seats)))


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    from flliper.srt.environ import envs

    monkeypatch.setattr(envs.FLLIPER_FORMHP_DOOR_MAX_ROWS, "get", lambda: 0)
    monkeypatch.setattr(envs.FLLIPER_FORMHP_PEER_GRAPH_ROWS, "get", lambda: "")
    monkeypatch.delenv("FLLIPER_FORMHP_PEER_POST_GAP", raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_RESERVE_PIN", "0")      # nemochonk-1223: the zero-copy steps of a rung are an item of their own (test_formhp_zc_probe_before_capture_1223)


# ---------------------------------------------------------------------------------------------------------------------------------- (B1) the booking
def test_b1_0_the_rung_counts_of_the_launch_are_the_ladders():
    for seats, n in RUNGS.items():
        assert fc.peer_ladder_rungs_for(_sa(seats)) == n == len(fr.ladder_for_seats(_sa(seats), fr.decode_rows(_sa(seats))))


def test_b1_1_entry_heights_and_the_total_per_seat_count():
    old_total = fp.peer_runtime_measured_mib()   # the post before the change (no ladder known: the gap whole)
    assert fp.peer_ladder_graph_mib(0) == 0.0 and fp.peer_runtime_gap_mib(0) == GAP == 411.0
    for seats, n in RUNGS.items():
        ladder, gap = fp.peer_ladder_graph_mib(n), fp.peer_runtime_gap_mib(n)
        assert ladder == n * fp.PEER_LADDER_GRAPH_SEED_MIB == 4.0 * n
        total = fp.peer_runtime_measured_mib(ladder_rungs=n)
        if seats in (6, 8, 16):
            assert total == pytest.approx(old_total), (seats, total, old_total)          # no slot falls away
            assert gap == pytest.approx(GAP - ladder)                                      # the gap gave exactly the entry's share
        else:
            assert total - old_total == pytest.approx(4.0), (seats, total - old_total)      # 32 seats: 284 > 280 the gap can give -> +4 MiB, named
            assert gap == pytest.approx(GAP - 280.0)
    # the numbers of the report: ladder entry / idle plan gap
    assert [(fp.peer_ladder_graph_mib(n), fp.peer_runtime_gap_mib(n)) for n in RUNGS.values()] == [(192.0, 219.0), (256.0, 155.0), (268.0, 143.0), (284.0, 131.0)]


def test_b1_2_the_gap_release_is_capped_and_never_negative():
    assert fp.peer_gap_release_mib(10_000, GAP) == 15 * 4.0 + 220.0 == 280.0       # never more than the 15 included graphs + the 220 MiB slack
    assert fp.peer_gap_release_mib(3, GAP) == 12.0 and fp.peer_gap_release_mib(0, GAP) == 0.0
    assert fp.peer_gap_release_mib(64, 100.0) == 100.0                              # nor more than the gap holds
    assert fp.peer_runtime_gap_mib(64) >= 0.0


def test_b1_3_the_gap_switch_off_keeps_the_ladder_booked(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_POST_GAP", "0")
    assert fp.peer_runtime_gap_mib(64) == 0.0
    assert fp.peer_runtime_measured_mib(ladder_rungs=64) - fp.peer_runtime_measured_mib() == pytest.approx(256.0)   # the entry is its own post: booked either way


def _ledger(rungs, *, lump_rungs=None):
    """The peer card's runtime entries of a plan whose runtime lump was priced for ``lump_rungs`` (default ``rungs``) and whose posts say ``rungs`` rungs."""
    geo = fmg.boot_geometry()
    lump = fp.peer_runtime_measured_mib(geo, ladder_rungs=rungs if lump_rungs is None else lump_rungs)
    plan = types.SimpleNamespace(card_terms=({}, {"runtime": lump / 1024.0}, {}), geometry=fp.FormHPExpertGeometry(512, 48, 1), expert_layers=(), slots=(0, 0, 0))
    inputs = types.SimpleNamespace(peer_ladder_rungs=rungs, posts=None)   # BootInputs: the plan was priced from the launch (no caller posts)
    ents = [e for e in fvl.entries_for_card(types.SimpleNamespace(plan=plan, inputs=inputs), 1) if e.name.startswith("runtime:")]
    return lump, {e.name: e for e in ents}


def _ledger_problems(seats):
    """What the ledger of ``seats`` seats gets wrong (the entry's height / phase, the idle remainder moved, a total that is not the unchanged one for 6 / 8 / 16 seats)."""
    n = RUNGS[seats]
    old_lump, old = _ledger(0)
    lump, got = _ledger(n)
    bad = []
    lad = got.get("runtime: peer decode graph ladder")
    if lad is None:
        bad.append("entry missing")
    else:
        if lad.mib != pytest.approx(4.0 * n):
            bad.append(f"height {lad.mib}")
        if lad.phase != "capture":
            bad.append(f"phase {lad.phase}")
    gap = got.get("runtime: idle plan gap (formb170g)")
    if gap is None or gap.phase != "capture":
        bad.append("gap entry missing / wrong phase")
    if sum(e.mib for e in got.values()) != pytest.approx(lump):
        bad.append("entries do not sum to the lump")
    if seats in (6, 8, 16):
        if lump != pytest.approx(old_lump):
            bad.append(f"total moved {lump - old_lump:+.1f}")
    elif lump - old_lump != pytest.approx(4.0):
        bad.append(f"total moved {lump - old_lump:+.1f}")
    if got["runtime: idle non-expert (driver-reserved, context, torch)"].mib != pytest.approx(old["runtime: idle non-expert (driver-reserved, context, torch)"].mib):
        bad.append("the idle non-expert remainder moved")   # a double booking would eat it
    return bad


@pytest.mark.parametrize("seats", (6, 8, 16, 32))
def test_b1_4_the_ledger_books_the_ladder_as_its_own_entry(seats):
    assert _ledger_problems(seats) == []


def test_b1_5_mutants_are_found(monkeypatch):
    # (a) the entry is missing: the ledger names no ladder entry
    with monkeypatch.context() as m:
        real = fvl.entries_for_card

        def no_entry(boot, card):
            return [e for e in real(boot, card) if e.name != "runtime: peer decode graph ladder"]

        m.setattr(fvl, "entries_for_card", no_entry)
        assert "entry missing" in _ledger_problems(8)
    # (b) the gap is not lowered = the graphs are booked twice (the total rises by the whole entry at 6 / 8 / 16 seats)
    for seats in (6, 8, 16):
        with monkeypatch.context() as m:
            m.setattr(fp, "peer_gap_release_mib", lambda rungs, base: 0.0)
            assert any(p.startswith("total moved") for p in _ledger_problems(seats)), seats
    # (c) a gap lowered by more than the entry (a slot more than before would be planned on a card that is full)
    with monkeypatch.context() as m:
        m.setattr(fp, "peer_gap_release_mib", lambda rungs, base: min(base, 2.0 * fp.peer_ladder_graph_mib(rungs)))
        assert any(p.startswith("total moved") for p in _ledger_problems(8))
    # (d) a wrong seed height
    with monkeypatch.context() as m:
        m.setattr(fp, "PEER_LADDER_GRAPH_SEED_MIB", 1.0)
        assert any(p.startswith("height") for p in _ledger_problems(8))


def test_b1_6_the_plan_post_and_its_source_carry_the_ladder():
    posts = fp.FormHPPosts.measured_formb(2.51, ladder_rungs=64)
    assert not hasattr(posts, "peer_ladder_rungs")        # no post field (plan_sources_1026 guards POST_FIELDS): the rungs ride on BootInputs
    assert posts.peer_runtime_gib * 1024.0 == pytest.approx(fp.FormHPPosts.measured_formb(2.51).peer_runtime_gib * 1024.0)
    kind, note = posts.source_of("peer_runtime_gib")
    assert "decode graph ladder 256 MiB" in note and "64 rungs x 4 MiB SEED" in note and "FORMHP-PEERGRAPH-POOL" in note
    assert "peer_ladder_rungs" not in fp.POST_FIELDS     # no VRAM post of its own: it sizes the entry inside the peer runtime post
    # caller posts (no launch priced them): the ledger does not split a lump that holds no ladder
    inp_posts = types.SimpleNamespace(peer_ladder_rungs=64, posts=object())
    plan = types.SimpleNamespace(card_terms=({}, {"runtime": 1500.0 / 1024.0}, {}), geometry=fp.FormHPExpertGeometry(512, 48, 1), expert_layers=(), slots=(0, 0, 0))
    assert "runtime: peer decode graph ladder" not in {e.name for e in fvl.entries_for_card(types.SimpleNamespace(plan=plan, inputs=inp_posts), 1)}


def test_b1_7_the_plan_inputs_carry_the_launch_ladder():
    src = inspect.getsource(fc)
    assert "peer_ladder_rungs=peer_ladder_rungs_for(sp)" in src and "sp = planned(sa, model_dir)" in src and "ladder_rungs=int(inputs.peer_ladder_rungs or 0)" in src
    from flliper.srt.pdflip import propose_formhp as ph

    assert "peer_ladder_rungs=fc.peer_ladder_rungs_for(" in inspect.getsource(ph.propose_formhp)


def test_b1_8_no_ladder_without_a_peer_graph(monkeypatch):
    from flliper.srt.environ import envs

    monkeypatch.setattr(envs.FLLIPER_FORMHP_PEER_GRAPH, "get", lambda: False)
    assert fc.peer_ladder_rungs_for(_sa(8)) == 0


# ---------------------------------------------------------------------------------------------------------------------------------- (N1) the ON line
def _parts(*, peer, rows=(1, 2, 3)):
    graph = None if peer is None or peer == "eager" else types.SimpleNamespace(rows=tuple(rows))
    return types.SimpleNamespace(peer=None if peer is None else types.SimpleNamespace(graph=graph))


def test_n1_the_on_line_only_with_an_active_peer_graph(monkeypatch):
    sa = _sa(6)
    rungs = tuple(range(1, 49))
    on = fc.peer_ladder_on_line_for(_parts(peer="graph", rows=rungs), sa, 48, rungs, 1, "peer")
    assert on and on.startswith("FORMHP-PEER-LADDER ON rank=1 role=peer seats=6 tokens_per_bs=8 rows=48 rungs=48")
    assert fc.peer_ladder_on_line_for(_parts(peer=None), sa, 48, rungs, 0, "host") is None            # the host has no peer
    assert fc.peer_ladder_on_line_for(_parts(peer="eager"), sa, 48, rungs, 1, "peer") is None         # a named fall-back to the eager loop / peer graph off
    from flliper.srt.environ import envs

    monkeypatch.setattr(envs.FLLIPER_FORMHP_PEER_GRAPH_ROWS, "get", lambda: "8,48")
    assert fc.peer_ladder_on_line_for(_parts(peer="graph", rows=(8, 48)), sa, 48, (8, 48), 1, "peer") is None   # a pin is no ladder


def test_n1_the_construction_writes_it_after_the_construction_not_unconditionally():
    src = inspect.getsource(fc.construct_for_model_runner)
    assert "peer_ladder_on_line_for(" in src and "peer_ladder_line(" not in src
    assert src.index("construct_rank(") < src.index("peer_ladder_on_line_for(")      # after the peer graph was attached (construct_rank -> attach_peer_graph)


def test_n1_mutant_the_host_would_write_the_line():
    # a mutant that writes the line from the rows alone (the old form) says ON for a host and for a fall-back: the real function does not
    sa, rungs = _sa(6), tuple(range(1, 49))
    old_form = fc.peer_ladder_line(sa, 48, rungs, 0, "host")
    assert old_form.startswith("FORMHP-PEER-LADDER ON rank=0 role=host")
    assert fc.peer_ladder_on_line_for(_parts(peer=None), sa, 48, rungs, 0, "host") is None


# ---------------------------------------------------------------------------------------------------------------------------------- (N2, N3) the capture
class _Pool:
    pass


def _capture_world(monkeypatch, rows, *, loop=True, order_mutant=False, warm_in_rung=False):
    """``FormhpPeerGraphRuntime.capture`` on a stand-in object: fake CUDA graphs that record the order, a scripted driver free-memory counter (warm-up 5 MiB per rung -- cache + lazy
    modules --, capture 1 MiB, arm capture 0.5 MiB)."""
    ev, st = [], {"in_capture": False, "free": 10_000 * MIB, "pool_new": None}
    lines = []

    class FakeGraph:
        def __init__(self):
            self._pool = None

        def pool(self):
            if self._pool is None:
                self._pool = _Pool()
            return self._pool

    @contextlib.contextmanager
    def fake_graph(g, pool=None, capture_error_mode=None):
        ev.append(("pool_in", pool))
        st["in_capture"] = True
        try:
            yield
        finally:
            st["in_capture"] = False
            if pool is None:
                st["pool_new"] = g.pool()   # the first capture creates the shared pool

    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", FakeGraph)
    monkeypatch.setattr(torch.cuda, "graph", fake_graph)
    monkeypatch.setattr(pg, "_device_free_bytes", lambda device: st["free"])
    monkeypatch.setattr(pg, "trim_after_capture", lambda device: "trim")
    monkeypatch.setattr(pg, "graph_pool_line", lambda *a, **k: (lines.append((a, k)), None)[1])

    def prog(kind, r, warm_cost, cap_cost):
        def run():
            ev.append(("run", kind, r, st["in_capture"]))
            st["free"] -= int((cap_cost if st["in_capture"] else warm_cost) * MIB)
        return types.SimpleNamespace(op=f"{kind}{r}", run=run)

    fake = types.SimpleNamespace(
        capture_graphs=True, device=types.SimpleNamespace(type="cuda"), rows=tuple(rows) if not order_mutant else tuple(sorted(rows)),
        programs={r: prog("round", r, 5.0, 1.0) for r in rows}, arm_programs={r: prog("arm", r, 0.0, 0.5) for r in rows},
        state=types.SimpleNamespace(arm_dry=lambda: None, clear_dry=lambda: None), loop=object() if loop else None, graphs={}, arm_graphs={}, capture_trim="",
        exchange=types.SimpleNamespace(rank=1), seat=0, _pointers=lambda: (), _register_loop=lambda: None, capture_ms=0.0, _ptrs=None,
        pf=None,   # formhp-v100set-1110: the runtime has the prefill pieces attribute since formhp-pf3080-1110 (None: no pieces on this stand-in)
        kernels=None, _memop_report=lambda: None)   # v100-1224: what the capture asks since formhp-spinwait-1110 (no wait kernels here)
    return fake, ev, lines


def _caps(ev, kind):
    return [e[2] for e in ev if e[0] == "run" and e[1] == kind and e[3]]


def _mutant_capture(replacements):
    """``FormhpPeerGraphRuntime.capture`` with source replacements, compiled in the module's (already patched) namespace: a mutant that runs for real."""
    import textwrap

    src = textwrap.dedent(inspect.getsource(pg.FormhpPeerGraphRuntime.capture))
    for old, new in replacements:
        assert old in src, old
        src = src.replace(old, new)
    ns = dict(vars(pg))
    exec(compile(src, "<mutant capture>", "exec"), ns)
    return ns["capture"]


def test_n2_the_capture_runs_the_largest_rung_first(monkeypatch):
    rows = (1, 2, 3, 8, 16, 64)
    fake, ev, _ = _capture_world(monkeypatch, rows)
    pg.FormhpPeerGraphRuntime.capture(fake)
    assert _caps(ev, "round") == [64, 16, 8, 3, 2, 1]                  # round graphs: descending
    assert _caps(ev, "arm") == [64, 16, 8, 3, 2, 1]                    # arm graphs: descending too
    assert sorted(fake.graphs) == sorted(fake.arm_graphs) == sorted(rows)
    # the whole ladder is captured, the round graphs before the arm graphs
    caps = [(e[1], e[2]) for e in ev if e[0] == "run" and e[3]]
    assert caps == [("round", r) for r in (64, 16, 8, 3, 2, 1)] + [("arm", r) for r in (64, 16, 8, 3, 2, 1)]


def test_n2_the_pool_is_shared_and_every_rung_has_its_own_warmup(monkeypatch):
    rows = (1, 4, 9, 48)
    fake, ev, _ = _capture_world(monkeypatch, rows)
    pg.FormhpPeerGraphRuntime.capture(fake)
    pools = [e[1] for e in ev if e[0] == "pool_in"]
    assert pools[0] is None and len(pools) == 2 * len(rows)            # the first capture opens the pool ...
    assert len({id(p) for p in pools[1:]}) == 1 and pools[1] is not None  # ... every later capture (round and arm) passes THE SAME pool
    # warm-up (eager run, not in a capture) of rung r comes right before the capture of rung r, for the round graphs
    runs = [(e[1], e[2], e[3]) for e in ev if e[0] == "run" and e[1] == "round"]
    assert runs == [("round", r, w) for r in (48, 9, 4, 1) for w in (False, True)]
    # the arm programs run twice per rung as well (a dry run, then the capture)
    assert [(e[2], e[3]) for e in ev if e[0] == "run" and e[1] == "arm"] == [(r, w) for r in (48, 9, 4, 1) for w in (False, True)]


def test_n2_mutant_an_ascending_capture_is_found(monkeypatch):
    rows = (1, 2, 3, 8, 16, 64)
    fake, ev, _ = _capture_world(monkeypatch, rows)
    # the OLD loops (``for r in self.rows`` over the ascending tuple) run for real and are found by the order detector
    _mutant_capture([("sorted(self.rows, reverse=True)", "self.rows")])(fake)
    assert _caps(ev, "round") == sorted(_caps(ev, "round")) == list(rows) and _caps(ev, "arm") == list(rows)
    # only the round loop ascending: the arm loop is checked on its own
    fake, ev, _ = _capture_world(monkeypatch, rows)
    _mutant_capture([("sorted(self.rows, reverse=True):\n                ap = self.arm_programs", "self.rows:\n                ap = self.arm_programs")])(fake)
    assert _caps(ev, "round") == sorted(rows, reverse=True) and _caps(ev, "arm") == list(rows)
    # the real code is descending even when its rows tuple arrives ascending (the construction hands the ladder ascending)
    fake, ev, _ = _capture_world(monkeypatch, rows)
    pg.FormhpPeerGraphRuntime.capture(fake)
    assert _caps(ev, "round") == _caps(ev, "arm") == sorted(rows, reverse=True)


def test_n3_per_rung_is_the_capture_alone_and_the_warmups_are_named_apart(monkeypatch):
    rows = (1, 8, 16)
    fake, ev, lines = _capture_world(monkeypatch, rows)
    pg.FormhpPeerGraphRuntime.capture(fake)
    (args, kw), = lines
    per_rung = args[6]
    assert per_rung == {16: 1 * MIB, 8: 1 * MIB, 1: 1 * MIB}            # 1 MiB capture each; the 5 MiB warm-up of every rung is NOT in it
    assert kw["warm_bytes"] == 3 * 5 * MIB and kw["seed_mib"] == fp.PEER_LADDER_GRAPH_SEED_MIB


@pytest.mark.parametrize("cached", [0, 42, 340])
def test_eight_graphs_cost_the_same_whatever_torch_had_cached_and_lie_in_the_measured_post(monkeypatch, caplog, cached):
    """The three readings of a 3080 of DeepSeek-V4.1 (27. and 28.12.): 64 MiB and "BOOKED TOO LITTLE", 22, -276. The graphs were the same, 4 + 7 x 8 MiB and their arm graphs; torch's cache went back at the first recording.
    901 MiB of this model's capture are booked by a measurement that had them in it."""
    real = pg.graph_pool_line
    fake, _ev, _lines = _capture_world(monkeypatch, range(1, 9))
    card, inside = types.SimpleNamespace(free=2000 * MIB, cache=cached * MIB), []

    def empty():
        card.free, card.cache = card.free + card.cache, 0

    @contextlib.contextmanager
    def graph(_g, pool=None, capture_error_mode=None):
        empty()                                              # (torch.cuda.graph does)
        inside.append(1)
        yield
        inside.clear()

    def prog(mib):
        def run():
            card.free -= int(mib * MIB) if inside else 0
        return types.SimpleNamespace(op="", run=run)

    fake.device = torch.device("cuda", 0)
    fake.programs, fake.arm_programs = {r: prog(4 if r == 8 else 8) for r in range(1, 9)}, {r: prog(0.5) for r in range(1, 9)}
    monkeypatch.setattr(torch.cuda, "graph", graph), monkeypatch.setattr(torch.cuda, "empty_cache", empty)
    monkeypatch.setattr(pg, "_device_free_bytes", lambda _d: card.free), monkeypatch.setattr(pg, "graph_pool_line", real)
    led = types.SimpleNamespace(entries={f"runtime: {n}": types.SimpleNamespace(mib=m) for n, m, _ph in fc.DS41_PEER_RUNTIME_ITEMS_MIB}, book=lambda *_a: 1 / 0)
    monkeypatch.setattr(fvl, "current", lambda: led)
    with caplog.at_level("INFO"):
        pg.FormhpPeerGraphRuntime.capture(fake)
    said = [r.getMessage() for r in caplog.records if "PEERGRAPH-POOL" in r.getMessage()]
    assert len(said) == 1 and "8 round graphs cost 64.0 MiB" in said[0] and "BOOKED TOO LITTLE" not in said[0] and "booked within 'runtime: peer capture" in said[0], said


def test_n3_mutant_a_warmup_inside_per_rung_is_found(monkeypatch):
    # the OLD measurement (free before the warm-up -> after the capture) reads 6 MiB per rung: the scripted counter tells it from the capture alone
    rows = (1, 8)
    fake, ev, lines = _capture_world(monkeypatch, rows)
    _mutant_capture([("per_rung[int(r)] = int(_free_cap - _free)", "per_rung[int(r)] = int(free_prev - _free)")])(fake)
    (args, kw), = lines
    assert set(args[6].values()) == {6 * MIB}


def test_n3_the_pool_line_text():
    line = pg.graph_pool_line(1, 0, 64, 5000 * MIB, 4800 * MIB, 4744 * MIB, {64: 3 * MIB, 48: 2 * MIB}, warm_bytes=40 * MIB, seed_mib=4.0)
    assert line.startswith("FORMHP-PEERGRAPH-POOL rank 1 seat 0: 64 round graphs cost 256.0 MiB of the card = 4.00 MiB per rung incl. its arm graph against the booked seed 4 MiB per rung")
    assert "capture alone (round graph, no warm-up) of the top rungs 48: 2.00 MiB, 64: 3.00 MiB" in line and "the warm-ups of all rungs 40.0 MiB (cache + lazy module loads, apart)" in line
    assert "runtime: peer decode graph ladder" in line and "peer_runtime_gap_mib" not in line      # B1: the number goes to the own entry, not into the collective gap
    # the old call form still works (no warm-up figure, no seed)
    old = pg.graph_pool_line(1, 0, 15, 5000 * MIB, 4850 * MIB, 4900 * MIB, {48: 3 * MIB})
    assert "15 round graphs cost 100.0 MiB" in old and "warm-ups of all rungs" not in old and "booked seed" not in old
    assert pg.graph_pool_line(1, 0, 15, None, None, None) is None
