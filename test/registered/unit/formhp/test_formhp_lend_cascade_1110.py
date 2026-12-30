# SPDX-License-Identifier: Apache-2.0
"""formhp-opferkette-1110: the 5090's lend victims follow the FIXED chain 3080 -> v100a (x16) -> v100b (x4) -> CPU, every stage gives its COLDEST expert, no expert
jumps a stage, never 5090 -> V100 directly (planner refinement: the hottest experts always sit on the fastest cards).

Pure planner (``formhp_lend_cascade.plan_cascade``) driven through a small simulator (tables + free homes), the ordering invariant (``inversions``), the cascade's wiring
(``CascadeSwapDriver._plan_room_v100``: 3080 tiers in the chain, kind ``ladder``), the V100 -> V100 mailbox copy and the build of a v2v job; MUTANTS: the module's own source
with one rule reversed (V100 first / stage skipped / hottest instead of coldest / a V100 as a direct target) must turn the same checks red. CPU only."""

from __future__ import annotations

import importlib.util
import logging
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt import formhp_lend_cascade as lc  # noqa: E402
from flliper.srt import formhp_lend_victims as lv  # noqa: E402
from flliper.srt import formhp_v100_room as vr  # noqa: E402
from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.srt.layers.moe.expert_heat_migration import tier_class_table  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

T1, T2, T4, T5 = 1, 2, 4, 5          # 3080a, 3080b, v100a (x16, seat 2), v100b (x4, seat 3)
HOST = TIER_HOST
CHAIN = lc.Chain((T1, T2), (T4, T5))
# stage edges an expert may take in ONE move (never a jump over a stage)
EDGES = {(HOST, T1), (HOST, T2), (T1, T4), (T2, T4), (T4, T5)}
EDGES_NO3080 = {(HOST, T4), (T4, T5)}


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PEER_RELAY", raising=False)
    monkeypatch.delenv("FLLIPER_FEATURE_EFFECT", raising=False)
    monkeypatch.setenv("FLLIPER_FEATURE_EFFECT_WINDOW_S", "60")
    monkeypatch.setattr(fe, "_clock", lambda: 0.0)
    fe.reset_for_tests()
    lc.reset_for_tests()
    vr.reset_for_tests()
    lv.reset_for_tests()
    yield
    fe.reset_for_tests()
    lc.reset_for_tests()


# ------------------------------------------------------------------------------------------------------------------------------ the simulator
class Sim:
    """L layers; experts sorted by heat down the cards: host holds the hottest ``n_host`` experts of a layer, then the 3080a, 3080b, v100a, v100b. ``slots[tier]`` = homes per
    layer (free ones = slots minus the experts living there)."""

    def __init__(self, n_host, n_t1, n_t2, n_t4, n_t5, slots, L=2, pin=None):
        self.L = L
        n = n_host + n_t1 + n_t2 + n_t4 + n_t5
        self.E = n
        self.slots = dict(slots)
        self.tier_of = np.zeros((L, n), np.int32)
        self.slot_of = np.zeros((L, n), np.int32)
        # heat: expert id order = hottest first (0 hottest) -- a heat-ordered placement
        self.heat = np.tile(np.arange(n, 0, -1, dtype=np.float64), (L, 1))
        i = 0
        for t, cnt in ((HOST, n_host), (T1, n_t1), (T2, n_t2), (T4, n_t4), (T5, n_t5)):
            for j in range(cnt):
                self.tier_of[:, i] = t
                self.slot_of[:, i] = j
                i += 1
        self.pin = pin or {}
        self.moves_log = []

    def spares(self, l, t):
        used = {int(s) for e, s in enumerate(self.slot_of[l]) if int(self.tier_of[l][e]) == int(t)}
        return [x for x in range(self.slots.get(int(t), 0)) if x not in used]

    def victims(self, k):
        """the k coldest host experts of each layer (the grow's victim band)"""
        out = {}
        for l in range(self.L):
            hs = [e for e in range(self.E) if int(self.tier_of[l][e]) == HOST]
            out[l] = sorted(hs, key=lambda e: self.heat[l][e])[:k]
        return out

    def apply(self, moves):
        for l, e, st, sa, dt, da in moves:
            assert int(self.tier_of[l][e]) == st and int(self.slot_of[l][e]) == sa, ("stale move", (l, e, st, sa, dt, da))
            assert da in self.spares(l, dt), ("destination is no free home", (l, e, dt, da))
            self.tier_of[l][e], self.slot_of[l][e] = dt, da
            self.moves_log.append((st, dt))

    def plan(self, mod, victims, caps=None, relay_ok=True, lent=None, chain=None):
        caps = caps or {}
        cap_dn = {t: caps.get("down", 64) for t in (T1, T2, T4, T5)}
        cap_up = {t: caps.get("up", 64) for t in (T1, T2, T4, T5)}
        return mod.plan_cascade(self.tier_of, self.slot_of, victims, self.heat, chain or CHAIN, self.spares, cap_dn, cap_up, lambda l, t: False,
                                lambda l: self.pin.get(l, ()), lent, relay_ok=relay_ok)

    def inv(self):
        return lc.inversions(self.tier_of, self.heat, CHAIN)


def _mod_from_source(src: str, name: str):
    spec = importlib.util.spec_from_loader(name, loader=None)
    m = importlib.util.module_from_spec(spec)
    exec(compile(src, f"<{name}>", "exec"), m.__dict__)  # noqa: S102 -- a mutant of OUR OWN module source, in a test
    return m


def _src() -> str:
    with open(lc.__file__, encoding="utf-8") as f:
        return f.read()


def _mutant(old: str, new: str, name: str):
    s = _src()
    assert s.count(old) >= 1, f"the mutant's anchor is gone: {old[:60]!r}"
    return _mod_from_source(s.replace(old, new), name)


# ------------------------------------------------------------------------------------------------------------------------------ the checks (run on the real module and on every mutant)
def _s1(mod):
    # free 3080 homes -> every victim goes to a 3080 home, the V100s (free homes there too) get none
    s = Sim(4, 2, 2, 2, 2, {HOST: 8, T1: 4, T2: 4, T4: 6, T5: 6})
    p = s.plan(mod, s.victims(3))
    assert len(p.direct) == 6 and not p.ladder, p
    assert all(m[2] == HOST and m[4] in (T1, T2) for m in p.direct), p.direct
    assert {m[1] for m in p.direct} <= {e for vs in s.victims(3).values() for e in vs}


def _s2(mod):
    # 3080 full, x16 has free homes -> the 3080's COLDEST experts go to the x16 (relay), the victims wait for the freed homes
    s = Sim(4, 3, 3, 2, 2, {HOST: 8, T1: 3, T2: 3, T4: 6, T5: 6})
    p = s.plan(mod, s.victims(2))
    assert not p.direct and len(p.ladder) == 4, p
    for l, e, st, sa, dt, da in p.ladder:
        assert st in (T1, T2) and dt == T4, (l, e, st, dt)
    for l in range(s.L):   # the displaced are the coldest 3080 experts of the layer
        got = sorted(e for (ll, e, *_r) in p.ladder if ll == l)
        cold = sorted((e for e in range(s.E) if s.tier_of[l][e] in (T1, T2)), key=lambda e: s.heat[l][e])[:2]
        assert got == sorted(cold), (l, got, cold)
    s.apply(p.ladder)
    p2 = s.plan(mod, s.victims(2))
    assert len(p2.direct) == 4 and all(m[4] in (T1, T2) for m in p2.direct), p2


def _s3(mod):
    # 3080 AND x16 full, x4 has homes -> the x16 hands ITS coldest to the x4 first (no 3080 expert jumps to the x4), then relay, then the victims
    s = Sim(4, 3, 3, 3, 1, {HOST: 8, T1: 3, T2: 3, T4: 3, T5: 6})
    p = s.plan(mod, s.victims(1))
    assert not p.direct and p.ladder and p.deferred >= 1, p
    for l, e, st, sa, dt, da in p.ladder:
        assert (st, dt) == (T4, T5), (st, dt)           # the x16 -> x4 shift; NEVER a 3080 -> x4 jump
    s.apply(p.ladder)
    p = s.plan(mod, s.victims(1))
    assert not p.direct and p.ladder and all((m[2] in (T1, T2) and m[4] == T4) for m in p.ladder), p
    s.apply(p.ladder)
    p = s.plan(mod, s.victims(1))
    assert len(p.direct) == 2 and all(m[4] in (T1, T2) for m in p.direct), p


def _s4(mod):
    # everything full (no 3080, x16, x4 home): nothing moves, the victims are the CPU's (counted, never a V100 directly)
    s = Sim(4, 3, 3, 3, 3, {HOST: 8, T1: 3, T2: 3, T4: 3, T5: 3})
    p = s.plan(mod, s.victims(2))
    assert not p.direct and not p.ladder and p.no_place == 4, p


def _s5(mod):
    # no 3080 expert can leave (all pinned): the victim does NOT go to the CPU while a V100 home is free; it takes the next free home in chain order
    # (the x16 first), counted as no_room
    s = Sim(4, 3, 3, 2, 2, {HOST: 8, T1: 3, T2: 3, T4: 6, T5: 6}, pin={0: set(range(4, 10)), 1: set(range(4, 10))})
    p = s.plan(mod, s.victims(1))
    assert not p.direct and not p.ladder and p.no_room == 2 and len(p.no_room_moves) == 2, p
    assert all(m[2] == HOST and m[4] == T4 for m in p.no_room_moves), p.no_room_moves
    mv, kind = mod.job_of(p)
    assert kind == "out" and mv == p.no_room_moves
    s = Sim(4, 3, 3, 2, 2, {HOST: 8, T1: 3, T2: 3, T4: 6, T5: 6})
    p = s.plan(mod, s.victims(1), relay_ok=False)       # the peer relay switched off: no ladder -- the victim takes the x16 home
    assert not p.direct and not p.ladder and p.no_room == 2 and all(m[4] == T4 for m in p.no_room_moves), p
    # the x16 has no free home: the next free home in chain order is the x4's
    s = Sim(4, 3, 3, 3, 1, {HOST: 8, T1: 3, T2: 3, T4: 3, T5: 6}, pin={0: set(range(4, 13)), 1: set(range(4, 13))})
    p = s.plan(mod, s.victims(1))
    assert len(p.no_room_moves) == 2 and all(m[4] == T5 for m in p.no_room_moves) and not p.no_place, p
    # nothing free anywhere (and nothing movable): only now the CPU (no_place), no move
    s = Sim(4, 3, 3, 3, 3, {HOST: 8, T1: 3, T2: 3, T4: 3, T5: 3}, pin={0: set(range(4, 16)), 1: set(range(4, 16))})
    p = s.plan(mod, s.victims(1))
    assert not p.direct and not p.ladder and not p.no_room_moves and p.no_place == 2, p


def _s6(mod):
    # the whole chain to the end from a heat-ordered placement: every move is one stage edge, the ordering invariant (no slower card holds a hotter expert) holds after EVERY step
    s = Sim(6, 3, 3, 3, 1, {HOST: 12, T1: 3, T2: 3, T4: 3, T5: 8}, L=3)
    assert set(s.inv().values()) == {0}, s.inv()
    placed = 0
    vic = s.victims(2)
    for _step in range(40):
        p = s.plan(mod, {l: [e for e in v if s.tier_of[l][e] == HOST] for l, v in vic.items()})
        mv, kind = mod.job_of(p)
        if not mv:
            break
        s.apply(mv)
        placed += len(mv) if kind == "out" else 0
        assert set(s.inv().values()) == {0}, (kind, s.inv(), mv)
    assert placed == 6, placed                             # 2 victims x 3 layers, all on 3080 homes
    assert all(e in EDGES for e in s.moves_log), s.moves_log
    assert all(s.tier_of[l][e] in (T1, T2) for l, vs in vic.items() for e in vs)


def _s7(mod):
    # no 3080 live (both seats off / static): the chain STARTS at the x16 -- victims take ITS homes first; a full x16 hands its coldest to the x4 (a stage that does
    # not exist is not skipped, and the victim still never lands on the x4 directly)
    ch = lc.Chain((), (T4, T5))
    s = Sim(4, 0, 0, 3, 1, {HOST: 8, T4: 3, T5: 6})
    log = []
    placed = 0
    vic = s.victims(1)
    for _step in range(10):
        p = s.plan(mod, {l: [e for e in v if s.tier_of[l][e] == HOST] for l, v in vic.items()}, chain=ch)
        mv, kind = mod.job_of(p)
        if not mv:
            break
        s.apply(mv)
        log.extend(mv)
        placed += len(mv) if kind == "out" else 0
    assert placed == 2, placed
    assert all((m[2], m[4]) in EDGES_NO3080 for m in log), log
    assert all(s.tier_of[l][e] == T4 for l, vs in vic.items() for e in vs)       # the victims sit on the x16
    assert set(lc.inversions(s.tier_of, s.heat, ch).values()) == {0}


SCENARIOS = (("S1", _s1), ("S2", _s2), ("S3", _s3), ("S4", _s4), ("S5", _s5), ("S6", _s6), ("S7", _s7))


def check_chain(mod):
    """Every property of the chain on one module; raises AssertionError('<scenario>: ...') on the first violation."""
    for name, fn in SCENARIOS:
        try:
            fn(mod)
        except AssertionError as exc:
            raise AssertionError(f"{name}: {exc}") from exc


def test_the_chain_holds_every_property():
    check_chain(lc)


def test_inside_the_3080_stage_the_tier_with_more_free_homes_gets_the_victim_and_a_tie_follows_the_measured_order():
    s = Sim(4, 1, 1, 2, 2, {HOST: 8, T1: 4, T2: 2, T4: 4, T5: 4})   # 3080a: 3 free, 3080b: 1 free
    ch = lc.Chain((T2, T1), (T4, T5))                                  # the Hauptverteiler measured 3080b first
    p = lc.plan_cascade(s.tier_of, s.slot_of, s.victims(1), s.heat, ch, s.spares, {t: 8 for t in (T1, T2, T4, T5)}, {t: 8 for t in (T1, T2, T4, T5)})
    assert {m[4] for m in p.direct if m[0] == 0} == {T1}              # more free homes beats the measured order
    s = Sim(4, 1, 1, 2, 2, {HOST: 8, T1: 3, T2: 3, T4: 4, T5: 4})     # a tie: 2 free each
    p = lc.plan_cascade(s.tier_of, s.slot_of, s.victims(1), s.heat, ch, s.spares, {t: 8 for t in (T1, T2, T4, T5)}, {t: 8 for t in (T1, T2, T4, T5)})
    assert {m[4] for m in p.direct if m[0] == 0} == {T2}              # a tie: the measured order (3080b first)


def test_a_per_job_cap_or_a_hold_waits_it_never_skips_a_stage():
    s = Sim(4, 3, 3, 2, 2, {HOST: 8, T1: 3, T2: 3, T4: 6, T5: 6})
    caps = {t: 8 for t in (T1, T2, T4, T5)}
    p = lc.plan_cascade(s.tier_of, s.slot_of, s.victims(2), s.heat, CHAIN, s.spares, dict(caps), {T1: 0, T2: 0, T4: 8, T5: 8})   # the 3080 seats cannot send now
    assert not p.direct and not p.ladder and p.deferred == 4 and p.no_room == 0
    p = lc.plan_cascade(s.tier_of, s.slot_of, s.victims(2), s.heat, CHAIN, s.spares, dict(caps), dict(caps), lambda l, t: t == T4)   # the x16 is under a NACK hold
    assert not p.direct and not p.ladder and p.deferred == 4


def test_a_capped_x16_is_never_skipped_for_the_x4_the_rest_waits_for_the_next_job():
    """no 3080 stage (chain starts at the x16), 5 victims, the x16's lane takes 3 per job: 3 go to the x16, 2 wait -- none on the x4 although it has free homes"""
    ch = lc.Chain((), (T4, T5))
    s = Sim(6, 0, 0, 2, 2, {HOST: 12, T4: 12, T5: 12}, L=1)
    p = lc.plan_cascade(s.tier_of, s.slot_of, s.victims(5), s.heat, ch, s.spares, {T4: 3, T5: 8}, {T4: 8, T5: 8})
    assert len(p.direct) == 3 and all(m[4] == T4 for m in p.direct) and p.deferred == 2 and not p.ladder and not p.no_room_moves, p


def test_lent_experts_and_pinned_experts_are_never_displaced():
    s = Sim(4, 3, 3, 2, 2, {HOST: 8, T1: 3, T2: 3, T4: 6, T5: 6})
    lent = {(0, e): T1 for e in (4, 5, 6)}                             # layer 0: the whole 3080a is on loan
    p = s.plan(lc, s.victims(2), lent=lent)
    assert all(m[2] == T2 for m in p.ladder if m[0] == 0)
    assert not any((m[0], m[1]) in lent for m in p.ladder)


# ------------------------------------------------------------------------------------------------------------------------------ mutants: the same checks turn red
def test_mutant_v100_first_is_red():
    src = _src()
    a1 = "    first = stages[0]\n"
    assert a1 in src
    m = _mod_from_source(src.replace(a1, "    first = tuple(chain.v100) + tuple(chain.t3080)\n"), "m_v100_first")
    check_chain(lc)
    with pytest.raises(AssertionError, match=r"^S1:"):          # the victims land on the V100 although 3080 homes are free
        check_chain(m)


def test_mutant_skipped_stage_is_red():
    # the relay goes to the LAST V100 stage with a home instead of the shift step: a 3080 expert jumps over the x16
    s = _src().replace("        if stage_i == 1:", "        if stage_i >= 1:").replace("            tv = int(stages[1][0])\n", "            tv = int(stages[stage_i][0])\n")
    assert "tv = int(stages[stage_i][0])" in s and "if stage_i >= 1:" in s
    m = _mod_from_source(s, "m_skip")
    with pytest.raises(AssertionError, match=r"^S3:"):          # a 3080 expert goes straight to the x4 while the x16 is full
        check_chain(m)


def test_mutant_hottest_instead_of_coldest_is_red():
    """'the hottest expert of a V100 hotter than the coldest of the 3080 after the move' -- the invariant counter sees it."""
    s = _src().replace("    es.sort(key=lambda x: ((float(heat_row[x]) if heat_row is not None else 0.0), x))",
                       "    es.sort(key=lambda x: (-(float(heat_row[x]) if heat_row is not None else 0.0), x))")
    assert "-(float(heat_row[x])" in s
    m = _mod_from_source(s, "m_hot")
    with pytest.raises(AssertionError, match=r"^S2:"):          # the displaced expert is not the coldest of the layer
        check_chain(m)
    # and the invariant counter alone sees what the hottest-first mutant leaves behind: a V100 holding a hotter expert than a 3080 after the move
    sim = Sim(4, 3, 3, 2, 2, {HOST: 8, T1: 3, T2: 3, T4: 6, T5: 6})
    p = sim.plan(m, sim.victims(2))
    sim.apply(p.ladder)
    assert sum(sim.inv().values()) > 0 and sim.inv()["3080|v100a"] > 0, sim.inv()
    ok = Sim(4, 3, 3, 2, 2, {HOST: 8, T1: 3, T2: 3, T4: 6, T5: 6})
    ok.apply(ok.plan(lc, ok.victims(2)).ladder)
    assert set(ok.inv().values()) == {0}, ok.inv()


def test_mutant_a_v100_as_a_direct_target_while_the_3080_can_make_room_is_red():
    """the 5090 -> V100 direct move is allowed ONLY when the first stage cannot make room; a planner that sends the victim to the V100 although a 3080 expert could leave"""
    anchor = "            ws = cands(l, first)\n            if not ws:"
    m = _mutant(anchor, "            ws = []\n            if not ws:", "m_direct_v100")
    with pytest.raises(AssertionError, match=r"^S2:"):
        check_chain(m)


def test_mutant_no_room_to_cpu_is_red():
    """Never the CPU while a partner has room -- the victim whose 3080 stage cannot make room must take a V100 home; the mutant leaves it for the CPU"""
    anchor = "        tv = int(stages[stage_j][0])\n        nr_moves.append"
    new = "        no_room += 1\n        return\n        tv = int(stages[stage_j][0])\n        nr_moves.append"
    m = _mutant(anchor, new, "m_no_room_cpu")
    with pytest.raises(AssertionError, match=r"^S5:"):
        check_chain(m)


def test_mutant_cpu_while_the_x4_has_homes_is_red():
    """the x16 full, the x4 free: the chain shifts (x16 -> x4); a planner that gave the victim to the CPU instead breaks the rule."""
    m = _mutant("        src_t = int(stages[stage_i - 1][0])", "        no_place += 1\n        continue\n        src_t = int(stages[stage_i - 1][0])", "m_cpu_early")
    with pytest.raises(AssertionError, match=r"^S3:"):
        check_chain(m)


def test_the_invariant_counter_counts_pairs_per_stage_boundary():
    s = Sim(4, 2, 2, 2, 2, {HOST: 8, T1: 4, T2: 4, T4: 4, T5: 4}, L=1)
    assert set(s.inv().values()) == {0}
    # swap the hottest x4 expert with the coldest 3080 expert: a slower card now holds a hotter expert than a faster one above it
    e_cold3080 = int(np.nonzero(np.isin(s.tier_of[0], (T1, T2)))[0][-1])
    e_hot_v5 = int(np.nonzero(s.tier_of[0] == T5)[0][0])
    s.tier_of[0][e_cold3080], s.tier_of[0][e_hot_v5] = T5, T1
    inv = s.inv()
    assert inv["3080|v100b"] >= 1 and inv["5090|3080"] == 0, inv


# ------------------------------------------------------------------------------------------------------------------------------ instrument lines
def test_launch_lines_one_per_stage_with_moves_and_mib_and_the_feature_effect(caplog):
    caplog.set_level(logging.INFO)
    lc.set_expert_mib(2.5)
    s = Sim(4, 3, 3, 2, 2, {HOST: 8, T1: 3, T2: 3, T4: 6, T5: 6}, L=2)
    lc.note_launch(CHAIN, [(0, 4, T1, 0, T4, 3), (1, 4, T1, 0, T4, 3), (0, 11, T4, 0, T5, 3)], "ladder", 7, s.tier_of, s.heat)
    txt = "\n".join(r.getMessage() for r in caplog.records)
    assert "FORMHP-LEND-CASCADE job=7 stage=v100a moves=2 mib=5 kind=ladder role=relay" in txt
    assert "stage=v100b moves=1 mib=2 kind=ladder role=shift" in txt or "stage=v100b moves=1 mib=3 kind=ladder role=shift" in txt
    assert "inversion_pairs{" in txt
    caplog.clear()
    lc.note_launch(CHAIN, [(0, 0, HOST, 0, T1, 3), (0, 1, HOST, 1, T2, 3)], "out", 8, s.tier_of, s.heat)
    assert "stage=3080 moves=2" in "\n".join(r.getMessage() for r in caplog.records)
    caplog.clear()
    line = lc.note_grow(5, 3, "gap", "x")
    assert line and "stage=cpu moves=3" in line
    fe.tick(now=0.0)
    out = [ln for ln in fe.tick(now=60.0) if "name=lend-cascade " in ln]
    assert len(out) == 1 and "victims_3080=2" in out[0] and "relay_moves=2" in out[0] and "shift_moves=1" in out[0] and "victims_cpu=3" in out[0], out
    assert "inversion_pairs_by_boundary=" in out[0]


def test_no_room_victims_get_their_own_line_reason_and_counter(caplog):
    caplog.set_level(logging.INFO)
    s = Sim(4, 3, 3, 2, 2, {HOST: 8, T1: 3, T2: 3, T4: 6, T5: 6}, L=2)
    fe.tick(now=0.0)
    line = lc.note_launch(CHAIN, [(0, 0, HOST, 0, T4, 3), (1, 0, HOST, 0, T4, 3)], "out", 5, s.tier_of, s.heat)
    assert "stage=v100a moves=2" in line and "role=victim-no-room reason=3080_no_room" in line, line
    assert lc.STATS["no_room_victims"] == 2 and lc.STATS["victims_3080"] == 0
    out = [ln for ln in fe.tick(now=60.0) if "name=lend-cascade " in ln]
    assert len(out) == 1 and "no_room_victims=2" in out[0] and "verdict=IMPL_GAP" in out[0] and "3080_no_room" in out[0], out
    line = lc.note_launch(CHAIN, [(0, 1, HOST, 1, T1, 2)], "out", 6, s.tier_of, s.heat)       # a normal victim on a 3080 home: no reason
    assert "role=victim" in line and "no_room" not in line.split("last_plan")[0]


def test_the_feature_effect_reports_inversions_as_a_gap():
    s = Sim(4, 2, 2, 2, 2, {HOST: 8, T1: 4, T2: 4, T4: 4, T5: 4}, L=1)
    e_cold3080 = int(np.nonzero(np.isin(s.tier_of[0], (T1, T2)))[0][-1])
    e_hot_v5 = int(np.nonzero(s.tier_of[0] == T5)[0][0])
    s.tier_of[0][e_cold3080], s.tier_of[0][e_hot_v5] = T5, T1
    fe.tick(now=0.0)
    lc.note_launch(CHAIN, [(0, 0, HOST, 0, T1, 3)], "out", 1, s.tier_of, s.heat)
    out = [ln for ln in fe.tick(now=60.0) if "name=lend-cascade " in ln]
    assert len(out) == 1 and "verdict=IMPL_GAP" in out[0] and "3080|v100b:" in out[0], out


# ------------------------------------------------------------------------------------------------------------------------------ the cascade: 3080 tiers are in the chain
L_, E_ = 3, 20


def _driver(n_t1_free=2, n_t2_free=2, free_t4=3, free_t5=3, pinned=None):
    """a cascade double: host experts 0-9, 3080a 10-11 (+free), 3080b 12-13 (+free), v100a 14-15 (+free), v100b 16-17 (+free)"""
    d = object.__new__(sc.CascadeSwapDriver)
    tier_of = np.zeros((L_, E_), np.int32)
    slot_of = np.tile(np.arange(E_, dtype=np.int32), (L_, 1))
    for e in range(E_):
        if 10 <= e <= 11:
            tier_of[:, e], slot_of[:, e] = T1, e - 10
        elif 12 <= e <= 13:
            tier_of[:, e], slot_of[:, e] = T2, e - 12
        elif 14 <= e <= 15:
            tier_of[:, e], slot_of[:, e] = T4, e - 14
        elif 16 <= e <= 17:
            tier_of[:, e], slot_of[:, e] = T5, e - 16
        elif e >= 18:
            tier_of[:, e] = TIER_CPU
    cap = {T1: 2 + n_t1_free, T2: 2 + n_t2_free, T4: 2 + free_t4, T5: 2 + free_t5}
    d.executor = types.SimpleNamespace(tables=types.SimpleNamespace(tier_of=tier_of, slot_of=slot_of), heat=np.tile(np.arange(E_, 0, -1, dtype=float), (L_, 1)),
                                       cfg=types.SimpleNamespace(pinned=pinned or {}, tier_class=tuple(tier_class_table(4, ()))), ladder_tiers=(T4, T5),
                                       tuner=types.SimpleNamespace(tier_class={}), v100_hold={})
    d.settings = types.SimpleNamespace(ring_slots=2)
    d.seat_of_tier = {T1: 0, T2: 1, T4: 2, T5: 3}
    d.external_seats = frozenset({2, 3})
    d.skips, d.jobs_done, d.v100_room = {}, 0, True
    d.room_tiers = (T4, T5)
    d.room_lent, d.seats_off = {}, frozenset()
    d.state, d.job, d.disabled = d.IDLE, None, None
    d._flip_on = lambda: True
    d.room_now = lambda: False
    d.mailbox = types.SimpleNamespace(slots=64, bar=None, vlanes={})

    def spares(l, t):
        used = {int(slot_of[l][e]) for e in range(E_) if int(tier_of[l][e]) == int(t)}
        return [x for x in range(cap.get(int(t), 0)) if x not in used]

    d._spares = spares
    d._spare_counts = lambda t: np.asarray([len(spares(l, t)) for l in range(L_)], np.int64)
    d._victims = {0: [8, 9], 2: [9]}
    d.room_victims = lambda: d._victims
    d.next_job, d.ticks = 1, 0
    launched = []
    d._launch = lambda job: launched.append((job.room, list(job.moves)))
    d.launched = launched
    d._pending_peer = {}
    return d


def test_the_cascade_plans_the_lend_victims_onto_3080_homes_first():
    d = _driver()
    assert d.lend_tiers_3080() == (T1, T2) and d.lend_tiers_live() == (T1, T2, T4, T5)
    assert sc.CascadeSwapDriver._plan_room_v100(d, {"down": 8, "up": 8}) is True
    kind, moves = d.launched[-1]
    assert kind == "out" and len(moves) == 3
    assert all(m[2] == HOST and m[4] in (T1, T2) for m in moves), moves    # none on a V100


def test_a_full_3080_makes_its_coldest_expert_go_to_the_x16_over_the_relay_before_the_victim_moves():
    d = _driver(n_t1_free=0, n_t2_free=0)
    assert sc.CascadeSwapDriver._plan_room_v100(d, {"down": 8, "up": 8}) is True
    kind, moves = d.launched[-1]
    assert kind == "ladder" and len(moves) == 3
    assert all(m[2] in (T1, T2) and m[4] == T4 for m in moves), moves
    assert sorted((m[0], m[1]) for m in moves) == [(0, 12), (0, 13), (2, 13)]   # the coldest 3080 experts of each layer (heat falls with the id)


def test_the_places_of_a_lend_include_the_3080_homes_and_a_room_is_due_for_them_alone():
    d = _driver(free_t4=0, free_t5=0)
    got = d.room_places_by_layer(True)
    assert got and all(t in (T1, T2) for (_l, t) in got), got
    assert d._room_due_compute() is True
    d2 = _driver(n_t1_free=0, n_t2_free=0, free_t4=0, free_t5=0)
    assert d2._room_due_compute() is False
    assert d2.room_places_by_layer(True) == {}


def test_the_grow_line_hands_its_cpu_victims_to_the_chain_instrument(caplog):
    caplog.set_level(logging.INFO)
    assert lc.note_grow(0, 0) is None
    line = lc.note_grow(2, 1, "physics", "partner places full (0 free)")
    assert line and "stage=cpu moves=1" in line and "kind=physics" in line
    assert lc.STATS["cpu"] == 1


# ------------------------------------------------------------------------------------------------------------------------------ the V100 -> V100 data path
def _marlin_ns(n_exp=4, seed=0):
    g = torch.Generator().manual_seed(seed)

    def r(*s, dt=torch.int32):
        return torch.randint(0, 100, s, generator=g).to(dt)

    return types.SimpleNamespace(w13=r(n_exp, 32, 128), w2=r(n_exp, 16, 256), s13=r(n_exp, 4, 512, dt=torch.uint8), s2=r(n_exp, 2, 512, dt=torch.uint8),
                                 gs13=r(n_exp, 1, dt=torch.bfloat16), gs2=r(n_exp, 1, dt=torch.bfloat16), gs13_f32=None, gs2_f32=None)


def test_copy_slot_moves_a_valid_up_payload_into_another_seats_down_slot_header_last():
    blocks = {0: _marlin_ns(seed=3)}
    codec = sc.MarlinPayloadCodec.from_blocks(blocks)
    mb = sc.SwapMailbox(torch.zeros(sc.SwapMailbox.bytes_needed(codec, 3, 4), dtype=torch.uint8), codec, 3, n_seats=4)
    fields = sc.block_read(blocks[0], 2)
    mb.put(2, sc.UP, 1, 9, 0, 5, fields, (0.5, 0.25))
    n = mb.copy_slot(2, sc.UP, 1, 3, sc.DOWN, 2, job=9, layer=0, expert=5)
    assert n == codec.nbytes
    got, exact = mb.get(3, sc.DOWN, 2, job=9, layer=0, expert=5)
    for f in sc.MARLIN_FIELDS:
        assert torch.equal(got[f].view(torch.uint8), fields[f].view(torch.uint8)), f
    assert exact[0] == 0.5 and exact[1] == 0.25
    with pytest.raises(Exception, match="no staged payload"):
        mb.copy_slot(2, sc.UP, 1, 3, sc.DOWN, 0, job=10, layer=0, expert=5)     # another job's slot: refused
    with pytest.raises(Exception, match="no staged payload"):
        mb.copy_slot(2, sc.UP, 0, 3, sc.DOWN, 0, job=9, layer=0, expert=5)      # an empty slot: refused


def test_a_v100_to_v100_move_builds_an_up_half_at_the_source_and_a_down_half_at_the_destination_and_no_cpu_leg():
    d = _driver(free_t4=0)
    job = sc._Job(1, [], {}, 0, 0, t_plan=0.0, tick_plan=0, urgent=True)
    job.ring = True
    job.flip = True
    job.room = "ladder"
    job.moves = [(0, 14, T4, 0, T5, 2)]            # layer 0: the v100a's expert 14 -> a free home 2 of the v100b
    d.holder = {}
    d._row_backed = lambda *a, **k: False
    d.mailbox.bar = None
    d._build_items(job)
    assert job.v2v == {(0, 14): (2, 3)} and job.relay == {}
    assert [(it[0], it[2], it[3]) for it in job.up] == [(2, 0, 14)] and [(it[0], it[2], it[3]) for it in job.down] == [(3, 0, 14)]
    assert not job.local and not job.bup and not job.bdown


# ------------------------------------------------------------------------------------------------------------------------------ an old stage-grow lane keeps the V100 lane
def test_a_stage_grows_lane_victims_follow_the_chain_too_with_the_caps_as_the_places():
    """``VictimSet.caps`` = the places above the room's share: a cell it does not name has none. The 3080 cells are absent here (no 3080 place), so the chain makes homes:
    the 3080's coldest -> the x16's capped home (relay), and the x16's coldest -> the x4's capped home (shift) -- never a 5090 -> V100 move."""
    d = _driver()
    vs = sc._RoomVictims({0: [8, 9]})
    vs.caps = {(0, T4): 1, (0, T5): 1}
    d.room_victims = lambda: vs
    assert sc.CascadeSwapDriver._plan_room_v100(d, {"down": 8, "up": 8}) is True
    kind, moves = d.launched[-1]
    assert kind == "ladder" and all(m[2] != HOST for m in moves), moves
    assert {(m[2], m[4]) for m in moves} <= {(T1, T4), (T2, T4), (T4, T5)} and (T4, T5) in {(m[2], m[4]) for m in moves}
    vs.caps = {(0, T1): 1, (0, T4): 1, (0, T5): 1}                              # one 3080 place: the first victim takes it (stage 1)
    d.launched.clear()
    assert sc.CascadeSwapDriver._plan_room_v100(d, {"down": 8, "up": 8}) is True
    kind, moves = d.launched[-1]
    assert kind == "out" and [m[4] for m in moves] == [T1] and moves[0][2] == HOST


def test_the_chain_needs_external_partners_without_them_nothing_changes():
    d = _driver()
    d.v100_room = False
    assert d.lend_tiers_3080() == () and d.lend_tiers_live() == (T4, T5)
    d2 = _driver()
    d2.room_tiers = ()
    assert d2.lend_tiers_3080() == (T1, T2)       # the external seats are never 3080 tiers of the chain
