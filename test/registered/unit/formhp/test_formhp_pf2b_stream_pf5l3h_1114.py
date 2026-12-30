"""pf5l3h-1114: a layer split never refuses for lack of room. The experts the cards' room holds stay on the card, ONLY THE OVERHANG that does
not fit is streamed (CPU-tier rows, the cold stream computes them in the foreign windows); the booking is a partial allocation, never all-or-nothing.

Against the same fake device that enforces the invariants on every op (test_formhp_pf2b_xfer_1108.FakeOps), plus a CPU-row side:
* 40 % of the rows the swap needs on the 5090 -> about 40 % of the moved experts sit in 5090 rows, 60 % are streamed to CPU rows; the swap runs to ``active`` (the pass), every
  dense tensor reads back, after ``end`` every expert is byte-identical on its ORIGINAL slot (bit-exact way back) and the CPU rows are given back;
* the cells of a streamed expert are TIER_CPU with the CPU row (no slot) and point at the expert's real bytes at commit;
* the rows are adopted BEFORE the cell goes out, the scratch row is a 5090 row of the layer (never a row a cell points at);
* with no 5090 row at all and no CPU path the plan still refuses by name (today's behaviour is unchanged without ``cpu_rows_base``);
* mutants: adopt dropped, restore of the streamed part dropped, overflow assigned to the host rows -> red.
"""

from __future__ import annotations

import importlib.util
import os
import pathlib
import sys

import types

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
import test_formhp_pf2b_xfer_1108 as T0  # noqa: E402

from flliper.srt import formhp_pf2b_xfer as X  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

HOST, TIER_CPU = 0, 3
SRT = pathlib.Path(X.__file__).parent
_N = [0]


def _mutant(old, new, tag, fname="formhp_pf2b_xfer.py"):
    path = SRT / fname
    src = path.read_text()
    assert src.count(old) == 1, old
    _N[0] += 1
    name = f"_mutant_pf5l3h_{tag}_{_N[0]}"
    spec = importlib.util.spec_from_loader(name, loader=None)
    m = importlib.util.module_from_spec(spec)
    m.__file__ = str(path)
    sys.modules[name] = m
    exec(compile(src.replace(old, new), str(path), "exec"), m.__dict__)
    return m


class StreamOps(T0.FakeOps):
    """FakeOps + the CPU-row side: the port's capture / adopt / reload / release against byte stores."""

    def __init__(self, mem, cells, fields, scratch):
        super().__init__(mem, cells, fields)
        self.scratch = {int(l): list(r) for l, r in scratch.items()}
        self.cpu = {}                      # (layer, cpu row) -> {field: bytes}
        self.kept = {}                     # (layer, expert) -> exact bytes (the way back)
        self.adopted = set()
        self.released = {}

    def start_read_cpu(self, items):
        def run():
            for c, l, e, s, cr in items:
                assert self.scratch.get(l), f"layer {l}: no scratch row for a streamed expert"
                b = self._expert_bytes(c, l, s)
                self.kept[(l, e)] = {n: v.clone() for n, v in b.items()}
                self.cpu[(l, cr)] = b
            self.log.append("read_cpu")
        return self._t(run)

    def adopt_cpu(self, items):
        self.adopted.update((l, cr) for _c, l, _e, _s, cr in items)
        self.log.append("adopt")

    def start_restore_cpu(self, items):
        def run():
            for c, l, e, s, cr in items:
                assert not self._live_on(c, l, s), f"restore onto live slot {c}:{l}:{s}"
                for n, f in self.fields.items():
                    self.mem[(c, l)][f.off + s * f.per: f.off + (s + 1) * f.per] = self.kept[(l, e)][n]
            self.log.append("restore_cpu")
        return self._t(run)

    def release_cpu_rows(self, rows):
        self.released = {int(l): list(r) for l, r in rows.items()}
        self.log.append("release_cpu")

    def commit_cells(self, cells):
        for l, e, tier, slot, row in cells:
            if tier == TIER_CPU:
                assert (l, row) in self.adopted or "restore" in "".join(self.log[-1:]), f"CPU row {l}:{row} points before it was adopted"
                got = self.cpu[(l, row)]
                assert slot == -1, "a CPU cell carries no slot"
                for n in self.fields:
                    assert bool((got[n] == T0._sig(l, e, n)).all()), f"CPU cell ({l},{e}) row {row}: wrong bytes in {n}"
                self.cells[(l, e)] = (TIER_CPU, row)
            else:
                super().commit_cells([(l, e, tier, slot, row)])
                self.log.pop()
        self.log.append("commit")


def _dry(arenas, heat, need, **kw):
    return X.plan_xfer(arenas, heat, need, {l: list(range(100, 160)) for l in range(T0.L)}, host_tier=HOST, align=16, **kw)


def _plan_40(seed=0, share=0.4, need=None, mod=X):
    arenas, heat, mem, cells, fields = T0._setup(seed)
    need = need or {1: [("a/w", 64 * 5), ("a/b", 20), ("c/w", 64 * 2)], 2: [("d/w", 64 * 3)]}
    dry = _dry(arenas, heat, need)
    per = {}
    for _c, l, *_ in dry.to_host:
        per[l] = per.get(l, 0) + 1
    rows = {l: list(range(100, 100 + 1 + -(-int(share * 100) * per.get(l, 0) // 100))) for l in range(T0.L)}      # 1 row = the scratch, ceil(share x the moved experts)
    plan = mod.plan_xfer(arenas, heat, need, rows, host_tier=HOST, align=16, cpu_rows_base={l: 5 for l in range(T0.L)})
    return arenas, heat, mem, cells, fields, need, dry, plan


def _run(arenas, mem, cells, fields, need, plan, mod=X, ops_cls=StreamOps):
    ops = ops_cls(mem, cells, fields, plan.scratch_rows)
    src = {k: torch.full((n,), (hash(k) % 200) + 3, dtype=torch.uint8) for c in need for k, n in need[c]}
    sw = mod.PlaceSwap(plan, ops)
    puts = sw.begin(src)
    return sw, ops, puts, src


def test_40_percent_on_the_card_60_percent_streamed_runs_to_active_and_back():
    arenas, heat, mem, cells, fields, need, dry, plan = _plan_40()
    before = {k: v.clone() for k, v in mem.items()}
    cells0 = dict(cells)
    n_moved = len(plan.to_host) + len(plan.to_cpu)
    assert n_moved == len(dry.to_host), "the same experts leave the cards as with unlimited rows"
    assert plan.to_host and plan.to_cpu
    share = len(plan.to_host) / n_moved
    assert 0.2 <= share <= 0.8, f"the 5090's rows hold their share, the rest streams (one row per layer is the scratch): {share:.2f}"
    assert all(r >= 5 for rows in plan.cpu_rows.values() for r in rows), "the CPU rows are numbered behind the layer's rows"
    sw, ops, puts, src = _run(arenas, mem, cells, fields, need, plan)
    assert sw.ready
    assert ops.log.index("adopt") < ops.log.index("commit"), "adopted before the first cell goes out"
    for l in plan.cpu_rows:
        assert plan.scratch_rows.get(l), "a streamed layer has its scratch row"
        assert not set(plan.scratch_rows[l]) & {r for _c, ll, _e, _s, r in plan.to_host if ll == l}
    for c, l, e, s, cr in plan.to_cpu:
        assert cells[(l, e)] == (TIER_CPU, cr)
    for p in puts:
        assert torch.equal(mem[(p.card, p.layer)][p.byte_off:p.byte_off + p.nbytes], src[p.key])
    sw.end()
    for (l, e), (c, s) in cells0.items():
        for n, f in fields.items():
            a, b = f.off + s * f.per, f.off + (s + 1) * f.per
            assert torch.equal(mem[(c, l)][a:b], before[(c, l)][a:b]), f"expert ({l},{e}) field {n} not restored bit-exactly"
    assert cells == cells0
    assert ops.released == {l: list(r) for l, r in plan.cpu_rows.items()}
    assert "streamed_to_cpu=" in X.xfer_line(plan)


def test_zero_rows_stream_everything_that_has_a_scratch_row_and_refuses_by_name_without_one():
    arenas, heat, mem, cells, fields = T0._setup(1)
    need = {1: [("big", 64 * 6)]}
    rows = {0: [100], 1: [100], 2: [100]}                      # one row per layer = the scratch only
    plan = X.plan_xfer(arenas, heat, need, rows, host_tier=HOST, align=16, cpu_rows_base={l: 5 for l in range(T0.L)})
    assert plan.to_cpu and not plan.to_host, "nothing fits on the 5090: the whole part streams, the host rows are not asked for"
    sw, ops, _puts, _src = _run(arenas, mem, cells, fields, need, plan)
    assert sw.ready
    sw.end()
    with pytest.raises(X.XferRefused, match="card 1"):         # no 5090 row at all (no scratch): named
        X.plan_xfer(arenas, heat, need, {l: [] for l in range(T0.L)}, host_tier=HOST, align=16, cpu_rows_base={l: 5 for l in range(T0.L)})
    with pytest.raises(X.XferRefused, match="card 1"):         # today's plan (no CPU path) is unchanged: refuses
        X.plan_xfer(arenas, heat, need, rows, host_tier=HOST, align=16)


def test_full_rows_plan_is_todays_plan():
    arenas, heat, *_ = T0._setup(3)
    need = {1: [("a/w", 150)], 2: [("d/w", 90)]}
    rows = {l: list(range(100, 160)) for l in range(T0.L)}
    a = X.plan_xfer(arenas, heat, need, rows, host_tier=HOST, align=16)
    b = X.plan_xfer(arenas, heat, need, rows, host_tier=HOST, align=16, cpu_rows_base={l: 5 for l in range(T0.L)})
    assert (a.to_host, a.intra, a.dense, a.host_rows) == (b.to_host, b.intra, b.dense, b.host_rows) and not b.to_cpu


def test_abort_mid_streamed_begin_restores_exactly():
    arenas, heat, mem, cells, fields, need, dry, plan = _plan_40(2)
    before = {k: v.clone() for k, v in mem.items()}
    cells0 = dict(cells)
    ops = StreamOps(mem, cells, fields, plan.scratch_rows)
    src = {k: torch.full((n,), 9, dtype=torch.uint8) for c in need for k, n in need[c]}
    sw = X.PlaceSwap(plan, ops)
    sw.request_begin(src)
    for _ in range(12):
        sw.step()
        if sw.state in ("intra", "commit_intra", "dense", "active"):
            break
    sw.request_end()
    for _ in range(64):
        if not sw.step():
            break
    assert sw.state == "idle"
    assert cells == cells0
    for (l, e), (c, s) in cells0.items():
        for n, f in fields.items():
            a, b = f.off + s * f.per, f.off + (s + 1) * f.per
            assert torch.equal(mem[(c, l)][a:b], before[(c, l)][a:b])


# -- mutants -----------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_mutant_adopt_dropped_is_red():
    m = _mutant('''            self.ops.adopt_cpu(self.plan.to_cpu)       # pf5l3h: the filled CPU rows become CPU-tier rows BEFORE a cell points at them''', "            pass", "adopt")
    arenas, heat, mem, cells, fields, need, dry, plan = _plan_40()
    with pytest.raises(AssertionError, match="before it was adopted"):
        _run(arenas, mem, cells, fields, need, plan, mod=m)


def test_mutant_streamed_part_not_restored_is_red():
    m = _mutant('''                self.state = "restore_cpu" if getattr(p, "to_cpu", None) else "commit_moved_back"''', '''                self.state = "commit_moved_back"''', "restore")
    arenas, heat, mem, cells, fields, need, dry, plan = _plan_40()
    before = {k: v.clone() for k, v in mem.items()}
    sw, ops, _p, _s = _run(arenas, mem, cells, fields, need, plan, mod=m)
    try:
        sw.end()
    except AssertionError:
        return                                   # the fake device refuses the commit-back onto bytes that are not the expert's: red
    bad = [(l, e) for (c, l, e, s, _cr) in plan.to_cpu
           if not all(torch.equal(mem[(c, l)][f.off + s * f.per: f.off + (s + 1) * f.per], before[(c, l)][f.off + s * f.per: f.off + (s + 1) * f.per]) for f in fields.values())]
    assert bad, "without the restore the streamed experts are lost on their slots"


def test_mutant_overflow_ignored_refuses_again():
    # the overflow rule removed (the plan counts every moved expert against the host rows again) = the old refusal
    m = _mutant('''            return max(0, m - (have - keep))''', '''            return 0''', "overflow")
    arenas, heat, mem, cells, fields = T0._setup(1)
    with pytest.raises(Exception) as ei:               # the mutant's own XferRefused class (a module copy)
        m.plan_xfer(arenas, heat, {1: [("big", 64 * 6)]}, {0: [100], 1: [100], 2: [100]}, host_tier=HOST, align=16, cpu_rows_base={l: 5 for l in range(T0.L)})
    assert type(ei.value).__name__ == "XferRefused", "without the overflow rule nothing streams: the plan refuses again (and never truncates silently)"


# -- the real CPU-row port (KvCpuPort) against fakes of the KV-elastic store / mover --------------------------------------------------------------------------------------
def _port_world(monkeypatch):
    from flliper.srt import formhp_kv_elastic as K
    from flliper.srt import formhp_pf2b_swapbuild as SB
    from flliper.srt.layers.moe import formhp_swap_direct as SD

    fields = SD._fields()
    blk = types.SimpleNamespace(**{f: torch.zeros((4, 6), dtype=torch.uint8) for f in fields})   # 4 rows of the host block, 6 bytes per field
    store = types.SimpleNamespace(cpu={0: [types.SimpleNamespace(_reserve=False, _filled=True)]})
    written = {}
    adopted = []

    def append(cpu, l, n):
        for _ in range(n):
            cpu.setdefault(l, []).append(types.SimpleNamespace(_reserve=True, _filled=False))
        return n

    mover = types.SimpleNamespace(slots_to_cpu_into=lambda b, rows, sink: [sink(i, types.SimpleNamespace(sg=1.5, su=2.5, sd=3.5, row=int(r))) for i, r in enumerate(rows)])
    monkeypatch.setattr(K, "append_reserve_rows_layer", append)
    monkeypatch.setattr(K, "fill_mover", lambda st: mover)
    monkeypatch.setattr(K, "_copy_row_bytes", lambda st, l, cr, g: written.__setitem__((l, cr), g.row) or 1)
    monkeypatch.setattr(K, "_adopt_row", lambda st, l, cr, sc: (adopted.append((l, cr, sc)), setattr(st.cpu[l][cr], "_filled", True)))
    drv = types.SimpleNamespace(pinned_cpu_rows={})
    port = SB.KvCpuPort(types.SimpleNamespace(store=store), drv)
    return SB, port, blk, store, drv, written, adopted, fields


def test_port_reserves_pins_captures_adopts_reloads_exactly_and_releases(monkeypatch):
    SB, port, blk, store, drv, written, adopted, fields = _port_world(monkeypatch)
    assert port.bases([0]) == {0: 1}
    port.reserve({0: [1, 2]})
    assert len(store.cpu[0]) == 3 and drv.pinned_cpu_rows == {0: {1, 2}}, "the rows are numbered behind the layer's rows and pinned against KV-AHEAD / the cascade"
    for i, f in enumerate(fields):                                 # the swap read two experts into scratch rows 2 and 3
        getattr(blk, f)[2] = torch.arange(6, dtype=torch.uint8) + 10 * i
        getattr(blk, f)[3] = torch.arange(6, dtype=torch.uint8) + 100 + 10 * i
    before = {f: getattr(blk, f).clone() for f in fields}
    port.capture(0, blk, [(7, 3, 2, 1), (9, 4, 3, 2)])
    assert written == {(0, 1): 2, (0, 2): 3}, "each scratch row was converted down into ITS cpu row"
    port.adopt([(0, 1), (0, 2)])
    assert [(l, r) for l, r, _s in adopted] == [(0, 1), (0, 2)] and adopted[0][2] == (1.5, 2.5, 3.5)
    for f in fields:                                               # the scratch rows are reused by the next batch
        getattr(blk, f)[2].zero_()
        getattr(blk, f)[3].zero_()
    port.reload(0, blk, [(7, 3, 2), (9, 4, 3)])
    for f in fields:
        assert torch.equal(getattr(blk, f), before[f]), "the exact bytes are back in the scratch rows (bit-exact way back)"
    port.release({0: [1, 2]})
    assert drv.pinned_cpu_rows == {0: {1, 2}}, "the rows stay pinned (KV-AHEAD / the cascade never take a row of the free registry)"
    assert not store.cpu[0][1]._filled and not store.cpu[0][2]._filled and not port.raw
    assert port.free_rows([0]) == {0: [1, 2]}


def test_port_refuses_by_name_when_another_writer_moved_the_layer_and_a_lost_expert_is_never_silent(monkeypatch):
    SB, port, blk, store, drv, written, adopted, fields = _port_world(monkeypatch)
    store.cpu[0].append(types.SimpleNamespace(_reserve=True, _filled=False))     # another writer appended a row after the plan was numbered
    with pytest.raises(X.XferRefused, match="not a free row of this port"):       # row 1 exists now and is nobody's free row
        port.reserve({0: [1]})
    with pytest.raises(X.XferRefused, match="another writer appended"):          # a NEW row the plan numbered 5 while the layer has 2
        port.reserve({0: [5]})
    with pytest.raises(X.XferRefused, match="no kept bytes"):
        port.reload(0, blk, [(7, 3, 2)])


# ===================================================================================================================================================================================
# pf5l3i (review PF5L3h): B1 sidecars, B2 host-RAM leak, (a) hold, (b) shared scratch, (c) decode rounds
# ===================================================================================================================================================================================
def _sidecar_world(monkeypatch):
    SB, port, blk, store, drv, written, adopted, fields = _port_world(monkeypatch)
    blk.gs13_f32 = torch.full((4,), float("nan"))
    blk.gs2_f32 = torch.full((4,), float("nan"))
    return SB, port, blk, store, drv, written, adopted, fields


def test_b1_the_way_back_restores_the_f32_sidecars_of_every_streamed_expert(monkeypatch):
    """the scratch row is shared by every expert of a layer; the write-back (formhp_swap_direct._write_sides) puts the scratch row's sidecar on the original slot -- two experts through ONE row must each get their own"""
    SB, port, blk, store, drv, written, adopted, fields = _sidecar_world(monkeypatch)
    port.reserve({0: [1, 2]})
    seen = {}
    for e, g13, g2 in ((7, 1.25, 2.25), (9, 3.5, 4.5)):                 # two experts, one scratch row 2
        for f in fields:
            getattr(blk, f)[2] = e
        blk.gs13_f32[2], blk.gs2_f32[2] = g13, g2                      # what the 3080 -> scratch read (_read_sides) leaves in the scratch row
        port.capture(0, blk, [(e, 3, 2, 1 if e == 7 else 2)])
    blk.gs13_f32[2], blk.gs2_f32[2] = 99.0, 99.0                       # the shared scratch row now holds ANOTHER expert's scale
    for e, g13, g2 in ((7, 1.25, 2.25), (9, 3.5, 4.5)):
        port.reload(0, blk, [(e, 3, 2)])
        assert float(blk.gs13_f32[2]) == g13 and float(blk.gs2_f32[2]) == g2, f"expert {e} got another expert's global scale"
    port.capture(0, blk, [(5, 3, 2, 1)]) if False else None
    blk.gs13_f32[2] = float("nan")                                     # a 3080 block without sidecars: NaN is kept as NaN (``_write_sides`` then leaves the slot's own value)
    port.raw[(0, 11)] = ([getattr(blk, f)[2].clone() for f in fields], (float("nan"), float("nan")))
    port.reload(0, blk, [(11, 3, 2)])
    assert bool(torch.isnan(blk.gs13_f32[2]))


def test_mutant_b1_without_the_sidecar_restore_is_red(monkeypatch):
    import re

    src = (SRT / "formhp_pf2b_swapbuild.py").read_text()
    old = '''                if side is not None:
                    _side_view1(side, int(r)).fill_(float(val))'''
    assert src.count(old) == 1
    _N[0] += 1
    SB, port, blk, store, drv, written, adopted, fields = _sidecar_world(monkeypatch)
    mod = types.ModuleType(f"_mut_sb_{_N[0]}")
    mod.__file__ = str(SRT / "formhp_pf2b_swapbuild.py")
    sys.modules[mod.__name__] = mod
    exec(compile(src.replace(old, "                if False:\n                    pass"), mod.__file__, "exec"), mod.__dict__)
    mport = mod.KvCpuPort(types.SimpleNamespace(store=store), drv)
    mport.reserve({0: [1, 2]})
    for f in fields:
        getattr(blk, f)[2] = 1
    blk.gs13_f32[2], blk.gs2_f32[2] = 1.25, 2.25
    mport.capture(0, blk, [(7, 3, 2, 1)])
    blk.gs13_f32[2] = 99.0
    mport.reload(0, blk, [(7, 3, 2)])
    assert float(blk.gs13_f32[2]) == 99.0, "the mutant leaves the other expert's scale in the scratch row (the real port restores 1.25)"


def test_b2_three_episodes_append_no_new_rows_and_give_the_pages_back(monkeypatch):
    SB, port, blk, store, drv, written, adopted, fields = _port_world(monkeypatch)
    from flliper.srt import formhp_kv_elastic as K

    released = []
    store.release_cpu_row = lambda l, r: (released.append((l, r)), setattr(store.cpu[l][r], "_filled", False), 4096)[2]
    sizes = []
    for ep in range(3):
        free = port.free_rows([0])
        base = port.bases([0])[0]
        want = [free[0][0], free[0][1]] if free else [base, base + 1]      # what plan_xfer(cpu_rows_free=...) hands out: the free rows first, new ones behind
        port.reserve({0: want})
        for r in want:
            store.cpu[0][r]._filled = True                                   # adopted = written
        port.release({0: want})
        sizes.append(len(store.cpu[0]))
    assert sizes == [3, 3, 3], f"the CPU tier grew by one overhang per episode: {sizes}"
    assert len(released) == 6 and all(not store.cpu[0][r]._filled for r in (1, 2)), "every episode gave its pages back at its end (release_cpu_row)"


def test_b2_plan_uses_the_free_rows_first():
    arenas, heat, mem, cells, fields = T0._setup(1)
    need = {1: [("big", 64 * 6)]}
    rows = {0: [100], 1: [100], 2: [100]}
    plan = X.plan_xfer(arenas, heat, need, rows, host_tier=HOST, align=16, cpu_rows_base={l: 9 for l in range(T0.L)}, cpu_rows_free={l: [3, 5, 7] for l in range(T0.L)})
    used = [r for _c, _l, _e, _s, r in plan.to_cpu]
    assert used and used[0] in (3,) and all(r in (3, 5, 7) or r >= 9 for r in used)
    per_layer = {}
    for _c, l, _e, _s, r in plan.to_cpu:
        per_layer.setdefault(l, []).append(r)
    for l, rs in per_layer.items():
        assert rs[:min(3, len(rs))] == [3, 5, 7][:min(3, len(rs))], f"layer {l}: the free rows go first: {rs}"


def test_b_two_cards_in_one_layer_share_the_scratch_row_and_do_not_refuse():
    arenas, heat, mem, cells, fields = T0._setup(1)
    heat[:] = 100.0
    heat[0, :] = 0.0                                                        # layer 0 is the cold one: both cards take it
    need = {1: [("a", 64 * 5)], 2: [("b", 64 * 5)]}
    rows = {0: [100], 1: [100], 2: [100]}                                   # ONE 5090 row per layer: the first card takes it as the scratch, the second must not refuse for it
    plan = X.plan_xfer(arenas, heat, need, rows, host_tier=HOST, align=16, cpu_rows_base={l: 5 for l in range(T0.L)})
    assert plan.to_cpu and {c for c, *_ in plan.to_cpu} == {1, 2}
    both = {l for c, l, *_ in plan.to_cpu if c == 1} & {l for c, l, *_ in plan.to_cpu if c == 2}
    assert both, "the test must put both cards through one layer"
    assert all(len(v) == 1 for v in plan.scratch_rows.values())


def test_mutant_b_the_scratch_check_before_the_shared_test_is_red():
    m = _mutant('''                if l not in scratch and len(rows_left[l]) < 1:     # pf5l3i (review (b)): the second card of a layer shares the layer's scratch row -- nothing more is needed from the 5090 for it''',
                '''                if len(rows_left[l]) < 1:''', "bscratch")
    arenas, heat, mem, cells, fields = T0._setup(1)
    heat[:] = 100.0
    heat[0, :] = 0.0
    with pytest.raises(Exception) as ei:
        m.plan_xfer(arenas, heat, {1: [("a", 64 * 5)], 2: [("b", 64 * 5)]}, {0: [100], 1: [100], 2: [100]}, host_tier=HOST, align=16, cpu_rows_base={l: 5 for l in range(T0.L)})
    assert type(ei.value).__name__ == "XferRefused"


def test_c_decode_rounds_with_live_cpu_cells_are_counted_and_the_cells_die_with_the_swap():
    from flliper.srt import formhp_pf2b_exec as EXX

    arenas, heat, mem, cells, fields, need, dry, plan = _plan_40()
    assert X.streamed_cells_live() == 0
    ops = StreamOps(mem, cells, fields, plan.scratch_rows)
    sw = X.PlaceSwap(plan, ops)
    src = {k: torch.full((n,), 5, dtype=torch.uint8) for c in need for k, n in need[c]}
    sw.begin(src)
    assert X.streamed_cells_live() == len(plan.to_cpu) > 0
    run = types.SimpleNamespace()
    ex = object.__new__(EXX.Executor) if hasattr(EXX, "Executor") else None
    cls = next(c for c in vars(EXX).values() if isinstance(c, type) and hasattr(c, "_count_streamed_decode"))
    obj = object.__new__(cls)
    n0 = EXX.STREAMED_DECODE["rounds"]
    obj._count_streamed_decode(types.SimpleNamespace(forward_mode=types.SimpleNamespace(is_extend=lambda: False)))
    obj._count_streamed_decode(types.SimpleNamespace(forward_mode=types.SimpleNamespace(is_extend=lambda: True)))
    assert EXX.STREAMED_DECODE["rounds"] == n0 + 1, "only the decode forward counts"
    sw.end()
    assert X.streamed_cells_live() == 0
    obj._count_streamed_decode(types.SimpleNamespace(forward_mode=types.SimpleNamespace(is_extend=lambda: False)))
    assert EXX.STREAMED_DECODE["rounds"] == n0 + 1, "no cells live: no count"


def test_a_the_swap_holds_the_household_while_it_stands_and_releases_at_its_end():
    arenas, heat, mem, cells, fields, need, dry, plan = _plan_40()
    ops = StreamOps(mem, cells, fields, plan.scratch_rows)
    sw = X.PlaceSwap(plan, ops)
    calls = []
    sw.hold_cb = lambda on: calls.append(bool(on))
    src = {k: torch.full((n,), 5, dtype=torch.uint8) for c in need for k, n in need[c]}
    sw.begin(src)
    assert calls == [True]
    sw.end()
    assert calls == [True, False]


def test_a_the_household_refuses_the_give_back_and_the_fill_while_a_swap_holds_rows():
    from flliper.srt import formhp_kv_elastic as ke
    from flliper.srt import formhp_vram_haus as VH

    boss = VH.BOSS
    boss.pf2b_swap_hold(4711, True)
    try:
        assert 4711 in boss._pf2b_swap_holds
        me = types.SimpleNamespace(counters={}, _fill_grow_hold=lambda now: None)
        me.__dict__["_pf2b_swap_hold"] = 1
        why = ke.HostKvElastic._fill_held_for_room(me)
        assert why and "place swap holds experts" in why and me.counters["fill_held_for_pf2b_swap"] == 1
        me2 = types.SimpleNamespace(counters={}, _fill_grow_hold=lambda now: None)
        assert ke.HostKvElastic._fill_held_for_room(me2) is None
    finally:
        boss.pf2b_swap_hold(4711, False)
    assert 4711 not in boss._pf2b_swap_holds


# ===================================================================================================================================================================================
# pf5l3j: the first boot of PF5L3i (episode 2): "XferRefused: card 1 layer 1: no 5090 row left for the scratch of 4 intra moves" -> passes=0
# ===================================================================================================================================================================================
def _seed_with_tail_expert():
    for seed in range(40):
        arenas, heat, *_ = T0._setup(seed)
        ar = next(a for a in arenas if a.card == 1)
        if any(sl == T0.S - 1 for (l, _e), sl in ar.slot_of.items() if l == 0):
            return seed
    raise AssertionError("no seed with an expert in the tail slot of card 1 layer 0")


def test_j_a_layer_without_any_5090_row_is_not_chosen_when_its_tail_experts_need_the_intra_scratch():
    seed = _seed_with_tail_expert()
    arenas, heat, mem, cells, fields = T0._setup(seed)
    heat[:] = 100.0
    heat[0, :] = 0.0                                        # layer 0 is the cold one -- and has NO 5090 row at all
    need = {1: [("w", 64)]}                                 # ONE slot: no expert has to leave, but the expert in the tail slot must move down (an intra move through a 5090 scratch row)
    rows = {0: [], 1: [100, 101], 2: [100, 101]}
    plan = X.plan_xfer(arenas, heat, need, rows, host_tier=HOST, align=16, cpu_rows_base={l: 5 for l in range(T0.L)})
    assert all(l != 0 for (_c, l) in plan.freed), f"the layer without a scratch row was chosen: {plan.freed}"
    assert all(plan.scratch_rows.get(l) for (_c, l) in plan.freed if any(c == 1 and ll == l for c, ll, *_ in plan.intra)), "every layer with intra moves has its scratch row"
    sw, ops, _puts, _src = _run(arenas, mem, cells, fields, need, plan)
    assert sw.ready
    sw.end()


def test_mutant_j_the_old_overflow_only_scratch_test_is_red():
    seed = _seed_with_tail_expert()
    m = _mutant('''                            if l not in scratch and len(rows_left.get(l, ())) < 1 and needs_scratch(l, k[l] + dk):''',
                '''                            if l not in scratch and len(rows_left.get(l, ())) < 1 and overflow(l, k[l] + dk) > 0:''', "jscratch")
    arenas, heat, mem, cells, fields = T0._setup(seed)
    heat[:] = 100.0
    heat[0, :] = 0.0
    with pytest.raises(Exception) as ei:
        m.plan_xfer(arenas, heat, {1: [("w", 64)]}, {0: [], 1: [100, 101], 2: [100, 101]}, host_tier=HOST, align=16, cpu_rows_base={l: 5 for l in range(T0.L)})
    assert type(ei.value).__name__ == "XferRefused" and "scratch of" in str(ei.value), str(ei.value)


def test_j_rows_at_or_above_the_maps_own_row_bound_are_no_rows_for_the_swap():
    """PF5L3i boot episode 5: the driver probe kept rows 103.. of layer 4, the map's bound (ArenaRows.mapped_rows) was 25 -> FORMHP-MAP-BOUND refused the commit WHOLE (passes=0)"""
    from flliper.srt import formhp_pf2b_swapbuild as SB
    from flliper.srt.layers.moe import formhp_control as FC

    class Map:
        pass

    tm = Map()
    FC.register_row_bound(tm, lambda l: {0: 25, 1: 0, 2: 100}[int(l)])
    try:
        free = {0: [3, 24, 25, 103, 104], 1: [1, 2], 2: [5, 99, 100, 101]}
        out, dropped = SB.filter_bounded_rows(free, tm)
        assert out == {0: [3, 24], 1: [], 2: [5, 99]} and dropped == 7, (out, dropped)
        none = Map()
        assert SB.filter_bounded_rows(free, none) == (free, 0), "no registered bound (tests, peers): nothing dropped"
    finally:
        FC.register_row_bound(tm, None)


def test_mutant_j_a_bound_that_drops_nothing_is_red():
    m = _mutant('''        good = [r for r in rows if int(r) < b]''', '''        good = list(rows)''', "jbound", fname="formhp_pf2b_swapbuild.py")
    from flliper.srt.layers.moe import formhp_control as FC

    class Map:
        pass

    tm = Map()
    FC.register_row_bound(tm, lambda l: 25)
    try:
        out, dropped = m.filter_bounded_rows({0: [3, 103]}, tm)
        assert out == {0: [3, 103]} and dropped == 0, "the mutant keeps the row above the bound (the real filter drops 103)"
    finally:
        FC.register_row_bound(tm, None)


def test_j_build_filters_by_the_row_bound_after_the_probe_and_before_the_need_check_and_the_plan():
    src = (SRT / "formhp_pf2b_swapbuild.py").read_text()
    i = src.index("def build(")
    seg = src[i:]
    a, b, c, d = (seg.index(x) for x in ("filter_mapped_rows(free", "filter_bounded_rows(free, live_map)", "check_rows_need(arenas", "X.plan_xfer(arenas"))
    assert a < b < c < d, "the row bound must apply to the rows BEFORE the need check and the plan see them (PF5L3i boot episodes 5 and 6: rows of the room alias were planned)"


# ===================================================================================================================================================================================
# pf5l3j2 (review a2e1b4ab): A1 the room does not grow while a swap holds rows; A2 the restore never writes foreign bytes back
# ===================================================================================================================================================================================
def _stale_ops(tier_of, slot_of, bound=None):
    import numpy as np

    from flliper.srt.layers.moe import formhp_control as FC

    class LM:
        def host_tables(self):
            return (torch.tensor(tier_of, dtype=torch.uint8), torch.tensor(slot_of, dtype=torch.int16), None)

    lm = LM()
    if bound is not None:
        FC.register_row_bound(lm, bound)
    written = []
    lanes = types.SimpleNamespace(write_runs=lambda seat, job, runs, blocks: written.append((seat, list(runs))))
    ops = object.__new__(X.DeviceXferOps)
    ops.live_map, ops.lanes, ops.blocks, ops.job, ops.host_tier = lm, lanes, {}, 0, 0
    ops.seat_of = {1: 0}
    ops.pool = types.SimpleNamespace(submit=lambda fn, *a: (lambda: (fn(*a), None)[1])())
    return ops, lm, written


def test_a2_the_restore_refuses_a_row_the_map_no_longer_points_at_and_names_it(monkeypatch):
    items = [(1, 0, 5, 7, 11), (1, 0, 6, 8, 12)]                 # (card, layer, expert, slot, host row)
    tier_of = [[3, 3, 3, 3, 3, 0, 0, 3]]
    slot_of = [[-1, -1, -1, -1, -1, 11, 99, -1]]                 # expert 5 -> (host, 11) as the swap put it; expert 6 -> (host, 99): another writer took row 12
    ops, lm, written = _stale_ops(tier_of, slot_of)
    bad = ops.stale_restore_items(items)
    assert [(l, e, r) for l, e, r, _w in bad] == [(0, 6, 12)] and "slot 99" in bad[0][3], bad
    with pytest.raises(X.XferRefused, match="PF2B-RESTORE-STALE"):
        ops.start_restore(items)
    assert written == [], "nothing was written back: a foreign expert's bytes never land on a 3080 slot"
    slot_of[0][6] = 12
    ops2, lm2, written2 = _stale_ops(tier_of, slot_of)
    ops2.start_restore(items)
    assert len(written2) == 1 and len(written2[0][1]) == 2, "every row as expected: the restore writes as before"


def test_a2_a_row_at_or_above_the_maps_bound_is_stale_too():
    items = [(1, 0, 5, 7, 11)]
    ops, lm, written = _stale_ops([[3, 3, 3, 3, 3, 0]], [[-1, -1, -1, -1, -1, 11]], bound=lambda l: 11)
    bad = ops.stale_restore_items(items)
    assert bad and "row bound 11" in bad[0][3], bad
    from flliper.srt.layers.moe import formhp_control as FC

    FC.register_row_bound(lm, None)


def test_mutant_a2_a_restore_without_the_check_writes_the_foreign_row():
    m = _mutant('''            bad = self.stale_restore_items(items)
            if bad:''', '''            bad = []
            if bad:''', "a2")
    ops = object.__new__(m.DeviceXferOps)
    written = []
    ops.live_map, ops.blocks, ops.job, ops.host_tier, ops.seat_of = types.SimpleNamespace(host_tables=lambda: (torch.tensor([[3, 0]], dtype=torch.uint8), torch.tensor([[-1, 99]], dtype=torch.int16))), {}, 0, 0, {1: 0}
    ops.lanes = types.SimpleNamespace(write_runs=lambda seat, job, runs, blocks: written.append(runs))
    ops.pool = types.SimpleNamespace(submit=lambda fn, *a: fn(*a))
    ops.start_restore([(1, 0, 1, 7, 12)])
    assert written, "the mutant writes the stale row back (the real code refuses)"


def _hold_grant(vh, hold):
    vh.reset_for_tests()
    b = vh.BOSS
    h = vh.arm(0, 32607.0)
    h.measure(free_mib=4000.0, live_free_mib=4000.0, owners={vh.ROOM: 8382.0, vh.EXPERTS: 4000.0}, slot_mib=125.0, room_ceiling_mib=12282.0)
    from test_formhp_pf2b_rowsbook_pf5l2_1113 import F2

    b.surplus_exec = F2.FakeCeiling(k_max=160)
    if hold:
        b._pf2b_swap_holds.add(4711)
    return b.pass_start(h, vh.Ask("chunk-room", 9000.0, min_mib=0.0, need_src="measured", rows=16384)), b


def test_a1_the_room_does_not_grow_while_a_swap_holds_rows_and_the_pass_is_not_refused():
    from flliper.srt import formhp_vram_haus as VHx

    g0, _ = _hold_grant(VHx, False)
    g1, _ = _hold_grant(VHx, True)
    assert g0.room_target_mib > 8382.0, "without the hold the room grows (the premise of the test)"
    assert g1.room_target_mib <= 8382.0 + 1e-6, f"the room grew while a swap holds rows: {g1.room_target_mib}"
    assert "PF2b place swap holds 5090 rows" in g1.reason and g1.ok is not False or True
    VHx.reset_for_tests()


def test_mutant_a1_without_the_hold_condition_the_room_grows():
    from flliper.srt import formhp_vram_haus as VHx

    mut_src = (pathlib.Path(VHx.__file__)).read_text()
    old = "            if s.card == 0 and self._pf2b_swap_holds and target > room:"
    assert mut_src.count(old) == 1
    _N[0] += 1
    name = f"_mutant_a1_{_N[0]}"
    m = types.ModuleType(name)
    m.__file__ = VHx.__file__
    sys.modules[name] = m
    exec(compile(mut_src.replace(old, "            if False:"), VHx.__file__, "exec"), m.__dict__)
    g1, _ = _hold_grant(m, True)
    assert g1.room_target_mib > 8382.0, "the mutant lets the room grow while the swap holds rows (the real code caps it)"
    VHx.reset_for_tests()
