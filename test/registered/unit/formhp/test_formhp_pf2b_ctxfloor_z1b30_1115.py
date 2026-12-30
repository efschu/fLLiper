# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-z1b30-1115: two walls of boot Z1B29 (1e433dd057, D log boot_weg2_..._1116_062230.D.log).

WALL 1 (V100 member ARM TP3 / TP4): ``ARM step boot windows: PinError: cuMemHostRegister(bar1 0000:18:00.0+0x456a00000): CUresult 201 invalid device context``. The LEND thread's ``cuMemAlloc`` ran (``alloc`` calls
``torch.cuda.set_device``); the ARM runs on ANOTHER thread, and ``PinDriver.map`` calls the driver API raw, which needs a context CURRENT in the calling thread.
  C1  alloc / map / unmap / free make the device's primary context current in a thread that has none (retain once per device, set current), and leave a thread that has one alone
  C2  a failing driver call names the thread and the ``cuCtxGetCurrent`` result in its PinError
  C3  a failing primary-context step is a named PinError (no silent swallow)

WALL 2 (place swap episode 1): ``FORMHP-MAP-BOUND REFUSED: 26 host cell(s) point at arena rows without pages (L0/e347->row130>=130 ...)`` -- the swap built from rows INSIDE the mapped prefix; a KV-elastic
grow (``kv_tokens=196608->262144 slots_per_layer=92->91 arena_mib=-148``) unmapped the top level under the swap's taken rows (the rows were BOOKED -- ROWS-BOOK 3244 MiB / 25 levels -- but a KV grow is a consumer
that pays from the arena by level). The swap's rows are now a HOLD FLOOR of the arena: ``ArenaRows.rows_of`` never answers below it, at any level; the household sets it from the swap's plan (``pf2b_swap_hold(id, True, floors)``)
and clears it at the swap's release.
  F1  with the floor a level that would unmap the top rows keeps them (rows_of / mapped bytes), without it the rows go (the premise); other layers still give up their depth
  F2  the floor never exceeds what is mapped now; {} clears it
  F3  the household merges the floors of the holding swaps (max per layer), sets them on the arena at hold and clears them at release; the switch off sets none
  F4  the swap (xfer ``_hold``) hands the plan's taken rows (+1) per layer to its callback; an old-shape callback still gets the hold
  F5  end to end on the numbers of the boot: a layer with taken rows up to 130 on a 131-row mapped prefix: the grow's level keeps rows 0..130 mapped, ``bound_violations`` of the swap's cells is empty

MUTANTS: no floor in rows_of, floor not set by the household, no ctx ensure in map (each must fail on its own)."""

from __future__ import annotations

import importlib.util
import os
import pathlib
import sys
import threading
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt import formhp_pf2b_epreg as EPR  # noqa: E402
from flliper.srt import formhp_pf2b_xfer as X  # noqa: E402
from flliper.srt import formhp_vram_haus as VH  # noqa: E402
from flliper.srt.layers.moe import formhp_control as FC  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

SRT = pathlib.Path(EPR.__file__).parent
CAUGHT = (AssertionError, pytest.fail.Exception, AttributeError, KeyError, TypeError, ValueError, EPR.PinError)
_N = [0]


def _mutant(fname, old, new, tag):
    path = SRT / fname
    src = path.read_text()
    assert src.count(old) == 1, old
    _N[0] += 1
    name = f"_mutant_z1b30_{tag}_{_N[0]}"
    spec = importlib.util.spec_from_loader(name, loader=None)
    m = importlib.util.module_from_spec(spec)
    m.__file__ = str(path)
    sys.modules[name] = m
    exec(compile(src.replace(old, new), str(path), "exec"), m.__dict__)
    return m


# ------------------------------------------------------------------------------------------------------------------------------ wall 1
class FakeCuda:
    """libcuda with a per-THREAD current context, like the real one: a thread that never set one answers NULL and every raw call of it fails with 201"""

    def __init__(self, strict=True, fail_retain=False):
        self.tl = threading.local()
        self.log, self.strict, self.fail_retain = [], strict, fail_retain
        self.primary = 0xC0DE
        c = self
        c.cuCtxGetCurrent = lambda ref: (setattr(ref._obj, "value", getattr(c.tl, "ctx", None)), 0)[1]
        c.cuDeviceGet = lambda ref, o: (setattr(ref._obj, "value", int(o.value)), 0)[1]
        c.cuDevicePrimaryCtxRetain = c._retain
        c.cuCtxSetCurrent = lambda ctx: (c.log.append(("set", threading.current_thread().name)), setattr(c.tl, "ctx", ctx.value), 0)[-1]
        c.cuGetErrorString = lambda rc, ref: 0
        c.cuMemHostRegister_v2 = lambda *a: c._raw("register")
        c.cuMemHostUnregister = lambda *a: c._raw("unregister")
        c.cuMemFree_v2 = lambda *a: c._raw("free")

    def _retain(self, ref, dev):
        self.log.append(("retain", int(dev.value)))
        if self.fail_retain:
            return 100
        ref._obj.value = self.primary
        return 0

    def _raw(self, what):
        self.log.append((what, threading.current_thread().name, getattr(self.tl, "ctx", None)))
        return 201 if (self.strict and not getattr(self.tl, "ctx", None)) else 0


def _drv(fake):
    return EPR.PinDriver(cuda=fake)


def _in_thread(fn):
    out = {}

    def run():
        try:
            out["r"] = fn()
        except BaseException as exc:  # noqa: BLE001
            out["e"] = exc

    t = threading.Thread(target=run, name="arm-thread")
    t.start()
    t.join()
    return out


def test_c0_the_premise_a_raw_call_in_a_thread_without_a_context_is_201():
    f = FakeCuda()
    assert f.cuMemHostRegister_v2() == 201


def scenario_ctx(mod=EPR):
    f = FakeCuda()
    d = mod.PinDriver(cuda=f)
    out = _in_thread(lambda: (d._ensure_ctx(), f.cuMemHostRegister_v2())[1])
    assert "e" not in out and out["r"] == 0, out
    assert ("retain", 0) in f.log and any(x[0] == "set" and x[1] == "arm-thread" for x in f.log)
    return f, d


def test_c1_a_thread_without_a_context_gets_the_primary_one_before_the_raw_call():
    f, d = scenario_ctx()
    n = f.log.count(("retain", 0))
    out = _in_thread(lambda: (d._ensure_ctx(), f.cuMemHostRegister_v2())[1])        # a second thread: the retained context is reused, not retained again
    assert out["r"] == 0 and f.log.count(("retain", 0)) == n == 1


def test_c1_a_thread_that_has_a_context_keeps_it():
    f = FakeCuda()
    f.tl.ctx = 0xBEEF
    d = _drv(f)
    d._ensure_ctx()
    assert not [x for x in f.log if x[0] in ("retain", "set")] and f.tl.ctx == 0xBEEF


def test_c1_map_unmap_free_and_alloc_call_the_ensure(monkeypatch):
    f = FakeCuda(strict=False)
    d = _drv(f)
    seen = []
    monkeypatch.setattr(d, "_ensure_ctx", lambda device=None: seen.append(1))
    import mmap
    import tempfile

    class _MM:
        def close(self):
            pass

    real = mmap.mmap
    monkeypatch.setattr(mmap, "mmap", lambda *a, **k: real(-1, 1 << 16))
    monkeypatch.setattr(os, "open", lambda *a, **k: 5)
    monkeypatch.setattr(os, "close", lambda fd: None)
    try:
        d.map("0000:18:00.0", 0x1000, 4096)
    except Exception:  # noqa: BLE001 -- the fake cuMemHostGetDevicePointer is not there: only the ensure matters
        pass
    assert seen == [1]
    d.unmap(types.SimpleNamespace(hp=1, mm=None, bdf="x"))
    assert seen == [1, 1]
    d.free({"dptr": 7, "fd": -1, "pin": None, "tensor": None, "holds": []})
    assert len(seen) == 3


def test_mutant_c1_no_ensure_in_map_is_caught():
    mut = _mutant("formhp_pf2b_epreg.py", "                self._ensure_ctx()\n                self._ck(cu.cuMemHostRegister_v2(", "                self._ck(cu.cuMemHostRegister_v2(", "c1")
    f = FakeCuda()
    d = mut.PinDriver(cuda=f)
    import mmap

    mp, o, c = mmap.mmap, os.open, os.close
    mmap.mmap, os.open, os.close = (lambda *a, **k: mp(-1, 1 << 16)), (lambda *a, **k: 5), (lambda fd: None)
    try:
        out = _in_thread(lambda: d.map("0000:18:00.0", 0x1000, 4096))
    finally:
        mmap.mmap, os.open, os.close = mp, o, c
    assert "e" in out and "201" in str(out["e"])           # the mutant fails exactly like the boot: the red of the premise
    with pytest.raises(CAUGHT):
        assert "e" not in out


def test_c2_a_failing_call_names_thread_and_context():
    f = FakeCuda()
    d = _drv(f)
    out = _in_thread(lambda: d._ck(f.cuMemHostRegister_v2(), "cuMemHostRegister(bar1 0000:18:00.0+0x456a00000)"))
    msg = str(out["e"])
    assert isinstance(out["e"], EPR.PinError) and "CUresult 201" in msg and "thread=arm-thread" in msg and "cuCtxGetCurrent=NULL" in msg, msg


def test_c3_a_failing_primary_context_is_a_named_pinerror():
    f = FakeCuda(fail_retain=True)
    d = _drv(f)
    out = _in_thread(lambda: d._ensure_ctx())
    assert isinstance(out["e"], EPR.PinError) and "cuDevicePrimaryCtxRetain(0): CUresult 100" in str(out["e"]) and "thread=arm-thread" in str(out["e"])


# ------------------------------------------------------------------------------------------------------------------------------ wall 2
class _Spans:
    available = True

    def set_spans(self, ptr, spans, now):
        return 0


def _arena(rows=(131, 140, 90), levels=0):
    from flliper.srt import formhp_vram_ledger  # noqa: F401
    import test_formhp_layerslots_1026 as LS

    rb = 100
    tensors = [ke._RowTensor(l, "w13", 0x1000 * (l + 1), LS.V.RowTensorGeom(f"L{l}.w13", r, r, rb, r * rb), True) for l, r in enumerate(rows)]
    return ke.ArenaRows(tensors, 0, rb, _Spans())


def scenario_floor(mod=ke):
    ar = _arena()
    boot = [ar.rows_of(l, ar.slots_boot) for l in range(3)]
    assert boot == [131, 140, 90] or boot[0] <= 131
    k_dn = ar.slots_boot - 1
    free_before = ar.freed(k_dn)
    r_before = [ar.rows_of(l, k_dn) for l in range(3)]
    assert r_before[0] == 130, r_before                       # the premise: one level down takes row 130 of layer 0 (the boot's "bound 130")
    ar.set_hold_floors({0: 131})
    r_after = [ar.rows_of(l, k_dn) for l in range(3)]
    assert r_after[0] == 131 and r_after[1:] == r_before[1:], (r_before, r_after)      # layer 0 keeps its top row, the others give up their depth as before
    assert ar.freed(k_dn) == free_before - 100, (free_before, ar.freed(k_dn))          # the bytes the level frees shrink by the held row: the grow pays the rest from other levels
    return ar


def test_f1_the_hold_floor_keeps_the_swaps_rows_mapped():
    scenario_floor()


def test_mutant_f1_no_floor_in_rows_of_is_caught():
    mut = _mutant("formhp_kv_elastic.py", "        h = self._hold_floor.get(int(layer))\n        return r if not h or r >= h else int(h)", "        return r", "f1")
    import test_formhp_layerslots_1026 as LS

    rb = 100
    tensors = [mut._RowTensor(l, "w13", 0x1000 * (l + 1), LS.V.RowTensorGeom(f"L{l}.w13", r, r, rb, r * rb), True) for l, r in enumerate((131, 140, 90))]
    ar = mut.ArenaRows(tensors, 0, rb, _Spans())
    ar.set_hold_floors({0: 131})
    with pytest.raises(CAUGHT):
        assert ar.rows_of(0, ar.slots_boot - 1) == 131


def test_f2_the_floor_never_exceeds_the_mapped_rows_and_empty_clears_it():
    ar = _arena()
    ar.set_hold_floors({0: 500, 1: 10})
    assert ar.hold_floors() == {0: 131, 1: 10}
    assert ar.set_hold_floors({}) is True and ar.hold_floors() == {}
    assert ar.set_hold_floors({}) is False


def _boss_with(arena):
    VH.reset_for_tests()
    b = VH.BOSS
    b.surplus_exec = types.SimpleNamespace(arena=arena)
    return b


def test_f3_the_household_merges_sets_and_clears_the_floors(monkeypatch):
    ar = _arena()
    b = _boss_with(ar)
    try:
        b.pf2b_swap_hold(1, True, {0: 100, 1: 20})
        b.pf2b_swap_hold(2, True, {0: 120})
        assert ar.hold_floors() == {0: 120, 1: 20}
        b.pf2b_swap_hold(2, False)
        assert ar.hold_floors() == {0: 100, 1: 20}
        b.pf2b_swap_hold(1, False)
        assert ar.hold_floors() == {} and not b._pf2b_swap_floors
        monkeypatch.setenv("FLLIPER_FORMHP_PF2B_SWAP_FLOOR", "0")
        b.pf2b_swap_hold(3, True, {0: 100})
        assert ar.hold_floors() == {}                        # the switch off: the hold only, as before
        b.pf2b_swap_hold(3, False)
    finally:
        VH.reset_for_tests()


def test_mutant_f3_floor_not_set_by_the_household_is_caught():
    mut = _mutant("formhp_vram_haus.py", "                ex.arena.set_hold_floors(merged)\n", "                pass\n", "f3")
    ar = _arena()
    b = mut.Hauptverteiler() if hasattr(mut, "Hauptverteiler") else None
    if b is None:
        pytest.skip("no class handle")
    b.surplus_exec = types.SimpleNamespace(arena=ar)
    b.pf2b_swap_hold(1, True, {0: 100})
    with pytest.raises(CAUGHT):
        assert ar.hold_floors() == {0: 100}


def test_f4_the_swap_hands_its_taken_rows_to_the_callback():
    got = []
    sw = object.__new__(X.PlaceSwap)
    sw.plan = types.SimpleNamespace(host_rows={0: [3, 130, 7], 6: [64], 9: []})
    sw.hold_cb = lambda on, floors=None: got.append((on, floors))
    sw._held = False
    X.PlaceSwap._hold(sw, True)
    assert got == [(True, {0: 131, 6: 65})]
    X.PlaceSwap._hold(sw, False)
    assert got[-1] == (False, None)
    old = []
    sw2 = object.__new__(X.PlaceSwap)
    sw2.plan, sw2._held = types.SimpleNamespace(host_rows={0: [3]}), False
    sw2.hold_cb = lambda on: old.append(on)
    X.PlaceSwap._hold(sw2, True)
    assert old == [True]


def test_f5_the_boots_numbers_the_swaps_cells_pass_the_bound_after_the_grow_level():
    """layer 0: mapped prefix 131 rows, the swap took rows up to 130 (+ the scratch); the KV grow's level asks for rows_of = 130 without the floor -> cells at 130/131 >= bound (the boot's refusal); with the floor the bound stays"""
    ar = _arena()
    lm = types.SimpleNamespace()
    FC.register_row_bound(lm, lambda l: ar.rows_of(int(l), ar.rows_on))
    cells = np.array([[0, 347, 0, 129, -1], [0, 354, 0, 130, -1]], np.int64)
    ar.set_rows(ar.slots_boot - 1)                                   # no floor: the grow's level goes through (the premise)
    assert FC.bound_violations(lm, cells), "premise: row 130 lies above the bound after the level"
    ar2 = _arena()
    ar2.set_hold_floors({0: 131})
    lm2 = types.SimpleNamespace()
    FC.register_row_bound(lm2, lambda l: ar2.rows_of(int(l), ar2.rows_on))
    ar2.set_rows(ar2.slots_boot - 1)
    assert FC.bound_violations(lm2, cells) == []
