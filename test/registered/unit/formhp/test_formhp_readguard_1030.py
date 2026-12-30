"""formhp-unmapfix-1030 FORMHP-MAP-READGUARD: the decode never reads a 5090 arena row without pages, whoever wrote the cell.

formb206 / formb207 (gpucore.715 / .935): the Marlin MoE decode faulted on rows 122 / 113 of a w13 arena; no writer was found
(H1: a cell above the mapped rows exists anyway). The reader side now routes such a host lookup as a MISS (slot -1, weight 0)
and counts it (FORMHP-MAP-READGUARD, the H1 witness). Pinned here, no GPU:

  * the window-prep Triton kernel compiles for sm_120 in EVERY variant its wrapper launches (HAS_BOUND x HAS_RMASK x HAS_HEAT x
    ids / weight dtypes x block sizes), launches recorded -- not the interpreter;
  * under the interpreter the new kernel is BIT-EQUAL to the old kernel (ff3dbd98b, from git) when no case trips the guard, and
    equals its torch twin with the guard tripping (mutant: the host lane not removed -> red);
  * the torch chains (graph window fallback, eager / prefill host tier) apply the same guard; the bound is written by the
    KV-elastic arena only through set_rows (lowered before the unmap, raised after the map-up);
  * the cascade DEFERS a job by name at its commit entry instead of raising after its mirror edit (MAP-BOUND), and the line is
    throttled to one per 64 rounds.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import textwrap
import types

import numpy as np
import pytest
import torch

from flliper.srt.layers.moe import formhp_window_prep as wp

_PY = os.path.abspath(wp.__file__.rsplit("/flliper/", 1)[0])
_REPO = os.path.dirname(_PY)
OLD_REV = "ff3dbd98b"


def _run(code: str, *, interpret: bool, timeout: int = 900) -> str:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=_PY)
    env.pop("TRITON_INTERPRET", None)
    if interpret:
        env["TRITON_INTERPRET"] = "1"
    p = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], env=env, capture_output=True, text=True, timeout=timeout)
    out = [l for l in p.stdout.splitlines() if l.startswith("RES ")]
    assert out, p.stdout[-2000:] + p.stderr[-3000:]
    return out[0][4:]


# -- sm_120 compile of every wrapper variant ---------------------------------------------------------------------------
_COMPILE = """
import itertools, torch
from flliper.srt.layers.moe import formhp_window_prep as wp
from flliper.test import triton_compile_check as tcc
wp._interpreting = lambda: True   # reach the launch with CPU tensors; the recorder runs nothing
E = 512
tier = torch.zeros(E, dtype=torch.uint8); slot = torch.zeros(E, dtype=torch.int16); row = torch.zeros(E, dtype=torch.int32)
with tcc.capture(wp, "_window_prep_kernel") as rec:
    prep = wp.WindowPrep(E, "cpu")
    for T, k in ((1, 10), (3, 8), (8, 10), (24, 10), (48, 10), (64, 10)):
        for ids_dt, w_dt in ((torch.int64, torch.bfloat16), (torch.int32, torch.float32)):
            for heat, rmask, bound in itertools.product((False, True), repeat=3):
                ids = torch.zeros((T, k), dtype=ids_dt); w = torch.zeros((T, k), dtype=w_dt)
                err = torch.zeros(1, dtype=torch.int64); cold = torch.zeros(1, dtype=torch.int64)
                h = torch.zeros(E, dtype=torch.int32) if heat else None
                rm = torch.ones(T + 3, dtype=torch.int8) if rmask else None
                b = torch.full((1,), 100, dtype=torch.int32) if bound else None
                rg = torch.zeros(1, dtype=torch.int64) if bound else None
                got = wp.window_prep(prep, ids, w, tier, slot, row, err, cold, h, tier_host=0, tier_cpu=3, rmask=rm,
                                     bound=b, rguard=rg)
res = tcc.compile_all(rec, cc=120)
bad = [k + " -> " + e for k, e in res if e is not None]
nb = sum(1 for ln in rec if ln.kwargs.get("HAS_BOUND"))
print("RES", repr((len(rec), len(res), nb, bad[:3])))
"""


def test_window_prep_kernel_compiles_for_sm120_in_every_variant():
    n_launch, n_variants, n_bound, bad = eval(_run(_COMPILE, interpret=False))
    assert n_launch == 6 * 2 * 8, n_launch  # every launch was recorded (0 recorded is no proof)
    assert n_bound == n_launch // 2 and n_variants >= 16, (n_bound, n_variants)
    assert bad == [], bad


# -- interpreter: bit-equal to the OLD kernel when nothing trips, equal to the twin when it does ---------------------------
def _old_module_path(tmp_path) -> str:
    try:
        src = subprocess.run(["git", "-C", _REPO, "show", f"{OLD_REV}:python/flliper/srt/layers/moe/formhp_window_prep.py"],
                             capture_output=True, text=True, timeout=60, check=True).stdout
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"old kernel source not readable from git ({exc})")
    p = tmp_path / "formhp_window_prep_old.py"
    p.write_text(src)
    return str(p)


_BITEQ = """
import importlib.util, torch
from flliper.srt.layers.moe import formhp_window_prep as new
spec = importlib.util.spec_from_file_location("wp_old", {old!r}); old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
g = torch.Generator().manual_seed(1030); E = 512
tier = torch.randint(0, 4, (E,), generator=g).to(torch.uint8)
slot = torch.randint(0, 200, (E,), generator=g).to(torch.int16)
row = torch.randint(0, 5000, (E,), generator=g).to(torch.int32)
slot = torch.where(tier == 3, torch.full_like(slot, -1), slot); row = torch.where(tier == 3, row, torch.full_like(row, -1))
fails = []
for T in (1, 3, 8, 24, 48):
    for rmask in (False, True):
        ids = torch.randint(-3, E + 3, (T, 10), generator=g); ids[:, 1] = ids[:, 0]
        w = torch.rand((T, 10), generator=g).to(torch.bfloat16)
        rm = (torch.rand(T + 3, generator=g) < 0.5).to(torch.int8) if rmask else None
        outs = []
        for mod, bound in ((old, None), (new, None), (new, 1 << 30), (new, 200)):
            err = torch.zeros(1, dtype=torch.int64); cold = torch.zeros(1, dtype=torch.int64); heat = torch.zeros(E, dtype=torch.int32)
            kw = {{}}
            if bound is not None:
                kw = dict(bound=torch.full((1,), bound, dtype=torch.int32), rguard=torch.zeros(1, dtype=torch.int64))
            got = mod.window_prep(mod.WindowPrep(E, "cpu"), ids, w, tier, slot, row, err, cold, heat, tier_host=0, tier_cpu=3,
                                  rmask=rm, **kw)
            outs.append((got, err, cold, heat, kw.get("rguard")))
        base = outs[0]
        for i, o in enumerate(outs[1:], 1):
            same = all(torch.equal(a, b) and a.dtype == b.dtype for a, b in zip(base[0], o[0])) and all(
                torch.equal(a, b) for a, b in zip(base[1:4], o[1:4]))
            if not same or (o[4] is not None and int(o[4].item()) != 0):
                fails.append((T, rmask, i))
print("RES", repr(fails))
"""


def test_new_kernel_is_bit_equal_to_the_old_one_when_the_guard_does_not_trip(tmp_path):
    fails = eval(_run(_BITEQ.format(old=_old_module_path(tmp_path)), interpret=True))
    assert fails == [], fails


_TRIP = """
import torch
from flliper.srt.layers.moe import formhp_window_prep as wp
E = 16
tier = torch.zeros(E, dtype=torch.uint8); slot = torch.arange(E, dtype=torch.int16); row = torch.full((E,), -1, dtype=torch.int32)
tier[12:] = 3; slot[12:] = -1; row[12:] = torch.arange(4, dtype=torch.int32)
ids = torch.tensor([[1, 9, 13, 10]]); w = torch.tensor([[0.4, 0.3, 0.2, 0.1]])
res = {}
for fn in ("kernel", "ref"):
    err = torch.zeros(1, dtype=torch.int64); cold = torch.zeros(1, dtype=torch.int64)
    b = torch.full((1,), 9, dtype=torch.int32); rg = torch.zeros(1, dtype=torch.int64)
    if fn == "kernel":
        got = wp.window_prep(wp.WindowPrep(E, "cpu"), ids, w, tier, slot, row, err, cold, None, tier_host=0, tier_cpu=3, bound=b, rguard=rg)
    else:
        got = wp.reference_prep(ids, w, tier, slot, row, err, cold, None, tier_host=0, tier_cpu=3, bound=b, rguard=rg)
    res[fn] = (got[4].tolist(), [round(float(x), 3) for x in got[5].reshape(-1)], got[2].tolist(), int(rg.item()))
print("RES", repr(res))
"""


def test_a_host_slot_above_the_bound_is_a_counted_miss_in_kernel_and_twin():
    res = eval(_run(_TRIP, interpret=True))
    # experts 9 and 10 sit on slots 9 / 10 >= bound 9: no host slot, weight 0, counted 2; expert 13 stays a CPU lookup
    want = ([[1, -1, -1, -1]], [0.4, 0.0, 0.0, 0.0], [[-1, -1, 1, -1]], 2)
    assert res["kernel"] == want and res["ref"] == want, res


def test_selftest_with_the_bound_cases_passes_under_the_interpreter():
    res = _run("""
        from flliper.srt.layers.moe import formhp_window_prep as wp
        ok, why = wp.selftest(wp.WindowPrep(512, "cpu"), experts=512, top_k=10, rows=(1, 5, 16, 48), device="cpu")
        print("RES", ok, why)
    """, interpret=True)
    assert res == "True ok", res


# -- torch chains, switch ------------------------------------------------------------------------------------------------
def _tmap(L=2, E=12):
    from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap

    return ExpertTierMap(torch.zeros((L, E), dtype=torch.uint8), torch.arange(E, dtype=torch.int16).repeat(L, 1),
                         torch.full((L, E), -1, dtype=torch.int32), device="cpu")


def test_torch_chain_guard_and_notaus(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_MAP_READGUARD", raising=False)
    tm = _tmap()
    hs = torch.tensor([[0, 5, -1, 7]], dtype=torch.int32)
    hw = torch.tensor([[0.5, 0.2, 0.0, 0.3]])
    s, w = wp.readguard_slots(tm, 1, hs, hw)  # NO_BOUND: nothing happens
    assert torch.equal(s, hs) and torch.equal(w, hw) and int(tm.readguard_hits.sum()) == 0
    tm.host_slot_rows[1] = 6
    s, w = wp.readguard_slots(tm, 1, hs, hw)
    assert s.tolist() == [[0, 5, -1, -1]] and w.tolist()[0][3] == 0.0 and tm.readguard_hits.tolist() == [0, 1]
    monkeypatch.setenv("FLLIPER_FORMHP_MAP_READGUARD", "0")
    s, w = wp.readguard_slots(tm, 1, hs, hw)
    assert torch.equal(s, hs) and wp.readguard_tensors(tm, 1) is None


def test_readguard_line_is_throttled_to_64_rounds(caplog):
    from flliper.srt import formhp_graph_window as gw

    owner = types.SimpleNamespace()
    assert gw.readguard_line(owner, [0, 0], 10) is None
    line = gw.readguard_line(owner, [0, 3], 11)
    assert line and "FORMHP-MAP-READGUARD round=11 new=3 total=3 layers=L1:3" in line
    assert gw.readguard_line(owner, [1, 3], 40) is None  # within 64 rounds
    line = gw.readguard_line(owner, [1, 5], 75)
    assert line and "new=3 total=6 layers=L0:1,L1:2" in line


# -- the bound is written by set_rows only: lowered before the unmap, raised after the map-up ----------------------------
_spec = importlib.util.spec_from_file_location(
    "kv_elastic_1026_helpers_readguard", os.path.join(os.path.dirname(__file__), "test_formhp_kv_elastic_1026.py"))
_h = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_h)


def test_bound_follows_set_rows_lowered_before_the_unmap():
    w = _h._world()
    assert w.live.host_slot_rows.tolist() == [6, 6]
    seen = []
    orig = w.ex.arena.on_rows
    w.ex.arena.on_rows = lambda rows: (seen.append((dict(rows), len(w.spans.calls))), orig(rows))
    n0 = len(w.spans.calls)
    w.ex.grow(7000)  # 6 -> 3
    assert seen[0] == ({0: 3, 1: 3}, n0), seen  # lowered BEFORE any page went
    assert w.live.host_slot_rows.tolist() == [3, 3]
    w.ex.shrink(1000)  # 3 -> 6: raised only after the map-up
    assert w.live.host_slot_rows.tolist() == [6, 6]
    assert seen[-1][1] > n0


# -- cascade: a MAP-BOUND job is deferred by name at the commit entry ----------------------------------------------------
def test_cascade_defers_a_map_bound_job_at_the_commit_entry(caplog):
    from flliper.srt.layers.moe import formhp_control as fc
    from flliper.srt.layers.moe.formhp_swap_cascade import CascadeSwapDriver

    tm = _tmap()
    fc.register_row_bound(tm, lambda l: 4)
    try:
        drv = types.SimpleNamespace(live_map=tm, skips={}, state="staging_up", IDLE="idle", COMMITTING="committing",
                                    _in_commit=True, _cancel=False, _stage_claim_clear=lambda why: None)
        job = types.SimpleNamespace(id=7, ring=True, ring_cells=np.array([[0, 3, 0, 5, -1]], np.int64), flip=False)
        drv.job = job
        assert CascadeSwapDriver._map_bound_drop(drv, job) is True
        assert drv.job is None and drv.state == "idle" and drv.skips["map_bound_drop"] == 1
        assert "DEFERRED by FORMHP-MAP-BOUND" in caplog.text and "L0/e3->row5>=4" in caplog.text
        ok = types.SimpleNamespace(id=8, ring=True, ring_cells=np.array([[0, 3, 0, 2, -1]], np.int64), flip=False)
        drv.job = ok
        assert CascadeSwapDriver._map_bound_drop(drv, ok) is False and drv.job is ok
    finally:
        fc.register_row_bound(tm, None)
