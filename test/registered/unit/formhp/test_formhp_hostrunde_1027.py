# SPDX-License-Identifier: Apache-2.0
"""formhp-hostrunde-1027: the Form B decode round's host stretch before the verify replay. CPU only.

* ``tier_inversions_all`` = the per-layer ``tier_inversions`` summed (the swap tick's instrument in one numpy pass);
* FORMHP-PREWAIT: the swap cascade's next IDLE plan is computed in the decode round's length wait and the tick applies it --
  the same plan, used only when nothing it was built on moved, inline otherwise; the round calls the hooks right before
  ``seq_lens_cpu_ready``; the production wiring installs the hook and every round's output stays exact;
* FORMHP-DSTEP: the ``d_pw`` mark and the HOSTPACE probes (charged to no mark);
* the corridor sampler holds one NVML reference for its life.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import dataclasses
import logging
import pathlib
import re
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from flliper.srt import formhp_dstep as ds
from flliper.srt import formhp_prewait as pw
from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2
from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k
from flliper.srt.layers.moe import formhp_swap_cascade as sc
from flliper.srt.layers.moe.formhp_swaps import TierTables
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

PEERS = (TIER_PEER1, TIER_PEER2)


@pytest.fixture(autouse=True)
def _clean_prewait(monkeypatch):
    # formhp-planasync-1028: this file pins the plan computed IN the wait (the A/B form); test_formhp_planasync_1028 the thread
    monkeypatch.setenv("FLLIPER_FORMHP_PLAN_ASYNC", "0")
    pw.reset_for_tests()
    yield
    pw.reset_for_tests()


# ---------------------------------------------------------------------------------------------------------------------
# tier_inversions_all
# ---------------------------------------------------------------------------------------------------------------------
@pytest.fixture(autouse=True)
def _pair_cascade(monkeypatch):
    """Exchanges on full cards = the pair cascade; the one distributor that plans since 18.11. lands an expert in a free row only (its data plane: test_formhp_swap_lfu_1026).
    Alone these tests waited for a job that could not come; in the long lists another file had the switch off for them."""
    monkeypatch.setenv("FLLIPER_FORMHP_CENTRAL_PLACE", "0")


@pytest.mark.parametrize("decay", [None, 0.0, 0.7, 1.0, 1.5])
def test_tier_inversions_all_equals_the_per_layer_sum(decay):
    rng = np.random.default_rng(3)
    L, E = 12, 64
    usage = rng.gamma(0.7, 8.0, size=(L, E))
    tiers = rng.choice([TIER_HOST, TIER_PEER1, TIER_PEER2, TIER_CPU], size=(L, E), p=[0.25, 0.25, 0.25, 0.25])
    tiers[3, :] = TIER_CPU  # no host / peer class in this layer
    tiers[4, :] = np.where(tiers[4, :] == TIER_HOST, TIER_PEER1, tiers[4, :])  # no host class
    tiers[5, :] = np.where(tiers[5, :] == TIER_CPU, TIER_PEER2, tiers[5, :])  # no CPU class
    usage[6, :] = 5.0  # ties: '>' is strict in both
    want = [sc.tier_inversions(usage[l], tiers[l], decay=decay) for l in range(L)]
    got = sc.tier_inversions_all(usage, tiers, decay=decay)
    assert got == (sum(a for a, _ in want), sum(b for _, b in want))


def test_tier_inversions_all_takes_list_rows_and_refuses_a_vector():
    u = np.array([[1.0, 9.0, 3.0, 0.0]])
    rows = [np.array([TIER_HOST, TIER_PEER1, TIER_CPU, TIER_CPU])]
    assert sc.tier_inversions_all(u, np.stack(rows)) == sc.tier_inversions(u[0], rows[0])
    with pytest.raises(ValueError):
        sc.tier_inversions_all(u[0], rows[0])


L_, E_ = 48, 64
CAP_ = {TIER_HOST: 16, TIER_PEER1: 16, TIER_PEER2: 16, TIER_CPU: 16}


def _settings(**kw):
    base = sc.CascadeSettings(background=False, summary_every_s=0.0, slots_per_peer=64, tune_every_s=0.0)
    return dataclasses.replace(base, **kw)


def _noisy_executor(seed=0):
    tabs = TierTables.initial(L_, E_, CAP_)
    s = _settings()
    ex = sc.CascadeExecutor(tabs, s.executor_config(s.class_pairs()), s, top_k=4)
    rng = np.random.default_rng(seed)
    for l in range(L_):
        t = np.asarray(tabs.tier_of[l]).astype(int)
        base = np.where(t == TIER_HOST, 40.0, np.where(t == TIER_CPU, 3.0, 12.0))
        ex.heat[l] = base * rng.lognormal(0.0, 0.9, E_)
    return ex


def test_plan_lfu_instrument_is_the_per_layer_sum():
    ex = _noisy_executor()
    d = ex.tuner.decay_per_round().value
    heat0 = ex.heat.copy()
    rows = [np.asarray(ex.tables.tier_of[l]) for l in range(L_)]
    chosen, planned, _link, _def = ex.plan_programs()
    want = [sc.tier_inversions(heat0[l], rows[l], ex.cfg.tier_class, d) for l in range(L_)]
    assert ex.inversions == (sum(a for a, _ in want), sum(b for _, b in want))
    assert chosen and planned  # a noisy world plans work: the planning path itself ran


# ---------------------------------------------------------------------------------------------------------------------
# FORMHP-PREWAIT registry
# ---------------------------------------------------------------------------------------------------------------------
def test_prewait_runs_hooks_once_and_drops_a_failing_one(caplog):
    calls = []
    good = lambda: calls.append("good")  # noqa: E731

    def bad():
        calls.append("bad")
        raise RuntimeError("boom")

    assert pw.install(good) and pw.install(good) and pw.install(bad)
    assert pw.hooks() == (good, bad)
    caplog.set_level(logging.WARNING, logger=pw.logger.name)
    pw.run()
    pw.run()
    assert calls == ["good", "bad", "good"]
    assert pw.hooks() == (good,) and pw.stats()["errors"] == 1 and pw.stats()["runs"] == 2
    assert any("FORMHP-PREWAIT hook" in r.getMessage() for r in caplog.records)


def test_prewait_switch_off_installs_nothing(monkeypatch):
    monkeypatch.setenv(pw.ENV, "0")
    assert not pw.install(lambda: None)
    assert pw.hooks() == ()
    pw.run()  # nothing installed: a truth test


def test_round_calls_the_hooks_right_before_each_length_wait():
    src = pathlib.Path(__file__).resolve().parents[4] / "python/flliper/srt/speculative/dflash_worker_v2.py"
    text = src.read_text()
    sites = [m.start() for m in re.finditer(r"_prewait\.run\(\)", text)]
    assert len(sites) == 3  # the two draft-prep waits + the early-draft round's belt wait (formhp-hostrunde2-1027)
    for s in sites:
        window = text[s:s + 400]
        i_pw, i_wait = window.find('_dstep.mark("d_pw")'), window.find("seq_lens_cpu_ready()")
        assert 0 < i_pw < i_wait, window
    # every blocking wait of the decode round's draft prep has the hook in front of it
    for m in re.finditer(r'_dstep\.mark\("d_prep"\)\n(\s*)(\S[^\n]*)', text):
        assert m.group(2).startswith("_prewait.run()"), m.group(0)


# ---------------------------------------------------------------------------------------------------------------------
# the driver: computed in the wait, applied by the tick
# ---------------------------------------------------------------------------------------------------------------------
def _bare_driver(ex=None):
    d = object.__new__(sc.CascadeSwapDriver)
    ex = ex if ex is not None else _noisy_executor()
    d.executor = ex
    d.settings = _settings()
    d.state = d.IDLE
    d.disabled = None
    d.host = SimpleNamespace(next_layer=0)
    d.hold = None
    d._idle = False
    d._cancel = False
    d.ticks = 5
    d._last_plan_tick = 4
    d.control = SimpleNamespace(acked=lambda: True)
    d.mailbox = SimpleNamespace(slots=64, bar=None)
    d.seat_of_tier = {TIER_PEER1: 0, TIER_PEER2: 1}
    d.store = SimpleNamespace(cpu={})
    d._lookups_at_commit = (0, 0)
    d._pre = None
    d.prewait_stats = {"plans": 0, "used": 0, "stale": 0, "ms": 0.0, "ms_max": 0.0}
    return d


def _key(chosen):
    return [(int(p.layer), int(p.swap.promote), int(p.swap.demote), int(p.swap.promote_from), int(p.swap.demote_from))
            for p in chosen]


def test_prewait_plan_equals_the_inline_plan():
    a, b = _bare_driver(_noisy_executor(7)), _bare_driver(_noisy_executor(7))
    inline = a._plan_compute(unbounded=False)
    assert b.prewait() and b.prewait_stats["plans"] == 1
    b.ticks += 1  # the tick that follows
    pre = b._take_pre(unbounded=False)
    assert pre is not None and b.prewait_stats["used"] == 1
    assert _key(pre[0]) == _key(inline[0]) and pre[0]
    assert pre[1] == inline[1] and pre[2:4] == inline[2:4]
    assert a.executor.inversions == b.executor.inversions


def test_tick_applies_the_stored_plan_and_replans_when_anything_moved():
    d = _bare_driver()
    n = {"compute": 0}

    def compute(unbounded):
        n["compute"] += 1
        return ([], {}, 0, 0, float("nan"), float("nan"))  # planned {}: _plan returns right after taking it

    d._plan_compute = compute
    # stored, then taken by the next tick's plan
    assert d.prewait() and n["compute"] == 1
    d.ticks += 1
    d._plan()
    assert n["compute"] == 1 and d.prewait_stats["used"] == 1 and d._pre is None
    # the placement moved between the wait and the tick: planned inline
    assert d.prewait()
    t = d.executor.tables.tier_of
    assert int(t[0, 0]) != int(t[0, E_ - 1])
    t[0, 0], t[0, E_ - 1] = t[0, E_ - 1].copy(), t[0, 0].copy()
    d.ticks += 1
    d._plan()
    assert n["compute"] == 3 and d.prewait_stats["stale"] == 1
    # a different tick (a round without the wait in between): inline
    assert d.prewait()
    d.ticks += 2
    d._plan()
    assert n["compute"] == 5 and d.prewait_stats["stale"] == 2
    # the idle push plans unbounded: never the stored decode plan
    d.settings = _settings(idle_push=True)
    assert d.prewait()
    d.ticks += 1
    d._idle = True
    d._plan()
    assert n["compute"] == 7 and d.prewait_stats["stale"] == 3


@pytest.mark.parametrize("why", ["state", "disabled", "hold", "cancel", "mid_round", "not_acked", "cadence", "idle"])
def test_prewait_stores_nothing_when_the_tick_would_not_plan(why):
    d = _bare_driver()
    if why == "state":
        d.state = d.STAGING_DOWN
    elif why == "disabled":
        d.disabled = "x"
    elif why == "hold":
        d.hold = "kv grow"
    elif why == "cancel":
        d._cancel = True
    elif why == "mid_round":
        d.host.next_layer = 3
    elif why == "not_acked":
        d.control = SimpleNamespace(acked=lambda: False)
    elif why == "cadence":
        d.settings = _settings(adapt_every=4)
        d._last_plan_tick = d.ticks
    elif why == "idle":
        d._idle = True
    assert not d.prewait() and d._pre is None and d.prewait_stats["plans"] == 0


def test_summary_names_the_prewait_counts():
    d = _bare_driver()
    assert d._prewait_fmt() == "0/0/0:-"
    d.prewait()
    d.ticks += 1
    d._take_pre(False)
    f = d._prewait_fmt()
    assert f.startswith("1/1/0:"), f


# ---------------------------------------------------------------------------------------------------------------------
# the production wiring on the real-NVFP4 world: the hook is installed, its plans are used, every output stays exact
# ---------------------------------------------------------------------------------------------------------------------
pytest_avx2 = pytest.mark.skipif(not k.cpu_has_avx2(), reason="needs avx2/fma/f16c for the CPU tier engine")


@pytest.fixture(scope="module")
def nv(tmp_path_factory):
    from test_formhp_construct_nvfp4_wp11b import SyntheticNvfp4Source, make_boot

    from flliper.srt import formhp_construct as fc

    tmp = tmp_path_factory.mktemp("hostrunde")
    boot = make_boot(tmp)
    src = SyntheticNvfp4Source()
    gpu = {t: fc.MarlinArenas(fc.build_marlin_arenas(src, boot.tables, t)) for t in (TIER_HOST, TIER_PEER1, TIER_PEER2)}
    cpu = fc.build_cpu_arenas(src, boot.tables)
    return boot, src, gpu, cpu


@pytest_avx2
def test_production_wiring_plans_in_the_wait_with_exact_outputs(nv, tmp_path):
    import test_formhp_swap_cascade_1026 as base

    boot, src, gpu, cpu = nv
    world, engine, col, _g, _c = base._world(
        (boot, src, gpu, cpu), tmp_path, background=False, policy="decayed_lfu", seed_gap_host_cpu=1.0,
        seed_gap_peer_cpu=1.0, seed_gap_host_peer=3.0, tune_every_s=0.0,
    )
    drv = world.host.driver
    assert drv.prewait in pw.hooks()  # formhp_construct installed it
    world.start_peers()
    tm0 = boot.tier_map()
    L = boot.num_layers
    hot = {}
    for l in range(L):
        cold = [e for e in range(boot.num_experts) if int(tm0.tier_of[l, e]) == TIER_CPU]
        peer = [e for e in range(boot.num_experts) if int(tm0.tier_of[l, e]) in PEERS]
        hot[l] = [cold[0], cold[0], peer[0]]
    tmh = world.tier_maps["host"]
    for _ in range(80):
        pw.run()  # what the DFLASH round does before its length wait
        base._run(world, src, col, 1, hot)  # every round's output against the dense reference
        if drv.state == drv.IDLE and all(int(tmh.tier_of[l, hot[l][0]]) == TIER_HOST for l in range(L)):
            break
    pw.run()
    base._run(world, src, col, 2, hot)
    assert drv.disabled is None, drv.disabled
    assert drv.prewait_stats["plans"] > 0 and drv.prewait_stats["used"] > 0, drv.prewait_stats
    assert drv.jobs_done >= 1
    m = world.tier_maps
    for r in ("peer1", "peer2"):
        assert torch.equal(m["host"].tier_of, m[r].tier_of) and torch.equal(m["host"].cpu_row, m[r].cpu_row)
    for l in range(L):
        assert int(m["host"].tier_of[l, hot[l][0]]) == TIER_HOST, l
    for t in (TIER_HOST, TIER_PEER1, TIER_PEER2, TIER_CPU):
        assert int((m["host"].tier_of == t).sum()) == int((tm0.tier_of == t).sum())
    world.close()
    drv.close()
    assert not world.errors, world.errors
    engine.close()


# ---------------------------------------------------------------------------------------------------------------------
# FORMHP-DSTEP: d_pw and HOSTPACE
# ---------------------------------------------------------------------------------------------------------------------
class _Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def step(self, ms):
        self.t += ms / 1000.0


def test_dstep_d_pw_sits_between_prep_and_wait():
    assert ds.MARKS.index("d_prep") + 1 == ds.MARKS.index("d_pw") == ds.MARKS.index("d_wait") - 1


def test_hostpace_probes_are_charged_to_no_mark(monkeypatch):
    wall = _Clock()
    lines = []
    monkeypatch.setattr(ds, "_pace_cpu", lambda n=256: wall.step(0.010))
    monkeypatch.setattr(ds, "_pace_mem", lambda: wall.step(0.030))
    d = ds.FormhpDStep(4, clock=wall, emit=lines.append, cpu_clock=None, census=None, pace=2)
    for r in range(5):
        d.begin(rows=8)
        wall.step(1.0)
        d.mark("d_prep")
        wall.step(0.5)
        d.mark("d_wait")
        wall.step(2.0)
        d.mark("d_build")
        if r % 2 == 1:  # the window grows the post probe on these rounds
            monkeypatch.setattr(ds, "_pace_mem", lambda: wall.step(0.060))
        d.mark("a_pub")
        wall.step(1.0)
        d.mark("x_kv")
        monkeypatch.setattr(ds, "_pace_mem", lambda: wall.step(0.030))
        d.end()
        wall.step(1.0)
    kv = ds.parse_dstep_line(lines[0])
    assert kv["d_build_ms"].startswith("2.00/2.00")  # the pre probe after d_wait is not in d_build
    assert kv["x_kv_ms"].startswith("1.00/1.00")  # the post probe after a_pub is not in x_kv
    assert kv["pace_cpu_us"] == "10.0/10.0"
    assert kv["pace_mem_us"] == "30.0/60.0" and kv["pace_x"] == "1.00/2.00"
    assert kv["pace_n"] == "2/2"  # rounds 2 and 4 of the first line's window


def test_hostpace_off_keeps_the_line():
    wall = _Clock()
    lines = []
    d = ds.FormhpDStep(1, clock=wall, emit=lines.append, cpu_clock=None, census=None, pace=0)
    for _ in range(2):
        d.begin()
        wall.step(1.0)
        d.mark("d_wait")
        d.mark("a_pub")
        d.end()
    assert "pace_cpu_us" not in ds.parse_dstep_line(lines[0])


def test_hostpace_real_probes_are_small():
    t0 = time.perf_counter()
    ds._pace_mem()  # builds the list once
    build = time.perf_counter() - t0
    t0 = time.perf_counter()
    for _ in range(10):
        ds._pace_cpu()
        ds._pace_mem()
    per = (time.perf_counter() - t0) / 10
    assert per < 0.002, per  # ~2 x 30 us per point on the rig; generous for a loaded CI box
    assert build < 2.0


# ---------------------------------------------------------------------------------------------------------------------
# the corridor sampler: one NVML reference for its life
# ---------------------------------------------------------------------------------------------------------------------
def test_corridor_sampler_holds_one_nvml_reference(monkeypatch):
    from flliper.srt.mem_ledger import corridor_trace as ct
    from flliper.srt.registry import nvml as registry_nvml

    # formhp-pkgf-1027: this pins the PYTHON sampler's loop (the C++ sampler's one reference is pinned in
    # test_formhp_bg_cpp_1027); its card-uuid lookup would open one more balanced NVML session here
    monkeypatch.setenv("FLLIPER_FORMHP_BG_CPP_TRACE", "0")
    n = {"init": 0, "shutdown": 0, "samples": 0}
    fake = SimpleNamespace(nvmlInit=lambda: n.__setitem__("init", n["init"] + 1),
                           nvmlShutdown=lambda: n.__setitem__("shutdown", n["shutdown"] + 1))
    monkeypatch.setattr(registry_nvml, "_pynvml", lambda: fake)
    tr = ct.CorridorTrace(period_ms=1)
    monkeypatch.setattr(tr, "sample_once", lambda: n.__setitem__("samples", n["samples"] + 1))
    tr.start()
    deadline = time.monotonic() + 5.0
    while n["samples"] < 5 and time.monotonic() < deadline:
        time.sleep(0.002)
    tr.stop()
    assert n["samples"] >= 5
    assert n["init"] == 1 and n["shutdown"] == 1


def test_corridor_sampler_runs_without_nvml(monkeypatch):
    from flliper.srt.mem_ledger import corridor_trace as ct
    from flliper.srt.registry import nvml as registry_nvml

    def nope():
        raise registry_nvml.NvmlUnavailableError("no driver")

    monkeypatch.setattr(registry_nvml, "_pynvml", nope)
    assert ct._hold_nvml() is None
    tr = ct.CorridorTrace(period_ms=1)
    seen = threading.Event()
    monkeypatch.setattr(tr, "sample_once", seen.set)
    tr.start()
    assert seen.wait(5.0)
    tr.stop()
