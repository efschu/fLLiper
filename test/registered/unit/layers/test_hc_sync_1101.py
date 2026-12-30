# SPDX-License-Identifier: Apache-2.0
"""formhp-hcsync-1101: the fused HC read's phase synchronisation (FLLIPER_FORMHP_HC_SYNC) -- acquire-load polling instead of the RMW poll,
per-branch A -> B and per-256-column-tile C -> D dependency counters instead of the global ones, fewer down blocks per phase-B item at
<= 4 rows -- changes NO value.

Pinned (CPU only):
(1) interpreter: ``sync=True`` is within the tolerance of to ``sync=False`` for every output -- FP8 and BF16 mixers, rows 1 / 2 / 4 / 8 / 48, with and
    without a pending combine, attention and FFN read (router K splits 1 / 2, gate loop / DFAST), csplit / rowchunk on and off -- and every
    counter word (per-branch 16.., per-tile 32..) is back at 0 afterwards;
(2) the switch / the verdict: ``resolve_sync`` (explicit wins; else the switch AND the self-test verdict), ``sync_bgroup`` only ever lowers
    the group size, ``sync_selftest`` fails a variant that differs;
(3) sm_120 AND sm_86: every synced variant (acquire polling = ``ld.acquire.gpu`` inline PTX) compiles through ptxas.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import ast
import subprocess
import sys
import textwrap

import torch

from flliper.srt.layers import hc_read_fused as hr
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=900, suite="base-a-test-cpu")

_PY = hr.__file__.rsplit("/flliper/", 1)[0]

_MK = """
import torch
from flliper.srt.layers import hc_read_fused as hr
DT = torch.bfloat16
def q(w):
    s = (w.abs().amax(1) / 448.0).float()
    return (w / s[:, None]).to(torch.float8_e4m3fn), s
def mk(hc, h, L, NE, seed):
    g = torch.Generator().manual_seed(seed)
    d = hc * h
    wd32, wu32 = torch.randn(L, d, generator=g) * 0.05, torch.randn(d, L, generator=g) * 0.3
    wd8, sd = q(wd32)
    wu8, su = q(wu32)
    nw = (torch.randn(d, generator=g) * 0.1).to(DT)
    wi = (torch.randn(hc, d, generator=g) * 0.02).to(DT)
    wr = (torch.randn(NE, h, generator=g) * 0.05).to(DT)
    wg = (torch.randn(1, h, generator=g) * 0.05).to(DT)
    mixers = [("fp8", wd8, sd, wu8, su), ("bf16", wd32.to(DT), None, wu32.to(DT), None)]
    return g, nw, wi, wr, wg, mixers
"""


def _run(code: str, interpret: bool) -> str:
    env = {k: v for k, v in os.environ.items() if k != "TRITON_INTERPRET"}
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONPATH=_PY)
    if interpret:
        env["TRITON_INTERPRET"] = "1"
    p = subprocess.run([sys.executable, "-c", _MK + textwrap.dedent(code)], env=env, capture_output=True, text=True, timeout=3000)
    out = [l for l in p.stdout.splitlines() if l.startswith("RES ")]
    assert out, p.stdout[-2000:] + p.stderr[-3000:]
    return out[0][4:]


def test_synced_read_matches_the_base_read_within_tolerance_and_leaves_no_counter():
    res = _run("""
        hc, h, L, NE = 4, 512, 64, 64
        g, nw, wi, wr, wg, mixers = mk(hc, h, L, NE, 5)
        d = hc * h
        F = ("x", "mixed", "inj", "ids", "weights", "gate_sh", "logits")
        bad, n = [], 0
        for T in (1, 2, 4, 8, 48):
            for name, wd, sd_, wu, su_ in mixers:
                for pend in (False, True):
                    for router, rs, df in ((False, 1, False), (True, 1, False), (True, 2, True)):
                        for cs, rc in ((False, False), (True, True)):
                            if T in (2, 4) and (name == "bf16" or router):
                                continue
                            x = torch.randn(T, d, generator=g).to(DT)
                            p = hr.HcPending(torch.randn(T, h, generator=g).to(DT), torch.randn(T, hc, generator=g) * 2) if pend else None
                            kw = dict(router_w=wr, gate_w=wg, top_k=10, renormalize=True, router_splits=rs, dfast=df) if router else {}
                            hr.HcReadState.bgroup_ok = True
                            outs = []
                            # base, all levers, all levers again, then each lever ALONE (formb230o: they are timed one by one, any may serve):
                            # per-branch / per-tile waits only, the adaptive phase-B grouping only (the acquire polling is PTX: the card's)
                            for lev in ((False, None, None, None), (True, None, None, None), (True, None, None, None),
                                        (True, False, True, False), (True, False, False, True)):
                                # bgroup left unset: the resolved default (4 blocks per item) and the adaptive grouping act on it
                                o = hr.hc_read(x, p, nw, wd, sd_, wu, su_, wi, hc, h, 1e-6, sync=lev[0], sync_acq=lev[1], sync_br=lev[2], sync_bg=lev[3],
                                               csplit=cs, rowchunk=rc, native=True, **kw)
                                assert o is not None
                                outs.append([None if t is None else t.clone() for t in o])
                            n += 1
                            for a, b, what in ((0, 1, "base"), (1, 2, "twice"), (0, 3, "br only"), (0, 4, "bg only")):
                                ok_t, why_t, _w = hr.tol_named(F, outs[a], outs[b])   # ids + weights as one fact (review F4)
                                if not ok_t:
                                        bad.append((T, name, pend, router, rs, cs, what, why_t))
                            for ws in hr.HcReadState.work.values():
                                if int(ws["cnt"].count_nonzero()) != 0 or int(ws["arr"].count_nonzero()) != 0:
                                    bad.append((T, name, "counters", router, rs, cs))
        print("RES", [n, bad[:6]])
    """, interpret=True)
    n, bad = ast.literal_eval(res)
    assert n >= 50 and bad == [], bad


def test_sync_grouping_only_lowers_and_resolve_follows_switch_and_verdict(monkeypatch):
    assert hr.sync_bgroup(1, 4, 20) == 1 and hr.sync_bgroup(2, 4, 20) == 1
    assert hr.sync_bgroup(3, 4, 20) == 2 and hr.sync_bgroup(4, 4, 20) == 2
    assert hr.sync_bgroup(6, 4, 20) == 4 and hr.sync_bgroup(48, 4, 20) == 4
    assert hr.sync_bgroup(1, 1, 20) == 1                      # never raises a smaller group (bgroup off / refused stays 1)
    assert hr.sync_bgroup(3, 4, 21) == 4                      # the group must divide the down blocks
    st = hr.HcReadState
    old = st.sync_ok
    try:
        monkeypatch.setenv("FLLIPER_FORMHP_HC_SYNC", "1")
        st.sync_ok = None
        assert hr.sync_on() is True and hr.resolve_sync() is False       # on, not validated yet
        st.sync_ok = True
        assert hr.resolve_sync() is True
        monkeypatch.setenv("FLLIPER_FORMHP_HC_SYNC", "0")
        assert hr.sync_on() is False and hr.resolve_sync() is False
        assert hr.resolve_sync(True) is True                   # explicit wins
        monkeypatch.delenv("FLLIPER_FORMHP_HC_SYNC")
        assert hr.sync_on() is False                           # default OFF (formb230o: slower + displaced the QSA indexer's side stream)
        from flliper.srt.environ import envs

        assert bool(envs.FLLIPER_FORMHP_HC_SYNC.get()) is False
        st.sync_ok = False
        assert hr.resolve_sync() is False
    finally:
        st.sync_ok = old


def test_synced_launch_polls_with_acquire_only_on_the_card():
    assert hr._acq_launch(torch.zeros(1)) is False             # no card: no inline PTX


_COMPILE = """
    hc, h, L, NE = 4, 2560, 320, 256          # the NF geometry (hc_lowrank 320)
    from flliper.test import triton_compile_check as tcc
    g, nw, wi, wr, wg, mixers = mk(hc, h, L, NE, 1)
    hr._interpreting = lambda: True     # hc_read takes CPU tensors
    hr._acq_launch = lambda x: True     # ... and launches the acquire polling as on the card
    hr._pf_launch = lambda x: False
    out, tot, sy, bgs = [], 0, set(), set()
    for cc, native in ((120, True), (86, False)):     # e4m3 hardware conversion is sm_89+: sm_86 decodes in software (native False)
        with tcc.capture(hr, "_hc_read_kernel") as rec:
            for T in (1, 2, 48):
                for name, wd, sd_, wu, su_ in mixers:
                    for router in (False, True):
                        for cs in (False, True):
                            for bg in (None, False):
                                for rs in ((1, 5) if router else (1,)):
                                    for df in ((False, True) if router else (False,)):
                                        x = torch.randn(T, hc * h, generator=g).to(DT)
                                        p = hr.HcPending(torch.randn(T, h, generator=g).to(DT), torch.randn(T, hc, generator=g)) if T == 48 else None
                                        kw = dict(router_w=wr, gate_w=wg, top_k=10, renormalize=True, router_splits=rs, dfast=df) if router else {}
                                        hr.HcReadState.bgroup_ok = True
                                        # all levers everywhere; acquire only / waits only on one representative per kind (each is one more compile)
                                        levs = ((None, None, None), (True, False, False), (False, True, False)) if (T == 1 and cs and bg is None) \
                                            else ((None, None, None),)
                                        for lev in levs:
                                            try:
                                                hr.hc_read(x, p, nw, wd, sd_, wu, su_, wi, hc, h, 1e-6, native=native, csplit=cs, bgroup=bg, sync=True,
                                                           sync_acq=lev[0], sync_br=lev[1], sync_bg=lev[2], **kw)
                                            except Exception:
                                                pass
        for ln in rec:
            ln.kwargs["GT"] = True
        tot += len(rec)
        sy |= {(bool(ln.kwargs.get("SYNC")), bool(ln.kwargs.get("ACQ"))) for ln in rec}
        bgs |= {int(ln.kwargs.get("BG")) for ln in rec}
        res = tcc.compile_all(rec, cc=cc)
        bad = [(k, e) for k, e in res if e is not None]
        out.append([cc, len(res), [k + " -> " + e for k, e in bad][:3]])
    print("RES", [tot, sorted(sy), sorted(bgs), out])
"""


def test_every_synced_variant_compiles_for_sm120_and_sm86():
    res = _run(_COMPILE, interpret=False)
    n_launch, sy, bgs, out = ast.literal_eval(res)
    assert n_launch > 0 and sy == [(False, True), (True, False), (True, True)], (n_launch, sy)   # waits only / acquire only / all
    assert 1 in bgs and 4 in bgs, bgs                         # the adaptive grouping reaches 1 (T <= 2) and keeps 4 (T = 48)
    for cc, n_variants, bad in out:
        assert n_variants >= 20 and bad == [], (cc, n_variants, bad)


def test_variant_selftest_fails_a_synced_read_that_differs():
    res = _run("""
        import types
        hc, h, L = 4, 512, 64
        g, nw, wi, wr, wg, mixers = mk(hc, h, L, 64, 2)
        d = hc * h
        lin = lambda w: types.SimpleNamespace(weight=w, weight_scale=None)
        gr = types.SimpleNamespace(
            hc_count=hc, hidden_size=h,
            input_mix_weight_down=lin(mixers[1][1]), input_mix_weight_up=lin(mixers[1][3]),
            block_inject_weight=lin(wi),
            hc_norm=types.SimpleNamespace(variance_epsilon=1e-6, weight=nw),
        )
        ok_good, why_good = hr.sync_selftest(gr, None, rows=(1, 2, 4))     # the unmodified synced read passes the gate
        for ws in hr.HcReadState.work.values():                           # a foreign sticky error word (an expired wait of another read)
            ws["cnt"][6] = 1
        ok_dirty, why_dirty = hr.sync_selftest(gr, None, rows=(1,))
        clean_after = hr.counters_clean(torch.device("cpu"))[0]
        real = hr.hc_read
        def fake(x, pending, *a, **kw):
            o = real(x, pending, *a, **{k: v for k, v in kw.items() if k != "sync"})
            if o is not None and kw.get("sync"):
                o = o._replace(mixed=o.mixed + 1)
            return o
        hr.hc_read = fake
        ok_bad, why_bad = hr.sync_selftest(gr, None, rows=(1,))
        # review: once SYNC is LIVE (sync_ok True) a dirty state may be SYNC's own failure: never cleared silently -- SYNC goes off
        hr.HcReadState.sync_ok = True
        for ws in hr.HcReadState.work.values():
            ws["cnt"][6] = 1
        ok_live, why_live = hr.sync_selftest(gr, None, rows=(1,))
        sync_after_live = hr.HcReadState.sync_ok
        err_kept = any(int(ws["cnt"][6]) == 1 for ws in hr.HcReadState.work.values())    # the sync verdict returned before any clearing
        # ... and the same finding by ANOTHER variant's self-test (csplit runs before the FFN sync test): SYNC off, that variant judged on
        hr.HcReadState.sync_ok = True
        for ws in hr.HcReadState.work.values():
            ws["cnt"][6] = 1
        ok_cs, why_cs = hr.csplit_selftest(gr, None, rows=(1,))
        sync_after_cs = hr.HcReadState.sync_ok
        print("RES", [ok_good, why_good, ok_bad, why_bad, ok_dirty, why_dirty, clean_after, ok_live, why_live, sync_after_live, err_kept,
                      ok_cs, why_cs, sync_after_cs])
    """, interpret=True)
    (ok_good, why_good, ok_bad, why_bad, ok_dirty, why_dirty, clean_after, ok_live, why_live, sync_after_live, err_kept, ok_cs, why_cs,
     sync_after_cs) = ast.literal_eval(res)
    assert ok_good is True, why_good
    assert ok_bad is False and "sync vs base" in why_bad, why_bad
    # review: a counter state that was dirty BEFORE the launches is named and cleared, not attributed to the variant (SYNC stays on)
    assert ok_dirty is True and "dirty BEFORE the sync launches" in why_dirty and "cleared, not attributed" in why_dirty, why_dirty
    assert clean_after is True
    assert ok_live is False and "a live SYNC read left the counters dirty" in why_live and sync_after_live is False and err_kept is True
    assert ok_cs is True and sync_after_cs is False and "SYNC switched OFF" in why_cs, (ok_cs, why_cs, sync_after_cs)


def test_int8_group_mixers_synced_read_matches_the_base_read_within_tolerance():
    """Review: the WI8 form (int8 codes [N, K] + [N, K / G] scales, int4 AutoRound's hyper-connection mixers) takes the same synced waits."""
    res = _run("""
        hc, h, L, NE, G = 4, 512, 64, 64, 64
        g = torch.Generator().manual_seed(9)
        d = hc * h
        qd = torch.randint(-127, 128, (L, d), generator=g, dtype=torch.int32).to(torch.int8)
        qu = torch.randint(-127, 128, (d, L), generator=g, dtype=torch.int32).to(torch.int8)
        sd = torch.pow(2.0, -torch.randint(9, 13, (L, d // G), generator=g).float()).to(DT)
        su = torch.pow(2.0, -torch.randint(7, 11, (d, L // G), generator=g).float()).to(DT)
        nw = (torch.randn(d, generator=g) * 0.1).to(DT)
        wi = (torch.randn(hc, d, generator=g) * 0.02).to(DT)
        wr = (torch.randn(NE, h, generator=g) * 0.05).to(DT)
        wg = (torch.randn(1, h, generator=g) * 0.05).to(DT)
        F = ("x", "mixed", "inj", "ids", "weights", "gate_sh", "logits")
        bad, n = [], 0
        hr.HcReadState.bgroup_ok = True
        for T in (1, 4, 48):
            for pend in (False, True):
                for router, rs in ((False, 1), (True, 2)):
                    x = torch.randn(T, d, generator=g).to(DT)
                    p = hr.HcPending(torch.randn(T, h, generator=g).to(DT), torch.randn(T, hc, generator=g) * 2) if pend else None
                    kw = dict(router_w=wr, gate_w=wg, top_k=10, renormalize=True, router_splits=rs) if router else {}
                    outs = []
                    for on in (False, True):
                        o = hr.hc_read(x, p, nw, qd, sd, qu, su, wi, hc, h, 1e-6, sync=on, csplit=True, rowchunk=True, native=True, **kw)
                        assert o is not None, "WI8 declined"
                        outs.append([None if t is None else t.clone() for t in o])
                    n += 1
                    ok_t, why_t, _w = hr.tol_named(F, outs[0], outs[1])   # ids + weights as one fact (review F4)
                    if not ok_t:
                            bad.append((T, pend, router, why_t))
                    ok, why = hr.counters_clean(torch.device("cpu"))
                    if not ok:
                        bad.append((T, "counters", why))
        print("RES", [n, bad[:6]])
    """, interpret=True)
    n, bad = ast.literal_eval(res)
    assert n == 12 and bad == [], bad


def test_levers_resolve_from_the_timed_verdict_and_never_run_untimed(monkeypatch):
    """formb230o: all three levers on were SLOWER (attention read +4-5 us). Where no timed verdict exists the base form runs; the verdict is per
    read kind and rows class; an explicit ``sync`` / sub-lever argument (the self-test, the timing) overrides."""
    st = hr.HcReadState
    old = (st.sync_ok, dict(st.sync_cfg))
    monkeypatch.setenv("FLLIPER_FORMHP_HC_SYNC", "1")                         # the switch is default OFF now
    try:
        st.sync_cfg.clear()
        st.sync_ok = True
        assert hr.sync_levers(False, 1) == (False, False, False)              # validated but not timed: the base form
        st.sync_cfg[(False, 1)] = (False, True, False)
        st.sync_cfg[(True, 8)] = (True, True, True)
        assert hr.sync_levers(False, 1) == (False, True, False) and hr.sync_levers(True, 1) == (False, False, False)
        assert hr.sync_levers(True, 5) == (True, True, True) and hr.sync_levers(True, 8) == (True, True, True)   # rows class 8 covers 2..8
        assert hr.sync_levers(True, 9) == (False, False, False)               # class 16: no verdict
        assert hr.sync_levers(False, 1, sync=True) == (True, True, True)      # explicit: every lever (the bit self-test)
        assert hr.sync_levers(False, 1, sync=True, acq=False) == (False, True, True)
        assert hr.sync_levers(False, 1, sync=False) == (False, False, False)
        assert hr.sync_levers(False, 1, bg=True) == (False, True, True)  # a sub-lever alone overrides its own lever
        st.sync_ok = None
        assert hr.sync_levers(False, 1) == (False, False, False)              # not validated: off whatever the verdict says
        st.sync_ok = True
        assert [hr.rows_class(t) for t in (1, 2, 8, 9, 16, 17, 48, 49, 64)] == [1, 8, 8, 16, 16, 48, 48, 64, 64]
        monkeypatch.setenv("FLLIPER_FORMHP_HC_SYNC", "0")
        assert hr.sync_levers(False, 1) == (False, False, False)              # the switch off: the base form whatever the verdict says
    finally:
        st.sync_ok = old[0]
        st.sync_cfg.clear()
        st.sync_cfg.update(old[1])


def test_the_timed_pick_takes_a_combination_only_if_clearly_faster_than_the_base():
    P = hr.pick_sync_combo
    base = (False, False, False)
    assert P(100.0, [((True, True, True), 99.0)]) == base                     # 1 % is noise
    assert P(100.0, [((True, True, True), 140.0)]) == base                    # slower (formb230o attention: +4-5 us on 27)
    assert P(100.0, [((True, True, True), 130.0), ((False, True, False), 90.0), ((True, False, False), 95.0)]) == (False, True, False)
    assert P(100.0, []) == base


def test_sync_combos_skip_the_grouping_lever_where_it_changes_nothing():
    c1 = hr.sync_combos(1, 20, 4)           # bs1: the grouping acts (4 -> 1)
    c48 = hr.sync_combos(48, 20, 4)         # bs48: it does not
    assert len(c1) == 7 and (True, True, True) in c1 and (False, False, True) in c1
    assert len(c48) == 3 and all(not g for _a, _b, g in c48)
    assert hr.sync_combos(1, 20, 1) == [(True, False, False), (False, True, False), (True, True, False)] or len(hr.sync_combos(1, 20, 1)) == 3


def test_sync_tune_times_nothing_without_a_card():
    import types

    z = lambda *s: torch.zeros(*s, dtype=torch.bfloat16)                      # noqa: E731
    gr = types.SimpleNamespace(hc_count=4, hidden_size=16, input_mix_weight_down=types.SimpleNamespace(weight=z(16, 64), weight_scale=None),
                               input_mix_weight_up=types.SimpleNamespace(weight=z(64, 16), weight_scale=None),
                               block_inject_weight=types.SimpleNamespace(weight=z(4, 64)), hc_norm=types.SimpleNamespace(variance_epsilon=1e-6, weight=z(64)))
    n, why = hr.sync_tune(gr, None)
    assert n == 0 and "no card" in why and not hr.HcReadState.sync_cfg


def test_sync_stamps_keep_their_order_with_the_counters_that_replace_the_global_ones():
    """The A / C stamps now come from the per-branch / per-tile counters (atomic max of the last arrivers): start < A < B < C (< D) < end still."""
    res = _run("""
        import torch
        from flliper.srt.layers import hc_read_fused as hr
        hc, h, L, NE = 4, 512, 64, 64
        g, nw, wi, wr, wg, mixers = mk(hc, h, L, NE, 3)
        name, wd, sd_, wu, su_ = mixers[0]
        x = torch.randn(6, hc * h, generator=g).to(DT)
        sa = hr.clock_slot("model.layers.3.attn_hyper_connection", "cpu")
        sf = hr.clock_slot("model.layers.3.mlp_hyper_connection", "cpu")
        out = []
        for sync in (False, True):
            hr.HcClock.stamps.zero_()
            hr.HcClock.flag.fill_(1)
            oa = hr.hc_read(x, None, nw, wd, sd_, wu, su_, wi, hc, h, 1e-6, native=False, clock_slot=sa, sync=sync, sync_acq=False)
            of = hr.hc_read(x, None, nw, wd, sd_, wu, su_, wi, hc, h, 1e-6, native=False, clock_slot=sf, sync=sync, sync_acq=False,
                            router_w=wr, gate_w=wg, top_k=10, renormalize=True)
            hr.HcClock.flag.fill_(0)
            st = hr.HcClock.stamps.tolist()
            A, F = st[sa][:6], st[sf][:6]
            out.append([A[0] < A[1] < A[2] < A[3] < A[5], A[4] == 0, F[0] < F[1] < F[2] < F[3] < F[4] < F[5],
                        hr.counters_clean(torch.device("cpu"))[0]])
        print("RES", out)
    """, interpret=True)
    assert ast.literal_eval(res) == [[True, True, True, True], [True, True, True, True]]


def test_dirty_counters_during_the_lever_timing_switch_sync_off_clear_and_drop_that_kinds_verdicts():
    """Review: a combination refused for dirty counters must not let the other combinations, the measurements and the live reads run on them."""
    st = hr.HcReadState
    key = ("cpu", 16, 64, 64, 0, torch.bfloat16)
    old = (st.sync_ok, dict(st.sync_cfg), dict(st.work))
    try:
        st.work.clear()
        st.work[key] = dict(cnt=torch.zeros(64, dtype=torch.int32), arr=torch.zeros(8, dtype=torch.int32), arrc=torch.zeros(8, dtype=torch.int32))
        st.work[key]["cnt"][6] = 1
        st.work[key]["cnt"][20] = 3
        st.sync_ok = True
        st.sync_cfg.clear()
        st.sync_cfg[(False, 1)] = (True, True, True)
        st.sync_cfg[(True, 8)] = (False, True, False)
        line = hr._sync_off_on_dirty(("attn",), torch.device("cpu"), hr._DirtyCounters("x"))
        assert st.sync_ok is False and "ABORTED" in line and "SYNC OFF" in line
        assert int(st.work[key]["cnt"].count_nonzero()) == 0                 # cleared (and named in the log line above, never silently)
        assert (False, 1) not in st.sync_cfg and (True, 8) in st.sync_cfg    # only the aborted kind's verdicts are dropped
        assert hr.sync_levers(True, 8) == (False, False, False)              # SYNC is off: nothing runs on the verdict that is left
    finally:
        st.sync_ok = old[0]
        st.sync_cfg.clear()
        st.sync_cfg.update(old[1])
        st.work.clear()
        st.work.update(old[2])
