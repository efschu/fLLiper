"""formhp-hcphases-1101: the boot-timed, within the tolerance scheduling alternatives of the fused HC read (phase-B down blocks per item, warps, split phase C,
row-chunked dots, L2 prefetch) -- per read kind and rows class, the base form the fallback, FORMHP-HC-READ-PHASES-TUNE / -LIVE.

Pinned: (1) every alternative is within the tolerance of to the base form under the interpreter (attention + FFN read, FP8 + BF16 mixers, pending combine), no counter
left behind; (2) the verdict reaches the launch (BG / num_warps / CSPLIT / RC / PF constexprs) and an explicit argument wins over it, the per-lever and
global switches switch it off; (3) the descent's pure parts (candidates, the 3 % rule, the cumulative winner); (4) no card = nothing timed; dirty counters
abort the timing and drop that kind's verdicts; (5) the live effect line; (6) sm_120 AND sm_86: every alternative (BG 1/2/4/8, num_warps 2/4/8, PF) compiles.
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




def test_every_alternative_is_within_the_tolerance_of_the_base_read_and_leaves_no_counter():
    res = _run("""
        hc, h, L, NE = 4, 512, 128, 64                    # nb = 8 down blocks: BG 1 / 2 / 4 / 8 all divide
        g, nw, wi, wr, wg, mixers = mk(hc, h, L, NE, 7)
        d = hc * h
        F = ("x", "mixed", "inj", "ids", "weights", "gate_sh", "logits")
        bad, n = [], 0
        # formhp-p2b-1107: judged by the tolerance, so the row-chunked dots and their chunk heights are in the list too
        alts = [dict(ph_bg=1), dict(ph_bg=2), dict(ph_bg=8), dict(ph_nw=8), dict(ph_nw=2), dict(csplit=False), dict(csplit=True),
                dict(rowchunk=False), dict(rowchunk=True), dict(rowchunk=True, ph_rm=32), dict(rowchunk=True, ph_rm=64), dict(prefetch=True),
                dict(ph_bg=2, csplit=True, ph_nw=8)]
        hr.HcReadState.bgroup_ok = True
        for T in (1, 48):
            for name, wd, sd_, wu, su_ in mixers:
                for pend in (False, True):
                    for router in (False, True):
                        x = torch.randn(T, d, generator=g).to(DT)
                        p = hr.HcPending(torch.randn(T, h, generator=g).to(DT), torch.randn(T, hc, generator=g) * 2) if pend else None
                        kw = dict(router_w=wr, gate_w=wg, top_k=10, renormalize=True, router_splits=1) if router else {}
                        base = hr.hc_read(x, p, nw, wd, sd_, wu, su_, wi, hc, h, 1e-6, native=True, ph=False, **kw)
                        assert base is not None
                        bo = [None if t is None else t.clone() for t in base]
                        for alt in alts:
                            o = hr.hc_read(x, p, nw, wd, sd_, wu, su_, wi, hc, h, 1e-6, native=True, ph=False, **alt, **kw)
                            assert o is not None
                            n += 1
                            ok_t, why_t, _w = hr.tol_named(F, bo, o)   # ids + weights as one fact (review F4)
                            if not ok_t:
                                    bad.append((T, name, pend, router, alt, why_t))
                        for ws in hr.HcReadState.work.values():
                            if int(ws["cnt"].count_nonzero()) != 0 or int(ws["arr"].count_nonzero()) != 0 or int(ws["arrc"].count_nonzero()) != 0:
                                bad.append((T, name, "counters", router))
        print("RES", [n, bad[:6]])
    """, interpret=True)
    n, bad = ast.literal_eval(res)
    assert n >= 70 and bad == [], bad


_KW_PROBE = """
    import os
    hc, h, L, NE = 4, 512, 128, 64
    g, nw, wi, wr, wg, mixers = mk(hc, h, L, NE, 3)
    name, wd, sd_, wu, su_ = mixers[0]
    seen = []
    real = hr._hc_read_kernel
    class Rec:
        def __getitem__(self, grid):
            def call(*a, **k):
                seen.append({kk: k.get(kk) for kk in ("BG", "CSPLIT", "RC", "RCM", "PF", "num_warps")})
                return real[grid](*a, **k)
            return call
    hr._hc_read_kernel = Rec()
    def go(T, router=False, **kw):
        x = torch.randn(T, hc * h, generator=g).to(DT)
        rk = dict(router_w=wr, gate_w=wg, top_k=10, renormalize=True, router_splits=1) if router else {}
        seen.clear()
        assert hr.hc_read(x, None, nw, wd, sd_, wu, su_, wi, hc, h, 1e-6, native=True, **kw, **rk) is not None
        return dict(seen[-1])
    out = {}
    hr.HcReadState.bgroup_ok = True
    def sig(T, router=False):
        s_, b_, k_ = hr._down_order(T, L, hc * h)
        return hr.phase_sig(router, hr._p2(T), s_, k_, b_)
    out["base"] = go(8)
    hr.HcReadState.phases_cfg[sig(8)] = {"bg": 2, "nw": 8, "cs": True, "rc": True, "pf": False}
    hr.HcReadState.phases_cfg[sig(48, True)] = {"bg": 1}
    out["verdict"] = go(8)                                  # the timed shape, attention read
    out["other_cell"] = go(8, router=True)                  # the FFN read of the same rows: no verdict -> base
    out["ffn48"] = go(48, router=True)                      # the FFN read's timed shape
    out["other_rows"] = [(T, sig(T) == sig(8), go(T)["BG"]) for T in (1, 2, 4, 16, 17, 32, 40)]   # other row counts: the verdict only where the SHAPE is the same
    out["sig8_rp"] = sig(8)[1]
    out["explicit_wins"] = go(8, ph_bg=8, ph_nw=4, csplit=False)
    out["ph_false"] = go(8, ph=False)
    hr.HcReadState.phases_cfg[sig(48)] = {"rc": True, "rm": 32}                   # formhp-p2b-1107: the chunk height of the row-chunked dots
    out["rm32"] = go(48)
    out["rm_explicit"] = go(48, ph_rm=64)
    out["rm_tile_cap"] = go(8, ph_rm=64, rowchunk=True)                           # never above the padded tile (T=8 -> 16 rows)
    hr.HcReadState.phases_cfg[sig(48)] = {"rc": False, "rm": 32}
    out["rm_without_chunking"] = go(48)                                           # no chunking: the height is 16 (no second compile of a variant that ignores it)
    hr.HcReadState.phases_cfg.pop(sig(48), None)
    out["rm_base"] = go(48)
    os.environ["FLLIPER_FORMHP_HC_PH_BG"] = "0"
    out["bg_switch_off"] = go(8)
    os.environ["FLLIPER_FORMHP_HC_PHASES_TUNE"] = "0"
    out["all_off"] = go(8)
    print("RES", out)
"""


def test_the_verdict_reaches_the_launch_an_explicit_argument_wins_and_the_switches_turn_it_off():
    res = _run(_KW_PROBE, interpret=True)
    o = ast.literal_eval(res)
    assert o["base"]["BG"] == 4 and o["base"]["num_warps"] == 4
    assert (o["verdict"]["BG"], o["verdict"]["num_warps"], o["verdict"]["CSPLIT"], o["verdict"]["RC"]) == (2, 8, True, True)
    assert o["other_cell"]["BG"] == 4 and o["other_cell"]["num_warps"] == 4                # no verdict for the FFN read of those rows
    assert o["ffn48"]["BG"] == 1
    # a row count whose compile shape differs from the timed one NEVER gets the verdict (review: class 8 covered T 2..8, class 48 covered T 17..48)
    for T, same_shape, bg in o["other_rows"]:
        assert bg == (2 if same_shape else 4), (T, same_shape, bg)
    assert o["rm32"]["RC"] is True and o["rm32"]["RCM"] == 32 and o["rm_explicit"]["RCM"] == 64 and o["rm_tile_cap"]["RCM"] == 16
    assert o["rm_without_chunking"]["RC"] is False and o["rm_without_chunking"]["RCM"] == 16 and o["rm_base"]["RCM"] == 16
    assert o["explicit_wins"]["BG"] == 8 and o["explicit_wins"]["num_warps"] == 4 and o["explicit_wins"]["CSPLIT"] is False
    assert o["ph_false"]["BG"] == 4 and o["ph_false"]["num_warps"] == 4
    assert o["bg_switch_off"]["BG"] == 4 and o["bg_switch_off"]["num_warps"] == 8          # the BG lever off: its part of the verdict is ignored
    assert o["all_off"]["BG"] == 4 and o["all_off"]["num_warps"] == 4                       # the global switch: the base form


def test_candidates_the_three_percent_rule_and_the_cumulative_winner(monkeypatch):
    base = dict(bg=4, nw=4, cs=True, rc=True, pf=False)
    c = hr.phases_candidates(base, 32, True, True)
    assert c == [("bg", 1), ("bg", 2), ("bg", 8), ("nw", 8), ("cs", False), ("rc", False), ("rm", 32), ("rm", 64), ("pf", True)]
    assert ("bg", 8) not in hr.phases_candidates(base, 20, True, True)                     # 20 blocks: 8 does not divide
    off = dict(bg=4, nw=4, cs=False, rc=False, pf=False)
    assert ("cs", True) not in hr.phases_candidates(off, 32, False, False)                 # turning an unvalidated lever ON is not offered
    assert ("cs", True) in hr.phases_candidates(off, 32, True, True)
    monkeypatch.setenv("FLLIPER_FORMHP_HC_PH_NW", "0")
    assert all(k != "nw" for k, _v in hr.phases_candidates(base, 32, True, True))
    monkeypatch.setenv("FLLIPER_FORMHP_HC_PH_RM", "0")
    assert all(k != "rm" for k, _v in hr.phases_candidates(base, 32, True, True))                 # the chunk height lever has its own switch
    monkeypatch.delenv("FLLIPER_FORMHP_HC_PH_RM")
    assert all(k != "rm" for k, _v in hr.phases_candidates(dict(base, rc=False), 32, True, False))   # no chunk height without the chunking validated
    # the descent: only a step >= 3 % faster than the current best is kept, cumulatively
    best, t = hr.pick_phases(100.0, [({"bg": 2}, 98.0), ({"bg": 2, "nw": 8}, 90.0), ({"bg": 2, "nw": 8, "pf": True}, 89.0)])
    assert best == {"bg": 2, "nw": 8} and t == 90.0                                        # 98 (2 %) is not taken by itself, 90 is; 89 adds < 3 %
    best, t = hr.pick_phases(100.0, [({"bg": 2}, 99.0)])
    assert best is None and t == 100.0                                                     # base form wins


def test_phases_tune_times_nothing_without_a_card_and_dirty_counters_abort_and_drop_the_kinds_verdicts():
    import types

    z = lambda *s: torch.zeros(*s, dtype=torch.bfloat16)                      # noqa: E731
    gr = types.SimpleNamespace(hc_count=4, hidden_size=16, input_mix_weight_down=types.SimpleNamespace(weight=z(16, 64), weight_scale=None),
                               input_mix_weight_up=types.SimpleNamespace(weight=z(64, 16), weight_scale=None),
                               block_inject_weight=types.SimpleNamespace(weight=z(4, 64)), hc_norm=types.SimpleNamespace(variance_epsilon=1e-6, weight=z(64)))
    st = hr.HcReadState
    n, why = hr.phases_tune(gr, None)
    assert n == 0 and "no card" in why and not st.phases_cfg
    key = ("cpu", 16, 64, 64, 0, torch.bfloat16)
    old = (dict(st.phases_cfg), dict(st.work))
    try:
        st.work.clear()
        st.work[key] = dict(cnt=torch.zeros(64, dtype=torch.int32), arr=torch.zeros(8, dtype=torch.int32), arrc=torch.zeros(8, dtype=torch.int32))
        st.work[key]["cnt"][6] = 1
        st.phases_cfg.clear()
        st.phases_cfg[(False, 16, 8, 2048, 256)] = {"bg": 2}
        st.phases_cfg[(True, 64, 8, 2048, 256)] = {"nw": 8}
        line = hr._phases_off_on_dirty(("attn",), torch.device("cpu"), hr._DirtyCounters("x"))
        assert "ABORTED" in line and int(st.work[key]["cnt"].count_nonzero()) == 0
        assert (False, 16, 8, 2048, 256) not in st.phases_cfg and (True, 64, 8, 2048, 256) in st.phases_cfg
    finally:
        st.phases_cfg.clear()
        st.phases_cfg.update(old[0])
        st.work.clear()
        st.work.update(old[1])


def test_the_live_effect_line_names_the_neighbours_in_the_first_windows(caplog):
    import logging

    st = hr.HcReadState
    old = dict(st.phases_cfg)
    try:
        st.phases_cfg.clear()
        st.phases_cfg[(False, 64, 4, 4096, 256)] = {"bg": 1, "pf": True}
        hr._LIVE_WINDOWS[0] = 0
        with caplog.at_level(logging.INFO):
            for _ in range(6):
                hr.phases_live_note(0, {"attn_block.indexer_join": 248.5, "attn_block.attn": 155.0, "gdn_block.core": 34.5})
            hr.phases_live_note(1, {"attn_block.indexer_join": 1.0})
        lines = [r.getMessage() for r in caplog.records if "PHASES-LIVE" in r.getMessage()]
        assert len(lines) == 2 and "window=1" in lines[0] and "window=4" in lines[1]       # the first and a settled window, rank 0 only
        assert "attn_block.indexer_join=248.5" in lines[0] and "attn/rp64/s4" in lines[0] and "ffn" not in lines[0]
    finally:
        st.phases_cfg.clear()
        st.phases_cfg.update(old)


_COMPILE_PH = """
    hc, h, L, NE = 4, 2560, 320, 256
    from flliper.test import triton_compile_check as tcc
    g, nw, wi, wr, wg, mixers = mk(hc, h, L, NE, 1)
    hr._interpreting = lambda: True
    hr._pf_launch = lambda x: False
    out, tot, seen = [], 0, set()
    for cc, native in ((120, True), (86, False)):
        hr._pf_force = (lambda x, want: bool(want)) if cc >= 90 else (lambda x, want: False)   # PF = cp.async.bulk.prefetch: sm_90+ only (hr._pf_arch_ok)
        with tcc.capture(hr, "_hc_read_kernel") as rec:
            for T in (8, 48):
                for name, wd, sd_, wu, su_ in mixers:
                    for router in (False, True):
                        x = torch.randn(T, hc * h, generator=g).to(DT)
                        kw = dict(router_w=wr, gate_w=wg, top_k=10, renormalize=True, router_splits=1) if router else {}
                        hr.HcReadState.bgroup_ok = True
                        # nb = 20 down blocks: BG 1 / 2 / 4 (8 does not divide 20 and is refused by hc_read -> the base BG); one compile per variant
                        for alt in (dict(ph_bg=1), dict(ph_bg=2), dict(ph_bg=4, ph_nw=8), dict(ph_nw=2), dict(prefetch=True), dict(csplit=False, rowchunk=False),
                                    dict(csplit=True, rowchunk=True, ph_bg=2, ph_nw=8, prefetch=True),
                                    dict(rowchunk=True, ph_rm=32), dict(rowchunk=True, ph_rm=64, csplit=True)):   # formhp-p2b-1107: chunk heights 32 / 64
                            try:
                                hr.hc_read(x, None, nw, wd, sd_, wu, su_, wi, hc, h, 1e-6, native=native, ph=False, **alt, **kw)
                            except Exception:
                                pass
        for ln in rec:
            ln.kwargs["GT"] = True
        tot += len(rec)
        seen |= {(int(ln.kwargs.get("BG")), int(ln.kwargs.get("num_warps", 4)), bool(ln.kwargs.get("PF"))) for ln in rec}
        res = tcc.compile_all(rec, cc=cc)
        bad = [(k, e) for k, e in res if e is not None]
        out.append([cc, len(res), [k + " -> " + e for k, e in bad][:3]])
    print("RES", [tot, sorted(seen), out])
"""


def test_the_prefetch_lever_is_refused_below_sm90(monkeypatch):
    class _X:
        is_cuda = True
        device = "cuda:0"

    monkeypatch.setattr(hr, "_interpreting", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d=None: (8, 6))
    assert hr._pf_force(_X(), True) is False
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d=None: (12, 0))
    assert hr._pf_force(_X(), True) is True and hr._pf_force(_X(), False) is False


def test_every_phases_alternative_compiles_for_sm120_and_sm86():
    res = _run(_COMPILE_PH, interpret=False)
    n_launch, seen, out = ast.literal_eval(res)
    assert n_launch > 0
    assert {b for b, _w, _p in seen} >= {1, 2, 4} and {w for _b, w, _p in seen} >= {2, 4, 8} and any(p for _b, _w, p in seen), seen
    for cc, n_variants, bad in out:
        assert n_variants >= 12 and bad == [], (cc, n_variants, bad)


def test_a_shape_without_a_verdict_gets_the_base_form_and_the_key_is_the_compile_shape():
    st = hr.HcReadState
    old = dict(st.phases_cfg)
    try:
        st.phases_cfg.clear()
        st.phases_cfg[hr.phase_sig(False, 16, 8, 2048, 256)] = {"bg": 2, "nw": 8}
        assert hr.phases_levers(False, 16, 8, 2048, 256) == {"bg": 2, "nw": 8}
        assert hr.phases_levers(False, 16, 4, 2048, 256) == {}          # same padded rows, another split: another kernel
        assert hr.phases_levers(False, 32, 8, 2048, 256) == {}          # another padded row count
        assert hr.phases_levers(True, 16, 8, 2048, 256) == {}           # the FFN read is its own kind
        assert hr.phases_levers(False, 16, 8, 2048, 256, ph=False) == {}
    finally:
        st.phases_cfg.clear()
        st.phases_cfg.update(old)


def test_the_boot_budget_and_the_row_list_cover_the_live_decode_rows(monkeypatch):
    import inspect

    assert hr.phases_budget_s() == 150.0
    monkeypatch.setenv("FLLIPER_FORMHP_HC_PHASES_BUDGET_S", "7")
    assert hr.phases_budget_s() == 7.0
    assert set(hr.PH_TUNE_ROWS) >= {8, 16, 24, 32, 40, 48}             # 8 rows per seat, 1..6 seats
    src = inspect.getsource(hr.phases_tune)
    assert "BUDGET" in src and "done_sigs" in src and "phases_spent_s" in src
