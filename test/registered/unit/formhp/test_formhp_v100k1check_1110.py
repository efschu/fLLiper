# SPDX-License-Identifier: Apache-2.0
"""v100k1check-1110: the K1CHK frame ``v100_k1_check_1110.py`` (steps as a list, per card, SIGALRM per step, Xid after EVERY step, ``K1CHK`` lines, a FAIL does NOT end the card) -- written
and dry-run on the CPU, never on a GPU by this strand. Step 2 adds the finding steps layers / rounds / amp and the Env extensions (acts rnd+amp, poison, rnd, configure). Every ``--fault`` must
turn the result into FAIL (or Xid / timeout) at the step that owns it; an ok line for the untouched steps must stay there (the card keeps running after a FAIL)."""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

import ast
import importlib.util
import os
import pathlib
import subprocess
import sys
import types

import pytest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

HERE = pathlib.Path(__file__).parent
TOOL_PY = HERE / "v100_k1_check_1110.py"
_SPEC = importlib.util.spec_from_file_location("v100_k1_check_1110", str(TOOL_PY))
K1 = importlib.util.module_from_spec(_SPEC)
sys.modules["v100_k1_check_1110"] = K1
_SPEC.loader.exec_module(K1)

SMALL = ["--fake-layers", "4", "--fake-experts", "8", "--rounds", "3"]


def _run(*args):
    r = subprocess.run([sys.executable, "-I", str(TOOL_PY), "--dry-run", *SMALL, *args], capture_output=True, text=True, timeout=300)
    return r.returncode, r.stdout


# ---- (9a) compare / verdict: the formula of _check_grouped (formhp_v100_experts.py lines 998-1003), as a pure function -------------------------------------------------------------------------

def test_compare_identical_input_is_zero_and_clean():
    import torch
    ref = torch.randn(8, 64)
    c = K1.compare(ref.clone(), ref)
    assert c["rel_tok_max"] == 0.0 and c["nonfinite"] == 0 and not c["ref_zero"] and c["rel_all"] == 0.0
    assert K1.verdict(c, 2e-2)


def test_compare_names_the_worst_token():
    import torch
    torch.manual_seed(7)
    ref = torch.randn(6, 64)
    got = ref.clone()
    got[2] = got[2] * 1.9
    assert K1.compare(got, ref)["worst_tok"] == 2


def test_compare_nan_counts_nonfinite_and_the_verdict_refuses():
    import torch
    ref = torch.randn(8, 64)
    got = ref.clone()
    got[0, 0] = float("nan")
    c = K1.compare(got, ref)
    assert c["nonfinite"] >= 1 and not K1.verdict(c, 2e-2)


def test_compare_1_5x_fails_the_limit_and_5e_minus4_noise_passes_it():
    import torch
    ref = torch.randn(8, 64)
    assert not K1.verdict(K1.compare(ref * 1.5, ref), 2e-2)
    gen = torch.Generator().manual_seed(11)
    n = torch.randn(ref.shape, generator=gen)
    n = n / n.norm(dim=1, keepdim=True) * ref.norm(dim=1, keepdim=True) * 5e-4
    assert K1.verdict(K1.compare(ref + n, ref), 2e-2)


# ---- (1) healthy dry-run: all four steps ok, no FINDING anywhere -----------------------------------------------------------------------------------

def test_the_dry_run_passes_all_steps_with_the_contract_lines():
    rc, out = _run()
    assert rc == 0, out
    lines = [ln for ln in out.splitlines() if ln]
    assert lines[-1] == "K1CHK RESULT PASS"
    assert all(ln.startswith("K1CHK ") for ln in lines), out
    for s in ("arm", "layers", "rounds", "experts", "graph", "amp"):
        assert any(ln.startswith(f"K1CHK step={s} card=r3 ok ") for ln in lines), out
    assert not any(" FINDING" in ln or " WARN" in ln for ln in lines), out
    assert sum(1 for ln in lines if ln.startswith("K1CHK detail experts layer=")) == 4, out
    assert sum(1 for ln in lines if ln.startswith("K1CHK detail graph rows=")) == 3, out         # rows 64/48/32, all >= min_t
    summ = next(ln for ln in lines if ln.startswith("K1CHK SUMMARY card=r3 result=PASS"))
    for k in ("layers_fail=0", "cells_fail=0", "rounds=3", "rounds_fail=0", "stale=0", "forced_fail=0", "experts_checked=64", "experts_fail=0", "graph_fail=0"):
        assert k in summ, summ
    assert "K1CHK CARD card=r3 PASS" in lines
    layers_line = next(ln for ln in lines if ln.startswith("K1CHK step=layers card=r3 ok "))
    assert "layers=4 cells=20" in layers_line and "worst grouped rel=" in layers_line, layers_line     # 4 layers x 5 rows values
    assert sum(1 for ln in lines if ln.startswith("K1CHK detail layer=")) == 4
    assert sum(1 for ln in lines if ln.startswith("K1CHK detail rounds layer=")) == 4


def test_a_hanging_arm_step_is_cut_and_the_later_steps_still_run():
    rc, out = _run("--fault", "hang", "--deadline-scale", "0.05", "--cards", "r3=x")
    assert rc == 1, out
    assert "step=arm card=r3 FAIL step longer than its deadline of 1 s" in out
    assert "step=layers card=r3 ok" in out and "step=rounds card=r3 ok" in out and out.strip().splitlines()[-1] == "K1CHK RESULT FAIL"


# ---- (2..8) every fault hits its own step; the other steps keep their ok line ---------------------------------------------------------------------

def _fault(fault, *extra):
    return _run("--fault", fault, "--cards", "r3=x", *extra)


def test_k1_wrong_layer_fails_layers_and_rounds_and_names_the_layer():
    rc, out = _fault("k1-wrong-layer:2")
    assert rc == 1, out
    assert "step=layers card=r3 FAIL" in out and "step=rounds card=r3 FAIL" in out
    assert any(ln.startswith("K1CHK FINDING layer=2 rows=") for ln in out.splitlines()), out
    assert any(ln.startswith("K1CHK FINDING round=") and "layer=2" in ln for ln in out.splitlines()), out
    assert "step=amp card=r3 ok" in out                                    # amp walks layers 0 and the last -- layer 2's error does not hide the rest
    assert out.strip().splitlines()[-1] == "K1CHK RESULT FAIL"


def test_k1_nan_reports_nonfinite_at_rows_over_min_t():
    rc, out = _fault("k1-nan:1")
    assert rc == 1 and "step=layers card=r3 FAIL" in out, out
    assert any(ln.startswith("K1CHK FINDING layer=1 rows=32 path=grouped") and "nonfinite=1" in ln for ln in out.splitlines()), out
    assert not any(ln.startswith("K1CHK FINDING layer=1 rows=8 ") for ln in out.splitlines()), out    # rows < min_t: no NaN cell (the NaN only lands at T >= min_t)


def test_k1_expert_fails_and_the_per_expert_attribution_names_the_expert():
    env = K1.Fake("x")
    e = env.held(1)[0]
    rc, out = _fault(f"k1-expert:1:{e}")
    assert rc == 1 and "step=layers card=r3 FAIL" in out, out
    assert any(ln.startswith("K1CHK FINDING layer=1 rows=") for ln in out.splitlines()), out
    assert any(ln.startswith("K1CHK FINDING-EXPERT layers layer=1") and f"expert={e} " in ln for ln in out.splitlines()), out
    assert any(ln.startswith(f"K1CHK FINDING EXPERT layer=1 rows=64 expert={e} ") for ln in out.splitlines()), out      # the experts step names the same expert directly
    assert "step=experts card=r3 FAIL" in out


def test_k1_stale_is_the_rounds_stale_finding():
    rc, out = _fault("k1-stale")
    assert rc == 1, out
    assert any(ln.startswith("K1CHK FINDING STALE round=") and "vs=clean" in ln for ln in out.splitlines()), out
    assert "step=rounds card=r3 FAIL" in out
    assert out.strip().splitlines()[-1] == "K1CHK RESULT FAIL"


def test_k1_round_fails_only_rounds_with_round_and_layer_named():
    rc, out = _fault("k1-round:2:1")
    assert rc == 1, out
    assert "step=rounds card=r3 FAIL" in out and "step=layers card=r3 ok" in out, out
    assert any(ln.startswith("K1CHK FINDING round=2 layer=1 ") for ln in out.splitlines()), out
    assert not any(ln.startswith("K1CHK FINDING round=0 ") for ln in out.splitlines()), out


def test_k1_amp_fails_only_the_amp_step():
    rc, out = _fault("k1-amp")
    assert rc == 1, out
    assert "step=amp card=r3 FAIL" in out and "step=layers card=r3 ok" in out, out
    assert any(ln.startswith("K1CHK FINDING AMP layer=") and "K1-only" in ln for ln in out.splitlines()), out


def test_lookup_wrong_fails_layers_on_the_lookup_path():
    rc, out = _fault("lookup-wrong:1")
    assert rc == 1 and "step=layers card=r3 FAIL" in out, out
    assert any(ln.startswith("K1CHK FINDING layer=1 rows=8 ") and "path=lookup" in ln for ln in out.splitlines()), out   # lookup counts at every T


def test_xid_ends_the_card_as_XID_with_exit_3():
    rc, out = _fault("xid")
    assert rc == 3 and out.strip().splitlines()[-1] == "K1CHK RESULT XID", out
    assert "step=arm card=r3 FAIL 1 new Xid line(s) in dmesg" in out


def test_not_armed_fails_only_the_arm_step_and_the_finding_steps_stay_ok():
    rc, out = _fault("not-armed")
    assert rc == 1, out
    assert any(ln.startswith("K1CHK step=arm card=r3 FAIL grouped library NOT armed:") for ln in out.splitlines()), out
    assert "step=layers card=r3 ok" in out and "step=rounds card=r3 ok" in out and "step=amp card=r3 ok" in out
    assert "K1CHK SUMMARY card=r3 result=FAIL failed=arm" in out


def test_foreign_fails_the_preflight_before_any_step_runs():
    rc, out = _fault("foreign")
    assert rc == 1, out
    assert "step=preflight card=r3 FAIL PREFLIGHT used=500 MiB (before context, NVML v2) limit=200 FAIL" in out
    assert "step=arm" not in out and "failed=preflight" in out


# ---- (10) configuration: --layers filters, an unknown layer stops with exit 2 ---------------------------------------------------------------------

def test_layers_range_filters_the_env_and_an_unknown_layer_number_is_exit_2():
    rc, out = _run("--layers", "1-2", "--cards", "r3=x")
    assert rc == 0 and "layers=2" in out and sum(1 for ln in out.splitlines() if ln.startswith("K1CHK detail layer=")) == 2, out
    rc, out = _run("--layers", "99", "--cards", "r3=x")
    assert rc == 2 and "unknown layer" in out and out.strip().splitlines()[-1].startswith("K1CHK RESULT FAIL"), out


def test_configure_sets_everything_from_the_arguments():
    env = K1.Fake("x")
    a = types.SimpleNamespace(rows="64,8", gl_warn=0.01, rounds=4, round_rows="64,32", amps="1,8", limit=0.02, layers="0,2")
    assert K1.configure(env, a) is None
    assert env.rows == (8, 64) and env.gl_warn == 0.01 and env.rounds == 4 and env.round_rows == (64, 32) and env.amps == (1.0, 8.0) and env.layers == [0, 2]


# ---- (9b) attribute() alone: one poisoned expert is found by name ------------------------------------------------------------------------------------

def test_attribute_finds_the_poisoned_single_expert():
    probe = K1.Fake("x")
    e = probe.held(1)[0]                                   # one of the experts layer 1 keeps
    env = K1.Fake("x", 0, f"k1-expert:1:{e}", 4, 8, 2e-2)
    h, ids, w = env.acts(1, 64)
    said: list = []
    res = K1.attribute(env, 1, h, ids, w, 64, said.append, "layers", 2e-2)
    assert res and res[0]["expert"] == e and not res[0]["ok"]
    assert said and said[0] == f"K1CHK FINDING-EXPERT layers layer=1 rows=64 expert={e} lanes=28 rel=5.0e-01 nonfinite=0", said


def test_attribute_says_none_when_no_single_carrier_exists():
    env = K1.Fake("x")                                             # healthy: every single expert is fine
    h, ids, w = env.acts(0, 64)
    said: list = []
    K1.attribute(env, 0, h, ids, w, 64, said.append, "t", 2e-2)
    assert said == ["K1CHK FINDING-EXPERT t layer=0 rows=64 expert=none (no single expert fails alone: a combination / pack-state effect)"], said


# ---- (11) + frame tests carried over from step 1 ----------------------------------------------------------------------------------------------------

def test_a_failing_step_does_not_end_the_card_all_steps_run_and_the_result_is_fail():
    rc, out = _fault("not-armed")
    lines = out.splitlines()
    i_arm = next(i for i, ln in enumerate(lines) if ln.startswith("K1CHK step=arm"))
    later = [i for i, ln in enumerate(lines) if ln.startswith("K1CHK step=layers") or ln.startswith("K1CHK step=rounds") or ln.startswith("K1CHK step=amp")]
    assert rc == 1 and later and min(later) > i_arm and lines[-1] == "K1CHK RESULT FAIL", out


def test_only_and_no_final_beat_the_aggregate():
    rc, out = _run("--no-final")
    assert rc == 0 and "RESULT" not in out and "K1CHK CARD card=r3 PASS" in out
    rc, out = _run("--only", "arm")
    assert rc == 0 and out.count(" step=") == 2 and "RESULT PASS" in out      # per card: preflight + arm (default cards = r3 only)


def test_an_unknown_fault_name_is_refused_with_exit_2():
    rc, out = _run("--fault", "no-such")
    assert rc == 2 and "unknown --fault no-such" in out, (rc, out)


def test_a_fault_without_dry_run_is_refused_with_exit_2():
    r = subprocess.run([sys.executable, "-I", str(TOOL_PY), "--fault", "xid"], capture_output=True, text=True, timeout=60)
    assert r.returncode == 2 and "needs --dry-run" in r.stdout


def test_the_frame_imports_no_flliper_and_loads_the_module_by_path():
    for p in (TOOL_PY,):
        for node in ast.walk(ast.parse(p.read_text())):
            if isinstance(node, ast.ImportFrom):
                assert node.level > 0 or (node.module or "").split(".")[0] != "flliper", (p.name, node.lineno)
            if isinstance(node, ast.Import):
                assert all(a.name.split(".")[0] != "flliper" for a in node.names), (p.name, node.lineno)
    assert "spec_from_file_location" in TOOL_PY.read_text()


def test_the_step_order_is_arm_layers_rounds_experts_graph_amp_with_the_named_deadlines():
    assert [n for n, _s, _f in K1.STEPS] == ["arm", "layers", "rounds", "experts", "graph", "amp"]
    assert {n: s for n, s, _f in K1.STEPS} == {"arm": 10, "layers": 900, "rounds": 1200, "experts": 900, "graph": 600, "amp": 300}


# ---- step 4: Real on the CPU with injected stubs (no CUDA anywhere; the card itself is NOT tested here) ------------------------------------------

def _stub_env(card_name="?"):
    import torch
    H, E, K = 16, 8, 4

    def weights(seed):
        g = torch.Generator().manual_seed(seed)
        return torch.randn(E, H, generator=g)

    def mk(shape, dtype, fill=0.0):
        return torch.full(shape, fill, dtype=dtype)

    wm = types.SimpleNamespace(inter=mk((4, H), torch.float32, 1.0), xin=mk((4, H), torch.float32, 1.0), out=mk((4, H), torch.float32, 1.0))
    pm = types.SimpleNamespace(routed=mk((8, H), torch.float16, 1.0), rows=mk((8,), torch.int32, 3), experts=mk((8,), torch.int32, 3), sizes=mk((8,), torch.int32, 3),
                               lk_valid=mk((8,), torch.int32, 3), total=mk((1,), torch.int32, 3), stats=mk((3,), torch.int64, 7))
    pm.prefix = lambda T: types.SimpleNamespace(T=T, tag="prefix", routed=pm.routed[: K * T], rows=pm.rows[: K * T], experts=pm.experts[: K * T], sizes=pm.sizes[: K * T],
                                                lk_valid=pm.lk_valid[: K * T], total=pm.total)

    class Lib:
        def __init__(self):
            self.H, self.K, self.E = H, K, E
            self.layers = [0, 1]
            self.experts = {0: [1, 2], 1: [0]}
            self.grouped = object()
            self.grouped_check = "check ok [grouped] vs fp32 from the checkpoint bits"
            self.grouped_min_t = 32
            self.work_max, self.pack_max = wm, pm
            self.calls = []

        def work_for(self, T):
            pk = pm.prefix(T) if T >= self.grouped_min_t else None
            wk = types.SimpleNamespace(T=T, pk=None if pk is None else types.SimpleNamespace(tag="wk.pk"), G=1)
            return wk

        def view(self, L):
            return {"w13": None, "w2": None}

        def _run_grouped(self, grp, wk, pk, v, L, h, ids, w, stats_ptr):
            self.calls.append(("grouped", L, pk.tag))
            out = torch.zeros(int(h.shape[0]), H, dtype=torch.float32)
            for t in range(int(h.shape[0])):
                for j in range(int(ids.shape[1])):
                    e = int(ids[t, j])
                    if e in self.experts[L]:
                        out[t] += float(w[t, j]) * h[t].float() * float(e + 1)
            return out

        def decode_into(self, wk, L, h, ids, w):
            self.calls.append(("lookup", L, self.grouped is None))
            out = torch.zeros(int(h.shape[0]), H, dtype=torch.float32)
            for t in range(int(h.shape[0])):
                for j in range(int(ids.shape[1])):
                    e = int(ids[t, j])
                    if e in self.experts[L]:
                        out[t] += float(w[t, j]) * h[t].float()
            return out

    lib = Lib()
    xmod = types.SimpleNamespace(H=H, K=K, E=E, LAYERS=[0, 1], gate_weight=lambda ckpt, L: weights(100 + int(L)), V100Experts=lambda *a, **k: lib)
    said: list = []
    ns = types.SimpleNamespace(experts_per_layer=4, assign="hot", ckpt=None, acts_dir=None, limit=2e-2, gl_warn=5e-3, stale_tol=0.0)
    env = K1.Real("0000:14:00.0", None, ns, X=xmod, lib=lib, dev=torch.device("cpu"), card_name=card_name, say=said.append)
    return env, lib, said


def _stub_x(n_experts=3):
    """A module-stub whose V100Experts RECORDS the assignment it was built with (a full lib would be built by Real itself here)."""
    import torch
    H, E, K = 16, 8, 4
    box: dict = {}
    lib = types.SimpleNamespace(H=H, K=K, E=E, layers=[0, 1], experts={0: [1, 2], 1: [0]}, grouped=object(), grouped_check="armed", grouped_min_t=32)
    lib.work_for = lambda T: types.SimpleNamespace(T=T, pk=None, G=1)
    lib.view = lambda L: {}
    lib._run_grouped = lambda grp, wk, pk, v, L, h, ids, w, s: torch.zeros(int(h.shape[0]), H)
    lib.decode_into = lambda wk, L, h, ids, w: torch.zeros(int(h.shape[0]), H)

    def factory(ckpt, assignment, dev, **kw):
        box["assigned"] = assignment
        box["kw"] = kw
        return lib

    xmod = types.SimpleNamespace(H=H, K=K, E=E, LAYERS=[0, 1], gate_weight=lambda ckpt, L: torch.randn(E, H, generator=torch.Generator().manual_seed(7 + int(L))),
                                 V100Experts=factory)
    return xmod, box, lib


def test_real_run_lookup_hides_the_grouped_library_only_inside_the_call():
    import torch
    env, lib, _said = _stub_env()
    h = torch.ones(2, env.H)
    ids = torch.full((2, env.K), 1, dtype=torch.int32)
    w = torch.full((2, env.K), 0.5)
    out = env.run_lookup(0, h, ids, w)
    assert lib.calls[-1][0] == "lookup" and lib.calls[-1][2] is True                    # grouped was None INSIDE decode_into
    assert lib.grouped is not None and out.shape == (2, env.H)                          # restored after the call
    out2 = env.run_grouped(0, h, ids, w)
    assert lib.grouped is not None and out2.shape == (2, env.H)

    def boom(wk, L, h, ids, w):
        raise RuntimeError("decode died")
    lib.decode_into = boom
    try:
        env.run_lookup(0, h, ids, w)
        raise AssertionError("must propagate")
    except RuntimeError as exc:
        assert "decode died" in str(exc)
    assert lib.grouped is not None                                                     # restored even through the error


def test_real_run_grouped_picks_the_pack_view_below_min_t():
    import torch
    env, lib, _said = _stub_env()
    h = torch.ones(16, env.H); ids = torch.full((16, env.K), 1, dtype=torch.int32); w = torch.full((16, env.K), 0.25)
    env.run_grouped(0, h, ids, w)
    assert lib.calls[-1] == ("grouped", 0, "prefix")
    env.run_grouped(0, torch.ones(48, env.H), torch.full((48, env.K), 1, dtype=torch.int32), torch.full((48, env.K), 0.25))
    assert lib.calls[-1] == ("grouped", 0, "wk.pk")


def test_real_poison_touches_exactly_the_named_buffers():
    import torch
    env, lib, _said = _stub_env()
    wm, pm = lib.work_max, lib.pack_max
    env.poison("zero")
    assert float(wm.inter.sum()) == 0 and float(pm.routed.sum()) == 0 and float(pm.total.sum()) == 0 and int(pm.stats.sum()) == 21      # stats untouched
    env.poison("nan")
    assert bool(torch.isnan(wm.inter).all() and torch.isnan(wm.xin).all() and torch.isnan(wm.out).all() and torch.isnan(pm.routed).all())
    assert int(pm.rows.sum()) == 0 and int(pm.experts.sum()) == 0 and int(pm.lk_valid.sum()) == 0 and int(pm.total.sum()) == 0


def test_hot_assignment_counts_ties_fill_and_limit():
    assert K1.hot_assignment([3, 1, 3, 0, 5], 4) == [0, 1, 2, 4]
    assert K1.hot_assignment([2, 0, 0], 4) == [0, 1, 2]                                # fills with the smallest missing ids up to the pool size
    assert K1.hot_assignment([0, 0, 9], 2) == [0, 2]                                  # one hot expert + fill with the smallest missing id
    with pytest.raises(ValueError):
        K1.hot_assignment([1], 129)


def test_proxy_acts_is_deterministic_and_the_router_is_the_real_one():
    import torch
    gate = torch.randn(16, 64, generator=torch.Generator().manual_seed(5))
    h1, ids1, w1 = K1.proxy_acts(gate, 3, 0, 12, amp=1.0, H=64, K=10)
    h2, ids2, w2 = K1.proxy_acts(gate, 3, 0, 12, amp=8.0, H=64, K=10)
    assert h1.dtype == torch.bfloat16 and ids1.dtype == torch.int32 and w1.dtype == torch.float32
    assert ids1.shape == (12, 10) and bool((ids1 >= 0).all()) and bool((ids1 < 16).all())
    assert torch.allclose(w1.sum(dim=1), torch.ones(12), atol=1e-5) and torch.allclose(w2.sum(dim=1), torch.ones(12), atol=1e-5)
    assert torch.equal(ids1, ids2) and torch.allclose(w1, w2)                          # ids/w do not depend on amp
    assert float((h2.float() - h1.float() * 8.0).abs().max()) < 0.05                    # amp scales only h (bf16 rounding aside)
    h3, ids3, _ = K1.proxy_acts(gate, 3, 1, 12, amp=1.0, H=64, K=10)
    assert not torch.equal(ids3, ids1) or float((h3 - h1).abs().max()) > 0              # rnd changes the data
    hA, idsA, wA = K1.proxy_acts(gate, 3, 0, 12, amp=1.0, H=64, K=10)
    assert torch.equal(idsA, ids1) and torch.equal(wA, w1)                              # same (L, rnd) -> same data
    # the router really is the gate's argmax: every recorded id reaches the top-K bar of its own row (bf16 h re-expanded as x)
    lv = h1.float() @ gate.float().t()
    thr = lv.topk(10, dim=1).values[:, -1:]
    assert bool((lv.gather(1, idsA.long()) >= thr - 1e-3).all())


def test_replay_loader_reads_both_formats_and_reports_router_agree(tmp_path):
    import torch
    env, _lib, said = _stub_env()
    gate = env._gate_w(0).float()
    hA = torch.randn(10, env.H, generator=torch.Generator().manual_seed(4))
    idsA = hA @ gate.t()
    idsA = idsA.topk(env.K, dim=1).indices.to(torch.int16)
    d1 = tmp_path / "k1fmt"
    d1.mkdir()
    torch.save({"h": hA.to(torch.bfloat16), "ids": idsA.to(torch.int32)}, str(d1 / "L00.pt"))
    env._acts_dir = str(d1)
    h, ids, w = env.acts(0, rows=6, rnd=1)
    assert h.shape == (6, env.H) and ids.shape == (6, env.K) and torch.allclose(w.sum(dim=1), torch.ones(6), atol=1e-5)
    assert ids[0][0] == idsA[4][0]                                                      # window start = (rnd*64) mod N = 64 mod 10 = 4
    assert any("router_agree layer=0 share=1.000" in s for s in said), said
    env._agree_seen.clear(); said.clear()
    h0, _, _ = env.acts(0, rows=2, rnd=0)
    h1b, _, _ = env.acts(0, rows=2, rnd=0)
    assert torch.equal(h0.float(), h1b.float())                                         # cached, same rows
    d2 = tmp_path / "orcfmt"
    d2.mkdir()
    recs = []
    for t, L in ((1.0, 0), (2.0, 1), (3.0, 0)):
        hh = torch.randn(3, env.H, generator=torch.Generator().manual_seed(int(t)))
        recs.append({"t": t, "layer": L, "hidden": hh.to(torch.bfloat16), "ids": (hh @ env._gate_w(L).float().t()).topk(env.K, dim=1).indices.to(torch.int16)})
    torch.save(recs, str(d2 / "tp0_target_00000.pt"))
    env._acts_dir = str(d2)
    env._replay.clear()
    h, ids, w = env.acts(0, rows=4, rnd=0)
    assert h.shape == (4, env.H)                                                        # two records of layer 0 = 6 rows, 4 fit
    with pytest.raises(RuntimeError):
        env2, _l2, _s2 = _stub_env()
        env2._acts_dir = str(d2)
        env2.acts(7, rows=4)                                                            # nothing recorded for layer 7


def test_real_ref_matches_a_hand_computed_nvfp4_reference():
    import torch
    env, lib, _said = _stub_env()
    H, I = env.H, 32                                              # both projection widths are multiples of the 16-column scale block
    lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=torch.float32)

    def make(rows, cols, seed, s2):                              # ModelOpt packed: bytes = rows x cols/2, LOW nibble = even element
        g = torch.Generator().manual_seed(seed)
        lo = torch.randint(0, 16, (rows, cols // 2), generator=g)
        hi = torch.randint(0, 16, (rows, cols // 2), generator=g)
        wu = (lo | (hi << 4)).to(torch.uint8)
        sc = torch.full((rows, cols // 16), 2.0, dtype=torch.float8_e4m3fn)      # 2.0 is exact in e4m3
        return {"weight": wu, "weight_scale": sc, "weight_scale_2": torch.tensor(s2)}

    def deq(tw):                                                  # independent hand formula: nibble -> lut, x block scale, x global
        wu = tw["weight"]
        codes = torch.stack([wu & 15, wu >> 4], dim=-1).reshape(int(wu.shape[0]), -1).long()
        v = lut[codes]
        return v * tw["weight_scale"].float().repeat_interleave(16, dim=1) * tw["weight_scale_2"].reshape(())
    raw = {e: {"gate_proj": make(I, H, 10 + e, 1.5), "up_proj": make(I, H, 20 + e, 0.75), "down_proj": make(H, I, 30 + e, 2.0)} for e in lib.experts[0]}
    env.X.load_layer_raw = lambda ckpt, L, experts: raw
    h = torch.randn(3, H)
    ids = torch.tensor([[1, 2, -1, 0], [2, 2, 0, 1], [1, -1, -1, -1]], dtype=torch.int32)      # 0 is FOREIGN for layer 0 -> contributes 0
    w = torch.softmax(torch.rand(3, env.K), dim=1)
    got = env.ref(0, h, ids, w)                                   # CPU ids/w + cpu dev: ref moves everything itself (point 4)
    Wg = {e: deq(raw[e]["gate_proj"]) for e in lib.experts[0]}
    Wu = {e: deq(raw[e]["up_proj"]) for e in lib.experts[0]}
    Wd = {e: deq(raw[e]["down_proj"]) for e in lib.experts[0]}
    exp = torch.zeros(3, H)
    for t in range(3):
        for j in range(env.K):
            e = int(ids[t, j])
            if e not in lib.experts[0]:
                continue
            x = h[t]
            exp[t] += float(w[t, j]) * ((torch.nn.functional.silu(x @ Wg[e].t()) * (x @ Wu[e].t())) @ Wd[e].t())
    assert torch.allclose(got, exp, rtol=1e-4, atol=1e-4)
    assert float(exp.abs().sum()) > 0                             # not vacuously equal on zeros


def test_real_graph_round_on_cpu_raises_with_a_reason():
    env, _lib, _said = _stub_env()
    with pytest.raises(NotImplementedError) as exc:
        env.graph_round(32, env.layers)
    assert "no CUDA graph" in str(exc.value)


def test_real_constructor_without_a_matching_card_exits_with_text():
    import torch
    xmod, _box, _lib = _stub_x()
    ns = types.SimpleNamespace(experts_per_layer=3, assign="hot", ckpt=None, acts_dir=None, limit=2e-2, gl_warn=5e-3, stale_tol=0.0)
    used = set()
    try:
        for i in range(int(torch.cuda.device_count())):
            used.add(int(torch.cuda.get_device_properties(i).pci_bus_id))
    except Exception:  # noqa: BLE001 -- no CUDA here: any bus is unused
        pass
    free = next(b for b in range(1, 255) if b not in used)
    with pytest.raises(SystemExit) as exc:
        K1.Real(f"0000:{free:02x}:00.0", None, ns, X=xmod)                             # dev not injected: the bus lookup must fail with clear text
    assert "PCI bus" in str(exc.value)


def test_real_without_injected_lib_builds_the_assignment_first_and_reads_held():
    import torch
    xmod, box, _lib = _stub_x()
    ns = types.SimpleNamespace(experts_per_layer=3, assign="hot", ckpt=None, acts_dir=None)
    env = K1.Real("0000:14:00.0", None, ns, X=xmod, dev=torch.device("cpu"))          # no lib=: Real must build the assignment BEFORE the lib exists
    assert sorted(box["assigned"]) == [0, 1]
    for v in box["assigned"].values():
        assert len(v) == 3 and sorted(v) == v and all(0 <= e < 8 for e in v)
    assert box["kw"]["decode_ladder"] == (32, 48, 64) and box["kw"]["negative_control"] is False
    assert env.held(0) == [1, 2] and env.held(1) == [0]                               # Real.held, not the Env stub


def test_real_ref_loads_all_held_once_and_refuses_a_missing_expert():
    import torch
    env, lib, _said = _stub_env()
    seen: list = []

    def loader(ckpt, L, experts):
        seen.append(list(experts))
        return {e: {"gate_proj": make_w(21 + e), "up_proj": make_w(31 + e), "down_proj": make_w(41 + e, transposed=True)} for e in experts}

    def make_w(seed, transposed=False):
        rows, cols = (env.H, env.H) if transposed else (env.H, env.H)                  # square 16x16: both widths are multiples of the scale block 16
        g = torch.Generator().manual_seed(seed)
        codes = torch.randint(1, 4, (rows, cols), generator=g)                         # nibbles 1..3: exact in every scale
        hi, lo = codes[:, ::2], codes[:, 1::2]
        wu = (lo | (hi << 4)).to(torch.uint8)
        sc = torch.ones(rows, cols // 16, dtype=torch.float8_e4m3fn)
        return {"weight": wu, "weight_scale": sc, "weight_scale_2": torch.tensor(1.0)}
    env.X.load_layer_raw = loader
    h = torch.randn(2, env.H)
    ids_a = torch.tensor([[1, 1, -1, 2], [1, -1, -1, -1]], dtype=torch.int32)
    ids_b = torch.tensor([[2, -1, -1, -1], [2, 0, -1, -1]], dtype=torch.int32)        # b hits expert 2 + foreign 0
    w = torch.full((2, env.K), 0.25)
    out_a = env.ref(0, h, ids_a, w)
    out_b = env.ref(0, h, ids_b, w)                                                   # CPU-built ids/w, dev=cpu: ref moves them itself
    assert len(seen) == 1 and sorted(seen[0]) == [1, 2]                               # ALL held experts loaded once, not the first call's subset
    assert float(out_b.abs().sum()) > 0 and not torch.equal(out_a, out_b)
    env._raw, env._raw_L = None, None
    env.X.load_layer_raw = lambda ckpt, L, experts: {1: loader(ckpt, L, [1])[1]}      # expert 2 missing -> hard error, never a silent skip
    with pytest.raises(RuntimeError) as exc:
        env.ref(0, h, ids_b, w)
    assert "held expert 2 missing" in str(exc.value)


def test_real_replay_weights_follow_the_recorded_ids(tmp_path):
    import torch
    env, _lib, _said = _stub_env()
    gate = env._gate_w(0).float()
    h = torch.randn(5, env.H, generator=torch.Generator().manual_seed(3))
    lv = h @ gate.t()
    ids = torch.argsort(lv, dim=1)[:, :env.K].flip(dims=[1]).to(torch.int16)          # recorded order != recomputed top-k order
    d = tmp_path / "orcfmt"
    d.mkdir()
    torch.save([{"t": 1.0, "layer": 0, "hidden": h.to(torch.bfloat16), "ids": ids}], str(d / "tp0_target_00000.pt"))
    env._acts_dir = str(d)
    _h, got_ids, w = env.acts(0, rows=5, rnd=0)
    lvq = h.to(torch.bfloat16).float() @ gate.t()                                      # the loader works on the bf16-rounded hidden states
    exp = torch.softmax(lvq.gather(1, ids.long()), dim=1)                              # weights of the RECORDED ids, not of a re-topked set
    assert torch.allclose(w.float(), exp, atol=1e-5), (w, exp)
    exp_topk = torch.softmax(lv.topk(env.K, dim=1).values, dim=1)
    assert not torch.allclose(exp, exp_topk, atol=1e-6)                               # the two really differ -> this test is red without the fix


def test_real_filtered_log_names_the_card_and_filters_the_rest():
    env, _lib, said = _stub_env()
    env._filtered_log("VRAM plan r3: arena 100 MiB")
    env._filtered_log("some unrelated chatter")
    assert said == ["K1CHK info card=? VRAM plan r3: arena 100 MiB"], said
    env3, _l3, said3 = _stub_env(card_name="r3")
    env3._filtered_log("GROUPED armed")
    assert said3 == ["K1CHK info card=r3 GROUPED armed"], said3


def test_k1_pack_hits_the_pack_boundaries_of_the_experts_step():
    rc, out = _fault("k1-pack:9")
    assert rc == 1 and "step=experts card=r3 FAIL" in out, out
    assert any(ln.startswith("K1CHK FINDING PACK layer=") and "lanes=9" in ln for ln in out.splitlines()), out
    assert "step=layers card=r3 ok" in out                                      # full acts are not touched by the exactly-N-lanes break


def test_k1_mixed_only_is_visible_only_in_the_mixed_comparison():
    rc, out = _fault("k1-mixed-only")
    assert rc == 1 and "step=layers card=r3 ok" in out and "step=experts card=r3 ok" in out, out
    assert any(ln.startswith("K1CHK FINDING STALE round=") and "vs=mixed" in ln for ln in out.splitlines()), out
    assert "step=rounds card=r3 FAIL" in out


def test_stale_tol_mutes_the_stale_findings():
    rc, out = _fault("k1-mixed-only", "--stale-tol", "1e9")
    assert rc == 1 and "STALE" not in out, out                                  # the tol swallows the small carried-over differences


def test_k1_graph_breaks_only_the_graph_step():
    rc, out = _fault("k1-graph")
    assert rc == 1, out
    assert "step=graph card=r3 FAIL" in out and "step=layers card=r3 ok" in out and "step=experts card=r3 ok" in out, out
    assert any(ln.startswith("K1CHK FINDING GRAPH round=1 layer=2") and "vs=eager" in ln for ln in out.splitlines()), out


def test_graph_round_shape_and_close():
    env = K1.Fake("x")
    gr = env.graph_round(32, [0, 1])
    Hs, Is, Ws = gr.inputs
    assert Hs.shape == (2, 32, env.H) and Is.shape == (2, 32, env.K) and Ws.shape == (2, 32, env.K) and gr.outs.shape == (2, 32, env.H)
    h, ids, w = env.acts(0, 64, 0)
    Hs[0].copy_(h[:32])
    Is[0].copy_(ids[:32])
    Ws[0].copy_(w[:32])
    gr.replay()
    assert bool((gr.outs[0] != 0).any()) and int(Is.min()) == -1
    gr.close()
