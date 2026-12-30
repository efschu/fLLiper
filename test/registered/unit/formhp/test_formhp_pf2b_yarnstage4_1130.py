"""formhp-pf2b-yarnstage-1130 (406), step 4: PF2b at the YaRN crossing WITH the V100 stages -- the five-card cut stays.

(403) gave the 5090 and the 3080s the row offset of the episode's staged-YaRN stage and kept QSA off the V100 for a stage >= 2. The cut of
this rig is fixed (FLLIPER_FORMHP_PF2B_LB_CUT: v100a computes layers 37-39, layer 39 is attention): a V100 left out moves the cards behind
it off their boot ranges (formhp_pf2b_lbswap.recut), the episode would run on three cards. So the V100 computes the stage's RoPE itself:

* the ARM carries the stage's ANGLES (formhp_pf2b_order cells -17 / -18): the host's inverse frequencies and its attention scale, bit for bit;
* the V100 (formhp_pf2b_compute_1cat) builds its RoPE from them -- ``stage_rope``, ``_rope(..., ms)``, the pre-indexer's table -- and a held
  stage gets the values written in place at the warm ARM (the graphs are recorded at boot and read the tensors);
* the planner knows the stage (formhp_pf2b_qsa facts -> gate -> ``plan(rope_stage=)``): the CUDA stage cards' RoPE reserve reaches up to the
  stage's row offset + the prefix end, a V100 carries QSA up to stage-1 limit x stage;
* stage 1 is the arithmetic and the wire format of before.
"""
from __future__ import annotations

import ast
import dataclasses
import os
import sys
import types

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_formhp_pf2b_compute_1cat_1110 as S  # noqa: E402  (the compute tests' CPU doubles: spec_dict)

from flliper.srt import formhp_pf2b_compute_1cat as VS  # noqa: E402
from flliper.srt import formhp_pf2b_exec as EX  # noqa: E402
from flliper.srt import formhp_pf2b_gate as GA  # noqa: E402
from flliper.srt import formhp_pf2b_order as O  # noqa: E402
from flliper.srt import formhp_pf2b_qsa as Q  # noqa: E402
from flliper.srt import formhp_pf2b_stages as ST  # noqa: E402
from flliper.srt.layers.rotary_embedding import yarn_staged as YS  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

ORIG = 262144
SEGS = [("5090", 0, 28), ("v100b", 28, 29), ("3080a", 29, 37), ("v100a", 37, 40), ("3080b", 40, 48)]     # the cut of this rig


def _ns(**kw):
    return types.SimpleNamespace(**kw)


@pytest.fixture
def rot(monkeypatch):
    """A small staged rotary of this process (original 512, 3 stages, rotary_dim 64): the host's own numbers to compare against."""
    from flliper.srt.layers.rotary_embedding import base as rope_base
    from flliper.srt.layers.rotary_embedding import mrope as mrope_mod

    class _Args:
        def __getattr__(self, name: str):
            return None

    monkeypatch.setattr(rope_base, "get_server_args", lambda: _Args())
    monkeypatch.setattr(mrope_mod, "get_server_args", lambda: _Args())
    for k in ("original", "stages", "angles", "rotary_dim"):
        monkeypatch.setitem(YS._ACTIVE, k, YS._ACTIVE.get(k))
    return YS.StagedYaRNMRotaryEmbedding(head_size=256, rotary_dim=64, max_position_embeddings=512, base=10000000, is_neox_style=True,
                                         scaling_factor=3, dtype=torch.float32)


def _spec(stage=1, inv=(), mscale=1.0):
    return _ns(rope_stage=stage, rope_inv=tuple(inv), rope_mscale=mscale, rope_theta=1.0e7)


# -- the wire: the angles travel bit for bit, stage 1 sends none ---------------------------------------------------------------------------------


def test_406_the_arm_carries_the_stage_s_angles_bit_for_bit():
    inv = [float(np.float32(1.0 / (1.0e7 ** (i / 32))) * np.float32(0.5 if i > 20 else 1.0)) for i in range(32)]
    o = O.order_from_plan(SEGS, 2048, 4, episode=7, rest_tokens=262500, max_ctx=262500, rope_stage=2, rope_inv=inv, rope_mscale=1.0693147)
    c = O.arm_cells(o)
    head = [r.tolist() for r in c if int(r[0]) == O._H_YARN]
    assert len(head) == 1 and head[0][1] == 32 and head[0][3] == 2 and sum(1 for r in c if int(r[0]) == O._H_YARNV) == 8
    _op, _ep, back = O.decode(c, O.job_word(O.OP_ARM, 7))
    assert back == o and back.rope_stage == 2 and back.rope_inv == tuple(float(np.float32(x)) for x in inv)
    assert back.rope_mscale == float(np.float32(1.0693147))


def test_406_stage_one_is_the_arm_of_before_and_refuses_angles():
    o1 = O.order_from_plan(SEGS, 2048, 4, episode=7, rest_tokens=1000, max_ctx=1000)
    c1 = O.arm_cells(o1)
    assert not any(int(r[0]) in (O._H_YARN, O._H_YARNV) for r in c1) and (o1.rope_inv, o1.rope_mscale) == ((), 1.0)
    _op, _ep, b1 = O.decode(c1, O.job_word(O.OP_ARM, 7))
    assert b1 == o1 and (b1.rope_stage, b1.rope_inv, b1.rope_mscale) == (1, (), 1.0)
    # a stage-2 ARM WITHOUT angles (the port off / no V100 QSA in the plan): the cells of (380) / (403), nothing more
    c2 = O.arm_cells(O.order_from_plan(SEGS, 2048, 4, episode=7, rest_tokens=1000, max_ctx=1000, rope_stage=2))
    assert c2.shape[0] == c1.shape[0] and not any(int(r[0]) == O._H_YARN for r in c2)
    with pytest.raises(O.OrderError, match="stage 1 is the plain RoPE"):
        O.arm_cells(O.order_from_plan(SEGS, 2048, 4, episode=7, rope_stage=1, rope_inv=[1.0, 0.5]))


def test_406_torn_angle_cells_are_refused_by_name():
    o = O.order_from_plan(SEGS, 2048, 4, episode=7, rest_tokens=10, max_ctx=10, rope_stage=2, rope_inv=[1.0] * 32, rope_mscale=1.07)
    c = O.arm_cells(o)
    last = max(i for i, r in enumerate(c) if int(r[0]) == O._H_YARNV)
    with pytest.raises(O.OrderError, match="rope angle cells are torn"):
        O.decode(np.delete(c, last, axis=0), O.job_word(O.OP_ARM, 7))


# -- the host's numbers --------------------------------------------------------------------------------------------------------------------------


def test_406_the_staged_rotary_publishes_the_angles_of_every_stage(rot):
    assert YS._ACTIVE["rotary_dim"] == 64 and sorted(YS._ACTIVE["angles"]) == [1, 2, 3]
    for f in (1, 2, 3):
        inv, m = YS.stage_angles(f)
        assert torch.equal(torch.tensor(inv, dtype=torch.float32), rot._stage_inv_freq(f).to(torch.float32))
        assert m == float(torch.tensor(rot._stage_mscale(f), dtype=torch.float32).item())
    assert YS.stage_angles(1)[1] == 1.0 and YS.stage_angles(2)[1] > 1.0 and YS.stage_angles(4) is None


# -- the V100: the stage's RoPE from the host's angles -------------------------------------------------------------------------------------------


@pytest.mark.parametrize("f", [1, 2, 3])
def test_406_the_v100_rope_of_a_stage_is_the_hosts_rows(rot, f):
    """The pre-indexer's table and ``_rope`` against the staged rotary's own rows of block f (``_stage_rows``: cos * m | sin * m)."""
    inv, m = YS.stage_angles(f)
    n = 512 * f
    rows = rot._stage_rows(f, 0, n, None)
    vinv, vm = VS.stage_rope(_spec(f, inv if f > 1 else (), m), 64, "cpu")
    tab = VS.rope_cos_sin_table(n, 64, 1.0e7, "cpu", inv=vinv, mscale=vm)
    assert torch.equal(tab, rows), "the table IS the host's block (same fp32 arithmetic)"
    x, pos = torch.randn(n, 2, 128), torch.arange(n)
    got = VS._rope(x, pos, vinv, 64, torch.full((1,), vm, dtype=torch.float32))
    cos, sin = rows[:, None, :32], rows[:, None, 32:]
    want = torch.cat([x[..., :32] * cos - x[..., 32:64] * sin, x[..., 32:64] * cos + x[..., :32] * sin, x[..., 64:]], dim=-1)
    assert torch.equal(got, want)
    if f > 1:
        assert not torch.equal(tab, VS.rope_cos_sin_table(n, 64, 1.0e7, "cpu")), "a stage above one is NOT the plain RoPE"


def test_406_stage_one_computes_the_bytes_of_before():
    inv, m = VS.stage_rope(_spec(1), 64, "cpu")
    plain = 1.0 / (1.0e7 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64))
    assert torch.equal(inv, plain) and m == 1.0
    x, pos = torch.randn(96, 4, 128), torch.arange(96)
    assert torch.equal(VS._rope(x, pos, inv, 64, torch.ones(1)), VS._rope(x, pos, inv, 64)), "x * 1.0 is exact: the scale tensor changes no byte"
    # angles sent with stage 1 are not used (the wire refuses them anyway); a stage > 1 without angles computes stage 1's (qsa_refusal refuses before)
    assert torch.equal(VS.stage_rope(_spec(1, [0.5] * 32, 1.2), 64, "cpu")[0], plain) and VS.stage_rope(_spec(2), 64, "cpu")[1] == 1.0
    assert VS.rope_key_of(_spec(1)) == VS.rope_key_of(_spec(1, [0.5] * 32, 1.2)) == VS.rope_key_of(_spec(2))
    assert VS.rope_key_of(_spec(2, [0.5] * 32, 1.2)) != VS.rope_key_of(_spec(1))
    with pytest.raises(VS.StageRefused, match="angles for rotary_dim"):
        VS.stage_rope(_spec(2, [0.5] * 7, 1.2), 64, "cpu")


def test_406_a_held_stage_gets_its_numbers_in_place(rot):
    """The warm ARM: the tensors the recorded graphs read keep their addresses and take the values of the episode's stage; back at stage 1 they
    are the plain RoPE again."""
    inv2, m2 = YS.stage_angles(2)
    s1, s2 = _spec(1), _spec(2, inv2, m2)
    inv, ms = VS.stage_rope(s1, 64, "cpu")[0], torch.ones(1)
    fac = _ns(_inv_freq={("cpu", 64): inv}, _ms={("cpu", 64): ms}, spec=VS.StageSpec.from_dict(S.spec_dict(kinds=["gdn", "gdn", "gdn", "qsa"], reqs=[[0, 0, 20]], max_seq=64)))
    a_inv, a_ms = inv.data_ptr(), ms.data_ptr()
    assert VS.OneCatParts.rope_refresh(fac, s2) == 1
    assert (inv.data_ptr(), ms.data_ptr()) == (a_inv, a_ms) and torch.equal(inv, torch.tensor(inv2, dtype=torch.float32)) and float(ms) == m2
    assert (fac.spec.rope_stage, fac.spec.rope_inv, fac.spec.rope_mscale) == (2, tuple(inv2), m2)
    pools = _ns(cos_sin=VS.rope_cos_sin_table(700, 64, 1.0e7, "cpu"))
    a_tab = pools.cos_sin.data_ptr()
    assert VS.Pools.rope_refresh(pools, s2) == 700 and pools.cos_sin.data_ptr() == a_tab
    assert torch.equal(pools.cos_sin, rot._stage_rows(2, 0, 700, None))
    VS.OneCatParts.rope_refresh(fac, s1), VS.Pools.rope_refresh(pools, s1)
    assert torch.equal(inv, VS.stage_rope(s1, 64, "cpu")[0]) and float(ms) == 1.0 and torch.equal(pools.cos_sin, VS.rope_cos_sin_table(700, 64, 1.0e7, "cpu"))
    assert VS.Pools.rope_refresh(_ns(cos_sin=None), s2) == 0
    with pytest.raises(VS.StageRefused, match="RoPE table refill"):
        VS.rope_cos_sin_table(100, 64, 1.0e7, "cpu", out=pools.cos_sin)


def test_406_the_warm_arm_refreshes_once_per_stage_change():
    calls, lines = [], []
    sp1 = VS.StageSpec.from_dict(dict(S.spec_dict(kinds=["gdn", "gdn", "gdn", "qsa"], reqs=[[0, 0, 20]], max_seq=64), qsa=dict(text_only=True, rope_stage1_max=ORIG)))
    sp2 = dataclasses.replace(sp1, rope_stage=2, rope_inv=tuple([0.5] * 32), rope_mscale=1.07)
    st = _ns(factory=_ns(rope_refresh=lambda sp: calls.append(("fac", sp.rope_stage)) or 1), pools=_ns(rope_refresh=lambda sp: calls.append(("pools", sp.rope_stage)) or 9),
             log=lines.append)
    cls = next(c for c in vars(VS).values() if isinstance(c, type) and "_rope_refresh" in vars(c))      # the stage class of the V100
    cls._rope_refresh(st, sp1)                                     # the first warm ARM sets the key (one refresh), ...
    cls._rope_refresh(st, sp1)                                     # ... every further episode of the stage does nothing
    assert calls == [("fac", 1), ("pools", 1)] and len(lines) == 1 and "yarn_stage=1" in lines[0] and "angles=plain" in lines[0]
    cls._rope_refresh(st, sp2)
    assert calls[-2:] == [("fac", 2), ("pools", 2)] and "yarn_stage=2" in lines[-1] and "angles=host" in lines[-1] and "table_rows=9" in lines[-1]
    cls._rope_refresh(st, sp1)
    assert calls[-2:] == [("fac", 1), ("pools", 1)] and len(lines) == 3
    gdn = dataclasses.replace(sp2, kinds=["gdn"] * 4) if not isinstance(sp2.kinds, tuple) else dataclasses.replace(sp2, kinds=("gdn",) * 4)
    n = len(calls)
    cls._rope_refresh(_ns(factory=st.factory, pools=st.pools, log=lines.append), gdn)
    assert len(calls) == n, "a stage without QSA layers has no RoPE"


@pytest.mark.parametrize("stage, end, angles, reason, word", [
    (1, 262000, 0, None, ""),
    (2, 262000, 0, "yarn", "carries no angles"),          # an older host / the port off: refused by name, as (403)
    (2, 262000, 32, None, ""),                             # the crossing: BELOW the stage-1 limit, stage 2, the host's angles -> computed
    (2, 300000, 32, None, ""),                             # beyond the stage-1 limit, inside stage 2's positions
    (2, 2 * ORIG + 64, 32, "yarn", "beyond the stage's positions"),
    (2, 262000, 7, "yarn", "needs 32"),
    (1, 300000, 0, "yarn", "beyond the stage's positions"),
])
def test_406_the_v100_computes_qsa_of_a_stage_it_has_the_angles_for(stage, end, angles, reason, word):
    d = dict(S.spec_dict(kinds=["gdn", "gdn", "gdn", "qsa"], reqs=[[0, 0, 20]], max_seq=end),
             qsa=dict(text_only=True, rope_stage1_max=ORIG, rope_stage=stage, rope_inv=[0.5] * angles, rope_mscale=1.07))
    sp = VS.StageSpec.from_dict(d)
    assert (sp.rope_stage, len(sp.rope_inv), sp.rope_mscale) == (stage, angles, 1.07)
    got = sp.qsa_refusal()
    assert (got[0] if got else None) == reason
    if reason:
        assert word in got[1]


# -- the planner knows the stage -----------------------------------------------------------------------------------------------------------------


def test_406_the_rows_below_a_stage_s_block():
    assert ST.rope_extra_rows(1) == 0 and ST.rope_extra_rows(0) == 0
    lim = ST._ROPE_STAGE1
    if lim is None:
        pytest.skip("no staged-YaRN limit in this planner build")
    assert (ST.rope_extra_rows(2), ST.rope_extra_rows(3), ST.rope_extra_rows(4)) == (lim, 3 * lim, 6 * lim)       # yarn_staged.stage_offsets
    assert [ST.rope_extra_rows(f) for f in (2, 3, 4)] == [YS.stage_offsets(lim, 4)[f] for f in (2, 3, 4)]


def test_406_a_v100_keeps_qsa_at_the_crossing_and_loses_it_with_the_port_off(monkeypatch):
    lim = ST._ROPE_STAGE1
    if lim is None:
        pytest.skip("no staged-YaRN limit in this planner build")
    monkeypatch.setattr(ST, "QSA_CAPABLE", frozenset(ST.CUDA_CARDS) | frozenset(ST.V100_CARDS))
    monkeypatch.setenv(ST.V100_QSA_ENV, "1")
    end = lim + 2000                                               # the re-prefill at the crossing ends just beyond the stage-1 limit
    assert all(f"yarn>{lim}" in w for c, w in ST.no_qsa_reasons(end, True).items() if c in ST.V100_CARDS) and ST.no_qsa_reasons(end, True)
    assert not ST.no_qsa_reasons(end, True, 2), "stage 2: positions up to 2 x the limit -- no reason against V100 QSA"
    assert all(f"yarn>{2 * lim}" in w for w in ST.no_qsa_reasons(2 * lim + 1, True, 2).values()) and ST.no_qsa_reasons(2 * lim + 1, True, 2)
    assert not ST.no_qsa_reasons(1000, True, 1) and not ST.no_qsa_reasons(1000, True)
    monkeypatch.setenv(ST.V100_YARN_ENV, "0")
    off = ST.no_qsa_reasons(end, True, 2)
    assert sorted(off) == sorted(ST.V100_CARDS) and all("yarn-stage-2" in w and f"yarn>{lim}" in w for w in off.values())
    assert not ST.no_qsa_reasons(1000, True, 1), "stage 1 does not read the switch"


def test_406_the_cuda_stage_cards_rope_reserve_reaches_the_stage_s_block(monkeypatch):
    """vram(): a staged-YaRN stage >= 2 books the reserve up to row offset + prefix end -- per QSA layer ``rope_extra_rows`` more rows."""
    lim = ST._ROPE_STAGE1
    if lim is None:
        pytest.skip("no staged-YaRN limit in this planner build")
    seen = []
    real = ST.rope_resident_rows
    monkeypatch.setattr(ST, "rope_resident_rows", lambda prefix_end, card=None: seen.append((int(prefix_end), card)) or real(prefix_end, card=card))
    fam = list(ST.families())
    stages = [ST.Stage("5090", 0, 29, sum(1 for x in range(0, 29) if fam[x])), ST.Stage("3080a", 29, 37, sum(1 for x in range(29, 37) if fam[x])),
              ST.Stage("3080b", 37, 48, sum(1 for x in range(37, 48) if fam[x]))]
    rs = ST.rates()
    out = {}
    for st in (1, 2):
        seen.clear()
        prev = getattr(ST._CTX, "rope_stage", None)
        ST._CTX.rope_stage = st
        try:
            need, _limit, _swap, _ok = ST.vram(stages, 2048, 200000, 1, fam, rs, len(stages), None, episode_tokens=200000)
        finally:
            ST._CTX.rope_stage = prev
        out[st] = (dict(need), sorted(set(seen)))
    assert all(p == 200000 for p, _c in out[1][1]) and all(p == 200000 + lim for p, _c in out[2][1]) and out[2][1]
    for c in ("3080a", "3080b"):
        n_attn = next(s.attn for s in stages if s.card == c)
        more = out[2][0][c] - out[1][0][c]
        want = n_attn * (real(200000 + lim, card=c) - real(200000, card=c)) * ST.STAGE_ROPE_BYTES_PER_TOKEN / (1 << 20)
        assert abs(more - want) < 1.0 and (more > 0.0) == (want > 0.0), (c, more, want)


def test_406_the_plan_names_the_stage_it_was_priced_for_and_repricing_keeps_it(monkeypatch):
    got = []
    monkeypatch.setattr(ST, "_plan", lambda rows, prefix0, **kw: got.append((getattr(ST._CTX, "rope_stage", None), dict(getattr(ST._CTX, "reasons", {}) or {}))) or
                        ST.StagePlan(**{f.name: (f.default if f.default is not dataclasses.MISSING else (f.default_factory() if f.default_factory is not dataclasses.MISSING else
                                                                                                         ("pf2a" if f.name == "verdict" else ("" if f.type in ("str", str) else ([] if "List" in str(f.type) else 0)))))
                                        for f in dataclasses.fields(ST.StagePlan)}))
    p1 = ST.plan([2048], 0, v100_qsa=True)
    p2 = ST.plan([2048], 0, v100_qsa=True, rope_stage=2)
    assert (p1.rope_stage, p2.rope_stage) == (1, 2) and [g[0] for g in got] == [1, 2]
    assert getattr(ST._CTX, "rope_stage", None) in (None, 1), "the planning context is restored"
    assert dataclasses.replace(p2, tokens=5).rope_stage == 2


def test_406_the_scheduler_s_facts_carry_the_stage(monkeypatch):
    r1, r2 = _ns(multimodal_inputs=None, rope_stage=1), _ns(multimodal_inputs=None, rope_stage=2)
    assert Q.stage_of_reqs([]) == 1 and Q.stage_of_reqs([r1, _ns()]) == 1 and Q.stage_of_reqs([r1, r2]) == 2
    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_V100_YARN", raising=False)
    assert Q.text_only_of([r1, r2]) == (True, ""), "a stage-2 request is no reason against V100 QSA: the V100 has the stage's angles"
    assert Q.text_only_of([_ns(multimodal_inputs=object(), rope_stage=2)]) == (False, "image")
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_V100_YARN", "0")
    assert Q.text_only_of([r1, r2]) == (False, "yarn-stage-2")
    f = Q.Facts(True, "", 100, 1, "scheduler", __import__("time").monotonic(), False, 2)
    monkeypatch.setitem(Q._STATE, "facts", f)
    b = Q.begin_episode()
    assert b.rope_stage == 2 and Q.begin_episode(prefix0=5, requests=1).rope_stage == 2
    assert Q.Facts(None, "x", 0, 1, "none").rope_stage == 1


def test_406_every_planning_call_of_the_gate_carries_the_episode_s_stage():
    src = open(GA.__file__, encoding="utf-8").read()
    calls = [n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "plan"
             and isinstance(n.func.value, ast.Name) and n.func.value.id == "S"]
    assert len(calls) >= 9 and all(any(k.arg == "rope_stage" for k in c.keywords) for c in calls), "an S.plan(...) without rope_stage prices stage 1"
    assert "ep.plan_key = (n, int(f.prefix0), int(f.requests), None if f.text_only is None else bool(f.text_only), ep.rope_stage)" in src


# -- the host's episode: angles into the ARM, a plan of another stage is no plan ----------------------------------------------------------------


def _stage(card, attn):
    return _ns(card=card, attn=attn, l0=0, l1=1)


def _ep_run(plan_stages, rope_stage=1):
    run = object.__new__(EX.EpisodeRun)
    run.plan = _ns(stages=plan_stages, rope_stage=rope_stage)
    return run


@pytest.fixture
def staged(monkeypatch):
    monkeypatch.setitem(YS._ACTIVE, "original", ORIG)
    monkeypatch.setitem(YS._ACTIVE, "stages", 4)
    monkeypatch.setitem(YS._ACTIVE, "rotary_dim", 64)
    monkeypatch.setitem(YS._ACTIVE, "angles", {f: (tuple(float(np.float32(1.0 / (f * (i + 1)))) for i in range(32)), float(np.float32(1.0 + 0.05 * (f - 1)))) for f in (1, 2, 3, 4)})


def test_406_the_episode_takes_the_stage_s_angles_for_a_v100_with_qsa(staged, monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_V100_YARN", raising=False)
    v100 = sorted(Q.V100_CARDS)[0]
    run = _ep_run([_stage("3080a", 2), _stage(v100, 1)], rope_stage=2)
    assert run._yarn_stage_why(_ns(_rope_staged_offs=(ORIG,))) is None
    assert (run.rope_stage, run.rope_off) == (2, ORIG) and run.rope_inv == YS.stage_angles(2)[0] and run.rope_mscale == YS.stage_angles(2)[1]
    # no V100 QSA in the plan: no angles sent (the CUDA stage cards read the staged cache); stage 1: none either
    run = _ep_run([_stage("3080a", 2), _stage(v100, 0)], rope_stage=2)
    assert run._yarn_stage_why(_ns(_rope_staged_offs=(ORIG,))) is None and (run.rope_inv, run.rope_mscale) == ((), 1.0)
    run = _ep_run([_stage("3080a", 2), _stage(v100, 1)], rope_stage=2)
    assert run._yarn_stage_why(_ns(_rope_staged_offs=())) is None and (run.rope_stage, run.rope_inv) == (1, ())


def test_406_refusals_by_name_plan_of_a_lower_stage_port_off_no_angles(staged, monkeypatch):
    v100 = sorted(Q.V100_CARDS)[0]
    run = _ep_run([_stage("3080a", 2)], rope_stage=1)
    why = run._yarn_stage_why(_ns(_rope_staged_offs=(ORIG,)))
    assert why and "priced for stage 1" in why and "not booked" in why
    assert _ep_run([_stage("3080a", 2)], rope_stage=3)._yarn_stage_why(_ns(_rope_staged_offs=(ORIG,))) is None, "priced for MORE: over-booked, runs"
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_V100_YARN", "0")
    why = _ep_run([_stage("3080a", 2), _stage(v100, 1)], rope_stage=2)._yarn_stage_why(_ns(_rope_staged_offs=(ORIG,)))
    assert why and "V100" in why and "switched off" in why
    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_V100_YARN")
    monkeypatch.setitem(YS._ACTIVE, "angles", {})
    why = _ep_run([_stage("3080a", 2), _stage(v100, 1)], rope_stage=2)._yarn_stage_why(_ns(_rope_staged_offs=(ORIG,)))
    assert why and "no angles of that stage" in why


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
