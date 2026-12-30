"""formhp-pf2b-qsarunner-1109, follow-up (END2 V3, V100 side; review ce885f487):

(1) a V100 that refuses its ARM by name (after a poisoned context -- sticky=1 context_lost -- it refuses EVERY ARM until the process restarts) is counted by the
    host as a CARD ERROR, once per card and episode; the third takes it out of PF2b (``set_pf2b_excluded``); decode untouched, named; the QSA refusal
    (0x5153) and a 3080's refusal are not counted;
(2) the KEPT stage of a V100 (END2 verdict FAILED): the host books the share as the named item ``pf2b_kept`` of the V100's account at the Hauptverteiler,
    never reuses it, and releases it at the V100's ERROR-RESET (the ARM ack of a later episode);
(3) ``ep.requests`` (the gate's count the plan is priced with) and the ARM's ``max_reqs`` (``n_req``, what the V100 sizes its pages with) are the same number.

Every point has a mutant (the invariant is a ``check_*`` function; the mutant test patches the module and the check must go RED). CPU only. No bit-equality.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import types

import pytest

from flliper.srt import formhp_pf2b_book as B
from flliper.srt import formhp_pf2b_boot as BT
from flliper.srt import formhp_pf2b_exec as X
from flliper.srt import formhp_pf2b_gate as G
from flliper.srt import formhp_pf2b_order as OR
from flliper.srt import formhp_pf2b_qsa as Q
from flliper.srt import formhp_pf2b_regions as RG
from flliper.srt import formhp_pf2b_stages as S
from flliper.srt import formhp_vram_haus as VH
from flliper.srt.layers.moe import formhp_control as FC
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=40, suite="base-a-test-cpu")

# vramask-1110: these planner cases reason about plans WITH V100 cards -> they say so, explicitly (conftest ``v100_measured``: a measured free figure stands in for the seat's answer)
pytestmark = pytest.mark.usefixtures("v100_measured")

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("pf2b_qsarunner_tests_for_v3", os.path.join(_HERE, "test_formhp_pf2b_qsarunner_1109.py"))
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)           # the runner tests' helpers (v100_episode / QsaNackControl / BOTH ...) -- reused, not rebuilt
T = R.T


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in (S.ENV, S.RUNNER_ENV, S.ORDER_ENV, S.V100_QSA_ENV, S.V100_GRAPH_ENV, S.SEGMENTS_ENV, "FLLIPER_FORMHP_PF2B_PLE_LAYERS", "FLLIPER_FORMHP_PF2B_RUNNER"):
        monkeypatch.delenv(k, raising=False)
    R._MP["mp"] = monkeypatch
    S.reset_for_tests()
    S.set_ple_layers({1})
    Q.reset_for_tests()
    G.reset_for_tests()
    X.reset_for_tests()
    B._HOST_EXTRA["mib"] = 0.0
    monkeypatch.setattr(VH.BOSS, "_kept_regions", [])
    monkeypatch.setattr(FC, "tier_map_digest", lambda m, prefer_host=False: b"fp000000")
    monkeypatch.setattr(RG, "plan_regions", lambda ms, segs, ho, **kw: types.SimpleNamespace(routes=T._all_routes(segs), regions={}))
    monkeypatch.setattr(BT, "fits", lambda rp, specs: None)
    yield
    X.reset_for_tests()
    G.reset_for_tests()
    Q.reset_for_tests()
    S.set_ple_layers({1})
    S.reset_for_tests()


class RefuseControl(T.FakeControl):
    """An ARM that a peer refuses; the NACK detail as ``HostControl._note_nack`` makes it (layer / expert / capacity / held of the four u16)."""

    def __init__(self, peer, expert=0, capacity=0, held=0):
        super().__init__(nack_ops={OR.OP_ARM})
        self.peer, self.d = peer, dict(layer=1, expert=expert, capacity=capacity, held=held)

    def take_nacks(self, job):
        return [dict(self.d, peer=self.peer, seat=1, job=job)] if OR.split_job(job)[0] in self.nack_ops else []


def _next_episode(ex, plan_need=None):
    ep = T.FakeEp(R.qsa_plan(need=plan_need or {"5090": 100.0, "v100a": 3000.0}))
    ep.v100_qsa, ep.qsa_why, ep.requests, ep.prefix0, ep.rest_rows = True, "", 1, R.PRE, sum(R.ROWS)
    ex.ep_source = lambda: ep
    ex.env_factory().swap_builder = lambda p, b, mr: T._v100_swap()          # every episode its own place swap (the first one ended)
    return ep


# =============================================================================================================================================
# (1) the V100's named ARM refusal = a card error, once per card and episode; the third excludes the card
# =============================================================================================================================================


def check_arm_refusal_counts_and_excludes(caplog=None):
    S.set_rope_stage1_limit(262144)
    ex, ep, ctl, haus = R.v100_episode(control=RefuseControl(peer=3))
    ex.on_forward(T.MR, T.batch([8]))
    assert ex.run.phase == "ended" and "ARM refused by a peer" in ex.run.reason
    assert X._ERRORS.get("v100a") == 1 and "v100a" not in S.pf2b_excluded()
    assert not X._PENDING_RESET, "a refusal is no failure of the host: no reset record"
    ex.on_forward(T.MR, T.batch([8]))                                             # the same episode again: counted ONCE per (card, episode)
    assert X._ERRORS.get("v100a") == 1
    ep2 = _next_episode(ex)
    ex.on_forward(T.MR, T.batch([8]))
    assert X._ERRORS.get("v100a") == 2 and "v100a" not in S.pf2b_excluded()
    ep3 = _next_episode(ex)
    ex.on_forward(T.MR, T.batch([8]))
    assert X._ERRORS.get("v100a") == 3 and "v100a" in S.pf2b_excluded()           # the third: out of PF2b
    S.set_qsa_capable(R.CAP)
    p = S.plan(R.ROWS, R.PRE, rs=R.crafted_rates(), v100_qsa=True)
    assert all(st.card != "v100a" for st in p.stages), p.stages                    # the planner gives it no stage any more


def test_v1_v100_arm_refusal_is_a_card_error_once_per_card_and_episode_third_excludes(caplog):
    caplog.set_level(logging.INFO, logger=X.__name__)
    check_arm_refusal_counts_and_excludes()
    msgs = [r.getMessage() for r in caplog.records]
    assert any("ARM refused by v100a rank=3: counted as a card error once per card and episode" in m and "decode is untouched" in m for m in msgs)
    assert any("EXCLUDED card=v100a" in m and "decode and every other path unaffected" in m for m in msgs)


def test_v1_not_counted_qsa_policy_3080_or_a_host_nack():
    S.set_rope_stage1_limit(262144)
    for ctl in (RefuseControl(peer=3, expert=Q.NACK_QSA, capacity=1, held=256),      # the V100's QSA refusal: a policy
                RefuseControl(peer=1),                                                # a 3080
                RefuseControl(peer=-1)):
        X.reset_for_tests()
        ex, ep, c, haus = R.v100_episode(control=ctl)
        ex.on_forward(T.MR, T.batch([8]))
        assert ex.run.phase == "ended" and not X._ERRORS, (ctl.d, ctl.peer, X._ERRORS)


def test_mutant_arm_refusal_not_counted_is_red(monkeypatch):
    monkeypatch.setattr(X.EpisodeRun, "_arm_card_errors", lambda self, nacks: None)
    with pytest.raises(AssertionError):
        check_arm_refusal_counts_and_excludes()


# =============================================================================================================================================
# (2) KEPT of a V100: a named item on its account, never reused, released at its ERROR-RESET
# =============================================================================================================================================


class FakePage:
    world = 5

    def __init__(self, failed):
        self.failed = dict(failed)

    def verdict(self, r):
        return (0, self.failed.get(int(r), 0))


def check_v100_kept_booked_then_released(monkeypatch):
    S.set_rope_stage1_limit(262144)
    ex, ep, ctl, haus = R.v100_episode(plan=R.qsa_plan(need={"5090": 100.0, "v100a": 3000.0}))
    ex.on_forward(T.MR, T.batch([8]))
    run = ex.run
    booked = run.v100_booked[3]
    assert booked == pytest.approx(3000.0 - R.W_PLAN + R.W_FAKE + R.GRAPH)     # S5a: + the graph pool Posten of the V100's ONE ask (the seed while unmeasured)
    monkeypatch.setattr(X.E2, "page", lambda: FakePage({3: run.episode, 4: run.episode}))      # the host's ONE scan: v100a FAILED this episode (v100b has no stage)
    run._scan_failed(run.episode)
    assert run.v100_failed == [3] and X._ERRORS.get("v100a") == 1                               # the failure is counted AND the kept share is queued
    assert VH.BOSS.kept_mib(3) == 0.0                                                          # booked on the scheduler thread at C3, not on J
    run._keep_v100()
    assert VH.BOSS.kept_mib(3) == pytest.approx(booked) and [k.card for k in VH.BOSS.kept_regions()] == [3]
    assert VH.BOSS.kept_regions()[0].releasable
    run._keep_v100()                                                                          # asked twice: booked once
    assert VH.BOSS.kept_mib(3) == pytest.approx(booked)
    # a TP region kept by END2 (3080) is NEVER released by a V100's reset
    VH.BOSS.keep_region(run.episode, 1, 50.0, "tp region")
    # the next episode: its ARM is acked = the V100's ERROR-RESET passed clean -> released (the 3080's item stays)
    ep2 = _next_episode(ex)
    T._until_ready(ex, T.batch([8]))
    assert ex.run.phase != "ended", ex.run.reason
    assert VH.BOSS.kept_mib(3) == 0.0, "the V100's KEPT item must be released at its ERROR-RESET"
    assert VH.BOSS.kept_mib(1) == pytest.approx(50.0)


def test_v2_v100_kept_is_booked_not_reused_and_released_at_error_reset(monkeypatch):
    check_v100_kept_booked_then_released(monkeypatch)


def test_v2_the_kept_item_shows_on_the_account_and_a_refused_arm_does_not_release_it(monkeypatch):
    VH.BOSS.keep_region(7, 3, 400.0, "v100 stage kept", None, releasable=True)
    assert VH.BOSS.kept_mib(3) == 400.0
    S.set_rope_stage1_limit(262144)
    ex, ep, ctl, haus = R.v100_episode(control=RefuseControl(peer=3))
    ex.on_forward(T.MR, T.batch([8]))
    assert ex.run.phase == "ended" and VH.BOSS.kept_mib(3) == 400.0                                # the V100 refused its ARM: still held, not released
    assert VH.BOSS.release_kept(3) == 400.0 and VH.BOSS.release_kept(3) == 0.0 and VH.BOSS.kept_mib(3) == 0.0
    VH.BOSS.keep_region(8, 1, 10.0, "tp")
    assert VH.BOSS.release_kept(1) == 0.0 and VH.BOSS.kept_mib(1) == 10.0                          # a TP region is never releasable


def test_mutant_kept_not_booked_is_red(monkeypatch):
    monkeypatch.setattr(X.EpisodeRun, "_keep_v100", lambda self: None)
    with pytest.raises(AssertionError):
        check_v100_kept_booked_then_released(monkeypatch)


def test_mutant_kept_never_released_is_red(monkeypatch):
    monkeypatch.setattr(X.EpisodeRun, "_release_kept_v100", lambda self: None)
    with pytest.raises(AssertionError):
        check_v100_kept_booked_then_released(monkeypatch)


def test_mutant_kept_released_by_any_card_is_red(monkeypatch):
    cls = type(VH.BOSS)

    def wrong(self, card, why="x"):
        gone = list(self._kept_regions)
        self._kept_regions[:] = []                                                                   # the danger: a reset frees every kept item
        return float(sum(k.mib for k in gone))

    monkeypatch.setattr(cls, "release_kept", wrong)
    with pytest.raises(AssertionError):
        check_v100_kept_booked_then_released(monkeypatch)


# =============================================================================================================================================
# (3) ep.requests == the ARM's max_reqs
# =============================================================================================================================================


def _arm_max_reqs(ctl):
    arms = [c for op, c in ctl.sent if op == OR.OP_ARM]
    assert arms
    return int(arms[0][0][3])


def check_arm_max_reqs_is_the_planned_requests():
    S.set_rope_stage1_limit(262144)
    ex, ep, ctl, haus = R.v100_episode()
    ep.requests = 3                                                                  # the gate priced the plan for 3 requests; the first batch seats 1
    T._until_ready(ex, T.batch([8]))
    assert ex.run.n_req == 3 and ex.run.req_planned == 3
    assert _arm_max_reqs(ctl) == 3, "the ARM's max_reqs (the V100's page count per request) is not the number the plan was priced with"
    assert ex.run.passes.max_reqs == 3 and ex.run.order.max_reqs == 3


def test_v3_arm_max_reqs_is_the_planned_requests():
    check_arm_max_reqs_is_the_planned_requests()


def test_mutant_arm_max_reqs_from_the_first_batch_is_red(monkeypatch):
    real = X.EpisodeRun._region_plan

    def mutant(self, mr, fb):
        out = real(self, mr, fb)
        self.n_req = max(1, len(X.pass_reqs(fb)))                                    # the old rule
        return out

    monkeypatch.setattr(X.EpisodeRun, "_region_plan", mutant)
    with pytest.raises(AssertionError):
        check_arm_max_reqs_is_the_planned_requests()


def test_v3_a_bigger_batch_than_planned_is_refused_by_name_when_a_v100_holds_qsa(caplog):
    caplog.set_level(logging.INFO, logger=Q.__name__)
    S.set_rope_stage1_limit(262144)
    ex, ep, ctl, haus = R.v100_episode()
    ep.requests = 1
    assert ex.on_forward(T.MR, T.batch([8, 8])) is None
    assert ex.run.phase == "ended" and "planned for 1 request(s), the first batch has 2" in ex.run.reason, ex.run.reason
    assert not haus[3].asks and not ctl.sent                                         # nothing booked, no ARM: today's path
    ls = R.qsa_lines(caplog)
    assert len(ls) == 1 and "outcome=precheck-refused" in ls[0]


def test_v3_no_v100_qsa_layer_a_bigger_batch_goes_on_with_its_own_count():
    ex, ep, ctl, haus = R.v100_episode(plan=T.plan_of([("5090", 0, 4), ("v100a", 4, 8)]), x=None)
    ep.requests = 1
    T._until_ready(ex, T.batch([8, 8]))
    assert ex.run.n_req == 2 and _arm_max_reqs(ctl) == 2


def test_v3_the_state_capacity_caps_the_planned_count_and_the_line_names_it(caplog):
    caplog.set_level(logging.INFO, logger=Q.__name__)
    S.set_rope_stage1_limit(262144)
    ex, ep, ctl, haus = R.v100_episode(boot=T.FakeBoot(state_reqs=2))
    ep.requests = 5
    T._until_ready(ex, T.batch([8]))
    assert ex.run.n_req == 2 and _arm_max_reqs(ctl) == 2
    ls = R.qsa_lines(caplog)
    assert ls and "requests=5" in ls[0] and "arm_max_reqs=" in ls[0]


def test_v3_the_gate_count_is_the_planners_count(monkeypatch):
    """The same number all the way: scheduler facts -> Episode.requests -> plan(requests=) (the V100 KV hold) -> ep.requests read by the executor."""
    R.active_gate(monkeypatch)
    monkeypatch.setenv(X.OTHERS_HOLD_ENV, "0")       # (295) the count of a pass that seats several requests: the switch of (291) off
    seen = []
    real = S.plan
    monkeypatch.setattr(S, "plan", lambda rows, prefix0=0, **kw: seen.append(kw.get("requests")) or real(rows, prefix0, **kw))
    R.note(R.Sched([R.Req(prefix=1000), R.Req(prefix=2000), R.Req(prefix=3000)]))
    ep = G.episode_begin(13440 * 5, sync=True)
    assert ep.requests == 3 and seen[-1] == 3
    monkeypatch.delenv(X.OTHERS_HOLD_ENV)             # (295) with the others waiting ((291), the default): one, all the way
    R.note(R.Sched([R.Req(prefix=1000), R.Req(prefix=2000), R.Req(prefix=3000)]))
    ep1 = G.episode_begin(13440 * 5, sync=True)
    assert ep1.requests == 1 and seen[-1] == 1


# =============================================================================================================================================
# ONE code: payload_spec / ks_tail_positions live in the import-free formhp_pf2b_program (the V100 stage loads the file by path)
# =============================================================================================================================================

import ast
import subprocess
import sys

from flliper.srt import formhp_pf2b_program as P
from flliper.srt import formhp_pf2b_stagesvc as SVC

_STDLIB = {"collections", "dataclasses", "struct", "typing", "__future__"}


def check_program_import_free(src: str) -> None:
    """formhp_pf2b_program imports the standard library only at module level -- no flliper, no torch, no numpy -- and the moved wire-spec functions
    (payload_spec / ks_tail_positions) contain no import at all: the V100 peer loads this file BY PATH in an interpreter that must never see flliper
    (python -I) and it is the one place the wire spec is defined. (The file's older planner-side helpers import flliper LAZILY inside their bodies --
    never run by the V100 -- and are not part of what this pins.)"""
    tree = ast.parse(src)
    bad = []
    for n in tree.body:
        if isinstance(n, ast.Import):
            bad += [a.name for a in n.names if a.name.split(".")[0] not in _STDLIB]
        elif isinstance(n, ast.ImportFrom) and (n.level or (n.module or "").split(".")[0] not in _STDLIB):
            bad.append(("." * n.level) + (n.module or ""))
    assert not bad, f"formhp_pf2b_program imports {bad} at module level"
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and n.name in ("payload_spec", "ks_tail_positions", "ck_group_starts", "ck_cells"):
            inner = [m for m in ast.walk(n) if isinstance(m, (ast.Import, ast.ImportFrom))]
            assert not inner, f"{n.name} imports inside its body ({len(inner)})"
    # nowhere -- in a function body either -- an ABSOLUTE flliper import, except behind an ``if __name__.startswith("flliper.")`` guard: the V100 loads this
    # file by path under ``python -I`` in a venv without flliper; the host / planner helpers use package-relative imports (``from . import x``)
    def guarded(node: ast.AST) -> bool:
        return (isinstance(node, ast.If) and "__name__" in ast.dump(node.test) and "startswith" in ast.dump(node.test) and "flliper" in ast.dump(node.test))

    def walk(node: ast.AST, ok: bool) -> None:
        for ch in ast.iter_child_nodes(node):
            g = ok or (guarded(node) and ch in node.body)
            if isinstance(ch, ast.Import) and not g:
                bad.append("import " + ",".join(a.name for a in ch.names) if any(a.name.split(".")[0] in ("flliper", "torch", "numpy") for a in ch.names) else None)
            elif isinstance(ch, ast.ImportFrom) and not g and not ch.level and (ch.module or "").split(".")[0] == "flliper":
                bad.append(f"from {ch.module} import ...")
            walk(ch, g)

    walk(tree, False)
    bad = [b for b in bad if b]
    assert not bad, f"formhp_pf2b_program has an absolute flliper import in a body: {bad}"


def test_one_code_program_py_stays_import_free_ast():
    check_program_import_free(open(P.__file__).read())


@pytest.mark.parametrize("line", ["import torch", "from flliper.srt import formhp_pf2b_pools", "import numpy as np", "from . import x"])
def test_mutant_an_import_in_program_py_is_red(line):
    with pytest.raises(AssertionError):
        check_program_import_free(open(P.__file__).read() + f"\n{line}\n")


def test_mutant_an_absolute_flliper_lazy_import_in_a_body_is_red():
    src = open(P.__file__).read()
    assert "from . import formhp_drvprog as D" in src
    with pytest.raises(AssertionError):
        check_program_import_free(src.replace("from . import formhp_drvprog as D", "from flliper.srt import formhp_drvprog as D", 1))
    guarded = src.replace("    from . import formhp_drvprog as D   # package-relative (host / planner side)\n",
                          "    if __name__.startswith(\"flliper.\"):\n        from flliper.srt import formhp_drvprog as D\n", 1)
    check_program_import_free(guarded)             # behind the __name__ guard it is allowed


def test_program_py_is_byte_equal_to_the_v100rest_line_in_the_three_lazy_imports():
    for line in ("from .formhp_pf2b_frame import framed_bytes   # package-relative (host / planner side; see formhp_pf2b_order.host_send)",
                 "from . import formhp_pf2b_stages as S   # package-relative (host / planner side)",
                 "from . import formhp_drvprog as D   # package-relative (host / planner side)"):
        assert line in open(P.__file__).read(), line


def test_mutant_an_import_inside_payload_spec_is_red():
    src = open(P.__file__).read()
    src = src.replace('    out: List[Tuple[str, Tuple[int, ...], Any]] = []\n    for l in attn:', '    from flliper.srt.formhp_pf2b_pools import WB_QK\n    out: List[Tuple[str, Tuple[int, ...], Any]] = []\n    for l in attn:', 1)
    assert "from flliper.srt.formhp_pf2b_pools import WB_QK" in src
    with pytest.raises(AssertionError):
        check_program_import_free(src)


def test_one_code_the_host_uses_the_same_function_objects():
    assert X.payload_spec is P.payload_spec and X.ks_tail_positions is P.ks_tail_positions
    assert "def payload_spec" not in open(SVC.__file__).read(), "a second copy in the 3080 stage service"      # it calls EX.payload_spec = the same object
    assert "def payload_spec" not in open(X.__file__).read() and "def ks_tail_positions" not in open(X.__file__).read(), "a second copy in exec"


def test_one_code_ck_cells_live_in_program_and_exec_gathers_with_them(monkeypatch):
    import torch

    assert X.ck_group_starts is P.ck_group_starts and "def ck_group_starts" not in open(X.__file__).read()
    assert P.ck_group_starts(range(4, 12), 4) == [0, 4] and P.ck_group_starts([3, 4, 5, 8], 4) == [1, 3] and P.ck_group_starts(range(8), 0) == []
    assert P.ck_cells([16, 17, 18, 19, 20, 21, 22, 23], range(4, 12), 4) == [4, 5]
    loc = torch.arange(16, 24)
    assert X.ck_locs(loc, range(4, 12), 4).tolist() == P.ck_cells(loc.tolist(), range(4, 12), 4)           # the same cells, tensor and plain
    assert X.ck_locs(loc, range(1, 4), 4).numel() == 0 and X.ck_locs(loc, range(8), 0).numel() == 0
    monkeypatch.setattr(X, "ck_group_starts", lambda positions, ratio: [0])   # a mutant raster (only the first token starts a group)
    assert X.ck_locs(loc, range(4, 12), 4).tolist() != P.ck_cells(loc.tolist(), range(4, 12), 4)


def test_one_code_the_keys_are_pinned_to_the_pools_and_the_layer_split():
    from flliper.srt.formhp_pf2b_pools import WB_QK, WB_QS
    from flliper.srt.pdflip import p_layer_split as PLS

    assert (P.WB_K, P.WB_V, P.WB_SSM, P.WB_QK, P.WB_QS) == (PLS.WB_K, PLS.WB_V, PLS.WB_SSM, WB_QK, WB_QS)


def test_one_code_the_spec_order_and_content_are_unchanged():
    import torch

    k = torch.zeros(64, 2, 3, dtype=torch.float16)
    ck = torch.zeros(16, 1, 5, dtype=torch.bfloat16)
    ks = torch.zeros(8, 1, 5, dtype=torch.bfloat16)
    st = (torch.zeros(4, 7), torch.zeros(4, 2, 2, dtype=torch.float16))
    spec = P.payload_spec([3, 7], [4], lambda l: (k, k), lambda l: st, 6, 1, gdn_wb=True, qsa_ck=lambda l: ck, n_ck=2, qsa_ks=lambda l: ks, n_ks=3)
    assert [x[0] for x in spec] == sorted(x[0] for x in spec)
    assert [x[0] for x in spec][:3] == ["pf2b_qsa_ck:3", "pf2b_qsa_ck:7", "pf2b_qsa_ks:3"]            # ck, then ks, then swing_*
    d = {x[0]: x for x in spec}
    assert d["pf2b_qsa_ks:7"][1:] == ((3, 1, 5), torch.bfloat16) and d["swing_k:3"][1:] == ((6, 2, 3), torch.float16)
    assert d["swing_ssm:4.1"][1:] == ((1, 2, 2), torch.float16)
    assert X.spec_bytes(spec) == sum(int(torch.empty((), dtype=dt).element_size()) * int(torch.Size(sh).numel()) for _k, sh, dt in spec)


def test_one_code_loads_by_path_in_an_isolated_interpreter_without_flliper_or_torch():
    """The V100 peer's way: the file by path, ``python -I`` (no flliper on the path), no torch: payload_spec / ks_tail_positions work on duck-typed pools."""
    code = (
        "import importlib.util, sys, types\n"
        "spec = importlib.util.spec_from_file_location('pf2b_program_bypath', sys.argv[1]); m = importlib.util.module_from_spec(spec)\n"
        "sys.modules[spec.name] = m; spec.loader.exec_module(m)\n"
        "assert 'flliper' not in sys.modules and 'torch' not in sys.modules, sorted(k for k in sys.modules if k.split('.')[0] in ('flliper', 'torch'))\n"
        "class T:\n"
        "    def __init__(s, shape, dtype): s.shape, s.dtype = shape, dtype\n"
        "k = T((64, 2, 3), 'f16'); ck = T((16, 1, 5), 'bf16'); ks = T((8, 1, 5), 'bf16')\n"
        "sp = m.payload_spec([7], [], lambda l: (k, k), lambda l: (), 6, 0, gdn_wb=False, qsa_ck=lambda l: ck, n_ck=2, qsa_ks=lambda l: ks, n_ks=3)\n"
        "assert [x[0] for x in sp] == ['pf2b_qsa_ck:7', 'pf2b_qsa_ks:7', 'swing_k:7', 'swing_v:7'], sp\n"
        "seg = lambda req, pos0, length: types.SimpleNamespace(req=req, pos0=pos0, length=length)\n"
        "assert m.ck_group_starts([4, 5, 6, 7, 8], 4) == [0, 4] and m.ck_cells([16, 17, 18, 19, 20], [4, 5, 6, 7, 8], 4) == [4, 5]\n"
        "assert m.ks_tail_positions([seg(0, 0, 10), seg(1, 4, 3)], 4) == [(0, 8), (0, 9), (1, 4), (1, 5), (1, 6)], m.ks_tail_positions([seg(0, 0, 10), seg(1, 4, 3)], 4)\n"
        "print('OK')\n")
    r = subprocess.run([sys.executable, "-I", "-c", code, P.__file__], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and "OK" in r.stdout, (r.stdout, r.stderr)
