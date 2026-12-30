# SPDX-License-Identifier: Apache-2.0
"""What the user asks to stay free (--user-reserve-mib) stays free in both phases of the 27B.

Group D books the rest an awake D was measured to hold beside its budget. That measurement had replaced the reserve too, so with 1800 MiB asked for on the
RTX 5090 an awake D left 848. The reserve comes on top of the rest now. The numbers the profile used to state as the user's (1800 / 1400 / 1400) are the
model's own headroom of group P: without a reserve both groups keep their size, and a reserve up to the headroom costs group P nothing.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt.managers import corridor_guard as CG  # noqa: E402
from flliper.srt.pdflip import form as F  # noqa: E402
from flliper.srt.pdflip import launcher as L  # noqa: E402

BIG, A, B = (f"GPU-{n}a00000{n}-0000-4000-8000-00000000000{n}" for n in (4, 5, 6))
#: one start of the 27B: what each group left on the cards for the other, the budgets, and the least memory that was free while the group was awake
P_RUN = dict(other={BIG: 3148, A: 2652, B: 2652}, budget=[25304, 15000, 14488], free=[1946, 9727, 5803])
D_RUN = dict(other={BIG: 1134, A: 850, B: 1076}, budget=[27784, 17120, 16912], free=[848, 787, 493])


def _cards():
    return L.order_cards([
        L.Card(nvml_index=0, uuid=BIG, name="NVIDIA GeForce RTX 5090", total_mib=32607, reserved_mib=496),
        L.Card(nvml_index=1, uuid=A, name="NVIDIA GeForce RTX 3080", total_mib=20480, reserved_mib=425),
        L.Card(nvml_index=2, uuid=B, name="NVIDIA GeForce RTX 3080", total_mib=20480, reserved_mib=425)])


def _budgets(group, reserve, log=lambda *_a: None, profile=F.PROFILE_QWEN27B):
    cards = _cards()
    kw = dict(user_reserve_by_card=dict(zip((BIG, A, B), reserve)), headroom_by_card=L.p_headroom_by_card(cards, profile))
    if group == "P":
        return L.budgets_from_dc(cards, dict(P_RUN["other"]), log, "P", overshoot_mib=list(L._pconst("P_OVERSHOOT_MIB", profile)), **kw)
    over, _ = L.d_overshoot_record(profile)
    return L.budgets_from_dc(cards, dict(D_RUN["other"]), log, "D", overshoot_mib=over, corridor_constrain=True,
                             charge_driver_carve=L.budget_charges_driver_carve(profile),
                             driver_carve_min_total_mib=L.driver_carve_min_total_mib(profile), **L.booked_rest_kwargs(cards, profile, "D"), **kw)


def test_without_a_reserve_both_groups_keep_their_size():
    assert _budgets("P", (0, 0, 0)) == P_RUN["budget"]
    assert _budgets("D", (0, 0, 0)) == D_RUN["budget"]


@pytest.mark.parametrize("reserve", [(0, 0, 0), (1800, 0, 0), (4000, 0, 0), (1800, 1400, 1400), (0, 3000, 2048)])
def test_the_reserve_is_free_in_both_phases(reserve):
    """A group whose budget is smaller by x leaves x more free than it did in that start."""
    for group, run in (("P", P_RUN), ("D", D_RUN)):
        free = [f + was - now for f, was, now in zip(run["free"], run["budget"], _budgets(group, reserve))]
        assert all(got >= want for got, want in zip(free, reserve)), (group, free, reserve)


def test_mutant_the_measured_rest_takes_the_reserve(monkeypatch):
    real = L.budgets_from_dc
    monkeypatch.setattr(L, "budgets_from_dc", lambda *a, **k: real(*a, **{**k, "user_reserve_by_card": {}}))
    with pytest.raises(AssertionError):
        test_the_reserve_is_free_in_both_phases((1800, 0, 0))


def test_a_reserve_up_to_the_headroom_costs_group_p_nothing():
    assert _budgets("P", (1800, 1400, 1400)) == P_RUN["budget"]
    assert _budgets("P", (4000, 0, 0)) == [25304 - 2200, 15000, 14488]
    assert _budgets("D", (1800, 1400, 1400)) == [27784 - 1800, 17120 - 1400, 16912 - 1400]


def test_the_headroom_goes_by_card_class_and_is_not_called_the_users():
    cards = _cards()
    other = L.Card(nvml_index=3, uuid="GPU-x", name="NVIDIA GeForce RTX 3090", total_mib=24576, reserved_mib=400)
    assert L.p_headroom_by_card([*cards, other], F.PROFILE_QWEN27B) == {BIG: 1800, A: 1400, B: 1400, "GPU-x": 0}
    assert set(L.p_headroom_by_card(cards, F.PROFILE_NEXTFLASH).values()) == {0}
    lines = []
    _budgets("D", (1800, 0, 0), lines.append)
    said = [ln for ln in lines if ln.startswith("budget D")]
    assert "- user_reserve 1800 (stays free, on top of the rest) MiB" in said[0] and said[1].endswith("- user_reserve 0 MiB")


def test_the_ranks_keep_it_free_in_a_change_too(monkeypatch):
    monkeypatch.delenv(CG.USER_RESERVE_ENV, raising=False)
    assert L.user_reserve_env({BIG: 0, A: 0}) == {} == L.user_reserve_env(None)
    env = L.user_reserve_env({BIG: 4000, A: 0})
    assert list(env) == [CG.USER_RESERVE_ENV] and json.loads(env[CG.USER_RESERVE_ENV]) == {BIG: 4000, A: 0}
    monkeypatch.setenv(CG.USER_RESERVE_ENV, env[CG.USER_RESERVE_ENV])
    assert CG.user_reserve_by_card() == {BIG: 4000, A: 0}


# -- a reserve the server cannot start with ---------------------------------------------------------------------------------------------------------
def test_the_largest_value_per_card():
    asked, seen = [5000, 0, 900], []

    def holds(v):
        seen.append(tuple(v))
        return v[0] + v[2] <= 3000
    most = L.largest_user_reserve(asked, holds, grain=64)
    assert most == [2048, None, None]                                   # 2048 + 900 fits, 2112 + 900 does not; 900 alone does not help beside 5000
    assert all(v[1] == 0 for v in seen) and len(seen) < 16
    assert L.largest_user_reserve([640], lambda v: True) == [640]


def _start(monkeypatch, tokens_per_mib=30.0, need_mib=9000):
    """A model whose K/V holds what the budgets leave beside ``need_mib`` a card."""
    asked = []

    def rows(cards, budgets, model, d_bs, **_kw):
        asked.append(list(budgets))
        room = [b - need_mib for b in budgets]
        ok = min(room) > 0
        return [SimpleNamespace(position="decode-bs1", feasible=ok, funded_ctx_tokens=int(sum(room) * tokens_per_mib) if ok else None)], []
    monkeypatch.setattr(L, "d_operating_point_rows", rows)
    return SimpleNamespace(model="m", max_kv_per_request=262144, d_tp_objective="decode-bs1", env_d=""), asked


def _refused(ns, reserve):
    budgets = [b - r for b, r in zip(D_RUN["budget"], reserve)]
    try:
        L.refuse_reserve_without_a_session(ns, _cards(), budgets, dict(zip((BIG, A, B), reserve)), 6)
    except L.PdFlipLaunchRefused as exc:
        return str(exc)
    return None


def test_a_reserve_that_leaves_no_session_is_refused_with_the_largest_that_does(monkeypatch):
    ns, asked = _start(monkeypatch, tokens_per_mib=10.0)
    assert _refused(ns, (0, 0, 0)) is None and asked == []               # nobody asked: nothing is computed
    assert _refused(ns, (4000, 0, 0)) is None
    text = _refused(ns, (12000, 0, 512))
    assert text.startswith("W198 PdFlipUserReserveTooLarge: group D does not fit beside --user-reserve-mib 12000,0,512. NVIDIA GeForce RTX 5090 (nvml0): asked 12000")
    most = int(re.search(r"nvml0\): asked 12000 MiB, at most (\d+) MiB", text)[1])
    assert _refused(ns, (most, 0, 512)) is None and _refused(ns, (most + 64, 0, 512)) is not None
    assert "nvml2): asked 512 MiB, no value works while the other cards" in text and "nvml1" not in text and "one session needs 262144" in text


def test_a_model_that_sees_no_session_anyway_says_nothing_about_the_reserve(monkeypatch):
    ns, _asked = _start(monkeypatch, tokens_per_mib=1.0)
    assert _refused(ns, (4000, 0, 0)) is None


# -- the launcher's whole plan, without cards -------------------------------------------------------------------------------------------------------
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_27b_on_another_machine_1228 as T  # noqa: E402


@pytest.mark.skipif(not (T.ENTRY.is_file() and all(p.exists() for p in [T.CARDS, *T.CHECKPOINTS])), reason="docker/ and the checkpoints' stubs are not here")
class TestTheWholePlan:
    def plan(self, reserve):
        with tempfile.TemporaryDirectory() as home:
            env, out, profiles = T.seeded_home(home), Path(home) / "plan.txt", Path(home) / "profiles"
            env["FLLIPER_RIG_ROOT"] = os.path.join(home, "rig")
            shutil.copytree(T.PROFILES, profiles)
            if reserve:
                with open(profiles / "27b.env", "a", encoding="utf-8") as f:
                    f.write(f"\nPROFILE_ARGS+=(--user-reserve-mib {reserve})\n")
            run = subprocess.run([sys.executable, "-W", "ignore", "-c", T.TestTheSameCardsElsewhere.ON_A_HOST, "104,110", "golden", "--tree", str(T.ROOT), "--profile",
                                  str(profiles / "27b.env"), "--replay", str(T.CARDS), *(x for c in T.CHECKPOINTS for x in ("--checkpoint-snapshot", str(c))), "--out", str(out)],
                                 env=env, capture_output=True, text=True, timeout=900)
            assert out.is_file(), (run.stdout + run.stderr)[-2000:]
            return out.read_text(encoding="utf-8")

    @staticmethod
    def budgets(text, group):
        return [int(x) for x in re.findall(rf"budget {group}(?:\(dry, expectation\))? group={group} ordinal=\d .*?: (\d+) MiB = total", text)]

    def test_the_profile_asks_for_nothing_and_a_reserve_is_taken_from_both(self):
        plain, more = self.plan(""), self.plan("4000,0,0")
        assert "rc=0 exc=None" in plain and "rc=0 exc=None" in more
        assert re.search(r"PP-CUT solver: objective=makespan layers=44,11,9 ", plain)
        assert self.budgets(plain, "P") == [25304, 15000, 14488]
        assert [a - b for a, b in zip(self.budgets(plain, "D"), self.budgets(more, "D"))] == [4000, 0, 0]
        assert [a - b for a, b in zip(self.budgets(plain, "P"), self.budgets(more, "P"))] == [2200, 0, 0]
        assert CG.USER_RESERVE_ENV + "=" not in plain and more.count(CG.USER_RESERVE_ENV + "=") >= 2        # both groups' ranks

    def test_a_value_that_is_too_large_is_refused_and_the_named_one_starts(self):
        text = self.plan("20000,0,0")
        most = re.search(r"exc=PdFlipLaunchRefused: W198 .*?asked 20000 MiB, at most (\d+) MiB", text)
        assert most, text[:1500]
        assert "rc=0 exc=None" in self.plan(f"{most[1]},0,0")
        assert "W198 " in self.plan(f"{int(most[1]) + 64},0,0")
