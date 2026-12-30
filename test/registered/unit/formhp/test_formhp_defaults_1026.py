"""Form B defaults of 26.10. (three night-time workarounds became code defaults).

1. Marlin call form: ``filtered`` is the default of FLLIPER_FORMHP_MARLIN_CALL (the module/default pins are in
   test_formhp_marlin_compact_n.py; here the launcher/refusal side of items 2 and 3 is pinned).
2. DFLASH solo x compact draft cache: the launcher states FLLIPER_DFLASH_SOLO_COMPACT=1 in group D's env under --formhp
   (dflash2 drafter), keeps the window flag next to solo, and the worker allows the pair by default under FLLIPER_FORMHP.
3. Form-A-only value refusals (``refusals.FORM_A_ONLY_CODES``) are passed by the --formhp scope; host-capacity value refusals
   and everything not forceable still refuse.

CPU only: no NVML, no CUDA.
"""

from __future__ import annotations

import os
import shlex

import pytest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt.pdflip import formhp_launch as F
from flliper.srt.pdflip import launcher, refusals

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="stage-a-test-cpu")


def _ns(argv):
    return launcher.build_parser().parse_args(["--tree", "/t", "--tag", "x"] + list(argv))


def _apply(*extra, drafter="dflash2", env_d=""):
    argv = ["--formhp", "--formhp-drafter", drafter]
    words = F.drafter_words(F.FormHpOptions(drafter=drafter, model_path="/m"))
    argv += ["--extra-d", shlex.join(words)]
    if env_d:
        argv += ["--env-d", env_d]
    argv += list(extra)
    ns = _ns(argv)
    F.apply_formhp(ns, argv, {})
    return ns, F.parse_env_spec(ns.env_d)


# ---------------------------------------------------------------- 2. solo x compact
def test_launcher_states_solo_compact_for_dflash2():
    _ns_, env = _apply()
    assert env["FLLIPER_DFLASH_SOLO_COMPACT"] == "1"
    assert env["FLLIPER_FORMHP"] == "1"


def test_launcher_states_nothing_for_the_mtp_drafter():
    _ns_, env = _apply(drafter="mtp")
    assert "FLLIPER_DFLASH_SOLO_COMPACT" not in env


def test_explicit_env_d_wins_over_the_default():
    _ns_, env = _apply(env_d="FLLIPER_DFLASH_SOLO_COMPACT=0")
    assert env["FLLIPER_DFLASH_SOLO_COMPACT"] == "0"


def _flags(monkeypatch, placement, formhp):
    monkeypatch.setattr(launcher, "spec_form_is_dflash", lambda: True)
    monkeypatch.setattr(launcher, "dflash_placement", lambda: placement)
    monkeypatch.setitem(launcher._SPEC_FORM, "formhp", formhp)
    return launcher.spec_flags(producer=False)


def test_spec_flags_keep_the_window_next_to_solo_under_formhp(monkeypatch):
    f = _flags(monkeypatch, "solo", True)
    assert "--speculative-draft-window-size" in f and f[f.index("--speculative-draft-placement") + 1] == "solo"


def test_spec_flags_without_formhp_are_unchanged(monkeypatch):
    # 2e2820aa3 (review 26.10. BUG-2): solo keeps the compact window flag next to the placement flag on every
    # boot, Form B or not (the worker gates solo x compact by FLLIPER_DFLASH_SOLO_COMPACT / FLLIPER_FORMHP).
    f = _flags(monkeypatch, "solo", False)
    assert "--speculative-draft-window-size" in f and f[f.index("--speculative-draft-placement") + 1] == "solo"
    f = _flags(monkeypatch, "split", False)
    assert "--speculative-draft-window-size" in f and "--speculative-draft-placement" not in f


def test_apply_spec_form_records_the_formhp_scope(monkeypatch):
    saved = dict(launcher._SPEC_FORM)
    try:
        ns = _ns(["--formhp"])
        launcher.apply_spec_form(ns)
        assert launcher._SPEC_FORM["formhp"] is True
        launcher.apply_spec_form(_ns([]))
        assert launcher._SPEC_FORM["formhp"] is False
    finally:
        launcher._SPEC_FORM.clear()
        launcher._SPEC_FORM.update(saved)


def test_worker_allows_solo_compact_by_default_only_under_formhp(monkeypatch):
    from flliper.srt.speculative import dflash_worker_v2 as W

    monkeypatch.delenv(W.SOLO_COMPACT_ENV, raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP", raising=False)
    assert W.solo_compact_allowed()[0] is False
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    ok, why = W.solo_compact_allowed()
    assert ok is True and "FLLIPER_FORMHP" in why
    monkeypatch.setenv(W.SOLO_COMPACT_ENV, "0")
    assert W.solo_compact_allowed()[0] is False, "an explicit 0 restores the refusal even under Form B"
    monkeypatch.delenv("FLLIPER_FORMHP")
    monkeypatch.setenv(W.SOLO_COMPACT_ENV, "1")
    assert W.solo_compact_allowed()[0] is True, "the old A/B env keeps working outside Form B"


# ---------------------------------------------------------------- 3. Form-A-only refusals
@pytest.fixture
def clean_refusals():
    refusals.arm(False)
    saved = os.environ.pop(refusals.ENV_FORCED_BOOT, None)
    yield
    refusals.arm(False)
    os.environ.pop(refusals.ENV_FORCED_BOOT, None)
    if saved is not None:
        os.environ[refusals.ENV_FORCED_BOOT] = saved


class _Boom(Exception):
    pass


def test_form_a_only_codes_are_registered_value_refusals():
    for code in refusals.FORM_A_ONLY_CODES:
        r = refusals.by_code(code)
        assert r is not None and r.forcebar, code
    # host capacity is valid for any layout: never in the Form-A-only scope
    for code in ("HOST-DISK", "SHM", "STORE", "MEMAVAIL", "PROFIL-STATUS"):
        assert code not in refusals.FORM_A_ONLY_CODES


def test_scoped_arm_passes_form_a_codes_and_refuses_the_rest(clean_refusals):
    seen = []
    refusals.arm(True, sink=lambda c, t: seen.append(c), only=refusals.FORM_A_ONLY_CODES)
    lines = []
    for code in refusals.FORM_A_ONLY_CODES:
        refusals.refuse_value(code, f"{code} text", _Boom, log=lines.append)
    assert seen == list(refusals.FORM_A_ONLY_CODES)
    assert all(ln.startswith("FORCED-PAST ") for ln in lines) and len(lines) == len(refusals.FORM_A_ONLY_CODES)
    for code in ("HOST-DISK", "SHM", "STORE", "MEMAVAIL"):
        with pytest.raises(_Boom):
            refusals.refuse_value(code, "x", _Boom)
    with pytest.raises(_Boom):  # a code the register does not know is never passed
        refusals.refuse_value("NO-SUCH-CODE", "x", _Boom)


def test_blanket_arm_still_passes_every_value_code(clean_refusals):
    refusals.arm(True)
    refusals.refuse_value("HOST-DISK", "x", _Boom)
    refusals.refuse_value("D-BUDGET", "x", _Boom)
    assert [d["code"] for d in refusals.forced_list()] == ["HOST-DISK", "D-BUDGET"]


def test_unarmed_refuses_everything(clean_refusals):
    for code in refusals.FORM_A_ONLY_CODES:
        with pytest.raises(_Boom):
            refusals.refuse_value(code, "x", _Boom)


def test_rearm_without_scope_clears_the_scope(clean_refusals):
    refusals.arm(True, only=("D-BUDGET",))
    with pytest.raises(_Boom):
        refusals.refuse_value("HOST-DISK", "x", _Boom)
    refusals.arm(True)
    refusals.refuse_value("HOST-DISK", "x", _Boom)


def test_main_arms_the_scope_under_formhp_only_when_no_force_was_given():
    import pathlib

    src = pathlib.Path(launcher.__file__).read_text()
    assert src.count("only=refusals.FORM_A_ONLY_CODES") == 1
    i = src.index('if getattr(ns, "force", False):\n        # PROFIL-EDITOR S1')
    j = src.index("only=refusals.FORM_A_ONLY_CODES")
    assert i < j < i + 2500
    assert 'elif bool(getattr(ns, "formhp", False)) and not getattr(ns, "teardown", False):' in src[i:j]
