# SPDX-License-Identifier: Apache-2.0
"""formhp-v100-groupedsw-1110 (GSW): the env switch ``FLLIPER_V100_GROUPED_MIN_T`` for the grouped decode threshold (formhp_v100_launch).

Pinned: unset / empty (spaces only count as empty) -> the shipped default 32 (grouped ON as today); a whole number >= 1 -> that threshold ("65" = 65,
"48" = 48, " 40 " strips to 40; 65 > the top rung 64 switches the grouped path OFF for every rung); invalid values ("abc", "0", "-3", "1.5", "32x")
raise a ValueError that names the env, the value and the allowed form -- NEVER a silent fallback to 32. The ON line carries ``min_t_src=<env|default>``
(where the threshold came from) and BEGINS "FORMHP-V100-GROUPED ON min_t=<n>"; the OFF line BEGINS "FORMHP-V100-GROUPED OFF min_t=<n> min_t_src=<...>"
(the boot check greps these line starts), the old explanation follows. Readers (LM.GROUPED_MIN_T in experts, grouped_on_line) keep reading the ONE
module constant. Mutants: M1 the module ignores the env (constant = default), M2 an invalid value falls back silently -- both must show red here. CPU only."""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

import importlib
import inspect
import os
import pathlib
import sys
import types

import pytest
import torch

from flliper.srt.layers.moe import formhp_v100_experts as X
from flliper.srt.layers.moe import formhp_v100_launch as LM

ENV = LM.ENV_GROUPED_MIN_T


def _reload_with(monkeypatch, value):
    """ONE env value in, the launch module re-reads it at import (importlib.reload updates the SAME module object every reader holds)."""
    if value is None:
        monkeypatch.delenv(ENV, raising=False)
    else:
        monkeypatch.setenv(ENV, value)
    importlib.reload(LM)
    X._LAUNCH.clear()
    return LM


# -- a) + c) no env / empty env: the shipped default; spaces count as empty --------------------------------------------------------------------------------
def test_without_the_env_the_threshold_is_the_default_32(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    assert LM.grouped_min_t() == LM.GROUPED_MIN_T_DEFAULT == 32
    assert LM.grouped_min_t({}) == LM.grouped_min_t({ENV: ""}) == LM.grouped_min_t({ENV: "   "}) == 32


# -- b) whole numbers >= 1 win ------------------------------------------------------------------------------------------------------------------------------------
def test_an_integer_threshold_wins_over_the_default():
    assert LM.grouped_min_t({ENV: "65"}) == 65 and LM.grouped_min_t({ENV: "48"}) == 48
    assert LM.grouped_min_t({ENV: " 40 "}) == 40                       # stripped, still the threshold
    assert LM.grouped_min_t({ENV: "1"}) == 1                           # the smallest allowed value


# -- d) invalid values are refused by name, never silently defaulted ------------------------------------------------------------------------------------
@pytest.mark.parametrize("bad", ("abc", "0", "-3", "1.5", "32x"))
def test_an_invalid_value_raises_by_name_and_names_env_value_and_form(bad):
    with pytest.raises(ValueError, match=ENV) as ei:
        LM.grouped_min_t({ENV: bad})
    assert bad.strip() in str(ei.value) and "integer >= 1" in str(ei.value)


# -- e) the ON line names the threshold AND where it came from ------------------------------------------------------------------------------------------
def test_the_on_line_names_the_threshold_and_where_it_came_from(monkeypatch):
    lm = _reload_with(monkeypatch, None)
    line = lm.grouped_on_line("libg.so", "check ok", [8, 32, 64])
    assert line.startswith("FORMHP-V100-GROUPED ON min_t=32 packs_in_flight=64") and "min_t_src=default" in line and "rows_on_grouped=32,64" in line
    lm = _reload_with(monkeypatch, "65")
    assert lm.GROUPED_MIN_T == 65 and lm.GROUPED_MIN_T_SRC == "env"
    line65 = lm.grouped_on_line("libg.so", "", [8, 32, 64])
    assert line65.startswith("FORMHP-V100-GROUPED ON min_t=65") and "min_t_src=env" in line65 and "rows_on_grouped=-" in line65
    _reload_with(monkeypatch, None)                                    # the next test in the session sees the shipped default again


# -- f) the env 65 switches the grouped path off for every rung -----------------------------------------------------------------------------------------
def _stub(top_rung):
    """The least a ``_setup_grouped`` call needs (the OFF branch): the top rung, no pack work, a log."""
    lines: list = []
    x = object.__new__(X.V100Experts)
    x.dev, x.work, x.pack_max = torch.device("cpu"), {}, None
    x.log = lines.append                                   # the neighbours' harness uses the append as the log callable too
    x.work_max = types.SimpleNamespace(T=top_rung)         # grouped_min_t / packs_in_flight the method takes from the module itself
    X.V100Experts._setup_grouped(x)
    return x, lines


def test_env_65_switches_the_grouped_off_line_and_unbooks_the_buffers(monkeypatch):
    lm = _reload_with(monkeypatch, "65")
    assert lm.GROUPED_MIN_T == 65 > lm.GROUPED_MIN_T_DEFAULT
    _x, lines = _stub(64)                                              # the top rung (64) is below 65 -> OFF, named, with the source
    off = [s for s in lines if s.startswith(LM.GROUPED_MARK)]
    assert len(off) == 1 and off[0].startswith("FORMHP-V100-GROUPED OFF min_t=65 min_t_src=env: the top rung 64 is below min_t=65")
    assert any("FEATURE-EFFECT name=v100-grouped active=0" in s and "below_min_t_65" in s for s in lines)
    assert X.decode_grouped_extra_bytes(64) == 0                       # below min_t: nothing allocated, nothing booked
    assert X.vram_plan({L: [0, 1] for L in range(48)}, decode_ladder=list(range(1, 65)))["decode_grouped"] == 0
    _reload_with(monkeypatch, None)                                    # and back: the default arms the grouped path again
    assert X.decode_grouped_extra_bytes(64) > 0 and LM.GROUPED_MIN_T == LM.GROUPED_MIN_T_DEFAULT == 32


# -- g) the two mutants, as real mutations of a fresh copy of the module -----------------------------------------------------------------------------------
def _copy(mut=None):
    """The launch module executed FRESH in its own namespace (reads the live os.environ at exec time); ``mut`` = (old, new) applied to the source."""
    path = inspect.getsourcefile(LM)
    src = pathlib.Path(path).read_text()
    if mut is not None:
        old, new = mut
        assert src.count(old) == 1, (old, src.count(old))
        src = src.replace(old, new)
    ns = {"__file__": path}
    exec(compile(src, path, "exec"), ns)  # noqa: S102 -- a copy of OUR own module source, not untrusted input
    return ns


def _env_wins(ns):
    """The predicate of b/e: the module constant IS the env's number (one place, no second reading)."""
    assert ns["GROUPED_MIN_T"] == ns["grouped_min_t"]({ENV: "48"}), "the module constant ignored the env"


def _refuses_bad_value(ns):
    """The predicate of d: an invalid ask is refused BY NAME; the default is not handed out silently."""
    try:
        got = ns["grouped_min_t"]({ENV: "abc"})
    except ValueError as exc:
        assert ENV in str(exc) and "abc" in str(exc)
        return
    raise AssertionError(f"silent fallback to {got}")


def test_mutant_M1_that_ignores_the_env_is_red(monkeypatch):
    monkeypatch.setenv(ENV, "48")
    _env_wins(_copy())                                                    # the real module: env wins -> 48
    with pytest.raises(AssertionError, match="ignored the env"):          # M1: GROUPED_MIN_T = GROUPED_MIN_T_DEFAULT
        _env_wins(_copy(("GROUPED_MIN_T = grouped_min_t()", "GROUPED_MIN_T = GROUPED_MIN_T_DEFAULT")))


def test_mutant_M2_that_defaults_silently_is_red():
    _refuses_bad_value(_copy())
    ns = _copy()                                                          # M2: wrap the refusal in a silent default (the same mutation the copy carries)
    real = ns["grouped_min_t"]

    def quiet(env=None):
        try:
            return real(env)
        except ValueError:
            return ns["GROUPED_MIN_T_DEFAULT"]

    ns["grouped_min_t"] = quiet
    assert quiet({ENV: "abc"}) == ns["GROUPED_MIN_T_DEFAULT"]             # the mutant really swallows the refusal
    with pytest.raises(AssertionError, match="silent fallback"):
        _refuses_bad_value(ns)


# -- the loader of a failed import names the SAME error again, never a half-loaded module (GSW2) -------------------------------------------------------
PKG = "flliper.srt.layers.moe.formhp_v100_launch"
SHORT = "formhp_v100_launch"


@pytest.fixture
def _loader_env(monkeypatch):
    """The empty loader path: both sys.modules names away, the experts cache clear, the env = the invalid "abc"; teardown puts everything back."""
    saved = {k: sys.modules[k] for k in (PKG, SHORT) if k in sys.modules}
    for k in (PKG, SHORT):
        sys.modules.pop(k, None)
    X._LAUNCH.clear()
    monkeypatch.setenv(ENV, "abc")
    yield
    for k in (PKG, SHORT):
        sys.modules.pop(k, None)
    sys.modules.update(saved)
    X._LAUNCH.clear()


def _named_twice(load):
    """The loader's contract: EVERY call of the failed load names the same ValueError -- not once, then an empty module."""
    msgs = []
    for _ in range(2):
        try:
            load()
        except ValueError as exc:
            msgs.append(str(exc))
    assert len(msgs) == 2 and msgs[0] == msgs[1] and ENV in msgs[0], "the second call must name the same error again"


def _load_launch_nopop():
    """M3: a copy of ``load_launch`` WITHOUT the sys.modules.pop on failure (module_from_spec -> exec -> the half module stays in sys.modules)."""
    import importlib.util

    m = sys.modules.get(SHORT)
    if m is None:
        spec = importlib.util.spec_from_file_location(SHORT, os.path.join(os.path.dirname(os.path.abspath(X.__file__)), SHORT + ".py"))
        m = importlib.util.module_from_spec(spec)
        sys.modules[SHORT] = m
        spec.loader.exec_module(m)
    return m


def test_a_failed_load_names_the_same_error_on_every_call(_loader_env):
    _named_twice(X.load_launch)                                   # the real loader: refused BY NAME both times, the _LAUNCH cache stays empty
    assert SHORT not in sys.modules and "m" not in X._LAUNCH      # nothing half-loaded stays behind, nothing half-cached either


def test_mutant_M3_loader_without_the_pop_is_red(_loader_env):
    _named_twice(X.load_launch)                                   # green against the real loader
    try:
        _load_launch_nopop()
    except ValueError:
        pass                                                      # the mutant's FIRST call still refuses by name -- the difference is the SECOND one
    assert SHORT in sys.modules                                   # the mutant left the half-loaded module behind; the real loader pops it
    sys.modules.pop(SHORT, None)
    with pytest.raises(AssertionError, match="same error again"):
        _named_twice(_load_launch_nopop)                          # one refusal + the half module handed to the next call -> red
