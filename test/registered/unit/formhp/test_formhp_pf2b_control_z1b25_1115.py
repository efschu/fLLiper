# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-z1b25-1115: the episode's env carries the host's record channel.

Boot Z1B24 (2950f06f4d, D log boot_..._2950f06f4d_1116_023828.D.log): episode 5 (Z.38918): ``FORMHP-PF2B-RUN episode=5 refused: no control channel (today's path)`` -- phase=lend, the FIRST episode that passed the swap
build (ROWS-STATE mapped_free_rows=1677 >= need 1335) and reached ``EpisodeRun._lend`` (formhp_pf2b_exec.py: ``if e.control is None: self.refuse("no control channel")``; the same test guards ``_arm`` and ``_send_end``).
Cause: ``_default_env`` read ``getattr(rt, "control", None) or getattr(ex, "control", None)`` -- neither ``FormhpHostRuntime`` nor the exchange has a ``control`` attribute (the ``HostControl`` is ``parts.host.control``,
``HostParts.control``, formhp_construct.py:2567; the same trap as formhp-pf2b-aktiv-1109 ``host_part_attr``). Every episode's env had ``control=None``; the earlier episodes never got far enough to ask.

  N1  the host context registers the control (``formhp_pf2b_boot.register_host(cascade=, control=)``, formhp_construct hands ``host_part_attr(parts, "control")``)
  N2  ``_default_env`` takes the registered control when the runtime / exchange have none (the boot's case); a runtime that has one keeps it
  N3  formhp_construct passes the control

MUTANTS (each must fail on its own): the fallback removed, the registration without the control."""

from __future__ import annotations

import importlib.util
import os
import pathlib
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_pf2b_boot as BT  # noqa: E402
from flliper.srt import formhp_pf2b_exec as EX  # noqa: E402
from flliper.srt import formhp_worker_forward as fw  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

SRT = pathlib.Path(EX.__file__).parent
CAUGHT = (AssertionError, pytest.fail.Exception, AttributeError)
_N = [0]


def _mutant(fname, old, new, tag):
    path = SRT / fname
    src = path.read_text()
    assert src.count(old) == 1, old
    _N[0] += 1
    name = f"_mutant_z1b25_{tag}_{_N[0]}"
    spec = importlib.util.spec_from_loader(name, loader=None)
    m = importlib.util.module_from_spec(spec)
    m.__file__ = str(path)
    sys.modules[name] = m
    exec(compile(src.replace(old, new), str(path), "exec"), m.__dict__)
    return m


class _Rt:
    """FormhpHostRuntime as the boot has it: an exchange, a tier map, NO ``control``"""

    def __init__(self, **kw):
        self.exchange = types.SimpleNamespace(geometry=types.SimpleNamespace(world=5, peers=(1, 2, 3, 4)))
        self.tier_map = object()
        self.__dict__.update(kw)


@pytest.fixture(autouse=True)
def _host(monkeypatch):
    saved = dict(BT._HOST)
    monkeypatch.setattr(fw, "_HOST_RT", _Rt())
    monkeypatch.setattr(EX, "host_tier_partial", lambda rt: None, raising=False)
    yield
    BT._HOST.clear()
    BT._HOST.update(saved)


def scenario_env_control(mod=EX):
    ctl = object()
    BT.register_host(cascade=object(), control=ctl)
    env = mod._default_env()
    assert env.control is ctl, env.control


def test_n1_n2_the_env_takes_the_registered_control_when_the_runtime_has_none():
    scenario_env_control()


def test_mutant_n2_without_the_fallback_the_boots_none_returns():
    mut = _mutant("formhp_pf2b_exec.py", "        if env.control is None:", "        if False:", "n2")
    with pytest.raises(CAUGHT):
        scenario_env_control(mut)


def test_n2_a_runtime_with_a_control_keeps_it(monkeypatch):
    own = object()
    monkeypatch.setattr(fw, "_HOST_RT", _Rt(control=own))
    BT.register_host(cascade=object(), control=object())
    assert EX._default_env().control is own


def test_n1_register_host_keeps_the_control_and_the_cascade():
    c, d = object(), object()
    BT.register_host(cascade=d, control=c)
    assert BT.host_control() is c and BT.host_cascade() is d


def test_mutant_n1_a_registration_without_the_control_is_caught():
    mut = _mutant("formhp_pf2b_boot.py", '    _HOST["control"] = control\n', "    pass\n", "n1")
    ctl = object()
    mut.register_host(cascade=object(), control=ctl)
    with pytest.raises(CAUGHT):
        assert mut.host_control() is ctl


def test_n3_the_construction_hands_the_host_control_to_the_registration():
    src = (SRT / "formhp_construct.py").read_text()
    assert '_pf2bboot.register_host(cascade=host_part_attr(parts, "driver"), control=host_part_attr(parts, "control"))' in src
