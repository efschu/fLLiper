# SPDX-License-Identifier: Apache-2.0
"""Item 4 (builder 06.11.): the switches that were read by ``os.environ`` directly are registered in ``environ.py`` (default ON):
FLLIPER_FORMHP_LAYERPF_FIT, FLLIPER_FORMHP_DQH_SEAT_SOFT -- and the new ones of §69 / §70 (CXXRUN_FULL_HOLD, LAYERSLOTS_GUARD_GREEDY). The readers go
through ``envs.X.get()`` and keep the old "off" spelling (EnvBool does not parse it)."""

import inspect

import pytest

from flliper.srt import formhp_layer_slots as ls

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=10, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass


@pytest.mark.parametrize("name", ["FLLIPER_FORMHP_LAYERPF_FIT", "FLLIPER_FORMHP_DQH_SEAT_SOFT", "FLLIPER_FORMHP_CXXRUN_FULL_HOLD",
                                  "FLLIPER_FORMHP_LAYERSLOTS_GUARD_GREEDY"])
def test_the_switches_are_registered_default_on_and_read_through_envs(monkeypatch, name):
    from flliper.srt.environ import envs

    monkeypatch.delenv(name, raising=False)
    assert getattr(envs, name).get() is True
    monkeypatch.setenv(name, "0")
    assert getattr(envs, name).get() is False


def test_the_readers_go_through_envs_and_keep_the_off_spelling(monkeypatch):
    from flliper.srt import formhp_dqh_funds as df
    from flliper.srt import formhp_layerpf as lpf
    from flliper.srt.speculative import formhp_round_run_sched as rs

    for fn, name in ((lpf.fit_enabled, "FLLIPER_FORMHP_LAYERPF_FIT"), (df.soft_on, "FLLIPER_FORMHP_DQH_SEAT_SOFT"),
                     (rs.full_hold_on, "FLLIPER_FORMHP_CXXRUN_FULL_HOLD"), (ls.window_guard_vs_greedy, "FLLIPER_FORMHP_LAYERSLOTS_GUARD_GREEDY")):
        assert f"envs.{name}.get()" in inspect.getsource(fn) or f"envs.{name}" in inspect.getsource(fn), name
        monkeypatch.delenv(name, raising=False)
        assert fn() is True                                                     # default ON
        for off in ("0", "false", "no", "off", "OFF"):
            monkeypatch.setenv(name, off)
            assert fn() is False, (name, off)
        monkeypatch.setenv(name, "1")
        assert fn() is True
        monkeypatch.delenv(name)


def test_the_float_switches_are_registered_with_their_defaults(monkeypatch):
    from flliper.srt.environ import envs
    from flliper.srt.speculative import formhp_round_run_sched as rs

    for n in ("FLLIPER_FORMHP_CXXRUN_FULL_REEVAL_S", "FLLIPER_FORMHP_CXXRUN_FULL_REEVAL_HARD_S", "FLLIPER_FORMHP_LAYERSLOTS_WINDOW_COLD_TOL"):
        monkeypatch.delenv(n, raising=False)
    assert envs.FLLIPER_FORMHP_CXXRUN_FULL_REEVAL_S.get() == 3.0 and rs.full_reeval_s() == 3.0
    assert envs.FLLIPER_FORMHP_CXXRUN_FULL_REEVAL_HARD_S.get() == 30.0 and rs.full_reeval_hard_s() == 30.0
    assert envs.FLLIPER_FORMHP_LAYERSLOTS_WINDOW_COLD_TOL.get() == 0.05 and ls.window_cold_tol() == 0.05
    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_FULL_REEVAL_S", "0")
    assert rs.full_reeval_s() == 0.0
