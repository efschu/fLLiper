# SPDX-License-Identifier: Apache-2.0
"""qwen-uebertrag-1223: the two V100s of a boot load their experts one after the other (formhp_v100_forms.card_turn) -- on 22.12.2026 both fell off the bus in the moment the second one
began to compute beside the first.

  * two loaders, as threads and as processes, are never inside at once and both finish; MUTANT FLLIPER_FORMHP_V100_TURN=0: they are;
  * a holder that dies gives its turn up; one that hangs costs ``wait_s``, named, not the boot; without the shared directory a card loads alone, named;
  * make_experts builds both expert libraries of the Qwen (fast and grouped) inside a turn, and the log shows begin and end of each card."""
from __future__ import annotations

import multiprocessing as mp
import os
import signal
import threading
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt.layers.moe import formhp_v100_forms as VF  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=20, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass


@pytest.fixture(autouse=True)
def shm(tmp_path, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SHM_DIR", str(tmp_path))
    monkeypatch.delenv(VF.ENV_TURN, raising=False)
    return tmp_path


def _layers(inside, seen, n, dt):
    for _ in range(n):
        with VF.card_turn():
            inside.append(1)
            seen.append(len(inside))
            time.sleep(dt)
            inside.pop()


@pytest.mark.parametrize("on", ["1", "0"])
def test_two_cards_never_load_at_once(monkeypatch, on):
    monkeypatch.setenv(VF.ENV_TURN, on)
    inside, seen = [], []
    th = [threading.Thread(target=_layers, args=(inside, seen, 12, 0.01)) for _ in range(2)]
    [t.start() for t in th]
    [t.join(30) for t in th]
    assert len(seen) == 24 and not any(t.is_alive() for t in th)
    assert (max(seen) == 1) if on == "1" else (max(seen) == 2)                       # MUTANT: without the turn both are inside


def _hold(shm, q, s):
    os.environ["FLLIPER_FORMHP_SHM_DIR"] = shm
    with VF.card_turn() as mine:
        q.put(mine)
        time.sleep(s)


def test_a_dead_holder_gives_its_turn_up_and_a_hanging_one_costs_the_wait_not_the_boot(shm):
    ctx = mp.get_context("fork")
    q = ctx.Queue()
    p = ctx.Process(target=_hold, args=(str(shm), q, 60.0))
    p.start()
    assert q.get(timeout=10) is True
    said = []
    t0 = time.monotonic()
    with VF.card_turn(said.append, wait_s=0.3) as mine:                               # the other card hangs in its turn
        assert mine is False
    assert 0.3 <= time.monotonic() - t0 < 5.0 and "kept its turn" in said[0]
    os.kill(p.pid, signal.SIGKILL)
    p.join(10)
    with VF.card_turn(said.append, wait_s=5.0) as mine:
        assert mine is True and not any("WARNING" in t for t in said[1:])


def test_the_log_shows_that_the_second_card_began_after_the_first_ended():
    said = []

    def second():
        with VF.card_turn(lambda t: said.append("b " + t)):
            pass

    with VF.card_turn(lambda t: said.append("a " + t)):
        th = threading.Thread(target=second)
        th.start()
        time.sleep(0.4)
        assert len(said) == 1 and said[0].startswith("a [v100x] CARD-TURN begin") and "waited 0.0 s" in said[0]
    th.join(10)
    assert len(said) == 4
    ends_a = next(i for i, t in enumerate(said) if t.startswith("a ") and "CARD-TURN end" in t)
    begins_b = next(i for i, t in enumerate(said) if t.startswith("b ") and "CARD-TURN begin" in t)
    assert ends_a < begins_b and "waited 0.0 s" not in said[begins_b]


def test_without_the_shared_directory_a_card_loads_by_itself_and_says_so(monkeypatch, shm):
    monkeypatch.setenv("FLLIPER_FORMHP_SHM_DIR", str(shm / "gone"))
    said = []
    with VF.card_turn(said.append) as mine:
        assert mine is False
    assert "CARD-TURN off" in said[0]


def test_an_error_in_the_body_gives_the_turn_back():
    with pytest.raises(ZeroDivisionError):
        with VF.card_turn():
            1 / 0
    with VF.card_turn(wait_s=0.2) as mine:
        assert mine is True


@pytest.mark.parametrize("form", ["fast", "grouped"])
@pytest.mark.parametrize("on", ["1", "0"])
def test_make_experts_builds_the_library_inside_a_turn(monkeypatch, form, on):
    from types import SimpleNamespace

    from flliper.srt.layers.moe import formhp_v100_experts as X

    monkeypatch.setenv(VF.ENV_TURN, on)
    inside, seen = [], []

    class Lib:
        def __init__(self, ckpt, assignment, device, **kw):
            inside.append(1)
            seen.append(len(inside))
            time.sleep(0.15)
            inside.pop()

    monkeypatch.setattr(X, "V100Experts", Lib)
    monkeypatch.setattr(X, "V100ExpertsGrouped", Lib)
    said = []
    sel = SimpleNamespace(format="nvfp4", form=form)
    th = [threading.Thread(target=lambda: X.make_experts("", {}, None, selection=sel, log=said.append)) for _ in range(2)]
    [t.start() for t in th]
    [t.join(30) for t in th]
    assert len(seen) == 2 and max(seen) == (1 if on == "1" else 2)                    # MUTANT (0): both cards load at once
    assert len(said) == (4 if on == "1" else 0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
