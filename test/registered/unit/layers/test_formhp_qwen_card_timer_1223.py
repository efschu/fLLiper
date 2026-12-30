"""qwen-uebertrag-1223 (q11): a kernel's shape is picked by the time it takes on the card, not by the host's launch cost.

Device, 23.12.2026 (boot 4ced88539f): the tuner of the folded GDN core timed (64, 1, 2) at 162.6 us, (32, 4, 2) at 168.2 and (64, 2, 2) at 177.1 and kept the reference. Inside the
captured graph the three take 46.0, 20.0 and 24.1 us (FORMHP-DENSECLOCK-FINE over 41 boots). 0.94 ms of an 18.4 ms round.

  * a simulated card and host (two clocks): the launch-by-launch figure is the host's, the card timer's is the kernel's;
  * with the times of that boot the old way picks the slowest of the three, the new one the fastest;
  * a hold that ends too early is noticed and repeated longer, none long enough = the old way, counted;
  * the hold kernel runs (interpreter) and compiles for the 5090 to a loop that is really there.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import ast
import random
import subprocess
import sys

import pytest

from flliper.srt.layers import formhp_card_timer as ct
from flliper.srt.layers import gdn_core_tune as gt
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

_PY = ct.__file__.rsplit("/flliper/", 1)[0]


class Sim:
    """A host and a card, each with its clock (us): a launch costs the host ``host()`` and runs on the card once it has arrived AND everything before it is done."""

    def __init__(self, seed=1, us_per_step=0.002):
        self.t_host = self.t_card = 0.0
        self.rnd = random.Random(seed)
        self.us_per_step = us_per_step
        self.holds = []

    def host(self):
        return self.rnd.gauss(120.0, 10.0)

    def launch(self, kernel_us):
        self.t_host += self.host()
        self.t_card = max(self.t_card, self.t_host) + kernel_us

    # the card timer's side
    def hold(self, steps):
        self.holds.append(steps)
        self.t_host += 30.0
        self.t_card = max(self.t_card, self.t_host) + steps * self.us_per_step

    def mark(self):
        self.t_host += 1.0
        self.t_card = max(self.t_card, self.t_host)
        return self.t_card

    def passed(self, mark):
        return self.t_host >= mark

    def us(self, a, b):
        self.t_host = max(self.t_host, b)
        return b - a

    # the way before: event, launch, event, wait
    def one_by_one(self, kernel_us, reps=15):
        ts = []
        for _ in range(reps):
            a = self.mark()
            self.launch(kernel_us)
            b = self.mark()
            ts.append(b - a)
            self.t_host = max(self.t_host, b)
        return sorted(ts)[reps // 2]


KERNEL = {(64, 1, 2): 46.0, (64, 2, 2): 24.1, (32, 4, 2): 20.0}           # us in the captured graph


def test_the_figure_is_the_kernels_own_time():
    for us in (20.0, 24.1, 46.0):
        s = Sim()
        assert ct.launch_us(lambda: s.launch(us), s) == pytest.approx(us, abs=0.2)
        assert s.one_by_one(us) > us + 90.0                                 # launch by launch: the host's 120 us are in it


def test_the_way_before_draws_the_card_timer_picks_the_fastest():
    old, new = [], []
    for seed in range(40):
        s = Sim(seed)
        # the kernel's share of a launch-by-launch figure disappears in the launch's own spread once the host prepares while the card computes
        old.append(min(KERNEL, key=lambda c: s.one_by_one(KERNEL[c]) + s.rnd.gauss(0.0, 15.0)))
        new.append(min(KERNEL, key=lambda c: ct.launch_us(lambda: s.launch(KERNEL[c]), s)))
    assert set(new) == {(32, 4, 2)}
    assert len(set(old)) > 1                                                # a draw


def test_a_hold_that_ends_too_early_is_repeated_longer():
    s = Sim(us_per_step=0.0002)                                             # 0.4 ms for the first hold: the host needs 1.8 for its launches
    assert ct.launch_us(lambda: s.launch(24.1), s) == pytest.approx(24.1, abs=0.2)
    assert s.holds == [ct.HOLD_STEPS, 4 * ct.HOLD_STEPS, 16 * ct.HOLD_STEPS]


def test_no_hold_long_enough_is_no_figure():
    s = Sim(us_per_step=0.0)
    assert ct.launch_us(lambda: s.launch(24.1), s) is None and len(s.holds) == ct.TRIES


def test_the_tuner_takes_the_card_timer_and_falls_back_by_name(monkeypatch, caplog):
    monkeypatch.setattr(gt, "TIMED_BY", {})
    monkeypatch.setattr(gt.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(ct, "TorchCard", lambda device: "card")
    monkeypatch.setattr(ct, "launch_us", lambda fn, card, reps, warmup: 24.1)
    monkeypatch.setattr(gt, "_host_timer", lambda fn: 1.0)
    assert gt._cuda_timer(lambda: None) == pytest.approx(24.1e-6) and gt.TIMED_BY == {"card": 1}
    monkeypatch.setattr(ct, "launch_us", lambda fn, card, reps, warmup: None)
    assert gt._cuda_timer(lambda: None) == 1.0 and gt.TIMED_BY == {"card": 1, "host": 1}

    def broken(fn, card, reps, warmup):
        raise RuntimeError("no such kernel")

    monkeypatch.setattr(ct, "launch_us", broken)
    with caplog.at_level("WARNING", logger=gt.logger.name):
        assert gt._cuda_timer(lambda: None) == 1.0
    assert "the card timer failed (RuntimeError: no such kernel)" in caplog.text


_RUN = '''
import torch
from flliper.srt.layers import formhp_card_timer as ct
p = torch.zeros(1)
ct._hold_kernel[(1,)](p, 1000, 0.5, 1.0)
print("RES", float(p[0]))
'''

_COMPILE = '''
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from flliper.srt.layers import formhp_card_timer as ct
for cc in (86, 120):
    ptx = triton.compile(ASTSource(fn=ct._hold_kernel, signature={"p": "*fp32", "steps": "i32", "a": "fp32", "b": "fp32"}, constexprs={}), target=GPUTarget("cuda", cc, 32), options={}).asm["ptx"]
    body = ptx[ptx.index(".entry"):]
    loops = [l for l in body.splitlines() if "bra" in l]
    print("RES", [cc, len(loops), "fma" in body or "mad" in body or ("mul" in body and "add" in body)])
'''


def _child(code, **extra):
    env = {k: v for k, v in os.environ.items() if k != "TRITON_INTERPRET"}
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONPATH=_PY, **extra)
    p = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=900)
    got = [l[4:] for l in p.stdout.splitlines() if l.startswith("RES ")]
    assert got, p.stdout[-1500:] + p.stderr[-2500:]
    return got


def test_the_hold_kernel_runs():
    assert float(_child(_RUN, TRITON_INTERPRET="1")[0]) == pytest.approx(2.0)        # x -> x / 2 + 1 a thousand times


def test_the_hold_kernel_keeps_its_loop_on_the_card():
    for line in _child(_COMPILE):
        cc, loops, steps = ast.literal_eval(line)
        assert loops >= 1 and steps, (cc, loops, steps)
