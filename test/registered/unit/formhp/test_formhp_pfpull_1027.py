"""formhp-prefill2-1027 FORMHP-PFPULL: the 5090 reads the 3080s' prefill partials with an SM kernel when the boot's measurement
on the first pulled chunk says so (layers/moe/formhp_pfpull.py).

Covered (CPU): the choice (env ce / auto / sm, equal + gain rule, an unequal or failing sm read keeps the copy engine), the
self-test's comparison, the fall-back, the env default; the exchange keeps the copy engine and stays exact off a card (the
pull rig of formhp-pfbal, unchanged protocol); transports expose the device pointer path. The sm read itself needs a card: its
byte check runs on metal in the self-test (FORMHP-PFPULL line, equal=1).
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))

from flliper.srt.layers.moe import formhp_pfpull as PP
from flliper.srt.layers.moe import formhp_transport as ft
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


def _ch(want):
    lines = []
    return PP.PullChooser(emit=lines.append, want=want), lines


def test_auto_picks_sm_only_when_equal_and_faster():
    ch, lines = _ch("auto")
    # formb74: 10.5 MB per chunk at 2.35 GB/s on the copy engine = ~4.5 ms
    assert ch.decide(0, 1, 10_485_760, 4.46, 0.80, True) == "sm"
    assert ch.decide(1, 2, 10_485_760, 4.46, 4.00, True) == "ce"  # not 1.2x faster
    assert ch.decide(2, 2, 10_485_760, 4.46, 0.50, False) == "ce"  # bytes differ: never
    assert ch.decide(3, 2, 10_485_760, 4.46, None, None, "boom") == "ce"
    assert ch.decided(0) == "sm" and ch.decided(1) == "ce"
    assert "FORMHP-PFPULL seat=0 peer=1" in lines[0] and "pick=sm" in lines[0] and "ce_gbps=2.35" in lines[0]
    assert "equal=0" in lines[2] and "DIFFERS" in lines[2]


def test_env_ce_and_sm():
    ce, _ = _ch("ce")
    assert ce.decide(0, 1, 100, 4.0, 0.1, True) == "ce"
    sm, _ = _ch("sm")
    assert sm.decide(0, 1, 100, 1.0, 5.0, True) == "sm"  # forced, bytes equal
    assert sm.decide(1, 1, 100, 1.0, 5.0, False) == "ce"  # forced but unequal: never


def test_fall_back_switches_the_seat_to_the_copy_engine():
    ch, _ = _ch("auto")
    ch.decide(0, 1, 100, 4.0, 1.0, True)
    ch.fall_back(0, RuntimeError("launch failed"))
    assert ch.decided(0) == "ce" and ch.fallbacks == 1


def test_selftest_compares_the_widened_bytes():
    x = torch.randn(8, 16).to(torch.bfloat16)
    clock = iter([3.0, 3.0, 1.0, 1.0])

    def timer(fn):
        return fn(), next(clock)

    ce_ms, sm_ms, eq, err = PP.selftest(lambda: x.clone(), lambda: x.to(torch.float32), None, reps=1, timer=timer)
    assert (ce_ms, sm_ms, eq, err) == (3.0, 3.0, True, "")
    bad = x.to(torch.float32).clone()
    bad[0, 0] += 1.0
    _c, _s, eq2, _e = PP.selftest(lambda: x.clone(), lambda: bad, None, reps=1, timer=lambda fn: (fn(), 1.0))
    assert eq2 is False

    def boom():
        raise RuntimeError("no mapping")

    _c, sm3, eq3, err3 = PP.selftest(lambda: x.clone(), boom, None, reps=1, timer=lambda fn: (fn(), 1.0))
    assert sm3 is None and eq3 is None and "no mapping" in err3


def test_peer_view_refuses_fp32_partials():
    with pytest.raises(ValueError):
        PP.peer_view(0, 1, 1, torch.float32, torch.device("cpu"))


def test_env_default_auto(monkeypatch):
    from flliper.srt.environ import envs

    monkeypatch.delenv("FLLIPER_FORMHP_PULL_SM", raising=False)
    assert envs.FLLIPER_FORMHP_PULL_SM.get() == "auto" and PP.mode_from_env() == "auto"
    monkeypatch.setenv("FLLIPER_FORMHP_PULL_SM", "0")
    assert PP.mode_from_env() == "ce"
    monkeypatch.setenv("FLLIPER_FORMHP_PULL_SM", "1")
    assert PP.mode_from_env() == "sm"


def test_transports_expose_the_device_pointer_read_path():
    class Region:
        def put(self, *a, **k):
            pass

        def peer_ptr(self, src, offset, nbytes):
            return 1000 * src + offset

    b = ft.Bar1ExchangeTransport(Region(), 0, lambda n: torch.zeros(n, dtype=torch.uint8))
    assert b.get_ptr(2, 16, 64) == 2016
    r = ft.RoutedExchangeTransport(0, b, {1: b, 2: b}, pull_partials=True)
    assert r.get_ptr(1, 8, 4) == 1008
    class NoPtr:
        def put(self, *a, **k):
            pass

    nop = ft.Bar1ExchangeTransport(NoPtr(), 0, lambda n: torch.zeros(n, dtype=torch.uint8))
    with pytest.raises(ft.FormhpTransportUnavailable):
        nop.get_ptr(1, 0, 4)


def test_pull_rig_off_a_card_stays_exact_and_uses_the_copy_path():
    import test_formhp_pfp2p_1026 as p2p

    p2p.test_rig_in_pull_mode_with_eager_puts_stays_exact()
