# SPDX-License-Identifier: Apache-2.0
"""formhp-absturz-1027 FORMHP-PINCACHE: torch's pinned-host cache on the Form B host stays bounded. CPU only.

Repro (formb66 boot_..._1121607d80_1026_213135.D.log): pin_torch_held_mib 584 -> 67519 MiB in 14 min, RssShmem up by the
same steps, the host swapped, TP0's round took 14 s, the peers' 10 s deadline fired.
"""

import logging

from flliper.srt import formhp_pin_cache as pc
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

MIB = 1 << 20


class _Alloc:
    """torch's CachingHostAllocator in miniature: blocks in use + cached free blocks; a release frees the cached ones."""

    def __init__(self):
        self.in_use = 0
        self.cached = 0
        self.releases = 0

    def held(self):
        return self.in_use + self.cached

    def free(self):
        self.releases += 1
        self.cached = 0


def test_repro_formb66_cache_growth_is_released_above_the_bound(caplog):
    a, t = _Alloc(), {"now": 0.0}
    c = pc.PinCache(max_bytes=6144 * MIB, every_s=5.0, held=a.held, free=a.free, clock=lambda: t["now"])
    caplog.set_level(logging.INFO, logger=pc.logger.name)
    # formb66 TP0 per minute: held 2994 -> 20736 -> 40478 MiB, the working set a few GB, the rest cached buckets
    for held_mib in (2994, 20736, 40478, 44331, 48166, 55817, 62387, 67519):
        a.in_use, a.cached = 1500 * MIB, (held_mib - 1500) * MIB
        t["now"] += 60.0
        c.tick()
        assert a.held() <= 6144 * MIB  # never more than the bound after a tick
    assert a.releases == 7 and "released" in caplog.text and "IN USE" not in caplog.text


def test_below_the_bound_and_between_checks_nothing_happens():
    a, t = _Alloc(), {"now": 100.0}
    c = pc.PinCache(max_bytes=6144 * MIB, every_s=5.0, held=a.held, free=a.free, clock=lambda: t["now"])
    a.cached = 4000 * MIB
    assert c.tick() is None and a.releases == 0
    a.cached = 9000 * MIB
    assert c.tick() is None and a.releases == 0  # checked 0 s ago: the next check is in 5 s
    t["now"] += 5.0
    assert c.tick() == 9000 * MIB and a.releases == 1


def test_what_stays_in_use_is_named_not_released_again_and_again(caplog):
    a, t = _Alloc(), {"now": 0.0}
    c = pc.PinCache(max_bytes=1000 * MIB, every_s=1.0, held=a.held, free=a.free, clock=lambda: t["now"])
    caplog.set_level(logging.INFO, logger=pc.logger.name)
    a.in_use, a.cached = 3000 * MIB, 500 * MIB
    t["now"] += 1
    c.tick()
    assert "3000 MiB of pinned host memory stay IN USE" in caplog.text
    n = caplog.text.count("IN USE")
    t["now"] += 1
    a.cached = 10 * MIB
    c.tick()
    assert caplog.text.count("IN USE") == n  # same level: named once, until it doubles


def test_bound_zero_is_off_and_no_cuda_is_a_no_op():
    a = _Alloc()
    a.cached = 10 ** 12
    assert pc.PinCache(max_bytes=0, every_s=0.0, held=a.held, free=a.free).tick() is None and a.releases == 0
    assert pc.held_bytes() == -1  # CPU-only test box: unknown, nothing decided
    assert pc.scheduler_tick() is None
