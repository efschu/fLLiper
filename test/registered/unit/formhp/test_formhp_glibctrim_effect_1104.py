# SPDX-License-Identifier: Apache-2.0
"""hostram audit 1103, glibc row: TP0 held ~3.2 GiB of free chunks in glibc's arenas; the audit's lever is malloc_trim.

The machinery predates this follow-up (measured in the logs, not assumed):
* the audited boot 1103_214945 shows ``trim=malloc_trim(ok)`` on EVERY FORMHP-HOSTMEM line (n=1..43, heap_free ~3.19 GiB
  stayed, rss -79..-124 MiB per minute) -- the periodic background trim already ran, and it returned what was FULLY free;
  the rest of the 3.2 GiB is arena fragmentation a trim cannot reach;
* MALLOC_ARENA_MAX is already 2 in the container (``arena_max=2`` on the PDFLIP-IDLE-CENSUS lines of both boots);
* the IdleCensus trim (pdflip/idle_census.py) counts ``trimmed=1..4`` at idle.
What was missing is the FEATURE-EFFECT proof line for the trim itself (rule 02.11.: every feature carries its own effect
line with the measured values). This test pins that line: RSS before/after, given back, trim_ms -- on the sampler's
daemon path, never on a scheduler code path, default ON.

Hermetic (CPU): all readers injected; one fake process drives the trim branch directly.
"""

import logging

from flliper.srt import feature_effect as fe
from flliper.srt import formhp_hostmem as hm
from flliper.srt.environ import envs
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

MIB = 1 << 20
GIB = 1 << 30


class _Proc:
    """Heap with 3.2 GiB of free chunks; the trim hands back everything above 3.0 GiB of heap_free and 100 MiB of rss."""

    def __init__(self, heap_free=3200 * MIB, rss_drop=100 * MIB):
        self.heap_use = 3500 * MIB
        self.heap_free = heap_free
        self.rss_drop = rss_drop
        self.rss = 50 * GIB
        self.trims = 0

    def mallinfo(self):
        return {"heap_use": self.heap_use, "heap_free": self.heap_free, "mmap_n": 17, "mmap_bytes": 543 * MIB,
                "arena": self.heap_use + self.heap_free, "keep": 0}

    def status(self):
        return {"rss": self.rss, "anon": self.rss, "shmem": 0, "swap": 0, "threads": 225}

    def pinned(self):
        return 3043 * MIB, 1810 * MIB

    def regions(self):
        return {}

    def trim(self):
        self.trims += 1
        self.heap_free = max(3000 * MIB, self.heap_free - 200 * MIB)
        self.rss -= self.rss_drop
        return True

    def sampler(self, **kw):
        kw.setdefault("trim", self.trim)
        kw.setdefault("census_bytes", 0)
        return hm.HostMemSampler(mallinfo=self.mallinfo, status=self.status, pinned=self.pinned, regions=self.regions,
                                 census=lambda: None, clock=lambda: 0.0, **kw)


def _clean():
    hm._FE_LAST.clear()
    fe._FEATURES.pop("glibc_heap_trim", None)


def test_defaults_on():
    """Vorgabe AN (rule 14.10.): HOSTMEM and the trim bound ship on."""
    assert envs.FLLIPER_FORMHP_HOSTMEM.get() is True
    assert envs.FLLIPER_FORMHP_HOSTMEM_TRIM_GIB.get() == 1.0


def test_trim_feeds_the_feature_effect_line(caplog):
    _clean()
    p = _Proc()
    s = p.sampler(trim_bytes=1 * GIB)
    with caplog.at_level(logging.INFO):
        line = s.sample()
    assert "malloc_trim(ok)" in line                      # the HOSTMEM line keeps its note
    assert p.trims == 1
    assert hm._FE_LAST["given"] == 100.0                  # rss -100 MiB, in MiB
    f = fe._FEATURES["glibc_heap_trim"]
    assert f.samples["metric"] == [100.0] and f.active == 1
    eff = fe.line_for(f, 60.0)
    assert eff is not None and eff.startswith("FEATURE-EFFECT name=glibc_heap_trim")
    assert "metric=given_back_mib_per_trim" in eff
    assert "last_rss_before_mib=" in eff and "last_rss_after_mib=" in eff
    assert "last_trim_ms=" in eff                         # the price, measured not estimated
    assert "verdict=OK" in eff                            # >= 1 MiB given back


def test_below_the_bound_no_trim_no_effect():
    _clean()
    p = _Proc(heap_free=512 * MIB)                        # below TRIM 1 GiB
    s = p.sampler(trim_bytes=1 * GIB)
    line = s.sample()
    assert p.trims == 0 and "glibc_heap_trim" not in fe._FEATURES
    assert "trim=-" in line


def test_trim_without_gain_is_named(caplog):
    _clean()
    p = _Proc(rss_drop=0)                                 # trim ok, but nothing resident came back
    s = p.sampler(trim_bytes=1 * GIB)
    s.sample()
    f = fe._FEATURES["glibc_heap_trim"]
    eff = fe.line_for(f, 60.0)
    assert "verdict=NO_EFFECT" in eff and "rss_did_not_drop" in eff


def test_missing_symbol_is_named(caplog):
    _clean()
    p = _Proc()
    s = p.sampler(trim_bytes=1 * GIB, trim=lambda: False)  # malloc_trim symbol missing (musl)
    s.sample()
    eff = fe.line_for(fe._FEATURES["glibc_heap_trim"], 60.0)
    assert "verdict=NO_EFFECT" in eff and "symbol_missing" in eff
