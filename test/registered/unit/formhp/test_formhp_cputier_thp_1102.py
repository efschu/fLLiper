# SPDX-License-Identifier: Apache-2.0
"""formhp-cputier-thp-1102: the CPU tier's expert arena names how much of it the kernel backed with 2 MiB pages. CPU only.

230t: the CPU tier streams its cold experts at 67-80 us each (median 77, = 34 GB/s) against 54-61 us C-timed (43-49 GB/s, formhp-r-1025); that
ablation measured 4 KiB pages at -3..10 %. On this host the free memory has no 2 MiB block (buddyinfo empty above order 7, thp_fault_fallback
3.7 M vs thp_fault_alloc 0.45 M, MADV_COLLAPSE of 256 MiB -> ENOMEM, system-wide nr_anon_transparent_hugepages 88 = 176 MiB while the server held
an 18.7 GiB MADV_HUGEPAGE arena): the arena is 4 KiB pages and nothing said so. Pinned: the parse, the warning rule and the report line.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt.layers.moe import formhp_cpu_store as cs
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

ROLLUP = """00400000-7ffc00000000 ---p 00000000 00:00 0                              [rollup]
Rss:             1000000 kB
AnonHugePages:      40960 kB
Shmem_PmdMapped:        0 kB
"""


def test_anon_huge_mib_parses_smaps_rollup_and_is_minus_one_when_unreadable():
    assert cs.anon_huge_mib(ROLLUP) == 40
    assert cs.anon_huge_mib("Rss: 1 kB\n") == -1
    assert cs.anon_huge_mib("AnonHugePages: nope kB\n") == -1
    assert isinstance(cs.anon_huge_mib(), int)  # the live process: a number, or -1 where /proc is not readable


def test_the_verdict_names_a_mostly_4k_arena_and_the_remedy():
    said = cs.thp_verdict(176, 19198, True)
    assert said and "176 of 19198 MiB" in said and "compact_memory" in said and "3-10 %" in said
    assert cs.thp_verdict(10000, 19198, True) is None          # more than half huge-page backed: nothing to say
    assert cs.thp_verdict(0, 19198, False) is None             # FLLIPER_FORMHP_CPU_HUGEPAGES=0: 4 KiB by choice
    assert cs.thp_verdict(-1, 19198, True) is None             # unreadable: no claim
    assert cs.thp_verdict(0, 0, True) is None                  # no arena


def test_the_report_line_carries_the_thp_figure_only_when_measured():
    r = cs.BuildReport(experts=7261, bytes=int(18.7 * 2**30), seconds=9.85)
    assert " thp_mib=" not in r.line()
    r.thp_mib, r.thp_of_mib = 176, 19149
    assert " thp_mib=176/19149" in r.line()
