# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1219 (h1): the container entrypoint WARNS on low MemAvailable, it never refuses the start.

The rule 06.10.: no refusal because of host RAM -- ledger, launcher and start scripts warn only, one lets it come
to an OOM. Since HOSTWARN2 (13.10.) the launcher and the host ledger warned (HOST-RAM-WARN HOST-MEM); the release entrypoint's
``preflight_memory`` still called ``refuse_value MEMORY MEMAVAIL`` (MemAvailable < PROFILE_MEMAVAIL_MIN_GIB, default 40 GiB; liftable
only with FLLIPER_FORCE=1). Now it prints ``HOST-RAM-WARN MEMAVAIL`` with MemTotal / MemAvailable / the threshold and its source, and
the start goes on; the register lists MEMAVAIL as warns-only.

The function runs as it stands in the entrypoint (extracted from the file), over a fake /proc/meminfo, with ``say`` / ``refuse_value``
stubs that record what it does; the mutant (the old refuse line put back) must fail the same checks."""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
import unittest

from flliper.srt.pdflip import refusals as R
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="stage-a-test-cpu")

HERE = os.path.dirname(os.path.abspath(__file__))
ENTRYPOINT = os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", "docker", "pdflip-release", "entrypoint.sh"))
GIB_KB = 1024 * 1024
OLD_REFUSE = ('    [ "$SUB" = "dryrun" ] && say "WARN: MemAvailable < $min GiB ($src; dry run only)" \\\n'
              '      || refuse_value MEMORY MEMAVAIL "MemAvailable $((avail / 1048576)) GiB < $min GiB ($src)"\n')


def _function(src: str, name: str) -> str:
    m = re.search(r"^%s\(\) \{\n.*?^\}\n" % re.escape(name), src, re.S | re.M)
    if m is None:
        raise AssertionError(f"{name}() not found in {ENTRYPOINT}")
    return m.group(0)


def _run(func: str, avail_gib: int, total_gib: int = 125, env=None):
    with tempfile.TemporaryDirectory() as d:
        mi = os.path.join(d, "meminfo")
        with open(mi, "w") as fh:
            fh.write(f"MemTotal:       {total_gib * GIB_KB} kB\nMemFree:        1000 kB\nMemAvailable:   {avail_gib * GIB_KB} kB\n")
        body = func.replace("/proc/meminfo", mi)
        script = ("say() { echo \"SAY $*\"; }\n"
                  "refuse() { echo \"REFUSE $*\"; exit 7; }\n"
                  "refuse_value() { echo \"REFUSE_VALUE $*\"; exit 7; }\n"
                  "pinned_reserve_for_cgroup() { :; }\n"
                  "SUB=${SUB:-start}\n" + body + "preflight_memory\necho WEITER\n")
        e = {"PATH": os.environ.get("PATH", "/usr/bin:/bin")}
        e.update(env or {})
        p = subprocess.run(["bash", "-c", script], capture_output=True, text=True, env=e, timeout=30)
        return p.returncode, p.stdout


class TestMemAvailWarns(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.path.isfile(ENTRYPOINT):
            raise unittest.SkipTest(f"no {ENTRYPOINT}")
        with open(ENTRYPOINT, encoding="utf-8") as fh:
            cls.src = fh.read()
        cls.func = _function(cls.src, "preflight_memory")

    def _assert_warns_and_goes_on(self, rc, out, avail, minimum, src):
        self.assertEqual(rc, 0, out)
        self.assertIn("WEITER", out)                                   # the start goes on
        self.assertNotIn("REFUSE", out)
        line = [ln for ln in out.splitlines() if "HOST-RAM-WARN MEMAVAIL" in ln]
        self.assertEqual(len(line), 1, out)
        self.assertIn(f"MemTotal 125 GiB, MemAvailable {avail} GiB < {minimum} GiB ({src})", line[0])
        self.assertIn("no refusal on host RAM", line[0])

    def test_low_memavailable_warns_with_the_numbers_and_the_start_goes_on(self):
        rc, out = _run(self.func, avail_gib=20, env={"PROFILE_MEMAVAIL_MIN_GIB": "40"})
        self._assert_warns_and_goes_on(rc, out, 20, 40, "profile")

    def test_the_callers_own_floor_warns_the_same_way(self):
        rc, out = _run(self.func, avail_gib=50, env={"FLLIPER_MEMAVAIL_MIN_GIB": "64"})
        self._assert_warns_and_goes_on(rc, out, 50, 64, "FLLIPER_MEMAVAIL_MIN_GIB")

    def test_a_dry_run_says_the_same_line(self):
        rc, out = _run(self.func, avail_gib=10, env={"SUB": "dryrun"})
        self._assert_warns_and_goes_on(rc, out, 10, 40, "profile")

    def test_enough_memory_prints_no_warning(self):
        rc, out = _run(self.func, avail_gib=90)
        self.assertEqual(rc, 0)
        self.assertIn("WEITER", out)
        self.assertNotIn("HOST-RAM-WARN", out)
        self.assertIn("SAY meminfo: MemTotal 125 GiB, MemAvailable 90 GiB", out)

    def test_the_function_holds_no_refusal(self):
        self.assertNotIn("refuse", self.func)
        self.assertNotIn("MEMAVAIL", R.ENTRYPOINT_FORCE_CODES)
        self.assertEqual(R.by_code("MEMAVAIL").klass, R.CLASS_WARN)
        self.assertNotIn("MEMAVAIL", R.entrypoint_wired_codes(self.src))   # the register's pin to the source agrees

    def test_mutant_the_old_refusal_is_caught(self):
        """The old line put back where the warning stands: the same checks must fail (exit, no WEITER, a REFUSE_VALUE)."""
        warn = re.search(r'^    say "HOST-RAM-WARN MEMAVAIL.*\n', self.func, re.M)
        self.assertIsNotNone(warn)
        mutant = self.func.replace(warn.group(0), OLD_REFUSE)
        rc, out = _run(mutant, avail_gib=20, env={"PROFILE_MEMAVAIL_MIN_GIB": "40"})
        self.assertEqual(rc, 7, out)
        self.assertNotIn("WEITER", out)
        self.assertIn("REFUSE_VALUE MEMORY MEMAVAIL MemAvailable 20 GiB < 40 GiB (profile)", out)
        with self.assertRaises(AssertionError):
            self._assert_warns_and_goes_on(rc, out, 20, 40, "profile")


if __name__ == "__main__":
    unittest.main()
