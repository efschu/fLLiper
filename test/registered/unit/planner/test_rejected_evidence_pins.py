# SPDX-License-Identifier: Apache-2.0
"""The rejected register's ``evidence`` must point at code that still exists.

The register's whole premise is that a rejection carries the number or the
code site that produced it -- "a row with no evidence would be an opinion, and
an opinion cannot bind a later attempt" (``planner/rejected.py`` docstring).
An evidence string that names a FILE:LINE which has since moved is the same
failure in slow motion: the row still reads as authoritative while pointing at
unrelated code.

That is not hypothetical. ``pp_with_spec`` cited ``server_args.py:11214`` for an
assert that stood five thousand lines further down by then, was pinned anew six
times, and in the end described an exemption (a phase flip inside one engine)
whose flag was gone. The register's own rule is that verdicts are re-checked
before every feature order.

So the row names the FUNCTION that holds the guard, and this pins the guard's
text inside it: ordinary edits around it do not turn this red, the assert
changing or going does. It pins the CODE-SITE rows, not every row: a row whose
evidence is a measurement ("four boots x 16 points") has nothing in the tree to
point at.
"""

import re
import unittest
from pathlib import Path

from flliper.srt.planner.rejected import BLOCKED, by_key

_SRT = Path(__file__).resolve().parents[4] / "python" / "flliper" / "srt"
_SERVER_ARGS = _SRT / "server_args.py"

#: ``file.py Class.function`` or ``file.py function``, as an evidence string names a code site
_SITE = re.compile(r"([A-Za-z0-9_/]+\.py) (?:([A-Z]\w+)\.)?(_?[a-z]\w+)")


def _body(path: Path, name: str) -> str:
    """The source of the one function ``name`` in ``path``."""
    text = path.read_text()
    found = list(re.finditer(r"^( *)def %s\(" % re.escape(name), text, re.M))
    assert len(found) == 1, f"{path.name}: {len(found)} functions {name}"
    m = found[0]
    end = re.compile(r"^ {0,%d}\S" % len(m[1]), re.M).search(text, m.end())
    return text[m.start(): end.start() if end else len(text)]


class PpWithSpecEvidenceTest(unittest.TestCase):
    """``pp_with_spec`` names the assert that actually blocks the combination."""

    def test_entry_is_still_blocked(self):
        entry = by_key("pp_with_spec")
        self.assertEqual(entry.level, BLOCKED)

    def test_every_code_site_the_evidence_names_is_there(self):
        """The guard is two halves, so the row names two functions, and both are called."""
        sites = [(f, n) for f, _cls, n in _SITE.findall(by_key("pp_with_spec").evidence)]
        self.assertEqual(sites, [("server_args.py", "_refuse_proposing_drafter_under_pp"),
                                 ("arg_groups/overrides.py", "_pipeline_parallel_overlap_disable")])
        for file, name in sites:
            _body(_SRT / file, name)
        self.assertIn("self._refuse_proposing_drafter_under_pp()", _SERVER_ARGS.read_text())

    def test_the_spec_half_is_still_a_hard_assert(self):
        """The verdict says 'hard assert, not an auto-disable'. Pin that word.

        If this is ever softened to a warning plus auto-disable, a PP boot
        would silently lose speculation instead of refusing, and this test is
        the thing that notices.
        """
        body = _body(_SERVER_ARGS, "_refuse_proposing_drafter_under_pp")
        self.assertRegex(body, r"if self\.pp_size <= 1:\s*\n\s*return\n")
        guard = "self.speculative_algorithm is None or self.speculative_draft_kv_only"
        self.assertIn("assert " + guard, body, "the pp_size>1 / speculation guard is no longer the hard assert the pp_with_spec register row describes")
        self.assertIn(guard, " ".join(by_key("pp_with_spec").evidence.split()), "the row quotes another guard")

    def test_the_register_records_the_EXEMPTION(self):
        """The row must not claim that a pipeline carries nothing of a drafter.

        The assert has one: the producer of the draft's K/V. A row that read
        'no drafter at all' would forbid on paper what a prefill group is
        started with; one that still named the phase flip inside one engine
        would allow what no server can be started with.
        """
        entry = by_key("pp_with_spec")
        text = (entry.verdict + " " + entry.why + " " + entry.cost).lower()
        self.assertIn("--speculative-draft-kv-only", text)
        self.assertNotIn("phase-flip", text)
        self.assertNotIn("phase_flip", text)

    def test_the_overlap_half_is_now_an_AUTO_DISABLE(self):
        """The sibling half went the other way, and the row says so.

        `_pipeline_parallel_overlap_disable` sets disable_overlap_schedule to
        True and warns, running BEFORE the assert, so that assert can no
        longer fire. Recording only the surviving hard assert would leave the
        register implying both halves still refuse.
        """
        overrides = (_SRT / "arg_groups" / "overrides.py").read_text()
        self.assertRegex(
            overrides,
            r"def _pipeline_parallel_overlap_disable\(view: Any\) -> dict:\s*\n"
            r"\s*if view\.pp_size > 1:(?:.|\n)*?"
            r'return \{"disable_overlap_schedule": True\}',
            "the overlap half is no longer the warning + auto-disable the "
            "pp_with_spec row describes",
        )
        # Naming the field is what makes this a real check: the PRE row
        # also contained the string "auto-disable", inside the phrase "not a
        # quiet auto-disable" -- the opposite claim. A substring test alone
        # would have passed against the stale text it is meant to catch.
        entry = by_key("pp_with_spec")
        why = entry.why.lower()
        self.assertIn("auto-disable", why)
        self.assertIn("disable_overlap_schedule", why)


if __name__ == "__main__":
    unittest.main()
