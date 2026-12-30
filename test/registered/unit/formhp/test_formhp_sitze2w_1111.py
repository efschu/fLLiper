# SPDX-License-Identifier: Apache-2.0
"""formhp-sitze2w-1111 (hf6p lines: 'FORMHP-SEATCOMPACT DONE ... ms=25..265 sync_ms=0.2'): the compaction holds the scheduler 25-63 ms (p50), max 142-265 ms,
and sync_ms says the DEVICE wait is only ~0.2 ms -- the hold is HOST work. Before a rebuild on a side stream / round boundary is staffed, the breakdown has
to say WHERE. This suite pins the instruments: the DONE line's ``phases_ms=`` carries one slice per phase (gates, survey with its TreeView sub-time
(tree:<ms> nodes:<n>), plan, tree_exec, reserve, copy, sync, compare, commit, release, fsync), the REFUSED line carries ``at_ms=`` (how long the scheduler
was already held at the refusal), stats['compact_phase_ms'] sums the slices and effect() carries them as float-only compact_phase_<name>_ms. Plus the safe
truncation that came with it: the byte compare runs BUNDLED -- every (src, dst) piece of the whole compaction gets a device-side element compare, ONE
``item()`` reads the verdict, and the count no longer grows with the moved requests; on a mismatch the old named per-piece loop runs so the message stays
byte-equal ('byte compare of ... failed'), and a patched Bind.same (the suites' copy_failed seam) keeps the per-piece path."""

from __future__ import annotations

import logging
import os
import re
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_seat_compact as SC  # noqa: E402
from test_formhp_seat_compact_1110 import World, _clean  # noqa: E402,F401  (the autouse fixture comes along with it)


def _done(caplog):
    lines = [r.getMessage() for r in caplog.records if "SEATCOMPACT DONE" in r.getMessage()]
    assert len(lines) == 1, lines
    return lines[0]


def _phases(line):
    seg = re.search(r"phases_ms=(.+?) -- ", line)     # the survey token holds a space ("(tree:0.0 nodes=0)") -- capture to the line's " -- " tail
    assert seg, line
    out = {}
    for tok in seg.group(1).split(","):
        name, _, rest = tok.partition(":")
        out[name] = float(rest.partition("(")[0])
    return seg.group(1), out


# ---------------------------------------------------------------------------------------------------------------------------------------------
# (1) the DONE line: phases_ms= with every phase name, the sum below the total ms
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_1_the_done_line_names_every_phase_and_the_sum_bounded_the_total(caplog):
    w = World()
    w.rt.note_request_end()
    with caplog.at_level(logging.INFO, logger=SC.logger.name):
        w.tick(3)
    line = _done(caplog)
    seg, ph = _phases(line)
    for name in SC.PHASES:
        assert name in ph, f"phase {name} missing from {seg}"
    assert "survey:" in seg and "(tree:" in seg and "nodes=" in seg, seg
    ms = float(re.search(r" ms=([0-9.]+) sync_ms=", line).group(1))
    assert sum(ph.values()) <= ms + 5.0, (sum(ph.values()), ms, seg)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# (2) the REFUSED line carries the time until the refusal
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_2_the_refused_line_carries_at_ms(caplog):
    w = World()
    w.sched.chunked_req = object()               # a gate that refuses before any work
    w.rt.note_request_end()
    with caplog.at_level(logging.INFO, logger=SC.logger.name):
        w.tick(3)
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "REFUSED reason=chunked_req" in text and "at_ms=" in text, text


# ---------------------------------------------------------------------------------------------------------------------------------------------
# (3) the phase sums: stats fills per phase, effect() carries them float-only
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_3_the_stats_sum_the_phases_and_the_effect_carries_them(caplog):
    w = World()
    w.rt.note_request_end()
    with caplog.at_level(logging.INFO, logger=SC.logger.name):
        w.tick(3)
    assert "SEATCOMPACT DONE" in "\n".join(r.getMessage() for r in caplog.records)
    pms = w.rt.stats["compact_phase_ms"]
    for name in ("gates", "survey", "plan", "reserve", "copy", "compare", "commit", "release"):
        assert name in pms and pms[name] >= 0.0, pms
    e = w.rt.effect()
    assert e["compact_phase_gates_ms"] == pytest.approx(pms["gates"])
    assert all(isinstance(v, float) for k, v in e.items() if k.startswith("compact_phase_")), \
        "the phase entries are plain floats (the fe fold casts every observed value)"


# ---------------------------------------------------------------------------------------------------------------------------------------------
# (4) the bundled byte compare: a corrupt copy still refuses with the named piece; a good copy still runs; the equals no longer grow with the requests
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_4_a_corrupt_copy_still_refuses_by_name_through_the_bundled_compare(caplog):
    w = World()
    mamba = w.pool.mamba_pool
    orig = mamba.copy_from

    def corrupt(src, dst):                        # the copy lands, then the destination drifts: the compare must name the GDN piece
        orig(src, dst)
        mamba.mamba_cache.temporal[:, dst] += 1

    mamba.copy_from = corrupt
    w.rt.note_request_end()
    with caplog.at_level(logging.INFO, logger=SC.logger.name):
        w.tick(3)
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "REFUSED reason=copy_failed" in text, text
    assert "byte_compare_of_the_GDN_state_id" in text.replace(" ", "_") or "byte compare of the GDN state id" in text.replace(",", " "), text
    assert w.rt.stats["compact_moves"] == 0 and w.reqs[0].req_pool_idx == 7, "the rollback stands (nothing re-pointed)"


def test_4_a_good_copy_compacts_through_the_bundled_compare(caplog):
    w = World()
    w.rt.note_request_end()
    with caplog.at_level(logging.INFO, logger=SC.logger.name):
        w.tick(3)
    assert "SEATCOMPACT DONE" in "\n".join(r.getMessage() for r in caplog.records)
    assert w.reqs[0].req_pool_idx == 3 and w.rt.stats["compact_moves"] > 0


def test_4_the_bundled_compare_reads_the_device_once_not_per_request(monkeypatch, caplog):
    counts = {"equal": 0, "item": 0}
    real_equal, real_item = torch.equal, torch.Tensor.item

    def eq(x, y):
        counts["equal"] += 1
        return real_equal(x, y)

    def item(self):
        counts["item"] += 1
        return real_item(self)

    monkeypatch.setattr(torch, "equal", eq)
    monkeypatch.setattr(torch.Tensor, "item", item)
    w = World(rows=(7, 6, 5), slots=(8, 1, 2), pps=((20, 28), (10, 11), (12, 13)))     # three movers: the old per-piece count scaled with them
    counts["equal"] = counts["item"] = 0
    w.rt.note_request_end()
    with caplog.at_level(logging.INFO, logger=SC.logger.name):
        w.tick(3)
    assert "SEATCOMPACT DONE" in "\n".join(r.getMessage() for r in caplog.records)
    assert counts["equal"] == 0, "the bundled pass compares device-side; torch.equal only runs in the naming fallback"
    assert counts["item"] <= 24, f"one read for the whole compare + the fixed host reads of survey/check/commit, no growth per piece: {counts}"
