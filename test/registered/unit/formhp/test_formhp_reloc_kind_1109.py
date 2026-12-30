# SPDX-License-Identifier: Apache-2.0
"""review-pendel-1109: ``FORMHP-VRAMHAUS ev=relocation`` names the job's kind and its trigger.

7xb5 (b3f5678528): relocation jobs alternated every ~1 s between ``room=-`` (94 moves host>peer1=91, host>4=2) and ``room=back`` (94 moves 5>host), and the line
could not say who planned the ``room=-`` ones (they were ring jobs: FORMHP-SWAP-PATH ring=1). Now: kind= room-out | room-back | ring-park | ladder | pair-urgent | pair,
trigger= the ring job's park kinds (gpu / relay / cpu / cpu_no_path / fill). CPU only. One file, plain pytest, never -n.
"""

from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_vram_haus as vh  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS", "1")
    vh.reset_for_tests()
    yield
    vh.reset_for_tests()


def test_the_kind_of_a_job():
    J = types.SimpleNamespace
    assert sc._reloc_kind(J(room="out", ring=True)) == "room-out"
    assert sc._reloc_kind(J(room="back", ring=True)) == "room-back"
    assert sc._reloc_kind(J(room=None, ring=True)) == "ring-park"
    assert sc._reloc_kind(J(room=None, ring=False, ladder=3)) == "ladder"
    assert sc._reloc_kind(J(room=None, ring=False, ladder=0, urgent=True)) == "pair-urgent"
    assert sc._reloc_kind(J(room=None, ring=False)) == "pair"


def test_the_ring_trigger_names_the_park_kinds():
    assert sc._ring_trigger([("gpu", 0, 1, 5, 0), ("gpu", 1, 1, 5, 0), ("cpu", 2, 0, 0, 3)]) == "ring-cpu,gpu"
    assert sc._ring_trigger([("cpu_no_path", 0, 0, 0, 0)]) == "ring-cpu_no_path"
    assert sc._ring_trigger([]) == "ring" and sc._ring_trigger(None) == "ring"


def test_the_job_dataclass_carries_the_trigger_and_the_commit_passes_both():
    j = sc._Job(1, [], {}, 0, 0)
    assert j.trigger == ""
    src = open(sc.__file__).read()
    assert 'job_kind=_reloc_kind(job), trigger=str(getattr(job, "trigger", "") or "-")' in src
    assert "job.trigger = _ring_trigger(getattr(self, \"_ring_notes\", None))" in src


def test_the_relocation_line_carries_kind_and_trigger():
    sink = vh._LineSink()
    sink.keep_lines = 400
    h = vh.Haushalt(0, 32607, plan_line_mib=1024.0, hard_floor_mib=400.0, clock=lambda: 1000.0, sink=sink)
    h.note_relocation(job_id=30, room="", job_kind="ring-park", trigger="ring-gpu", to_v100=2, to_peer=92, to_cpu=0, moves=94, job_ms=558.0, rounds=9)
    h.note_relocation(job_id=31, room="back", job_kind="room-back", trigger="-", to_v100=0, to_peer=0, to_cpu=0, moves=94, job_ms=681.0, rounds=25)
    lines = [str(ln) for ln in h.sink.lines if "ev=relocation" in str(ln)]
    assert any("job=30 room=- kind=ring-park trigger=ring-gpu moves=94" in ln for ln in lines), lines
    assert any("job=31 room=back kind=room-back trigger=- moves=94" in ln for ln in lines), lines
    h.note_relocation(job_id=32, room="", to_v100=0, to_peer=0, to_cpu=0, moves=1, job_ms=10.0, rounds=1)          # an old caller: kind / trigger default
    assert any("job=32 room=- kind=- trigger=- moves=1" in str(ln) for ln in h.sink.lines)
