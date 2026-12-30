# SPDX-License-Identifier: Apache-2.0
"""qwen-uebertrag-1223: the 5090's cold experts out of their ready-made records stand in its clock.

Run 9 (f595a521af, 23.12.2026): since the records of cold experts are asked for (q17), the 5090's own share of them came out of the shared ring -- 1 605 experts a pass, 27 492 -> 29 097 in
``form_cum`` -- and the prefill clock said cold_experts=0 cold_compute_ms=0.0. The copies run on the compute stream, so nobody saw either that the card stood 250 - 375 ms a pass for them."""
from __future__ import annotations

import os
import pathlib
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402

import test_formhp_cold_formsplit_1128 as S  # noqa: E402
from flliper.srt.layers.moe import formhp_cold_stream as CS  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402
from test_formhp_cold_formsplit_1128 import _env  # noqa: E402,F401 -- the fixture

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

ALL = {(3, 5), (3, 7), (3, 9), (3, 11)}


def _bytes(cs, codec):
    return sum(int(torch.tensor(codec.shapes[f][0]).prod()) * torch.empty(0, dtype=codec.shapes[f][1]).element_size() for f in codec.fields)


def test_a_whole_layer_from_its_records_is_counted_and_timed(monkeypatch):
    cs, st, seen = S._rig(monkeypatch, ring=ALL)
    cs.spans = CS._Spans(cuda=False)
    pos, h, w, out = S._window()
    n0, b0 = cs.stats["experts"], cs.stats["bytes"]
    assert cs._form_run(3, [(0, 1), (2, 3)], S.W, pos, h, w, out, None) is True and len(seen) == 1
    one = _bytes(cs, CS.FORM_SOURCE["codec_fn"](3))
    assert cs.stats["experts"] - n0 == 4 and cs.stats["bytes"] - b0 == 4 * one > 0
    ms = cs.spans.resolve()
    assert ms["cold_h2d"] > 0 and ms["cold_wait"] == ms["cold_h2d"] and ms["cold_compute"] > 0


def test_a_layer_in_two_parts_counts_what_came_from_the_records(monkeypatch):
    cs, st, seen = S._rig(monkeypatch, ring={(3, 5), (3, 7)})
    cs.spans = CS._Spans(cuda=False)
    pos, h, w, out = S._window()
    n0 = cs.stats["experts"]
    assert cs._form_ring_part(3, S.ROWS, S.W, pos, h, w, out, None, None, None) is not None
    assert cs.stats["experts"] - n0 == 2 and cs.spans.resolve()["cold_compute"] > 0


def test_a_refused_record_counts_nothing(monkeypatch):
    cs, st, seen = S._rig(monkeypatch, ring={(3, 5)})
    cs.spans = CS._Spans(cuda=False)
    pos, h, w, out = S._window()
    n0 = cs.stats["experts"]
    assert cs._form_run(3, [(0, 1), (2, 3)], S.W, pos, h, w, out, None) is False
    assert cs.stats["experts"] == n0 and not seen and "cold_compute" not in cs.spans.resolve()


def test_every_way_through_the_records_is_booked():
    src = pathlib.Path(CS.__file__).read_text(encoding="utf-8")
    assert src.count("self._form_compute(") == 1 and src.count("self._form_book(") == 2       # computed in _form_run (main-1224: a layer in pieces too), handed to the tier's own call once (_form_as_block)
