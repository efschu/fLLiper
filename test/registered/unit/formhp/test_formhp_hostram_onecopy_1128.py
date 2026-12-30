# SPDX-License-Identifier: Apache-2.0
"""formhp-hostram-onecopy-1128 (315): a CPU-tier expert lies in host RAM ONCE -- as its CPU row.

Z1D82 (b1be1788d7), before every episode's take-over of the form ring --
 the experts a room lent, read into the ring and kept there by ``_form_prefetch`` for the hand-back's fill (17.11.), while the same
experts lie in their page-locked CPU rows (the copy the decode's zero-copy kernel computes with). Now (default): a lend reads / keeps no form record,
and every way of such an expert back onto a card re-lays it out of its row (the mover's conversion, the path that always stood behind the form
copies). The switch off = the form copies (pinned by test_formhp_formfill_1117 / test_formhp_hbtl_1117)."""
from __future__ import annotations

import logging
import os
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_kv_elastic as KE  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as SC  # noqa: E402


@pytest.fixture(autouse=True)
def _default(monkeypatch):
    monkeypatch.delenv(SC.HOSTRAM_ONE_COPY_ENV, raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_FORM_PREFETCH", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_HANDBACK_FORM", raising=False)
    monkeypatch.setattr(SC, "_ONE_COPY_SAID", [False])
    yield


class _Mover:
    def __init__(self):
        self.rows = []

    def cpu_to_marlin_stacked(self, rows):
        self.rows.append(list(rows))
        return {"w13": torch.zeros(len(rows), 1)}, torch.zeros(len(rows), 2)


def test_315_the_switch_is_on_by_default_and_reads_the_usual_words(monkeypatch):
    assert SC.hostram_one_copy_on() is True
    for v in ("0", "off", "false", "no"):
        monkeypatch.setenv(SC.HOSTRAM_ONE_COPY_ENV, v)
        assert SC.hostram_one_copy_on() is False
    monkeypatch.setenv(SC.HOSTRAM_ONE_COPY_ENV, "1")
    assert SC.hostram_one_copy_on() is True


def test_315_a_lend_reads_no_form_record_into_the_ring_and_keeps_none(caplog):
    seen = []
    st = SimpleNamespace(prefetch=lambda keys: seen.append(("pre", list(keys))) or len(keys), set_keep=lambda keys: seen.append(("keep", list(keys))), stats={})
    ex = SimpleNamespace(v100_room=SimpleNamespace(form_marlin=st), lent={0: {3: 1}})
    with caplog.at_level(logging.INFO):
        assert KE._form_prefetch(ex, [(0, 3), (1, 4)]) == 0 and KE._form_prefetch(ex, [(2, 5)]) == 0
    assert seen == [], "neither a read nor a kept record: the lent expert's CPU row is its one copy in host RAM"
    assert caplog.text.count("FORM-PREFETCH off") == 1 and "formhp-hostram-onecopy-1128" in caplog.text


def test_315_mutant_with_the_switch_off_the_lend_reads_and_keeps_as_before(monkeypatch):
    monkeypatch.setenv(SC.HOSTRAM_ONE_COPY_ENV, "0")
    seen = []
    st = SimpleNamespace(prefetch=lambda keys: seen.append(("pre", list(keys))) or len(keys), set_keep=lambda keys: seen.append(("keep", sorted(keys))), stats={})
    ex = SimpleNamespace(v100_room=SimpleNamespace(form_marlin=st), lent={0: {3: 1}})
    assert KE._form_prefetch(ex, [(1, 4)]) == 1
    assert seen == [("keep", [(0, 3), (1, 4)]), ("pre", [(1, 4)])]


def test_315_the_hand_backs_fill_converts_out_of_the_cpu_rows(monkeypatch):
    ex = object.__new__(KE.HostKvElastic)
    ex.counters = {}
    asked = []
    drv = SimpleNamespace(form_marlin=object(), _cpu_marlin=lambda mv, rows, keys: asked.append(keys) or 1 / 0, mailbox=None)
    ex.v100_room = drv
    rows = {0: ["r0", "r1", "r2"]}
    ex.store = SimpleNamespace(host=SimpleNamespace(blocks={0: object()}), cpu=rows)
    mv = _Mover()
    monkeypatch.setattr(SC, "form_direct_on", lambda: True)
    monkeypatch.setattr(SC, "FORM_UP", {"form": 0, "conv": 0, "form_runs": 0, "conv_runs": 0})
    assert ex._fill_direct_ready() is False and ex._fill_direct(0, [(7, 1, 40), (8, 2, 41)]) is None
    fields, exact = ex._fill_marlin(mv, 0, [(7, 1, 40), (8, 2, 41)])
    assert mv.rows == [["r1", "r2"]] and asked == [] and tuple(fields["w13"].shape) == (2, 1) and tuple(exact.shape) == (2, 2)
    assert SC.FORM_UP == {"form": 0, "conv": 2, "form_runs": 0, "conv_runs": 1}


def test_315_an_up_move_of_the_cascade_converts_out_of_the_row_and_never_asks_the_form_store(monkeypatch):
    monkeypatch.setattr(SC, "FORM_UP", {"form": 0, "conv": 0, "form_runs": 0, "conv_runs": 0})
    monkeypatch.setattr(SC, "form_marlin_stacked", lambda *a, **k: 1 / 0)
    drv = SimpleNamespace(form_marlin=object(), mailbox=SimpleNamespace(codec=object()))
    mv = _Mover()
    SC.CascadeSwapDriver._cpu_marlin(drv, mv, ["a", "b", "c"], [(0, 1), (0, 2), (0, 3)])
    assert mv.rows == [["a", "b", "c"]] and SC.FORM_UP["conv"] == 3 and SC.FORM_UP["form"] == 0
