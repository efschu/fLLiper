# SPDX-License-Identifier: Apache-2.0
"""formhp-hbtl-1117: the open hand-back keeps each step's FIRST time (``_hb_mark``) for the ROOM-HANDBACK line's ``tl=``; no hand-back -> nothing."""
from __future__ import annotations

import os
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
from flliper.srt import formhp_kv_elastic as KE  # noqa: E402

import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _form_copies_of_before(monkeypatch):
    """formhp-hostram-onecopy-1128 (315): these tests pin the Marlin form copies as the hand-back's source -- the way behind the switch; the default
    (one copy of a CPU-tier expert in host RAM: its CPU row) is pinned by test_formhp_hostram_onecopy_1128."""
    monkeypatch.setenv("FLLIPER_FORMHP_HOSTRAM_ONE_COPY", "0")


def test_first_time_counts(monkeypatch):
    ex = SimpleNamespace(_handback={"t_end": 1.0})
    monkeypatch.setattr(KE, "installed", lambda: ex)
    KE._hb_mark("submit", 1.2)
    KE._hb_mark("submit", 1.9)
    KE._hb_mark("commit")
    assert ex._handback["tl"]["submit"] == 1.2 and "commit" in ex._handback["tl"]


def test_no_handback_no_mark(monkeypatch):
    ex = SimpleNamespace(_handback=None)
    monkeypatch.setattr(KE, "installed", lambda: ex)
    KE._hb_mark("submit")
    monkeypatch.setattr(KE, "installed", lambda: None)
    KE._hb_mark("submit")


def test_a_lend_prefetches_the_lent_experts(monkeypatch):
    seen = []
    st = SimpleNamespace(prefetch=lambda keys: seen.append(list(keys)) or len(keys), stats={})
    ex = SimpleNamespace(v100_room=SimpleNamespace(form_marlin=st))
    assert KE._form_prefetch(ex, [(0, 3), (1, 4)]) == 2 and seen == [[(0, 3), (1, 4)]]
    monkeypatch.setenv("FLLIPER_FORMHP_FORM_PREFETCH", "0")
    assert KE._form_prefetch(ex, [(0, 3)]) == 0 and len(seen) == 1
    monkeypatch.delenv("FLLIPER_FORMHP_FORM_PREFETCH")
    assert KE._form_prefetch(SimpleNamespace(), [(0, 3)]) == 0


def test_direct_fill_is_never_cut(monkeypatch):
    from flliper.srt.layers.moe import formhp_swap_cascade as SC
    ex = object.__new__(KE.HostKvElastic)
    ex.counters = {}
    ex.v100_room = SimpleNamespace(form_marlin=object())
    ex.store = SimpleNamespace(host=SimpleNamespace(blocks={}))
    monkeypatch.setattr(SC, "form_direct_on", lambda: True)
    assert ex._fill_batch_fit(16, None) == 16 and ex.counters["fill_batch_direct"] == 1
    monkeypatch.setattr(SC, "form_direct_on", lambda: False)
    assert not ex._fill_direct_ready()
