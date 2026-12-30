# SPDX-License-Identifier: Apache-2.0
"""formhp-roomquiet-1028: a chunk-room grow while no request decodes converts its victims on the scheduler thread.

formb168 bench: every long request started with TWO small passes (1408/1472, 1600/1664, 1344/1472,
1728/1984, 1152/1280, 1344/1280 rows, 0.75-1.0 s each: the whole cold expert set streams per pass) -- the second one because
the room was refused "KV-AHEAD: 71 of 1472 victim(s) have no CPU copy yet (at most 48 are copied on the scheduler thread)"
with no decode running. The 48 protects a running decode round; with ``room_quiet`` (ChunkFit.room: decode_live is False) a
room grow may convert up to ``FLLIPER_FORMHP_KV_AHEAD_SYNC_MAX_ROOM`` (default 512). CPU only (the kv_elastic fake card).
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

import test_formhp_kvahead_1027 as ka  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402

_reset_boot = ka._reset_boot  # the KV-AHEAD fixture: ahead on, sync budget 0


def test_quiet_room_grows_now_converting_its_victims(monkeypatch):
    w = ka._world()
    ex = w.ex
    monkeypatch.setattr(ke, "ahead_sync_max_room", lambda: 512)
    ex.room_quiet = True
    ch = ex.set_transient(500)
    assert ch is not None and ex.transient == 500 and ch.converted > 0


def test_a_room_beside_a_decode_keeps_the_sync_budget(monkeypatch):
    w = ka._world()
    ex = w.ex
    monkeypatch.setattr(ke, "ahead_sync_max_room", lambda: 512)
    ex.room_quiet = False
    with pytest.raises(ke.ElasticRefused, match="KV-AHEAD"):
        ex.set_transient(500)
    assert ex.transient == 0


def test_switch_off_keeps_the_sync_budget(monkeypatch):
    w = ka._world()
    ex = w.ex
    monkeypatch.setattr(ke, "ahead_sync_max_room", lambda: 0)
    ex.room_quiet = True
    with pytest.raises(ke.ElasticRefused, match="KV-AHEAD"):
        ex.set_transient(500)


def test_env_default_and_off(monkeypatch):
    import importlib

    monkeypatch.delenv("FLLIPER_FORMHP_KV_AHEAD_SYNC_MAX_ROOM", raising=False)
    k2 = importlib.reload(ke)
    assert k2.ahead_sync_max_room() == 512
    monkeypatch.setenv("FLLIPER_FORMHP_KV_AHEAD_SYNC_MAX_ROOM", "0")
    assert k2.ahead_sync_max_room() == 0


def test_chunk_fit_marks_the_room_quiet_only_without_a_live_decode():
    import inspect

    from flliper.srt import formhp_chunk_fit as CF

    src = inspect.getsource(CF.ChunkFit.room)
    i = src.index("ex.room_quiet = decode_live is False")
    assert i < src.index("chg = ex.set_transient(want)")
