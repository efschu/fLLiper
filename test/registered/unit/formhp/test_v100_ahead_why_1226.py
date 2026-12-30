# SPDX-License-Identifier: Apache-2.0
"""The pass's line says why a layer's K/V prefix did not come ahead of its attention, and in how many pieces it lies in the host copy (formhp_kvstream, the rolling prompt arena of
test_formhp_qwen_rolling_prefix_1223, whose stand-in server this uses)."""

from __future__ import annotations

import os
import re
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import test_formhp_qwen_rolling_prefix_1223 as RP  # noqa: E402
from test_formhp_qwen_rolling_prefix_1223 import LAYERS, PAGE, _Card, _Chat, _clean, _passes, _Server, pool  # noqa: E402,F401

from flliper.srt import formhp_kvstream as ks  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


def _line(pool, monkeypatch, chat, sizes, cut=32):  # noqa: F811
    """The prompt read pass by pass. -> what every pass's line says of its loads: {name: value}, {} = nothing was loaded."""
    monkeypatch.setattr(ks, "arena_selftest_due", lambda n, how="": False)      # (_clean has switched the kernel off that takes the many pieces: test_v100_ahead_gather_1226)
    ks.take_attn_stage(emit=False)
    s = _Server(pool, [chat], monkeypatch, _Card(monkeypatch))
    out = []
    for p, m in _passes(chat, sizes):
        s.admit([(chat, p, m)])
        s.run([(chat, p, m)], cut=cut)
        out.append(dict(re.findall(r"(arena_\w+)=(\S+)", ks.take_attn_stage())))
    return out


def test_a_prefix_that_came_ahead_says_in_how_many_pieces(pool, monkeypatch):  # noqa: F811
    first, second, third = _line(pool, monkeypatch, _Chat(pool, 192), [64, 64, 64])
    assert "arena_ahead" not in first                                # nothing before it
    for one in (second, third):
        assert one["arena_ahead"] == f"{LAYERS - 1}/{LAYERS}" and "arena_ahead_off" not in one
    assert 1 <= int(second["arena_pieces"]) <= 64 // PAGE and int(second["arena_pieces"]) <= int(third["arena_pieces"]) <= 128 // PAGE


def test_too_many_pieces_are_named_and_counted(pool, monkeypatch):  # noqa: F811
    seen = []
    real = ks.PageHeads.runs
    monkeypatch.setattr(ks.PageHeads, "runs", lambda self: seen.append(real(self)) or seen[-1])
    monkeypatch.setattr(ks, "ROLL_MAX_RUNS", 0)
    _first, second, third = _line(pool, monkeypatch, _Chat(pool, 192), [64, 64, 64])
    for one in (second, third):
        assert one["arena_ahead"] == f"0/{LAYERS}" and one["arena_ahead_off"] == f"pieces:{LAYERS - 1}", one
    assert int(third["arena_pieces"]) == len(seen[-1]) > 0


@pytest.mark.parametrize("why, spoil", [
    ("not_yet", lambda mp: mp.setattr(ks.PageHeads, "runs", lambda self: None)),
    ("torn_page", lambda mp: mp.setattr(ks.PageHeads, "runs", lambda self: [])),
    ("switch", lambda mp: mp.setenv("FLLIPER_FORMHP_KVS_ROLL_AHEAD", "0")),
    ("not_asked", lambda mp: mp.setattr(ks.ArenaUse, "pages", lambda self, row, page: None)),
    ("error", lambda mp: mp.setattr(ks, "_copy_rows", lambda *a: 1 / 0)),
])
def test_every_other_reason_has_its_name(pool, monkeypatch, why, spoil):  # noqa: F811
    spoil(monkeypatch)
    _first, second = _line(pool, monkeypatch, _Chat(pool, 128), [64, 64])
    assert second["arena_ahead_off"].split(":")[0] == why and not second["arena_ahead"].startswith(f"{LAYERS - 1}/"), second


def test_the_next_pass_starts_from_nothing(pool, monkeypatch):  # noqa: F811
    monkeypatch.setattr(ks, "ROLL_MAX_RUNS", 0)
    a = _line(pool, monkeypatch, _Chat(pool, 192), [64, 64, 64])
    assert a[1]["arena_ahead_off"] == a[2]["arena_ahead_off"]        # (counted a pass, not since the start)
    ks._not_ahead("pieces", 812)
    ks.take_attn_stage(emit=False)
    assert ks._ATT["ld_off"] == {} and ks._ATT["ld_pieces"] == 0
