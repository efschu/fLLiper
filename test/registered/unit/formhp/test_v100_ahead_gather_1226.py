# SPDX-License-Identifier: Apache-2.0
"""A long prompt's cached K/V come ahead of their layer in however many pieces they lie: beyond 96 runs of pages, or before anybody knows where the pages lie, a kernel of few blocks reads them beside the card's
other work (formhp_kvstream.ArenaUse.ahead, gather_beside_kernel). The server, its card and its chats are the stand-ins of test_formhp_qwen_rolling_prefix_1223; the kernel is the device's own text on the
host's simulation."""

from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from test_formhp_qwen_rolling_prefix_1223 import LAYERS, _both, _Chat, _clean, _equal, pool, pool8  # noqa: E402,F401
from test_v100_ahead_why_1226 import _line  # noqa: E402

from flliper.srt import formhp_kvstream as ks  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=40, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _on(_clean, monkeypatch):  # noqa: F811
    monkeypatch.delenv("FLLIPER_FORMHP_KVS_AHEAD_GATHER", raising=False)


# -- the kernel ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("row_bytes", [16, 528, 544, 1056, 8192, 8208])
@pytest.mark.parametrize("n, blocks", [(1, 32), (15, 4), (16, 1), (497, 32), (1000, 3)])
def test_every_row_stands_where_it_belongs_and_nothing_else_is_written(row_bytes, n, blocks):
    rng = np.random.default_rng(n * blocks + row_bytes)
    src = rng.integers(0, 256, (1200, row_bytes), dtype=np.uint8)
    idx = rng.permutation(1200)[:n].astype(np.int32)
    idx[rng.random(n) < 0.1] = -1                                       # no such row: zeros
    dst = np.full((n + 2, row_bytes), 7, np.uint8)
    assert ks.sim_lib().formhp_kvs_sim_gather_beside(src.ctypes.data, idx.ctypes.data, dst[1:].ctypes.data, n, row_bytes, blocks) == 0
    want = np.where((idx >= 0)[:, None], src[np.maximum(idx, 0)], 0)
    assert np.array_equal(dst[1:-1], want) and (dst[[0, -1]] == 7).all()


# -- the passes --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("cut", [None, 32, 24])
def test_a_prefix_in_many_pieces_comes_ahead_and_every_row_attends_to_the_same_cells(pool, monkeypatch, cut):  # noqa: F811
    monkeypatch.setattr(ks, "ROLL_MAX_RUNS", 2)
    copies = []
    real = ks._copy_rows
    monkeypatch.setattr(ks, "_copy_rows", lambda ls, half, dst, a, row, k, st: copies.append(k) or real(ls, half, dst, a, row, k, st))
    ref, got, s, card = _both(pool, monkeypatch, lambda: _Chat(pool, 192), [64, 64, 64], cut, judge=False)
    st = ks.take_arena_stats()
    assert _equal(ref, got) and st["ahead"] == 2 * (LAYERS - 1) and st["pieces"] == st["not_yet"] == 0
    assert st["prefix_cells"] == LAYERS * (64 + 128)                    # once a layer and pass, as with few pieces
    assert not copies and s.waits.count(7) and s.waits.count(11)        # (the pool's own loads are waited for on this way, too)


def test_the_int8_cells_of_the_device_come_the_same_way(pool8, monkeypatch):  # noqa: F811
    """The rows' bytes are what is copied, whatever they mean."""
    monkeypatch.setattr(ks, "ROLL_MAX_RUNS", 0)
    ls = ks.pool_streams(pool8).layer_streams[0]
    rng = np.random.default_rng(3)
    for half in ("k", "v"):
        host = (ls.host_k if half == "k" else ls.host_v).numpy()
        host[:] = rng.integers(0, 256, host.shape, dtype=np.uint8)
        import torch

        idx = torch.from_numpy(rng.permutation(host.shape[0])[:300].astype(np.int64))
        out = ls.gather_rows(idx, half, count_bytes=False, beside=ks.AHEAD_BLOCKS)
        assert np.array_equal(out.numpy(), host[idx.numpy()]) and np.array_equal(out.numpy(), ls.gather_rows(idx, half).numpy())


@pytest.mark.parametrize("runs", [None, []])
def test_nobody_has_to_know_where_the_pages_lie(pool, monkeypatch, runs):  # noqa: F811
    """None: the word is still on its way to the host. []: a page is not in one piece."""
    monkeypatch.setattr(ks.PageHeads, "runs", lambda self: runs)
    ref, got, s, card = _both(pool, monkeypatch, lambda: _Chat(pool, 192), [64, 64, 64], 32, judge=False)
    st = ks.take_arena_stats()
    assert _equal(ref, got) and st["ahead"] == 2 * (LAYERS - 1) and st["not_yet"] == st["pieces"] == 0


def test_few_pieces_still_go_by_the_copy_engine(pool, monkeypatch):  # noqa: F811
    monkeypatch.setattr(ks.LayerStream, "gather_rows", lambda self, idx, half, count_bytes=True, out=None, beside=0, real=ks.LayerStream.gather_rows: real(self, idx, half, count_bytes, out) if not beside else 1 / 0)
    ref, got, s, card = _both(pool, monkeypatch, lambda: _Chat(pool, 192), [64, 64, 64], 32, judge=False)
    assert _equal(ref, got) and ks.take_arena_stats()["ahead"] == 2 * (LAYERS - 1)


def test_the_arenas_own_check_goes_on(pool, monkeypatch, caplog):  # noqa: F811
    """A wrong cell on the new way is found like one on the old: the arena ends (the harness, which wants it to have served, says so)."""
    monkeypatch.setattr(ks, "ROLL_MAX_RUNS", 0)
    real = ks.LayerStream.gather_rows

    def wrong(self, idx, half, count_bytes=True, out=None, beside=0):
        got = real(self, idx, half, count_bytes, out, beside)
        if beside:
            got[5] ^= 1
        return got

    monkeypatch.setattr(ks.LayerStream, "gather_rows", wrong)
    with pytest.raises(AssertionError, match="switch-off"):
        _both(pool, monkeypatch, lambda: _Chat(pool, 192), [64, 64, 64], None)
    assert "FORMHP-KVS-ARENA SELFTEST FAILED" in caplog.text and ks._ARENA_OFF


def test_the_line_says_how_many_layers_came_that_way(pool, monkeypatch):  # noqa: F811
    monkeypatch.setattr(ks, "ROLL_MAX_RUNS", 0)
    _first, second, third = _line(pool, monkeypatch, _Chat(pool, 192), [64, 64, 64])
    for one in (second, third):
        assert one["arena_ahead"] == f"{LAYERS - 1}/{LAYERS}" and one["arena_ahead_gather"] == str(LAYERS - 1) and "arena_ahead_off" not in one


def test_the_line_says_nothing_of_it_where_the_copy_engine_brought_them(pool, monkeypatch):  # noqa: F811
    _first, second = _line(pool, monkeypatch, _Chat(pool, 128), [64, 64])
    assert second["arena_ahead"] == f"{LAYERS - 1}/{LAYERS}" and "arena_ahead_gather" not in second and int(second["arena_pieces"]) <= ks.ROLL_MAX_RUNS


def test_switched_off_the_layer_brings_them_as_before(pool, monkeypatch):  # noqa: F811
    monkeypatch.setattr(ks, "ROLL_MAX_RUNS", 0)
    monkeypatch.setenv("FLLIPER_FORMHP_KVS_AHEAD_GATHER", "0")
    _first, second = _line(pool, monkeypatch, _Chat(pool, 128), [64, 64])
    assert second["arena_ahead"] == f"0/{LAYERS}" and second["arena_ahead_off"] == f"pieces:{LAYERS - 1}" and "arena_ahead_gather" not in second


def test_the_loads_stream_goes_first(monkeypatch):
    from flliper.srt import formhp_devorder as dv

    made = []
    monkeypatch.setattr(dv, "own_stream", lambda device, priority="default": made.append(priority) or object())
    monkeypatch.setattr(dv, "_NAMED_STREAMS", {})
    a, b = ks._side_stream("cuda:0"), ks._side_stream("cuda:0")
    assert a is b and made == ["high"]
    assert dv.named_stream("cuda:0", "somebody") is not a and made == ["high", "default"]
