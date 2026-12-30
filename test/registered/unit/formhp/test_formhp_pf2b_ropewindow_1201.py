# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-ropewindow-1201 (441): a PF2b stage of a staged-YaRN stage >= 2 reads its RoPE rows from a table of the EPISODE's rows only (built
in steps, in the stage pool, read without the row offset); the lazy fill of stage 1 runs in steps; a test can make a stage pass fail.

Measured Z1E68 (164b6bfe56) 01.12., 3080b: "STAGE ROPE ... rows=2359232 yarn_stage=4 row_offset=1572864", then in the first pass
"AcceleratorError: CUDA error: out of memory" -> the rank left, the server went down."""

from __future__ import annotations

import types

import pytest
import torch

from flliper.srt import formhp_pf2b_stagesvc as SV
from flliper.srt.layers.rotary_embedding import lazy_cos_sin_cache as LZ


class Rope:
    """A rotary module whose row r is the number r in every column (a staged table's rows are told apart by their absolute row)."""

    COLS = 4

    def __init__(self, filled: int = 8, capacity: int = 4096, short: bool = False):
        self.cos_sin_cache = self._build_cos_sin_rows(0, capacity)
        self._lazy_cos_sin = types.SimpleNamespace(filled=int(filled), capacity=int(capacity), ptr=int(self.cos_sin_cache.data_ptr()))
        self.built = []
        self.asked = []
        self.short = short

    def _build_cos_sin_rows(self, start, end, *, device=None, dtype=None):
        if getattr(self, "built", None) is not None:
            self.built.append((int(start), int(end)))
        n = int(end) - int(start) - (1 if getattr(self, "short", False) else 0)
        return (torch.arange(int(start), int(start) + n, dtype=torch.float32).unsqueeze(1).expand(n, self.COLS).contiguous())

    def _ensure_cos_sin_cache_length(self, needed):
        self.asked.append(int(needed))
        st = self._lazy_cos_sin
        if st is not None and int(needed) >= st.filled:
            st.filled = min(st.capacity, int(needed) + 1)


def _lm(*ropes):
    return types.SimpleNamespace(layers={40 + i: types.SimpleNamespace(rotary_emb=r) for i, r in enumerate(ropes)})


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(SV.STAGE_ROPE_WINDOW_ENV, raising=False)
    monkeypatch.delenv(SV.PASS_FAIL_INJECT_ENV, raising=False)
    SV._INJECT["done"] = ""
    yield
    SV._INJECT["done"] = ""


def test_the_figures_of_the_measured_case():
    assert round(2359232 * 256 / (1 << 20)) == 576          # the lazy table at stage 4, filled from row 0
    assert round((786368 + 1) * 256 / (1 << 20)) == 192     # the episode's own rows
    assert SV.ROPE_STEP_ROWS * 256 == 16 << 20              # one build step's table piece


def test_the_window_holds_the_rows_of_the_stage_block_and_is_read_without_the_offset():
    rope = Rope()
    LZ._LAZY_MODULES.add(rope)
    orig, state = rope.cos_sin_cache, rope._lazy_cos_sin
    w = SV.stage_rope_window(_lm(rope, rope), [40, 41], rope_off=1000, max_ctx=300, step=128)
    try:
        assert w is not None and len(w.saved) == 1 and w.rows == 301           # one table per module, however many layers share it
        win = rope.cos_sin_cache
        assert win is not orig and tuple(win.shape) == (301, Rope.COLS)
        assert torch.equal(win[:, 0], torch.arange(1000, 1301, dtype=torch.float32))   # position p reads row offset + p
        assert rope.built[-3:] == [(1000, 1128), (1128, 1256), (1256, 1301)]   # built in steps, never the whole stretch at once
        assert rope._lazy_cos_sin is None and rope not in LZ._LAZY_MODULES     # no per-batch / event fill reaches the window
        assert rope._formhp_stage_filled == 301                                # (434): the indexer grows nothing
        assert state.filled == 8                                               # the lazy table was not filled for it
    finally:
        w.restore()
    assert rope.cos_sin_cache is orig and rope._lazy_cos_sin is state and rope in LZ._LAZY_MODULES
    assert rope._formhp_stage_filled == 0 and w.saved == []
    LZ._LAZY_MODULES.discard(rope)


def test_stage_1_and_the_switch_keep_the_lazy_table(monkeypatch):
    rope = Rope()
    assert SV.stage_rope_window(_lm(rope), [40], rope_off=0, max_ctx=300) is None
    monkeypatch.setenv(SV.STAGE_ROPE_WINDOW_ENV, "0")
    assert SV.stage_rope_window(_lm(rope), [40], rope_off=1000, max_ctx=300) is None
    assert rope._lazy_cos_sin is not None and rope.cos_sin_cache.shape[0] == 4096


def test_a_builder_that_returns_other_rows_leaves_every_module_as_it_was():
    good, bad = Rope(), Rope(short=True)
    o1, o2, s1 = good.cos_sin_cache, bad.cos_sin_cache, good._lazy_cos_sin
    assert SV.stage_rope_window(_lm(good, bad), [40, 41], rope_off=1000, max_ctx=300, step=128) is None
    assert good.cos_sin_cache is o1 and bad.cos_sin_cache is o2 and good._lazy_cos_sin is s1


def test_a_module_without_a_row_builder_is_named_and_nothing_changes():
    plain = types.SimpleNamespace(cos_sin_cache=torch.zeros(16, 4))
    assert SV.stage_rope_window(_lm(plain), [40], rope_off=1000, max_ctx=8) is None
    assert plain.cos_sin_cache.shape[0] == 16


def test_the_lazy_fill_of_a_stage_runs_in_steps():
    rope = Rope(filled=100, capacity=4096)
    assert SV._ensure_stage_rope(_lm(rope), [40], 1000) == 1
    assert rope.asked == [1000, 1000]                        # 900 rows: one step of the default size, then the caller's plain call (a no-op)
    assert rope._lazy_cos_sin.filled == 1001 and rope._formhp_stage_filled == 1000
    deep = Rope(filled=100, capacity=4096)
    assert SV._fill_rope_in_steps(deep, 1000, step=256) == 4
    assert deep.asked == [355, 611, 867, 1000]               # never more than 256 rows built in one call


def test_the_step_fill_stops_at_the_reservation_and_leaves_the_rest_to_the_plain_call():
    rope = Rope(filled=100, capacity=600)
    n = SV._fill_rope_in_steps(rope, 5000, step=256)
    assert n == 2 and rope.asked == [355, 599] and rope._lazy_cos_sin.filled == 600
    none = types.SimpleNamespace(_lazy_cos_sin=None)
    assert SV._fill_rope_in_steps(none, 5000) == 0


def test_an_injected_pass_failure_fires_once_on_the_named_card_before_its_time(monkeypatch):
    SV.pass_fail_inject("3080b", now=100.0)                                    # no switch: nothing
    monkeypatch.setenv(SV.PASS_FAIL_INJECT_ENV, "3080b#200")
    SV.pass_fail_inject("3080a", now=100.0)                                    # another card: nothing
    with pytest.raises(RuntimeError, match="injected stage pass failure"):
        SV.pass_fail_inject("3080b", now=100.0)
    SV.pass_fail_inject("3080b", now=101.0)                                    # once per value
    monkeypatch.setenv(SV.PASS_FAIL_INJECT_ENV, "3080b#300")
    with pytest.raises(RuntimeError):
        SV.pass_fail_inject("3080b", now=250.0)


def test_a_value_left_in_the_switch_file_lapses(monkeypatch):
    monkeypatch.setenv(SV.PASS_FAIL_INJECT_ENV, "3080b#200")
    SV.pass_fail_inject("3080b", now=200.0)                                    # the time is over: nothing, also after a boot
    monkeypatch.setenv(SV.PASS_FAIL_INJECT_ENV, "3080b")
    SV.pass_fail_inject("3080b", now=1.0)                                      # no time named: nothing
    monkeypatch.setenv(SV.PASS_FAIL_INJECT_ENV, "3080b#soon")
    SV.pass_fail_inject("3080b", now=1.0)
