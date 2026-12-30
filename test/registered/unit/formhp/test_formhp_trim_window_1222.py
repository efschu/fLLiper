"""nemochonk-422b-1222: after a cache trim the readings before it do not hold the chunk width down (tausch4: one row a pass for 5 s after every wide chunk)."""
from types import SimpleNamespace as NS

import pytest

from flliper.srt import formhp_chunk_fit as CF

M = CF.MIB


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setitem(CF.CACHE_TRIM, "t", -1e9)
    monkeypatch.setattr(CF, "saturating_model", lambda: True)              # (this model's rules: its plan profile says so)


def test_another_model_keeps_the_low_reading_for_its_five_seconds(monkeypatch):
    """main-1224: the Qwen and the 95B were measured with the window as it was."""
    monkeypatch.setattr(CF, "saturating_model", lambda: False)
    CF._CEIL_FREE_HIST.clear()
    t0 = 1e6
    assert CF._ceiling_free_window_min(782 * M, now=t0) == 782 * M
    CF.CACHE_TRIM["t"] = t0 + 0.3
    assert CF._ceiling_free_window_min(1692 * M, now=t0 + 0.4) == 782 * M
    CF._CEIL_FREE_HIST.clear()


def test_a_reading_before_the_trim_is_no_limit_after_it(monkeypatch):
    t0 = 1e6
    assert CF._ceiling_free_window_min(782 * M, now=t0) == 782 * M
    assert CF._ceiling_free_window_min(1692 * M, now=t0 + 0.2) == 782 * M          # no trim in between: the dip counts, as before
    CF.CACHE_TRIM["t"] = t0 + 0.3
    assert CF._ceiling_free_window_min(1692 * M, now=t0 + 0.4) == 1692 * M
    assert CF._ceiling_free_window_min(900 * M, now=t0 + 0.5) == 900 * M           # a dip after the trim counts again
    assert CF._ceiling_free_window_min(1692 * M, now=t0 + 0.6) == 900 * M


def _torch(calls, free_after):
    cuda = NS(empty_cache=lambda: calls.append(1), mem_get_info=lambda: (free_after, 0), memory_reserved=lambda: 10 * M, memory_allocated=lambda: 4 * M)
    return NS(cuda=cuda)


def test_a_long_prompt_trims_on_the_spot_and_inside_the_period(monkeypatch):
    from flliper.srt import formhp_side_mem as SM

    asked, calls = [], []
    monkeypatch.setattr(SM, "request_trim", lambda *a, **k: asked.append(a) or True)
    t = _torch(calls, 1692 * M)
    assert CF.trim_general_cache(t, 782 * M, 5735 * M, 900 * M, now=100.0) == (782 * M, 5735 * M) and asked and not calls   # the side thread, as before
    CF.CACHE_TRIM["t"] = 99.0
    assert CF.trim_general_cache(t, 782 * M, 5735 * M, 900 * M, now=100.0, now_please=True)[0] == 1692 * M
    assert len(asked) == 1 and len(calls) == 1
    assert CF.trim_general_cache(t, 782 * M, 5735 * M, 100 * M, now=100.0, now_please=True) == (782 * M, 5735 * M) and len(calls) == 1   # nothing to return


def test_the_next_chunk_of_a_long_prompt_reads_the_card_as_it_is_now(monkeypatch):
    t0 = 2e6
    CF._CEIL_FREE_HIST.clear()
    assert CF._ceiling_free_window_min(1354 * M, now=t0) == 1354 * M
    assert CF._ceiling_free_window_min(2908 * M, now=t0 + 0.3) == 1354 * M         # a short request beside a decode: the window, as before
    assert CF._ceiling_free_window_min(2908 * M, now=t0 + 0.6, fresh=True) == 2908 * M
    assert CF._ceiling_free_window_min(3000 * M, now=t0 + 0.7) == 2908 * M


def test_a_long_prompt_gets_the_cache_back_when_its_chunk_would_be_cut(monkeypatch):
    calls = []
    t = _torch(calls, 2894 * M)
    line = 4600 * M
    assert CF.trim_general_cache(t, 1354 * M, 4778 * M, 1540 * M, now=200.0, now_please=True) == (1354 * M, 4778 * M) and not calls    # above the near-OOM line
    assert CF.trim_general_cache(t, 1354 * M, 4778 * M, 1540 * M, now=200.0, now_please=True, line=line)[0] == 2894 * M and len(calls) == 1
    monkeypatch.setattr(CF, "_saturated_need", lambda r: 3200 * M)
    assert CF._long_chunk_line(9000) >= 3200 * M
    monkeypatch.setattr(CF, "_saturated_need", lambda r: None)
    assert CF._long_chunk_line(9000) == 0
