"""formhp-hcgrid-1029: the HC read's CTAs-per-SM verdict per read kind (attention / FFN), not one process-wide value."""
import pytest

from flliper.srt.layers import hc_read_fused as hr


@pytest.fixture(autouse=True)
def _state(monkeypatch):
    keep = (hr.HcReadState.grid_mult, hr.HcReadState.grid_mult_attn, hr.HcReadState.grid_mult_ffn)
    monkeypatch.delenv("FLLIPER_FORMHP_HC_READ_GRID_PERKIND", raising=False)
    yield
    hr.HcReadState.grid_mult, hr.HcReadState.grid_mult_attn, hr.HcReadState.grid_mult_ffn = keep


def test_second_tune_does_not_overwrite_the_first():
    # formb186: attention tune x2, then the router (FFN) tune x1 -> last-wins set the process-wide value to 1
    hr.HcReadState.grid_mult, hr.HcReadState.grid_mult_attn, hr.HcReadState.grid_mult_ffn = 1, 2, 1
    assert hr.resolve_grid_mult(router=False) == 2
    assert hr.resolve_grid_mult(router=True) == 1


def test_untuned_kind_falls_back_to_process_wide_value():
    hr.HcReadState.grid_mult, hr.HcReadState.grid_mult_attn, hr.HcReadState.grid_mult_ffn = 3, None, 2
    assert hr.resolve_grid_mult(router=False) == 3
    assert hr.resolve_grid_mult(router=True) == 2


def test_explicit_wins_and_switch_off_restores_old_behaviour(monkeypatch):
    hr.HcReadState.grid_mult, hr.HcReadState.grid_mult_attn, hr.HcReadState.grid_mult_ffn = 1, 2, 1
    assert hr.resolve_grid_mult(router=False, grid_mult=4) == 4
    monkeypatch.setenv("FLLIPER_FORMHP_HC_READ_GRID_PERKIND", "0")
    assert hr.resolve_grid_mult(router=False) == 1  # the process-wide value of the last tune, as before
