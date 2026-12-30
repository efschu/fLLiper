"""Boot formb7 26.10.: both Form B peers died in DefaultPoolConfigurator with
"target_cell_size_per_token must be positive, got 0". A peer owns no target KV (cell 0 is the
legal KV-less state, sized via _KVLESS_STAGE_TOKENS) and the DFLASH draft pool lives on the host
only, so the DFLASH cell scaling must not run there -- and must still scale a rank that has KV."""

from types import SimpleNamespace

import pytest

from flliper.srt.model_executor import pool_configurator as pc


def _mr(dflash_draft_layers=5):
    return SimpleNamespace(
        mambaish_config=None,
        num_effective_layers=48,
        is_draft_worker=False,
        server_args=SimpleNamespace(speculative_cross_algorithm=False, speculative_draft_kv_only=False),
        spec_algorithm=SimpleNamespace(
            is_eagle=lambda: False, is_standalone=lambda: False, is_dflash_family=lambda: True
        ),
        dflash_family_draft_num_layers=dflash_draft_layers,
        # The S3a zero-share step (zero_token_share_cell) evaluates its QSA-cell argument eagerly
        # from mr.model_config.hf_config; a real ModelRunner always carries it.
        model_config=SimpleNamespace(hf_config=SimpleNamespace()),
    )


def _build(monkeypatch, cell):
    monkeypatch.setattr(pc.DefaultPoolConfigurator, "_compute_cell_size", lambda self, mr, n: cell)
    # Everything after the DFLASH block is a pass-through for these inputs; pin it so the test
    # isolates the scaling step.
    monkeypatch.setattr(pc, "apply_solo_draft_kv_cell_factor", lambda mr, target, c: c)
    monkeypatch.setattr(pc, "apply_window_pool_draft_charge", lambda mr, target, c: (c, 0))
    monkeypatch.setattr(pc.DefaultPoolConfigurator, "_compute_qsa_cell_size", lambda self, **kw: 0)
    return pc.DefaultPoolConfigurator(_mr())


def test_peer_without_target_kv_skips_dflash_scaling(monkeypatch):
    cfg = _build(monkeypatch, cell=0)
    assert cfg._cell_size == 0


def test_rank_with_target_kv_still_scales_for_the_draft(monkeypatch):
    cfg = _build(monkeypatch, cell=4096)
    assert cfg._cell_size > 4096


def test_scaler_still_refuses_a_zero_cell():
    from flliper.srt.speculative.dflash_utils import scale_kv_cell_size_per_token_for_dflash

    with pytest.raises(ValueError, match="must be positive"):
        scale_kv_cell_size_per_token_for_dflash(
            target_cell_size_per_token=0, target_num_layers=48, draft_num_layers=5
        )
