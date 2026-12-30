"""formhp-pf2b-runner-1108 S1f part 5: the home mirror of a stage segment (formhp_pf2b_mirror) and its place in the planner's VRAM.

* sizes per segment: QSA episode cells + indexer keys of prefix + episode, GDN state per request and layer; the write-back is the same
  arithmetic as p_layer_split.writeback_bytes (kv per token and layer x tokens + state per request and layer);
* the planner charges the mirror: a deeper prefix / a longer episode raises a QSA-holding card's need.
"""

from __future__ import annotations

from flliper.srt import formhp_pf2b_mirror as M
from flliper.srt import formhp_pf2b_stages as S
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def test_mirror_sizes_and_writeback():
    fam = S.families()
    m = M.mirror("3080a", 24, 36, fam, prefix=32768, episode_tokens=65536, requests=2)
    assert (m.attn_layers, m.gdn_layers) == (3, 9)
    assert m.episode_cell_bytes == 3 * 65536 * M.KV_CELL_BYTES
    assert m.indexer_key_bytes == 3 * (32768 + 65536) * M.INDEXER_KEY_BYTES
    assert m.state_bytes == 9 * 2 * M.GDN_STATE_BYTES
    assert m.writeback_bytes == 3 * 65536 * M.KV_CELL_BYTES + 9 * 2 * M.GDN_STATE_BYTES
    assert M.mirror("v100a", 0, 3, fam, prefix=0, episode_tokens=4096).attn_layers == 0


def test_planner_charges_the_mirror():
    """The mirror holds EVERY cell up to ``prefix_end`` on the stage card: the episode's own cells + (V1 KV_IN) the cached prefix's cells
    (``prefix_end - episode``), so the cell term depends on ``prefix_end`` and NOT on how it splits into prefix and episode; a deeper END raises
    the need by n_attn x delta x (cell + indexer key) + the staging ring's share. (Before V1 the test fixed ``prefix_end`` and varied the episode:
    that held only while the cached prefix's cells were not charged -- the planner is right, the old expectation was stale.)"""
    fam = S.families()
    rs = S.rates()
    S.note_rope_unfilled_cpu("3080a", None)                                    # no peer note published: the card's own reserve books its FULL fill (review A2 follow-up)
    st = [S.Stage("5090", 0, 24, 6), S.Stage("3080a", 24, 36, 3), S.Stage("3080b", 36, 48, 3)]
    n_attn = st[1].attn
    same_a = S.vram(st, 4096, 32768, 1, fam, rs, 3, episode_tokens=4096)[0]["3080a"]
    same_b = S.vram(st, 4096, 32768, 1, fam, rs, 3, episode_tokens=32768)[0]["3080a"]
    assert same_a == pytest_approx(same_b)                                   # the split of prefix_end into prefix + episode changes nothing
    a = S.vram(st, 4096, 32768 + 4096, 1, fam, rs, 3, episode_tokens=4096)[0]["3080a"]
    b = S.vram(st, 4096, 32768 + 65536, 1, fam, rs, 3, episode_tokens=65536)[0]["3080a"]
    delta = float(65536 - 4096)
    # per-card RoPE booking (commits b9eec7e25c + 5ef222e54e): the stage card's OWN lazy reserve is priced with rope_resident_rows(prefix_end, card) --
    # a foreign card without its own note books the FULL prefix end, so the per-token part carries n_attn x STAGE_ROPE_BYTES_PER_TOKEN beside mirror + ring.
    per_token = n_attn * (S.MIRROR_CELL_BYTES + S.MIRROR_KEY_BYTES + S.STAGE_ROPE_BYTES_PER_TOKEN) / (1 << 20) + S.STAGE_RING_LAYERS * S.STAGE_KIB_PER_PREFIX_TOKEN / 1024.0
    assert b - a == pytest_approx(delta * per_token)


def pytest_approx(x):
    import pytest

    return pytest.approx(x, rel=1e-6)
