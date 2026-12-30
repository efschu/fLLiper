"""formhp-determ-1101: FLLIPER_FORMHP_SWAPS=0 (static placement) must not arm the elastic KV (no cascade to hand slots to)."""
from flliper.srt import formhp_kv_elastic as ke

ARMED = {"FLLIPER_FORMHP": "1", "FLLIPER_PDFLIP_GROUP": "D"}


def test_default_stays_armed():
    assert ke.armed(ARMED)
    assert ke.armed({**ARMED, "FLLIPER_FORMHP_SWAPS": "1"})


def test_swaps_off_books_the_pool_whole_instead_of_refusing():
    for off in ("0", "false", "no", "off"):
        assert not ke.armed({**ARMED, "FLLIPER_FORMHP_SWAPS": off})


def test_other_gates_unchanged():
    assert not ke.armed({**ARMED, "FLLIPER_FORMHP_KV_ELASTIC": "0"})
    assert not ke.armed({"FLLIPER_FORMHP": "1", "FLLIPER_PDFLIP_GROUP": "P"})
