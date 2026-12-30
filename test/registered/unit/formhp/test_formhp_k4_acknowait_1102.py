"""formhp-acknowait-1102 v2: the idle poll reads the peers' ack words with the bounded read (HostControl.acked_nowait; R1 230ai py-spy:
6 s in read_words <- _read_u32 <- acked <- _advance <- idle_tick); HostControl.acked -- send's gate -- stays BLOCKING (230am:
a busy bounded read inside send refused the COMMIT after the host flipped its map -> FormhpTierMapDivergence at record 2)."""

from __future__ import annotations

import types

import pytest

from flliper.srt.layers.moe import formhp_control as ctl


def _host(values, try_values=None, has_try=True):
    hc = object.__new__(ctl.HostControl)
    hc.n_sent = 1
    hc.counter_base = 0
    hc.layout = types.SimpleNamespace(n_peers=len(values), ack_flag=lambda seat: 16 * seat)
    reads = {"blocking": 0, "try": 0}

    def _read_u32(off):
        reads["blocking"] += 1
        return values[off // 16]

    ex = types.SimpleNamespace(_read_u32=_read_u32)
    if has_try:
        def _try_read_u32(off, budget_s):
            reads["try"] += 1
            assert budget_s == ctl.ACK_POLL_BUDGET_S
            tv = try_values if try_values is not None else values
            return tv[off // 16]

        ex._try_read_u32 = _try_read_u32
    hc.ex = ex
    return hc, reads


@pytest.fixture(autouse=True)
def _on(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_ACKED_NOWAIT", "1")


def test_landed_words_answer_as_before():
    hc, reads = _host([1, 1])
    assert hc.acked_nowait() is True and reads == {"blocking": 0, "try": 2}
    hc, _ = _host([1, 0])
    assert hc.acked_nowait() is False


def test_a_copy_that_did_not_land_is_not_acked_yet_never_a_wait():
    b0 = ctl.ACKED_STATS["busy"]
    hc, reads = _host([1, 1], try_values=[1, None])
    assert hc.acked_nowait() is False and reads["blocking"] == 0
    assert ctl.ACKED_STATS["busy"] == b0 + 1


def test_switch_off_and_foreign_exchange_read_blocking(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_ACKED_NOWAIT", "0")
    hc, reads = _host([1, 1], try_values=[None, None])
    assert hc.acked_nowait() is True and reads == {"blocking": 2, "try": 0}
    monkeypatch.setenv("FLLIPER_FORMHP_ACKED_NOWAIT", "1")
    hc, reads = _host([1, 1], has_try=False)
    assert hc.acked_nowait() is True and reads["blocking"] == 2


def test_nothing_sent_is_acked():
    hc, reads = _host([0])
    hc.n_sent = 0
    assert hc.acked() is True and hc.acked_nowait() is True and reads == {"blocking": 0, "try": 0}


def test_send_gate_acked_is_blocking_never_the_bounded_read():
    """230am regression: the copy of an ack that IS there did not land within the budget -- send's gate must still see it."""
    hc, reads = _host([1, 1], try_values=[None, None])
    assert hc.acked() is True and reads == {"blocking": 2, "try": 0}
