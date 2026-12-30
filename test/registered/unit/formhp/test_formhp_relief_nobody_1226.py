# SPDX-License-Identifier: Apache-2.0
"""FLLIPER_FORMHP_PF_RELIEF_TELL (qwen-1226): a prompt pass in which no partner card computes for another one is announced as such, and a 3080 runs it from its recorded pieces.

A partner card asks once a pass, at its first request, whether it may have a share in it (``PfReliefPeer.may_share``); its recorded pieces know nothing of one. For a pass of several sub-chunks the answer was yes whatever the
host did, so every pass of 2 049 to 4 095 rows ran by hand on both 3080s although such a pass is too narrow to be relieved (FORMHP-RELIEF-PRICE).

  * the REAL host runtime, relief, table and partner threads (integer data: every sum is exact): a narrow pass is announced, a relieved one is not, nor is one that hands over its experts of host RAM alone;
  * passes of every kind one behind the other: each has its own word;
  * a pass that was announced and would hand something over all the same runs unrelieved, by name, never with a short sum;
  * the way into the pieces themselves (formhp_peer_pfgraph) with the real table; the switch."""

from __future__ import annotations

import pytest

import test_formhp_peer_pfgraph_1110 as pg3080
import test_formhp_pf_relief_1121 as rt
import test_formhp_pfrelief_cold_1226 as cold
from flliper.srt.layers.moe import formhp_pf_relief as pr
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=40, suite="stage-a-test-cpu")

L, N_CPU, run = cold.L, cold.N_CPU, cold.run
rigs, make = cold.rigs, cold.make
NARROW = 20                                       # rows: with sub-chunks of 8 a pass of 9 to 19 has two or three and is not relieved


@pytest.fixture
def limits(monkeypatch):
    monkeypatch.setenv(pr.ENV_FROM_ROWS, str(NARROW))
    monkeypatch.delenv(pr.ENV_TELL, raising=False)


def _way(r):
    """How the partner card went into the passes since the last look."""
    got = dict(r.seen)
    r.seen.update(eager=0, recorded=0)
    return got["eager"], got["recorded"]


@pytest.mark.parametrize("T, cuts", [(9, None), (13, None), (16, None), (19, None), (13, [8]), (19, [8])])
def test_a_narrow_pass_of_several_sub_chunks_is_announced_and_runs_from_the_recordings(make, limits, monkeypatch, T, cuts):
    r = make(from_=0)
    run(r, monkeypatch, T, cuts)
    assert _way(r) == (0, 1) and sum(r.slow_lookups) > 0 and r.rl.stats["remote_windows"] == 0
    assert " relief=0/0 relief_not=- told=nobody sit_out=- " in r.lines[-1], r.lines[-1][:900]
    monkeypatch.setenv(pr.ENV_TELL, "0")
    run(r, monkeypatch, T, cuts)
    assert _way(r) == (1, 0) and "told=" not in r.lines[-1], "not told, as before"


@pytest.mark.parametrize("T, cuts", [(20, None), (24, None), (40, [16])])
def test_a_relieved_pass_is_not(make, limits, monkeypatch, T, cuts):
    r = make(from_=0)
    run(r, monkeypatch, T, cuts)
    assert _way(r) == (1, 0) and r.rl.stats["remote_windows"] == L and sum(r.slow_lookups) == 0 and cold.clean(r)
    assert f" relief={L}/{L} relief_not=- sit_out=" in r.lines[-1]


@pytest.mark.parametrize("T, cuts", [(9, None), (13, None), (19, None), (19, [8])])
def test_nor_is_a_narrow_one_that_hands_over_its_experts_of_host_ram(make, limits, monkeypatch, T, cuts):
    r = make(from_=1)
    run(r, monkeypatch, T, cuts)
    assert _way(r) == (1, 0) and cold.alone(r) == (1, L, N_CPU * L, 0) and r.rp.stats["experts"] == N_CPU * L
    assert f" cold_given={N_CPU * L}(alone) " in r.lines[-1] and "told=" not in r.lines[-1] and cold.clean(r)


def test_every_pass_has_its_own_word(make, limits, monkeypatch):
    r = make(from_=0)
    for T, from_, eager in ((13, 0, 0), (24, 0, 1), (13, 0, 0), (13, 1, 1), (13, 0, 0), (8, 0, 0), (24, 0, 1), (19, 1, 1), (19, 0, 0)):
        monkeypatch.setenv(pr.ENV_COLD_FROM, str(from_))
        run(r, monkeypatch, T)
        assert _way(r) == (eager, 1 - eager), (T, from_)
        assert cold.clean(r)


def test_a_pass_that_was_announced_hands_nothing_over_whatever_comes(make, limits, monkeypatch):
    """No way leads there; if one did, a card that runs from its recordings would leave the share out."""
    r = make(from_=0)
    real = r.rl.open_window

    def turned(round_no, layer, *a, **k):
        if layer == 1:
            r.rl._skip = -1                       # from the second window on the pass is relieved
        return real(round_no, layer, *a, **k)

    monkeypatch.setattr(r.rl, "open_window", turned)
    run(r, monkeypatch, 13)
    assert _way(r) == (0, 1) and r.rl.stats["open_failed"] == L - 1 and sum(r.slow_lookups) > 0
    monkeypatch.setattr(r.rl, "open_window", real)
    run(r, monkeypatch, 24)
    assert _way(r) == (1, 0) and r.rl.stats["remote_windows"] == L, "the next one is relieved as ever"


def _table():
    return pr.ReliefTable.create(None, L, 8, stride=2, rec_bytes=2, ring_bytes=16, peer_slots_=8)


def _peer(table):
    rp = pr.PfReliefPeer(1, "cpu", lambda _l: None, "", layers_per_round=pg3080.LAYERS, n_experts=16, sub_chunk_rows=2048, tier_fn=None, lander=rt._Lander(8), slots=8, attach=lambda _p: (table, None, None))
    rp.table = table
    return rp


def test_the_word_belongs_to_one_pass_and_comes_before_a_row(monkeypatch):
    table = _table()
    rp = _peer(table)
    seq = lambda rnd: rp._seq(rnd, 0)  # noqa: E731
    assert not table.nobody(seq(0)) and not table.nobody(0), "a new table says nothing about the first pass"
    assert [rp.may_share(3, n) for n in (1, 2, 5)] == [False, True, True]
    table.say_nobody(seq(3))
    assert [rp.may_share(3, n) for n in (1, 2, 5)] == [False] * 3 and rp.may_share(4, 2) and rp.may_share(2, 2)
    table.write_row(0, seq(5), 5, ())
    table.arm_row(0, seq(5))
    assert rp.may_share(5, 1) and rp.may_share(5, 2)
    table.say_nobody(seq(6))
    assert rp.may_share(5, 1) and not rp.may_share(6, 2)
    rp.table = None
    assert not rp.may_share(7, 2)


def test_a_table_of_another_version_is_refused():
    table = _table()
    table.w[1] = 1
    with pytest.raises(pr.PfReliefError, match="not a relief table of this version"):
        pr.ReliefTable(table.w)


@pytest.mark.parametrize("sizes", [[2048, 952], [2048, 1], [2048, 2048]])
def test_the_pieces_take_the_pass_that_was_announced(monkeypatch, sizes):
    pieces, pf, _experts, ex, runtime, _gr, _logs, _led = pg3080.make(monkeypatch)
    rp = runtime.pf_relief_peer = _peer(_table())
    chunks = pg3080.rand_chunks(sizes, seed=5)
    assert pg3080.window(pieces, pf, ex, runtime, chunks, round_no=7) is None and pieces.relief_rounds == 1 and pieces.pfg.stats["windows"] == 0
    rp.table.say_nobody(rp._seq(8, 0))
    assert pg3080.window(pieces, pf, ex, runtime, chunks, round_no=8) == sum(sizes) and pieces.relief_rounds == 1 and pieces.pfg.stats["windows"] == 1
    for (_layer, k), out in pf.partials.items():
        assert (out == pg3080.reference_partial(chunks[k])).all()


def test_the_switch_is_on_and_in_the_switch_file(monkeypatch):
    from flliper.srt import environ
    from flliper.srt import formhp_model_switches as ms
    from flliper.srt import formhp_pf2b_switches as sw

    assert pr.ENV_TELL in sw.NAMES and pr.tell_on({}) and not pr.tell_on({pr.ENV_TELL: "0"})
    monkeypatch.delenv(pr.ENV_TELL, raising=False)
    assert environ.envs.FLLIPER_FORMHP_PF_RELIEF_TELL.get() is True
    assert pr.ENV_TELL not in ms.DEFAULTS[ms.QWEN] and all(d.get(pr.ENV_TELL, "0") == "0" for d in ms.DEFAULTS.values())      # (off only until a model has run with it)
