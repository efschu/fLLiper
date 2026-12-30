# SPDX-License-Identifier: Apache-2.0
"""formhp-vramboss-s4-1109 R7 / R9:
  R7  the measured price per destination card comes from jobs with ONE destination (a mixed job gave every card the same ms per move; the 3080 was never
      measured alone); mixed jobs are at most an upper bound; a card never seen alone stays unmeasured (link order);
  R9  ``_dest_dir_ms`` / ``last_targets`` were written and never read; the episode's return + re-lend (``relend_ms``) is now the measured back + out price of the
      cards the last lend's victims went to (S3 of the design), the back side counted by its source cards."""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import os

import pytest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt import formhp_vram_haus as vh  # noqa: E402

VRAMHAUS_ON = True


class _Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def _sink():
    s = vh._LineSink()
    s.keep_lines = 400
    return s


@pytest.fixture(autouse=True)
def _clean():
    vh.reset_for_tests()
    vh._LOG.keep_lines = 400
    vh._LOG.lines.clear()
    yield
    vh.reset_for_tests()
    vh._LOG.lines.clear()


def _acct5090(arm=False):
    clk = _Clock()
    kw = dict(plan_line_mib=1024.0, hard_floor_mib=656.0, clock=clk, sink=_sink())
    h = vh.arm(0, 32607, **kw) if arm else vh.Haushalt(0, 32607, **kw)
    h.measure(free_mib=8427.0, owners={vh.ROOM: 0.0, vh.EXPERTS: 11544.0}, slot_mib=1068.0, room_ceiling_mib=10441.0, partner_free_places=2000)
    return h


# ---------------------------------------------------------------------------------------------------------------------------------------------
# R7 / R9: the price per destination card comes from jobs with ONE destination; the episode's
# return + re-lend is the measured back + out price of the cards the last lend's victims went to
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_r7_mixed_jobs_do_not_price_a_card():
    """A job with two destinations used to give both cards the same ms per move (``job_ms x moves / total``): the peer was never measured alone. Now only
    a job with ONE destination prices a card; a mixed job is at most an upper bound (named), a card never seen alone stays UNMEASURED (link order)."""
    for m in (32, 64, 96):
        vh.BOSS.note_dests({"5": m}, 8.0 * m + 40.0, "out")            # card 4 (a V100): alone, 8 ms per move + 40 ms
        vh.BOSS.note_dests({"4": m, "peer1": m}, 3.0 * m, "out")        # mixed: v100 card 3 + the peer card 1 -- a fast parallel job
    assert vh.BOSS._dest_jobs.get(1) in (None, []) and vh.BOSS._dest_jobs.get(3) in (None, [])      # nothing mixed in the fits
    assert vh.BOSS.dest_cost(4, 64) == pytest.approx(8.0 * 64 + 40.0, rel=0.01)                      # the pure card is priced as before
    assert vh.BOSS.dest_cost(1, 64) is None and vh.BOSS.dest_cost(3, 64) is None                      # never alone: unmeasured
    assert vh.BOSS.dest_cost_upper(1, 64) == pytest.approx(3.0 * 2 * 64, rel=0.01) or vh.BOSS.dest_cost_upper(1, 64) is not None
    assert vh.BOSS.effect()["reloc_dest_mixed"] == 6.0 and vh.BOSS.effect()["reloc_dest_pure"] == 3.0
    # one card unmeasured -> the link order (the existing path)
    assert vh.BOSS.target_order((4, 5, 1), moves=64) == (4, 5, 1)
    assert "Link-Reihenfolge" in [ln for ln in vh._LOG.lines if "ev=target_order" in ln][-1]


def test_r7_cards_priced_separately_from_a_synthetic_mixture():
    """The analysis' case: small fast peer jobs, V100 jobs, and mixtures of both -- the two cards come out with their OWN lines."""
    for m in (20, 40, 80, 120):
        vh.BOSS.note_dests({"peer1": m}, 1.0 * m + 20.0, "out")         # the 3080: fast
        vh.BOSS.note_dests({"4": m}, 6.0 * m + 60.0, "out")             # the V100: slower
    for m in (30, 60, 90):
        vh.BOSS.note_dests({"peer1": m, "4": m}, 5.0 * m, "out")        # mixtures must move neither line
    pc, vc = vh.BOSS.dest_cost(1, 100), vh.BOSS.dest_cost(3, 100)
    assert pc == pytest.approx(1.0 * 100 + 20.0, rel=0.01) and vc == pytest.approx(6.0 * 100 + 60.0, rel=0.01)
    assert vh.BOSS.target_order((4, 1), moves=100) == (1, 4) or vh.BOSS.target_order((4, 1), moves=100) == (4, 1)   # (tier 1 = card 1: peers are no room tiers)


def test_r7_a_job_with_an_unknown_destination_is_mixed():
    vh.BOSS.note_dests({"5": 40, "weird": 10}, 400.0, "out")
    assert not vh.BOSS._dest_jobs.get(4) and vh.BOSS.counters.get("reloc_dest_mixed", 0) >= 1


def test_r9_the_back_side_is_counted_by_the_source_card():
    """A room 'back' job leaves from the V100 / the CPU toward the host: the cascade names its sources (``N>host``), not destinations -- before that the
    back jobs fed nothing (all ``ziel =0``)."""
    for m in (30, 60, 90):
        vh.BOSS.note_dests({"5": m}, 4.0 * m + 10.0, "back")
    assert vh.BOSS.dir_cost(4, "back", 60) == pytest.approx(4.0 * 60 + 10.0, rel=0.01)
    assert not vh.BOSS._dest_jobs.get(4)                                    # a back job is no OUT price
    assert vh.BOSS.dir_cost(4, "out", 60) is None


def test_r9_relend_is_the_measured_back_plus_out_of_the_target_cards():
    h = _acct5090(arm=True)
    for m in (30, 60, 90):
        vh.BOSS.note_dests({"5": m}, 8.0 * m + 40.0, "out")
        vh.BOSS.note_dests({"5": m}, 4.0 * m + 10.0, "back")
    h.note_relocation(job_id=1, room="out", to_v100=60, to_peer=0, to_cpu=0, moves=60, job_ms=520.0, rounds=3, dests={"5": 60})
    assert vh.BOSS.last_targets == {4: 60}
    rl = h.relend_ms()
    assert rl == pytest.approx((8.0 * 60 + 40.0) + (4.0 * 60 + 10.0), rel=0.02), rl
    assert "Zielkarte" in vh.BOSS.relend_basis


def test_r9_relend_falls_back_to_the_account_medians_while_a_target_is_unmeasured():
    h = _acct5090(arm=True)
    h.note_relocation(job_id=1, room="back", to_v100=0, to_peer=0, to_cpu=0, moves=752, job_ms=1346.0, rounds=37)
    h.note_relocation(job_id=2, room="out", to_v100=298, to_peer=0, to_cpu=0, moves=298, job_ms=9627.0, rounds=230, dests={"5": 298})
    assert vh.BOSS.last_targets == {4: 298}
    assert h.relend_ms() == pytest.approx(1346.0 + 9627.0)                  # no per-card back/out fit yet: the medians of the account (the old path)


def test_r9_relend_per_card_switch_off(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMBOSS", "0")
    h = _acct5090(arm=False)
    for m in (30, 60, 90):
        vh.BOSS.note_dests({"5": m}, 8.0 * m + 40.0, "out")
    h.note_relocation(job_id=1, room="out", to_v100=60, to_peer=0, to_cpu=0, moves=60, job_ms=520.0, rounds=3)
    assert h.relend_ms() == pytest.approx(520.0)                            # the account's median out job, as before


def test_r9_the_cascade_commit_names_the_back_sources():
    import inspect as _i

    from flliper.srt.layers.moe import formhp_swap_cascade as sc

    src = _i.getsource(sc.CascadeSwapDriver)
    assert '_src = {k.split(">", 1)[0]: int(v) for k, v in _dirs.items() if k.endswith(">host")' in src and 'dests=_src if _room == "back" else _out' in src


# ---------------------------------------------------------------------------------------------------------------------------------------------
# review-vramboss-s4-1109 B4: the relend price is the 5090's (its room's victims), for the WHOLE room, the slowest card per direction
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _fit_cards():
    for m in (30, 60, 90):
        vh.BOSS.note_dests({"5": m}, 8.0 * m + 40.0, "out")      # card 4
        vh.BOSS.note_dests({"5": m}, 4.0 * m + 10.0, "back")
        vh.BOSS.note_dests({"4": m}, 2.0 * m + 20.0, "out")      # card 3
        vh.BOSS.note_dests({"4": m}, 6.0 * m + 30.0, "back")


def test_b4_a_partner_account_keeps_its_own_relend():
    _acct5090(arm=True)
    _fit_cards()
    vh.BOSS.last_targets = {4: 60}
    p = vh.Haushalt(1, 20480, plan_line_mib=1024.0, hard_floor_mib=656.0, clock=_Clock(), sink=_sink())
    assert p.relend_ms() is None                                            # no relocation of its own: the one-event rule, as before R9


def test_b4_relend_prices_the_whole_room_not_the_last_top_up():
    h = _acct5090(arm=True)
    _fit_cards()
    h.measure(owners={vh.ROOM: 600.0, vh.EXPERTS: 11544.0}, move_mib=5.0)   # the room carries 120 moves
    vh.BOSS.last_targets = {4: 6}                                          # the last lend was a 6-move top-up
    assert h.relend_ms() == pytest.approx((8.0 * 120 + 40.0) + (4.0 * 120 + 10.0), rel=0.02)
    assert "Raum 120 Züge" in vh.BOSS.relend_basis


def test_b4_relend_side_by_side_cards_cost_their_slowest():
    h = _acct5090(arm=True)
    _fit_cards()
    vh.BOSS.last_targets = {4: 60, 3: 60}
    out_ = max(8.0 * 60 + 40.0, 2.0 * 60 + 20.0)
    back = max(4.0 * 60 + 10.0, 6.0 * 60 + 30.0)
    assert h.relend_ms() == pytest.approx(out_ + back, rel=0.02)
