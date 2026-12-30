# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1222 (CPU only): a give-back larger than one switch record goes out in parts.

d980a03d27 (the lend on 3966f2b9c4), lp 2's hold: "FORMHP-LEND-ROWS GIVE-BACK launched: 1142 lent experts onto their standby rows (the
hold file)" -- never done. ONE switch record carries the host control's capacity (formhp_control DEFAULT_MAX_CELLS 1024, one cell a move); the flip's
preflight refused the 1142 cells as "exceeds the control capacity" at every boundary as if busy (FORMHP-SWAP-TICKWHY publish_busy 6 -> 17995 -> 22780 a
minute), the switch job never ended, back_job stood, no level grew again, and every extend batch waited 2 s ("GIVE-BACK switch not acked after 2000
ms: the extend batch runs with the lent levels mapped", 21x; kalt59 22.5 s instead of 4.2; the lend's 4 GB and the prefill chunk booked together,
OVERBOOKED +295 MiB).
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import logging
import types

import pytest

from flliper.srt import formhp_lend_rows as LR
from flliper.srt.layers.moe import formhp_swap_cascade as SC

HOST, PEER = 0, 1
MIB = 1 << 20
LAYERS, LEVELS, LENT = 28, 41, 1142                   # 28 x 41 = 1148 lent rows, 1142 of them hold a lent expert (the device's count)
CAP = 1024


class _Arena:
    def __init__(self, boot=10, h=48, layers=LAYERS):
        self.elastic = True
        self.slots_boot = boot
        self.k_max = boot + h
        self.rows_on = boot
        self.plan_gen = 0
        self.layer_va = {l: h for l in range(layers)}
        self.tensors = [types.SimpleNamespace(elastic=True, layer=l, geom=types.SimpleNamespace(row_bytes=MIB)) for l in range(layers)]
        self.calls = []

    def rows_of(self, l, k):
        return self.slots_boot + max(0, min(int(k), self.k_max) - self.slots_boot)

    def mapped_rows(self, l):
        return self.rows_on

    def set_k_cap(self, k):
        return 0

    def set_rows(self, k):
        self.calls.append(int(k))
        self.rows_on = int(k)
        return 0


class _Drv:
    """The driver's contract the give-back uses; its control carries CAP cells a record, and its switch refuses more (flip_capacity_refusal)."""

    def __init__(self):
        self.job, self.state, self.IDLE, self.next_job, self.executor = None, "idle", "idle", 7, None
        self.control = types.SimpleNamespace(layout=types.SimpleNamespace(max_cells=CAP))
        self.flips, self.refused = [], 0

    def bufswap_flip(self, mv):
        if SC.flip_capacity_refusal(self.control, len(mv)):
            self.refused += 1
            return False
        self.flips.append(list(mv))
        self.job = types.SimpleNamespace(id=self.next_job)
        self.next_job += 1
        return True


@pytest.fixture
def lend(monkeypatch, tmp_path):
    LR.reset_for_tests()
    monkeypatch.setenv(LR.HOLD_ENV, str(tmp_path / "no.hold"))
    monkeypatch.setattr(LR, "_kept_pool_mib", lambda: 0.0)
    monkeypatch.setattr(LR, "GROW_QUIET_S", 0.0)
    z = LR.LendRows(_Arena(), pass_post_mib=4096.0)
    LR._INSTALLED["lend"] = z
    assert z.grow(LEVELS) == 0 and z.lent_levels() == LEVELS
    moves, n = [], 0
    for l in range(LAYERS):
        for i in range(LEVELS):
            if n == LENT:
                break
            moves.append((l, 100 + i, PEER, 200 + i, HOST, 10 + i))
            n += 1
    z.note_moves(moves)
    assert z.standby_above(0) == LENT
    yield z
    LR.reset_for_tests()


def _commit(z, drv):
    """The switch committed: its moves land on their standbys (formhp_swap_cascade._commit_finish -> note_moves), the job ends."""
    if drv.job is None:
        return
    z.note_moves([(l, e, HOST, r if r >= 0 else z.lent_row.get(l, {}).get(e, -1), tr, row) for l, e, _h, r, tr, row in drv.flips[-1]])
    drv.job = None


def test_a_give_back_of_1142_experts_goes_out_in_parts_of_one_record_and_ends(lend, caplog):
    drv = _Drv()
    with caplog.at_level(logging.INFO, logger=LR.logger.name):
        assert LR._back_step(lend, drv, 0, "the hold file") == "launched"
        assert [len(f) for f in drv.flips] == [CAP]
        assert LR._back_step(lend, drv, 0, "the hold file") == "wait"          # the part's job still runs
        _commit(lend, drv)
        assert LR._back_step(lend, drv, 0, "the hold file") == "launched"      # the rest
        _commit(lend, drv)
        assert LR._back_step(lend, drv, 0, "the hold file") == "done"
    assert [len(f) for f in drv.flips] == [CAP, LENT - CAP] and drv.refused == 0
    assert lend.lent_levels() == 0 and lend.back_job is None and not lend.draining and lend.stats["back_parts"] == 1
    said = [r.getMessage() for r in caplog.records if "GIVE-BACK launched" in r.getMessage()]
    assert f"one record carries {CAP} cells" in said[0] and "GIVE-BACK done" in " ".join(r.getMessage() for r in caplog.records)


def test_mutant_one_switch_for_all_never_goes_out_and_the_give_back_never_ends(lend, monkeypatch):
    """MUTANT (the give-back before nemochonk-1222: ONE switch of every lent expert): 1142 cells -- refused at every step, the levels stay mapped
    (on the device the job even opened and its record was refused at every boundary: the extend batches waited 2 s each)."""
    monkeypatch.setattr(LR, "switch_cap", lambda drv: 10 ** 9)
    drv = _Drv()
    for _ in range(50):
        assert LR._back_step(lend, drv, 0, "the hold file") == "busy"
    assert drv.refused == 50 and not drv.flips and lend.lent_levels() == LEVELS


def test_the_switch_cap_is_the_drivers_control_capacity():
    assert LR.switch_cap(_Drv()) == CAP
    from flliper.srt.layers.moe.formhp_control import DEFAULT_MAX_CELLS

    assert LR.switch_cap(types.SimpleNamespace()) == DEFAULT_MAX_CELLS


def test_the_driver_names_a_switch_no_record_can_carry():
    ctl = types.SimpleNamespace(layout=types.SimpleNamespace(max_cells=CAP))
    assert SC.flip_capacity_refusal(ctl, LENT) == f"{LENT} cells exceed the control capacity {CAP}"
    assert SC.flip_capacity_refusal(ctl, CAP) is None and SC.flip_capacity_refusal(None, LENT) is None


# ------------------------------------------------------------------------------------------------------------- the commit entry
from test_formhp_k4_flipguard_1102 import _driver, fake  # noqa: E402,F401 -- the flip guard's fake driver (formhp-flipguard-1102)

import numpy as np  # noqa: E402

CAP_WHY = f"{LENT} cells exceed the control capacity {CAP}"


def _tables(t):
    return t.tier_of.copy(), t.slot_of.copy(), t.cpu_row.copy()


def test_a_commit_no_record_can_carry_is_dropped_by_name_not_skipped_at_every_boundary(fake, caplog):
    d, job, tables = _driver(fake, preflight=CAP_WHY)
    before = _tables(tables)
    with caplog.at_level(logging.ERROR, logger=SC.logger.name):
        d._commit_flip()
    assert d.job is None and d.state == d.IDLE and d.skips["capacity_drop"] == 1 and d.skips["publish_busy"] == 0
    assert fake.calls == [] and all(np.array_equal(a, b) for a, b in zip(before, _tables(tables)))   # nothing edited, nothing sent
    assert "can never go out" in caplog.text and CAP_WHY in caplog.text


def test_mutant_a_capacity_refusal_read_as_busy_holds_the_job_forever(fake, monkeypatch):
    """MUTANT (_flip_preflight before nemochonk-1222: every refusal a skip of the boundary): the job stands at its commit entry for good --
    d980a03d27's publish_busy 6 -> 17995 -> 22780 a minute, back_job never ended."""
    monkeypatch.setattr(SC.CascadeSwapDriver, "_capacity_drop", lambda self, job, n, why: False)
    d, job, tables = _driver(fake, preflight=CAP_WHY)
    for _ in range(50):
        d._commit_flip()
    assert d.job is job and d.skips["publish_busy"] == 50 and fake.calls == []


def test_a_gate_or_ack_refusal_still_skips_only_this_boundary(fake):
    for why in ("lane gate: lane P has a round open", "table record 1 is not acked by every peer yet"):
        d, job, tables = _driver(fake, preflight=why)
        d._commit_flip()
        assert d.job is job and d.skips["publish_busy"] == 1 and "capacity_drop" not in d.skips
