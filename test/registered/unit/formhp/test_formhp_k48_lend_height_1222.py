# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1222 (CPU only): the HEIGHT a lend grows back to -- what the last prefills left standing.

Plan point 7.

Device (d980a03d27, 22.12.): every small extend gave 5 of 38 levels back (GIVE-BACK 105 + 26 experts, 25-47 ms) and the decode grew them
again a second later. The rule: a level grows back unless the prefills of the last WINDOW (60 s) took it more than once in STAND (20 s) = more than three
times. The world below drives the REAL tick / note_extend / before_prefill through minutes of rounds with the module's clock.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=12, suite="base-a-test-cpu")

import logging
import sys
import types

import pytest

from flliper.srt import formhp_lend_rows as LR

HOST, PEER = 0, 1
MIB = 1 << 20
FULL = 38                                     # the pass post carries 38 levels of 2 MiB (76 MiB), as the device's 3058 MiB + the K/V index room
SMALL, LARGE = 10.0, 58.0                     # MiB: a small extend leaves (76 - 10) / 2 = 33 levels, a chunk of a large prompt (76 - 58) / 2 = 9
ROUND = 0.01                                  # a decode round


class _Arena:
    """2 layers, boot rows 10; a level = 2 MiB (one 1 MiB row of each layer)."""

    def __init__(self, boot=10, h=44, layers=2):
        self.elastic = True
        self.slots_boot, self.k_max, self.rows_on, self.plan_gen = boot, boot + h, boot, 0
        self.layer_va = {l: h for l in range(layers)}
        self.tensors = [types.SimpleNamespace(elastic=True, layer=l, geom=types.SimpleNamespace(row_bytes=MIB)) for l in range(layers)]

    def rows_of(self, l, k):
        return self.slots_boot + max(0, min(int(k), self.k_max) - self.slots_boot)

    def mapped_rows(self, l):
        return self.rows_on

    def set_k_cap(self, k):
        return 0

    def set_rows(self, k):
        self.rows_on = int(k)
        return 0


class _World:
    """A scheduler, an exchange and a clock around the installed lend: decode rounds tick, extends are priced, decided, noted and launched, the exchange
    fills every lent row that stands and commits the give-back's switch when it is asked to advance."""

    def __init__(self, monkeypatch):
        self.now = 1000.0
        self.run_mib = 0.0                    # the chunk hold of the pass in flight (released when the decode starts)
        self.job, self.state, self.IDLE, self.next_job, self.executor = None, "idle", "idle", 7, None
        self.log = []                         # (moment, what, levels behind it)
        self._e = 0
        monkeypatch.setattr(LR, "_mono", lambda: self.now)
        monkeypatch.setattr(LR, "_kept_pool_mib", lambda: 0.0)
        monkeypatch.setattr(LR, "_kv_index_idle_mib", lambda: 0.0)
        monkeypatch.setattr(LR, "_running_pass_mib", lambda: self.run_mib)
        self.z = LR.LendRows(_Arena(), pass_post_mib=2.0 * FULL)
        LR._INSTALLED["lend"] = self.z

    # the driver's face
    def bufswap_flip(self, mv):
        self._flip = list(mv)
        self.job = types.SimpleNamespace(id=self.next_job)
        self.next_job += 1
        return True

    def commit(self):
        if self.job is not None:
            self.z.note_moves([(l, e, HOST, self.z.lent_row.get(l, {}).get(e, -1), tr, row) for l, e, _h, _r, tr, row in self._flip])
            self.job = None

    # the scheduler's face
    def _fill(self):
        for l in range(2):
            taken = set(self.z.lent_row.get(l, {}).values())
            for row in range(10, 10 + self.z.lent_levels()):
                if row not in taken:
                    self._e += 1
                    self.z.note_moves([(l, self._e, PEER, 100000 + self._e, HOST, row)])

    def tick(self, waits=False, need=None):
        before = self.z.lent_levels()
        LR.tick(self, prefill_waits=waits, need_mib=need)
        self.commit()
        if self.z.lent_levels() > before:
            self.log.append((self.now, "grow", self.z.lent_levels()))
        elif self.z.lent_levels() < before:
            self.log.append((self.now, "back", self.z.lent_levels()))
        self._fill()

    def decode(self, seconds):
        end = self.now + seconds
        while self.now < end - 1e-9:
            self.now += ROUND
            self.run_mib = 0.0                # a decode batch started: the pass's hold is gone
            self.tick()

    def extend(self, need, rest=False):
        """One extend batch of ``need`` MiB: the queue's tick prices it, the decision's hold stands, the hook notes it and gives back, it launches; the
        next tick still sees the pass in flight. ``rest`` = a chunk of the same prompt still waits behind it."""
        self.tick(waits=True, need=need)
        self.run_mib = need
        before = self.z.lent_levels()
        LR.note_extend(need)
        LR.before_prefill(self, poll=self.commit, need_mib=need)
        if self.z.lent_levels() < before:
            self.log.append((self.now, "back", self.z.lent_levels()))
        self.now += ROUND
        self.tick(waits=rest, need=need if rest else None)

    def large_prefill(self, chunks=8, every=0.5):
        """A long prompt: chunks with decode rounds between them while its rest waits."""
        for i in range(chunks):
            self.extend(LARGE, rest=i < chunks - 1)
            if i < chunks - 1:
                for _ in range(int(every / ROUND)):
                    self.now += ROUND
                    self.run_mib = 0.0
                    self.tick(waits=True, need=LARGE)

    def agents(self, seconds, every=1.0, needs=(SMALL,)):
        n = int(seconds / every)
        for i in range(n):
            self.extend(needs[i % len(needs)])
            self.decode(every - ROUND)

    def backs(self, since=0.0):
        return [x for x in self.log if x[1] == "back" and x[0] >= since]

    def grows(self, since=0.0):
        return [x for x in self.log if x[1] == "grow" and x[0] >= since]


@pytest.fixture
def world(monkeypatch, tmp_path):
    for k in (LR.REGROW_DECODE_ENV, LR.HEIGHT_STAND_ENV, LR.HEIGHT_WINDOW_ENV):
        monkeypatch.delenv(k, raising=False)
    LR.reset_for_tests()
    monkeypatch.setenv(LR.HOLD_ENV, str(tmp_path / "no.hold"))
    w = _World(monkeypatch)
    w.decode(1.0)
    assert w.z.lent_levels() == FULL          # nothing asked for room yet: the whole post is lent
    yield w
    LR.reset_for_tests()


def test_the_defaults_are_a_height_of_sixty_seconds_and_no_fixed_wait(world):
    assert LR.height_settings() == (20.0, 60.0) and LR.regrow_decode_s() == 0.0


def test_an_extend_every_second_leaves_the_lend_standing_without_a_pendulum(world, caplog):
    t0 = world.now
    with caplog.at_level(logging.INFO, logger=LR.logger.name):
        world.agents(180.0)
    # the first prefills take the five top levels (three times in the window), from then on the lend stands at what they leave
    assert len(world.backs()) == 4 and all(lv == 33 for _t, _w, lv in world.backs())
    assert not world.backs(t0 + 5.0) and not world.grows(t0 + 5.0)
    assert world.z.lent_levels() == 33 and world.z.height() == 33
    said = [r.getMessage() for r in caplog.records if " HEIGHT " in r.getMessage()]
    assert said and "HEIGHT 33 of 38 levels" in said[0] and len(said) <= 2


def test_extends_of_changing_need_take_a_level_at_most_three_times_a_minute(world):
    needs = (10.0, 6.0, 12.0, 8.0, 10.0, 4.0)                        # they leave 33, 35, 32, 34, 33, 36 levels
    world.agents(60.0, needs=needs)
    t1 = world.now
    world.agents(120.0, needs=needs)
    assert world.z.lent_levels() == 32 and not world.backs(t1) and not world.grows(t1)


def test_after_a_large_prefill_the_lend_grows_back_at_the_first_decode_round(world):
    world.agents(60.0)
    assert world.z.lent_levels() == 33
    n = len(world.z.takes)
    world.large_prefill()
    t1 = world.now
    assert world.z.lent_levels() == 9 and len(world.z.takes) <= n + 1    # eight chunks are ONE prefill
    assert not [g for g in world.grows(t1 - 4.0)]                        # nothing grew between the chunks
    world.decode(0.05)
    assert world.z.lent_levels() == 33                                   # back to the height of the small extends: not 9, not 38
    assert world.grows(t1)[0][0] - t1 <= 2 * ROUND
    # ... and stands there while the agents go on
    t2 = world.now
    world.agents(60.0)
    assert not world.backs(t2) and world.z.lent_levels() == 33


def test_large_prefills_more_often_than_the_rule_hold_the_lend_down_until_they_leave_the_window(world):
    for _ in range(4):
        world.large_prefill(chunks=2)
        world.decode(5.0)
    assert world.z.lent_levels() == 9 and world.z.height() == 9          # four in 60 s: growing 24 levels for 5 s each time does not pay
    world.decode(50.0)
    assert world.z.lent_levels() == FULL                                 # the first of them left the window: three may take a level again


def test_a_lend_left_alone_is_full_again(world):
    world.agents(30.0)
    assert world.z.lent_levels() == 33
    world.decode(61.0)
    assert world.z.lent_levels() == FULL and world.z.height() is None


def test_nothing_grows_beyond_what_the_pass_in_flight_leaves(world):
    world.large_prefill(chunks=1)                                        # its last tick saw the pass in flight (the chunk hold stands)
    assert world.z.lent_levels() == 9
    world.tick()                                                         # no prefill waits, the pass still runs: no level under its forward
    assert world.z.lent_levels() == 9
    world.decode(0.02)                                                   # the decode started: the hold is gone
    assert world.z.lent_levels() == FULL


def test_the_scheduler_notes_every_extend_also_with_no_level_standing(world, monkeypatch):
    from flliper.srt import formhp_chunk_fit as CF
    from flliper.srt import formhp_scheduler_hooks as SH
    from flliper.srt import formhp_vram_ledger as VL

    monkeypatch.setattr(VL, "held_mib", lambda name: 58.0 if name == CF.CHUNK_HOLD_NAME else None)
    monkeypatch.setattr(SH, "_armed_exchange_driver", lambda: world)
    world.z.arena.set_rows(10)                                           # nothing is lent right now
    world.z.standby.clear(), world.z.lent_row.clear(), world.z.takes.clear()
    assert world.z.lent_levels() == 0 and sys.modules["flliper.srt.formhp_lend_rows"] is LR
    SH._lend_before_prefill()
    assert [k for _t, k in world.z.takes] == [9] and world.z.take_open


# ------------------------------------------------------------------------------------------------------------------------------- the mutants
def test_mutant_without_the_height_every_extend_pays_the_pendulum(world, monkeypatch):
    """MUTANT (the lend before nemochonk-1222): every small extend takes the five top levels, the decode grows them back a second later."""
    monkeypatch.setenv(LR.HEIGHT_STAND_ENV, "0")
    world.agents(60.0, every=2.0)
    assert len(world.backs()) >= 28 and len(world.grows()) >= 28


def test_mutant_the_five_second_wait_never_grows_back_under_agent_load(world, monkeypatch):
    """MUTANT (687d43e825, FLLIPER_FORMHP_LEND_REGROW_DECODE_S=5 without a height): with an extend a second the lend stays where the large prefill
    left it."""
    monkeypatch.setenv(LR.HEIGHT_STAND_ENV, "0")
    monkeypatch.setenv(LR.REGROW_DECODE_ENV, "5")
    world.agents(10.0)
    world.large_prefill()
    world.agents(60.0)
    assert world.z.lent_levels() == 9


def test_mutant_the_plain_minimum_is_pinned_by_one_large_prefill(world, monkeypatch):
    """MUTANT (the height as the minimum of the window, STAND beyond WINDOW): one large prefill holds the lend at 9 levels for the whole window."""
    monkeypatch.setenv(LR.HEIGHT_STAND_ENV, "61")
    world.agents(10.0)
    assert world.z.lent_levels() == 33
    world.large_prefill()
    world.agents(50.0)
    assert world.z.lent_levels() == 9


def test_mutant_chunks_counted_one_by_one_pin_the_height_after_one_prompt(world, monkeypatch):
    """MUTANT (every extend its own prefill): the eight chunks of one prompt are eight takes -- the lend does not grow back behind it."""
    orig = LR.LendRows.note_extend

    def each(self, need, now=None):
        self.take_open = False
        return orig(self, need, now)

    monkeypatch.setattr(LR.LendRows, "note_extend", each)
    world.agents(10.0)
    world.large_prefill()
    world.decode(5.0)
    assert world.z.lent_levels() == 9


def test_mutant_without_the_pass_in_flight_the_lend_grows_under_its_forward(world, monkeypatch):
    """MUTANT (the tick blind for the running pass): the tick right behind the launch maps levels the forward was priced on."""
    monkeypatch.setattr(LR, "_running_pass_mib", lambda: 0.0)
    world.large_prefill(chunks=1)
    assert world.z.lent_levels() > 9
