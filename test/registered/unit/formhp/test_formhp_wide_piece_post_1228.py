# SPDX-License-Identifier: Apache-2.0
"""ds41-1228: a prompt's widest piece is booked in the plan from the start, and the decode loses nothing by it.

DeepSeek-V4.1 on the 5090: its prompts are to be read in pieces of up to 12 288 rows (``FLLIPER_FORMHP_PROMPT_ROWS``) instead of 8 192.

  * the plan's post of a prompt pass is what the passes seen say of the widest piece: their own part and what each row added, not in proportion to the rows; a figure the start asks for is still the least;
  * what the larger post takes from the experts' own rows the lend (formhp_lend_rows, the real one, over an arena and a card made of numbers) gives back as lent rows in a decode: as many experts on the card as with the
    small post, no level left lying; before the wide pass every level is home and the pass fits above the plan line -- which it does not with the small post -- and the next decode has them again.
"""
from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest

from flliper.srt import formhp_construct as C
from flliper.srt import formhp_lend_rows as LR
from flliper.srt import formhp_piece as P
from flliper.srt import formhp_vram_ledger as VL
from flliper.srt import formhp_vram_rest as R
from flliper.test.ci.ci_register import register_cpu_ci
from test_formhp_k48_lend_height_1222 import _Arena, _World

register_cpu_ci(est_time=8, suite="base-a-test-cpu")
MIB = 1 << 20
PROFILE = {"side_by_need": True, "pass_mib_at_4096": C.DS41_PASS_MIB_AT_4096, "passes_seen": C.DS41_PASSES_SEEN, "pass_saturates": True}


@pytest.fixture
def start(monkeypatch):
    """The post of a start with these figures in its environment."""
    monkeypatch.setattr(VL, "room_lender_armed", lambda: False)
    monkeypatch.setattr(P, "ring", lambda: 2)

    def post(rows=8192, prompt=None, asked=None, profile=PROFILE):
        monkeypatch.setattr(VL, "_model_profile", lambda: profile)
        for name, v in ((P.ENV, prompt), (VL.PASS_POST_ENV, asked)):
            monkeypatch.delenv(name, raising=False)
            if v is not None:
                monkeypatch.setenv(name, str(v))
        return VL.pass_post_mib(rows)

    return post


def test_the_post_follows_the_widest_piece_by_its_own_part_and_its_rows(start):
    old, wide, widest = start(), start(prompt=12288), start(prompt=16384)
    assert 4098 <= old < 4300 and wide == start(rows=12288)                                      # (4 098 = the dearest pass seen up to 8 192 rows)
    assert (wide - old) / 4096 == pytest.approx((widest - wide) / 4096, abs=0.01) and 0.2 < (wide - old) / 4096 < 0.35
    assert wide < 0.9 * old * 1.5                                                                # .. far less than half as much again
    assert start(prompt=8192) == start(prompt=0) == old and start(prompt=32768) == widest        # (a ring of two pieces: four ranges of 4 096 rows are the most)
    assert start(asked=4200) == max(old, 4200) and start(prompt=12288, asked=4200) == wide and start(prompt=12288, asked=6000) == 6000


def test_the_post_beside_gguf_experts_is_what_their_own_passes_say(start):
    """UD-IQ1_S: the post of 16 384 rows lies above every pass seen, by more than what stands beside a pass's pool has ever differed (884 MiB against 242), and below what the EXL3 experts' passes say.
    MUTANT (without the pass of 12 446 rows, whose prompt asked for its log probabilities): 20 MiB above the dearest one."""
    gguf = {**PROFILE, "passes_seen": C.DS41_GGUF_PASSES_SEEN}
    post, most = start(prompt=16384, asked=4200, profile=gguf), max(m for _r, m in C.DS41_GGUF_PASSES_SEEN)
    assert most + 642 <= post < 6000 < start(prompt=16384, asked=4200)


def test_a_model_without_passes_seen_keeps_its_post(start):
    other = {"side_by_need": True, "pass_mib_at_4096": 2574.0}
    assert start(rows=4096, prompt=12288, profile=other) == start(rows=4096, profile=other) == 2574
    assert start(prompt=12288, profile={**PROFILE, "passes_seen": ((8000, 4000.0),)}) == 2 * C.DS41_PASS_MIB_AT_4096      # (one width says no slope)
    assert start(prompt=12288, profile={**PROFILE, "side_by_need": False}) == 0


LEVEL, OWN, FREE = 423.6, 11574.0, 1805.0      # MiB, starts 49 and 51: a row more in every layer; the experts' own rows beside a post of 4 200; what a decode without a lent row finds free beyond the post


class Card(_World):
    """The 5090: ``post`` MiB of it are the prompt pass's, the experts' own rows shrink by what it is above 4 200."""

    def __init__(self, monkeypatch, post):
        super().__init__(monkeypatch)
        arena = _Arena()
        for t in arena.tensors:
            t.geom = types.SimpleNamespace(row_bytes=int(LEVEL / 2 * MIB))
        self.z = LR.LendRows(arena, pass_post_mib=post)
        LR._INSTALLED["lend"] = self.z
        self.own, self.room, self.beside, self.pool, self.low = OWN + 4200.0 - post, post + FREE, 0.0, 0.0, 1e9
        monkeypatch.setattr(LR, "driver_free_mib", self.free)
        monkeypatch.setattr(LR, "_kept_pool_mib", lambda: self.pool)

    def free(self):
        f = self.room - LEVEL * self.z.lent_levels() - self.beside - self.pool
        self.low = min(self.low, f)
        return f

    def experts(self):
        return self.own + LEVEL * self.z.lent_levels()

    def decode(self, seconds, takes=650.0, dt=0.05):
        self.beside = takes
        for _ in range(int(round(seconds / dt))):
            self.now += dt
            self.run_mib = 0.0
            if self.z.lent_levels() == 0 and self.pool <= 0.0:
                self.z.measure_room(self.free())
            LR.tick(self, prefill_waits=False, need_mib=None, seats=1)
            self.commit()
            if not self.z.draining:
                self._fill()
        return self.experts()

    def prompt(self, need):
        """A pass of ``need`` MiB: decided, its rows asked back, launched. -> MiB free before it takes its own"""
        self.beside = 0.0
        LR.tick(self, prefill_waits=True, need_mib=need, seats=0)
        self.commit()
        self.run_mib = need
        LR.note_extend(need)
        self.said = LR.before_prefill(self, poll=self.commit, need_mib=need)
        free = self.free()
        self.now += 3.0
        return free


@pytest.fixture
def card(monkeypatch):
    for name, v in (("HEIGHT_SAY_S", 0.0), ("GROW_MIN_LEVELS", 1), ("GROW_QUIET_S", 0.0), ("_beside_a_pass_mib", lambda: 0.0)):
        monkeypatch.setattr(LR, name, v)
    monkeypatch.setattr(R, "no_second_try_mib", lambda: 56.0)
    monkeypatch.setattr(R, "_begun_with", lambda: 316.0)
    monkeypatch.setenv(LR.HEIGHT_STAND_ENV, "0")
    monkeypatch.setenv(LR.GROW_ASYNC_ENV, "0")
    monkeypatch.delenv(LR.REST_ENV, raising=False)
    was = LR._INSTALLED["lend"]
    R.reset_for_tests()
    yield lambda post: Card(monkeypatch, post)
    LR._INSTALLED["lend"] = was
    R.reset_for_tests()


def test_the_decode_has_as_many_experts_and_the_wide_pass_its_room(start, card, monkeypatch):
    small, large, need = 4200, start(prompt=12288, asked=4200), float(start(prompt=12288))
    a, b = card(small), None
    with_small = a.decode(6.0)
    fits_small = a.prompt(need) - need
    b = card(large)
    with_large = b.decode(6.0)
    assert b.own < a.own - 1000.0                                                               # the plan gives the experts less of their own ..
    assert abs(with_large - with_small) < LEVEL and with_large > OWN + 3000.0                    # .. and the decode as many as before, to a level
    assert b.free() < 56.0 + LEVEL and b.low >= 56.0                                             # nothing left lying: another level would not fit
    free = b.prompt(need)
    assert b.z.lent_levels() == 0 and b.said == "back_done" and not b.z.stats["back_defects"]
    assert free - need >= 1024.0 > fits_small                                                    # home before the pass begins, and it fits above the plan line, which it does not beside the small post
    b.pool = need                                                                               # the pass runs: nobody grows into it
    b.now += 1.0
    LR.tick(b, prefill_waits=False, need_mib=None, seats=0)
    assert b.z.lent_levels() == 0
    b.pool = 0.0
    assert b.decode(8.0) == pytest.approx(with_large, abs=1.0) and b.low >= 56.0                 # and the next decode has them again
    assert b.prompt(need) == pytest.approx(free, abs=1.0)
