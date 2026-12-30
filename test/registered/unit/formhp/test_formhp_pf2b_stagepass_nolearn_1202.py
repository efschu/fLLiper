# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-stagepass-nolearn-1202 (475): the 5090's block of a PF2b stage pass teaches today's prefill price nothing.

Device (Z1E96 5e9f29858e, 02.12.), the first long request of a boot: the episode's last stage pass (245 760 rows, peak 6800 MiB) became
the chunk fit's sample -- "CHUNK-FIT rows=16384 cap=16384 need=427 MiB ... source=measured 6800 MiB at 245760 rows". A second request (9610 tokens,
an image) had waited at the episode's gate and was seated with the episode's 47-row tail: "rest for the sum: 9657 rows", "batch_reqs=2". The
hand-back kept the pending pass's price in front of the give-back -- 427 MiB: "host expert slots give 286 MiB (was 12552)" -- and the forward ran
into "torch.OutOfMemoryError ... Tried to allocate 190.00 MiB ... 102.56 MiB is free"; the scheduler's exception took every rank down.

Kept out: the sample, the floor (a pass of R rows that ran in a room X lets every later pass <= R rows run at X), the demand hull and the per-row
demand. Mutants: the switch off (the device's 427 MiB), each of the three learned alone. CPU only (the harness of test_formhp_paketr_1103).
Fremdprojekte: none -- the rule is the one the virtual windows have since formhp-layerpf2-1031."""
import inspect
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

import test_formhp_paketr_1103 as PR  # noqa: E402
from flliper.srt import formhp_chunk_fit as cf  # noqa: E402

MIB = 1 << 20
card = PR.card                          # the fake allocator + the price stand-ins of package R
STAGE_ROWS, STAGE_MIB = 245760, 6800    # "#new-token: 245760", "measured 6800 MiB at 245760 rows"
SMALL_ROWS, SMALL_MIB = 4096, 2500      # an ordinary pass of today's path in front of the episode
NEXT_ROWS = 9664                        # "pass_start ... rows=9664": the waiting request + the episode's tail


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(cf.STAGE_PASS_NO_LEARN_ENV, raising=False)
    cf.STAGE_PASS_STATS.update(kept_out=0)
    yield


def boot_then_episode(monkeypatch, stage_now=True):
    """An ordinary pass, then a pass decided while a layer-bound episode is READY (the 5090's block of the stage pass). -> the fit."""
    fit = cf.ChunkFit(16384, 64)
    monkeypatch.setattr(cf, "_stage_pass_now", lambda: False)
    PR._one_pass(fit, 12000, 13000, 12000, SMALL_ROWS, SMALL_MIB, SMALL_MIB, ct=1)
    assert fit.sample == (SMALL_ROWS, SMALL_MIB * MIB), fit.sample
    monkeypatch.setattr(cf, "_stage_pass_now", lambda: bool(stage_now))
    PR._set(12000, 13000, 12000)
    PR._Alloc.cuda.peak_alloc, PR._Alloc.cuda.peak_res = PR._Alloc.cuda.alloc, PR._Alloc.cuda.reserved
    fit.decide(forward_ct=3)                                  # the decision of the stage pass
    PR._touch(12000 + STAGE_MIB, 13000 + STAGE_MIB)
    fit.note_forward(4, STAGE_ROWS)
    PR._set(12000, 13000 + STAGE_MIB, 12000 - STAGE_MIB)
    monkeypatch.setattr(cf, "_stage_pass_now", lambda: False)  # the episode ended before the next decision ("the episode ends before that pass is planned")
    fit.decide(forward_ct=4)                                  # ... which collects the stage pass
    return fit


def price(fit, rows=NEXT_ROWS):
    return int(cf.effective_need_bytes(int(rows), fit.sample, mib_per_row=fit.demand_mib_per_row, fit=fit.demand_fit()))


# ---- the device's case --------------------------------------------------------------------------------------------------------------------------------------
def check_the_pass_behind_the_episode_keeps_todays_price(monkeypatch):
    fit = boot_then_episode(monkeypatch)
    assert fit.sample == (SMALL_ROWS, SMALL_MIB * MIB), f"the stage pass became the sample: {fit.sample}"
    assert cf.STAGE_PASS_STATS["kept_out"] == 1
    need = price(fit)
    assert need >= SMALL_MIB * MIB, f"a {NEXT_ROWS}-row pass priced {need // MIB} MiB, below the {SMALL_MIB} MiB a {SMALL_ROWS}-row pass took"


def test_475_a_stage_pass_does_not_become_the_sample(card, monkeypatch):
    check_the_pass_behind_the_episode_keeps_todays_price(monkeypatch)


def test_mutant_475_the_switch_off_is_the_price_of_the_device(card, monkeypatch):
    monkeypatch.setenv(cf.STAGE_PASS_NO_LEARN_ENV, "0")
    fit = boot_then_episode(monkeypatch)
    assert fit.sample == (STAGE_ROWS, STAGE_MIB * MIB)                                           # "measured 6800 MiB at 245760 rows"
    assert cf.STAGE_PASS_STATS["kept_out"] == 0
    with pytest.raises(AssertionError):
        check_the_pass_behind_the_episode_keeps_todays_price(monkeypatch)


def test_475_an_ordinary_pass_is_learned_as_before(card, monkeypatch):
    fit = first_stage_pass(monkeypatch, ready_at_collect=False, rows=12288)                      # within the scheduler's chunk, no episode READY: a pass of today's path
    assert fit.sample == (12288, STAGE_MIB * MIB) and cf.STAGE_PASS_STATS["kept_out"] == 0


# ---- the floor and the demand ---------------------------------------------------------------------------------------------------------------------------------
def test_475_the_floor_and_the_demand_do_not_learn_it_either(card, monkeypatch):
    fit = cf.ChunkFit(16384, 64)
    monkeypatch.setattr(cf, "_stage_pass_now", lambda: False)
    PR._one_pass(fit, 12000, 13000, 12000, SMALL_ROWS, SMALL_MIB, SMALL_MIB, ct=1)
    good0, pts0, per_row0 = fit._good, list(fit.demand_points), fit.demand_mib_per_row
    fit2 = boot_then_episode(monkeypatch)
    assert fit2._good == good0, (fit2._good, good0)
    assert list(fit2.demand_points) == pts0 and fit2.demand_mib_per_row == per_row0


def test_475_the_three_places_of_the_collect_carry_the_guard():
    src = inspect.getsource(cf.ChunkFit._collect)
    assert 'stage = bool(self.__dict__.pop("_last_stage", False))' in src
    assert "if not stage and rows <= int(_decided)" in src                                       # the floor
    assert "if grow > 0 and not stage:" in src                                                   # the demand hull and the per-row demand
    assert "if peak > 0 and not stage and self.need_mem is not None:" in src                     # what the last passes needed (FORMHP-CHUNK-NEED) ...
    assert "if learned if learned is not None else (peak > 0 and not stage and (" in src         # ... and the sample without it
    assert "self._last_stage = stage_pass_no_learn_on() and _stage_pass_now()" in inspect.getsource(cf.ChunkFit._open_measure)
    assert "self._open_measure(torch, rows, forward_ct)" in inspect.getsource(cf.ChunkFit.decide)


@pytest.mark.parametrize("gone", ["if not stage and rows <= int(_decided)", "if grow > 0 and not stage:", "if peak > 0 and not stage and self.need_mem is not None:",
                                  "else (peak > 0 and not stage and ("])
def test_mutant_475_each_guard_alone_missing_is_seen(gone):
    src = inspect.getsource(cf.ChunkFit._collect)
    assert src.count(gone) == 1, f"the guard {gone!r} stands exactly once"


# ---- the predicate -----------------------------------------------------------------------------------------------------------------------------------------------
def test_475_ready_means_the_host_room_of_a_layer_bound_episode_is_live(monkeypatch):
    from flliper.srt import formhp_pf2b_hostroom as HR

    monkeypatch.setattr(HR, "live_width", lambda: 0)
    assert cf._stage_pass_now() is False
    monkeypatch.setattr(HR, "live_width", lambda: 2048)
    assert cf._stage_pass_now() is True
    monkeypatch.setattr(HR, "live_width", lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    assert cf._stage_pass_now() is False                                                         # never raises
    assert cf.stage_pass_no_learn_on() is True
    monkeypatch.setenv(cf.STAGE_PASS_NO_LEARN_ENV, "0")
    assert cf.stage_pass_no_learn_on() is False


# ---- (476) the episode's FIRST stage pass is decided before the episode is READY ---------------------------------------------------------------------------
# Z1E97 (40dc1758c2 = (475)) 02.12.: "... source=measured 6844 MiB at 245760 rows" 39 s before the first "kept out" line, then
# "... rest for the sum: 7054 rows", "host expert slots give 166 MiB (was 12588)", " VRAMLEDGER OOM ... tried 84 MiB with 3 MiB free".
def first_stage_pass(monkeypatch, ready_at_collect, rows=STAGE_ROWS):
    fit = cf.ChunkFit(16384, 64)
    monkeypatch.setattr(cf, "_stage_pass_now", lambda: False)
    PR._one_pass(fit, 12000, 13000, 12000, SMALL_ROWS, SMALL_MIB, SMALL_MIB, ct=1)
    PR._set(12000, 13000, 12000)
    PR._Alloc.cuda.peak_alloc, PR._Alloc.cuda.peak_res = PR._Alloc.cuda.alloc, PR._Alloc.cuda.reserved
    fit.decide(forward_ct=3)                                  # decided BEFORE the episode is READY: no mark at the decision
    PR._touch(12000 + STAGE_MIB, 13000 + STAGE_MIB)
    fit.note_forward(4, rows)                                 # ... and it runs as the episode's first stage pass
    PR._set(12000, 13000 + STAGE_MIB, 12000 - STAGE_MIB)
    monkeypatch.setattr(cf, "_stage_pass_now", lambda: bool(ready_at_collect))
    fit.decide(forward_ct=4)                                  # the decision of the second stage pass collects it
    return fit


def check_the_first_stage_pass_is_kept_out(monkeypatch, ready_at_collect, rows):
    fit = first_stage_pass(monkeypatch, ready_at_collect, rows)
    assert fit.sample == (SMALL_ROWS, SMALL_MIB * MIB), f"the first stage pass became the sample: {fit.sample}"
    assert cf.STAGE_PASS_STATS["kept_out"] == 1


def test_476_the_first_stage_pass_is_known_by_its_width(card, monkeypatch):
    check_the_first_stage_pass_is_kept_out(monkeypatch, ready_at_collect=False, rows=STAGE_ROWS)       # wider than the fit's cap: no pass of today's path


def test_476_the_first_stage_pass_is_known_by_the_episode_at_its_collect(card, monkeypatch):
    check_the_first_stage_pass_is_kept_out(monkeypatch, ready_at_collect=True, rows=12288)              # a narrow one, collected while the episode is READY


def test_mutant_476_the_decisions_mark_alone_is_the_crash_of_z1e97(card, monkeypatch):
    real = cf.ChunkFit._collect
    monkeypatch.setattr(cf.ChunkFit, "cap_max", 1 << 40, raising=False)                               # "no pass is too wide" ...
    monkeypatch.setattr(cf, "_stage_pass_now", lambda: False)
    fit = cf.ChunkFit(16384, 64)
    fit.cap_max = 1 << 40
    PR._one_pass(fit, 12000, 13000, 12000, SMALL_ROWS, SMALL_MIB, SMALL_MIB, ct=1)
    PR._one_pass(fit, 12000, 13000, 12000, STAGE_ROWS, STAGE_MIB, STAGE_MIB, ct=3)                     # ... and nothing READY: only the decision's mark is left
    assert fit.sample == (STAGE_ROWS, STAGE_MIB * MIB), fit.sample                                     # "source=measured 6844 MiB at 245760 rows"
    assert real is cf.ChunkFit._collect
    src = inspect.getsource(cf.ChunkFit._collect)
    assert 'int(rows) > int(getattr(self, "cap_max", self.cap)) or _stage_pass_now()' in src


def test_476_the_width_bound_is_the_schedulers_chunk_not_the_lowered_cap(card, monkeypatch):
    fit = cf.ChunkFit(16384, 64)
    fit.cap = 2880                                                                                    # the plan's anchor, before the boot's first sample
    assert fit.cap_max == 16384
    monkeypatch.setattr(cf, "_stage_pass_now", lambda: False)
    PR._one_pass(fit, 12000, 13000, 12000, 12288, SMALL_MIB, SMALL_MIB, ct=1)                          # wider than the lowered cap, within the chunk: learned
    assert fit.sample is not None and fit.sample[0] == 12288 and cf.STAGE_PASS_STATS["kept_out"] == 0
