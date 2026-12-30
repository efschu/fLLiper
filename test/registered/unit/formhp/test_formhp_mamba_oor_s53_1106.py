# SPDX-License-Identifier: Apache-2.0
"""§53 (230dy: gpucore.800 -- index_elementwise_kernel<index_fill_kernel_impl<OpaqueType<1>>>, grid (1,1,1), ONE thread, "Assertion
failed"; the host died in process_batch_result_prefill -> donate_mamba_ping_pong_slot): ``MambaSlotAllocator.free`` appended out-of-ledger ids to
the free list ("the free list itself is unchanged"), the next draw handed one out and the ledger's index_fill_ asserted on the card.
Now: such an id is named (first id + caller), counted (free_oor / alloc_masked) and purged from the free list once the side check answered; a
drawn bad id never reaches the ledger fill. CPU allocator here (the answer is read at once)."""

import logging

import pytest
import torch

from flliper.srt.mem_cache.allocator import mamba as M


@pytest.fixture
def alloc(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_ALLOC_NOSYNC", "1")
    return M.MambaSlotAllocator(4, "cpu")


def test_an_id_past_the_ledger_never_comes_back_out_of_the_free_list(alloc, caplog):
    caplog.set_level(logging.WARNING)
    got = alloc.alloc(4)
    assert sorted(int(v) for v in got) == [1, 2, 3, 4]
    alloc.free(torch.tensor([5]))                                     # id = size + 1 (the mutant of the review)
    alloc.free(got[:2])
    again = alloc.alloc(2)                                            # before §53: the draw could hand out 5 -> index_fill_ out of bounds
    assert sorted(int(v) for v in again) == sorted(int(v) for v in got[:2])
    st = alloc._oor_stats
    assert st["free_oor"] == 1 and st["purged"] == 1 and st["alloc_masked"] == 0
    assert "FORMHP-MAMBA-SLOT-OOR FIRST free" in caplog.text and "test_formhp_mamba_oor_s53_1106.py" in caplog.text
    assert alloc.slot_used[0].item() is False


def test_negative_and_far_ids_are_out_of_range_too(alloc):
    alloc.alloc(4)
    alloc.free(torch.tensor([-1, 70]))                                # -1 would WRAP onto the last ledger row; 70 asserts
    assert alloc._oor_stats["free_oor"] == 2 and alloc.free_slots.numel() == 0


def test_a_drawn_bad_id_goes_to_the_dummy_row_not_the_ledger(alloc, caplog):
    caplog.set_level(logging.WARNING)
    alloc.free_slots = torch.tensor([9, 1, 2, 3, 4])                  # a bad id already on the list (no purge has run)
    got = alloc.alloc(1)
    assert int(got[0]) == 9                                           # handed out as before -- but the ledger fill did not assert
    assert alloc.slot_used[0].item() is False and alloc._oor_stats["alloc_masked"] == 1
    line = alloc._oor_line(force=True)
    assert line.startswith("FORMHP-MAMBA-SLOT-OOR free_oor=0 alloc_masked=1 purged=0 purge_throttled=0 first=alloc ids=[9]")


def test_clean_frees_and_draws_count_nothing(alloc):
    got = alloc.alloc(3)
    alloc.free(got)
    alloc.alloc(2)
    assert "_oor_stats" not in alloc.__dict__


# -- review s51-s54 M2 / M3 ---------------------------------------------------------------------------------------------------------------
def test_m2_the_free_list_purge_is_throttled_and_counted(alloc):
    alloc.alloc(4)
    alloc.free(torch.tensor([5]))                                     # the first purge runs at once
    assert alloc._oor_stats["purged"] == 1 and alloc._oor_stats.get("purge_throttled", 0) == 0
    alloc.free(torch.tensor([6]))                                     # within OOR_PURGE_MIN_S: the purge waits, counted once
    assert alloc._oor_stats["free_oor"] == 2 and alloc._oor_stats["purge_throttled"] == 1
    assert 6 in [int(v) for v in alloc.free_slots]                    # still on the list until the purge is due (the draw masks it: alloc_masked)
    alloc._drain_oor()
    assert alloc._oor_stats["purge_throttled"] == 1                   # later calls do not count the same request again
    alloc._purge_t -= alloc.OOR_PURGE_MIN_S + 1.0                     # the interval passed
    alloc._drain_oor()
    assert 6 not in [int(v) for v in alloc.free_slots] and alloc._oor_stats["purged"] >= 2
    assert "purge_throttled=1" in alloc._oor_line(force=True)


def test_m2_the_unthrottled_mutant_goes_red(alloc, monkeypatch):
    monkeypatch.setattr(M.MambaSlotAllocator, "OOR_PURGE_MIN_S", 0.0)
    with pytest.raises((AssertionError, KeyError)):
        test_m2_the_free_list_purge_is_throttled_and_counted(alloc)


def test_m3_the_caller_site_is_built_only_for_a_hit_and_names_the_releaser(alloc, caplog):
    caplog.set_level(logging.WARNING)
    got = alloc.alloc(2)
    alloc.free(got)                                                   # clean: no string was ever built for it (the pending entries carry raw frames)
    assert "_oor_stats" not in alloc.__dict__
    alloc.free(torch.tensor([99]))
    assert "test_formhp_mamba_oor_s53_1106.py" in alloc._oor_stats["first_site"] and "test_m3_the_caller_site" in alloc._oor_stats["first_site"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the pinned pool is the CUDA branch")
def test_m3_the_pinned_slots_are_pooled():
    a = M.MambaSlotAllocator(8, "cuda")
    s1 = a._oor_slot(4, torch.int64)
    a._oor_release(s1)
    assert a._oor_slot(3, torch.int64) is s1                          # reused, not allocated again
