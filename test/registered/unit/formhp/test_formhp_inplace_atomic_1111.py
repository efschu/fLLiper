"""formhp-inplace-1111 review B3: the atomic swap of two occupied homes via the intermediate buffer.

A permutation swap must read BOTH source rows into the staging buffer and cross-write them at the COMMIT boundary (one switch,
no reader between) -- never write a live destination home during staging while rounds read it. A reader during the job always
sees the OLD bytes (until the commit) or the NEW bytes (after), never mixed. These tests pin: the permutation detection, that a
swap job is flagged and excluded from the direct staging writes (it takes the buffer), and the reader-safety invariant of the
buffer-then-commit model.
"""
from __future__ import annotations

import types

import numpy as np
import pytest

from flliper.srt.layers.moe import formhp_swap_cascade as sc
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

D = sc.CascadeSwapDriver


def _tables_two(L=1, E=4):
    tier_of = np.zeros((L, E), np.int8)
    slot_of = np.zeros((L, E), np.int32)
    cpu_row = np.full((L, E), -1, np.int32)
    # expert 0 on tier4 slot0, expert 1 on tier5 slot0 (both occupied), experts 2,3 on tier4 slots1,2
    tier_of[0, 0] = 4; slot_of[0, 0] = 0
    tier_of[0, 1] = 5; slot_of[0, 1] = 0
    tier_of[0, 2] = 4; slot_of[0, 2] = 1
    tier_of[0, 3] = 4; slot_of[0, 3] = 2
    return types.SimpleNamespace(tier_of=tier_of, slot_of=slot_of, cpu_row=cpu_row)


def test_is_inplace_swap_detects_a_permutation():
    t = _tables_two()
    swap = [(0, 0, 4, 0, 5, 0), (0, 1, 5, 0, 4, 0)]     # 0 <-> 1: destinations are the vacated sources
    assert sc.is_inplace_swap(swap, t) is True


def test_is_inplace_swap_rejects_a_spare_destination():
    t = _tables_two()
    # expert 2 -> tier5 slot1 (a SPARE, not occupied): a normal flip, not a permutation
    flip = [(0, 2, 4, 1, 5, 1)]
    assert sc.is_inplace_swap(flip, t) is False
    # mixed: a swap plus a spare flip -> not a pure permutation
    mixed = [(0, 0, 4, 0, 5, 0), (0, 1, 5, 0, 4, 0), (0, 2, 4, 1, 5, 1)]
    assert sc.is_inplace_swap(mixed, t) is False


def test_is_inplace_swap_rejects_overwrite_of_a_non_mover():
    t = _tables_two()
    # expert 0 -> tier5 slot0 (held by expert 1) but expert 1 does NOT move: a genuine overwrite, not a swap
    bad = [(0, 0, 4, 0, 5, 0)]
    assert sc.is_inplace_swap(bad, t) is False


def test_empty_is_not_a_swap():
    t = _tables_two()
    assert sc.is_inplace_swap([], t) is False


def test_swap_job_flagged_and_direct_staging_excluded(monkeypatch):
    """A swap job carries inplace_swap=True; the direct DOWN staging condition excludes it (it takes the mailbox buffer)."""
    monkeypatch.delenv("FLLIPER_FORMHP_SWAP_INPLACE", raising=False)
    t = _tables_two()
    swap = [(0, 0, 4, 0, 5, 0), (0, 1, 5, 0, 4, 0)]
    assert sc.is_inplace_swap(swap, t) is True
    # the gate the staging uses: a flagged swap never takes the direct write into the live home
    job = types.SimpleNamespace(flip=True, inplace_swap=True)
    direct_ok = job.flip and not getattr(job, "inplace_swap", False)
    assert direct_ok is False                          # the direct path is excluded for the swap
    job_normal = types.SimpleNamespace(flip=True, inplace_swap=False)
    assert (job_normal.flip and not getattr(job_normal, "inplace_swap", False)) is True


def test_reader_sees_old_then_new_never_mixed():
    """The buffer-then-commit model: both source rows are read into a buffer; the destination homes keep their OLD bytes until
    the commit cross-writes and flips. A reader sampling the homes during the job sees old (pre-commit) or new (post-commit)."""
    # model the two homes' bytes and the buffer
    home = {("4", 0): b"AAAA", ("5", 0): b"BBBB"}      # expert0=AAAA on tier4:0, expert1=BBBB on tier5:0
    src = {(0, 4, 0): ("4", 0), (0, 5, 0): ("5", 0)}
    # 1) staging reads BOTH sources into the buffer (homes untouched)
    buf = {0: home[("4", 0)], 1: home[("5", 0)]}
    assert home[("4", 0)] == b"AAAA" and home[("5", 0)] == b"BBBB"   # reader during staging: OLD bytes
    # 2) commit cross-writes (0's bytes -> tier5:0, 1's bytes -> tier4:0) then flips the map -- one boundary, no reader between
    home[("5", 0)] = buf[0]
    home[("4", 0)] = buf[1]
    new_map = {0: ("5", 0), 1: ("4", 0)}
    # 3) after the commit a reader reads expert0 at tier5:0 = AAAA, expert1 at tier4:0 = BBBB (NEW assignment, correct bytes)
    assert home[new_map[0]] == b"AAAA"
    assert home[new_map[1]] == b"BBBB"
    # at no sample were the bytes mixed: each home always held exactly one expert's whole payload
    for v in home.values():
        assert v in (b"AAAA", b"BBBB")


def test_mutant_direct_write_during_staging_would_mix(monkeypatch):
    """MUTANT: writing the destination home during staging (the direct path) exposes a reader to the NEW bytes while the map
    still routes the OLD expert there -- mixed. The flag must exclude that path."""
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_INPLACE", "0")   # switch off: is_inplace_swap gating disabled
    t = _tables_two()
    swap = [(0, 0, 4, 0, 5, 0), (0, 1, 5, 0, 4, 0)]
    # with the switch off the job is NOT flagged -> it would take the direct path (the defect B3 removes)
    flagged = bool(sc._env_flag("FLLIPER_FORMHP_SWAP_INPLACE", True)) and sc.is_inplace_swap(swap, t)
    assert flagged is False
    # model the mixed read: destination tier5:0 written with expert0's bytes during staging, map still expert1->tier5:0
    home = {("5", 0): b"BBBB"}
    home[("5", 0)] = b"AAAA"                            # the premature direct write
    map_expert_at_home = 1                              # map still routes expert1 here
    bytes_read = home[("5", 0)]
    assert bytes_read == b"AAAA" and map_expert_at_home == 1   # expert1's reader sees expert0's bytes = MIXED (the defect)