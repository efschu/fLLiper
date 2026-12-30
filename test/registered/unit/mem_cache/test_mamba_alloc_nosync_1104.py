# SPDX-License-Identifier: Apache-2.0
"""formhp-a0-allocsync-1104 (review 3b, live finding 230bo): the Form B host writes the Mamba slot
ledger without a host->device scalar copy.

``MambaSlotAllocator.free`` / ``_do_alloc`` update ``slot_used`` either with ``slot_used[idx] = <scalar>`` (an
``index_put_`` PyTorch completes with ``cudaStreamSynchronize`` on the CURRENT stream -- behind the walk's own
MAMBA-SNAPSHOT-FENCE chain that is the whole copy queue: ``FORMHP-PFGAP pass=353 sched_ms=8110.9 prep_ms=7993.4``,
py-spy 230bo) or with ``index_fill_`` (device scalar, no H2D). Both write the same bits into the same ledger.
Form B sets neither ``FLLIPER_PDFLIP_P_NOSYNC`` nor ``FLLIPER_PDFLIP_D_CACHE_NOSYNC``, so ``cache_path_nosync_on``
alone left it in the blocking half. FORMHP-ALLOC-NOSYNC (default ON) opens the existing branch for THIS allocator
only -- the mapping write, the #924D note, the row check and ``move_indices`` stay on their groups' switches.
CPU only."""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt.mem_cache.allocator.mamba import (  # noqa: E402
    ALLOC_NOSYNC_ENV,
    MambaSlotAllocator,
    alloc_nosync_on,
)
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

#: the group switches that must stay OUT of this allocator verdict's baseline
GROUP_VARS = ("FLLIPER_PDFLIP_P_NOSYNC", "FLLIPER_PDFLIP_D_CACHE_NOSYNC")


def _clean_env(monkeypatch):
    monkeypatch.delenv(ALLOC_NOSYNC_ENV, raising=False)
    for k in GROUP_VARS:
        monkeypatch.delenv(k, raising=False)


class _LedgerSpy:
    """Proxy around ``slot_used``: records WHICH write style reached the ledger (the scalar ``index_put_``
    behind ``cudaStreamSynchronize``, or ``index_fill_``) and any ``item()`` read on the ledger itself."""

    def __init__(self, t):
        object.__setattr__(self, "t", t)
        object.__setattr__(self, "calls", [])

    def index_fill_(self, dim, index, value):
        self.calls.append(("index_fill_", bool(value)))
        return self.t.index_fill_(dim, index, value)

    def __setitem__(self, index, value):
        self.calls.append(("setitem", bool(value)))
        self.t[index] = value

    def item(self):
        self.calls.append(("item", None))
        return self.t.item()

    def __getitem__(self, index):
        return self.t[index]

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "t"), name)


def _spyed(size=6):
    a = MambaSlotAllocator(size=size, device="cpu")
    a.slot_used = _LedgerSpy(a.slot_used)
    return a


def test_the_switch_is_registered_default_on_and_off_by_0(monkeypatch):
    from flliper.srt.environ import envs

    _clean_env(monkeypatch)
    assert envs.FLLIPER_FORMHP_ALLOC_NOSYNC.get() is True
    assert alloc_nosync_on() is True
    monkeypatch.setenv(ALLOC_NOSYNC_ENV, "0")
    assert envs.FLLIPER_FORMHP_ALLOC_NOSYNC.get() is False
    assert alloc_nosync_on() is False


def test_the_default_form_b_path_writes_the_ledger_with_index_fill_only(monkeypatch):
    _clean_env(monkeypatch)
    a = _spyed()
    taken = a.alloc(3)
    spy = a.slot_used
    # the alloc write went through the device-scalar branch, not the scalar H2D
    assert spy.calls == [("index_fill_", True)]
    assert spy.t[taken].tolist() == [True, True, True]
    a.free(taken)
    assert spy.calls == [("index_fill_", True), ("index_fill_", False)]
    # no scalar ``__setitem__`` and no ``item()`` ever reached the ledger on this path
    assert all(kind == "index_fill_" for kind, _v in spy.calls)
    assert spy.t[taken].tolist() == [False, False, False]


def test_the_old_blocking_write_is_still_selectable_by_0(monkeypatch):
    _clean_env(monkeypatch)
    monkeypatch.setenv(ALLOC_NOSYNC_ENV, "0")
    a = _spyed()
    taken = a.alloc(3)
    spy = a.slot_used
    assert spy.calls == [("setitem", True)]
    assert spy.t[taken].tolist() == [True, True, True]


def _drive(env_value, monkeypatch):
    """One identical op sequence under one switch state; returns the whole observable state."""
    _clean_env(monkeypatch)
    if env_value is not None:
        monkeypatch.setenv(ALLOC_NOSYNC_ENV, env_value)
    a = MambaSlotAllocator(size=6, device="cpu")
    t1 = a.alloc(2)
    t2 = a.alloc(2)
    a.free(t1)
    t3 = a.alloc(3)
    a.free(t2)
    return (a.slot_used.tolist(), sorted(a.free_slots.tolist()),
            sorted(t1.tolist()), sorted(t2.tolist()), sorted(t3.tolist()),
            a.available_size())


def test_both_branches_leave_the_same_ledger_and_the_same_free_list(monkeypatch):
    off = _drive("0", monkeypatch)
    on = _drive(None, monkeypatch)
    assert on == off
