# SPDX-License-Identifier: Apache-2.0
"""The 5090 as a sum for tests of the whole width decision: the real width search, room decision, household and ceiling over a card whose bytes are counted (the harness of the Qwen's line, its
test_formhp_soft_line_1224.py; here for a line without that file and its rules)."""
from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest
import torch

import test_formhp_kv_elastic_1026 as KT
from flliper.srt import formhp_chunk_fit as CF
from flliper.srt import formhp_kv_elastic as KE
from flliper.srt import formhp_pdconc as PDC
from flliper.srt import formhp_pfpool as PP
from flliper.srt import formhp_plan as FP
from flliper.srt import formhp_vram_haus as VH
from flliper.srt.pdflip import d_seat_vram as V

MIB, LV, PLAN, TOP = 1 << 20, 126, 101, 160                       # MiB a level (two layers of 63), the plan's levels, the virtual rows' end
SLOT = 766                                                        # MiB: what the first row of every layer maps -- the step the household lends in


def price(rows):
    """The planner's price of the start: 473 MiB for 88 rows, 735 for 716, 1 044 for 1 024 (the item); up to 64 rows run in the decode's window."""
    return 84.0 if int(rows) <= 64 else 420.0 + 0.61 * int(rows)


class Card:
    """The 5090 as a sum: what stands beside the experts' rows, the rows, the pass that runs."""

    def __init__(self, levels, at_planning):
        self.level = levels
        self.beside = 0.0
        self.beside = self.free() - at_planning                   # everything else, booked or taken

    def free(self):
        return 32111.0 - self.level * LV - self.beside


class Arena(KE.ArenaRows):
    def mapped(self, k):
        return SLOT * MIB if int(k) == 1 else super().mapped(k)


class Elastic:
    """The arena's arithmetic, the loan and the ceiling are the real ones; pages move at once."""

    for _name in ("k_for", "k_at", "keep_lent", "level_mib", "room_rows_mib"):
        if hasattr(KE.HostKvElastic, _name):                       # (a line has the ones its rules ask for)
            locals()[_name] = getattr(KE.HostKvElastic, _name)
    del _name

    def __init__(self, card):
        g = 2 * MIB
        self.arena = Arena([KE._RowTensor(l, "w13", 0x10000000000 * (l + 1), V.RowTensorGeom(f"L{l}.w13", PLAN, TOP, LV // 2 * MIB, TOP * LV // 2 * MIB), True) for l in range(2)], PLAN, g, KT.FakeSpans())
        self.card, self.transient, self.kv, self.gdn, self.tokens, self.boot_tokens, self._k_cache = card, 0, None, None, 0, 0, {}
        self.surplus = {"shrinks": 0, "given_mib": 0.0, "grows": 0, "grown_mib": 0.0, "refused": 0}
        self.room_owed, self.room_wait, self._handback, self.loans, self.away = False, None, None, [], 0
        self.arena.set_k_cap(card.level)
        self.k = card.level
        self.arena.rows_on = card.level

    def refresh_ladder(self):
        pass

    def mapup_busy(self):
        return None

    def levels_without_a_place(self):
        return 0

    def ceiling_room_mib(self):
        return (self.arena.k_max - self.arena.k_cap) * LV

    def _stand(self):
        self.k = self.card.level = self.arena.rows_on = self.k_for(self.tokens)

    def set_transient(self, n):
        if int(n) > self.transient:
            self.loans.append(int(n) // MIB)
        self.transient = int(n)
        self._stand()
        return types.SimpleNamespace(ms=0.0, note="")

    def give_back_fit(self, want, budget):
        return int(want) if budget >= self.transient - int(want) else self.transient

    def grow_ceiling(self, mib):
        n = min(int(mib // LV), self.arena.k_max - self.arena.k_cap)
        if n <= 0:
            return 0.0, "under one level"
        self.arena.set_k_cap(self.arena.k_cap + n)
        self._k_cache.clear()
        self._stand()
        return float(n * LV), f"+{n}"

    def shrink_ceiling(self, mib):
        n = min(int(-(-mib // LV)), self.arena.k_cap - PLAN)
        self.arena.set_k_cap(self.arena.k_cap - n)
        self._k_cache.clear()
        self._stand()
        return float(n * LV), f"-{n}"


class Like(types.ModuleType):
    """A module with some names of our own; every other one is the real module's (what the planner loads on its way loads as ever)."""

    def __init__(self, real, **own):
        super().__init__(real.__name__)
        self.__dict__.update(own, _real=real)

    def __getattr__(self, name):
        return getattr(self.__dict__["_real"], name)


class World:
    def __init__(self, monkeypatch, levels, at_planning, price_of=price, cache=0.0):
        """``cache`` = what of the bytes at the planning torch holds (a pass takes them, the driver does not count them as free)."""
        self.card, self.price_of, self.cache = Card(levels, at_planning - cache), price_of, cache
        self.ex = Elastic(self.card)
        cuda = Like(torch.cuda, is_available=lambda: True, synchronize=lambda *a: None, empty_cache=lambda: None, mem_get_info=lambda *a, **k: (int(self.card.free() * MIB), 32111 * MIB),
                    memory_reserved=lambda *a, **k: int(cache * MIB), memory_allocated=lambda *a, **k: 0, max_memory_allocated=lambda *a, **k: 0, max_memory_reserved=lambda *a, **k: 0,
                    reset_peak_memory_stats=lambda *a, **k: None, memory_stats=lambda *a, **k: {}, memory_snapshot=lambda *a, **k: [], current_device=lambda: 0,
                    current_stream=lambda *a: types.SimpleNamespace(cuda_stream=0))
        monkeypatch.setitem(sys.modules, "torch", Like(torch, cuda=cuda))
        VH.reset_for_tests()
        VH.arm(0, 32607.0, plan_line_mib=1024.0, hard_floor_mib=400.0)
        VH.BOSS.surplus_exec = self.ex
        monkeypatch.setattr(KE, "installed", lambda: self.ex)
        for name, value in dict(_effective_raw=lambda r, *a, **k: int(price_of(r) * MIB), _kv_staging=lambda r: 0, _pool_credit=lambda r: 0, fill_transient_bytes=lambda: 0, side_transient_bytes=lambda: (0, 0),
                                user_reserve_bytes=lambda: 0, lend_keep_oom_step_mib=lambda: 0, cache_trim_line_bytes=lambda: 0, graph_private_free_bytes=lambda: 0, _host_general_cache=lambda: 0,
                                room_min_saved_chunks=lambda: 1,                          # (measured at the device: one pass by itself costs more than a loan)
                                resident_cache_free_bytes=lambda *a, **k: 0, _drvroom_line_bytes=lambda: 400 * MIB, room_linger_s=lambda: 0.0, _segments_snapshot=lambda: ([], "fast"),
                                handback_keep_bytes=lambda gc: (400 * MIB, 400 * MIB, 0)).items():
            monkeypatch.setattr(CF, name, value, raising=False)                           # (a rule this line does not have)
        for name in ("tier_transient_excess_bytes", "cold_group_batch_bytes"):
            monkeypatch.setattr(FP, name, lambda rows: 0, raising=False)                                 # (terms of the plan's price: they import what a card would have loaded, again and again)
        monkeypatch.setattr(CF, "need_bytes", lambda r, *a, **k: int(price_of(r) * MIB))
        monkeypatch.setattr(CF.PW, "open_watch", lambda *a, **k: None, raising=False)
        monkeypatch.setattr(PDC, "room_cap_bytes", lambda *a, **k: None)
        monkeypatch.setattr(PP, "on", lambda: False)
        monkeypatch.setattr(PP, "pinned_general_bytes", lambda *a, **k: 0)
        self.fit = CF.ChunkFit(16384, 64)
        self.fit.sample = (14784, int(price_of(14784) * MIB))
        CF._ACTIVE_FIT[:] = [self.fit]
        self.lowest, self.n = 1e9, 0

    def ask(self, *rows):
        """One question (or several at once) as ``chunk_fit_width`` takes them: width, room, the width again where a loan came, the pass, everything back, the household's event. -> (widths, MiB lent in front)"""
        f, rest, widths, before = self.fit, list(rows), [], len(self.ex.loans)
        while rest:
            self.n += 1
            whole = sum(-(-r // 64) * 64 for r in rest)
            f.pass_rest = whole if len(rest) > 1 else rest[0]
            w = f.decide(self.n, first_rem=rest[0], more_waiting=len(rest) > 1)
            f.room(w, f.pass_rest, decode_live=False, long_queued=False, first_rem=rest[0])
            if f.last_room_grow:
                w = f.decide(self.n, first_rem=rest[0], more_waiting=len(rest) > 1)
            widths.append(w)
            left, took = w, 0
            while rest and left > 0:
                n = min(rest[0], left)
                rest[0] -= n
                left -= -(-n // 64) * 64
                took += n
                if rest[0] == 0:
                    rest.pop(0)
            self.lowest = min(self.lowest, self.card.free() + self.cache - self.price_of(took))
            f._pend = None
        f.room(f.cap, 0, decode_live=False, long_queued=False)
        if len(self.ex.loans) > before:
            VH.BOSS.surplus_event("handback-closed")
        assert self.ex.transient == 0 and self.lowest >= 400.0 - 1e-6                    # whatever is asked: the loan is back, the pass stayed over the hard line
        return widths, self.ex.loans[before:]


@pytest.fixture(autouse=True)
def _as_the_operation(monkeypatch):
    for k in ("FLLIPER_FORMHP_CHUNK_PLAN_LINE_MIB", "FLLIPER_FORMHP_LEND_KEEP_OOM_STEP_MIB"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_REFILL_HARD_LINE", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER", "0")
    yield
    CF._ACTIVE_FIT[:] = []
    VH.reset_for_tests()
