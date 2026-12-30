# SPDX-License-Identifier: Apache-2.0
"""formhp-pfsmall-1028: the cold split of a prefill window places the rows ONLY the host can read FIRST, then water-fills the rows
every card can read around them -- so the 3080s take the shared cold rows the host would otherwise stream on top of its own.

Finding (formb138 ``boot_..._c73a453d20_1028_092033.D.log``, 6 agents on 166k-223k contexts, 1-7k new tokens per turn): every
prefill chunk of 300-3500 rows costs ~1.1 s before its first token-dependent ms (fit over 141 rounds of formb137/138: wall ~=
1100 ms + 0.14 ms/row); the 3080s wait 79-95 % of it (FORMHP-PREFILLCLOCK rank=1/2 wait_ms) while the host streams 64-97 % of
the cold experts (``cold_host_pct``). Round 2, 1728 rows: ``cold_split=host:7936,peer1:428,peer2:413`` = 165 / 9 / 9
a window; PFBAL ``host=fixed_ms:59.8,per_expert_ms:0.1881 ... pred_ms:1552.7`` against ``peer1=fixed_ms:852.1,per_expert_ms:
0.1813 ... pred_ms:929.7`` -- the solve did NOT reach one level although no ring bound it (cap_bound=4 of 48).

Cause: a stream-all window's rows all cost the same, so ``waterfill`` (and the pfbw ``lpt_assign``) order them by ROW INDEX. The
KV elastic demotes host slots into RESERVE rows (``formhp_peer_cold.n_shared``: the trailing rows of a layer, host-only, not in
the 3080s' file); in the LANG load class the host's slots fell 160 -> 76-87 per layer, so ~78-87 of the ~189-198 live cold rows of
a window are reserve rows -- all at the END of the order. The greedy first filled the host with shared rows up to the 3080s'
level, then had to give it every reserve row on top: host ~178, each 3080 ~6 (model) against host 165 / 9 measured.

The fix: rows with fewer eligible cards go first (most constrained first, the standard order of greedy assignment with
eligibility), within that the old order. An unconstrained window is unchanged.

CPU only, one file, plain pytest, never -n.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))

from flliper.srt.layers.moe import formhp_peer_cold as PC
from flliper.srt.layers.moe import formhp_pfbal as PB
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

# formb138 round 2 (1728 rows), per window = the PFBAL round figures / 48
FIXED = [59.8 / 48, 852.1 / 48, 852.0 / 48]
PER = [0.1881, 0.1813, 0.1904]
N_SHARED, N_RESERVE = 105, 84  # live cold rows a window: in the 3080s' file, then the host-only reserve rows behind them
CAPS = [1 << 30, 64, 64]


def _rows():
    return list(range(N_SHARED + N_RESERVE))


def _elig(c, r):
    return c == PC.CARD_HOST or r < N_SHARED


def test_reserve_rows_first_brings_the_window_to_one_level():
    split, t = PB.waterfill(_rows(), FIXED, lambda c, r: PER[c], CAPS, eligible=_elig, probe=1)
    n = [len(split[c]) for c in range(3)]
    assert sum(n) == N_SHARED + N_RESERVE
    assert all(r in split[PC.CARD_HOST] for r in range(N_SHARED, N_SHARED + N_RESERVE))  # host-only rows stay home
    assert all(r < N_SHARED for c in (PC.CARD_P1, PC.CARD_P2) for r in split[c])
    # one level within one expert (the old order: host 33.6 ms against the 3080s' ~19 ms, host 178 / 3080s 6 rows)
    assert t[PC.CARD_HOST] <= max(t[PC.CARD_P1], t[PC.CARD_P2]) + max(PER) + 1e-9
    # the closed form over the flexible rows: the host starts at fixed + reserve x per, then one level L for all three
    f0 = [FIXED[0] + N_RESERVE * PER[0], FIXED[1], FIXED[2]]
    L = (N_SHARED + sum(f / p for f, p in zip(f0, PER))) / sum(1 / p for p in PER)
    for c in (PC.CARD_P1, PC.CARD_P2):
        assert abs(n[c] - (L - f0[c]) / PER[c]) <= 1.5
    assert n[PC.CARD_P1] >= 30 and n[PC.CARD_P2] >= 30 and n[PC.CARD_HOST] <= 130


def test_lpt_assign_reserve_rows_first():
    # the pfbw LPT (FLLIPER_FORMHP_PFBAL=0): the same order bug and the same fix
    rates = np.array([[0.0, 0.0, 0.0]] * 3)
    split, fin = PC.lpt_assign(_rows(), None, rates, FIXED, CAPS, eligible=_elig, per_expert_ms=PER)
    n = [len(split[c]) for c in range(3)]
    assert sum(n) == N_SHARED + N_RESERVE
    assert fin[PC.CARD_HOST] <= max(fin[PC.CARD_P1], fin[PC.CARD_P2]) + max(PER) + 1e-9
    assert n[PC.CARD_P1] >= 30 and n[PC.CARD_P2] >= 30


def test_unconstrained_window_is_unchanged():
    per = [0.2, 0.6, 0.6]
    a, ta = PB.waterfill(list(range(185)), [4.0, 11.0, 11.0], lambda c, r: per[c], [1 << 30, 99, 99])
    b, tb = PB.waterfill(list(range(185)), [4.0, 11.0, 11.0], lambda c, r: per[c], [1 << 30, 99, 99],
                         eligible=lambda c, r: True)
    assert a == b and ta == tb
    # routed: descending cost stays the order within one eligibility class
    cnt = {r: float(r % 7 + 1) for r in range(40)}
    c1, _ = PB.waterfill(list(range(40)), [0.0, 1.0, 1.0], lambda c, r: 0.1 + 0.05 * cnt[r], [99, 99, 99])
    c2, _ = PB.waterfill(list(range(40)), [0.0, 1.0, 1.0], lambda c, r: 0.1 + 0.05 * cnt[r], [99, 99, 99],
                         eligible=lambda c, r: True)
    assert c1 == c2


def test_a_peer_with_no_ring_does_not_count_as_eligible():
    # a 3080 with cap 0 is no option: a row it could read is as constrained as a host-only row (no reorder churn)
    split, _ = PB.waterfill([0, 1, 2, 3], [0.0, 0.0, 0.0], lambda c, r: 1.0, [9, 0, 9], eligible=lambda c, r: c != 2 or r < 2)
    assert sorted(split[0] + split[1] + split[2]) == [0, 1, 2, 3] and split[1] == []
    assert set(split[2]) <= {0, 1}


class _E:
    def __init__(self):
        self.sg = self.su = self.sd = 1.0


def test_host_peer_cold_split_puts_reserve_rows_on_the_host_first():
    """Through ``HostPeerCold`` on a share whose trailing rows are reserve rows (``offs = -1``, not in the 3080s' file)."""
    n_rows, L = N_SHARED + N_RESERVE, 2
    sh = PC.create_local({"layers": L, "rows": n_rows, "gu_shape": (1,), "down_shape": (1,), "size": 4 << 20,
                          "expert_bytes": 128})
    sh.offs[:] = 0
    sh.offs[:, N_SHARED:, :] = -1
    tab = PC.RateModel().table()
    T = 1728
    for c in range(3):
        # the per-expert ms rides on the stall term (the compute at the seed: a measured host CET 25x its seed is guarded)
        tab[c, PC.ST_RES] = 0.0
        tab[c, PC.ST_CONV] = 0.0
        tab[c, PC.ST_CET] = PB.SEED_CET_MS[c]
        tab[c, PC.ST_STALL] = PER[c] - PB.SEED_CET_MS[c] * T
        tab[c, PC.ST_N] = 1
    tab[PC.CARD_P1, PC.ST_CAP] = tab[PC.CARD_P2, PC.ST_CAP] = 64
    pc = PC.HostPeerCold(sh, layers=L, stream_all_min=16)
    pc.stream_all_host_only = False
    pc.rates.table = lambda: tab.copy()
    bal = PB.PfBal(cuda=False, emit=lambda line: None, rt_on=True, copy_mode="stall", dense_overlap=0.0, hostside=False)
    bal.est.lat_ms = FIXED[1]
    pc.bal = bal
    arena = [_E() for _ in range(n_rows)]
    slots = torch.full((4, 2), -1, dtype=torch.int32)
    pc.assign(0, 7, slots, arena, T, stream=True, n_cold=-1)
    split = pc.last[0]
    assert set(range(N_SHARED, n_rows)) <= set(split[PC.CARD_HOST])
    assert len(split[PC.CARD_P1]) >= 30 and len(split[PC.CARD_P2]) >= 30
    fin = pc.finish_of(0)
    assert fin[PC.CARD_HOST] <= max(fin[PC.CARD_P1], fin[PC.CARD_P2]) + max(PER) + 1e-6


# ---------------------------------------------------------------------------------------------------------------------
# formhp-pfsmall-1028 part 2: a wavefront range holds at least one sub-chunk (FLLIPER_FORMHP_PF_OVERLAP_MIN_RANGE_ROWS)
# formb137-139: 1.5-3.5k chunks with two ranges +469 ms a round (se 201) against sequential; by B range (A = one 2048-row
# sub-chunk): B < 256 rows +620 ms, 256-767 +310 ms, >= 768 +-0; e.g. formb139 2112 rows (2048 | 64) 3138 ms, 2140 (2048 | 92)
# 3778 ms. The hand-off (350-435 ms a round) costs more than such a range overlaps.
# ---------------------------------------------------------------------------------------------------------------------
from flliper.srt import formhp_pf_overlap as PFO  # noqa: E402


def test_range_cuts_keep_every_range_at_least_one_sub_chunk(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PF_OVERLAP_RANGES", "0")
    monkeypatch.setenv("FLLIPER_FORMHP_PF_OVERLAP_SHORT_A", "0")
    PFO.reset_range_policy(probe_every=0)
    sub = 2048
    assert PFO.range_cuts(2112, sub, 2) == [2048]  # the old rule: A 2048 | B 64
    assert PFO.range_cuts(2112, sub, 2, min_rows=sub) == []  # B 64 < 2048: sequential
    assert PFO.range_cuts(4095, sub, 2, min_rows=sub) == []  # B 2047
    assert PFO.range_cuts(4096, sub, 2, min_rows=sub) == [2048]  # 2048 | 2048
    assert PFO.range_cuts(6784, sub, 2, min_rows=sub) == [4096]  # formb138 4-8k: 4096 | 2688 (a_chunks = 2), kept
    monkeypatch.setenv("FLLIPER_FORMHP_PF_OVERLAP_SHORT_A", "1")
    assert PFO.range_cuts(6784, sub, 2, min_rows=sub) == [2048]  # since 23.12. A is never the longer one: 2048 | 4736 (test_formhp_pf_cut_1223)
    monkeypatch.setenv("FLLIPER_FORMHP_PF_OVERLAP_SHORT_A", "0")
    # K = 3 hard with a short last range falls back to the two-range cut, not to sequential
    monkeypatch.setenv("FLLIPER_FORMHP_PF_OVERLAP_RANGES", "3")
    assert PFO.range_cuts(4160, sub, 2) == [2048, 4096]  # old: 2048 | 2048 | 64
    assert PFO.range_cuts(4160, sub, 2, min_rows=sub) == [2048]  # 2048 | 2112
    assert PFO.range_cuts(40, 8, 2, min_rows=8) == [8, 24]  # the pfovl rig's K=3 cut stands (8 | 16 | 16)


def test_min_range_rows_default_is_half_a_sub_chunk(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PF_OVERLAP_MIN_RANGE_ROWS", raising=False)
    assert PFO.min_range_rows(2048) == 1024 and PFO.min_range_rows(8) == 4 and PFO.min_range_rows(1) == 1
    monkeypatch.setenv("FLLIPER_FORMHP_PF_OVERLAP_MIN_RANGE_ROWS", "0")
    assert PFO.min_range_rows(2048) == 0
    monkeypatch.setenv("FLLIPER_FORMHP_PF_OVERLAP_MIN_RANGE_ROWS", "768")
    assert PFO.min_range_rows(2048) == 768


def _host_stub(sub=2048, depth=2, thr=256):
    from types import SimpleNamespace as NS

    from flliper.srt.formhp_worker_forward import FormhpHostRuntime as H

    s = NS(graph=None, cpu_tier=NS(max_rows=8), cold_stream=NS(stream_all_min=thr), prefill_nosync=True, observe=None,
           peer_cold=None, exchange=NS(geometry=NS(prefill_sub_chunk_rows=sub, buffer_depth=depth)))
    s.range_cuts = lambda T: H.range_cuts(s, T)
    return lambda T: H.split_refusal(s, T)


def test_split_refusal_names_a_small_range_and_keeps_full_ones(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PF_OVERLAP_RANGES", "0")
    monkeypatch.delenv("FLLIPER_FORMHP_PF_OVERLAP_MIN_RANGE_ROWS", raising=False)
    PFO.reset_range_policy(probe_every=0)
    refuse = _host_stub()
    assert refuse(1961) == "one_sub_chunk"  # formb139: one sub-chunk, as before
    assert refuse(2112) == "small_range"  # formb139: 2048 | 64 ran 3138 ms
    assert refuse(3392) is None  # 2048 | 1344 (v100-1224: half a sub-chunk is enough)
    assert refuse(3071) == "small_range"  # 2048 | 1023
    assert refuse(4096) is None and refuse(12800) is None
    monkeypatch.setenv("FLLIPER_FORMHP_PF_OVERLAP_MIN_RANGE_ROWS", "0")
    assert refuse(2112) is None  # the old rule on request


# ---------------------------------------------------------------------------------------------------------------------
# formhp-pfsmall-1028 part 3: the chunk room is sized for the WHOLE remaining prompt (page-ceiled), not one page short of it
# formb138 "FORMHP-CHUNK-ROOM host expert slots stay at 1120 MiB for a 9664-row chunk (fits 3264, remaining 9720):
# saves 1 chunk(s) < 2 (deadband)" -- the target 9720 // 64 x 64 = 9664 leaves a 56-row tail, so the room "saved" 3 -> 2
# chunks and the deadband refused it; the prompt ran as 3264 + 3264 + 3192 rows, each chunk paying the ~1.1 s fixed cold
# streaming of the agent load (FORMHP-PREFILLCLOCK formb137/138: wall ~= 1100 ms + 0.14 ms/row). Sized for 9728 rows the room
# saves 2 chunks (3 -> 1) and grows.
# ---------------------------------------------------------------------------------------------------------------------
import types  # noqa: E402

from flliper.srt import formhp_chunk_fit as CF  # noqa: E402
from flliper.srt import formhp_kv_elastic as KE  # noqa: E402

MIB = 1 << 20


class _RoomArena:
    slots_boot = 132

    @staticmethod
    def mapped(k):
        return int(k) * 48 * int(2.6367 * MIB)


class _RoomEx:
    def __init__(self, transient=0):
        self.transient = transient
        self.k = 76
        self.arena = _RoomArena()
        self.calls = []

    def set_transient(self, n):
        self.calls.append(n)
        self.transient = n


def _room_fit(monkeypatch, ex, avail_mib):
    torch_stub = types.SimpleNamespace(cuda=types.SimpleNamespace(synchronize=lambda: None, empty_cache=lambda: None,
                                                                 is_available=lambda: False))
    monkeypatch.setitem(sys.modules, "torch", torch_stub)
    monkeypatch.setattr(KE, "installed", lambda: ex)
    monkeypatch.setattr(CF, "room_linger_s", lambda: 0.0)
    f = CF.ChunkFit(16384, 64)
    f.sample, f.demand_mib_per_row = (8000, 4476 * MIB), 0.270  # formb138 "measured 4476 MiB at 8000 rows", 0.270 MiB/row
    f._avail = avail_mib * MIB
    return f


def test_room_target_covers_the_remaining_rows(monkeypatch):
    ex = _RoomEx(transient=1120 * MIB)
    f = _room_fit(monkeypatch, ex, 2252)  # formb138: avail 2252 MiB -> 3264-3456-row chunks
    f.room(3264, 9720)
    assert ex.calls and ex.transient > 1120 * MIB  # the room grows for one 9728-row chunk (3 -> 1 chunks)
    # an exact page multiple is unchanged; a rest that one chunk takes anyway gets no room (the deadband stands)
    ex2 = _RoomEx(transient=0)
    f2 = _room_fit(monkeypatch, ex2, 2252)
    f2.room(3264, 3300)
    assert ex2.calls == []
    assert CF.saved_chunks(9720, 3264, 9728, 64) == 2 and CF.saved_chunks(9720, 3264, 9664, 64) == 1
