"""formhp-paketr-1103 (package R).

Boot ``boot_weg2_dkrnfnvfp4bbar1sw311031243_0ce6c4b38e_1103_124411.D.log`` TP0 died:

* l.2177 / WIDEN-PEAK: the first 4096-row pass grew its pool from 0 to 3214 MiB, reserved peak - start 3670 MiB, with 3705 MiB of cache at its start.
* l.2659 ``FORMHP-CHUNK-FIT rows=4096 ... avail=2832 MiB (free 411 + cache 7297 - graph-private 2042) source=measured 7391 MiB at 4096 rows ...
  pool-kept-free 1715 MiB ... pool=3341 MiB ... less kept pass pool credit 1715 MiB = 1625 MiB`` + kv staging 149 = need 1775 MiB against the
  budget 2832 - 1024 = 1808 MiB.
* l.2823 ``VRAMLEDGER OOM tried 48 MiB with 1 MiB free ... booked=32174``; torch: "3.77 GiB is reserved by PyTorch but unallocated".

Three functions (the cut):

1. 5a CLEAN PROBE: the sample is what the pass took (max(tensors, reserved growth)), never ``peak_reserved - allocated_at_decision`` (which held
   the whole start cache: 7391 for a 3670-MiB pass). Danger direction formb54 (tensors alone: 1323 MiB for a 15616-row chunk that took ~6 GB).
2. USABLE CREDIT: the kept pass pool's credit is what the pool's own allocation set gets from its free blocks (best fit), not every free byte.
3. CACHE REST: the host ledger books the measured general cache beyond the "allocator cache" post (opportunistic), CHUNK-FIT's physical room
   leaves it out (no double count, review B3).

Each danger direction has a mutant that this file runs and expects RED (``_red``).
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_pfpool as pp  # noqa: E402
from flliper.srt import formhp_vram_ledger as vl  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

MIB = 1 << 20


def _red(check, *args) -> None:
    """The mutant's run must fail the check (Rot-Gegenprobe)."""
    with pytest.raises(AssertionError):
        check(*args)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# fakes
# ---------------------------------------------------------------------------------------------------------------------------------------------
class _Alloc:
    class cuda:
        alloc = reserved = 0
        peak_alloc = peak_res = 0
        free = 0

        @staticmethod
        def mem_get_info():
            return _Alloc.cuda.free, 0

        @staticmethod
        def memory_reserved():
            return _Alloc.cuda.reserved

        @staticmethod
        def memory_allocated():
            return _Alloc.cuda.alloc

        @staticmethod
        def max_memory_allocated():
            return max(_Alloc.cuda.peak_alloc, _Alloc.cuda.alloc)

        @staticmethod
        def max_memory_reserved():
            return max(_Alloc.cuda.peak_res, _Alloc.cuda.reserved)

        @staticmethod
        def reset_peak_memory_stats():
            _Alloc.cuda.peak_alloc, _Alloc.cuda.peak_res = _Alloc.cuda.alloc, _Alloc.cuda.reserved

        @staticmethod
        def memory_stats():
            return {}

        @staticmethod
        def empty_cache():
            return None


def _set(alloc_mib, reserved_mib, free_mib):
    c = _Alloc.cuda
    c.alloc, c.reserved, c.free = alloc_mib * MIB, reserved_mib * MIB, free_mib * MIB


def _touch(alloc_mib, reserved_mib):
    c = _Alloc.cuda
    c.peak_alloc = max(c.peak_alloc, alloc_mib * MIB)
    c.peak_res = max(c.peak_res, reserved_mib * MIB)


def plan(rows):
    return int((1000 + 0.36 * rows) * MIB)


@pytest.fixture
def card(monkeypatch):
    from flliper.srt.planner import graph_pool_ledger as gpl

    monkeypatch.setitem(sys.modules, "torch", _Alloc)
    monkeypatch.setattr(cf, "plan_need_bytes", plan)
    monkeypatch.setattr(gpl, "last_private_free_bytes", lambda: 0, raising=False)
    monkeypatch.setattr(cf, "graph_private_free_bytes", lambda: 0)
    monkeypatch.setattr(cf, "_pool_need", lambda rows: 0)
    monkeypatch.setattr(cf, "_pool_credit", lambda rows: 0)
    monkeypatch.setattr(cf, "_kv_staging", lambda rows: 0)
    monkeypatch.setattr(cf, "_staged_ran", lambda: 0)
    monkeypatch.delenv("FLLIPER_FORMHP_CHUNK_PROBE_CLEAN", raising=False)
    cf.PROBE_SAID.update(t=-1e9, src=None, n=0, blocked=0)
    saved = dict(pp._LASTPASS)
    pp._LASTPASS.update(id=0, res_start=0, own_peak=0)
    yield _Alloc
    pp._LASTPASS.clear()
    pp._LASTPASS.update(saved)


def _one_pass(fit, a0, res0, free0, rows, tensors_mib, grown_mib, ct=1):
    """decide at (a0, res0, free0), run a pass of ``rows`` rows whose tensors peak ``tensors_mib`` above a0 and whose reserved peaks ``grown_mib``
    above res0, then the next decide collects it (forward counts ``ct`` / ``ct + 1``)."""
    _set(a0, res0, free0)
    _Alloc.cuda.peak_alloc, _Alloc.cuda.peak_res = _Alloc.cuda.alloc, _Alloc.cuda.reserved
    fit.decide(forward_ct=ct)
    _touch(a0 + tensors_mib, res0 + grown_mib)
    fit.note_forward(ct + 1, rows)
    _set(a0, res0 + grown_mib, max(0, free0 - grown_mib))
    fit.decide(forward_ct=ct + 1)
    return fit.sample


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 1. clean probe
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_clean_probe_is_the_larger_of_tensors_and_reserved_growth():
    # ..._124411 pass 1: start cache 3705, reserved growth 3670, tensors ~2700 (0.66 MiB/row)
    a0, res0 = 23119 * MIB, (23119 + 3705) * MIB
    probe, tens, grown = cf.clean_probe_bytes(a0 + 2700 * MIB, a0, res0 + 3670 * MIB, res0)
    assert (probe, tens, grown) == (3670 * MIB, 2700 * MIB, 3670 * MIB)
    old = (res0 + 3670 * MIB) - a0
    assert old // MIB == 7375  # the old basis held the start cache: ~"measured 7391 MiB at 4096 rows"
    # a pass that reused cache: tensors decide
    probe, _t, _g = cf.clean_probe_bytes(a0 + 2700 * MIB, a0, res0 + 500 * MIB, res0)
    assert probe == 2700 * MIB
    # a pool pass after a drop / empty: its own peak over its start is the growth the decision's window misses
    probe, _t, grown = cf.clean_probe_bytes(a0 + 1000 * MIB, a0, res0 + 200 * MIB, res0, pool_own_peak=res0 + 900 * MIB,
                                            pool_res_start=res0 - 2000 * MIB)
    assert grown == 2900 * MIB and probe == 2900 * MIB
    # no reserved base: None (the caller keeps the old basis)
    assert cf.clean_probe_bytes(a0 + MIB, a0, res0, None)[0] is None


def test_repro_124411_the_sample_holds_no_start_cache(card):
    fit = cf.ChunkFit(16384, 64)
    s = _one_pass(fit, 23119, 23119 + 3705, 4109, 4096, 2700, 3670)
    assert s == (4096, 3670 * MIB), (s[0], s[1] // MIB)
    assert cf.PROBE_SAID["n"] >= 1 and cf.PROBE_SAID["blocked"] == 0


def test_switch_off_keeps_the_old_basis_and_says_blocked(card, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CHUNK_PROBE_CLEAN", "0")
    monkeypatch.setattr(cf, "probe_clean_on", lambda: False)
    fit = cf.ChunkFit(16384, 64)
    s = _one_pass(fit, 23119, 23119 + 3705, 4109, 4096, 2700, 3670)
    assert s == (4096, (3705 + 3670) * MIB)
    assert cf.PROBE_SAID["blocked"] >= 1


def _formb54_check(probe_fn, monkeypatch):
    """formb54: a 15616-row chunk whose tensors peak 1323 MiB above the decision, whose pool took ~6000 MiB. The width priced on ~6 GiB of room must
    not be the full 15616 rows: with the sample's per-row price the 15616-row need is >= the 6000 MiB the pass took."""
    monkeypatch.setattr(cf, "clean_probe_bytes", probe_fn)
    fit = cf.ChunkFit(16384, 64)
    s = _one_pass(fit, 20000, 20000 + 200, 9000, 15616, 1323, 6000)
    need = cf.need_bytes(15616, s, plan)
    assert need >= 6000 * MIB, (s[1] // MIB, need // MIB)
    avail = 6000 * MIB + cf.plan_line_mib() * MIB
    rows = cf.fit_rows(16384, avail, 64, s, plan=plan)
    assert rows < 16384 and cf.effective_need_bytes(rows, s, plan) <= 6000 * MIB, (rows, cf.effective_need_bytes(rows, s, plan) // MIB)


def test_danger_formb54_tensors_only_mutant_goes_red(card, monkeypatch):
    real = cf.clean_probe_bytes
    _formb54_check(real, monkeypatch)

    def tensors_only(peak_alloc, a0, peak_res, res0, pool_own_peak=None, pool_res_start=None):  # the formb54 mutant: max_memory_ALLOCATED
        _p, t, g = real(peak_alloc, a0, peak_res, res0, pool_own_peak, pool_res_start)
        return t, t, g

    cf.PROBE_SAID.update(t=-1e9, src=None, n=0, blocked=0)
    _red(_formb54_check, tensors_only, monkeypatch)


def test_danger_pool_pass_own_growth_mutant_goes_red(card, monkeypatch):
    """A SHRINK-DROP pass: the decision's watch saw the kept pool still there (no reserved growth), the pass re-took 2900 MiB after the drop. The
    probe must carry that growth; the mutant that reads only the decision's window under-books it."""

    def check(fn):
        monkeypatch.setattr(cf, "clean_probe_bytes", fn)
        fit = cf.ChunkFit(16384, 64)
        _set(20000, 26000, 3000)
        fit.decide(forward_ct=1)
        pp._LASTPASS.update(id=int(getattr(fit, "_pool_pass_id0", 0) or 0) + 1, res_start=23000 * MIB, own_peak=25900 * MIB)
        _touch(20000 + 1000, 26000)
        fit.note_forward(2, 8192)
        _set(20000, 26000, 3000)
        monkeypatch.setattr(pp, "note_outside", lambda *a, **k: None)
        fit.decide(forward_ct=2)
        assert fit.sample is not None and fit.sample[1] >= 2900 * MIB, fit.sample

    real = cf.clean_probe_bytes
    check(real)

    def window_only(peak_alloc, a0, peak_res, res0, pool_own_peak=None, pool_res_start=None):
        return real(peak_alloc, a0, peak_res, res0, None, None)

    _red(check, window_only)


def _ratchet_check(fit):
    """A fresh pass sets the sample (3670 MiB at 4096 rows); a later pass inside the kept pool reads tensors only (no reserved growth) -- the sample
    must not fall."""
    _one_pass(fit, 23119, 23119 + 3705, 4109, 4096, 2700, 3670)
    assert fit.sample == (4096, 3670 * MIB)
    _one_pass(fit, 23119, 23119 + 3705 + 3670, 600, 4032, 2600, 0, ct=3)
    assert fit.sample[1] >= 3670 * MIB and fit.sample[1] / fit.sample[0] >= 3670 * MIB / 4096, fit.sample


def test_a_kept_pool_pass_with_a_tensors_only_probe_never_lowers_the_sample(card, monkeypatch):
    """Review T1 (G4): mutant 'the ratchet replaces always' -> red. The ratchet is the rule of a boot without the need memory (FLLIPER_FORMHP_CHUNK_NEED=0: both Mistral models,
    formhp_model_switches); with it the sample is what that memory says (test_formhp_qwen_chunk_need_1223), and the mutant's own would never be read."""
    _ratchet_check(cf.ChunkFit(16384, 64))
    monkeypatch.setenv("FLLIPER_FORMHP_CHUNK_NEED", "0")
    _ratchet_check(cf.ChunkFit(16384, 64))

    class _Always(cf.ChunkFit):
        def _collect(self, torch, forward_ct):  # the mutant: whatever the pass measured replaces the sample
            got = super()._collect(torch, forward_ct)
            ran = getattr(self, "_ran", None)
            if ran is not None and cf.PROBE_SAID.get("last") is not None:
                self.sample = (int(ran[1]), int(cf.PROBE_SAID["last"]))
            return got

    real_line = cf._probe_line

    def spy(rows, src, probe, *a, **k):
        cf.PROBE_SAID["last"] = int(probe) if src != "blocked" else None
        return real_line(rows, src, probe, *a, **k)

    monkeypatch.setattr(cf, "_probe_line", spy)
    _red(_ratchet_check, _Always(16384, 64))


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 2. usable credit of the kept pass pool
# ---------------------------------------------------------------------------------------------------------------------------------------------
class _Pool:
    n = 0

    def __init__(self, segments):
        _Pool.n += 1
        self.id = (0, 7000 + _Pool.n)
        self.segments = segments

    def snapshot(self, include_traces=False):
        return list(self.segments)


def _seg(total_mib, live_mib=0):
    blocks = [{"state": "active_allocated", "size": int(live_mib * MIB)}] if live_mib else []
    if total_mib > live_mib:
        blocks.append({"state": "inactive", "size": int((total_mib - live_mib) * MIB)})
    return {"total_size": int(total_mib * MIB), "blocks": blocks}


def _pool_124411():
    """The kept pool after pass 1 of ..._124411 (PFPOOL PASS id=1: pool 3214 MiB; CHUNK-FIT: 1715 MiB of it free). 1183 MiB of the free bytes are
    fragments of segments that hold a live block -- the part of torch's "3.77 GiB reserved but unallocated" at the OOM that is neither graph-private
    (2042) nor general split-free (635): 3860 - 2042 - 635 = 1183. The pass's tensors are 20 segments of 160 MiB (the pool's allocation set)."""
    segs = [_seg(160) for _ in range(3)] + [_seg(52)]            # wholly free: 532 MiB
    segs += [_seg(160, 160) for _ in range(6)]                   # live whole segments (the pass's kept outputs): 960
    segs += [_seg(160, 160 - 1183 / 11) for _ in range(11)]      # 11 x (live 52.5 + free 107.5): 1183 free in fragments < 160
    return segs                                                  # pool ~3252 MiB (log: 3214), live ~1537 (log: 1499), free 1715


@pytest.fixture
def pool(monkeypatch):
    monkeypatch.setattr(pp, "on", lambda: True)
    monkeypatch.setattr(pp, "min_rows", lambda: 1024)
    monkeypatch.setattr(pp, "credit_cap_on", lambda: False)
    monkeypatch.delenv("FLLIPER_FORMHP_PFPOOL_CREDIT_USABLE", raising=False)
    pp._KEPT.clear()
    pp._KEPT["pass"] = _Pool(_pool_124411())
    pp._LEND["rows_max"] = 4096
    pp._CREDIT_CACHE.update(key=None, free=0, whole=0, split=(), packed=0)
    pp._EVID.update(lend=None, passes=[])
    pp.STATS["passes"] = int(pp.STATS.get("passes", 0)) + 1
    yield pp
    pp._EVID.update(lend=None, passes=[])
    pp._KEPT.clear()
    pp._LEND["rows_max"] = 0
    pp._CREDIT_CACHE.update(key=None, free=0, whole=0, split=(), packed=0)


def test_packing_counts_only_what_an_allocation_gets():
    # one 300 MiB segment pinned by a 90-MiB live block (210 free), two wholly free segments 300 / 200: the set [300, 300, 200] gets 300 + 200
    assert pp.packed_usable_bytes([300, 300, 200], [300, 210, 200]) == 500
    # fragments below every allocation count nothing
    assert pp.packed_usable_bytes([160] * 4, [100, 100, 100]) == 0
    # a large free block takes several smaller allocations
    assert pp.packed_usable_bytes([100, 100, 100], [320]) == 300


def test_repro_124411_the_fragments_are_not_credited(pool):
    pp.kept_credit(4032)  # fills the cache
    parts = pp.usable_free_parts(4032)
    assert round(parts["free"] / MIB) == 1715
    assert round(parts["split"] / MIB) == 1183
    assert parts["usable"] <= 532 * MIB + MIB, parts["usable"] // MIB
    assert pp.kept_credit(4032) == parts["usable"]


def _decision_124411(credit_bytes: int) -> int:
    """The l.2659 decision at 4032 rows: pool price 3341 MiB less the credit, + kv staging 149 MiB, against avail 2832 - plan line 1024."""
    return max(0, 3341 * MIB - int(credit_bytes)) + 149 * MIB


def _oom_avoided(credit_fn):
    need = _decision_124411(credit_fn(4032))
    assert need > (2832 - 1024) * MIB, f"the 4032-row pass is admitted at need {need // MIB} MiB on a 1808-MiB budget (the 12:47 OOM decision)"


def test_repro_124411_the_oom_decision_is_not_taken(pool):
    _oom_avoided(pp.kept_credit)


def test_danger_fragmented_cache_counted_mutant_goes_red(pool, monkeypatch):
    """The mutant 'every free byte of the kept pool is credited' (the switch off = the code before) reproduces the 12:47 decision: 1775 MiB <= 1808."""
    monkeypatch.setenv("FLLIPER_FORMHP_PFPOOL_CREDIT_USABLE", "0")
    monkeypatch.setattr(pp, "credit_usable_on", lambda: False)
    pp._CREDIT_CACHE.update(key=None)
    assert _decision_124411(pp.kept_credit(4032)) // MIB == 1775
    _red(_oom_avoided, pp.kept_credit)


def _layout_124411_outtrace():
    """Review SOLL 4: the layout the raw measurement allows -- OUTTRACE id=1 (l.2658) ``pass +3496 MiB n=111`` = ~111 segments of ~31 MiB, and the OOM
    "tried to allocate 48 MiB" = no free block >= 48 MiB. Segments 20..46 MiB; ~1499 MiB live (whole live segments + live blocks that leave 6-14-MiB
    fragments), ~1715 MiB free (wholly free segments + those fragments)."""
    sizes = [20 + (i * 7) % 27 for i in range(111)]  # 20..46 MiB
    segs, live, free = [], 0.0, 0.0
    for i, sz in enumerate(sizes):
        if i % 3 == 0:                     # a live block leaving a fragment below every allocation of the set (6..14 MiB < 20)
            frag = 6 + (i % 9)
            segs.append(_seg(sz, sz - frag))
            live += sz - frag
            free += frag
        elif i % 3 == 1 and live < 1499 - 46:
            segs.append(_seg(sz, sz))      # a live output
            live += sz
        else:
            segs.append(_seg(sz))          # wholly free
            free += sz
    return segs, live, free


def test_repro_124411_outtrace_layout_tips_the_decision(pool):
    segs, live, free = _layout_124411_outtrace()
    assert len(segs) == 111 and max(int(b["size"]) for sg in segs for b in sg["blocks"] if b["state"] == "inactive") < 48 * MIB
    assert abs(live + free - 3496) < 200 and 1500 < free < 2000, (live, free)  # OUTTRACE pass +3496, CHUNK-FIT kept free 1715
    pp._KEPT["pass"] = _Pool(segs)
    pp._CREDIT_CACHE.update(key=None)
    credit = pp.kept_credit(4032)
    parts = pp.usable_free_parts(4032)
    assert parts["packed"] < parts["free"] - pp.PACKED_TOL, (parts["packed"] >> 20, parts["free"] >> 20)  # the fragments are provable
    assert pp.CREDIT_MODES["fragments"] >= 1
    # the 12:47 arithmetic with this pool's real free bytes in place of 1715: HEAD credits every free byte, package R the usable ones
    head = 3341 * MIB - min(parts["free"], 3341 * MIB) + 149 * MIB
    new = 3341 * MIB - credit + 149 * MIB
    assert new > head and new - head == parts["free"] - credit
    # the l.2659 decision itself (kept free 1715 there): with this layout's usable share the 4032-row pass no longer fits the 1808-MiB budget
    assert _decision_124411(min(credit, 1715 * MIB)) > (2832 - 1024) * MIB, _decision_124411(min(credit, 1715 * MIB)) // MIB


def test_a_lend_measured_clean_keeps_heads_credit(pool):
    """Review SOLL 3 (230ay: lend widest 2880 rows, nine 2240-row passes inside the pool with creep 0): a width the lend's own
    measurement shows honest gets every free byte -- the scaled packing would have cut 2240 to ~896 rows."""
    pp._LEND["rows_max"] = 2880
    pp._CREDIT_CACHE.update(key=None)
    pp.kept_credit(2240)
    free = int(pp._CREDIT_CACHE["free"])
    pp.note_kept_pass(2240, 0)
    assert pp.credit_evidence(2240) == ("clean", 0) and pp.credit_evidence(1024) == ("clean", 0)
    assert pp.credit_evidence(2880) == (None, 0)  # only a pass at least this wide is evidence
    assert pp.kept_credit(2240) == free
    # the same lend after a pass that grew the pool: the measured creep comes off
    pp.note_kept_pass(2240, 300 * MIB)
    assert pp.credit_evidence(2240) == ("crept", 300 * MIB)
    assert pp.kept_credit(2240) == free - 300 * MIB
    # a new lend (a fresh pool) forgets the evidence
    pp.STATS["made"] = int(pp.STATS.get("made", 0)) + 1
    assert pp.credit_evidence(2240) == (None, 0)


def test_the_first_creep_of_a_lend_is_not_taken_off_twice(pool):
    """nemochonk-422b-1224 (nacht33). MUTANT: the 758 MiB a pass added to the pool came off the free bytes read BEHIND it; the chunks stayed at 3118 of 3669 rows."""
    pp._LEND["rows_max"] = 3670
    pp.STATS["passes"] = 3
    pp._CREDIT_CACHE.update(key=None)
    free = int(pp.kept_credit(3118) and pp._CREDIT_CACHE["free"])
    pp.note_kept_pass(3669, 200 * MIB, 0, 4)
    assert pp.credit_evidence(3118) == ("crept", 200 * MIB)
    assert pp.usable_credit(3118, free, 0) == (free - 200 * MIB, "crept")          # the free bytes are older than the pass: its creep is not in them
    pp.STATS["passes"] = 4
    pp.kept_credit(3118)                                                            # read again behind the pass
    free = int(pp._CREDIT_CACHE["free"])
    assert pp.usable_credit(3669, free, 0) == (free, "settled") and pp.usable_credit(3118, free, 0) == (free, "settled")
    pp.STATS["passes"] = 5
    pp.note_kept_pass(3669, 180 * MIB, 0, 5)                                        # it grows again: not settled, the creep comes off
    pp.kept_credit(3118)
    free = int(pp._CREDIT_CACHE["free"])
    assert pp.usable_credit(3118, free, 0) == (free - 180 * MIB, "crept")
    pp.STATS["passes"] = 6
    pp.note_kept_pass(3669, 0, 0, 6)
    pp.kept_credit(3118)
    assert pp.usable_credit(3118, free, 0)[1] == "clean"


def test_no_fragments_keeps_heads_credit_without_evidence(pool):
    """The first pass inside a pool whose free blocks the pool's own allocation set fills completely: HEAD's credit (mode packed)."""
    pp._KEPT["pass"] = _Pool([_seg(160) for _ in range(10)] + [_seg(160, 160) for _ in range(5)])
    pp._LEND["rows_max"] = 2880
    pp._CREDIT_CACHE.update(key=None)
    assert pp.kept_credit(2240) == 1600 * MIB
    assert pp.CREDIT_MODES["packed"] >= 1


def _credit_never_above_free():
    for rows in (64, 512, 2048, 4032, 4096):
        assert pp.kept_credit(rows) <= int(pp._CREDIT_CACHE["free"]), rows


def test_invariant_the_credit_is_never_above_heads(pool, monkeypatch):
    """Review T2: kept_credit <= the pool's free bytes (HEAD's credit) at every width and in every mode; mutant: a crept lend ADDS its creep -> red."""
    for ev in ((), ([4096, 0, 900 * MIB, 1],), ([4096, 200 * MIB, 900 * MIB, 1],), ([1024, 0, 99999 * MIB, 1],)):
        pp._EVID.update(lend=pp._lend_key(), passes=list(ev))
        pp._CREDIT_CACHE.update(key=None)
        _credit_never_above_free()
    real = pp.usable_credit

    def adds(rows, free, need):
        c, m = real(rows, free, need)
        return (free + 200 * MIB, m) if m == "crept" else (c, m)

    monkeypatch.setattr(pp, "usable_credit", adds)
    pp._EVID.update(lend=pp._lend_key(), passes=[[4096, 200 * MIB, 900 * MIB, 1], [4096, 200 * MIB, 900 * MIB, 2]])      # (twice: a single creep counts as settled)
    pp._CREDIT_CACHE.update(key=None)
    _red(_credit_never_above_free)


def test_a_narrower_pass_gets_the_unscaled_packing(pool):
    """Review v2: in mode fragments the packing counts unscaled for a narrower pass (the same trust in the model as mode packed)."""
    pp.kept_credit(4096)
    assert pp.usable_free_parts(2048)["usable"] == pp.usable_free_parts(4096)["usable"] == min(pp._CREDIT_CACHE["free"], pp._CREDIT_CACHE["packed"])


def _widens_after_a_clean_narrow_pass():
    """Review v2 minimal fix: a lend with fragments (packing 532 of 1715 free MiB); a 2048-row pass ran inside the pool with creep 0 and took
    1200 MiB of it -> the next, wider pass is credited at least those 1200 MiB (the lend is not held narrow for good)."""
    pp._CREDIT_CACHE.update(key=None)
    pp.kept_credit(4032)
    assert pp.CREDIT_MODES["fragments"] >= 1
    before = pp.kept_credit(4032)
    pp.note_kept_pass(2048, 0, 1300 * MIB, 4242)
    pp.note_kept_used(4242, 1200 * MIB)  # the pass's allocated peak caps its recorded pool use
    assert pp.clean_use_below(4032) == 1200 * MIB and pp.clean_use_below(2048) == 0
    after = pp.kept_credit(4032)
    assert after == 1200 * MIB > before, (before >> 20, after >> 20)
    assert pp.kept_credit(2048) == int(pp._CREDIT_CACHE["free"])  # the pass's own width: clean evidence, every free byte


def test_a_clean_narrow_pass_lifts_the_fragments_floor(pool):
    _widens_after_a_clean_narrow_pass()


def test_danger_the_12_47_decision_still_tips_with_the_review_v2_floor(pool):
    """Review v2: 3341 - credit + 149 > 1808 for the OUTTRACE layout with the unscaled packing (no clean narrower pass in that lend)."""
    segs, _live, _free = _layout_124411_outtrace()
    pp._KEPT["pass"] = _Pool(segs)
    pp._CREDIT_CACHE.update(key=None)
    c = pp.kept_credit(4032)
    assert _decision_124411(min(c, 1715 * MIB)) > (2832 - 1024) * MIB, c >> 20


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 3. the measured cache rest in the host ledger
# ---------------------------------------------------------------------------------------------------------------------------------------------
class _Mem:
    def __init__(self):
        self.free, self.alloc, self.res, self.peak = 0, 0, 0, 0

    def free_total(self):
        return self.free, 32607 * MIB

    def stats(self):
        return self.alloc, self.res, self.peak

    def nvml(self):
        return None


def _ledger(monkeypatch, entries):
    booking = None
    led = vl.CardLedger.__new__(vl.CardLedger)
    import threading

    led._lock = threading.Lock()
    led.entries = {k: vl.Entry(k, float(v), "serve", "test") for k, v in entries.items()}
    led.scopes, led.lent, led.opportunistic = {}, set(), set()
    led.role, led.card, led.rank, led.nvml_total_mib = "host", 0, 0, 32607
    led._cache_rest_t = -1e18
    led.cache_rest_mib = 0.0
    led.booking = booking
    return led


def test_repro_124411_serve_selftest_the_rest_closes_the_delta(monkeypatch):
    """SELFTEST phase=serve: booked 30887, used 32088, delta +1201; cache 7255 = graph-private 2042 + kept free 1715 + 3498 general;
    peak posts allocator cache 1044 + sampling verify 136 + swap staging room 256 + ledger remainder 1024. Booking the rest: |delta| < 256."""
    led = _ledger(monkeypatch, {"allocator cache": 1044, "sampling verify": 136, "swap staging room": 256, "ledger remainder": 1024})
    rest = led.cache_rest_bytes(34044 * MIB, 26789 * MIB, 2042 * MIB, 1715 * MIB) / MIB
    assert round(rest) == 7255 - 2042 - 1715 - 2460
    assert abs(1201 - rest) < 256, 1201 - rest


def test_cache_rest_never_books_the_allocator_cache_post_twice(monkeypatch):
    led = _ledger(monkeypatch, {"allocator cache": 1044, "kv": 20000})
    # 230av -like: cache 14060 = graph-private 2042 + kept pools' free 8704 + general 3314
    rest = led.cache_rest_bytes(reserved=40000 * MIB, allocated=(40000 - 14060) * MIB, graph_private_free=2042 * MIB, kept_free=8704 * MIB)
    assert rest == (3314 - 1044) * MIB
    # a cache below the post books nothing
    assert led.cache_rest_bytes(1000 * MIB, 500 * MIB, 0, 0) == 0


def _danger_cache_rest_check(led):
    rest = led.cache_rest_bytes(reserved=40000 * MIB, allocated=(40000 - 14060) * MIB, graph_private_free=2042 * MIB, kept_free=8704 * MIB)
    assert rest <= (14060 - 2042 - 8704 - 1044) * MIB, rest // MIB


def test_danger_double_booked_post_mutant_goes_red(monkeypatch):
    led = _ledger(monkeypatch, {"allocator cache": 1044})
    _danger_cache_rest_check(led)
    monkeypatch.setattr(vl.CardLedger, "_PEAK_POSTS", ())  # mutant: the post is not taken off -> booked twice
    _red(_danger_cache_rest_check, led)


def test_the_chunk_physical_room_leaves_the_cache_rest_out(monkeypatch):
    """Review B3: CHUNK-FIT counts the releasable general cache in its avail; the ledger's physical room (the ceiling) must not take the same bytes
    off a second time -- with the cache rest held, hard_room is what it was without it."""
    led = _ledger(monkeypatch, {"allocator cache": 1044, "kv": 20000})

    class _B:
        base_floor_mib = 400

    led.booking = _B()
    before = led.hard_room_mib(cf.CHUNK_HOLD_NAME)
    led.scopes[vl.CACHE_REST_NAME] = 2270.0
    led.opportunistic.add(vl.CACHE_REST_NAME)
    assert led.hard_room_mib(cf.CHUNK_HOLD_NAME) == before
    # ... while the booked sum (delta, NEAR-OOM, OVERBOOKED) carries it, and the remainder learning never does (opportunistic)
    assert led.booked_mib("serve") == 1044 + 20000 + 2270.0


def test_refresh_books_the_rest_as_opportunistic(monkeypatch):
    from flliper.srt.planner import graph_pool_ledger as gpl

    led = _ledger(monkeypatch, {"allocator cache": 1044})
    monkeypatch.setattr(gpl, "last_graph_private_free_bytes", lambda: 2042 * MIB, raising=False)
    monkeypatch.setattr(pp, "kept_free_bytes", lambda: 1715 * MIB)
    monkeypatch.setattr(pp, "kept_pool_ids", lambda: [(0, 1)])
    monkeypatch.delenv("FLLIPER_FORMHP_VRAMLEDGER_CACHE_REST", raising=False)
    s = vl.Sample(0.0, 411 * MIB, 32607 * MIB, 26789 * MIB, 34044 * MIB, 34044 * MIB, 0)
    led._refresh_cache_rest(s, 10.0)
    # ..._124411 SELFTEST: cache 7255 = 2042 graph-private + 1715 kept free + 3498 general -> rest 3498 - 1044
    assert round(led.scopes[vl.CACHE_REST_NAME]) == 7255 - 2042 - 1715 - 1044
    assert vl.CACHE_REST_NAME in led.opportunistic and vl.CACHE_REST_NAME not in led.lent
    # throttled: within CACHE_REST_PERIOD_S nothing is re-read
    monkeypatch.setattr(pp, "kept_free_bytes", lambda: 0)
    led._refresh_cache_rest(s, 10.5)
    assert round(led.scopes[vl.CACHE_REST_NAME]) == 7255 - 2042 - 1715 - 1044
    # no pool the module can read: the open LENT uses are taken off whole (never booked twice)
    monkeypatch.setattr(pp, "kept_pool_ids", lambda: [])
    led.scopes["kept pass pool (FORMHP-PFPOOL)"] = 3214.0
    led.lent.add("kept pass pool (FORMHP-PFPOOL)")
    led._refresh_cache_rest(s, 15.0)
    assert round(led.scopes[vl.CACHE_REST_NAME]) == 7255 - 2042 - 3214 - 1044
    # switch off: the hold goes
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER_CACHE_REST", "0")
    led._refresh_cache_rest(s, 20.0)
    assert vl.CACHE_REST_NAME not in led.scopes


def test_remainder_learning_is_bit_identical_with_the_rest_booked(monkeypatch, tmp_path):
    """Review SOLL 2 / T3: the measured cache rest is an instrument -- ``_learn`` gets the same value with and without it; mutant: the rest in the
    opportunistic deduction -> red."""
    from test_formhp_ledgerpeak_1031 import Mem, _ledger as _real_ledger

    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER_FILE", str(tmp_path / "ledger.json"))
    monkeypatch.setattr(pp, "kept_pool_ids", lambda: [])
    monkeypatch.setitem(vl._CARD, "ledger", None)  # restored after the test (the helper arms the module ledger)

    def learned(switch, opp_with_rest=False):
        monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER_CACHE_REST", switch)
        led = _real_ledger(Mem(free=1000, alloc=30000, reserved=33000))
        led.book("allocator cache", 1044, "serve")
        got = []
        led._learn = lambda phase, value, now=None: got.append(round(value, 3))
        if opp_with_rest:
            led.opportunistic.add(vl.CACHE_REST_NAME)
            orig = led.booked_mib

            def booked(phase="serve", with_scopes=True):  # the mutant deducts the rest from the learned value
                v = orig(phase, with_scopes)
                return v + (led.scopes.get(vl.CACHE_REST_NAME, 0.0) if not with_scopes else 0.0)

            led.booked_mib = booked
        led.watch("decode", force=True)
        return got, led

    off, _l0 = learned("0")
    on, led = learned("1")
    assert led.scopes.get(vl.CACHE_REST_NAME, 0) > 0  # the rest is booked ...
    assert on == off  # ... and the remainder learns the same value

    def check():
        mut, _l = learned("1", opp_with_rest=True)
        assert mut == off

    _red(check)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 4. scheduler-thread cost: the per-tick room prediction prices through the memoised chunk-fit price (bit-identical)
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_room_for_rows_prices_like_effective_need_bytes(monkeypatch):
    from flliper.srt import formhp_kv_elastic as KE

    monkeypatch.setattr(cf, "_pool_credit", lambda rows: 0)
    monkeypatch.setattr(cf, "_kv_staging", lambda rows: 77 * MIB)
    fit = cf.ChunkFit(16384, 64)
    fit.sample = (4096, 3670 * MIB)
    fit._avail = 2000 * MIB

    class _Ar:
        slots_boot = 10

        def mapped(self, n):
            return 1 << 40

    class _Ex:
        arena = _Ar()
        transient = 0

    want = cf.effective_need_bytes(8192, fit.sample, mib_per_row=fit.demand_mib_per_row, fit=fit.demand_fit())
    got = KE._room_for_rows(fit, _Ex(), 8192)
    assert got == want - (2000 - cf.NEAR_OOM_MIB) * MIB
    # the memo is filled once: a second tick does not re-price the raw terms
    calls = []
    orig = cf._effective_raw
    monkeypatch.setattr(cf, "_effective_raw", lambda *a, **k: calls.append(1) or orig(*a, **k))
    fit._need_key = None
    KE._room_for_rows(fit, _Ex(), 8192)
    KE._room_for_rows(fit, _Ex(), 8192)
    assert len(calls) == 1


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 5. instrument I1 (paket10-fragmentierung-1103 step 0): the pass's active-bytes peak survives a foreign re-base
# ---------------------------------------------------------------------------------------------------------------------------------------------
class _StatCuda:
    alloc = reserved = active = 0
    pa = pr = pact = 0

    @classmethod
    def max_memory_allocated(cls, *a, **k):
        return cls.pa

    @classmethod
    def max_memory_reserved(cls, *a, **k):
        return cls.pr

    @classmethod
    def reset_peak_memory_stats(cls, *a, **k):
        cls.pa, cls.pr, cls.pact = cls.alloc, cls.reserved, cls.active

    @classmethod
    def memory_stats(cls):
        return {"active_bytes.all.peak": cls.pact, "active_bytes.all.current": cls.active, "allocated_bytes.all.current": cls.alloc}


def test_i1_active_peak_is_folded_across_a_foreign_rebase():
    from flliper.srt import formhp_peak_watch as PW

    c = _StatCuda
    c.alloc = c.reserved = c.active = 1000 * MIB
    w = PW.open_watch(c, track_active=True)
    c.pa, c.pact = 1800 * MIB, 2600 * MIB  # the pass: tensors to +800, active (incl. pending frees) to +1600
    c.reset_peak_memory_stats()  # another component re-bases mid-pass
    assert PW.read_active(w, c) == 2600 * MIB and PW.read(w, c)[0] == 1800 * MIB
    PW.close(w)
    plain = PW.open_watch(c)
    assert PW.read_active(plain, c) == 0  # untracked watches cost nothing and read nothing
    PW.close(plain)
