# SPDX-License-Identifier: Apache-2.0
"""formhp-arenaregrow-1029: FORMHP-ARENA-REGROW -- after a prefill the arena's way back is measured and named.

formb183k (f49a81e1a, boot_..._1029_063753, TP0): the owed step repaid "give 1264 MiB (was 1580) ... card free 1487
MiB pays 316", "give 1158 (was 1264) ... card free 1171 pays 106", then "keep 1158 ... card free 1065 MiB": the card sat at the
physical floor (near-OOM 400 + user reserve 640 = 1040) with 1158 MiB still owed and the arena at 143 of 156 slots/layer; the live
allocations had grown +777 MiB since before the first prefill (PDFLIP-VRAM-PEAK allocated 35474 -> 36251). CPU only, one file,
plain pytest, never -n.
"""

from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_arena_regrow as AR  # noqa: E402
from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

MIB = 1 << 20
SLOT = int(97.44 * MIB)  # one row on each of the 48 layers (formb176: 2.03 MiB per expert)


class _Arena:
    slots_boot = 156

    def mapped(self, k):
        return int(k) * SLOT


class _Torch:
    def __init__(self, alloc_mib, blocks):
        self.alloc = alloc_mib * MIB
        self.blocks = blocks  # [(address, size, frames, stream)]
        self.snapshots = 0
        outer = self

        class _Cuda:
            @staticmethod
            def memory_allocated():
                return outer.alloc

            @staticmethod
            def memory_reserved():
                return outer.alloc + 1300 * MIB

            @staticmethod
            def memory_snapshot():
                outer.snapshots += 1
                segs = []
                for addr, size, frames, stream in outer.blocks:
                    segs.append({"stream": stream, "segment_pool_id": (0, 0),
                                 "blocks": [{"address": addr, "size": size, "state": "active_allocated", "frames": frames}]})
                return segs if False else {"segments": segs}
        self.cuda = _Cuda()


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_ARENA_REGROW", raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_CACHE_PINS", "0")  # §26: the census's own snapshot thread only where a test asks for it
    AR.reset_for_tests()
    yield
    AR.reset_for_tests()


def _ex(k):
    return types.SimpleNamespace(k=k, arena=_Arena())


def test_repro_formb183k_the_card_at_the_floor_names_the_holders(caplog):
    t = _Torch(35474, [(1, 64 * MIB, [], 7)])
    AR.note_lend(t)
    t.alloc = 36251 * MIB  # after the prefill: +777 MiB live
    line = AR.note_owed(_ex(143), 1158 * MIB, 1065 * MIB, 1040 * MIB, 1054 * MIB, now=100.0, torch_mod=t)
    assert "slots/layer=143 of boot 156" in line and "owed=1158 MiB" in line and "card_free=1065 MiB" in line
    assert "payable_slots=0" in line and "no free VRAM to regrow into" in line
    assert "live growth since the first lend +777 MiB" in line and "general cache left 1054 MiB" in line


def test_free_above_the_floor_names_the_payable_slots():
    t = _Torch(35474, [])
    AR.note_lend(t)
    line = AR.note_owed(_ex(148), 618 * MIB, 1447 * MIB, 1040 * MIB, now=100.0, torch_mod=t)  # 183k
    assert "payable_slots=4" in line and "the owed step maps them" in line
    assert AR.regrowable_slots(1447 * MIB, 1040 * MIB, SLOT) == 4


def test_the_line_is_rate_limited_but_a_closed_hand_back_always_speaks():
    t = _Torch(35474, [])
    assert AR.note_owed(_ex(148), 618 * MIB, 1447 * MIB, 1040 * MIB, now=100.0, torch_mod=t)
    assert AR.note_owed(_ex(148), 618 * MIB, 1447 * MIB, 1040 * MIB, now=105.0, torch_mod=t) is None
    assert AR.note_owed(_ex(148), 618 * MIB, 1447 * MIB, 1040 * MIB, closed=True, now=106.0, torch_mod=t)
    assert AR.note_owed(_ex(148), 618 * MIB, 1447 * MIB, 1040 * MIB, now=121.5, torch_mod=t)


def test_the_baseline_is_taken_once_per_boot():
    t = _Torch(35474, [(1, 8 * MIB, [], 7)])
    AR.note_lend(t)
    t.alloc = 36000 * MIB
    AR.note_lend(t)
    assert t.snapshots == 1 and AR._STATE["alloc0"] == 35474 * MIB and AR._STATE["lends"] == 2


def test_growth_after_the_settle_names_the_blocks_born_during_the_lend(caplog):
    t = _Torch(35474, [(1, 8 * MIB, [], 7)])
    AR.note_lend(t)
    fr = [{"filename": "/opt/src/python/flliper/srt/models/qwen4_exp.py", "line": 2921, "name": "dflash_completed_layer_capture"}]
    t.blocks += [(2, 200 * MIB, fr, 7), (3, 100 * MIB, fr, 7), (4, 64 * MIB, [], 9)]
    AR.note_prefill(now=100.0)
    AR.note_owed(_ex(143), 1158 * MIB, 1065 * MIB, 1040 * MIB, now=105.0, torch_mod=t)
    assert not AR._STATE["growth_done"]  # a prefill 5 s ago: not settled
    AR.note_owed(_ex(143), 1158 * MIB, 1065 * MIB, 1040 * MIB, closed=True, now=111.0, torch_mod=t)
    assert AR._STATE["growth_done"]
    assert "GROWTH live blocks born during the lend and still alive: 364 MiB in 3 block(s)" in caplog.text
    assert "site=flliper/srt/models/qwen4_exp.py:2921 dflash_completed_layer_capture mib=300.0 blocks=2 stream=7" in caplog.text
    assert "mib=8.0" not in caplog.text  # the baseline block is not growth
    n = t.snapshots
    AR.note_owed(_ex(143), 1158 * MIB, 1065 * MIB, 1040 * MIB, closed=True, now=200.0, torch_mod=t)
    assert t.snapshots == n  # once per boot


def test_switch_off_no_line_no_snapshot(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_ARENA_REGROW", "0")
    t = _Torch(35474, [])
    AR.note_lend(t)
    assert t.snapshots == 0
    assert AR.note_owed(_ex(143), 1158 * MIB, 1065 * MIB, 1040 * MIB, closed=True, torch_mod=t) is None


def test_an_owed_wait_in_the_chunk_room_emits_the_line(monkeypatch):
    got = []
    monkeypatch.setattr(AR, "note_owed", lambda ex, owed, free, floor, cache_left=None, **k: got.append((owed, free, floor)))
    monkeypatch.setattr(cf, "user_reserve_bytes", lambda: 640 * MIB)
    monkeypatch.setattr(cf, "LEND_KEEP_OOM_STEP_MIB", 0)
    f = cf.ChunkFit(16384, 64)
    ex = types.SimpleNamespace(k=143, room_owed=False)
    f._room_wait(1158 * MIB, 0, 16384, 0, 1065 * MIB, 1408 * MIB, 400 * MIB, 512 * MIB, 0, "prefill-done", ex)
    assert got == [(1158 * MIB, 1065 * MIB, 1040 * MIB)] and ex.room_owed
    f._room_wait(1158 * MIB, 4096, 64, 4066, 1065 * MIB, 1408 * MIB, 400 * MIB, 512 * MIB, 0, "prefill", ex)
    assert len(got) == 1  # a room still in use is no owed rest


def test_the_first_lend_and_the_long_prefill_reach_the_instrument():
    import inspect

    src = inspect.getsource(cf.ChunkFit.room) + inspect.getsource(cf.ChunkFit._lend_landed)  # since c067c12a7 the "lend" call lives in _lend_landed
    assert '_arena_regrow("lend")' in src and '_arena_regrow("prefill")' in src


# ---------------------------------------------------------------------------------------------------------------------------
# RING DROP: the cold stream's deep prefill ring stayed allocated through the decode after the last long prefill
#    (ColdStream._ring is dropped only by ColdStream.end_round from a ROUTED prefill window; decode never calls it)
# ---------------------------------------------------------------------------------------------------------------------------

class _Cs:
    def __init__(self, groups=4, mib_each=84):
        import torch

        self._ring = [(torch.empty(mib_each * MIB // 2, dtype=torch.uint8), torch.empty(mib_each * MIB // 2, dtype=torch.uint8))
                      for _ in range(groups)]
        self.ended = 0

    def end_round(self):
        self.ended += 1
        self._ring = None


def _rt(monkeypatch, cs):
    from flliper.srt import formhp_worker_forward as WF

    monkeypatch.setattr(WF, "get_formhp_host_runtime", lambda: types.SimpleNamespace(cold_stream=cs))


def test_repro_formb183k_the_prefill_ring_goes_with_the_lend(monkeypatch):
    """RED on f49a81e1a: no give-back dropped the ring; it lived until the next routed (small) prefill window."""
    cs = _Cs(groups=8, mib_each=84)  # ~675 MiB, the CHUNK-FIT "ring 675" of an 8k+ chunk
    _rt(monkeypatch, cs)
    mib = cf.drop_prefill_ring()
    assert cs.ended == 1 and cs._ring is None and abs(mib - 8 * 84) < 1e-6
    assert cf.drop_prefill_ring() == 0.0  # nothing held: no second end_round
    assert cs.ended == 1


def test_ring_drop_switch_off_keeps_the_ring(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PF_RING_DROP", "0")
    cs = _Cs()
    _rt(monkeypatch, cs)
    assert cf.drop_prefill_ring() == 0.0 and cs.ended == 0 and cs._ring is not None


def test_ring_is_kept_while_a_side_read_forwards(monkeypatch):
    """formhp-restore-1030: a read forwarding on the pdconc side thread uses the same cold stream -- no drop under it."""
    from flliper.srt import formhp_pdconc_tsafe as TS

    cs = _Cs()
    _rt(monkeypatch, cs)
    monkeypatch.setattr(TS, "side_inflight", lambda: 1)
    before = cf.RING_DROP["side_skips"]
    assert cf.drop_prefill_ring() == 0.0 and cs.ended == 0 and cs._ring is not None
    assert cf.RING_DROP["side_skips"] == before + 1
    monkeypatch.setattr(TS, "side_inflight", lambda: 0)
    assert cf.drop_prefill_ring() > 0.0 and cs.ended == 1


def test_no_host_runtime_is_no_error(monkeypatch):
    from flliper.srt import formhp_worker_forward as WF

    def missing():
        raise RuntimeError("no FormhpHostRuntime")
    monkeypatch.setattr(WF, "get_formhp_host_runtime", missing)
    assert cf.drop_prefill_ring() == 0.0


def test_the_give_back_after_the_last_long_prefill_drops_the_ring():
    import inspect

    src = inspect.getsource(cf)
    assert "prefill-done" in cf._PFREL_CAUSES
    # both ways of the give-back drop it before the empty_cache that returns its segments: on this thread, and handed to the side thread (whose post carries that call)
    for drop, then in (("self._ring_mib_dropped = drop_prefill_ring()", "torch.cuda.empty_cache()"), ("_rd_p = drop_prefill_ring()", "_hbs.post({")):
        i = src.index(drop)
        asked, done = src.rindex("if cause in _PFREL_CAUSES:", 0, i), src.index(then, i)
        assert "\n    def " not in src[asked:done], (drop, "the three stand in one function")
    assert "prefill ring dropped" in src


# -- §26 (230dk: "card_free=1041 MiB floor=400 MiB payable_slots=5 ... the owed step maps them" for 40 min while the
#    give-back kept 1408 MiB = line 400 + decode cache 512 + side 496 and the owed step went 128 MiB below it: nothing was mapped) -------
def test_the_line_prices_the_slots_against_the_give_backs_keep(monkeypatch):
    got = []
    monkeypatch.setattr(AR, "note_owed", lambda ex, owed, free, floor, cache_left=None, **k: got.append((free, floor, k.get("floor_why"))))
    monkeypatch.setattr(cf, "user_reserve_bytes", lambda: 0)
    monkeypatch.setattr(cf, "LEND_KEEP_OOM_STEP_MIB", 0)
    f = cf.ChunkFit(16384, 64)
    ex = types.SimpleNamespace(k=119, room_owed=False)
    f._gb_keep = (1041 * MIB - 60 * MIB, "owed-step")      # the decision's budget: 60 MiB (less than one 114-MiB slot)
    f._room_wait(2398 * MIB, 0, 16384, 0, 1041 * MIB, 1408 * MIB, 400 * MIB, 512 * MIB, 0, "prefill-done", ex)
    assert got == [(1041 * MIB, 981 * MIB, "the give-back's keep (owed-step; keep 1408 MiB, physical line 400 MiB)")]
    assert f._gb_keep is None                               # consumed: a later wait without a decision falls back to the line
    f._room_wait(2398 * MIB, 0, 16384, 0, 1041 * MIB, 1408 * MIB, 400 * MIB, 512 * MIB, 0, "prefill-done", ex)
    assert got[-1] == (1041 * MIB, 400 * MIB, "near-OOM + user reserve")


def test_a_keep_floor_names_no_payable_slot_and_says_why():
    t = _Torch(35474, [])
    AR.note_lend(t)
    line = AR.note_owed(_ex(119), 2398 * MIB, 1041 * MIB, 981 * MIB, now=100.0, torch_mod=t,
                        floor_why="the give-back's keep (owed-step; keep 1408 MiB, physical line 400 MiB)")
    assert "payable_slots=0" in line and "the give-back's keep (owed-step" in line and "the owed step maps them" not in line


# -- §26 (2a) FORMHP-CACHE-PINS --------------------------------------------------------------------------------------------------------
def _fr(path, line, name):
    return [{"filename": f"/x/python/flliper/{path}", "line": line, "name": name}]


def _pins_snapshot():
    return [
        # 230dk: one stream holds 625 MiB free beside a live block (no whole segment) -- the mamba states load
        {"address": 0x1000, "total_size": 845 * MIB, "stream": 11, "segment_pool_id": (0, 0), "blocks": [
            {"state": "active_allocated", "size": 220 * MIB, "frames": _fr("srt/mem_cache/pool_host/arena_mamba_pool.py", 901, "_load_states_all_layers")},
            {"state": "inactive", "size": 625 * MIB}]},
        {"address": 0x2000, "total_size": 70 * MIB, "stream": 12, "segment_pool_id": (0, 0), "blocks": [
            {"state": "active_allocated", "size": 40 * MIB, "frames": _fr("srt/speculative/dflash_worker_v2.py", 2698, "_selector_sampling_accept")},
            {"state": "active_allocated", "size": 2 * MIB, "frames": _fr("srt/x.py", 1, "small")},
            {"state": "inactive", "size": 28 * MIB}]},
        {"address": 0x3000, "total_size": 8 * MIB, "stream": 12, "segment_pool_id": (0, 0), "blocks": [
            {"state": "active_allocated", "size": 2 * MIB, "frames": []}, {"state": "inactive", "size": 6 * MIB}]},   # below min_free
        {"address": 0x4000, "total_size": 300 * MIB, "stream": 13, "segment_pool_id": (0, 0), "blocks": [
            {"state": "inactive", "size": 300 * MIB}]},                                                                   # whole free
        {"address": 0x5000, "total_size": 763 * MIB, "stream": 11, "segment_pool_id": (1, 3), "blocks": [
            {"state": "inactive", "size": 763 * MIB}]},                                                                   # graph pool
    ]


def test_the_census_names_the_split_free_and_its_holders():
    lines = AR.pins_census(_pins_snapshot())
    head = lines[0]
    assert "split_free_mib=653 in 2 segment(s)" in head and "whole_free_mib=300" in head
    assert "held_by(site:split_mib/segments)=flliper/srt/mem_cache/pool_host/arena_mamba_pool.py:901@_load_states_all_layers:625/1," in head
    assert "dflash_worker_v2.py:2698@_selector_sampling_accept:28/1" in head
    assert "private_pools_free(pool:mib/segments)=(1, 3):763/1" in head
    assert len(lines) == 3 and "seg=0x1000 stream=11 size_mib=845 split_free_mib=625 live=1 live_mib=220.0" in lines[1]
    assert "holders=flliper/srt/speculative/dflash_worker_v2.py:2698@_selector_sampling_accept:40.0,flliper/srt/x.py:1@small:2.0" in lines[2]


def test_the_census_runs_once_per_interval_off_the_caller(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CACHE_PINS", "1")
    seen = []
    t = types.SimpleNamespace(cuda=types.SimpleNamespace(memory_snapshot=lambda: (seen.append(1), _pins_snapshot())[1]))
    assert AR.maybe_pins(1000.0, t, sync=True) and seen == [1]
    assert not AR.maybe_pins(1030.0, t, sync=True)                 # within PINS_EVERY_S
    assert AR.maybe_pins(1061.0, t, sync=True) and seen == [1, 1]
    monkeypatch.setenv("FLLIPER_FORMHP_CACHE_PINS", "0")
    assert not AR.maybe_pins(2000.0, t, sync=True)


def test_a_settled_owed_rest_starts_the_census(monkeypatch):
    calls = []
    monkeypatch.setattr(AR, "maybe_pins", lambda now, t=None, **k: calls.append(now))
    t = _Torch(35474, [])
    AR.note_lend(t)
    AR.note_prefill(now=95.0)
    AR.note_owed(_ex(143), 1158 * MIB, 1065 * MIB, 1040 * MIB, now=100.0, torch_mod=t)   # 5 s after a prefill: not settled
    assert calls == []
    AR.note_owed(_ex(143), 1158 * MIB, 1065 * MIB, 1040 * MIB, closed=True, now=106.0, torch_mod=t)
    assert calls == [106.0]


def test_the_census_is_on_by_default(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_CACHE_PINS", raising=False)
    assert AR.pins_on()
