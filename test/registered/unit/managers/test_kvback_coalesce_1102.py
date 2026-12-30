"""kvback-coalesce-1102: the KV row cap filters a FREE incrementally, the full one-owner settle runs coalesced.

Specimen (boot ..._6237a6311d_1102_205826, py-spy stall_212202): an eviction storm in ``load_back`` freed tree nodes one by one; every
free ran ``KvRowCap._apply`` -> ``_publish`` -> ``_settle_free_lists`` + ``_settle_free_list_overlap`` (full-list ``torch.isin`` and host
copies of both free lists, per free) -- LOOP-ITER-SLOW iter=34344 sched_ms=7905, the next prefill pass queue_ms=8312.

What must not change (W36/W37 -- the idle census caught three bugs here): after every free the lists hold no id above the cap, no id
twice (free / release / withheld), ``available + withheld + live == total``; and the state is the OLD path's state bit for bit
(``FLLIPER_KV_CAP_INCREMENTAL=0`` is the old per-free ``_apply`` + ``_publish``, kept as the reference).
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

import os
import random
import time
import unittest
from contextlib import contextmanager
from unittest import mock

import torch

from flliper.srt import feature_effect as fe
from flliper.srt.managers import kv_backing_relief as kbr
from flliper.srt.managers.kv_backing_relief import KvRowCap, settle_pending_caps
from flliper.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from flliper.srt.mem_cache.allocator.token import TokenToKVPoolAllocator


@contextmanager
def _env(**kv):
    old = {k: os.environ.get(k) for k in kv}
    try:
        for k, v in kv.items():
            os.environ[k] = str(v)
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _paged(num_pages: int, page: int, need_sort: bool) -> PagedTokenToKVPoolAllocator:
    return PagedTokenToKVPoolAllocator(size=num_pages * page, page_size=page, dtype=torch.int64, device="cpu", kvcache=None,
                                       need_sort=need_sort)


def _ids(t) -> list:
    return [] if t is None else [int(x) for x in t.tolist()]


def _check_invariants(tc, alloc, cap: KvRowCap, live_pages: set, num_pages: int, why: str) -> None:
    free, rel, held = _ids(alloc.free_pages), _ids(alloc.release_pages), _ids(cap._withheld)
    every = free + rel + held + sorted(live_pages)
    tc.assertEqual(len(every), len(set(every)), f"{why}: an id has two owners")
    tc.assertEqual(sorted(every), list(range(1, num_pages + 1)), f"{why}: available + withheld + live != total")
    tc.assertFalse([p for p in free + rel if p > cap.cap], f"{why}: an id above the cap is in a free list")
    page = max(1, int(alloc.page_size))
    tc.assertEqual(alloc.residency_withheld_slots, len(held) * page, f"{why}: published withheld count is stale")


class _Twin:
    """The same allocator twice: A runs the incremental path, B the old per-free full path (the reference)."""

    def __init__(self, num_pages: int, page: int, need_sort: bool):
        self.a, self.b = _paged(num_pages, page, need_sort), _paged(num_pages, page, need_sort)
        self.ca, self.cb = KvRowCap(self.a), KvRowCap(self.b)
        self.page = page

    def run(self, which: str, fn):
        with _env(FLLIPER_KV_CAP_INCREMENTAL="1" if which == "a" else "0"):
            return fn(self.a if which == "a" else self.b)

    def both(self, fn):
        return self.run("a", fn), self.run("b", fn)


class TestBitIdenticalToTheOldPath(unittest.TestCase):
    def _scenario(self, need_sort: bool, seed: int):
        rnd = random.Random(seed)
        NP, P = 512, 4
        tw = _Twin(NP, P, need_sort)
        live = {}  # handle -> token index tensor
        k = 0

        def alloc_n(n):
            nonlocal k
            ra, rb = tw.both(lambda al: al.alloc(n * P))
            self.assertTrue((ra is None) == (rb is None))
            if ra is None:
                return
            self.assertTrue(torch.equal(ra, rb), "allocations diverged")
            live[k] = ra
            k += 1

        for _ in range(60):
            alloc_n(rnd.randint(1, 6))
        cap = 300
        tw.ca.engage(cap)
        tw.cb.engage(cap)
        for step in range(400):
            if live and rnd.random() < 0.6:
                h = rnd.choice(sorted(live))
                idx = live.pop(h)
                tw.both(lambda al: al.free(idx))
            else:
                alloc_n(rnd.randint(1, 4))
            if need_sort and rnd.random() < 0.1:
                tw.both(lambda al: al.merge_and_sort_free())
            a, b = tw.a, tw.b
            self.assertTrue(torch.equal(a.free_pages, b.free_pages), f"step {step}: free_pages differ")
            self.assertTrue(torch.equal(a.release_pages, b.release_pages), f"step {step}: release_pages differ")
            self.assertEqual(_ids(tw.ca._withheld), _ids(tw.cb._withheld), f"step {step}: withheld differs (order included)")
            live_pages = {int(t) // P for v in live.values() for t in v.tolist()}
            _check_invariants(self, a, tw.ca, live_pages, NP, f"A step {step}")
            _check_invariants(self, b, tw.cb, live_pages, NP, f"B step {step}")
        settle_pending_caps(tw.a)
        tw.ca.release()
        tw.cb.release()
        self.assertTrue(torch.equal(tw.a.free_pages, tw.b.free_pages))
        self.assertTrue(torch.equal(tw.a.release_pages, tw.b.release_pages))

    def test_paged_free_list(self):
        for seed in range(3):
            self._scenario(False, seed)

    def test_paged_release_buffer(self):
        for seed in range(3):
            self._scenario(True, seed)

    def test_token_allocator(self):
        a = TokenToKVPoolAllocator(size=256, dtype=torch.int64, device="cpu", kvcache=None, need_sort=False)
        b = TokenToKVPoolAllocator(size=256, dtype=torch.int64, device="cpu", kvcache=None, need_sort=False)
        xs = [a.alloc(16) for _ in range(16)]
        ys = [b.alloc(16) for _ in range(16)]
        ca, cb = KvRowCap(a), KvRowCap(b)
        ca.engage(100)
        cb.engage(100)
        for i in (15, 3, 9, 0, 12, 7):
            with _env(FLLIPER_KV_CAP_INCREMENTAL="1"):
                a.free(xs[i])
            with _env(FLLIPER_KV_CAP_INCREMENTAL="0"):
                b.free(ys[i])
            self.assertTrue(torch.equal(a.free_pages, b.free_pages))
            self.assertEqual(_ids(ca._withheld), _ids(cb._withheld))
            self.assertEqual(a.residency_withheld_slots, b.residency_withheld_slots)


class TestTheSettleIsCoalesced(unittest.TestCase):
    """The cost the specimen paid: one full settle per free above the cap. Red on the old path (FLLIPER_KV_CAP_INCREMENTAL=0)."""

    N = 40

    def _count_settles(self, incremental: str) -> int:
        NP, P = 2048, 4
        al = _paged(NP, P, False)
        hs = [al.alloc(P) for _ in range(NP)]  # every page live, one node per page
        cap = KvRowCap(al)
        cap.engage(NP // 2)
        calls = []
        orig = KvRowCap._settle_free_lists

        def spy(self_):
            calls.append(1)
            return orig(self_)

        with mock.patch.object(KvRowCap, "_settle_free_lists", spy), \
                _env(FLLIPER_KV_CAP_INCREMENTAL=incremental, FLLIPER_KV_CAP_SETTLE_MS="60000"):
            for h in hs[-self.N:]:     # N frees, each above the cap (the storm)
                al.free(h)
        return len(calls)

    def test_incremental_settles_at_most_once_per_window(self):
        self.assertLessEqual(self._count_settles("1"), 1)

    def test_old_path_settled_on_every_free_reference(self):
        # documents the specimen's mechanism; the incremental path must stay below it
        self.assertEqual(self._count_settles("0"), self.N)

    def test_frees_below_the_cap_touch_no_list(self):
        al = _paged(256, 4, False)
        hs = [al.alloc(4) for _ in range(256)]
        cap = KvRowCap(al)
        cap.engage(200)
        with mock.patch.object(torch, "isin", side_effect=AssertionError("isin on a free below the cap")):
            for h in hs[:50]:
                al.free(h)
        self.assertEqual(cap.withheld, 0)
        self.assertFalse(getattr(cap, "_settle_due", False))


class TestTheZeroReadPath(unittest.TestCase):
    def test_paged_free_above_the_cap_reads_no_list(self):
        al = _paged(256, 4, False)
        hs = [al.alloc(4) for _ in range(256)]
        cap = KvRowCap(al)
        cap.engage(128)
        with mock.patch.object(torch, "isin", side_effect=AssertionError("generic isin path taken")), \
                _env(FLLIPER_KV_CAP_SETTLE_MS="60000"):
            cap._settle_t = time.perf_counter()   # keep the coalesced settle (it does read) out of this window
            for h in hs[200:230]:
                al.free(h)
        self.assertEqual(sorted(_ids(cap._withheld)), list(range(201, 231)))
        self.assertFalse([p for p in _ids(al.free_pages) if p > 128])

    def test_a_list_changing_listener_before_forces_the_generic_path(self):
        # two caps on one allocator (cap 300 registered first, then cap 250): the second must not assume the layout
        def build():
            al = _paged(512, 4, False)
            hs = [al.alloc(4) for _ in range(512)]
            c1, c2 = KvRowCap(al), KvRowCap(al)
            c1.engage(300)
            c2.engage(250)
            return al, hs, c1, c2

        a, ha, a1, a2 = build()
        b, hb, b1, b2 = build()
        self.assertEqual(a2._front_layout(), None)
        self.assertEqual(a1._front_layout(), "free_pages")
        for i in (400, 260, 10, 290, 511, 251, 100):
            with _env(FLLIPER_KV_CAP_INCREMENTAL="1"):
                a.free(ha[i])
            with _env(FLLIPER_KV_CAP_INCREMENTAL="0"):
                b.free(hb[i])
            self.assertTrue(torch.equal(a.free_pages, b.free_pages))
            self.assertEqual(_ids(a1._withheld), _ids(b1._withheld))
            self.assertEqual(_ids(a2._withheld), _ids(b2._withheld))

    def test_an_instance_wrapped_free_forces_the_generic_path(self):
        al = _paged(64, 4, False)
        cap = KvRowCap(al)
        cap.engage(32)
        self.assertEqual(cap._front_layout(), "free_pages")
        orig = al.free
        al.free = lambda idx: orig(idx)
        self.assertIsNone(cap._front_layout())


class TestTheBeltStillCatches(unittest.TestCase):
    def test_a_stray_above_the_cap_without_a_free_event_is_taken_at_the_settle(self):
        al = _paged(64, 4, False)
        hs = [al.alloc(4) for _ in range(64)]
        cap = KvRowCap(al)
        cap.engage(32)
        with _env(FLLIPER_KV_CAP_SETTLE_MS="60000"):
            al.free(hs[50])            # incremental take + first settle
            # a foreign path puts page 61 into the list without notifying (the class W36 hunted)
            live61 = hs.pop(60)
            al.free_pages = torch.cat((torch.tensor([61]), al.free_pages))
            al.free(hs[40])            # within the window: no settle yet
            self.assertIn(61, _ids(al.free_pages))
            self.assertTrue(cap._settle_due)
            self.assertEqual(settle_pending_caps(al), 1)  # the idle point forces it
        self.assertNotIn(61, _ids(al.free_pages))
        self.assertIn(61, _ids(cap._withheld))
        self.assertEqual(al.residency_withheld_slots, cap.withheld * 4)
        self.assertFalse(cap._settle_due)
        del live61

    def test_foreign_free_release_overlap_is_settled_like_publish(self):
        al = _paged(64, 4, True)
        hs = [al.alloc(4) for _ in range(64)]
        cap = KvRowCap(al)
        cap.engage(32)
        al.free(hs[10])
        al.merge_and_sort_free()
        al.release_pages = torch.cat((torch.tensor([11]), al.release_pages))  # page 11 in both lists (W37-A)
        with _env(FLLIPER_KV_CAP_SETTLE_MS="60000"):
            al.free(hs[50])
            al.free(hs[51])
            settle_pending_caps(al)
        self.assertNotIn(11, _ids(al.release_pages))
        self.assertIn(11, _ids(al.free_pages))

    def test_the_settle_window_elapses_during_a_storm(self):
        al = _paged(64, 4, False)
        hs = [al.alloc(4) for _ in range(64)]
        cap = KvRowCap(al)
        cap.engage(32)
        with _env(FLLIPER_KV_CAP_SETTLE_MS="0"):
            al.free(hs[50])
            al.free(hs[51])
        self.assertFalse(cap._settle_due, "a zero window settles on every free above the cap")

    def test_unknown_event_shape_takes_the_full_scan(self):
        al = _paged(64, 4, False)
        hs = [al.alloc(4) for _ in range(64)]
        cap = KvRowCap(al)
        cap.engage(32)
        al.free_pages = torch.cat((torch.tensor([60]), al.free_pages))
        hs.pop(59)
        cap._on_free(None)
        self.assertNotIn(60, _ids(al.free_pages))
        self.assertIn(60, _ids(cap._withheld))

    def test_clear_after_incremental_frees_recomputes(self):
        al = _paged(64, 4, False)
        hs = [al.alloc(4) for _ in range(64)]
        cap = KvRowCap(al)
        cap.engage(32)
        for h in hs[40:]:
            al.free(h)
        al.clear()
        self.assertEqual(cap.withheld, 32)
        self.assertEqual(sorted(_ids(cap._withheld)), list(range(33, 65)))
        self.assertFalse(cap._settle_due)


class TestWritersWithoutAFreeEvent(unittest.TestCase):
    """Review 81: ids that enter a list without a free (grow_size's fresh ids, restore_state's backup, return_tail_pages) must not
    stay allocatable until some unrelated free; and a forced settle scans even with nothing pending."""

    def _capped(self, num_pages=64, cap_page=32):
        al = _paged(num_pages, 4, False)
        hs = [al.alloc(4) for _ in range(num_pages)]
        cap = KvRowCap(al)
        cap.engage(cap_page)
        return al, hs, cap

    def _drain(self, al):
        got = []
        while True:
            x = al.alloc(4)
            if x is None:
                return got
            got.append(int(x[0]) // 4)

    def test_grow_size_above_the_cap_is_withheld_at_once(self):
        al, hs, cap = self._capped()
        for h in hs[:8]:
            al.free(h)                 # pages 1..8 free, below the cap
        al.grow_size(96 * 4)           # fresh pages 65..96, all above the cap
        self.assertFalse([p for p in _ids(al.free_pages) if p > 32], "fresh ids above the cap are allocatable")
        self.assertEqual(sorted(_ids(cap._withheld)), list(range(65, 97)))
        self.assertEqual(al.residency_withheld_slots, 32 * 4)
        self.assertFalse([p for p in self._drain(al) if p > 32])

    def test_grow_size_below_the_cap_stays_free(self):
        al, hs, cap = self._capped(64, 200)
        al.grow_size(96 * 4)
        self.assertEqual(sorted(_ids(al.free_pages)), list(range(65, 97)))
        self.assertEqual(cap.withheld, 0)

    def test_without_the_hook_the_fresh_ids_would_be_handed_out(self):
        # the defect review 81 named, reproduced with the hook silenced: the ids sit in the list until some free
        al, hs, cap = self._capped()
        with mock.patch.object(KvRowCap, "on_lists_rewritten", lambda self_: None):
            al.grow_size(96 * 4)
        self.assertTrue([p for p in _ids(al.free_pages) if p > 32])
        self.assertEqual(settle_pending_caps(al), 1)   # the forced idle scan catches them even with nothing pending
        self.assertFalse([p for p in _ids(al.free_pages) if p > 32])
        self.assertEqual(sorted(_ids(cap._withheld)), list(range(65, 97)))

    def test_restore_state_with_ids_above_the_cap(self):
        al = _paged(64, 4, False)
        hs = [al.alloc(4) for _ in range(64)]
        for h in hs[40:48]:
            al.free(h)                 # pages 41..48 free BEFORE the cap
        backup = al.backup_state()
        cap = KvRowCap(al)
        cap.engage(32)                 # 41..48 withheld
        al.restore_state((backup[0].clone(), backup[1].clone()))   # the backup puts 41..48 back into the list
        self.assertFalse([p for p in _ids(al.free_pages) if p > 32])
        held = _ids(cap._withheld)
        self.assertEqual(len(held), len(set(held)), "withheld twice")
        self.assertEqual(sorted(held), list(range(41, 49)))

    def test_forced_settle_scans_with_nothing_pending(self):
        al, hs, cap = self._capped()
        hs.pop(59)
        al.free_pages = torch.cat((torch.tensor([60]), al.free_pages))   # a foreign writer, no event, no flag
        self.assertFalse(getattr(cap, "_settle_due", False))
        self.assertFalse(cap.settle_pending())                           # unforced: nothing pending, nothing done
        self.assertIn(60, _ids(al.free_pages))
        self.assertTrue(cap.settle_pending(force=True))
        self.assertNotIn(60, _ids(al.free_pages))
        self.assertEqual(al.residency_withheld_slots, cap.withheld * 4)

    def test_idle_settle_with_nothing_to_do_changes_nothing(self):
        al, hs, cap = self._capped()
        for h in hs[:4]:
            al.free(h)
        before = (al.free_pages.clone(), al.release_pages.clone(), cap.withheld)
        with mock.patch.object(KvRowCap, "_publish", side_effect=AssertionError("settle without cause")):
            self.assertEqual(settle_pending_caps(al), 1)
        self.assertTrue(torch.equal(before[0], al.free_pages))
        self.assertEqual(before[2], cap.withheld)

    def test_return_tail_pages_notifies(self):
        from flliper.srt.pdflip import vision_rank_stage as vrs

        al, hs, cap = self._capped()
        res = mock.Mock(lo_page=50, hi_page=55)
        hs_keep = [h for i, h in enumerate(hs) if not (49 <= i <= 54)]
        vrs.return_tail_pages(al, res)
        self.assertFalse([p for p in _ids(al.free_pages) if p > 32])
        self.assertEqual(sorted(_ids(cap._withheld)), list(range(50, 56)))
        del hs_keep


class TestFeatureEffectLines(unittest.TestCase):
    def setUp(self):
        fe.reset_for_tests()
        self.t = [1000.0]
        self._clk = fe._clock
        fe._clock = lambda: self.t[0]

    def tearDown(self):
        fe._clock = self._clk
        fe.reset_for_tests()

    def test_kv_cap_free_line(self):
        al = _paged(256, 4, False)
        hs = [al.alloc(4) for _ in range(256)]
        cap = KvRowCap(al)
        cap.engage(128)
        fe.tick()
        for h in hs[-20:] + hs[:5]:
            al.free(h)
        self.t[0] += 61
        lines = [ln for ln in fe.tick() if "name=kv-cap-free" in ln]
        self.assertEqual(len(lines), 1)
        ln = lines[0]
        for part in ("metric=cap_filter_ms_per_free", "target=0.05", "frees=25", "above_cap_frees=20", "taken_ids=20",
                     "incremental=1", "verdict="):
            self.assertIn(part, ln)
        self.assertNotIn("physics=unknown", ln)

    def test_kv_back_move_line_specimen(self):
        from flliper.srt import formhp_kv_down as KD

        fe.tick()
        KD.observe_kv_back_move(4524.3, 3373, int(2687.9 * 2**20), 64, {"survey": 10.0, "exec": 4400.0, "sort": 3.0})
        self.t[0] += 61
        lines = [ln for ln in fe.tick() if "name=kv-back-move" in ln]
        self.assertEqual(len(lines), 1)
        ln = lines[0]
        self.assertIn("metric=ms_per_moved_page", ln)
        self.assertIn("p90=1.34", ln)
        self.assertIn("verdict=IMPL_GAP", ln)
        self.assertIn("moves=1 pages=3373", ln)
        self.assertIn("exec=4400/4400/4400", ln)
        self.assertIn("physics_src=index_64_ids", ln)
        self.assertIn("physics_ms_per_page=0.00125", ln)
        f = fe.Feature(fe.Hypothesis("x", "m", 0.05, None), counters={"pages": 3373, "moves": 1, "page_size": 64,
                                                                      "bytes": int(2687.9 * 2**20)})
        phys, _src = KD._kv_back_move_physics(f, 60.0)
        self.assertTrue(0.0005 < phys < 0.005, phys)   # ~0.2 us of index memcpy + 0.8 MiB at 800 GB/s ~ 1 us

    def test_no_move_no_line(self):
        from flliper.srt import formhp_kv_down as KD

        fe.tick()
        KD.observe_kv_back_move(10.0, 0, 0, 64, {})
        self.t[0] += 61
        self.assertFalse([ln for ln in fe.tick() if "name=kv-back-move" in ln])


class TestCostOnTheSpecimenScale(unittest.TestCase):
    """Scale model of the specimen: 589824 tokens / page 64 = 9216 pages, cap at 327680 tokens (5120 pages), one free per page above
    the cap. On metal the free lists are DEVICE tensors, so every whole-list op below is a kernel and every host read of one a stream
    sync (the scheduler waits for the forward in flight): the old path did several per free, the incremental path does none. CPU wall
    time is printed for the record only -- CPU torch has no sync, so it cannot show what the card pays."""

    NP, P, CAP, N = 9216, 64, 5120, 300

    def _run(self, incremental: str):
        al = _paged(self.NP, self.P, False)
        hs = [al.alloc(self.P) for _ in range(self.NP)]
        for h in hs[:4000]:      # a populated free list below the cap, as in the specimen (the tree's cached leaves went first)
            al.free(h)
        cap = KvRowCap(al)
        cap.engage(self.CAP)
        big = 1000
        n = {"isin": 0, "to_host": 0, "any": 0, "mask_index": 0}
        real_isin, real_to, real_any, real_gi = torch.isin, torch.Tensor.to, torch.Tensor.any, torch.Tensor.__getitem__

        def isin(*a, **k):
            n["isin"] += 1
            return real_isin(*a, **k)

        def to(self_, *a, **k):
            if self_.numel() >= big and ("cpu" in a or k.get("device") == "cpu"):
                n["to_host"] += 1
            return real_to(self_, *a, **k)

        def any_(self_, *a, **k):
            if self_.numel() >= big:
                n["any"] += 1
            return real_any(self_, *a, **k)

        def gi(self_, key):
            if isinstance(key, torch.Tensor) and key.dtype == torch.bool and key.numel() >= big:
                n["mask_index"] += 1
            return real_gi(self_, key)

        frees = hs[self.CAP:self.CAP + self.N]
        with _env(FLLIPER_KV_CAP_INCREMENTAL=incremental, FLLIPER_FEATURE_EFFECT="0", FLLIPER_KV_CAP_SETTLE_MS="60000"), \
                mock.patch.object(torch, "isin", isin), mock.patch.object(torch.Tensor, "to", to), \
                mock.patch.object(torch.Tensor, "any", any_), mock.patch.object(torch.Tensor, "__getitem__", gi):
            cap._settle_t = time.perf_counter()   # the one coalesced settle of this window is not part of the per-free count
            t0 = time.perf_counter()
            for h in frees:
                al.free(h)
            ms = (time.perf_counter() - t0) * 1e3 / self.N
        return n, ms, al, cap

    def test_no_whole_list_op_per_free(self):
        new, ms_new, a, ca = self._run("1")
        old, ms_old, b, cb = self._run("0")
        print(f"KVBACK-COALESCE per free (N={self.N}, 9216 pages): incremental ops={new} cpu_ms={ms_new:.4f} | "
              f"old ops={old} cpu_ms={ms_old:.4f}")
        self.assertEqual(sum(new.values()), 0, new)
        self.assertGreaterEqual(old["isin"], self.N, old)              # the specimen's mechanism, per free
        self.assertGreaterEqual(old["to_host"], self.N, old)
        self.assertTrue(torch.equal(a.free_pages, b.free_pages))
        self.assertEqual(_ids(ca._withheld), _ids(cb._withheld))


if __name__ == "__main__":
    unittest.main()
