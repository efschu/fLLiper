# SPDX-License-Identifier: Apache-2.0
"""formhp-formstore-1117: the 1Cat FORM COPIES -- a form file built from real LANDs, the pinned ring in front of it, and the
V100 LAND that copies a record instead of converting the Marlin payload.

Pinned: (1) a LAND from the form copy writes the SAME arena bytes as the LAND from the Marlin payload (bit for bit, the real ``_write_slot`` /
``_check_slot`` on a CPU card); (2) a bad record / an expert without a record / an unreadable record lands through the conversion, in runs of
consecutive mailbox slots; (3) the ring: hits, LRU eviction, a slot a copy still reads is never a victim; (4) the header refuses a file of another
form / geometry / checkpoint / an unfinished build; (5) a crc mismatch is refused by name; (6) mutants: a store that hands out the wrong record,
a land path that ignores the store."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
import zlib
from unittest import mock

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_formhp_v100_land_block_1116 as LB  # noqa: E402  -- the CPU card / mailbox / payload fixtures of Z2R-5

G = LB.G
FS = LB._load("formhp_formstore_t1117", "formhp_formstore.py")
NE = LB.NE
ENV = {LB.TBLE: "1", "FLLIPER_FORMHP_V100_LAND_NOSYNC": "1", LB.SW: "1", LB.SWN: "3"}


def _build_file(path, ck, bad=(), complete=True, fingerprint="fp-test", geometry=None):
    """The form file of layer 0 the way formhp_formstore_build writes it: each expert LANDED by ``ingest_native`` on a card, its slot bytes copied out."""
    with mock.patch.dict(os.environ, ENV), LB._streams():
        card = LB._card(ck)
        table, rb, stride = FS.record_layout(card.form_fields())
        hdr = FS.make_header(FS.FORM_ONECAT, geometry or card.form_geometry(), table, rb, stride, 1, NE, fingerprint)
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
        os.ftruncate(fd, int(hdr["data_off"]) + NE * stride)
        FS.write_header(fd, hdr)
        crc = [0] * NE
        offs = {f["name"]: (f["offset"], f["nbytes"]) for f in table}
        for e in range(NE):
            slot = card.ingest_native(0, e, ck.experts[(0, e)])
            rec = bytearray(stride)
            for k in card.FORM_FIELD_ORDER:
                o, nb = offs[k]
                rec[o:o + nb] = card.arena[k][slot * LB.NSH:(slot + 1) * LB.NSH].contiguous().view(torch.uint8).reshape(-1).numpy().tobytes()
            crc[e] = zlib.crc32(bytes(rec[:rb])) & 0xFFFFFFFF
            os.pwrite(fd, bytes(rec), int(hdr["data_off"]) + e * stride)
        import array

        os.pwrite(fd, array.array("I", crc).tobytes(), int(hdr["crc_off"]))
        hdr["bad"] = [[0, int(e)] for e in bad]
        hdr["complete"] = complete
        FS.write_header(fd, hdr)
        os.close(fd)
        return table, card.form_geometry()


def _store(path, table, geo, ring_mib=64, **kw):
    return FS.FormStore(path, ring_mib, form=FS.FORM_ONECAT, geometry=geo, fields=table, fingerprint="fp-test", readers=2, log=lambda s: None, **kw)


class _Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "f.bin")
        self.ck = LB._Ckpt()
        self.table, self.geo = _build_file(self.path, self.ck)

    def tearDown(self):
        self.tmp.cleanup()

    def _land(self, experts, slots, store=None, mutate=None):
        with mock.patch.dict(os.environ, ENV), LB._streams():
            ing = LB._card(self.ck)
            pays = [LB._payload(self.ck.experts[(0, e)], False) for e in experts]
            peer = LB._peer(pays)
            io = LB._io(ing)
            io.form = store
            if mutate:
                mutate(ing, io)
            run = [(k, 0, e, s) for k, (e, s) in enumerate(zip(experts, slots))]
            io.begin_job(5)
            io.land_run(peer, run)
            io.end_job(5)
            return ing, io


class TestBitEquality(_Base):
    def test_form_land_equals_payload_land(self):
        ex, sl = [3, 0, 5, 1, 6, 2, 7], [0, 1, 2, 5, 4, 5, 6]   # slot 5 named twice: the second takes the first free row (the old path's choice)
        a, _ = self._land(ex, sl, store=None)
        b, io = self._land(ex, sl, store=_store(self.path, self.table, self.geo))
        self.assertIsNone(LB._same_arena(a, b))
        self.assertEqual(io._form_n["form"], len(ex))
        self.assertEqual(io._form_n["conv"], 0)
        self.assertEqual(sorted(b.owner[0].tolist()), sorted(a.owner[0].tolist()))
        self.assertEqual(int(b.stats.get("form", 0)), len(ex))
        self.assertEqual(b.ops.prepare, 0, "a form LAND must not run the conversion")


class TestRestGoesThroughConversion(_Base):
    def test_bad_record_and_runs(self):
        tmp2 = os.path.join(self.tmp.name, "g.bin")
        table, geo = _build_file(tmp2, self.ck, bad=(5, 1))
        ex, sl = [3, 5, 0, 1, 6], [0, 1, 2, 3, 4]
        seen = []

        def spy(ing, io):
            orig = io._land_run_conv

            def conv(peer, run):
                seen.append([int(it[0]) for it in run])
                return orig(peer, run)
            io._land_run_conv = conv

        a, _ = self._land(ex, sl, store=None)
        b, io = self._land(ex, sl, store=_store(tmp2, table, geo), mutate=spy)
        self.assertIsNone(LB._same_arena(a, b))
        self.assertEqual(io._form_n["form"], 3)
        self.assertEqual(seen, [[1], [3]], "the rest lands in runs of CONSECUTIVE mailbox slots")


class TestRing(_Base):
    def test_hits_lru_busy(self):
        st = _store(self.path, self.table, self.geo, ring_mib=6)   # two records fit
        self.assertEqual(st.n_slots, 2)
        r0 = st.get(0, 0)
        st.release_now(0, 0)
        st.get(0, 1)
        st.release_now(0, 1)
        st.get(0, 0)
        st.release_now(0, 0)                    # 0 is now the most recent, 1 the oldest
        self.assertEqual((st.stats["hits"], st.stats["misses"]), (1, 2))
        st.get(0, 2)
        st.release_now(0, 2)                    # evicts 1, not 0
        self.assertIn((0, 0), st.lru)
        self.assertNotIn((0, 1), st.lru)

        class _Ev:
            def __init__(self):
                self.waited = 0

            def query(self):
                return False

            def synchronize(self):
                self.waited += 1
        ev = _Ev()
        st.get(0, 0)
        st.release_after(0, 0, ev)              # 0 is read by a copy in flight: never the victim while another slot is free to take
        st.get(0, 3)
        st.release_now(0, 3)
        self.assertIn((0, 0), st.lru)
        self.assertEqual(ev.waited, 0)
        self.assertTrue(torch.equal(r0, st.get(0, 0)))
        st.release_now(0, 0)

    def test_all_busy_waits_for_the_oldest(self):
        st = _store(self.path, self.table, self.geo, ring_mib=6)
        evs = []

        class _Ev:
            def __init__(self):
                self.waited = 0

            def query(self):
                return False

            def synchronize(self):
                self.waited += 1
        for e in (0, 1):
            st.get(0, e)
            evs.append(_Ev())
            st.release_after(0, e, evs[-1])
        st.get(0, 2)
        self.assertEqual(st.stats["busy_waits"], 1)
        self.assertEqual(evs[0].waited, 1)

    def test_record_bytes(self):
        st = _store(self.path, self.table, self.geo)
        with mock.patch.dict(os.environ, ENV), LB._streams():
            card = LB._card(self.ck)
            slot = card.ingest_native(0, 4, self.ck.experts[(0, 4)])
        v = st.views(st.get(0, 4))
        for k in card.FORM_FIELD_ORDER:
            self.assertTrue(torch.equal(v[k].view(torch.uint8), card.arena[k][slot * LB.NSH:(slot + 1) * LB.NSH].view(torch.uint8)), k)


class TestPrefetch(_Base):
    """formhp-formprefetch-1117: background reads fill the ring; the next get is a hit with the same bytes; the cap and held slots are respected."""

    def test_prefetch_then_hit(self):
        ref = _store(self.path, self.table, self.geo, ring_mib=16)
        want = ref.get(0, 2).clone()
        ref.release_now(0, 2)
        st = _store(self.path, self.table, self.geo, ring_mib=16)
        self.assertEqual(st.prefetch([(0, 2), (0, 3)], limit=8), 2)
        for k in list(st.inflight.values()):
            k.result()
        self.assertEqual(st.stats["prefetched"], 2)
        got = st.get(0, 2)
        self.assertTrue(torch.equal(got, want))
        st.release_now(0, 2)
        self.assertEqual((st.stats["misses"], st.stats["prefetch_hits"]), (2, 1))   # the two background reads, no read at the get
        self.assertEqual(st.prefetch([(0, 2)], limit=8), 0)                          # already in the ring

    def test_get_waits_for_the_running_read(self):
        st = _store(self.path, self.table, self.geo, ring_mib=16)
        st.prefetch([(0, 1)], limit=8)
        got = st.get(0, 1)            # may meet the read in flight: waits for it, never a second read
        self.assertIsNotNone(got)
        st.release_now(0, 1)
        self.assertEqual(st.stats["misses"], 1)
        self.assertNotIn(0, [v for v in st.busy.values() if v is FS._PREFETCHING])

    def test_cap_and_held_slots(self):
        st = _store(self.path, self.table, self.geo, ring_mib=6)   # two slots
        st.get(0, 0)                                                # held (not released)
        st.get(0, 1)                                                # held
        self.assertEqual(st.prefetch([(0, 2)], limit=8), 0)         # no slot free: no prefetch waits for a copy
        st.release_now(0, 0)
        st.release_now(0, 1)
        self.assertEqual(st.prefetch([(0, 2), (0, 3)], limit=1), 1)


class TestPrefetchVictims(_Base):
    """formhp-ringvictim-1124 (99): a prefetch call finds its victims in ONE walk over the LRU order per chunk (Z1C19: 5.3 s of the scheduler thread in
    ``_victim_nowait`` for the 6159 reads of a PF2b take-over, each walking past ~10 000 kept entries) -- the same choice as before: the oldest slot that
    is neither kept nor read by a copy; a kept record is never evicted by a prefetch."""

    def _full(self, ring_mib=12):
        st = _store(self.path, self.table, self.geo, ring_mib=ring_mib)
        have = [e for e in range(64) if st.has(0, e)]
        n = int(st.n_slots)
        self.assertGreaterEqual(len(have), n + 3, "the test file must hold more records than the ring has slots")
        for e in have[:n]:                               # the ring full, LRU order = have[:n]
            st.get(0, e)
            st.release_now(0, e)
        return st, have, n

    def test_the_oldest_not_kept_slots_go_and_a_kept_one_never(self):
        st, have, n = self._full()
        st.set_keep([(0, have[0]), (0, have[2])])        # the two oldest but one are kept
        new = [(0, e) for e in have[n:n + 2]]
        walks = []
        orig = st._victim_nowait
        st._victim_nowait = lambda *a, **k: walks.append(1) or orig(*a, **k)
        self.assertEqual(st.prefetch(new, limit=8), 2)
        for f in list(st.inflight.values()):
            f.result()
        self.assertEqual(walks, [])                      # no walk per key
        self.assertNotIn((0, have[1]), st.lru)           # the oldest not-kept ones went, in LRU order
        self.assertNotIn((0, have[3]), st.lru)
        for e in (have[0], have[2]):
            self.assertIn((0, e), st.lru)                # kept: never a prefetch's victim
        for k in new:
            self.assertIn(k, st.lru)
        self.assertEqual(st.stats["evicted"], 2)

    def test_everything_kept_or_held_starts_nothing_and_a_chunk_edge_changes_nothing(self):
        st, have, n = self._full()
        st.set_keep([(0, e) for e in have[:n]])
        self.assertEqual(st.prefetch([(0, have[n])], limit=8), 0)          # every slot kept: no prefetch evicts a kept record
        st.set_keep([(0, e) for e in have[1:n]])
        st.get(0, have[0])                                                  # the only not-kept record is held by a reader
        self.assertEqual(st.prefetch([(0, have[n])], limit=8), 0)
        st.release_now(0, have[0])
        st.set_keep([])
        with mock.patch.object(FS, "PREFETCH_CHUNK", 1):                    # one key a chunk: the candidates are rebuilt per key
            self.assertEqual(st.prefetch([(0, e) for e in have[n:n + 3]], limit=2), 2)       # the cap holds across chunks
        for f in list(st.inflight.values()):
            f.result()
        self.assertEqual(len(st.lru), n)


class TestReadyOrPrefetch(_Base):
    """formhp-xchg-ringwait-1120: the exchange never waits for a file read on the scheduler thread (P2B97: 0.86 ms per card order, 18.4 s of the scans' 38.8 s) --
    a record that is not in the ring is read in the background and the caller comes back; once it is there the lease reads no file."""

    def test_missing_records_are_read_in_the_background_and_the_lease_is_a_hit(self):
        import threading

        st = _store(self.path, self.table, self.geo, ring_mib=16)
        gate, real = threading.Event(), st._read_into
        st._read_into = lambda key, slot: (gate.wait(5.0), real(key, slot))[1]     # the file read takes its time (a 2.6 MiB record: ~1 ms)
        self.assertFalse(st.ready_or_prefetch([(0, 2), (0, 3)]))     # not in the ring: reads started, the caller does not wait
        self.assertEqual(len(st.inflight), 2)
        self.assertFalse(st.ready_or_prefetch([(0, 2), (0, 3)]))     # still being read: no second read, still no wait
        self.assertEqual(len(st.inflight), 2)
        futs = list(st.inflight.values())
        gate.set()
        for f in futs:
            f.result()
        self.assertTrue(st.ready_or_prefetch([(0, 2), (0, 3)]))      # there now
        m0 = st.stats["misses"]
        got = st.lease([(0, 2), (0, 3)])
        self.assertTrue(all(g is not None for g in got))
        self.assertEqual(st.stats["misses"], m0)                     # the lease read no file
        st.release_now(0, 2)
        st.release_now(0, 3)
        self.assertGreaterEqual(st.stats.get("ready_waits", 0), 1)

    def test_a_record_already_in_the_ring_needs_no_read(self):
        st = _store(self.path, self.table, self.geo, ring_mib=16)
        st.get(0, 1)
        st.release_now(0, 1)
        self.assertTrue(st.ready_or_prefetch([(0, 1)]))
        self.assertEqual(len(st.inflight), 0)

    def test_no_free_slot_is_not_ready_and_the_caller_comes_back(self):
        # nemochonk-1220 (r1): before, "no read can start" answered True and the caller's own BLOCKING read served the record on the scheduler thread
        # (or a RemoteHold spun up to 5 s); with the small ring sized from its need the answer is the truth -- not ready, counted, the caller comes back at
        # its next boundary (the holds end when the copies finish). A lease that finds the ring full anyway gets RingFull (a LookupError: a miss).
        st = _store(self.path, self.table, self.geo, ring_mib=6)     # two slots
        st.get(0, 0)                                                  # both held by copies in flight
        st.get(0, 1)
        self.assertFalse(st.ready_or_prefetch([(0, 2)]))
        self.assertEqual(st.stats["ready_full"], 1)
        self.assertEqual(len(st.inflight), 0)

    def test_a_bad_key_is_left_to_the_lease(self):
        st = _store(self.path, self.table, self.geo, ring_mib=16)
        self.assertTrue(st.ready_or_prefetch([(99, 0)]))
        self.assertEqual(st.lease([(99, 0)]), [None])


class TestBufferedLayers(_Base):
    """formhp-pf2b-vorrat-1123 (62): for one PF2b episode the store reads the layers its own reader warmed through the PAGE CACHE (the stage cards' rows coming
    back at the episode's end: Z1B87 / Z1B88 "LAYERBOUND SWITCH back ... back_ms=12874..21073", 10 450 rows from the NVMe at 1.1-1.3 GiB/s per card). Without
    the function -- the default, and every moment outside such an episode -- every read is O_DIRECT as before."""

    def test_a_layer_named_by_the_function_is_read_through_a_buffered_descriptor(self):
        import os as _os
        from unittest import mock

        st = _store(self.path, self.table, self.geo, ring_mib=16)
        seen = []
        real = _os.preadv

        def spy(fd, bufs, off):
            seen.append(fd)
            return real(fd, bufs, off)

        with mock.patch.object(FS.os, "preadv", spy):                # (the fixture's file holds ONE layer: 0)
            a = st.get(0, 0).clone()
            st.release_now(0, 0)
            self.assertEqual(seen, [st.fd])                         # no function: the store's own (O_DIRECT) descriptor
            self.assertIsNone(st._fd_buf)
            st.buffered_layers_fn = lambda: frozenset({0})
            b = st.get(0, 1).clone()
            st.release_now(0, 1)
            self.assertIsNotNone(st._fd_buf)
            self.assertEqual(seen[1:], [st._fd_buf])                # layer 0 is named: the buffered descriptor
            self.assertEqual(int(st.stats.get("buffered", 0)), 1)
            st.buffered_layers_fn = lambda: frozenset({7})
            c = st.get(0, 2).clone()
            st.release_now(0, 2)
            self.assertEqual(seen[-1], st.fd)                       # a layer the function does not name: O_DIRECT
            st.buffered_layers_fn = lambda: (_ for _ in ()).throw(RuntimeError("gone"))
            st.get(0, 3)
            st.release_now(0, 3)
            self.assertEqual(seen[-1], st.fd)                       # a function that fails: O_DIRECT, never an error of the read
            st.buffered_layers_fn = None
            st.get(0, 4)
            st.release_now(0, 4)
            self.assertEqual(seen[-1], st.fd)                       # the episode is over: as before
            self.assertEqual(int(st.stats.get("buffered", 0)), 1)
        # the bytes are the file's whichever descriptor read them
        st2 = _store(self.path, self.table, self.geo, ring_mib=16)
        self.assertTrue(bool((st2.get(0, 1) == b).all()) and bool((st2.get(0, 0) == a).all()) and bool((st2.get(0, 2) == c).all()))


class TestHeaderAndCrc(_Base):
    def test_refusals(self):
        with self.assertRaises(FS.FormStoreError):
            FS.FormStore(self.path, 64, form=FS.FORM_ONECAT, geometry=dict(self.geo, interleaved=True), fields=self.table, fingerprint="fp-test")
        with self.assertRaises(FS.FormStoreError):
            FS.FormStore(self.path, 64, form=FS.FORM_ONECAT, geometry=self.geo, fields=self.table, fingerprint="another")
        with self.assertRaises(FS.FormStoreError):
            FS.FormStore(self.path, 64, form="marlin", geometry=self.geo, fields=self.table, fingerprint="fp-test")
        p2 = os.path.join(self.tmp.name, "part.bin")
        _build_file(p2, self.ck, complete=False)
        with self.assertRaises(FS.FormStoreError):
            FS.FormStore(p2, 64, form=FS.FORM_ONECAT, geometry=self.geo, fields=self.table, fingerprint="fp-test")
        self.assertIsNotNone(FS.FormStore(p2, 64, form=FS.FORM_ONECAT, geometry=self.geo, fields=self.table, fingerprint="fp-test", require_complete=False))

    def test_crc_mismatch_is_refused(self):
        hdr = FS.read_header(self.path)
        fd = os.open(self.path, os.O_RDWR)
        os.pwrite(fd, b"\xff\xff", int(hdr["data_off"]) + 2 * int(hdr["stride"]) + 100)
        os.close(fd)
        logs = []
        with mock.patch.dict(os.environ, {FS.ENV_VERIFY: "all"}):
            st = FS.FormStore(self.path, 64, form=FS.FORM_ONECAT, geometry=self.geo, fields=self.table, fingerprint="fp-test", log=logs.append)
        self.assertIsNone(st.get(0, 2))
        self.assertTrue(any("crc" in s for s in logs))
        self.assertIsNotNone(st.get(0, 3))


class TestMutants(_Base):
    def test_wrong_record_is_caught_by_bit_equality(self):
        st = _store(self.path, self.table, self.geo)
        orig = st.get_many
        st.get_many = lambda keys: orig([(l, (e + 1) % NE) for l, e in keys])   # MUTANT: the store hands out the neighbour's record
        a, _ = self._land([3, 0], [0, 1], store=None)
        b, _ = self._land([3, 0], [0, 1], store=st)
        self.assertIsNotNone(LB._same_arena(a, b))

    def test_store_ignored_is_caught_by_counters(self):
        def mutant(ing, io):
            io._land_run_form = lambda peer, run: (0, list(run))   # MUTANT: the land path never takes the form copy
        _b, io = self._land([3, 0], [0, 1], store=_store(self.path, self.table, self.geo), mutate=mutant)
        self.assertEqual(io._form_n["form"], 0)
        self.assertGreater(_b.ops.prepare, 0)


class TestRollback(_Base):
    def test_refusal_mid_run_rolls_back_the_form_landings(self):
        def mutant(ing, io):
            orig = ing.ingest_form

            def f(L, e, rec, *, slot, stream=None):
                if e == 5:
                    raise G.V100IngestError(f"layer {L}: local slot {slot} could not be backed (test)")
                return orig(L, e, rec, slot=slot, stream=stream)
            ing.ingest_form = f
        class _Ev:
            def record(self, *a, **k):
                pass

            def synchronize(self):
                pass

            def query(self):
                return True
        with mock.patch.dict(os.environ, ENV), LB._streams(), mock.patch.object(torch.cuda, "Event", _Ev):
            ing = LB._card(self.ck)
            peer = LB._peer([LB._payload(self.ck.experts[(0, e)], False) for e in (3, 0, 5)])
            io = LB._io(ing)
            io.form = _store(self.path, self.table, self.geo)
            mutant(ing, io)
            io.begin_job(5)
            with self.assertRaises(Exception):
                io.land_run(peer, [(0, 0, 3, 0), (1, 0, 0, 1), (2, 0, 5, 2)])
            io.rollback(5)
        self.assertEqual(int((ing.state[0] != G.FREE).sum()), 0, "every form landing of the refused job is given back")


class _UpMailbox:
    def __init__(self, nbytes):
        self.codec = type("C", (), {"for_layer": lambda self_, L: type("CL", (), {"nbytes": nbytes})()})()
        self.puts = []

    def put_payload(self, seat, direction, k, job, layer, expert, pay):
        self.puts.append((int(k), int(layer), int(expert), bytes(pay.reshape(-1)[:64].tolist())))
        return int(pay.numel())


class TestInRing(_Base):
    """formhp-coldring-1121: the prefill's form stream asks whether its records are in the ring NOW and takes its other source otherwise -- the look starts no
    read and evicts nothing (P2B100: a lend of 4032 records in a 3877-slot ring, every record read from NVMe on the forward thread, 1.9k tok/s)."""

    def test_a_record_that_is_not_in_the_ring_answers_false_and_starts_nothing(self):
        st = _store(self.path, self.table, self.geo, ring_mib=16)
        self.assertFalse(st.in_ring([(0, 2), (0, 3)]))
        self.assertEqual(len(st.inflight), 0)                        # a pure look: no read started
        self.assertEqual(len(st.lru), 0)                             # ... and no slot taken
        m0 = st.stats["misses"]
        self.assertFalse(st.in_ring([(0, 2)]))
        self.assertEqual(st.stats["misses"], m0)

    def test_a_record_still_being_read_is_not_in_the_ring_a_landed_one_is(self):
        import threading

        st = _store(self.path, self.table, self.geo, ring_mib=16)
        gate, real = threading.Event(), st._read_into
        st._read_into = lambda key, slot: (gate.wait(5.0), real(key, slot))[1]
        self.assertEqual(st.prefetch([(0, 2), (0, 3)], limit=2), 2)
        self.assertFalse(st.in_ring([(0, 2), (0, 3)]))               # in flight: a get_many would wait for the read
        futs = list(st.inflight.values())
        gate.set()
        for f in futs:
            f.result()
        self.assertTrue(st.in_ring([(0, 2), (0, 3)]))                # landed
        self.assertFalse(st.in_ring([(0, 2), (0, 3), (0, 4)]))       # ALL of them or the caller takes its other source
        m0 = st.stats["misses"]
        got = st.get_many([(0, 2), (0, 3)])
        self.assertTrue(all(g is not None for g in got))
        self.assertEqual(st.stats["misses"], m0)                     # what in_ring promised: no file read
        st.release_now(0, 2)
        st.release_now(0, 3)

    def test_an_empty_key_list_is_in_the_ring(self):
        st = _store(self.path, self.table, self.geo, ring_mib=16)
        self.assertTrue(st.in_ring([]))


class TestPrepareFromMarlinForm(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "m.bin")
        nb = 4096 + 100
        table, rb, stride = FS.record_layout({"payload": ((nb,), torch.uint8)})
        hdr = FS.make_header(FS.FORM_MARLIN, {"payload_bytes": nb}, table, rb, stride, 1, NE, "fp-test")
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
        os.ftruncate(fd, int(hdr["data_off"]) + NE * stride)
        FS.write_header(fd, hdr)
        for e in range(NE):
            os.pwrite(fd, bytes([e + 1]) * stride, int(hdr["data_off"]) + e * stride)
        hdr["complete"] = True
        FS.write_header(fd, hdr)
        os.close(fd)
        self.nb, self.table = nb, table

    def tearDown(self):
        self.tmp.cleanup()

    def _io(self, mb_nbytes):
        with mock.patch.dict(os.environ, {FS.ENV_VERIFY: "off"}):
            st = FS.FormStore(self.path, 8, form=FS.FORM_MARLIN, geometry={"payload_bytes": self.nb}, fields=self.table, fingerprint="fp-test", log=lambda s: None)
        with mock.patch.dict(os.environ, ENV), LB._streams():
            ing = LB._card(LB._Ckpt())
            for e in (2, 5):
                ing.ingest_native(0, e, LB._Ckpt().experts[(0, e)])
            io = LB._io(ing)
        io.form_up = st
        calls = []
        ing.export_payload = lambda *a, **k: calls.append(a) or torch.zeros(mb_nbytes, dtype=torch.uint8)
        return io, _UpMailbox(mb_nbytes), calls

    def test_prepare_copies_the_record(self):
        io, mb, calls = self._io(self.nb)
        io.export_runs(mb, 0, 1, 7, [(3, 0, 2, 0), (4, 0, 5, 1)])
        self.assertEqual(calls, [], "no export on the card when the Marlin record exists")
        self.assertEqual([(k, l, e) for k, l, e, _b in mb.puts], [(3, 0, 2), (4, 0, 5)])
        self.assertEqual(mb.puts[0][3][:4], bytes([3]) * 4)   # expert 2's record (filled with e + 1)
        self.assertEqual(io._form_n["up_form"], 2)

    def test_size_mismatch_falls_back_once(self):
        io, mb, calls = self._io(self.nb + 64)
        io.export_runs(mb, 0, 1, 7, [(3, 0, 2, 0)])
        self.assertEqual(len(calls), 1)
        self.assertIsNone(io.form_up)


class TestAttach(unittest.TestCase):
    def test_off_and_missing_file_are_named(self):
        try:
            from flliper.srt.layers.moe import formhp_onecat_tier as T
        except Exception as exc:  # noqa: BLE001
            self.skipTest(f"formhp_onecat_tier not importable here: {exc}")
        logs = []
        io = type("IO", (), {"form": None})()
        ing = type("Ing", (), {"form_fields": lambda self: {}, "form_supported": lambda self: True, "form_geometry": lambda self: {"interleaved": False}})()
        with tempfile.TemporaryDirectory() as d:
            with mock.patch.dict(os.environ, {"FLLIPER_FORMHP_FORMSTORE": "0"}):
                self.assertIsNone(T.attach_formstore(io, ing, d, logs.append))
            self.assertIn("OFF", logs[-1])
            self.assertIsNone(T.attach_formstore(io, ing, d, logs.append))
            self.assertIn("no 1Cat form file", logs[-1])
        self.assertIsNone(io.form)


if __name__ == "__main__":
    unittest.main()


class TestKeepLent(_Base):
    """formhp-central-1118 q: the records of lent experts (``set_keep``) are evicted only after every other record; a prefetch never evicts a kept one."""

    def _keys(self, st, n):
        out = []
        for l in range(st.L):
            for e in range(st.E):
                if st.has(l, e):
                    out.append((l, e))
                    if len(out) == n:
                        return out
        return out

    def test_kept_records_survive_the_other_traffic(self):
        st = _store(self.path, self.table, self.geo, ring_mib=6)   # two records fit
        keys = self._keys(st, 4)
        self.assertEqual(len(keys), 4)
        for k in keys[:2]:                        # fill the ring: keys[0] is the oldest (LRU first)
            st.get(*k)
            st.release_now(*k)
        st.set_keep([keys[0]])                    # keys[0] is lent
        for k in keys[2:4]:                       # two more records: two evictions
            st.get(*k)
            st.release_now(*k)
        self.assertIn(keys[0], st.lru)            # the lent record stayed although it was the oldest
        self.assertNotIn(keys[1], st.lru)

    def test_prefetch_never_evicts_a_kept_record(self):
        st = _store(self.path, self.table, self.geo, ring_mib=6)
        keys = self._keys(st, 4)
        for k in keys[:2]:
            st.get(*k)
            st.release_now(*k)
        st.set_keep(keys[:2])                     # every record in the ring is kept
        self.assertEqual(st.prefetch(keys[2:4], limit=8), 0)
        for k in keys[:2]:
            self.assertIn(k, st.lru)


class TestTraffic353(_Base):
    """formhp-formstore-traffic-1129 (353): what a ring read from its FILE, as a difference a call -- the number the host RAM question needs."""

    def test_353_the_line_counts_file_reads_and_ring_hits_since_the_last_call(self):
        st = _store(self.path, self.table, self.geo, ring_mib=6)   # two records fit
        first = st.traffic()
        self.assertIsNotNone(first)                                # a store speaks once even with nothing moved
        self.assertIn("FORMHP-FORMSTORE-TRAFFIC form=1cat-nvfp4", first)
        self.assertIn("ring=0/2 slots", first)
        self.assertIsNone(st.traffic())                            # ... and is silent while nothing moves
        for e in (0, 1, 0, 2):                                     # miss, miss, hit, miss (evicts 1)
            st.get(0, e)
            st.release_now(0, e)
        ln = st.traffic()
        self.assertIn("given from the ring 1, read from the FILE 3 = ", ln)
        self.assertIn("evicted 1,", ln)
        self.assertIn("ring=2/2 slots", ln)
        self.assertIn("since the open: given 1, read from the file 3 = ", ln)
        self.assertIsNone(st.traffic())
        st.get(0, 0)
        st.release_now(0, 0)
        ln = st.traffic()
        self.assertIn("given from the ring 1, read from the FILE 0 = 0 MiB", ln)   # the difference, not the sum
        self.assertIn("since the open: given 2, read from the file 3 = ", ln)
        self.assertIsNotNone(st.traffic(force=True))               # forced: speaks without movement

    def test_353_background_reads_count_as_file_reads(self):
        st = _store(self.path, self.table, self.geo, ring_mib=16)
        st.traffic()
        n = st.prefetch([(0, 0), (0, 1), (0, 2)], limit=8)
        self.assertEqual(n, 3)
        for f in list(st.inflight.values()):
            f.result(timeout=10)
        ln = st.traffic()
        self.assertIn("read from the FILE 3 = ", ln)
        self.assertIn("(in the background 3,", ln)

    def test_353_traffic_lines_cover_every_store_of_the_process_and_the_switch_silences_them(self):
        a = _store(self.path, self.table, self.geo, ring_mib=6)
        b = _store(self.path, self.table, self.geo, ring_mib=16)
        mine = {a.n_slots, b.n_slots}
        got = [ln for ln in FS.traffic_lines(force=True) if any(f"/{n} slots" in ln for n in mine)]
        self.assertGreaterEqual(len(got), 2)
        with mock.patch.dict(os.environ, {FS.ENV_TRAFFIC: "0"}):
            self.assertEqual(FS.traffic_lines(force=True), [])
        self.assertTrue(FS.traffic_on())                           # the default is ON

    def test_353_a_broken_store_never_raises_out_of_the_lines(self):
        st = _store(self.path, self.table, self.geo, ring_mib=6)
        with mock.patch.object(type(st), "traffic", side_effect=RuntimeError("boom")):
            out = FS.traffic_lines(force=True)
        self.assertTrue(any("unreadable: RuntimeError: boom" in ln for ln in out))


class TestOneCatRingSize354(unittest.TestCase):
    """formhp-onecat-ringsize-1129 (354): the 1Cat ring of a V100 member is sized by the card's NAME -- v100a's yielding residents need more
    slots than v100b's standing layer (Z1E04: 21 608 records = 55.7 GiB from the NVMe in 12 minutes through v100a's 775 slots)."""

    def test_354_a_plain_number_sizes_every_member_as_before(self):
        with mock.patch.dict(os.environ, {FS.ENV_ONECAT_MIB: "2048"}):
            self.assertEqual(FS.onecat_ring_mib("v100a"), 2048)
            self.assertEqual(FS.onecat_ring_mib("v100b"), 2048)
            self.assertEqual(FS.onecat_ring_mib(None), 2048)

    def test_354_a_list_sizes_by_the_cards_name_and_an_unnamed_card_takes_the_default(self):
        with mock.patch.dict(os.environ, {FS.ENV_ONECAT_MIB: "v100a:3712, v100b:512"}):
            self.assertEqual(FS.onecat_ring_mib("v100a"), 3712)
            self.assertEqual(FS.onecat_ring_mib("v100b"), 512)
            self.assertEqual(FS.onecat_ring_mib("v100c"), FS.ONECAT_MIB_DEFAULT)
            self.assertEqual(FS.onecat_ring_mib(None), FS.ONECAT_MIB_DEFAULT)

    def test_354_unset_or_broken_values_take_the_default(self):
        env = {k: v for k, v in os.environ.items() if k != FS.ENV_ONECAT_MIB}
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertEqual(FS.onecat_ring_mib("v100a"), FS.ONECAT_MIB_DEFAULT)
        with mock.patch.dict(os.environ, {FS.ENV_ONECAT_MIB: "viel"}):
            self.assertEqual(FS.onecat_ring_mib("v100a"), FS.ONECAT_MIB_DEFAULT)
        with mock.patch.dict(os.environ, {FS.ENV_ONECAT_MIB: "v100a:viel,v100b:512"}):
            self.assertEqual(FS.onecat_ring_mib("v100a"), FS.ONECAT_MIB_DEFAULT)
            self.assertEqual(FS.onecat_ring_mib("v100b"), 512)

    def test_354_the_member_opens_its_ring_with_its_cards_size(self):
        import inspect

        from flliper.srt import formhp_construct as fc
        from flliper.srt.layers.moe import formhp_onecat_tier as T

        src = inspect.getsource(T.attach_formstore)
        self.assertIn("FS.onecat_ring_mib(card_name)", src)
        self.assertNotIn("os.environ.get(FS.ENV_ONECAT_MIB, FS.ONECAT_MIB_DEFAULT)", src)      # the one-size read is gone
        self.assertIn("attach_formstore(io, ing, getattr(lib, \"ckpt\", None), lg, card_name=card_name)", inspect.getsource(T.build_onecat_swap_data))
        csrc = inspect.getsource(fc)
        self.assertIn("card_name=_nm354", csrc)
        self.assertIn("_cn354[int(exchange.rank)]", csrc)


class TestTouchAgain356(_Base):
    """formhp-ring-again-1129 (356): what an episode asks for again becomes the ring's newest at its end -- the traffic between two episodes
    takes the slots of everything else first (Z1E04: 2100 slots of surplus, and still 13-714 records read back at every READY)."""

    def _fill(self, st, experts):
        for e in experts:
            st.get(0, e)
            st.release_now(0, e)

    def test_356_without_the_touch_the_oldest_record_goes_first_even_if_it_is_asked_for_again(self):
        st = _store(self.path, self.table, self.geo, ring_mib=11)      # four records fit
        self.assertEqual(st.n_slots, 4)
        self._fill(st, [0, 1, 2, 3])                                   # 0 = the episode's fill record (used first), 3 = something else, used last
        self._fill(st, [4])                                            # the traffic after the episode
        self.assertNotIn((0, 0), st.lru)                               # ... took the fill record's slot

    def test_356_the_remembered_records_are_the_newest_and_the_traffic_takes_the_other_slots(self):
        st = _store(self.path, self.table, self.geo, ring_mib=11)
        self._fill(st, [0, 1, 2, 3])
        self.assertEqual(st.remember("fill", [(0, 0)]), 1)
        self.assertEqual(st.remember("stream", [(0, 1)]), 1)
        self.assertEqual(st.touch_again(), (2, 2))
        self.assertEqual(list(st.lru)[-2:], [(0, 1), (0, 0)])          # the stream's record, then the fill's: the fill is lost last
        self._fill(st, [4, 5])                                         # two records of the traffic in between
        self.assertIn((0, 0), st.lru)
        self.assertIn((0, 1), st.lru)
        self.assertNotIn((0, 2), st.lru)
        self.assertNotIn((0, 3), st.lru)
        self.assertEqual(st.stats["again_touched"], 2)

    def test_356_the_order_inside_the_sets_back_first_then_the_streams_highest_layer(self):
        ck = LB._Ckpt()
        st = _store(self.path, self.table, self.geo, ring_mib=16)
        keys = [(0, e) for e in range(5)]
        self._fill(st, [e for _l, e in keys])
        st.remember("stream", [(0, 1), (0, 2)])
        st.remember("fill", [(0, 0)])
        st.remember("back", [(0, 3), (0, 2)])                          # (0, 2) is the stream's too: it is touched with the stream
        n, in_ring = st.touch_again()
        self.assertEqual((n, in_ring), (4, 4))
        self.assertEqual(list(st.lru), [(0, 4), (0, 3), (0, 2), (0, 1), (0, 0)])   # untouched | back | stream high..low | fill
        st.remember("back", [(0, 9)])                                  # a record that is not in the ring is counted, not touched
        self.assertEqual(st.touch_again(), (4, 3))
        del ck

    def test_356_the_switch_off_is_the_plain_order(self):
        st = _store(self.path, self.table, self.geo, ring_mib=11)
        self._fill(st, [0, 1, 2, 3])
        with mock.patch.dict(os.environ, {FS.ENV_AGAIN: "0"}):
            self.assertEqual(st.remember("fill", [(0, 0)]), 0)
            self.assertEqual(st.touch_again(), (0, 0))
        self.assertEqual(list(st.lru)[0], (0, 0))
        self.assertTrue(FS.again_on())                                 # the default is ON

    def test_356_nothing_is_read_kept_or_evicted_by_the_touch(self):
        st = _store(self.path, self.table, self.geo, ring_mib=11)
        self._fill(st, [0, 1, 2, 3])
        before = (st.stats["misses"], st.stats["evicted"], st.keep, len(st.lru))
        st.remember("fill", [(0, 0), (0, 7)])
        st.touch_again()
        self.assertEqual((st.stats["misses"], st.stats["evicted"], st.keep, len(st.lru)), before)


class TestRingTooSmall354b(unittest.TestCase):
    """formhp-onecat-ringsize-1129 (354b): a 1Cat ring too small for the boot load of a whole stage layer is NAMED at the boot (Z1E05: v100b with
    193 slots, the layer 'not loaded at the boot', every episode cancelled, 125k 39.4-42.7 s instead of 23.2-23.5 s)."""

    def test_354b_the_bound_is_the_fixed_loaders_groups(self):
        from flliper.srt import formhp_pf2b_v100fixed as VF
        from flliper.srt.layers.moe import formhp_onecat_tier as T

        need = VF.BATCH * (VF.AHEAD + 2)
        self.assertEqual(need, 320)                                    # 64 a group, 3 ahead, one held
        self.assertEqual(T.ring_too_small_for_fixed(need), "")
        self.assertEqual(T.ring_too_small_for_fixed(775), "")          # the 2048 MiB of every boot before
        why = T.ring_too_small_for_fixed(193)                          # Z1E05's v100b
        self.assertIn("193 slots", why)
        self.assertIn("needs 320 at once", why)

    def test_354b_the_member_says_it_at_the_attach(self):
        import inspect

        from flliper.srt.layers.moe import formhp_onecat_tier as T

        src = inspect.getsource(T.attach_formstore)
        self.assertIn("ring_too_small_for_fixed(", src)
        self.assertIn("TOO SMALL", src)
