"""S-E1 step 3 (Zielbild §3 "Commit-Punkt", s-e3-schnittstelle C.0-C.5): the COMMIT op, the first op of every RUN round -- real engine library, host-simulated card.

  * a prepared command is applied at the head of a round with no pause and no Python answer: a SWITCH (JOIN / LEAVE) makes the engine restart the very round with
    the successor program; E is counted once per commit;
  * LEND against an open return list (GL-1, chunk_state CAS): a chunk nothing issued yet is DISCARDED (0 -> 2), a chunk the copier is issuing is spun on (1, counted)
    until its event is valid, an issued chunk (3) puts a stream wait on its event on the card; the slots become LENT with their lend_gen;
  * RETURN: an entry is applied only with land_gen == ret_gen AND tier == LENT AND slot_of == slot AND lend_gen_of <= lend_gen; one epoch for all of a commit;
  * the device tables follow the host mirror by snapshot H2D, stream-ordered behind the round's head;
  * a refused command is a named DEFECT and an ERROR round end, never silent.
"""

from __future__ import annotations

import ctypes
import importlib.util
import logging
import os
import sys
import threading
import time
import types

import pytest

torch = pytest.importorskip("torch")

from flliper.srt.speculative import formhp_cxx_tail as ct  # noqa: E402
from flliper.srt.speculative import formhp_decodeown as fdo  # noqa: E402
from flliper.srt.speculative import formhp_round_loop as rl  # noqa: E402
from flliper.srt.speculative import formhp_round_run as rr  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=60, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass


def _load(name, fname):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), fname)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


B2 = _load("_b2_world_s3", "test_formhp_decodeown_b2_1107.py")
BLOCK, START = B2.BLOCK, B2.START
LAYERS, EXPERTS = 2, 16

from flliper.srt import formhp_placement as fp  # noqa: E402

LENT = fp.lent_tier(2)     # the ONE definition (S-E3 Sitz K): 4 with the 3080 pair, 6 in the five-card form


@pytest.fixture(scope="module")
def L():
    return rl.lib()


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP_RUN", "1")
    rr.reset_for_tests()
    fdo.reset_for_tests()
    yield
    rr.reset_for_tests()
    fdo.reset_for_tests()


class Map:
    """The live map mirrors + the device copies + the copier's words, as plain ctypes arrays."""

    def __init__(self, n_chunks=4, dev=True, strict=False, mutant=0):
        self.strict, self.mutant = strict, mutant
        n = LAYERS * EXPERTS
        self.tier = (ctypes.c_uint8 * n)()
        self.slot = (ctypes.c_int16 * n)(*[(i % EXPERTS) for i in range(n)])      # expert e sits in slot e
        self.lendg = (ctypes.c_uint32 * n)()
        self.land = (ctypes.c_uint32 * n)()
        self.crow = (ctypes.c_int32 * n)(*([-1] * n))                          # the live map's cpu_row (the cold source row of a loaned expert)
        self.row_of = (ctypes.c_int32 * n)(*[i + 1000 for i in range(n)])      # K's PinTable.row_of: every expert covered unless a test says otherwise
        self.cstate = (ctypes.c_uint32 * n_chunks)()
        self.rgo = (ctypes.c_uint32 * 16)()                                  # ret_gen_open: its own 64-byte line in R's block
        self.cevent = (ctypes.c_uint64 * n_chunks)()
        self.n_chunks = n_chunks
        self.dev = dev
        if dev:
            self.d_tier = (ctypes.c_uint8 * n)()
            self.d_slot = (ctypes.c_int16 * n)()
            self.d_lend = (ctypes.c_uint32 * n)()
            self.d_crow = (ctypes.c_int32 * n)()
            ctypes.memmove(self.d_tier, self.tier, n)                  # the device tables start as the mirror (the boot's upload)
            ctypes.memmove(self.d_slot, self.slot, n * 2)
            ctypes.memmove(self.d_crow, self.crow, n * 4)
            self.stride = ((n + 63) // 64 * 64) + ((n * 2 + 63) // 64 * 64) + 2 * ((n * 4 + 63) // 64 * 64)
            self.snaps = (ctypes.c_uint8 * (self.stride * rl.CM_SNAPS))()

    def kw(self):
        a = ctypes.addressof
        kw = dict(layers=LAYERS, experts=EXPERTS, tier_of=a(self.tier), slot_of=a(self.slot), lend_gen_of=a(self.lendg), land_gen=a(self.land),
                  chunk_state=a(self.cstate), chunk_event=a(self.cevent), n_chunks=self.n_chunks, spin_limit_ns=int(2e9), lent_code=LENT,
                  cpu_row=a(self.crow), row_of=a(self.row_of), ret_gen_open=a(self.rgo), strict_lent=self.strict, mutant=self.mutant)
        if self.dev:
            kw.update(dev_tier=a(self.d_tier), dev_slot=a(self.d_slot), dev_lend=a(self.d_lend), dev_cpu_row=a(self.d_crow), snap_base=a(self.snaps), snap_stride=self.stride)
        return kw

    def k(self, layer, expert):
        return layer * EXPERTS + expert


class Rig:
    def __init__(self, L, gpu_s=0.002, ids=(0, 1), n_chunks=4, dev=True, grant=400, strict=False, mutant=0):
        self.L = L
        self.w = B2.World(L, gpu_s=gpu_s)
        self.got = []
        self.map = Map(n_chunks, dev, strict, mutant)
        self.waits = []
        self._cb = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint)(lambda s, e, f: (self.waits.append(int(e or 0)), 0)[1])
        self.w.drv.ops.stream_wait_event = ctypes.cast(self._cb, ctypes.c_void_p).value        # the commit's own table entry (the engine copied its ops at create)
        self.drv = rr.RunDriver(self.w.eng, self.w.ring, rows=len(ids), block=BLOCK, on_round=lambda o: self.got.append(o), L=L, grant=grant)
        self.cm = self.drv.attach_commit(**self.map.kw())
        body, keep = self.w.program_body(list(ids))
        self.drv.install(0, body, keep=keep)
        self.drv.set_stop_ids([])

    def pump(self, until, timeout=20.0):
        t_end = time.monotonic() + timeout
        while time.monotonic() < t_end:
            self.drv.poll()                      # poll drains the commit events into drv.commit_seen
            evs = list(getattr(self.drv, "commit_seen", []))
            if until(evs):
                return evs
            time.sleep(0.0005)
        raise AssertionError(f"timeout; events so far: {[(e.type, e.a) for e in getattr(self.drv, 'commit_seen', [])]}")

    def close(self):
        try:
            if self.drv.running is not None:      # a failed assertion must not leave a RUN on the engine thread under the teardown
                self.drv.stop()
        except Exception:  # noqa: BLE001
            pass
        self.w.close()


def _types(evs):
    return [int(e.type) for e in evs]


# -- SWITCH as a command ---------------------------------------------------------------------------------------------------------------------
def test_a_a_switch_command_is_applied_at_the_round_head_without_a_pause_and_the_round_restarts_with_the_successor(L):
    rig = Rig(L, ids=(0, 1, 2))
    try:
        body_b, keep_b = rig.w.program_body([0, 2])
        t, gl = rig.drv.composition(2, max_len=[1 << 40, 1 << 40], leave=True)
        rig.drv.install(1, body_b, keep=keep_b + [t, gl], pre=[rl.gate_load_op(gl, L)], live=True)
        assert rig.drv.start(0, 10, grant=400)
        rig.pump(lambda e: rig.drv.consumed.value >= 14)
        e0 = int(rig.drv.gate.epoch)
        seq = rig.drv.switch_cmd(1, rows=2)
        assert seq is not None and seq > 0
        evs = rig.pump(lambda e: rig.drv.pending_switch is None and any(x.type == rl.EV_APPLIED for x in e))
        ap = [x for x in evs if x.type == rl.EV_APPLIED][0]
        assert int(ap.seq) == seq and int(ap.b) == rl.CMD_SWITCH and int(ap.a) == e0 + 1       # the E the successor's rounds carry
        S = rig.drv.comps[0][0]
        assert S == int(ap.round) and rig.drv.pauses == 0                                      # applied at ITS round's head; no pause was used
        assert rig.w.eng.cur_program() == 1
        rig.pump(lambda e: rig.drv.consumed.value >= S + 6)         # rounds of the successor really ran
        end = rig.drv.stop()
        after = [o for o in rig.got if o.round >= S]
        assert after, (end.status, end.why, end.error, end.rounds, S, [o.round for o in rig.got][-5:], rig.cm.stats())
        assert {o.rows for o in after} == {2} and {o.epoch for o in after} == {e0 + 1}
        assert {o.gen for o in after} == {t.gen}
        st = rig.cm.stats()
        assert st["switch"] == 1 and st["redo"] == 1 and st["errors"] == 0
        # the lead of the old survivors' streams: 0 and 2 continue byte for byte across the switch
        for rid in (0, 2):
            ids_of = lambda rnd: [0, 1, 2] if rnd < S else [0, 2]        # noqa: E731
            s = B2._stream(rig.got, rid, ids_of)
            assert s == B2.ref(rid, len(s), START)
    finally:
        rig.close()


# -- RETURN ----------------------------------------------------------------------------------------------------------------------------------
def _lend_all(m, entries, lend_gen):
    for l, e in entries:
        m.tier[m.k(l, e)] = LENT
        m.lendg[m.k(l, e)] = lend_gen


def test_b_return_applies_only_landed_current_generation_entries_one_epoch_per_commit_and_pends_the_rest(L):
    rig = Rig(L)
    m = rig.map
    try:
        ents = [(0, 3), (0, 4), (1, 5), (1, 6)]
        _lend_all(m, ents, 1)
        G = 7
        lst, arr = rl.ret_list([(l, e, e, i // 2) for i, (l, e) in enumerate(ents)], ret_gen=G, lend_gen=1)
        m.land[m.k(0, 3)] = G                    # landed in this generation
        m.land[m.k(0, 4)] = G - 1                # an OLDER return's bytes: must never count
        m.land[m.k(1, 5)] = G
        assert rig.drv.start(0, 10, grant=400)
        e0 = int(rig.drv.gate.epoch)
        assert rig.cm.push_return(lst, arr) > 0
        rig.pump(lambda e: m.tier[m.k(0, 3)] == rl.TIER_HOST and m.tier[m.k(1, 5)] == rl.TIER_HOST)
        assert m.tier[m.k(0, 4)] == LENT and m.tier[m.k(1, 6)] == LENT        # not landed / old generation: still lent
        assert int(rig.drv.gate.epoch) == e0 + 1                                              # both applied in ONE commit = one epoch
        assert rig.cm.stats()["ret_pending"] == 2 and rig.cm.stats()["ret_applied"] == 2
        m.land[m.k(0, 4)] = G                     # the late landing: the next commit takes it (no Python in between)
        m.land[m.k(1, 6)] = G
        evs = rig.pump(lambda e: any(x.type == rl.EV_RETURNED for x in e))
        rt = [x for x in evs if x.type == rl.EV_RETURNED][0]
        assert (int(rt.a), int(rt.b), int(rt.c)) == (G, 4, 0)
        assert [m.tier[m.k(l, e)] for l, e in ents] == [rl.TIER_HOST] * 4
        assert int(rig.drv.gate.epoch) == e0 + 2
        rig.drv.stop()
    finally:
        rig.close()


def test_b2_return_rule_4_a_younger_lend_slot_move_or_foreign_tier_is_not_returned_by_this_list(L):
    rig = Rig(L)
    m = rig.map
    try:
        G = 3
        _lend_all(m, [(0, 1), (0, 2), (0, 3)], 1)
        m.lendg[m.k(0, 2)] = 2                   # a YOUNGER lend (lend_gen 2 > 1) took this expert again: the list must not return it
        m.slot[m.k(0, 3)] = 9                    # its slot moved since the list was built
        lst, arr = rl.ret_list([(0, 1, 1, 0), (0, 2, 2, 0), (0, 3, 3, 0)], ret_gen=G, lend_gen=1)
        for e in (1, 2, 3):
            m.land[m.k(0, e)] = G
        assert rig.drv.start(0, 10, grant=400)
        rig.cm.push_return(lst, arr)
        evs = rig.pump(lambda e: any(x.type == rl.EV_RETURNED for x in e))
        rt = [x for x in evs if x.type == rl.EV_RETURNED][0]
        assert (int(rt.b), int(rt.c), int(rt.d)) == (1, 0, 2)          # applied 1, pending 0, skipped (obsolete) 2
        assert m.tier[m.k(0, 1)] == rl.TIER_HOST and m.tier[m.k(0, 2)] == LENT and m.tier[m.k(0, 3)] == LENT
        rig.drv.stop()
    finally:
        rig.close()


def test_b3_the_device_tables_follow_the_mirror_by_snapshot_h2d_behind_the_round_head(L):
    rig = Rig(L)
    m = rig.map
    try:
        _lend_all(m, [(0, 2)], 1)
        m.land[m.k(0, 2)] = 5
        lst, arr = rl.ret_list([(0, 2, 2, 0)], ret_gen=5, lend_gen=1)
        assert rig.drv.start(0, 10, grant=400)
        rig.cm.push_return(lst, arr)
        rig.pump(lambda e: any(x.type == rl.EV_RETURNED for x in e))
        rig.drv.stop()
        rig.w.drv.drain()
        assert rig.cm.stats()["snaps"] >= 1
        assert list(m.d_tier) == list(m.tier) and list(m.d_slot) == list(m.slot) and list(m.d_lend) == list(m.lendg) and list(m.d_crow) == list(m.crow)
    finally:
        rig.close()


# -- LEND against the open list (GL-1) --------------------------------------------------------------------------------------------------------
def test_c_lend_discards_an_unissued_chunk_spins_on_a_claimed_one_and_waits_on_the_event_of_an_issued_one(L):
    rig = Rig(L)
    m = rig.map
    try:
        ents = [(0, 1), (0, 2), (0, 3), (0, 4)]      # chunk 0: expert 1; chunk 1: expert 2; chunk 2: expert 3; chunk 3: expert 4 (not lent)
        _lend_all(m, ents, 1)
        lst, arr = rl.ret_list([(0, 1, 1, 0), (0, 2, 2, 1), (0, 3, 3, 2), (0, 4, 4, 3)], ret_gen=9, lend_gen=1)
        m.cstate[0] = rl.chunk_word(9, 0)             # pending: the copier has not issued it (armed for list 9)
        m.cstate[1] = rl.chunk_word(9, 3)
        m.cevent[1] = 0xE1                            # issued, its event is valid
        m.cstate[2] = rl.chunk_word(9, 1)             # the copier is mid-issue
        m.cevent[2] = 0xE2

        def copier_finishes():
            time.sleep(0.25)                               # long enough that a loaded host's late engine thread still meets the chunk 'claimed'
            m.cevent[2] = 0xE2
            ctypes.memmove(ctypes.addressof(m.cstate) + 8, (ctypes.c_uint32 * 1)(rl.chunk_word(9, 3)), 4)
        t = threading.Thread(target=copier_finishes)
        assert rig.drv.start(0, 10, grant=400)
        assert rig.cm.push_return(lst, arr) > 0
        rig.pump(lambda e: any(x.type == rl.EV_APPLIED and x.b == rl.CMD_RETURN for x in e))
        # the new pass takes the slots of experts 1, 2, 3 (the same layer): a lend delta
        d, darr = rl.lend_delta([(0, 1, 1), (0, 2, 2), (0, 3, 3)], lend_gen=2)
        t.start()
        assert rig.cm.push_lend(d, darr) > 0
        evs = rig.pump(lambda e: any(x.type == rl.EV_LENT for x in e))
        t.join()
        rig.pump(lambda e: len(rig.waits) >= 2)       # the event is emitted by the host op; the native op BEHIND the gate issues the stream waits a moment later
        lent = [x for x in evs if x.type == rl.EV_LENT][0]
        discarded, waited = int(lent.c) & 0xFFFFFFFF, int(lent.c) >> 32
        assert (discarded, waited) == (1, 2)                           # chunk 0 discarded; chunks 1 and 2 are issued (2 after the spin)
        assert int(lent.d) >= 3_000_000                                # the spin on the claimed chunk is counted (>= 3 ms of the 30 ms: the engine thread may start late on a loaded host)
        assert m.cstate[0] == rl.chunk_word(9, 2) and m.cstate[1] == rl.chunk_word(9, 3) and m.cstate[2] == rl.chunk_word(9, 3)
        assert 0xE1 in rig.waits and 0xE2 in rig.waits                 # the engine's stream waits on both events: on the card, not the host
        assert all(m.tier[m.k(0, e)] == LENT for e in (1, 2, 3)) and [m.lendg[m.k(0, e)] for e in (1, 2, 3)] == [2, 2, 2]
        assert m.cstate[3] == 0                                        # a chunk whose slots the delta did not take is untouched
        rig.drv.stop()
        st = rig.cm.stats()
        assert st["discarded"] == 1 and st["waits"] == 2 and st["discard_spin_ns"] >= 3_000_000
    finally:
        rig.close()


def test_c2_a_chunk_stuck_in_claimed_past_the_spin_bound_is_a_named_error_round_end(L, caplog):
    rig = Rig(L)
    m = rig.map
    rig.cm.close()
    rig.drv.commit = None
    try:
        kw = m.kw()
        kw["spin_limit_ns"] = int(30e6)
        rig.cm = rig.drv.attach_commit(**kw)
        body, keep = rig.w.program_body([0, 1])
        rig.drv.install(0, body, keep=keep)
        _lend_all(m, [(0, 1)], 1)
        lst, arr = rl.ret_list([(0, 1, 1, 0)], ret_gen=2, lend_gen=1)
        m.cstate[0] = rl.chunk_word(2, 1)              # claimed forever
        assert rig.drv.start(0, 10, grant=400)
        rig.cm.push_return(lst, arr)
        rig.pump(lambda e: any(x.type == rl.EV_APPLIED for x in e))
        d, darr = rl.lend_delta([(0, 1, 1)], lend_gen=3)
        rig.cm.push_lend(d, darr)
        with caplog.at_level(logging.ERROR, logger=rr.logger.name):
            end = rig.drv.finish()
        assert end.status == "error" and "-1010" in str(end.error) or "commit" in str(end.error)
        assert any("DEFECT commit_lend" in r.getMessage() for r in caplog.records)
    finally:
        rig.close()


def test_d_an_unsupported_command_and_a_bad_delta_are_named_defects_never_silent(L, caplog):
    rig = Rig(L)
    try:
        assert rig.drv.start(0, 10, grant=400)
        rig.cm.push(rl.CMD_MAP)
        with caplog.at_level(logging.ERROR, logger=rr.logger.name):
            end = rig.drv.finish()
        assert end.status == "error" and "-1009" in str(end.error)
        assert any("DEFECT commit_map" in r.getMessage() for r in caplog.records)
        assert rig.cm.stats()["map_refused"] == 1 and rig.cm.stats()["errors"] == 1
    finally:
        rig.close()
    rig = Rig(L)
    try:
        d, darr = rl.lend_delta([(0, 1, 1)], lend_gen=0)       # lend_gen 0 is reserved
        assert rig.drv.start(0, 10, grant=400)
        rig.cm.push_lend(d, darr)
        end = rig.drv.finish()
        assert end.status == "error" and "-1009" in str(end.error)
    finally:
        rig.close()


def test_e_a_command_for_a_later_round_waits_in_order(L):
    rig = Rig(L)
    try:
        assert rig.drv.start(0, 10, grant=400)
        d, darr = rl.lend_delta([(0, 5, 5)], lend_gen=1)
        far = 10 + 60
        rig.cm.push_lend(d, darr, at_round=far)
        rig.pump(lambda e: rig.drv.consumed.value >= 40)
        assert rig.map.tier[rig.map.k(0, 5)] == rl.TIER_HOST                    # not before its round
        evs = rig.pump(lambda e: any(x.type == rl.EV_LENT for x in e))
        assert int([x for x in evs if x.type == rl.EV_LENT][0].round) >= far
        assert rig.map.tier[rig.map.k(0, 5)] == LENT
        rig.drv.stop()
    finally:
        rig.close()


def test_f_the_commit_op_costs_microseconds_per_round_without_commands(L):
    rig = Rig(L, gpu_s=0.0)
    try:
        assert rig.drv.start(0, 10, grant=3000)
        rig.pump(lambda e: rig.drv.consumed.value >= 2000)
        rig.drv.stop()
        st = rig.cm.stats()
        assert st["calls"] >= 1900 and st["commits"] == 0
        assert st["commit_ns_sum"] / st["calls"] < 20_000      # < 20 us per round on a loaded CI host (the op is a ring-head compare)
    finally:
        rig.close()


def test_g_a_lend_sets_the_cold_row_from_the_pinned_copy_a_return_clears_it_and_an_uncovered_expert_is_not_lent(L):
    rig = Rig(L)
    m = rig.map
    try:
        m.row_of[m.k(0, 7)] = -1                       # the pinned copy does not cover (0, 7): a copy_miss, the expert must stay resident
        assert rig.drv.start(0, 10, grant=400)
        d, darr = rl.lend_delta([(0, 6, 6), (0, 7, 7)], lend_gen=1)
        rig.cm.push_lend(d, darr)
        evs = rig.pump(lambda e: any(x.type == rl.EV_LENT for x in e))
        assert int([x for x in evs if x.type == rl.EV_LENT][0].b) == 1                  # one lent
        assert m.tier[m.k(0, 6)] == LENT and m.crow[m.k(0, 6)] == m.row_of[m.k(0, 6)] == 1006
        assert m.tier[m.k(0, 7)] == rl.TIER_HOST and m.crow[m.k(0, 7)] == -1
        assert rig.cm.stats()["lend_norow"] == 1
        m.land[m.k(0, 6)] = 4
        lst, arr = rl.ret_list([(0, 6, 6, 0)], ret_gen=4, lend_gen=1)
        rig.cm.push_return(lst, arr)
        rig.pump(lambda e: any(x.type == rl.EV_RETURNED for x in e))
        assert m.tier[m.k(0, 6)] == rl.TIER_HOST and m.crow[m.k(0, 6)] == -1
        rig.drv.stop()                       # the stop may decline the very round that decided the return: the flush command carries the snapshot out at the RUN's end
        rig.w.drv.drain()
        assert not rig.cm.pending()
        assert list(m.d_crow) == list(m.crow) and list(m.d_tier) == list(m.tier)
    finally:
        rig.close()


def test_h_the_lent_code_has_one_source_the_five_card_form_works_and_the_reserved_codes_are_refused(L):
    assert fp.lent_tier(2) == 4 and fp.lent_tier(4) == 6 and fp.lent_tier(4) not in (fp.TIER_CPU, 255) and fp.lent_tier(4) > max(fp.peer_tiers(4))
    for n_peers, want in ((2, 4), (4, 6)):
        w = B2.World(L)
        try:
            drv = rr.RunDriver(w.eng, w.ring, rows=1, block=BLOCK, on_round=lambda o: None, L=L)
            mp = Map()
            kw = mp.kw()
            kw["lent_code"] = fp.lent_tier(n_peers)
            cm = drv.attach_commit(**kw)
            assert cm.lent_code == want
        finally:
            w.close()
    for bad in (0, 3, 255):
        w = B2.World(L)
        try:
            drv = rr.RunDriver(w.eng, w.ring, rows=1, block=BLOCK, on_round=lambda o: None, L=L)
            mp = Map()
            kw = mp.kw()
            kw["lent_code"] = bad
            with pytest.raises(rl.RoundLoopUnavailable):
                drv.attach_commit(**kw)
        finally:
            w.close()


def test_h2_the_commit_keeps_the_tier_maps_lent_active_set_before_the_apply_and_clear_after_the_last_return(L):
    tm = types.SimpleNamespace(lent_code=LENT, lent_active=False, lent_enabled=True, lent_decode_ready=True)
    rig = Rig(L)
    rig.cm.close()
    rig.drv.commit = None
    m = rig.map
    try:
        kw = m.kw()
        kw.pop("lent_code")
        rig.cm = rig.drv.attach_commit(tier_map=tm, **kw)
        body, keep = rig.w.program_body([0, 1])
        rig.drv.install(0, body, keep=keep)
        assert rig.drv.start(0, 10, grant=400)
        d, darr = rl.lend_delta([(0, 3, 3)], lend_gen=1)
        rig.cm.push_lend(d, darr)
        assert tm.lent_active is True                              # set at the PUSH: a classify that runs before the commit applies it already carries the lent mask
        rig.pump(lambda e: any(x.type == rl.EV_LENT for x in e))
        assert tm.lent_active is True and rig.cm.stats()["lent_cells"] == 1
        m.land[m.k(0, 3)] = 2
        lst, arr = rl.ret_list([(0, 3, 3, 0)], ret_gen=2, lend_gen=1)
        rig.cm.push_return(lst, arr)
        rig.pump(lambda e: any(x.type == rl.EV_RETURNED for x in e))
        assert rig.cm.stats()["lent_cells"] == 0 and tm.lent_active is False
        rig.drv.stop()
    finally:
        rig.close()


def test_i_a_commit_decided_in_a_round_the_gate_declines_is_flushed_at_the_runs_end(L):
    """The command is applied at the head of round R, then the gate declines R (its grant ends there): the decision is made, the native op never ran -- the RUN's end flushes
    the snapshot as a one-op COMMAND (otherwise the device tables of the next Python round would lag the mirror)."""
    rig = Rig(L, gpu_s=0.004)
    m = rig.map
    try:
        _lend_all(m, [(0, 9)], 1)
        ctypes.memmove(m.d_tier, m.tier, len(m.tier))                # the boot's upload: the device already shows the loan
        m.land[m.k(0, 9)] = 3
        lst, arr = rl.ret_list([(0, 9, 9, 0)], ret_gen=3, lend_gen=1)
        assert rig.drv.start(0, 10, grant=400)
        rig.pump(lambda e: rig.drv.consumed.value >= 12)
        R = int(rig.w.eng.next_round()) + 6
        rig.drv.gate.stop_round = R                                   # the gate declines round R (WHY_GRANT) ...
        assert rig.cm.push_return(lst, arr, at_round=R) > 0           # ... after the commit op of R applied the return
        end = rig.drv.finish()
        assert end.why == "grant" and end.next_round == R, (end.why, end.next_round, R)
        assert m.tier[m.k(0, 9)] == rl.TIER_HOST                      # decided
        assert not rig.cm.pending()                                   # and carried out by the flush
        rig.w.drv.drain()
        assert list(m.d_tier) == list(m.tier) and list(m.d_crow) == list(m.crow)
        assert fdo.snapshot()["counts"].get("commit_flush") == 1
    finally:
        rig.close()


def test_j_the_copier_retire_hook_runs_after_returned_in_event_order_and_a_slow_claim_is_named(L, caplog):
    rig = Rig(L)
    m = rig.map
    try:
        got = []
        rig.drv.add_retire_hook(lambda g: got.append((g, len([e for e in rig.drv.commit_seen if e.type == rl.EV_LENT]))))
        _lend_all(m, [(0, 1), (0, 2)], 1)
        lst, arr = rl.ret_list([(0, 1, 1, 0), (0, 2, 2, 1)], ret_gen=6, lend_gen=1)
        m.cstate[0] = rl.chunk_word(6, 1)                  # chunk 0 stays 'claimed' for 3 ms: past the 200 us line
        m.cevent[0] = 0xE0

        def finish_claim():
            time.sleep(0.003)
            ctypes.memmove(ctypes.addressof(m.cstate), (ctypes.c_uint32 * 1)(rl.chunk_word(6, 3)), 4)
        th = threading.Thread(target=finish_claim)
        assert rig.drv.start(0, 10, grant=400)
        rig.cm.push_return(lst, arr)
        rig.pump(lambda e: any(x.type == rl.EV_APPLIED for x in e))
        d, darr = rl.lend_delta([(0, 1, 1)], lend_gen=2)
        th.start()
        with caplog.at_level(logging.ERROR, logger=rr.logger.name):
            rig.cm.push_lend(d, darr)
            rig.pump(lambda e: any(x.type == rl.EV_LENT for x in e))
        th.join()
        assert any("DEFECT commit_claim_slow chunk=0" in r.getMessage() for r in caplog.records) and rig.cm.stats()["spin_slow"] >= 1
        assert got == []                                   # the list is still open: no retire yet
        m.land[m.k(0, 2)] = 6                              # expert 1 is lent again (a younger lend), expert 2 lands: the list ends
        rig.cm.ret_complete(6)
        rig.pump(lambda e: any(x.type == rl.EV_RETURNED for x in e))
        assert got == [(6, 1)]                             # retire(6) after RETURNED(6), with the LENT event of the lend that met the list already seen
        rig.drv.stop()
    finally:
        rig.close()


def test_k_no_lend_through_the_commit_way_before_the_decode_path_for_lent_stands(L, caplog):
    """Sitz K's hard gate: the captured decode window has no GPU path for a LENT row -- a lend is refused by name until lent_enabled AND lent_decode_ready."""
    rig = Rig(L)
    rig.cm.close()
    rig.drv.commit = None
    m = rig.map
    try:
        for flags in ((False, False), (True, False), (False, True)):
            tm = types.SimpleNamespace(lent_code=LENT, lent_active=False, lent_enabled=flags[0], lent_decode_ready=flags[1])
            kw = m.kw()
            kw.pop("lent_code")
            cm = rig.drv.attach_commit(tier_map=tm, **kw)
            d, darr = rl.lend_delta([(0, 3, 3)], lend_gen=1)
            with caplog.at_level(logging.ERROR, logger=rr.logger.name):
                assert cm.push_lend(d, darr) == -3
            assert tm.lent_active is False and cm.stats()["lend"] == 0
            cm.close()
            rig.drv.commit = None
        assert any("DEFECT commit_lend_disabled" in r.getMessage() for r in caplog.records)
    finally:
        rig.close()


def test_l_strict_lent_a_loan_without_an_open_return_list_is_a_named_error_and_the_open_list_guards_the_kernel_word(L, caplog):
    """s-e3 C.15 + the owner's decision: ret_gen_open is G from the commit that accepts return list G until RETURNED(G) with nothing pending; a commit that ends with cells on loan
    and no open list is -1014 (a decode round behind it would drop the lent lookups silently); LEND + RETURN for one pass go in together."""
    rig = Rig(L, strict=True)
    m = rig.map
    try:
        assert rig.drv.start(0, 10, grant=400)
        d, darr = rl.lend_delta([(0, 2, 2), (0, 3, 3)], lend_gen=1)
        lst, arr = rl.ret_list([(0, 2, 2, 0), (0, 3, 3, 1)], ret_gen=8, lend_gen=1)
        rig.cm.push_lend(d, darr)                        # the lend ALONE (R: the return list comes at PREFILL_DONE) and the engine keeps issuing decode rounds -> the lease invariant
        with caplog.at_level(logging.ERROR, logger=rr.logger.name):
            end = rig.drv.finish()
        assert end.status == "error" and "-1016" in str(end.error)
        assert any("DEFECT decode_during_lease" in r.getMessage() for r in caplog.records)
    finally:
        rig.close()
    rig = Rig(L, strict=True)
    m = rig.map
    try:
        assert rig.drv.start(0, 10, grant=400)
        d, darr = rl.lend_delta([(0, 2, 2), (0, 3, 3)], lend_gen=1)
        lst, arr = rl.ret_list([(0, 2, 2, 0), (0, 3, 3, 1)], ret_gen=8, lend_gen=1)
        assert m.rgo[0] == 0
        rig.cm.push_lend(d, darr)
        rig.cm.push_return(lst, arr)                     # the SAME commit batch accepts the list: ret_gen_open is never 0 while cells are on loan
        rig.pump(lambda e: any(x.type == rl.EV_LENT for x in e))
        assert m.rgo[0] == 8 and rig.cm.stats()["lent_cells"] == 2
        m.land[m.k(0, 2)] = 8                            # one lands: the other keeps the guard up
        rig.pump(lambda e: rig.cm.stats()["ret_applied"] >= 1)
        assert m.rgo[0] == 8
        m.land[m.k(0, 3)] = 8
        rig.pump(lambda e: any(x.type == rl.EV_RETURNED for x in e))
        assert m.rgo[0] == 0 and rig.cm.stats()["lent_cells"] == 0           # nothing pending: the guard goes down
        rig.drv.stop()
    finally:
        rig.close()


def test_l2_a_complete_list_with_entries_that_never_landed_stays_open_and_reports_once(L):
    rig = Rig(L, strict=True)
    m = rig.map
    try:
        assert rig.drv.start(0, 10, grant=400)
        d, darr = rl.lend_delta([(0, 2, 2), (0, 3, 3)], lend_gen=1)
        lst, arr = rl.ret_list([(0, 2, 2, 0), (0, 3, 3, 1)], ret_gen=9, lend_gen=1)
        rig.cm.push_lend(d, darr)
        rig.cm.push_return(lst, arr)
        m.land[m.k(0, 2)] = 9
        rig.cm.ret_complete(9)                           # the copier is done, expert 3 never landed
        evs = rig.pump(lambda e: any(x.type == rl.EV_RETURNED for x in e))
        rt = [x for x in evs if x.type == rl.EV_RETURNED]
        assert len(rt) == 1 and (int(rt[0].b), int(rt[0].c)) == (1, 1)         # applied 1, pending 1: once
        assert m.rgo[0] == 9 and rig.cm.stats()["lent_cells"] == 1             # the list STAYS open: the guard stays up, no strict error
        rig.pump(lambda e: rig.drv.consumed.value >= 30)
        assert len([x for x in rig.drv.commit_seen if x.type == rl.EV_RETURNED]) == 1 and rig.drv.running is not None
        rig.drv.stop()
    finally:
        rig.close()


def _lease_rig(L, mutant=0):
    rig = Rig(L, strict=True, mutant=mutant)
    return rig, rig.map


def _lend_in_one_commit_pause_at_the_next_round(rig):
    """LEND at round X (its commit), the engine waits at the PAUSE of round X + 1 (prefill-first: no decode round while the pass runs). Returns X + 1."""
    assert rig.drv.start(0, 10, grant=4000)
    rig.pump(lambda e: rig.drv.consumed.value >= 14)
    X = int(rig.w.eng.next_round()) + 8
    rig.drv.pause.at, rig.drv.pause.resume, rig.drv.pause.req = 0, 0, X + 1       # the engine waits at the first round >= X + 1, BEFORE its commit op
    d, darr = rl.lend_delta([(0, 2, 2), (0, 3, 3)], lend_gen=1)
    assert rig.cm.push_lend(d, darr, at_round=X) > 0
    rig.pump(lambda e: any(x.type == rl.EV_LENT for x in e))
    t_end = time.monotonic() + 20
    while rig.drv.paused_round() is None and time.monotonic() < t_end:
        rig.drv.poll()
        time.sleep(0.0005)
    assert rig.drv.paused_round() == X + 1
    return X + 1


def test_q_lend_then_the_pass_then_return_in_two_commits_is_no_error_and_the_lease_closes_at_the_return(L):
    rig, m = _lease_rig(L)
    try:
        R1 = _lend_in_one_commit_pause_at_the_next_round(rig)
        st = rig.cm.stats()
        assert st["lease"] == 1 and st["lent_cells"] == 2 and st["errors"] == 0 and m.rgo[0] == 0        # the pass holds the loan: lease open, no list yet
        lst, arr = rl.ret_list([(0, 2, 2, 0), (0, 3, 3, 1)], ret_gen=8, lend_gen=1)
        assert rig.cm.push_return(lst, arr) > 0                                                           # PREFILL_DONE: the return list is accepted in a LATER commit
        rig.drv.resume_pause(R1)
        rig.pump(lambda e: any(x.type == rl.EV_APPLIED and x.b == rl.CMD_RETURN for x in e))
        st = rig.cm.stats()
        assert st["lease"] == 0 and m.rgo[0] == 8 and st["errors"] == 0                                   # the lease closed with the acceptance; ret_gen_open = G from then on
        m.land[m.k(0, 2)] = 8
        m.land[m.k(0, 3)] = 8
        rig.pump(lambda e: any(x.type == rl.EV_RETURNED for x in e))
        assert m.rgo[0] == 0 and rig.cm.stats()["lent_cells"] == 0
        end = rig.drv.stop()
        assert end.error is None
    finally:
        rig.close()


def test_r_a_decode_round_during_the_lease_is_a_named_defect_and_ends_the_run(L, caplog):
    rig, m = _lease_rig(L)
    try:
        R1 = _lend_in_one_commit_pause_at_the_next_round(rig)
        with caplog.at_level(logging.ERROR, logger=rr.logger.name):
            rig.drv.resume_pause(R1)                      # no return list accepted: the next round would be a DECODE round during the lease
            end = rig.drv.finish()
        assert end.status == "error" and "-1016" in str(end.error)
        assert any("DEFECT decode_during_lease" in r.getMessage() for r in caplog.records)
        assert rig.cm.stats()["errors"] == 1 and fdo.snapshot()["counts"].get("decode_during_lease") == 1
    finally:
        rig.close()


def test_s_mutant_lease_open_never_set_goes_red(L):
    """Without the lease the two-commit form is the OLD error: cells on loan and no open list right after the LEND commit (-1014) -- the lease is what makes it legal."""
    rig, m = _lease_rig(L, mutant=4)
    try:
        assert rig.drv.start(0, 10, grant=4000)
        rig.pump(lambda e: rig.drv.consumed.value >= 14)
        d, darr = rl.lend_delta([(0, 2, 2)], lend_gen=1)
        rig.cm.push_lend(d, darr)
        end = rig.drv.finish()
        assert end.status == "error" and "-1014" in str(end.error), (end.status, end.error)
        assert rig.cm.stats()["lease"] == 0
    finally:
        rig.close()
