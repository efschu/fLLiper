"""S-E3 C.16 in the COMMIT op: the chunk word carries the list's generation (ABA), a superseded return list stays PROTECTED until its copier is done, real threads
(copier / engine) on the word, mutants.

  * word = (ret_gen & 0x3FFFFF) << 2 | state; the op's CAS is (G,0)->(G,2) on the WHOLE word; a word of another generation is the named error -1015, never a hit;
    mutant 1 (generation ignored) turns it into a silent discard of the NEW list's chunk -- the test sees that damage;
  * a list replaced while its chunks may fly is protected: a LEND of one of its slots still discards / waits its event; RETURNED(old) (-> Copier.retire) comes only when the
    copier reports the old list complete; mutant 2 (no protection) loses the wait;
  * real threads: a copier thread (CAS (G,0)->(G,1), issue, store (G,3) with the event) against the engine's lend at random offsets: issued => the engine waited its event;
    not issued => the word is (G,2) and the copier's CAS failed; never both, never neither.
"""

from __future__ import annotations

import importlib.util
import os
import random
import sys
import threading
import time

import pytest

torch = pytest.importorskip("torch")

from flliper.srt.speculative import formhp_round_loop as rl  # noqa: E402
from flliper.srt.speculative import formhp_round_run as rr  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=90, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass


def _load(name, fname):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), fname)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


S3 = _load("_s3_world_chunk", "test_formhp_decodeown_s3_commit_1107.py")
Rig = S3.Rig
cw = rl.chunk_word


@pytest.fixture(scope="module")
def L():
    return rl.lib()


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP_RUN", "1")
    rr.reset_for_tests()
    yield
    rr.reset_for_tests()


def test_the_word_encoding_and_the_atomic_helper_are_the_spec(L):
    assert cw(5, 3) == (5 << 2) | 3 and cw(0x3FFFFF + 2, 1) == (1 << 2) | 1          # 22 bits of generation
    import ctypes

    w = (ctypes.c_uint32 * 1)(cw(7, 0))
    assert rl.u32_cas(ctypes.addressof(w), cw(7, 0), cw(7, 1), L) == cw(7, 0) and w[0] == cw(7, 1)      # swapped: the observed word is the expected one
    assert rl.u32_cas(ctypes.addressof(w), cw(6, 1), cw(6, 3), L) == cw(7, 1) and w[0] == cw(7, 1)      # a CAS from ANOTHER generation never succeeds


def _aba(L, mutant):
    rig = Rig(L, mutant=mutant)
    m = rig.map
    try:
        lst, arr = rl.ret_list([(0, 2, 2, 0)], ret_gen=5, lend_gen=1)
        m.tier[m.k(0, 2)] = S3.LENT
        m.lendg[m.k(0, 2)] = 1
        m.cstate[0] = cw(6, 0)                         # the slot was REUSED by list 6 before list 5 was retired (a protocol violation) and armed for it
        assert rig.drv.start(0, 10, grant=400)
        rig.cm.push_return(lst, arr)
        rig.pump(lambda e: any(x.type == rl.EV_APPLIED for x in e))
        d, darr = rl.lend_delta([(0, 2, 2)], lend_gen=2)
        rig.cm.push_lend(d, darr)
        end = rig.drv.finish()
        return end, int(m.cstate[0]), rig.cm.stats()
    finally:
        rig.close()


def test_m_a_word_of_another_generation_is_the_named_error_never_a_hit_and_the_aba_mutant_is_red(L):
    end, word, st = _aba(L, 0)
    assert end.status == "error" and "-1015" in str(end.error) and word == cw(6, 0)       # named, and the new list's pending chunk is untouched
    end_m, word_m, _ = _aba(L, 1)                                                          # mutant: the generation is ignored
    assert word_m == cw(6, 2) and "-1015" not in str(end_m.error)                          # it DISCARDED the NEW list's chunk: the damage the generation prevents


def _protect(L, mutant):
    rig = Rig(L, mutant=mutant)
    m = rig.map
    try:
        for e in (2, 3):
            m.tier[m.k(0, e)] = S3.LENT
            m.lendg[m.k(0, e)] = 1
        l7, a7 = rl.ret_list([(0, 2, 2, 0), (0, 3, 3, 1)], ret_gen=7, lend_gen=1)
        l8, a8 = rl.ret_list([(0, 4, 4, 2)], ret_gen=8, lend_gen=1)
        m.cstate[0], m.cstate[1], m.cstate[2] = cw(7, 0), cw(7, 3), cw(8, 0)
        m.cevent[1] = 0xE7
        retired = []
        rig.drv.add_retire_hook(retired.append)
        assert rig.drv.start(0, 10, grant=400)
        rig.cm.push_return(l7, a7)
        rig.cm.push_return(l8, a8)                      # list 7 is replaced while its chunk 1 is issued (its copier is not done)
        rig.pump(lambda e: len([x for x in e if x.type == rl.EV_APPLIED]) >= 2)
        d, darr = rl.lend_delta([(0, 2, 2), (0, 3, 3)], lend_gen=2)     # a new pass takes slots of list 7's chunks 0 and 1
        rig.cm.push_lend(d, darr)
        rig.pump(lambda e: any(x.type == rl.EV_LENT for x in e))
        rig.pump(lambda e: rig.drv.consumed.value >= 30)               # a round issues the native op: the stream wait
        res = dict(waits=list(rig.waits), word0=int(m.cstate[0]), retired_early=list(retired))
        rig.cm.ret_complete(7)                           # the copier reports list 7 complete: now it may be retired
        rig.pump(lambda e: any(x.type == rl.EV_RETURNED and int(x.a) == 7 for x in e))
        res["retired_after"] = list(retired)
        rig.drv.stop()
        return res
    finally:
        rig.close()


def test_n_a_replaced_return_list_stays_protected_until_its_copier_is_done_and_retire_comes_then(L):
    r = _protect(L, 0)
    assert 0xE7 in r["waits"] and r["word0"] == cw(7, 2)          # the old list's chunk 1 still holds the pass back (event), chunk 0 is discarded
    assert 7 not in r["retired_early"] and 7 in r["retired_after"]  # (list 8 itself had nothing to return and ends at once) RETURNED(7) -> retire only after the copier's complete, never at the replacement
    bad = _protect(L, 2)                                          # mutant: no protection of the replaced list
    assert 7 in bad["retired_early"]                              # and its retire comes at the replacement, while its chunk is still in flight
    assert 0xE7 not in bad["waits"] and bad["word0"] == cw(7, 0)  # the wait and the discard are lost -- the bytes the pass computes on could be overwritten


def test_o_real_threads_copier_against_the_engine_never_both_never_neither(L):
    rig = Rig(L, n_chunks=2, gpu_s=0.001)
    m = rig.map
    rnd = random.Random(11)
    try:
        assert rig.drv.start(0, 10, grant=3000)
        for trial in range(24):
            G = 100 + trial
            layer, e0, e1 = trial // 16, (2 * trial) % 16, (2 * trial + 1) % 16
            for e in (e0, e1):
                m.tier[m.k(layer, e)] = S3.LENT
                m.lendg[m.k(layer, e)] = 1
            lst, arr = rl.ret_list([(layer, e0, e0, 0), (layer, e1, e1, 1)], ret_gen=G, lend_gen=1)
            m.cstate[0], m.cstate[1] = cw(G, 0), cw(G, 0)          # Copier.start arms the list BEFORE the engine can see it
            m.cevent[0], m.cevent[1] = 0, 0
            rig.cm.push_return(lst, arr)
            rig.pump(lambda ev, G=G: any(x.type == rl.EV_APPLIED and x.b == rl.CMD_RETURN for x in rig.drv.commit_seen[-8:]))
            issued = {}
            before = len(rig.waits)
            a, b = rnd.uniform(0, 0.004), rnd.uniform(0, 0.004)
            ev_ids = {0: 0x1000 + 2 * trial, 1: 0x1001 + 2 * trial}

            def copier(G=G, issued=issued, ev_ids=ev_ids, a=a, b=b):
                for c in (0, 1):
                    time.sleep(a if c == 0 else b)
                    addr = __import__("ctypes").addressof(m.cstate) + 4 * c
                    got = rl.u32_cas(addr, cw(G, 0), cw(G, 1), L)
                    if got != cw(G, 0):
                        issued[c] = False                           # the engine discarded it first: skip
                        continue
                    time.sleep(rnd.uniform(0, 0.002))               # the issue window
                    m.cevent[c] = ev_ids[c]
                    rl.u32_cas(addr, cw(G, 1), cw(G, 3), L)
                    issued[c] = True
            th = threading.Thread(target=copier)
            d, darr = rl.lend_delta([(layer, e0, e0), (layer, e1, e1)], lend_gen=2)
            th.start()
            time.sleep(rnd.uniform(0, 0.004))
            rig.cm.push_lend(d, darr)
            th.join()
            rig.pump(lambda ev, n=len([x for x in rig.drv.commit_seen if x.type == rl.EV_LENT]): len([x for x in rig.drv.commit_seen if x.type == rl.EV_LENT]) > n - 1 and
                     len([x for x in rig.drv.commit_seen if x.type == rl.EV_LENT]) >= trial + 1)
            target = int(rig.drv.consumed.value) + 6
            rig.pump(lambda ev, t=target: rig.drv.consumed.value >= t)        # the round(s) behind the commit issued their stream waits
            for c in (0, 1):
                word = int(m.cstate[c])
                if issued[c]:
                    assert ev_ids[c] in rig.waits[before:], (trial, c, "issued but the engine did not wait its event")
                    assert word == cw(G, 3)
                else:
                    assert word == cw(G, 2), (trial, c, "not issued but not discarded", hex(word))
            rig.cm.ret_complete(G)
        rig.drv.stop()
        assert rig.cm.stats()["errors"] == 0
    finally:
        rig.close()


def test_p_a_long_protected_list_is_never_trimmed_by_age_and_a_full_table_is_named_not_released(L, caplog):
    import logging

    rig = Rig(L, n_chunks=4, gpu_s=0.001)
    m = rig.map
    try:
        for e in (2, 3):
            m.tier[m.k(0, e)] = S3.LENT
            m.lendg[m.k(0, e)] = 1
        l7, a7 = rl.ret_list([(0, 2, 2, 0), (0, 3, 3, 1)], ret_gen=7, lend_gen=1)
        l8, a8 = rl.ret_list([(0, 4, 4, 2)], ret_gen=8, lend_gen=1)
        m.cstate[0], m.cstate[1], m.cstate[2] = cw(7, 0), cw(7, 3), cw(8, 0)
        m.cevent[1] = 0xE7
        assert rig.drv.start(0, 10, grant=6000)
        rig.cm.push_return(l7, a7)
        rig.cm.push_return(l8, a8)                      # list 7 is protected from here on (its copier never completes in this test until the end)
        rig.pump(lambda e: len([x for x in e if x.type == rl.EV_APPLIED]) >= 2)
        assert ("ret", 7) in rig.cm._keep
        for i in range(300):                            # 300 more commands pass: the old trim (> 256 entries drops the oldest 128) would have freed list 7's arrays
            d, darr = rl.lend_delta([(1, i % 16, i % 16)], lend_gen=2 + i)
            while rig.cm.push_lend(d, darr) < 0:
                time.sleep(0.001)
                rig.drv.poll()
        rig.pump(lambda e: len([x for x in e if x.type == rl.EV_APPLIED and x.b == rl.CMD_LEND]) >= 300)
        assert ("ret", 7) in rig.cm._keep and len(rig.cm._keep) <= 3                # list 7 (+ the open list 8): held; the 300 applied lends were released by their events
        assert rig.cm.keep_peak < 250 and rig.cm.keep_overflow == 0           # bounded by the commands in flight, not by age
        # a table that fills up anyway is NAMED and counted, nothing is released early
        rig.cm.keep_limit = 1
        with caplog.at_level(logging.ERROR, logger=rl.logger.name):
            l9, a9 = rl.ret_list([(0, 5, 5, 3)], ret_gen=9, lend_gen=1)
            rig.cm.push_return(l9, a9)
        assert rig.cm.keep_overflow >= 1 and any("DEFECT commit_keep_full" in r.getMessage() for r in caplog.records)
        assert ("ret", 7) in rig.cm._keep and ("ret", 9) in rig.cm._keep
        rig.cm.ret_complete(9)                          # 7 < 9: complete(9) completes every older list: the protected one is dropped and released
        rig.pump(lambda e: any(x.type == rl.EV_RETURNED and int(x.a) == 7 for x in e))
        assert ("ret", 7) not in rig.cm._keep
        rig.drv.stop()
    finally:
        rig.close()
