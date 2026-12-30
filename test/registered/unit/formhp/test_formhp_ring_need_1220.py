# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1220 (r1, ueber main, PLAN nemochonk-flash-1220 §6): the host's Marlin form ring is sized from
its NEED (``formhp_formstore.ring_need``) and a small ring refuses by name instead of breaking.

Device 20.12.2026 (1-Mio.-Betrieb c20bfdd17a): the 10 GiB ring of before held NOTHING -- "ring=0/3208", "loads_host=0 loads_peer=0",
"xchg_no_buffer=18984" -- 10 GiB page-locked in /dev/shm and in both 3080 processes.

Pinned (CPU, plain pytest): (1) ring_need -- an explicit FLLIPER_FORMHP_FORMSTORE_HOST_MARLIN_MIB wins, else max(2 x batch, rate x hold x safety)
slots; (2) a ring whose every slot is held raises RingFull (a LookupError: the executor's launch takes it as a miss) and gives back every slot
the failing call had taken -- before: a TypeError (no busy copy to wait for) or synchronize() on a handed-out slot; (3) ready_or_prefetch says
NOT ready when no read could start (before: True, and the caller's lease read on the scheduler thread); (4) the switch-over probe of the
buffer-swap executor takes a quarter of the ring per card. MUTANTS (by hand): _victim waiting on a handed-out slot -> FormStoreError, not
RingFull; get_many without the give-back -> a leaked slot (the next call is refused although a slot was free).
"""

from __future__ import annotations

import os
import tempfile
import types
import zlib
from unittest import mock

import pytest
import torch

from flliper.srt.layers.moe import formhp_formstore as FS
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

E = 12
NB = 256 * 1024 - 64   # one field: the record is 256 KiB - 64 B, the stride one page-aligned 256 KiB -> 4 slots a MiB


def _file(tmp):
    table, rb, stride = FS.record_layout({"payload": ((NB,), torch.uint8)})
    hdr = FS.make_header("test-form", {"g": 1}, table, rb, stride, 1, E, "fp")
    path = os.path.join(tmp, "f.bin")
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
    os.ftruncate(fd, int(hdr["data_off"]) + E * stride)
    FS.write_header(fd, hdr)
    crc = []
    for e in range(E):
        rec = bytes([(e * 7 + i) % 251 for i in range(64)]) * (stride // 64)
        os.pwrite(fd, rec, int(hdr["data_off"]) + e * stride)
        crc.append(zlib.crc32(rec[:rb]) & 0xFFFFFFFF)
    import array

    os.pwrite(fd, array.array("I", crc).tobytes(), int(hdr["crc_off"]))
    hdr["complete"] = True
    FS.write_header(fd, hdr)
    os.close(fd)
    return path, table, stride


def _store(path, table, mib=1):
    return FS.FormStore(path, mib, form="test-form", geometry={"g": 1}, fields=table, fingerprint="fp", readers=2, log=lambda s: None)


def test_r1_ring_need_an_explicit_size_wins_else_the_need():
    stride = 3346432   # the Mistral MXFP4 Marlin record (FORMHP-FORMSTORE OPEN ... stride 3346432)
    with mock.patch.dict(os.environ, {FS.ENV_HOST_MARLIN_MIB: "10240"}):
        mib, slots, why = FS.ring_need(stride)
        assert mib == 10240 and slots == (10240 << 20) // stride == 3208 and "(set)" in why
    env = {k: "" for k in (FS.ENV_HOST_MARLIN_MIB, FS.ENV_NEED_RATE, FS.ENV_NEED_HOLD_S, FS.ENV_NEED_BATCH, FS.ENV_NEED_SAFETY)}
    with mock.patch.dict(os.environ, env):
        mib, slots, why = FS.ring_need(stride)
        # max(2 x 64, ceil(43 x 0.5 x 4) = 86) = 128 slots = 409 MiB
        assert slots == 128 and mib == -(-128 * stride // (1 << 20)) == 409, (mib, slots, why)
        assert "need:" in why and "128 slots" in why
    with mock.patch.dict(os.environ, dict(env, **{FS.ENV_NEED_RATE: "200", FS.ENV_NEED_HOLD_S: "1.5"})):
        mib, slots, _why = FS.ring_need(stride)
        assert slots == 1200                                   # ceil(200 x 1.5 x 4) above 2 x 64
    with mock.patch.dict(os.environ, dict(env, **{FS.ENV_NEED_BATCH: "300"})):
        assert FS.ring_need(stride)[1] == 600                  # two batches
    with mock.patch.dict(os.environ, env):
        # r1b: the records a boot keeps on purpose (the prefill relief's, Linie v100) come on top of the need
        mib, slots, why = FS.ring_need(stride, keep=59)
        assert slots == 128 + 59 and "kept 59" in why
    from flliper.srt.layers.moe import formhp_pf_relief as PR

    with mock.patch.object(PR, "keep_records", create=True, new=lambda: 59):
        assert FS.keep_records_at_boot() == (59, "prefill relief keeps 59")
    if not hasattr(PR, "keep_records"):
        assert FS.keep_records_at_boot() == (0, "no keeper")


def test_r1_a_full_ring_refuses_by_name_and_gives_back_what_the_call_took():
    with tempfile.TemporaryDirectory() as tmp:
        path, table, stride = _file(tmp)
        st = _store(path, table)
        assert st.n_slots == 4
        held = st.get_many([(0, 0), (0, 1), (0, 2), (0, 3)])          # every slot handed out, none released
        assert all(r is not None for r in held)
        with pytest.raises(FS.RingFull) as ei:
            st.get_many([(0, 4)])
        assert isinstance(ei.value, LookupError) and "ring full" in str(ei.value)
        assert len(st.lru) == 4 and not st.free_slots and st.stats["ring_full"] == 1
        # a call that hit (0, 0) and then needed a victim: refused, and (0, 0)'s mark is as it was (still handed out by the first call)
        with pytest.raises(FS.RingFull):
            st.get_many([(0, 0), (0, 5)])
        assert (0, 5) not in st.lru and len(st.lru) == 4
        st.release_now(0, 0)
        # one slot to give: (0, 4) takes it, (0, 5) finds none -- refused, and (0, 4)'s slot goes back (its read never started: a key left in the
        # ring here would be a later "hit" on bytes nobody read)
        with pytest.raises(FS.RingFull):
            st.get_many([(0, 4), (0, 5)])
        assert (0, 4) not in st.lru and (0, 5) not in st.lru and len(st.free_slots) == 1
        # the free slot serves (0, 4) now, the bytes are the file's record
        got = st.get_many([(0, 4)])[0]
        assert got is not None and (0, 0) not in st.lru and (0, 4) in st.lru
        want = bytes([(4 * 7 + i) % 251 for i in range(64)])
        assert bytes(got[:64].tolist()) == want
        # every slot handed out again, and every one marked as being read in the background (no copy to wait for): refused, not a TypeError
        for k in list(st.lru):
            st.busy[st.lru[k]] = FS._PREFETCHING
        with pytest.raises(FS.RingFull):
            st.get_many([(0, 9)])


def test_r1_ready_or_prefetch_is_not_ready_when_no_read_can_start():
    with tempfile.TemporaryDirectory() as tmp:
        path, table, _stride = _file(tmp)
        st = _store(path, table)
        st.get_many([(0, 0), (0, 1), (0, 2), (0, 3)])
        assert st.ready_or_prefetch([(0, 6)]) is False                 # before r1: True -> the lease read on the caller's thread
        assert st.stats["ready_full"] == 1
        assert st.ready_or_prefetch([(0, 1)]) is True                  # in the ring: ready
        for e in range(4):
            st.release_now(0, e)
        ok = st.ready_or_prefetch([(0, 6)])                            # a slot is free now: its background read starts
        import time

        t0 = time.time()
        while not ok and time.time() - t0 < 10:
            time.sleep(0.01)
            ok = st.ready_or_prefetch([(0, 6)])
        assert ok and (0, 6) in st.lru


def test_r1_the_switch_probe_takes_a_quarter_of_the_ring_per_card():
    from flliper.srt.layers.moe import formhp_bufswap_exec as BX
    from flliper.srt.layers.moe import formhp_bufswap_lanes as LN

    small = types.SimpleNamespace(n_slots=128)
    ex = BX.BufSwapHost(types.SimpleNamespace(), None, {LN.RING_MARLIN: small}, [], lambda *a: None)
    assert ex.ring_slots == 128 and ex.probe_window == 32 and ex.probe_rows == 32
    big = types.SimpleNamespace(n_slots=3208)
    ex = BX.BufSwapHost(types.SimpleNamespace(), None, {LN.RING_MARLIN: big}, [], lambda *a: None)
    assert ex.probe_window == 256 and ex.probe_rows == 480                # a large ring: the probe of before
