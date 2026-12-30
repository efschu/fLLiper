# SPDX-License-Identifier: Apache-2.0
"""S-E1 steps 1 + 3 on the card (prepared, NOT run by the seat that wrote it; run by tools/formhp/decodeown_device_check.py inside a gpuq window, <= 5 min, ONE card):
the real C++ engine on a real CUDA stream (the s2b2 calibrated card: prep / verify / tail graphs), the ring at depth 64:

  G1  ring 64 absorbs a consumer pause of ~12 rounds on the card (10 ms rounds): the engine's back-pressure wait is ~0 (ring 8: the same pause costs it ms), every round's
      slot carries E / generation, tokens byte-identical to the reference;
  G2  a SWITCH command at the head of a round (REDO, no pause) with the real driver: the rounds go on byte-identical to the reference across it, E + 1, new generation;
  G3  the COMMIT op's stream work on a real stream: the map snapshot H2D lands on the device tables, and a chunk event of a copier (a card sleep on a side stream) held a round:
      the engine's cuStreamWaitEvent made the CARD wait (the round after the commit publishes >= 60 ms later), the host did not (engine host ms per round stays small).
The composer (formhp_df_switch) itself needs the real model's keys: its device check is a loaded boot (see the checklist in tools/formhp/decodeown_device_check.py --plan).
"""

from __future__ import annotations

import ctypes
import importlib.util
import os
import sys
import time

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or os.environ.get("TRITON_INTERPRET") == "1", reason="the round engine on a real CUDA stream")

from flliper.srt.speculative import formhp_cxx_tail as ct  # noqa: E402
from flliper.srt.speculative import formhp_df_run as dfr  # noqa: E402
from flliper.srt.speculative import formhp_round_loop as rl  # noqa: E402
from flliper.srt.speculative import formhp_round_run as rr  # noqa: E402


def _load(name, fname):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), fname)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


g2 = _load("_s2b2_gpu_world", "test_formhp_cxxrun_s2b2_gpu_1105.py")
ROWS, BLOCK = g2.ROWS, g2.BLOCK


@pytest.fixture(scope="module")
def dev():
    name = torch.cuda.get_device_name(0)
    if "5090" not in name and os.environ.get("FORMHP_CXXRUN_GPU_ANY") != "1":
        pytest.skip(f"card 0 is {name!r}, not the RTX 5090 (the check script resolves it by name into CUDA_VISIBLE_DEVICES)")
    print(f"FORMHP-DECODEOWN-GPU card={name}")
    return torch.device("cuda", 0)


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP_RUN", "1")
    rr.reset_for_tests()
    yield
    rr.reset_for_tests()


class Rig:
    """The calibrated card with its engine / ring REPLACED by ones of ``ring`` slots (the card's own is 8)."""

    def __init__(self, dev, ring):
        self.card = g2.Card(dev)
        c = self.card
        self.ring = ct.ResultRing(block=BLOCK, ring=ring, backend="cuda")
        self.eng = rl.Engine(c.drv, ring=ring, spin_timeout_ns=int(10e9))
        from flliper.srt.speculative import formhp_round_record as rrec

        tail = rl.Program(keep=[c])
        tail.add(rl.Op(rl.OP_GRAPH, a=rrec.graph_exec(c.g_tail), name="seg.tail"))
        for op in self.ring.ops(c.out, c.commit, c.bonus32, c.nsl, ROWS):
            tail.add(op)
        cmd = rl.Program(keep=[c])
        for op in [*c.prep_ops, *c.verify_ops, *tail.ops]:
            cmd.add(op)
        self.eng.set_program(1, cmd)
        chain, ckeep = dfr.DfRun.chain_ops(c.de, c.te)
        self.body, self.keep = rr.full_round_body(None, [*chain, *c.prep_ops, *c.verify_ops], list(tail.ops))
        self.keep = [*self.keep, ckeep, c]
        c.load_live((5, 9), (100, 200))
        r = self.eng.run_command(1, 99)
        assert r.status == rl.DONE
        c.stream.synchronize()
        self.got = []
        self.drv = rr.RunDriver(self.eng, self.ring, rows=ROWS, block=BLOCK, on_round=lambda o: self.got.append(o))
        self.cm = None

    def close(self):
        self.eng.close()
        self.ring.close()
        self.card.close()


def _watch_ring(ring, first, n):
    """Publish times (ns) of rounds first .. first + n - 1 on ``ring`` (a daemon thread; None = not published within 5 s)."""
    import threading

    times = {}

    def run():
        for r in range(first, first + n):
            ok, t = rl.wait_u64(ring.seq_host(r), r + 1, spin_us=2000.0, nap_us=5.0, timeout_s=5.0)
            times[r] = t if ok else None

    th = threading.Thread(target=run, daemon=True)
    th.start()
    return th, times


def _bp_ms(rig, first, n):
    return sum(rr.bp_wait_ms(t) for t in rig.eng.trace(first, n))


def _check_tokens(rig, F0):
    ref = g2.ref_rounds(len(rig.got) + 1)       # round 99 was the command (index 0 of the reference)
    for i, o in enumerate(rig.got):
        t, c, nb, nl = ref[i + 1]
        assert o.tokens.tolist() == t and o.commit.tolist() == c, f"round {o.round} differs from the reference"


def _drive(rig, until, stall_at=None, stall_s=0.0):
    t_end = time.monotonic() + 60.0
    stalled = False
    end = None
    while end is None and time.monotonic() < t_end:
        if stall_at is not None and not stalled and int(rig.drv.consumed.value) >= stall_at:
            stalled = True
            time.sleep(stall_s)
        end = rig.drv.step()
        if end is None and until(rig):
            return None
        time.sleep(0.0002)
    return end


def test_g1_ring_64_absorbs_a_consumer_pause_ring_8_does_not_and_slots_carry_e_and_generation(dev):
    bps = {}
    for ring in (64, 8):
        rig = Rig(dev, ring)
        try:
            rig.drv.install(7, rig.body, keep=rig.keep)
            assert rig.drv.start(7, 100, grant=90, hold_prev=1)
            end = _drive(rig, lambda r: False, stall_at=110, stall_s=0.12)
            assert end is not None and end.why == "grant" and end.error is None, end
            bps[ring] = _bp_ms(rig, 100, 90)
            _check_tokens(rig, 100)
            if ring == 64:
                assert {o.gen for o in rig.got} == {int(rig.drv.gate.gen)} and {o.epoch for o in rig.got} == {int(rig.drv.gate.epoch)} and rig.drv.gen_mismatch == 0
        finally:
            rig.close()
    print(f"FORMHP-DECODEOWN-GPU g1 bp_ms ring64={bps[64]:.1f} ring8={bps[8]:.1f}")
    assert bps[64] < 15.0 and bps[8] > 40.0, bps


def test_g2_a_switch_command_at_the_round_head_goes_on_byte_identical_with_e_plus_one(dev):
    rig = Rig(dev, 64)
    try:
        rig.cm = rig.drv.attach_commit(strict_lent=False, lent_code=4)
        rig.drv.install(7, rig.body, keep=rig.keep)
        t, gl = rig.drv.composition(ROWS, max_len=[1 << 40] * ROWS, leave=True)
        rig.drv.install(8, rig.body, keep=[*rig.keep, t, gl], pre=[rl.gate_load_op(gl, rig.drv.L)], live=True)
        assert rig.drv.start(7, 100, grant=70, hold_prev=1)
        e0 = int(rig.drv.gate.epoch)
        assert _drive(rig, lambda r: int(r.drv.consumed.value) >= 120) is None
        assert rig.drv.switch_cmd(8, rows=ROWS, order=True) is not None
        end = _drive(rig, lambda r: False)
        assert end is not None and end.why == "grant" and end.error is None and rig.drv.pauses == 0, end
        S = rig.drv.comps[0][0]
        assert {o.epoch for o in rig.got if o.round >= S} == {e0 + 1} and {o.gen for o in rig.got if o.round >= S} == {int(t.gen)}
        _check_tokens(rig, 100)
        assert rig.cm.stats()["errors"] == 0 and rig.cm.stats()["redo"] == 1
    finally:
        rig.close()


def test_g3_the_commit_ops_stream_work_on_a_real_stream_snapshot_h2d_and_the_card_waits_the_chunk_event(dev):
    rig = Rig(dev, 64)
    L_, E_ = 2, 16
    n = L_ * E_
    try:
        tier = torch.zeros(n, dtype=torch.uint8).pin_memory()
        slot = torch.arange(n, dtype=torch.int16).pin_memory() % E_
        lendg = torch.zeros(n, dtype=torch.int32).pin_memory()
        land = torch.zeros(n, dtype=torch.int32).pin_memory()
        crow = torch.full((n,), -1, dtype=torch.int32).pin_memory()
        row_of = torch.arange(n, dtype=torch.int32).pin_memory() + 500
        d_tier, d_slot, d_lend, d_crow = (torch.zeros(n, dtype=dt, device=dev) for dt in (torch.uint8, torch.int16, torch.int32, torch.int32))
        d_slot.copy_(slot, non_blocking=False)
        stride = 4 * ((n * 4 + 63) // 64 * 64) + 64
        snaps = torch.zeros(stride * rl.CM_SNAPS, dtype=torch.uint8).pin_memory()
        cstate = torch.zeros(4, dtype=torch.int32).pin_memory()
        cevent = torch.zeros(4, dtype=torch.int64).pin_memory()
        rgo = torch.zeros(16, dtype=torch.int32).pin_memory()
        side = torch.cuda.Stream(dev)
        ev = torch.cuda.Event()
        with torch.cuda.stream(side):
            torch.cuda._sleep(int(0.35 * 2.0e9))     # ~175 ms on a 2 GHz clock: the copier's chunk is "in flight"
            ev.record(side)
        cstate[1] = rl.chunk_word(2, 3)
        cevent[1] = int(ev.cuda_event)
        rig.cm = rig.drv.attach_commit(layers=L_, experts=E_, tier_of=tier.data_ptr(), slot_of=slot.data_ptr(), lend_gen_of=lendg.data_ptr(), land_gen=land.data_ptr(),
                                       chunk_state=cstate.data_ptr(), chunk_event=cevent.data_ptr(), n_chunks=4, cpu_row=crow.data_ptr(), row_of=row_of.data_ptr(),
                                       dev_tier=d_tier.data_ptr(), dev_slot=d_slot.data_ptr(), dev_lend=d_lend.data_ptr(), dev_cpu_row=d_crow.data_ptr(),
                                       snap_base=snaps.data_ptr(), snap_stride=stride, ret_gen_open=rgo.data_ptr(), lent_code=4, strict_lent=False)
        rig.drv.install(7, rig.body, keep=rig.keep)
        th, times = _watch_ring(rig.ring, 100, 60)      # <= ring depth (64): the sequential poller cannot be lapped by the wrapping slots            # the RIG's ring (the RUN publishes there); g2._watch(rig.card, ...) watched the CARD's own 8-slot ring -- nothing was ever published into it
        assert rig.drv.start(7, 100, grant=80, hold_prev=1)
        assert _drive(rig, lambda r: int(r.drv.consumed.value) >= 110) is None
        lst, arr = rl.ret_list([(0, 5, 5, 1)], ret_gen=2, lend_gen=1)
        d, darr = rl.lend_delta([(0, 5, 5)], lend_gen=1)
        rig.cm.push_return(lst, arr)
        rig.cm.push_lend(d, darr)
        end = _drive(rig, lambda r: False)
        th.join(60.0)
        assert end is not None and end.error is None and rig.cm.stats()["waits"] == 1, (end, rig.cm.stats())
        torch.cuda.synchronize(dev)
        assert d_tier.cpu().tolist() == tier.tolist() and d_crow.cpu().tolist() == crow.tolist() and int(tier[5]) == 4 and int(crow[5]) == 505
        gaps = [(times[r + 1] - times[r]) / 1e6 for r in range(100, 159) if times.get(r) and times.get(r + 1)]
        assert gaps, f"NO publication was measured ({sum(1 for v in times.values() if v)} of {len(times)} rounds timed): the test would not measure the card's wait for the chunk event"
        print(f"FORMHP-DECODEOWN-GPU g3 max publish gap {max(gaps):.1f} ms, median {sorted(gaps)[len(gaps) // 2]:.1f} ms, engine host p90 "
              f"{sorted(rig.drv._host)[int(0.9 * (len(rig.drv._host) - 1))]:.2f} ms")
        assert max(gaps) >= 60.0, "the card did not wait for the chunk event"
        assert sorted(rig.drv._host)[int(0.9 * (len(rig.drv._host) - 1))] < 2.0, "the HOST waited (engine host time per round)"
    finally:
        rig.close()


def test_g4_the_lent_landing_wait_on_the_card_system_scope_acquire_on_host_mapped_words(dev):
    """s-e3 C.15 variant B on the card: the SAME device function the put kernels call (formhp_lent_wait), launched as its one-block selftest kernel. land_gen / ret_gen_open /
    stats live in pinned host memory (UVA: the kernel reads them with system-scope acquire loads), the configuration goes through cudaMemcpyToSymbol (formhp_xchg_lent_config).
    A host thread lands the expert after ~40 ms: the kernel must still be running before, finish after, and count the spin; a bound of 5 ms with nothing landing is a counted give-up."""
    import threading

    from flliper.srt.layers.moe import formhp_graph_ops as ops
    from flliper.srt.speculative import formhp_decodeown as fdo

    lib = ops.graph_lib()
    vp, i32, u32 = ctypes.c_void_p, ctypes.c_int32, ctypes.c_uint32
    lib.formhp_xchg_launch_lent_wait_selftest.argtypes = [vp, u32, vp, u32, i32, i32, vp]
    lib.formhp_xchg_launch_lent_wait_selftest.restype = ctypes.c_int
    lib.formhp_xchg_lent_config.argtypes = [ctypes.POINTER(fdo.LentCfgC)]
    lib.formhp_xchg_lent_config.restype = ctypes.c_int
    E_, LAYERS = 16, 3
    land = torch.zeros(LAYERS * E_, dtype=torch.int32).pin_memory()
    rgo = torch.zeros(16, dtype=torch.int32).pin_memory()
    stats = torch.zeros(5, dtype=torch.int64).pin_memory()
    ids = torch.tensor([3, 3, 1, 5], dtype=torch.int32, device=dev)
    tier = torch.zeros(E_, dtype=torch.uint8, device=dev)
    tier[3] = tier[5] = 4
    stream = torch.cuda.Stream(dev)

    def configure(code, spin_max_ns):
        cfg = fdo.LentCfgC(land.data_ptr(), rgo.data_ptr(), stats.data_ptr(), spin_max_ns, code, E_, (ctypes.c_uint32 * 2)(0, 0))
        assert lib.formhp_xchg_lent_config(ctypes.byref(cfg)) == 0
        return cfg

    def launch(layer=1):
        with torch.cuda.stream(stream):
            rc = lib.formhp_xchg_launch_lent_wait_selftest(ids.data_ptr(), 4, tier.data_ptr(), E_, layer, 4, stream.cuda_stream)
        assert rc == 0
        ev = torch.cuda.Event()
        ev.record(stream)
        return ev

    keep = configure(0, 0)                                    # off: the kernel returns at once, nothing counted
    rgo[0] = 9
    t0 = time.perf_counter()
    launch().synchronize()
    assert time.perf_counter() - t0 < 1.0 and [int(v) for v in stats] == [0, 0, 0, 0, 0]
    keep = configure(4, 2_000_000_000)
    land[1 * E_ + 3] = 8                                      # an older generation: not landed for list 9
    land[1 * E_ + 5] = 9

    def land_later():
        time.sleep(0.04)
        land[1 * E_ + 3] = 9
    th = threading.Thread(target=land_later)
    t0 = time.perf_counter()
    th.start()
    ev = launch()
    time.sleep(0.01)
    assert not ev.query(), "the kernel finished before the expert landed"
    ev.synchronize()
    dt = time.perf_counter() - t0
    th.join()
    st = [int(v) for v in stats]
    print(f"FORMHP-DECODEOWN-GPU g4 landing wait {dt * 1e3:.1f} ms stats={st}")
    assert dt >= 0.035 and st[0] == 3 and st[1] >= 2 and st[3] == 0 and st[4] >= 30_000_000, (dt, st)    # 3 LENT lookups (3, 3, 5); the two on expert 3 spun
    stats.zero_()
    keep = configure(4, 5_000_000)
    land[1 * E_ + 3] = 0                                      # never lands: a give-up after 5 ms, never a hang
    t0 = time.perf_counter()
    launch().synchronize()
    st = [int(v) for v in stats]
    assert time.perf_counter() - t0 < 2.0 and st[3] >= 2, st
    configure(0, 0)                                           # leave the global off for whatever runs next in this process
    del keep
