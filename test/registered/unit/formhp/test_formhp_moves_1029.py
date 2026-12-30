# SPDX-License-Identifier: Apache-2.0
"""formhp-coldstart-1029 stage 2b: the direct host <-> 3080 units as MOVES -- the swap engine builds the copies.

Measurement (D2D bench 29.10. 13:32, BAR1, Gen4 x16, physics 28.8 GB/s): one expert 5090 -> 3080 by the copy engine posted 99 us (27.9 GB/s),
by SM stores 118 us (23.5 GB/s); the production swap 0.75 ms per expert and seat (3.7 GB/s, formb187b) -- ~270 ops per job built in Python,
the sidecars copy-merge-copy with a non-posted read, fence + sync per unit, 11-15 ms lane CPU per unit.

Pinned here (CPU build of the engine, in-process 3080 blocks):
1. the engine's plan: per-field slot runs, merges across adjacent fields, ce_min split (copy engine / small-op launch), F32_FINITE without a
   read of the destination, ONE fence, landed words after the payload, refusals (a destination named twice, out of range) named;
2. write_runs / read_runs on the moves path: the same bytes as the Python path, ONE engine job, nothing per expert in Python (aten ops flat),
   the op path's range / width errors, the field runs counted as before;
3. the sampled check in ONE read-back job + one compare, corruption repaired / raised (MUTANT GUARDS);
4. the device rate into the job's STEPS (``<step>_dev``) and the named warning FORMHP-SWAP-D2D-SLOW below the floor (cuda only);
5. the switch (FLLIPER_FORMHP_SWAP_MOVES=0 = the op path), a refused set falls through to the op path, the probe state gates a card;
6. the landed words (in-place producer): stored after the payload, refused without a passed landed selftest; the engine's landed selftest.
"""

from __future__ import annotations

import ctypes
import logging
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_directnative_1029 as DN  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_direct as sd  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_engine as se  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

CPU = torch.device("cpu")


@pytest.fixture(autouse=True)
def _engine(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_CPP_ENGINE", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_DIRECT_NATIVE", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_MOVES", "1")
    monkeypatch.setattr(sc, "p2p_check_every", lambda: 0)
    se.prepare(["cpu"], wait=True)
    assert ("cpu", -1) in se._ENGINES, se._FAILED
    yield


def _spy_moves(monkeypatch, after=None):
    """Record every run_moves call (what, fields, moves, kwargs, info); ``after(what)`` runs after the engine job (corruption)."""
    seen = []
    real = se.run_moves

    def spy(dev, host, fields, moves, **kw):
        info = real(dev, host, fields, moves, **kw)
        seen.append((kw.get("what"), fields.copy(), moves.copy(), dict(kw), info))
        if after is not None and info is not None:
            after(kw.get("what"))
        return info

    monkeypatch.setattr(se, "run_moves", spy)
    return seen


# ------------------------------------------------------------------------------------------------------------------------------
# 1. the engine's plan
# ------------------------------------------------------------------------------------------------------------------------------
def _plan(fields_spec, moves_spec, **kw):
    f = se.fields_array(len(fields_spec))
    for i, r in enumerate(fields_spec):
        f[i] = r
    m = se.moves_array(len(moves_spec))
    for i, (g, a, b) in enumerate(moves_spec):
        m[i] = (g, a, b, 0)
    return f, m


def test_engine_runs_merges_and_routes():
    src = torch.arange(64 * 1024, dtype=torch.int64).to(torch.uint8)
    dst = torch.zeros(64 * 1024, dtype=torch.uint8)
    S, D = src.data_ptr(), dst.data_ptr()
    # group 0: field A (1 KiB / slot) + field B (6 B / slot, misaligned) ; slots 2,3 -> 5,6 (a run of 2) and 9 -> 0
    f, m = _plan([(S, D, 1024, 1024, 1024, 16, 16, 0, se.FIELD_COPY), (S + 32768, D + 32768, 6, 6, 6, 16, 16, 0, se.FIELD_COPY)],
                 [(0, 2, 5), (0, 3, 6), (0, 9, 0)])
    info = se.run_moves(CPU, src, f, m, what="t_plan", ce_min=512)
    assert info is not None and info["state"] == 1
    assert info["runs"] == 4 and info["merged"] == 2  # A: [5..6] + [0]; B: [5..6] + [0]
    assert info["ce"] == 2 and info["small"] == 2 and info["bytes"] == 3 * 1024 + 3 * 6
    want = torch.zeros_like(dst)
    want[5 * 1024:7 * 1024] = src[2 * 1024:4 * 1024]
    want[0:1024] = src[9 * 1024:10 * 1024]
    for s_, d_ in ((2, 5), (3, 6), (9, 0)):
        want[32768 + d_ * 6:32768 + d_ * 6 + 6] = src[32768 + s_ * 6:32768 + s_ * 6 + 6]
    assert torch.equal(dst, want)


def test_engine_merges_adjacent_fields_into_one_run():
    src = torch.arange(8192, dtype=torch.int64).to(torch.uint8)
    dst = torch.zeros(8192, dtype=torch.uint8)
    S, D = src.data_ptr(), dst.data_ptr()
    # two fields laid out back to back on both sides, one slot each: ONE copy
    f, m = _plan([(S, D, 4096, 4096, 4096, 1, 1, 0, se.FIELD_COPY), (S + 4096, D + 4096, 4096, 4096, 4096, 1, 1, 0, se.FIELD_COPY)],
                 [(0, 0, 0)])
    info = se.run_moves(CPU, src, f, m, what="t_adjacent", ce_min=16384)
    assert info["runs"] == 2 and info["merged"] == 1 and info["ops"] == 1 and info["small"] == 1  # 8 KiB < ce_min: the small launch
    assert torch.equal(dst, src)


def test_engine_f32_finite_never_reads_the_destination_and_keeps_on_nan():
    src = torch.tensor([1.5, float("nan"), float("inf"), -2.0], dtype=torch.float32)
    dst = torch.tensor([9.0, 8.0, 7.0, 6.0], dtype=torch.float32)
    f, m = _plan([(src.data_ptr(), dst.data_ptr(), 4, 4, 4, 4, 4, 0, se.FIELD_F32_FINITE)], [(0, i, i) for i in range(4)])
    info = se.run_moves(CPU, src, f, m, what="t_f32")
    assert info["small"] == 4 and info["ce"] == 0 and info["bytes"] == 16
    assert dst.tolist() == [1.5, 8.0, 7.0, -2.0]


def test_engine_fence_once_and_landed_words_after_the_payload():
    src = torch.arange(1 << 16, dtype=torch.int64).to(torch.uint8)
    dst = torch.zeros(1 << 16, dtype=torch.uint8)
    words = torch.zeros(4, dtype=torch.int32)
    fence = torch.zeros(1, dtype=torch.int32)
    f, m = _plan([(src.data_ptr(), dst.data_ptr(), 4096, 4096, 4096, 16, 16, 0, se.FIELD_COPY)], [(0, k, k) for k in range(0, 16, 2)])
    fl = np.zeros(2, dtype=se.FLAG_DTYPE)
    fl["dst"] = [words.data_ptr(), words.data_ptr() + 8]
    fl["value"] = [7, 0xFFFFFFFE]
    info = se.run_moves(CPU, src, f, m, what="t_flags", flags=fl, fence=(fence.data_ptr(), src.data_ptr()), ce_min=1024)
    assert info["fence"] == 1 and info["flags"] == 2 and info["ce"] == 8 + 1  # 8 runs (every other slot) + ONE fence
    assert words.tolist() == [7, 0, -2, 0] and int(fence[0]) == int(src[:4].view(torch.int32)[0])


def test_engine_refuses_a_destination_named_twice_and_out_of_range(caplog):
    src = torch.zeros(4096, dtype=torch.uint8)
    dst = torch.zeros(4096, dtype=torch.uint8)
    f, m = _plan([(src.data_ptr(), dst.data_ptr(), 256, 256, 256, 16, 16, 0, se.FIELD_COPY)], [(0, 1, 3), (0, 2, 3)])
    se.rejects.clear()
    se._NAMED.clear()
    with caplog.at_level(logging.WARNING):
        assert se.run_moves(CPU, src, f, m, what="t_twice") is None
    assert se.rejects.get("moves_refused") == 1 and "named twice" in caplog.text
    f, m = _plan([(src.data_ptr(), dst.data_ptr(), 256, 256, 256, 16, 16, 0, se.FIELD_COPY)], [(0, 1, 16)])
    assert se.run_moves(CPU, src, f, m, what="t_range") is None and se.rejects.get("moves_refused") == 2
    f, m = _plan([(src.data_ptr(), dst.data_ptr(), 256, 256, 256, 16, 16, 0, se.FIELD_COPY)], [(1, 1, 1)])  # a group without fields
    assert se.run_moves(CPU, src, f, m, what="t_group") is None


def test_engine_landed_selftest_passes_on_the_cpu_build():
    assert se.landed_ok(CPU)
    L = se._LIBS["cpu"]
    err = ctypes.create_string_buffer(512)
    assert L.formhp_swap_landed_selftest(se._ENGINES[("cpu", -1)], err, 512) == 1, err.value


# ------------------------------------------------------------------------------------------------------------------------------
# 2. write_runs / read_runs on the moves path
# ------------------------------------------------------------------------------------------------------------------------------
def _down(monkeypatch, moves=True, seat=1, items=DN.DOWN_ITEMS, every=0, **kw):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_MOVES", "1" if moves else "0")
    monkeypatch.setattr(sc, "p2p_check_every", lambda: every)
    peers = DN._peers()
    lanes = sd.DirectLanes.in_process(peers)
    j0 = se.stats["jobs"]
    moved = lanes.write_runs(seat, 9, items, DN._host(), **kw)
    return lanes, peers, moved, se.stats["jobs"] - j0


def _up(monkeypatch, moves=True, seat=0, items=DN.UP_ITEMS, every=0, **kw):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_MOVES", "1" if moves else "0")
    monkeypatch.setattr(sc, "p2p_check_every", lambda: every)
    host = DN._host()
    lanes = sd.DirectLanes.in_process(DN._peers())
    j0 = se.stats["jobs"]
    moved = lanes.read_runs(seat, 3, [(l, e, s, host[l], d) for l, e, s, d in items], **kw)
    return lanes, host, moved, se.stats["jobs"] - j0


@pytest.mark.parametrize("seat", [0, 1])
def test_moves_write_runs_writes_the_python_paths_bytes_in_one_job(monkeypatch, seat):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_DIRECT_NATIVE", "0")
    _a, pa, ma, _ja = _down(monkeypatch, moves=False, seat=seat)  # the Python path
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_DIRECT_NATIVE", "1")
    seen = _spy_moves(monkeypatch)
    b, pb, mb, jb = _down(monkeypatch, seat=seat)
    for s in (0, 1):
        for l in range(3):
            assert DN._same(DN._bits(pa[s][l]), DN._bits(pb[s][l])), (s, l)
    assert jb == 1 and b.xfer["moves"] == 1 and b.xfer["native"] == 1
    assert mb - ma == DN._nonfinite_carried_down(seat, DN.DOWN_ITEMS)  # 4 B per sidecar either way, as the op path counts
    ((what, fields, moves, kw, info),) = seen
    assert what == "direct_write" and kw["fence"][0] == b.fence_ptr and kw["link"] == sd.LINK_DOWN
    assert info["fence"] == 1 and info["ce"] + info["sm_large"] >= 1
    # the field runs counted as the op / Python path counts its calls
    assert b.xfer["down_calls"] == _a.xfer["down_calls"]
    # the sidecars are F32_FINITE rows whose DESTINATION is the 3080 (no read of it, no temp)
    f32 = fields[fields["mode"] == se.FIELD_F32_FINITE]
    spans = [(t.data_ptr(), t.data_ptr() + t.numel() * 4) for l in range(3) for t in
             (getattr(pb[seat][l], n, None) for n in sd.SIDECARS) if t is not None]
    assert len(f32) and all(any(a <= int(x) < z for a, z in spans) for x in f32["dst_base"])


@pytest.mark.parametrize("seat", [0, 1])
def test_moves_read_runs_reads_the_python_paths_bytes_in_one_job(monkeypatch, seat):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_DIRECT_NATIVE", "0")
    _a, ha, ma, _ja = _up(monkeypatch, moves=False, seat=seat)
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_DIRECT_NATIVE", "1")
    seen = _spy_moves(monkeypatch)
    b, hb, mb, jb = _up(monkeypatch, seat=seat)
    for l in range(3):
        assert DN._same(DN._bits(ha[l]), DN._bits(hb[l])), l
    assert jb == 1 and b.xfer["moves"] == 1
    assert mb - ma == DN._nonfinite_carried_up(seat, DN.UP_ITEMS)
    ((what, _f, _m, kw, info),) = seen
    assert what == "direct_read" and kw.get("fence", (0, 0)) == (0, 0) and kw["link"] == sd.LINK_UP and info["fence"] == 0
    assert b.xfer["up_calls"] == _a.xfer["up_calls"]


def test_link_serial_off_shares_the_link(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_LINK_SERIAL", "0")
    seen = _spy_moves(monkeypatch)
    _down(monkeypatch)
    assert seen[0][3]["link"] == 0


class _Ops(DN._Ops):
    pass


def _count(direction, n, monkeypatch):
    peers, host = DN._peers(), DN._host()
    lanes = sd.DirectLanes.in_process(peers)
    # warm the field-table cache (the first unit of a layer builds it once per boot)
    if direction == "down":
        lanes.write_runs(0, 1, [(0, 0, 0, 13)], host)
    else:
        lanes.read_runs(0, 1, [(0, 0, 13, host[0], 0)])
    m = _Ops()
    with m:
        if direction == "down":
            lanes.write_runs(0, 1, [(0, e, e, 13 - e) for e in range(n)], host)
        else:
            lanes.read_runs(0, 1, [(0, e, 13 - e, host[0], e) for e in range(n)])
    return m.n


@pytest.mark.parametrize("direction", ["down", "up"])
def test_repro_no_tensor_op_per_expert_and_no_temp(monkeypatch, direction):
    n2, n8 = _count(direction, 2, monkeypatch), _count(direction, 8, monkeypatch)
    print(f"FORMHP-MOVES-REPRO {direction}: 2 experts -> {n2} aten ops, 8 -> {n8}")
    assert n2 == n8 == 0, (n2, n8)  # the sidecars are F32_FINITE rows of the plan: no temp tensor any more (the op path: 1)


def test_range_and_width_errors_are_the_op_paths(monkeypatch):
    lanes = sd.DirectLanes.in_process(DN._peers())
    with pytest.raises(RuntimeError, match=r"slots 14\.\.14 outside the 14 of layer 0"):
        lanes.write_runs(0, 1, [(0, 1, 0, 14)], DN._host())
    host = DN._host()
    with pytest.raises(RuntimeError, match=r"slots 14\.\.15 outside the 14 of layer 1"):
        lanes.read_runs(0, 1, [(1, 1, 14, host[1], 0), (1, 2, 15, host[1], 1)])
    wide = DN._host()
    wide[0].w2 = torch.zeros((DN.E_HOST, 4, 8), dtype=torch.int32)
    with pytest.raises(RuntimeError, match="field w2 of layer 0 is 128 B on the 5090, 96 B on seat 0"):
        lanes.write_runs(0, 1, [(0, 1, 0, 1)], wide)
    assert not lanes.xfer.get("moves")


def test_the_field_table_is_cached_and_follows_a_moved_tensor(monkeypatch):
    peers, host = DN._peers(), DN._host()
    lanes = sd.DirectLanes.in_process(peers)
    lanes.write_runs(0, 1, [(0, 1, 1, 1)], host)
    sig0 = lanes._ft[(0, 0, True)][0]
    lanes.write_runs(0, 1, [(0, 2, 2, 2)], host)
    assert lanes._ft[(0, 0, True)][0] == sig0
    host[0].w13 = host[0].w13.clone()  # the 5090's field re-allocated: the table follows
    lanes.write_runs(0, 1, [(0, 3, 3, 3)], host)
    assert lanes._ft[(0, 0, True)][0] != sig0
    assert torch.equal(sd.field_rows(peers[0][0].w13)[3], sd.field_rows(host[0].w13)[3])


def test_a_slot_named_twice_or_a_refused_set_runs_the_op_path(monkeypatch):
    lanes = sd.DirectLanes.in_process(DN._peers())
    h = DN._host()
    lanes.read_runs(0, 1, [(0, 1, 2, h[0], 5), (0, 2, 3, h[0], 5)])  # one 5090 slot twice: sequential rule of the Python path
    assert not lanes.xfer.get("moves")
    monkeypatch.setattr(se, "run_moves", lambda *a, **k: None)  # the engine refuses / is not up
    _a, ref, _m, _j = _down(monkeypatch, moves=False)
    lanes, peers, _m, jobs = _down(monkeypatch)
    assert not lanes.xfer.get("moves") and lanes.xfer["native"] == 1 and jobs == 1  # the op path's one job
    for l in range(3):
        assert DN._same(DN._bits(peers[1][l]), DN._bits(ref[1][l]))


def test_switch_off_is_the_op_path(monkeypatch):
    seen = _spy_moves(monkeypatch)
    lanes, _p, _m, jobs = _down(monkeypatch, moves=False)
    assert not seen and not lanes.xfer.get("moves") and lanes.xfer["native"] == 1 and jobs == 1


def test_a_card_waits_for_the_probe_and_a_failed_probe_keeps_the_op_path(monkeypatch):
    lanes = sd.DirectLanes.in_process(DN._peers())
    cuda = torch.device("cuda", 0)
    monkeypatch.setitem(sd._D2D, "state", None)
    monkeypatch.setitem(sd._D2D, "seats", set())
    assert lanes._moves_ready(CPU, 0)  # the CPU build: no probe
    assert lanes.d2d_probe(0) is None and not lanes._moves_ready(cuda, 0)  # no material: retried, not decided
    assert sd._D2D["state"] is None
    monkeypatch.setitem(sd._D2D, "state", False)
    assert not lanes._moves_ready(cuda, 0)
    monkeypatch.setitem(sd._D2D, "state", True)
    monkeypatch.setitem(sd._D2D, "seats", {0})
    assert lanes._moves_ready(cuda, 0) and lanes.d2d_probe(0) is True


def test_routes_follow_the_probe_and_the_forcing_env(monkeypatch):
    monkeypatch.setitem(sd._D2D, "large", "ce")
    monkeypatch.setitem(sd._D2D, "small", "sm")
    assert sd.moves_routes() == (16384, False)
    monkeypatch.setitem(sd._D2D, "small", "ce")
    assert sd.moves_routes() == (0, False)  # the probe measured CE faster for small runs: everything CE (F32 words stay the launch)
    monkeypatch.setitem(sd._D2D, "large", "sm")
    assert sd.moves_routes()[1] is True
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_LARGE_ROUTE", "ce")
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_SMALL_ROUTE", "sm")
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_CE_MIN_BYTES", "4096")
    assert sd.moves_routes() == (4096, False)


def test_the_op_path_sm_copy_follows_the_one_route_decision(monkeypatch):
    # the former FLLIPER_FORMHP_SWAP_COPY_SM switch is gone: nothing lost -- forced by LARGE_ROUTE=sm, or chosen by the probe (auto)
    monkeypatch.delenv("FLLIPER_FORMHP_SWAP_LARGE_ROUTE", raising=False)
    monkeypatch.setitem(sd._SM, "state", True)
    monkeypatch.setitem(sd._D2D, "large", "ce")
    assert not sd.sm_copy_on()  # auto, the probe measured CE faster (the bench: CE 27.9 vs SM 23.5 GB/s at expert size)
    monkeypatch.setitem(sd._D2D, "large", "sm")
    assert sd.sm_copy_on()  # auto, the probe measured SM faster AND checked its bytes
    monkeypatch.setitem(sd._D2D, "large", "ce")
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_LARGE_ROUTE", "sm")
    assert sd.sm_copy_on()
    monkeypatch.setitem(sd._SM, "state", False)  # the op path's own SM probe refused
    assert not sd.sm_copy_on()


# ------------------------------------------------------------------------------------------------------------------------------
# 3. the sampled check: ONE read-back job + one compare; MUTANT GUARDS
# ------------------------------------------------------------------------------------------------------------------------------
def test_check_samples_the_same_experts_in_one_readback_job(monkeypatch):
    # formhp-e1fix-1103 v5 (2): DOWN reads back EVERY expert by default; this test pins the sampling MECHANISM, so the DOWN rule is
    # lifted to the base sampling here
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_P2P_CHECK_DOWN_EVERY", "1000000")
    a, _pa, _m, _j = _down(monkeypatch, moves=False, every=3)
    seen = _spy_moves(monkeypatch)
    b, _pb, _m, jb = _down(monkeypatch, every=3)
    assert a.check["down_checked"] == b.check["down_checked"] == 4 and a._ck_n == b._ck_n == len(DN.DOWN_ITEMS)
    assert [w for w, *_r in seen] == ["direct_write", "direct_check"] and jb == 2 and b.check["mismatch"] == 0
    a, _ha, _m, _j = _up(monkeypatch, moves=False, every=2)
    seen.clear()
    b, _hb, _m, jb = _up(monkeypatch, every=2)
    assert a.check["up_checked"] == b.check["up_checked"] == 5 and [w for w, *_r in seen] == ["direct_read", "direct_check"]


def test_mutant_guard_a_corrupt_moves_write_is_found_and_rewritten(monkeypatch):
    _l, ref, _m, _j = _down(monkeypatch, moves=False, every=1)
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_MOVES", "1")
    peers = DN._peers()
    lanes = sd.DirectLanes.in_process(peers)
    monkeypatch.setattr(sc, "p2p_check_every", lambda: 1)
    _spy_moves(monkeypatch, after=lambda w: w == "direct_write" and sd.field_rows(peers[1][2].s13)[9].view(-1).__ixor__(0x40))
    lanes.write_runs(1, 9, DN.DOWN_ITEMS, DN._host())
    assert lanes.xfer["moves"] == 1 and lanes.check["mismatch"] == 1 and lanes.check["retry_ok"] == 1
    assert lanes.disabled.startswith("DOWN seat 1 job 9")
    for l in range(3):
        assert DN._same(DN._bits(peers[1][l]), DN._bits(ref[1][l])), l


def test_mutant_guard_a_persistently_corrupt_moves_write_raises(monkeypatch):
    monkeypatch.setattr(sc, "p2p_check_every", lambda: 1)

    def corrupt(seat, layer, f, slot0, rows):
        if f == "w13":
            rows.view(-1)[7] ^= 0xFF

    peers = DN._peers()
    lanes = sd.DirectLanes.in_process(peers, corrupt=corrupt)
    _spy_moves(monkeypatch, after=lambda w: w == "direct_write" and sd.field_rows(peers[0][0].w13)[1].view(-1).__ixor__(0x01))
    with pytest.raises(RuntimeError, match="rewrite over BAR1 mismatches too"):
        lanes.write_runs(0, 9, DN.DOWN_ITEMS, DN._host())
    assert lanes.disabled


def test_mutant_guard_a_corrupt_moves_read_is_reread(monkeypatch):
    _ra, ref, _m, _j = _up(monkeypatch, moves=False, seat=0, every=1)
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_MOVES", "1")
    host = DN._host()
    lanes = sd.DirectLanes.in_process(DN._peers())
    monkeypatch.setattr(sc, "p2p_check_every", lambda: 1)
    _spy_moves(monkeypatch, after=lambda w: w == "direct_read" and sd.field_rows(host[1].w2)[11].view(-1).__ixor__(0x10))
    lanes.read_runs(0, 3, [(l, e, s, host[l], d) for l, e, s, d in DN.UP_ITEMS])
    assert lanes.xfer["moves"] == 1 and lanes.check["mismatch"] == 1 and lanes.check["retry_ok"] == 1
    for l in range(3):
        assert DN._same(DN._bits(host[l]), DN._bits(ref[l])), l


def test_mutant_guard_the_check_compares_every_field_byte(monkeypatch):
    # a mutant check that compared only the first field (or a prefix) would miss a corrupt gs2 byte at the END of the expert row
    peers = DN._peers()
    lanes = sd.DirectLanes.in_process(peers)
    monkeypatch.setattr(sc, "p2p_check_every", lambda: 1)
    _spy_moves(monkeypatch, after=lambda w: w == "direct_write" and sd.field_rows(peers[1][0].gs2)[1].view(-1).__ixor__(0x01))
    lanes.write_runs(1, 9, DN.DOWN_ITEMS, DN._host())
    assert lanes.check["mismatch"] == 1


# ------------------------------------------------------------------------------------------------------------------------------
# 4. the device rate: STEPS + the named warning
# ------------------------------------------------------------------------------------------------------------------------------
def test_rate_goes_into_the_steps_line_as_dev():
    job = sc._Job.__new__(sc._Job)
    job.steps = {}
    rec = sc._dev_rec(job, "down_direct_seat0")
    rec(141_000_000, 0.005, {})
    assert "down_direct_seat0_dev=1x/141.0MB/5.0ms/28.20GBps" in sc._Job.steps_str(job)


def test_direct_units_pass_the_recorder(monkeypatch):
    got = []
    lanes = sd.DirectLanes.in_process(DN._peers())
    lanes.write_runs(1, 9, DN.DOWN_ITEMS, DN._host(), rec=lambda b, s, info: got.append((b, s, info["runs"])))
    assert len(got) == 1 and got[0][0] > 0 and got[0][2] > 0

    class Old:  # a lanes double without the keyword: called without it (signature, never an error caught)
        def write_runs(self, *a):
            return 5

    assert sc._direct_call(Old().write_runs, 0, 1, [], {}, rec=lambda *a: None) == 5


def test_slow_warning_is_named_for_a_card_job_below_the_floor(caplog):
    lanes = sd.DirectLanes.in_process(DN._peers())
    cuda = torch.device("cuda", 0)
    info = {"device_ns": 10_000_000, "bytes": 100_000_000, "runs": 40, "merged": 2, "ce": 40, "sm_large": 0, "small": 80,
            "small_launches": 1, "fence": 1}
    with caplog.at_level(logging.WARNING):
        lanes._rate("down", 0, 605, cuda, info, None)  # 10 GB/s
    assert "FORMHP-SWAP-D2D-SLOW down seat=0 job=605 100.0 MB in 10.000 ms on the GPU = 10.00 GB/s < 20.0 GB/s" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        lanes._rate("down", 0, 606, cuda, dict(info, device_ns=4_000_000), None)  # 25 GB/s
        lanes._rate("down", 0, 607, cuda, dict(info, bytes=1_000_000), None)  # below the size floor: no verdict
        lanes._rate("down", 0, 608, CPU, info, None)  # the CPU build's time is no link time
    assert "FORMHP-SWAP-D2D-SLOW" not in caplog.text
    assert lanes.rate["down"][3] == 1 and lanes.rate["down"][0] == 4 and "down=4x" in lanes.rate_str()


# ------------------------------------------------------------------------------------------------------------------------------
# 6. the landed words (the in-place producer)
# ------------------------------------------------------------------------------------------------------------------------------
def test_landed_words_follow_the_payload_on_the_moves_path(monkeypatch):
    words = torch.zeros(3, dtype=torch.int32)
    seen = _spy_moves(monkeypatch)
    lanes, peers, _m, _j = _down(monkeypatch, landed=[(words.data_ptr(), 41), (words.data_ptr() + 8, 42)])
    assert words.tolist() == [41, 0, 42]
    info = seen[0][4]
    assert info["flags"] == 2 and info["fence"] == 1


def test_landed_words_after_an_op_path_unit(monkeypatch):
    words = torch.zeros(2, dtype=torch.int32)
    _up(monkeypatch, moves=False, landed=[(words.data_ptr() + 4, 9)])
    assert words.tolist() == [0, 9]


def test_landed_words_are_refused_without_the_landed_selftest(monkeypatch):
    monkeypatch.setattr(se, "landed_ok", lambda dev: False)
    words = torch.zeros(1, dtype=torch.int32)
    with pytest.raises(RuntimeError, match="FORMHP-SWAP-LANDED"):
        _down(monkeypatch, landed=[(words.data_ptr(), 1)])
    assert int(words[0]) == 0


# ------------------------------------------------------------------------------------------------------------------------------
# 7. stage 2c: the CPU <-> 3080 card legs over the lanes (no host mailbox)
# ------------------------------------------------------------------------------------------------------------------------------
def _stacked(n=4, seed=7):
    """Stacked Marlin fields [n, ...] as the 5090's conversion leaves them + exact [n, 2] (NaN / inf / finite)."""
    b = DN._block(seed, n)
    fields = {f: getattr(b, f).contiguous() for f in sd.FIELDS}
    exact = torch.stack([b.gs13_f32, b.gs2_f32], dim=1).contiguous()
    return fields, exact


def test_write_fields_lands_the_converted_run_in_the_spare_slots_in_one_job(monkeypatch):
    peers = DN._peers()
    ref = DN._peers()
    lanes = sd.DirectLanes.in_process(peers)
    fields, exact = _stacked()
    items = [(0, 31, 0, 9), (0, 32, 1, 10), (2, 33, 2, 4), (2, 34, 3, 3)]  # (layer, expert, stacked row, 3080 spare slot)
    seen = _spy_moves(monkeypatch)
    moved = lanes.write_fields(1, 7, items, fields, exact)
    assert moved and len(seen) == 1 and seen[0][0] == "direct_cpu_write" and seen[0][4]["fence"] == 1
    assert lanes.xfer["cpu_down"] == 4
    for l, _e, i, d in items:
        for f in sd.FIELDS:
            assert torch.equal(sd.field_rows(getattr(peers[1][l], f))[d], sd.field_rows(fields[f])[i]), (l, f)
        for col, nm in enumerate(sd.SIDECARS):
            side = getattr(peers[1][l], nm, None)
            if side is None:
                continue
            v = exact[i, col]
            want = v if torch.isfinite(v) else getattr(ref[1][l], nm)[d]  # finite replaces, NaN / inf keeps the 3080's word
            assert side[d].view(torch.int32) == want.view(torch.int32), (l, nm)
    untouched = [s_ for s_ in range(DN.E_PEER) if s_ not in (9, 10)]
    assert torch.equal(sd.field_rows(peers[1][0].w13)[untouched], sd.field_rows(ref[1][0].w13)[untouched])


def test_write_fields_not_taken_without_lanes_or_engine(monkeypatch):
    fields, exact = _stacked()
    lanes = sd.DirectLanes.in_process(DN._peers())
    lanes.ptr = None
    assert lanes.write_fields(0, 1, [(0, 1, 0, 1)], fields, exact) is None
    lanes = sd.DirectLanes.in_process(DN._peers())
    monkeypatch.setattr(se, "run_moves", lambda *a, **k: None)
    assert lanes.write_fields(0, 1, [(0, 1, 0, 1)], fields, exact) is None
    assert lanes.write_fields(0, 1, [(0, 1, 0, 1)], fields, exact[:, :1].contiguous()) is None  # not the [n, 2] fp32 form


def test_write_fields_check_finds_and_repairs_a_corrupt_slot(monkeypatch):
    peers = DN._peers()
    lanes = sd.DirectLanes.in_process(peers)
    monkeypatch.setattr(sc, "p2p_check_every", lambda: 1)
    fields, exact = _stacked()
    _spy_moves(monkeypatch, after=lambda w: w == "direct_cpu_write" and sd.field_rows(peers[0][2].w2)[5].view(-1).__ixor__(0x08))
    lanes.write_fields(0, 3, [(2, 40, 1, 5)], fields, exact)
    assert lanes.check["mismatch"] == 1 and lanes.check["retry_ok"] == 1
    assert torch.equal(sd.field_rows(peers[0][2].w2)[5], sd.field_rows(fields["w2"])[1])


@pytest.mark.parametrize("engine", [True, False])
def test_read_fields_reads_the_3080_slots_into_a_scratch(monkeypatch, engine):
    peers = DN._peers()
    lanes = sd.DirectLanes.in_process(peers)
    if not engine:
        monkeypatch.setattr(se, "run_moves", lambda *a, **k: None)  # the lanes' Python reads
    host = DN._host()
    items = [(0, 11, 3, 0), (0, 12, 4, 1), (1, 13, 0, 2), (2, 14, 13, 3)]  # (layer, expert, 3080 slot, scratch row)
    blk = lanes.read_fields(1, 5, items, host[0])
    assert lanes.xfer["cpu_up"] == 4 and bool(lanes.xfer.get("moves")) == engine
    for l, _e, s_, i in items:
        for f in sd.FIELDS:
            assert torch.equal(sd.field_rows(getattr(blk, f))[i], sd.field_rows(getattr(peers[1][l], f))[s_]), (l, f, engine)
        for nm in sd.SIDECARS:
            src = getattr(peers[1][l], nm, None)
            got = getattr(blk, nm)[i]
            if src is not None and torch.isfinite(src[s_]):
                assert got.view(torch.int32) == src[s_].view(torch.int32)
            else:
                assert torch.isnan(got)  # = the mailbox row's exact for a 3080 without / with a non-finite sidecar


def test_peer_cpu_direct_switch(monkeypatch):
    lanes = sd.DirectLanes.in_process(DN._peers())
    assert sc._peer_cpu_direct(lanes)
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_PEER_CPU_DIRECT", "0")
    assert not sc._peer_cpu_direct(lanes)
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_PEER_CPU_DIRECT", "1")
    lanes.disabled = "fallback"
    assert not sc._peer_cpu_direct(lanes) and not sc._peer_cpu_direct(None)


def _old_local_land(blocks, items, fields, exact):
    """The staging path: pack the converted run into slot-shaped rows, scatter them into the 5090 slots (scatter_rows_multi)."""
    codec = sc.MarlinPayloadCodec.from_block(blocks[0])
    stride = sc._align(sc._HDR_BYTES + codec.nbytes, sc._SLOT_ALIGN)
    rows = torch.zeros((int(fields["w13"].shape[0]), stride), dtype=torch.uint8)
    sc.pack_fields_rows(codec, fields, exact, rows)
    for l in sorted({i[0] for i in items}):
        sc.scatter_rows_multi(codec, [(blocks[l], d, j) for ll, j, d in items if ll == l], rows)


@pytest.mark.parametrize("engine", [True, False])
def test_local_land_writes_the_staging_paths_bytes_without_rows(monkeypatch, engine):
    fields, exact = _stacked(n=4, seed=9)
    items = [(0, 0, 3), (0, 1, 4), (1, 2, 7), (2, 3, 11)]  # (layer, stacked row, 5090 slot); layer 1 has no sidecars
    ref = DN._host()
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_CPP_ENGINE", "0")
    _old_local_land(ref, items, fields, exact)
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_CPP_ENGINE", "1" if engine else "0")
    got = DN._host()
    moved = sd.land_fields_local(got, items, fields, exact)
    if not engine:
        assert moved is None  # the engine off: the staging path runs
        return
    assert moved and moved > 0
    for l in range(3):
        assert DN._same(DN._bits(got[l]), DN._bits(ref[l])), l


def test_local_land_switch_and_refusals(monkeypatch):
    fields, exact = _stacked(n=2)
    host = DN._host()
    assert sd.land_fields_local(host, [(0, 0, 1), (0, 1, 1)], fields, exact) is None  # a slot named twice
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_LOCAL_LAND", "0")
    assert sd.land_fields_local(host, [(0, 0, 1)], fields, exact) is None


# ------------------------------------------------------------------------------------------------------------------------------
# 8. stage 2d: the conversion's decomposition, the small words in the job
# ------------------------------------------------------------------------------------------------------------------------------
def test_conversion_split_goes_into_the_steps_and_never_waits():
    job = sc._Job.__new__(sc._Job)
    job.steps = {}

    class Mv:
        def conv_split(self):
            return [{"bytes": 9_000_000, "cpu": {"build": 0.0004, "submit": 0.0002, "lock": 0.0010, "launch": 0.0003},
                     "h2d_s": 0.0004, "kern_s": 0.0001},
                    {"bytes": 1, "cpu": {"build": 0.0001}, "h2d_s": None, "kern_s": None}]  # events not complete: no device step

    sc._conv_split_steps(Mv(), job)
    st = sc._Job.steps_str(job)
    assert "down_cpu_convert_h2d_dev=1x/9.0MB/0.4ms/22.50GBps" in st
    assert "down_cpu_convert_kern_dev=1x" in st and "down_cpu_convert_py=2x" in st and "down_cpu_convert_lock=2x" in st
    sc._conv_split_steps(object(), job)  # a mover without the instrument: nothing


def test_small_words_block_is_cuda_only_and_the_split_is_per_thread():
    mv = sc.ExpertLayoutMover(device="cpu", mode="cpu")
    assert mv._small_pinned(120, torch.device("cpu")) is None
    sp = mv._conv_begin(torch.device("cpu"))
    mv._conv_end(sp, 100, build=0.001)
    got = mv.conv_split()
    assert len(got) == 1 and got[0]["bytes"] == 100 and got[0]["h2d_s"] is None and mv.conv_split() == []



# ------------------------------------------------------------------------------------------------------------------------------
# 9. Q1 review 3c10e1d63: the landed chain, partial overlaps, alignment, aliasing
# ------------------------------------------------------------------------------------------------------------------------------
def _one_field(src, dst, per=4096, slots=4):
    return _plan([(src.data_ptr(), dst.data_ptr(), per, per, per, slots, slots, 0, se.FIELD_COPY)], [(0, k, k) for k in range(slots)])


def test_m1_the_fence_reads_before_the_landed_word_is_stored():
    # (a) the fence reads the landed word itself: it must still be 0 -> the word comes AFTER the fence
    src = torch.arange(16384, dtype=torch.int64).to(torch.uint8)
    dst = torch.zeros(16384, dtype=torch.uint8)
    word = torch.zeros(2, dtype=torch.int32)
    fence = torch.full((1,), -1, dtype=torch.int32)
    f, m = _one_field(src, dst)
    fl = np.zeros(1, dtype=se.FLAG_DTYPE)
    fl["dst"], fl["value"] = word.data_ptr(), 0x5EED
    assert se.run_moves(CPU, src, f, m, what="t_m1a", flags=fl, fence=(fence.data_ptr(), word.data_ptr()))
    assert int(fence[0]) == 0 and int(word[0]) == 0x5EED


def test_m1_the_fence_reads_after_the_payload_landed():
    # (b) the fence reads a payload destination: it must already hold the payload bytes -> payload BEFORE the fence (large CE runs
    # and the small-op launch alike)
    src = torch.arange(16384, dtype=torch.int64).to(torch.uint8)
    for ce_min in (1, 1 << 20):
        dst = torch.zeros(16384, dtype=torch.uint8)
        fence = torch.zeros(1, dtype=torch.int32)
        f, m = _one_field(src, dst)
        assert se.run_moves(CPU, src, f, m, what="t_m1b", fence=(fence.data_ptr(), dst.data_ptr() + 8192), ce_min=ce_min)
        assert int(fence[0]) == int(src[8192:8196].view(torch.int32)[0]), ce_min


def test_m3_a_partially_overlapping_destination_is_refused(caplog):
    src = torch.arange(4096, dtype=torch.int64).to(torch.uint8)
    dst = torch.zeros(4096, dtype=torch.uint8)
    S, D = src.data_ptr(), dst.data_ptr()
    # field A 8 B on slot 0, field B 4 B on the same destination base + 4: overlapping bytes, never the same start
    f, m = _plan([(S, D, 8, 8, 8, 1, 1, 0, se.FIELD_COPY), (S + 64, D + 4, 4, 4, 4, 1, 1, 0, se.FIELD_COPY)], [(0, 0, 0)])
    se._NAMED.clear()
    with caplog.at_level(logging.WARNING):
        assert se.run_moves(CPU, src, f, m, what="t_m3") is None
    assert "named twice" in caplog.text and torch.count_nonzero(dst) == 0


def test_unaligned_f32_fields_and_source_destination_aliasing_are_refused(caplog):
    buf = torch.zeros(4096, dtype=torch.uint8)
    other = torch.zeros(4096, dtype=torch.uint8)
    B, O = buf.data_ptr(), other.data_ptr()
    se._NAMED.clear()
    with caplog.at_level(logging.WARNING):
        f, m = _plan([(B + 2, O, 4, 4, 4, 4, 4, 0, se.FIELD_F32_FINITE)], [(0, 1, 1)])  # unaligned F32 source
        assert se.run_moves(CPU, buf, f, m, what="t_align") is None
        f, m = _plan([(B, B + 64, 64, 64, 64, 4, 4, 0, se.FIELD_COPY)], [(0, 1, 0)])  # src [64, 128) = dst of the same set
        assert se.run_moves(CPU, buf, f, m, what="t_alias") is None
    assert "malformed" in caplog.text and "overlaps a destination" in caplog.text
    f, m = _plan([(B, O, 64, 64, 64, 4, 4, 0, se.FIELD_COPY)], [(0, 1, 0)])  # disjoint: taken
    assert se.run_moves(CPU, buf, f, m, what="t_ok") is not None


def test_read_fields_python_fallback_samples_like_read_runs(monkeypatch):
    monkeypatch.setattr(se, "run_moves", lambda *a, **k: None)
    monkeypatch.setattr(sc, "p2p_check_every", lambda: 1)
    lanes = sd.DirectLanes.in_process(DN._peers())
    lanes.read_fields(0, 2, [(0, 1, 3, 0), (1, 2, 4, 1)], DN._host()[0])
    assert lanes.check["up_checked"] == 2 and lanes.check["mismatch"] == 0



def test_deferred_landing_scales_are_read_at_the_flip_once():
    calls = []

    def scales():
        calls.append(1)
        return np.array([1.5, 2.0], dtype=np.float32), np.array([0.25, 3.0], dtype=np.float32)

    lazy = sc._LazyScales(scales, 2)
    rows = list(lazy)
    assert len(rows) == 2 and not calls  # nothing read while the unit returns (no host wait)
    assert sc._row_scales(rows[1]) == (2.0, 2.0, 3.0) and sc._row_scales(rows[0]) == (1.5, 1.5, 0.25) and len(calls) == 1
    assert sc._row_scales((1.0, 1.0, 2.0)) == (1.0, 1.0, 2.0)


def test_split_of_an_unfinished_conversion_waits_for_a_later_read():
    mv = sc.ExpertLayoutMover(device="cpu", mode="cpu")

    class Ev:
        def __init__(self, done):
            self.done = done

        def query(self):
            return self.done

        def elapsed_time(self, other):
            return 2.0

    sp = {"ev": {"start": Ev(True), "gather": Ev(True), "d2h": Ev(False)}}
    mv._conv_end(sp, 1000, kind="host_to_cpu", submit=0.001)
    assert mv.conv_split() == []  # in flight: kept
    sp["ev"]["d2h"].done = True
    got = mv.conv_split()
    assert len(got) == 1 and got[0]["kind"] == "host_to_cpu" and got[0]["dev"] == {"gather": 0.002, "d2h": 0.002}
    job = sc._Job.__new__(sc._Job)
    job.steps = {}

    class Mv:
        def conv_split(self):
            return got

    sc._conv_split_steps(Mv(), job)
    st = sc._Job.steps_str(job)
    assert "down_host_to_cpu_d2h_dev=1x/0.0MB/2.0ms" in st and "down_host_to_cpu_gather_dev=1x/0.0MB" in st


# ------------------------------------------------------------------------------------------------------------------------------
# 10. stage 2d: the peer's prefill cold copy as one engine job
# ------------------------------------------------------------------------------------------------------------------------------
def test_peer_cold_copy_is_one_engine_job_with_the_foreach_bytes(monkeypatch):
    from types import SimpleNamespace

    from flliper.srt.layers.moe import formhp_peer_cold as pc

    g = torch.Generator().manual_seed(3)
    experts = [SimpleNamespace(gu=torch.randint(0, 255, (6, 40), generator=g, dtype=torch.uint8),
                               down=torch.randint(0, 255, (3, 24), generator=g, dtype=torch.uint8)) for _ in range(9)]
    rows = [7, 2, 5, 3]
    want13 = torch.stack([experts[r].gu for r in rows])
    want2 = torch.stack([experts[r].down for r in rows])
    b13, b2 = torch.zeros_like(want13), torch.zeros_like(want2)

    class Card:  # the staging buffers as a card would hold them (the copy itself runs through the CPU engine here)
        # ``_cold_engine_copy`` reads the slot metadata off the buffers since formhp-review7-1031 (``_slot_step``):
        # the stub carries shape / dtype / stride like the real staging tensor does.
        def __init__(self, t):
            self.t, self.device = t, torch.device("cuda", 0)

        def data_ptr(self):
            return self.t.data_ptr()

        @property
        def dtype(self):
            return self.t.dtype

        def dim(self):
            return self.t.dim()

        def stride(self, i=0):
            return self.t.stride(i)

        def __getitem__(self, i):
            return self.t[i]

    seen = []
    real = se.submit_copies
    monkeypatch.setattr(se, "submit_copies", lambda dev, host, ops, what: seen.append((what, len(ops)))
                        or real(torch.device("cpu"), host, ops, what))
    assert pc._cold_engine_copy(experts, rows, Card(b13), Card(b2), None)
    assert seen == [("peer_cold_stage", 2 * len(rows))]
    assert torch.equal(b13, want13) and torch.equal(b2, want2)
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_COLD_ENGINE", "0")
    assert not pc._cold_engine_copy(experts, rows, Card(b13), Card(b2), None)
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_COLD_ENGINE", "1")
    assert not pc._cold_engine_copy(experts, rows, b13, b2, None)  # a CPU buffer: the foreach copy


def test_the_5090_probes_its_way_into_every_seat_at_the_start(monkeypatch, caplog):
    """ds41-1228: in front of the first round, behind the engine, one seat after the other; a seat the engine has no answer for is left to its first unit; nothing to probe = nothing done."""
    import inspect
    import logging

    from flliper.srt import formhp_construct as FC

    cuda, seen, says = torch.device("cuda", 0), [], {0: True, 1: None}
    monkeypatch.setattr(se, "prepare", lambda devices, wait=False: seen.append(("engine", list(devices), wait)))
    lanes = type("Lanes", (), {"sm_area": {1: ("far", "src"), 0: ("far", "src")}, "d2d_probe": lambda self, seat: (seen.append(seat), says[seat])[1]})()
    with caplog.at_level(logging.INFO, logger=sd.logger.name):
        assert sd.probe_at_start(lanes, cuda) == {0: True, 1: None}
    assert seen == [("engine", [cuda], True), 0, 1] and "seat 0 ok, seat 1 later" in caplog.text
    del seen[:]
    assert sd.probe_at_start(lanes, CPU) == sd.probe_at_start(None, cuda) == sd.probe_at_start(sd.DirectLanes.in_process(DN._peers()), cuda) == {} and not seen
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_MOVES", "0")
    assert sd.probe_at_start(lanes, cuda) == {} and not seen
    src = inspect.getsource(FC)
    assert src.count("probe_at_start(getattr(mailbox, \"bar\", None), blk0_dev)") == 1 and src.index("sc.install_driver(driver)") < src.index("probe_at_start(getattr(") < src.index('"FORMHP-SWAP cascade ON: pairs=')
