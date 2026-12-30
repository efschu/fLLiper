# SPDX-License-Identifier: Apache-2.0
"""formhp-directnative-1029: the direct BAR1 host <-> 3080 units (``DirectLanes.write_runs`` / ``read_runs``) are ONE swap-engine
job per call. CPU only (the engine's CPU build, in-process peer blocks with CPU slot addresses).

Measurement: since 8b00fd51e (p2pdirect) every host <-> 3080 move of a flip job runs through write_runs (step
``down_direct_seat``) and read_runs (``up_direct_to_host_seat``) in the seat lanes. Before: per (layer, field, run) a tensor
slice + a ctypes cudaMemcpyAsync from Python, the DOWN sidecars per layer an index tensor + ``.float().cpu()`` (implicit sync)
+ ``tolist``, the UP sidecars per expert ``empty_like`` + read + spinning sync + ``float()``. While these units are Python the
lanes stay serial beside the decode (``_LANE_UNITS_NATIVE["host_peer"]``; formb171 parallel Python units: GIL wait 10.1 vs
6.4 ms a round).

Repro (red on the line before this change): the aten ops of one write_runs / read_runs grow with the experts moved (2 vs 8
experts in non-consecutive slots, sidecars on); native they are the same small number.

Pinned: the same bytes in the same 3080 / 5090 slots as the Python path (several layers, runs with gaps, NaN / inf / finite
sidecars on both sides, a block without sidecar on either side); one engine job per call; the sampled read-back check sees
the same experts and repairs a corruption after the engine job (MUTANT GUARD: persistent corruption raises); no raw address
/ the switch off / the engine off = the Python path.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(__file__))

import pytest  # noqa: E402
import torch  # noqa: E402
from torch.utils._python_dispatch import TorchDispatchMode  # noqa: E402

from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_direct as sd  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_engine as se  # noqa: E402
from flliper.srt.layers.quantization import nvfp4_expert_layouts as nl  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

E_HOST = 12
E_PEER = 14
SPECIAL = (float("nan"), float("inf"), float("-inf"))


@pytest.fixture(autouse=True)
def _engine(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_CPP_ENGINE", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_DIRECT_NATIVE", "1")
    # formhp-coldstart-1029 stage 2b: this file pins the OP path (one op per field run, submit_copies); the moves path above it has its own
    # file (test_formhp_moves_1029.py)
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_MOVES", "0")
    monkeypatch.setattr(sc, "p2p_check_every", lambda: 0)
    se.prepare(["cpu"], wait=True)
    assert ("cpu", -1) in se._ENGINES, se._FAILED
    yield


def _block(seed, e, sidecar=True):
    g = torch.Generator().manual_seed(seed)

    def ri(*shape):
        return torch.randint(-2**31, 2**31 - 1, shape, generator=g, dtype=torch.int32)

    def f8(*shape):
        return torch.randint(0, 255, shape, generator=g, dtype=torch.uint8).view(torch.float8_e4m3fn)

    def side():
        v = torch.randn(e, generator=g)
        for i in range(0, e, 3):  # every third expert a NaN / inf / -inf exact scale
            v[i] = SPECIAL[(i // 3 + seed) % 3]
        return v

    gs13 = torch.randn((e, 1), generator=g).to(torch.bfloat16)
    gs2 = torch.randn((e, 1), generator=g).to(torch.bfloat16)
    return nl.MarlinExpertBlock(ri(e, 2, 24), ri(e, 3, 8), f8(e, 2, 12), f8(e, 3, 5), gs13, gs2,
                                side() if sidecar else None, side() if sidecar else None)


def _host():
    """The 5090's blocks: layer 1 without sidecars (DOWN keeps the 3080's, UP keeps nothing to merge)."""
    return {0: _block(1, E_HOST), 1: _block(2, E_HOST, sidecar=False), 2: _block(3, E_HOST)}


def _peers():
    """The 3080s' blocks: seat 1 layer 2 without sidecars (not in its layout: the sidecar is never moved there)."""
    return {s: {l: _block(100 + 10 * s + l, E_PEER, sidecar=not (s == 1 and l == 2)) for l in range(3)} for s in range(2)}


def _bits(blk):
    out = []
    for f in sd.FIELDS + sd.SIDECARS:
        t = getattr(blk, f, None)
        out.append(None if t is None else t.reshape(-1).view(torch.uint8).clone())
    return out


def _same(a, b):
    return all((x is None and y is None) or (x is not None and y is not None and torch.equal(x, y)) for x, y in zip(a, b))


#: (layer, expert, 5090 slot, 3080 slot): runs with gaps on both sides, three layers, out of order
DOWN_ITEMS = [(0, 7, 0, 1), (2, 3, 4, 9), (0, 8, 1, 2), (0, 9, 3, 3), (1, 4, 2, 5), (0, 10, 6, 7), (1, 5, 3, 6),
              (2, 2, 5, 10), (2, 1, 9, 0), (1, 6, 11, 13)]
#: (layer, expert, 3080 slot, 5090 slot)
UP_ITEMS = [(0, 1, 2, 0), (0, 2, 3, 1), (0, 3, 6, 5), (1, 4, 0, 2), (1, 5, 1, 3), (1, 6, 9, 11), (2, 7, 12, 4), (2, 8, 4, 6),
            (2, 9, 5, 7)]


def _down(native, monkeypatch, seat=1, items=DOWN_ITEMS, every=0):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_DIRECT_NATIVE", "1" if native else "0")
    monkeypatch.setattr(sc, "p2p_check_every", lambda: every)
    peers = _peers()
    lanes = sd.DirectLanes.in_process(peers)
    j0 = se.stats["jobs"]
    moved = lanes.write_runs(seat, 9, items, _host())
    return lanes, peers, moved, se.stats["jobs"] - j0


def _up(native, monkeypatch, seat=0, items=UP_ITEMS, every=0):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_DIRECT_NATIVE", "1" if native else "0")
    monkeypatch.setattr(sc, "p2p_check_every", lambda: every)
    peers = _peers()
    host = _host()
    lanes = sd.DirectLanes.in_process(peers)
    j0 = se.stats["jobs"]
    moved = lanes.read_runs(seat, 3, [(l, e, s, host[l], d) for l, e, s, d in items])
    return lanes, host, moved, se.stats["jobs"] - j0


def _nonfinite_carried_down(seat, items):
    """4 B per sidecar the native DOWN writes back unchanged (a non-finite 5090 value): the Python path does not count it."""
    host, peers = _host(), _peers()
    n = 0
    for l, _e, s, _d in items:
        for name in sd.SIDECARS:
            hs, ps = getattr(host[l], name), getattr(peers[seat][l], name)
            if hs is not None and ps is not None and not torch.isfinite(hs[s]):
                n += 1
    return 4 * n


def _nonfinite_carried_up(seat, items):
    host, peers = _host(), _peers()
    n = 0
    for l, _e, s, d in items:
        for name in sd.SIDECARS:
            hs, ps = getattr(host[l], name), getattr(peers[seat][l], name)
            if hs is not None and ps is not None and not torch.isfinite(ps[s]):
                n += 1
    return 4 * n


# ------------------------------------------------------------------------------------------------------------------------------
# 1. bit-identical to the Python path, one engine job per call
# ------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("seat", [0, 1])
def test_native_write_runs_writes_the_same_bytes_in_one_job(monkeypatch, seat):
    a, pa, ma, ja = _down(False, monkeypatch, seat=seat)
    b, pb, mb, jb = _down(True, monkeypatch, seat=seat)
    for s in (0, 1):
        for l in range(3):
            assert _same(_bits(pa[s][l]), _bits(pb[s][l])), (s, l)
    assert ja == 0 and jb == 1, (ja, jb)  # ONE engine job: every field run, the sidecars, the fence
    assert b.xfer.get("native") == 1 and not a.xfer.get("native")
    for k in ("down", "down_calls", "up", "up_calls"):
        assert a.xfer[k] == b.xfer[k], k
    assert mb - ma == _nonfinite_carried_down(seat, DOWN_ITEMS), (ma, mb)
    # the sidecar rule really ran both ways: some 3080 values replaced, some (non-finite on the 5090) kept
    ref = _peers()[seat][0].gs13_f32
    got = pb[seat][0].gs13_f32
    host = _host()[0].gs13_f32
    moved = [(s, d) for l, _e, s, d in DOWN_ITEMS if l == 0]
    assert any(torch.isfinite(host[s]) and got[d].view(torch.int32) == host[s].view(torch.int32) for s, d in moved)
    assert any((not torch.isfinite(host[s])) and got[d].view(torch.int32) == ref[d].view(torch.int32) for s, d in moved)


@pytest.mark.parametrize("seat", [0, 1])
def test_native_read_runs_reads_the_same_bytes_in_one_job(monkeypatch, seat):
    a, ha, ma, ja = _up(False, monkeypatch, seat=seat)
    b, hb, mb, jb = _up(True, monkeypatch, seat=seat)
    for l in range(3):
        assert _same(_bits(ha[l]), _bits(hb[l])), l
    assert ja == 0 and jb == 1, (ja, jb)
    assert b.xfer.get("native") == 1
    for k in ("up", "up_calls", "down", "down_calls"):
        assert a.xfer[k] == b.xfer[k], k
    assert mb - ma == _nonfinite_carried_up(seat, UP_ITEMS), (ma, mb)
    ref = _host()[0].gs2_f32
    got = hb[0].gs2_f32
    peer = _peers()[seat][0].gs2_f32
    moved = [(s, d) for l, _e, s, d in UP_ITEMS if l == 0]
    assert any(torch.isfinite(peer[s]) and got[d].view(torch.int32) == peer[s].view(torch.int32) for s, d in moved)
    assert any((not torch.isfinite(peer[s])) and got[d].view(torch.int32) == ref[d].view(torch.int32) for s, d in moved)


def test_native_job_ends_with_the_fence_and_writes_only_slot_addresses(monkeypatch):
    seen = []
    real = se.submit_copies
    monkeypatch.setattr(se, "submit_copies",
                        lambda dev, host, ops, what: seen.append((what, ops.copy())) or real(dev, host, ops, what))
    lanes, peers, _m, _j = _down(True, monkeypatch, seat=0)
    ((what, ops),) = seen
    assert what == "direct_write"
    assert ops[-1]["dst"] == lanes.fence_ptr and ops[-1]["width"] == 4 and ops[-1]["kind"] == se.COPY
    assert (ops["kind"] == se.MERGE_F32).sum() > 0  # the sidecars: copy-merge-copy over the local temp
    merges = ops[ops["kind"] == se.MERGE_F32]
    spans = [(t.data_ptr(), t.data_ptr() + t.numel() * t.element_size()) for s in (0, 1) for l in range(3)
             for t in (getattr(peers[s][l], f, None) for f in sd.FIELDS + sd.SIDECARS) if t is not None]
    for x in merges["dst"]:  # MERGE never targets a 3080 address (BAR1 is read / written with COPY only)
        assert not any(a <= int(x) < b for a, b in spans), int(x)
    copies = ops[:-1][ops[:-1]["kind"] == se.COPY]
    assert all(any(a <= int(x) < b for a, b in spans) or any(a <= int(y) < b for a, b in spans)
               for x, y in zip(copies["dst"], copies["src"]))  # every COPY touches a 3080 slot (to or from the temp)


def test_runs_with_a_slot_outside_the_layout_raise_the_same_error(monkeypatch):
    for native in (False, True):
        monkeypatch.setenv("FLLIPER_FORMHP_SWAP_DIRECT_NATIVE", "1" if native else "0")
        lanes = sd.DirectLanes.in_process(_peers())
        with pytest.raises(RuntimeError, match=r"slots 14\.\.14 outside the 14 of layer 0"):
            lanes.write_runs(0, 1, [(0, 1, 0, 14)], _host())
        host = _host()
        with pytest.raises(RuntimeError, match=r"slots 14\.\.15 outside the 14 of layer 1"):
            lanes.read_runs(0, 1, [(1, 1, 14, host[1], 0), (1, 2, 15, host[1], 1)])
        wide = _host()
        wide[0].w2 = torch.zeros((E_HOST, 4, 8), dtype=torch.int32)
        with pytest.raises(RuntimeError, match="field w2 of layer 0 is 128 B on the 5090, 96 B on seat 0"):
            lanes.write_runs(0, 1, [(0, 1, 0, 1)], wide)
        assert not lanes.xfer.get("native")


# ------------------------------------------------------------------------------------------------------------------------------
# 2. repro: no tensor op per expert
# ------------------------------------------------------------------------------------------------------------------------------
class _Ops(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.n = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.n += 1
        return func(*args, **(kwargs or {}))


def _count(direction, native, n, monkeypatch):
    """aten ops of ONE call moving ``n`` experts of layer 0 in non-consecutive slots (one run per expert), sidecars on."""
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_DIRECT_NATIVE", "1" if native else "0")
    peers, host = _peers(), _host()
    lanes = sd.DirectLanes.in_process(peers)
    m = _Ops()
    with m:
        if direction == "down":
            lanes.write_runs(0, 1, [(0, e, e, 13 - e) for e in range(n)], host)  # src up, dst down: a run per expert
        else:
            lanes.read_runs(0, 1, [(0, e, 13 - e, host[0], e) for e in range(n)])
    return m.n


@pytest.mark.parametrize("direction", ["down", "up"])
def test_repro_direct_units_have_no_tensor_op_per_expert(monkeypatch, direction):
    n2, n8 = _count(direction, True, 2, monkeypatch), _count(direction, True, 8, monkeypatch)
    p2, p8 = _count(direction, False, 2, monkeypatch), _count(direction, False, 8, monkeypatch)
    print(f"FORMHP-DIRECTNATIVE-REPRO {direction}: native 2->{n2} 8->{n8} aten ops; python 2->{p2} 8->{p8}")
    assert n2 == n8 <= 2, (direction, n2, n8, p2, p8)  # one temp for the sidecars, nothing per expert / field / run
    assert p8 > p2  # the Python path: ops per run, field and sidecar


# ------------------------------------------------------------------------------------------------------------------------------
# 3. the sampled read-back check on the native path
# ------------------------------------------------------------------------------------------------------------------------------
def test_the_check_samples_the_same_experts(monkeypatch):
    # formhp-e1fix-1103 v5 (2): DOWN reads back EVERY expert by default; this test pins the sampling MECHANISM (both paths take the
    # same experts), so the DOWN rule is lifted to the base sampling here
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_P2P_CHECK_DOWN_EVERY", "1000000")
    a, _pa, _m, _j = _down(False, monkeypatch, every=3)
    b, _pb, _m, jb = _down(True, monkeypatch, every=3)
    assert a.check["down_checked"] == b.check["down_checked"] == 4 and a._ck_n == b._ck_n == len(DOWN_ITEMS)
    assert jb == 1 and b.check["mismatch"] == 0
    a, _ha, _m, _j = _up(False, monkeypatch, every=2)
    b, _hb, _m, jb = _up(True, monkeypatch, every=2)
    assert a.check["up_checked"] == b.check["up_checked"] == 5 and a._ck_n == b._ck_n == len(UP_ITEMS)
    assert jb == 1 and b.check["mismatch"] == 0


def _corrupt_after_engine(monkeypatch, what, damage, times=1):
    real = se.submit_copies
    left = {"n": int(times)}

    def submit(dev, host, ops, w):
        r = real(dev, host, ops, w)
        if w == what and r and left["n"] > 0:
            left["n"] -= 1
            damage()
        return r

    monkeypatch.setattr(se, "submit_copies", submit)


def test_mutant_guard_a_corrupt_native_write_is_read_back_and_rewritten(monkeypatch):
    _ref_l, ref, _m, _j = _down(False, monkeypatch, seat=1, every=1)
    peers = _peers()
    lanes = sd.DirectLanes.in_process(peers)
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_DIRECT_NATIVE", "1")
    _corrupt_after_engine(monkeypatch, "direct_write", lambda: sd.field_rows(peers[1][2].s13)[9].view(-1).__ixor__(0x40))
    lanes.write_runs(1, 9, DOWN_ITEMS, _host())
    assert lanes.xfer.get("native") == 1 and lanes.check["mismatch"] == 1 and lanes.check["retry_ok"] == 1
    assert lanes.disabled.startswith("DOWN seat 1 job 9")
    for l in range(3):
        assert _same(_bits(peers[1][l]), _bits(ref[1][l])), l  # the 3080's slots hold the right bytes


def test_mutant_guard_a_persistently_corrupt_native_write_raises(monkeypatch):
    monkeypatch.setattr(sc, "p2p_check_every", lambda: 1)
    left = {"n": 10**6}

    def corrupt(seat, layer, f, slot0, rows):  # the Python rewrite lands corrupt too
        if left["n"] > 0 and f == "w13":
            rows.view(-1)[7] ^= 0xFF

    peers = _peers()
    lanes = sd.DirectLanes.in_process(peers, corrupt=corrupt)
    _corrupt_after_engine(monkeypatch, "direct_write", lambda: sd.field_rows(peers[0][0].w13)[1].view(-1).__ixor__(0x01))
    with pytest.raises(RuntimeError, match="rewrite over BAR1 mismatches too"):
        lanes.write_runs(0, 9, DOWN_ITEMS, _host())
    assert lanes.disabled and lanes.xfer.get("native") is None  # raised: not counted as a finished native call


def test_mutant_guard_a_corrupt_native_read_is_reread(monkeypatch):
    _ra, ref, _m, _j = _up(False, monkeypatch, seat=0, every=1)
    host = _host()
    lanes = sd.DirectLanes.in_process(_peers())
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_DIRECT_NATIVE", "1")
    _corrupt_after_engine(monkeypatch, "direct_read", lambda: sd.field_rows(host[1].w2)[11].view(-1).__ixor__(0x10))
    lanes.read_runs(0, 3, [(l, e, s, host[l], d) for l, e, s, d in UP_ITEMS])
    assert lanes.xfer.get("native") == 1 and lanes.check["mismatch"] == 1 and lanes.check["retry_ok"] == 1
    assert lanes.disabled.startswith("UP seat 0 job 3")
    for l in range(3):
        assert _same(_bits(host[l]), _bits(ref[l])), l


def test_mutant_guard_a_persistently_corrupt_native_read_raises(monkeypatch):
    monkeypatch.setattr(sc, "p2p_check_every", lambda: 1)
    host = _host()
    lanes = sd.DirectLanes.in_process(_peers())
    read0 = lanes._read
    cnt = {"n": 0}

    def bad_read(seat, layer, f, slot0, dst):  # every Python read delivers a wrong byte too -- each time another one
        read0(seat, layer, f, slot0, dst)
        if f == "s2":
            cnt["n"] += 1
            v = dst.view(-1)
            v[cnt["n"] % v.numel()] ^= 0x01

    lanes._read = bad_read
    _corrupt_after_engine(monkeypatch, "direct_read", lambda: sd.field_rows(host[0].s2)[0].view(-1).__ixor__(0x01))
    with pytest.raises(RuntimeError, match="re-read over BAR1 mismatches too -- not landed"):
        lanes.read_runs(0, 3, [(l, e, s, host[l], d) for l, e, s, d in UP_ITEMS])
    assert lanes.disabled


# ------------------------------------------------------------------------------------------------------------------------------
# 4. the Python path stays: no raw address, the switch off, the engine off, a block the raw path does not take
# ------------------------------------------------------------------------------------------------------------------------------
def test_without_raw_addresses_switch_or_engine_the_python_path_runs(monkeypatch):
    _a, ref, _m, _j = _down(False, monkeypatch)
    _ua, uref, _m, _j = _up(False, monkeypatch)

    def run(mut):
        peers, host = _peers(), _host()
        lanes = sd.DirectLanes.in_process(peers)
        mut(lanes)
        j0 = se.stats["jobs"]
        lanes.write_runs(1, 9, DOWN_ITEMS, _host())
        lanes.read_runs(0, 3, [(l, e, s, host[l], d) for l, e, s, d in UP_ITEMS])
        assert se.stats["jobs"] == j0 and not lanes.xfer.get("native")
        for l in range(3):
            assert _same(_bits(peers[1][l]), _bits(ref[1][l])) and _same(_bits(host[l]), _bits(uref[l])), l

    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_DIRECT_NATIVE", "1")
    run(lambda lanes: setattr(lanes, "ptr", None))
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_DIRECT_NATIVE", "0")
    run(lambda lanes: None)
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_DIRECT_NATIVE", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_CPP_ENGINE", "0")
    run(lambda lanes: None)


def test_without_fence_addresses_only_the_up_read_is_native(monkeypatch):
    lanes = sd.DirectLanes.in_process(_peers())
    lanes.fence_ptr = None
    host = _host()
    lanes.write_runs(1, 9, DOWN_ITEMS, _host())
    assert not lanes.xfer.get("native")
    lanes.read_runs(0, 3, [(l, e, s, host[l], d) for l, e, s, d in UP_ITEMS])
    assert lanes.xfer.get("native") == 1


def test_a_sidecar_the_merge_does_not_take_or_a_slot_named_twice_runs_python(monkeypatch):
    host = _host()
    host[0].gs13_f32 = host[0].gs13_f32.to(torch.float64)  # not the MERGE_F32 form
    lanes = sd.DirectLanes.in_process(_peers())
    with pytest.raises(Exception):  # the Python path's own byte rule (an fp64 sidecar is 8 B, the 3080's 4 B)
        lanes.write_runs(0, 1, [(0, 1, 1, 1)], host)  # 5090 slot 1: a finite exact scale (slot 0 is inf)
    assert not lanes.xfer.get("native")
    lanes = sd.DirectLanes.in_process(_peers())
    h = _host()
    lanes.read_runs(0, 1, [(0, 1, 2, h[0], 5), (0, 2, 3, h[0], 5)])  # one 5090 slot twice: sequential, last finite wins
    assert not lanes.xfer.get("native")
