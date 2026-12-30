# SPDX-License-Identifier: Apache-2.0
"""S5a step 4 (ein Code): the tests of the 1Cat COMPUTE part, MOVED with the code from test_formhp_pf2b_v100stage_1109 / _v100lazy_1110 / _v100warm_1110
(10.11.): the stage run on the CPU form (capture once, replay every pass, named gaps, quiet windows, hand-off framing, byte links, KV / state formats,
activations booked, warm hold / rewire, QSA probe). The module under test is ``flliper.srt.formhp_pf2b_compute_1cat``; the tests of the doubled frame
(StageService, order decode, relay) stay in the old files until step 5 deletes that frame. Helpers are copied here, so these tests do not import the old files."""

from __future__ import annotations

import contextlib
import dataclasses
import json
import mmap
import os
import pathlib
import queue
import re
import sys
import threading
import time
import types

import pytest
import torch

from flliper.srt import formhp_pf2b_frame as FR
from flliper.srt import formhp_pf2b_program as P
from flliper.srt import formhp_pf2b_compute_1cat as VS
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

MOE = pathlib.Path(VS.__file__).parent / "layers" / "moe"
SRT_DIR = pathlib.Path(VS.__file__).parent



# ----------------------------------------------------------------------------------------------------------------------------------
# helpers: the CPU form of the device ops, a dummy part set
# ----------------------------------------------------------------------------------------------------------------------------------
class FakeEvent:
    def record(self, *a):
        return None

    def synchronize(self):
        return None

    def query(self):
        return True

    def elapsed_time(self, other):
        raise RuntimeError("no timing on the CPU form")



class FakeOps:
    """The CPU form of CudaOps: flag words are int32 in uint8 tensors (a wait that is not satisfied sets the status, it never blocks),
    Fix A through formhp_pf2b_frame's torch reference (the module the stage loads BY PATH), a "graph" = the fns replayed in order."""

    def __init__(self):
        self.F = VS.load_frame()
        self.log = []
        self.phase = "accept"
        self.captures = []
        self.status = 0
        self.uncapturable = set()
        self.res = 0                    # the stage pools' bytes (the attrappe of CudaOps.reserved: eager + graph MemPool)
        self.base_res = self.res
        self.in_guard = None            # () -> bool: is the peer's capture_guard held (set by the test)
        self.guarded = []
        self.spinning = False           # the attrappe of the peer's ARMED idle spin (quiet windows clear it)
        self.alloc_events = []          # (what, spinning) -- H3: no allocation / free while the spin runs
        self.syncs = []                 # H4: the drain is observable (what the stage still held when it was drained)
        self.sync_probe = None
        self.has_mempool = True
        # A12 D-1: the attrappe of the stage's GRAPH pool: ``gpool`` = its segment bytes, ``gfree`` = the reserved part not yet taken by a
        # capture, ``cap_need`` = what ONE capture takes from the pool (reserved bytes first, the rest grows the pool = a cudaMalloc)
        self.gpool = 0
        self.gfree = 0
        self.cap_need = 0
        self.reserve_graph_calls = []

    def pool_bytes(self):
        return self.res, self.gpool

    def reserve_graph(self, nbytes):
        self.alloc_events.append(("reserve_graph", self.spinning))
        self.reserve_graph_calls.append(int(nbytes))
        self.gpool += int(nbytes)
        self.gfree += int(nbytes)

    def stream_ctx(self):
        return contextlib.nullcontext()

    @contextlib.contextmanager
    def warmup_ctx(self):
        prev, self.phase = self.phase, "warmup"
        try:
            yield
        finally:
            self.phase = prev

    def event(self, timing=False):
        return FakeEvent()

    def sync_stream(self):
        self.syncs.append(self.sync_probe() if self.sync_probe is not None else True)
        self.log.append(("sync",))

    # review-end2-v3 P4: the event recorded at the failure point and asked later (non-blocking); the test decides what it answers
    mark_open = False            # True: the recorded event is still open (the held work is not finished)
    mark_fail = False            # True: no event can be recorded (a poisoned context)

    def mark_stream(self):
        if self.mark_fail:
            raise RuntimeError("cudaErrorLaunchFailure while recording the event (test)")
        return types.SimpleNamespace(open=self.mark_open)

    def mark_done(self, ev):
        return not ev.open

    def new_pools(self):
        self.alloc_events.append(("new_pools", self.spinning))

    def drop_pools(self):
        self.alloc_events.append(("drop_pools", self.spinning))
        self.res = self.base_res
        self.gpool = self.gfree = 0

    def reserve(self, nbytes):
        self.alloc_events.append(("reserve", self.spinning))
        self.res += 2 << 20

    def copy(self, dst, src):
        if self.status:           # M1: the gated copy writes nothing after a failure
            self.log.append(("copy-suppressed", int(src.numel())))
            return
        dst[: src.numel()].copy_(src.reshape(-1))
        self.log.append(("copy", int(src.numel())))

    def request_abort(self):
        self.aborted = True
        self.status = self.status or 2

    def wait_u32(self, buf, off, want):
        cb = getattr(self, "before_wait", None)
        if cb is not None:
            cb(buf, int(off), int(want))
        if self.status:           # M1: sticky (as the kernel): a wait after a failure returns at once
            self.log.append(("wait", int(off), int(want)))
            return
        v = int(buf[off: off + 4].view(torch.int32)[0]) & 0xFFFFFFFF
        self.log.append(("wait", int(off), int(want)))
        if ((v - int(want)) & 0xFFFFFFFF) >= (1 << 31):
            self.status = 1

    def write_u32(self, buf, off, value):
        if self.status:           # M1: no word lands after a failure
            self.log.append(("write-suppressed", int(off), int(value)))
            return
        v = int(value) & 0xFFFFFFFF
        buf[off: off + 4].view(torch.int32)[0] = v - (1 << 32) if v >= (1 << 31) else v
        self.log.append(("write", int(off), int(value)))

    def fence(self, buf, off, word):
        word.view(torch.uint8).reshape(-1)[:4].copy_(buf[off: off + 4])
        self.log.append(("fence", int(off)))

    def frame_stats(self, link):
        return self.F.FrameStats(link)

    def frame_send(self, dst, payload, round_, salt, stats, fence_word):
        if self.status:           # M1: the gated frame send writes no tile after a failure
            self.log.append(("frame_send-suppressed", int(round_)))
            return
        self.F.send(dst, payload, round_, salt, stats=stats, fence_word=fence_word)
        self.log.append(("frame_send", int(round_)))
        self.log.append(("fence", -1))

    def frame_recv(self, win, nbytes, round_, salt, out, stats):
        left = self.F.receive(win, nbytes, round_, salt, out, stats=stats, deadline_s=0.0)
        self.log.append(("frame_recv", int(round_), int(left)))

    def capture(self, fns):
        names = [getattr(f, "_part", "?") for f in fns]
        bad = [n for n in names if n in self.uncapturable]
        if bad:
            raise RuntimeError(f"cudaErrorStreamCaptureInvalidated in {bad}")
        self.captures.append(names)
        self.alloc_events.append(("capture", self.spinning))
        self.res += 1 << 20             # a kept or probe graph holds 1 MiB of pool in this attrappe
        take = min(self.gfree, self.cap_need)       # A12 D-1: the graph pool serves a capture from its reserved bytes, the rest grows it
        self.gfree -= take
        self.gpool += self.cap_need - take
        if self.in_guard is not None:
            self.guarded.append(bool(self.in_guard()))

        def replay():
            prev, self.phase = self.phase, "replay"
            try:
                for f in fns:
                    f()
            finally:
                self.phase = prev
        return replay

    def wait_status(self):
        return self.status

    def reserved(self):
        return self.res

    def empty_cache(self):
        self.res = self.base_res



def spin_quiet(ops, log=None):
    """The attrappe of the peer's quiet window: the armed spin stops for the window and resumes after it."""
    @contextlib.contextmanager
    def quiet(reason):
        ops.spinning = False
        if log is not None:
            log.append(reason)
        try:
            yield
        finally:
            ops.spinning = True
    return quiet



class ToyParts(VS.PartFactory):
    """The stage's layer program with the real part names; the arithmetic is a toy (per layer h = h * (1 + 0.01 (l+1)) + 0.001 (l+1)) on the
    stage's static buffers. Every call is logged with the phase it ran in (accept / replay / queue)."""

    name = "toy"
    needs_weights = False

    def __init__(self, ops):
        self.ops = ops
        self.calls = []

    def parts(self, layer, kind, a, m, pools, w, *, first, last):
        def mk(name, fn):
            def run():
                self.calls.append((layer, a.W, m.n, name, self.ops.phase))
                fn()
            run._part = name
            return VS.Part(name, run, host_planned=(name == "idx.select"))

        out = []
        if first:
            out.append(mk(VS.HEAD_PART, lambda: a.h.copy_(a.x_in)))
        for nm in VS.STAGE_PARTS[kind]:
            if nm == "dense.hc_attn":
                fn = (lambda f=1.0 + 0.01 * (layer + 1): a.h.mul_(f))
            elif nm == "moe.combine":
                fn = (lambda c=0.001 * (layer + 1): a.h.add_(c))
            else:
                fn = (lambda: None)
            out.append(mk(nm, fn))
        if last:
            out.append(mk(VS.TAIL_PART, lambda: a.y.copy_(a.h)))
        return out



def toy_ref(x, layers):
    h = x.clone()
    for l in layers:
        h.mul_(1.0 + 0.01 * (l + 1))
        h.add_(0.001 * (l + 1))
    return h



def spec_dict(**kw):
    d = dict(schema=VS.SCHEMA, version=1, episode=3, rank=2, card="v100", layers=[4, 8], kinds=["gdn", "gdn", "gdn", "qsa"],
             shapes=[[8, 1], [8, 2]], reqs=[[0, 0, 20], [1, 0, 8]], max_seq=64, rope_theta=1e7, purpose="devtest", moe="zero",
             weights="random",
             out=dict(layout=dict(width=8, depth=2, framed=True), peer="3080", salt=VS.frame_salt(1, 2), region={"name": "down"}, offset=128))
    d.update(kw)
    return d



def make_stage(d, ops, fac, regs=None, logs=None):
    regs = regs if regs is not None else {}
    regs.setdefault("down", types.SimpleNamespace(t=torch.zeros(1 << 20, dtype=torch.uint8)))
    sp = VS.StageSpec.from_dict(d)
    st = VS.V100Stage(sp, ops, fac, regions=lambda s: regs[s["name"]],
                      windows=lambda n: types.SimpleNamespace(t=torch.zeros(int(n), dtype=torch.uint8), size=int(n), reply={"kind": "test"}),
                      dev=torch.device("cpu"), logf=(logs.append if logs is not None else (lambda s: None)))
    return st, regs



def blk(seq, segs, pass_no=0, layers=(4, 8), flags=0):
    s = tuple(VS.Seg(*x) for x in segs)
    return VS.Block(seq=seq, pass_no=pass_no, row0=0, rows=sum(x.length for x in s), layer0=layers[0], layer1=layers[1], segs=s, flags=flags,
                    episode=3)



def x_of(seq, W=8, D=10240):
    gen = torch.Generator(device="cpu").manual_seed(77 + seq)
    return torch.randn((W, D), generator=gen).to(torch.float16)



def graph_only(fac, st):
    """Every part call of a pass ran inside a replay, except the parts NAMED as gaps of that (layer, width, nreq)."""
    gaps = {k: {nm for nm, _ in lg.gaps} for k, lg in st.graphs.items()}
    bad = [c for c in fac.calls if c[4] == "queue" and c[3] not in gaps.get((c[0], c[1], c[2]), set())]   # warm-up / replay / accept are not
    return not bad, bad



# ----------------------------------------------------------------------------------------------------------------------------------
# wire formats pinned against the originals
# ----------------------------------------------------------------------------------------------------------------------------------
def test_wire_formats_equal_program_and_frame():
    assert VS.ARG_BYTES == P.ARG_BYTES and VS.ARG_MAX_REQS == P.ARG_MAX_REQS
    assert (VS.F_LAST_OF_PASS, VS.F_LAST_OF_EPISODE) == (P.F_LAST_OF_PASS, P.F_LAST_OF_EPISODE)
    a = P.ArgBlock(seq=5, pass_no=2, row0=16, rows=12, layer0=4, layer1=9, flags=3, episode=7,
                   segs=(P.ReqSeg(1, 0, 4, 8, 8), P.ReqSeg(3, 4, 8, 0, 0)))
    b = VS.Block.unpack(a.pack())
    assert b.pack() == a.pack() and b.rows == 12 and b.segs[1].req == 3
    for w, fr, d in ((8, True, 2), (2048, False, 2), (4096, True, 3), (100, False, 4)):
        H = P.HandoffLayout(width=w, depth=d, framed=fr)
        L = VS.Layout(width=w, depth=d, framed=fr)
        assert (L.payload_bytes, L.flag_bytes, L.slot_bytes, L.required_bytes) == (H.payload_bytes, H.flag_bytes, H.slot_bytes, H.required_bytes)
        for k in range(d):
            assert (L.arrive_flag(k), L.consumed_flag(k), L.slot(k), L.arg_off(k), L.hc_off(k), L.ids_off(k)) == \
                   (H.arrive_flag(k), H.consumed_flag(k), H.slot(k), H.arg_off(k), H.hc_off(k), H.ids_off(k))
        for seq in range(7):
            assert (L.slot_of(seq), L.use_of(seq)) == (H.slot_of(seq), H.use_of(seq))
    for n in (1, 16, 496, 497, 5000, 1 << 20):
        assert VS.framed_bytes(n) == FR.framed_bytes(n)
    assert VS.frame_salt(3, 9) == FR.salt(3, 9) and VS.KIND_PF2B == FR.KIND_PF2B



def test_framed_payload_equals_the_links_own():
    from flliper.srt import formhp_pf2b_link as LK

    H = P.HandoffLayout(width=8, framed=True)
    L = VS.Layout(width=8, framed=True)
    g = torch.Generator().manual_seed(1)
    hc = torch.randn(5, 10240, generator=g).to(torch.bfloat16)
    ids = torch.arange(5, dtype=torch.int32) + 100
    arg = blk(0, [(0, 0, 5, 0, 0)]).pack()
    mine = VS.framed_payload(L, arg, hc.view(torch.uint8).reshape(-1), ids)
    theirs = LK._framed_payload(H, arg, hc, ids)
    assert torch.equal(mine, theirs)
    on_card = VS.framed_payload(L, torch.frombuffer(bytearray(arg), dtype=torch.uint8), hc.view(torch.uint8).reshape(-1), ids)
    assert torch.equal(on_card, theirs)



def test_stage_parts_contain_every_bench_part():
    for kind, parts in VS.BENCH_PARTS.items():
        assert set(parts) <= set(VS.STAGE_PARTS[kind]), kind



# ----------------------------------------------------------------------------------------------------------------------------------
# spec refusals
# ----------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("patch, word", [
    (dict(out=dict(layout=dict(width=8, framed=False), peer="3080", region={"name": "down"})), "FRAMED"),
    (dict(out=dict(layout=dict(width=8, framed=True), peer="5090", region={"name": "down"})), "plain"),
    (dict(inbox=dict(layout=dict(width=8, framed=False), peer="5090")), "FRAMED"),
    (dict(ple_layers=[5]), "PLE"),
    (dict(purpose="serve", inbox=dict(layout=dict(width=8, framed=True), peer="5090")), "moe"),
    (dict(moe="owners", weights="random", purpose="serve", inbox=dict(layout=dict(width=8, framed=True), peer="5090")), "weights"),
    (dict(shapes=[[16, 1]]), "exceeds"),
    (dict(kinds=["gdn", "gdn"]), "one kind"),
    (dict(schema="x"), "schema"),
])
def test_spec_refuses_by_name(patch, word):
    with pytest.raises(VS.StageRefused, match=word):
        VS.StageSpec.from_dict(spec_dict(**patch))



def test_framed_rule_is_by_receiver():
    assert VS.framed_for("3080") and VS.framed_for("v100") and not VS.framed_for("5090")
    with pytest.raises(VS.StageRefused):
        VS.framed_for("a100")



# ----------------------------------------------------------------------------------------------------------------------------------
# (2) graphs: captured once per (layer, width, nreq), replayed every pass, eager only for named gaps
# ----------------------------------------------------------------------------------------------------------------------------------
def _accept(st):
    st.open_windows()
    st.land_bulk()
    return st.accept()



def test_capture_once_per_layer_width_nreq_and_replay_every_pass():
    ops = FakeOps()
    fac = ToyParts(ops)
    st, regs = make_stage(spec_dict(), ops, fac)
    acc = _accept(st)
    # (8,1): 4 layers x 1 graph; (8,2): 3 GDN x 1 + the QSA layer split at its host-planned idx.select (2 graph pieces + 1 named gap)
    assert st.stats["captured"] == 9 and acc["gaps"] == ["idx.select@7"]
    n_caps = len(ops.captures)
    ops.phase = "queue"
    st.inbox_win.t[st.out_credit_off + st.spec.out.layout.consumed_flag(0): st.out_credit_off + st.spec.out.layout.consumed_flag(0) + 4] \
        .view(torch.int32)[0] = 1                                      # the 3080 consumed slot 0 before the third send
    for p in range(2):
        b = [blk(3 * p, [(0, 0, 8, 8 * p, 8 * p)], pass_no=p), blk(3 * p + 1, [(0, 0, 4, 8 * p + 8, 8 * p + 8), (1, 4, 4, 4 * p, 4 * p)], pass_no=p),
             blk(3 * p + 2, [(1, 0, 8, 4 * p + 4, 4 * p + 4)], pass_no=p)]
        if p == 1:
            st.inbox_win.t[st.out_credit_off + 4 * 2 + 4: st.out_credit_off + 4 * 2 + 8].view(torch.int32)[0] = 2
            st.inbox_win.t[st.out_credit_off + 4 * 2: st.out_credit_off + 4 * 2 + 4].view(torch.int32)[0] = 2
        man = VS.Manifest(seq=p + 1, episode=3, flags=0, blocks=tuple(b), out_rows=(None, None, None))
        tk = st.queue_pass(man)
        st.finish_pass(tk)
    assert len(ops.captures) == n_caps                                # nothing captured while passes run
    assert st.stats["replayed"] == 2 * 3 * 4 and st.stats["late_capture"] == 0
    ok, bad = graph_only(fac, st)
    assert ok, bad[:5]
    eager = [c for c in fac.calls if c[4] == "queue"]
    assert eager and {c[3] for c in eager} == {"idx.select"} and all(c[2] == 2 for c in eager)    # only the named gap, only at nreq 2
    # the layer order inside a replay is the program order
    rp = [c[3] for c in fac.calls if c[4] == "replay" and c[0] == 4 and c[2] == 1]
    assert rp[: len(VS.STAGE_PARTS["gdn"]) + 1] == [VS.HEAD_PART] + list(VS.STAGE_PARTS["gdn"])



def test_a_part_that_refuses_the_capture_is_a_named_gap_between_graph_pieces():
    ops = FakeOps()
    ops.uncapturable = {"gdn.conv"}
    fac = ToyParts(ops)
    st, _ = make_stage(spec_dict(shapes=[[8, 1]]), ops, fac)
    acc = _accept(st)
    lg = st.graphs[(5, 8, 1)]
    assert [k for k, _ in lg.pieces] == ["graph", "eager", "graph"] and lg.gaps[0][0] == "gdn.conv" and "capture refused" in lg.gaps[0][1]
    assert set(acc["gaps"]) == {"gdn.conv@4", "gdn.conv@5", "gdn.conv@6"}
    ops.phase = "queue"
    fac.calls.clear()
    st.finish_pass(st.queue_pass(VS.Manifest(seq=1, episode=3, flags=0, blocks=(blk(0, [(0, 0, 8, 0, 0)]),), out_rows=(None,))))
    ok, bad = graph_only(fac, st)
    assert ok, bad
    seq = [c[3] for c in fac.calls if c[0] == 4]
    assert seq.index("gdn.gating") < seq.index("gdn.state_in") and seq.index("gdn.conv") < seq.index("gdn.gating")   # order kept across pieces



def test_mutant_eager_instead_of_graph_is_caught(monkeypatch):
    def eager_init(self, key, parts, ops, *, warmup=2):
        self.key, self.gaps, self.probes = key, [], 0
        self.pieces = [("eager", p.fn) for p in parts]
    monkeypatch.setattr(VS.LayerGraph, "__init__", eager_init)
    ops = FakeOps()
    fac = ToyParts(ops)
    st, _ = make_stage(spec_dict(shapes=[[8, 1]]), ops, fac)
    _accept(st)
    ops.phase = "queue"
    st.finish_pass(st.queue_pass(VS.Manifest(seq=1, episode=3, flags=0, blocks=(blk(0, [(0, 0, 8, 0, 0)]),), out_rows=(None,))))
    ok, bad = graph_only(fac, st)
    assert not ok and bad



def test_a_shape_missing_from_the_plan_is_captured_before_the_pass_not_run_eager():
    ops = FakeOps()
    fac = ToyParts(ops)
    logs = []
    st, _ = make_stage(spec_dict(shapes=[[8, 1]]), ops, fac, logs=logs)
    _accept(st)
    ops.phase = "queue"
    man = VS.Manifest(seq=1, episode=3, flags=0, blocks=(blk(0, [(0, 0, 4, 0, 0)]),), out_rows=(None,))
    st.finish_pass(st.queue_pass(man))
    assert st.stats["late_capture"] == 1 and (4, 4, 1) in st.graphs and any("LATE CAPTURE width 4" in s for s in logs)
    ok, bad = graph_only(fac, st)
    assert ok, bad



# ----------------------------------------------------------------------------------------------------------------------------------
# (3) hand-off
# ----------------------------------------------------------------------------------------------------------------------------------
def _receive_framed(L, region, offset, seq, salt):
    win = region.t[offset + L.slot(L.slot_of(seq)): offset + L.slot(L.slot_of(seq)) + L.slot_bytes]
    out = torch.empty(-(-L.payload_bytes // 16) * 16, dtype=torch.uint8)
    left = FR.receive(win, L.payload_bytes, VS.frame_round(3, seq), salt, out, deadline_s=0.0)
    return left, out



def test_framed_into_a_3080_tiles_verify_bytes_match_and_the_fence_precedes_the_flag():
    ops = FakeOps()
    fac = ToyParts(ops)
    st, regs = make_stage(spec_dict(shapes=[[8, 1]]), ops, fac)
    _accept(st)
    ops.phase = "queue"
    ops.log.clear()
    b = [blk(0, [(0, 0, 8, 0, 0)]), blk(1, [(0, 0, 8, 8, 8)])]
    st.finish_pass(st.queue_pass(VS.Manifest(seq=1, episode=3, flags=0, blocks=tuple(b), out_rows=(None, None))))
    L, sp = st.spec.out.layout, st.spec
    for seq in (0, 1):
        left, out = _receive_framed(L, regs["down"], sp.out.offset, seq, sp.out.salt)
        assert left == 0
        assert bytes(out[: VS.ARG_BYTES].numpy()) == b[seq].pack()
        want = toy_ref(x_of(seq), range(4, 8)).to(torch.bfloat16)
        got = out[VS.ARG_BYTES: VS.ARG_BYTES + 8 * L.hc_row_bytes].view(torch.bfloat16).view(8, 10240)
        torch.testing.assert_close(got.float(), want.float(), rtol=1e-2, atol=1e-2)      # fp16 math, bf16 wire: tolerance, no bit criterion
        io = VS.ARG_BYTES + L.width * L.hc_row_bytes
        assert torch.equal(out[io: io + 32].view(torch.int32), torch.arange(8, dtype=torch.int32))
        aw = sp.out.offset + L.arrive_flag(L.slot_of(seq))
        assert int(regs["down"].t[aw: aw + 4].view(torch.int32)[0]) == L.use_of(seq)
    ev = ops.log
    for seq in (0, 1):
        aw = sp.out.offset + L.arrive_flag(L.slot_of(seq))
        i_w = ev.index(("write", aw, L.use_of(seq)))
        i_s = [i for i, e in enumerate(ev) if e == ("frame_send", VS.frame_round(3, seq))][0]
        assert i_s < i_w and ev[i_s + 1][0] == "fence" and i_s + 1 < i_w          # frame -> read-back fence -> arrive flag



def test_plain_into_the_5090_at_the_handoff_offsets_fence_before_flag():
    ops = FakeOps()
    fac = ToyParts(ops)
    d = spec_dict(shapes=[[8, 1]], out=dict(layout=dict(width=8, depth=2, framed=False), peer="5090", region={"name": "down"}, offset=256,
                                             last=True))
    st, regs = make_stage(d, ops, fac)
    _accept(st)
    ops.phase = "queue"
    ops.log.clear()
    b = blk(0, [(0, 0, 8, 0, 0)], flags=VS.F_LAST_OF_PASS)
    st.finish_pass(st.queue_pass(VS.Manifest(seq=1, episode=3, flags=0, blocks=(b,), out_rows=((2, 7),))))   # only the logit rows
    H = P.HandoffLayout(width=8, framed=False)
    t, o = regs["down"].t, 256
    assert bytes(t[o + H.arg_off(0): o + H.arg_off(0) + P.ARG_BYTES].numpy()) == b.pack()
    want = toy_ref(x_of(0), range(4, 8)).to(torch.bfloat16)[[2, 7]]
    got = t[o + H.hc_off(0): o + H.hc_off(0) + 2 * H.hc_row_bytes].view(torch.bfloat16).view(2, 10240)
    torch.testing.assert_close(got.float(), want.float(), rtol=1e-2, atol=1e-2)
    assert t[o + H.ids_off(0): o + H.ids_off(0) + 8].view(torch.int32).tolist() == [2, 7]
    aw = o + H.arrive_flag(0)
    assert int(t[aw: aw + 4].view(torch.int32)[0]) == 1
    i_f = [i for i, e in enumerate(ops.log) if e[0] == "fence"][0]
    assert i_f < ops.log.index(("write", aw, 1)) and not any(e[0] == "frame_send" for e in ops.log)



def test_mutant_plain_into_a_3080_is_refused_and_if_forced_the_receiver_catches_it(monkeypatch):
    with pytest.raises(VS.StageRefused, match="FRAMED"):
        VS.StageSpec.from_dict(spec_dict(out=dict(layout=dict(width=8, framed=False), peer="3080", region={"name": "down"})))
    monkeypatch.setitem(VS.RECEIVER_FRAMED, "3080", False)      # the mutant: the rule says "plain" for a 3080
    ops = FakeOps()
    st, regs = make_stage(spec_dict(shapes=[[8, 1]], out=dict(layout=dict(width=8, framed=False), peer="3080", region={"name": "down"},
                                                                offset=128)), ops, ToyParts(ops))
    _accept(st)
    ops.phase = "queue"
    st.finish_pass(st.queue_pass(VS.Manifest(seq=1, episode=3, flags=0, blocks=(blk(0, [(0, 0, 8, 0, 0)]),), out_rows=(None,))))
    L = VS.Layout(width=8, framed=True)        # what a 3080 receiver checks (Fix A): the plain slot fails its trailers
    left, _ = _receive_framed(L, regs["down"], 128, 0, st.spec.out.salt)
    assert left > 0



def test_framed_in_from_upstream_lands_and_credits():
    ops = FakeOps()
    fac = ToyParts(ops)
    up = types.SimpleNamespace(t=torch.zeros(4096, dtype=torch.uint8))
    d = spec_dict(shapes=[[8, 1]], inbox=dict(layout=dict(width=8, depth=2, framed=True), peer="3080", salt=VS.frame_salt(0, 1),
                                               region={"name": "up"}, offset=64))
    st, regs = make_stage(d, ops, fac, regs={"up": up})
    _accept(st)
    ops.phase = "queue"
    L = st.spec.inbox.layout
    xs = []
    bl = []
    for seq in (0, 1):
        x = torch.randn(8, 10240, generator=torch.Generator().manual_seed(seq)).to(torch.bfloat16)
        xs.append(x)
        b = blk(seq, [(0, 0, 8, 8 * seq, 8 * seq)])
        bl.append(b)
        pay = VS.framed_payload(L, b.pack(), x.view(torch.uint8).reshape(-1), torch.arange(8, dtype=torch.int32))
        k = L.slot_of(seq)
        win = st.inbox_win.t[st.inbox_off:]                  # the inbox sits behind the 64 x 64 B credit blocks (K2)
        FR.send(win[L.slot(k): L.slot(k) + L.slot_bytes], pay, VS.frame_round(3, seq), st.spec.inbox.salt)
        win[L.arrive_flag(k): L.arrive_flag(k) + 4].view(torch.int32)[0] = L.use_of(seq)
    st.finish_pass(st.queue_pass(VS.Manifest(seq=1, episode=3, flags=0, blocks=tuple(bl), out_rows=(None, None))))
    assert [e for e in ops.log if e[0] == "frame_recv"] == [("frame_recv", VS.frame_round(3, 0), 0), ("frame_recv", VS.frame_round(3, 1), 0)]
    for seq in (0, 1):     # the credit went into the UPSTREAM's window (offset + consumed flag of the slot)
        c = 64 + L.consumed_flag(L.slot_of(seq))
        assert int(up.t[c: c + 4].view(torch.int32)[0]) == L.use_of(seq)
    left, out = _receive_framed(st.spec.out.layout, regs["down"], 128, 1, st.spec.out.salt)
    got = out[VS.ARG_BYTES: VS.ARG_BYTES + 8 * 20480].view(torch.bfloat16).view(8, 10240)
    torch.testing.assert_close(got.float(), toy_ref(xs[1].to(torch.float16), range(4, 8)).to(torch.bfloat16).float(), rtol=1e-2, atol=1e-2)



def test_a_flag_that_never_came_ends_the_episode_by_name():
    ops = FakeOps()
    d = spec_dict(shapes=[[8, 1]], inbox=dict(layout=dict(width=8, depth=2, framed=True), peer="5090", salt=1))
    st, _ = make_stage(d, ops, ToyParts(ops))
    _accept(st)
    ops.phase = "queue"
    logs = []
    st.log = logs.append
    tk = st.queue_pass(VS.Manifest(seq=1, episode=3, flags=0, blocks=(blk(0, [(0, 0, 8, 0, 0)]),), out_rows=(None,)))
    with pytest.raises(VS.StageRefused, match="never came"):
        st.finish_pass(tk)
    assert any(" DEFECT " in x and "wait_status=1" in x for x in logs)                  # M1: named
    assert [e for e in ops.log if e[0] == "write"] == []                               # no arrive / credit word after the timeout
    assert any(e[0] == "write-suppressed" for e in ops.log)



def test_m1_rest_no_payload_byte_lands_after_a_timeout():
    ops = FakeOps()
    d = spec_dict(shapes=[[8, 1]], out=dict(layout=dict(width=8, depth=2, framed=False), peer="5090", region={"name": "down"}, offset=256))
    st, regs = make_stage(d, ops, ToyParts(ops))
    _accept(st)
    ops.phase = "queue"
    ops.status = 1                                         # a wait timed out earlier in the stream
    tk = st.queue_pass(VS.Manifest(seq=1, episode=3, flags=0, blocks=(blk(0, [(0, 0, 8, 0, 0)]),), out_rows=(None,)))
    assert int(regs["down"].t.count_nonzero()) == 0          # no arg / hc / ids byte, no arrive word in the 5090's slot
    assert any(e[0] == "copy-suppressed" for e in ops.log) and not any(e[0] == "copy" for e in ops.log)
    with pytest.raises(VS.StageRefused):
        st.finish_pass(tk)



def test_h2_the_whole_window_is_zeroed_before_windows_is_answered():
    ops = FakeOps()
    seen = {}

    def windows(n):
        t = torch.full((int(n),), 0x5A, dtype=torch.uint8)            # stale bytes of an earlier episode everywhere
        seen["t"] = t
        return types.SimpleNamespace(t=t, size=int(n), reply={})
    sp = VS.StageSpec.from_dict(spec_dict(shapes=[[8, 1]]))
    st = VS.V100Stage(sp, ops, ToyParts(ops), regions=lambda s_: types.SimpleNamespace(t=torch.zeros(1 << 20, dtype=torch.uint8)),
                      windows=windows, dev=torch.device("cpu"), logf=lambda x: None)
    st.open_windows()
    assert int(seen["t"].count_nonzero()) == 0                         # bulk slots included



def test_kv_quantize_rounds_half_to_even_as_the_host():
    # values exactly on .5 steps of the group scale: round-half-to-even (torch.round) -- a half-away-from-zero mutant differs here
    s16 = torch.tensor(0.5, dtype=torch.float16).float()
    vals = torch.tensor([127.0, 0.5, 1.5, 2.5, -0.5, -1.5, -2.5, 3.5] * 8) * s16      # amax 127 * s -> scale exactly s
    x = vals.reshape(1, 1, 64).expand(1, 2, 64).repeat(1, 1, 4).contiguous()
    codes = VS.kv_quantize_rows(x)[:, : 2 * 256].view(torch.int8).reshape(2, 4, 64)[0, 0, :8].tolist()
    assert codes == [127, 0, 2, 2, 0, -2, -2, 4]

    def half_away(xx):
        r = VS.kv_quantize_rows(xx).clone()
        n, h, d = xx.shape
        xf = xx.float().reshape(n, h, d // 64, 64)
        sc = (xf.abs().amax(-1) / 127.0).to(torch.float16).float().unsqueeze(-1)
        q = torch.sign(xf / sc) * torch.floor((xf / sc).abs() + 0.5)
        r[:, : h * d] = q.clamp(-127, 127).to(torch.int8).reshape(n, h * d).view(torch.uint8)
        return r
    assert half_away(x)[:, : 2 * 256].view(torch.int8).reshape(2, 4, 64)[0, 0, :8].tolist() != codes



# ----------------------------------------------------------------------------------------------------------------------------------
# (4) effect lines, (5) ON without a switch
# ----------------------------------------------------------------------------------------------------------------------------------
def test_effect_lines_are_written():
    ops = FakeOps()
    logs = []
    st, _ = make_stage(spec_dict(shapes=[[8, 1]]), ops, ToyParts(ops), logs=logs)
    _accept(st)
    ops.phase = "queue"
    st.finish_pass(st.queue_pass(VS.Manifest(seq=1, episode=3, flags=0, blocks=(blk(0, [(0, 0, 8, 0, 0)]),), out_rows=(None,))))
    st.end_episode()
    line = [s for s in logs if s.startswith("PF2B-V100-STAGE rank=")]
    assert len(line) == 1
    for f in ("episode=3", "pass=1", "layers=[4,8)", "kinds=gdn3+qsa1", "width=8", "graph=1", "eager_layers=0", "ms_per_layer=",
              "handoff_ms=", "framed_out=1", "target=3080", "in_final_bad=0", "wait_status=0", "replayed=4"):
        assert f in line[0], f
    fe = [s for s in logs if s.startswith("FEATURE-EFFECT name=pf2b-v100-stage")]
    assert len(fe) == 1 and "passes=1" in fe[0] and "rows=8" in fe[0] and st.state == "released"



def test_mutant_estimated_instead_of_measured_is_caught():
    """A stage that published a fixed estimate would not follow the allocator: the published value must move with ops.reserved()."""
    ops = FakeOps()
    mib = []
    st, _ = make_stage(spec_dict(shapes=[[8, 1]]), ops, ToyParts(ops))
    st.mib_fn = mib.append
    _accept(st)
    first = mib[-1]
    ops.res += 7 << 20
    assert st.publish_mib("probe") == first + 7



# ----------------------------------------------------------------------------------------------------------------------------------
# KV in the home format (09.11.): ONLY int8_g64 is stored; the V100's KV_OUT quantizes with the host's formula
# ----------------------------------------------------------------------------------------------------------------------------------
def _same_formula(quant, x):
    """Structure + values against formhp_kvint8.quantize_rows (tolerance, no bit criterion): row bytes, group 64, fp16 scale per group,
    codes in [-127, 127], scales close, codes within 1, dequantized values close."""
    from flliper.srt import formhp_kvint8 as KQ

    h, d = x.shape[1], x.shape[2]
    geo = KQ.geometry(h, d)
    mine, ref = quant(x), KQ.quantize_rows(x)
    if tuple(mine.shape) != (x.shape[0], geo.row_bytes) or mine.dtype != torch.uint8:
        return False
    nc = h * d
    sm = mine[:, nc:].contiguous().view(torch.float16).float()
    sr = ref[:, nc:].contiguous().view(torch.float16).float()
    cm = mine[:, :nc].contiguous().view(torch.int8).int()
    cr = ref[:, :nc].contiguous().view(torch.int8).int()
    if not torch.allclose(sm, sr, rtol=1e-3, atol=1e-6) or int((cm - cr).abs().max()) > 1 or int(cm.abs().max()) > KQ.CODE_MAX:
        return False
    return torch.allclose(KQ.dequantize_rows(mine, h, d), KQ.dequantize_rows(ref, h, d), rtol=1e-2, atol=1e-2)



def test_kv_quantize_is_the_host_formula():
    from flliper.srt import formhp_kvint8 as KQ

    g = torch.Generator().manual_seed(3)
    for x in (torch.randn(37, 2, 256, generator=g), torch.randn(5, 2, 256, generator=g) * 1e3, torch.zeros(3, 2, 256),
              (torch.randn(9, 2, 256, generator=g) * 0.01).to(torch.float16)):
        assert _same_formula(VS.kv_quantize_rows, x)
    assert (VS.KV_GROUP, VS.KV_CODE_MAX, VS.KV_F16_MAX) == (KQ.GROUP, KQ.CODE_MAX, KQ.F16_MAX)
    assert VS.kv_int8_row_bytes(2, 256) == KQ.geometry(2, 256).row_bytes == 528
    p = KQ.quantize_rows(torch.randn(11, 2, 256, generator=g))
    torch.testing.assert_close(VS.kv_dequantize_rows(p, 2, 256, torch.float32), KQ.dequantize_rows(p, 2, 256))



def test_mutant_other_formula_or_group_size_is_caught():
    def group32(x):
        n, h, d = x.shape
        xf = x.float().reshape(n, h, d // 32, 32)
        s16 = (xf.abs().amax(-1) / 127.0).to(torch.float16)
        q = torch.clamp(torch.round(xf / s16.float().clamp_min(1e-30).unsqueeze(-1)), -127, 127)
        return torch.cat([q.to(torch.int8).reshape(n, h * d).view(torch.uint8), s16[..., ::2].reshape(n, -1).contiguous().view(torch.uint8)], 1)

    def floor_code(x):
        r = VS.kv_quantize_rows(x).clone()
        n, h, d = x.shape
        xf = x.float().reshape(n, h, d // 64, 64)
        s = (xf.abs().amax(-1) / 127.0).to(torch.float16).float().unsqueeze(-1)
        r[:, : h * d] = torch.floor(xf / s).clamp(-127, 127).to(torch.int8).reshape(n, h * d).view(torch.uint8)
        return r

    def code_max_100(x):
        n, h, d = x.shape
        xf = x.float().reshape(n, h, d // 64, 64)
        s16 = (xf.abs().amax(-1) / 100.0).to(torch.float16)
        q = torch.clamp(torch.round(xf / s16.float().unsqueeze(-1)), -100, 100)
        return torch.cat([q.to(torch.int8).reshape(n, h * d).view(torch.uint8), s16.reshape(n, -1).contiguous().view(torch.uint8)], 1)
    x = torch.randn(17, 2, 256, generator=torch.Generator().manual_seed(5))
    for mut in (group32, floor_code, code_max_100):
        assert not _same_formula(mut, x), mut.__name__



# ----------------------------------------------------------------------------------------------------------------------------------
# A5 K1 / K2, KIND_STAGE (A1 / F1 / F2), stage.aux (A4), the realstage5 relay helper (A6 (1))
# ----------------------------------------------------------------------------------------------------------------------------------
def test_k2_credit_bands_never_collide_and_li_16_is_refused():
    seen = {}
    for kind in ("hand", "kv", "aux", "state"):
        for li in range(VS.BAND_SIZE):
            ci = VS.credit_index(kind, li)
            assert 0 <= ci < VS.CREDIT_BLOCKS and ci not in seen, (kind, li, seen.get(ci))
            seen[ci] = (kind, li)
    assert len(seen) == VS.CREDIT_BLOCKS == 64 and VS.CREDIT_AREA == 64 * 64
    assert (VS.HAND_BAND, VS.KV_BAND, VS.AUX_BAND, VS.STATE_BAND) == (0, 16, 32, 48)
    for kind in ("hand", "kv", "aux", "state"):
        with pytest.raises(VS.StageRefused, match="credit band"):
            VS.credit_index(kind, 16)
    with pytest.raises(VS.StageRefused, match="credit band"):          # the hand-out link li + 1 must stay < 16
        VS.StageSpec.from_dict(spec_dict(li=15))
    try:   # once the runner's modules are committed: the same numbers
        from flliper.srt import formhp_pf2b_exec as EX
    except ImportError:
        return
    for kind in ("hand", "kv", "aux", "state"):
        for li in range(16):
            assert VS.credit_index(kind, li) == EX.credit_index(kind, li)



def test_k2_stage_window_puts_each_credit_in_its_band():
    ops = FakeOps()
    st, _ = make_stage(spec_dict(li=3, shapes=[[8, 1]]), ops, ToyParts(ops))
    info = st.open_windows()
    assert st.out_credit_off == VS.credit_offset("hand", 4) and st.kv_credit_off == VS.credit_offset("kv", 3)
    assert st.aux_credit_off == VS.credit_offset("aux", 3) and info["credit_base"] == 0 and st.inbox_off >= VS.CREDIT_AREA
    L = st.spec.out.layout
    assert all(L.consumed_flag(k) + 4 <= VS.CREDIT_STRIDE for k in range(L.depth))      # a link's consumed words fit its 64 B block



def test_aux_salt_is_fixed_and_never_a_hand_salt_A10():
    assert VS.KIND_AUX == 6 and VS.aux_salt(3, 4) == (6 << 16) | (3 << 8) | 4
    for li in range(16):
        for sender in range(5):
            assert VS.aux_salt(li, sender) not in {VS.frame_salt(li, sender), VS.frame_salt(li + 1, sender), VS.frame_salt(li, 0)}



def test_quiet_windows_hold_every_allocation_and_free():
    ops = FakeOps()
    ops.spinning = True
    qs = []
    sp = VS.StageSpec.from_dict(spec_dict(shapes=[[8, 1]]))
    st = VS.V100Stage(sp, ops, ToyParts(ops), regions=lambda s_: types.SimpleNamespace(t=torch.zeros(1 << 20, dtype=torch.uint8)),
                      windows=lambda n: types.SimpleNamespace(t=torch.zeros(int(n), dtype=torch.uint8), size=int(n), reply={}),
                      dev=torch.device("cpu"), logf=(logs := []).append, quiet=spin_quiet(ops, qs))
    st.open_windows()
    with pytest.raises(VS.StageRefused, match="quiet window"):
        st.alloc()                                                         # outside a quiet window: refused (point 2)
    st.accept()
    ops.phase = "queue"
    st.finish_pass(st.queue_pass(VS.Manifest(seq=1, episode=3, flags=0, blocks=(blk(0, [(0, 0, 8, 0, 0)]),), out_rows=(None,))))
    st.finish_pass(st.queue_pass(VS.Manifest(seq=2, episode=3, flags=0, blocks=(blk(1, [(0, 0, 4, 8, 8)]),), out_rows=(None,))))   # late shape
    st.end_episode()
    assert ops.alloc_events and all(not spin for _w, spin in ops.alloc_events), ops.alloc_events     # nothing while the spin runs
    kinds = [w for w, _ in ops.alloc_events]
    assert "new_pools" in kinds and "reserve" in kinds and kinds[-1] == "drop_pools"
    assert qs == ["accept", "late capture W4 n1", "END release"]
    assert any("QUIET" in x and "held_ms=" in x for x in logs)



def test_h3b_release_lowers_the_household_to_the_window():
    ops = FakeOps()
    mib = []
    st, _ = make_stage(spec_dict(shapes=[[8, 1]]), ops, ToyParts(ops))
    st.mib_fn = mib.append
    win = st.open_windows()
    st.accept()
    w_mib = -(-st.inbox_win.size // (1 << 20))
    assert mib[0] > w_mib and max(mib) > w_mib                             # booked, then measured (pools + graphs)
    st.end_episode()
    assert mib[-1] == w_mib and st.state == "released" and win is not None   # only the pinned window stays



def test_h4_release_drains_the_stream_while_the_buffers_still_live():
    ops = FakeOps()
    st, _ = make_stage(spec_dict(shapes=[[8, 1]]), ops, ToyParts(ops))
    _accept(st)
    ops.syncs.clear()
    ops.sync_probe = lambda: st.pools is not None and bool(st.graphs)
    st.release()
    assert True in ops.syncs and st.pools is None and not st.graphs



def test_kv_out_per_block_is_the_host_payload(monkeypatch):
    from flliper.srt import formhp_kvint8 as KQ

    ops = FakeOps()
    home = types.SimpleNamespace(t=torch.zeros(2 << 20, dtype=torch.uint8))
    d = spec_dict(layers=[6, 8], kinds=["gdn", "qsa"], shapes=[[8, 1]], reqs=[[0, 0, 16]],
                  kv_link={"region": {"name": "home"}, "offset": 1024, "nbytes": 1 << 20, "framed": False, "salt": VS.frame_salt(1, 3)})
    st, _ = make_stage(d, ops, ToyParts(ops), regs={"home": home})
    _accept(st)
    ops.phase = "queue"
    g = torch.Generator().manual_seed(8)
    k = (torch.randn(8, 2, 256, generator=g) * 2).to(torch.float16)
    v = torch.randn(8, 2, 256, generator=g).to(torch.float16)
    cells = torch.arange(8) + st.pages.cell0(0)
    for h in range(2):
        st.pools.kc[7][h].view(-1, 256)[cells] = k[:, h]
        st.pools.vc[7][h].view(-1, 256)[cells] = v[:, h]
    ik = torch.randn(2, 128, generator=g).to(torch.float16)
    st.pools.ik[7].view(-1, 128)[st.pages.icell0(0) + torch.arange(2)] = ik       # the group starts 0 and 4
    st.finish_pass(st.queue_pass(VS.Manifest(seq=1, episode=3, flags=0, blocks=(blk(0, [(0, 0, 8, 0, 0)], layers=(6, 8)),), out_rows=(None,))))
    L = VS.byte_layout(1 << 20, depth=2, framed=False)
    spec = VS.kv_payload_spec([7], [], 8, 0, 2, gdn_wb=False)
    assert [k_ for k_, _s, _d in spec] == ["pf2b_qsa_ck:7", "swing_k:7", "swing_v:7"]
    raw = home.t[1024 + L.hc_off(0): 1024 + L.hc_off(0) + VS.spec_bytes(spec)]
    ck = raw[: 2 * 256].view(torch.bfloat16).view(2, 128)
    kr = raw[512: 512 + 8 * 528].view(8, 528)
    torch.testing.assert_close(ck.float(), ik.float(), rtol=1e-2, atol=1e-2)
    dq = KQ.dequantize_rows(kr, 2, 256)
    assert float((dq - k.float()).norm() / k.float().norm()) <= 1e-2
    assert int(home.t[1024: 1028].view(torch.int32)[0]) == 1                         # arrive word of the byte link's slot 0
    from flliper.srt import formhp_pf2b_exec as EX
    assert EX.byte_layout(1 << 20, depth=2, framed=False) == L or (EX.byte_layout(1 << 20, depth=2, framed=False).hc_row_bytes == L.hc_row_bytes)



def test_payload_spec_and_keys_equal_the_runner():
    from flliper.srt import formhp_pf2b_exec as EX
    from flliper.srt import formhp_pf2b_pools as PO
    from flliper.srt.pdflip import p_layer_split as PLS

    assert (VS.WB_K, VS.WB_V, VS.WB_SSM, VS.WB_QK) == (PLS.WB_K, PLS.WB_V, PLS.WB_SSM, PO.WB_QK)
    kbuf = torch.zeros(4, 1, 528, dtype=torch.uint8)
    conv, tmp = torch.zeros(3, 10240, 3, dtype=torch.bfloat16), torch.zeros(3, 48, 128, 128, dtype=torch.float32)
    ck = torch.zeros(4, 1, 128, dtype=torch.bfloat16)
    for attn, gdn, n_loc, n_ck, wb in (([7], [4, 5], 12, 3, True), ([3, 11], [], 5, 2, False), ([], [4, 10, 2], 0, 0, True)):
        theirs = EX.payload_spec(attn, gdn, lambda l: (kbuf, kbuf), lambda l: (conv, tmp), n_loc, 1, gdn_wb=wb,
                                 qsa_ck=(lambda l: ck) if n_ck else None, n_ck=n_ck)
        assert VS.kv_payload_spec(attn, gdn, n_loc, 1, n_ck, gdn_wb=wb) == theirs
    assert VS.STATE_ARG.format == EX.STATE_ARG.format



def test_state_in_lands_and_state_out_sends_in_the_host_format_f12():
    from flliper.srt import formhp_kvint8 as KQ

    ops = FakeOps()
    hs = types.SimpleNamespace(t=torch.zeros(9 << 20, dtype=torch.uint8))
    hc = types.SimpleNamespace(t=torch.zeros(8192, dtype=torch.uint8))
    d = spec_dict(layers=[6, 8], kinds=["gdn", "qsa"], shapes=[[8, 1]], reqs=[[0, 0, 32]],
                  state_out_link={"region": {"name": "hs"}, "offset": 0, "nbytes": 8 << 20, "framed": False},
                  state_in_link={"offset": 300000, "nbytes": 8 << 20, "framed": False, "credit_region": {"name": "hc"}})
    st, _ = make_stage(d, ops, ToyParts(ops), regs={"hs": hs, "hc": hc})
    st.open_windows()
    st.accept()
    ops.phase = "queue"
    g = torch.Generator().manual_seed(2)
    pre = 8
    kx = torch.randn(pre, 2, 256, generator=g)
    ckx = torch.randn(2, 1, 128, generator=g).to(torch.bfloat16)
    conv = torch.randn(1, 10240, 3, generator=g).to(torch.bfloat16)
    ssm = torch.randn(1, 48, 128, 128, generator=g)
    spec = VS.kv_payload_spec([7], [6], pre, 1, 2, gdn_wb=True)
    pay = {"swing_k:7": KQ.quantize_rows(kx).view(pre, 1, 528), "swing_v:7": KQ.quantize_rows(kx * 0.5).view(pre, 1, 528),
           "pf2b_qsa_ck:7": ckx, "swing_ssm:6.0": conv, "swing_ssm:6.1": ssm}
    buf = torch.cat([pay[k_].contiguous().view(torch.uint8).reshape(-1) for k_, _s, _d in spec])
    L = VS.byte_layout(8 << 20, depth=2, framed=False)
    assert buf.numel() <= L.hc_row_bytes
    w = st.inbox_win.t[300000:]
    w[L.arg_off(0): L.arg_off(0) + 16] = torch.frombuffer(bytearray(VS.STATE_ARG.pack(0, 2, pre)), dtype=torch.uint8)
    w[L.hc_off(0): L.hc_off(0) + buf.numel()] = buf
    w[L.arrive_flag(0): L.arrive_flag(0) + 4].view(torch.int32)[0] = 1
    st.finish_pass(st.queue_pass(VS.Manifest(seq=1, episode=3, flags=0, blocks=(blk(0, [(0, 0, 8, pre, pre)], layers=(6, 8)),), out_rows=(None,))))
    s0 = st.pages.slot_of(0)
    assert st.stats["state_in"] == 1 and int(hc.t[VS.credit_offset("state", 1) + L.consumed_flag(0):][:4].view(torch.int32)[0]) == 1
    torch.testing.assert_close(st.pools.kc[7][1].view(-1, 256)[:pre].float(), KQ.dequantize_rows(pay["swing_k:7"].view(pre, 528), 2, 256)[:, 1],
                               rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(st.pools.ik[7].view(-1, 128)[st.pages.icell0(0) + torch.arange(2)].float(), ckx.view(2, 128).float(), rtol=1e-2,
                               atol=1e-2)
    out = VS.kv_payload_spec([], [6], 0, 1, 0, gdn_wb=True)
    raw = hs.t[L.hc_off(0): L.hc_off(0) + VS.spec_bytes(out)]
    conv_out = raw[: VS._nb(out[0][1], out[0][2])].view(torch.bfloat16).view(1, 10240, 3)
    assert out[0][0] == "swing_ssm:6.0" and out[0][2] == torch.bfloat16                    # F12: conv in the host's model dtype on the wire
    torch.testing.assert_close(conv_out.float(), st.pools.conv[6][s0:s0 + 1].to(torch.bfloat16).float())
    assert st.pools.conv[6].dtype == torch.float16                                          # fp16 on the V100



def test_meta_image_group_starts_and_scratch():
    pages = VS.Pages([(0, 16, 20), (5, 0, 8)], VS.G)
    m = VS.Meta(8, 2, ppr=pages.ppr, ippr=pages.ippr, dev="cpu", pin=False)
    b = blk(0, [(0, 0, 5, 16, 16), (5, 5, 3, 0, 0)])
    img = m.image(b, 0, pages, (4,))
    m.load(img)
    v = m.v
    assert v["cu"].tolist() == [0, 5, 8] and v["slot32"].tolist() == [0, 1] and v["has_init"].tolist() == [1, 0]
    assert v["seqlens"].tolist() == [21, 3] and v["pos"].tolist() == [16, 17, 18, 19, 20, 0, 1, 2]
    assert v["bp"].tolist() == [0, 1] + [-1] * (m.P - 2) and v["tco"].tolist() == [0, 0] + [-1] * (m.P - 2)
    il = v["idx_loc"].tolist()
    assert il[0] == pages.icell0(0) + 4                         # F4: pos 16 starts a COMPLETE group (16..19) -> slot 16 // 4
    assert il[4] == pages.iscratch_cell and il[5] == pages.iscratch_cell     # pos 20 / req 5 pos 0: open tail groups -> scratch
    assert m.n_ck == 3 and v["ck_cell"].tolist()[:3] == [pages.icell0(0) + 4, pages.icell0(0) + 5, pages.icell0(5)]
    m.load(m.prime_image(pages))
    assert set(v["slot32"].tolist()) == {pages.scratch_slot}



def test_bulk_lane_weights_only_credits_into_the_host_band():
    small = {"gdn": [("gdn.norm", (128,), torch.float16)], "qsa": [("qsa.q_norm", (256,), torch.float16)]}
    M = VS
    old = M.weight_table
    M.weight_table = lambda kind, g=VS.G: small[kind]
    try:
        ops = FakeOps()
        host = types.SimpleNamespace(t=torch.zeros(8192, dtype=torch.uint8))
        d = spec_dict(layers=[6, 8], kinds=["gdn", "qsa"], shapes=[[8, 1]], purpose="serve", moe="owners", weights="bulk",
                      inbox=dict(layout=dict(width=8, framed=True), peer="5090", region={"name": "host"}, offset=VS.credit_offset("hand", 1)),
                      bulk_credit={"region": {"name": "host"}, "offset": VS.bulk_credit_offset(1)})
        st, _ = make_stage(d, ops, ToyParts(ops), regs={"host": host})
        info = st.open_windows()
        with st.in_quiet("t"):
            st.alloc()
        bk = info["bulk"]
        payload = torch.randint(0, 256, (bk["payload_bytes"],), dtype=torch.uint8, generator=torch.Generator().manual_seed(9))
        FR.send(st.inbox_win.t[bk["slots_offset"]: bk["slots_offset"] + bk["slot_bytes"]], payload, VS.frame_round(3, 0), bk["salt"])
        st.inbox_win.t[bk["lane_offset"]: bk["lane_offset"] + 4].view(torch.int32)[0] = 1
        st.land_bulk()
        assert st.bulk_stats["final_bad"] == 0 and int(host.t[VS.bulk_credit_offset(1):][:4].view(torch.int32)[0]) == 1
        assert torch.equal(st.weights[6]["gdn.norm"].view(torch.uint8), payload[:256])
        from flliper.srt import formhp_pf2b_boot as BO
        assert (VS.BULK_BAND, VS.HOST_CREDIT_BLOCKS, VS.bulk_credit_offset(5)) == (BO.BULK_BAND, BO.CREDIT_BLOCKS, BO.bulk_credit_offset(5))
    finally:
        M.weight_table = old



def test_frame_round_is_the_runners():
    from flliper.srt import formhp_pf2b_frame as FRM

    for ep in (0, 1, 7, (1 << 30) - 1, 1 << 30, (1 << 32) + 5):
        for n in (0, 1, 1000):
            assert VS.frame_round(ep, n) == FRM.frame_round(ep, n)



def test_state_in_dequantizes_a_long_prefix_in_bounded_chunks(monkeypatch):
    """KV_IN of a prefix: the fp32 temporaries of the int8_g64 -> fp16 cast are bounded by STATE_IN_CHUNK rows (a 100k prefix whole would be
    ~700 MiB outside the pass reserve, cudaMalloc against the armed spin, unbooked). The landed cache is the same as unchunked (the F12 test,
    run with chunks of 3 rows over an 8-row prefix). Mutant (whole prefix at once): the largest dequantized piece is 8 rows."""
    sizes = []
    real = VS.kv_dequantize_rows

    def spy(packed, *a, **k):
        sizes.append(int(packed.reshape(-1, VS.kv_int8_row_bytes(a[0], a[1])).shape[0]))
        return real(packed, *a, **k)
    monkeypatch.setattr(VS, "kv_dequantize_rows", spy)
    monkeypatch.setattr(VS, "STATE_IN_CHUNK", 3)
    test_state_in_lands_and_state_out_sends_in_the_host_format_f12()
    assert sizes and max(sizes) <= 3 and sum(sizes) == 2 * 8, sizes     # K and V of the 8-row prefix, in pieces of <= 3 rows
    assert VS.STATE_IN_CHUNK == 3 and 4096 * 7 * 1024 < VS.HEADROOM_MIN



def test_w1_cudaops_mark_done_asks_the_recorded_event_never_the_stream(monkeypatch):
    """Review W1: the REAL CudaOps path (``mark_stream`` / ``mark_done``) on a fake event and a fake stream. The stream says "idle" (query True -- it
    carries later work in production, or answers for an unrelated moment) while the event recorded at the failure point is still open: ``mark_done`` must
    follow the EVENT. Mutant (``mark_done`` -> ``self.stream.query()``): red."""
    class FakeEvent:
        def __init__(self, *a, **k):
            self.done, self.recorded_on = False, None

        def record(self, stream):
            self.recorded_on = stream

        def query(self):
            return self.done

    class FakeStream:
        queried = 0

        def query(self):
            FakeStream.queried += 1
            return True
    monkeypatch.setattr(torch.cuda, "Event", FakeEvent)
    ops = object.__new__(VS.CudaOps)
    ops.stream = FakeStream()
    ev = ops.mark_stream()
    assert isinstance(ev, FakeEvent) and ev.recorded_on is ops.stream            # recorded on the stage stream, behind the episode's work
    assert ops.mark_done(ev) is False                                            # the event is open although the stream is "idle"
    ev.done = True
    assert ops.mark_done(ev) is True
    assert FakeStream.queried == 0, "stream.query() must never answer for the held work"
    src = pathlib.Path(VS.__file__).read_text()
    body = src[src.index("    def mark_done(self, ev"):src.index("    def fence(self, buf", src.index("    def mark_done(self, ev"))]
    assert "stream.query" not in body



# ---------------------------------------------------------------------------------------------------------------------- D-1 (A12.9)
def _d1_arm(ops, need, qs, ep, *, logs=None, big_window=False):
    """The service's ARM sequence of the stage: alloc in its short window, the capture OUTSIDE it (``big_window`` = the mutant: one window)."""
    ops.spinning = True
    sp = VS.StageSpec.from_dict(spec_dict(episode=ep, shapes=[[8, 1], [8, 2]]))
    st = VS.V100Stage(sp, ops, ToyParts(ops), regions=lambda s_: types.SimpleNamespace(t=torch.zeros(1 << 20, dtype=torch.uint8)),
                      windows=lambda n: types.SimpleNamespace(t=torch.zeros(int(n), dtype=torch.uint8), size=int(n), reply={}),
                      dev=torch.device("cpu"), logf=(logs.append if logs is not None else (lambda s_: None)), quiet=spin_quiet(ops, qs),
                      graph_need=need)
    if big_window:
        with st.in_quiet("ARM build"):
            st.open_windows()
            st.alloc()
            st.capture_all()
    else:
        with st.in_quiet("ARM alloc"):
            st.open_windows()
            st.alloc()
        st.capture_all()
    return st



def _check_d1_known(st, ops, qs, need_before):
    """(a): the key was known -> ONE window (alloc); reserve_graph(G) ran inside it; every capture ran outside (the armed spin)."""
    assert qs == ["ARM alloc"], qs
    assert ops.reserve_graph_calls == [need_before], ops.reserve_graph_calls
    assert ("reserve_graph", False) in ops.alloc_events
    caps = [spin for w, spin in ops.alloc_events if w == "capture"]
    assert caps and all(caps), "the captures run outside every quiet window"
    assert st.capture_windows == 0



def test_d1_a_known_key_captures_without_a_window_and_reserves_the_graph_pool_in_the_alloc_window():
    need, ops = {}, FakeOps()
    ops.cap_need = 3 << 20
    st1 = _d1_arm(ops, need, [], 1)
    key = st1.graph_key()
    g = need[key]
    assert g == ops.cap_need * len(ops.captures) > 0
    st1.end_episode()
    ops.captures.clear()
    ops.alloc_events.clear()
    ops.reserve_graph_calls.clear()
    qs2, logs = [], []
    st2 = _d1_arm(ops, need, qs2, 2, logs=logs)
    _check_d1_known(st2, ops, qs2, g)
    assert st2.capture_pool_growth == 0 and need[key] == g
    assert not any("WARN" in s and "capture_pool_growth" in s for s in logs)



def test_mutant_the_capture_in_the_big_window_is_caught_by_the_known_key_check():
    need, ops = {}, FakeOps()
    ops.cap_need = 3 << 20
    st1 = _d1_arm(ops, need, [], 1)
    g = need[st1.graph_key()]
    st1.end_episode()
    ops.captures.clear()
    ops.alloc_events.clear()
    ops.reserve_graph_calls.clear()
    qs = []
    st2 = _d1_arm(ops, need, qs, 2, big_window=True)          # today's shape: alloc AND capture in ONE window
    with pytest.raises(AssertionError):
        _check_d1_known(st2, ops, qs, g)



def test_d1_b_an_unknown_key_captures_per_layer_and_shape_in_its_own_window_and_measures_the_need():
    need, ops, qs = {}, FakeOps(), []
    ops.cap_need = 2 << 20
    st = _d1_arm(ops, need, qs, 1)
    layers = [4, 5, 6, 7]
    want = [f"capture l{l} W{W}" for (W, _n) in [(8, 1), (8, 2)] for l in layers]
    assert qs == ["ARM alloc"] + want, qs
    assert st.capture_windows == len(want)
    assert need[st.graph_key()] == ops.cap_need * len(ops.captures) > 0           # measured for the next time (pool after the capture - before)
    assert ops.reserve_graph_calls == []                                           # nothing known: nothing reserved
    assert all(not spin for w, spin in ops.alloc_events if w == "capture"), "every capture of an unknown key sits inside a window"
    # the window of one layer is short: it holds that layer's capture only, between two windows the decode rounds run (the spin is armed again)
    assert ops.spinning is True



def test_d1_c_pool_growth_during_a_known_key_capture_warns_and_raises_the_need():
    need, ops = {}, FakeOps()
    ops.cap_need = 1 << 20
    st1 = _d1_arm(ops, need, [], 1)
    key = st1.graph_key()
    g1 = need[key]
    st1.end_episode()
    ops.cap_need = 2 << 20                                    # the captures now take twice what the last episode measured
    logs = []
    st2 = _d1_arm(ops, need, [], 2, logs=logs)
    growth = 2 * g1 - g1
    assert st2.capture_pool_growth == growth > 0
    warn = [s for s in logs if "WARN" in s and "capture_pool_growth_mib=" in s]
    assert len(warn) == 1 and f"capture_pool_growth_mib={growth / (1 << 20):g}" in warn[0], warn
    assert need[key] == g1 + growth                            # raised: the next episode reserves exactly that
    st2.end_episode()
    ops.reserve_graph_calls.clear()
    logs3 = []
    st3 = _d1_arm(ops, need, [], 3, logs=logs3)
    assert ops.reserve_graph_calls == [g1 + growth] and st3.capture_pool_growth == 0 and not any("WARN" in s and "growth" in s for s in logs3)



def test_d1_the_capture_needs_a_window_or_a_reserved_pool():
    need, ops = {}, FakeOps()
    ops.spinning = True
    sp = VS.StageSpec.from_dict(spec_dict(shapes=[[8, 1]]))
    st = VS.V100Stage(sp, ops, ToyParts(ops), regions=lambda s_: types.SimpleNamespace(t=torch.zeros(1 << 20, dtype=torch.uint8)),
                      windows=lambda n: types.SimpleNamespace(t=torch.zeros(int(n), dtype=torch.uint8), size=int(n), reply={}),
                      dev=torch.device("cpu"), logf=lambda s_: None, quiet=spin_quiet(ops), graph_need=need)
    need[st.graph_key()] = 1 << 20                              # a known key, but the stage was never allocated: no reserved pool -> refused
    with pytest.raises(VS.StageRefused, match="reserved"):
        st.capture_all()


MIB = 1 << 20



# ---- (a) QSA capability --------------------------------------------------------------------------------------------------------------------------
def _fake_onecat(monkeypatch):
    nat = types.SimpleNamespace(load_native_ops=lambda cuda_ok=False: (types.SimpleNamespace(qsa=1, gdn=1, hc=1, conv=1), {}))
    monkeypatch.setattr(VS, "load_onecat", lambda: nat)
    monkeypatch.setattr(VS, "load_pre_indexer", lambda g: (lambda *a, **k: None, ""))



def test_mutant_no_ring_payload_reports_no_qsa(monkeypatch):
    _fake_onecat(monkeypatch)
    monkeypatch.setattr(VS.V100Stage, "KS_WIRE", False)
    info = VS.probe_qsa()
    assert info["qsa"] == 0 and "pending" in info["qsa_why"], info



# ---- (b) activations are booked ---------------------------------------------------------------------------------------------------------------------
def test_acts_bytes_is_the_allocation_and_a_gdn_only_segment_has_no_qsa_buffers():
    g = dict(VS.G)
    for groups in (VS.ACT_GROUPS, VS.acts_groups_for(("gdn", "gdn")), VS.acts_groups_for(("qsa",))):
        a = VS.Acts(16, g, "cpu", groups=groups)
        real = sum(t.numel() * t.element_size() for t in vars(a).values() if isinstance(t, torch.Tensor))
        assert real == a.nbytes <= VS.acts_bytes(16, g, groups) <= real + 512 * len(vars(a)), groups
    full, gdn = VS.acts_bytes(2048, g), VS.acts_bytes(2048, g, VS.acts_groups_for(("gdn", "gdn", "gdn")))
    assert 500 * MIB < full < 540 * MIB, full / MIB          # the design's ~519 MiB at width 2048
    assert full - gdn > 140 * MIB, (full - gdn) / MIB       # the QSA group (146 MiB) a GDN-only segment no longer allocates
    a = VS.Acts(8, g, "cpu", groups=VS.acts_groups_for(("gdn",)))
    assert a.qkv is None and a.qi is None and a.qkvz is not None and a.logits is not None



def test_a_tail_width_is_a_view_of_the_one_allocation():
    g = dict(VS.G)
    base = VS.Acts(16, g, "cpu")
    nar = base.narrowed(8)
    fresh = VS.Acts(8, g, "cpu")
    for nm in ("x_in", "h", "qkvz", "q", "gg", "normed", "qkv", "sel", "logits", "topk_ids", "gu"):
        t, f = getattr(nar, nm), getattr(fresh, nm)
        assert t.shape == f.shape and t.dtype == f.dtype and t.is_contiguous(), nm
        assert t.untyped_storage().data_ptr() == getattr(base, nm).untyped_storage().data_ptr(), nm      # the same memory, no second allocation
        assert t.data_ptr() == getattr(base, nm).data_ptr(), nm
    with pytest.raises(VS.StageRefused):
        base.narrowed(32)



def test_the_stage_allocates_one_acts_for_all_planned_widths():
    ops = FakeOps()
    fac = ToyParts(ops)
    st, _ = make_stage(spec_dict(shapes=[[4, 1], [8, 1], [8, 2]]), ops, fac)
    _accept(st)
    assert set(st.acts) == {4, 8}
    assert st.acts[4].x_in.untyped_storage().data_ptr() == st.acts[8].x_in.untyped_storage().data_ptr()
    assert st.acts[8].W == 8 and st.acts[4].W == 4



def test_planned_bytes_counts_the_activations(monkeypatch):
    ops = FakeOps()
    st, _ = make_stage(spec_dict(), ops, ToyParts(ops))
    a = st.activation_bytes()
    assert a >= VS.acts_bytes(8, st.spec.g, VS.acts_groups_for(st.spec.kinds)) > 0
    with_acts = st.planned_bytes()
    monkeypatch.setattr(VS.V100Stage, "activation_bytes", lambda self: 0)
    assert with_acts - st.planned_bytes() == a, "the booking carries the activations and nothing else changed"
    assert st.planned_bytes_pre() == st.planned_bytes() + int(st.spec.bulk_plan()["payload_bytes"])



# ---- (c) the stage between two large prefills ----------------------------------------------------------------------------------------------------
def _pass(st, p=0):
    """One toy pass of three blocks, as the capture test of the stage tests runs it (the 3080 has consumed slot 0 before the third send)."""
    st.inbox_win.t[st.out_credit_off + st.spec.out.layout.consumed_flag(0): st.out_credit_off + st.spec.out.layout.consumed_flag(0) + 4] \
        .view(torch.int32)[0] = 1
    b = [blk(3 * p, [(0, 0, 8, 8 * p, 8 * p)], pass_no=p), blk(3 * p + 1, [(0, 0, 4, 8 * p + 8, 8 * p + 8), (1, 4, 4, 4 * p, 4 * p)], pass_no=p),
         blk(3 * p + 2, [(1, 0, 8, 4 * p + 4, 4 * p + 4)], pass_no=p)]
    man = VS.Manifest(seq=p + 1, episode=st.spec.episode, flags=0, blocks=tuple(b), out_rows=(None, None, None))
    st.finish_pass(st.queue_pass(man))



def _warm_stage(**kw):
    ops = FakeOps()
    fac = ToyParts(ops)
    st, regs = make_stage(spec_dict(**kw), ops, fac)
    _accept(st)
    ops.phase = "queue"
    _pass(st)
    ops.phase = "accept"
    return st, ops, fac, regs



def test_hold_keeps_graphs_and_pools_and_drops_the_wiring():
    st, ops, fac, _ = _warm_stage()
    n_graphs, n_caps, res = len(st.graphs), len(ops.captures), ops.res
    pools = st.pools
    st.end_episode(hold=True)
    assert st.state == "warm" and st.holds == 1 and st.pools is pools
    assert len(st.graphs) == n_graphs and len(ops.captures) == n_caps and ops.res == res
    assert not [e for e in ops.alloc_events if e[0] == "drop_pools"], "nothing went back to the card"
    assert st.inbox_win is None and st.out_region is None and not st.links, "the episode's wiring is dropped (the next ARM opens it afresh)"



def test_end_without_keep_releases_as_before():
    st, ops, _, _ = _warm_stage()
    st.end_episode()
    assert st.state == "released" and not st.graphs and any(e[0] == "drop_pools" for e in ops.alloc_events)



def test_fit_reason_names_what_does_not_fit(monkeypatch):
    st, ops, _, _ = _warm_stage()
    st.end_episode(hold=True)
    sp = lambda **kw: VS.StageSpec.from_dict(spec_dict(**kw))   # noqa: E731
    assert st.fit_reason(sp(episode=4)) is None
    assert st.fit_reason(sp(episode=4, shapes=[[8, 1]])) is None, "fewer shapes still fit"
    assert st.fit_reason(sp(episode=4, shapes=[[8, 1], [8, 2], [4, 1]])) is None, "a shape without graphs yet is captured, not a misfit"
    assert "layers/kinds" in st.fit_reason(sp(episode=4, kinds=["gdn", "gdn", "gdn", "gdn"]))
    assert "layers/kinds" in st.fit_reason(sp(episode=4, layers=[5, 9]))
    assert "pages" in st.fit_reason(sp(episode=4, reqs=[[0, 0, 4000], [1, 0, 8]], max_seq=4008))
    assert "nslots" in st.fit_reason(sp(episode=4, reqs=[[0, 0, 8], [1, 0, 8], [2, 0, 8]]))
    assert "rope_theta" in st.fit_reason(sp(episode=4, rope_theta=5e6))
    st.state = "ready"
    assert "not warm" in st.fit_reason(sp(episode=4))
    st.state = "warm"
    monkeypatch.setattr(VS.V100Stage, "fit_reason", lambda self, sp_: None)          # the mutant: every episode "fits"
    with pytest.raises(AssertionError):
        r = st.fit_reason(sp(episode=4, reqs=[[0, 0, 4000], [1, 0, 8]], max_seq=4008))
        assert r and "pages" in r



def test_rewire_runs_the_next_episode_on_the_held_graphs_and_starts_it_from_zero():
    st, ops, fac, _ = _warm_stage()
    n_graphs, n_caps, captured = len(st.graphs), len(ops.captures), st.stats["captured"]
    assert st.stats["passes"] == 1
    st.end_episode(hold=True)
    sp = VS.StageSpec.from_dict(spec_dict(episode=4))
    st.rewire(sp, 0)
    assert st.state == "rewired" and st.reuses == 1 and st.spec.episode == 4 and not st.allocated
    st.open_windows()
    st.land_bulk()
    acc = st.accept()
    assert st.state == "ready" and len(ops.captures) == n_caps and st.stats["captured"] == captured and len(st.graphs) == n_graphs, "no second capture"
    assert acc["gaps"] == ["idx.select@7"] or acc["gaps"] == [], acc
    assert st.stats["passes"] == 0 and st.stats["replayed"] == 0 and st._ring_ctr == 0 and st.seen == {}, "the episode's counters start from zero"
    ops.phase = "queue"
    fac.calls.clear()
    _pass(st)
    ok, bad = graph_only(fac, st)
    assert ok, bad[:5]
    assert st.stats["passes"] == 1 and st.stats["replayed"] == 3 * 4 and len(ops.captures) == n_caps, "the pass replays the held graphs"



def test_rewire_zeroes_the_pools(monkeypatch):
    st, ops, _, _ = _warm_stage()
    l0 = st.gdn_layers[0]
    st.pools.ssm[l0].fill_(3.0)
    st.pools.conv[l0].fill_(2.0)
    st.end_episode(hold=True)
    st.rewire(VS.StageSpec.from_dict(spec_dict(episode=4)), 0)
    st.open_windows()
    st.land_bulk()
    st.accept()
    assert float(st.pools.ssm[l0].abs().sum()) == 0.0 and float(st.pools.conv[l0].abs().sum()) == 0.0, "no state of episode 3 may leak into episode 4"



def test_mutant_rewire_without_zeroing_is_caught(monkeypatch):
    monkeypatch.setattr(VS.Pools, "zero_", lambda self: None)
    with pytest.raises(AssertionError):
        test_rewire_zeroes_the_pools(monkeypatch)



def test_rewire_of_a_misfit_is_refused_by_name():
    st, ops, _, _ = _warm_stage()
    st.end_episode(hold=True)
    with pytest.raises(VS.StageRefused, match="warm rewire refused: .*pages"):
        st.rewire(VS.StageSpec.from_dict(spec_dict(episode=4, reqs=[[0, 0, 4000], [1, 0, 8]], max_seq=4008)), 0)



def test_the_hold_refuses_when_the_drain_failed():
    st, ops, _, _ = _warm_stage()
    ops.sync_stream = lambda: (_ for _ in ()).throw(RuntimeError("cudaErrorLaunchFailure (test)"))
    assert st.hold() is False and st.state != "warm"



def test_250_kv_out_of_a_padded_block_sends_the_real_rows_only(monkeypatch):
    """Z1D48 (bd4946fd22), the first episode with an attention layer on a V100: "[nan-guard] FIRST non-finite mlp_in at layer 27 ... rows=64,
    context depth=72064", "NAN-RESPONSE HALT". The pass's last block (320 real rows) is padded to the width with the scratch segment
    (formhp_pf2b_passes._pad_block: "the peer's KV_OUT sends that prefix"); the V100's KV_OUT carried every row and the scratch groups' keys, the host
    unpacked the layout of the real rows (formhp_pf2b_exec.HostPass._block_locs skips req < 0)."""
    from flliper.srt import formhp_kvint8 as KQ

    pages = VS.Pages([(0, 0, 8)], VS.G)
    m = VS.Meta(8, 2, ppr=pages.ppr, ippr=pages.ippr, dev="cpu", pin=False)
    m.image(blk(0, [(0, 0, 5, 0, 0), (-1, 5, 3, 0, 0)]), 0, pages, None)
    assert m.n_home == 5 and m.n_ck_home == 2 and m.n_ck == 3      # the REAL request's group starts (positions 0 and 4) are the prefix of the 3 cells; the scratch rows' one stays in the image
    m1 = VS.Meta(8, 1, ppr=pages.ppr, ippr=pages.ippr, dev="cpu", pin=False)
    m1.image(blk(1, [(0, 0, 8, 0, 0)]), 0, pages, None)
    assert m1.n_home == 8 and m1.n_ck_home == 2 and m1.n_ck == 2   # a full block: as before
    with pytest.raises(VS.StageRefused):
        m.image(blk(2, [(-1, 0, 3, 0, 0), (0, 3, 5, 0, 0)]), 0, pages, None)      # the real rows must be the prefix: named, never a shifted payload

    ops = FakeOps()
    home = types.SimpleNamespace(t=torch.zeros(2 << 20, dtype=torch.uint8))
    d = spec_dict(layers=[6, 8], kinds=["gdn", "qsa"], shapes=[[8, 2]], reqs=[[0, 0, 16]],
                  kv_link={"region": {"name": "home"}, "offset": 1024, "nbytes": 1 << 20, "framed": False, "salt": VS.frame_salt(1, 3)})
    st, _ = make_stage(d, ops, ToyParts(ops), regs={"home": home})
    _accept(st)
    ops.phase = "queue"
    g = torch.Generator().manual_seed(9)
    k = (torch.randn(5, 2, 256, generator=g) * 2).to(torch.float16)
    v = torch.randn(5, 2, 256, generator=g).to(torch.float16)
    cells = torch.arange(5) + st.pages.cell0(0)
    for h in range(2):
        st.pools.kc[7][h].view(-1, 256)[cells] = k[:, h]
        st.pools.vc[7][h].view(-1, 256)[cells] = v[:, h]
    ik = torch.randn(2, 128, generator=g).to(torch.float16)
    st.pools.ik[7].view(-1, 128)[st.pages.icell0(0) + torch.arange(2)] = ik
    st.finish_pass(st.queue_pass(VS.Manifest(seq=1, episode=3, flags=0, blocks=(blk(0, [(0, 0, 5, 0, 0), (-1, 5, 3, 0, 0)], layers=(6, 8)),),
                                             out_rows=(None,))))
    L = VS.byte_layout(1 << 20, depth=2, framed=False)
    n_ks = len(VS.ks_tail_positions([types.SimpleNamespace(req=0, pos0=0, length=5)], VS.G["idx_ratio"])) if st.KS_WIRE else 0
    spec = VS.kv_payload_spec([7], [], 5, 0, 2, gdn_wb=False, n_ks=n_ks)            # THE HOST's layout: 5 rows, 2 keys (+ the open group's ring tail)
    raw = home.t[1024 + L.hc_off(0): 1024 + L.hc_off(0) + VS.spec_bytes(spec)]
    off = 0
    got = {}
    for key, shp, dt in spec:
        nb = VS._nb(shp, dt)
        got[key] = raw[off: off + nb]
        off += nb
    torch.testing.assert_close(got["pf2b_qsa_ck:7"].view(torch.bfloat16).view(2, 128).float(), ik.float(), rtol=1e-2, atol=1e-2)
    assert float((KQ.dequantize_rows(got["swing_k:7"].view(5, 528), 2, 256) - k.float()).norm() / k.float().norm()) <= 1e-2
    assert float((KQ.dequantize_rows(got["swing_v:7"].view(5, 528), 2, 256) - v.float()).norm() / v.float().norm()) <= 2e-2     # V at ITS place (before: K bytes of the scratch rows)
    assert st.stats["kv_out"] == 1


# ---------------------------------------------------------------------------------------------------------------------------------------------
# formhp-pf2b-v100pool-nobackup-1128 (324): what every ARM zeroes is paused / resumed without its content
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_324_exactly_what_every_arm_zeroes_lies_in_the_scratch_allocation(monkeypatch):
    """Z1D84 / Z1D85: v100b "stage: acquire 2338-2421" with "pool_mib=4360", "STOP ... teardown 2015-2212" -- the whole stage pool goes to system
    RAM at the END and comes back at the ARM, and ``_alloc_rewired`` then zeroes its K/V pages, indexer keys and GDN state."""
    import contextlib

    inside, made = [False], []
    real_zeros = torch.zeros

    @contextlib.contextmanager
    def scratch(dev):
        inside[0] = True
        try:
            yield True
        finally:
            inside[0] = False

    def zeros(*a, **k):
        t = real_zeros(*a, **k)
        made.append((id(t), inside[0], t))
        return t

    monkeypatch.setattr(VS, "scratch_alloc", scratch)
    monkeypatch.setattr(VS, "scratch_say", lambda nbytes, dev: made.append(("said", int(nbytes), None)))
    monkeypatch.setattr(VS.torch, "zeros", zeros)
    st, _ops, _, _ = _warm_stage()
    monkeypatch.setattr(VS.torch, "zeros", real_zeros)
    p = st.pools
    zeroed = {id(t) for t in p._zeroed()}
    assert zeroed and p.scratch is True
    in_scratch = {i for i, ins, _t in made if ins is True}
    assert in_scratch == zeroed, "the scratch allocation holds what zero_ zeroes -- and nothing else of the stage"
    keep = [t for d in (p.fp_tap, p.hcraw, p.wraw) for v in d.values() for t in (v.values() if isinstance(v, dict) else [v])]
    assert keep and not any(id(t) in in_scratch for t in keep), "the raw weights and the probe's taps keep their backup"
    assert p.scratch_bytes == sum(t.numel() * t.element_size() for t in p._zeroed())
    assert [m for m in made if m[0] == "said"][0][1] == p.scratch_bytes
    for t in p._zeroed():
        t.fill_(3)
    p.zero_()
    assert all(float(t.abs().sum()) == 0.0 for t in p._zeroed())


def test_324_the_scratch_context_needs_the_open_region_the_switch_and_a_card(monkeypatch):
    import contextlib
    from types import SimpleNamespace

    ev = []

    @contextlib.contextmanager
    def flag():
        ev.append("flag on")
        try:
            yield
        finally:
            ev.append("flag off")

    @contextlib.contextmanager
    def use_pool(pool, device=None):
        ev.append(("pool on", pool, str(device)))
        try:
            yield
        finally:
            ev.append("pool off")

    monkeypatch.setattr(VS.torch.cuda, "MemPool", lambda: "POOL")
    monkeypatch.setattr(VS.torch.cuda, "use_mem_pool", use_pool)
    monkeypatch.setattr(VS, "_SCRATCH", {"ctx": None, "pools": [], "said": False})
    monkeypatch.delenv(VS.SCRATCH_NOBACKUP_ENV, raising=False)
    dev = torch.device("cuda:0")
    with VS.scratch_alloc(dev) as on:                                   # no region open (no boot capture): the allocations of before
        assert on is False
    assert ev == []
    ad = SimpleNamespace(backup_off=flag)
    with VS._scratch_hook(ad):
        with VS.scratch_alloc(dev) as on:
            assert on is True and ev == ["flag on", ("pool on", "POOL", "cuda:0")]
        assert ev[-2:] == ["pool off", "flag off"] and VS._SCRATCH["pools"] == ["POOL"], "the pool stays alive: the tensors' blocks are its"
        with VS.scratch_alloc(torch.device("cpu")) as on:               # a CPU build
            assert on is False
        monkeypatch.setenv(VS.SCRATCH_NOBACKUP_ENV, "0")                # the switch: the whole pool keeps its backup
        with VS.scratch_alloc(dev) as on:
            assert on is False
        monkeypatch.delenv(VS.SCRATCH_NOBACKUP_ENV)
    assert VS._SCRATCH["ctx"] is None, "the hook ends with the capture's region"
    with VS._scratch_hook(SimpleNamespace()):                           # an adapter without backup_off (a stand-in, an older saver)
        with VS.scratch_alloc(dev) as on:
            assert on is False


def test_324_a_flag_that_cannot_be_flipped_is_named_once_and_nothing_stays_entered(monkeypatch):
    import contextlib

    said, ev = [], []

    @contextlib.contextmanager
    def use_pool(pool, device=None):
        ev.append("pool on")
        try:
            yield
        finally:
            ev.append("pool off")

    def bad():
        raise RuntimeError("backup_off outside a saver region")

    monkeypatch.setattr(VS.torch.cuda, "MemPool", lambda: "POOL")
    monkeypatch.setattr(VS.torch.cuda, "use_mem_pool", use_pool)
    monkeypatch.setattr(VS, "_SCRATCH", {"ctx": bad, "pools": [], "said": False})
    monkeypatch.setattr(VS, "log", said.append)
    monkeypatch.delenv(VS.SCRATCH_NOBACKUP_ENV, raising=False)
    for _ in range(2):
        with VS.scratch_alloc(torch.device("cuda:0")) as on:
            assert on is False
    assert ev == [] and VS._SCRATCH["pools"] == [] and len(said) == 1 and "SCRATCH-NOBACKUP not used (RuntimeError: backup_off outside a saver region)" in said[0]


def test_324_the_adapter_flips_the_savers_flag_inside_a_region_and_puts_it_back(monkeypatch):
    from types import SimpleNamespace
    from flliper.srt.utils import torch_memory_saver_adapter as TA

    st = {"region": True, "backup": True, "log": []}
    cd = SimpleNamespace(tms_get_interesting_region=lambda: st["region"], tms_get_enable_cpu_backup=lambda: st["backup"],
                         tms_set_enable_cpu_backup=lambda v: (st.__setitem__("backup", bool(v)), st["log"].append(bool(v))))
    saver = SimpleNamespace(_ensure_initialized=lambda: None, _impl=SimpleNamespace(_binary_wrapper=SimpleNamespace(cdll=cd)))
    monkeypatch.setattr(TA, "_memory_saver", saver, raising=False)
    ad = object.__new__(TA._TorchMemorySaverAdapterReal)
    with ad.backup_off():
        assert st["backup"] is False
    assert st["backup"] is True and st["log"] == [False, True]
    st["region"] = False
    with pytest.raises(RuntimeError, match="outside a saver region"):
        with ad.backup_off():
            pass
