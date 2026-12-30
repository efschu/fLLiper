# SPDX-License-Identifier: Apache-2.0
"""formhp-xid31-1112, round 2 (review BLOCK on 686f5138eb): the readers of the V100 arena window.

Mechanism (review, read from the code): a FREE slot of the arena stands on a sink page; ``kv_vmm_backing.commit_span`` un-sinks it (unmap of the replacement page, then map of the real
one) while the swap thread lands an expert there. A kernel that reads the slot in that window faults (Xid 31 FAULT_PDE READ). The readers that did were the WHOLE-window ones:
the prefill pieces' ``nvfp4_expand_raw_scales_sm70_out`` over all 512 sub-slots (every pass, every layer), the grouped form's ``_expand_layer`` over all ``cap`` slots (decode graphs too),
and check (c)'s fallback that handed the op the layer's 512-row view.

Pinned here (CPU only): (1) check (c) copies its 4 sub-slots into a PRIVATE 512-row source and never hands the op the arena's window; (2) the occupied-only expansion kernel
(Triton, run under the interpreter) writes exactly the rows of occupied slots, bit-equal to ``fp16(code x global)``, and leaves every other row untouched (its loads are masked by the same
predicate, so a free slot's memory is not read); (3) the occupancy comes from the very ``g2l`` row the pass routes with (static shapes, no sync); (4) a CENSUS of every
``nvfp4_expand_raw_scales_sm70_out`` call site: the only ones left are the named fallback of ``expand_window`` (switch ``FLLIPER_FORMHP_V100_EXPAND_OCC=0``), the BOOT-time
``_check_layer`` (before any swap thread exists) and the two check-(c) calls on the private source; (5) the prefill pieces and the grouped ``_expand_layer`` go through the occupied-only path.
Decommits (COMMIT's outgoing experts, end_job's failed slots) are covered by the same invariant: a slot leaves ``g2l`` first (stream order), is released only behind a fence."""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=40, suite="base-a-test-cpu")

import ast
import json
import os
import subprocess
import sys
import textwrap
import threading
import types

import pytest
import torch

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt.layers.moe import formhp_arena_1cat as A  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_experts as X  # noqa: E402

MOE = os.path.dirname(os.path.abspath(A.__file__))
NSH = int(X.NSH)


def _codes(shape, seed):
    g = torch.Generator().manual_seed(seed)
    e = torch.randint(1, 15, shape, generator=g)             # exponent 1..14: no zero / subnormal / NaN code
    m = torch.randint(0, 8, shape, generator=g)
    return ((e << 3) | m).to(torch.uint8)


class FakeOps:
    """The 1Cat op as the check sees it: 512 rows or 'the op refused 4'; out = fp16(code x global) row by row (what check (c) proves the op is)."""

    def __init__(self, gate):
        self.gate = gate
        self.srcs = []

    def nvfp4_expand_raw_scales_sm70_out(self, out, c, g, interleaved, fast):
        if c.shape[0] != 512 or out.shape[0] != 512:
            raise RuntimeError("scale shape mismatch")
        self.srcs.append((c, g))
        if c.shape[1] == 160:
            gcol = torch.where(self.gate[None, :], g[:, 0:1], g[:, 1:2])
            r = c.view(torch.float8_e4m3fn).float() * gcol[:, None, :]
        else:
            r = c.view(torch.float8_e4m3fn).float() * g[:, :, None]
        if fast:
            r = r * 16384.0
        out.copy_(r.half())


def _window():
    gate = torch.arange(320) < 80
    win = dict(c13=_codes((512, 160, 320), 1), c2=_codes((512, 10, 2560), 2),
               g13=torch.rand(512, 2) + 0.5, g2=torch.rand(512, 1) + 0.5)
    return gate, win


def _ingest(win, gate, ops):
    ing = object.__new__(A.V100Ingest)
    ing.X = X
    ing.x = types.SimpleNamespace(view=lambda L: win, gcol_gate=gate, interleaved=False, layers=[0])
    ing.ops = ops
    ing.dev = "cpu"
    ing._gl_bad = torch.tensor(False)
    ing._ws_src = None
    ing._ws_src_lock = threading.Lock()
    return ing


def _prep(win, gate, l):
    a, b = l * NSH, (l + 1) * NSH
    c13, c2, g13, g2 = win["c13"][a:b], win["c2"][a:b], win["g13"][a:b], win["g2"][a:b]
    gcol = torch.where(gate[None, :], g13[:, 0:1], g13[:, 1:2])
    return ((c13.view(torch.float8_e4m3fn).float() * gcol[:, None, :]).half(), (c2.view(torch.float8_e4m3fn).float() * g2[:, :, None]).half())


# ---------------------------------------------------------------------------------------------------------------- (1) check (c): private source
def test_check_workspace_makes_a_zero_private_512_source_when_the_op_refuses_4():
    gate, win = _window()
    ing = _ingest(win, gate, FakeOps(gate))
    ws13, ws2, why = ing._check_workspace()
    assert ws13.shape[0] == 512 and "op refused 4" in why
    s13, sg13, s2, sg2 = ing._ws_src
    assert s13.shape == (512, 160, 320) and s13.dtype == torch.uint8 and not s13.any()
    assert sg13.shape == (512, 2) and s2.shape == (512, 10, 2560) and sg2.shape == (512, 1)


def test_check_slot_never_hands_the_op_the_arena_window():
    gate, win = _window()
    ops = FakeOps(gate)
    ing = _ingest(win, gate, ops)
    ing._ws = ing._check_workspace()
    l = 5
    p13, p2 = _prep(win, gate, l)
    flags = ing._check_slot(0, l, p13, p2)
    assert not bool(flags.any()), flags                          # the check still passes (bit-equal)
    lo, hi = win["c13"].data_ptr(), win["c13"].data_ptr() + win["c13"].numel()
    lo2, hi2 = win["c2"].data_ptr(), win["c2"].data_ptr() + win["c2"].numel()
    assert len(ops.srcs) == 4                                    # 2 forms x (fast False / True)
    for c, g in ops.srcs:
        assert not (lo <= c.data_ptr() < hi) and not (lo2 <= c.data_ptr() < hi2)    # a private source, outside the arena
        assert g.data_ptr() not in (win["g13"].data_ptr(), win["g2"].data_ptr())
        assert not c[NSH:].any()                                 # rows 4.. of the source are the zero fill: no other slot's bytes went in


def test_check_slot_still_catches_a_wrong_expansion():
    gate, win = _window()
    ops = FakeOps(gate)
    ing = _ingest(win, gate, ops)
    ing._ws = ing._check_workspace()
    p13, p2 = _prep(win, gate, 3)
    p13 = p13.clone()
    p13[0, 0, 0] += 1.0                                          # prepare's scales disagree with the stored codes
    flags = ing._check_slot(0, 3, p13, p2)
    assert bool(flags[1])                                        # mis_prep


def test_the_op_that_takes_4_rows_reads_the_slot_only():
    gate, win = _window()
    ops = FakeOps(gate)
    ops_ok = types.SimpleNamespace(nvfp4_expand_raw_scales_sm70_out=lambda out, c, g, i, f: out.copy_(
        (c.view(torch.float8_e4m3fn).float() * (torch.where(gate[None, :], g[:, 0:1], g[:, 1:2])[:, None, :] if c.shape[1] == 160 else g[:, :, None])
         * (16384.0 if f else 1.0)).half()))
    ing = _ingest(win, gate, ops_ok)
    ing._ws = (torch.empty(NSH, 160, 320, dtype=torch.float16), torch.empty(NSH, 10, 2560, dtype=torch.float16), "private 4 sub-slots")
    p13, p2 = _prep(win, gate, 7)
    assert not bool(ing._check_slot(0, 7, p13, p2).any())


# ---------------------------------------------------------------------------------------------------------------- (2) the kernel (Triton interpreter)
KERNEL_SNIPPET = textwrap.dedent("""
    import json, os, sys
    os.environ["TRITON_INTERPRET"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    from flliper.srt.layers.moe import formhp_v100_experts as X
    R, NS, P, GS, B = 8, 4, 48, 2, 16
    g = torch.Generator().manual_seed(5)
    codes = (((torch.randint(1, 15, (R, P), generator=g)) << 3) | torch.randint(0, 8, (R, P), generator=g)).to(torch.uint8)
    glob = torch.rand(R, GS, generator=g) + 0.5
    sel = torch.randint(0, GS, (P,), generator=g).to(torch.int32)
    lut = torch.arange(256, dtype=torch.int32).to(torch.uint8).view(torch.float8_e4m3fn).float()
    occ = torch.tensor([1, 0, 0], dtype=torch.int32)            # R / NS = 2 slots + a dump entry: slot 0 (rows 0-3) occupied, slot 1 (rows 4-7) free
    sentinel = torch.full((R, P), 7.0, dtype=torch.float16)
    out = sentinel.clone()
    X._v100_expand_codes_occ[(R, (P + B - 1) // B)](codes, glob, sel, lut, occ, out, P, GS=GS, NS=NS, B=B)
    ref = (lut[codes.long()] * glob.gather(1, sel[None, :].expand(R, P).long())).half()
    same_occ = bool(torch.equal(out[:4], ref[:4]))
    rest_untouched = bool(torch.equal(out[4:], sentinel[4:]))
    print("RESULT " + json.dumps(dict(same_occ=same_occ, rest_untouched=rest_untouched)))
""")


def test_occupied_only_expansion_kernel_is_bit_equal_and_skips_free_slots():
    r = subprocess.run([sys.executable, "-c", KERNEL_SNIPPET], capture_output=True, text=True, timeout=240, cwd=os.getcwd())
    line = [l for l in r.stdout.splitlines() if l.startswith("RESULT ")]
    assert line, (r.stdout[-800:], r.stderr[-1500:])
    res = json.loads(line[-1][7:])
    assert res["same_occ"], "the occupied rows must equal fp16(lut[code] x global)"
    assert res["rest_untouched"], "a free slot's rows must stay exactly as they were: no store (and, by the same mask, no load)"


def test_every_load_of_the_kernel_is_masked_by_the_occupancy_predicate():
    src = open(X.__file__, encoding="utf-8").read()
    start = src.index("def _v100_expand_codes_occ")
    body = src[start:src.index("EXPAND_B = 1024", start)]
    assert "live = tl.load(occ + e // NS) != 0" in body and "m = (pb < P) & live" in body
    loads = [l for l in body.splitlines() if "tl.load(" in l and "live =" not in l]
    assert len(loads) == 4 and all("mask=m" in l for l in loads)
    assert "tl.store(out + e * P + pb, (v * g).to(tl.float16), mask=m)" in body


# ---------------------------------------------------------------------------------------------------------------- (3) occupancy
def test_occupancy_follows_the_g2l_row_with_static_shapes():
    occ = torch.zeros(129, dtype=torch.int32)
    g2l = torch.full((256,), -1, dtype=torch.int32)
    g2l[torch.tensor([3, 9, 200])] = torch.tensor([0, 5, 127], dtype=torch.int32)
    g2l[17] = 999                                                # corrupt / out of range: goes to the dump, never raises, never marks a slot
    X.occupancy_into(occ, g2l)
    assert [int(i) for i in torch.nonzero(occ[:128]).flatten()] == [0, 5, 127]
    again = X.occupancy_into(occ, torch.full((256,), -1, dtype=torch.int32))
    assert not again[:128].any()                                 # cleared by the next pass (no stale occupancy)


# ---------------------------------------------------------------------------------------------------------------- (4)/(5) call sites
class Rec:
    """Stands in for the Triton kernel: records the launch."""

    def __init__(self):
        self.calls = []

    def __getitem__(self, grid):
        def run(*a, **k):
            self.calls.append((grid, a, k))
        return run


def test_prefill_expansion_goes_through_the_occupied_only_path(monkeypatch):
    rec = Rec()
    monkeypatch.setattr(X, "_v100_expand_codes_occ", rec)
    ex = object.__new__(X.V100Experts)
    ex.ops = types.SimpleNamespace(nvfp4_expand_raw_scales_sm70_out=lambda *a: pytest.fail("the whole-window op ran"))
    ex.interleaved = False
    ex.ws13, ex.ws2 = object(), object()
    ex.ex_occ = torch.zeros(NSH * 0 + 129, dtype=torch.int32)
    ex.ex_sel13, ex.ex_sel2, ex.ex_lut = object(), object(), object()
    g2l = torch.full((256,), -1, dtype=torch.int32)
    g2l[11] = 2
    g2l[12] = 3
    v = dict(c13="c13", g13="g13", c2="c2", g2="g2")
    ex.expand_window(v, g2l)
    assert len(rec.calls) == 2
    assert [int(i) for i in torch.nonzero(ex.ex_occ[:128]).flatten()] == [2, 3]
    (grid13, a13, k13), (grid2, a2, k2) = rec.calls
    assert grid13[0] == 512 and grid2[0] == 512 and k13["NS"] == NSH and k13["GS"] == 2 and k2["GS"] == 1
    assert a13[0] == "c13" and a13[1] == "g13" and a2[0] == "c2" and a2[1] == "g2"


def test_the_switch_off_is_the_named_whole_window_fallback(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_V100_EXPAND_OCC", "0")
    calls = []
    ex = object.__new__(X.V100Experts)
    ex.ops = types.SimpleNamespace(nvfp4_expand_raw_scales_sm70_out=lambda out, c, g, i, f: calls.append((out, c, g, i, f)))
    ex.interleaved = True
    ex.ws13, ex.ws2 = "w13", "w2"
    monkeypatch.setattr(X, "_v100_expand_codes_occ", Rec())
    ex.expand_window(dict(c13="c13", g13="g13", c2="c2", g2="g2"), torch.full((4,), -1, dtype=torch.int32))
    assert calls == [("w13", "c13", "g13", True, False), ("w2", "c2", "g2", False, False)]


def test_grouped_layer_expansion_reads_only_published_slots(monkeypatch):
    rec = Rec()
    monkeypatch.setattr(X, "_v100_expand_codes_occ", rec)
    gx = object.__new__(X.V100ExpertsGrouped)
    gx.layers = [4, 9]
    gx.li = {4: 0, 9: 1}
    gx.off = {4: 0, 9: 6}
    gx.cap = {4: 6, 9: 6}
    gx.ex_occ = torch.zeros(7, dtype=torch.int32)
    gx.g2l = torch.full((2, 16), -1, dtype=torch.int32)
    gx.g2l[1, 3] = 1
    gx.g2l[1, 8] = 4
    gx.c13 = torch.zeros(12, 4, dtype=torch.uint8)
    gx.c2 = torch.zeros(12, 4, dtype=torch.uint8)
    gx.g13 = torch.zeros(12, 2)
    gx.g2 = torch.zeros(12, 1)
    gx.sel13 = gx.sel2 = gx.lut = gx.ws13 = gx.ws2 = None
    gx.P13 = gx.P2 = 4
    gx._expand_layer(9)
    assert [int(i) for i in torch.nonzero(gx.ex_occ[:6]).flatten()] == [1, 4]
    (grid, args, kw), _ = rec.calls
    assert grid[0] == 6 and kw["NS"] == 1 and args[0].data_ptr() == gx.c13[6:12].data_ptr()


def _calls_by_function(path):
    tree = ast.parse(open(path, encoding="utf-8").read())
    out = []

    def walk(node, fn):
        for ch in ast.iter_child_nodes(node):
            f = ch.name if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef)) else fn
            if isinstance(ch, ast.Call) and getattr(ch.func, "attr", "") == "nvfp4_expand_raw_scales_sm70_out":
                out.append(fn)
            walk(ch, f)

    walk(tree, "<module>")
    return sorted(out)


def test_census_of_the_whole_window_readers():
    """Every remaining call of the opaque 512-row op, by enclosing function. A new one must be argued (a runtime reader of the arena window is the crash class)."""
    exp = _calls_by_function(os.path.join(MOE, "formhp_v100_experts.py"))
    # expand_window: the named fallback (x2); _check_layer: BOOT only (the layers load before the swap thread exists), x4 (fast False/True, w13 + w2)
    assert exp == sorted(["expand_window"] * 2 + ["_check_layer"] * 2), exp
    ing = _calls_by_function(os.path.join(MOE, "formhp_arena_1cat.py"))
    # _check_workspace: init-time probe of layer 0's first 4 slots; _check_slot: the private source; _block_check (formhp-z2r5-1116, argued): the SAME op over the SAME private 512-row source
    # (the block's rows are gathered from the stored arena sub-slots into it with index_select, ``out=`` the private source): never the arena's own window
    assert ing == sorted(["_check_workspace"] * 2 + ["_check_slot"] * 2 + ["_block_check"] * 2), ing


def test_prefill_pieces_use_expand_window_and_no_other_reader():
    src = open(X.__file__, encoding="utf-8").read()
    assert src.count("self.expand_window(v, g2l)") == 1                      # _prefill
    assert src.count("self.expand_window(v, g2l[self.li[layer]])") == 1      # prefill_into (the g2l the pass routes with)
    a = open(os.path.join(MOE, "formhp_arena_1cat.py"), encoding="utf-8").read()
    i = a.index("def _check_slot")
    body = a[i:a.index("# ----", i)]
    assert 'v["c13"], v["g13"], v["c2"], v["g2"]' not in body and "src = (s13, sg13, s2, sg2)" in body


# ---------------------------------------------------------------------------------------------------------------- unsink while a reader runs
def test_no_reader_touches_a_granule_while_it_is_unsunk_but_the_whole_window_reader_does():
    """The invariant itself, on the real arena over the fake driver: while the swap thread lands an expert (the granules of the new slot are UNMAPPED between the un-sink and the
    map), the read set of the occupied-only expansion never meets them; the read set of the old whole-window expansion (every slot) does -- the mutant."""
    from unittest import mock

    import flliper.srt.mem_cache.kv_vmm_backing as backing
    from flliper.srt.layers.moe import formhp_arena_vmm as VM

    from test_formhp_arena_ledger_1110 import SLOT, _fields
    from v100lend_fakes import G, FakeDriver, _fake_torch

    drv = FakeDriver()
    with mock.patch.multiple(backing, _driver=lambda: drv, torch=_fake_torch()):
        vf, _ = _fields(drv)
        rows = {"w13": (vf.va("w13"), SLOT, 40)}
        for s_ in (0, 1):
            VM.claim_slot(vf, rows, s_, layer=1)                    # slots 0 and 1 stand (published)
        base = vf.base + vf.offsets["w13"]

        def granules(slot):
            return {base + c * G for c in range(slot * SLOT // G, -(-(slot + 1) * SLOT // G))}

        window = set()
        real = vf.arena._unsink

        def hooked(off, lo, hi):
            out = real(off, lo, hi)
            window.update(va for va in range(base, base + 40 * SLOT, G) if drv.mapped(va) is None)   # the granules with NO mapping right now
            return out

        vf.arena._unsink = hooked
        VM.claim_slot(vf, rows, 3, layer=1)                         # slot 3 lands: its own granules are the open window
    assert window, "the un-sink must have opened a window"
    g2l = torch.full((256,), -1, dtype=torch.int32)
    g2l[10], g2l[20] = 0, 1                                         # the published experts: slots 0 and 1
    occ = X.occupancy_into(torch.zeros(41, dtype=torch.int32), g2l)
    occupied_reads = set().union(*[granules(int(s_)) for s_ in torch.nonzero(occ[:40]).flatten()])
    whole_window_reads = set().union(*[granules(s_) for s_ in range(40)])
    assert not (occupied_reads & window), "an occupied-only reader never meets an unsunk granule"
    assert whole_window_reads & window, "the old whole-window reader did (mutant: it would fault here)"


# ---------------------------------------------------------------------------------------------------------------- boot comparison (condition 2) + booked bytes (condition 1)
def _boot_experts(gate, win, expand_wrong=False):
    ops = FakeOps(gate)
    ex = object.__new__(X.V100Experts)
    ex.ops, ex.interleaved, ex.gcol_gate = ops, False, gate
    ex.experts, ex.li = {0: [3]}, {0: 0}
    ex.g2l = torch.full((1, 256), -1, dtype=torch.int32)
    ex.g2l[0, 3] = 0                                               # one expert on slot 0 = rows 0..3
    ex.ws13 = torch.zeros(512, 160, 320, dtype=torch.float16)
    ex.ws2 = torch.zeros(512, 10, 2560, dtype=torch.float16)
    ex.view = lambda L: win
    lines = []
    ex.log = lines.append

    def fake_expand_window(v, g2l_row):
        # stands for the kernel (its own test runs it under the interpreter): the reference arithmetic on the OCCUPIED rows only
        occ = X.occupancy_into(torch.zeros(129, dtype=torch.int32), g2l_row)
        for r in range(512):
            if int(occ[r // NSH]):
                gcol = torch.where(gate, v["g13"][r, 0], v["g13"][r, 1])
                ex.ws13[r] = (v["c13"][r].view(torch.float8_e4m3fn).float() * gcol[None, :]).half() + (1.0 if expand_wrong else 0.0)
                ex.ws2[r] = (v["c2"][r].view(torch.float8_e4m3fn).float() * v["g2"][r, 0]).half()

    ex.expand_window = fake_expand_window
    return ex, lines


def test_check_layer_compares_the_kernel_with_the_op_on_the_occupied_rows_and_names_the_effect():
    gate, win = _window()
    ex, lines = _boot_experts(gate, win)
    p13, p2 = _prep(win, gate, 0)
    rep = ex._check_layer(0, p13, p2)
    assert rep["prefill_expand_bitequal"] and rep["codes_ok"]
    fx = [l for l in lines if "FEATURE-EFFECT name=v100-expand-occ" in l]
    assert len(fx) == 1 and "bit_diff_rows value=0" in fx[0] and "rows=4" in fx[0]


def test_check_layer_refuses_a_kernel_that_differs_from_the_op():
    gate, win = _window()
    ex, _lines = _boot_experts(gate, win, expand_wrong=True)
    p13, p2 = _prep(win, gate, 0)
    with pytest.raises(X.V100ExpertsError, match="occupied-only expansion kernel differs"):
        ex._check_layer(0, p13, p2)


def test_the_xid_fix_allocations_are_booked_by_name_in_the_post_init_seed():
    assert X.POST_INIT_CHECK_SRC_BYTES == 512 * (160 * 320 + 10 * 2560) + 512 * 2 * 4 + 512 * 1 * 4 == 39_327_744      # the private check source: 37.5 MiB
    assert X.POST_INIT_EXPAND_TABLES_BYTES == (512 // 4 + 1) * 4 + (160 * 320 + 10 * 2560) * 4 + 256 * 4
    # the measured seed stays the 6-boot calibration; the new bytes are the plan's OWN item (the decode_grouped pattern) and sit in its total
    assert X.POST_INIT_EST_BYTES == X.POST_INIT_LAZY_MODULES_BYTES + X.POST_INIT_ALLOC_OVER_PLAN_BYTES + X.POST_INIT_AFTER_LOAD_BYTES
    assert X.POST_INIT_XID_NAMED_BYTES == X.POST_INIT_CHECK_SRC_BYTES + X.POST_INIT_EXPAND_TABLES_BYTES
    # the numbers are the real tensors: the source made by _check_workspace and the tables made by _alloc_prefill
    gate, win = _window()
    ing = _ingest(win, gate, FakeOps(gate))
    ing._check_workspace()
    assert sum(t.numel() * t.element_size() for t in ing._ws_src) == X.POST_INIT_CHECK_SRC_BYTES
    ex = object.__new__(X.V100Experts)
    ex.dev, ex.interleaved, ex.slab, ex.pf_graph, ex.gcol_gate = torch.device("cpu"), False, 16, False, gate
    ex._alloc_prefill()
    assert sum(t.numel() * t.element_size() for t in (ex.ex_occ, ex.ex_sel13, ex.ex_sel2, ex.ex_lut)) == X.POST_INIT_EXPAND_TABLES_BYTES


# ---------------------------------------------------------------------------------------------------------------------------------------------
# review A1 (12.11.): one occupancy per layer and pass, not two
# ---------------------------------------------------------------------------------------------------------------------------------------------
class _Launch:
    """A Triton-kernel stand-in: ``kernel[grid](...)`` does nothing (the occupancy bookkeeping is what is under test)."""

    def __getitem__(self, grid):
        return lambda *a, **k: None


def _occ_world(monkeypatch, on: bool = True):
    calls = []
    monkeypatch.setattr(X, "occupancy_into", lambda occ, row: calls.append(int(row.data_ptr())) or occ)
    monkeypatch.setattr(X, "_v100_expand_codes_occ", _Launch())
    monkeypatch.setenv("FLLIPER_FORMHP_V100_EXPAND_OCC", "1" if on else "0")
    applied = []
    pm = types.SimpleNamespace(apply=lambda ptrs, occ: applied.append(ptrs) or ptrs)
    ops = types.SimpleNamespace(nvfp4_expand_raw_scales_sm70_out=lambda *a, **k: None)
    me = types.SimpleNamespace(ex_occ=torch.zeros(513, dtype=torch.int32), ex_sel13=None, ex_sel2=None, ex_lut=None, ws13=None, ws2=None, pmask=pm, ptrs={0: "P0", 1: "P1"}, ops=ops,
                               interleaved=False)
    v = {"c13": None, "g13": None, "c2": None, "g2": None}
    return me, v, calls, applied


def test_the_prefill_pass_computes_the_occupancy_once_per_layer_and_the_pointer_mask_takes_it(monkeypatch):
    me, v, calls, applied = _occ_world(monkeypatch)
    row = torch.zeros(256, dtype=torch.int32)
    X.V100Experts.expand_window(me, v, row)
    X.V100Experts._pass_ptrs(me, 0, row)
    assert len(calls) == 1 and applied == ["P0"], calls                      # ONE occupancy; the mask used it
    X.V100Experts.expand_window(me, v, row)
    X.V100Experts._pass_ptrs(me, 1, row)
    assert len(calls) == 2 and applied == ["P0", "P1"]                        # the next layer: one more, again shared
    X.V100Experts._pass_ptrs(me, 1, row)                                       # a mask WITHOUT an expansion before it (the marker was consumed) computes its own
    assert len(calls) == 3


def test_with_the_expansion_switch_off_the_pointer_mask_computes_its_own_occupancy(monkeypatch):
    me, v, calls, applied = _occ_world(monkeypatch, on=False)
    row = torch.zeros(256, dtype=torch.int32)
    X.V100Experts.expand_window(me, v, row)
    X.V100Experts._pass_ptrs(me, 0, row)
    assert len(calls) == 1 and applied == ["P0"]                                # the whole-window op computes none: the mask computes the (only) occupancy


def test_mutant_the_pointer_mask_recomputes_the_occupancy_is_red(monkeypatch):
    me, v, calls, applied = _occ_world(monkeypatch)
    row = torch.zeros(256, dtype=torch.int32)
    orig = X.V100Experts._pass_ptrs

    def broken(self, layer, g2l_row):
        self._occ_of = None                                                      # the old behaviour: always compute
        return orig(self, layer, g2l_row)

    X.V100Experts.expand_window(me, v, row)
    broken(me, 0, row)
    with pytest.raises(AssertionError):
        assert len(calls) == 1


def test_the_grouped_form_shares_the_occupancy_between_expansion_and_pointer_mask(monkeypatch):
    calls = []
    monkeypatch.setattr(X, "occupancy_into", lambda occ, row: calls.append(1) or occ)
    monkeypatch.setattr(X, "_v100_expand_codes_occ", _Launch())
    monkeypatch.setenv("FLLIPER_FORMHP_V100_EXPAND_OCC", "1")
    pm = types.SimpleNamespace(apply=lambda ptrs, occ: ptrs)
    me = types.SimpleNamespace(cap={0: 4}, off={0: 0}, li={0: 0}, g2l=torch.zeros((1, 8), dtype=torch.int32), ex_occ=torch.zeros(9, dtype=torch.int32), c13=torch.zeros(8, 1),
                               g13=torch.zeros(8, 1), c2=torch.zeros(8, 1), g2=torch.zeros(8, 1), sel13=None, sel2=None, lut=None, ws13=None, ws2=None, P13=1, P2=1, pmask=pm,
                               ptrs={0: "P0"})
    X.V100ExpertsGrouped._expand_layer(me, 0)
    assert X.V100ExpertsGrouped._pass_ptrs(me, 0) == "P0"
    assert len(calls) == 1, calls
