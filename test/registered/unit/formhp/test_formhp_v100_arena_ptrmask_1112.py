# SPDX-License-Identifier: Apache-2.0
"""formhp-v100arena-1112 (Auflagen B, H1, H2, H3, H6 on the Xid-31 fix ac7c25370d): the arena's remaining readers and its bookkeeping. CPU only.

(B) The 1Cat grouped GEMMs run over ALL 512 groups with a pointer table per layer that names every sub-slot of the arena window. A GEMM that touched an EMPTY group would read a
    FREE (possibly unmapped) slot -- the Xid 31 class. Pinned: the table a pass hands to the GEMM is masked by occupancy (an unoccupied group's pointer = the always-mapped dummy
    sub-slot, every other word and every occupied pointer unchanged); the kernel (Triton interpreter) equals the reference; the layout is RECOGNISED at boot and refused by name
    when it is another; the booked bytes (plan item ``ptr_dummy``) are the real tensors; the grouped form is masked the same way.
(H1) check (c) gives its source lock back when a copy raises.
(H2) the grouped form's occupied-only expansion is compared with the plain kernel at boot (bit for bit, named effect line, refusal by name).
(H3) a rollback / discard of the arena resyncs the prefill mirror view (g2l_pf) of the peer, so it never names a freed slot.
(H6) the V100-VRAM-BILL line says where the Xid fix's named bytes are (the plan's core, not the post-init).
Mutants (each a real change that the named tests must catch): table without mask, lock before the try, missing resync.
"""
from __future__ import annotations

import inspect
import json
import os
import subprocess
import sys
import textwrap
import threading
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flliper.srt.layers.moe import formhp_arena_1cat as A  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_experts as X  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_peer as P  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

NSH = int(X.NSH)
SUB = 16                      # bytes of one stand-in sub-slot (the real ones are 409 600 / 204 800 B): the table only carries addresses


def mutant(module, old: str, new: str, name: str):
    """A REAL source mutation of a module, loaded as a private copy."""
    src = inspect.getsource(module)
    assert src.count(old) == 1, f"mutation anchor not unique ({src.count(old)}x): {old!r}"
    m = types.ModuleType(name)
    m.__file__ = module.__file__
    m.__package__ = module.__package__
    sys.modules[name] = m
    exec(compile(src.replace(old, new), module.__file__, "exec"), m.__dict__)
    return m


def caught(check, *args, **kw) -> bool:
    try:
        check(*args, **kw)
    except Exception:  # noqa: BLE001 -- AssertionError and every error a mutation provokes
        return True
    return False


# ---------------------------------------------------------------------------------------------------------------- stand-ins
def ref_mask(base: torch.Tensor, occ: torch.Tensor, ns: int, step: int, dummy: int) -> torch.Tensor:
    """The semantics of ``_v100_mask_ptrs`` in plain torch (the kernel itself is run against this under the Triton interpreter below)."""
    live = base.clone()
    for w in range(0, base.numel(), step):
        if int(occ[(w // step) // ns]) == 0:
            live[w] = dummy
    return live


class TorchMaskKernel:
    """Stands for ``X._v100_mask_ptrs`` in the end-to-end tests (``__getitem__(grid)`` -> launch)."""

    def __getitem__(self, grid):
        def run(base, live, occ, dummy, W, STEP, NS, B):
            live.copy_(ref_mask(base, occ, NS, STEP, int(dummy[0])))
        return run


class IdentityMaskKernel:
    """MUTANT: copies the table, masks nothing."""

    def __getitem__(self, grid):
        def run(base, live, occ, dummy, W, STEP, NS, B):
            live.copy_(base)
        return run


class FakeOps:
    """1Cat's ops as far as the pointer table is concerned: ``awq_moe_build_strided_ptrs`` builds {ptr, stride} entries (2 int64 words) the way TurboMind's StridedPtr table is laid out
    (entry g = window base + g * stride); the grouped GEMMs scan the table they are handed -- EVERY group, as the real op's ``dense_ids = arange`` does -- and book each pointer that is
    neither an occupied group's own address nor the dummy."""

    def __init__(self, ngroups: int = 512, ns: int = NSH):
        self.ngroups, self.ns = ngroups, ns
        self.occupied: set = set()
        self.dummies: tuple = (0, 0)
        self.bases: tuple = (0, 0)
        self.violations: list = []
        self.scans = 0

    def awq_moe_build_strided_ptrs(self, w, s, k_ld, q_ld, n):
        def table(t, ld):
            words = torch.zeros(n * 2, dtype=torch.int64)
            for g in range(n):
                words[2 * g] = t.data_ptr() + g * t.stride(0) * t.element_size()
                words[2 * g + 1] = ld
            return words
        return table(w, k_ld), table(s, q_ld)

    def _scan(self, which: int, table: torch.Tensor):
        self.scans += 1
        words = table.view(torch.int64).reshape(-1)
        for g in range(self.ngroups):
            ptr = int(words[2 * g])
            if ptr == self.dummies[which]:
                continue
            if ptr == self.bases[which] + g * SUB and (g // self.ns) in self.occupied:
                continue
            self.violations.append((which, g, ptr))

    def nvfp4_expand_raw_scales_sm70_out(self, *a, **k):
        pass

    def nvfp4_moe_indexed_dense_stage_sm70_out(self, gu, x, rows_idx, offs, dense_ids, p0, p1, ne, k, n, gs):
        self._scan(0, p0)

    def nvfp4_moe_dense_stage_sm70_out(self, y, inter, offs, dense_ids, p0, p1, ne, k, n, gs):
        self._scan(1, p0)


class Rec:
    def __init__(self):
        self.calls = []

    def __getitem__(self, grid):
        def run(*a, **k):
            self.calls.append((grid, a, k))
        return run


@pytest.fixture
def cpu_kernels(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_V100_EXPAND_OCC", "0")        # the pass tests do not look at the scale expansion (FakeOps' op is a no-op)
    monkeypatch.setattr(X, "_v100_swiglu_bounded", Rec())
    monkeypatch.setattr(X, "_unpermute", lambda y, ws, inv, offs64, kk, out: out.zero_())
    monkeypatch.setattr(X, "_v100_mask_ptrs", TorchMaskKernel())
    return X


def make_experts(held=(3, 9, 17), mask=True):
    ops = FakeOps()
    x = object.__new__(X.V100Experts)
    x.dev, x.ops, x.interleaved, x.slab, x.pf_graph = torch.device("cpu"), ops, False, 16, True
    x.layers, x.experts, x.li = [0], {0: list(held)}, {0: 0}
    x.g2l = torch.full((1, 512), -1, dtype=torch.int32)
    x.g2l[0, torch.tensor(list(held))] = torch.arange(len(held), dtype=torch.int32)
    x.w13 = torch.zeros(512, 4, dtype=torch.int32)             # one sub-slot = 16 B
    x.w2 = torch.zeros(512, 4, dtype=torch.int32)
    x.ws13, x.ws2 = torch.zeros(512, 4, dtype=torch.float16), torch.zeros(512, 4, dtype=torch.float16)
    v = dict(w13=x.w13, w2=x.w2, c13=None, g13=None, c2=None, g2=None)
    x.view = lambda L: v
    x.dense_ids = torch.arange(512, dtype=torch.int32)
    x.ptrs = {0: (ops.awq_moe_build_strided_ptrs(x.w13, x.ws13, SUB, 4, 512), ops.awq_moe_build_strided_ptrs(x.w2, x.ws2, SUB, 4, 512))}
    x._alloc_prefill()
    x.pmask = None
    if mask:
        x.pmask = X.ArenaPtrMask("cpu", groups=512, ns=NSH, w13_bytes=SUB, w2_bytes=SUB)
        x.pmask.booked += 1 << 16                                  # the stand-in dummies are 16 B, the real tables are what ``ptr_mask_bytes`` books (tested on its own)
        x.pmask.bind_layer(0, x.ptrs[0], ((x.w13.data_ptr(), SUB), (x.w2.data_ptr(), SUB)), groups=512)
        ops.dummies = tuple(int(a) for a in x.pmask.addr.tolist())
    ops.bases = (x.w13.data_ptr(), x.w2.data_ptr())
    return x, ops


def set_occupied(x, ops, slots):
    x.g2l[0].fill_(-1)
    for i, s in enumerate(slots):
        x.g2l[0, 100 + i] = s
    ops.occupied = set(int(s) for s in slots)


def run_passes(x, ops, T=5):
    gen = torch.Generator().manual_seed(7)
    h = torch.randn(T, X.H, generator=gen).bfloat16()
    ids = torch.randint(0, 256, (T, X.K), generator=gen).int()
    w = torch.rand(T, X.K, generator=gen) + 0.1
    x._prefill(0, h, ids, w)
    B = 16
    x.pf_h.zero_(), x.pf_ids.zero_(), x.pf_w.zero_()
    x.pf_h[:T], x.pf_ids[:T], x.pf_w[:T] = h, ids, w
    x.pf_n.fill_(T)
    x.prefill_into(0, x.pf_h[:B], x.pf_ids[:B], x.pf_w[:B], x.pf_n, x.g2l)


# ---------------------------------------------------------------------------------------------------------------- (B) the kernel
KERNEL_SNIPPET = textwrap.dedent("""
    import json, os
    os.environ["TRITON_INTERPRET"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    from flliper.srt.layers.moe import formhp_v100_experts as X
    G, NS, STEP, B = 40, 4, 2, 32
    g = torch.Generator().manual_seed(11)
    base = torch.randint(1 << 20, 1 << 40, (G * STEP,), generator=g, dtype=torch.int64)
    base[1::STEP] = 16                                     # the stride words
    occ = torch.zeros(G // NS + 1, dtype=torch.int32)
    occ[[0, 3, 4, 9]] = 1                                  # slots 0, 3, 4, 9 occupied; the dump entry stays 0
    dummy = torch.tensor([123456789012], dtype=torch.int64)
    live = torch.full_like(base, -1)
    W = base.numel()
    X._v100_mask_ptrs[((W + B - 1) // B,)](base, live, occ, dummy, W, STEP=STEP, NS=NS, B=B)
    ref = base.clone()
    for w in range(0, W, STEP):
        if int(occ[(w // STEP) // NS]) == 0:
            ref[w] = int(dummy[0])
    print("RESULT " + json.dumps(dict(equal=bool(torch.equal(live, ref)), n_dummy=int((live[0::STEP] == dummy[0]).sum()), n_occ=int((live[0::STEP] == base[0::STEP]).sum()),
                                      strides=bool(torch.equal(live[1::STEP], base[1::STEP])))))
""")


def test_mask_kernel_matches_the_reference_under_the_interpreter():
    r = subprocess.run([sys.executable, "-c", KERNEL_SNIPPET], capture_output=True, text=True, timeout=240, cwd=os.getcwd())
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("RESULT ")]
    assert line, (r.stdout[-800:], r.stderr[-1500:])
    res = json.loads(line[-1][7:])
    assert res["equal"] and res["strides"], res
    assert res["n_occ"] == 16 and res["n_dummy"] == 24, res      # 4 slots x 4 groups stay, the other 6 slots x 4 groups -> dummy


def test_the_kernel_never_loads_the_arena_and_masks_every_load_and_store():
    src = open(X.__file__, encoding="utf-8").read()
    start = src.index("def _v100_mask_ptrs")
    body = src[start:src.index("class ArenaPtrMask", start)]
    loads = [ln.strip() for ln in body.splitlines() if "tl.load(" in ln]
    assert len(loads) == 3 and loads[0].startswith("o = tl.load(occ + (w // STEP) // NS, mask=inb & isptr")
    assert "mask=inb, other=0)" in loads[1] and loads[2] == "d = tl.load(dummy)"
    assert "tl.store(live + w, tl.where(isptr & (o == 0), d, v), mask=inb)" in body


# ---------------------------------------------------------------------------------------------------------------- (B) the passes
def test_every_group_the_gemm_gets_is_an_occupied_one_or_the_dummy(cpu_kernels):
    x, ops = make_experts()
    set_occupied(x, ops, [0, 1, 2])
    run_passes(x, ops)
    assert ops.scans == 4 and ops.violations == [], ops.violations[:5]       # _prefill: 2 stages (w13 + w2); prefill_into: 2 (the unfused path = dense stage + w2)


def test_a_slot_freed_between_passes_goes_to_the_dummy_the_next_pass(cpu_kernels):
    x, ops = make_experts()
    set_occupied(x, ops, [0, 1, 2])
    run_passes(x, ops)
    set_occupied(x, ops, [0, 2])                       # slot 1 left (its g2l entry is gone)
    run_passes(x, ops)
    set_occupied(x, ops, [])                           # nothing published
    run_passes(x, ops)
    assert ops.violations == [] and ops.scans == 12
    live13 = x.pmask._scratch[0].view(torch.int64)
    assert int((live13[0::2] == ops.dummies[0]).sum()) == 512          # the last pass: every group is the dummy


def test_occupied_groups_keep_their_own_address_and_the_stride_words_are_copied(cpu_kernels):
    x, ops = make_experts()
    set_occupied(x, ops, [5, 6])
    occupancy = X.occupancy_into(x.ex_occ, x.g2l[0])
    out = x.pmask.apply(x.ptrs[0], occupancy)
    (t13, s13), (t2, s2) = out
    base13 = x.ptrs[0][0][0]
    assert torch.equal(t13[0::2][20:28], base13[0::2][20:28]) and torch.equal(t13[1::2], base13[1::2])      # slots 5, 6 = groups 20..27
    assert int((t13[0::2] == ops.dummies[0]).sum()) == 512 - 8
    assert s13 is x.ptrs[0][0][1] and s2 is x.ptrs[0][1][1]            # the scale tables point into the always-mapped workspace: untouched


def test_the_switch_off_hands_the_plain_table(cpu_kernels, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_V100_PTR_MASK", "0")
    assert not X.ptr_mask_on()
    x, ops = make_experts(mask=False)
    assert x._pass_ptrs(0, x.g2l[0]) is x.ptrs[0]


def _every_group_is_ok(mask=True):
    x, ops = make_experts(mask=mask)
    set_occupied(x, ops, [0, 1, 2])
    run_passes(x, ops)
    assert ops.scans == 4 and ops.violations == [], ops.violations[:3]


def test_mutant_table_without_mask_is_red(cpu_kernels, monkeypatch):
    _every_group_is_ok()                                                        # the real code is green
    monkeypatch.setattr(X.ArenaPtrMask, "apply", lambda self, ptrs, occ: ptrs)   # M1: the plain table goes to the GEMM
    assert caught(_every_group_is_ok)


def test_mutant_kernel_that_copies_without_masking_is_red(cpu_kernels, monkeypatch):
    monkeypatch.setattr(X, "_v100_mask_ptrs", IdentityMaskKernel())              # M2: the table is rebuilt but nothing is redirected (the boot self-check names it)
    assert caught(_every_group_is_ok)
    with pytest.raises(X.V100ExpertsError, match="self-check"):
        make_experts()


def test_mutant_pass_that_bypasses_the_mask_is_red(cpu_kernels, monkeypatch):
    monkeypatch.setattr(X.V100Experts, "_pass_ptrs", lambda self, layer, g2l_row: self.ptrs[layer])      # M3: the pass never asks for the mask
    assert caught(_every_group_is_ok)


def test_the_dummy_is_not_a_slot_of_the_arena_and_is_zero():
    pm = X.ArenaPtrMask("cpu", groups=512, ns=NSH, w13_bytes=64, w2_bytes=32)
    assert all(not t.any() for t in pm.dummy) and pm.dummy[0].numel() * 4 == 64 and pm.dummy[1].numel() * 4 == 32
    assert [int(a) for a in pm.addr.tolist()] == [t.data_ptr() for t in pm.dummy]


# ---------------------------------------------------------------------------------------------------------------- (B) layout recognition + booking
def test_a_table_in_another_layout_is_refused_by_name(cpu_kernels):
    x, ops = make_experts(mask=False)
    pm = X.ArenaPtrMask("cpu", groups=512, ns=NSH, w13_bytes=SUB, w2_bytes=SUB)
    pm.booked += 1 << 16
    bad = x.ptrs[0][0][0].clone()
    bad[0::2] += 8                                                     # the pointers are not 'window base + g * stride'
    with pytest.raises(X.V100ExpertsError, match="not 'entry g = window base"):
        pm.bind_layer(0, ((bad, x.ptrs[0][0][1]), x.ptrs[0][1]), ((x.w13.data_ptr(), SUB), (x.w2.data_ptr(), SUB)), groups=512)
    odd = torch.zeros(512 * 2 + 1, dtype=torch.int64)
    with pytest.raises(X.V100ExpertsError, match="not a whole number per group"):
        pm.bind_layer(0, ((odd, odd), (odd, odd)), ((0, SUB), (0, SUB)), groups=512)


def test_a_wider_table_than_booked_is_refused(cpu_kernels):
    x, ops = make_experts(mask=False)
    pm = X.ArenaPtrMask("cpu", groups=512, ns=NSH, w13_bytes=SUB, w2_bytes=SUB)              # booked: dummies + 2 x 512 x 16 B
    wide = torch.zeros(512 * 4, dtype=torch.int64)                                          # 32 B per entry: twice the booked table
    wide[0::4] = x.w13.data_ptr() + torch.arange(512, dtype=torch.int64) * SUB
    with pytest.raises(X.V100ExpertsError, match="needs"):
        pm.bind_layer(0, ((wide, wide), (wide, wide)), ((x.w13.data_ptr(), SUB), (x.w13.data_ptr(), SUB)), groups=512)


def test_the_boot_selfcheck_names_the_effect_and_refuses_a_kernel_that_masks_nothing(cpu_kernels, monkeypatch):
    x, ops = make_experts()
    line = x.pmask.effect_line(0, groups=512)
    assert "FEATURE-EFFECT name=v100-ptr-mask metric=free_group_ptr_leaks value=0 target=0" in line and "words_per_entry=2" in line
    monkeypatch.setattr(X, "_v100_mask_ptrs", IdentityMaskKernel())
    with pytest.raises(X.V100ExpertsError, match="self-check"):
        make_experts()


def test_the_booked_bytes_are_the_real_tensors_and_sit_in_the_plan(cpu_kernels):
    assert X.POST_INIT_PTR_DUMMY_BYTES == 2560 * 40 * 4 + 160 * 320 * 4 + 2 * 512 * X.PTR_ENTRY_BYTES + 16 == 630_800
    assert X.PTR_ENTRY_BYTES * 512 * 4 == 512 * 4 * 16                  # the plan's own ``tables`` item counts the same 16 B per group per table
    pm = X.ArenaPtrMask("cpu", groups=512, ns=NSH, w13_bytes=2560 * 40 * 4, w2_bytes=160 * 320 * 4)
    ops = FakeOps()
    w = torch.zeros(512, 4, dtype=torch.int32)
    tabs = (ops.awq_moe_build_strided_ptrs(w, w, SUB, 4, 512), ops.awq_moe_build_strided_ptrs(w, w, SUB, 4, 512))
    pm.bind_layer(0, tabs, ((w.data_ptr(), SUB), (w.data_ptr(), SUB)), groups=512)
    real = sum(t.numel() * t.element_size() for t in pm.dummy) + sum(t.numel() * t.element_size() for t in pm._scratch) + pm.addr.numel() * pm.addr.element_size()
    assert real == X.POST_INIT_PTR_DUMMY_BYTES == pm.booked
    plan = X.vram_plan({0: [1, 2, 3]})
    assert plan["ptr_dummy"] == X.POST_INIT_PTR_DUMMY_BYTES
    rest = sum(plan[k] for k in ("arena", "workspace", "prefill", "decode", "decode_grouped", "xid_named", "ptr_dummy", "land_block", "tables", "graphs", "resident", "post_init"))
    assert plan["total"] == rest


def test_the_grouped_plan_books_its_dummy_by_name():
    geom = types.SimpleNamespace(hidden=2048, inter=768, top_k=8, n_experts=128)
    plan = X.grouped_vram_plan(geom, {0: 12, 1: 20})
    assert plan["ptr_dummy"] == X.ptr_mask_bytes(2048 * (2 * 768 // 8) * 4, 768 * (2048 // 8) * 4, 20)
    assert plan["total"] == plan["slots"] * plan["slot_bytes"] + plan["workspace"] + plan["prefill"] + plan["tables"] + plan["ptr_dummy"]


# ---------------------------------------------------------------------------------------------------------------- (B) the grouped form
def test_grouped_form_masks_the_free_slots_of_the_layers_cap(cpu_kernels):
    ops = FakeOps(ngroups=6, ns=1)
    gx = object.__new__(X.V100ExpertsGrouped)
    gx.layers, gx.li, gx.off, gx.cap = [4, 9], {4: 0, 9: 1}, {4: 0, 9: 6}, {4: 6, 9: 6}
    gx.ex_occ = torch.zeros(7, dtype=torch.int32)
    gx.g2l = torch.full((2, 16), -1, dtype=torch.int32)
    gx.g2l[1, 3] = 1
    gx.g2l[1, 8] = 4
    w13 = torch.zeros(12, 4, dtype=torch.int32)
    w2 = torch.zeros(12, 4, dtype=torch.int32)
    ws = torch.zeros(12, 4, dtype=torch.float16)
    gx.ptrs = {9: (ops.awq_moe_build_strided_ptrs(w13[6:12], ws[:6], SUB, 4, 6), ops.awq_moe_build_strided_ptrs(w2[6:12], ws[:6], SUB, 4, 6))}
    gx.pmask = X.ArenaPtrMask("cpu", groups=6, ns=1, w13_bytes=SUB, w2_bytes=SUB)
    gx.pmask.booked += 1 << 12
    gx.pmask.bind_layer(9, gx.ptrs[9], ((w13[6:12].data_ptr(), SUB), (w2[6:12].data_ptr(), SUB)), groups=6)
    (t13, _), (t2, _) = gx._pass_ptrs(9)
    base = w13[6:12].data_ptr()
    d = [int(a) for a in gx.pmask.addr.tolist()]
    got = [int(p) for p in t13[0::2]]
    assert got == [d[0], base + 1 * SUB, d[0], d[0], base + 4 * SUB, d[0]], got       # slots 1 and 4 are published: they keep their address, the free ones are the dummy
    assert [int(p) for p in t2[0::2]].count(d[1]) == 4
    gx.pmask = None
    assert gx._pass_ptrs(9) is gx.ptrs[9]


# ---------------------------------------------------------------------------------------------------------------- (H1) the lock
def _ingest_for_lock(copy_fails: bool):
    gate = torch.arange(320) < 80
    c13 = torch.zeros(512, 160, 320, dtype=torch.uint8)
    win = dict(c13=c13, c2=torch.zeros(512, 10, 2560, dtype=torch.uint8), g13=torch.ones(512, 2), g2=torch.ones(512, 1))

    class Ops:
        def nvfp4_expand_raw_scales_sm70_out(self, out, c, g, i, f):
            out.zero_()
    ing = object.__new__(A.V100Ingest)
    ing.X = X
    ing.x = types.SimpleNamespace(view=lambda L: win, gcol_gate=gate, interleaved=False, layers=[0])
    ing.ops = Ops()
    ing.dev = "cpu"
    ing._gl_bad = torch.tensor(False)
    ing._ws = (torch.zeros(512, 160, 320, dtype=torch.float16), torch.zeros(512, 10, 2560, dtype=torch.float16), "private")
    s13 = torch.zeros(1, 1, 1, dtype=torch.uint8) if copy_fails else torch.zeros(512, 160, 320, dtype=torch.uint8)   # [:4] of the bad one cannot take a [4, 160, 320] copy
    ing._ws_src = (s13, torch.zeros(512, 2), torch.zeros(512, 10, 2560, dtype=torch.uint8), torch.zeros(512, 1))
    ing._ws_src_lock = threading.Lock()
    p13 = torch.zeros(NSH, 160, 320, dtype=torch.float16)
    p2 = torch.zeros(NSH, 10, 2560, dtype=torch.float16)
    return ing, p13, p2


def test_a_failing_copy_gives_the_check_lock_back():
    ing, p13, p2 = _ingest_for_lock(copy_fails=True)
    with pytest.raises(RuntimeError):
        ing._check_slot(0, 2, p13, p2)
    assert not ing._ws_src_lock.locked(), "the lock stayed held: every later check would block"
    ing_ok, p13, p2 = _ingest_for_lock(copy_fails=False)
    ing_ok._check_slot(0, 2, p13, p2)                        # a healthy call runs through and gives the lock back too
    assert not ing_ok._ws_src_lock.locked()


def test_mutant_lock_before_try_is_red():
    old = """        if lk is not None:
            lk.acquire()                # host threads only: one check at a time owns the private source (the device order is the stream's: every check enqueues on the swap stream)
        try:
            if lk is not None:
"""
    new = """        if lk is not None:
            lk.acquire()
            s13[:NSH].copy_(c13)
            sg13[:NSH].copy_(g13)
            s2[:NSH].copy_(c2)
            sg2[:NSH].copy_(g2)
        try:
            if False:
"""
    m = mutant(A, old, new, "a_mut_lock")

    def check():
        ing, p13, p2 = _ingest_for_lock(copy_fails=True)
        ing.__class__ = m.V100Ingest
        try:
            ing._check_slot(0, 2, p13, p2)
        except RuntimeError:
            pass
        assert not ing._ws_src_lock.locked()
    assert caught(check)


# ---------------------------------------------------------------------------------------------------------------- (H2) grouped boot comparison
class TorchExpand:
    """Stands for ``_v100_expand_codes`` (the plain kernel)."""

    def __init__(self, wrong: float = 0.0):
        self.wrong = wrong

    def __getitem__(self, grid):
        def run(codes, glob, sel, lut, out, P_, GS, B):
            out.copy_((lut[codes.long()] * glob.gather(1, sel[None, :].expand(codes.shape[0], P_).long())).half() + self.wrong)
        return run


class TorchExpandOcc:
    """Stands for ``_v100_expand_codes_occ``."""

    def __init__(self, wrong: float = 0.0):
        self.wrong = wrong

    def __getitem__(self, grid):
        def run(codes, glob, sel, lut, occ, out, P_, GS, NS, B):
            for r in range(codes.shape[0]):
                if int(occ[r // NS]):
                    out[r] = (lut[codes[r].long()] * glob[r].gather(0, sel.long())).half() + self.wrong
        return run


def _grouped_boot(monkeypatch, occ_wrong=0.0):
    monkeypatch.setattr(X, "_v100_expand_codes", TorchExpand())
    monkeypatch.setattr(X, "_v100_expand_codes_occ", TorchExpandOcc(occ_wrong))
    Pn, n = 8, 6
    gx = object.__new__(X.V100ExpertsGrouped)
    gx.dev, gx.layers, gx.li, gx.off, gx.cap, gx.experts = torch.device("cpu"), [2], {2: 0}, {2: 3}, {2: n}, {2: [5, 7, 11]}
    gx.P13 = gx.P2 = Pn
    gen = torch.Generator().manual_seed(3)
    codes = (((torch.randint(1, 15, (12, Pn), generator=gen)) << 3) | torch.randint(0, 8, (12, Pn), generator=gen)).to(torch.uint8)
    gx.c13, gx.c2 = codes.clone(), codes.clone()
    gx.g13, gx.g2 = torch.rand(12, 2, generator=gen) + 0.5, torch.rand(12, 1, generator=gen) + 0.5
    gx.sel13 = torch.randint(0, 2, (Pn,), generator=gen).to(torch.int32)
    gx.sel2 = torch.zeros(Pn, dtype=torch.int32)
    gx.lut = torch.arange(256, dtype=torch.int32).to(torch.uint8).view(torch.float8_e4m3fn).float()
    gx.ws13, gx.ws2 = torch.zeros(n, Pn, dtype=torch.float16), torch.zeros(n, Pn, dtype=torch.float16)
    gx.ws13_1, gx.ws2_1 = torch.zeros(1, Pn, dtype=torch.float16), torch.zeros(1, Pn, dtype=torch.float16)
    gx.ex_occ = torch.zeros(n + 1, dtype=torch.int32)
    gx.g2l = torch.full((1, 16), -1, dtype=torch.int32)
    gx.g2l[0, torch.tensor([5, 7, 11])] = torch.arange(3, dtype=torch.int32)
    lines = []
    gx.log = lines.append
    return gx, lines


def test_grouped_boot_compares_the_occupied_kernel_with_the_plain_one_and_names_the_effect(monkeypatch):
    gx, lines = _grouped_boot(monkeypatch)
    gx._check_expand_occ(2)
    gx._check_expand_occ(2)
    fx = [ln for ln in lines if "FEATURE-EFFECT name=v100-expand-occ-grouped" in ln]
    assert len(fx) == 1 and "bit_diff_slots value=0" in fx[0] and "slots=3" in fx[0]


def test_grouped_boot_refuses_a_kernel_that_differs(monkeypatch):
    gx, _ = _grouped_boot(monkeypatch, occ_wrong=1.0)
    with pytest.raises(X.V100ExpertsError, match="occupied-only expansion kernel .*differs"):
        gx._check_expand_occ(2)


def test_grouped_boot_check_is_skipped_with_the_switch_off(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_V100_EXPAND_OCC", "0")
    gx, lines = _grouped_boot(monkeypatch, occ_wrong=1.0)
    gx._check_expand_occ(2)
    assert lines == []


def test_grouped_load_layer_runs_the_comparison_after_the_pointer_table():
    src = inspect.getsource(X.V100ExpertsGrouped._load_layer)
    assert src.index("self._build_ptrs(L)") < src.index("self._check_expand_occ(L)")


# ---------------------------------------------------------------------------------------------------------------- (H3) the prefill mirror follows a rollback / discard
class FakeIng:
    """The slot table of a V100Ingest as far as the arena hook and the peer's mirror resync look at it."""

    def __init__(self):
        self.state = {0: np.zeros(8, np.int8)}
        self.owner = {0: np.full(8, -1, np.int64)}
        self.dev = torch.device("cpu")

    def land(self, L, e, slot, live=False):
        self.state[L][slot] = 2 if live else 1
        self.owner[L][slot] = e

    def local_of(self, L, e):
        hit = np.nonzero((self.owner[L] == e) & (self.state[L] != 0))[0]
        return int(hit[0]) if len(hit) else None

    def holds(self, L, live_only=False):
        return [int(self.owner[L][s]) for s in np.nonzero(self.state[L] == 2)[0]] if live_only else [int(self.owner[L][s]) for s in np.nonzero(self.state[L] != 0)[0]]

    def release(self, L, e, stream=None):
        s = self.local_of(L, e)
        self.state[L][s] = 0
        self.owner[L][s] = -1
        return s


def make_peer(io_module=A, pf_tiers=(3,)):
    ing = FakeIng()
    p = P.V100Peer.__new__(P.V100Peer)
    p.dev, p.stream, p.pf_tiers, p.tier = torch.device("cpu"), None, tuple(pf_tiers), 2
    p.ing = ing
    p.lib = types.SimpleNamespace(g2l=torch.full((1, 16), -1, dtype=torch.int32), li={0: 0}, experts={0: [1, 2]})
    p.g2l_pf = torch.full_like(p.lib.g2l, -1)
    p.tier_of = np.full((1, 16), 2, np.int64)
    p.tier_of[0, 9] = 3                                   # expert 9 belongs to the mirrored tier
    p.arena_io = io_module.OneCatArenaIO(ing)
    p._wire_arena_free_hook()
    return p, ing


def test_rollback_resyncs_the_prefill_mirror_view():
    p, ing = make_peer()
    ing.land(0, 9, 5)                                     # a LANDED copy of a mirrored expert: the mirror view names its slot
    p._sync_g2l_pf([0])
    assert int(p.g2l_pf[0, 9]) == 5
    p.arena_io._job = [(0, 9)]
    p.arena_io.rollback(1)
    assert ing.local_of(0, 9) is None
    assert int(p.g2l_pf[0, 9]) == -1, "the mirror view still names the freed slot"


def test_discard_resyncs_the_prefill_mirror_view():
    p, ing = make_peer()
    ing.land(0, 9, 6)
    p._sync_g2l_pf([0])
    assert int(p.g2l_pf[0, 9]) == 6
    assert p.arena_io.discard(0, 9) is True
    assert int(p.g2l_pf[0, 9]) == -1


def test_a_live_home_is_not_discarded_and_not_resynced():
    p, ing = make_peer()
    ing.land(0, 9, 6, live=True)
    p._sync_g2l_pf([0])
    calls = []
    p.arena_io.on_freed = calls.append
    assert p.arena_io.discard(0, 9) is False and calls == [] and int(p.g2l_pf[0, 9]) == 6


def test_rollback_tells_every_layer_of_the_job_even_when_the_ingest_freed_the_slot_already():
    p, ing = make_peer()
    got = []
    p.arena_io.on_freed = got.append
    p.arena_io._job = [(0, 9), (1, 4)]                    # (1, 4): end_job freed it before (local_of None): the mirror may still name it
    ing.state[1], ing.owner[1] = np.zeros(8, np.int8), np.full(8, -1, np.int64)
    p.arena_io.rollback(1)
    assert got == [[0, 1]]


def test_a_peer_without_mirror_tiers_does_nothing_on_a_free():
    p, ing = make_peer(pf_tiers=())
    p.g2l_pf = None
    ing.land(0, 9, 5)
    p.arena_io._job = [(0, 9)]
    p.arena_io.rollback(1)                                # must not raise (no g2l_pf)


def _rollback_names_nothing_stale(module):
    p, ing = make_peer(module)
    ing.land(0, 9, 5)
    p._sync_g2l_pf([0])
    p.arena_io._job = [(0, 9)]
    p.arena_io.rollback(1)
    assert int(p.g2l_pf[0, 9]) == -1


def _discard_names_nothing_stale(module):
    p, ing = make_peer(module)
    ing.land(0, 9, 6)
    p._sync_g2l_pf([0])
    assert p.arena_io.discard(0, 9)
    assert int(p.g2l_pf[0, 9]) == -1


def test_mutant_missing_resync_is_red():
    _rollback_names_nothing_stale(A)                      # the real code is green
    _discard_names_nothing_stale(A)
    m1 = mutant(A, "            self._freed(layers)                                # H3: the prefill mirror follows the slots (also when a release raised half way)\n", "            pass\n", "a_mut_rb")
    m2 = mutant(A, "        self._freed([int(layer)])                              # H3: the prefill mirror view must not name the freed slot\n", "", "a_mut_dc")
    assert caught(_rollback_names_nothing_stale, m1) and not caught(_discard_names_nothing_stale, m1)
    assert caught(_discard_names_nothing_stale, m2) and not caught(_rollback_names_nothing_stale, m2)


def test_the_peer_wires_the_hook_where_the_arena_io_is_made():
    src = inspect.getsource(P.V100Peer)
    assert src.count("self._wire_arena_free_hook()") == 1
    assert src.index("arena_io=self.arena_io") < src.index("self._wire_arena_free_hook()")


# ---------------------------------------------------------------------------------------------------------------- (H6) the bill line
def test_the_vram_bill_line_says_the_named_bytes_are_in_the_plan_core():
    src = inspect.getsource(P.V100Peer._log_vram_bill)
    assert "the measured post-init above also holds" not in src
    assert "NOT in this post-init" in src and "xid_named" in src and "ptr_dummy" in src and "core = plan total - outside" in src
