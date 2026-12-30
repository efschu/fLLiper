# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1223 (v100; Basalt's kernel, MIT; how many tokens are accepted and what the preselection hits must stay as it was):
the drafter's vocabulary screen through Basalt's own kernel (jit_kernel.draft_screen_basalt) on the 2-bit copy this tree makes.

  * the source builds for the 5090 with nvcc, nothing spills, a block's shared memory leaves room for several on an SM; Basalt, the commit, the file and the license are named in it;
  * moving the copy into Basalt's order moves bits and nothing else;
  * the kernel's own ADDRESSES and shifts, written out in torch, give the sums of the planar copy -- 1 to 5 draft rows, a last tile that is not full;
  * two of every 32 rows hold the two of every 64: whatever the kernel before it kept for the exact scoring is kept;
  * the boot takes it only after it held against the kernel before it, else that one stays and the boot's tally names it;
  * through the whole draft head (Triton's interpreter): the same pick as before."""
import contextlib
import logging
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.jit_kernel import draft_screen_basalt as D  # noqa: E402
from flliper.srt import formhp_selftest_report as rep  # noqa: E402
from flliper.srt.speculative import formhp_mtp_draft_vocab as dv  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

SRC = pathlib.Path(D.__file__).parent / "csrc" / "elementwise" / "draft_screen_basalt.cuh"


# ---- the compile probe (no device), as test_v100_gdp_prompt_scan_1221 has it ------------------------------------------------------------------------
def _nvcc():
    for c in (shutil.which("nvcc"), os.path.join(os.environ.get("CUDA_HOME", ""), "bin", "nvcc"), "/usr/local/cuda/bin/nvcc"):
        if c and os.path.isfile(c):
            return c
    return None


class _Stop(Exception):
    pass


@pytest.mark.skipif(_nvcc() is None, reason="needs nvcc (compile only, no device)")
def test_the_kernel_builds_for_the_5090_without_a_spill():
    cpp = pytest.importorskip("tvm_ffi.cpp")
    import tvm_ffi.libinfo as li

    from flliper.jit_kernel import utils as ju

    got = {}

    def fake(name, **kw):
        got.update(kw)
        raise _Stop()

    fn = getattr(D._jit_draft_screen_module, "__wrapped__", D._jit_draft_screen_module)
    with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {"TVM_FFI_CACHE_DIR": d}), mock.patch.object(cpp, "load_inline", fake), ju.override_jit_cuda_arch(12, 0):
        with contextlib.suppress(_Stop):
            fn()
    assert "cuda_sources" in got, "load_jit never reached the compiler"
    with tempfile.TemporaryDirectory() as d:
        cu = pathlib.Path(d) / "cuda.cu"
        cu.write_text("\n".join(got["cuda_sources"]) + "\n", encoding="utf-8")
        incs = [li.find_include_path(), li.find_dlpack_include_path()] + list(got.get("extra_include_paths", []))
        p = subprocess.run([_nvcc(), "-c", str(cu), "-o", str(pathlib.Path(d) / "x.o"), "-Xcompiler", "-fPIC", "-arch=sm_120", "-Xptxas", "-v", *got.get("extra_cuda_cflags", []),
                            *("-I" + str(pathlib.Path(i).resolve()) for i in incs)], capture_output=True, text=True, timeout=1200)
    out = p.stdout + p.stderr
    assert p.returncode == 0, out[-3000:]
    smem = {(int(m[1]), int(m[2])): int(m[3]) for m in re.finditer(r"draft_screen_kernelILi(\d+)ELi(\d+)[^']*'.*?(\d+) bytes smem", out, re.S)}
    assert set(smem) == {(h, r) for h in D.WIDTHS for r in (1, 2, 4)}
    assert smem[3072, 1] <= 4608 and smem[3072, 4] <= 18432                                                         # 28 and 7 blocks of an SM's 128 KiB
    spills = re.findall(r"(\d+) bytes spill stores, (\d+) bytes spill loads", out)
    assert len(spills) >= 9 and all(s == ("0", "0") for s in spills)


def test_the_source_names_where_it_comes_from():
    src = SRC.read_text(encoding="utf-8")
    assert "Basalt v0.10.0, commit a4cfc94, MIT, Copyright (c) 2026 Jesús Gulfo" in src and "MIT License" in src and "THE SOFTWARE IS PROVIDED \"AS IS\"" in src
    assert "include/basalt/kernels/head_proxy.cuh, score_tile" in src and src.count("ADAPTED") >= 4


# ---- the copy's order and the kernel's reading of it ----------------------------------------------------------------------------------------------------
H = 2048


@pytest.fixture(scope="module")
def copy():
    """A planar copy of 1000 rows (31 full tiles and one of 8 rows) and draft rows, random and near a head row."""
    g = torch.Generator().manual_seed(7)
    w = torch.randn(1000, H, generator=g) * 0.02
    lv, sc = dv.pack_proxy(w)
    x = torch.randn(5, H, generator=g)
    x[1], x[3] = w[17] / w[17].norm() * 30 + x[1], w[999] / w[999].norm() * 30 + x[3]
    return w, lv, sc, x.to(torch.bfloat16)


def test_packing_moves_the_bits_and_nothing_else(copy):
    _w, lv, sc, _x = copy
    wq, sq = D.pack(lv, sc, chunk=320)
    assert wq.shape == (32, H // 64, 32, 4) and sq.shape == (32, H // 64, 32) and wq.dtype == sq.dtype == torch.int32
    lev, half = D.unpack(wq, sq, 1000)
    vals = ((lev.float() - 1.5).view(1000, H // 32, 32) * half.float()[..., None]).view(1000, H)
    assert torch.equal(vals, dv.proxy_values(lv, sc)) and torch.equal(half, sc)
    assert not wq[31, :, 8:].any() and not sq[31, :, 8:].any()                                                      # behind the last row
    whole = D.pack(lv, sc, chunk=4096)
    assert torch.equal(whole[0], wq) and torch.equal(whole[1], sq)
    n = 65792
    assert D.tiles(n) * (3072 // 64) * 32 * 20 == dv.screen_bytes(n, 3072)                                           # the planner's figure holds the new order


def _as_the_kernel_reads(xq, xd, xs, wq, sq, n):
    """draft_screen_kernel's inner loop in torch: its base address, its shifts, its order of the codes. -> scores [R, tiles x 32]."""
    t, nw4 = int(wq.shape[0]), int(wq.shape[1])
    nw = nw4 // 4
    uint4, su = wq.reshape(-1, 4).to(torch.int64) & 0xFFFFFFFF, sq.reshape(-1).to(torch.int64) & 0xFFFFFFFF
    xi = xq.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF                                               # reinterpret_cast<const int*>
    signed = lambda b: b - 256 * (b > 127)  # noqa: E731
    dp4a = lambda a, b: sum(((a >> (8 * k)) & 0xFF) * signed((b >> (8 * k)) & 0xFF) for k in range(4))  # noqa: E731
    lane, tile = torch.arange(32), torch.arange(t)[:, None]
    total = torch.zeros((xq.shape[0], t, 32), dtype=torch.float64)
    for warp in range(4):
        for j in range(nw):
            at = (tile * nw4 + warp * nw) * 32 + lane + j * 32
            w4 = warp * nw + j
            for h in range(2):
                g = 2 * w4 + h
                sg = ((su[at] >> (16 * h)) & 0xFFFF).to(torch.int32)
                sg = (sg - 65536 * (sg > 32767)).to(torch.int16).view(torch.float16).double()
                for r in range(xq.shape[0]):
                    p = 0
                    for c in range(2):
                        v = uint4[at][..., 2 * h + c]
                        for i in range(4):
                            p = p + dp4a((v >> (2 * i)) & 0x03030303, xi[r, g * 8 + c * 4 + i])
                    total[r] += sg * (xd[r, g].double() * p - 1.5 * xs[r, g].double())
    full = total.view(xq.shape[0], -1)
    full[:, n:] = float("-inf")
    return full


def test_the_kernels_addresses_give_the_sums_of_the_planar_copy(copy):
    _w, lv, sc, x = copy
    q = dv.q8_rows_reference(x)
    q = (q[0], q[1], q[2].float())
    wq, sq = D.pack(lv, sc)
    read = _as_the_kernel_reads(*q, wq, sq, 1000)
    want = dv.screen_scores_q8_reference(x, lv, sc)
    assert float((read[:, :1000] - want).abs().max()) < 1e-5 * float(want.abs().max())
    cv, ci = D.candidates_reference(*q, wq, sq, 1000)
    v, i = read.view(5, 32, 32).sort(dim=2, descending=True, stable=True)
    assert torch.equal(ci, (i + torch.arange(32)[None, :, None] * 32)[:, :, :2].reshape(5, 64)) and torch.allclose(cv.double(), v[:, :, :2].reshape(5, 64), rtol=1e-5)
    assert int(ci[1, cv[1].argmax()]) == 17 and int(ci[3, cv[3].argmax()]) == 999


def _planar(x, lv, sc, n):
    """The q8 kernel's answer in torch: the two best of every 64 rows."""
    s = dv.screen_scores_q8_reference(x, lv, sc).float()
    b = (n + 63) // 64
    full = torch.full((s.shape[0], b * 64), float("-inf"))
    full[:, :n] = s
    v, i = full.view(-1, b, 64).sort(dim=2, descending=True, stable=True)
    return v[:, :, :2].reshape(-1, 2 * b), (i + torch.arange(b)[None, :, None] * 64)[:, :, :2].reshape(-1, 2 * b)


def test_every_row_kept_before_is_kept_and_a_wrong_one_is_seen(copy):
    _w, lv, sc, x = copy
    q = dv.q8_rows_reference(x)
    cv, ci = D.candidates_reference(q[0], q[1], q[2].float(), *D.pack(lv, sc), 1000)
    old = _planar(x, lv, sc, 1000)
    assert dv._screen_differs((cv, ci), old) is None
    best = lambda v, i: i.gather(1, v.topk(16, dim=1).indices).sort(1).values  # noqa: E731
    assert (cv.topk(16).values >= old[0].topk(16).values - 1e-6).all() and best(cv, ci).shape == (5, 16)               # what goes on to the exact scoring is as good or better
    top = int(cv[0].argmax())
    for what in ("score", "row", "nan"):
        bv, bi = cv.clone(), ci.clone()
        if what == "score":
            bv[0, top] *= 1.001
        elif what == "row":
            bi[0, top] = bi[0, top] // 32 * 32 + (bi[0, top] + 1) % 32
        else:
            bv[2, 3] = float("nan")
        assert dv._screen_differs((bv, bi), old) is not None, what
    # a tie at a tile's second place: either row may be kept
    ov, oi = torch.tensor([[3.0, 2.0]]), torch.tensor([[4, 9]])
    assert dv._screen_differs((torch.tensor([[3.0, 2.0]]), torch.tensor([[4, 30]])), (ov, oi)) is None
    assert dv._screen_differs((torch.tensor([[3.0, 1.9]]), torch.tensor([[4, 30]])), (ov, oi)) is not None


# ---- the boot --------------------------------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def boot(copy, monkeypatch):
    """What :func:`basalt_copy` meets on the card, in torch: the draft rows, both kernels, the clock."""
    w, lv, sc, _x = copy
    monkeypatch.setattr(dv, "_OFF", {})
    monkeypatch.delenv("FLLIPER_ML5_DVOCAB_SCREEN_KERNEL", raising=False)
    monkeypatch.setattr(D, "unfit", lambda d, h: None)
    seen = []

    def rows_of(mx, ids, rows, kind, g):
        seen.append((rows, kind))
        x = torch.randn(rows, H, generator=g)
        return (w[torch.arange(rows) * 7] / w[0].norm() * 30 + x if kind == "peaked" else x).to(torch.bfloat16)

    monkeypatch.setattr(dv, "_draft_rows", rows_of)
    monkeypatch.setattr(dv, "q8_rows", lambda x: (lambda q: (q[0], q[1], q[2].float()))(dv.q8_rows_reference(x)))
    monkeypatch.setattr(dv, "_q8_candidates", lambda xq, xd, xs, a, b, n: _q8(xq, xd, xs, a, b, n))
    monkeypatch.setattr(dv, "_card_us", lambda fn, device, iters=20: (fn(), "95")[1])
    monkeypatch.setattr(D, "candidates", D.candidates_reference)
    return SimpleNamespace(mx=SimpleNamespace(codes=torch.empty(1000, H, dtype=torch.uint8)), ids=torch.arange(1000), lv=lv, sc=sc, seen=seen)


def _q8(xq, xd, xs, lv, sc, n):
    p = lv.view(n, H // 256, 64).to(torch.int64)
    lev = torch.stack([(p >> (2 * i)) & 3 for i in range(4)], dim=2).reshape(n, H // 32, 32).double()
    s = (sc.double()[None] * (xd.double()[:, None] * torch.einsum("rgk,ngk->rng", xq.view(-1, H // 32, 32).double(), lev) - 1.5 * xs.double()[:, None])).sum(-1).float()
    b = (n + 63) // 64
    full = torch.full((s.shape[0], b * 64), float("-inf"))
    full[:, :n] = s
    v, i = full.view(-1, b, 64).sort(dim=2, descending=True, stable=True)
    return v[:, :, :2].reshape(-1, 2 * b), (i + torch.arange(b)[None, :, None] * 64)[:, :, :2].reshape(-1, 2 * b)


def test_the_boot_takes_the_kernel_once_it_held(boot):
    assert dv.screen_kernel() == "basalt"
    wq, sq, times = dv.basalt_copy(boot.mx, boot.ids, boot.lv, boot.sc)
    assert wq.dim() == 4 and dv._OFF == {} and "q8 95 / 95, Basalt's 95 / 95" in times
    assert {(r, k) for r in (1, 2, 4, 5) for k in ("random", "peaked")} <= set(boot.seen)


@pytest.mark.parametrize("how", ["another row", "a scale off", "no compiler"])
def test_a_kernel_that_does_not_hold_is_left_and_named(boot, monkeypatch, how):
    def bad(xq, xd, xs, wq, sq, n):
        cv, ci = D.candidates_reference(xq, xd, xs, wq, sq, n)
        if how == "no compiler":
            raise RuntimeError("nvcc: not found")
        return (cv * 1.01, ci) if how == "a scale off" else (cv, ci ^ 1)

    monkeypatch.setattr(D, "candidates", bad)
    tally = rep.SelfTestTally()
    logging.getLogger("flliper").addHandler(tally)
    try:
        assert dv.basalt_copy(boot.mx, boot.ids, boot.lv, boot.sc) is None
    finally:
        logging.getLogger("flliper").removeHandler(tally)
    assert dv.screen_kernel() == "q8" and ("nvcc" in dv._OFF["screen"]) is (how == "no compiler")
    assert len(tally.off) == 1 and next(iter(tally.off))[0].endswith("SCREEN-KERNEL")


@pytest.mark.parametrize("dry", [False, True])
def test_the_clock_queues_the_calls_behind_work_and_says_when_the_queue_ran_dry(monkeypatch, dry):
    log = []

    class Event:
        def __init__(self, enable_timing):
            self.name = "ab"[sum(x.startswith("event") for x in log)]
            log.append(f"event {self.name}")

        def record(self):
            log.append(f"record {self.name}")

        def query(self):
            return dry

        def synchronize(self):
            pass

        def elapsed_time(self, other):
            return 0.48

    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch, "ones", lambda n, dtype, device: SimpleNamespace(mul_=lambda v: log.append("busy")))
    assert dv._card_us(lambda: log.append("call"), "cuda:0") == ("<24" if dry else "24")
    a, b = log.index("record a"), log.index("record b")
    assert log[0] == "call" and log.index("busy") < a and log[a + 1: b] == ["call"] * 20 and "busy" not in log[a:]


def test_the_switch(monkeypatch):
    monkeypatch.setattr(dv, "_OFF", {})
    for v, want in (("", "basalt"), ("basalt", "basalt"), ("q8", "q8"), ("fp16", "fp16"), ("other", "basalt")):
        monkeypatch.setenv("FLLIPER_ML5_DVOCAB_SCREEN_KERNEL", v)
        assert dv.screen_kernel() == want, v
    assert D.unfit(torch.device("cpu"), 3072) is not None and D.unfit(torch.device("cuda:0"), 768) is not None and D.unfit(torch.device("cuda:0"), 3072) is None


# ---- through the draft head (Triton's interpreter, a process of its own) ---------------------------------------------------------------------------------
CODE = r'''
import sys, torch
try:
    from flliper.jit_kernel import draft_screen_basalt as D
    from flliper.srt.models import ml5_mxfp8 as X
    from flliper.srt.speculative import formhp_mtp_draft_vocab as dv
    torch.manual_seed(0)
    V, H, N = 2048, 512, 1000
    w = (torch.randn(V, H) * 0.02).to(torch.bfloat16)
    codes, sw = torch.empty(V, H, dtype=torch.uint8), torch.empty(X.swizzled_bytes(V, H), dtype=torch.uint8)
    view = X.MxView(codes, sw, "own", "head")
    view.fill(w)
    head = torch.nn.Parameter(codes, requires_grad=False)
    head.mx = view
    ids = torch.randperm(V)[:N].sort().values
    lv, sc = dv.build_screen(view, ids)
    D.candidates = D.candidates_reference                      # the card's kernel; everything around it is the real path
    wq, sq = D.pack(lv, sc)
    rows = dv._mx_rows(view, ids)
    for r in (1, 4, 8):
        t = torch.randint(0, N, (r,))
        x = (rows[t] / rows[t].norm(dim=-1, keepdim=True) * 30.0 + torch.randn(r, H)).to(torch.bfloat16)
        new, old = dv.subset_logits_screen(x, view, ids, wq, sq, ncand=32), dv.subset_logits_screen(x, view, ids, lv, sc, ncand=32)
        assert torch.equal(new.argmax(-1), old.argmax(-1)) and torch.equal(new.argmax(-1), dv.subset_logits_reference(x, head, ids).argmax(-1))
        assert torch.equal(dv.row_pick(new), new.argmax(-1, keepdim=True))
        both = torch.isfinite(new) & torch.isfinite(old)
        assert torch.equal(new[both], old[both]) and bool((torch.isfinite(new).sum(1) == 32).all())
    a, b = dv.screen_selftest(head, ids, lv, sc, rows=32), dv.screen_selftest(head, ids, wq, sq, rows=32)
    assert b[0] >= a[0] and b[1] >= a[1], (a, b)
except ImportError as exc:
    print(f"INTERP UNAVAILABLE {type(exc).__name__}: {exc}")
    sys.exit(0)
print("INTERP OK")
'''


def test_the_draft_head_picks_as_before():
    pytest.importorskip("triton")
    env = {k: v for k, v in dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="").items() if not k.startswith("FLLIPER_ML5_DVOCAB")}
    r = subprocess.run([sys.executable, "-c", CODE], env=env, capture_output=True, text=True, timeout=1500)
    out = (r.stdout or "") + (r.stderr or "")
    if "INTERP UNAVAILABLE" in out:
        pytest.skip(out.strip().splitlines()[-1][:300])
    assert r.returncode == 0 and "INTERP OK" in r.stdout, out[-3000:]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
