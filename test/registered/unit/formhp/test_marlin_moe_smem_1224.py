# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1224: the grouped Marlin kernel and the shared memory a card gives it (jit_kernel/csrc/gemm/marlin_moe).

FP8 weights, rows in blocks of 64: the kernel lays out 102 400 bytes of shared memory with its first tile (K 64, N 256); cards of sm_86 and sm_120 give a block 101 376. The check in front of the
launch (``get_kernel_cache_size``) counted 4 bytes a row for the lists of the rows, the kernel lays 32 aside, so it let the tile through and the kernel read outside its memory. 4-bit weights need
half the room for the weights and never came near.

The kernel's own source runs here on the CPU, its own choice of the tile in front (cuda_block_sim, pd-v100's and v100's bench: every array against a guard page). Only the bodies of the assembler
helpers and the two launch lines are replaced; a helper that is no longer found fails the test."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
from typing import NamedTuple

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

import flliper.jit_kernel as jk
from flliper.srt.layers.quantization.marlin_utils import marlin_permute_scales
from flliper.srt.layers.quantization.marlin_utils_fp8 import fp8_fused_exponent_bias_into_scales
from flliper.test.ci.ci_register import register_cpu_ci
from flliper.test.test_marlin_utils import get_weight_perm, marlin_weights

register_cpu_ci(est_time=120, suite="base-a-test-cpu")
HERE = os.path.dirname(os.path.abspath(__file__))
KERNELS = os.path.join(os.path.dirname(os.path.abspath(jk.__file__)), "csrc", "gemm")
pytestmark = pytest.mark.skipif(shutil.which("g++") is None, reason="no g++")
#: bytes of shared memory a block may ask for (cudaDevAttrMaxSharedMemoryPerBlockOptin of sm_86 and sm_120; the boot's line "marlin switches" names it for every card)
CARD = 101376


# ------------------------------------------------------------------------------------------------------------------------------------------ the kernel's files for the CPU
def body(text: str, head: str, new: str) -> str:
    """``text`` with the body of the one function whose definition begins with ``head`` replaced."""
    assert text.count(head) == 1, f"{text.count(head)} x {head!r}"
    i = text.index(head)
    i = text.index("(", i)
    depth = 0
    while True:                                                                # the end of its parameters
        depth += {"(": 1, ")": -1}.get(text[i], 0)
        i += 1
        if depth == 0:
            break
    a = b = text.index("{", i)
    while True:
        depth += {"{": 1, "}": -1}.get(text[b], 0)
        b += 1
        if depth == 0:
            break
    return text[:a] + "{ " + new + " }" + text[b:]


def once(text: str, old: str, new: str, n: int = 1) -> str:
    assert text.count(old) == n, f"{text.count(old)} x {old!r}"
    return text.replace(old, new)


def for_the_cpu(to, groups=(8,), change=lambda name, text: text):
    """The kernel's files under ``to``; ``groups``: the group sizes (in tiles of 16) whose tiles are compiled. ``change``: a planted fault."""
    read = lambda name: change(name, open(os.path.join(KERNELS, name)).read())  # noqa: E731
    os.makedirs(to / "gemm" / "marlin", exist_ok=True)
    os.makedirs(to / "gemm" / "marlin_moe", exist_ok=True)
    os.makedirs(to / "sgl_kernel", exist_ok=True)
    (to / "sgl_kernel" / "utils.cuh").write_text("#pragma once\n")
    (to / "sgl_kernel" / "tensor.h").write_text("#pragma once\n")
    shutil.copy(os.path.join(os.path.dirname(os.path.dirname(KERNELS)), "include", "sgl_kernel", "scalar_type.hpp"), to / "sgl_kernel" / "scalar_type.hpp")
    t = read("marlin/marlin.cuh")
    t = body(t, "inline void cp_async4_pred(", "if (pred) sim::cp(smem_ptr, glob_ptr, 16);")
    t = body(t, "inline void cp_async4(", "sim::cp(smem_ptr, glob_ptr, 16);")
    t = body(t, "inline void cp_async_fence(", "sim::commit();")
    t = body(t, "inline void cp_async_wait(", "sim::wait(n);")
    (to / "gemm" / "marlin" / "marlin.cuh").write_text(t)
    t = read("marlin/dequant.h")
    t = body(t, "inline int lop3(", "int r = 0; for (int i = 0; i < 32; ++i) r |= ((lut >> (((a >> i) & 1) << 2 | ((b >> i) & 1) << 1 | ((c >> i) & 1))) & 1) << i; return r;")
    t = body(t, "inline uint32_t prmt(", "return __byte_perm(a, (unsigned) start_byte, (unsigned) mask);")
    (to / "gemm" / "marlin" / "dequant.h").write_text(t)
    (to / "gemm" / "marlin" / "marlin_dtypes.cuh").write_text(read("marlin/marlin_dtypes.cuh"))
    (to / "gemm" / "marlin_moe" / "kernel.h").write_text(read("marlin_moe/kernel.h"))
    t = read("marlin_moe/marlin_template.h")
    frags = "const uint32_t* a = (const uint32_t*) &a_frag; const uint32_t* b = (const uint32_t*) &frag_b; float (&c)[4] = *(float (*)[4]) &frag_c; "
    bf = "std::is_same<scalar_t, nv_bfloat16>::value"
    t = body(t, "inline void\nmma(", frags + f"const uint32_t l[4] = {{a[0], a[1], a[2], a[3]}}; sim::mma<{bf}>(c, l, b[0], b[1]);")
    t = body(t, "inline void mma_trans(", frags + f"const uint32_t* b2 = (const uint32_t*) &frag_b2; const uint32_t l[4] = {{b[0], b2[0], b[1], b2[1]}}; sim::mma<{bf}>(c, l, a[0], a[1]);")
    t = body(t, "inline void ldsm(", "sim::ldmatrix<count>((uint32_t*) &frag_a, smem_ptr);")
    t = body(t, "inline void barrier_acquire(", "if (threadIdx.x == 0) sim::wait_for(lock, [](int is, int want) { return is == want; }, count); __syncthreads();")
    t = body(t, "inline void barrier_release(", "__syncthreads(); if (threadIdx.x == 0) { if (reset) __atomic_store_n(lock, 0, __ATOMIC_SEQ_CST); else atomicAdd(lock, 1); }")
    t = body(t, "inline void wait_negative_and_add(", "if (threadIdx.x == 0) { sim::wait_for(lock, [](int is, int) { return is < 0; }, 0); atomicAdd(lock, 1); } __syncthreads();")
    t = once(t, "extern __shared__ int4 sh[];", "int4* const sh = (int4*) sim::smem;")
    t = once(t, "  int4* sh_a = sh_s + sh_s_size;\n", "  int4* sh_a = sh_s + sh_s_size;\n  sim::layout(sh_a + stages * moe_block_size * a_sh_stride);\n")
    (to / "gemm" / "marlin_moe" / "marlin_template.h").write_text(t)
    t = read("marlin_moe/moe_wna16_marlin.cuh")
    t = t[: t.index("}  // namespace device::marlin_moe")] + "}  // namespace device::marlin_moe\n"
    t = re.sub(r"kernel = Marlin<", "if constexpr (SIM_GROUPS(GROUP_BLOCKS)) kernel = Marlin<", t)
    for row in ("COMMON_GET_IF(host::kU4)", "COMMON_GET_IF(host::kU4B8)", "COMMON_GET_IF(host::kU8B128)", "ACT_GET_IF(host::kU4B8)", "ACT_GET_IF(host::kU8B128)"):
        t = once(t, "  " + row + "\n", "")
    t = once(t, "perm_kernel<<<sms, default_threads, 0, stream>>>(", "sim::Start{perm_kernel, sms, (int) default_threads, 0}(")
    t = once(t, "kernel<<<blocks, num_threads, max_shared_mem, stream>>>(", "sim::Start{kernel, blocks, num_threads, max_shared_mem}(", 1)
    t = f"#define SIM_GROUPS(g) ({' || '.join(f'(g) == {g}' for g in groups)})\n" + t
    (to / "gemm" / "marlin_moe" / "moe_wna16_marlin.cuh").write_text(t)
    exe = to / "marlin"
    subprocess.run(["g++", "-std=c++20", "-O1", "-fno-strict-aliasing", "-w", "-I", str(to), "-I", os.path.join(HERE, "cuda_block_sim"), "-o", str(exe),
                    os.path.join(HERE, "cuda_block_sim", "marlin_moe_sim.cpp")], check=True, timeout=900)
    return str(exe)


# ------------------------------------------------------------------------------------------------------------------------------------------------- a call
class Ran(NamedTuple):
    rc: int
    out: str
    blocks: int       # of the grid; 0 = the kernel never started
    threads: int
    bytes: int        # of shared memory a block was given
    layout: int       # what the kernel lays out in it
    check: int        # what the check in front counts for it
    tile: tuple       # (K, N) of the tile and how many blocks an SM gets


def fp8_experts(e: int, n: int, k: int, group: int, gen):
    """(codes, scales) as the kernel reads them and the dense weights in float64 of ``e`` random FP8 matrices [n, k] with a scale for every ``group`` x ``group`` block (-1: one a matrix row)."""
    perm = get_weight_perm(8)
    w, s, dense = [], [], []
    for _ in range(e):
        x = (torch.randn(n, k, generator=gen) * 40).clamp(-440, 440).to(torch.float8_e4m3fn)
        if group == -1:
            scale = (2.0 ** (torch.rand(n, 1, generator=gen) * 3 - 12)).to(torch.bfloat16)
            rows, full = scale.t().contiguous(), scale.expand(n, k)
        else:
            scale = (2.0 ** (torch.rand(n // group, k // group, generator=gen) * 3 - 12)).to(torch.bfloat16)
            rows, full = scale.repeat_interleave(group, 0).t().contiguous(), scale.repeat_interleave(group, 0).repeat_interleave(group, 1)
        dense.append(x.double() * full.double())
        w.append(marlin_weights(x.view(torch.uint8).to(torch.int64).t(), k, n, 8, perm))
        s.append(fp8_fused_exponent_bias_into_scales(marlin_permute_scales(rows, k, n, group)))
    return torch.stack(w), torch.stack(s), torch.stack(dense)


def lanes(ids: torch.Tensor, e: int, block: int):
    """What moe_align_block_size hands over: the rows' places expert by expert, each expert's filled up to ``block``; the blocks' experts; the count."""
    flat, order, who = ids.reshape(-1).tolist(), [], []
    for x in range(e):
        mine = [i for i, y in enumerate(flat) if y == x]
        mine += [len(flat)] * (-len(mine) % block)
        order += mine
        who += [x] * (len(mine) // block)
    return torch.tensor(order, dtype=torch.int32), torch.tensor(who, dtype=torch.int32), torch.tensor([len(order)], dtype=torch.int32)


def call(exe, d, *, rows, topk, e, n, k, block, group=128, atomic=1, weigh=0, card=CARD, sms=3, regs=96, seed=5) -> Ran:
    """One call of the kernel for ``rows`` rows with ``topk`` experts each, and whether every value is that of the dense matrices. ``group`` 16 / 32: 4-bit weights as NVFP4 / MXFP4 have them, any
    bits: only the room is looked at."""
    gen = torch.Generator().manual_seed(seed)
    fp4 = group in (16, 32)
    if fp4:
        b, dense = torch.randint(0, 256, (e, k * n // 2), dtype=torch.uint8, generator=gen), None
        s = torch.full((e, k // group, n), 0x28 if group == 16 else 120, dtype=torch.uint8)
    else:
        b, s, dense = fp8_experts(e, n, k, group, gen)
    a = torch.randn(rows, k, generator=gen).to(torch.bfloat16)
    ids = torch.stack([torch.randperm(e, generator=gen)[:topk] for _ in range(rows)])
    w = torch.rand(rows, topk, generator=gen)
    order, who, count = lanes(ids, e, block)
    os.makedirs(d, exist_ok=True)
    put = lambda name, t: t.contiguous().reshape(-1).view(torch.uint8).numpy().tofile(os.path.join(d, name))  # noqa: E731
    put("meta.bin", torch.tensor([rows, topk, n, k, block, s.shape[1], atomic, weigh, 4 if fp4 else 8, card, sms, 4 * sms, regs, 0], dtype=torch.int32))
    for name, t in (("a.bin", a), ("b.bin", b), ("s.bin", s), ("ids.bin", order), ("experts.bin", who), ("n.bin", count), ("w.bin", w), ("g.bin", torch.full((e,), 0x3C00, dtype=torch.int16))):
        put(name, t)
    r = subprocess.run([exe, str(d)], capture_output=True, text=True, timeout=600)
    out = r.stdout + r.stderr
    got = {a: int(v) for a, v in re.findall(r"(\w+)=(-?\d+)", out)}
    lay = re.search(r"LAYOUT (\d+)", out)
    if r.returncode == 0 and not fp4:
        c = torch.from_numpy(np.fromfile(os.path.join(d, "c.bin"), dtype=np.int16)).view(torch.bfloat16).reshape(rows * topk, n).double()
        want = torch.stack([dense[ids[i // topk, i % topk]] @ a[i // topk].double() * (w[i // topk, i % topk].double() if weigh else 1.0) for i in range(rows * topk)])
        off = (c - want).norm(dim=1) / want.norm(dim=1)
        assert float(off.max()) < 0.02, (float(off.max()), out[-600:])
    return Ran(r.returncode, out, got.get("blocks", 0), got.get("threads", 0), got.get("bytes", 0), int(lay.group(1)) if lay else 0, got.get("check", 0),
               (got.get("tile_k"), got.get("tile_n"), got.get("per_sm")))


@pytest.fixture(scope="module")
def exe(tmp_path_factory):
    return for_the_cpu(tmp_path_factory.mktemp("marlin"), groups=(8, -1, 1, 2))


@pytest.fixture(scope="module")
def exe_before(tmp_path_factory):
    """With the check as it was: 4 bytes a row."""
    def change(name, text):
        if not name.endswith("moe_wna16_marlin.cuh"):
            return text
        text, n = re.subn(r"int sh_block_meta_size = tb_m \* \d+;", "int sh_block_meta_size = tb_m * 4;", text)
        assert n == 1
        return text

    return for_the_cpu(tmp_path_factory.mktemp("before"), groups=(8,), change=change)


# ------------------------------------------------------------------------------------------------------------------------------------------------- tests
def test_the_kernel_read_behind_its_shared_memory(exe_before, tmp_path):
    """The check as it was, rows in blocks of 64, FP8 with a scale for 128 x 128: the first tile is let through and the card has no room for it."""
    r = call(exe_before, tmp_path, rows=80, topk=1, e=1, n=256, k=256, block=64, sms=1)
    assert r.rc == 3 and "a shared-memory instruction outside the block's shared memory" in r.out, r.out[-400:]
    assert (r.threads, r.bytes) == (256, CARD)


@pytest.mark.parametrize("block", [8, 16, 32, 48, 64])
@pytest.mark.parametrize("group", [128, -1])
def test_every_block_size_fits_and_is_right(exe, tmp_path, block, group):
    r = call(exe, tmp_path, rows=2 * block + 3, topk=2, e=3, n=256, k=256, block=block, group=group)
    assert r.rc == 0, r.out[-400:]
    assert 0 < r.layout <= r.check <= r.bytes, r


@pytest.mark.parametrize("weigh,atomic", [(1, 0), (1, 1), (0, 0)])
def test_the_second_product_and_a_card_without_atomics(exe, tmp_path, weigh, atomic):
    """The routed weights in the epilogue, and the sums of several blocks by turns instead of by atomics (sm_86)."""
    r = call(exe, tmp_path, rows=90, topk=2, e=2, n=256, k=256, block=64, weigh=weigh, atomic=atomic, sms=5)
    assert r.rc == 0, r.out[-400:]


def test_a_wide_call_takes_the_tile_the_card_has_room_for(exe, tmp_path):
    """FP8 in blocks of 64 rows: the tile of N 256 needs 102 400 bytes. A card that gives 101 376 gets the one of N 128, a card that gives 102 400 more than that the first one."""
    here = call(exe, tmp_path / "a", rows=70, topk=1, e=1, n=256, k=256, block=64)
    assert here.rc == 0 and here.tile == (64, 128, 1) and here.bytes == CARD, here
    roomy = call(exe, tmp_path / "b", rows=70, topk=1, e=1, n=256, k=256, block=64, card=2 * CARD)
    assert roomy.rc == 0 and roomy.tile == (64, 256, 1) and roomy.layout == 102400 == roomy.check, roomy


@pytest.mark.parametrize("n,why", [(256, "no tile fits"), (192, "no tile divides N")])
def test_what_does_not_fit_is_refused_by_name_and_never_starts(exe, tmp_path, n, why):
    r = call(exe, tmp_path, rows=70, topk=1, e=1, n=n, k=256, block=64, group=-1, card=60000 if n == 256 else CARD)
    assert r.rc == 5 and "refused: Invalid thread config: thread_m_blocks = 4" in r.out and f"max_shared_mem = {60000 if n == 256 else CARD}" in r.out, (why, r.out)
    assert r.blocks == 0 and "START" not in r.out


def need(exe, d, group, block, n, card=CARD, regs=1):
    r = call(exe, d, rows=block, topk=1, e=1, n=n, k=512, block=block, group=group, card=card, sms=1, regs=regs)
    assert r.rc == 0, (group, block, n, r.out[-400:])
    return r


@pytest.mark.parametrize("group", [16, 32, 128, -1])
def test_the_check_counts_what_the_kernel_lays_out(exe, tmp_path, group):
    """Every tile of every block size, NVFP4 (Qwen), MXFP4 (the Mistral models) and FP8 (the MTP's own): the check never says less than the kernel takes, and a block is given as much."""
    room = {}
    for block in (8, 16, 32, 48, 64):
        for n in (512, 384):                                                   # N 256 divides the first alone
            r = need(exe, tmp_path / f"{block}_{n}", group, block, n)
            assert r.layout <= r.check <= r.bytes - 512, (group, block, n, r)
            room[block, n] = r
    if group in (16, 32):                                                      # 4-bit weights keep the tiles they had
        assert {k: r.tile[:2] for k, r in room.items()} == {(b, n): (64, 128) if b < 32 else ((64, 256) if n == 512 else (64, 128)) for b in (8, 16, 32, 48, 64) for n in (512, 384)}


def test_the_number_of_blocks_an_sm_gets_passes_the_check_of_the_launch(exe, tmp_path):
    """Between the two was a gap of 512 bytes: a tile chosen for three blocks an SM, refused with three. (Found by asking for every size of card.)"""
    for card in range(60000, 140000, 1777):
        r = need(exe, tmp_path / str(card), 16, 16, 128, card=card)
        assert r.blocks >= 1
