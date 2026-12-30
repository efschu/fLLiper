# SPDX-License-Identifier: Apache-2.0
"""formhp-qsa-prefilltile-1201 micro-bench: where the prefill QSA indexer's time goes at depth, and what a key-split grid buys.

Question: a prefill round's indexer card time rises with the SQUARE of the
prefix (Z1E80, FORMHP-PREFILLCLOCK ``qsa_card`` 22 -> 10 660 ms per 15k-row round at 1M; fit 1.03 P + 0.00977 P^2 ms). The code tiles
the fp32 logits [rows, compressed keys] by ROWS to a fixed workspace (``qsa_indexer._qsa_prefill_row_chunk_size``): at 1M tokens = 250k keys = 1 MiB
a row, a launch carries 128 rows (64 on a PF2b stage card) = 8 (4) CTAs of ``block_q`` = 16 rows, each walking ALL keys serially.

Not a pytest file. One process on ONE card (the server has yielded the room: POST /vram/yield):

    CUDA_VISIBLE_DEVICES=<card> PYTHONPATH=python python test/registered/kernel/qsa/bench_qsa_prefill_tiling_1201.py [--keys 62500,250000]

Geometry = the NF prefill block: 2048 query rows, 8 index heads x head_dim 128 (bf16), block top-k 512, one compressed key per 4 tokens.
Per key count it prints
  PFT-PARTS  one launch of today's path split into its parts (zero fill | MQA kernel | div | mask kernel | top-k), for the row counts of the 64 /
             128 MiB workspaces, and the MQA kernel alone on the key-split grid (rows/16 x split CTAs, the same 64-key tiles: bit-identical logits)
  PFT-BLOCK  the whole 2048-row block (ms): today's row tiling per workspace size, and the same tiling on the split grid; ``same`` = the selected
             block indices equal the 64 MiB / old-kernel reference (sorted per row)
  PFT-FLOOR  the K bytes the kernel must read (once per CTA row group) at the card's peak bandwidth -- the memory floor of this formulation
"""

from __future__ import annotations

import argparse
import math
import time

import torch

HEADS, DIM, BLOCK_Q, TOPK = 8, 128, 16, 512


def _ms(fn, reps: int = 3):
    best, out = float("inf"), None
    for _ in range(reps):
        out = None
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = fn()
        torch.cuda.synchronize()
        best = min(best, (time.perf_counter() - t0) * 1e3)
    return best, out


def make_split_kernel(M):
    """The prefill MQA on a (row groups x split) grid: CTA (b, s) walks the 64-key tiles first .. first+stride-1 of the row group's key range, with
    the SAME tile boundaries (start_min + j * block_n), the same GEMM shape / policy, ReLU, head sum and write as the row-only kernel."""
    tilelang, T = M.tilelang, M.T

    @tilelang.jit(
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
            tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        }
    )
    def _prefill_split_kernel(heads: int, head_dim: int, block_n: int = 64, block_q: int = 32, num_stages: int = 3, threads: int = 512):
        rows = T.dynamic("rows")
        keys = T.dynamic("keys")
        split = T.dynamic("split")

        @T.prim_func
        def kernel(
            Q: T.Tensor([rows * heads, head_dim], T.bfloat16),  # type: ignore
            K: T.Tensor([keys, head_dim], T.bfloat16),  # type: ignore
            Logits: T.Tensor([rows, keys], T.float32),  # type: ignore
            Starts: T.Tensor([rows], T.int32),  # type: ignore
            Ends: T.Tensor([rows], T.int32),  # type: ignore
            SplitTag: T.Tensor([split], T.int32),  # type: ignore
        ):
            with T.Kernel(T.ceildiv(rows, block_q), split, threads=threads) as (bx, sx):
                q_shared = T.alloc_shared([block_q * heads, head_dim], T.bfloat16)
                k_shared = T.alloc_shared([block_n, head_dim], T.bfloat16)
                scores = T.alloc_fragment([block_n, block_q * heads], T.float32)
                scores_3d = T.reshape(scores, (block_n, block_q, heads))
                reduced = T.alloc_fragment([block_n, block_q], T.float32)
                row_base = bx * block_q
                start_min = T.alloc_var(T.int32)
                end_max = T.alloc_var(T.int32)
                start_min = 2147483647
                end_max = -2147483648
                for qi in T.serial(block_q):
                    start_min = T.min(start_min, T.min(Starts[row_base + qi], keys))
                    end_max = T.max(end_max, T.min(Ends[row_base + qi], keys))
                n_tiles = T.ceildiv(end_max - start_min, block_n)
                stride = T.ceildiv(n_tiles, split)
                first = sx * stride
                n_mine = T.max(0, T.min(stride, n_tiles - first))

                T.copy(Q[row_base * heads, 0], q_shared)
                for ni in T.Pipelined(n_mine, num_stages=num_stages):
                    T.copy(K[start_min + (first + ni) * block_n, 0], k_shared)
                    T.gemm(
                        k_shared,
                        q_shared,
                        scores,
                        transpose_B=True,
                        clear_accum=True,
                        policy=T.GemmWarpPolicy.FullCol,
                    )
                    for n, qi, head in T.Parallel(block_n, block_q, heads):
                        scores_3d[n, qi, head] = T.max(scores_3d[n, qi, head], 0.0)
                    T.reduce_sum(scores_3d, reduced, dim=-1, clear=True)
                    for qi, n in T.Parallel(block_q, block_n):
                        Logits[row_base + qi, start_min + (first + ni) * block_n + n] = reduced[n, qi]

        return kernel

    return _prefill_split_kernel


def _case(rows: int, keys: int, seed: int = 0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    q = torch.randn(rows, HEADS, DIM, generator=g).to("cuda", torch.bfloat16)
    k = torch.randn(keys, 1, DIM, generator=g).to("cuda", torch.bfloat16)
    starts = torch.zeros(rows, dtype=torch.int32, device="cuda")
    # a block at the END of the prefix: row i sees the keys of every complete group before it (the last rows see nearly all of them)
    ends = (keys - (rows - 1 - torch.arange(rows, device="cuda")) // 4).clamp_(min=1).to(torch.int32)
    return q, k, starts, ends


def _rows_for(budget_mib: int, keys: int, rows: int) -> int:
    r = max(BLOCK_Q, (budget_mib << 20) // (keys * 4))
    return min(rows, max(BLOCK_Q, r // BLOCK_Q * BLOCK_Q))


def _mqa(M, q, k2, starts, ends, split_kernel=None, split: int = 0):
    """tilelang_qsa_mqa_prefill's steps (rows are a multiple of block_q here: no padding), on the old grid or the split grid."""
    rows, keys = q.shape[0], k2.shape[0]
    logits = torch.zeros((rows, keys), dtype=torch.float32, device=q.device)
    if split_kernel is None:
        M._tilelang_qsa_mqa_prefill_kernel(heads=HEADS, head_dim=DIM, block_q=BLOCK_Q)(q.reshape(-1, DIM), k2, logits, starts, ends)
    else:
        split_kernel(heads=HEADS, head_dim=DIM, block_q=BLOCK_Q)(q.reshape(-1, DIM), k2, logits, starts, ends, M._split_tag(split, q.device))
    logits.div_(math.sqrt(DIM))
    M._tilelang_qsa_mqa_mask_kernel()(logits, starts, ends)
    return logits


def _block(M, topk_fn, q, k2, starts, ends, r: int, split_kernel=None, split: int = 0):
    rows = q.shape[0]
    out = torch.empty((rows, TOPK), dtype=torch.int32, device=q.device)
    for a in range(0, rows, r):
        b = min(rows, a + r)
        logits = _mqa(M, q[a:b], k2, starts[a:b], ends[a:b], split_kernel, split)
        idx = topk_fn(logits, starts[a:b], ends[a:b], topk=TOPK)
        del logits
        out[a:b].copy_(idx)
    return out


def _overlay(d: str) -> None:
    """Load ``prefill_tiling.py`` and ``mqa.py`` of a work tree over the installed package (a file each: tilelang.jit reads the source) -- the
    integrated code of a commit that is not in the image yet."""
    import importlib
    import importlib.util
    import sys

    pkg = importlib.import_module("flliper.srt.layers.attention.qsa")
    for name in ("prefill_tiling", "mqa"):
        full = "flliper.srt.layers.attention.qsa." + name
        spec = importlib.util.spec_from_file_location(full, d.rstrip("/") + "/" + name + ".py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[full] = mod
        spec.loader.exec_module(mod)
        setattr(pkg, name, mod)


def _block_integrated(M, topk_fn, q, k, starts, ends, r: int):
    """The whole block through the serving entry ``tilelang_qsa_mqa_prefill`` (grid by qsa/prefill_tiling, FLLIPER_QSA_PREFILL_SPLIT)."""
    rows = q.shape[0]
    out = torch.empty((rows, TOPK), dtype=torch.int32, device=q.device)
    for a in range(0, rows, r):
        b = min(rows, a + r)
        logits = M.tilelang_qsa_mqa_prefill(q[a:b], k, starts[a:b], ends[a:b])
        idx = topk_fn(logits, starts[a:b], ends[a:b], topk=TOPK)
        del logits
        out[a:b].copy_(idx)
    return out


def _ties(M, topk_fn, q, k, starts, ends, r: int) -> str:
    """Is the top-k itself reproducible? The same logits twice through ``topk_fn``; for the rows whose selections differ, whether every index
    of the difference scores exactly the row's 512th value (a tie at the cut: the kernel collects in atomic order)."""
    sl = slice(0, r)
    logits = M.tilelang_qsa_mqa_prefill(q[sl], k, starts[sl], ends[sl])
    a = topk_fn(logits, starts[sl], ends[sl], topk=TOPK).sort(dim=1).values
    b = topk_fn(logits, starts[sl], ends[sl], topk=TOPK).sort(dim=1).values
    bad = (a != b).any(dim=1).nonzero().flatten().tolist()
    kth = logits.topk(TOPK, dim=1).values[:, -1]
    at_cut = int((logits == kth.unsqueeze(1)).sum(dim=1).gt(1).sum())
    zeros = int((kth == 0).sum())
    tied = 0
    for row in bad[:64]:
        sa, sb = set(a[row].tolist()), set(b[row].tolist())
        diff = torch.tensor(sorted(sa ^ sb), device=logits.device, dtype=torch.long)
        tied += int(bool((logits[row, diff] == kth[row]).all()))
    return (f"rows={r} two top-k runs over the SAME logits differ in {len(bad)} row(s); of the first {min(64, len(bad))} checked {tied} differ only "
            f"among scores equal to the row's {TOPK}th value; rows with more than one score at the cut: {at_cut}; rows whose cut is 0.0: {zeros}")


def _split_for(rows: int, keys: int, sms: int, per_sm: float) -> int:
    groups = max(1, rows // BLOCK_Q)
    return max(1, min(-(-int(per_sm * sms) // groups), -(-keys // 64)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keys", default="15625,62500,131072,196608,250000")
    ap.add_argument("--rows", type=int, default=2048)
    ap.add_argument("--budgets", default="64,128,256,512,1024,2048")
    ap.add_argument("--per-sm", default="1,2,4")
    ap.add_argument("--bw", type=float, default=1790.0, help="peak DRAM GB/s of the card (5090 1790, 3080 760)")
    ap.add_argument("--overlay", default="", help="a folder with prefill_tiling.py + mqa.py of a work tree, loaded over the installed package")
    args = ap.parse_args()
    if args.overlay:
        _overlay(args.overlay)
    from flliper.srt.layers.attention.qsa import mqa as M
    from flliper.srt.layers.attention.qsa.kernel import qsa_fast_topk

    assert torch.cuda.is_available() and M.HAS_TILELANG, "needs CUDA + TileLang"
    sms = int(torch.cuda.get_device_properties(0).multi_processor_count)
    free, total = torch.cuda.mem_get_info()
    print(f"PFT-BENCH device={torch.cuda.get_device_name()} sms={sms} free_mib={free >> 20} total_mib={total >> 20} rows={args.rows} heads={HEADS} dim={DIM} "
          f"block_q={BLOCK_Q} topk={TOPK}", flush=True)
    integrated = hasattr(M, "prefill_grid") and hasattr(M, "_tilelang_qsa_mqa_prefill_split_kernel")
    SK = M._tilelang_qsa_mqa_prefill_split_kernel if integrated else make_split_kernel(M)
    print(f"PFT-BENCH split kernel: {'the package\'s (mqa._tilelang_qsa_mqa_prefill_split_kernel)' if integrated else 'this file\'s copy (the image predates (454))'}"
          f"{' overlay=' + args.overlay if args.overlay else ''}", flush=True)
    per_sms = [float(x) for x in args.per_sm.split(",")]
    budgets = [int(x) for x in args.budgets.split(",")]
    # the kernels compile at their first call: one small warm call each, outside every number
    q, k, s, e = _case(64, 4096)
    k2 = k[:, 0].contiguous()
    ref = _mqa(M, q, k2, s, e)
    new = _mqa(M, q, k2, s, e, SK, 7)
    tor = M.torch_qsa_mqa_prefill(q.float(), k.float(), s, e)
    fin = torch.isfinite(tor)
    print(f"PFT-BENCH warm: split grid bit-identical to the row grid: {bool(torch.equal(ref, new))}; against the torch reference max abs diff "
          f"{float((ref[fin] - tor[fin]).abs().max()):.4f} (bf16 kernel vs fp32 torch)", flush=True)
    qsa_fast_topk(ref, s, e, topk=TOPK)
    del q, k, k2, s, e, ref, new, tor
    for keys in [int(x) for x in args.keys.split(",")]:
        torch.cuda.empty_cache()
        q, k, starts, ends = _case(args.rows, keys)
        k2 = k[:, 0].contiguous()
        groups_all = args.rows // BLOCK_Q
        print(f"PFT-FLOOR keys={keys} (tokens {keys * 4}): K = {keys * DIM * 2 / 2**20:.0f} MiB, read once per row group of {BLOCK_Q}: "
              f"{groups_all * keys * DIM * 2 / 2**30:.1f} GiB a block = {groups_all * keys * DIM * 2 / (args.bw * 1e6):.1f} ms at {args.bw:.0f} GB/s; "
              f"logits {args.rows * keys * 4 / 2**20:.0f} MiB a block (written once, read by div / mask / top-k)", flush=True)
        for mib in (64, 128):
            r = _rows_for(mib, keys, args.rows)
            sl = slice(0, r)
            qq, ss, ee = q[sl], starts[sl], ends[sl]
            fill_ms, logits = _ms(lambda: torch.zeros((r, keys), dtype=torch.float32, device="cuda"))
            old = M._tilelang_qsa_mqa_prefill_kernel(heads=HEADS, head_dim=DIM, block_q=BLOCK_Q)
            mqa_ms, _ = _ms(lambda: old(qq.reshape(-1, DIM), k2, logits, ss, ee))
            keep = logits.clone()
            div_ms, _ = _ms(lambda: logits.div_(math.sqrt(DIM)))
            mask_ms, _ = _ms(lambda: M._tilelang_qsa_mqa_mask_kernel()(logits, ss, ee))
            topk_ms, _ = _ms(lambda: qsa_fast_topk(logits, ss, ee, topk=TOPK))
            parts = []
            for c in per_sms:
                sp = _split_for(r, keys, sms, c)
                buf = torch.zeros((r, keys), dtype=torch.float32, device="cuda")
                tag = M._split_tag(sp, "cuda")
                sk = SK(heads=HEADS, head_dim=DIM, block_q=BLOCK_Q)
                ms, _ = _ms(lambda: sk(qq.reshape(-1, DIM), k2, buf, ss, ee, tag))
                parts.append(f"split={sp}({(r // BLOCK_Q) * sp} CTAs):{ms:.2f}ms same={bool(torch.equal(buf, keep))}")
                del buf
            print(f"PFT-PARTS keys={keys} workspace={mib}MiB rows={r} ({r // BLOCK_Q} CTAs, {-(-args.rows // r)} launches a block) ms: fill {fill_ms:.2f} | "
                  f"MQA {mqa_ms:.2f} | div {div_ms:.2f} | mask {mask_ms:.2f} | top-k {topk_ms:.2f} = {fill_ms + mqa_ms + div_ms + mask_ms + topk_ms:.2f} a launch | "
                  f"MQA on the split grid: {' '.join(parts)}", flush=True)
            del logits, keep
        if integrated:
            import os

            for mib in (64, 128):
                r = _rows_for(mib, keys, args.rows)
                os.environ["FLLIPER_QSA_PREFILL_SPLIT"] = "off"
                off_ms, _o = _ms(lambda: _block_integrated(M, qsa_fast_topk, q, k, starts, ends, r))
                lo_off = M.tilelang_qsa_mqa_prefill(q[:r], k, starts[:r], ends[:r]).clone()
                os.environ["FLLIPER_QSA_PREFILL_SPLIT"] = "auto"
                on_ms, _o = _ms(lambda: _block_integrated(M, qsa_fast_topk, q, k, starts, ends, r))
                lo_on = M.tilelang_qsa_mqa_prefill(q[:r], k, starts[:r], ends[:r])
                sp = M.prefill_grid(r, keys, BLOCK_Q, q.device)
                print(f"PFT-INTEGRATED keys={keys} workspace={mib}MiB rows={r} launches={-(-args.rows // r)}: serving entry with the grid off {off_ms:.1f} ms | "
                      f"auto (split {sp}) {on_ms:.1f} ms = x{off_ms / max(on_ms, 1e-9):.1f}; logits of one launch bit-identical: {bool(torch.equal(lo_off, lo_on))}", flush=True)
                del lo_off, lo_on, _o
            print(f"PFT-TIES keys={keys}: {_ties(M, qsa_fast_topk, q, k, starts, ends, _rows_for(128, keys, args.rows))}", flush=True)
        ref_sel = None
        for mib in budgets:
            r = _rows_for(mib, keys, args.rows)
            need = r * keys * 4
            free, _t = torch.cuda.mem_get_info()
            if need + (512 << 20) > free:
                print(f"PFT-BLOCK keys={keys} workspace={mib}MiB rows={r}: skipped (needs {need >> 20} MiB, free {free >> 20})", flush=True)
                continue
            old_ms, sel = _ms(lambda: _block(M, qsa_fast_topk, q, k2, starts, ends, r))
            sel = sel.sort(dim=1).values
            if ref_sel is None:
                ref_sel = sel
            same_old = bool(torch.equal(sel, ref_sel))
            cols = []
            for c in per_sms:
                sp = _split_for(r, keys, sms, c)
                ms, s2 = _ms(lambda: _block(M, qsa_fast_topk, q, k2, starts, ends, r, SK, sp))
                cols.append(f"split={sp}:{ms:.1f}ms same={bool(torch.equal(s2.sort(dim=1).values, ref_sel))}")
                del s2
            print(f"PFT-BLOCK keys={keys} workspace={mib}MiB rows={r} launches={-(-args.rows // r)} today={old_ms:.1f}ms same={same_old} | split grid: "
                  f"{' '.join(cols)}", flush=True)
            del sel
            torch.cuda.empty_cache()
        del q, k, k2, starts, ends, ref_sel


if __name__ == "__main__":
    main()
