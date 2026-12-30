# SPDX-License-Identifier: Apache-2.0
"""formhp-qsa-auswahl-referenz-1201: the prefill BLOCK SELECTION of the QSA indexer against the torch references, AT DEPTH.

Question (task #85, open point (a) since 30.11.): a needle list read in ascending order slips to the value of a LATER marker from ~200k
tokens on (074-081 of 96 at 262k; 6-10 wrong at 524k, 19-25 at 786k, 36-39 at 1M -- the same on today's path and on PF2b). "Not excluded
without a reference implementation: an offset in the sparse attention's block selection." This is that comparison.

The serving path of a prefill block (``QSAIndexer.select_prefill_tokens``) is three kernels, each with a torch reference in the tree:
  1. ``mqa.qsa_mqa_prefill``            (TileLang, row-only or key-split grid)  <->  ``mqa.torch_qsa_mqa_prefill``
  2. ``kernel.qsa_fast_topk``           (fast_topk, top-k 512, RELATIVE indices) <->  ``torch.topk`` over the row's valid range
  3. ``kernel.expand_qsa_block_indices`` (Triton)                               <->  ``kernel.torch_expand_qsa_block_indices``
(+ ``phase_kernels.sort_block_indices`` between 2 and 3). Random bf16 q / k: an offset, a wrong bound or a dropped tile shows on any data.

Per depth (tokens of the request) and per case (rows at the END of the prompt / in the MIDDLE; the sequence's compressed keys at pool
offset 0 / at an offset) it prints one ``QSAREF`` line:
  logits   max |kernel - reference| inside the valid range (and relative to the row's score spread), cells whose validity differs
  topk     rows whose selected SET differs from torch.topk over the SAME kernel logits; of the differing indices how many score exactly
           the row's 512th value (a tie at the cut) -- anything else is a REAL difference; indices out of range / duplicates
  e2e      rows whose selected set differs between "kernel logits + kernel top-k" and "reference logits + torch.topk", and the largest
           score gap of a differing index to the cut (fp noise shows as a gap near 0)
  expand   rows where the Triton expansion differs from the torch expansion (same block indices); tokens selected at or behind the
           query's own position (must be 0: the selection is causal)
DECODE (``QSAIndexer.select_decode_tokens`` -- the answer's own tokens select through these): ``mqa.qsa_mqa_decode`` (TileLang, keys through a
compressed PAGE TABLE, ``fill_tail=False`` as the server calls it) <-> ``mqa.torch_qsa_mqa_decode``; ``fast_topk(row_starts=None)`` <->
``torch.topk`` over [0, length). The page table here is a random PERMUTATION of the physical pages (a table offset or a page-order slip
shows), the rows have different context lengths (a prompt end, mid-pages, one key short of a page). One ``QSAREF-DEC`` line per depth.
``QSAREF-VERDICT ok|DIFF`` closes the run. Not a pytest file; ONE process on ONE card next to the server (POST /vram/yield):

    CUDA_VISIBLE_DEVICES=<card> PYTHONPATH=python python test/registered/kernel/qsa/probe_qsa_auswahl_referenz_1201.py [--depths 65536,262144]

Fremdprojekte: nothing new -- the references are the tree's own (SGLang lineage, Apache-2.0); torch.topk is the arbiter of the selection.
"""

from __future__ import annotations

import argparse
import time

import torch

HEADS, DIM, RATIO, TOKEN_TOPK = 8, 128, 4, 2048
TOPK = TOKEN_TOPK // RATIO


def case(depth: int, rows: int, where: str, base: int, seed: int):
    """One request of ``depth`` tokens whose compressed keys sit at pool slots [base, base + depth // RATIO). ``where`` = end | middle:
    the block's query positions. Row i at position p sees the complete groups before it: (p + 1) // RATIO keys."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    keys = depth // RATIO
    q = torch.randn(rows, HEADS, DIM, generator=g).to("cuda", torch.bfloat16)
    k = torch.randn(base + keys, 1, DIM, generator=g).to("cuda", torch.bfloat16)
    last = depth - 1 if where == "end" else depth // 2 + rows // 2
    pos = (last - (rows - 1) + torch.arange(rows, device="cuda")).to(torch.int64)
    starts = torch.full((rows,), base, dtype=torch.int32, device="cuda")
    ends = (base + ((pos + 1) // RATIO).clamp_(min=1, max=keys)).to(torch.int32)
    seqlen = torch.full((rows,), depth, dtype=torch.int64, device="cuda")
    return q, k, starts, ends, pos, seqlen


def ref_logits(M, q, k, starts, ends, step: int = 32) -> torch.Tensor:
    out = torch.empty((q.shape[0], k.shape[0]), dtype=torch.float32, device=q.device)
    for a in range(0, q.shape[0], step):
        out[a:a + step] = M.torch_qsa_mqa_prefill(q[a:a + step], k, starts[a:a + step], ends[a:a + step])
    return out


def ref_topk(logits: torch.Tensor, starts: torch.Tensor, ends: torch.Tensor) -> torch.Tensor:
    """The reference path of ``kernel.qsa_fast_topk`` (its CPU branch), on the card: relative indices, -1 padded."""
    out = torch.full((logits.shape[0], TOPK), -1, dtype=torch.int32, device=logits.device)
    for r in range(logits.shape[0]):
        s, n = int(starts[r]), int(ends[r]) - int(starts[r])
        w = min(n, TOPK)
        if w:
            out[r, :w] = torch.topk(logits[r, s:s + n], w).indices.to(torch.int32)
    return out


def set_diff(a: torch.Tensor, b: torch.Tensor):
    """Rows whose index SETS differ, and per such row the symmetric difference (a list of (row, tensor of indices))."""
    sa, sb = a.sort(dim=1).values, b.sort(dim=1).values
    bad = (sa != sb).any(dim=1).nonzero().flatten().tolist()
    out = []
    for r in bad:
        x, y = set(sa[r].tolist()), set(sb[r].tolist())
        out.append((r, torch.tensor(sorted((x ^ y) - {-1}), device=a.device, dtype=torch.long)))
    return out


def run_case(M, K, PK, depth: int, rows: int, where: str, base: int, seed: int) -> bool:
    q, k, starts, ends, pos, seqlen = case(depth, rows, where, base, seed)
    t0 = time.perf_counter()
    lk = M.qsa_mqa_prefill(q, k, starts, ends)                      # the serving entry (grid by qsa/prefill_tiling)
    torch.cuda.synchronize()
    ms_k = (time.perf_counter() - t0) * 1e3
    lr = ref_logits(M, q, k, starts, ends)
    cols = torch.arange(k.shape[0], device="cuda").unsqueeze(0)
    valid = (cols >= starts.unsqueeze(1)) & (cols < ends.unsqueeze(1))
    fin_k, fin_r = torch.isfinite(lk), torch.isfinite(lr)
    # outside the valid range the kernel's fill is whatever the top-k never reads; inside both must be finite
    bad_valid = int((valid & ~(fin_k & fin_r)).sum())
    d = torch.where(valid, (lk - lr).abs(), torch.zeros_like(lk))
    dmax = float(d.max())
    spread = float(torch.where(valid, lr, torch.zeros_like(lr)).amax(dim=1).mean() - torch.where(valid, lr, torch.full_like(lr, 1e30)).amin(dim=1).mean())
    # 2. the top-k over the SAME (kernel) logits
    ik = K.qsa_fast_topk(lk, starts, ends, topk=TOPK)
    lk_masked = torch.where(valid, lk, torch.full_like(lk, -float("inf")))
    ir = ref_topk(lk_masked, starts, ends)
    n_valid = (ends - starts).to(torch.int64)
    oob = int(((ik >= n_valid.unsqueeze(1)) | (ik < -1)).sum())
    dup = 0
    for r in range(rows):
        v = ik[r][ik[r] >= 0]
        dup += int(v.numel() - torch.unique(v).numel())
    short = int(((ik >= 0).sum(dim=1) != torch.minimum(n_valid, torch.tensor(TOPK, device="cuda"))).sum())
    diffs = set_diff(ik, ir)
    real_rows, tie_idx, real_idx = 0, 0, 0
    for r, idx in diffs:
        s = int(starts[r])
        kth = torch.topk(lk_masked[r, s:s + int(n_valid[r])], min(int(n_valid[r]), TOPK)).values[-1]
        at_cut = lk[r, s + idx] == kth
        tie_idx += int(at_cut.sum())
        real_idx += int((~at_cut).sum())
        real_rows += int(bool((~at_cut).any()))
    # e2e: reference logits + torch.topk against the kernel path
    ie = ref_topk(lr, starts, ends)
    e2e = set_diff(ik, ie)
    gap = 0.0
    for r, idx in e2e:
        s = int(starts[r])
        kth = torch.topk(lr[r, s:s + int(n_valid[r])], min(int(n_valid[r]), TOPK)).values[-1]
        gap = max(gap, float((lr[r, s + idx] - kth).abs().max()))
    # 3. the expansion (after the serving sort)
    blocks = PK.sort_block_indices(ik) if PK is not None else ik.sort(dim=1).values
    ek = K.expand_qsa_block_indices(blocks, pos, seqlen, compress_ratio=RATIO, token_topk=TOKEN_TOPK)
    er = K.torch_expand_qsa_block_indices(blocks, pos, seqlen, compress_ratio=RATIO, token_topk=TOKEN_TOPK)
    exp_bad = int((ek != er).any(dim=1).sum())
    acausal = int(((ek > pos.unsqueeze(1)) & (ek >= 0)).sum())
    behind_groups = int(((ek >= ((pos + 1) // RATIO * RATIO + RATIO - 1).unsqueeze(1)) & (ek >= 0)).sum())
    ok = (bad_valid == 0 and dmax <= max(1e-2, 2e-3 * max(spread, 1.0)) and oob == 0 and dup == 0 and short == 0 and real_rows == 0
          and gap <= max(1e-2, 2e-3 * max(spread, 1.0)) and exp_bad == 0 and acausal == 0)
    print(f"QSAREF depth={depth} keys={depth // RATIO} rows={rows} where={where} base={base} kernel_ms={ms_k:.1f} | logits maxabs={dmax:.5f} "
          f"spread={spread:.2f} invalid_cells={bad_valid} | topk rows_diff={len(diffs)} real_rows={real_rows} tie_idx={tie_idx} real_idx={real_idx} "
          f"oob={oob} dup={dup} short_rows={short} | e2e rows_diff={len(e2e)} max_gap_to_cut={gap:.5f} | expand rows_diff={exp_bad} "
          f"acausal={acausal} beyond_tail={behind_groups} | {'ok' if ok else 'DIFF'}", flush=True)
    del lk, lr, lk_masked, d, valid, cols
    torch.cuda.empty_cache()
    return ok


PAGE = 16                      # compressed keys a page (64 tokens a KV page / RATIO)


def run_decode(M, K, PK, depth: int, rows: int, seed: int) -> bool:
    """``rows`` decode rows (one request each, as a decode batch) over a pool of compressed pages laid out in random physical order."""
    from flliper.kernels.ops.elementwise.fast_topk import fast_topk

    g = torch.Generator(device="cpu").manual_seed(seed)
    keys = depth // RATIO
    n_pages = -(-keys // PAGE)
    phys = n_pages + 37                                              # more physical pages than the request uses
    k_cache = torch.randn(phys, PAGE, 1, DIM, generator=g).to("cuda", torch.bfloat16)
    q = torch.randn(rows, HEADS, DIM, generator=g).to("cuda", torch.bfloat16)
    table = torch.stack([torch.randperm(phys, generator=g)[:n_pages] for _ in range(rows)]).to("cuda", torch.int32)
    # context lengths: the full prefix, one key short, mid-page, a page boundary, half the prefix ... (a decode row sees [0, length))
    cand = [keys, keys - 1, keys - PAGE // 2, keys - PAGE, keys // 2 + 3, max(TOPK + 5, keys // 3), keys - 3 * PAGE - 1, keys - 2]
    lens = torch.tensor([cand[i % len(cand)] for i in range(rows)], dtype=torch.int32, device="cuda")
    max_len = n_pages * PAGE
    t0 = time.perf_counter()
    lk = M.qsa_mqa_decode(q, k_cache, table, lens, max_len, fill_tail=False)
    torch.cuda.synchronize()
    ms_k = (time.perf_counter() - t0) * 1e3
    lr = torch.empty_like(lk)
    for a in range(0, rows, 2):
        lr[a:a + 2] = M.torch_qsa_mqa_decode(q[a:a + 2], k_cache, table[a:a + 2], lens[a:a + 2], max_len)
    cols = torch.arange(max_len, device="cuda").unsqueeze(0)
    valid = cols < lens.unsqueeze(1)
    bad_valid = int((valid & ~(torch.isfinite(lk) & torch.isfinite(lr))).sum())
    dmax = float(torch.where(valid, (lk - lr).abs(), torch.zeros_like(lk)).max())
    spread = float(torch.where(valid, lr, torch.zeros_like(lr)).amax(dim=1).mean())
    ik = fast_topk(lk, lens, topk=TOPK, row_starts=None)
    zero = torch.zeros_like(lens)
    lk_masked = torch.where(valid, lk, torch.full_like(lk, -float("inf")))
    ir = ref_topk(lk_masked, zero, lens)
    n_valid = lens.to(torch.int64)
    oob = int(((ik >= n_valid.unsqueeze(1)) | (ik < -1)).sum())
    dup = sum(int(v.numel() - torch.unique(v).numel()) for v in (ik[r][ik[r] >= 0] for r in range(rows)))
    diffs = set_diff(ik, ir)
    real_rows = tie_idx = 0
    for r, idx in diffs:
        kth = torch.topk(lk_masked[r, :int(n_valid[r])], min(int(n_valid[r]), TOPK)).values[-1]
        at_cut = lk[r, idx] == kth
        tie_idx += int(at_cut.sum())
        real_rows += int(bool((~at_cut).any()))
    e2e = set_diff(ik, ref_topk(lr, zero, lens))
    gap = 0.0
    for r, idx in e2e:
        kth = torch.topk(lr[r, :int(n_valid[r])], min(int(n_valid[r]), TOPK)).values[-1]
        gap = max(gap, float((lr[r, idx] - kth).abs().max()))
    # a decode row at the position right behind its visible keys (the answer's token): length complete groups + 0..3 tail tokens
    pos = (n_valid * RATIO + torch.arange(rows, device="cuda") % RATIO - 1).clamp_(min=0)
    seqlen = pos + 1
    blocks = PK.sort_block_indices(ik) if PK is not None else ik.sort(dim=1).values
    ek = K.expand_qsa_block_indices(blocks, pos, seqlen, compress_ratio=RATIO, token_topk=TOKEN_TOPK)
    er = K.torch_expand_qsa_block_indices(blocks, pos, seqlen, compress_ratio=RATIO, token_topk=TOKEN_TOPK)
    exp_bad = int((ek != er).any(dim=1).sum())
    acausal = int(((ek > pos.unsqueeze(1)) & (ek >= 0)).sum())
    tol = max(1e-2, 2e-3 * max(spread, 1.0))
    ok = bad_valid == 0 and dmax <= tol and oob == 0 and dup == 0 and real_rows == 0 and gap <= tol and exp_bad == 0 and acausal == 0
    print(f"QSAREF-DEC depth={depth} keys={keys} pages={n_pages} rows={rows} table=permuted kernel_ms={ms_k:.1f} | logits maxabs={dmax:.5f} "
          f"top={spread:.2f} invalid_cells={bad_valid} | topk rows_diff={len(diffs)} real_rows={real_rows} tie_idx={tie_idx} oob={oob} dup={dup} | "
          f"e2e rows_diff={len(e2e)} max_gap_to_cut={gap:.5f} | expand rows_diff={exp_bad} acausal={acausal} | {'ok' if ok else 'DIFF'}", flush=True)
    del lk, lr, lk_masked, valid, cols, k_cache
    torch.cuda.empty_cache()
    return ok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--depths", default="65536,262144,524288,1048576")
    ap.add_argument("--rows", type=int, default=256)
    ap.add_argument("--seed", type=int, default=1201)
    ap.add_argument("--decode-rows", type=int, default=8)
    args = ap.parse_args()
    from flliper.srt.layers.attention.qsa import kernel as K
    from flliper.srt.layers.attention.qsa import mqa as M

    try:
        from flliper.srt.layers.attention.qsa import phase_kernels as PK
    except Exception:  # noqa: BLE001 -- an image without the serving sort: a plain sort
        PK = None
    free, total = torch.cuda.mem_get_info()
    print(f"QSAREF-RUN device={torch.cuda.get_device_name()} free_mib={free >> 20} total_mib={total >> 20} tilelang={M.HAS_TILELANG} heads={HEADS} "
          f"dim={DIM} ratio={RATIO} block_topk={TOPK} token_topk={TOKEN_TOPK} rows={args.rows} sorted={'serving' if PK is not None else 'plain'}",
          flush=True)
    ok, n = True, 0
    for depth in [int(x) for x in args.depths.split(",") if x]:
        for where in ("end", "middle"):
            for base in (0, 4096):
                n += 1
                try:
                    ok = run_case(M, K, PK, depth, args.rows, where, base, args.seed + n) and ok
                except Exception as exc:  # noqa: BLE001 -- named, the run goes on
                    ok = False
                    print(f"QSAREF depth={depth} where={where} base={base} RAISED {type(exc).__name__}: {str(exc)[:300]}", flush=True)
    for depth in [int(x) for x in args.depths.split(",") if x]:
        n += 1
        try:
            ok = run_decode(M, K, PK, depth, args.decode_rows, args.seed + 100 + n) and ok
        except Exception as exc:  # noqa: BLE001 -- named, the run goes on
            ok = False
            print(f"QSAREF-DEC depth={depth} RAISED {type(exc).__name__}: {str(exc)[:300]}", flush=True)
    print(f"QSAREF-VERDICT {'ok' if ok else 'DIFF'} cases={n}", flush=True)


if __name__ == "__main__":
    main()
