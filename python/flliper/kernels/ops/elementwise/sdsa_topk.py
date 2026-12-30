"""The SDSA indexer's top-k with the page-table gather fused (nemochonk-1221, line experten, task d).

The decode
round's indexer spent ~1.43 ms a round: 0.634 ms in the top-2048 (torch.topk's radix / sort kernels, 320 launches), 0.48 ms in the reduce /
gather / index / where of the two-stage exact top-k (``models.mistral_large_5.index_topk``) and the post-processing (dead test, ``where``,
the page-table gather), 0.31 ms prep. The kernel (``jit_kernel/csrc/elementwise/sdsa_topk.cuh``: Basalt v0.1.0's selection, MIT) takes a
row's k best causal keys by a 32-bit order-key radix select in three passes (11 + 11 + 10 bits), a tie at the k-th key to the LOWER
position, and writes the page-table SLOTS of the picks in ascending position order (-1 behind a row's causal keys) -- one launch a row
below 32768 keys, the chunked select of Basalt's ``top_chunks`` rule above (chunk -> [group ->] merge).

Against today's selection (named, ``SELECTION_NOTE``): the SET of picks is the one ``torch.topk`` over the causal keys gives, ties at the
k-th key to the lower position (torch's radix select collects the equal keys in index order); today's two-stage ``index_topk`` breaks such a
tie by its tile order (the k best tiles by their maxima, then their keys in that order), so where the k-th key is tied across tiles the two
can differ by which of the tied positions is taken -- not by score. The ORDER of the picks is ascending position (today: descending
score), so the attention sums its rows in another order (float rounding, not the set).

``FLLIPER_ML5_SDSA_TOPK`` (default ON; 0 = today's ``index_topk`` + the torch post-processing). A boot selftest
(``selftest``) holds the kernel against :func:`sdsa_topk_ref` on random and tie-rich rows; a difference stops the boot.
"""

from __future__ import annotations

import os
from typing import Optional, Sequence, Tuple

import numpy as np
import torch

#: Basalt's thresholds (sdsa_topk.cuh kTopChunkKeys / kTopChunkMinKeys / kTopMaxChunks, sdsa.cu kTopMergeFan)
TOP_CHUNK_KEYS = 8192
TOP_CHUNK_MIN_KEYS = 32768
TOP_MAX_CHUNKS = 64
TOP_MERGE_FAN = 8

SWITCH_ENV = "FLLIPER_ML5_SDSA_TOPK"

SELECTION_NOTE = ("the set of torch.topk over the causal keys, a tie at the k-th key to the lower position (today's two-stage index_topk "
                  "takes a tied k-th key by tile order); picks in ascending position order (today: descending score)")


def on() -> bool:
    """FLLIPER_ML5_SDSA_TOPK (default ON, new features on); 0 = today's index_topk + the torch post-processing."""
    return str(os.environ.get(SWITCH_ENV, "1")).strip() not in ("0", "false", "no", "off")


_MODULE: dict = {}


def _module():
    """The JIT module (one per process; the build is cached on disk by the source hash)."""
    mod = _MODULE.get("m")
    if mod is None:
        from flliper.kernels.jit.utils import load_jit

        mod = load_jit("sdsa_topk", cuda_files=["elementwise/sdsa_topk.cuh"],
                       cuda_wrappers=[("rows", "SdsaTopKKernel::rows"), ("chunks", "SdsaTopKKernel::chunks"),
                                      ("merge", "SdsaTopKKernel::merge"), ("group", "SdsaTopKKernel::group"),
                                      ("merge_groups", "SdsaTopKKernel::merge_groups")])
        _MODULE["m"] = mod
    return mod


def plan(rows: int, k: int, width: int, sms: int) -> Tuple[int, int]:
    """(chunks, chunk) by Basalt's ``top_chunks`` / ``idx_topk``: below ``TOP_CHUNK_MIN_KEYS`` keys one block a row (1, 0); else
    min(keys / max(8192, k), SMs / rows, 64) chunks of a 1024-multiple width -- one block a row when that is < 2 chunks or a chunk is
    narrower than k."""
    if width < TOP_CHUNK_MIN_KEYS:
        return 1, 0
    min_chunk = max(TOP_CHUNK_KEYS, int(k))
    by_keys = (int(width) + min_chunk - 1) // min_chunk
    chunks = max(1, min(by_keys, int(sms) // max(int(rows), 1), TOP_MAX_CHUNKS))
    if chunks < 2:
        return 1, 0
    chunk = ((int(width) + chunks - 1) // chunks + 1023) // 1024 * 1024
    if chunk < int(k):
        return 1, 0
    return chunks, chunk


_SMS: dict = {}


def _sms(device: torch.device) -> int:
    key = (device.type, device.index)
    v = _SMS.get(key)
    if v is None:
        v = int(torch.cuda.get_device_properties(device).multi_processor_count)
        _SMS[key] = v
    return v


def sdsa_topk_slots(scores: torch.Tensor, pos: torch.Tensor, page: Optional[torch.Tensor], k: int, prow: Optional[torch.Tensor] = None,
                    pb: int = 0, _poison: Optional[int] = None, out: Optional[torch.Tensor] = None) -> torch.Tensor:
    """[B, k] int32: row b's k best causal keys of ``scores`` [B, L] float32 (positions 0 .. pos[b], clamped to L; ties to the lower
    position) as the slots ``page`` [L] int32 holds for them (``page`` None: the positions), in ascending position order, -1 behind; a row
    with <= k causal keys takes all of them. ``pos`` [B] int32. Shapes depend on (B, L, k) only: a recording replays it.

    ``prow`` (v100 p3, as Basalt's decode does): the TABLE form -- ``page`` is the runtime's
    whole page table int32 [rows, >= L] (``req_to_token``, contiguous) and the request's row is ``prow[pb]`` (``req_pool_indices``, int64,
    on the device). The kernels read that row in place through ``prow[pb:pb + 1]``: in a captured pass a view into the capture's static
    buffer, so its address holds across replays (never a tensor made a step). An int32 ``prow`` is refused by name -- read as int64 it
    would name a wrong row, not fail. Without ``prow`` everything is as before (bit for bit).

    ``out`` (nemochonk-1222 d1): the int32 [B, k] rows the picks are written into (the staged prefill's picks of the request, a row slice of
    them: contiguous) -- no [B, k] tensor a step and no copy after it. Returned."""
    b_n, width = int(scores.shape[0]), int(scores.shape[1])
    if out is not None and (out.dtype != torch.int32 or tuple(out.shape) != (b_n, int(k)) or not out.is_contiguous()
                            or out.device != scores.device):
        raise ValueError(f"sdsa_topk_slots: out {out.dtype} {tuple(out.shape)} on {out.device} for [{b_n}, {int(k)}] int32 picks on "
                         f"{scores.device} (contiguous)")
    if prow is not None:
        if page is None or page.dtype != torch.int32 or page.dim() != 2 or not page.is_contiguous() or int(page.shape[1]) < width:
            raise ValueError(f"sdsa_topk_slots: the table form needs the contiguous int32 page table [rows, >= {width}], got "
                             f"{None if page is None else (page.dtype, tuple(page.shape), page.is_contiguous())}")
        if prow.dtype != torch.int64 or prow.dim() != 1 or not 0 <= int(pb) < int(prow.shape[0]):
            raise ValueError(f"sdsa_topk_slots: prow must be the int64 row indices [requests] and pb one of them, got {prow.dtype} "
                             f"{tuple(prow.shape)} pb={pb} (an int32 buffer read as int64 names a wrong row)")
    if scores.device.type != "cuda":
        # off the card (a CPU run, a test's tensor that only SAYS is_cuda): the exact reference, the same selection
        row = page if prow is None else page[int(prow[int(pb)])]
        ref = sdsa_topk_ref(scores, pos, row, int(k)).to(scores.device)
        if out is None:
            return ref
        out.copy_(ref)
        return out
    if out is None:
        out = torch.empty((b_n, int(k)), dtype=torch.int32, device=scores.device)
    if b_n == 0:
        return out
    mod = _module()
    if prow is not None:
        pg, pr, pstride = page.view(-1), prow[int(pb): int(pb) + 1], int(page.stride(0))
    else:
        pg = page if page is not None else torch.empty((0,), dtype=torch.int32, device=scores.device)
        pr, pstride = torch.empty((0,), dtype=torch.int64, device=scores.device), 0
    chunks, chunk = plan(b_n, int(k), width, _sms(scores.device))
    if chunks < 2:
        mod.rows(scores, pos, pg, out, pr, pstride)
        return out
    cand = torch.empty((b_n, chunks, int(k)), dtype=torch.uint64, device=scores.device)
    # v100 p3 (f): the stages read only entries the stage
    # before wrote -- merge count[r, used - 1], group count[r, c1 - 1] (c1 <= used), merge_groups gcount[r, used_groups - 1]; chunk / group
    # write every (row, chunk / group) that starts below the row's causal length once it has more than k keys, a row with <= k keys reads
    # none (fill_all) -- so no fill (two launches a call: 128 a bs8 round). ``_poison`` (the boot self-test only) fills them with a value
    # that changes the picks wherever an unwritten entry were read, without reading past a chunk's k candidates.
    count = torch.empty((b_n, chunks), dtype=torch.int32, device=scores.device)
    if _poison is not None:
        count.fill_(int(_poison))
    mod.chunks(scores, pos, cand, count, int(chunk))
    if chunks > TOP_MERGE_FAN:
        groups = (chunks + TOP_MERGE_FAN - 1) // TOP_MERGE_FAN
        gcand = torch.empty((b_n, groups, int(k)), dtype=torch.uint64, device=scores.device)
        gcount = torch.empty((b_n, groups), dtype=torch.int32, device=scores.device)
        if _poison is not None:
            gcount.fill_(int(_poison))
        mod.group(pos, cand, count, gcand, gcount, width, int(chunk))
        mod.merge_groups(pos, gcand, gcount, pg, out, width, int(chunk), pr, pstride)
    else:
        mod.merge(pos, cand, count, pg, out, width, int(chunk), pr, pstride)
    return out


def order_keys(x: torch.Tensor) -> torch.Tensor:
    """The kernel's 32-bit order key of float32 ``x`` as int64 (0 .. 2**32 - 1): the bit pattern with the sign bit set for x >= +0 and all
    bits flipped for x < 0 -- larger float, larger key; -0 below +0; NaN by its bits."""
    u = x.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    neg = (u & 0x80000000) != 0
    return torch.where(neg, (~u) & 0xFFFFFFFF, u | 0x80000000)


def sdsa_topk_ref(scores: torch.Tensor, pos: torch.Tensor, page: Optional[torch.Tensor], k: int) -> torch.Tensor:
    """:func:`sdsa_topk_slots` in numpy on the CPU, exact: per row the k largest order keys of its causal keys, a tie to the lower position,
    sorted by position, mapped through ``page``. The selftest's and the tests' reference."""
    sc = scores.detach().float().cpu()
    p = pos.detach().cpu().to(torch.int64).numpy()
    pg = None if page is None else page.detach().cpu().to(torch.int64).numpy()
    b_n, width = int(sc.shape[0]), int(sc.shape[1])
    keys = order_keys(sc).numpy()
    out = np.full((b_n, int(k)), -1, dtype=np.int64)
    for b in range(b_n):
        n = int(min(max(int(p[b]) + 1, 0), width))
        if n <= int(k):
            sel = np.arange(n, dtype=np.int64)
        else:
            kk = keys[b, :n]
            order = np.lexsort((np.arange(n, dtype=np.int64), (0xFFFFFFFF - kk)))      # key descending, then position ascending
            sel = np.sort(order[: int(k)])
        out[b, : len(sel)] = sel if pg is None else pg[sel]
    return torch.from_numpy(out.astype(np.int32))


def selftest(device: torch.device, k: int = 2048, widths: Sequence[int] = (3000, 6000, 20000, 40000, 70000), rows: int = 4) -> str:
    """The kernel against :func:`sdsa_topk_ref` on ``rows`` rows of each width (every entry point: one block a row, the register-cached
    stage, the chunked select with and without the group level), random keys with a planted tie at the k-th key, a row with fewer causal
    keys than k, through a shuffled page table and without one. -> one line; raises on the first difference (the boot stops).
    v100 p3: and the TABLE form (``prow``) in the same boot -- the shuffled page as row 2 of a [3, width + 7] table (a row stride that is
    not the width), the request's entry ``prow[1] = 2``: the same slots as through the copied row; the table's row 0 must NOT give them
    (the comparison sees a wrong row). The host cannot read *prow without a sync -- this is where the row is checked."""
    g = torch.Generator(device="cpu").manual_seed(1221)
    parts = []
    for width in widths:
        sc = torch.randn(rows, width, generator=g, dtype=torch.float32)
        sc[0, : width // 2] = torch.round(sc[0, : width // 2] * 4) / 4          # many equal keys: ties straddle the k-th place
        sc[1, 100:110] = sc[1].max()                                             # equal maxima
        pos = torch.tensor([width - 1, width // 2, min(width - 1, k // 2), width - 3][:rows], dtype=torch.int32)
        page = torch.randperm(width, generator=g).to(torch.int32)
        for pg in (page, None):
            got = sdsa_topk_slots(sc.to(device), pos.to(device), None if pg is None else pg.to(device), k).cpu()
            want = sdsa_topk_ref(sc, pos, pg, k)
            if not torch.equal(got, want):
                bad = (got != want).any(dim=1).nonzero().flatten().tolist()
                raise RuntimeError(f"SDSA-TOPK SELFTEST width {width} {'slots' if pg is not None else 'positions'}: rows {bad} differ from "
                                   f"the exact reference ({SWITCH_ENV}=0 is today's index_topk)")
        table = torch.randint(0, 1 << 30, (3, width + 7), generator=g, dtype=torch.int32)
        table[2, :width] = page
        table_d, prow_d = table.to(device), torch.tensor([0, 2, 1], dtype=torch.int64).to(device)
        want = sdsa_topk_ref(sc, pos, page, k)
        got = sdsa_topk_slots(sc.to(device), pos.to(device), table_d, k, prow=prow_d, pb=1).cpu()
        if not torch.equal(got, want):
            bad = (got != want).any(dim=1).nonzero().flatten().tolist()
            raise RuntimeError(f"SDSA-TOPK SELFTEST width {width} table form (row 2 of a [3, {width + 7}] table): rows {bad} differ from the "
                               f"copied row")
        if torch.equal(sdsa_topk_slots(sc.to(device), pos.to(device), table_d, k, prow=prow_d, pb=0).cpu(), want):
            raise RuntimeError(f"SDSA-TOPK SELFTEST width {width} table form: row 0 of the table gives the slots of row 2 -- the comparison "
                               f"does not see the row it reads")
        chunks, chunk = plan(rows, k, width, _sms(device))
        if chunks >= 2:
            # v100 p3 (f): count / gcount are torch.empty -- with every entry filled first by a poison (k // 2: never more candidates than a
            # chunk holds) the picks are the reference's, and a count the stage did NOT write (the last used chunk / group of row 0, poisoned
            # after the stage, as a chunk kernel that skipped it would leave it) must change them: the comparison sees a missing write
            poison = int(k) // 2
            got = sdsa_topk_slots(sc.to(device), pos.to(device), page.to(device), k, _poison=poison).cpu()
            want = sdsa_topk_ref(sc, pos, page, k)
            if not torch.equal(got, want):
                bad = (got != want).any(dim=1).nonzero().flatten().tolist()
                raise RuntimeError(f"SDSA-TOPK SELFTEST width {width}: with count / gcount poisoned ({poison}) before the stages rows {bad} "
                                   f"differ -- a stage reads an entry the stage before did not write")
            if _missed_count_changes(sc.to(device), pos.to(device), page.to(device), k, chunks, chunk, poison, want):
                raise RuntimeError(f"SDSA-TOPK SELFTEST width {width}: a count the chunk stage did not write leaves row 0's picks as they "
                                   f"are -- the poisoned comparison would not see a missing write")
        parts.append(f"{width}:{plan(rows, k, width, _sms(device))}")
    return (f"k={k} rows={rows} widths {' '.join(parts)} (chunks, chunk) -- exact against the reference, slots and positions; the table "
            f"form (the page table read in place, row index != 0) = the copied row; count / gcount unfilled (poisoned: the same picks, a "
            f"missing write seen)")


def _missed_count_changes(sc, pos, page, k, chunks, chunk, poison, want) -> bool:
    """The power of the poisoned comparison (v100 p3 f, experten):
    the stages run by hand, row 0's count of its last used chunk (or, with the group level, its gcount of the last used group)
    set back to the poison after the stage that writes it -- True when row 0's picks are then still the reference's (the check is blind)."""
    mod = _module()
    b_n, width = int(sc.shape[0]), int(sc.shape[1])
    n0 = min(max(int(pos[0]) + 1, 0), width)
    used = (n0 + chunk - 1) // chunk
    if n0 <= int(k) or used < 1:
        return False                                                            # row 0 takes all its keys: nothing to miss
    pr = torch.empty((0,), dtype=torch.int64, device=sc.device)
    cand = torch.empty((b_n, chunks, int(k)), dtype=torch.uint64, device=sc.device)
    count = torch.full((b_n, chunks), int(poison), dtype=torch.int32, device=sc.device)
    out = torch.empty((b_n, int(k)), dtype=torch.int32, device=sc.device)
    mod.chunks(sc, pos, cand, count, int(chunk))
    if chunks > TOP_MERGE_FAN:
        groups = (chunks + TOP_MERGE_FAN - 1) // TOP_MERGE_FAN
        gcand = torch.empty((b_n, groups, int(k)), dtype=torch.uint64, device=sc.device)
        gcount = torch.full((b_n, groups), int(poison), dtype=torch.int32, device=sc.device)
        mod.group(pos, cand, count, gcand, gcount, width, int(chunk))
        gcount[0, (used + TOP_MERGE_FAN - 1) // TOP_MERGE_FAN - 1] = int(poison)   # as a group stage that skipped it
        mod.merge_groups(pos, gcand, gcount, page, out, width, int(chunk), pr, 0)
    else:
        count[0, used - 1] = int(poison)                                        # as a chunk stage that skipped it
        mod.merge(pos, cand, count, page, out, width, int(chunk), pr, 0)
    return torch.equal(out[0].cpu(), want[0])
