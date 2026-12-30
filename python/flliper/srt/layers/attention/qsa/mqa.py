"""Weight-free TileLang MQA operators for the simple QSA indexer;
the torch implementations are the fallback and the reference."""

import math
from typing import Optional

import torch

try:
    import flashinfer.comm  # noqa: F401
except ImportError:
    pass

try:
    import tilelang
    from tilelang import language as T

    HAS_TILELANG = True
except ImportError:
    tilelang = None
    T = None
    HAS_TILELANG = False


def _logits_buffer(rows: int, cols: int, device, fill: Optional[float]) -> torch.Tensor:
    """formhp-pfcreep-1031: the fp32 logits [rows, cols] (cols = compressed keys / model length: the CONTEXT, not the rows) filled
    with ``fill`` -- inside a Form B prefill pass that runs in the kept pass pool, carved from a power-of-two block
    (``formhp_pfpool.context_buffer``): a long prompt's chunks grow these logits by rows x rows bytes each and would strand one
    exact-size segment per chunk in the kept pool (AWQ boot 31.10. PFPOOL PASS id=38..42, +102..128 MiB per pass). Same values and
    strides; outside a pool pass exactly ``torch.zeros`` / ``torch.full`` as before.

    formhp-mqafill-1104: ``fill=None`` = no fill (``torch.empty``), for a caller whose every reader is bounded by the row's own
    length (the decode selection: the kernel writes every position < context_len, fast_topk reads only [0, length))."""
    try:
        from flliper.srt import formhp_pfpool as _pp
    except Exception:  # noqa: BLE001 -- no Form B module: the plain allocation
        _pp = None
    if _pp is not None:
        return _pp.context_buffer((rows, cols), torch.float32, device, fill)
    if fill is None:
        return torch.empty((rows, cols), dtype=torch.float32, device=device)
    if fill == 0.0:
        return torch.zeros((rows, cols), dtype=torch.float32, device=device)
    return torch.full((rows, cols), fill, dtype=torch.float32, device=device)


def _validate_q(q: torch.Tensor) -> None:
    if q.ndim != 3 or q.shape[1] <= 0 or q.shape[2] <= 0:
        raise ValueError(f"QSA requires q [tokens, heads, head_dim], got {q.shape}")


def _validate_k(k: torch.Tensor) -> None:
    if k.ndim != 3 or k.shape[1] != 1 or k.shape[2] <= 0:
        raise ValueError(f"QSA MQA requires k [tokens, 1, head_dim], got {k.shape}")


def torch_qsa_mqa_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    score_scale: Optional[float] = None,
) -> torch.Tensor:
    """Torch reference for packed, variable-length prefill MQA."""

    _validate_q(q)
    _validate_k(k)
    if q.shape[-1] != k.shape[-1]:
        raise ValueError("QSA query and key head dimensions must match")
    scores = torch.einsum("mhd,nd->mnh", q.float(), k[:, 0].float())
    logits = torch.relu(scores).sum(dim=-1) / (score_scale or math.sqrt(q.shape[-1]))
    columns = torch.arange(k.shape[0], device=q.device).unsqueeze(0)
    valid = (columns >= row_starts.to(q.device).reshape(-1, 1)) & (
        columns < row_ends.to(q.device).reshape(-1, 1)
    )
    return logits.masked_fill(~valid, -float("inf"))


def _validate_decode_inputs(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    context_lens: torch.Tensor,
) -> None:
    _validate_q(q)
    if k_cache.ndim != 4 or k_cache.shape[2] != 1:
        raise ValueError(
            "QSA decode cache must be [pages, page_size, 1, head_dim], "
            f"got {tuple(k_cache.shape)}"
        )
    if k_cache.shape[-1] != q.shape[-1]:
        raise ValueError("QSA query and key head dimensions must match")
    if page_table.ndim != 2 or page_table.shape[0] != q.shape[0]:
        raise ValueError("QSA decode page table must have one row per query")
    if context_lens.numel() != q.shape[0]:
        raise ValueError("QSA decode context lengths must have one entry per query")


def torch_qsa_mqa_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    context_lens: torch.Tensor,
    max_model_len: int,
    score_scale: Optional[float] = None,
) -> torch.Tensor:
    """Torch reference for variable-length paged decode MQA."""

    _validate_decode_inputs(q, k_cache, page_table, context_lens)
    batch = q.shape[0]
    page_size = k_cache.shape[1]
    total = page_table.shape[1] * page_size
    gathered = k_cache[page_table.long().clamp_min(0).reshape(-1), :, 0].reshape(
        batch, total, q.shape[-1]
    )
    scores = torch.einsum("bhd,bnd->bnh", q.float(), gathered.float())
    scores = torch.relu(scores).sum(dim=-1) / (score_scale or math.sqrt(q.shape[-1]))
    positions = torch.arange(total, device=q.device).unsqueeze(0)
    scores.masked_fill_(
        positions >= context_lens.to(q.device).reshape(-1, 1), -float("inf")
    )
    logits = torch.full(
        (batch, max_model_len), -float("inf"), dtype=torch.float32, device=q.device
    )
    copy_len = min(total, max_model_len)
    if copy_len:
        logits[:, :copy_len] = scores[:, :copy_len]
    return logits


if HAS_TILELANG:

    @tilelang.jit(
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
            tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        }
    )
    def _tilelang_qsa_mqa_prefill_kernel(
        heads: int,
        head_dim: int,
        block_n: int = 64,
        block_q: int = 32,
        num_stages: int = 3,
        threads: int = 512,
    ):
        rows = T.dynamic("rows")
        keys = T.dynamic("keys")

        @T.prim_func
        def kernel(
            Q: T.Tensor([rows * heads, head_dim], T.bfloat16),  # type: ignore
            K: T.Tensor([keys, head_dim], T.bfloat16),  # type: ignore
            Logits: T.Tensor([rows, keys], T.float32),  # type: ignore
            Starts: T.Tensor([rows], T.int32),  # type: ignore
            Ends: T.Tensor([rows], T.int32),  # type: ignore
        ):
            with T.Kernel(T.ceildiv(rows, block_q), threads=threads) as bx:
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

                T.copy(Q[row_base * heads, 0], q_shared)
                for ni in T.Pipelined(
                    T.ceildiv(end_max - start_min, block_n), num_stages=num_stages
                ):
                    T.copy(K[start_min + ni * block_n, 0], k_shared)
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
                        Logits[row_base + qi, start_min + ni * block_n + n] = reduced[
                            n, qi
                        ]

        return kernel

    @tilelang.jit(
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
            tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        }
    )
    def _tilelang_qsa_mqa_prefill_split_kernel(
        heads: int,
        head_dim: int,
        block_n: int = 64,
        block_q: int = 32,
        num_stages: int = 3,
        threads: int = 512,
    ):
        """formhp-qsa-prefilltile-1201 (454): the arithmetic of ``_tilelang_qsa_mqa_prefill_kernel`` (same ``block_n`` key tiles at
        ``start_min + j * block_n``, same GEMM shape / policy / threads, same ReLU, head sum and write), on a grid of
        ``row groups x split`` thread blocks: CTA (b, s) walks the tiles ``s * stride .. s * stride + stride - 1`` of its row group's key
        range, stride = ceil(tiles / split). The row-only grid gave a launch ONE thread block per ``block_q`` rows, each walking every
        key: at 1M tokens (250 000 keys, 128 rows a launch in a 128 MiB workspace) 8 thread blocks on 170 SMs, 6.98 ms a launch, 16
        launches a 2048-row block; this grid 0.44 ms a launch with bit-identical logits (bench_qsa_prefill_tiling_1201.py, 5090).
        ``split`` is the length of the ``SplitTag`` tensor (a dynamic dim: one compile for every split); the copies are unconditional,
        so the tile loop stays pipelined like the row-only kernel's. See qsa/prefill_tiling.py for the grid's choice."""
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
                        Logits[row_base + qi, start_min + (first + ni) * block_n + n] = reduced[
                            n, qi
                        ]

        return kernel

    @tilelang.jit
    def _tilelang_qsa_mqa_mask_kernel(threads: int = 512, block_k: int = 4096):
        rows = T.dynamic("rows")
        keys = T.dynamic("keys")

        @T.prim_func
        def kernel(
            Logits: T.Tensor([rows, keys], T.float32),  # type: ignore
            Starts: T.Tensor([rows], T.int32),  # type: ignore
            Ends: T.Tensor([rows], T.int32),  # type: ignore
        ):
            with T.Kernel(rows, threads=threads) as bx:
                tx = T.thread_binding(0, threads, thread="threadIdx.x")
                for block in T.Pipelined(T.ceildiv(keys, block_k)):
                    for item in T.serial(block_k // threads):
                        column = block * block_k + item * threads + tx
                        if column < Starts[bx] or column >= Ends[bx]:
                            Logits[bx, column] = -T.infinity(T.float32)

        return kernel

    @tilelang.jit(
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
        }
    )
    def _tilelang_qsa_mqa_decode_kernel(
        heads: int,
        head_dim: int,
        page_size: int = 64,
        groups_per_cta: int = 1,
        num_stages: int = 3,
        threads: int = 128,
    ):
        # The MMA layout needs 64 GEMM rows; a compressed page has full_page // ratio,
        # so pages are packed as sub-pages of one 64-row tile.
        GROUP = 64
        assert GROUP % page_size == 0, page_size
        sub_pages = GROUP // page_size
        batch = T.dynamic("batch")
        pages = T.dynamic("pages")
        max_pages = T.dynamic("max_pages")
        max_model_len = T.dynamic("max_model_len")

        @T.prim_func
        def kernel(
            Q: T.Tensor([batch, 1, heads, head_dim], T.bfloat16),  # type: ignore
            KCache: T.Tensor([pages, page_size, 1, head_dim], T.bfloat16),  # type: ignore
            PageTable: T.Tensor([batch, max_pages], T.int32),  # type: ignore
            ContextLens: T.Tensor([batch], T.int32),  # type: ignore
            Logits: T.Tensor([batch, max_model_len], T.float32),  # type: ignore
            Scale: T.float32,
        ):
            with T.Kernel(
                batch,
                T.ceildiv(T.ceildiv(max_pages, sub_pages), groups_per_cta),
                threads=threads,
            ) as (bx, group_block):
                q_shared = T.alloc_shared([heads, head_dim], T.bfloat16)
                k_shared = T.alloc_shared([GROUP, head_dim], T.bfloat16)
                scores = T.alloc_fragment([GROUP, heads], T.float32)
                reduced = T.alloc_fragment([GROUP], T.float32)
                T.copy(Q[bx, 0, :, :], q_shared)
                context_len = ContextLens[bx]

                for gi in T.Pipelined(groups_per_cta, num_stages=num_stages):
                    group = group_block * groups_per_cta + gi
                    if group * GROUP < context_len:
                        # TileLang's pipeliner rejects dynamic loops around smem copies;
                        # unroll at the Python level instead.
                        for sp in range(sub_pages):
                            if (group * sub_pages + sp) * page_size < context_len:
                                T.copy(
                                    KCache[
                                        PageTable[bx, group * sub_pages + sp],
                                        :,
                                        0,
                                        :,
                                    ],
                                    k_shared[sp * page_size : (sp + 1) * page_size, :],
                                )
                        T.gemm(
                            k_shared,
                            q_shared,
                            scores,
                            transpose_B=True,
                            clear_accum=True,
                            policy=T.GemmWarpPolicy.FullCol,
                        )
                        for token, head in T.Parallel(GROUP, heads):
                            scores[token, head] = T.max(scores[token, head], 0.0)
                        T.reduce_sum(scores, reduced, dim=1, clear=True)
                        for token in T.Parallel(GROUP):
                            position = group * GROUP + token
                            if position < context_len:
                                Logits[bx, position] = reduced[token] / Scale

        return kernel

    @tilelang.jit(
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
        }
    )
    def _tilelang_qsa_mqa_decode_split_kernel(
        heads: int,
        head_dim: int,
        page_size: int = 64,
        num_stages: int = 2,
        threads: int = 128,
    ):
        """formhp-idxsplit-1104 (H2, decode-langkontext-1104 §3): the same per-group arithmetic as
        ``_tilelang_qsa_mqa_decode_kernel`` (same 64-row K tile from the same sub-pages, same GEMM shape / policy / threads, same
        ReLU, same head reduction, same division), only the CTA that owns a group changes. The grid is ``batch x split``
        (``split`` = the length of the ``SplitTag`` tensor, a dynamic dim: one compile for every split), and CTA (b, s) walks the
        row's LIVE groups s*stride .. s*stride+stride-1 with stride = ceil(ceil(context_len / 64) / split): the 1M page-table
        width of a captured graph no longer becomes rows x 4096 CTAs that each load Q before finding their group empty. Positions
        >= context_len stay unwritten (the bounded readers never look there, H4).

        NOT pipelined (review d2a-review-1104 (d), checked in the lowered CUDA for sm_120 and sm_86): the conditional sub-page copies
        keep TileLang 0.1.11 from emitting cp.async / multi-buffering, so ``T.Pipelined`` lowers to a plain loop that loads each K
        tile synchronously (``*(uint4*)`` global -> smem, one ``__syncthreads()`` per group); ``num_stages`` has no effect -- exactly
        like the old kernel, whose single group per CTA was not overlapped either. Latency hiding comes only from the resident CTAs
        per SM (18 KiB smem each). The split grid adds per-iteration index arithmetic with a division by the dynamic ``split``;
        on sm_86 the 64-bit page-table address computation lowers to a 64-bit integer division (``I2F.U64.RP`` + MUFU.RCP sequence)
        per iteration -- correct, its price at 1M depth is measured by bench_qsa_indexer_split_1104.py, not assumed. A pipelined
        variant (unconditional sub-page loads, TileLang's bounds checks zero-fill past the table) is a tuning lever for the GPU
        window, not built here."""
        GROUP = 64
        assert GROUP % page_size == 0, page_size
        sub_pages = GROUP // page_size
        batch = T.dynamic("batch")
        pages = T.dynamic("pages")
        max_pages = T.dynamic("max_pages")
        max_model_len = T.dynamic("max_model_len")
        split = T.dynamic("split")

        @T.prim_func
        def kernel(
            Q: T.Tensor([batch, 1, heads, head_dim], T.bfloat16),  # type: ignore
            KCache: T.Tensor([pages, page_size, 1, head_dim], T.bfloat16),  # type: ignore
            PageTable: T.Tensor([batch, max_pages], T.int32),  # type: ignore
            ContextLens: T.Tensor([batch], T.int32),  # type: ignore
            Logits: T.Tensor([batch, max_model_len], T.float32),  # type: ignore
            SplitTag: T.Tensor([split], T.int32),  # type: ignore
            Scale: T.float32,
        ):
            with T.Kernel(batch, split, threads=threads) as (bx, sx):
                q_shared = T.alloc_shared([heads, head_dim], T.bfloat16)
                k_shared = T.alloc_shared([GROUP, head_dim], T.bfloat16)
                scores = T.alloc_fragment([GROUP, heads], T.float32)
                reduced = T.alloc_fragment([GROUP], T.float32)
                context_len = ContextLens[bx]
                live_groups = T.ceildiv(T.max(context_len, 0), GROUP)
                stride = T.ceildiv(live_groups, split)
                first = sx * stride
                n_groups = T.max(0, T.min(stride, live_groups - first))
                T.copy(Q[bx, 0, :, :], q_shared)

                for gi in T.Pipelined(n_groups, num_stages=num_stages):
                    group = first + gi
                    # TileLang's pipeliner rejects dynamic loops around smem copies; unroll at the Python level.
                    for sp in range(sub_pages):
                        if (group * sub_pages + sp) * page_size < context_len:
                            T.copy(
                                KCache[
                                    PageTable[bx, group * sub_pages + sp],
                                    :,
                                    0,
                                    :,
                                ],
                                k_shared[sp * page_size : (sp + 1) * page_size, :],
                            )
                    T.gemm(
                        k_shared,
                        q_shared,
                        scores,
                        transpose_B=True,
                        clear_accum=True,
                        policy=T.GemmWarpPolicy.FullCol,
                    )
                    for token, head in T.Parallel(GROUP, heads):
                        scores[token, head] = T.max(scores[token, head], 0.0)
                    T.reduce_sum(scores, reduced, dim=1, clear=True)
                    for token in T.Parallel(GROUP):
                        position = group * GROUP + token
                        if position < context_len:
                            Logits[bx, position] = reduced[token] / Scale

        return kernel


    @tilelang.jit(
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
        }
    )
    def _tilelang_qsa_mqa_decode_grouped_kernel(
        heads: int,
        head_dim: int,
        page_size: int = 64,
        max_q: int = 8,
        num_stages: int = 2,
        threads: int = 128,
    ):
        """formhp-idxgroup-1105 (H3, decode-langkontext-1104 §5; interface mtp-basalt-entwurf-1104 §7.6): the verify rows of ONE
        request share one CTA row of the grid, so each K tile is read once per request instead of once per row (the 8 verify rows
        read the same pages: 8x the bytes). Request r owns rows QoIndptr[r] .. QoIndptr[r+1]-1 (at most ``max_q``, the constexpr
        bucket; ragged per request = M6's RaggedVerifyLayout, uniform 8 today); its rows share the page table (same request ->
        same req_to_token row), so the CTA reads PageTable at the request's first row. The Q tile is max_q x heads rows (N = 64 at
        8 x 8), one GEMM per 64-key group gives every row's scores, the head sum runs per row (reshape (64, max_q, heads), reduce
        over heads) -- the head-sum ORDER may differ from the per-row kernel (a computation-order question,
        not a precision one; the coherence gate decides). Groups: the split stride of the H2 kernel over the request's LONGEST
        row (ctx_max); each row writes only its own positions < ContextLens[row] -- past them the logits stay unwritten (H4: the
        readers are bounded by the same lengths). Rows past QoIndptr[r+1] (bucket padding) are neither written nor do they move
        ctx_max. Not pipelined, like both other decode kernels (conditional sub-page copies; see the split kernel's docstring)."""
        GROUP = 64
        assert GROUP % page_size == 0, page_size
        sub_pages = GROUP // page_size
        QH = max_q * heads
        rows = T.dynamic("rows")
        pages = T.dynamic("pages")
        max_pages = T.dynamic("max_pages")
        max_model_len = T.dynamic("max_model_len")
        split = T.dynamic("split")
        reqs1 = T.dynamic("reqs1")

        @T.prim_func
        def kernel(
            Q: T.Tensor([rows * heads, head_dim], T.bfloat16),  # type: ignore
            KCache: T.Tensor([pages, page_size, 1, head_dim], T.bfloat16),  # type: ignore
            PageTable: T.Tensor([rows, max_pages], T.int32),  # type: ignore
            ContextLens: T.Tensor([rows], T.int32),  # type: ignore
            QoIndptr: T.Tensor([reqs1], T.int32),  # type: ignore
            Logits: T.Tensor([rows, max_model_len], T.float32),  # type: ignore
            SplitTag: T.Tensor([split], T.int32),  # type: ignore
            Scale: T.float32,
        ):
            with T.Kernel(reqs1 - 1, split, threads=threads) as (rx, sx):
                q_shared = T.alloc_shared([QH, head_dim], T.bfloat16)
                k_shared = T.alloc_shared([GROUP, head_dim], T.bfloat16)
                scores = T.alloc_fragment([GROUP, QH], T.float32)
                scores_3d = T.reshape(scores, (GROUP, max_q, heads))
                reduced = T.alloc_fragment([GROUP, max_q], T.float32)
                q0 = QoIndptr[rx]
                nq = T.max(0, T.min(QoIndptr[rx + 1] - q0, max_q))
                ctx_max = T.alloc_var(T.int32)
                ctx_max = 0
                for qi in T.serial(max_q):
                    ctx_max = T.max(ctx_max, T.if_then_else(qi < nq, ContextLens[T.min(q0 + qi, rows - 1)], 0))
                live_groups = T.ceildiv(T.max(ctx_max, 0), GROUP)
                stride = T.ceildiv(live_groups, split)
                first = sx * stride
                n_groups = T.max(0, T.min(stride, live_groups - first))
                T.copy(Q[q0 * heads, 0], q_shared)

                for gi in T.Pipelined(n_groups, num_stages=num_stages):
                    group = first + gi
                    # TileLang's pipeliner rejects dynamic loops around smem copies; unroll at the Python level.
                    for sp in range(sub_pages):
                        if (group * sub_pages + sp) * page_size < ctx_max:
                            T.copy(
                                KCache[
                                    PageTable[q0, group * sub_pages + sp],
                                    :,
                                    0,
                                    :,
                                ],
                                k_shared[sp * page_size : (sp + 1) * page_size, :],
                            )
                    T.gemm(
                        k_shared,
                        q_shared,
                        scores,
                        transpose_B=True,
                        clear_accum=True,
                        policy=T.GemmWarpPolicy.FullCol,
                    )
                    for token, col in T.Parallel(GROUP, QH):
                        scores[token, col] = T.max(scores[token, col], 0.0)
                    T.reduce_sum(scores_3d, reduced, dim=-1, clear=True)
                    for token, qi in T.Parallel(GROUP, max_q):
                        position = group * GROUP + token
                        if qi < nq:
                            if position < ContextLens[q0 + qi]:
                                Logits[q0 + qi, position] = reduced[token, qi] / Scale

        return kernel


#: formhp-idxsplit-1104: one SplitTag tensor per (device, split), kept for the process -- a captured graph bakes its address
#: (rows-independent ints, a few bytes each; never cleared: freeing one under a live graph would hand a replay a stale pointer)
_SPLIT_TAGS: dict = {}
_SM_COUNT: dict = {}


def _split_tag(split: int, device) -> torch.Tensor:
    key = (str(device), int(split))
    tag = _SPLIT_TAGS.get(key)
    if tag is None:
        tag = torch.zeros(int(split), dtype=torch.int32, device=device)
        _SPLIT_TAGS[key] = tag
    return tag


def _sm_count(device) -> Optional[int]:
    key = str(device)
    if key not in _SM_COUNT:
        try:
            _SM_COUNT[key] = int(torch.cuda.get_device_properties(torch.device(device)).multi_processor_count)
        except Exception:  # noqa: BLE001 -- no device properties (CPU tests): the resolver's default
            _SM_COUNT[key] = None
    return _SM_COUNT[key]


def decode_grid(rows: int, max_pages: int, page_size: int, device=None) -> tuple:
    """(split, CTAs per layer) of the decode MQA for ``rows`` query rows over a ``max_pages``-wide page table: split 0 = the old
    rows x ceil(ceil(max_pages / sub_pages)) grid. Host ints only."""
    from flliper.srt.layers.attention.qsa import indexer_effect as _ie

    sub_pages = 64 // int(page_size)
    max_groups = -(-int(max_pages) // sub_pages)
    split = _ie.resolve_split(rows, max_groups, _sm_count(device) if device is not None else None)
    return split, int(rows) * (split if split else max_groups)


#: formhp-idxgroup-1105: the constexpr Q-row buckets of the grouped kernel (one compile each); a request's rows <= the bucket
GROUP_Q_BUCKETS = (2, 4, 8)
#: uniform qo_indptr tensors (arange(R+1) x k) per (device, R, k), kept for the process like the SplitTags (a captured graph bakes them)
_UNIFORM_QO: dict = {}


def group_q_bucket(max_q_len: Optional[int]) -> int:
    """The grouped kernel's row bucket for ``max_q_len`` rows per request: 0 = not groupable (None, < 2 or > 8)."""
    if max_q_len is None:
        return 0
    m = int(max_q_len)
    for b in GROUP_Q_BUCKETS:
        if 2 <= m <= b:
            return b
    return 0


def uniform_qo_indptr(reqs: int, rows_per_req: int, device) -> torch.Tensor:
    """[reqs + 1] int32 = arange(reqs + 1) x rows_per_req on ``device``: today's verify layout (every request verifies the same
    number of rows, request-major). Built once per (device, reqs, k) and never freed -- capture-safe as a constant."""
    key = (str(device), int(reqs), int(rows_per_req))
    t = _UNIFORM_QO.get(key)
    if t is None:
        k = int(rows_per_req)
        t = torch.arange(0, (int(reqs) + 1) * k, k, dtype=torch.int32, device=device)   # built on the device, no H2D copy
        _UNIFORM_QO[key] = t
    return t


def prefill_grid(padded_rows: int, keys: int, block_q: int, device=None) -> int:
    """formhp-qsa-prefilltile-1201 (454): thread blocks per row group of the prefill MQA for a launch of ``padded_rows`` rows over
    ``keys`` compressed keys on ``device`` (1 = the row-only grid). Host ints only; the launch is counted (qsa/prefill_tiling)."""
    from flliper.srt.layers.attention.qsa import prefill_tiling as _pt

    groups = max(1, -(-int(padded_rows) // max(1, int(block_q))))
    split = _pt.resolve_prefill_split(groups, int(keys), _sm_count(device) if device is not None else None)
    _pt.note_launch(device, groups, int(keys), split)
    return split


def tilelang_qsa_mqa_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    score_scale: Optional[float] = None,
) -> torch.Tensor:
    """Validated TileLang packed prefill kernel with weights removed."""

    if not HAS_TILELANG:
        raise RuntimeError("TileLang is unavailable")
    _validate_q(q)
    _validate_k(k)
    rows, keys = q.shape[0], k.shape[0]
    if not rows or not keys:
        logits = torch.zeros((rows, keys), dtype=torch.float32, device=q.device)
        return logits.masked_fill_(
            torch.ones_like(logits, dtype=torch.bool), -float("inf")
        )
    heads, head_dim = q.shape[1:]
    block_q = max(1, 128 // heads)
    padding = (-rows) % block_q
    padded_rows = rows + padding
    # A torch.cat of the padding rows would copy the whole [rows, keys] fp32 matrix,
    # doubling the dominant prefill buffer; allocate pre-padded instead.
    logits = _logits_buffer(padded_rows, keys, q.device, 0.0)
    q_padded = q.to(torch.bfloat16).contiguous()
    starts = row_starts.to(device=q.device, dtype=torch.int32).contiguous()
    ends = row_ends.to(device=q.device, dtype=torch.int32).contiguous()
    if padding:
        q_padded = torch.cat([q_padded, q_padded.new_zeros(padding, heads, head_dim)])
        starts = torch.cat([starts, starts[-1:].expand(padding)])
        ends = torch.cat([ends, ends[-1:].expand(padding)])

    # formhp-qsa-prefilltile-1201 (454): row groups x split thread blocks over the key range instead of one thread block per row
    # group that walks every key (bit-identical logits; the grid from the card's own SM count, host ints only)
    split = prefill_grid(padded_rows, keys, block_q, q.device)
    if split > 1:
        _tilelang_qsa_mqa_prefill_split_kernel(heads=heads, head_dim=head_dim, block_q=block_q)(
            q_padded.reshape(-1, head_dim),
            k[:, 0].to(torch.bfloat16).contiguous(),
            logits,
            starts,
            ends,
            _split_tag(split, q.device),
        )
    else:
        _tilelang_qsa_mqa_prefill_kernel(heads=heads, head_dim=head_dim, block_q=block_q)(
            q_padded.reshape(-1, head_dim),
            k[:, 0].to(torch.bfloat16).contiguous(),
            logits,
            starts,
            ends,
        )
    # A leading-dimension slice that retains every column is already
    # contiguous, so do not copy this large matrix again when removing padding.
    logits = logits[:rows]
    logits.div_(score_scale or math.sqrt(head_dim))
    _tilelang_qsa_mqa_mask_kernel()(logits, starts[:rows], ends[:rows])
    return logits


def tilelang_qsa_mqa_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    context_lens: torch.Tensor,
    max_model_len: int,
    score_scale: Optional[float] = None,
    fill_tail: bool = True,
    qo_indptr: Optional[torch.Tensor] = None,
    max_q_len: Optional[int] = None,
) -> torch.Tensor:
    """Validated TileLang paged decode kernel with weights removed.

    formhp-mqafill-1104 (decode-langkontext-1104.md): ``fill_tail=False`` leaves the logits past each row's ``context_lens`` unwritten
    instead of -inf. In a captured decode graph ``max_model_len`` is the graph's page-table width (the 1M ceiling: 262144 compressed
    keys), so the -inf fill wrote rows x 1 MiB per QSA layer every round (bs6 = 48 rows: 48 MiB x 12 layers) although the kernel writes
    every position < context_len itself and the decode top-k (fast_topk / qsa_fast_topk) reads only [0, length) of the SAME lengths.
    Same top-k input bytes -> bit-identical selection. Default True: every other caller (and the public contract the tests check:
    -inf past the length) is unchanged."""

    if not HAS_TILELANG:
        raise RuntimeError("TileLang is unavailable")
    _validate_decode_inputs(q, k_cache, page_table, context_lens)
    page_size = int(k_cache.shape[1])
    if page_size < 8 or 64 % page_size != 0:
        raise ValueError(
            "TileLang QSA decode requires a compressed page size of "
            f"8/16/32/64 (64-row GEMM sub-page packing), got {page_size}"
        )
    logits = _logits_buffer(q.shape[0], max_model_len, q.device, -float("inf") if fill_tail else None)
    if not q.shape[0] or not max_model_len:
        return logits
    # The validated MMA layout requires N (the Q-head dimension) to be a
    # multiple of eight. Zero-padding preserves the weight-free head sum.
    query_heads, head_dim = q.shape[1:]
    kernel_heads = max(8, ((query_heads + 7) // 8) * 8)
    q_kernel = q.to(torch.bfloat16)
    if kernel_heads != query_heads:
        q_kernel = torch.cat(
            [
                q_kernel,
                q_kernel.new_zeros(q.shape[0], kernel_heads - query_heads, head_dim),
            ],
            dim=1,
        )
    q_in = q_kernel.unsqueeze(1).contiguous()
    k_in = k_cache.to(torch.bfloat16).contiguous()
    table = page_table.to(device=q.device, dtype=torch.int32).contiguous()
    lens = context_lens.to(device=q.device, dtype=torch.int32).contiguous()
    scale = float(score_scale or math.sqrt(head_dim))
    # formhp-idxsplit-1104 (H2, FLLIPER_QSA_INDEXER_SPLIT): rows x split CTAs over the LIVE groups instead of rows x
    # ceil(max_pages / sub_pages) at the page-table width (bit-identical per group; host ints only, capture-safe)
    split, ctas = decode_grid(q.shape[0], table.shape[1], page_size, q.device)
    try:
        from flliper.srt.layers.attention.qsa import indexer_effect as _ie

        _ie.note_launch(q.shape[0], max_model_len, fill_tail, ctas, split)
    except Exception:  # noqa: BLE001 -- an instrument
        pass
    # formhp-idxgroup-1105 (H3, FLLIPER_QSA_INDEXER_GROUPED): the rows of one request in one CTA row, K read once per request.
    # Only with a qo_indptr (verify layout) and the split grid on; every other caller keeps the per-row kernels below.
    bucket = group_q_bucket(max_q_len) if qo_indptr is not None else 0
    if bucket and split and q.shape[0]:
        reqs = int(qo_indptr.shape[0]) - 1
        gsplit, gctas = decode_grid(max(1, reqs), table.shape[1], page_size, q.device)
        try:
            from flliper.srt.layers.attention.qsa import indexer_effect as _ie

            _ie.note_launch(q.shape[0], max_model_len, fill_tail, gctas, gsplit, group_q=bucket)
        except Exception:  # noqa: BLE001 -- an instrument
            pass
        if reqs > 0 and gsplit:
            _tilelang_qsa_mqa_decode_grouped_kernel(
                heads=kernel_heads, head_dim=head_dim, page_size=page_size, max_q=bucket
            )(
                q_in.reshape(-1, head_dim),
                k_in,
                table,
                lens,
                qo_indptr.to(device=q.device, dtype=torch.int32).contiguous(),
                logits,
                _split_tag(gsplit, q.device),
                scale,
            )
            return logits
    if split:
        _tilelang_qsa_mqa_decode_split_kernel(
            heads=kernel_heads, head_dim=head_dim, page_size=page_size
        )(q_in, k_in, table, lens, logits, _split_tag(split, q.device), scale)
        return logits
    _tilelang_qsa_mqa_decode_kernel(
        heads=kernel_heads, head_dim=head_dim, page_size=page_size
    )(q_in, k_in, table, lens, logits, scale)
    return logits


def qsa_mqa_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    score_scale: Optional[float] = None,
) -> torch.Tensor:
    if q.is_cuda and HAS_TILELANG:
        return tilelang_qsa_mqa_prefill(q, k, row_starts, row_ends, score_scale)
    return torch_qsa_mqa_prefill(q, k, row_starts, row_ends, score_scale)


def qsa_mqa_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    context_lens: torch.Tensor,
    max_model_len: int,
    score_scale: Optional[float] = None,
    fill_tail: bool = True,
    qo_indptr: Optional[torch.Tensor] = None,
    max_q_len: Optional[int] = None,
) -> torch.Tensor:
    if q.is_cuda and HAS_TILELANG:
        return tilelang_qsa_mqa_decode(
            q, k_cache, page_table, context_lens, max_model_len, score_scale, fill_tail=fill_tail,
            qo_indptr=qo_indptr, max_q_len=max_q_len,
        )
    # the torch reference keeps its -inf tail (fill_tail only skips work, never changes the bytes a bounded reader sees) and
    # computes every row on its own (qo_indptr only groups the CTAs of the TileLang kernel; same per-row contract)
    return torch_qsa_mqa_decode(
        q, k_cache, page_table, context_lens, max_model_len, score_scale
    )


__all__ = [
    "HAS_TILELANG",
    "qsa_mqa_decode",
    "qsa_mqa_prefill",
    "tilelang_qsa_mqa_decode",
    "tilelang_qsa_mqa_prefill",
    "torch_qsa_mqa_decode",
    "torch_qsa_mqa_prefill",
]
