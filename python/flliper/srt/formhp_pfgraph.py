# SPDX-License-Identifier: Apache-2.0
"""Form B host: small prefill chunks as breakable CUDA graphs (formhp-pfgraph-1026).

Why. A 57-74-token prefill on a cached prefix (the most common prefill of a chat turn) spends ~150-200 ms of host time OUTSIDE its 48
MoE windows (FORMHP-PREFILLCLOCK ``between_host_ms``; formb boots 26.10. 17:09 / 17:23: 140-245 ms per 64-token round) while the card
keeps up with it (``dense_card_ms`` <= ``between_host_ms`` on every such round: the card is never behind when the next window starts).
That is the eager Python of the dense layers -- HC mixes, FP8 linears, router, shared expert, GDN pre/post -- 3-4 ms per layer for
~0.2-0.6 ms of kernels. The decode/verify windows of the same host replay as graphs; prefill was routed to the eager runner by the
Form B carve in ``ModelRunner.init_prefill_cuda_graph``.

What. The tree's breakable CUDA graph (``runner_backend_utils/breakable_cuda_graph``, upstream sglang BCG) captures the body
(``Qwen4ExpVLModel.forward``) per token bucket as graph segments with EAGER break points between them. Everything that reads live
host state or talks to another rank is a break and runs eagerly on the LIVE rows of the chunk (the bucket padding is cut off):

  * the MoE window of every layer (``_pf_moe_window``): the unchanged eager Form B window (``FormhpGraphRuntime.moe_forward`` ->
    ``FormhpHostRuntime.moe_forward``: classify, cold stream, CPU split, peer puts / collects) on ``h[:T]``; router and shared expert
    stay in the graph (row-wise);
  * attention and GDN core (the upstream ``unified_*_attention_with_output`` breaks, wrapped so they run with eager semantics); the Qwen's GDN is one break from its two projections to the gated norm
    (``_pf_gdn_prompt``, FORMHP-PFGRAPH-GDN: with the prompt kernels a pass from Python takes);
    a model that calls the runtime's attention backend itself (Mistral Large 5 on the runtime's pools: GDP state mixer, sparse MQA
    with its indexer) takes ``mixer_break`` -- the same call as its eager body, on the live rows;
  * the QSA indexer of the attention layers (``_pf_qsa_topk``): its metadata is the live batch's (prefix length, compression rows);
  * the PLE layer (``_pf_ple``): the PLE batch is built from the live batch inside the break (``_prepare_ple_batch`` reads the host
    lengths), the gather takes the eager pread / staged path, the short-conv state is written for the live slot; the commit is a break
    at the end of the body (``_pf_ple_commit``).

Every break runs under :func:`eager_semantics` (capture-mode flags off): inside a breakable REPLAY ``get_is_capture_mode()`` reads True,
and code below it (the Form B window's dry routing, the QSA rope-cache fill, the PLE pread gate) would take its capture-time branch.

Capture, warm-up and the self-test never talk to the peers: the MoE break runs the window DRY there (``formhp_dry_scope``: zeros for a
prefill-size window, the drained device program for a door-size one) and never moves the round cursor -- so a capture that fails
cannot leave a round open on the peers (checked: the cursor is compared before / after; an open round is completed with dummy windows).

Protection (boot, per bucket, ``FORMHP-PFGRAPH selftest``): the eager body and the replay run the SAME synthetic chunk -- token ids
that are not the capture's, a row count that is not the bucket's, distinct KV pages -- with the MoE windows dry in both; the hidden
and hc-stream outputs must agree (relative L2 <= ``SELFTEST_MAX_REL``) and the replay must be measurably faster than the eager body (by more than
``FLLIPER_FORMHP_PFGRAPH_MIN_GAIN`` of it, 0 since 23.12.2026: alternating pairs of runs until the difference stands out of their scatter). A bucket that fails either runs eager, by name. A capture that raises is ``FORMHP-PFGRAPH FALLBACK eager``.
Both runs start from the recurrent state a NEWLY ADMITTED request's slot gets (``MambaPool.clear_slots``: GDN conv + SSM zero, PLE
short-conv / N-gram siblings reset) -- the GDN extend reads its slot as the initial state unconditionally (``chunk_delta_h``:
``USE_INITIAL_STATE`` whenever the slot index is >= 0), so a leftover slot would be part of the input (formhp-pfgraphfix-1027).

Runtime (``FORMHP-PFGRAPH round=... graph|eager``): one line per prefill round on the host, whether it replayed (bucket) or ran eager
(reason). A replay that raises after some windows ran completes the open round with dummy windows (zero rows, the peers stay in
step) before the error propagates.

Fremdprojekte: sglang breakable CUDA graph (Apache-2.0, already in the tree: used, not copied), PyTorch CUDA graphs (BSD). vLLM's
piecewise prefill graphs (torch.compile splitting ops, Apache-2.0) and TensorRT-LLM's graph-per-shape runtime were looked at; neither
has a seam for a host-driven cross-rank window between layers. Basalt prefills eagerly (C++), so there is no template there.
"""

from __future__ import annotations

import contextlib
import contextvars
import gc
import logging
import math
import os
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch

from flliper.srt import formhp_qsacard as _qsacard  # formhp-qsacard-1110: imports feature_effect only (no runner stack)
from flliper.srt.layers.moe import formhp_router_f32 as _router_f32  # qwen-1226: torch only

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_BUCKETS",
    "SELFTEST_MAX_REL",
    "PfGraphRefused",
    "pfgraph_enabled",
    "parse_buckets",
    "configured_buckets",
    "min_gain",
    "active",
    "pf_scope",
    "eager_semantics",
    "live_rows",
    "moe_window_break",
    "qsa_topk_break",
    "ple_break",
    "ple_commit_break",
    "attention_break",
    "linear_attention_break",
    "gdn_prompt_break",
    "recording",
    "mixer_break",
    "compare_outputs",
    "compare_lists",
    "carry_live_fields",
    "moe_standin",
    "body_tensors",
    "decide_bucket",
    "round_line",
    "selftest_rows",
    "build_host_prefill_graph",
]

DEFAULT_BUCKETS: Tuple[int, ...] = (64, 96, 128, 192, 256, 384, 512)
#: relative L2 distance (||graph - eager|| / ||eager||) the self-test accepts on the live rows. Baked-in capture data (token ids,
#: lengths, positions of the capture) moves the output to an unrelated vector (relative distance ~1). The reference is the eager
#: body at the BUCKET's row count (formhp-pfgraphm-1027): against the eager body at the live row count the M-dependent tiling of
#: the NVFP4 linears alone measured 0.038-0.052 hidden / 0.021-0.031 hc over 48 layers (formb96, buckets 96-512; 0 at M <= 64),
#: which is the noise of any eager re-chunking, not a defect -- logged per bucket as ``m_floor``.
SELFTEST_MAX_REL = 0.05
#: cached-prefix length of the self-test's prefix case (two KV pages; GDN chunk and QSA groups stay aligned)
SELFTEST_PREFIX = 128


class PfGraphRefused(RuntimeError):
    """A prefill-graph capture / self-test step refused by name (the runner falls back to eager)."""

    def __init__(self, op: str, cause: str):
        super().__init__(f"FORMHP-PFGRAPH {op}: {cause}")
        self.op = op
        self.cause = cause


# ---------------------------------------------------------------------------------------------------------------------------------
# Switches
# ---------------------------------------------------------------------------------------------------------------------------------
def pfgraph_off_why() -> Optional[str]:
    """Why this boot builds no prefill graph -- and books no pool for one (``formhp_plan.host_post_pool_items_mib``) --, or None. The switches first:
    ``FLLIPER_FORMHP_PFGRAPH`` (default ON) and ``FLLIPER_FORMHP_GRAPH`` (the host window graph runtime; the dry MoE window of the capture needs it). Then the
    model's plan profile (``prefill_graphs_off``, nemochonk-1222): a model whose graphs the self-test has refused in every boot says so there. A switch set by
    hand (``FLLIPER_FORMHP_PFGRAPH=1``) builds, books and self-tests them all the same."""
    try:
        from flliper.srt.environ import envs

        if not (bool(envs.FLLIPER_FORMHP_PFGRAPH.get()) and bool(envs.FLLIPER_FORMHP_GRAPH.get())):
            return "FLLIPER_FORMHP_PFGRAPH=0 or FLLIPER_FORMHP_GRAPH=0"
        if envs.FLLIPER_FORMHP_PFGRAPH.is_set():
            return None
        from flliper.srt.formhp_plan import model_profile

        return str(model_profile().get("prefill_graphs_off") or "") or None
    except Exception:  # noqa: BLE001 -- the registry is not importable (bare unit test): the default
        return None


def pfgraph_enabled() -> bool:
    return pfgraph_off_why() is None


def parse_buckets(spec: Any) -> Tuple[int, ...]:
    """``"64,96,128"`` -> ``(64, 96, 128)`` (sorted, unique, positive). Empty / unparsable -> :data:`DEFAULT_BUCKETS`."""
    if spec is None:
        return DEFAULT_BUCKETS
    if isinstance(spec, (list, tuple)):
        items = list(spec)
    else:
        items = [x for x in str(spec).replace(";", ",").split(",") if x.strip()]
    out = set()
    for x in items:
        try:
            v = int(str(x).strip())
        except ValueError:
            return DEFAULT_BUCKETS
        if v > 0:
            out.add(v)
    return tuple(sorted(out)) if out else DEFAULT_BUCKETS


def configured_buckets() -> Tuple[int, ...]:
    try:
        from flliper.srt.environ import envs

        return parse_buckets(envs.FLLIPER_FORMHP_PFGRAPH_BUCKETS.get())
    except Exception:  # noqa: BLE001
        return DEFAULT_BUCKETS


def min_gain() -> float:
    try:
        from flliper.srt.environ import envs

        return float(envs.FLLIPER_FORMHP_PFGRAPH_MIN_GAIN.get())
    except Exception:  # noqa: BLE001
        return 0.0


# ---------------------------------------------------------------------------------------------------------------------------------
# Runtime flags (context-local)
# ---------------------------------------------------------------------------------------------------------------------------------
#: inside a capture / warm-up / self-test replay / serving replay driven by the Form B prefill graph runner: the model code routes the
#: MoE window, the QSA indexer, the PLE layer and the attention cores through the breaks below
_ACTIVE: contextvars.ContextVar[bool] = contextvars.ContextVar("formhp_pfgraph.active", default=False)
#: the MoE break runs the LIVE window (serving replay) instead of the dry one (capture, warm-up, self-test)
_MOE_LIVE: contextvars.ContextVar[bool] = contextvars.ContextVar("formhp_pfgraph.moe_live", default=False)


def _pf2b_block() -> Optional[str]:
    """formhp-pf2b-graphguard-1130 (408): why a RECORDED prefill graph must not run now (None = it may).

    The two guards of today's path -- ``_lb_guard`` (every expert row carries its own expert again) and ``_dense_guard`` (every dense weight
    of the 5090 is mapped) -- and the episode's own end sit in ``formhp_pf2b_exec.host_forward`` / ``on_forward``, and only the EAGER extend
    branch calls it (eager_runner). The graph branch of ``ModelRunner._forward_raw`` replays over all layers without asking; the base runner
    has such a lock only for ``p_layer_stream`` ("a captured graph would read its unmapped addresses").

    Boot Z1E37 (5af8a94fea) 30.11.: PF2b episode 4 (a 126k request) stood READY after its first stage pass, the dense weights of
    layers 28-47 physically released ("DENSEFREE PHYS episode=4 unmapped=2530MiB"), five small requests waited at the gate.
    Their join reserve cut the rest to 256 rows -- a bucket that IS recorded (512 is off) -- and "PFGAP pass=122 rows=256 reqs=1" replayed
    the graph: layer 28's dense product read unmapped addresses ("CUDA Exception: Device Unknown Exception" in a cutlass bf16 gemm,
    evidence/core/gpucore.894), the server died. Every rest before had run eager only because its bucket happened to be off.

    One or two dict reads while nothing is out. Named: an episode object exists (opening, READY) or closes, rows of a layer-bound episode
    are out / returning, the dense weights are released. Not readable = blocked too (the eager branch has the guards). No PF2b module in
    the process: None."""
    import sys as _sys

    try:
        exm = _sys.modules.get("flliper.srt.formhp_pf2b_exec")
        ex = (getattr(exm, "_EX", None) or {}).get("ex") if exm is not None else None
        if ex is not None:
            run = getattr(ex, "run", None)
            if run is not None:
                return f"pf2b episode {getattr(run, 'episode', '?')} open"
            if getattr(ex, "closing", None):
                return "pf2b episode closing"
        lb = _sys.modules.get("flliper.srt.formhp_pf2b_lbswap")
        if lb is not None and (getattr(lb, "OUT", None) or getattr(lb, "RETURNING", None)):
            return "pf2b rows out / returning"
        dfm = _sys.modules.get("flliper.srt.formhp_pf2b_densefree")
        df = dfm.get() if dfm is not None and callable(getattr(dfm, "get", None)) else None
        if df is not None and not getattr(df, "resident", True):
            return "pf2b dense weights released"
    except Exception as exc:  # noqa: BLE001 -- in doubt eager: that branch has the guards
        return f"pf2b state not readable ({type(exc).__name__})"
    return None


def _on_side_thread() -> bool:
    try:
        from flliper.srt.formhp_pdconc_tsafe import in_side_context

        return in_side_context()
    except ImportError:  # pragma: no cover
        return False


def active() -> bool:
    """The model seams take the break route: inside the runner's scope AND inside a piecewise forward context (the runner's
    capture / warm-up / replay body). A forward the runner did not wrap in that context -- a kernel warm-up / autotune dummy forward
    of the base runner -- stays the plain eager forward. One context-variable read when off (the eager serving path)."""
    return _ACTIVE.get() and _context() is not None


#: qwen-1225: 0 = a prompt pass runs from Python although its width is recorded, 1 (default) = the recorded one. For a comparison in one start: the start's own self-test runs without partner cards on a machine
#: that does nothing else, what a recorded pass saves in operation it does not see. Read at every pass (switch file)
REPLAY_ENV = "FLLIPER_FORMHP_PFGRAPH_REPLAY"


def replay_on() -> bool:
    return str(os.environ.get(REPLAY_ENV, "") or "1").strip().lower() not in ("0", "off", "false", "no")


def recording() -> bool:
    """A prompt pass of the Form B host is being recorded right now: the model's seams put their breaks in (a replay does not come by here, a pass from Python is not in the breakable graph)."""
    if not active():
        return False
    try:
        from flliper.srt.model_executor.runner_backend_utils.breakable_cuda_graph import is_in_breakable_cuda_graph

        return bool(is_in_breakable_cuda_graph())
    except ImportError:  # pragma: no cover -- no runner stack: nobody records
        return False


def moe_live() -> bool:
    return _MOE_LIVE.get()


@contextlib.contextmanager
def pf_scope(moe_live: bool):
    t1 = _ACTIVE.set(True)
    t2 = _MOE_LIVE.set(bool(moe_live))
    try:
        yield
    finally:
        _MOE_LIVE.reset(t2)
        _ACTIVE.reset(t1)


@contextlib.contextmanager
def eager_semantics():
    """Run the enclosed break body as an eager forward would: ``is_in_breakable_cuda_graph()`` and the runner's capture-mode flag read
    False (a breakable replay sets the first for its whole duration, so ``get_is_capture_mode()`` would read True in every break)."""
    toks = []
    try:
        from flliper.srt.model_executor.runner_backend_utils.breakable_cuda_graph import context as _bcg

        toks.append((_bcg._in_breakable_cuda_graph, _bcg._in_breakable_cuda_graph.set(False)))
    except Exception:  # noqa: BLE001 -- the runner stack is not importable (unit tests): nothing to reset
        pass
    try:
        from flliper.srt.model_executor.runner_utils import capture_mode as _cm

        toks.append((_cm._IS_CAPTURE_MODE, _cm._IS_CAPTURE_MODE.set(False)))
    except Exception:  # noqa: BLE001
        pass
    try:
        yield
    finally:
        for var, tok in reversed(toks):
            var.reset(tok)


def _context():
    try:
        from flliper.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import get_tc_piecewise_forward_context

        return get_tc_piecewise_forward_context()
    except Exception:  # noqa: BLE001
        return None


def _context_forward_batch():
    ctx = _context()
    return getattr(ctx, "forward_batch", None) if ctx is not None else None


def live_rows(t: torch.Tensor, ctx: Any = None) -> int:
    """The live token rows of a bucket-padded tensor: the runner's ``raw_num_tokens`` (replay), else the batch's
    ``num_token_non_padded_cpu`` (capture: the bucket itself), else all rows. Never more than the tensor holds."""
    n = int(t.shape[0])
    ctx = _context() if ctx is None else ctx
    if ctx is None:
        return n
    raw = getattr(ctx, "raw_num_tokens", None)
    if raw is None:
        fb = getattr(ctx, "forward_batch", None)
        raw = getattr(fb, "num_token_non_padded_cpu", None) if fb is not None else None
    if raw is None:
        return n
    return max(0, min(n, int(raw)))


# ---------------------------------------------------------------------------------------------------------------------------------
# Break bodies (plain functions; the breakable wrappers are built lazily, so this module imports without the runner stack)
# ---------------------------------------------------------------------------------------------------------------------------------
#: the MoE geometry the dummy windows of a failed replay need (top-k width, hidden), recorded at capture
_GEOMETRY: Dict[str, int] = {}

#: formhp-pfbreaks-1103 (instrument, decision-free): host ms of every EAGER break of the replayed body except the MoE window (that is ``moe_host_ms``), per kind, summed over the round. FORMHP-PREFILLCLOCK
#: ``between_host_ms`` (the dense gap between two MoE windows, ~380 ms of a 64-400 token pass on 230ao) is graph segments + these breaks; the line said the sum
#: only. ``take_break_ms`` hands the round's figures to the PREFILLCLOCK line of rank 0 (``breaks=attn:ms/n,...``) and zeroes them. Two perf_counter reads per
#: break, no CUDA call, no branch on the figures.
_BK: Dict[str, List[float]] = {}


def _timed(kind: str):
    def deco(fn):
        def run(*a, **kw):
            t0 = time.perf_counter()
            try:
                return fn(*a, **kw)
            finally:
                e = _BK.setdefault(kind, [0.0, 0.0])
                e[0] += 1.0
                e[1] += (time.perf_counter() - t0) * 1000.0

        run.__name__, run.__doc__, run.__wrapped__ = fn.__name__, fn.__doc__, fn
        return run

    return deco


def take_break_ms() -> str:
    """``breaks=kind:ms/n,...`` of the round just run (empty when no break ran: an eager round), and the figures are zeroed."""
    if not _BK:
        return ""
    out = ",".join(f"{k}:{v[1]:.1f}/{int(v[0])}" for k, v in sorted(_BK.items()))
    _BK.clear()
    return "breaks=" + out


def _phase_scope(fb):
    try:
        from flliper.srt.layers.moe.formhp_phase import host_prefill_phase_scope

        mode = getattr(fb, "forward_mode", None)
        if mode is None:
            return contextlib.nullcontext()
        return host_prefill_phase_scope(mode)
    except Exception:  # noqa: BLE001 -- the phase module is not importable (unit tests)
        return contextlib.nullcontext()


def _pf_moe_window(h: torch.Tensor, ids: torch.Tensor, w: torch.Tensor, shared: Optional[torch.Tensor], out: torch.Tensor,
                   layer: int, route_rows: Optional[torch.Tensor] = None) -> None:
    """One MoE window of a captured prefill chunk, on its live rows, written into ``out`` (graph pool; the padded tail is zeroed).
    ``route_rows`` (nemochonk-1219 (e15)): the rows a self-routing model's routers read (``formhp_host_routed``), cut to the live
    rows and set for the window as there."""
    from flliper.srt import formhp_worker_forward as fw

    T = live_rows(h)
    if route_rows is not None:
        with fw.route_rows_scope(route_rows[:T]):
            return _pf_moe_window(h, ids, w, shared, out, layer, None)
    _diag("moe", layer, "input", h[:T], None if shared is None else shared[:T])
    _GEOMETRY["topk"] = int(ids.shape[1]) if ids.dim() == 2 else 1
    _GEOMETRY["hidden"] = int(h.shape[1])
    rt = fw.get_formhp_host_runtime()
    g = rt.graph
    sh = shared[:T] if shared is not None else None
    fb = _context_forward_batch()
    live = bool(_MOE_LIVE.get())
    if live:
        _nan_guard_break("mlp_in", h[:T], layer, fb)
    with eager_semantics(), _phase_scope(fb):
        if live:
            if g is not None:
                res = g.moe_forward(layer, h[:T], ids[:T], w[:T], shared_out=sh)
            else:
                res = rt.moe_forward(layer, h[:T], ids[:T], w[:T], shared_out=sh)
        else:
            if g is None:
                raise PfGraphRefused("moe", "no graph runtime on the host: a capture-time window would talk to the peers")
            # formhp-prefill2-1027 (formb76 _a38c782033_1026_231414: the first decode replay after the prefill-graph
            # build died in drain with "TierMapError: 158400 router id(s) outside 0..511 in the last captured round"): the dry
            # window of a capture / warm-up / self-test forward ran the DECODE graph's device window on the capture dummies' router
            # ids -- its stats.err counter is cumulative (formhp_graph_window.GraphStats, never zeroed) and the next decode drain
            # raised on it (its cold / heat counters took the dummies too). A capture-time window's output is never read (the
            # replay runs the live break): it is the stand-in, the decode window's state is not touched.
            with fw.formhp_dry_scope():
                res = moe_standin(layer, h[:T], ids[:T], w[:T], shared_out=sh)
    out[:T].copy_(res)
    if T < int(out.shape[0]):
        out[T:].zero_()
    _diag("moe", layer, "output", out[:T])
    if live:
        _nan_guard_break("mlp_out", out[:T], layer, fb)


def _nan_guard_break(tag: str, t: torch.Tensor, layer: int, fb: Any) -> None:
    """formhp-nanlong-1104 (230bn passes 21-23, "cuda graph: True"): a REPLAYED prefill chunk never ran the nan-guard --
    ``qwen4_exp._run_qwen4_exp_mlp`` (where the guard sits) runs only at capture, where the guard skips. The MoE window is an eager
    break on the live rows: the guard runs here, lagged like the eager path (``mlp_in`` before, ``mlp_out`` after the window), so a
    graph pass that computes on non-finite rows opens an incident at the next boundary. Off with the guard (FLLIPER_NAN_GUARD)."""
    try:
        from flliper.srt.layers.nan_guard import check as _check, nan_guard_on as _on

        if _on():
            _check(tag, t, int(layer), fb)
    except Exception:  # noqa: BLE001 -- the guard never breaks the window
        pass


@_timed("qsa")
def _pf_qsa_topk(attn_layer: Any, h: torch.Tensor, positions: torch.Tensor, out: torch.Tensor) -> None:
    """The QSA indexer of one attention layer on the live rows (live metadata); padded rows get -1."""
    T = live_rows(h)
    fb = _context_forward_batch()
    from flliper.srt.layers.radix_attention import narrow_pcg_token_views, restore_pcg_token_views

    pos = positions[..., :T] if positions.dim() == 2 else positions[:T]
    with eager_semantics():
        orig = narrow_pcg_token_views(fb, T) if fb is not None else None
        try:
            _qc0 = _qsacard.begin(h, fb)  # formhp-qsacard-1110: CUDA-event pair around the indexer (card ms, resolved by query() at the round's take, never waited)
            res = attn_layer._compute_qsa_topk_indices(h[:T], pos, fb)
            _qsacard.end(_qc0)
        finally:
            if orig is not None:
                restore_pcg_token_views(fb, orig)
    if res.dim() != 2 or int(res.shape[0]) != T or int(res.shape[1]) != int(out.shape[1]):
        raise PfGraphRefused("qsa_indexer", f"indexer returned {tuple(res.shape)} for {T} live rows, the graph holds "
                                            f"{tuple(out.shape)}")
    out[:T].copy_(res)
    if T < int(out.shape[0]):
        out[T:].fill_(-1)


class PfPleRef:
    """Stands in for the PLE batch inside a captured prefill body: the model-level N-gram settings the live batch is built with."""

    __slots__ = ("ngram_size", "eos")

    def __init__(self, ngram_size: Optional[int], eos: Optional[int]):
        self.ngram_size = ngram_size
        self.eos = eos


#: the live PLE batch of the forward being replayed (built by the first PLE break, committed by the commit break).
#: formhp-pdconc1b-ts-1029: a CONTEXT variable holding the batch itself (was a module dict): per forward state, so a forward on
#: another thread (the prefill side thread, formhp_pdconc_tsafe) cannot read or commit this one's batch. Immutable value per
#: set (never a shared dict), so ``contextvars.copy_context`` cannot alias it either. In one thread it is the dict's behaviour:
#: every break of a replay runs on the replaying thread in one context (breakable_cuda_graph runs the breaks inline).
_LIVE_PLE: contextvars.ContextVar[Any] = contextvars.ContextVar("formhp_pfgraph.live_ple", default=None)


def reset_live_ple() -> None:
    _LIVE_PLE.set(None)


@contextlib.contextmanager
def live_ple_scope():
    """A fresh live-PLE slot for the enclosed forward (the side thread's context), restored on exit."""
    tok = _LIVE_PLE.set(None)
    try:
        yield
    finally:
        _LIVE_PLE.reset(tok)


def _live_ple_batch(fb, ref: PfPleRef, T: int):
    b = _LIVE_PLE.get()
    if b is not None:
        return b
    from flliper.srt.models.qwen4_exp import _prepare_ple_batch

    b = _prepare_ple_batch(fb.input_ids[:T], fb, ngram_size=ref.ngram_size, ngram_eos_token_id=ref.eos)
    _LIVE_PLE.set(b)
    return b


@_timed("ple")
def _pf_ple(ple_layer: Any, ref: PfPleRef, query: torch.Tensor, out: torch.Tensor) -> None:
    """One PLE layer on the live rows, the batch built from the live forward batch; padded rows add zero."""
    T = live_rows(query)
    _diag("ple", getattr(ple_layer, "layer_id", "?"), "input", query[:T])
    fb = _context_forward_batch()
    with eager_semantics():
        batch = _live_ple_batch(fb, ref, T)
        res = ple_layer(query[:T], fb, batch)
    out[:T].copy_(res[:T])
    _diag("ple", getattr(ple_layer, "layer_id", "?"), "output", out[:T])
    if T < int(out.shape[0]):
        out[T:].zero_()


@_timed("ple_commit")
def _pf_ple_commit(ref: PfPleRef) -> None:
    b = _LIVE_PLE.get()
    if b is None:
        return
    _LIVE_PLE.set(None)
    from flliper.srt.models.qwen4_exp import _commit_ple_batch

    with eager_semantics():
        _commit_ple_batch(b, _context_forward_batch())


def _zero_tail(T: int, *tensors: Any, dim: int = 0) -> None:
    """formhp-pfgraphpad-1027: the rows past the live ones of a bucket-padded tensor are graph-pool garbage (torch.empty: NaN /
    Inf bit patterns included); a kernel that mixes rows inside a chunk (0 x NaN = NaN) would carry them into live rows."""
    for t in tensors:
        if torch.is_tensor(t) and t.dim() > dim and T < int(t.shape[dim]):
            t.narrow(dim, T, int(t.shape[dim]) - T).zero_()


@_timed("attn")
def _pf_attention(q, k, v, output, save_kv_cache: bool, layer_id: int, **kwargs) -> None:
    from flliper.srt.layers.radix_attention import unified_attention_with_output

    T = live_rows(q) if torch.is_tensor(q) else None
    if _DIAG["on"] and T is not None:
        _diag("attn", layer_id, "input", q[:T], k[:T], v[:T])
    if T is not None:
        _zero_tail(T, q, k, v)  # formhp-pfgraphpad-1027: the kernel never sees pool garbage
    with eager_semantics():
        unified_attention_with_output(q, k, v, output, save_kv_cache, layer_id, **kwargs)
    if T is not None:
        _zero_tail(T, output)  # like the MoE / PLE breaks: no garbage row travels on
        if _DIAG["on"]:
            _diag("attn", layer_id, "output", output[:T])


@_timed("gdn")
def _pf_linear_attention(mixed_qkv, a, b, output, layer_id: int) -> None:
    from flliper.srt.layers.radix_linear_attention import unified_linear_attention_with_output

    T = live_rows(mixed_qkv)
    if _DIAG["on"]:
        _diag("gdn", layer_id, "input", mixed_qkv[:T], a[:T], b[:T])
    # formhp-pfgraphpad-1027: the chunked gated delta rule mixes the rows of a chunk -- the padded tail of its inputs is zero
    _zero_tail(T, mixed_qkv, a, b)
    with eager_semantics():
        unified_linear_attention_with_output(mixed_qkv, a, b, output, layer_id)
    # the GDN op writes the live rows only; the padded tail stays torch.empty garbage -- zeroed so no NaN/Inf row travels
    if output.dim() >= 2 and T < int(output.shape[1]):
        output[:, T:].zero_()
    if _DIAG["on"]:  # formhp-pfgraphpad-1027: the live rows (was: the whole output before the zeroing -- named the padding)
        _diag("gdn", layer_id, "output", output[:, :T] if output.dim() >= 2 else output)


@_timed("gdn")
def _pf_gdn_prompt(mixer: Any, qkvz: torch.Tensor, ba: torch.Tensor, out: torch.Tensor) -> None:
    """qwen-1225 (FORMHP-PFGRAPH-GDN): a linear mixer between its projections -- convs, chunk rule, gates, gated norm -- on the live rows, with the kernels a pass from Python of that width takes
    (``layers/gdn_prompt``); the padded tail of the output is zero."""
    from flliper.srt.layers import gdn_prompt

    T, lid = live_rows(qkvz), getattr(getattr(mixer, "attn", None), "layer_id", -1)
    if _DIAG["on"]:
        _diag("gdn", lid, "input", qkvz[:T], ba[:T])
    with eager_semantics():
        res = gdn_prompt.beside_the_recording(mixer, qkvz[:T], ba[:T], _context_forward_batch())
    if tuple(res.shape) != (T, int(out.shape[1])):
        raise PfGraphRefused("gdn_prompt", f"layer {lid} returned {tuple(res.shape)} for {T} live rows, the graph holds {tuple(out.shape)}")
    out[:T].copy_(res)
    _zero_tail(T, out)
    if _DIAG["on"]:
        _diag("gdn", lid, "output", out[:T])


@_timed("mix")
def _pf_mixer(layer: Any, x: torch.Tensor, out: torch.Tensor, state_mixer: bool) -> None:
    """nemochonk-1219 (p2): a sequence mixer the model calls through the runtime's attention backend ITSELF (Mistral Large 5: the GDP
    state mixer and the sparse MQA -- no RadixAttention / RadixLinearAttention module in between, so the two breaks above never see
    it). The backend's forward on the live rows with eager semantics, exactly the call the eager body makes; the batch is the
    replay's (live lengths and request slots; the backend's metadata was built from the live batch by the runner), its token-axis
    views narrowed to the live rows like every op under the piecewise context. ``state_mixer``: a recurrent-state mixer
    (``mixed_qkv``) or an attention (``q``)."""
    from flliper.srt.layers.radix_attention import narrow_pcg_token_views, restore_pcg_token_views
    from flliper.srt.model_executor.forward_context import get_attn_backend

    T = live_rows(x)
    lid = getattr(layer, "layer_id", -1)
    fb = _context_forward_batch()
    if fb is None:
        raise PfGraphRefused("mixer", "no forward batch in the piecewise context")
    if _DIAG["on"]:
        _diag("mix", lid, "input", x[:T])
    _zero_tail(T, x)  # formhp-pfgraphpad-1027: a kernel that mixes the rows of a chunk never sees pool garbage
    with eager_semantics():
        orig = narrow_pcg_token_views(fb, T)
        try:
            backend = get_attn_backend()
            if state_mixer:
                res = backend.forward(layer=layer, forward_batch=fb, mixed_qkv=x[:T])
            else:
                res = backend.forward(q=x[:T], k=None, v=None, layer=layer, forward_batch=fb)
        finally:
            restore_pcg_token_views(fb, orig)
    if tuple(res.shape) != (T,) + tuple(out.shape[1:]):
        raise PfGraphRefused("mixer", f"layer {lid} returned {tuple(res.shape)} for {T} live rows, the graph holds {tuple(out.shape)}")
    out[:T].copy_(res)
    if T < int(out.shape[0]):
        out[T:].zero_()
    if _DIAG["on"]:
        _diag("mix", lid, "output", out[:T])


_BREAKS: Dict[str, Any] = {}

#: formhp-prefill3-1027 (formb77 / formb78: every bucket "non-finite rows in the replay", eager finite): during a self-test REPLAY
#: every break checks its live-row inputs (what the captured segment before it produced) and its output; the first non-finite
#: one is named on the self-test line (``first_nonfinite=<op>@<layer>:<input|output>``). Off outside the self-test (no sync).
_DIAG: Dict[str, Any] = {"on": False, "first": None, "seen": 0}


def _diag(op: str, layer: Any, where: str, *tensors: Any) -> None:
    if not _DIAG["on"] or _DIAG["first"] is not None:
        return
    for t in tensors:
        if torch.is_tensor(t) and t.is_floating_point() and t.numel():
            _DIAG["seen"] += 1
            if not bool(torch.isfinite(t).all()):
                _DIAG["first"] = f"{op}@{layer}:{where}"
                return


@contextlib.contextmanager
def _diag_scope():
    _DIAG.update(on=True, first=None, seen=0)
    try:
        yield _DIAG
    finally:
        _DIAG["on"] = False


def _breakable(fn):
    b = _BREAKS.get(fn.__name__)
    if b is None:
        from flliper.srt.model_executor.runner_backend_utils.breakable_cuda_graph import eager_on_graph

        b = eager_on_graph(True)(fn)
        _BREAKS[fn.__name__] = b
    return b


def moe_window_break(h, ids, w, shared, layer: int, route_rows=None) -> torch.Tensor:
    """Model seam (``formhp_host_mlp``): the window's output buffer is allocated in the graph segment, the break fills it."""
    out = torch.empty_like(h)
    if route_rows is None:
        _breakable(_pf_moe_window)(h, ids, w, shared, out, int(layer))
    else:   # nemochonk-1219 (e15): a self-routing model's route rows cross the break with the window's tensors
        _breakable(_pf_moe_window)(h, ids, w, shared, out, int(layer), route_rows)
    return out


def qsa_topk_break(attn_layer, h: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """Model seam (``Qwen4ExpAttentionDecoderLayer.self_attention``): the top-k buffer is allocated in the graph segment."""
    idx = getattr(attn_layer, "indexer", None)
    topk = getattr(idx, "token_topk", None)
    ratio = getattr(idx, "compress_ratio", None)
    if topk is None or ratio is None:
        raise PfGraphRefused("qsa_indexer", f"{type(idx).__name__} names no token_topk / compress_ratio (output width unknown)")
    out = torch.empty((int(h.shape[0]), int(topk) + int(ratio) - 1), dtype=torch.int32, device=h.device)
    _breakable(_pf_qsa_topk)(attn_layer, h, positions, out)
    return out


def ple_break(ple_layer, ref: PfPleRef, query: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(query)
    _breakable(_pf_ple)(ple_layer, ref, query, out)
    return out


def ple_commit_break(ref: PfPleRef) -> None:
    _breakable(_pf_ple_commit)(ref)


def mixer_break(layer, x: torch.Tensor, state_mixer: bool) -> torch.Tensor:
    """Model seam (``MistralLarge5Block.forward`` on the runtime's pools): the mixer's output buffer -- the read's shape and dtype --
    is allocated in the graph segment, the break fills its live rows."""
    out = torch.empty_like(x)
    _breakable(_pf_mixer)(layer, x, out, bool(state_mixer))
    return out


def gdn_prompt_break(mixer, qkvz: torch.Tensor, ba: torch.Tensor, width: int) -> torch.Tensor:
    """Model seam (``Qwen3_5GatedDeltaNet.forward``): the normed rows' buffer is allocated in the graph segment, the break fills its live rows."""
    out = torch.empty((int(qkvz.shape[0]), int(width)), dtype=qkvz.dtype, device=qkvz.device)
    _breakable(_pf_gdn_prompt)(mixer, qkvz, ba, out)
    return out


def attention_break(q, k, v, output, save_kv_cache: bool, layer_id: int, **kwargs) -> None:
    _breakable(_pf_attention)(q, k, v, output, save_kv_cache, layer_id, **kwargs)


def linear_attention_break(mixed_qkv, a, b, output, layer_id: int) -> None:
    _breakable(_pf_linear_attention)(mixed_qkv, a, b, output, layer_id)


# ---------------------------------------------------------------------------------------------------------------------------------
# Self-test decision, log lines (pure)
# ---------------------------------------------------------------------------------------------------------------------------------
def compare_outputs(ref: torch.Tensor, got: torch.Tensor, max_rel: float = SELFTEST_MAX_REL) -> Tuple[bool, str, float]:
    """Graph output vs eager output on the live rows: ``(ok, reason, relative L2)``."""
    if tuple(ref.shape) != tuple(got.shape):
        return False, f"shape {tuple(got.shape)} != eager {tuple(ref.shape)}", float("inf")
    a = got.float()
    b = ref.float()
    got_ok = bool(torch.isfinite(a).all())
    # formhp-pfgraphfix-1027 (formb94: "non-finite rows in the replay" on every bucket while the nan-guard showed the EAGER self-test
    # forward non-finite in all 56 live rows): the reference is checked FIRST -- a non-finite eager run is a defect of the self-test
    # case (its input or start state), not of the graph, and must not read as a replay failure
    if not bool(torch.isfinite(b).all()):
        return False, ("non-finite rows in the eager reference" + ("" if got_ok else " and in the replay")
                       + " (the self-test case, not the graph)"), float("inf")
    if not got_ok:
        return False, "non-finite rows in the replay", float("inf")
    den = float(torch.linalg.vector_norm(b))
    num = float(torch.linalg.vector_norm(a - b))
    rel = num / den if den > 0 else (0.0 if num == 0 else float("inf"))
    if rel > max_rel:
        return False, f"rel_l2 {rel:.4f} > {max_rel}", rel
    return True, "ok", rel


def compare_lists(ref: Sequence[torch.Tensor], got: Sequence[torch.Tensor],
                  max_rel: float = SELFTEST_MAX_REL) -> Tuple[bool, str, List[float]]:
    """``compare_outputs`` over the body's outputs (hidden, then the hc stream or the DFlash aux tensors)."""
    if len(ref) != len(got):
        return False, f"{len(got)} outputs vs eager {len(ref)}", []
    rels: List[float] = []
    bad = None
    for i, (a, b) in enumerate(zip(ref, got)):
        ok, why, rel = compare_outputs(a, b, max_rel)
        rels.append(rel)
        if not ok and bad is None:
            bad = f"output {i}: {why}"
    return bad is None, bad or "ok", rels


#: qwen-uebertrag-1223: pairs (one eager run, one replay behind it) a bucket is timed with: at least, and at most while they do not agree which of the two is faster
PAIRS, MAX_PAIRS = 5, 11
#: how many of that many pairs may say the opposite of the others (a sign test: with nothing gained, 2 to 7 of 100 series look like this)
AGAINST = {5: 0, 6: 0, 7: 0, 8: 1, 9: 1, 10: 1, 11: 2}


def paired(eager_ms: Sequence[float], graph_ms: Sequence[float]) -> Tuple[float, float, bool]:
    """(eager, replay, settled) of alternating runs: the eager runs' median, the same less the median of what a replay took less than the run in front of it -- and whether the pairs agree on which of
    the two is faster. (No estimate of the scatter: three to five runs say nothing about it.)"""
    d = sorted(float(a) - float(b) for a, b in zip(eager_ms, graph_ms))
    if not d:
        return float("nan"), float("nan"), True
    mid = lambda v: 0.5 * (v[(len(v) - 1) // 2] + v[len(v) // 2])  # noqa: E731
    m, e, faster = mid(d), mid(sorted(float(a) for a in list(eager_ms)[:len(d)])), sum(x > 0 for x in d)
    return e, e - m, len(d) >= PAIRS and min(faster, len(d) - faster) <= AGAINST.get(len(d), len(d) // 5)


def decide_bucket(numeric_ok: bool, numeric_reason: str, eager_ms: float, graph_ms: float, gain_min: float, settled: bool = True) -> Tuple[bool, str]:
    """A bucket replays only with matching numbers AND a measured gain of more than ``gain_min`` (fraction of the eager time; 0 = any gain) that is no scatter of the clock (``settled``)."""
    if not numeric_ok:
        return False, f"numerics: {numeric_reason}"
    if not (eager_ms > 0 and math.isfinite(eager_ms) and math.isfinite(graph_ms)):
        return False, "timing unavailable"
    gain = 1.0 - graph_ms / eager_ms
    if gain <= gain_min:
        return False, f"no gain: replay {graph_ms:.1f} ms vs eager {eager_ms:.1f} ms ({100 * gain:+.0f}% <= {100 * gain_min:.0f}%)"
    if not settled:
        return False, f"no measured gain: replay {graph_ms:.1f} ms vs eager {eager_ms:.1f} ms ({100 * gain:+.1f}%) is within the scatter: {MAX_PAIRS} pairs of runs do not agree"
    return True, f"gain {100 * gain:+.0f}%"


#: what a MiB of the 5090 is worth a wide pass (ms): 1 405 experts that were not on it cost 256 ms of copies and 283 ms of the host's thread, 2.64 MiB each (Qwen, run 10, 23.12.2026, 14 464 rows)
MS_A_MIB = 0.14


def worth_their_memory(gains: Mapping[int, float], pool_mib: float, largest: int, ms_a_mib: float = MS_A_MIB) -> Tuple[Tuple[int, ...], str]:
    """The buckets that stay, by what they save less what their memory costs, both in ms (no share of our own, but a gain that costs the card's memory counts net). ``gains``: ms a
    replay of each passing bucket saves. The graphs share one pool whose size is the largest one's (``pool_mib`` for ``largest`` rows, taken as linear in the rows), and that memory would hold
    experts: every one of them missing costs a wide pass time. One pass of every kept width against one wide pass. -> (the buckets up to the best cut, why the others go)."""
    on = sorted(int(b) for b in gains)
    if not on or not pool_mib > 0 or largest <= 0:
        return tuple(on), ""
    net, price, best, total = [], [], 0, 0.0
    for b in on:
        total += float(gains[b])
        price.append(float(pool_mib) * b / float(largest) * float(ms_a_mib))
        net.append(total - price[-1])
        if net[-1] >= net[best]:
            best = len(net) - 1
    if best == len(on) - 1:
        return tuple(on), ""
    return tuple(on[:best + 1]), (f"saves {sum(gains[b] for b in on[best + 1:]):.1f} ms a pass, but its {price[-1] / ms_a_mib - price[best] / ms_a_mib:.0f} MiB would hold experts that save a wide "
                                  f"pass {price[-1] - price[best]:.1f} ms")


def selftest_rows(bucket: int, prev_bucket: int = 0) -> int:
    """The self-test chunk of a bucket: NOT the bucket's row count (the padding is exercised), but above the next smaller bucket
    (so the chunk pads to THIS bucket)."""
    return max(int(prev_bucket) + 1, int(bucket) - max(3, int(bucket) // 8), 1)


def round_line(round_no: Optional[int], graphed: bool, tokens: int, bucket: Optional[int] = None, reason: str = "") -> str:
    r = "-" if round_no is None else str(int(round_no))
    if graphed:
        return f"FORMHP-PFGRAPH round={r} graph tokens={int(tokens)} bucket={int(bucket) if bucket is not None else '-'}"
    return f"FORMHP-PFGRAPH round={r} eager tokens={int(tokens)} reason={reason or '-'}"


# ---------------------------------------------------------------------------------------------------------------------------------
# Round safety
# ---------------------------------------------------------------------------------------------------------------------------------
def _host_rt():
    try:
        from flliper.srt import formhp_worker_forward as fw

        return fw._HOST_RT
    except Exception:  # noqa: BLE001
        return None


def cursor_snapshot() -> Optional[Tuple[int, int]]:
    rt = _host_rt()
    cur = getattr(rt, "_cursor", None) if rt is not None else None
    if cur is None:
        return None
    return int(cur.round), int(cur.next_layer)


def _open_round_runtimes(rt: Any) -> List[Tuple[Optional[str], Any, Any]]:
    """(lane, runtime, graph runtime or None) of every window channel of the host runtime ``rt``: without lanes ``rt`` itself with
    its graph; with lanes (formhp-pdconc1b-lane-1029) lane P (straight to its runtime, never through the decode graph) and lane D
    (formhp-pdconc1b-fixlane-1030, Q1 S6: a pfgraph replay of few rows runs on lane D through ITS graph runtime -- the round was
    opened there, so its remaining windows go there too)."""
    lanes = getattr(rt, "lanes", None)
    if lanes is None:
        return [(None, rt, getattr(rt, "graph", None))]
    rt_p, rt_d = lanes.rt["P"], lanes.rt["D"]
    return [("P", rt_p, None), ("D", rt_d, getattr(rt_d, "graph", None))]


def finish_open_round(rows: int, device: Any, why: str) -> str:
    """A replay (or a capture step) stopped inside a round: run the remaining MoE windows with zero rows so the peers -- which walk
    0..L-1 per round -- reach the round end with the host. Nothing when no round is open or the window protocol itself broke
    (``cursor.broken``: the epoch is undefined, a dummy window would raise again). With lanes: every lane with an open round
    (lane P and lane D, formhp-pdconc1b-fixlane-1030 Q1 S6 -- before only lane P was looked at, a lane-D round left open by a
    replay of few rows killed the next ``before_replay`` at ``cur.expect(0)``)."""
    rt = _host_rt()
    if rt is None or getattr(rt, "_cursor", None) is None:
        return "no open round"
    lines: List[str] = []
    for lane, lrt, g in _open_round_runtimes(rt):
        cur = getattr(lrt, "_cursor", None)
        if cur is None or cur.next_layer == 0:
            continue
        tag = "" if lane is None else f" lane={lane}"
        if cur.broken is not None:
            lines.append(f"round {cur.round}{tag} open at layer {cur.next_layer} but the window protocol broke "
                         f"({type(cur.broken).__name__})")
            continue
        L = int(lrt.exchange.geometry.layers_per_round)
        H = int(_GEOMETRY.get("hidden") or lrt.exchange.geometry.hidden_size)
        k = int(_GEOMETRY.get("topk") or 1)
        T = max(1, int(rows))
        if lane == "D":
            T = min(T, max(1, int(lrt.exchange.geometry.max_decode_rows)))  # stays a lane-D window (the graph's slot)
        first = int(cur.next_layer)
        h = torch.zeros((T, H), dtype=torch.bfloat16, device=device)
        ids = torch.zeros((T, k), dtype=torch.int32, device=device)
        w = torch.zeros((T, k), dtype=torch.float32, device=device)
        rnd = int(cur.round)
        with eager_semantics():
            for layer in range(first, L):
                if g is not None:
                    g.moe_forward(layer, h, ids, w)
                else:
                    lrt.moe_forward(layer, h, ids, w)
        line = f"FORMHP-PFGRAPH round-complete round={rnd}{tag} dummy windows {first}..{L - 1} rows={T} ({why})"
        logger.error(line)
        lines.append(line)
    return "; ".join(lines) if lines else "no open round"


# ---------------------------------------------------------------------------------------------------------------------------------
# The runner
# ---------------------------------------------------------------------------------------------------------------------------------
def pfgraph_blocker(model_runner) -> Optional[str]:
    """Why this runner does NOT capture Form B prefill graphs, or ``None``."""
    if getattr(model_runner, "is_draft_worker", False):
        return "draft runner"
    why = pfgraph_off_why()
    if why is not None:
        return why
    if not torch.cuda.is_available():
        return "no CUDA device"
    rt = _host_rt()
    if rt is None or getattr(rt, "graph", None) is None:
        return "no Form B host graph runtime (the dry capture window needs it)"
    if getattr(model_runner, "pp_size", 1) != 1:
        return "pipeline parallel"
    model = getattr(model_runner, "model", None)
    name = type(model).__name__
    if "Qwen4Exp" not in name and not bool(getattr(model, "formhp_pfgraph_seams", False)):
        return (f"model {name} has no Form B prefill-graph seams (a model declares them with formhp_pfgraph_seams: a layer model "
                "whose forward is the body, every reader of live state behind a break; qwen4_exp, mistral_large_5 on the "
                "runtime's pools)")
    return None


#: ForwardBatch fields the prefill runner's static batch holds as graph slots (or decides itself) -- never taken from the live batch
_STATIC_FB_FIELDS = frozenset({
    "input_ids", "input_embeds", "positions", "out_cache_loc", "mrope_positions", "num_token_non_padded",
    "next_token_logits_buffer", "mamba_track_indices", "mamba_track_mask", "mamba_track_seqlens", "forward_mode",
    "global_forward_mode", "return_logprob", "return_pooled_hidden_states",
})


def carry_live_fields(live, static) -> int:
    """The breaks read the STATIC batch of a replay; the base runner builds it from a constructor call that drops every field it
    does not name (``pdflip_turn_tracks`` -- the turn anchor's second tracks the PLE / GDN breaks write --, ``_original_forward_mode``,
    pools, ...). Every field the static batch left None takes the live batch's value, except the graph slots. Returns how many."""
    import dataclasses

    if not dataclasses.is_dataclass(static):
        return 0
    n = 0
    for f in dataclasses.fields(static):
        name = f.name
        if name in _STATIC_FB_FIELDS or getattr(static, name, None) is not None:
            continue
        v = getattr(live, name, None)
        if v is not None:
            setattr(static, name, v)
            n += 1
    return n


def moe_standin(layer: int, h: torch.Tensor, ids: torch.Tensor, w: torch.Tensor, *, shared_out: Optional[torch.Tensor] = None,
                shared_fn: Any = None) -> torch.Tensor:
    """The self-test's MoE window (both sides, no peer): deterministic in the rows, the router ids / weights and the shared expert,
    so the comparison sees the router + shared-expert graph nodes and the live-row slicing of the break."""
    s = shared_out if shared_out is not None else (shared_fn() if shared_fn is not None else None)
    out = 0.5 * h.float() * w.float().sum(-1, keepdim=True) + torch.remainder(ids.float().sum(-1, keepdim=True), 7.0) * 1e-3
    if s is not None:
        out = out + s.float()
    return out.to(h.dtype)


def body_tensors(out: Any, hc: Any) -> List[torch.Tensor]:
    """What a captured / eager body produced, as a flat tensor list to compare: hidden + hc stream, or hidden + the DFlash aux list."""
    if isinstance(out, tuple):
        first, rest = out[0], out[1]
        extras = list(rest) if isinstance(rest, (list, tuple)) else [rest]
        return [first] + [t for t in extras if torch.is_tensor(t)]
    return [out] + ([hc] if torch.is_tensor(hc) else [])


def _make_runner_class():
    from flliper.srt.model_executor.cuda_graph_config import Backend
    from flliper.srt.model_executor.forward_batch_info import ForwardMode
    from flliper.srt.model_executor.forward_context import ForwardContext, forward_context
    from flliper.srt.model_executor.runner.prefill_cuda_graph_runner import PrefillCudaGraphRunner
    from flliper.srt.model_executor.runner.shape_key import ShapeKey
    from flliper.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import set_tc_piecewise_forward_context

    class FormhpPrefillGraphRunner(PrefillCudaGraphRunner):
        """``PrefillCudaGraphRunner`` with the breakable backend and the Form B buckets, pinned for THIS runner only (the server's
        prefill backend stays what the profile says for every other runner), plus the hc-stream output, the self-test and the
        per-round line."""

        def __init__(self, model_runner, buckets: Sequence[int]):
            import copy as _copy

            cfg = model_runner.server_args.cuda_graph_config
            saved = cfg.prefill
            pinned = _copy.copy(saved)
            pinned.backend = Backend.BREAKABLE
            pinned.bs = list(buckets)
            self._pf_disabled: Optional[str] = None
            self._pf_ok: Dict[int, str] = {}
            #: formhp-pfbucket-1102: replay failures are isolated PER BUCKET -- one failed replay of a bucket retries once on the next
            #: round (the near-OOM at replay time is a soft corridor matter, see the 1-GB rule); only two failures IN A ROW on the SAME
            #: bucket take that bucket eager for the boot. The other buckets keep their graphs either way.
            self._pf_fails: Dict[int, int] = {}
            self._pf_bucket_off: Dict[int, str] = {}
            self._pf_report: List[Dict[str, Any]] = []
            self._pf_eager_counts: Dict[str, int] = {}
            #: set by _run_forward when IT paired the body's hidden states with the hc stream (a DFlash body returns its own
            #: (hidden, aux list) pair, which passes through untouched)
            self._pf_wraps_hc = False
            cfg.prefill = pinned
            # formhp-prefill2-1027 (every Form B boot since 19:30, e.g. formb69 / formb74: "FORMHP-PFGRAPH
            # FALLBACK eager: ... Breakable CUDA graph is not compatible with memory saver mode" -> every prefill eager, dense
            # ~2.5 ms of fixed launch/Python cost per layer, dense_card 105-156 ms for a 64-row round): the breakable backend
            # refuses the memory saver because it cannot put its segments into the saver's cuda_graph tag (released by a pdflip
            # SLEEP). Form B never sleeps (no flip), so THIS runner's graphs are captured outside the tag: they stay resident and
            # valid through anything that pauses the tag. Every other runner keeps the server's memory-saver setting.
            sa = model_runner.server_args
            saver_saved = getattr(sa, "enable_memory_saver", False)
            if saver_saved:
                sa.override("formhp_pfgraph.outside_the_saver", enable_memory_saver=False)
                logger.info("FORMHP-PFGRAPH: the Form B host prefill graphs are captured OUTSIDE the memory saver's cuda_graph "
                            "tag (Form B does not sleep; the breakable backend cannot be tagged); every other runner keeps "
                            "--enable-memory-saver")
            pool_guard = _own_graph_pool()
            try:
                with pf_scope(moe_live=False), pool_guard:
                    super().__init__(model_runner)
            finally:
                cfg.prefill = saved
                if saver_saved:
                    sa.override("formhp_pfgraph.outside_the_saver", enable_memory_saver=saver_saved)
            inner = self.backend.replay

            def replay(shape_key, static_forward_batch, **kw):
                _BK.clear()  # formhp-pfbreaks-1103: this round's break figures only (not the warm-up / self-test breaks)
                out = inner(shape_key, static_forward_batch, **kw)
                if self._pf_wraps_hc and isinstance(out, tuple) and len(out) == 2:
                    # the body's hc stream (Qwen4ExpVLModel.forward keeps it on the module; a replay does not run that Python)
                    self.layer_model.last_hc_hidden_states = out[1]
                    return out[0]
                return out

            self.backend.replay = replay

        # -- capture: the body returns (hidden, hc stream) ----------------------------------------------------------------------
        def _run_forward(self, forward_batch, num_tokens):
            out = super()._run_forward(forward_batch, num_tokens)
            hc = getattr(self.layer_model, "last_hc_hidden_states", None)
            if torch.is_tensor(out) and torch.is_tensor(hc):
                self._pf_wraps_hc = True
                return (out, hc)
            return out

        def capture_prepare(self, num_tokens):
            # formhp-pfgraphfix-1027: every capture shape's dummy request (slot 0) starts from a fresh slot, not from what the
            # previous shape's warm-ups / capture left there (restored after the build by _window_state_guard)
            out = super().capture_prepare(num_tokens)
            _clear_request_slot(self.model_runner, 0)
            return out

        def load_batch(self, forward_batch, **kwargs):
            # the attention / GDN / QSA metadata of the live batch is built as the eager runner builds it (capture-mode flags
            # off): its only readers are the breaks, which run with eager semantics too
            with eager_semantics():
                static = super().load_batch(forward_batch, **kwargs)
            carry_live_fields(forward_batch, static)
            return static

        # -- eligibility + the per-round line ---------------------------------------------------------------------------------
        def _pf_eager_reason(self, fb) -> Optional[str]:
            if self._pf_disabled is not None:
                return f"disabled ({self._pf_disabled})"
            if _on_side_thread():
                # formhp-pdconc1b-ts-1029: the captured body, its static batch and the runner's capture state belong to the
                # scheduler thread's backend; the prefill side thread runs its chunk eager on its own backend
                return "pdconc side thread (eager on the side backend)"
            if fb.forward_mode != ForwardMode.EXTEND:
                return f"mode={getattr(fb.forward_mode, 'name', fb.forward_mode)}"
            if not replay_on():
                return f"switched off ({REPLAY_ENV}=0)"
            if not _router_f32.replays():
                return f"its router was recorded with {_router_f32.ENV} the other way"
            if int(fb.batch_size) != 1:
                return f"bs={int(fb.batch_size)}"
            n = int(len(fb.input_ids))
            if n > self.max_num_tokens:
                return "tokens>bucket"
            # formhp-pf2b-graphguard-1130 (408): while a PF2b episode holds weights / rows of this card the pass goes the eager way -- only
            # that branch reaches formhp_pf2b_exec.host_forward (stage pass or the episode's end, then the two guards of today's path)
            blk = _pf2b_block()
            if blk is not None:
                return blk
            bucket = self._pad_to_bucket(n, self.capture_num_tokens)
            if bucket not in self._pf_ok:
                return f"bucket {bucket} off (self-test)"
            off = self._pf_bucket_off.get(bucket)
            if off is not None:
                return f"bucket {bucket} off ({off})"
            # the captured BODY is the same for every hidden-state mode (only the eager tail -- logits processor -- reads the
            # batch's mode, and it reads the live one): the base equality check is not a replay condition here
            saved = self.capture_hidden_mode
            self.capture_hidden_mode = getattr(fb, "capture_hidden_mode", saved)
            try:
                if not super().can_run_graph(fb):
                    return "not replayable (input embeds / mm inputs / dp / pdflip eager switch)"
            finally:
                self.capture_hidden_mode = saved
            return None

        def can_run_graph(self, forward_batch) -> bool:
            reason = self._pf_eager_reason(forward_batch)
            if reason is None:
                return True
            if forward_batch.forward_mode == ForwardMode.EXTEND:
                snap = cursor_snapshot()
                logger.info(round_line(snap[0] if snap else None, False, len(forward_batch.input_ids), reason=reason))
            return False

        def execute(self, forward_batch, **kwargs):
            n = int(len(forward_batch.input_ids))
            bucket = self._pad_to_bucket(n, self.capture_num_tokens)
            snap = cursor_snapshot()
            reset_live_ple()
            try:
                with pf_scope(moe_live=True):
                    # formhp-smallgraph-1108: the replay's own growth (pass-only peak watch) is CHUNK-FIT's price point for this bucket
                    from flliper.srt import formhp_pfpool as _pp_g

                    _exec = super().execute
                    out = _pp_g.graph_replay_measured(n, bucket, lambda: _exec(forward_batch, **kwargs))
            except BaseException as exc:
                reset_live_ple()
                fails = self._pf_fails.get(bucket, 0) + 1
                self._pf_fails[bucket] = fails
                why = f"replay raised {type(exc).__name__}: {exc}"
                try:  # formhp-smallgraph-fix-1108 F4: the bucket's replay price goes with the failed replay (relearned from fresh replays)
                    from flliper.srt import formhp_pfpool as _pp_f

                    _pp_f.graph_replay_failed(bucket)
                except Exception:  # noqa: BLE001
                    pass
                try:
                    finish_open_round(n, forward_batch.input_ids.device, why)
                except BaseException as exc2:  # noqa: BLE001 -- the original error is the one that propagates
                    logger.error("FORMHP-PFGRAPH round-complete failed: %s: %s", type(exc2).__name__, exc2)
                if fails >= 2:
                    self._pf_bucket_off[bucket] = why
                    self._pf_publish_live()
                    logger.error("FORMHP-PFGRAPH bucket %d off after %d replays in a row (%s) -- this bucket runs eager for the boot, "
                                 "the other buckets keep their graphs", bucket, fails, why)
                else:
                    logger.info("FORMHP-PFGRAPH bucket %d: %s -- retried once on the next round (near-OOM at replay time is soft; "
                                "the graphs stay armed)", bucket, why)
                raise
            if self._pf_fails.get(bucket):
                self._pf_fails[bucket] = 0
            logger.info(round_line(snap[0] if snap else None, True, n, bucket=bucket))
            return out

        def _pf_publish_live(self) -> None:
            """formhp-smallgraph-fix-1108 F1: CHUNK-FIT's replay price applies only to the buckets this runner REALLY replays (self-test passed,
            captured -- the OOM retry captures fewer than configured --, not off after two failed replays)."""
            try:
                from flliper.srt import formhp_pfpool as _pp_l

                live = () if self._pf_disabled is not None else tuple(sorted(b for b in self._pf_ok if b not in self._pf_bucket_off))
                _pp_l.set_graph_live(live)
            except Exception:  # noqa: BLE001 -- an unpublished set: no runner state for the price
                pass

        # -- self-test --------------------------------------------------------------------------------------------------------
        def _pf_eager_body(self, fb, positions) -> List[torch.Tensor]:
            with forward_context(ForwardContext(attn_backend=self.model_runner.attn_backend)):
                out = self.layer_model.forward(fb.input_ids, positions, fb, None)
            # a body without an hc stream (Mistral Large 5: the wide residual is folded into the hidden states it returns)
            return body_tensors(out, getattr(self.layer_model, "last_hc_hidden_states", None))

        def _pf_replay_body(self, fb, bucket: int, rows: int) -> List[torch.Tensor]:
            static_fb = self.load_batch(fb)
            with (
                forward_context(ForwardContext(attn_backend=self.model_runner.attn_backend)),
                set_tc_piecewise_forward_context(
                    static_fb,
                    self.attention_layers,
                    self.quant_config,
                    self.moe_layers,
                    self.moe_fusions,
                    dsa_indexers=self.dsa_indexers,
                    num_tokens=bucket,
                    raw_num_tokens=rows,
                ),
            ):
                out = self.backend.replay(ShapeKey(size=bucket), static_fb)
            return body_tensors(out, self.layer_model.last_hc_hidden_states if self._pf_wraps_hc else None)

        def selftest(self, gain_min: float, prefix_len: int = SELFTEST_PREFIX) -> None:
            """Every bucket: a prefix-free chunk (numbers + timing). The smallest bucket also: a chunk on a cached prefix (numbers
            only; the prefix path -- GDN initial state, attention over the prefix, QSA prefix keys -- lives in the breaks, so one
            bucket proves it; a failure there turns every bucket off). The MoE window is ``moe_standin`` on both sides."""
            rt = _host_rt()
            g = getattr(rt, "graph", None)
            if g is None:
                raise PfGraphRefused("selftest", "no host graph runtime")
            g.moe_forward = moe_standin  # instance attribute: the self-test's window on BOTH sides, removed below
            try:
                prev = 0
                buckets = sorted(int(b) for b in self.capture_num_tokens)
                for bucket in buckets:
                    rows = selftest_rows(bucket, prev)
                    prev = bucket
                    rep = self._pf_guarded_case(bucket, rows, 0, gain_min)
                    self._pf_report.append(rep)
                    if rep.get("on"):
                        self._pf_ok[bucket] = rep["why"]
                    _log_selftest(rep)
                if self._pf_ok and prefix_len > 0:
                    b0 = buckets[0]
                    # nemochonk-1220 (k27): the prefix run is an eager forward through THIS runner's static buffers (capture_prepare(prefix)),
                    # which hold at most its largest bucket -- after a TRIM to [96] a 128-token prefix did not fit: device 20.12.
                    # (1-Mio. boot e4e2e99101) "FORMHP-PFGRAPH selftest bucket=96 prefix=128 ... -> OFF (self-test raised RuntimeError: The
                    # size of tensor a (96) must match the size of tensor b (128) at non-singleton dimension 0)" -- the input_ids copy of the
                    # prefix run -- and the failed prefix case turned the bucket that had passed with +14 % off. The prefix the buffers hold.
                    pfx = min(int(prefix_len), int(buckets[-1]))
                    rep = self._pf_guarded_case(b0, selftest_rows(b0, 0), pfx, None)
                    _log_selftest(rep)
                    if not rep.get("on"):
                        for r in self._pf_report:
                            if r.get("on"):
                                r["on"] = False
                                r["why"] = f"prefix case failed: {rep.get('why')}"
                        self._pf_ok.clear()
                    self._pf_report.append(rep)
            finally:
                try:
                    del g.moe_forward
                except AttributeError:
                    pass
                self._pf_publish_live()  # formhp-smallgraph-fix-1108 F1

        def _pf_guarded_case(self, bucket: int, rows: int, prefix: int, gain_min: Optional[float]) -> Dict[str, Any]:
            try:
                # formhp-prefill2-1027 (formb76: every bucket "self-test raised AssertionError: no forward context
                # active"): the case reads the request pool (get_req_to_token_pool) before any forward publishes a context
                with forward_context(ForwardContext(attn_backend=getattr(self.model_runner, "attn_backend", None))):
                    return self._pf_selftest_case(bucket, rows, prefix, gain_min)
            except Exception as exc:  # noqa: BLE001 -- a failing self-test turns the bucket off, never the boot
                try:
                    torch.cuda.synchronize()
                except Exception as _gone:  # noqa: BLE001
                    from flliper.srt.formhp_swallowed import note_poison

                    note_poison("formhp_pfgraph, the guarded self-test", _gone)
                return {"bucket": bucket, "rows": rows, "prefix": prefix, "on": False,
                        "why": f"self-test raised {type(exc).__name__}: {str(exc)[:200]}"}

        def _pf_fill(self, fb, ids: torch.Tensor, locs: torch.Tensor, start: int) -> torch.Tensor:
            n = int(ids.shape[0])
            fb.input_ids.copy_(ids.to(fb.input_ids.device, fb.input_ids.dtype))
            fb.out_cache_loc.copy_(locs.to(fb.out_cache_loc.device, fb.out_cache_loc.dtype))
            positions = self._get_layer_model_positions(fb)
            for pos in {id(positions): positions, id(fb.positions): fb.positions}.values():
                if pos is not None:
                    pos.copy_(torch.arange(start, start + n, device=pos.device, dtype=pos.dtype).expand_as(pos))
            return positions

        @staticmethod
        def _pf_set_prefix(fb, prefix: int, rows: int) -> None:
            total = int(prefix) + int(rows)
            fb.seq_lens.fill_(total)
            if fb.orig_seq_lens is not None:
                fb.orig_seq_lens.fill_(total)
            fb.extend_prefix_lens.fill_(int(prefix))
            fb.seq_lens_cpu = torch.tensor([total], dtype=fb.seq_lens_cpu.dtype)
            fb.seq_lens_sum = total
            fb.extend_prefix_lens_cpu = [int(prefix)]

        def _pf_selftest_case(self, bucket: int, rows: int, prefix: int, gain_min: Optional[float]) -> Dict[str, Any]:
            from flliper.srt.model_executor.forward_context import get_req_to_token_pool

            mr = self.model_runner
            total = int(prefix) + int(rows)
            # formhp-pfgraphm-1027: the reference run computes the same leading tokens at the bucket's row count (the chunk
            # continued by bucket - rows more tokens) -- its KV pages and ids reach prefix + bucket
            total_b = int(prefix) + max(int(bucket), int(rows))
            # distinct KV pages (attention reads its own rows and the prefix back through req_to_token)
            alloc = getattr(mr, "token_to_kv_pool_allocator", None)
            page = int(getattr(alloc, "page_size", 1) or 1)
            locs = alloc.alloc(int(math.ceil(total_b / page) * page)) if alloc is not None else None
            if locs is None:
                return {"bucket": bucket, "rows": rows, "prefix": prefix, "on": False, "why": "no free KV pages for the self-test"}
            pool = get_req_to_token_pool()
            req = 0  # capture_prepare's request slot
            saved_row = pool.req_to_token[req, :total_b].clone()
            state = _SlotState(pool, req, self.device, self.layer_model)
            try:
                # formhp-pfgraphfix-1027 (formb94 _5e3fb5873b_1027_092407 lines 1550-2430: every bucket OFF "non-finite rows in the
                # replay; first_nonfinite=gdn@0:output" while the eager forward of the same case was non-finite too -- nan-guard
                # "layer 0: MoE INPUT already non-finite in 56 rows"): the case started from slot 0's LEFTOVER state (decode capture
                # dummies + every prefill capture / warm-up forward wrote it, the nan-guard saw it go non-finite from bucket 128 on).
                # The chunk (and the prefix run of the prefix case) starts from a fresh request's slot, as at serving time.
                state.start_fresh()
                pool.req_to_token[req, :total_b] = locs[:total_b].to(pool.req_to_token.dtype)
                vocab = int(getattr(mr.model_config, "vocab_size", 32000))
                gen = torch.Generator(device="cpu").manual_seed(0x5EED + 7 * bucket + prefix)
                ids = torch.randint(min(100, vocab - 2), vocab - 1, (total_b,), generator=gen)
                if prefix:
                    pfb, p_backend = self.capture_prepare(prefix)
                    p_pos = self._pf_fill(pfb, ids[:prefix], locs[:prefix], 0)
                    with torch.no_grad():
                        p_backend.init_forward_metadata(pfb)
                        self._pf_eager_body(pfb, p_pos)
                    torch.cuda.synchronize()
                    state.save()  # the state after the prefix = the chunk's initial state, for both runs
                # formhp-pfgraphm-1027 (formb96 _145f353f3d_1027_095349: bucket 64 rel_hidden 0.0000, every bucket >= 96
                # 0.038-0.0524 -- bucket 192 OFF at 0.0524): the replay's dense GEMMs run at the BUCKET's row count, the eager
                # body at the live one; the NVFP4 linears (Marlin) pick their tiling / K-slicing by M, so the bf16 rounding of
                # every live row differs with M and adds up over 48 layers (M <= 64: one tiling, bit-identical). That is the
                # M-dependence any eager chunking has too, not a graph defect. The gate's reference is the eager body at the
                # bucket's M on the same leading tokens (causal: rows [0, rows) are the same function of the same inputs); the
                # eager run at the live M stays the timing reference and is compared for the line (m_floor, vs_rows).
                fbb, attn_b = self.capture_prepare(int(total_b) - int(prefix))
                pos_b = self._pf_fill(fbb, ids[prefix:total_b], locs[prefix:total_b], prefix)
                if prefix:
                    self._pf_set_prefix(fbb, prefix, int(total_b) - int(prefix))
                state.load()
                torch.cuda.synchronize()
                with torch.no_grad():
                    attn_b.init_forward_metadata(fbb)
                    eb_out = [t[:rows].clone() for t in self._pf_eager_body(fbb, pos_b)]
                torch.cuda.synchronize()
                del fbb, pos_b
                # the live-M batch is built AFTER the bucket one: both are views of the runner's static buffers
                fb, attn_backend = self.capture_prepare(rows)
                positions = self._pf_fill(fb, ids[prefix:total], locs[prefix:total], prefix)
                if prefix:
                    self._pf_set_prefix(fb, prefix, rows)

                def eager_run():
                    state.load()
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    with torch.no_grad():
                        attn_backend.init_forward_metadata(fb)
                        outs = self._pf_eager_body(fb, positions)
                    torch.cuda.synchronize()
                    return [t[:rows].clone() for t in outs], (time.perf_counter() - t0) * 1e3

                def graph_run():
                    state.load()
                    reset_live_ple()
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    with torch.no_grad(), pf_scope(moe_live=False), self.backend.replay_session(), _diag_scope() as dg:
                        outs = self._pf_replay_body(fb, bucket, rows)
                    diag["first"] = diag["first"] or dg["first"]
                    diag["checked"] = max(diag["checked"], dg["seen"])
                    torch.cuda.synchronize()
                    reset_live_ple()
                    return [t[:rows].clone() for t in outs], (time.perf_counter() - t0) * 1e3

                diag = {"first": None, "checked": 0}
                eager_run()
                graph_run()
                e_out, e_ms = eager_run()
                g_out, g_ms = graph_run()
                es, gs, settled = [e_ms], [g_ms], True
                if gain_min is not None:
                    # qwen-uebertrag-1223 (any measured gain counts): as many runs as the clock's scatter asks for, no share the replay must win by
                    while len(es) < PAIRS or (not settled and len(es) < MAX_PAIRS):
                        es.append(eager_run()[1])
                        gs.append(graph_run()[1])
                        e_ms, g_ms, settled = paired(es, gs)
            finally:
                state.restore_original()
                pool.req_to_token[req, :total_b] = saved_row
                alloc.free(locs)
            ok, why, rels = compare_lists(eb_out, g_out)  # the gate: the replay against the eager body at the same M
            rels_rows = compare_lists(e_out, g_out)[2]  # the replay against the eager body at the live M (the old reference)
            rels_m = compare_lists(e_out, eb_out)[2]  # eager at the live M against eager at the bucket's M: the M floor
            rep = {"bucket": bucket, "rows": rows, "prefix": prefix, "rel_hidden": rels[0] if rels else None,
                   "rel_hc": max(rels[1:]) if len(rels) > 1 else None, "eager_ms": e_ms, "graph_ms": g_ms,
                   "m_floor": rels_m[0] if rels_m else None, "vs_rows": rels_rows[0] if rels_rows else None}
            if gain_min is None:
                rep["on"], rep["why"] = (ok, "numbers match" if ok else f"numerics: {why}")
            else:
                rep["on"], rep["why"] = decide_bucket(ok, why, e_ms, g_ms, gain_min, settled)
            if not ok:  # formhp-prefill3-1027: where the replay first went non-finite (the break inputs = the captured segments)
                rep["why"] += (f"; first_nonfinite={diag['first']}" if diag["first"] else
                               f"; first_nonfinite=after the last break (breaks checked: {diag['checked']})")
            return rep

    return FormhpPrefillGraphRunner


def _log_selftest(rep: Dict[str, Any]) -> None:
    logger.info(
        "FORMHP-PFGRAPH selftest bucket=%d prefix=%s rows=%s rel_hidden=%s rel_hc=%s eager_ms=%s graph_ms=%s m_floor=%s vs_rows=%s "
        "-> %s (%s)",
        int(rep.get("bucket", 0)), rep.get("prefix", 0), rep.get("rows", "-"), _fmt(rep.get("rel_hidden")), _fmt(rep.get("rel_hc")),
        _fmt(rep.get("eager_ms")), _fmt(rep.get("graph_ms")), _fmt(rep.get("m_floor")), _fmt(rep.get("vs_rows")),
        "ON" if rep.get("on") else "OFF", rep.get("why", "-"),
    )


class _SlotState:
    """The whole recurrent state of the self-test request's mamba slot (GDN conv + SSM, and -- registered as slot siblings -- the
    PLE short-conv and N-gram rows), snapshot through the pool's own host copy: every run starts from the same state, and the slot
    is given back as it was. Without the hybrid pool's copy API: the PLE short-conv rows only (a prefix-free extend reads them)."""

    def __init__(self, pool, req: int, device, layer_model):
        self.mp = None
        self.phys = None
        self.orig = None
        self.cur = None
        self.ple: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        self.ple_orig: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        try:
            idx = torch.tensor([int(req)], dtype=torch.int64, device=pool.req_index_to_mamba_index_mapping.device)
            slot = pool.get_mamba_indices(idx)
            self.phys = pool.translate_mamba_indices(slot)
            self.mp = pool.mamba_pool
            self.orig = self.mp.get_cpu_copy(self.phys)
            self.cur = self.orig
            return
        except Exception:  # noqa: BLE001 -- not a hybrid pool with the host-copy API: the PLE rows only
            self.mp = None
        try:
            slot = pool.get_mamba_indices(torch.tensor([int(req)], device=device)).long()
        except Exception:  # noqa: BLE001
            return
        for layer in getattr(layer_model, "layers", []):
            lid = getattr(getattr(layer, "ple", None), "layer_id", None)
            if lid is None:
                continue
            try:
                cache = pool.short_conv_layer_cache(lid)
            except Exception:  # noqa: BLE001
                continue
            self.ple.append((cache, slot, cache.index_select(0, slot).clone()))
        self.ple_orig = list(self.ple)

    def start_fresh(self) -> None:
        """formhp-pfgraphfix-1027: the slot as a NEWLY ADMITTED request gets it becomes the runs' start state (``load``): serving
        clears it before the first extend (``ModelRunner`` ``mamba_clear_indices`` -> ``MambaPool.clear_slots``: conv + SSM zero, the
        PLE short-conv / N-gram siblings reset). The original content stays the snapshot ``restore_original`` writes back."""
        if self.mp is not None:
            clear = getattr(self.mp, "clear_slots", None)
            if clear is not None:
                clear(self.phys)
            else:  # a pool without the clear API: the zero state through the same copy path
                self.mp.load_cpu_copy(_zeros_like_copy(self.orig), self.phys)
            self.cur = self.mp.get_cpu_copy(self.phys)
        else:
            self.ple = [(c, s, torch.zeros_like(rows)) for c, s, rows in self.ple]
            self._load_ple(self.ple)

    def save(self) -> None:
        if self.mp is not None:
            self.cur = self.mp.get_cpu_copy(self.phys)
        else:
            self.ple = [(c, s, c.index_select(0, s).clone()) for c, s, _ in self.ple]

    @staticmethod
    def _load_ple(entries) -> None:
        for c, s, rows in entries:
            c.index_copy_(0, s, rows)

    def load(self) -> None:
        if self.mp is not None:
            self.mp.load_cpu_copy(self.cur, self.phys)
        else:
            self._load_ple(self.ple)

    def restore_original(self) -> None:
        if self.mp is not None:
            if self.orig is not None:
                self.mp.load_cpu_copy(self.orig, self.phys)
        else:
            self._load_ple(getattr(self, "ple_orig", []))


def _zeros_like_copy(copy: Any) -> Any:
    """A pool host copy (tensor / nested tuple-list of tensors) with every tensor zeroed; anything else passes through."""
    if torch.is_tensor(copy):
        return torch.zeros_like(copy)
    if isinstance(copy, (list, tuple)):
        out = [_zeros_like_copy(x) for x in copy]
        return tuple(out) if isinstance(copy, tuple) else out
    return copy


def _clear_request_slot(model_runner: Any, req: int = 0) -> bool:
    """formhp-pfgraphfix-1027: zero request slot ``req``'s recurrent state through the pool's own clear (what a newly admitted
    request gets). Used before every capture shape: capture_prepare's dummy request is slot 0, and every capture / warm-up forward
    reads it as the GDN initial state and writes its final state back -- carried from shape to shape (formb94: nan-guard non-finite
    from bucket 128 on). The build guard writes the original slot back afterwards. Best effort: False when there is no such API."""
    pool = getattr(model_runner, "req_to_token_pool", None)
    mp = getattr(pool, "mamba_pool", None)
    clear = getattr(mp, "clear_slots", None)
    if clear is None:
        return False
    try:
        idx = torch.tensor([int(req)], dtype=torch.int64, device=pool.req_index_to_mamba_index_mapping.device)
        clear(pool.translate_mamba_indices(pool.get_mamba_indices(idx)))
        return True
    except Exception as exc:  # noqa: BLE001 -- hygiene only: the self-test starts fresh on its own
        logger.debug("FORMHP-PFGRAPH capture: request slot %d not cleared (%s: %s)", req, type(exc).__name__, exc)
        return False


def _fmt(v: Any) -> str:
    if v is None:
        return "-"
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not math.isfinite(f):
        return "inf"
    return f"{f:.4f}" if abs(f) < 1 else f"{f:.1f}"


def _free_mib(model_runner) -> float:
    try:
        from flliper.srt.utils import get_available_gpu_memory

        return float(get_available_gpu_memory(model_runner.device, model_runner.gpu_id, empty_cache=False)) * 1024.0
    except Exception:  # noqa: BLE001
        return float("nan")


class _own_graph_pool:
    """formhp-prefill2-1027: the Form B host prefill graphs capture into THEIR OWN memory pool, not the lane's pool the decode
    graphs were captured into (runner_utils/pool.py shares it on the argument "the phases never replay concurrently"). A prefill
    build that falls back then frees everything it captured (its graphs are the pool's only users: formb76 left pool_mib=728 in
    the shared pool), and no prefill capture can hand a decode graph's addresses to anything. Around the runner's construction
    (backend + capture) the lane's pool entry is swapped and restored, with the NCCL allocator's graph-pool id."""

    def __init__(self):
        self.prev = None
        self.key = None
        self.pool = None
        self.active = False

    def __enter__(self):
        try:
            from flliper.srt.runtime_context import current_lane_id, get_resources

            if not torch.cuda.is_available():
                return self
            pools = get_resources().graph_memory_pool
            self.key = current_lane_id()
            self.prev = pools.get(self.key)
            self.pool = torch.cuda.graph_pool_handle()
            pools[self.key] = self.pool
            self.active = True
        except Exception as exc:  # noqa: BLE001 -- the shared pool then (named)
            logger.warning("FORMHP-PFGRAPH own graph pool not set up (%s: %s): the prefill graphs share the lane's pool",
                           type(exc).__name__, exc)
        return self

    def __exit__(self, *exc):
        if self.active:
            from flliper.srt.runtime_context import get_resources

            pools = get_resources().graph_memory_pool
            if self.prev is None:
                pools.pop(self.key, None)
            else:
                pools[self.key] = self.prev
            try:
                from flliper.srt.distributed.device_communicators.pynccl_allocator import set_graph_pool_id

                set_graph_pool_id(self.prev)
            except Exception:  # noqa: BLE001
                pass
            self.active = False
        return False


class _window_state_guard:
    """formhp-prefill2-1027: the decode graph window's device state (GraphStats err / cold / heat, GraphState d_state) as it was
    before the prefill-graph build, restored after it -- success or fall-back. Nothing a capture, warm-up or self-test forward
    did can reach the next decode drain (formb76: TierMapError from capture-time router ids in the cumulative err counter)."""

    def __init__(self, g: Any, model_runner: Any = None):
        self.g = g
        self.mr = model_runner
        self.saved: List[Tuple[torch.Tensor, torch.Tensor]] = []
        self.rows: List[Tuple[torch.Tensor, Any, torch.Tensor]] = []
        self.slot: Any = None

    def _snapshot_memory(self) -> None:
        """formhp-prefill2-1027 (formb77: the decode drain raised the same 158400 with the window state restored): the capture /
        warm-up / self-test forwards also WRITE the model state their dummy request uses -- request slot 0's recurrent state
        (GDN conv + SSM, PLE short-conv, N-gram rows: capture_prepare's req_pool_indices = arange(bs)) and KV page 0 (the
        out_cache_loc slot starts at zeros). The decode capture's dummies and every padded decode row read exactly those. Both are
        snapshot here and written back after the build."""
        mr = self.mr
        if mr is None:
            return
        pool = getattr(mr, "req_to_token_pool", None)
        if pool is not None:
            try:
                lm = getattr(getattr(mr, "model", None), "model", None)
                self.slot = _SlotState(pool, 0, getattr(mr, "device", "cuda"), lm)
            except Exception as exc:  # noqa: BLE001 -- named, the rest of the guard still runs
                logger.warning("FORMHP-PFGRAPH guard: request slot 0 state not snapshot (%s: %s)", type(exc).__name__, exc)
                self.slot = None
        kv = getattr(mr, "token_to_kv_pool", None)
        if kv is None:
            return
        page = max(1, int(getattr(kv, "page_size", 1) or 1))
        size = int(getattr(kv, "size", 0) or 0)
        idx = torch.arange(page, dtype=torch.int64)
        seen = set()

        def visit(t):
            if not torch.is_tensor(t) or id(t) in seen or t.dim() < 1 or t.shape[0] < max(page, size):
                return
            seen.add(id(t))
            i = idx.to(t.device)
            self.rows.append((t, i, t.index_select(0, i).clone()))

        try:
            values = list(vars(kv).values())
        except TypeError:  # a slots class: nothing to scan
            values = []
        for v in values:
            if torch.is_tensor(v):
                visit(v)
            elif isinstance(v, (list, tuple)):
                for x in v:
                    visit(x)

    def _restore_memory(self) -> int:
        n = 0
        if self.slot is not None:
            try:
                self.slot.restore_original()
                n += 1
            except Exception as exc:  # noqa: BLE001
                logger.warning("FORMHP-PFGRAPH guard: request slot 0 state not restored (%s: %s)", type(exc).__name__, exc)
        for t, i, v in self.rows:
            try:
                t.index_copy_(0, i, v)
                n += 1
            except Exception:  # noqa: BLE001
                pass
        return n

    def __enter__(self):
        try:
            if torch.cuda.is_available():
                torch.cuda.synchronize()  # stream-synchronous: everything queued before the build is in the snapshot
        except Exception:  # noqa: BLE001
            pass
        self._snapshot_memory()
        g = self.g
        st = getattr(g, "stats", None) if g is not None else None
        tensors = []
        if st is not None:
            tensors += [getattr(st, n, None) for n in ("err", "cold", "heat")]
        state = getattr(g, "state", None) if g is not None else None
        tensors.append(getattr(state, "d_state", None))
        for t in tensors:
            if torch.is_tensor(t):
                self.saved.append((t, t.clone()))
        return self

    def __exit__(self, *exc):
        try:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        except Exception:  # noqa: BLE001
            pass
        changed = 0
        for t, v in self.saved:
            try:
                if not torch.equal(t, v):
                    changed += 1
                t.copy_(v)
            except Exception:  # noqa: BLE001
                pass
        st = getattr(self.g, "stats", None) if self.g is not None else None
        if st is not None and hasattr(st, "_pending"):
            st._pending = False  # a snapshot taken during the build is never drained
        state = getattr(self.g, "state", None) if self.g is not None else None
        d = getattr(state, "d_state", None) if state is not None else None
        if torch.is_tensor(d) and getattr(self.g, "dry_depth", 0) == 0:
            # formhp-prefill3-1027 (formb78: "decode window words restored (1 changed)", then 146 decode rounds ran
            # on the host alone -- the peers still expected seq 48 when the next eager prefill sent round 147's header 7056,
            # FormhpHeaderMismatch on both 3080s): the restore wrote back an ABORT word that held the DRY sentinel while the
            # Python flag (GraphState.dry) said clear -- clear_dry() only writes when that flag is set, so every later decode
            # replay ran DRY (no put, no peer). The abort word is never restored to DRY: the device word and the flag are set
            # clear together; a REAL abort found in the snapshot is kept (sticky by design).
            try:
                from flliper.srt.formhp_graph_window import DRY_WORD, ST_ABORT

                snap = next((v for t, v in self.saved if t is d), None)
                was = int(snap[ST_ABORT]) & ((1 << 64) - 1) if snap is not None else 0
                if was in (0, DRY_WORD & ((1 << 64) - 1)):
                    d[ST_ABORT].fill_(0)
                if hasattr(state, "dry"):
                    state.dry = False
            except Exception as exc:  # noqa: BLE001 -- named: a dry word left armed would mute the peers
                logger.error("FORMHP-PFGRAPH guard: the decode window's abort word could not be cleared (%s: %s)",
                             type(exc).__name__, exc)
        mem = self._restore_memory()
        try:
            if torch.cuda.is_available():
                torch.cuda.synchronize()  # the restore is complete before anything after the build runs
        except Exception:  # noqa: BLE001
            pass
        logger.info("FORMHP-PFGRAPH guard: decode window words restored (%d changed), request slot 0 state + %d KV page-0 "
                    "tensor(s) written back", changed, max(0, mem - (1 if self.slot is not None else 0)))
        if changed:
            logger.warning("FORMHP-PFGRAPH the prefill-graph build changed %d device word set(s) of the decode graph window; "
                           "restored (the next decode drain sees the state before the build)", changed)
        return False


def _drop_graphs(runner) -> None:
    try:
        runner.backend.cleanup()
    except Exception:  # noqa: BLE001
        pass
    gc.collect()
    try:
        torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def build_host_prefill_graph(model_runner):
    """``ModelRunner.init_prefill_cuda_graph`` seam for the Form B host: the captured + self-tested runner, or the eager runner with a
    ``FORMHP-PFGRAPH FALLBACK`` line naming why. Never raises for a recoverable failure (a stream still capturing after the failure
    cannot be recovered and re-raises, like the decode capture's fallback)."""
    eager = model_runner.eager_runner
    why = pfgraph_blocker(model_runner)
    if why is not None:
        logger.info("FORMHP-PFGRAPH off: %s -- prefill runs eagerly", why)
        return eager
    buckets = configured_buckets()
    # a bucket the door-size device window would take (<= its rows) runs that window at capture on router output the capture
    # never executed: only buckets above it are captured (a live chunk of <= max_rows still replays: its window is a live break)
    max_rows = int(getattr(getattr(_host_rt(), "graph", None), "max_rows", 0) or 0)
    dropped = [b for b in buckets if b <= max_rows]
    buckets = tuple(b for b in buckets if b > max_rows)
    if dropped:
        logger.info("FORMHP-PFGRAPH buckets %s dropped: not above the %d-row door window", dropped, max_rows)
    if not buckets:
        logger.info("FORMHP-PFGRAPH off: no bucket above the %d-row door window -- prefill runs eagerly", max_rows)
        return eager
    try:
        if model_runner.server_args.cuda_graph_config.prefill.backend == "disabled":
            logger.info(
                "FORMHP-PFGRAPH: --cuda-graph-backend-prefill=disabled stays in force for every other runner (draft, peers); "
                "the Form B host target captures its own prefill buckets (FLLIPER_FORMHP_PFGRAPH=0 turns them off)")
    except Exception:  # noqa: BLE001 -- a config without the field: nothing to say
        pass
    ex = getattr(_host_rt(), "exchange", None)
    ex0 = dict(getattr(ex, "stats", None) or {})
    with _window_state_guard(getattr(_host_rt(), "graph", None), model_runner):
        res = _build_guarded(model_runner, buckets, eager)
    # formhp-prefill3-1027: the build must never talk to the 3080s (formb78: they fell out of step after it) -- named if it did
    ex1 = dict(getattr(ex, "stats", None) or {})
    moved = {k: (ex0.get(k), v) for k, v in ex1.items() if ex0.get(k) != v}
    if moved:
        logger.error("FORMHP-PFGRAPH the prefill-graph build MOVED the exchange counters %s: it talked to the peers (it must not)",
                     moved)
    else:
        logger.info("FORMHP-PFGRAPH peer exchange untouched by the build (exchange counters equal before and after)")
    return res


def oom_retry_on() -> bool:
    """formhp-pfgraphoom-1102: FLLIPER_FORMHP_PFGRAPH_OOM_RETRY (default on) -- a capture that runs out of memory is retried without
    its largest bucket, one bucket per step, instead of taking every prefill eager. 0 = the first OOM is the FALLBACK as before."""
    v = str(os.environ.get("FLLIPER_FORMHP_PFGRAPH_OOM_RETRY", "1") or "1").strip().lower()
    return v not in ("0", "false", "off", "no")


def trim_on() -> bool:
    """nemochonk-1219 (p3): FLLIPER_FORMHP_PFGRAPH_TRIM (default on) -- the buckets the self-test turned off give their graphs back:
    the set is captured again without them. 0 = every captured bucket stays captured as before (the comparison)."""
    v = str(os.environ.get("FLLIPER_FORMHP_PFGRAPH_TRIM", "1") or "1").strip().lower()
    return v not in ("0", "false", "off", "no")


def capture_oom(exc: BaseException) -> bool:
    """True for a CUDA out-of-memory raised by the capture (torch.OutOfMemoryError, or the AcceleratorError 'CUDA error: out of memory'
    a cudaMalloc inside a stream capture raises: formb230ah/ai 1102)."""
    oom_t = getattr(torch.cuda, "OutOfMemoryError", None) or getattr(torch, "OutOfMemoryError", None)
    if oom_t is not None and isinstance(exc, oom_t):
        return True
    return "out of memory" in str(exc).lower()


def _release_after_failure() -> None:
    """Return a failed capture's segments to the driver. Runs AFTER the ``except`` block: inside it the exception's traceback still
    holds the half-built runner (its graphs and its own pool), so a gc.collect + empty_cache there frees nothing of it."""
    gc.collect()
    try:
        torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


#: formhp-pfgraphoom-1102 (review 73 MUSS): the bucket set that fit, per form key and card, in the VRAM ledger's store (the same file and
#: lock as the OOM step, ``formhp_vram_ledger.update_card``), field of the card entry
STORE_FIELD = "pfgraph_fit"
#: the next boot probes one bucket above the stored fit again once its free MiB before the build is at least this much above the
#: free MiB the failed larger set had (free VRAM rose: a fix in the code, a smaller plan); without a recorded failure it probes at once
PROBE_UP_MIB = 64


def _ledger():
    """The armed VRAM ledger of this process (key, card, boot, store path), or None (no ledger: nothing is persisted)."""
    try:
        from flliper.srt import formhp_vram_ledger as vl

        led = vl.current()
    except Exception:  # noqa: BLE001
        return None
    return led if led is not None and getattr(led, "key", "") else None


def stored_fit(led: Any, configured: Sequence[int]) -> Optional[Dict[str, Any]]:
    """The stored fit record of this form key + card for THIS configured bucket set (another set: none)."""
    if led is None:
        return None
    try:
        from flliper.srt import formhp_vram_ledger as vl

        rec = vl.card_entry(led.key, led.card, led.path).get(STORE_FIELD)
    except Exception:  # noqa: BLE001 -- an unreadable store: start from the configured set
        return None
    if not isinstance(rec, dict) or [int(x) for x in rec.get("configured") or ()] != [int(x) for x in configured]:
        return None
    return rec


def start_buckets(configured: Sequence[int], rec: Optional[Mapping[str, Any]], free_mib: float) -> Tuple[Tuple[int, ...], str]:
    """The set this boot captures first: the configured set without a stored fit; else the stored fit, one bucket more when the free MiB
    before the build rose ``PROBE_UP_MIB`` above the failed larger set's (or no failure is recorded: step-by-step upward)."""
    conf = tuple(int(b) for b in configured)
    if not rec:
        return conf, "no stored fit"
    fit = tuple(int(b) for b in rec.get("fit") or ())
    if fit != conf[:len(fit)]:
        return conf, f"stored fit {list(fit)} is not a prefix of the configured set"
    if len(fit) >= len(conf):
        return conf, "stored fit = the configured set"
    nxt = conf[:len(fit) + 1]
    fail = rec.get("fail_free_mib")
    if fail is None:
        return nxt, f"probe up to {nxt[-1]}: stored fit {list(fit)}, no failure of the larger set recorded"
    fail = float(fail)
    if free_mib == free_mib and free_mib >= fail + PROBE_UP_MIB:
        return nxt, f"probe up to {nxt[-1]}: free {free_mib:.0f} MiB >= {fail:.0f} (failed larger set) + {PROBE_UP_MIB}"
    if not fit:
        return (), f"stored fit is empty: free {free_mib:.0f} MiB < {fail:.0f} (the smallest bucket failed) + {PROBE_UP_MIB}"
    return fit, f"stored fit {list(fit)}: free {free_mib:.0f} MiB < {fail:.0f} (failed {nxt[-1]}) + {PROBE_UP_MIB}"


def _record_fit(led: Any, configured: Sequence[int], fit: Sequence[int], fail_free: Optional[float], start_why: str) -> None:
    """Persist the set that fit (``fail_free``: the build-start free MiB of the boot the next larger set ran out of memory in, None =
    unknown / the configured set fit). A store that cannot be written is named, never a boot death."""
    if led is None:
        return
    conf = [int(b) for b in configured]
    rec = {"configured": conf, "fit": [int(b) for b in fit], "boot": str(getattr(led, "boot", "") or ""), "t": time.time(),
           "fail_free_mib": None if fail_free is None else round(float(fail_free), 1), "why": start_why[:200]}
    try:
        from flliper.srt import formhp_vram_ledger as vl

        def fn(ent):
            if list(rec["fit"]) == conf:
                ent.pop(STORE_FIELD, None)  # everything fits: nothing to carry
            else:
                ent[STORE_FIELD] = rec

        vl.update_card(led.key, led.card, fn, led.path)
    except Exception as exc:  # noqa: BLE001
        logger.warning("FORMHP-PFGRAPH STORE not written (%s: %s): the next boot starts from the configured set", type(exc).__name__, exc)
        return
    logger.info("FORMHP-PFGRAPH STORED card=%s fit=%s of %s fail_free_mib=%s (VRAM ledger store %s, field %s)",
                getattr(led, "card", "?"), rec["fit"], conf, rec["fail_free_mib"], getattr(led, "path", "?"), STORE_FIELD)


def _build_guarded(model_runner, buckets, eager):
    gain = min_gain()
    snap0 = cursor_snapshot()
    t0 = time.perf_counter()
    # formhp-pfgraphoom-1102 (formb230ah 851a05484 boot_..._1102_203908 line 1975, formb230ai 6237a6311 boot_..._1102_205149 line 1732
    # and its restart boot_..._1102_205826 line 1719: "FORMHP-PFGRAPH FALLBACK eager ... CUDA error: out of memory" at bucket 96 after
    # 512..128 had captured -- the capture's PEAK is ~1190-1230 MiB on every 02.11. boot (booked 462 = what the graphs keep after the
    # self-test), the VRAM ledger's stepwise remainder 0 -> -128 MiB gave the 128 MiB of the last fit to one more host expert slot):
    # an OOM drops the LARGEST bucket and captures again, one bucket per step, only as far as needed (the 1-GB rule's OOM strategy);
    # the set that fit is stored per form key + card (VRAM ledger store) and the next boot starts there; it probes one bucket up again
    # once its free MiB rose. Any other failure, or an OOM with one bucket left, is the FALLBACK as before.
    configured = tuple(int(b) for b in buckets)
    led = _ledger()
    free0 = _free_mib(model_runner)
    rec = stored_fit(led, configured)
    tried, start_why = start_buckets(configured, rec, free0)
    logger.info("FORMHP-PFGRAPH START buckets=%s of %s (%s; free before the build %.0f MiB)", list(tried), list(configured),
                start_why, free0)
    if not tried:
        logger.error("FORMHP-PFGRAPH FALLBACK eager: %s -- every prefill runs eagerly as before", start_why)
        return eager
    # the build-start free MiB of the boot the set above the stored fit failed in: kept while this boot does not try that set again
    fail_free = None if rec is None else rec.get("fail_free_mib")
    if rec is not None and len(tried) > len(rec.get("fit") or ()):
        fail_free = None  # probing up: this boot measures it again
    while True:
        before = _free_mib(model_runner)
        ta = time.perf_counter()
        runner = None
        failure = None
        try:
            cls = _make_runner_class()
            runner = cls(model_runner, tried)
            pool_mib = before - _free_mib(model_runner)
            runner.selftest(gain)
        except Exception as exc:  # noqa: BLE001 -- ANY capture failure is a named fallback, never a boot death
            _fallback_cleanup(exc)
            if runner is not None:
                _drop_graphs(runner)
            first = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
            failure = (type(exc).__name__, first[:300], capture_oom(exc))
            runner = None
        if failure is None:
            break
        ms = (time.perf_counter() - ta) * 1000.0
        _release_after_failure()  # the traceback (and with it the half-built runner) is gone here
        _check_cursor(snap0, "capture failed")
        name, first, oom = failure
        now = _free_mib(model_runner)
        if oom and oom_retry_on():
            fail_free = free0
        if oom and len(tried) > 1 and oom_retry_on():
            logger.warning(
                "FORMHP-PFGRAPH RETRY: the capture of buckets %s ran out of memory after %.0f ms (%s: %s); free MiB before the build "
                "%.0f, before this attempt %.0f, now %.0f (now ~ before = the failed capture's memory came back) -- captured again "
                "without the largest bucket %d (one bucket per step; FLLIPER_FORMHP_PFGRAPH_OOM_RETRY=0 = fallback)",
                list(tried), ms, name, first[:200], free0, before, now, tried[-1])
            tried = tried[:-1]
            continue
        if oom and oom_retry_on():
            _record_fit(led, configured, (), fail_free, start_why)
        logger.error(
            "FORMHP-PFGRAPH FALLBACK eager: the prefill graph capture failed (%s: %s; %.0f ms, free MiB before the build %.0f, now %.0f); "
            "every prefill runs eagerly as before", name, first, ms, free0, now)
        return eager
    if tried != configured or rec is not None:
        _record_fit(led, configured, tried, None if tried == configured else fail_free, start_why)
    buckets = tried
    try:
        gains = {int(r["bucket"]): float(r["eager_ms"]) - float(r["graph_ms"]) for r in runner._pf_report if r.get("on") and not r.get("prefix")}
        keep, dear = worth_their_memory(gains, float(pool_mib), int(max(tried)))
        for r in runner._pf_report:
            if dear and r.get("on") and int(r["bucket"]) in gains and int(r["bucket"]) not in keep:
                r["on"], r["why"] = False, dear
                runner._pf_ok.pop(int(r["bucket"]), None)
                runner._pf_publish_live()
                _log_selftest(r)
    except Exception as exc:  # noqa: BLE001 -- a price: without it every bucket that is faster stays
        logger.warning("FORMHP-PFGRAPH the buckets' memory not priced (%s: %s)", type(exc).__name__, exc)
    # nemochonk-1219 (p3): a bucket the self-test turned off is never replayed, but its graphs stay captured -- and the build's
    # graph pool is ONE pool (the lane's entry of _own_graph_pool): none of it returns to the driver while one graph of it lives,
    # and what it keeps is the working set of the LARGEST captured bucket. Device 19.12. (Mistral Large 5, boot
    # boot_prefill1_0dcd320b9d): captured [64 .. 512], on [64, 96, 128, 384] (192 / 256 / 512: no gain); afterwards the host card's
    # driver free MiB stood 148 below the same tree without the graphs (2428 against 2576, graph-private 770 against 616),
    # FORMHP-CHUNK-FIT cut the prefill chunks from 2136 to 1989 rows and a cold 58k prefill ran 3218-3263 instead of 3394 tok/s --
    # paid by every LONG prefill for graphs no pass replays. The set is captured again without the buckets that are off; its
    # numbers are checked again (a new capture is a new graph), the gain is not asked again (it was measured on this boot's first
    # capture: asking twice would flip a bucket at the threshold). A second capture that fails falls back to the full set (the
    # capture that just worked), never to eager for this reason alone.
    ok0 = tuple(sorted(int(b) for b in runner._pf_ok))
    trim_off: List[Dict[str, Any]] = []      # the first self-test's verdicts on the buckets given back (kept for the captured line)
    if trim_on() and ok0 and len(ok0) < len(tried):
        off_b = [int(b) for b in tried if int(b) not in ok0]
        off = [r for r in runner._pf_report if not r.get("on") and int(r.get("bucket", 0)) in off_b]
        off_why = "; ".join(f"{r['bucket']}: {r.get('why')}" for r in off)[:300]
        free_a = _free_mib(model_runner)
        tb = time.perf_counter()
        _drop_graphs(runner)
        runner = None
        _release_after_failure()  # gc + empty_cache with no reference left: the dropped pool goes back to the driver
        free_b = _free_mib(model_runner)
        failure = None
        try:
            runner = cls(model_runner, ok0)
            runner.selftest(None)
            if not runner._pf_ok:
                raise PfGraphRefused("trim", "no bucket of the second capture passed its numbers")
        except Exception as exc:  # noqa: BLE001 -- named; the full set is captured again below
            _fallback_cleanup(exc)
            if runner is not None:
                _drop_graphs(runner)
            first = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
            failure = (type(exc).__name__, first[:300])
            runner = None
        if failure is None:
            buckets = ok0
            trim_off = off
            pool_mib = before - _free_mib(model_runner)
            logger.info(
                "FORMHP-PFGRAPH TRIM buckets %s -> %s: the self-test turned %s off (%s); captured again without them in %.0f ms -- "
                "the graph pool keeps the working set of bucket %d, not of %d (free MiB: %.0f with every bucket, %.0f after the "
                "release, %.0f now; FLLIPER_FORMHP_PFGRAPH_TRIM=0 = every captured bucket stays)",
                list(tried), list(ok0), off_b, off_why, (time.perf_counter() - tb) * 1000.0, max(ok0),
                max(tried), free_a, free_b, _free_mib(model_runner))
        else:
            _release_after_failure()
            logger.error("FORMHP-PFGRAPH TRIM failed (%s: %s): the second capture of %s did not come up -- the full set %s again",
                         failure[0], failure[1], list(ok0), list(tried))
            try:
                runner = cls(model_runner, tried)
                pool_mib = before - _free_mib(model_runner)
                runner.selftest(gain)
            except Exception as exc:  # noqa: BLE001
                _fallback_cleanup(exc)
                if runner is not None:
                    _drop_graphs(runner)
                runner = None
                first = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
                logger.error("FORMHP-PFGRAPH FALLBACK eager: the full set did not capture a second time either (%s: %s); every "
                             "prefill runs eagerly as before", type(exc).__name__, first[:300])
            if runner is None:
                _release_after_failure()
                _check_cursor(snap0, "trim failed")
                return eager
    _check_cursor(snap0, "after capture + self-test")
    try:
        from flliper.srt.formhp_plan import prefill_graph_pool_post_mib

        booked = prefill_graph_pool_post_mib(max(tried))   # the plan's post: booked for the configured set, whatever the trim keeps
    except Exception:  # noqa: BLE001
        booked = -1
    ok = sorted(runner._pf_ok)
    _given_back = {int(r.get("bucket", 0)) for r in trim_off}
    failed = list(trim_off) + [r for r in runner._pf_report if not r.get("on") and int(r.get("bucket", 0)) not in _given_back]
    if ok:
        st = "PASSED" if not failed else "PARTIAL(" + "; ".join(f"{r['bucket']}: {r.get('why')}" for r in failed)[:400] + ")"
    else:
        st = "FAILED(" + ("; ".join(f"{r['bucket']}: {r.get('why')}" for r in failed)[:400] or "no bucket") + ")"
    logger.info(
        "FORMHP-PFGRAPH captured buckets=%s on=%s pool_mib=%.1f booked_mib=%d elapsed_s=%.1f selftest=%s",
        list(buckets), ok, pool_mib, booked, time.perf_counter() - t0, st)
    if 0 <= booked < pool_mib:
        logger.error("FORMHP-PFGRAPH BOOKED TOO LITTLE: the recorded widths %s hold %.0f MiB, the plan left %d (formhp_plan.PREFILL_GRAPH_POOL_HELD_MIB)", list(buckets), pool_mib, booked)
    if not ok:
        _drop_graphs(runner)
        logger.error("FORMHP-PFGRAPH FALLBACK eager: no bucket passed the self-test; every prefill runs eagerly as before")
        return eager
    return runner


def _fallback_cleanup(exc: BaseException) -> None:
    """After a failed capture: re-raise when the CURRENT stream still captures (a poisoned stream is not a fallback), else sync.
    Named limit (review 73): ``is_current_stream_capturing`` sees only the current stream -- a capture left open on ANOTHER stream
    (a side stream of the body) is not detected here; the device-wide ``torch.cuda.synchronize`` may raise on it (global capture
    mode), and that error re-raises below -- in thread-local mode it can pass unseen."""
    reset_live_ple()
    try:
        if torch.cuda.is_available():
            if torch.cuda.is_current_stream_capturing():
                raise exc
            torch.cuda.synchronize()
    except BaseException as e:  # noqa: BLE001 -- a poisoned stream is not a fallback
        if e is exc:
            raise
        raise exc from e


def _check_cursor(snap0: Optional[Tuple[int, int]], where: str) -> None:
    """Capture, warm-up and self-test run the MoE windows dry: the round cursor must not have moved. If it did, an open round is
    completed with dummy windows (the peers would otherwise wait in it) and the event is named."""
    snap1 = cursor_snapshot()
    if snap0 is None or snap1 is None or snap0 == snap1:
        return
    logger.error("FORMHP-PFGRAPH cursor moved %s: %s -> %s (a capture-time window was not dry)", where, snap0, snap1)
    if snap1[1] != 0:
        finish_open_round(1, torch.device("cuda") if torch.cuda.is_available() else "cpu", where)
