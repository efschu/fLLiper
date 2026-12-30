# SPDX-License-Identifier: Apache-2.0
"""qwen-v100-1223 (FORMHP-HC-QUEUE): a hyper-connection READ of a decode window (1 .. 64 rows) through the queued kernel (jit_kernel/hc_read_queue), where the boot found it faster than the fused
Triton read (layers/hc_read_fused).

96 reads a round, 30 us each at 8 rows and 46 us at 64 (DENSECLOCK hc_attn / hc_mlp, Qwen, 23.12.2026): 2.9 ms of a round of one session, 4.4 of eight. Reading the two matrices of one read out of the
card's memory takes 7.3 us; the Triton read's phases follow each other and every item waits for loads of its own. The queued kernel sends for everything first and has the second product's weights on
their way while it works on the first (its head tells how).

THE BOOT DECIDES, per kind of read (attention; FFN with router, top-k and the shared expert's gate), at the first eager read behind the Triton read's own self-tests, before anything is captured:
  * self-test on the layer's own weights at 1 .. 64 rows, with and without a pending half: the stream to one unit in the last place, the dots, the mixed rows against an FP64 form by what BF16's
    own roundings amount to there (``exact``, ``Pool``) and against the Triton read, the router's values, picks, weights and the gate each against the FP64 form of ITS OWN input; every counter back
    at zero, no wait run out;
  * the same read captured and replayed;
  * card time beside the Triton read at 8 / 16 / 32 / 64 rows (formhp_card_timer), the weights COLD as in operation: every launch reads another copy of them, together more than the L2 holds.
Any failure: the Triton read, with an ERROR line; the boot goes on. ``FLLIPER_FORMHP_HC_QUEUE`` = auto (default) | 1 = the queued kernel wherever it passed | 0 = the Triton read; the same
words in ``..._ATTN`` and ``..._FFN`` for one of the two places alone. A captured decode graph keeps what it was captured with: switches of the boot, not of the running server.
"""
from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import torch

from flliper.jit_kernel import hc_read_queue as Q
from flliper.srt.layers import hc_read_fused as hr
from flliper.srt.layers import hc_read_prompt as hp
from flliper.srt.layers.hc_read_prompt import Cell, cell_for

logger = logging.getLogger(__name__)

TAG = "FORMHP-HC-QUEUE"
ENV = "FLLIPER_FORMHP_HC_QUEUE"
#: the kernel has a shape for up to 16, 32 and 64 rows: both sides of every border
TEST_ROWS = (1, 7, 8, 16, 17, 32, 33, 48, 64)
TIME_ROWS = (8, 16, 32, 64)
#: copies of a read's matrices the timing goes round (13 MB each): more than the L2 (96 MB on the 5090)
COPIES = 10
FREE_MIB = 1104


class QueueState:
    ok: Dict[str, bool] = {}               # "attn" / "ffn" -> verdict; no entry = not looked at
    why: Dict[str, str] = {}
    cells: Dict[str, List[Cell]] = {}
    scratch: Dict[Tuple[str, int, int], Q.QueueScratch] = {}
    launches: int = 0


def way(kind: Optional[str] = None) -> str:
    """auto | 1 | 0, for both places or for one: ``FLLIPER_FORMHP_HC_QUEUE_ATTN`` (the read in front of the block) and ``_FFN`` (in front of the experts) where they say something, else the common word.
    A common 0 is off for both."""
    names = [ENV] + ([f"{ENV}_{kind.upper()}"] if kind else [])
    try:
        from flliper.srt.environ import envs

        said = [str(getattr(envs, n).get()) for n in names]
    except Exception:  # noqa: BLE001 -- a bare unit context
        said = [os.environ.get(n, "auto" if n == ENV else "") for n in names]
    said = [v.strip().lower() for v in said]
    v = said[0] if said[0] in ("0", "off", "false", "no") or not said[-1] else said[-1]
    return "0" if v in ("0", "off", "false", "no") else "1" if v in ("1", "on", "true", "yes") else "auto"


def _fits(gr, x: torch.Tensor, rp: Optional[dict]) -> Optional[str]:
    """Why this read cannot take the queued kernel (None = it can)."""
    down, up = gr.input_mix_weight_down, gr.input_mix_weight_up
    wd, wu = getattr(down, "weight", None), getattr(up, "weight", None)
    d = int(gr.hc_count) * int(gr.hidden_size)
    if not isinstance(wd, torch.Tensor) or not isinstance(wu, torch.Tensor) or not x.dtype == wd.dtype == wu.dtype == torch.bfloat16:
        return "the mixers are not bf16"
    if tuple(wd.shape)[1:] != (d,) or tuple(wu.shape) != (d, int(wd.shape[0])) or not wd.is_contiguous() or not wu.is_contiguous():
        return f"mixers {tuple(wd.shape)} / {tuple(wu.shape)}"
    if not gr.config.hc_per_branch_norm:
        return "one norm over all streams"
    inject, norm = gr.block_inject_weight.weight, hp._norm_w(gr)
    if not hp._flat(inject, int(gr.hc_count), d) or norm.numel() != d or not norm.is_contiguous():
        return f"injection rows {tuple(inject.shape)}, norm {tuple(norm.shape)}"
    ne = 0
    if rp is not None:
        ne, gate = int(rp["router_w"].shape[0]), rp["gate_w"]
        if not hp._flat(rp["router_w"], ne, int(gr.hidden_size)) or gate is not None and (gate.dtype != torch.bfloat16 or gate.numel() != int(gr.hidden_size) or not gate.is_contiguous()):
            return "the router is not bf16, row by row"
    if any(t.data_ptr() % 16 for t in (wd, wu, norm) + (() if rp is None or rp["gate_w"] is None else (rp["gate_w"],))):
        return "a weight off the 16-byte grid"
    return Q.unfit(x.device, int(gr.hc_count), int(gr.hidden_size), int(wd.shape[0]), ne, int(rp["top_k"]) if rp is not None else 0)


def _takes(gr, x: torch.Tensor, pending) -> bool:
    """This call's operands are what the launcher takes (it raises on anything else, and that would be in the middle of a round)."""
    rows, d = int(x.shape[0]), int(gr.hc_count) * int(gr.hidden_size)
    if x.dim() != 2 or x.dtype != torch.bfloat16 or int(x.shape[1]) != d or not 1 <= rows <= Q.MAX_ROWS or x.stride(1) != 1 or x.stride(0) % 4 or x.data_ptr() % 16:
        return False
    if pending is None:
        return True
    bo, inj = pending[0], pending[1]
    return hp._flat(bo, rows, int(gr.hidden_size)) and inj.dtype == torch.float32 and tuple(inj.shape) == (rows, Q.HC) and inj.is_contiguous()


def _blocks(device) -> int:
    return int(torch.cuda.get_device_properties(device).multi_processor_count)


def _scratch(gr, device) -> Q.QueueScratch:
    """One a card: the reads of a round follow each other on one stream."""
    key = (str(device), int(gr.hidden_size), int(gr.input_mix_weight_down.weight.shape[0]))
    sc = QueueState.scratch.get(key)
    if sc is None:
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("the queued read's scratch was not made before the capture")
        sc = QueueState.scratch[key] = Q.scratch(device, key[1], key[2])
    return sc


def launch(gr, x: torch.Tensor, pending, rp: Optional[dict], weights: Optional[tuple] = None) -> "hr.HcReadOut":
    """One read as ``hc_read_fused.hc_read`` returns it. ``weights``: other copies of (down, up, router)."""
    wd, wu, wr = weights if weights is not None else (gr.input_mix_weight_down.weight, gr.input_mix_weight_up.weight, None if rp is None else rp["router_w"])
    gate = None if rp is None or rp["gate_w"] is None else rp["gate_w"].reshape(-1)
    r = Q.read(x, None if pending is None else (pending[0], pending[1]), hp._norm_w(gr), wd, wu, gr.block_inject_weight.weight, float(gr.hc_norm.variance_epsilon), _scratch(gr, x.device),
               _blocks(x.device), w_router=wr, w_gate=gate, top_k=0 if rp is None else int(rp["top_k"]), renormalize=True if rp is None else bool(rp["renormalize"]))
    return hr.HcReadOut(r.x, r.mixed, r.inj, r.ids, r.weights, None if r.gate is None else r.gate.view(-1, 1), r.logits)


def _triton(gr, x: torch.Tensor, pending, rp: Optional[dict], weights: Optional[tuple] = None) -> "hr.HcReadOut":
    wd, wu, wr = weights if weights is not None else (gr.input_mix_weight_down.weight, gr.input_mix_weight_up.weight, None if rp is None else rp["router_w"])
    kw = {} if rp is None else dict(router_w=wr, gate_w=rp["gate_w"], top_k=rp["top_k"], renormalize=rp["renormalize"])
    return hr.hc_read(x, pending, hr._norm_weight(gr), wd, None, wu, None, gr.block_inject_weight.weight, gr.hc_count, gr.hidden_size, float(gr.hc_norm.variance_epsilon), **kw)


# ------------------------------------------------------------------------------------------------------------------------------------------- how exact a read must be
# What BF16 alone does to a mixed row, and no more. The read rounds at eight places (z, the 320 down products, silu, the up products, the gate, gate z, the mean); a rounding is off by up to half a step
# of its value, evenly distributed, independent of every other ROUNDING -- but not every other VALUE: the error of one z, above all of the one large channel, is in all 320 down products, and these are
# in all four streams of an output. So each rounding's variance, (step / 2)^2 / 3, is carried to each output by the output's own derivative after it: the down products' common errors as their 320 x 320
# covariance, the streams' as one sum. That gives every output its sigma from the input and the weights, without a kernel. Held against the arithmetic of both reads on the model's own mixers (48 series
# of the boot's pool: layers 0, 3, 23, 47, both halves, 4.6 million values each; 23.12.2026): error / sigma has the root mean square 0.923 .. 1.005, the mean 0.001 at the most, the largest 4.4 .. 5.9.
# (With the shared parts left out it was 1.028 on layer 0, for the Triton read's arithmetic as for the queued kernel's: that is why they are in.)
#
# Until that evening the judge was four steps of the output's TERMS (hc_mix_fp8_fused.compare): it knows one rounding of ``up``, not the 320 that ``up`` adds up and that stay when ``up`` itself cancels
# out. The Triton read is out of it too, so the largest of ONE draw of the new kernel was held against 1.25 times the largest of one draw of the old one -- a draw of lots between two ways that round at
# the same places (layer 0's attention mixer, 17 rows: 2.63 against 1.34), and the boot of f595a521af drew the wrong one.
#: the pool's root mean square of error / sigma. In the same 48 series, with one small thing wrong: a sum rounded once more 0.975 .. 1.064, one truncation 0.960 .. 1.088, a gate off by 1/256
#: 1.151 .. 1.462, a mean rounded twice 1.014 .. 1.129 -- where sigma is generous (0.92) this bound alone lets the small ones pass
RMS = 1.02
#: ... and no worse than the Triton read's on the same rows, which finds those: between the two right ways the quotient was 0.9982 .. 1.0026, with something wrong 1.017 at the least. Every one of the
#: 96 right pools passed, every one of the 192 wrong ones was refused
RMS_OVER = 1.01
#: the mean of error / sigma (a one-sided rounding: over the boot's pool it lies within 0.002) beyond what n values scatter by themselves, and the largest: beyond 7 sigma lie 3e-12 of a Gaussian's
BIAS, FAR = 0.01, 7.0
#: one read alone, of one row maybe: only something gross
RMS_ONE = 1.5
POOL_DRAWS = 4
#: rows whose covariances are made at the same time (300 MB)
BATCH = 8


def _step_var(v: torch.Tensor) -> torch.Tensor:
    """The variance of rounding ``v`` to bf16."""
    v = v.abs()
    return torch.where(v > 0, torch.exp2(2.0 * (torch.floor(torch.log2(v.clamp_min(1e-300))) - 8.0)) / 3.0, torch.zeros_like(v))


def exact(gr, x: torch.Tensor, late: bool) -> Tuple[torch.Tensor, torch.Tensor]:
    """(the mixed rows of the stream ``x`` in FP64, what the read's BF16 roundings are off by there: one sigma an output). ``late``: 1 / rms is multiplied in behind the down product, so that product
    has a rounded z of its own (the queued kernel); else one rounded z goes both ways (the Triton read, the prompt kernels)."""
    hc, n = int(gr.hc_count), int(gr.hidden_size)
    wd, wu, wn = gr.input_mix_weight_down.weight.double(), gr.input_mix_weight_up.weight.double(), hp._norm_w(gr).double().reshape(-1)
    xd = x.double()
    rr = torch.rsqrt(xd.unflatten(-1, (hc, n)).pow(2).mean(-1) + float(gr.hc_norm.variance_epsilon)).repeat_interleave(n, -1)
    z = xd * rr * (1.0 + wn)
    vz = _step_var(z)
    vk = _step_var(xd * (1.0 + wn)) * rr.pow(2) if late else vz
    d = z @ wd.t()
    a = d / hc                                                                    # a power of two: exact
    s = torch.sigmoid(a)
    sw, ds = a * s, s * (1.0 + a * (1.0 - s)) / hc                                # silu, and what one of a down product's units moves it by
    up = sw @ wu.t()
    gate = torch.sigmoid(up)
    p = gate * z
    m = p.unflatten(-1, (hc, n)).mean(-2)
    c = (z * gate * (1.0 - gate)).unflatten(-1, (hc, n)) / hc                     # [T, streams, n]: d mixed / d up
    var = (c.pow(2) * _step_var(up).unflatten(-1, (hc, n))).sum(1) + _step_var(m)
    var = var + (z.pow(2) * _step_var(gate) + gate.pow(2) * vz + _step_var(p)).unflatten(-1, (hc, n)).sum(1) / hc ** 2
    own, wdf, wu4 = (ds.pow(2) * _step_var(d) + _step_var(sw)).float(), wd.float(), wu.float().view(hc, n, -1)
    shared = []
    for i in range(0, int(x.shape[0]), BATCH):
        b = slice(i, i + BATCH)
        f = ds[b].float()
        cov = torch.matmul(wdf[None] * vk[b, None, :].float(), wdf.t()) * (f[:, :, None] * f[:, None, :])       # the low-rank values' common errors
        cov.diagonal(dim1=1, dim2=2).add_(own[b])
        k = torch.einsum("tcn,cnl->tnl", c[b].float(), wu4)                       # d mixed / d a low-rank value
        v = (torch.matmul(k, cov) * k).sum(-1)
        if not late:                                                              # the same rounded z in both ways
            g = (gate[b] * vz[b]).float().unflatten(-1, (hc, n)) / hc
            for h in range(hc):
                v = v + 2.0 * (k * f[:, None, :] * wdf[:, h * n:(h + 1) * n].t()[None]).sum(-1) * g[:, h]
        shared.append(v.double())
    return m, (var + torch.cat(shared)).clamp_min(1e-300).sqrt()


class Pool:
    """error / sigma of many reads: how many values, their sum, their squares' sum, the largest."""

    def __init__(self) -> None:
        self.n, self.sum, self.sq, self.far = 0, 0.0, 0.0, 0.0

    def add(self, mixed: torch.Tensor, want: torch.Tensor, sigma: torch.Tensor) -> "Pool":
        e = (mixed.double() - want) / sigma
        self.n, self.sum, self.sq, self.far = self.n + e.numel(), self.sum + float(e.sum()), self.sq + float(e.pow(2).sum()), max(self.far, float(e.abs().max()))
        return self

    @property
    def rms(self) -> float:
        return (self.sq / max(1, self.n)) ** 0.5

    @property
    def bias(self) -> float:
        return self.sum / max(1, self.n)

    @property
    def bias_allowed(self) -> float:
        return BIAS + 6.0 / max(1, self.n) ** 0.5

    def line(self) -> str:
        return f"rms={self.rms:.4f} bias={self.bias:+.4f} largest={self.far:.2f}"

    def refused(self, ref: "Pool", beside: Optional["Pool"] = None) -> Optional[str]:
        """Why the pooled reads are not as exact as BF16 lets them be, or less exact than the Triton read's (None = they are). ``beside``: those of them that the Triton read computed too."""
        both = self if beside is None else beside
        ok = self.rms <= RMS and both.rms <= RMS_OVER * ref.rms and abs(self.bias) <= self.bias_allowed and self.far <= FAR
        return None if ok else (f"mixed, error / sigma over {self.n} values: {self.line()}; on the rows of both {both.line()}, the Triton read {ref.line()} "
                                f"(allowed {RMS}, {RMS_OVER} times the Triton read's, {self.bias_allowed:.4f}, {FAR})")


# ------------------------------------------------------------------------------------------------------------------------------------------- the boot's decision
def _judge(gr, x, bo, inj, rp, out, *pools: Pool) -> Optional[str]:
    """Why ``out`` is wrong (None = it is right): every stage against the FP64 form of its own input. ``pools`` collect the mixed rows' errors."""
    want_x, _want, want_inj, _terms, inj_terms = hp._oracle(gr, x, bo, inj)
    bound = 2.0 ** -7 * want_x.float().abs() + 2.0 ** -21 * (x.float().abs() + 2 * bo.float().abs().repeat(1, Q.HC))
    dx = float(((out.x.float() - want_x.float()).abs() / bound.clamp_min(1e-30)).max())
    if not dx <= 1.0:
        return f"the stream is off by {dx:.2f} of one unit in the last place"
    dj = float(((out.inj - want_inj).abs() / inj_terms.clamp_min(1e-30)).max())
    if not dj <= 2.0 ** -8:
        return f"the injection dots are off by {dj:.2e} of their terms"
    if not bool(torch.isfinite(out.mixed.float()).all()):
        return "mixed rows are not finite"
    want, sigma = exact(gr, out.x, True)
    one = Pool().add(out.mixed, want, sigma)
    if not (one.far <= FAR and one.rms <= RMS_ONE):
        return f"mixed, error / sigma: {one.line()} (allowed for one read {RMS_ONE}, largest {FAR})"
    for pool in pools:
        pool.add(out.mixed, want, sigma)
    if rp is None:
        return None
    m, w = out.mixed.double(), rp["router_w"].double()
    exact_l, scale = m @ w.t(), m.abs() @ w.abs().t()
    off = float(((out.logits.double() - exact_l).abs() / (2.0 ** -8 * exact_l.abs() + 2.0 ** -20 * scale).clamp_min(1e-30)).max())
    if not off <= 1.01:
        return f"the router's values are off by {off:.2f} of a rounding"
    p = torch.softmax(out.logits.double(), -1)
    k = int(rp["top_k"])
    kth = p.topk(k, -1).values[:, -1:]
    mine = p.gather(-1, out.ids.long())
    if out.ids.sort(-1).values.diff(dim=-1).eq(0).any() or bool((mine < kth * (1 - 2.0 ** -18)).any()):
        return "the picks are not the largest"
    ww = mine / mine.sum(-1, keepdim=True) if rp["renormalize"] else mine
    dw = float((out.weights.double() - ww).abs().max())
    if not dw <= 2.0 ** -16:
        return f"the picks' weights are off by {dw:.1e}"
    if rp["gate_w"] is not None:
        g = torch.sigmoid((m @ rp["gate_w"].reshape(-1).double()).to(torch.bfloat16).double())
        dg = float((out.gate_sh.reshape(-1).double() - g).abs().max())
        if not dg <= 2.0 ** -7:
            return f"the shared expert's gate is off by {dg:.1e}"
    return None


def _clean(gr, device) -> Optional[str]:
    c = _scratch(gr, device).cnt.cpu()
    if int(c[Q.ERR]):
        return "a wait ran out"
    left = torch.nonzero(c).reshape(-1).tolist()
    return f"counters {left[:4]} are not back at zero" if left else None


def selftest(gr, device, rp: Optional[dict], rows=TEST_ROWS, draws: int = POOL_DRAWS) -> Tuple[bool, str]:
    worst, new, beside, ref = 0, Pool(), Pool(), Pool()
    for i, n in enumerate(tuple(rows) * int(draws)):
        x, bo = hp._stream(gr, n, device, 1223 + i)
        inj = torch.randn((n, Q.HC), device=device, dtype=torch.float32, generator=torch.Generator(device=device).manual_seed(7 + i)) * 6.0
        kept, none, why = x.clone(), torch.zeros_like(bo), None
        for pend, half in ((hr.HcPending(bo, inj), bo), (None, none)):                    # with a pending half, and the stream read as it stands
            if why is None:
                why = _judge(gr, x, half, inj, rp, launch(gr, x, pend, rp), new, *(() if pend is None else (beside,))) or _clean(gr, device)
                if pend is not None:                                                      # the measure only in the form the server runs: the other one is compiled for this test alone (most of a minute)
                    old = _triton(gr, x, pend, rp)
                    ref.add(old.mixed, *exact(gr, old.x, False))
        if why is None and not torch.equal(x, kept):
            why = "the caller's stream was written"
        if why is not None:
            return False, f"rows={n}: {why}"
        worst = max(worst, n)
    why = new.refused(ref, beside)
    if why is not None:
        return False, why
    return True, f"{2 * len(rows) * int(draws)} reads of 1 .. {worst} rows; mixed, error / sigma of the BF16 roundings over {new.n} values: {new.line()}, on the {beside.n} of both {beside.line()}, the Triton read {ref.line()}"


def captured_selftest(gr, device, rp: Optional[dict], rows: int = 64, replays: int = 3) -> Tuple[bool, str]:
    """The read as the windows run it."""
    x, bo = hp._stream(gr, rows, device, 77)
    inj = torch.randn((rows, Q.HC), device=device, dtype=torch.float32, generator=torch.Generator(device=device).manual_seed(77)) * 6.0
    pend = hr.HcPending(bo, inj)
    _scratch(gr, device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = launch(gr, x, pend, rp)
    for i in range(replays):
        for t in (out.mixed, out.inj):
            t.zero_()
        graph.replay()
        torch.cuda.synchronize(device)
        why = _judge(gr, x, bo, inj, rp, out) or _clean(gr, device)
        if why is not None:
            return False, f"replay {i}: {why}"
    return True, f"{replays} replays"


def timing(gr, device, rp: Optional[dict], widths=TIME_ROWS, card: Any = None, room: Optional[int] = None, copies: int = COPIES) -> Tuple[List[Cell], str]:
    from flliper.srt.layers.formhp_card_timer import TorchCard, launch_us

    own = (gr.input_mix_weight_down.weight, gr.input_mix_weight_up.weight, None if rp is None else rp["router_w"])
    need = copies * sum(int(t.numel()) * 2 for t in own if t is not None) + (FREE_MIB << 20)
    room = hp._room(device) if room is None else room
    if need > room:
        return [], f"not timed ({need >> 20} MiB needed for cold weights, {room >> 20} there)"
    card = TorchCard(device) if card is None else card
    cold = [tuple(None if t is None else t.detach().clone() for t in own) for _ in range(copies)]
    cells, said = [], []
    for n in widths:
        x, bo = hp._stream(gr, n, device, 5)
        pend = hr.HcPending(bo, torch.zeros((n, Q.HC), dtype=torch.float32, device=device))
        us = []
        for fn in (_triton, launch):
            turn = [0]

            def one() -> None:
                fn(gr, x, pend, rp, cold[turn[0] % copies])
                turn[0] += 1

            us.append(launch_us(one, card, reps=2 * copies, warmup=2))
        cells.append(Cell(n, us[0], us[1], 0))
        f = lambda v: "?" if v is None else f"{v:.1f}"  # noqa: E731
        said.append(f"rows={n} Triton {f(us[0])} us queued {f(us[1])} us -> {'QUEUED' if cells[-1].new else 'Triton'}")
    return cells, "; ".join(said)


def decide(gr, x: torch.Tensor, rp: Optional[dict], kind: str) -> None:
    st = QueueState
    with torch.no_grad():
        try:
            why = _fits(gr, x, rp)
            if why is not None:
                st.ok[kind], st.why[kind] = False, why
                logger.warning("%s %s read OFF: %s -> the Triton read", TAG, kind, why)
                return
            ok, why = selftest(gr, x.device, rp)
            if ok:
                ok, more = captured_selftest(gr, x.device, rp)
                why = f"{why}; captured: {more}"
            st.why[kind] = why
            (logger.info if ok else logger.error)("%s %s read self-test %s (%s)", TAG, kind, "PASSED" if ok else "FAILED -> the Triton read", why)
            if ok:
                cells, said = timing(gr, x.device, rp)
                logger.info("%s %s read, card time, cold weights: %s", TAG, kind, said)
                st.cells[kind] = cells if any(c.new_us is not None and c.today_us is not None for c in cells) else []
                if not st.cells[kind]:
                    logger.error("%s %s read could not be timed: the queued kernel serves every width UNTIMED (%s=0 = the Triton read)", TAG, kind, ENV)
            st.ok[kind] = bool(ok)
        except Exception as exc:  # noqa: BLE001 -- the Triton read is always there
            st.ok[kind], st.why[kind] = False, f"{type(exc).__name__}: {exc}"
            logger.error("%s %s read could not be judged (%s) -> the Triton read", TAG, kind, st.why[kind])
        finally:
            if x.is_cuda and torch.cuda.is_available():
                torch.cuda.empty_cache()


def read(gr, x: torch.Tensor, pending, rp: Optional[dict]) -> Optional["hr.HcReadOut"]:
    """One read through the queued kernel, or None: the Triton read takes it. Called behind the Triton read's own self-tests (GatedResidual._read_fused). Never raises into a round."""
    st, kind = QueueState, "attn" if rp is None else "ffn"
    w = way(kind)
    if w == "0" or st.ok.get(kind) is False:
        return None
    try:
        if not _takes(gr, x, pending):
            return None
        if kind not in st.ok:
            if torch.cuda.is_current_stream_capturing():
                return None
            decide(gr, x, rp, kind)
            if not st.ok.get(kind):
                return None
        c = cell_for(int(x.shape[0]), st.cells.get(kind, []))
        if w == "auto" and c is not None and not c.new or _fits(gr, x, rp) is not None:               # every layer's own weights
            return None
        out = launch(gr, x, pending, rp)                                                            # the launcher looks at its operands before it launches: raised = nothing ran
    except Exception as exc:  # noqa: BLE001
        st.ok[kind], st.why[kind] = False, f"{type(exc).__name__}: {exc}"
        logger.error("%s %s read raised (%s) -> the Triton read from here on", TAG, kind, st.why[kind])
        return None
    st.launches += 1
    return out
