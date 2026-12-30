# SPDX-License-Identifier: Apache-2.0
"""qwen-v100-1223 (FORMHP-HC-PROMPT): the hyper-connections of a PROMPT pass -- more rows than a decode window -- through Basalt's kernels (jit_kernel/hc_prompt_basalt).

What ran, per half of a layer: hc_norm, the mixer's down product, one Triton kernel for silu + up + gate + mean, and behind the half the combine. Each reads or writes the [rows, 4 H] stream, 20 KB a
row, and the normed copy of it stays alive through the whole half. FORMHP-PFDENSE, Qwen, 5090 at 400 W: 436 ms of card time in a pass of 14336 rows (23.12.2026; the mix 345, the combine 55, the norm
36), 30 ms per 1000 rows as in 69 passes of December -- the largest part of the 5090's own work.

Now a finished half is not written at once: it travels with the stream (HcPending, as in a decode window), and the next half's read writes it, norms the stream and leaves the injection dots in ONE
kernel, in place where the stream is the reads' own. The down product is the mixer's own linear layer. One kernel makes silu + up + gate + mean and forms the normed rows again from the stream, so no
normed copy outlives the down product.

THE BOOT DECIDES. The first prompt-size pass (the prefill graphs' warm-up, before the server is ready) holds the new way against an FP64 form of the same arithmetic, by the tolerance contract and
beside today's chain on the same rows, then times one whole boundary both ways ON THE CARD (formhp_card_timer: the launches wait behind a kernel that holds the stream) at a few widths. A pass takes
the way that was faster at the width nearest to its own. A failure of any kind keeps today's chain, with an ERROR line; the boot goes on.
``FLLIPER_FORMHP_HC_PROMPT`` (also in the switch file, read at every half): auto (default) | 1 = the new way at every width once it passed | 0 = today's chain.

IN ONE (qwen-uebertrag-1223, FORMHP-HC-DOWN): the read and the down product as one kernel (jit_kernel/hc_prompt_down says why): no normed copy at all, the stream goes by once while the tensor cores
multiply; the mix behind it adds in FP16 (twice the products a clock). Judged and timed by itself behind the way above, and taken at the widths where it is the fastest. ``FLLIPER_FORMHP_HC_DOWN=0``: never (at the boot: not even looked at; also in the
switch file, read at every half).
"""
from __future__ import annotations

import logging
import math
import os
from typing import Any, List, NamedTuple, Optional, Tuple

import torch

from flliper.jit_kernel import hc_prompt_basalt as K
from flliper.jit_kernel import hc_prompt_down as KD
from flliper.srt.formhp_pfdense import sp_begin, sp_end
from flliper.srt.layers import hc_read_fused as hr

logger = logging.getLogger(__name__)

TAG = "FORMHP-HC-PROMPT"
ENV = "FLLIPER_FORMHP_HC_PROMPT"
#: rows of the self-test and of the timing
TEST_ROWS = (65, 300, 2048)
TIME_ROWS = (512, 2048, 8192, 14336)
#: rows of one block of the new way (0 = the pass's); a block small enough keeps the normed copy inside the L2
BLOCKS = (0, 4096, 2048)
#: the read and the down product in one kernel, where a number of rows of a block stands
ONE = -1
ONE_TAG, ONE_ENV = "FORMHP-HC-DOWN", "FLLIPER_FORMHP_HC_DOWN"
#: rows of a block of the torch form of the write (hc_read_fused.apply_pending)
APPLY_ROWS = 2048
#: bytes a row the timing takes of the card (its FP32 random rows, the half and the mixed rows in their place later; the stream, the normed copy, what today's chain writes), and what stays free beside it
TIME_BYTES_PER_ROW = 5 * 20480
FREE_MIB = 1104
#: how far the largest of a million error / sigma scatters from one draw to the next (0.24, extreme values of a Gaussian), six times: what the new way's may lie beyond today's where that is outside
FAR_OVER = 1.5


class Cell(NamedTuple):
    rows: int
    today_us: Optional[float]
    new_us: Optional[float]
    block: int          # rows of a block of the new way, 0 = whole
    one_us: Optional[float] = None   # the read and the down product in one kernel

    @property
    def new(self) -> bool:
        return self.new_us is not None and (self.today_us is None or self.new_us < self.today_us)

    @property
    def one(self) -> bool:
        return self.one_us is not None and all(v is None or self.one_us < v for v in (self.today_us, self.new_us))


class PromptState:
    """One verdict a process (the mixers of all layers have one shape)."""

    ok: Optional[bool] = None      # None = not looked at yet
    why: str = ""
    cells: List[Cell] = []
    lowrank: int = 0               # the module the kernels were built for
    launches: int = 0              # halves the new way has read


class OneState:
    """The verdict on the one kernel."""

    ok: Optional[bool] = None      # None = not looked at
    why: str = ""
    launches: int = 0
    largest: float = 0.0           # of the mixers asked so far: the largest partial sum one of them can meet (:func:`sums_fit`)
    asked: int = 0


#: the largest number FP16 holds
FP16_MOST = 65504.0
#: a mixer's own answer to :func:`largest_sum`, kept beside its weights
_LARGEST = "_hc_mix_largest_sum"


def largest_sum(gr) -> float:
    """The largest partial sum the mix with 16-bit sums (hc_prompt_down.mix_into) can meet, WHATEVER the rows hold and in whatever order the card adds -- from the weights alone.

    That kernel adds the LR products of a gate in one FP16 accumulator, nothing is folded into FP32 on the way. A stream behind its norm is no longer than sqrt(N), so a down product is at most
    sqrt(N) sum_c ||W_down[l, c] (1 + w_norm[c])||_2 (Cauchy-Schwarz), |silu(d / 4)| at most the larger of |d| / 4 and 0.28, and any partial sum at most sum_l |W_up[j, l]| |lo[l]|; (1 + 2^-10) for every
    rounding on the way there. The Qwen's 97 mixers: 4 029 to 29 471, its MTP's three up to 27 273 (24.12.2026). The largest ``lo`` itself has to fit, too."""
    wd, wu, wn = gr.input_mix_weight_down.weight, gr.input_mix_weight_up.weight, _norm_w(gr).reshape(-1)
    n, lr = int(gr.hidden_size), int(wd.shape[0])
    down = torch.zeros(lr, dtype=torch.float32, device=wd.device)
    for c in range(K.HC):                                                      # a stream at a time: 3 MB beside the weights, not 26
        down += (wd[:, c * n: (c + 1) * n].float() * (1.0 + wn[c * n: (c + 1) * n].float())).pow(2).sum(-1).sqrt()
    lo = (down * n ** 0.5 / K.HC).clamp_min(0.2785)
    gates = [(wu[c * n: (c + 1) * n].float().abs() @ lo).max() for c in range(K.HC)]
    return float(torch.stack([*gates, lo.max()]).max()) * (1.0 + 2.0 ** -10) ** -(-lr // 16)      # one wait for the card; a weight that is no number stays one


def sums_fit(gr) -> bool:
    """May this mixer's gates be added up in FP16? Asked once a mixer, in its first prompt pass (it waits for the card once); a mixer that could overflow keeps the 32-bit sums, by name."""
    most = gr.__dict__.get(_LARGEST)
    if most is None:
        try:
            most = largest_sum(gr)
        except Exception as exc:  # noqa: BLE001 -- not known is not safe
            most = float("inf")
            logger.error("%s the largest partial sum of a mixer could not be worked out (%s: %s) -> its gates with 32-bit sums", ONE_TAG, type(exc).__name__, exc)
        gr.__dict__[_LARGEST] = most
        if not most < FP16_MOST:                                                # (nan is no answer either)
            logger.error("%s OFF for the mixer %s: a partial sum of its gates can reach %.0f, FP16 ends at %.0f -> 32-bit sums", ONE_TAG, getattr(gr, "_hc_clock_key", None) or "?", most, FP16_MOST)
        OneState.largest = max(OneState.largest, most if most == most else float("inf"))
        OneState.asked += 1
    return most < FP16_MOST


def one_on() -> bool:
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_HC_DOWN.get())
    except Exception:  # noqa: BLE001 -- a bare unit context
        return os.environ.get(ONE_ENV, "1").strip().lower() not in ("0", "off", "false", "no")


def way() -> str:
    try:
        from flliper.srt.environ import envs

        v = str(envs.FLLIPER_FORMHP_HC_PROMPT.get())
    except Exception:  # noqa: BLE001 -- a bare unit context
        v = os.environ.get(ENV, "auto")
    v = v.strip().lower()
    return "0" if v in ("0", "off", "false", "no") else "1" if v in ("1", "on", "true", "yes") else "auto"


def cell_for(rows: int, cells: List[Cell]) -> Optional[Cell]:
    """The measured width nearest to ``rows`` (by ratio)."""
    return min(cells, key=lambda c: abs(math.log(rows / c.rows))) if cells and rows > 0 else None


def _prompt_rows(x: torch.Tensor) -> bool:
    return x.is_cuda and x.dim() == 2 and int(x.shape[0]) > hr.MAX_ROWS


def _flat(t: torch.Tensor, rows: int, cols: int) -> bool:
    """A [rows, cols] bf16 tensor as the launchers take it (they raise on anything else, in the middle of a pass)."""
    return t.dtype == torch.bfloat16 and tuple(t.shape) == (rows, cols) and t.is_contiguous() and t.data_ptr() % 16 == 0


def _serves(gr, x: torch.Tensor, pending) -> bool:
    rows, n, hc = int(x.shape[0]), int(gr.hidden_size), int(gr.hc_count)
    return _fits(gr, x) is None and _flat(x, rows, hc * n) and (
        pending is None or (_flat(pending.bo, rows, n) and tuple(pending.inj.shape) == (rows, hc) and pending.inj.dtype == torch.float32 and pending.inj.is_contiguous()))


def _fits(gr, x: torch.Tensor) -> Optional[str]:
    """Why this module cannot take the new way (None = it can)."""
    down, up = getattr(gr, "input_mix_weight_down", None), getattr(gr, "input_mix_weight_up", None)
    wd, wu = getattr(down, "weight", None), getattr(up, "weight", None)
    if not isinstance(wd, torch.Tensor) or not isinstance(wu, torch.Tensor):
        return "no mixer"
    d = int(gr.hc_count) * int(gr.hidden_size)
    if x.dtype != torch.bfloat16 or wd.dtype != torch.bfloat16 or wu.dtype != torch.bfloat16:
        return f"stream {x.dtype}, mixers {wd.dtype} / {wu.dtype} (the kernels: bf16)"
    if getattr(down, "bias", None) is not None or getattr(up, "bias", None) is not None or tuple(wu.shape) != (d, int(wd.shape[0])) or tuple(wd.shape)[1] != d:
        return f"mixers {tuple(wd.shape)} / {tuple(wu.shape)}"
    if not gr.config.hc_per_branch_norm:
        return "one norm over all streams"
    return K.unfit(x.device, int(gr.hc_count), int(gr.hidden_size), int(wd.shape[0]))


def _norm_w(gr) -> torch.Tensor:
    """hc_norm's weight as the kernels take it: [4 H] bf16 (the checkpoint's own dtype; a module built in fp32 holds the same values)."""
    w = hr._norm_weight(gr)
    if w.dtype == torch.bfloat16:
        return w
    kept = getattr(gr, "_hc_prompt_norm_w", None)
    if kept is None:
        kept = gr._hc_prompt_norm_w = w.to(torch.bfloat16)
    return kept


def _blocks(rows: int, block: int) -> List[Tuple[int, int]]:
    from flliper.srt.layers import hc_mix_transient as tr

    out, a = [], 0
    for n in tr.block_sizes(rows, block if block > 0 else rows):
        out.append((a, a + n))
        a += n
    return out


def run(gr, x: torch.Tensor, pending, block: int = 0) -> Tuple[torch.Tensor, "hr.HcReadRes"]:
    """One half read the new way: (its mixed input [rows, H], the stream with ``pending`` written + this half's injection dots)."""
    if block == ONE:
        return _run_one(gr, x, pending)
    rows, n = int(x.shape[0]), int(gr.hidden_size)
    wu, wn, eps = gr.input_mix_weight_up.weight, _norm_w(gr), float(gr.hc_norm.variance_epsilon)
    inject = getattr(gr, "block_inject_weight", None)
    wi = inject.weight if inject is not None else gr.input_mix_weight_down.weight[:K.HC]      # the last mixer injects nothing: any four rows, the dots are not used
    lowrank = int(wu.shape[1])
    # a stream the reads wrote themselves belongs to nobody else: written in place. Any other (an embedding, a layer the draft captures) stays as it is
    out = x if pending is None or getattr(pending, "own", False) else torch.empty_like(x)
    rs = torch.empty((rows, K.HC), dtype=torch.float32, device=x.device)
    inj = torch.empty((rows, K.HC), dtype=torch.float32, device=x.device)
    mixed = torch.empty((rows, n), dtype=x.dtype, device=x.device)
    parts = _blocks(rows, block)
    normed = torch.empty((parts[0][1], int(x.shape[1])), dtype=x.dtype, device=x.device)
    for a, b in parts:
        half = None if pending is None else (pending.bo[a:b], pending.inj[a:b])
        t = sp_begin()                                                     # FORMHP-PFDENSE: hc.pr_* are this way's steps
        K.read_into(x[a:b], out[a:b], half, wn, wi, eps, lowrank, rs[a:b], normed[:b - a], inj[a:b])
        sp_end(t, "hc.pr_read")
        t = sp_begin()
        down = gr.input_mix_weight_down(normed[:b - a])
        down = down[0] if isinstance(down, tuple) else down                # ReplicatedLinear: (out, bias), nn.Linear: out
        sp_end(t, "hc.pr_down")
        t = sp_begin()
        K.mix_into(down, wu, out[a:b], rs[a:b], wn, mixed[a:b])
        sp_end(t, "hc.pr_up_mix")
    return mixed, hr.HcReadRes(out, inj, pending is not None)


def _run_one(gr, x: torch.Tensor, pending, half_sums: bool = True) -> Tuple[torch.Tensor, "hr.HcReadRes"]:
    """:func:`run` with the read and the down product in one kernel, and the mix with FP16 sums (``half_sums`` = False: the prompt kernels' own mix, for the card probe)."""
    rows, n, wd, wu, wn = int(x.shape[0]), int(gr.hidden_size), gr.input_mix_weight_down.weight, gr.input_mix_weight_up.weight, _norm_w(gr)
    inject = getattr(gr, "block_inject_weight", None)
    wi = inject.weight if inject is not None else wd[:K.HC]                # as in run
    out = x if pending is None or getattr(pending, "own", False) else torch.empty_like(x)
    fp = lambda *shape: torch.empty(shape, dtype=torch.float32, device=x.device)  # noqa: E731
    t = sp_begin()
    rs, inj, lo = fp(rows, K.HC), fp(rows, K.HC), torch.empty((rows, int(wd.shape[0])), dtype=torch.float16 if half_sums else x.dtype, device=x.device)
    KD.down_into(x, out, None if pending is None else (pending.bo, pending.inj), wn, wi, wd, float(gr.hc_norm.variance_epsilon), rs, fp(rows, K.HC, int(wd.shape[0]) + K.HC), lo, inj)
    sp_end(t, "hc.pr_read_down")
    t = sp_begin()
    mixed = torch.empty((rows, n), dtype=x.dtype, device=x.device)
    (KD.mix_into if half_sums else K.up_mix_into)(lo, wu, out, rs, wn, mixed)
    sp_end(t, "hc.pr_up_mix")
    return mixed, hr.HcReadRes(out, inj, pending is not None)


def today(gr, x: torch.Tensor, pending) -> Tuple[torch.Tensor, Any]:
    """The same boundary through the kernels that ran before: (mixed, residuals)."""
    from flliper.kernels.ops.elementwise.hc_combine import hc_combine

    if pending is not None:
        x = hc_combine(pending.bo, x, pending.normed, gr.block_inject_weight.weight, gr.hc_count, gr.hidden_size)
    return gr._mix_today(x)


class _TodayPending(NamedTuple):
    bo: torch.Tensor
    normed: torch.Tensor           # the normed copy the combine takes its dots from


def _stream(gr, rows: int, device, seed: int):
    """A stream as the model's look: one large channel a row, rows of different size."""
    d, n = int(gr.hc_count) * int(gr.hidden_size), int(gr.hidden_size)
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((rows, d), generator=g, device=device, dtype=torch.float32)
    x *= torch.exp(torch.randn((rows, 1), generator=g, device=device))
    x[:, 7] *= 60.0
    x = x.to(torch.bfloat16)
    bo = (torch.randn((rows, n), generator=g, device=device, dtype=torch.float32) * 0.5).to(torch.bfloat16)
    return x, bo


def _oracle(gr, x: torch.Tensor, bo: torch.Tensor, inj: torch.Tensor):
    """FP64, in row blocks: (x' as it must be stored, mixed bf16, inj fp32, the terms of mixed, the terms of inj)."""
    wd, wu, wi = (m.weight.double() for m in (gr.input_mix_weight_down, gr.input_mix_weight_up, gr.block_inject_weight))
    wn, out = _norm_w(gr), []
    for a in range(0, int(x.shape[0]), 256):
        s = slice(a, a + 256)
        r, z = K.read_reference(x[s], bo[s], inj[s], wn, gr.block_inject_weight.weight, float(gr.hc_norm.variance_epsilon))
        v = (z @ wd.t()) / K.HC
        up = (v * torch.sigmoid(v)) @ wu.t()
        gate = torch.sigmoid(up)
        mixed = (gate * z).unflatten(-1, (K.HC, -1)).mean(-2)
        # what an output adds up, and how far one unit in the last place of ``up`` moves it (hc_mix_fp8_fused.reference_mix's scale)
        terms = (z.abs() * gate * (1.0 + (1.0 - gate) * up.abs())).unflatten(-1, (K.HC, -1)).mean(-2)
        out.append((r.x, mixed.to(torch.bfloat16), r.inj, terms.float(), (z.abs() @ wi.abs().t()).float()))
    return tuple(torch.cat(t) for t in zip(*out))


def selftest(gr, device, rows=TEST_ROWS, ways=((0,), (1024,))) -> Tuple[bool, str]:
    """The new way on the layer's own weights against the FP64 form: the stream to one unit in the last place, the dots to 2^-12 of their terms, the mixed rows by what their BF16 roundings amount to
    (hc_read_decode.exact / Pool, derived there): error / sigma, root mean square, mean and largest value -- within that, or, where the chain that runs today is outside it, no farther out than that
    chain in the same row blocks (both take cuBLAS' bf16 product, whose error moves with the number of its rows). Until 23.12. 1.25 times today's largest and 1.05 times today's mean error were allowed:
    that chain's mean error is 2.6 .. 2.8 times the new way's (boot of 7e4238c96b: 5.48e-04 against 1.93e-04), so a kernel that had lost half its precision would have passed."""
    from flliper.srt.layers import hc_read_decode as hd

    said = []
    # (every fourth row beyond 512: the pool's figure stands within 0.2 %)
    pooled = lambda mixed, at, k=1: hd.Pool().add(mixed[::k], *hd.exact(gr, at[::k], False)) if int(at.shape[0]) <= 512 * k else pooled(mixed, at, 2 * k)  # noqa: E731
    for i, n in enumerate(rows):
        x, bo = _stream(gr, n, device, 1223 + i)
        inj = torch.randn((n, K.HC), device=device, dtype=torch.float32, generator=torch.Generator(device=device).manual_seed(7 + i)) * 6.0
        want_x, want, want_inj, terms, inj_terms = _oracle(gr, x, bo, inj)
        kept = x.clone()
        for (block,) in ways if n > 1024 else ways[:1]:
            ref = pooled(torch.cat([_today_mixed(gr, want_x[a:b]) for a, b in _blocks(n, block)]), want_x)
            for own in (False, True):
                stream = x.clone() if own else x
                mixed, res = run(gr, stream, hr.HcPending(bo, inj, own), block)
                # one unit in the last place (2^-7 of the value at most), and what FP32 loses where the half cancels the stream
                bound = 2.0 ** -7 * want_x.float().abs() + 2.0 ** -21 * (x.float().abs() + 2 * bo.float().abs().repeat(1, K.HC))
                dx = float(((res.x.float() - want_x.float()).abs() / bound.clamp_min(1e-30)).max())
                dj = float(((res.inj - want_inj).abs() / inj_terms.clamp_min(1e-30)).max())
                at = f"rows={n} block={block} in_place={int(own)}"
                if not bool(torch.isfinite(mixed.float()).all()):
                    return False, f"{at}: not finite"
                if (res.x is stream) != own or (not own and not torch.equal(x, kept)):
                    return False, f"{at}: the stream was written {'beside' if own else 'over'} the caller's"
                if not dj <= 2.0 ** -12:
                    return False, f"{at}: the injection dots are off by {dj:.2e} of their terms"
                if not dx <= 1.0:
                    return False, f"{at}: the stream is off by {dx:.2f} of one unit in the last place"
                got = pooled(mixed, res.x)
                if not (got.rms <= max(hd.RMS, hd.RMS_OVER * ref.rms) and got.far <= max(hd.FAR, ref.far + FAR_OVER) and abs(got.bias) <= got.bias_allowed + abs(ref.bias)):
                    return False, f"{at}: mixed, error / sigma of the BF16 roundings: {got.line()}; today's chain {ref.line()}"
                said.append(f"{at} error/sigma {got.line()} (today {ref.line()})")
        del x, bo, inj, want_x, want, want_inj, terms, inj_terms, kept
    return True, "; ".join(said)


def _today_mixed(gr, x: torch.Tensor) -> torch.Tensor:
    m = gr._mix_today(x)
    return m[0]


def _room(device) -> int:
    """Bytes the card can still give (formhp_card_room: not what lies beside live blocks or belongs to the recorded graphs)."""
    from flliper.srt.formhp_card_room import available_bytes

    return int(available_bytes(device) or 0)


def timing(gr, device, widths=TIME_ROWS, card: Any = None, room: Optional[int] = None) -> Tuple[List[Cell], str]:
    """One whole boundary -- a finished half written, the next one's input mixed -- both ways, card time. The one kernel (:data:`ONE`) has to win a second race as well, without a pause between two launches:
it keeps the tensor cores and the memory busy at the same time, and at the 5090's 400 W the card lowers its clock for that -- 8 % slower at 6 144 rows, 11 % at 8 192."""
    from flliper.srt.formhp_card_room import Trial
    from flliper.srt.layers.formhp_card_timer import TorchCard, launch_us, sustained_us

    cells, said = [], []
    card = TorchCard(device) if card is None else card
    trial = Trial(device, TIME_BYTES_PER_ROW, FREE_MIB << 20, lambda: _room(device) if room is None else room)
    for n in widths:
        if why := trial.refuses(n):
            said.append(why)
            continue
        x, bo = _stream(gr, n, device, 5)
        normed = gr.hc_norm(x)
        inj = torch.zeros((n, K.HC), dtype=torch.float32, device=device)
        reps = 5 if n > 4096 else 9
        old = launch_us(lambda: today(gr, x, _TodayPending(bo, normed)), card, reps=reps, warmup=1)
        del normed
        mine = x.clone()
        new = {}
        for block in BLOCKS + ((ONE,) if OneState.ok else ()):
            if block > 0 and block * 3 // 2 > n:
                continue
            us = launch_us(lambda: run(gr, mine, hr.HcPending(bo, inj, True), block), card, reps=reps, warmup=1)
            if us is not None:
                new[block] = us
        one = new.pop(ONE, None)
        best = min(new, key=new.get) if new else 0
        row = (None, None)
        if one is not None and new.get(best) is not None:
            row = tuple(sustained_us([lambda b=b: run(gr, mine, hr.HcPending(bo, inj, True), b) for b in (best, ONE)], card))
            one = new[best] * row[1] / row[0] if row[0] and row[1] else None        # what it is worth beside the others: its share of their time in a row, not its time alone
        cells.append(Cell(n, old, new.get(best), best, one))
        f = lambda v: "?" if v is None else f"{v / 1e3:.3f}"  # noqa: E731
        said.append(f"rows={n} today {f(old)} ms new " + " / ".join(f"{f(v)} ({'whole' if not b else f'blocks of {b}'})" for b, v in new.items())
                    + (f" / in one {f(one)} (without a pause {f(row[1])} against {f(row[0])})" if OneState.ok else "") + f" -> {'IN ONE' if cells[-1].one else 'NEW' if cells[-1].new else 'today'}" + trial.took())
        del x, bo, inj, mine
    return cells, "; ".join(said)


def decide(gr, x: torch.Tensor) -> None:
    st = PromptState
    with torch.no_grad():
        try:
            why = _fits(gr, x)
            if why is None and _formb_peer():
                why = "a stage card of the pipeline prefill (not built there)"
            if why is not None:
                st.ok, st.why = False, why
                logger.warning("%s OFF: %s -> hc_norm + mix + combine kernels", TAG, why)
                return
            if getattr(gr, "block_inject_weight", None) is None:
                return                                                     # the last mixer: a layer's read decides
            ok, why = selftest(gr, x.device)
            st.ok, st.why, st.lowrank = bool(ok), why, int(gr.input_mix_weight_up.weight.shape[1])
            (logger.info if ok else logger.error)("%s self-test %s (%s)", TAG, "PASSED" if ok else "FAILED -> hc_norm + mix + combine kernels (today's chain)", why)
            if ok:
                _decide_one(gr, x.device)
                st.cells, said = timing(gr, x.device)
                logger.info("%s one boundary, card time: %s", TAG, said)
                if not any(c.new_us is not None and c.today_us is not None for c in st.cells):
                    st.cells = []
                    logger.error("%s no width could be timed: the new way serves every width UNTIMED (%s=0 = today's chain)", TAG, ENV)
        except Exception as exc:  # noqa: BLE001 -- today's chain is always there
            st.ok, st.why = False, f"{type(exc).__name__}: {exc}"
            logger.error("%s could not be judged (%s) -> hc_norm + mix + combine kernels (today's chain)", TAG, st.why)
        finally:
            if x.is_cuda and torch.cuda.is_available():
                torch.cuda.empty_cache()                                   # the test's streams go back before the next stage of the boot looks at the card


def _selftest_one(gr, device, rows=(65, 300, 1000)) -> str:
    """What the one kernel leaves -- the stream, its scales, silu(down / 4), the injection dots -- against the fp64 form rounded where it rounds ('' = right). The mixed rows alone would not show a
    down product that is a few per cent off."""
    wd, wn, wi, eps = gr.input_mix_weight_down.weight, _norm_w(gr), gr.block_inject_weight.weight, float(gr.hc_norm.variance_epsilon)
    for i, n in enumerate(rows):
        x, bo = _stream(gr, n, device, 77 + i)
        inj = torch.randn((n, K.HC), device=device, dtype=torch.float32, generator=torch.Generator(device=device).manual_seed(9 + i)) * 6.0
        for half in (None, (bo, inj)):
            out = x if half is None else x.clone()
            fp = lambda *shape: torch.empty(shape, dtype=torch.float32, device=device)  # noqa: E731
            rs, dots, lo = fp(n, K.HC), fp(n, K.HC), torch.empty((n, int(wd.shape[0])), dtype=torch.float16, device=device)
            KD.down_into(out, out, half, wn, wi, wd, eps, rs, fp(n, K.HC, int(wd.shape[0]) + K.HC), lo, dots)
            why = KD.judge(KD.down_reference(x, *(half or (None, None)), wn, wi, wd, eps), out, rs, lo, dots)
            if why:
                return f"rows={n} half={int(half is not None)}: {why}"
    return ""


def _decide_one(gr, device) -> None:
    """The read and the down product in one kernel, held against the same FP64 form by the same rule. 0 at the boot = not looked at: a kernel that faults on the card ends the process."""
    st = OneState
    wd = gr.input_mix_weight_down.weight
    why = f"{ONE_ENV}=0 at the boot" if not one_on() else KD.unfit(device, int(gr.hc_count), int(gr.hidden_size), int(wd.shape[0]))
    if why is None and not (wd.dtype == torch.bfloat16 and wd.is_contiguous() and wd.data_ptr() % 16 == 0):
        why = f"the mixer's weight: {wd.dtype}, contiguous {wd.is_contiguous()}"
    if why is None and not sums_fit(gr):
        why = f"a partial sum of this mixer's gates can reach {gr.__dict__[_LARGEST]:.0f}, FP16 ends at {FP16_MOST:.0f}"
    if why is not None:
        st.ok, st.why = False, why
        logger.info("%s OFF: %s -> the read, then the down product", ONE_TAG, why)
        return
    try:
        why = _selftest_one(gr, device)
        st.ok, st.why = (False, why) if why else selftest(gr, device, ways=((ONE,),))
        (logger.info if st.ok else logger.error)("%s self-test %s (%s)", ONE_TAG, "PASSED" if st.ok else "FAILED -> the read, then the down product", st.why)
    except Exception as exc:  # noqa: BLE001 -- the way above is there
        st.ok, st.why = False, f"{type(exc).__name__}: {exc}"
        logger.error("%s could not be judged (%s) -> the read, then the down product", ONE_TAG, st.why)


def _formb_peer() -> bool:
    """A Form B rank that is not the host: its first prompt pass comes in the middle of a pipeline prefill, too late for a self-test."""
    from flliper.srt import formhp_worker_forward as wf

    if not wf.formhp_active():
        return False
    try:
        return wf.get_formhp_host_runtime() is None
    except Exception:  # noqa: BLE001 -- a stage card has no host runtime
        return True


def read(gr, x: torch.Tensor, pending) -> Optional[Tuple[torch.Tensor, "hr.HcReadRes"]]:
    """One half of a prompt pass, or None: today's chain reads it."""
    if not _prompt_rows(x):
        return None
    w, st = way(), PromptState
    if w == "0" or st.ok is False:
        return None
    if st.ok is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        decide(gr, x)
        if not st.ok:
            return None
    c = cell_for(int(x.shape[0]), st.cells)
    one = bool(OneState.ok) and c is not None and c.one and one_on() and sums_fit(gr)
    if (w == "auto" and c is not None and not c.new and not one) or not _serves(gr, x, pending):
        return None
    st.launches += 1
    OneState.launches += int(one)
    return run(gr, x, pending, ONE if one else c.block if c is not None else 0)


def write(x: torch.Tensor, bo: torch.Tensor, inj: torch.Tensor) -> Optional[torch.Tensor]:
    """A finished half written where nothing reads the stream next (a captured layer, the PLE layer, the last layer), or None: the torch form."""
    rows = int(x.shape[0])
    if PromptState.ok is not True or not _prompt_rows(x) or not _flat(x, rows, K.HC * int(bo.shape[-1])) or not _flat(bo, rows, int(bo.shape[-1])) or inj.dtype != torch.float32 \
            or not inj.is_contiguous():
        return None
    return K.prompt_write(x, bo, inj, PromptState.lowrank)
