# SPDX-License-Identifier: Apache-2.0
"""qwen-uebertrag-1223 (FORMHP-GDN-PROMPT): the linear mixer of a PROMPT pass between its two projections through Basalt's kernels (jit_kernel/gdn_prompt_basalt).

What ran, per mixer: the rows transposed, a causal conv, transposed back, q / k / v copied apart, the gates, the chunk rule's kernels with a state of 3.1 MB kept every 64 tokens (49 KB a row), the
gated norm. FORMHP-PFDENSE, Qwen, 5090 at 400 W, a pass of 14336 rows (23.12.2026): 413 ms in the 36 mixers, 215 - 250 of them the two products -- the rest is this.

Now three launches: the convs, norms, solves and gates of 16 tokens in one kernel, the recurrence with its state in the tensor cores' accumulators, the norm. No transposed copy, no copy of q / k / v,
and only the states somebody keeps: a pass is cut where the cache takes one.

THE BOOT DECIDES, as for FORMHP-HC-PROMPT: the first prompt-size pass holds the new way against an FP64 form of the same arithmetic (the output and the state, a carried state, a length off the
16-token grid, a cut), by the tolerance contract and beside today's chain on the same rows, then times both ON THE CARD at a few widths. A pass takes the way that was faster at the width nearest to
its own. A failure of any kind keeps today's chain, with an ERROR line.
``FLLIPER_FORMHP_GDN_PROMPT`` (also in the switch file, read at every mixer): auto (default) | 1 = the new way at every width once it passed | 0 = today's chain.

Fremdprojekte: Basalt v0.10.0 (MIT; after Infernix and ninfer, Apache-2.0) is taken over; flashinfer's gdn_prefill needs its own state layout and an sm_90a build, not measured faster anywhere."""
from __future__ import annotations

import logging
import math
import os
from typing import Any, List, NamedTuple, Optional, Sequence, Tuple

import torch

from flliper.jit_kernel import gdn_prompt_basalt as K

logger = logging.getLogger(__name__)

TAG = "FORMHP-GDN-PROMPT"
ENV = "FLLIPER_FORMHP_GDN_PROMPT"
#: rows a request on average from which on a pass of several goes through the kernels (a launch of its own per request costs more than it saves below); see :func:`takes`
MIN_ROWS = 256
#: qwen-1224: ... and for a pass of ONE request from here on -- its launches are paid once. Start 15c, 24.12., the dense layers of a pass without its experts: 103 - 106 ms for 84 to 224 rows with today's chain
#: (36 mixers, 0.9 ms of the host's thread each), 83 for 336 and 448 rows with these three launches. An agent's follow-up question has 282 new tokens in the middle
ONE_ROWS = 32
#: qwen-1224: the figure above in the running server (formhp_pf2b_switches, read at every mixer of a prompt pass); 256 = as before, a question alone stays with the chain below it, and so does a pass of several with one of
#: them below it
ONE_ENV = "FLLIPER_FORMHP_GDN_PROMPT_ONE_ROWS"
#: qwen-1225 (FORMHP-PFGRAPH-GDN): 1 (default) = a recorded prompt pass of the Form B host (formhp_pfgraph) computes its linear mixers with these kernels as well, where a pass from Python of that width would. It
#: could not until then, and with ONE_ROWS at 32 the pass from Python won the start's self-test at every width (84 rows: 81 ms against 97, today's chain 102): no pass was recorded any more, and in operation that
#: one takes longer. 0 = today's chain; set before the start, the pass is recorded as it was before. Read at every mixer of a recorded pass
RECORDED_ENV = "FLLIPER_FORMHP_PFGRAPH_GDN_PROMPT"
#: (rows, cut) of the self-test: off the 16-token grid, on it, and a slice cut where a state is kept; a short question's, whole and cut
TESTS = ((301, 0), (1024, 0), (1170, 576), (45, 0), (183, 96))
#: main-1226: slices below ONE_ROWS, as a pass of several requests has them: the end of a prompt, a question's few new tokens. With a verdict of their own (PromptState.few)
FEW_TESTS = ((1, 0), (5, 0), (17, 0))
TIME_ROWS = (128, 512, 2048, 8192, 14336)
#: bytes a row the timing holds at most at the same time (today's chain: the rows, two transposed copies, q / k / v, the states), and what stays free beside it
TIME_BYTES_PER_ROW, FREE_MIB = 160_000, 1104
#: qwen-v100-1223: how far the rows' and the states' errors (root mean square) may lie beyond what the kernels' OWN roundings make of an exact computation (K.rounded: 0.9999 .. 1.0001 in the interpreter
#: on the model's weights), and the largest beyond that form's largest. With one small thing wrong -- q and k rounded once more, the state cut instead of rounded, the output rounded once more, a decay
#: off by 1/1024 -- one of the two is 1.047 at the least. Until 23.12. it was 1.5 times the largest and 1.25 times the mean error of TODAY'S CHAIN: a kernel half again as far out would have passed
OVER, FAR_OVER = 1.02, 1.5


class Cell(NamedTuple):
    rows: int
    today_us: Optional[float]
    new_us: Optional[float]

    @property
    def new(self) -> bool:
        return self.new_us is not None and (self.today_us is None or self.new_us < self.today_us)


class PromptState:
    """One verdict a process (the mixers of all layers have one shape)."""

    ok: Optional[bool] = None      # None = not looked at yet
    why: str = ""
    cells: List[Cell] = []
    few: Optional[bool] = None     # the boot's verdict on slices below ONE_ROWS (FEW_TESTS); not True = such a one keeps its whole pass with today's chain
    chained: int = 0               # mixers of wide passes of several requests that today's chain computed for one with few rows
    launches: int = 0              # requests' slices the new way has computed
    short: int = 0                 # mixers of questions alone below MIN_ROWS that went the new way (the line that says ONE_ROWS acts)


#: mixers of prompt passes that keep a state inside themselves -- every prompt's last pass whose end is not on the 64-token grid --: computed here, and handed back because the pass did not name the place
KEPT = {"here": 0, "back": 0}


def _note_kept(md: Any, rows: int, reqs: int, here: bool) -> None:
    """The log's word on which kernels computed them: the first such pass, then every 64th (36 mixers each)."""
    src = getattr(md, "track_ssm_h_src", None)
    n = 0 if src is None or not getattr(md, "has_mamba_track_mask", False) else int(src.numel())
    if n <= 0:
        return
    KEPT["here" if here else "back"] += 1
    k = KEPT["here" if here else "back"]
    if k == 1 or k % 2304 == 0:
        said = "went through the three kernels" if here else f"was HANDED BACK to today's chain (right, and slower): it names the place of {len(getattr(md, 'track_h_cuts', None) or ())} of them"
        (logger.info if here else logger.warning)("%s a pass of %d rows, %d request(s), that keeps %d state(s) inside itself %s (mixers of such passes so far: %d here, %d handed back)", TAG, rows, reqs, n, said,
                                                  KEPT["here"], KEPT["back"])


def way() -> str:
    try:
        from flliper.srt.environ import envs

        v = str(envs.FLLIPER_FORMHP_GDN_PROMPT.get())
    except Exception:  # noqa: BLE001 -- a bare unit context
        v = os.environ.get(ENV, "auto")
    v = v.strip().lower()
    return "0" if v in ("0", "off", "false", "no") else "1" if v in ("1", "on", "true", "yes") else "auto"


def cell_for(rows: int, cells: Sequence[Cell]) -> Optional[Cell]:
    """The measured width nearest to ``rows`` (by ratio)."""
    return min(cells, key=lambda c: abs(math.log(rows / c.rows))) if cells and rows > 0 else None


class Weights(NamedTuple):
    conv: torch.Tensor             # fp32 [10240, 4]
    a_log: torch.Tensor            # fp32 [48]
    dt: torch.Tensor               # fp32 [48]
    gamma: torch.Tensor            # fp32 [128]
    eps: float
    silu: bool


def weights(mixer) -> Weights:
    """The mixer's small weights as the kernels take them (made once a mixer: 164 KB)."""
    kept = mixer.__dict__.get("_gdn_prompt_w")
    if kept is None:
        f = lambda t: t.detach().float().contiguous().clone()  # noqa: E731
        layer, norm = mixer.attn, mixer.norm
        kept = mixer.__dict__["_gdn_prompt_w"] = Weights(f(layer.conv_weights), f(layer.A_log), f(layer.dt_bias), f(norm.weight), float(norm.eps),
                                                         str(getattr(norm, "activation", "swish")) in ("swish", "silu"))
    return kept


def fits(mixer, qkvz: torch.Tensor, ba: torch.Tensor) -> Optional[str]:
    """Why this mixer cannot take the new way (None = it can)."""
    from flliper.srt.layers.gdn_core_gnorm import norm_why

    layer = mixer.attn
    why = norm_why(getattr(mixer, "norm", None))
    if why:
        return why
    if getattr(layer, "bias", None) is not None or str(getattr(layer, "activation", "silu")) != "silu":
        return f"a conv with a bias or activation {getattr(layer, 'activation', '?')}"
    if qkvz.dtype != torch.bfloat16 or ba.dtype != torch.bfloat16 or qkvz.dim() != 2 or ba.dim() != 2 or int(qkvz.shape[1]) != K.QKV + K.V or int(ba.shape[1]) != 2 * K.HV:
        return f"projections {tuple(qkvz.shape)} {qkvz.dtype} / {tuple(ba.shape)} {ba.dtype}"
    taps = int(layer.conv_weights.shape[-1])
    return K.unfit(qkvz.device, layer.num_k_heads, layer.num_v_heads, layer.head_k_dim, layer.head_v_dim, taps)


def _work(rows: int, device) -> torch.Tensor:
    w = torch.empty(K.work_bytes(rows) + 256, dtype=torch.uint8, device=device)
    off = (-int(w.data_ptr())) % 256
    return w[off: off + K.work_bytes(rows)]


def slice_(w: Weights, qkvz: torch.Tensor, ba: torch.Tensor, hist: torch.Tensor, state: torch.Tensor, cuts: Sequence[int], keep, y: torch.Tensor) -> None:
    """One request's rows: ``hist`` fp32 [10240, 3] the inputs before them, ``state`` fp32 [48, 128, 128] in place, ``y`` the outputs before the norm. ``keep(j)`` is called with the state after
    ``cuts[j]`` rows in place (ascending, on the 16-token grid)."""
    rows = int(qkvz.shape[0])
    qkv, b, a = qkvz[:, :K.QKV], ba[:, :K.HV], ba[:, K.HV:]
    work = _work(rows, qkvz.device)
    K.prepare(qkv, hist, a, b, w.conv, w.a_log, w.dt, work)
    at = 0
    for j, cut in list(enumerate(cuts)) + [(None, rows)]:
        if cut > at:
            h = hist if at == 0 else qkv[at - 3: at].t().float().contiguous()
            K.recur(qkv[at:cut], h, w.conv, work, at, rows, state, y[at:cut])
            at = int(cut)
        if j is not None:
            keep(j)


def run(mixer, qkvz: torch.Tensor, ba: torch.Tensor, lens: Sequence[int], hist: torch.Tensor, states: torch.Tensor, cuts: Sequence[Tuple[int, int]] = (), keep=None) -> torch.Tensor:
    """The mixer between its projections for the requests of a pass: ``lens`` their rows, ``hist`` fp32 [n, 10240, 3], ``states`` fp32 [n, 48, 128, 128] in place; ``cuts`` = (request, rows) where a
    state is kept, ``keep(j, state)`` for cuts[j]. -> the normed rows, bf16 [T, 6144], as the out projection takes them."""
    w, at, rows = weights(mixer), 0, int(qkvz.shape[0])
    y = torch.empty((rows, K.V), dtype=torch.bfloat16, device=qkvz.device)
    for i, n in enumerate(lens):
        n = int(n)
        mine = sorted((int(c), j) for j, (r, c) in enumerate(cuts) if int(r) == i)
        slice_(w, qkvz[at:at + n], ba[at:at + n], hist[i], states[i], [c for c, _j in mine], lambda k, _m=mine, _i=i: keep(_m[k][1], states[_i]), y[at:at + n])
        PromptState.launches += 1
        at += n
    out = torch.empty((rows, K.V), dtype=torch.bfloat16, device=qkvz.device)
    K.norm(y, qkvz[:, K.QKV:], w.gamma, w.eps, w.silu, out)
    return out


def _next_hist(qkv: torch.Tensor, lens: Sequence[int], hist: torch.Tensor) -> torch.Tensor:
    """The conv's inputs the next pass starts from: each request's last three rows, [n, 10240, 3]; one with fewer has the end of what stood before it (``hist``) in front."""
    ends, at = [], 0
    for i, n in enumerate(lens):
        n = int(n)
        at += n
        ends.append(qkv[at - 3: at].t() if n >= 3 else torch.cat((hist[i][:, n:].to(qkv.dtype), qkv[at - n: at].t()), dim=1))
    return torch.stack(ends)


def takes(lens: Sequence[int]) -> bool:
    """Does a pass of requests with ``lens`` rows go through the prompt kernels? One alone: from :func:`one_rows` on. Several: from :data:`MIN_ROWS` rows a request on, however few one of them brings.

    main-1226: until then a single request below 256 rows sent the WHOLE pass through today's chain -- the last piece of a long prompt with the next one's first page of 64 tokens behind it, 16 082 rows. The chain keeps 160 to
    200 KiB a row of its range where the kernels keep 60, and nobody had booked that: 4 360, 4 002, 3 848 MiB over the start of such passes against 3 313, 3 304, 2 686 at the same width, and some 200 ms more of
    every card's time (the median of 16 such passes of two starts, 26.12.2026)."""
    n, one = len(lens), one_rows()
    if n <= 1:
        return bool(n) and int(lens[0]) >= one
    least, st = min(int(x) for x in lens), PromptState
    if one >= MIN_ROWS:                                                        # the switch at 256: as before
        return least >= MIN_ROWS
    if sum(int(x) for x in lens) < MIN_ROWS * n:
        return False
    return least >= one or (least > 0 and (st.few is True or st.ok is None))   # (not looked at yet: the look itself decides, :func:`decide`)


def _on_card(t: torch.Tensor) -> bool:
    """The rows lie on a card and nobody is recording: a recorded pass names its requests' states by a tensor, not by the figures this way needs."""
    return bool(t.is_cuda) and not torch.cuda.is_current_stream_capturing()


def one_rows() -> int:
    """Rows from which on the pass of one request goes through the prompt kernels (never under the self-test's shortest slice's order, never over :data:`MIN_ROWS`)."""
    try:
        return min(MIN_ROWS, max(ONE_ROWS, int(os.environ.get(ONE_ENV, "") or ONE_ROWS)))
    except ValueError:
        return ONE_ROWS


def recorded_on() -> bool:
    return str(os.environ.get(RECORDED_ENV, "") or "1").strip().lower() not in ("0", "off", "false", "no")


def recorded(mixer, qkvz: torch.Tensor, ba: torch.Tensor) -> Optional[torch.Tensor]:
    """While a prompt pass of the Form B host is being recorded: the mixer between its projections becomes ONE break of the recording (:func:`beside_the_recording` on the live rows of every replay). None =
    nobody records, or the pass is recorded as before (the core a break, the gated norm recorded)."""
    from flliper.srt import formhp_pfgraph as _pfgraph

    if not _pfgraph.recording() or not recorded_on():
        return None
    return _pfgraph.gdn_prompt_break(mixer, qkvz, ba, K.V)


def beside_the_recording(mixer, qkvz: torch.Tensor, ba: torch.Tensor, forward_batch: Any) -> torch.Tensor:
    """The normed rows of a recorded pass's mixer, on its live rows: the prompt kernels where they would take a pass from Python, today's chain else. Nothing is decided here: the self-test in front of the
    first replay runs a pass from Python, that one asks for the verdict; a recording that is only being made is computed with today's chain."""
    out = maybe(mixer, qkvz, ba, forward_batch) if recorded_on() and PromptState.ok is not None else None
    return out if out is not None else chain(mixer, qkvz, ba, forward_batch)


def chain(mixer, qkvz: torch.Tensor, ba: torch.Tensor, forward_batch: Any) -> torch.Tensor:
    """Today's chain on the rows of a pass, as the model's forward has it: views of the two products, the core through the attention backend, the gated norm. -> bf16 [T, 6144]"""
    from flliper.srt.models.qwen3_5 import qwen3_5_gdn_prefill_projection_views

    qkv, z, b, a = qwen3_5_gdn_prefill_projection_views(qkvz, ba, mixer.local_num_k_heads, mixer.local_num_v_heads, mixer.head_k_dim, mixer.head_v_dim)
    core = mixer.attn(forward_batch, mixed_qkv=qkv, a=a, b=b)
    return mixer.norm(core.reshape(-1, core.shape[-1]), z).reshape(int(qkvz.shape[0]), -1)


def maybe(mixer, qkvz: torch.Tensor, ba: torch.Tensor, forward_batch: Any) -> Optional[torch.Tensor]:
    """The normed rows of a prompt pass's mixer, or None: today's chain computes it."""
    w, st, rows = way(), PromptState, int(qkvz.shape[0])
    if w == "0" or st.ok is False or rows < ONE_ROWS or not _on_card(qkvz):
        return None
    lens = [int(x) for x in (getattr(forward_batch, "extend_seq_lens_cpu", None) or ())]
    if sum(lens) != rows:
        return None
    if not takes(lens):
        return _chained(rows, lens)
    if st.ok is None:
        decide(mixer, qkvz, ba)
        if not st.ok:
            return None
        if not takes(lens):
            return _chained(rows, lens)
    c = cell_for(rows, st.cells)
    if w == "auto" and c is not None and not c.new:
        return None
    be = _backend()
    out = None if be is None else serve(mixer, qkvz, ba, forward_batch, be, lens)
    if be is not None:
        _note_kept(be.forward_metadata, rows, len(lens), out is not None)
    if out is not None and rows < MIN_ROWS:
        st.short += 1
        if st.short == 1 or st.short % 2304 == 0:                              # 36 mixers a pass: the first question, then every 64th
            logger.info("%s a question of %d rows alone: its mixers go through the three kernels (%d mixers so far; %s=%d = today's chain below %d rows)", TAG, rows, st.short, ONE_ENV, MIN_ROWS, MIN_ROWS)
    return out


def _chained(rows: int, lens: Sequence[int]) -> None:
    """A wide pass goes through today's chain for a request with few rows in it: said, for the memory nobody books."""
    st = PromptState
    if len(lens) > 1 and rows >= MIN_ROWS * len(lens):
        st.chained += 1
        if st.chained == 1 or st.chained % 2304 == 0:
            logger.warning("%s a pass of %d rows goes through today's chain, the shortest of its %d requests has %d (slices below %d rows: %s): 100 to 140 KiB a row more than the kernels keep (%d mixers so far)",
                           TAG, rows, len(lens), min(lens), one_rows(), "proven" if st.few else "not proven at the start", st.chained)
    return None


def serve(mixer, qkvz: torch.Tensor, ba: torch.Tensor, forward_batch: Any, be: Any, lens: Sequence[int]) -> Optional[torch.Tensor]:
    """What the backend's ``forward_extend`` does for a pass, the new way: each request's conv window and state out of the pool and back into it, a copy where the cache keeps one. None = nothing was
    touched, today's chain computes the pass."""
    md = be.forward_metadata
    cuts, tracked = list(getattr(md, "track_h_cuts", None) or ()), bool(getattr(md, "has_mamba_track_mask", False))
    if tracked and int(md.track_ssm_h_src.numel()) != len(cuts):
        return None                                                            # a state is kept at a place only the card knows
    cache = be.req_to_token_pool.mamba2_layer_cache(mixer.attn.layer_id)
    conv, ssm = cache.conv[0], cache.temporal
    if ssm.dtype != torch.float32 or tuple(ssm.shape[1:]) != (K.HV, K.S, K.S) or tuple(conv.shape[1:]) != (K.QKV, 3):
        return None
    idx, qkv = md.mamba_cache_indices.long(), qkvz[:, :K.QKV]
    hist = conv.index_select(0, idx).float() * (forward_batch.extend_prefix_lens > 0).view(-1, 1, 1)
    states = ssm.index_select(0, idx)
    if tracked:
        conv[md.conv_states_mask_indices] = qkv[md.track_conv_indices].transpose(1, 2).to(conv.dtype)
    out = run(mixer, qkvz, ba, lens, hist, states, cuts, lambda j, s: ssm.index_copy_(0, md.track_ssm_h_dst[j: j + 1].long(), s[None]))
    conv.index_copy_(0, idx, _next_hist(qkv, lens, hist).to(conv.dtype))
    ssm.index_copy_(0, idx, states)
    if tracked and int(md.track_ssm_final_src.numel()) > 0:
        ssm[md.track_ssm_final_dst] = ssm[md.track_ssm_final_src]
    return out


def _backend() -> Any:
    from flliper.srt.layers.attention.linear.gdn_backend import GDNAttnBackend
    from flliper.srt.model_executor.forward_context import get_attn_backend

    be = get_attn_backend()
    be = getattr(be, "linear_attn_backend", be)
    return be if isinstance(be, GDNAttnBackend) else None


# ------------------------------------------------------------------------------------------------- the boot's verdict
def today(mixer, extend, qkvz: torch.Tensor, ba: torch.Tensor, hist: torch.Tensor, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """The kernels that ran before, on one request's rows: (the normed rows, the state after them). ``extend`` = the backend's chunk rule."""
    from flliper.srt.layers.attention.linear import gdn_backend as gb
    from flliper.srt.models.qwen3_5 import qwen3_5_gdn_prefill_projection_views

    layer, rows, dev = mixer.attn, int(qkvz.shape[0]), qkvz.device
    qkv, z, b, a = qwen3_5_gdn_prefill_projection_views(qkvz, ba, layer.num_k_heads, layer.num_v_heads, layer.head_k_dim, layer.head_v_dim)
    loc = torch.arange(2, dtype=torch.int32, device=dev) * rows                # made on the card: a copy from the host waits for the stream, and the clock could never hold it (runs 9 / 10: "today ?")
    idx = torch.zeros(1, dtype=torch.int32, device=dev)
    conv = hist.to(torch.bfloat16)[None].clone()
    x = gb.causal_conv1d_fn(qkv.transpose(0, 1), layer.conv_weights, layer.bias, activation=layer.activation, conv_states=conv, has_initial_state=torch.ones(1, dtype=torch.bool, device=dev),
                            cache_indices=idx, query_start_loc=loc, seq_lens_cpu=[rows]).transpose(0, 1)[:rows]
    if int(x.shape[1]) <= gb.MAX_FUSED_QKV_SPLIT_DIM:
        q, k, v = gb.fused_qkv_split_gdn_prefill(x, layer.num_q_heads, layer.num_k_heads, layer.num_v_heads, layer.head_q_dim, layer.head_k_dim, layer.head_v_dim)
    else:                                                                      # the backend's own rule: a wider row is read through views
        q, k, v = torch.split(x, [layer.q_dim, layer.k_dim, layer.v_dim], dim=-1)
        q, k, v = (t.view(1, rows, h, d) for t, h, d in ((q, layer.num_q_heads, layer.head_q_dim), (k, layer.num_k_heads, layer.head_k_dim), (v, layer.num_v_heads, layer.head_v_dim)))
    g, beta = gb.fused_gdn_gating(layer.A_log, a, b, layer.dt_bias)
    st = state[None].clone()
    o, _last, _h = extend(q=q, k=k, v=v, g=g, beta=beta, ssm_states=st, cache_indices=idx, query_start_loc=loc)
    return mixer.norm(o.reshape(-1, o.shape[-1]), z).reshape(rows, K.V), st[0]


def inputs(rows: int, device, seed: int):
    """A request's rows as the projections leave them: every head its own size, a carried state and three rows before."""
    g = torch.Generator(device=device).manual_seed(seed)
    n = lambda *s: torch.randn(s, generator=g, device=device, dtype=torch.float32)  # noqa: E731
    qkvz = (n(rows, K.QKV + K.V) * torch.exp(0.5 * n(1, K.QKV + K.V)) * torch.exp(0.5 * n(rows, 1))).to(torch.bfloat16)
    ba = (n(rows, 2 * K.HV) * 2.0).to(torch.bfloat16)
    hist = n(K.QKV, 3).to(torch.bfloat16).float()
    return qkvz, ba, hist, n(K.HV, K.S, K.S) * 0.2


class _Far:
    """The errors of one way over the self-test's slices, in the size of what a normed value adds up: root mean square, largest; the states' and the kept states', each in the size of the state."""

    def __init__(self) -> None:
        self.n, self.sq, self.far, self.states = 0, 0.0, 0.0, []

    def add(self, rows: torch.Tensor, want: torch.Tensor, terms: torch.Tensor) -> None:
        e = (rows.double() - want) / terms.clamp_min(1e-30)
        self.n, self.sq, self.far = self.n + e.numel(), self.sq + float(e.pow(2).sum()), max(self.far, float(e.abs().max()))

    def state(self, st: torch.Tensor, want: torch.Tensor) -> None:
        self.states.append(float((st.double() - want).norm() / want.norm().clamp_min(1e-30)))

    rms = property(lambda self: (self.sq / max(1, self.n)) ** 0.5)
    st = property(lambda self: (sum(s * s for s in self.states) / max(1, len(self.states))) ** 0.5)

    def line(self) -> str:
        return f"rows={self.rms:.3e} largest={self.far:.2e} state={self.st:.3e}"


def selftest(mixer, extend, device, tests: Sequence[Tuple[int, int]]) -> Tuple[bool, str]:
    """The new way on the layer's own small weights against the FP64 form: as exact as an exact computation with the kernels' own roundings (K.rounded, :data:`OVER`), the rows, the state after them and a
    state kept at a cut. Today's chain is computed for the line only: it measures nothing."""
    w, new, own, old = weights(mixer), _Far(), _Far(), _Far()
    for i, (rows, cut) in enumerate(tests):
        qkvz, ba, hist, state = inputs(rows, device, 1223 + i)
        gates = (ba[:, :K.HV], ba[:, K.HV:])
        small = (hist, w.conv, w.a_log, w.dt, state, w.gamma, w.eps, w.silu)
        want, _y, want_st = K.reference(qkvz, gates, *small)
        z = qkvz[:, K.QKV:].double().view(rows, K.HV, K.S)
        act = (z * torch.sigmoid(z) if w.silu else torch.sigmoid(z)).abs()
        terms = want.abs() + (act * w.gamma.double().abs()).view(rows, K.V)                       # a normed value is of the size of 1: its error is relative to that, times the gate
        kept: List[torch.Tensor] = []
        st = state[None].clone()
        got = run(mixer, qkvz, ba, [rows], hist[None], st, [(0, cut)] if cut else (), lambda _j, s: kept.append(s.clone()))
        if not bool(torch.isfinite(got.float()).all()) or not bool(torch.isfinite(st).all()) or len(kept) != bool(cut):
            return False, f"rows={rows} cut={cut}: not finite, or no state kept at the cut"
        for far, (r, s) in ((new, (got, st[0])), (own, K.rounded(qkvz, gates, *small)), (old, today(mixer, extend, qkvz, ba, hist, state))):
            far.add(r, want, terms)
            far.state(s, want_st)
        if cut:
            first = (qkvz[:cut], (gates[0][:cut], gates[1][:cut]))
            _w, _y, half = K.reference(*first, *small)
            new.state(kept[0], half)
            own.state(K.rounded(*first, *small)[1], half)
    ok = new.rms <= OVER * own.rms and new.st <= OVER * own.st and new.far <= FAR_OVER * own.far
    said = f"{len(tests)} slices of {min(t[0] for t in tests)} .. {max(t[0] for t in tests)} rows, errors: {new.line()}; an exact computation with the same roundings {own.line()} (allowed {OVER} times); today's chain {old.line()}"
    return ok, said


def _room(device) -> int:
    from flliper.srt.formhp_card_room import available_bytes

    return int(available_bytes(device) or 0)


def timing(mixer, extend, device, widths: Sequence[int], card: Any = None, room: Optional[int] = None) -> Tuple[List[Cell], str]:
    """One mixer between its projections both ways, card time."""
    from flliper.srt.formhp_card_room import Trial
    from flliper.srt.layers.formhp_card_timer import TorchCard, launch_us

    cells, said = [], []
    card = TorchCard(device) if card is None else card
    trial = Trial(device, TIME_BYTES_PER_ROW, FREE_MIB << 20, lambda: _room(device) if room is None else room)
    for n in widths:
        if why := trial.refuses(n):
            said.append(why)
            continue
        qkvz, ba, hist, state = inputs(n, device, 5)
        reps = 5 if n > 4096 else 9
        old = launch_us(lambda: today(mixer, extend, qkvz, ba, hist, state), card, reps=reps, warmup=1)
        st = state[None].clone()
        new = launch_us(lambda: run(mixer, qkvz, ba, [n], hist[None], st), card, reps=reps, warmup=1)
        cells.append(Cell(n, old, new))
        f = lambda v: "?" if v is None else f"{v / 1e3:.3f}"  # noqa: E731
        said.append(f"rows={n} today {f(old)} ms new {f(new)} -> {'NEW' if cells[-1].new else 'today'}" + trial.took())
        del qkvz, ba, hist, state, st
    return cells, "; ".join(said)


def decide(mixer, qkvz: torch.Tensor, ba: torch.Tensor) -> None:
    st = PromptState
    with torch.no_grad():
        try:
            from flliper.srt.layers.hc_read_prompt import _formb_peer

            be = _backend()
            why = "no mixer backend" if be is None else fits(mixer, qkvz, ba)
            if why is None and _formb_peer():
                why = "a stage card of the pipeline prefill (not built there)"
            if why is not None:
                st.ok, st.why = False, why
                logger.warning("%s OFF: %s -> conv + chunk rule + norm kernels", TAG, why)
                return
            extend = be.kernel_dispatcher.extend
            ok, why = selftest(mixer, extend, qkvz.device, TESTS)
            st.ok, st.why = bool(ok), why
            (logger.info if ok else logger.error)("%s self-test %s (%s)", TAG, "PASSED" if ok else "FAILED -> conv + chunk rule + norm kernels (today's chain)", why)
            if ok:
                try:
                    few, why = selftest(mixer, extend, qkvz.device, FEW_TESTS)
                except Exception as exc:  # noqa: BLE001 -- today's chain runs in it too, on a single row; the other passes have their verdict already
                    few, why = False, f"{type(exc).__name__}: {exc}"
                st.few = bool(few)
                (logger.info if few else logger.error)("%s slices below %d rows %s (%s)", TAG, ONE_ROWS, "PASSED: a pass of several requests goes through the kernels whatever its shortest" if few else
                                                       "FAILED -> such a one keeps its whole pass with today's chain, which holds more memory than is booked", why)
                st.cells, said = timing(mixer, extend, qkvz.device, TIME_ROWS)
                logger.info("%s one mixer between its projections, card time: %s", TAG, said)
                if not any(c.new_us is not None and c.today_us is not None for c in st.cells):
                    st.cells = []
                    logger.error("%s no width could be timed: the new way serves every width UNTIMED (%s=0 = today's chain)", TAG, ENV)
        except Exception as exc:  # noqa: BLE001 -- today's chain is always there
            st.ok, st.why = False, f"{type(exc).__name__}: {exc}"
            logger.error("%s could not be judged (%s) -> conv + chunk rule + norm kernels (today's chain)", TAG, st.why)
        finally:
            if qkvz.is_cuda and torch.cuda.is_available():
                torch.cuda.empty_cache()                                       # the test's rows go back before the next stage of the boot looks at the card
