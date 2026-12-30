# SPDX-License-Identifier: Apache-2.0
"""formhp-d1overlap-1031 (D1b, FORMHP-L2PF): the next layer's dense weights into L2 on a side stream while the card's DRAM is idle.

SINCE 23.12.2026 (nemochonk-1221 k49, qwen-v100-1223; ``FLLIPER_FORMHP_L2PF_AT_TAIL``, default on) -- what follows below is the order before it, which 0 brings back.
The fork behind the window came too late: it ran beside the next layer's first kernels (the 95B, 21.12.: 13.3 us instead of 10.1 in 593 of 593 cases) while the memory had stood idle before them, and on
the Qwen it left out what those kernels read, the hyper-connections, and held 32 MiB of requests in front of theirs (Start 9: 28.6 us a read in the round, 18.8 alone). Now two forks a layer, each where
the card's memory is idle:
  * :func:`before_tail`, right before the window waits for its partners, when this card has computed its own experts: the next layer's weights in the order its kernels read them, hyper-connections first,
    then the block's way in. The requests go a step at a time and end when the wait is over -- the tail kernel's own stamp in the exchange's trace -- plus ``LEAD_US`` for the read that then runs out of the
    L2, or at ``MIB``. Until k49 the amount came from an average of the waits; the wait itself is there to be read.
  * :func:`mid`, between a block's projections and its core (the GDN's state kernel, the attention): the block's way out, the FFN half's hyper-connections, the router, the shared expert, up to ``MID_MIB``.
    Only for a model whose layers call it (``L2PF_MID``); any other has its weights as they are registered, all beside the wait.
Both amounts are live (switch file): the recorded rounds read them from the card. Without a word: beside the wait two thirds of the L2 where the layers are read in the named order (64 MiB on the 5090: the
probe of 23.12.2026, 48 layers on the card, waits of 5 / 25 / 50 us: 8.97 / 10.27 / 11.17 ms with the old order, 8.82 / 9.92 / 10.81 with 32 + 32 MiB, 8.63 / 9.34 / 10.24 with 64 + 64), a third
for any other model, where nobody has measured; beside the block a third. The core beside it reads its states meanwhile, which the probe's stand-in did not: Start 13, one session, in ONE run, dense_ms
6.78 with nothing asked for, 6.19 with 64 MiB beside the wait alone, 6.06 with 32 more beside the block, 6.07 with 24, 6.14 - 6.23 with 64 (core 17.2 us alone, 21.6 / 22.9 / 27.8 beside 24 / 32 / 64 MiB). How the L2 evicts is documented nowhere, so the boot measures how long 32 .. 80 MiB take
to be read again behind their prefetch (:func:`_times`), and the round itself judges the amounts (GRAPHCLOCK dense_ms, wall_ms). Bit for bit what it was, for the reason below.

Why (D1: the dense chain runs at ~31 % of the roofline and
overlaps nothing; Basalt prefetches the next layer's projection weights into L2 while the current layer's combine waits, verify.cpp:2904-2937).

WHAT THIS DOES. At the END of layer l's window (after its tail / collect kernel, i.e. when the layer's MoE work is done and the next layer's dense chain is
about to start) the window forks a side stream inside the captured verify graph and launches ``jit_kernel/l2_prefetch.cuh`` there: 8 one-thread CTAs
issue ``cp.async.bulk.prefetch.L2.global`` requests (64 KiB each) over the first ``budget`` bytes of layer l+1's dense weights, in the order the layer reads
them. The next layer starts with ~40 us of small latency-bound kernels (hc mixer norm / down, DENSECLOCK-FINE: 4 + 14 + 20 us) during which the DRAM
is idle; the fills run then, and the layer's big GEMVs (GDN in_proj / attention qkv, 61 us, at ~80 % of DRAM) find a part of their weights in L2. The
side stream joins ONCE per round, after the last window (the main stream never waits for a prefetch kernel: they are tiny and in-order on their own
stream). The last layer forks nothing (no next layer in the round).

BIT-IDENTICAL BY CONSTRUCTION. A prefetch is a cache hint: it writes nothing, no kernel can observe it, it faults on nothing; only the start order of
memory traffic moves. No value of any tensor can differ with or without it; the only things the stage can break are the capture (a stream fork that is
not joined) and the speed, which is why (1) the kernel is compiled and self-tested in an EAGER window before the first capture (a bulk prefetch over a
scratch buffer, bytes compared afterwards), (2) the fork is atomic -- everything it needs (ranges, stream, module) exists before the first fork -- and a
window first met inside a capture forks nothing (named once), (3) a failed self-test or any exception switches the stage off for the process, named,
and the join of an open fork is still made, (4) FLLIPER_FORMHP_L2PF=0 is the Notaus (no stream, no kernel: the window is the old one).

WHICH BYTES. The decoder layer's own parameters of layer l+1 in registration order (the order the layer reads them), skipping the routed experts
(``mlp.experts``: the tier arena has its own path), tensors below ``FLLIPER_FORMHP_L2PF_MIN_KIB`` (hc mixers, norms: their reads are latency, not
bandwidth), tensors not on the window's card, non-contiguous ones; until ``FLLIPER_FORMHP_L2PF_MIB`` is filled (default: a third of the card's L2, 32 MiB on
the 5090: the foreground kernels need the rest, and the PRESERVE / gr8 / vLLM-fork experience is that a prefetch beyond what stays resident is waste); the
last tensor is cut at the budget (a prefix). At most ``MAX_RANGES`` ranges per layer.

Measured nothing yet (no GPU in the building session): the A/B is FLLIPER_FORMHP_L2PF=0 against the default on the same image, DENSECLOCK / GRAPHCLOCK dense_ms
(bs1, bs6) and the greedy coherence gate; ``devtools/formhp_l2pf_bench.py`` times the layer's dense chain with and without the prefetch on a card.

Fremdprojekte: Basalt (MIT, src/kernels/cuda/hc_fused.cu hc_l2_prefetch_kernel + verify.cpp:2904-2937) -- the kernel and the fork; kindlingai/gr8 PR 108,
local-inference-lab/vllm PR 875 (SM120, FULL graph capture, side stream joined once), gittensor-ai-lab/sparkinfer PR 1352 (bulk form, per-line prefetch
partly dropped), PRESERVE (arXiv 2501.08192: footprint capped by the L2) -- the pattern. Not taken: cudaStreamAttrValue accessPolicyWindow / L2 persisting
(a window of PERSISTING lines for loads that hit: the dense set is gigabytes, the L2 96 MiB, and persisting lines must be released again -- no prefetch
semantics); ``prefetch.global.L2::evict_last`` (same release problem; a follow-up with a measured A/B).
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

logger = logging.getLogger(__name__)

TAG = "FORMHP-L2PF"
MAX_RANGES = 8
SELFTEST_BYTES = 4 << 20
#: changes of the amounts that may be on their way to the card at once
SENDS = 4
DEFAULT_L2_BYTES = 96 << 20
#: qwen-v100-1223 (ahead): the names of a layer's weights by when its kernels read them: before its block, the block's way in | the block's way out, what comes behind the block. A hyper-connection
#: read takes 12.5 MiB, Qwen's way in 80 (GDN) or 68 (attention), the way out 30, what comes behind it 27
BEFORE = ("attn_hyper_connection.",)
WAY_IN = ("in_proj", "qkv", "q_proj", "k_proj", "v_proj", "indexer")
WAY_OUT = ("out_proj", "o_proj")
BEHIND = ("mlp_hyper_connection.", "mlp.gate.", "mlp.shared_expert_gate.", "mlp.shared_expert.")
#: how long the requests go on behind the wait where a layer begins with a hyper-connection read: it reads the L2 by then, the memory stands idle for the 19 .. 29 us it takes (DENSECLOCK hc_attn)
LEAD_US_HC = 20.0
#: blocks of four lanes the boot times against each other, and the bytes it times with
BLOCKS = (8, 16, 32)
TIME_MIB = (32, 48, 64, 80)
#: waits the boot stands to see how much comes beside them (Qwen, 23.12.: 19 .. 65 us a layer with one session)
WAIT_US = (5, 25, 50)
#: rows of a decode window at the most: the fork beside a block belongs to those
WINDOW_ROWS = 64


def enabled() -> bool:
    from flliper.srt.environ import envs

    return bool(envs.FLLIPER_FORMHP_L2PF.get())


def at_tail() -> bool:
    """``FLLIPER_FORMHP_L2PF_AT_TAIL`` (default ON): the next layer's prefetch forks right BEFORE the window's tail wait (nemochonk-1221, k49: the 5090 spins for the peers' partials, its DRAM idle),
    a step at a time until the wait is over (qwen-v100-1223), and a second one beside the layer's block; 0 = the fork after the window with the fixed budget (formhp-d1overlap-1031)."""
    from flliper.srt.environ import envs

    return bool(envs.FLLIPER_FORMHP_L2PF_AT_TAIL.get())


def _capturing() -> bool:
    try:
        return bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
    except Exception:  # noqa: BLE001
        return False


# ---- seams the unit tests replace (the real ones need a card) ----------------------------------------------------------------------------------------
def _kernel():
    from flliper.jit_kernel import l2_prefetch as k

    return k


def _cur(device):
    return torch.cuda.current_stream(device)


def _make_stream(device):
    """formhp-l2pf-privstream-1105: a PRIVATE stream (``formhp_commit_graph.private_capture_stream``: cuStreamCreate NON_BLOCKING as an
    ExternalStream), never one of torch's 32 pooled priority-0 streams. Review prio-p0-1104 (a3): the old ``torch.cuda.Stream(device)``
    came from the same round-robin pool as the 48 shared-side streams (formhp_graph_window._shared_stream) and the stock capture
    ``Stream()`` of GroupCoordinator.graph_capture -- when it IS the capture stream, ``wait_stream`` is a no-op and the 32 MiB prefetch
    runs on the main chain (the DENSECLOCK hc_comb 26.6 us per layer of 230br / 230bs, where the decode capture had priority 0). The
    rule formhp-capstream-1102: a stream used inside a capture never comes from the pool."""
    from flliper.srt.layers.attention.formhp_commit_graph import private_capture_stream

    return private_capture_stream(device)


def _handle(stream) -> Optional[int]:
    """The raw ``cudaStream_t`` of a torch stream (``cuda_stream``), None when unreadable (stand-ins)."""
    try:
        v = getattr(stream, "cuda_stream", None)
        return None if v is None else int(v)
    except Exception:  # noqa: BLE001
        return None


def _stream_ctx(stream):
    return torch.cuda.stream(stream)


def _l2_bytes(device) -> int:
    return int(getattr(torch.cuda.get_device_properties(device), "L2_cache_size", 0) or DEFAULT_L2_BYTES)


def _selftest(k, st, device) -> None:
    """A bulk prefetch over a scratch buffer on the side stream: the bytes are unchanged and the kernel returns."""
    scratch = torch.arange(SELFTEST_BYTES // 4, dtype=torch.int32, device=device)
    ref = scratch.clone()
    r = torch.zeros((MAX_RANGES, 2), dtype=torch.int64)
    r[0, 0], r[0, 1] = int(scratch.data_ptr()), SELFTEST_BYTES
    r = r.to(device)
    st.stream.wait_stream(_cur(device))
    with _stream_ctx(st.stream):
        k.prefetch(r, 1, st.ctas)
    _cur(device).wait_stream(st.stream)
    torch.cuda.synchronize(device)
    if not torch.equal(scratch, ref):
        raise RuntimeError("the scratch buffer changed under a prefetch")


class _State:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.layers: Dict[int, Any] = {}     # MoE ordinal -> decoder layer module
        self.plans: Dict[int, Tuple[torch.Tensor, int, int]] = {}   # AT_TAIL=0: ordinal -> (ranges int64 [MAX_RANGES, 2] on the card, n, bytes)
        self.prepared = False
        self.broken = False
        self.why = ""
        self.device: Optional[torch.device] = None
        self.stream: Optional[torch.cuda.Stream] = None
        self.open = False                    # a fork is open (joined after the last window of the round)
        self.warned_capture = False
        self.forks = 0
        self.joins = 0
        self.ctas = 8
        self.streams_named = False           # formhp-l2pf-privstream-1105: the stream line, once at the first fork inside a capture
        self.same = 0                        # forks refused because the side stream WAS the current (capture) stream
        # qwen-v100-1223 (ahead)
        self.wait: Dict[int, torch.Tensor] = {}      # ordinal -> what is asked for beside the wait in front of it: host int64 [n, 2] (address, bytes), in reading order
        self.mid: Dict[int, torch.Tensor] = {}       # ordinal -> ... beside its own block
        self.l2 = DEFAULT_L2_BYTES
        self.lead_us = 0.0                           # the requests go on this long behind the wait (FLLIPER_FORMHP_L2PF_LEAD_US = -1)
        self.amount = DEFAULT_L2_BYTES // 3          # what is asked for at the most beside the wait, without a word (FLLIPER_FORMHP_L2PF_MIB = 0) ...
        self.amount_mid = DEFAULT_L2_BYTES // 3      # ... and beside the block (_MID_MIB = 0): a third of the L2, the block's way out (30 MiB on the Qwen)
        self.blocks = 16
        self.ctl: Optional[torch.Tensor] = None      # on the card: most bytes beside the wait, ns behind it, most bytes beside the block, 0 -- what a recorded round reads
        self.limits: Tuple[int, int, int] = (-1, -1, -1)   # what ctl holds
        self.said: Optional[torch.Tensor] = None     # on the card [ordinals, wait | mid, bytes | launches]
        self.staging: Optional[torch.Tensor] = None  # the host's side of ctl, pinned: a line of its own for every change that is still on its way (_set)
        self.sent: List[Any] = [None] * SENDS        # ... and what says that the card has fetched the line (None: it is free)
        self.mirror: Optional[torch.Tensor] = None
        self.last: Optional[torch.Tensor] = None     # the counters at the last line
        self.pending: Optional[Tuple[Any, List[float], Tuple[int, int, int], int]] = None
        self.gaps: List[float] = []                  # the waits of the sampled rounds since the last line
        self.rounds = 0
        self.said_t = -1e18
        self.ahead_of = -1                           # the ordinal this round's last fork beside a wait was for ...
        self.fork_at: Tuple[Optional[int], bool] = (None, False)   # ... on which stream, inside a capture or not


_S = _State()


def reset_for_tests() -> None:
    global _S
    _S = _State()


def install(model: Any, layer_ids: Sequence[int]) -> int:
    """Register the decoder layers of the Form B host by MoE ordinal (``layer_ids`` = the runtime's ``layer_ids``). Weights are read lazily at the first
    eager window (nothing is allocated here). Returns the number of layers registered."""
    layers = getattr(model, "layers", None)
    if layers is None:
        return 0
    start = int(getattr(model, "start_layer", 0))
    by_id: Dict[int, Any] = {}
    for off, layer in enumerate(layers):
        mlp = getattr(layer, "mlp", None)
        if mlp is None or getattr(mlp, "experts", None) is None:
            continue
        by_id[int(getattr(layer, "layer_id", start + off))] = layer
    with _S.lock:
        _S.layers = {o: by_id[int(lid)] for o, lid in enumerate(layer_ids) if int(lid) in by_id}
        _S.plans, _S.prepared = {}, False
        for o, layer in _S.layers.items():
            for m in (layer, getattr(layer, "linear_attn", None)):       # who calls mid(): the GDN block itself, an attention layer
                if m is not None:
                    try:
                        m.__dict__["_l2pf_ordinal"] = o
                    except AttributeError:                                # a view without a dict: no fork beside its block
                        pass
    return len(_S.layers)


def budget_bytes(device: Optional[torch.device] = None) -> int:
    """``FLLIPER_FORMHP_L2PF_MIB`` (> 0), else a third of the card's L2."""
    from flliper.srt.environ import envs

    mib = int(envs.FLLIPER_FORMHP_L2PF_MIB.get())
    if mib > 0:
        return mib << 20
    l2 = DEFAULT_L2_BYTES
    try:
        if device is not None and device.type == "cuda":
            l2 = _l2_bytes(device)
    except Exception:  # noqa: BLE001 -- an old torch without the attribute: the 5090's L2
        l2 = DEFAULT_L2_BYTES
    return max(1 << 20, l2 // 3)


def plan_ranges(tensors: Sequence[Tuple[str, torch.Tensor]], budget: int, min_bytes: int, *, device: Optional[torch.device] = None,
                max_ranges: int = MAX_RANGES) -> List[Tuple[int, int]]:
    """(address, bytes) ranges of the first ``budget`` bytes of ``tensors`` in the given order -- pure host arithmetic (the unit tests drive it).
    Routed experts, small, foreign-card, non-contiguous and duplicate tensors are skipped; the last range is cut at the budget; address and bytes
    are rounded to 16."""
    out: List[Tuple[int, int]] = []
    seen = set()
    left = int(budget)
    for name, t in tensors:
        if left < 16 or len(out) >= max_ranges:
            break
        if ".experts." in f".{name}." or name.startswith("experts.") or name.endswith(".experts"):
            continue
        if device is not None and t.device != device:
            continue
        if not t.is_contiguous() or t.numel() == 0:
            continue
        nb = int(t.numel()) * int(t.element_size())
        if nb < min_bytes:
            continue
        ptr = int(t.data_ptr())
        if ptr in seen:
            continue
        seen.add(ptr)
        a16 = (ptr + 15) & ~15
        n = ((min(nb - (a16 - ptr), left)) // 16) * 16
        if n < 16:
            continue
        out.append((a16, n))
        left -= n
    return out


def _decoder_layer_tensors(layer: Any) -> List[Tuple[str, torch.Tensor]]:
    return [(n, p.data) for n, p in layer.named_parameters()]


def reading_order(tensors: Sequence[Tuple[str, torch.Tensor]]) -> Tuple[List[Tuple[str, torch.Tensor]], List[Tuple[str, torch.Tensor]]]:
    """(what a layer reads until its block's core runs, what it reads from the block's way out on), each in the order its kernels read it. The small ones of a hyper-connection read (norm, injection) go in
    front of its two matrices. Names of another kind are left out; a layer without a way in that goes by one of the names: everything, as it is registered, beside the wait. Only for a layer whose class
    says ``L2PF_MID`` (its forward calls :func:`mid`): any other would never get the second half."""
    kind: Dict[int, List[Tuple[str, torch.Tensor]]] = {0: [], 1: [], 2: [], 3: []}
    for name, t in tensors:
        if ".experts." in f".{name}." or name.startswith("experts."):
            continue
        k = 0 if name.startswith(BEFORE) else 3 if name.startswith(BEHIND) else 2 if any(w in name for w in WAY_OUT) else 1 if any(w in name for w in WAY_IN) else None
        if k is not None:
            kind[k].append((name, t))
    if not kind[1]:
        return list(tensors), []
    nbytes = lambda e: int(e[1].numel()) * int(e[1].element_size())  # noqa: E731
    kind[0].sort(key=nbytes)
    kind[3].sort(key=lambda e: (next(i for i, b in enumerate(BEHIND) if e[0].startswith(b)), nbytes(e) if e[0].startswith(BEHIND[0]) else 0))
    return kind[0] + kind[1], kind[2] + kind[3]


def wait_words(backend: Any, layer: int) -> Tuple[int, int]:
    """The addresses of the two stamps of ``layer``'s exchange that tell whether this round's wait has ended (its request went out; the partners' answers were there), (0, 0) = this backend keeps none."""
    from flliper.srt.formhp_graphclock import STORE_ENTER, TRACE_STRIDE, WAIT_OK

    base = int(getattr(getattr(backend, "xchg_ep", None), "trace", None) or 0)
    return (base + 8 * (layer * TRACE_STRIDE + STORE_ENTER), base + 8 * (layer * TRACE_STRIDE + WAIT_OK)) if base else (0, 0)


def _limits(st: _State) -> Tuple[int, int, int]:
    """What the switches say now: (most bytes beside the wait, ns the requests go on behind it, most bytes beside the block). MiB 0 = the model's own amount, below 0 = none."""
    from flliper.srt.environ import envs

    most = lambda mib, own: 0 if mib < 0 else min(mib << 20 or own, st.l2) & ~15  # noqa: E731
    lead = int(envs.FLLIPER_FORMHP_L2PF_LEAD_US.get())
    return most(int(envs.FLLIPER_FORMHP_L2PF_MIB.get()), st.amount), int(1000 * (st.lead_us if lead < 0 else lead)), most(int(envs.FLLIPER_FORMHP_L2PF_MID_MIB.get()), st.amount_mid)


def _mark(device: torch.device) -> Any:
    """What has passed when the card has done all it was asked for on the current stream until now; None: it did it at once (no card)."""
    if device.type != "cuda":
        return None
    ev = torch.cuda.Event()
    ev.record()
    return ev


def _set(st: _State) -> bool:
    """The switches' values into the words the recorded rounds read, in place and in stream order; True = they changed. The card fetches the line when its stream comes to the copy: a line of the pinned
    memory is written again only once its last copy has run (qwen-1224, start 16a: two reservations wrote their lengths into one pinned buffer, the first ran with those of the second). All lines on
    their way: the change waits for the next sampled round."""
    want = _limits(st)
    if want == st.limits:
        return False
    line = next((i for i, ev in enumerate(st.sent) if ev is None or ev.query()), None)
    if line is None:
        return False
    with torch.inference_mode():                                          # the words were made under it, or not: both may be written here
        st.staging[line, :3] = torch.tensor(want, dtype=torch.int64)
        st.ctl.copy_(st.staging[line], non_blocking=st.ctl.device.type == "cuda")
        st.sent[line] = _mark(st.ctl.device)
    st.limits = want
    logger.info("%s SET beside the wait at the most %.0f MiB (on for %.0f us behind it), beside the block %.0f MiB", TAG, want[0] / 2**20, want[1] / 1e3, want[2] / 2**20)
    return True


def _selftest_ahead(k, st: _State, device) -> None:
    """The kernel on this card: it asks for as many bytes as it may, not at all once the wait is over, to the end while a stamp is an earlier round's; and it changes nothing."""
    scratch = torch.arange(SELFTEST_BYTES // 4, dtype=torch.int32, device=device)
    ref, p = scratch.clone(), int(scratch.data_ptr())
    rg = torch.tensor([[p, 1 << 20], [p + (1 << 20), SELFTEST_BYTES - (1 << 20)]], dtype=torch.int64)
    ctl = torch.tensor([3 << 20, 0], dtype=torch.int64, device=device)
    words = torch.tensor([5, 7, 3], dtype=torch.int64, device=device)        # a request at 5; a wait that ended at 7; one that ended at 3, a round earlier
    w = int(words.data_ptr())
    for what, at, want in (("no wait to watch", (0, 0), 3 << 20), ("a wait that still runs", (w, w + 16), 3 << 20), ("a wait that is over", (w, w + 8), 0)):
        said = torch.zeros(2, dtype=torch.int64, device=device)
        st.stream.wait_stream(_cur(device))
        with _stream_ctx(st.stream):
            k.ahead(rg, ctl, said, *at, st.blocks)
        _cur(device).wait_stream(st.stream)
        torch.cuda.synchronize(device)
        if said.tolist() != [want, 1]:
            raise RuntimeError(f"self-test, {what}: bytes and launches {said.tolist()}, {[want, 1]} expected")
    if not torch.equal(scratch, ref):
        raise RuntimeError("the scratch buffer changed under a prefetch")


def _beside_a_wait(k, st: _State, device, card: Any, at: Sequence[int], nbytes: int, ns: int) -> float:
    """MiB asked for beside a wait of ``ns`` that this card really stands, and for the lead behind it: the stop, the clock and the fill rate in one figure. Everything is queued behind a kernel that holds
    the stream, so that both begin together."""
    first = torch.tensor([1, 0], dtype=torch.int64, device=device)            # this layer's request is out, its wait still to come
    words, said = first.clone(), torch.zeros(2, dtype=torch.int64, device=device)
    ctl, cur = torch.tensor([1 << 40, int(1000 * st.lead_us)], dtype=torch.int64, device=device), _cur(device)
    p = int(words.data_ptr())
    for a in at:
        card.hold(200_000)
        words.copy_(first)
        st.stream.wait_stream(cur)
        with _stream_ctx(st.stream):
            k.ahead(torch.tensor([[a, nbytes]], dtype=torch.int64), ctl, said, p, p + 8, st.blocks)
        k.wait(words, ns)
        cur.wait_stream(st.stream)
    return float(said[0]) / max(1, len(at)) / 2**20


def _times(k, st: _State, device, card: Any = None, timer: Any = None) -> str:
    """What the card says about it, on the layers' own large weights (each launch another layer's: cold): how long 64 MiB take in 8 / 16 / 32 blocks -- the quickest serves -- and how long the same bytes take
    to be read once more behind it, beside the read from memory. NVIDIA documents neither how the L2 evicts nor what a prefetch may do ("may initiate"): this is measured or not known."""
    import itertools

    if timer is None:
        from flliper.srt.layers.formhp_card_timer import TorchCard, launch_us as timer

        card = TorchCard(device)
    big = [(a, n) for rg in st.wait.values() for a, n in rg.tolist()]
    top = max(n for _a, n in big)
    sizes = [m << 20 for m in TIME_MIB if m << 20 <= top] or [top]
    at = [a for a, n in big if n >= sizes[-1]]
    if len(at) * sizes[-1] < 2 * st.l2:
        return "not timed (too few large weights to find them cold)"
    out, said = torch.zeros(1, dtype=torch.int32, device=device), torch.zeros(2, dtype=torch.int64, device=device)
    ctl, turn, sms = torch.tensor([1 << 40, 0], dtype=torch.int64, device=device), itertools.cycle(at), int(torch.cuda.get_device_properties(device).multi_processor_count)

    def us(n: int, blocks: int, ask: bool, read: bool) -> Optional[float]:
        def one() -> None:
            a = next(turn)
            if ask:
                k.ahead(torch.tensor([[a, n]], dtype=torch.int64), ctl, said, 0, 0, blocks)
            if read:
                k.touch(a, n, out, 2 * sms)

        return timer(one, card, reps=24, warmup=2)

    f = lambda v: "?" if v is None else f"{v:.1f}"  # noqa: E731
    mid = min(sizes, key=lambda n: abs(n - (64 << 20)))
    ask = {b: us(mid, b, True, False) for b in BLOCKS}
    known = {b: t for b, t in ask.items() if t is not None}
    if known:
        st.blocks = min(known, key=known.get)
    again = []
    for n in sizes:
        cold, both, alone = us(n, st.blocks, False, True), us(n, st.blocks, True, True), us(n, st.blocks, True, False)
        again.append(f"{n >> 20} MiB {f(None if both is None or alone is None else both - alone)} us (from memory {f(cold)})")
    beside = ", ".join(f"{w} us {_beside_a_wait(k, st, device, card, at, sizes[-1], 1000 * w):.0f} MiB" for w in WAIT_US)
    return (f"{mid >> 20} MiB asked for in " + ", ".join(f"{b} blocks {f(t)} us" for b, t in ask.items()) + f" -> {st.blocks} blocks; read once more behind it: " + ", ".join(again)
            + f"; beside a wait and {st.lead_us:.0f} us behind it, of {sizes[-1] >> 20} MiB: " + beside)


def _prepare_ahead(st: _State, k, device: torch.device, n_layers: int) -> None:
    from flliper.srt.environ import envs

    st.l2 = _l2_bytes(device)
    before, least = False, int(envs.FLLIPER_FORMHP_L2PF_MIN_KIB.get()) << 10
    for o in range(n_layers):
        layer = st.layers.get(o)
        if layer is None:
            continue
        mine = bool(getattr(layer, "L2PF_MID", False))                        # its forward calls mid(): only then does somebody ask for what lies behind its block
        reading = getattr(layer, "l2pf_reading", None)                        # nemochonk-422b-1224: a layer that knows what is read behind the wait in front of it, and in which order
        first, behind = reading_order(_decoder_layer_tensors(layer)) if mine else (reading(st.layers.get(o - 1)) if callable(reading) else _decoder_layer_tensors(layer), [])
        before |= any(n.startswith(BEFORE) for n, _t in first)
        for d, ts in ((st.wait, first), (st.mid, behind)):
            rg = plan_ranges(ts, st.l2, 16 if mine else least, device=device, max_ranges=k.AHEAD_RANGES)        # (another model: as it is registered and without its many small ones, as before)
            if rg:
                d[o] = torch.tensor(rg, dtype=torch.int64)
    if not st.wait:
        raise RuntimeError("no layer's weights lie on this card")
    st.lead_us, st.amount = (LEAD_US_HC, 2 * st.l2 // 3) if before else (0.0, st.l2 // 3)
    st.amount_mid = st.l2 // 3
    pin = device.type == "cuda"
    st.ctl, st.said = torch.zeros(4, dtype=torch.int64, device=device), torch.zeros((n_layers, 2, 2), dtype=torch.int64, device=device)
    st.staging, st.mirror = torch.zeros((SENDS, 4), dtype=torch.int64, pin_memory=pin), torch.zeros((n_layers, 2, 2), dtype=torch.int64, pin_memory=pin)
    st.sent = [None] * SENDS
    st.last = torch.zeros((n_layers, 2, 2), dtype=torch.int64)
    _selftest_ahead(k, st, device)
    try:
        said = _times(k, st, device)
    except Exception as exc:  # noqa: BLE001 -- a figure for the log and the number of blocks: without it the default serves
        said = f"not timed ({type(exc).__name__}: {exc})"
    mean = lambda d: sum(int(r[:, 1].sum()) for r in d.values()) / max(1, len(d)) / 2**20  # noqa: E731
    logger.info("%s armed on %s: %d layers in the order they read; beside the wait in front of a layer up to %.1f MiB (hyper-connections, way in), beside its block up to %.1f MiB (way out, hyper-connections, "
                "router, shared expert), one join after the last window; self-test ok; card: %s (live: FLLIPER_FORMHP_L2PF_MIB, _MID_MIB, _LEAD_US; at the boot: FLLIPER_FORMHP_L2PF_AT_TAIL=0 = one fork behind "
                "the window as before, FLLIPER_FORMHP_L2PF=0 = off)", TAG, device, len(st.wait), mean(st.wait), mean(st.mid), said)
    _set(st)


def _prepare(st: _State, device: torch.device, n_layers: int) -> bool:
    """Eager only: compile the kernel, build every layer's ranges, run the self-test. False = the stage is off."""
    from flliper.srt.environ import envs

    with st.lock:
        if st.prepared:
            return not st.broken
        try:
            k = _kernel()
            k.load()
            st.ctas = int(envs.FLLIPER_FORMHP_L2PF_CTAS.get())
            st.device = device
            st.stream = _make_stream(device)
            if at_tail():
                _prepare_ahead(st, k, device, n_layers)
                st.prepared = True
                return True
            budget = budget_bytes(device)
            min_b = int(envs.FLLIPER_FORMHP_L2PF_MIN_KIB.get()) << 10
            total, nr = 0, 0
            for o in range(n_layers):
                layer = st.layers.get(o)
                if layer is None:
                    continue
                rg = plan_ranges(_decoder_layer_tensors(layer), budget, min_b, device=device)
                if not rg:
                    continue
                t = torch.zeros((MAX_RANGES, 2), dtype=torch.int64, device="cpu")
                for i, (a, n) in enumerate(rg):
                    t[i, 0], t[i, 1] = a, n
                st.plans[o] = (t.to(device), len(rg), sum(n for _a, n in rg))
                total += st.plans[o][2]
                nr += len(rg)
            _selftest(k, st, device)
            st.prepared = True
            logger.info("%s armed on %s: %d layers, %d ranges / %.1f MiB per layer on average (budget %.1f MiB of the %.0f MiB L2), %d CTAs, "
                        "fork at each window's end, one join after the last window; self-test ok (FLLIPER_FORMHP_L2PF=0 = off)", TAG, device,
                        len(st.plans), nr // max(1, len(st.plans)), total / max(1, len(st.plans)) / 2**20, budget / 2**20,
                        _l2_bytes(device) / 2**20, st.ctas)
            return True
        except Exception as exc:  # noqa: BLE001 -- an optimisation: any failure leaves the windows as they were, named
            st.prepared, st.broken, st.why = True, True, f"{type(exc).__name__}: {exc}"
            logger.warning("%s OFF: %s -- the windows keep the old order", TAG, st.why)
            return False


def after_window(n_layers: int, layer: int, h: torch.Tensor) -> None:
    """Called by ``FormhpGraphWindow.run`` after the window of MoE ordinal ``layer`` produced its output: the ONE join of the round after the last window; the fork of the next layer here only without
    AT_TAIL (else it is :func:`before_tail`'s). Never raises."""
    st = _S
    try:
        if st.open and layer >= n_layers - 1 and st.stream is not None:
            _cur(h.device).wait_stream(st.stream)   # the ONE join of the round (capture: closes the fork)
            st.open, st.ahead_of = False, -1
            st.joins += 1
            return
        if at_tail() or layer + 1 >= n_layers or not _ready(st, n_layers, layer, h):
            return
        plan = st.plans.get(layer + 1)
        if plan is None:
            return
        st.stream.wait_stream(_cur(h.device))
        st.open = True            # BEFORE the launch: a launch that raises still leaves a fork that the last window must join
        with _stream_ctx(st.stream):
            _kernel().prefetch(plan[0], plan[1], st.ctas)
        st.forks += 1
    except Exception as exc:  # noqa: BLE001 -- never breaks a window; a "CUDA error" surfaces at the next call anyway
        _off(st, f"at layer {layer}", exc)


def before_tail(n_layers: int, layer: int, h: torch.Tensor, words: Tuple[int, int] = (0, 0)) -> None:
    """Called by the window right BEFORE its tail wait (``be.window_tail`` / ``collect_peers``), when this card has nothing left to do for the layer: the next layer's weights on the side stream, until
    the wait is over (``words``: :func:`wait_words`). Nothing without AT_TAIL or in the last layer. Never raises."""
    st = _S
    try:
        if not at_tail() or layer + 1 >= n_layers or not _ready(st, n_layers, layer, h):
            return
        cur = _cur(h.device)
        if _launch(st, st.wait.get(layer + 1), 0, layer + 1, cur, words):
            st.ahead_of, st.fork_at = layer + 1, (_handle(cur), _capturing())
    except Exception as exc:  # noqa: BLE001 -- never breaks a window
        _off(st, f"beside the wait of layer {layer}", exc)


def mid(owner: Any, h: torch.Tensor) -> None:
    """Called by a layer between its block's way in and the block's core (``owner`` carries the ordinal :func:`install` gave it): what the layer reads from the block's way out on. Only where this round has
    just asked for the same layer's weights beside the wait in front of it -- on the same stream, in the same capture: then a window follows that joins. Never raises."""
    st = _S
    o = owner.__dict__.get("_l2pf_ordinal")
    if o is None or not st.open or st.ahead_of != o or st.broken or h.shape[0] > WINDOW_ROWS:
        return
    try:
        cur = _cur(h.device)
        if st.fork_at == (_handle(cur), _capturing()):
            _launch(st, st.mid.get(o), 1, o, cur, (0, 0))
    except Exception as exc:  # noqa: BLE001 -- never breaks a layer
        _off(st, f"beside the block of layer {o}", exc)


def _off(st: _State, where: str, exc: Exception) -> None:
    st.broken, st.why = True, f"{where}: {type(exc).__name__}: {exc}"
    logger.error("%s OFF %s", TAG, st.why)


def _launch(st: _State, ranges: Optional[torch.Tensor], which: int, o: int, cur: Any, words: Tuple[int, int]) -> bool:
    if ranges is None:
        return False
    st.stream.wait_stream(cur)
    st.open = True                # BEFORE the launch: a launch that raises still leaves a fork that the last window must join
    with _stream_ctx(st.stream):
        _kernel().ahead(ranges, st.ctl[2 * which:2 * which + 2], st.said[o, which], int(words[0]), int(words[1]), st.blocks)
    st.forks += 1
    return True


def _ready(st: _State, n_layers: int, layer: int, h: torch.Tensor) -> bool:
    """A fork may be made here (the first eager window prepares everything)."""
    if not enabled() or not h.is_cuda or st.broken or not st.layers:
        return False
    cap = _capturing()
    if not st.prepared:
        if cap:
            if not st.warned_capture:
                st.warned_capture = True
                logger.warning("%s not armed in this capture: no eager window ran before it (the graph keeps the old order)", TAG)
            return False
        if not _prepare(st, h.device, n_layers):
            return False
    if st.broken or st.device != h.device or st.stream is None:
        return False
    if st.open and layer == 0:
        st.open, st.ahead_of = False, -1   # a stale fork of an aborted round (its capture is gone with it)
    hs, hc = _handle(st.stream), _handle(_cur(h.device))
    if cap and not st.streams_named:
        st.streams_named = True
        logger.info("%s streams: l2pf cuda_stream=%s capture cuda_stream=%s same=%s private=%s (formhp-l2pf-privstream-1105: a pooled "
                    "side stream can BE the capture stream -- wait_stream is then a no-op and the prefetch runs on the main chain)", TAG,
                    hex(hs) if hs is not None else "?", hex(hc) if hc is not None else "?",
                    "?" if hs is None or hc is None else str(hs == hc).lower(), type(st.stream).__name__ == "ExternalStream")
    if hs is not None and hs == hc:
        st.same += 1
        if st.same == 1:
            logger.error("%s side stream %s IS the current stream: no fork (the prefetch would run on the main chain); "
                         "FLLIPER_FORMHP_CAPTURE_PRIVATE_STREAM off or no private stream?", TAG, hex(hs))
        return False
    return True


def note_round(gaps_us: Sequence[Optional[float]]) -> None:
    """A sampled round of the graph clock (its ``peer_wait`` per layer, us; None = not stamped): the switches' values into the words the recorded rounds read, and once a minute a line. Never raises."""
    st = _S
    try:
        if not at_tail() or not st.prepared or st.broken or st.ctl is None:
            return
        st.rounds += 1
        st.gaps.extend(float(g) for g in gaps_us if g is not None)
        _set(st)
        _say(st)
    except Exception as exc:  # noqa: BLE001 -- the words stay as they are, named once
        if not st.__dict__.get("note_said"):
            st.note_said = True
            logger.warning("%s note_round failed (%s: %s) -- the amounts stay as they are", TAG, type(exc).__name__, exc)


def _say(st: _State, every_s: float = 60.0) -> None:
    """How much was asked for, read without waiting: the counters set out for the host at one sampled round and are looked at at a later one."""
    import time

    if st.pending is not None:
        ev, gaps, lim, rounds = st.pending
        if ev is not None and not ev.query():
            return
        st.pending = None
        now, last = st.mirror.clone(), st.last
        st.last, d = now, now - last
        mib = [float(d[:, w, 0].sum()) / max(1, int(d[:, w, 1].sum())) / 2**20 for w in (0, 1)]
        q = lambda p: gaps[min(len(gaps) - 1, int(p * len(gaps)))] if gaps else 0.0  # noqa: E731
        logger.info("%s ROUND wait_us p10=%.1f med=%.1f p90=%.1f (%d sampled rounds); asked for a layer: beside the wait %.1f of %.1f MiB, beside the block %.1f of %.1f MiB, %d launches", TAG, q(0.1), q(0.5),
                    q(0.9), rounds, mib[0], lim[0] / 2**20, mib[1], lim[2] / 2**20, int(d[:, :, 1].sum()))
        return
    now = time.monotonic()
    if now - st.said_t < every_s:
        return
    st.said_t = now
    cuda = st.said.device.type == "cuda"
    with torch.inference_mode():
        st.mirror.copy_(st.said, non_blocking=cuda)
    ev = None
    if cuda:
        ev = torch.cuda.Event()
        ev.record()
    st.pending, st.gaps, st.rounds = (ev, sorted(st.gaps), st.limits, st.rounds), [], 0


def state_line() -> str:
    s = _S
    return (f"{TAG} state={'off' if (not enabled() or s.broken) else ('on' if s.prepared else 'unprepared')} layers={len(s.wait) or len(s.plans)} forks={s.forks} "
            f"joins={s.joins} same_stream={s.same}" + (f" why={s.why}" if s.why else ""))
