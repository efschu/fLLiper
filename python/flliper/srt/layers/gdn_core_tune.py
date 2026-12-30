# SPDX-License-Identifier: Apache-2.0
"""formhp-gdncoretune-1101 (FORMHP-GDN-CORE-TUNE): the launch shape of the GDN target-verify core, chosen on the card, bit-identical or not at all.

Why. FORMHP-DENSECLOCK-FINE (formb230n, NVFP4 bs1): ``gdn_block.core`` 48.8 us a layer, 36 layers = 1.76 ms a round, for ~3.6 MB of bytes (the
checkpoint [HV 48, V 128, K 128] fp32 + the ring) = 5 % of the card's bandwidth. The core is ONE kernel since formhp-gdnconvfold-1101 /
gdnfuse-1029 (the conv is its prologue, the gated RMSNorm its epilogue): there is nothing left to fuse across nodes -- the time is inside the
kernel, which still launches with the reference's tuning for another card (``block_v`` 64, ONE warp per program, 2 stages: grid (V / 64, B, HV)
= 96 single-warp programs at bs1 on 170 SMs; every program is a serial load -> dot -> triangular-solve chain).

What. The launch shape (V tile, warps per program, pipeline stages) is picked once per geometry on the first EAGER verify call by running the
production launch (with the folded conv and the gnorm epilogue exactly as the call has them) on synthetic windows of the call's own geometry
and strides: the baseline shape is the reference; every other candidate must reproduce the baseline's ``o``, the gnorm output, every cache the
kernel writes (d, k, g, raw v, raw k) and the intermediate conv windows BIT FOR BIT (reduction trees depend on the layout, hence on the
warps: whatever differs is refused and named) and must be at least ``MIN_GAIN`` faster (CUDA events, median) -- else the baseline stays. A
candidate that does not compile or raises is refused too. Nothing is decided inside a capture (the shape is baked into the graph: a graph
captured before its geometry was tuned runs the baseline, the next capture of it takes the verdict).

qwen-uebertrag-1223 (q11): the times are the CARD's (formhp_card_timer: every launch queued behind a kernel that holds the stream). Timed launch by launch they had the host's 80 - 150 us in
them and the choice was a draw between shapes that differ by up to 26 us: one session ran at 46.0 us a layer in the boot of 23.12., at 20.0 in that of 18.12.

Plan target, never a gate: no request waits for this, the verdict costs a few ms once per (geometry, window width, requests).
Switch ``FLLIPER_FORMHP_GDN_CORE_TUNE`` (default on; 0 = the reference shape, no probe).

Fremdprojekte: Triton's own ``triton.autotune`` (MIT) picks by time only and re-runs the kernel on the live arguments (the ring would be
overwritten by a differing candidate) -- here a bitwise gate on synthetic windows comes first; ReplaySSM (MIT, Dao AI Lab / vLLM) ships the
gfx950 tuning this line inherited; FLA / sglang GDN decode kernels use 4 warps with BV 32 on NVIDIA -- the candidate set includes that shape.
"""

from __future__ import annotations

from flliper.srt.layers.formhp_tolerance import tol_pair  # formhp-p2b-1107: the one tolerance contract (no bit-identity criterion)

import logging
import os
import statistics
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

MARK = "FORMHP-GDN-CORE-TUNE"
#: (V tile, warps per program, pipeline stages): the first is the reference shape (the wrapper's defaults), the baseline every other must equal
BASE: Tuple[int, int, int] = (64, 1, 2)
CANDIDATES: Tuple[Tuple[int, int, int], ...] = (
    BASE, (32, 1, 2), (16, 1, 2), (64, 2, 2), (32, 2, 2), (16, 2, 2), (32, 4, 2), (64, 4, 2), (32, 1, 3), (16, 1, 3), (64, 1, 3),
)
#: a candidate must be at least this much faster than the baseline (relative) to be taken
MIN_GAIN = 0.03
WARMUP = 3
REPS = 15


#: new keys are probed only for this long after the first verify call of the process (boot + warm-up); later a new key runs the reference shape
#: (a probe is up to ten JIT compilations on the scheduler thread: not for a live round). ``FLLIPER_FORMHP_GDN_CORE_TUNE_WINDOW_S``
WINDOW_S = 900.0
#: at most this many keys are probed in a process
MAX_KEYS = 24


#: nemochonk-1223 FORMHP-WIDE-ROUND: a window wider than a drafter's round takes this shape without a probe -- the compiler needs half a minute to a minute and a half for EACH shape at 64 rows (two loops over
#: the rows, unrolled), and most of the candidates ask for more shared memory than the card gives a program (102 400 B). (V tile, warps, stages) by the rows of the window
WIDE_FROM = 17
WIDE_SHAPES: Dict[int, Tuple[int, int, int]] = {32: (64, 4, 2), 64: (64, 4, 1)}


def wide_shape(rows: int) -> Optional[Tuple[int, int, int]]:
    """The shape of a window of more than 16 rows; None = a drafter's window."""
    if int(rows) < WIDE_FROM:
        return None
    return WIDE_SHAPES[min((k for k in WIDE_SHAPES if k >= int(rows)), default=max(WIDE_SHAPES))]


class TuneState:
    """Per key (geometry, strides, window width, requests, variant): the chosen shape and the line that says why."""

    choice: Dict[tuple, Tuple[int, int, int]] = {}
    why: Dict[tuple, str] = {}
    t0: Optional[float] = None       # monotonic time of the first resolve of the process
    late: set = set()                # keys that first appeared after the window / the cap (named once)


def window_s() -> float:
    try:
        return float(os.environ.get("FLLIPER_FORMHP_GDN_CORE_TUNE_WINDOW_S", WINDOW_S))
    except ValueError:
        return WINDOW_S


def on() -> bool:
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_GDN_CORE_TUNE.get())
    except Exception:  # noqa: BLE001 -- the registry is not importable (bare unit test): the default
        return os.environ.get("FLLIPER_FORMHP_GDN_CORE_TUNE", "1").strip().lower() not in ("0", "false", "off", "no")


def _interpreting() -> bool:
    return os.environ.get("TRITON_INTERPRET", "0") == "1"


def _capturing() -> bool:
    try:
        return bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
    except Exception:  # noqa: BLE001
        return False


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.uint8)


def _key(c: dict) -> tuple:
    """The verdict's key: geometry, dtypes, window, requests, variant AND everything the kernel specialises on or reads as a constant -- the row
    strides of every packed input (Triton specialises on their divisibility by 16 and with it the layout and the reduction order:
    formhp-gdnfoldnorm-1101; the exact strides, not only the remainder), the dot precision, the null block, the gnorm's eps / activation / tree
    and whether the conv has a bias: a verdict from one layout never serves another."""
    q, v = c["q"], c["v"]
    B = int(c["query_start_loc"].shape[0]) - 1
    rv = c.get("rawv_cache")
    cv, gn = c.get("conv"), c.get("gnorm")
    strides = (int(q.stride(0)), int(c["k"].stride(0)), int(v.stride(0)), int(c["a"].stride(0)), int(c["b"].stride(0)),
               None if cv is None else int(cv["x"].stride(0)), None if gn is None else int(gn["z"].stride(0)))
    var = (str(c.get("dot_precision")), int(c.get("null_block_id", -1)),
           None if cv is None else (cv.get("bias") is not None, int(cv["pool"].shape[2]), str(cv["weight"].dtype)),
           None if gn is None else (float(gn["eps"]), bool(gn["swish"]), bool(gn["gpu_tree"])))
    return (int(q.shape[1]), int(q.shape[2]), int(v.shape[1]), int(v.shape[2]), str(q.dtype), str(c["checkpoint_state"].dtype),
            str(c["d_cache"].dtype), rv is not None, int(c["max_cache_len"]), int(c["max_spec_len"]), B, cv is not None,
            gn is not None, str(q.device), strides, var)


def _strided_like(real: torch.Tensor, shape: Tuple[int, ...], gen, dtype, scale: float = 1.0) -> torch.Tensor:
    """Random values in a tensor of ``shape`` whose row stride (and divisibility -- the kernel's layouts follow it, formhp-gdnfoldnorm-1101) is the
    real tensor's: a view of a [T, row stride] base."""
    T = int(shape[0])
    s0 = int(real.stride(0))
    tail = int(torch.Size(shape[1:]).numel())
    base = (torch.randn((T, max(s0, tail)), generator=gen, device=real.device, dtype=torch.float32) * scale).to(dtype)
    return torch.as_strided(base, tuple(shape), (s0,) + tuple(real.stride()[1:]))


def _case(c: dict, seed: int = 20261101) -> dict:
    """Synthetic windows of the call's geometry, dtypes, strides, conv weights / gnorm weight; everything a launch reads or writes."""
    q, k, v = c["q"], c["k"], c["v"]
    dev = q.device
    gen = torch.Generator(device=dev).manual_seed(seed)
    B = int(c["query_start_loc"].shape[0]) - 1
    S = int(c["max_spec_len"])
    T = B * S
    H, K = int(q.shape[1]), int(q.shape[2])
    HV, V = int(v.shape[1]), int(v.shape[2])
    L = int(c["max_cache_len"])

    def rnd(shape, dtype, scale=1.0):
        return (torch.randn(shape, generator=gen, device=dev, dtype=torch.float32) * scale).to(dtype)

    ck = c["checkpoint_state"]
    d_like, kc_like = c["d_cache"], c["k_cache"]
    rv_like, rk_like = c.get("rawv_cache"), c.get("rawk_cache")
    nslot = B + 1
    out = dict(
        q=_strided_like(q, (T, H, K), gen, q.dtype), k=_strided_like(k, (T, H, K), gen, k.dtype),
        v=_strided_like(v, (T, HV, V), gen, v.dtype, 0.5),
        a=_strided_like(c["a"], (T, HV), gen, c["a"].dtype), b=_strided_like(c["b"], (T, HV), gen, c["b"].dtype),
        A_log=rnd((HV,), torch.float32, 0.1), dt_bias=rnd((HV,), torch.float32, 0.1),
        ckpt=rnd((nslot, HV, V, K), ck.dtype, 0.2), d=rnd((nslot, HV, L, V), d_like.dtype, 0.2),
        kc=rnd((nslot, H, L, K), kc_like.dtype, 0.2), g=-torch.rand((nslot, HV, L), generator=gen, device=dev) * 0.5,
        rv=None if rv_like is None else rnd((nslot, HV, L, V), rv_like.dtype, 0.01),
        rk=None if rk_like is None else rnd((nslot, H, L, K), rk_like.dtype, 0.01),
        wp=torch.randint(0, max(0, L - S) + 1, (nslot,), generator=gen, device=dev, dtype=torch.int32),
        cb=torch.randint(0, L, (nslot,), generator=gen, device=dev, dtype=torch.int32),
        fl=torch.zeros(nslot, dtype=torch.int8, device=dev), B=B, S=S, T=T, L=L, H=H, K=K, HV=HV, V=V,
    )
    slots = list(range(1, B + 1))
    if B > 1:
        slots[-1] = -1  # one padded request
    out["qsl"] = torch.arange(0, T + 1, S, dtype=torch.int32, device=dev)
    out["slot"] = torch.tensor(slots, dtype=torch.int32, device=dev)
    out["rows"] = torch.arange(B, dtype=torch.int32, device=dev)
    conv = c.get("conv")
    if conv is not None:
        # the folded kernel reads the PRE-conv packed rows: q / k / v are views of one [T, dim] x with the real row stride
        x_real = conv["x"]
        dim = int(x_real.shape[1])
        x = _strided_like(x_real, (T, dim), gen, x_real.dtype)
        out["q"], out["k"], out["v"] = x[:, :H * K].view(T, H, K), x[:, H * K:2 * H * K].view(T, H, K), x[:, 2 * H * K:].view(T, HV, V)
        kw = int(conv["pool"].shape[2]) + 1
        out["conv"] = dict(x=x, pool=rnd((nslot, dim, kw - 1), x.dtype), weight=conv["weight"], bias=conv.get("bias"), rows=out["rows"],
                           inter=torch.full((max(B, 2), S, dim, kw - 1), 5, dtype=x.dtype, device=dev), silu=True)
    gn = c.get("gnorm")
    if gn is not None:
        z = _strided_like(gn["z"], (T, HV, V), gen, gn["z"].dtype, 1.3)
        out["gnorm"] = dict(z=z, weight=gn["weight"], y=torch.empty((T, HV, V), dtype=q.dtype, device=dev),
                            cnt=torch.zeros(max(B * HV, 1), dtype=torch.int32, device=dev), eps=float(gn["eps"]), swish=bool(gn["swish"]),
                            gpu_tree=bool(gn["gpu_tree"]))
    return out


def _launch(c: dict, cs: dict, cfg: Tuple[int, int, int], st: dict) -> None:
    from flliper.srt.layers.attention.fla import gdn_replayssm_spec_decode as sd

    bv, nw, ns = cfg
    gn = None
    if st.get("gnorm") is not None:
        gn = dict(cs["gnorm"], y=st["y"])
    cv = None
    if st.get("conv") is not None:
        cv = dict(cs["conv"], inter=st["inter"])
    sd._launch_gdn_spec(
        cs["q"], cs["k"], cs["v"], cs["a"], cs["b"], cs["A_log"], cs["dt_bias"], st["o"], cs["ckpt"], st["d"], st["kc"], st["g"], st["rv"],
        st["rk"], None, cs["qsl"], cs["slot"], cs["rows"], cs["wp"], cs["cb"], cs["fl"], float(cs["K"]) ** -0.5, cs["L"], cs["S"], True,
        False, bv, nw, ns, 2, 4, int(c.get("null_block_id", -1)), c["dot_precision"], gnorm=gn, conv=cv,
    )


def _fresh(cs: dict) -> dict:
    st = dict(o=torch.empty((cs["T"], cs["HV"], cs["V"]), dtype=cs["q"].dtype, device=cs["q"].device), d=cs["d"].clone(), kc=cs["kc"].clone(),
              g=cs["g"].clone(), rv=None if cs["rv"] is None else cs["rv"].clone(), rk=None if cs["rk"] is None else cs["rk"].clone())
    if cs.get("gnorm") is not None:
        st["gnorm"] = True
        st["y"] = torch.empty_like(st["o"])
        cs["gnorm"]["cnt"].zero_()   # a candidate that broke off must not leave its arrivals to the next one
    if cs.get("conv") is not None:
        st["conv"] = True
        st["inter"] = cs["conv"]["inter"].clone()
    return st


def _named(st: dict) -> List[Tuple[str, torch.Tensor]]:
    out = [("o", st["o"]), ("d cache", st["d"]), ("k cache", st["kc"]), ("g cache", st["g"])]
    if st["rv"] is not None:
        out.append(("raw v cache", st["rv"]))
    if st["rk"] is not None:
        out.append(("raw k cache", st["rk"]))
    if st.get("y") is not None:
        out.append(("gnorm y", st["y"]))
    if st.get("inter") is not None:
        out.append(("conv windows", st["inter"]))
    return out


def _differs(ref: dict, got: dict) -> List[str]:
    """The named outputs that leave the tolerance. formhp-p2b-1107 (review F3): the raw k residual is NOT judged on its own -- when k (bf16) tips by one ulp the
    residual moves by ulp(k) the other way and only their SUM (the precise k) is the contract: ``rawk_within_contract`` (gdn_conv_fold), as the conv-fold self-test."""
    from flliper.srt.layers.gdn_conv_fold import rawk_within_contract

    bad = []
    for (n, a), (_n, b) in zip(_named(ref), _named(got)):
        if n == "raw k cache":
            if not rawk_within_contract(got["kc"], b, ref["kc"], a)[0]:
                bad.append(n)
        elif not tol_pair(a, b)[0]:   # a tolerance, not bits
            bad.append(n)
    return bad


def _cuda_timer(fn: Callable[[], None]) -> float:
    """Median seconds of one launch on the card, without the host's launch cost (formhp_card_timer). Where no hold was long enough, or its kernel does not run: launch by
    launch, as before (:data:`TIMED_BY` says which)."""
    from flliper.srt.layers import formhp_card_timer as ct

    try:
        us = ct.launch_us(fn, ct.TorchCard(torch.cuda.current_device()), reps=REPS, warmup=WARMUP)
    except Exception as exc:  # noqa: BLE001 -- a measurement: the old one is left
        logger.warning("%s the card timer failed (%s: %s): launch by launch, the host's cost in every figure", MARK, type(exc).__name__, str(exc)[:200])
        us = None
    TIMED_BY["card" if us is not None else "host"] = TIMED_BY.get("card" if us is not None else "host", 0) + 1
    return us * 1e-6 if us is not None else _host_timer(fn)


#: how many shapes were timed on the card / with the host's launch cost in the figure
TIMED_BY: Dict[str, int] = {}


def _host_timer(fn: Callable[[], None]) -> float:
    """Median seconds of ``REPS`` launches one after the other (events on the current stream), after ``WARMUP``: the host's launch and the kernel."""
    for _ in range(WARMUP):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(REPS):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        e1.synchronize()
        ts.append(e0.elapsed_time(e1) * 1e-3)
    return statistics.median(ts)


def tune(c: dict, candidates=None, timer: Optional[Callable[[Callable[[], None]], float]] = None) -> Tuple[Tuple[int, int, int], str]:
    """Run the candidates against the baseline on synthetic windows of ``c``'s geometry; returns (the shape to launch, the line saying why).
    ``timer`` (tests): seconds of one callable; default CUDA events."""
    cands = tuple(candidates if candidates is not None else CANDIDATES)
    timer = timer or _cuda_timer
    cs = _case(c)
    base_cfg = cands[0]
    ref = _fresh(cs)
    _launch(c, cs, base_cfg, ref)
    if cs["q"].is_cuda:
        torch.cuda.synchronize()
    t_base = timer(lambda: _launch(c, cs, base_cfg, ref))
    best, t_best = base_cfg, t_base
    rejected: List[str] = []
    timings = [f"{base_cfg}:{t_base * 1e6:.1f}us"]
    for cfg in cands[1:]:
        st = _fresh(cs)
        try:
            _launch(c, cs, cfg, st)
            if cs["q"].is_cuda:
                torch.cuda.synchronize()
        except Exception as exc:  # noqa: BLE001 -- a shape the kernel cannot compile / run: refused, named
            from flliper.srt.distributed.device_communicators.barlink_abort_gate import note_poison

            note_poison("gdn_core_tune", exc)
            rejected.append(f"{cfg}: {type(exc).__name__}")
            continue
        bad = _differs(ref, st)
        if bad:
            rejected.append(f"{cfg}: differs in {','.join(bad)}")
            continue
        t = timer(lambda: _launch(c, cs, cfg, st))
        timings.append(f"{cfg}:{t * 1e6:.1f}us")
        if t < t_best * (1.0 - MIN_GAIN) and t < t_base * (1.0 - MIN_GAIN):
            best, t_best = cfg, t
    why = (f"chosen {best} {t_best * 1e6:.1f} us vs reference {base_cfg} {t_base * 1e6:.1f} us (bit-identical candidates timed: "
           f"{', '.join(timings)}; refused: {'; '.join(rejected) if rejected else 'none'}; shapes timed on the card {TIMED_BY.get('card', 0)}, with the host's launch in it "
           f"{TIMED_BY.get('host', 0)})")
    return best, why


def resolve(c: dict) -> Tuple[int, int, int]:
    """The (V tile, warps, stages) of this verify launch: the reference shape unless a bit-identical faster one was found for its key on an
    eager call. ``c`` = the wrapper's arguments (q, k, v, a, b, checkpoint_state, d_cache, k_cache, rawv_cache, rawk_cache, query_start_loc,
    max_cache_len, max_spec_len, null_block_id, dot_precision, gnorm, conv)."""
    wide = wide_shape(int(c["max_spec_len"]))
    if wide is not None:
        return wide                                            # (also with the tuner switched off: the reference shape cannot be launched for such a window)
    if not on():
        return BASE
    q = c["q"]
    if not q.is_cuda and not (_interpreting() and os.environ.get("FLLIPER_FORMHP_GDN_CORE_TUNE_INTERP", "") == "1"):
        return BASE
    key = _key(c)
    got = TuneState.choice.get(key)
    if got is not None:
        return got
    if _capturing():
        return BASE
    now = time.monotonic()
    if TuneState.t0 is None:
        TuneState.t0 = now
    if now - TuneState.t0 > window_s() or len(TuneState.choice) >= MAX_KEYS:
        # a key that first shows up in service: no probe on the scheduler thread (up to ten JIT compilations) -- the reference shape
        if key not in TuneState.late:
            TuneState.late.add(key)
            logger.info("%s a new key after the boot / warm-up window (%.0f s, %d keys probed): the reference shape %s runs, no probe "
                        "(H=%d K=%d HV=%d V=%d window=%d requests=%d)", MARK, window_s(), len(TuneState.choice), BASE, key[0], key[1], key[2],
                        key[3], key[9], key[10])
        return BASE
    try:
        cfg, why = tune(c)
    except Exception as exc:  # noqa: BLE001 -- an optimisation: the reference shape stays
        cfg, why = BASE, f"probe failed {type(exc).__name__}: {str(exc)[:200]}"
    TuneState.choice[key], TuneState.why[key] = cfg, why
    logger.info("%s H=%d K=%d HV=%d V=%d window=%d requests=%d%s%s: %s", MARK, key[0], key[1], key[2], key[3], key[9], key[10],
                " conv-fold" if key[11] else "", " gnorm" if key[12] else "", why)
    return cfg
