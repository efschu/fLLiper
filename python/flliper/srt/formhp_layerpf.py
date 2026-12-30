# SPDX-License-Identifier: Apache-2.0
"""formhp-layerpf-1031 FORMHP-LAYERPF: planner of a layer-by-layer ("virtual window") prefill of long prompts.

The weights side is already layer by layer: one MoE window = ONE layer over ALL T rows of the chunk, the cold stream fetches the layer's
cold experts once per window, and the wavefront (``formhp_pf_overlap``) runs K row ranges of the chunk through the layers against each
other. What the chunk size T decides is how often the cold stream is paid: its bytes are constant per window (formb227: 18.8-20.0 GiB on
the host card + 7.4 GiB on the two 3080s, ~0.9-1.2 s at the shared Gen4 x16 uplink), the rows it serves are T. Measured at T 8960-11136
the stream is hidden behind the compute (h2d_exposed 10 ms of 925 ms) and a chunk costs
~0.20 ms per row; below ``T* = cold_ms / per_row_ms`` (4.4-6.2k rows) the stream is longer than the compute and the window costs the stream:
T / 0.9 s ~ 1700 rows/s instead of ~5000.

Where T is small because the free VRAM is (decode neighbours, chunk room spent), the lever is to price the window as the wavefront really
holds it -- persistent bytes per row of all ranges + the transient of ONE running range -- not rows x 0.93 MiB. This module is the pure
part of that: the cost model (fitted to PREFILLCLOCK rounds), the threshold, and the plan (``K`` ranges of ``R`` rows, a multiple of the
exchange's sub-chunk rows, and the window the card can hold). It reads nothing from the card; ``FORMHP-LAYERPF`` is its log line. The
ChunkFit price and the K > 4 children are the next stage (they need the peak-vs-K measurement of the bench plan, section 7 of the design).

Switch ``FLLIPER_FORMHP_LAYER_PREFILL`` (default on), 0 = the chunk path as before.
Fremdprojekte: FlexGen (Apache-2.0, zig-zag block schedule: layer-before-block order), KTransformers layerwise prefill (Apache-2.0: the
token threshold = the crossover of hybrid and streamed prefill), MoE-Lightning (roofline cost model: compute vs link axis). Principles only.
"""

from __future__ import annotations

import dataclasses
import logging
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-LAYERPF"
GIB = float(1 << 30)
MIB = float(1 << 20)

#: measured start values (formb227 NVFP4, Qwen3.8-Flash-Next, 31.10.: T 8960 / 11136 -> 1870 / 2305 ms)
DEFAULT_PER_ROW_MS = 0.20
DEFAULT_FIXED_MS = 78.0
DEFAULT_UPLINK_GBPS = 24.0          # the host card's measured copy rate (22-25 GB/s); the Gen4 x16 uplink is shared by all three cards
DEFAULT_COLD_GIB = 27.45            # all cards' cold bytes per window sweep (host 20.0 + peers 7.4)
DEFAULT_PERSIST_MIB_PER_ROW = 0.03  # hidden + 4 HC streams (20.5 KB) + residual + PLE state, bf16
DEFAULT_TRANSIENT_MIB_PER_ROW = 0.90  # FORMHP-CHUNK-FIT source=measured: 10423 MiB at 11603 rows
#: what the prediction may be off by while it stands on the constants above (another boot's); once the model is fitted to this server's own rounds any gain counts (:func:`gain_needed`)
MIN_GAIN = 0.10


#: formhp-layerpf-boot-1102 (v2, review 02.11.): a SEQUENTIAL sample shows ONE transient; in the wavefront two live at once (attention of range
#: i, the MoE buffers of range i-1), so until a wavefront pass measured it the transient part is priced TWICE (on top of the standing 10 %)
BOOT_TRANSIENT_MULT = 2.0
#: bytes assumed for ONE child attention backend not built yet (formb230t log: 2 children = +65.3 MiB allocated, 32.7 MiB each; rounded up)
CHILD_EST_MIB = 48.0
#: windows planned on the sequential basis; ``_LEARN["windows"]`` counts the measured ones -- one bootstrap window in flight at a time.
#: ``age`` = decisions since it was planned, ``t`` = when (monotonic): the pending state is a guard, never a lock -- :func:`boot_release` frees it when
#: the window cannot be measured any more (v3, review 02.11.), and it expires by itself after BOOT_PENDING_PASSES decisions or BOOT_PENDING_S seconds
_BOOT: Dict[str, Any] = {"planned": 0, "age": 0, "t": 0.0, "released": 0, "expired": 0}
BOOT_PENDING_PASSES = 8
BOOT_PENDING_S = 120.0


def sequential_sample(sample_ref: Optional[Tuple[int, int]]) -> bool:
    """True when the price's base sample came from a pass of ONE range (``sample_ref`` None = not reported, or ``(rows, 1)``): a bootstrap
    basis (one transient, doubled until a wavefront pass measured it). formhp-layerpf-seq-1102 v2: ``sample_ref[1] < 2``, not ``is None``."""
    return sample_ref is None or int(sample_ref[1]) < 2


def boot_pending() -> bool:
    """A bootstrap window was planned and its pass has not been measured by :func:`learn` yet: no further bootstrap window (the price of the
    first one has no wavefront measurement behind it, the next one has its overshoot as margin). False again when it was released, or ran out
    of its passes / seconds (named once)."""
    if int(_BOOT["planned"]) <= int(_LEARN["windows"]):
        return False
    import time as _time

    if int(_BOOT["age"]) >= BOOT_PENDING_PASSES or (_time.monotonic() - float(_BOOT["t"])) >= BOOT_PENDING_S:
        _BOOT["planned"] = int(_LEARN["windows"])
        _BOOT["expired"] = int(_BOOT["expired"]) + 1
        logger.warning("%s bootstrap window never measured after %d decisions / %.0f s: the guard is lifted (expired=%d)", MARK,
                       int(_BOOT["age"]), BOOT_PENDING_S, int(_BOOT["expired"]))
        return False
    return True


def note_boot_window() -> None:
    import time as _time

    _BOOT.update(planned=int(_LEARN["windows"]) + 1, age=0, t=_time.monotonic())


def boot_release(why: str) -> None:
    """The planned bootstrap window cannot be measured any more (its pass was not a measurable prefill forward, the measurement failed, a later plan
    replaced it): it counts as failed -- the guard is lifted so the next decision may plan again (a failed window teaches nothing, the wavefront
    base and the other trips stay as they are)."""
    if int(_BOOT["planned"]) > int(_LEARN["windows"]):
        _BOOT["planned"] = int(_LEARN["windows"])
        _BOOT["released"] = int(_BOOT["released"]) + 1
        logger.info("%s bootstrap window released unmeasured (%s; released=%d)", MARK, why, int(_BOOT["released"]))


def bootstrap_on() -> bool:
    """``FLLIPER_FORMHP_LAYERPF_BOOTSTRAP`` (environ.py, default on): the planner may start from a sequential pass's sample and build the
    wavefront's child backends itself (formb230t: 202 x ``children:no_children`` + ``no_measured_pass`` until a 4736-row chunk ran as a
    wavefront -- 26 min of a full-KV boot, and in a regime where chunks stay below 4096 rows that never happens)."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_LAYERPF_BOOTSTRAP.get())
    except Exception:  # noqa: BLE001 -- bare unit context: the variable itself
        raw = str(os.environ.get("FLLIPER_FORMHP_LAYERPF_BOOTSTRAP", "") or "").strip().lower()
        return not raw or raw not in ("0", "false", "off", "no")


def enabled() -> bool:
    """``FLLIPER_FORMHP_LAYER_PREFILL`` (environ.py, default on)."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_LAYER_PREFILL.get())
    except Exception:  # noqa: BLE001 -- bare unit context: the variable itself
        raw = str(os.environ.get("FLLIPER_FORMHP_LAYER_PREFILL", "") or "").strip().lower()
        return not raw or raw not in ("0", "false", "off", "no")


@dataclasses.dataclass
class CostModel:
    """wall(T) = fixed + max(per_row * T, cold_ms): the cold stream overlaps the compute (copy stream), so the window costs the larger."""

    per_row_ms: float = DEFAULT_PER_ROW_MS
    fixed_ms: float = DEFAULT_FIXED_MS
    cold_gib: float = DEFAULT_COLD_GIB
    uplink_gbps: float = DEFAULT_UPLINK_GBPS
    #: formhp-layerpf-fit-1106: the knee T* FITTED from this boot's prefill rounds (``fit_knee``); None = the constants above (formb227)
    knee_rows: Optional[float] = None

    @property
    def cold_ms(self) -> float:
        if self.knee_rows is not None:
            return float(self.knee_rows) * self.per_row_ms   # the stream time at which compute just hides it
        return self.cold_gib * GIB / (self.uplink_gbps * 1e9) * 1e3

    def wall_ms(self, rows: int) -> float:
        return self.fixed_ms + max(self.per_row_ms * max(0, int(rows)), self.cold_ms)

    def rows_per_s(self, rows: int) -> float:
        return 1e3 * max(0, int(rows)) / self.wall_ms(rows) if rows > 0 else 0.0

    def threshold_rows(self) -> int:
        """T*: the window whose compute just hides the cold stream."""
        if self.knee_rows is not None:
            return int(round(self.knee_rows))
        return int(round(self.cold_ms / self.per_row_ms)) if self.per_row_ms > 0 else 0

    def prompt_ms(self, prompt_rows: int, window_rows: int) -> float:
        """Prompt cost with windows of ``window_rows`` (the last one shorter)."""
        full, rest = divmod(int(prompt_rows), max(1, int(window_rows)))
        return full * self.wall_ms(window_rows) + (self.wall_ms(rest) if rest else 0.0)

    @classmethod
    def fit(cls, rounds: Sequence[Tuple[int, float]], cold_gib: float = DEFAULT_COLD_GIB,
            uplink_gbps: float = DEFAULT_UPLINK_GBPS) -> "CostModel":
        """Least squares line through compute-bound rounds ``[(rows, wall_ms)]`` (at least two different sizes, rows large enough that
        the stream is hidden): wall = fixed + per_row * rows. Falls back to the measured start values."""
        pts = [(int(r), float(w)) for r, w in rounds if r > 0 and w > 0]
        if len({r for r, _ in pts}) < 2:
            return cls(cold_gib=cold_gib, uplink_gbps=uplink_gbps)
        n = len(pts)
        mx, my = sum(r for r, _ in pts) / n, sum(w for _, w in pts) / n
        sxx = sum((r - mx) ** 2 for r, _ in pts)
        a = sum((r - mx) * (w - my) for r, w in pts) / sxx
        b = my - a * mx
        return cls(per_row_ms=max(a, 1e-6), fixed_ms=max(b, 0.0), cold_gib=cold_gib, uplink_gbps=uplink_gbps)

    @classmethod
    def fit_knee(cls, rounds: Sequence[Tuple[int, float]], min_points: int = 12, min_each_side: int = 3) -> Optional["CostModel"]:
        """formhp-layerpf-fit-1106 (item 13b: ``threshold_rows=6140`` in every line of the 06.11. boots was the formb227 constant, never fitted): the model
        wall(T) = fixed + per_row x max(T, T*) -- compute-bound above the knee T*, the stream-bound flat part below it -- fitted to this boot's own prefill
        rounds ``[(rows, wall_ms)]`` over ALL sizes (no regime classification): for every candidate knee b (the distinct round sizes) the line
        (fixed, per_row) is closed-form linear least squares, the b with the least squared error wins. Needs ``min_points`` rounds, at least
        ``min_each_side`` strictly below and at least that many at or above the winner (else the knee is not inside the measured range) and a positive
        slope; None otherwise (the caller keeps the constants)."""
        pts = [(int(r), float(w)) for r, w in rounds if r > 0 and w > 0]
        if len(pts) < int(min_points):
            return None
        xs = sorted({r for r, _ in pts})
        if len(xs) < 2 * int(min_each_side):
            return None
        best: Optional[Tuple[float, float, float, float]] = None   # (sse, b, per_row, fixed)
        n = len(pts)
        cands: List[float] = []
        for lo, hi in zip(xs, xs[1:]):
            cands.extend(lo + (hi - lo) * i / 8.0 for i in range(8))   # the knee lies between two measured sizes as often as on one
        cands.append(float(xs[-1]))
        for b in cands:
            u = [float(max(r, b)) for r, _ in pts]
            mu, mw = sum(u) / n, sum(w for _, w in pts) / n
            suu = sum((x - mu) ** 2 for x in u)
            if suu <= 0:
                continue
            a_ = sum((x - mu) * (w - mw) for x, (_, w) in zip(u, pts)) / suu
            if a_ <= 0:
                continue
            f_ = mw - a_ * mu
            sse = sum((f_ + a_ * x - w) ** 2 for x, (_, w) in zip(u, pts))
            if best is None or sse < best[0]:
                best = (sse, float(b), a_, f_)
        if best is None:
            return None
        _sse, b, a_, f_ = best
        below = sum(1 for r, _ in pts if r < b)
        above = sum(1 for r, _ in pts if r >= b)
        if below < int(min_each_side) or above < int(min_each_side):
            return None
        return cls(per_row_ms=a_, fixed_ms=max(f_, 0.0), knee_rows=b)


# ---------------------------------------------------------------------------------------------------------------------------------------
# formhp-pf2-1107 PF2a: the prefill as a micro-batch pipeline WITHOUT a VRAM lease (design, "PF2")
# ---------------------------------------------------------------------------------------------------------------------------------------
#: the fixed room a pipelined prefill takes from the host expert slots (the lease is capped to it); 230v5k: the lease took 11959 MiB and with it
#: 23 -> ~100 slots / layer back plus a 12.8 GiB cold stream, a 389 ms refill and a ~2 min cold decode afterwards
PIPE_GIVE_MIB_DEFAULT = 2048
#: the price of a LEASE per prompt (A3 review: derived from the PLANNED lease, not the constants of one boot). The ratios per GiB of lease are the
#: 230v5k 5-card boot's (a lease of 11959 MiB = 11.68 GiB: a 12.8 GiB cold stream = 1.096 GiB per GiB, a 389 ms refill, a 150 ms regrow debt and, with a
#: decode live, a ~4 s cold decode), scaled by the lease the room WOULD take now (want - held) and the uplink this boot measured (``CostModel.uplink_gbps``).
#: Named "design-guess" in the line until a boot measured them; a form whose lease is small (the 3-card form) prices it small and stays on the lease.
LEASE_REF_GIB = 11959.0 / 1024.0
LEASE_STREAM_GIB_PER_GIB = 12.8 / LEASE_REF_GIB
LEASE_REFILL_MS_PER_GIB = 389.0 / LEASE_REF_GIB
LEASE_REGROW_MS_PER_GIB = 150.0 / LEASE_REF_GIB
LEASE_COLD_DECODE_MS_PER_GIB = 4000.0 / LEASE_REF_GIB
#: kept for callers/tests that price a lease without a planned size: the 230v5k lease itself
DEFAULT_LEASE_STREAM_GIB = 12.8
DEFAULT_LEASE_REFILL_MS = 389.0
DEFAULT_LEASE_REGROW_MS = 150.0
DEFAULT_LEASE_COLD_DECODE_MS = 4000.0
#: A2 review: a pipeline window is at least ``stream_all_min`` rows (the wavefront refuses a smaller one, ``split_refusal`` routed_window), and from
#: ``stream_all_min`` on the pass is a STREAM-ALL pass: every CPU-tier expert of the layer streams to the 5090 once per window (hidden behind the
#: compute above T*, but streamed). The price keeps the stream floor (``CostModel.wall_ms``) and the line names the bytes.
PIPE_MIN_GAIN = 0.05


def gain_needed(model: "CostModel", guess: float) -> float:
    """qwen-uebertrag-1223 (no minimum gain of our own, a measured one counts however small): 0 on a model fitted to this boot's rounds, ``guess`` -- how far the constants of another
    boot may be off -- before that. ``FLLIPER_FORMHP_LAYERPF_ANY_GAIN=0``: ``guess`` always, as before."""
    fitted = getattr(model, "knee_rows", None) is not None
    return 0.0 if fitted and _any_gain_on() else float(guess)


def _any_gain_on() -> bool:
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_LAYERPF_ANY_GAIN.get())
    except Exception:  # noqa: BLE001 -- bare unit context: the variable itself
        return str(os.environ.get("FLLIPER_FORMHP_LAYERPF_ANY_GAIN", "1") or "1").strip().lower() not in ("0", "false", "off", "no")


STREAM_MIN_DEFAULT = 6144


def pf2_enabled() -> bool:
    """``FLLIPER_FORMHP_PF2`` (environ.py, default ON, new feature): the prefill pipeline without a lease."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_PF2.get())
    except Exception:  # noqa: BLE001 -- bare unit context: the variable itself
        raw = str(os.environ.get("FLLIPER_FORMHP_PF2", "") or "").strip().lower()
        return not raw or raw not in ("0", "false", "off", "no")


def pf2_give_mib() -> int:
    try:
        from flliper.srt.environ import envs

        return max(0, int(envs.FLLIPER_FORMHP_PF2_GIVE_MIB.get()))
    except Exception:  # noqa: BLE001
        try:
            return max(0, int(os.environ.get("FLLIPER_FORMHP_PF2_GIVE_MIB", "") or PIPE_GIVE_MIB_DEFAULT))
        except ValueError:
            return PIPE_GIVE_MIB_DEFAULT


def pf2_give_max_mib() -> int:
    """``FLLIPER_FORMHP_PF2_GIVE_MAX_MIB`` (default 2560): the ceiling the fixed room may grow to for a window that did not fit the first give."""
    try:
        from flliper.srt.environ import envs

        return max(pf2_give_mib(), int(envs.FLLIPER_FORMHP_PF2_GIVE_MAX_MIB.get()))
    except Exception:  # noqa: BLE001
        try:
            return max(pf2_give_mib(), int(os.environ.get("FLLIPER_FORMHP_PF2_GIVE_MAX_MIB", "") or 2560))
        except ValueError:
            return max(pf2_give_mib(), 2560)


def regrown_give_mib(cap_mib: int, short_mib: float, *, step_mib: int = 128, margin_mib: int = 64) -> Optional[int]:
    """The fixed room sized by the window's own price: the first give plus what the smallest window was short (LAYERPF ``short_mib``) and a margin,
    rounded up to ``step_mib``; None when it would pass the ceiling (then the lease as before) or nothing was short."""
    if not short_mib or float(short_mib) <= 0.0:
        return None
    want = int(cap_mib) + int(float(short_mib)) + 1 + int(margin_mib)
    want = -(-want // int(step_mib)) * int(step_mib)
    return want if want <= pf2_give_max_mib() and want > int(cap_mib) else None


def lease_price_ms(model: Optional["CostModel"] = None, *, decode_live: bool = False, lease_bytes: Optional[int] = None) -> float:
    """What a lease costs one prompt beyond its own chunks: the cold stream the lease causes (its bytes over the MEASURED uplink), the refill after the
    hand-back, the regrow debt and, with a decode live, the cold decode that follows. ``lease_bytes`` = what the room would take (want - held,
    A3); None = the 230v5k lease (the old constants)."""
    m = model or CostModel()
    gib = LEASE_REF_GIB if lease_bytes is None else max(0.0, float(lease_bytes) / GIB)
    stream = gib * LEASE_STREAM_GIB_PER_GIB * GIB / (m.uplink_gbps * 1e9) * 1e3
    return stream + gib * (LEASE_REFILL_MS_PER_GIB + LEASE_REGROW_MS_PER_GIB + (LEASE_COLD_DECODE_MS_PER_GIB if decode_live else 0.0))


def pipeline_prompt_ms(model: "CostModel", prompt_rows: int, window_rows: int) -> float:
    """Prompt cost of the pipeline: windows of ``window_rows`` (>= stream_all_min), each ``CostModel.wall_ms`` = fixed + max(compute, stream): the
    windows are stream-all passes, the stream floor stays (A2)."""
    return model.prompt_ms(int(prompt_rows), max(1, int(window_rows)))


def pf1_gate() -> Optional[str]:
    """A1 review: PF2a without PF1 is a regression (the host thread binds on the V100 flag: 4k chunks cost 0.28 instead of 0.23 ms/row). A reason
    when the V100 route's flag does not ride the C++ put ring: the ring switch is off, or host-synchronous fallback flags happened since the last
    look (``formhp_v100_host.PF1_STATS``), or every flag so far was a fallback. None = no V100 route (the 3-card form) or the ring carries it."""
    try:
        from flliper.srt.environ import envs
        from flliper.srt.layers.moe import formhp_v100_host as vh

        st = vh.PF1_STATS
        if int(st.get("routes", 0)) <= 0:
            return None
        if not bool(envs.FLLIPER_FORMHP_PF1_RING.get()):
            return "pf1_ring_off"
        fb, ring = int(st.get("fallback_flags", 0)), int(st.get("ring_flags", 0))
        delta, _PF1_SEEN["fallback_flags"] = fb - int(_PF1_SEEN["fallback_flags"]), fb
        if delta > 0:
            return "pf1_ring_fallback"
        if fb > 0 and ring == 0:
            return "pf1_ring_never_carried"
    except Exception:  # noqa: BLE001 -- no V100 module (unit context): nothing to gate on
        return None
    return None


_PF1_SEEN: Dict[str, int] = {"fallback_flags": 0}


@dataclasses.dataclass
class PipelineVerdict:
    use: bool
    reason: str
    give_mib: int = 0
    lease_ms: float = 0.0     # the prompt with the lease (chunks at the leased width + the lease price)
    pipe_ms: float = 0.0      # the prompt as a pipeline (stream floor included)
    gain: float = 0.0
    rows_nolease: int = 0
    rows_lease: int = 0
    price_ms: float = 0.0
    window_rows: int = 0      # the pipeline's window (>= stream_all_min)
    windows: int = 0
    stream_gib: float = 0.0   # CPU-tier bytes the pipeline's stream-all windows move to the 5090 over the whole prompt (estimate)
    lease_gib: float = 0.0    # the lease the room would take (want - held), 0 = unknown (constants)

    def line(self, rest: int = 0) -> str:
        return (f"FORMHP-PF2 plan use={int(self.use)} reason={self.reason} rest_rows={int(rest)} rows_without_lease={self.rows_nolease} "
                f"rows_with_lease={self.rows_lease} give_mib={self.give_mib} lease_ms={self.lease_ms:.0f} (price {self.price_ms:.0f} for a "
                f"{self.lease_gib:.1f} GiB lease) pipe_ms={self.pipe_ms:.0f} (windows {self.windows}x{self.window_rows} rows, STREAM-ALL: "
                f"~{self.stream_gib:.1f} GiB of CPU-tier experts streamed to the 5090, in the price) gain_pct={100.0 * self.gain:.0f} "
                "(design-guess lease ratios until the first boot measured them; FLLIPER_FORMHP_PF2=0 = the lease as before)")


def pipeline_decide(rest_rows: int, rows_nolease: int, rows_lease: int, *, window_cap: int, decode_live: bool = False,
                    model: Optional[CostModel] = None, lease_bytes: Optional[int] = None, stream_min: Optional[int] = None,
                    stream_gib_window: Optional[float] = None) -> PipelineVerdict:
    """PF2a (1)+(2): is the prompt prefilled as a pipeline of micro-batches within a FIXED room (``pf2_give_mib``), or does it lease VRAM as
    before? Asked BEFORE the lease (``rows_nolease`` = the width the card fits without it). The lease is priced from the lease the room would take
    (``lease_bytes``), the pipeline from its stream-all windows (``stream_min`` rows at least; ``stream_gib_window`` = the CPU-tier bytes one window
    streams, else the model's ``cold_gib``) -- the pipeline streams (A2). It runs only with PF1 carrying the V100 flag (:func:`pf1_gate`, A1)."""
    m = model or learned_model() or CostModel()
    ts = m.threshold_rows()
    v = PipelineVerdict(False, "off", rows_nolease=int(rows_nolease), rows_lease=int(rows_lease), give_mib=pf2_give_mib())
    if not (pf2_enabled() and enabled()):
        return v
    if int(_LEARN["trip"]) > 0:
        v.reason = "tripped"
        return v
    if v.give_mib <= 0:
        v.reason = "no_fixed_room"
        return v
    if int(rows_nolease) >= ts:
        v.reason = "fits_without_lease"
        return v
    sm = int(stream_min) if stream_min else STREAM_MIN_DEFAULT
    w = max(2 * PIPE_CHUNK_ROWS, sm, ts)
    if int(rest_rows) < max(ts, 2 * PIPE_CHUNK_ROWS, sm):
        v.reason = "prompt_below_threshold"
        return v
    if int(window_cap) < max(sm, ts):
        v.reason = "window_cap_below_stream_min"   # the wavefront refuses a window below stream_all_min (routed_window)
        return v
    why = pf1_gate()
    if why is not None:
        v.reason = why
        return v
    w = min(w, int(window_cap), int(rest_rows))
    w_lease = max(int(rows_lease), int(rows_nolease), 1)
    v.lease_gib = 0.0 if lease_bytes is None else float(lease_bytes) / GIB
    v.price_ms = lease_price_ms(m, decode_live=decode_live, lease_bytes=lease_bytes)
    v.lease_ms = m.prompt_ms(int(rest_rows), w_lease) + v.price_ms
    v.pipe_ms = pipeline_prompt_ms(m, int(rest_rows), w)
    v.window_rows, v.windows = int(w), -(-int(rest_rows) // int(w))
    v.stream_gib = v.windows * float(m.cold_gib if stream_gib_window is None else stream_gib_window)
    v.gain = 1.0 - v.pipe_ms / max(1e-9, v.lease_ms)
    if v.gain <= gain_needed(m, PIPE_MIN_GAIN):
        v.reason = "gain_below_min"
        return v
    v.use, v.reason = True, "pipeline_beats_lease"
    return v


#: rows of one micro-batch of the pipeline (plan: chunk 4096, 3-4 micro-batches in the wavefront = LAYERPF K <= max_k)
PIPE_CHUNK_ROWS = 4096


@dataclasses.dataclass
class LayerPfPlan:
    use: bool
    reason: str
    window_rows: int = 0     # the virtual window (rows of all ranges)
    ranges: int = 1
    range_rows: int = 0
    peak_mib: float = 0.0    # persistent of all ranges + transient of the largest
    chunk_rows: int = 0      # what the chunk path would run
    gain: float = 0.0        # predicted prompt-time saving, 0..1
    threshold_rows: int = 0
    need_mib: float = 0.0    # no_window_fits: the price of the SMALLEST window the rule allows (formhp-layerpf-boot-1102, diagnostic)
    short_mib: float = 0.0   # no_window_fits: that price less the budget -- the room a lend would have to find
    model_src: str = "constants"   # formhp-layerpf-fit-1106: where the knee T* came from (fit = this boot's rounds)

    def line(self, prompt_rows: int = 0) -> str:
        return (f"{MARK} plan use={int(self.use)} reason={self.reason} prompt_rows={int(prompt_rows)} chunk_rows={self.chunk_rows} "
                f"window_rows={self.window_rows} ranges={self.ranges} range_rows={self.range_rows} peak_mib={self.peak_mib:.0f} "
                f"threshold_rows={self.threshold_rows}({self.model_src}) gain_pct={100.0 * self.gain:.0f}"
                + (f" need_mib={self.need_mib:.0f} short_mib={self.short_mib:.0f}" if self.need_mib > 0 else "")
                + f" (virtual window of K ranges, priced persistent x all + "
                f"transient x the largest range; FLLIPER_FORMHP_LAYER_PREFILL=0 = the chunk path)")


def peak_mib(rows: int, ranges: int, persist_mib_per_row: float = DEFAULT_PERSIST_MIB_PER_ROW,
             transient_mib_per_row: float = DEFAULT_TRANSIENT_MIB_PER_ROW) -> float:
    """The wavefront's peak above the allocations: every range's layer-boundary activations are live, one range's transients at a time
    (coroutines: one runs, the others wait at the MoE window)."""
    k = max(1, int(ranges))
    largest = -(-int(rows) // k)
    return persist_mib_per_row * int(rows) + transient_mib_per_row * largest


def plan(prompt_rows: int, chunk_rows: int, avail_mib: float, *, cap_rows: int = 16384, sub_rows: int = 64, max_ranges: int = 4,
         min_range_rows: int = 1024, model: Optional[CostModel] = None, persist_mib_per_row: float = DEFAULT_PERSIST_MIB_PER_ROW,
         transient_mib_per_row: float = DEFAULT_TRANSIENT_MIB_PER_ROW, fixed_mib: float = 0.0) -> LayerPfPlan:
    """Decide whether ``prompt_rows`` (the rows still to prefill) run as a virtual window instead of ``chunk_rows`` chunks.

    Use it when (1) the chunk the card can price today (``chunk_rows``) is below T* (the stream is exposed), (2) the prompt has at least T*
    rows left, and (3) a window of K <= ``max_ranges`` ranges of >= ``min_range_rows`` rows (a multiple of ``sub_rows``) fits ``avail_mib``
    at the wavefront price and gains more than :func:`gain_needed` of the prompt's predicted time. The window never exceeds ``cap_rows`` (the scheduler's
    chunk cap: the decode neighbours' fairness)."""
    m = model or CostModel()
    ts = m.threshold_rows()
    base = LayerPfPlan(False, "off", chunk_rows=int(chunk_rows), threshold_rows=ts)
    if not enabled():
        return base
    if prompt_rows <= 0 or chunk_rows <= 0:
        base.reason = "no_rows"
        return base
    if chunk_rows >= ts:
        base.reason = "chunk_hides_stream"
        return base
    if prompt_rows < ts:
        base.reason = "prompt_below_threshold"
        return base
    sub = max(1, int(sub_rows))
    best: Optional[LayerPfPlan] = None
    for k in range(2, max(2, int(max_ranges)) + 1):
        # the largest window of k ranges that fits: peak(T, k) <= avail - fixed
        room = float(avail_mib) - float(fixed_mib)
        if room <= 0:
            break
        # persist*T + transient*ceil(T/k) <= room  ->  T <= room / (persist + transient / k)
        t_fit = int(room / (persist_mib_per_row + transient_mib_per_row / k))
        t = min(t_fit, int(cap_rows), int(prompt_rows))
        r = (t // k) // sub * sub
        if r < int(min_range_rows):
            continue
        t = r * k
        if t <= chunk_rows:
            continue
        old = m.prompt_ms(prompt_rows, chunk_rows)
        new = m.prompt_ms(prompt_rows, t)
        gain = 1.0 - new / old if old > 0 else 0.0
        cand = LayerPfPlan(True, "virtual_window", window_rows=t, ranges=k, range_rows=r,
                           peak_mib=peak_mib(t, k, persist_mib_per_row, transient_mib_per_row), chunk_rows=int(chunk_rows),
                           gain=gain, threshold_rows=ts)
        if best is None or cand.gain > best.gain:
            best = cand
    if best is None:
        base.reason = "no_window_fits"
        return base
    if best.gain <= gain_needed(m, MIN_GAIN):
        base.reason = "gain_below_min"
        base.gain = best.gain
        return base
    return best


def selftest_order(run_chunk_first, run_layer_first, *args: Any) -> Tuple[bool, str]:
    """The boot self-test shape: the same prompt through the chunk order and the layer order of a model; bit equal outputs. The callables
    return a tensor (logits); the model integration passes its short-prompt forwards (stage B)."""
    import torch

    a, b = run_chunk_first(*args), run_layer_first(*args)
    ok = bool(torch.equal(a, b))
    return ok, ("bit-equal" if ok else f"max abs diff {float((a.float() - b.float()).abs().max()):.3g}")


def log_selftest(ok: bool, why: str) -> str:
    line = f"{MARK} selftest {'ok' if ok else 'FAILED'}: layer order == chunk order ({why})"
    (logger.info if ok else logger.error)(line)
    return line


# =====================================================================================================================
# STAGE B (formhp-layerpf2-1031): the ChunkFit price "persistent + the largest range" and the virtual window under decode load
# =====================================================================================================================
# The price of a pass is measured as a LINEAR line in rows (ChunkFit.sample = (rows, peak) of a pass that ran as a wavefront of K_run ranges):
# fixed + b' x rows. What really scales with the chunk is, per row, the layer-boundary activations of EVERY range (persistent) and, per row of
# the LARGEST range, the transients of the one range that runs (coroutines: one runs, the others wait at the MoE window; the pass pool reuses
# a finished layer's blocks). So
#
#     price(T, K) = fixed + persist x T + trans_per_row x R_max(T, K) + margin,   trans_per_row = (need(rs) - fixed - persist x rs) / R_ref
#
# with the sample's own largest range R_ref and the range partition of THIS module's :func:`largest_range_rows` (the wavefront's: whole
# sub-chunks, K forced for the pass). It credits only what the measured sample supports -- a window with a LARGER largest range than the
# sample's never gets a credit -- and every virtual pass is measured against its prediction (``learn``): the overshoot becomes ``margin_bytes``
# (monotone, never lowered in a boot), and an overshoot into the near-OOM line trips the windows for ``TRIP_PASSES`` passes. The pass is kept
# out of ChunkFit's sample / floor / demand hull (its per-row peak is lower by construction: it would under-price every ordinary chunk).
# Plan target, not a runtime gate: nothing here refuses a prefill, the chunk stays what fits when no window is justified.
PERSIST_MIB_PER_ROW = 0.06   # hidden + 4 HC streams (20.5 KB) held by every range + the final cat's copy + PLE state, bf16, ~2x counted
MARGIN_START_FRAC = 0.10     # standing safety on the transient part (the measured overshoot is added to it, never replaces it)
TRIP_PASSES = 32
MAX_K_DEFAULT = 4

#: the last extend pass as it RAN (set by the model forward): rows, ranges, largest range rows
_PASS: Dict[str, int] = {"rows": 0, "k": 1, "rmax": 0, "id": 0}
#: the window the scheduler decided for the next pass (rows, K): the wavefront's range rule honours it for exactly that many rows
_FORCED: Dict[str, int] = {"rows": 0, "k": 0}
_LEARN: Dict[str, Any] = {"margin_bytes": 0, "trip": 0, "windows": 0, "worst_ratio": 0.0, "fallbacks": 0, "idle": 0, "over_floor": 0}


def note_pass(rows: int, k: int, rmax: int) -> None:
    """The model forward reports an extend pass: ``k`` ranges (1 = sequential), ``rmax`` rows of its largest range."""
    _PASS.update(rows=int(rows), k=max(1, int(k)), rmax=max(1, int(rmax)), id=_PASS["id"] + 1)


def last_pass() -> Dict[str, int]:
    return dict(_PASS)


def force(rows: int, k: int) -> None:
    _FORCED.update(rows=int(rows), k=int(k))


def clear_force() -> None:
    _FORCED.update(rows=0, k=0)


def forced_k_for(rows: int) -> int:
    """K the wavefront must cut a pass of ``rows`` rows into (0 = its own rule)."""
    return int(_FORCED["k"]) if int(_FORCED["rows"]) == int(rows) and int(_FORCED["k"]) >= 2 else 0


def learn_state() -> Dict[str, Any]:
    return dict(_LEARN)


def reset_for_tests() -> None:
    _PASS.update(rows=0, k=1, rmax=0, id=0)
    _BOOT.update(planned=0, age=0, t=0.0, released=0, expired=0)
    clear_force()
    _LEARN.update(margin_bytes=0, trip=0, windows=0, worst_ratio=0.0, fallbacks=0, idle=0, over_floor=0)
    try:   # (397) the wavefront's own memory (what it last refused, whether it ever ran) is the planner's precondition: reset with it
        from flliper.srt import formhp_pf_overlap as _pfo

        _pfo.wave_reset()
    except Exception:  # noqa: BLE001
        pass


def max_k() -> int:
    try:
        from flliper.srt.environ import envs

        return max(2, int(envs.FLLIPER_FORMHP_LAYER_PREFILL_MAX_K.get()))
    except Exception:  # noqa: BLE001
        return MAX_K_DEFAULT


def largest_range_rows(rows: int, k: int, sub_rows: int, depth: int = 2) -> int:
    """Rows of the largest range of a ``rows``-row pass cut into ``k`` ranges the way ``formhp_pf_overlap.range_chunks`` cuts a forced K
    (whole ``sub_rows`` sub-chunks; K = 2 by range A's rule, K >= 3 evenly with the remainder to the last ranges)."""
    n = -(-int(rows) // int(sub_rows))
    k = min(int(k), n)
    if k < 2:
        return int(rows)
    if k == 2:
        from flliper.srt.formhp_pf_overlap import a_chunks

        a = a_chunks(n, depth, int(rows), int(sub_rows)) * int(sub_rows)
        return max(a, int(rows) - a)               # (nemochonk-1223: the rows themselves -- a last sub-chunk of 128 rows is no whole one)
    else:
        base, rem = divmod(n, k)
        sizes = [base + (1 if i >= k - rem else 0) for i in range(k)]
    return min(int(rows), max(sizes) * int(sub_rows))


def ranged_price_bytes(rows: int, k: int, *, need: Any, rs: int, rmax_ref: int, fixed: int, sub_rows: int, depth: int = 2,
                       persist_bytes_per_row: Optional[float] = None, margin_bytes: Optional[int] = None,
                       transient_mult: float = 1.0) -> int:
    """The price formula above. ``need(r)`` = ChunkFit's own price of r rows (bytes), ``rs`` / ``rmax_ref`` the sample's rows and largest
    range. Never below fixed + persist x rows (the part no range count removes)."""
    pers = float(PERSIST_MIB_PER_ROW * MIB if persist_bytes_per_row is None else persist_bytes_per_row)
    transient_ref = max(0.0, float(need(int(rs))) - float(fixed) - pers * int(rs))
    trans_row = transient_ref / max(1, int(rmax_ref))
    rmax = largest_range_rows(int(rows), int(k), int(sub_rows), int(depth))
    mb = int(_LEARN["margin_bytes"] if margin_bytes is None else margin_bytes)
    frac = 1.0 + MARGIN_START_FRAC   # a standing 10 % on the transient part, the learned margin comes on top
    return int(float(fixed) + pers * int(rows) + trans_row * rmax * frac * float(transient_mult)) + mb


#: formhp-layerpf-fit-1106: this boot's prefill rounds (rows, wall ms), the last ``ROUNDS_PER_BUCKET`` of every power-of-two size class -- the small
#: agent passes (hundreds a minute) must not push the few wide rounds that show the knee out of a plain "last N" window
_ROUNDS: Dict[int, List[Tuple[int, float]]] = {}
ROUNDS_PER_BUCKET = 8
_FIT: Dict[str, Any] = {"model": None, "n": 0, "said": -1}


def fit_enabled() -> bool:
    """``FLLIPER_FORMHP_LAYERPF_FIT`` (default on; 0 = the formb227 constants)."""
    from flliper.srt.environ import envs

    if str(os.environ.get("FLLIPER_FORMHP_LAYERPF_FIT", "") or "").strip().lower() == "off":
        return False   # the old spelling: EnvBool does not parse "off"
    return bool(envs.FLLIPER_FORMHP_LAYERPF_FIT.get())


def note_round(tokens: int, wall_ms: float) -> None:
    """One prefill round (FORMHP-PREFILLCLOCK's tokens / wall) into the per-size-class store; the knee is refitted every 8th round."""
    try:
        t, w = int(tokens), float(wall_ms)
    except (TypeError, ValueError):
        return
    if t <= 0 or w <= 0.0:
        return
    b = _ROUNDS.setdefault(t.bit_length(), [])
    b.append((t, w))
    del b[:-ROUNDS_PER_BUCKET]
    _FIT["n"] = int(_FIT["n"]) + 1
    if int(_FIT["n"]) % 8 == 0:
        _refit()


def _refit() -> None:
    pts = [p for v in _ROUNDS.values() for p in v]
    m = CostModel.fit_knee(pts)
    old = _FIT["model"]
    _FIT["model"] = m
    if m is not None and (old is None or abs(m.threshold_rows() - old.threshold_rows()) >= max(64, 0.1 * old.threshold_rows())) and fit_enabled():
        logger.info("%s FIT knee T*=%d rows (was %s) per_row=%.3f ms/row fixed=%.0f ms from %d rounds in %d size classes (the constants said %d; "
                    "wall = fixed + per_row x max(T, T*), least squares over every candidate knee; FLLIPER_FORMHP_LAYERPF_FIT=0 = the constants)",
                    MARK, m.threshold_rows(), "constants" if old is None else str(old.threshold_rows()), m.per_row_ms, m.fixed_ms, len(pts),
                    len(_ROUNDS), CostModel().threshold_rows())


def learned_model() -> Optional[CostModel]:
    """The fitted model once this boot measured a knee inside its rounds' range; None = plan with the constants."""
    return _FIT["model"] if fit_enabled() else None


def plan_window(first_rem: int, rows_now: int, budget_bytes: int, *, price: Any, cap: int, sub_rows: int, min_rows: int,
                model: Optional[CostModel] = None, kmax: Optional[int] = None) -> LayerPfPlan:
    """The virtual window for a pass the card can price only ``rows_now`` rows for: the largest whole-sub-chunk window T (n >= K sub-chunks, <=
    cap, <= first_rem, >= min_rows = the stream-all threshold) whose ``price(T, K)`` (bytes) fits ``budget_bytes`` for some K in 2..kmax,
    the one with the best predicted prompt gain (CostModel). ``reason`` names every refusal."""
    _src = "constants"
    if model is None:
        model = learned_model()   # formhp-layerpf-fit-1106: this boot's fitted knee (None until measured)
        if model is not None:
            _src = "fit"
    m = model or CostModel()
    ts = m.threshold_rows()
    base = LayerPfPlan(False, "off", chunk_rows=int(rows_now), threshold_rows=ts, model_src=_src)
    if not enabled():
        return base
    if int(_LEARN["trip"]) > 0:
        base.reason = "tripped"
        return base
    if int(rows_now) >= ts:
        base.reason = "chunk_hides_stream"
        return base
    if int(first_rem) < max(ts, int(min_rows)):
        base.reason = "prompt_below_threshold"
        return base
    kmax = int(kmax or max_k())
    top = min(int(cap), int(first_rem)) // int(sub_rows)
    best: Optional[LayerPfPlan] = None
    smallest: Optional[int] = None  # the cheapest price of the smallest window any K may take (diagnostic of a refusal)
    for k in range(2, kmax + 1):
        n_min = max(k, -(-int(min_rows) // int(sub_rows)))
        if n_min <= top:
            try:
                p0 = int(price(n_min * int(sub_rows), k))
                smallest = p0 if smallest is None else min(smallest, p0)
            except Exception:  # noqa: BLE001 -- a diagnostic never refuses
                pass
        lo, hi, fit_n = k, top, 0
        while lo <= hi:
            mid = (lo + hi) // 2
            if price(mid * int(sub_rows), k) <= int(budget_bytes):
                fit_n, lo = mid, mid + 1
            else:
                hi = mid - 1
        t = fit_n * int(sub_rows)
        if fit_n < k or t < int(min_rows) or t <= int(rows_now):
            continue
        r = largest_range_rows(t, k, int(sub_rows))
        gain = 1.0 - m.prompt_ms(int(first_rem), t) / max(1e-9, m.prompt_ms(int(first_rem), int(rows_now)))
        cand = LayerPfPlan(True, "virtual_window", window_rows=t, ranges=k, range_rows=r,
                           peak_mib=price(t, k) / MIB, chunk_rows=int(rows_now), gain=gain, threshold_rows=ts, model_src=_src)
        if best is None or cand.gain > best.gain:
            best = cand
    if best is None:
        base.reason = "no_window_fits"
        if smallest is not None:
            base.need_mib = smallest / MIB
            base.short_mib = max(0.0, (smallest - int(budget_bytes)) / MIB)
        return base
    if best.gain <= gain_needed(m, MIN_GAIN):
        base.reason = "gain_below_min"
        base.gain = best.gain
        return base
    return best


def learn(pred_bytes: int, measured_bytes: int, avail_bytes: int, near_oom_bytes: int, into_line: Optional[bool] = None,
          margin_at_plan: Optional[int] = None) -> str:
    """A virtual pass ran: its measured peak against the price. The overshoot (never lowered in a boot) joins ``margin_bytes`` plus one
    256-MiB step when it ran into the near-OOM line (user OOM strategy: small steps, only as far as needed); that case also trips the
    windows for ``TRIP_PASSES`` passes. Returns the FORMHP-LAYERPF line."""
    over = int(measured_bytes) - int(pred_bytes)
    ratio = float(measured_bytes) / max(1, int(pred_bytes))
    _LEARN["windows"] += 1
    _LEARN["worst_ratio"] = max(float(_LEARN["worst_ratio"]), ratio)
    note = "within the price"
    if over <= 0 and int(_LEARN["margin_bytes"]) > 0 and margin_decay_on():
        # a window measured UNDER its price (margin included): the margin was more than it needed -- one 256 MiB step down (user OOM-reserve step)
        _LEARN["margin_bytes"] = max(0, int(_LEARN["margin_bytes"]) - MARGIN_DECAY_STEP)
        _LEARN["over_floor"] = min(int(_LEARN.get("over_floor", 0)), int(_LEARN["margin_bytes"]))  # only a window within its price lowers the floor
        note = f"within the price -> margin {int(_LEARN['margin_bytes']) / MIB:.0f} MiB (one 256 MiB step down)"
    if over > 0:
        # Review 7: ``pred`` already held the margin in force when the window was planned -- the window needed that margin PLUS what it overshot
        # (margin 1000 in force, over 200: it needed 1200). ``margin_at_plan`` None = the caller does not know it (the old reading, ``over`` alone)
        need = int(over) + (max(0, int(margin_at_plan)) if margin_at_plan is not None else 0)
        _LEARN["margin_bytes"] = max(int(_LEARN["margin_bytes"]), need)
        _LEARN["over_floor"] = int(need)  # Review 5: the idle decay stops at the last measured need
        note = f"over the price by {over / MIB:.0f} MiB -> margin {int(_LEARN['margin_bytes']) / MIB:.0f} MiB"
    # formhp-sidepool-1102 v3 (review 5): ``into_line`` = the caller's CARD test (reserved growth of the pass against the driver-free bytes it
    # started with less the near-OOM line); None = the old comparison of the measured demand with ``avail``
    hit = (int(measured_bytes) > int(avail_bytes) - int(near_oom_bytes)) if into_line is None else bool(into_line)
    if hit:
        _LEARN["margin_bytes"] = int(_LEARN["margin_bytes"]) + 256 * (1 << 20)
        _LEARN["trip"] = TRIP_PASSES
        note += f"; INTO the {near_oom_bytes // (1 << 20)} MiB line (peak {measured_bytes / MIB:.0f} of avail {avail_bytes / MIB:.0f} MiB): windows off for {TRIP_PASSES} passes, margin +256 MiB"
    line = f"{MARK} measured pred={pred_bytes / MIB:.0f} MiB peak={measured_bytes / MIB:.0f} MiB ratio={ratio:.2f} windows={_LEARN['windows']} ({note})"
    (logger.warning if "INTO" in note else logger.info)(line)
    return line


#: formhp-layerpf-seq-1102 v2 (review 3): the learned margin is a plan value that never fell: after one overshoot every window was dead for
#: the boot (230w: 6978 MiB, no window is ever planned again, so ``learn`` never sees a better one). It falls by one 256-MiB step (the
#: OOM-reserve step) per MARGIN_DECAY_PASSES decisions without a trip, and a window measured UNDER its price steps it down at once.
MARGIN_DECAY_PASSES = 64
MARGIN_DECAY_STEP = 256 * (1 << 20)


def margin_decay_on() -> bool:
    """``FLLIPER_FORMHP_LAYERPF_MARGIN_DECAY`` (environ.py, default on); 0 = the margin never falls (the old rule)."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_LAYERPF_MARGIN_DECAY.get())
    except Exception:  # noqa: BLE001 -- bare unit context: the variable itself
        raw = str(os.environ.get("FLLIPER_FORMHP_LAYERPF_MARGIN_DECAY", "") or "").strip().lower()
        return not raw or raw not in ("0", "false", "off", "no")


def pass_done() -> None:
    """One decision passed: a trip counts down; with no trip the learned margin steps down (``MARGIN_DECAY_PASSES`` decisions per step)."""
    if int(_BOOT["planned"]) > int(_LEARN["windows"]):
        _BOOT["age"] = int(_BOOT["age"]) + 1
    if int(_LEARN["trip"]) > 0:
        _LEARN["trip"] -= 1
        return
    if int(_LEARN["margin_bytes"]) > 0 and margin_decay_on():
        _LEARN["idle"] = int(_LEARN.get("idle", 0)) + 1
        if int(_LEARN["idle"]) >= MARGIN_DECAY_PASSES:
            _LEARN["idle"] = 0
            old = int(_LEARN["margin_bytes"])
            _LEARN["margin_bytes"] = max(min(old, int(_LEARN.get("over_floor", 0))), old - MARGIN_DECAY_STEP)  # never below the last overshoot
            if int(_LEARN["margin_bytes"]) != old:
                logger.info("%s margin %d -> %d MiB (one 256 MiB step after %d decisions without a trip, floor = the last measured overshoot "
                            "%d MiB; the next window is priced with it)", MARK, old // (1 << 20), int(_LEARN["margin_bytes"]) // (1 << 20),
                            MARGIN_DECAY_PASSES, int(_LEARN.get("over_floor", 0)) // (1 << 20))


def fallback(why: str) -> str:
    """The wavefront could not take a decided virtual window (named; the windows trip: the boot's wavefront is not what the price assumed)."""
    _LEARN["fallbacks"] += 1
    _LEARN["trip"] = max(int(_LEARN["trip"]), TRIP_PASSES)
    line = f"{MARK} FALLBACK reason={why}: the decided window runs without its ranges; windows off for {TRIP_PASSES} passes"
    logger.error(line)
    return line
