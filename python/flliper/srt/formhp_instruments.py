# SPDX-License-Identifier: Apache-2.0
"""Form-B (FormHP) instruments and gates (spec 6 WP13, spec 3.2, spec 4).

One line per decode round, machine-readable, and the two gates that decide
whether the Form-B bet holds. Following the ONE-LINE shape of
``pdflip/decision_record.py`` so every reader (the monitors, logindex, the
WP13 parser) reads one format instead of fifty log sentences::

    FORMHP-ROUND round=<n> layers=<L> cold_total=<c> cold_max=<m> cold_mean=<f>
        cold_counts=<c0,c1,...,c47> door_wait_p50_ms=<f|-> door_wait_p90_ms=<f|->
        xchg_wait_p50_ms=<f|-> xchg_wait_p90_ms=<f|-> overflow=<k>
        overflow_layers=<i,j,...|-> swap_bytes=<n> verdict=<OK|COLD_KILL|WINDOW_OVERFLOW>

(One physical line; wrapped here for reading.)  G12 of the spec names exactly
this: "`FORMHP-ROUND`, miss histogram" -- ``cold_counts`` IS the histogram,
one entry per MoE layer (UNIQUE cold experts of that layer's T-row window,
so the cold-lookup fraction c is MEASURED, not guessed -- R1 of the spec),
so a cold expert that never arrives shows up as a count and not as a prose
sentence.  ``door_wait_*`` is the host's wait on the CPU door (s6/s7),
``xchg_wait_*`` its wait on the peer partials (WP4 flags); both are p50/p90
over the round's layer samples, ``-`` when nothing was sampled.
``swap_bytes`` is the expert bytes the swap executor (WP12) moved during the
round (0 when no swap ran), the cost side of the adaptive-placement gain.

THE TWO GATES ON THE LINE
-------------------------
* ``verdict=WINDOW_OVERFLOW`` -- spec 3.3 overflow rule: unique cold experts
  on a layer above ``OVERFLOW_COLD_PER_LAYER`` (6) push that layer onto the
  expert-major wave path, and the event must be COUNTED, not absorbed.
* ``verdict=COLD_KILL`` -- spec 3.2 kill criterion: break-even with today
  for C2 is ~4.1 unique cold experts per layer per a T=4 window (c ~ 11 %).
  A round whose mean cold count is above ``COLD_KILL_PER_LAYER`` is a strike
  against the design bet (R1: "the cold-lookup fraction c decides
  everything"); the parser aggregates the strikes over a boot.
COLD_KILL outranks WINDOW_OVERFLOW when both hold: overflow is a per-layer
fallback that costs latency, COLD_KILL says the layout premise is wrong.

THE THIRD GATE IS NUMERICS (spec 4 "Numerics"): decode tiers (host Marlin
W4A16, peers Marlin W4A16, CPU bf16-dequant) must stay within the reduction-
order noise level. The logit-level harness below (KLD / top-1) runs on CPU
tensors -- the same code path a GPU boot feeds its dumps into, testable
without a card; the EXPERT-level tier A/B (same expert via Marlin-W4A16 /
ggml-q8 / native W4A4) lives in ``formhp_tier_numerics.py``. The noise
band is the Basalt reduction-order measurement quoted in the spec
(paired KLD diff -0.00016 +- 0.0012, gdn-split.md); the top-1 agreement
floor is NOT fixed by the spec and is a tunable with a documented default.

The line parser here is the ONE parser (decision_record.py precedent);
``devtools/formhp_log_parse.py`` keeps a stdlib mirror of the key set so it
runs without a flliper import, and the WP13 schema test pins both against
the emitter so they cannot drift.
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch

logger = logging.getLogger(__name__)

__all__ = [
    "FormhpInstrumentsError",
    "FormhpNumericsRefusal",
    "ROUND_PREFIX",
    "ROUND_KEYS",
    "LAYERS_PER_ROUND",
    "COLD_KILL_PER_LAYER",
    "OVERFLOW_COLD_PER_LAYER",
    "KLD_NOISE_CENTER",
    "KLD_NOISE_PM",
    "TOP1_AGREE_MIN",
    "VERDICTS",
    "percentile_nearest",
    "round_verdict",
    "round_line",
    "parse_round_line",
    "FormhpRoundCollector",
    "FormhpTensorDelta",
    "compare_formhp_tensors",
    "kld_from_logits",
    "top1_agreement",
    "within_noise",
    "FormhpABGateResult",
    "tier_ab_gate",
]


class FormhpInstrumentsError(RuntimeError):
    """Base: a Form-B instrument line or gate input is not usable."""


class FormhpNumericsRefusal(FormhpInstrumentsError):
    """A tensor handed to the numerics harness does not meet its contract."""


#: the line prefix a reader greps; the parser anchors on it plus "round=" so
#: prose that merely MENTIONS the line (logindex trap #995) cannot count.
ROUND_PREFIX = "FORMHP-ROUND"

#: 48 MoE layers (Qwen3.8-27B); the exchange seq (WP4) is round*48+layer.
LAYERS_PER_ROUND = 48

#: spec 3.2: break-even with today for C2 is ~4.1 unique cold experts per
#: layer per T=4 window (c ~ 11 %). Above it, Form B is slower than today.
COLD_KILL_PER_LAYER = 4.1

#: spec 3.3 overflow rule: unique cold per layer > 6 -> wave fallback.
OVERFLOW_COLD_PER_LAYER = 6

#: spec 4: Basalt reduction-order noise, paired KLD diff -0.00016 +- 0.0012
#: [pub, gdn-split.md]. A tier-vs-tier KLD inside this band is numerics
#: noise, not a regression.
KLD_NOISE_CENTER = -0.00016
KLD_NOISE_PM = 0.0012

#: NOT fixed by the spec (the spec names the KLD band only). An argmax can
#: flip inside the noise band, so the floor is below 1.0 on purpose; it is
#: a tunable and the gate reports it in its reasons either way.
TOP1_AGREE_MIN = 0.99

VERDICTS = ("OK", "WINDOW_OVERFLOW", "COLD_KILL")

#: fixed key order of the emitted line; the schema test pins emitter,
#: instruments parser and devtools parser against this tuple.
ROUND_KEYS = (
    "round",
    "layers",
    "cold_total",
    "cold_max",
    "cold_mean",
    "cold_counts",
    "door_wait_p50_ms",
    "door_wait_p90_ms",
    "xchg_wait_p50_ms",
    "xchg_wait_p90_ms",
    "overflow",
    "overflow_layers",
    "swap_bytes",
    "verdict",
)

_KV_RE = re.compile(r"(?P<k>[A-Za-z_][A-Za-z0-9_]*)=(?P<v>\S*)")


# ---------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------
def percentile_nearest(values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile (``ceil(q*n)``-th of the sorted values).

    Deliberately not interpolated: an instrument that reports "p90" must be
    a value that ACTUALLY OCCURRED, so a reader can find that round by its
    ``round=`` number. With no samples the caller writes ``-`` instead.
    """
    if not values:
        raise ValueError("percentile_nearest of an empty sample set")
    if not 0.0 < q <= 1.0:
        raise ValueError(f"q must be in (0, 1], got {q}")
    s = sorted(values)
    k = math.ceil(q * len(s)) - 1
    return s[max(k, 0)]


def _fmt_ms(sample: Optional[float]) -> str:
    if sample is None:
        return "-"
    return "%.3f" % sample


def _int_list_or_dash(values: Sequence[int]) -> str:
    return ",".join(str(int(v)) for v in values) if values else "-"


# ---------------------------------------------------------------------------
# the line: verdict, emit, parse
# ---------------------------------------------------------------------------
def round_verdict(
    cold_mean: float,
    overflow_layers: Sequence[int] = (),
) -> str:
    """Per-round verdict flag (derived from the same numbers on the line).

    COLD_KILL outranks WINDOW_OVERFLOW (docstring). This flags a ROUND; the
    design verdict is the aggregate over a boot, which the parser computes
    and prints with its denominators.
    """
    if cold_mean > COLD_KILL_PER_LAYER:
        return "COLD_KILL"
    if len(overflow_layers) > 0:
        return "WINDOW_OVERFLOW"
    return "OK"


def round_line(
    round_no: int,
    cold_counts: Sequence[int],
    door_wait_ms: Sequence[float] = (),
    xchg_wait_ms: Sequence[float] = (),
    overflow_layers: Sequence[int] = (),
    swap_bytes: int = 0,
) -> str:
    """One ``FORMHP-ROUND`` line from one round's raw measurements.

    ``cold_counts`` has one entry per MoE layer (the miss histogram, spec
    G12). ``door_wait_ms``/``xchg_wait_ms`` are the raw per-layer wait
    samples in milliseconds; an empty sample set emits ``-`` (a round where
    nothing ever waited, not a round that was not measured).
    """
    if int(round_no) < 0:
        raise FormhpInstrumentsError(f"round_no {round_no} is negative")
    counts = [int(c) for c in cold_counts]
    if not counts:
        raise FormhpInstrumentsError(
            "cold_counts is empty: a round has at least one MoE layer"
        )
    if any(c < 0 for c in counts):
        raise FormhpInstrumentsError(
            f"cold_counts contains a negative count: {counts}"
        )
    for name, samples in (("door_wait_ms", door_wait_ms), ("xchg_wait_ms", xchg_wait_ms)):
        for v in samples:
            if not math.isfinite(float(v)) or float(v) < 0.0:
                raise FormhpInstrumentsError(
                    f"{name} sample {v!r} is not a finite non-negative ms value"
                )
    if int(swap_bytes) < 0:
        raise FormhpInstrumentsError(f"swap_bytes {swap_bytes} is negative")
    ovf = sorted({int(i) for i in overflow_layers})
    if any(i < 0 or i >= len(counts) for i in ovf):
        raise FormhpInstrumentsError(
            f"overflow layer index outside 0..{len(counts) - 1}: {ovf}"
        )
    cold_mean = sum(counts) / len(counts)
    fields = {
        "round": str(int(round_no)),
        "layers": str(len(counts)),
        "cold_total": str(sum(counts)),
        "cold_max": str(max(counts)),
        "cold_mean": "%.4f" % cold_mean,
        "cold_counts": _int_list_or_dash(counts),
        "door_wait_p50_ms": _fmt_ms(
            percentile_nearest(door_wait_ms, 0.5) if door_wait_ms else None
        ),
        "door_wait_p90_ms": _fmt_ms(
            percentile_nearest(door_wait_ms, 0.9) if door_wait_ms else None
        ),
        "xchg_wait_p50_ms": _fmt_ms(
            percentile_nearest(xchg_wait_ms, 0.5) if xchg_wait_ms else None
        ),
        "xchg_wait_p90_ms": _fmt_ms(
            percentile_nearest(xchg_wait_ms, 0.9) if xchg_wait_ms else None
        ),
        "overflow": str(len(ovf)),
        "overflow_layers": _int_list_or_dash(ovf),
        "swap_bytes": str(int(swap_bytes)),
        "verdict": round_verdict(cold_mean, ovf),
    }
    return ROUND_PREFIX + " " + " ".join(
        "%s=%s" % (k, fields[k]) for k in ROUND_KEYS
    )


def parse_round_line(line: str) -> Optional[Dict[str, object]]:
    """Parse one genuine ``FORMHP-ROUND`` line to a typed dict.

    ``None``: the line does not carry the prefix at all (a prose mention is
    NOT ``None`` -- it reaches the field checks and raises, which is how the
    devtools parser counts it as malformed-with-line-number; the narrow
    ``None`` here is only "no marker on this line").  Raises
    ``FormhpInstrumentsError`` on a marked line that is not well-formed.
    """
    i = line.find(ROUND_PREFIX)
    if i < 0:
        return None
    rest = line[i + len(ROUND_PREFIX):]
    if not rest.startswith(" "):
        # e.g. "FORMHP-ROUNDED" or prose like "the FORMHP-ROUND line"
        raise FormhpInstrumentsError(
            "marker %r is not followed by a field list: %r"
            % (ROUND_PREFIX, line[i:i + 60])
        )
    rest = rest.lstrip(" ")
    if not rest.startswith("round="):
        raise FormhpInstrumentsError(
            "prose mention, not a round line (no round= after the marker): %r"
            % line[i:i + 60]
        )
    fields: Dict[str, str] = {}
    for m in _KV_RE.finditer(rest):
        fields[m["k"]] = m["v"]
    missing = [k for k in ROUND_KEYS if k not in fields]
    if missing:
        raise FormhpInstrumentsError(
            "round line missing %s: %r" % (",".join(missing), line[i:i + 120])
        )
    out: Dict[str, object] = {}
    try:
        out["round"] = int(fields["round"])
        out["layers"] = int(fields["layers"])
        out["cold_total"] = int(fields["cold_total"])
        out["cold_max"] = int(fields["cold_max"])
        out["cold_mean"] = float(fields["cold_mean"])
        counts = [int(x) for x in fields["cold_counts"].split(",")]
        out["cold_counts"] = counts
        for k in (
            "door_wait_p50_ms",
            "door_wait_p90_ms",
            "xchg_wait_p50_ms",
            "xchg_wait_p90_ms",
        ):
            out[k] = None if fields[k] == "-" else float(fields[k])
        out["overflow"] = int(fields["overflow"])
        out["swap_bytes"] = int(fields["swap_bytes"])
        out["overflow_layers"] = (
            [] if fields["overflow_layers"] == "-"
            else [int(x) for x in fields["overflow_layers"].split(",")]
        )
    except ValueError as exc:
        raise FormhpInstrumentsError(
            "round line has a non-numeric field: %s (%r)" % (exc, line[i:i + 120])
        ) from exc
    v = fields["verdict"]
    if v not in VERDICTS:
        raise FormhpInstrumentsError(
            "verdict %r not in %s: %r" % (v, VERDICTS, line[i:i + 120])
        )
    out["verdict"] = v
    if len(counts) != out["layers"]:
        raise FormhpInstrumentsError(
            "cold_counts has %d entries but layers=%d: %r"
            % (len(counts), out["layers"], line[i:i + 120])
        )
    if out["cold_total"] != sum(counts):
        raise FormhpInstrumentsError(
            "cold_total=%d disagrees with sum(cold_counts)=%d: %r"
            % (out["cold_total"], sum(counts), line[i:i + 120])
        )
    if out["swap_bytes"] < 0:
        raise FormhpInstrumentsError(
            "swap_bytes=%d is negative: %r" % (out["swap_bytes"], line[i:i + 120])
        )
    if out["overflow"] != len(out["overflow_layers"]):
        raise FormhpInstrumentsError(
            "overflow=%d disagrees with len(overflow_layers)=%d: %r"
            % (out["overflow"], len(out["overflow_layers"]), line[i:i + 120])
        )
    expected = round_verdict(out["cold_mean"], out["overflow_layers"])  # type: ignore[arg-type]
    if out["verdict"] != expected:
        raise FormhpInstrumentsError(
            "verdict=%s but recomputed verdict is %s: %r"
            % (out["verdict"], expected, line[i:i + 120])
        )
    return out


# ---------------------------------------------------------------------------
# the per-round recorder
# ---------------------------------------------------------------------------
class FormhpRoundCollector:
    """Accumulate one round's per-layer measurements and emit the line.

    The hot path calls :meth:`record_layer` once per MoE layer; nothing here
    allocates per token. :meth:`finish_round` returns the line AND logs it at
    INFO, because the line IS the record -- a boot that loses the return
    value still has it in the log for the parser.
    """

    def __init__(self, layers: int = LAYERS_PER_ROUND) -> None:
        if int(layers) < 1:
            raise FormhpInstrumentsError(f"layers must be >= 1, got {layers}")
        self.layers = int(layers)
        self._round: Optional[int] = None
        self._cold: List[Optional[int]] = [None] * self.layers
        self._door: List[float] = []
        self._xchg: List[float] = []
        self._overflow: List[int] = []
        self._swap_bytes = 0
        self._open = False
        self._prefill = False

    def mark_prefill(self) -> None:
        """formhp-pbmin-1104: the open round is a PREFILL pass (the worker's window wider than the door carries). Its cold lookups are the prefill's
        own expert traffic (230bj round=365 cold_total=7922, door_wait "-", against 471-1123 per decode round between the passes) --
        never a decode round of ``formhp_chunk_fit.note_round_cold``: booked as one while the room was lent, the "lent" class read 916-2474 vs
        "free" 196-487 cold per round, decode_cold_frac clamped at 1.00 and every Paket-S hold went "HOLD BLOCKED ... gap EMA >= break-even"."""
        if self._open:
            self._prefill = True

    def start_round(self, round_no: int) -> None:
        if self._open:
            raise FormhpInstrumentsError(
                f"round {self._round} was never finished before start_round("
                f"{round_no})"
            )
        self._round = int(round_no)
        self._cold = [None] * self.layers
        self._door = []
        self._xchg = []
        self._overflow = []
        self._swap_bytes = 0
        self._prefill = False
        self._open = True

    def record_layer(
        self,
        layer: int,
        cold: int,
        door_wait_ms: Optional[float] = None,
        xchg_wait_ms: Optional[float] = None,
        overflow: bool = False,
    ) -> None:
        if not self._open:
            raise FormhpInstrumentsError(
                "record_layer before start_round: the collector has no open round"
            )
        if not 0 <= int(layer) < self.layers:
            raise FormhpInstrumentsError(
                f"layer {layer} outside 0..{self.layers - 1}"
            )
        if self._cold[layer] is not None:
            raise FormhpInstrumentsError(
                f"layer {layer} recorded twice in round {self._round}"
            )
        if int(cold) < 0:
            raise FormhpInstrumentsError(f"cold {cold} is negative")
        self._cold[layer] = int(cold)
        if door_wait_ms is not None:
            self._door.append(float(door_wait_ms))
        if xchg_wait_ms is not None:
            self._xchg.append(float(xchg_wait_ms))
        if overflow:
            self._overflow.append(int(layer))

    def record_layers(self, colds: Sequence[int], overflow_threshold: Optional[int] = None) -> None:
        """formhp-rundenaufwand-1027: a whole captured round at once (``colds[l]`` = layer ``l``, no wait columns) -- the
        state :meth:`record_layer` reaches for ``l = 0 .. len(colds)-1`` with ``overflow = cold > overflow_threshold``,
        with the same refusals (no open round, a layer out of range or recorded twice, a negative count)."""
        if not self._open:
            raise FormhpInstrumentsError(
                "record_layer before start_round: the collector has no open round"
            )
        vals = [int(c) for c in colds]
        if len(vals) > self.layers:
            raise FormhpInstrumentsError(
                f"layer {self.layers} outside 0..{self.layers - 1}"
            )
        for layer, c in enumerate(vals):
            if self._cold[layer] is not None:
                raise FormhpInstrumentsError(
                    f"layer {layer} recorded twice in round {self._round}"
                )
            if c < 0:
                raise FormhpInstrumentsError(f"cold {c} is negative")
        self._cold[: len(vals)] = vals
        if overflow_threshold is not None:
            thr = int(overflow_threshold)
            self._overflow.extend(l for l, c in enumerate(vals) if c > thr)

    def record_swap_bytes(self, nbytes: int) -> None:
        """Add expert bytes the swap executor moved during the open round."""
        if not self._open:
            raise FormhpInstrumentsError(
                "record_swap_bytes before start_round: no open round"
            )
        if int(nbytes) < 0:
            raise FormhpInstrumentsError(f"swap nbytes {nbytes} is negative")
        self._swap_bytes += int(nbytes)

    def finish_round(self) -> str:
        if not self._open:
            raise FormhpInstrumentsError("finish_round without an open round")
        missing = [i for i, c in enumerate(self._cold) if c is None]
        if missing:
            raise FormhpInstrumentsError(
                "round %s finished with %d unrecorded layers (first few: %s)"
                % (self._round, len(missing), missing[:8])
            )
        line = round_line(
            self._round,  # type: ignore[arg-type]
            [c for c in self._cold if c is not None],
            self._door,
            self._xchg,
            self._overflow,
            self._swap_bytes,
        )
        self._open = False
        logger.info("%s", line)
        try:  # formhp-ackroom-1028: the decode's cold lookups with / without a lent chunk room (a round without door waits)
            from flliper.srt import formhp_chunk_fit as _cf

            _cf.note_round_cold(sum(c for c in self._cold if c is not None),
                                decode=not self._door and not getattr(self, "_prefill", False))  # formhp-pbmin-1104: a prefill pass is no decode round
        except Exception:  # noqa: BLE001 -- an instrument never breaks the round
            pass
        return line


# ---------------------------------------------------------------------------
# tier-numerics A/B harness (CPU tensors)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FormhpTensorDelta:
    """max_abs / max_rel / cosine / worst_index between two tier outputs."""

    count: int
    max_abs: float
    mean_abs: float
    max_rel: float
    worst_index: int
    cosine: float = float("nan")
    rel_l2: float = float("nan")


def _require_cpu_pair(ref: torch.Tensor, test: torch.Tensor, where: str) -> None:
    for name, t in (("ref", ref), ("test", test)):
        if t.device.type != "cpu":
            raise FormhpNumericsRefusal(
                f"{where}: {name} is on device {t.device!r}; this harness is "
                "CPU-tensor-only (spec 6 WP13) -- a GPU boot must dump its "
                "tensors to CPU before the gate runs"
            )
        if t.is_floating_point() or t.is_complex():
            continue
        raise FormhpNumericsRefusal(
            f"{where}: {name} has dtype {t.dtype}; tier outputs are float "
            "(bf16/fp16/fp32) and an integer tensor here is a casting bug"
        )
    if ref.shape != test.shape:
        raise FormhpNumericsRefusal(
            f"{where}: shape mismatch ref={tuple(ref.shape)} test={tuple(test.shape)}"
        )


def compare_formhp_tensors(ref: torch.Tensor, test: torch.Tensor) -> FormhpTensorDelta:
    """Element-wise deviation between two tiers' outputs on CPU tensors.

    ``max_rel`` uses ``|ref|`` floored at 1e-6 so an exact zero in ref does
    not produce an inf; near-zero denominators inflate rel by design -- the
    honest pair is (max_abs, max_rel) read together, and ``worst_index`` is
    the FLAT index of the max-abs element so the caller can point a kernel
    author at the exact element. ``cosine`` and ``rel_l2`` are the
    scale-free pair (NaN when a norm is zero) -- the numbers that stay
    honest when ``max_rel`` is inflated by near-zero reference elements.
    """
    _require_cpu_pair(ref, test, "compare_formhp_tensors")
    a = ref.detach().to(torch.float32)
    b = test.detach().to(torch.float32)
    diff = (a - b).abs()
    if diff.numel() == 0:
        raise FormhpNumericsRefusal("compare_formhp_tensors: empty tensors")
    worst = int(torch.argmax(diff).item())
    rel = diff / a.abs().clamp_min(1e-6)
    a64 = a.to(torch.float64).flatten()
    b64 = b.to(torch.float64).flatten()
    na = float(torch.linalg.vector_norm(a64).item())
    nb = float(torch.linalg.vector_norm(b64).item())
    cosine = float((a64 @ b64).item() / (na * nb)) if na > 0.0 and nb > 0.0 else float("nan")
    rel_l2 = float(torch.linalg.vector_norm(a64 - b64).item() / na) if na > 0.0 else float("nan")
    return FormhpTensorDelta(
        count=int(diff.numel()),
        max_abs=float(diff.max().item()),
        mean_abs=float(diff.mean().item()),
        max_rel=float(rel.max().item()),
        worst_index=worst,
        cosine=cosine,
        rel_l2=rel_l2,
    )


def kld_from_logits(
    ref_logits: torch.Tensor, test_logits: torch.Tensor
) -> Tuple[float, float]:
    """Row-wise KL(ref||test) from two logit dumps. Returns (mean, max).

    2-D (rows, vocab); KLD of the softmaxes, summed over the vocab axis per
    row. This is the statistic the spec's gate is written on ("paired KLD
    diff"), so it is computed here and nowhere else.
    """
    _require_cpu_pair(ref_logits, test_logits, "kld_from_logits")
    if ref_logits.dim() != 2:
        raise FormhpNumericsRefusal(
            f"kld_from_logits: expected (rows, vocab), got {tuple(ref_logits.shape)}"
        )
    log_p = torch.log_softmax(ref_logits.detach().to(torch.float64), dim=-1)
    log_q = torch.log_softmax(test_logits.detach().to(torch.float64), dim=-1)
    p = log_p.exp()
    kld = (p * (log_p - log_q)).sum(dim=-1)
    return float(kld.mean().item()), float(kld.max().item())


def top1_agreement(ref_logits: torch.Tensor, test_logits: torch.Tensor) -> Tuple[int, int]:
    """(agreed, total) top-1 matches between two logit dumps. Rows only."""
    _require_cpu_pair(ref_logits, test_logits, "top1_agreement")
    if ref_logits.dim() != 2:
        raise FormhpNumericsRefusal(
            f"top1_agreement: expected (rows, vocab), got {tuple(ref_logits.shape)}"
        )
    if ref_logits.shape[0] == 0:
        raise FormhpNumericsRefusal("top1_agreement: zero rows")
    agree = ref_logits.argmax(dim=-1) == test_logits.argmax(dim=-1)
    return int(agree.sum().item()), int(agree.numel())


def within_noise(value: float, center: float = KLD_NOISE_CENTER,
                 plus_minus: float = KLD_NOISE_PM) -> bool:
    """``value`` indistinguishable from the reduction-order noise sample?"""
    return abs(value - center) <= plus_minus


@dataclass(frozen=True)
class FormhpABGateResult:
    """Verdict of the tier-numerics A/B gate with every denominator."""

    ok: bool
    mean_kld: float
    max_kld: float
    top1_agreed: int
    top1_total: int
    noise_center: float
    noise_pm: float
    top1_min: float
    reasons: Tuple[str, ...]


def tier_ab_gate(
    ref_logits: torch.Tensor,
    test_logits: torch.Tensor,
    noise_center: float = KLD_NOISE_CENTER,
    noise_pm: float = KLD_NOISE_PM,
    top1_min: float = TOP1_AGREE_MIN,
) -> FormhpABGateResult:
    """A/B gate: all-resident tier vs cold-heavy tier on the same prompts.

    PASS (``ok=True``) requires BOTH: the mean paired KLD inside the Basalt
    noise band (spec 4, fixed constants), AND top-1 agreement at or above
    ``top1_min`` (not spec-fixed; reported in ``reasons`` either way). The
    max KLD is carried unjudged so a reviewer can see the worst row instead
    of taking the mean on faith.
    """
    mean_kld, max_kld = kld_from_logits(ref_logits, test_logits)
    agreed, total = top1_agreement(ref_logits, test_logits)
    rate = agreed / total
    reasons: List[str] = []
    if within_noise(mean_kld, noise_center, noise_pm):
        reasons.append(
            "kld ok: mean %.6f within %.6f +-%.6f" % (mean_kld, noise_center, noise_pm)
        )
    else:
        reasons.append(
            "kld exceed: mean %.6f outside %.6f +-%.6f"
            % (mean_kld, noise_center, noise_pm)
        )
    if rate >= top1_min:
        reasons.append("top1 ok: %d/%d >= %.4f" % (agreed, total, top1_min))
    else:
        reasons.append("top1 low: %d/%d < %.4f" % (agreed, total, top1_min))
    return FormhpABGateResult(
        ok=reasons[0].startswith("kld ok") and reasons[1].startswith("top1 ok"),
        mean_kld=mean_kld,
        max_kld=max_kld,
        top1_agreed=agreed,
        top1_total=total,
        noise_center=noise_center,
        noise_pm=noise_pm,
        top1_min=top1_min,
        reasons=tuple(reasons),
    )
