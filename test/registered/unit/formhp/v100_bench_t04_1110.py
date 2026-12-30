# SPDX-License-Identifier: Apache-2.0
"""v100_bench_t04_1110: V100 micro bench (T0.4) -- pure-logic layer.

What this is: the bench that measures, per V100 card, (a) repack Marlin->sm70
per expert (ingest), (b) repack sm70->Marlin per expert (export), (c) pure H2D
of pinned host RAM -> V100 (and the cheap d2h back-channel), (d) moving one
home between slots on the same card. Real experts of the checkpoint below,
64 HELD + spare=64 free slots, landing ids = the next 64 usable experts of
the same layer. This module holds ONLY the pure-logic layer (stats, clocks,
harness, line builders, reporter, id selection, VRAM need, CLI); the device
code (steps a-d) lives in the same file's later section once S2+ lands.

Exit codes: EXIT_PASS=0 PASS, EXIT_FAIL=1 FAIL (a step or check failed),
EXIT_NOSTART=2 not started (usage, file missing, dry-run problem).
3 (Xid) and 124 (total time exceeded) are wrapper-only codes.

Line formats (what the bench measures):
  measured : "V100-BENCH card=<card> rank=<r> what=<name> batch=<n> ms_per_expert_p50=<x> p90=<x> max=<x> n=<reps> warm_ms=<x>"  (ms_per_expert = span ms / batch; wall/kernel pairs add enqueue_ms_p50=)
  bw line  : "V100-BENCH card=<c> rank=<r> what=h2d_pinned batch=<n> bytes=<total> gbps_p50=<x> p90=<x> min=<x> n=<reps> warm_ms=<x>"
  step line: "V100-BENCH step=<name> card=<card> ok|FAIL <msg>"
  summary  : "V100-BENCH SUMMARY card=<c> rank=<r> bdf=<bdf> result=PASS|FAIL failed=<comma list or -> lines=<n measured lines> rc=<n>"
  last     : "V100-BENCH RESULT PASS|FAIL" then "V100-BENCH EXIT <n>"
Warm-up is ALWAYS separate: the first (warm) rep of every measurement is
reported as warm_ms and is NOT part of p50/p90/max.

Percentile choice: statistics.quantiles(method="inclusive") IS numpy's default
np.percentile (linear interpolation, h = (N-1)*q); verified equal over random
vectors. statistics.quantiles raises for a single data point while numpy
returns it, so stats() handles n<=1 itself. No numpy dependency in the bench.
"""

from __future__ import annotations

import argparse
import contextlib
import math
import os
import statistics
import sys
import time
from typing import Callable, Dict, Iterable, List, NamedTuple, Optional, Sequence

TAG = "V100-BENCH"
EXIT_PASS = 0
EXIT_FAIL = 1
EXIT_NOSTART = 2

# v100a = rank 3 = PCIe x16, v100b = rank 4 = PCIe x4 (BDF per rig layout).
CARDS: Dict[str, dict] = {
    "v100a": dict(rank=3, bdf="0000:14:00.0", link="x16"),
    "v100b": dict(rank=4, bdf="0000:11:00.0", link="x4"),
}

DEFAULT_CKPT = "/models/Qwen3.8-Flash-Next-NVFP4-nvidia"

PAYLOAD_BYTES = 2764992          # one expert payload, H=2560 I=640 (== A.payload_nbytes)
HOME_BYTES = 2764848             # one home = 6 fields x 4 sub-slot rows (move, part d)
MIB = 1048576
DEFAULT_HDR_BYTES = 64           # SC._HDR_BYTES: mailbox header before the payload

DEFAULT_BATCHES = (1, 16, 64)
DEFAULT_REPS: Dict[int, int] = {1: 20, 16: 10, 64: 5}
DEFAULT_TOTAL_S = 900.0
DEFAULT_BIG_MIB = 256
TEMPORARIES_MIB = 160            # check workspace / tables / twin temporaries
MARGIN_NUM, MARGIN_DEN = 25, 100  # margin 25 % on top of the summed need


class BenchError(Exception):
    """Any bench-level failure. exit_code maps the exception to a process rc."""

    exit_code = EXIT_FAIL


class BenchUsage(BenchError):
    """Usage error -> EXIT_NOSTART (2). Checked config, never a measurement."""

    exit_code = EXIT_NOSTART


# ---------------------------------------------------------------- statistics

def stats(vals: Sequence[float]) -> Dict[str, float]:
    """p50/p90/max/min/n over vals with numpy-default percentiles (linear
    interpolation). Empty input -> n=0 and nan everywhere; n=1 -> the value.
    statistics.quantiles(method="inclusive") matches np.percentile exactly;
    it just refuses n=1, hence the short-circuit below."""
    vals = list(vals)
    n = len(vals)
    if n == 0:
        nan = float("nan")
        return dict(p50=nan, p90=nan, max=nan, min=nan, n=0)
    if n == 1:
        v = float(vals[0])
        return dict(p50=v, p90=v, max=v, min=v, n=1)
    qs = statistics.quantiles(vals, n=100, method="inclusive")
    return dict(p50=float(qs[49]), p90=float(qs[89]), max=float(max(vals)),
                min=float(min(vals)), n=n)


def fmt_num(x: float) -> str:
    """"%.4f"; nan prints as bare "nan" (never "NAN" / "-nan" variants)."""
    xf = float(x)
    if math.isnan(xf):
        return "nan"
    return "%.4f" % xf


# ------------------------------------------------------------------- clocks

class Rep(NamedTuple):
    """One run_reps result: warm span separated from the measured spans."""
    warm_ms: float
    ms: List[float]
    enqueue_ms: List[float]


class SyncGuard:
    """Mark the enclosed helper call as sync-capable (unit-test hook only).

    Real device code never touches this; in tests the wrapped helper calls
    fake_sync() and run_reps then fails loudly if the clock forbids syncs."""

    def __enter__(self) -> "SyncGuard":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False


HOST_SYNCS = 0


def fake_sync() -> None:
    """Test hook: record one host sync inside the current span."""
    global HOST_SYNCS
    HOST_SYNCS += 1


class SyncDebugGuard:
    """The REAL no-sync guard (device runs): enter sets the CUDA sync debug
    mode to "error" (torch then raises RuntimeError on any synchronizing
    call inside the span), exit restores the previous mode read through
    torch.cuda.get_sync_debug_mode(). torch is imported lazily here."""

    def __init__(self) -> None:
        self._prev: Optional[int] = None

    def __enter__(self) -> "SyncDebugGuard":
        import torch
        self._prev = torch.cuda.get_sync_debug_mode()
        torch.cuda.set_sync_debug_mode("error")
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        import torch
        torch.cuda.set_sync_debug_mode(self._prev)
        return False


class EventClock:
    """CUDA-event span clock. Pre-creates (warm+reps) pairs of
    torch.cuda.Event(enable_timing=True); begin()/end() record on the given
    stream; collect() does ONE torch.cuda.synchronize(dev) and returns the
    elapsed ms. no_sync=True: fn inside the span must not sync the host."""

    no_sync = True

    def guard(self) -> SyncDebugGuard:
        """Context manager for one measured span (see SyncDebugGuard)."""
        return SyncDebugGuard()

    def __init__(self, dev: int, pairs: int) -> None:
        import torch  # lazy: the pure-logic layer must import without CUDA
        self.dev = dev
        self._pairs = [(torch.cuda.Event(enable_timing=True),
                        torch.cuda.Event(enable_timing=True))
                       for _ in range(pairs)]
        self._i = 0

    def begin(self, stream: object = None) -> None:
        self._pairs[self._i][0].record(stream)

    def end(self, stream: object = None) -> None:
        self._pairs[self._i][1].record(stream)
        self._i += 1

    def collect(self) -> List[float]:
        import torch
        torch.cuda.synchronize(self.dev)
        return [start.elapsed_time(end) for start, end in self._pairs[:self._i]]


class WallClock:
    """perf_counter span clock; the caller synchronizes OUTSIDE the span."""

    no_sync = False

    def __init__(self) -> None:
        self._marks: List[float] = []
        self._t0 = 0.0

    def begin(self, stream: object = None) -> None:
        self._t0 = time.perf_counter()

    def end(self, stream: object = None) -> None:
        self._marks.append((time.perf_counter() - self._t0) * 1000.0)

    def collect(self) -> List[float]:
        return list(self._marks)


class FakeClock:
    """Deterministic spans for unit tests; begin()/end() only count pairs."""

    no_sync = True

    def __init__(self, spans: Iterable[float]) -> None:
        self._spans = [float(s) for s in spans]
        self.pairs_used = 0

    def begin(self, stream: object = None) -> None:
        pass

    def end(self, stream: object = None) -> None:
        self.pairs_used += 1

    def collect(self) -> List[float]:
        return list(self._spans)


def run_reps(clock_factory: Callable[[], object] | object, fn: Callable[[], None],
             reps: int, warm: int = 1, stream: object = None) -> Rep:
    """Call fn() warm+reps times, each between clock.begin()/clock.end();
    host enqueue time (perf_counter around fn(), no sync) is recorded per
    rep. The FIRST span is warm_ms and is NOT in ms; enqueue_ms aligns with
    ms. Each fn() runs inside clock.guard() when the clock offers a guard()
    (EventClock: torch sync debug mode "error" -> a host sync raises
    RuntimeError, converted to BenchError); otherwise nullcontext. Clocks
    without guard() but no_sync=True keep the HOST_SYNCS unit-test hook."""
    if reps < 1:
        raise BenchUsage("run_reps: reps must be >= 1, got %d" % reps)
    clock = clock_factory() if callable(clock_factory) else clock_factory
    total = warm + reps
    check_sync = bool(getattr(clock, "no_sync", False))
    guard_factory = getattr(clock, "guard", None)
    enqueue_ms: List[float] = []
    for i in range(total):
        clock.begin(stream)
        base = HOST_SYNCS
        ctx = guard_factory() if callable(guard_factory) else contextlib.nullcontext()
        with ctx:
            t0 = time.perf_counter()
            try:
                fn()
            except RuntimeError as exc:  # torch sync-debug error inside the span
                raise BenchError("run_reps: host sync inside no-sync span: %s" % exc) from None
            enqueue_ms.append((time.perf_counter() - t0) * 1000.0)
        if check_sync and HOST_SYNCS != base:
            raise BenchError("run_reps: host sync inside no-sync span (rep %d)" % i)
        clock.end(stream)
    spans = clock.collect()
    if len(spans) != total:
        raise BenchError("run_reps: clock collected %d spans, expected %d (warm %d + reps %d)"
                         % (len(spans), total, warm, reps))
    return Rep(warm_ms=float(spans[0]), ms=[float(s) for s in spans[1:]],
               enqueue_ms=enqueue_ms[1:])


# -------------------------------------------------------------------- lines

def line(card: str, what: str, **kv: object) -> str:
    """"V100-BENCH card=<card> rank=<rank> what=<what> k=v ..." with kwargs
    order preserved; floats through fmt_num, ints bare, None omitted."""
    if card not in CARDS:
        raise BenchError("line: unknown card %r (known: %s)" % (card, ",".join(CARDS)))
    parts = [TAG, "card=%s" % card, "rank=%d" % CARDS[card]["rank"], "what=%s" % what]
    for key, val in kv.items():
        if val is None:
            continue
        if isinstance(val, bool):
            parts.append("%s=%s" % (key, "1" if val else "0"))
        elif isinstance(val, float):
            parts.append("%s=%s" % (key, fmt_num(val)))
        else:
            parts.append("%s=%s" % (key, val))
    return " ".join(parts)


def step_line(step: str, card: str, ok: bool, msg: str = "") -> str:
    """"V100-BENCH step=<step> card=<card> ok|FAIL <msg>"; empty msg keeps
    the line free of trailing whitespace."""
    head = "%s step=%s card=%s %s" % (TAG, step, card, "ok" if ok else "FAIL")
    return "%s %s" % (head, msg) if msg else head


def kernel_fields(rep: Rep, batch: int) -> Dict[str, object]:
    """Ordered kv for the ingest/export pairs: ms_per_expert_* divide the
    span by batch; warm_ms and enqueue_ms_p50 are raw span/enqueue ms
    (enqueue is per BATCH, not per expert). enqueue_ms_p50 only when the
    enqueue list is non-empty."""
    st = stats(rep.ms)
    out: Dict[str, object] = {
        "ms_per_expert_p50": st["p50"] / batch,
        "ms_per_expert_p90": st["p90"] / batch,
        "ms_per_expert_max": st["max"] / batch,
        "n": st["n"],
        "warm_ms": rep.warm_ms,
    }
    if rep.enqueue_ms:
        out["enqueue_ms_p50"] = stats(rep.enqueue_ms)["p50"]
    return out


def bw_fields(rep: Rep, nbytes_per_rep: int) -> Dict[str, object]:
    """Ordered kv for h2d/d2h lines. GB/s = bytes/(ms*1e-3)/1e9. The RATE is
    computed per rep FIRST, then percentiles over the per-rep rates: gbps_p50
    / gbps_p90 are percentiles of the rate list, gbps_min is the RATE OF THE
    SLOWEST rep (largest ms). This differs from rate(percentile(ms)) for the
    interpolated quantiles because 1/x is not affine."""
    rates = [nbytes_per_rep / (ms * 1e-3) / 1e9 for ms in rep.ms]
    st = stats(rates)
    return {
        "gbps_p50": st["p50"],
        "gbps_p90": st["p90"],
        "gbps_min": st["min"],
        "n": st["n"],
        "warm_ms": rep.warm_ms,
    }


# ----------------------------------------------------------------- reporter

class Reporter:
    """Collects and IMMEDIATELY prints every bench line (flush=True) through
    an injectable print function; counts measured lines (lines carrying
    what=) and remembers failed step names for the SUMMARY."""

    def __init__(self, card: str, print_fn: Callable[..., None] = print) -> None:
        self.card = card
        self._print = print_fn
        self.lines: List[str] = []
        self.n_measured = 0
        self.failed: List[str] = []

    def emit(self, text: str) -> str:
        self.lines.append(text)
        self._print(text, flush=True)
        return text

    def step(self, name: str, ok: bool, msg: str = "") -> str:
        text = self.emit(step_line(name, self.card, ok, msg))
        if not ok:
            self.failed.append(name)
        return text

    def measured(self, line_text: str) -> str:
        text = self.emit(line_text)
        if "what=" in text:
            self.n_measured += 1
        return text

    def summary(self, card: str) -> str:
        info = CARDS.get(card, {})
        result = "PASS" if not self.failed else "FAIL"
        rc = EXIT_PASS if not self.failed else EXIT_FAIL
        failed = ",".join(self.failed) if self.failed else "-"
        return self.emit("%s SUMMARY card=%s rank=%s bdf=%s result=%s failed=%s lines=%d rc=%d"
                         % (TAG, card, info.get("rank", "?"), info.get("bdf", "?"),
                            result, failed, self.n_measured, rc))

    def final(self, rc: int) -> List[str]:
        verdict = "PASS" if rc == EXIT_PASS else "FAIL"
        return [self.emit("%s RESULT %s" % (TAG, verdict)),
                self.emit("%s EXIT %d" % (TAG, rc))]


# ------------------------------------------------------- id selection / vram

def select_ids(ok_mask: Sequence[bool], n_held: int = 64, n_land: int = 66) -> "tuple[List[int], List[int]]":
    """First n_held ids with ok True, then the next n_land ids. Raises
    BenchError naming the numbers when the mask does not offer enough."""
    ids = [i for i, ok in enumerate(ok_mask) if ok]
    need = n_held + n_land
    if len(ids) < need:
        raise BenchError("select: found %d usable expert ids, need %d (held %d + landing %d)"
                         % (len(ids), need, n_held, n_land))
    return ids[:n_held], ids[n_held:need]


def _ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def vram_need(plan: dict, n_payloads: int = 64, big_mib: int = 256,
              payload: int = PAYLOAD_BYTES) -> Dict[str, int]:
    """VRAM need per the spec: plan["total"] (arena+workspace+prefill+decode
    +tables+graphs+context) plus bench extras -- dev payloads, export outs,
    H2D target = max(n_payloads x payload, big block), temporaries 160 MiB --
    and a 25 % margin (ceil) on top of the sum. need_mib = ceil(need/MiB)."""
    arena = int(plan["arena"])
    workspace = int(plan["workspace"])
    prefill = int(plan["prefill"])
    decode = int(plan["decode"])
    tables = int(plan["tables"])
    graphs = int(plan["graphs"])
    context = int(plan["context"])
    base = int(plan.get("total", arena + workspace + prefill + decode + tables + graphs + context))
    dev_payloads = n_payloads * payload
    export_out = n_payloads * payload
    h2d_target = max(dev_payloads, big_mib * MIB)
    temporaries = TEMPORARIES_MIB * MIB
    total_before = base + dev_payloads + export_out + h2d_target + temporaries
    margin = _ceil_div(total_before * MARGIN_NUM, MARGIN_DEN)
    need_bytes = total_before + margin
    return dict(arena=arena, workspace=workspace, prefill=prefill, decode=decode,
                tables=tables, graphs=graphs, context=context,
                dev_payloads=dev_payloads, export_out=export_out,
                h2d_target=h2d_target, temporaries=temporaries, margin=margin,
                need_bytes=need_bytes, need_mib=_ceil_div(need_bytes, MIB))


def vram_line(card: str, need: Dict[str, int]) -> str:
    """"V100-BENCH step=vram card=<c> need_mib=<n> (arena=.. workspace=..
    prefill=.. decode=.. context=.. dev_payloads=.. export_out=..
    h2d_target=.. temporaries=.. margin=..)" -- the number the wrapper books."""
    inner = " ".join("%s=%d" % (k, need[k]) for k in
                     ("arena", "workspace", "prefill", "decode", "context",
                      "dev_payloads", "export_out", "h2d_target",
                      "temporaries", "margin"))
    return "%s step=vram card=%s need_mib=%d (%s)" % (TAG, card, need["need_mib"], inner)


# --------------------------------------------------------------------- CLI

_ONLY_PARTS = ("a", "b", "c", "d")


def _csv_ints(csv: str, flag: str) -> List[int]:
    out: List[int] = []
    for part in csv.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            out.append(int(part))
        except ValueError:
            raise BenchUsage("%s: not an integer: %r" % (flag, part)) from None
    if not out:
        raise BenchUsage("%s: empty list" % flag)
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="v100_bench_t04_1110",
                                description="V100 micro bench T0.4 (per-card run)")
    p.add_argument("--tree-python", dest="tree_python", default=None,
                   help="tree dir holding the flliper package (lean hull root)")
    p.add_argument("--ckpt", default=DEFAULT_CKPT)
    p.add_argument("--card", default=None, help="v100a | v100b")
    p.add_argument("--bdf", default=None, help="override the card's PCI BDF")
    p.add_argument("--layer", type=int, default=0)
    p.add_argument("--held", type=int, default=64)
    p.add_argument("--spare", type=int, default=64)
    p.add_argument("--batches", default=",".join(str(b) for b in DEFAULT_BATCHES))
    p.add_argument("--reps", default=",".join(str(DEFAULT_REPS[b]) for b in DEFAULT_BATCHES))
    p.add_argument("--big-mib", dest="big_mib", type=int, default=DEFAULT_BIG_MIB,
                   help="big H2D block size in MiB")
    p.add_argument("--only", default=None, help="comma list of a,b,c,d")
    p.add_argument("--with-launch", dest="with_launch", action="store_true",
                   help="keep the real _setup_launch instead of the stub")
    p.add_argument("--dry-run", dest="dry_run", action="store_true")
    p.add_argument("--total-s", dest="total_s", type=float, default=DEFAULT_TOTAL_S)
    p.add_argument("--slab", type=int, default=64)
    return p


def parse(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse and validate. Every usage problem raises BenchUsage (rc 2):
    unknown card, batches/reps length mismatch, batch beyond --spare for the
    ingest part, non-integer list entries, bad --only tokens."""
    ns = build_parser().parse_args(list(argv) if argv is not None else None)
    if ns.card is not None and ns.card not in CARDS:
        raise BenchUsage("--card: unknown card %r (known: %s)"
                         % (ns.card, ",".join(CARDS)))
    ns.batches = _csv_ints(ns.batches, "--batches")
    reps = _csv_ints(ns.reps, "--reps")
    if len(reps) != len(ns.batches):
        raise BenchUsage("--reps/--batches length mismatch: %d reps for %d batches"
                         % (len(reps), len(ns.batches)))
    ns.reps = dict(zip(ns.batches, reps))
    for batch in ns.batches:
        if batch > ns.spare:
            raise BenchUsage("--batches: batch %d exceeds --spare %d (not enough free slots for the ingest part)"
                             % (batch, ns.spare))
    if ns.only is not None:
        toks = [t.strip() for t in ns.only.split(",") if t.strip()]
        bad = [t for t in toks if t not in _ONLY_PARTS]
        if bad or not toks:
            raise BenchUsage("--only: expected tokens from a,b,c,d, got %r" % ns.only)
        ns.only = toks
    if ns.held < 1:
        raise BenchUsage("--held must be >= 1, got %d" % ns.held)
    if ns.spare < 1:
        raise BenchUsage("--spare must be >= 1, got %d" % ns.spare)
    return ns


# ---------------------------------------------------------- tree loading (S2)

BIG_REPS = 10                     # reps of the single big H2D block
SHM_RESERVE_BYTES = 64 * MIB      # headroom the shm_check demands on top
FIXED_SETUP_S = 90.0              # context, 64 experts, tables, prewarm, selftest, twin-check
SLACK_S = 10.0
PER_EXPERT_BASE_S = 0.020         # per expert-copy of parts a+b (warm included)
BW_GBPS_ASSUMED = 2.5e9           # c-direction bytes/s assumed in estimate_runtime_s

# Fallback for the vram step when the tree could not be imported at all --
# the spec's example plan numbers (worktree tree, layer 0, held 64, spare 64).
FALLBACK_PLAN = dict(slots=512, arena=353900544, workspace=78643200, prefill=17971200,
                     decode=1029248, tables=34816, graphs=1310720, context=416284672,
                     total=869174400)


def _default_tree_python() -> str:
    """"<repo>/python" relative to THIS file (worktree layout
    test/registered/unit/formhp/ -> repo/python). BenchUsage when it lacks flliper/."""
    root = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                         "..", "..", "..", "..", "python"))
    if not os.path.isdir(os.path.join(root, "flliper")):
        raise BenchUsage("--tree-python missing and the default %r has no flliper/" % root)
    return root


def load_tree(tree_python: str):
    """The lean hull: v100_rank.py by path (stdlib only), install_guard + stubs,
    then the four formhp modules. Returns SimpleNamespace(rank, X, A, T, SC,
    guard) plus, once set by dry_run, .sel. Raises BenchError if any heavy
    module of rank.HEAVY ended up in sys.modules."""
    import importlib
    import importlib.util
    import types
    rank_py = os.path.join(tree_python, "flliper", "srt", "layers", "moe",
                           "formhp_v100_container", "v100_rank.py")
    spec = importlib.util.spec_from_file_location("v100_rank_bench", rank_py)
    rank = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = rank
    spec.loader.exec_module(rank)
    guard = rank.install_guard()
    sys.path.append(tree_python)
    rank.install_stubs(tree_python)
    X = importlib.import_module("flliper.srt.layers.moe.formhp_v100_experts")
    A = importlib.import_module("flliper.srt.layers.moe.formhp_arena_1cat")
    T = importlib.import_module("flliper.srt.layers.moe.formhp_transport")
    SC = importlib.import_module("flliper.srt.layers.moe.formhp_swap_cascade")
    heavy = [h for h in rank.HEAVY if h in sys.modules]
    if heavy:
        raise BenchError("import: heavy modules loaded despite the guard: %s"
                         % ",".join(heavy))
    return types.SimpleNamespace(rank=rank, X=X, A=A, T=T, SC=SC, guard=guard)


def check_paths(ns) -> List[tuple]:
    """(what, ok, msg) per required path: tree root, the three hull modules,
    ckpt/config.json, ckpt/model.safetensors.index.json."""
    checks: List[tuple] = []

    def ck(what: str, path: str) -> None:
        checks.append((what, os.path.isdir(path) or os.path.isfile(path), path))

    tree = ns.tree_python or _default_tree_python()
    ck("tree", tree)
    moe = os.path.join(tree, "flliper", "srt", "layers", "moe")
    ck("experts", os.path.join(moe, "formhp_v100_experts.py"))
    ck("arena", os.path.join(moe, "formhp_arena_1cat.py"))
    ck("rank", os.path.join(moe, "formhp_v100_container", "v100_rank.py"))
    ck("config", os.path.join(ns.ckpt, "config.json"))
    ck("index", os.path.join(ns.ckpt, "model.safetensors.index.json"))
    return checks


def usable_mask(X, ckpt: str, layer: int) -> List[bool]:
    """Length-512 usability mask from the layer's weight_scale_2 table: True
    iff gate==up bitwise (view(torch.int32), the rule of V100Ingest._exact_layer)
    and finite > 0 for gate/up and down. Pure CPU torch."""
    import torch
    raw = X.load_layer_raw(ckpt, layer, list(range(512)), parts=("weight_scale_2",))
    mask: List[bool] = []
    for e in range(512):
        g = raw[e]["gate_proj"]["weight_scale_2"].reshape(()).to(torch.float32)
        u = raw[e]["up_proj"]["weight_scale_2"].reshape(()).to(torch.float32)
        d = raw[e]["down_proj"]["weight_scale_2"].reshape(()).to(torch.float32)
        same = bool((g.view(torch.int32) == u.view(torch.int32)).all())
        good = same and bool(torch.isfinite(g).all()) and bool(g > 0) \
            and bool(torch.isfinite(d).all()) and bool(d > 0)
        mask.append(good)
    return mask


def build_payload(mods, ckpt: str, layer: int, e: int):
    """(payload uint8 CPU tensor, exact fp32[2]) for one expert through the
    product path; size must match PAYLOAD_BYTES and payload_nbytes, exact
    must be finite >0. BenchError names layer/expert on any mismatch."""
    raw = mods.X.load_layer_raw(ckpt, layer, [e])[e]
    fields, exact = mods.A.checkpoint_to_marlin(raw, where="layer %d expert %d" % (layer, e))
    payload = mods.A.marlin_to_payload(fields, exact, H=2560, I=640)
    sel = getattr(mods, "sel", None)
    nbytes = mods.A.payload_nbytes(sel, ckpt) if sel is not None else PAYLOAD_BYTES
    import torch
    finite = bool(torch.isfinite(exact).all()) and bool((exact > 0).all())
    if payload.numel() != PAYLOAD_BYTES or nbytes != PAYLOAD_BYTES or not finite:
        raise BenchError("payload: layer %d expert %d: bytes=%d nbytes=%d exact_ok=%s"
                         % (layer, e, payload.numel(), nbytes, finite))
    return payload, exact


def shm_check(total_bytes: int) -> tuple:
    """(ok, msg): /dev/shm must hold total_bytes + 64 MiB reserve (statvfs),
    and a tiny shared mapping must work: write a temp file in /dev/shm,
    torch.from_file(shared=True), unlink immediately, verify writable.
    register_host_range is NOT called here (dry-run has no CUDA)."""
    import torch
    try:
        st = os.statvfs("/dev/shm")
        free = st.f_bavail * st.f_bsize
        if free < total_bytes + SHM_RESERVE_BYTES:
            return (False, "/dev/shm free %d < need %d+%d"
                    % (free, total_bytes, SHM_RESERVE_BYTES))
        path = os.path.join("/dev/shm", "v100_bench_t04_%d.bin" % os.getpid())
        try:
            with open(path, "wb") as fh:
                fh.write(b"\0" * (1 << 20))
            t = torch.from_file(path, shared=True, size=1 << 20, dtype=torch.uint8)
        finally:
            os.unlink(path)                          # only OUR exact temp path
        t[0] = 7
        if int(t[0]) != 7:
            return (False, "shared mapping not writable")
        return (True, "free=%d MiB map=ok" % (free // MIB))
    except Exception as exc:  # noqa: BLE001 -- a failing check is a msg, not a crash
        return (False, "%s: %s" % (type(exc).__name__, str(exc)[:160]))


def shm_total_bytes(ns, SC) -> int:
    """Two layouts, max + reserve. Mailbox rows (a1): max(batches) slots of
    SC.slot_stride(PAYLOAD_BYTES). H2D (c): max(batches) x PAYLOAD_BYTES plus
    one big block. SC.slot_stride > PAYLOAD_BYTES, so the mailbox layout is
    usually the max; the big block can win at low batch counts. With SC=None
    (import failed) the stride falls back to payload + header bytes."""
    stride = SC.slot_stride(PAYLOAD_BYTES) if SC is not None else PAYLOAD_BYTES + DEFAULT_HDR_BYTES
    mb = max(ns.batches)
    mailbox = mb * stride
    h2d = mb * PAYLOAD_BYTES + ns.big_mib * MIB
    return max(mailbox, h2d) + SHM_RESERVE_BYTES


def plan_vram(mods, ns, held_ids: Sequence[int]) -> Dict[str, int]:
    """The product vram_plan for this layer/held set (window=lane=post_init=0)
    plus the bench extras via vram_need (n_payloads = max batches)."""
    plan = mods.X.vram_plan({ns.layer: list(held_ids)}, spare=ns.spare, decode_ladder=[1],
                            prefill_graph=False, prefill_slab_tokens=ns.slab,
                            window_bytes=0, lane_bytes=0, post_init_bytes=0)
    return vram_need(plan, n_payloads=max(ns.batches), big_mib=ns.big_mib)


def expected_lines(ns, card: str) -> List[str]:
    """One 'what=<name> batch=<n>' entry per measured line the device run
    will print, in run order, filtered by --only (None = all a,b,c,d)."""
    parts = ns.only if ns.only else list(_ONLY_PARTS)
    out: List[str] = []
    batches = list(ns.batches)
    if "a" in parts:
        for what in ("ingest_wall", "ingest_kernel", "ingest_write", "ingest_m2c"):
            out += ["what=%s batch=%d" % (what, b) for b in batches]
    if "b" in parts:
        for what in ("export_wall", "export_kernel"):
            out += ["what=%s batch=%d" % (what, b) for b in batches]
    if "c" in parts:
        for what in ("h2d_pinned", "d2h_pinned"):
            out += ["what=%s batch=%d" % (what, b) for b in batches]
        out.append("what=h2d_pinned_big batch=1")
    if "d" in parts:
        out.append("what=move_home batch=1")
        out.append("what=move_check")
    return out


def estimate_runtime_s(ns) -> float:
    """Formula: FIXED_SETUP_S (CUDA context, 64 experts load, tables, prewarm,
    selftest, twin-check) + 0.020 s x sum(b*(reps_b+1)) x 2 (parts a AND b
    run the same batch x reps grid) + transfer for part c: bytes =
    sum(b*(reps_b+1)) x PAYLOAD_BYTES + (BIG_REPS+1) x big_block MiB -- the
    four copies' worth (h2d AND d2h) -- at BW_GBPS_ASSUMED, + SLACK_S."""
    work = sum(b * (ns.reps[b] + 1) for b in ns.batches)
    ab_s = PER_EXPERT_BASE_S * work * 2.0
    c_bytes = work * PAYLOAD_BYTES + (BIG_REPS + 1) * ns.big_mib * MIB
    return FIXED_SETUP_S + ab_s + c_bytes / BW_GBPS_ASSUMED + SLACK_S


# ---------------------------------------------------------------- dry run

def dry_run(ns, print_fn: Callable[..., None] = print) -> int:
    """The CPU dry run of the spec section. Steps per card, in order:
    preflight (check_paths), import (lean hull; the modules load ONCE for
    both cards), ckpt (fast nvfp4, geometry 2560/640/512, msg = sel.on_line),
    select (held/landing ids; msg names first/last held id and the count of
    unusable experts), payload (build_payload for the first 2 landing ids),
    shm (shm_check + register_host_range callable check, never called),
    vram (the vram_line itself, through Reporter.emit so it is NOT counted
    as measured). Then one `V100-BENCH expect what=... batch=...` line per
    expected_lines entry and the runtime line
    `V100-BENCH expect runtime_s=<est> cards=<n> mib=<need_mib>`.
    import is the anchor: without modules ckpt/select/payload fail cleanly
    (one FAIL line each); shm and vram still run (shm with a stride fallback,
    vram with FALLBACK_PLAN). Returns EXIT_PASS / EXIT_FAIL."""
    cards = [ns.card] if ns.card else list(CARDS)
    tree = ns.tree_python or _default_tree_python()
    state: Dict[str, object] = {}

    def attempt(rep: Reporter, name: str, fn) -> object:
        try:
            msg = fn()
            ok = True
            if isinstance(msg, tuple):
                ok, msg = msg
            rep.step(name, bool(ok), "" if msg is None else str(msg))
            return msg
        except Exception as exc:  # noqa: BLE001 -- every step fails as a line, never a traceback
            rep.step(name, False, "%s: %s" % (type(exc).__name__, str(exc)[:160]))
            return None

    def load_once() -> str:
        if "mods" in state:
            return "(cached %.1fs, no heavy module)" % float(state.get("secs", 0.0))
        t0 = time.perf_counter()
        mods = load_tree(tree)
        state["mods"] = mods
        state["secs"] = time.perf_counter() - t0
        return "%.1fs, no heavy module" % float(state["secs"])

    def do_ckpt(mods) -> str:
        sel = mods.X.load_forms().select_for_checkpoint(ns.ckpt)
        geo = sel.geometry
        if sel.format != "nvfp4" or sel.form != "fast":
            raise BenchError("ckpt: not the fast nvfp4 form: %s" % sel.on_line())
        if geo.hidden != 2560 or geo.inter != 640 or geo.n_experts != 512:
            raise BenchError("ckpt: geometry %s/%s/%s != 2560/640/512"
                             % (geo.hidden, geo.inter, geo.n_experts))
        mods.sel = sel
        return sel.on_line()

    def do_select(mods) -> tuple:
        mask = usable_mask(mods.X, ns.ckpt, ns.layer)
        h, land = select_ids(mask, ns.held, 66)
        state["held"] = h
        state["land"] = land
        return ("held=%d..%d landing=%d unusable=%d"
                % (h[0], h[-1], len(land), mask.count(False)))

    def do_payload(mods) -> str:
        land = state.get("land")
        ids = list(land) if isinstance(land, list) else list(range(ns.held))
        outs = []
        for e in ids[:2]:
            payload, exact = build_payload(mods, ns.ckpt, ns.layer, e)
            outs.append("bytes=%d exact=[%.6g,%.6g]"
                        % (payload.numel(), float(exact[0]), float(exact[1])))
        return " ".join(outs)

    def do_shm(mods) -> tuple:
        sc = mods.SC if mods is not None else None
        ok, msg = shm_check(shm_total_bytes(ns, sc))
        if mods is not None:
            pin = callable(mods.T.register_host_range)
            ok = bool(ok) and pin
            msg = "%s; register_host_range=%s" % (msg, "callable" if pin else "MISSING")
        return (ok, msg)

    def do_vram(mods) -> Dict[str, int]:
        ids = state.get("held")
        held_ids = list(ids) if isinstance(ids, list) else list(range(ns.held))
        if mods is not None:
            need = plan_vram(mods, ns, held_ids)
        else:
            need = vram_need(FALLBACK_PLAN, n_payloads=max(ns.batches), big_mib=ns.big_mib)
        state["need"] = need
        return need

    failed_any = False
    for card in cards:
        rep = Reporter(card, print_fn)
        checks = check_paths(ns)
        bad = [c for c in checks if not c[1]]
        rep.step("preflight", not bad,
                 "; ".join("%s=%s" % (w, m) for w, _, m in checks) if bad else "paths ok")
        attempt(rep, "import", load_once)
        mods = state.get("mods")
        if mods is None:
            rep.step("ckpt", False, "no modules")
            rep.step("select", False, "no modules")
            rep.step("payload", False, "no modules")
        else:
            attempt(rep, "ckpt", lambda: do_ckpt(mods))
            attempt(rep, "select", lambda: do_select(mods))
            attempt(rep, "payload", lambda: do_payload(mods))
        attempt(rep, "shm", lambda: do_shm(mods))
        # the vram step carries no extra msg: the emitted vram_line IS the detail
        attempt(rep, "vram", lambda: (do_vram(mods), "")[1])
        need = state.get("need")
        assert isinstance(need, dict)
        rep.emit(vram_line(card, need))
        est = estimate_runtime_s(ns)
        for item in expected_lines(ns, card):
            rep.emit("%s expect %s" % (TAG, item))
        rep.emit("%s expect runtime_s=%.1f cards=%d mib=%d"
                 % (TAG, est, len(cards), need["need_mib"]))
        if rep.failed:
            failed_any = True
    return EXIT_FAIL if failed_any else EXIT_PASS


def device_run(ns) -> int:
    raise BenchError("device part not built yet (S3/S4)")


def main(argv: Optional[Sequence[str]] = None) -> int:
    """parse -> dry_run/device_run -> one Reporter prints RESULT/EXIT. Usage
    errors print 'RESULT FAIL usage: ...' + EXIT 2 and return 2."""
    try:
        ns = parse(argv)
    except BenchUsage as exc:
        print("%s RESULT FAIL usage: %s" % (TAG, exc), flush=True)
        print("%s EXIT %d" % (TAG, EXIT_NOSTART), flush=True)
        return EXIT_NOSTART
    try:
        rc = dry_run(ns) if ns.dry_run else device_run(ns)
    except BenchUsage as exc:
        print("%s RESULT FAIL usage: %s" % (TAG, exc), flush=True)
        print("%s EXIT %d" % (TAG, EXIT_NOSTART), flush=True)
        return EXIT_NOSTART
    except BenchError as exc:
        print("%s RESULT FAIL %s" % (TAG, exc), flush=True)
        print("%s EXIT %d" % (TAG, EXIT_FAIL), flush=True)
        return EXIT_FAIL
    Reporter(ns.card or next(iter(CARDS))).final(rc)
    return rc


if __name__ == "__main__":
    sys.exit(main())
