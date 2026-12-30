#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""v100_k1_check_1110 -- K1CHK frame for the GROUPED NVFP4 MoE kernel K1 (branch desk/formhp-v100k1check-1110): K1 vs the non-grouped lookup path vs an fp32 reference, over the V100's layers.

WHO RUNS IT: the planner in the boot gap (no server on the card). ``python -I``; imports no flliper: the MoE module is loaded BY PATH (--exp-path, loader ``load_by_path``). Step 1 shipped the FRAME,
step 2 added the finding steps ``layers`` / ``rounds`` / ``amp``, step 3 adds ``experts`` (single-expert sweep + pack-boundary lanes 1/7/8/9/16/17/63/64) and ``graph`` (one graph per rows-T over
all layers on the SAME static buffers, replayed across rounds, checked vs ref and bitwise vs the eager sequence). The Real environment arrives later at the named placeholder.

COMMAND LINES:
    /srv/flliper/shvllm/.venv/bin/python -I v100_k1_check_1110.py --dry-run                      # fake env on the CPU, no GPU
    /srv/flliper/shvllm/.venv/bin/python -I v100_k1_check_1110.py --exp-path ... --cards r3=0000:14:00.0

OUTPUT: ``K1CHK step=<name> card=<c> ok|FAIL <detail> (ms=N)``; finding lines ``K1CHK FINDING ...``, per-expert attribution ``K1CHK FINDING-EXPERT ...``, warnings ``K1CHK WARN ...``; per card
``K1CHK SUMMARY card=<c> result=PASS|FAIL|XID|TIMEOUT [failed=<step>] k=v ...`` and ``K1CHK CARD card=<c> PASS|FAIL``; last line ``K1CHK RESULT PASS|FAIL|XID|TIMEOUT`` (absent with --no-final).
EXIT CODES: 0 all PASS; 1 at least one FAIL; 2 not started (usage / pre-flight / unknown --layers layer); 3 Xid seen; 124 total time exceeded.
DIFFERENCE AGAINST THE G0 FRAME (deliberate, for diagnosis): a FAIL step does NOT end the card here -- every later step still runs so one boot reports ALL findings; the card's result is FAIL when ANY
step failed. An Xid and the total deadline end the card as in G0; a step killed by SIGALRM counts as that step's FAIL and the card continues while the total time lasts.

STEPS (fast deciders first; a step is a function ``s_x(env, st) -> detail`` decorated ``@step(name, seconds)``; ``StepFail`` / any exception fails it; ``st["m"][key]`` = a number for SUMMARY):
  arm     10 s   the grouped library is armed (``env.grouped_state()``), plus the layer / expert / acts figures of the env in the detail line
  layers 900 s   every layer x every rows T: grouped-vs-ref, lookup-vs-ref, grouped-vs-lookup; a FAIL must name layer, rows, path; sub-min_t cells only report (forced), never fail
  rounds 1200 s  the reuse probe: dirty pass (no poison, production order), mixed pass (a lookup on the PREVIOUS cell's data at a different rows count before every grouped call), clean pass
                 (poison zero before EVERY call), nan pass (first + last round) -- dirty vs mixed/clean/nan bitwise (--stale-tol, default bit-equal) + rel per cell
  experts 900 s  single-expert sweep per layer (one held expert at a time, lanes from the real ids) + pack boundaries: the layer's most frequent expert placed in exactly 1/7/8/9/16/17/63/64 rows
  graph   600 s  the production form: one graph per rows-T over ALL layers on the SAME static buffers, replayed for every round; vs ref AND bitwise vs the eager sequence
  amp    300 s   big activations (h x amp): a K1-only failure (grouped breaks while lookup stays ok) FAILs; both broken is a WARN (the range saturates both paths)
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import re
import signal
import subprocess
import sys
import time
import traceback
from typing import Any, Callable, Dict, List, Optional, Tuple

MIB = 1 << 20
TAG = "K1CHK"
GROUPED_MIN_T = 32       # the grouped kernel answers for every T <= 64 at >= min_t held experts
DEFAULT_CARDS = "r3=0000:14:00.0"
#: limits: rel = the grouped-vs-reference tolerance (same figure the boot check uses), gl_warn = the grouped-vs-lookup warning threshold (a warning, never a FAIL)
LIMITS = {"rel": 2e-2, "gl_warn": 5e-3}
#: assumed checkpoint of the V100 peers (named assumption, the peers load exactly this one; --ckpt overrides)
DEFAULT_CKPT = "/models/Qwen3.8-Flash-Next-NVFP4-nvidia"
#: checkpoint prefixes of the per-layer router gate (same nesting walk as EXPERT_PREFIXES in formhp_v100_experts.py)
GATE_PREFIXES = ("model.language_model.layers.{L}.mlp.gate.weight", "model.layers.{L}.mlp.gate.weight",
                 "language_model.model.layers.{L}.mlp.gate.weight")
XID = re.compile(r"\bXid\b", re.I)
EXIT_PASS, EXIT_FAIL, EXIT_NOSTART, EXIT_XID, EXIT_TIMEOUT = 0, 1, 2, 3, 124
FAULTS = ["not-armed", "k1-wrong-layer", "k1-nan", "k1-expert", "k1-pack", "k1-stale", "k1-mixed-only", "k1-round", "k1-amp", "k1-graph", "lookup-wrong", "xid", "hang", "foreign"]


class StepFail(RuntimeError):
    pass


class StepTimeout(BaseException):
    pass


class XidSeen(BaseException):
    pass


STEPS: List[Tuple[str, int, Callable[[Any, Dict[str, Any]], str]]] = []


def step(name: str, seconds: int = 30):
    def deco(fn):
        STEPS.append((name, seconds, fn))
        return fn
    return deco


def need(cond: bool, why: str) -> None:
    if not cond:
        raise StepFail(why)


def pct(xs: List[float], q: float) -> float:
    ys = sorted(xs)
    return ys[min(len(ys) - 1, int(q * len(ys)))] if ys else 0.0


def metric(st: Dict[str, Any], key: str, val: Any) -> None:
    st.setdefault("m", {})[key] = val


def emit(msg: str) -> None:
    print(msg, flush=True)


def load_by_path(path: str, name: str):
    """Load a repository file BY PATH (never an import of flliper): the module of the grouped kernel arrives as a plain file."""
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def dmesg_xids() -> int:
    try:
        return sum(1 for x in subprocess.run(["dmesg"], capture_output=True, text=True, timeout=20).stdout.splitlines() if XID.search(x))
    except Exception:  # noqa: BLE001
        return 0


def _bdf4(b: str) -> str:
    return b[-12:] if len(b) > 12 else b


def nvml_used_mib_bdf(bdf: str) -> float:
    """The pre-flight figure: what OTHERS hold -- pure NVML (pynvml) / nvidia-smi, NO torch, NO cuda import, so no CUDA context of ours exists when it is measured. Fallback without the v2
    memory struct: nvidia-smi ``memory.used`` of this BDF; if neither can be read the pre-flight FAILS (never a guess)."""
    import pynvml
    bdf = _bdf4(bdf)
    pynvml.nvmlInit()
    h = pynvml.nvmlDeviceGetHandleByPciBusId(bdf.encode())
    try:
        mi = pynvml.nvmlDeviceGetMemoryInfo(h, version=pynvml.nvmlMemory_v2)
        return float(mi.used) / MIB
    except Exception:  # noqa: BLE001 -- no v2 in this pynvml / driver
        pass
    r = subprocess.run(["nvidia-smi", "--query-gpu=pci.bus_id,memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20)
    for line in r.stdout.splitlines():
        b, _, used = line.partition(",")
        if b.strip().lower().endswith(bdf[-10:].lower()):
            return float(used.strip())
    raise RuntimeError(f"neither NVML v2 nor nvidia-smi gives memory.used for {bdf}")


def measure_before_context(bdf: str, dry: bool = False, foreign_mib: int = 0) -> float:
    """The pre-flight reading, taken BEFORE the env (CUDA context) is built. Dry run: the fake card has no context yet, only what ``--fake-foreign-mib`` holds."""
    return float(foreign_mib) if dry else nvml_used_mib_bdf(bdf)


# =====================================================================================================================================
# the comparison (pure; the formula of _check_grouped in python/flliper/srt/layers/moe/formhp_v100_experts.py lines 998-1003)
# =====================================================================================================================================
def compare(got, ref) -> Dict[str, Any]:
    """K1 vs reference, exactly the boot check's formula: ``nref = ref.norm(dim=1)``, floor = mean(nref) (1e-12 when that is 0), per-token rel = ||got_t - ref_t|| / clamp(nref_t, min=floor)
    with worst_tok its index, rel_all = ||got - ref|| / max(||ref||, 1e-12), maxabs over the FINITE difference entries only, ref_scale = max(nref), nonfinite = the count of non-finite entries
    of ``got``, ref_zero = ref_scale <= 0. Returns plain Python floats / ints."""
    import torch
    ref = ref.float()
    d = got.float() - ref
    nref = ref.norm(dim=1)
    mean = float(nref.mean())
    floor = mean if mean > 0 else 1e-12
    rel_tok = d.norm(dim=1) / torch.clamp(nref, min=floor)
    dfin = d[torch.isfinite(d)]
    return {"rel_tok_max": float(rel_tok.max()),
            "worst_tok": int(rel_tok.argmax()),
            "rel_all": float(d.norm() / max(float(ref.norm()), 1e-12)),
            "maxabs": float(dfin.abs().max()) if dfin.numel() else 0.0,
            "ref_scale": float(nref.max()),
            "nonfinite": int(torch.isfinite(got).logical_not().sum()),
            "ref_zero": bool(float(nref.max()) <= 0)}


def verdict(c: Dict[str, Any], limit: float) -> bool:
    """ok ONLY when nothing is non-finite, the reference is not all-zero and the worst per-token rel is under the limit."""
    return c["nonfinite"] == 0 and not c["ref_zero"] and c["rel_tok_max"] < limit


def attribute(env, L: int, h, ids, w, T: int, say: Callable[[str], None], tag: str, limit: float, max_experts: int = 96) -> List[Dict[str, Any]]:
    """One failing cell -> which held expert of this layer carries the error. For every held expert that appears in ``ids[:T]``: rerun grouped / ref with ONLY that expert's lanes
    (``ids_e = where(ids == e, e, -1)``) and judge each single expert on its own; worst first. Every not-ok expert gets a ``FINDING-EXPERT`` line (max 8); when NO single expert fails alone
    the line says ``expert=none`` (a combination / pack-state effect -- the point of the reuse steps)."""
    import torch
    held = env.held(L)[:max_experts]
    sub = ids[:T]
    out: List[Dict[str, Any]] = []
    neg = torch.full_like(ids, -1)
    for e in held:
        hit = sub == e
        if not bool(hit.any()):
            continue
        ids_e = torch.where(ids == e, ids, neg)
        g_e = env.run_grouped(L, h[:T], ids_e[:T], w[:T])
        r_e = env.ref(L, h[:T], ids_e[:T], w[:T])
        c = compare(g_e, r_e)
        out.append({"expert": int(e), "lanes": int(hit.sum()), "rel_tok_max": c["rel_tok_max"], "nonfinite": c["nonfinite"], "ok": verdict(c, limit)})
    out.sort(key=lambda x: -x["rel_tok_max"])
    bad = [x for x in out if not x["ok"]]
    for x in bad[:8]:
        say(f"{TAG} FINDING-EXPERT {tag} layer={L} rows={T} expert={x['expert']} lanes={x['lanes']} rel={x['rel_tok_max']:.1e} nonfinite={x['nonfinite']}")
    if not bad:
        say(f"{TAG} FINDING-EXPERT {tag} layer={L} rows={T} expert=none (no single expert fails alone: a combination / pack-state effect)")
    return out


# =====================================================================================================================================
# the environment interface (Real arrives with the later steps) and the CPU fake
# =====================================================================================================================================
class Env:
    """What a step may touch on the device. attributes: H (hidden), K (= 10 expert lanes), E (experts), layers (the layers to walk), min_t (= GROUPED_MIN_T), device, acts_source (where the
    activations come from), limit (the rel tolerance the steps judge against), gl_warn (the grouped-vs-lookup warning threshold), rows (the T sweep, ascending), rounds / round_rows / amps
    (the reuse probe's shape, see configure), stale_tol (bitwise tolerance for the STALE checks, default 0 = bit-equal), rnd (the round the steps are in -- a fault may bind to it). methods:
    held(L) -> the ids the card keeps for layer L; acts(L, rows, rnd, amp) -> (h bf16 [rows,H], ids int32 [rows,K], w float32 [rows,K]) deterministic per call (rnd = another seed, amp scales
    ONLY h -- ids/w stay the amp=1 pattern); poison(mode) -- "none" nothing, "zero" the kernel's working buffers (pk.*, wk.inter/xin/out) to zero, "nan" the float buffers to NaN / the int
    buffers to 0 BEFORE the next run_grouped/run_lookup; grouped_state() -> (armed, text); run_grouped / run_lookup / ref -> fp32 [T,H] CLONES (run_grouped forces the grouped path for every
    T <= 64); graph_round(T, layers) -> a GraphRound (static inputs/outs + replay, the production form); sync(); nvml_used_mib(); dmesg() -> the Xid counter; close().
    ids may hold -1 (a masked lane) and experts the card does not hold (foreign, contribution 0)."""

    H: int
    K: int
    E: int
    layers: List[int]
    min_t: int
    device: str
    acts_source: str
    limit: float
    gl_warn: float
    rows: Tuple[int, ...]
    rounds: int
    round_rows: Tuple[int, ...]
    amps: Tuple[float, ...]
    stale_tol: float
    rnd: int

    def held(self, L: int) -> List[int]:
        raise NotImplementedError

    def acts(self, L: int, rows: int = 64, rnd: int = 0, amp: float = 1.0):
        raise NotImplementedError

    def poison(self, mode: str) -> None:
        raise NotImplementedError

    def grouped_state(self) -> Tuple[bool, str]:
        raise NotImplementedError

    def run_grouped(self, L: int, h, ids, w):
        raise NotImplementedError

    def run_lookup(self, L: int, h, ids, w):
        raise NotImplementedError

    def ref(self, L: int, h, ids, w):
        raise NotImplementedError

    def graph_round(self, T: int, layers: List[int]):
        raise NotImplementedError

    def sync(self) -> None:
        raise NotImplementedError

    def nvml_used_mib(self) -> float:
        raise NotImplementedError

    def dmesg(self) -> int:
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError


def configure(env, a: argparse.Namespace) -> Optional[str]:
    """The step configuration FROM THE ARGUMENTS (called by main right after make_env): rows / gl_warn / rounds / round_rows / amps / limit; --layers filters env.layers (comma list or
    a-b range). An unknown layer number is a clear text error BEFORE any step runs (main turns it into exit 2)."""
    env.rows = tuple(sorted(int(x) for x in str(a.rows).split(",") if x.strip()))
    env.gl_warn = float(a.gl_warn)
    env.rounds = int(a.rounds)
    env.round_rows = tuple(int(x) for x in str(a.round_rows).split(",") if x.strip())
    env.amps = tuple(float(x) for x in str(a.amps).split(",") if x.strip())
    env.limit = float(a.limit)
    env.stale_tol = float(getattr(a, "stale_tol", 0.0))
    sel = getattr(a, "layers", None)
    if sel:
        sel = sel.strip()
        if "-" in sel:
            lo, hi = sel.split("-", 1)
            want = list(range(int(lo), int(hi) + 1))
        else:
            want = [int(x) for x in sel.split(",") if x.strip()]
        missing = [x for x in want if x not in list(env.layers)]
        if missing:
            return f"--layers names unknown layer(s) {missing}; this env has layers {list(env.layers)}"
        env.layers = [L for L in env.layers if L in set(want)]
    return None


class Fake(Env):
    """The CPU fake: tiny SwiGLU experts with fixed weights per (layer, expert) (a torch.Generator seeded from (L, e)), a deterministic acts pattern (about half of the lanes hit a held expert,
    some -1, some foreign), lookup / grouped = the fp32 reference + a tiny deterministic noise (rel 5e-4 / 6e-4), so a healthy run judges ok and every --fault hits its own check.
    poison("zero"/"nan") drops the carried-over working state (_prev) and is remembered for the next call -- exactly what the stale check in ``rounds`` needs."""

    def __init__(self, bdf: str, foreign_mib: int = 0, fault: str = "", fake_layers: int = 6, fake_experts: int = 8, limit: float = LIMITS["rel"]):
        self.bdf = bdf
        self.H, self.K, self.E = 64, 10, 64
        self.min_t = GROUPED_MIN_T
        self.device = "cpu"
        self.acts_source = "fake(cpu)"
        self.limit = float(limit)
        self.gl_warn = LIMITS["gl_warn"]
        self.rows = (8, 16, 32, 48, 64)
        self.rounds = 6
        self.round_rows = (64, 48, 32, 64, 64, 64)
        self.amps = (1.0, 8.0, 64.0)
        self.stale_tol = 0.0
        self.rnd = 0
        self.layers = list(range(int(fake_layers)))
        self.n_held = int(fake_experts)
        self.foreign_mib = int(foreign_mib)
        name, _, rest = (fault or "").partition(":")
        self.f_name = name
        self.f_args = rest.split(":") if rest else []
        self._w: Dict[Tuple[int, int], Any] = {}
        self._prev: Optional[Any] = None                 # row 0 of the LAST kernel call's output (grouped OR lookup) -- the carried-over working state
        self._prev_key: Optional[Tuple[int, int]] = None
        self._prev_kind = ""
        self._poison_mode = "none"
        self._dmesg_calls = 0

    def held(self, L: int) -> List[int]:
        return [(L * 7 + i) % self.E for i in range(self.n_held)]

    def _weights(self, L: int, e: int):
        import torch
        key = (L, e)
        if key not in self._w:
            gen = torch.Generator().manual_seed((L + 1) * 100003 + e)
            g1 = torch.randn(self.H, 16, generator=gen)
            gu = torch.randn(self.H, 16, generator=gen)
            g2 = torch.randn(16, self.H, generator=gen)
            self._w[key] = (g1, gu, g2)
        return self._w[key]

    def _contrib(self, L: int, e: int, h_rows):
        """ONE expert's contribution for the given rows: the tiny SwiGLU ``silu(h @ g1) * (h @ gu) @ g2`` in fp32 (run_grouped sums these per expert, so a per-expert fault stays visible)."""
        import torch
        g1, gu, g2 = self._weights(L, e)
        h = h_rows.float()
        return (torch.nn.functional.silu(h @ g1) * (h @ gu)) @ g2

    def acts(self, L: int, rows: int = 64, rnd: int = 0, amp: float = 1.0):
        import torch
        gen = torch.Generator().manual_seed((L + 1) * 1000003 + rows * 97 + rnd * 7)
        h = torch.randn(rows, self.H, generator=gen, dtype=torch.bfloat16)
        if amp != 1.0:
            h = (h.float() * float(amp)).to(torch.bfloat16)          # ids / w keep the amp=1 pattern
        held = self.held(L)
        ids = torch.zeros(rows, self.K, dtype=torch.int32)
        for t in range(rows):
            for j in range(self.K):
                m = (t * 7 + j * 3) % 6
                if m in (0, 1, 5):                      # about half of the lanes hit a HELD expert
                    ids[t, j] = held[(t + j) % len(held)]
                elif m in (2, 3):                       # foreign: the card does not hold it -> contribution 0
                    ids[t, j] = self.E - 1 - ((t + j) % 8)
                else:                                   # m == 4: the masked lane
                    ids[t, j] = -1
        w = torch.rand(rows, self.K, generator=gen) + 0.05
        w = w / w.sum(dim=1, keepdim=True)
        return h, ids.contiguous(), w

    def poison(self, mode: str) -> None:
        if mode == "none":
            return
        self._prev = None                                 # zero / NaN in the working buffers wipes what the last call left behind
        self._prev_key = None
        self._prev_kind = ""
        self._poison_mode = mode

    def _accum(self, L: int, h, ids, w, only_e=None, only_scale: float = 1.0):
        """sum_j w[t,j] * expert_{ids[t,j]}(h[t]) over the HELD experts, one block per expert (lanes summed per row in torch; -1 / foreign lanes drop out). ``only_e`` scales that one
        expert's whole share -- what the ``k1-expert`` fault needs."""
        import torch
        hs = h.float()
        ws = w.float()
        out = torch.zeros(int(h.shape[0]), self.H, dtype=torch.float32)
        for e in self.held(L):
            lane_w = torch.where(ids == e, ws, torch.zeros_like(ws)).sum(dim=1)     # this expert's lane weight per row
            contrib = self._contrib(L, e, hs)
            if only_e is not None and e == only_e:
                contrib = contrib * only_scale
            out += lane_w.unsqueeze(1) * contrib
        return out

    def ref(self, L: int, h, ids, w):
        return self._accum(L, h, ids, w)

    def _noise(self, L: int, T: int, kind: str, base):
        import torch
        gen = torch.Generator().manual_seed((L + 1) * 7919 + T * 31 + (31 if kind == "lookup" else 7))
        n = torch.randn(base.shape, generator=gen)
        bn = base.norm(dim=1, keepdim=True)
        nn_ = n.norm(dim=1, keepdim=True).clamp(min=1e-9)
        scale = (5e-4 if kind == "lookup" else 6e-4) * bn / nn_
        return base + n * scale

    def grouped_state(self) -> Tuple[bool, str]:
        if self.f_name == "not-armed":
            return False, "NOT ARMED: fake fallback lookup"
        return True, "fake grouped v1 cpu"

    def run_grouped(self, L: int, h, ids, w):
        T = int(h.shape[0])
        fe = None
        if self.f_name == "k1-expert" and len(self.f_args) >= 2:
            fe = (int(self.f_args[0]), int(self.f_args[1]))
        only_e, only_scale = (fe[1], 0.5) if (fe is not None and fe[0] == L) else (None, 1.0)
        out = self._accum(L, h, ids, w, only_e=only_e, only_scale=only_scale)   # per-expert blocks, so a single expert's share stays attributable
        if self.f_name == "k1-pack":
            for e in self.held(L):                                              # a pack that holds EXACTLY N lanes gets its first row corrupted
                if int((ids == e).sum()) == int(self.f_args[0]):
                    out[int((ids == e).any(dim=1).nonzero()[0])] *= 1.2
                    break
        out = self._noise(L, T, "grouped", out).clone()
        if self.f_name == "k1-wrong-layer" and self.f_args and int(self.f_args[0]) == L:
            out = out * 1.5
        if self.f_name == "k1-nan" and self.f_args and int(self.f_args[0]) == L and T >= self.min_t:
            out[3, 0] = float("nan")
        if self.f_name == "k1-round" and len(self.f_args) >= 2 and int(self.f_args[0]) == self.rnd and int(self.f_args[1]) == L:
            out = out * 1.5
        if self.f_name == "k1-amp" and float(h.float().abs().max()) > 50:
            out[0] = float("inf")                                     # saturation-style break of the grouped path only
        if self._prev is not None and self._prev_key != (L, T) and \
                ((self.f_name == "k1-stale") or (self.f_name == "k1-mixed-only" and self._prev_kind == "lookup")):
            out[0] = out[0] + 0.2 * self._prev                        # dirt carried over across layers / rounds / T changes (k1-mixed-only: only after a LOOKUP)
        self._prev = out[0].clone()
        self._prev_key = (L, T)
        self._prev_kind = "grouped"
        return out

    def run_lookup(self, L: int, h, ids, w):
        out = self._noise(L, h.shape[0], "lookup", self.ref(L, h, ids, w)).clone()
        if self.f_name == "lookup-wrong" and self.f_args and int(self.f_args[0]) == L:
            out = out * 1.5
        self._prev = out[0].clone()                                 # the lookup path shares the working buffers -> it leaves state too
        self._prev_key = (L, int(h.shape[0]))
        self._prev_kind = "lookup"
        return out

    def graph_round(self, T: int, layers: List[int]):
        return GraphRound(self, T, layers)

    def sync(self) -> None:
        return None

    def nvml_used_mib(self) -> float:
        return float(self.foreign_mib)

    def dmesg(self) -> int:
        self._dmesg_calls += 1
        if self.f_name != "xid":
            return 0
        return 0 if self._dmesg_calls <= 1 else 1        # the counter rises AFTER the first step

    def close(self) -> None:
        self._w.clear()


class GraphRound:
    """ONE graph for one rows-count: static inputs (Hs bf16 [n,T,H], Is int32 [n,T,K], Ws float32 [n,T,K]) and outputs (outs fp32 [n,T,H]) for the n layers; replay() runs the layers in the
    order i = 0..n-1 over THESE SAME buffers (the production form -- on the real card: a captured CUDA graph, in the fake: sequential run_grouped, same stale semantics). The fault
    ``k1-graph`` breaks the layer n//2 every SECOND replay -- exactly the shape a capture/replay state effect takes."""

    def __init__(self, env, T: int, layers: List[int]):
        import torch
        self.env, self.T, self.layers = env, int(T), list(layers)
        n = len(self.layers)
        Hs = torch.zeros(n, self.T, env.H, dtype=torch.bfloat16)
        Is = torch.full((n, self.T, env.K), -1, dtype=torch.int32)
        Ws = torch.zeros(n, self.T, env.K, dtype=torch.float32)
        self.inputs = (Hs, Is, Ws)
        self.outs = torch.zeros(n, self.T, env.H, dtype=torch.float32)
        self._round = 0

    def replay(self) -> None:
        env = self.env
        n = len(self.layers)
        Hs, Is, Ws = self.inputs
        for i, L in enumerate(self.layers):
            out = env.run_grouped(L, Hs[i], Is[i], Ws[i])           # the static kernel inputs are THESE tensors -- same as the captured graph
            if getattr(env, "f_name", "") == "k1-graph" and i == n // 2 and self._round % 2 == 1:
                out = out * 1.2
            self.outs[i] = out
        self._round += 1

    def close(self) -> None:
        pass


def make_env(a: argparse.Namespace, bdf: str, card_name: str = "?") -> Any:
    """Builds the env = the CUDA context (Real) or the CPU fake. Called ONLY after the pre-flight reading."""
    if a.dry_run:
        return Fake(bdf, a.fake_foreign_mib, a.fault or "", a.fake_layers, a.fake_experts, a.limit)
    return Real(bdf, a.exp_path, a, card_name=card_name)


def hot_assignment(counts, n: int):
    """Pure: the ``n`` most-routed experts of one layer from a count vector [E] (ties -> smaller id first); when fewer than ``n`` experts were ever routed, fill up
    with the smallest missing ids; result sorted ascending. ``n`` > 128 is a clear error (the slot view holds <= 128). CPU-testable."""
    if n > 128:
        raise ValueError(f"--experts-per-layer {n} > 128 (one [512]-slot view holds at most 128)")
    lst = counts.tolist() if hasattr(counts, "tolist") else list(counts)
    order = sorted(range(len(lst)), key=lambda i: (-lst[i], i))
    picked = [i for i in order if lst[i] > 0][:n]
    if len(picked) < n:
        have = set(picked)
        picked += [i for i in range(len(lst)) if i not in have][: n - len(picked)]
    return sorted(picked)


def proxy_acts(gate_w, L: int, rnd: int, rows: int, amp: float = 1.0, H: int = 2560, K: int = 10):
    """Pure proxy activations (no recorded data exists): x = randn(rows,H) * s_c with a fixed per-channel mass s_c = exp(0.5*randn(H)) plus 4 fixed outlier channels
    (factor 20, ids from L's seed), each row normalized to RMS 1 -- h = (x*amp).bf16. ROUTING IS THE REAL ROUTER: logits = x.float() @ gate_w.T on the UNSCALED x,
    top-K, w = softmax over those K logits. Deterministic per (L, rnd); ids/w do not depend on amp. Returns (h bf16, ids int32 [rows,K], w fp32 [rows,K])."""
    import torch
    g_seed = (L + 1) * 1000003 + rnd * 7
    gen = torch.Generator().manual_seed(g_seed)
    gsc = torch.Generator().manual_seed((L + 1) * 7919)
    s_c = torch.exp(0.5 * torch.randn(H, generator=gsc))
    outs = torch.randint(0, H, (4,), generator=gsc)
    s_c[outs] *= 20.0
    x = torch.randn(rows, H, generator=gen) * s_c
    x = x / x.pow(2).mean(dim=1, keepdim=True).clamp(min=1e-12).sqrt()
    h = (x * float(amp)).to(torch.bfloat16)
    logits = x.float() @ gate_w.float().t()
    tk = min(K, logits.shape[1])
    lv, ix = logits.topk(tk, dim=1)
    ids = ix.to(torch.int32).contiguous()
    w = torch.softmax(lv, dim=1).float().contiguous()
    if tk < K:                                              # tiny gates (tests): pad the lanes with repeats so the shape stays [rows, K]
        ids = ids.repeat(1, (K + tk - 1) // tk)[:, :K].contiguous()
        w = w / w.sum(dim=1, keepdim=True)
    return h.contiguous(), ids, w


class Real(Env):
    """The device: the 1Cat V100 MoE library (loaded BY PATH, never an import of flliper) -- NVFP4 experts on one V100 seat.

    ASSUMPTIONS (named): checkpoint ``--ckpt`` defaults to ``DEFAULT_CKPT`` "/models/Qwen3.8-Flash-Next-NVFP4-nvidia" (what the V100 peers load); the router
    gate lives at ``model.language_model.layers.{L}.mlp.gate.weight`` (fallbacks ``model.layers...`` / ``language_model.model.layers...``, same walk as EXPERT_PREFIXES);
    held experts default to ``--assign hot`` (this card's most-routed experts), or a json file ``{"0": [..], ...}``. ``X`` / ``lib`` / ``dev`` can be injected (CPU tests).
    Constructor order: pick the torch ordinal whose PCI bus matches the BDF and whose cc is (7,0) -> load the module -> set EVERY attribute the assignment lookup needs (the hot
    assignment reads the gate / the acts source BEFORE the library exists) -> build the lib (its ``_setup_grouped`` already ran, so ``grouped_state()`` reads ``lib.grouped`` /
    ``lib.grouped_check``) -> override H / K / E / min_t / layers from the lib."""

    def __init__(self, bdf: str, exp_path: Optional[str], a: argparse.Namespace, *, X=None, lib=None, dev=None, card_name: str = "?", say: Callable[[str], None] = print):
        if X is None:
            if not exp_path:
                raise SystemExit(f"{TAG} --exp-path is required without --dry-run (path to formhp_v100_experts.py)")
            X = load_by_path(exp_path, "formhp_v100_experts")
        self.X = X
        self.bdf = str(bdf)
        self.card = str(card_name) or "?"
        self.say = say
        self.ckpt = getattr(a, "ckpt", None) or DEFAULT_CKPT
        if dev is None:
            dev = self._pick_dev(bdf)
        self.dev = dev
        self.device = str(dev)
        self.H = int(getattr(X, "H", 2560))
        self.K = int(getattr(X, "K", 10))
        self.E = int(getattr(X, "E", 512))
        self.min_t = GROUPED_MIN_T
        self.layers: List[int] = []
        self.limit = float(getattr(a, "limit", LIMITS["rel"]))
        self.gl_warn = float(getattr(a, "gl_warn", LIMITS["gl_warn"]))
        self.stale_tol = float(getattr(a, "stale_tol", 0.0))
        self.rows = (8, 16, 32, 48, 64)
        self.rounds = 6
        self.round_rows = (64, 48, 32, 64, 64, 64)
        self.amps = (1.0, 8.0, 64.0)
        self.rnd = 0
        self._acts_dir = (getattr(a, "acts_dir", None) or "").strip() or None
        self._assign_mode = getattr(a, "assign", None) or "hot"
        self._n_experts = int(getattr(a, "experts_per_layer", 96))
        self.acts_source = f"replay({self._acts_dir})" if self._acts_dir else "proxy(heavy-tailed x * real router)"
        self._gate: Dict[int, Any] = {}
        self._replay: Dict[int, Any] = {}
        self._agree_seen: set = set()
        self._raw: Optional[Dict[int, Any]] = None
        self._raw_L: Optional[int] = None
        if lib is None:
            lib = X.V100Experts(self.ckpt, self._assignment(a), dev, log=self._filtered_log, negative_control=False,
                                decode_ladder=(32, 48, 64), prefill_graph=False, prefill_slab_tokens=256)
        self.lib = lib
        self.H = int(getattr(lib, "H", self.H))
        self.K = int(getattr(lib, "K", self.K))
        self.E = int(getattr(lib, "E", self.E))
        self.min_t = int(getattr(lib, "grouped_min_t", self.min_t))
        self.layers = [int(L) for L in lib.layers]

    # ------------------------------------------------------------------ device / lib wiring
    @staticmethod
    def _bus_eq(v, bus: int) -> bool:
        if v is None:
            return False
        try:
            return int(v) == bus
        except (TypeError, ValueError):
            pass
        try:
            return int(str(v).split(":")[1], 16) == bus          # pci_bus_id as a full "0000:14:00.0" string
        except (IndexError, ValueError):
            return False

    def _pick_dev(self, bdf: str):
        import torch
        bus = int(bdf.split(":")[1], 16)
        try:
            n = int(torch.cuda.device_count())
        except Exception:  # noqa: BLE001 -- no driver here: treated as "no card"
            n = 0
        for i in range(n):
            p = torch.cuda.get_device_properties(i)
            if self._bus_eq(getattr(p, "pci_bus_id", None), bus):
                if (p.major, p.minor) != (7, 0):
                    raise SystemExit(f"{TAG} card {bdf} = cuda{i} ({p.name}, cc{p.major}.{p.minor}): these kernels are sm_70 only")
                return torch.device("cuda", i)
        raise SystemExit(f"{TAG} no CUDA device with PCI bus {bus:#04x} ({bdf}) among torch's {n} device(s)")

    def _filtered_log(self, s: str) -> None:
        t = str(s).strip()[:300]
        if any(k in t for k in ("VRAM plan", "VRAM CONTEXT", "GROUPED", "check", "loaded", "WARNING", "FALLBACK", "FEATURE-EFFECT name=v100-grouped")):
            self.say(f"{TAG} info card={self.card} {t}")

    def _assignment(self, a: argparse.Namespace) -> Dict[int, List[int]]:
        mode = str(getattr(a, "assign", None) or "hot")
        if mode.startswith("json:"):
            import json
            with open(mode[5:], encoding="utf-8") as f:
                j = json.load(f)
            return {int(k): [int(e) for e in v] for k, v in j.items()}
        lay = [int(L) for L in getattr(self.X, "LAYERS", list(range(48)))]
        out: Dict[int, List[int]] = {}
        for L in lay:
            out[L] = hot_assignment(self._route_counts(L), self._n_experts)
        return out

    def _route_counts(self, L: int):
        """Count of routed experts over the activation source of this layer (replay: the recorded ids; proxy: the real router over 2048 proxy tokens)."""
        import torch
        if self._acts_dir:
            ids = self._replay_ids(L)
            return torch.bincount(ids.long().reshape(-1), minlength=self.E)
        _h, ids, _w = proxy_acts(self._gate_w(L), L, 0, 2048, amp=1.0, H=self.H, K=self.K)   # 2048 proxy tokens = the router count of this layer
        return torch.bincount(ids.long().reshape(-1), minlength=self.E)

    def _gate_w(self, L: int):
        """The layer's router gate [E, H] (bf16) from the checkpoint, cached per layer. A module-level ``gate_weight`` on X wins (CPU tests inject one)."""
        import torch
        if L not in self._gate:
            if hasattr(self.X, "gate_weight"):
                g = self.X.gate_weight(self.ckpt, L)
            else:
                wm = self.X.checkpoint_weight_map(self.ckpt)
                key = next((k for k in (p.format(L=int(L)) for p in GATE_PREFIXES) if k in wm), None)
                if key is None:
                    raise RuntimeError(f"layer {L}: no router gate under {GATE_PREFIXES} in {self.ckpt}")
                from safetensors import safe_open
                with safe_open(os.path.join(self.ckpt, wm[key]), framework="pt") as f:
                    g = f.get_tensor(key)
            self._gate[L] = g.to(self.dev)
        return self._gate[L]

    # ------------------------------------------------------------------ activations
    def _replay_ids(self, L: int):
        return self._replay_load(L)[1]

    def _replay_load(self, L: int):
        """One layer's recorded (h, ids, w): concat in time order; both formats. w missing / not recorded -> softmax over the real router's logits."""
        import torch
        if L in self._replay:
            return self._replay[L]
        d = self._acts_dir or ""
        files = sorted(x for x in os.listdir(d) if x.endswith(".pt")) if os.path.isdir(d) else []
        hs, isx, ws = [], [], []
        if files and all(x.startswith("L") for x in files):                  # format "k1": L{L:02d}.pt = {"h","ids","w" optional}
            fn = f"L{int(L):02d}.pt"
            if fn in files:
                rec = self._torch_load(os.path.join(d, fn))
                hs.append(rec["h"].float())
                isx.append(rec["ids"].to(torch.int32))
                if rec.get("w") is not None:
                    ws.append(rec["w"].float())
        else:                                                                # format "oracle": tp*_target_*.pt = list of {"t","layer","hidden","ids"}
            for fn in files:
                if "_target_" not in fn:
                    continue
                for r in sorted(self._torch_load(os.path.join(d, fn)), key=lambda r: float(r["t"])):
                    if int(r["layer"]) != int(L):
                        continue
                    hs.append(r["hidden"].float())
                    isx.append(r["ids"].to(torch.int32))
        if not hs:
            raise RuntimeError(f"no recorded activations for layer {L} in {d}")
        h = torch.cat(hs, dim=0)
        ids = torch.cat(isx, dim=0)
        lw = self._gate_w(L).float()
        lv = h @ lw.t()
        if not ws:
            # the weights belong to the RECORDED ids, not to a freshly recomputed top-k (those two differ whenever the router drifted): softmax over the gate logits OF THE RECORDED IDS
            ix = ids.long()
            mask = (ix >= 0).float()
            lv_g = lv.gather(1, ix.clamp(min=0)) * mask
            w = torch.softmax(lv_g.masked_fill(ix < 0, float("-inf")), dim=1) * mask
            w = w / w.sum(dim=1, keepdim=True).clamp(min=1e-12)         # masked lanes (-1) contribute 0, the rest sums back to 1
        else:
            w = torch.cat(ws, dim=0)
        if L not in self._agree_seen:                                        # ONE info line per layer: does the recomputed top-10 equal the recorded ids?
            self._agree_seen.add(L)
            tk = min(self.K, lv.shape[1])
            agree = float((lv.topk(tk, dim=1).indices.to(torch.int32) == ids[:, :tk]).all(dim=1).float().mean())
            self.say(f"{TAG} info card=? router_agree layer={L} share={agree:.3f}")
        self._replay[L] = (h, ids, w)
        return self._replay[L]

    @staticmethod
    def _torch_load(path: str):
        try:
            import torch
            return torch.load(path, map_location="cpu", weights_only=True)     # tensors/lists/dicts are allowed here
        except Exception:  # noqa: BLE001 -- older torch: weights_only cannot restore these dicts yet
            import torch
            return torch.load(path, map_location="cpu", weights_only=False)    # noqa: B904

    def acts(self, L: int, rows: int = 64, rnd: int = 0, amp: float = 1.0):
        import torch
        if self._acts_dir:
            h, ids, w = self._replay_load(L)
            N = int(h.shape[0])
            idx = torch.arange(rnd * 64, rnd * 64 + rows).remainder(N)
            hh = h[idx]
            return (hh * float(amp)).to(torch.bfloat16).contiguous().to(self.dev), ids[idx].contiguous().to(self.dev), w[idx].contiguous().to(self.dev)
        h, ids, w = proxy_acts(self._gate_w(L), L, rnd, rows, amp, H=self.H, K=self.K)
        return h.to(self.dev), ids.to(self.dev), w.to(self.dev)

    # ------------------------------------------------------------------ the three passes
    def held(self, L: int) -> List[int]:
        return [int(e) for e in self.lib.experts[int(L)]]

    def run_grouped(self, L: int, h, ids, w):
        lib = self.lib
        if lib.grouped is None:
            raise RuntimeError(f"grouped library not armed for layer {L}: {lib.grouped_check}")
        T = int(h.shape[0])
        if T > 64:
            raise RuntimeError(f"grouped pass at T={T} > 64")
        h, ids, w = h.to(self.dev), ids.to(self.dev), w.to(self.dev)         # steps build some inputs on the CPU (pack cells) -- the kernels read the device copies
        wk = lib.work_for(T)
        pk = wk.pk if getattr(wk, "pk", None) is not None else lib.pack_max.prefix(T)
        out = lib._run_grouped(lib.grouped, wk, pk, lib.view(L), L, h, ids, w, 0).clone()
        self.sync()                                                          # errors land on THIS call, not on the next reader
        return out

    def run_lookup(self, L: int, h, ids, w):
        lib = self.lib
        T = int(h.shape[0])
        if T > 64:
            raise RuntimeError(f"lookup pass at T={T} > 64")
        h, ids, w = h.to(self.dev), ids.to(self.dev), w.to(self.dev)
        grp = lib.grouped
        lib.grouped = None                                                   # decode_into then takes the lookup path (_grouped_takes sees no library)
        try:
            out = lib.decode_into(lib.work_for(T), L, h, ids, w).clone()
        finally:
            lib.grouped = grp
        self.sync()
        return out

    def ref(self, L: int, h, ids, w):
        """Independent fp32 reference from the CHECKPOINT BITS (never another variant): the raw ModelOpt tensors of ALL held experts of the LAST layer stay cached on CPU (loaded once per
        layer, never per call, so a later call with other experts in ids cannot miss them), the dequant runs per expert on the device only for experts that appear in ``ids`` AND are held;
        dimensions come from the tensor shapes. Inputs are moved to the device first (steps build ids/w on the CPU for the pack and single-expert cells)."""
        import torch
        X, lib = self.X, self.lib
        held = self.held(L)
        h, ids, w = h.to(self.dev), ids.to(self.dev), w.to(self.dev)
        if self._raw_L != int(L):
            self._raw = X.load_layer_raw(self.ckpt, int(L), held)
            self._raw_L = int(L)
        raw = self._raw
        lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=torch.float32, device=self.dev)

        def deq(tw):
            wu, sc, s2 = tw["weight"].to(self.dev), tw["weight_scale"].to(self.dev), tw["weight_scale_2"].to(self.dev)
            n = int(wu.shape[0])
            codes = torch.stack([wu & 15, wu >> 4], dim=-1).view(n, -1).long()      # low nibble first, like _fp32_reference
            return lut[codes] * sc.float().repeat_interleave(16, dim=1) * s2.float().reshape(())

        x32 = h.float()
        out = torch.zeros(int(h.shape[0]), int(x32.shape[1]), dtype=torch.float32, device=self.dev)
        for e in sorted(set(int(x) for x in ids.reshape(-1).tolist()) & set(held)):
            if e not in raw:
                raise RuntimeError(f"layer {L}: held expert {e} missing from the checkpoint raw weights")
            r = raw[e]
            wg, wu, wd = deq(r["gate_proj"]), deq(r["up_proj"]), deq(r["down_proj"])
            tok, lane = torch.nonzero(ids == int(e), as_tuple=True)
            if tok.numel() == 0:
                continue
            xs = x32[tok]
            y = (torch.nn.functional.silu(xs @ wg.t()) * (xs @ wu.t())) @ wd.t()
            out.index_add_(0, tok, y * w[tok, lane].float()[:, None])
        return out

    # ------------------------------------------------------------------ buffers / graphs / misc
    def poison(self, mode: str) -> None:
        import torch
        lib = self.lib
        if mode == "none":
            return
        wm, pm = lib.work_max, lib.pack_max
        if mode == "zero":
            for buf in (wm.inter, wm.xin, wm.out, pm.routed, pm.rows, pm.experts, pm.sizes, pm.lk_valid, pm.total):
                buf.zero_()                                                  # pm.stats stays: it counts across calls on purpose
        else:                                                                # nan
            for buf in (wm.inter, wm.xin, wm.out, pm.routed):
                buf.fill_(float("nan"))
            for buf in (pm.rows, pm.experts, pm.sizes, pm.lk_valid, pm.total):
                buf.zero_()
        self.sync()

    def graph_round(self, T: int, layers: List[int]):
        import torch
        if getattr(self.dev, "type", None) != "cuda":
            raise NotImplementedError(f"no CUDA graph on {self.dev}")
        return RealGraphRound(self, T, layers)

    def grouped_state(self):
        lib = self.lib
        armed = getattr(lib, "grouped", None) is not None
        text = str(getattr(lib, "grouped_check", "") or "").strip() or ("armed" if armed else "looks unarmed")
        return bool(armed), text

    def sync(self) -> None:
        import torch
        if getattr(self.dev, "type", None) == "cuda":                      # errors attach to the CALLING step, never to the next reader; a CPU env has nothing to sync
            torch.cuda.synchronize(self.dev)

    def nvml_used_mib(self) -> float:
        return nvml_used_mib_bdf(self.bdf)

    def dmesg(self) -> int:
        return dmesg_xids()

    def close(self) -> None:
        try:
            import torch
            self.lib = None                                                  # the arena goes with the last reference
            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass


class RealGraphRound:
    """ONE CUDA graph per rows-count over ALL layers: static inputs Hs/Is/Ws [n,T,..] + one set of kernel inputs (sh bf16 [T,H], sids [T,10] int32, sw [T,10] fp32);
    the body copies the layer slice into them and runs the grouped pass into outs[i]. Capture pattern like tools/v100/v100_decodework_t64_check.py: eager warm-up on a
    side stream first, THEN torch.cuda.graph(g). Every capture error is passed through as-is (the step turns it into a finding, never into silence).

    ALLOCATION CHECK (read at formhp_v100_experts.py:949-955): _run_grouped = lib.plan / lib.w13 / lib.w2 / lib.reduce writing into the GIVEN buffers (wk.xin, wk.inter, pk.routed, wk.out,
    pk.rows/experts/sizes/total/lk_valid) plus one slice of the persistent g2l -- no torch allocation inside. The body() therefore only copies and calls; the prefix view of pk is built
    ONCE before the capture (Python objects only, the buffers are slices of the already allocated pack_max)."""

    def __init__(self, env: Real, T: int, layers: List[int]):
        import torch
        self.env, self.T, self.layers = env, int(T), list(layers)
        lib, dev = env.lib, env.dev
        n = len(layers)
        Hs = torch.zeros(n, self.T, env.H, dtype=torch.bfloat16, device=dev)
        Is = torch.full((n, self.T, env.K), -1, dtype=torch.int32, device=dev)
        Ws = torch.zeros(n, self.T, env.K, dtype=torch.float32, device=dev)
        self.inputs = (Hs, Is, Ws)
        self.outs = torch.zeros(n, self.T, env.H, dtype=torch.float32, device=dev)
        sh = torch.zeros(self.T, env.H, dtype=torch.bfloat16, device=dev)
        sids = torch.full((self.T, env.K), -1, dtype=torch.int32, device=dev)
        sw = torch.zeros(self.T, env.K, dtype=torch.float32, device=dev)
        wk = lib.work_for(self.T)

        pk = getattr(wk, "pk", None) if getattr(wk, "pk", None) is not None else lib.pack_max.prefix(self.T)   # built ONCE (slice views, no GPU alloc) before warm-up and capture

        def body():
            for i, L in enumerate(self.layers):
                sh.copy_(Hs[i])
                sids.copy_(Is[i])
                sw.copy_(Ws[i])
                out = lib._run_grouped(lib.grouped, wk, pk, lib.view(int(L)), int(L), sh, sids, sw, 0)
                self.outs[i].copy_(out)
        s = torch.cuda.Stream(device=dev)
        s.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(s):
            body()
        torch.cuda.current_stream(dev).wait_stream(s)
        torch.cuda.synchronize(dev)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            body()
        self._g = g

    def replay(self) -> None:
        import torch
        self._g.replay()
        torch.cuda.synchronize(self.env.dev)

    def close(self) -> None:
        import torch
        self._g = None
        self.outs = None
        self.inputs = None
        torch.cuda.empty_cache()


# =====================================================================================================================================
# the steps
# =====================================================================================================================================
@step("arm", 10)
def s_arm(env, st) -> str:
    armed, text = env.grouped_state()
    need(armed, f"grouped library NOT armed: {text}")
    n = len(env.layers)
    experts = sum(len(env.held(L)) for L in env.layers)
    metric(st, "layers", n)
    metric(st, "acts", env.acts_source)
    return f"armed ({text}) layers={n} experts={experts} acts={env.acts_source} min_t={env.min_t} limit={env.limit:g}"


def _worst(best: Tuple[float, Any], val: float, what: Any) -> Tuple[float, Any]:
    return (val, what) if val > best[0] else best


@step("layers", 900)
def s_layers(env, st) -> str:
    limit = env.limit
    cells, forced_fail, cells_fail, layers_fail, nf = 0, 0, 0, 0, 0
    fail_layers: List[int] = []
    worst_g: Tuple[float, Any] = (0.0, None)
    worst_l: Tuple[float, Any] = (0.0, None)
    worst_gl: Tuple[float, Any] = (0.0, None)
    bad_grouped: List[Tuple[int, int, Any, Any, Any]] = []
    first_fail: Optional[str] = None
    for L in env.layers:
        h, ids, w = env.acts(L, 64)
        env.poison("zero")                          # once per layer, like the production buffer reset between layers
        ref64 = env.ref(L, h, ids, w)
        toks: List[str] = []
        layer_fail = False
        for T in env.rows:
            hs, iss, ws = h[:T], ids[:T], w[:T]
            l = env.run_lookup(L, hs, iss, ws)                # lookup FIRST so the grouped call of the SAME cell sees its own rows count (a mixed rows order is the rounds step's job)
            g = env.run_grouped(L, hs, iss, ws)
            cg, cl, cgl = compare(g, ref64[:T]), compare(l, ref64[:T]), compare(g, l)
            cells += 1
            forced = 0 if T >= env.min_t else 1
            g_ok, l_ok = verdict(cg, limit), verdict(cl, limit)
            nf += cg["nonfinite"]
            worst_g = _worst(worst_g, cg["rel_tok_max"], (L, T))
            worst_l = _worst(worst_l, cl["rel_tok_max"], (L, T))
            worst_gl = _worst(worst_gl, cgl["rel_tok_max"], (L, T))
            toks.append(f"{T}:g{cg['rel_tok_max']:.1e}/l{cl['rel_tok_max']:.1e}/gl{cgl['rel_tok_max']:.1e}")
            if forced and not g_ok:                     # only the metric + the FINDING line, never the step result
                forced_fail += 1
            if not g_ok:
                emit(f"{TAG} FINDING layer={L} rows={T} path=grouped rel={cg['rel_tok_max']:.1e} maxabs={cg['maxabs']:.1e} nonfinite={cg['nonfinite']} worst_tok={cg['worst_tok']} forced={forced}")
                if forced == 0:                                 # a sub-min_t cell only reports (forced=1), it never decides the step
                    cells_fail += 1
                    layer_fail = True
                    bad_grouped.append((L, T, h, ids, w))
                    if first_fail is None:
                        first_fail = f"layer={L} rows={T} path=grouped rel={cg['rel_tok_max']:.1e} (limit {limit:g})"
            if not l_ok:
                emit(f"{TAG} FINDING layer={L} rows={T} path=lookup rel={cl['rel_tok_max']:.1e} maxabs={cl['maxabs']:.1e} nonfinite={cl['nonfinite']} worst_tok={cl['worst_tok']} forced={forced}")
                cells_fail += 1                                 # a lookup cell counts at EVERY T (sub-min_t too)
                layer_fail = True
                if first_fail is None:
                    first_fail = f"layer={L} rows={T} path=lookup rel={cl['rel_tok_max']:.1e} (limit {limit:g})"
            if forced == 0 and cgl["rel_tok_max"] > env.gl_warn:
                emit(f"{TAG} WARN layer={L} rows={T} grouped-vs-lookup rel={cgl['rel_tok_max']:.1e}")
        emit(f"{TAG} detail layer={L} {'ok' if not layer_fail else 'FAIL'} rows=" + " ".join(toks))
        if layer_fail:
            layers_fail += 1
            fail_layers.append(L)
    metric(st, "layers_fail", layers_fail)
    metric(st, "cells_fail", cells_fail)
    metric(st, "forced_fail", forced_fail)
    metric(st, "worst_g_rel", round(worst_g[0], 6))
    metric(st, "worst_l_rel", round(worst_l[0], 6))
    metric(st, "worst_gl", round(worst_gl[0], 6))
    for L, T, h, ids, w in bad_grouped[:6]:
        attribute(env, L, h, ids, w, T, emit, "layers", limit)
    if cells_fail:
        raise StepFail(f"{cells_fail} production cell(s) failed in layers [{','.join(str(x) for x in fail_layers[:8])}] first: {first_fail}")
    return (f"layers={len(env.layers)} cells={cells} worst grouped rel={worst_g[0]:.1e} (layer {worst_g[1][0]} rows {worst_g[1][1]}) "
            f"worst lookup rel={worst_l[0]:.1e} worst g-vs-l={worst_gl[0]:.1e} nonfinite={nf}")


@step("rounds", 1200)
def s_rounds(env, st) -> str:
    import torch
    limit = env.limit
    layers = list(env.layers)
    Rs = range(env.rounds)
    T_of = lambda R: env.round_rows[R % len(env.round_rows)]  # noqa: E731
    tol = env.stale_tol
    A: Dict[Tuple[int, int], Any] = {}
    M: Dict[Tuple[int, int], Any] = {}
    B: Dict[Tuple[int, int], Any] = {}
    C: Dict[Tuple[int, int], Any] = {}
    calls = 0

    def one_pass(dst: Dict[Tuple[int, int], Any], poison_mode: Optional[str], only: Optional[List[int]] = None, mixed: bool = False) -> None:
        nonlocal calls
        prev: Optional[Tuple[int, Any, Any, Any, int]] = None       # (Lp, hp, idsp, wp, Tp) -- the previous cell of THIS pass
        for R in Rs:
            if only is not None and R not in only:
                continue
            T = T_of(R)
            env.rnd = R
            for L in layers:
                h, ids, w = env.acts(L, 64, R)
                if mixed and prev is not None:                      # the lookup path shares wk.xin/inter/out: touch the buffers at a DIFFERENT rows count first
                    Lp, hp, idsp, wp, Tp = prev
                    Tm = 16 if T != 16 else Tp
                    env.run_lookup(Lp, hp[:Tm], idsp[:Tm], wp[:Tm])  # result discarded on purpose -- only the buffer state matters
                    calls += 1
                if poison_mode:
                    env.poison(poison_mode)
                dst[(R, L)] = env.run_grouped(L, h[:T], ids[:T], w[:T]).clone()   # clone: nothing may overwrite it later
                calls += 1
                prev = (L, h, ids, w, T)
    last_round = max(Rs) if env.rounds else 0
    one_pass(A, None)                                        # dirty: the production sequence, buffers carry over layer to layer
    one_pass(M, None, mixed=True)                            # mixed: same order, but a lookup at another rows count before every grouped call
    one_pass(B, "zero")                                      # clean: zeroed working buffers before EVERY call
    one_pass(C, "nan", sorted({0, last_round}))             # nan: NaN buffers, round 0 and the last round only
    bad: List[Tuple[int, int, int, Any, Any, Any]] = []
    stale = 0
    worst = (0.0, None)
    nf = 0
    first_fail: Optional[str] = None
    for L in layers:                                          # layer-major: the raw weights of one layer load only once on the real card
        round_fails = 0
        worst_rel = 0.0
        for R in Rs:
            T = T_of(R)
            h, ids, w = env.acts(L, 64, R)
            g = A[(R, L)]
            c = compare(g, env.ref(L, h, ids, w)[:T])
            ok = verdict(c, limit)
            if not ok:
                emit(f"{TAG} FINDING round={R} layer={L} rows={T} rel={c['rel_tok_max']:.1e} maxabs={c['maxabs']:.1e} nonfinite={c['nonfinite']} worst_tok={c['worst_tok']}")
                if first_fail is None:
                    first_fail = f"round={R} layer={L} rows={T} rel={c['rel_tok_max']:.1e}"
            vs_clean = _maxdiff(torch, A[(R, L)], B[(R, L)])
            vs_mixed = _maxdiff(torch, A[(R, L)], M[(R, L)])
            vs_nan = _maxdiff(torch, A[(R, L)], C[(R, L)]) if (R, L) in C else 0.0
            for vs_name, md in (("mixed", vs_mixed), ("clean", vs_clean), ("nan", vs_nan)):
                if md > tol:                                      # tol = --stale-tol, default 0 -> bit-equal
                    emit(f"{TAG} FINDING STALE round={R} layer={L} rows={T} vs={vs_name} maxdiff={md:.1e}")
                    if first_fail is None:
                        first_fail = f"round={R} layer={L} rows={T} stale vs {vs_name}"
                    stale += 1
            cell_bad = (not ok) or vs_clean > tol or vs_mixed > tol or vs_nan > tol
            if cell_bad:
                round_fails += 1
                bad.append((R, L, T, h, ids, w))
            worst_rel = max(worst_rel, c["rel_tok_max"])
            nf += c["nonfinite"]
            worst = _worst(worst, c["rel_tok_max"], (R, L))
        emit(f"{TAG} detail rounds layer={L} {'ok' if round_fails == 0 else 'FAIL'} rounds={env.rounds} worst_rel={worst_rel:.1e}")
    metric(st, "rounds", env.rounds)
    metric(st, "calls", calls)
    metric(st, "rounds_fail", len(bad))
    metric(st, "stale", stale)
    for R, L, T, h, ids, w in bad[:6]:
        attribute(env, L, h, ids, w, T, emit, f"round{R}", limit)
    if bad:
        raise StepFail(f"{len(bad)} round cell(s) failed ({stale} stale) first: {first_fail}")
    return (f"rounds={env.rounds} layers={len(layers)} calls={calls} rows={'/'.join(str(T_of(R)) for R in Rs)} "
            f"worst rel={worst[0]:.1e} (round {worst[1][0]} layer {worst[1][1]}) dirty==clean==nan==mixed (tol {tol:g})")


def _maxdiff(torch, a, b) -> float:  # noqa: N803
    d = (a.float() - b.float()).abs()
    d = d[torch.isfinite(d)]
    return float(d.max()) if d.numel() else 0.0


@step("experts", 900)
def s_experts(env, st) -> str:
    """Single-expert sweep per layer + the pack boundaries: the layer's most frequent expert placed in exactly 1/7/8/9/16/17/63/64 rows -- that hits the pack split at 8 / 16 / multiples."""
    import torch
    limit = env.limit
    pack_c = (1, 7, 8, 9, 16, 17, 63, 64)
    checked = fails = 0
    worst: Tuple[float, Any] = (0.0, None)
    first_fail: Optional[str] = None
    for L in env.layers:
        h, ids, w = env.acts(L, 64)
        neg = torch.full_like(ids, -1)
        checked_layer = 0
        fail_layer = 0
        lines = 0
        worst_e, worst_rel, worst_lanes = None, 0.0, 0
        for e in env.held(L):
            lanes = int((ids == e).sum())
            if lanes == 0:
                continue
            ids_e = torch.where(ids == e, ids, neg)
            g = env.run_grouped(L, h, ids_e, w)
            r = env.ref(L, h, ids_e, w)
            c = compare(g, r)
            checked += 1
            checked_layer += 1
            if c["rel_tok_max"] > worst_rel:
                worst_e, worst_rel, worst_lanes = e, c["rel_tok_max"], lanes
            worst = _worst(worst, c["rel_tok_max"], (L, e))
            if not verdict(c, limit):
                fails += 1
                fail_layer += 1
                if lines < 10:                                    # max 10 FINDING lines per layer, the rest is only counted
                    emit(f"{TAG} FINDING EXPERT layer={L} rows=64 expert={e} lanes={lanes} rel={c['rel_tok_max']:.1e} nonfinite={c['nonfinite']}")
                lines += 1
                if first_fail is None:
                    first_fail = f"layer={L} expert={e} lanes={lanes} rel={c['rel_tok_max']:.1e}"
        emit(f"{TAG} detail experts layer={L} {'ok' if fail_layer == 0 else 'FAIL'} n={checked_layer} worst_expert={worst_e} rel={worst_rel:.1e} lanes={worst_lanes}")
        # pack boundaries: the MOST FREQUENT held expert of this layer, placed in exactly c rows (lane 0), w = 1 there, rows without a run stay -1
        top = max(env.held(L), key=lambda x: int((ids == x).sum()))
        for cn in pack_c:
            T = max(cn, env.min_t) if cn < env.min_t else cn
            ids_c = torch.full((T, env.K), -1, dtype=torch.int32)
            ids_c[:cn, 0] = top
            w_c = torch.zeros(T, env.K, dtype=torch.float32)
            w_c[:cn, 0] = 1.0
            g = env.run_grouped(L, h[:T], ids_c, w_c)
            r = env.ref(L, h[:T], ids_c, w_c)
            c = compare(g, r)
            checked += 1
            checked_layer += 1
            worst = _worst(worst, c["rel_tok_max"], (L, top))
            if not verdict(c, limit):
                fails += 1
                fail_layer += 1
                emit(f"{TAG} FINDING PACK layer={L} expert={top} lanes={cn} rows={T} rel={c['rel_tok_max']:.1e} nonfinite={c['nonfinite']}")
                if first_fail is None:
                    first_fail = f"layer={L} pack lanes={cn} rel={c['rel_tok_max']:.1e}"
    metric(st, "experts_checked", checked)
    metric(st, "experts_fail", fails)
    if fails:
        raise StepFail(f"{fails} expert cell(s) failed first: {first_fail}")
    return f"layers={len(env.layers)} experts={checked} worst rel={worst[0]:.1e} (layer {worst[1][0]} expert {worst[1][1]})"


@step("graph", 600)
def s_graph(env, st) -> str:
    """The production form: ONE graph per rows-count over ALL layers on the SAME static buffers, replayed round after round. Checked twice: vs the fp32 ref AND bitwise vs the eager sequence
    (poison zero, then sequential run_grouped on the same data) -- a capture/replay state effect shows up in the second comparison."""
    import torch
    tol = env.stale_tol
    limit = env.limit
    Tset = tuple(t for t in (64, 48, 32) if t >= env.min_t)
    if not Tset:
        return "skipped (no rows count >= min_t)"
    try:
        env.graph_round(Tset[0], env.layers[:1]).close()
    except NotImplementedError as exc:
        return f"skipped ({exc or 'no graph_round on this env'})"
    fails = 0
    worst_all = 0.0
    first_fail: Optional[str] = None
    for T in Tset:
        gr = env.graph_round(T, env.layers)
        worst_rel = 0.0
        try:
            for R in range(env.rounds):
                datas = []
                for i, L in enumerate(env.layers):
                    h, ids, w = env.acts(L, 64, R)
                    gr.inputs[0][i].copy_(h[:T])
                    gr.inputs[1][i].copy_(ids[:T])
                    gr.inputs[2][i].copy_(w[:T])
                    datas.append((L, h, ids, w))
                gr.replay()
                outs = gr.outs.clone()
                env.poison("zero")                                # the eager reference on the SAME data, buffers freshly zeroed
                eager = [env.run_grouped(L, h[:T], ids[:T], w[:T]).clone() for (L, h, ids, w) in datas]
                for i, (L, h, ids, w) in enumerate(datas):
                    c = compare(outs[i], env.ref(L, h[:T], ids[:T], w[:T]))
                    worst_rel = max(worst_rel, c["rel_tok_max"])
                    if not verdict(c, limit):
                        fails += 1
                        emit(f"{TAG} FINDING GRAPH round={R} layer={L} rows={T} vs=ref rel={c['rel_tok_max']:.1e} maxabs={c['maxabs']:.1e} nonfinite={c['nonfinite']} worst_tok={c['worst_tok']}")
                        if first_fail is None:
                            first_fail = f"rows={T} round={R} layer={L} vs=ref rel={c['rel_tok_max']:.1e}"
                    md = _maxdiff(torch, outs[i], eager[i])
                    if md > tol:
                        fails += 1
                        emit(f"{TAG} FINDING GRAPH round={R} layer={L} rows={T} vs=eager maxdiff={md:.1e}")
                        if first_fail is None:
                            first_fail = f"rows={T} round={R} layer={L} vs=eager maxdiff={md:.1e}"
        finally:
            gr.close()
        worst_all = max(worst_all, worst_rel)
        emit(f"{TAG} detail graph rows={T} {'ok' if fails == 0 else 'FAIL'} rounds={env.rounds} layers={len(env.layers)} worst_rel={worst_rel:.1e}")
    metric(st, "graph_fail", fails)
    if fails:
        raise StepFail(f"{fails} graph cell(s) failed first: {first_fail}")
    return f"graph rows={'/'.join(str(t) for t in Tset)} rounds={env.rounds} layers={len(env.layers)} worst rel={worst_all:.1e}"


@step("amp", 300)
def s_amp(env, st) -> str:
    limit = env.limit
    pick = list(env.layers[::6])
    if env.layers and env.layers[-1] not in pick:
        pick.append(env.layers[-1])
    fails: List[str] = []
    per_amp: Dict[float, Tuple[float, float]] = {}
    first_fail: Optional[str] = None
    for a_i in env.amps:
        per_amp[a_i] = (0.0, 0.0)
    for L in pick:
        for a_i in env.amps:
            h, ids, w = env.acts(L, 64, 0, a_i)
            g = env.run_grouped(L, h, ids, w)
            l = env.run_lookup(L, h, ids, w)
            ref = env.ref(L, h, ids, w)
            cg, cl = compare(g, ref), compare(l, ref)
            g_ok, l_ok = verdict(cg, limit), verdict(cl, limit)
            wg, wl = per_amp[a_i]
            per_amp[a_i] = (max(wg, cg["rel_tok_max"]), max(wl, cl["rel_tok_max"]))
            if not g_ok and l_ok:
                emit(f"{TAG} FINDING AMP layer={L} amp={a_i:g} K1-only rel={cg['rel_tok_max']:.1e} nonfinite={cg['nonfinite']}")
                fails.append(f"layer={L} amp={a_i:g}")
                if first_fail is None:
                    first_fail = f"layer={L} amp={a_i:g} rel={cg['rel_tok_max']:.1e}"
            elif not g_ok and not l_ok:
                emit(f"{TAG} WARN AMP layer={L} amp={a_i:g} both paths fail (range saturates both) g={cg['rel_tok_max']:.1e} l={cl['rel_tok_max']:.1e}")
    metric(st, "amp_fail", len(fails))
    metric(st, "amp_worst_g", round(max((v[0] for v in per_amp.values()), default=0.0), 6))
    if fails:
        raise StepFail(f"{len(fails)} amp cell(s) failed first: {first_fail} ({','.join(fails[:6])})")
    return "amps " + " ".join(f"a{a:g}:g{per_amp[a][0]:.1e}/l{per_amp[a][1]:.1e}" for a in env.amps)


# step 4: reuse


# =====================================================================================================================================
# the runner
# =====================================================================================================================================
def summary_line(card: str, result: str, st: Dict[str, Any], failed: Optional[str]) -> str:
    m = st.get("m", {})
    nums = " ".join(f"{k}={v}" for k, v in m.items())
    return f"{TAG} SUMMARY card={card} result={result}" + (f" failed={failed}" if failed else "") + (f" {nums}" if nums else "")


def run_card(card: str, env: Any, say: Callable[[str], None], steps=None, xid_fn: Callable[[], int] = dmesg_xids, deadline_scale: float = 1.0,
             deadline_at: Optional[float] = None) -> str:
    """-> 'PASS' | 'FAIL' | 'XID' | 'TIMEOUT'. Unlike G0 a FAIL does NOT end the card: all remaining steps still run (the diagnosis wants every finding); the result is FAIL when ANY step failed.
    A SIGALRM timeout counts as that step's FAIL and the card continues while the total time lasts. An Xid and the total deadline end the card as in G0."""
    st: Dict[str, Any] = {}
    steps = STEPS if steps is None else steps
    xid0 = xid_fn()

    def on_alarm(sig, frm):
        raise StepTimeout()
    signal.signal(signal.SIGALRM, on_alarm)
    result, failed = "PASS", None
    try:
        for name, secs, fn in steps:
            if deadline_at is not None and time.time() > deadline_at:
                say(f"{TAG} step={name} card={card} FAIL total time exceeded")
                result, failed = "TIMEOUT", name
                break
            if hasattr(env, "step_name"):
                env.step_name = name
            t0 = time.perf_counter()
            why, detail = None, ""
            limit = max(1, int(round(secs * deadline_scale))) if deadline_scale < 1 else int(secs * deadline_scale)
            signal.alarm(limit)
            try:
                detail = fn(env, st)
            except StepFail as exc:
                why = str(exc)
            except StepTimeout:
                why = f"step longer than its deadline of {limit} s"
            except Exception as exc:  # noqa: BLE001
                fr = traceback.extract_tb(exc.__traceback__)[-1]
                why = f"{type(exc).__name__}: {exc} (at {os.path.basename(fr.filename)}:{fr.lineno} in {fr.name})"
            finally:
                signal.alarm(0)
            ms = (time.perf_counter() - t0) * 1e3
            xids = xid_fn() - xid0
            if xids > 0:
                say(f"{TAG} step={name} card={card} FAIL {xids} new Xid line(s) in dmesg (abort of ALL cards) (ms={ms:.0f})")
                result, failed = "XID", name
                break
            if why is None:
                say(f"{TAG} step={name} card={card} ok {detail} (ms={ms:.0f})")
            else:
                say(f"{TAG} step={name} card={card} FAIL {why} (ms={ms:.0f})")
                result, failed = "FAIL", name              # NO break here (the difference against G0): the remaining steps still run
    finally:
        if env is not None and hasattr(env, "close"):
            try:
                env.close()
            except Exception as exc:  # noqa: BLE001
                say(f"{TAG} step=cleanup card={card} FAIL env.close: {type(exc).__name__}: {exc}")
                if result == "PASS":
                    result, failed = "FAIL", "cleanup"
    say(summary_line(card, result, st, failed))
    say(f"{TAG} CARD card={card} {'PASS' if result == 'PASS' else 'FAIL'}")
    return result


def _term(sig, frm):
    raise SystemExit(f"{TAG} RESULT FAIL interrupted by signal {sig} (own cleanup only)")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--exp-path", default=None, help="formhp_v100_experts.py (loaded by path; never an import of flliper)")
    ap.add_argument("--cards", default=DEFAULT_CARDS, help="name=BDF,... serial (default only r3)")
    ap.add_argument("--dry-run", action="store_true", help="fake env on the CPU, no GPU")
    ap.add_argument("--fault", default=None, help="dry-run only: NAME[:ARG...] -- must turn the result into FAIL at its step (unknown NAME -> exit 2)")
    ap.add_argument("--no-final", action="store_true", help="no RESULT line (the wrapper aggregates the cards)")
    ap.add_argument("--max-used-mib", type=int, default=200)
    ap.add_argument("--preflight-only", action="store_true", help="only the pre-flight reading per card (pure NVML, no context), then exit 0 / 1")
    ap.add_argument("--only", default=None, help="comma list of step names (default all)")
    ap.add_argument("--total-s", type=float, default=None, help="total time budget of this run (exit 124 when a step would start after it)")
    ap.add_argument("--deadline-scale", type=float, default=1.0, help="multiplies every step deadline (the tests use a small one to cut a hanging step)")
    ap.add_argument("--limit", type=float, default=LIMITS["rel"], help="rel tolerance grouped-vs-reference (the boot check's figure)")
    ap.add_argument("--gl-warn", type=float, default=LIMITS["gl_warn"], help="grouped-vs-lookup threshold: a WARNING only, never a FAIL")
    ap.add_argument("--rows", default="8,16,32,48,64", help="comma list of token counts T the steps sweep (ascending)")
    ap.add_argument("--layers", default=None, help="layers to walk: comma list or a-b range (default: all of the env); unknown number -> exit 2")
    ap.add_argument("--rounds", type=int, default=6, help="number of decode rounds of the reuse probe (step rounds)")
    ap.add_argument("--round-rows", default="64,48,32,64,64,64", help="T per round of the reuse probe (cycled when --rounds is longer)")
    ap.add_argument("--amps", default="1,8,64", help="comma list of activation amplitudes for the amp step")
    ap.add_argument("--stale-tol", type=float, default=0.0, help="tolerance of the bitwise STALE checks (0 = bit-equal); bigger values mute small carried-over differences")
    ap.add_argument("--acts-dir", default=None, help="directory of captured activation tensors (later steps)")
    ap.add_argument("--ckpt", default=None, help="checkpoint for the fp32 reference bits (later steps)")
    ap.add_argument("--experts-per-layer", type=int, default=96, help="experts the real MoE layer routes over")
    ap.add_argument("--assign", default=None, help="held-expert assignment: hot | json:<file>")
    ap.add_argument("--fake-layers", type=int, default=6, help="dry-run only: layers of the fake env")
    ap.add_argument("--fake-experts", type=int, default=8, help="dry-run only: held experts per fake layer")
    ap.add_argument("--fake-foreign-mib", type=int, default=0, help="dry-run only: MiB another process holds on the fake card (pre-flight FAILs above --max-used-mib)")
    a = ap.parse_args(argv)
    if a.fault and not a.dry_run:
        print(f"{TAG} RESULT FAIL --fault needs --dry-run")
        return EXIT_NOSTART
    fname = (a.fault or "").partition(":")[0]
    if fname and fname not in FAULTS:
        print(f"{TAG} RESULT FAIL unknown --fault {fname} (known: {', '.join(FAULTS)})")
        return EXIT_NOSTART
    if not a.dry_run and not a.exp_path:
        print(f"{TAG} RESULT FAIL --exp-path is required without --dry-run (path to formhp_v100_experts.py, loaded by path)")
        return EXIT_NOSTART
    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGPIPE):
        signal.signal(s, _term)
    cards = [tuple(x.split("=", 1)) for x in a.cards.split(",") if x]
    steps = [s for s in STEPS if not a.only or s[0] in a.only.split(",")]
    deadline_at = None if a.total_s is None else time.time() + a.total_s
    say = lambda m: print(m, flush=True)  # noqa: E731
    results: Dict[str, str] = {}
    foreign = max(a.fake_foreign_mib, 500) if fname == "foreign" else a.fake_foreign_mib
    for name, bdf in cards:
        try:
            # the pre-flight reads BEFORE the env exists: Real(...) opens the CUDA context, which is OURS and no reason to refuse the card
            try:
                used = measure_before_context(bdf, a.dry_run, foreign)
                bad = (f"PREFLIGHT used={used:.0f} MiB (before context, NVML v2) limit={a.max_used_mib} FAIL: another process holds VRAM -- nothing touched"
                       if used > a.max_used_mib else None)
            except Exception as exc:  # noqa: BLE001
                bad = f"cannot read the used memory ({type(exc).__name__}: {exc}) -- nothing touched"
            if bad:
                say(f"{TAG} step=preflight card={name} FAIL {bad}")
                say(summary_line(name, "FAIL", {}, "preflight"))
                results[name] = "FAIL"
                continue
            say(f"{TAG} step=preflight card={name} ok PREFLIGHT used={used:.0f} MiB (before context, NVML v2) limit={a.max_used_mib} ok (driver-reserved memory not counted)")
            if a.preflight_only:
                results[name] = "PASS"
                continue
            env = make_env(a, bdf, name)
            err = configure(env, a)
            if err:
                print(f"{TAG} RESULT FAIL {err}")
                return EXIT_NOSTART
            try:                                                # information only, no limit: what our own context costs
                say(f"{TAG} info card={name} CONTEXT overhead={env.nvml_used_mib() - used:.0f} MiB (after context, no limit)")
            except Exception as exc:  # noqa: BLE001
                say(f"{TAG} info card={name} CONTEXT overhead unreadable ({type(exc).__name__}: {exc})")
            if fname == "hang":
                orig = steps[0]
                steps = [(orig[0], orig[1], lambda e, s, _o=orig[2]: (time.sleep(30), _o(e, s))[1])] + steps[1:]
            res = run_card(name, env, say, steps, xid_fn=env.dmesg, deadline_scale=a.deadline_scale, deadline_at=deadline_at)
        except SystemExit:
            raise
        except Exception as exc:  # noqa: BLE001
            say(f"{TAG} step=setup card={name} FAIL {type(exc).__name__}: {exc}")
            say(summary_line(name, "FAIL", {}, "setup"))
            res = "FAIL"
        results[name] = res
        if res in ("XID", "TIMEOUT"):
            break
    verdict_ = "XID" if "XID" in results.values() else "TIMEOUT" if "TIMEOUT" in results.values() else "PASS" if all(v == "PASS" for v in results.values()) else "FAIL"
    if not a.no_final:
        print(f"{TAG} RESULT {verdict_}", flush=True)
    return {"PASS": EXIT_PASS, "FAIL": EXIT_FAIL, "XID": EXIT_XID, "TIMEOUT": EXIT_TIMEOUT}[verdict_]


if __name__ == "__main__":
    sys.exit(main())
