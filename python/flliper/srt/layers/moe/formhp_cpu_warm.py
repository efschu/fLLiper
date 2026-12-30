# SPDX-License-Identifier: Apache-2.0
"""formhp-cpuwarm-1026: the CPU tier's next-layer warm-up (Basalt's CpuWarm), Python side.

While the 5090 runs layer l+1's dense part (~180 us per layer, the CPU tier idles), the CPU tier's pool workers apply layer
l+1's router to layer l's FFN input (the rows of the door request they just served), take every token's top k, and read
the likeliest CPU-held experts of layer l+1 into their CCD's L3. Mechanics, deviations from Basalt and the measurement are
in ``csrc/formhp_nvfp4_avx2.cpp`` (search ``formhp-cpuwarm-1026``); Basalt: jesdga95/basalt @ 5ef17e2 (MIT),
src/core/verify.cpp:73-300 + 3957-3969, src/kernels/cpu/pool.cpp:367-399, src/core/verify.cpp:312-340 (router_int8).

Here: the int8 router tables (Basalt's router_int8: one fp32 scale per 32 values, round to nearest), the read budget
(``max_sel`` from the L3 size per CCD and the expert size -- no rig constant), the boot self-test with its one named line
``FORMHP-CPU-WARM on|fallback=off``, and the interval line ``FORMHP-CPU-WARM`` (hits / misses / saved us per decode window)
that FORMHP-GRAPHCLOCK emits next to its own line.

formhp-cputuer-1027 (the warm-up came too late: formb69 pred_rate 0.39-0.59 but read_done 0.07-0.23 and
hit_rate 0.07-0.19, router_us 78-86 of a ~150-200 us gap between two requests):

* the job of layer l+1 is LAUNCHED AT THE ENTRY of layer l's request; its predictor runs on PREDICTOR THREADS (free SMT
  siblings of the worker cores, ``FLLIPER_FORMHP_CPU_WARM_PRED_THREADS``, default 4) while layer l computes, so the reads start
  the moment the run ends (two job slots alternate; the run does not stop the predictor, the next request does);
* ``split`` read = each pool (CCD) reads exactly the rows it computes: the stealing run now has one claim queue per pool over
  the rows ``pool_bounds`` gives it (own queue first, then stealing), so a byte is read once and computed where it sits in L3
  (before, split saved -7 us/expert and the boot chose per_ccd: every expert read into BOTH L3s, 137 instead of 85 us/expert);
* free places after the router's picks go to the CPU rows of the layer's previous request (temporal reuse), and the line
  measures it (recur_rate / recur_miss / recent_hit).

Env: ``FLLIPER_FORMHP_CPU_WARM`` (default on), ``FLLIPER_FORMHP_CPU_WARM_MAX`` (experts read per job, 0 = auto from L3),
``FLLIPER_FORMHP_CPU_WARM_PRED_THREADS`` (default 4, 0 = the pool workers predict after the run).

formhp-e1-cpuwarm-1103 (Paket E1, E; review forward-paketplan-v3-review-1103.md H-2): three
steps further toward Basalt's CpuWarm (``Basalt`` @ b9f9b125, MIT):

* the predictor's router in **4 bit** (Basalt src/core/verify.cpp:74-79 struct CpuWarm and router_codes 316-366: one fp32 scale
  ``d = amax / 7`` per 32 values, value i in the low nibble of byte i, value i + 16 in its high nibble, code + 8) -- half the bytes of
  the int8 copy per job (DRAM and L3 footprint of the scoring; measured on this rig: the SAME scoring time, the scoring is
  compute-bound). ``FLLIPER_FORMHP_CPU_WARM_ROUTER_BITS`` (default 4 = 4 bit unless measured worse; 8 = the int8 copy): the
  install measures the top-k agreement of BOTH tables with the fp32 router on the real routers and keeps 4 bit only while
  ``agree4 >= agree8 - AGREE_MARGIN`` (0.02), else the int8 copy BY NAME; both values in the ON line (review E1 (2): on random
  routers 0.92 vs 0.996 -- a worse prediction is a read nobody requests). ``_ROUTER_FORCE=1`` keeps the configured width
  regardless (an A/B boot of the 4-bit path);
* ``sel_eff`` -- the experts a job reads -- from the MEASURED gap (p75 over a period of the reads' start -> the next request, jobs
  whose selection was not ready excluded) and the reads' own time per expert, within [1, max_sel] (max_sel stays the L3 cap);
  ``FLLIPER_FORMHP_CPU_WARM_GAP_SEL`` (default on);
* the recent fill only while its picks are requested at least as often per pick as the router's, else they are shadow picks
  (selected and accounted, never read); ``FLLIPER_FORMHP_CPU_WARM_RECENT_GATE`` (default on). Period ``_ADAPT_JOBS`` (512 gap
  samples), ``_ADAPT_MIN`` (64 picks of each kind per recent decision).

Booked and decided in C++ at the door's request entry (the request's critical path: one clock read + one float per request,
the decision ~5-10 us per 512 samples, measured as ``adapt_us`` in the e1 part and the FEATURE-EFFECT line); the scheduler thread
pays only the interval line it already wrote plus one FEATURE-EFFECT ``cpu-warm-e1`` observation. PRECISION: the estimator only chooses which weight bytes are LOADED into a sink; every layer computes
its real top k with the checkpoint's weights (pinned bit-identical in test_formhp_e1_cpuwarm_1103.py).

formhp-doorspin-1027: the predictor threads do not idle-spin (``pred_spin_us=0`` in the line, csrc ``Warm::pred_spin_ns``): they
sleep after their job and the next request's entry wakes them; ``formhp_warm_pred_spin`` sets another value for an A/B.
"""

from __future__ import annotations

import ctypes
import logging
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple  # noqa: F401

import numpy as np
import torch

logger = logging.getLogger(__name__)

#: csrc kWarmMaxSel / kWarmMaxTok / kWarmMaxK
MAX_SEL, MAX_TOK, MAX_K = 16, 16, 16
#: WS_* order of csrc formhp_warm_stats
STAT_NAMES = (
    "jobs", "skip_busy", "windows", "warm_reqs", "items", "hit_full", "hit_part", "cut", "miss", "sel", "wasted",
    "router_ns", "read_ns", "read_jobs", "bytes", "rn", "rx1", "rx2", "ry", "rx1x1", "rx2x2", "rx1x2", "rx1y", "rx2y",
    "orphan", "max_sel", "enabled",
    # formhp-cputuer-1027
    "pred_jobs", "sel_run_end", "recur", "recur_miss", "recent_sel", "recent_hit", "pred_threads", "split",
    # formhp-cascadegrow-1027 (f): the round-time control
    "ctl", "ctl_on", "ctl_gain_us", "ctl_decide_on", "ctl_decide_off", "ctl_rounds_on", "ctl_rounds_off",
    # formhp-e1-cpuwarm-1103
    "router_bits", "sel_eff", "gap_us", "texp_us", "gap_n", "gap_zero", "adapt", "recent_on", "recent_shadow", "recent_req",
    "recent_shadow_req", "router_sel", "router_req", "recent_decide_on", "recent_decide_off", "gap_sel_on", "rgate_on",
    "prec_recent", "prec_router", "adapt_ns",
    # v100-1224: no launch for a layer none of whose experts lies on the CPU
    "none_on_cpu",
)
#: gauges (not interval deltas)
GAUGES = ("max_sel", "enabled", "pred_threads", "split", "ctl", "ctl_on", "ctl_gain_us",
          "router_bits", "sel_eff", "gap_us", "texp_us", "recent_on", "gap_sel_on", "rgate_on", "prec_recent", "prec_router")


def quantize_router(w: torch.Tensor):
    """Basalt's router_int8 for one layer: [E, H] (any float dtype) -> (int8 [E, H], fp32 [E, H/32]); d = amax/127 per 32."""
    w = w.detach().to("cpu", torch.float32)
    E, H = w.shape
    if H % 32:
        raise ValueError(f"router width {H} is not a multiple of 32")
    b = w.reshape(E, H // 32, 32)
    d = b.abs().amax(dim=2) / 127.0
    inv = torch.where(d > 0, 1.0 / d, torch.zeros_like(d))
    q = torch.round(b * inv.unsqueeze(2)).clamp_(-127, 127).to(torch.int8)
    return q.reshape(E, H).contiguous(), d.contiguous()


def quantize_router4(w: torch.Tensor):
    """formhp-e1-cpuwarm-1103: Basalt's 4-bit router codes for one layer (verify.cpp router_codes, CpuWarm layout): [E, H] (any
    float dtype) -> (uint8 [E, H/2], fp32 [E, H/32]); per 32 values d = amax / 7, c = clamp(round_half_even(v / d), -7, 7) + 8,
    value i (< 16) in the low nibble of byte i, value i + 16 in its high nibble. A PREDICTION ONLY (never a computed weight)."""
    w = w.detach().to("cpu", torch.float32)
    E, H = w.shape
    if H % 32:
        raise ValueError(f"router width {H} is not a multiple of 32")
    b = w.reshape(E, H // 32, 32)
    d = b.abs().amax(dim=2) / 7.0
    # Basalt divides (lrintf(v / d)); a multiply by 1/d could round a tie differently
    c = (torch.round(b / torch.where(d > 0, d, torch.ones_like(d)).unsqueeze(2)).clamp_(-7, 7) + 8).to(torch.uint8)
    q = c[:, :, :16] | (c[:, :, 16:] << 4)
    return q.reshape(E, H // 2).contiguous(), d.contiguous()


def dequant_router4(q: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    """The values the 4-bit codes stand for ([E, H] fp32) -- tests and the self-test's agreement check."""
    E, NB = d.shape
    b = q.reshape(E, NB, 16)
    lo = (b & 0x0F).to(torch.int16) - 8
    hi = (b >> 4).to(torch.int16) - 8
    return (torch.cat([lo, hi], dim=2).float() * d.unsqueeze(2)).reshape(E, NB * 32)


#: formhp-e1-cpuwarm-1103 (review E1 (2)): 4 bit stays only while its top-k agreement is at most this much below int8's
AGREE_MARGIN = 0.02


def router_force_from_env() -> bool:
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_CPU_WARM_ROUTER_FORCE.get())
    except Exception:  # noqa: BLE001
        return False


def router_bits_from_env() -> int:
    try:
        from flliper.srt.environ import envs

        return 8 if int(envs.FLLIPER_FORMHP_CPU_WARM_ROUTER_BITS.get()) == 8 else 4
    except Exception:  # noqa: BLE001 -- unit tests without the env registry
        return 4


def adapt_from_env() -> Tuple[int, int, int, int]:
    """formhp-e1-cpuwarm-1103: (gap_sel on, recent gate on, period in gap samples, min picks per recent decision)."""
    try:
        from flliper.srt.environ import envs

        return (int(bool(envs.FLLIPER_FORMHP_CPU_WARM_GAP_SEL.get())), int(bool(envs.FLLIPER_FORMHP_CPU_WARM_RECENT_GATE.get())),
                max(16, int(envs.FLLIPER_FORMHP_CPU_WARM_ADAPT_JOBS.get())), max(1, int(envs.FLLIPER_FORMHP_CPU_WARM_ADAPT_MIN.get())))
    except Exception:  # noqa: BLE001
        return (1, 1, 512, 64)


def l3_bytes_per_ccd(cpu: int = 0, sysfs: str = "/sys/devices/system/cpu") -> Optional[int]:
    try:
        with open(os.path.join(sysfs, f"cpu{cpu}", "cache", "index3", "size")) as f:
            s = f.read().strip().upper()
    except OSError:
        return None
    mult = {"K": 1 << 10, "M": 1 << 20, "G": 1 << 30}.get(s[-1:], 1)
    try:
        return int(s.rstrip("KMG")) * mult
    except ValueError:
        return None


def auto_max_sel(expert_bytes: int, l3: Optional[int]) -> int:
    """Experts one job reads into a CCD's L3: half the L3 (the other half keeps the run's own working set and the router
    rows), at least 1 (Basalt's one expert), at most the C++ cap."""
    if not l3 or expert_bytes <= 0:
        return 1
    return max(1, min(MAX_SEL, int(l3 // 2 // expert_bytes)))


def _bind(L) -> None:
    if getattr(L, "_formhp_warm_bound", False):
        return
    vp, ci = ctypes.c_void_p, ctypes.c_int
    L.formhp_warm_config.argtypes = [vp, vp, vp, vp, ci, ci, ci, ci, ci]
    L.formhp_warm_config.restype = ci
    L.formhp_warm_config_bits.argtypes = [vp, vp, vp, vp, ci, ci, ci, ci, ci, ci]   # formhp-e1-cpuwarm-1103
    L.formhp_warm_config_bits.restype = ci
    L.formhp_warm_set_adapt.argtypes = [vp, ci, ci, ci, ci]
    L.formhp_warm_set_adapt.restype = ci
    L.formhp_warm_test_force.argtypes = [vp, ci, ci]
    L.formhp_warm_test_force.restype = ci
    L.formhp_warm_test_adapt_sample.argtypes = [vp, ctypes.c_double, ctypes.c_double, ci, ci]
    L.formhp_warm_test_adapt_sample.restype = ci
    L.formhp_warm_set_rows.argtypes = [vp, vp]
    L.formhp_warm_set_rows.restype = ci
    L.formhp_warm_nstats.restype = ci
    L.formhp_warm_stats.argtypes = [vp, ctypes.POINTER(ctypes.c_double), ci]
    L.formhp_warm_stats.restype = ci
    L.formhp_warm_logits.argtypes = [vp, ci, vp, ci, vp]
    L.formhp_warm_logits.restype = ci
    L.formhp_warm_selftest.argtypes = [vp, ci, vp, ci, ctypes.c_uint64, ctypes.POINTER(ctypes.c_double), ci]
    L.formhp_warm_selftest.restype = ci
    L.formhp_warm_set_split.argtypes = [vp, ci]
    L.formhp_warm_set_split.restype = ci
    L.formhp_warm_halt.argtypes = [vp]
    L.formhp_warm_halt.restype = ci
    L.formhp_warm_reset_stats.argtypes = [vp]
    L.formhp_warm_reset_stats.restype = ci
    L.formhp_warm_set_predictor.argtypes = [vp, ctypes.POINTER(ci), ci]
    L.formhp_warm_set_predictor.restype = ci
    L.formhp_warm_pred_spin.argtypes = [vp, ci]   # formhp-doorspin-1027: predictor idle spin (us), < 0 = read
    L.formhp_warm_pred_spin.restype = ci
    L.formhp_warm_set_ctl.argtypes = [vp, ci, ci, ci, ci]
    L.formhp_warm_set_ctl.restype = ci
    L.formhp_warm_ctl_step.argtypes = [vp, ctypes.c_uint64]
    L.formhp_warm_ctl_step.restype = ci
    L.formhp_warm_test_hold_slot.argtypes = [vp, ci, ci]
    L.formhp_warm_test_hold_slot.restype = ci
    # formhp-hostleak-1027 test hooks: park a selecting participant at a program point, read a job slot's state
    L.formhp_warm_test_pause.argtypes = [vp, ci]
    L.formhp_warm_test_pause.restype = ci
    L.formhp_warm_test_paused.argtypes = [vp]
    L.formhp_warm_test_paused.restype = ci
    L.formhp_warm_test_job.argtypes = [vp, ci, ctypes.POINTER(ctypes.c_int64), ci]
    L.formhp_warm_test_job.restype = ci
    from flliper.srt.layers.moe.formhp_cpu_nvfp4_avx2 import ExpertRef  # noqa: PLC0415  (the C ABI struct, one definition)

    L.formhp_warm_build_check.argtypes = [vp, ctypes.POINTER(ExpertRef)]
    L.formhp_warm_build_check.restype = ci
    assert L.formhp_warm_nstats() == len(STAT_NAMES), "warm-up stats ABI drift"
    L._formhp_warm_bound = True


def warm_ctl_from_env() -> Tuple[int, int, int, int]:
    """formhp-cascadegrow-1027 (f): (enabled, rounds per probe block, blocks a decision holds, margin permille of the round
    time ON must save). FLLIPER_FORMHP_CPU_WARM_CTL (default 1 = the warm-up runs only while it shortens the round; 0 =
    always on), _CTL_BLOCK 24, _CTL_HOLD 8, _CTL_MARGIN_PERMILLE 10."""
    try:
        from flliper.srt.environ import envs

        return (int(bool(envs.FLLIPER_FORMHP_CPU_WARM_CTL.get())), max(2, int(envs.FLLIPER_FORMHP_CPU_WARM_CTL_BLOCK.get())),
                max(1, int(envs.FLLIPER_FORMHP_CPU_WARM_CTL_HOLD.get())),
                max(0, int(envs.FLLIPER_FORMHP_CPU_WARM_CTL_MARGIN_PERMILLE.get())))
    except Exception:  # noqa: BLE001 -- unit tests without the env registry
        return (1, 24, 8, 10)


def _rows_table(row_of) -> np.ndarray:
    a = row_of.detach().cpu().numpy() if isinstance(row_of, torch.Tensor) else row_of
    if not (isinstance(a, np.ndarray) and a.dtype == np.int32 and a.ndim == 2 and a.flags.c_contiguous):
        a = np.ascontiguousarray(np.asarray(a, dtype=np.int32))
    return a


class CpuWarm:
    """The adapter's warm-up: tables kept alive here (the C++ side holds raw pointers), install + self-test + stats."""

    def __init__(self, lib, adapter_handle: int, n_layers: int, n_pools: int = 1, n_ccd_l3: int = 1):
        _bind(lib)
        self.L, self.h, self.n_layers = lib, adapter_handle, n_layers
        self.n_pools, self.n_ccd_l3 = max(1, int(n_pools)), max(1, int(n_ccd_l3))
        self.on = False
        self.status: Dict[str, Any] = {"mode": "off", "line": ""}
        self._rq = self._rs = self._rows = None
        self.router_bits, self.router_mib, self.adapt = 0, 0.0, (0, 0, 0, 0)
        self.agree4 = self.agree8 = -1.0

    # -- install ----------------------------------------------------------------------------------------------------
    def install(self, routers: Sequence[torch.Tensor], row_of, *, topk: int, expert_bytes: int, max_sel: int = 0,
                worker_cpu: int = 0, selftest: bool = True, pred_cpus: Sequence[int] = (),
                router_bits: Optional[int] = None, router_force: Optional[bool] = None) -> Dict[str, Any]:
        """Quantise every layer's router, hand the tables to the adapter, run the boot self-test. One FORMHP-CPU-WARM line;
        any refusal leaves the warm-up OFF by name (the door runs exactly as before). ``router_bits`` None = env (default 4)."""
        try:
            return self._install(routers, row_of, topk=topk, expert_bytes=expert_bytes, max_sel=max_sel,
                                 worker_cpu=worker_cpu, selftest=selftest, pred_cpus=pred_cpus,
                                 router_bits=router_bits_from_env() if router_bits is None else int(router_bits),
                                 router_force=router_force_from_env() if router_force is None else bool(router_force))
        except Exception as exc:  # noqa: BLE001 -- the warm-up is an optimisation: a failure is a named fall-back
            return self._fallback(f"{type(exc).__name__}: {str(exc).strip()[:200]}")

    def _fallback(self, why: str) -> Dict[str, Any]:
        try:
            self.L.formhp_warm_config(self.h, None, None, None, self.n_layers, 1, 32, 1, 1)
        except Exception:  # noqa: BLE001
            pass
        self.on = False
        line = f"FORMHP-CPU-WARM fallback=off reason={why} (the door serves every request as before, no next-layer reads)"
        logger.warning(line)
        self.status = {"mode": "fallback", "reason": why, "line": line}
        return self.status

    def _config(self, routers, rows, E, H, topk, max_sel, bits) -> int:
        """formhp-e1-cpuwarm-1103: quantise every router at ``bits`` (4 = Basalt's codes, 8 = int8) and hand the tables over."""
        q = [(quantize_router4(r) if bits == 4 else quantize_router(r)) for r in routers]
        rq = torch.stack([a for a, _ in q]).contiguous()
        rs = torch.stack([b for _, b in q]).contiguous()
        rc = self.L.formhp_warm_config_bits(self.h, rq.data_ptr(), rs.data_ptr(), rows.ctypes.data, self.n_layers, E, H, topk,
                                            max_sel, bits)
        if rc == 0:
            self._rq, self._rs, self._rows, self.router_bits = rq, rs, rows, bits
            self.router_mib = (rq.numel() * rq.element_size() + rs.numel() * 4) / 2**20
        return rc

    def agreement(self, routers, topk: int, n_tok: int = 4, seed: int = 0) -> float:
        """Mean top-k overlap of the installed predictor (C logits) with the fp32 router on random rows (the self-test's (1))."""
        g = torch.Generator().manual_seed(seed)
        E, H = (int(v) for v in routers[0].shape)
        agree = []
        for layer in sorted({0, self.n_layers // 2, self.n_layers - 1}):
            x = torch.randn(n_tok, H, generator=g).to(torch.bfloat16).contiguous()
            out = torch.empty(n_tok, E, dtype=torch.float32)
            if self.L.formhp_warm_logits(self.h, layer, x.data_ptr(), n_tok, out.data_ptr()) != 0:
                return -1.0
            ref = x.to(torch.float32) @ routers[layer].detach().to("cpu", torch.float32).T
            k = min(topk, E)
            a, b = out.topk(k, dim=1).indices, ref.topk(k, dim=1).indices
            agree += [len(set(a[t].tolist()) & set(b[t].tolist())) / k for t in range(n_tok)]
        return float(np.mean(agree))

    def _install(self, routers, row_of, *, topk, expert_bytes, max_sel, worker_cpu, selftest, pred_cpus=(),
                 router_bits: int = 4, router_force: bool = False) -> Dict[str, Any]:
        if len(routers) != self.n_layers:
            return self._fallback(f"router layers {len(routers)} != door layers {self.n_layers}")
        if not 0 < topk <= MAX_K:
            return self._fallback(f"top-k {topk} outside 1..{MAX_K}")
        E, H = (int(v) for v in routers[0].shape)
        if any(tuple(r.shape) != (E, H) for r in routers):
            return self._fallback("routers of unequal shape")
        rows = _rows_table(row_of)
        if rows.shape != (self.n_layers, E):
            return self._fallback(f"residency table {rows.shape} != ({self.n_layers}, {E})")
        l3 = l3_bytes_per_ccd(worker_cpu)
        src = "env"
        if max_sel <= 0:
            max_sel, src = auto_max_sel(expert_bytes, l3), f"auto l3={l3 >> 20 if l3 else '-'}MiB/ccd expert={expert_bytes / 2**20:.2f}MiB"
        bits = 8 if router_bits == 8 else 4
        # formhp-e1-cpuwarm-1103 (review E1 (2)): both widths measured on THESE routers (C predictor vs fp32 router); 4 bit only while
        # it ranks within AGREE_MARGIN of int8 -- a worse prediction is a read nobody requests, and the 4-bit table does not score
        # faster here (compute-bound), it only halves the table bytes
        rc = self._config(routers, rows, E, H, topk, max_sel, 8)
        if rc != 0:
            return self._fallback(f"adapter refused the tables (rc={rc})")
        a8 = self.agreement(routers, topk)
        a4 = -1.0
        if bits == 4:
            rc = self._config(routers, rows, E, H, topk, max_sel, 4)
            if rc != 0:
                return self._fallback(f"adapter refused the 4-bit tables (rc={rc})")
            a4 = self.agreement(routers, topk)
            if not router_force and a4 < a8 - AGREE_MARGIN:
                rc = self._config(routers, rows, E, H, topk, max_sel, 8)
                if rc != 0:
                    return self._fallback(f"adapter refused the int8 tables (rc={rc})")
        self.agree4, self.agree8 = a4, a8
        if self.router_bits == 4:
            bits_note = (f"Basalt verify.cpp:74-79; agree4={a4:.3f} agree8={a8:.3f} "
                         f"{'FORCED' if router_force and a4 < a8 - AGREE_MARGIN else f'within margin {AGREE_MARGIN}'}")
        elif bits == 4:
            bits_note = f"agree4={a4:.3f} < agree8={a8:.3f} - {AGREE_MARGIN}: int8 copy"
        else:
            bits_note = f"env; agree8={a8:.3f}"
        # formhp-cputuer-1027: the predictor threads BEFORE the self-test, so the test runs the production path
        pc = [int(c) for c in pred_cpus]
        if self.L.formhp_warm_set_predictor(self.h, (ctypes.c_int * max(1, len(pc)))(*pc), len(pc)) != 0:
            return self._fallback("adapter refused the predictor threads")
        self.pred_cpus = pc
        self.pred_spin_us = int(self.L.formhp_warm_pred_spin(self.h, -1))   # formhp-doorspin-1027: 0 = woken per request
        st = self.selftest(routers, rows, topk) if selftest else {"ok": True, "note": "skipped"}
        if not st["ok"]:
            return self._fallback(f"self-test: {st['why']}")
        mode = self.measure_modes(rows, H, l3) if selftest and st.get("layer") is not None else {"mode": "split", "note": "unmeasured"}
        if mode.get("harmful"):
            return self._fallback(f"measured slower with the warm-up than without ({mode['note']})")
        self.L.formhp_warm_set_split(self.h, 1 if mode["mode"] == "split" else 0)
        ctl = warm_ctl_from_env()
        self.L.formhp_warm_set_ctl(self.h, *ctl)
        ad = adapt_from_env()   # formhp-e1-cpuwarm-1103
        self.L.formhp_warm_set_adapt(self.h, *ad)
        self.adapt = ad
        self.L.formhp_warm_reset_stats(self.h)
        self.on = True
        line = (f"FORMHP-CPU-WARM on layers={self.n_layers} experts={E} topk={topk} max_sel={max_sel} ({src}) "
                f"read_mode={mode['mode']} ({mode.get('note', '')}) "
                f"pred_threads={len(pc)} pred_cpus={pc or '-'} (launch at the request's entry: layer l+1's router runs while layer l "
                f"computes{'' if pc else ' -- NO predictor threads: the pool workers predict after the run'}) "
                f"pred_spin_us={self.pred_spin_us} ({'woken per request, no idle spin' if self.pred_spin_us == 0 else 'idle spin'}) "
                f"selftest topk_agree={st.get('agree', 0):.3f} router_us={st.get('router_us', 0):.0f} "
                f"read_us={st.get('read_us', 0):.0f} read_mb={st.get('bytes', 0) / 2**20:.1f} stop_us={st.get('stop_us', 0):.1f} "
                f"ctl={'round-time A/B blk=%d hold=%d margin=%d permille' % ctl[1:] if ctl[0] else 'off (always on)'} "
                f"router_bits={self.router_bits} ({bits_note}; tables {self.router_mib:.1f} MiB) "
                f"gap_sel={'on' if ad[0] else 'off (sel_eff = max_sel)'} recent_gate={'on' if ad[1] else 'off (recent picks always read)'} "
                f"adapt_period={ad[2]} adapt_min={ad[3]} "
                f"(Basalt CpuWarm: layer l+1's {self.router_bits}-bit router on layer l's door rows, likeliest CPU experts read into each CCD's L3 "
                f"while the GPU computes; the next request stops it; the control keeps it only while it shortens the round)")
        logger.info(line)
        self.status = {"mode": "on", "max_sel": max_sel, "line": line, "read_mode": mode, "router_bits": self.router_bits,
                       "agree4": self.agree4, "agree8": self.agree8, **st}
        return self.status

    # -- the read mode, measured on this host ------------------------------------------------------------------------
    def _door_request_ns(self, layer: int, rows: List[int], H: int) -> int:
        """One door request of `layer` with one token per CPU row (weight 1): the adapter's own clock (compute_ns delta)."""
        from flliper.srt.layers.moe import formhp_door_runtime as R

        n = len(rows)
        x = (torch.randn(n, H) * 0.5).to(torch.bfloat16).contiguous()
        ids = torch.tensor(rows, dtype=torch.int32).reshape(n, 1).contiguous()
        w = torch.ones(n, 1)
        out = torch.empty(n, H)
        call = R.TierCall(1, layer, n, x.data_ptr(), ids.data_ptr(), w.data_ptr(), out.data_ptr(), R.Geom(n, H, 1, 0))
        ns = self.L.formhp_tier_adapter_nstats()
        b0, b1 = (ctypes.c_uint64 * ns)(), (ctypes.c_uint64 * ns)()
        self.L.formhp_tier_adapter_stats(self.h, b0)
        fn = ctypes.cast(self.L.formhp_door_tier_fn, R.TIER_FN)
        if fn(self.h, ctypes.byref(call)) != 0:
            raise RuntimeError("door request refused during the read-mode measurement")
        self.L.formhp_tier_adapter_stats(self.h, b1)
        return int(b1[4] - b0[4])   # ST_COMPUTE_NS

    def measure_modes(self, rows: np.ndarray, H: int, l3: Optional[int], reps: int = 5, n_tok: int = 4,
                      seed: int = 1) -> Dict[str, Any]:
        """Per read mode (split = Basalt's, per_ccd = every pool reads everything; one pool: split only): flush the caches, let a
        job warm its selected experts, time a door request on exactly those rows; flush again, time the same request cold.
        saving / read time per expert decides the mode. 'harmful' when every mode makes the request clearly slower."""
        g = torch.Generator().manual_seed(seed)
        cpu_layers = [l for l in range(self.n_layers) if (rows[l] >= 0).sum() >= 2]
        if not cpu_layers:
            return {"mode": "split", "note": "no layer with 2+ CPU experts: unmeasured"}
        layer = cpu_layers[0]
        flush = np.ones(max(64 << 20, 4 * (l3 or (32 << 20)) * self.n_ccd_l3) // 8)
        modes = ("split", "per_ccd") if self.n_pools > 1 else ("split",)
        res: Dict[str, Any] = {}
        for mode in modes:
            self.L.formhp_warm_set_split(self.h, 1 if mode == "split" else 0)
            save, read = [], []
            for _ in range(reps):
                x = torch.randn(n_tok, H, generator=g).to(torch.bfloat16).contiguous()
                self.L.formhp_warm_halt(self.h)
                flush.sum()
                buf = (ctypes.c_double * (7 + MAX_SEL))()
                n = self.L.formhp_warm_selftest(self.h, layer, x.data_ptr(), n_tok, 500_000_000, buf, len(buf))
                if n < 8 or not buf[3]:
                    continue
                sel = [int(v) for v in list(buf)[7:n]]
                t_warm = self._door_request_ns(layer, sel, H)
                self.L.formhp_warm_halt(self.h)
                flush.sum()
                t_cold = self._door_request_ns(layer, sel, H)
                self.L.formhp_warm_halt(self.h)
                save.append((t_cold - t_warm) / 1e3 / len(sel))
                read.append(buf[3] / len(sel))
            if save:
                res[mode] = (float(np.median(save)), float(np.median(read)), len(save))
        if not res:
            return {"mode": "split", "note": "no measurable job: unmeasured"}
        note = " ".join(f"{m}: save {s:.1f}us/expert read {r:.0f}us/expert n={c}" for m, (s, r, c) in res.items())
        best = max(res, key=lambda m: res[m][0] / max(res[m][1], 1e-3))
        if all(s < -5.0 for s, _, _ in res.values()):
            return {"mode": best, "note": note, "harmful": True, "measured": res}
        return {"mode": best, "note": note, "measured": res}

    def selftest(self, routers, rows: np.ndarray, topk: int, n_tok: int = 4, seed: int = 0) -> Dict[str, Any]:
        """(1) predictor: the installed (4-bit / int8) logits vs the fp32 router on random rows, mean top-k overlap >= 0.8;
        (2) live: a job on a layer with CPU experts selects, every pool finishes its reads, the stop empties the job within 20 ms."""
        g = torch.Generator().manual_seed(seed)
        E, H = (int(v) for v in routers[0].shape)
        mean_agree = self.agreement(routers, topk, n_tok=n_tok, seed=seed)
        if mean_agree < 0:
            return {"ok": False, "why": "predictor refused"}
        if mean_agree < 0.8:
            return {"ok": False, "why": f"{self.router_bits}-bit router top-{topk} agreement {mean_agree:.3f} < 0.8", "agree": mean_agree}
        for _ in sorted({0, self.n_layers // 2, self.n_layers - 1}):   # the generator state the live test always drew from
            torch.randn(n_tok, H, generator=g)
        cpu_layers = [l for l in range(self.n_layers) if (rows[l] >= 0).any()]
        if not cpu_layers:
            return {"ok": True, "agree": mean_agree, "note": "no CPU-held expert at boot (live test skipped)"}
        layer = cpu_layers[0]
        x = torch.randn(n_tok, H, generator=g).to(torch.bfloat16).contiguous()
        buf = (ctypes.c_double * (7 + MAX_SEL))()
        n = self.L.formhp_warm_selftest(self.h, layer, x.data_ptr(), n_tok, 2_000_000_000, buf, len(buf))
        if n < 7:
            return {"ok": False, "why": "live job refused (no reading pool?)", "agree": mean_agree}
        sel, nsel, router_us, read_us, nbytes, stop_us, left = list(buf)[:7]
        res = {"agree": mean_agree, "nsel": int(nsel), "router_us": router_us, "read_us": read_us, "bytes": nbytes,
               "stop_us": stop_us, "layer": layer}
        if not sel:
            return {"ok": False, "why": "live job never selected (router phase did not finish in 2 s)", **res}
        if nsel and not read_us:
            return {"ok": False, "why": "live job's reads did not finish in 2 s", **res}
        if left or stop_us > 20_000:
            return {"ok": False, "why": f"stop left {int(left)} participants after {stop_us:.0f} us", **res}
        return {"ok": True, **res}

    # -- runtime ----------------------------------------------------------------------------------------------------
    def set_rows(self, row_of) -> bool:
        """Re-point the residency table (the swap cascade's host mirror; it must be edited IN PLACE afterwards)."""
        if not self.on:
            return False
        rows = _rows_table(row_of)
        if rows.shape != self._rows.shape:
            logger.warning("FORMHP-CPU-WARM residency table %s ignored (shape %s expected)", rows.shape, self._rows.shape)
            return False
        if self.L.formhp_warm_set_rows(self.h, rows.ctypes.data) != 0:
            return False
        live = rows is row_of or (isinstance(row_of, np.ndarray) and np.shares_memory(rows, row_of))
        self._rows = rows
        logger.info("FORMHP-CPU-WARM residency table re-pointed (%s)", "live: swaps seen in place" if live else "COPY: swaps not seen")
        return live

    def stats(self) -> Optional[Dict[str, float]]:
        if not self.on:
            return None
        buf = (ctypes.c_double * len(STAT_NAMES))()
        if self.L.formhp_warm_stats(self.h, buf, len(buf)) != len(STAT_NAMES):
            return None
        return dict(zip(STAT_NAMES, list(buf)))


# -------------------------------------------------------------------------------------------------------------------
# the interval line
# -------------------------------------------------------------------------------------------------------------------
def fit_saving(d: Dict[str, float]) -> Optional[Dict[str, float]]:
    """Least squares of the request time t = a + b x cold items + c x warm (fully read) items over an interval's non-empty
    requests (ns sums). None when the system is singular (no warm item, or no spread)."""
    n = d.get("rn", 0.0)
    if n < 8 or d.get("rx2", 0.0) <= 0:
        return None
    A = np.array([[n, d["rx1"], d["rx2"]], [d["rx1"], d["rx1x1"], d["rx1x2"]], [d["rx2"], d["rx1x2"], d["rx2x2"]]])
    y = np.array([d["ry"], d["rx1y"], d["rx2y"]])
    if abs(np.linalg.det(A)) < 1e-9 * max(1.0, float(np.abs(A).max())) ** 3:
        return None
    a, b, c = np.linalg.solve(A, y) / 1e3
    return {"fixed_us": float(a), "cold_us": float(b), "warm_us": float(c), "saved_us_per_item": float(b - c), "reqs": int(n)}


FE_NAME = "cpu-warm-e1"
#: plan v4 §3 E Wirkhypothese: peer + door under bs1 load 3.6-7.7 -> <= 2.5 ms per verify replay
FE_TARGET_PEER_DOOR_MS = 2.5


def _fe_last(f: Any, key: str, default: float = 0.0) -> float:
    v = f.samples.get(key, [])
    return float(v[-1]) if v else default


def _fe_physics(f: Any, win_s: float):
    """DERIVED floor of peer+door: this window's p50 minus what the door could still save if EVERY requested CPU item were warm
    ((cpu_items - hits) per replay x the fit's saved us per item). None while the fit has no warm item."""
    from flliper.srt import feature_effect as fe   # noqa: PLC0415

    m = f.samples.get("metric", [])
    spi = _fe_last(f, "saved_us_per_item", float("nan"))
    if not m or spi != spi:
        return None, "unknown(no_fit_yet)"
    cold = max(0.0, _fe_last(f, "cpu_items") - _fe_last(f, "hits"))
    return max(0.0, fe.pct(m, 0.5) - cold * max(0.0, spi) / 1e3), "p50_peer_door_minus_(cpu_items-hits)*saved_us_per_item_per_replay"


def _fe_verdict(f: Any, win_s: float):
    from flliper.srt import feature_effect as fe   # noqa: PLC0415

    verdict, why = fe.default_verdict(f, win_s)
    if _fe_last(f, "ctl_gain_us") < 0 and _fe_last(f, "ctl_on", 1.0) == 0:
        verdict, why = "HARM", f"round-time control measured the reads costing {-_fe_last(f, 'ctl_gain_us'):.0f}us/round (warm-up off)"
    keys = (("router_bits", "{:.0f}"), ("sel_eff", "{:.0f}"), ("max_sel", "{:.0f}"), ("gap_us", "{:.0f}"), ("texp_us", "{:.1f}"),
            ("recent_on", "{:.0f}"), ("prec_recent", "{:.3f}"), ("prec_router", "{:.3f}"), ("hit_rate", "{:.3f}"),
            ("read_done", "{:.2f}"), ("router_us", "{:.0f}"), ("saved_us_per_window", "{:.0f}"), ("read_mib_per_window", "{:.1f}"),
            ("door_ms", "{:.2f}"), ("ctl_gain_us", "{:.0f}"), ("adapt_us", "{:.1f}"))
    extra = " ".join(f"{k}={fmt_.format(_fe_last(f, k))}" for k, fmt_ in keys)
    return verdict, why, extra


def _fe():
    try:
        from flliper.srt import feature_effect as fe   # noqa: PLC0415

        if FE_NAME not in fe._FEATURES:
            fe.register(FE_NAME, "peer_door_ms_per_replay", FE_TARGET_PEER_DOOR_MS, None,
                        cost="door_request_entry(critical_path):1_clock_read+1_float_per_request,adapt_us_per_512_samples;"
                             "scheduler_thread:this_line;DRAM:read_mib_per_window(no_PCIe)",
                        lower_is_better=True, physics_src="see_physics_fn", verdict_fn=_fe_verdict, physics_fn=_fe_physics)
        return fe
    except Exception:  # noqa: BLE001 -- an instrument
        return None


def observe_effect(d: Dict[str, float], now: Dict[str, float], fit: Optional[Dict[str, float]],
                   peer_door_ms: Optional[Sequence[float]], door_ms: Optional[Sequence[float]]) -> None:
    """formhp-e1-cpuwarm-1103: one FEATURE-EFFECT ``cpu-warm-e1`` sample per GRAPHCLOCK interval -- the main metric is the plan's
    hypothesis quantity (GRAPHCLOCK peer_wait + door_wait per verify replay, median), the components are the warm-up's own figures."""
    if not peer_door_ms:
        return
    fe = _fe()
    if fe is None:
        return
    try:
        w = d.get("windows") or 1.0
        items = d.get("items") or 1.0
        jobs = d.get("jobs") or 1.0
        fe.observe(FE_NAME, float(np.median(np.asarray(peer_door_ms, dtype=float))))
        comp = {
            "router_bits": now.get("router_bits", 0.0), "sel_eff": now.get("sel_eff", 0.0), "max_sel": now.get("max_sel", 0.0),
            "gap_us": now.get("gap_us", 0.0), "texp_us": now.get("texp_us", 0.0), "recent_on": now.get("recent_on", 1.0),
            "prec_recent": now.get("prec_recent", 0.0), "prec_router": now.get("prec_router", 0.0),
            "hit_rate": d.get("hit_full", 0.0) / items, "read_done": d.get("read_jobs", 0.0) / jobs,
            "router_us": (d["router_ns"] / d["warm_reqs"] / 1e3) if d.get("warm_reqs") else 0.0,
            "read_mib_per_window": d.get("bytes", 0.0) / w / 2**20, "cpu_items": d.get("items", 0.0) / w,
            "adapt_us": (d.get("adapt_ns", 0.0) / d["adapt"] / 1e3) if d.get("adapt") else 0.0,
            "hits": d.get("hit_full", 0.0) / w, "ctl_gain_us": now.get("ctl_gain_us", 0.0), "ctl_on": now.get("ctl_on", 1.0),
            "door_ms": float(np.median(np.asarray(door_ms, dtype=float))) if door_ms else 0.0,
        }
        if fit is not None:
            comp["saved_us_per_item"] = fit["saved_us_per_item"]
            comp["saved_us_per_window"] = d.get("hit_full", 0.0) / w * fit["saved_us_per_item"]
        for k, v in comp.items():
            fe.observe(FE_NAME, float(v), key=k)
        fe.set_active(FE_NAME, int(now.get("ctl_on", 1.0)))
    except Exception:  # noqa: BLE001 -- an instrument never breaks its caller
        pass


def e1_part(d: Dict[str, float], now: Dict[str, float]) -> str:
    """formhp-e1-cpuwarm-1103: the E1 figures of the interval (gauges = state in force, counts = this interval)."""
    gn = d.get("gap_n", 0.0)
    rc = d.get("recent_sel", 0.0) + d.get("recent_shadow", 0.0)
    rq = d.get("recent_req", 0.0) + d.get("recent_shadow_req", 0.0)
    ts = d.get("router_sel", 0.0)
    return (f"e1: router_bits={int(now.get('router_bits', 0))} sel_eff={int(now.get('sel_eff', 0))}/{int(now.get('max_sel', 0))} "
            f"gap_sel={'on' if now.get('gap_sel_on', 0) else 'off'} gap_p75_us={now.get('gap_us', 0.0):.0f} "
            f"texp_us={now.get('texp_us', 0.0):.1f} gap_zero={(d.get('gap_zero', 0.0) / gn) if gn else 0.0:.2f} "
            f"adapt={int(d.get('adapt', 0))} "
            f"adapt_us={(d.get('adapt_ns', 0.0) / d['adapt'] / 1e3) if d.get('adapt') else 0.0:.1f} recent_gate={'on' if now.get('rgate_on', 0) else 'off'} "
            f"recent_read={'on' if now.get('recent_on', 1) else 'off(shadow)'} recent_shadow={int(d.get('recent_shadow', 0))} "
            f"prec_recent={(rq / rc) if rc else 0.0:.3f} prec_router={(d.get('router_req', 0.0) / ts) if ts else 0.0:.3f} "
            f"recent_decide_on={int(d.get('recent_decide_on', 0))} recent_decide_off={int(d.get('recent_decide_off', 0))}")


def interval_line(prev: Optional[Dict[str, float]], now: Optional[Dict[str, float]], rank: int = 0,
                  peer_door_ms: Optional[Sequence[float]] = None, door_ms: Optional[Sequence[float]] = None) -> Optional[str]:
    if now is None:
        return None
    keys = [k for k in STAT_NAMES if k not in GAUGES]
    d = {k: now[k] - (prev[k] if prev else 0.0) for k in keys}
    w = d["windows"] or 1.0
    items = d["items"] or 1.0
    fit = fit_saving(d)
    per = lambda k: d[k] / w  # noqa: E731
    jobs = d["jobs"] or 1.0
    parts = [
        f"FORMHP-CPU-WARM rank={rank} windows={int(d['windows'])} jobs={int(d['jobs'])} skip_busy={int(d['skip_busy'])} none_on_cpu={int(d.get('none_on_cpu', 0))} "
        f"orphan={int(d['orphan'])} max_sel={int(now['max_sel'])} pred_threads={int(now.get('pred_threads', 0))} "
        f"read_mode={'split' if now.get('split', 0) else 'per_ccd'}",
        f"per_window: hits={per('hit_full'):.1f} part={per('hit_part'):.1f} cut={per('cut'):.1f} misses={per('miss'):.1f} "
        f"wasted={per('wasted'):.1f} cpu_items={per('items'):.1f}",
        f"pred_rate={(d['hit_full'] + d['hit_part'] + d['cut']) / items:.3f} hit_rate={d['hit_full'] / items:.3f}",
        f"router_us={(d['router_ns'] / d['warm_reqs'] / 1e3) if d['warm_reqs'] else 0.0:.1f} "
        f"read_us={(d['read_ns'] / d['read_jobs'] / 1e3) if d['read_jobs'] else 0.0:.1f} "
        f"read_done={d['read_jobs'] / jobs:.2f} read_mib_per_window={d['bytes'] / w / 2**20:.1f} "
        f"sel_by_run_end={d['sel_run_end'] / jobs:.2f}",
        f"recur_rate={d['recur'] / max(1.0, d['rx1'] + d['rx2']):.3f} recur_miss={d['recur_miss'] / max(1.0, d['miss']):.3f} "
        f"recent_sel={per('recent_sel'):.1f} recent_hit={per('recent_hit'):.1f}",
        (f"ctl={'on' if now.get('ctl_on', 1) else 'off'} gain_us={now.get('ctl_gain_us', 0.0):.0f} "
         f"decide_on={int(d.get('ctl_decide_on', 0))} decide_off={int(d.get('ctl_decide_off', 0))} "
         f"rounds_on={int(d.get('ctl_rounds_on', 0))} rounds_off={int(d.get('ctl_rounds_off', 0))}")
        if now.get("ctl", 0) else "ctl=always",
    ]
    if fit is not None:
        parts.append(f"fit_us={fit['fixed_us']:.1f}+{fit['cold_us']:.1f}/cold+{fit['warm_us']:.1f}/warm "
                     f"saved_us_per_item={fit['saved_us_per_item']:.1f} "
                     f"saved_us_per_window={per('hit_full') * fit['saved_us_per_item']:.0f} fit_reqs={fit['reqs']}")
    else:
        parts.append("fit_us=- saved_us_per_window=-")
    parts.append(e1_part(d, now))   # formhp-e1-cpuwarm-1103
    if rank == 0:
        observe_effect(d, now, fit, peer_door_ms, door_ms)
    parts.append("(hits = targeted request's CPU experts read in full on every CCD before it came, part = read started, cut = "
                 "predicted but not reached, misses = not predicted, wasted = read but not requested; read_us = reads' start -> last "
                 "pool done; sel_by_run_end = share of jobs whose selection was ready when the launching request's run ended; "
                 "recur_rate = share of requested CPU items the same layer's previous request also had, recur_miss = that share "
                 "among the misses, recent_sel/recent_hit = per window, experts read from that previous request after the "
                 "router's picks / of those requested and read in full; "
                 "saved = fit of request time on cold vs warm items over this interval; e1: sel_eff = experts a job reads now "
                 "(round(gap_p75 / texp) within [1, max_sel]), gap_p75_us = p75 of reads' start -> next request over the last "
                 "adapt period (ready jobs only), texp_us = reads' time per expert of completed jobs, gap_zero = share of jobs "
                 "whose selection was not ready at the next request (not in the p75), adapt_us = one decision at the door's "
                 "request entry, recent_read off = recent picks are shadow picks (accounted, not read), "
                 "prec_* = requested share per pick)")
    return " ".join(parts)
