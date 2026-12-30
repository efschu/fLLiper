# SPDX-License-Identifier: Apache-2.0
"""Form B prefill: a cold expert with FEW rows in a routed window is computed by the CPU, one with many is streamed
(formhp-prefill3-1026, ``FORMHP-PREFILL-CPUSPLIT``).

Finding (formb43, boot ..._1488914df3_1026_165030): a 57-token prefill cost 552 ms (103 tok/s). Its ~936 cold experts
(~19.5 per layer, ~2.8 rows each) were streamed WHOLE to the three cards: per 3080 301/321 experts, 794/846 MiB, h2d 56-58 ms,
convert 24 ms, its Python per layer, the host waiting 259 ms in collect. 2.64 MiB over PCIe + a ggml -> Marlin conversion +
a Marlin call to multiply ~3 rows: the copy costs more than the multiplication.

THE RULE (per cold expert ``e`` of a routed window, ``n_e`` = its rows in the window), both sides from this boot's
measurements:

* stream: ``h2d + convert`` per expert + ``compute`` per row -- the host card's measured rates of the three-card split
  (``formhp_peer_cold.RateModel``: CUDA-event ms per expert / per lookup, exponential average per boot; seeded by its START_*
  values until a prefill round was measured);
* CPU: ``max(per_expert, per_row x n_e)`` -- the AVX2 kernel reads the expert's 2.64 MiB once for all its rows (memory bound:
  the FORMHP-TIER-COST ``cpu`` per-touched-expert slope of this rig, decode windows) and becomes compute bound with more rows
  (``per_row``: seeded with formb18's CPU bench 23.5 us per row x expert); the measured wall of every CPU part of this boot
  scales both (exponential average of measured / predicted);
* an expert goes to the CPU when its CPU cost is below its stream cost (equivalently ``n_e < R*``), smallest ``n_e`` first,
  while the CPU part of the layer stays below the GPU-side work of the window (the CPU part runs on the host thread WHILE the
  host card computes its tier and stream and the peers compute; it never becomes the window's long pole);
* only routed windows (below the stream-all threshold): they read the routed rows anyway (one device->host read); a
  stream-all window (large chunk) has many rows per expert and no read.

The rule NOTE: the order of 26.10. for this work said (it only serves the weights). This
split puts the CPU back into SMALL prefill windows -- on the decision of 26.10. after formb43 (a 57-token
prefill at 552 ms) -- only where the measured cost says the copy costs more than the multiplication. Switch:
FLLIPER_FORMHP_PREFILL_CPU_SPLIT (default on, rule 14.10.); 0 = every cold expert is streamed (the order as written).

formhp-smallpf-1030 SCALE RECOVER (formb205 = int205 @ bcf569c18, boot ..._1030_080901; same in formb204pd ..._1030_071916):
small prefills under agent load ran at a 425 ms wall median for chunks <= 511 tokens (193 of 354 chunks), e.g. round 350,
167 tokens, 375 ms: ``cold_experts=1641 cold_mib=4327 cold_h2d_ms=189.4 cold_cpu_ms=0.0`` -- every cold expert streamed, the
split decided in all 48 windows (``FORMHP-PFPY cpusplit_ms=51.5``) and took none. Only TWO prefill rounds of the whole boot had a
CPU part: round 0 (``windows:13,experts:338,ms:73.6,pred_ms:68.7`` -- right in aggregate, but the per-window fast-up multiplied
the scale on every window above 1 while the windows below moved it by the EWMA only: scale ~3.9 after the round, rstar 5.7 -> 1.4)
and round 22 (``windows:1,experts:7,ms:11.4,pred_ms:2.2``: ONE 5.2x outlier -> scale x5.2 -> the bound 8). From then on every
expert's price was >= 8 x 81 us = 648 us above the uplink rule's candidate bound kappa x t_s = 3 x 106 us: no candidate, so no
CPU part, so no measurement -- and only a measurement (``run``) moved the scale. An absorbing state. The PFHYB residual reads the
same scale (its cpu_costs_fn), so the stream-all windows dropped nothing either (45 of 47 PFHYB rounds ``dropped=0``).
The fix (FLLIPER_FORMHP_PF_SPLIT_SCALE_RECOVER, default on; 0 = the old update): one window's measured / predicted ratio moves
the scale by at most RATIO_CLIP in either direction (a single outlier no longer pins it), and a prefill round without any CPU
part decays the scale toward 1.0 (the price this rig's FORMHP-TIER-COST store measured) by the EWMA -- a stale price is
re-measured instead of kept forever; a CPU that really is slower is measured again and priced up again within a window.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

logger = logging.getLogger(__name__)

MARK = "FORMHP-PREFILL-CPUSPLIT"
#: formb18 CPU-only bench (formhp_cold_stream docstring): 23.5 us per row x expert product, compute bound from 8 rows on -- the
#: seed of the per-row CPU cost until this boot measured a CPU part
SEED_CPU_PER_ROW_US = 23.5
#: FORMHP-TIER-COST formb43 cpu=95.5+52.91/expert at rows=8 -- the seed of the per-expert CPU cost when this rig's
#: store has no entry (the store's entry replaces it at construction)
SEED_CPU_PER_EXPERT_US = 52.91
#: formhp-coldh2d-1031 (formb219 GGUF: "cpu=52.9us/expert,23.5us/row (seed formb43 ...)" -- the NVFP4 AVX2 kernel's seeds priced the
#: GGUF ggml vec_dot rows): a CPU tier that runs a FORMAT'S OWN row kernel (KERNEL_EXT) has no seed -- until this boot measured it
#: (the FORMHP-TIER-COST fit of THIS boot, its key carries the kernel word) the CPU is unpriced: every cold row streams (GPU)
UNMEASURED_US = 1.0e9
#: nemochonk-422b-1223: us per expert of the int16 EXL3 kernel (8.3 MB an expert, 8 threads): bank 23.12. 292 / 381 / 618 us at 1 / 2 / 4 rows = 240 + n x 107 with
#: :meth:`PrefillCpuSplit.set_cpu_costs`'s row ratio. The decode's tier-cost fit cannot give it: its per-expert slope is hidden behind the 2.4 ms a request
#: and wanders from boot to boot through the store -- 210, 72, 43, 0 us in nacht12 / 15 / 16 / 17, and 0 read as "unmeasured" kept the CPU out of the prefill
EXL3_X3_PER_EXPERT_US = 240.0
#: the expert it was measured on (the 422B's, bytes a layer). The processor reads one whole for every token row, so the price goes with its bytes: the DeepSeek-V4.1's has 11.1 MB, and at 240 us the wall's factor stood at
#: its bound of 2.0 in every short prompt -- it ended last in 35 of 40 windows, 80 to 140 ms a pass behind the plan (start 47, 342 and 392 rows)
EXL3_X3_EXPERT_BYTES = 8_297_472
#: ... and how far a window's wall may lift it. Whole passes measured 1.1-1.5 x that price (nacht16: 1 289 experts, 2 554 rows in 664 ms); a window with two or three
#: experts measures the thread's wait beside the host's launches, not the kernel: nacht18 1.2 -> 4.8 within a pass, and from 2.8 on every expert with ONE row
#: was streamed (cpu_experts=0, rescued=742)
EXL3_X3_SCALE_MAX = 2.0
EWMA = 0.3
#: formhp-prefill3-1027: bounds of the measured-wall scale of the CPU price
SCALE_MIN, SCALE_MAX = 0.25, 8.0
#: formhp-pfhost-1028 F4a: a CPU part predicted below this many ms is dominated by the engine call's fixed overhead -- its
#: measured / predicted ratio moves the scale by the EWMA only (never a jump on a 0.05 ms prediction)
FAST_UP_MIN_PRED_MS = 0.5
#: formhp-smallpf-1030: one window's measured / predicted ratio moves the scale by at most this factor (either direction)
RATIO_CLIP = 2.0
#: formhp-smallpf-1030: a prefill round without a CPU part pulls the scale this fraction of the way back to 1.0 (the store price)
RECOVER = 0.3
#: below this distance from 1.0 the recovered scale snaps to 1.0
RECOVER_SNAP = 0.01


def scale_recover_enabled() -> bool:
    """formhp-smallpf-1030: FLLIPER_FORMHP_PF_SPLIT_SCALE_RECOVER (default on): ratio clip + stale-price decay of the CPU scale."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_PF_SPLIT_SCALE_RECOVER.get())
    except Exception:  # noqa: BLE001
        return True


def fast_up_enabled() -> bool:
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_CPU_SCALE_FAST_UP.get())
    except Exception:  # noqa: BLE001
        return True


def split_enabled() -> bool:
    """FLLIPER_FORMHP_PREFILL_CPU_SPLIT AND a W4A16 CPU tier (formhp-cpuw4a16-1029, a Q8_0 CPU tier never
    takes prefill work)."""
    try:
        from flliper.srt.environ import envs

        on = bool(envs.FLLIPER_FORMHP_PREFILL_CPU_SPLIT.get())
    except Exception:  # noqa: BLE001
        on = True
    return on and _cpu_w4a16()


def _cpu_w4a16() -> bool:
    from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as _k

    return _k.tier_can_prefill()  # formhp-expfmt-gguf-1030: W4A16 or a format's own row kernel (GGUF)


def _vec_on() -> bool:
    """formhp-pfsplit-1028: FLLIPER_FORMHP_PF_SPLIT_VEC -- the split decides in numpy (default on)."""
    from flliper.srt.environ import envs

    return bool(envs.FLLIPER_FORMHP_PF_SPLIT_VEC.get())


def learn_enabled() -> bool:
    """formhp-pflearn-1106: FLLIPER_FORMHP_PF_SPLIT_LEARN (default on): the routed split's stream price is this boot's measured uplink time per
    streamed expert and its CPU bound is the measured balance (no fixed kappa)."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_PF_SPLIT_LEARN.get())
    except Exception:  # noqa: BLE001
        return True


#: formhp-pflearn-1106: with a measured uplink price the per-expert candidate bound kappa x t_s is lifted (a balance-only rule; the CPU part is still
#: capped by the uplink time of the experts left to stream and priced by the measured scale)
LEARNED_KAPPA = 1.0e9
LEARN_EWMA = 0.3
#: rounds measured before the measured uplink price replaces the static one (an EWMA over fewer is one noisy sample)
LEARN_MIN_ROUNDS = 3
LEARN_LINE_S = 30.0


def _uplink_on() -> bool:
    """formhp-pfuplink-1028: FLLIPER_FORMHP_PF_SPLIT_UPLINK -- the routed split prices the stream by the shared uplink."""
    from flliper.srt.environ import envs

    return bool(envs.FLLIPER_FORMHP_PF_SPLIT_UPLINK.get())


class PrefillCpuSplit:
    """Host side. ``decide`` per routed window -> (cpu rows, stream rows); ``run`` computes the CPU part; ``note`` folds its wall."""

    def __init__(self, engine: Any, *, cpu_per_expert_us: float = SEED_CPU_PER_EXPERT_US,
                 cpu_per_row_us: float = SEED_CPU_PER_ROW_US, cpu_source: str = "seed", rates: Any = None):
        self.engine = engine
        self.pe = float(cpu_per_expert_us)
        self.pr = float(cpu_per_row_us)
        self.cpu_source = cpu_source
        if self.pe >= UNMEASURED_US:
            self.pr = UNMEASURED_US  # formhp-coldh2d-1031: an unpriced CPU takes no row (the per-row seed is the NVFP4 kernel's)
        elif _exl3_x3():
            self.pr = SEED_CPU_PER_ROW_US * self.pe / SEED_CPU_PER_EXPERT_US
        self.scale = 1.0
        self.rates = rates  # callable -> (h2d_ms, conv_ms, comp_ms_per_lookup) of the host card, or None (seeds)
        #: formhp-pfuplink-1028: () -> (t_s ms per expert = expert bytes / measured shared uplink, kappa), or None (the per-card
        #: rule). Set by formhp_construct from the cold share's expert bytes and the FORMHP-PFHYB uplink / kappa terms.
        self.uplink: Any = None
        # formhp-smallpf-1030: decided = routed windows the split decided, stream_experts = the experts it left to stream,
        # scale_blocked = experts the uplink rule would take at scale 1.0 but not at the live scale, clipped = ratio clips
        self.round = {"windows": 0, "cpu_experts": 0, "cpu_rows": 0, "stream_experts": 0, "cpu_ms": 0.0, "pred_ms": 0.0,
                      "decided": 0, "decided_cpu_experts": 0, "scale_blocked": 0, "clipped": 0}
        self.total = dict(self.round)
        self._logged = 0
        self._last_blocked = 0
        self.recovered = 0  # rounds whose stale scale was pulled toward 1.0
        #: formhp-pflearn-1106: the measured uplink time per streamed expert (us; EWMA over the rounds' cold h2d ms / streamed experts of all cards),
        #: its sample count, the imbalance of the round (|cpu ms - stream ms|, EWMA) and the standing line's clock
        self.ts_meas_us: Optional[float] = None
        self.ts_n = 0
        self.imb_ms: Optional[float] = None
        self.cpu_ms_ewma: Optional[float] = None
        self.h2d_ms_ewma: Optional[float] = None
        self._learn_line_t = -1e9

    def set_cpu_costs(self, pe: float, source: str) -> None:
        """formhp-coldh2d-1031: the per-round refresh of the per-expert price (cpu_costs_from_store). A format's own CPU kernel gets
        its per-row price from THIS boot's per-expert measurement (seed ratio row/expert x the measured per-expert -- the scale of
        the measured CPU parts corrects it from the first CPU window on); unmeasured keeps both unpriced; the native kernels keep
        their per-row seed as before."""
        self.pe, self.cpu_source = float(pe), str(source)
        if self.pe >= UNMEASURED_US:
            self.pr = UNMEASURED_US
        elif not native_cpu_kernel():
            self.pr = SEED_CPU_PER_ROW_US * self.pe / SEED_CPU_PER_EXPERT_US

    # -- costs -----------------------------------------------------------------------------------------------------
    def stream_rates_ms(self) -> Tuple[float, float, float]:
        if self.rates is not None:
            try:
                h, c, k = self.rates()
                return float(h), float(c), float(k)
            except Exception:  # noqa: BLE001
                pass
        from flliper.srt.layers.moe import formhp_peer_cold as pc

        return pc.START_H2D_MS_PER_EXPERT, pc.START_CONV_MS_PER_EXPERT, pc.START_COMP_MS_PER_LOOKUP

    def cpu_us(self, n: int) -> float:
        return self.scale * max(self.pe, self.pr * max(1, int(n)))

    def r_star(self) -> float:
        """Rows per expert below which the CPU is cheaper (informational; the decision compares per expert)."""
        h, c, k = self.stream_rates_ms()
        fixed_us, per_row_us = (h + c) * 1000.0, k * 1000.0
        d = self.scale * self.pr - per_row_us
        return float("inf") if d <= 0 else fixed_us / d

    def decide(self, counts: Dict[int, int]) -> Tuple[List[int], List[int], float]:
        """``counts`` = rows per cold row (expert) of this window -> (CPU rows, streamed rows, predicted CPU ms)."""
        if _vec_on():
            return self.decide_arrays(np.fromiter(counts.keys(), dtype=np.int64, count=len(counts)),
                                      np.fromiter(counts.values(), dtype=np.int64, count=len(counts)))
        return self._decide_loop(counts)

    def decide_arrays(self, rows: np.ndarray, cnt: np.ndarray) -> Tuple[List[int], List[int], float]:
        """formhp-pfsplit-1028: :meth:`decide` on the window's bincount arrays (``rows`` = cold rows in the dict's order,
        ``cnt`` = their lookups). The same float operations in the same order as the loop -- sequential accumulates for the
        running sums, never a pairwise ``np.sum`` -- so the CPU rows, stream rows and predicted ms are identical."""
        n = int(rows.size)
        if n == 0:
            return [], [], 0.0
        up = self._uplink_terms()
        if up is not None:
            self._last_blocked = 0
            res = self._decide_uplink(rows, cnt, *up)
            self._note_decision(len(res[0]), len(res[1]), self._last_blocked)
            return res
        res = self._decide_per_card(rows, cnt)
        self._note_decision(len(res[0]), len(res[1]), 0)
        return res

    def _note_decision(self, n_cpu: int, n_stream: int, blocked: int) -> None:
        st = self.round
        st["decided"] += 1
        st["decided_cpu_experts"] += int(n_cpu)
        st["stream_experts"] += int(n_stream)
        st["scale_blocked"] += int(blocked)

    def _decide_per_card(self, rows: np.ndarray, cnt: np.ndarray) -> Tuple[List[int], List[int], float]:
        """The per-card rule of :meth:`decide_arrays` (no uplink term)."""
        n = int(rows.size)
        h, c, k = self.stream_rates_ms()
        cf = cnt.astype(np.float64)
        stream_us = (h + c) * 1000.0 + k * 1000.0 * cf
        cpu_us = self.scale * np.maximum(self.pe, self.pr * np.maximum(cf, 1.0))
        cand = np.flatnonzero(cpu_us < stream_us)
        cand = cand[np.lexsort((rows[cand], cnt[cand]))]  # sorted by (count, row), like the loop's key
        take = 0
        cpu_t = 0.0
        if cand.size:
            total = float(np.add.accumulate(stream_us)[-1])
            gl = np.subtract.accumulate(np.concatenate(([total], stream_us[cand])))[1:]
            t = np.add.accumulate(cpu_us[cand])
            stop = (t > np.maximum(gl / 3.0, 0.0)) & (gl > 0)
            stop[0] = False  # the first candidate is always taken
            hit = np.flatnonzero(stop)
            take = int(hit[0]) if hit.size else int(cand.size)
            cpu_t = float(t[take - 1])
        cpu_idx = cand[:take]
        keep = np.ones(n, dtype=bool)
        keep[cpu_idx] = False
        return rows[cpu_idx].tolist(), rows[keep].tolist(), cpu_t / 1000.0

    def _uplink_terms(self) -> Optional[Tuple[float, float]]:
        """(t_s us, kappa) when the uplink price applies, else None (switch off, no term, unpriced or raising: the per-card rule)."""
        if self.uplink is None or not _uplink_on():
            return None
        try:
            t_s_ms, kappa = self.uplink()
            t_s, kappa = float(t_s_ms) * 1000.0, float(kappa)
        except Exception:  # noqa: BLE001 -- the per-card rule, never a dead window
            return None
        if self.ts_meas_us is not None and self.ts_n >= LEARN_MIN_ROUNDS and learn_enabled():
            t_s, kappa = float(self.ts_meas_us), LEARNED_KAPPA   # formhp-pflearn-1106: this boot's measurement, balance-only bound
        if not (t_s > 0 and kappa > 0 and np.isfinite(t_s) and np.isfinite(kappa)):
            return None
        return t_s, kappa

    def _decide_uplink(self, rows: np.ndarray, cnt: np.ndarray, t_s: float, kappa: float) -> Tuple[List[int], List[int], float]:
        """formhp-pfuplink-1028 (Fiddler's per-expert rule, balanced like HybriMoE): every routed cold expert of a routed window
        would cross the ONE shared uplink at ``t_s`` (the cards' compute hides under it -- formb164: prefetch_hits=0, the copies
        sit in the window's chain). A candidate's measured CPU cost is at most ``kappa x t_s``; candidates go to the CPU in
        ascending rows while the CPU part stays within the uplink time of the experts still streamed (both run at once)."""
        n = int(rows.size)
        cf = cnt.astype(np.float64)
        base_us = np.maximum(self.pe, self.pr * np.maximum(cf, 1.0))
        cpu_us = self.scale * base_us
        cand = np.flatnonzero(cpu_us <= kappa * t_s)
        if self.scale > 1.0:  # formhp-smallpf-1030: what the live scale alone keeps off the CPU (FORMHP-PREFILLCLOCK scale_blocked)
            self._last_blocked = int(np.count_nonzero(base_us <= kappa * t_s)) - int(cand.size)
        cand = cand[np.lexsort((rows[cand], cnt[cand]))]
        take = 0
        cpu_t = 0.0
        if cand.size:
            t = np.add.accumulate(cpu_us[cand])
            rest_us = t_s * (n - 1 - np.arange(cand.size, dtype=np.float64))  # uplink of the rest once candidate i left it
            bad = np.flatnonzero(t > rest_us)
            take = int(bad[0]) if bad.size else int(cand.size)
            cpu_t = float(t[take - 1]) if take else 0.0
        cpu_idx = cand[:take]
        keep = np.ones(n, dtype=bool)
        keep[cpu_idx] = False
        return rows[cpu_idx].tolist(), rows[keep].tolist(), cpu_t / 1000.0

    def uplink_selftest(self) -> Tuple[bool, str]:
        """formhp-pfuplink-1028 boot self-test: a synthetic window (1..40 rows per expert) through the uplink rule must keep
        every lookup exactly once, put no candidate above kappa x t_s and keep the CPU part within the rest's uplink time.
        (False, why) -> the caller drops the term (the per-card rule), named."""
        up = self._uplink_terms()
        if up is None:
            return False, "no uplink term (switch off, unpriced or raising)"
        t_s, kappa = up
        rows = np.arange(64, dtype=np.int64) * 3 + 1
        cnt = (np.arange(64, dtype=np.int64) % 40) + 1
        try:
            cpu, stream, pred = self._decide_uplink(rows, cnt, t_s, kappa)
        except Exception as exc:  # noqa: BLE001
            return False, f"{type(exc).__name__}: {exc}"
        c = dict(zip(rows.tolist(), cnt.tolist()))
        cost = {r: self.scale * max(self.pe, self.pr * max(1, n)) for r, n in c.items()}
        if sorted(cpu + stream) != sorted(rows.tolist()) or len(set(cpu)) != len(cpu):
            return False, "a lookup lost or doubled"
        if any(cost[r] > kappa * t_s for r in cpu):
            return False, "a CPU row above kappa x t_s"
        if sum(cost[r] for r in cpu) > t_s * len(stream) + 1e-6 or abs(pred * 1000.0 - sum(cost[r] for r in cpu)) > 1e-6:
            return False, "the CPU part outlasts the rest's uplink"
        return True, f"cpu={len(cpu)}/{len(rows)} pred_ms={pred:.3f}"

    def _decide_loop(self, counts: Dict[int, int]) -> Tuple[List[int], List[int], float]:
        """The per-expert loop (``FLLIPER_FORMHP_PF_SPLIT_VEC=0``; the reference of :meth:`decide_arrays`)."""
        if self._uplink_terms() is not None:  # formhp-pfuplink-1028: the uplink rule has one implementation (numpy)
            return self.decide_arrays(np.fromiter(counts.keys(), dtype=np.int64, count=len(counts)),
                                      np.fromiter(counts.values(), dtype=np.int64, count=len(counts)))
        h, c, k = self.stream_rates_ms()
        stream_us = {r: (h + c) * 1000.0 + k * 1000.0 * n for r, n in counts.items()}
        cand = sorted((r for r, n in counts.items() if self.cpu_us(n) < stream_us[r]), key=lambda r: (counts[r], r))
        # the CPU part stays below the GPU side of the window: the experts left to stream, spread over the three cards
        gpu_left = sum(stream_us.values())
        cpu, cpu_t = [], 0.0
        for r in cand:
            gl = gpu_left - stream_us[r]
            t = cpu_t + self.cpu_us(counts[r])
            if cpu and t > max(gl / 3.0, 0.0) and gl > 0:
                break
            cpu.append(r)
            cpu_t = t
            gpu_left = gl
        cs = set(cpu)
        self._note_decision(len(cpu), len(counts) - len(cs), 0)
        return cpu, [r for r in counts if r not in cs], cpu_t / 1000.0

    # -- the CPU part ----------------------------------------------------------------------------------------------
    def run(self, layer: int, h_cpu: torch.Tensor, slots_cpu: torch.Tensor, w_cpu: torch.Tensor, n_experts: int, n_rows: int,
            pred_ms: float) -> torch.Tensor:
        t0 = time.perf_counter()
        out = getattr(self.engine, "prompt", self.engine)(layer, h_cpu, slots_cpu, w_cpu)          # (gguf-cpu16-1229: a prompt's window, whose arithmetic may be finer than a round's)
        ms = (time.perf_counter() - t0) * 1000.0
        if pred_ms > 0 and ms > 0:
            ratio = ms / pred_ms
            if scale_recover_enabled():
                # formhp-smallpf-1030 (formb205 round 22: ONE window at 5.2x its price -> the scale at its bound 8 for the rest of
                # the boot): one window moves the price by at most RATIO_CLIP; a CPU that really is slower is priced up again
                # by the next windows (x2 each), an outlier is not the price of the boot
                rc = min(RATIO_CLIP, max(1.0 / RATIO_CLIP, ratio))
                if rc != ratio:
                    self.round["clipped"] += 1
                ratio = rc
            if ratio > 1.0 and pred_ms >= FAST_UP_MIN_PRED_MS and fast_up_enabled():
                # formhp-pfhost-1028 F4a (formb135 A-log: the CPU part ran 1.49x its prediction, light 15.6 ms per 1000 tokens
                # against 3-4 at the best value; the EWMA closed that gap over many windows while the host waited in every one):
                # a part that ran LONGER than priced sets the scale to the measured ratio at once -- the host thread waits for
                # every ms of under-prediction. Downwards (the CPU was faster) the EWMA stays: an over-prediction only streams
                # a few more rows to the cards (the tier order's direction anyway).
                self.scale = self.scale * ratio
            else:
                self.scale = (1 - EWMA) * self.scale + EWMA * self.scale * ratio
            # formhp-prefill3-1027 (formb77b rounds 2415-2420: the scale ran to ~1e-7 and then ~1e+27 -- a caller passing a pred
            # priced with a stale scale compounded the factor once per window): the measured wall moves the scale, never
            # without bound
            self.scale = min(EXL3_X3_SCALE_MAX if _exl3_x3() else SCALE_MAX, max(SCALE_MIN, self.scale))
        st = self.round
        st["windows"] += 1
        st["cpu_experts"] += int(n_experts)
        st["cpu_rows"] += int(n_rows)
        st["cpu_ms"] += ms
        st["pred_ms"] += pred_ms
        return out

    def note_round_stream(self, h2d_ms: float, streamed_experts: int, cpu_ms: float, now: Optional[float] = None) -> None:
        """formhp-pflearn-1106 (item 11c): one prefill round's measured stream side -- the host card's cold h2d ms over ALL cards' streamed experts
        (the three cards copy at once over the shared uplink: the aggregate time per expert) -- and its measured CPU part ms. Folds the uplink
        price the routed split decides with, and the round's imbalance (the Nutzenmass: |cpu - stream| ms, Soll small: a balanced window hides the
        shorter side under the longer). Never raises."""
        try:
            if streamed_experts > 0 and h2d_ms > 0.0:
                s = float(h2d_ms) * 1000.0 / float(streamed_experts)
                self.ts_meas_us = s if self.ts_meas_us is None else (1.0 - LEARN_EWMA) * self.ts_meas_us + LEARN_EWMA * s
                self.ts_n += 1
            if self.round_has_cpu_or_stream(cpu_ms, h2d_ms):
                imb = abs(float(cpu_ms) - float(h2d_ms))
                self.imb_ms = imb if self.imb_ms is None else (1.0 - LEARN_EWMA) * self.imb_ms + LEARN_EWMA * imb
                self.cpu_ms_ewma = float(cpu_ms) if self.cpu_ms_ewma is None else (1.0 - LEARN_EWMA) * self.cpu_ms_ewma + LEARN_EWMA * float(cpu_ms)
                self.h2d_ms_ewma = float(h2d_ms) if self.h2d_ms_ewma is None else (1.0 - LEARN_EWMA) * self.h2d_ms_ewma + LEARN_EWMA * float(h2d_ms)
                try:
                    from flliper.srt import feature_effect as _fe

                    _fe.register("pfsplit-balance", "cpu_vs_stream_imbalance_ms_per_round", 20.0, 0.0,
                                 cost="the routed split's CPU part runs on the host thread beside the copy stream",
                                 physics_src="a balanced window hides the shorter of the CPU part and the stream under the longer: 0 ms apart")
                    _fe.observe("pfsplit-balance", imb)
                except Exception:  # noqa: BLE001 -- an instrument
                    pass
            t = time.monotonic() if now is None else float(now)
            if t - self._learn_line_t >= LEARN_LINE_S and self.ts_meas_us is not None:
                self._learn_line_t = t
                up = None
                try:
                    up = self.uplink() if self.uplink is not None else None
                except Exception:  # noqa: BLE001
                    up = None
                static = f"{float(up[0]) * 1000.0:.0f}" if up else "-"
                logger.info("%s LEARN %s t_s_measured_us=%.0f (static %s us/expert) from %d rounds, kappa=%s, cpu_ms_ewma=%.1f stream_ms_ewma=%.1f "
                            "imbalance_ms_ewma=%.1f scale=%.2f (formhp-pflearn-1106: the routed split prices a streamed expert by this boot's "
                            "measured aggregate uplink time and takes CPU experts while the CPU part stays within the uplink time of the rest; "
                            "FLLIPER_FORMHP_PF_SPLIT_LEARN=0 = static t_s and kappa)", MARK, "ON" if learn_enabled() else "OFF",
                            float(self.ts_meas_us), static, int(self.ts_n), "off(balance only)" if learn_enabled() else "static",
                            float(self.cpu_ms_ewma or 0.0), float(self.h2d_ms_ewma or 0.0), float(self.imb_ms or 0.0), float(self.scale))
        except Exception:  # noqa: BLE001 -- an instrument
            pass

    @staticmethod
    def round_has_cpu_or_stream(cpu_ms: float, h2d_ms: float) -> bool:
        return float(cpu_ms) > 0.0 or float(h2d_ms) > 0.0

    def take_round(self) -> Dict[str, float]:
        """The round's counters (reset), plus ``scale`` (the live scale during the round) and ``scale_after`` (after the
        formhp-smallpf-1030 stale-price decay: a round without a CPU part pulls the scale RECOVER of the way back to 1.0)."""
        r = dict(self.round)
        for k in self.total:
            self.total[k] += r[k]
            self.round[k] = 0 if isinstance(r[k], int) else 0.0
        r["scale"] = self.scale
        if r["windows"] == 0 and self.scale != 1.0 and scale_recover_enabled():
            s = 1.0 + (self.scale - 1.0) * (1.0 - RECOVER)
            self.scale = 1.0 if abs(s - 1.0) < RECOVER_SNAP else s
            self.recovered += 1
            if r["scale_blocked"] and (self.recovered == 1 or self.recovered % 50 == 0):
                logger.info("%s SCALE-RECOVER n=%d scale %.2f -> %.2f: %d routed windows decided, %d experts kept off the CPU by "
                            "the scale alone, no CPU part measured this round (a stale price decays toward the store's 1.0; "
                            "FLLIPER_FORMHP_PF_SPLIT_SCALE_RECOVER=0 = keep it)", MARK, self.recovered, r["scale"], self.scale,
                            r["decided"], r["scale_blocked"])
        r["scale_after"] = self.scale
        return r

    def describe(self) -> str:
        h, c, k = self.stream_rates_ms()
        return (f"cpu={self.pe:.1f}us/expert,{self.pr:.1f}us/row ({self.cpu_source}) x scale {self.scale:.2f}; stream "
                f"h2d+convert={(h + c) * 1000:.0f}us/expert + {k * 1000:.2f}us/row -> R*={self.r_star():.1f} rows")


def native_cpu_kernel() -> bool:
    """True when the CPU tier runs the NVFP4 / i4 AVX2 kernels the seeds were measured on (formb18 / formb43); False = a format's own
    row kernel (KERNEL_EXT: GGUF ggml vec_dot, grouped-blk) -- the seeds do not price it."""
    try:
        from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as _k

        return _k.tier_kernel() != _k.KERNEL_EXT
    except Exception:  # noqa: BLE001 -- bare tests: the seeds
        return True


def _exl3_x3() -> bool:
    try:
        from flliper.srt.expfmt.kernel_impl import exl3_cpu as _xc
        from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as _k

        return _k._cpu_word() == "exl3-trellis" and _xc.active_kernel() == "x3"
    except Exception:  # noqa: BLE001 -- another format / no kernel module: the fit
        return False


def _exl3_size() -> float:
    """This boot's expert against the one :data:`EXL3_X3_PER_EXPERT_US` was measured on."""
    try:
        from flliper.srt import formhp_plan as P

        return max(0.25, min(4.0, float(P.expert_layer_bytes()) / EXL3_X3_EXPERT_BYTES))
    except Exception:  # noqa: BLE001 -- no plan: the price as measured
        return 1.0


def cpu_costs_from_store(boot: Any = None) -> Tuple[float, str]:
    """(CPU us per touched expert, source): the FORMHP-TIER-COST recorder of this boot (its fit, else the entry it started from),
    else the seed (named) -- for a format's own CPU kernel no seed (formhp-coldh2d-1031): :data:`UNMEASURED_US` until measured."""
    if _exl3_x3():
        return EXL3_X3_PER_EXPERT_US * _exl3_size(), "bank 23.12. of the EXL3 int16 kernel, by the expert's bytes; the measured CPU parts scale it"
    try:
        from flliper.srt import formhp_tier_cost as tc

        rec = tc.active()
        if rec is not None:
            ab = rec.fits["cpu"].solve()
            # nemochonk-1219 (e10): a fit whose per-expert term is 0 is no price (the points do not tell "per expert" from "per request";
            # device 19.12.2026 ``cpu=316.9+0/expert(fit n=84 ...)`` -- this line returned 0.0: a CPU tier that costs nothing,
            # so every cold expert of a routed prefill window would have gone to the CPU engine, 3.4 ms an expert and token)
            if ab is not None and float(ab[1]) > 0.0:
                return float(ab[1]), f"{tc.MARK} fit of this boot (n={rec.fits['cpu'].n})"
            prev = rec.previous or {}
            if isinstance(prev.get("cpu"), dict) and float(prev["cpu"].get("per_expert_us", 0) or 0) > 0:
                return float(prev["cpu"]["per_expert_us"]), f"{tc.MARK} store entry boot={prev.get('boot', '?')}"
    except Exception:  # noqa: BLE001
        pass
    if not native_cpu_kernel():
        return UNMEASURED_US, ("unmeasured: the CPU tier runs the format's own row kernel (no seed prices it) -- every cold row "
                               "streams until this boot's FORMHP-TIER-COST fit")
    return SEED_CPU_PER_EXPERT_US, "seed formb43 FORMHP-TIER-COST cpu 52.91 us/expert"
