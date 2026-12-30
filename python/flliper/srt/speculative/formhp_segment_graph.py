# SPDX-License-Identifier: Apache-2.0
"""formhp-selaccgraph-1028: a decode-round SEGMENT (a device-only op chain behind Python launchers) as ONE graph replay
(FORMHP-SEGGRAPH). First user: the DFlash2 selector accept (``DFlashWorkerV2._selector_sampling_accept``: q-guard scatter,
temperature softmax / top-k-p target probs, two ``torch.rand`` rows, the Triton chain sampling, the bonus gather, the
zeroing scatters) -- DSTEP ``a_acc`` on sampled rounds, cpu_by 0.98-1.12 ms at bs1 (boot 1b67d81a27), 1.78 at bs6.

Generic contract (caller side): ``run(key_extra, staged, pinned, mutable, zero_check, body, eager)``

* ``staged`` -- the small per-round inputs; copied into static buffers before every replay (one ``_foreach_copy_``). Key:
  dtype + shape (+ None-ness).
* ``pinned`` -- EVERY other tensor the body touches that outlives a call (big inputs such as the verify logits, persistent
  buffers such as the dense q buffer, the q-guard counters, module-level caches such as the chain-verify buffers): its
  data pointer, shape, stride and dtype are in the key, so a re-allocated buffer is a new key; the entry also HOLDS them,
  so a captured address is never freed under the graph.
* ``key_extra`` -- every host value the body branches on or launches with (bs, block, vocab, sampling flags, ...).
* ``body(*statics)`` -> tuple of output tensors; must be device-only (a host read makes the capture fail -> key eager).
* ``eager()`` -> the same body on the LIVE inputs (the caller's eager path); ``mutable`` -- pinned tensors the body
  updates in place (counters); ``zero_check`` -- a pinned buffer the body must leave all-zero.

Returned: a tuple of FRESH output tensors (cloned after the replay, so a consumer that holds round N's result across round
N+1 -- overlap copy streams, next_draft_input -- never sees it overwritten), or None = the caller runs its eager path.

LIVE SELF-TEST (before the first capture of every key; the round's own inputs): RNG state + mutable state saved -> ``eager()``
(A, the round's real work) -> state + RNG restored -> capture on statics -> state + RNG restored again (a no-op for a real
capture, which executes nothing) -> stage -> replay (B). Pass = every output byte equal, every mutable byte equal, the
zero buffer as clean as after A, and the generator advanced to exactly A's state (the graph-safe philox bookkeeping of
torch: same seed, same offsets, same numbers). Pass -> B is the round's result and the key replays from now on. Fail or a
capture error -> the state after A is put back (counters, generator, zero buffer) and A is the round's result; the key
stays eager, named once (``FORMHP-SEGGRAPH SELFTEST FAIL`` / ``capture failed``). Either way the round ran exactly once.

Counter (decision 28.10.): one line per segment every ``FLLIPER_FORMHP_SEGGRAPH_EVERY`` calls (default 256):
``FORMHP-SEGGRAPH name=<seg> rank=<r> n=<calls> graph=<replays> eager=<n> by=<cause>:<n>,... keys=<n>``; causes off /
device / warmup / selftest / error. Keys are capped (``max_keys``, default 64; the oldest is dropped with its graph).

Switch per segment (default ON, rule 14.10.): ``FLLIPER_FORMHP_SELACC_GRAPH`` for the selector accept; 0 = eager.

Fremdprojekte: Basalt src/core/verify.cpp ``capture_commit_batch`` (MIT; the round's post-verify work captured per batch
shape); vLLM V1 / sglang CUDA-graph runners (Apache-2.0; static inputs refreshed before replay); PyTorch CUDA-graph RNG
(BSD; philox seed/offset registered with the graph, the reason a captured ``torch.rand`` draws the eager numbers).
"""

from __future__ import annotations

import logging
import os
import time
from collections import OrderedDict
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

from flliper.srt.layers.attention.formhp_commit_graph import _TorchGraph

logger = logging.getLogger(__name__)

MARK = "FORMHP-SEGGRAPH"
CAUSES = ("off", "device", "warmup", "selftest", "error")

#: formhp-exl3-1121 (warm 2) -- FINDING 22.11.: in 10 of the last 70 boots (NVFP4 and EXL3 alike) ONE variant of ONE rung failed its self-test with exactly one sampled token one or
#: two ids beside the eager one ("first_diff=out[1] (8,):int64 n_diff=1 first=6 eager=208719 replay=208720"; 77178/77177, 111343/111344, 242630/242628, ...): the same kernels on
#: the same inputs with the same RNG word, a draw that fell on a rounding boundary of the cumulative mass (the body sums the vocabulary with ``torch.cumsum``, which PyTorch documents
#: as not bit-reproducible on CUDA). The probe was forgotten, the family stayed "swept", nothing asked again -- "seg:bs8 by=11 of 12 selacc variants captured", BOOT FAIL (the
#: scheduler-side recording has no variant phases that would bring the variant later).
#: A family whose sweep left variants out is swept AGAIN at its next round -- other logits, other uniforms -- at most this many times; a graph that is really wrong fails every time.
SWEEP_RETRIES = 2
ENV_SWEEP_RETRIES = "FLLIPER_FORMHP_SEGGRAPH_SWEEP_RETRIES"


def sweep_retries() -> int:
    """How often a family's sweep is run again for the variants its probes left out (``FLLIPER_FORMHP_SEGGRAPH_SWEEP_RETRIES``, default 2; 0 = one sweep, the form of before)."""
    raw = os.environ.get(ENV_SWEEP_RETRIES, "").strip()
    if not raw:
        return SWEEP_RETRIES
    try:
        return max(0, int(float(raw)))
    except ValueError:
        return SWEEP_RETRIES


class SamplingProxy:
    """What the accept reads of SamplingBatchInfo, bound to static buffers."""

    __slots__ = (
        "temperatures", "top_ks", "top_ps", "need_top_k_sampling", "need_top_p_sampling", "min_ps", "need_min_p_sampling",
    )

    def __init__(
        self, *, temperatures, top_ks, top_ps, need_top_k_sampling, need_top_p_sampling, min_ps=None, need_min_p_sampling=False
    ):
        self.temperatures = temperatures
        self.top_ks = top_ks
        self.top_ps = top_ps
        self.need_top_k_sampling = need_top_k_sampling
        self.need_top_p_sampling = need_top_p_sampling
        # formhp-samplerparity-1029: min_p is part of the verify target (the normal sampler's distribution)
        self.min_ps = min_ps
        self.need_min_p_sampling = need_min_p_sampling


class DraftProxy:
    """What the accept reads of DFlashDraftInputV2 (two host values)."""

    __slots__ = ("max_top_k", "uniform_top_k_value")

    def __init__(self, *, max_top_k, uniform_top_k_value):
        self.max_top_k = max_top_k
        self.uniform_top_k_value = uniform_top_k_value


def _env_on(name: str) -> bool:
    return os.environ.get(name, "1").strip().lower() not in ("0", "false", "off", "no", "")


def _skey(t: Optional[torch.Tensor]):
    return None if t is None else (t.dtype, tuple(t.shape))


def _pkey(t: Optional[torch.Tensor]):
    return None if t is None else (t.data_ptr(), tuple(t.shape), t.stride(), t.dtype)


def _mem_snapshot() -> Optional[Tuple[int, int]]:
    """(torch reserved bytes, driver free bytes) of the current device, or None without CUDA (the reading formhp_cxx_tail._book_pool takes for a recording)."""
    try:
        if not torch.cuda.is_available():
            return None
        reserved = int(torch.cuda.memory_stats().get("reserved_bytes.all.current", 0))
        free, _total = torch.cuda.mem_get_info()
        return reserved, int(free)
    except Exception:  # noqa: BLE001
        return None


#: formhp-eqchunk-1121: a self-test's byte compare reads this many bytes per step (the comparison mask of a step is this large, never the tensor's size)
EQ_CHUNK_BYTES = 4 << 20


def bytes_equal_chunked(x: torch.Tensor, y: torch.Tensor, chunk: Optional[int] = None) -> bool:
    """Are two FLAT uint8 views equal, compared in pieces of ``chunk`` bytes (default :data:`EQ_CHUNK_BYTES`).

    formhp-eqchunk-1121 (an OOM is an allocation that did not go through the distributor -- find it): ``torch.equal`` on a CUDA tensor
    builds the WHOLE comparison mask first (``eq(a, b).all()``: one bool per element, so one byte per byte of a uint8 view). The self-test of a sampling key
    compares the logits buffer (128 rows x the vocabulary, bf16 = 62 MiB) and asked the driver for another 62 MiB that no post carries -- the CUDA OOM of the
    boots of 20./21.11. (``formhp_df_full.py after_load ... Tried to allocate 62.00 MiB``, 25-47 MiB free). In pieces the mask is ``chunk``
    bytes at most; the verdict is the same bytes compared (first difference ends it)."""
    n = int(x.numel())
    if n != int(y.numel()):
        return False
    step = max(1, int(EQ_CHUNK_BYTES if chunk is None else chunk))
    for i in range(0, n, step):
        if not torch.equal(x[i:i + step], y[i:i + step]):
            return False
    return True


def _bytes_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    return bytes_equal_chunked(a.contiguous().reshape(-1).view(torch.uint8), b.contiguous().reshape(-1).view(torch.uint8))


class _Entry:
    __slots__ = ("seen", "graph", "statics", "holder", "refs", "dead", "family", "t_new", "variant")

    def __init__(self):
        self.seen = 0
        self.graph = None
        self.statics: Optional[List[Optional[torch.Tensor]]] = None
        self.holder: List[tuple] = []
        self.refs: List[torch.Tensor] = []
        self.dead: Optional[str] = None
        self.family: Optional[tuple] = None   # §15: the family key of a variant entry (shared statics + outputs)
        self.t_new: float = 0.0
        self.variant: Optional[tuple] = None


class _Family:
    """§15 (sampling as data, design (b)): every variant of one family (same staged shapes, same pinned tensors; the variant = the host
    values the body branches on, e.g. the sampling flags) replays on the SAME static inputs and writes the SAME output buffers -- a recording
    that launched one variant's graph can launch another's in its place (the engine's ``OP_GRAPH`` is switched by the host per batch)."""

    __slots__ = ("statics", "outs", "variants")

    def __init__(self):
        self.statics: Optional[List[Optional[torch.Tensor]]] = None
        self.outs: Optional[List[torch.Tensor]] = None
        self.variants: List[tuple] = []


class SegmentGraph:
    def __init__(
        self,
        name: str,
        *,
        switch_env: str,
        graph_cls: Callable = _TorchGraph,
        require_cuda: bool = True,
        warmup: int = 2,
        every: Optional[int] = None,
        max_keys: int = 64,
        rank: int = 0,
    ):
        self.name = name
        self._on = _env_on(switch_env)
        self._graph_cls = graph_cls
        self._require_cuda = require_cuda
        self._warmup = int(warmup)
        if every is None:
            try:
                every = int(os.environ.get("FLLIPER_FORMHP_SEGGRAPH_EVERY", "256"))
            except ValueError:
                every = 256
        self._every = int(every)
        self._max_keys = int(max_keys)
        self.evicted = 0          # CX1B3: entries dropped by the cap (each one is a graph a live round would capture again)
        self.sweep_mib = 0.0      # CX1B3: device memory the sweeps took (max of torch-reserved growth and driver-free drop), summed over families
        self.sweep_ms = 0.0
        self.last_family_mib = 0.0   # CX2B5: the measured MiB of the LAST swept family -- the next family's estimate for the distributor's scope
        self.last_ratio = 1.0        # CX3B5: measured / formula of the last family (clipped 1..4): the next family's formula is scaled by it
        self.sweep_refused = 0       # CX2B5: sweeps the distributor refused by name (the variant phases run instead)
        self._rank = rank
        self._ents: "OrderedDict[tuple, _Entry]" = OrderedDict()
        self._fams: Dict[tuple, _Family] = {}
        self._swept: set = set()
        self._sweep_tries: Dict[tuple, int] = {}   # formhp-exl3-1121 (warm 2): sweeps run per family (the first + its retries)
        self.sweep_retried = 0                     # sweeps run again for variants an earlier one left out
        self._named: set = set()
        self.counts: Dict[str, int] = {c: 0 for c in CAUSES}
        self.counts["graph"] = 0
        self._win = dict(self.counts)
        self._n = 0

    @property
    def on(self) -> bool:
        return self._on

    # -- per round ---------------------------------------------------------------------------------------------------------

    def run(
        self,
        *,
        key_extra: tuple,
        staged: Sequence[Optional[torch.Tensor]],
        pinned: Sequence[Optional[torch.Tensor]],
        body: Callable[..., tuple],
        eager: Callable[[], tuple],
        mutable: Sequence[torch.Tensor] = (),
        zero_check: Optional[torch.Tensor] = None,
        variant: Optional[tuple] = None,
    ) -> Optional[tuple]:
        """``variant`` (§15): the host values the body branches on beyond ``key_extra``; entries of one (key_extra, shapes, pinned)
        FAMILY share static inputs and output buffers, so a recorded launch can be switched between variants (:meth:`variant_graph`)."""
        out = self._run(key_extra, staged, pinned, body, eager, mutable, zero_check, variant)
        self._n += 1
        if self._every > 0 and self._n % self._every == 0:
            try:
                self._line()
            except Exception:  # noqa: BLE001 - never raise after the segment ran (the caller would run it again)
                pass
        return out

    def _eager(self, cause: str) -> None:
        self.counts[cause] += 1
        return None

    def _keys(self, key_extra, staged, pinned, variant) -> Tuple[tuple, Optional[tuple]]:
        base = (key_extra, tuple(_skey(t) for t in staged), tuple(_pkey(t) for t in pinned))
        if variant is None:
            return base, None
        return (base, ("variant", variant)), base

    def _run(self, key_extra, staged, pinned, body, eager, mutable, zero_check, variant=None) -> Optional[tuple]:
        from flliper.srt.speculative.formhp_round_record import active as _cxx_recording

        rec = _cxx_recording()
        if rec is not None:
            return self._recorded(rec, key_extra, staged, pinned, variant)
        if not self._on:
            return self._eager("off")
        if self._require_cuda:
            for t in list(staged) + list(pinned):
                if t is not None and not t.is_cuda:
                    return self._eager("device")
        key, fam = self._keys(key_extra, staged, pinned, variant)
        e = self._ents.get(key)
        if e is None:
            e = self._ents[key] = _Entry()
            e.family, e.variant = fam, variant
            if fam is not None:
                f = self._fams.setdefault(fam, _Family())
                f.variants.append(variant)
                if len(f.variants) > 1:
                    # §15: a new variant of a family that already exists -- live (after the boot's warm phases) this is a combination the
                    # warm phases did not bring; its warm-up + capture rounds are named (the tail counts them as ``selacc_capture``)
                    e.t_new = time.perf_counter()
                    logger.info("%s name=%s new variant %s of family bs=%s (variants=%d) -- %d eager round(s) + capture", MARK, self.name,
                                variant, key_extra[0] if key_extra else "?", len(f.variants), self._warmup)
            while len(self._ents) > self._max_keys:
                old_key, old_e = self._ents.popitem(last=False)
                self.evicted += 1
                if self.evicted == 1 or self.evicted % 64 == 0:   # CX1B3: a dropped entry = a graph captured again at run time (never) -- named, counted, in the status / verdict
                    try:
                        ebs = old_key[0][0][0]
                    except Exception:  # noqa: BLE001
                        ebs = "?"
                    logger.warning("%s name=%s EVICT entry of bs=%s variant=%s (cap max_keys=%d, evicted=%d): raise FLLIPER_FORMHP_SELACC_MAX_KEYS -- this variant captures again live", MARK, self.name,
                                   ebs, getattr(old_e, "variant", None), self._max_keys, self.evicted)
        if e.dead is not None:
            return self._eager(e.dead)
        if e.graph is None:
            e.seen += 1
            if e.seen <= self._warmup:
                return self._eager("warmup")
            return self._first(e, staged, pinned, body, eager, list(mutable), zero_check)
        torch._foreach_copy_([s for s in e.statics if s is not None], [t for t in staged if t is not None])
        e.graph.replay()
        self.counts["graph"] += 1
        return tuple(o.clone() for o in e.holder[-1])

    # -- CX1B3 (formhp-cxxwarm-direkt-b3-1113): every variant of a family in ONE step, straight from the code -------------------------------------

    def family_counts(self) -> Dict[Any, int]:
        """{key_extra[0] (the batch size of the family): variant entries with a captured graph} -- the boot's check that every planned variant exists. A batch size can carry more
        than one family (guard / verify-lens shape): the MINIMUM over its families is reported, so a half-swept family is never hidden by a full one."""
        fams: Dict[tuple, int] = {}
        for key, e in self._ents.items():
            if e.variant is None:
                continue
            fams.setdefault(key[0], 0)
            if e.graph is not None and e.dead is None:
                fams[key[0]] += 1
        out: Dict[Any, int] = {}
        for base, n in fams.items():
            try:
                bs = base[0][0]
            except Exception:  # noqa: BLE001 - a key of another shape: not counted
                continue
            out[bs] = n if bs not in out else min(out[bs], n)
        return out

    def sweep_estimate_mib(self, start_mib: float, formula_mib: float = 0.0, floor_mib: float = 8.0) -> float:
        """What the next family's sweep asks the distributor for (``CardLedger.scope``). CX3B5: with a ``formula_mib`` (the parity filter's booked copies of THIS family: 3 x rows x vocab x 4 B,
        the figure ``FORMHP-SAMPLER-PARITY`` prints as "3 copies (121.2 MiB each)" at 128 rows) the estimate is that formula times the MEASURED ratio of the previous family (measured torch
        growth / its formula, clipped 1..4; 1 before the first); without a formula the previous family's measured MiB, before the first the fixed start value. Never below ``floor_mib`` (a
        zero ask would be no decision)."""
        if formula_mib > 0.0:
            v = float(formula_mib) * float(self.last_ratio)
        else:
            v = self.last_family_mib if self.last_family_mib > 0.0 else float(start_mib)
        return max(float(floor_mib), float(v))

    def refuse_sweep(self, key_extra: tuple, staged: Sequence[Optional[torch.Tensor]], pinned: Sequence[Optional[torch.Tensor]], est_mib: float, why: str) -> None:
        """CX2B5: the distributor refused this family's sweep BY NAME before anything allocated: nothing was captured, the family counts as handled (no retry every round), the count is
        kept for the status / KEYS line, and the boot's seg gate sees the missing variants and runs their variant phases instead."""
        try:
            _key0, fam0 = self._keys(key_extra, staged, pinned, ("sweep",))
            self._swept.add(fam0)
        except Exception:  # noqa: BLE001
            pass
        self.sweep_refused += 1
        if self._rank == 0:
            logger.warning("%s name=%s SWEEP REFUSED bs=%s by the distributor (scope %.1f MiB: %s) -- nothing captured, the variant phases run for this rung (refused=%d)", MARK,
                           self.name, key_extra[0] if key_extra else "?", est_mib, str(why)[:200], self.sweep_refused)

    def family_stats(self) -> Tuple[int, int]:
        """CX2B5 (review hint): (families seen, the most families of ONE batch size) measured from the entries -- the family key holds verify_lens and the pinned tensors' data pointers, so a
        batch size can carry more than the assumed 2 (``segment_cap``)."""
        per: Dict[Any, set] = {}
        for key in self._ents:
            try:
                per.setdefault(key[0][0][0], set()).add(key[0])
            except Exception:  # noqa: BLE001
                continue
        return sum(len(v) for v in per.values()), max((len(v) for v in per.values()), default=0)

    def sweep_done(self, key_extra: tuple, staged: Sequence[Optional[torch.Tensor]], pinned: Sequence[Optional[torch.Tensor]]) -> bool:
        """Has the sweep of this family (key_extra / shapes / pinned) run already? (one dict read per round while a recording runs)"""
        _key, fam = self._keys(key_extra, staged, pinned, ("sweep",))
        return fam in self._swept

    def sweep(
        self,
        *,
        key_extra: tuple,
        staged: Sequence[Optional[torch.Tensor]],
        pinned: Sequence[Optional[torch.Tensor]],
        mutable: Sequence[torch.Tensor] = (),
        zero_check: Optional[torch.Tensor] = None,
        variants: Sequence[Tuple[tuple, Callable[..., tuple]]] = (),
        formula_mib: float = 0.0,
    ) -> Tuple[int, int, int]:
        """The boot's direct recording of a family: the variants of ``variants`` ((variant, body) pairs;
        the body takes the staged tensors) that the family does not have yet get their warm-up rounds and their self-test capture HERE, on the round's own staged inputs, in one call -- not
        one decode phase each. Same machinery as a live round (:meth:`run` -> ``_first``: eager == replay byte for byte, RNG offsets equal), so a captured variant is exactly the entry a real
        batch of that variant would have made. A probe that does not capture (error / self-test) is FORGOTTEN, not left dead: the variant stays free for its first real round. The
        mutable state (counters, RNG word) is put back as it was before the sweep. -> (captured now, already there, failed). Never raises."""
        from flliper.srt.speculative.formhp_round_record import active as _cxx_recording

        if not self._on or _cxx_recording() is not None:
            return 0, 0, 0
        dev_t = next((t for t in list(staged) + list(pinned) if t is not None), None)
        if dev_t is None or (self._require_cuda and not dev_t.is_cuda):
            return 0, 0, 0
        cuda = dev_t.is_cuda
        if cuda and torch.cuda.is_current_stream_capturing():
            return 0, 0, 0
        _key0, fam0 = self._keys(key_extra, staged, pinned, ("sweep",))
        self._swept.add(fam0)
        tries = self._sweep_tries[fam0] = int(self._sweep_tries.get(fam0, 0)) + 1
        t0 = time.perf_counter()
        mut0 = [m.clone() for m in mutable]
        rng0 = torch.cuda.get_rng_state(dev_t.device) if cuda else None
        snap0 = _mem_snapshot()
        got = had = bad = 0
        try:
            for variant, body in variants:
                key, _fam = self._keys(key_extra, staged, pinned, variant)
                e = self._ents.get(key)
                if e is not None and e.graph is not None:
                    had += 1
                    continue
                if e is not None and e.dead is not None:
                    continue
                try:
                    for _ in range(self._warmup + 1):  # ``warmup`` eager rounds, then the self-test capture (run -> _first)
                        self._run(key_extra, staged, pinned, body, lambda b=body: b(*staged), list(mutable), zero_check, variant)
                except Exception as exc:  # noqa: BLE001 - a probe that throws is forgotten, the family goes on
                    logger.warning("%s name=%s SWEEP probe %s raised: %r (forgotten)", MARK, self.name, variant, exc)
                e = self._ents.get(key)
                if e is not None and e.graph is not None and e.dead is None:
                    got += 1
                else:
                    bad += 1
                    self._ents.pop(key, None)
                    f = self._fams.get(_fam)
                    if f is not None and variant in f.variants:
                        f.variants.remove(variant)
        finally:
            try:
                self._restore(mutable, mut0, rng0, dev_t)
            except Exception as exc:  # noqa: BLE001
                logger.warning("%s name=%s SWEEP could not restore the state: %r", MARK, self.name, exc)
        ms = (time.perf_counter() - t0) * 1e3
        snap1 = _mem_snapshot()
        torch_mib = drv_mib = 0.0
        if snap0 is not None and snap1 is not None:
            torch_mib = max(0.0, (snap1[0] - snap0[0]) / float(1 << 20))
            drv_mib = max(0.0, (snap0[1] - snap1[1]) / float(1 << 20))
        # CX3B5 (BS16F: "SWEEP bs=16 ... reserved_mib=+3128.0 (torch +360.0, driver +3128.0)"): the graphs live in torch's allocator (ONE shared pool, _TorchGraph) -- the growth of
        # torch's reserved bytes is what the sweep took (+360 = the 3 parity-filter copies of 121.2 MiB, FORMHP-SAMPLER-PARITY at 128 rows). The driver's free-memory drop is PROCESS-WIDE: the
        # sweep sat ~2 s in a host sync (``torch.count_nonzero`` in _first, LOOP-ITER-SLOW-STACK open_ms=2077) while the Hauptverteiler mapped 4763 MiB beside it (FORMHP-DRVROOM).
        # So the booked / summed figure is the torch growth; the driver figure is printed as information only.
        add = torch_mib
        self.sweep_mib += add
        if snap0 is not None and snap1 is not None and tries == 1:   # (a retry captures one or two variants: its small growth is no estimate of a family)
            self.last_family_mib = add   # CX2B5: the measured value of this family = the next family's estimate
            if formula_mib > 0.0 and add > 0.0:
                self.last_ratio = min(4.0, max(1.0, add / float(formula_mib)))
        self.sweep_ms += ms
        again = bad > 0 and tries <= sweep_retries()
        if again:
            # formhp-exl3-1121 (warm 2): the family is not handled yet -- its next round sweeps the variants left out again (they were forgotten above), on that round's inputs
            self._swept.discard(fam0)
        if tries > 1:
            self.sweep_retried += 1
            if self._rank == 0:
                logger.info("%s name=%s SWEEP RETRY %d/%d bs=%s: captured=%d already=%d failed=%d -- %s", MARK, self.name, tries - 1, sweep_retries(),
                            key_extra[0] if key_extra else "?", got, had, bad,
                            "every variant of the family is captured now" if bad == 0 else
                            ("asked again at the family's next round" if again else "the variants left out stay eager until their first real round (named in the boot's verdict)"))
        if self._rank == 0:
            logger.info("%s name=%s SWEEP bs=%s variants=%d captured=%d already=%d failed=%d ms=%.1f reserved_mib=+%.1f (torch +%.1f; driver +%.1f is process-wide, information only) sweep_total_mib=%.1f entries=%d/%d evicted=%d "
                        "(one step per family, no decode phase per variant)", MARK, self.name, key_extra[0] if key_extra else "?", len(variants), got, had, bad, ms, add, torch_mib, drv_mib,
                        self.sweep_mib, len(self._ents), self._max_keys, self.evicted)
        return got, had, bad

    def variant_graph(self, family: tuple, variant: tuple) -> Optional[Any]:
        """§15: the captured graph of ``variant`` in ``family`` (None: not captured yet / dead) -- what the tail switches its recorded
        launch to for a batch with these host values."""
        e = self._ents.get((family, ("variant", variant)))
        if e is None or e.graph is None or e.dead is not None:
            return None
        return e.graph

    def _recorded(self, rec, key_extra, staged, pinned, variant=None) -> tuple:
        """formhp-cxxloop-1029: inside the C++ round engine's recording. A key with its graph: the statics copy is captured, the
        graph is launched by the engine (a nested op), the outputs are captured clones. Anything else (switch off, no graph yet,
        a dead key) would warm up / self-test / capture INSIDE the engine's capture: the recording ends (RecordUnsupported), the
        segment's own state (warm-up counts, verdicts) untouched."""
        from flliper.srt.speculative.formhp_round_record import RecordDeferred, RecordUnsupported

        if not self._on:
            raise RecordUnsupported(f"{MARK} name={self.name}: switched off (an eager body is not recorded)")
        key, fam = self._keys(key_extra, staged, pinned, variant)
        e = self._ents.get(key)
        if e is not None and e.dead is not None:
            raise RecordUnsupported(f"{MARK} name={self.name}: the key has no graph (dead: {e.dead})")
        if e is None or e.graph is None:
            # cxx-dauerschleife-1105 §14 (230cz: ``SELFTEST FAIL ... bs2 ... selacc: the key has no graph (not captured yet)`` killed the
            # bs2 tail key for the process -> key_unarmed:618): a segment key that is not captured YET is a property of the round -- its own
            # warm-up (``warmup`` eager calls, then the self-test capture) runs on the Python rounds that follow; the tail key stays warm and
            # records again once the segment has its graph. Raised before this segment's first CUDA call (the capture ends clean).
            self.counts["record_wait"] = self.counts.get("record_wait", 0) + 1
            raise RecordDeferred(f"{MARK} name={self.name}: the key has no graph (not captured yet: {e.seen if e is not None else 0} of "
                                 f"{self._warmup} warm-up calls seen)")
        self._ents.move_to_end(key)
        torch._foreach_copy_([s for s in e.statics if s is not None], [t for t in staged if t is not None])
        kw = {"switch": (self, fam, variant)} if fam is not None else {}  # §15: only a family launch is switchable (old recorders: no kwarg)
        rec.nested(e.graph, f"seg.{self.name}", keep=(e.statics, e.holder, e.refs),
                   lookup=lambda k=key: getattr(self._ents.get(k), "graph", None), **kw)
        return tuple(o.clone() for o in e.holder[-1])

    # -- the self-test round -----------------------------------------------------------------------------------------------

    def _first(self, e: _Entry, staged, pinned, body, eager, mutable, zero_check) -> tuple:
        dev_t = next((t for t in list(staged) + list(pinned) if t is not None), None)
        cuda = dev_t is not None and dev_t.is_cuda
        rng0 = torch.cuda.get_rng_state(dev_t.device) if cuda else None
        mut0 = [m.clone() for m in mutable]
        out_a = tuple(eager())  # the round's real work: from here on the round must return an output
        rng_a = torch.cuda.get_rng_state(dev_t.device) if cuda else None
        mut_a = [m.clone() for m in mutable]
        za = int(torch.count_nonzero(zero_check)) if zero_check is not None else 0
        err = None
        ok = False
        g = None
        statics = None
        holder: List[tuple] = []
        diff = "-"
        fam = self._fams.get(e.family) if e.family is not None else None
        try:
            self._restore(mutable, mut0, rng0, dev_t)
            if fam is not None and fam.statics is not None:
                statics = fam.statics  # §15: every variant of the family replays on the same static inputs
            else:
                statics = [None if t is None else torch.empty_like(t) for t in staged]
            torch._foreach_copy_([s for s in statics if s is not None], [t for t in staged if t is not None])
            g = self._graph_cls()
            if fam is not None:
                if fam.outs is None:
                    fam_outs = [torch.empty_like(o) for o in out_a]
                else:
                    fam_outs = fam.outs
                if len(fam_outs) != len(out_a) or any(f.shape != o.shape or f.dtype != o.dtype for f, o in zip(fam_outs, out_a)):
                    raise RuntimeError("a variant's outputs do not match the family's output buffers")

                def _cap():
                    outs = tuple(body(*statics))
                    for f, o in zip(fam_outs, outs):
                        f.copy_(o)  # §15: every variant writes the family's output buffers (a switched launch feeds the same readers)
                    holder.append(tuple(fam_outs))

                g.capture(_cap)
            else:
                g.capture(lambda: holder.append(tuple(body(*statics))))
            self._restore(mutable, mut0, rng0, dev_t)  # a real capture executed nothing: a no-op there
            torch._foreach_copy_([s for s in statics if s is not None], [t for t in staged if t is not None])
            g.replay()
            out_b = holder[-1]
            diff = _first_diff(out_a, out_b, mutable, mut_a, zero_check, za, rng_a, dev_t)  # §46: named in the FAIL line
            ok = (
                len(out_b) == len(out_a)
                and all(_bytes_equal(a, b) for a, b in zip(out_a, out_b))
                and all(_bytes_equal(m, a) for m, a in zip(mutable, mut_a))
                and (zero_check is None or int(torch.count_nonzero(zero_check)) == za)
                and (rng_a is None or torch.equal(torch.cuda.get_rng_state(dev_t.device), rng_a))
            )
        except Exception as exc:  # noqa: BLE001 - not capturable: the key runs eager
            err = exc
            ok = False
        if ok:
            e.graph = g
            e.statics = statics
            e.holder = holder
            e.refs = [t for t in pinned if t is not None]
            self.counts["graph"] += 1
            if fam is not None:
                fam.statics = statics
                fam.outs = list(holder[-1])
                if e.t_new:
                    logger.info("%s name=%s variant %s captured: %.1f ms from its first round (%d eager + self-test capture)", MARK,
                                self.name, e.variant, (time.perf_counter() - e.t_new) * 1e3, self._warmup)
            if ("ok", self._rank) not in self._named and self._rank == 0:
                self._named.add(("ok", self._rank))
                logger.info("%s name=%s selftest ok (first key; graph replay == eager, RNG offsets equal)", MARK,
                            self.name)
            return tuple(o.clone() for o in holder[-1])
        # put the state after A back: counters, generator, the zero buffer
        try:
            self._restore(mutable, mut_a, rng_a, dev_t)
            if zero_check is not None and za == 0 and int(torch.count_nonzero(zero_check)) != 0:
                zero_check.zero_()
        except Exception as exc2:  # noqa: BLE001
            logger.warning("%s name=%s could not restore the eager state after a failed self-test: %r", MARK,
                           self.name, exc2)
        from flliper.srt import formhp_capture_gate as _cgm

        if isinstance(err, _cgm.GateBusy):
            # review-capgate-1110 A2 (the pattern of formhp_pdl.py: "NOT GRADED"): a busy capture gate says nothing about the key -- no ``dead``, the round used the eager result,
            # the next round of this key captures again; counted and named at the 1st and every 64th
            self.counts["gate_busy"] = self.counts.get("gate_busy", 0) + 1
            n = self.counts["gate_busy"]
            if n == 1 or n % 64 == 0:
                logger.info("%s name=%s capture NOT GRADED rank=%d: the capture gate did not drain (%s) -- the key stays warm, the next round retries (gate_busy=%d)", MARK,
                            self.name, self._rank, str(err)[:160], n)
            return out_a
        cause = "error" if err is not None else "selftest"
        e.dead = cause
        self.counts[cause] += 1
        tag = (cause, self.name)
        if tag not in self._named:
            self._named.add(tag)
            if err is not None:
                logger.warning("%s name=%s capture failed rank=%d (key stays eager): %r", MARK, self.name, self._rank,
                               err)
            else:
                logger.warning("%s name=%s SELFTEST FAIL rank=%d: graph replay != eager on the round's own inputs "
                               "(key stays eager; the round used the eager result) variant=%s first_diff=%s", MARK, self.name, self._rank,
                               getattr(e, "variant", None), diff)
        return out_a

    @staticmethod
    def _restore(mutable, saved, rng, dev_t) -> None:
        for m, s in zip(mutable, saved):
            m.copy_(s)
        if rng is not None:
            torch.cuda.set_rng_state(rng, dev_t.device)

    def _line(self) -> None:
        if self._rank != 0:
            self._win = dict(self.counts)
            return
        d = {k: self.counts[k] - self._win.get(k, 0) for k in self.counts}
        self._win = dict(self.counts)
        eager = sum(d[c] for c in CAUSES)
        by = ",".join(f"{c}:{d[c]}" for c in CAUSES if d[c])
        logger.info(
            "%s name=%s rank=%d n=%d graph=%d eager=%d by=%s keys=%d record_wait=%d", MARK, self.name, self._rank, d["graph"] + eager,
            d["graph"], eager, by or "-", sum(1 for x in self._ents.values() if x.graph is not None), d.get("record_wait", 0),
        )


def _first_diff(out_a, out_b, mutable, mut_a, zero_check, za, rng_a, dev_t) -> str:
    """§46: the first field where the replay left other bytes than the eager run -- ``out[i]`` / ``mutable[i]`` with its first differing
    element (flat index, eager value, replay value, how many differ), ``zero_check`` (non-zero count), or ``rng`` (the generator state);
    '-' when every compared byte is equal. An instrument: never raises."""
    try:
        if len(out_b) != len(out_a):
            return f"out_len {len(out_a)}!={len(out_b)}"
        for name, xs, ys in (("out", out_a, out_b), ("mutable", mut_a, mutable)):
            for i, (a, b) in enumerate(zip(xs, ys)):
                if a is None or b is None or _bytes_equal(a, b):
                    continue
                fa, fb = a.reshape(-1), b.reshape(-1)
                if fa.shape != fb.shape or fa.dtype != fb.dtype:
                    return f"{name}[{i}] shape/dtype {tuple(a.shape)}:{a.dtype} vs {tuple(b.shape)}:{b.dtype}"
                ne = (fa.view(torch.uint8) != fb.view(torch.uint8)) if fa.dtype.is_floating_point else (fa != fb)
                if fa.dtype.is_floating_point:
                    ne = ne.view(fa.numel(), -1).any(dim=1)
                idx = torch.nonzero(ne).reshape(-1)
                j = int(idx[0]) if idx.numel() else -1
                return (f"{name}[{i}] {tuple(a.shape)}:{str(a.dtype).replace('torch.', '')} n_diff={int(idx.numel())} first={j} "
                        f"eager={fa[j].item() if j >= 0 else '?'} replay={fb[j].item() if j >= 0 else '?'}")
        if zero_check is not None and int(torch.count_nonzero(zero_check)) != za:
            return f"zero_check {za}->{int(torch.count_nonzero(zero_check))}"
        if rng_a is not None and dev_t is not None and not torch.equal(torch.cuda.get_rng_state(dev_t.device), rng_a):
            return "rng_state"
        return "-"
    except Exception as exc:  # noqa: BLE001
        return f"?({type(exc).__name__})"
