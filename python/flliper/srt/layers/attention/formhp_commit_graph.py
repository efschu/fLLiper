# SPDX-License-Identifier: Apache-2.0
"""formhp-commitgraph-1028: the decode round's post-verify GDN / mamba commit as ONE graph launch (FORMHP-COMMITGRAPH).

Why. ``HybridLinearAttnBackend.update_mamba_state_after_mtp_verify`` runs after every verify (DSTEP ``a_mamba``) and is pure
device work: the ReplaySSM cursor advance + circular fold (or the two intermediate scatters), the conv-window roll-back and
the PLE side-state scatters, each once more for the track rows -- 4 to 8 Triton launches, every one through its Python
launcher (argument checks, grid math, stride reads, the Triton launch path). py-spy formb165 TP0 bs1 prices the whole call
at 0.72 ms per round (ReplaySSM commit 0.40 + PLE scatters 0.28); DSTEP formb168 ``cpu_by a_mamba`` 0.65-0.77 ms at bs1 and
0.71 ms at bs6 (there it lies after the host's wait, on the path to the next draft). Nothing in it reads the host, and every
shape, stride and scalar it launches with is a function of the pool tensors and the batch size -- so it can be captured
once per (batch size, track rows yes/no, pool geometry) and replayed: per round one ``_foreach_copy_`` of the round's index
rows into static buffers + one ``CUDAGraph.replay`` (~0.05-0.1 ms with the key check).

Contract (bit-identical by construction): the eager path and the graph run the SAME body (``commit_body``, the former
method bodies moved here); the graph replays exactly the launches the body issues, on exactly the pool tensors,
reading the round's index rows from static buffers that are refreshed before every replay. What could make a replay wrong is
something the capture froze that changes later: a pool tensor re-allocated / re-pointed (KV-elastic, swap), a different
batch size, a different stride. All of it is in the KEY -- data pointer, shape, stride and dtype of every pool tensor, the
scalars, bs, track yes/no, the dtypes of the index rows -- so any change is a new key that warms up eagerly first.

Capture: after ``warmup`` eager rounds of the same key (every Triton specialization compiled), on a private side stream,
``capture_error_mode="thread_local"`` (the swap / KV threads keep running), one shared private pool (the body's only
allocation is the int32 accept-length row). torch.cuda.graph() is NOT used (its enter syncs the device, collects garbage
and empties the cache). A capture that fails leaves nothing executed; the key then stays eager (named once, ``error``).
formhp-cgcapture-1029: the shared pool is held by a never-replayed anchor graph (a dropped self-test graph drained it ->
torch 2.11 ``use_count > 0`` assert on the next capture, formb174), and a capture that fails inside capture_begin /
capture_end is recovered (generator out of capture mode, device routing entry dropped, pool retired) -- see _TorchGraph,
log mark ``FORMHP-GRAPHPOOL``.

SELF-TEST (before the first capture of every key, once): a synthetic copy of the pool -- every pool tensor shrunk to ONE layer
and a few slots / rows with its LIVE strides, dtype and pointer alignment (``shrink_like``), floats random, the ReplaySSM
cursors copied from the live rows -- run twice: eager with inputs X1, and captured with DIFFERENT inputs X0 in the statics,
then X1 staged and replayed. Bitwise equal on every byte AND the commit changed the conv state, or the key stays eager
(``FORMHP-COMMITGRAPH SELFTEST FAIL``). This also compiles every Triton specialization the statics need, before the capture.

Counter (coverage under load, decision 28.10.): every ``FLLIPER_FORMHP_COMMIT_GRAPH_EVERY`` calls (default 256) one
line ``FORMHP-COMMITGRAPH rank=<r> n=<calls> graph=<replayed> eager=<eager> by=<cause>:<n>,... keys=<n>``; causes ``off``
(switch), ``device`` (a tensor not on CUDA), ``trace`` (FLLIPER_767_TRACE reads the host), ``warmup`` (a key's eager
rounds before its capture, incl. every new key), ``selftest`` (the key's self-test failed), ``error`` (capture failed).

Switch: ``FLLIPER_FORMHP_COMMIT_GRAPH`` (default ON, rule 14.10.; 0 = the eager body every round).

Fremdprojekte: Basalt (Basalt, MIT) src/core/verify.cpp ``capture_commit_batch`` / ``commit_slots_begin``: the
verify commit captured once per batch shape and replayed with per-round control words in fixed buffers -- the shape, not
code. vLLM / sglang CUDA-graph runners (Apache-2.0): static input buffers refreshed before replay, capture keyed by bs.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field, fields
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
from flliper.srt import formhp_capture_gate as _cg  # formhp-capgate-1110: a capture is the gate's writer (late binding: ``_cg.CAPTURE_GATE``, reset_for_tests rebinds it)
from flliper.srt.layers.attention import formhp_gdn_aside as _aside  # qwen-v100-1223 (FORMHP-GDN-ASIDE)

logger = logging.getLogger(__name__)

MARK = "FORMHP-COMMITGRAPH"
CAUSES = ("off", "device", "trace", "warmup", "selftest", "error")


def _env_on(name: str) -> bool:
    return os.environ.get(name, "1").strip().lower() not in ("0", "false", "off", "no", "")


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except ValueError:
        return default


@dataclass
class CommitBundle:
    """Every pool tensor and scalar the commit launches with (the live pool's, or a synthetic copy's)."""

    replay: bool  # ReplaySSM spec ring (intermediate ssm is None) vs the intermediate-state scatter route
    conv: torch.Tensor  # conv state pool [L, slots, dim, K-1]
    inter_conv: torch.Tensor  # deduplicated conv windows [L, spec, steps, dim, K-1] (strided view)
    ssm: torch.Tensor  # replay: the temporal checkpoint; else the ssm state pool
    inter_ssm: Optional[torch.Tensor] = None  # intermediate ssm (scatter route only)
    d: Optional[torch.Tensor] = None
    k: Optional[torch.Tensor] = None
    g: Optional[torch.Tensor] = None
    rawv: Optional[torch.Tensor] = None
    rawk: Optional[torch.Tensor] = None
    write_pos: Optional[torch.Tensor] = None
    cache_base: Optional[torch.Tensor] = None
    is_flush: Optional[torch.Tensor] = None
    max_cache_len: int = 0
    max_spec_len: int = 0
    ple_pairs: Tuple[Tuple[torch.Tensor, torch.Tensor], ...] = field(default_factory=tuple)

    def tensors(self) -> List[torch.Tensor]:
        out = []
        for f in fields(self):
            v = getattr(self, f.name)
            if isinstance(v, torch.Tensor):
                out.append(v)
        for a, b in self.ple_pairs:
            out.append(a)
            out.append(b)
        return out


# 1-D cursor rows of the ReplaySSM ring (indexed by request row): shrunk along dim 0, values copied from the live rows.
_CURSOR_FIELDS = ("write_pos", "cache_base", "is_flush")
_LAYER_FIELDS = ("conv", "inter_conv", "ssm", "inter_ssm", "d", "k", "g", "rawv", "rawk")


def _tkey(t: Optional[torch.Tensor]):
    if t is None:
        return None
    return (t.data_ptr(), tuple(t.shape), t.stride(), t.dtype)


def bundle_key(b: CommitBundle) -> tuple:
    return (
        b.replay,
        b.max_cache_len,
        b.max_spec_len,
        tuple(_tkey(getattr(b, n)) for n in _LAYER_FIELDS + _CURSOR_FIELDS),
        tuple((_tkey(a), _tkey(c)) for a, c in b.ple_pairs),
    )


_ple_scatter: Optional[Callable] = None


def _ple_scatter_fn() -> Callable:
    global _ple_scatter
    if _ple_scatter is None:
        from flliper.srt.layers.attention.hybrid_linear_attn_backend import HybridLinearAttnBackend

        _ple_scatter = HybridLinearAttnBackend._scatter_speculative_state_with_mask
    return _ple_scatter


def commit_body(
    b: CommitBundle,
    state_idx: torch.Tensor,
    rows: Optional[torch.Tensor],
    last: torch.Tensor,
    track_idx: Optional[torch.Tensor],
    track_steps: Optional[torch.Tensor],
) -> None:
    """The post-verify commit, device only (moved verbatim from HybridLinearAttnBackend.update_mamba_state_after_mtp_verify /
    _commit_replayssm_spec_after_verify / _update_ple_state_after_mtp_verify; the eager path and the graph both run this)."""
    from flliper.srt.layers.attention.mamba.mamba_state_scatter_triton import (
        fused_conv_window_scatter_with_mask,
        fused_mamba_state_scatter_with_mask,
    )

    if b.replay:
        from flliper.srt.layers.attention.fla.gdn_replayssm_spec_decode import (
            commit_gdn_replayssm_circular,
            commit_gdn_replayssm_spec,
        )

        accept_lens = (last + 1).to(torch.int32)
        commit_gdn_replayssm_spec(
            write_pos=b.write_pos,
            cache_base=b.cache_base,
            is_flush=b.is_flush,
            num_accepted=accept_lens,
            replay_indices=rows,
            max_cache_len=b.max_cache_len,
            # Only the deferred-fold margin reads it; a constant keeps one
            # compiled variant across the adaptive draft ladder.
            max_spec_len=b.max_spec_len,
            fold_every_commit=True,
            # Request row 0 is the ReqToTokenPool's padding row, never a live
            # request: a padded row advances nothing.
            null_block_id=0,
        )
        commit_gdn_replayssm_circular(
            checkpoint_state=b.ssm,
            d_cache=b.d,
            k_cache=b.k,
            g_cache=b.g,
            d_residual_cache=b.rawv,
            k_residual_cache=b.rawk,
            state_batch_indices=state_idx,
            replay_indices=rows,
            write_pos=b.write_pos,
            cache_base=b.cache_base,
            is_flush=b.is_flush,
            accept_lens=accept_lens,
            mamba_track_indices=track_idx,
            mamba_steps_to_track=track_steps,
            # Mamba slots: valid >= 0, padding == -1.
            null_block_id=-1,
        )
        side_states_body(b, state_idx, last, track_idx, track_steps)
        return
    else:
        fused_mamba_state_scatter_with_mask(b.ssm, b.inter_ssm, state_idx, last)
        # conv intermediate uses the deduplicated sliding-window layout, so it
        # needs the strided-read scatter variant.
        fused_conv_window_scatter_with_mask(b.conv, b.inter_conv, state_idx, last)
        # Track indices for prefix cache
        if track_idx is not None:
            assert track_steps is not None
            fused_mamba_state_scatter_with_mask(b.ssm, b.inter_ssm, track_idx, track_steps)
            fused_conv_window_scatter_with_mask(b.conv, b.inter_conv, track_idx, track_steps)

    _ple_states_body(b, state_idx, last, track_idx, track_steps)


def side_states_body(b: CommitBundle, state_idx: torch.Tensor, last: torch.Tensor, track_idx: Optional[torch.Tensor], track_steps: Optional[torch.Tensor]) -> None:
    """The commit's small part: the conv windows rolled back to the last accepted row, and the PLE side states (FORMHP-GDN-ASIDE launches it alone, the states' fold runs beside it)."""
    from flliper.srt.layers.attention.mamba.mamba_state_scatter_triton import fused_conv_window_scatter_with_mask

    fused_conv_window_scatter_with_mask(b.conv, b.inter_conv, state_idx, last)
    if track_idx is not None:
        assert track_steps is not None
        fused_conv_window_scatter_with_mask(b.conv, b.inter_conv, track_idx, track_steps)
    _ple_states_body(b, state_idx, last, track_idx, track_steps)


def _ple_states_body(b: CommitBundle, state_idx: torch.Tensor, last: torch.Tensor, track_idx: Optional[torch.Tensor], track_steps: Optional[torch.Tensor]) -> None:
    """Roll the accepted per-step PLE side states into their main slots."""
    if b.ple_pairs:
        scatter = _ple_scatter_fn()
        for state, intermediate_state in b.ple_pairs:
            scatter(state, intermediate_state, state_idx, last)
            if track_idx is not None:
                scatter(state, intermediate_state, track_idx, track_steps)


POOL_MARK = "FORMHP-GRAPHPOOL"


class _DevicePool:
    """The shared capture pool of one device: its id, the never-replayed anchor graph that holds it, retirements so far."""

    __slots__ = ("pool", "anchor", "retired", "refused_named")

    def __init__(self):
        self.pool = None
        self.anchor = None  # (CUDAGraph, its 1-element buffer)
        self.retired = 0
        self.refused_named = False



_PRIVATE_STREAM_NOTED = {"warned": False}


def private_capture_stream(device):
    """formhp-capstream-1102 (formb230v segfault): ``torch.cuda.Stream()`` hands out one of torch's 32 POOLED streams per device
    round robin, so a capture stream of this graph cache could be the very ``cudaStream_t`` the swap cascade's refill / lane worker
    records events on from another thread ('FORMHP-SWAPCPP FALLBACK python: convert_rows_in: a capturing stream', then a
    segfault in formhp_swap_submit's event record right after the next lazy capture). A capture stream must never come from the pool:
    the repo's barlink_abort_gate.make_private_poll_stream (cuStreamCreate NON_BLOCKING, ExternalStream; formhp-peeroom-1029) makes a
    stream no other torch call can be handed. Switch FLLIPER_FORMHP_CAPTURE_PRIVATE_STREAM (default on); None from the helper -> the
    pooled stream, named once."""
    import os

    dev = torch.device(device) if not isinstance(device, torch.device) else device
    if os.environ.get("FLLIPER_FORMHP_CAPTURE_PRIVATE_STREAM", "1").strip().lower() not in ("0", "off", "false", "no"):
        try:
            from flliper.srt.distributed.device_communicators.barlink_abort_gate import make_private_poll_stream

            st = make_private_poll_stream(dev.index if dev.index is not None else torch.cuda.current_device())
            if st is not None:
                return st
        except Exception as exc:  # noqa: BLE001 -- the pooled stream stays, by name
            if not _PRIVATE_STREAM_NOTED["warned"]:
                _PRIVATE_STREAM_NOTED["warned"] = True
                logger.warning("FORMHP-CAPTURE-STREAM no private capture stream (%s: %s): a pooled torch stream is used", type(exc).__name__, exc)
    return torch.cuda.Stream(device=dev)

class _TorchGraph:
    """capture/replay on a private side stream, thread-local capture mode, one shared pool (no device sync, no gc).

    formhp-cgcapture-1029 (formb174 TP0 death, boot_..._1029_001502.D.log l.2238-2291): torch 2.11 keeps a pool id whose
    every graph was dropped in the allocator (use_count 0, "freeable") until an empty_cache erases it, and the next
    ``capture_begin`` on that id asserts ``use_count > 0`` -- in the device allocator (CUDACachingAllocator.cpp:2799) and
    the same way in the pinned-host allocator (CachingHostAllocator.h:773, which only ``_host_emptyCache`` erases). The
    COMMITGRAPH self-test captures on the shared pool and drops its graph; when no other graph lived in the pool (the first
    key of the process, before any SEGGRAPH capture) the key's real capture met the assert. And ``capture_begin`` runs the
    default generator's ``capture_prologue`` (capturing_ = true) BEFORE the allocator calls, while only a clean
    ``capture_end`` runs ``capture_epilogue``: the failed begin left the generator in capture mode and the next graph replay
    that draws random numbers (the draft graph's replay_prologue -> increase) raised "Offset increment outside graph
    capture encountered unexpectedly" (pytorch/pytorch#171263, unfixed in 2.11).

    1. ANCHOR: every shared pool is held by one tiny never-replayed graph captured into it first (one memset on a
       1-element buffer); a graph holds one use count in BOTH allocators until it is destroyed, so the pool never drains
       while the process captures into it -- dropped self-test graphs or evicted keys cannot reach 0 any more.
    2. RECOVERY of a capture that fails inside ``capture_begin`` or ``capture_end`` (a body error with a clean end needs
       none): the side stream is out of capture (else it is replaced); the device allocator's routing entry of the failed
       capture is dropped and its use count released (``_cuda_endAllocateToPool`` + ``_cuda_releasePool``, as
       ``torch.cuda.use_mem_pool`` does); the generator leaves capture mode through one clean one-kernel capture on a fresh
       pool (prologue + epilogue: capturing_ false, seed and philox offset unchanged); the failed CUDAGraph object is
       kept (a routing filter registered by its begin points at it); and the pool is RETIRED -- the pinned-host
       allocator's routing entry cannot be dropped from Python and would refuse the next capture on that id -- its
       anchor is released (graphs still living in it keep it), the next capture starts a new pool + anchor.
    3. After ``FLLIPER_FORMHP_GRAPHPOOL_RETIRE_MAX`` retirements (default 8) on a device, further captures there are
       refused before ``capture_begin`` (nothing begun, nothing to recover; the caller's key stays eager), named once.
    """

    _streams: Dict[int, Any] = {}
    _pools: Dict[int, _DevicePool] = {}
    _graveyard: List[Any] = []

    def __init__(self):
        self._g = None

    def capture(self, fn: Callable[[], None]) -> None:
        cur = torch.cuda.current_stream()
        dev = cur.device.index if cur.device.index is not None else torch.cuda.current_device()
        side = _TorchGraph._streams.get(dev)
        if side is None:
            side = _TorchGraph._streams[dev] = private_capture_stream(cur.device)
        side.wait_stream(cur)
        try:
            pool = _TorchGraph._pool_for(dev, side)
            g = torch.cuda.CUDAGraph()
            _TorchGraph._capture_on(g, dev, pool, fn)
        finally:
            cur.wait_stream(_TorchGraph._streams.get(dev, side))
        self._g = g

    def replay(self) -> None:
        self._g.replay()

    # -- shared pool + anchor ------------------------------------------------------------------------------------------------

    @staticmethod
    def _pool_for(dev: int, side) -> Any:
        dp = _TorchGraph._pools.get(dev)
        if dp is None:
            dp = _TorchGraph._pools[dev] = _DevicePool()
        if dp.pool is not None:
            return dp.pool
        limit = _env_int("FLLIPER_FORMHP_GRAPHPOOL_RETIRE_MAX", 8)
        if dp.retired >= limit:
            if not dp.refused_named:
                dp.refused_named = True
                logger.warning(
                    "%s dev=%d capture refused: %d capture pools retired after failed captures (limit %d, "
                    "FLLIPER_FORMHP_GRAPHPOOL_RETIRE_MAX); new keys on this device stay eager", POOL_MARK, dev,
                    dp.retired, limit,
                )
            raise RuntimeError(f"{POOL_MARK} capture refused on dev {dev}: {dp.retired} pools retired (limit {limit})")
        pool = torch.cuda.graph_pool_handle()
        with torch.cuda.stream(_TorchGraph._streams.get(dev, side)):
            buf = torch.zeros(1, dtype=torch.int32, device=side.device)
        anchor = torch.cuda.CUDAGraph()
        _TorchGraph._capture_on(anchor, dev, pool, buf.zero_)
        dp.pool = pool
        dp.anchor = (anchor, buf)
        logger.info(
            "%s dev=%d pool=%s anchored (one never-replayed graph holds the shared capture pool in the device and the "
            "pinned-host allocator: a dropped self-test graph can no longer drain it; retired so far %d)", POOL_MARK, dev,
            tuple(pool), dp.retired,
        )
        return pool

    # -- one capture, recovered when it fails --------------------------------------------------------------------------------

    @staticmethod
    def _capture_on(g, dev: int, pool, fn: Callable[[], Any]) -> None:
        # formhp-capgate-1110 (7xb4 aeb82714d6, SEGGRAPH selacc capture): this capture took NO CAPTURE_GATE hold, so the other threads' capture-unsafe calls (the map thread's
        # cudaMemGetInfo of FORMHP-DRVROOM, a synchronize, a cudaHostRegister) ran beside it and invalidated it (capture_end "previous error during capture", pool retired 1/8). The capture
        # is the gate's WRITER now (reentrant under the recorder's own hold; a foreign call waits by EVENT, bounded by the gate's reader bound). review-capgate-1110 A3: the foreign guard
        # is installed HERE (idempotent: a dict lookup after the first call) -- a capture before the first recording / PDL self-test had no wrapped ``mem_get_info``. A1: the writer waits
        # the RECORDER's short bound (``recorder_writer_s``, 0.1 s; a 2 s wait inline on the decode thread cost a whole round, formhp-capgate-ab-1103). GateBusy (the readers did not drain)
        # ends the capture before it began: NOT a failed capture -- the callers keep the key warm and retry next round (A2), counted and named.
        _cg.install_foreign_guard()
        try:
            from flliper.srt.speculative.formhp_round_record import recorder_writer_s

            wait_s = recorder_writer_s()
        except Exception:  # noqa: BLE001
            wait_s = 0.1
        try:
            with _cg.CAPTURE_GATE.capture(timeout_s=wait_s):
                _TorchGraph._capture_on_gated(g, dev, pool, fn)
        finally:
            _TorchGraph._note_writer_hold()

    @staticmethod
    def _note_writer_hold() -> None:
        """review-capgate-1110 A6: the writer role's effect line -- the writer's wait, the foreign calls it held off, the overruns -- at the 1st and every 64th hold that waited or held a call off."""
        try:
            gate = _cg.CAPTURE_GATE
            held = gate.named()
            if gate.last_wait_ms <= 1.0 and not held:
                return
            _TorchGraph._hold_lines = getattr(_TorchGraph, "_hold_lines", 0) + 1
            n = _TorchGraph._hold_lines
            if n == 1 or n % 64 == 0:
                logger.info("%s CAPTURE-GATE wait_ms=%.1f hold_ms=%.1f held_off=%d [%s] overrun=%d busy=%d (the capture is the gate's writer: foreign capture-unsafe calls wait; holds with a wait=%d)",
                            POOL_MARK, gate.last_wait_ms, gate.last_hold_ms, len(held), gate.describe_named(), int(gate.counters.get("overrun", 0)),
                            int(gate.counters.get("busy", 0)), n)
        except Exception:  # noqa: BLE001 -- an instrument
            pass

    @staticmethod
    def _capture_on_gated(g, dev: int, pool, fn: Callable[[], Any]) -> None:
        side = _TorchGraph._streams[dev]
        with torch.cuda.stream(side):
            try:
                g.capture_begin(pool=pool, capture_error_mode="thread_local")
            except BaseException as exc:
                _TorchGraph._recover(g, dev, pool, "capture_begin", exc)
                raise
            body_exc = None
            try:
                fn()
            except BaseException as exc:  # noqa: BLE001 - re-raised below, after the capture is ended
                body_exc = exc
            try:
                g.capture_end()
            except BaseException as exc:
                _TorchGraph._recover(g, dev, pool, "capture_end", body_exc or exc)
                if body_exc is not None:
                    raise body_exc from exc
                raise
        if body_exc is not None:
            raise body_exc  # clean end: allocator and generator are consistent; the dropped graph releases its counts

    @staticmethod
    def _recover(g, dev: int, pool, where: str, exc: BaseException) -> None:
        _TorchGraph._graveyard.append(g)  # a routing filter registered by its capture_begin may still point at it
        notes = []
        try:
            if torch.cuda.is_current_stream_capturing():
                _TorchGraph._graveyard.append(_TorchGraph._streams[dev])
                _TorchGraph._streams[dev] = private_capture_stream(_TorchGraph._streams[dev].device)
                notes.append("side stream left in capture -> replaced")
        except Exception as e:  # noqa: BLE001
            notes.append(f"stream check failed: {e!r}")
        try:
            torch._C._cuda_endAllocateToPool(dev, pool)
        except Exception:  # noqa: BLE001 - begin failed before it registered: nothing routes to the failed capture
            notes.append("device route: none")
        else:
            try:
                torch._C._cuda_releasePool(dev, pool)
                notes.append("device route dropped + use count released")
            except Exception as e:  # noqa: BLE001
                notes.append(f"device route dropped, release failed: {e!r}")
        gen_ok = _end_generator_capture(_TorchGraph._streams[dev])
        notes.append("generator out of capture (philox offset unchanged)" if gen_ok is True else
                     f"GENERATOR REPAIR FAILED: {gen_ok!r} -- random draws may raise")
        dp = _TorchGraph._pools.get(dev)
        if dp is None:
            dp = _TorchGraph._pools[dev] = _DevicePool()
        if dp.pool is not None and tuple(dp.pool) == tuple(pool):
            dp.pool = None
            dp.anchor = None  # graphs still captured in it keep it alive
            dp.retired += 1
        elif dp.pool is None:  # the anchor capture of a new pool failed
            dp.retired += 1
        logger.warning(
            "%s capture failed at %s dev=%d pool=%s: recovered -- %s; pool retired (%d/%d): %r", POOL_MARK, where, dev,
            tuple(pool), "; ".join(notes), dp.retired, _env_int("FLLIPER_FORMHP_GRAPHPOOL_RETIRE_MAX", 8), exc,
        )


def _end_generator_capture(side) -> Any:
    """One clean capture of one kernel on a fresh pool: ``capture_begin`` runs the default generator's capture_prologue,
    the clean ``capture_end`` its capture_epilogue -> capturing_ is false again; seed and philox offset are untouched (the
    prologue only refills the graph-side seed/offset tensors, which every RNG graph's replay refills anyway). The workaround
    of pytorch/pytorch#171263 (kadirnar/kernel-agent#281). Returns True or the exception."""
    try:
        with torch.cuda.stream(side):
            buf = torch.zeros(1, dtype=torch.int32, device=side.device)
            rg = torch.cuda.CUDAGraph()
            rg.capture_begin(capture_error_mode="thread_local")
            try:
                buf.add_(1)
            finally:
                rg.capture_end()
        return True
    except Exception as e:  # noqa: BLE001
        return e


def shrink_like(t: torch.Tensor, *, layer_dim: bool, keep: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """A fresh tensor with ``t``'s strides, dtype and pointer alignment, but one layer (dim 0) and ``keep`` slots (dim 1) --
    or, for a 1-D row tensor (``layer_dim=False``), ``keep`` entries. Returns (backing buffer, view). Overlapping strided
    views (the deduplicated conv windows) keep their overlap."""
    size = list(t.shape)
    if layer_dim:
        size[0] = min(size[0], 1)
        if len(size) > 1:
            size[1] = min(size[1], keep)
    else:
        size[0] = min(size[0], keep)
    stride = list(t.stride())
    if layer_dim and len(size) > 2:
        # a slot in one piece (FORMHP-ONE-PIECE) is tens of MiB from the next one, all of its other layers between them: here they stand close, the kernels take the distance as a number
        inner = 1 + sum((s - 1) * st for s, st in zip(size[2:], stride[2:]) if s > 0)
        stride[1] = min(stride[1], -(-2 * inner // 256) * 256)
    span = 1 + sum((s - 1) * st for s, st in zip(size, stride) if s > 0)
    esz = t.element_size()
    off = (t.data_ptr() % 256) // esz if t.is_cuda else 0
    buf = torch.empty(span + off, dtype=t.dtype, device=t.device)
    return buf, buf.as_strided(size, stride, off)


def _fill_random(buf: torch.Tensor, gen: torch.Generator) -> None:
    if buf.dtype.is_floating_point:
        tmp = torch.randn(buf.shape, generator=gen, device="cpu", dtype=torch.float32)
        buf.copy_(tmp.to(buf.dtype))
    elif buf.dtype == torch.bool:
        buf.zero_()
    else:
        buf.copy_(torch.randint(0, 7, buf.shape, generator=gen, device="cpu").to(buf.dtype))


# What each tensor's dim 1 is ADDRESSED by in the commit kernels (formb170 6f9e1d294: the mini-pool drew ring-row
# indices from the slot range -- rows up to 13 against a 7-row ReplaySSM ring -> illegal memory access, sticky, scheduler
# dead). Slot = mamba pool slot (state_idx / track_idx); row = ReplaySSM ring request row (replay_indices: d/k/g row stride,
# the cursor rows); batch = position i in the batch (the intermediates' src index); dim 2 of the batch tensors = step.
_SLOT_FIELDS = ("conv", "ssm")
_ROW_FIELDS = ("d", "k", "g", "rawv", "rawk")
_BATCH_FIELDS = ("inter_conv", "inter_ssm")


def _keep_for(name: str, bs: int) -> int:
    if name in _SLOT_FIELDS:
        return 2 * bs + 2  # distinct state + track slots, slot 0 never drawn
    if name in _ROW_FIELDS or name in _CURSOR_FIELDS:
        return bs + 1  # distinct ring rows, row 0 = the pool's padding row, never drawn
    return bs  # batch positions


def _synthetic(b: CommitBundle, bs: int, gen: torch.Generator) -> Tuple[CommitBundle, List[torch.Tensor], Dict]:
    bufs: List[torch.Tensor] = []
    kw: Dict[str, Any] = dict(replay=b.replay, max_cache_len=b.max_cache_len, max_spec_len=b.max_spec_len)
    for name in _LAYER_FIELDS:
        t = getattr(b, name)
        if t is None:
            kw[name] = None
            continue
        buf, v = shrink_like(t, layer_dim=True, keep=_keep_for(name, bs))
        _fill_random(buf, gen)
        bufs.append(buf)
        kw[name] = v
    for name in _CURSOR_FIELDS:
        t = getattr(b, name)
        if t is None:
            kw[name] = None
            continue
        buf, v = shrink_like(t, layer_dim=False, keep=_keep_for(name, bs))
        buf.zero_()
        v.copy_(t[: v.shape[0]])  # live cursor values of the same rows (the kernels mask their ring offsets)
        bufs.append(buf)
        kw[name] = v
    pairs = []
    for a, c in b.ple_pairs:
        ba, va = shrink_like(a, layer_dim=True, keep=2 * bs + 2)  # slot-indexed state
        bc, vc = shrink_like(c, layer_dim=True, keep=bs)  # batch-indexed intermediate
        _fill_random(ba, gen)
        _fill_random(bc, gen)
        bufs += [ba, bc]
        pairs.append((va, vc))
    kw["ple_pairs"] = tuple(pairs)
    return CommitBundle(**kw), bufs, kw


def geometry(b: CommitBundle) -> Dict[str, int]:
    """The index ranges the commit kernels address in ``b``: slots, ring rows (replay route only), batch positions, steps."""
    slots = [b.conv.shape[1], b.ssm.shape[1]] + [a.shape[1] for a, _ in b.ple_pairs]
    batch = [t.shape[1] for t in (b.inter_conv, b.inter_ssm) if t is not None] + [c.shape[1] for _, c in b.ple_pairs]
    steps = [t.shape[2] for t in (b.inter_conv, b.inter_ssm) if t is not None] + [c.shape[2] for _, c in b.ple_pairs]
    g = dict(slots=min(slots), batch=min(batch), steps=min(steps), rows=0)
    if b.replay:
        rows = [getattr(b, n).shape[1] for n in _ROW_FIELDS if getattr(b, n) is not None]
        rows += [getattr(b, n).shape[0] for n in _CURSOR_FIELDS if getattr(b, n) is not None]
        g["rows"] = min(rows)
    return g


def check_bounds(b: CommitBundle, state_idx, rows, last, track_idx, track_steps) -> None:
    """Host check (CPU tensors) that every index the commit would address lies inside ``b``; IndexError otherwise. Run on
    the self-test's inputs BEFORE any launch: an out-of-range device access is sticky in the CUDA context and cannot be
    caught and rolled back afterwards."""
    g = geometry(b)
    bs = int(last.shape[0])
    if bs > g["batch"]:
        raise IndexError(f"batch {bs} > intermediate rows {g['batch']}")

    def rng(name, t, lo, hi):
        if t is None:
            return
        t = t.detach().to("cpu", torch.int64)
        if t.shape[0] != bs:
            raise IndexError(f"{name}: {t.shape[0]} entries for batch {bs}")
        if t.numel() and (int(t.min()) < lo or int(t.max()) >= hi):
            raise IndexError(f"{name} outside [{lo}, {hi}): min {int(t.min())} max {int(t.max())}")

    rng("state_idx", state_idx, -1, g["slots"])
    rng("last", last, -1, g["steps"])
    if b.replay:
        if rows is None:
            raise IndexError("replay route without ring rows")
        rng("rows", rows, 0, g["rows"])
    if track_idx is not None:
        if track_steps is None:
            raise IndexError("track rows without track steps")
        rng("track_idx", track_idx, -1, g["slots"])
        rng("track_steps", track_steps, -1, g["steps"])


def _clone_synthetic(kw: Dict, bufs: List[torch.Tensor]) -> Tuple[CommitBundle, List[torch.Tensor]]:
    """A second synthetic pool with the same bytes and geometry (fresh buffers)."""
    new_bufs = [x.clone() for x in bufs]
    by_ptr = {x.data_ptr(): nb for x, nb in zip(bufs, new_bufs)}

    def remap(v):
        if v is None:
            return None
        for x, nb in zip(bufs, new_bufs):
            lo = x.data_ptr()
            hi = lo + x.numel() * x.element_size()
            if lo <= v.data_ptr() < hi:
                return nb.as_strided(v.shape, v.stride(), v.storage_offset())
        raise RuntimeError("synthetic view without a backing buffer")

    kw2 = dict(kw)
    for name in _LAYER_FIELDS + _CURSOR_FIELDS:
        kw2[name] = remap(kw[name])
    kw2["ple_pairs"] = tuple((remap(a), remap(c)) for a, c in kw["ple_pairs"])
    del by_ptr
    return CommitBundle(**kw2), new_bufs


def _inputs(bs: int, block: int, geo: Dict[str, int], has_track: bool, gen, salt: int) -> Dict[str, Optional[torch.Tensor]]:
    """CPU inputs, every index drawn from the range of the tensor it addresses (``geometry`` of the synthetic pool)."""
    perm = torch.randperm(geo["slots"] - 1, generator=gen)[: 2 * bs] + 1  # distinct slots in [1, slots)
    state_idx = perm[:bs].clone()
    track_idx = perm[bs: 2 * bs].clone() if has_track else None
    rows = (torch.randperm(geo["rows"] - 1, generator=gen)[:bs] + 1) if geo["rows"] else None  # ring rows in [1, rows)
    top = max(1, min(int(block), geo["steps"]))
    if salt == 0:
        last = torch.zeros(bs, dtype=torch.int64)
    else:
        last = torch.randint(0, top, (bs,), generator=gen)
    track_steps = None
    if has_track:
        track_steps = torch.where(torch.rand(bs, generator=gen) < 0.5, last, torch.full_like(last, -1))
    return dict(state_idx=state_idx, rows=rows, last=last, track_idx=track_idx, track_steps=track_steps)


def _to(x: Dict[str, Optional[torch.Tensor]], dtypes: Dict[str, torch.dtype], dev) -> Dict[str, Optional[torch.Tensor]]:
    return {n: (None if t is None else t.to(dtypes[n]).to(dev)) for n, t in x.items()}


_DEFAULT_DTYPES = dict(
    state_idx=torch.int32, rows=torch.int32, last=torch.int64, track_idx=torch.int32, track_steps=torch.int64
)


def selftest_bundle(
    b: CommitBundle,
    *,
    bs: int,
    block: Optional[int] = None,
    has_track: bool,
    dtypes: Optional[Dict[str, torch.dtype]] = None,
    body: Callable = commit_body,
    graph_cls: Callable = _TorchGraph,
) -> bool:
    """Eager(X1) against capture(X0) + stage(X1) + replay on two identical synthetic pools; True iff every byte matches and
    the commit wrote something."""
    dt = dict(_DEFAULT_DTYPES)
    if dtypes:
        dt.update({k: v for k, v in dtypes.items() if v is not None})
    if block is None:
        block = int(b.inter_conv.shape[2])
    gen = torch.Generator(device="cpu")
    gen.manual_seed(1028 + bs)
    dev = b.conv.device
    order = ("state_idx", "rows", "last", "track_idx", "track_steps")
    # The live pool must hold the mini-pool's ranges (distinct state + track slots, distinct ring rows, bs batch rows);
    # checked on the host BEFORE anything is allocated or launched.
    live = geometry(b)
    if live["slots"] < 2 * bs + 1 or live["batch"] < bs or (b.replay and live["rows"] < bs + 1):
        logger.warning("%s selftest refused bs=%d: live geometry %s too small for distinct indices", MARK, bs, live)
        return False
    syn_a, bufs_a, kw = _synthetic(b, bs, gen)
    geo = geometry(syn_a)
    x1c = _inputs(bs, block, geo, has_track, gen, salt=1)
    x0c = _inputs(bs, block, geo, has_track, gen, salt=0)
    if not b.replay:
        x1c["rows"] = x0c["rows"] = None
    try:
        for x in (x1c, x0c):
            check_bounds(syn_a, *(x[n] for n in order))
    except IndexError as exc:
        logger.warning("%s selftest refused bs=%d before any launch: %s (geometry %s)", MARK, bs, exc, geo)
        return False
    syn_b, bufs_b = _clone_synthetic(kw, bufs_a)
    conv_before = syn_a.conv.clone()  # the conv roll-back writes on both routes: proof the commit did something
    x1 = _to(x1c, dt, dev)
    x0 = _to(x0c, dt, dev)
    # A: eager with X1 (also compiles every Triton specialization the statics need)
    body(syn_a, *(x1[n] for n in order))
    # B: statics hold X0 at capture, X1 staged before the replay
    statics = {n: (None if x0[n] is None else x0[n].clone()) for n in order}
    g = graph_cls()
    g.capture(lambda: body(syn_b, *(statics[n] for n in order)))
    for n in order:
        if statics[n] is not None:
            statics[n].copy_(x1[n])
    g.replay()
    if dev.type == "cuda":
        torch.cuda.current_stream().synchronize()
    same = all(torch.equal(a.view(torch.uint8), c.view(torch.uint8)) for a, c in zip(bufs_a, bufs_b))
    changed = not torch.equal(syn_a.conv.contiguous().view(torch.uint8), conv_before.contiguous().view(torch.uint8))
    return bool(same and changed)


class _Entry:
    __slots__ = ("seen", "graph", "fold", "rest", "kept", "again", "statics", "dead")

    def __init__(self):
        self.seen = 0
        self.graph = None
        self.fold = self.rest = self.kept = None  # FORMHP-GDN-ASIDE: the same commit in two graphs (None: it stays whole) and the fold's own buffer
        self.again = False                        # ... which a busy capture gate held up: the next round tries once more
        self.statics: Optional[List[Optional[torch.Tensor]]] = None
        self.dead: Optional[str] = None


class CommitGraph:
    """Per-process runner: ``run(...)`` replays the key's graph and returns True, or returns False and the caller runs the
    eager ``commit_body``. One instance per backend (per rank)."""

    def __init__(
        self,
        *,
        body: Callable = commit_body,
        graph_cls: Callable = _TorchGraph,
        require_cuda: bool = True,
        selftest: Callable = selftest_bundle,
        every: Optional[int] = None,
        warmup: int = 2,
        rank: int = 0,
    ):
        self._body = body
        self._graph_cls = graph_cls
        self._require_cuda = require_cuda
        self._selftest = selftest
        self._every = _env_int("FLLIPER_FORMHP_COMMIT_GRAPH_EVERY", 256) if every is None else int(every)
        self._warmup = int(warmup)
        self._rank = rank
        self._on = _env_on("FLLIPER_FORMHP_COMMIT_GRAPH")
        self._apart = require_cuda and graph_cls is _TorchGraph  # FORMHP-GDN-ASIDE: only where the graphs are a card's
        self._ents: Dict[tuple, _Entry] = {}
        self._st: Dict[tuple, bool] = {}
        self._named: set = set()
        self.counts: Dict[str, int] = {c: 0 for c in CAUSES}
        self.counts["graph"] = 0
        self._win = dict(self.counts)
        self._n = 0

    # -- per round ---------------------------------------------------------------------------------------------------------

    def run(self, b, state_idx, rows, last, track_idx, track_steps, *, trace: bool = False) -> bool:
        ok = self._run(b, state_idx, rows, last, track_idx, track_steps, trace)
        self._n += 1
        if self._every > 0 and self._n % self._every == 0:
            try:
                self._line()
            except Exception:  # noqa: BLE001 - never raise after a replay (the caller would commit a second time)
                pass
        return ok

    def _eager(self, cause: str) -> bool:
        self.counts[cause] = self.counts.get(cause, 0) + 1
        return False

    def _run(self, b, state_idx, rows, last, track_idx, track_steps, trace) -> bool:
        if not self._on:
            return self._eager("off")
        if trace:
            return self._eager("trace")
        inputs = (state_idx, rows, last, track_idx, track_steps)
        if self._require_cuda:
            for t in b.tensors():
                if not t.is_cuda:
                    return self._eager("device")
            for t in inputs:
                if t is not None and not t.is_cuda:
                    return self._eager("device")
        bs = int(last.shape[0])
        has_track = track_idx is not None
        key = (
            bs,
            has_track,
            tuple(None if t is None else (t.dtype, tuple(t.shape)) for t in inputs),
            bundle_key(b),
        )
        e = self._ents.get(key)
        from flliper.srt.speculative.formhp_round_record import active as _cxx_recording

        _rec = _cxx_recording()
        if _rec is not None and (e is None or e.graph is None or e.dead is not None):
            # formhp-cxxloop-1029: a key without its graph would warm up / capture INSIDE the engine's capture (or commit
            # eagerly into a program that must replay the graph): the recording ends here, the key's own state untouched
            from flliper.srt.speculative.formhp_round_record import RecordUnsupported

            raise RecordUnsupported(f"commit graph: key bs={bs} track={has_track} has no captured graph "
                                    f"({'dead: ' + str(e.dead) if e is not None and e.dead else 'not captured yet'})")
        if e is None:
            e = self._ents[key] = _Entry()
        if e.dead is not None:
            return self._eager(e.dead)
        if e.graph is None:
            e.seen += 1
            if e.seen <= self._warmup:
                return self._eager("warmup")
            if not self._capture(e, key, b, inputs, bs, has_track):
                if self.__dict__.pop("_gate_busy_now", False):
                    return False   # review-capgate-1110 A2: counted once in ``_capture`` (gate_busy), not an error
                return self._eager(e.dead or "error")
        if e.again:
            if _rec is not None:
                from flliper.srt.speculative.formhp_round_record import RecordDeferred

                raise RecordDeferred(f"commit graph bs={bs} track={has_track}: its two parts wait for the capture gate")
            self._take_apart(e, b, inputs, bs, has_track)
        stat = e.statics
        dst = [s for s in stat if s is not None]
        src = [t for t in inputs if t is not None]
        torch._foreach_copy_(dst, src)
        if _rec is not None:
            # formhp-cxxloop-1029: the C++ round engine's recording -- the statics copy above is captured, the commit graph
            # itself is launched by the engine through its exec (a graph launch cannot be captured)
            # qwen-v100-1223 (FORMHP-GDN-ASIDE): in two parts the states' fold goes on a stream of its own, and the program waits for it at its end (Recorder.join, formhp_cxx_tail)
            own = lambda name, k=key: getattr(self._ents.get(k), name, None)  # noqa: E731
            if e.fold is not None:
                from flliper.srt.speculative.formhp_round_record import graph_exec

                _aside.refresh()
                args = _aside.beside(last.device).args(graph_exec(e.fold._g), graph_exec(e.rest._g), graph_exec(e.graph._g))
                _rec.aside(args, "gdn.fold", keep=(e,), owners=tuple((lambda n=n: own(n), getattr(e, n)) for n in ("graph", "fold", "rest")))
            else:
                _rec.nested(e.graph, "commit", keep=(e,), lookup=lambda: own("graph"))
        elif e.fold is not None and _aside.refresh():
            e.fold.replay()      # a round of Python's: the same two parts one after the other, the numbers the engine's rounds have
            e.rest.replay()
        else:
            e.graph.replay()
        self.counts["graph"] += 1
        return True

    def _capture(self, e: _Entry, key, b, inputs, bs: int, has_track: bool) -> bool:
        stk = (key[0], key[1], key[2], b.replay)
        ok = self._st.get(stk)
        if ok is None:
            names = ("state_idx", "rows", "last", "track_idx", "track_steps")
            dts = {n: (None if t is None else t.dtype) for n, t in zip(names, inputs)}
            try:
                ok = bool(self._selftest(b, bs=bs, has_track=has_track, dtypes=dts))
            except Exception as exc:  # noqa: BLE001 - a self-test that cannot run is a failed one
                logger.warning("%s SELFTEST FAIL rank=%d bs=%d track=%s: %r", MARK, self._rank, bs, has_track, exc)
                ok = False
            else:
                if not ok:
                    logger.warning(
                        "%s SELFTEST FAIL rank=%d bs=%d track=%s: graph replay != eager commit on the synthetic pool "
                        "(this key stays eager)", MARK, self._rank, bs, has_track,
                    )
                elif self._rank == 0:
                    logger.info("%s selftest ok bs=%d track=%s replay=%s", MARK, bs, has_track, b.replay)
            self._st[stk] = ok
        if not ok:
            e.dead = "selftest"
            return False
        statics = [None if t is None else torch.empty_like(t) for t in inputs]
        try:
            torch._foreach_copy_([s for s in statics if s is not None], [t for t in inputs if t is not None])
            g = self._graph_cls()
            g.capture(lambda: self._body(b, *statics))
        except _cg.GateBusy as exc:
            # review-capgate-1110 A2 (the pattern of formhp_pdl.py: "NOT GRADED"): a busy capture gate says nothing about the key -- it stays warm (no ``dead``), the next round retries
            self.counts["gate_busy"] = self.counts.get("gate_busy", 0) + 1
            self._gate_busy_now = True
            n = self.counts["gate_busy"]
            if n == 1 or n % 64 == 0:
                logger.info("%s capture NOT GRADED rank=%d bs=%d track=%s: the capture gate did not drain (%s) -- the key stays warm, the next round retries (gate_busy=%d)", MARK,
                            self._rank, bs, has_track, str(exc)[:160], n)
            return False
        except Exception as exc:  # noqa: BLE001 - not capturable: this key runs eager
            e.dead = "error"
            if ("error", bs, has_track) not in self._named:
                self._named.add(("error", bs, has_track))
                logger.warning("%s capture failed rank=%d bs=%d track=%s (key stays eager): %r", MARK, self._rank, bs,
                               has_track, exc)
            return False
        e.graph = g
        e.statics = statics
        self._take_apart(e, b, inputs, bs, has_track)
        return True

    def _take_apart(self, e: _Entry, b, inputs, bs: int, has_track: bool) -> None:
        """FORMHP-GDN-ASIDE: the commit once more as two graphs over the same static rows, where the fold's kernel has passed. Whatever goes wrong: the whole graph stands."""
        e.again = False
        if not self._apart or self._body is not commit_body:
            return
        try:
            names = ("state_idx", "rows", "last", "track_idx", "track_steps")
            if not _aside.ready(b, bs, {n: (None if t is None else t.dtype) for n, t in zip(names, inputs)}, has_track):
                return
            slots, rows, last, snaps, steps = e.statics
            kept, grid = torch.empty(bs, dtype=torch.int64, device=last.device), _aside.blocks(bs)
            fold, rest = self._graph_cls(), self._graph_cls()
            fold.capture(lambda: _aside.fold_body(b, slots, rows, last, snaps, steps, kept, grid))
            rest.capture(lambda: _aside.rest_body(b, slots, last, snaps, steps))
            _aside.beside(last.device)   # its stream and events exist before the engine's recording asks for them
            e.kept, e.fold, e.rest = kept, fold, rest
        except _cg.GateBusy:
            e.again = True
        except Exception as exc:  # noqa: BLE001
            if ("aside", bs, has_track) not in self._named:
                self._named.add(("aside", bs, has_track))
                logger.warning("%s bs=%d track=%s: %s: %s -- this key's commit stays whole, in front of the draft", _aside.MARK, bs, has_track, type(exc).__name__, str(exc)[:300])

    def _line(self) -> None:
        if self._rank != 0:
            self._win = dict(self.counts)
            return
        d = {k: self.counts[k] - self._win.get(k, 0) for k in self.counts}
        self._win = dict(self.counts)
        eager = sum(d[c] for c in CAUSES)
        by = ",".join(f"{c}:{d[c]}" for c in CAUSES if d[c])
        logger.info(
            "%s rank=%d n=%d graph=%d eager=%d by=%s keys=%d (post-verify GDN/mamba commit as one graph replay; "
            "FLLIPER_FORMHP_COMMIT_GRAPH=0 = eager)", MARK, self._rank, d["graph"] + eager, d["graph"], eager,
            by or "-", sum(1 for x in self._ents.values() if x.graph is not None),
        )


def live_bundle(backend, mamba_caches) -> CommitBundle:
    """The live pool as a CommitBundle (HybridLinearAttnBackend + its speculative mamba params)."""
    req_to_token_pool = backend.linear_attn_backend.req_to_token_pool
    pairs = []
    short_conv_pool = req_to_token_pool.short_conv_pool
    if short_conv_pool.conv_state is not None and short_conv_pool.intermediate_conv_state is not None:
        pairs.append((short_conv_pool.conv_state, short_conv_pool.intermediate_conv_state))
    ngram_pool = req_to_token_pool.ngram_pool
    if ngram_pool.context is not None and ngram_pool.intermediate_context is not None:
        pairs.append((ngram_pool.context.unsqueeze(0), ngram_pool.intermediate_context.unsqueeze(0)))
    inter_ssm = mamba_caches.intermediate_ssm
    if inter_ssm is None:
        mamba_pool = req_to_token_pool.mamba_pool
        return CommitBundle(
            replay=True,
            conv=mamba_caches.conv[0],
            inter_conv=mamba_caches.intermediate_conv_window[0],
            ssm=mamba_caches.temporal,
            d=mamba_caches.replayssm_d,
            k=mamba_caches.replayssm_k,
            g=mamba_caches.replayssm_g,
            rawv=mamba_caches.replayssm_rawv,
            rawk=mamba_caches.replayssm_rawk,
            write_pos=mamba_pool.replayssm_spec_write_pos,
            cache_base=mamba_pool.replayssm_cache_base,
            is_flush=mamba_pool.replayssm_is_flush,
            max_cache_len=int(mamba_caches.replayssm_d.shape[-2]),
            max_spec_len=int(mamba_pool.replayssm_spec_max_window),
            ple_pairs=tuple(pairs),
        )
    return CommitBundle(
        replay=False,
        conv=mamba_caches.conv[0],
        inter_conv=mamba_caches.intermediate_conv_window[0],
        ssm=mamba_caches.temporal,
        inter_ssm=inter_ssm,
        ple_pairs=tuple(pairs),
    )
