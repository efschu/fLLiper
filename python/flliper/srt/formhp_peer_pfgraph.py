# SPDX-License-Identifier: Apache-2.0
"""formhp-pf3080-1110 FORMHP-PEER-PFGRAPH: the PREFILL windows of a 3080 peer under CUDA graph PIECES -- the V100's piece pattern and kernels, used by the 3080 too
(the rule: host, 3080 and V100 are treated alike, nothing built twice).

Until now a 3080 peer served every prefill window (several chunks, or more rows than a decode window) from the EAGER Python loop: per layer and chunk
``await_request`` -> classify -> Marlin -> ``send_partial`` (``FormhpPeerRuntime._serve``), ~2000 eager windows per boot (boot 1109_231305:
``eager_rounds=2020 soft_declines=chunks:378,rows:1639``). The V100 peers run the same windows as graph pieces since 7xc (``eager_prefill=0``).

What is SHARED with the V100 (not rebuilt here):
  * the kernels ``formhp_xchg_peer_wait_pf_kernel`` / ``..._put_pf_kernel`` (formhp_csrc/formhp_xchg_kernels.cu; the 3080's ``peer_lib()`` is the same library),
    bound by ``layers/moe/formhp_peer_pfkern.py`` (stdlib + ctypes; the V100 loads the same file by path);
  * the piece pattern ``layers/moe/formhp_peer_pfpieces.PrefillGraphs`` (capture biggest bucket first into ONE pool, route, enqueue layer-major / chunk-minor,
    counters, the FEATURE-EFFECT line, the named + counted eager defect path with a live line at the 1st and every 64th eager window per reason);
  * the ladder / bucket choice ``formhp_rows.prefill_ladder`` / ``prefill_bucket_for`` (the V100 restates them for ``python -I``; a test pins both).

What is the 3080's own (the pieces' BODY and the surroundings):
  * the expert pass of a piece: ``wait_pf`` -> ``classify_lookups`` (the decode graph's Triton kernel, here with a workspace for the sub-chunk) -> the rows
    >= n_dev (the padding of a bucket wider than the chunk) get slot -1 / weight 0 -> the tier's Marlin call at M = B (``call_bf16_masked``, expert
    precision phase PREFILL) -> ``put_pf``. No ``prefill_into``: the V100's grouped-GEMM pass is its kernel family, the 3080 has Marlin.
  * the partials: PUSH, like the decode graph (``peer_put``) and the eager ``put_parts`` -- live boots run ``to_host_path=push_bar1_write``. ``put_pf`` is
    the same path, no second protocol. In the pull transport (``ex.pull``: the partial stays in the card's own out-slot) a piece is refused by name.
  * the Marlin caches of a piece come out of the held ``PeerPrefillScratch`` (``piece_scope``), not out of the graph pool: the card has no room for a second
    copy of the 125 MiB sub-chunk transient (3080 ledger: ``lendable 2 MiB``).
  * the pool: the decode graphs' pool (prefill and decode never run at the same time on a peer without lanes). With lanes (pdconc, lane P beside lane D)
    the pieces would need a pool of their own: refused by name.
  * the cold share (``PeerColdExecutor``): its apply is dynamic per window; a window with an ACTIVE share runs eager, named and counted.
  * VRAM: the capture's pool growth is MEASURED (``mem_get_info`` delta behind ``empty_cache``), booked in the card's ledger as a runtime item and printed;
    before each bucket the free MiB are checked against the physical floor (hard only near OOM) -- a bucket that does not fit is left
    out by name, the rest stays; an OOM inside a capture drops that bucket only.
  * the instruments sit at the WINDOW EDGE: ``win_ms`` (perf_counter around the window), the peer-VRAM board round, the cursor, the FEATURE-EFFECT line
    ``name=peer-pf-graph``. The per-layer Python stamps (FORMHP-PFPY, rtsplit) do not exist on this path -- there is no per-layer Python.

Not covered (named, eager with counter): compact request headers on a seat that did NOT agree compact rows (formhp-einecode LA12j: a seat that agrees -- ``ex.request_compact``, the V100 x4 -- is served), a window with a cold share, the pull transport, pdconc lanes,
a boot whose kernels/library lack the piece kernels, a capture that failed for a bucket. Decode-size windows are NOT this module's (the decode graph's).
"""

from __future__ import annotations

import contextlib
import logging
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

from flliper.srt import formhp_rows as _rows
from flliper.srt.formhp_graph_window import DRY_WORD, ST_ABORT, ST_ROUND
from flliper.srt.formhp_peer_graph import ST_HDR, _mirror_store
from flliper.srt.formhp_worker_forward import FormhpForwardError
from flliper.srt.layers.moe import formhp_door as D
from flliper.srt.layers.moe import formhp_peer_pfkern as pfk
from flliper.srt.layers.moe import formhp_peer_pfpieces as pfp
from flliper.srt.layers.moe.formhp_exchange import FormhpHeaderMismatch, FormhpPeerDeadline, FormhpPeerGone, seq_of
from flliper.srt.layers.moe.formhp_peer_cold import deals_in
from flliper.srt.layers.moe.formhp_tier_map import TierMapError

logger = logging.getLogger("flliper.formhp.peerpfgraph")

MARK = "FORMHP-PEER-PFGRAPH"
EFFECT_NAME = "peer-pf-graph"
#: the ledger item of the pieces: the plan books a SEED under this very name (formhp_plan.peer_pf_pieces_seed_mib, formhp-v100set-1110 B4), the capture's ``book`` REPLACES it by the measurement
from flliper.srt.formhp_plan import PEER_PF_PIECES_ITEM as LEDGER_ITEM  # noqa: E402
#: the physical floor of the free VRAM (near OOM < 400 MiB is the only hard line) a bucket's capture must leave
FREE_FLOOR_MIB = 400
#: ABI: a piece's request deadline is at least the prefill deadline (a chunk gap is 0.7-1.8 s on the wire)
PF_MIN_DEADLINE_NS = 2_000_000_000
PF_HDR_REREADS = 3


def enabled() -> bool:
    """``FLLIPER_FORMHP_PEER_PFGRAPH`` (environ.py, default ON)."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_PEER_PFGRAPH.get())
    except Exception:  # noqa: BLE001 -- the registry is not importable (bare unit test): the default
        import os

        return os.environ.get("FLLIPER_FORMHP_PEER_PFGRAPH", "1").strip().lower() not in ("0", "false", "off", "no")


def pool_estimate_mib(B: int, hidden: int, top_k: int) -> int:
    """What the pieces of bucket B take from the pool beyond the held scratch: the Marlin output (bf16 [B, H]) plus its copy / workspace and the per-lookup
    index tensors -- a few multiples of B x H x 2 B. Only the GUARD uses this (before the capture); the booking uses the measured growth."""
    return int(-(-(int(B) * (3 * int(hidden) * 2 + 64 * int(top_k))) // (1 << 20))) + 8


class PeerPfPieces:
    """The prefill pieces of ONE 3080 peer: static buffers, endpoint, the piece body, the capture, and ``serve_window`` (the hook of
    ``FormhpPeerRuntime._serve_rest`` after the decode graph declined a request)."""

    def __init__(self, gr: Any, *, lib: Any = None, attach: Optional[Callable[[Any], Any]] = None, emit: Optional[Callable[[str], None]] = None,
                 new_graph: Optional[Callable[[], Any]] = None, new_event: Optional[Callable[[], Any]] = None, ledger: Any = False):
        self.gr = gr
        self.rt = gr.peer
        self.ex = gr.exchange
        g = self.g = self.ex.geometry
        self.emit = emit if emit is not None else logger.info
        self.cuda = gr.device.type == "cuda"
        self.layers, self.hidden, self.topk = g.layers_per_round, g.hidden_size, g.top_k
        self.S, self.mdr = int(g.prefill_sub_chunk_rows), int(g.max_decode_rows)
        self.lib = lib
        self._attach = attach if attach is not None else pfk.attach
        self._new_graph = new_graph if new_graph is not None else torch.cuda.CUDAGraph
        self._new_event = new_event if new_event is not None else (lambda: torch.cuda.Event(blocking=True))
        self._ledger = ledger   # False = ask formhp_vram_ledger.current() at booking time; tests inject
        self.pf: Any = None
        self.K: Dict[str, int] = {}
        self.stream: Any = None
        self.ep: Any = None
        self.phase = 0
        self.variant, self.variant_why = "full", ""
        self.booked_mib = 0.0
        self._last_round: Optional[int] = None
        self.lanes_seen = False
        # formhp-einecode LA12j review A1: set BEFORE _prepare -- a refused build (prepare raises) leaves the object standing, ``serve_window`` is still called for every prefill window and ``_not_now`` reads this
        self.compact_agreed = bool(getattr(self.ex, "request_compact", False))
        try:
            self.ladder = _rows.prefill_ladder(self.mdr, self.S)
            ladder_why = None
        except ValueError as exc:
            self.ladder, ladder_why = (), f"no prefill ladder: {exc}"
        self.pfg = pfp.PrefillGraphs(self.layers, self.ladder, self.S, bucket_for=_rows.prefill_bucket_for, rank=self.ex.rank, emit=self.emit,
                                     error=FormhpForwardError, mark=MARK, effect_name=EFFECT_NAME, effect_extra=self._effect_extra)
        why = ladder_why or self._static_reason()
        if why is None:
            try:
                self._prepare()
            except Exception as exc:  # noqa: BLE001 -- named, the eager defect path (counted) serves
                why = f"prepare: {type(exc).__name__}: {exc}"[:300]
        if why is not None:
            self.pfg.off(why)

    # ------------------------------------------------------------------------------------------------------------------------ build
    def _static_reason(self) -> Optional[str]:
        """Why the pieces are not built for this peer (None = they are): the boot-time conditions, each by name."""
        ex, rt = self.ex, self.rt
        if getattr(ex, "exchange_mode", "put") != "put":
            return f"exchange mode {ex.exchange_mode!r}: the pieces need the put + out-of-band flag mode"
        if bool(getattr(ex, "pull", False)):
            return ("pull-mode partials (to_host_path=pull_bar1_read): a partial stays in the card's own out-slot and the host reads it; put_pf pushes "
                    "(the live path is push_bar1_write) -- no second protocol, the eager loop serves")
        if getattr(rt, "lanes", None) is not None:
            return ("pdconc lanes: lane P would run beside lane D and needs a graph pool of its own (the pieces share the decode graphs' pool, prefill and "
                    "decode never run at the same time without lanes)")
        if not self.g.partial_slot_bytes >= self.g.prefill_partial_bytes:
            return f"partial_slot_bytes {self.g.partial_slot_bytes} < prefill_partial_bytes {self.g.prefill_partial_bytes}"
        return str(getattr(getattr(rt.experts, "lib", None), "pieces_off", "") or "") or None      # (a V100's library, formhp_v100_forms.MemberCalls)

    def _prepare(self) -> None:
        gr, g, dev = self.gr, self.g, self.gr.device
        self.pf = self._attach(self.lib)
        if not getattr(self.pf, "has_launchers", True):
            raise FormhpForwardError("the kernel library has no wait_pf / put_pf launchers (a build without the prefill piece kernels)")
        self.K = dict(self.pf.K)
        S, H, k = self.S, self.hidden, self.topk
        tm = self.rt.tier_map
        from flliper.srt.layers.moe.formhp_classify_kernel import ClassifyWorkspace

        mk = dict(device=dev)
        self.h = torch.zeros((S, H), dtype=self.ex.dtype, **mk)
        self.ids = torch.zeros((S, k), dtype=torch.int32, **mk)
        self.w = torch.zeros((S, k), dtype=torch.float32, **mk)
        self.zeros = torch.zeros((S, k), dtype=torch.float32, **mk)
        self.n_dev = torch.zeros(1, dtype=torch.int32, **mk)
        self.rows = torch.arange(S, dtype=torch.int32, **mk).unsqueeze(1)
        self.pf_state = torch.zeros(int(self.K["FORMHP_PF_STATE_WORDS"]), dtype=torch.int64, **mk)
        self.ws = ClassifyWorkspace(S * k, tm.num_experts, dev, n_tiers=gr.ws.n_tiers)
        pin = self.cuda
        self._h_state = torch.zeros(gr.state.d_state.numel(), dtype=torch.int64, pin_memory=pin)
        self._h_pf = torch.zeros(self.pf_state.numel(), dtype=torch.int64, pin_memory=pin)
        self._h_err = torch.zeros(1, dtype=torch.int32, pin_memory=pin)
        self.static_bytes = sum(int(t.numel()) * int(t.element_size()) for t in
                                (self.h, self.ids, self.w, self.zeros, self.n_dev, self.rows, self.pf_state, self.ws.tier, self.ws.slot, self.ws.row,
                                 self.ws.by_tier, self.ws.compact, self.ws.counts, self.ws.err, self.ws.uniq_expert, self.ws.uniq_slot, self.ws.uniq_row,
                                 self.ws.uniq_count, self.ws.rank_of))
        self.pfg.static_mib = int(-(-self.static_bytes // (1 << 20)))
        base = type(gr.ep).from_buffer_copy(gr.ep)
        base.part_bytes, base.src_bf16, base.trace = int(g.prefill_partial_bytes), (1 if gr.src_bf16 else 0), None
        base.deadline_ns = max(int(base.deadline_ns), PF_MIN_DEADLINE_NS)
        # formhp-einecode LA12j (boot LA12B5h: ``FORMHP-PEER-PFGRAPH EAGER rank=4 ... compact request header on a seat that did not agree compact rows`` on EVERY prefill window of
        # the V100 x4): the endpoint was always built ``compact=False``. The kernels speak the compact header (the old V100 peer passed its handshake's prefill_rows here, formhp_v100_peer.py
        # ``compact=self.pf_compact``); the rank path agrees the form per seat -- ``ex.request_compact`` is set by formhp_construct from the SAME cards + FLLIPER_FORMHP_PF_COMPACT the host reads.
        self.compact_agreed = bool(getattr(self.ex, "request_compact", False))
        self.ep = self.pf.endpoint(base, pf_state_ptr=self.pf_state.data_ptr(), g=g, compact=self.compact_agreed, hdr_rereads=PF_HDR_REREADS, consume_in_put=False,
                                   req_slot_stride=int(g.req_chunk_bytes), host_part_slot_stride=int(g.part_chunk_bytes))
        self.phase = int(self.K["FORMHP_PF_PHASE_FULL"])
        # formhp-spinwait-1110: the card's capability decides FULL / SPIN (+ FLUSH node) -- the code the V100 peers had a copy of
        self.variant, self.variant_why = "full", "host simulation (no CUDA)"
        #: formhp-pfgridcopy-1122: blocks of the request copy of the ``grid`` variant (a constant of every captured piece)
        self.copy_blocks = pfk.copy_blocks(K=self.K)
        if self.cuda:
            self.variant, self.variant_why = pfk.phase_choice(can_flush=pfk.can_flush_remote_writes(int(getattr(dev, "index", 0) or 0)),
                                                              has_grid=bool(getattr(self.pf, "has_copy", False)))
        self.stream = torch.cuda.Stream(dev) if self.cuda else None

    def _effect_extra(self) -> str:
        return (f"booked_mib={self.booked_mib:.0f} phase={self.variant} lanes=0 scratch_shared={int(getattr(self.rt, 'pf_scratch', None) is not None)} "
                f"decode_graphs={len(self.gr.rows)}")

    # ------------------------------------------------------------------------------------------------------------------------ the piece
    def _scope(self):
        """The expert precision phase PREFILL (the eager prefill window's arithmetic) and the held scratch for the Marlin caches (warm-up AND capture)."""
        st = contextlib.ExitStack()
        try:
            from flliper.srt.layers.moe import formhp_exprec as _xp

            st.enter_context(_xp.phase_scope(_xp.PREFILL))
        except Exception:  # noqa: BLE001 -- a stand-in without the switch: the call runs as it is
            pass
        scr = getattr(self.rt, "pf_scratch", None)
        if scr is not None:
            st.enter_context(scr.piece_scope())
            st.enter_context(scr.active())
        return st

    def _middle(self, L: int, B: int) -> torch.Tensor:
        """The expert pass of a piece at the fixed width B on the static buffers: classify, padding rows (>= n_dev) out of every lane, the tier's Marlin call.
        Returns the partial ``[B, H]`` (bf16 with ``src_bf16``, else fp32), rows >= n_dev exactly 0."""
        rt = self.rt
        from flliper.srt.layers.moe.formhp_classify_kernel import classify_lookups

        h, ids, w = self.h[:B], self.ids[:B], self.w[:B]
        slots = classify_lookups(rt.tier_map, L, ids, self.ws)[rt.my_tier]
        slots = slots.masked_fill(self.rows[:B] >= self.n_dev, -1)   # the padding of a bucket wider than the chunk: no lane, no work, no weight
        wts = torch.where(slots >= 0, w, self.zeros[:B])
        with self._scope():
            if self.gr.src_bf16:
                call = getattr(rt.experts, "call_bf16_masked", None) or rt.experts.call_bf16
                return call(L, h, slots, wts)
            return rt.experts(L, h, slots, wts)

    def _piece_body(self, L: int, B: int) -> None:
        """One piece (layer L, bucket B): receive chunk k (the chunk index lives on the device, PF_K), the expert pass at the fixed width, send. No host read, no
        branch on a device value, no synchronisation: this is what gets captured; eagerly (the DRY warm-up, CPU tests) it is the same code."""
        gr, pf = self.gr, self.pf
        st = torch.cuda.current_stream(gr.device) if self.cuda else _NoStream()
        if self.variant == "full":   # formhp-spinwait-1110: the shared piece wait (formhp_peer_pfkern.wait_piece), one code for every card
            pf.wait_pf(self.ep, L, self.h[:B], self.ids[:B], self.w[:B], self.n_dev, B, self.phase, st)
        else:
            pfk.wait_piece(pf, self.ep, L, self.h[:B], self.ids[:B], self.w[:B], self.n_dev, B, st, self.variant, self.K, blocks=self.copy_blocks)
        pf.put_pf(self.ep, L, self._middle(L, B).contiguous(), self.n_dev, st)

    # ------------------------------------------------------------------------------------------------------------------------ capture
    def _dry_prepare(self) -> None:
        self.pf_state.zero_()
        self.gr.state.d_state[ST_ABORT].fill_(DRY_WORD)   # DRY: every kernel of the piece drains (n_dev 0), the Marlin call runs on masked lanes

    def _dry_check(self, L: int, B: int) -> None:
        got = int(self.gr.state.d_state[ST_ABORT].item()) & ((1 << 64) - 1)
        if got != DRY_WORD:
            raise FormhpForwardError(f"dry replay of the prefill piece (layer {L}, bucket {B}) left abort word {got:#x}")

    @contextlib.contextmanager
    def _capture_ctx(self, g: Any, pool: Any):
        """Capture on the piece stream into the shared pool. The low-level begin / end (not ``torch.cuda.graph``): that one runs gc + empty_cache on every entry
        -- 240 times for the ladder; the peer does it once per bucket (``after_bucket``). thread_local: the heartbeat threads of the process stay out."""
        if pool is not None:
            g.capture_begin(pool, capture_error_mode="thread_local")
        else:
            g.capture_begin(capture_error_mode="thread_local")
        cause: Optional[BaseException] = None
        try:
            yield
        except BaseException as exc:  # noqa: BLE001 -- re-raised; a failing capture_end must not hide it
            cause = exc
            raise
        finally:
            try:
                g.capture_end()
            except BaseException:  # noqa: BLE001
                if cause is None:
                    raise

    def _free_mib(self) -> int:
        return int(torch.cuda.mem_get_info(self.gr.device)[0]) >> 20

    def _vram_guard(self, B: int) -> Optional[str]:
        """Before a bucket's capture: leave it out by name when the card would drop below the physical floor."""
        free, need = self._free_mib(), pool_estimate_mib(B, self.hidden, self.topk)
        if free - need < FREE_FLOOR_MIB:
            return (f"VRAM: {free} MiB free on the card, the pieces of bucket {B} take ~{need} MiB of pool and the physical floor is "
                    f"{FREE_FLOOR_MIB} MiB free -- not captured")
        return None

    def _after_bucket(self, B: int) -> None:
        import gc

        gc.collect()
        if self.cuda:
            torch.cuda.empty_cache()

    def capture(self, pool: Any) -> Any:
        """Right behind the decode round graphs (their pool is handed on), inside ``FormhpPeerGraphRuntime.capture``'s DRY bracket, before the allocator trim
        and before the engine loop exists. NEVER raises into the decode capture: a failure turns the pieces off by name. Returns the pool handle."""
        pfg = self.pfg
        if pfg.off_why is not None:
            return pool
        try:
            if self.cuda:
                torch.cuda.synchronize(self.gr.device)
                torch.cuda.empty_cache()   # the warm-ups of the decode capture must not count as the pieces' pool
            sync = self.stream.synchronize if self.cuda else (lambda: None)
            with (torch.cuda.stream(self.stream) if self.cuda else contextlib.nullcontext()):
                pool = pfg.capture(self._piece_body, new_graph=self._new_graph, capture_ctx=self._capture_ctx, prepare=self._dry_prepare,
                                   sync=sync, check=self._dry_check, free_mib=self._free_mib, pool=pool, after_bucket=self._after_bucket,
                                   skip_bucket=self._vram_guard)
                self.pf_state.zero_()
                sync()
        except Exception as exc:  # noqa: BLE001 -- the decode graphs stay; the prefill windows run the eager defect path, counted
            pfg.graphs.clear()
            pfg.off(f"capture: {type(exc).__name__}: {exc}"[:300])
            return pool
        self.gr.graph_pool = pool
        if not pfg.graphs:
            pfg.off("no bucket could be captured: " + "; ".join(f"{b}: {w}" for b, w in sorted(pfg.missing.items()))[:240])
            return pool
        ok, why = self.selftest(pool)
        self.emit(f"{MARK} self-test {'PASSED' if ok else 'FAILED -> eager defect path'} rank={self.ex.rank}: {why}")
        if not ok:
            pfg.graphs.clear()
            pfg.off(f"self-test failed: {why}"[:300])
            return pool
        self._book()
        self.emit(f"{MARK} ON rank={self.ex.rank} seat={self.gr.seat}: prefill pieces for buckets {sorted(b for b in pfg.ladder if b not in pfg.missing)} x "
                  f"{self.layers} layers ({len(pfg.graphs)} graphs, biggest first, the decode graphs' pool) wait_pf variant '{self.variant}' ({self.variant_why}; full = the decode wait's visibility: sender "
                  f"fence + read-back), partials PUSHED (put_pf = the decode put's path), Marlin caches from the held scratch="
                  f"{int(getattr(self.rt, 'pf_scratch', None) is not None)}; static buffers {pfg.static_mib} MiB + pool growth {pfg.pool_mib} MiB MEASURED, booked in the "
                  f"card ledger ({self.booked_mib:.0f} MiB); the effect line name={EFFECT_NAME} follows by window count (eager_prefill must stay 0)")
        return pool

    SELFTEST_MAX_REL = 0.03   # bf16 Marlin at M = B against M = n: different tile configs, same arithmetic (the host prefill graph's self-test uses 0.05)

    def selftest(self, pool: Any) -> Tuple[bool, str]:
        """The CAPTURED expert pass against the EAGER one (design G2, V100 review): at the smallest and the biggest captured bucket, with n in {1, B/3, B} live
        rows and GARBAGE in the padded rows, on a layer at the start and at the end -- relative L2 of the first n rows <= ``SELFTEST_MAX_REL``, finite, and the
        padded rows of the captured output exactly 0 (they must have no lane). The kernels are not in it (they need a host); the capture of the Marlin pass at
        prefill width under the expert precision phase PREFILL, with the scratch carve, is. Own graphs in the shared pool (freed behind it); no tolerance
        between a graph and itself is claimed -- no bit comparison."""
        pfg = self.pfg
        if not self.cuda and not getattr(self, "_selftest_cpu", False):
            return True, "skipped (no CUDA device)"
        got_buckets = sorted({B for (_L, B) in pfg.graphs})
        if not got_buckets:
            return False, "no bucket to test"
        dev, E, k, H = self.gr.device, int(self.rt.tier_map.num_experts), self.topk, self.hidden
        gen = torch.Generator().manual_seed(1110)
        checked, worst = 0, 0.0
        stream_ctx = torch.cuda.stream(self.stream) if self.cuda else contextlib.nullcontext()
        try:
            with stream_ctx:
                for B in sorted({got_buckets[0], got_buckets[-1]}):
                    for n in sorted({1, max(1, B // 3), B}):
                        L = 0 if checked % 2 == 0 else self.layers - 1
                        h_c = (torch.randn(n, H, generator=gen) * 0.5).to(self.h.dtype)
                        ids_c = torch.randint(0, E, (n, k), generator=gen, dtype=torch.int32)
                        w_c = torch.rand(n, k, generator=gen)
                        self.h.fill_(37.0)
                        self.w.fill_(9.0)
                        self.ids.copy_(torch.randint(0, E, tuple(self.ids.shape), generator=gen, dtype=torch.int32).to(dev))   # valid ids in the padding too
                        self.h[:n].copy_(h_c.to(dev))
                        self.ids[:n].copy_(ids_c.to(dev))
                        self.w[:n].copy_(w_c.to(dev))
                        self.n_dev.fill_(n)
                        self.ws.err.zero_()
                        g = self._new_graph()
                        with self._capture_ctx(g, pool):
                            out_g = self._middle(L, B)
                        g.replay()
                        if self.cuda:
                            self.stream.synchronize()
                        got = out_g[:n].float().clone()
                        pad = float(out_g[n:B].float().abs().max()) if B > n else 0.0
                        self.n_dev.fill_(n)
                        ref = self._middle_eager(L, n).float()
                        if self.cuda:
                            self.stream.synchronize()
                        if not bool(torch.isfinite(got).all()):
                            return False, f"bucket {B} n={n} layer {L}: non-finite output"
                        if pad != 0.0:
                            return False, f"bucket {B} n={n} layer {L}: the padded rows are not 0 (max {pad:g})"
                        rel = float((got - ref).norm() / (ref.norm() + 1e-12))
                        worst = max(worst, rel)
                        if rel > self.SELFTEST_MAX_REL:
                            return False, f"bucket {B} n={n} layer {L}: rel L2 {rel:.3g} > {self.SELFTEST_MAX_REL}"
                        if int(self.ws.err.item()):
                            return False, f"bucket {B} n={n} layer {L}: the classify counted an out-of-range id on valid ids"
                        del g, out_g
                        checked += 1
        except Exception as exc:  # noqa: BLE001 -- a captured form that cannot even run is not proven
            return False, f"{type(exc).__name__}: {exc}"[:300]
        finally:
            self.n_dev.zero_()
            self.pf_state.zero_()
        return True, f"{checked} cases (buckets {sorted({got_buckets[0], got_buckets[-1]})}, n in 1 / B/3 / B, garbage padding) captured == eager within rel L2 {self.SELFTEST_MAX_REL} (worst {worst:.3g}), padded rows exactly 0"

    def _middle_eager(self, L: int, n: int) -> torch.Tensor:
        """The reference of the self-test: the eager expert pass on exactly ``n`` rows (no padding, no mask)."""
        rt = self.rt
        from flliper.srt.layers.moe.formhp_classify_kernel import classify_lookups

        h, ids, w = self.h[:n], self.ids[:n], self.w[:n]
        slots = classify_lookups(rt.tier_map, L, ids, self.ws)[rt.my_tier].contiguous()
        wts = torch.where(slots >= 0, w, self.zeros[:n])
        with self._scope():
            if self.gr.src_bf16:
                call = getattr(rt.experts, "call_bf16_masked", None) or rt.experts.call_bf16
                return call(L, h, slots, wts)
            return rt.experts(L, h, slots, wts)

    @staticmethod
    def _planned_mib(led: Any) -> Optional[float]:
        """What the plan had put aside for the pieces, read in front of the booking that replaces it (a V100 world member's own post included); None = this ledger holds no plan post of them."""
        from flliper.srt.formhp_plan import V100_RANK_PIECES_ITEM as _v100_extra

        got = [float(getattr(e, "mib", 0.0)) for n, e in dict(getattr(led, "entries", None) or {}).items() if n in (LEDGER_ITEM, _v100_extra)]
        return sum(got) if got else None

    def _book(self) -> None:
        """The measured cost (static buffers + the pool growth of the capture) into the card's ledger as a runtime item of phase capture: the household knows it
        instead of finding it as unexplained growth (V100-GRAPH-POOL's counterpart)."""
        self.booked_mib = float(self.pfg.static_mib + self.pfg.pool_mib)
        led = self._ledger
        if led is False:
            try:
                from flliper.srt import formhp_vram_ledger as _fvl

                led = _fvl.current()
            except Exception:  # noqa: BLE001 -- an instrument
                led = None
        if led is not None:
            try:
                planned = self._planned_mib(led)
                led.book(LEDGER_ITEM, self.booked_mib, "capture", "measured after the prefill piece capture")
                # LA12B5i4: a V100 world member booked the pieces' measured MiB beyond the peer seed as its own plan post (formhp_plan.V100_RANK_PIECES_ITEM); the measurement above now
                # carries the whole cost, so that post is released (counted once, never twice)
                from flliper.srt.formhp_plan import V100_RANK_PIECES_ITEM as _v100_extra

                led.release(_v100_extra)
                if planned is not None and self.booked_mib > planned:                              # qwen-1226: the experts have the difference by now -- the plan's count is too low for this build
                    self.emit(f"{MARK} MORE THAN PLANNED rank={self.ex.rank}: the prefill pieces took {self.booked_mib:.0f} MiB (static buffers {self.pfg.static_mib} + pool growth {self.pfg.pool_mib}), the plan had "
                              f"{planned:.0f} for them (formhp_plan.peer_pf_pieces_seed_mib): this card stands {self.booked_mib - planned:.0f} MiB over its line until the plan counts them right")
            except Exception as exc:  # noqa: BLE001
                self.emit(f"{MARK} ledger booking failed: {type(exc).__name__}: {exc}")

    # ------------------------------------------------------------------------------------------------------------------------ serve
    def _not_now(self, rt: Any, dense0: int, n_chunks: int, compact: bool) -> Optional[str]:
        """Per-window reasons the pieces do not serve THIS prefill window (None = they can). Boot-time reasons come from ``pfg.route``."""
        if getattr(rt, "lanes", None) is not None:
            return "pdconc lanes active (lane P needs a pool of its own)"
        if compact and not self.compact_agreed:
            return "compact request header on a seat that did not agree compact rows"
        cold = getattr(rt, "cold", None)
        if cold is not None and deals_in(getattr(cold, "share", None), rt._cursor.round):      # (a pass the host deals no cold row in: qwen-1225, FORMHP-PEERCOLD-PASS)
            return "cold share active (the per-window cold apply is dynamic: PEERCOLD runs eager)"
        if bool(getattr(self.ex, "pull", False)):
            return "pull-mode partials"
        g = self.g
        if (n_chunks - 1) // g.buffer_depth >= g.max_uses_per_window:
            return f"n_chunks {n_chunks} outside the window's use budget (buffer_depth {g.buffer_depth}, max_uses_per_window {g.max_uses_per_window})"
        return None

    #: the stable short name of each per-window reason of :meth:`_not_now` (the live eager line's ``prefill_defect:<key>``; the text carries numbers)
    _NOT_NOW_KEYS = (("pdconc lanes", "pdconc_lanes"), ("compact request header", "compact_header"), ("cold share", "cold_share"), ("pull-mode", "pull_partials"),
                     ("n_chunks", "n_chunks_budget"))

    def _not_now_key(self, why: str) -> str:
        for prefix, key in self._NOT_NOW_KEYS:
            if why.startswith(prefix):
                return key
        return "not_now"

    def _pieces_serve(self, dense0: int, n_chunks: int) -> bool:
        """Do the prefill pieces own this window the decode graph declined? formhp-v100set-1110: the V100's rule (``V100Peer._pieces_serve``, formhp-v100bs32-1109 G3).
        Since F1 this is JUST the geometry's own verdict: ``Geometry.is_prefill_window`` already IS ``formhp_rows.window_class`` over the boot-agreed ladder (S2a), so the
        peer sees the same class as the host -- including a ONE-chunk window above ``prefill_floor`` on no rung of the decode ladder (a short prompt with many seats), whose
        partial the host now writes in the prefill format too (``partial_dtype`` goes through the same method)."""
        return self.g.is_prefill_window(dense0, n_chunks)

    def take_eager_cause(self) -> Optional[Tuple[str, int, int, bool]]:
        """(reason, dense rows of chunk 0, chunks, noted) of the prefill defect :meth:`serve_window` named for THIS round, read once and cleared (a cause never
        carries into the next round); None = none (a decode-size window / a plain decode-graph decline). ``noted``: ``PrefillGraphs.note_eager`` already wrote the
        window's live line (its own 1st / 64th line) -- the live eager line only COUNTS it then (no double lines)."""
        return self.__dict__.pop("_eager_cause", None)

    def serve_window(self, rt: Any) -> Optional[int]:
        """The request of layer 0 is visible and the decode graph declined it. A prefill window the pieces can take is served here (the cursor is advanced a whole
        round); returns its total row count. None = not ours (no fresh request, a decode-size window) or the eager defect path (named + counted here)."""
        cur = rt._cursor
        if cur.next_layer != 0 or cur.broken is not None:
            return None
        ex, g = self.ex, self.g
        round_no = cur.round
        from flliper.srt.formhp_worker_forward import _peer_request_pending

        if not _peer_request_pending(ex, round_no, 0, 0):
            return None
        h_seq, h_chunk, h_n, h_word = ex._read_header(g.peer_req_slot(0))
        if h_seq != seq_of(round_no, 0, g.layers_per_round) or h_chunk != 0:
            return None
        if h_n == 0:            # qwen-uebertrag-1223 (q14): the host runs this round without this card (FormhpExchangeV2.sit_out)
            cur.advance_round()
            rt.rounds_sat_out = int(getattr(rt, "rounds_sat_out", 0)) + 1
            return 0
        dense0, n0, compact = pfp.split_prefill_header(h_word)
        if not self._pieces_serve(dense0, h_n):
            return None   # a decode-size window the decode graph has no row count for: the eager loop, counted by the decode graph
        rp = getattr(rt, "pf_relief_peer", None)
        if rp is not None and rp.may_share(round_no, h_n):
            # qwen-uebertrag-1223 (q16): this card also computes experts of a relieved seat in this round (formhp_pf_relief step 2) -- the captured pieces do not know them, the eager loop adds
            # them. The host closes such a window only with every owner's ACK, so a share left out would be a named error, never a short sum
            self.relief_rounds = int(getattr(self, "relief_rounds", 0)) + 1
            self._eager_cause = ("relief_share", dense0, h_n, True)
            return None
        pfg = self.pfg
        why = self._not_now(rt, dense0, h_n, compact)
        key = self._not_now_key(why) if why is not None else ""
        B: Optional[int] = None
        if why is None:
            try:
                B, why = pfg.route(dense0, h_n)
                key = pfg.route_key
            except ValueError as exc:   # a chunk over the sub-chunk: the eager loop raises it by name
                why, key = f"protocol: {exc}", "protocol"
        if B is None:
            pfg.note_eager(why or "not routed", dense0, h_n)
            self._eager_cause = (f"prefill_defect:{key or 'not_routed'}", dense0, h_n, True)   # noted: note_eager wrote the live line; # formhp-v100set-1110: the live eager line names it (FormhpPeerRuntime._eager_live_note)
            return None
        if pfg.route_up_from:
            pfg.note_up(pfg.route_up_from, B)   # formhp-v100eagerlive-1110 (shared route): served in a larger CAPTURED bucket -- counted, named once per own bucket
        t0 = time.perf_counter()
        try:
            pieces, total_rows = self._run_window(rt, round_no, B, h_n, dense0)
        except BaseException as exc:
            cur.broken = exc
            self.gr.errors.append(exc)
            raise
        cur.advance_round()
        self._last_round = round_no
        dec = getattr(self.gr, "declined", None)
        if isinstance(dec, int) and dec > 0:
            self.gr.declined = dec - 1   # the decode graph counted this window as declined -> the PEERGRAPH ``eager_rounds`` counts only rounds the eager loop really served
        win_ms = (time.perf_counter() - t0) * 1e3
        self._piece_time(round_no, B, h_n, pieces, win_ms)
        line = pfg.note_window(B, dense0, h_n, pieces, win_ms=win_ms, hit0=n0 if compact else dense0)   # LA12j: a compact header's n = the hit rows of chunk 0
        if line:
            self.emit(line)
        return total_rows

    def _piece_time(self, round_no: int, B: int, n_chunks: int, pieces: int, win_ms: float) -> None:
        """formhp-pfstueckzeit-1122 FORMHP-PEER-PFTIME: the device's time sums of the window just served (the ``pf_state`` copy the verdict read), one line per
        MULTI-chunk window -- the windows whose exchange latency is the question (P2B119: ~2 ms a chunk on an empty answer). An instrument: it never raises."""
        try:
            t = pfp.piece_time(self.K, [int(v) for v in self._h_pf.tolist()])
            self.last_piece_time = t
            if t is None or int(n_chunks) < 2:
                return
            self.emit(pfp.piece_time_line(t, rank=self.ex.rank, seat=self.gr.seat, round_no=round_no, bucket=B, n_chunks=n_chunks, layers=self.layers,
                                          pieces=pieces, win_ms=win_ms))
        except Exception as exc:  # noqa: BLE001 -- an instrument
            if not getattr(self, "_piece_time_failed", False):
                self._piece_time_failed = True
                self.emit(f"{pfp.PFTIME_MARK} rank={self.ex.rank} failed (named once): {type(exc).__name__}: {exc}")

    def _board(self, rt: Any, fn: str, *args) -> None:
        try:
            from flliper.srt import formhp_peer_vram as _pvb

            getattr(_pvb, fn)(*args)
        except Exception:  # noqa: BLE001 -- an instrument
            pass

    def _arm_window(self, round_no: int, n_chunks: int) -> None:
        """Before every WINDOW (on the piece stream): the round word, the abort word (a soft decline of the armed layer-0 wait must go), the chunk index and the
        shared-phase word at 0, the enqueued C for the device's drift check, the classify accumulators. The credit memory (PF_PREV_USE) stays across
        CONSECUTIVE windows and is dropped when other rounds lay between (it ages past the serial compare's half space otherwise; V100 review D2)."""
        K, st = self.K, self.gr.state.d_state
        st[ST_ROUND].fill_(int(round_no))
        st[ST_ABORT].fill_(0)
        self.pf_state[K["FORMHP_PF_K"]].fill_(0)
        self.pf_state[K["FORMHP_PF_RDY"]].fill_(0)
        self.pf_state[K["FORMHP_PF_NCHUNKS"]].fill_(int(n_chunks))
        last = self._last_round
        if last is None or int(round_no) != int(last) + 1:
            p0 = int(K["FORMHP_PF_PREV_USE0"])
            self.pf_state[p0: p0 + int(self.g.buffer_depth)].fill_(0)
        t0 = K.get("FORMHP_PF_T0")
        if t0 is not None:   # formhp-pfstueckzeit-1122: the pieces' time sums of THIS window (one fill on the piece stream)
            self.pf_state[int(t0): int(t0) + int(K["FORMHP_PF_T_WORDS"])].fill_(0)
        self.ws.counts.zero_()
        self.ws.err.zero_()

    def _run_window(self, rt: Any, round_no: int, B: int, n_chunks: int, dense0: int) -> Tuple[int, int]:
        """Enqueue every piece of the window behind the declined round, one event, ONE wait (asleep on the event, woken every ``liveness_every_s`` for the host's
        liveness). Returns (pieces, total rows)."""
        gr, ex, g = self.gr, self.ex, self.g
        gr.check_unmoved()
        gr.state.clear_dry()
        _mirror_store(gr.mirror.ptr, 0)
        cold_free = getattr(rt, "cold", None) is None
        if cold_free:
            self._board(rt, "board_round_rows", dense0, round_no, id(rt))
        cur_stream = torch.cuda.current_stream(gr.device) if self.cuda else None
        ctx = torch.cuda.stream(self.stream) if self.cuda else contextlib.nullcontext()
        with ctx:
            if self.cuda:
                self.stream.wait_stream(cur_stream)   # the control records / tier-map edits are in before the first piece reads them
            self._arm_window(round_no, n_chunks)
            pieces = self.pfg.enqueue(B, n_chunks)
            self._h_state.copy_(gr.state.d_state, non_blocking=True)
            self._h_pf.copy_(self.pf_state, non_blocking=True)
            self._h_err.copy_(self.ws.err, non_blocking=True)
            ev = self._new_event()
            ev.record(self.stream) if self.cuda else ev.record()
        fin, failed = threading.Event(), []
        gr._waiter().post(ev, fin, failed)
        live = getattr(ex, "liveness", None)
        host = g.host_rank
        seq0 = seq_of(round_no, 0, self.layers)
        gone: Optional[str] = None
        next_check = gr.clock_fn() + gr.liveness_every_s
        t_start = time.perf_counter()
        try:
            while not fin.is_set():
                now = gr.clock_fn()
                if gone is None and live is not None and now >= next_check:
                    next_check = now + gr.liveness_every_s
                    why = live(host)
                    if why is not None:
                        gone = why
                        _mirror_store(gr.mirror.ptr, D.abort_word(D.C["FORMHP_ABORT_PEER_GONE"], D.C["FORMHP_PARTICIPANT_HOST"], seq0))
                fin.wait(gr.liveness_every_s)   # asleep on the window's end, not polled
            # no wall-clock guard like the decode round's: a prefill window legitimately runs for many seconds; the piece kernels carry the deadline on every
            # request flag (ep.base.deadline_ns, a silent host aborts the window by name and the rest drains), the liveness above covers a dead host
        finally:
            if self.cuda:
                cur_stream.wait_event(ev)   # later driver work (control records, the next round) is ordered behind the window
        if failed:
            raise failed[0]
        total = self._verdict(round_no, gone, n_chunks, dense0, time.perf_counter() - t_start)
        if cold_free:
            if total > dense0:
                self._board(rt, "board_round_rows", total - dense0, round_no, id(rt))
            self._board(rt, "board_round_end")
        rt._early_prev = None   # review 90-4: the cold-early stage is a cold-share feature; a pieces window leaves none behind
        return pieces, total

    def _verdict(self, round_no: int, gone: Optional[str], n_chunks: int, dense0: int, waited_s: float) -> int:
        """The window ended: the device words, by name. Returns the total rows of the window."""
        gr, K = self.gr, self.K
        st = [int(v) & ((1 << 64) - 1) for v in self._h_state.tolist()]
        pf = [int(v) for v in self._h_pf.tolist()]
        self.pfg.dev = {"pieces": pf[K["FORMHP_PF_PIECES"]], "windows": pf[K["FORMHP_PF_WINDOWS"]], "hdr_rereads": pf[K["FORMHP_PF_REREADS"]],
                        "hdr_reread_ok": pf[K["FORMHP_PF_REREAD_OK"]], "err": self._err_name(pf)}
        abort = st[ST_ABORT]
        host = self.g.host_rank
        if abort == 0:
            if int(self._h_err[0]):
                raise TierMapError(f"peer rank {self.ex.rank}: router id(s) outside 0..{self.rt.tier_map.num_experts - 1} in prefill window {round_no} "
                                   "(counted on the device, the lookup was in no tier; the eager peer raises at the classify)")
            hword = pf[K["FORMHP_PF_HWORD"]]
            last_dense = (hword >> 32) & 0xFFFFFFFF
            return dense0 if n_chunks == 1 else (n_chunks - 1) * self.S + (last_dense or dense0)
        reason, who, seq = (abort >> 56) & 0xFF, (abort >> 48) & 0xFF, abort & ((1 << 48) - 1)
        L = self.layers
        seq_w = st[int(D.C["FORMHP_DSTATE_SEQ"])]
        layer = (seq_w - round_no * L) % (1 << 32) if seq_w else -1
        wait_s = st[int(D.C["FORMHP_DSTATE_WAIT_NS"])] / 1e9
        live = getattr(self.ex, "liveness", None)
        if gone is None and live is not None and reason in (D.C["FORMHP_ABORT_DEADLINE_REQ"], D.C["FORMHP_ABORT_HOST_RELEASE"]):
            gone = live(host)
        if gone is not None or reason == D.C["FORMHP_ABORT_PEER_GONE"]:
            raise FormhpPeerGone(host, "arrival", f"{gone or 'abort mirror'} (prefill pieces, layer {layer})", max(wait_s, waited_s))
        if reason == D.C["FORMHP_ABORT_DEADLINE_REQ"]:
            raise FormhpPeerDeadline(host, "arrival", f"request of seq {seq_w} (layer {layer} of prefill window {round_no}) in the pieces; piece_error="
                                     f"{self._err_name(pf)}", wait_s)
        hdr = st[ST_HDR]
        if reason == D.C["FORMHP_ABORT_PROTOCOL"]:
            raise FormhpHeaderMismatch(
                f"peer prefill pieces (rank {self.ex.rank}, layer {layer} of window {round_no}, enqueued C={n_chunks}): PROTOCOL piece_error="
                f"{self._err_name(pf)} last_value={st[int(D.C['FORMHP_DSTATE_LAST_VALUE'])]:#x} hdr(chunk<<32|n_chunks)={hdr:#x}")
        raise FormhpForwardError(f"peer prefill pieces aborted: reason {reason} who {who} seq {seq} (layer {layer}, window {round_no}) piece_error="
                                 f"{self._err_name(pf)} state {st}")

    def _err_name(self, pf: List[int]) -> str:
        code = int(pf[int(self.K["FORMHP_PF_ERR"])])
        return "-" if code == 0 else str(getattr(self.pf, "err_names", {}).get(code, code))


class _NoStream:
    """A CPU world has no stream: the kernel stand-in only reads ``cuda_stream``."""

    cuda_stream = 0


def build(gr: Any, *, lib: Any = None, **kw) -> Optional[PeerPfPieces]:
    """The pieces of a peer's graph runtime, or None when the switch is off (``FLLIPER_FORMHP_PEER_PFGRAPH=0``: nothing is counted then either -- the A/B
    state is the old behaviour). A refused build is NOT None: the object stands, off by name, and counts every prefill window it cannot take."""
    if not enabled():
        logger.info("%s OFF rank %s: FLLIPER_FORMHP_PEER_PFGRAPH=0 (the eager Python loop serves every prefill window)", MARK, gr.exchange.rank)
        return None
    pf = PeerPfPieces(gr, lib=lib, **kw)
    if pf.pfg.off_why is not None:
        logger.warning("%s refused rank %s: %s -- prefill windows run the eager defect path, counted", MARK, gr.exchange.rank, pf.pfg.off_why)
    return pf
