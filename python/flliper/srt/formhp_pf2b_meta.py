"""formhp-pf2b-runner-1108 S1i: the METADATA BUILDER of a stage -- from a micro-batch's argument block to the ForwardBatch the stage's real
layers run with, on the stage card's own pools.

REUSED, NOT REBUILT:
* the ForwardBatch field set of an EXTEND batch: model_executor/runner/prefill_cuda_graph_runner.capture_prepare (the same constructor call,
  the same fields; prefix = seq_lens - extend_seq_lens as QwenSparseAttnBackend reads it);
* the request slot: the pool's own ``alloc`` (HybridReqToTokenPool: the mamba slot + req_index_to_mamba_index_mapping), a fresh GDN state the
  way serving clears it (MambaPool.clear_slots, like formhp_pfgraph._SlotState.start_fresh), token slots from the KV allocator (formhp_pfgraph
  self-test), the req_to_token row written once per request and episode;
* the layer RANGE: the model's pipeline-parallel stage path (WP5, models/qwen4_exp.py: the hyper-connection stream crosses a stage boundary as
  ``pp_proxy_tensors["hidden_states"]``, the loop runs ``range(start_layer, end_layer)``, a non-last stage returns the stream, the last mixes
  and norms) -- ``pp_view`` points start / end layer and the first / last role at the stage's range for the call;
* backends: the card's own HybridLinearAttnBackend (QwenSparseAttnBackend + GDNAttnBackend) bound to its pools, selected through
  forward_context exactly as formhp_pfgraph does.

STATIC METADATA. ``StageMeta`` holds every per-micro-batch tensor at a FIXED address sized for the width (positions, out_cache_loc,
input ids, request slots, lengths); ``fill(spec)`` copies the block's values in and the ForwardBatch is built on views of them -- the same
buffers a captured stage graph replays from (formhp_pf2b_link.StageGraphs ``prime`` / ``refresh``). ``scratch(spec)`` = every row on the
scratch request slot (warm-up / capture write only that slot).

What a Form B WORKER still lacks for this (its own pools are degenerate: 0 KV heads, no mamba slots, no indexer -- form_a_construction /
kv_cache_mixin): pools of the HOST's geometry for the stage layers. This module only needs ``req_to_token_pool``, ``token_to_kv_pool``,
``token_to_kv_pool_allocator`` and ``attn_backend`` on the runner it is given -- on the device test an ordinary TP=1 runner of the same model.
"""

from __future__ import annotations

import contextlib
import dataclasses
import math
import time
import types
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import os

import torch

from flliper.srt.formhp_pf2b_program import ARG_MAX_REQS, ArgBlock


@dataclasses.dataclass(frozen=True)
class StageBatchSpec:
    """Host values of one micro-batch (pure, from the argument block + the slot map)."""

    rows: int
    req_slots: Tuple[int, ...]
    prefix: Tuple[int, ...]
    extend: Tuple[int, ...]
    start: Tuple[int, ...]
    positions: Tuple[int, ...]
    locs: Tuple[int, ...]

    @property
    def bs(self) -> int:
        return len(self.req_slots)

    @property
    def seq_lens(self) -> Tuple[int, ...]:
        return tuple(p + e for p, e in zip(self.prefix, self.extend))


def batch_spec(blk: ArgBlock, req_slot: Any, loc_of: Any) -> StageBatchSpec:
    """``req_slot(ordinal) -> int`` and ``loc_of(ordinal, pos0, n) -> Sequence[int]`` (the request's token slots of positions
    [pos0, pos0 + n)). Every segment's prefix is its first position (the extend continues the request where it stands)."""
    slots, pre, ext, st, pos, locs = [], [], [], [], [], []
    for s in blk.segs:
        if s.prefix != s.pos0:
            raise ValueError(f"segment of request {s.req}: prefix {s.prefix} != first position {s.pos0}")
        slots.append(int(req_slot(s.req)))
        pre.append(int(s.prefix))
        ext.append(int(s.length))
        st.append(int(s.start))
        pos.extend(range(int(s.pos0), int(s.pos0) + int(s.length)))
        ll = list(loc_of(s.req, int(s.pos0), int(s.length)))
        if len(ll) != s.length:
            raise ValueError(f"request {s.req}: {len(ll)} token slots for {s.length} rows")
        locs.extend(int(x) for x in ll)
    return StageBatchSpec(blk.rows, tuple(slots), tuple(pre), tuple(ext), tuple(st), tuple(pos), tuple(locs))


def pad_dryrun(blocks: Sequence[Any], width: Optional[int] = None) -> Optional[str]:
    """pf2b-prefill-pf2b-1111 part 4c review C: the pre-GO structural dry-run of the padded blocks. ``batch_spec`` must build for every block
    with a scratch-aware mapping (the scratch ordinal -1 gets a dummy slot here, the real cards give it a real scratch slot), the scratch segment
    must be LAST and alone (the real rows stay the prefix every write-back sends), and the segments must tile the block. -> None, or a named
    reason: the executor refuses the episode to today's path BEFORE GO, never a KeyError(-1) / shape crash after GO.
    ``width`` (the episode's micro-batch width, given when padding is on): a block NARROWER than it that carries no scratch segment is a form the V100 never
    captured -- its segment table is full (len(segs) >= ARG_MAX_REQS, no place for the scratch), and running it would be a LATE CAPTURE. Refused by name."""
    for b in blocks:
        segs = b.segs
        if width is not None and int(b.rows) < int(width) and not any(int(s.req) < 0 for s in segs):
            return (f"block {b.seq}: {int(b.rows)} rows < the width {int(width)} and not padded (segment table {len(segs)}/{ARG_MAX_REQS}: no place for the scratch "
                    "segment) -- a new stage form would be a LATE CAPTURE")
        scratch = [i for i, s in enumerate(segs) if int(s.req) < 0]
        if len(scratch) > 1:
            return f"block {b.seq}: {len(scratch)} scratch segments (at most one padding segment)"
        if scratch and scratch[0] != len(segs) - 1:
            return f"block {b.seq}: the scratch segment is not last (the real rows must stay the prefix)"
        if sum(int(s.length) for s in segs) != int(b.rows):
            return f"block {b.seq}: segments cover {sum(int(s.length) for s in segs)} rows, the block has {b.rows}"
        try:
            batch_spec(b, lambda o: 0, lambda o, p, n: list(range(int(n))))
        except Exception as exc:  # noqa: BLE001 -- a named refusal, never a crash after GO
            return f"block {b.seq}: batch_spec dry-run failed ({type(exc).__name__}: {str(exc)[:80]})"
    return None


class StageMeta:
    """The stage's static per-micro-batch buffers (fixed addresses, sized for ``width`` rows and ``max_reqs`` requests)."""

    def __init__(self, width: int, max_reqs: int, *, device: Any = "cpu", loc_dtype: torch.dtype = torch.int64,
                 scratch_slot: int = -1, scratch_loc: int = 0):
        W, R = int(width), int(max_reqs)
        self.width, self.max_reqs, self.device = W, R, device
        z = lambda n, dt=torch.int64: torch.zeros(n, dtype=dt, device=device)   # noqa: E731
        self.positions, self.out_cache_loc, self.input_ids = z(W), z(W, loc_dtype), z(W)
        self.req_pool_indices, self.seq_lens, self.orig_seq_lens = z(R), z(R), z(R, torch.int32)   # as ScheduleBatch: seq_lens int64
        self.extend_seq_lens, self.extend_prefix_lens, self.extend_start_loc = z(R, torch.int32), z(R, torch.int32), z(R, torch.int32)
        self.scratch_slot, self.scratch_loc = int(scratch_slot), int(scratch_loc)
        self.spec: Optional[StageBatchSpec] = None

    def fill(self, spec: StageBatchSpec, input_ids: Optional[torch.Tensor] = None) -> None:
        n, b = spec.rows, spec.bs
        if n > self.width or b > self.max_reqs:
            raise ValueError(f"micro-batch of {n} rows / {b} requests exceeds the static metadata ({self.width} / {self.max_reqs})")
        cuda = bool(getattr(self.positions, "is_cuda", False))
        if cuda:
            from flliper.srt import formhp_blocking_sync as _bs

            cuda = _bs.pf2b_nosync("fill")

        def put(dst: torch.Tensor, vals: Any) -> None:
            # formhp-pf2b-nosync-1124 (101): from PAGE-LOCKED memory. A non_blocking copy from pageable memory is a cudaMemcpyAsync that the driver
            # runs host-synchronous BEHIND everything queued on the stream -- eight such waits per fill, one fill per layer and micro-batch
            t = torch.as_tensor(vals, dtype=dst.dtype)
            if cuda and t.numel():
                try:
                    t = t.pin_memory()
                except Exception:  # noqa: BLE001 -- no page-locked memory: the copy of before
                    pass
            dst[: len(vals)].copy_(t, non_blocking=True)

        put(self.positions, spec.positions)
        put(self.out_cache_loc, spec.locs)
        put(self.req_pool_indices, spec.req_slots)
        put(self.seq_lens, spec.seq_lens)
        put(self.orig_seq_lens, spec.seq_lens)
        put(self.extend_seq_lens, spec.extend)
        put(self.extend_prefix_lens, spec.prefix)
        put(self.extend_start_loc, spec.start)
        if input_ids is not None:
            self.input_ids[:n].copy_(input_ids.to(self.input_ids.dtype), non_blocking=True)
        self.spec = spec

    def scratch(self, rows: Optional[int] = None) -> StageBatchSpec:
        """A one-request spec on the scratch slot (the graph capture's metadata): its state and token slots are nobody's."""
        n = int(rows or self.width)
        return StageBatchSpec(n, (self.scratch_slot,), (0,), (n,), (0,), tuple(range(n)), tuple(self.scratch_loc + i for i in range(n)))


def rope_offset_for_stage(stage: int) -> int:
    """formhp-pf2b-yarnstage-1129 (403) step 2: the row offset a request of staged-YaRN stage ``stage`` adds to its RoPE positions (yarn_staged: block
    f of the ONE cos/sin cache sits at OFF[f]) -- 0 for stage 1. ValueError by name when this process built no staged rotary or not that stage."""
    st = max(1, int(stage or 1))
    if st == 1:
        return 0
    from flliper.srt.layers.rotary_embedding.yarn_staged import active_geometry, stage_offsets

    geo = active_geometry()
    if geo is None:
        raise ValueError(f"YaRN stage {st}: this process built no staged rotary (yarn_staged.active_geometry is None)")
    if st > int(geo[1]):
        raise ValueError(f"YaRN stage {st}: the staged rotary has {int(geo[1])} stage(s)")
    return int(stage_offsets(int(geo[0]), int(geo[1]))[st])


def stage_of_offsets(offs: Any) -> Tuple[int, int]:
    """(403): (stage, row offset) of ONE episode from the per-request offsets of its batch (``ForwardBatch._rope_staged_offs``; () / None / all zero
    = stage 1 -> (1, 0)). ValueError by name: requests of different stages (the ARM carries one stage for all stage cards), an offset that is no
    stage's block."""
    vals = sorted({int(o) for o in (offs or ())})
    if not vals or vals == [0]:
        return 1, 0
    if len(vals) > 1:
        raise ValueError(f"requests of different YaRN stages in one episode (row offsets {vals}): the stage cards compute ONE stage per episode")
    from flliper.srt.layers.rotary_embedding.yarn_staged import active_geometry, stage_offsets

    geo = active_geometry()
    if geo is None:
        raise ValueError(f"row offset {vals[0]} without a staged rotary in this process")
    table = stage_offsets(int(geo[0]), int(geo[1]))
    for st in range(2, int(geo[1]) + 1):
        if int(table[st]) == vals[0]:
            return st, vals[0]
    raise ValueError(f"row offset {vals[0]} is no stage's block (offsets {table[1:]})")


def forward_batch(meta: StageMeta, *, mrope: bool = False, factory: Any = None, rope_offset: int = 0) -> Any:
    """The EXTEND ForwardBatch of the filled micro-batch, on views of the static buffers (capture_prepare's field set).

    (403) ``rope_offset`` > 0 (a staged-YaRN stage >= 2): the batch carries ``mrope_positions`` = positions + offset, three equal rows -- what
    forward_batch_info builds for a staged text request, and what the QSA backend takes as its RoPE source before ``positions``
    (qwen_sparse_attn_backend: ``mrope_positions if not None else positions``). ``positions`` stays unshifted (the QSA logic's source). 0 = the
    batch of before, field for field."""
    sp = meta.spec
    if sp is None:
        raise RuntimeError("StageMeta.fill first")
    n, b = sp.rows, sp.bs
    pos = meta.positions[:n]
    off = int(rope_offset or 0)
    if off:
        mrope_pos = (pos + off).unsqueeze(0).expand(3, n).contiguous()
    else:
        mrope_pos = pos.unsqueeze(0).expand(3, n).contiguous() if mrope else None
    kw = dict(
        batch_size=b, input_ids=meta.input_ids[:n], req_pool_indices=meta.req_pool_indices[:b], seq_lens=meta.seq_lens[:b],
        orig_seq_lens=meta.orig_seq_lens[:b], seq_lens_cpu=torch.tensor(sp.seq_lens, dtype=torch.int64), out_cache_loc=meta.out_cache_loc[:n],
        seq_lens_sum=int(sum(sp.seq_lens)), extend_num_tokens=n, extend_seq_lens=meta.extend_seq_lens[:b],
        extend_prefix_lens=meta.extend_prefix_lens[:b], extend_start_loc=meta.extend_start_loc[:b], extend_prefix_lens_cpu=list(sp.prefix),
        extend_seq_lens_cpu=list(sp.extend), extend_logprob_start_lens_cpu=list(sp.extend), positions=pos,
        mrope_positions=mrope_pos, num_token_non_padded_cpu=n, return_logprob=False,
        encoder_lens=None, spec_algorithm=None, spec_info=None, lora_ids=None,
    )
    if factory is not None:
        return _host_mirror(factory(**kw), sp)
    from flliper.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode

    return _host_mirror(ForwardBatch(forward_mode=ForwardMode.EXTEND, global_forward_mode=ForwardMode.EXTEND, **kw), sp)


#: formhp-pf2b-nosync2-1124 (113): the attribute a stage's forward batch carries its request slots under, on the HOST (the spec's, the values
#: ``StageMeta.fill`` wrote into ``req_pool_indices``) -- the QSA backend reads it instead of ``req_pool_indices.tolist()``
REQ_SLOTS_HOST = "pf2b_req_slots_host"


def _host_mirror(fb: Any, sp: StageBatchSpec) -> Any:
    try:
        setattr(fb, REQ_SLOTS_HOST, [int(x) for x in sp.req_slots])
    except Exception:  # noqa: BLE001 -- a batch type without free attributes: the device read of before
        pass
    return fb


def note_host_lens(backend: Any, fb: Any) -> bool:
    """formhp-pf2b-nosync2-1124 (113): FLA's chunk tables of THIS stage forward are built from the host's lengths (the existing P-NOSYNC way,
    layers/attention/fla/index.note_host_seq_lens) -- not by three waits for the card per GDN layer. -> True when registered.

    Z1C29 (e8b5a26067), torch's sync debug mode over one 16 384-row pass of the 5090 with every (101) part on: "709 synchronising
    call(s) at 14 site(s) in 6049 ms: 184 x _prepare_chunk_indices (index.py:160) | 184 x _prepare_chunk_indices (index.py:163) | 184 x
    _prepare_chunk_offsets (index.py:174) | 56 x _forward_streamed_prefix_extend (qwen_sparse_attn_backend.py:2931) | ..." -- 552 of the 709
    are ``.tolist()`` of the chunk counts, ``.to(cu_seqlens)`` and ``new_tensor([0])`` of the 23 GDN layers x 8 blocks: the thread waits for the
    card three times per layer and block (the card's utilisation 41 % over the request). The linear-attention backend registers the host
    lengths only for group P (pdflip_p_overlap.p_nosync_on); layer by layer every block brings a new cu_seqlens object, so FLA's tensor cache
    (the last 4 objects) never hits either. Part ``fla`` of formhp_blocking_sync.pf2b_nosync."""
    try:
        from flliper.srt import formhp_blocking_sync as _bs

        if not _bs.pf2b_nosync("fla"):
            return False
        from flliper.srt.layers.attention.fla.index import note_host_seq_lens

        lens = getattr(fb, "extend_seq_lens_cpu", None)
        if lens is None:
            return False
        done = False
        for be in (getattr(backend, "linear_attn_backend", None), backend):
            qsl = getattr(getattr(be, "forward_metadata", None), "query_start_loc", None) if be is not None else None
            if torch.is_tensor(qsl):
                done = bool(note_host_seq_lens(qsl, lens)) or done
        return done
    except Exception:  # noqa: BLE001 -- unregistered: the stock tables (three waits)
        return False


# ---------------------------------------------------------------------------------------------------------------------------------------------
# request / token slots on a runner's pools
# ---------------------------------------------------------------------------------------------------------------------------------------------


def _fake_req(rid: str) -> Any:
    """The attributes HybridReqToTokenPool.alloc / ReqToTokenPool.alloc read and write on a scheduler Req."""
    return types.SimpleNamespace(rid=rid, req_pool_idx=None, mamba_pool_idx=None, mamba_needs_clear=False,
                                 mamba_slot_acquired_this_admission=False, mamba_ping_pong_track_buffer=None, is_chunked=0)


class RunnerSlots:
    """Request ordinal -> (request slot, contiguous token slots of ``max_ctx`` positions) on a runner's pools, allocated on first sight with
    a FRESH GDN state; ``release`` gives everything back. One extra ordinal ``scratch`` is the graph capture's slot."""

    def __init__(self, runner: Any, max_ctx: int, *, scratch_rows: int = 0):
        self.r, self.max_ctx = runner, int(max_ctx)
        # pf2b-prefill-pf2b-1111 part 4c: the padding scratch ordinal (req < 0) needs only one micro-batch width of token slots, never a full
        # max_ctx run (the stage budget holds one request's max_ctx + one width; a second full run would overflow it). 0 = max_ctx (old callers).
        self.scratch_rows = int(scratch_rows) or int(max_ctx)
        self.req: Dict[int, Any] = {}
        self.base: Dict[int, torch.Tensor] = {}
        self.start: Dict[int, Optional[int]] = {}

    def _alloc(self, o: int) -> None:
        pool, alloc = self.r.req_to_token_pool, self.r.token_to_kv_pool_allocator
        fr = _fake_req(f"pf2b-{o}")
        got = pool.alloc([fr])
        if not got:
            raise RuntimeError(f"PF2B-META: no request slot for ordinal {o}")
        row = int(got[0]) if fr.req_pool_idx is None else int(fr.req_pool_idx)
        fr.req_pool_idx = row
        page = int(getattr(alloc, "page_size", 1) or 1)
        n_tok = self.scratch_rows if o < 0 else self.max_ctx
        locs = alloc.alloc(int(math.ceil(n_tok / page) * page))
        if locs is None:
            raise RuntimeError(f"PF2B-META: no {n_tok} free KV token slots for ordinal {o}")
        pool.req_to_token[row, :n_tok] = locs[:n_tok].to(pool.req_to_token.dtype)
        mp = getattr(pool, "mamba_pool", None)
        if mp is not None and hasattr(pool, "get_mamba_indices"):
            idx = pool.get_mamba_indices(torch.tensor([row], dtype=torch.int64, device=pool.req_index_to_mamba_index_mapping.device))
            phys = pool.translate_mamba_indices(idx) if hasattr(pool, "translate_mamba_indices") else idx
            clear = getattr(mp, "clear_slots", None)
            if clear is not None:
                clear(phys)
        self.req[o], self.base[o] = fr, locs
        # formhp-pf2b-layerbound-1121 (32): an allocator that knows the run it handed out (the stage's BumpTokenAllocator: contiguous) answers every block's
        # slots on the host side -- ``loc_of`` read the card once per micro-batch and request (``.tolist()``)
        run = getattr(alloc, "run_of", None)
        self.start[o] = (run(locs) or (None, None))[0] if callable(run) else None

    def req_slot(self, o: int) -> int:
        if o not in self.req:
            self._alloc(o)
        return int(self.req[o].req_pool_idx)

    def loc_of(self, o: int, pos0: int, n: int) -> List[int]:
        if o not in self.base:
            self._alloc(o)
        limit = self.scratch_rows if o < 0 else self.max_ctx
        if pos0 + n > limit:
            raise ValueError(f"ordinal {o}: positions [{pos0}, {pos0 + n}) beyond the {'scratch width' if o < 0 else 'episode context'} {limit}")
        a = self.start.get(o)
        if a is not None:
            return list(range(int(a) + int(pos0), int(a) + int(pos0) + int(n)))
        return self.base[o][pos0: pos0 + n].tolist()

    def release(self) -> None:
        pool, alloc = self.r.req_to_token_pool, self.r.token_to_kv_pool_allocator
        for o, fr in list(self.req.items()):
            try:
                alloc.free(self.base[o])
            finally:
                free = getattr(pool, "free", None)
                if free is not None:
                    try:
                        free(fr)
                    except TypeError:
                        free(int(fr.req_pool_idx))
        self.req.clear()
        self.base.clear()


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the layer range through the model's pipeline-parallel stage path
# ---------------------------------------------------------------------------------------------------------------------------------------------


def find_layer_model(model: Any) -> Any:
    """The module that owns the decoder loop (``layers`` + ``start_layer`` / ``end_layer`` + ``pp_group``)."""
    for _n, m in model.named_modules():
        if hasattr(m, "layers") and hasattr(m, "start_layer") and hasattr(m, "end_layer") and hasattr(m, "pp_group"):
            return m
    raise RuntimeError(f"PF2B-META: no decoder-loop module (layers / start_layer / end_layer / pp_group) in {type(model).__name__}")


def _range_fields(layer_model: Any) -> Tuple[str, str]:
    """The two attribute names the loop's layer range is WRITTEN under. formhp-pf2b-layerbound-1121 (24): the real model exposes ``start_layer`` /
    ``end_layer`` as READ-ONLY properties over ``_start_layer`` / ``_end_layer`` (``Qwen3_5ForCausalLM``, inherited by ``Qwen4ExpModel`` /
    ``Qwen4ExpVLModel``) -- device Z1B48, the first stage pass ever started on a card: "property 'start_layer' of 'Qwen4ExpVLModel' object
    has no setter". A class with plain attributes (the test doubles) is written as before; a read-only property without the private field is named."""
    names = []
    for pub in ("start_layer", "end_layer"):
        d = getattr(type(layer_model), pub, None)
        if isinstance(d, property) and d.fset is None:
            if not hasattr(layer_model, "_" + pub):
                raise RuntimeError(f"PF2B-META: {type(layer_model).__name__}.{pub} is a read-only property without the field _{pub}: the stage range "
                                   f"cannot be set on this model")
            names.append("_" + pub)
        else:
            names.append(pub)
    return names[0], names[1]


@contextlib.contextmanager
def pp_view(layer_model: Any, l0: int, l1: int, *, first: bool, last: bool) -> Iterator[Any]:
    """For the call: the loop runs ``[l0, l1)``, embeds only when ``first``, returns the hyper-connection stream (PPProxyTensors) unless
    ``last``. The module's own PP group is restored afterwards (the stub answers only the role questions the forward asks)."""
    if not (0 <= int(l0) < int(l1) <= len(layer_model.layers)):
        raise ValueError(f"stage range [{l0}, {l1}) outside the model's {len(layer_model.layers)} layers")
    f0, f1 = _range_fields(layer_model)
    saved = (getattr(layer_model, f0), getattr(layer_model, f1), layer_model.pp_group)
    real = saved[2]
    stub = types.SimpleNamespace(is_first_rank=bool(first), is_last_rank=bool(last), world_size=getattr(real, "world_size", 1),
                                 rank_in_group=getattr(real, "rank_in_group", 0), _pf2b_real=real)

    # formhp-pf2b-layerbound-1121 (25): the model decides ONCE, at construction, whether its forward builds the PLE batch (``_stage_has_ple``: a layer with a
    # ``ple`` in the range it was built for). A Form B worker's model spans all layers and holds a placeholder at the PLE layer, so the flag is true there --
    # device Z1B49, the stage pass of the 3080b: "'StageReqPool' object has no attribute 'get_ngram_context'" in ``_prepare_ple_batch``, before
    # any layer ran. For the view the flag is the range's: a stage without a PLE layer builds no PLE batch (and commits none).
    has_ple = getattr(layer_model, "_stage_has_ple", None)
    view_ple = None if has_ple is None else bool(getattr(layer_model, "has_ple", has_ple)) and any(
        getattr(layer_model.layers[i], "ple", None) is not None for i in range(int(l0), int(l1)))

    def put(a: Any, b: Any, g: Any, p: Any) -> None:
        setattr(layer_model, f0, a)
        setattr(layer_model, f1, b)
        layer_model.pp_group = g
        if has_ple is not None:
            layer_model._stage_has_ple = p

    saved = saved + (has_ple,)
    put(int(l0), int(l1), stub, view_ple)
    try:
        if (int(layer_model.start_layer), int(layer_model.end_layer)) != (int(l0), int(l1)):
            # the loop reads the PUBLIC names: a model whose properties read something else would silently run its own range
            raise RuntimeError(f"PF2B-META: the stage range [{l0}, {l1}) did not take on {type(layer_model).__name__} (it reads "
                               f"[{layer_model.start_layer}, {layer_model.end_layer}))")
        yield layer_model
    finally:
        put(*saved)


def run_stage(runner: Any, meta: StageMeta, l0: int, l1: int, x: Optional[torch.Tensor], *, first: bool, last: bool,
              layer_model: Any = None, mrope: bool = False, times: Optional[Dict[str, float]] = None, sync: Any = None,
              rope_offset: int = 0) -> Any:
    """One micro-batch through ``[l0, l1)`` on the runner's card: the filled static metadata -> ForwardBatch -> the backend's metadata ->
    the stage range. ``x`` = the incoming hyper-connection stream (None for the first stage, which embeds ``meta.input_ids``). Returns the
    outgoing stream (non-last) or the model's last-stage output."""
    from flliper.srt.model_executor.forward_context import ForwardContext, forward_context
    from flliper.srt.model_executor.forward_batch_info import PPProxyTensors

    # formhp-pf2b-stagetime-1122 (39): ``times`` (one timed block per segment and episode) takes the wall ms of the three parts AROUND the layers --
    # Z1B58: the 9 layers' steps were 217 / 234 ms of a block's 11 587 / 8112 ms, the rest lay out here
    t_last = [time.perf_counter()]

    def tick(name: str) -> None:
        if times is not None:
            if sync is not None:
                sync()
            now = time.perf_counter()
            times[name] = times.get(name, 0.0) + (now - t_last[0]) * 1e3
            t_last[0] = now

    lm = layer_model if layer_model is not None else find_layer_model(runner.model)
    off = int(rope_offset or 0)
    fb = forward_batch(meta, mrope=mrope, rope_offset=off) if off else forward_batch(meta, mrope=mrope)    # stage 1: the call of before
    # (403) a staged-YaRN stage >= 2: the layers' rotary reads the stage block's rows (qwen4_exp.forward hands ``mrope_positions[0]`` on the
    # normal path); stage 1 passes ``fb.positions`` as before
    rope_pos = fb.mrope_positions[0] if off else fb.positions
    tick("batch")
    backend = runner.attn_backend
    with torch.no_grad(), forward_context(ForwardContext(attn_backend=backend)), pp_view(lm, l0, l1, first=first, last=last):
        backend.init_forward_metadata(fb)
        note_host_lens(backend, fb)          # (113) the GDN chunk tables from the host's lengths
        tick("attn_metadata")
        proxy = None if first else PPProxyTensors({"hidden_states": x})
        out = lm.forward(fb.input_ids, rope_pos, fb, None, pp_proxy_tensors=proxy)
        tick("model_forward")
    if not last:
        t = getattr(out, "tensors", None)
        return t["hidden_states"] if t is not None else out["hidden_states"]
    return out


# ---------------------------------------------------------------------------------------------------------------------------------------------
# formhp-pf2b-layerbound-1121 (33): the FINITE PROBE -- where a stage's values stop being finite (first micro-batch of an episode, a few host reads)
# ---------------------------------------------------------------------------------------------------------------------------------------------

FINITE_ENV = "FLLIPER_FORMHP_PF2B_FINITE_PROBE"
#: the steps of one decoder layer's forward (models/qwen4_exp.py), in call order; a name a layer does not have is skipped
LAYER_STEPS = ("_prepare_qwen4_exp_attn", "linear_attn", "self_attention", "_prepare_qwen4_exp_mlp", "_run_qwen4_exp_mlp",
               "_postprocess_qwen4_exp_layer")


def finite_probe_on() -> bool:
    import os

    return str(os.environ.get(FINITE_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def finite(obj: Any, _depth: int = 0) -> Optional[bool]:
    """Are all floating values in ``obj`` finite? A tensor, a tuple / list of them, or an object carrying tensors (one level); None = no floating
    tensor in it. One host read per tensor -- the probe's cost, paid on the first micro-batch only."""
    if torch.is_tensor(obj):
        if not obj.is_floating_point() or obj.numel() == 0:
            return None
        try:
            return bool(torch.isfinite(obj).all())
        except Exception:  # noqa: BLE001 -- a dtype isfinite does not take (fp8 cells): not judged
            return None
    out: Optional[bool] = None
    items: Sequence[Any] = ()
    if isinstance(obj, (tuple, list)):
        items = obj
    elif isinstance(obj, dict):
        items = list(obj.values())
    elif _depth < 2 and hasattr(obj, "__dict__") and not isinstance(obj, torch.nn.Module):
        items = [v for v in vars(obj).values()]
    for it in items:
        f = finite(it, _depth + 1)
        if f is False:
            return False
        if f is True:
            out = True
    return out


def _word(f: Optional[bool]) -> str:
    return "-" if f is None else ("ok" if f else "BAD")


def bad_rows(x: Any) -> str:
    """'ok' or 'BAD(<rows with a non-finite value>/<rows>)' of a [rows, ...] tensor."""
    if not torch.is_tensor(x) or not x.is_floating_point() or x.numel() == 0:
        return "-"
    bad = int((~torch.isfinite(x.reshape(x.shape[0], -1))).any(dim=1).sum())
    return "ok" if bad == 0 else f"BAD({bad}/{int(x.shape[0])})"


def bad_tensors(named: Any, limit: int = 6) -> Tuple[int, List[str]]:
    """(tensors judged, names of the non-finite ones, at most ``limit``) over (name, tensor) pairs."""
    n, bad = 0, []
    for name, t in named:
        f = finite(t)
        if f is None:
            continue
        n += 1
        if f is False and len(bad) < int(limit):
            bad.append(str(name))
    return n, bad


@contextlib.contextmanager
def layer_trace(layer: Any, steps: Sequence[str] = LAYER_STEPS, note: Any = None) -> Iterator[List[Tuple[str, Optional[bool], Optional[bool]]]]:
    """For the block: every step of ``layer``'s forward notes (name, arguments finite, result finite) in call order -- the first 'in=ok out=BAD' is
    the step that makes the values non-finite, an 'in=BAD' at the first step says they arrived so. Methods are shadowed on the INSTANCE, a
    submodule gets a forward hook; everything is taken away again, also when the forward raises."""
    trace: List[Tuple[str, Optional[bool], Optional[bool]]] = []
    undo: List[Any] = []

    def _note(name: str, r: Any) -> None:      # (265) the number probe reads a step's result here; an instrument, never raises
        if note is not None:
            try:
                note(name, r)
            except Exception:  # noqa: BLE001
                pass

    def wrap(name: str, fn: Any) -> Any:
        def call(*a: Any, **k: Any) -> Any:
            fin_in = finite([a, [v for v in k.values() if torch.is_tensor(v)]])
            r = fn(*a, **k)
            trace.append((name, fin_in, finite(r)))
            _note(name, r)
            return r
        return call

    def hook(name: str) -> Any:
        def h(_m: Any, a: Any, r: Any) -> None:
            trace.append((name, finite(a), finite(r)))
            _note(name, r)
        return h

    try:
        for name in steps:
            cur = layer
            for part_ in str(name).split("."):          # (266) a dotted name is a submodule of the layer
                cur = getattr(cur, part_, None)
                if cur is None:
                    break
            if cur is None or ("." in str(name) and not isinstance(cur, torch.nn.Module)):
                continue
            if isinstance(cur, torch.nn.Module):
                h = cur.register_forward_hook(hook(name))
                undo.append(h.remove)
            elif callable(cur):
                object.__setattr__(layer, name, wrap(name, cur))
                undo.append(lambda name=name: layer.__dict__.pop(name, None))
        yield trace
    finally:
        for u in reversed(undo):
            try:
                u()
            except Exception:  # noqa: BLE001
                pass


# ---------------------------------------------------------------------------------------------------------------------------------------------
# formhp-pf2b-fprint-1126 (265): the NUMBER PROBE -- what a stage card computed, as a few numbers a row, comparable between two cards
# ---------------------------------------------------------------------------------------------------------------------------------------------
#: Why: Z1D57 / Z1D58 (26.11.), werkzeug/pf2b_nadelkette.py, 72k tokens with 96 marker lines asked from the cache: today's path 0 of 96 wrong, PF2b on
#: 5090 + both 3080 0, with v100a (layers 36-38) in the chain 17-76 (the same markers 12-15 and 17 wrong in EVERY episode of one fixed prompt), with
#: both V100 71-92. A V100 stage computes its layers with its own kernels (formhp_pf2b_compute_1cat) and was only ever checked against itself with
#: random weights; reading the source for the difference gave a wrong answer once ((264), taken back). This is the measure instead: for the first
#: block of a pass and for the blocks on an ABSOLUTE grid (``pos0 // rows`` a multiple of FPRINT_EVERY: the same rows on every chain, wherever
#: the episode began), a stage logs a SKETCH of single rows -- FPRINT_K fixed random projections (the same seeded
#: matrix on every card, computed on the host in fp32) and the row's rms -- of its input, of what each step of its first layer gives, and of its
#: output. Two cards that compute the same layer on the same prompt (the cache flushed in between) must log the same numbers up to rounding;
#: ``fprint_rel`` of two sketches estimates the relative difference of the rows (JL: +-20 % of the value at K = 12). One host read of a few
#: rows a probed block. FLLIPER_FORMHP_PF2B_FPRINT (default on; 0 = off).
FPRINT_ENV = "FLLIPER_FORMHP_PF2B_FPRINT"
FPRINT_K = 12
FPRINT_EVERY = 16
FPRINT_SEED = 1126000
#: a longer row is sketched over its first FPRINT_DIM_MAX values (the V100's probe buffer is that wide: in_proj's [q | k | v | z] row has 16 384)
FPRINT_DIM_MAX = 10240
_FP_PROJ: Dict[int, torch.Tensor] = {}


def fprint_on() -> bool:
    import os

    return str(os.environ.get(FPRINT_ENV, "1") or "1").strip().lower() not in ("0", "off", "false", "no")


def fprint_due(seq: Any, pos0: Any = -1, rows: Any = 0) -> bool:
    """The first block of a pass, and every block whose first row lies on the absolute grid (``pos0 // rows % FPRINT_EVERY == 0``)."""
    try:
        if not fprint_on():
            return False
        return int(seq) == 0 or (int(rows) > 0 and int(pos0) >= 0 and (int(pos0) // int(rows)) % FPRINT_EVERY == 0)
    except (TypeError, ValueError):
        return False


def fprint_proj(dim: int) -> torch.Tensor:
    """The projection of a row of ``dim`` values: [FPRINT_K, dim] fp32 on the host, the same on every card (seeded by the dim)."""
    t = _FP_PROJ.get(int(dim))
    if t is None:
        g = torch.Generator().manual_seed(FPRINT_SEED + int(dim))
        t = _FP_PROJ[int(dim)] = torch.randn(FPRINT_K, int(dim), generator=g, dtype=torch.float32)
    return t


def fprint_row(row: Any) -> List[float]:
    """FPRINT_K projections of ONE row (any device / float dtype; read to the host here) and its rms -> FPRINT_K + 1 numbers."""
    v = row.detach().reshape(-1)[:FPRINT_DIM_MAX].to(device="cpu", dtype=torch.float32)
    n = int(v.numel())
    s = (fprint_proj(n) @ v) / float(n) ** 0.5
    return [float(x) for x in s] + [float(v.pow(2).mean().sqrt())]


def fprint_first(obj: Any) -> Optional[torch.Tensor]:
    """The first floating tensor with rows in ``obj`` (a tensor, a tuple / list of results) as [rows, -1]; None = none."""
    if torch.is_tensor(obj):
        return obj.reshape(obj.shape[0], -1) if (obj.is_floating_point() and obj.dim() >= 2 and obj.shape[0] > 0) else None
    if isinstance(obj, (tuple, list)):
        for it in obj:
            t = fprint_first(it)
            if t is not None:
                return t
    return None


def fprint_word(name: str, vals: Sequence[float]) -> str:
    return f"{name}=" + ",".join(f"{float(v):.5g}" for v in vals)


def fprint_parse(text: str) -> Dict[str, List[float]]:
    """The ``name=v,v,...`` words of an FPRINT line -> {name: values}."""
    out: Dict[str, List[float]] = {}
    for w in str(text).split():
        if "=" not in w:
            continue
        k, _, v = w.partition("=")
        try:
            vals = [float(x) for x in v.split(",")]
        except ValueError:
            continue
        if len(vals) == FPRINT_K + 1:
            out[k] = vals
    return out


def fprint_rel(a: Sequence[float], b: Sequence[float]) -> float:
    """The relative difference of two rows as their sketches say it: |a - b| / |b| over the FPRINT_K projections (the rms is not in it)."""
    import math

    da = math.sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(a[:FPRINT_K], b[:FPRINT_K])))
    nb = math.sqrt(sum(float(y) ** 2 for y in b[:FPRINT_K]))
    return da / nb if nb > 0.0 else float("inf")


#: a decoder layer's steps as the number probe names them (the V100 stage logs the same names); a dotted name is a submodule of the layer
#: (formhp-pf2b-fprint2-1126 (266): inside the GDN block and the MoE -- the in_proj rows [q | k | v | z] and [b | a], the gated norm's output,
#: the router's logits)
FPRINT_STEP_NAMES = {"_prepare_qwen4_exp_attn": "attn_in", "linear_attn": "attn_out", "self_attention": "attn_out",
                     "_prepare_qwen4_exp_mlp": "mlp_in", "_run_qwen4_exp_mlp": "mlp_out",
                     "linear_attn.in_proj_qkvz": "qkvz", "linear_attn.in_proj_ba": "ba", "linear_attn.norm": "normed", "mlp.gate": "logits"}
FPRINT_STEPS = LAYER_STEPS + ("linear_attn.in_proj_qkvz", "linear_attn.in_proj_ba", "linear_attn.norm", "mlp.gate")


def stage_times_on() -> bool:
    """FLLIPER_FORMHP_PF2B_STAGE_TIMES (default 1): one block per stage card and episode is timed step by step (:func:`layer_times`)."""
    import os

    return str(os.environ.get("FLLIPER_FORMHP_PF2B_STAGE_TIMES", "1") or "1").strip().lower() not in ("0", "off", "false", "no")


@contextlib.contextmanager
def layer_times(layers: Sequence[Any], steps: Sequence[str] = LAYER_STEPS, sync: Any = None) -> Iterator[Dict[str, Any]]:
    """formhp-pf2b-stagetime-1122: the wall ms of every step of every layer in ``layers`` for the block inside -- ``sync`` (the card's synchronize) closes each
    step, so the ms are the step's own and not its successor's. Z1B55 / Z1B57: a 3080 stage of 9 layers needs 8.7-8.9 s for ONE block of 2048 tokens
    (compute_ms 26 099 / 3, eager=3 graphs=0) with all its experts resident in pool rows -- ~1 s a layer, and no line says which step takes it.
    Yields ``{"steps": {name: ms}, "layers": [ms per layer], "calls": {name: n}}``; the methods are shadowed on the instance, a submodule gets a pre- and a
    post-hook, everything is taken away again, also when the forward raises. An instrument for ONE block: the syncs make that block slower."""
    out: Dict[str, Any] = {"steps": {}, "layers": [0.0] * len(layers), "calls": {}, "whole": [0.0] * len(layers), "run": {}}
    undo: List[Any] = []

    def note(name: str, li: int, t0: float) -> None:
        if sync is not None:
            sync()
        dt = (time.perf_counter() - t0) * 1e3
        out["steps"][name] = out["steps"].get(name, 0.0) + dt
        out["calls"][name] = out["calls"].get(name, 0) + 1
        out["layers"][li] += dt

    def wrap(name: str, fn: Any, li: int) -> Any:
        def call(*a: Any, **k: Any) -> Any:
            t0 = time.perf_counter()
            r = fn(*a, **k)
            note(name, li, t0)
            return r
        return call

    def whole(li: int, t0: float) -> None:
        if sync is not None:
            sync()
        out["whole"][li] += (time.perf_counter() - t0) * 1e3

    try:
        for li, layer in enumerate(layers):
            if isinstance(layer, torch.nn.Module):      # (39) the layer's WHOLE forward: whole minus its steps = what the layer does between them
                wbox: List[float] = [0.0]
                w0 = layer.register_forward_pre_hook(lambda _m, _a, wbox=wbox: wbox.__setitem__(0, time.perf_counter()))
                w1 = layer.register_forward_hook(lambda _m, _a, _r, li=li, wbox=wbox: whole(li, wbox[0]))
                undo += [w0.remove, w1.remove]
            for name in steps:
                cur = getattr(layer, name, None)
                if cur is None:
                    continue
                if isinstance(cur, torch.nn.Module):
                    box: List[float] = [0.0]
                    h0 = cur.register_forward_pre_hook(lambda _m, _a, box=box: box.__setitem__(0, time.perf_counter()))
                    h1 = cur.register_forward_hook(lambda _m, _a, _r, name=name, li=li, box=box: note(name, li, box[0]))
                    undo += [h0.remove, h1.remove]
                elif callable(cur):
                    object.__setattr__(layer, name, wrap(name, cur, li))
                    undo.append(lambda layer=layer, name=name: layer.__dict__.pop(name, None))
        yield out
    finally:
        for u in reversed(undo):
            try:
                u()
            except Exception:  # noqa: BLE001
                pass


def times_words(t: Dict[str, Any]) -> str:
    """``step:ms/calls`` in the layer's own order, then the ms of each layer."""
    st = " ".join(f"{n.strip('_').replace('qwen4_exp_', '')}:{t['steps'][n]:.1f}/{t['calls'][n]}" for n in LAYER_STEPS if n in t["steps"]) or "-"
    run = t.get("run") or {}
    around = " ".join(f"{k}_ms={float(run[k]):.1f}" for k in ("input_wait", "batch", "attn_metadata", "model_forward") if k in run)
    wh = t.get("whole") or []
    whole_s = f" whole_layer_ms=[{','.join(f'{v:.0f}' for v in wh)}] layers_ms={sum(wh):.1f}" if any(wh) else ""
    return (f"{around + ' ' if around else ''}steps(ms/calls) {st} per_layer_ms=[{','.join(f'{v:.0f}' for v in t['layers'])}] "
            f"stepped_ms={sum(t['steps'].values()):.1f}{whole_s}")


def trace_words(trace: Sequence[Tuple[str, Optional[bool], Optional[bool]]]) -> str:
    return " ".join(f"{n.strip('_').replace('qwen4_exp_', '')}:{_word(i)}>{_word(o)}" for n, i, o in trace) or "-"


def meta_line(meta: StageMeta, *, card: str, l0: int, l1: int) -> str:
    sp = meta.spec
    return (f"PF2B-META card={card} layers=[{l0},{l1}) width={meta.width} max_reqs={meta.max_reqs} "
            f"last_rows={sp.rows if sp else 0} last_bs={sp.bs if sp else 0}")
