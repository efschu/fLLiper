"""formhp-pf2b-runner-1108 S1k: STAGE POOLS IN HOST GEOMETRY on a Form B worker -- ADAPTED from pdflip/p_layer_split_runtime.RankSplitRuntime
.bind_pools (memory: erst Fertiges nutzen).

TAKEN AS IS from the P layout:
* the routing hooks that already sit in the pool classes: ``HybridLinearKVPool._p_layer_split_kv`` (get/set K/V of a routed layer go to the shim
  pool at its dense index -- mem_cache/memory_pool.py) and ``HybridReqToTokenPool._p_layer_split_state`` (``mamba2_layer_cache``) -- the
  worker's OWN attention / GDN backend then reads and writes the stage buffers, no second backend;
* the shim recipe: ``copy.copy`` of the pool object + its own per-layer buffers + ``start_layer = 0``, ``layer_num = n``,
  ``_local_slot_of = None``, ``layer_transfer_counter = None``; the state mirror's dataclass rebuild (``_mirror_state``);
* the write-back: ``p_layer_split.writeback_payload`` / ``apply_writeback`` (K/V rows at each side's own slots, the GDN state per request).

ADAPTED (the gap the P layout did not have -- a 27B PP rank has full heads, a Form B worker has 0):
* the buffers get the HOST's geometry (``HostGeometry``: KV heads / head dim / store dtype of the rank that owns all heads, the indexer's
  heads / dim / ratio / ring, the GDN state shapes per request) instead of ``zeros_like`` of the worker's own (0-head) buffers;
* the slot space is the episode's (requests x context), not the pool's;
* ``alloc(shape, dtype)`` is injectable: the episode's VRAM comes from the household (S5b-P stage pool over the freed tails), never booked here.

NEW (no P counterpart): the QSA indexer buffers (compressed keys, key-state ring, rope positions) routed through ``QSATokenToKVPool
._p_layer_split_qsa`` (added beside the other two hooks, None by default) and their write-back keys.
"""

from __future__ import annotations

import copy
import dataclasses
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import torch

from flliper.srt.pdflip import p_layer_split as PLS

#: write-back keys of the QSA indexer (beside p_layer_split's WB_K / WB_V / WB_SSM)
WB_QK = "pf2b_qsa_ck:"
WB_QS = "pf2b_qsa_ks:"


@dataclasses.dataclass(frozen=True)
class HostGeometry:
    """The shapes the HOST's pools have for one layer (taken from the host's role in the role plan: it owns all heads)."""

    kv_row: Tuple[int, ...]                 # K (and V) shape per token slot, e.g. (kv_heads, head_dim) or the int8 row (1, row_bytes)
    kv_dtype: torch.dtype
    v_row: Optional[Tuple[int, ...]] = None
    qsa_ck_row: Optional[Tuple[int, ...]] = None     # compressed key per compressed slot (index kv_heads, index head_dim)
    qsa_ck_dtype: torch.dtype = torch.bfloat16
    qsa_ratio: int = 4
    qsa_ks_rows_per_req: int = 0                       # key-state ring rows per request slot
    qsa_ks_row: Optional[Tuple[int, ...]] = None
    state_fields: Tuple[Tuple[str, Tuple[int, ...], torch.dtype], ...] = ()   # GDN: (field, shape per request, dtype)


def _default_alloc(device: Any) -> Callable[[Tuple[int, ...], torch.dtype], torch.Tensor]:
    return lambda shape, dtype: torch.zeros(shape, dtype=dtype, device=device)


#: (29) "the pool had no such attribute" (told apart from an attribute that was None)
_ABSENT = object()


class StagePools:
    """The stage layers' pools of ONE episode on a worker: ``bind`` installs them in the worker's pools (the P-layout hooks), ``unbind``
    removes the routes (the buffers go with the episode)."""

    def __init__(self, attn_layers: Sequence[int], gdn_layers: Sequence[int], geo: HostGeometry, *, tokens: int, requests: int,
                 device: Any = "cpu", alloc: Optional[Callable[[Tuple[int, ...], torch.dtype], torch.Tensor]] = None,
                 track: bool = False):
        self.attn, self.gdn = [int(x) for x in attn_layers], [int(x) for x in gdn_layers]
        self.geo, self.tokens, self.requests, self.device = geo, int(tokens), int(requests), device
        # extra_buffer (REAL_RUNNER step 5): one TRACK slot per request behind the scratch slot -- the stage's GDN backend snapshots the
        # aligned track position into it (the host's own mechanism, StageTrack below), writeback_track carries it to the host's track slot
        self.track = bool(track)
        self.alloc = alloc or _default_alloc(device)
        self.kv_dense = {l: j for j, l in enumerate(self.attn)}
        self.state_dense = {l: j for j, l in enumerate(self.gdn)}
        self._kv_pool = self._req_pool = None
        self._rope_home = None
        self._kvi8_home = None
        self.kv_shim = self.state_shim = self.qsa_shim = None

    # -- the shims ----------------------------------------------------------------------------------------------------------------------------
    def _kv(self, kv_pool: Any) -> Any:
        fk = kv_pool.full_kv_pool
        shim = copy.copy(fk)                                  # P recipe: same class / methods, own buffers, dense layer index
        g, n = self.geo, len(self.attn)
        shim.k_buffer = [self.alloc((self.tokens,) + tuple(g.kv_row), g.kv_dtype) for _ in range(n)]
        shim.v_buffer = [self.alloc((self.tokens,) + tuple(g.v_row or g.kv_row), g.kv_dtype) for _ in range(n)]
        shim.start_layer = 0
        shim.layer_num = n
        shim._local_slot_of = None
        shim.layer_transfer_counter = None
        if hasattr(shim, "head_num") and len(g.kv_row) >= 2:
            shim.head_num = int(g.kv_row[0])
        return shim

    def _qsa(self) -> Any:
        g, n = self.geo, len(self.attn)
        q = type("StageQsaBuffers", (), {})()
        q.qsa_compressed_k_buffer_pool = [self.alloc((-(-self.tokens // g.qsa_ratio),) + tuple(g.qsa_ck_row), g.qsa_ck_dtype) for _ in range(n)]
        # formhp-pf2b-layerbound-1121 (28): the pending ring -- ONE row count for the raw keys and their RoPE coordinates. The indexer's fused prep
        # (qsa_index_q_prep, qsa_indexer.cuh:394-395) takes both as [state_slots, ...] and refuses two sizes; the coordinates were [tokens, 3] here.
        # A ring slot is ``request row x depth + position % depth`` and the stage's request rows are StageReqPool's (requests + 2: the padding row 0
        # and the scratch request), so the ring has (requests + 2) x depth rows -- with ``requests`` x depth the last two rows' keys had no slot.
        slots = self.ring_slots
        q.qsa_key_state_buffer_pool = [self.alloc((slots,) + tuple(g.qsa_ks_row or g.qsa_ck_row), g.qsa_ck_dtype) for _ in range(n)]
        q.qsa_rope_position_buffer = self.alloc((slots, 3), torch.int64)
        return q

    @property
    def ring_slots(self) -> int:
        """Rows of the stage's QSA pending ring (raw index keys + their RoPE coordinates): every request row of the stage's request pool x the ring depth."""
        return (max(1, self.requests) + 2) * max(1, int(self.geo.qsa_ks_rows_per_req))

    def _state(self, req_pool: Any) -> Any:
        mp = getattr(req_pool, "mamba_pool", None)
        if mp is None or getattr(mp, "mamba_cache", None) is None:
            raise RuntimeError("PF2B-POOLS: the worker has no mamba pool to template the GDN state (the stage's state pool needs the host's "
                               "MambaPool class; construct it through the kv-cache mixin's mamba path with the host's cache params)")
        shim = copy.copy(mp)
        st = mp.mamba_cache
        n, R = len(self.gdn), self.state_slots              # requests + the scratch slot (graph capture) [+ one track slot per request]
        shapes = {f: (shape, dt) for f, shape, dt in self.geo.state_fields}
        kw = {}
        for f in dataclasses.fields(st):
            v = getattr(st, f.name)
            if v is None:
                kw[f.name] = None
                continue
            shp, dt = shapes.get(f.name, (None, None))
            if isinstance(v, (list, tuple)):
                kw[f.name] = [self.alloc((n, R) + tuple(shp or t.shape[2:]), dt or t.dtype) for t in v]
            else:
                kw[f.name] = self.alloc((n, R) + tuple(shp or v.shape[2:]), dt or v.dtype)
        shim.mamba_cache = type(st)(**kw)
        return shim

    # -- state slots: [0, requests) the episode's requests by ordinal, ``requests`` the scratch slot, then (track) one track slot per request
    @property
    def scratch_slot(self) -> int:
        return max(1, self.requests)

    @property
    def state_slots(self) -> int:
        return max(1, self.requests) + 1 + (max(1, self.requests) if self.track else 0)

    def track_slot(self, ordinal: int) -> int:
        if not self.track:
            raise RuntimeError("PF2B-POOLS: no track slots (StagePools(track=False)) -- extra_buffer needs track=True")
        if not 0 <= int(ordinal) < max(1, self.requests):
            raise ValueError(f"PF2B-POOLS: ordinal {ordinal} outside the episode's {self.requests} request(s)")
        return max(1, self.requests) + 1 + int(ordinal)

    def writeback_track(self, ordinals: Sequence[int]) -> Dict[str, object]:
        """The TRACK snapshots of ``ordinals`` (their stage track slots) in write-back form: the host applies them with
        ``apply_home(payload, [], gdn, ..., state_idx=<the host's track slots of the same requests>, gdn_wb=True)``."""
        idx = torch.as_tensor([self.track_slot(o) for o in ordinals], dtype=torch.int64, device=self._state_device())
        return PLS.writeback_payload([], self.gdn, self.kv_of, self.state_of, None, idx, True)

    def _state_device(self) -> Any:
        if self.state_shim is not None:
            ts = _tensors(self.state_shim.mamba_cache)
            if ts:
                return ts[0].device
        return self.device

    # -- bind / unbind (events: the episode's enter / leave) ------------------------------------------------------------------------------
    def bind(self, kv_pool: Any, req_pool: Any) -> Dict[str, int]:
        name = type(kv_pool).__name__ + "/" + type(getattr(kv_pool, "full_kv_pool", None)).__name__
        if "Unified" in name or "PageMajor" in name or not hasattr(kv_pool, "full_attention_layer_id_mapping"):
            raise RuntimeError(f"PF2B-POOLS: REFUSED -- the stage pools route through the static HybridLinearKVPool, not {name} "
                               "(the same rule as p_layer_split.bind_pools)")
        if self.gdn and extra_buffer_on(req_pool) and not self.track:
            # p_layer_split.bind_pools refuses here outright; the stage carries the track slots instead (StagePools(track=True))
            raise RuntimeError("PF2B-POOLS: REFUSED -- mamba extra_buffer keeps per-request track snapshots (the radix cache's GDN states); "
                               "a stage with GDN layers must be built with track=True (writeback_track carries them to the host)")
        self._kv_pool, self._req_pool = kv_pool, req_pool
        out = {"kv_bytes": 0, "qsa_bytes": 0, "state_bytes": 0}
        if self.attn:
            self.kv_shim = self._kv(kv_pool)
            kv_pool._p_layer_split_kv = (self.kv_shim, dict(self.kv_dense))
            # formhp-pf2b-layerbound-1121 (29): device Z1B53, the 3080b's first QSA layer: "sparse rows kernel: unsupported KV dtype torch.uint8".
            # The stage's K/V shim holds the HOST's cells (int8_g64, packed uint8 rows) and carries their geometry; the attention backend asks the POOL for
            # it (formhp_kvint8.pool_geometry: ``pool.kv_int8_geometry``, then its full pool's) -- and found the worker's own plain pool: no geometry, so
            # the 16-bit rows kernel was given the packed rows. For the episode the pool answers with the stage's geometry (a Form B worker computes no
            # attention of its own beside the stage); unbind takes it away again.
            g8 = getattr(self.kv_shim, "kv_int8_geometry", None)
            if g8 is not None:
                self._kvi8_home = (kv_pool.__dict__.get("kv_int8_geometry", _ABSENT),)
                kv_pool.kv_int8_geometry = g8
            out["kv_bytes"] = sum(t.numel() * t.element_size() for t in self.kv_shim.k_buffer + self.kv_shim.v_buffer)
            if self.geo.qsa_ck_row is not None and hasattr(kv_pool, "get_qsa_compressed_k_buffer"):
                self.qsa_shim = self._qsa()
                kv_pool._p_layer_split_qsa = (self.qsa_shim, dict(self.kv_dense))
                q = self.qsa_shim
                # (28) device Z1B52, the 3080b's first QSA layer: "Tensor match failed for Tensor<108, 3> ... qsa_indexer.cuh:395". The indexer reads
                # ``pool.qsa_rope_position_buffer`` DIRECTLY (qsa_indexer.py, six places; the fused prep among them) -- not through the routed accessors --
                # and so took the WORKER's own ring coordinates (108 rows) beside the stage's routed key ring. The coordinates are layer-independent and a
                # Form B worker runs no indexer of its own: for the episode the attribute IS the stage's buffer; unbind puts the worker's back.
                if hasattr(kv_pool, "qsa_rope_position_buffer"):
                    self._rope_home = (kv_pool.qsa_rope_position_buffer,)
                    kv_pool.qsa_rope_position_buffer = q.qsa_rope_position_buffer
                out["qsa_bytes"] = sum(t.numel() * t.element_size() for t in q.qsa_compressed_k_buffer_pool + q.qsa_key_state_buffer_pool) \
                    + q.qsa_rope_position_buffer.numel() * 8
        if self.gdn:
            self.state_shim = self._state(req_pool)
            req_pool._p_layer_split_state = (self.state_shim, dict(self.state_dense))
            out["state_bytes"] = sum(t.numel() * t.element_size() for t in _tensors(self.state_shim.mamba_cache))
        return out

    def unbind(self) -> None:
        if self._kv_pool is not None:
            self._kv_pool._p_layer_split_kv = None
            if hasattr(self._kv_pool, "_p_layer_split_qsa"):
                self._kv_pool._p_layer_split_qsa = None
            home, self._rope_home = getattr(self, "_rope_home", None), None
            if home is not None:
                self._kv_pool.qsa_rope_position_buffer = home[0]      # (28) the worker's own ring coordinates
            home, self._kvi8_home = getattr(self, "_kvi8_home", None), None
            if home is not None:                                       # (29) the pool's own answer about its K/V cells
                if home[0] is _ABSENT:
                    self._kv_pool.__dict__.pop("kv_int8_geometry", None)
                else:
                    self._kv_pool.kv_int8_geometry = home[0]
        if self._req_pool is not None:
            self._req_pool._p_layer_split_state = None
        self.kv_shim = self.state_shim = self.qsa_shim = None

    # -- accessors in p_layer_split's form (its write-back functions take them) ------------------------------------------------------------
    def kv_of(self, l: int):
        j = self.kv_dense[int(l)]
        return self.kv_shim.k_buffer[j], self.kv_shim.v_buffer[j]

    def state_of(self, l: int):
        st = self.state_shim.mamba_cache
        j = self.state_dense[int(l)]
        return tuple(t[j] for t in _tensors(st))

    def writeback(self, out_cache_loc: torch.Tensor, state_idx: torch.Tensor, *, gdn: bool, ck_loc: Optional[torch.Tensor] = None,
                  ks_loc: Optional[torch.Tensor] = None) -> Dict[str, object]:
        """KV_OUT / STATE_OUT payload: p_layer_split.writeback_payload (K/V rows + GDN state, unchanged) + the QSA indexer rows."""
        out = PLS.writeback_payload(self.attn, self.gdn, self.kv_of, self.state_of, out_cache_loc, state_idx, gdn)
        if self.qsa_shim is not None:
            for l, j in self.kv_dense.items():
                if ck_loc is not None:
                    out[f"{WB_QK}{l}"] = PLS.gather_rows(self.qsa_shim.qsa_compressed_k_buffer_pool[j], ck_loc)
                if ks_loc is not None:
                    out[f"{WB_QS}{l}"] = PLS.gather_rows(self.qsa_shim.qsa_key_state_buffer_pool[j], ks_loc)
        return out


def stage_pool_bytes(n_attn: int, n_gdn: int, geo: HostGeometry, *, tokens: int, requests: int, track: bool = False) -> Dict[str, int]:
    """formhp-pf2b-workdepth-1202 (463): the bytes ``StagePools.bind`` allocates for a stage of ``n_attn`` QSA and ``n_gdn`` GDN layers at ``tokens`` KV
    token rows -- counted by running the pools' OWN buffer constructors (``_kv`` / ``_qsa``) over a COUNTING allocator, the GDN state from
    ``geo.state_fields`` (one piece per field): one rule, no second formula beside ``bind``. -> ``{"kv", "qsa", "state", "total", "largest"}`` in bytes
    (``largest`` = the largest single piece: a K or V buffer of one layer must fit ONE contiguous range of the stage pool, kv_piece_refusal).
    Nothing is allocated. A geometry without the QSA terms counts them 0.

    Why it exists (Z1E88 e0dab1aabb, Kette g25zr38kg, 02.12.): "card=3080a episode=2 ARM refused: ... ARM step pools: OutOfMemoryError:
    CUDA out of memory. Tried to allocate 510.00 MiB" -- a 9-layer stage with three QSA layers at 1 008 556 tokens: six pieces of 510 MiB, where the
    card's plan had reserved a fixed 1536 MiB of working memory for every depth."""
    import types

    sizes: List[int] = []

    def count(shape: Tuple[int, ...], dtype: Any) -> None:
        n = 1
        for d in shape:
            n *= int(d)
        sizes.append(n * int(torch.empty((), dtype=dtype).element_size()))
        return None

    out = {"kv": 0, "qsa": 0, "state": 0, "total": 0, "largest": 0}
    a, g_ = max(0, int(n_attn)), max(0, int(n_gdn))
    p = StagePools(range(a), range(g_), geo, tokens=max(1, int(tokens)), requests=max(1, int(requests)), alloc=count, track=track)
    if a:
        p._kv(types.SimpleNamespace(full_kv_pool=types.SimpleNamespace()))
        out["kv"] = sum(sizes)
        k0 = len(sizes)
        try:
            p._qsa()
            out["qsa"] = sum(sizes[k0:])
        except TypeError:                # no QSA terms in this geometry (qsa_ck_row None): nothing to count
            del sizes[k0:]
    if g_:
        R = int(p.state_slots)
        for _f, shape, dt in (geo.state_fields or ()):
            n = g_ * R
            for d in shape:
                n *= int(d)
            n *= int(torch.empty((), dtype=dt).element_size())
            sizes.append(n)
            out["state"] += n
    out["total"] = out["kv"] + out["qsa"] + out["state"]
    out["largest"] = max(sizes) if sizes else 0
    return out


def _tensors(state: Any) -> List[torch.Tensor]:
    out: List[torch.Tensor] = []
    for f in dataclasses.fields(state):
        v = getattr(state, f.name)
        if v is None:
            continue
        out.extend(list(v) if isinstance(v, (list, tuple)) else [v])
    return out


def apply_home(payload: Mapping[str, object], attn: Sequence[int], gdn: Sequence[int], kv_of, state_of, out_cache_loc, state_idx, *,
               gdn_wb: bool, qsa_ck: Optional[Callable[[int], torch.Tensor]] = None, ck_loc=None,
               qsa_ks: Optional[Callable[[int], torch.Tensor]] = None, ks_loc=None) -> None:
    """On the HOME (the 5090): p_layer_split.apply_writeback unchanged, then the QSA indexer rows (a missing key is a crash-stop, as there)."""
    PLS.apply_writeback(payload, attn, gdn, kv_of, state_of, out_cache_loc, state_idx, gdn_wb)
    for l in attn:
        if qsa_ck is not None and ck_loc is not None:
            k = f"{WB_QK}{l}"
            if k not in payload:
                raise PLS.LayerSplitDivergence(f"PF2B-POOLS: write-back of the compressed keys of layer {l} missing")
            PLS.scatter_rows(qsa_ck(l), ck_loc, payload[k])
        if qsa_ks is not None and ks_loc is not None:
            k = f"{WB_QS}{l}"
            if k not in payload:
                raise PLS.LayerSplitDivergence(f"PF2B-POOLS: write-back of the key-state ring of layer {l} missing")
            PLS.scatter_rows(qsa_ks(l), ks_loc, payload[k])


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the host's geometry, derived from the model config + the server args (the worker has both: every TP rank boots the same model and args)
# ---------------------------------------------------------------------------------------------------------------------------------------------

_TORCH_DT = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}


def _get(sa: Any, name: str, default: Any = None) -> Any:
    return sa.get(name, default) if isinstance(sa, Mapping) else getattr(sa, name, default)


def host_geometry(hf_config: Any, server_args: Any) -> HostGeometry:
    """The pools the HOST builds for one stage layer -- the same derivations the host's kv-cache mixin uses, for the rank that owns ALL heads
    (uneven TP 1,0,0: no division):
    * KV: ``num_key_value_heads`` x ``head_dim``; ``kv_cache_dtype=int8_g64`` -> the packed row of formhp_kvint8.geometry (pool head_num 1 x
      row_bytes, uint8: codes + fp16 scale per 64 values), fp8_e4m3 -> (heads, head_dim) float8, else the model dtype;
    * QSA indexer: parse_qsa_profile (index kv heads x head dim, compress ratio), the pending ring per request = qsa_ring_depth_for(ratio,
      speculative window) exactly as _qsa_ring_depth_for_server;
    * GDN state: Mamba2StateShape.create with tp_world_size=1 (the host runs every GDN layer in full -- configs/qwen3_next.py's full-state
      branch), conv in the model dtype, temporal in ``mamba_ssm_dtype``."""
    from flliper.srt import formhp_kvint8 as KI
    from flliper.srt.configs.mamba_utils import Mamba2StateShape
    from flliper.srt.layers.attention.qsa.config import parse_qsa_profile
    from flliper.srt.layers.attention.qsa.metadata import qsa_ring_depth_for

    t = getattr(hf_config, "text_config", None) or hf_config
    kvh, hd = int(t.num_key_value_heads), int(getattr(t, "head_dim", 0) or t.hidden_size // t.num_attention_heads)
    kvd = str(_get(server_args, "kv_cache_dtype", "auto"))
    model_dt = _TORCH_DT.get(str(getattr(t, "torch_dtype", "bfloat16")).replace("torch.", ""), torch.bfloat16)
    if kvd == "int8_g64":
        g = KI.geometry(kvh, hd)
        kv_row, kv_dt = (1, int(g.row_bytes)), torch.uint8
    elif kvd.startswith("fp8"):
        kv_row, kv_dt = (kvh, hd), torch.float8_e4m3fn
    else:
        kv_row, kv_dt = (kvh, hd), model_dt
    prof = parse_qsa_profile(hf_config)
    ck_row = ks_rows = None
    ratio = 4
    if prof is not None:
        ratio = int(prof.compress_ratio)
        ck_row = (int(prof.kv_heads), int(prof.head_dim))
        window = 1
        if _get(server_args, "speculative_algorithm"):
            window = max(1, int(_get(server_args, "speculative_num_draft_tokens", 0) or 0),
                         int(_get(server_args, "speculative_num_steps", 0) or 0) + 1)
        ks_rows = int(qsa_ring_depth_for(ratio, window))
    shp = Mamba2StateShape.create(tp_world_size=1, intermediate_size=int(t.linear_value_head_dim) * int(t.linear_num_value_heads),
                                  n_groups=int(t.linear_num_key_heads), num_heads=int(t.linear_num_value_heads),
                                  head_dim=int(t.linear_value_head_dim), state_size=int(t.linear_key_head_dim),
                                  conv_kernel=int(t.linear_conv_kernel_dim), tp_rank=None, tp_units=getattr(t, "gdn_tp_units", None))
    ssm_dt = _TORCH_DT.get(str(_get(server_args, "mamba_ssm_dtype", "float32")), torch.float32)
    conv = shp.conv[0] if isinstance(shp.conv, (list, tuple)) and shp.conv and isinstance(shp.conv[0], (list, tuple)) else shp.conv
    fields = (("conv", tuple(int(x) for x in conv), model_dt), ("temporal", tuple(int(x) for x in shp.temporal), ssm_dt))
    return HostGeometry(kv_row=kv_row, kv_dtype=kv_dt, qsa_ck_row=ck_row, qsa_ck_dtype=torch.bfloat16, qsa_ratio=ratio,
                        qsa_ks_rows_per_req=int(ks_rows or 0), qsa_ks_row=ck_row, state_fields=fields)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# REAL_RUNNER step 5: mamba_radix_cache_strategy=extra_buffer -- the track snapshots of the stage's GDN layers
# ---------------------------------------------------------------------------------------------------------------------------------------------
#
# WHAT extra_buffer DOES (host, today): every extend forward whose batch carries ``mamba_track_mask`` writes, per tracked request, the GDN
# state at the request's ALIGNED track position (``ForwardBatch.mamba_track_aligned_lens()``: tokens of this extend floored to
# mamba_cache_chunk_size -- "sole home of this math") into the request's ping-pong TRACK slot (``mamba_track_indices``); the scheduler then
# inserts a radix node with that slot's state at that position. On a PF2b stage pass the stage layers' GDN state lives on the stage card:
# without the snapshot the host's track slot keeps garbage for those layers, and a later prefix hit would restore it silently.
#
# CHOICE (why carry, not pause): pausing the snapshots during an episode would leave every long prompt of an episode without radix GDN
# states -- the next turn of the same agent context (PF2b's main use) would re-prefill it all; the pause would also need the scheduler's
# track bookkeeping (schedule_batch._mamba_radix_cache_v2_req_prepare_for_extend, scheduler thread) to be lied to. Carrying uses the
# mechanism that already exists: the stage's OWN GDN backend snapshots exactly as the host's does when the stage ForwardBatch of the
# micro-batch that holds the cut carries mamba_track_* pointing at a STAGE track slot (StagePools(track=True)); at the pass end
# ``writeback_track`` sends those slots home, the host applies them at its own track slots (apply_home with state_idx = the host's track
# indices). The cut need not be a micro-batch boundary (the backend snapshots mid-chunk from h, _force_track_h's +1 rule, reproduced in
# ``stage_track``) -- but every micro-batch prefix must lie on the chunk grid, else the backend's relative floor is not the host's absolute
# one: ``track_refusal`` names that and the host runs the pass today's way (END break before GO).


def extra_buffer_on(req_pool: Any) -> bool:
    return bool(getattr(req_pool, "enable_mamba_extra_buffer", False))


@dataclasses.dataclass(frozen=True)
class TrackCut:
    batch_index: int        # the request's row in the pass's ForwardBatch
    pos: int                # ABSOLUTE aligned track position (pass prefix + aligned len)
    host_slot: int          # the request's track index in the host's mamba pool (ForwardBatch.mamba_track_indices, untranslated)


def track_cuts(forward_batch: Any) -> List[TrackCut]:
    """The tracked requests of a pass (host and worker derive the same from their own batch): [] when the pass tracks nothing."""
    if getattr(forward_batch, "mamba_track_mask", None) is None:
        # Nothing tracked in this pass: answer [] WITHOUT touching any device
        # tensor -- no mamba_track_aligned_lens() (its two kernels), no
        # tolist() sync. An untracked pass must cost the stage nothing
        # (A1, review 1ac05046f2).
        return []
    mask_cpu = getattr(forward_batch, "mamba_track_mask_cpu", None)
    seq_cpu = getattr(forward_batch, "mamba_track_seqlens_cpu", None)
    pre_cpu = getattr(forward_batch, "extend_prefix_lens_cpu", None)
    if (
        isinstance(mask_cpu, list)
        and isinstance(seq_cpu, list)
        and isinstance(pre_cpu, list)
        and len(mask_cpu) == len(seq_cpu) == len(pre_cpu)
    ):
        try:  # same grid as ForwardBatch.mamba_track_aligned_lens (forward_batch_info.py: mamba_cache_chunk_size)
            from flliper.srt.runtime_context import get_server_args

            chunk = int(get_server_args().mamba_cache_chunk_size)
        except Exception:  # noqa: BLE001 -- unknown grid: read the tensors instead
            chunk = -1
        if chunk >= 1:
            rows: List[Tuple[int, int]] = []
            for i in range(len(mask_cpu)):
                aligned = ((int(seq_cpu[i]) - int(pre_cpu[i])) // chunk) * chunk
                if mask_cpu[i] and aligned > 0:
                    rows.append((i, int(pre_cpu[i]) + aligned))
            if not rows:
                return []  # nothing tracked: not even the indices tensor is read
            idx = [int(x) for x in forward_batch.mamba_track_indices.tolist()]
            return [TrackCut(i, pos, idx[i]) for i, pos in rows]
    # Fallback: this batch carries no CPU mirrors (plain SimpleNamespace batches,
    # gpu_only construction) -- the previous device path, unchanged.
    aligned = forward_batch.mamba_track_aligned_lens() if hasattr(forward_batch, "mamba_track_aligned_lens") else None
    if aligned is None:
        return []
    mask = [bool(x) for x in forward_batch.mamba_track_mask.tolist()]
    pre = [int(x) for x in forward_batch.extend_prefix_lens.tolist()]
    al = [int(x) for x in aligned.tolist()]
    idx = [int(x) for x in forward_batch.mamba_track_indices.tolist()]
    return [TrackCut(i, pre[i] + al[i], idx[i]) for i in range(len(mask)) if mask[i] and al[i] > 0]


def stage_track(cut_pos: int, seg_pos0: int, seg_len: int) -> Optional[int]:
    """For one request segment [seg_pos0, seg_pos0 + seg_len) of a micro-batch: the ``mamba_track_seqlens`` value the stage ForwardBatch
    carries so that its GDN backend snapshots the cut (None = the cut is not in this segment). At the segment's end the snapshot is the final
    state (``seqlen = cut``); inside it the state comes from h (``_force_track_h``: ``seqlen = cut + 1``)."""
    c, a, b = int(cut_pos), int(seg_pos0), int(seg_pos0) + int(seg_len)
    if not a < c <= b:
        return None
    return c if c == b else c + 1


def track_refusal(cuts: Sequence[TrackCut], seg_prefixes: Sequence[int], chunk_size: int) -> Optional[str]:
    """None when every micro-batch prefix of the pass (absolute, per request segment) lies on the mamba chunk grid -- the stage backend's
    relative floor then equals the host's absolute one; else why the pass must run today's path."""
    if not cuts:
        return None
    cs = max(1, int(chunk_size))
    bad = [int(p) for p in seg_prefixes if int(p) % cs]
    if bad:
        return (f"extra_buffer: micro-batch prefix {bad[0]} is not on the mamba chunk grid ({cs}) -- the stage's track snapshot would floor "
                f"elsewhere than the host's ({len(cuts)} tracked request(s))")
    return None
