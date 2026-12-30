# SPDX-License-Identifier: Apache-2.0
"""FORMHP-GDN: the Form B host's GDN (gated delta net, linear attention) state post, priced from the model geometry.

WHY (formb21 26.10., CUDA OOM on the 5090 in ``_short_conv`` at a 4096-row extend, card free 25 MiB): the plan
booked the GDN/spec post as ONE measured constant, 0.409 GiB (formb11/formb20: ``max_mamba_cache_size`` 7 at ONE seat).
With 6 seats the runtime's demand path built 38 state slots = 2.08 GiB + 0.147 GiB speculative verify workspace; the 1.82
GiB difference had already been sold as host expert slots. The KV pool lost 1.05 GiB (437760 of 524288 tokens) and the
rest came out of the corridor.

WHAT THIS PRICES (every number from the model config or the server args the runtime itself reads -- no measured constant):

* one STATE SLOT = conv state + SSM (temporal) state of every GDN layer, the runtime's own ``mamba_cache_per_req``
  (``configs/mamba_utils.Mamba2CacheParams``, dtypes from ``mamba2_state_dtype``: env > config, exactly as the pool);
  Qwen3.8-Flash-Next: 36 GDN layers x (48 x 128 x 128 SSM bf16 + 10240 x 3 conv bf16) = 56.11 MiB;
* SEAT slots = ``max_running_requests`` x the slots one running request holds at once (``mamba_pool_floor.
  mamba_hard_floor``: active + ping-pong + donation + pinned checkpoint -- the single source of truth of that number);
* ANCHOR slots = the prefix-cache checkpoints (mamba radix anchors) the device keeps: ``ceil(context depth / anchor
  spacing)``. The depth is the KV the plan books (the elastic start stage under FORMHP-KVELASTIC); the spacing is the
  distance the tree really inserts anchors at on the prefill path -- one per prefill chunk (``--chunked-prefill-size``,
  ``cache_unfinished_req`` per chunk) -- or ``FLLIPER_FORMHP_GDN_ANCHOR_TOKENS`` when set;
* the pool's padding slot 0 (the pool allocates ``size + 1`` slots);
* the speculative verify workspace per request row (``spec_ring_workspace_bytes_per_req`` under the ReplaySSM spec ring,
  else ``per_req x draft tokens``) for ``seats + 1`` rows (the pool allocates ``spec_state_size + 1``).

The SAME object sizes the runtime pool (``host_pool_slots``: ``handle_max_mamba_cache`` takes it on every Form B rank, so the
world min-sync agrees), so the plan and the pool can no longer drift apart.

Fremdprojekte: none imported -- the state geometry is the runtime's own ``Mamba2CacheParams`` (sglang lineage), the per-request
slot count is ``mamba_pool_floor``; this module only multiplies them by the seat and anchor counts.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import math
import os
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Mapping, Optional

logger = logging.getLogger(__name__)

MARK = "FORMHP-GDN"
_MIB = float(1 << 20)
_GIB = float(1 << 30)

__all__ = [
    "MARK",
    "GdnGeometry",
    "GdnStatePost",
    "geometry_from_config",
    "anchor_spacing_tokens",
    "post_from_server_args",
    "host_pool_slots",
    "runtime_pool",
    "runtime_charge_bytes",
    "mamba_stage_born",
    "mamba_boot_limit",
    "GdnSlots",
    "born",
]


@dataclass(frozen=True)
class GdnGeometry:
    """Bytes of one GDN state slot and of one speculative verify row, all GDN layers."""

    layers: int
    slot_bytes: int  # conv + SSM state of every GDN layer (= the runtime's mamba_cache_per_req)
    ssm_slot_bytes: int  # the SSM (temporal) part alone: the tensor whose slot pages the elastic path maps
    conv_slot_bytes: int
    spec_row_bytes: int  # speculative verify workspace per request row (0 without speculative decoding)
    ssm_dtype: str
    conv_dtype: str


def _ns(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return SimpleNamespace(**{k: _ns(v) for k, v in obj.items()})
    return obj


def _text(cfg: Mapping[str, Any]) -> Mapping[str, Any]:
    t = cfg.get("text_config")
    return t if isinstance(t, Mapping) else cfg


def gdn_layer_count(cfg: Mapping[str, Any]) -> int:
    t = _text(cfg)
    types = t.get("layer_types")
    if isinstance(types, (list, tuple)) and types:
        return sum(1 for x in types if str(x) == "linear_attention")
    n = int(t.get("num_hidden_layers") or 0)
    every = int(t.get("full_attention_interval") or 0)
    return n - (n // every) if every > 0 else 0


def cache_params_from_config(cfg: Mapping[str, Any]) -> Optional[Any]:
    """The runtime's own ``Mamba2CacheParams`` of a Qwen3-Next-style GDN config dict (``config.json``, VL or text-only) at TP 1 (Form B: the host holds every GDN head); None without such a layer."""
    from flliper.srt.configs.mamba_utils import Mamba2CacheParams, Mamba2StateShape, mamba2_state_dtype

    t = _text(cfg)
    layers = gdn_layer_count(cfg)
    if layers <= 0:
        return None
    hk, hv = int(t["linear_num_key_heads"]), int(t["linear_num_value_heads"])
    dk, dv = int(t["linear_key_head_dim"]), int(t["linear_value_head_dim"])
    shape = Mamba2StateShape.create(tp_world_size=1, intermediate_size=hv * dv, n_groups=hk, num_heads=hv,
                                    head_dim=dv, state_size=dk, conv_kernel=int(t["linear_conv_kernel_dim"]))
    dtype = mamba2_state_dtype(_ns(dict(cfg)))
    return Mamba2CacheParams(shape=shape, layers=list(range(layers)), dtype=dtype)


def geometry_from_config(cfg: Mapping[str, Any], *, draft_tokens: int = 0, replayssm_spec: bool = False,
                         ring_len: int = 0) -> GdnGeometry:
    """The slot / spec-row bytes of :func:`cache_params_from_config`."""
    params = cache_params_from_config(cfg)
    if params is None:
        return GdnGeometry(0, 0, 0, 0, 0, "-", "-")
    return geometry_from_cache_params(params, draft_tokens=draft_tokens, replayssm_spec=replayssm_spec, ring_len=ring_len)


def geometry_from_cache_params(params: Any, *, draft_tokens: int = 0, replayssm_spec: bool = False, ring_len: int = 0) -> GdnGeometry:
    """The slot / spec-row bytes of the runtime's own ``Mamba2CacheParams`` (every state layer, TP 1: the Form B host holds them
    all). nemochonk-1220 (k32): the one home of the arithmetic -- Qwen's config.json (:func:`geometry_from_config`) and Mistral
    Large 5's params.json (:func:`ml5_cache_params`, ``MistralLarge5Config.mamba2_cache_params_host``) both end here."""
    layers = len(list(params.layers))
    if layers <= 0:
        return GdnGeometry(0, 0, 0, 0, 0, "-", "-")
    shape, dtype = params.shape, params.dtype
    per = int(params.mamba_cache_per_req)
    import numpy as np

    ssm = int(np.prod(shape.temporal)) * dtype.temporal.itemsize * layers
    d = int(draft_tokens or 0)
    if d <= 0:
        spec = 0
    elif replayssm_spec:
        spec = int(params.spec_ring_workspace_bytes_per_req(d, int(ring_len)))
    else:
        spec = per * d
    name = lambda dt: str(dt).replace("torch.", "")  # noqa: E731
    return GdnGeometry(layers, per, ssm, per - ssm, spec, name(dtype.temporal), name(dtype.conv))


def anchor_spacing_tokens(sa: Any, env: Optional[Mapping[str, str]] = None) -> int:
    """Tokens between two device anchors: ``FLLIPER_FORMHP_GDN_ANCHOR_TOKENS`` (> 0), else the prefill chunk (the tree
    inserts one anchor per chunk), else the track interval; 0 = no anchors booked (no radix cache)."""
    env = os.environ if env is None else env
    raw = str(env.get("FLLIPER_FORMHP_GDN_ANCHOR_TOKENS", "") or "").strip()
    try:
        v = int(raw) if raw else 0
    except ValueError:
        v = 0
    if v > 0:
        return v
    if bool(getattr(sa, "disable_radix_cache", False)):
        return 0
    for name in ("chunked_prefill_size", "mamba_track_interval"):
        try:
            x = int(getattr(sa, name, 0) or 0)
        except (TypeError, ValueError):
            x = 0
        if x > 0:
            return x
    return 0


@dataclass(frozen=True)
class GdnStatePost:
    """The GDN post of the plan: seat slots + anchor slots (+ the padding slot) and the speculative rows."""

    geometry: GdnGeometry
    seats: int
    slots_per_seat: int
    anchor_tokens: int  # spacing; 0 = no anchors
    context_tokens: int  # depth the anchors cover
    #: the KV ceiling the pool may grow to (``--max-total-tokens``); above ``context_tokens`` the pool is born at this size
    #: with only the booked slots' SSM pages (FORMHP-KVELASTIC) -- the conv part of the unmapped slots stays whole (booked)
    top_tokens: int = 0
    #: formhp-statecache-1029 FORMHP-STATECACHE: the placement (``formhp_statecache.StateCacheGeom``) -- ids 0..hot in
    #: VRAM, every other id in pinned host RAM; None = the whole pool in VRAM (the cache off or not supported)
    statecache: Optional[Any] = None
    #: FORMHP-STATECACHE: ids added so that each layer's stride is whole granules (host-RAM anchors)
    align_slots: int = 0

    @property
    def seat_slots(self) -> int:
        return int(self.seats) * int(self.slots_per_seat)

    def anchors_for(self, tokens: int) -> int:
        if int(self.anchor_tokens) <= 0 or int(tokens) <= 0:
            return 0
        return int(math.ceil(int(tokens) / int(self.anchor_tokens)))

    @property
    def anchors(self) -> int:
        return self.anchors_for(self.context_tokens)

    @property
    def pool_slots(self) -> int:
        """``max_mamba_cache_size`` (the pool allocates one more: slot 0)."""
        return self.seat_slots + self.anchors + int(self.align_slots)

    def pool_slots_for(self, tokens: int) -> int:
        return self.seat_slots + self.anchors_for(tokens)

    @property
    def elastic(self) -> bool:
        if self.statecache is not None:
            return False  # the anchors cost host RAM: the pool holds the ceiling's anchors from the start
        return int(self.top_tokens) > int(self.context_tokens)

    @property
    def hot_slots(self) -> int:
        """FORMHP-STATECACHE: ids 1..hot have VRAM pages (0 = the cache is off: every id does)."""
        return 0 if self.statecache is None else int(self.statecache.hot_slots)

    def _sc_runs(self):
        from flliper.srt.formhp_statecache import plan_runs

        g = self.geometry
        if self.statecache.entry_bytes:
            return plan_runs(1, self.pool_slots + 1, int(self.statecache.entry_bytes), self.hot_slots, int(self.statecache.granule), True)
        per_layer = int(g.ssm_slot_bytes) // max(1, int(g.layers))
        return plan_runs(int(g.layers), self.pool_slots + 1, per_layer, self.hot_slots, int(self.statecache.granule))

    @property
    def host_bytes(self) -> int:
        """FORMHP-STATECACHE: the pinned host RAM the SSM states of the ids above ``hot_slots`` take (0 when off)."""
        if self.statecache is None:
            return 0
        from flliper.srt.formhp_statecache import split_bytes

        return split_bytes(self._sc_runs())[1]

    @property
    def top_pool_slots(self) -> int:
        """The pool's virtual size: the seats + the anchors of the KV ceiling (= ``pool_slots`` when not elastic)."""
        return self.pool_slots_for(self.top_tokens) if self.elastic else self.pool_slots

    @property
    def conv_tail_bytes(self) -> int:
        """The conv state of the slots above the booked ones: the elastic path maps only the SSM pages of a slot."""
        return (self.top_pool_slots - self.pool_slots) * int(self.geometry.conv_slot_bytes)

    @property
    def state_bytes(self) -> int:
        """VRAM of the state slots: every slot whole -- or, FORMHP-STATECACHE, the SSM pages of the hot range (granule
        exact, the runs the pool is born with) + the conv rows of EVERY slot (2.11 MiB each, not granule-aligned per
        slot: they stay in VRAM)."""
        if self.statecache is None:
            return (self.pool_slots + 1) * int(self.geometry.slot_bytes)
        from flliper.srt.formhp_statecache import split_bytes

        return split_bytes(self._sc_runs())[0] + (0 if self.statecache.entry_bytes else (self.pool_slots + 1) * int(self.geometry.conv_slot_bytes))

    @property
    def spec_bytes(self) -> int:
        if self.statecache is not None and self.statecache.row_bytes:
            return self.check_rows * int(self.statecache.row_bytes)
        return (int(self.seats) + 1) * int(self.geometry.spec_row_bytes) if self.geometry.spec_row_bytes else 0

    @property
    def check_rows(self) -> int:
        """Rows of the check in one piece that have pages at most: a round's requests take the first ones -- or a request keeps its own (``StateCacheGeom.seats``), and row 0 is nobody's."""
        return int(self.seats) + (1 if self.statecache is not None and self.statecache.seats else 0)

    @property
    def total_bytes(self) -> int:
        return self.state_bytes + self.spec_bytes + self.conv_tail_bytes

    @property
    def total_gib(self) -> float:
        return self.total_bytes / _GIB

    def for_context(self, tokens: int) -> "GdnStatePost":
        if self.statecache is not None:
            return self  # the host-RAM anchors cover their own depth, whatever KV stage the plan starts at
        return dataclasses.replace(self, context_tokens=int(tokens))

    def line(self) -> str:
        g = self.geometry
        if self.statecache is not None and self.statecache.entry_bytes:
            sc, hot = self.statecache, self.hot_slots
            idle = "come and go with the seats (FORMHP-SEATS)" if sc.seats else "what no request needs is lent to experts (FORMHP-SEAT-PAGES)"
            return (f"{MARK} post {self.total_gib:.3f} GiB VRAM (FORMHP-STATECACHE, FORMHP-ONE-PIECE) = the states of running requests, {hot} ids [{self.seats} seats + {hot - self.seats}] x {sc.entry_bytes / _MIB:.0f} MiB "
                    f"[{g.layers} layers, ssm {g.ssm_slot_bytes / _MIB:.2f} {g.ssm_dtype} + conv {g.conv_slot_bytes / _MIB:.2f} {g.conv_dtype}] = {self.state_bytes / _GIB:.3f} + a row of the check a seat "
                    f"{self.check_rows} x {sc.row_bytes / _MIB:.0f} MiB = {self.spec_bytes / _GIB:.3f}: {idle}; pinned host RAM as conversations need it, at most "
                    f"{self.host_bytes / _GIB:.3f} GiB for {self.pool_slots - hot} ids ({self.seat_slots - self.seats} seat track/donation/pin slots + {self.anchors} anchors [{self.context_tokens} tokens / "
                    f"{self.anchor_tokens}] + {self.align_slots} alignment - {hot - self.seats} hot spare)")
        if self.statecache is not None:
            hot = self.hot_slots
            cold = self.pool_slots - hot
            return (f"{MARK} post {self.total_gib:.3f} GiB VRAM (FORMHP-STATECACHE) = SSM of the active states (ids 1..{hot}"
                    f" = {self.seats} seats + {hot - self.seats} spare, + 1 padding) {self.state_bytes / _GIB - (self.pool_slots + 1) * g.conv_slot_bytes / _GIB:.3f}"
                    f" + conv of all {self.pool_slots + 1} slots x {g.conv_slot_bytes / _MIB:.2f} MiB "
                    f"{(self.pool_slots + 1) * g.conv_slot_bytes / _GIB:.3f} + spec verify {self.seats + 1} rows x "
                    f"{g.spec_row_bytes / _MIB:.2f} MiB = {self.spec_bytes / _GIB:.3f}; pinned host RAM "
                    f"{self.host_bytes / _GIB:.3f} GiB for {cold} snapshot/checkpoint ids ({self.seat_slots - self.seats}"
                    f" seat track/donation/pin slots [{self.seats} seats x {self.slots_per_seat - 1}] + {self.anchors}"
                    f" anchors [{self.context_tokens} tokens / {self.anchor_tokens}] + {self.align_slots} alignment"
                    f" - {hot - self.seats} hot spare) x "
                    f"{g.ssm_slot_bytes / _MIB:.2f} MiB ssm [{g.layers} GDN layers, {g.ssm_dtype}]; spec rollback holds "
                    f"no state set (ReplaySSM: verify reads the slot, the commit folds the kept rows in place)")
        return (f"{MARK} post {self.total_gib:.3f} GiB = state ({self.seat_slots} seat slots [{self.seats} seats x "
                f"{self.slots_per_seat}] + {self.anchors} anchors [{self.context_tokens} tokens / {self.anchor_tokens}] "
                f"+ 1 padding) x {g.slot_bytes / _MIB:.2f} MiB [{g.layers} GDN layers: ssm {g.ssm_slot_bytes / _MIB:.2f} "
                f"{g.ssm_dtype} + conv {g.conv_slot_bytes / _MIB:.2f} {g.conv_dtype}] = {self.state_bytes / _GIB:.3f} "
                f"+ spec verify {self.seats + 1} rows x {g.spec_row_bytes / _MIB:.2f} MiB = {self.spec_bytes / _GIB:.3f}"
                + (f" + conv of the elastic tail ({self.top_pool_slots - self.pool_slots} slots up to "
                   f"{self.top_tokens} tokens) {self.conv_tail_bytes / _GIB:.3f}" if self.elastic else "")
                + f"; anchor {g.slot_bytes / max(1, self.anchor_tokens):.0f} B/token next to the KV cell")


def ml5_cache_params(model_dir: str) -> Optional[Any]:
    """nemochonk-1220 (k32): the state pool's ``Mamba2CacheParams`` of a Mistral Large 5 checkpoint (``params.json``, no
    ``config.json``) as the trunk-holding rank builds it (``MistralLarge5Config.mamba2_cache_params_host``: 32 GDP blocks of
    [24 heads x 64 x 128] fp32 + the conv window on NemoChonk-Nano-95B), else None. Never raises."""
    try:
        from flliper.srt.configs import mistral_large_5 as _ml5

        path = os.path.join(str(model_dir or ""), _ml5.PARAMS_FILE)
        if not os.path.isfile(path):
            return None
        with open(path, encoding="utf-8") as fh:
            params = json.load(fh)
        if not isinstance(params, dict) or not _ml5.is_mistral_large_5_params(params):
            return None
        return _ml5.mistral_large_5_config_from_params(params).mamba2_cache_params_host
    except Exception as exc:  # noqa: BLE001 -- the plan then books its measured / runtime-pool post, named by the caller
        logger.warning("FORMHP-GDN: Mistral Large 5 state geometry unreadable in %s (%s: %s)", model_dir, type(exc).__name__, exc)
        return None


def _read_config(model_dir: str) -> Optional[Mapping[str, Any]]:
    try:
        with open(os.path.join(model_dir, "config.json")) as fh:
            got = json.load(fh)
    except (OSError, ValueError):
        return None
    return got if isinstance(got, Mapping) else None


def post_from_server_args(sa: Any, model_dir: str, context_tokens: int,
                          cfg: Optional[Mapping[str, Any]] = None, *,
                          statecache: Optional[bool] = None,
                          statecache_granule: int = 0) -> Optional[GdnStatePost]:
    """The post for this launch, or None (no config / no GDN layer: the plan keeps its measured post, named).

    ``statecache``: price the FORMHP-STATECACHE placement (active states in VRAM, the rest in host RAM); None = the env
    switch alone (``formhp_statecache.armed``) -- the boot passes the host card's gathered answer instead, so every rank
    sizes the same pool."""
    cfg = _read_config(model_dir) if cfg is None else cfg
    cp = None
    if cfg is None or gdn_layer_count(cfg) <= 0:
        # nemochonk-1220 (k32): Mistral Large 5 ships params.json, no config.json -- its GDP state is priced from the runtime's own
        # pool parameters (before: no post, the plan booked the whole runtime pool of --max-mamba-cache-size slots in VRAM)
        cp = ml5_cache_params(model_dir)
        if cp is None:
            return None
        pinned = getattr(sa, "max_mamba_cache_size", None)
        if pinned is not None:
            # the runtime builds an explicit --max-mamba-cache-size as given (ModelRunner.handle_max_mamba_cache's explicit branch;
            # only the demand path takes the plan's pool, runtime_pool): a post of another size would book what the card does not
            # hold. The plan keeps pricing that pool (formhp_construct's runtime-pool post, whole in VRAM), named.
            logger.warning("FORMHP-GDN: --max-mamba-cache-size=%s pins the Mistral Large 5 state pool -- no GDN post, no FORMHP-STATECACHE "
                           "placement (drop the flag: the plan then sizes the pool, %d anchors a seat in pinned host RAM)",
                           pinned, getattr(__import__("flliper.srt.formhp_statecache", fromlist=["x"]), "ANCHORS_PER_SEAT", 12))
            return None
    from flliper.srt.mem_cache.mamba_pool_floor import mamba_hard_floor

    spec_on = str(getattr(sa, "speculative_algorithm", None) or "").strip().upper() not in ("", "NONE")
    d = 0
    if spec_on:
        d = int(getattr(sa, "max_speculative_num_draft_tokens", None) or getattr(sa, "speculative_num_draft_tokens", 0)
                or 0)
    if cp is not None:
        geom = geometry_from_cache_params(cp, draft_tokens=d)          # GDP: no ReplaySSM spec ring (GDN only)
    else:
        geom = geometry_from_config(cfg, draft_tokens=d,
                                    replayssm_spec=bool(getattr(sa, "enable_linear_replayssm_spec", False)),
                                    ring_len=int(getattr(sa, "linear_replayssm_cache_len", 0) or 0))
    seats = max(1, int(getattr(sa, "max_running_requests", None) or 1))
    per_seat = int(mamba_hard_floor(sa, 1))
    post = GdnStatePost(geom, seats, per_seat, anchor_spacing_tokens(sa), int(context_tokens),
                        top_tokens=int(context_tokens))
    from flliper.srt import formhp_statecache as _sc

    on = _sc.armed() if statecache is None else bool(statecache)
    if not on or geom.layers <= 0:
        return post
    per_layer = int(geom.ssm_slot_bytes) // int(geom.layers)
    depth = _sc.anchor_tokens(int(context_tokens), seats=seats, spacing=int(post.anchor_tokens))   # k32: the profile's 12 a seat, solo
    # the host's probed VMM granule (``formhp_statecache.supported``), else the 2 MiB of every card seen so far
    gran = int(statecache_granule) if int(statecache_granule or 0) > 0 else _sc.DEFAULT_GRANULE
    from flliper.srt import formhp_one_piece as _one

    slot = row = None
    ring = int(getattr(sa, "linear_replayssm_cache_len", 0) or 0) if bool(getattr(sa, "enable_linear_replayssm_spec", False)) else 0
    if _one.on() and int(getattr(sa, "speculative_eagle_topk", None) or 1) <= 1:                     # (a check of a tree of drafts has a layout of its own)
        if cp is not None:
            if not getattr(sa, "enable_hierarchical_cache", False):                                  # (Mistral's pool of host copies has one, too; the kernels of that model take the distance from slot to slot as it is)
                slot, row = _one.entries_of(cp, d, gran)
        elif not bool(getattr(sa, "enable_linear_replayssm", False)) and (ring > 0 or d <= 0):      # (Qwen3.8: the kernels of a check that keeps every step's state want the slots of a layer in a row)
            slot, row = _one.entries_of(cache_params_from_config(cfg), d, gran, ring)
    if slot is not None:
        per_layer = int(slot.bytes)         # (FORMHP-ONE-PIECE: a slot is whole pages, every id can have its own)
    sc = _sc.StateCacheGeom(hot_slots=_sc.hot_slot_count(seats, layer_slot_bytes=per_layer, granule=gran), granule=gran, entry_bytes=0 if slot is None else slot.bytes, row_bytes=0 if row is None else row.bytes,
                            seats=slot is not None and cp is None)
    post = dataclasses.replace(post, context_tokens=int(depth), top_tokens=int(depth), statecache=sc)
    pad = _sc.aligned_pool_slots(post.pool_slots, per_layer, sc.granule) - post.pool_slots
    post = dataclasses.replace(post, align_slots=int(pad))
    # formhp-seats-1109 (stage 2a): the seats' growth zones -- hot ids above the 1-seat range and the seats' pinned host-RAM track ids are born with
    # their own per-pair mappings (the same VRAM / host bytes as the plan prices: the boot runs on the cap), released by the seats map thread
    from flliper.srt import formhp_seats as _fs

    if _fs.armed() and (slot is None or sc.seats):
        # (slots in one piece: a "pair" is one seat, and the seat's states in host RAM are pinned as they are drawn, ahead of the draw: formhp_statecache.anchor_ahead -- a second request does not wait for 432 MiB of them)
        zp = _fs.zone_plan(seats, per_layer, sc.granule, track_per_seat=0 if sc.seats else max(0, per_seat - 1))
        if zp is not None:
            # review K4: the zones are born UNMAPPED only when the engage will succeed on the boot's graph ladder; else the pool is born whole as before (named)
            ok_l, why_l = _fs.plan_allows(sa, seats)
            if not ok_l:
                logger.warning("FORMHP-SEATS: growth zones NOT planned (%s) -- the GDN pool is born whole in VRAM, the seats stay static", why_l)
                zp = None
        if zp is not None:
            trk = zp.track_ids if post.pool_slots - sc.hot_slots >= zp.track_ids else 0
            sc2 = dataclasses.replace(sc, zone_floor=int(zp.a_floor), track_ids=int(trk))
            post = dataclasses.replace(post, statecache=sc2)
    return post


def host_pool_slots(runner: Any) -> Optional[int]:
    """``max_mamba_cache_size`` the plan booked, for EVERY Form B rank (the peers' pools hold zero-byte slots, but the world
    min-sync must agree with the host's size). None outside Form B, for a draft runner, or without a GDN post."""
    if getattr(runner, "is_draft_worker", False):
        return None
    try:
        from flliper.srt.formhp_construct import get_process_boot

        got = get_process_boot()
    except Exception:  # noqa: BLE001 -- the construction module is not importable: no Form B here
        return None
    if got is None:
        return None
    post = getattr(got[0], "gdn_post", None)
    return None if post is None else int(post.pool_slots)


# ---------------------------------------------------------------------------------------------------------------------
# the ELASTIC pool (formhp-mamba-1026 (b)): the anchors follow the KV stage. The pool is born at the KV ceiling's slot count
# with only the booked slots' SSM pages; the allocator hands out only those (``set_phase_limit``). FORMHP-KVELASTIC's grow
# frees host expert slots for the KV AND the anchor pages of the new stage, maps both, lifts both limits; a shrink compacts
# the tree's states below the new limit (``d_seat_compact``, the move the D-seat shrink already uses), lowers the limit,
# unmaps the tail and gives the bytes back to expert slots. Pieces that already existed: the span map (torch_memory_saver
# patch 3, ``d_seat_vram.slot_spans``), the allocator's phase limit (H95c), the compaction (D-SEAT-REWAKE COMPACT).
# ---------------------------------------------------------------------------------------------------------------------
def _process_boot() -> Optional[tuple]:
    try:
        from flliper.srt.formhp_construct import get_process_boot

        return get_process_boot()
    except Exception:  # noqa: BLE001
        return None


def _elastic_wanted(post: Optional[GdnStatePost]) -> bool:
    """Every Form B rank decides alike (env + the span map of the same image): the world min-sync needs one size."""
    if post is None or not post.elastic:
        return False
    from flliper.srt import formhp_kv_elastic as _fke

    if not _fke.armed():
        return False
    try:
        from flliper.srt.pdflip.d_seat_vram import tms

        return bool(tms().available)
    except Exception:  # noqa: BLE001 -- no saver: the pool is the booked size
        return False


def runtime_pool(runner: Any) -> Optional[tuple]:
    """(virtual slots, mapped slots) of the Form B pool, or None outside Form B. Virtual = the KV ceiling's slot count when
    the anchors are elastic, else the booked count (then both are equal)."""
    if getattr(runner, "is_draft_worker", False):
        return None
    got = _process_boot()
    post = None if got is None else getattr(got[0], "gdn_post", None)
    if post is None:
        return None
    mapped = int(post.pool_slots)
    return (int(post.top_pool_slots), mapped) if _elastic_wanted(post) else (mapped, mapped)


def runtime_charge_bytes(post: GdnStatePost, virtual: int, mapped: int, per_req: int) -> int:
    """What the pool costs the rank's budget at boot: the mapped slots whole, the virtual tail's conv part only (its SSM
    pages are unmapped at birth). ``per_req`` 0 (a peer: no GDN head) costs nothing."""
    if int(per_req) <= 0:
        return 0
    if getattr(post, "statecache", None) is not None:
        return int(post.state_bytes)  # FORMHP-STATECACHE: the hot SSM pages + every slot's conv rows (VRAM only)
    g = post.geometry
    conv = int(per_req) * int(g.conv_slot_bytes) // max(1, int(g.slot_bytes))
    return int(mapped) * int(per_req) + max(0, int(virtual) - int(mapped)) * conv


#: the host's stage-born SSM tensor: {"ptr", "geom", "granule", "post", "virtual", "t"} (process-local, host only)
_BORN: dict = {}


def born() -> Optional[dict]:
    return _BORN or None


def _stage_cut_tokens(post: GdnStatePost) -> list:
    from flliper.srt import formhp_kv_elastic as _fke

    toks = set(int(t) for t in _fke.stage_tokens(top=int(post.top_tokens)))
    toks.add(int(post.context_tokens))
    b = _fke.boot_resolved()
    if b is not None:
        toks.add(int(b))
    return sorted(toks)


def keep_for(post: GdnStatePost, virtual: int, tokens: int) -> int:
    """Slots with pages for a KV stage of ``tokens``: slot 0 + the seats + that stage's anchors (never above the pool)."""
    return min(int(virtual), post.pool_slots_for(tokens)) + 1


def mamba_stage_born(t: Any, size: int, *, spans: Any = None, granule: Optional[int] = None) -> Any:
    """``MambaPool``: the SSM state tensor ``[L, size + 1, ...]`` of the Form B host, born at the KV ceiling's slot count,
    keeps only the booked slots' pages -- trimmed right here (the conv tensor stays whole, booked by the plan). Every other
    tensor (another size, a peer, the draft, no elastic plan) passes untouched. A saver allocation that cannot be trimmed
    is a named refusal: its pages would sit on the card unpriced (the budget charged only the booked slots)."""
    if t is None or _BORN or not getattr(t, "numel", lambda: 0)():
        return t
    got = _process_boot()
    if got is None or got[1] != "host":
        return t
    post = getattr(got[0], "gdn_post", None)
    if not _elastic_wanted(post) or int(size) != int(post.top_pool_slots):
        return t
    from flliper.srt.pdflip import d_seat_vram as V

    spans = V.tms() if spans is None else spans
    info = spans.info(t.data_ptr()) if spans.available else None
    if info is None:
        raise RuntimeError(f"{MARK}: the GDN SSM state tensor ({t.numel() * t.element_size() / _MIB:.1f} MiB) is not a saver "
                           "allocation -- the elastic anchors' pages could not be unmapped and would sit on the card "
                           "unpriced. FLLIPER_FORMHP_KV_ELASTIC=0 books the pool whole.")
    g = int(granule or V.granule_for(t.device))
    slot_bytes = int(t[0, 0].numel()) * int(t.element_size())
    geom = V.SlotTensorGeom("gdn_temporal", int(t.shape[0]), int(t.shape[1]), slot_bytes, int(info.size))
    virtual = int(size)
    keep = keep_for(post, virtual, post.context_tokens)
    cuts = [keep_for(post, virtual, tk) for tk in _stage_cut_tokens(post)]
    plan = V.slot_spans(geom, keep, g, cuts=cuts)
    V._sync_before_unmap(t)
    rc = spans.set_spans(t.data_ptr(), plan, now=True)
    if rc != 0:
        raise RuntimeError(f"{MARK}: trimming the GDN SSM state to {keep - 1} slots failed (tms_set_spans rc={rc})")
    _BORN.update(ptr=int(t.data_ptr()), geom=geom, granule=g, post=post, virtual=virtual, t=t)
    logger.info("%s born elastic: %d slots virtual (seats %d + anchors up to %d tokens), %d mapped (anchors of %d tokens), "
                "SSM %.1f of %.1f MiB mapped", MARK, virtual, post.seat_slots, post.top_tokens, keep - 1,
                post.context_tokens, V.span_bytes(plan) / _MIB, int(info.size) / _MIB)
    return t


def mamba_boot_limit(req_to_token_pool: Any) -> Optional[int]:
    """After the pools exist (next to the KV boot cap): the allocator hands out only the slots with pages. Returns the
    limit, None when the pool was not born elastic."""
    if not _BORN:
        got = _process_boot()
        post = None if got is None else getattr(got[0], "gdn_post", None)
        pool = getattr(req_to_token_pool, "mamba_pool", None)
        if (got is not None and got[1] == "host" and _elastic_wanted(post) and pool is not None
                and int(getattr(pool, "size", -1)) == int(post.top_pool_slots)):
            # the budget charged only the booked slots: a pool of the ceiling's size born whole (envelope layout, no
            # hook) would hold every anchor's pages unpriced
            raise RuntimeError(f"{MARK}: the GDN pool has the elastic size {post.top_pool_slots} but was not born "
                               "trimmed (envelope layout or no birth hook) -- FLLIPER_FORMHP_KV_ELASTIC=0 books it whole")
        return None
    alloc = getattr(req_to_token_pool, "mamba_allocator", None)
    pool = getattr(req_to_token_pool, "mamba_pool", None)
    post = _BORN["post"]
    limit = keep_for(post, _BORN["virtual"], post.context_tokens) - 1
    if alloc is None or not hasattr(alloc, "set_phase_limit"):
        raise RuntimeError(f"{MARK}: the GDN pool was born elastic but its allocator "
                           f"({type(alloc).__name__}) has no slot limit -- slots without pages would be handed out")
    if not alloc.set_phase_limit(limit):
        raise RuntimeError(f"{MARK}: a GDN slot above {limit} is in use at the boot cap")
    if pool is not None:
        pool._pdflip_seat_keep = limit + 1
    _BORN["alloc"], _BORN["pool"] = alloc, pool
    logger.info("%s boot limit: slots 1..%d of %d handed out (seats %d + %d anchors)", MARK, limit, _BORN["virtual"],
                post.seat_slots, limit - post.seat_slots)
    return limit


class GdnSlots:
    """The executor's GDN half (``formhp_kv_elastic.HostKvElastic.gdn``): pages and slot limit per KV stage."""

    def __init__(self, *, post: GdnStatePost, virtual: int, ptr: int, geom: Any, granule: int, spans: Any,
                 alloc: Any, pool: Any, cut_tokens: Optional[list] = None, compact: Any = None):
        self.post = post
        self.virtual = int(virtual)
        self.ptr = int(ptr)
        self.geom = geom
        self.granule = int(granule)
        self.spans = spans
        self.alloc = alloc
        self.pool = pool
        self.cache = None  # the scheduler's tree (bound at the first tick)
        self.cuts = [keep_for(post, self.virtual, t) for t in (cut_tokens if cut_tokens is not None
                                                                 else _stage_cut_tokens(post))]
        self.boot_tokens = int(post.context_tokens)
        self.tokens = int(post.context_tokens)
        self._compact = compact  # tests: (cache, alloc, limit) -> (moved, evicted) or raises
        self.last_compact = (0, 0)

    @classmethod
    def from_born(cls) -> Optional["GdnSlots"]:
        if not _BORN or _BORN.get("alloc") is None:
            return None
        from flliper.srt.pdflip import d_seat_vram as V

        return cls(post=_BORN["post"], virtual=_BORN["virtual"], ptr=_BORN["ptr"], geom=_BORN["geom"],
                   granule=_BORN["granule"], spans=V.tms(), alloc=_BORN["alloc"], pool=_BORN["pool"])

    def bind(self, sched: Any) -> None:
        self.cache = getattr(sched, "tree_cache", None)

    def slots(self, tokens: int) -> int:
        return keep_for(self.post, self.virtual, tokens) - 1

    def _plan(self, tokens: int):
        from flliper.srt.pdflip.d_seat_vram import slot_spans

        return slot_spans(self.geom, self.slots(tokens) + 1, self.granule, cuts=self.cuts)

    def mapped(self, tokens: int) -> int:
        from flliper.srt.pdflip.d_seat_vram import span_bytes

        return span_bytes(self._plan(tokens))

    def need(self, tokens: int, boot: Optional[int] = None) -> int:
        return self.mapped(tokens) - self.mapped(self.boot_tokens if boot is None else boot)

    def map(self, tokens: int) -> int:
        return int(self.spans.set_spans(self.ptr, self._plan(tokens), now=True))

    def lift(self, tokens: int) -> None:
        """After the pages are mapped: hand out the slots of ``tokens``."""
        lim = self.slots(tokens)
        self.alloc.set_phase_limit(None if lim >= self.virtual else lim)
        if self.pool is not None:
            self.pool._pdflip_seat_keep = None if lim >= self.virtual else lim + 1
        self.tokens = int(tokens)

    def lower(self, tokens: int) -> Optional[str]:
        """BEFORE the pages go: no slot above the new limit may stay in use -- the tree's states there move down (or, a
        state whose host copy landed, are evicted from the device). None = lowered; else why not (nothing changed)."""
        lim = self.slots(tokens)
        if lim >= self.slots(self.tokens):
            self.tokens = int(tokens)
            return None
        if not self.alloc.set_phase_limit(lim):
            try:
                self.last_compact = self._run_compact(lim)
            except Exception as exc:  # noqa: BLE001 -- named; the anchors keep their pages
                return f"compaction below slot {lim} refused: {type(exc).__name__}: {exc}"
            if not self.alloc.set_phase_limit(lim):
                return f"a slot above {lim} is still in use after the compaction"
        if self.pool is not None:
            self.pool._pdflip_seat_keep = lim + 1
        self.tokens = int(tokens)
        return None

    def _run_compact(self, lim: int):
        if self._compact is not None:
            return self._compact(self.cache, self.alloc, lim)
        from flliper.srt.pdflip import d_seat_compact as C

        view = C.TreeView(self.cache)
        if view.kind is None:
            raise C.CompactRefused(view.why or "no tree")
        plan, why = C.plan_for(C.used_ids(self.alloc.slot_used), view.anchors(), lim)
        if plan is None:
            raise C.CompactRefused(why)
        res = C.execute(self.cache, self.alloc, view, plan)
        return res.moved, res.evicted
