# SPDX-License-Identifier: Apache-2.0
"""formhp_onecat_tier -- the tier module of a card whose profile is ``kernel_lib == "1cat"`` (the V100, sm70)
 (stage LA9, E2/E3/E5/E7).

What a 3080 does and a V100 cannot: the tier module of a Form B rank is a plain local ``FusedMoE`` whose ``quant_method`` is the NVFP4-Marlin method; the model loader reads this tier's
experts into it and ``process_weights_after_loading`` repacks them for Marlin (``modelopt_quant.py:2624`` ->
``marlin_utils_fp4.prepare_moe_nvfp4_layer_for_marlin_inplace``). Marlin has no sm_70 kernel (``marlin_utils.py:99``: ``device_capability < 80`` -> nothing), so a V100 member died there.
The card profile decides instead (``formhp_card_profile.CardProfile.tier_moe_method`` / ``build_tier_experts``):

  * :class:`OneCatTierMoEMethod` -- the ``quant_method`` the tier ``FusedMoE`` of a 1cat card gets (the seam is in ``fused_moe_triton/layer.py``, BEFORE ``get_quant_method``). It creates NO expert
    fields (the model loader's own expert tensors are vetoed by ``formhp_construct.routed_expert_needed`` for this profile) and repacks nothing.
  * :func:`build_onecat_experts` -- ONE ``formhp_v100_experts.make_experts`` after ``load_model`` (``formhp_construct.finish_tier_modules``): the card's own kernels, its own VRAM plan
    (``V100Experts`` measures what sits on the card and refuses a plan that does not fit), the experts of THIS rank's tier in arena-row order (``formhp_construct._layer_order``).
  * :class:`OneCatTierExperts` -- the ``TierExpertsFn`` (``formhp_worker_forward.TierExpertsFn``: slots = arena row, -1 = another tier) over that library, so the peer runtime
    (``construct_rank``, stage LA11) can drive it like ``MarlinTierExperts``. It translates the host's slots to expert ids with the library's own positional table (the library keeps its
    ``g2l`` for the swap ingest of stage LA12) and returns what ``MarlinTierExperts`` returns: fp32 ``[T, H]``, ``call_bf16*`` bf16.

Nothing here runs on a 3080 or the 5090: ``tier_moe_method`` answers ``None`` for ``kernel_lib == "sglang"`` and the stock path is untouched.
"""
from __future__ import annotations

import collections
import contextlib
import logging
import os
import re
import time
import types
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import torch

from flliper.srt.layers.moe import formhp_v100_copies as VC
from flliper.srt.layers.moe.formhp_arena_1cat import rows_at_once_on
from flliper.srt.layers.quantization.base_config import FusedMoEMethodBase

logger = logging.getLogger(__name__)

MARK = "FORMHP-TIER-MODULE"


class OneCatTierError(RuntimeError):
    """The 1cat tier module cannot be built / used -- named."""


class OneCatTierMoEMethod(FusedMoEMethodBase):
    """The ``quant_method`` of a tier ``FusedMoE`` on a 1cat card: no expert fields, no repack, no forward of the model's own.

    The experts of this card are NOT parameters of the model: ``finish_tier_modules`` loads them once, through the card's own library, from the checkpoint. The module keeps the attributes the
    construction and the logs read (``num_local_experts`` ... are the ``FusedMoE``'s own); a worker never runs the model's MoE forward (the exchange serves it, and after the detach the
    scheduler loop is gone), so ``apply`` is a named refusal -- a silent wrong answer would be the other choice."""

    uses_model_loader_for_experts = False

    def __init__(self, profile: Any = None):
        self.profile = profile

    def create_weights(self, layer: torch.nn.Module, num_experts: int, hidden_size: int, intermediate_size_per_partition: int, params_dtype: torch.dtype,
                       **extra_weight_attrs):
        layer._formhp_onecat = True
        layer._formhp_onecat_shape = (int(num_experts), int(hidden_size), int(intermediate_size_per_partition))

    def create_moe_runner(self, layer: torch.nn.Module, moe_runner_config: Any):
        return None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        return None

    def apply(self, layer: torch.nn.Module, dispatch_output: Any):
        raise OneCatTierError(
            f"{MARK}: the 1cat tier module of layer {getattr(layer, 'layer_id', '?')} has no model forward -- the experts of this card run through the exchange "
            "(formhp_onecat_tier.OneCatTierExperts), never through FusedMoE.forward")


def _log_sink(prefix: str = "") -> Callable[[str], None]:
    return lambda s: logger.info("%s%s", prefix, s)


def build_onecat_experts(model_dir: str, assignment: Dict[int, List[int]], device: Any, *, spare: Any = 0, decode_ladder: Optional[Sequence[int]] = None,
                         prefill_ladder: Optional[Sequence[int]] = None, prefill_graph: bool = True, log: Optional[Callable[[str], None]] = None,
                         make: Optional[Callable[..., Any]] = None, spare_booked: Any = None) -> Any:
    """ONE ``formhp_v100_experts.make_experts`` for this rank: ``assignment[L]`` = the expert ids of THIS tier on layer ``L`` in arena-row order, ``spare`` free rows per layer (0 until the
    swaps of stage LA12), the host's ladders. ``make`` is the injection point of tests."""
    if make is None:
        from flliper.srt.layers.moe import formhp_v100_experts as X

        make = X.make_experts
    kw: Dict[str, Any] = {"spare": ({int(k): max(0, int(v)) for k, v in spare.items()} if isinstance(spare, dict) else int(spare)),   # formhp-z2r4-1116: an int or a {layer: n} map (layer-wise headroom)
           "decode_ladder": sorted(int(b) for b in decode_ladder) if decode_ladder else None, "log": log or _log_sink("[v100x-tier] ")}
    if spare_booked is not None:   # formhp-central-1118 ll: the plan prices the booked homes, the arena gets the VA rows of ``spare``
        kw["spare_booked"] = ({int(k): max(0, int(v)) for k, v in spare_booked.items()} if isinstance(spare_booked, dict) else int(spare_booked))
    if not prefill_graph:
        kw["prefill_graph"] = False
    if prefill_ladder:
        kw["prefill_ladder"] = tuple(int(b) for b in prefill_ladder)
    return make(model_dir, assignment, device, **kw)


_MARGIN_RE = re.compile(r"margin (-?\d+) MiB")


def _behind(lib: Any) -> bool:
    """A table record's words to a V100 whose rows are the checkpoint's bytes (GGUF, EXL3) go behind the thread of its rounds: one copy a table, one event for everybody who leaves, nothing read back. Every other form
    of experts as it was measured: a copy a layer, waited for. (``FLLIPER_FORMHP_V100_ROWS_AT_ONCE=0``: neither.)"""
    return str(getattr(lib, "fmt", "")) in ("gguf", "exl3")


class OneCatTierExperts:
    """``TierExpertsFn`` over a ``formhp_v100_experts`` library (see the module docstring). ``slot_table`` is the library's positional table ``lib.experts[L]`` (index = arena row = the host's
    slot, -1 = a free row); the id of a row is read from it on the device, so the call stays capturable (an index_select + a where, no host sync)."""

    def __init__(self, lib: Any, *, decode_max_tokens: Optional[int] = None):
        self.lib = lib
        self.layers = sorted(int(L) for L in lib.experts)
        dev = lib.dev
        self._id_host: Dict[int, np.ndarray] = {}                 # v100-1224: what stands in the tables: a record writes only the layers that say something else now
        self._behind = _behind(lib)
        caps = getattr(lib, "cap", None) or {}
        for L in self.layers:
            ids = [int(e) for e in lib.experts[L]]
            # formhp-z2b2-1116 (boot d27339c3d0, TP4 "the arena owns an expert in row >= 34, the id table the graphs read has 34 rows"): the table is an ADDRESS the captured graphs
            # baked, so its shape is the arena's CAPACITY of the layer (``lib.cap[L]`` = layer_capacity(n, spare)), never the occupied length n -- a free row (peer headroom) is -1 until an
            # expert lands there, and ``refresh_ids`` then fills it in place without a shape change
            width = max(len(ids), int(caps.get(L, 0) or 0), 1)
            self._id_host[L] = np.array(ids + [-1] * (width - len(ids)), np.int32)
        #: the tables of all layers lie in one piece, in the layers' order
        self._ids = torch.tensor(np.concatenate([self._id_host[L] for L in self.layers] or [np.zeros(0, np.int32)]), dtype=torch.int32, device=dev)
        self._id_at = dict(zip(self.layers, np.cumsum([0] + [self._id_host[L].size for L in self.layers]).tolist()))
        self._id_table: Dict[int, torch.Tensor] = {L: self._ids[at:at + self._id_host[L].size] for L, at in self._id_at.items()}
        if decode_max_tokens is None:
            # formhp-v100cut-1118: the DECODE rounds of every rung of the library's own
            # decode ladder take the decode kernels (``decode_into``, grouped from min_t on), as the lean peer did for every R (formhp_v100_peer._round_body). The old
            # default 16 (partial()'s stage-chunk cut, LA9 4a099497b1) sent rungs 17..64 through ``_prefill`` -- a fixed per-layer cost: P2B42 rank 3 compute_ms
            # 4.7 at 16 rows, 22.1 at 24, 29.2 at 64 (lean peer 15.11.: 2.4 / 2.5 / 4.4); the 5090 waited for it every layer (bs8 4k round 46.8 -> 76.3 ms).
            wm = getattr(lib, "work_max", None)
            decode_max_tokens = int(getattr(wm, "T", 0) or 0) or None
        if decode_max_tokens is None:
            decode_max_tokens = getattr(lib, "DECODE_MAX_TOKENS", None)
        if decode_max_tokens is None:
            from flliper.srt.layers.moe import formhp_v100_experts as _X

            decode_max_tokens = _X.DECODE_MAX_TOKENS   # partial(): T <= 16 takes the decode kernels, more the prefill path
        self.decode_max_tokens = int(decode_max_tokens)

    def refresh_ids(self, layers: Sequence[int], owner: Dict[int, Any]) -> None:
        """formhp-einecode LA12 (plan E9): the row -> expert id table follows the arena's slot table after a COMMIT / release. IN PLACE (``copy_`` into the tensor the captured graphs read: the
        table is an address the graphs baked, never rebound), ordered on the caller's current stream (the round stream's boundary). ``owner[L]`` = ``V100Ingest.owner[L]`` (the expert id of
        every local row, -1 free); the table keeps its length: an owned row beyond it is a named error (the library was built for fewer rows than the arena owns)."""
        if not rows_at_once_on():
            return self._refresh_ids_each(layers, owner)
        new: Dict[int, np.ndarray] = {}
        for L in map(int, layers):
            own, was = np.asarray(owner[L]), self._id_host[L]
            if own.size == was.size and np.array_equal(own, was):
                continue
            if (own[was.size:] >= 0).any():
                raise OneCatTierError(f"{MARK}: layer {L}: the arena owns an expert in row >= {was.size}, the id table the graphs read has {was.size} rows")
            new[L] = np.full(was.size, -1, np.int32)
            new[L][:own.size] = own[:was.size]
        if new and self._behind:                                  # (as V100RawIngest's write_rows: a layer between them that is not concerned is written as it stands)
            self._id_host.update(new)
            a, b = self.layers.index(min(new)), self.layers.index(max(new))
            rows, at = np.concatenate([self._id_host[L] for L in self.layers[a:b + 1]]), self._id_at[self.layers[a]]
            VC.onto_card(self._ids[at:at + rows.size], rows)
        elif new:                                                 # v100-1224: all of them with one copy (V100Ingest.sync_g2l)
            up = torch.from_numpy(np.concatenate(list(new.values()))).to(next(iter(self._id_table.values())).device)
            for (L, row), t in zip(new.items(), up.split([r.size for r in new.values()])):
                self._id_table[L].copy_(t)
                self._id_host[L] = row

    def _refresh_ids_each(self, layers: Sequence[int], owner: Dict[int, Any]) -> None:
        """The way until 24.12.2026 (``FLLIPER_FORMHP_V100_ROWS_AT_ONCE=0``), kept to be measured against."""
        for L in layers:
            tbl = self._id_table[int(L)]
            n = int(tbl.shape[0])
            own = [int(x) for x in owner[int(L)]]
            if any(x >= 0 for x in own[n:]):
                raise OneCatTierError(f"{MARK}: layer {L}: the arena owns an expert in row >= {n}, the id table the graphs read has {n} rows")
            row = torch.full((n,), -1, dtype=torch.int32)
            k = min(n, len(own))
            row[:k] = torch.tensor(own[:k], dtype=torch.int32)
            tbl.copy_(row.to(tbl.device), non_blocking=False)
            self._id_host[int(L)] = row.numpy()

    # -- the translation (host slot -> expert id; -1 stays foreign)
    def ids_of(self, layer: int, slots: torch.Tensor) -> torch.Tensor:
        tbl = self._id_table[int(layer)]
        s = slots.to(torch.int64)
        n = int(tbl.shape[0])
        looked = tbl.index_select(0, s.reshape(-1).clamp(min=0, max=n - 1)).reshape(s.shape)   # index_select wants a vector: [T, k] slots -> [T, k] ids
        return torch.where(s >= 0, looked, torch.full_like(looked, -1)).to(torch.int32).contiguous()

    def _run(self, layer: int, h: torch.Tensor, slots: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        ids = self.ids_of(layer, slots)
        w = weights.to(torch.float32).contiguous()
        T = int(h.shape[0])
        if T == 0:
            return torch.zeros(0, int(h.shape[-1]), dtype=torch.float32, device=h.device)
        if T <= self.decode_max_tokens:
            return self.lib.decode_into(self.lib.work_for(T), int(layer), h, ids, w)   # the static work buffers: capturable per (layer, T); the caller copies out
        return self.lib._prefill(int(layer), h, ids, w)

    def __call__(self, layer: int, h: torch.Tensor, slots: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        return self._run(layer, h, slots, weights).clone()   # fp32 [T, H]; the work buffer is reused by the next call

    def call_bf16(self, layer: int, h: torch.Tensor, slots: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        return self._run(layer, h, slots, weights).to(torch.bfloat16).contiguous()

    def call_bf16_masked(self, layer: int, h: torch.Tensor, slots: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        return self.call_bf16(layer, h, slots, weights)   # weights already +0.0 on the -1 lanes: the library masks by id either way

    def call_own_masked(self, layer: int, h: torch.Tensor, slots: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """v100-1223: the pass's own FP32 sums, in its work buffer (the window sends them before the next one writes it). The put kernel rounds them on the way out: the rounding was a start of its own,
        7 us of a V100."""
        return self._run(layer, h, slots, weights)

    def call_add(self, layer: int, h: torch.Tensor, slots: torch.Tensor, weights: torch.Tensor, add: Any) -> torch.Tensor:
        raise OneCatTierError(f"{MARK}: call_add is the HOST window's fused total (shared expert + peer experts); a 1cat card is never the host")

    @staticmethod
    def margin_mib_of(lines: Sequence[str]) -> Optional[int]:
        """The ``margin N MiB`` of the library's own VRAM-plan line (``[v100x] VRAM plan ...``), None when not seen."""
        for ln in lines:
            if "VRAM plan" in ln:
                m = _MARGIN_RE.search(ln)
                if m:
                    return int(m.group(1))
        return None



# ---------------------------------------------------------------------------------------------------------------- LA12: the V100 member's swap data plane
SWAPS_ENV = "FLLIPER_FORMHP_V100_MEMBER_SWAPS"


def member_swaps_on(env: Optional[Dict[str, str]] = None) -> bool:
    """formhp-einecode LA12 (default ON): the V100 world members take part in the heat swaps. ``FLLIPER_FORMHP_V100_MEMBER_SWAPS=0`` = the LA11 state (STATIC seats,
    no data plane) -- the named bisect form, nothing else."""
    import os

    e = os.environ if env is None else env
    return str(e.get(SWAPS_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


#: nemochonk-1220 (v100 S1): the formats whose V100 MEMBER has a swap data plane -- :func:`build_onecat_swap_data` runs the NVFP4 ingest (formhp_arena_1cat.V100Ingest,
#: mb_mode payload: the host's Marlin payload converted on the card).
#: formhp-exl3-1121: a ONE-FORM format (EXL3, GGUF: the host's record is this card's arena row) swaps by payload too, through V100RawIngest.ingest_payload
MEMBER_SWAP_FORMATS = ("nvfp4", "exl3", "gguf")
#: nemochonk-1220 (v100): the RAW formats of the grouped TurboMind form whose member swaps in mailbox mode 'ckpt' -- the
#: external peer's way (formhp_v100_host.V100Join._swap_for): LAND reads the card's own checkpoint (formhp_arena_1cat_raw.V100RawIngest.ingest_checkpoint), PREPARE writes
#: the receipt header only and the HOST fills the UP payload from its own source (formhp_v100_host.format_up_source / install_up_fill)
MEMBER_CKPT_FORMATS = ("mxfp4", "fp8")


def _host_landing_refusal(model_dir: str, fmt: str) -> Optional[str]:
    """Why the HOST cannot land the experts a raw-format V100 member releases (None = it can) -- ``formhp_v100_host.raw_up_blocker`` read from the CHECKPOINT
    (``expfmt.entry._detect_full``: no boot state, the same answer on every rank at any time; the boot's ``expfmt.current()`` is set later on some ranks)."""
    try:
        from flliper.srt.expfmt import entry as _ee

        efmt, _ad, desc, _ev = _ee._detect_full(model_dir)
    except Exception as exc:  # noqa: BLE001 -- unreadable: the seat stays static, named
        return f"the checkpoint's expert format is not readable ({type(exc).__name__}: {str(exc)[:160]})"
    if efmt.name == "int4g128":
        return None
    if efmt.name != "grouped":
        return f"the boot's expert format is {efmt.name!r} (grouped / int4g128 expected for a {fmt} checkpoint)"
    from flliper.srt.expfmt.kernel_impl import marlin_grouped as _mg

    why = _mg.marlin_refusal(desc)
    return None if why is None else f"the host has no Marlin arena instance for {getattr(desc, 'key', desc)}: {why}"


def member_swaps_refusal(model_dir: str) -> Optional[str]:
    """Why a V100 member of THIS checkpoint takes no swaps although they are on (None = it takes them): NVFP4 (:data:`MEMBER_SWAP_FORMATS`) swaps by payload; a raw format of
    the grouped form (:data:`MEMBER_CKPT_FORMATS`) swaps in mailbox mode 'ckpt' when the host can land what the card releases (:func:`_host_landing_refusal`). Every rank derives
    the same answer from the same checkpoint (the planners agree on the STATIC seat). A checkpoint without a V100 selection: None (the library build names its own refusal)."""
    if not model_dir:
        return None
    try:
        from flliper.srt.layers.moe import formhp_v100_forms as _F

        if not _F.readable(model_dir):
            return None
        sel = _F.select_for_checkpoint(model_dir)
    except Exception:  # noqa: BLE001 -- the library's build names the selection's refusal
        return None
    if sel.format in MEMBER_SWAP_FORMATS:
        return None
    if sel.format in MEMBER_CKPT_FORMATS and getattr(sel, "form", "") == "grouped":
        why = _host_landing_refusal(model_dir, sel.format)
        if why is None:
            return None
        return (f"format {sel.format} (kind {getattr(sel, 'kind', '?')}): the member would swap in mailbox mode 'ckpt', but {why} -- the seat holds its planned experts "
                "for the boot (STATIC)")
    return (f"format {sel.format} (kind {getattr(sel, 'kind', '?')}, form {getattr(sel, 'form', '?')}): no member swap data plane for it (NVFP4 by payload, "
            f"{'/'.join(MEMBER_CKPT_FORMATS)} of the grouped form by 'ckpt') -- the seat holds its planned experts for the boot (STATIC)")


def member_ckpt_mode(model_dir: str, env: Optional[Dict[str, str]] = None) -> bool:
    """nemochonk-1220 (v100): the members of this checkpoint swap in mailbox mode 'ckpt' (a raw format of the grouped form, the host lands what they release)."""
    if not member_swaps_for(model_dir, env):
        return False
    try:
        from flliper.srt.layers.moe import formhp_v100_forms as _F

        return _F.select_for_checkpoint(model_dir).format in MEMBER_CKPT_FORMATS
    except Exception:  # noqa: BLE001
        return False


def member_swaps_for(model_dir: str, env: Optional[Dict[str, str]] = None) -> bool:
    """The member takes part in the heat swaps: :func:`member_swaps_on` AND its checkpoint's format has the member data plane (:func:`member_swaps_refusal`)."""
    return member_swaps_on(env) and member_swaps_refusal(model_dir) is None


def member_static_note(model_dir: str, env: Optional[Dict[str, str]] = None) -> Optional[str]:
    """Why the V100 members of this boot are STATIC seats for the planner (None = they take swaps): the switch (the LA11 state) or the format (:func:`member_swaps_refusal`)."""
    if not member_swaps_on(env):
        return f"{SWAPS_ENV}=0, the LA11 state; its arena swaps arrive with stage LA12 (plan E9)"
    return member_swaps_refusal(model_dir)


def _driver_stream(device: Any) -> Any:
    """The swap thread's OWN non-blocking stream made by the driver (``cuStreamCreate``): ``torch.cuda.Stream()`` hands out a pool of 32 round robin, and a swap stream that aliased the round
    stream would queue every LAND behind the idle armed wait (formhp_v100_peer.py:1717-1721). CUDA only."""
    import ctypes as C

    cu = C.CDLL("libcuda.so.1")
    h = C.c_void_p()
    rc = cu.cuStreamCreate(C.byref(h), 1)
    if rc != 0:
        raise OneCatTierError(f"{MARK}: cuStreamCreate(CU_STREAM_NON_BLOCKING) for the swap stream failed (rc {rc})")
    return torch.cuda.ExternalStream(int(h.value), device=device)


def attach_formstore(io: Any, ing: Any, ckpt: Optional[str], log: Callable[[str], None], card_name: Optional[str] = None) -> Optional[Any]:
    """formhp-formstore-1117: open this checkpoint's 1Cat FORM FILE for the card's arena io (``io.form``): a LAND of an expert with a record
    copies its bytes (pinned ring in host RAM, the NVMe file behind it) instead of converting the Marlin payload. Every reason it is NOT attached is one line
    (switch off, no file yet, a file of another checkpoint / geometry, an arena form without records); the LANDs then convert as before."""
    from flliper.srt.layers.moe import formhp_formstore as FS

    if not FS.on():
        log(f"FORMHP-FORMSTORE OFF ({FS.ENV_ON}=0): every LAND converts the Marlin payload")
        return None
    if ckpt is None or not hasattr(io, "form") or not callable(getattr(ing, "form_fields", None)) or not ing.form_supported():
        log("FORMHP-FORMSTORE not attached: no checkpoint path / an arena io or ingest without the form path (grouped form) -- LANDs convert")
        return None
    path = FS.default_path(ckpt, FS.FORM_ONECAT, f"i{int(bool(ing.form_geometry()['interleaved']))}")
    if not os.path.exists(path):
        log(f"FORMHP-FORMSTORE not attached: no 1Cat form file {path} (build it once: python -m flliper.srt.layers.moe.formhp_formstore_build {ckpt}) -- LANDs convert")
        return None
    try:
        table, _rb, _st = FS.record_layout(ing.form_fields())
        mib = FS.onecat_ring_mib(card_name)        # (354) per card NAME: the ring lies where the card's need is
        log(f"FORMHP-FORMSTORE 1cat ring of card {card_name or '?'}: {mib} MiB ({FS.ENV_ONECAT_MIB}={os.environ.get(FS.ENV_ONECAT_MIB, '') or 'unset'}; "
            "a number = every member, name:mib,name:mib = per card; formhp-onecat-ringsize-1129)")
        store = FS.FormStore(path, mib, form=FS.FORM_ONECAT, geometry=ing.form_geometry(), fields=table, fingerprint=FS.checkpoint_fingerprint(ckpt), log=log)
    except Exception as exc:  # noqa: BLE001 -- a refused file is named; the card serves with the conversion path
        log(f"FORMHP-FORMSTORE not attached: {type(exc).__name__}: {str(exc)[:240]} -- LANDs convert")
        return None
    why = ring_too_small_for_fixed(int(getattr(store, "n_slots", 0) or 0))
    if why:      # (354b) named at the boot, not found in the timings: Z1E05 booted v100b with 193 slots and its stage layer was "not loaded at the boot"
        log(f"FORMHP-FORMSTORE WARNING 1cat ring of card {card_name or '?'} TOO SMALL: {why}")
    io.form = store
    attach_marlin_formstore(io, ckpt, log)
    return store


def ring_too_small_for_fixed(n_slots: int) -> str:
    """formhp-onecat-ringsize-1129 (354b): '' when a 1Cat ring of ``n_slots`` records can carry the boot load of a stage layer that stands whole on
    the card (formhp_pf2b_v100fixed: groups of BATCH records, AHEAD groups read ahead, one more still held by its copy), else the reason.
    Z1E05 (5af9a121fe) 29.11., v100b with FLLIPER_FORMHP_FORMSTORE_1CAT_MIB=...v100b:512 = 193 slots: "V100FIXED BOOT rank 4 card=v100b:
    not loaded at the boot -- FormStoreError: a ring slot was handed out and never released", the stage cancelled every episode ("END2 ...
    why=cancel"), 125k took 39.4-42.7 s instead of 23.2-23.5 s."""
    try:
        from flliper.srt import formhp_pf2b_v100fixed as _vf

        need = int(_vf.BATCH) * (int(_vf.AHEAD) + 2)
    except Exception:  # noqa: BLE001 -- no stage module: nothing to check against
        return ""
    if int(n_slots) >= need:
        return ""
    return (f"{int(n_slots)} slots, the boot load of a whole stage layer needs {need} at once ({_vf.BATCH} records a group, {_vf.AHEAD} groups "
            "read ahead, one group held by its copy) -- the layer is then not loaded at the boot and the card's stage cancels its episodes; "
            "raise this card's share of FLLIPER_FORMHP_FORMSTORE_1CAT_MIB")


def attach_marlin_formstore(io: Any, ckpt: str, log: Callable[[str], None]) -> Optional[Any]:
    """formhp-formstore-1117 (B4): the MARLIN form file for this card's PREPARE (``io.form_up``): an expert that leaves the V100 is put into its UP slot as
    the host's own Marlin payload of it (a host-RAM copy) instead of the card's inverse conversion. Ring ``FLLIPER_FORMHP_FORMSTORE_MARLIN_MIB`` (1024
    per V100 member). Every reason it is not attached is one line; the PREPARE then exports on the card as before."""
    from flliper.srt.layers.moe import formhp_formstore as FS
    from flliper.srt.layers.moe import formhp_formstore_build as FB

    path = FS.default_path(ckpt, FS.FORM_MARLIN)
    if not os.path.exists(path):
        log(f"FORMHP-FORMSTORE marlin not attached: no Marlin form file {path} (python -m flliper.srt.layers.moe.formhp_formstore_build {ckpt} --form marlin) -- the PREPARE exports on the card")
        return None
    try:
        codec, table, _rb, _st = FB.marlin_codec_and_fields()
        mib = int(os.environ.get(FS.ENV_MARLIN_MIB, FS.MARLIN_MIB_DEFAULT) or FS.MARLIN_MIB_DEFAULT)
        store = FS.FormStore(path, mib, form=FS.FORM_MARLIN, geometry=FB.marlin_geometry(codec), fields=table, fingerprint=FS.checkpoint_fingerprint(ckpt), log=log)
    except Exception as exc:  # noqa: BLE001
        log(f"FORMHP-FORMSTORE marlin not attached: {type(exc).__name__}: {str(exc)[:240]} -- the PREPARE exports on the card")
        return None
    io.form_up = store
    return store


def build_onecat_swap_data(lib: Any, mailbox: Any, tier: int, seat: int, tier_map: Any, *, profile: Any, log: Optional[Callable[[str], None]] = None,
                           ingest_module: Any = None, stream_factory: Optional[Callable[[Any], Any]] = None, swap_data_cls: Any = None,
                           card_name: Optional[str] = None) -> Any:
    """formhp-einecode LA12 (plan E9): the V100 member's end of the swap data plane -- the SAME ``PeerSwapData`` a 3080 runs, over THIS card's arena behind the card profile's hook
    (``profile.arena_io``: ``OneCatArenaIO`` over ``V100Ingest``), exactly the steps of ``V100Peer`` (formhp_v100_peer.py:1683-1743): the ingest on the library, its ``warm()`` (every table a
    swap job needs is built ON the card before serving), the swap thread's own driver stream, the DOWN / UP device buffers of one mailbox slot, the dry LAND + PREPARE (``selftest``: loads
    every kernel of the swap path before a job's first launch). Returns the ``PeerSwapData`` (``.io.ing`` is the ingest). All collaborators injectable (CPU tests)."""
    lg = log or _log_sink("[v100-swap] ")
    # formhp-exl3-1121: a RAW-form library (the checkpoint's own rows in the arena: EXL3, GGUF, int4) lands and exports through the format-neutral
    # ingest (``formhp_arena_1cat_raw.V100RawIngest``: byte copies through the format's payload codec); the NVFP4 forms keep ``V100Ingest``.
    raw_form = str(getattr(lib, "form", "")) == "raw"
    fmt = str(getattr(lib, "fmt", "nvfp4") or "nvfp4")
    if swap_data_cls is None:
        from flliper.srt.layers.moe.formhp_swap_cascade import PeerSwapData as swap_data_cls
    if str(getattr(lib, "fmt", "nvfp4")) in MEMBER_CKPT_FORMATS:
        return _build_ckpt_swap_data(lib, mailbox, tier, seat, tier_map, profile=profile, log=lg, raw_module=ingest_module, stream_factory=stream_factory,
                                     swap_data_cls=swap_data_cls)
    if ingest_module is None:   # (a one-form format lands the host's payload through the format-neutral ingest)
        if raw_form:
            from flliper.srt.layers.moe import formhp_arena_1cat_raw as ingest_module
        else:
            from flliper.srt.layers.moe import formhp_arena_1cat as ingest_module
    dev = lib.dev
    ing_cls = getattr(ingest_module, "V100RawIngest", None) if raw_form else None
    ing = (ing_cls or ingest_module.V100Ingest)(lib, log=lg)
    ing.warm()
    stream = (stream_factory or _driver_stream)(dev) if torch.device(dev).type == "cuda" or stream_factory is not None else None
    nbytes = int(mailbox.codec.nbytes)
    buf_down = torch.empty(nbytes, dtype=torch.uint8, device=dev)
    buf_up = torch.empty_like(buf_down)
    ing.selftest(buf_down=buf_down, buf_up=buf_up, stream=stream)
    io = profile.arena_io(ingest=ing, stream=stream, mb_mode="payload", fmt=fmt, buf_down=buf_down, buf_up=buf_up, errors=(ingest_module.V100IngestError,))
    attach_formstore(io, ing, getattr(lib, "ckpt", None), lg, card_name=card_name)
    data = swap_data_cls(mailbox, types.SimpleNamespace(blocks={}), int(tier), int(seat), tier_map, arena_io=io)
    lg(f"FORMHP-SWAP PATH shared seat={int(seat)} arena={type(io).__name__} profile={getattr(profile, 'name', '?')} mb_mode=payload (PeerSwapData: the 3080's LAND / PREPARE / COMMIT; "
       "the host names the slot, a PAIR job lands in the card's device buffer)")
    return data


def _build_ckpt_swap_data(lib: Any, mailbox: Any, tier: int, seat: int, tier_map: Any, *, profile: Any, log: Callable[[str], None], raw_module: Any = None,
                          stream_factory: Optional[Callable[[Any], Any]] = None, swap_data_cls: Any = None) -> Any:
    """nemochonk-1220 (v100): the member's swap data plane for a RAW format of the grouped TurboMind form (MXFP4 / FP8, ``V100ExpertsTm``) -- the external
    peer's pieces in mailbox mode 'ckpt': ``formhp_arena_1cat_raw.V100RawIngest`` (LAND = ``ingest_checkpoint``: the card reads the expert from its own checkpoint through
    the load's own check, ``Mxfp4Spec.admit`` -- a cell an sm70 card may not hold is refused by name there), ``profile.arena_io(mb_mode="ckpt")`` (PREPARE = the receipt
    header; the host fills the UP payload from its own source, ``formhp_v100_host.install_up_fill``), the SAME ``PeerSwapData`` a 3080 runs. The mailbox slot is the host's
    layout (the codec vote: this card abstains, ``formhp_construct.StaticSeatNoCodec``); a DOWN payload is never read here. A dry LAND from the checkpoint into a free row
    (released again) loads the landing kernels before the first job."""
    if raw_module is None:
        from flliper.srt.layers.moe import formhp_arena_1cat_raw as raw_module
    dev = lib.dev
    ing = raw_module.V100RawIngest(lib, log=log)
    ing.warm()
    stream = (stream_factory or _driver_stream)(dev) if torch.device(dev).type == "cuda" or stream_factory is not None else None
    nbytes = int(mailbox.codec.nbytes)
    buf_down = torch.empty(nbytes, dtype=torch.uint8, device=dev)
    buf_up = torch.empty_like(buf_down)
    dry = _ckpt_dry_land(ing, stream, log)
    io = profile.arena_io(ingest=ing, stream=stream, mb_mode="ckpt", fmt=str(lib.fmt), buf_down=buf_down, buf_up=buf_up, errors=(raw_module.V100IngestError,))
    data = swap_data_cls(mailbox, types.SimpleNamespace(blocks={}), int(tier), int(seat), tier_map, arena_io=io)
    log(f"FORMHP-SWAP PATH shared seat={int(seat)} arena={type(io).__name__} profile={getattr(profile, 'name', '?')} mb_mode=ckpt fmt={lib.fmt} (PeerSwapData: LAND reads "
        f"this card's checkpoint, PREPARE = receipt, the host fills the UP payload from its own source; dry land {dry})")
    return data


def _ckpt_dry_land(ing: Any, stream: Any, log: Callable[[str], None]) -> str:
    """One expert from the checkpoint into a free row of the first layer that has one, released again: every kernel of the 'ckpt' LAND is loaded before a job.
    A refused expert (an admit refusal, an unreadable record) tries the next id; nothing landed = named, never a dead rank."""
    for L in getattr(ing.x, "layers", ()):
        if not ing.free_slots(L):
            continue
        tried = 0
        for e in range(int(ing.E)):
            if ing.local_of(L, e) is not None:
                continue
            tried += 1
            if tried > 8:
                break
            try:
                slot = ing.ingest_checkpoint(L, e, stream=stream)
                ing.release(L, e, stream=stream)
                if torch.device(ing.dev).type == "cuda":
                    torch.cuda.synchronize(ing.dev)
                ing.stats["ingest"] -= 1
                ing.stats["release"] -= 1
                return f"PASS (layer {L} expert {e} landed in row {slot} and released)"
            except Exception as exc:  # noqa: BLE001 -- the next id
                from flliper.srt.distributed.device_communicators.barlink_abort_gate import note_poison

                note_poison("formhp_onecat_tier dry land", exc)
                log(f"FORMHP-SWAP ckpt dry land: layer {L} expert {e} refused ({type(exc).__name__}: {str(exc)[:160]}) -- next id")
        return f"NONE (layer {L}: {tried} ids refused)"
    return "SKIPPED (no free row: the arena was born full -- the first LAND loads the kernels)"


#: (221) what THIS process's seat built (one V100 a process): read by the stage service for its reply to the host
_LEND: Dict[str, Any] = {}


def member_geometry() -> Optional[Dict[str, Any]]:
    """The geometry dict of this process's V100 member seat (``vram.geometry`` of its reply); None = no lender was built here (a 3080, the 5090, a static seat)."""
    g = _LEND.get("geometry")
    return dict(g) if isinstance(g, dict) else None


def _yield_attach(lend: Any, geo: Dict[str, Any], ing: Any, form_fn: Optional[Callable[[], Any]], dev: Any, card: int, lg: Callable[[str], None],
                  stream_fn: Optional[Callable[[], Any]] = None) -> None:
    """formhp-pf2b-v100yield-1126 (246): the residents of a lent tail may YIELD for a PF2b episode -- the lender gets its ``yielder`` (release + home over THIS ingest and the
    card's 1Cat form store) and the geometry says so to the host (``"yield": 1``). Named when it does not: the host then empties a tail through the cascade as before."""
    try:
        from flliper.srt import formhp_pf2b_v100yield as _VY

        if not _VY.on():
            lg(f"{_VY.MARK} card {int(card)} OFF ({_VY.ON_ENV}=0): a lent tail is emptied by the cascade's jobs, as before")
            return
        if form_fn is None or form_fn() is None:
            lg(f"{_VY.MARK} card {int(card)} OFF: no 1Cat form store on this card's arena (the residents would have no form copy to come home from) -- a lent tail is "
               "emptied by the cascade's jobs, as before")
            return
        lend.yielder = _VY.TailYield(ing, form_fn, dev, log=lg)
        lend.yielder.stream_fn = stream_fn          # formhp-pf2b-v100home-stream-1128 (320): the way home copies on the arena io's landing stream
        _VY.register_card(lend.yielder, ing)        # formhp-pf2b-bootroom-1128 (307): the boot capture takes its room from the same residents
        try:      # formhp-pf2b-v100fixed-ahead-1128 (314): the LEND asks the episode's stage layers into the form ring (read lazily: the boot spec comes later)
            from flliper.srt import formhp_pf2b_compute_1cat as _C1

            lend.yielder.ahead_keys_fn = _C1.episodic_ahead_keys
            # formhp-pf2b-v100lend-preload-1128 (323): the episode's own stage layers start loading when the LEND is done (the arena io's
            # landing stream, as the ARM's build uses it); what no ARM took over goes before a RETURN maps the rows again
            _y = lend.yielder
            _y.after_lend_fn = lambda: _C1.lend_preload(_y.ing, _y.form_fn(), dev, stream_fn() if callable(stream_fn) else None)
            _y.before_return_fn = lambda: _C1.early_drop(dev)
        except Exception:  # noqa: BLE001 -- the residents' pre-read, as before
            pass
        geo["yield"] = 1
        lg(f"{_VY.MARK} card {int(card)} ON: the residents of a lent tail give their slots up at the LEND and come home at the RETURN from the card's own form copies "
           "(no cascade job, no table change)")
    except Exception as exc:  # noqa: BLE001 -- named: the card lends as before
        lg(f"FORMHP-PF2B-V100YIELD card {int(card)} OFF: {type(exc).__name__}: {str(exc)[:160]}")


def build_onecat_lend(lib: Any, ing: Any, tier: int, card: int, *, profile: Any = None, log: Optional[Callable[[str], None]] = None, rows_lib: Any = None,
                      form_fn: Optional[Callable[[], Any]] = None, stream_fn: Optional[Callable[[], Any]] = None) -> Dict[str, Any]:
    """formhp-onecat-lend-1125 (221): the V100 MEMBER's release lender -- ``V100Peer._build_lend`` (formhp_v100_peer.py, v100lend-peer-1110) for the seat of the one-code form.

    The mechanism exists and ran on the device
    with the EXTERNAL V100 partner (boots hf5 / hf6z, 12.-13.11.): the arena lies on ONE VMM reservation ("FORMHP-V100-VMM ON ... an episode un-maps the lent tails' chunks"), the peer builds a
    ``ReleaseLend`` over it and reports its geometry in the join answer; the host's household reads the lendable ceiling from that geometry. The member seat built neither: Z1D24 (66e57a5681)
    "FORMHP-PEER-ROWS HOST card=3 lendable_mib=0 lend_ok=False", no ON / OFF line of rank 3 / 4. Here, the same steps: the library's ``vmm_geometry()``, the card profile's verdict on the backend,
    ``ReleaseBackend`` + ``ReleaseLend`` (guard = THIS ingest's slot states), ``register_release`` -- ``formhp_peer_rows.apply`` (PeerControl's ROWS record) then dispatches to it -- and the
    geometry for the host in the member's EXISTING reply (``member_geometry`` -> formhp_pf2b_stagesvc._member_vram_start puts it into ``vram.geometry`` of
    ``formhp-pf2b-member-r<rank>.json``; a member has no join). Never raises: a seat that cannot lend says so by name and lends nothing.
    -> {"geometry": dict, "lend": ReleaseLend | None}."""
    import importlib

    from flliper.srt import formhp_peer_release as _rel

    lg = log or _log_sink("[v100-lend] ")
    none = lambda why: {"v": 2, "backend": "none", "why": str(why)}       # noqa: E731
    lend = None
    try:
        geo = lib.vmm_geometry() if hasattr(lib, "vmm_geometry") else none("this expert form has no VMM arena")
        if not _rel.member_lend_on():
            geo = none(f"{_rel.MEMBER_ENV}=0")
        if geo.get("backend") == "release" and profile is not None and getattr(profile, "arena_backend", "release") != "release":
            geo = none(f"card profile {getattr(profile, 'name', '?')} lends by '{profile.arena_backend}', not by release")
        if geo.get("backend") == "release" and ing is None:
            geo = none("no swap lane (static experts): no slot table for the lend guard")
        if geo.get("backend") == "release":
            R = rows_lib if rows_lib is not None else importlib.import_module("flliper.srt.formhp_peer_rows")
            rows = {int(L): lib.field_rows(L) for L in lib.layers}
            rows = {L: r for L, r in rows.items() if r}
            vm = lib.vmm
            backend = R.ReleaseBackend(vm.arena, {f: (vm.va(f), vm.offsets[f], vm.sizes[f]) for f in vm.sizes}, demand=bool(getattr(vm, "demand", False)),
                                       events=getattr(vm, "event", None))
            lend = R.ReleaseLend(backend, {L: (0, R.SimpleLayout(r)) for L, r in rows.items()}, int(tier), ing,
                                 layers={int(a): (int(b), int(c)) for a, b, c in geo["layers"]}, nsh=int(geo["nsh"]),
                                 per_sub_vmm={f: int(d["per_sub"]) for f, d in geo["fields"].items() if d["vmm"]}, logf=lg)
            R.register_release(lend, int(tier))
            _yield_attach(lend, geo, ing, form_fn, getattr(lib, "dev", None), int(card), lg, stream_fn=stream_fn)
            lg(f"FORMHP-PEER-ROWS V100 member card {int(card)} tier {int(tier)} ON: backend=release, {len(rows)} layer(s), granule {int(geo['granule']) >> 10} KiB, expert "
               f"{geo['expert_bytes']} B, {int(vm.arena.backed_bytes) >> 20} MiB backed on the fixed VMM reservation (demand={int(bool(getattr(vm, 'demand', False)))}) -- a ROWS LEND "
               "takes the lent tails out of the arena, RETURN gives them back at the same address; guard = the ingest's slot states (formhp-onecat-lend-1125)")
        else:
            lg(f"FORMHP-PEER-ROWS V100 member card {int(card)} tier {int(tier)} OFF: geometry.backend=none ({geo.get('why')}) -- this card lends no room")
    except Exception as exc:  # noqa: BLE001 -- named: the seat lends nothing, the boot goes on
        geo, lend = none(f"the lender did not build ({type(exc).__name__}: {str(exc)[:160]})"), None
        lg(f"FORMHP-PEER-ROWS V100 member card {int(card)} tier {int(tier)} OFF: {geo['why']} -- this card lends no room")
    _LEND.update(geometry=dict(geo), lend=lend, card=int(card), tier=int(tier))
    return {"geometry": geo, "lend": lend}


class OneCatCommitHooks:
    """formhp-einecode LA12 (plan E9; port of R3b, f817b1bbf9 ``V100ControlHooks.pre_commit`` / ``post_cells`` onto the member rank): the V100's steps of a COMMIT as the hooks of
    ``PeerControl.commit_hooks``.

    ``pre_commit(seq, cells, job)`` TAKES THE PLACE of ``data.commit`` (bytes first): the map's own guards (``check_row_bound`` / ``check_cpu_rows``, before a byte lands), then the incoming
    experts this card does not hold yet are committed through ``PeerSwapData.commit`` (from the job's staged / DOWN rows); a refusal returns ``(why, (layer, expert, capacity, held))``
    and PeerControl answers NACK_FP and applies nothing. The plan (it needs the tables as they were BEFORE the cells) is kept for ``post_cells``: the arena's g2l follows the new map
    (``V100Ingest.sync_g2l``), the outgoing experts' rows are released, and the row -> id table the captured graphs read is refreshed IN PLACE
    (``OneCatTierExperts.refresh_ids``) -- all ordered on the caller's current stream, behind every round launched so far. One record at a time (the host keeps one outstanding).
    NOT ported (decode only, named): the prefill-mirror tiers (``pf_tiers``) and the orphan release of a dropped job (R3c ``pre_record``)."""

    def __init__(self, data: Any, adapter: Any, tier_map: Any, tier: int, *, log: Optional[Callable[[str], None]] = None):
        self.data, self.adapter, self.tier_map, self.tier = data, adapter, tier_map, int(tier)
        self.ing = data.io.ing
        self.log = log or _log_sink("[v100-swap] ")
        self._plan: Optional[Dict[str, Any]] = None
        self.stats = {"committed_in": 0, "released": 0, "refused": 0}
        self._behind = _behind(getattr(self.ing, "x", None))
        if self._behind:
            self.ing.onto_card = VC.onto_card
        data._hooks = self                                        # (formhp_v100_copies: who is missing is read again at a round boundary)

    def _tier_np(self) -> Any:
        if self._behind and rows_at_once_on():
            return VC.tables(self.tier_map)[0]                    # (the map's own copy in host memory: every edit writes both, and the ack's digest is its)
        return self.tier_map.tier_of.detach().cpu().numpy()

    def _detail(self, L: int, e: int) -> Any:
        sta = self.ing.state.get(int(L))
        held = int((sta != 0).sum()) if sta is not None else 0
        return (int(L), int(e), int(self.ing.cap.get(int(L), 0)), held)

    def stood(self, ms: float) -> None:
        """The card's rounds came to a boundary and its lane was in the middle of its loads: how long they stood there."""
        VC.stood(self.data, ms)

    def pre_commit(self, seq: int, cells: Any, job: int) -> Any:
        import numpy as np

        from flliper.srt.layers.moe.formhp_control import CELL_WORDS, FormhpControlError, check_cpu_rows, check_row_bound, dedupe_last

        self._plan = None
        last = dedupe_last(np.asarray(cells, np.int32).reshape(-1, CELL_WORDS))
        check_row_bound(self.tier_map, last)
        check_cpu_rows(last)
        tier_of = self._tier_np()
        incoming, outgoing, need, early = [], [], [], []
        t0 = time.perf_counter()
        layer, expert, to = last[:, 0].astype(np.int64), last[:, 1].astype(np.int64), last[:, 2]
        ls, li = np.unique(layer, return_inverse=True)
        lies = VC.places(self.ing, ls, tier_of.shape[1])[li, expert]     # (one look instead of one an expert; most cells of a record are other cards')
        comes, goes = (to == self.tier) & (tier_of[layer, expert] != self.tier), (to != self.tier) & (lies >= 0)
        #: qwen-1224 (formhp_v100_copies): a record releases who LIVED here; a copy is the lane loader's, on its way or whole, whatever card the record names for the expert. Who enters lies in the row the record
        #: names, or his bytes come with the record, or the record is refused by name (``PeerSwapData.commit``: "no DOWN slot carries its bytes") -- the windows ask by row, an empty one says nothing.
        for i in np.flatnonzero(comes | goes).tolist():
            row, L, e, at = last[i], int(layer[i]), int(expert[i]), int(lies[i]) if lies[i] >= 0 else None
            if comes[i]:
                incoming.append((L, e))
                if at is None or int(at) != int(row[3]):
                    if at is None and VC.is_copy(self.data, L, e, int(row[3])):
                        VC.strike(self.data, L, e)                   # a word without bytes is no copy
                        self.stats["stale_copies"] = self.stats.get("stale_copies", 0) + 1
                    need.append(row)
                elif (L, e) in VC.coming(self.data):
                    if VC.came_to_nothing(self, L, e):
                        need.append(row)
                    else:
                        early.append((L, e))
            elif not VC.is_copy(self.data, L, e, at):
                outgoing.append((L, e))
        VC.clock(self.data, (time.perf_counter() - t0) * 1e3, "who comes and goes")
        if need:
            try:
                self.data.commit(np.asarray(need, np.int32).reshape(-1, CELL_WORDS), int(job))
                self.stats["committed_in"] += len(need)
            except Exception as exc:  # noqa: BLE001 -- a refusal is the WHOLE record's NACK; anything else is a defect and raises
                if not (isinstance(exc, FormhpControlError) or getattr(exc, "swap_refusal", False)):
                    raise
                if not VC.bring(self, need, f"table record {seq} (COMMIT job {job}): {exc}"):       # A refusal must not end the server -- the card reads them itself
                    self.stats["refused"] += 1
                    return (f"table record {seq} (COMMIT job {job}): {exc}", tuple(getattr(exc, "detail", None) or self._detail(int(need[0][0]), int(need[0][1]))))
        self._plan = {"seq": int(seq), "job": int(job), "layers": ls.tolist(), "incoming": incoming, "outgoing": outgoing, "early": early, "at": time.perf_counter()}
        return None

    def post_cells(self, seq: int, cells: Any, job: int) -> None:
        plan, self._plan = self._plan, None
        if plan is None or plan["seq"] != int(seq):
            raise OneCatTierError(f"{MARK}: COMMIT record {seq}: post_cells without its pre_commit plan (plan of record {None if plan is None else plan['seq']})")
        VC.clock(self.data, (time.perf_counter() - plan["at"]) * 1e3, "its cells into the map")
        dev = self.ing.dev
        st = torch.cuda.current_stream(dev) if torch.device(dev).type == "cuda" else None
        if plan["early"]:
            VC.behind_its_bytes(self, plan["early"], int(seq))
        t0 = time.perf_counter()
        with torch.cuda.stream(st) if st is not None else contextlib.nullcontext():
            self.ing.sync_g2l(plan["layers"], self._tier_np(), self.tier, stream=st)
            who = [(L, e) for L, e in plan["outgoing"] if self.ing.local_of(L, e) is not None]
            if self._behind and rows_at_once_on():
                self.ing.release_all(who, stream=st)
            else:
                for L, e in who:
                    self.ing.release(L, e, stream=st)
            self.stats["released"] += len(who)
            for L, e in plan["incoming"] + plan["outgoing"]:
                VC.strike(self.data, L, e)                       # the book has no word about a home, none about who left
            if self.data.__dict__.get("_bytes") is not None:     # (who came last is looked at first: formhp_v100_bytes)
                self.data.__dict__.setdefault("_came", collections.deque(maxlen=512)).extend(plan["incoming"])
            self.adapter.refresh_ids(plan["layers"], self.ing.owner)
        VC.clock(self.data, (time.perf_counter() - t0) * 1e3, "both tables onto the card" + ("" if rows_at_once_on() else ", one expert after the other"))
        t0 = time.perf_counter()
        miss = VC.gap(self.ing, *VC.tables(self.tier_map), self.tier, plan["layers"])
        VC.clock(self.data, (time.perf_counter() - t0) * 1e3, "tables against rows")
        if miss:
            new = [m for m in miss if (m[0], m[1]) in set(plan["incoming"])]
            if new:
                raise OneCatTierError(f"{MARK}: COMMIT record {seq} (job {job}) routes {len(new)} expert(s) to rows of this card without their bytes: {VC.names(new)} -- every sum from here on would silently "
                                      "lack them")
            self.stats["missing"] = self.stats.get("missing", 0) + len(miss)
            self.log(f"{VC.MARK} MISSING behind record {seq}: {VC.names(miss)} -- their share was in no sum")
            VC.mend(self, f"record {seq}")
