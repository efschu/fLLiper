"""formhp_arena_1cat -- the ARENA of the sm70 / 1Cat card profile: single experts into / out of the arena of a V100 partner card (S7 groundwork: V100 swaps).

formhp-einecode-s5a-1110 (E): this is the former V100 ingest module, MOVED into the profile (the Marlin -> 1Cat conversion has no 3080 twin: a Marlin
arena copies bytes). The shared LAND / PREPARE / COMMIT data plane is ``formhp_swap_cascade.PeerSwapData``; :class:`OneCatArenaIO` at the END of this file is the hook
(``PeerSwapData.arena_io``, ``formhp_card_profile.arena_io``) that drives this card's ingest from it -- the host-named slot, a named refusal where the card has no
spare row. Until the V100Peer calls PeerSwapData (open) the peer drives :class:`V100Ingest` itself.


STANDALONE like ``formhp_v100_experts.py`` (the V100 peer runs under ``nvv`` in /opt/flliper/v100 where flliper cannot be
imported). It works on a LIVE ``V100Experts`` instance and takes every building block from THAT instance's module (the
functions' ``__globals__``: ``_unpack_codes``, ``_bad_codes``, ``load_layer_raw``, the shape constants), so the sibling is never
loaded a second time. The Marlin layout functions come from ``layers/quantization/nvfp4_expert_layouts.py`` (pure torch): imported
normally where flliper exists, else loaded by file path (:func:`load_layouts_lib`).

TRANSFER FORMAT (what the Form B swap moves today, see the S7 draft): the swap payload of
one expert is the MARLIN form -- ``formhp_swap_cascade.MarlinPayloadCodec`` (fields w13 / w2 / s13 / s2 / gs13 / gs2 in
``MARLIN_FIELDS`` order, each 64-byte aligned, then two exact fp32 global scales, NaN = none). The 5090 writes it straight into a
3080's spare slot (formhp_swap_direct, DOWN) and reads it straight out of a 3080's slot (UP); CPU rows (ggml) are converted to /
from it on the 5090. A V100 cannot hold Marlin (no sm_80 kernel), so its arena keeps the checkpoint codes in the 1Cat layout and
this module converts on the V100:

  * ingest:  Marlin payload  --(exact inverse permutation, nvfp4_expert_layouts' gather tables)-->  checkpoint form
             checkpoint form --(1Cat ``nvfp4_sm70_prepare`` per shard, raw e4m3 codes, fp32 globals)-->  free arena slot
  * export:  arena slot --(measured inverse of ``nvfp4_sm70_prepare`` / of the scale permutation)--> checkpoint form
             checkpoint form --(``nvfp4_expert_layouts.native_to_marlin``)--> Marlin payload (+ exact fp32 sidecar)

Every step is a permutation of nibbles / bytes; the global scales travel as the exact fp32 sidecar. A Marlin payload WITHOUT a
finite exact sidecar (only the bf16-rounded global) is refused by name: the V100 would store a global that is not the checkpoint's
(weights and scales as in the checkpoint). No fp16 scale is stored -- the prepared fp16 scales of 1Cat exist only
transiently for check (c).

SLOTS. ``V100Experts`` lays the layers out back to back (layer L = local slots ``0 .. cap_L-1`` at ``off_L``; its [512]-sub-slot
view runs into the next layer). ``cap_L`` = the room up to the next layer's offset (today exactly the loaded count; the LAST layer
has the tail pad of its 512-view, i.e. 128), capped at 128. A local slot is FREE (no owner), LANDED (written + checked, ``g2l``
does not route to it) or LIVE (``g2l[L, e] = local``). Life cycle, the 3080 peers' pattern (formhp_control KIND_LAND / KIND_COMMIT,
``formhp_swap_cascade.PeerSwapData``):

  * LAND:    :meth:`V100Ingest.ingest_*` writes all four sub-slots of a FREE local slot (no round routes to it), checks them
             (check (c) per expert: e4m3 codes the raw fast path can carry, 1Cat's prepared fp16 scales == fp16(code x global),
             prefill and decode expansions bit-equal), ONE host sync, state LANDED. A failed check frees the slot and raises.
  * COMMIT:  :meth:`publish` (or :meth:`sync_g2l` from the peer's tier map) = ONE int32 store into ``g2l`` on the compute
             stream, after the slot's bytes: a round sees either -1 (the expert is foreign, contributes 0) or the complete
             expert, never half of one. It must coincide with the HOST's table flip (the host sends all ten ids to every
             peer and each peer masks by its g2l: a V100 g2l that routes e while the host still counts e elsewhere doubles e).
  * release: :meth:`release` = g2l -1 on the compute stream + an event there; the slot is FREE, and a later ingest into it waits
             for that event (rounds launched before the release may still read it -- PeerSwapData._flip_ev).

``V100Experts.experts[L]`` stays POSITIONAL (index = local slot) with -1 for a free slot below the highest used one: the peer's
``_sync_g2l`` must skip e < 0 (or call :meth:`sync_g2l`), see the S7 draft §2.
"""
from __future__ import annotations

import contextlib
import importlib.util
import os
import re
import sys
import threading
import time
import types
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
QUANT_DIR = os.path.normpath(os.path.join(HERE, "..", "quantization"))

PROJ = ("gate_proj", "up_proj", "down_proj")
PARTS = ("weight", "weight_scale", "weight_scale_2")
#: LOST = a LAND has failed half way, and nobody can say when its copies are through: the slot is nobody's until the next start
FREE, LANDED, LIVE, LENT, LOST = 0, 1, 2, 3, 4
#: formhp-nospare-b5-1113 (NS4B5): ``OneCatArenaIO._row_for`` answers this instead of a row when a PAIR cell has no free row and the device buffer takes it
STAGE = -2
#: formhp-nospare-b5-1113 (NS5B5): the NACK detail word 'held' of a LAND refused for the SIZE of the device buffer (== ``formhp_swap_cascade.LAND_STAGE_NACK``; this file imports no flliper)
STAGE_NACK = 0xFFFD   # v100lend-peer-1110: LENT = the slot's rows are un-mapped (lent to a PF2b episode): nothing may write or read it
#: v100-1224: a table record's layers in one step, and only the rows that say something else now go to the card, with one copy. 0 = the way before: every layer the record names, one expert after
#: the other, two copies a layer. Read at every record: it may change while the server runs.
ROWS_AT_ONCE_ENV = "FLLIPER_FORMHP_V100_ROWS_AT_ONCE"


def rows_at_once_on() -> bool:
    return str(os.environ.get(ROWS_AT_ONCE_ENV, "1")).strip().lower() not in ("0", "false", "no", "off")


def stands(ing: Any) -> np.ndarray:
    """What stands in the card's table [layers, experts]: read once, then kept by every writer of it (all of them are in this class)."""
    if ing._g2l_host is None:
        ing._g2l_host = np.array(ing.x.g2l.cpu().numpy(), np.int32)
    return ing._g2l_host


def write_rows(ing: Any, ls: List[int], tier_of: np.ndarray, tier: int) -> None:
    """These layers of the card's table expert -> local row, from the host's books: whoever lies here (LANDED / LIVE) and whom the map gives this card stands in it with his row and is LIVE, whoever lies here and
    lives elsewhere is LANDED, everybody else is -1. The rows that differ from what stands on the card go there, on the current stream."""
    own, sta, n = np.concatenate([ing.owner[L] for L in ls]), np.concatenate([ing.state[L] for L in ls]), np.array([ing.owner[L].size for L in ls])
    at, first = np.repeat(np.arange(len(ls)), n), np.cumsum(n) - n                    # of every slot: its layer, and where that layer begins
    i = np.flatnonzero(((sta == LANDED) | (sta == LIVE)) & (own >= 0))
    mine = tier_of[np.asarray(ls)[at[i]], own[i]] == int(tier)
    rows, m, want = np.full((len(ls), int(ing.E)), -1, np.int32), i[mine], np.where(mine, LIVE, LANDED)
    rows[at[m], own[m]] = m - first[at[m]]
    for k in np.flatnonzero(sta[i] != want).tolist():
        ing.state[ls[at[i[k]]]][i[k] - first[at[i[k]]]] = want[k]
    li = [ing.x.li[L] for L in ls]
    host = stands(ing)
    new = np.flatnonzero((rows != host[li]).any(1)).tolist()
    if new:
        for k, t in zip(new, torch.from_numpy(rows[new]).to(ing.dev)):
            ing.x.g2l[li[k]].copy_(t)
            host[li[k]] = rows[k]


def codec_lib():
    """formhp-einecode-s5a-1110 (E): ``formhp_swap_codec`` -- THE byte layout of a swap payload, the one the host and the 3080s use (``formhp_swap_cascade``
    re-exports it). A member of the flliper package takes the package module (one object); loaded by path (the V100 peer, ``python -I``) the host's own
    instance when this process has one (``sys.modules``, the lean hull imported ``formhp_swap_cascade``: never an import from here), else the file by path.
    The leaf imports no flliper, so the emergency start path (no package) still has the layout."""
    if "C" in _CODEC:
        return _CODEC["C"]
    if __name__.startswith("flliper."):
        from . import formhp_swap_codec as C
    else:
        C = sys.modules.get("flliper.srt.layers.moe.formhp_swap_codec") or sys.modules.get("formhp_swap_codec")
        if C is None:
            C = _load_file("formhp_swap_codec", os.path.join(HERE, "formhp_swap_codec.py"))
    _CODEC["C"] = C
    return C


_CODEC: Dict[Any, Any] = {}


class V100IngestError(RuntimeError):
    """Every refusal of the ingest, by name (layer, expert, what)."""


def exact_table_on() -> bool:
    """formhp-relocfast-1109: the checkpoint's exact fp32 global pairs as a per-layer table on this card's ingest (default ON).
    Boot 230v7x2 (09.11.): every 5090 -> V100 LAND of a room 'out' job came with the exact pair [nan, nan] (a Marlin arena keeps only
    the bf16-processed global) and was landed from the CHECKPOINT -- safe_open + 9 tensor reads + a pageable H2D per expert on the
    swap thread, 35-97 ms per expert (r3/r4: 193 experts in 11-19 s) while the PREPARE (export) of the same card runs at 3-4 ms per
    expert. The payload's codes / block scales are the checkpoint's bit for bit; only the two fp32 globals were missing. With the
    table the LAND takes the payload's fields + the checkpoint's own globals (read once per layer: ``weight_scale_2`` only) and
    the payload path (``marlin_to_checkpoint``). ``FLLIPER_FORMHP_V100_EXACT_TABLE=0`` = the per-expert checkpoint landing."""
    return os.environ.get("FLLIPER_FORMHP_V100_EXACT_TABLE", "1").strip().lower() not in ("0", "false", "off", "no")


def stage_on() -> bool:
    """formhp-nospare-b5-1113 (NS4B5): a
    PAIR LAND on a V100 that finds no FREE row converts the incoming expert into a small DEVICE buffer (arena-shaped, outside the arena) instead of being refused, and the COMMIT copies
    the checked bytes device to device into the home of the expert that leaves. Needs the in-place switch (``FLLIPER_FORMHP_SWAP_INPLACE``, default ON) and
    ``FLLIPER_FORMHP_V100_STAGE`` (default ON). Read as environment variables (this file runs without the flliper package on a V100 peer)."""
    def on(name: str) -> bool:
        return os.environ.get(name, "1").strip().lower() not in ("0", "false", "off", "no")

    return on("FLLIPER_FORMHP_SWAP_INPLACE") and on("FLLIPER_FORMHP_V100_STAGE")


def land_nosync_on() -> bool:
    """formhp-v100landnosync-1110 (T0.3): a V100 LAND job WITHOUT a host sync per expert (default ON).
    Stand 10.11.: ``ingest_native`` checked every landed expert with its own ``bad.cpu().tolist()`` -- measured 3.9 / 5.0 ms per expert
    WITH that one sync per expert, while the write itself of the same expert runs in the same order of magnitude. The job mode
    (``begin_job`` / ``end_job``) keeps each expert's check flags on the card, collects them over the whole job and evaluates them
    ONCE at the job end: one host sync per job instead of one per expert. ``FLLIPER_FORMHP_V100_LAND_NOSYNC=0`` = the old per-expert
    sync; without ``begin_job`` every LAND keeps the old path anyway."""
    return os.environ.get("FLLIPER_FORMHP_V100_LAND_NOSYNC", "1").strip().lower() not in ("0", "false", "off", "no")


def land_block_on() -> bool:
    """formhp-z2r5-1116 (Z2R-5): a LAND run lands in BLOCKS of G experts of one layer -- ONE host->card
    copy of the block's mailbox rows, the exact-pair decision, the Marlin -> checkpoint conversion, the SM70 write and check (c) as batched torch ops, ONE slot claim and ONE
    slot-list sync per block instead of per expert (default ON, new feature). The bytes landed are the old path's, bit for bit (a test lands the same experts both
    ways and compares the arena). ``FLLIPER_FORMHP_V100_LAND_BLOCK=0`` = the expert-by-expert path. A block that raises something other than a named refusal is NOT silent: it is
    given back, logged by name (``V100-LAND-BLOCK FALLBACK``) and the same experts land the old way."""
    return os.environ.get("FLLIPER_FORMHP_V100_LAND_BLOCK", "1").strip().lower() not in ("0", "false", "off", "no")


#: formhp-z2r5-1116: experts per block (``FLLIPER_FORMHP_V100_LAND_BLOCK_N``). Memory is the bound, not launches: the block buffer is G x the mailbox slot stride and the batched
#: conversion holds ~LAND_BLOCK_TRANSIENT_MIB_PER_EXPERT of torch temporaries per expert -- BOTH are booked by the plan (``land_block_book_mib``; ``formhp_plan.v100_member_posts_mib`` and
#: ``formhp_v100_experts.vram_plan`` book the same figure), so G is a booked number, never a free knob of the arena.
LAND_BLOCK_DEFAULT_N = 2
LAND_BLOCK_MAX_N = 8
#: MiB of one mailbox slot stride (header + payload rounded to 4 KiB): the Marlin payload of one expert is 2.64 MiB; a block buffer holds G rows of it
LAND_BLOCK_ROW_MIB = 2.75
#: MiB of torch temporaries ONE expert of a block holds at the peak of the batched conversion + write (measured by the allocator events of a CPU run: test_formhp_v100_land_block_1116)
LAND_BLOCK_TRANSIENT_MIB_PER_EXPERT = 13.0


def land_block_n() -> int:
    try:
        n = int(os.environ.get("FLLIPER_FORMHP_V100_LAND_BLOCK_N", str(LAND_BLOCK_DEFAULT_N)))
    except ValueError:
        n = LAND_BLOCK_DEFAULT_N
    return max(1, min(LAND_BLOCK_MAX_N, n))


def land_block_book_mib() -> float:
    """The MiB a V100 seat books for the LAND block (0 with the switch off): ``G x (row + transient per expert)``. The same formula, with the same constants, sits in ``formhp_plan`` (the main
    plan's post) and ``formhp_v100_experts.vram_plan`` (the member's own bill); a test pins the three equal."""
    return 0.0 if not land_block_on() else float(land_block_n()) * (LAND_BLOCK_ROW_MIB + LAND_BLOCK_TRANSIENT_MIB_PER_EXPERT)


class BlockUnsupported(Exception):
    """The block path cannot take THIS block (grouped form, no open job, ...): not a refusal of the experts -- the arena hook lands them expert by expert, said by name."""


def _align(n: int, a: int) -> int:
    return -(-int(n) // int(a)) * int(a)


def marlin_shapes(H: int = 2560, I: int = 640) -> Dict[str, Tuple[Tuple[int, ...], torch.dtype]]:
    return {"w13": ((H // 16, 4 * I), torch.int32), "w2": ((I // 16, 2 * H), torch.int32),
            "s13": ((H // 16, 2 * I), torch.float8_e4m3fn), "s2": ((I // 16, H), torch.float8_e4m3fn),
            "gs13": ((1,), torch.bfloat16), "gs2": ((1,), torch.bfloat16)}


def marlin_codec(H: int = 2560, I: int = 640) -> Any:
    """The swap codec of one NVFP4 expert of this model: ``MarlinPayloadCodec`` over :func:`marlin_shapes` -- the very class the 3080 landing runs
    (``mailbox.codec``); a test builds the codec of a real ``MarlinExpertBlock`` and compares offsets and ``nbytes``."""
    key = ("marlin", int(H), int(I))
    c = _CODEC.get(key)
    if c is None:
        c = _CODEC[key] = codec_lib().MarlinPayloadCodec(marlin_shapes(H, I))
    return c


def payload_nbytes(sel: Any, ckpt: str = "") -> int:
    """formhp-v100-formats-1107: bytes of ONE swap payload (the host's handshake ``swap.payload_bytes``); NVFP4 = the Marlin payload."""
    g = sel.geometry
    return marlin_codec(int(g.hidden), int(g.inter)).nbytes


def marlin_payload_views(buf: torch.Tensor, H: int = 2560, I: int = 640) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
    """Zero-copy views of one Marlin payload (uint8, e.g. a DOWN slot of the V100's BAR1 window after its header):
    ({field: tensor}, exact fp32 [2] = (g13, g2)) -- ``formhp_swap_codec.record_views`` over :func:`marlin_codec`."""
    try:
        return codec_lib().record_views(marlin_codec(H, I), buf)
    except RuntimeError as exc:
        raise V100IngestError(f"Marlin payload: {exc}") from exc


# ------------------------------------------------------------------------------------------------------------------------------
# the checkpoint form on the wire: one record per expert (what the V100 exports and what a host-side conversion may send)
# ------------------------------------------------------------------------------------------------------------------------------
def native_record_layout(H: int = 2560, I: int = 640) -> Tuple[List[Tuple[str, str, Tuple[int, ...], torch.dtype, int]], int]:
    """[(proj, part, shape, dtype, offset)], nbytes: the ModelOpt tensors of one expert, 256-byte aligned, in PROJ x PARTS order."""
    shp = {"gate_proj": (I, H), "up_proj": (I, H), "down_proj": (H, I)}
    out, off = [], 0
    for p in PROJ:
        r, c = shp[p]
        for part, shape, dt in (("weight", (r, c // 2), torch.uint8), ("weight_scale", (r, c // 16), torch.float8_e4m3fn),
                                ("weight_scale_2", (), torch.float32)):
            out.append((p, part, shape, dt, off))
            off = _align(off + max(1, int(np.prod(shape))) * torch.empty((), dtype=dt).element_size(), 256)
    return out, off


def native_record_views(buf: torch.Tensor, H: int = 2560, I: int = 640) -> Dict[str, Dict[str, torch.Tensor]]:
    lay, nb = native_record_layout(H, I)
    b = buf.reshape(-1)
    if b.dtype != torch.uint8 or b.numel() < nb:
        raise V100IngestError(f"native record: need uint8 >= {nb} B, got {b.dtype} {b.numel()} B")
    out: Dict[str, Dict[str, torch.Tensor]] = {p: {} for p in PROJ}
    for p, part, shape, dt, o in lay:
        n = max(1, int(np.prod(shape))) * torch.empty((), dtype=dt).element_size()
        out[p][part] = b[o:o + n].view(dt).view(shape)
    return out


def native_to_record(raw: Mapping[str, Mapping[str, torch.Tensor]], out: Optional[torch.Tensor] = None,
                     H: int = 2560, I: int = 640) -> torch.Tensor:
    lay, nb = native_record_layout(H, I)
    dev = raw["gate_proj"]["weight"].device
    out = torch.zeros(nb, dtype=torch.uint8, device=dev) if out is None else out
    views = native_record_views(out, H, I)
    for p, part, _s, _d, _o in lay:
        views[p][part].copy_(raw[p][part].reshape(views[p][part].shape))
    return out


# ------------------------------------------------------------------------------------------------------------------------------
# nvfp4_expert_layouts without flliper
# ------------------------------------------------------------------------------------------------------------------------------
_NL: Dict[str, Any] = {}


def _load_file(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m  # dataclasses resolves the module of a class while the file executes (private name, kept)
    try:
        spec.loader.exec_module(m)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return m


def _lanes():
    """``formhp_bufswap_lanes`` (what a copy that fails half way means; it needs numpy alone): the one of this process, or the file (as :func:`load_layouts_lib`)."""
    name = "formhp_bufswap_lanes"
    return sys.modules.get(f"flliper.srt.layers.moe.{name}") or sys.modules.get(name) or _load_file(name, os.path.join(HERE, name + ".py"))


def load_layouts_lib():
    """``nvfp4_expert_layouts`` -- never an import of the flliper package (this module runs in the V100 peer under ``python -I``; an import, also a
    lazy one or one inside a ``try``, is forbidden there: a boot died of it on 08.11.). The host's own instance when this process has one
    (``sys.modules``, the same module the host codec uses), else the file by path. The file reaches its one sibling dependency
    (``nvfp4_marlin_inplace``) by path as well -- see ``nvfp4_expert_layouts._marlin_inplace`` -- so nothing named ``flliper*`` is looked up or
    registered in ``sys.modules`` (no placeholder entries)."""
    if "nl" in _NL:
        return _NL["nl"]
    nl = sys.modules.get("flliper.srt.layers.quantization.nvfp4_expert_layouts")   # the host's own instance; never an import
    if nl is None:
        nl = _load_file("formhp_arena_1cat._nvfp4_expert_layouts", os.path.join(QUANT_DIR, "nvfp4_expert_layouts.py"))
    _NL["nl"] = nl
    return nl


def _lib_of(experts: Any) -> types.SimpleNamespace:
    """The building blocks of the module the live ``V100Experts`` came from (no second load of formhp_v100_experts)."""
    g = type(experts).__init__.__globals__
    need = ("_unpack_codes", "_bad_codes", "load_layer_raw", "NSH", "IS", "E", "H", "MAX_EXPERTS_PER_LAYER", "V100ExpertsError")
    miss = [n for n in need if n not in g]
    if miss:
        raise V100IngestError(f"{type(experts).__name__}'s module lacks {miss} (not formhp_v100_experts?)")
    return types.SimpleNamespace(**{n: g[n] for n in need})


class V100Ingest:
    """LAND / COMMIT / release of single experts on a live ``V100Experts`` (``x``). Not thread-safe per layer: one caller (the
    peer's swap thread or its round boundary) per instance."""

    _g2l_host: Optional[np.ndarray] = None

    def __init__(self, experts: Any, *, log: Optional[Callable[[str], None]] = print):
        self.x = x = experts
        self.X = X = _lib_of(experts)
        self.log = log or (lambda s: None)
        self.dev = x.dev
        self.ops = x.ops
        # formhp-v100-generic-1106: the geometry of THIS arena (fast form: the Qwen3.8 shard constants; grouped: the checkpoint's)
        self.grouped = getattr(x, "form", "fast") == "grouped"
        if self.grouped:
            self.H, self.I, self.E = int(x.H), int(x.I), int(x.E)
        else:
            self.H, self.I, self.E = int(X.H), int(X.NSH) * int(X.IS), int(X.E)
        total = int(x.w13.shape[0])
        self.cap: Dict[int, int] = {}
        self.owner: Dict[int, np.ndarray] = {}
        self.state: Dict[int, np.ndarray] = {}
        self._fence: Dict[Tuple[int, int], torch.cuda.Event] = {}
        Ls = list(x.layers)
        g2l = x.g2l.cpu().numpy()
        self._g2l_host = np.array(g2l, np.int32)      # v100-1224 (:func:`stands`): a record writes only the layers that say something else now
        for i, L in enumerate(Ls):
            end = x.off[Ls[i + 1]] if i + 1 < len(Ls) else total
            # formhp-v100slot-1111: the ingest cap must never exceed the arena's BACKING cap
            # (x.cap[L] = layer_capacity(len(experts), spare), what field_rows/claim_slot back).
            # The physical room (end-off)//NSH is larger for the LAST layer: vram_plan pads the
            # arena total to the 512-sub-slot view (end = max(end, off+512)), so the last layer's
            # room is 128 experts while its backing is only len(experts)+spare. The old cap took
            # that 128, offered free slots beyond the backing, and a host-named slot == backing cap
            # passed the free check but died in slot_spans ("slot 93 outside the layer's 93 slots",
            # int12 boots 111708/112126, layer 47). Bound by x.cap[L] (the raw arena already does).
            cap = int(x.cap[L]) if self.grouped else min(int(x.cap[L]), (int(end) - int(x.off[L])) // int(X.NSH))
            ex = [int(e) for e in x.experts[L]]
            if len(ex) > cap:
                raise V100IngestError(f"layer {L}: {len(ex)} experts listed, room for {cap}")
            own = np.full(cap, -1, np.int32)
            own[:len(ex)] = ex
            st = np.full(cap, FREE, np.int8)
            for l, e in enumerate(ex):
                if e >= 0:
                    st[l] = LIVE if int(g2l[x.li[L], e]) == l else LANDED
            self.cap[L], self.owner[L], self.state[L] = cap, own, st
        # check (c) of one expert on a private workspace of its 4 sub-slots (the shared x.ws13 / ws2 belong to the prefill path,
        # a LAND on the swap stream must not write them); full 512 private workspaces if the op insists on 512
        self._ws_src = None                 # formhp-xid31-1112: the private 512-row source of a check whose op wants 512 rows (see _check_workspace)
        self._ws_src_lock = threading.Lock()   # orders HOST threads only (two threads must not interleave their copies into the one private source); device order is the stream's
        self._ws = (None, None, "the grouped form's own one-slot workspace") if self.grouped else self._check_workspace()
        self._dev_tables: Dict[tuple, Tuple[torch.Tensor, ...]] = {}
        self._wsrc: Dict[Tuple[int, int, bool], Tuple[torch.Tensor, torch.Tensor]] = {}
        #: formhp-v100landnosync-1110 (T0.3): the check flags of the RUNNING land job, set by ``begin_job`` and read through
        #: ``getattr(self, "_jobq", None)`` (the unit tests build a stub ingest per ``__new__``, without this __init__).
        #: None = no job is open, every LAND checks exactly as before this feature.
        self._jobq: Optional[List[Tuple[int, int, int, torch.Tensor, Tuple[str, ...], Any]]] = None
        self.stats = {"ingest": 0, "release": 0, "publish": 0, "export": 0, "ingest_ms": [], "check_fail": 0, "staged": 0, "stage_commit": 0, "stage_drop": 0}
        #: formhp-nospare-b5-1113 (NS4B5): (layer, expert) -> (arena-shaped device buffer, its slot in it, job): an expert converted + CHECKED in a small buffer outside the arena,
        #: waiting for the COMMIT's device-to-device copy into the home of the expert that leaves (:meth:`commit_staged`); never held, never routed
        self.staged: Dict[Tuple[int, int], Tuple[Dict[str, torch.Tensor], int, int]] = {}
        self.log(f"[v100ingest] {x.dev}: capacity {sum(self.cap.values())} local slots over {len(Ls)} layers, "
                 f"free {sum(int((s == FREE).sum()) for s in self.state.values())}, check workspace {self._ws[2]}")

    def warm(self) -> float:
        """Build every table a swap job needs ON the card before serving (the Marlin gather tables of both projections, the measured
        inverse of nvfp4_sm70_prepare for W13 / W2): a LAND / PREPARE then moves no table host -> device. Measured S7 06.11.: the
        first LAND on a serving peer spent > 20 s moving the gather tables while the armed round polled its (SHM) window over the
        same link. Returns seconds."""
        t0 = time.perf_counter()
        nl = load_layouts_lib()
        H, I = self.H, self.I
        IS = I if self.grouped else int(self.X.IS)
        for n, k in ((2 * I, H), (H, I)):
            self._tables(("w", n, k), lambda n=n, k=k: nl._weight_gather_tables(n, k))
        for rows, kb in ((2 * I, H // 16), (H, I // 16)):
            self._tables(("s", rows, kb), lambda rows=rows, kb=kb: (nl._scale_gather_table(rows, kb), nl._scale_luts()[1]))
        self._tables(("lutf",), lambda: (nl._scale_luts()[0],))
        nl.mi._weight_perms(str(self.dev))  # marlin_pack_ref's permutation, cached per device string
        self._prepare_inverse(H, 2 * IS, self.x.interleaved)
        self._prepare_inverse(IS, H, False)
        torch.cuda.synchronize(self.dev)
        dt = time.perf_counter() - t0
        self.log(f"[v100ingest] {self.dev}: swap tables on the card in {dt:.2f}s")
        self.prewarm_exact()  # formhp-relocfast-1109: the checkpoint's fp32 globals per layer, read before serving (not per LAND)
        return dt

    def selftest(self, buf_down: Optional[torch.Tensor] = None, buf_up: Optional[torch.Tensor] = None,
                 stream: Optional[torch.cuda.Stream] = None) -> dict:
        """A dry LAND + PREPARE before serving: export a held expert as its Marlin payload, land those bytes under a free expert id in
        a free slot, export that one again (bytes must be identical), release it. Two purposes: (1) the round trip is checked
        bit-exact on this card; (2) EVERY kernel of the swap path is loaded now. CUDA lazy loading (the default) loads a kernel at
        its first launch and that load waits for the running kernels -- on a serving peer the idle armed wait spins until the next
        request, so a swap job's first launch of a new kernel stalled until then (S7 06.11., measured: x + 1 on a second stream
        blocked 977 ms behind a 1 s sleep kernel; a kernel already loaded ran at once)."""
        t0 = time.perf_counter()
        L = next((L for L in self.x.layers if self.free_slots(L) and self.holds(L)), None)
        if L is None:
            return self._selftest_in_place(buf_down, buf_up, stream, t0)
        e0 = self.holds(L)[0]
        f = next(e for e in range(self.E) if self.local_of(L, e) is None)
        st = stream or torch.cuda.current_stream(self.dev)
        with torch.cuda.stream(st):
            p0 = marlin_to_payload(*self.export_marlin(L, e0), out=buf_up, H=self.H, I=self.I)
            down = p0.clone() if buf_down is None else buf_down
            if buf_down is not None:
                down.copy_(p0)
            l = self.ingest_marlin_payload(L, f, down, stream=st)
            p1 = marlin_to_payload(*self.export_marlin(L, f), H=self.H, I=self.I)
            same = bool(torch.equal(p0[:p1.numel()], p1))
            self.release(L, f, stream=st)
            st.synchronize()
        if not same:
            raise V100IngestError(f"selftest: layer {L} expert {e0} exported, landed as {f} (local slot {l}) and exported again: "
                                  "the Marlin payload bytes differ")
        self.stats["ingest"] -= 1
        self.stats["release"] -= 1
        self.stats["ingest_ms"].clear()
        rep = dict(layer=L, expert=e0, as_id=f, slot=l, s=round(time.perf_counter() - t0, 3))
        self.log(f"[v100ingest] {self.dev}: swap selftest PASS {rep} (round trip bit-exact; every swap kernel loaded)")
        if land_block_on():
            self.selftest_block(stream)
        return rep

    def _selftest_in_place(self, buf_down, buf_up, stream, t0: float) -> dict:
        """The selftest of a FULL arena (no free local slot anywhere, spare 0): export a held expert, release it, land its own payload
        back into the slot it freed, export again (bytes identical); its state (LIVE / LANDED, g2l entry) is restored. Before serving
        only (nothing routes to the slot while it is rewritten: the peer runs it before its first round)."""
        L = next(L for L in self.x.layers if self.holds(L))
        e0 = self.holds(L)[0]
        l0 = self.local_of(L, e0)
        was = int(self.state[L][l0])
        st = stream or torch.cuda.current_stream(self.dev)
        with torch.cuda.stream(st):
            p0 = marlin_to_payload(*self.export_marlin(L, e0), out=buf_up, H=self.H, I=self.I).clone()
            down = p0 if buf_down is None else buf_down
            if buf_down is not None:
                down.copy_(p0)
            self.release(L, e0, stream=st)
            l = self.ingest_marlin_payload(L, e0, down, slot=l0, publish=(was == LIVE), stream=st)
            p1 = marlin_to_payload(*self.export_marlin(L, e0), H=self.H, I=self.I)
            same = bool(torch.equal(p0[:p1.numel()], p1))
            st.synchronize()
        if not same or l != l0:
            raise V100IngestError(f"selftest (in place): layer {L} expert {e0} slot {l0} -> {l}: the Marlin payload bytes differ "
                                  f"({not same}) or the slot moved")
        self.stats["ingest"] -= 1
        self.stats["release"] -= 1
        self.stats["publish"] -= int(was == LIVE)
        self.stats["ingest_ms"].clear()
        rep = dict(layer=L, expert=e0, slot=l0, in_place=True, s=round(time.perf_counter() - t0, 3))
        self.log(f"[v100ingest] {self.dev}: swap selftest PASS {rep} (round trip bit-exact in place; every swap kernel loaded)")
        if land_block_on():
            self.log(f"V100-LAND-BLOCK-SELFTEST SKIPPED {self.dev}: a full arena (no free local slot, spare 0) -- nothing to land into")
        return rep

    # ------------------------------------------------------------------------------------------------ bookkeeping
    def _check_workspace(self):
        n = int(self.X.NSH)
        ws13 = torch.empty(n, 160, 320, dtype=torch.float16, device=self.dev)
        ws2 = torch.empty(n, 10, 2560, dtype=torch.float16, device=self.dev)
        v = self.x.view(self.x.layers[0])
        try:
            self.ops.nvfp4_expand_raw_scales_sm70_out(ws13, v["c13"][:n], v["g13"][:n], self.x.interleaved, False)
            self.ops.nvfp4_expand_raw_scales_sm70_out(ws2, v["c2"][:n], v["g2"][:n], False, False)
            torch.cuda.synchronize(self.dev)
            return ws13, ws2, f"private {n} sub-slots"
        except RuntimeError:
            ws13 = torch.empty(512, 160, 320, dtype=torch.float16, device=self.dev)
            ws2 = torch.empty(512, 10, 2560, dtype=torch.float16, device=self.dev)
            # formhp-xid31-1112: the op wants 512 rows, so the check feeds it a PRIVATE 512-row source (zero-filled once, ~39 MiB); a check copies its 4 sub-slots into the
            # first rows. It never hands the op the arena's own 512-row window: the free slots of that window are a sink page the swap thread un-sinks while it lands an
            # expert, and a kernel reading them in that window faults (Xid 31).
            self._ws_src = (torch.zeros(512, *v["c13"].shape[1:], dtype=v["c13"].dtype, device=self.dev),
                            torch.zeros(512, *v["g13"].shape[1:], dtype=v["g13"].dtype, device=self.dev),
                            torch.zeros(512, *v["c2"].shape[1:], dtype=v["c2"].dtype, device=self.dev),
                            torch.zeros(512, *v["g2"].shape[1:], dtype=v["g2"].dtype, device=self.dev))
            return ws13, ws2, "private 512 sub-slots (the op refused 4)"

    #: the check (c) flags of the fast form, in the order ``_check_slot`` returns them
    _CHECK_NAMES = ("e4m3 code with exponent 0 / sign / NaN (raw fast path cannot carry it)",
                    "stored codes do not reproduce 1Cat's prepared fp16 scales",
                    "raw prefill expansion differs from fp16(code x global)",
                    "raw decode expansion differs from fp16(code x global) x 16384",
                    "weight_scale_2 not finite and > 0")

    # -- formhp-nospare-b5-1113 (NS4B5): the device buffer of a PAIR LAND that finds no free row ---------------------------------------------------------------
    def _stage_stream(self, stream: Optional[Any]) -> Optional[Any]:
        """The stream a staged conversion / copy runs on: the caller's, else the card's current one; None on a CPU device (the CPU doubles of the tests)."""
        if stream is not None:
            return stream
        return torch.cuda.current_stream(self.dev) if torch.device(self.dev).type == "cuda" else None

    @staticmethod
    def _stage_cm(st: Optional[Any]) -> Any:
        return torch.cuda.stream(st) if st is not None else contextlib.nullcontext()

    def stage_supported(self) -> bool:
        """The fast form with a 4-sub-slot check workspace can convert into a private arena-shaped buffer (``_write_slot`` / ``_check_slot`` take a view); the grouped form's own
        writer and an op that wants the layer's 512-view (``_ws`` 512) cannot -- those keep the named refusal."""
        try:
            return (not self.grouped) and self._ws[0] is not None and int(self._ws[0].shape[0]) == int(self.X.NSH)
        except Exception:  # noqa: BLE001
            return False

    def stage_bytes_per_expert(self) -> int:
        """Device bytes of ONE expert's buffer: its NSH sub-slots of every arena field (the arena's own per-sub-slot sizes)."""
        v = self.x.view(self.x.layers[0])
        return int(sum(int(t[0].numel()) * int(t.element_size()) for t in v.values()) * int(self.X.NSH))

    def alloc_stage_view(self, n: int = 1) -> Dict[str, torch.Tensor]:
        """An arena-shaped view of ``n`` experts (``n * NSH`` sub-slots per field, the arena's trailing shapes and dtypes) in plain device memory -- ``_write_slot`` /
        ``_check_slot`` run on it exactly as on a layer's view."""
        v = self.x.view(self.x.layers[0])
        nsub = int(n) * int(self.X.NSH)
        return {k: torch.empty((nsub,) + tuple(t.shape[1:]), dtype=t.dtype, device=self.dev) for k, t in v.items()}

    def staged_bytes(self) -> int:
        """Device bytes the staged buffers hold now (each distinct buffer once)."""
        seen: Dict[int, int] = {}
        for view, _i, _j in self.staged.values():
            seen[id(view)] = sum(int(t.numel()) * int(t.element_size()) for t in view.values())
        return int(sum(seen.values()))

    def drop_staged(self, older_than: Optional[int] = None) -> int:
        """Release staged buffers: all (``older_than`` None) or those of jobs BELOW ``older_than`` (a job that never committed; jobs are sequential). -> entries released."""
        st = self.__dict__.get("staged")   # (a stub ingest built by ``__new__`` -- the land-nosync tests -- has none)
        if not st:
            return 0
        keys = [k for k, v in st.items() if older_than is None or int(v[2]) < int(older_than)]
        for k in keys:
            st.pop(k, None)
        self.stats["stage_drop"] = self.stats.get("stage_drop", 0) + len(keys)
        return len(keys)

    def commit_staged(self, items: Sequence[Tuple[int, int, int]], leaving: Optional[Any] = None, *, stream: Optional[Any] = None, round_stream: Optional[Any] = None) -> int:
        """COMMIT of staged experts: ``items`` = ``[(layer, expert, home)]`` -- ``home`` the slot the host named, the home of an expert that leaves at THIS COMMIT. ALL OR NOTHING:
        every item is validated first (staged; the home in range, not LENT, not the expert's own, not a home of an expert that is not in ``leaving`` -- that would overwrite a live
        expert; no home named twice), the backing of a FREE home claimed; only then the buffers are copied device to device into the homes on ``stream``, the outgoing owner's record replaced
        and its g2l entry cleared. -> bytes copied. The copy is a byte copy of what the LAND converted and checked: no second check.
        formhp-nospare-b5-1113 (NS6B5, review N1 BLOCKER): ``stream`` is the peer's SWAP stream (its own non-blocking stream), NOT the round stream -- so the copy and the g2l store that routes the
        expert are ORDERED against the rounds here: the swap stream first waits for the ``round_stream`` (every round launched so far has read the old weights / the old g2l), and after the copy
        an event on the swap stream is waited on by the round stream (a round launched afterwards -- after the peer's g2l sync routes the home -- reads the copied bytes). Without a ``round_stream``
        the card's current stream stands for it. ``last_events`` = the (start, end) CUDA events of the copy (``PeerSwapData`` reads the copy's real time from them, review A4)."""
        items = [(int(L), int(e), int(h)) for L, e, h in items]
        seen_home: set = set()
        for L, e, h in items:
            if (L, e) not in self.staged:
                raise V100IngestError(f"layer {L} expert {e}: not staged on {self.dev} -- nothing to commit")
            if L not in self.cap or not 0 <= h < self.cap[L]:
                raise V100IngestError(f"layer {L} expert {e}: home {h} is outside the {self.cap.get(L, 0)} local slots of {self.dev}")
            if (L, h) in seen_home:
                raise V100IngestError(f"layer {L}: home {h} named by two staged experts")
            seen_home.add((L, h))
            st, own = int(self.state[L][h]), int(self.owner[L][h])
            if st == LENT:
                raise V100IngestError(f"layer {L} expert {e}: home {h} is LENT (un-mapped for a PF2b episode on {self.dev}): no write into it")
            if st in (LANDED, LIVE):
                if own == e:
                    raise V100IngestError(f"layer {L} expert {e}: already in home {h} of {self.dev}")
                if leaving is not None and (L, own) not in leaving:
                    raise V100IngestError(f"layer {L} expert {e}: home {h} holds expert {own}, which does not leave at this COMMIT -- a copy would overwrite a live expert")
        claimed: List[Tuple[int, int]] = []
        try:
            for L, e, h in items:
                if int(self.state[L][h]) == FREE:
                    self._claim(L, h)   # memory follows the occupant: a FREE home is backed now
                    claimed.append((L, h))
        except BaseException:
            for L, h in claimed:
                self._unclaim(L, h)
            raise
        st_ = self._stage_stream(stream)
        rs_ = round_stream
        if rs_ is None and st_ is not None and torch.device(self.dev).type == "cuda":
            rs_ = torch.cuda.current_stream(self.dev)
        order_ = st_ is not None and rs_ is not None and rs_ != st_
        mk_ = getattr(self, "_event_factory", None) or (lambda: torch.cuda.Event(enable_timing=True))
        e0_ = None
        if st_ is not None:
            if order_:
                st_.wait_stream(rs_)   # N1: every round launched so far is done with the old weights and the old g2l before the swap stream writes
            e0_ = mk_()
            e0_.record(st_)
        nsub = int(self.X.NSH)
        moved = 0
        with self._stage_cm(st_):
            for L, e, h in items:
                view, idx, _job = self.staged[(L, e)]
                own = int(self.owner[L][h])
                if own >= 0 and int(self.state[L][h]) in (LANDED, LIVE):
                    self._g2l_store(L, own, -1, st_)   # the outgoing owner no longer routes to the home (the peer's g2l sync would clear it right after: the same boundary)
                ev = self._fence.pop((L, h), None)
                if ev is not None and st_ is not None:
                    st_.wait_event(ev)
                v = self.x.view(L)
                a, s0 = h * nsub, int(idx) * nsub
                for k, dst in v.items():
                    dst[a:a + nsub].copy_(view[k][s0:s0 + nsub])
                    moved += int(view[k][s0:s0 + nsub].numel()) * int(view[k].element_size())
        self.last_events = None
        if st_ is not None:
            e1_ = mk_()
            e1_.record(st_)
            if order_:
                rs_.wait_event(e1_)   # N1: a round launched after this point (the peer's g2l sync routes the home on the round stream) reads the copied bytes
            self.last_events = (e0_, e1_)
        for L, e, h in items:
            self.owner[L][h] = e
            self.state[L][h] = LANDED
            self.staged.pop((L, e), None)
        for L in {L for L, _e, _h in items}:
            self._sync_experts_list(L)
        self.stats["stage_commit"] = self.stats.get("stage_commit", 0) + len(items)
        return moved

    def capacity(self, L: int) -> int:
        return self.cap[L]

    def free_slots(self, L: int) -> List[int]:
        return [int(l) for l in np.nonzero(self.state[L] == FREE)[0]]

    # -- v100lend-peer-1110: the lent tail (contract P3). A LENT slot is not FREE (``free_slots`` never offers it, a LAND into it is refused by name) and holds no expert.
    def tail_occupancy(self, L: int, kept: int, cap: int) -> List[Tuple[int, int, int]]:
        """[(slot, state, expert)] of every slot in ``[kept, min(cap, capacity))`` that is LANDED or LIVE (the guard of a LEND: only FREE / LENT slots may sit in the tail)."""
        st, own = self.state[L], self.owner[L]
        lo, hi = max(0, int(kept)), min(int(cap), int(self.cap[L]))
        seg = st[lo:hi]
        return [(lo + int(i), int(seg[i]), int(own[lo + int(i)])) for i in np.nonzero((seg == LANDED) | (seg == LIVE))[0]]

    def lend_tail(self, L: int, kept: int, cap: int) -> int:
        """FREE -> LENT for the slots in ``[kept, min(cap, capacity))``; a slot that is neither FREE nor LENT refuses the whole call (nothing changes). -> slots newly LENT."""
        lo, hi = max(0, int(kept)), min(int(cap), int(self.cap[L]))
        seg = self.state[L][lo:hi]
        bad = np.nonzero((seg != FREE) & (seg != LENT))[0]
        if bad.size:
            raise V100IngestError(f"layer {L}: local slot {lo + int(bad[0])} is in state {int(seg[bad[0]])}, not FREE: it cannot be lent")
        free = seg == FREE
        n = int(free.sum())
        seg[free] = LENT
        return n

    def return_tail(self, L: int, kept: int, cap: int) -> int:
        """LENT -> FREE for the slots in ``[kept, min(cap, capacity))`` (the rows are mapped again). -> slots freed."""
        seg = self.state[L][max(0, int(kept)):min(int(cap), int(self.cap[L]))]
        lent = seg == LENT
        n = int(lent.sum())
        seg[lent] = FREE
        return n

    def local_of(self, L: int, e: int) -> Optional[int]:
        hit = np.nonzero((self.owner[L] == int(e)) & ((self.state[L] == LANDED) | (self.state[L] == LIVE)))[0]
        return int(hit[0]) if hit.size else None

    def holds(self, L: int, live_only: bool = False) -> List[int]:
        st = self.state[L]
        m = (st == LIVE) if live_only else ((st == LANDED) | (st == LIVE))
        return [int(e) for e in self.owner[L][m]]

    def _sync_experts_list(self, L: int) -> None:
        """``V100Experts.experts[L]``: positional (index = local slot), -1 for a free slot below the highest used one."""
        own = np.where((self.state[L] == LANDED) | (self.state[L] == LIVE), self.owner[L], -1)
        used = np.nonzero(own >= 0)[0]
        self.x.experts[L] = [int(e) for e in own[:(int(used[-1]) + 1 if used.size else 0)]]

    def _g2l_store(self, L: int, e: int, val: int, stream: Optional[torch.cuda.Stream]) -> None:
        li = self.x.li[L]
        if rows_at_once_on() and int(stands(self)[li, int(e)]) == int(val):
            return                                            # v100-1224: it stands there (a copy that goes back was never in it): no store on a third stream that could come behind the record's
        with torch.cuda.stream(stream or torch.cuda.current_stream(self.dev)):
            self.x.g2l[li, int(e):int(e) + 1].fill_(int(val))  # one int32 store, ordered after the stream's earlier work
        stands(self)[li, int(e)] = int(val)

    # ------------------------------------------------------------------------------------------------ LAND
    def ingest_checkpoint(self, L: int, e: int, **kw) -> int:
        """Read expert ``e`` of layer ``L`` from the checkpoint (safetensors, CPU) and land it (the boot loader's own reader)."""
        raw = self.X.load_layer_raw(self.x.ckpt, L, [int(e)])[int(e)]
        return self.ingest_native(L, e, raw, **kw)

    def ingest_record(self, L: int, e: int, buf: torch.Tensor, **kw) -> int:
        """Land a checkpoint-form wire record (:func:`native_record_layout`)."""
        return self.ingest_native(L, e, native_record_views(buf, self.H, self.I), **kw)

    def ingest_marlin_payload(self, L: int, e: int, buf: torch.Tensor, **kw) -> int:
        """Land one ``MarlinPayloadCodec`` payload (the bytes the swap moves today; e.g. a DOWN slot of this card's window)."""
        fields, exact = marlin_payload_views(buf, self.H, self.I)
        return self.ingest_marlin(L, e, fields, exact, **kw)

    def ingest_marlin(self, L: int, e: int, fields: Mapping[str, torch.Tensor], exact: torch.Tensor, **kw) -> int:
        # boot 230v5e (06.11.): a payload the cascade staged from a Marlin ARENA (5090 / 3080 source) carries only the
        # bf16-rounded global scales, the exact fp32 sidecar is [nan, nan]. The V100 never stores a rounded global (precision
        # rule). formhp-relocfast-1109: the checkpoint's own fp32 globals of (L, e) come from the per-layer table
        # (:meth:`exact_pair`, guarded against the payload's processed globals) and the payload lands as it is; only where the
        # table has no pair (gate != up, unreadable, guard mismatch, switch off) is the expert landed from the CHECKPOINT -- the
        # same bytes the arena was built from, exact by definition, ~35-97 ms per expert on a serving peer.
        if self._job_here() and not kw.get("publish"):
            return self._ingest_marlin_job(L, e, fields, exact, **kw)
        exh = exact.reshape(-1).detach().float().cpu()
        if exh.numel() != 2 or not bool(torch.isfinite(exh).all() and (exh > 0).all()):
            pair, why = self.exact_pair(L, e, fields)
            if pair is not None:
                self._exact_hits = getattr(self, "_exact_hits", 0) + 1
                return self.ingest_native(L, e, self.marlin_to_checkpoint(fields, pair, where=f"layer {L} expert {e}"), **kw)
            self._ckpt_fallbacks = getattr(self, "_ckpt_fallbacks", 0) + 1
            if self._ckpt_fallbacks <= 4 or (self._ckpt_fallbacks & (self._ckpt_fallbacks - 1)) == 0:
                self.log(f"[v100ingest] layer {L} expert {e}: payload without an exact fp32 global pair ({exh.tolist()}), no table pair "
                         f"({why}) -> landed from the checkpoint (exact), fallback #{self._ckpt_fallbacks}")
            return self.ingest_checkpoint(L, e, **kw)
        return self.ingest_native(L, e, self.marlin_to_checkpoint(fields, exact, where=f"layer {L} expert {e}"), **kw)

    def _ingest_marlin_job(self, L: int, e: int, fields: Mapping[str, torch.Tensor], exact: torch.Tensor, **kw) -> int:
        """formhp-v100landnosync-1110 (T0.3): :meth:`ingest_marlin` inside an open land job -- the WHOLE decision stays on the card,
        so this call makes no host round trip. The pair the expert lands with is picked ON the card: the payload's own exact fp32 sidecar
        where it is finite and > 0, else the checkpoint's table pair of this layer (``torch.where``); the GUARD (the payload's processed
        bf16 globals against that pair) runs on the card too (:meth:`nvfp4_expert_layouts.exact_globals_agree` with ``on_device=True``).
        What came out -- usable pair? payload's own? table pair there? guard agrees? -- is carried as four bool flags on the card in
        ``_pair_flags``; :meth:`ingest_native` moves them into the job queue and :meth:`end_job` reads all rows of the job with ONE sync.
        An expert whose pair is not usable is NOT silently landed with a rounded global: ``end_job`` re-lands it from the checkpoint in
        the SAME host-named slot and logs it by name (precision rule: the V100 never keeps a bf16-rounded global)."""
        stream = kw.get("stream")
        with (torch.cuda.stream(stream) if stream is not None else contextlib.nullcontext()):   # the pair, the guard and the conversion queue on the LANDING stream
            return self._ingest_marlin_job_body(L, e, fields, exact, **kw)

    def _ingest_marlin_job_body(self, L: int, e: int, fields: Mapping[str, torch.Tensor], exact: torch.Tensor, **kw) -> int:
        dev = self.dev
        flat = exact.reshape(-1)
        ex = flat.to(dev, torch.float32, non_blocking=True) if flat.numel() == 2 else torch.full((2,), float("nan"), device=dev)
        pay_ok = torch.isfinite(ex).all() & (ex > 0).all()                    # 0-d bool, on the card
        f0 = torch.zeros((), dtype=torch.bool, device=dev)
        tab_ok, guard_ok, pair = f0, f0, ex
        if exact_table_on():
            arr = self._exact_layer_dev(L)
            # the shape / key tests below are host KNOWLEDGE (sizes, dict keys) -- they cost no sync
            if arr is not None and 0 <= int(e) < int(arr.shape[0]) and "gs13" in fields and "gs2" in fields:
                tp = arr[int(e)]
                tab_ok = torch.isfinite(tp).all()
                nl = load_layouts_lib()
                guard_ok = nl.exact_globals_agree(tp.reshape(1, 2), fields["gs13"].reshape(-1)[:1], fields["gs2"].reshape(-1)[:1],
                                                  on_device=True).all()
                pair = torch.where(pay_ok, ex, tp)
        valid = pay_ok | (tab_ok & guard_ok)
        self._pair_flags = torch.stack([valid, pay_ok, tab_ok, guard_ok])      # bool [4] on the card
        try:
            raw = self.marlin_to_checkpoint(fields, pair, where=f"layer {L} expert {e}", validated=True)
            return self.ingest_native(L, e, raw, **kw)
        finally:
            self.__dict__.pop("_pair_flags", None)

    # ------------------------------------------------------------------------------------------------ exact global table
    def _exact_layer(self, L: int) -> Optional[torch.Tensor]:
        """formhp-relocfast-1109: float32 ``[E, 2]`` (g13, g2) = the checkpoint's ``weight_scale_2`` of layer ``L`` (gate, down), NaN
        where gate and up differ (one Marlin w13 global cannot carry both) or are not finite > 0. Read ONCE per layer (``load_layer_raw``
        with ``parts=("weight_scale_2",)``: each shard opened once, scalars only); None (named once) when the layer is unreadable."""
        tab = self.__dict__.setdefault("_exact_tab", {})
        L = int(L)
        if L in tab:
            return tab[L]
        t0 = time.perf_counter()
        try:
            raw = self.X.load_layer_raw(self.x.ckpt, L, list(range(int(self.E))), parts=("weight_scale_2",))
            g = {p: torch.stack([raw[e][p]["weight_scale_2"].reshape(()).to(torch.float32) for e in range(int(self.E))]) for p in PROJ}
        except Exception as exc:  # noqa: BLE001 -- no table for this layer: its LANDs keep the checkpoint landing, named once
            tab[L] = None
            self.log(f"[v100ingest] exact global table: layer {L} unreadable ({type(exc).__name__}: {str(exc)[:200]}) -- its LANDs "
                     "without an exact pair land from the checkpoint")
            return None
        gg, gu, gd = g["gate_proj"], g["up_proj"], g["down_proj"]
        ok = (gg.view(torch.int32) == gu.view(torch.int32)) & torch.isfinite(gg) & (gg > 0) & torch.isfinite(gd) & (gd > 0)
        arr = torch.stack([gg, gd], 1)
        arr[~ok] = float("nan")
        tab[L] = arr
        self._exact_build_ms = getattr(self, "_exact_build_ms", 0.0) + (time.perf_counter() - t0) * 1e3
        self._exact_unusable = getattr(self, "_exact_unusable", 0) + int((~ok).sum())
        return arr

    def _exact_layer_dev(self, L: int) -> Optional[torch.Tensor]:
        """formhp-v100landnosync-1110 (T0.3): the layer's exact global table ON THIS CARD (float32 ``[E, 2]``, same content as
        :meth:`_exact_layer`), so a LAND inside a job can pick its pair without ever touching the host. None = the layer has no
        table (unreadable). The copy is made once per layer -- ``prewarm_exact`` does it before serving, so no LAND pays the H2D."""
        tab = self.__dict__.setdefault("_exact_tab_dev", {})
        L = int(L)
        if L not in tab:
            arr = self._exact_layer(L)
            tab[L] = None if arr is None else arr.to(self.dev)
        return tab[L]

    def prewarm_exact(self) -> float:
        """Build the exact global table of every layer of this card (``warm``, before serving): no LAND pays a layer's read. Seconds."""
        if not exact_table_on():
            return 0.0
        t0 = time.perf_counter()
        for L in list(self.cap):
            self._exact_layer(L)
            self._exact_layer_dev(L)   # formhp-v100landnosync-1110: the card-side copy is part of the warm-up too
        dt = time.perf_counter() - t0
        tab = getattr(self, "_exact_tab", {})
        self.log(f"[v100ingest] exact global table: {sum(1 for v in tab.values() if v is not None)}/{len(tab)} layers x {self.E} experts "
                 f"in {dt:.2f}s, {getattr(self, '_exact_unusable', 0)} pair(s) unusable (gate != up / not finite > 0: those land from "
                 "the checkpoint) (formhp-relocfast-1109; FLLIPER_FORMHP_V100_EXACT_TABLE=0 = off)")
        return dt

    def exact_pair(self, L: int, e: int, fields: Mapping[str, torch.Tensor]) -> Tuple[Optional[torch.Tensor], str]:
        """(float32 [2] on the CPU, "") = the checkpoint's exact (g13, g2) of expert ``e`` of layer ``L`` for a payload without its own
        pair -- or (None, why). GUARD: the payload's processed bf16 globals (gs13 / gs2) must equal the table pair processed the same way
        (``nvfp4_expert_layouts.global_scale_f32_to_marlin``) bit for bit, else the payload is not the expert the record names (or its
        globals are not the checkpoint's) and the pair is refused by name -- the checkpoint landing stays the answer then."""
        if not exact_table_on():
            return None, "switch off"
        arr = self._exact_layer(L)
        if arr is None:
            return None, "layer unreadable"
        if not 0 <= int(e) < int(arr.shape[0]):
            return None, f"expert {int(e)} outside the table"
        pair = arr[int(e)].clone()
        if not bool(torch.isfinite(pair).all()):
            return None, "gate / up globals differ in the checkpoint (or not finite > 0)"
        if "gs13" not in fields or "gs2" not in fields:
            return None, "payload carries no processed global"
        nl = load_layouts_lib()
        want = nl.global_scale_f32_to_marlin(pair).reshape(-1).view(torch.int16)
        got = torch.cat([fields["gs13"].reshape(-1)[:1], fields["gs2"].reshape(-1)[:1]]).view(torch.int16).cpu()
        # the guard itself is the shared one (``nvfp4_expert_layouts.exact_globals_agree``: the host's mailbox landing asks the same function)
        if not bool(nl.exact_globals_agree(pair.reshape(1, 2), fields["gs13"].reshape(-1)[:1], fields["gs2"].reshape(-1)[:1]).all()):
            self._exact_guard_miss = getattr(self, "_exact_guard_miss", 0) + 1
            n = self._exact_guard_miss
            if n <= 4 or (n & (n - 1)) == 0:
                self.log(f"[v100ingest] exact global table GUARD layer {int(L)} expert {int(e)}: payload processed globals "
                         f"{got.tolist()} != table {pair.tolist()} processed {want.tolist()} -> checkpoint landing (guard miss #{n})")
            return None, "guard: payload's processed globals differ from the table's"
        return pair, ""

    def exact_effect_line(self, what: str = "") -> Optional[str]:
        """FEATURE-EFFECT of the exact table since the previous call (None when no LAND asked it): table hits, checkpoint landings,
        guard misses, the table's build time -- the peer prints it after each LAND job."""
        cur = (int(getattr(self, "_exact_hits", 0)), int(getattr(self, "_ckpt_fallbacks", 0)), int(getattr(self, "_exact_guard_miss", 0)))
        prev = getattr(self, "_exact_prev", (0, 0, 0))
        self._exact_prev = cur
        d = tuple(c - p for c, p in zip(cur, prev))
        if not any(d):
            return None
        verdict = "OK" if d[1] == 0 and d[2] == 0 else ("GUARD" if d[2] else "CKPT_FALLBACK")
        return (f"FEATURE-EFFECT name=v100-exact-table {what} table_lands={d[0]} ckpt_lands={d[1]} guard_miss={d[2]} "
                f"totals table={cur[0]} ckpt={cur[1]} guard_miss={cur[2]} build_ms={getattr(self, '_exact_build_ms', 0.0):.0f} "
                f"layers={len(getattr(self, '_exact_tab', {}))} on={int(exact_table_on())} verdict={verdict} (formhp-relocfast-1109: a 5090 / "
                "3080-staged payload lands with the checkpoint's fp32 globals from the table instead of a per-expert checkpoint read)")

    def ingest_payload(self, L: int, e: int, buf: torch.Tensor, **kw) -> int:
        """formhp-v100-formats-1107: the format-blind name of :meth:`ingest_marlin_payload` (the peer calls it for every format)."""
        return self.ingest_marlin_payload(L, e, buf, **kw)

    def export_payload(self, L: int, e: int, out: Optional[torch.Tensor] = None) -> torch.Tensor:
        """formhp-v100-formats-1107: held expert ``e`` as swap payload bytes (``marlin_to_payload(*export_marlin)``)."""
        return marlin_to_payload(*self.export_marlin(L, e), out=out, H=self.H, I=self.I)

    def ingest_native(self, L: int, e: int, raw: Mapping[str, Mapping[str, torch.Tensor]], *, slot: Optional[int] = None,
                      publish: bool = False, stream: Optional[torch.cuda.Stream] = None,
                      stage: Optional[Tuple[Dict[str, torch.Tensor], int, int]] = None) -> int:
        """LAND: write expert ``e`` (ModelOpt tensors {proj: {weight, weight_scale, weight_scale_2}}, CPU or this card) into a FREE
        local slot of layer ``L`` (``slot`` = the one the host planned, else the lowest free), check it, return the local slot.
        ``publish`` = also COMMIT at once (tests / a peer without a separate table flip). Synchronous: one host sync for the check.
        formhp-v100landnosync-1110 (T0.3): inside an open job (``begin_job`` .. ``end_job``) the check stays on the card and this call
        makes NO host sync; ``end_job`` answers for the whole job with one."""
        L, e = int(L), int(e)
        if L not in self.cap:
            raise V100IngestError(f"layer {L} is not on this card ({self.dev})")
        if not 0 <= e < self.E:
            raise V100IngestError(f"layer {L}: expert id {e} outside [0, {self.E})")
        if self.local_of(L, e) is not None:
            raise V100IngestError(f"layer {L} expert {e} is already in local slot {self.local_of(L, e)} of {self.dev}")
        if stage is not None:   # formhp-nospare-b5-1113 (NS4B5): convert + check into the buffer outside the arena; no slot, no owner, no state
            return self._ingest_staged(L, e, raw, stage, stream)
        free = self.free_slots(L)
        if slot is None:
            if not free:
                raise V100IngestError(f"layer {L}: no free local slot on {self.dev} (capacity {self.cap[L]}, all held)")
            slot = free[0]
        slot = int(slot)
        if 0 <= slot < self.cap[L] and self.state[L][slot] == LENT:   # v100lend-peer-1110: never a write into un-mapped VA -- the refusal names it
            raise V100IngestError(f"layer {L}: local slot {slot} is LENT (its rows are un-mapped for a PF2b episode on {self.dev}): no write into it")
        if not 0 <= slot < self.cap[L] or self.state[L][slot] != FREE:
            raise V100IngestError(f"layer {L}: local slot {slot} is not free on {self.dev} (capacity {self.cap[L]}, "
                                  f"state {int(self.state[L][slot]) if 0 <= slot < self.cap[L] else 'out of range'})")
        _tc = time.perf_counter()
        self._claim(L, slot)   # v3 (S5b): memory follows the occupant -- the slot's granules are backed now (a refused backing = the slot stays free)
        self._tm_add("claim", time.perf_counter() - _tc)
        _landed = False
        try:
            st = stream or torch.cuda.current_stream(self.dev)
            t0 = time.perf_counter()
            with torch.cuda.stream(st):
                ev = self._fence.pop((L, slot), None)
                if ev is not None:
                    st.wait_event(ev)  # rounds launched before the release that freed this slot are done reading it
                if self.grouped:  # formhp-v100-generic-1106: the grouped form's own single-slot writer / check (c)
                    try:
                        prep13, prep2 = self.x.write_slot(L, slot, raw, where=f"layer {L} expert {e}")
                    except self.X.V100ExpertsError as exc:
                        raise V100IngestError(str(exc)) from exc
                    bad = self.x.check_slot(L, slot, prep13, prep2)
                    names = self.x.CHECK_NAMES
                else:
                    prep13, prep2 = self._write_slot(L, slot, e, raw)
                    bad = self._check_slot(L, slot, prep13, prep2)
                    names = self._CHECK_NAMES
                # formhp-v100landnosync-1110 (T0.3): inside an open land job the check flags STAY on the card (no host sync per expert);
                # end_job() evaluates the whole job with ONE sync. ``publish`` COMMITs at once and needs the verdict in this call -> old path.
                defer = self._job_here() and not publish
                flags = None if defer else bad.cpu().tolist()  # the one host sync
            if flags is None:
                # formhp-v100landnosync-1110 (T0.3): the pair flags of ``ingest_marlin`` (set on the card, s. there) ride along
                self._jobq.append((L, e, slot, bad, names, st, self.__dict__.pop("_pair_flags", None)))
            elif any(flags):
                self.stats["check_fail"] += 1
                what = [n for n, f in zip(names, flags) if f]
                raise V100IngestError(f"layer {L} expert {e} (local slot {slot}, {self.dev}): {'; '.join(what)} -- not landed, "
                                      "the slot stays free")
            self.owner[L][slot] = e
            self.state[L][slot] = LANDED
            _landed = True   # landed now, or deferred with the entry in the job queue and owner/state set: either way the slot stays claimed
        finally:
            if not _landed:
                # formhp-xid31-1112: kernels for this slot may already be queued (the write / check launched before the raise): the memory goes only behind a fence on
                # that stream and the card's current stream
                self._through(L, (slot,), locals().get("st"))
                self._unclaim(L, slot, self._fence_streams(locals().get("st"), torch.cuda.current_stream(self.dev)) if locals().get("st") is not None else None)   # not landed: the slot stays free AND uncommitted
        _ts = time.perf_counter()
        self._sync_experts_list(L)
        self._tm_add("synclist", time.perf_counter() - _ts)
        self.stats["ingest"] += 1
        self.stats["ingest_ms"].append((time.perf_counter() - t0) * 1e3)
        if publish:
            self.publish(L, e, stream=st)
        return slot

    # ------------------------------------------------------------------------------------------------ LAND from a FORM COPY (formhp_formstore)
    #: formhp-formstore-1117: the record of one expert = its NSH sub-slots of every arena field, in this order
    FORM_FIELD_ORDER = ("w13", "w2", "c13", "c2", "g13", "g2")

    def form_fields(self) -> Dict[str, Tuple[Tuple[int, ...], torch.dtype]]:
        """{field: (shape of ONE expert's part, dtype)} of this arena -- the record layout of the 1Cat form file (``formhp_formstore.record_layout``)."""
        v = self.x.view(self.x.layers[0])
        nsh = int(self.X.NSH)
        return {k: ((nsh,) + tuple(int(s) for s in v[k].shape[1:]), v[k].dtype) for k in self.FORM_FIELD_ORDER}

    def form_geometry(self) -> Dict[str, Any]:
        """What a 1Cat form file must have been built for (a mismatch refuses the file by name)."""
        return {"H": int(self.H), "I": int(self.I), "E": int(self.E), "NSH": int(self.X.NSH), "interleaved": bool(self.x.interleaved),
                "grouped": bool(self.grouped)}

    def form_supported(self) -> bool:
        return not self.grouped

    def ingest_form(self, L: int, e: int, rec: Mapping[str, torch.Tensor], *, slot: int, stream: Optional[torch.cuda.Stream] = None) -> int:
        """LAND of expert ``e`` of layer ``L`` from its FORM COPY ``rec`` ({field: the expert's NSH sub-slots}, pinned host memory): the same
        refusals and the same slot life cycle as :meth:`ingest_native` (claim, fence, owner / state LANDED, slot list), but the bytes are COPIED
        -- they are this arena's own bytes, written and checked (c) on a V100 when the form file was built (``formhp_formstore_build``); no
        conversion and no check run here. Asynchronous on ``stream``. -> the slot. ``rec`` may be what brings the bytes instead: called with the slot's fields (:meth:`land_from`)."""
        L, e, slot = int(L), int(e), int(slot)
        if L not in self.cap:
            raise V100IngestError(f"layer {L} is not on this card ({self.dev})")
        if not 0 <= e < self.E:
            raise V100IngestError(f"layer {L}: expert id {e} outside [0, {self.E})")
        if self.local_of(L, e) is not None:
            raise V100IngestError(f"layer {L} expert {e} is already in local slot {self.local_of(L, e)} of {self.dev}")
        if 0 <= slot < self.cap[L] and self.state[L][slot] == LENT:
            raise V100IngestError(f"layer {L}: local slot {slot} is LENT (its rows are un-mapped for a PF2b episode on {self.dev}): no write into it")
        if not 0 <= slot < self.cap[L] or self.state[L][slot] != FREE:
            raise V100IngestError(f"layer {L}: local slot {slot} is not free on {self.dev} (capacity {self.cap[L]}, "
                                  f"state {int(self.state[L][slot]) if 0 <= slot < self.cap[L] else 'out of range'})")
        self._claim(L, slot)
        t0 = time.perf_counter()
        st = stream or torch.cuda.current_stream(self.dev)
        nsh = int(self.X.NSH)
        a, b = slot * nsh, (slot + 1) * nsh
        try:
            with torch.cuda.stream(st):
                ev = self._fence.pop((L, slot), None)
                if ev is not None:
                    st.wait_event(ev)
                v = self.x.view(L)
                if callable(rec):
                    rec({k: v[k][a:b] for k in self.FORM_FIELD_ORDER})
                else:
                    for k in self.FORM_FIELD_ORDER:
                        v[k][a:b].copy_(rec[k], non_blocking=True)
        except BaseException:
            self._through(L, (slot,), st)
            self._unclaim(L, slot, self._fence_streams(st, torch.cuda.current_stream(self.dev)))
            raise
        self.owner[L][slot] = e
        self.state[L][slot] = LANDED
        self._sync_experts_list(L)
        self.stats["ingest"] += 1
        self.stats["form"] = self.stats.get("form", 0) + 1
        self.stats["ingest_ms"].append((time.perf_counter() - t0) * 1e3)
        return slot

    def land_from(self, L: int, e: int, put: Callable[[Dict[str, torch.Tensor]], None], *, slot: int, stream: Optional[torch.cuda.Stream] = None) -> int:
        """v100-direkt-qwen-1228: LANDED like a form copy, but ``put(the slot's fields)`` brings the bytes on ``stream``: out of another card, by way of :mod:`formhp_card_reform` where that one has another form.
        (``formhp_arena_1cat_raw.V100RawIngest.land_from`` for the forms every card shares.)"""
        return self.ingest_form(L, e, put, slot=slot, stream=stream)

    def ingest_form_many(self, L: int, items: Sequence[Tuple[int, int, Mapping[str, torch.Tensor]]], *,
                         stream: Optional[torch.cuda.Stream] = None) -> List[int]:
        """formhp-pf2b-v100yield-many-1126 (251): LAND of several experts of ONE layer from their form copies into NAMED slots -- ``items`` =
        [(expert, slot, rec)]. :meth:`ingest_form` for each, but the slots' granules are backed in ONE call (``claim_slots``: one account event
        and one log line for the group). Z1D48 (bd4946fd22), the residents of a lent tail coming home one by one: "YIELD HOME: 1045
        resident(s) ... in 2861.0 ms [records read 886 | rows written 1968 | waited for the card 4 ms]" -- 1.9 ms a resident in single claims.
        ALL OR NOTHING: every check runs before anything is backed; a refused backing backs nothing; a failed copy gives the group's granules
        back. Asynchronous on ``stream``. -> the slots."""
        L = int(L)
        if L not in self.cap:
            raise V100IngestError(f"layer {L} is not on this card ({self.dev})")
        todo: List[Tuple[int, int, Mapping[str, torch.Tensor]]] = []
        seen_s: set = set()
        seen_e: set = set()
        for e, slot, rec in items:
            e, slot = int(e), int(slot)
            if not 0 <= e < self.E:
                raise V100IngestError(f"layer {L}: expert id {e} outside [0, {self.E})")
            if e in seen_e or self.local_of(L, e) is not None:
                raise V100IngestError(f"layer {L} expert {e} is already on {self.dev} (or named twice): nothing landed")
            if not 0 <= slot < self.cap[L] or slot in seen_s:
                raise V100IngestError(f"layer {L}: local slot {slot} is out of range (capacity {self.cap[L]}) or named twice: nothing landed")
            if self.state[L][slot] == LENT:
                raise V100IngestError(f"layer {L}: local slot {slot} is LENT (its rows are un-mapped for a PF2b episode on {self.dev}): no write into it")
            if self.state[L][slot] != FREE:
                raise V100IngestError(f"layer {L}: local slot {slot} is not free on {self.dev} (state {int(self.state[L][slot])}): nothing landed")
            seen_s.add(slot)
            seen_e.add(e)
            todo.append((e, slot, rec))
        if not todo:
            return []
        slots = [sl for _e, sl, _r in todo]
        many = getattr(self.x, "claim_slots", None)
        _tc = time.perf_counter()
        if many is not None:
            try:
                many(L, slots)
            except Exception as exc:  # noqa: BLE001 -- a refused backing (device OOM): nothing of the group is backed (claim_slots rolls its own claims back)
                raise V100IngestError(f"layer {L}: {len(slots)} local slot(s) could not be backed ({type(exc).__name__}: {str(exc)[:140]}) -- not landed, "
                                      "the slots stay free") from exc
        else:
            done: List[int] = []
            try:
                for sl in slots:
                    self._claim(L, sl)
                    done.append(sl)
            except BaseException:
                if done:
                    self._unclaim_many(L, done, None)
                raise
        t0 = time.perf_counter()
        # formhp-pf2b-homesplit-1128 (318): what a group's landing spends BACKING its slots (the driver's granules) and what ISSUING its copies
        self.stats["form_claim_ms"] = float(self.stats.get("form_claim_ms", 0.0)) + (t0 - _tc) * 1e3
        st = stream or torch.cuda.current_stream(self.dev)
        nsh = int(self.X.NSH)
        try:
            with torch.cuda.stream(st):
                v = self.x.view(L)
                for e, slot, rec in todo:
                    ev = self._fence.pop((L, slot), None)
                    if ev is not None:
                        st.wait_event(ev)
                    a, b = slot * nsh, (slot + 1) * nsh
                    for k in self.FORM_FIELD_ORDER:
                        v[k][a:b].copy_(rec[k], non_blocking=True)
        except BaseException:
            self._through(L, slots, st)
            fence = self._fence_streams(st)
            self._unclaim_many(L, slots, fence[0] if fence else None)
            raise
        for e, slot, _rec in todo:
            self.owner[L][slot] = e
            self.state[L][slot] = LANDED
        self._sync_experts_list(L)
        self.stats["ingest"] += len(todo)
        self.stats["form"] = self.stats.get("form", 0) + len(todo)
        self.stats["form_many"] = self.stats.get("form_many", 0) + 1
        _ms = (time.perf_counter() - t0) * 1e3
        self.stats["ingest_ms"].append(_ms)
        self.stats["form_copy_ms"] = float(self.stats.get("form_copy_ms", 0.0)) + _ms
        return slots

    def _ingest_staged(self, L: int, e: int, raw: Mapping[str, Mapping[str, torch.Tensor]], stage: Tuple[Dict[str, torch.Tensor], int, int],
                       stream: Optional[Any]) -> int:
        """formhp-nospare-b5-1113 (NS4B5): LAND into the device buffer ``stage = (view, slot in the view, job)``: the same writer and the same check (c) as a landing into a row, on the
        buffer's own memory (the arena is not touched), one host sync, then remembered in ``staged`` for :meth:`commit_staged`."""
        view, idx, job = stage
        if not self.stage_supported():
            raise V100IngestError(f"layer {L} expert {e}: this arena cannot convert into a buffer (grouped form, or the check op wants the layer's 512-view)")
        if (L, e) in self.staged:
            raise V100IngestError(f"layer {L} expert {e} is already staged on {self.dev}")
        st = self._stage_stream(stream)
        t0 = time.perf_counter()
        with self._stage_cm(st):
            prep13, prep2 = self._write_slot(L, int(idx), e, raw, view=view)
            bad = self._check_slot(L, int(idx), prep13, prep2, view=view)
            flags = bad.cpu().tolist()   # the one host sync
        if any(flags):
            self.stats["check_fail"] += 1
            what = [n for n, f in zip(self._CHECK_NAMES, flags) if f]
            raise V100IngestError(f"layer {L} expert {e} (staged, {self.dev}): {'; '.join(what)} -- not staged")
        self.staged[(L, e)] = (view, int(idx), int(job))
        self.stats["staged"] = self.stats.get("staged", 0) + 1
        self.stats["ingest_ms"].append((time.perf_counter() - t0) * 1e3)
        return int(idx)

    def _job_here(self) -> bool:
        """formhp-v100landnosync-1110 (T0.3): is a land job open ON THIS THREAD? The job queue belongs to the thread that opened it
        (the peer's swap thread): a LAND from any other thread takes the old synchronous path instead of quietly deferring its check
        into a job that thread never evaluates. Reads only ``getattr`` state -- a stub ingest built by ``__new__`` answers "no job"."""
        return getattr(self, "_jobq", None) is not None and getattr(self, "_job_tid", None) == threading.get_ident()

    def _tm_add(self, key: str, dt: float) -> None:
        """formhp-z2r5-1116: host-side seconds of the LAND job's parts (claim / slot-list sync), summed per job for the ``V100-LAND-SPLIT`` line. Plain ``perf_counter`` stamps: no host sync, no event."""
        tm = self.__dict__.setdefault("_tm", {})
        tm[key] = tm.get(key, 0.0) + float(dt)

    def tm_take(self) -> Dict[str, float]:
        """The job's stamps so far, and a fresh book (``OneCatArenaIO.end_job`` prints them)."""
        tm = self.__dict__.get("_tm") or {}
        self.__dict__["_tm"] = {}
        return dict(tm)

    def begin_job(self, job: Optional[int] = None) -> None:
        """formhp-v100landnosync-1110 (T0.3): open a LAND job whose per-expert check is NOT read back to the host. Every
        :meth:`ingest_native` between this call and :meth:`end_job` keeps its check flags on the card; ``end_job`` evaluates the
        whole job with ONE host sync. Without this call (or with ``FLLIPER_FORMHP_V100_LAND_NOSYNC=0``) every LAND checks as
        before. The job is bound to the calling thread. A stuck, never-evaluated job is dropped here: its slots go back with the
        caller's rollback."""
        self.__dict__["_tm"] = {}   # formhp-z2r5-1116: the V100-LAND-SPLIT stamps of THIS job
        self._job_ev0 = None
        if not land_nosync_on():
            return
        self._jobq = []
        self._job_tid = threading.get_ident()
        self._job_id = job
        self._job_t0 = time.perf_counter()
        try:   # formhp-z2r5-1116: the job's GPU window = a CUDA event pair (no synchronize here; end_job reads the pair after the flags' one sync). Best effort: a CPU double has none.
            if torch.device(self.dev).type == "cuda":
                ev0 = torch.cuda.Event(enable_timing=True)
                ev0.record(torch.cuda.current_stream(self.dev))
                self._job_ev0 = ev0
        except Exception:  # noqa: BLE001 -- an instrument never costs a LAND
            self._job_ev0 = None

    def abort_job(self) -> None:
        """formhp-v100landnosync-1110 (T0.3): give the open land job up WITHOUT evaluating it (no host sync, no verdict): the
        caller clears the slots it already landed, per ``rollback`` / :meth:`release`. For the error branch of a job -- the
        collected flags of a job nobody will read must not keep later LANDs on the deferred path."""
        self._jobq = None

    def end_job(self) -> Dict[str, Any]:
        """formhp-v100landnosync-1110 (T0.3): close the LAND job of :meth:`begin_job` and answer for it: ``dict(n, syncs, failed, ms,
        relands)`` -- ``failed`` = the experts that are NOT held after the job, ``relands`` = the experts re-landed from the checkpoint.
        ONE host sync for the whole job (a single ``torch.cat`` of every collected row + one ``cpu()``): a row carries the check flags of
        :meth:`ingest_native` and, for a Marlin payload, the four pair flags of :meth:`_ingest_marlin_job`. Everything after that read is
        host-side bookkeeping. An expert whose pair was not usable is re-landed FROM THE CHECKPOINT in the very same host-named slot and
        logged by name (never silently); an expert whose check itself failed gets its slot back (it was never published: no
        ``release()``, no g2l store, no event). When experts ended up not held, the raise names the first one in the old wording and
        carries every such pair on ``exc.failed``."""
        q = getattr(self, "_jobq", None)
        self._jobq = None
        if not q:
            return dict(n=0, syncs=0, failed=0)
        n = len(q)
        t0 = getattr(self, "_job_t0", None)
        rows: List[torch.Tensor] = []
        for ent in q:
            (_L, _e, _s, b, _nm, _st, pf) = ent[:7]
            if b is None:   # formhp-z2r5-1116: an expert of a LAND BLOCK -- its flags (5 check + 4 pair) ride in the block's ONE flat row, carried by the block's first entry
                if len(ent) > 7 and ent[7] is not None:
                    rows.append(ent[7])
                continue
            rows.append(b.reshape(-1).to(torch.uint8))
            if pf is not None:
                rows.append(pf.reshape(-1).to(torch.uint8))
        st0 = q[0][5]
        with torch.cuda.stream(st0):                     # the flags were produced on the landing stream: read them THERE (stream order is the proof they are done)
            for ent in q:
                if ent[5] is not None and ent[5] is not st0:
                    st0.wait_stream(ent[5])
            flat = torch.cat(rows).cpu()                 # the job's ONE host sync
        gpu_ms: Optional[float] = None
        ev0 = self.__dict__.pop("_job_ev0", None)
        if ev0 is not None:   # formhp-z2r5-1116: the job's GPU window (begin_job's event -> an event behind the flags' read); the stream is past it, so this waits for nothing
            try:
                ev1 = torch.cuda.Event(enable_timing=True)
                ev1.record(st0)
                ev1.synchronize()
                gpu_ms = float(ev0.elapsed_time(ev1))
            except Exception:  # noqa: BLE001 -- an instrument never costs a LAND
                gpu_ms = None
        self._last_gpu_ms = gpu_ms
        words = flat.tolist()
        give: List[Tuple[int, int, int]] = []            # slots to hand back
        reland: List[Tuple[int, int, int, Any]] = []     # experts whose pair was not usable
        failed: List[Tuple[int, int, str]] = []          # what is NOT held after this job, with the message that says why
        hits = 0
        at = 0
        for ent in q:
            (L, e, slot, b, names, st, pf) = ent[:7]
            k = int(b.numel()) if b is not None else len(names)   # formhp-z2r5-1116: a block expert has no tensor of its own: its flags are the next 5 + 4 words
            flags = words[at:at + k]
            at += k
            pfw: Optional[List[Any]] = None
            if pf is not None or b is None:
                pfw, at = words[at:at + 4], at + 4
            valid = pay_ok = tab_ok = guard_ok = False
            pair_bad = False
            if pfw is not None:
                valid, pay_ok, tab_ok, guard_ok = [bool(v) for v in pfw]
                pair_bad = not valid
            check_bad = bool(any(flags)) and not pair_bad   # with an unusable pair the check flags are its consequence, not a second fault
            if pfw is not None and valid and not pay_ok:
                self._exact_hits = getattr(self, "_exact_hits", 0) + 1     # landed with the checkpoint's pair off the table
                hits += 1
            if pfw is not None and not pay_ok and tab_ok and not guard_ok:
                self._exact_guard_miss = nm = getattr(self, "_exact_guard_miss", 0) + 1
                if nm <= 4 or (nm & (nm - 1)) == 0:
                    self.log(f"[v100ingest] exact global table GUARD layer {L} expert {e}: payload's processed globals differ from "
                             f"the table's -> checkpoint landing (guard miss #{nm}, found at the job end)")
            if pair_bad:
                why = ("guard: payload's processed globals differ from the table's" if tab_ok and not guard_ok
                       else "no usable table pair (gate / up differ, not finite > 0, layer unreadable, or switch off)")
                self._ckpt_fallbacks = nm = getattr(self, "_ckpt_fallbacks", 0) + 1
                if nm <= 4 or (nm & (nm - 1)) == 0:
                    self.log(f"[v100ingest] layer {L} expert {e}: payload without an exact fp32 global pair, no table pair ({why}) "
                             f"-> landed from the checkpoint (exact), fallback #{nm} (found at the job end)")
            if check_bad:
                self.stats["check_fail"] += 1
                what = [nm for nm, f in zip(names, flags) if f]
                failed.append((L, e, f"layer {L} expert {e} (local slot {slot}, {self.dev}): {'; '.join(what)} -- not landed, "
                               "the slot stays free"))
            if pair_bad or check_bad:
                give.append((L, e, slot))
                if pair_bad:
                    reland.append((L, e, slot, st))
        gfence: List[Any] = []
        if give:   # formhp-xid31-1112: ONE fence for the batch: the landing stream(s) of the job (their write / check kernels) + the CALLING thread's current stream. NOT the round stream: the calling thread (swap) does not own it, and a failed expert was never published (g2l never named the slot), so no round reads it -- since the readers are limited to published slots (V100Experts.expand_window / occupancy_into), a free or landed slot is nobody's read
            gfence = self._fence_streams(*({id(ent[5]): ent[5] for ent in q if ent[5] is not None}.values()), torch.cuda.current_stream(self.dev))
        for (L, e, slot) in give:
            self.owner[L][slot] = -1  # the answer said no: the slot is free again, the expert list shrinks back
            self.state[L][slot] = FREE
            self._unclaim(L, slot, gfence)  # the claim of ingest_native follows the occupant: empty slot -> granules back, behind the batch fence (a failed expert was never published)
            self._sync_experts_list(L)
            self.stats["ingest"] -= 1
        # the re-lands run with the queue CLOSED on purpose: the fallback takes the old synchronous path, one expert at a time
        relands = 0
        for (L, e, slot, st) in reland:
            try:
                self.ingest_checkpoint(L, e, slot=slot, stream=st)
                relands += 1
            except Exception as exc:  # noqa: BLE001 -- any refusal / unreadable shard of the fallback is NAMED here (NACK of the job), never a dead swap thread
                failed.append((L, e, f"checkpoint landing at the job end failed: {exc if isinstance(exc, V100IngestError) else type(exc).__name__ + ': ' + str(exc)}"))
        ms = (time.perf_counter() - t0) * 1e3 if t0 is not None else 0.0
        self.log(f"FEATURE-EFFECT name=v100-land-nosync job={getattr(self, '_job_id', None)} experts={n} syncs={1 + relands} "
                 f"syncs_per_expert={(1 + relands) / n:.2f} failed={len(failed)} ckpt_relands={relands} table_hits={hits} ms={ms:.1f} "
                 f"on={int(land_nosync_on())} (formhp-v100landnosync-1110 T0.3: one host sync per LAND job instead of one per expert)")
        if failed:
            L, e, msg = failed[0]
            rest = [(fL, fe) for (fL, fe, _fm) in failed]
            more = "" if len(rest) <= 1 else f" (and {len(rest) - 1} more expert(s) of this job: {rest[1:]})"
            exc = V100IngestError(f"{msg}{more}")
            exc.layer, exc.expert, exc.failed = L, e, rest
            raise exc
        return dict(n=n, syncs=1 + relands, failed=0, ms=ms, relands=relands, gpu_ms=gpu_ms)   # every checkpoint re-land is its own (named) sync

    def _write_slot(self, L: int, l: int, e: int, raw: Mapping[str, Mapping[str, torch.Tensor]], view: Optional[Dict[str, torch.Tensor]] = None):
        """The per-expert body of ``V100Experts._load_layer`` for ONE local slot (4 sub-slots). [the sibling has no single-slot
        writer; S7 draft §5 names the factoring]"""
        X, x, ops, dev = self.X, self.x, self.ops, self.dev
        NSH, IS = int(X.NSH), int(X.IS)
        I, H = NSH * IS, int(X.H)
        want = {"gate_proj": ((I, H // 2), (I, H // 16)), "up_proj": ((I, H // 2), (I, H // 16)), "down_proj": ((H, I // 2), (H, I // 16))}
        for p in PROJ:
            t = raw[p]
            w, s, s2 = t["weight"], t["weight_scale"], t["weight_scale_2"]
            if (w.dtype != torch.uint8 or s.dtype != torch.float8_e4m3fn or s2.dtype != torch.float32 or s2.numel() != 1
                    or tuple(w.shape) != want[p][0] or tuple(s.shape) != want[p][1]):
                raise V100IngestError(f"layer {L} expert {e} {p}: not ModelOpt NVFP4 of this model (uint8 {want[p][0]} / e4m3 "
                                      f"{want[p][1]} / fp32 scalar), got {w.dtype} {tuple(w.shape)} / {s.dtype} {tuple(s.shape)} / "
                                      f"{s2.dtype} {s2.numel()}")
        g = torch.stack([raw[p]["weight_scale_2"].reshape(()).to(dev, torch.float32) for p in PROJ])
        self._gl_bad = ~(torch.isfinite(g).all() & (g > 0).all())  # joins the check's flags: no extra host sync here
        gg, gu, gd = g[0], g[1], g[2]
        gw, uw, dw = (raw[p]["weight"].to(dev, non_blocking=True) for p in PROJ)
        gs, us, ds = (raw[p]["weight_scale"].to(dev, non_blocking=True) for p in PROJ)
        v = view if view is not None else x.view(L)   # formhp-nospare-b5-1113: a staged landing writes the buffer's own view
        a, b = l * NSH, (l + 1) * NSH
        # the 4 shards at once where the op allows (S7 measurement: per-shard torch ops were launch-bound, 1.8 ms per expert);
        # the same arithmetic as _load_layer -- shard s = inter rows s*IS:(s+1)*IS, its W2 columns s*IS/2:(s+1)*IS/2 bytes
        pk13 = torch.cat([gw.reshape(NSH, IS, H // 2), uw.reshape(NSH, IS, H // 2)], 1)  # [4, 2*IS, H/2] = (gate, up) rows
        codes13 = torch.stack([pk13 & 15, pk13 >> 4], -1).flatten(-2).transpose(1, 2).contiguous()  # [4, H, 2*IS] (_unpack_codes)
        sc13 = torch.cat([gs.reshape(NSH, IS, H // 16), us.reshape(NSH, IS, H // 16)], 1)  # [4, 2*IS, H/16] e4m3
        f13 = sc13.float()
        f13[:, :IS] *= gg
        f13[:, IS:] *= gu
        f13 = f13.half().transpose(1, 2).contiguous()  # [4, H/16, 2*IS]
        pk2 = dw.reshape(H, NSH, IS // 2).permute(1, 0, 2)  # [4, H, IS/2]
        codes2 = torch.stack([pk2 & 15, pk2 >> 4], -1).flatten(-2).transpose(1, 2).contiguous()  # [4, IS, H]
        sc2 = ds.reshape(H, NSH, IS // 16).permute(1, 0, 2)  # [4, H, IS/16] e4m3
        f2 = (sc2.float() * gd).half().transpose(1, 2).contiguous()  # [4, IS/16, H]
        prep13 = torch.empty(NSH, 160, 320, dtype=torch.float16, device=dev)
        prep2 = torch.empty(NSH, 10, 2560, dtype=torch.float16, device=dev)
        for s in range(NSH):
            p13 = ops.nvfp4_sm70_prepare(codes13[s], f13[s], 16, x.interleaved)
            v["w13"][a + s].copy_(p13[0].view(2560, 40))
            prep13[s] = p13[1].view(160, 320)
            p2 = ops.nvfp4_sm70_prepare(codes2[s], f2[s], 16, False)
            v["w2"][a + s].copy_(p2[0].view(160, 320))
            prep2[s] = p2[1].view(10, 2560)
        v["c13"][a:b] = sc13.view(torch.uint8).transpose(1, 2).reshape(NSH, -1)[:, x.perm13].view(NSH, 160, 320)
        v["c2"][a:b] = sc2.view(torch.uint8).transpose(1, 2).reshape(NSH, -1)[:, x.perm2].view(NSH, 10, 2560)
        v["g13"][a:b] = g[:2].view(1, 2)
        v["g2"][a:b] = g[2:].view(1, 1)
        return prep13, prep2

    def _check_slot(self, L: int, l: int, prep13: torch.Tensor, prep2: torch.Tensor, view: Optional[Dict[str, torch.Tensor]] = None) -> torch.Tensor:
        """Check (c) of ``V100Experts._check_layer`` for the 4 sub-slots of local slot ``l``: bool [4] on the card (no sync)."""
        X, x, ops = self.X, self.x, self.ops
        NSH = int(X.NSH)
        a, b = l * NSH, (l + 1) * NSH
        v = view if view is not None else x.view(L)   # formhp-nospare-b5-1113: the buffer's view for a staged landing (the 4-sub-slot workspace only: ``stage_supported``)
        c13, c2, g13, g2 = v["c13"][a:b], v["c2"][a:b], v["g13"][a:b], v["g2"][a:b]
        bad = X._bad_codes(c13).flatten().any() | X._bad_codes(c2).flatten().any()
        gcol = torch.where(x.gcol_gate[None, :], g13[:, 0:1], g13[:, 1:2])
        exp13 = (c13.view(torch.float8_e4m3fn).float() * gcol[:, None, :]).half()
        exp2 = (c2.view(torch.float8_e4m3fn).float() * g2[:, :, None]).half()
        mis_prep = (prep13 != exp13).any() | (prep2 != exp2).any()
        ws13, ws2, _ = self._ws
        n = ws13.shape[0]
        if n == NSH:
            src = (c13, g13, c2, g2)
            o13, o2 = ws13, ws2
            lk = None
        else:  # the op wants 512 rows: formhp-xid31-1112 -- the slot's 4 sub-slots go into the PRIVATE 512-row source, never the arena's window
            s13, sg13, s2, sg2 = self._ws_src
            lk = self._ws_src_lock
            src = (s13, sg13, s2, sg2)
            o13, o2 = ws13[:NSH], ws2[:NSH]         # row i of the private source = sub-slot i (the expansion is row-wise; the slot starts at a multiple of 4)
        if lk is not None:
            lk.acquire()                # host threads only: one check at a time owns the private source (the device order is the stream's: every check enqueues on the swap stream)
        try:
            if lk is not None:
                # formhp-v100arena-1112 (H1): the copies sit INSIDE the try -- a copy that raises (a shape / device error) must still give the lock back; before, the lock was
                # taken ahead of the try and a failing copy kept it for good (every later check on this ingest then blocked)
                s13[:NSH].copy_(c13)
                sg13[:NSH].copy_(g13)
                s2[:NSH].copy_(c2)
                sg2[:NSH].copy_(g2)
            mis = []
            for fast in (False, True):
                ops.nvfp4_expand_raw_scales_sm70_out(ws13, src[0], src[1], x.interleaved, fast)
                ops.nvfp4_expand_raw_scales_sm70_out(ws2, src[2], src[3], False, fast)
                e13 = (exp13.float() * 16384.0).half() if fast else exp13
                e2 = (exp2.float() * 16384.0).half() if fast else exp2
                mis.append((o13 != e13).any() | (o2 != e2).any())
        finally:
            if lk is not None:
                lk.release()
        return torch.stack([bad, mis_prep, mis[0], mis[1], self._gl_bad])

    # ------------------------------------------------------------------------------------------------ formhp-z2r5-1116: BLOCK LANDING
    # A LAND run of one layer lands in BLOCKS of G experts. The per-expert path (``ingest_native`` -> ``_write_slot`` -> ``_check_slot``) spends ~175 torch / driver calls on each
    # expert (Z2V2: 7.2 ms for an expert whose link share is 0.8 ms); everything here that does not have to be per expert is one call per block: the host->card copy of
    # the block's mailbox rows, the exact-pair decision, the Marlin -> checkpoint gather, the unpack / scale arithmetic of ``_write_slot``, the arena writes (index_copy_), check (c)
    # (ONE run of the expansion op over up to 128 experts of the private 512-row source), the slot claim (``claim_slots``), the slot-list sync and the flag read of ``end_job``.
    # What stays per sub-slot is the 1Cat op ``nvfp4_sm70_prepare`` (8 calls an expert, a CUDA op this change does not touch). Every step is the same arithmetic on the same bytes as the
    # per-expert path with a leading batch dimension (integer / elementwise ops, fp32 multiplies by the same scalars): a test lands the same experts both ways and compares the arena.
    def block_why_not(self) -> Optional[str]:
        """None = a LAND block can run now; else the named reason (the arena hook lands the experts one by one)."""
        off = self.__dict__.get("_block_off")
        if off:
            return str(off)
        if getattr(self, "grouped", False):
            return "grouped form (its own single-slot writer and check)"
        if not self._job_here():
            return "no LAND job open on this thread (begin_job): the block's check flags need the job queue"
        return None

    def _iota(self, n: int) -> torch.Tensor:
        """``arange(>= n)`` int64 ON THE CARD, made once (a kernel, not a host copy). The block's index tensors are views of it (``_idx``): a ``torch.tensor(list, device=card)`` would be a
        pageable host->card copy that waits for the stream -- a host sync per block on the swap thread, exactly what the job queue exists to avoid."""
        t = self.__dict__.get("_iota_t")
        if t is None or int(t.numel()) < int(n):
            t = torch.arange(max(int(n), int(self.E), 4096), dtype=torch.long, device=self.dev)
            self.__dict__["_iota_t"] = t
        return t

    def _idx(self, starts: Sequence[int], width: int) -> torch.Tensor:
        """int64 index tensor on the card = ``[s*width .. s*width+width)`` for every ``s`` in ``starts``, concatenated (slices of :meth:`_iota`: no host copy)."""
        io = self._iota((max(int(s) for s in starts) + 1) * int(width))
        parts = [io[int(s) * int(width):(int(s) + 1) * int(width)] for s in starts]
        return parts[0].clone() if len(parts) == 1 else torch.cat(parts)

    def _block_pair(self, L: int, es: Sequence[int], fields: Mapping[str, torch.Tensor], exact: torch.Tensor, g: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """:meth:`_ingest_marlin_job_body`'s decision for ``g`` experts at once, all on the card: (pair fp32 ``[g, 2]``, flags bool ``[g, 4]`` = valid / payload's own pair / table pair / guard)."""
        nl = load_layouts_lib()
        dev = self.dev
        ex = exact.to(torch.float32)
        pay_ok = torch.isfinite(ex).all(1) & (ex > 0).all(1)
        f0 = torch.zeros(g, dtype=torch.bool, device=dev)
        tab_ok, guard_ok, pair = f0, f0, ex
        if exact_table_on():
            arr = self._exact_layer_dev(L)
            if arr is not None and min(es) >= 0 and max(es) < int(arr.shape[0]) and "gs13" in fields and "gs2" in fields:
                tp = arr[self._idx(es, 1)]
                tab_ok = torch.isfinite(tp).all(1)
                guard_ok = nl.exact_globals_agree(tp, fields["gs13"].reshape(g, -1)[:, 0], fields["gs2"].reshape(g, -1)[:, 0], on_device=True)
                pair = torch.where(pay_ok[:, None], ex, tp)
        valid = pay_ok | (tab_ok & guard_ok)
        return pair, torch.stack([valid, pay_ok, tab_ok, guard_ok], 1)

    def _block_convert(self, blk: torch.Tensor, base: int, codec: Any, g: int) -> Tuple[torch.Tensor, ...]:
        """:meth:`marlin_to_checkpoint` of ``g`` payloads (rows of ``blk`` at column ``base``): (w13 u8 ``[g, 2I, H/2]``, s13 e4m3 ``[g, 2I, H/16]``, w2 u8 ``[g, H, I/2]``, s2 e4m3 ``[g, H, I/16]``).
        The same gather tables, the same shift / mask arithmetic (uint8, in place to keep the temporaries to two row blocks), only with a leading batch dimension."""
        nl = load_layouts_lib()
        H, I = self.H, self.I

        def fb(f: str) -> torch.Tensor:
            a, nb = codec.offsets[f]
            return blk[:g, base + a:base + a + nb]

        def w_m2n(f: str, n: int, k: int) -> torch.Tensor:
            lo_b, lo_s, hi_b, hi_s = self._tables(("w", n, k), lambda: nl._weight_gather_tables(n, k))
            qb = fb(f)
            out = qb.index_select(1, lo_b)
            out >>= lo_s
            out &= 0xF
            hi = qb.index_select(1, hi_b)
            hi >>= hi_s
            hi &= 0xF
            hi <<= 4
            out |= hi
            del hi
            return out.reshape(g, n, k // 2)

        def s_m2r(f: str, rows: int, kb: int) -> torch.Tensor:
            pos, lut = self._tables(("s", rows, kb), lambda: (nl._scale_gather_table(rows, kb), nl._scale_luts()[1]))
            sel = fb(f).index_select(1, pos)
            return lut.index_select(0, sel.reshape(-1).int()).view(torch.float8_e4m3fn).reshape(g, rows, kb)

        return w_m2n("w13", 2 * I, H), s_m2r("s13", 2 * I, H // 16), w_m2n("w2", H, I), s_m2r("s2", H, I // 16)

    def _block_write(self, L: int, slots: Sequence[int], conv: Tuple[torch.Tensor, ...], pair: torch.Tensor, g: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """:meth:`_write_slot` for ``g`` experts: the same unpack / scale arithmetic with the leading dimension ``g * NSH``, the 1Cat prepare per sub-slot, ONE ``index_copy_`` per arena field.
        -> (prep13, prep2 = the prepared fp16 scales of check (c), gl_bad bool ``[g]``, idx = the arena sub-slot rows written)."""
        X, x, ops, dev = self.X, self.x, self.ops, self.dev
        NSH, IS, H = int(X.NSH), int(X.IS), int(X.H)
        n4 = g * NSH
        w13, s13, w2, s2 = conv
        gm = torch.stack([pair[:, 0], pair[:, 0], pair[:, 1]], 1)               # (gate, up, down) globals of an expert as _write_slot's ``g`` (marlin_to_checkpoint gives gate == up)
        gl_bad = ~(torch.isfinite(gm).all(1) & (gm > 0).all(1))
        gg4, gu4, gd4 = (gm[:, i].repeat_interleave(NSH) for i in range(3))
        pk = w13.reshape(g, 2, NSH, IS, H // 2).transpose(1, 2).reshape(n4, 2 * IS, H // 2)       # per shard: its gate rows, then its up rows
        del w13
        t = torch.empty(n4, 2 * IS, H, dtype=torch.uint8, device=dev)
        torch.bitwise_and(pk, 15, out=t[..., 0::2])
        torch.bitwise_right_shift(pk, 4, out=t[..., 1::2])
        del pk
        codes13 = t.transpose(1, 2).contiguous()                                  # [n4, H, 2*IS]
        sc13 = s13.reshape(g, 2, NSH, IS, H // 16).transpose(1, 2).reshape(n4, 2 * IS, H // 16)
        del s13, t
        f13 = sc13.float()
        f13[:, :IS] *= gg4[:, None, None]
        f13[:, IS:] *= gu4[:, None, None]
        f13 = f13.half().transpose(1, 2).contiguous()                             # [n4, H/16, 2*IS]
        pk = w2.reshape(g, H, NSH, IS // 2).permute(0, 2, 1, 3).reshape(n4, H, IS // 2)
        del w2
        t = torch.empty(n4, H, IS, dtype=torch.uint8, device=dev)
        torch.bitwise_and(pk, 15, out=t[..., 0::2])
        torch.bitwise_right_shift(pk, 4, out=t[..., 1::2])
        del pk
        codes2 = t.transpose(1, 2).contiguous()                                   # [n4, IS, H]
        sc2 = s2.reshape(g, H, NSH, IS // 16).permute(0, 2, 1, 3).reshape(n4, H, IS // 16)
        del s2, t
        f2 = (sc2.float() * gd4[:, None, None]).half().transpose(1, 2).contiguous()           # [n4, IS/16, H]
        iw13, iw2, pr13, pr2 = [], [], [], []
        for j in range(n4):
            p13 = ops.nvfp4_sm70_prepare(codes13[j], f13[j], 16, x.interleaved)
            iw13.append(p13[0].view(2560, 40))
            pr13.append(p13[1].view(160, 320))
            p2 = ops.nvfp4_sm70_prepare(codes2[j], f2[j], 16, False)
            iw2.append(p2[0].view(160, 320))
            pr2.append(p2[1].view(10, 2560))
        del codes13, codes2, f13, f2
        v = x.view(L)
        idx = self._idx(slots, NSH)
        v["w13"].index_copy_(0, idx, torch.stack(iw13).to(v["w13"].dtype))
        v["w2"].index_copy_(0, idx, torch.stack(iw2).to(v["w2"].dtype))
        prep13 = torch.stack(pr13).to(torch.float16)
        prep2 = torch.stack(pr2).to(torch.float16)
        del iw13, iw2, pr13, pr2
        v["c13"].index_copy_(0, idx, sc13.view(torch.uint8).transpose(1, 2).reshape(n4, -1)[:, x.perm13].view(n4, 160, 320))
        v["c2"].index_copy_(0, idx, sc2.view(torch.uint8).transpose(1, 2).reshape(n4, -1)[:, x.perm2].view(n4, 10, 2560))
        v["g13"].index_copy_(0, idx, torch.stack([gm[:, 0], gm[:, 1]], 1).repeat_interleave(NSH, 0))
        v["g2"].index_copy_(0, idx, gm[:, 2:3].repeat_interleave(NSH, 0))
        return prep13, prep2, gl_bad, idx

    def _block_check(self, L: int, slots: Sequence[int], idx: torch.Tensor, prep13: torch.Tensor, prep2: torch.Tensor, gl_bad: torch.Tensor, g: int) -> torch.Tensor:
        """Check (c) of ``g`` landed experts: bool ``[g, 5]`` in :data:`_CHECK_NAMES` order. The op that wants 512 rows runs ONCE over the block (its rows copied from the stored arena
        sub-slots into the private 512-row source: never the arena's own window); a card whose op takes 4 rows runs the slot's own check per expert (:meth:`_check_slot`)."""
        X, x, ops = self.X, self.x, self.ops
        NSH = int(X.NSH)
        n4 = g * NSH
        ws13, ws2, _ = self._ws
        if int(ws13.shape[0]) != 512 or self._ws_src is None or n4 > 512:
            outs = []
            for j, slot in enumerate(slots):
                self._gl_bad = gl_bad[j]
                outs.append(self._check_slot(L, int(slot), prep13[j * NSH:(j + 1) * NSH], prep2[j * NSH:(j + 1) * NSH]))
            return torch.stack(outs)
        v = x.view(L)
        s13, sg13, s2, sg2 = self._ws_src
        with self._ws_src_lock:   # host threads only: one check at a time owns the private source (the device order is the stream's)
            torch.index_select(v["c13"], 0, idx, out=s13[:n4])
            torch.index_select(v["g13"], 0, idx, out=sg13[:n4])
            torch.index_select(v["c2"], 0, idx, out=s2[:n4])
            torch.index_select(v["g2"], 0, idx, out=sg2[:n4])
            c13, g13, c2, g2 = s13[:n4], sg13[:n4], s2[:n4], sg2[:n4]
            bad = X._bad_codes(c13).reshape(g, -1).any(1) | X._bad_codes(c2).reshape(g, -1).any(1)
            gcol = torch.where(x.gcol_gate[None, :], g13[:, 0:1], g13[:, 1:2])
            exp13 = (c13.view(torch.float8_e4m3fn).float() * gcol[:, None, :]).half()
            exp2 = (c2.view(torch.float8_e4m3fn).float() * g2[:, :, None]).half()
            mis_prep = (prep13 != exp13).reshape(g, -1).any(1) | (prep2 != exp2).reshape(g, -1).any(1)
            mis = []
            for fast in (False, True):
                ops.nvfp4_expand_raw_scales_sm70_out(ws13, s13, sg13, x.interleaved, fast)
                ops.nvfp4_expand_raw_scales_sm70_out(ws2, s2, sg2, False, fast)
                e13 = (exp13.float() * 16384.0).half() if fast else exp13
                e2 = (exp2.float() * 16384.0).half() if fast else exp2
                mis.append((ws13[:n4] != e13).reshape(g, -1).any(1) | (ws2[:n4] != e2).reshape(g, -1).any(1))
        return torch.stack([bad, mis_prep, mis[0], mis[1], gl_bad], 1)

    def ingest_block(self, L: int, items: Sequence[Tuple[int, int]], blk: torch.Tensor, *, base: int, stream: Optional[torch.cuda.Stream] = None) -> List[int]:
        """LAND of ``items = [(expert, slot)]`` of ONE layer from ``g`` Marlin payloads (uint8 rows of ``blk``, payload at column ``base``: the mailbox rows copied to the card in one go).
        Needs an open land job (the check flags join its queue, ``end_job`` answers for them). All or nothing for THIS block: a refusal (a slot not free, a refused backing) lands none
        of it and gives its claims back; what earlier blocks landed stays the job's (the caller's rollback). ``BlockUnsupported`` = this block cannot run here (nothing was touched).
        -> the slots, in order."""
        L = int(L)
        why = self.block_why_not()
        if why:
            raise BlockUnsupported(why)
        g = len(items)
        if g == 0:
            return []
        es = [int(e) for e, _s in items]
        slots = [int(s) for _e, s in items]
        if L not in self.cap:
            raise V100IngestError(f"layer {L} is not on this card ({self.dev})")
        if len(set(es)) != g or len(set(slots)) != g:
            raise BlockUnsupported("an expert or a slot is named twice in one block")
        for e, slot in zip(es, slots):   # the same refusals, in the same words, as ingest_native
            if not 0 <= e < self.E:
                raise V100IngestError(f"layer {L}: expert id {e} outside [0, {self.E})")
            if self.local_of(L, e) is not None:
                raise V100IngestError(f"layer {L} expert {e} is already in local slot {self.local_of(L, e)} of {self.dev}")
            if 0 <= slot < self.cap[L] and self.state[L][slot] == LENT:
                raise V100IngestError(f"layer {L}: local slot {slot} is LENT (its rows are un-mapped for a PF2b episode on {self.dev}): no write into it")
            if not 0 <= slot < self.cap[L] or self.state[L][slot] != FREE:
                raise V100IngestError(f"layer {L}: local slot {slot} is not free on {self.dev} (capacity {self.cap[L]}, "
                                      f"state {int(self.state[L][slot]) if 0 <= slot < self.cap[L] else 'out of range'})")
        codec = marlin_codec(self.H, self.I)
        if int(blk.shape[0]) < g or int(blk.shape[1]) < int(base) + int(codec.nbytes) or blk.dtype != torch.uint8:
            raise BlockUnsupported(f"block rows are {tuple(blk.shape)} {blk.dtype}, a payload needs {int(base) + int(codec.nbytes)} B a row")
        t0 = time.perf_counter()
        _tc = time.perf_counter()
        cs = getattr(self.x, "claim_slots", None)
        try:
            if cs is not None:
                cs(L, slots)   # ONE claim for the block (one account event "land", slots = g)
            else:
                done: List[int] = []
                try:
                    for s_ in slots:
                        self._claim(L, s_)
                        done.append(s_)
                except Exception:
                    for s_ in done:
                        self._unclaim(L, s_)
                    raise
        except V100IngestError:
            raise
        except Exception as exc:  # noqa: BLE001 -- a refused backing (device OOM) = this block is refused by name, the slots stay free and uncommitted
            raise V100IngestError(f"layer {L}: local slots {slots} could not be backed ({type(exc).__name__}: {str(exc)[:140]}) -- not landed, the slots stay free") from exc
        self._tm_add("claim", time.perf_counter() - _tc)
        _landed = False
        st = None
        try:
            st = stream or torch.cuda.current_stream(self.dev)
            with torch.cuda.stream(st):
                for slot in slots:
                    ev = self._fence.pop((L, slot), None)
                    if ev is not None:
                        st.wait_event(ev)   # rounds launched before the release that freed this slot are done reading it
                cl = codec_lib()
                fields = cl.payload_views(codec, blk[:g], int(base))
                exact = cl.exact_view(codec, blk[:g], int(base))
                pair, pflags = self._block_pair(L, es, fields, exact, g)
                conv = self._block_convert(blk, int(base), codec, g)
                prep13, prep2, gl_bad, idx = self._block_write(L, slots, conv, pair, g)
                del conv
                flags5 = self._block_check(L, slots, idx, prep13, prep2, gl_bad, g)
                flat = torch.cat([flags5, pflags], 1).to(torch.uint8).reshape(-1)
            for j, (e, slot) in enumerate(zip(es, slots)):   # the job queue: one entry an expert, the block's one flat flag row on its first
                self._jobq.append((L, e, slot, None, self._CHECK_NAMES, st, None, flat if j == 0 else None))
                self.owner[L][slot] = e
                self.state[L][slot] = LANDED
            _landed = True
        finally:
            if not _landed:
                # kernels of this block may already be queued: the memory goes only behind a fence on the landing stream and the calling thread's current stream (formhp-xid31-1112)
                self._through(L, slots, st)
                fence = self._fence_streams(st, torch.cuda.current_stream(self.dev)) if st is not None else []
                self._unclaim_many_waiting(L, slots, fence)
        _ts = time.perf_counter()
        self._sync_experts_list(L)
        self._tm_add("synclist", time.perf_counter() - _ts)
        self.stats["ingest"] += g
        dt = (time.perf_counter() - t0) * 1e3
        self.stats["ingest_ms"].extend([dt / g] * g)
        self.stats["blocks"] = self.stats.get("blocks", 0) + 1
        return slots

    def selftest_block(self, stream: Optional[torch.cuda.Stream] = None) -> Dict[str, Any]:
        """formhp-z2r5-1116: the block LAND proven ON THIS CARD before serving (the boot's device evidence of the bit-equality the CPU test pins with a stand-in op): one held expert's
        payload is landed under free ids the old way (expert by expert, synchronous check) and as a block of two; the arena bytes of all six fields must be identical, the exported
        payload of a block-landed expert must be the payload it came from, and the job's own check flags must come back clean. Any difference or error switches the block path OFF
        for this process (``_block_off``, named, loud) -- the arena hook then lands expert by expert. Needs two free slots of a layer that holds an expert; without them it says so."""
        t0 = time.perf_counter()
        NSH = int(self.X.NSH)
        L = next((L for L in self.x.layers if len(self.free_slots(L)) >= 2 and self.holds(L)), None)
        if L is None:
            rep = dict(skipped="no layer with two free slots and a held expert", s=0.0)
            self.log(f"V100-LAND-BLOCK-SELFTEST SKIPPED {self.dev}: {rep['skipped']} -- the first block LAND of the serve is the only evidence (the line V100-LAND-BLOCK n= ms= blocks=)")
            return rep
        e0 = self.holds(L)[0]
        ids = [e for e in range(self.E) if self.local_of(L, e) is None][:3]
        st = stream or torch.cuda.current_stream(self.dev)
        codec = marlin_codec(self.H, self.I)
        base = int(codec_lib().HDR_BYTES)
        fn = ("w13", "w2", "c13", "c2", "g13", "g2")

        def rows_of(slot: int) -> Dict[str, torch.Tensor]:
            v = self.x.view(L)
            return {k: v[k][slot * NSH:(slot + 1) * NSH].clone() for k in fn}

        stats0 = dict(self.stats)
        try:
            with torch.cuda.stream(st):
                p0 = marlin_to_payload(*self.export_marlin(L, e0), H=self.H, I=self.I)
                free = self.free_slots(L)
                a, b = int(free[0]), int(free[1])
                self.ingest_marlin_payload(L, ids[0], p0.clone(), slot=a, stream=st)          # the old path, outside any job: synchronous check
                want = rows_of(a)
                self.release(L, ids[0], stream=st)
                blk = torch.zeros((2, base + int(codec.nbytes)), dtype=torch.uint8, device=self.dev)
                blk[0, base:base + int(codec.nbytes)].copy_(p0[:int(codec.nbytes)])
                blk[1, base:base + int(codec.nbytes)].copy_(p0[:int(codec.nbytes)])
                self.begin_job(-1)
                self.ingest_block(L, [(ids[1], a), (ids[2], b)], blk, base=base, stream=st)
                res = self.end_job()
                got = [rows_of(a), rows_of(b)]
                back = marlin_to_payload(*self.export_marlin(L, ids[1]), H=self.H, I=self.I)
                same_payload = bool(torch.equal(p0[:back.numel()], back))
                st.synchronize()
            bad = [k for k in fn for r in got if not torch.equal(want[k], r[k])]
            if bad or not same_payload or res.get("failed"):
                raise V100IngestError(f"block LAND differs from the expert-by-expert LAND on {self.dev}: fields {sorted(set(bad))}, payload round trip {'ok' if same_payload else 'DIFFERENT'}, failed {res.get('failed')}")
        except Exception as exc:  # noqa: BLE001 -- the evidence is the point: any error here turns the block path off, by name
            self._block_off = f"selftest failed: {type(exc).__name__}: {str(exc)[:200]}"
            self.__dict__["_jobq"] = None
            try:
                for e in ids:
                    if self.local_of(L, e) is not None:
                        self.release(L, e, stream=st)
                st.synchronize()
            except Exception:  # noqa: BLE001
                pass
            self.log(f"V100-LAND-BLOCK-SELFTEST FAIL {self.dev}: {self._block_off} -- the block LAND is OFF for this process (the arena lands expert by expert)")
            return dict(failed=self._block_off)
        finally:
            self.stats.update(stats0)
            self.stats["ingest_ms"].clear()
        with torch.cuda.stream(st):
            for e in (ids[1], ids[2]):
                self.release(L, e, stream=st)
            st.synchronize()
        self.stats.update(stats0)
        rep = dict(layer=L, experts=(ids[1], ids[2]), slots=(a, b), bytes_equal=1, payload_roundtrip=1, flags_clean=1, s=round(time.perf_counter() - t0, 3))
        self.log(f"V100-LAND-BLOCK-SELFTEST PASS {self.dev}: {rep} (a block of 2 landed the same arena bytes as the expert-by-expert LAND, its export is the source payload, the job's flags are clean)")
        return rep

    # ------------------------------------------------------------------------------------------------ COMMIT / release
    def publish(self, L: int, e: int, *, stream: Optional[torch.cuda.Stream] = None) -> int:
        """COMMIT of a LANDED expert: ``g2l[L, e] = local`` (one int32 store on ``stream``, the compute stream of the rounds)."""
        l = self.local_of(L, e)
        if l is None:
            raise V100IngestError(f"layer {L} expert {e}: not landed on {self.dev}, nothing to publish")
        self._g2l_store(L, e, l, stream)
        self.state[L][l] = LIVE
        self.stats["publish"] += 1
        return l

    # -- v3 (S5b): the arena's physical memory follows its occupants. The expert library (``self.x``) backs a slot's granules when an expert lands and gives them back when the slot
    # is emptied (``claim_slot`` / ``release_slot``; no-ops on an arena that is not on demand-committed VMM). The DECISION (which expert lands where, which one is displaced) is the
    # Hauptverteiler's -- this only executes it.
    def _claim(self, L: int, slot: int) -> None:
        fn = getattr(self.x, "claim_slot", None)
        if fn is not None:
            try:
                fn(int(L), int(slot))
            except Exception as exc:  # noqa: BLE001 -- a refused backing (device OOM) = this LAND is refused by name, the slot stays free and uncommitted
                raise V100IngestError(f"layer {L}: local slot {slot} could not be backed ({type(exc).__name__}: {str(exc)[:140]}) -- not landed, the slot stays free") from exc

    def _through(self, L: int, slots: Sequence[int], stream: Any) -> None:
        """A LAND has failed half way: comes back when what had begun on ``stream`` is through, whether the arena has memory to give back or not (:meth:`_unclaim` waits only where it has). Where that cannot be told the slots
        are :data:`LOST`, and this raises instead of what failed."""
        try:
            _lanes().wait_through(stream, f"layer {int(L)} into local slot(s) {[int(s) for s in slots][:4]} of {self.dev}")
        except Exception:
            for s in slots:
                self.state[int(L)][int(s)] = LOST
            raise

    def _fence_streams(self, *streams: Any) -> List[Any]:
        """formhp-xid31-1112: one event per stream given -- the callers pass the streams of the WRITERS / CHECKERS of the slot (the job's landing stream(s)) and the calling thread's
        current stream. It does not (and cannot, from the swap thread) cover the card's round stream: the round stream's readers touch published slots only (expand_window /
        occupancy_into), and a slot leaves ``g2l`` (a store on that stream) before it is released. Recorded NOW, behind everything queued; ``_unclaim`` waits for all of them."""
        evs: List[Any] = []
        seen: set = set()
        for st in streams:
            if st is None or id(st) in seen:
                continue
            seen.add(id(st))
            ev = torch.cuda.Event()
            ev.record(st)
            evs.append(ev)
        return evs

    def _unclaim(self, L: int, slot: int, fence: Any = None) -> None:
        fn = getattr(self.x, "release_slot", None)
        if fn is not None:
            # formhp-xid31-1112 (Xid 31, boot hf6z): the slot must be EMPTY (state FREE) before its granules may go -- a LANDED / LIVE slot is somebody's memory, and a granule is
            # shared with the neighbour slots (a slot is smaller than a granule). Refused by name, counted; nothing is released.
            try:
                st_ = int(self.state[int(L)][int(slot)])
            except Exception:  # noqa: BLE001 -- a stub without a slot table (tests built by __new__): no state to check
                st_ = FREE
            if st_ != FREE:
                self.stats["unclaim_refused"] = self.stats.get("unclaim_refused", 0) + 1
                raise V100IngestError(f"layer {L}: unclaim of local slot {slot} which is still {'LANDED' if st_ == LANDED else 'LIVE' if st_ == LIVE else 'state %d' % st_} "
                                      f"(owner {int(self.owner[int(L)][int(slot)])}): its granules are shared with neighbour slots -- refused, nothing released")
            for f in (fence if isinstance(fence, (list, tuple)) else ([fence] if fence is not None else [])):
                f.synchronize()          # the rounds / kernels launched before the release are done reading the slot before its memory goes
            fn(int(L), int(slot))

    #: Review A2 (12.11.): ``before_unclaim(layer, stream) -> [events]`` -- set by the owner of a VIEW over the arena's slots (the V100 peer's prefill mirror): called after a slot is FREE and its
    #: g2l clear queued, before its memory is released; the events it returns join the fence ``_unclaim`` waits for. None = no view (tests, a seat without a mirror).
    before_unclaim: Optional[Callable[[int, Any], List[Any]]] = None

    def reading(self, L: int, slot: int, ev: Any) -> None:
        """v100-direkt-qwen-1228: a copy OUT of the slot is under way on another stream than the rounds' (its expert goes to another card: formhp_card_station); the slot's memory does not go before ``ev``."""
        if ev is not None:
            self._reads = {k: e for k, e in self.__dict__.get("_reads", {}).items() if not e.query()}
            self._reads[(int(L), int(slot))] = ev

    def _before_unclaim(self, L: int, stream: Any) -> List[Any]:
        out = [e for (l, _slot), e in self.__dict__.get("_reads", {}).items() if l == int(L)]
        fn = self.before_unclaim
        return out + ([] if fn is None else [e for e in (fn(int(L), stream) or []) if e is not None])

    def _unclaim_many_waiting(self, L: int, slots: Sequence[int], events: List[Any]) -> None:
        """``_unclaim_many`` behind SEVERAL events (``release_slots`` takes one fence object: the events are waited for here, then one grouped decommit)."""
        for e in events:
            e.synchronize()
        fn = getattr(self.x, "release_slots", None)
        if fn is not None:
            fn(int(L), [int(s) for s in slots], None)

    def _unclaim_many(self, L: int, slots: Sequence[int], fence: Any = None) -> None:
        fn = getattr(self.x, "release_slots", None)
        if fn is not None:
            if fence is not None and not hasattr(fence, "synchronize"):
                fence = None
            fn(int(L), [int(s) for s in slots], fence)   # ONE grouped decommit per run of granules, waited for by the event of THIS release

    def release_many(self, L: int, es: Sequence[int], *, stream: Optional[Any] = None) -> List[int]:
        """Give up many experts of layer ``L`` at once (the Hauptverteiler's victim RUN): ``g2l = -1`` for each, ONE event on ``stream`` behind them all, the slots FREE, and the
        arena's granules back to the driver in one grouped decommit per run (waited for by that event, no device-wide synchronize). All-or-nothing on the checks. -> the freed slots."""
        es = [int(e) for e in es]
        ls = []
        for e in es:
            l = self.local_of(L, e)
            if l is None:
                raise V100IngestError(f"layer {L} expert {e}: not held on {self.dev}, nothing to release")
            ls.append(int(l))
        if len(set(ls)) != len(ls):
            raise V100IngestError(f"layer {L}: the experts {es[:4]}... name a slot twice")
        st = stream or torch.cuda.current_stream(self.dev)
        _t_rel = time.perf_counter()          # (347) an instrument: where a release run's time goes
        for e in es:
            self._g2l_store(L, e, -1, st)
        _t_g2l = time.perf_counter()
        ev = None
        if True:
            ev = torch.cuda.Event()
            ev.record(st)
        for e, l in zip(es, ls):
            if ev is not None:
                self._fence[(L, l)] = ev
            self.owner[L][l] = -1
            self.state[L][l] = FREE
        extra = self._before_unclaim(L, st)         # Review A2: the owner's view of these slots follows BEFORE their memory goes
        if extra:
            self._unclaim_many_waiting(L, ls, [ev] + extra if ev is not None else extra)
        else:
            self._unclaim_many(L, ls, ev)
        self._sync_experts_list(L)
        self.stats["release"] += len(es)
        _t_end = time.perf_counter()
        self.stats["release_g2l_ms"] = float(self.stats.get("release_g2l_ms", 0.0)) + (_t_g2l - _t_rel) * 1e3
        self.stats["release_unclaim_ms"] = float(self.stats.get("release_unclaim_ms", 0.0)) + (_t_end - _t_g2l) * 1e3
        return ls

    def release(self, L: int, e: int, *, stream: Optional[torch.cuda.Stream] = None) -> int:
        """Give expert ``e`` up: ``g2l[L, e] = -1`` + an event on ``stream`` (the compute stream), the slot is FREE; a later ingest
        into it waits for that event. Returns the freed local slot."""
        l = self.local_of(L, e)
        if l is None:
            raise V100IngestError(f"layer {L} expert {e}: not held on {self.dev}, nothing to release")
        st = stream or torch.cuda.current_stream(self.dev)
        self._g2l_store(L, e, -1, st)
        ev = torch.cuda.Event()
        ev.record(st)
        self._fence[(L, l)] = ev
        self.owner[L][l] = -1
        self.state[L][l] = FREE
        # formhp-xid31-1112: wait for the stream the release was ordered on (the one that stored the g2l clear: the readers of the old mapping ran on it, before the store) AND the
        # calling thread's current stream (the serve loop's own stream on COMMIT, the landing stream in a rollback). Readers of a LATER pass never see the slot: it left g2l.
        cur = torch.cuda.current_stream(self.dev)
        # Review A2: the owner's prefill view of this layer is re-synced on the round stream and its event joins the fence (the slot is FREE here, its g2l clear queued)
        self._unclaim(L, l, [ev] + (self._fence_streams(cur) if cur is not st else []) + self._before_unclaim(L, st))
        self._sync_experts_list(L)
        self.stats["release"] += 1
        return l

    def sync_g2l(self, layers: Sequence[int], tier_of: np.ndarray, tier: int, *,
                 stream: Optional[torch.cuda.Stream] = None) -> None:
        """The peer's ``_sync_g2l`` over the slot table: an expert is routed here iff it is held (LANDED / LIVE) AND the tier map
        gives it this card's tier -- the COMMIT of every landed expert the record moved here, the unpublish of every expert it moved
        away (whose slot the peer then frees with :meth:`release`).
        v100-1224: all layers in one step, and only the rows that changed go to the card (:func:`write_rows`). One expert after the other, two copies for every layer the record named,
        took a V100 15 ms behind every exchange (Qwen 16f: 47 layers, 92 experts held in each), and the 5090 stood in the next round's first layer as long."""
        st = stream or torch.cuda.current_stream(self.dev)
        with torch.cuda.stream(st):
            if not rows_at_once_on():
                return self._sync_g2l_each(layers, tier_of, tier)
            ls = [int(L) for L in layers]
            if ls:
                write_rows(self, ls, tier_of, tier)

    def _sync_g2l_each(self, layers: Sequence[int], tier_of: np.ndarray, tier: int) -> None:
        """The way until 24.12.2026 (``FLLIPER_FORMHP_V100_ROWS_AT_ONCE=0``), kept to be measured against."""
        for L in layers:
            row = torch.full((self.E,), -1, dtype=torch.int32)
            own, sta = self.owner[L], self.state[L]
            for l in np.nonzero((sta == LANDED) | (sta == LIVE))[0]:
                e = int(own[l])
                if int(tier_of[L, e]) == int(tier):
                    row[e] = int(l)
                    sta[l] = LIVE
                else:
                    sta[l] = LANDED
            self.x.g2l[self.x.li[L]].copy_(row.to(self.dev, non_blocking=False))
            stands(self)[self.x.li[L]] = row.numpy()

    # ------------------------------------------------------------------------------------------------ export
    def _prepare_inverse(self, kdim: int, n: int, interleaved: bool) -> Tuple[torch.Tensor, torch.Tensor]:
        """(src, finv): for every nibble position p of ``nvfp4_sm70_prepare``'s packed output (bytes in memory order, low nibble
        first) the flat index into its [kdim, n] code input, and the inverse of the per-value code map -- MEASURED from the op with
        index-coded inputs (5 base-16 digits), never assumed. Refuses by name if prepare is not a value-wise nibble permutation."""
        key = (kdim, n, bool(interleaved))
        if key in self._wsrc:
            return self._wsrc[key]
        ops, dev = self.ops, self.dev
        sc = torch.ones(kdim // 16, n, dtype=torch.float16, device=dev)

        def nibbles(codes):
            b = ops.nvfp4_sm70_prepare(codes.contiguous(), sc, 16, interleaved)[0].contiguous().view(torch.uint8).reshape(-1)
            return torch.stack([b & 15, b >> 4], -1).reshape(-1).long()

        fmap = torch.empty(16, dtype=torch.long)
        for val in range(16):
            got = nibbles(torch.full((kdim, n), val, dtype=torch.uint8, device=dev))
            u = torch.unique(got)
            if u.numel() != 1 or got.numel() != kdim * n:
                raise V100IngestError(f"nvfp4_sm70_prepare [{kdim}, {n}]: code {val} does not map to one nibble value "
                                      f"({u.tolist()[:4]}, {got.numel()} nibbles) -- cannot invert it")
            fmap[val] = int(u)
        if sorted(fmap.tolist()) != list(range(16)):
            raise V100IngestError(f"nvfp4_sm70_prepare: value map {fmap.tolist()} is not a bijection")
        finv = torch.empty(16, dtype=torch.long)
        finv[fmap] = torch.arange(16)
        finv = finv.to(dev)
        idx = torch.arange(kdim * n, dtype=torch.long, device=dev)
        src = torch.zeros(kdim * n, dtype=torch.long, device=dev)
        d = 0
        while (1 << (4 * d)) < kdim * n:
            src |= finv[nibbles(((idx >> (4 * d)) & 15).to(torch.uint8).view(kdim, n))] << (4 * d)
            d += 1
        if not torch.equal(torch.sort(src).values, idx):
            raise V100IngestError(f"nvfp4_sm70_prepare [{kdim}, {n}] is not a nibble permutation")
        gen = torch.Generator(device="cpu").manual_seed(kdim * 131 + n)
        rnd = torch.randint(0, 16, (kdim, n), dtype=torch.uint8, generator=gen).to(dev)
        back = torch.empty(kdim * n, dtype=torch.long, device=dev)
        back[src] = finv[nibbles(rnd)]
        if not torch.equal(back.view(kdim, n).to(torch.uint8), rnd):
            raise V100IngestError(f"nvfp4_sm70_prepare [{kdim}, {n}]: the measured inverse does not reproduce random codes")
        self._wsrc[key] = (src, finv)
        return src, finv

    @staticmethod
    def _pack_rows(codes_kn: torch.Tensor) -> torch.Tensor:
        """Inverse of ``_unpack_codes``: uint8 codes [K, N] -> packed [N, K/2] (low nibble = even element)."""
        c = codes_kn.t()
        return (c[:, 0::2] | (c[:, 1::2] << 4)).contiguous()

    def _unprepare(self, packed_i32: torch.Tensor, kdim: int, n: int, interleaved: bool) -> torch.Tensor:
        src, finv = self._prepare_inverse(kdim, n, interleaved)
        b = packed_i32.contiguous().view(torch.uint8).reshape(-1)
        nib = torch.stack([b & 15, b >> 4], -1).reshape(-1).long()
        out = torch.empty(kdim * n, dtype=torch.long, device=self.dev)
        out[src] = finv[nib]
        return out.view(kdim, n).to(torch.uint8)

    def export_native(self, L: int, e: int) -> Dict[str, Dict[str, torch.Tensor]]:
        """The checkpoint tensors of held expert ``e`` (on this card), rebuilt from its slot: bit-equal to the safetensors bytes."""
        l = self.local_of(L, e)
        if l is None:
            raise V100IngestError(f"layer {L} expert {e}: not held on {self.dev}, nothing to export")
        if self.grouped:
            self.stats["export"] += 1
            return self.x.export_native(L, l, lambda packed, kdim, n: self._unprepare(packed, kdim, n, False))
        X, x, dev = self.X, self.x, self.dev
        NSH, IS, H = int(X.NSH), int(X.IS), int(X.H)
        I = NSH * IS
        v = x.view(L)
        gw = torch.empty(I, H // 2, dtype=torch.uint8, device=dev)
        uw = torch.empty_like(gw)
        dw = torch.empty(H, I // 2, dtype=torch.uint8, device=dev)
        gs = torch.empty(I, H // 16, dtype=torch.uint8, device=dev)
        us = torch.empty_like(gs)
        ds = torch.empty(H, I // 16, dtype=torch.uint8, device=dev)
        inv13 = torch.empty_like(x.perm13)
        inv13[x.perm13] = torch.arange(x.perm13.numel(), device=dev)
        inv2 = torch.empty_like(x.perm2)
        inv2[x.perm2] = torch.arange(x.perm2.numel(), device=dev)
        for s in range(NSH):
            slot = l * NSH + s
            r0, r1 = s * IS, (s + 1) * IS
            w13 = self._pack_rows(self._unprepare(v["w13"][slot], H, 2 * IS, x.interleaved))  # [320, H/2] = (gate, up)
            gw[r0:r1], uw[r0:r1] = w13[:IS], w13[IS:]
            sc13 = v["c13"][slot].reshape(-1)[inv13].view(160, 2 * IS).t()  # [320, 160]
            gs[r0:r1], us[r0:r1] = sc13[:IS], sc13[IS:]
            dw[:, s * 80:(s + 1) * 80] = self._pack_rows(self._unprepare(v["w2"][slot], IS, H, False))  # [H, 80]
            ds[:, s * 10:(s + 1) * 10] = v["c2"][slot].reshape(-1)[inv2].view(10, H).t()
        g13 = v["g13"][l * NSH:(l + 1) * NSH]
        g2 = v["g2"][l * NSH:(l + 1) * NSH]
        if not (bool((g13 == g13[0:1]).all()) and bool((g2 == g2[0:1]).all())):
            raise V100IngestError(f"layer {L} expert {e} (local slot {l}): the 4 sub-slots carry different globals")
        self.stats["export"] += 1
        f8 = torch.float8_e4m3fn
        return {"gate_proj": {"weight": gw, "weight_scale": gs.view(f8), "weight_scale_2": g13[0, 0].clone().reshape(())},
                "up_proj": {"weight": uw, "weight_scale": us.view(f8), "weight_scale_2": g13[0, 1].clone().reshape(())},
                "down_proj": {"weight": dw, "weight_scale": ds.view(f8), "weight_scale_2": g2[0, 0].clone().reshape(())}}

    def export_record(self, L: int, e: int, out: Optional[torch.Tensor] = None) -> torch.Tensor:
        return native_to_record(self.export_native(L, e), out, self.H, self.I)

    def export_marlin(self, L: int, e: int) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        """Held expert ``e`` as the swap's Marlin payload fields ([1, ...] each) + exact fp32 (g13, g2) -- the bytes a 3080 slot /
        a 5090 slot of the same expert hold. :meth:`checkpoint_to_marlin_dev` (card-resident tables); bit-equality with the
        reference :func:`checkpoint_to_marlin` (``nvfp4_expert_layouts.native_to_marlin``) is the test's."""
        return self.checkpoint_to_marlin_dev(self.export_native(L, e), where=f"layer {L} expert {e}")

    def checkpoint_to_marlin_dev(self, raw: Mapping[str, Mapping[str, torch.Tensor]],
                                 where: str = "") -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        """:func:`checkpoint_to_marlin` without a host -> device copy per call: the weights through
        ``nvfp4_marlin_inplace.marlin_pack_ref`` (its permutation is cached per device), the block scales through the inverse of
        ``nvfp4_expert_layouts._scale_gather_table`` + the e4m3 -> Marlin byte table (``_scale_luts()[0]``) -- scales_rowmajor_to_marlin
        moves its permutation and a Python-list index to the card on every call (S7: seconds per PREPARE on a polled link)."""
        nl = load_layouts_lib()
        dev = self.dev
        g, u, d = (raw[p] for p in PROJ)
        gl = torch.stack([raw[p]["weight_scale_2"].reshape(()).to(dev, torch.float32) for p in PROJ])
        glh = gl.cpu()
        if float(glh[0]) != float(glh[1]):
            raise V100IngestError(f"{where}: gate and up weight_scale_2 differ ({float(glh[0])} vs {float(glh[1])}): one Marlin w13 "
                                  "cannot carry both")
        H, I = self.H, self.I
        w13n = torch.cat([g["weight"].to(dev), u["weight"].to(dev)], 0)  # [2I, H/2], (gate, up) = Marlin's order
        w13 = nl.weight_native_to_marlin(w13n[None])
        w2 = nl.weight_native_to_marlin(d["weight"].to(dev)[None])

        def s_r2m(rm, rows, kb):
            pos, _lut = self._tables(("s", rows, kb), lambda: (nl._scale_gather_table(rows, kb), nl._scale_luts()[1]))
            (fwd,) = self._tables(("lutf",), lambda: (nl._scale_luts()[0],))
            out = torch.empty(rows * kb, dtype=torch.uint8, device=dev)
            out[pos.long()] = fwd[rm.to(dev).contiguous().view(torch.uint8).reshape(-1).long()]
            return out.view(torch.float8_e4m3fn).view(1, kb, rows)

        s13 = s_r2m(torch.cat([g["weight_scale"], u["weight_scale"]], 0), 2 * I, H // 16)
        s2 = s_r2m(d["weight_scale"], H, I // 16)
        fields = {"w13": w13, "w2": w2, "s13": s13, "s2": s2, "gs13": nl.global_scale_f32_to_marlin(gl[0:1]),
                  "gs2": nl.global_scale_f32_to_marlin(gl[2:3])}
        return fields, torch.stack([gl[0], gl[2]])

    # ------------------------------------------------------------------------------------------------ Marlin -> checkpoint
    def _tables(self, key: tuple, make: Callable[[], Tuple[torch.Tensor, ...]]) -> Tuple[torch.Tensor, ...]:
        t = self._dev_tables.get(key)
        if t is None:
            t = self._dev_tables[key] = tuple(x.to(self.dev) for x in make())
        return t

    def marlin_to_checkpoint(self, fields: Mapping[str, torch.Tensor], exact: torch.Tensor, where: str = "",
                             validated: bool = False) -> Dict[str, Dict[str, torch.Tensor]]:
        """One expert's Marlin payload -> ModelOpt tensors (gate, up, down), on this card. The same permutation tables as
        ``nvfp4_expert_layouts.marlin_to_native(impl='gather')`` + ``expfmt NVFP4.marlin_to_projections``, but kept ON the card
        (marlin_to_native moves its gather tables host -> device on every call: ~13 MB per expert); bit-equality with that
        reference is the test's. The global scales are the exact fp32 sidecar -- a non-finite one is refused by name.
        formhp-v100landnosync-1110 (T0.3): ``validated=True`` says the CALLER already checked the pair on the card (the job path of
        :meth:`ingest_marlin`), so this call makes no host round trip for it: the pair check and the field copies then run
        non-blocking (their source is the pinned mailbox block, which stays alive until the job ends; on unpinned memory
        ``non_blocking`` behaves like a synchronous copy, which is still correct)."""
        nl = load_layouts_lib()
        dev = self.dev
        H, I = self.H, self.I
        ex = exact.reshape(-1).to(dev, torch.float32, non_blocking=validated)
        if not validated:
            exh = ex.cpu()
            if exh.numel() != 2 or not bool(torch.isfinite(exh).all() and (exh > 0).all()):
                raise V100IngestError(f"{where}: Marlin payload without a finite exact global scale pair ({exh.tolist()}): only the "
                                      "bf16-rounded value travelled -- the V100 stores the checkpoint's fp32 global, refused")

        def w_m2n(q, n, k):
            lo_b, lo_s, hi_b, hi_s = self._tables(("w", n, k), lambda: nl._weight_gather_tables(n, k))
            qb = q.to(dev, non_blocking=validated).contiguous().view(torch.uint8).reshape(1, -1)
            out = ((qb.index_select(1, lo_b) >> lo_s) & 0xF) | (((qb.index_select(1, hi_b) >> hi_s) & 0xF) << 4)
            return out.reshape(n, k // 2)

        def s_m2r(m, rows, kb):
            pos, lut = self._tables(("s", rows, kb), lambda: (nl._scale_gather_table(rows, kb), nl._scale_luts()[1]))
            mb = m.to(dev, non_blocking=validated).contiguous().view(torch.uint8).reshape(1, -1)
            return lut[mb.index_select(1, pos).long()].view(torch.float8_e4m3fn).reshape(rows, kb)

        shp = marlin_shapes(H, I)
        for f in ("w13", "w2", "s13", "s2"):
            t = fields[f]
            if t.dtype != shp[f][1] or tuple(t.shape[-len(shp[f][0]):]) != shp[f][0] or t.numel() != int(np.prod(shp[f][0])):
                raise V100IngestError(f"{where}: Marlin field {f} is {t.dtype} {tuple(t.shape)}, expected {shp[f][1]} {shp[f][0]}")
        w13 = w_m2n(fields["w13"].reshape(shp["w13"][0]), 2 * I, H)  # [2I, H/2], Marlin's [gate, up]
        s13 = s_m2r(fields["s13"].reshape(shp["s13"][0]), 2 * I, H // 16)
        w2 = w_m2n(fields["w2"].reshape(shp["w2"][0]), H, I)
        s2 = s_m2r(fields["s2"].reshape(shp["s2"][0]), H, I // 16)
        g13, g2 = ex[0].reshape(()), ex[1].reshape(())
        return {"gate_proj": {"weight": w13[:I], "weight_scale": s13[:I], "weight_scale_2": g13},
                "up_proj": {"weight": w13[I:], "weight_scale": s13[I:], "weight_scale_2": g13.clone()},
                "down_proj": {"weight": w2, "weight_scale": s2, "weight_scale_2": g2}}


def checkpoint_to_marlin(raw: Mapping[str, Mapping[str, torch.Tensor]], where: str = "") -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
    """ModelOpt tensors of one expert -> (Marlin payload fields [1, ...], exact fp32 [2] = (g13, g2)) via
    ``nvfp4_expert_layouts.native_block_from_checkpoint`` + ``native_to_marlin`` (the fused w13 carries ONE global: gate and up
    must agree, the rule of ``expfmt NVFP4.native_block``)."""
    nl = load_layouts_lib()
    g, u, d = (raw[p] for p in PROJ)
    gg, gu = float(g["weight_scale_2"].reshape(())), float(u["weight_scale_2"].reshape(()))
    if gg != gu:
        raise V100IngestError(f"{where}: gate and up weight_scale_2 differ ({gg} vs {gu}): one Marlin w13 cannot carry both")
    nb = nl.native_block_from_checkpoint(torch.cat([g["weight"], u["weight"]], 0)[None], d["weight"][None],
                                         torch.cat([g["weight_scale"], u["weight_scale"]], 0)[None], d["weight_scale"][None],
                                         g["weight_scale_2"].reshape(1), d["weight_scale_2"].reshape(1))
    mb = nl.native_to_marlin(nb)
    fields = {f: getattr(mb, f) for f in codec_lib().MARLIN_FIELDS}
    exact = torch.stack([mb.gs13_f32.reshape(()), mb.gs2_f32.reshape(())]).to(torch.float32)
    return fields, exact


def marlin_to_payload(fields: Mapping[str, torch.Tensor], exact: torch.Tensor, out: Optional[torch.Tensor] = None,
                      H: int = 2560, I: int = 640) -> torch.Tensor:
    """Pack (fields, exact) into the ``MarlinPayloadCodec`` byte layout (the inverse of :func:`marlin_payload_views`): ``formhp_swap_codec.pack_record``."""
    try:
        return codec_lib().pack_record(marlin_codec(H, I), fields, exact, out)
    except RuntimeError as exc:
        raise V100IngestError(f"Marlin payload: {exc}") from exc


# ------------------------------------------------------------------------------------------------------------------------------
# the arena hook of this card profile (formhp-einecode-s5a-1110, E)
# ------------------------------------------------------------------------------------------------------------------------------
DOWN = 0   # formhp_swap_cascade.DOWN (a test pins it)


class ArenaRefused(RuntimeError):
    """The card cannot take / give the slot the host named, by name (layer, expert, slot, what). Same contract as ``formhp_swap_cascade.SwapRefused`` (this file
    imports no flliper): ``swap_refusal`` marks it for the swap thread (a NACK, not a dead peer), ``detail`` = the NACK's 4 x u16 (layer, expert, capacity, held)."""

    swap_refusal = True
    where: Optional[Tuple[int, int]] = None   # (layer, expert) the detail names: the arena hook refreshes ``detail`` after it gave the job's landings back

    def __init__(self, why: str, detail: Tuple[int, int, int, int] = (0, 0, 0, 0)):
        super().__init__(why)
        self.detail = tuple(int(x) for x in detail)


class OneCatArenaIO:
    """``arena_io`` of the sm70 / 1Cat card profile over a live ingest ``ing`` (``capacity`` / ``free_slots`` / ``local_of`` / ``holds`` / ``ingest_payload`` /
    ``ingest_checkpoint`` / ``export_payload`` / ``release``): how ``formhp_swap_cascade.PeerSwapData`` lands payload rows into / exports them out of THIS card's arena.

    The ROW of a landed expert: the slot the HOST names when that row is free; when the named slot is the home of an expert that leaves at the COMMIT of the same job
    (a PAIR job: ``peer.pair_cells``) or the named row is not free, the first FREE row -- the home is taken over at the COMMIT (the g2l view follows the tier map);
    no free row = the named refusal ``pair job without a free row`` / ``no spare row``. An expert already held (a copy of an older, dropped job) is reused where it
    is. PREPARE finds the expert by ``local_of`` (the row is the card's business once a pair job has landed in a free row).

    ``mb_mode`` = what the MAILBOX halves carry: ``payload`` (NVFP4: the Marlin payload is converted), ``ckpt`` (a raw format whose host fills the UP payloads itself:
    LAND reads this card's own checkpoint, PREPARE writes the receipt header only), ``refuse`` (a raw format without the host's flag: the half is refused by name).
    ``buf_down`` / ``buf_up``: the boot-allocated device buffers of one payload (the DOWN row is copied into ``buf_down`` first; ``export_payload(out=buf_up)``): no
    allocation at run time. ``errors``: the ingest's refusal classes (``V100IngestError``), turned into the named NACK."""

    def __init__(self, ing: Any, *, stream: Optional[Any] = None, mb_mode: str = "payload", fmt: str = "nvfp4", buf_down: Any = None, buf_up: Any = None,
                 errors: Tuple[type, ...] = ()):
        self.ing = ing
        self.stream = stream
        #: PeerSwapData's swap thread runs on THIS stream when set (the card made its own: ``torch.cuda.Stream()`` hands out a pool, a swap stream that aliases the
        #: round stream would queue every LAND behind the idle armed wait)
        self.swap_stream = stream
        self.mb_mode, self.fmt = mb_mode, fmt
        self.buf_down, self.buf_up = buf_down, buf_up
        self.errors = tuple(errors)
        self.hdr = int(codec_lib().HDR_BYTES)
        self.stats = {"landed": 0, "exported": 0, "refused": 0, "reused": 0, "rolled_back": 0, "pair_rows": 0, "staged": 0, "stage_committed": 0}
        self._cur_job: Optional[int] = None
        self._job: List[Tuple[int, int]] = []
        self._reused: set = set()
        self._refused: Optional[ArenaRefused] = None   # the last refusal: its detail is refreshed by the rollback (after the release)
        #: formhp-v100arena-1112 (H3): called with the layers whose slots a ROLLBACK / DISCARD just gave back. The peer sets it to the resync of its prefill mirror view
        #: (``g2l_pf``): that view names every held expert of the mirrored tiers by its slot, and a slot freed here would otherwise stay named in it
        self.on_freed: Optional[Callable[[List[int]], None]] = None
        #: formhp-z2r5-1116 (Z2R-5): the block buffer (G mailbox rows on the card, allocated ONCE here at the boot -- never at run time; BOOKED: ``land_block_book_mib``), the per-job
        #: instrument books (``V100-LAND-SPLIT`` / ``V100-LAND-BLOCK``) and the loud fallback counters
        self._blk: Optional[torch.Tensor] = None
        self._split: Dict[str, float] = self._split_fresh()
        self._block_fallbacks = 0
        self._block_streak = 0
        #: formhp-formstore-1117: the 1Cat FORM COPIES (``formhp_formstore.FormStore`` over this checkpoint's 1Cat form file, a pinned ring in front of it).
        #: Set by the member's construction when the file serves this arena; None = every LAND converts the mailbox payload as before.
        self.form: Optional[Any] = None
        #: formhp-formstore-1117 (B4): the MARLIN form copies (one mailbox payload per record) -- the PREPARE copies a record into the UP slot instead of exporting
        self.form_up: Optional[Any] = None
        self._form_n = {"form": 0, "form_ms": 0.0, "conv": 0, "up_form": 0}
        if land_block_on() and mb_mode == "payload" and buf_down is not None and getattr(self.ing, "dev", None) is not None:
            try:
                self._block_alloc(self._stride_hint(int(buf_down.numel())))
            except Exception as exc:  # noqa: BLE001 -- no block buffer = the old path, said by name
                self._block_off = f"block buffer not allocated: {type(exc).__name__}: {str(exc)[:160]}"
                self._say(f"V100-LAND-BLOCK OFF {self._block_off}")

    # -- the job's book (all or nothing) -------------------------------------------------------------------------------------------
    def begin_job(self, job: int) -> None:
        """A LAND job starts: what it lands is remembered so a refusal can give all of it back (all or nothing).
        formhp-v100landnosync-1110 (T0.3): the card's ingest opens ITS job on the same call (the check of every expert of this job
        then stays on the card); an arena hook without that method keeps the old per-expert check.
        formhp-nospare-b5-1113 (NS4B5): jobs are sequential -- a staged buffer of an EARLIER job never committed (dropped by the host): released here."""
        self._job, self._reused = [], set()   # D1: BOTH books reset -- otherwise job_report hands out the reused entries of OLD jobs
        self._cur_job = int(job)
        self._split = self._split_fresh()
        drop = getattr(self.ing, "drop_staged", None)
        if callable(drop):
            drop(int(job))
        bj = getattr(self.ing, "begin_job", None)
        if callable(bj):
            bj(job)

    def end_job(self, job: int) -> None:
        """formhp-v100landnosync-1110 (T0.3): the job's checks are answered with ONE host read. The ingest names every expert it
        could not keep (its slot is already free again); that is a refusal of the whole job by name -- ``ArenaRefused``, the same
        way a refused row is. An ingest without the method needs nothing here."""
        ej = getattr(self.ing, "end_job", None)
        if not callable(ej):
            return
        t_e = time.perf_counter()
        try:
            ej()
        except V100IngestError as exc:
            self._split["endjob"] = time.perf_counter() - t_e
            self._split_line(job)
            self._refuse(str(exc))
        self._split["endjob"] = time.perf_counter() - t_e
        self._split_line(job)

    def rollback(self, job: int) -> None:
        """A LAND job was refused (or failed): release what it already landed in THIS job, in the order landed. The rows are free again;
        the map was never touched. formhp-v100landnosync-1110 (T0.3): the card's job is given up FIRST (no host sync, no verdict) so a
        dropped job never keeps later LANDs on the deferred path; the experts ``end_job`` already freed are skipped by ``local_of``."""
        ab = getattr(self.ing, "abort_job", None)
        if callable(ab):
            ab()
        layers = sorted({int(L) for L, _ in self._job})        # H3: ALL layers of the job, also those whose slot ``end_job`` already freed (the mirror view may still name it)
        try:
            # pf5g-1113: ONE grouped release per layer (``release_many``: one event, one grouped decommit), not one fenced release per expert. Boot PF5D: a refused LAND job that had landed ~210
            # experts rolled them back one by one -- each ``release`` waits for the round stream (review A2 / xid31: the fence of the stream the g2l clear was ordered on + the owner view) -- at ~5 per
            # second (FORMHP-ARENA-EVENT release_many, 141 lines) while the host's 10-s ack deadline ran: the NACK was written and the host had raised "table record 2 not acked by every
            # peer" -> RANK-DEATH. A rollback is the answer the host WAITS for: its cost is O(layers) fences, not O(experts).
            by_layer: Dict[int, List[int]] = {}
            for L, e in reversed(self._job):
                if self.ing.local_of(L, e) is not None and int(e) not in by_layer.setdefault(int(L), []):
                    by_layer[int(L)].append(int(e))
            many = getattr(self.ing, "release_many", None)      # every real ingest has it; a stand-in without it keeps the per-expert release
            for L, es in by_layer.items():
                if not es:
                    continue
                if callable(many):
                    many(L, es, stream=self.stream)
                    self.stats["rolled_back"] += len(es)
                else:
                    for e in es:
                        self.ing.release(L, e, stream=self.stream)
                        self.stats["rolled_back"] += 1
        finally:
            self._job, self._reused = [], set()
            drop = getattr(self.ing, "drop_staged", None)
            if callable(drop) and getattr(self, "_cur_job", None) is not None:
                drop(int(self._cur_job) + 1)   # formhp-nospare-b5-1113: what this refused job staged is given back as well
            self._freed(layers)                                # H3: the prefill mirror follows the slots (also when a release raised half way)
        exc, self._refused = self._refused, None
        if exc is not None and exc.detail[0] >= 0 and exc.where is not None:
            exc.detail = self.detail(*exc.where)

    def job_report(self) -> Tuple[List[Tuple[int, int]], set]:
        """(landed, reused) of the job that just finished: what the peer books as ``_landed_by`` (an orphan if the job is dropped)."""
        return list(self._job), set(self._reused)

    def discard(self, layer: int, expert: int) -> bool:
        """formhp-shadow-card-1111 (T1.3): VERWERFEN ohne Tabellenwechsel -- the card holds ``(layer, expert)`` as a LANDED copy
        (``local_of`` answers, the g2l does NOT route to it) -> ``ing.release`` gives the row back (g2l stays -1, the tier map is never
        touched) and True. A LIVE home stays (False -- the rounds route through it), and so does an expert this card does not hold.
        The rollback of a LATER job never undoes this: ``rollback`` works through ``self._job`` of the RUNNING job only."""
        if self.ing is None:
            return False
        if self.ing.local_of(layer, expert) is None:
            return False                                   # nothing held here -- nothing to give back
        if int(expert) in [int(x) for x in self.ing.holds(layer, live_only=True)]:
            return False                                   # LIVE: the map routes here, this is a home, not a shadow
        self.ing.release(layer, expert, stream=self.stream)
        self._freed([int(layer)])                              # H3: the prefill mirror view must not name the freed slot
        return True

    def _freed(self, layers: Sequence[int]) -> None:
        """formhp-v100arena-1112 (H3): tell the owner of a view over this arena's slots that these layers' slots were given back (see ``on_freed``)."""
        fn = self.on_freed
        if fn is not None and len(layers):
            fn([int(L) for L in layers])

    def landing_device(self, layer: Optional[int]) -> Any:
        return self.ing.dev

    # -- refusals --------------------------------------------------------------------------------------------------------------------
    def detail(self, layer: int, expert: int) -> Tuple[int, int, int, int]:
        try:
            return (int(layer), int(expert), int(self.ing.capacity(layer)), len(self.ing.holds(layer)))
        except Exception:  # noqa: BLE001 -- a detail only
            return (int(layer), int(expert), 0, 0)

    def _refuse(self, why: str, layer: Optional[int] = None, expert: Optional[int] = None) -> None:
        self.stats["refused"] += 1
        m = re.search(r"layer (\d+) expert (\d+)", why)
        if layer is None and m:
            layer, expert = int(m[1]), int(m[2])
        exc = ArenaRefused(why, self.detail(layer, expert or 0) if layer is not None else (0, 0, 0, 0))
        exc.where = (int(layer), int(expert or 0)) if layer is not None else None
        self._refused = exc
        raise exc

    def _mb_refusal(self) -> str:
        return (f"mailbox half of a {self.fmt} seat without swap.mb_mode 'ckpt': the host did not register a source for the UP payloads, and the mailbox slot is the "
                "host codec's, not this format's -- refused (the seat should have been static)")

    def _ingest(self, what: str, layer: int, expert: int, fn: Callable[[], Any]) -> int:
        try:
            return fn()
        except self.errors as exc:   # the ingest's own refusal (a precision check, no free slot ...): the NACK of the whole job, the peer serves on
            self._refuse(f"{what} layer {layer} expert {expert}: {exc}", layer, expert)
        return -1

    # -- LAND ------------------------------------------------------------------------------------------------------------------------
    def _row_for(self, peer: Any, layer: int, expert: int, slot: int, taken: Optional[set] = None) -> Optional[int]:
        """The row a LAND of (layer, expert) goes to; None = already in place (reused). ``taken`` (the block path): rows the block under construction already holds -- not landed yet, so the
        slot table still calls them free; the expert-by-expert path sees them LANDED, so they are out of the free list here too.

        qwen-1224: on a V100 that is a RANK (``peer._hooks``: OneCatCommitHooks) the windows ask by ROW -- the expert lies in the row the host names or the LAND is refused by name (the host
        drops the job); any other row was right only for the old external peer, whose lookups came by expert. The lane loader's copies make way first."""
        member = getattr(peer, "_hooks", None) is not None
        if member:
            sys.modules["flliper.srt.layers.moe.formhp_v100_copies"].make_way(peer, self.ing, layer, expert, slot)
        local = self.ing.local_of(layer, expert)
        if local is not None:
            tier_of = peer.tier_map.tier_of
            if int(tier_of[layer, expert]) == int(peer.my_tier):
                self._refuse(f"LAND layer {layer} expert {expert}: already this tier's on this card (row {int(local)})", layer, expert)
            self.stats["reused"] += 1
            self._reused.add((layer, expert))
            return None
        free = [int(r) for r in self.ing.free_slots(layer)]
        if taken:
            free = [r for r in free if r not in taken]
        pair = (layer, expert) in getattr(peer, "pair_cells", ())
        if slot in free and not pair:
            return slot
        if member and slot not in free:
            free = []
        if not free and pair and self._stage_wanted():
            return STAGE   # formhp-nospare-b5-1113 (NS4B5): no free row for a PAIR cell: convert into the device buffer, the COMMIT copies it into the home
        if not free:
            self._refuse(("LAND layer %d expert %d: pair job without a free row (the host names slot %d, the home of an expert that leaves at the COMMIT; capacity %d, "
                          "all held)" if pair else "LAND layer %d expert %d: no spare row (the host names slot %d; capacity %d, all held)")
                         % (layer, expert, slot, int(self.ing.capacity(layer))), layer, expert)
        if pair:
            self.stats["pair_rows"] += 1
        return slot if slot in free else free[0]

    def _stage_wanted(self) -> bool:
        """The buffer is available: the switch (:func:`stage_on`), the NVFP4 payload form (a raw format reads its own checkpoint), and an ingest that can convert into a view."""
        fn = getattr(self.ing, "stage_supported", None)
        return bool(stage_on() and self.mb_mode == "payload" and callable(fn) and fn())

    def _stage_item(self, peer: Any, layer: int, expert: int, buf: Any) -> None:
        """LAND of one PAIR expert into its own device buffer (one expert, arena-shaped), bounded by the card's staging room (``peer.stage_room_bytes()``: the booked room above the
        corridor floor, the peer's no-staging-beside-a-prefill rule); over it = the named refusal (NACK), nothing landed for this cell."""
        need = int(self.ing.stage_bytes_per_expert())
        room_fn = getattr(peer, "stage_room_bytes", None)
        room = room_fn() if callable(room_fn) else None
        if room is not None and need > int(room):
            # (not ``staged + need``: the staged buffers are device memory already, out of the free VRAM the room was read from -- counting them again was a double count, review A3)
            # a refusal of SIZE, not of a (layer, tier): its own NACK word (STAGE_NACK), the host lowers its pair cap and holds nothing (review A2)
            self.stats["refused"] += 1
            fit = min(0xFFFF, len(getattr(self.ing, "staged", None) or ()) + int(room) // max(1, int(need)))   # NS9B5: the pairs this card can hold (staged so far + what the room still fits)
            exc = ArenaRefused(f"LAND layer {layer} expert {expert}: pair stage buffer over the card's staging room ({need} B asked, room {int(room)} B, this card fits {fit} pair(s)): the host plans fewer pairs",
                               (int(layer), int(expert), fit, STAGE_NACK))
            exc.where = None
            raise exc
        view = self.ing.alloc_stage_view(1)
        job = int(self._cur_job if self._cur_job is not None else -1)
        self._ingest("LAND", layer, expert, lambda: self.ing.ingest_payload(layer, expert, buf, stage=(view, 0, job), stream=self.stream))
        self.stats["staged"] += 1

    # -- COMMIT of the staged experts (``PeerSwapData.commit``) -------------------------------------------------------------------------
    def has_staged(self, layer: int, expert: int) -> bool:
        st = getattr(self.ing, "staged", None)
        return bool(st) and (int(layer), int(expert)) in st

    def commit_staged(self, peer: Any, items: Sequence[Tuple[int, int, int]], job: int) -> int:
        """The staged experts of this COMMIT, buffer -> their homes, device to device (:meth:`V100Ingest.commit_staged`: all or nothing, the owners that leave replaced).
        ``peer.leaving`` = the experts that leave at this COMMIT (the V100 peer names them), None = not checked. -> bytes copied."""
        try:
            moved = int(self.ing.commit_staged(items, getattr(peer, "leaving", None), stream=self.stream, round_stream=getattr(peer, "round_stream", None)))
            self.last_events = getattr(self.ing, "last_events", None)   # the copy's (start, end) events (PeerSwapData: d2d_ms)
        except self.errors as exc:
            L, e = (int(items[0][0]), int(items[0][1])) if items else (0, 0)
            self._refuse(f"COMMIT layer {L} expert {e}: {exc}", L, e)
        self.stats["stage_committed"] += len(items)
        return moved

    def _stage(self, row: Any, nb: int) -> Any:
        """The payload rows of a mailbox DOWN slot are host memory: one copy into the boot-allocated device buffer, the ingest reads that (as the peer always did)."""
        if self.buf_down is None:
            return row[self.hdr:self.hdr + nb]
        n = self.buf_down.numel()
        # formhp-v100landnosync-1110 (T0.3 step 4, int13 path): with an open ingest job the copy goes non_blocking -- source and
        # destination buffers belong to the swap stream's order, and the mailbox row stays stable until the receipt (end_job reads
        # the flags on the landing stream and syncs before the ack). Without a job the old synchronous copy stands.
        job_open = getattr(self.ing, "_jobq", None) is not None
        self.buf_down.copy_(row[self.hdr:self.hdr + n], non_blocking=job_open)
        return self.buf_down

    # -- formhp-z2r5-1116 (Z2R-5): the instrument books and the block buffer ---------------------------------------------------------------
    @staticmethod
    def _split_fresh() -> Dict[str, float]:
        return dict(stage=0.0, ingest=0.0, run=0.0, endjob=0.0, n=0, blocks=0, block_n=0, each_n=0, fallbacks=0)

    def _say(self, line: str) -> None:
        fn = getattr(self.ing, "log", None)
        if callable(fn):
            fn(line)

    def _stride_hint(self, payload_bytes: int) -> int:
        """The mailbox slot stride the peer's swap region gives a payload of ``payload_bytes`` (``formhp_swap_cascade.slot_stride``: header + payload, 64-aligned codec bytes, rounded up to 4 KiB)."""
        cn = _align(_align(int(payload_bytes) - self.hdr, 64) + 8, 64)
        return _align(self.hdr + cn, 4096)

    def _block_alloc(self, stride: int) -> None:
        """The block buffer: G rows of the mailbox stride on the card, allocated at the boot (``__init__``), booked as ``land_block_book_mib``. A stride that differs at run time (the hint was
        wrong) allocates again, LOUDLY -- that is a booking error, named."""
        g = land_block_n()
        self._blk = torch.empty((g, int(stride)), dtype=torch.uint8, device=self.ing.dev)
        self._say(f"V100-LAND-BLOCK buffer {g} x {int(stride)} B = {g * int(stride) / 2**20:.2f} MiB on {self.ing.dev} (boot allocation; the plan books {land_block_book_mib():.1f} MiB for the buffer and the batch temporaries)")

    def _block_wanted(self) -> Optional[str]:
        """None = this run lands in blocks; else why not (the old path then, said once per reason)."""
        if not land_block_on():
            return "switch off (FLLIPER_FORMHP_V100_LAND_BLOCK=0)"
        if getattr(self, "_block_off", None):
            return str(self._block_off)
        if self.mb_mode != "payload":
            return f"mailbox mode {self.mb_mode}"
        fn = getattr(self.ing, "block_why_not", None)
        if not callable(fn):
            return "the ingest has no block LAND"
        why = fn()
        if why:
            return why
        if self._blk is None:
            return getattr(self, "_block_off", None) or "no block buffer"
        return None

    def _split_line(self, job: int) -> None:
        """ONE line per LAND job, old and new path alike (comparable in the boot): ``V100-LAND-SPLIT`` = the job's parts as host-side stamps (no host sync) + the job's GPU window from a CUDA
        event pair; ``V100-LAND-BLOCK`` = the block path's own figures. Never raises."""
        try:
            sp = self._split
            n = int(sp["n"])
            if not n:
                return
            tm = self.ing.tm_take() if callable(getattr(self.ing, "tm_take", None)) else {}
            claim, sync = float(tm.get("claim", 0.0)) * 1e3, float(tm.get("synclist", 0.0)) * 1e3
            ingest = max(0.0, float(sp["ingest"]) * 1e3 - claim - sync)
            gpu = getattr(self.ing, "_last_gpu_ms", None)
            self._say(f"V100-LAND-SPLIT job={int(job)} n={n} stage_ms={float(sp['stage']) * 1e3:.1f} claim_ms={claim:.1f} ingest_ms={ingest:.1f} sync_ms={sync:.1f} "
                      f"endjob_ms={float(sp['endjob']) * 1e3:.1f} gpu_ms={'-' if gpu is None else format(float(gpu), '.1f')} path={'block' if sp['block_n'] and not sp['each_n'] else 'each' if not sp['block_n'] else 'mixed'} "
                      "(host-side stamps of stage = the mailbox rows -> card copy, claim = the slot backing, ingest = write + check launches without those two, sync = the slot-list sync, endjob = the flag read)")
            if sp["block_n"] or sp["fallbacks"]:
                self._say(f"V100-LAND-BLOCK job={int(job)} n={int(sp['block_n'])} ms={float(sp['run']) * 1e3:.1f} blocks={int(sp['blocks'])} g={land_block_n()} each_n={int(sp['each_n'])} "
                          f"fallbacks={int(sp['fallbacks'])} off={getattr(self, '_block_off', None) or '-'}")
        except Exception:  # noqa: BLE001 -- an instrument never costs a LAND
            pass

    def land_run(self, peer: Any, run: Sequence[Tuple[int, int, int, int]]) -> Tuple[int, Any]:
        """formhp-formstore-1117: the experts of the run that have a FORM COPY land from it (plain H2D, :meth:`_land_run_form`); the rest -- no copy, a pair cell
        that needs the staging buffer -- lands the way it always did, in runs of consecutive mailbox slots (block or expert by expert)."""
        if self.form is None or self.mb_mode != "payload" or not run:
            return self._land_run_conv(peer, run)
        moved, rest = self._land_run_form(peer, run)
        dev = self.ing.dev
        i = 0
        while i < len(rest):   # the rest in runs of consecutive DOWN slots (``_land_run_block`` / ``_land_run_each`` read ``rows(k0, n)``)
            j = i
            while j + 1 < len(rest) and int(rest[j + 1][0]) == int(rest[j][0]) + 1:
                j += 1
            b, dev = self._land_run_conv(peer, rest[i:j + 1])
            moved += b
            i = j + 1
        return moved, dev

    def _land_run_form(self, peer: Any, run: Sequence[Tuple[int, int, int, int]]) -> Tuple[int, List[Tuple[int, int, int, int]]]:
        """The FORM half of a run: the row of each expert as the old path picks it (:meth:`_row_for`; ``None`` = reused, ``STAGE`` = left to the old path), the records of
        all of them in ONE ``get_many`` (ring hits free, misses read from the form file with parallel readers), one ``ingest_form`` each (six H2D copies into the slot),
        ONE event behind them that frees the ring slots. -> (bytes moved, the run items left to the conversion path)."""
        t0 = time.perf_counter()
        rest: List[Tuple[int, int, int, int]] = []
        want: List[Tuple[Tuple[int, int, int, int], int]] = []
        held: Dict[int, set] = {}
        for item in run:
            _k, layer, expert, slot = int(item[0]), int(item[1]), int(item[2]), int(item[3])
            if not self.form.has(layer, expert):
                rest.append(item)
                continue
            row = self._row_for(peer, layer, expert, slot, taken=held.setdefault(layer, set()))
            if row is None:
                continue                      # reused: already held on this card
            if row == STAGE:
                rest.append(item)
                continue
            held[layer].add(int(row))
            want.append((item, int(row)))
        if not want:
            return 0, rest
        recs = self.form.get_many([(int(it[1]), int(it[2])) for it, _r in want])
        moved = 0
        landed: List[Tuple[int, int]] = []
        try:
            by_layer: Dict[int, List[Tuple[int, int, Any]]] = {}
            for (item, row), rec in zip(want, recs):
                if rec is None:
                    rest.append(item)         # the record could not be read: the old path converts it
                    continue
                by_layer.setdefault(int(item[1]), []).append((int(item[2]), int(row), rec))
            # one ingest_form an expert (measured 17.11.: ONE claim_slots for the layer before the copies was SLOWER -- x4 2.58 vs 3.18 GB/s, x16 6.3 vs 6.7 --
            # the per-slot claim on the host overlaps the copies already queued on the card)
            for layer, grp in by_layer.items():
                for e, r, rec in grp:
                    self._ingest("LAND", layer, e, lambda: self.ing.ingest_form(layer, e, self.form.views(rec), slot=r, stream=self.stream))
                    landed.append((layer, e))   # booked AT ONCE: a refusal of a later expert rolls this one back with the job (all or nothing)
                    self._job.append((layer, e))
                    self.stats["landed"] += 1
                    moved += int(rec.numel())
        finally:
            ev = None
            if torch.cuda.is_available() and getattr(self.ing, "dev", None) is not None and torch.device(self.ing.dev).type == "cuda":
                ev = torch.cuda.Event()
                ev.record(self.stream or torch.cuda.current_stream(self.ing.dev))
            for (item, _row), rec in zip(want, recs):
                if rec is None:
                    continue
                if ev is not None:
                    self.form.release_after(int(item[1]), int(item[2]), ev)
                else:
                    self.form.release_now(int(item[1]), int(item[2]))
        rest.sort(key=lambda it: int(it[0]))
        self._form_n["form"] += len(landed)
        self._form_n["form_ms"] += (time.perf_counter() - t0) * 1e3
        self._split["n"] += len(landed)
        return moved, rest

    def _up_from_form(self, mailbox: Any, layer: int) -> bool:
        """formhp-formstore-1117 (B4): the PREPARE takes the Marlin form copy -- a store is attached and its record is exactly one mailbox payload of this layer
        (a different size is named once and the store is not used for the PREPARE)."""
        st = self.form_up
        if st is None:
            return False
        want = int(mailbox.codec.for_layer(int(layer)).nbytes)
        have = int(st.hdr.get("geometry", {}).get("payload_bytes", -1))
        if have != want:
            if not getattr(self, "_up_form_said", False):
                self._up_form_said = True
                self._say(f"FORMHP-FORMSTORE marlin record {have} B != the mailbox payload {want} B: the PREPARE exports on the card (the store is not used for UP)")
            self.form_up = None
            return False
        return True

    def form_line(self) -> Optional[str]:
        """FORMHP-FORMSTORE line of this card (None without a store): the store's own counters + how many LANDs took the form copy / the conversion."""
        if self.form is None:
            return None
        n = self._form_n
        up = f" | {self.form_up.line()} up_form={n.get('up_form', 0)}" if self.form_up is not None else " | up_form=off"
        return f"{self.form.line()} landed_form={n['form']} form_ms={n['form_ms']:.1f} landed_conv={n['conv']}{up}"

    def _land_run_conv(self, peer: Any, run: Sequence[Tuple[int, int, int, int]]) -> Tuple[int, Any]:
        """The conversion path of a run (Marlin payload -> 1Cat on the card): the block path (Z2R-5) or expert by expert."""
        self._form_n["conv"] += len(run)
        t0 = time.perf_counter()
        why = self._block_wanted()
        try:
            if why is None:
                return self._land_run_block(peer, run)
            if why and why != getattr(self, "_block_said", None) and land_block_on():
                self._block_said = why
                self._say(f"V100-LAND-BLOCK not used for this run: {why} (expert by expert)")
            return self._land_run_each(peer, run)
        finally:
            self._split["run"] += time.perf_counter() - t0

    def _land_run_each(self, peer: Any, run: Sequence[Tuple[int, int, int, int]], only: Optional[Sequence[int]] = None) -> Tuple[int, Any]:
        """The expert-by-expert LAND of a run (the code that stood in ``land_run`` before Z2R-5). ``only`` = positions of the run to land (the block path's fallback: the rest is landed)."""
        rows = peer.mailbox.rows(peer.seat, DOWN, run[0][0], len(run)) if self.mb_mode == "payload" else None   # a header-only half reads no payload
        moved = 0
        sp = self._split
        for j, (_k, layer, expert, slot) in enumerate(run):
            if only is not None and j not in only:
                continue
            layer, expert, slot = int(layer), int(expert), int(slot)
            if self.mb_mode == "refuse":
                self._refuse(f"LAND layer {layer} expert {expert}: {self._mb_refusal()}", layer, expert)
            row = self._row_for(peer, layer, expert, slot)
            if row is None:
                continue
            nb = int(peer.mailbox.codec.for_layer(layer).nbytes)
            if row == STAGE:   # formhp-nospare-b5-1113 (NS4B5)
                t_s = time.perf_counter()
                buf_ = self._stage(rows[j], nb)
                sp["stage"] += time.perf_counter() - t_s
                self._stage_item(peer, layer, expert, buf_)
                moved += nb
                continue
            if self.mb_mode == "ckpt":   # a raw format: the expert comes from this card's own checkpoint, the DOWN half is the header only
                t_i = time.perf_counter()
                self._ingest("LAND", layer, expert, lambda: self.ing.ingest_checkpoint(layer, expert, slot=row, stream=self.stream))
                sp["ingest"] += time.perf_counter() - t_i
            else:
                t_s = time.perf_counter()
                buf = self._stage(rows[j], nb)
                t_i = time.perf_counter()
                sp["stage"] += t_i - t_s
                self._ingest("LAND", layer, expert, lambda: self.ing.ingest_payload(layer, expert, buf, slot=row, stream=self.stream))
                sp["ingest"] += time.perf_counter() - t_i
                moved += nb
            self._job.append((layer, expert))
            self.stats["landed"] += 1
            sp["n"] += 1
            sp["each_n"] += 1
        return moved, self.ing.dev

    def _land_run_block(self, peer: Any, run: Sequence[Tuple[int, int, int, int]]) -> Tuple[int, Any]:
        """formhp-z2r5-1116: the run lands in blocks of up to G experts of one layer (a run is one layer: ``PeerSwapData._copy_in`` splits by layer). The ROW of each expert is chosen
        exactly as the expert-by-expert path chooses it (:meth:`_row_for`, with the rows the block already holds taken out of the free list). A cell that needs the staging buffer (a
        pair with no free row) and a run position already landed are handled on the old path, in the run's order."""
        rows = peer.mailbox.rows(peer.seat, DOWN, run[0][0], len(run))
        moved = 0
        G = int(self._blk.shape[0])
        pend: List[Tuple[int, int, int, int, int]] = []   # (position in the run, layer, expert, row, nbytes)
        taken: Dict[int, set] = {}
        keys: set = set()

        def flush() -> int:
            if not pend:
                return 0
            batch = list(pend)
            pend.clear()
            taken.clear()
            keys.clear()
            return self._land_block(peer, rows, run, batch)

        for j, (_k, layer, expert, slot) in enumerate(run):
            layer, expert, slot = int(layer), int(expert), int(slot)
            if (layer, expert) in keys:
                moved += flush()   # the same expert twice in a run: the second sees the first landed (the old path's order)
            row = self._row_for(peer, layer, expert, slot, taken.get(layer))
            if row is None:
                continue
            nb = int(peer.mailbox.codec.for_layer(layer).nbytes)
            if row == STAGE:   # formhp-nospare-b5-1113 (NS4B5): the pair cell's own device buffer, on the old path, after the block that precedes it
                moved += flush()
                t_s = time.perf_counter()
                buf_ = self._stage(rows[j], nb)
                self._split["stage"] += time.perf_counter() - t_s
                self._stage_item(peer, layer, expert, buf_)
                moved += nb
                continue
            if pend and (pend[0][1] != layer):
                moved += flush()
            pend.append((j, layer, expert, int(row), nb))
            taken.setdefault(layer, set()).add(int(row))
            keys.add((layer, expert))
            if len(pend) >= G:
                moved += flush()
        moved += flush()
        return moved, self.ing.dev

    def _land_block(self, peer: Any, rows: torch.Tensor, run: Sequence[Tuple[int, int, int, int]], batch: List[Tuple[int, int, int, int, int]]) -> int:
        """One block of the MAILBOX path (one layer, <= G experts; ``batch`` = (position in the run, layer, expert, row, nbytes)): the rows' copy to the card (one ``copy_`` per stretch of
        consecutive run positions, into the boot-allocated block buffer), then :meth:`_ingest_batch`."""
        if getattr(self, "_block_off", None):   # switched off by name part way through this run (three failed blocks): the rest lands the old way
            return self._land_each_positions(peer, batch, lambda pos, nb: self._stage(rows[pos], nb))
        sp = self._split
        blk = self._blk
        g = len(batch)
        stride = int(rows.shape[1])
        if int(blk.shape[1]) != stride:
            self._say(f"V100-LAND-BLOCK buffer stride {int(blk.shape[1])} != the mailbox stride {stride}: allocated again (a BOOKING ERROR of the hint, named)")
            self._block_alloc(stride)
            blk = self._blk
        job_open = getattr(self.ing, "_jobq", None) is not None
        t_s = time.perf_counter()
        i = 0
        while i < g:   # consecutive positions of the run are consecutive rows of the pinned mailbox: ONE copy for the stretch
            k = i
            while k + 1 < g and batch[k + 1][0] == batch[k][0] + 1:
                k += 1
            blk[i:k + 1].copy_(rows[batch[i][0]:batch[k][0] + 1], non_blocking=job_open)
            i = k + 1
        sp["stage"] += time.perf_counter() - t_s
        return self._ingest_batch(peer, batch, blk, lambda pos, nb: self._stage(rows[pos], nb))

    def _ingest_batch(self, peer: Any, batch: List[Tuple[int, int, int, int, int]], blk: torch.Tensor, fetch: Callable[[int, int], Any]) -> int:
        """``ing.ingest_block`` of one batch whose rows sit in ``blk`` (uint8 ``[g, stride]`` on the card) + the books. A named refusal of the ingest is the NACK of the job (as on the
        old path); anything else gives the block back and lands its experts the old way (``fetch(position, nbytes)`` = the payload of one expert for that path), said loudly."""
        sp = self._split
        layer = batch[0][1]
        g = len(batch)
        t_i = time.perf_counter()
        items = [(e, row) for (_j, _l, e, row, _nb) in batch]
        try:
            self.ing.ingest_block(layer, items, blk, base=self.hdr, stream=self.stream)
        except V100IngestError as exc:
            sp["ingest"] += time.perf_counter() - t_i
            bad = getattr(exc, "expert", None)
            e0 = int(bad) if bad is not None else int(batch[0][2])
            self._refuse(f"LAND layer {layer} expert {e0}: {exc}", layer, e0)
        except BlockUnsupported as exc:
            sp["ingest"] += time.perf_counter() - t_i
            self._block_fallback(f"block not supported here: {exc}", sticky=False)
            return self._land_each_positions(peer, batch, fetch)
        except self.errors as exc:   # the ingest's own refusal class (a stand-in of a test): the NACK of the job
            sp["ingest"] += time.perf_counter() - t_i
            self._refuse(f"LAND layer {layer} expert {batch[0][2]}: {exc}", layer, int(batch[0][2]))
        except Exception as exc:  # noqa: BLE001 -- anything else is NOT a refusal of the experts: give the block back (ingest_block did), say it, land them the old way
            sp["ingest"] += time.perf_counter() - t_i
            self._block_fallback(f"{type(exc).__name__}: {str(exc)[:200]}", sticky=True)
            return self._land_each_positions(peer, batch, fetch)
        sp["ingest"] += time.perf_counter() - t_i
        self._block_streak = 0
        for (_j, _l, e, _row, _nb) in batch:
            self._job.append((layer, e))
        self.stats["landed"] += g
        sp["n"] += g
        sp["block_n"] += g
        sp["blocks"] += 1
        return sum(b[4] for b in batch)

    def _land_each_positions(self, peer: Any, batch: List[Tuple[int, int, int, int, int]], fetch: Callable[[int, int], Any]) -> int:
        """The block fell back: the same experts, expert by expert, in the same rows (``_row_for`` is NOT asked again: the rows are the decision). ``fetch(position, nbytes)`` = the payload."""
        sp = self._split
        moved = 0
        for (j, layer, expert, row, nb) in batch:
            t_s = time.perf_counter()
            buf = fetch(j, nb)
            t_i = time.perf_counter()
            sp["stage"] += t_i - t_s
            self._ingest("LAND", layer, expert, lambda: self.ing.ingest_payload(layer, expert, buf, slot=row, stream=self.stream))
            sp["ingest"] += time.perf_counter() - t_i
            self._job.append((layer, expert))
            self.stats["landed"] += 1
            sp["n"] += 1
            sp["each_n"] += 1
            moved += nb
        return moved

    def _land_bar_block(self, peer: Any, btodo: Sequence[Tuple[int, int, int, int]], bar: Any) -> Any:
        """formhp-z2r5-1116: the BAR1 lane's DOWN rows (the 5090 wrote them into THIS card's VRAM over BAR1: no host copy, no block buffer) land in blocks too -- a stretch of consecutive lane rows
        of one layer is ONE ``bar.rows(seat, DOWN, k0, n)`` view handed to ``ingest_block`` as it is. Row choice, lane checksum and refusals are :meth:`land_bar`'s."""
        G = int(self._blk.shape[0]) if self._blk is not None else land_block_n()
        pend: List[Tuple[int, int, int, int, int]] = []   # (lane row k, layer, expert, row, nbytes)
        taken: Dict[int, set] = {}

        def fetch(k: int, nb: int) -> Any:
            return bar.rows(peer.seat, DOWN, int(k), 1)[0][self.hdr:self.hdr + nb]

        def flush() -> None:
            if not pend:
                return
            batch = list(pend)
            pend.clear()
            taken.clear()
            i = 0
            while i < len(batch):   # one block per stretch of consecutive lane rows
                k = i
                while k + 1 < len(batch) and batch[k + 1][0] == batch[k][0] + 1:
                    k += 1
                part = batch[i:k + 1]
                if getattr(self, "_block_off", None):
                    self._land_each_positions(peer, part, fetch)
                else:
                    self._ingest_batch(peer, part, bar.rows(peer.seat, DOWN, int(part[0][0]), len(part)), fetch)
                i = k + 1

        for k, layer, expert, slot in btodo:
            k, layer, expert, slot = int(k), int(layer), int(expert), int(slot)
            row = self._row_for(peer, layer, expert, slot, taken.get(layer))
            if row is None:
                continue
            check = getattr(bar, "verify_row", None)
            bad = check(k) if callable(check) else None
            if bad:
                flush()
                self._refuse(f"LAND layer {layer} expert {expert}: lane checksum mismatch ({bad})", layer, expert)
            nb = int(peer.mailbox.codec.for_layer(layer).nbytes)
            if row == STAGE:   # formhp-nospare-b5-1113 (NS4B5)
                flush()
                self._stage_item(peer, layer, expert, fetch(k, nb))
                continue
            if pend and pend[0][1] != layer:
                flush()
            pend.append((k, layer, expert, int(row), nb))
            taken.setdefault(layer, set()).add(int(row))
            if len(pend) >= G:
                flush()
        flush()
        return self.ing.dev

    def _block_fallback(self, why: str, *, sticky: bool) -> None:
        """LOUD, never silent: the line names the reason; three sticky failures in a row switch the block path off for this process (named, once)."""
        self._block_fallbacks += 1
        self._split["fallbacks"] += 1
        self._say(f"V100-LAND-BLOCK FALLBACK #{self._block_fallbacks}: {why} -- the block's claims are given back, its experts land expert by expert")
        if sticky:
            self._block_streak += 1
            if self._block_streak >= 3:
                self._block_off = f"3 block failures in a row, the last: {why}"
                self._say(f"V100-LAND-BLOCK OFF: {self._block_off}")

    def land_bar(self, peer: Any, btodo: Sequence[Tuple[int, int, int, int]], bar: Any) -> Any:
        """The lane's DOWN rows (``k`` = row of the staging in THIS card's VRAM) -> rows. ``bar``: ``rows(seat, DOWN, k0, n)`` and ``verify_row(k)`` (None = the row
        carries the payload its header checksum announces, else why not: refused by name)."""
        t_lb = time.perf_counter()
        if self._block_wanted() is None:
            try:
                return self._land_bar_block(peer, btodo, bar)
            finally:
                self._split["run"] += time.perf_counter() - t_lb
        for k, layer, expert, slot in btodo:
            layer, expert, slot = int(layer), int(expert), int(slot)
            row = self._row_for(peer, layer, expert, slot)
            if row is None:
                continue
            check = getattr(bar, "verify_row", None)
            bad = check(int(k)) if callable(check) else None
            if bad:
                self._refuse(f"LAND layer {layer} expert {expert}: lane checksum mismatch ({bad})", layer, expert)
            nb = int(peer.mailbox.codec.for_layer(layer).nbytes)
            src = bar.rows(peer.seat, DOWN, int(k), 1)[0][self.hdr:self.hdr + nb]
            if row == STAGE:   # formhp-nospare-b5-1113 (NS4B5)
                self._stage_item(peer, layer, expert, src)
                continue
            self._ingest("LAND", layer, expert, lambda: self.ing.ingest_payload(layer, expert, src, slot=row, stream=self.stream))
            self._job.append((layer, expert))
            self.stats["landed"] += 1
        return self.ing.dev

    # -- PREPARE ---------------------------------------------------------------------------------------------------------------------
    def _need_held(self, what: str, layer: int, expert: int) -> None:
        if self.ing.local_of(layer, expert) is None:
            self._refuse(f"{what} layer {layer} expert {expert}: not held on this card, nothing to export", layer, expert)

    def export_bar(self, peer: Any, bar_items: Sequence[Tuple[int, int, int, int]], job: int, bar: Any) -> Any:
        """The experts of ``bar_items`` into the 5090's UP zone through the lane's push: ``bar.push(k, job, layer, expert, payload)`` (payload, checksum, flag, fence
        read, header LAST); a lane in receipt mode (``bar.ack``: the host has the weights) gets ``bar.push_ack`` and no payload."""
        for k, layer, expert, _slot in bar_items:
            layer, expert = int(layer), int(expert)
            self._need_held("PREPARE", layer, expert)
            if getattr(bar, "ack", False):
                bar.push_ack(int(k), int(job), layer, expert)
            else:
                pay = self._ingest("PREPARE", layer, expert, lambda: self.ing.export_payload(layer, expert, out=self.buf_up))
                bar.push(int(k), int(job), layer, expert, pay)
            self.stats["exported"] += 1
        return self.ing.dev

    def export_runs(self, mailbox: Any, seat: int, direction: int, job: int, items: Sequence[Tuple[int, int, int, int]]) -> int:
        moved = 0
        for k, layer, expert, _slot in items:
            layer, expert = int(layer), int(expert)
            if self.mb_mode == "refuse":
                self._refuse(f"PREPARE layer {layer} expert {expert}: {self._mb_refusal()}", layer, expert)
            self._need_held("PREPARE", layer, expert)
            if self.mb_mode == "ckpt":   # the receipt: this card released the row; the host fills the UP payload from ITS source when the cascade reads it
                mailbox.put_header(seat, direction, int(k), int(job), layer, expert)
            elif self._up_from_form(mailbox, layer):
                # formhp-formstore-1117 (B4): the MARLIN form copy of the expert IS the payload the host would have for it (built by the host's own
                # native_to_marlin; the V100 export of the same expert is byte-equal, 256/256 measured 17.11.) -- a host-RAM copy into the UP slot,
                # no inverse conversion on the card, no D2H over the card's link
                rec = self.form_up.get(layer, expert)
                if rec is None:
                    pay = self._ingest("PREPARE", layer, expert, lambda: self.ing.export_payload(layer, expert, out=self.buf_up))
                else:
                    try:
                        pay = rec[: int(mailbox.codec.for_layer(layer).nbytes)]
                        self._form_n["up_form"] = self._form_n.get("up_form", 0) + 1
                        moved += mailbox.put_payload(seat, direction, int(k), int(job), layer, expert, pay)
                    finally:
                        self.form_up.release_now(layer, expert)
                    self.stats["exported"] += 1
                    continue
                moved += mailbox.put_payload(seat, direction, int(k), int(job), layer, expert, pay)
            else:
                pay = self._ingest("PREPARE", layer, expert, lambda: self.ing.export_payload(layer, expert, out=self.buf_up))
                moved += mailbox.put_payload(seat, direction, int(k), int(job), layer, expert, pay)
            self.stats["exported"] += 1
        return moved
