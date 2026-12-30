# SPDX-License-Identifier: Apache-2.0
"""formhp_arena_1cat_raw -- LAND / COMMIT / release / PREPARE of single experts on a V100 whose arena holds the checkpoint's OWN blocks
(GGUF ggml rows, int4 streams + scales + zero points): the format-neutral twin of ``formhp_arena_1cat.V100Ingest`` (formhp-v100-formats-1107).

STANDALONE like the other V100 modules (torch + numpy; loaded by file path by the peer). Same life cycle and the same method names the peer
calls on ``V100Ingest`` (ingest_payload / export_payload / publish / release / sync_g2l / local_of / free_slots / holds / selftest / warm /
stats / ``V100IngestError``), so the peer is format-blind:

  * LAND:    ``ingest_payload(L, e, buf)`` -- the swap payload bytes (``formhp_swap_codec`` layout of THIS checkpoint: the codec the 3080 landing runs) -> a FREE local slot
             (state LANDED, ``g2l`` untouched). The payload fields ARE the arena's blocks: GGUF = a byte copy of the ggml rows (+ the ``tt``
             check), int4 = a byte copy of the code streams / zero points + the exact scale dtype conversion. Nothing is computed, nothing
             requantised.
  * COMMIT:  ``publish`` / ``sync_g2l`` (one int32 store, ordered on the compute stream).
  * release: ``g2l = -1`` + an event; the slot is FREE; a later LAND waits for the event.
  * PREPARE: ``export_payload(L, e, out)`` -- the held expert as payload bytes (the arena's blocks, a byte copy). Transport equality: a payload
             landed and exported again is byte-equal (a copy without arithmetic: the one place bit-equality is checked).

The payload CODEC of a format is a small object (``record_from_payload`` / ``payload_from_record``); the formats register theirs below.
"""
from __future__ import annotations

import importlib.util
import os
import sys
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
FREE, LANDED, LIVE, LENT, LOST = 0, 1, 2, 3, 4   # v100lend-peer-1110: see formhp_arena_1cat (LENT = un-mapped, lent to a PF2b episode)
#: v100-1224: see formhp_arena_1cat (this module stands alone, so it has its own)
ROWS_AT_ONCE_ENV = "FLLIPER_FORMHP_V100_ROWS_AT_ONCE"


def rows_at_once_on() -> bool:
    return str(os.environ.get(ROWS_AT_ONCE_ENV, "1")).strip().lower() not in ("0", "false", "no", "off")


def stands(ing: Any) -> np.ndarray:
    """What stands in the card's table [layers, experts]: read once, then kept by every writer of it (all of them are in this class)."""
    if ing._g2l_host is None:
        ing._g2l_host = np.array(ing.x.g2l.cpu().numpy(), np.int32)
    return ing._g2l_host


def write_rows(ing: Any, ls: List[int], tier_of: np.ndarray, tier: int) -> None:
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
    if new and ing.onto_card is not None:                                            # one copy from the first layer that changes to the last: one between them that is not concerned is written as it stands
        at = [li[k] for k in new]
        host[at] = rows[new]
        ing.onto_card(ing.x.g2l[min(at):max(at) + 1], host[min(at):max(at) + 1])
    elif new:
        for k, t in zip(new, torch.from_numpy(rows[new]).to(ing.dev)):
            ing.x.g2l[li[k]].copy_(t)
            host[li[k]] = rows[k]


PROJ = ("gate_proj", "up_proj", "down_proj")


class V100IngestError(RuntimeError):
    """Every refusal of the ingest, by name (layer, expert, what)."""


def _sibling(name: str):
    m = sys.modules.get(name)
    if m is None:
        spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py"))
        m = importlib.util.module_from_spec(spec)
        sys.modules[name] = m
        try:
            spec.loader.exec_module(m)
        except BaseException:
            sys.modules.pop(name, None)
            raise
    return m


def _lanes():
    """``formhp_bufswap_lanes`` (what a copy that fails half way means; it needs numpy alone): the one of this process, or the file."""
    return sys.modules.get("flliper.srt.layers.moe.formhp_bufswap_lanes") or _sibling("formhp_bufswap_lanes")


def _codec():
    """formhp-einecode-s5a-1110 (E): ``formhp_swap_codec`` = THE payload layout (``MarlinPayloadCodec``: what the host and the 3080s run). A member of the
    flliper package takes the package module; loaded by path (the V100 peer, ``python -I``) the host's own instance when this process has one, else the
    file by path -- never an import of flliper from here (the leaf imports none)."""
    if __name__.startswith("flliper."):
        from . import formhp_swap_codec as C

        return C
    return sys.modules.get("flliper.srt.layers.moe.formhp_swap_codec") or sys.modules.get("formhp_swap_codec") or _sibling("formhp_swap_codec")


def _forms():
    """formhp_v100_forms (stdlib only). As a member of the flliper package (the host: ``formhp_v100_host.format_payload``; ``__name__`` starts with
    ``flliper.``) the PACKAGE module by a package-relative import -- exactly the old behaviour, one module object. Loaded by path (the V100 peer under
    ``python -I``) the relative import is never tried: the file by path. NEVER an import of the flliper package from the peer's copy, not even a
    lazy one or one in a ``try`` (a boot died of such an import on 08.11.)."""
    if __name__.startswith("flliper."):
        from . import formhp_v100_forms as F

        return F
    return _sibling("formhp_v100_forms")


# ------------------------------------------------------------------------------------------------------------------------------------
# payload codecs (the checkpoint's blocks <-> the swap payload bytes)
# ------------------------------------------------------------------------------------------------------------------------------------
class GgufCodec:
    """GGUF: payload fields = the host GgufArenaBlock's (``w13`` [2I, rb] | ``w1`` / ``w3``, ``w2`` [H, rb], ``tt`` int32 [3]) = the ggml rows."""

    fmt = "gguf"

    def __init__(self, sel: Any, ckpt: str, ck: Any = None):
        self.C = _codec()
        self.G = _sibling("formhp_v100_gguf")
        self.ck = ck if ck is not None else self.G.GgufCheckpoint(ckpt)
        self.table = self.G.payload_table(self.ck, self.C)
        self.types = self.ck.type_table()

    @property
    def nbytes(self) -> int:
        return self.table.nbytes

    def record_from_payload(self, L: int, buf: torch.Tensor) -> Dict[str, torch.Tensor]:
        spec = self.table.for_layer(L)
        fields, _exact = self.C.record_views(spec, buf)
        want = torch.tensor(self.types[int(L)], dtype=torch.int32)
        tt = fields["tt"].detach().cpu().reshape(-1)[:3]
        if not torch.equal(tt, want):
            raise V100IngestError(f"layer {L}: payload ggml types {tt.tolist()} != the checkpoint's {want.tolist()} for that layer")
        return {f: t for f, t in fields.items() if f != "tt"}

    def payload_from_record(self, L: int, rec: Mapping[str, torch.Tensor], out: Optional[torch.Tensor]) -> torch.Tensor:
        spec = self.table.for_layer(L)
        tt = torch.tensor(self.types[int(L)], dtype=torch.int32, device=rec["w2"].device)
        if "w13" in spec.offsets and "w13" not in rec:       # (the checkpoint's two tensors)
            rec = {"w13": torch.cat([rec["w1"], rec["w3"]], 0), "w2": rec["w2"]}
        return self.C.pack_record(spec, {**rec, "tt": tt}, None, out)


class Int4Codec:
    """int4: payload fields = the canonical record per projection (``gate_q`` uint8 [I, H/2] | ``gate_s`` [I, H/g] in the checkpoint's scale dtype |
    ``gate_z`` uint8 [I, H/g] only for an asymmetric checkpoint, the same for ``up_*`` and ``down_*`` [H, I/2]) -- the rows as the host's
    canonical record (expfmt ``marlin_to_projections`` / ``native_block``) holds them; a symmetric checkpoint ships no zero points."""

    fmt = "int4"

    def __init__(self, sel: Any, ckpt: str, scale_dtype: Optional[torch.dtype] = None, has_zp: Optional[bool] = None):
        self.C = _codec()
        F = _forms()
        G, zp = F.int4_group_size(ckpt)   # G = -1: per output channel (one scale column)
        self.has_zp = bool(zp if has_zp is None else has_zp)
        self.scale_dtype = scale_dtype or Int4ScaleProbe.dtype(ckpt)
        H, I = int(sel.geometry.hidden), int(sel.geometry.inter)
        shapes: Dict[str, Tuple[Tuple[int, ...], torch.dtype]] = {}
        for p, (n, k) in (("gate", (I, H)), ("up", (I, H)), ("down", (H, I))):
            c = 1 if G < 0 else k // G
            shapes[f"{p}_q"] = ((n, k // 2), torch.uint8)
            shapes[f"{p}_s"] = ((n, c), self.scale_dtype)
            if self.has_zp:
                shapes[f"{p}_z"] = ((n, c), torch.uint8)
        self.spec = self.C.MarlinPayloadCodec(shapes)

    @property
    def nbytes(self) -> int:
        return self.spec.nbytes

    def record_from_payload(self, L: int, buf: torch.Tensor) -> Dict[str, Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]]:
        fields, _exact = self.C.record_views(self.spec, buf)
        return {f"{p}_proj": (fields[f"{p}_q"], fields[f"{p}_s"], fields.get(f"{p}_z")) for p in ("gate", "up", "down")}

    def payload_from_record(self, L: int, rec: Mapping[str, Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]],
                            out: Optional[torch.Tensor]) -> torch.Tensor:
        fields: Dict[str, torch.Tensor] = {}
        for p in ("gate", "up", "down"):
            q, s, z = rec[f"{p}_proj"]
            fields[f"{p}_q"] = q
            fields[f"{p}_s"] = s.to(self.scale_dtype)  # fp16 -> the checkpoint's dtype: exact (the scale was exact in fp16 on landing)
            if self.has_zp:
                if z is None:
                    raise V100IngestError(f"layer {L}: asymmetric checkpoint but the held expert has no zero points")
                fields[f"{p}_z"] = z
        return self.C.pack_record(self.spec, fields, None, out)


class TmCodec:
    """FP8 / MXFP4: payload fields = the raw record per projection (``gate_w`` / ``gate_s`` ...): FP8 weight bytes [N, K] + the scales as the checkpoint
    ships them (fp32, block / row / channel / tensor form), MXFP4 packed e2m1 [N, K/2] + e8m0 bytes [N, K/32] -- exactly the checkpoint's blocks."""

    def __init__(self, sel: Any, ckpt: str):
        self.C = _codec()
        self.fmt = sel.format
        self.spec_x = _sibling("formhp_v100_experts_tm").spec_for(sel.format, ckpt, int(sel.geometry.hidden), int(sel.geometry.inter))
        self.spec = self.C.MarlinPayloadCodec(self.spec_x.payload_shapes())

    @property
    def nbytes(self) -> int:
        return self.spec.nbytes

    @property
    def _parts(self) -> Tuple[str, ...]:
        """nemochonk-1220: the projections of the checkpoint's expert kind (gate / up / down, or up = w1 / down = w2 of the one-matrix kind)."""
        return tuple(p[:-5] for p in getattr(self.spec_x, "proj", PROJ))

    def record_from_payload(self, L: int, buf: torch.Tensor) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
        fields, _ex = self.C.record_views(self.spec, buf)
        return {f"{p}_proj": (fields[f"{p}_w"], fields[f"{p}_s"]) for p in self._parts}

    def payload_from_record(self, L: int, rec: Mapping[str, Tuple[torch.Tensor, torch.Tensor]], out: Optional[torch.Tensor]) -> torch.Tensor:
        fields = {}
        for p in self._parts:
            w, s = rec[f"{p}_proj"]
            fields[f"{p}_w"] = w.contiguous().view(torch.uint8)
            fields[f"{p}_s"] = s.to(torch.float32) if self.fmt == "fp8" else s.contiguous().view(torch.uint8)
        return self.C.pack_record(self.spec, fields, None, out)


def _exl3_lib():
    """formhp_v100_experts_exl3 -- the package's ONE module object (EXL3 exists on the member rank only: it reads the checkpoint through flliper)."""
    if not __name__.startswith("flliper."):
        raise V100IngestError("EXL3 experts need the flliper package (the V100 member rank); the path-loaded peer has no EXL3 form")
    from . import formhp_v100_experts_exl3 as m

    return m


class Exl3Codec:
    """EXL3 (formhp-exl3-1121): payload fields = the host Exl3ArenaBlock's six row fields (``w13`` gate | up trellis, ``w2``, ``su13``, ``sv13``,
    ``su2``, ``sv2``) = the checkpoint's bytes, which ARE this card's arena rows: record = the field views, LAND and PREPARE are byte copies. The
    layout is the swap codec's table over the per-layer shapes (the bit rate K may differ per layer). Member rank only (it reads the checkpoint's
    per-layer bit rates through the flliper package)."""

    fmt = "exl3"

    def __init__(self, sel: Any, ckpt: str):
        if not __name__.startswith("flliper."):
            raise V100IngestError("the EXL3 payload codec needs the flliper package (the V100 member rank); the path-loaded peer has no EXL3 form")
        from flliper.srt.expfmt.kernel_impl import exl3_arena as xa
        from flliper.srt.model_loader import exl3_dense as xd

        self.C = _codec()
        self.fields = xa.FIELDS
        h, i = int(sel.geometry.hidden), int(sel.geometry.inter)
        try:
            bits = {k[1]: (v[0], v[2]) for k, v in xd.expert_bits(ckpt).items() if k[0] == "lm"}
        except xd.Exl3DenseError as exc:
            raise V100IngestError(str(exc)) from exc
        self.table = self.C.MarlinPayloadCodec.from_layer_shapes({L: {f: xa.field_shapes(h, i, k13, k2)[f] for f in xa.FIELDS}
                                                                  for L, (k13, k2) in bits.items()})

    @property
    def nbytes(self) -> int:
        return self.table.nbytes

    def record_from_payload(self, L: int, buf: torch.Tensor) -> Dict[str, torch.Tensor]:
        fields, _exact = self.C.record_views(self.table.for_layer(L), buf)
        return {f: fields[f] for f in self.fields}

    def payload_from_record(self, L: int, rec: Mapping[str, torch.Tensor], out: Optional[torch.Tensor]) -> torch.Tensor:
        spec = self.table.for_layer(L)
        return self.C.pack_record(spec, {f: rec[f].reshape(spec.shapes[f][0]) for f in self.fields}, None, out)


def make_codec(sel: Any, ckpt: str):
    """The payload codec of this checkpoint's format -- from the selection and the checkpoint alone (no card, no arena): the V100 ingest and the
    HOST's payload builder (:func:`checkpoint_payload`) use the same object."""
    try:
        return {"gguf": GgufCodec, "int4": Int4Codec, "fp8": TmCodec, "mxfp4": TmCodec, "exl3": Exl3Codec}[sel.format](sel, ckpt)
    except KeyError:
        raise V100IngestError(f"no raw payload codec for format {sel.format}") from None


def checkpoint_payload(sel: Any, ckpt: str, layer: int, expert: int, codec: Any = None, out: Optional[torch.Tensor] = None) -> torch.Tensor:
    """The swap payload of expert (layer, expert) built STRAIGHT FROM THE CHECKPOINT's raw blocks (CPU): what a sender that holds the checkpoint
    (the host) writes into a V100 seat's DOWN slot instead of converting its Marlin arena back -- the bytes are the checkpoint's, the payload
    is a re-labelling (no arithmetic). GGUF: the ggml rows + tt; int4: codes stream / scales as shipped / zero points."""
    codec = codec or make_codec(sel, ckpt)
    if sel.format == "gguf":
        rows = codec.ck.expert_rows(int(layer), [int(expert)])
        rec = {k: torch.from_numpy(v[0]) for k, v in rows.items()}
    elif sel.format in ("fp8", "mxfp4"):
        rec = codec.spec_x.load_experts(int(layer), [int(expert)])[int(expert)]
    elif sel.format == "exl3":   # formhp-exl3-1121: the six row fields as the checkpoint ships them
        rec = _exl3_lib().expert_record(ckpt, int(layer), int(expert), int(sel.geometry.hidden), int(sel.geometry.inter))
    else:
        I4 = _sibling("formhp_v100_experts_int4")
        gs, v2 = I4.int4_params(ckpt)
        rec = I4.load_expert_projection(ckpt, I4.detect_convention(ckpt), int(layer), [int(expert)], v2)[int(expert)]
    return codec.payload_from_record(int(layer), rec, out)


def payload_nbytes(sel: Any, ckpt: str) -> int:
    """Bytes of ONE swap payload of this checkpoint (the host's handshake ``swap.payload_bytes`` must equal it): from the checkpoint alone,
    no card, no arena."""
    C = _codec()
    if sel.format == "gguf":
        G = _sibling("formhp_v100_gguf")
        return G.payload_table(G.GgufCheckpoint(ckpt), C).nbytes
    if sel.format == "int4":
        F = _forms()
        g = sel.geometry
        gs, zp = F.int4_group_size(ckpt)
        sdt = Int4ScaleProbe.dtype(ckpt)
        shapes = {}
        for p, (n, k) in (("gate", (g.inter, g.hidden)), ("up", (g.inter, g.hidden)), ("down", (g.hidden, g.inter))):
            c = 1 if gs < 0 else k // gs
            shapes[f"{p}_q"] = ((n, k // 2), torch.uint8)
            shapes[f"{p}_s"] = ((n, c), sdt)
            if zp:
                shapes[f"{p}_z"] = ((n, c), torch.uint8)
        return C.MarlinPayloadCodec(shapes).nbytes
    if sel.format in ("fp8", "mxfp4"):
        return TmCodec(sel, ckpt).nbytes
    if sel.format == "exl3":
        return Exl3Codec(sel, ckpt).nbytes
    raise V100IngestError(f"no raw payload layout for format {sel.format}")


class Int4ScaleProbe:
    @staticmethod
    def dtype(ckpt: str) -> torch.dtype:
        I4 = _sibling("formhp_v100_experts_int4")
        from safetensors import safe_open

        wm = I4.checkpoint_weight_map(ckpt)
        for c in I4.EXPERT_PREFIXES:
            for L in range(0, 8):
                pre = c.format(L=L, e=0) + "gate_proj."
                for nm in ("weight_scale", "scales"):
                    if pre + nm in wm:
                        with safe_open(os.path.join(ckpt, wm[pre + nm]), framework="pt") as f:
                            dt = f.get_slice(pre + nm).get_dtype()
                        return {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}[dt]
        return torch.float16


# ------------------------------------------------------------------------------------------------------------------------------------
class V100RawIngest:
    """LAND / COMMIT / release / PREPARE on a live ``V100ExpertsGguf`` / ``V100ExpertsInt4`` (``x``). One caller (the peer's swap thread or its
    round boundary) per instance."""

    _g2l_host: Optional[np.ndarray] = None
    #: ``(stretch of a table on the card, its rows)``: puts them there behind the caller (formhp_v100_copies.onto_card, set by the record's hook of a V100 with GGUF or EXL3 experts); None = a copy a layer, waited for
    onto_card: Optional[Callable[[torch.Tensor, np.ndarray], None]] = None

    def __init__(self, experts: Any, *, log: Optional[Callable[[str], None]] = print):
        self.x = x = experts
        self.log = log or (lambda s: None)
        self.dev = x.dev
        self.H, self.I, self.E = int(x.H), int(x.I), int(x.E)
        self.codec = make_codec(x.selection, x.ckpt)
        self.cap: Dict[int, int] = {}
        self.owner: Dict[int, np.ndarray] = {}
        self.state: Dict[int, np.ndarray] = {}
        self._fence: Dict[Tuple[int, int], Any] = {}
        g2l = x.g2l.cpu().numpy()
        self._g2l_host = np.array(g2l, np.int32)      # v100-1224 (:func:`stands`)
        for L in x.layers:
            cap = int(x.cap[L])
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
        self.stats = {"ingest": 0, "release": 0, "publish": 0, "export": 0, "ingest_ms": [], "check_fail": 0}
        self.log(f"[v100ingest] {x.dev}: raw {x.fmt} arena, capacity {sum(self.cap.values())} local slots over {len(x.layers)} layers, free "
                 f"{sum(int((s == FREE).sum()) for s in self.state.values())}, payload {self.codec.nbytes} B")

    def warm(self) -> float:
        """GGUF / int4: nothing to build (the payload IS the arena's blocks). FP8 / MXFP4: measure the inverse of prepare now, before serving."""
        t0 = time.perf_counter()
        if hasattr(self.x, "warm_export"):
            err = self.x.warm_export()
            self.log(f"[v100ingest] {self.dev}: export of {self.x.fmt} experts " + (f"UNAVAILABLE ({err}) -- a PREPARE of a V100 expert is NACKed by name"
                                                                                  if err else "ready (inverse of prepare measured)"))
        return time.perf_counter() - t0

    # ------------------------------------------------------------------------------------------------ bookkeeping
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
        own = np.where((self.state[L] == LANDED) | (self.state[L] == LIVE), self.owner[L], -1)
        used = np.nonzero(own >= 0)[0]
        self.x.experts[L] = own[:(int(used[-1]) + 1 if used.size else 0)].tolist()

    def _g2l_store(self, L: int, e: int, val: int, stream: Optional[Any]) -> None:
        li = self.x.li[L]
        if rows_at_once_on() and int(stands(self)[li, int(e)]) == int(val):
            return
        stands(self)[li, int(e)] = int(val)
        if self.dev.type == "cuda":
            with torch.cuda.stream(stream or torch.cuda.current_stream(self.dev)):
                self.x.g2l[li, int(e):int(e) + 1].fill_(int(val))
        else:
            self.x.g2l[li, int(e):int(e) + 1].fill_(int(val))

    def _stream(self, stream):
        return stream or (torch.cuda.current_stream(self.dev) if self.dev.type == "cuda" else None)

    # ------------------------------------------------------------------------------------------------ LAND
    def ingest_checkpoint(self, L: int, e: int, **kw) -> int:
        """Read expert ``e`` of layer ``L`` from the checkpoint and land it (the boot loader's own reader)."""
        x = self.x
        if x.fmt == "gguf":
            rows = x.ck.expert_rows(L, [int(e)])
            rec = {k: torch.from_numpy(v[0]) for k, v in rows.items()}
        elif x.fmt in ("fp8", "mxfp4"):
            rec = x.spec.load_experts(L, [int(e)])[int(e)]
        elif x.fmt == "exl3":
            rec = _exl3_lib().expert_record(x.ckpt, int(L), int(e), int(x.H), int(x.I))
        else:
            I4 = _sibling("formhp_v100_experts_int4")
            rec = I4.load_expert_projection(x.ckpt, x.conv, L, [int(e)], x.v2)[int(e)]
        return self._land(L, e, rec, **kw)

    @property
    def rows_are_records(self) -> bool:
        """v100-1225 (formhp_v100_bytes): a row of this card holds the checkpoint's bytes as they are."""
        return str(self.x.fmt) in ("exl3", "gguf")

    def checkpoint_row(self, L: int, e: int) -> Optional[Dict[str, torch.Tensor]]:
        """Expert ``e`` as his row holds him, from the checkpoint into host memory; None = a form whose rows are not the checkpoint's bytes."""
        x = self.x
        if str(x.fmt) == "gguf":
            rows = {k: torch.from_numpy(v[0]) for k, v in x.ck.expert_rows(int(L), [int(e)]).items()}
            return {"w13": torch.cat([rows["w1"], rows["w3"]]), "w2": rows["w2"]} if x.one else rows
        return dict(_exl3_lib().expert_record(x.ckpt, int(L), int(e), int(x.H), int(x.I))) if self.rows_are_records else None

    def ingest_payload(self, L: int, e: int, buf: torch.Tensor, **kw) -> int:
        """Land one swap payload (the bytes a mailbox DOWN slot holds): the fields are the arena's blocks."""
        try:
            rec = self.codec.record_from_payload(int(L), buf)
        except Exception as exc:  # noqa: BLE001 -- PayloadError and friends: a refusal by name, the slot stays free
            if isinstance(exc, V100IngestError):
                raise
            raise V100IngestError(f"layer {L} expert {e}: {exc}") from exc
        return self._land(L, e, rec, **kw)

    def land_from(self, L: int, e: int, put: Any, *, slot: int, stream: Optional[Any] = None) -> int:
        """nemochonk-422b-1223: LANDED like a payload, but ``put(fields of the slot)`` brings the bytes (another card's slot over BAR1) -- or brings none (the
        5090 wrote the slot already)."""
        return self._land(L, e, None, slot=slot, stream=stream, put=put)

    def _land(self, L: int, e: int, rec: Any, *, slot: Optional[int] = None, publish: bool = False, stream: Optional[Any] = None, put: Any = None) -> int:
        L, e = int(L), int(e)
        if L not in self.cap:
            raise V100IngestError(f"layer {L} is not on this card ({self.dev})")
        if not 0 <= e < self.E:
            raise V100IngestError(f"layer {L}: expert id {e} outside [0, {self.E})")
        if self.local_of(L, e) is not None:
            raise V100IngestError(f"layer {L} expert {e} is already in local slot {self.local_of(L, e)} of {self.dev}")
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
        self._claim(L, slot)   # v3 (S5b): memory follows the occupant -- the slot's granules are backed now (a refused backing = the slot stays free)
        _landed, st = False, None
        try:
            st = self._stream(stream)
            t0 = time.perf_counter()
            ctx = torch.cuda.stream(st) if (self.dev.type == "cuda" and st is not None) else _Null()
            with ctx:
                ev = self._fence.pop((L, slot), None)
                if ev is not None and st is not None:
                    st.wait_event(ev)  # rounds launched before the release that freed this slot are done reading it
                try:
                    flags = self.x.write_slot(L, slot, rec, where=f"layer {L} expert {e}") if put is None else put(self.x.read_slot(L, slot))
                    if hasattr(self.x, "after_land"):
                        self.x.after_land(L)
                    if flags is not None and hasattr(self.x, "flags_error"):
                        bad = self.x.flags_error(flags)   # the one host read of the load checks (prepare did more than permute?)
                        if bad:
                            raise V100IngestError(bad)
                except Exception as exc:  # noqa: BLE001
                    self.stats["check_fail"] += 1
                    raise V100IngestError(f"layer {L} expert {e} (local slot {slot}, {self.dev}): {exc} -- not landed, the slot stays free") from exc
            self.owner[L][slot] = e
            self.state[L][slot] = LANDED
            _landed = True
        finally:
            if not _landed:
                try:                     # (the fields that had begun: the slot is somebody else's behind this, or its memory goes)
                    _lanes().wait_through(st, f"layer {L} expert {e} into local slot {slot} of {self.dev}")
                except Exception:
                    self.state[L][slot] = LOST
                    raise
                self._unclaim(L, slot)   # not landed: the slot stays free AND uncommitted

        self._sync_experts_list(L)
        self.stats["ingest"] += 1
        self.stats["ingest_ms"].append((time.perf_counter() - t0) * 1e3)
        if publish:
            self.publish(L, e, stream=st)
        return slot

    # ------------------------------------------------------------------------------------------------ COMMIT / release
    def publish(self, L: int, e: int, *, stream: Optional[Any] = None) -> int:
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

    def _unclaim(self, L: int, slot: int, fence: Any = None) -> None:
        fn = getattr(self.x, "release_slot", None)
        if fn is not None:
            self._read_out(L, (slot,))
            if fence is not None:
                fence.synchronize()      # the rounds launched before the release are done reading the slot before its memory goes
            fn(int(L), int(slot))

    def _unclaim_many(self, L: int, slots: Sequence[int], fence: Any = None) -> None:
        fn = getattr(self.x, "release_slots", None)
        if fn is not None:
            self._read_out(L, slots)
            if fence is not None and not hasattr(fence, "synchronize"):
                fence = None
            fn(int(L), [int(s) for s in slots], fence)   # ONE grouped decommit per run of granules, waited for by the event of THIS release

    def reading(self, L: int, slot: int, ev: Any) -> None:
        """As ``V100Ingest.reading``: a copy OUT of the slot is under way on another stream than the rounds' (its expert goes into the host's RAM or to another card: formhp_bufswap_peer). The event a release records on
        the rounds' stream says nothing of it: the slot's memory does not go before ``ev``."""
        if ev is not None:
            self._reads = {k: e for k, e in self.__dict__.get("_reads", {}).items() if not e.query()}
            self._reads[(int(L), int(slot))] = ev

    def _read_out(self, L: int, slots: Sequence[int]) -> None:
        """Comes back when nobody copies out of these slots any more. (Whoever lived there has left by then, so nobody begins to; a neighbour who shares a page with one of them keeps it.)"""
        reads = self.__dict__.get("_reads") or {}
        for s in slots:
            ev = reads.pop((int(L), int(s)), None)
            if ev is not None:
                ev.synchronize()

    def release_many(self, L: int, es: Sequence[int], *, stream: Optional[Any] = None, ev: Any = None) -> List[int]:
        """Give up many experts of layer ``L`` at once (the Hauptverteiler's victim RUN): ``g2l = -1`` for each, ONE event on ``stream`` behind them all, the slots FREE, and the
        arena's granules back to the driver in one grouped decommit per run (waited for by that event, no device-wide synchronize). All-or-nothing on the checks. -> the freed slots.
        ``ev`` = the caller's event, recorded when no round asked for them any more (:meth:`release_all`)."""
        es = [int(e) for e in es]
        ls = []
        for e in es:
            l = self.local_of(L, e)
            if l is None:
                raise V100IngestError(f"layer {L} expert {e}: not held on {self.dev}, nothing to release")
            ls.append(int(l))
        if len(set(ls)) != len(ls):
            raise V100IngestError(f"layer {L}: the experts {es[:4]}... name a slot twice")
        st = self._stream(stream)
        _t_rel = time.perf_counter()          # (347) an instrument: where a release run's time goes
        for e in es:
            self._g2l_store(L, e, -1, st)
        _t_g2l = time.perf_counter()
        if ev is None and self.dev.type == "cuda" and st is not None:
            ev = torch.cuda.Event()
            ev.record(st)
        for e, l in zip(es, ls):
            if ev is not None:
                self._fence[(L, l)] = ev
            self.owner[L][l] = -1
            self.state[L][l] = FREE
        self._unclaim_many(L, ls, ev)
        self._sync_experts_list(L)
        self.stats["release"] += len(es)
        _t_end = time.perf_counter()
        self.stats["release_g2l_ms"] = float(self.stats.get("release_g2l_ms", 0.0)) + (_t_g2l - _t_rel) * 1e3
        self.stats["release_unclaim_ms"] = float(self.stats.get("release_unclaim_ms", 0.0)) + (_t_end - _t_g2l) * 1e3
        return ls

    def release_all(self, who: Sequence[Tuple[int, int]], *, stream: Optional[Any] = None) -> None:
        """:meth:`release_many` for the experts (layer, expert) a table record sends away: of many layers, one event behind them all."""
        st, ev, by = self._stream(stream), None, {}
        for L, e in who:
            by.setdefault(int(L), []).append(int(e))
        if by and self.dev.type == "cuda" and st is not None:
            ev = torch.cuda.Event()
            ev.record(st)
        for L, es in by.items():
            self.release_many(L, es, stream=st, ev=ev)

    def release(self, L: int, e: int, *, stream: Optional[Any] = None) -> int:
        l = self.local_of(L, e)
        if l is None:
            raise V100IngestError(f"layer {L} expert {e}: not held on {self.dev}, nothing to release")
        st = self._stream(stream)
        self._g2l_store(L, e, -1, st)
        ev = None
        if self.dev.type == "cuda" and st is not None:
            ev = torch.cuda.Event()
            ev.record(st)
            self._fence[(L, l)] = ev
        self.owner[L][l] = -1
        self.state[L][l] = FREE
        self._unclaim(L, l, ev)
        self._sync_experts_list(L)
        self.stats["release"] += 1
        return l

    def sync_g2l(self, layers: Sequence[int], tier_of: np.ndarray, tier: int, *, stream: Optional[Any] = None) -> None:
        """nemochonk-1220 (v9b): the COMMIT's g2l sync (``formhp_onecat_tier.OneCatCommitHooks.post_cells``, after EVERY COMMIT record a member applies) --
        ``V100Ingest.sync_g2l``'s semantics over this slot table: an expert is routed here iff it is held (LANDED / LIVE) AND the tier map gives it this card's
        tier (LIVE, its g2l = its slot); a held expert the map gave another tier is LANDED (unpublished -- the hook then releases its slot). v9 made the raw
        members swap and gave them these hooks without this method: the first COMMIT record of the boot would have raised AttributeError on TP3 / TP4 (none
        came in candidate ce6d617135: no switch, no job).
        v100-1224: all layers in one step, and only the rows that changed (``formhp_arena_1cat.V100Ingest.sync_g2l``)."""
        st = self._stream(stream)
        ctx = torch.cuda.stream(st) if (self.dev.type == "cuda" and st is not None) else _Null()
        with ctx:
            if not rows_at_once_on():
                return self._sync_g2l_each(layers, tier_of, tier)
            ls = [int(L) for L in layers if int(L) in self.owner]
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
            self.x.g2l[self.x.li[L]].copy_(row.to(self.dev))
            stands(self)[self.x.li[L]] = row.numpy()

    # ------------------------------------------------------------------------------------------------ export
    def export_payload(self, L: int, e: int, out: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Held expert ``e`` as swap payload bytes (a byte copy of the arena's blocks, ``out`` reused when given)."""
        l = self.local_of(L, e)
        if l is None:
            raise V100IngestError(f"layer {L} expert {e}: not held on {self.dev}, nothing to export")
        self.stats["export"] += 1
        try:
            rec = self.x.read_record(L, l) if hasattr(self.x, "read_record") else self.x.read_slot(L, l)
            return self.codec.payload_from_record(int(L), rec, out)
        except V100IngestError:
            raise
        except Exception as exc:  # noqa: BLE001 -- e.g. export unavailable for this format: a named refusal (the peer NACKs the PREPARE)
            raise V100IngestError(f"layer {L} expert {e}: {exc}") from exc

    def selftest(self, buf_down: Optional[torch.Tensor] = None, buf_up: Optional[torch.Tensor] = None, stream: Optional[Any] = None) -> dict:
        """A dry LAND + PREPARE before serving: export a held expert, land the bytes under a free id in a free slot, export again (byte-equal),
        release it. Loads every kernel of the swap path (CUDA lazy loading) and proves the transport on this card."""
        t0 = time.perf_counter()
        if hasattr(self.x, "can_export") and not self.x.can_export:
            rep = {"skipped": f"export unavailable: {self.x.export_error}"}
            self.log(f"[v100ingest] {self.dev}: swap selftest SKIPPED ({rep['skipped']})")
            return rep
        L = next((L for L in self.x.layers if self.free_slots(L) and self.holds(L)), None)
        in_place = L is None
        if in_place:
            L = next((L for L in self.x.layers if self.holds(L)), None)
        if L is None:
            return {"skipped": "no held expert"}
        e0 = self.holds(L)[0]
        l0 = self.local_of(L, e0)
        was = int(self.state[L][l0])
        st = self._stream(stream)
        ctx = torch.cuda.stream(st) if (self.dev.type == "cuda" and st is not None) else _Null()
        with ctx:
            p0 = self.export_payload(L, e0, out=buf_up).clone()
            down = p0 if buf_down is None else buf_down
            if buf_down is not None:
                down.copy_(p0)
            if in_place:
                self.release(L, e0, stream=st)
                l = self._land_payload_at(L, e0, down, l0, publish=(was == LIVE), stream=st)
                f = e0
            else:
                f = next(e for e in range(self.E) if self.local_of(L, e) is None)
                l = self.ingest_payload(L, f, down, stream=st)
            p1 = self.export_payload(L, f)
            same = bool(torch.equal(p0[:p1.numel()], p1[:p0.numel()]))
            if not in_place:
                self.release(L, f, stream=st)
            if self.dev.type == "cuda":
                torch.cuda.synchronize(self.dev)
        if not same:
            raise V100IngestError(f"selftest: layer {L} expert {e0} exported, landed as {f} (local slot {l}) and exported again: the payload bytes differ")
        self.stats["ingest"] -= 1
        self.stats["release"] -= 1 + int(in_place)
        self.stats["publish"] -= int(in_place and was == LIVE)
        self.stats["ingest_ms"].clear()
        rep = dict(layer=L, expert=e0, as_id=f, slot=l, in_place=in_place, s=round(time.perf_counter() - t0, 3))
        self.log(f"[v100ingest] {self.dev}: swap selftest PASS {rep} (payload round trip byte-equal; every swap kernel loaded)")
        return rep

    def _land_payload_at(self, L: int, e: int, buf: torch.Tensor, slot: int, publish: bool, stream: Optional[Any]) -> int:
        return self._land(L, e, self.codec.record_from_payload(int(L), buf), slot=slot, publish=publish, stream=stream)


class _Null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False
