"""formhp-pf2b-runner-1108 REAL_RUNNER F6: the HOST side of the V100 stage's dense weights -- fp16 in the V100 seat's ``weight_table`` layout,
streamed through the V100's BULK LANE (F9 / A7).

ONE SOURCE for the transformations (part D wrote and CPU-checked them in devtools/pf2b_realstage5_1109.py; that script imports this module now):
  table name -> (candidate attribute paths on the DECODER LAYER module, transform)
    as_is    the runtime weight (flliper splits in_proj_qkvz rows as [q|k|v|z], in_proj_ba as [b|a]; RMSNormGated multiplies by the stored weight)
    reshape  the same bytes in the table's shape (conv1d (C, 1, K) -> (C, K))
    gemma    GemmaRMSNorm stores w and applies (1 + w): the table carries 1 + w
    qgate    qkv_proj rows [per head: q hd | gate hd] x hq | k | v  ->  [q all | gate all | k | v]
    hc_down  [input_mix_weight_down (lowrank) | block_inject_weight (hc_count) | zero rows (hc_pad)]
A runtime weight that is not bf16 / fp16 / fp32 (a quantized HC mixer) is NAMED in ``missing`` (no dequantization guessed).

LAYOUT (= formhp_pf2b_compute_1cat.StageSpec.bulk_plan, weights part): layers l0 .. l1-1, per layer the table entries in order, each at a 256-B
aligned offset, raw little-endian bytes of the table dtype (fp16; gdn.A_log fp32), row-major. The table: the V100 seat's module when its file is
reachable (``FLLIPER_FORMHP_PF2B_V100_STAGE_PY`` by path, else the shared compute part formhp_pf2b_compute_1cat, the normal import), else
the runner proposal below (= that table at cc9b00d5c); ``table_source`` says which.

NO HOST BOUNCE, BOUNDED TRANSIENT: an entry is produced ROW RANGE by row range on the 5090 (``Entry.rows(r0, r1)`` -> fp16 rows on the source
device), and ``ChunkPacker`` fills BULK_CHUNK (16 MiB) staging pieces straight from those ranges -- the host's transient is two chunk buffers
(``STAGING_BYTES``), never a whole 84-MB matrix twice.

BULK LANE (the V100 side: the V100 seat's bulk landing): chunk c -> slot k = c % 2, use u = c // 2 + 1. HOST:
  WAIT its OWN bulk credit word k >= u - 1 (the V100 writes u there once it verified the slot) -> frame the chunk into the V100's slot k
  (Fix A tiles, round ``formhp_pf2b_frame.frame_round(episode, c)`` -- H2: bound to the episode --, salt BULK_SALT) + read-back fence on the
  same stream -> WRITE the lane's arrive word k = u. Everything is queued on one stream; nothing on the host waits (CUDA build).
"""

from __future__ import annotations

import dataclasses
import importlib
import importlib.util
import logging
import os
import sys
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import torch

logger = logging.getLogger(__name__)

MARK = "FORMHP-PF2B-V100W"
WEIGHT_ALIGN = 256
from flliper.srt.formhp_pf2b_compute_1cat import BULK_CHUNK, BULK_SALT  # noqa: E402,F401 -- the bulk lane's piece and its frame salt frame_salt(0, 0xB0): the compute part's one definition (einecode S2)

STAGING_BYTES = 2 * BULK_CHUNK
FLOAT_OK = ("bfloat16", "float16", "float32")
G_PROPOSAL = dict(hidden=2560, hq=24, hkv=2, head_dim=256, attn_qkv_out=13312, attn_o_in=6144, idx_heads=4, idx_dim=128, idx_qk_out=640,
                  gdn_hk=16, gdn_hv=48, gdn_dk=128, gdn_dv=128, gdn_qkvz=16384, gdn_qkv=10240, gdn_z=6144, gdn_ba=96, gdn_out_in=6144, conv_w=4,
                  shared_inter=640, router_out=512, hc_count=4, hc_dim=10240, hc_lowrank=320, hc_pad=12)

WEIGHT_MAP = {
    "gdn.qkvz": (("linear_attn.in_proj_qkvz.weight",), "as_is"),
    "gdn.ba": (("linear_attn.in_proj_ba.weight",), "as_is"),
    "gdn.conv": (("linear_attn.conv1d.weight",), "reshape"),
    "gdn.A_log": (("linear_attn.A_log",), "as_is"),
    "gdn.dt_bias": (("linear_attn.dt_bias",), "as_is"),
    "gdn.norm": (("linear_attn.norm.weight",), "as_is"),
    "gdn.out": (("linear_attn.out_proj.weight",), "as_is"),
    # pf2b-prefill-1111 (hardening on b63b7fa362): the QSA projections sit DIRECTLY on the decoder layer in the Qwen3.5/Qwen4Exp family
    # (Qwen3_5AttentionDecoderLayer, models/qwen3_5.py:1382-1445) AND in Qwen3HybridAttentionDecoderLayer (models/qwen3_next.py:653); the
    # self_attn.* candidates are the checkpoint-style naming, kept as the first candidates for wrapped trees. _entry_rows takes the first
    # path that resolves. Boot int9 065038: every V100 QSA segment refused because only the wrapped paths were listed -- v100a [41,48)
    # reported "8 weight(s) not writable fp16" (two QSA layers x four entries), v100b with one QSA layer 4 (episodes 16/20/33/39,
    # FORMHP-PF2B-V100W MISSING lines).
    "qsa.qkv": (("self_attn.qkv_proj.weight", "qkv_proj.weight"), "qgate"),
    "qsa.q_norm": (("self_attn.q_norm.weight", "q_norm.weight"), "gemma"),
    "qsa.k_norm": (("self_attn.k_norm.weight", "k_norm.weight"), "gemma"),
    "qsa.idx": (("indexer.index_qk_proj.weight", "self_attn.indexer.index_qk_proj.weight"), "as_is"),
    "qsa.o": (("self_attn.o_proj.weight", "o_proj.weight"), "as_is"),
    # R3-3 (V100 seat, round 3): the indexer's q / k norms (GemmaRMSNorm, qsa_indexer.py:86/89) -- effective weight 1 + w, fp16
    "qsa.idx_q_norm": (("indexer.q_layernorm.weight", "self_attn.indexer.q_layernorm.weight"), "gemma"),
    "qsa.idx_k_norm": (("indexer.k_layernorm.weight", "self_attn.indexer.k_layernorm.weight"), "gemma"),
    "hc_attn.down": (("attn_hyper_connection.input_mix_weight_down.weight", "attn_hyper_connection.block_inject_weight.weight"), "hc_down"),
    "hc_attn.up": (("attn_hyper_connection.input_mix_weight_up.weight",), "as_is"),
    "hc_attn.norm": (("attn_hyper_connection.hc_norm.weight",), "gemma"),
    "hc_mlp.down": (("mlp_hyper_connection.input_mix_weight_down.weight", "mlp_hyper_connection.block_inject_weight.weight"), "hc_down"),
    "hc_mlp.up": (("mlp_hyper_connection.input_mix_weight_up.weight",), "as_is"),
    "hc_mlp.norm": (("mlp_hyper_connection.hc_norm.weight",), "gemma"),
    "router": (("mlp.gate.weight",), "as_is"),
    "shared.gate_up": (("mlp.shared_expert.gate_up_proj.weight",), "as_is"),
    "shared.down": (("mlp.shared_expert.down_proj.weight",), "as_is"),
    "shared.expert_gate": (("mlp.shared_expert_gate.weight",), "as_is"),
}
_DT = {"float16": torch.float16, "float32": torch.float32, "bfloat16": torch.bfloat16}


def weight_table_proposal(kind: str, g: Mapping[str, int] = G_PROPOSAL) -> List[Tuple[str, Tuple[int, ...], str]]:
    down = g["hc_lowrank"] + g["hc_count"] + g["hc_pad"]
    f16, f32 = "float16", "float32"
    common = [("hc_attn.down", (down, g["hc_dim"]), f16), ("hc_attn.up", (g["hc_dim"], g["hc_lowrank"]), f16), ("hc_attn.norm", (g["hc_dim"],), f16),
              ("hc_mlp.down", (down, g["hc_dim"]), f16), ("hc_mlp.up", (g["hc_dim"], g["hc_lowrank"]), f16), ("hc_mlp.norm", (g["hc_dim"],), f16),
              ("router", (g["router_out"], g["hidden"]), f16), ("shared.gate_up", (2 * g["shared_inter"], g["hidden"]), f16),
              ("shared.down", (g["hidden"], g["shared_inter"]), f16), ("shared.expert_gate", (1, g["hidden"]), f16)]
    if kind == "gdn":
        return [("gdn.qkvz", (g["gdn_qkvz"], g["hidden"]), f16), ("gdn.ba", (g["gdn_ba"], g["hidden"]), f16),
                ("gdn.conv", (g["gdn_qkv"], g["conv_w"]), f16), ("gdn.A_log", (g["gdn_hv"],), f32), ("gdn.dt_bias", (g["gdn_hv"],), f16),
                ("gdn.norm", (g["gdn_dv"],), f16), ("gdn.out", (g["hidden"], g["gdn_out_in"]), f16)] + common
    if kind == "qsa":
        return [("qsa.qkv", (g["attn_qkv_out"], g["hidden"]), f16), ("qsa.q_norm", (g["head_dim"],), f16), ("qsa.k_norm", (g["head_dim"],), f16),
                ("qsa.idx", (g["idx_qk_out"], g["hidden"]), f16), ("qsa.idx_q_norm", (g["idx_dim"],), f16),
                ("qsa.idx_k_norm", (g["idx_dim"],), f16), ("qsa.o", (g["hidden"], g["attn_o_in"]), f16)] + common
    raise ValueError(f"layer kind {kind!r}")


def load_table(path: Optional[str] = None) -> Tuple[Callable[[str], List[Tuple[str, Tuple[int, ...], str]]], str]:
    """(weight_table(kind) -> [(name, shape, dtype str)], source): the shared compute part (formhp_pf2b_compute_1cat), the NORMAL import -- ONE module object
    per process (einecode S2: was a second instance loaded by file path); an explicit file (``path`` / FLLIPER_FORMHP_PF2B_V100_STAGE_PY, a test's or a
    tool's own table) is loaded by path under a private name; else the proposal."""
    cands = [path, os.environ.get("FLLIPER_FORMHP_PF2B_V100_STAGE_PY"), None]
    for p in cands[:2] + [""]:
        if p and not os.path.isfile(p):
            continue
        try:
            if p:
                name = "pf2b_v100_stage_table"
                spec = importlib.util.spec_from_file_location(name, p)
                m = importlib.util.module_from_spec(spec)
                sys.modules[name] = m
                spec.loader.exec_module(m)
            else:
                m = importlib.import_module("flliper.srt.formhp_pf2b_compute_1cat")
                p = m.__file__

            def wt(kind, m=m):
                return [(n, tuple(int(x) for x in sh), str(dt).replace("torch.", "")) for n, sh, dt in m.weight_table(kind, m.G)]
            wt("gdn")
            return wt, f"v100-seat:{p}"
        except Exception as exc:  # noqa: BLE001 -- named, the proposal stands
            logger.warning("%s weight table %s not loadable (%s: %s) -> runner proposal", MARK, p, type(exc).__name__, str(exc)[:120])
    return weight_table_proposal, "runner-proposal"


def layer_kind(layer: Any) -> str:
    return "gdn" if getattr(layer, "DENSE_KIND", "") == "gdn" or hasattr(layer, "linear_attn") else "qsa"


def _get(mod: Any, path: str) -> Any:
    for part in path.split("."):
        mod = getattr(mod, part, None)
        if mod is None:
            return None
    return mod


def _prod(shape: Sequence[int]) -> int:
    n = 1
    for s in shape:
        n *= int(s)
    return n


@dataclasses.dataclass
class Entry:
    key: str                     # "<layer>/<table name>"
    offset: int                  # in the bulk payload
    shape: Tuple[int, ...]
    dtype: str
    paths: List[str]
    transform: str
    rows: Callable[[int, int], torch.Tensor]   # rows [r0, r1) of the table form, in the table dtype, on the source device

    @property
    def n_rows(self) -> int:
        return int(self.shape[0]) if self.shape else 1

    @property
    def row_bytes(self) -> int:
        return _prod(self.shape[1:]) * torch.tensor([], dtype=_DT[self.dtype]).element_size()

    @property
    def nbytes(self) -> int:
        return self.n_rows * self.row_bytes


def _need_geometry(name: str, hq: Optional[int], hd: Optional[int], hkv: Optional[int]) -> None:
    """Hardening on b63b7fa362: the entries whose rows depend on the head geometry demand it READABLE -- no silent 24/256 fallback.
    The indexer entries (as_is / gemma on their own shapes) need none. Raises ValueError (the caller names it in ``missing``)."""
    need = {"qsa.qkv": ("num_heads", "head_dim", "num_kv_heads"), "qsa.o": ("num_heads", "head_dim"),
            "qsa.q_norm": ("head_dim",), "qsa.k_norm": ("head_dim",)}.get(name)
    if not need:
        return
    have = {"num_heads": hq, "head_dim": hd, "num_kv_heads": hkv}
    lack = [k for k in need if not have[k]]
    if lack:
        raise ValueError(f"head geometry not readable on the layer ({', '.join(f'{k}={have[k]}' for k in need)}); no silent default")


def _entry_rows(layer: Any, name: str, shape: Tuple[int, ...], dt: str, hq: int, hd: int, hkv: int) -> Tuple[Callable[[int, int], torch.Tensor], List[str], str]:
    paths, tf = WEIGHT_MAP[name]
    out_dt = _DT[dt]
    if tf == "hc_down":
        dn, inj = _get(layer, paths[0]), _get(layer, paths[1])
        if dn is None or inj is None:
            raise ValueError(f"missing {paths}")
        parts = [dn, inj]
    else:
        t = next((x for x in (_get(layer, p) for p in paths) if x is not None), None)
        if t is None:
            raise ValueError(f"missing {paths}")
        parts = [t]
    for t in parts:
        d = str(t.dtype).replace("torch.", "")
        if d not in FLOAT_OK:
            raise ValueError(f"{paths}: runtime dtype {d} (quantized; no dequantization guessed -- named)")
    parts = [t.detach() for t in parts]
    R = int(shape[0]) if shape else 1
    cols = _prod(shape[1:])
    if tf == "hc_down":
        a, b = parts[0].reshape(parts[0].shape[0], -1), parts[1].reshape(parts[1].shape[0], -1)
        if a.shape[0] + b.shape[0] > R or a.shape[1] != cols or b.shape[1] != cols:
            raise ValueError(f"hc_down rows {a.shape[0]}+{b.shape[0]} / cols {a.shape[1]} do not fit {shape}")
        na, nb = a.shape[0], b.shape[0]

        def rows(r0: int, r1: int) -> torch.Tensor:
            out = torch.zeros(r1 - r0, cols, dtype=out_dt, device=a.device)
            for src, s0 in ((a, 0), (b, na)):
                lo, hi = max(r0, s0), min(r1, s0 + src.shape[0])
                if lo < hi:
                    out[lo - r0: hi - r0] = src[lo - s0: hi - s0].to(out_dt)
            return out
        return rows, list(paths), tf
    t = parts[0]
    # Hardening on b63b7fa362: the runtime shape must EQUAL the table's (a numel match alone let a transposed / mis-sharded tensor
    # through); only the reshape transform (conv1d (C, 1, K) -> (C, K)) legitimately differs in shape.
    if tf == "reshape":
        if t.numel() != _prod(shape):
            raise ValueError(f"{paths}: {tuple(t.shape)} does not fit the table's {shape}")
    elif tuple(t.shape) != tuple(shape):
        raise ValueError(f"{paths}: runtime shape {tuple(t.shape)} != the table's {shape}")
    flat = t.reshape(R, cols) if shape and len(shape) > 1 else t.reshape(1, -1) if not shape else t.reshape(R, 1)
    if tf == "qgate":
        q = hq * hd
        want = 2 * q + 2 * hkv * hd
        if R != want:
            raise ValueError(f"{paths}: {R} rows != 2*hq*hd + 2*hkv*hd = {want} (hq={hq}, hd={hd}, hkv={hkv})")

        def rows(r0: int, r1: int) -> torch.Tensor:
            i = torch.arange(r0, r1, device=flat.device)
            src = torch.where(i < q, (i // hd) * 2 * hd + i % hd,
                              torch.where(i < 2 * q, ((i - q) // hd) * 2 * hd + hd + (i - q) % hd, i))
            return flat.index_select(0, src).to(out_dt)
        return rows, list(paths), tf
    if tf == "gemma":
        return (lambda r0, r1: (1.0 + flat[r0:r1].float()).to(out_dt)), list(paths), tf
    return (lambda r0, r1: flat[r0:r1].to(out_dt)), list(paths), tf


def layer_entries(layers: Sequence[Any], l0: int, table: Callable[[str], List[Tuple[str, Tuple[int, ...], str]]], *,
                  offset0: int = 0) -> Tuple[List[Entry], List[str], List[str], int, List[str]]:
    """The weights part of the bulk payload of the V100 segment [l0, l0 + len(layers)): (entries, kinds, missing, end offset, host params of
    those layers the table does not cover). ``layers`` = the 5090's decoder-layer modules (lm.layers[l0:l1])."""
    entries: List[Entry] = []
    missing: List[str] = []
    used = set()
    kinds = []
    off = int(offset0)
    for i, layer in enumerate(layers):
        l = int(l0) + i
        kind = layer_kind(layer)
        kinds.append(kind)
        sa = getattr(layer, "self_attn", None)
        # pf2b-prefill-1111 (hardening on b63b7fa362): the head geometry sits on the layer itself in the Qwen3.5/Qwen4Exp family
        # (models/qwen3_5.py); the wrapper is the fallback. NO silent defaults: an entry that needs a geometry it cannot read is a NAMED
        # missing (a wrong hq silently mis-shards the qgate rows). hkv comes from num_kv_heads, never attn_num_kv_heads (that is 1 on the draft).
        hq = getattr(layer, "num_heads", None) or getattr(sa, "num_heads", None)
        hd = getattr(layer, "head_dim", None) or getattr(sa, "head_dim", None)
        hkv = getattr(layer, "num_kv_heads", None) or getattr(sa, "num_kv_heads", None)
        hq, hd, hkv = (int(x) if x else None for x in (hq, hd, hkv))
        for name, shape, dt in table(kind):
            off = -(-off // WEIGHT_ALIGN) * WEIGHT_ALIGN
            e_bytes = _prod(shape) * torch.tensor([], dtype=_DT[dt]).element_size()
            try:
                _need_geometry(name, hq, hd, hkv)
                if name == "qsa.o" and len(shape) > 1 and int(shape[1]) != hq * hd:
                    raise ValueError(f"qsa.o cols {shape[1]} != num_heads*head_dim {hq * hd} (hq={hq}, hd={hd})")
                if name in ("qsa.q_norm", "qsa.k_norm") and shape and int(shape[0]) != hd:
                    raise ValueError(f"{name} length {shape[0]} != head_dim {hd}")
                fn, paths, tf = _entry_rows(layer, name, tuple(shape), dt, hq, hd, hkv)
            except (ValueError, KeyError) as exc:
                missing.append(f"{l}/{name}: {exc}")
                off += e_bytes                 # the slot stays (zeros): the layout is the V100's, not this writer's
                continue
            used.update(paths)
            entries.append(Entry(f"{l}/{name}", off, tuple(int(x) for x in shape), dt, paths, tf, fn))
            off += e_bytes
    unused = []
    for i, layer in enumerate(layers):
        for n, p in layer.named_parameters():
            if ".experts." in f".{n}" or n.startswith("experts."):
                continue
            if n not in used:
                unused.append(f"{int(l0) + i}/{n} {tuple(p.shape)} {str(p.dtype).replace('torch.', '')}")
    return entries, kinds, missing, off, unused


def full_tensor(e: Entry) -> torch.Tensor:
    """The whole entry in table form (tests / the relay file of realstage5)."""
    return e.rows(0, e.n_rows).reshape(e.shape)


class ChunkPacker:
    """The bulk payload as BULK_CHUNK pieces, filled in place from the entries' row ranges (zeros in the alignment gaps and after the
    last entry up to ``payload_bytes``). ``chunk(c, out)`` writes piece c into ``out`` (uint8, >= its size) and returns its size."""

    def __init__(self, entries: Sequence[Entry], payload_bytes: int, chunk: int = BULK_CHUNK):
        self.entries = sorted(entries, key=lambda e: e.offset)
        self.payload_bytes, self.chunk_bytes = int(payload_bytes), int(chunk)
        end = max((e.offset + e.nbytes for e in self.entries), default=0)
        if end > self.payload_bytes:
            raise ValueError(f"{MARK}: entries end at {end} B beyond the payload {self.payload_bytes} B")

    @property
    def n_chunks(self) -> int:
        return -(-self.payload_bytes // self.chunk_bytes)

    def chunk(self, c: int, out: torch.Tensor) -> int:
        a = int(c) * self.chunk_bytes
        b = min(a + self.chunk_bytes, self.payload_bytes)
        n = b - a
        out[:n].zero_()
        for e in self.entries:
            lo, hi = max(a, e.offset), min(b, e.offset + e.nbytes)
            if lo >= hi:
                continue
            rb = e.row_bytes
            r0, r1 = (lo - e.offset) // rb, -(-(hi - e.offset) // rb)
            blob = e.rows(r0, r1).contiguous().view(torch.uint8).reshape(-1)
            s = lo - (e.offset + r0 * rb)
            out[lo - a: hi - a].copy_(blob[s: s + (hi - lo)].to(out.device), non_blocking=True)
        return n


WAIT_MODE_ENV = "FLLIPER_FORMHP_PF2B_V100W_WAIT_MODE"


def credit_wait_mode() -> str:
    """formhp-pf2b-v100w-1125 (196): how a weight chunk waits for the V100's credit -- ``kernel`` (default): the spin kernel, which gives up
    after the sender's ``timeout_s`` and sees a word written by ANY write; ``memop`` / ``auto``: the driver's stream wait (no deadline).

    Z1C92 and Z1C94 (the cards took no chunk, (195)): ``refuse`` released the four credit words ((163): an H2D write of
    this host on its release stream) -- "V100W streams 0.2 s after the release: weight stream queued work pending", and the scheduler thread
    then stood for minutes in the END's tier-table read (cuMemcpyDtoHAsync, py-spy --native), the request never answered. The waits were the
    driver's (``auto``): they carry no deadline -- (163) had assumed "each chunk's credit wait has a 60-s deadline of its own" -- and CUDA's
    own warning on cuStreamWaitValue32 applies to a word the SAME context must write to free it ("synchronization ordering established
    through this API is not visible to CUDA ... may deadlock"). In the good case the credit comes from the V100's process over BAR1; the
    release is this context's own write. The kernel wait has neither property: bounded, and freed by the host's own write."""
    v = str(os.environ.get(WAIT_MODE_ENV, "kernel") or "kernel").strip().lower()
    return v if v in ("auto", "memop", "kernel") else "kernel"


class BulkSender:
    """The host's side of one V100's bulk lane. ``lane`` = the V100 window as this process maps it, from the lane base
    ([arrive x 2 | consumed x 2 | 2 framed slots], slots at +64, ``slot_bytes`` apart); ``credit`` = THIS host's own window holding the two
    credit words the V100 writes (at ``credit_off`` + 4 k)."""

    def __init__(self, lane: torch.Tensor, slot_bytes: int, credit: torch.Tensor, credit_off: int, *, episode: int, salt: int = BULK_SALT,
                 stream: Any = None, timeout_s: float = 60.0, stats: Any = None):
        self.lane, self.slot_bytes, self.credit, self.credit_off = lane, int(slot_bytes), credit, int(credit_off)
        self.episode, self.salt, self.stream, self.timeout_s, self.stats = int(episode), int(salt), stream, float(timeout_s), stats
        self.status = torch.zeros(2, dtype=torch.int32)
        self._fence = torch.zeros(1, dtype=torch.int32, device=lane.device)
        self.sent = 0
        #: formhp-pf2b-bulkrelease-1124 (163): the credit waits this sender queued -- {word address: (Word, highest value waited for)} -- so
        #: :meth:`release` can free the host's stream behind a V100 that will not take the chunks (the episode is refused / aborted)
        self._waits: dict = {}
        self.wait_mode = "-"            # (196) the mode the credit waits ran in (the stream ops' answer)

    def release(self) -> int:
        """(163) Write every queued credit wait's word from the host (the device's dedicated release stream, never waited for) -- as
        FlagHandoffSender.release does for the hand links. -> words written.

        Z1C69: the host queued 28 + 10 weight chunks behind the ARM's ack, the cards did not take them (they landed only in their
        first pass, (162)); each chunk's credit wait has a 60-s deadline of its own. The placement's deadline refused the episode after 30 s,
        and ``refuse`` -> ``_send_end`` -> ``tier_map_digest`` read the tier tables (``.cpu()``) behind that stream: the scheduler thread stood
        there for more than five minutes (py-spy), the request never answered."""
        from flliper.srt import formhp_devorder as DO
        from flliper.srt.layers.moe import formhp_pfcpp as _pf

        waits, self._waits = self._waits, {}
        n = 0
        for _addr, (cw, v) in waits.items():
            st = DO.release_stream(cw.view.device) if cw.view.is_cuda else None
            _pf.release_u32(cw.view, int(v), stream=st, wait=False)
            n += 1
        return n

    def state(self) -> str:
        """(194) What this sender stands at, without a device read: chunks queued, the wait kernel's status words (1 = a credit wait gave up),
        the credit waits still on record, where the lane and the credit words live."""
        try:
            st = [int(x) for x in self.status.tolist()]
        except Exception:  # noqa: BLE001
            st = ["?"]
        return (f"queued={self.sent} wait_status={st} credit_waits_on_record={len(self._waits)} lane={'device' if self.lane.is_cuda else 'host'}"
                f"[{int(self.lane.numel())} B] credit={'device' if self.credit.is_cuda else 'host'}@{self.credit_off} "
                f"stream={'own' if self.stream is not None else 'caller'} wait_mode={self.wait_mode} timeout_s={self.timeout_s:.0f}")

    def send(self, c: int, payload: torch.Tensor) -> None:
        from flliper.srt import formhp_devorder as DO
        from flliper.srt import formhp_pf2b_frame as FR
        from flliper.srt.formhp_pf2b_link import _Null, _caller_stream, _kind
        from flliper.srt.layers.moe import formhp_pfcpp as _pf

        k, u = int(c) % 2, int(c) // 2 + 1
        # formhp-pf2b-streamorder-1122: no own stream = the CALLER's current stream for the wait and the arrive word too (a NULL handle is CUDA's legacy
        # default stream, not the stream the payload copy below runs on)
        stream = self.stream if self.stream is not None else _caller_stream(self.lane)
        sid = stream.cuda_stream if stream is not None else None
        if u > 1:
            cw = DO.Word.of(self.credit, self.credit_off + 4 * k)
            old = self._waits.get(cw.addr)
            self._waits[cw.addr] = (cw, max(int(u - 1), int(old[1]) if old else 0))        # (163) for release()
            mode = credit_wait_mode()
            got = _pf.stream_wait_u32(cw.addr, u - 1, sid, device=cw.device, kind=_kind(self.credit), timeout_s=self.timeout_s,
                                      status_addr=self.status.data_ptr(), mode=mode)
            if got is None and mode != "auto":
                # (196b) the kernel wait is the bounded form, not a condition of the transfer: where the stream ops refuse it the driver's
                # wait runs as before, and the state line names it (wait_mode=memop)
                got = _pf.stream_wait_u32(cw.addr, u - 1, sid, device=cw.device, kind=_kind(self.credit), timeout_s=self.timeout_s,
                                          status_addr=self.status.data_ptr(), mode="auto")
            if got is None:
                raise RuntimeError(f"{MARK}: the stream ops refused the bulk credit wait")
            self.wait_mode = str(got[0])
            if not self.lane.is_cuda and int(self.status[0]) != 0:
                raise DO.DevOrderTimeout(f"{MARK}: bulk slot {k} use {u - 1} never consumed by the V100")
        s0 = 64 + k * self.slot_bytes
        if FR.framed_bytes(int(payload.numel())) > self.slot_bytes:
            raise ValueError(f"{MARK}: chunk of {payload.numel()} B frames beyond the slot ({self.slot_bytes} B)")
        ctx = torch.cuda.stream(stream) if stream is not None else _Null()
        with ctx:
            snd = FR.device_send if self.lane.is_cuda else FR.send
            # (207b) the weight chunks keep the DIRECT form: they go out while the episode is prepared, the 5090 has no pass pool then (Z1D06:
            # "VRAMLEDGER OOM rank=0 ... tried 200 MiB with 29 MiB free" in that phase) -- no 16-MiB image there that no plan
            # booked; 28 chunks landed in 368 ms as they are
            snd(self.lane[s0: s0 + self.slot_bytes], payload.to(self.lane.device), FR.frame_round(self.episode, c), self.salt,
                stats=self.stats, fence_word=self._fence, **({"local": False} if self.lane.is_cuda else {}))
        aw = DO.Word.of(self.lane, 4 * k)
        if _pf.stream_write_u32(aw.addr, u, sid, device=aw.device, kind=_kind(self.lane)) is None:
            raise RuntimeError(f"{MARK}: the stream ops refused the bulk arrive write")
        self.sent += 1


@dataclasses.dataclass
class V100WeightJob:
    """One V100 card's weights of an episode: the packer over the 5090's own layers + (once the V100's lane is known) the sender. ``run()``
    queues every chunk (staging: two BULK_CHUNK buffers, alternating -- a buffer is reused only behind the send that read it, same stream)."""

    card: str
    layers: Tuple[int, int]
    entries: List[Entry]
    kinds: List[str]
    missing: List[str]
    unused: List[str]
    payload_bytes: int
    table_source: str
    sender: Optional[BulkSender] = None

    @property
    def ok(self) -> bool:
        return not self.missing

    def run(self, device: Any = None) -> int:
        if self.sender is None:
            raise RuntimeError(f"{MARK}: {self.card}: no bulk lane attached (the V100's window view / lane offset)")
        dev = device if device is not None else self.sender.lane.device
        stage = [torch.empty(BULK_CHUNK, dtype=torch.uint8, device=dev) for _ in range(2)]
        pk = ChunkPacker(self.entries, self.payload_bytes)
        for c in range(pk.n_chunks):
            buf = stage[c % 2]
            n = pk.chunk(c, buf)
            self.sender.send(c, buf[:n])
        return pk.n_chunks

    def line(self, episode: int) -> str:
        return (f"{MARK} card={self.card} episode={episode} layers=[{self.layers[0]},{self.layers[1]}) kinds={','.join(self.kinds)} "
                f"entries={len(self.entries)} bytes={self.payload_bytes} chunks={-(-self.payload_bytes // BULK_CHUNK)} table={self.table_source} "
                f"missing={len(self.missing)} host_not_in_table={len(self.unused)}")


def build_job(card: str, decoder_layers: Sequence[Any], l0: int, l1: int, *, table: Any = None, table_source: str = "") -> V100WeightJob:
    """The weights job of V100 segment [l0, l1) from the 5090's decoder-layer modules (``decoder_layers[l]``)."""
    if table is None:
        table, table_source = load_table()
    entries, kinds, missing, end, unused = layer_entries([decoder_layers[l] for l in range(int(l0), int(l1))], int(l0), table)
    payload = -(-end // WEIGHT_ALIGN) * WEIGHT_ALIGN
    job = V100WeightJob(card, (int(l0), int(l1)), entries, kinds, missing, unused, payload, table_source)
    logger.info("%s", job.line(-1))
    for m in missing[:8]:
        logger.warning("%s %s MISSING %s", MARK, card, m)
    return job


def weight_bytes(kinds: Sequence[str], table: Any = None) -> int:
    """Bytes the V100 holds for these layer kinds (its household's need for the weights, F6: the V100 lends no rows)."""
    if table is None:
        table, _src = load_table()
    off = 0
    for kind in kinds:
        for _n, shape, dt in table(kind):
            off = -(-off // WEIGHT_ALIGN) * WEIGHT_ALIGN + _prod(shape) * torch.tensor([], dtype=_DT[dt]).element_size()
    return -(-off // WEIGHT_ALIGN) * WEIGHT_ALIGN
