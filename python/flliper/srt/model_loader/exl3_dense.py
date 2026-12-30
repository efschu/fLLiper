# SPDX-License-Identifier: Apache-2.0
"""formhp-exl3-1121 (3): the DENSE linears of an EXL3 checkpoint for the stock loader -- unpacked once, kept beside the checkpoint.

The whole model comes from the EXL3 checkpoint. Its routed experts stay EXL3 on
every tier (the expert format ``exl3``); its dense linears (attention, shared expert, head, drafter, vision: 6 / 5 / 4 bits) are ordinary
weight matrices for everything downstream (the dense engine, the card split, the FP8 store all take a bf16 ``<base>.weight`` -- what the
NVFP4 checkpoint of the same model ships). This module is that step: ``W.T`` of every dense EXL3 linear through the reference codec
(``expfmt.exl3_codec``), written ONCE to ``<ckpt>/.formcache/exl3-dense-bf16-v1.safetensors`` (the directory of the form files) and read
from there by every rank at every boot. The numbers are the EXL3 quantisation's own -- nothing is requantised here; bf16 is the model's
parameter dtype.

Why a file: the unpack is ~3.6e9 values through a bit-window gather, two Hadamard rotations and two scalings -- minutes of CPU, and five
rank processes would each pay it at every boot. Built under a file lock by the first process that needs it (threads; the loader may be a
process with CUDA up, so no fork), checked against the checkpoint's identity (names, shapes, sizes of every source file + this module's
version) on every boot; a file of another checkpoint or version is rebuilt, never trusted.

What the loader does with it (``attach``): the cache file joins the list of weight files, and the name filter drops from the shards what
the cache replaces (``<base>.trellis / .suh / .svh`` and the codebook markers of dense linears) plus the routed experts' codebook markers
(no data; the codebook is the checkpoint's ``quantization_config.codebook``). Files the checkpoint ships beside its index (the vision
tower ``vision_k6.safetensors``) enter through the cache too: their EXL3 linears unpacked, their plain tensors copied as they are.

Fremdprojekt: ExLlamaV3 (MIT) -- the format; safetensors (Apache-2.0) -- the container, written here as a stream (8-byte header length,
JSON header, raw little-endian data) because the cache is larger than a process should hold at once.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import struct
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np

from flliper.srt.expfmt import exl3_codec as codec

__all__ = ["Exl3DenseError", "CACHE_NAME", "VERSION", "quant_config", "is_exl3_dir", "split_name", "is_routed_expert", "veto",
           "compose_filter", "plan", "identity", "cache_path", "build", "ensure", "attach", "bf16_bits", "EXTRA_FILES", "expert_bits", "expert_tensor_index"]

MARK = "FORMHP-EXL3-DENSE"
VERSION = 2          # 2: no mtp linears (never read), the n-gram table's side tensors and marker
CACHE_NAME = f"exl3-dense-bf16-v{VERSION}.safetensors"
FORMCACHE_DIR = ".formcache"                       # = formhp_formstore.FORMCACHE_DIR (not imported: the loader must not pull the MoE stack)
PARTS = ("trellis", "suh", "svh")
MARKERS = ("mul1", "mcg")
#: weight files a checkpoint ships beside its index that the model needs (the n-gram table is the PLE backend's, never the loader's)
EXTRA_FILES = ("vision_k6.safetensors",)
#: the PLE n-gram table's own file (36 GiB of row-coded trellis, mapped by models/qwen4_exp_ple_exl3 -- NEVER copied): the cache carries its
#: small side tensors under the names the model's buffers have, and a marker that tells the model's loader to attach the table
NGRAM_FILE = "ngram_embedding.safetensors"
NGRAM_MARKER_LEAF = "exl3_table"                   # = models.qwen4_exp_ple_exl3.PLE_EXL3_MARKER_LEAF (a test pins the equality)
#: (leaf in the table file under ``….ple_embedding.ngram_embedding``, the model's buffer name under ``….ple_embedding``)
_NGRAM_SIDE = (("head_offsets", "ngram_heads_offsets"), ("head_vocab_sizes", "ngram_heads_vocab_sizes"), ("layer_multipliers", "layer_multipliers"))
#: columns (output features) unpacked at once: bounds the transient memory of one linear (the head is 2560 x 248320)
CHUNK_COLS = 16384
ENV_THREADS = "FLLIPER_EXL3_DENSE_THREADS"
#: (formhp-422b-1222: NemoChonk names a MoE block's experts ``layers.<mixer sublayer>.experts.<e>.w1|w2`` -- no ``mlp.``)
_ROUTED = re.compile(r"(?:^|\.)(?:layers|mtp)\.\d+\.(?:mlp\.|ffn\.)?experts\.\d+\.")
_ST_DTYPE = {"I16": np.int16, "F16": np.float16, "F32": np.float32, "I32": np.int32, "I64": np.int64, "U8": np.uint8, "BF16": np.uint16,
             "I8": np.int8, "F64": np.float64, "BOOL": np.bool_}


class Exl3DenseError(RuntimeError):
    """A refusal by name: an EXL3 dense linear that cannot be unpacked, a cache that does not belong to the checkpoint."""


# ------------------------------------------------------------------------------------------------------------------ names
def quant_config(model_dir: Optional[str]) -> Optional[Dict[str, Any]]:
    """The checkpoint's ``quantization_config`` when it is EXL3, else None."""
    if not model_dir or not os.path.isdir(model_dir):
        return None
    for fn, key in (("config.json", "quantization_config"), ("quantization_config.json", None)):
        try:
            with open(os.path.join(model_dir, fn)) as fh:
                j = json.load(fh)
        except (OSError, ValueError):
            continue
        q = j.get(key) if key else j
        if isinstance(q, dict) and str(q.get("quant_method", "")).lower() == "exl3":
            return q
    return None


def is_exl3_dir(model_dir: Optional[str]) -> bool:
    return quant_config(model_dir) is not None


def split_name(name: str) -> Optional[Tuple[str, str]]:
    """``(base, part)`` of an EXL3 tensor name (part in trellis / suh / svh / mul1 / mcg), else None."""
    base, _, part = name.rpartition(".")
    return (base, part) if base and part in PARTS + MARKERS else None


def is_routed_expert(name: str) -> bool:
    """A tensor of a routed expert (``…layers.N.mlp.experts.E.…``; the drafter's own experts too): stays EXL3."""
    return _ROUTED.search(name) is not None


def veto(name: str) -> bool:
    """True = the stock loader must NOT read this checkpoint tensor: a part of a dense EXL3 linear (the cache carries its weight) or
    a codebook marker (no data)."""
    sp = split_name(name)
    if sp is None:
        return False
    return sp[1] in MARKERS or not is_routed_expert(name)


ENV_PACKED = "FLLIPER_EXL3_DENSE_PACKED"


def dense_packed() -> bool:
    """The fixed layers stay PACKED on the card and are computed from their trellis
    rows by ExLlamaV3's kernel (layers/quantization/exl3.Exl3LinearMethod) -- default ON. ``FLLIPER_EXL3_DENSE_PACKED=0`` = every dense
    linear from the bf16 cache (the measurement arm; the first boot's state)."""
    return str(os.environ.get(ENV_PACKED, "1")).strip().lower() not in ("0", "false", "off", "no")


def stays_packed(weight_name: str) -> bool:
    """Whether the dense EXL3 linear with the cache name ``<base>.weight`` stays packed on the card: the language model's linears and
    its head (the logits processor and the DFlash2 selector compute through the head's method -- ``should_apply_lm_head_quant_method``).
    Still on the bf16 cache, by name: the vision tower (padded widths, loaded per image request)."""
    return dense_packed() and _packable(weight_name)


def _packable(weight_name: str) -> bool:
    """The name rule of :func:`stays_packed`, without the switch."""
    base = weight_name[: -len(".weight")] if weight_name.endswith(".weight") else weight_name
    return not ("visual." in base or base.startswith("mtp.") or ".mtp." in base)


_PACKED_CACHE: Dict[str, Dict[str, tuple]] = {}


def packed_linears(model_dir: str) -> Dict[str, tuple]:
    """{cache name ``<base>.weight``: (parts {trellis | suh | svh: (file, data base, entry)}, in, out, K, codebook)} of the dense linears
    that stay packed (:func:`stays_packed`) -- headers only, cached per directory."""
    key = os.path.realpath(model_dir)
    got = _PACKED_CACHE.get(key)
    if got is None:
        got = {name: (parts, int(k_in), int(n_out), codec.as_rate(k), cb) for name, parts, k_in, n_out, k, cb, tin, tout in plan(model_dir)["linears"]
               if _packable(name) and (int(tin), int(tout)) == (int(k_in), int(n_out))}
        _PACKED_CACHE[key] = got
    return got if dense_packed() else {}


def compose_filter(inner: Optional[Callable[[str], Any]], model_dir: Optional[str] = None) -> Callable[[str], Any]:
    """The loader's ``should_load``: this module's veto first -- the packed parts of every dense linear, and (``model_dir`` given) the
    cache's bf16 weight of a linear that stays packed on the card (its module loads its own rows) --, then the model's own
    (``weight_name_needed``)."""
    packed = packed_linears(model_dir) if model_dir else {}

    def should_load(name: str):
        if veto(name) or name in packed:
            return False
        return True if inner is None else inner(name)
    return should_load


# ------------------------------------------------------------------------------------------------------------------ safetensors, raw
def _read_header(path: str) -> Tuple[Dict[str, Any], int]:
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        if n > (1 << 30):
            raise Exl3DenseError(f"{path}: safetensors header of {n} B")
        head = json.loads(fh.read(n))
    return head, 8 + n


def _read_tensor(path: str, base: int, ent: Dict[str, Any]) -> np.ndarray:
    a, b = ent["data_offsets"]
    dt = _ST_DTYPE.get(ent["dtype"])
    if dt is None:
        raise Exl3DenseError(f"{path}: dtype {ent['dtype']} not read")
    with open(path, "rb") as fh:
        buf = os.pread(fh.fileno(), b - a, base + a)
    if len(buf) != b - a:
        raise Exl3DenseError(f"{path}: short read ({len(buf)} of {b - a} B)")
    return np.frombuffer(buf, dtype=dt).reshape(ent["shape"])


def _index_files(model_dir: str) -> List[str]:
    """The shards the checkpoint's index names (the files the stock loader reads), then the extra files that exist."""
    p = os.path.join(model_dir, "model.safetensors.index.json")
    try:
        with open(p) as fh:
            files = sorted(set(json.load(fh)["weight_map"].values()))
    except (OSError, ValueError, KeyError):
        files = sorted(f for f in os.listdir(model_dir) if f.startswith("model") and f.endswith(".safetensors"))
    return files + [f for f in EXTRA_FILES if os.path.exists(os.path.join(model_dir, f)) and f not in files]


# ------------------------------------------------------------------------------------------------------------------ the experts' bit rates
_EXPERT_TRELLIS = re.compile(r"^(?P<mtp>mtp\.)?(?:.*\.)?layers\.(?P<layer>\d+)\.mlp\.experts\.(?P<expert>\d+)\.(?P<proj>gate|up|down)_proj\.trellis$")
#: formhp-422b-1222: the two-matrix experts of a Mistral Large 5 checkpoint (w1 = up, w2 = down, no gate)
_EXPERT_ML5 = re.compile(r"^layers\.(?P<sub>\d+)\.experts\.(?P<expert>\d+)\.(?P<proj>w1|w2)\.(?P<part>trellis|suh|svh)$")
_ML5_PROJ = {"w1": "up", "w2": "down"}
#: DeepSeek-V4.1: ``layers.N.ffn.experts.E`` with w1 = gate, w3 = up, w2 = down; the drafter's blocks are ``mtp.N``
_EXPERT_DS41 = re.compile(r"^(?P<kind>layers|mtp)\.(?P<layer>\d+)\.ffn\.experts\.(?P<expert>\d+)\.(?P<proj>w1|w2|w3)\.(?P<part>trellis|suh|svh)$")
_DS41_PROJ = {"w1": "gate", "w3": "up", "w2": "down"}
_BITS_CACHE: Dict[str, Dict[Tuple[str, int], Tuple[int, int, int, int, int]]] = {}


def is_ml5(model_dir: Optional[str]) -> bool:
    """An EXL3 checkpoint of the Mistral Large 5 family (its own model loads the packed parts)."""
    from flliper.srt.expfmt.loaders import mxfp4 as _m5

    return bool(model_dir) and _m5._ml5_params(model_dir) is not None


def loads_packed_itself(model_dir: Optional[str]) -> bool:
    """An EXL3 checkpoint whose own model takes the packed parts (no bf16 cache, no veto): Mistral Large 5, DeepSeek-V4.1."""
    if is_ml5(model_dir):
        return True
    from flliper.srt.formhp_model_geometry import read_config

    return (read_config(model_dir) or {}).get("architectures") == ["DeepseekV41ForCausalLM"] if model_dir else False


def _ml5_ordinals(model_dir: str) -> Dict[int, int]:
    """{checkpoint sublayer: MoE ordinal} of a Mistral Large 5 checkpoint ({} = another family). Form B's layer is the ordinal."""
    from flliper.srt.expfmt.loaders import mxfp4 as _m5

    if _m5._ml5_params(model_dir) is None:
        return {}
    return {int(s): o for o, s in enumerate(_m5.ml5_moe_sublayers(model_dir))}


def match_expert(name: str, ordinals: Dict[int, int]) -> Optional[Tuple[str, int, int, str, str]]:
    """``(kind "lm" | "mtp", Form B layer, expert, "gate" | "up" | "down", part)`` of a routed expert's tensor name, else None."""
    m = _EXPERT_PART.match(name)
    if m is not None:
        return ("mtp" if m.group("mtp") else "lm", int(m.group("layer")), int(m.group("expert")), m.group("proj"), m.group("part"))
    m = _EXPERT_DS41.match(name)
    if m is not None:
        return ("mtp" if m.group("kind") == "mtp" else "lm", int(m.group("layer")), int(m.group("expert")), _DS41_PROJ[m.group("proj")], m.group("part"))
    m = _EXPERT_ML5.match(name) if ordinals else None
    if m is None:
        return None
    if int(m.group("sub")) not in ordinals:
        raise Exl3DenseError(f"{name}: sublayer {m.group('sub')} holds no MoE block of the checkpoint's layer pattern")
    return ("lm", ordinals[int(m.group("sub"))], int(m.group("expert")), _ML5_PROJ[m.group("proj")], m.group("part"))


def expert_bits(model_dir: str) -> Dict[Tuple[str, int], Tuple[int, int, int, int, int]]:
    """``{("lm" | "mtp", layer): (K gate, K up, K down, hidden, inter)}`` of the routed experts, from the shard headers alone (cached per
    process). One layer = one row size on every tier, so a layer whose experts differ in K or shape is refused by name.
    K is an int, or a float for a half step (``exl3_codec.HALF_RATES``)."""
    key = os.path.realpath(model_dir)
    got = _BITS_CACHE.get(key)
    if got is not None:
        return got
    seen: Dict[Tuple[str, int], Dict[str, set]] = {}
    ords = _ml5_ordinals(model_dir)
    names = ("up", "down") if ords else ("gate", "up", "down")
    for fn in _index_files(model_dir):
        if fn in EXTRA_FILES:
            continue
        head, _base = _read_header(os.path.join(model_dir, fn))
        for name, ent in head.items():
            m = match_expert(name, ords) if name.endswith(".trellis") else None
            if m is not None:
                seen.setdefault((m[0], m[1]), {}).setdefault(m[3], set()).add(tuple(ent["shape"]))
    out: Dict[Tuple[str, int], Tuple[int, int, int, int, int]] = {}
    for lk, projs in sorted(seen.items()):
        if any(len(projs.get(p, ())) != 1 for p in names):
            raise Exl3DenseError(f"{model_dir}: the routed experts of {lk[0]} layer {lk[1]} do not share one trellis shape per projection "
                                 f"({ {p: sorted(v) for p, v in projs.items()} }) -- one layer is one row size on every tier")
        try:
            geo = {p: codec.linear_geometry(next(iter(projs[p]))) for p in names}
            (hg, ig, kg), (hu, iu, ku), (idn, hd, kd) = geo.get("gate", geo["up"]), geo["up"], geo["down"]   # (one matrix: the gate's K is the up's)
        except codec.Exl3CodecError as exc:
            raise Exl3DenseError(f"{model_dir}: routed experts of {lk[0]} layer {lk[1]}: {exc}") from exc
        if not (hg == hu == hd and ig == iu == idn):
            raise Exl3DenseError(f"{model_dir}: routed experts of {lk[0]} layer {lk[1]}: gate {hg}->{ig}, up {hu}->{iu}, down {idn}->{hd}")
        if kg != ku:
            raise Exl3DenseError(f"{model_dir}: routed experts of {lk[0]} layer {lk[1]}: gate K {kg} != up K {ku} (they share one row field)")
        out[lk] = (kg, ku, kd, hg, ig)
    _BITS_CACHE[key] = out
    return out


_EXPERT_PART = re.compile(r"^(?P<mtp>mtp\.)?(?:.*\.)?layers\.(?P<layer>\d+)\.mlp\.experts\.(?P<expert>\d+)\.(?P<proj>gate|up|down)_proj\."
                          r"(?P<part>trellis|suh|svh)$")


class _Places(dict):
    """What :func:`expert_tensor_index` says of all layers. (A dict by itself cannot be held weakly.)"""


#: (checkpoint, kind) -> where its experts lie, as long as anybody holds it
_PLACES: "weakref.WeakValueDictionary[Tuple[str, str], _Places]" = weakref.WeakValueDictionary()


def expert_tensor_index(model_dir: str, layers=None, kind: str = "lm") -> Dict[Tuple[int, int, str, str], Tuple[str, int, int]]:
    """``{(layer, expert, 'gate' | 'up' | 'down', 'trellis' | 'suh' | 'svh'): (shard path, ABSOLUTE byte offset, bytes)}`` of the routed
    experts of ``kind`` ("lm" / "mtp") on ``layers`` (None = all) -- from the shard headers alone, for a loader that reads the rows with
    its own preads straight into an arena (a card library, a store builder). To be read only: who asks for all layers gets the one everybody has.

    The headers are read whole, and once as long as somebody holds what they say (the host does from its start on, formhp_ram_refill.attach_ram_source). One layer by itself costs half as much as all of them, for every header
    has to be read for it, and that is Python: for the length of a header nobody else has the interpreter (DeepSeek-V4.1, 138,240 names: 0.55 and 1.0 s). The running server's audit asked for one layer after the other on a thread
    of its own, and the exchange of experts beside the first 500 rounds of a start waited for it."""
    key = (os.path.realpath(model_dir), str(kind))
    out = _PLACES.get(key)
    if out is None:
        out, ords = _Places(), _ml5_ordinals(model_dir)
        for fn in _index_files(model_dir):
            if fn in EXTRA_FILES:
                continue
            path = os.path.join(model_dir, fn)
            head, base = _read_header(path)
            for name, ent in head.items():
                m = match_expert(name, ords)
                if m is None or m[0] != kind:
                    continue
                a0, b0 = ent["data_offsets"]
                out[(m[1], m[2], m[3], m[4])] = (path, base + int(a0), int(b0) - int(a0))
        _PLACES[key] = out
    if layers is None:
        return out
    want = {int(l) for l in layers}
    return {k: v for k, v in out.items() if k[0] in want}


def loaded_tensor_table(model_dir: str) -> List[Tuple[str, int, str]]:
    """``[(name, bytes, file)]`` of what the LOADER reads from an EXL3 checkpoint -- the plan's tensor table
    (``formhp_loader_plan.read_tensor_table``): every dense EXL3 linear as its unpacked bf16 ``<base>.weight`` (2 B per element at the
    MODEL's widths -- the bytes the card holds, 16/K of what the checkpoint ships), every other tensor of the index shards as shipped (plain
    tensors, the routed experts' rows, the ``mtp.`` tensors the drafter post is read from), the extra files' plain tensors (the vision
    tower). The parts of an unpacked linear and a split projection the cache drops are not in it. Headers only."""
    pl = plan(model_dir)
    cache_rel = os.path.relpath(cache_path(model_dir), model_dir)
    packed = packed_linears(model_dir)          # these stay as shipped: the card holds their packed rows (their parts are priced below)
    unpacked = {name[: -len(".weight")]: int(tin) * int(tout) * 2 for name, _parts, _i, _o, _k, _cb, tin, tout in pl["linears"]
                if name not in packed}
    out: List[Tuple[str, int, str]] = []
    for fn in _index_files(model_dir):
        if fn in EXTRA_FILES:
            continue                                  # their linears are unpacked (below), their plain tensors are the plan's "plain"
        head, _base = _read_header(os.path.join(model_dir, fn))
        for name, ent in head.items():
            if name == "__metadata__":
                continue
            sp = split_name(name)
            if sp is not None and not is_routed_expert(name) and sp[0] in unpacked:
                continue                              # a part of an unpacked linear: priced as its weight
            a0, b0 = ent["data_offsets"]
            out.append((name, int(b0) - int(a0), fn))
    out.extend((base + ".weight", nb, cache_rel) for base, nb in sorted(unpacked.items()))
    for name, fn, _base, ent, true in pl["plain"]:
        a0, b0 = ent["data_offsets"]
        nb = int(b0) - int(a0)
        if true is not None and ent["shape"] and int(ent["shape"][0]):
            nb = nb // int(ent["shape"][0]) * int(true)   # a padded linear's bias, cut like its rows
        out.append((name, nb, fn))
    return out


# ------------------------------------------------------------------------------------------------------------------ padded widths
#: EXL3 stores a linear at widths that are whole Hadamard blocks (multiples of 128); a width of the MODEL that is not one is zero-padded
#: by the converter and cut again by its runtime. The model's true width is not in the checkpoint's tensors -- it is the architecture's:
#: (name pattern of the linear, which side, where config.json holds the true width). The vision tower's MLP is the one such width of
#: qwen4_exp (4304 -> 4352). A padded linear without a rule keeps its stored shape and the model's loader refuses it by name (shape).
_PADDED = ((re.compile(r"^model\.visual\.blocks\.\d+\.mlp\.linear_fc1$"), "out", ("vision_config", "intermediate_size")),
           (re.compile(r"^model\.visual\.blocks\.\d+\.mlp\.linear_fc2$"), "in", ("vision_config", "intermediate_size")))


def _config(model_dir: str) -> Dict[str, Any]:
    try:
        with open(os.path.join(model_dir, "config.json")) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}


def _true_width(cfg: Dict[str, Any], base: str, side: str, stored: int) -> int:
    """The model's width of ``side`` ("in" / "out") of the linear ``base`` (``stored`` unless a rule names a smaller one). A rule whose
    width is not the stored width's own padding (more than one Hadamard block away, or larger) is refused by name."""
    for pat, sd, path in _PADDED:
        if sd != side or pat.match(base) is None:
            continue
        v: Any = cfg
        for key in path:
            v = v.get(key) if isinstance(v, dict) else None
        if v is None:
            return int(stored)
        v = int(v)
        if not (stored - codec.HAD < v <= stored):
            raise Exl3DenseError(f"EXL3 linear {base}: stored {side} width {stored}, the model's ({'.'.join(path)}) is {v} -- not its padding")
        return v
    return int(stored)


# ------------------------------------------------------------------------------------------------------------------ the plan
def plan(model_dir: str) -> Dict[str, Any]:
    """What the cache holds, from the headers alone: ``linears`` = [(name, {part: (file, data base, entry)}, in, out, K, codebook,
    true in, true out)] for every dense EXL3 linear (stored widths, then the model's -- ``_PADDED``), ``plain`` = [(name, file, base,
    entry, true length | None)] the tensors of the extra files copied as they are (a padded linear's bias cut to its true length) and the
    n-gram table's side tensors under the model's buffer names, ``literals`` = [(name, dtype, shape, bytes)] (the n-gram table's marker). A split
    projection whose fused tensor ships beside it (the vision tower's ``attn.q_proj / k_proj / v_proj`` next to ``attn.qkv.weight``)
    is not unpacked -- the model takes the fused one."""
    q = quant_config(model_dir)
    if q is None:
        raise Exl3DenseError(f"{model_dir}: not an EXL3 checkpoint (no quantization_config with quant_method exl3)")
    default_cb = str(q.get("codebook") or "3inst").lower()
    linears, plain, sources = [], [], []
    groups: Dict[str, Dict[str, Any]] = {}          # base -> {part: (file, data base, entry)}: a shard boundary may split a linear
    names = set()
    cfg = _config(model_dir)
    for fn in _index_files(model_dir):
        path = os.path.join(model_dir, fn)
        head, base = _read_header(path)
        head.pop("__metadata__", None)
        sources.append((fn, os.path.getsize(path), hashlib.sha256(json.dumps(head, sort_keys=True).encode()).hexdigest()))
        names.update(head)
        for name, ent in head.items():
            sp = split_name(name)
            if sp is None:
                if fn in EXTRA_FILES:
                    plain.append((name, fn, base, ent))
                continue
            if is_routed_expert(name):
                continue
            groups.setdefault(sp[0], {})[sp[1]] = (fn, base, ent)
    for b, parts in sorted(groups.items()):
        if b.startswith("mtp.") or ".mtp." in b:
            continue        # the model's loader never reads an mtp tensor (weight_name_needed); the drafter is its own model
        if any(p not in parts for p in PARTS):
            raise Exl3DenseError(f"{model_dir}: EXL3 linear {b} lacks {[p for p in PARTS if p not in parts]}")
        stem, _, leaf = b.rpartition(".")
        if leaf in ("q_proj", "k_proj", "v_proj") and f"{stem}.qkv.weight" in names:
            continue
        cb = codec.codebook_of_markers(parts) if any(m in parts for m in MARKERS) else default_cb
        try:
            k_in, n_out, k = codec.linear_geometry(parts["trellis"][2]["shape"])
        except codec.Exl3CodecError as exc:
            raise Exl3DenseError(f"{model_dir}: EXL3 linear {b}: {exc}") from exc
        if parts["suh"][2]["shape"] != [k_in] or parts["svh"][2]["shape"] != [n_out]:
            raise Exl3DenseError(f"{model_dir}: EXL3 linear {b} {k_in} -> {n_out} with suh {parts['suh'][2]['shape']} / "
                                 f"svh {parts['svh'][2]['shape']}")
        linears.append((b + ".weight", {p: parts[p] for p in PARTS}, k_in, n_out, k, cb,
                        _true_width(cfg, b, "in", k_in), _true_width(cfg, b, "out", n_out)))
    kept = []
    for name, fn, base, ent in plain:               # the extra files' plain tensors: the split projections' biases go with them, a
        stem, _, leaf = name.rpartition(".")        # bias of a padded linear is cut like its rows
        pstem, _, proj = stem.rpartition(".")
        if leaf == "bias" and proj in ("q_proj", "k_proj", "v_proj") and f"{pstem}.qkv.weight" in names:
            continue
        true = _true_width(cfg, stem, "out", int(ent["shape"][0])) if leaf == "bias" and len(ent["shape"]) == 1 else None
        kept.append((name, fn, base, ent, true))
    plain = kept
    literals = []
    ng = os.path.join(model_dir, NGRAM_FILE)
    if os.path.exists(ng):
        head, base = _read_header(ng)
        meta = head.pop("__metadata__", None) or {}
        sources.append((NGRAM_FILE, os.path.getsize(ng), hashlib.sha256(json.dumps(head, sort_keys=True).encode()).hexdigest()))
        tr = [k for k in head if k.endswith(".ngram_embedding.trellis")]
        if len(tr) != 1:
            raise Exl3DenseError(f"{NGRAM_FILE}: expected ONE '….ngram_embedding.trellis' tensor, found {tr}")
        prefix = tr[0][: -len(".trellis")]                    # ….ple.ple_embedding.ngram_embedding
        owner = prefix[: -len(".ngram_embedding")]            # ….ple.ple_embedding
        for leaf, buf in _NGRAM_SIDE:
            ent = head.get(f"{prefix}.{leaf}")
            if ent is None:
                raise Exl3DenseError(f"{NGRAM_FILE}: side tensor {prefix}.{leaf} missing")
            if f"{owner}.{buf}" not in names:                 # a checkpoint that ships the buffer under the model's name keeps its own
                plain.append((f"{owner}.{buf}", NGRAM_FILE, base, ent, None))
        try:
            rows, words = (int(x) for x in head[tr[0]]["shape"])
            mark = struct.pack("<4q", int(meta.get("version", 0)), int(meta["K"]), int(meta["row_dim"]), rows)
        except (KeyError, ValueError) as exc:
            raise Exl3DenseError(f"{NGRAM_FILE}: table metadata / shape unreadable ({exc})") from exc
        literals.append((f"{prefix}.{NGRAM_MARKER_LEAF}", "I64", [4], mark))
    return {"linears": linears, "plain": plain, "literals": literals, "sources": sources, "codebook": default_cb}


def identity(model_dir: str, pl: Optional[Dict[str, Any]] = None) -> str:
    """The cache key: every source file's name, size and header digest + this module's version and the codec's chunking-free definition."""
    pl = pl or plan(model_dir)
    h = hashlib.sha256(json.dumps({"v": VERSION, "sources": pl["sources"], "codebook": pl["codebook"]}, sort_keys=True).encode())
    return h.hexdigest()


def cache_path(model_dir: str) -> str:
    return os.path.join(model_dir, FORMCACHE_DIR, CACHE_NAME)


# ------------------------------------------------------------------------------------------------------------------ the unpack
def bf16_bits(w: np.ndarray) -> np.ndarray:
    """uint16: float32 rounded to bfloat16, nearest even -- torch's ``float32 -> bfloat16`` conversion (pinned by the tests)."""
    u = np.ascontiguousarray(w, dtype=np.float32).view(np.uint32)
    return ((u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)


def _unpack_into(fd: int, data_base: int, off: int, model_dir: str, lin) -> int:
    """One linear -> its bf16 ``weight`` [out, in] at ``off`` of the cache file, CHUNK_COLS output features at a time (a chunk of
    columns of ``W[in, out]`` is a run of rows of the weight). -> bytes written."""
    _name, parts, _k_in, _n_out, _k, cb, in_true, out_true = lin
    trellis, suh, svh = (_read_tensor(os.path.join(model_dir, parts[p][0]), parts[p][1], parts[p][2]) for p in PARTS)
    done = 0
    for c0 in range(0, out_true, CHUNK_COLS):
        c1 = min(-(-out_true // codec.HAD) * codec.HAD, c0 + CHUNK_COLS)                 # whole Hadamard blocks, the last one cut below
        w = codec.reconstruct_weight(trellis[:, c0 // 16:c1 // 16], suh, svh[c0:c1], cb, torch_layout=True)     # [c1 - c0, in]
        raw = bf16_bits(w[: min(c1, out_true) - c0, :in_true]).tobytes()
        if os.pwrite(fd, raw, data_base + off + done) != len(raw):
            raise Exl3DenseError(f"short write of {lin[0]}")
        done += len(raw)
    return done


def build(model_dir: str, out: Optional[str] = None, *, threads: Optional[int] = None, log: Callable[[str], Any] = print) -> str:
    """Write the cache (a safetensors file) for ``model_dir``. Atomic: a temporary file, renamed when complete."""
    t0 = time.time()
    pl = plan(model_dir)
    ident = identity(model_dir, pl)
    out = out or cache_path(model_dir)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    header: Dict[str, Any] = {"__metadata__": {"format": "pt", "flliper": "exl3-dense", "version": str(VERSION), "identity": ident,
                                               "linears": str(len(pl["linears"])), "plain": str(len(pl["plain"])),
                                               "literals": str(len(pl.get("literals", ())))}}
    off = 0
    jobs = []
    for lin in pl["linears"]:
        nb = lin[6] * lin[7] * 2
        header[lin[0]] = {"dtype": "BF16", "shape": [lin[7], lin[6]], "data_offsets": [off, off + nb]}
        jobs.append((off, lin))
        off += nb
    copies = []
    for name, fn, base, ent, true in pl["plain"]:
        nb = ent["data_offsets"][1] - ent["data_offsets"][0]
        shape = list(ent["shape"])
        if true is not None and true != shape[0]:
            nb, shape = nb // shape[0] * true, [true]
        if name in header:
            raise Exl3DenseError(f"{fn}: {name} is both a plain tensor and an EXL3 linear")
        header[name] = {"dtype": ent["dtype"], "shape": shape, "data_offsets": [off, off + nb]}
        copies.append((off, fn, base, ent, nb))
        off += nb
    lits = []
    for name, dt, shape, raw in pl.get("literals", ()):
        if name in header:
            raise Exl3DenseError(f"{name} is both a literal and a tensor of the checkpoint")
        header[name] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + len(raw)]}
        lits.append((off, raw))
        off += len(raw)
    hj = json.dumps(header, separators=(",", ":")).encode()
    hj += b" " * (-len(hj) % 8)
    data_base = 8 + len(hj)
    tmp = f"{out}.tmp.{os.getpid()}"
    n_thr = int(threads or os.environ.get(ENV_THREADS) or min(8, os.cpu_count() or 1))
    log(f"{MARK} BUILD start: {len(jobs)} linears + {len(copies)} plain tensors, {off / 2**30:.2f} GiB -> {out} ({n_thr} threads)")
    fd = os.open(tmp, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        os.pwrite(fd, struct.pack("<Q", len(hj)) + hj, 0)
        os.ftruncate(fd, data_base + off)
        for o, raw in lits:
            os.pwrite(fd, raw, data_base + o)
        for o, fn, base, ent, nb in copies:
            with open(os.path.join(model_dir, fn), "rb") as fh:
                os.pwrite(fd, os.pread(fh.fileno(), nb, base + ent["data_offsets"][0]), data_base + o)
        done = [0, 0]

        def one(job):
            n = _unpack_into(fd, data_base, job[0], model_dir, job[1])
            done[0] += 1
            done[1] += n
            if done[0] % 50 == 0:
                log(f"{MARK} BUILD {done[0]}/{len(jobs)} linears, {done[1] / 2**30:.2f} GiB, {time.time() - t0:.0f} s")
            return n

        # the largest first: the head's chunks then overlap the many small linears instead of trailing alone
        order = sorted(jobs, key=lambda j: -(j[1][6] * j[1][7]))
        with ThreadPoolExecutor(max_workers=max(1, n_thr)) as ex:
            list(ex.map(one, order))
        os.fsync(fd)
    except BaseException:
        os.close(fd)
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    os.close(fd)
    os.replace(tmp, out)
    log(f"{MARK} BUILD done: {len(jobs)} linears, {(data_base + off) / 2**30:.2f} GiB in {time.time() - t0:.0f} s, identity {ident[:12]}")
    return out


def _valid(path: str, ident: str) -> Optional[str]:
    """None when ``path`` is the cache of ``ident``; else why not."""
    if not os.path.exists(path):
        return "absent"
    try:
        head, base = _read_header(path)
    except (OSError, ValueError, struct.error) as exc:
        return f"unreadable header ({exc})"
    meta = head.get("__metadata__") or {}
    if meta.get("identity") != ident:
        return f"identity {str(meta.get('identity'))[:12]} != {ident[:12]}"
    end = max((e["data_offsets"][1] for n, e in head.items() if n != "__metadata__"), default=0)
    if os.path.getsize(path) != base + end:
        return f"size {os.path.getsize(path)} != {base + end}"
    return None


def ensure(model_dir: str, *, log: Callable[[str], Any] = print, threads: Optional[int] = None) -> str:
    """The cache file of ``model_dir``: checked, built when absent or foreign. One builder at a time (file lock) -- the ranks that boot
    beside it wait for it and take its file."""
    out = cache_path(model_dir)
    ident = identity(model_dir)
    why = _valid(out, ident)
    if why is None:
        return out
    try:
        os.makedirs(os.path.dirname(out), exist_ok=True)
        lk = open(out + ".lock", "w")
    except OSError as exc:                           # a read-only model mount (the server's): the cache is built BEFORE the boot
        raise Exl3DenseError(f"{MARK} cache {out}: {why}, and it cannot be built here ({type(exc).__name__}: {exc}) -- build it once where "
                             f"the model directory is writable (exl3_dense.ensure(<model dir>)), then boot") from exc
    with lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            why = _valid(out, ident)                 # another rank built it while this one waited
            if why is not None:
                log(f"{MARK} cache {out}: {why} -- building")
                build(model_dir, out, threads=threads, log=log)
                again = _valid(out, ident)
                if again is not None:
                    raise Exl3DenseError(f"{out}: built, but {again}")
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN)
    return out


def attach(hf_folder: str, weight_files: Iterable[str], name_filter: Optional[Callable[[str], Any]],
           log: Callable[[str], Any] = print) -> Tuple[List[str], Optional[Callable[[str], Any]]]:
    """The loader's seam: for an EXL3 checkpoint -> (weight files + the dense cache, the composed name filter); else unchanged."""
    files = list(weight_files)
    if not is_exl3_dir(hf_folder):
        return files, name_filter
    cache = ensure(hf_folder, log=log)
    if cache not in files:
        files.append(cache)
    return files, compose_filter(name_filter, hf_folder)
