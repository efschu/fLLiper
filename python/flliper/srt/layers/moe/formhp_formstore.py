# SPDX-License-Identifier: Apache-2.0
"""formhp_formstore -- FORM COPIES of the experts: each expert in the byte form of the card family that computes it, precomputed ONCE on the
NVMe (a form file) with an 8-GiB-class ring of the most recently used records in pinned host RAM in front of it.

Why (measured the same day, ``devtools/v100land_bench_1117.py``): a V100 LAND converted every incoming expert Marlin payload ->
checkpoint form -> 1Cat form on the card (173 kernel launches, ~1 ms of GPU work an expert) and reached 0.83 / 1.0 GB/s on an idle card against
a bus of 3.3 (x4) / 13.3 (x16) GB/s -- 0.31 / 0.59 GB/s in production beside the decode. The weights never change, so the converted bytes of an
expert never go stale: converting them once and keeping them turns every later landing into a plain H2D copy at bus speed.

(1) the form copies sit in a RING in host RAM (8 GiB in all, not every form of every expert), (2) behind it the
COMPLETE precomputed form files on the NVMe (variant ii; measured 3.3-3.4 GB/s random 2.7 MB reads with O_DIRECT against ~55 GB/s RAM, so the
ring stays in front of the file), (3) the 1Cat form first (the V100 legs), the Marlin form after.

FILE (one per form): bytes [0, HEADER_BYTES) = a JSON header (magic, version, form, geometry, the record's fields with their shapes / dtypes /
offsets, the record stride, the checkpoint fingerprint, the bad records); [HEADER_BYTES, data_off) = one uint32 crc32 per record (layer-major,
``layer * n_experts + expert``); records from ``data_off`` on, ``stride`` bytes each (a multiple of 4096, so O_DIRECT reads land page-aligned).
A record whose expert failed the card's own check at the build is named in ``bad`` and never served (the caller lands it the old way).

STANDALONE (os / json / mmap / threading / zlib / ctypes / torch): the V100 member imports it as part of flliper, the builder runs under ``nvv``.
"""
from __future__ import annotations

import collections
import ctypes
import hashlib
import itertools
import json
import math
import mmap
import os
import struct
import sys
import threading
import time
import weakref
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import torch

MAGIC = "FLLIPER-FORMSTORE"
VERSION = 1
HEADER_BYTES = 1 << 20
PAGE = 4096
FORM_ONECAT = "1cat-nvfp4"
FORM_MARLIN = "marlin-nvfp4"


def marlin_form(fmt_name: str = "nvfp4", descriptor_key: str = "") -> str:
    """nemochonk-1219 (e4): the FORM name of the Marlin record of an expert format -- ``marlin-nvfp4`` for the line format (every file
    built so far), ``marlin-<entry>-<descriptor key, file-name safe>`` for any other format with a Marlin arena (the record is the
    host's swap payload of ITS arena block; the header's geometry and the checkpoint fingerprint are checked as ever). A file of one
    format is never opened as another's: the form is part of the name and of the header."""
    if str(fmt_name) == "nvfp4":
        return FORM_MARLIN
    key = "".join(c if (c.isalnum() or c in ".-") else "_" for c in str(descriptor_key))
    return f"marlin-{fmt_name}-{key}" if key else f"marlin-{fmt_name}"


#: formhp-exl3-1121: the host's swap payload records of an expert format whose arena rows ARE the checkpoint's bytes (ONE form for every
#: card family -- the 5090, the 3080s and the V100s load the same record): ``payload-<format>``
FORM_PAYLOAD_EXL3 = "payload-exl3"
FORM_PAYLOAD_GGUF = "payload-gguf"
_HOST_FORMS = {"exl3": FORM_PAYLOAD_EXL3, "gguf": FORM_PAYLOAD_GGUF}
#: these have no file of their own: where the checkpoint has an expert's bytes is read from its headers at every start (:func:`gguf_index`). Nothing to prepare, nothing that can be of another version
NO_FILE = (FORM_PAYLOAD_GGUF,)
#: ``FLLIPER_FORMHP_FORMSTORE`` (default ON; 0 = no form copies, every LAND converts as before -- bisect only)
ENV_ON = "FLLIPER_FORMHP_FORMSTORE"
#: MiB of pinned host RAM for the 1Cat ring of ONE V100 member process (two members x 2048 + the host's Marlin ring 4096 = the 8 GiB of 17.11.)
ENV_ONECAT_MIB = "FLLIPER_FORMHP_FORMSTORE_1CAT_MIB"
ONECAT_MIB_DEFAULT = 2048
#: MiB of pinned host RAM for the MARLIN ring of ONE V100 member process (its PREPARE copies a record into the UP slot)
ENV_MARLIN_MIB = "FLLIPER_FORMHP_FORMSTORE_MARLIN_MIB"
MARLIN_MIB_DEFAULT = 1024
#: parallel O_DIRECT readers of one batch of ring misses (measured 17.11.: 1 reader 2.6 GB/s, 2-8 readers 3.3-3.4 GB/s)
ENV_READERS = "FLLIPER_FORMHP_FORMSTORE_READERS"
READERS_DEFAULT = 4
#: crc check of a record read from the NVMe: "all", "sample" (every 64th read, default) or "off"
ENV_VERIFY = "FLLIPER_FORMHP_FORMSTORE_VERIFY"
FORMCACHE_DIR = ".formcache"
#: formhp-formstore-traffic-1129 (353): the stores of this process (weak) and the switch of their traffic line. Z1E03 (730bab4c22) 29.11.: what
#: a ring reads from the form FILE is counted for the PF2b stream alone ("5090 stream records by source ... the file reader 0 (0 %)", "READY: 714
#: record(s) ... are read into it in the background") -- the decode's swaps, the fills and the hand-backs read through the same ring and nothing
#: says how many records they took from the NVMe. The host RAM question (no NVMe in operation, the ring sized to the need) cannot be
#: answered without that number: a ring 2100 slots above the episode's need reads 13-135 records an episode in steady state, 420-714 after a
#: pause with decode in between -- the slack is what the other traffic lives in. ``FLLIPER_FORMHP_FORMSTORE_TRAFFIC`` (default ON; 0 = no line).
ENV_TRAFFIC = "FLLIPER_FORMHP_FORMSTORE_TRAFFIC"
TRAFFIC_MARKER = "FORMHP-FORMSTORE-TRAFFIC"
_STORES: "weakref.WeakSet[Any]" = weakref.WeakSet()
#: the counters the traffic line shows as a difference to its last call
TRAFFIC_KEYS = ("hits", "misses", "read_bytes", "read_ms", "prefetched", "prefetch_hits", "buffered", "evicted", "puts", "busy_waits")


def onecat_ring_mib(card_name: Optional[str] = None) -> int:
    """formhp-onecat-ringsize-1129 (354): the 1Cat ring MiB of ONE V100 member process. ``FLLIPER_FORMHP_FORMSTORE_1CAT_MIB`` is a plain number (every
    member, as before) or ``name:mib,name:mib`` by the card's NAME (as FLLIPER_FORMHP_V100_STAGE_MIB: v100a = the x16 card, v100b = the x4 card;
    a card the list does not name, or a broken entry, takes the default 2048).

    Why per card. Z1E04 (d727d8726a) 29.11., 12 layer-bound episodes, the (353) traffic lines: both members had 775 slots (2046 MiB).
    v100a's tail residents yield for every episode and come home from their form copies ("YIELD HOME: 1171 resident(s) of 38 layer(s)", 1203 of 37) --
    1200 records through 775 slots: "given from the ring 1055, read from the FILE 1765 = 4661 MiB at 0.75 GB/s (in the background 1617 ...; background
    reads a get then used 1050)" a minute, 21 608 records = 55.7 GiB from the NVMe in 12 minutes. v100b's layer stands whole and nothing yields: 449
    records given in the whole boot, silent after its fill. The same host RAM, laid where the need is, reads nothing in steady state."""
    raw = str(os.environ.get(ENV_ONECAT_MIB, "") or "").strip()
    if not raw:
        return ONECAT_MIB_DEFAULT
    if ":" not in raw:
        try:
            return max(1, int(float(raw)))
        except ValueError:
            return ONECAT_MIB_DEFAULT
    for part in raw.split(","):
        k, _, v = part.partition(":")
        if card_name is not None and k.strip() == str(card_name):
            try:
                return max(1, int(float(v)))
            except ValueError:
                return ONECAT_MIB_DEFAULT
    return ONECAT_MIB_DEFAULT


#: formhp-ring-again-1129 (356): ``FLLIPER_FORMHP_FORMSTORE_TOUCH_AGAIN`` (default ON; 0 = the plain least-recently-used order as before).
#: The ring evicts the record that was USED longest ago. A layer-bound episode uses its three sets at three moments -- the stage cards' fill
#: records at its start, the 5090's stream records piece by piece, the put-back's records at its end -- so when it is over its fill records are
#: the ring's OLDEST, although the next episode asks for them first. Whatever reads a record between two episodes (the decode's swaps, a room's
#: hand-back) takes its slot from exactly those; the next fill-ahead reads them back and takes ITS slots from the then-oldest: the stream records
#: of the lowest layers, which the take-over at the READY reads back in turn. Z1E03 / Z1E04 (29.11.): an episode needs 12 512-12 632 distinct
#: records, the ring has 14 735 slots and held 2111-2224 records the episode does not ask for -- and still "READY: 13 ... 714 record(s) ... are
#: read into it in the background" every episode, 205-1654 records a minute from the form file in steady state ((353) traffic line).
#: Here: every user of the ring that will ask for the same records AGAIN names them (``remember``), and at its episode's end makes them the
#: ring's newest (``touch_again``). The traffic in between then takes the slots of everything else first -- the ring's surplus is what it lives in.
ENV_AGAIN = "FLLIPER_FORMHP_FORMSTORE_TOUCH_AGAIN"


def again_on() -> bool:
    return str(os.environ.get(ENV_AGAIN, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def traffic_on() -> bool:
    return str(os.environ.get(ENV_TRAFFIC, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def traffic_lines(force: bool = False) -> List[str]:
    """(353) one line per store of this process whose counters moved since the last call (``force``: every store). Never raises."""
    out: List[str] = []
    if not traffic_on():
        return out
    try:
        stores = sorted(list(_STORES), key=lambda st: (str(getattr(st, "hdr", {}).get("form", "")), -int(getattr(st, "n_slots", 0))))
    except Exception:  # noqa: BLE001 -- an instrument
        return out
    for st in stores:
        try:
            ln = st.traffic(force=force)
        except Exception as exc:  # noqa: BLE001
            ln = f"{TRAFFIC_MARKER} unreadable: {type(exc).__name__}: {str(exc)[:120]}"
        if ln:
            out.append(ln)
    return out


class FormStoreError(RuntimeError):
    """A refusal by name: a file that does not belong to this checkpoint / geometry, a short read, a crc mismatch."""


class RingFull(FormStoreError, LookupError):
    """nemochonk-1220 (r1): every slot of the ring is held (handed out and not yet released, or being read in the background) -- no
    victim. A LookupError on purpose: the buffer-swap executor's launch takes it as a miss and comes back at its next boundary (the
    holds end when the cards answer); a get_many that raises it gave back every slot it had taken in that call. Before r1 this case
    raised a TypeError (no busy slot to wait for, formhp_formstore._victim) or synchronize() on a handed-out slot."""


# -- nemochonk-1220 (r1, ueber, PLAN nemochonk-flash-1220 §6) -------------------------------
#: ``FLLIPER_FORMHP_FORMSTORE_HOST_MARLIN_MIB`` -- an explicit MiB for the host's Marlin ring (as before); unset = the ring is sized from its NEED
ENV_HOST_MARLIN_MIB = "FLLIPER_FORMHP_FORMSTORE_HOST_MARLIN_MIB"
#: the need's terms (``ring_need``): the swap rate the ring serves (records a second), how long a record stays held (the NVMe read, the wait
#: for the next boundary, the copy) and the largest batch one caller asks at once; the ring holds at least 2 batches and rate x hold x safety
ENV_NEED_RATE = "FLLIPER_FORMHP_FORMSTORE_RING_RATE"          # records / s; default 43 = the heat exchange's measured pace (bufswap_exec probe note)
ENV_NEED_HOLD_S = "FLLIPER_FORMHP_FORMSTORE_RING_HOLD_S"      # s; default 0.5 (NVMe read ~1-3 ms + ring_wait to the next boundary + the copy)
ENV_NEED_BATCH = "FLLIPER_FORMHP_FORMSTORE_RING_BATCH"        # records; default 64 (the executor's held cap and the probe are cut to the ring)
ENV_NEED_SAFETY = "FLLIPER_FORMHP_FORMSTORE_RING_SAFETY"      # default 4
NEED_RATE_DEFAULT, NEED_HOLD_S_DEFAULT, NEED_BATCH_DEFAULT, NEED_SAFETY_DEFAULT = 43.0, 0.5, 64, 4.0


def _env_num(name: str, default: float) -> float:
    try:
        v = str(os.environ.get(name, "") or "").strip()
        return float(v) if v else float(default)
    except ValueError:
        return float(default)


def ring_need(stride: int, keep: int = 0) -> Tuple[int, int, str]:
    """nemochonk-1220 (r1): the host Marlin ring's size -> ``(MiB, slots, why)``. An explicit ``FLLIPER_FORMHP_FORMSTORE_HOST_MARLIN_MIB`` wins
    (as before). Unset: slots = max(2 x batch, ceil(rate x hold x safety)) -- the NVMe form file is the source of every move, the ring only
    holds what is in flight plus what the next boundaries take. Measured
    20.12.2026 (1-Mio.-Betrieb c20bfdd17a): the 10 GiB ring of before held NOTHING ("ring=0/3208", "loads_host=0
    loads_peer=0", "xchg_no_buffer=18984") -- 10 GiB of page-locked host RAM in /dev/shm and in both 3080 processes."""
    stride = max(1, int(stride))
    v = str(os.environ.get(ENV_HOST_MARLIN_MIB, "") or "").strip()
    if v:
        mib = int(float(v))
        return mib, max(2, (mib << 20) // stride), f"{ENV_HOST_MARLIN_MIB}={mib} (set)"
    rate = max(0.0, _env_num(ENV_NEED_RATE, NEED_RATE_DEFAULT))
    hold = max(0.0, _env_num(ENV_NEED_HOLD_S, NEED_HOLD_S_DEFAULT))
    batch = max(1, int(_env_num(ENV_NEED_BATCH, NEED_BATCH_DEFAULT)))
    safety = max(1.0, _env_num(ENV_NEED_SAFETY, NEED_SAFETY_DEFAULT))
    flow = int(math.ceil(rate * hold * safety))
    keep = max(0, int(keep))
    slots = max(2 * batch, flow, 2) + keep
    mib = int(math.ceil(slots * stride / float(1 << 20)))
    return mib, slots, (f"need: max(2 x batch {batch}, rate {rate:g}/s x hold {hold:g} s x safety {safety:g} = {flow})"
                        f"{f' + kept {keep}' if keep else ''} = {slots} slots x {stride} B")


def keep_records_at_boot() -> Tuple[int, str]:
    """nemochonk-1220 (r1b): records a boot holds in the ring ON PURPOSE, added to its need -- the prefill relief's records of the relieved seats
    (``formhp_pf_relief.keep_records()``, Linie v100: ONE STORE takes a relieved expert only when its record lies in the ring). 0 when nobody asks."""
    try:
        from flliper.srt.layers.moe import formhp_pf_relief as _pr

        fn = getattr(_pr, "keep_records", None)
        if fn is None:
            return 0, "no keeper"
        n = max(0, int(fn() or 0))
        return n, f"prefill relief keeps {n}"
    except Exception as exc:  # noqa: BLE001 -- not sized: nothing kept on purpose (named)
        return 0, f"keep not sized ({type(exc).__name__})"


def on() -> bool:
    return str(os.environ.get(ENV_ON, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def host_form(expert_format: Optional[str]) -> str:
    """The form name of the HOST's swap payload records in the boot's expert format: ``marlin-nvfp4`` as ever, ``payload-exl3`` / ``payload-gguf`` for an
    EXL3 / a GGUF checkpoint (a file of another format's records is another form: ``check_header`` refuses it by name)."""
    return _HOST_FORMS.get(str(expert_format or "").strip().lower(), FORM_MARLIN)


def one_form(expert_format: Optional[str]) -> bool:
    """True = the format has ONE record form for every card family (EXL3, GGUF: the arena rows of a 5090, a 3080 and a V100 are the same
    bytes), so a V100 loads the host ring's records and no 1Cat form file exists."""
    return str(expert_format or "").strip().lower() in _HOST_FORMS


def there(path: str, form: str) -> bool:
    """Has this checkpoint records of ``form``? (``path`` = :func:`default_path`)"""
    return bool(path) and (form in NO_FILE or os.path.exists(path))


def build_hint(expert_format: Optional[str], ckpt: str) -> str:
    """The command that builds the host form file of this boot's format (named in every 'not attached' line)."""
    f = str(expert_format or "").strip().lower()
    return f"python -m flliper.srt.layers.moe.formhp_formstore_build {ckpt} --form {f if f in _HOST_FORMS else 'marlin'}"


def _align(n: int, a: int = PAGE) -> int:
    return (int(n) + a - 1) // a * a


# ------------------------------------------------------------------------------------------------------------------- layout and header
def record_layout(fields: Mapping[str, Tuple[Sequence[int], torch.dtype]]) -> Tuple[List[Dict[str, Any]], int, int]:
    """``fields`` = {name: (shape of ONE expert's part, dtype)} in record order -> (field table, record bytes, stride). Each field starts
    64-byte aligned inside the record."""
    out: List[Dict[str, Any]] = []
    off = 0
    for name, (shape, dt) in fields.items():
        nb = int(torch.empty((), dtype=dt).element_size())
        for s in shape:
            nb *= int(s)
        off = _align(off, 64)
        out.append({"name": str(name), "shape": [int(s) for s in shape], "dtype": str(dt).replace("torch.", ""), "offset": off, "nbytes": nb})
        off += nb
    return out, off, _align(off)


def checkpoint_fingerprint(ckpt: str) -> str:
    """A content-free fingerprint of a checkpoint directory: the sorted (name, size) of its safetensors shards + the bytes of config.json.
    A form file built from another checkpoint (or a re-quantised one) carries another fingerprint and is refused."""
    h = hashlib.sha256()
    for n in sorted(os.listdir(ckpt)):
        if n.endswith(".safetensors"):
            h.update(f"{n}:{os.path.getsize(os.path.join(ckpt, n))};".encode())
    cfg = os.path.join(ckpt, "config.json")
    if os.path.exists(cfg):
        with open(cfg, "rb") as f:
            h.update(f.read())
    else:
        # nemochonk-1219 (e4): a checkpoint without config.json (Mistral format: params.json) -- its own description is part of the
        # fingerprint the same way (a checkpoint WITH config.json keeps the fingerprint it had)
        par = os.path.join(ckpt, "params.json")
        if os.path.exists(par):
            with open(par, "rb") as f:
                h.update(f.read())
    return h.hexdigest()[:24]


def default_path(ckpt: str, form: str, tag: str = "") -> str:
    """``<ckpt>/.formcache/<form><-tag>-v<VERSION>.bin`` -- inside the model directory, which the serving container mounts already."""
    return os.path.join(ckpt, FORMCACHE_DIR, f"{form}{('-' + tag) if tag else ''}-v{VERSION}.bin")


def make_header(form: str, geometry: Mapping[str, Any], fields: List[Dict[str, Any]], record_bytes: int, stride: int, n_layers: int,
                n_experts: int, fingerprint: str) -> Dict[str, Any]:
    crc_bytes = int(n_layers) * int(n_experts) * 4
    data_off = HEADER_BYTES + _align(crc_bytes, 1 << 20)
    return {"magic": MAGIC, "version": VERSION, "form": str(form), "geometry": dict(geometry), "fields": fields, "record_bytes": int(record_bytes),
            "stride": int(stride), "n_layers": int(n_layers), "n_experts": int(n_experts), "fingerprint": str(fingerprint),
            "crc_off": HEADER_BYTES, "data_off": int(data_off), "bad": [], "complete": False, "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def write_header(fd: int, hdr: Mapping[str, Any]) -> None:
    raw = json.dumps(hdr, sort_keys=True).encode()
    if len(raw) >= HEADER_BYTES:
        raise FormStoreError(f"form file header of {len(raw)} B does not fit {HEADER_BYTES} B (too many bad records named?)")
    os.pwrite(fd, raw + b"\0" * (HEADER_BYTES - len(raw)), 0)


def read_header(path: str) -> Dict[str, Any]:
    with open(path, "rb") as f:
        raw = f.read(HEADER_BYTES)
    try:
        hdr = json.loads(raw.split(b"\0", 1)[0].decode())
    except Exception as exc:  # noqa: BLE001
        raise FormStoreError(f"{path}: no readable form file header ({type(exc).__name__}: {exc})") from exc
    if hdr.get("magic") != MAGIC or int(hdr.get("version", -1)) != VERSION:
        raise FormStoreError(f"{path}: magic/version {hdr.get('magic')}/{hdr.get('version')} is not {MAGIC}/{VERSION}")
    return hdr


def check_header(hdr: Mapping[str, Any], form: str, geometry: Mapping[str, Any], fields: List[Dict[str, Any]], fingerprint: Optional[str],
                 require_complete: bool = True) -> Optional[str]:
    """None = the file serves this reader; else why not (named). ``require_complete`` False only for a measurement on a partial build."""
    if hdr.get("form") != form:
        return f"form {hdr.get('form')!r} is not {form!r}"
    if require_complete and not hdr.get("complete"):
        return "the build did not finish (complete=false)"
    for k, v in geometry.items():
        if hdr.get("geometry", {}).get(k) != v:
            return f"geometry {k}={hdr.get('geometry', {}).get(k)!r} is not {v!r}"
    if [(f["name"], f["shape"], f["dtype"]) for f in hdr.get("fields", [])] != [(f["name"], f["shape"], f["dtype"]) for f in fields]:
        return "the record's fields differ from this card's arena fields"
    if fingerprint is not None and hdr.get("fingerprint") != fingerprint:
        return f"checkpoint fingerprint {hdr.get('fingerprint')} is not this checkpoint's {fingerprint}"
    return None


# ------------------------------------------------------------------------------------------------------------------- page-aligned pinned memory
# nemochonk-1221 (pd-v100's finding):
# every block carries a finalizer. A block collected without release() hands its
# registration AND its mapping to the next safe point (_PB_PENDING) -- no CUDA call from inside a collection (a collection may run during a graph
# capture, where an unregister is not permitted), and the pages stay mapped and registered until then, so no new mapping can take the address in
# between. The safe points: a block is made (before its own registration) or released, never while the current stream captures. There the
# registration goes first, then the mapping (dropped, never closed: a tensor view still alive keeps the mapping until it goes -- unregistered already).
_PB_PENDING: List[Tuple[Dict[str, Any], Any]] = []
_PB_LOCK = threading.Lock()
PB_STATS: Dict[str, int] = {"collected": 0, "freed": 0, "unregistered": 0, "kept_mapped": 0, "deferred_capturing": 0}


def _pb_collected(st: Dict[str, Any], mm: Any) -> None:
    """The finalizer of a block collected without release(): to the next safe point (no CUDA call here)."""
    with _PB_LOCK:
        _PB_PENDING.append((st, mm))
        PB_STATS["collected"] += 1


def _capturing() -> bool:
    try:
        return bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
    except Exception:  # noqa: BLE001 -- no answer: treat as not capturing only without CUDA
        return bool(torch.cuda.is_available())


def drain_collected() -> int:
    """Unregister, then unmap every block collected without release() (a safe point: never while the current stream captures). -> blocks freed."""
    if not _PB_PENDING:
        return 0
    if _capturing():
        PB_STATS["deferred_capturing"] += 1
        return 0
    with _PB_LOCK:
        items = list(_PB_PENDING)
        _PB_PENDING.clear()
    n = len(items)
    while items:
        st, mm = items.pop()
        if st.get("pinned"):
            try:
                torch.cuda.cudart().cudaHostUnregister(int(st["ptr"]))
                PB_STATS["unregistered"] += 1
            except Exception:  # noqa: BLE001 -- the unmap below ends the pin with the mapping
                pass
            st["pinned"] = False
        # then the mapping: dropping the last reference unmaps it -- never mm.close() here: a tensor cut from the block (torch.frombuffer keeps the
        # mapping object, not a buffer lock) may still read it, and close() would unmap under it; the view's own end unmaps it (unregistered already)
        if sys.getrefcount(mm) > 2:
            PB_STATS["kept_mapped"] += 1
        del mm
        PB_STATS["freed"] += 1
    return n


class PinnedBlock:
    """An anonymous mmap (page-aligned by construction: O_DIRECT reads land in it) registered with CUDA as pinned memory when CUDA is up
    (``cudaHostRegister``), as a uint8 tensor. Without CUDA (CPU tests) the same memory, unpinned.

    formhp-buffer-swap-1119 S2a (the form rings are SHARED, every card copies out of them over its own link): with ``shm_path``
    the block is a file in shared memory (``/dev/shm``, MAP_SHARED) the creator keeps until :meth:`close` -- the other processes of the boot map the SAME
    pages by that path (:meth:`attach`) and pin them in their own CUDA context; nothing is copied between processes."""

    def __init__(self, nbytes: int, shm_path: Optional[str] = None):
        self.nbytes = int(nbytes)
        self.path = shm_path or ""
        self.owner = True
        if shm_path:
            fd = os.open(shm_path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
            try:
                os.ftruncate(fd, self.nbytes)
                self.mm = mmap.mmap(fd, self.nbytes, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE)
            finally:
                os.close(fd)
        else:
            self.mm = mmap.mmap(-1, self.nbytes, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
        self._finish()

    def _finish(self) -> None:
        drain_collected()                          # a collected block's address must be unregistered before this one may take it
        self.ptr = ctypes.addressof(ctypes.c_char.from_buffer(self.mm))
        self.t = torch.frombuffer(self.mm, dtype=torch.uint8)
        self.pinned = False
        self.pin_rc = 0
        self._st: Dict[str, Any] = {"ptr": int(self.ptr), "pinned": False}
        self._fin = weakref.finalize(self, _pb_collected, self._st, self.mm)
        self._fin.atexit = False                   # the process ends: the driver drops every registration (no CUDA call at exit)
        self._register()

    def _register(self) -> bool:
        """``cudaHostRegister`` of the mapping. -> pinned.

        formhp-pinclean-1201 (459): a refusal is NAMED and its code CLEARED (utils.cuda_tolerated -- the rule of formhp-va208-1026 that this
        call, older than the rule, never got). Z1E86 (552cdd8c90) 01.12., the first PF2b episode behind an agent load, the host at
        3.7 GiB available: "FORMHP-PF2B-DENSEFREE MIRROR: one page-locked block of 2641 MiB ... registered=False" -- no line said why, and the
        code stayed in the thread's last-error slot: the very next torch call on the card raised it from an unrelated place ("the 5090's
        stream block is not allocated at the stage's build (AcceleratorError: CUDA error: out of memory" with 15.7 GiB free on the card)."""
        if not torch.cuda.is_available():
            return False
        try:
            rc = torch.cuda.cudart().cudaHostRegister(self.ptr, self.nbytes, 1)   # portable: every context of this process may DMA from it
            rc = int(getattr(rc, "value", rc) if not isinstance(rc, tuple) else rc[0])
        except Exception:  # noqa: BLE001 -- no runtime call to be had: unpinned still works
            rc = -1
        self.pin_rc = rc
        self.pinned = rc == 0
        st = self.__dict__.get("_st")
        if st is not None:
            st["pinned"] = self.pinned
        if rc != 0:
            try:
                from flliper.srt.formhp_registered import refused
                from flliper.srt.utils import cuda_tolerated as _ct

                refused(f"the block {os.path.basename(self.path) or 'of this process'}", self.nbytes, rc,
                        _ct.tolerate(f"cudaHostRegister({self.nbytes >> 20} MiB block{' ' + os.path.basename(self.path) if self.path else ''})", rc,
                                     consequence="the block stays unpinned (pageable copies; PinnedBlock.repin asks again)", log=None))
            except Exception:  # noqa: BLE001 -- naming never fails the block
                pass
        return self.pinned

    def repin(self) -> bool:
        """(459) Ask for the registration again -- a block that could not be page-locked when it was made (the host was short) stays a
        pageable mapping for as long as nobody asks. -> pinned now. A no-op for a pinned or a released block."""
        if getattr(self, "pinned", False):
            return True
        if getattr(self, "t", None) is None:
            return False
        return self._register()

    @classmethod
    def attach(cls, shm_path: str, nbytes: int) -> "PinnedBlock":
        """formhp-buffer-swap-1119 S2a: map another process's shared block (a card's loader reads the host's form ring) and pin it in THIS process."""
        self = cls.__new__(cls)
        self.nbytes = int(nbytes)
        self.path = shm_path
        self.owner = False
        fd = os.open(shm_path, os.O_RDWR)
        try:
            if os.fstat(fd).st_size < self.nbytes:
                raise FormStoreError(f"{shm_path}: shared ring has {os.fstat(fd).st_size} B, the host named {self.nbytes}")
            self.mm = mmap.mmap(fd, self.nbytes, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE)
        finally:
            os.close(fd)
        self._finish()
        return self

    def close(self) -> None:
        """The creator unlinks its shared file (the mappings of the other processes stay valid until they unmap)."""
        if self.path and self.owner:
            try:
                os.unlink(self.path)
            except OSError:
                pass

    def release(self) -> bool:
        """formhp-pf2b-epbuf-1123 (69): give a TRANSIENT block back -- unregister it in this process's CUDA runtime, drop the tensor, unmap; the creator unlinks
        its file. For a block that lives for one PF2b episode (plan 0a); the form rings never call this. -> True
        when the pages are unmapped (False: a view of the block is still alive somewhere -- the mapping then stays until that view goes)."""
        if getattr(self, "pinned", False):
            try:
                torch.cuda.cudart().cudaHostUnregister(self.ptr)
            except Exception:  # noqa: BLE001 -- the unmap below ends the pin with the mapping
                pass
            self.pinned = False
        st = self.__dict__.get("_st")
        if st is not None:
            st["pinned"] = False
        fin = self.__dict__.get("_fin")
        if fin is not None:
            fin.detach()                           # released: nothing left for the collector (idempotent with the finalizer)
        self.close()
        self.t = None
        try:
            self.mm.close()
            ok = True
        except (BufferError, ValueError):
            ok = False
        drain_collected()
        return ok

    def view(self, off: int, n: int) -> memoryview:
        return memoryview(self.mm)[int(off):int(off) + int(n)]


# ------------------------------------------------------------------------------------------------------------------- the store
def checkpoint_extents(path: str, hdr: Mapping[str, Any]) -> List[Tuple[Tuple[int, int, int, int], ...]]:
    """formhp-422b-1222: ``[(fd, file offset, bytes, offset in the record), ...]`` per record (layer x n_experts + expert) of a form file that holds no records
    itself: ``<ckpt>/.formcache/<form>.bin`` beside the checkpoint whose tensors they are (EXL3: trellis / suh / svh of every projection). Every record
    (``hdr["extents"]``: ``fields`` = {arena field: [offset in the record, bytes]}, ``fill`` = [[offset, hex], ...]) must be complete and exactly that long -- anything else is refused by name."""
    from flliper.srt.model_loader import exl3_dense as xd

    ckpt = os.path.dirname(os.path.dirname(os.path.abspath(path)))
    L, E = int(hdr["n_layers"]), int(hdr["n_experts"])
    at = {n: (int(o), int(b)) for n, (o, b) in hdr["extents"]["fields"].items()}
    names = {"trellis": ("w13", "w2"), "suh": ("su13", "su2"), "svh": ("sv13", "sv2")}
    index = xd.expert_tensor_index(ckpt)
    ups = ("gate", "up") if any(k[2] == "gate" for k in index) else ("up",)
    fds: Dict[str, int] = {}
    out: List[Tuple[Tuple[int, int, int, int], ...]] = []
    for l in range(L):
        for e in range(E):
            rec = []
            for part, (first, second) in names.items():
                for field, projs in ((first, ups), (second, ("down",))):
                    off, nb = at[field]
                    for proj in projs:
                        hit = index.get((l, e, proj, part))
                        if hit is None or hit[2] * len(projs) != nb:
                            raise FormStoreError(f"{path}: layer {l} expert {e} {proj}.{part} is {hit and hit[2]} B in the checkpoint, the record's field "
                                                 f"{field} has {nb} B for {len(projs)} projection(s)")
                        fd = fds.get(hit[0])
                        if fd is None:
                            fd = fds[hit[0]] = os.open(hit[0], os.O_RDONLY)
                        rec.append((fd, int(hit[1]), int(hit[2]), off))
                        off += hit[2]
            out.append(tuple(sorted(rec, key=lambda r: (r[0], r[1]))))
    return out


@dataclass
class Index:
    """Records nobody has written down: the checkpoint's own tensors hold them. ``extents`` = :func:`checkpoint_extents`'; ``fill[layer]`` = [(place in the record, bytes)] that no tensor holds."""

    hdr: Dict[str, Any]
    extents: List[Tuple[Tuple[int, int, int, int], ...]]
    fill: List[List[Tuple[int, bytes]]]


def gguf_index(ckpt: str, codec: Any, geometry: Mapping[str, Any], fields: List[Dict[str, Any]], record_bytes: int, stride: int) -> Index:
    """The records of a GGUF checkpoint's experts as ``codec`` (the host's swap payload, of each layer its own) lays them out. A layer's record is as long as its ggml types make it; all lie one stride apart, the
    largest one's."""
    from flliper.srt.expfmt.loaders.gguf import open_checkpoint

    ck = open_checkpoint(ckpt)
    L, E = max(ck.layers) + 1, int(ck.num_experts)
    if sorted(ck.layers) != list(range(L)):
        raise FormStoreError(f"{ckpt}: routed experts on layers {sorted(ck.layers)[:4]}... are not 0..{L - 1}")
    fds: Dict[str, int] = {}
    extents, fill = [], []
    for l in range(L):
        c, runs, at = codec.for_layer(l), [], None
        for p, f in (("gate", "w13" if "w13" in codec.offsets else "w1"), ("up", "w13" if "w13" in codec.offsets else "w3"), ("down", "w2")):
            path, first, step, n = ck.run_of(l, p)
            at = at if p == "up" and f == "w13" else c.offsets[f][0]
            if at + n > sum(c.offsets[f]) or (p != "gate" or f != "w13") and at + n != sum(c.offsets[f]):
                raise FormStoreError(f"{ckpt}: layer {l}: {p} is {n} B an expert, the record's field {f} has {c.offsets[f][1]} B")
            if path not in fds:
                fds[path] = os.open(path, os.O_RDONLY)
            runs.append((fds[path], first, step, n, at))
            at += n
        extents += [tuple((fd, first + e * step, n, to) for fd, first, step, n, to in runs) for e in range(E)]
        rest = bytearray(int(c.exact_off) + 8)                   # the ggml types beside the bytes; two exact scales the format has not
        rest[c.offsets["tt"][0]:sum(c.offsets["tt"])] = struct.pack("<3i", *(int(t) for t in ck.types(l)))
        rest[c.exact_off:] = struct.pack("<2f", float("nan"), float("nan"))
        gaps, end = [], 0
        for a, n in sorted((to, n) for _fd, _first, _step, n, to in runs) + [(len(rest), 0)]:
            if a > end:
                gaps.append((end, bytes(rest[end:a])))
            end = a + n
        fill.append(gaps)
    hdr = make_header(FORM_PAYLOAD_GGUF, geometry, fields, record_bytes, stride, L, E, checkpoint_fingerprint(ckpt))
    hdr["complete"] = True
    return Index(hdr, extents, fill)


class FormStore:
    """``get(layer, expert)`` -> a uint8 tensor of the record (pinned host memory, valid until :meth:`done` is told the copy out of it finished
    or the caller's event completes). A ring hit costs nothing; a miss reads the record from the form file (O_DIRECT) into the ring slot of the
    least recently used record that no copy is reading any more. ``get_many`` reads the misses of one batch with parallel readers.

    Pinning a slot while a copy reads it: the caller passes the CUDA event recorded after its H2D (:meth:`release_after`); a slot whose event has
    not completed is never chosen as a victim (if every slot is busy the oldest event is waited for -- named in the stats)."""

    def __init__(self, path: str, ring_mib: int, *, form: str, geometry: Mapping[str, Any], fields: List[Dict[str, Any]],
                 fingerprint: Optional[str], readers: Optional[int] = None, log: Optional[Callable[[str], None]] = None, require_complete: bool = True,
                 shm_dir: Optional[str] = None, shm_path: Optional[str] = None, index: Optional[Index] = None):
        """``index``: the records are the checkpoint's own tensors and no file says where (:data:`NO_FILE`); ``path`` is then the name such a file would have, two folders below the checkpoint."""
        self.path = path
        self.log = log or (lambda s: None)
        self.hdr = read_header(path) if index is None else index.hdr
        why = check_header(self.hdr, form, geometry, fields, fingerprint, require_complete)
        if why:
            raise FormStoreError(f"{path}: {why}")
        self.stride = int(self.hdr["stride"])
        self.rec_bytes = int(self.hdr["record_bytes"])
        self.L, self.E = int(self.hdr["n_layers"]), int(self.hdr["n_experts"])
        self.data_off = int(self.hdr["data_off"])
        self.fields = list(self.hdr["fields"])
        #: formhp-422b-1222: the header names the CHECKPOINT as the holder of the records (a one-form format: a record's fields ARE checkpoint tensors) --
        #: no second copy of 142 GiB on the NVMe; ``_read_into`` gathers a record from its tensors' own places
        self.extents, self.fill = None, []
        if index is not None:
            self.extents, self.fill = index.extents, index.fill
        elif self.hdr.get("extents"):
            self.extents, self.fill = checkpoint_extents(path, self.hdr), [[(int(at), bytes.fromhex(raw)) for at, raw in self.hdr["extents"]["fill"]]] * self.L
        self.bad = frozenset((int(l), int(e)) for l, e in self.hdr.get("bad", []))
        if index is None:
            with open(path, "rb") as f:
                f.seek(int(self.hdr["crc_off"]))
                self.crc = memoryview(bytearray(f.read(self.L * self.E * 4))).cast("I")
        n_slots = max(2, (int(ring_mib) << 20) // self.stride)
        # formhp-buffer-swap-1119 S2a: ``shm_dir`` = the ring is a shared file there (the cards' loaders map it by ``ring_path``)
        if shm_path is None and shm_dir:   # ``shm_path`` = a fixed name the other processes derive themselves (formhp_bufswap_peer.paths_for)
            shm_path = os.path.join(shm_dir, f"formhp-ring-{form}-{os.getpid()}-{os.urandom(4).hex()}")
        self.ring = PinnedBlock(n_slots * self.stride, shm_path=shm_path)
        self.ring_path = self.ring.path
        self.n_slots = n_slots
        self.lru: "collections.OrderedDict[Tuple[int, int], int]" = collections.OrderedDict()   # key -> slot, oldest first
        self.slot_key: List[Optional[Tuple[int, int]]] = [None] * n_slots
        self.busy: Dict[int, Any] = {}          # slot -> who still needs it (:class:`_Held`), or the mark of the background read that fills it; nobody: no entry
        self.free_slots = list(range(n_slots - 1, -1, -1))
        self.inflight: Dict[Tuple[int, int], Any] = {}   # formhp-formprefetch-1117: key -> the Future of its background read (prefetch)
        self.prefetched: set = set()                      # ... and the prefetched keys no get has asked for yet (the hit counter)
        self.lock = threading.Lock()
        try:
            self.fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECT", 0)) if index is None else -1
            self.direct = bool(getattr(os, "O_DIRECT", 0))
        except OSError:   # a filesystem without O_DIRECT (tmpfs): buffered reads, said in the OPEN line
            self.fd = os.open(path, os.O_RDONLY)
            self.direct = False
        #: formhp-pf2b-vorrat-1123 (62): ``buffered_layers_fn() -> the layers whose records are read through the PAGE CACHE`` instead of O_DIRECT. None (the
        #: default, always outside a layer-bound PF2b episode) = every read O_DIRECT as before. Set and cleared by formhp_pf2b_exec for one episode: the layers
        #: its own reader warmed (formhp_pf2b_formdirect) are in the cache, the stage cards' rows that come back at the episode's end are read there.
        self.buffered_layers_fn: Optional[Callable[[], Any]] = None
        #: formhp-422b-1222: ``ram_source(key, extents of the record, address of the slot) -> filled?`` -- an expert that sits in the host's RAM (a CPU row)
        #: is copied from there, not read from the NVMe again (Basalt's promotion copies from its pinned RAM tier). None / False = the file.
        self.ram_source: Optional[Callable[[Tuple[int, int], Any, int], bool]] = None
        self._fd_buf: Optional[int] = None
        self.readers = int(readers if readers is not None else int(os.environ.get(ENV_READERS, READERS_DEFAULT) or READERS_DEFAULT))
        self.pool = ThreadPoolExecutor(max(1, self.readers), thread_name_prefix="formstore-read")
        # formhp-formprefetch-1117: the background reads have their OWN readers -- a get's miss never queues behind thousands of prefetches
        self.ppool = ThreadPoolExecutor(max(1, self.readers), thread_name_prefix="formstore-prefetch")
        self.verify = str(os.environ.get(ENV_VERIFY, "sample") or "sample").strip().lower()
        if self.extents is not None:
            self.verify, self.direct = "none (the checkpoint's own bytes)", False
        self.stats = {"hits": 0, "misses": 0, "bad": 0, "read_ms": 0.0, "read_bytes": 0, "busy_waits": 0, "crc_checked": 0, "evicted": 0, "puts": 0,
                      "prefetched": 0, "prefetch_hits": 0, "prefetch_waits": 0, "prefetch_failed": 0}
        #: formhp-central-1118 q: the keys evicted LAST (the experts a prefill room lent -- the hand-back reads them right after the prefill); set by ``set_keep``
        self.keep: frozenset = frozenset()
        #: (356) the record sets a user will ask for again, by the user's name (``remember``); ``touch_again`` makes them the ring's newest
        self._again: Dict[str, Tuple[Tuple[int, int], ...]] = {}
        self._again_sig: Tuple[Tuple[int, ...], frozenset] = ((), frozenset())      # (q5) their union, made once per set of notes
        #: (353) the counters at the last traffic line and its time
        self._traffic_last: Dict[str, float] = {}
        self._traffic_t = time.monotonic()
        self._traffic_said = False
        try:
            _STORES.add(self)
        except Exception:  # noqa: BLE001 -- an instrument
            pass
        self.log(f"FORMHP-FORMSTORE OPEN {form} {path}: ring {n_slots} records = {n_slots * self.stride >> 20} MiB pinned={int(self.ring.pinned)}, "
                 f"{self.L} layers x {self.E} experts, record {self.rec_bytes} B (stride {self.stride}), bad records {len(self.bad)}, readers {self.readers}, o_direct={int(self.direct)}, "
                 f"verify={self.verify} ({ENV_ON}=0 = off)")

    # -- slots ------------------------------------------------------------------------------------------------------------------
    def _slot_tensor(self, slot: int) -> torch.Tensor:
        return self.ring.t[slot * self.stride: slot * self.stride + self.rec_bytes]

    def _victim(self) -> int:
        """A slot for a new record: a free one, else the least recently used whose last copy completed (lock held).
        formhp-buffer-swap-1119 (P2B71: a prefill chunk took ~95 s -- py-spy TP0 in _victim: the buffer-swap's RemoteHolds (a card's load still
        reading the slot) sat at the LRU head and every call queried them all again): a busy slot this scan passes moves to the LRU end, so each held slot is
        visited once per ring turn, not once per record."""
        if self.free_slots:
            return self.free_slots.pop()
        passed: List[Tuple[int, int]] = []
        try:
            keep = self.keep
            if keep:   # formhp-central-1118 q: a record of a lent expert goes last
                for key, slot in self.lru.items():
                    if key in keep:
                        continue
                    ev = self.busy.get(slot)
                    if ev is None or (ev is not _NOT_DONE and ev is not _PREFETCHING and ev.query()):
                        self.busy.pop(slot, None)
                        del self.lru[key]
                        self.slot_key[slot] = None
                        self.prefetched.discard(key)
                        self.stats["evicted"] += 1
                        return slot
                    passed.append(key)
                passed = []      # the keep pass saw every key; the plain pass below starts over
            oldest_busy = None
            for key, slot in self.lru.items():
                ev = self.busy.get(slot)
                if ev is None or ev.query():
                    self.busy.pop(slot, None)
                    del self.lru[key]
                    self.slot_key[slot] = None
                    self.prefetched.discard(key)
                    self.stats["evicted"] += 1
                    return slot
                passed.append(key)
                # formhp-formprefetch-1117: a background read is no copy to wait for; nemochonk-1220 (r1): nor is a slot handed out and not released
                if oldest_busy is None and _only_copies(ev):
                    oldest_busy = (key, slot, ev)
        finally:
            for k in passed:
                if k in self.lru:
                    self.lru.move_to_end(k)
            self.stats["victim_passed"] = self.stats.get("victim_passed", 0) + len(passed)
        if oldest_busy is None:
            # nemochonk-1220 (r1): every slot is handed out (not released yet) or being read in the background -- nothing to wait for on THIS
            # thread; refused by name (the executor's launch takes it as a miss and comes back at its next boundary)
            self.stats["ring_full"] = int(self.stats.get("ring_full", 0)) + 1
            raise RingFull(f"FORMHP-FORMSTORE ring full: all {self.n_slots} slots held (handed out or being read) -- no victim")
        key, slot, ev = oldest_busy   # every slot is read by a copy in flight: wait for the oldest
        self.stats["busy_waits"] += 1
        ev.synchronize()
        self.busy.pop(slot, None)
        del self.lru[key]
        self.slot_key[slot] = None
        self.stats["evicted"] += 1
        return slot

    def _read_extents(self, key: Tuple[int, int], slot: int) -> None:
        """One record gathered from the checkpoint's shards (:func:`checkpoint_extents`), straight into the ring slot. The tensors are not page-aligned in
        a safetensors file: buffered reads, and the pages are handed back at once (the host's RAM holds the CPU experts)."""
        t0, base, got = time.perf_counter(), slot * self.stride, 0
        src = self.ram_source
        if src is not None and src(key, self.extents[key[0] * self.E + key[1]], int(self.ring.t.data_ptr()) + base):
            for at, b in self.fill[key[0]]:
                self.ring.view(base + at, len(b))[:] = b
            with self.lock:                                      # no file was read: not a miss of the file's counters
                self.stats["ram_reads"] = int(self.stats.get("ram_reads", 0)) + 1
                self.stats["ram_ms"] = float(self.stats.get("ram_ms", 0.0)) + (time.perf_counter() - t0) * 1e3
            return
        for fd, off, nb, at in self.extents[key[0] * self.E + key[1]]:
            done = 0
            while done < nb:
                n = os.preadv(fd, [self.ring.view(base + at + done, nb - done)], off + done)
                if n <= 0:
                    raise FormStoreError(f"{self.path}: short read of record (layer {key[0]}, expert {key[1]}) in the checkpoint: {done} of {nb} B")
                done += n
            os.posix_fadvise(fd, off, nb, os.POSIX_FADV_DONTNEED)
            got += nb
        for at, b in self.fill[key[0]]:              # the record's bytes no tensor holds (the exact-scale words of a format without scales)
            self.ring.view(base + at, len(b))[:] = b
        with self.lock:
            self.stats["read_ms"] += (time.perf_counter() - t0) * 1e3
            self.stats["read_bytes"] += got
            self.stats["misses"] += 1

    def _read_into(self, key: Tuple[int, int], slot: int) -> None:
        l, e = key
        if self.extents is not None:
            return self._read_extents(key, slot)
        off = self.data_off + (l * self.E + e) * self.stride
        t0 = time.perf_counter()
        fd = self.fd
        fn = self.buffered_layers_fn
        if fn is not None:          # (62) a warmed layer through the page cache -- only while an episode set the function; any doubt = O_DIRECT
            try:
                if int(l) in fn():
                    if self._fd_buf is None:
                        self._fd_buf = os.open(self.path, os.O_RDONLY)
                    fd = self._fd_buf
                    self.stats["buffered"] = int(self.stats.get("buffered", 0)) + 1
            except Exception:  # noqa: BLE001
                fd = self.fd
        n = os.preadv(fd, [self.ring.view(slot * self.stride, self.stride)], off)
        if n < self.rec_bytes:
            raise FormStoreError(f"{self.path}: short read of record (layer {l}, expert {e}): {n} of {self.rec_bytes} B")
        dt = (time.perf_counter() - t0) * 1e3
        with self.lock:
            self.stats["read_ms"] += dt
            self.stats["read_bytes"] += int(n)
            self.stats["misses"] += 1
            k = self.stats["misses"]
        if self.verify == "all" or (self.verify == "sample" and k % 64 == 1):
            got = zlib.crc32(self.ring.view(slot * self.stride, self.rec_bytes)) & 0xFFFFFFFF
            want = int(self.crc[l * self.E + e])
            with self.lock:
                self.stats["crc_checked"] += 1
            if got != want:
                raise FormStoreError(f"{self.path}: crc of record (layer {l}, expert {e}) is {got:08x}, the file names {want:08x}")

    # -- the API ----------------------------------------------------------------------------------------------------------------
    def has(self, layer: int, expert: int) -> bool:
        return (int(layer), int(expert)) not in self.bad and 0 <= int(layer) < self.L and 0 <= int(expert) < self.E

    def get_many(self, keys: Sequence[Tuple[int, int]]) -> List[Optional[torch.Tensor]]:
        """The records of ``keys`` (None for a bad / unknown one), the misses read in parallel. Each returned tensor stays valid until the
        caller's :meth:`release_after` event of that key completes -- the caller MUST call it (or :meth:`release_now`)."""
        out: List[Optional[torch.Tensor]] = [None] * len(keys)
        todo: List[Tuple[int, Tuple[int, int], int]] = []
        wait: List[Tuple[int, Any]] = []
        mine: Dict[Tuple[int, int], List[int]] = {}      # a record this call reads itself -> the further places of ``keys`` that ask for it
        with self.lock:
            taken: List[int] = []              # nemochonk-1220 (r1): the slots this call took, given back when the ring is full (RingFull)
            try:
                for i, (l, e) in enumerate(keys):
                    key = (int(l), int(e))
                    if not self.has(*key):
                        self.stats["bad"] += 1
                        continue
                    slot = self.lru.get(key)
                    if slot is not None:
                        self.lru.move_to_end(key)
                        self.stats["hits"] += 1
                        fut = self.inflight.get(key)
                        if key in mine:
                            mine[key].append(i)
                        elif fut is not None:
                            wait.append((i, fut))   # formhp-formprefetch-1117: its read (in the background, or another caller's) is still running -- wait for THAT read only
                        elif key in self.prefetched:
                            self.prefetched.discard(key)
                            self.stats["prefetch_hits"] += 1
                    else:
                        slot = self._victim()
                        self.lru[key] = slot
                        self.slot_key[slot] = key
                        todo.append((i, key, slot))
                        mine[key] = []
                    self._take(slot)              # held until release_after / release_now
                    taken.append(slot)
                    out[i] = self._slot_tensor(slot)
            except RingFull:
                for slot in taken:               # who else holds one of them keeps it
                    self._give_back(slot)
                for _i, key, slot in todo:       # the slots taken for reads that never started go back free
                    self.lru.pop(key, None)
                    self.slot_key[slot] = None
                    self.busy.pop(slot, None)
                    self.free_slots.append(slot)
                raise
            # formhp-1225: whoever asks for one of these records while it is being read waits for the read, as for a background one (:meth:`_victim` gave the slots, nobody else has them yet)
            futs = [self.pool.submit(self._read_asked, key, slot) for _i, key, slot in todo]
            for (_i, key, _slot), fut in zip(todo, futs):
                self.inflight[key] = fut
        for i, fut in wait:
            with self.lock:
                self.stats["prefetch_waits"] += 1
            try:
                fut.result()
            except Exception:  # noqa: BLE001 -- the read failed: the record is not served, its slot went back with the read
                out[i] = None
        if todo:
            err = None
            for f, (i, key, _slot) in zip(futs, todo):
                try:
                    f.result()
                except Exception as exc:  # noqa: BLE001 -- the record is not served; its slot went back with the read
                    err = err or exc
                    for j in (i, *mine[key]):
                        out[j] = None
            if err is not None:
                self.log(f"FORMHP-FORMSTORE read refused: {type(err).__name__}: {err} (those records land the old way)")
        return out

    def want(self, keys: Sequence[Tuple[int, int]]) -> int:
        """qwen-uebertrag-1223 (q5): ``keys`` shall lie in the ring. Those that do become its newest; the missing ones are read in the background, into slots
        of records NOBODY has announced: no kept one (``set_keep``), none a PF2b episode will ask for again (``remember``), none of ``keys``. -> reads
        started. For the prefill relief, whose records were here only when an episode had left them (formhp_pf_relief.refresh_ring)."""
        ks = [(int(l), int(e)) for l, e in keys]
        with self.lock:
            mv = self.lru.move_to_end
            miss = []
            for k in ks:
                if k in self.lru:
                    mv(k)
                elif self.has(*k):
                    miss.append(k)
            if not miss:
                return 0
            sig = tuple(id(v) for v in self._again.values())
            if sig != self._again_sig[0]:
                self._again_sig = (sig, frozenset().union(*self._again.values()))
            spare = self.keep.union(self._again_sig[1], ks)
        return self.prefetch(miss, limit=len(miss), spare=spare)

    def prefetch(self, keys: Sequence[Tuple[int, int]], limit: Optional[int] = None, spare: Optional[frozenset] = None) -> int:
        """formhp-formprefetch-1117: read the records of ``keys`` that are not in the ring into it IN THE BACKGROUND (the readers' pool; the caller never waits) --
        the experts a prefill room lends to the CPU, so the hand-back after the prefill copies them from pinned memory, not at NVMe speed (P2B19 0fcec8f8bf: the
        hand-back fill from a cold ring at 1.8-4 GB/s). At most ``limit`` (default: the ring minus 64 slots) per call; a slot a copy reads is never taken. Returns
        the number of reads started. A ``get_many`` of a key still being read waits for that read only. ``spare``: the records this call never evicts
        (None: the kept ones)."""
        cap = max(0, int(self.n_slots) - 64) if limit is None else max(0, int(limit))
        started = 0
        todo = [(int(l), int(e)) for l, e in keys]
        i = 0
        full = False
        while i < len(todo) and started < cap and not full:
            # formhp-ringvictim-1124 (99): the victims of a CHUNK of keys come from ONE walk over the LRU order. ``_victim_nowait`` walks it from the
            # oldest entry for every single key and steps over every kept one -- with a keep of 14 147 records (the PF2b episode's, (96)) each of the
            # 6159 reads of a take-over walked past ~10 000 kept entries: Z1C19 (b32fdb0c5c), py-spy on the scheduler thread: 5.3 s in
            # ``_victim_nowait`` under ``ring_prefetch`` at the READY ("ready_ms=24011" against ~12 000 before), and "pre=3358" ms of every episode
            # in the waves' ``ready_or_prefetch`` for the same reason. The same choice (the oldest not-kept slot no copy reads), the same lock; an
            # entry found busy is asked again at the next chunk.
            with self.lock:
                victims: Optional[List[Tuple[Tuple[int, int], int]]] = None
                vi = 0
                win = 0
                passed: set = set()
                for key in todo[i: i + PREFETCH_CHUNK]:
                    i += 1
                    if started >= cap:
                        break
                    if not self.has(*key) or key in self.lru:
                        continue
                    slot: Optional[int] = None
                    if self.free_slots:
                        slot = self.free_slots.pop()
                    else:
                        while slot is None:
                            if victims is None or vi >= len(victims):
                                # nemochonk-1219 (e19): the victims come from a WINDOW at the LRU's old end that grows x4 only while it yields none --
                                # the whole order was listed for every chunk, and the exchange asks one chunk of one or two keys per launch: device
                                # 20.12.2026 (ring 3 208 slots, free=0) xchg_ready_ms_sum=22845 of xchg_launch_ms_sum=45023. Same
                                # choice (the oldest not-kept slot no copy reads), same lock; entries found busy are passed for the rest of the chunk.
                                if victims is not None and win >= len(self.lru):
                                    break         # the whole order walked: no victim
                                win = VICTIM_WINDOW if victims is None else win * 4
                                keep = self.keep if spare is None else spare
                                victims = [(k, sl) for k, sl in itertools.islice(self.lru.items(), 0, win)
                                           if not (keep and k in keep) and k not in passed]
                                vi = 0
                                continue
                            k, sl = victims[vi]
                            vi += 1
                            if self.lru.get(k) != sl:
                                continue          # taken by this chunk before / gone
                            ev = self.busy.get(sl)
                            if ev is None or (ev is not _NOT_DONE and ev.query()):
                                self.busy.pop(sl, None)
                                del self.lru[k]
                                self.slot_key[sl] = None
                                self.prefetched.discard(k)
                                self.stats["evicted"] += 1
                                slot = sl
                            else:
                                passed.add(k)
                    if slot is None:
                        full = True   # every slot is read by a copy in flight / kept for a hand-back: no prefetch waits for one
                        break
                    self.lru[key] = slot
                    self.slot_key[slot] = key
                    self.busy[slot] = _PREFETCHING
                    fut = self.ppool.submit(self._prefetch_one, key, slot)
                    self.inflight[key] = fut
                    started += 1
        return started

    def ready_or_prefetch(self, keys: Sequence[Tuple[int, int]]) -> bool:
        """formhp-xchg-ringwait-1120: are the records of ``keys`` in the ring NOW (a :meth:`lease` / :meth:`get_many` of them reads no file)? Those that are not
        are read IN THE BACKGROUND (:meth:`prefetch`) and the answer is False -- the caller comes back at its next boundary instead of waiting for the read on
        its own thread. Measured P2B97 (6ad6be0be5) boot run: 21 479 card orders, 18.4 s in ``lease`` on the scheduler thread (0.86 ms each: the
        2.6 MiB ``preadv`` of the record + its wait), 8 040 loads onto the 5090 at 1.02 ms each -- 26.6 s of the exchange scans' 38.8 s.
        True also when a read could NOT be started (every slot held by a copy in flight): the caller's blocking read serves the record as before -- never a
        key that waits for good. A bad / unknown key: True (the lease names it)."""
        miss: List[Tuple[int, int]] = []
        with self.lock:
            for l, e in keys:
                key = (int(l), int(e))
                if not self.has(*key):
                    continue
                if key in self.inflight:
                    miss.append(key)          # its background read is still running
                elif key not in self.lru:
                    miss.append(key)
        if not miss:
            return True
        self.prefetch(miss, limit=len(miss))      # exactly these (the default cap keeps 64 slots back: a small ring would start none)
        with self.lock:
            waiting = sum(1 for k in miss if k in self.inflight)
            if waiting:
                self.stats["ready_waits"] = int(self.stats.get("ready_waits", 0)) + 1
                return False
            # nothing is being read: either the reads finished between the two looks (in the ring now) or none could start (no free slot).
            # nemochonk-1220 (r1): the second case is NOT ready -- before, True sent the caller into a blocking read on the scheduler thread
            # (or a RemoteHold spin of up to 5 s); now it comes back at its next boundary, counted (ready_full)
            if any(k not in self.lru for k in miss):
                self.stats["ready_full"] = int(self.stats.get("ready_full", 0)) + 1
                return False
            return True

    def in_ring(self, keys: Sequence[Tuple[int, int]]) -> bool:
        """formhp-coldring-1121: are ALL records of ``keys`` in the ring NOW and landed -- a :meth:`get_many` of them reads no file and waits for no read?
        A pure look under the lock: starts nothing, evicts nothing, counts nothing (unlike :meth:`ready_or_prefetch`, which answers True exactly when the
        ring overflows and no read can start). A key the file does not hold, one still being read in the background, an empty ``keys``: False / True as the
        loop finds them -- the caller takes its other source for anything that is not here."""
        with self.lock:
            for l, e in keys:
                key = (int(l), int(e))
                if key in self.inflight or key not in self.lru:
                    return False
        return True

    def notify_when_read(self, keys: Sequence[Tuple[int, int]], cb: Callable[[Tuple[int, int]], Any]) -> List[Tuple[int, int]]:
        """nemochonk-1219 (e19): ``cb(key)`` once the background read of each of ``keys`` ends (on the reader's thread; a read that already
        ended calls nothing). -> the keys whose read was still running (the caller waits for THOSE by event instead of asking again)."""
        got: List[Tuple[int, int]] = []
        with self.lock:
            futs = [((int(l), int(e)), self.inflight.get((int(l), int(e)))) for l, e in keys]
        for key, fut in futs:
            if fut is None:
                continue
            got.append(key)
            fut.add_done_callback(lambda _f, _k=key: cb(_k))
        return got

    def remember(self, part: str, keys: Any) -> int:
        """formhp-ring-again-1129 (356): ``keys`` are the records the user ``part`` will ask for AGAIN (an episode's "fill" / "stream" / "back"
        set); its last set is replaced. Only a note -- nothing is read, kept or moved here. -> records noted (0 with the switch off)."""
        if not again_on():
            return 0
        ks = tuple((int(k[0]), int(k[1])) for k in keys)
        self._again[str(part)] = ks
        return len(ks)

    def touch_again(self, order: Sequence[str] = ("back", "stream", "fill")) -> Tuple[int, int]:
        """formhp-ring-again-1129 (356): the remembered records that lie in the ring become its NEWEST, in the order the next episode can best lose
        them: the parts of ``order`` from first to last, every other part before them -- an eviction that does reach them takes what is asked for
        LAST first (the put-back's records, then the stream's highest layers; the fill's records and the stream's first layers stay longest).
        Moves entries of the LRU order only: no read, no eviction, nothing kept. -> (records remembered, of them in the ring)."""
        if not again_on() or not self._again:
            return 0, 0
        parts = [p for p in self._again if p not in order] + [p for p in order if p in self._again]
        seen: set = set()
        seq: List[Tuple[int, int]] = []
        for p in reversed(parts):          # the LAST part wins a record two parts name: it is touched with that part
            ks = self._again[p]
            if p == "stream":
                ks = tuple(sorted(ks, reverse=True))   # highest layer first = oldest of the part; layer 0 ends up newest
            fresh = [k for k in ks if k not in seen]
            seen.update(fresh)
            seq[:0] = fresh
        n = 0
        with self.lock:
            mv = self.lru.move_to_end
            lru = self.lru
            for k in seq:
                if k in lru:
                    mv(k)
                    n += 1
        self.stats["again_touched"] = int(self.stats.get("again_touched", 0)) + n
        return len(seq), n
    def ring_has(self, keys: Sequence[Tuple[int, int]]) -> List[bool]:
        """formhp-pfrelief-1121: per key -- is its record in the ring NOW and landed (:meth:`in_ring`'s look, one answer per key)? Starts nothing, evicts nothing,
        touches no LRU position."""
        with self.lock:
            return [((int(l), int(e)) in self.lru) and ((int(l), int(e)) not in self.inflight) for l, e in keys]

    def set_keep(self, keys: Any) -> None:
        """formhp-central-1118 q (P2B35 breit: the hand-back copy ran at 2.9 GB/s = NVMe -- a lend of 2254-3700 records in a 3102-slot ring, the prefetched lent
        records evicted by the other traffic before the hand-back read them): ``keys`` are evicted only after every other record."""
        self.keep = frozenset((int(k[0]), int(k[1])) for k in keys)

    def _victim_nowait(self, allow_keep: bool = True) -> Optional[int]:
        """:meth:`_victim` without the wait: None when every slot is held (lock held). A kept key goes only when no other slot can
        (``allow_keep`` False: never -- a prefetch of one lent record must not evict another)."""
        if self.free_slots:
            return self.free_slots.pop()
        keep = self.keep
        for key, slot in self.lru.items():
            if keep and key in keep:
                continue
            ev = self.busy.get(slot)
            if ev is None or (ev is not _NOT_DONE and ev.query()):
                self.busy.pop(slot, None)
                del self.lru[key]
                self.slot_key[slot] = None
                self.prefetched.discard(key)
                self.stats["evicted"] += 1
                return slot
        if not keep or not allow_keep:
            return None
        for key, slot in self.lru.items():
            ev = self.busy.get(slot)
            if ev is None or (ev is not _NOT_DONE and ev.query()):
                self.busy.pop(slot, None)
                del self.lru[key]
                self.slot_key[slot] = None
                self.prefetched.discard(key)
                self.stats["evicted"] += 1
                return slot
        return None

    def _read_asked(self, key: Tuple[int, int], slot: int) -> None:
        """The read of a record :meth:`get_many` was asked for. As with a background read its books are done before the future says so: whoever is told by it (:meth:`notify_when_read`) finds the record in the
        ring, or gone."""
        try:
            self._read_into(key, slot)
        except Exception:
            with self.lock:
                self.inflight.pop(key, None)
                self.lru.pop(key, None)
                self.slot_key[slot] = None
                self.busy.pop(slot, None)
                self.free_slots.append(slot)
            raise
        with self.lock:
            self.inflight.pop(key, None)

    def _prefetch_one(self, key: Tuple[int, int], slot: int) -> None:
        try:
            self._read_into(key, slot)
        except Exception as exc:  # noqa: BLE001 -- the slot goes back, the record is read again when asked
            with self.lock:
                self.inflight.pop(key, None)
                self.lru.pop(key, None)
                self.slot_key[slot] = None
                self.busy.pop(slot, None)       # who waits for this read gets no record
                self.free_slots.append(slot)
                self.stats["prefetch_failed"] += 1
            self.log(f"FORMHP-FORMSTORE prefetch read refused: {type(exc).__name__}: {exc}")
            raise
        with self.lock:
            self.inflight.pop(key, None)
            held = self.busy.get(slot)
            if held is _PREFETCHING:
                self.busy.pop(slot, None)
            elif isinstance(held, _Held):       # a get_many that waited for this read holds the slot: kept
                held.reading = False
                if held.query():
                    self.busy.pop(slot, None)
            self.prefetched.add(key)
            self.stats["prefetched"] += 1

    def get(self, layer: int, expert: int) -> Optional[torch.Tensor]:
        return self.get_many([(layer, expert)])[0]

    def _take(self, slot: int) -> None:
        """One more caller has the slot (lock held)."""
        held = self.busy.get(slot)
        if not isinstance(held, _Held):
            held = self.busy[slot] = _Held(reading=held is _PREFETCHING)
        held.out += 1

    def _give_back(self, slot: int, event: Any = None) -> None:
        """One caller is through with the slot, once ``event`` has passed if there is one (lock held). The others keep it."""
        held = self.busy.get(slot)
        if not isinstance(held, _Held):
            if event is None:
                return
            held = self.busy[slot] = _Held(reading=held is _PREFETCHING)
        held.out = max(0, held.out - 1)
        if event is not None:
            held.copies.append(event)
        if held.query():
            self.busy.pop(slot, None)

    def release_after(self, layer: int, expert: int, event: Any) -> None:
        """The copy out of (layer, expert)'s slot was queued; ``event`` completes when it finished reading. Once for each time :meth:`get_many` handed the record out: the slot is free when everybody who
        has it gave it back and every copy has passed (formhp-1225: with one mark a slot, the second who asked took the first one's, and the first to give back freed it for both)."""
        with self.lock:
            slot = self.lru.get((int(layer), int(expert)))
            if slot is not None:
                self._give_back(slot, event)

    def release_now(self, layer: int, expert: int) -> None:
        with self.lock:
            slot = self.lru.get((int(layer), int(expert)))
            if slot is not None:
                self._give_back(slot)

    def release_many(self, keys: Sequence[Tuple[int, int]], event: Any = None) -> None:
        """qwen-1226 (FORMHP-PASS-END): :meth:`release_after` for records that wait for the same copy (:meth:`release_now` without ``event``): the lock is taken once and each event asked once, not once a
        record. A wide pass gives some 6 500 back. ``keys`` as :meth:`get_many` took them."""
        gone: Dict[int, bool] = {}

        def passed(ev: Any) -> bool:
            got = gone.get(id(ev))
            if got is None:
                got = gone[id(ev)] = bool(ev.query())
            return got

        if event is not None and passed(event):
            event = None
        with self.lock:
            lru, busy = self.lru, self.busy
            for k in keys:
                slot = lru.get(k)
                if slot is None:
                    continue
                held = busy.get(slot)
                if not isinstance(held, _Held):
                    if event is None:
                        continue
                    held = busy[slot] = _Held(reading=held is _PREFETCHING)
                if held.out > 0:
                    held.out -= 1
                if held.copies:                 # (nobody makes an event the lock's holder could meet: an id in ``gone`` is never another one's)
                    held.copies = [ev for ev in held.copies if not passed(ev)]
                if event is not None:
                    held.copies.append(event)
                elif not (held.out or held.reading or held.copies):
                    del busy[slot]

    def handed_out(self) -> int:
        """Slots somebody has and has not given back yet."""
        with self.lock:
            return sum(1 for h in self.busy.values() if h is _NOT_DONE or getattr(h, "out", 0))

    def put(self, layer: int, expert: int, fill: Callable[[torch.Tensor], Any]) -> bool:
        """Put a record into the ring WITHOUT reading the file (an expert that leaves a card: its bytes are the record already). ``fill(dst)``
        writes the record into the pinned ``dst`` and returns the CUDA event of that copy (or None when it is complete). False = bad key."""
        key = (int(layer), int(expert))
        if not self.has(*key):
            return False
        with self.lock:
            if key in self.lru:
                self.lru.move_to_end(key)
                return True
            slot = self._victim()
            self.lru[key] = slot
            self.slot_key[slot] = key
            self._take(slot)
            dst = self._slot_tensor(slot)
        ev = fill(dst)
        with self.lock:
            self.stats["puts"] += 1
            self._give_back(slot, ev)
        return True

    def lease(self, keys: Sequence[Tuple[int, int]]) -> List[Optional[Tuple[int, int]]]:
        """formhp-buffer-swap-1119 S2a: the records of ``keys`` in the ring for a copy by ANOTHER process -> per key ``(byte offset in the shared ring,
        record bytes)`` or None (bad / unreadable). Each slot stays held until :meth:`hold` names the holder whose ``query()`` says the copy finished (the
        card's done board, :class:`formhp_bufswap_lanes.RemoteHold`) or :meth:`release_now`."""
        recs = self.get_many(keys)
        out: List[Optional[Tuple[int, int]]] = []
        with self.lock:
            for (l, e), r in zip(keys, recs):
                slot = self.lru.get((int(l), int(e))) if r is not None else None
                out.append(None if slot is None else (int(slot) * self.stride, self.rec_bytes))
        return out

    def hold(self, layer: int, expert: int, holder: Any) -> None:
        """formhp-buffer-swap-1119 S2a: the slot of (layer, expert) is read by ``holder`` (any object with ``query()`` / ``synchronize()``) -- never a victim before it
        says done. Same contract as :meth:`release_after` with a CUDA event."""
        self.release_after(layer, expert, holder)

    def views(self, rec: torch.Tensor) -> Dict[str, torch.Tensor]:
        """The record's fields as typed tensors over the same (pinned) bytes."""
        out = {}
        for f in self.fields:
            dt = getattr(torch, f["dtype"])
            out[f["name"]] = rec[f["offset"]: f["offset"] + f["nbytes"]].view(dt).view(*f["shape"])
        return out

    def traffic(self, force: bool = False) -> Optional[str]:
        """formhp-formstore-traffic-1129 (353): what this ring took from its file and what it gave out of pinned memory since the last call.
        None = nothing moved (and it spoke before). ``file reads`` = every record read from the form file: a get's miss, a background read
        (``prefetched``), a read through the page cache (``buffered``, the layers an episode's own reader warmed) -- the rest is O_DIRECT."""
        with self.lock:
            now = {k: float(self.stats.get(k, 0) or 0) for k in TRAFFIC_KEYS}
            in_ring, n_keep, n_fly, n_free = len(self.lru), len(self.keep), len(self.inflight), len(self.free_slots)
        last = self._traffic_last
        d = {k: now[k] - float(last.get(k, 0.0)) for k in TRAFFIC_KEYS}
        t = time.monotonic()
        if not force and self._traffic_said and not any(d[k] for k in ("hits", "misses", "evicted", "puts")):
            return None
        dt, self._traffic_t, self._traffic_last, self._traffic_said = t - self._traffic_t, t, now, True
        mib = float(1 << 20)
        rate = (d["read_bytes"] / 1e9) / (d["read_ms"] / 1e3) if d["read_ms"] > 0 else 0.0
        return (f"{TRAFFIC_MARKER} form={self.hdr['form']} pid={os.getpid()} ring={in_ring}/{self.n_slots} slots ({self.n_slots * self.stride / mib:.0f} MiB) "
                f"free={n_free} keep={n_keep} being_read={n_fly} | the last {dt:.0f} s: given from the ring {d['hits']:.0f}, read from the FILE {d['misses']:.0f} "
                f"= {d['read_bytes'] / mib:.0f} MiB at {rate:.2f} GB/s (in the background {d['prefetched']:.0f}, through the page cache {d['buffered']:.0f}; "
                f"background reads a get then used {d['prefetch_hits']:.0f}), evicted {d['evicted']:.0f}, written into it {d['puts']:.0f}, "
                f"waits for a held slot {d['busy_waits']:.0f} | since the open: given {now['hits']:.0f}, read from the file {now['misses']:.0f} "
                f"= {now['read_bytes'] / float(1 << 30):.1f} GiB, evicted {now['evicted']:.0f} ({ENV_TRAFFIC}=0 = no line; formhp-formstore-traffic-1129)")

    def line(self) -> str:
        s = self.stats
        n = s["hits"] + s["misses"]
        gbps = (s["read_bytes"] / 1e9) / (s["read_ms"] / 1e3) if s["read_ms"] > 0 else 0.0
        return (f"FORMHP-FORMSTORE {self.hdr['form']} hits={s['hits']} misses={s['misses']} hit_rate={(s['hits'] / n) if n else 0:.3f} puts={s['puts']} "
                f"evicted={s['evicted']} busy_waits={s['busy_waits']} bad={s['bad']} nvme_read_gbps={gbps:.2f} crc_checked={s['crc_checked']} "
                f"ring={len(self.lru)}/{self.n_slots}")


#: (99) keys of a :meth:`FormStore.prefetch` call served under one hold of the ring's lock (one walk over the LRU order for their victims)
PREFETCH_CHUNK = 256
#: nemochonk-1219 (e19): the first window of LRU entries a prefetch chunk looks for victims in (x4 while it yields none; see ``prefetch``)
VICTIM_WINDOW = 64


class _NotDone:
    """The placeholder event of a slot handed out and not yet released: never complete."""

    @staticmethod
    def query() -> bool:
        return False

    @staticmethod
    def synchronize() -> None:
        raise FormStoreError("a ring slot was handed out and never released (release_after / release_now missing): no copy to wait for")


_NOT_DONE = _NotDone()
_PREFETCHING = _NotDone()   # formhp-formprefetch-1117: a slot its background read fills (never a victim; the read's end clears only THIS mark)


class _Held:
    """Who still needs a slot of the ring: how many callers have it and have not given it back (``out``), the copies out of it that are on their way (``copies``, events), the background read that is still
    filling it (``reading``). Asked like an event: passed when nobody is left."""

    __slots__ = ("out", "copies", "reading")

    def __init__(self, reading: bool = False):
        self.out, self.copies, self.reading = 0, [], bool(reading)

    def query(self) -> bool:
        if self.out or self.reading:
            return False
        self.copies = [ev for ev in self.copies if not ev.query()]
        return not self.copies

    def synchronize(self) -> None:
        if self.out or self.reading:
            _NotDone.synchronize()
        for ev in self.copies:
            ev.synchronize()


def _only_copies(held: Any) -> bool:
    """Nothing but copies on their way: a thread may wait for it."""
    return held is not _NOT_DONE and held is not _PREFETCHING and not (isinstance(held, _Held) and (held.out or held.reading))
