# SPDX-License-Identifier: Apache-2.0
"""formhp-planer-rig-1026 FORMHP-BOOT-MEASURE: the host card's prefill transient and allocator cache, MEASURED on the rig
that boots, and handed to the next plan of the same model on the same card.

WHY (finding 26.10.): the plan booked the prefill transient and the
allocator cache from boots of THIS rig (formb12 / formb20 / formb22 on an RTX 5090). Another card, another model or another
chunk size has other numbers. The PEAK instrument (``model_executor/vram_peak_window``) already reads, for every prefill
chunk of the host, ``peak_allocated - start_allocated`` (the chunk's transient) and ``reserved - allocated`` (the cache the
allocator keeps). This module keeps the worst of both per chunk size, keyed by what decides them -- the model (config +
index fingerprint), the card (NVML total MiB) and the seat count -- and the plan of the next boot books them as
``measured`` posts. Two chunk sizes measured give this rig's own per-row slope.

HOW THIS RELATES TO vLLM / sglang ``profile_run``: vLLM sizes its KV cache by running ONE dummy forward of
``max_num_batched_tokens`` before allocating the cache and reading ``torch.cuda.max_memory_allocated`` (``Worker.
determine_available_memory`` -> ``profile_run``); sglang's ``profile_max_num_token`` instead reads the free memory after the
weights and keeps ``mem_fraction_static``. Form B cannot run a forward before the plan: the plan decides how many experts
each card holds, and a forward needs the experts. So the first boot of a (model, card, seats) uses the named start value,
measures the real chunks exactly like vLLM's profile (peak allocator statistics around the forward), and every later boot
books the measurement. The store is that profile's result, kept across boots.

THE PASS POOL'S SHARE A ROW (qwen-1224): what a fresh-pool pass took a row, the worst of each of the last :data:`POOL_BOOTS` boots under ``"pool"`` of the same key. Before a boot has measured a wide pass of
its own the first one is priced at the largest of these (formhp_pfpool.arm_seed) instead of a figure measured once on kernels that are gone: 24.12.2026 the first prompt behind a start
was priced at October's 0.90 MiB a row, 10 090 MiB for 9 408 rows; the pass took 2 998.

WHAT SHORT PASSES TOOK (qwen-1224, FORMHP-TOOK-PRICE): the table of ``formhp_chunk_fit.TOOK`` of each of the last :data:`POOL_BOOTS` boots under ``"took"`` of the same key. Without it every start prices its first three
questions of a width by the rules of before, and they borrow.

HOW LONG PROMPTS TAKE (FORMHP-PREFILL-TEMPO): of each size of prompt the middle one, tokens and milliseconds, of each of the last :data:`POOL_BOOTS` boots under ``"prefill"`` of the same key.

The file: ``FLLIPER_FORMHP_BOOT_MEASURE_FILE`` (default ``$FLLIPER_PDFLIP_EVIDENCE_DIR/formhp-boot-measure.json``); one JSON
object ``{key: {"rows": {"<rows>": {"transient_mib", "cache_mib", "boot", "t"}}, "pool": {"<boot>": {"mib_per_row", "rows", "t"}}, "took": {"<boot>": {"by": {"<rows>": [..]}, "t"}}, "prefill": the same form, "card_total_mib", "model"}}``. Written by the
host rank only, atomically (tmp + rename), and only when a chunk sets a new worst for its size.

WHO WRITES (nemochonk-1222): the tree's side thread (``formhp_round_side``), WRITE_AFTER_S after the first new worst, everything collected since in one go. The plan
reads the file at boot only; the scheduler's thread wrote it right after the pass, before the pass's first token went out: c11 at 40-80k, turns whose row count was new
to the store (nearly every real one: the store holds 2 000 row counts, 310 KB) had 41 ms after the pass, the others 27. A reader in this process sees what was collected.
"""

from __future__ import annotations

import hashlib
import logging
import os
import tempfile
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Tuple

import orjson

logger = logging.getLogger(__name__)

MARK = "FORMHP-BOOT-MEASURE"
#: the side thread's job, and how long it lets new worsts gather before it writes them
JOB, WRITE_AFTER_S = "boot-measure", 2.0
#: boots whose pool share is kept, and the narrowest pass that says something about a wide one (a narrow pass spreads its fixed part over few rows)
POOL_BOOTS, POOL_MIN_ROWS = 8, 2048


def store_path(env: Optional[Mapping[str, str]] = None) -> str:
    env = os.environ if env is None else env
    p = str(env.get("FLLIPER_FORMHP_BOOT_MEASURE_FILE", "") or "").strip()
    if p:
        return p
    base = str(env.get("FLLIPER_PDFLIP_EVIDENCE_DIR", "") or "").strip() or tempfile.gettempdir()
    return os.path.join(base, "formhp-boot-measure.json")


#: the files that IDENTIFY a checkpoint: the model description and the safetensors index, in the Hugging Face layout ...
IDENTITY_FILES_HF: Tuple[str, str] = ("config.json", "model.safetensors.index.json")
#: ... and in the Mistral layout (nemochonk-1219 (e5): ``params.json`` + ``consolidated.safetensors.index.json``, no ``config.json``)
IDENTITY_FILES_MISTRAL: Tuple[str, str] = ("params.json", "consolidated.safetensors.index.json")


def identity_files(model_dir: str) -> Tuple[str, ...]:
    """nemochonk-1219 (e5): the paths whose bytes identify the checkpoint at ``model_dir`` -- ONE answer for every store that keys by
    the model (this module's boot measure, FORMHP-TIER-COST, the VRAM ledger, the CPU tier store). A directory with a Hugging Face file
    is read EXACTLY as before (those two names, whichever exist: every key written so far stays bit-identical, whatever else lies
    beside them); only a directory with NEITHER takes the Mistral names. Before, such a checkpoint had no identity at all: Mistral
    Large 5, device 19.12.2026: ``no FORMHP-TIER-COST key (no checkpoint dir)`` (no cost recorder -> the CPU tier 'unmeasured' ->
    every cold row streamed), VRAM ledger key ``nomodel/32607-20480-20480MiB/...``, and the CPU tier store's key raised on the
    missing ``model.safetensors.index.json``."""
    for names in (IDENTITY_FILES_HF, IDENTITY_FILES_MISTRAL):
        got = tuple(p for p in (os.path.join(model_dir, n) for n in names) if os.path.isfile(p))
        if got:
            return got
    return ()


def index_file(model_dir: str) -> str:
    """The safetensors index of the checkpoint ('' = none): the Hugging Face name, else the Mistral one."""
    for n in (IDENTITY_FILES_HF[1], IDENTITY_FILES_MISTRAL[1]):
        p = os.path.join(model_dir, n)
        if os.path.isfile(p):
            return p
    return ""


def model_fingerprint(model_dir: str, experts: bool = True) -> str:
    """sha256 over the checkpoint's identity files (:func:`identity_files`: ``config.json`` + ``model.safetensors.index.json`` -- what
    the plan reads of the model; a Mistral-format checkpoint ``params.json`` + ``consolidated.safetensors.index.json``); '' if none.
    ``experts`` False: what is noted hangs on nothing but the model folder's own files, wherever the routed experts come from (the drafter's)."""
    h = hashlib.sha256()
    seen = False
    for path in identity_files(model_dir):
        try:
            with open(path, "rb") as fh:
                h.update(fh.read())
            seen = True
        except OSError:
            continue
    if seen and experts:
        from flliper.srt.layers.moe.gguf_layout import experts_files

        rows = experts_files(model_dir)
        if rows:                                             # (routed experts out of another folder: other sizes, other kernels, other times)
            h.update(repr(rows).encode())
    return h.hexdigest()[:16] if seen else ""


def key_of(model_fp: str, card_total_mib: int, seats: int) -> str:
    return f"{model_fp}/{int(card_total_mib)}MiB/{int(seats)}seats"


def _load(path: str) -> Dict[str, Any]:
    try:
        with open(path, "rb") as fh:
            got = orjson.loads(fh.read())
    except (OSError, ValueError):
        return {}
    return got if isinstance(got, dict) else {}


@dataclass(frozen=True)
class Measured:
    transient_mib: float
    cache_mib: float
    rows: int
    slope_mib_per_row: Optional[float]  # this rig's own, from two chunk sizes; None with one
    note: str


def lookup(key: str, rows: int, path: Optional[str] = None) -> Optional[Measured]:
    """The measurement for a ``rows``-row chunk: the entry at exactly ``rows``, else the largest measured size below it
    extrapolated with this rig's own slope (two sizes measured) -- None when nothing is measured for this key, or when a
    larger chunk would need a slope that only one measured size cannot give."""
    path = path or store_path()
    flush()
    ent = _load(path).get(key) or {}
    by = {int(r): v for r, v in (ent.get("rows") or {}).items() if isinstance(v, Mapping)}
    if not by:
        return None
    sizes = sorted(by)
    slope = None
    if len(sizes) >= 2:
        a, b = sizes[0], sizes[-1]
        slope = (float(by[b]["transient_mib"]) - float(by[a]["transient_mib"])) / float(b - a)
        slope = max(0.0, slope)
    if int(rows) in by:
        v = by[int(rows)]
        return Measured(float(v["transient_mib"]), float(v["cache_mib"]), int(rows), slope,
                        f"{MARK} {os.path.basename(path)} {key} rows={rows} boot={v.get('boot', '?')}")
    below = [s for s in sizes if s < int(rows)]
    base = below[-1] if below else None
    if base is None or slope is None:
        return None
    v = by[base]
    extra = slope * (int(rows) - base)
    return Measured(float(v["transient_mib"]) + extra, float(v["cache_mib"]) + extra, int(rows), slope,
                    f"{MARK} {os.path.basename(path)} {key} rows={base} + this rig's slope {slope:.4f} MiB/row x "
                    f"{int(rows) - base} rows")


_SEEN_MAX: Dict[Any, Any] = {}  # formhp-bootmeasure-memo-1102: (path, key, rows) -> the worst (transient, cache) this process saw, or found in the store
_PEND: Dict[Any, Dict[str, Any]] = {}  # (path, key, rows) -> {"t", "c", "boot", "model", "card"}: a new worst, not in the file yet
_PEND_POOL: Dict[Tuple[str, str, str], Dict[str, Any]] = {}  # (path, key, boot) -> this boot's worst pool share and its widest pass, not in the file yet
_POOL_SEEN: Dict[Tuple[str, str, str], Tuple[float, int]] = {}  # .. as far as this process has noted them
_PEND_TOOK: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {}  # (path, key, boot, table) -> what this boot's short passes took so far, how long its prompts take: not in the file yet
_LOCK, _WRITE = threading.Lock(), threading.Lock()  # the tables; one read-change-write of the file at a time


def _collect(key: str, rows: int, t: float, c: float, *, boot: str, model: str, card_total_mib: int, path: str) -> bool:
    """A chunk's pair goes to the next write when it is a new worst for its size; O(1), no file. The store only ever keeps the maximum, so a value at or below what this
    process saw (or found in the file) cannot change it (formb230t py-spy TP0: json.load under record() on EVERY one of 3262 chunks, almost all unchanged)."""
    k = (path, key, int(rows))
    with _LOCK:
        seen = _SEEN_MAX.get(k)
        if seen is not None and t <= seen[0] and c <= seen[1]:
            return False
        t, c = (t, c) if seen is None else (max(t, seen[0]), max(c, seen[1]))
        _SEEN_MAX[k] = (t, c)
        _PEND[k] = {"t": t, "c": c, "boot": boot, "model": model, "card": int(card_total_mib)}
    return True


def flush() -> List[Tuple[str, str, int]]:
    """Write what was collected (one read and one write a file) and name every size whose stored worst rose: their (path, key, rows). Any thread. What could not be
    written stays collected."""
    with _WRITE:
        with _LOCK:
            todo, pools, tooks = dict(_PEND), dict(_PEND_POOL), dict(_PEND_TOOK)
            _PEND.clear()
            _PEND_POOL.clear()
            _PEND_TOOK.clear()
        rose: List[Tuple[str, str, int]] = []
        for path in sorted({k[0] for k in todo} | {k[0] for k in pools} | {k[0] for k in tooks}):
            mine, shares = {k: v for k, v in todo.items() if k[0] == path}, {k: v for k, v in pools.items() if k[0] == path}
            data, lines = _load(path), {}
            told = [_put_pool(data, k[1], k[2], v) for k, v in shares.items()]
            tables = {k: v for k, v in tooks.items() if k[0] == path}
            told += [_put_took(data, *k[1:], v) for k, v in tables.items()]
            for k, v in mine.items():
                _p, key, rows = k
                ent = data.setdefault(key, {"rows": {}, "model": v["model"], "card_total_mib": v["card"]})
                cur = ent["rows"].get(str(rows)) or {}
                was = (float(cur.get("transient_mib", -1)), float(cur.get("cache_mib", -1)))
                t, c = max(v["t"], was[0]), max(v["c"], was[1])
                with _LOCK:                                         # an earlier boot's higher value: known from now on
                    seen = _SEEN_MAX.get(k, (t, c))
                    _SEEN_MAX[k] = (max(t, seen[0]), max(c, seen[1]))
                if (t, c) == was:
                    continue
                ent["rows"][str(rows)] = {"transient_mib": t, "cache_mib": c, "boot": v["boot"] or str(cur.get("boot", "")), "t": int(time.time())}
                lines[k] = f"{MARK} recorded key={key} rows={rows} transient_mib={v['t']:.0f} cache_mib={v['c']:.0f}"
            if not lines and not any(told):
                continue
            d = os.path.dirname(path) or "."
            try:
                os.makedirs(d, exist_ok=True)
                fd, tmp = tempfile.mkstemp(prefix=".formhp-boot-measure-", dir=d)
                with os.fdopen(fd, "wb") as fh:
                    fh.write(orjson.dumps(data, option=orjson.OPT_INDENT_2 | orjson.OPT_SORT_KEYS))
                os.replace(tmp, path)
            except OSError as exc:
                logger.warning("%s: store %s not written: %s", MARK, path, exc)
                with _LOCK:
                    for k, v in mine.items():
                        _PEND.setdefault(k, v)                      # a newer worst collected meanwhile holds this one
                    for k, v in shares.items():
                        _PEND_POOL.setdefault(k, v)
                    for k, v in tables.items():
                        _PEND_TOOK.setdefault(k, v)
                continue
            for line in [*lines.values(), *filter(None, told)]:
                logger.info(line)
            rose += lines
        return rose


def record(key: str, rows: int, transient_mib: float, cache_mib: float, *, boot: str = "", model: str = "",
           card_total_mib: int = 0, path: Optional[str] = None) -> bool:
    """Keep the worst transient and cache of a ``rows``-row chunk, in the file when this returns; True when the store changed."""
    path = path or store_path()
    return _collect(key, int(rows), float(transient_mib), float(cache_mib), boot=boot, model=model, card_total_mib=card_total_mib,
                    path=path) and (path, key, int(rows)) in flush()


# ------------------------------------------------------------------ the pass pool's share a row, boot by boot
def _put_pool(data: Dict[str, Any], key: str, boot: str, v: Mapping[str, Any]) -> str:
    """This boot's worst share and its widest pass into the store's object, the last POOL_BOOTS boots kept. -> the line, '' = nothing new."""
    ent = data.setdefault(key, {"rows": {}, "model": v["model"], "card_total_mib": v["card"]})
    by = ent.setdefault("pool", {})
    was = by.get(boot) or {}
    r, rows = max(float(v["mib_per_row"]), float(was.get("mib_per_row", 0.0))), max(int(v["rows"]), int(was.get("rows", 0)))
    if was and (r, rows) == (float(was["mib_per_row"]), int(was["rows"])):
        return ""
    by[boot] = {"mib_per_row": round(r, 4), "rows": rows, "t": int(time.time())}
    for old in sorted(by, key=lambda b: (int((by[b] or {}).get("t", 0)), b == boot))[:-POOL_BOOTS]:
        del by[old]
    return f"{MARK} recorded key={key} pool share {r:.4f} MiB a row, widest pass {rows} rows, boot {boot} ({len(by)} boot(s) kept)"


def note_pool(rows: int, mib: float) -> bool:
    """A prefill pass of this boot that began with an empty pool took ``mib`` beyond what is booked apart. O(1) here, the side thread writes. True = a new worst share or a wider pass."""
    key, rows, mib = _ACTIVE.get("key"), int(rows), float(mib)
    if not key or rows < POOL_MIN_ROWS or not mib > 0.0:
        return False
    k, r = (store_path(), key, str(_ACTIVE.get("boot") or f"started {_ACTIVE.get('t0', 0)}")), mib / rows
    with _LOCK:
        was = _POOL_SEEN.get(k, (0.0, 0))
        now = (max(r, was[0]), max(rows, was[1]))
        if now == was:
            return False
        _POOL_SEEN[k] = now
        _PEND_POOL[k] = {"mib_per_row": now[0], "rows": now[1], "model": str(_ACTIVE.get("model") or ""), "card": int(_ACTIVE.get("card_total_mib") or 0)}
    if not _side_job():
        flush()
    return True


def pool_share(key: str, path: Optional[str] = None) -> Optional[Tuple[float, int, str]]:
    """(the largest MiB a row, the widest pass, where from) of this model's last boots on this card; None = no boot has measured one."""
    path = path or store_path()
    flush()
    got = []
    for boot, v in ((_load(path).get(key) or {}).get("pool") or {}).items():
        try:
            r, rows = float(v["mib_per_row"]), int(v["rows"])
        except (KeyError, TypeError, ValueError):
            continue
        if r > 0.0 and r == r and r != float("inf") and rows > 0:
            got.append((r, rows, str(boot)))
    if not got:
        return None
    r, _rows, boot = max(got)
    return r, max(g[1] for g in got), f"{len(got)} boot(s) of {os.path.basename(path)}, the largest in {boot}"


# ------------------------------------------------------------------ what short passes took, and how long prompts take, boot by boot
_TABLES = {"took": "what short passes took", "prefill": "how long prompts take"}


def _put_took(data: Dict[str, Any], key: str, boot: str, table: str, v: Mapping[str, Any]) -> str:
    """This boot's table into the store's object, the last POOL_BOOTS boots kept. -> the line, '' = nothing new."""
    ent = data.setdefault(key, {"rows": {}, "model": v["model"], "card_total_mib": v["card"]})
    by = ent.setdefault(table, {})
    if (by.get(boot) or {}).get("by") == v["by"]:
        return ""
    by[boot] = {"by": v["by"], "t": int(time.time())}
    for old in sorted(by, key=lambda b: (int((by[b] or {}).get("t", 0)), b == boot))[:-POOL_BOOTS]:
        del by[old]
    return f"{MARK} recorded key={key} {_TABLES[table]}: {len(v['by'])} width(s), boot {boot} ({len(by)} boot(s) kept)"


def note_took(table: Mapping[int, Any]) -> bool:
    """What this boot's short passes took so far, whole (``formhp_chunk_fit.TOOK``). A copy here, the side thread writes. True = it will be."""
    return _note_table("took", table)


def note_prefill(table: Mapping[int, Tuple[int, float]]) -> bool:
    """How long this boot's prompts take, whole: size -> (tokens, seconds) (``formhp_prefill_tempo``). As :func:`note_took`."""
    return _note_table("prefill", {c: (n, 1e3 * s) for c, (n, s) in table.items()})


def _note_table(name: str, table: Mapping[int, Any]) -> bool:
    key = _ACTIVE.get("key")
    if not key or not table:
        return False
    k = (store_path(), key, str(_ACTIVE.get("boot") or f"started {_ACTIVE.get('t0', 0)}"), name)
    with _LOCK:
        _PEND_TOOK[k] = {"by": {str(int(e)): [int(x) for x in v] for e, v in table.items()}, "model": str(_ACTIVE.get("model") or ""), "card": int(_ACTIVE.get("card_total_mib") or 0)}
    if not _side_job():
        flush()
    return True


def took_table(key: str, width: int, path: Optional[str] = None) -> Tuple[Dict[int, List[int]], int]:
    """(the last boots' tables as one: per width the passes counted together, of every other figure the largest; how many boots). A row of another length than ``width`` figures is another version's: left out."""
    path = path or store_path()
    flush()
    out: Dict[int, List[int]] = {}
    boots = 0
    for v in ((_load(path).get(key) or {}).get("took") or {}).values():
        try:
            by = {int(e): [int(x) for x in t] for e, t in v["by"].items() if len(t) == int(width)}
        except (KeyError, TypeError, ValueError, AttributeError):
            continue
        if any(x < 0 for t in by.values() for x in t):
            continue
        boots += bool(by)
        for e, t in by.items():
            o = out.get(e)
            out[e] = list(t) if o is None else [o[0] + t[0], *(max(a, b) for a, b in zip(o[1:], t[1:]))]
    return out, boots


def prefill_table(key: str, path: Optional[str] = None) -> Dict[int, Tuple[int, float]]:
    """size -> (tokens, seconds) of the last boot that has measured this size; {} = none has."""
    path = path or store_path()
    flush()
    out: Dict[int, Tuple[int, float]] = {}
    boots = [v for v in ((_load(path).get(key) or {}).get("prefill") or {}).values() if isinstance(v, Mapping) and isinstance(v.get("by"), Mapping)]
    for v in sorted(boots, key=lambda b: int(b.get("t", 0))):
        for c, t in v["by"].items():
            try:
                n, ms = int(t[0]), float(t[1])
            except (TypeError, ValueError, IndexError):
                continue
            if n > 0 and ms > 0.0:
                out[int(c)] = (n, ms / 1e3)
    return out


def _tick(_state: Any) -> None:
    flush()                                                         # no result to hand back to the round


def _side_job() -> bool:
    """The write is the side thread's: registered once, then kicked. False = there is none (FLLIPER_FORMHP_ROUND_SIDE=0): the caller writes."""
    from flliper.srt import formhp_round_side as rs

    if not rs.enabled():
        return False
    if JOB not in rs.worker().jobs:
        rs.register(JOB, _tick, lambda _res: None, None, event_only=True)
    rs.kick(JOB, after_s=WRITE_AFTER_S)
    return True


# ------------------------------------------------------------------ the boot side (host rank, after the plan)
_ACTIVE: Dict[str, Any] = {}


def arm(key: str, *, chunk_rows: int, boot: str = "", model: str = "", card_total_mib: int = 0) -> None:
    """Called by the plan on the host rank: from now on every prefill chunk's PEAK window is recorded under ``key``."""
    _ACTIVE.clear()
    _ACTIVE.update(key=key, chunk_rows=int(chunk_rows), boot=boot, model=model, card_total_mib=int(card_total_mib), t0=int(time.time()))


def armed_key() -> Optional[str]:
    return _ACTIVE.get("key")


def on_chunk(rows: int, peak_alloc: Optional[int], start_alloc: Optional[int],
             peak_reserved: Optional[int]) -> Optional[str]:
    """The PEAK instrument's chunk window on the host (bytes in, MiB stored): transient = peak_allocated - start_allocated
    (what the chunk allocates and frees), cache = peak_reserved - peak_allocated (what the allocator holds above the
    allocation at that moment: the load leftover and the fragments). Their sum is ``peak_reserved - start_allocated`` --
    exactly what the card needs above the steady state for this chunk, the quantity vLLM's profile_run reads.
    Returns a line when it was a new worst for its size (the side thread writes and logs it), else None."""
    key = _ACTIVE.get("key")
    if not key or rows <= 0 or None in (peak_alloc, start_alloc, peak_reserved):
        return None
    mib = float(1 << 20)
    t = max(0.0, (int(peak_alloc) - int(start_alloc)) / mib)
    c = max(0.0, (int(peak_reserved) - int(peak_alloc)) / mib)
    # a chunk below the boot's chunk size is recorded under its own size (two sizes give this rig's slope)
    if not _collect(key, int(rows), t, c, boot=str(_ACTIVE.get("boot") or ""), model=str(_ACTIVE.get("model") or ""),
                    card_total_mib=int(_ACTIVE.get("card_total_mib") or 0), path=store_path()):
        return None
    if not _side_job():
        flush()
    return f"{MARK} new worst key={key} rows={int(rows)} transient_mib={t:.0f} cache_mib={c:.0f}"


def plan_seed_note(key: str, rows: int) -> str:
    return (f"{MARK}: no measurement yet for {key} at {int(rows)} rows -- this boot plans with the named start value and "
            "measures its chunks; the next boot of this model on this card books them")


def post_mib(key: str, rows: int, path: Optional[str] = None) -> Optional[Tuple[float, str]]:
    """(transient + cache MiB the host must keep for a ``rows``-row chunk, note) or None (nothing measured)."""
    m = lookup(key, rows, path)
    if m is None:
        return None
    return m.transient_mib + m.cache_mib, m.note
