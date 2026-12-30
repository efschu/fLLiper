# SPDX-License-Identifier: Apache-2.0
"""formhp-hostfill-1028 FORMHP-OWED-ALLOC: names the eager allocations that keep the chunk room owed for good.

THE FINDING (28.10., line wip/formhp-hotfix-1027). Under the LANG load (six agents at 130-230k context, KV at the top stage
524288) the 5090 runs with a fraction of its host expert slots after the first long prefills, and never gets them back:

* formb147 d6d229eaa (``boot_..._1028_133018.D.log``): PDFLIP-VRAM-PEAK rank=0 before the first lend (KV already at
  524288) ``start_allocated_mib=35522 reserved_mib=36742 card_free_mib=1247``; after the lends
  ``start_allocated_mib=37213 reserved_mib=39172 card_free_mib=1211`` -- +1.7 GB allocated, +2.4 GB reserved for the rest of the
  boot, card free unchanged. The room's give-back pays only driver-free bytes above its keep: "card free 1294 MiB - keep 1296 ...
  pays no row back yet", ``owed_mib`` median 2366 -> slots/layer stay low, host_slots median 1206 at KV 524288.
* formb145 bd5bc7a8a: allocated 35339 -> 37050-37539 MiB, owed median 2806, host_slots median 739.
* formb129 b23e310d5 in the night (the bs6 LANG best 55.6 ms/round): allocated 35471 -> ~35900 MiB (+430),
  owed median 190, host_slots median 1474. The SAME image under today's load: 35584 -> 36740 MiB (+1.16 GB).

The keep is not the term (formb146 ran keep 1040 and still owed 1820 MiB): the card physically lost the bytes to torch
allocations born during the long prefills, and the free blocks the hand-back's empty_cache leaves are not credited
(``resident free blocks 0``; general cache left 667-1066 MiB). WHICH allocation grows is not in any log line.

THE INSTRUMENT (one shot per process, default ON -- FLLIPER_FORMHP_OWED_ALLOC):

* the first chunk-room LEND arms ``torch.cuda.memory._record_memory_history`` (python stacks, alloc context, bounded ring);
* the first time the room stays OWED >= ``OWED_MIN_MIB`` after a give-back, the live (active_allocated) blocks are summed by
  their first flliper frame (file:line function) and the largest sites are logged -- ``FORMHP-OWED-ALLOC site=... mib=...
  blocks=...`` -- the snapshot pickle goes to ``$FLLIPER_PDFLIP_EVIDENCE_DIR/formhp-owed-alloc-<pid>.pickle`` (readable with
  devtools memsnapshot_analyze), and the recording stops;
* no owed room within ``WINDOW_S`` after arming: the recording stops without a dump (its cost ends there).

Never raises; a failure is named once and the instrument stays off.

formhp-handbacktick-1030 LEAN (default; FLLIPER_FORMHP_OWED_ALLOC_FULL=1 = the old form): ``enabled="state"``,
``context="state"``, python stacks -- the allocator keeps the stack of every LIVE block (what ``summarize`` and ``pin_lines``
read, and the dump pickle's active blocks) but no alloc/free history ring. The full form's ring of 200000 entries made every
allocator snapshot pay its serialisation (formb205 bcf569c18: the chunk room's snapshot 3.6-4.4 ms before arming, 218-264 ms
after; formb206 12725d3289: 471 ms) and was never read here. The window is enforced at every lend and every full give-back as
well (``on_lend`` / ``on_back``): formb206 armed with no owed event after it and was still recording.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-OWED-ALLOC"
MIB = 1 << 20
#: an owed rest at least this large is what the dump explains (formb147: 2366 MiB median, the night's formb129: 190)
OWED_MIN_MIB = 512
#: the recording runs at most this long after the first lend (the lends of formb147 began 2.5 min after READY)
WINDOW_S = 600.0
#: allocation records the history ring keeps (each a python stack; bounded memory on the host)
MAX_ENTRIES = 200000
#: sites logged
TOP_SITES = 12

_STATE: Dict[str, Any] = {"armed": False, "done": False, "t_arm": None, "said_fail": False}


def _on() -> bool:
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_OWED_ALLOC.get())
    except Exception:  # noqa: BLE001 -- the env layer not up: the variable itself
        raw = str(os.environ.get("FLLIPER_FORMHP_OWED_ALLOC", "") or "").strip().lower()
        return not raw or raw not in ("0", "false", "off", "no")


def _full_on() -> bool:
    """formhp-handbacktick-1030 FLLIPER_FORMHP_OWED_ALLOC_FULL (default off): the old full recording (alloc/free ring)."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_OWED_ALLOC_FULL.get())
    except Exception:  # noqa: BLE001 -- the env layer not up: the variable itself
        raw = str(os.environ.get("FLLIPER_FORMHP_OWED_ALLOC_FULL", "") or "").strip().lower()
        return bool(raw) and raw not in ("0", "false", "off", "no")


def _arm_kwargs() -> Dict[str, Any]:
    """What ``_record_memory_history`` is armed with: LEAN = the live blocks' python stacks only (no ring); FULL = the old form."""
    if _full_on():
        return {"enabled": "all", "context": "alloc", "stacks": "python", "max_entries": MAX_ENTRIES}
    return {"enabled": "state", "context": "state", "stacks": "python"}


def _window_check(t: float) -> bool:
    """formhp-handbacktick-1030: stop an armed recording WINDOW_S after arming (at a lend, a full give-back or an owed rest
    below OWED_MIN_MIB -- before, only the last). Returns True when it stopped now."""
    if not _STATE["armed"] or _STATE["done"]:
        return False
    t_arm = t if _STATE["t_arm"] is None else float(_STATE["t_arm"])
    if t - t_arm < WINDOW_S:
        return False
    _stop()
    logger.info("%s no room stayed owed >= %d MiB within %.0f s of the first lend: recording stopped, no dump", MARK,
                OWED_MIN_MIB, WINDOW_S)
    return True


def _fail(what: str, e: BaseException) -> None:
    _STATE["done"] = True
    if not _STATE["said_fail"]:
        _STATE["said_fail"] = True
        logger.warning("%s %s failed: %s: %s (the instrument stays off for this process)", MARK, what, type(e).__name__, e)


def _memory():
    import torch

    return torch.cuda.memory


def on_lend(now: Optional[float] = None) -> bool:
    """A chunk room grew (lent host expert rows). The first one arms the allocation history (LEAN: the live blocks' stacks, no
    ring; FULL: the old ring); a later one past WINDOW_S stops it. Returns True when it armed."""
    t = time.monotonic() if now is None else float(now)
    if _STATE["armed"]:
        _window_check(t)
        return False
    if _STATE["done"] or not _on():
        return False
    kw = _arm_kwargs()
    try:
        _memory()._record_memory_history(**kw)
    except Exception as e:  # noqa: BLE001
        _fail("arming the allocation history", e)
        return False
    _STATE["armed"] = True
    _STATE["t_arm"] = t
    form = ("FULL: every allocation and free in a ring of %d" % MAX_ENTRIES) if kw["enabled"] == "all" else \
        "LEAN: the python stack of every live allocation, no history ring"
    logger.info("%s armed at the first chunk-room lend (%s) until the room stays owed >= %d MiB (dump + top sites) or %.0f s "
                "pass (no dump)", MARK, form, OWED_MIN_MIB, WINDOW_S)
    return True


def on_back(now: Optional[float] = None) -> bool:
    """formhp-handbacktick-1030: the room came back whole (nothing owed) -- the window check. Returns True when it stopped."""
    return _window_check(time.monotonic() if now is None else float(now))


def _stop() -> None:
    try:
        _memory()._record_memory_history(enabled=None)
    except Exception:  # noqa: BLE001 -- nothing more to stop
        pass
    _STATE["armed"] = False
    _STATE["done"] = True


def _site(frames: Sequence[Dict[str, Any]]) -> str:
    """The first flliper frame of an allocation's stack (else the first frame): ``file:line function``."""
    first = None
    for fr in frames or ():
        fn = str(fr.get("filename", ""))
        if first is None:
            first = fr
        if "/flliper/" in fn and "/formhp_owed_alloc.py" not in fn:
            first = fr
            break
    if first is None:
        return "<no stack>"
    fn = str(first.get("filename", "?"))
    cut = fn.rfind("/flliper/")  # the package dir, not a checkout named flliper above it
    return f"{fn[cut + 1:] if cut >= 0 else fn}:{int(first.get('line', 0) or 0)} {first.get('name', '?')}"


def summarize(snapshot: Dict[str, Any], top: int = TOP_SITES) -> List[Tuple[str, int, int]]:
    """``[(site, bytes, blocks)]`` of the live blocks in default-pool segments, largest first (graph / tag private pools are
    the captured graphs' own and are not what grows)."""
    acc: Dict[str, List[int]] = {}
    for seg in (snapshot or {}).get("segments", ()) or ():
        if tuple(seg.get("segment_pool_id", (0, 0)) or (0, 0)) != (0, 0):
            continue
        for b in seg.get("blocks", ()) or ():
            if b.get("state") != "active_allocated":
                continue
            s = _site(b.get("frames", ()))
            a = acc.setdefault(s, [0, 0])
            a[0] += int(b.get("size", 0) or 0)
            a[1] += 1
    out = sorted(((s, v[0], v[1]) for s, v in acc.items()), key=lambda t: -t[1])
    return out[: max(0, int(top))]


def _dump_path() -> str:
    base = str(os.environ.get("FLLIPER_PDFLIP_EVIDENCE_DIR", "") or "").strip() or "/tmp"
    return os.path.join(base, f"formhp-owed-alloc-{os.getpid()}.pickle")


def on_owed(owed_bytes: int, now: Optional[float] = None) -> Optional[List[Tuple[str, int, int]]]:
    """After a give-back: the room's rest still lent (owed). The first owed rest >= OWED_MIN_MIB dumps and names the live
    allocation sites; past WINDOW_S the recording stops without a dump. Returns the logged sites when it dumped."""
    if not _STATE["armed"] or _STATE["done"]:
        return None
    t = time.monotonic() if now is None else float(now)
    t_arm = t if _STATE["t_arm"] is None else float(_STATE["t_arm"])
    if int(owed_bytes) < OWED_MIN_MIB * MIB:
        _window_check(t)
        return None
    try:
        mem = _memory()
        snap = mem._snapshot()
        path = _dump_path()
        try:
            mem._dump_snapshot(path)
        except Exception:  # noqa: BLE001 -- the summary below still names the sites
            path = "-"
        sites = summarize(snap)
    except Exception as e:  # noqa: BLE001
        _stop()
        _fail("the owed-room dump", e)
        return None
    _stop()
    tot = sum(b for _s, b, _n in sites)
    logger.warning("%s the room stays owed %.0f MiB after a give-back %.0f s after the first lend; live allocations by first "
                   "flliper frame (top %d = %.0f MiB) follow, snapshot %s", MARK, int(owed_bytes) / MIB,
                   t - t_arm, len(sites), tot / MIB, path)
    for s, b, n in sites:
        logger.warning("%s site=%s mib=%.1f blocks=%d", MARK, s, b / MIB, n)
    try:
        for line in pin_lines(snap):
            logger.warning("%s %s", MARK, line)
    except Exception as e:  # noqa: BLE001 -- an instrument
        _fail("the pin summary", e)
    return sites


#: a segment counts as PINNED when its free blocks are at least this many MiB and its live blocks at most 1/8 of it
PIN_MIN_FREE_MIB = 64


def pin_lines(snapshot: Dict[str, Any], top: int = 8) -> List[str]:
    """formhp-latte-1029: segments whose free bytes a few small live blocks pin (empty_cache cannot return them) -- the
    general pool's split-free bytes by holder: stream, pool, segment / free MiB, the pinning block sizes and whether one is
    torch's cuBLAS workspace (formb182: five 256 MiB segments, each pinned by one 8519680-byte workspace = 992 MiB)."""
    try:
        import torch

        ws = int(torch._C._cuda_getCublasWorkspaceSize())
    except Exception:  # noqa: BLE001
        ws = 4096 * 1024 * 2 + 16 * 1024 * 8
    rows = []
    for seg in (snapshot or {}).get("segments", ()) or ():
        blocks = seg.get("blocks", ()) or ()
        act = [int(b.get("size", 0)) for b in blocks if b.get("state") == "active_allocated"]
        free = sum(int(b.get("size", 0)) for b in blocks if b.get("state") == "inactive")
        tot = int(seg.get("total_size", 0) or 0)
        if act and free >= PIN_MIN_FREE_MIB * MIB and sum(act) * 8 <= tot:
            rows.append((free, tot, act, seg.get("stream"), tuple(seg.get("segment_pool_id", (0, 0)) or (0, 0))))
    rows.sort(key=lambda r: -r[0])
    out = [f"PIN free={r[0] / MIB:.0f} MiB of a {r[1] / MIB:.0f} MiB segment stream={r[3]} pool={r[4]} pinned by "
           f"{len(r[2])} block(s) {','.join(f'{a / MIB:.2f}' for a in r[2][:4])} MiB"
           f"{' (cuBLAS workspace size)' if ws in r[2] else ''}" for r in rows[:top]]
    if rows:
        out.append(f"PIN total={sum(r[0] for r in rows) / MIB:.0f} MiB in {len(rows)} segment(s)")
    return out


def reset_for_tests() -> None:
    _STATE.update({"armed": False, "done": False, "t_arm": None, "said_fail": False})
