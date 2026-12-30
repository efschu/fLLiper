# SPDX-License-Identifier: Apache-2.0
"""Form B peer detach (formhp-t, 25.10.2026): the peers leave the scheduler.

WHY
---
Until this module the two Form B peers (the 3080s) were full TP ranks
(``--rank-role host,worker,worker``, TP=3): each ran a Scheduler that mirrored
TP0, so every Form A host-path step still ran per decode round -- the request
broadcast, the draft-block / selector / accept broadcasts, the sharded
draft-head collectives, the HiCache CPU all_reduce and its storage-queue
agreement (formhp-q section 1: ~10.5-11 ms/round of scheduler path). Skipping
any of them on the host alone hangs the mirroring peers, so the cut has to be
symmetric: the peers stop being scheduler ranks.

WHAT
----
After model load and the Form B boot agreement (``construct_for_model_runner``,
moved here from the first forward to the end of the Scheduler's init) every
rank joins ONE more boot-time agreement, the DETACH AGREEMENT:

  * each rank declares (role, detach requested, draft head status); the
    verdict is a pure function of the gathered list, so every rank takes the
    same branch or every rank raises the same named refusal;
  * all ranks build single-rank twin groups collectively (the
    ``_DRAFT_WORLD`` construction of parallel_state, proven on boot weg2dk2);
  * the HOST collapses every multi-rank GroupCoordinator of its process IN
    PLACE onto the twin (``world_size == 1``, one-rank gloo/device groups):
    every captured reference -- scheduler, HiCache tree, SpecTpSync, model
    layers -- now sees a world of one, so every ``world_size == 1`` /
    ``tp_size != 1`` short-circuit in the tree fires. The scheduler's cached
    ``ps``, raw ProcessGroup handles and components are rebound (the phase
    cutover's step 3/4/4b shape, phase_flip_runtime.py). A guard on
    ``torch.distributed`` turns any LEFT-OVER call on an old multi-rank group
    into :class:`FormhpDetachedCollective` naming the call site -- a named
    refusal instead of a hang;
  * the PEERS send their init info and enter ``FormhpPeerRuntime.serve_forever``
    on the exchange (WP4; lockstep swaps already ride exchange control records,
    WP12): no scheduler loop, no collective, ever again.

LIVENESS (the detach board)
---------------------------
One small shared-memory file (single node by design, same tmpfs as the
host-staged exchange windows: ``FLLIPER_FORMHP_SHM_DIR``), one slot per rank:
pid, heartbeat sequence, heartbeat CLOCK_MONOTONIC ns, state, reason text.
Every rank runs a heartbeat thread. The host's :class:`PeerHealthMonitor`
names a peer that exited, errored, vanished (pid gone / zombie) or went
silent; the host's exchange spins ask the same board (``liveness`` hook), so a
window waiting on a dead peer fails within milliseconds BY NAME instead of
at its 10 s deadline. The peers' stop predicate reads the host's slot: a
shutdown request, a host pid that is gone, a host in ERROR/EXITED, or a host
heartbeat silent for ``FLLIPER_FORMHP_DETACH_HOST_TIMEOUT_S`` ends the serve
loop and the process.

DRAFT-HEAD SEAM (with wip/formhp-u-1025, merged)
------------------------------------------------
After the collapse the host's draft path sees a world of one: a vocab-PARALLEL
head would silently compute on its shard only. Detach therefore requires a
host-complete draft head. The seam, in this order (auto = formhp-u's
``formhp_heads.vocab_is_unsharded()`` AND the structural check):
  1. ``FLLIPER_FORMHP_DRAFT_HEAD=host``: the host-only full-vocab head (branch
     u) declares itself; additionally a draft worker attribute
     ``formhp_draft_head == "host_full_vocab"`` counts as the same declaration.
  2. ``FLLIPER_FORMHP_DRAFT_HEAD=sharded``: refused while detach is on.
  3. ``auto`` (default): structural -- every vocab-parallel module the draft
     path reads (the draft model's modules, the target's ``lm_head`` and
     ``embed_tokens``) must cover the whole vocabulary on the host
     (``tp_size == 1`` / shard == full range). Anything else is refused by
     name, listing the module and its shard.
The contract for the head of branch u: its draft path issues NO TP collective
regardless of the TP world it was built in, including inside captured draft
graphs (a graph captured with a 3-rank collective replays it: a hang the
collapse cannot reach).

Fremdprojekte: see the
(Basalt peer tier, sglang AFD / EP, MegaScale-Infer, vLLM disaggregation);
the single-rank twin is the in-tree ``_DRAFT_WORLD`` pattern, the rendezvous
is formhp_transport's ``GroupRendezvous`` / ``ThreadRendezvous``.
"""

from __future__ import annotations

import dataclasses
import functools
import logging
import mmap
import os
import secrets
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

__all__ = [
    "FormhpDetachError",
    "FormhpDetachRefused",
    "FormhpDetachedCollective",
    "FormhpPeerGone",
    "DraftHeadStatus",
    "DetachVerdict",
    "DetachBoard",
    "Heartbeat",
    "PeerHealthMonitor",
    "DetachedCollectiveGuard",
    "detach_requested",
    "draft_head_mode",
    "draft_head_status",
    "detach_declaration",
    "decide_detach",
    "open_board",
    "collapse_group",
    "collapse_process_groups",
    "rebind_host_scheduler",
    "peer_stop_predicate",
    "serve_detached_peer",
    "detach_after_scheduler_init",
    "host_is_detached",
    "STATE_EMPTY",
    "STATE_BOOT",
    "STATE_SERVING",
    "STATE_EXITED",
    "STATE_ERROR",
]

# --------------------------------------------------------------------------- errors
try:  # the exchange's error family, so a waiting window's except-clauses keep matching
    from flliper.srt.layers.moe.formhp_exchange import FormhpPeerGone  # noqa: F401
except Exception:  # pragma: no cover - exchange import failure is a boot error elsewhere
    class FormhpPeerGone(RuntimeError):  # type: ignore[no-redef]
        pass


class FormhpDetachError(RuntimeError):
    """The detach machinery cannot proceed -- by name."""


class FormhpDetachRefused(FormhpDetachError):
    """The detach agreement refuses the configuration (identical on every rank)."""


class FormhpDetachedCollective(FormhpDetachError):
    """A collective on a pre-detach multi-rank group was issued on the detached host.

    The peers left the scheduler; such a collective would have no second
    participant and hang. The message names the function and the call site."""


# --------------------------------------------------------------------------- env
def _envs():
    from flliper.srt.environ import envs

    return envs


def detach_requested() -> bool:
    """FLLIPER_FORMHP and FLLIPER_FORMHP_PEER_DETACH (default ON under --formhp)."""
    e = _envs()
    return bool(e.FLLIPER_FORMHP.get()) and bool(e.FLLIPER_FORMHP_PEER_DETACH.get())


def groups_end_with_the_start() -> bool:
    """``FLLIPER_FORMHP_GROUP_START_ONLY`` (default ON): under the detach no tensor goes over 'world' and 'tp' once the start is over, so their transports are built small
    (``barlink.host_segment_sizes``) and closed at the detach (:func:`release_group_transports`). 0 = the usual size, held until the process ends."""
    on = str(os.environ.get("FLLIPER_FORMHP_GROUP_START_ONLY", "1") or "1").strip().lower() not in ("0", "false", "no", "off")
    return on and detach_requested()


DRAFT_HEAD_MODES = ("auto", "host", "sharded")
DRAFT_HEAD_HOST_ATTR = "formhp_draft_head"
DRAFT_HEAD_HOST_VALUE = "host_full_vocab"


def draft_head_mode() -> str:
    mode = str(_envs().FLLIPER_FORMHP_DRAFT_HEAD.get() or "auto").strip().lower()
    if mode not in DRAFT_HEAD_MODES:
        raise FormhpDetachRefused(
            f"FLLIPER_FORMHP_DRAFT_HEAD={mode!r} is not one of {DRAFT_HEAD_MODES}"
        )
    return mode


# --------------------------------------------------------------------------- draft head
@dataclass(frozen=True)
class DraftHeadStatus:
    """Is the draft path host-complete (no vocab shard on another rank)?"""

    ok: bool
    mode: str
    reason: str
    sharded: Tuple[str, ...] = ()

    def as_dict(self) -> Dict[str, Any]:
        return {"ok": self.ok, "mode": self.mode, "reason": self.reason, "sharded": list(self.sharded)}


def _vocab_shard_of(mod: Any) -> Optional[Tuple[int, int, int, int]]:
    """(tp_size, start, end, org_vocab) of a vocab-parallel module, None for anything else."""
    shard = getattr(mod, "shard_indices", None)
    org = getattr(mod, "org_vocab_size", None)
    if shard is None or org is None:
        return None
    tp = int(getattr(mod, "tp_size", 1) or 1)
    start = int(getattr(shard, "org_vocab_start_index", 0))
    end = int(getattr(shard, "org_vocab_end_index", start + int(getattr(shard, "num_org_elements", 0))))
    return tp, start, end, int(org)


def _iter_named_modules(root: Any, prefix: str) -> Iterable[Tuple[str, Any]]:
    if root is None:
        return
    named = getattr(root, "named_modules", None)
    if callable(named):
        try:
            for name, mod in named():
                yield (f"{prefix}.{name}" if name else prefix), mod
            return
        except Exception:  # noqa: BLE001 - a meta / placeholder tree: fall back to the root alone
            pass
    yield prefix, root


def draft_head_status(target_model: Any = None, draft_worker: Any = None, *, mode: Optional[str] = None) -> DraftHeadStatus:
    """The draft-head seam (module docstring). Pure inspection, no collective."""
    mode = draft_head_mode() if mode is None else mode
    if mode == "host":
        return DraftHeadStatus(True, mode, "FLLIPER_FORMHP_DRAFT_HEAD=host (host-only full-vocab draft head declared)")
    if draft_worker is not None and getattr(draft_worker, DRAFT_HEAD_HOST_ATTR, None) == DRAFT_HEAD_HOST_VALUE:
        return DraftHeadStatus(True, mode, f"draft worker declares {DRAFT_HEAD_HOST_ATTR}={DRAFT_HEAD_HOST_VALUE}")
    if mode == "sharded":
        return DraftHeadStatus(False, mode, "FLLIPER_FORMHP_DRAFT_HEAD=sharded: the draft head is TP-sharded across the peers")
    # auto, 1: the process-state predicate of the host-only heads (formhp-u, formhp_heads.vocab_is_unsharded =
    # F13 role plan OR FLLIPER_FORMHP_HOST_ONLY_HEADS). It also selects the DFlash solo worker's vocab-LOCAL branch
    # (no embed all-reduce / hidden broadcast / candidate gather / selector broadcast, also not in the draft graphs).
    try:
        from flliper.srt.formhp_heads import vocab_is_unsharded
    except ImportError:  # a tree without formhp-u: the structural check alone
        vocab_is_unsharded = None  # type: ignore[assignment]
    if vocab_is_unsharded is not None and not vocab_is_unsharded():
        return DraftHeadStatus(
            False, mode, "formhp_heads.vocab_is_unsharded() is False (no F13 role plan and FLLIPER_FORMHP_HOST_ONLY_HEADS=0): "
            "the DFlash solo worker keeps its vocab-sharded branch with peer collectives")
    # auto, 2: structural
    roots: List[Tuple[str, Any]] = []
    if draft_worker is not None:
        roots.append(("draft_model", getattr(draft_worker, "draft_model", None)))
    if target_model is not None:
        roots.append(("target.lm_head", getattr(target_model, "lm_head", None)))
        inner = getattr(target_model, "model", None)
        roots.append(("target.embed_tokens", getattr(inner, "embed_tokens", None) if inner is not None
                      else getattr(target_model, "embed_tokens", None)))
    sharded: List[str] = []
    seen = set()
    for prefix, root in roots:
        for name, mod in _iter_named_modules(root, prefix):
            if id(mod) in seen:
                continue
            seen.add(id(mod))
            got = _vocab_shard_of(mod)
            if got is None:
                continue
            tp, start, end, org = got
            if tp > 1 or start != 0 or end < org:
                sharded.append(f"{name} (tp_size={tp}, vocab rows [{start},{end}) of {org})")
    if sharded:
        return DraftHeadStatus(
            False, mode,
            "the draft path reads vocab-parallel modules that do not hold the full vocabulary on the host", tuple(sharded))
    if draft_worker is None:
        return DraftHeadStatus(True, mode, "no speculative draft worker")
    return DraftHeadStatus(True, mode, "every vocab module the draft path reads is full-vocab on the host")


# --------------------------------------------------------------------------- agreement
@dataclass(frozen=True)
class DetachVerdict:
    detach: bool
    reason: str
    host_rank: int
    peers: Tuple[int, ...]
    board_path: str = ""


def detach_declaration(rank: int, role: str, requested: bool, draft: Optional[DraftHeadStatus],
                       board_path: str = "", pid: Optional[int] = None) -> Dict[str, Any]:
    return {
        "rank": int(rank), "role": str(role), "requested": bool(requested), "pid": int(pid or os.getpid()),
        "draft_head": None if draft is None else draft.as_dict(), "board_path": str(board_path),
    }


def decide_detach(declarations: Sequence[Mapping[str, Any]]) -> DetachVerdict:
    """Pure function of the gathered declarations: every rank computes the same verdict or the same refusal."""
    decls = sorted((dict(d) for d in declarations), key=lambda d: int(d["rank"]))
    if [int(d["rank"]) for d in decls] != list(range(len(decls))):
        raise FormhpDetachRefused(f"detach agreement: ranks {[d['rank'] for d in decls]} are not 0..{len(decls) - 1}")
    hosts = [d for d in decls if d["role"] == "host"]
    if len(hosts) != 1:
        raise FormhpDetachRefused(f"detach agreement: exactly one host expected, got roles {[d['role'] for d in decls]}")
    host = hosts[0]
    peers = tuple(int(d["rank"]) for d in decls if d is not host)
    req = {int(d["rank"]): bool(d["requested"]) for d in decls}
    if not any(req.values()):
        return DetachVerdict(False, "FLLIPER_FORMHP_PEER_DETACH=0 on every rank", int(host["rank"]), peers)
    if not all(req.values()):
        raise FormhpDetachRefused(
            f"detach agreement: FLLIPER_FORMHP_PEER_DETACH differs between ranks {req}: a one-sided detach hangs "
            "the ranks that stayed in the scheduler"
        )
    dh = host.get("draft_head") or {}
    if not dh.get("ok", False):
        mods = dh.get("sharded") or []
        raise FormhpDetachRefused(
            "FORMHP-DETACH REFUSED: peer detach is on (FLLIPER_FORMHP_PEER_DETACH=1, the --formhp default) but the "
            f"draft head is not host-complete ({dh.get('reason', 'no status')}; mode={dh.get('mode', '?')}"
            + (f"; sharded: {', '.join(mods)}" if mods else "")
            + "). After detach the host is a world of one: a sharded head would sample on its own shard. Boot the "
            "host-only full-vocab draft head (wip/formhp-u-1025, FLLIPER_FORMHP_DRAFT_HEAD=host) or set "
            "FLLIPER_FORMHP_PEER_DETACH=0 (peers stay scheduler ranks, every TP artefact stays)."
        )
    return DetachVerdict(True, "all ranks requested detach, draft head host-complete", int(host["rank"]), peers)


# --------------------------------------------------------------------------- board
STATE_EMPTY, STATE_BOOT, STATE_SERVING, STATE_EXITED, STATE_ERROR = 0, 1, 2, 3, 4
STATE_NAME = {STATE_EMPTY: "empty", STATE_BOOT: "boot", STATE_SERVING: "serving", STATE_EXITED: "exited",
              STATE_ERROR: "error"}
_MAGIC = 0x464F524D48505444  # "FORMHPTD"
_HDR = 64
_SLOT = 256
_REASON_OFF = 64
_REASON_LEN = _SLOT - _REASON_OFF
#: the board's word for a shutdown the host REQUESTED (``peer_why`` answers it; the V100 peer's ``Board.host_stop_reason`` returns it too): an orderly end, never an error
SHUTDOWN_REASON = "host requested shutdown"


class DetachBoard:
    """One shared page of liveness words. u64 view: header [magic, world, shutdown_seq, shutdown_ns, ...];
    slot r at byte 64 + 256 r: [pid, beat_seq, beat_ns, state, exit_code, t_state_ns, ...], reason text at +64.
    Aligned u64 element stores are single stores on x86 (no torn words); readers still require two stale
    reads before a verdict (Heartbeat/PeerHealthMonitor)."""

    def __init__(self, path: str, world: int, *, create: bool):
        self.path = path
        self.world = int(world)
        #: formhp-v100-1106: the ranks of external partner processes (``open_board(external=...)``); () = the TP world only
        self.external: Tuple[int, ...] = ()
        #: formhp-idleloop-1112: the host's rank once known (the detach verdict): its EXITED / ERROR state rings the blocked peers (STOP)
        self.host_rank: Optional[int] = None
        size = _HDR + _SLOT * self.world
        # formhp-taktfix-1108 ACK-BELL: the creator appends the bell page (formhp_ack_bell, a process-shared sem_t) behind the slots; switch 0 =
        # the board of before, byte for byte. An opener maps whatever the file holds (>= size) and finds the bell by its magic.
        from flliper.srt.layers.moe import formhp_ack_bell as _bell

        bell_size = size + _bell.BELL_BYTES if (create and _bell.bell_on()) else size
        # formhp-pf2b-end2-1109 A12.1: behind the bell page the END2 page (STOP / FREED / KEPT / DEAD words + a rank bell per rank) -- only when the
        # bell page exists AND FLLIPER_FORMHP_PF2B_END2 is on at the creator; switch 0 = the board of before, byte for byte
        from flliper.srt import formhp_pf2b_end2 as _e2

        end2_size = bell_size + _e2.page_bytes(self.world) if (create and bell_size > size and _e2.on()) else bell_size
        flags = os.O_RDWR | (os.O_CREAT | os.O_EXCL if create else 0)
        fd = os.open(path, flags, 0o600)
        try:
            if create:
                os.ftruncate(fd, end2_size)
                bell_size = end2_size
            elif os.fstat(fd).st_size < size:
                raise FormhpDetachError(f"detach board {path} is {os.fstat(fd).st_size} B, need {size} B")
            else:
                bell_size = max(size, int(os.fstat(fd).st_size))
            self._mm = mmap.mmap(fd, bell_size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        finally:
            os.close(fd)
        self._u64 = np.frombuffer(self._mm, dtype=np.uint64)
        self.bell = None
        self.end2 = None
        if create:
            self._u64[1] = self.world
            if bell_size > size:
                self.bell = _bell.Bell.init_at(self._mm, size)
                logger.info("%s ON: the board %s carries the ack bell (process-shared sem_t at byte %d): every ack writer posts it after "
                            "its flag landed, the host's ack wait sleeps on it instead of polling every 1 ms (ackbell= in FORMHP-SWAP-SUMMARY; "
                            "%s=0 = the poll)", _bell.MARK, path, size + _bell.BELL_SEM_OFF, _bell.ENV)
            if self.bell is not None and end2_size > size + _bell.BELL_BYTES:
                self.end2 = _e2.End2Page.init_at(self._mm, self.world)
            self._u64[0] = _MAGIC
        elif int(self._u64[0]) != _MAGIC or int(self._u64[1]) != self.world:
            raise FormhpDetachError(f"detach board {path}: bad header (magic/world {int(self._u64[0]):#x}/{int(self._u64[1])})")
        elif _bell.bell_on():
            self.bell = _bell.Bell.attach(self._mm, size)
        self.end2_why = ""
        if self.end2 is None and not create and self.bell is not None and _e2.on():
            self.end2, self.end2_why = _e2.End2Page.probe(self._mm, self.world)     # end2-v3: the reason of a refusal (VERSION page=X module=Y ...) is named
        _bell.register_board(self._u64, self.world, self.bell)
        self._say_end2(create)

    def _say_end2(self, create: bool) -> None:
        """formhp-pf2b-end2-1109 A12.15: the one line per process at attach -- ON with the page offset, or OFF with the reason."""
        from flliper.srt import formhp_pf2b_end2 as _e2

        if self.end2 is not None:
            logger.info("%s ON board=%s world=%d page=%d (zwei Phasen: STOP-Wort nach Fence + Unmap, FREE erst beim Quorum aller Schreiber; "
                        "%s=0 = A11)", _e2.MARK, self.path, self.world, _e2.page_offset(self.world), _e2.ENV)
            return
        if not _e2.on():
            why = f"{_e2.ENV}=0"
        elif self.bell is None:
            why = "no ack-bell page on this board"
        elif create:
            why = "board file created without the page"
        elif getattr(self, "end2_why", ""):
            why = self.end2_why
        else:
            why = "the board file carries no END2 page (creator's switch 0 or an older build)"
        logger.info("%s OFF board=%s world=%d why=%s", _e2.MARK, self.path, self.world, why)

    # -- layout
    def _w(self, rank: int, word: int) -> int:
        if not 0 <= rank < self.world:
            raise FormhpDetachError(f"rank {rank} outside the board's world {self.world}")
        return (_HDR + _SLOT * rank) // 8 + word

    # -- writers (own slot)
    def register(self, rank: int, pid: Optional[int] = None) -> None:
        self._u64[self._w(rank, 0)] = int(pid or os.getpid())
        # formhp-taktfix-1108: this process posts the bell after its acks -- the mark, or 0 (review B3: a re-register without the bell
        # never inherits the mark of an earlier process on this slot)
        from flliper.srt.layers.moe import formhp_ack_bell as _bell

        _bell.mark_slot(self._u64, rank, getattr(self, "bell", None) is not None and _bell.bell_on())
        if getattr(self, "end2", None) is not None:   # formhp-pf2b-end2-1109 A12.1: this process's page + board rank (note_stop / note_dead)
            from flliper.srt import formhp_pf2b_end2 as _e2

            _e2.register(self.end2, rank)
            try:    # (154) a V100 member wrote its PF2b reply before this point (pf2b_end2 = 0): it answers again
                from flliper.srt import formhp_pf2b_stagesvc as _ss

                _ss.member_end2_registered()
            except Exception as _exc:  # noqa: BLE001 -- the reply stands; named
                logger.info("%s the member's PF2b reply was not refreshed after the END2 registration (%s: %s)", _e2.MARK, type(_exc).__name__, _exc)
        self.set_state(rank, STATE_BOOT)
        self.beat(rank)

    def beat(self, rank: int) -> None:
        self._u64[self._w(rank, 2)] = time.monotonic_ns()
        self._u64[self._w(rank, 1)] = int(self._u64[self._w(rank, 1)]) + 1

    def set_state(self, rank: int, state: int, reason: str = "", code: int = 0) -> None:
        if reason:
            raw = reason.encode("utf-8", "replace")[: _REASON_LEN - 1]
            off = _HDR + _SLOT * rank + _REASON_OFF
            self._mm[off: off + _REASON_LEN] = raw + b"\0" * (_REASON_LEN - len(raw))
        self._u64[self._w(rank, 4)] = int(code) & 0xFFFFFFFF
        self._u64[self._w(rank, 5)] = time.monotonic_ns()
        if int(state) in (STATE_EXITED, STATE_ERROR) and len(self._mm) > _HDR + _SLOT * self.world:
            self._u64[self._w(rank, 6)] = 0   # formhp-taktfix-1108 (review B3): a leaving process posts no more -- its bell mark goes
        self._u64[self._w(rank, 3)] = int(state)
        if int(state) in (STATE_EXITED, STATE_ERROR) and self.host_rank is not None and int(rank) == self.host_rank:
            # formhp-idleloop-1112 (B2): the HOST's EXITED / ERROR is an event for a BLOCKED peer (it has no poll to read the board). Only the host's: a peer's own exit must not
            # put every other peer on the poll for good (stop_pending stays). ``host_rank`` is set by the host's ``host_exit`` and by ``serve_detached_peer``; None = not known = no ring.
            self._ring_stop(rank)

    def _ring_stop(self, skip_rank: int) -> None:
        """One STOP byte to every listening peer (formhp_peerwake.ring_stop): they leave the blocking mode and evaluate their stop predicate. Never raises."""
        try:
            from flliper.srt import formhp_peerwake as _peerwake

            _peerwake.ring_stop(self.world, skip=skip_rank)
        except Exception:  # noqa: BLE001 -- the peer's own predicate still sees the board at its next event
            pass

    def request_shutdown(self) -> None:
        self._u64[3] = time.monotonic_ns()
        self._u64[2] = int(self._u64[2]) + 1
        self._ring_stop(-1)   # formhp-idleloop-1112 (B2): a BLOCKED peer has no poll to see the board -- the shutdown is an event for it

    # -- formhp-pinning-1027: the host's reserved (CPU-tier) cpus, for the peers' process pin. Header words 4..7: a sequence
    #    word (odd while the host writes) and a 192-bit cpu mask (formhp_bg_pin.encode_mask); the reader retries a torn read.
    def publish_reserved(self, cpus: Iterable[int]) -> None:
        from flliper.srt.formhp_bg_pin import encode_mask

        words = encode_mask(cpus)
        seq = int(self._u64[4])
        self._u64[4] = seq + 1 if seq % 2 == 0 else seq + 2  # odd: writing
        for i, w in enumerate(words):
            self._u64[5 + i] = w
        self._u64[4] = int(self._u64[4]) + 1  # even: published

    def read_reserved(self) -> Optional[Tuple[int, ...]]:
        """The published cpus, or None while the host never published (or a write kept racing us)."""
        from flliper.srt.formhp_bg_pin import MASK_WORDS, decode_mask

        for _ in range(8):
            s1 = int(self._u64[4])
            if s1 == 0:
                return None
            if s1 % 2:
                continue
            words = [int(self._u64[5 + i]) for i in range(MASK_WORDS)]
            if int(self._u64[4]) == s1:
                return decode_mask(words)
        return None

    # -- readers
    def shutdown_requested(self) -> bool:
        return int(self._u64[2]) != 0

    def pid(self, rank: int) -> int:
        return int(self._u64[self._w(rank, 0)])

    def beat_seq(self, rank: int) -> int:
        return int(self._u64[self._w(rank, 1)])

    def beat_age_s(self, rank: int, now_ns: Optional[int] = None) -> float:
        last = int(self._u64[self._w(rank, 2)])
        if last == 0:
            return float("inf")
        return max(0.0, ((now_ns or time.monotonic_ns()) - last) / 1e9)

    def state(self, rank: int) -> int:
        return int(self._u64[self._w(rank, 3)])

    def reason(self, rank: int) -> str:
        off = _HDR + _SLOT * rank + _REASON_OFF
        return bytes(self._mm[off: off + _REASON_LEN]).split(b"\0", 1)[0].decode("utf-8", "replace")

    def unlink(self) -> None:
        try:
            os.unlink(self.path)
        except FileNotFoundError:
            pass

    def close(self) -> None:
        try:
            self._u64 = None  # type: ignore[assignment]
            self._mm.close()
        except (BufferError, ValueError):
            pass  # a view is still alive (a thread reading): the mapping dies with the process


def board_dir() -> str:
    d = str(_envs().FLLIPER_FORMHP_SHM_DIR.get() or "").strip()
    return d or "/dev/shm"


def external_ranks(tp_world: int, external: int) -> Tuple[int, ...]:
    """formhp-v100-1106: the board ranks of ``external`` partner processes outside the TP group (no NCCL, no scheduler; e.g. the
    V100 peers on driver 580): after the TP ranks, in seat order -- ``tp_world .. tp_world + external - 1``."""
    return tuple(range(int(tp_world), int(tp_world) + max(0, int(external))))


def open_board(rv: Any, world: int, *, directory: Optional[str] = None, external: int = 0) -> DetachBoard:
    """Rank 0 creates the board file, every rank maps it, rank 0 unlinks it once all mapped (a later crash
    leaves nothing in tmpfs). ``rv`` = GroupRendezvous / ThreadRendezvous (rank, gather).

    formhp-v100-1106: ``external`` partner processes join later from outside the TP group: the board holds ``world + external``
    slots (``external_ranks``) and stays LINKED until they joined -- the host unlinks it in ``wait_external_join`` (or at
    shutdown); the path goes to each external peer through its handshake file."""
    path = ""
    err = ""
    board: Optional[DetachBoard] = None
    total = int(world) + max(0, int(external))
    if rv.rank == 0:
        d = directory or board_dir()
        path = os.path.join(d, f"formhp-detach-{os.getpid()}-{secrets.token_hex(4)}.board")
        try:
            board = DetachBoard(path, total, create=True)
        except OSError as exc:
            err = f"{type(exc).__name__}: {exc}"
    got = rv.gather({"path": path, "err": err})
    host = got[0]
    if host["err"]:
        raise FormhpDetachError(f"detach board: rank 0 could not create it in {directory or board_dir()}: {host['err']}")
    open_err = ""
    if rv.rank != 0:
        try:
            board = DetachBoard(host["path"], total, create=False)
        except (OSError, FormhpDetachError) as exc:
            open_err = f"rank {rv.rank}: {type(exc).__name__}: {exc}"
    errs = [g for g in rv.gather(open_err) if g]
    if board is not None:
        board.external = external_ranks(world, external)
    if rv.rank == 0 and board is not None and not int(external):
        board.unlink()
    if errs:
        raise FormhpDetachError(f"detach board {host['path']}: " + "; ".join(errs))
    assert board is not None
    return board


def wait_external_join(board: DetachBoard, ranks: Sequence[int], timeout_s: float, *, poll_s: float = 0.05,
                       clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep,
                       unlink: bool = True) -> Tuple[int, ...]:
    """formhp-v100-1106 (host): wait until every external partner registered its slot (its state left EMPTY -- the V100 peer writes
    pid 0: it lives in another pid namespace), at most ``timeout_s``; then unlink the board file (every process that needs it has
    mapped it). Returns the ranks that did NOT join (empty = all) -- the caller refuses the boot by name; nothing here raises."""
    want = [int(r) for r in ranks]
    t_end = clock() + max(0.0, float(timeout_s))
    missing = [r for r in want if board.state(r) == STATE_EMPTY]
    while missing and clock() < t_end:
        sleep(poll_s)
        missing = [r for r in want if board.state(r) == STATE_EMPTY]
    if unlink:
        board.unlink()
    return tuple(missing)


def pid_alive(pid: int) -> bool:
    """Exists and is not a zombie (a dead child the launcher has not reaped yet still answers kill 0)."""
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        with open(f"/proc/{pid}/stat", "rb") as fh:
            stat = fh.read()
        state = stat.rsplit(b")", 1)[1].split()[0]
        return state not in (b"Z", b"X")
    except (OSError, IndexError):
        return True


def _pin_background(name: str) -> None:
    """formhp-pinning-1027: first line of every thread of this module (affinity = allowed minus the CPU tier's cpus)."""
    from flliper.srt.formhp_bg_pin import safe_pin_background_thread

    safe_pin_background_thread(name)


def publish_reservations(board: DetachBoard) -> Callable[[], None]:
    """HOST (formhp-pinning-1027): publish the cpus this process reserved for the CPU tier on the board now and after every
    change (workers at the tier build, the door poller's cpu and the warm-up predictors later). The peers' process pin reads
    them. Returns the listener (kept alive by the caller; held weakly by the registry only for bound methods)."""
    from flliper.srt import formhp_bg_pin as bg

    def publish() -> None:
        try:
            board.publish_reserved(bg.local_reserved_cpus())
        except Exception as exc:  # noqa: BLE001 - board closed at exit / cpu beyond the mask: the peers stay unpinned
            logger.warning("FORMHP-DETACH reserved-cpu publish failed (%s: %s): the peers keep their affinity",
                           type(exc).__name__, exc)

    bg.add_listener(publish)
    publish()
    logger.info("FORMHP-DETACH HOST publishes its CPU-tier cpus %s on the board for the peers' process pin",
                list(bg.local_reserved_cpus()))
    return publish


def peer_pin_tick(board: DetachBoard, rank: int) -> Callable[[], None]:
    """PEER (formhp-pinning-1027): the heartbeat hook. Reads the host's published reserved cpus and, when they changed, moves
    every thread of this process onto the free cpus (and lets the listeners -- PLE workers of this process -- follow).
    Captures the process's own allowed set NOW (call it from the main thread, before any pin)."""
    from flliper.srt import formhp_bg_pin as bg

    bg.capture_baseline()

    def tick() -> None:
        got = board.read_reserved()
        if got is None:
            return
        if bg.set_published_reserved(got):
            bg.pin_process(f"detached-peer-rank-{rank}")

    return tick


class Heartbeat:
    """Daemon thread: beat this rank's slot every ``interval_s`` (process liveness, not progress -- progress is
    the exchange deadline)."""

    def __init__(self, board: DetachBoard, rank: int, interval_s: float = 0.1,
                 on_tick: Optional[Callable[[], None]] = None):
        self.board, self.rank, self.interval_s = board, int(rank), float(interval_s)
        self.on_tick = on_tick  # formhp-pinning-1027: a peer re-reads the host's reserved cpus every beat (cheap)
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, name=f"formhp-detach-beat-{rank}", daemon=True)

    def start(self) -> "Heartbeat":
        self.board.beat(self.rank)
        self._tick()  # first call on the STARTING (main) thread
        self._t.start()
        return self

    def _tick(self) -> None:
        if self.on_tick is not None:
            try:
                self.on_tick()
            except Exception:  # noqa: BLE001 - a placement hook never stops the heartbeat
                logger.exception("FORMHP-DETACH heartbeat tick hook raised")

    def _run(self) -> None:
        _pin_background("formhp-detach-beat")
        while not self._stop.wait(self.interval_s):
            try:
                self.board.beat(self.rank)
            except Exception:  # noqa: BLE001 - board closed at exit
                return
            self._tick()

    def stop(self) -> None:
        self._stop.set()
        if self._t.is_alive():
            self._t.join(1.0)


# --------------------------------------------------------------------------- formhp-v100-1106 EARLY BOARD (external partners)
#: A boot with external partners (the V100 peers, ``FLLIPER_FORMHP_EXTERNAL_PEERS``) opens its detach board in the CONSTRUCTION,
#: not here: the host's captured window bakes every partner's window pointer at ``attach_graph_runtime`` and CXXWARM drives real
#: rounds over them, so the V100s must be SERVING before that -- and a V100 takes a handshake only from a host that is LIVE on a
#: board (``formhp_v100_peer._fresh_handshake``). ``run_detach_agreement`` then takes this board instead of opening a second one;
#: the host's heartbeat started by the early join keeps beating (one heartbeat per slot). Boots without external partners never
#: touch this (the board opens in the detach, as before).
_EARLY: Dict[str, Any] = {"board": None, "heartbeat": None, "rank": None}


def open_early_board(rv: Any, world: int, *, external: int, directory: Optional[str] = None) -> DetachBoard:
    """COLLECTIVE (every TP rank, same point of the construction): ``open_board(external=...)`` and this rank's slot registered
    (BOOT, one beat). No heartbeat THREAD here: the host's starts only when it leads the external join
    (:func:`start_early_heartbeat`), so the board shows a live host to a V100 only from the moment a handshake of this boot exists."""
    if _EARLY["board"] is not None:
        raise FormhpDetachError(f"an early detach board is open already ({_EARLY['board'].path})")
    board = open_board(rv, int(world), directory=directory, external=int(external))
    board.register(rv.rank)
    _EARLY.update(board=board, heartbeat=None, rank=int(rv.rank))
    logger.info("FORMHP-DETACH rank %d: board %s opened in the construction for %d external partner(s) (slots %s): the V100 join "
                "runs before the host's graph attach", rv.rank, board.path, int(external), list(board.external))
    return board


def early_board() -> Optional[DetachBoard]:
    return _EARLY["board"]


def early_heartbeat() -> Optional[Heartbeat]:
    return _EARLY["heartbeat"]


def start_early_heartbeat(interval_s: float = 0.1) -> Heartbeat:
    """Host, when it LEADS the external join (right before its handshakes are written): this rank's heartbeat on the early board. It
    is a daemon thread of the host process -- it falls silent when the host dies; :func:`fail_early_board` stops it and shows ERROR
    when the host's construction raises. The detach keeps it (no second heartbeat on the same slot)."""
    board, rank = _EARLY["board"], _EARLY["rank"]
    if board is None:
        raise FormhpDetachError("start_early_heartbeat: no early detach board (open_early_board)")
    if _EARLY["heartbeat"] is None:
        _EARLY["heartbeat"] = Heartbeat(board, int(rank), 0.1 if interval_s is None else float(interval_s)).start()
    return _EARLY["heartbeat"]


def fail_early_board(why: str) -> bool:
    """Host: the construction failed after the early board opened -- this rank's slot shows ERROR (a V100 then treats the handshake as
    stale and its serve loop stops), its heartbeat stops. Never raises; False when there is no early board."""
    board, rank, hb = _EARLY["board"], _EARLY["rank"], _EARLY["heartbeat"]
    if board is None:
        return False
    try:
        if hb is not None:
            hb.stop()
        board.set_state(int(rank), STATE_ERROR, str(why)[:180], code=1)
    except Exception:  # noqa: BLE001 - on the failure path
        return False
    return True


def reset_early_board() -> None:
    """Forget the early board (tests; a process builds one boot)."""
    hb = _EARLY["heartbeat"]
    if hb is not None:
        hb.stop()
    _EARLY.update(board=None, heartbeat=None, rank=None)


def _early_board_opener(early: DetachBoard) -> Callable[..., DetachBoard]:
    """``run_detach_agreement``'s board opener when the construction opened the board already: the same board, checked against the
    world the agreement asks for (TP world + external partners)."""

    def opener(rv: Any, world: int, external: int = 0, **_kw: Any) -> DetachBoard:
        want = int(world) + max(0, int(external))
        if int(early.world) != want or len(early.external) != int(external):
            raise FormhpDetachError(f"the early detach board {early.path} has {early.world} slots / external {list(early.external)}, the "
                                    f"agreement asks for {world} + {external}")
        return early

    return opener


def _peer_failure(board: DetachBoard, rank: int, stale_s: float, stale_hits: Dict[int, int],
                  alive: Callable[[int], bool]) -> Optional[str]:
    st = board.state(rank)
    pid = board.pid(rank)
    if st == STATE_ERROR:
        return f"state=error ({board.reason(rank) or 'no reason'})"
    if st == STATE_EXITED:
        return f"state=exited ({board.reason(rank) or 'no reason'})"
    if pid and not alive(pid):
        return f"pid {pid} is gone (killed/OOM/crashed without a board record)"
    age = board.beat_age_s(rank)
    if age > stale_s:
        stale_hits[rank] = stale_hits.get(rank, 0) + 1
        if stale_hits[rank] >= 2:
            return f"heartbeat silent for {age:.1f} s (> {stale_s:.1f} s)"
    else:
        stale_hits[rank] = 0
    return None


class PeerHealthMonitor:
    """Host side: watches the peers' slots. ``check(rank)`` is the exchange spin's ``liveness`` hook (cheap: a
    cached verdict, refreshed at most every ``min_interval_s``); the thread logs a death between requests."""

    def __init__(self, board: DetachBoard, peers: Sequence[int], *, stale_s: float = 5.0,
                 interval_s: float = 0.25, alive: Callable[[int], bool] = pid_alive,
                 on_failure: Optional[Callable[[int, str], None]] = None,
                 join_deadline: Optional[Mapping[int, float]] = None, clock: Callable[[], float] = time.monotonic):
        self.board, self.peers = board, tuple(int(p) for p in peers)
        #: formhp-v100-1106: external partners (no TP rank) join after the host: until their deadline (``clock`` time) an EMPTY slot
        #: (state EMPTY; the V100 peer writes pid 0 -- another pid namespace, so no pid check for it) is "not joined yet", not a
        #: silent heartbeat; past it, the named failure "never joined"
        self.join_deadline: Dict[int, float] = {int(r): float(t) for r, t in (join_deadline or {}).items()}
        self._clock = clock
        self.stale_s, self.interval_s, self._alive = float(stale_s), float(interval_s), alive
        self.on_failure = on_failure
        self.failures: Dict[int, str] = {}
        self._hits: Dict[int, int] = {}
        self._lock = threading.Lock()
        self._last = 0.0
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, name="formhp-detach-peer-health", daemon=True)

    def poll(self) -> Dict[int, str]:
        with self._lock:
            self._last = time.monotonic()
            for r in self.peers:
                if r in self.failures:
                    continue
                if r in self.join_deadline and self.board.state(r) == STATE_EMPTY:
                    if self._clock() < self.join_deadline[r]:
                        continue  # an external partner that has not joined yet
                    why = "never joined the board (external partner: no register before its join deadline)"
                else:
                    why = _peer_failure(self.board, r, self.stale_s, self._hits, self._alive)
                if why is not None:
                    self.failures[r] = why
                    logger.error("FORMHP-DETACH PEER-DEAD rank %d: %s -- the next Form B window refuses by name", r, why)
                    if self.on_failure is not None:
                        try:
                            self.on_failure(r, why)
                        except Exception:  # noqa: BLE001
                            logger.exception("FORMHP-DETACH on_failure callback raised")
            return dict(self.failures)

    def check(self, rank: int) -> Optional[str]:
        if rank in self.failures:
            return self.failures[rank]
        if time.monotonic() - self._last >= self.interval_s:
            self.poll()
        return self.failures.get(rank)

    def _run(self) -> None:
        _pin_background("formhp-detach-peer-health")
        while not self._stop.wait(self.interval_s):
            try:
                self.poll()
            except Exception:  # noqa: BLE001 - board closed at exit
                return

    def start(self) -> "PeerHealthMonitor":
        self._t.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._t.is_alive():
            self._t.join(1.0)


def _peer_cards_of(ex: Any, peers: Sequence[int]) -> Dict[int, int]:
    """formhp-peernearoom-1103 (review M4): peer rank -> card = 1 + its seat in the exchange geometry (the board row ``PeerColdExecutor.card`` and the
    ledger role ``peer<1+seat>``); {} when the exchange has no geometry."""
    g = getattr(ex, "geometry", None)
    out: Dict[int, int] = {}
    if g is None or not hasattr(g, "seat_of"):
        return out
    for r in peers:
        try:
            out[int(r)] = 1 + int(g.seat_of(int(r)))
        except Exception:  # noqa: BLE001 - not a peer of this exchange
            pass
    return out


#: formhp-peernearoom-1103 v2 (review B-M1, 04.11.): a ``pid ... is gone`` is classified only this many seconds later -- an ordinary stop (docker stop /
#: boot_formb restart) SIGTERMs host and peers at once, the peers' pids vanish in the same second (live: ..._200639, ..._185432,
#: ..._124816: "SIGTERM received", then "PEER-DEAD rank 1/2: pid ... is gone") while ``host_exit`` -> ``board.request_shutdown`` only runs in
#: the finally after ``run_event_loop``. Within the deferral the host's SIGTERM handler sets the stop flag (``_note_host_stopping``) or ends the process
#: (then nothing is classified at all).
PID_GONE_DEFER_S = 2.5
#: the host process's stop flag (set by the S104 SIGTERM pre-drain hook, ``_note_host_stopping``)
_HOST_STOP: Dict[str, Any] = {"on": False, "why": "", "registered": False}
#: tests: the thread factory of the classification (production: a daemon ``threading.Timer``)
_CLASSIFY_SPAWN: Dict[str, Any] = {"fn": None}


def _note_host_stopping(deadline: float = 0.0) -> Dict[str, Any]:  # noqa: ARG001 - the S104 pre-drain signature
    """S104 pre-drain hook (``l3_final_drain.register_pre_drain``, run by the host's SIGTERM handler on its drain thread): the host is stopping -- a peer
    death from here on is the teardown, never a near-OOM death (review B-M1). Sets a flag only (the peers got their own SIGTERM)."""
    if not _HOST_STOP["on"]:
        _HOST_STOP.update(on=True, why="SIGTERM")
        logger.info("FORMHP-DETACH host stopping (SIGTERM): peer deaths from now on are the teardown -- no near-OOM classification")
    return {"host_stopping": True}


def _register_host_stop_flag() -> bool:
    """Host, at the monitor's start: the stop flag rides the S104 SIGTERM handler (as K2B's flush does, chunk_publish_b.note_submitted)."""
    if _HOST_STOP["registered"]:
        return True
    try:
        from flliper.srt.mem_cache import l3_final_drain as _fd

        _fd.register_pre_drain(_note_host_stopping)
        _HOST_STOP["registered"] = True
        return True
    except Exception as exc:  # noqa: BLE001 - the deferral alone still holds
        logger.warning("FORMHP-DETACH host stop flag not registered with S104: %s: %s", type(exc).__name__, exc)
        return False


def _host_stopping(board: Any) -> bool:
    if _HOST_STOP["on"]:
        return True
    try:
        return bool(board.shutdown_requested())
    except Exception:  # noqa: BLE001 - a closed board: the host is tearing down
        return True


def _peer_dead_ledger(board: Any, peer_cards: Mapping[int, int], rank: int, why: str) -> Optional[threading.Thread]:
    """formhp-peernearoom-1103: a peer death right after a NEAR-OOM on its card is that card's near-OOM death (``formhp_peer_vram.on_peer_dead``);
    the host's own stop never counts (review M1). v2 (review B-M1): the classification runs on its OWN thread -- never under the monitor's lock, never
    on the scheduler thread (``PeerHealthMonitor.check`` is its liveness hook) -- at once for a hang / an error, ``PID_GONE_DEFER_S`` later for a
    ``pid ... is gone``, and the stop is read when it runs; the death's own time is what the NEAR-OOM window is measured against. -> the thread."""
    try:   # formhp-pf2b-end2-1109 A12.12: the death verdict goes to the END2 page FIRST (a writer that died keeps its owners' regions: KEPT) -- never raises
        if not _host_stopping(board):
            from flliper.srt import formhp_pf2b_end2 as _e2

            _e2.note_dead(int(rank))
    except Exception:  # noqa: BLE001 -- the health path never dies on the END2 page
        pass
    try:
        card = peer_cards.get(int(rank))
        if card is None:
            logger.warning("FORMHP-DETACH near-OOM death classification: rank %d has no card in %s", int(rank), dict(peer_cards))
            return None
        t_death = time.monotonic()
        delay = PID_GONE_DEFER_S if str(why).strip().lower().startswith("pid ") else 0.0

        def _classify() -> None:
            try:
                from flliper.srt import formhp_peer_vram as _pv

                _pv.on_peer_dead(int(card), str(why), shutdown=_host_stopping(board), now=t_death)
            except Exception as exc:  # noqa: BLE001 - the death path never raises from the classification
                logger.warning("FORMHP-DETACH near-OOM death classification raised %s: %s", type(exc).__name__, exc)

        spawn = _CLASSIFY_SPAWN["fn"]
        if spawn is not None:
            return spawn(delay, _classify)
        th = threading.Timer(delay, _classify)
        th.name, th.daemon = f"formhp-peer-death-{int(rank)}", True
        th.start()
        return th
    except Exception as exc:  # noqa: BLE001
        logger.warning("FORMHP-DETACH near-OOM death classification raised %s: %s", type(exc).__name__, exc)
        return None


def _wire_deadline_dump(ex: Any, board: "DetachBoard") -> None:
    """formhp-hang1135-1030 FORMHP-DEADLINE-DUMP: this process can be dumped (faulthandler on a real-time signal) and a
    deadline in its exchange dumps the silent counterpart first (the board knows every rank's pid). Never fatal."""
    try:
        from flliper.srt.layers.moe import formhp_deadline_dump as _dd

        if not _dd.on():
            return
        _dd.arm_self()
        ex.counterparty_pid = board.pid
        _dd.set_default_pid_of(board.pid)  # formhp-unmapfix-1030: FormhpPeerDeadline itself dumps (every raise site)
    except Exception as exc:  # noqa: BLE001 - an instrument never stops the boot
        logger.warning("FORMHP-DEADLINE-DUMP not wired: %s: %s", type(exc).__name__, exc)


# --------------------------------------------------------------------------- formhp-teardown-1108 PEER-TERM-HOLD
#: drei_init.sh forwards ``docker stop`` as ``kill -TERM -- -<group>``: host and peers get SIGTERM in the same instant. A peer with the
#: default action died at once while the host's GPU work still ran on its windows (230v7w stop: TP0 in C++ RUN rounds + the
#: S104/K2B drain, peers "killed by SIGTERM" at :39, 354x Xid 13 (warp MMU faults, every GPC) + Xid 31 @ 0x0 on the 5090; the next process
#: hung on the card). The peer now HOLDS the SIGTERM: it keeps serving until the host has left -- the existing stop reasons (shutdown
#: record, host state exited/error, host pid gone: checked on every predicate call once held) -- or HOLD_S passed, then ends by SIGTERM
#: (exit code -15 as before). Nothing changes before a SIGTERM: one dict read per stop check.
TERM_MARK = "FORMHP-PEER-TERM-HOLD"
TERM_DEADLINE = "SIGTERM held past the deadline"
_PEER_TERM: Dict[str, Any] = {"at": 0.0, "armed": False, "prev": None, "hold_s": 8.0, "rank": -1, "n": 0}


def _term_hold_settings() -> Tuple[bool, float]:
    try:
        e = _envs()
        return bool(e.FLLIPER_FORMHP_PEER_TERM_HOLD.get()), float(e.FLLIPER_FORMHP_PEER_TERM_HOLD_S.get())
    except Exception:  # noqa: BLE001 -- env layer not up: the variables themselves
        raw = str(os.environ.get("FLLIPER_FORMHP_PEER_TERM_HOLD", "1") or "1").strip().lower()
        try:
            hold_s = float(os.environ.get("FLLIPER_FORMHP_PEER_TERM_HOLD_S", "8") or 8)
        except ValueError:
            hold_s = 8.0
        return raw not in ("0", "false", "off", "no"), hold_s


def _peer_term_handler(signum: int, frame: Any) -> None:  # noqa: ARG001 - signal signature
    _PEER_TERM["n"] += 1
    if not _PEER_TERM["at"]:
        _PEER_TERM["at"] = time.monotonic()
        logger.info("%s rank %d: SIGTERM held -- serving until the host has left (shutdown record / host exited / host pid gone), at "
                    "most %.1f s; then the process ends by SIGTERM", TERM_MARK, _PEER_TERM["rank"], _PEER_TERM["hold_s"])
        try:   # formhp-idleloop-1112 (B2): a peer BLOCKED in its idle wait has no poll to run the hold's checks (host pid, the deadline) -- one byte on its wake pipe, it polls from here
            from flliper.srt import formhp_peerwake as _peerwake

            _peerwake.poke_stop()
        except Exception:  # noqa: BLE001 -- a handler never raises
            pass


def arm_peer_term_hold(rank: int) -> bool:
    """Peer, main thread, at the start of ``serve_detached_peer``: install the holding SIGTERM handler. False = not armed (switch 0,
    not the main thread, or no signal support) -- SIGTERM keeps its previous action."""
    import signal

    on, hold_s = _term_hold_settings()
    _PEER_TERM.update(at=0.0, n=0, rank=int(rank), hold_s=max(0.0, float(hold_s)))
    if not on:
        logger.info("%s OFF rank %d (FLLIPER_FORMHP_PEER_TERM_HOLD=0): a SIGTERM ends the peer at once", TERM_MARK, rank)
        return False
    if threading.current_thread() is not threading.main_thread():
        logger.warning("%s not armed rank %d: serve runs outside the main thread", TERM_MARK, rank)
        return False
    try:
        _PEER_TERM["prev"] = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM, _peer_term_handler)
    except Exception as exc:  # noqa: BLE001
        logger.warning("%s not armed rank %d: %r", TERM_MARK, rank, exc)
        return False
    _PEER_TERM["armed"] = True
    logger.info("%s ON rank %d hold_s=%.1f: a SIGTERM (docker stop hits host and peers at once) is held until the host has left, so no "
                "host GPU work runs on the windows of a dead peer (stop only; switch FLLIPER_FORMHP_PEER_TERM_HOLD)", TERM_MARK, rank,
                _PEER_TERM["hold_s"])
    return True


def peer_term_finish(reason: str) -> None:
    """Peer, after the serve loop: a held SIGTERM ends the process now (default action, exit code -15 as before); without one the
    previous SIGTERM action comes back."""
    import signal

    if not _PEER_TERM["armed"]:
        return
    _PEER_TERM["armed"] = False
    at = float(_PEER_TERM["at"] or 0.0)
    if not at:
        try:
            signal.signal(signal.SIGTERM, _PEER_TERM["prev"] if _PEER_TERM["prev"] is not None else signal.SIG_DFL)
        except Exception:  # noqa: BLE001
            pass
        return
    logger.info("%s rank %d: released after %.0f ms (%s); the process ends by the held SIGTERM", TERM_MARK, _PEER_TERM["rank"],
                (time.monotonic() - at) * 1000.0, reason)
    try:
        for h in logging.getLogger().handlers:
            h.flush()
    except Exception:  # noqa: BLE001
        pass
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    os.kill(os.getpid(), signal.SIGTERM)


def peer_stop_predicate(board: DetachBoard, host_rank: int, *, host_timeout_s: float = 120.0,
                        alive: Callable[[int], bool] = pid_alive, pid_every_s: float = 0.5) -> Callable[[], Optional[str]]:
    """Peer side: returns a callable that answers ``None`` (keep serving) or the reason to stop."""
    last_pid_check = [0.0]
    hits = [0]

    def why() -> Optional[str]:
        if board.shutdown_requested():
            return SHUTDOWN_REASON
        st = board.state(host_rank)
        if st in (STATE_EXITED, STATE_ERROR):
            return f"host state={STATE_NAME[st]} ({board.reason(host_rank) or 'no reason'})"
        now = time.monotonic()
        term_at = _PEER_TERM["at"]   # formhp-teardown-1108: a held SIGTERM checks the host pid on every call
        if term_at or now - last_pid_check[0] >= pid_every_s:
            last_pid_check[0] = now
            pid = board.pid(host_rank)
            if pid and not alive(pid):
                return f"host pid {pid} is gone"
            if term_at and now - term_at >= _PEER_TERM["hold_s"]:
                return f"{TERM_DEADLINE} ({_PEER_TERM['hold_s']:.1f} s, host pid {pid} still alive)"
            if board.beat_age_s(host_rank) > host_timeout_s:
                hits[0] += 1
                if hits[0] >= 2:
                    return f"host heartbeat silent for {board.beat_age_s(host_rank):.1f} s (> {host_timeout_s:.0f} s)"
            else:
                hits[0] = 0
        return None

    return why


def serve_detached_peer(peer_rt: Any, board: DetachBoard, rank: int, host_rank: int, *,
                        host_timeout_s: float = 120.0, alive: Callable[[int], bool] = pid_alive) -> str:
    """The detached peer's whole life after boot: serve the exchange until the host goes away. Returns the stop
    reason; an exception is recorded on the board (state=error, the host names it) and re-raised."""
    board.host_rank = int(host_rank)   # formhp-idleloop-1112: the host's state words ring the blocked peers (only the host's)
    why = peer_stop_predicate(board, host_rank, host_timeout_s=host_timeout_s, alive=alive)
    stop_reason: List[str] = []

    def should_stop() -> bool:
        r = why()
        if r is not None:
            stop_reason.append(r)
            return True
        return False

    ex = getattr(peer_rt, "exchange", None)
    if ex is not None and hasattr(ex, "liveness"):
        def _host_liveness(counterparty: int) -> Optional[str]:
            if counterparty != host_rank:
                return None
            r = why()
            return None if r is None or r == SHUTDOWN_REASON or r.startswith(TERM_DEADLINE) else r

        ex.liveness = _host_liveness
        _wire_deadline_dump(ex, board)
    arm_peer_term_hold(rank)   # formhp-teardown-1108
    board.set_state(rank, STATE_SERVING, "serve_forever on the exchange")
    logger.info("FORMHP-DETACH PEER rank %d SERVING: scheduler left, flag loop on the exchange (host rank %d)", rank, host_rank)
    try:
        rounds = peer_rt.serve_forever(should_stop)
    except BaseException as exc:
        board.set_state(rank, STATE_ERROR, f"{type(exc).__name__}: {exc}", code=1)
        logger.error("FORMHP-DETACH PEER rank %d ERROR: %s: %s", rank, type(exc).__name__, exc)
        raise
    reason = stop_reason[-1] if stop_reason else "serve loop returned"
    board.set_state(rank, STATE_EXITED, reason)
    logger.info("FORMHP-DETACH PEER rank %d EXIT after %s rounds: %s", rank, rounds, reason)
    return reason


# --------------------------------------------------------------------------- groups
#: The original attribute dicts of collapsed coordinators: kept alive so their NCCL / gloo / barlink objects are
#: never destroyed (a communicator destroy mid-serve is not ours to risk).
_COLLAPSED_ORIGINALS: List[Dict[str, Any]] = []


def collapse_group(coord: Any, twin: Any) -> Dict[str, Any]:
    """Turn ``coord`` IN PLACE into a single-rank copy of ``twin`` (identity kept, so every captured reference
    sees ``world_size == 1``). ``unique_name`` stays (the custom-op registry resolves it to this object).
    Returns the original attribute dict (also retained module-wide)."""
    orig = dict(vars(coord))
    keep = {"unique_name": orig.get("unique_name")} if "unique_name" in orig else {}
    vars(coord).update({k: v for k, v in vars(twin).items() if k != "unique_name"})
    vars(coord).update(keep)
    coord._formhp_detached = True
    _COLLAPSED_ORIGINALS.append(orig)
    return orig


def _coordinator_class():
    from flliper.srt.distributed.parallel_state import GroupCoordinator

    return GroupCoordinator


def build_single_rank_twin(world: Any, name: str = "formhp_solo") -> Any:
    """COLLECTIVE (every rank of the world, same point): one single-rank list per rank, the ``_DRAFT_WORLD``
    shape of parallel_state.initialize_draft_pp_group (no pynccl, no custom allreduce, no symm-mem)."""
    import torch

    GroupCoordinator = _coordinator_class()
    backend = torch.distributed.get_backend(world.device_group)
    return GroupCoordinator(
        group_ranks=[[r] for r in range(int(world.world_size))],
        local_rank=int(world.local_rank),
        torch_distributed_backend=backend,
        use_pynccl=False,
        use_pymscclpp=False,
        use_custom_allreduce=False,
        use_torch_symm_mem_all_reduce=False,
        use_hpu_communicator=False,
        use_xpu_communicator=False,
        use_npu_communicator=False,
        group_name=name,
    )


def multi_rank_coordinators(module: Any = None) -> Dict[str, Any]:
    """Every distinct GroupCoordinator of this process with world_size > 1 (name -> object): the parallel_state
    globals AND the module's registry of every constructed coordinator (``_groups``, weakrefs by unique name), so
    a coordinator only a component holds is collapsed too."""
    if module is None:
        from flliper.srt.distributed import parallel_state as module  # type: ignore[no-redef]
    GroupCoordinator = _coordinator_class()
    out: Dict[str, Any] = {}
    seen = set()
    cands: List[Tuple[str, Any]] = sorted((n, v) for n, v in vars(module).items() if isinstance(v, GroupCoordinator))
    for uname, ref in sorted(dict(getattr(module, "_groups", {}) or {}).items()):
        try:
            obj = ref()
        except TypeError:
            obj = None
        if obj is not None:
            cands.append((f"registry:{uname}", obj))
    for name, val in cands:
        if isinstance(val, GroupCoordinator) and int(getattr(val, "world_size", 1)) > 1 and id(val) not in seen:
            seen.add(id(val))
            out[name] = val
    return out


def release_group_transports(module: Any = None) -> List[Dict[str, Any]]:
    """Every rank, behind the last collective: the barlink transports of the multi-rank groups are closed, and what they carried since the start is said. A host transport gives back its page-locked
    segment with that (Qwen 28.12.: 2 x 800 MiB stood idle for the whole run), a BAR1 one its window. A group whose collectives sit in a captured graph keeps its own: the graph's kernels use it.
    A collective that comes all the same is refused by name (``BarlinkCommunicator._select``)."""
    from flliper.srt.distributed.device_communicators.barlink import transport_captured_launches

    out: List[Dict[str, Any]] = []
    for name, c in multi_rank_coordinators(module).items():
        comm = getattr(c, "barlink_comm", None)
        if comm is None or getattr(comm, "_closed", False):
            continue
        shm = getattr(getattr(comm, "transport", None), "_shm", None)
        d = {"group": str(getattr(c, "unique_name", "") or name), "transport": str((getattr(comm, "state", None) or {}).get("achieved", "?")),
             "traffic": {k: tuple(v) for k, v in (getattr(comm, "traffic", None) or {}).items()}, "mib": int(getattr(shm, "size", 0) or 0) / 2**20, "closed": False}
        if groups_end_with_the_start() and not transport_captured_launches(comm):
            comm.close()
            d["closed"] = True
        n, b = (sum(v[i] for v in d["traffic"].values()) for i in (0, 1))
        logger.info("FORMHP-DETACH group %r (barlink %s): %d tensor collective(s), %d B since the start%s, none from here on; %s", d["group"], d["transport"], n, b,
                    " (" + ", ".join(f"{k} {v[0]}x {v[1]} B" for k, v in sorted(d["traffic"].items())) + ")" if n else "",
                    f"its transport is closed, {d['mib']:.0f} MiB of page-locked RAM go back" if d["closed"] else f"its transport stays ({d['mib']:.0f} MiB of page-locked RAM)")
        out.append(d)
    return out


def collapse_process_groups(coords: Mapping[str, Any], twin: Any) -> Tuple[List[str], set, set]:
    """Collapse every coordinator in ``coords`` onto ``twin``. Returns (names, old cpu pgs, old device pgs)."""
    old_cpu, old_dev = set(), set()
    names = []
    for name, c in coords.items():
        if getattr(c, "cpu_group", None) is not None:
            old_cpu.add(c.cpu_group)
        if getattr(c, "device_group", None) is not None:
            old_dev.add(c.device_group)
        collapse_group(c, twin)
        names.append(f"{name}({getattr(c, 'unique_name', '?')})")
    return names, old_cpu, old_dev


# --------------------------------------------------------------------------- guard
_GUARDED_FUNCS = (
    "all_reduce", "broadcast", "all_gather", "all_gather_into_tensor", "reduce_scatter", "reduce_scatter_tensor",
    "all_gather_object", "broadcast_object_list", "gather_object", "scatter_object_list", "barrier",
    "monitored_barrier", "reduce", "gather", "scatter", "all_to_all", "all_to_all_single", "send", "recv",
    "isend", "irecv", "batch_isend_irecv", "_all_gather_base", "_reduce_scatter_base",
)


#: formhp-pfsockel-1108: the collectives whose ONE-rank form is the identity (in place / no data moves) -- answered without gloo on a
#: single-rank group. Not the gather / scatter family: their one-rank form copies into an output (all_gather_object even pickles).
_SOLO_IDENTITY = frozenset(("all_reduce", "reduce", "broadcast", "barrier"))
#: positional index of ``async_op`` per identity collective (torch.distributed signatures)
_ASYNC_POS = {"all_reduce": 3, "broadcast": 3, "reduce": 4, "barrier": 1}
#: the host's installed guard (FORMHP-PFGAP reads its counter); None in every other process
_GUARD: Dict[str, Any] = {"g": None}


def _solo_skip_on() -> bool:
    try:
        return bool(_envs().FLLIPER_FORMHP_SOLO_COLL_SKIP.get())
    except Exception:  # noqa: BLE001 -- env layer not up: the variable itself
        raw = str(os.environ.get("FLLIPER_FORMHP_SOLO_COLL_SKIP", "") or "").strip().lower()
        return raw not in ("0", "false", "off", "no")


def _async_op(name: str, args: tuple, kwargs: dict) -> bool:
    if "async_op" in kwargs:
        return bool(kwargs["async_op"])
    i = _ASYNC_POS.get(name)
    return bool(args[i]) if i is not None and len(args) > i else False


class _DoneWork:
    """formhp-pfsockel-1108: the Work of an answered one-rank collective -- complete, successful, nothing to wait for."""

    def wait(self, timeout: Any = None) -> bool:
        return True

    def is_completed(self) -> bool:
        return True

    def is_success(self) -> bool:
        return True

    def exception(self) -> None:
        return None

    def result(self) -> list:
        return []

    def synchronize(self) -> None:
        return None

    def get_future(self) -> Any:
        import torch

        fut = torch.futures.Future()
        fut.set_result([])
        return fut


def collective_counts() -> Optional[Tuple[int, int]]:
    """formhp-pfsockel-1108: ``(calls, skipped)`` of the host's guard since install; None when no guard is installed (not the detached
    host). FORMHP-PFGAP prints the delta of one prefill pass."""
    g = _GUARD.get("g")
    if g is None:
        return None
    return int(g.calls), int(g.skipped)


def _call_site(skip: int = 2) -> str:
    f = sys._getframe(skip)
    while f is not None and f.f_code.co_filename == __file__:
        f = f.f_back
    if f is None:
        return "?"
    return f"{f.f_code.co_filename}:{f.f_lineno} in {f.f_code.co_name}"


class DetachedCollectiveGuard:
    """Wraps the ``torch.distributed`` collectives (attribute-looked-up callers) of the detached host: a call on
    one of ``poisoned`` (the pre-detach multi-rank ProcessGroups) or on the default WORLD group raises
    :class:`FormhpDetachedCollective` with the call site. Calls on any other group (the single-rank twins)
    pass through untouched."""

    def __init__(self, poisoned: Iterable[Any], *, dist: Any = None, world_poisoned: bool = True):
        if dist is None:
            import torch.distributed as dist  # type: ignore[no-redef]
        self.dist = dist
        self.poisoned_ids = {id(p) for p in poisoned if p is not None}
        self._keep = [p for p in poisoned if p is not None]
        self.world_poisoned = world_poisoned
        self.originals: Dict[str, Callable] = {}
        #: (module, global name, original) of every ``from torch.distributed import <fn>`` alias in a flliper module
        #: that was rebound to the wrapper (formhp-collectives-1026: scheduler.py / request_receiver.py import
        #: ``barrier`` by name; an attribute patch alone never reaches those calls, which then HANG instead of raising)
        self.aliases: List[Tuple[Any, str, Callable]] = []
        self.hits: List[str] = []
        #: formhp-pfsockel-1108: every collective call that reached the guard (``calls``), of them answered without gloo
        #: (``skipped``, FLLIPER_FORMHP_SOLO_COLL_SKIP), per function name -- FORMHP-PFGAP reads the delta of one prefill pass
        self.calls = 0
        self.skipped = 0
        self.by_name: Dict[str, int] = {}
        self.solo_skip = _solo_skip_on()

    def _group_of(self, name: str, args: tuple, kwargs: dict) -> Tuple[bool, Any]:
        if "group" in kwargs:
            return True, kwargs["group"]
        for a in args:
            if self._is_pg(a):
                return True, a
        return False, None

    def _is_pg(self, obj: Any) -> bool:
        if id(obj) in self.poisoned_ids:
            return True
        PG = getattr(self.dist, "ProcessGroup", None)
        return PG is not None and isinstance(obj, PG)

    def _blocked(self, name: str, args: tuple, kwargs: dict) -> Optional[str]:
        if name == "batch_isend_irecv":
            return "point-to-point batch on the detached host"
        found, group = self._group_of(name, args, kwargs)
        if found and group is not None:
            if id(group) in self.poisoned_ids:
                return "a pre-detach multi-rank group"
            # Any OTHER multi-rank group (one a component created for itself, e.g. a prefetch sync group): on the
            # detached host no group with a second member is legitimate any more.
            try:
                n = int(self.dist.get_world_size(group=group))
            except Exception:  # noqa: BLE001 - not a group we can size: let torch decide
                return None
            return f"a {n}-rank group created before detach" if n > 1 else None
        if not self.world_poisoned:
            return None
        world = getattr(getattr(self.dist, "group", None), "WORLD", None)
        if group is None or group is world:
            return "the default WORLD group (it still contains the peers)"
        return None

    def install(self) -> "DetachedCollectiveGuard":
        for name in _GUARDED_FUNCS:
            fn = getattr(self.dist, name, None)
            if fn is None or getattr(fn, "_formhp_guarded", False):
                continue
            self.originals[name] = fn
            setattr(self.dist, name, self._wrap(name, fn))
        self._wrap_module_aliases()
        _GUARD["g"] = self
        logger.info("FORMHP-SOLO-COLL-SKIP %s ops=%s scope=single-rank gloo groups of the detached host (identity; a multi-rank "
                    "group still raises) counter=FORMHP-PFGAP collectives_n/coll_skipped (switch FLLIPER_FORMHP_SOLO_COLL_SKIP)",
                    "ON" if self.solo_skip else "OFF", ",".join(sorted(_SOLO_IDENTITY)))
        return self

    def _wrap_module_aliases(self, modules: Optional[Mapping[str, Any]] = None) -> None:
        """Rebind ``from torch.distributed import barrier``-style globals of the flliper modules to the wrappers."""
        by_id = {id(fn): name for name, fn in self.originals.items()}
        if not by_id:
            return
        mods = sys.modules if modules is None else modules
        for mname, mod in list(mods.items()):
            if mod is None or not (mname == "flliper" or mname.startswith("flliper.")) or mname == __name__:
                continue
            g = getattr(mod, "__dict__", None)
            if not isinstance(g, dict):
                continue
            for gname, val in list(g.items()):
                name = by_id.get(id(val))
                if name is None:
                    continue
                g[gname] = getattr(self.dist, name)
                self.aliases.append((mod, gname, val))

    def _wrap(self, name: str, fn: Callable) -> Callable:
        guard = self

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            guard.calls += 1
            guard.by_name[name] = guard.by_name.get(name, 0) + 1
            why = guard._blocked(name, args, kwargs)
            if why is None and guard.solo_skip and name in _SOLO_IDENTITY and guard._single_rank_gloo(args, kwargs):
                # formhp-pfsockel-1108: a world of one -- the reduce / broadcast / barrier of one rank is the identity, no peer
                # can be waiting on it (_blocked let it through: the group has exactly one member)
                guard.skipped += 1
                return _DoneWork() if _async_op(name, args, kwargs) else None
            if why is not None:
                site = _call_site()
                guard.hits.append(f"{name}@{site}")
                raise FormhpDetachedCollective(
                    f"FORMHP-DETACH: torch.distributed.{name} on {why} issued on the detached host at {site}. The "
                    "peers left the scheduler (peer detach): nobody joins this collective. Rebind this site to the "
                    "single-rank group in formhp_detach.rebind_host_scheduler (or gate it on world_size == 1)."
                )
            return fn(*args, **kwargs)

        wrapper._formhp_guarded = True  # type: ignore[attr-defined]
        return wrapper

    def _single_rank_gloo(self, args: tuple, kwargs: dict) -> bool:
        """formhp-pfsockel-1108: the call names a group with exactly ONE member on the gloo backend (the host's single-rank twins).
        WORLD / no group / an unsizable group / another backend (a one-rank NCCL group orders streams): False -- the call runs."""
        found, group = self._group_of("", args, kwargs)
        if not found or group is None:
            return False
        try:
            if int(self.dist.get_world_size(group=group)) != 1:
                return False
            get_backend = getattr(self.dist, "get_backend", None)
            return get_backend is not None and str(get_backend(group)).lower() == "gloo"
        except Exception:  # noqa: BLE001 -- unsizable: let torch run it
            return False

    def uninstall(self) -> None:
        if _GUARD.get("g") is self:
            _GUARD["g"] = None
        for name, fn in self.originals.items():
            setattr(self.dist, name, fn)
        self.originals.clear()
        for mod, gname, val in self.aliases:
            mod.__dict__[gname] = val
        self.aliases.clear()


# --------------------------------------------------------------------------- host rebinding
_PS_SINGLE = {"tp_rank": 0, "tp_size": 1, "attn_tp_rank": 0, "attn_tp_size": 1, "attn_cp_rank": 0,
              "attn_cp_size": 1, "moe_ep_rank": 0, "moe_ep_size": 1, "moe_dp_rank": 0, "moe_dp_size": 1}
_SCHED_GROUP_ATTRS = ("tp_group", "attn_tp_group", "attn_cp_group", "dp_tp_group", "pp_group", "world_group")
_SCHED_CPU_ATTRS = (("tp_cpu_group", "tp_group"), ("attn_tp_cpu_group", "attn_tp_group"),
                    ("attn_cp_cpu_group", "attn_cp_group"))
_COMPONENT_ATTRS = ("request_receiver", "output_streamer", "load_inquirer")


def _replace_ps(ps: Any) -> Any:
    if ps is None or not dataclasses.is_dataclass(ps):
        return ps
    names = {f.name for f in dataclasses.fields(ps)}
    upd = {k: v for k, v in _PS_SINGLE.items() if k in names}
    return dataclasses.replace(ps, **upd)


def _scan_rebind(obj: Any, label: str, old_cpu: set, old_dev: set, twin: Any, sites: List[str]) -> None:
    """One level of ``obj.__dict__``: ProcessGroup handles of the old groups -> the twin's; SpecTpSync ->
    rebuilt over the (collapsed) TP coordinator; HiCache world sizes -> 1."""
    if obj is None:
        return
    d = _attr_items(obj)
    if d is None:
        return
    try:
        from flliper.srt.speculative.spec_tp_sync import SpecTpSync
    except Exception:  # noqa: BLE001
        SpecTpSync = None  # type: ignore[assignment]
    old_cpu_ids = {id(g) for g in old_cpu}
    old_dev_ids = {id(g) for g in old_dev}
    for k, v in list(d.items()):
        if id(v) in old_cpu_ids:
            _set_attr(obj, k, twin.cpu_group)
            sites.append(f"{label}.{k}: cpu group -> single-rank")
        elif id(v) in old_dev_ids:
            _set_attr(obj, k, twin.device_group)
            sites.append(f"{label}.{k}: device group -> single-rank")
        elif _looks_like_pg(v) and _pg_world(v) > 1:
            gloo = _pg_backend(v) == "gloo"
            _set_attr(obj, k, twin.cpu_group if gloo else twin.device_group)
            sites.append(f"{label}.{k}: own {_pg_world(v)}-rank {'gloo' if gloo else 'device'} group -> single-rank")
        elif SpecTpSync is not None and isinstance(v, SpecTpSync):
            _set_attr(obj, k, SpecTpSync(v._tp_group))
            sites.append(f"{label}.{k}: SpecTpSync rebuilt (sites off at world_size 1)")
        elif isinstance(v, list) and v and all(id(g) in old_cpu_ids | old_dev_ids or _looks_like_pg(g) for g in v) \
                and any(id(g) in old_cpu_ids | old_dev_ids or _pg_world(g) > 1 for g in v):
            _set_attr(obj, k, [])
            sites.append(f"{label}.{k}: {len(v)} multi-rank group(s) dropped")
    for k in ("tp_world_size", "attn_tp_world_size", "tp_size_for_cache"):
        was = d.get(k)
        if isinstance(was, int) and was > 1 and label.split(".")[-1] in ("tree_cache", "cache_controller"):
            _set_attr(obj, k, 1)
            sites.append(f"{label}.{k}: {was} -> 1")


def _attr_items(obj: Any) -> Optional[Dict[str, Any]]:
    """The instance attributes of ``obj``: its ``__dict__`` or, for a ``slots=True`` dataclass (the scheduler
    components: weight updater, request receiver, ...), its dataclass fields. None = nothing to scan."""
    d = getattr(obj, "__dict__", None)
    if isinstance(d, dict):
        return d
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        out: Dict[str, Any] = {}
        for f in dataclasses.fields(obj):
            try:
                out[f.name] = getattr(obj, f.name)
            except AttributeError:
                continue
        return out
    return None


def _set_attr(obj: Any, name: str, value: Any) -> None:
    """``setattr`` that also rebinds a frozen dataclass field in place (identity kept: lambdas and other components
    that captured the object keep seeing the rebound value)."""
    try:
        setattr(obj, name, value)
    except (dataclasses.FrozenInstanceError, AttributeError):
        object.__setattr__(obj, name, value)


def _is_fork_component(v: Any) -> bool:
    """An object of a fork class worth one more rebind level (a component a scheduler / worker / runner holds):
    not a primitive, container, type, module, function, tensor, ProcessGroup or GroupCoordinator (those are
    collapsed in place)."""
    if v is None or isinstance(v, (type, int, float, str, bytes, bool, tuple, list, dict, set, frozenset)):
        return False
    mod = getattr(type(v), "__module__", "") or ""
    if not (mod == "flliper" or mod.startswith("flliper.")):
        return False
    if callable(v) and not hasattr(v, "__dict__") and not dataclasses.is_dataclass(v):
        return False
    try:
        if isinstance(v, _coordinator_class()):
            return False
    except Exception:  # noqa: BLE001 - parallel_state not importable: no coordinator to skip
        pass
    return _attr_items(v) is not None


def _looks_like_pg(g: Any) -> bool:
    try:
        import torch.distributed as dist

        return isinstance(g, dist.ProcessGroup)
    except Exception:  # noqa: BLE001
        return False


def _pg_world(g: Any) -> int:
    try:
        import torch.distributed as dist

        return int(dist.get_world_size(group=g))
    except Exception:  # noqa: BLE001
        return 1


def _pg_backend(g: Any) -> str:
    try:
        import torch.distributed as dist

        return str(dist.get_backend(g))
    except Exception:  # noqa: BLE001
        return ""


def _draft_and_target(scheduler: Any) -> Tuple[Any, Any, Any]:
    """(draft worker or None, target tp worker, target model runner)."""
    w = getattr(scheduler, "tp_worker", None)
    draft = getattr(scheduler, "draft_worker", None)
    target = getattr(w, "target_worker", None) or getattr(draft, "target_worker", None) or \
        getattr(draft, "_target_worker", None)
    if target is None:
        target = w
    else:
        draft = draft or w
    mr = getattr(target, "model_runner", None)
    return draft, target, mr


def rebind_host_scheduler(scheduler: Any, twin: Any, old_cpu: set, old_dev: set) -> List[str]:
    """Rebind what the host Scheduler cached at init (the phase cutover's steps 3, 4, 4b): ``ps``, raw group
    handles, the components that hold them, the HiCache tree + controller, the speculative workers' sync. The
    coordinators themselves were collapsed in place (same objects)."""
    sites: List[str] = []
    ps = getattr(scheduler, "ps", None)
    new_ps = _replace_ps(ps)
    if new_ps is not ps:
        scheduler.ps = new_ps
        sites.append(f"scheduler.ps: tp_size {getattr(ps, 'tp_size', '?')} -> {getattr(new_ps, 'tp_size', '?')}")
    for cpu_attr, coord_attr in _SCHED_CPU_ATTRS:
        coord = getattr(scheduler, coord_attr, None)
        if coord is not None and hasattr(scheduler, cpu_attr) and getattr(coord, "_formhp_detached", False):
            if getattr(scheduler, cpu_attr) is not coord.cpu_group:
                setattr(scheduler, cpu_attr, coord.cpu_group)
                sites.append(f"scheduler.{cpu_attr} -> single-rank")
    for comp_attr in _COMPONENT_ATTRS:
        comp = getattr(scheduler, comp_attr, None)
        if comp is None or not dataclasses.is_dataclass(comp):
            continue
        names = {f.name for f in dataclasses.fields(comp)}
        upd: Dict[str, Any] = {}
        if "ps" in names:
            upd["ps"] = scheduler.ps
        for g in ("tp_group", "attn_tp_group", "attn_cp_group"):
            if g in names and hasattr(scheduler, g):
                upd[g] = getattr(scheduler, g)
        for cpu_attr, _ in _SCHED_CPU_ATTRS:
            if cpu_attr in names and hasattr(scheduler, cpu_attr):
                upd[cpu_attr] = getattr(scheduler, cpu_attr)
        if upd:
            setattr(scheduler, comp_attr, dataclasses.replace(comp, **upd))
            sites.append(f"scheduler.{comp_attr}: {sorted(upd)} rebound")
    draft, target, mr = _draft_and_target(scheduler)
    tree = getattr(scheduler, "tree_cache", None)
    ctrl = getattr(tree, "cache_controller", None)
    bases = (("scheduler", scheduler), ("scheduler.tree_cache", tree),
             ("scheduler.tree_cache.cache_controller", ctrl), ("scheduler.tp_worker", getattr(scheduler, "tp_worker", None)),
             ("draft_worker", draft), ("target_worker", target), ("target_model_runner", mr),
             ("draft_model_runner", getattr(draft, "draft_model_runner", None)))
    for label, obj in bases:
        _scan_rebind(obj, label, old_cpu, old_dev, twin, sites)
    _rebind_components(bases, old_cpu, old_dev, twin, sites, old_ps=ps, new_ps=scheduler.ps if new_ps is not ps else None)
    _rebind_group_sizes(scheduler, sites)
    return sites


def _rebind_components(bases: Sequence[Tuple[str, Any]], old_cpu: set, old_dev: set, twin: Any,
                       sites: List[str], *, old_ps: Any = None, new_ps: Any = None) -> None:
    """formhp-collectives-1026: ONE more level below every base object. The components a scheduler / worker / runner
    built at init copied the raw group handle out of the scheduler before detach (``grammar_manager.grammar_sync_group``
    = the old dp_tp cpu group, ``weight_updater.tp_cpu_group``, ``profiler_manager.dp_tp_cpu_group``, the sampler's
    ``tp_sync_group``, ...); the one-level scan of the bases never reached them, so their first collective raised
    FormhpDetachedCollective (or, through a from-imported name, hung)."""
    seen = {id(o) for _, o in bases if o is not None}

    def _ps_of(obj: Any, label: str) -> None:
        # the init-time copy of the scheduler's ParallelState (tp_size 3): dp_attn_adapter, metrics, kv events,
        # profiler, the tree cache -- the three _COMPONENT_ATTRS were the only ones rebound
        if new_ps is not None and old_ps is not None and (_attr_items(obj) or {}).get("ps") is old_ps:
            _set_attr(obj, "ps", new_ps)
            sites.append(f"{label}.ps: tp_size {getattr(old_ps, 'tp_size', '?')} -> {getattr(new_ps, 'tp_size', '?')}")

    for plabel, parent in bases:
        if parent is None:
            continue
        if plabel != "scheduler":
            _ps_of(parent, plabel)
        for k, v in list((_attr_items(parent) or {}).items()):
            if id(v) in seen or not _is_fork_component(v):
                continue
            seen.add(id(v))
            _scan_rebind(v, f"{plabel}.{k}", old_cpu, old_dev, twin, sites)
            _ps_of(v, f"{plabel}.{k}")


#: Group SIZES a component cached next to its handle at init (the handle alone is rebound by _rebind_components).
#: (scheduler attribute, field) -> the value of a world of one.
_CACHED_GROUP_SIZES = (("grammar_manager", "grammar_sync_size"),)


def _rebind_group_sizes(scheduler: Any, sites: List[str]) -> None:
    """``GrammarManager.get_ready_grammar_requests`` sizes its all_gather_object list from ``grammar_sync_size`` (3);
    on the single-rank group two of the three slots stay None and ``set.intersection`` raises TypeError."""
    for attr, field_name in _CACHED_GROUP_SIZES:
        comp = getattr(scheduler, attr, None)
        was = getattr(comp, field_name, None) if comp is not None else None
        if isinstance(was, int) and not isinstance(was, bool) and was > 1:
            _set_attr(comp, field_name, 1)
            sites.append(f"scheduler.{attr}.{field_name}: {was} -> 1")


#: True in the detached host process once its groups are collapsed (read by the few sites that cannot be rebound:
#: a WORLD collective by a from-imported name, e.g. ``handle_rpc_request``'s ``barrier()``).
_HOST_DETACHED = False


def host_is_detached() -> bool:
    """True only in a Form B host process after peer detach (a world of one); False everywhere else."""
    return _HOST_DETACHED


def _mark_host_detached() -> None:
    global _HOST_DETACHED
    _HOST_DETACHED = True


def mark_scheduler_solo(scheduler: Any) -> List[str]:
    """formhp-legacy-1026: the host scheduler is a world of one from here on -- ``Scheduler._formhp_solo`` skips the
    per-round flip / head-vote / census hooks, and the per-round 'Decode rank batch' line is sampled (FORMHP-ROUND
    carries every round). Returns the rebind-site labels for the FORMHP-DETACH HOST line."""
    sites: List[str] = []
    try:
        scheduler._formhp_solo = True
        sites.append("scheduler._formhp_solo: per-round flip/vote/census hooks off")
    except Exception:  # noqa: BLE001 -- a slotted stand-in
        pass
    drl = getattr(getattr(scheduler, "metrics_reporter", None), "decode_round_log", None)
    if drl is not None:
        try:
            from flliper.srt.managers.scheduler_components.decode_round_log import FORMHP_SOLO_LOG_EVERY

            drl.log_every = int(FORMHP_SOLO_LOG_EVERY)
            sites.append(f"decode_round_log.log_every: 1 -> {FORMHP_SOLO_LOG_EVERY}")
        except Exception:  # noqa: BLE001
            pass
    return sites


_PG_METHODS = ("all_reduce", "reduce_scatter", "all_gather", "gather", "broadcast", "broadcast_object",
               "broadcast_object_list", "all_gather_object", "send_object", "recv_object", "broadcast_tensor_dict",
               "barrier")


class CollectiveCensusWindow:
    """formhp-legacy-1026 (category 3): count the group collectives a block of boot code issues.

    Wraps the ``torch.distributed`` collectives (``_GUARDED_FUNCS``) and the ``GroupCoordinator`` collective methods
    (a barlink/custom device all_reduce never reaches ``torch.distributed``) for the duration of a ``with`` block and
    restores them on exit. Built for ONE question: does the Form B host's solo-draft construction issue any group
    collective? If it issues none, the peers' meta-device draft SHADOW (whose only job before the detach is to pair
    those collectives) can be dropped without unpairing anything -- the formb12/13 class. Counting only; a call is
    never refused or altered. Names calls by family (``dist.<fn>`` / ``pg:<group>.<method>``) and first call site."""

    def __init__(self, label: str):
        self.label = str(label)
        self.counts: Dict[str, int] = {}
        self.sites: List[str] = []
        self._saved: List[Tuple[Any, str, Any]] = []

    def _note(self, family: str) -> None:
        self.counts[family] = self.counts.get(family, 0) + 1
        if len(self.sites) < 8:
            self.sites.append(f"{family}@{_call_site(3)}")

    def _wrap(self, owner: Any, name: str, family_of: Callable[[tuple], str]) -> None:
        orig = getattr(owner, name, None)
        if orig is None or not callable(orig):
            return
        census = self

        @functools.wraps(orig)
        def counted(*args, **kwargs):
            census._note(family_of(args))
            return orig(*args, **kwargs)

        self._saved.append((owner, name, orig))
        setattr(owner, name, counted)

    def __enter__(self) -> "CollectiveCensusWindow":
        import torch.distributed as dist

        for fn in _GUARDED_FUNCS:
            self._wrap(dist, fn, lambda _a, fn=fn: f"dist.{fn}")
        try:
            from flliper.srt.distributed.parallel_state import GroupCoordinator

            for m in _PG_METHODS:
                self._wrap(GroupCoordinator, m,
                           lambda a, m=m: f"pg:{getattr(a[0], 'unique_name', '?') if a else '?'}.{m}")
        except Exception:  # noqa: BLE001 -- the census is an instrument
            pass
        return self

    def __exit__(self, *exc: Any) -> None:
        for owner, name, orig in reversed(self._saved):
            setattr(owner, name, orig)
        self._saved.clear()

    @property
    def total(self) -> int:
        return int(sum(self.counts.values()))

    def line(self, rank: int, role: str) -> str:
        fam = ",".join(f"{k}={v}" for k, v in sorted(self.counts.items())) or "-"
        verdict = ("collective-free: the peers' draft shadow pairs nothing and can be dropped" if self.total == 0
                   else "issues group collectives: the peers' shadow pairs them -- dropping it would unpair the host")
        return (f"FORMHP-DRAFT-INIT-COLLECTIVES rank={int(rank)} role={role} block={self.label!r} n={self.total} "
                f"families={fam} first_sites={self.sites[:4]} -- {verdict}")


def draft_init_census(label: str = "draft worker construction") -> Optional[CollectiveCensusWindow]:
    """The census window under FLLIPER_FORMHP, ``None`` otherwise (Form A takes no wrapper)."""
    try:
        if not bool(_envs().FLLIPER_FORMHP.get()):
            return None
    except Exception:  # noqa: BLE001
        return None
    return CollectiveCensusWindow(label)


# --------------------------------------------------------------------------- orchestration
@dataclass
class DetachOutcome:
    role: str
    rank: int
    verdict: DetachVerdict
    board: Optional[DetachBoard] = None
    heartbeat: Optional[Heartbeat] = None
    monitor: Optional[PeerHealthMonitor] = None
    guard: Optional[DetachedCollectiveGuard] = None
    sites: List[str] = field(default_factory=list)
    peer_runtime: Any = None
    reservation_listener: Any = None  # formhp-pinning-1027: host side, keeps the board publisher alive

    @property
    def is_peer(self) -> bool:
        return self.verdict.detach and self.role != "host"

    @property
    def is_host(self) -> bool:
        return self.verdict.detach and self.role == "host"

    def serve(self) -> str:
        """Peer: block in the exchange flag loop until the host goes away."""
        if not self.is_peer:
            raise FormhpDetachError("serve() is the detached peer's loop")
        timeout = float(_envs().FLLIPER_FORMHP_DETACH_HOST_TIMEOUT_S.get())
        reason = "serve raised"
        try:
            reason = serve_detached_peer(self.peer_runtime, self.board, self.rank, self.verdict.host_rank,
                                         host_timeout_s=timeout)
            return reason
        finally:
            if self.heartbeat is not None:
                self.heartbeat.stop()
            peer_term_finish(reason)   # formhp-teardown-1108: a held SIGTERM ends the peer now

    def host_exit(self, reason: str = "host scheduler exited", error: bool = False) -> None:
        """Host: tell the peers to stop (shutdown request + own state)."""
        if self.board is None:
            return
        try:
            self.board.host_rank = int(self.verdict.host_rank)
            self.board.request_shutdown()
            self.board.set_state(self.rank, STATE_ERROR if error else STATE_EXITED, reason, code=1 if error else 0)
            if getattr(self.board, "external", ()):
                self.board.unlink()  # formhp-v100-1106: a board kept linked for external partners leaves nothing in tmpfs
        except Exception:  # noqa: BLE001 - at exit
            pass


def run_detach_agreement(rv: Any, role: str, *, requested: bool, draft: Optional[DraftHeadStatus],
                         board_opener: Callable[[Any, int], DetachBoard] = open_board) -> Tuple[DetachVerdict, Optional[DetachBoard]]:
    """The agreement (rendezvous-injected so threads/processes can run it): ONE gather of the declarations, a
    pure verdict (same on every rank, or the same named refusal on every rank), then -- only when detaching --
    the board (one more boot-time rendezvous)."""
    verdict = decide_detach(rv.gather(detach_declaration(rv.rank, role, requested, draft)))
    if not verdict.detach:
        return verdict, None
    from flliper.srt import formhp_topology as _topo

    n_ext = _topo.external_peers()  # formhp-v100-1106: partner processes outside the TP group get board slots too
    board = board_opener(rv, int(rv.world), external=n_ext) if n_ext else board_opener(rv, int(rv.world))
    board.register(rv.rank)
    return dataclasses.replace(verdict, board_path=board.path), board


#: formhp-e1fix-1103 v5b F-b1: this process's host DetachOutcome (None on a peer / without detach) -- a halt outside
#: ``run_scheduler_process`` (FORMHP-NAN-RESPONSE) says ``host_exit(error=True)`` through it before the process ends
_HOST_OUTCOME: Dict[str, Any] = {"out": None}


def host_outcome() -> Optional["DetachOutcome"]:
    return _HOST_OUTCOME["out"]


def detach_after_scheduler_init(scheduler: Any) -> Optional[DetachOutcome]:
    """``run_scheduler_process`` seam, after ``Scheduler(...)`` and before the init info goes to the parent.
    ``None`` = Form B off or detach off (nothing changed). Every rank runs it (boot-time collectives)."""
    e = _envs()
    if not bool(e.FLLIPER_FORMHP.get()):
        return None
    requested = bool(e.FLLIPER_FORMHP_PEER_DETACH.get())
    from flliper.srt.distributed import parallel_state as ps_mod
    from flliper.srt.formhp_construct import get_process_boot
    from flliper.srt.layers.moe.formhp_transport import GroupRendezvous

    draft, target, mr = _draft_and_target(scheduler)
    got = get_process_boot()
    role = got[1] if got is not None else ("host" if int(getattr(mr, "tp_rank", 0)) == 0 else "peer")
    tp = ps_mod.get_tp_group()
    rv = GroupRendezvous(tp, "formhp detach agreement")
    status = draft_head_status(getattr(mr, "model", None), draft) if role == "host" else None
    # formhp-v100-1106 EARLY BOARD: with external partners the construction opened the board (before the graph attach)
    _early = early_board()
    verdict, board = run_detach_agreement(rv, role, requested=requested, draft=status,
                                          **({"board_opener": _early_board_opener(_early)} if _early is not None else {}))
    from flliper.srt.formhp_precision import log_precision_line

    if not verdict.detach and _early is not None:
        # the external partners joined in the construction and serve through the board: a boot without detach cannot watch them
        if fail_early_board(f"detach refused with external partners: {verdict.reason}") if role == "host" else False:
            _early.unlink()
        raise FormhpDetachRefused(f"FORMHP-V100-JOIN: external partners {list(_early.external)} need the detach (FLLIPER_FORMHP_PEER_DETACH=1), "
                                  f"the agreement refused it: {verdict.reason}")
    if not verdict.detach:
        logger.info("FORMHP-DETACH off: %s (Form B runtime is built at the first forward, peers stay scheduler ranks)",
                    verdict.reason)
        # formhp-seats-1109 (review A2): without the detach the seat runtime never engages -- give the pool its OLD state on EVERY rank (host: zones mapped, ring whole; peers:
        # their replica allocators release the zones' ids), before anything draws. A named, once-only line; inert when the seats were not planned
        try:
            from flliper.srt import formhp_seats as _fseats

            _fseats.map_all_zones(f"no detach: {verdict.reason}")
        except Exception as _fe:  # noqa: BLE001
            if type(_fe).__name__ == "SeatsFallbackFailed":
                raise  # review R1: ids that would be drawable on unmapped pages / a floor ring that masks KV: a hard, named stop (never swallowed)
            logger.exception("FORMHP-SEATS fallback after a refused detach failed (unexpected, not a part failure)")
        # formhp-int8g32-1030: the precision line (experts read "pending": their kernels are chosen at the first forward)
        log_precision_line(mr, draft, role)
        return None
    out = DetachOutcome(role, rv.rank, verdict, board)
    # The Form B runtime now (exchange + its boot agreement; rank-uniform: the verdict is), not at the first
    # forward: the peers need it to serve, and the first forward's _run_formhp_construct is then a no-op.
    if mr is None or not hasattr(mr, "_run_formhp_construct"):
        raise FormhpDetachError("detach: no target model runner with _run_formhp_construct on this rank")
    mr._run_formhp_construct()
    # formhp-int8g32-1030: one FORMHP-PRECISION line per rank -- target + draft loaded, expert kernels self-tested
    log_precision_line(mr, draft, role)
    # The lockstep sentinel (opt-in, FLLIPER_LOCKSTEP_SENTINEL) gathers over its own gloo group every 0.5 s:
    # after detach there is no lockstep to compare. Stopped on EVERY rank, before the last old-group collective.
    try:
        from flliper.srt.distributed.device_communicators import lockstep_sentinel as _ls

        _ls_out = _ls.stop_sentinel()
        if _ls_out is not None:
            logger.info("FORMHP-DETACH lockstep sentinel stopped (%s)", _ls_out)
    except Exception as exc:  # noqa: BLE001 - an instrument
        logger.warning("FORMHP-DETACH lockstep sentinel stop raised %s: %s", type(exc).__name__, exc)
    # Single-rank twin: COLLECTIVE on every rank (each builds the same new_group sequence).
    world = ps_mod.get_world_group()
    twin = build_single_rank_twin(world)
    beat_s = 0.1
    # formhp-pinning-1027: the peers move their whole process off the host's CPU-tier cpus (the host publishes them on the
    # board; the peer re-reads them on every heartbeat), so no peer thread / peer-side helper runs on a worker cpu.
    _early_hb = early_heartbeat() if role == "host" else None   # formhp-v100-1106: the early join's host heartbeat keeps beating
    out.heartbeat = _early_hb if _early_hb is not None else (
        Heartbeat(board, rv.rank, beat_s, on_tick=None if role == "host" else peer_pin_tick(board, rv.rank)).start())
    out.reservation_listener = publish_reservations(board) if role == "host" else None
    # p2p-rest-1228 FORMHP-WAY: how bytes get from card to card, a line a pair and purpose, an ERROR line where they go over the host's RAM (every rank gives its own, the host prints)
    try:
        from flliper.srt import formhp_way_guard as _way

        _way.report(rv.gather, rv.rank, int(verdict.host_rank))
    except Exception as exc:  # noqa: BLE001 - an instrument
        logger.warning("FORMHP-WAY report raised %s: %s", type(exc).__name__, exc)
    # .. and what every card's driver has registered of how much it takes
    from flliper.srt import formhp_registered

    formhp_registered.say("at the end of the start")
    rv.gather("twin-built")  # last collective of this process on the old groups
    # formhp-legacy-1026: the barlink peer watchdog probes peer liveness and polls the BAR1 transports' abort words
    # (a 4-byte D2H + stream sync per tick) for the TP/WORLD collectives -- none of which runs again on any rank. The
    # detach board watches the peers from here on; the watchdog is stopped on EVERY rank.
    try:
        from flliper.srt.distributed.device_communicators import barlink_liveness as _bl

        _wd = _bl.stop_watchdog()
        if _wd is not None:
            logger.info("FORMHP-DETACH barlink peer watchdog stopped (%s): no group collective is left to guard", _wd)
    except Exception as exc:  # noqa: BLE001 - an instrument
        logger.warning("FORMHP-DETACH barlink watchdog stop raised %s: %s", type(exc).__name__, exc)
    try:
        release_group_transports(ps_mod)
    except Exception as exc:  # noqa: BLE001 - memory that stays, nothing that is needed
        logger.warning("FORMHP-DETACH the groups' transports stay: %s: %s", type(exc).__name__, exc)
    if role == "host":
        _HOST_OUTCOME["out"] = out   # formhp-e1fix-1103 v5b F-b1: the nan-response halt says host_exit on the board
        coords = multi_rank_coordinators(ps_mod)
        names, old_cpu, old_dev = collapse_process_groups(coords, twin)
        extra = set(getattr(getattr(getattr(scheduler, "tree_cache", None), "cache_controller", None),
                            "prefetch_sync_groups", None) or [])
        out.sites = [f"collapsed {n}" for n in names] + rebind_host_scheduler(scheduler, twin, old_cpu, old_dev)
        out.guard = DetachedCollectiveGuard(old_cpu | old_dev | extra).install()
        _mark_host_detached()
        out.sites += mark_scheduler_solo(scheduler)
        try:
            # formhp-pdconc-1029 (Q1 pdconc1b MUSS 4): thread B's backend + cuBLAS warm-up, before READY (pipe_writer.send)
            from flliper.srt import formhp_pdconc as _pdc

            _pdc.prepare_side_at_construction(scheduler)
        except Exception as exc:  # noqa: BLE001 - named; long reads then stay on stage 1
            logger.warning("FORMHP-DETACH pdconc side thread not prepared: %s: %s", type(exc).__name__, exc)
        # formhp-peernearoom-1103 (review M4): peer rank -> its card (1 + seat), first by rank order, then from the exchange geometry below
        # formhp-v100-1106: the external partners (board slots after the TP ranks) are watched like the TP peers once they joined
        ext = tuple(getattr(board, "external", ()) or ())
        all_peers = tuple(sorted(int(p) for p in verdict.peers)) + ext
        peer_cards: Dict[int, int] = {int(r): 1 + i for i, r in enumerate(all_peers)}
        _register_host_stop_flag()                                      # review B-M1: the SIGTERM stop flag before any death can be classified
        from flliper.srt import formhp_topology as _topo

        _jd = time.monotonic() + _topo.external_join_timeout_s()
        out.monitor = PeerHealthMonitor(board, all_peers, stale_s=float(e.FLLIPER_FORMHP_DETACH_PEER_STALE_S.get()),
                                        on_failure=lambda r, why: _peer_dead_ledger(board, peer_cards, r, why),
                                        join_deadline={r: _jd for r in ext}).start()
        try:
            from flliper.srt.formhp_worker_forward import get_formhp_host_runtime

            from flliper.srt.layers.moe.formhp_lane import host_exchanges

            # formhp-pdconc1b-lane-1029: every exchange of the host (lane P, lane D, the control channel) asks the same monitor
            for ex in host_exchanges(get_formhp_host_runtime()):
                if hasattr(ex, "liveness"):
                    ex.liveness = out.monitor.check
                    _wire_deadline_dump(ex, board)
                peer_cards.update(_peer_cards_of(ex, all_peers))
        except Exception as exc:  # noqa: BLE001 - runtime missing is a construct error, named there
            logger.warning("FORMHP-DETACH host runtime exchange not wired to the peer monitor: %s", exc)
        if ext:
            # formhp-v100-1106 EARLY JOIN: the external partners joined in the construction (handshakes,
            # pinned + probe + route + serving BEFORE the graph attach: formhp_construct.construct_rank); what is left here is the
            # rest of the join -- their board slots still SERVING, the board file unlinked (ExternalJoin.complete); a failure ends
            # the boot by name
            from flliper.srt.layers.moe import formhp_v100_host as _vh

            try:
                _ej = _vh.early_join()
                if _ej is None:
                    raise _vh.V100JoinError(f"{_vh.MARK}: external partners {list(ext)} on the board, but the construction ran no "
                                            "early join (formhp_construct.construct_for_model_runner)")
                _ej.complete()
            except Exception as exc:  # noqa: BLE001 -- named, then the boot ends
                board.set_state(rv.rank, STATE_ERROR, f"V100 join failed: {exc}"[:180], code=1)
                raise FormhpDetachRefused(f"FORMHP-V100-JOIN: {type(exc).__name__}: {exc}") from exc
        board.set_state(rv.rank, STATE_SERVING, "host scheduler as a world of one")
        import atexit

        atexit.register(out.host_exit, "host process exit")
        logger.info("FORMHP-DETACH HOST rank %d: world of one (peers %s detached, board %s); %d rebind(s): %s",
                    rv.rank, list(verdict.peers), board.path, len(out.sites), "; ".join(out.sites))
        # formhp-bootwindow-1125 (191): from here until the boot's verdict the peers wait for this host with the boot's deadline (a first
        # forward that stalls 16-43 s on cold host memory lost four boots of 25.11. to the 10 s serving deadline)
        from flliper.srt import formhp_boot_window as _bw

        _bw.open_host("host detached, warm phases ahead")
        atexit.register(_bw.close, "host process exit")
    else:
        from flliper.srt.formhp_worker_forward import get_formhp_peer_runtime

        out.peer_runtime = get_formhp_peer_runtime()
        logger.info("FORMHP-DETACH PEER rank %d detached (host rank %d): no scheduler loop from here on",
                    rv.rank, verdict.host_rank)
    return out
