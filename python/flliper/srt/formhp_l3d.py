# SPDX-License-Identifier: Apache-2.0
"""FORMHP-L3D: the persistent disk tier of a Form B server WITHOUT an L2 arena -- written from and read into the stores the server
already holds (line l3, 21.12.2026).

THE RULES (21.12.): the L3 matters most, the L2 can be left out. The L3 is written straight from the
K/V copy in host memory and from the state cache to the NVMe, the K/V and the states of the linear layers, and never so
that it slows a prefill or a decode down. Its size is a setting. What was not used for the longest time
goes first, and a restart keeps the rest. The
design: G1 the store /var/lib/flliper/l3/nc-direct, 150 GiB, 32 GiB kept free, the old l3/nc untouched; G2 the state cache's
host ids get a CPU view (0 bytes) with a clear order -- the CPU reads an id only after its event and under the tree's lock, never while
the card writes it; G3 V1 = the states the tree holds on the path at a turn end (chunk / branch states: V2, next); G4 the runtime A/B
through the switch file's ``FLLIPER_FORMHP_L3D_`` prefix (default ON); G5 k8's blob order, k37's ``solo_l3`` (identity, move aside).

WHAT IT IS
* ONE copy in host RAM. The K/V rows live in the stream's pinned host copy (``MHATokenToKVPoolStreamed``: row = token slot), the index
  keys of a sparse-MQA pool on the card (``index_k_buffer_pool``), the recurrent states of the tree's anchors in the state cache's ids
  (host RAM above the hot range, ``formhp_statecache``). L3D copies FROM them to the NVMe at a turn end and back INTO them on a hit. No
  arena, no second copy, the tree's page size stays 1, no VRAM is taken (every device-side buffer of L3D is mapped pinned host memory).
* Pages of ``P`` tokens (``P`` = the tree's track interval, the raster its states sit on), keyed by the runtime's page-hash chain
  (``mem_cache.utils.get_hash_str``, namespaced by ``extra_key`` -- also the YaRN stage, ``|rope{f}``), file ``kv/<xx>/<16 hex>.p``: every
  attention layer's K, V and index rows of the page, a header with the full 256-bit hash (a 64-bit name collision is a refused read).
  A STATE file per anchor of depth ``d`` (any depth): the chain key at ``floor_P(d)`` + the hash of the tail tokens; the tail's rows, the
  SSM of every recurrent layer, then its conv rows (k8's canonical blob order: temporal of every layer, then conv of every layer).
* A SECTION is what a conversation can lose: the pages behind one state up to the next one, and that state. Without the state behind them nobody can go on from the pages, and without the
  pages of every section in front of it from no state: so a section goes whole, and the last one of a conversation first. All of its files have one time, to the nanosecond
  (:func:`when_of`): the second the conversation was last used, and how deep the state lies. Who deletes the oldest time first, and everything that is as old as that, does it right without
  knowing anything else. The state is the last file of a section to get its name and the first to go: where it is, the section is whole, however the server ended.
* A PAGE BELONGS TO EVERYBODY WHO NEEDS IT, and a time says so by itself: conversations that part in the middle of a section share its first pages, and each page has the time of whoever used it last. So no page is older
  than a state that needs it. That stays true when a state goes alone (a damaged file, a finding in a free list) or a server is ended in the middle of a write, a renewal, an eviction: pages whose time no state has any
  more get that of the next older state, which is as late as anybody who needs them can be, and with none they go first (:meth:`Store._settle`).
* FEWER STATES IN A CONVERSATION THAT RESTS: a state is as large as the pages of a whole section, and only somebody who goes back into the middle of a conversation needs those in the middle. When the store needs room,
  every second one goes first (``FLLIPER_FORMHP_L3D_THIN``) in conversations nobody has used for some hours; the first one stays, and the last three. The pages stay (:meth:`Store._thin`).
* WRITE (persist): ``on_finished`` at the END of ``UnifiedRadixCache.cache_finished_req`` (after the per-path cap: only what the tree
  keeps) takes a tree lock on every state node of the turn's path, records CUDA events on the scheduler's and the forward stream and queues
  a job -- O(path) bookkeeping, no device wait, no disk. The write thread waits the events (G2), gathers the missing pages and states
  (K/V rows by ``memcpy`` from the host copy in C, the index / conv rows through mapped pinned staging on its own stream, the SSM by
  ``memcpy`` from the host id's CPU view), hands the locks back (the scheduler drops them at its next pass) and writes O_DIRECT part files
  that a rename publishes. Content-addressed: a page or state already on disk is not written again.
* READ (restore): ``on_arrival`` queues a lookup for a long prompt; the lookup thread hashes it natively, the C index finds the leading
  page run, the state dict the deepest state on it. ``holds`` keeps the request out of the admission while that runs (O(1) per request
  and pass; never longer than computing those tokens takes here, see THE WAIT). The scheduler's ``service`` plans the restore (the card's own depth along the path, rows
  from the allocator, a cold state id), the read thread reads, checks and scatters (K/V into the host copy in C, index / conv rows H2D, the
  SSM into the host id, the ring blocks of the rows dropped), and the next ``service`` inserts the prefix into the tree. The request's
  match then finds it on the card.
* THE WAIT is worth what it saves: a request waits for the disk as long as computing the tokens it would get takes on this server, by the server's own prompts (``formhp_prefill_tempo``), and is computed then.
  The rows its restore had taken stay the restore's until the read thread is through with them, and go back unused: they are nobody else's while a byte may still come (:meth:`L3D._give_up`).
* A FINDING in a free list (``formhp_pool_rebuild``, where it is switched on): the pages and states this server wrote since its lists were last right go, or -- they
  had not been right once in this start -- lie in ``locked/`` from then on, where nobody looks for them. Files of other starts stay. The rule is that module's, the
  same as for the other file store; here is what it asks for: :meth:`Store.taking` / :meth:`Store.ended` say what is written, :meth:`Store.drop_named` takes it back.
* A DAMAGED FILE, one whose length, header or checksum is not what was written, is nobody's answer: the read fails and the request computes its prompt. The file goes with it (:meth:`L3D._put_aside`), or the page
  computed instead would not be written, because one of that name is there, and every return of every conversation that shares it would end at the same place. (A file gets its name when its last byte is
  written, ``l3d_write_files``: one that is too short is none that is being written.)
* NOTHING IN THE ROUND PATH: the scheduler thread only books (references, events, deques, a dict lookup per waiting request); every bulk
  loop is C (ctypes releases the GIL) or torch on L3D's own low-priority streams; no Python object per page (the C index); no kernel on the
  forward stream; the K/V never crosses PCIe on a write (it lives in host RAM); O_DIRECT keeps the page cache of the model / form files.
  Every CUDA call of the L3D threads passes the capture gate (``formhp_capture_gate.foreign_cuda_gate``), short sections only; the waits
  poll events outside it.

SWITCHES: ``FLLIPER_FORMHP_L3D`` (boot, default ON, 0 = off); at runtime (the switch file, no boot) ``FLLIPER_FORMHP_L3D_PERSIST`` /
``FLLIPER_FORMHP_L3D_RESTORE`` (default 1). ``_DIR`` (the store, default /var/lib/htsglang/l3/nc-direct: the container mounts
/var/lib/flliper/l3 at /var/lib/htsglang/l3 -- a store on the container's root filesystem is refused by name), ``_GIB`` (150), ``_MIN_FREE_GIB``
(32), ``_THIN`` (2: every second state in the middle of a resting conversation goes before anything else does; 4 = three of four, 1 = none), ``_THIN_AFTER_S`` (21600: that long it has to rest),
``_MIN_TOKENS`` (shorter prompts / paths are the card's: 4096), ``_MIN_GAIN`` (a restore must save at least this many prefill
tokens: 512), ``_READ_THREADS`` (O_DIRECT readers per page batch: 8), ``_COPY_THREADS`` (the page build / row scatter split by layer: 4),
``_HOLD_MAX_S`` (the longest wait of all, and the only bound until a prompt has been measured: 60), ``_READY_WAIT_S`` (a lookup right after the boot waits this long for the store's census: 30), ``_FSYNC`` (0).

Fremdprojekte (the line's report carries the table): SGLang HiCache storage (key scheme, lookup -> hold -> load -> insert; its L2 data path
is not taken), LMCache (the same pattern, not taken), the own tree's pageio.c (batched syscalls + part-file publish: taken as a pattern),
``pdflip.launcher.l3_persist_identity`` + k37's ``solo_l3`` (identity, identity file, move aside: taken), k8's blob order (taken), the
stream's ``invalidate_layer_rows`` (taken), the capture gate and the S104 SIGTERM drain (taken)."""

from __future__ import annotations

import collections
import contextlib
import ctypes
import fcntl
import hashlib
import json
import logging
import math
import mmap
import os
import re
import struct
import sys
import threading
import time
import types
from typing import Any, Dict, List, Optional, Sequence, Tuple

from flliper.srt import formhp_l3d_pot as _pot
from flliper.srt import formhp_pool_rebuild as _rebuild  # (stdlib only, loaded with the scheduler)
from flliper.srt import formhp_prefill_tempo as _tempo

logger = logging.getLogger(__name__)

MARK = "FORMHP-L3D"
ENV = "FLLIPER_FORMHP_L3D"
PFX = "FLLIPER_FORMHP_L3D_"
ENV_DIR = PFX + "DIR"
ENV_GIB = PFX + "GIB"
ENV_MIN_FREE_GIB = PFX + "MIN_FREE_GIB"
#: when the disk store needs room, states go out of the middle of conversations nobody has used for a while before anything else goes: 2 = every second one (default), 4 = three of four, 1 = none. The first one of a
#: conversation stays, and the last three; whoever goes back into the middle computes from the state in front of it. Runtime (the switch file)
ENV_THIN = "FLLIPER_FORMHP_L3D_THIN"
#: seconds a conversation has to rest before states go out of its middle (default 21600). Runtime (the switch file)
ENV_THIN_AFTER_S = "FLLIPER_FORMHP_L3D_THIN_AFTER_S"
ENV_PERSIST = PFX + "PERSIST"
ENV_RESTORE = PFX + "RESTORE"
ENV_MIN_TOKENS = PFX + "MIN_TOKENS"
ENV_MIN_GAIN = PFX + "MIN_GAIN"
ENV_READ_THREADS = PFX + "READ_THREADS"
ENV_COPY_THREADS = PFX + "COPY_THREADS"
ENV_HOLD_MAX_S = PFX + "HOLD_MAX_S"
ENV_READY_WAIT_S = PFX + "READY_WAIT_S"
ENV_FSYNC = PFX + "FSYNC"
ENV_ALLOW_ROOTFS = PFX + "ALLOW_ROOTFS"
#: prompts with images in the disk tier (default ON; "0" = text only, as before 22.12.2026; runtime, the switch file)
ENV_IMAGES = PFX + "IMAGES"
DEFAULT_DIR = "/var/lib/htsglang/l3/nc-direct"
FORMAT = "l3d-1"
#: the endings of this build's files; those of the build before, whose files are right and read as well (KEPT); and those of the builds before that, which are not read any more (OLD): a prompt whose new part was a whole number of 64 tokens filed its state a token too early (mamba_component.
#: state_has_key), whoever went on from it computed the keys and values behind it on a text read twice, and nothing in such a file says so. Pages and states change together, for a page that is there is not
#: written again (:meth:`L3D._persist`): the old one would come back beside the new state. The old files stay in the folder (FORMAT and with it the identity are as they were, nothing is moved aside), count
#: against its budget and go first when it needs room, one by one (:meth:`Store.evict_plan`)
#: Why this build does not write under the KEPT endings: whoever goes back to the build before finds everything that one wrote and nothing this one computed. A page or a state that is there is not written
#: again, whichever of the two endings it has.
PAGE_EXT, STATE_EXT, KEPT_PAGE_EXT, KEPT_STATE_EXT, OLD_PAGE_EXT, OLD_STATE_EXT = ".p3", ".s3", ".p2", ".s2", ".p", ".s"
#: damaged files stay on the disk, unread, for whoever wants to look at one: as long as what lies in ``locked/`` is no more than this, and than a hundredth of the budget. One that would be more leaves the disk
DAMAGED_KEEP = 256 << 20
ALIGN = 4096
PAGE_MAGIC = b"L3DPAGE1"
STATE_MAGIC = b"L3DSTAT1"
STATES_BEGIN = (STATE_MAGIC, b"DS41ANC1")                              # (the second: DeepSeek-V4.1's, models/deepseek_v41_disk)
PAGE_HDR = 512
STATE_HDR = 4096
#: page header: magic, version, P, L, row_kv, row_idx, payload bytes, crc32c(payload), the 256-bit chain hash, written (unix s)
PAGE_FMT = "<8sIIIIIQI32sQ"
#: state header: magic, version, P, L, row_kv, row_idx, depth, tail, state layers, SSM bytes of one layer, conv tensors, conv row bytes x4,
#: floor key (256 bit), state key (256 bit), crc32c(body), body bytes
STATE_FMT = "<8sIIIIIQIIQI4Q32s32sIQ"
#: s a turn waits for the write thread, or is in its hand, until the log says where that thread stands (it takes fractions of a second, some seconds for a long conversation that is written for the first time), and
#: s between two such lines
WAITS_LONG_S, WAITS_AGAIN_S = 10.0, 60.0
#: ... and the share of the card's K/V rows, or of its state slots, that turns which wait so long may keep in the tree: whatever becomes of the disk, three quarters are there for prompts
WAITING_SHARE = 0.25
MAX_CONV = 4
HOLD_LOCK_MAX_S = 120.0
#: the times of a conversation's files are renewed when they are older than this (the order a restart reads, to this granularity; the index has the second of the last use)
TOUCH_STALE_S = 3600
#: ... and it takes at most so long to renew one, from the first page to the last
TOUCH_TAKES_S = 60
SEC = 10 ** 9
#: deeper than any prompt: nanoseconds that say more are no time of ours (l3d.c, L3D_DEEPEST: a page whose file does not say that its time is ours never looks as if it were)
DEEPEST = 1 << 24
#: anchors at the end of a conversation that always stay: whoever goes on resumes there, behind the last answer, in front of it or at the beginning of the last message
THIN_KEEP = 3
#: with a state's file: "<depth> <the state in front of it, - = none> <how many it stands for>"
LINK = "user.flliper.l3d.link"
_GIB = float(1 << 30)
_MIB = float(1 << 20)
_POLL_S = 0.0005
_EVENT_WAIT_MAX_S = 300.0


# --------------------------------------------------------------------------------------------------------------- switches
def _env_on(name: str, default: str = "1", env=None) -> bool:
    e = os.environ if env is None else env
    return (e.get(name, default) or default).strip().lower() not in ("0", "false", "no", "off")


def _env_f(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "") or default)
    except ValueError:
        return float(default)


def enabled(env=None) -> bool:
    """The boot switch (default ON) under Form B."""
    return _env_on(ENV, "1", env) and _env_on("FLLIPER_FORMHP", "0", env)


def persist_on() -> bool:
    return _env_on(ENV_PERSIST)


def restore_on() -> bool:
    return _env_on(ENV_RESTORE)


def images_on() -> bool:
    return _env_on(ENV_IMAGES)


def images_keyed(req, ids) -> Tuple[bool, str]:
    """(True, "") when ``ids`` tell this request's images apart by their CONTENT, else (False, why).


    the tree on the card keys an image by the token ids --
    the model's ``pad_input_ids`` writes the pad value of the image's own content hash (``schedule_batch._compute_pad_value``: 2^30 values
    above every vocabulary) over each of its positions before the request is queued. The tier's page chain and state keys hash the SAME ids, in
    order: content and position are in the key. This checks that it is so for THIS request; a placeholder left in the ids would hand one
    image's rows to a prompt with another. ``ids`` may end inside or before an image (a chunk's path): only the positions it has count."""
    import numpy as np

    items = getattr(getattr(req, "multimodal_inputs", None), "mm_items", None)
    if items is None:
        return True, ""
    from flliper.srt.environ import envs
    from flliper.srt.managers.schedule_batch import _compute_pad_value

    if envs.FLLIPER_MM_SKIP_COMPUTE_HASH.get():
        return False, "FLLIPER_MM_SKIP_COMPUTE_HASH: an image's id is drawn per request (it can never be found again)"
    n = len(ids)
    try:
        arr = np.frombuffer(ids, dtype=np.int64)                     # array('q'): the request's own ids, no copy
    except (TypeError, ValueError, BufferError):
        arr = np.asarray(list(ids), dtype=np.int64)
    for i, it in enumerate(items):
        if it is None:
            continue
        h, pv, offs = getattr(it, "hash", None), getattr(it, "pad_value", None), getattr(it, "offsets", None)
        if h is None or pv is None or int(pv) != int(_compute_pad_value(int(h))):
            return False, f"item {i} carries no pad value of its own content hash (hash {h is not None}, pad value {pv})"
        if not offs:
            return False, f"item {i} names no positions"
        for a, b in offs:
            a, e = int(a), min(int(b) + 1, n)
            if a < e and not bool((arr[a:e] == int(pv)).all()):
                return False, f"item {i}: positions {a}..{int(b)} do not carry its content hash"
    return True, ""


def _layer_span(sid: int) -> tuple:
    """(address, distance from one layer's state to the next, bytes of one) of a slot of the state pool, however it lies (formhp_statecache.layer_span)."""
    from flliper.srt.formhp_statecache import layer_span

    return layer_span(int(sid))


def wants_state_cpu_view(env=None) -> bool:
    """formhp_statecache asks at the birth of the state pool: give the host ids a CPU view (G2, 0 bytes)."""
    return enabled(env)


def _align(n: int, a: int = ALIGN) -> int:
    return (int(n) + a - 1) // a * a


# --------------------------------------------------------------------------------------------------------------- geometry
class Geometry:
    """What a page / state file holds, read off the live pools (never a fixed number)."""

    def __init__(self, P: int, L: int, row_kv: int, row_idx: int, m_layers: int, ssm_slot_bytes: int,
                 conv: Sequence[Tuple[Tuple[int, ...], str, int]]):
        self.P, self.L, self.row_kv, self.row_idx = int(P), int(L), int(row_kv), int(row_idx)
        self.m_layers, self.ssm_slot_bytes = int(m_layers), int(ssm_slot_bytes)
        self.conv = [(tuple(int(x) for x in s), str(dt), int(nb)) for s, dt, nb in conv]   # per conv tensor: (one id's layer row shape, dtype, bytes)
        self.row_all = 2 * self.row_kv + self.row_idx          # one token row of one layer in a page
        self.page_payload = self.L * self.P * self.row_all
        self.page_file = _align(PAGE_HDR + self.page_payload)
        self.ssm_bytes = self.m_layers * self.ssm_slot_bytes
        self.conv_bytes = self.m_layers * sum(nb for _s, _d, nb in self.conv)

    def tail_bytes(self, t: int) -> int:
        return self.L * int(t) * self.row_all

    def state_body(self, t: int) -> int:
        return _align(8 * int(t), 64) + self.tail_bytes(t) + self.ssm_bytes + self.conv_bytes

    def state_file(self, t: int) -> int:
        return _align(STATE_HDR + self.state_body(t))

    @staticmethod
    def of(said: dict) -> Optional["Geometry"]:
        """Of what a store's identity says (:meth:`describe`); None: it is of another kind."""
        if said.get("format") != FORMAT:
            return None
        return Geometry(said["page_tokens"], said["attn_layers"], said["row_kv"], said["row_idx"], said["state_layers"], said["ssm_layer_bytes"], said["conv"])

    def describe(self) -> dict:
        return {"format": FORMAT, "page_tokens": self.P, "attn_layers": self.L, "row_kv": self.row_kv, "row_idx": self.row_idx,
                "state_layers": self.m_layers, "ssm_layer_bytes": self.ssm_slot_bytes, "conv": [[list(s), dt, nb] for s, dt, nb in self.conv]}


def shape_of(said: Any) -> Optional[Any]:
    """The numbers of a store's files, as its identity says them (``l3d``): enough to make room in it. None: nobody here knows them."""
    try:
        geo = Geometry.of(said)
        if geo is None and int(said["page_file"]) > 0:                  # (another model's format: its pages are files of one size, and all of them have states)
            geo = types.SimpleNamespace(P=int(said["page_tokens"]), page_file=int(said["page_file"]), m_layers=1)
        return geo
    except (AttributeError, KeyError, TypeError, ValueError):
        return None


def shape_found(root: str) -> Optional[Any]:
    """... of a store whose identity is lost or cannot be read, as its files show them: a page and a state lie there under the names this tier gives them, and the state begins as they do. None: nobody can tell for certain."""
    def first(folder: str, name: str) -> Optional[str]:
        with contextlib.suppress(OSError), os.scandir(folder) as it:
            return next((e.path for e in it if re.fullmatch(name, e.name) and e.is_file(follow_symlinks=False)), None)
        return None

    kv, page = os.path.join(root, "kv"), None
    with contextlib.suppress(OSError):
        page = next((p for d in sorted(os.listdir(kv)) if len(d) == 2 and not os.path.islink(os.path.join(kv, d)) for p in (first(os.path.join(kv, d), _PAGE_NAME),) if p), None)
    state = first(os.path.join(root, "st"), _STATE_NAME)
    if page is None or state is None:
        return None
    try:
        fd = os.open(state, os.O_RDONLY | os.O_NOATIME)                # (its access time belongs to its time: l3d.c, times_of)
        try:
            begins = os.pread(fd, 8, 0)
        finally:
            os.close(fd)
        size = os.stat(page).st_size
    except OSError:
        return None
    return types.SimpleNamespace(P=0, page_file=int(size), m_layers=1) if begins in STATES_BEGIN and size > 0 else None


# --------------------------------------------------------------------------------------------------------------- keys
def page_hexes(tokens, n_pages: int, P: int, extra_key) -> List[str]:
    """The runtime's page-hash chain over raw token ids (one 64-hex per page of P tokens; native, the GIL released)."""
    if n_pages <= 0:
        return []
    from array import array

    from flliper.srt.mem_cache.utils import get_hash_str

    t = tokens[: n_pages * P]
    if not isinstance(t, array) or t.typecode != "q":
        t = array("q", t)
    out = get_hash_str(t, None, page_size=P, extra_key=extra_key)
    return list(out) if isinstance(out, list) else [out]


def root_hex(extra_key) -> str:
    from flliper.srt.mem_cache.utils import namespace_root_hash

    return namespace_root_hash(extra_key) or ("0" * 64)


def key64(hx: str) -> int:
    return int(hx[:16], 16)


def state_key(floor_hex: str, tail_tokens) -> str:
    from array import array

    h = hashlib.sha256()
    h.update(bytes.fromhex(floor_hex))
    t = tail_tokens if isinstance(tail_tokens, array) and tail_tokens.typecode == "q" else array("q", [int(x) for x in tail_tokens])
    h.update(t.tobytes())
    h.update(b"L3DS")
    return h.hexdigest()


# --------------------------------------------------------------------------------------------------------------- sections
def when_of(second: int, depth: int) -> int:
    """The time (ns) of every file of the section that ends with the state ``depth`` tokens from the beginning, last used in ``second``: of one conversation the deeper one is the older one. The depth is the
    same for all conversations that share the place."""
    return int(second) * SEC + SEC - 1 - int(depth)


def is_ours(when: int, depth: int) -> bool:
    return int(when) == when_of(int(when) // SEC, depth)


def state_time(st: os.stat_result) -> int:
    """The time of a state's file (of the pages' l3d.c says it, ``time_of``). One that is not ours and looks as if it were is moved some ms back: a state may be older than its pages, never younger."""
    w = int(st.st_mtime_ns)
    return w if int(st.st_atime_ns) == w - SEC or SEC - 1 - w % SEC >= DEEPEST else w - w % SEC + SEC - 1 - DEEPEST


def file_times(depths: Sequence[int], have: Sequence[int], now: int) -> List[int]:
    """The times the files of a conversation's sections have from now on, the first section first. ``have``: those of their states (0 = there is none yet), ``now``: the second.

    A section keeps its time for :data:`TOUCH_STALE_S`. Any other gets the second of the one in front of it, a new one, too: the seconds never grow towards the end, or the beginning of a conversation
    would be its oldest part and go first, and everything behind it be worth nothing. So one that is renewed has all in front of it renewed, or they were just now."""
    out, sec = [], int(now)
    for d, w in zip(depths, have):
        fresh = is_ours(w, d) and now - TOUCH_STALE_S <= w // SEC <= sec
        out.append(int(w) if fresh else when_of(sec, d))
        sec = out[-1] // SEC
    return out


def settled(whens: Any, states: Any, lasts: Any) -> Any:
    """The times pages go by. ``whens``: those they have, ``states``: those of all states, ``lasts``: those of the last page in front of each state, -1 where there is none (ns, arrays).

    A page of ours whose time no state has: its state went alone. It gets the time of the next older one, or 0. Whoever needs the page is at most as young as it was, so that one is as late as he can be: it goes with him or behind him.
    One that is not ours goes by its own.

    But no page is older than a state that needs it, and a build before did not see to that: it renewed the states at every turn, and of the pages only those whose own time was not known to be of the last hour -- with a turn every 20
    minutes none of them, for hours. So a state that is not ours and younger than its last page speaks for that one, for those that were renewed or read in one go with it, in front of it (:data:`TOUCH_TAKES_S`), and for all of up to an
    hour later: they were there at that turn. (What came behind it in the conversation has a state of its own, renewed as well.) Pages of others among them stay longer than they had to."""
    import numpy as np

    states, lasts = np.asarray(states, dtype=np.int64), np.asarray(lasts, dtype=np.int64)
    ours = lambda w: SEC - 1 - w % SEC < DEEPEST  # noqa: E731
    every = np.sort(np.concatenate([[0], states]))
    out = np.where(ours(whens), every[np.searchsorted(every, whens, side="right") - 1], whens)      # (the state of that very time, or the next older one)
    speak = np.flatnonzero(~ours(states) & (lasts >= 0) & (states > lasts))
    if len(speak) and len(whens):
        speak = speak[np.argsort(lasts[speak], kind="stable")]
        low, latest = lasts[speak], [states[speak]]                      # latest[k][i]: the latest of 2^k states from the i-th on
        while 2 << (len(latest) - 1) <= len(low):
            was, half = latest[-1], 1 << (len(latest) - 1)
            latest.append(np.concatenate([np.maximum(was[:-half], was[half:]), was[-half:]]))
        a, b = np.searchsorted(low, whens - TOUCH_STALE_S * SEC, side="left"), np.searchsorted(low, whens + TOUCH_TAKES_S * SEC, side="right")
        at = np.flatnonzero(b > a)
        k = np.log2(b[at] - a[at]).astype(np.int64)
        table = np.stack(latest)
        out[at] = np.maximum(out[at], np.maximum(table[k, a[at]], table[k, b[at] - (1 << k)]))
    return out


# --------------------------------------------------------------------------------------------------------------- store
#: the names of this tier's files, a page's and a state's of any build: what is called otherwise is somebody else's
_PAGE_NAME, _STATE_NAME = r"[0-9a-f]{16}\.p\d?", r"[0-9a-f]{64}_\d+_[0-9a-f]{16}\.s\d?"
_HALF_A_STATE = re.compile(rf"{_STATE_NAME}(\.part){{1,2}}")
_LOCKED_NAME = re.compile(rf"({_PAGE_NAME}|{_STATE_NAME})(\.\d+)?")
#: the file in a store that its server holds as long as it runs
HELD = "L3_HELD"


def hold(root: str) -> Tuple[Optional[Any], bool]:
    """The store in ``root`` is in use as long as the first answer lives (a lock on a file in it, with all others that use it). The second: nobody else uses it, and nobody begins to before the lock is shared. (None, True): the disk knows
    no locks, so nobody can tell, and it goes as it did without them."""
    f = None
    try:
        f = open(os.path.join(root, HELD), "ab")
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return f, True
        except BlockingIOError:
            fcntl.flock(f, fcntl.LOCK_SH)
            return f, False
    except OSError as exc:
        if f is not None:
            f.close()
        logger.warning("%s %s cannot be held (%s): a second server on it would not see this one", MARK, root, exc)
        return None, True


def share(held: Optional[Any]) -> None:
    """From now on others may use the store as well."""
    if held is not None:
        fcntl.flock(held, fcntl.LOCK_SH)


def times_of(keys: Any, whens: Any, some: Sequence[int]) -> Any:
    """The times of the pages ``some`` among these, -1 for one that is not there."""
    import numpy as np

    order, some = np.argsort(keys), np.array(some, dtype=np.uint64)
    if not len(order):
        return np.full(len(some), -1, np.int64)
    at = order[np.minimum(np.searchsorted(keys[order], some), len(order) - 1)]
    return np.where(keys[at] == some, whens[at], -1)


class Store:
    """The directory: ``kv/<xx>/<16 hex>.p3`` page files, ``st/<floor 64 hex>_<tail>_<state 16 hex>.s3`` state files (and those of the build before, :data:`KEPT_PAGE_EXT`), the identity file
    (``pdflip.launcher.L3_IDENTITY_FILE``). The page index lives in C (:class:`l3d_native.KeyIndex`); the state index is a dict (a few
    thousand entries at most). ``lock`` guards both; the file I/O runs outside it."""

    def __init__(self, root: str, geo: Geometry, budget_bytes: int, min_free_bytes: int, nat, name: str = ""):
        self.geo, self.nat = geo, nat
        self.name = str(name or "")          # the model's served name: its own folder's, where ``root`` is another model's
        self.budget, self.min_free = int(budget_bytes), int(min_free_bytes)
        self._at(root)
        want = max(1024, 4 * max(1, self.budget // max(1, geo.page_file)))
        self.idx = nat.KeyIndex(1 << (want - 1).bit_length())
        #: floor hex -> {(tail, state hex16): (bytes, time in ns)}; two conversations may have as long a rest behind the same page, with other tokens in it
        self.states: Dict[str, Dict[Tuple[int, str], Tuple[int, int]]] = {}
        self.state_bytes = 0
        self.kept_pages: set = set()                                   # the pages in the index whose file has the ending of the build before (read by the threads without the lock: one look into a set)
        self.kept_states: set = set()                                  # ... and the states: (floor hex, tail, state hex16)
        self.old_pages: Any = None                                     # the index of the files with the old endings (None = there are none) ...
        self.old_states: "collections.deque" = collections.deque()     # ... and the states among them, the oldest first: (time in ns, path, bytes)
        self.old_state_bytes = 0
        self.writing: set = set()                                      # the files whose bytes are being taken from the card or written at this moment, by their names (:meth:`taking`)
        self.takes = 0                                                 # so many files were taken away for what is in them (:meth:`_take_away`)
        self.unsettled, self.renewed = False, 0                        # a state has gone without its pages (:meth:`_settle`)
        self.lost: set = set()                                         # pages that went alone and are not there again: whose states need them nobody knows (:meth:`L3D._persist`)
        self.thinned = (0, 0)                                          # what the last eviction took out of the middle of conversations: (states, bytes)
        #: of a state, by its place: (how deep it lies, the name of the state in front of it, how many it stands for). The same for everybody whose path it is on; known of those this build has used
        self.links: Dict[Tuple[str, int, str], Tuple[int, str, int]] = {}
        self.relink: List[Tuple[str, str]] = []                        # ... those that have changed: (file, what is to stand with it), written outside the lock (:meth:`write_links`)
        self.lock = threading.Lock()
        self.ready = threading.Event()
        self.census: Dict[str, Any] = {}
        self.replaced: Optional[str] = None
        self.held: Any = None                                          # (open as long as the server uses the store: :func:`hold`)
        self.coming: Optional[int] = 0                                 # bytes there has to be room for beside what is here, None: half of what is kept free (:meth:`L3D._evict`)
        self.last = False                                              # ... and nobody writes anything behind them: the server ends
        self.stop: Any = None                                          # (another model's store: formhp_l3d_pot.Stop)

    # ---- paths
    def _at(self, root: str) -> None:
        self.root = str(root).rstrip("/")
        self.kv_dir = os.path.join(self.root, "kv")
        self.st_dir = os.path.join(self.root, "st")
        self.locked_dir = os.path.join(self.root, "locked")            # what a start took out of reading (:meth:`drop_named`): no server looks for a page or a state in there

    def page_path_k(self, k: int, ext: Optional[str] = None) -> str:
        k = int(k) & 0xFFFFFFFFFFFFFFFF
        h = "%016x" % k
        return os.path.join(self.kv_dir, h[:2], h + (ext or (KEPT_PAGE_EXT if k in self.kept_pages else PAGE_EXT)))

    def page_path(self, hx: str) -> str:
        return os.path.join(self.kv_dir, hx[:2], hx[:16] + (KEPT_PAGE_EXT if self.kept_pages and key64(hx) in self.kept_pages else PAGE_EXT))

    def state_path(self, floor_hex: str, tail: int, sk16: str) -> str:
        return os.path.join(self.st_dir, f"{floor_hex}_{int(tail)}_{sk16[:16]}{KEPT_STATE_EXT if (floor_hex, int(tail), sk16[:16]) in self.kept_states else STATE_EXT}")

    # ---- open: identity, census (the write thread, before anything else)
    def open(self, identity: dict) -> str:
        verdict = self._identity(identity)
        os.makedirs(self.kv_dir, exist_ok=True)
        os.makedirs(self.st_dir, exist_ok=True)
        self.held, alone = hold(self.root)
        try:
            self.take_stock(alone)
        finally:
            share(self.held)
        _rebuild.watch(self)
        self.ready.set()
        return verdict

    def take_stock(self, mine: bool = True) -> None:
        """What lies on the disk. ``mine``: nobody else uses the store, so what is half written there nobody will finish, and it goes. Else another server may be writing it, or have it waiting for its name; or it is another
        model's store, looked through for its room alone (formhp_l3d_pot)."""
        t0 = time.monotonic()
        with self.lock:
            n, parts = self.idx.census(self.kv_dir, PAGE_EXT, mine, self.stop)
            n_kept, twins = self._take_in_kept(mine) if n >= 0 else (0, [])
            old = self.nat.KeyIndex(self.idx.cap)
            n_old = old.census(self.kv_dir, OLD_PAGE_EXT, mine, self.stop)[0] if n >= 0 else 0
            if n < 0 or n_kept < 0 or n_old < 0:
                raise RuntimeError(f"the page index filled during the census (capacity {self.idx.cap}; the store holds far more than its budget)")
            if n_old:
                self.old_pages = old
            else:
                old.close()
            locked = self._locked_files()
            names = [os.path.basename(path).split(".")[0] for _mt, path, _nb in locked]
            self.lost.update(int(h, 16) for h in names if len(h) == 16 and "_" not in h)          # (damaged pages, put aside by a start before)
            ns = self._state_census([*twins, *locked], mine)
            alone = self._settle()
        self.census = {"alone": alone, "renewed": self.renewed, "locked": len(locked), "locked_bytes": sum(nb for _mt, _path, nb in locked), "pages": int(n) + int(n_kept), "states": int(ns), "kept_pages": int(n_kept), "kept_states": len(self.kept_states), "parts_removed": int(parts), "old_pages": int(n_old), "old_states": len(self.old_states) - len(locked),
                       "old_bytes": self._old_bytes() - sum(nb for _mt, _path, nb in locked),
                       "ms": (time.monotonic() - t0) * 1e3}

    def _locked_files(self) -> List[Tuple[int, str, int]]:
        """They count against the budget and go first, like the files of the builds before. -> (time, path, bytes)"""
        try:
            with os.scandir(self.locked_dir) as it:
                return [(int(st.st_mtime_ns), e.path, int(st.st_size)) for e in it if _LOCKED_NAME.fullmatch(e.name) and e.is_file(follow_symlinks=False) for st in (e.stat(),)]
        except FileNotFoundError:
            return []

    # ---- a finding in a free list (formhp_pool_rebuild): what this server wrote since the lists were right goes, or nobody reads it any more
    @contextlib.contextmanager
    def taking(self, names: Sequence[str]):
        """From before the bytes of these files are taken from the card until each write has ended (:meth:`ended`; an error ends it, too). If the lists are found damaged meanwhile, what comes of it is judged."""
        with self.lock:
            self.writing.update(names)
        try:
            yield
        finally:
            with self.lock:
                for name in names:
                    if name in self.writing:
                        self.ended(name, -1)

    def ended(self, name: str, status: int) -> bool:
        """A write has ended: 0 = with this server's bytes, 2 = the file was there already, else it failed. -> True: the file may be entered. Caller holds ``lock``."""
        self.writing.discard(name)
        way = _rebuild.note_written(self, name, status == 0)
        if way:
            self._take_away(name, way == "lock")
        return not way and status in (0, 2)

    def in_flight(self) -> List[str]:
        with self.lock:
            return list(self.writing)

    def drop_named(self, names: Sequence[str], lock: bool = False, voids: bool = True) -> Tuple[List[str], List[str]]:
        """``LRUFileEvictor.drop_named`` for this store: these files leave the disk, or, ``lock``, stay on it where nobody looks for them. -> (the names whose file is gone or locked, those to ask for again: they are being
        written, or the disk did not let go of one behind some it did). Raises where it lets go of none. ``voids``: what was read of them until now is wrong, and nothing in it says so; False = whoever read one saw it."""
        done: List[str] = []
        again: List[str] = []
        names = list(names)
        with self.lock:
            for k, name in enumerate(names):
                if name in self.writing:
                    again.append(name)
                    continue
                try:
                    if self._take_away(name, lock, voids):
                        done.append(name)
                except OSError:
                    if not done:
                        raise
                    return done, again + names[k:]
        return done, again

    def _take_away(self, name: str, lock: bool, voids: bool = True) -> bool:
        """One file, of this build or of the one before, out of the index and off the disk or into ``locked/``. -> False: it is not there any more. Caller holds ``lock``."""
        stem, ext = os.path.splitext(name)
        if ext in (PAGE_EXT, KEPT_PAGE_EXT):
            path, k = os.path.join(self.kv_dir, stem[:2], name), int(stem, 16)
            if (k in self.kept_pages) is (ext == KEPT_PAGE_EXT):        # (else the index means the file with the other ending)
                self.idx.delete([k])
                self.kept_pages.discard(k)
                self.lost.add(k)
        else:
            path = os.path.join(self.st_dir, name)
            fh, tail, sk = stem.split("_")
            at, me = self.states.get(fh, {}), (fh, int(tail), sk)
            if me[1:] in at and (me in self.kept_states) is (ext == KEPT_STATE_EXT):
                self._forget(me)
                self.unsettled = True
        try:
            if not lock:
                os.unlink(path)
                return True
            st, n = os.stat(path), 0
            os.makedirs(self.locked_dir, exist_ok=True)
            while os.path.exists(to := os.path.join(self.locked_dir, name + (f".{n}" if n else ""))):
                n += 1
            os.rename(path, to)
        except FileNotFoundError:
            return False
        finally:
            self.takes += bool(voids)                                  # (behind it: a read that was planned since finds nothing, one from before may have it: :meth:`L3D._finish_restore`)
        self.old_states.append((int(st.st_mtime_ns), to, int(st.st_size)))
        self.old_state_bytes += int(st.st_size)
        return True

    def put_aside(self, name: str, size: int) -> str:
        """A damaged file leaves its place (:meth:`L3D._put_aside`). -> what became of it, in words"""
        room = min(DAMAGED_KEEP, self.budget // 100) - sum(nb for _mt, _path, nb in self._locked_files())
        done, again = self.drop_named([name], lock=size <= room, voids=False)
        return "it is being written" if again else "it was gone already" if not done else "put aside in locked/, where nobody reads it" if size <= room else "off the disk"

    def _take_in_kept(self, mine: bool = True) -> Tuple[int, List[Tuple[int, str, int]]]:
        """The pages of the build before into the index. -> (how many, the files among them this build has written as well: nobody reads those, they go with the old ones); (-1, []) = the index is full"""
        kept = self.nat.KeyIndex(self.idx.cap)
        try:
            n = int(kept.census(self.kv_dir, KEPT_PAGE_EXT, mine, self.stop)[0])
            if n <= 0:
                return n, []
            pages = kept.oldest(kept.count())
        finally:
            kept.close()
        mine = self.idx.has([k for k, _mt in pages])
        take = [(k, mt) for (k, mt), m in zip(pages, mine) if not m]
        if self.idx.put([k for k, _mt in take], [self.geo.page_file] * len(take), [mt for _k, mt in take]) < 0:
            return -1, []
        self.kept_pages = {k for k, _mt in take}
        return len(take), [(mt, self.page_path_k(k, KEPT_PAGE_EXT), self.geo.page_file) for (k, mt), m in zip(pages, mine) if m]

    def _identity(self, identity: dict) -> str:
        """k37's rule (``pdflip.solo_l3``): the launcher's ``l3_persist_check_identity`` writes / checks the identity file.
        * this model's store with another identity (another geometry): MOVED ASIDE by name to ``<dir>.replaced-<epoch>`` (never deleted), the store starts new;
        * another model's folder, or files nobody can say whose they are: never renamed, never written. This model's store is a folder of its own beside it,
          named by the model (``solo_l3.place``); without room for it the tier stays off, by name."""
        from flliper.srt.pdflip import solo_l3 as S

        asked = self.root

        def enough(root: str, other: dict) -> None:
            room, need = self._room(asked), self.geo.state_file(self.geo.P - 1) + self.geo.page_file      # one conversation's end: a state and a page
            if room < need:
                raise RuntimeError(f"{asked} holds another model's store ({S.describe(other)}): not renamed, not written; and there is no room for this model's own "
                                   f"beside it ({root}: {room / _MIB:.0f} MiB beyond the {self.min_free / _GIB:.0f} GiB that stay free, {need / _MIB:.0f} needed)")

        root, verdict, self.replaced, other = S.claim(asked, identity, self.name, enough)
        if other is not None:
            logger.warning("%s BESIDE dir=%s holds another model's store (%s; this model: %s): not renamed, not written -- this model's store is %s, %.1f GiB of room beyond "
                           "min_free", MARK, asked, S.describe(other), S.describe(identity), root, self._room(asked) / _GIB)
        self._at(root)
        return verdict

    def _room(self, directory: str) -> int:
        """The bytes this tier may still fill on the disk ``directory`` lies on."""
        sv = os.statvfs(os.path.dirname(directory) or "/")
        return int(sv.f_bavail) * int(sv.f_frsize) - self.min_free

    def _state_census(self, twins: Sequence[Tuple[int, str, int]] = (), mine: bool = True) -> int:
        """``twins``: pages of the build before that this build has written, too -- (time, path, bytes)."""
        n = 0
        old: List[Tuple[int, str, int]] = list(twins)
        kept: List[Tuple[str, int, str, int, int, str]] = []
        try:
            it = os.scandir(self.st_dir)
        except FileNotFoundError:
            return 0
        with it:
            for e in it:
                nm = e.name
                if mine and _HALF_A_STATE.fullmatch(nm):
                    with contextlib.suppress(OSError):
                        os.unlink(e.path)
                    continue
                stem, ext = os.path.splitext(nm)
                if ext not in (STATE_EXT, KEPT_STATE_EXT, OLD_STATE_EXT) or not e.is_file(follow_symlinks=False):
                    continue
                try:
                    fh, tail, sk = stem.split("_")
                    st = e.stat()
                except (ValueError, OSError):
                    continue
                if len(fh) != 64 or len(sk) != 16:
                    continue
                if ext == OLD_STATE_EXT:
                    old.append((int(st.st_mtime_ns), e.path, int(st.st_size)))
                    continue
                if ext == KEPT_STATE_EXT:
                    kept.append((fh, int(tail), sk, int(st.st_size), state_time(st), e.path))
                    continue
                self.states.setdefault(fh, {})[int(tail), sk] = (int(st.st_size), state_time(st))
                self.state_bytes += int(st.st_size)
                self._read_link(e.path, (fh, int(tail), sk))
                n += 1
        for fh, tail, sk, nb, mt, path in kept:
            if (tail, sk) in self.states.get(fh, {}):                  # this build has written it as well
                old.append((mt, path, nb))
                continue
            self.states.setdefault(fh, {})[tail, sk] = (nb, mt)
            self._read_link(path, (fh, tail, sk))
            self.kept_states.add((fh, tail, sk))
            self.state_bytes += nb
            n += 1
        self.old_states, self.old_state_bytes = collections.deque(sorted(old)), sum(nb for _mt, _path, nb in old)
        return n

    def _settle(self) -> int:
        """The pages that have to go by another time than their own (:func:`settled`) get it, here in the index. -> how many go earlier, for their state went alone (``renewed``: how many stay longer, for a build before has used them)"""
        self.unsettled = False
        if not self.geo.m_layers:                            # (no states: from every page somebody can go on)
            return 0
        import numpy as np

        keys, whens = self.idx.all()
        states = [(key64(fh), w) for fh, ent in self.states.items() for _nb, w in ent.values()]
        times = settled(whens, [w for _k, w in states], times_of(keys, whens, [k for k, _w in states]))
        at = np.flatnonzero(times != whens)
        self.idx.set(keys[at], times[at])
        self.renewed = int(np.count_nonzero(times > whens))
        return len(at) - self.renewed

    # ---- which states lie behind each other
    def _read_link(self, path: str, at: Tuple[str, int, str]) -> None:
        try:
            d, before, n = os.getxattr(path, LINK).decode().split()
            self.links[at] = (int(d), before, max(1, int(n)))
        except (OSError, ValueError):                        # (none: a state nobody has used since the builds before; it is never one of those that go)
            pass

    def link(self, anchors: Sequence[Tuple[int, str, int, str]]) -> None:
        """These are the states of a path, the first one first. Caller holds ``lock``."""
        before, front = "-", {"-"}
        for d, fh, tail, sk in anchors:
            was = self.links.get((fh, tail, sk))
            if was is None or was[:2] != (d, before):                       # (the one that was in front of it still is, and another one between them: it stands for itself alone again)
                self._relink((fh, tail, sk), (d, before, 1 if was is None or was[1] in front else was[2]))
            before = f"{fh}_{tail}_{sk}"
            front.add(before)

    def _relink(self, at: Tuple[str, int, str], link: Tuple[int, str, int]) -> None:
        self.links[at] = link
        self.relink.append((self.state_path(*at), " ".join(map(str, link))))

    def write_links(self) -> None:
        """What :meth:`link` and :meth:`_thin` have found goes to the files, for the next start. Never raises: without it that one takes no state out of the middle."""
        with self.lock:
            some, self.relink = self.relink, []
        for path, link in some:
            try:
                os.setxattr(path, LINK, link.encode())
            except FileNotFoundError:
                pass
            except OSError as exc:
                if not self.census.get("no links"):
                    self.census["no links"] = str(exc)
                    logger.warning("%s THIN: the file system keeps no attributes (%s): the next start does not know which states lie behind each other, and takes none out of the middle", MARK, exc)

    def _thin(self, want: int) -> Tuple[List[str], int]:
        """States out of the middle of conversations that rest, the oldest first, until ``want`` bytes are found: one goes where the next one behind it then stands for no more than ``FLLIPER_FORMHP_L3D_THIN`` of them. Never the
        first of a path (many conversations begin with it), one of the last :data:`THIN_KEEP`, or one where several paths part. -> (files, bytes). Their pages go with the next older state (:meth:`_settle`): of a
        conversation that is the next one behind, which needs them."""
        most, until = int(_env_f(ENV_THIN, 2)), (time.time() - _env_f(ENV_THIN_AFTER_S, 21600)) * SEC
        if most < 2 or want <= 0:
            return [], 0
        behind: Dict[str, List[Tuple[str, int, str]]] = {}
        for at, (_d, before, _n) in self.links.items():
            behind.setdefault(before, []).append(at)
        name, end = (lambda at: f"{at[0]}_{at[1]}_{at[2]}"), {}                                # (``end``: how many lie behind one, up to the nearest end)
        for at in sorted(self.links, key=lambda at: -self.links[at][0]):
            end[at] = min((1 + end.get(x, 0) for x in behind.get(name(at), ())), default=0)
        paths, gone = [], 0
        for w, at in sorted((self.states[at[0]][at[1:]][1], at) for at in self.links):
            if w >= until or gone >= want:
                break
            (d, before, n), kids = self.links[at], behind.get(name(at), ())
            if before == "-" or end[at] < THIN_KEEP or len(kids) != 1 or n + self.links[kids[0]][2] > most:
                continue
            dk, _b, nk = self.links[kids[0]]
            self._relink(kids[0], (dk, before, n + nk))
            behind[before] = [kids[0] if x == at else x for x in behind[before]]
            paths.append(self.state_path(*at))
            gone += self.states[at[0]][at[1:]][0]
            self._forget(at)
        self.unsettled = self.unsettled or bool(paths)
        return paths, gone

    def _forget(self, at: Tuple[str, int, str]) -> None:
        """A state leaves the index."""
        ent = self.states[at[0]]
        self.state_bytes -= ent.pop(at[1:])[0]
        self.kept_states.discard(at)
        self.links.pop(at, None)
        if not ent:
            del self.states[at[0]]

    # ---- queries (callers hold self.lock)
    def anchors(self, hexes: Sequence[str], tokens, extra_key, limit: int) -> List[Tuple[int, str, int, str]]:
        """The states on this path, up to ``limit`` tokens, the first one first: (depth, floor hex, tail, state hex16). ``hexes``: the path's pages."""
        P, out = self.geo.P, []
        for j, fh in enumerate([root_hex(extra_key), *hexes]):
            ent = self.states.get(fh)
            if ent is None:
                continue
            for tail, sk in sorted(ent):
                d = j * P + tail
                if 0 < d <= limit and tail < P and state_key(fh, tokens[j * P: d])[:16] == sk:
                    out.append((d, fh, tail, sk))
        return out

    def has_state(self, a: Tuple[int, str, int, str]) -> bool:
        return a[2:] in self.states.get(a[1], {})

    def ends(self, n: int, anchors: Sequence[Tuple[int, str, int, str]]) -> List[int]:
        """Where the sections of a path of ``n`` pages end: at its states. (A model without any goes on from every page: each is a section.)"""
        return [a[0] for a in anchors] if self.geo.m_layers else [(i + 1) * self.geo.P for i in range(n)]

    def used(self, keys: Sequence[int], anchors: Sequence[Tuple[int, str, int, str]], now: int) -> None:
        """The conversation is used in this second: every section of it is as young as that, the deeper one the older one. A page that another conversation needs longer keeps that one's time."""
        ends = self.ends(len(keys), anchors)
        self.idx.set(keys, self.page_times(len(keys), ends, [when_of(now, d) for d in ends]), forward=True)
        for d, fh, tail, sk in anchors:
            ent = self.states.get(fh, {}).get((tail, sk))
            if ent is not None:
                self.states[fh][tail, sk] = (ent[0], max(ent[1], when_of(now, d)))

    def hit(self, keys: Sequence[int], best: Tuple[int, int, str, str, int, int], now: int) -> None:
        """What :meth:`best_state` has found is young from now on, in one step: the pages up to there and the state (:meth:`used` says it of every section, once it is read)."""
        import numpy as np

        d, _j, fh, sk, tail, nb = best
        when = when_of(now, d)
        self.idx.set(keys, np.full(len(keys), when, dtype=np.int64), forward=True)
        self.states[fh][tail, sk] = (nb, max(self.states[fh][tail, sk][1], when))

    def page_times(self, n: int, depths: Sequence[int], whens: Sequence[int]):
        """Of a path's first ``n`` pages: each has the time of the first section's end behind it."""
        import numpy as np

        ends = (np.arange(n, dtype=np.int64) + 1) * self.geo.P
        at = np.searchsorted(np.array(depths, dtype=np.int64), ends)
        if len(at) and int(at[-1]) >= len(whens):
            raise ValueError(f"{n} pages, and the last state lies at {depths[-1] if len(depths) else 0}")
        return np.array(whens, dtype=np.int64)[at]

    def _old_bytes(self) -> int:
        return (int(self.old_pages.bytes()) if self.old_pages is not None else 0) + self.old_state_bytes

    def bytes_used(self) -> int:
        return int(self.idx.bytes()) + int(self.state_bytes) + self._old_bytes()

    def best_state(self, tokens, hexes: Sequence[str], run: int, limit: int, extra_key,
                   floor: int = 0) -> Optional[Tuple[int, int, str, str, int, int]]:
        """The deepest state on the leading page run: (d, j, floor hex, state hex16, tail, bytes), max(1, floor) <= d = j*P + tail <= limit."""
        P = self.geo.P
        for j in range(min(run, len(hexes)), -1, -1):
            if j * P + P - 1 < floor:
                break                    # every state from here down is shallower than the card's own resume + MIN_GAIN
            fh = hexes[j - 1] if j > 0 else root_hex(extra_key)
            ent = self.states.get(fh)
            if not ent:
                continue
            for tail, sk16 in sorted(ent, reverse=True):
                d = j * P + tail
                if tail >= P or d > limit or d <= 0 or d < floor:
                    continue
                if state_key(fh, tokens[j * P: d])[:16] == sk16:
                    return d, j, fh, sk16, tail, ent[tail, sk16][0]
        return None

    def note_pages(self, keys: Sequence[int], whens: Sequence[int]) -> None:
        self.idx.put(keys, [self.geo.page_file] * len(keys), whens)

    def note_state(self, fh: str, tail: int, sk16: str, size: int, when: Optional[int] = None) -> None:
        ent, key = self.states.setdefault(fh, {}), (int(tail), sk16[:16])
        self.state_bytes += int(size) - (ent[key][0] if key in ent else 0)
        self.kept_states.discard((fh, *key))
        ent[key] = (int(size), time.time_ns() if when is None else int(when))

    def _old_first(self, want: int) -> Tuple[List[str], int]:
        """Files with the old endings, the oldest first, until ``want`` bytes are found or none is left. -> (paths, bytes)"""
        pages = self.old_pages.oldest(int(want // max(1, self.geo.page_file)) + 1) if self.old_pages is not None else []
        paths: List[str] = []
        k = gone = 0
        while gone < want and (self.old_states or k < len(pages)):
            if k >= len(pages) or (self.old_states and self.old_states[0][0] <= pages[k][1]):
                _mt, path, nb = self.old_states.popleft()
                self.old_state_bytes -= nb
            else:
                path, nb, k = self.page_path_k(pages[k][0], OLD_PAGE_EXT), self.geo.page_file, k + 1
            paths.append(path)
            gone += nb
        if k:
            self.old_pages.delete([key for key, _mt in pages[:k]])
            if not self.old_pages.count():
                self.old_pages.close()
                self.old_pages = None
        return paths, gone

    def short_of(self, used: int) -> int:
        """So many bytes have to go: with ``used`` of them and :attr:`coming` those beyond ``budget``, or what the filesystem lacks of ``min_free`` then, so that 2 % are free behind it (1 % where more than that is coming): not every
        turn evicts. 0 = none. (For the last writes of a server so much and no more.)"""
        spare = 0 if self.last else _pot.headroom(self.budget)
        coming = spare // 2 if self.coming is None else self.coming
        over = max(used - self.budget, self.min_free - self.free()) + coming
        return over + spare - min(coming, spare // 2) if over > 0 else 0

    def free(self) -> int:
        """Bytes of the filesystem nobody has; without bound where it does not say so."""
        try:
            sv = os.statvfs(self.root)
            return int(sv.f_bavail) * int(sv.f_frsize)
        except OSError:
            return 1 << 62

    def evict_plan(self) -> Tuple[List[str], int, int]:
        """The files of the builds before first, then whole sections, the oldest first, until the store fits ``budget`` and the filesystem keeps ``min_free``: the index entries go now
        (under the lock), the paths are returned for the unlink outside it, a section's state in front of its pages. -> (paths, files, bytes)."""
        want = self.short_of(self.bytes_used())
        if want <= 0:
            return [], 0, 0
        paths, gone_b = self._old_first(want)
        thinned, nbytes = self._thin(want - gone_b)
        self.thinned = len(thinned), nbytes
        more, b = self._sections(want - gone_b - nbytes)
        paths += thinned + more
        return paths, len(paths), gone_b + nbytes + b

    def _sections(self, want: int) -> Tuple[List[str], int]:
        """Whole sections, the oldest first, until ``want`` bytes are found. -> (files, bytes)"""
        if self.unsettled:
            self._settle()
        paths: List[str] = []
        gone_b = 0
        if want <= 0:
            return paths, gone_b
        st = sorted((w, fh, tail, sk, nb) for fh, ent in self.states.items() for (tail, sk), (nb, w) in ent.items())
        olds = self.idx.oldest(max(1, int(want // max(1, self.geo.page_file)) + 1))
        i = k = 0
        keys: List[int] = []
        section = None
        while i < len(st) or k < len(olds):
            state = k >= len(olds) or (i < len(st) and st[i][0] <= olds[k][1])
            w = st[i][0] if state else olds[k][1]
            if gone_b >= want and (w != section or SEC - 1 - w % SEC >= DEEPEST):
                break                    # (a section that has begun to go goes to its last page; of files whose time is not ours any number may have the same one)
            section = w
            if state:
                _w, fh, tail, sk, nb = st[i]
                i += 1
                paths.append(self.state_path(fh, tail, sk))
                self._forget((fh, tail, sk))
                gone_b += nb
            else:
                key, _mt = olds[k]
                k += 1
                keys.append(key)
                paths.append(self.page_path_k(key))
                self.kept_pages.discard(key)
                gone_b += self.geo.page_file
        if keys:
            self.idx.delete(keys)
        return paths, gone_b

    def refresh(self) -> None:
        """(formhp_l3d_pot asks before it makes room: what lies here is known all the time.)"""

    alone = refresh

    def gone(self, paths: Sequence[str], status: Sequence[int]) -> None:
        """(These files of another model's store have gone, those of status 0: its next start counts what is there.)"""

    def oldest(self, unread: bool) -> int:
        """The time of the oldest file no build reads any more (``unread``), or of the oldest state; far ahead where there is none."""
        if unread:
            some = [self.old_states[0][0]] if self.old_states else []
            some += [w for _k, w in self.old_pages.oldest(1)[:1]] if self.old_pages is not None else []
        else:
            some = [w for ent in self.states.values() for _nb, w in ent.values()]
        return min(some, default=1 << 62)

    def ages(self):
        """Every file that is still read: (times, bytes) as arrays."""
        import numpy as np

        whens = self.idx.all()[1]
        states = [(w, nb) for ent in self.states.values() for nb, w in ent.values()]
        return (np.concatenate([whens, np.array([w for w, _nb in states], dtype=np.int64)]),
                np.concatenate([np.full(len(whens), self.geo.page_file, dtype=np.int64), np.array([nb for _w, nb in states], dtype=np.int64)]))


# --------------------------------------------------------------------------------------------------------------- jobs
def _disk_turn() -> int:
    from flliper.srt.layers.moe import formhp_nan_response as _nr

    return _nr.disk_turn()


class PersistJob:
    __slots__ = ("rid", "tokens", "extra_key", "values", "depth", "states", "events", "locks", "t0", "gathered", "lock_ms",
                 "pages_written", "states_written", "bytes", "gen", "turn")

    def __init__(self, rid, tokens, extra_key, values, depth, states, events, locks, gen=0):
        self.rid, self.tokens, self.extra_key, self.values, self.depth = rid, tokens, extra_key, values, int(depth)
        self.states, self.events, self.locks = states, events, locks     # states: [(depth, mamba value tensor)], locks: [(node, inc result)]
        self.gen = int(gen)                                                 # the tree generation the locks belong to (L3D.gen)
        self.turn = _disk_turn()                                            # (:meth:`L3D._persist`: something wrong was found since)
        self.t0 = time.monotonic()
        self.gathered = False
        self.lock_ms = 0.0
        self.pages_written = self.states_written = self.bytes = 0


class Lookup:
    __slots__ = ("rid", "req", "tokens", "extra_key", "limit", "t0", "answer", "floor", "spent")

    def __init__(self, rid, req, tokens, extra_key, limit, floor: int = 0):
        self.rid, self.req, self.tokens, self.extra_key, self.limit = rid, req, tokens, extra_key, int(limit)
        self.t0 = time.monotonic()
        self.answer = None        # (d, j, floor hex, state hex16, tail, state bytes, page hexes [:j]) or None
        #: the uncovered rest only: a disk state shallower than this (the card's own resume + MIN_GAIN) is no answer
        self.floor = int(floor)
        self.spent = 0.0          # s of its request's wait the disk tier has used up before the read is planned


class RestoreJob:
    __slots__ = ("rid", "req", "tokens", "extra_key", "d", "m", "j", "fh", "sk16", "tail", "sbytes", "hexes", "slots", "sid",
                 "prefix_vals", "lock", "events", "t0", "ok", "why", "read_ms", "bytes", "hold_lock", "hold_t", "gen", "takes", "tm", "open", "let_go")

    def __init__(self, **kw):
        for k in self.__slots__:
            setattr(self, k, kw.get(k))
        self.t0 = time.monotonic()
        self.ok = False
        self.why = ""
        self.read_ms = 0.0
        self.bytes = 0


class _Staging:
    """One thread's buffers: mapped pinned host memory the card reads / writes through its device pointer (no VRAM), and page-aligned
    anonymous memory for the O_DIRECT files."""

    def __init__(self, geo: Geometry, dev, batch_pages: int, max_rows: int, with_ssm: bool, double: bool = False, with_pages: bool = True):
        self.dev = dev
        self.pinned_bytes = 0
        self.anon_bytes = 0
        self._keep: List[Any] = []
        rows = batch_pages * geo.P
        self._rows = rows
        self._ids: Optional[Tuple[Any, Any, Any, Any]] = None
        self.slot_cap = max(rows, int(max_rows)) + 3 * rows      # the path's row ids + room for one batch's ids (int64 and int32) at the end
        self.slots = self._pinned(8 * self.slot_cap)
        self.idx = self._pinned(max(1, geo.L * rows * geo.row_idx))
        #: the read side: a second index staging -- the readers fill one batch's while the other's index rows move to the card
        self.idx2 = self._pinned(max(1, geo.L * rows * geo.row_idx)) if double else None
        self.conv = self._pinned(max(1, geo.conv_bytes))
        self.ssm = self._pinned(geo.ssm_bytes) if with_ssm and geo.ssm_bytes else None
        self.pages = self._anon(batch_pages * geo.page_file) if with_pages else None     # the write side's page builds
        self.state = self._anon(geo.state_file(geo.P - 1))

    def _pinned(self, nbytes: int):
        import torch

        from flliper.srt import formhp_kvstream as _ks
        from flliper.srt.formhp_statecache import _CudaArray

        nbytes = _align(max(1, nbytes))
        if getattr(self.dev, "type", "cpu") == "cuda":
            cpu, dptr = _ks.alloc_pinned((nbytes,))
            dview = torch.as_tensor(_CudaArray(dptr, nbytes, cpu), device=self.dev)
        else:
            cpu = torch.zeros((nbytes,), dtype=torch.uint8)
            dview = cpu     # a CPU test: the "device" view is the host tensor itself
        self._keep.append((cpu, dview))
        self.pinned_bytes += nbytes
        return cpu, dview

    def _anon(self, nbytes: int):
        mm = mmap.mmap(-1, max(ALIGN, _align(nbytes)))
        self._keep.append(mm)
        self.anon_bytes += len(mm)
        return mm, ctypes.addressof(ctypes.c_char.from_buffer(mm))

    def ssm_pair(self, geo: Geometry):
        if self.ssm is None:
            self.ssm = self._pinned(geo.ssm_bytes)
        return self.ssm

    def batch_ids(self, sel, n: int):
        """The row ids ``sel`` (numpy int64) of one batch as int64 and int32 device views over the staging's end (no VRAM): int64 at
        [slot_cap - 3R, slot_cap - 2R), int32 behind them (R = the batch's rows; the path's ids end below slot_cap - 3R). The views are
        made once -- each torch call on a side thread hands the GIL to the busy scheduler thread and waits up to the switch interval for
        it back (formhp-l3d-1221, bench_l3d_restore_links_1221.py): per batch two numpy copies and two slices."""
        import numpy as np
        import torch

        n, R = int(n), self._rows
        if n > R:
            raise RuntimeError(f"{n} row ids for a batch of {R}")
        if self._ids is None:
            cpu, dview = self.slots
            o, h = self.slot_cap - 3 * R, (R + 1) // 2
            c64, d64 = cpu.view(torch.int64), dview.view(torch.int64)
            self._ids = (c64[o:o + R].numpy(), c64[o + R:o + R + h].numpy().view(np.int32), d64[o:o + R], d64[o + R:o + R + h].view(torch.int32))
        n64, n32, d64, d32 = self._ids
        n64[:n] = sel[:n]
        n32[:n] = sel[:n]
        return d64[:n], d32[:n]


# --------------------------------------------------------------------------------------------------------------- the manager
class L3D:
    #: what a turn that waits for the write thread keeps meanwhile, in the log's words
    KEPT = "the card's K/V rows or states"

    def __init__(self):
        self.state = "off"           # off | starting | ready | failed
        self.why = ""
        self.geo: Optional[Geometry] = None
        self.store: Optional[Store] = None
        self.pot: Any = None         # (the store shares its limit with those beside it: formhp_l3d_pot)
        self.nat = None
        self.sched = None
        self.tree = None
        self.full = None
        self.idx_bufs: List[Any] = []
        self._idx2d: List[Any] = []     # the index buffers as [rows, row_idx] uint8 views, made once (no torch call per batch)
        #: the index rows of every layer in ONE launch a batch (formhp_l3d_kernels.l3d_idx_rows, on the card); None: one copy per layer
        self._idx_kernel: Any = None
        self._ptab: Any = None          # its pointer table: mapped pinned int64[L] (numpy view, device view), the layers' buffers
        self.kbase = None
        self.vbase = None
        self.mamba = None
        self.mcomp = None
        self.sc = None
        self.dev = None
        self.persist_q: "collections.deque[PersistJob]" = collections.deque()
        self.lookup_q: "collections.deque[Lookup]" = collections.deque()
        self.restore_q: "collections.deque[RestoreJob]" = collections.deque()
        self.done_q: "collections.deque[Any]" = collections.deque()          # finished work for the scheduler thread
        self.lookups: Dict[str, Lookup] = {}
        self.restores: Dict[str, RestoreJob] = {}
        self.inflight: Dict[Tuple[str, int], str] = {}                        # (floor hex, tail) -> rid of the restore reading it
        self.waiters: Dict[Tuple[str, int], List[Lookup]] = {}
        #: of all these requests: who was waiting when it was looked at last, and who has left without a seat (:meth:`_who_has_left`)
        self.stood: frozenset = frozenset()
        self.left: frozenset = frozenset()
        self.hold_locks: List[RestoreJob] = []
        self.held_since: Dict[str, float] = {}
        self.hold_until: Dict[str, Tuple[float, int, float]] = {}             # .. (when its wait ends, for how many tokens, what computing those takes)
        self.t_step: Optional[float] = None                                  # since when the read thread is at the step it is at; None: at nothing
        self._queued: Dict[str, set] = {}       # V2: rid -> the state depths it queued already (a chunk anchor is persisted once)
        self.epoch = 0
        #: the tree generation: a reset of the tree (a flush, the VRAM dial's shrink, a partial L1.5 reset) gives every row, state id and lock
        #: of the old tree away; a job of an older generation never touches the card's stores again and never unlocks / frees anything
        self.gen = 0
        #: held by the L3D threads for each step that reads or writes the card's stores; the tree's reset takes it (waits for the step)
        self._io = _IoGate()
        self.wake_w = threading.Event()
        self.wake_l = threading.Event()
        self.wake_r = threading.Event()
        self._l3wb_stop = _pot.Stop()   # the S104 drain's contract (l3_final_drain.drain_backend); who makes room for this server in other models' stores leaves off, too
        self._l3wb_thread: Optional[threading.Thread] = None
        self._threads: List[threading.Thread] = []
        self.ident: Optional[dict] = None
        self.file_path = DEFAULT_DIR
        self._slock = threading.Lock()
        self.stats: "collections.Counter[str]" = collections.Counter()
        self.hist: Dict[str, List[float]] = collections.defaultdict(list)
        self.t_min = time.monotonic()
        self.in_hand: Optional[Tuple[PersistJob, float]] = None               # what the write thread is at, since when
        self.t_waits = -WAITS_AGAIN_S                                        # the last time the log was told that turns wait long for it
        self.unwritten = 0                                                   # turns that were not written since the start, because too much was waiting (:meth:`_held_up`)
        self.ends = False                                                    # the write thread is through, these are the last writes (:meth:`l3_ends`)
        self.cuts: List[PersistJob] = []                                     # ... that did not fit within the limit, the write thread's until it has said so (:meth:`_say_cuts`)
        self.sched_ns = 0
        self.min_tokens = int(_env_f(ENV_MIN_TOKENS, 4096))
        self.read_threads = max(1, int(_env_f(ENV_READ_THREADS, 8)))
        #: the page build / row scatter split by attention layer over this many threads (the scatter was the restore's largest CPU link:
        #: 2.0-2.3 GB/s single-threaded at the operation's geometry, build machine 21.12.)
        self.copy_threads = max(1, int(_env_f(ENV_COPY_THREADS, 4)))
        self._pool = None              # the read side's I/O helper (the next page batch / the state file read beside the scatter)
        self.touch_q: "collections.deque[Tuple[List[str], List[Any], int]]" = collections.deque()   # what a restore read (its pages, its states, the second): their files' times are renewed on the write thread
        self.batch_pages = 1
        self.w: Optional[_Staging] = None
        self.r: Optional[_Staging] = None
        self.streams: Tuple[Any, Any] = (None, None)

    # ------------------------------------------------------------------------------------------------------------- counters
    def _inc(self, name: str, n: int = 1) -> None:
        with self._slock:
            self.stats[name] += int(n)

    def _obs(self, name: str, v: float) -> None:
        with self._slock:
            self.hist[name].append(float(v))

    def _count(self, name: str) -> int:
        with self._slock:
            return int(self.stats[name])

    # ------------------------------------------------------------------------------------------------------------- attach
    def attach(self, sched, start: bool = True) -> bool:
        """Once, on the scheduler thread of the Form B host: read the pools, start the threads (the identity check and the census run on
        the write thread). Never raises; a refusal is named once. ``start=False`` (tests): no thread, no SIGTERM drain, no switch poll --
        the caller opens the store (``store.open(self.ident)``) and drives the jobs itself."""
        try:
            _tempo.arm()
            return self._attach(sched, start)
        except Exception as exc:  # noqa: BLE001 -- the server runs on without L3D
            self.state, self.why = "failed", f"{type(exc).__name__}: {exc}"
            logger.warning("%s OFF: attach failed (%s)", MARK, self.why)
            return False

    def _refuse(self, why: str) -> bool:
        self.state, self.why = "failed", why
        logger.warning("%s OFF: %s", MARK, why)
        return False

    def _attach(self, sched, start: bool) -> bool:
        import torch

        from flliper.srt.mem_cache.storage.file import l3d_native as nat

        if nat.lib() is None:
            return self._refuse(f"native helper unavailable ({nat.failure()})")
        self.nat = nat
        tree = getattr(sched, "tree_cache", None)
        if tree is None or type(tree).__name__ != "UnifiedRadixCache":
            return self._refuse(f"tree {type(tree).__name__ if tree is not None else None} (L3D serves the UnifiedRadixCache)")
        if getattr(tree, "cache_controller", None) is not None:
            return self._refuse("the hierarchical cache is on (its own storage tier owns the disk)")
        if int(getattr(tree, "page_size", 1) or 1) != 1:
            return self._refuse(f"tree page size {tree.page_size} (V1 serves page size 1)")
        if getattr(tree, "is_eagle", False) and not getattr(tree, "bigram_anchor_exact", False):
            return self._refuse("bigram keys without the exact anchor keying (a node's units are not its KV rows)")
        kv = sched.token_to_kv_pool_allocator.get_kvcache()
        full = getattr(kv, "full_kv_pool", kv)
        streams = list(getattr(full, "layer_streams", None) or [])
        if not getattr(full, "kv_streamed", False) or not streams:
            return self._refuse("the K/V rows are not in a host copy (FLLIPER_FORMHP_KV_STREAM=0): nothing to write from")
        idx = list(getattr(kv, "index_k_buffer_pool", None) or [])
        if idx and len(idx) != len(streams):
            return self._refuse(f"{len(idx)} index buffers for {len(streams)} K/V layers")
        if any(int(s.host_k.shape[0]) != int(streams[0].host_k.shape[0]) or int(s.row_bytes) != int(streams[0].row_bytes) for s in streams):
            return self._refuse("the K/V layers' host copies differ in shape")
        row_kv = int(streams[0].row_bytes)
        row_idx = int(idx[0].shape[-1]) * int(idx[0].element_size()) if idx else 0
        from flliper.srt.mem_cache.mamba_state_pool import active_mamba_state_pool, is_phase_split_pool

        if getattr(tree.req_to_token_pool, "mamba_pool", None) is None:
            return self._refuse("no recurrent state pool (V1 restores a prefix at a state the tree held)")
        if is_phase_split_pool(tree):
            return self._refuse("a phase-split state pool")
        mp = active_mamba_state_pool(tree)
        m_layers = ssm_slot = 0
        conv = []
        mcomp = None
        if mp is not None:
            from flliper.srt.mem_cache.unified_cache_components.tree_component import ComponentType

            mcomp = tree.components.get(ComponentType.MAMBA)
            if mcomp is None:
                return self._refuse("a state pool without the tree's mamba component")
            if getattr(mcomp, "int8_ckpt_pool", None) is not None:
                return self._refuse("the tree's states live in the int8 checkpoint pool (not taken by V1)")
            if getattr(mp, "replayssm_write_pos", None) is not None or getattr(mp.mamba_cache, "replayssm_d", None) is not None:
                return self._refuse("ReplaySSM rings (a slot's state is not its SSM + conv bytes alone)")
            if tuple(getattr(mp, "_slot_siblings", ()) or ()):
                return self._refuse("slot sibling states (PLE) ride on the state ids (not taken by V1)")
            temporal = mp.mamba_cache.temporal
            m_layers = int(temporal.shape[0])
            ssm_slot = int(temporal[0, 0].numel()) * int(temporal.element_size())
            for c in mp.mamba_cache.conv:
                if int(c.shape[0]) != m_layers:
                    return self._refuse(f"a conv state of {int(c.shape[0])} layers beside {m_layers} SSM layers")
                row = c[0, 0]
                conv.append((tuple(row.shape), str(c.dtype), int(row.numel()) * int(c.element_size())))
            if len(conv) > MAX_CONV:
                return self._refuse(f"{len(conv)} conv tensors (the state header names {MAX_CONV})")
        P = int(getattr(getattr(sched, "server_args", None), "mamba_track_interval", 0) or 64)
        P = max(16, min(1024, P))
        self.geo = Geometry(P, len(streams), row_kv, row_idx, m_layers, ssm_slot, conv)
        spec_note = self._canonical_check(sched, mp)
        if spec_note.startswith("MISMATCH"):
            # the files stay right (one layout writes and reads them, the identity carries it) -- only a reader of another layout could not
            # take them; named, not refused (rule 14.10.: a weakness is named and fixed, never hidden by switching off)
            logger.warning("%s the state section is NOT k8's canonical blob (%s): files of this store are portable to this layout only", MARK,
                           spec_note)
        why = self._folder(DEFAULT_DIR)
        if why:
            return self._refuse(why)
        self.sched, self.tree, self.full, self.idx_bufs, self.mamba, self.mcomp = sched, tree, full, idx, mp, mcomp
        self._idx2d = [b.view(torch.uint8).reshape(-1, row_idx) for b in idx] if row_idx else []
        self._wrap_resets(tree)
        self.kbase = nat.u64_array([int(s.host_k.data_ptr()) for s in streams])
        self.vbase = nat.u64_array([int(s.host_v.data_ptr()) for s in streams])
        self.dev = streams[0].arena_k.device
        self.sc = None
        if mp is not None:
            try:
                from flliper.srt import formhp_statecache as _sc

                st = _sc.engaged()
                if st and int(st.get("ptr", 0)) == int(mp.mamba_cache.temporal.data_ptr()) and st.get("cpu_view"):
                    self.sc = st
            except Exception:  # noqa: BLE001 -- the copy-engine way stays
                self.sc = None
        self._make_store(sched)
        # 64 MiB of pages per batch (192 at the operation's geometry): the per-batch calls hand the GIL to the busy scheduler thread, so
        # fewer batches = fewer hand-offs (a 40k restore: 4 batches, not 13); the read side holds two of them, the write side one
        self.batch_pages = max(1, int((64 << 20) // max(1, self.geo.page_file)))
        rows_all = int(streams[0].host_k.shape[0])
        ctx = int(getattr(getattr(sched, "server_args", None), "context_length", 0) or 0)
        max_rows = min(rows_all, (ctx + P) if ctx > 0 else rows_all)
        self.w = _Staging(self.geo, self.dev, self.batch_pages, max_rows, with_ssm=self.sc is None)
        self.r = _Staging(self.geo, self.dev, self.batch_pages, max_rows, with_ssm=self.sc is None, double=True, with_pages=False)
        if getattr(self.dev, "type", "cpu") == "cuda" and self.geo.row_idx and self.idx_bufs:
            try:
                from flliper.srt import formhp_l3d_kernels as _kern

                cpu_t, dev_t = self.r._pinned(8 * len(self.idx_bufs))
                self._ptab = (cpu_t.view(torch.int64).numpy(), dev_t.view(torch.int64))
                self._idx_kernel = _kern.l3d_idx_rows
            except Exception as exc:  # noqa: BLE001 -- the copy per layer stays
                logger.warning("%s the one-launch index copy is not there (%s: %s): one copy per layer", MARK, type(exc).__name__, exc)
                self._idx_kernel = None
        self._book(self.w.pinned_bytes + self.w.anon_bytes + self.r.pinned_bytes + self.r.anon_bytes)
        if getattr(self.dev, "type", "cpu") == "cuda":
            self.streams = (torch.cuda.Stream(device=self.dev, priority=0), torch.cuda.Stream(device=self.dev, priority=0))
        self._begin(sched, start)
        logger.info("%s ATTACH dir=%s geometry=%s page_file=%.1f KiB state_file=%.1f MiB state_cpu_view=%s canonical=%s staging=%.1f MiB "
                    "(pinned, mapped: no VRAM) + %.1f MiB io; persist=%s restore=%s (runtime: %s / %s); the identity check and the census run "
                    "on the write thread", MARK, self.file_path, json.dumps(self.geo.describe()), self.geo.page_file / 1024.0,
                    self.geo.state_file(0) / _MIB, self.sc is not None, spec_note, (self.w.pinned_bytes + self.r.pinned_bytes) / _MIB,
                    (self.w.anon_bytes + self.r.anon_bytes) / _MIB, persist_on(), restore_on(), ENV_PERSIST, ENV_RESTORE)
        return True

    def _folder(self, otherwise: str) -> str:
        """Where the store lies (the switch, or ``otherwise``). -> why it cannot be there, "" = it can"""
        self.file_path = (os.environ.get(ENV_DIR, "") or otherwise).rstrip("/")
        parent = os.path.dirname(self.file_path) or "/"
        if not os.path.isdir(parent):
            return f"the store's parent {parent} does not exist (mount a folder of a fast local disk at {os.path.dirname(otherwise)})"
        if _on_rootfs(parent) and not _env_on(ENV_ALLOW_ROOTFS, "0"):
            return f"the store's parent {parent} lies on the root filesystem (a container layer, not the NVMe volume); mount a folder of a fast local disk at {os.path.dirname(otherwise)} or set {ENV_DIR}"
        return ""

    def _make_store(self, sched) -> None:
        from flliper.srt.pdflip.solo_l3 import model_name

        budget, min_free = _pot.limit() or int(_env_f(ENV_GIB, 150.0) * _GIB), int(_env_f(ENV_MIN_FREE_GIB, 32.0) * _GIB)
        self.store = Store(self.file_path, self.geo, budget, min_free, self.nat, name=model_name(getattr(sched, "server_args", None)))

    def _begin(self, sched, start: bool) -> None:
        """Everything is there: the threads (the identity check and the census run on the write thread), the last writes of a server that ends, the switches."""
        self.ident = self._identity(sched)
        self.state = "starting"
        if not start:
            return
        self._l3wb_thread = threading.Thread(target=self._write_loop, args=(self.ident,), name="l3d-write", daemon=True)
        self._threads = [self._l3wb_thread, threading.Thread(target=self._lookup_loop, name="l3d-lookup", daemon=True),
                         threading.Thread(target=self._read_loop, name="l3d-read", daemon=True)]
        for t in self._threads:
            t.start()
        try:
            from flliper.srt.mem_cache import l3_final_drain as _fd

            _fd.register(self)
        except Exception:  # noqa: BLE001 -- the SIGTERM drain is an attachment
            pass
        try:
            from flliper.srt import formhp_pf2b_switches as _sw

            _sw.start()
        except Exception:  # noqa: BLE001 -- the runtime A/B is an attachment
            pass

    def _wrap_resets(self, tree) -> None:
        """The tree's resets (``reset``: a flush / the VRAM dial's shrink; ``reset_keep``: the L1.5 partial reset) wait for the L3D step in
        flight and move the generation: every job of the old tree is void -- its locks died with the tree (no dec), its rows and state ids
        went back with the pools' clear (no free, no write into them)."""
        for name in ("reset", "reset_keep"):
            orig = getattr(tree, name, None)
            if orig is None or getattr(orig, "_l3d_wrapped", False):
                continue

            def wrapped(*a, _orig=orig, _name=name, **k):
                with self._io:
                    self.gen += 1
                    for rj in self.hold_locks:
                        self._forget_depth(rj.req)
                    self.hold_locks = []
                    self._inc("tree_resets")
                    logger.info("%s the tree is reset (%s): generation %d -- %d persist job(s) queued, %d restore(s) in flight are void", MARK,
                                _name, self.gen, len(self.persist_q), len(self.restores))
                    return _orig(*a, **k)

            wrapped._l3d_wrapped = True
            setattr(tree, name, wrapped)

    def _through(self, exc: BaseException, what: str) -> None:
        """A step has failed, maybe with some of its copies on their way: they are through before it ends. Behind it the rows are given to somebody else (a reset, the request that comes next), and what came late would lie under
        his tokens. Where that cannot be told, because the card does not answer or has not for :data:`_EVENT_WAIT_MAX_S`, ``exc`` says so and the rows stay taken (:meth:`_finish_restore`)."""
        streams = [s for s in self.streams if s is not None]
        if not streams:
            return
        try:
            if isinstance(exc, TimeoutError):
                raise exc
            for s in streams:
                s.synchronize()
        except Exception as lost:  # noqa: BLE001 -- said, and kept in mind
            exc._l3d_open = True
            logger.error("%s %s failed (%s: %s), and its copies cannot be waited for (%s: %s): what they go to is nobody's from here on", MARK, what, type(exc).__name__, exc, type(lost).__name__, lost)

    def _step(self, gen: int, what: str):
        """One step on the card's stores: under ``_io``, refused (``_Void``) when the tree was reset since the job began."""
        return _Step(self, int(gen), what)

    def _canonical_check(self, sched, mp) -> str:
        """k8: the state section of a state file IS the canonical blob (temporal of every layer, then conv of every layer) when its bytes
        are the spec's. -> "ok", "n/a (...)" (no spec for this config: the file's own geometry stands) or "MISMATCH ..."."""
        if mp is None:
            return "n/a (no state pool)"
        try:
            from flliper.srt.mem_cache.canonical_page_store import derive_mamba_blob_spec

            spec = derive_mamba_blob_spec(getattr(sched, "model_config", None), mp, num_linear_layers=self.geo.m_layers)
        except Exception as exc:  # noqa: BLE001 -- a config without a declared shape: the geometry in the identity separates stores
            return f"n/a ({type(exc).__name__})"
        if int(spec.temporal_layer_bytes) != self.geo.ssm_slot_bytes or int(spec.conv_bytes) != self.geo.conv_bytes:
            return (f"MISMATCH spec temporal/layer={spec.temporal_layer_bytes} conv={spec.conv_bytes} vs pool {self.geo.ssm_slot_bytes} / "
                    f"{self.geo.conv_bytes}")
        return "ok"

    def _book(self, nbytes: int) -> None:
        try:
            from flliper.srt import formhp_hostkv as _hkv

            _hkv._bk("l3d", int(nbytes), "FORMHP-L3D: mapped pinned staging (index / conv / slot rows) + O_DIRECT page and state buffers")
        except Exception:  # noqa: BLE001 -- the account is an attachment
            pass

    def _identity(self, sched) -> dict:
        """k37's ``solo_l3.identity`` (the launcher's ``l3_persist_identity`` on the server's own arguments) + the L3D geometry."""
        sa = getattr(sched, "server_args", None)
        try:
            from flliper.srt.pdflip import solo_l3 as S

            ident = dict(S.identity(sa))
        except Exception as exc:  # noqa: BLE001 -- the geometry and the model path still separate
            ident = {"model_path": os.path.realpath(str(getattr(sa, "model_path", "") or "")), "identity_error": type(exc).__name__}
            from flliper.srt.layers.moe.gguf_layout import ENV_EXPERTS

            if str(os.environ.get(ENV_EXPERTS, "") or "").strip():
                ident["experts"] = os.path.realpath(os.environ[ENV_EXPERTS].strip())
        ident["l3d"] = self.geo.describe()
        return json.loads(json.dumps(ident, sort_keys=True))      # the file is compared after a JSON round trip: no tuple may differ

    # ------------------------------------------------------------------------------------------------------------- CUDA helpers
    def _gate(self, what: str):
        from flliper.srt.formhp_capture_gate import foreign_cuda_gate

        return foreign_cuda_gate(what)

    def _on_card(self) -> bool:
        return getattr(self.dev, "type", "cpu") == "cuda"

    def _events_now(self) -> List[Any]:
        """Events on the scheduler thread's current stream and on the forward stream (the card's writes of what was just cached)."""
        if not self._on_card():
            return []
        import torch

        cur = torch.cuda.current_stream(self.dev)
        ev = torch.cuda.Event()
        ev.record(cur)
        out = [ev]
        from flliper.srt.speculative.formhp_round_record import beside_streams  # qwen-v100-1223: a decode round writes its GDN states beside the forward stream

        for fs in (getattr(self.sched, "forward_stream", None), *beside_streams()):
            if isinstance(fs, torch.cuda.Stream) and fs != cur:
                ev2 = torch.cuda.Event()
                ev2.record(fs)
                out.append(ev2)
        return out

    def _wait(self, events: Sequence[Any], what: str) -> None:
        """Poll the events OUTSIDE the capture gate (each query inside it): a wait never holds a capture back."""
        t_end = time.monotonic() + _EVENT_WAIT_MAX_S
        for ev in events or ():
            while True:
                with self._gate(what):
                    done = ev.query()
                if done:
                    break
                if time.monotonic() > t_end:
                    raise TimeoutError(f"{what}: a CUDA event did not complete within {_EVENT_WAIT_MAX_S:.0f} s")
                time.sleep(_POLL_S)

    def _record(self, stream) -> List[Any]:
        if stream is None:
            return []
        import torch

        ev = torch.cuda.Event()
        ev.record(stream)
        return [ev]

    @staticmethod
    def _stream_ctx(stream):
        if stream is None:
            return contextlib.nullcontext()
        import torch

        return torch.cuda.stream(stream)

    def _slots_to_host(self, stg: _Staging, tensors: Sequence[Any], n: int, stream, what: str):
        """``n`` int64 row ids of the device tensors ``tensors`` (in order) into the thread's mapped slot staging -> numpy view."""
        import torch

        cpu, dview = stg.slots
        if n > stg.slot_cap - 3 * self.batch_pages * self.geo.P:
            raise RuntimeError(f"{what}: {n} row ids beyond the staging's {stg.slot_cap - 3 * self.batch_pages * self.geo.P}")
        s64 = dview.view(torch.int64)
        o = 0
        with self._gate(what), self._stream_ctx(stream):
            for t in tensors:
                if o >= n:
                    break
                k = min(int(t.numel()), n - o)
                _kcopy(s64[o:o + k], t.reshape(-1)[:k])
                o += k
            evs = self._record(stream)
        self._wait(evs, what)
        if o < n:
            raise RuntimeError(f"{what}: {o} row ids for {n} rows")
        return cpu.view(torch.int64).numpy()[:n]

    def _sid_ints(self, tensors: Sequence[Any], stream) -> List[int]:
        with self._gate("l3d.sid"), self._stream_ctx(stream):
            return [int(t.reshape(-1)[:1].to("cpu").item()) if getattr(t, "is_cuda", False) else int(t.reshape(-1)[0]) for t in tensors]

    # ------------------------------------------------------------------------------------------------------------- hooks (scheduler thread)
    def on_finished(self, tree, req, radix_key) -> None:
        """End of ``cache_finished_req`` (after the per-path cap): the turn's states the tree keeps -- V1; the request's bookkeeping ends."""
        self._queue_path(tree, req, radix_key, "end", exact=True)
        self._queued.pop(str(getattr(req, "rid", "?")), None)

    def on_unfinished(self, tree, req, radix_key) -> None:
        """V2 (G3): end of ``cache_unfinished_req`` -- the chunk's new
        anchor is the cap's tail right now (kept); a later cap of the same round may take it before the turn ends, so it goes to the disk
        tier at its filing. Only states this request has not queued yet are locked."""
        self._queue_path(tree, req, radix_key, "chunk", exact=True)

    def on_turn_anchors(self, tree, req) -> None:
        """V2: ``cache_finished_req`` right after ``_pdflip_turn_insert`` -- the turn / branch / fork / system-grid anchors of the step are in
        the tree, the finishing cap has not run yet. The request's sequence is walked as far as the tree holds it (read-only)."""
        try:
            from array import array

            from flliper.srt.mem_cache.unified_radix_cache import bigram_anchor_key

            seq = getattr(req, "origin_input_ids", None)
            if seq is None:
                return
            toks = array("q", seq) if not (isinstance(seq, array) and seq.typecode == "q") else array("q", seq)
            out = getattr(req, "output_ids", None)
            if out:
                toks.extend(int(x) for x in out)
            if len(toks) < 2:
                return
            key = bigram_anchor_key(toks, len(toks) - 1, getattr(req, "extra_key", None), is_bigram=bool(getattr(tree, "is_eagle", False)),
                                    exact=bool(getattr(tree, "bigram_anchor_exact", False)), page_size=1)
            self._queue_path(tree, req, key, "turn", exact=False)
        except Exception as exc:  # noqa: BLE001 -- never the finish path
            self._inc("persist_hook_error")
            if self._count("persist_hook_error") <= 3:
                logger.warning("%s turn-anchor hook raised (%s: %s)", MARK, type(exc).__name__, exc)

    def _queue_path(self, tree, req, radix_key, kind: str, exact: bool) -> None:
        """Queue the persist of the states on ``radix_key``'s path that this request has not queued yet (and their pages). O(path), no
        device wait: the new state nodes are locked (their FULL path with them), events recorded, a job queued for the write thread."""
        t0 = time.perf_counter_ns()
        try:
            if self.state != "ready" or not persist_on() or radix_key is None:
                return
            if len(radix_key) < self.min_tokens:
                return
            ek = getattr(radix_key, "extra_key", None)
            # A probe's prompt (its own salt "pdv100-probe-...") is nobody's conversation: it is not written. The store is full
            # (148 of 150 GiB): the 12 GB of one morning's cold test prompts took the place of the oldest conversations there.
            # nemochonk-1225 (FORMHP-L3-OWN): nor is any other request of our own, by the beginning of its rid or its salt (mem_cache/l3_own_requests, as in the other store; the switch at 2 writes them).
            # A real conversation that goes on from what one of them computed files the whole path at its end, below
            from flliper.srt.formhp_pdv100_adopt import PROBE_SALT
            from flliper.srt.mem_cache import l3_own_requests as _own

            if (isinstance(ek, str) and ek.startswith(PROBE_SALT)) or (_own.mode() == _own.REAL_ONLY and _own.own(getattr(req, "rid", None), ek)):
                self._inc("persist_probe")
                return
            if getattr(req, "multimodal_inputs", None) is not None and not self._images_ok(req, radix_key.raw_token_ids(), "persist"):
                return
            from flliper.srt.mem_cache.unified_cache_components.tree_component import ComponentType

            if exact:
                path = _inserted_path(tree, radix_key)
            else:
                _pos, _st, walked = _device_walk(tree, radix_key, self.mcomp is not None)
                path = [n for n, take in walked if take == len(n.key)]
            if not path:
                if exact:
                    self._inc("persist_path_miss")
                return
            rid = str(getattr(req, "rid", "?"))
            seen = self._queued.setdefault(rid, set())
            if len(self._queued) > 4096:                          # a request that never reached cache_finished_req: never a growing dict
                for k in list(self._queued)[:1024]:
                    self._queued.pop(k, None)
                seen = self._queued.setdefault(rid, set())
            values, states, d = [], [], 0
            for node in path:
                v = node.component_data[ComponentType.FULL].value
                if v is None:
                    self._inc("persist_path_evicted")
                    return
                values.append(v)
                d += len(node.key)
                if self.mcomp is not None:
                    mv = node.component_data[ComponentType.MAMBA].value
                    if mv is not None and d not in seen:
                        states.append((d, mv, node))
            if self.mcomp is not None and not states:
                if kind == "end" and not seen:
                    self._inc("persist_no_state")
                return
            dmax = max(st_[0] for st_ in states) if states else (d // self.geo.P) * self.geo.P
            if dmax < self.min_tokens:
                return
            lock_nodes = [st_[2] for st_ in states] if states else [path[-1]]
            locks = [(node, tree.inc_lock_ref(node)) for node in lock_nodes]
            seen.update(st_[0] for st_ in states)
            job = PersistJob(rid, radix_key.raw_token_ids(), getattr(radix_key, "extra_key", None), values, dmax,
                             [(st_[0], st_[1]) for st_ in states], self._events_now(), locks, self.gen)
            self.persist_q.append(job)
            self._inc("persist_queued")
            self._inc(f"persist_{kind}")
            self.wake_w.set()
        except Exception as exc:  # noqa: BLE001 -- never the cache path
            self._inc("persist_hook_error")
            if self._count("persist_hook_error") <= 3:
                logger.warning("%s persist hook (%s) raised (%s: %s) -- not persisted", MARK, kind, type(exc).__name__, exc)
        finally:
            self.sched_ns += time.perf_counter_ns() - t0

    def on_arrival(self, req) -> None:
        """A long prompt arrives (scheduler thread). (v100's needle chain on b455429624: "RESTORE ... rows=0 (card had
        59364) ... read=27.3 MiB ... total 44 ms" -- the card held the rows AND a deeper state, the admission waited 82.5 instead of 13.3 ms).
        1. the card's own resume over the request's match limit (``_card_cover``): it leaves less than MIN_GAIN uncovered -> nothing;
        2. else the disk index is asked AT ONCE for a state at least MIN_GAIN deeper than the card's resume (the page-hash chain native, the
           index in C, the store's lock only if free): a miss -> nothing, no hold; a hit -> the request is held, the read is planned at the
           scheduler's next pass;
        3. only when the store is not ready yet (the census after the boot) or its lock is busy: the lookup thread, the request held
           meanwhile (bounded) -- the admission happens in the same scheduler pass as the arrival, so without the hold a hit would come
           too late."""
        t0 = time.perf_counter_ns()
        try:
            if self.state not in ("ready", "starting") or not restore_on():
                return
            ids = getattr(req, "origin_input_ids", None)
            if ids is None or len(ids) < self.min_tokens:
                return
            if getattr(req, "multimodal_inputs", None) is not None and not self._images_ok(req, ids, "lookup"):
                return
            rid = str(getattr(req, "rid", ""))
            if rid in self.lookups or rid in self.restores:
                return
            limit = _match_units(self.tree, req, len(ids))
            if limit < self.min_tokens:
                return
            gain = int(_env_f(ENV_MIN_GAIN, 512))
            _m, cover = self._card_cover(self.tree, ids, getattr(req, "extra_key", None), limit)
            if limit - cover < gain:
                self._inc("arrival_card_covers")
                return
            at, takes = self.t_step, _tempo.seconds(limit - cover)
            if at is not None and takes is not None and time.monotonic() - at > takes:
                self._inc("arrival_reader_stands")        # (the disk has not answered for longer than computing takes: nobody waits for it before it does)
                return
            lk = Lookup(rid, req, ids, getattr(req, "extra_key", None), limit, floor=cover + gain)
            self._inc("lookups")
            st = self.store
            if self.state == "ready" and st is not None and st.ready.is_set():
                done = self._lookup_core(lk, blocking=False)
                if done:
                    self._obs("lookup_ms", (time.monotonic() - lk.t0) * 1e3)
                    if lk.answer is None:
                        self._inc("lookup_miss_now")      # no hold: the admission takes the request in this very pass
                        return
                    self._inc("lookup_hits")
                    self.lookups[rid] = lk
                    self._hold(rid, limit - cover)
                    self.done_q.append(lk)                # planned at the next pass: the read is going to happen
                    return
            self.lookups[rid] = lk
            self._hold(rid, limit - cover)
            self.lookup_q.append(lk)
            self._inc("lookup_deferred")
            self.wake_l.set()
        except Exception as exc:  # noqa: BLE001
            self._inc("arrival_error")
            if self._count("arrival_error") <= 3:
                logger.warning("%s arrival hook raised (%s: %s)", MARK, type(exc).__name__, exc)
        finally:
            self.sched_ns += time.perf_counter_ns() - t0

    def _images_ok(self, req, ids, site: str) -> bool:
        """A prompt with images may use the tier (:func:`images_keyed`, the switch); counted per site, a refusal named (the first three)."""
        if not images_on():
            return False
        ok, why = images_keyed(req, ids)
        self._inc(f"images_{site}" if ok else "images_refused")
        if not ok and self._count("images_refused") <= 3:
            logger.warning("%s IMAGES rid=%s not in the disk tier (%s): %s", MARK, getattr(req, "rid", "?"), site, why)
        return ok

    def card_covers(self, req) -> int:
        """The depth a match of ``req``'s prompt resumes from on the card NOW (nothing touched)."""
        ids = getattr(req, "origin_input_ids", None)
        limit = _match_units(self.tree, req, len(ids)) if ids is not None and len(ids) else 0
        return self._card_cover(self.tree, ids, getattr(req, "extra_key", None), limit)[1] if limit > 0 else 0

    def _card_cover(self, tree, tokens, extra_key, units: int) -> Tuple[int, int]:
        """The card's part of the first ``units`` key units of ``tokens`` without touching the tree: (K/V depth, the depth a match resumes
        from -- the deepest state on the path, or the K/V depth without state components)."""
        from flliper.srt.mem_cache.unified_radix_cache import bigram_anchor_key

        key = bigram_anchor_key(tokens, int(units), extra_key, is_bigram=bool(getattr(tree, "is_eagle", False)),
                                exact=bool(getattr(tree, "bigram_anchor_exact", False)), page_size=1)
        m, s, _path = _device_walk(tree, key, self.mcomp is not None)
        return int(m), int(s if self.mcomp is not None else m)

    def _lookup_core(self, lk: Lookup, blocking: bool = True) -> bool:
        """``lk.answer`` from the disk index: the deepest state on the leading page run, ``lk.floor`` <= d <= the request's limit. The
        page-hash chain is native (the GIL released); the index read under the store's lock -- ``blocking`` False: a busy lock returns
        False (nothing answered) instead of waiting (the scheduler thread never waits for the write thread)."""
        st, P = self.store, self.geo.P
        limit = min(lk.limit, len(lk.tokens) - 1)      # the deepest prefix the request's own match can take (units = rows)
        hexes = page_hexes(lk.tokens, limit // P, P, lk.extra_key)
        keys = [key64(h) for h in hexes]
        if not st.lock.acquire(blocking=blocking):
            return False
        try:
            run = st.idx.run(keys)
            best = st.best_state(lk.tokens, hexes, run, limit, lk.extra_key, floor=lk.floor)
            while best is not None and not self._serves(lk, best[0]):
                best = st.best_state(lk.tokens, hexes, run, best[0] - 1, lk.extra_key, floor=lk.floor)
            if best is not None:
                st.hit(keys[: best[1]], best, int(time.time()))        # the hit is young: no eviction under the read
        finally:
            st.lock.release()
        if best is not None:
            d, j, fh, sk16, tail, nb = best
            lk.answer = (d, j, fh, sk16, tail, nb, hexes[:j])
        else:
            lk.answer = None
        return True

    def _serves(self, lk: Lookup, d: int) -> bool:
        """The prompt can go on from the state at ``d``, which lies on its path."""
        return True

    def holds(self, req) -> bool:
        rid = str(getattr(req, "rid", ""))
        return rid in self.held_since and not self._time_is_up(rid, time.monotonic())

    def _time_is_up(self, rid: str, now: float) -> bool:
        """Has ``rid``, which is held, waited long enough? Then it is computed (:meth:`_give_up`). Asked by every :meth:`service`: nobody asks for the request itself while nothing has changed that could let it in."""
        waited = now - self.held_since[rid]
        if waited <= _env_f(ENV_HOLD_MAX_S, 60.0) and now <= self.hold_until.get(rid, (math.inf,))[0]:
            return False
        self._give_up(rid, waited)
        return True

    def _hold(self, rid: str, tokens: int, spent: float = 0.0) -> None:
        """``rid`` waits for ``tokens`` of its prompt from the disk: at most as long as computing them takes here, of which ``spent`` s are over. (No prompt measured yet: ``HOLD_MAX_S`` alone.)"""
        now, takes = time.monotonic(), _tempo.seconds(tokens)
        self.held_since.setdefault(rid, now)
        self.hold_until[rid] = (now + takes - spent if takes is not None else math.inf, int(tokens), takes or 0.0)

    def _give_up(self, rid: str, waited: float) -> None:
        """The time is up: ``rid`` is computed, from this pass on. NOTHING of its restore is given back here: the read thread may be writing into those rows at this very moment, and whoever got them now would find
        somebody else's tokens among his own. They stay the restore's until that thread is through with it: at once if it has not begun, else behind the batch it is at (:meth:`_go_on`). What is ready before
        the request has its seat is still taken."""
        self.held_since.pop(rid, None)
        _until, tokens, takes = self.hold_until.pop(rid, (0.0, 0, 0.0))
        self.epoch += 1
        self._inc("hold_expired")
        rj = self._not_begun(rid, "its time was up before anybody had begun to read it")
        logger.warning("%s TOO LATE rid=%s has waited %.1f s for %d tokens from the disk, computing them takes about %.1f s here: that is what is done now (%s) | %s", MARK, rid, waited, tokens, takes,
                       "nothing was planned yet" if rj is None else "their restore had not begun" if rj.let_go else f"{rj.bytes / _MIB:.1f} MiB had come", self.where())

    def _not_begun(self, rid: str, why: str) -> Optional[RestoreJob]:
        """The restore for ``rid``, which nobody waits for any more unless somebody else does: it goes at once if the read thread has not begun it. -> it, whatever becomes of it (None = there is none)"""
        rj = self.restores.get(rid)
        if rj is not None and not self._others_wait(rj):
            try:
                self.restore_q.remove(rj)
            except ValueError:                                         # (the read thread has it, or is through with it)
                pass
            else:
                rj.let_go = why
                self.done_q.append(rj)
        return rj

    def _who_has_left(self, waiting: Sequence[Any]) -> None:
        """A client who hangs up while he waits is taken out of the scheduler's queue, and so is a request the queue has no room or no time for; nobody says so here. So it is looked at: who was ``waiting`` (in the queue, or
        beside it for one plan: ``Scheduler.get_new_batch_prefill``), is not any more and has no seat, has left. What has come from the disk for him is locked for nobody: it was, for up to :data:`HOLD_LOCK_MAX_S`, and a
        long prompt that needed those rows stood before them. A read that has not begun goes at once; what becomes of the others, :meth:`_go_on` says. (A prompt that goes to the V100s' group leaves the queue as well, and
        locks its prefix itself: ``formhp_pdv100_adopt.maybe_divert``.)"""
        mine = {x.rid: x.req for some in (self.lookups.values(), *self.waiters.values(), self.restores.values(), self.hold_locks) for x in some}
        there = {id(r) for r in waiting}
        stands = frozenset(rid for rid, req in mine.items() if id(req) in there)
        gone = frozenset(rid for rid in self.stood - stands if rid in mine and getattr(mine[rid], "req_pool_idx", None) is None)
        self.stood, self.left = stands, (self.left | gone) & (mine.keys() - stands)
        for rid in gone:
            self._release_hold(rid)
            self._not_begun(rid, "the request had left before anybody had begun to read it")

    def _others_wait(self, rj: RestoreJob) -> bool:
        """Is another request held for the state that ``rj`` brings? Any thread."""
        return any(lk.rid in self.held_since for lk in self.waiters.get((rj.fh, rj.tail), ()))

    def _unwanted(self, rj: RestoreJob) -> str:
        """Why nobody waits for this restore any more; "" = somebody does. Any thread."""
        if self._others_wait(rj):
            return ""
        if _req_gone(rj.req):
            return "the request ended while its prefix was read"
        return "its time was up, the request is being computed" if getattr(rj.req, "req_pool_idx", None) is not None else ""

    def _go_on(self, rj: RestoreJob) -> None:
        """The read thread, between two steps of a restore: what nobody waits for ends here. (Every step before has waited for its copies.) But whoever hangs up often asks again at once, and needs just this: it is read to its
        end, unless somebody else waits for the disk."""
        self.t_step = time.monotonic()
        why = self._unwanted(rj)
        if not why and rj.rid in self.left and self.restore_q and not self._others_wait(rj):
            why = "the request has left, and somebody else waits for the disk"
        if why:
            raise _LetGo(why)

    def _release_hold(self, rid: str) -> None:
        self.hold_until.pop(rid, None)
        t = self.held_since.pop(rid, None)
        if t is not None:
            self.epoch += 1
            self._obs("hold_ms", (time.monotonic() - t) * 1e3)

    def service(self, sched) -> None:
        """Every scheduler pass: finished work in, lookups answered -> restore plans, restores inserted, hold locks dropped, the MIN line."""
        t0 = time.perf_counter_ns()
        try:
            if self.lookups or self.restores or self.hold_locks or self.left:
                self._who_has_left([*(getattr(sched, "waiting_queue", None) or ()), *(getattr(sched, "_pdflip_vision_parked_reqs", None) or ())])
            n = 0
            while self.done_q and n < 64:
                item = self.done_q.popleft()
                n += 1
                if isinstance(item, PersistJob):
                    self._persist_unlock(item)
                elif isinstance(item, Lookup):
                    if self.state == "starting" and self.store is not None and self.store.ready.is_set():
                        self.state = "ready"         # (a request waited for the store: its lookup hears of it from the store itself, and may be here before the write thread's word)
                    self._plan_restore(item)
                elif isinstance(item, RestoreJob):
                    self._finish_restore(item)
                elif isinstance(item, tuple) and item and item[0] == "ready":
                    self.state = "ready"
                elif isinstance(item, tuple) and item and item[0] == "failed":
                    self.state, self.why = "failed", item[1]
                elif callable(item):
                    item()
            if self.state == "failed" and self.held_since:
                for rid in list(self.held_since):
                    self._release_hold(rid)
            if self.hold_locks:
                self._drop_hold_locks()
            now = time.monotonic()
            for rid in list(self.held_since):
                self._time_is_up(rid, now)
            if self.persist_q or self.in_hand:
                self._held_up(now)
            if now - self.t_min >= 60.0:
                self._min_line(now)
        except Exception as exc:  # noqa: BLE001
            self._inc("service_error")
            if self._count("service_error") <= 3:
                logger.warning("%s service raised (%s: %s)", MARK, type(exc).__name__, exc)
        finally:
            self.sched_ns += time.perf_counter_ns() - t0

    # ------------------------------------------------------------------------------------------------------------- persist
    def _held_up(self, now: float) -> None:
        """Does the write thread come on? A turn that has ended keeps its rows and states in the tree until that thread has them in its buffers. Where the disk does not answer, nothing would ever be given back, and
        at last no prompt would find room. So the log says where the thread stands, and what has waited :data:`WAITS_LONG_S` keeps no more than :data:`WAITING_SHARE` of either: beyond it the turn that waits longest
        is NOT WRITTEN. The conversation stays in the tree like any other and can go on; its next turn writes whatever is missing of its path. (What the thread has in hand stays taken, however much it is: it may be
        reading those rows at this very moment.)"""
        hand, waiting = self.in_hand, [j for j in list(self.persist_q) if j.gen == self.gen]        # (what waits since before a reset of the tree has nothing in it any more)
        waited, at_it = now - waiting[0].t0 if waiting else 0.0, now - hand[1] if hand else 0.0
        if max(waited, at_it) < WAITS_LONG_S:
            return
        share = self._share(waiting)
        if now - self.t_waits >= WAITS_AGAIN_S:
            self.t_waits = now
            logger.warning("%s WAITS the write thread does not come on: %s, %d turn(s) wait for it, the first for %.0f s, and keep %.0f %% of %s | %s", MARK,
                           "it is at nothing" if hand is None else f"it has been at rid={hand[0].rid} for {at_it:.0f} s", len(waiting), waited, 100 * share, self.KEPT, self.where())
        while share > WAITING_SHARE and now - waiting[0].t0 >= WAITS_LONG_S:
            job = waiting.pop(0)
            try:
                self.persist_q.remove(job)
            except ValueError:                                         # (the thread has just taken it)
                pass
            else:
                self.unwritten += 1
                self._inc("persist_unwritten")
                logger.error("%s NOT WRITTEN rid=%s: its %d tokens have waited %.0f s for the write thread, and what waits keeps more than %.0f %% of %s. The conversation stays in "
                             "memory and can go on, only the disk does not have this turn (%d such since the start)", MARK, job.rid, job.depth, now - job.t0, 100 * WAITING_SHARE, self.KEPT, self.unwritten)
                self._persist_unlock(job)
            share = self._share(waiting)

    def _share(self, waiting: Sequence[PersistJob]) -> float:
        """What these turns keep in the tree, as a share of the card's K/V rows or of its state slots, whichever is more. (The turns of a conversation have most of their path in common: it counts once.)"""
        rows, states, seen = 0, set(), {self.tree.root_node.id}
        for node, _res in [x for job in waiting for x in job.locks]:
            states.add(node.id)
            while node is not None and node.id not in seen:
                seen.add(node.id)
                rows += len(node.key)
                node = node.parent
        return max(rows / max(1, int(self.tree.token_to_kv_pool_allocator.size)), len(states) / max(1, int(self.mamba.size)) if self.mamba is not None else 0.0)

    def where(self) -> str:
        """Of each thread of this tier the line it stands in and who has called that, the innermost first."""
        frames, out = sys._current_frames(), []
        for t in self._threads:
            f, at = frames.get(t.ident) if t.is_alive() else None, []
            while f is not None and len(at) < 5:
                at.append(f"{os.path.basename(f.f_code.co_filename)}:{f.f_lineno} {f.f_code.co_name}")
                f = f.f_back
            out.append(f"{t.name}: {' < '.join(at) if at else 'it has ended'}")
        return "; ".join(out)

    def _persist_unlock(self, job: PersistJob) -> None:
        from flliper.srt.mem_cache.base_prefix_cache import DecLockRefParams

        if job.gen != self.gen:
            job.locks = []                    # they died with the tree that was reset
        for node, res in job.locks or ():
            try:
                self.tree.dec_lock_ref(node, DecLockRefParams(skip_lock_node_ids=dict(getattr(res, "skip_lock_node_ids", {}) or {})))
            except Exception as exc:  # noqa: BLE001
                self._inc("unlock_error")
                if self._count("unlock_error") <= 3:
                    logger.warning("%s unlock raised (%s: %s)", MARK, type(exc).__name__, exc)
        had = bool(job.locks)
        job.locks = []
        self._obs("lock_ms", job.lock_ms)
        retry = getattr(self.tree, "_pdflip_cap_retry_busy", None) if had else None
        if callable(retry):
            try:
                retry()        # the per-path cap skipped what L3D held (busy): it takes it now, as after the finished request's own unlock
            except Exception:  # noqa: BLE001
                self._inc("cap_retry_error")

    def _post_gathered(self, job: PersistJob) -> None:
        """Every byte the job reads from the card's stores is in L3D's buffers: the scheduler may drop the locks."""
        if not job.gathered:
            job.gathered = True
            job.lock_ms = (time.monotonic() - job.t0) * 1e3
            self.done_q.append(job)

    def _persist(self, job: PersistJob) -> None:
        """The write thread: wait the turn's events (G2), gather the missing states and pages under the locks, hand the locks back, write."""
        g, st, nat = self.geo, self.store, self.nat
        P = g.P
        stream = self.streams[0]
        if _rebuild.closed() or _rebuild.disk_closed():
            raise _Void("the lists its rows come from were found damaged")
        from flliper.srt import formhp_wrong_sum as _sums
        from flliper.srt.layers.moe import formhp_nan_response as _nr

        self._wait(job.events, "l3d.persist.wait")                  # (the cards are through with the rounds its rows are of: the tallies look at no other)
        if not _sums.judged():
            self._inc("persist_unjudged")
            if self._count("persist_unjudged") <= 3:
                logger.warning("%s rid=%s is not written: nobody has added up within %.0f s what was computed last (FORMHP-PASS-TALLY, FORMHP-ROUND-TALLY)", MARK, job.rid, _sums.JUDGED_S)
            raise _Void("its rows have not been added up")
        if _nr.kv_l3_blocked() or job.turn != _nr.disk_turn():      # (behind the line above: what is written from here on was found right)
            raise _Void("the disk takes nothing: something wrong was computed (FORMHP-WRONG-READ, FORMHP-WRONG-SUM)")
        with self._step(job.gen, "persist.slots"):
            slots_np = self._slots_to_host(self.w, job.values, job.depth, stream, "l3d.persist.slots")
            sids = self._sid_ints([s[1] for s in job.states], stream) if job.states else []
        hexes = page_hexes(job.tokens, job.depth // P, P, job.extra_key)
        keys = [key64(h) for h in hexes]
        now = int(time.time())
        have, missing, new, anchors = self._not_there(job, hexes, keys, sids)
        room, need = self._room(), self._bytes_of(missing, new)
        if need > room:                                                 # (more than :meth:`_evict` keeps free behind every turn: the room is made first, for the limit holds at every moment)
            with st.lock:
                st.used(keys, anchors, now)                             # (nobody makes room for the end of a conversation with its beginning)
            self._evict(need)
            have, missing, new, anchors = self._not_there(job, hexes, keys, sids)
            room, need = self._room(), self._bytes_of(missing, new)
        if need > room:                                                 # (nobody else may go, or the server ends and does not look for anybody: what fits is written, from the first token on)
            cut = self._fits(room if self._ending else max(0, room - _pot.headroom(st.budget) // 2), st.ends(len(keys), anchors), missing, new)
            self._inc("persist_cut")
            self.cuts.append(job)
            if not cut:
                self._post_gathered(job)
                return
            n = cut // P
            hexes, keys, have, missing = hexes[:n], keys[:n], have[:n], [i for i in missing if i < n]
            new, anchors = [x for x in new if x[0] <= cut], [a for a in anchors if a[0] <= cut]
        # the files' times: a section's are its state's, the files of those that are there already are asked (the index has the second of the last use)
        ends = st.ends(len(keys), anchors)
        times = file_times(ends, self._times_there(hexes, anchors), now)
        page_when = st.page_times(len(keys), ends, times)
        when = dict(zip(ends, times))
        # a page that has been here before and was lost: states of other conversations may still need it, and none of them is younger than this second and as deep as the page's own end (:meth:`Store._settle` finds the section
        # it belongs to)
        behind = max((i for i, h in enumerate(have) if h), default=0)
        back = [i for i in missing if i < behind or keys[i] in st.lost]
        page_when[back] = [when_of(now, (i + 1) * P) for i in back]
        waiting: List[Tuple[int, str, int, str, str, int]] = []         # states written, not in the index yet, nor there by their name: (depth, floor, tail, key, path, bytes)
        try:
            with st.taking([os.path.basename(st.state_path(fh, tail, sk)) for _d, fh, tail, sk, _sid in new]):
                # 1) the states (their ids are locked): each gathered and written at once (one state buffer), but it gets its name behind its pages
                for k, (d, fh, tail, sk, sid) in enumerate(new):
                    path = st.state_path(fh, tail, sk)
                    with self._step(job.gen, "persist.state"):
                        nb = self._gather_state(job, d, d // P, tail, fh, sk, sid, slots_np, stream)
                    if k == len(new) - 1 and not missing:
                        self._post_gathered(job)
                    if os.path.exists(path):                             # (another process was faster: it stays)
                        waiting.append((d, fh, tail, sk, path, nb))
                        continue
                    stv, _dr = nat.write_files([path + ".part"], [path + ".part.part"], [self.w.state[1]], [nb], fsync=_env_on(ENV_FSYNC, "0"), whens=[when[d]])
                    if stv and stv[0] in (0, 2):
                        waiting.append((d, fh, tail, sk, path, nb))
                    else:
                        self._inc("state_write_error")
                # 2) the pages, batch by batch: gather (rows locked), then write; the locks go after the last gather
                batches = [missing[i:i + self.batch_pages] for i in range(0, len(missing), self.batch_pages)]
                for bi, pages in enumerate(batches):
                    with st.taking([os.path.basename(st.page_path(hexes[p])) for p in pages]):
                        with self._step(job.gen, "persist.pages"):
                            self._gather_pages(pages, slots_np, stream)
                        if bi == len(batches) - 1:
                            self._post_gathered(job)
                        self._write_page_batch(pages, hexes, keys, page_when, job)
                self._post_gathered(job)
                # 3) from the beginning of the conversation on: the times of what was there before, and the new states' names
                with st.lock:
                    run = st.idx.run(keys)

                def name(d: int) -> None:
                    """The state at ``d`` gets its name when every page in front of it has one: where it is, its section is whole."""
                    if not waiting or waiting[0][0] != d or d // P > run:
                        return
                    _d, fh, tail, sk, path, nb = waiting[0]
                    mine = os.path.exists(path + ".part")
                    if mine:
                        os.rename(path + ".part", path)
                    else:
                        nat.touch([path], [when[d]])
                    waiting.pop(0)
                    with st.lock:
                        if st.ended(os.path.basename(path), 0 if mine else 2):
                            st.note_state(fh, tail, sk, nb, when[d])
                    job.states_written += mine
                    job.bytes += nb * mine

                self._renew_files(hexes, anchors, times, have, {a[0] for a in new}, name)
        finally:
            for _d, _fh, _tail, _sk, path, _nb in waiting:               # (a page could not be written, or the tree is gone: nobody could go on from it)
                self._inc("states_dropped")
                with contextlib.suppress(OSError):
                    os.unlink(path + ".part")
        # 4) the whole conversation is as young as this second (the session ages as one), then the budget. Pages of this turn without a state behind them are the first to go
        with st.lock:
            if g.m_layers:
                anchors = [a for a in anchors if st.has_state(a)]
                last = anchors[-1][0] // P if anchors else 0
                alone = [keys[i] for i in missing if i >= last]
                st.idx.set(alone, [0] * len(alone))
                keys = keys[:last]
            st.used(keys, anchors, now)
            if g.m_layers:
                st.link(anchors)
        if not self._ending:
            self._evict()
        st.write_links()
        self._inc("pages_written", job.pages_written)
        self._inc("states_written", job.states_written)
        self._inc("bytes_written", job.bytes)
        self._obs("persist_ms", (time.monotonic() - job.t0) * 1e3)

    def _not_there(self, job: PersistJob, hexes: Sequence[str], keys: Sequence[int], sids: Sequence[Any]) -> Tuple[Sequence[int], List[int], List[Tuple[int, str, int, str, Any]], List[Tuple[int, str, int, str]]]:
        """What the store has of a path and what is to be written of it. -> (of each page whether it is there, the pages that are not, the job's states that are not: (depth, floor, tail, key, the state), all states of the path there will be)"""
        st, P = self.store, self.geo.P
        with st.lock:
            have = st.idx.has(keys)
            there = st.anchors(hexes, job.tokens, job.extra_key, job.depth)
        old, new = {a[0] for a in there}, []
        for (d, _mv), sid in zip(job.states, sids):
            j, tail = d // P, d % P
            fh = hexes[j - 1] if j > 0 else root_hex(job.extra_key)
            if d not in old:
                new.append((d, fh, tail, state_key(fh, job.tokens[j * P: d]), sid))
        return have, [i for i, h in enumerate(have) if not h], new, sorted([*there, *((d, fh, tail, sk[:16]) for d, fh, tail, sk, _sid in new)])

    def _state_size(self, d: int, tail: int, sid: Any) -> int:
        """The bytes of the file :meth:`_gather_state` will make."""
        return self.geo.state_file(tail)

    def _bytes_of(self, pages: Sequence[int], states: Sequence[Tuple[int, str, int, str, Any]]) -> int:
        return len(pages) * self.geo.page_file + sum(self._state_size(d, tail, sid) for d, _fh, tail, _sk, sid in states)

    def _room(self) -> int:
        """So many bytes may be written now: within the limit, beside what the other stores of the pot have, and the filesystem keeps its ``min_free``."""
        st = self.store
        if self.pot is None and _pot.limit():                            # (nobody has looked at the other stores yet)
            return 0
        with st.lock:
            used = st.bytes_used()
        return max(0, min((st.budget if self.pot is None else self.pot.left) - used, st.free() - st.min_free))

    def _fits(self, room: int, ends: Sequence[int], missing: Sequence[int], new: Sequence[Tuple[int, str, int, str, Any]]) -> int:
        """The beginning of a path that can be written in ``room`` bytes, up to a place somebody can go on from: a state, or in a model without any the end of a page. -> its tokens"""
        cut = i = k = 0
        new = sorted(new, key=lambda x: x[0])
        for d in ends:
            while i < len(missing) and (missing[i] + 1) * self.geo.P <= d:
                room, i = room - self.geo.page_file, i + 1
            while k < len(new) and new[k][0] <= d:
                room, k = room - self._bytes_of((), new[k:k + 1]), k + 1
            if room < 0:
                break
            cut = d
        return cut

    def _say_cuts(self) -> None:
        """Of the conversations that did not fit: how much of them is on the disk, once everything of them has been written that will be. (A long prompt is several turns to the write thread, and at the end of a server the last one
        comes first.)"""
        jobs, self.cuts, seen = sorted(self.cuts, key=lambda job: -job.depth), [], []
        if not self._ending and self._count("persist_cut") > 3:                    # (within a minute: the same one again and again)
            return
        st, g = self.store, self.geo
        for job in jobs:
            hexes = page_hexes(job.tokens, job.depth // g.P, g.P, job.extra_key)
            n = len(hexes)
            if any(x[n - 1: n] == hexes[-1:] for x in seen):
                continue
            seen.append(hexes)
            with st.lock:
                run, there = st.idx.run([key64(h) for h in hexes]), st.anchors(hexes, job.tokens, job.extra_key, job.depth)
            deep = max((a[0] for a in there if a[0] // g.P <= run), default=0) if g.m_layers else run * g.P
            logger.warning("%s CUT rid=%s: the first %d of the %d tokens of this conversation are on the disk, %.2f GB behind them are not: they do not fit within the limit%s. Whoever goes on with it from the disk computes the rest "
                           "once more", MARK, job.rid, deep, job.depth, (n - deep // g.P) * g.page_file / 1e9, ", and there was no time to look for more room" if self.pot is not None and self._ending else "")

    def _times_there(self, hexes: Sequence[str], anchors) -> List[int]:
        """The times of the files the sections of a path end with, as they are on the disk; 0 = there is none."""
        st, out = self.store, []
        for path in [st.state_path(fh, tail, sk) for _d, fh, tail, sk in anchors] if self.geo.m_layers else [st.page_path(h) for h in hexes]:
            try:
                out.append(os.stat(path).st_mtime_ns)
            except OSError:
                out.append(0)
        return out

    def _renew_files(self, hexes: Sequence[str], anchors, times: Sequence[int], have: Optional[Sequence[int]] = None, new: Any = (), name: Any = None) -> int:
        """The files of a path's sections get these times, where they are not there yet: the beginning of the conversation first, in a section its pages in front of its state. So whenever the server is ended, nothing in front
        of a state is older than it. ``new``: the depths of the states that have no name yet and get it here, in their turn (``name(depth)``); of their sections' pages those that were there before (``have``) belong to another
        conversation as well, and are as young as whoever needs them last. -> files."""
        import numpy as np

        st, n, count = self.store, len(hexes), 0
        ends = st.ends(n, anchors)
        at = np.searchsorted(np.array(ends, dtype=np.int64), (np.arange(n, dtype=np.int64) + 1) * self.geo.P)
        first = np.searchsorted(at, np.arange(len(ends) + 1)).tolist()                        # (of each section its first page)
        paths: List[str] = []
        whens: List[int] = []
        for k, (d, t, w) in enumerate(zip(ends, times, self._times_there(hexes, anchors))):
            if d in new or w != t:
                files = [st.page_path(hexes[i]) for i in range(first[k], first[k + 1]) if d not in new or have[i]]
                if d not in new and self.geo.m_layers:
                    files.append(st.state_path(*anchors[k][1:]))
                paths += files
                whens += [t] * len(files)
            if d in new:
                count += self.nat.touch(paths, whens)
                paths, whens = [], []
                name(d)
        return count + self.nat.touch(paths, whens)

    def _evict(self, coming: Optional[int] = None) -> None:
        """Whatever has not been used for the longest time goes, until there is room for ``coming`` bytes. None: for the turns to come, half of :func:`formhp_l3d_pot.headroom`, so that one of them has to wait for room only
        where it writes more than that (:meth:`_persist`). On the write thread, beside everything else; the store's lock is held for the plan alone."""
        st = self.store
        st.coming, st.last = coming, self._ending
        if self.pot is None and _pot.limit():
            self.pot = _pot.Pot(st, self._l3wb_stop)
        if self.pot is not None:
            paths, n, b, thinned = self.pot.clear()
        else:
            with st.lock:
                paths, n, b = st.evict_plan()
                thinned = st.thinned if paths else (0, 0)
        if paths:
            st.write_links()
            self.nat.unlink(paths)
            self._inc("evicted_files", n)
            self._inc("evicted_bytes", b)
        if thinned[0]:
            logger.info("%s THIN %d state(s), %.1f MiB, out of the middle of conversations nobody has used for %.1f h: their pages stay, and whoever goes back there computes from the state in front of it", MARK, thinned[0],
                        thinned[1] / _MIB, _env_f(ENV_THIN_AFTER_S, 21600) / 3600)

    def _gather_pages(self, pages: Sequence[int], slots_np, stream) -> None:
        """Pages ``pages`` (indices into the path) into the write page buffer: the index rows through the mapped staging (one gather per
        layer on L3D's stream), K / V by memcpy in C."""
        import numpy as np
        import torch

        g, nat = self.geo, self.nat
        P, L = g.P, g.L
        n = len(pages) * P
        sel = np.ascontiguousarray(np.concatenate([slots_np[p * P:(p + 1) * P] for p in pages]), dtype=np.int64)
        cpu_idx, dev_idx = self.w.idx
        if g.row_idx:
            ids64, _ids32 = self.w.batch_ids(sel, n)
            with self._gate("l3d.persist.idx"), self._stream_ctx(stream):
                outs = dev_idx[:L * n * g.row_idx].view(L, n, g.row_idx).unbind(0)
                for l in range(L):
                    torch.index_select(self._idx2d[l], 0, ids64, out=outs[l])
                evs = self._record(stream)
            self._wait(evs, "l3d.persist.idx")
        base = self.w.pages[1]
        out_ptrs = nat.ptrs([base + i * g.page_file + PAGE_HDR for i in range(len(pages))])
        rc = nat.lib().l3d_build_pages_mt(L, P, len(pages), sel.ctypes.data_as(nat.I64P), self.kbase, self.vbase, g.row_kv,
                                          ctypes.c_void_p(int(cpu_idx.data_ptr())), g.row_idx, out_ptrs, self.copy_threads)
        if rc < 0:
            raise RuntimeError("a row id below 0 in a persist job")

    def _write_page_batch(self, pages: Sequence[int], hexes: Sequence[str], keys: Sequence[int], page_when, job: PersistJob) -> None:
        g, st, nat = self.geo, self.store, self.nat
        base = self.w.pages[1]
        finals, parts, bufs, lens = [], [], [], []
        now = int(time.time())
        for i, p in enumerate(pages):
            addr = base + i * g.page_file
            crc = nat.crc32c(addr + PAGE_HDR, g.page_payload)
            ctypes.memset(addr, 0, PAGE_HDR)
            hdr = struct.pack(PAGE_FMT, PAGE_MAGIC, 1, g.P, g.L, g.row_kv, g.row_idx, g.page_payload, crc, bytes.fromhex(hexes[p]), now)
            ctypes.memmove(addr, hdr, len(hdr))
            path = st.page_path(hexes[p])
            finals.append(path)
            parts.append(path + ".part")
            bufs.append(addr)
            lens.append(g.page_file)
        whens = [int(page_when[p]) for p in pages]
        stv, _dr = nat.write_files(finals, parts, bufs, lens, fsync=_env_on(ENV_FSYNC, "0"), whens=whens)
        wrong = len(pages) - sum(1 for s in stv if s in (0, 2))
        if wrong:
            self._inc("page_write_error", wrong)
        was = [i for i, s in enumerate(stv) if s == 2]                   # (another process was faster)
        nat.touch([finals[i] for i in was], [whens[i] for i in was])
        with st.lock:
            put = [i for i, s in enumerate(stv) if st.ended(os.path.basename(finals[i]), s)]
            st.note_pages([keys[pages[i]] for i in put], [whens[i] for i in put])
            st.lost.difference_update([keys[pages[i]] for i in put])
            st.unsettled = st.unsettled or any(whens[i] == when_of(whens[i] // SEC, (pages[i] + 1) * g.P) for i in put)
        job.pages_written += sum(1 for s in stv if s == 0)
        job.bytes += sum(lens[i] for i, s in enumerate(stv) if s == 0)

    def _gather_state(self, job: PersistJob, d, j, tail, fh, sk, sid, slots_np, stream) -> int:
        """One state file into the write state buffer: header, tail tokens, tail rows, SSM (the host id's CPU view, else the staging),
        conv rows (staging). -> the file's bytes."""
        import numpy as np
        import torch

        g, nat = self.geo, self.nat
        lib = nat.lib()
        P = g.P
        base = self.w.state[1]
        body = base + STATE_HDR
        if tail:
            from array import array

            toks = job.tokens[j * P: d]
            tb = (toks if isinstance(toks, array) and toks.typecode == "q" else array("q", [int(x) for x in toks])).tobytes()
            ctypes.memmove(body, tb, len(tb))
        off = _align(8 * tail, 64)
        if tail:
            sel = np.ascontiguousarray(slots_np[j * P: d], dtype=np.int64)
            cpu_idx, dev_idx = self.w.idx
            if g.row_idx:
                ids64, _ids32 = self.w.batch_ids(sel, tail)
                with self._gate("l3d.persist.tail"), self._stream_ctx(stream):
                    outs = dev_idx[:g.L * tail * g.row_idx].view(g.L, tail, g.row_idx).unbind(0)
                    for l in range(g.L):
                        torch.index_select(self._idx2d[l], 0, ids64, out=outs[l])
                    evs = self._record(stream)
                self._wait(evs, "l3d.persist.tail")
            rc = lib.l3d_build_pages(g.L, tail, 1, sel.ctypes.data_as(nat.I64P), self.kbase, self.vbase, g.row_kv,
                                     ctypes.c_void_p(int(cpu_idx.data_ptr())), g.row_idx, nat.ptrs([body + off]))
            if rc < 0:
                raise RuntimeError("a row id below 0 in a state's tail")
            off += g.tail_bytes(tail)
        if g.ssm_bytes:
            self._ssm_out(sid, body + off, stream)
            off += g.ssm_bytes
        if g.conv_bytes:
            cpu_c, dev_c = self.w.conv
            with self._gate("l3d.persist.conv"), self._stream_ctx(stream):
                o = 0
                for c, (_shape, _dt, nb) in zip(self.mamba.mamba_cache.conv, g.conv):
                    n = g.m_layers * nb
                    _kcopy(dev_c[o:o + n].view(c.dtype).view(c[:, sid].shape), c[:, sid])
                    o += n
                evs = self._record(stream)
            self._wait(evs, "l3d.persist.conv")
            ctypes.memmove(body + off, int(cpu_c.data_ptr()), g.conv_bytes)
            off += g.conv_bytes
        crc = nat.crc32c(body, off)
        conv_rows = [nb for _s, _d, nb in g.conv] + [0] * (MAX_CONV - len(g.conv))
        ctypes.memset(base, 0, STATE_HDR)
        hdr = struct.pack(STATE_FMT, STATE_MAGIC, 1, g.P, g.L, g.row_kv, g.row_idx, int(d), int(tail), g.m_layers, g.ssm_slot_bytes,
                          len(g.conv), *conv_rows[:MAX_CONV], bytes.fromhex(fh), bytes.fromhex(sk), crc, off)
        ctypes.memmove(base, hdr, len(hdr))
        return _align(STATE_HDR + off)

    def _ssm_out(self, sid: int, dst: int, stream) -> None:
        """The SSM of id ``sid`` (every layer) to ``dst``: memcpy through the host id's CPU view (G2: the caller holds the tree's lock and
        waited the turn's events), else a gather into the staging on L3D's stream."""
        g, lib = self.geo, self.nat.lib()
        if self._cpu_ok(sid):
            at, step, sb = _layer_span(sid)
            lib.l3d_copy_strided(ctypes.c_void_p(dst), sb, ctypes.c_void_p(at), step, sb, g.m_layers)
            self._inc("ssm_cpu_out")
            return
        cpu_s, dev_s = self.w.ssm_pair(g)
        t = self.mamba.mamba_cache.temporal
        with self._gate("l3d.persist.ssm"), self._stream_ctx(stream):
            _kcopy(dev_s[: g.ssm_bytes].view(t.dtype).view(t[:, sid].shape), t[:, sid])
            evs = self._record(stream)
        self._wait(evs, "l3d.persist.ssm")
        ctypes.memmove(dst, int(cpu_s.data_ptr()), g.ssm_bytes)
        self._inc("ssm_dev_out")

    def _cpu_ok(self, sid: int) -> bool:
        if self.sc is None:
            return False
        try:
            from flliper.srt import formhp_statecache as _sc

            return bool(_sc.cpu_view_ok(int(sid)))
        except Exception:  # noqa: BLE001
            return False

    # ------------------------------------------------------------------------------------------------------------- restore (scheduler thread)
    def _plan_restore(self, lk: Lookup) -> None:
        """A lookup answered: decide, take rows + a state id, queue the read -- or release the hold."""
        rid = lk.rid
        self.lookups.pop(rid, None)
        a = lk.answer
        req = lk.req
        if a is None or rid not in self.held_since or not restore_on() or self.state != "ready" or _rebuild.closed() or _req_gone(req) or getattr(req, "req_pool_idx", None) is not None:
            self._release_hold(rid)
            return
        d, j, fh, sk16, tail, sbytes, hexes = a
        if (fh, tail) in self.inflight:
            self.waiters.setdefault((fh, tail), []).append(lk)     # one read per state: this request re-plans when it landed
            self._inc("restore_waits")
            return
        from flliper.srt.mem_cache.unified_cache_components.tree_component import ComponentType
        from flliper.srt.mem_cache.unified_radix_cache import bigram_anchor_key

        tree = self.tree
        key = bigram_anchor_key(lk.tokens, d, lk.extra_key, is_bigram=bool(getattr(tree, "is_eagle", False)),
                                exact=bool(getattr(tree, "bigram_anchor_exact", False)), page_size=1)
        if len(key) != d:
            self._inc("restore_key_short")
            self._release_hold(rid)
            return
        # the card's own resume over the REQUEST's match limit, not only up to d: a deeper state on the card (a newer turn's end the disk
        # has not got yet) is what the request resumes from -- reading d would be work for nothing (v100's needle chain, 21.12.)
        _mc, cover = self._card_cover(tree, lk.tokens, lk.extra_key, lk.limit)
        if cover >= d or d - cover < int(_env_f(ENV_MIN_GAIN, 512)):
            self._inc("restore_not_needed")
            self._release_hold(rid)
            return
        m, s, path = _device_walk(tree, key, self.mcomp is not None)
        m = min(m, d)
        # the card's part of the path is locked FIRST: the room the rows below may need must never come from this very prefix
        prefix_vals, lock = [], None
        if path:
            prefix_vals = [node.component_data[ComponentType.FULL].value[:take] for node, take in path]
            last = path[-1][0]
            lock = (last, tree.inc_lock_ref(last))
        alloc = tree.token_to_kv_pool_allocator
        slots = None
        why = ""
        if m < d:
            slots = alloc.alloc(d - m)
            if slots is None:
                from flliper.srt.mem_cache.base_prefix_cache import EvictParams

                tree.evict(EvictParams(num_tokens=d - m))
                slots = alloc.alloc(d - m)
            if slots is None:
                why = "restore_no_rows"
        sid = None
        if not why and self.mcomp is not None:
            sid = self.mcomp._alloc_mamba_slot()
            if sid is None:
                why = "restore_no_state_id"
        if why:
            if slots is not None:
                alloc.free(slots)
            self._unlock(lock)
            self._inc(why)
            self._release_hold(rid)
            return
        rj = RestoreJob(rid=rid, req=req, tokens=lk.tokens, extra_key=lk.extra_key, d=d, m=m, j=j, fh=fh, sk16=sk16, tail=tail,
                        sbytes=sbytes, hexes=hexes, slots=slots, sid=sid, prefix_vals=prefix_vals, lock=lock, events=self._events_now(),
                        gen=self.gen, takes=self.store.takes)
        self.restores[rid] = rj
        self.inflight[(fh, tail)] = rid
        self._hold(rid, d - cover, lk.spent)
        self.restore_q.append(rj)
        self._inc("restores_planned")
        self.wake_r.set()

    def _finish_restore(self, rj: RestoreJob) -> None:
        """The read finished (or failed): insert the restored prefix, give back what the tree did not take, release the hold."""
        import torch

        from flliper.srt.mem_cache.base_prefix_cache import InsertParams
        from flliper.srt.mem_cache.unified_radix_cache import bigram_anchor_key

        tree = self.tree
        alloc = tree.token_to_kv_pool_allocator
        inserted = False
        if rj.gen != self.gen:
            # the tree was reset while the rows were read: its rows / state id went back with the pools' clear, its locks died with the tree
            self._inc("restore_void")
            rj.lock = rj.prefix_vals = None
            self.restores.pop(rj.rid, None)
            self.inflight.pop((rj.fh, rj.tail), None)
            self._release_hold(rj.rid)
            for lk in self.waiters.pop((rj.fh, rj.tail), []):
                self._plan_restore(lk)
            return
        try:
            if not rj.ok and not rj.let_go:                             # (said and counted also when nobody waits for it any more: else a disk that is ill looks well)
                raise RuntimeError(rj.why or "read failed")
            unwanted = rj.let_go or self._unwanted(rj)
            if unwanted:
                raise _LetGo(unwanted)
            if rj.takes != self.store.takes:
                raise RuntimeError("files that are wrong were taken off the disk while it was read")
            key = bigram_anchor_key(rj.tokens, rj.d, rj.extra_key, is_bigram=bool(getattr(tree, "is_eagle", False)),
                                    exact=bool(getattr(tree, "bigram_anchor_exact", False)), page_size=1)
            parts = [x.reshape(-1).to(torch.int64) for x in list(rj.prefix_vals or []) + ([rj.slots] if rj.slots is not None else [])]
            value = torch.cat(parts) if len(parts) > 1 else (parts[0] if parts else None)
            if value is None or len(key) != rj.d or int(value.shape[0]) != rj.d:
                raise RuntimeError(f"key {len(key)} / value {None if value is None else int(value.shape[0])} for depth {rj.d}")
            tree._pdflip_cap_tail = None
            # nemochonk-1222 (the K/V rows owned twice in every operation since 7eb1a1e675): ``value`` starts with the card's OWN rows of
            # the path (``prefix_vals``, rj.m of them), and _insert_helper frees value[prev_prefix_len:] of every node the tree holds
            # already -- without prev_prefix_len it returned the tree's own m rows to the free list while the tree kept them (9daa13d28b
            # "RESTORE ... rows=0 (card had 52709, dup 0)" -> PDFLIP-POOL-LEAK overshoot_pages=+52709 with
            # census=enumerated = the sum: no id twice in the lists, 52709 ids in the tree AND free). With m the insert frees exactly the
            # restored rows the tree gained meanwhile (rj.slots[:dup]), once -- l15_p_adopt's way ("the tree freed its own duplicate KV
            # rows itself"); the second free of those rows that stood below is gone.
            res = tree.insert(InsertParams(key=key, value=value, mamba_value=rj.sid, mamba_state_len=rj.d, mamba_state_rid=f"l3d:{rj.rid}",
                                           prev_prefix_len=int(rj.m)))
            inserted = True
            cap = getattr(tree, "_pdflip_cap_after_insert", None)
            if callable(cap):
                # like every insert site: the per-path cap runs on the node this insert anchored (the restored state is its tail, kept); a
                # chunk insert's call (not a round's end), the request's prompt for the backup gap
                cap(prompt_len=len(rj.tokens), rid=f"l3d:{rj.rid}")
            dup = max(0, min(int(res.prefix_len), rj.d) - rj.m)   # the restored rows the tree held already: the insert freed them
            if rj.sid is not None and getattr(res, "mamba_exist", False):
                self.mcomp._free_mamba_value(rj.sid)
                self._inc("restore_state_existed")
            node_path = _inserted_path(tree, key)
            if node_path:
                last = node_path[-1]
                rj.hold_lock = (last, tree.inc_lock_ref(last))
                rj.hold_t = time.monotonic()
                self.hold_locks.append(rj)
            rows = max(0, rj.d - rj.m - dup)
            try:
                seated = getattr(rj.req, "req_pool_idx", None) is not None       # (it is computed, and this was read to its end for somebody else who waits for it)
                rj.req._l3d_restored = 0 if seated else int(rows)
                if rj.hold_lock is not None and not seated:
                    rj.req._l3d_depth = int(rj.d)       # nemochonk-1222: what formhp_chunk_fit.uncached_rows counts as cached, as long as this lock holds it
            except Exception:  # noqa: BLE001
                pass
            self._inc("restores_done")
            self._inc("restored_tokens", rj.d)
            self._inc("restored_rows", rows)
            self._inc("bytes_read", rj.bytes)
            ms = (time.monotonic() - rj.t0) * 1e3
            self._obs("restore_ms", ms)
            t_h = self.held_since.get(rj.rid)
            hold = (time.monotonic() - t_h) * 1e3 if t_h is not None else -1.0
            if hold >= 0:
                self._obs("restore_hold_ms", hold)
            tm = getattr(rj, "tm", None) or {}
            links = " ".join(f"{k}={tm[k]:.0f}" for k in ("events", "slots", "pages", "read_wait", "h2d", "state_io", "state_wait",
                                                          "state_check", "scatter", "ssm", "conv") if k in tm)
            rate = rj.bytes / _MIB / max(rj.read_ms / 1e3, 1e-6)
            logger.info("%s RESTORE rid=%s depth=%d rows=%d (card had %d, dup %d) state_at=%d read=%.1f MiB in %.0f ms (%.0f MiB/s, %d readers: "
                        "read + check + copy per page) total %.0f ms hold=%.0f ms | ms per link: %s", MARK, rj.rid, rj.d, rows, rj.m, dup, rj.d,
                        rj.bytes / _MIB, rj.read_ms, rate, self.read_threads, ms, hold, links)
        except Exception as exc:  # noqa: BLE001 -- a failed restore is a normal prefill
            if isinstance(exc, _LetGo):
                self._inc("restore_let_go")
                logger.info("%s RESTORE LET GO rid=%s depth=%d, %.0f ms after it was planned, %.1f MiB had come: %s", MARK, rj.rid, rj.d or 0, (time.monotonic() - rj.t0) * 1e3, rj.bytes / _MIB, exc)
            else:
                self._inc("restore_failed")
            if not isinstance(exc, _LetGo) and self._count("restore_failed") <= 8:
                logger.warning("%s RESTORE FAILED rid=%s depth=%d (%s: %s) -- the request prefills as before", MARK, rj.rid, rj.d or 0,
                               type(exc).__name__, exc)
            if not inserted and not rj.open:                 # (open: a copy may still come to these rows, :meth:`_through`)
                if rj.slots is not None:
                    try:
                        alloc.free(rj.slots.reshape(-1))
                    except Exception:  # noqa: BLE001
                        pass
                if rj.sid is not None and self.mcomp is not None:
                    try:
                        self.mcomp._free_mamba_value(rj.sid)
                    except Exception:  # noqa: BLE001
                        pass
        finally:
            self._unlock(rj.lock)
            rj.lock = None
            rj.prefix_vals = None
            self.restores.pop(rj.rid, None)
            self.inflight.pop((rj.fh, rj.tail), None)
            self._release_hold(rj.rid)
            for lk in self.waiters.pop((rj.fh, rj.tail), []):
                lk.spent += time.monotonic() - max(rj.t0, lk.t0)
                self._plan_restore(lk)      # the waiters re-plan: the card holds the prefix now (not needed) or the read failed (try again)

    def _unlock(self, lock) -> None:
        if lock is None:
            return
        from flliper.srt.mem_cache.base_prefix_cache import DecLockRefParams

        node, res = lock
        try:
            self.tree.dec_lock_ref(node, DecLockRefParams(skip_lock_node_ids=dict(getattr(res, "skip_lock_node_ids", {}) or {})))
        except Exception:  # noqa: BLE001
            self._inc("unlock_error")

    def _drop_hold_locks(self) -> None:
        """A restored node stays locked until its request was admitted (it holds its own lock then), ended, or HOLD_LOCK_MAX_S passed."""
        keep = []
        now = time.monotonic()
        for rj in self.hold_locks:
            req = rj.req
            if rj.gen != self.gen:
                rj.hold_lock = None             # died with the tree
                self._forget_depth(req)
                continue
            if getattr(req, "req_pool_idx", None) is None and rj.rid not in self.left and not _req_gone(req) and now - (rj.hold_t or now) < HOLD_LOCK_MAX_S:
                keep.append(rj)
                continue
            self._unlock(rj.hold_lock)
            rj.hold_lock = None
            self._forget_depth(req)
        self.hold_locks = keep

    @staticmethod
    def _forget_depth(req) -> None:
        """Seated (its own match says it now), ended, or no longer held: the restored depth is no forecast any more."""
        try:
            req._l3d_depth = 0
        except Exception:  # noqa: BLE001
            pass

    # ------------------------------------------------------------------------------------------------------------- restore (read thread)
    def _io_pool(self):
        if self._pool is None:
            import concurrent.futures

            self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix="l3d-io")
        return self._pool

    def _restore(self, rj: RestoreJob) -> None:
        """Pages [m, floor_P(d)) + the state file -> the host copy's rows, index / conv rows H2D, the SSM into the state id, the ring blocks
        of the rows dropped; returns when every write is complete (the scheduler inserts right after).

        Basalt reads a conversation back with read_parts (basalt-v010 src/core/conversation_store_format.cpp:528-584): 8 readers
        (kReaders, conversation_store_format.hpp:26), each its own aligned buffer, the files opened unbuffered (hpp:97-102), work stealing
        over the pieces, and per piece read -> check -> copy to the destination in the same thread. The same here: one GIL-free call per
        batch (l3d_restore_pages_mt) reads every page file O_DIRECT, checks header + crc32c and copies its rows into the host copy (the
        K/V's home: the card streams from it) and its index rows into a mapped staging -- on the I/O helper, while the read thread moves
        the previous batch's index rows to the card (two stagings). The state file is read beside the first batch. Every link is timed:
        rj.tm (ms) -- events, slots, pages (the fused read + check + copy), read_wait (what the read thread waited for it), h2d (index rows
        + ring invalidation), state_io, state_wait, state_check, scatter (the state's tail rows), ssm, conv."""
        g, st, nat = self.geo, self.store, self.nat
        P = g.P
        stream = self.streams[1]
        tm = rj.tm = collections.Counter()
        t0 = time.monotonic()

        def lap(key, t):
            tm[key] += (time.monotonic() - t) * 1e3
            return time.monotonic()

        t = self._wait_t(rj.events, "l3d.restore.wait", tm)
        m, d = rj.m, rj.d
        n_new = d - m
        with self._step(rj.gen, "restore.slots"):
            slots_np = self._slots_to_host(self.r, [rj.slots], n_new, stream, "l3d.restore.slots") if n_new > 0 else None
            sid = self._sid_ints([rj.sid], stream)[0] if rj.sid is not None else -1
        t = lap("slots", t)
        full_end = (d // P) * P
        p0, p1 = m // P, full_end // P
        now = int(time.time())
        with st.lock:                                        # (before it is read: what is being read is not the oldest)
            used = st.anchors(rj.hexes[:p1], rj.tokens, rj.extra_key, d)
            st.used([key64(h) for h in rj.hexes[:p1]], used, now)
        nb = int(rj.sbytes)
        if nb > len(self.r.state[0]):
            raise RuntimeError(f"state file of {nb} B beyond the buffer")
        pool = self._io_pool()

        def read_state():
            t1 = time.monotonic()
            stv, _dr = nat.read_files([st.state_path(rj.fh, rj.tail, rj.sk16)], [self.r.state[1]], [nb], 1, touch=False)
            return stv, (time.monotonic() - t1) * 1e3

        f_state = pool.submit(read_state)
        batches = [(a, min(p1, a + self.batch_pages)) for a in range(p0, p1, self.batch_pages)]
        stages = (self.r.idx, self.r.idx2 if self.r.idx2 is not None else self.r.idx)
        slots_addr = int(slots_np.ctypes.data) if slots_np is not None else 0

        def run_batch(k):
            """The I/O helper: batch k's pages read, checked and copied (rows into the host copy, index rows into stage k % 2) -- inside
            a step: a reset of the tree waits for it, and a batch of an old generation never writes a row the reset gave away."""
            a, b = batches[k]
            first = [max(m, i * P) for i in range(a, b)]
            row_from = [f - i * P for f, i in zip(first, range(a, b))]
            row_n = [(i + 1) * P - f for f, i in zip(first, range(a, b))]
            at0 = first[0] - m
            slot_at, acc = [], 0
            for n_i in row_n:
                slot_at.append(acc)
                acc += n_i
            stage = stages[k % 2]
            t1 = time.monotonic()
            with self._step(rj.gen, "restore.pages"):
                rc, stv = nat.restore_pages([st.page_path(rj.hexes[i]) for i in range(a, b)], g.page_file,
                                            b"".join(bytes.fromhex(rj.hexes[i]) for i in range(a, b)), P, g.L, g.row_kv, g.row_idx,
                                            g.page_payload, PAGE_HDR, row_from, row_n, slot_at, slots_addr + 8 * at0, self.kbase, self.vbase,
                                            int(stage[0].data_ptr()), acc, self.read_threads)
            return rc, stv, acc, at0, stage, (time.monotonic() - t1) * 1e3

        double = self.r.idx2 is not None
        fut = pool.submit(run_batch, 0) if batches else None
        done = 0
        try:
            for k, (a, b) in enumerate(batches):
                self._go_on(rj)
                t = time.monotonic()
                rc, stv, nrows, at0, stage, io_ms = fut.result()
                tm["pages"] += io_ms
                t = lap("read_wait", t)
                fut = None
                if rc != b - a:
                    bad = sorted(set(x for x in stv if x not in (0, 7)))
                    if rc == -2:
                        raise RuntimeError("a page's row range or row id out of bounds")
                    for hx in [rj.hexes[a + i] for i, x in enumerate(stv) if x in (2, 5, 6)]:
                        self._put_aside(st.page_path(hx), g.page_file, lambda at, hx=hx: nat.check_pages([at], bytes.fromhex(hx), P, g.L, g.row_kv, g.row_idx, g.page_payload, PAGE_HDR)[0] == 0)
                    if 5 in bad:
                        raise RuntimeError("page header does not match its key (another page under the same 64-bit name, or another geometry)")
                    if 6 in bad:
                        raise RuntimeError("page crc32c mismatch")
                    raise RuntimeError(f"page read status {bad}")
                if at0 != done:
                    raise RuntimeError(f"batch {k} begins at row {at0}, {done} rows were written")
                if double and k + 1 < len(batches):
                    fut = pool.submit(run_batch, k + 1)     # the next batch's pages into the other staging while these index rows move
                with self._step(rj.gen, "restore.idx"):
                    self._h2d_idx(stage, nrows, slots_np[done: done + nrows], stream, tm)
                done += nrows
                rj.bytes += (b - a) * g.page_file
                if fut is None and k + 1 < len(batches):
                    fut = pool.submit(run_batch, k + 1)
        except BaseException:
            try:
                f_state.result()          # the state file's read too: never left running into the buffer the next restore takes
            except Exception:  # noqa: BLE001
                pass
            raise
        finally:
            if fut is not None:
                try:
                    bad = sorted(set(fut.result()[1]) - {0, 7})          # never leave a batch writing into a staging the next restore takes
                    if bad:
                        self._inc("read_error")                          # (nobody asks for these pages any more, but the disk did not give them)
                        logger.warning("%s READ ERROR rid=%s: page read status %s in the batch behind the last one", MARK, rj.rid, bad)
                except Exception:  # noqa: BLE001
                    pass
        # the state file: tail rows, SSM, conv
        t = self.t_step = time.monotonic()
        stv, io_ms = f_state.result()
        tm["state_io"] += io_ms
        t = lap("state_wait", t)
        base = self.r.state[1]

        def damaged(at: int) -> str:
            if nb < STATE_HDR:                                         # (it ended early: there is no header to look at)
                return "state header does not match the lookup"
            f = struct.unpack(STATE_FMT, ctypes.string_at(at, struct.calcsize(STATE_FMT)))
            magic, _ver, sP, sL, srkv, sridx, sd, stail, sml, sssm, nconv = f[:11]
            sfh, ssk, crc, body_len = f[15], f[16], f[17], f[18]
            geo_now = (g.P, g.L, g.row_kv, g.row_idx, g.m_layers, g.ssm_slot_bytes, len(g.conv))
            if magic != STATE_MAGIC or (sP, sL, srkv, sridx, sml, sssm, nconv) != geo_now or sd != d or stail != rj.tail \
                    or sfh.hex() != rj.fh or ssk.hex()[:16] != rj.sk16 or STATE_HDR + body_len > nb:
                return "state header does not match the lookup"
            return "" if nat.crc32c(at + STATE_HDR, body_len) == crc else "state crc32c mismatch"

        why = f"state read status {stv[0]}" if stv[0] != 0 else damaged(base)
        if why:
            if stv[0] in (0, 2):
                self._put_aside(st.state_path(rj.fh, rj.tail, rj.sk16), nb, lambda at: not damaged(at))
            raise RuntimeError(why)
        body = base + STATE_HDR
        t = lap("state_check", t)
        off = _align(8 * rj.tail, 64)
        if rj.tail:
            lo = max(m, full_end)
            if d > lo:
                with self._step(rj.gen, "restore.tail"):
                    self._scatter(nat.ptrs([body + off]), rj.tail, lo - full_end, d - lo, slots_np, done, stream, tm)
                done += d - lo
            off += g.tail_bytes(rj.tail)
        if done != n_new:
            raise RuntimeError(f"{done} rows written for {n_new}")
        t = time.monotonic()
        if g.ssm_bytes and sid >= 0:
            with self._step(rj.gen, "restore.ssm"):
                self._ssm_in(sid, body + off, stream)
            off += g.ssm_bytes
        t = lap("ssm", t)
        if g.conv_bytes and sid >= 0:
            cpu_c, dev_c = self.r.conv
            ctypes.memmove(int(cpu_c.data_ptr()), body + off, g.conv_bytes)
            with self._step(rj.gen, "restore.conv"):
                with self._gate("l3d.restore.conv"), self._stream_ctx(stream):
                    o = 0
                    for c, (_shape, _dt, nbr) in zip(self.mamba.mamba_cache.conv, g.conv):
                        n = g.m_layers * nbr
                        _kcopy(c[:, sid], dev_c[o:o + n].view(c.dtype).view(c[:, sid].shape))
                        o += n
                    evs = self._record(stream)
                self._wait(evs, "l3d.restore.conv")     # inside the step: no write of this id is in flight when a reset gives it away
        lap("conv", t)
        rj.bytes += nb
        rj.read_ms = (time.monotonic() - t0) * 1e3
        # the files' times (what a restart's census reads) are renewed by the write thread, off the restore's path
        self.touch_q.append((rj.hexes[:p1], used, now))
        self.wake_w.set()

    def _put_aside(self, path: str, size: int, right) -> None:
        """The read thread found ``path`` damaged: it is not ``size`` bytes long, or its header or its checksum does not fit them. It is read once more, the ordinary way, and ``right`` (its address -> bool) looks again, for a wrong
        transfer is no wrong file. Is it still damaged, it leaves the index and its place (:meth:`Store.put_aside`): the request computes the page and writes it again. Whoever else has planned to read it finds it damaged, too, or not
        there, and computes as well. A read that failed (no such file, bytes that did not come, an error of the disk) never comes here: that file stays. Never raises."""
        name, what = os.path.basename(path), "right when it was read again: it stays"
        try:
            with open(path, "rb", opener=_quietly) as f:
                now = f.read(size + 1)
            if len(now) != size or not right(ctypes.cast(ctypes.c_char_p(now), ctypes.c_void_p).value):
                what = self.store.put_aside(name, size)
                self._inc("damaged_files")
        except FileNotFoundError:
            what = "it was gone already"
        except Exception as exc:  # noqa: BLE001 -- the restore has failed anyway; the request computes its prompt
            what = f"it stays ({type(exc).__name__}: {exc})"
        logger.error("%s DAMAGED FILE %s: its length, its header or its checksum is not what was written -- %s", MARK, name, what)

    def _wait_t(self, events, what, tm):
        t = time.monotonic()
        self._wait(events, what)
        tm["events"] += (time.monotonic() - t) * 1e3
        return time.monotonic()

    def _ssm_in(self, sid: int, src: int, stream) -> None:
        g, lib = self.geo, self.nat.lib()
        if self._cpu_ok(sid):
            # G2: a fresh id L3D allocated -- nobody else knows it until the insert, which waits for this copy
            at, step, sb = _layer_span(sid)
            lib.l3d_copy_strided(ctypes.c_void_p(at), step, ctypes.c_void_p(src), sb, sb, g.m_layers)
            self._inc("ssm_cpu_in")
            return
        cpu_s, dev_s = self.r.ssm_pair(g)
        ctypes.memmove(int(cpu_s.data_ptr()), src, g.ssm_bytes)
        t = self.mamba.mamba_cache.temporal
        with self._gate("l3d.restore.ssm"), self._stream_ctx(stream):
            _kcopy(t[:, sid], dev_s[: g.ssm_bytes].view(t.dtype).view(t[:, sid].shape))
            evs = self._record(stream)
        self._wait(evs, "l3d.restore.ssm")
        self._inc("ssm_dev_in")

    def _scatter(self, pages_ptr, P_run: int, g0: int, nrows: int, slots_np, at: int, stream, tm=None) -> None:
        """Rows [g0, g0 + nrows) of a page run into the host copy at ``slots_np[at : at + nrows]``; their index rows H2D; their ring
        blocks dropped (``invalidate_layer_rows``: the arena may hold the rows' previous owner)."""
        import numpy as np

        g, nat = self.geo, self.nat
        t0 = time.monotonic()
        sel = np.ascontiguousarray(slots_np[at: at + nrows], dtype=np.int64)
        cpu_idx, _dev_idx = self.r.idx
        rc = nat.lib().l3d_scatter_rows_mt(g.L, P_run, pages_ptr, g0, nrows, sel.ctypes.data_as(nat.I64P), self.kbase, self.vbase, g.row_kv,
                                           ctypes.c_void_p(int(cpu_idx.data_ptr())), g.row_idx, self.copy_threads)
        if rc < 0:
            raise RuntimeError("scatter: a row id below 0")
        if tm is not None:
            tm["scatter"] += (time.monotonic() - t0) * 1e3
        self._h2d_idx(self.r.idx, nrows, sel, stream, tm)

    def _warm_idx_kernel(self) -> None:
        """The one-launch index copy compiled before the first restore needs it (Triton compiles at the first call, ~1 s on the restore's
        path otherwise) -- compiled with the very argument layout of a batch (the ids at the staging's fixed place), nothing launched."""
        k = self._idx_kernel
        if k is None:
            return
        try:
            import numpy as np

            ids64, _ids32 = self.r.batch_ids(np.zeros(1, dtype=np.int64), 1)
            with self._gate("l3d.warm"):
                k.warmup(self.r.idx[1], self._ptab[1], ids64, 1, ROW=self.geo.row_idx, BLOCK=self._idx_block(), grid=(1, self.geo.L))
            self._inc("idx_kernel_warm")
        except Exception as exc:  # noqa: BLE001 -- it compiles at its first use then
            logger.info("%s the one-launch index copy compiles at its first use (%s: %s)", MARK, type(exc).__name__, exc)

    def _idx_block(self) -> int:
        b = 1
        while b < self.geo.row_idx:
            b *= 2
        return b

    def _h2d_idx(self, stage, nrows: int, sel, stream, tm=None) -> None:
        """Rows ``sel`` (numpy int64, a batch's row ids): their index rows from the mapped staging ``stage`` (layer-major [L][nrows]) into
        the card's index buffers, their ring blocks dropped (``invalidate_layer_rows``: the arena may hold the rows' previous owner)."""
        g = self.geo
        t1 = time.monotonic()
        _cpu, dev_idx = stage
        ids64, ids32 = self.r.batch_ids(sel, nrows)
        inv_all = getattr(self.full, "invalidate_layers_rows", None)
        k = self._idx_kernel
        with self._gate("l3d.restore.idx"), self._stream_ctx(stream):
            if g.row_idx and k is not None and nrows > 0:
                # ONE launch for every layer (Basalt copies a position's cells of all layers in one go: its cells lie side by side;
                # ours are one buffer per layer, rows scattered -- the layers by a pointer table, read per batch: never a stale address)
                tab_np, tab_dev = self._ptab
                for l, b in enumerate(self.idx_bufs):
                    tab_np[l] = int(b.data_ptr())
                k[(nrows, g.L)](dev_idx, tab_dev, ids64, nrows, ROW=g.row_idx, BLOCK=self._idx_block())
                self._inc("idx_one_launch")
            elif g.row_idx:
                srcs = dev_idx[:g.L * nrows * g.row_idx].view(g.L, nrows, g.row_idx).unbind(0)
                for l in range(g.L):
                    self._idx2d[l].index_copy_(0, ids64, srcs[l])
            if inv_all is not None:     # the rows converted and the stream looked up once, every layer's native call with the GIL held
                inv_all(range(g.L), ids32)
            else:
                for l in range(g.L):
                    self.full.invalidate_layer_rows(l, ids32)
            evs = self._record(stream)
        self._wait(evs, "l3d.restore.idx")    # the staging and the ids are reused by the next batch
        if tm is not None:
            tm["h2d"] += (time.monotonic() - t1) * 1e3

    # ------------------------------------------------------------------------------------------------------------- threads
    def _thread_init(self) -> None:
        if self._on_card():
            import torch

            torch.cuda.set_device(self.dev)

    def _write_loop(self, ident: dict) -> None:
        try:
            self._thread_init()
            from flliper.srt.mem_cache.cpp_utils.native_hash import prewarm_native_hash

            prewarm_native_hash("formhp_l3d")          # (who asks first loads it or, where it is new, builds it: seconds, on a machine with other work half a minute, and a request would wait for that)
            verdict = self.store.open(ident)
            self.file_path = self.store.root           # (a folder of its own beside another model's)
            c = self.store.census
            logger.info("%s READY identity=%s dir=%s pages=%d states=%d bytes=%.2f GiB budget=%.0f GiB min_free=%.0f GiB census=%.0f ms "
                        "parts_removed=%d replaced=%s crc_hw=%d", MARK, verdict, self.file_path, c.get("pages", 0), c.get("states", 0),
                        self.store.bytes_used() / _GIB, self.store.budget / _GIB, self.store.min_free / _GIB, c.get("ms", 0.0),
                        c.get("parts_removed", 0), self.store.replaced or "-", int(self.nat.lib().l3d_crc_hw()))
            if not (c.get("pages") or c.get("states")):
                logger.warning("%s EMPTY dir=%s holds no conversation yet: this is a first start, or one that looks in the wrong folder (%s=%s)", MARK, self.file_path, ENV_DIR, os.environ.get(ENV_DIR, "") or "unset")
            if c.get("kept_pages") or c.get("kept_states"):
                logger.info("%s KEPT-FILES %d pages and %d states of these are the build's before (%s, %s): read as well; this build writes %s and %s, so that one does not take ours for its own", MARK,
                            c.get("kept_pages", 0), c.get("kept_states", 0), KEPT_PAGE_EXT, KEPT_STATE_EXT, PAGE_EXT, STATE_EXT)
            if c.get("old_bytes"):
                logger.info("%s OLD-FILES pages=%d states=%d %.2f GiB of these were written before a state had to lie under the text it has read: they are not read any more, count against the budget and go "
                            "first when the store needs room", MARK, c.get("old_pages", 0), c.get("old_states", 0), c["old_bytes"] / _GIB)
            if c.get("renewed"):
                logger.info("%s RENEWED %d page(s) are as young as the states behind them: a build before has gone on from those and left the pages the time they had", MARK, c["renewed"])
            if c.get("alone"):
                logger.info("%s ALONE %d page(s) of a time that no state has (a state went alone, or a start was ended while it wrote, renewed or evicted): they go with the next older conversation", MARK, c["alone"])
            if c.get("locked"):
                logger.info("%s LOCKED-FILES %d (%.2f GiB) were taken out of reading by a start whose lists were found damaged (FORMHP-POOL-REBUILD): they count against the budget and go first when the store needs room", MARK,
                            c["locked"], c.get("locked_bytes", 0) / _GIB)
            self.done_q.append(("ready",))
            self._evict(0)                               # (nothing goes at a start as long as everything fits)
        except Exception as exc:  # noqa: BLE001
            self.done_q.append(("failed", f"{type(exc).__name__}: {exc}"))
            logger.warning("%s OFF: the store did not open (%s: %s)", MARK, type(exc).__name__, exc)
            return
        while not self._l3wb_stop.is_set():
            self.wake_w.wait(timeout=1.0)
            self.wake_w.clear()
            while self.persist_q and not self._l3wb_stop.is_set():
                self._run_persist(self.persist_q.popleft())
            if self.cuts:
                self._say_cuts()
            self._run_touches()

    def _run_touches(self) -> None:
        """The recency of what a restore read (the files' times: the order a restart's census reads), off the restore's path. (A server that ends has something more urgent to do first: :meth:`l3_write_behind_pass`.)"""
        while self.touch_q and not self._l3wb_stop.is_set():
            self._run_touch(*self.touch_q.popleft())

    def _run_touch(self, hexes, anchors, now) -> None:
        try:
            self._renew_files(hexes, anchors, file_times(self.store.ends(len(hexes), anchors), self._times_there(hexes, anchors), now))
        except Exception:  # noqa: BLE001 -- the index carries the recency until the next touch
            self._inc("touch_error")

    def _run_persist(self, job: PersistJob) -> None:
        self.in_hand = job, time.monotonic()
        try:
            self._persist(job)
            self._inc("persist_done")
        except _Void:
            self._inc("persist_void")       # the tree was reset under it: what was gathered before is written, the rest is gone with the tree
        except Exception as exc:  # noqa: BLE001
            self._inc("persist_failed")
            if self._count("persist_failed") <= 8:
                logger.warning("%s PERSIST FAILED rid=%s (%s: %s)", MARK, job.rid, type(exc).__name__, exc)
        finally:
            self.in_hand = None
            self._post_gathered(job)

    def _lookup_loop(self) -> None:
        self._thread_init()
        while True:
            self.wake_l.wait(timeout=1.0)
            self.wake_l.clear()
            while self.lookup_q:
                self._run_lookup(self.lookup_q.popleft())

    def _run_lookup(self, lk: Lookup) -> None:
        try:
            st = self.store
            wait_s = max(0.0, _env_f(ENV_READY_WAIT_S, 30.0) - (time.monotonic() - lk.t0))
            if st is None or not st.ready.wait(timeout=wait_s):
                lk.answer = None
                self._inc("lookup_not_ready")
            else:
                self._lookup_core(lk, blocking=True)
                if lk.answer is not None:
                    self._inc("lookup_hits")
            self._obs("lookup_ms", (time.monotonic() - lk.t0) * 1e3)
            lk.spent = time.monotonic() - lk.t0
        except Exception as exc:  # noqa: BLE001
            lk.answer = None
            self._inc("lookup_error")
            if self._count("lookup_error") <= 3:
                logger.warning("%s lookup raised (%s: %s)", MARK, type(exc).__name__, exc)
        self.done_q.append(lk)

    def _read_loop(self) -> None:
        self._thread_init()
        self._warm_idx_kernel()
        while True:
            self.wake_r.wait(timeout=1.0)
            self.wake_r.clear()
            while self.restore_q:
                self._run_restore(self.restore_q.popleft())

    def _run_restore(self, rj: RestoreJob) -> None:
        try:
            self._go_on(rj)
            self._restore(rj)
            rj.ok = True
        except _LetGo as exc:
            rj.ok, rj.let_go = False, str(exc)
        except _Void:                                        # (raised where a step would begin: every one before it has waited for its copies, and the rows went back with the tree)
            rj.ok, rj.why = False, "the tree was reset"
        except Exception as exc:  # noqa: BLE001
            rj.ok, rj.why, rj.open = False, f"{type(exc).__name__}: {exc}", getattr(exc, "_l3d_open", False)
        self.t_step = None
        self.done_q.append(rj)

    # ------------------------------------------------------------------------------------------------------------- S104 drain
    def ending(self, sched) -> None:
        """The scheduler's thread, at the orderly end of the server, in front of the last writes: what is still to be handed to the write thread."""

    @property
    def _ending(self) -> bool:
        return self.ends or self._l3wb_stop.is_set()

    def l3_ends(self, seconds: float) -> None:
        """The write thread is through, and the last writes begin. What does not fit may still have room made for it, in all stores of the pot, by the same rules as ever, if that is done in ``seconds``: then whoever makes it leaves off
        between two files (formhp_l3d_pot.Stop)."""
        self.ends = True
        if self.pot is not None and seconds > 0:
            self._l3wb_stop.clear()
            over = threading.Timer(seconds, self._l3wb_stop.set)
            over.daemon = True
            over.start()

    def l3_write_behind_pass(self, budget_bytes=None, quiet=None, cont: bool = False, slice_s: Optional[float] = None) -> dict:
        """The server ends (``l3_final_drain``) and the write thread is stopped: what it has not come to is done here, within the slice. The turn that ended last goes first, and what is not on the disk yet in front of the times of what
        is there: where the seconds do not suffice, the oldest is what is missing. (Any order will do for the files: a turn writes whatever is not there of its whole path.)"""
        t_end = time.monotonic() + float(slice_s or 0.5)
        written = nbytes = 0
        while (self.persist_q or self.touch_q) and time.monotonic() < t_end:
            if self.persist_q:
                job = self.persist_q.pop()
                self._run_persist(job)
                written += job.pages_written + job.states_written
                nbytes += job.bytes
            else:
                self._run_touch(*self.touch_q.pop())
        if self.cuts and not self.persist_q:
            self._say_cuts()
        left = len(self.persist_q) + len(self.touch_q)
        return {"written": written, "bytes": nbytes, "pending": left, "sliced": left > 0}

    def still_open(self) -> str:
        """(For the line of an end whose seconds were over.)"""
        return f"{len(self.persist_q)} turn(s) and the times of {len(self.touch_q)} read conversation(s)"

    # ------------------------------------------------------------------------------------------------------------- the minute line
    def _min_line(self, now: float) -> None:
        with self._slock:
            s, h = self.stats, self.hist
            self.stats, self.hist = collections.Counter(), collections.defaultdict(list)

        def p(name, q):
            v = sorted(h.get(name) or [])
            return v[min(len(v) - 1, int(q * (len(v) - 1)))] if v else 0.0

        def mx(name):
            v = h.get(name) or []
            return max(v) if v else 0.0

        st = self.store
        used = st.bytes_used() / _GIB if st is not None and st.ready.is_set() else 0.0
        errors = sum(v for k, v in s.items() if k.endswith("error") or k in ("persist_failed", "persist_unwritten", "restore_failed", "persist_path_miss"))
        logger.info("%s MIN state=%s window=%.0fs | persist queued=%d (end/chunk/turn %d/%d/%d) done=%d failed=%d unwritten since the start=%d pages=%d states=%d "
                    "written=%.1f MiB persist_ms "
                    "p50/p90=%.0f/%.0f lock_ms p50/p90=%.0f/%.0f | card_covers=%d lookups=%d (miss at arrival %d, deferred %d, reader stands %d) hits=%d "
                    "lookup_ms p50/p90=%.1f/%.1f restores planned=%d done=%d "
                    "failed=%d let_go=%d waits=%d not_needed=%d no_rows=%d no_state_id=%d tokens=%d rows=%d read=%.1f MiB restore_ms p50/p90=%.0f/%.0f "
                    "hold_ms p50/p90/max=%.0f/%.0f/%.0f expired=%d restore_hold_ms n/p50/max=%d/%.0f/%.0f | store=%.2f GiB evicted=%d files | "
                    "sched_ms=%.2f ssm cpu/dev out=%d/%d in=%d/%d errors=%d images persist/lookup/refused=%d/%d/%d", MARK, self.state, now - self.t_min, s["persist_queued"],
                    s["persist_end"], s["persist_chunk"], s["persist_turn"], s["persist_done"], s["persist_failed"], self.unwritten,
                    s["pages_written"], s["states_written"], s["bytes_written"] / _MIB, p("persist_ms", .5), p("persist_ms", .9),
                    p("lock_ms", .5), p("lock_ms", .9), s["arrival_card_covers"], s["lookups"], s["lookup_miss_now"], s["lookup_deferred"], s["arrival_reader_stands"],
                    s["lookup_hits"], p("lookup_ms", .5), p("lookup_ms", .9),
                    s["restores_planned"], s["restores_done"], s["restore_failed"], s["restore_let_go"], s["restore_waits"], s["restore_not_needed"],
                    s["restore_no_rows"], s["restore_no_state_id"], s["restored_tokens"], s["restored_rows"], s["bytes_read"] / _MIB,
                    p("restore_ms", .5), p("restore_ms", .9), p("hold_ms", .5), p("hold_ms", .9), mx("hold_ms"), s["hold_expired"],
                    len(h.get("restore_hold_ms") or []), p("restore_hold_ms", .5), mx("restore_hold_ms"), used,
                    s["evicted_files"], self.sched_ns / 1e6, s["ssm_cpu_out"], s["ssm_dev_out"], s["ssm_cpu_in"], s["ssm_dev_in"], errors,
                    s["images_persist"], s["images_lookup"], s["images_refused"])
        self.sched_ns = 0
        self.t_min = now


class _LetGo(RuntimeError):
    """Nobody waits for this restore any more. No copy of it is on its way: its rows go back as those of any other that has ended."""


class _Void(RuntimeError):
    """The tree was reset since the job began: its rows / state ids / locks are no longer the job's."""


class _IoGate:
    """The steps on the card's stores SHARE it (the readers' batch, the read thread's index rows, the write thread's gathers run side by
    side); a reset of the tree takes it ALONE: it waits for the steps in flight and holds new ones back (a reset waiting keeps new steps
    out, so it is never starved)."""

    def __init__(self):
        self._c = threading.Condition(threading.Lock())
        self._n = 0
        self._excl = False

    def acquire_shared(self) -> None:
        with self._c:
            while self._excl:
                self._c.wait()
            self._n += 1

    def release_shared(self) -> None:
        with self._c:
            self._n -= 1
            if self._n == 0:
                self._c.notify_all()

    def __enter__(self):
        with self._c:
            while self._excl:
                self._c.wait()
            self._excl = True
            while self._n:
                self._c.wait()
        return self

    def __exit__(self, *exc):
        with self._c:
            self._excl = False
            self._c.notify_all()
        return False


class _Step:
    def __init__(self, l3d, gen: int, what: str):
        self.l3d, self.gen, self.what = l3d, gen, what

    def __enter__(self):
        self.l3d._io.acquire_shared()
        if self.gen != self.l3d.gen:
            self.l3d._io.release_shared()
            raise _Void(f"{self.what}: the tree was reset (generation {self.gen} -> {self.l3d.gen})")
        return self

    def __exit__(self, kind, exc, _tb):
        try:
            if exc is not None:
                self.l3d._through(exc, self.what)
        finally:
            self.l3d._io.release_shared()
        return False


def _match_units(tree, req, input_len: int) -> int:
    """The deepest node (in key units = K/V rows) the request's own match can reach: the scheduler's raw-token limit
    (``Req._compute_max_prefix_len``: N-1, or N under the hand-back claim of exact bigram keys), one unit less under bigram keys."""
    try:
        raw = int(req._compute_max_prefix_len(int(input_len)))
    except Exception:  # noqa: BLE001 -- the upstream rule
        raw = int(input_len) - 1
    return max(0, raw - 1) if getattr(tree, "is_eagle", False) else max(0, raw)


def _kcopy(dst, src) -> None:
    """``dst <- src`` as a KERNEL when either side is mapped pinned host memory seen as a CUDA tensor: a contiguous ``copy_`` becomes
    ``cudaMemcpyAsync(DeviceToDevice)``, whose kind would not match a host address; ``mul(.., 1)`` is an elementwise kernel that reads /
    writes the mapped pages through their device pointer (bit-exact for integers, finite floats and signed zeros). On the CPU: copy_."""
    import torch

    if getattr(dst, "is_cuda", False):
        torch.mul(src, 1, out=dst)
    else:
        dst.copy_(src)


def _quietly(path: str, flags: int) -> int:
    """(l3d.c, open_to_read.)"""
    try:
        return os.open(path, flags | os.O_NOATIME)
    except PermissionError:
        return os.open(path, flags)


def _on_rootfs(path: str) -> bool:
    """``path`` lies on the filesystem of ``/`` (inside a container: its writable layer, never the NVMe volume)."""
    return os.stat(path).st_dev == os.stat("/").st_dev


# --------------------------------------------------------------------------------------------------------------- tree helpers
def _req_gone(req) -> bool:
    fin = getattr(req, "finished", None)
    try:
        if callable(fin) and fin():
            return True
    except Exception:  # noqa: BLE001
        return False
    return bool(getattr(req, "to_finish", None))


def _inserted_path(tree, key) -> List[Any]:
    """The nodes of a key that was JUST inserted (scheduler thread, no interleaving): descend by the child key, advance by the node's
    length -- the insert split every node the key needed. Root excluded, root first. [] when the path is not whole."""
    node, pos, total = tree.root_node, 0, len(key)
    out = []
    while pos < total:
        child = node.children.get(key.child_key_at(pos, 1))
        if child is None or child.key is None or pos + len(child.key) > total:
            return []
        out.append(child)
        pos += len(child.key)
        node = child
    return out


def _device_walk(tree, key, with_state: bool) -> Tuple[int, int, List[Tuple[Any, int]]]:
    """The card's part of ``key`` without touching the tree (no split, no LRU): (K/V depth, deepest state depth on it, the path as
    [(node, units taken)])."""
    from flliper.srt.mem_cache.unified_cache_components.tree_component import ComponentType

    node, pos, total = tree.root_node, 0, len(key)
    state = 0
    path: List[Tuple[Any, int]] = []
    while pos < total:
        child = node.children.get(key.child_key_at(pos, 1))
        if child is None or child.component_data[ComponentType.FULL].value is None:
            break
        n = child.key.match_at(key, pos, page_size=1)
        if n <= 0:
            break
        path.append((child, n))
        pos += n
        if n < len(child.key):
            break
        if with_state and child.component_data[ComponentType.MAMBA].value is not None:
            state = pos
        node = child
    if not with_state:
        state = pos
    return pos, state, path


# --------------------------------------------------------------------------------------------------------------- module API
_L3D: Optional[L3D] = None
_TRIED = [False]


def instance() -> Optional[L3D]:
    return _L3D


def service(sched) -> None:
    """Every scheduler pass of the Form B host (the caller checks ``_formhp_solo``); attaches once."""
    global _L3D
    if _L3D is None:
        if _TRIED[0]:
            return
        _TRIED[0] = True
        if not enabled() or int(getattr(sched, "tp_rank", 0) or 0) != 0:
            return
        inst = _tier(getattr(sched, "tree_cache", None))
        if inst.attach(sched):
            _L3D = inst
        return
    _L3D.service(sched)


def _tier(tree) -> L3D:
    """The one that fits what lies behind this tree."""
    if type(tree).__name__ == "StateRadixCache":              # (a model that keeps its conversations' state itself)
        from flliper.srt.models.deepseek_v41_disk import Disk

        return Disk()
    return L3D()


def ending(sched) -> None:
    """The orderly end of the server, on the scheduler's thread. Never raises: the end must come."""
    inst = _L3D
    if inst is not None:
        try:
            inst.ending(sched)
        except Exception as exc:  # noqa: BLE001
            logger.warning("%s the last answer's end is not kept on the disk (%s: %s)", MARK, type(exc).__name__, exc)


def on_finished(tree, req, radix_key) -> None:
    inst = _L3D
    if inst is not None and tree is inst.tree:
        inst.on_finished(tree, req, radix_key)


def on_unfinished(tree, req, radix_key) -> None:
    inst = _L3D
    if inst is not None and tree is inst.tree:
        inst.on_unfinished(tree, req, radix_key)


def on_turn_anchors(tree, req) -> None:
    inst = _L3D
    if inst is not None and tree is inst.tree:
        inst.on_turn_anchors(tree, req)


def on_arrival(req) -> None:
    inst = _L3D
    if inst is not None:
        inst.on_arrival(req)


def holds(req) -> bool:
    inst = _L3D
    return inst is not None and inst.holds(req)


def card_covers(req) -> int:
    """The depth ``req``'s prompt resumes from on the card now, 0 without the tier or on any doubt: the image stage asks it before it loads
    its tower (``vision_rank_runner.stage_skip_verdict``); the admission's own match has the last word (``skip_still_covered``)."""
    inst = _L3D
    if inst is None or inst.state != "ready":
        return 0
    try:
        return int(inst.card_covers(req))
    except Exception:  # noqa: BLE001 -- the stage then encodes, as before
        return 0


def hold_epoch() -> int:
    """Moves whenever a hold ends: the RUN's refusal memo (``formhp_room_gate.state_key``) re-evaluates the queue then."""
    inst = _L3D
    return int(inst.epoch) if inst is not None else 0


def on_their_way() -> int:
    """So many conversations are being read, or wait for it: their rows are out of the free lists and in no tree yet (``Scheduler.is_fully_idle``)."""
    inst = _L3D
    return 0 if inst is None else len(inst.restores)


def restored_tokens(req) -> int:
    return int(getattr(req, "_l3d_restored", 0) or 0)


def _reset_for_tests() -> None:
    global _L3D
    _L3D = None
    _TRIED[0] = False
    _tempo._reset_for_tests()
