# SPDX-License-Identifier: Apache-2.0
"""formhp_pdv100_adopt -- pd-v100 B2 v1 (21.12.2026): rank 0's side of the V100 prefill group -- divert a prompt to the group, take the
finished state back as a DEVICE PREFIX of the radix tree, re-queue the request.

F2 -- no
size limit. Main: K/V straight into the ONE host copy by slot (formhp_pdv100_kvshm; rank 0 hands out the slots BEFORE the job),
index rows + GDP states + anchors + hidden states as a package (formhp_pdv100_handoff), the re-entry as a prefix hit; MTP v1: rank 0
repeats the draft extend over the last W positions from the package's hidden states.

THE FLOW (``FLLIPER_PDV100_GROUP=<dir>``, the group's mailbox; empty = off):
  1. :func:`maybe_divert` (scheduler._add_request_to_queue, before the waiting queue): the group is alive (both stages' heartbeats fresh),
     D is decoding (``running_batch`` not empty), the request is a plain text prompt of N >= 2 tokens without a cached prefix (v1) ->
     N rows from the KV allocator (positions [0, N-1) + one the bigram tree drops), the job written (tokens, rows, the host copy's list),
     the request parked here. Otherwise the request goes on as before (D prefills it).
  2. The group computes [0, N-1): K / V into the host copy at the rows, its package per stage.
  3. :func:`poll` (each scheduler round): a parked request whose packages are complete -> :func:`import_state`: the index rows into the
     index pool by slot, the host copy's ring blocks of the rows invalidated (P wrote them WITHOUT the ring), the GDP states after N-1
     tokens into a free mamba slot (the END anchor); the rows given back and adopted as device nodes with that anchor
     (pdflip.l15_p_adopt.adopt -- unchanged: it reserves exactly the rows it is handed, in the scheduler thread nothing allocates between)
     -> the request re-queued: its prefix match is a device hit of N-1 tokens, rank 0 computes the held last token (first token, draft
     extend, decode as ever). A job that times out or fails gives its rows back and re-queues the request untouched (named).
"""
from __future__ import annotations

import dataclasses
import json
import logging
import os
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

logger = logging.getLogger(__name__)

MARK = "PDV100-ADOPT"
ENV = "FLLIPER_PDV100_GROUP"
ENV_TIMEOUT = "FLLIPER_PDV100_JOB_TIMEOUT_S"
HEARTBEAT_S = 10.0
STAGES = ("s1", "s2")


def group_dir(env=None) -> str:
    e = os.environ if env is None else env
    return str(e.get(ENV, "") or "").strip()


def on(env=None) -> bool:
    return bool(group_dir(env))


@dataclasses.dataclass
class Parked:
    req: Any
    rows: torch.Tensor            # int64 [N]: rows of positions [0, N-1) + the one a bigram tree drops
    n: int
    t_post: float
    job: str
    prefix: int = 0               # a prefix job: [0, prefix) are the tree's (rows[:prefix] ARE its rows), held by ``node``'s lock
    node: Any = None
    n_kv: int = -1                # the positions the group computes ([0, n_kv)); -1 = N - 1 (a job of an older rank 0)

    def computed(self) -> int:
        return int(self.n_kv) if int(self.n_kv) > 0 else int(self.n) - 1


def claim_positions(n: int, bigram: bool) -> int:
    """The positions [0, n_kv) the group computes for a prompt of ``n`` tokens = the depth the re-queued request's OWN claim reaches and
    accepts (candidate 71b34335fc 21.12., after every adopt D re-prefilled the whole prompt -- MATCH-BRANCH-RANKS
    reached=13552 accepted=0, REPREFILL computed=13554). The scheduler claims at most N-1 RAW tokens (Req._compute_max_prefix_len; NF keeps
    the upstream claim, pdflip/handback_claim.py); on an exact-bigram tree (MTP) N-1 raw tokens are N-2 units, a node of k units holding the
    KV of k tokens AND the state after k -- the anchor filed at N-1 units lay one unit deeper than any claim: never accepted. So N-2 on a
    bigram tree (the NF hand-back geometry: P's CLAIM ANCHOR at N-2, D forwards the last two tokens), N-1 on a plain tree."""
    return int(n) - 2 if bigram else int(n) - 1


_PARKED: Dict[str, Parked] = {}


def _say(text: str) -> None:
    logger.info("%s %s", MARK, text)


# ---------------------------------------------------------------------------------------------------------------------------------------
# the mailbox
# ---------------------------------------------------------------------------------------------------------------------------------------
def alive(root: str, now: Optional[float] = None) -> bool:
    """Both stages' heartbeat files are fresh (``<root>/alive.s1`` / ``alive.s2``, touched by the P processes)."""
    t = time.time() if now is None else now
    for s in STAGES:
        p = os.path.join(root, f"alive.{s}")
        try:
            if t - os.path.getmtime(p) > HEARTBEAT_S:
                return False
        except OSError:
            return False
    return True


# ---------------------------------------------------------------------------------------------------------------------------------------
# the displays (anzeige 21.12.: a "pgroup" section in /v1/loads -- only what rank 0 holds anyway, ints and strings, never raises)
# ---------------------------------------------------------------------------------------------------------------------------------------
_STATS: Dict[str, Any] = {"diverted": 0, "adopted": 0, "fallbacks": 0, "refused": 0, "f1_finish_on_p": 0, "f1_hand_to_d": 0,
                          "tokens_adopted": 0, "adopt_ms_sum": 0, "held": 0, "held_alarms": 0, "degraded_refused": 0, "taken_back": 0,
                          "f2_to_p": 0, "f2_to_d": 0, "l3d_held": 0, "made_room": 0, "rows_evicted": 0,
                          "ledger_ok": 0, "ledger_off": 0}
_LAST: Dict[str, Any] = {}
_SEEN_JOB: Dict[str, Dict[str, Any]] = {}       # rid -> the published plan + the progress rank 0 read last (poll / F1)
_SEEN_STAGE: Dict[str, Dict[str, Any]] = {}     # stage -> alive.<stage>'s content + its mtime, read in the scheduler round
_SEEN_T = [0.0]


def _note(key: str, n: int = 1) -> None:
    _STATS[key] = int(_STATS.get(key, 0)) + int(n)


#: jobs that ended since the idle ledger was read last (:func:`ledger_after_jobs`)
_ENDED = [0]


def rows_out() -> int:
    """The K/V rows of D's pool that are the group's now: a parked job's own (its prefix is the tree's) and a given-back job's until both stages are
    through with them. Read by the idle ledger (invariant_checker) as rows held on purpose. Without it every idle pass beside a running
    job said that pool memory leaks -- 58872, 2127, 57 rows (a1f1ae8c18), each exactly the running job's, in every boot with a V100 group -- and a
    real leak of the group would have read the same."""
    return (sum(int(p.rows.numel()) - int(p.prefix) for p in list(_PARKED.values()))
            + sum(int(h[0].numel()) for h in list(_HELD.values())))


def round_needed() -> bool:
    """The group has a job of ours (or rows of a given-back one): only a scheduler round looks for its packages (:func:`poll`), so the loop must keep its
    rounds. An idle server goes quiet ~1.5 s after its last work and runs ``on_idle`` alone until some event wakes it -- a parked request is in no queue,
    so nothing did, three equal 59k prompts on an empty server, both stages 17.5 s each time, the packages lay there for 0.2, 1.4
    and 2.5 s (18.1 / 19.9 / 21.0 s to the adoption). ``Scheduler._idle_quiet_why`` asks here; the 50 ms cadence of the idle loop is unchanged."""
    return bool(_PARKED) or bool(_HELD)


def ledger_after_jobs(diff: int) -> None:
    """The idle ledger's difference (total - every named holder, :func:`rows_out` among them), handed over by every idle pass: the first one after a job
    ended says once whether all its rows came back, and counts it (the leak line itself is printed only at n = 1, 1001, 2001 ...,
    its silence proves nothing)."""
    n = _ENDED[0]
    if not n:
        return
    _ENDED[0] = 0
    _note("ledger_off" if diff else "ledger_ok")
    _say(f"ledger after {n} ended job(s): difference {int(diff)} row(s){'' if not diff else ' -- NOT GIVEN BACK'}; checks since the boot: "
         f"{_STATS['ledger_ok']} with 0, {_STATS['ledger_off']} with a difference")


def _look(root: str, now: float) -> None:
    """At most once a second, in the scheduler round (never in the publish path): the stages' alive contents and every parked job's
    published plan and progress."""
    if now - _SEEN_T[0] < 1.0:
        return
    _SEEN_T[0] = now
    for s in STAGES:
        p = os.path.join(root, f"alive.{s}")
        try:
            mt = os.path.getmtime(p)
            body = _read_json(p) or {}
            _SEEN_STAGE[s] = {"card": str(body.get("card", "")), "t": mt}
        except OSError:
            _SEEN_STAGE.pop(s, None)
    for rid, pk in list(_PARKED.items()):
        pub = _read_json(os.path.join(root, "running", os.path.basename(pk.job))) or {}
        g1 = _read_json(progress_path(root, rid, "s1")) or {}
        g2 = _read_json(progress_path(root, rid, "s2")) or {}
        _SEEN_JOB[rid] = {"k": int(pub.get("k") or -1), "chunk": int(pub.get("chunk") or 0), "t_claim": float(pub.get("t_claim") or 0.0),
                          "claimed": bool(pub), "s1_done": int(g1.get("done", 0)), "s1_ms": int(1000 * float(g1.get("s", 0.0))),
                          "s2_done": int(g2.get("done", 0)), "s2_ms": int(1000 * float(g2.get("s", 0.0)))}
    for rid in list(_SEEN_JOB):
        if rid not in _PARKED:
            _SEEN_JOB.pop(rid, None)
    _sweep_dead(root, now)


def _sweep_dead(root: str, now: float) -> int:
    """A dead job's late files (a stage's package, failure, progress written after rank 0 gave the job back) removed; its marker after
    DEAD_KEEP_S. -> files removed."""
    gone = 0
    try:
        names = [f for f in os.listdir(root) if f.startswith("dead-") and f.endswith(".txt")]
    except OSError:
        return 0
    for f in names:
        mp = os.path.join(root, f)
        try:
            with open(mp) as fh:
                rid = fh.readline().strip()
            age = now - os.path.getmtime(mp)
        except OSError:
            continue
        if not rid or rid in _PARKED:
            continue
        late = [package_path(root, rid, s_) for s_ in STAGES] + [failure_path(root, rid, s_) for s_ in STAGES] + \
               [progress_path(root, rid, s_) for s_ in STAGES] + [stop_path(root, rid), prefix_path(root, rid)]
        if rid not in _HELD:                              # a held job's end marks are its release's
            late += [end_path(root, rid, s_) for s_ in STAGES]
        for x in late:
            try:
                os.unlink(x)
                gone += 1
            except OSError:
                pass
        if age > DEAD_KEEP_S:
            try:
                os.unlink(mp)
            except OSError:
                pass
    return gone


#: the parked jobs one snapshot names at most (the loads slot is 16 KiB per rank; a job's entry ~250 B)
PGROUP_MAX_RUNNING = 16


def pgroup_snapshot(now: Optional[float] = None) -> Optional[Dict[str, Any]]:
    """The "pgroup" section (v=1) from rank 0's own state -- no file is read here; None when the group is off or on any error."""
    try:
        if not on():
            return None
        t = time.time() if now is None else now
        stages = [{"name": s, "card": str(_SEEN_STAGE.get(s, {}).get("card", "")),
                   "alive_age_ms": int(1000 * (t - _SEEN_STAGE[s]["t"])) if s in _SEEN_STAGE else -1} for s in STAGES]
        running = []
        for rid, pk in list(_PARKED.items())[:PGROUP_MAX_RUNNING]:
            j = _SEEN_JOB.get(rid, {})
            running.append({"rid": str(rid), "tokens": int(pk.n), "prefix": int(pk.prefix), "n_kv": int(pk.computed()),
                            "k": int(j.get("k", -1)), "chunk": int(j.get("chunk", 0)),
                            "s1_done": int(j.get("s1_done", 0)), "s2_done": int(j.get("s2_done", 0)), "s1_ms": int(j.get("s1_ms", 0)),
                            "s2_ms": int(j.get("s2_ms", 0)),
                            "t_claim_ms": int(1000 * (t - float(j["t_claim"]))) if j.get("t_claim") else -1})
        queue = sum(1 for rid in _PARKED if not _SEEN_JOB.get(rid, {}).get("claimed"))
        return {"v": 1, "stages": stages, "queue": int(queue), "running": running, "totals": {k: int(v) for k, v in _STATS.items()},
                "last": {k: (int(v) if isinstance(v, (int, float, bool)) else str(v)) for k, v in _LAST.items()},
                "rows_held_jobs": int(len(_HELD)),
                "state": "degraded" if (_ALARMED or any(st_["alive_age_ms"] < 0 or st_["alive_age_ms"] > 1000 * HEARTBEAT_S
                                                         for st_ in stages)) else "ok"}
    except Exception:  # noqa: BLE001 -- the display's section, never the snapshot's failure
        return None


def package_path(root: str, rid: str, stage: str) -> str:
    return os.path.join(root, f"pkg-{_safe(rid)}-{stage}.blk")


def stop_path(root: str, rid: str) -> str:
    """Rank 0's F1 request: the group stops the job at the chunk boundary ``at`` (json {"at": c}) and packages [0, c)."""
    return os.path.join(root, f"stop-{_safe(rid)}.json")


def progress_path(root: str, rid: str, stage: str) -> str:
    return os.path.join(root, f"progress-{_safe(rid)}-{stage}.json")


def dead_path(root: str, rid: str) -> str:
    """Rank 0 gave the job back (a failure, a timeout): the stages stop it at their next chunk and write no package; rank 0 sweeps its
    late files (candidate aaeae2c6f2 21.12.: a stage that failed left the link and the mailbox to the next jobs). First line = rid."""
    return os.path.join(root, f"dead-{_safe(rid)}.txt")


def end_path(root: str, rid: str, stage: str) -> str:
    """A stage is through with the job's rows in the host copy (written BEFORE its package, or when it stops / fails the job): rank 0 frees
    a given-back job's rows only when both stages are through with them (or gone) -- a stage still computing writes K / V there."""
    return os.path.join(root, f"end-{_safe(rid)}-{stage}")


def stage_dead_path(root: str, stage: str, pid: int) -> str:
    """The death certificate of a stage process (written by the group's supervisor AFTER the pid is gone -- waitpid / no /proc entry):
    rank 0 frees a held job's rows of that stage only on its end mark or this."""
    return os.path.join(root, f"stage-dead-{stage}-{int(pid)}.json")


def kill_path(root: str, stage: str) -> str:
    """Rank 0's request to the supervisor: end the stage process named inside (json: stage, pid, rid, why, t) -- by its exact pid."""
    return os.path.join(root, f"kill.{stage}")


def _stage_pid(root: str, stage: str) -> Optional[int]:
    try:
        with open(os.path.join(root, f"alive.{stage}")) as f:
            v = json.load(f).get("pid")
        return int(v) if v is not None else None
    except (OSError, ValueError, AttributeError, TypeError):
        return None


def hold_path(root: str) -> str:
    """A measuring instrument (A/B in the same boot): while this file exists rank 0 diverts nothing -- D prefills
    every request itself. The default is the group ON (no file). The one word "probes" in it lets the prompts through whose own salt asks for the group
    (:func:`held`): the first runs after a repair of the cards are one's own, a user's prompt stays on D."""
    return os.path.join(root, "hold")


def held(root: str, side: Optional[str] = None) -> bool:
    """Does the hold keep this prompt on D? ``side`` = :func:`forced_side` of it (None: any request without a probe's salt)."""
    try:
        with open(hold_path(root)) as f:
            word = f.read(32).strip()
    except FileNotFoundError:
        return False
    except OSError:                                       # there, but not readable: held
        return True
    return not (word == "probes" and side in ("P", "F", "R"))


#: seconds a dead job's marker stays (its stages have long stopped it; late files of it are swept while it stays)
DEAD_KEEP_S = 3600.0
#: A given-back job's rows are NEVER freed while a stage lives without its end mark. After
#: HELD_MAX_S: a loud alarm (a line, the counter held_alarms, the group "degraded" in /v1/loads pgroup, no divert) and a kill request
#: (kill.<stage>: the stage's exact pid) for the group's supervisor on the host -- it ends that process, proves the death and writes
#: stage-dead-<stage>-<pid>.json; only then the rows go. Alarms repeat every HELD_ALARM_EVERY_S.
HELD_MAX_S = 900.0
HELD_ALARM_EVERY_S = 300.0
_HELD: Dict[str, Tuple[Any, float, Dict[str, Optional[int]]]] = {}   # rid -> (its rows rank 0 has not freed, since, {stage: pid then})
_HELD_T = [0.0]
_ALARMED: Dict[str, float] = {}                 # rid -> the last alarm (the group is degraded while any)


def failure_path(root: str, rid: str, stage: str) -> str:
    """A stage's named failure of a job (the P process writes it; rank 0's poll gives the request back at once)."""
    return os.path.join(root, f"failed-{_safe(rid)}-{stage}.txt")


def _safe(rid: str) -> str:
    return "".join(c if (c.isalnum() or c in "-_.") else "_" for c in str(rid))


def post_job(root: str, rid: str, tokens: Sequence[int], rows: torch.Tensor, kvshm_index: str, hidden_w: int,
             extra: Optional[Dict[str, Any]] = None) -> str:
    """The job file (atomic rename): the prompt's first N-1 tokens' positions get the rows' first N-1 slots."""
    os.makedirs(os.path.join(root, "jobs"), exist_ok=True)
    body = {"rid": str(rid), "tokens": [int(t) for t in tokens], "rows": [int(r) for r in rows.tolist()], "n": len(tokens),
            "kvshm_index": kvshm_index, "hidden_w": int(hidden_w), "t_post": time.time()}
    body.update(extra or {})
    p = os.path.join(root, "jobs", f"{_safe(rid)}.json")
    with open(p + ".tmp", "w") as f:
        json.dump(body, f)
    os.replace(p + ".tmp", p)
    return p


# ---------------------------------------------------------------------------------------------------------------------------------------
# rank 0's targets (the scheduler's pools; the tests hand plain tensors)
# ---------------------------------------------------------------------------------------------------------------------------------------
class Targets:
    """What :func:`import_state` writes into: ``index(layer)`` -> rank 0's index rows [slots, 132]; ``invalidate(layer, rows)`` -> drop the
    ring blocks of host-copy rows; ``mamba(layer)`` -> (conv [slots, C, kernel - 1], temporal [slots, H, V, K]); the tree and allocators."""

    def __init__(self, tree_cache, kv_allocator, mamba_allocator, index: Callable[[int], torch.Tensor],
                 invalidate: Callable[[int, torch.Tensor], None], mamba: Callable[[int], Any],
                 index_layers: Sequence[int] = (), mamba_layers: Sequence[int] = ()):
        self.tree_cache, self.kv_allocator, self.mamba_allocator = tree_cache, kv_allocator, mamba_allocator
        self.index, self.invalidate, self.mamba = index, invalidate, mamba
        self.index_layers, self.mamba_layers = [int(x) for x in index_layers], [int(x) for x in mamba_layers]

    @classmethod
    def of_scheduler(cls, sched) -> "Targets":
        kv = sched.token_to_kv_pool_allocator.get_kvcache()
        rtp = sched.req_to_token_pool
        full = getattr(kv, "full_kv_pool", None)

        def invalidate(layer: int, rows: torch.Tensor) -> None:
            if full is not None and hasattr(full, "invalidate_layer_rows"):
                full.invalidate_layer_rows(_full_slot(kv, full, layer), rows.to(torch.int32))

        def mamba(layer: int):
            c = rtp.mamba2_layer_cache(int(layer))
            return c.conv[0], c.temporal

        return cls(sched.tree_cache, sched.token_to_kv_pool_allocator, rtp.mamba_allocator, kv.get_index_k_buffer, invalidate, mamba,
                   index_layers=sorted(getattr(kv, "full_attention_layer_id_mapping", {}) or {}),
                   mamba_layers=sorted(getattr(rtp, "mamba_map", {}) or {}))


def _full_slot(kv, full, layer: int) -> int:
    """The full pool's LOCAL slot of a global QSA layer = its rank among the full-attention layers (the hybrid pool's mapping) -- candidate
    b7958af6e5 21.12.: full.local_slot(layer) is layer - start_layer there (36 for the last QSA layer of 8): every import died at
    "list index out of range" (and fell back). The operation's own loaders pass the same local id (formhp_kvstream.py:2238-2241)."""
    fmap = getattr(kv, "full_attention_layer_id_mapping", None)
    if fmap:
        return int(fmap[int(layer)])
    return int(full.local_slot(layer)) if hasattr(full, "local_slot") else int(layer)


# ---------------------------------------------------------------------------------------------------------------------------------------
# the import
# ---------------------------------------------------------------------------------------------------------------------------------------
def pack_prefix(targets: Targets, slots: torch.Tensor, anchor: int, path: str) -> str:
    """A prefix job's package: every SDSA
    layer's index rows of the prefix's slots and every GDP layer's state at the prefix's anchor (the pool form) -- read under the node's
    lock (the mamba slot of the node under the same lock). -> the path."""
    from flliper.srt import formhp_pdv100_handoff as HO

    tens: Dict[str, torch.Tensor] = {}
    for L in targets.index_layers:
        buf = targets.index(L)
        tens[f"index.{L}"] = buf[slots.to(buf.device)].cpu()
    for L in targets.mamba_layers:
        conv, temporal = targets.mamba(L)
        tens[f"gdp.{L}.S"] = temporal[int(anchor)].float().cpu()
        tens[f"gdp.{L}.conv"] = conv[int(anchor)].cpu()
    blk = HO.write_package(path, tens, {"prefix": int(slots.numel()), "anchor": int(anchor)})
    blk.owner = False
    blk.release()
    return path


def prefix_path(root: str, rid: str) -> str:
    return os.path.join(root, f"prefix-{_safe(rid)}.blk")


class ImportFailed(RuntimeError):
    """The import stopped; ``rows_given_back`` = the job's rows are already free (the adopt itself failed)."""

    def __init__(self, text: str, rows_given_back: bool):
        super().__init__(text)
        self.rows_given_back = rows_given_back


def _free_state_slot(targets: Targets) -> int:
    """The GDP state slot the adopted prefix's anchor takes: drawn as every cached state's is (the tree's ``_alloc_mamba_slot``: an anchor's slot, in
    host RAM where the server keeps them there; when none is free the least recently used cached state gives its, never a running request's), then
    handed back -- adopt reserves exactly it again, as the K/V rows (in the scheduler's thread nothing draws between).
    it was ``free_slots[0]``. Its order is the card's few slots for RUNNING requests first (formhp_statecache), so every adopted
    prefix sat on one of them until the idle repair moved it; and with cached conversations on every slot it was an IndexError that threw the group's
    whole job away."""
    from flliper.srt.mem_cache.unified_cache_components.tree_component import ComponentType

    slot = targets.tree_cache.components[ComponentType.MAMBA]._alloc_mamba_slot()
    if slot is None:
        raise RuntimeError(f"{MARK}: no state slot for the adopted prefix -- running requests hold every one")
    targets.mamba_allocator.free(slot)
    return int(slot.flatten()[0])


def import_state(targets: Targets, views: Dict[str, torch.Tensor], rows: torch.Tensor, n_kv: int, tokens: Sequence[int],
                 bigram: bool, prefix: int = 0, extra_key: Optional[str] = None) -> Any:
    """The packages' tensors (``views``, merged over the stages) into rank 0's pools, then the prefix adopted. ``rows`` int64 [N]:
    positions [0, n_kv) at rows[:n_kv]; ``tokens`` = the prompt. ``prefix`` p: positions [0, p) are the tree's already (a cached device
    prefix the caller holds locked; rows[:p] ARE the tree's rows) -- the packages carry [p, n_kv), only rows[p:] are the job's.
    ``extra_key`` = the request's namespace (cache_salt): the tree files the prefix under it. It was not handed on -- a salted
    request's rows went into the common namespace, where it did not find them (computed a second time by D) and others could.
    -> pdflip.l15_p_adopt's result."""
    from flliper.srt.pdflip import l15_p_adopt

    p = int(prefix)
    kv_rows = rows[p:n_kv]
    for name, t in views.items():
        if name.startswith("index."):
            L = int(name.split(".")[1])
            buf = targets.index(L)
            if int(t.shape[0]) != n_kv - p:
                raise RuntimeError(f"{MARK}: {name} carries {int(t.shape[0])} rows, the job has {n_kv - p} after its prefix {p}")
            buf[kv_rows.to(buf.device)] = t.to(buf.device, dtype=buf.dtype)
            targets.invalidate(L, kv_rows)
    anchor = _free_state_slot(targets)
    n_gdp = 0
    for name, t in views.items():
        if name.startswith("gdp.") and name.endswith(".S"):
            L = int(name.split(".")[1])
            conv, temporal = targets.mamba(L)
            temporal[anchor].copy_(t.to(temporal.device, dtype=temporal.dtype))
            cv = views[f"gdp.{L}.conv"]
            conv[anchor].copy_(cv.to(conv.device, dtype=conv.dtype))
            n_gdp += 1
    if n_gdp == 0:
        raise RuntimeError(f"{MARK}: the packages carry no GDP state")
    # the rows were the job's (allocated at the divert): handed back, then adopted -- adopt reserves exactly them again
    adopt_tokens = list(tokens[:n_kv + 1]) if bigram else list(tokens[:n_kv])
    adopt_rows = rows[:len(adopt_tokens)]
    rest = rows[len(adopt_tokens):]
    targets.kv_allocator.free(rows[p:])                       # the job's rows only: [0, p) are the tree's
    try:
        res = l15_p_adopt.adopt(targets.tree_cache, targets.kv_allocator, targets.mamba_allocator, token_ids=adopt_tokens,
                                rows=[int(r) for r in adopt_rows.tolist()], anchor_row=anchor, prefix_len=p, extra_key=extra_key)
    except Exception as exc:  # noqa: BLE001 -- adopt refuses BEFORE the tree is touched; the rows are free already
        raise ImportFailed(f"adopt refused: {exc}", rows_given_back=True) from exc
    del rest
    return res


# ---------------------------------------------------------------------------------------------------------------------------------------
# the scheduler's two calls
# ---------------------------------------------------------------------------------------------------------------------------------------
def _d_decoding(sched) -> bool:
    rb = getattr(sched, "running_batch", None)
    try:
        return rb is not None and not rb.is_empty()
    except Exception:  # noqa: BLE001
        return False


def _d_busy(sched, req=None) -> Tuple[bool, str]:
    """F2 (F2 + 21.12.):
    D is busy for a prompt when D decodes, OR D prefills another request
    across rounds right now (a chunked prefill in flight), OR the prefills waiting AHEAD of it fill D's next round (only what D
    would not take in this round anyway counts) -- replicated scheduler state only, the same on every rank. -> (busy, why)."""
    if _d_decoding(sched):
        return True, "D decoding"
    cr = getattr(sched, "chunked_req", None)
    if cr is not None and cr is not req:
        return True, "D prefilling another request"
    budget = int(getattr(getattr(sched, "server_args", None), "chunked_prefill_size", 0) or 0)
    if budget > 0:
        ahead = 0
        for r in list(getattr(sched, "waiting_queue", None) or []):
            if r is req:
                break
            # 21.12.: prefix_indices is a torch tensor on the real scheduler -- `x or []` on an empty tensor raises
            # ("Boolean value of Tensor with no values is ambiguous"); count by len() only, None as 0.
            _ids = getattr(r, "origin_input_ids", None)
            _pre = getattr(r, "prefix_indices", None)
            ahead += max(0, (0 if _ids is None else len(_ids)) - (0 if _pre is None else len(_pre)))
        if ahead >= budget:
            return True, f"D's next round is full ({ahead} tokens waiting ahead, its round {budget})"
    return False, ""


#: A prompt that stays in D's queue (no free seat, F2 said D) was matched against the tree and priced again in EVERY round --
#: O(its tokens) on the decode round's host path while eight seats decode; now at most every REDIVERT_EVERY_S a prompt
REDIVERT_EVERY_S = 0.25
_REDIVERT_T: Dict[str, float] = {}


#:
#: a probe carries its side in ITS OWN cache salt (``cache_salt`` of the API -> Req.extra_key: also its own namespace in the tree and on
#: the disk, so the same prompt can be computed by both sides without a flush). Side = P: always the group's;
#: D: never; F: the fresh prompt is the group's, what follows on its cached prefix by F2 as any request; R: the fresh prompt is D's, the rest on
#: its cached prefix the group's (a PREFIX job). A forced job is neither taken back nor handed over while D is free (F1). Nothing else is
#: touched: before, the probes published a 10 ms price for the WHOLE group (29e490000e: two foreign requests of 398 and 4298 tokens
#: went along, first tokens after 6.5 and 8.0 s) and flushed the operation's cache twice a run.
PROBE_SALT = "pdv100-probe-"


def forced_side(req) -> Optional[str]:
    """The side a probe's own salt names ("P", "D", "F", "R"), None for every other request -- and for a probe the group gave back once."""
    ek = getattr(req, "extra_key", None)
    if not isinstance(ek, str) or not ek.startswith(PROBE_SALT) or getattr(req, "_pdv100_fell_back", False):
        return None
    side = ek[len(PROBE_SALT):len(PROBE_SALT) + 2]
    if side not in ("P-", "D-", "F-", "R-"):
        return None
    _PROBES[ek] = time.time()
    return side[0]


#: a probe's own salt -> when a request named it last (:func:`probes_go_first`)
_PROBES: Dict[str, float] = {}
PROBE_IDLE_S = 120.0


def probes_go_first(sched, now: float) -> int:
    """What a probe left in D's cache is the FIRST to go when rows are needed, before any conversation (no test may push running conversations
    off the card; 1.7M rows of cold test prompts had filled the pool). ``PROBE_IDLE_S`` after its last request a probe's prefixes -- its own
    salt = its own namespace, nobody else can hit them -- get the oldest access time there is; the eviction (LRU by access time) then takes them before
    everything else. Nothing is freed here, no other namespace is looked at. -> prefix nodes marked."""
    due = [k for k, t in _PROBES.items() if now - t >= PROBE_IDLE_S]
    if not due:
        return 0
    for k in due:
        _PROBES.pop(k, None)
    due, n, rows = set(due), 0, 0
    todo = [c for c in list(sched.tree_cache.root_node.children.values()) if getattr(getattr(c, "key", None), "extra_key", None) in due]
    while todo:
        c = todo.pop()
        c.last_access_time = 0
        n += 1
        rows += len(c.key)
        todo.extend(c.children.values())
    if n:
        _say(f"probes: {n} prefix node(s), {rows} rows of {len(due)} probe(s) are the first to go now")
    return n


#: a new text in the runtime switch file: every probe's leftovers leave D's cache at the next round (:func:`probes_drop`)
DROP_ENV = "FLLIPER_FORMHP_PROBES_DROP"
_TICK: Dict[str, Any] = {"next": 0.0, "drop": None}
TICK_S = 1.0


def note_probe(req) -> None:
    """Every request D takes in: a probe's salt is remembered for :func:`probes_go_first`, with or without a V100 group (22.12.: the group went off, and
    with it the only place that knew the probes -- 165 000 rows of test prompts stood in the cache like conversations)."""
    ek = getattr(req, "extra_key", None)
    if isinstance(ek, str) and ek.startswith(PROBE_SALT):
        _PROBES[ek] = time.time()


def probes_tick(sched) -> None:
    """Each scheduler round, group or not; looks once a second: the marks, and the drop when the switch file asks for it."""
    now = time.monotonic()
    if now < _TICK["next"]:
        return
    _TICK["next"] = now + TICK_S
    try:
        want = os.environ.get(DROP_ENV) or None
        if want != _TICK["drop"]:
            _TICK["drop"] = want
            if want is not None:
                probes_drop(sched)
        if _PROBES:
            probes_go_first(sched, time.time())
    except Exception as exc:  # noqa: BLE001 -- a test's leftovers, never the round's failure
        _PROBES.clear()
        _say(f"probes: not marked ({type(exc).__name__}: {str(exc)[:120]})")


def _live_keys(sched) -> set:
    out = set()
    batches = [getattr(sched, n, None) for n in ("running_batch", "last_batch", "cur_batch")]
    reqs = [r for b in batches for r in (getattr(b, "reqs", None) or ())] + list(getattr(sched, "waiting_queue", None) or ()) + [getattr(sched, "chunked_req", None)]
    for r in reqs:
        if r is not None and not (callable(getattr(r, "finished", None)) and r.finished()):
            out.add(getattr(r, "extra_key", None))
    return out


def probes_drop(sched) -> int:
    """Every probe's prefixes and states out of D's cache NOW, leaf by leaf through the tree's own eviction -- what a check of an unproven
    way wrote must not stay behind when the check fails. A probe's salt is its own namespace; its leaves are made the oldest and one is asked for at a time, so
    the eviction never comes to anybody else's; a probe that still runs keeps its own. -> rows freed."""
    from flliper.srt.mem_cache.base_prefix_cache import EvictParams

    tree = sched.tree_cache
    leaves = getattr(tree, "evictable_device_leaves", None)
    if leaves is None:
        _say("probes: this tree has no leaf set -- nothing dropped, they are the first to go as before")
        return 0
    live, rows, n, keys = _live_keys(sched), 0, 0, set()
    while True:
        mine, todo = [], [c for c in list(tree.root_node.children.values())
                          if isinstance(getattr(getattr(c, "key", None), "extra_key", None), str) and c.key.extra_key.startswith(PROBE_SALT) and c.key.extra_key not in live]
        keys.update(c.key.extra_key for c in todo)
        while todo:
            c = todo.pop()
            c.last_access_time = 0
            if c in leaves:
                mine.append(c)
            todo.extend(c.children.values())
        if not mine:
            break
        got = int(getattr(tree.evict(EvictParams(num_tokens=1)), "num_tokens_evicted", 0) or 0)
        if got <= 0 or all(c in leaves for c in mine):                     # it did not take one of ours: stop at once
            _say(f"probes: the eviction did not take a probe's leaf ({len(mine)} left) -- stopped")
            break
        rows, n = rows + got, n + 1
    _say(f"probes: {rows} rows in {n} leaf/leaves of {len(keys)} probe(s) dropped on request ({DROP_ENV}); {len([k for k in live if isinstance(k, str) and k.startswith(PROBE_SALT)])} still running")
    return rows


def redivert_waiting(sched) -> int:
    """Each round: the prompts in D's waiting queue that D will not start in this round while it is busy (F2 extended) go to the group --
    never one D began (a chunked request, a request with its own computed prefix beyond the tree's) -- taken out of the queue in order.
    -> prompts diverted."""
    root = group_dir()
    q = getattr(sched, "waiting_queue", None)
    if not root or not q or not alive(root) or held(root, "P") or _ALARMED:       # (a hold "probes" is asked again for each prompt)
        return 0
    moved = 0
    now = time.time()
    for req in list(q):
        if getattr(req, "is_retracted", False) or getattr(sched, "chunked_req", None) is req:
            continue
        if now - _REDIVERT_T.get(str(getattr(req, "rid", "?")), 0.0) < REDIVERT_EVERY_S:
            continue
        busy, _why = _d_busy(sched, req)
        if not busy and forced_side(req) in (None, "D"):
            continue
        if maybe_divert(sched, req):
            try:
                q.remove(req)
            except ValueError:
                pass
            moved += 1
        else:
            if len(_REDIVERT_T) > 4096:
                _REDIVERT_T.clear()
            _REDIVERT_T[str(getattr(req, "rid", "?"))] = now
    return moved


def take_back_unclaimed(sched) -> int:
    """F1: D free again -- every parked job NO stage has begun (still in jobs/: stage 1 has not claimed it) comes back
    to D at once, without any copy: the job file taken back atomically (a rename -- stage 1 claims by renaming too, one of the two wins),
    its rows freed at once (no stage wrote them), the request re-queued. -> jobs taken back."""
    root = group_dir()
    if not root or not _PARKED:
        return 0
    if _d_busy(sched)[0]:
        return 0
    n = 0
    for rid, p in list(_PARKED.items()):
        if forced_side(p.req) is not None:                # a probe's job stays the group's
            continue
        src = p.job
        dst = src + ".back"
        try:
            os.rename(src, dst)                       # stage 1 has not claimed it: rank 0's again
        except OSError:
            continue
        try:
            os.unlink(dst)
        except OSError:
            pass
        _note("taken_back")
        _fallback(sched, rid, p, "D is free and no stage had begun it: back to D without a copy (user F1)", free_rows=False, unstarted=True)
        n += 1
    return n


#: a prefix job's least prefix (a cached prefix shorter than this goes as a fresh prompt would not: rank 0 prefills it)
PREFIX_MIN = 256


def _eligible(sched, req) -> Tuple[Optional[str], Any]:
    """(None, match) = the group may take the request -- a fresh prompt (match None) or a PREFIX job:
    the matched device prefix ends at a state-bearing node (its GDP anchor) -> P computes the rest; else (why, None)."""
    ids = list(getattr(req, "origin_input_ids", None) or [])
    if len(ids) < 2:
        return "fewer than 2 tokens", None
    if getattr(req, "multimodal_inputs", None) is not None:
        return "multimodal", None
    if getattr(req, "return_logprob", False):
        return "logprobs asked (the prompt's are rank 0's)", None
    try:
        from flliper.srt.mem_cache.base_prefix_cache import MatchPrefixParams
        from flliper.srt.mem_cache.radix_cache import RadixKey

        from array import array

        tree = sched.tree_cache
        key = RadixKey(token_ids=array("q", ids), extra_key=getattr(req, "extra_key", None), is_bigram=bool(getattr(tree, "is_eagle", False)))
        m = tree.match_prefix(MatchPrefixParams(key=key.page_aligned(int(getattr(tree, "page_size", 1) or 1))))
    except Exception:  # noqa: BLE001 -- no match in this build: not taken
        return "prefix match unavailable", None
    p = len(getattr(m, "device_indices", ()))
    if p == 0:
        return None, None
    if p < PREFIX_MIN:
        return f"a cached prefix of {p} < {PREFIX_MIN}", None
    if p >= len(ids) - 1:
        return "the whole prompt is cached", None
    if _anchor_of(m.last_device_node) is None:
        return "the cached prefix's node holds no GDP anchor", None
    return None, m


def _anchor_of(node) -> Optional[int]:
    try:
        from flliper.srt.mem_cache.unified_cache_components.tree_component import ComponentType

        v = node.component_data[ComponentType.MAMBA].value
        return None if v is None or int(v.numel()) == 0 else int(v.flatten()[0])
    except Exception:  # noqa: BLE001
        return None


# (SCHEDULER_RULES R2 as the spirit, F1's principle: only hand over when it is faster): the real
# agents' prefix jobs of 1.2-2k tokens cost 3.4-4.6 s TTFT through P where D prefills them in ~0.2-0.3 s plus a short halt of the
# decoding seats. F2 now diverts a prompt only when P's time is below what it costs on D, by measured times, no size bound:
#   t_P(u)  <  t_D_wait + t_D(u) + n_decoding x t_D(u)
# u = the positions P would compute; t_P = stage 1's published price (p_price.json: its planner over a grid of u, scaled by the measured
# actual / planned of its finished jobs) + the hand-over's fixed part; t_D = D's curve (or F1's start value); t_D_wait = what D runs before the
# prompt is in a pass (d_wait: one pass when it rides beside what is ahead, else the waiting prompts ahead + a chunked prefill's rest);
# n_decoding = the seats D decodes (prefill-first: they stand still while D prefills). FLLIPER_PDV100_F2_GATE=0: the plain F2 (any size while
# D is busy).
F2_GATE = os.environ.get("FLLIPER_PDV100_F2_GATE", "1") != "0"
F2_MARK = "PDV100 F2"
F2_FIXED_S = float(os.environ.get("FLLIPER_PDV100_F2_FIXED_S", "0.6") or 0.6)   # pickup + stage 2's tail + the import (0.5-1.0 s)
P_PRICE_NAME = "p_price.json"
_PPRICE: Dict[str, Any] = {"mtime": None, "grid": None}
_F2_SAID: Dict[str, Tuple[str, float]] = {}


def p_price(root: str, u: int) -> Tuple[float, str]:
    """P's seconds for a job of ``u`` positions: stage 1's published grid (p_price.json) interpolated linearly, beyond its last point the
    last segment extrapolated; no grid yet: the start value 3.8 s + u / 2500 (today's passes). -> (seconds, source)."""
    path = os.path.join(root, P_PRICE_NAME)
    try:
        mt = os.path.getmtime(path)
        if mt != _PPRICE["mtime"]:
            with open(path) as f:
                body = json.load(f)
            _PPRICE.update(mtime=mt, grid=sorted((int(a), float(b)) for a, b in (body.get("grid") or [])))
    except (OSError, ValueError, TypeError):
        _PPRICE.update(mtime=None, grid=None)
    g = _PPRICE["grid"]
    u = max(1, int(u))
    if not g:
        return 3.8 + u / 2500.0, "start value"
    if len(g) == 1 or u <= g[0][0]:
        return g[0][1], "stage 1"
    for (a, ta), (b, tb) in zip(g, g[1:]):
        if u <= b:
            return ta + (tb - ta) * (u - a) / max(1, b - a), "stage 1"
    (a, ta), (b, tb) = g[-2], g[-1]
    return tb + (tb - ta) * (u - b) / max(1, b - a), "stage 1, beyond its grid"


def _d_price_now(n: int = 0, depth: int = 0):
    """D's prefill price for ``n`` new tokens from ``depth``: the LIVE price of this boot's own passes when it covers [depth, depth + n)
    (d_live_price), else its curve file (loaded once), else F1's start rate.
    -> (fn(n, depth) -> s, source -- every F2 / F1 line names it)."""
    global D_PRICE
    live = d_live_price() if D_LIVE_ON else None
    nxt = None
    if live is not None:
        fn, src, deepest = live
        nxt = next((b for b in D_LIVE_BINS if b > deepest), None)
        if nxt is None or int(depth) + int(n) <= nxt:
            return fn, src
    if D_PRICE is None and os.environ.get(ENV_DCURVE) and not _COST.get("_dcurve_tried"):
        _COST["_dcurve_tried"] = True
        try:
            D_PRICE = load_d_price(os.environ[ENV_DCURVE])
        except Exception as exc:  # noqa: BLE001 -- named; the start value then
            _say(f"{F1_MARK} D price from {os.environ[ENV_DCURVE]} refused: {type(exc).__name__}: {str(exc)[:160]}")
    beyond = f"; the live price covers depth < {nxt} only" if live is not None else "; no live pass yet"
    if D_PRICE is not None:
        return D_PRICE, f"D's curve file (start value{beyond})"
    rate = F1_D_TOKS_PRIOR if F1_D_TOKS_PRIOR > 0 else 5900.0
    return (lambda n_, d_: float(n_) / rate), f"D {rate:.0f} tok/s start value{beyond}"


# D's prefill price from the RUNNING boot's own extend passes -- no fixed file as the
# truth. formhp_pfpause.emit hands every finished pass here (note_d_pass: its rows, its extend ms, the depth its largest request started
# at; O(1) on the scheduler thread). The price of n new tokens from depth d: the request cut into chunks of the boot's own pass width
# (the median rows of its last 16 passes), each chunk priced at its middle depth by the median ms per row of the passes in that depth bin
# (bins 0 / 4k / 16k / 64k / 128k / 256k / 512k / 1M by a pass's middle depth, a bin counts with >= D_LIVE_MIN passes of the last 512;
# linear between the bins' median depths, flat at the ends). A request reaching past the next edge of the deepest live bin takes the file (the start value).
# Measured why (3966f2b9c4): the file (21.12.) said t_d 9.03 s for a cold 59k where D did 4.2 s -> F2 chose P, the request
# took 17.8 s instead of ~4.7. FLLIPER_PDV100_D_LIVE=0: the file as before.
D_LIVE_ON = os.environ.get("FLLIPER_PDV100_D_LIVE", "1") != "0"
D_LIVE_BINS = (0, 4096, 16384, 65536, 131072, 262144, 524288, 1048576)
D_LIVE_MIN = 2
D_LIVE_ROWS_MIN = 1024
_DLIVE: Dict[str, Any] = {"passes": None, "key": None, "built": None}

# (plan 4 (a)): the live price of a
# boot is gone with it, and until its own passes covered a depth the next boot priced D by the file of 21.12. again (twice too slow: 9.03 s
# for a cold 59k that takes 4.2). So the live cells are kept in the boot's evidence directory (formhp_tier_cost.store_path_info: beside the
# tier costs; no evidence directory = no store) -- per depth bin its ms per row, the passes behind it, their median depth, its stand (time)
# and the tree that measured it -- and the next boot starts from them: a bin holds the stored value until D_LIVE_MIN passes of the running boot replace it.
# A bin this boot never reached keeps its older stand in the file. Every price names what it stands on. Written off the scheduler thread, at
# most every D_STORE_EVERY_S, only when a pass came. FLLIPER_PDV100_D_LIVE_STORE: an explicit file, "0" = neither read nor written.
# (29e490000e, right after its boot, a foreign 148k prompt first): two passes were enough to replace a stored bin, and the
# boot's very first pass took 5 s -- "0:681.6us/row", t_d 8.21 s for a 59k that took 5.2: 24.6 against P's 26.5 s, one slow pass from the wrong
# side. The boot before's value now stands in the bin's median as D_PRIOR_N passes until this boot has more of its own, and without one the
# lower of the two middle values counts (a cold pass is only ever slower).
D_PRIOR_N = 5
D_STORE_NAME = "formhp-pdv100-dlive.json"
ENV_D_STORE = "FLLIPER_PDV100_D_LIVE_STORE"
D_STORE_EVERY_S = 10.0
_DSTORE: Dict[str, Any] = {"tried": False, "path": "", "model": "", "tree": "", "cells": {}, "width": 0, "saved_key": None, "saved_t": 0.0,
                           "writer": None}


def tree_id(module_file: Optional[str] = None, mountinfo: str = "/proc/self/mountinfo") -> str:
    """The sha of the frozen serve tree this process runs from (the package is a read-only bind mount of <...>/serve-tree/<sha>/python: the
    root field of its mountinfo line), else of the path itself, else "?"."""
    import re

    if module_file is None:
        module_file = os.path.abspath(__file__)
    best, root = "", ""
    try:
        with open(mountinfo) as fh:
            for line in fh:
                f = line.split(" - ")[0].split()
                mp = f[4] if len(f) > 4 else ""
                if mp and (module_file == mp or module_file.startswith(mp.rstrip("/") + "/")) and len(mp) >= len(best):
                    best, root = mp, f[3]
    except OSError:
        pass
    m = re.search(r"serve-tree/([0-9a-f]{7,40})(?:/|$)", root) or re.search(r"serve-tree/([0-9a-f]{7,40})(?:/|$)", module_file)
    return m.group(1) if m else "?"


def _model_id(sched) -> str:
    a = getattr(sched, "server_args", None)
    return str(getattr(a, "served_model_name", None) or getattr(a, "model_path", None) or "")


def _d_store_path() -> str:
    v = str(os.environ.get(ENV_D_STORE, "") or "").strip()
    if v.lower() in ("0", "off", "none", "no"):
        return ""
    from flliper.srt import formhp_tier_cost as TC

    path, origin = TC.store_path_info(name=D_STORE_NAME, file_env=ENV_D_STORE)
    return "" if origin == TC.ORIGIN_TEMP else path          # no evidence directory: a temp dir is no memory of the boot before


def d_store_load(sched) -> int:
    """Once a process, in the scheduler's first round: the boot before's live cells as this boot's start values. -> depth bins taken."""
    if _DSTORE["tried"]:
        return len(_DSTORE["cells"])
    _DSTORE["tried"] = True
    if not D_LIVE_ON:
        return 0
    _DSTORE["model"], _DSTORE["tree"] = _model_id(sched), tree_id()
    try:
        path = _DSTORE["path"] = _d_store_path()
        if not path or not os.path.exists(path):
            _say(f"D live curve of the boot before: none ({path or 'no evidence directory / switched off'}) -- the curve file starts the price")
            return 0
        with open(path) as f:
            d = json.load(f)
        if str(d.get("model", "")) != _DSTORE["model"]:
            _say(f"D live curve of the boot before: {path} is of model {d.get('model')!r}, this one is {_DSTORE['model']!r} -- not taken")
            return 0
        cells = {}
        for b, ms, n, t, tree, x in d.get("cells") or []:
            if int(b) in D_LIVE_BINS and 0.0 < float(ms) < 100.0:
                cells[int(b)] = (float(ms), int(n), float(t), str(tree), float(x))
        _DSTORE["cells"], _DSTORE["width"] = cells, max(0, int(d.get("width") or 0))
        _DLIVE["key"] = None
        _say(f"D live curve of the boot before: {path} -- {len(cells)} depth bin(s) [{_cells_text(cells)}], width {_DSTORE['width']} "
             f"(start values; D_LIVE_MIN={D_LIVE_MIN} passes of this boot replace a bin; this tree {_DSTORE['tree']})")
    except Exception as exc:  # noqa: BLE001 -- a start value only: named, the curve file then
        _DSTORE["cells"] = {}
        _say(f"D live curve of the boot before not readable ({type(exc).__name__}: {str(exc)[:120]}) -- the curve file starts the price")
    return len(_DSTORE["cells"])


def _utc(t: float) -> str:
    return time.strftime("%d.%m. %H:%M:%SZ", time.gmtime(t))


Cell = Tuple[float, int, float, str, float]      # (median ms per row, passes, the newest pass, the tree, the passes' median middle depth)


def _cells_text(cells: Dict[int, Cell]) -> str:
    return ", ".join(f"{b}:{c[0] * 1000.0:.1f}us/row (tree {c[3]}, {_utc(c[2])})" for b, c in sorted(cells.items()))


def _live_cells() -> Dict[int, Cell]:
    """This boot's own depth bins with >= D_LIVE_MIN passes."""
    import statistics

    per: Dict[int, List[Tuple[float, float, float]]] = {}
    for t, d, r, ms in _DLIVE["passes"] or ():
        per.setdefault(_live_bin(d + r / 2.0), []).append((ms / r, t, d + r / 2.0))

    def price(b: int, v: List[Tuple[float, float, float]]) -> float:
        old = _DSTORE["cells"].get(b)
        return float(statistics.median_low([c[0] for c in v] + ([float(old[0])] * D_PRIOR_N if old is not None else [])))
    return {b: (price(b, v), len(v), max(c[1] for c in v), str(_DSTORE["tree"]), float(statistics.median([c[2] for c in v])))
            for b, v in per.items() if len(v) >= D_LIVE_MIN}


def _d_store_write(path: str, body: Dict[str, Any]) -> None:
    try:
        tmp = f"{path}.tmp{os.getpid()}"
        with open(tmp, "w") as f:
            json.dump(body, f)
        os.replace(tmp, path)
    except OSError as exc:
        if not _DSTORE.get("said_write"):
            _DSTORE["said_write"] = True
            _say(f"D live curve NOT kept for the next boot: {path}: {type(exc).__name__}: {str(exc)[:120]}")


def d_store_tick(now: float, wait: bool = False) -> bool:
    """Each scheduler round (a compare): a pass came since the last write and D_STORE_EVERY_S passed -> the cells (this boot's over the
    stored ones) to the store, by a writer thread. -> True when a write went out."""
    q = _DLIVE["passes"]
    if not q or not _DSTORE["path"] or now - _DSTORE["saved_t"] < D_STORE_EVERY_S:
        return False
    key = (len(q), q[-1][0])
    w = _DSTORE["writer"]
    if key == _DSTORE["saved_key"] or (w is not None and w.is_alive()):
        return False
    live = _live_cells()
    if not live:
        return False
    import statistics
    import threading

    _DSTORE.update(saved_key=key, saved_t=now)
    cells = dict(_DSTORE["cells"])
    cells.update(live)
    body = {"v": 1, "model": _DSTORE["model"], "tree": _DSTORE["tree"], "t": now, "utc": _utc(now),
            "width": int(statistics.median([r for _t, _d, r, _ms in list(q)[-16:]])),
            "cells": [[b, round(ms, 7), n, round(t, 3), tree, round(x, 1)] for b, (ms, n, t, tree, x) in sorted(cells.items())]}
    th = threading.Thread(target=_d_store_write, args=(_DSTORE["path"], body), name="pdv100-dlive-store", daemon=True)
    _DSTORE["writer"] = th
    th.start()
    if wait:
        th.join()
    return True


def note_d_pass(rows: int, ms: float, depth: int, now: Optional[float] = None) -> None:
    """One finished extend pass of D: its rows, its extend ms, the depth its largest request started at. Small passes (< 1024 rows) are
    no price of a prompt's chunk and stay out."""
    if not D_LIVE_ON or int(rows) < D_LIVE_ROWS_MIN or not float(ms) > 0.0:
        return
    from collections import deque

    q = _DLIVE["passes"]
    if q is None:
        q = _DLIVE["passes"] = deque(maxlen=512)
    q.append((float(time.time() if now is None else now), int(depth), int(rows), float(ms)))


def _live_bin(depth_mid: float) -> int:
    i = 0
    for k, b in enumerate(D_LIVE_BINS):
        if depth_mid >= b:
            i = k
    return D_LIVE_BINS[i]


def d_live_price(now: Optional[float] = None):
    """-> (fn(n, depth) -> seconds, source, the deepest bin) or None while no depth bin holds D_LIVE_MIN passes and the boot before left no
    curve (d_store_load). A bin's value: this boot's passes, else the boot before's. Rebuilt only when a pass came since the last build."""
    import statistics

    q = _DLIVE["passes"]
    stored: Dict[int, Cell] = _DSTORE["cells"]
    if not q and not stored:
        return None
    key = (len(q), q[-1][0]) if q else (0, 0.0)

    def age(src0: str, t_new: Optional[float]) -> str:
        return src0 if t_new is None else src0 + f", newest {max(0.0, (time.time() if now is None else now) - t_new):.0f} s ago"
    if _DLIVE["key"] == key and _DLIVE["built"] is not None:
        fn, src0, deepest, t_new = _DLIVE["built"]
        return fn, age(src0, t_new), deepest
    live = _live_cells() if q else {}
    old = {b: c for b, c in stored.items() if b not in live}
    cells = sorted((b, c[0], c[4]) for b, c in list(live.items()) + list(old.items()))
    if not cells:
        return None
    width = max(1, int(statistics.median([r for _t, _d, r, _ms in list(q)[-16:]])) if live else int(_DSTORE["width"] or 8192))
    # a bin's value stands at its passes' own median depth, not at its lower edge: linear from there to the next bin's (a deep bin of the boot
    # before must not reach down into the passes this boot measured)
    xs = [float(x) for _b, _m, x in cells]
    ys = [m for _b, m, _x in cells]

    def per_row(dm: float) -> float:
        if dm <= xs[0]:
            return ys[0]
        if dm >= xs[-1]:
            return ys[-1]
        for i in range(1, len(xs)):
            if dm <= xs[i]:
                w = (dm - xs[i - 1]) / (xs[i] - xs[i - 1])
                return ys[i - 1] + w * (ys[i] - ys[i - 1])
        return ys[-1]

    def fn(n_: int, d_: int) -> float:
        total, done, n_ = 0.0, 0, int(n_)
        while done < n_:
            piece = min(width, n_ - done)
            total += per_row(int(d_) + done + piece / 2.0) * piece
            done += piece
        return total / 1000.0

    deepest = int(cells[-1][0])
    if live:
        src0 = (f"D live: {sum(c[1] for c in live.values())} passes of this boot in {len(live)} depth bin(s) "
                f"[{', '.join(f'{b}:{live[b][0] * 1000.0:.1f}us/row' for b in sorted(live))}], width {width}")
        if old:
            src0 += f", the boot before for [{_cells_text(old)}]"
        t_new: Optional[float] = q[-1][0]
    else:
        src0, t_new = f"D's live curve of the boot before as the start value: {len(old)} depth bin(s) [{_cells_text(old)}], width {width}", None
    _DLIVE.update(key=key, built=(fn, src0, deepest, t_new))
    return fn, age(src0, t_new), deepest


def _tokens_ahead(sched, req) -> int:
    """What D has queued ahead of ``req``: the waiting prompts before it (their tokens beyond their cached prefix) and a chunked prefill's rest."""
    ahead = 0
    for r in list(getattr(sched, "waiting_queue", None) or []):
        if r is req:
            break
        _ids, _pre = getattr(r, "origin_input_ids", None), getattr(r, "prefix_indices", None)
        ahead += max(0, (0 if _ids is None else len(_ids)) - (0 if _pre is None else len(_pre)))
    cr = getattr(sched, "chunked_req", None)
    if cr is not None and cr is not req:
        _ids, _pre = getattr(cr, "origin_input_ids", None), getattr(cr, "prefix_indices", None)
        ahead += max(0, (0 if _ids is None else len(_ids)) - (0 if _pre is None else len(_pre)))
    return int(ahead)


def _next_pass(sched) -> Tuple[int, int]:
    """(rows, depth) of D's coming prefill pass: the running chunk's own rows (its request's equal parts), else the live pass width, else the
    server's chunk; the depth = what the chunked request has computed."""
    import statistics

    cr = getattr(sched, "chunked_req", None)
    pre = None if cr is None else getattr(cr, "prefix_indices", None)
    depth = 0 if pre is None else len(pre)
    ran = None if cr is None else cr.extend_range
    rows = 0 if ran is None else int(ran.length)
    if rows <= 0:
        q = list(_DLIVE["passes"] or ())[-16:]
        budget = int(getattr(getattr(sched, "server_args", None), "chunked_prefill_size", 0) or 0)
        rows = int(statistics.median([r for _t, _d, r, _ms in q])) if q else int(_DSTORE["width"] or 0)
        rows = min(rows or 8192, budget or 1 << 30)
    return rows, depth


def _free_seats(sched) -> Optional[int]:
    """The decode seats D could still give (the scheduler's own count), None when it does not say."""
    try:
        return max(0, int(sched.get_num_allocatable_reqs(_n_decoding(sched))))
    except Exception:  # noqa: BLE001
        return None


def d_wait(sched, req, u: int, dfn) -> Tuple[float, str]:
    """D's wait before ``req`` (``u`` positions to compute) is in a pass. -> (seconds, its rule for the F2 line).

    (plan 4 (b)): the wait was the price of ALL tokens ahead -- a request with 55 new tokens beside a 58k prompt
    waited "6.90 s" on paper and went to the V100 (back after 1.8 s), a 19-token one likewise ("9.03 s"). D takes a short
    request into the NEXT pass beside the long prompt (formhp_short_first: rows held back from the long prompt's chunk, first_chunk_pack
    before its first one; SCHEDULER_RULES R2 "kurz sofort auf D"): its wait is the pass that runs now, at most ONE pass -- by the picks' own
    rule (passes_until_ride), so F2 promises only what the admission does. What does not ride waits for everything ahead, as before."""
    ahead = _tokens_ahead(sched, req)
    if ahead <= 0:
        return 0.0, ""
    whole = float(dfn(ahead, 0))
    try:
        from flliper.srt import formhp_short_first as SF

        rows, depth = _next_pass(sched)
        n = SF.passes_until_ride(sched, req, int(u), rows)
        if n is not None:
            t = n * float(dfn(rows, depth))
            if t < whole:
                return t, (f" [rides D's {'next pass' if n == 1 else f'pass {n} from now'}, {rows} rows, beside the {ahead} tokens ahead ({whole:.2f} s)"
                           f"{'' if _free_seats(sched) != 0 else '; no free seat now -- the result of P would wait for one too'}]")
    except Exception:  # noqa: BLE001 -- no short-first in this build: the whole queue
        pass
    return whole, ""


def _n_decoding(sched) -> int:
    rb = getattr(sched, "running_batch", None)
    if rb is None:
        return 0
    reqs = getattr(rb, "reqs", None)
    if reqs is not None:
        return len(reqs)
    try:
        return 0 if rb.is_empty() else int(getattr(rb, "n", 1) or 1)
    except Exception:  # noqa: BLE001
        return 0


def _f2_to_p(sched, req, root: str, u: int, depth: int) -> bool:
    """F2's time comparison (above). True = P is the faster place. One line per decision (again when it changes, else every 10 s)."""
    tp, src_p = p_price(root, u)
    tp += F2_FIXED_S
    dfn, src_d = _d_price_now(int(u), int(depth))
    try:
        td = float(dfn(int(u), int(depth)))
        tw, ride = d_wait(sched, req, int(u), dfn)
    except Exception as exc:  # noqa: BLE001 -- no D price: the plain F2 (P while D is busy)
        _say(f"{F2_MARK} rid={getattr(req, 'rid', '?')} no D price ({type(exc).__name__}) -- P")
        return True
    n_dec = _n_decoding(sched)
    cost = tw + td + n_dec * td
    to_p = tp < cost
    _note("f2_to_p" if to_p else "f2_to_d")
    rid = str(getattr(req, "rid", "?"))
    dec, now = ("P" if to_p else "D"), time.time()
    last = _F2_SAID.get(rid)
    if last is None or last[0] != dec or now - last[1] >= 10.0:
        if len(_F2_SAID) > 4096:
            _F2_SAID.clear()
        _F2_SAID[rid] = (dec, now)
        _say(f"{F2_MARK} rid={rid} u={u} depth={depth}: t_p={tp:.2f} s ({src_p} + {F2_FIXED_S:.1f} fixed) vs D t_d_wait={tw:.2f}{ride} + t_d={td:.2f} "
             f"+ n_dec={n_dec} x t_d = {cost:.2f} s ({src_d}) -> {dec}")
    return to_p


def _rows_for(sched, want: int) -> Tuple[Optional[torch.Tensor], str]:
    """``want`` K/V rows of D's pool for a prompt the group computes -> (rows or None, how / why).

    A server that has run for a while holds cached conversations in its whole pool; free are the ~16k rows of its keeper (formhp_kvfree). The bare
    ``alloc`` here refused every longer prompt from then on: the group stood idle and D prefilled them beside its decode (1a35351800, 22.12.:
    "refused: no 62402 free KV rows", three prompts of 59 - 62k). Now what D's own prefill of this very prompt does
    (mem_cache/common.evict_from_tree_cache; the disk tier's restore, formhp_l3d): the least recently used prefixes nobody holds give up as many rows as
    the prompt takes -- the same eviction with everything it does for the disk tier, never a locked node -- so the keeper's free rows stay for D's next
    rounds. Called only after F2 chose the group. When even all of them would not be enough nothing is evicted: refused as before."""
    kv, tree = sched.token_to_kv_pool_allocator, sched.tree_cache
    new = kv.alloc(want)
    if new is not None:
        return new, ""
    from flliper.srt.mem_cache.base_prefix_cache import EvictParams

    size = getattr(tree, "deliverable_evictable_size", None) or tree.full_evictable_size
    free, can = int(kv.available_size()), int(size())
    if free + can < want:
        return None, f"free {free}, cached and held by nobody {can}"
    t0 = time.perf_counter()
    got = int(getattr(tree.evict(EvictParams(num_tokens=want)), "num_tokens_evicted", 0) or 0)
    ms = 1000.0 * (time.perf_counter() - t0)
    _note("rows_evicted", got)
    new = kv.alloc(want)
    if new is None:
        return None, f"free {free}, evicted {got} of {want} asked in {ms:.1f} ms"
    _note("made_room")
    return new, f"{got} rows of the least recently used prefixes evicted in {ms:.1f} ms, as D's own prefill of this prompt would (free before: {free})"


def maybe_divert(sched, req) -> bool:
    """F2: True = the request is the group's now (parked here); False = rank 0 prefills it as before. A prefix hit (a cached device prefix
    ending at a GDP anchor) goes as a PREFIX job: the node locked until the import, its index rows and anchor
    packed, P computes the rest."""
    root = group_dir()
    side = forced_side(req)
    if side == "D":
        _note("probe_on_d")
        return False
    if not root or not alive(root) or not (side is not None or _d_busy(sched, req)[0]):
        return False
    try:
        # line l3: while the disk tier looks the prefix up
        # or reads it back (FORMHP-L3D hold), the group does not compute what the disk may hold -- the request stays in D's queue; a miss
        # ends the hold within milliseconds and the next round's redivert takes it as before, a hit lands on the card first (a PREFIX job then)
        from flliper.srt import formhp_l3d as _l3d

        if _l3d.holds(req):
            _note("l3d_held")
            return False
    except Exception:  # noqa: BLE001 -- no disk tier: as before
        pass
    if held(root, side):                                  # the A/B instrument: D prefills it itself
        _note("held")
        return False
    if _ALARMED:                                          # degraded: a stage holds a given-back job's rows past HELD_MAX_S
        _note("degraded_refused")
        return False
    why, m = _eligible(sched, req)
    if why is not None:
        return False
    if (side == "R" and m is None) or (side == "F" and m is not None):
        if side == "R" or not _d_busy(sched, req)[0]:
            return False                                  # R: the fresh prompt is D's; F: what follows the first prompt goes by F2, as any request
        side = None
    ids = [int(t) for t in req.origin_input_ids]
    n = len(ids)
    p = 0 if m is None else len(m.device_indices)
    n_kv = claim_positions(n, bool(getattr(sched.tree_cache, "is_eagle", False)))
    if n_kv - p < 1:
        return False                                      # nothing for the group below the claim
    if side is not None:
        _note("probe_on_p")
        _say(f"{F2_MARK} rid={req.rid} u={n_kv - p} depth={p}: the prompt's own salt asks for the group (a probe, side {side}); no price compared -> P")
    elif F2_GATE and not _f2_to_p(sched, req, root, n_kv - p, p):
        return False                                      # D is the faster place for it (its line names the three times)
    node = None
    if p:
        node = m.last_device_node
        sched.tree_cache.inc_lock_ref(node)
    new, room = _rows_for(sched, n - p)
    if new is None:
        if node is not None:
            sched.tree_cache.dec_lock_ref(node)
        _note("refused")
        _say(f"divert rid={req.rid} refused: no {n - p} free KV rows ({room}) -- rank 0 prefills it")
        return False
    if room:
        _say(f"divert rid={req.rid} made room: {room}")
    rows = new.to(torch.int64) if not p else torch.cat([m.device_indices.to(torch.int64).to(new.device), new.to(torch.int64)])
    from flliper.srt import formhp_pdv100_kvshm as KVS

    idx = KVS._index_path(KVS.prefix()) if KVS.on() else ""
    w = int(os.environ.get("FLLIPER_FORMHP_MTP_RING_W", "32768") or 32768)
    extra = {"n_kv": int(n_kv)}
    try:
        if p:
            t0 = time.time()
            pkg = pack_prefix(Targets.of_scheduler(sched), m.device_indices.to(torch.int64), _anchor_of(node), prefix_path(root, str(req.rid)))
            extra.update(prefix=p, prefix_pkg=pkg)
            note_cost("prefix_pack_ms", 1000.0 * (time.time() - t0))
        job = post_job(root, str(req.rid), ids, rows, idx, w, extra)
    except Exception as exc:  # noqa: BLE001 -- the request is never lost: rank 0 prefills it
        sched.token_to_kv_pool_allocator.free(new)
        if node is not None:
            sched.tree_cache.dec_lock_ref(node)
        _say(f"divert rid={req.rid} refused: {type(exc).__name__}: {str(exc)[:160]} -- rank 0 prefills it")
        return False
    _PARKED[str(req.rid)] = Parked(req, rows, n, time.time(), job, prefix=p, node=node, n_kv=int(n_kv))
    _note("diverted")
    _say(f"divert rid={req.rid} tokens={n} prefix={p} ({_d_busy(sched, req)[1] or 'D busy'}): new rows {int(new[0])}..{int(new[-1])}, "
         f"job {os.path.basename(job)}")
    return True


def poll(sched) -> int:
    """Each scheduler round: parked requests whose packages are complete -> imported, adopted, re-queued; while D is free, F1 for the
    others (:func:`f1_check`). -> requests re-queued."""
    root0 = group_dir()
    if root0:
        try:
            _look(root0, time.time())
        except Exception:  # noqa: BLE001
            pass
        try:                                              # the live curve: the boot before's as this one's start, this one's for the next
            if not _DSTORE["tried"]:
                d_store_load(sched)
            d_store_tick(time.time())
        except Exception:  # noqa: BLE001 -- a price's start value, never the round's failure
            pass
    try:
        _release_held(sched)
    except Exception:  # noqa: BLE001 -- never stops the round
        pass
    try:
        redivert_waiting(sched)
    except Exception as exc:  # noqa: BLE001 -- never stops the round; named once in a while
        _say(f"redivert failed: {type(exc).__name__}: {str(exc)[:160]}")
    if not _PARKED:
        return 0
    try:
        take_back_unclaimed(sched)
    except Exception as exc:  # noqa: BLE001
        _say(f"take-back failed: {type(exc).__name__}: {str(exc)[:160]}")
    if not _PARKED:
        return 0
    try:
        f1_check(sched)
    except Exception as exc:  # noqa: BLE001 -- F1 never stops the import below
        _say(f"{F1_MARK} check failed: {type(exc).__name__}: {str(exc)[:200]}")
    root = group_dir()
    timeout = float(os.environ.get(ENV_TIMEOUT, "1800") or 1800)
    done = 0
    for rid, p in list(_PARKED.items()):
        paths = [package_path(root, rid, s) for s in STAGES]
        failed = [failure_path(root, rid, s) for s in STAGES if os.path.exists(failure_path(root, rid, s))]
        if failed:
            with open(failed[0]) as f:
                why = f.read()[:200]
            for x in failed + [x for x in paths if os.path.exists(x)]:
                try:
                    os.unlink(x)
                except OSError:
                    pass
            _fallback(sched, rid, p, f"the group failed: {why}")
            done += 1
            continue
        if not all(os.path.exists(x) for x in paths):
            if time.time() - p.t_post > timeout:
                _fallback(sched, rid, p, f"no packages after {timeout:.0f} s")
                done += 1
            continue
        try:
            from flliper.srt import formhp_pdv100_handoff as HO

            views, blocks, n_kvs = {}, [], []
            try:
                for x in paths:
                    blk, hdr, v = HO.open_package(x)
                    blocks.append(blk)
                    views.update(v)
                    n_kvs.append(int(hdr.get("n_kv", p.computed())))
            except HO.HandoffError:                       # not complete yet (an old writer without the rename): the next round
                for blk in blocks:
                    blk.release()
                continue
            if len(set(n_kvs)) != 1 or not 0 < n_kvs[0] <= p.computed():
                for blk in blocks:
                    blk.release()
                raise RuntimeError(f"the stages' packages cover {n_kvs} positions of {p.computed()}")
            n_kv = n_kvs[0]                               # < the job's: the group stopped early (user F1), rank 0 prefills the rest
            t0 = time.time()
            res = import_state(Targets.of_scheduler(sched), views, p.rows, n_kv, [int(t) for t in p.req.origin_input_ids],
                               bool(getattr(sched.tree_cache, "is_eagle", False)), prefix=p.prefix, extra_key=getattr(p.req, "extra_key", None))
            _unlock(sched, p)
            note_cost("import_ms", 1000.0 * (time.time() - t0))       # F1's hand-over post: measured on every adopt
            if "mtp.hidden" in views:
                attach_mtp(p.req, views["mtp.hidden"].clone(), n_kv, [int(t) for t in p.req.origin_input_ids])
            for blk in blocks:
                blk.release()
            for x in paths + [stop_path(root, rid), prefix_path(root, rid)] + [progress_path(root, rid, s) for s in STAGES] + \
                     [end_path(root, rid, s) for s in STAGES]:
                try:
                    os.unlink(x)
                except OSError:
                    pass
            a_ms = int(1000 * (time.time() - t0))
            pub = _read_json(os.path.join(root, "running", os.path.basename(p.job))) or {}
            q_ms = int(1000 * max(0.0, float(pub.get("t_claim") or 0.0) - p.t_post)) if pub.get("t_claim") else -1
            if q_ms >= 0:                                 # Each job's wait in the P queue (divert -> stage 1's claim)
                _note("queue_wait_ms_sum", q_ms)
                _note("queue_waits", 1)
            _note("adopted")
            _note("tokens_adopted", int(n_kv - p.prefix))
            _note("adopt_ms_sum", a_ms)
            _LAST.clear()
            _LAST.update(rid=str(rid), tokens=int(p.n), adopt_ms=a_ms, total_ms=int(1000 * (time.time() - p.t_post)),
                         rest_on_rank0=int(p.n - n_kv))
            _say(f"adopt rid={rid}: {res.adopted} token(s) as device prefix in {1000 * (time.time() - t0):.0f} ms, "
                 f"{time.time() - p.t_post:.1f} s after the divert" + (f" (P queue {q_ms / 1000.0:.1f} s)" if q_ms >= 0 else "")
                 + f", rank 0 forwards the last {p.n - n_kv} token(s)"
                 + (" (stopped early, user F1)" if n_kv < p.computed() else "") + " -- re-queued")
        except Exception as exc:  # noqa: BLE001 -- the request is never lost: back to rank 0's own prefill
            _fallback(sched, rid, p, f"import failed: {type(exc).__name__}: {str(exc)[:200]}",
                      free_rows=not getattr(exc, "rows_given_back", False))
            done += 1
            continue
        del _PARKED[rid]
        _ENDED[0] += 1
        sched.waiting_queue.append(p.req)
        done += 1
    return done


# ---------------------------------------------------------------------------------------------------------------------------------------
# F1 (through):
# once D is free, per parked job T_P (P's rest) against T_D (the hand-over + the rest's prefill on D); hand over only when T_D < T_P.
# The hand-over's parts are MEASURED (main): P's
# pipeline draining to the stop boundary (this job's own measured rate), the import of rows + states and the adopt (every adopt measures
# them), the MTP fill (every fill measures it). D's price for the rest: the operation's own prefill price (``D_PRICE``, set by the
# scheduler side from its online fit); without it no hand-over (named) -- F1 is by measurement only.
# ---------------------------------------------------------------------------------------------------------------------------------------
F1_MARK = "PDV100 F1"
F1_EVERY_S = 0.5
# (pd55): F1 at a boot's FIRST job -- nothing measured yet decided "finish_on_p" and the 58k needle sat 29.4 s on P
# where D needs ~10 s. Start values until the first measurement: the hand-over's import / adopt and the drafter fill (today's
# adopts: 172-303 ms, the fill ~34 ms) and, without D's curve file, D's prefill rate (today's cold 58872-token prompt on D: ~5.9k tok/s);
# every measured value replaces its start value at once (the median of the measured ones), the F1 line names a start value used
F1_IMPORT_MS_PRIOR = float(os.environ.get("FLLIPER_PDV100_F1_IMPORT_MS", "300") or 300)
F1_MTP_MS_PRIOR = float(os.environ.get("FLLIPER_PDV100_F1_MTP_MS", "40") or 40)
F1_D_TOKS_PRIOR = float(os.environ.get("FLLIPER_PDV100_F1_D_TOKS", "5900") or 5900)
_COST: Dict[str, Any] = {}
_F1_SEEN: Dict[str, float] = {}
_F1_SAID: Dict[str, Any] = {}
#: seconds D needs for ``n`` new tokens at depth ``d`` (the operation's prefill price); None = not measured yet
D_PRICE: Optional[Any] = None


ENV_DCURVE = "FLLIPER_PDV100_DCURVE"


def load_d_price(path: str):
    """D's prefill price from a measured curve file (karte/pdv100/dcurve_build.py: the operation's own 'Prefill rank batch' lines, (depth,
    new tokens) -> gpu ms of one forward) through the existing (d, n) model (pdflip.x_curves.request_ms: a request summed chunk by chunk,
    each at its own depth). Only rows that measured a whole chunk (n >= chunk_tokens) are kept -- a row above its
    measured n is flat at its edge and would price a chunk at a fragment's cost. -> fn(n, depth) -> seconds, or None."""
    from flliper.srt.pdflip import x_curves as XC

    with open(path) as f:
        d = json.load(f)
    c = int(d.get("chunk_tokens", 0) or 0)
    rows = tuple(XC.CurveRow(depth=int(r["depth"]), n=tuple(int(x) for x in r["n"]), ms=tuple(float(x) for x in r["ms"]))
                 for r in d["rows"] if max(int(x) for x in r["n"]) >= c)
    if not rows:
        return None
    curve = XC.PrefillCurve(rows=rows, chunk_tokens=c, instrument=str(d.get("instrument", "")))
    _say(f"{F1_MARK} D price from {path}: {len(rows)} depth row(s) {[r.depth for r in rows]}, chunk {c} ({curve.instrument[:80]})")
    return lambda n, depth: XC.request_ms(curve, depth=float(depth), n=float(n)) / 1000.0


def note_cost(kind: str, ms: float) -> None:
    """A measured hand-over part (import_ms incl. the adopt, mtp_ms): the last 32 kept, their median is the planner's post."""
    from collections import deque

    _COST.setdefault(kind, deque(maxlen=32)).append(float(ms))


def cost_ms(kind: str) -> Optional[float]:
    v = sorted(_COST.get(kind) or [])
    return v[len(v) // 2] if v else None


def _read_json(path: str) -> Optional[Dict[str, Any]]:
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def f1_verdict(n_kv: int, chunk: int, s1_done: int, s2_done: int, s2_s: float, plan_s: Optional[float], elapsed_s: float,
               d_price, costs: Dict[str, Optional[float]], prefix: int = 0, n: Optional[int] = None) -> Dict[str, Any]:
    """One F1 decision (pure). -> {t_p, t_d, handover_ms, at, decision, why}. The stop boundary: the first chunk boundary after the
    chunk stage 1 computes now; T_P from this job's measured rate (stage 2's positions over its seconds) or, before its first chunk,
    the plan's rest; the drain = stage 2 reaching the boundary at that rate."""
    from flliper.srt.formhp_pdv100_proc import chunk_bounds

    pre = int(prefix)
    bounds = [pre + x for x in chunk_bounds(int(n_kv) - pre, int(chunk))]     # a prefix job's chunks start at its prefix
    s1_done, s2_done = max(int(s1_done), pre), max(int(s2_done), pre)
    nxt = [b for b in bounds if b > int(s1_done)]
    at = nxt[0] if nxt else int(n_kv)
    out: Dict[str, Any] = {"at": at, "t_p": None, "t_d": None, "handover_ms": None, "decision": "finish_on_p", "why": ""}
    if s2_done > pre and s2_s > 0:
        rate = (s2_done - pre) / s2_s
        t_p = (n_kv - s2_done) / rate
        drain = max(0.0, (at - s2_done) / rate)
    elif plan_s is not None:
        rate = None
        t_p = max(0.0, float(plan_s) - float(elapsed_s))
        drain = t_p * ((at - pre) / max(1, n_kv - pre))
    else:
        out["why"] = "no measured progress and no plan"
        return out
    out["t_p"] = t_p
    if at >= n_kv:
        out["why"] = "the job's last chunk is running: nothing to hand over"
        return out
    rest = (int(n) if n is not None else int(n_kv) + 1) - at    # D prefills [at, N): the tokens below the claim too
    d_s = d_price(rest, at) if d_price is not None else None
    if d_s is None:
        out["why"] = "no measured D price (F1 only by measurement)"
        return out
    if costs.get("import_ms") is None:
        out["why"] = "the import / adopt not measured yet"
        return out
    hand = drain * 1000.0 + float(costs["import_ms"]) + float(costs.get("mtp_ms") or 0.0)
    out["handover_ms"] = hand
    out["t_d"] = hand / 1000.0 + float(d_s)
    out["decision"] = "hand_to_d" if out["t_d"] < t_p else "finish_on_p"
    out["why"] = f"drain {drain:.2f} s + import {costs['import_ms']:.0f} ms + mtp {float(costs.get('mtp_ms') or 0):.0f} ms + D {d_s:.2f} s"
    return out


def f1_check(sched) -> int:
    """Each scheduler round while D is free: F1 for every parked job not yet decided to stop. -> stops requested."""
    global D_PRICE
    if not _PARKED or _d_decoding(sched):
        return 0
    root = group_dir()
    now = time.time()
    stops = 0
    for rid, p in list(_PARKED.items()):
        if now - _F1_SEEN.get(rid, 0.0) < F1_EVERY_S or os.path.exists(stop_path(root, rid)):
            continue
        if forced_side(p.req) is not None:                     # a probe's job is computed to its end by the group
            continue
        _F1_SEEN[rid] = now
        pub = _read_json(os.path.join(root, "running", os.path.basename(p.job))) or {}
        if not pub.get("chunk"):
            continue                                           # stage 1 has not published its plan yet
        g1 = _read_json(progress_path(root, rid, "s1")) or {}
        g2 = _read_json(progress_path(root, rid, "s2")) or {}
        # D's price as F2 reads it -- the live price of this boot's passes, the file only as the start value (named)
        price, src_d = _d_price_now(int(p.n), 0)
        imp, mtp, prior = cost_ms("import_ms"), cost_ms("mtp_ms"), []
        if imp is None and F1_IMPORT_MS_PRIOR > 0:
            imp = F1_IMPORT_MS_PRIOR
            prior.append(f"import {imp:.0f} ms")
        if mtp is None and F1_MTP_MS_PRIOR > 0:
            mtp = F1_MTP_MS_PRIOR
            prior.append(f"mtp {mtp:.0f} ms")
        if " tok/s start value" in src_d:
            prior.append(src_d.split(" start value")[0])               # "D 5900 tok/s", as the start values were always named
        v = f1_verdict(p.computed(), int(pub["chunk"]), int(g1.get("done", 0)), int(g2.get("done", 0)), float(g2.get("s", 0.0)),
                       pub.get("plan_s"), now - float(pub.get("t_claim") or p.t_post), price,
                       {"import_ms": imp, "mtp_ms": mtp}, prefix=int(pub.get("prefix", 0) or 0), n=int(p.n))
        if prior and v.get("handover_ms") is not None:
            v["why"] += " [start values: " + ", ".join(prior) + "]"
        v["why"] += f" [D price: {src_d}]"
        key = (v["decision"], v["why"].split(" ")[0])
        last = _F1_SAID.get(rid)
        if last is None or last[0] != key or now - last[1] >= 15.0 or v["decision"] == "hand_to_d":
            _F1_SAID[rid] = (key, now)
            _say(f"{F1_MARK} rid={rid} t_p={'-' if v['t_p'] is None else round(v['t_p'], 2)} t_d={'-' if v['t_d'] is None else round(v['t_d'], 2)} "
                 f"handover_ms={'-' if v['handover_ms'] is None else round(v['handover_ms'])} at={v['at']} decision={v['decision']} ({v['why']})")
        _note("f1_hand_to_d" if v["decision"] == "hand_to_d" else "f1_finish_on_p")
        if v["decision"] == "hand_to_d":
            with open(stop_path(root, rid) + ".tmp", "w") as f:
                json.dump({"at": int(v["at"])}, f)
            os.replace(stop_path(root, rid) + ".tmp", stop_path(root, rid))
            stops += 1
    return stops


def _unlock(sched, p: Parked) -> None:
    """A prefix job's node lock goes after its insert (or its fallback) -- once."""
    if p.node is not None:
        try:
            sched.tree_cache.dec_lock_ref(p.node)
        finally:
            p.node = None


def _release_held(sched, now: Optional[float] = None, force: bool = False) -> int:
    """Given-back jobs' rows freed once EACH stage is through with them: its end mark (written after its card is synchronised), or the
    death certificate of the very process that was running when the rows were held (stage-dead-<stage>-<pid>.json, by the supervisor);
    a stage that never ran (no alive file) cannot write. NEVER on a heartbeat's age alone (a process with a stale heartbeat may still
    write). Past HELD_MAX_S: the alarm and the kill request (see HELD_MAX_S). At most once a second unless ``force``.
    -> jobs whose rows were freed."""
    t = time.time() if now is None else now
    if not _HELD or (not force and t - _HELD_T[0] < 1.0):
        return 0
    _HELD_T[0] = t
    root = group_dir()
    done = 0
    for rid, (rows, since, pids) in list(_HELD.items()):
        missing = []
        for s_ in STAGES:
            if not root:
                continue
            if os.path.exists(end_path(root, rid, s_)):
                continue
            pid = pids.get(s_)
            if pid is not None and os.path.exists(stage_dead_path(root, s_, pid)):
                continue
            if pid is None and not os.path.exists(os.path.join(root, f"alive.{s_}")):
                continue                                       # no stage there when the rows were held
            missing.append((s_, pid))
        if not missing:
            try:
                sched.token_to_kv_pool_allocator.free(rows)
            except Exception:  # noqa: BLE001
                pass
            _HELD.pop(rid, None)
            _ENDED[0] += 1
            if _ALARMED.pop(rid, None) is not None:
                _say(f"HELD rows of rid={rid} freed after {t - since:.0f} s: every stage through (end mark / death certificate)")
            if root:
                for s_ in STAGES:
                    try:
                        os.unlink(end_path(root, rid, s_))
                    except OSError:
                        pass
            done += 1
            continue
        if t - since > HELD_MAX_S and t - _ALARMED.get(rid, 0.0) >= HELD_ALARM_EVERY_S:
            _ALARMED[rid] = t
            _note("held_alarms")
            asked = []
            for s_, pid in missing:
                if pid is None or not root:
                    continue
                kp = kill_path(root, s_)
                if not os.path.exists(kp):
                    try:
                        with open(kp + ".tmp", "w") as fh:
                            json.dump({"stage": s_, "pid": int(pid), "rid": str(rid), "t": round(t, 3),
                                       "why": f"held {int(t - since)} s without its end mark"}, fh)
                        os.replace(kp + ".tmp", kp)
                        asked.append(f"{s_} pid {pid}")
                    except OSError:
                        pass
            _say(f"HELD ALARM rid={rid}: its rows held {t - since:.0f} s, stage(s) {', '.join(f'{x} (pid {p})' for x, p in missing)} alive "
                 f"without the end mark -- NOT freed (correctness first); the group is degraded (no divert); kill requested: "
                 f"{', '.join(asked) if asked else 'none (no pid known / already asked)'}")
    return done


def _fallback(sched, rid: str, p: Parked, why: str, free_rows: bool = True, unstarted: bool = False) -> None:
    if unstarted:                                         # no stage had it: its rows are nobody else's -- freed at once
        try:
            sched.token_to_kv_pool_allocator.free(p.rows[p.prefix:])
        except Exception:  # noqa: BLE001
            pass
        free_rows = False
    else:
        _note("fallbacks")
    if free_rows:
        # candidate aaeae2c6f2 21.12.: a stage may still be computing the job (until its next chunk) and writes K / V into the job's rows of
        # the host copy -- freed at once, rank 0 could hand them to another request first. Held until both stages are through.
        root_ = group_dir()
        _HELD[rid] = (p.rows[p.prefix:], time.time(), {s_: (_stage_pid(root_, s_) if root_ else None) for s_ in STAGES})
        _release_held(sched, force=True)
    try:
        _unlock(sched, p)
    except Exception:  # noqa: BLE001
        pass
    root = group_dir()
    try:
        os.unlink(prefix_path(root, rid))
    except OSError:
        pass
    if root:
        try:                                              # the stages stop it at their next chunk, write no package
            with open(dead_path(root, rid), "w") as fh:
                fh.write(f"{rid}\n{why[:300]}\n")
        except OSError:
            pass
    _PARKED.pop(rid, None)
    _ENDED[0] += 1
    try:
        p.req._pdv100_fell_back = True                    # a probe's salt does not send it round in circles
    except Exception:  # noqa: BLE001
        pass
    sched.waiting_queue.append(p.req)
    _say(f"FALLBACK rid={rid}: {why} -- rows given back, rank 0 prefills it")


# ---------------------------------------------------------------------------------------------------------------------------------------
# MTP v1
# ---------------------------------------------------------------------------------------------------------------------------------------
ATTR_MTP = "_pdv100_mtp"
_MTP_SAID = False


def attach_mtp(req, hidden: torch.Tensor, n_kv: int, tokens: Sequence[int]) -> None:
    """At the import: the request carries the package's last hidden states (positions [n_kv - W, n_kv)) and the tokens after them -- its
    first draft extend fills the drafter's ring from them (:func:`mtp_fill`)."""
    w = int(hidden.shape[0])
    first = int(n_kv) - w
    nxt = torch.tensor([int(t) for t in tokens[first + 1:n_kv + 1]], dtype=torch.int64)
    setattr(req, ATTR_MTP, (hidden, first, nxt))


def mtp_fill(ring, mtp_model, req, seat: int) -> int:
    """The drafter's ring cells of the request's last W prompt positions from the P group's hidden states -- what the MTP block's own
    draft extend writes there (models/mistral_large_5.ring_mix: k = x wk, v = x wv of attn_norm(fuse(embed(token p + 1), hidden_p)),
    with the block's own projections, the model's F (MXFP8 as rank 0 computes it)) -- and the seat's ring valid from the first of them.
    Call it after the extend's note_prefill (which starts a new seat at the extend's prefix). -> cells written (0: nothing carried)."""
    pkg = getattr(req, ATTR_MTP, None)
    if pkg is None or ring is None:
        return 0
    from flliper.srt.models import mistral_large_5 as M

    global _MTP_SAID
    if not _MTP_SAID:                                # The drafter module by its type name, once a process
        _MTP_SAID = True
        _say(f"mtp_fill: drafter module {type(mtp_model).__module__}.{type(mtp_model).__name__}, head "
             f"{type(getattr(mtp_model, 'head', None)).__name__}, ring window {getattr(getattr(ring, 'geo', None), 'window', '?')}")

    t_fill = time.time()
    hidden, first, nxt = pkg
    head = mtp_model.head
    dev = head.attn_norm.device
    dt = head.dtype_
    ids = M.draft_embed_ids(nxt.to(dev), int(mtp_model.embed_tokens.shape[0]), getattr(mtp_model.config, "image_token_id", None))
    emb = mtp_model.embed_tokens[ids].to(device=dev, dtype=dt)
    x0 = head.fuse(emb, hidden.to(device=dev, dtype=dt))
    xn = M._rms(x0, head.attn_norm, head.eps, dt)
    k = M.F.linear(xn, head.mixer.wk)
    v = M.F.linear(xn, head.mixer.wv)
    n = int(k.shape[0])
    hd = int(head.mixer.hd)
    pos = torch.arange(first, first + n, dtype=torch.int64, device=ring.k.device)
    seat_t = torch.full((n,), int(seat), dtype=torch.int64, device=ring.k.device)
    ring.write(seat_t, pos, k.reshape(n, -1, hd).to(ring.k.device), v.reshape(n, -1, hd).to(ring.k.device))
    ring.reset(int(seat), int(first))
    delattr(req, ATTR_MTP)
    note_cost("mtp_ms", 1000.0 * (time.time() - t_fill))        # F1's hand-over post: measured on every fill
    return n
