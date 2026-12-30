#!/usr/bin/env python3
"""Boot state as file instead of log line: the ONE write code (IPC §2.2).

Format: $FLLIPER_RIG_ROOT/gpu-arb/docs/IPC-STATE-PLAN-0928.md §2.2
(state.json `pdflip.state/1`, events.jsonl `pdflip.event/1`, rc table).

This code lives in the tree (python/flliper/srt/pdflip/state_file.py) and as a byte-
identical host copy in $FLLIPER_RIG_ROOT/gpu-arb/docker/acc_state.py (27B acceptance A1b);
test_pdflip_state_file_0928 compares both. Stdlib only: the host calls it with
bare python3, the launcher imports it.

Writers (A1c, field ownership): `host` (host_acceptance_v2.sh + heartbeat
loop), `launcher` (pdflip launcher in the container), `front` (phase 2). Each
only sets its own fields and states; transitions only run forward (except
serving ⇄ flipping), terminal stays terminal, `dead` beats every non-
terminal state. One lock for all: flock on <boot_id>/.lock (A1a;
the same kernel under the bind mount).

Writing: read-modify-write under the lock, tmp + fsync + rename.
events.jsonl: one write() per line with O_APPEND, < 4 KiB (otherwise
detail_full stands in cause-<seq>.txt and the event refers to it).

  state_file.py init   --root R --boot-id B --kind boot|d2|dry [--field k=v ...]
  state_file.py set    --dir D [--writer host|launcher|front] [--state S] [--if-state a,b]
                              [--cause-code C --cause-origin O --cause-detail T [--cause-group G]]
                              [--field k=v] [--json k=JSON]
  state_file.py event  --dir D --type T [--json data=JSON]
  state_file.py beat   --dir D [--container NAME] [--front-json JSON]
  state_file.py dead   --dir D --container NAME [--code C]
  state_file.py finish --dir D
  state_file.py rc     --dir D
  state_file.py get    --dir D [--key a.b]
  state_file.py new-boot-id --prefix P --kind K
  state_file.py deadman --dir D --tier T --name N [--group G] --detail T     (phase 2, guard)
  state_file.py progress-check --dir D --memo F [--stall-s S]              (deadman guard PROGRESS-STALL)
  state_file.py health  --dir D                                             (phase 2, healthcheck)

Phase 2 (27B consumer, IPC-VERBRAUCHER-27B A4/W1): the deadman writes its
verdict as event `deadman_verdict` plus stop_request.json directly here (no
text hop deadman -> .out -> arm -> acceptance log anymore); the Docker
healthcheck decides `health` from the state instead of from a hardcoded list
of death patterns.
"""
import argparse
import contextlib
import datetime as _dt
import fcntl
import json
import re
import os
import secrets
import subprocess
import sys
import time
from typing import Optional

STATE_SCHEMA = "pdflip.state/1"
EVENT_SCHEMA = "pdflip.event/1"
STATES = ("preflight", "refused_preflight", "launching", "loading", "ready",
          "serving", "flipping", "stopping", "stopped_clean", "dead")
TERMINAL = ("refused_preflight", "stopped_clean", "dead")
#: a vanished container in these states is a DEATH (stopping = intended)
LIVE = ("launching", "loading", "ready", "serving", "flipping")
#: Rank per non-terminal state: a transition only to equal or higher
#: Rank (serving ⇄ flipping share one). dead beats all non-terminals,
#: refused_preflight only from preflight, stopped_clean only from stopping.
ORDER = {"preflight": 0, "launching": 1, "loading": 2, "ready": 3,
         "serving": 4, "flipping": 4, "stopping": 5}
KINDS = ("dry", "d2", "boot")
#: §2.2 origin-Enum; `host` (the acceptance script itself) from the 27B acceptance A2
ORIGINS = ("preflight", "launcher", "rank", "front", "deadman", "operator", "container_exit", "oom", "host")
#: stopping-/stopped_clean reasons (cause.code, origin operator); stopped_clean carries cause.rc = 0 (A3)
STOP_REASONS = ("stop_file", "operator", "window_end", "max_deaths", "probes_done", "d2_done")
#: `deadman` (phase 2): heartbeat, event deadman_verdict and stop_request.json; since 30.09. exactly one
#: field, `progress` (guard PROGRESS-STALL) -- no states
WRITERS = ("host", "launcher", "front", "deadman", "rank")
#: A1c field ownership: topmost field per writer (heartbeat.<name> writes for itself each).
#: An entry with a point owns only this subtree: ``launch`` shares Host
#: (launch.container) and launcher (launch.front), start flags in rigdash.
OWNED_FIELDS = {
    "host": ("tag", "line", "rev", "image", "image_id", "container", "profile", "gpuq_id", "front",
             "launch.container"),
    "launcher": ("groups", "invariants", "launch.front"),
    "front": ("front",),
    #: PROGRESS-STALL (30.09.): the verdict of deadman latch no. 4, a field of its own, not a state
    "deadman": ("progress",),
    #: 30.09. RANK-DEATH: a rank owns no field -- only its own death
    "rank": (),
}
#: A1c state ownership
OWNED_STATES = {
    "host": ("preflight", "refused_preflight", "launching", "loading", "serving", "flipping",
             "stopping", "stopped_clean", "dead"),
    "launcher": ("loading", "ready", "dead"),
    "front": ("serving", "flipping"),
    "deadman": (),
    "rank": ("dead",),
}
#: A1c: a `dead` of the launcher carries only these origins (host: container exit, OOM, watchdog, host)
LAUNCHER_DEAD_ORIGINS = ("launcher", "rank")
#: heartbeat name per writer (H3: the names are open, ranks write "<G>.tp<t>pp<p>")
HEARTBEAT_NAME = {"host": "host_acceptance", "launcher": "launcher", "front": "front", "deadman": "deadman",
                  "rank": "rank"}
#: Consumer rule §2.2: heartbeat older than that = suspicious
HEARTBEAT_STALE_S = 30.0
#: From backward compatibility: the host writer always had to have exactly these fields
SETTABLE = OWNED_FIELDS["host"]
EVENT_MAX = 4000

#: rc table (IPC-STATE-PLAN §2.2, binding); also stands in cause.rc
RC_OK = 0
RC_HOST_ABORT = 1
RC_USAGE = 2
RC_SEED_NEEDED = 10
RC_REFUSED_PREFLIGHT = 20
RC_DEAD_BEFORE_SERVING = 21
RC_LOAD_TIMEOUT = 22
RC_DEAD_AFTER_SERVING = 23
RC_STOPPED_BY_WATCHER = 24
#: rc, that are a DEATH (only with kind=boot does a death count, H2)
RC_DEATH = (RC_HOST_ABORT, RC_DEAD_BEFORE_SERVING, RC_LOAD_TIMEOUT, RC_DEAD_AFTER_SERVING, RC_STOPPED_BY_WATCHER)


class StateFileError(SystemExit):
    """A call that violates the format or the field/state property."""


def _now() -> float:
    return round(time.time(), 3)


def _path(d: str) -> str:
    return os.path.join(d, "state.json")


def read(d: str) -> dict:
    try:
        with open(_path(d)) as f:
            st = json.load(f)
    except FileNotFoundError:
        return {}
    if st.get("schema") != STATE_SCHEMA:
        raise StateFileError(f"state_file: {_path(d)} has schema {st.get('schema')!r}, expected {STATE_SCHEMA}")
    return st


def events(d: str) -> list:
    try:
        with open(os.path.join(d, "events.jsonl")) as f:
            return [json.loads(x) for x in f if x.strip()]
    except FileNotFoundError:
        return []


def served(d: str) -> bool:
    return any(e.get("type") == "lifecycle" and (e.get("data") or {}).get("state") == "serving" for e in events(d))


def counts_as_death(st: dict) -> bool:
    """H2: MAX_DEATHS only counts `dead` of a kind=boot. A dead in d2/dry is a
    red dry run, refused_preflight is never a death."""
    return st.get("kind") == "boot" and (st.get("lifecycle") or {}).get("state") == "dead"


def may_transition(cur: str, new: str) -> bool:
    """Only forward; terminal stays terminal; dead beats every non-terminal state."""
    if cur in TERMINAL or new == cur:
        return False
    if new == "dead":
        return True
    if new == "refused_preflight":
        return cur == "preflight"
    if new == "stopped_clean":
        return cur == "stopping"
    return ORDER.get(new, -1) >= ORDER.get(cur, 99)


def _atomic_write(path: str, obj: dict) -> None:
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    dfd = os.open(os.path.dirname(path) or ".", os.O_RDONLY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)


def write_json_atomic(path: str, obj: dict) -> None:
    """For side files of the boot directory (stop_request.json, A5)."""
    _atomic_write(path, obj)


@contextlib.contextmanager
def _locked(d: str):
    os.makedirs(d, exist_ok=True)
    fd = os.open(os.path.join(d, ".lock"), os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def _event(d: str, st: dict, typ: str, *, group=None, rank=None, code=None, data=None) -> None:
    ev = {"schema": EVENT_SCHEMA, "seq": st["seq"], "ts": _now(), "boot_id": st["boot_id"], "type": typ,
          "group": group, "rank": rank, "code": code, "data": data or {}}
    line = json.dumps(ev, sort_keys=True)
    if len(line.encode()) > EVENT_MAX:   # §2.2: detail_full > 4 KiB in die Nebendatei
        cause = dict((ev["data"].get("cause") or {}))
        side = f"cause-{st['seq']}.txt"
        with open(os.path.join(d, side), "w") as f:
            f.write(str(cause.get("detail_full") or ""))
        cause["detail_full"] = {"file": side}
        ev["data"] = dict(ev["data"], cause=cause)
        line = json.dumps(ev, sort_keys=True)[:EVENT_MAX]
    fd = os.open(os.path.join(d, "events.jsonl"), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        os.write(fd, (line + "\n").encode())
    finally:
        os.close(fd)


def _in_container() -> bool:
    return os.path.exists("/.dockerenv")


def _heartbeat(st: dict, writer: str = "host", container=None) -> None:
    """A4: one entry per {pid, ts, seq, container, host_pid}. `pid` in the namespace of the
    writer; a host reader checks `host_pid` (kill -0) or `container`
    (docker inspect .State.Running), never a container PID."""
    hb = st.setdefault("heartbeat", {})
    name = HEARTBEAT_NAME[writer]
    me = hb.get(name) or {"seq": 0}
    if writer == "host":
        pid = int(os.environ.get("ACC_WRITER_PID") or os.getppid())
    elif writer == "deadman":
        pid = int(os.environ.get("PDFLIP_WRITER_PID") or os.getppid())   # the deadman shell, not this python
    else:
        pid = os.getpid()
    inside = _in_container()
    host_pid = int(os.environ["PDFLIP_HOST_PID"]) if os.environ.get("PDFLIP_HOST_PID") else (None if inside else pid)
    if container is None:
        container = os.environ.get("PDFLIP_CONTAINER") or (os.environ.get("HOSTNAME") if inside else None) \
            or me.get("container")
    hb[name] = {"pid": pid, "ts": _now(), "seq": int(me.get("seq", 0)) + 1,
                "container": container, "host_pid": host_pid}


def heartbeat_verdict(entry: dict, now=None, *, container_running=None, pid_alive=None) -> str:
    """Consumer rule §2.2/A4: `alive` | `unknown` (hung) | `dead`. Fresh = alive.
    Stale and the process verifiably gone (container not Running or host_pid
    dead) = dead; stale without this proof = unknown. Never `alive` from silence."""
    now = time.time() if now is None else now
    if entry and now - float(entry.get("ts") or 0) <= HEARTBEAT_STALE_S:
        return "alive"
    gone = container_running is False or pid_alive is False
    return "dead" if gone else "unknown"


def make_cause(code, origin, detail="", *, group=None, rank=None, name=None, exception_type=None,
               log_ref=None, rc=None) -> dict:
    if origin not in ORIGINS:
        raise StateFileError(f"state_file: origin {origin!r} (erlaubt: {', '.join(ORIGINS)})")
    return {"code": code, "name": name, "origin": origin, "group": group, "rank": rank,
            "exception_type": exception_type, "detail_full": detail, "log_ref": log_ref, "rc": rc}


def owns(writer: str, key: str) -> bool:
    """``key`` (dotted path) lies in a field that ``writer`` owns."""
    return any(key == o or key.startswith(o + ".") for o in OWNED_FIELDS.get(writer, ()))


def _check_owner(writer: str, state, cause, fields) -> None:
    if writer not in WRITERS:
        raise StateFileError(f"state_file: writer {writer!r} (allowed: {', '.join(WRITERS)})")
    if state is not None and state not in OWNED_STATES[writer]:
        raise StateFileError(f"state_file: state {state!r} does not belong to writer {writer!r}")
    for k in (fields or {}):
        if not owns(writer, k):
            raise StateFileError(f"state_file: field {k!r} does not belong to {STATE_SCHEMA}/{writer} "
                                 f"(erlaubt: {', '.join(OWNED_FIELDS[writer])})")
    if writer == "launcher" and state == "dead" and (cause or {}).get("origin") not in LAUNCHER_DEAD_ORIGINS:
        raise StateFileError(f"state_file: dead des Launchers requires origin in {LAUNCHER_DEAD_ORIGINS}")
    if writer == "rank" and state == "dead" and (cause or {}).get("origin") != "rank":
        raise StateFileError("state_file: dead of a rank requires origin rank")


def transition(d: str, state=None, *, if_state=None, cause=None, fields=None, heartbeat_only=False,
               writer: str = "host", container=None) -> dict:
    """A write operation under the lock. Transitions only forward (``may_transition``);
    ``if_state`` additionally limits the source states. A transition is
    written as a ``lifecycle`` event. A transition that the order forbids (a
    second writer was already further ahead) is NOT an error, but a no-op."""
    if state is not None and state not in STATES:
        raise StateFileError(f"state_file: unknown state {state!r} (allowed: {', '.join(STATES)})")
    _check_owner(writer, state, cause, fields)
    with _locked(d):
        st = read(d)
        if not st:
            raise StateFileError(f"state_file: {_path(d)} missing (init first)")
        cur = st["lifecycle"]["state"]
        change = (state is not None and may_transition(cur, state)
                  and (if_state is None or cur in if_state))
        if not (heartbeat_only or change or fields or (cause is not None and state is None)):
            return st
        st["seq"] = int(st.get("seq", 0)) + 1
        _heartbeat(st, writer, container)
        for k, v in (fields or {}).items():
            cur_obj, parts = st, k.split(".")
            for p in parts[:-1]:
                cur_obj = cur_obj.setdefault(p, {})
            cur_obj[parts[-1]] = v
        if cause is not None and (change or state is None):
            st["cause"] = cause
        if change:
            st["lifecycle"] = {"state": state, "since_ts": _now(), "prev": cur}
            if state == "serving" and not st.get("serving_since_ts"):
                st["serving_since_ts"] = st["lifecycle"]["since_ts"]   # H1
            if state == "stopped_clean":
                c = dict(st.get("cause") or make_cause("operator", "operator"))
                c["rc"] = RC_OK   # A3: the stopping cause stays standing, rc 0
                st["cause"] = c
            if state == "refused_preflight" and cause is not None:
                st.setdefault("preflight", {}).setdefault("checks", []).append(
                    {"name": cause["code"], "ok": False, "value": cause.get("detail_full"), "need": None})
        _atomic_write(_path(d), st)
        if change:
            c = st.get("cause") if state in ("refused_preflight", "dead", "stopping") else None
            _event(d, st, "lifecycle", group=(c or {}).get("group"), code=(c or {}).get("code"),
                   data={"state": state, "prev": cur, **({"cause": c} if c else {})})
        return st


def add_event(d: str, typ: str, data: dict, *, writer: str = "host", group=None, rank=None, code=None) -> None:
    with _locked(d):
        st = read(d)
        st["seq"] = int(st.get("seq", 0)) + 1
        _heartbeat(st, writer)
        _atomic_write(_path(d), st)
        _event(d, st, typ, group=group, rank=rank, code=code, data=data)


def new_boot_id(prefix: str, kind: str) -> str:
    """§2.2/A7: <label>-<kind>-<UTC yyyymmddThhmmssZ>-<4 hex>; <label> = caller label,
    not the container tag (that stands in state.tag)."""
    ts = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{prefix}-{kind}-{ts}-{secrets.token_hex(2)}"


def pointer_name(kind: str) -> str:
    """A6: `current` only for kind=boot, every other run type its own pointer."""
    return "current" if kind == "boot" else f"current-{kind}"


def init(root: str, boot_id: str, kind: str, fields: dict) -> str:
    if kind not in KINDS:
        raise StateFileError(f"state_file: kind {kind!r} (erlaubt: {', '.join(KINDS)})")
    for k in fields:
        if "." in k or not owns("host", k):
            raise StateFileError(f"state_file: field {k!r} does not belong to {STATE_SCHEMA}")
    d = os.path.join(root, boot_id)
    with _locked(d):
        if os.path.exists(_path(d)):
            raise StateFileError(f"state_file: {_path(d)} already exists (boot_id duplicate)")
        st = {"schema": STATE_SCHEMA, "seq": 1, "boot_id": boot_id, "kind": kind,
              "tag": None, "line": None, "rev": None, "image": None, "image_id": None,
              "container": None, "profile": None, "gpuq_id": None,
              "lifecycle": {"state": "preflight", "since_ts": _now(), "prev": None},
              "serving_since_ts": None,
              "cause": None, "heartbeat": {}, "groups": {},
              "front": {"state": "down", "epoch": 0, "awake": None, "queue": 0, "outstanding": 0},
              "preflight": {"checks": []}, "invariants": {}}
        st.update(fields)
        _heartbeat(st, "host")
        _atomic_write(_path(d), st)
        _event(d, st, "lifecycle", data={"state": "preflight", "prev": None})
    link = os.path.join(root, pointer_name(kind))   # atomar per rename
    tmp = f"{link}.tmp.{os.getpid()}"
    with contextlib.suppress(FileNotFoundError):
        os.unlink(tmp)
    os.symlink(boot_id, tmp)
    os.replace(tmp, link)
    return d


def _docker_state(container: str) -> dict:
    try:
        out = subprocess.run(["docker", "inspect", "-f", "{{json .State}}", container],
                             capture_output=True, text=True, timeout=30)
        return json.loads(out.stdout) if out.returncode == 0 and out.stdout.strip() else {}
    except (OSError, ValueError, subprocess.SubprocessError):
        return {}


def _docker_tail(container: str, n: int = 3) -> str:
    try:
        out = subprocess.run(["docker", "logs", "--tail", str(n), container],
                             capture_output=True, text=True, timeout=30)
        return (out.stdout + out.stderr).strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def stop_request(d: str):
    """A5: stop_request.json of the guard {code, origin, group, rank, detail_full}. It has
    stopped the container; its cause is the true one, rc 24."""
    try:
        with open(os.path.join(d, "stop_request.json")) as f:
            r = json.load(f)
    except (FileNotFoundError, ValueError):
        return None
    origin = str(r.get("origin") or "deadman")
    if origin not in ORIGINS:
        origin = "deadman"
    return make_cause(str(r.get("code") or "STOP_REQUEST"), origin, str(r.get("detail_full") or ""),
                      group=r.get("group"), rank=r.get("rank"), rc=RC_STOPPED_BY_WATCHER)


def death_cause(d: str, container: str, code=None) -> dict:
    """Cause of a disappeared container: watcher's stop request before docker inspect
    (ExitCode, OOMKilled, Error). detail_full names the last container rows, ONLY for
    humans."""
    req = stop_request(d)
    if req is not None:
        return req
    ds = _docker_state(container)
    origin = "container_exit"
    if code is None:
        if ds.get("OOMKilled"):
            code, origin = "OOM_KILLED", "oom"
        elif ds:
            code = f"CONTAINER_EXIT_{ds.get('ExitCode')}"
        else:
            code = "CONTAINER_GONE"
    parts = []
    if ds:
        parts.append(f"exit={ds.get('ExitCode')} oom={ds.get('OOMKilled')} error={ds.get('Error') or '-'}")
    tail = _docker_tail(container)
    if tail:
        parts.append("letzte Container-Zeilen (nur fuer Menschen, Phase 2): " + tail.replace("\n", " | "))
    return make_cause(code, origin, "; ".join(parts))


#: States in which a deadman verdict does NOT become a stop request: the end is already running
#: (stopping: on a planned docker stop the Deadman in the container sees its processes
#: disappear before it dies itself -- a stop_request turned the planned end into
#: via `finish` either a dead rc 24) or already there (terminal).
DEADMAN_NO_STOP = ("stopping",) + TERMINAL


def deadman_code(tier: str) -> str:
    """DEADMAN_<TIER>, as acc_nf_rc11b_dauer_v2.sh dm_request (uppercase, otherwise `_`)."""
    t = "".join(c if c.isalnum() or c == "_" else "_" for c in (tier or "UNKNOWN")) or "UNKNOWN"
    return f"DEADMAN_{t.upper()}"


def deadman_verdict(d: str, tier: str, detail: str, *, name: str = "", group=None) -> dict:
    """Phase 2 (IPC-VERBRAUCHER-27B A4/N4): the deadman verdict as state instead of as text hop.

    Always: event `deadman_verdict` {tier, detail_full, after_state} with code DEADMAN_<TIER>.
    In a live state additionally stop_request.json (A5, format like dm_request of the
    NF arm: {code, origin deadman, group P|D|null, rank null, detail_full "<name>: <row>"});
    the host writer turns that into dead rc 24. The first cause wins: a stop request
    that is already present (arm guard, relay) is not overwritten.
    Without state.json (boot without state directory) nothing is written.
    Return: {"written": bool, "stop_request": bool, "state": <lifecycle>}"""
    st = read(d)
    if not st:
        return {"written": False, "stop_request": False, "state": None}
    group = group if group in ("P", "D") else None
    code = deadman_code(tier)
    full = f"{name}: {detail}" if name else str(detail)
    cur = (st.get("lifecycle") or {}).get("state")
    add_event(d, "deadman_verdict", {"tier": tier, "detail_full": full, "after_state": cur},
              writer="deadman", group=group, code=code)
    req = False
    path = os.path.join(d, "stop_request.json")
    if cur not in DEADMAN_NO_STOP:
        with _locked(d):
            if not os.path.exists(path):
                write_json_atomic(path, {"code": code, "origin": "deadman", "group": group, "rank": None,
                                         "detail_full": full})
                req = True
    return {"written": True, "stop_request": req, "state": cur}


#: PROGRESS-STALL (4. deadman guard, 30.09.; dual13: outstanding=3 at queue=0, P wrote
#: WAIT rows, D ran with 0 running -- the log was not silent, the heartbeats ran, /health 200,
#: no guard tripped). Like NF's progress_watch.py (host-side): HAENGT, if outstanding > 0
#: and neither `served` nor `served_tokens` (prompt+completion per group) have moved by STALL_S.
#: The verdict is a STATE in the `progress` field plus an event -- NOT a stop (no stop_request),
#: so that scarcity probes keep running. A new boot_id resets.
PROGRESS_STALL_S_DEFAULT = 60.0
PROGRESS_LIVE = ("serving", "flipping")


def progress_key(front: dict):
    """(served total, served_tokens prompt+completion total) -- what moves with progress."""
    served_ = front.get("served") or {}
    toks = front.get("served_tokens") or {}
    tok_sum = 0
    for g in toks.values():
        if isinstance(g, dict):
            tok_sum += int(g.get("prompt") or 0) + int(g.get("completion") or 0)
    return [sum(int(v or 0) for v in served_.values() if isinstance(v, (int, float))), tok_sum]


def rank_work(d: str) -> Optional[int]:
    """Sum of the work counters of all ranks (``<d>/rankstate/*/*.rankstats``, pdflip/rankstats.py,
    the progress contract ``progress`` = tokens_done + fwd_ct; older files: tokens + work) --
    same reading as progress_watch.rank_work. None = no readable file (no witness)."""
    import glob

    tot, seen = 0, 0
    for f in glob.glob(os.path.join(d, "rankstate", "*", "*.rankstats")):
        try:
            with open(f) as fh:
                r = json.load(fh)
        except (OSError, ValueError):
            continue
        seen += 1
        pr = r.get("progress") or {}
        if pr:
            tot += int(pr.get("tokens_done") or 0) + int(pr.get("fwd_ct") or 0)
        else:
            tk = r.get("tokens") or {}
            tot += int(tk.get("prefill_total") or 0) + int(tk.get("decode_total") or 0)
            tot += int((r.get("work") or {}).get("forward_ct") or 0)
    return tot if seen else None


def only_nonstream(front: dict) -> bool:
    """y5c (30.09.): are ALL open requests non-stream? Then the front sees
    no token until its end (served/served_tokens stand), although D decodes. Source: the
    OutstandingBook of the front (``outstanding_n``, ``outstanding_nonstream_n``); a boot without the
    field counts as stream (the old guard, unchanged)."""
    ns, n = front.get("outstanding_nonstream_n"), front.get("outstanding_n")
    try:
        return ns is not None and n is not None and int(n) > 0 and int(ns) >= int(n)
    except (TypeError, ValueError):
        return False


#: Two snapshots of the SAME token stamp differ by the rounding of front.ts (ms) and
#: last_token_s (0.1 s); a real new token moves the stamp by the time between two checks.
STREAM_TOKEN_EPS_S = 0.5


def stream_token_ts(front: dict) -> Optional[float]:
    """NF y6d (01.10.): the newest token the front pushed to an open STREAM
    request, as an absolute time (``front.ts - last_token_s``), from the front's own OutstandingBook
    rows (``front.outstanding_stalest``, stamped per chunk D streams for the rid). One long stream
    (pdflip-18-47, 5 min, bs1 decode at ~65 tok/s) moves neither ``served`` nor ``served_tokens``
    (both count a request at its END) -- this stamp moves with every chunk the user receives.
    None = no witness (no stream row with a token, an image without the field, no front.ts).
    A front whose IPC snapshot stops refreshing keeps ``ts`` and the rows -> the stamp stands
    still, so a hung front never reads as progress."""
    try:
        ts = float(front.get("ts"))
    except (TypeError, ValueError):
        return None
    best = None
    for row in front.get("outstanding_stalest") or ():
        if not isinstance(row, dict) or not row.get("stream"):
            continue
        lt = row.get("last_token_s")
        if lt is None:
            continue
        try:
            v = ts - float(lt)
        except (TypeError, ValueError):
            continue
        best = v if best is None or v > best else best
    return best


def progress_step(memo, st: dict, now: float, stall_s: float, work: Optional[int] = None):
    """One step of the guard, pure (no I/O). ``memo`` = the marker of the previous step
    (None for the first). Return ``(memo_neu, ereignis)``, ereignis None | "HAENGT" | "LAEUFT".
    It is reset on: a different boot_id, state not serving/flipping, outstanding == 0,
    movement of served/served_tokens -- and movement of the rank work ``work`` (:func:`rank_work`).
    y5c: two non-stream requests, D kept decoding bs2, served stood at 61 s -> wrong
    stall death. NF y6b (01.10.): six long STREAM answers, D decoded round
    3562 -> 4262 at bs5-6, served/served_tokens only move at the end of a request ->
    yet another healthy boot shot down via stop file. The rank work is therefore counted at
    outstanding > 0 ALWAYS, not only for non-stream. If it stands still, the stall stays real. HAENGT once on entry, LAEUFT on
    exit (only within the same boot).
    NF y6d (01.10.): a second witness, the front's own stream token stamp
    (:func:`stream_token_ts`) -- a newer token pushed to an open stream request is progress
    the user sees. Stall = served, served_tokens, rank work AND stream tokens all standing."""
    boot = st.get("boot_id")
    lc = (st.get("lifecycle") or {}).get("state")
    fr = st.get("front") or {}
    key = progress_key(fr)
    out = int(fr.get("outstanding") or 0)
    tok = stream_token_ts(fr)
    m = dict(memo or {})
    prev_work = m.get("work")
    work_moved = work is not None and prev_work is not None and int(work) != int(prev_work)
    prev_tok = m.get("tok")
    tok_moved = (tok is not None and prev_tok is not None
                 and float(tok) > float(prev_tok) + STREAM_TOKEN_EPS_S)
    if (not m or m.get("boot") != boot or m.get("key") != key or work_moved or tok_moved or out <= 0
            or lc not in PROGRESS_LIVE):
        ev = "LAEUFT" if (m.get("stalled") and m.get("boot") == boot) else None
        since = m.get("since")
        return {"boot": boot, "key": key, "since": now, "stalled": False, "work": work, "tok": tok,
                "stalled_for": (now - float(since if since is not None else now)) if ev else 0.0}, ev
    m["work"] = work
    if tok is not None and (prev_tok is None or float(tok) > float(prev_tok)):
        m["tok"] = tok  # newest stamp only: rounding jitter (< EPS) never creeps it forward
    if not m.get("stalled") and now - float(m["since"]) >= float(stall_s):
        m["stalled"] = True
        return m, "HAENGT"
    return m, None


def deadman_progress(d: str, memo_path: str, stall_s: float = PROGRESS_STALL_S_DEFAULT, now=None):
    """The guard over the marker ``memo_path`` (file of the deadman): reads state.json, takes a
    step, writes the field ``progress`` on HAENGT/LAEUFT (writer deadman) and an event.
    Return: the ONE log line or "" (nothing happened). Without state.json: ""."""
    st = read(d)
    if not st:
        return ""
    now = time.time() if now is None else now
    try:
        memo = json.load(open(memo_path))
    except (OSError, ValueError):
        memo = None
    fr = st.get("front") or {}
    # Rank work counts for every open request (stream like non-stream, NF y6b)
    work = rank_work(d) if int(fr.get("outstanding") or 0) > 0 else None
    new, ev = progress_step(memo, st, now, stall_s, work=work)
    write_json_atomic(memo_path, new)
    if ev is None:
        return ""
    base = {"boot_id": st.get("boot_id"), "ts": round(now, 3), "stall_s": float(stall_s),
            "outstanding": int(fr.get("outstanding") or 0), "outstanding_by_group": fr.get("outstanding_by_group"),
            "queue": fr.get("queue"), "awake": fr.get("awake"), "front_state": fr.get("state"),
            "served": new["key"][0], "tokens": new["key"][1],
            "nonstream_only": only_nonstream(fr), "rank_work": work}
    tok = stream_token_ts(fr)
    base["stream_token_age_s"] = None if tok is None else round(max(0.0, now - tok), 1)
    stamp = time.strftime("%H:%M:%SZ", time.gmtime(now))
    if ev == "HAENGT":
        rec = {"verdict": "HAENGT", "since_ts": round(float(new["since"]), 3), **base}
        line = (f"DEADMAN[PROGRESS-STALL] {stamp} HAENGT boot={base['boot_id']} outstanding={base['outstanding']} "
                f"by_group={base['outstanding_by_group']} queue={base['queue']} awake={base['awake']} "
                f"state={base['front_state']}: no progress since {now - float(new['since']):.0f} s "
                f"(served={base['served']} tokens={base['tokens']}"
                + (f", Rang-Arbeit {work} steht" if work is not None else ", keine Rang-Arbeit lesbar")
                + (f", letzter Stream-Token vor {base['stream_token_age_s']:.0f} s" if tok is not None
                   else ", kein Stream-Token sichtbar")
                + f", threshold {float(stall_s):.0f} s) -- state, NO stop")
    else:
        rec = {"verdict": "LAEUFT", "stalled_for_s": round(float(new["stalled_for"]), 1), **base}
        line = (f"DEADMAN[PROGRESS-STALL] {stamp} LAEUFT WIEDER boot={base['boot_id']} nach "
                f"{float(new['stalled_for']):.0f} s (served={base['served']} tokens={base['tokens']})")
    transition(d, None, fields={"progress": rec}, writer="deadman")
    add_event(d, "progress_stall" if ev == "HAENGT" else "progress_resumed", rec, writer="deadman",
              code="DEADMAN_PROGRESS_STALL" if ev == "HAENGT" else None)
    return line


#: return value of `health`: 0 = the state knows no death, 1 = dead, 2 = no readable state
HEALTH_OK, HEALTH_DEAD, HEALTH_NO_STATE = 0, 1, 2


def health(d: str):
    """Phase 2 (IPC-VERBRAUCHER-27B W1): the verdict of the Docker-Healthcheck from the state
    instead of from a death-pattern list burned into the image. Dead is what the state calls
    dead: lifecycle `dead`, a stop request of the watcher (stop_request.json), or a
    group with groups.<G>.state == "dead". No state or foreign schema = HEALTH_NO_STATE
    (the caller then decides for itself, never "healthy" from silence).
    Return: (code, reason)."""
    try:
        st = read(d)
    except (StateFileError, ValueError, OSError) as e:
        return HEALTH_NO_STATE, f"state.json unlesbar: {e}"
    if not st:
        return HEALTH_NO_STATE, f"{_path(d)} fehlt"
    lc = (st.get("lifecycle") or {}).get("state")
    if lc == "dead":
        c = st.get("cause") or {}
        return HEALTH_DEAD, f"lifecycle dead {c.get('code')} origin={c.get('origin')} group={c.get('group')}"
    req = stop_request(d)
    if req is not None:
        return HEALTH_DEAD, f"stop_request {req['code']} origin={req['origin']} group={req.get('group')}"
    for g, gs in sorted((st.get("groups") or {}).items()):
        if isinstance(gs, dict) and gs.get("state") == "dead":
            return HEALTH_DEAD, f"group {g} dead"
    return HEALTH_OK, f"lifecycle {lc}"


#: (feature table in rigdash): which switches
#: a group REALLY carries, stands in the state -- not in the launcher log. Additive in
#: pdflip.state/1: groups.<G>.launch = {argv, env}. Only switch prefixes, never names, that
#: look like key/token; argv already comes redacted (admin_key_mod.redact_argv).
LAUNCH_ENV_PREFIXES = ("FLLIPER_", "HTSGLANG_", "PDFLIP_", "NCCL_", "PYTORCH_", "CUDA_")  # HTSGLANG_: pre-rename spelling, still read as fallback
LAUNCH_ENV_SECRET_MARKS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL")
#: The rest of the environment
#: stands as env_base beside it; values for names that look like secrets are only masked.
LAUNCH_ENV_BASE_SECRET = re.compile(r"TOKEN|KEY|SECRET|PASS|CREDENTIAL|(^|_)PAT($|_)")
LAUNCH_MASK = "***"


def launch_snapshot(argv, env) -> dict:
    """groups.<G>.launch / launch.front: the executed argv, the switch env
    (``env``, secret names are missing there as before) and the remaining env
    (``env_base``, secret values masked)."""
    keep, base = {}, {}
    for k, v in (env or {}).items():
        if k.startswith(LAUNCH_ENV_PREFIXES):
            if any(m in k.upper() for m in LAUNCH_ENV_SECRET_MARKS):
                continue
            keep[k] = str(v)
        else:
            base[k] = LAUNCH_MASK if LAUNCH_ENV_BASE_SECRET.search(k.upper()) else str(v)
    return {"argv": [str(a) for a in (argv or [])], "env": dict(sorted(keep.items())),
            "env_base": dict(sorted(base.items()))}


def rc_of(st: dict, was_serving: bool) -> int:
    s = (st.get("lifecycle") or {}).get("state")
    cause = st.get("cause") or {}
    if cause.get("rc") is not None and s in TERMINAL:
        return int(cause["rc"])
    if s == "stopped_clean":
        return RC_OK
    if s == "refused_preflight":
        return RC_REFUSED_PREFLIGHT
    if s == "dead":
        if cause.get("origin") == "host":
            return RC_HOST_ABORT
        if cause.get("code") == "LOAD_TIMEOUT":
            return RC_LOAD_TIMEOUT
        return RC_DEAD_AFTER_SERVING if was_serving else RC_DEAD_BEFORE_SERVING
    return RC_HOST_ABORT   # not terminal at the end = host error


def _front_of(js: str):
    try:
        f = json.loads(js)
    except (TypeError, ValueError):
        return None
    out = f.get("outstanding")
    return {"state": f.get("state") or "down", "epoch": int(f.get("epoch") or 0), "awake": f.get("awake"),
            "queue": int(f.get("queue") or 0),
            "outstanding": sum(out.values()) if isinstance(out, dict) else int(out or 0)}


def _kv(items):
    out = {}
    for it in items or ():
        k, _, v = it.partition("=")
        out[k] = v
    return out


def _kvjson(items):
    out = {}
    for it in items or ():
        k, _, v = it.partition("=")
        out[k] = json.loads(v)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("init"); p.add_argument("--root", required=True); p.add_argument("--boot-id", required=True)
    p.add_argument("--kind", required=True); p.add_argument("--field", action="append")
    p = sub.add_parser("set"); p.add_argument("--dir", required=True); p.add_argument("--state")
    p.add_argument("--writer", default="host")
    p.add_argument("--if-state"); p.add_argument("--cause-code"); p.add_argument("--cause-origin")
    p.add_argument("--cause-detail", default=""); p.add_argument("--cause-group")
    p.add_argument("--field", action="append"); p.add_argument("--json", action="append")
    p = sub.add_parser("event"); p.add_argument("--dir", required=True); p.add_argument("--type", required=True)
    p.add_argument("--json", action="append")
    p = sub.add_parser("beat"); p.add_argument("--dir", required=True); p.add_argument("--container")
    p.add_argument("--front-json", default="")
    p = sub.add_parser("dead"); p.add_argument("--dir", required=True); p.add_argument("--container", required=True)
    p.add_argument("--code")
    p = sub.add_parser("finish"); p.add_argument("--dir", required=True)
    p = sub.add_parser("rc"); p.add_argument("--dir", required=True)
    p = sub.add_parser("get"); p.add_argument("--dir", required=True); p.add_argument("--key")
    p = sub.add_parser("new-boot-id"); p.add_argument("--prefix", required=True); p.add_argument("--kind", required=True)
    p = sub.add_parser("deadman"); p.add_argument("--dir", required=True); p.add_argument("--tier", required=True)
    p.add_argument("--name", default=""); p.add_argument("--group"); p.add_argument("--detail", default="")
    p = sub.add_parser("health"); p.add_argument("--dir", required=True)
    p = sub.add_parser("progress-check"); p.add_argument("--dir", required=True); p.add_argument("--memo", required=True)
    p.add_argument("--stall-s", type=float, default=None)
    a = ap.parse_args(argv)

    if a.cmd == "new-boot-id":
        print(new_boot_id(a.prefix, a.kind))
        return 0
    if a.cmd == "init":
        print(init(a.root, a.boot_id, a.kind, _kv(a.field)))
        return 0
    if a.cmd == "set":
        cause = None
        if a.cause_code:
            cause = make_cause(a.cause_code, a.cause_origin or "host", a.cause_detail, group=a.cause_group)
        transition(a.dir, a.state, if_state=a.if_state.split(",") if a.if_state else None, cause=cause,
                   fields={**_kv(a.field), **_kvjson(a.json)}, writer=a.writer)
        return 0
    if a.cmd == "event":
        add_event(a.dir, a.type, _kvjson(a.json).get("data") or {})
        return 0
    if a.cmd == "beat":
        # Heartbeat of the host writer + front mirror; container gone in one living
        # State = dead; serving <-> flipping follows the front (otherwise only forward).
        st = read(a.dir)
        cur = (st.get("lifecycle") or {}).get("state")
        if cur in TERMINAL:
            return 3
        if a.container and not _docker_state(a.container).get("Running") and cur in LIVE:
            transition(a.dir, "dead", if_state=list(LIVE), cause=death_cause(a.dir, a.container),
                       container=a.container)
            return 3
        front = _front_of(a.front_json)
        # DASHBOARD-AUS-IPC (b): only the host's five mirror keys, dotted -- the front
        # writes its own keys under `front` (writer front), and a whole-object write
        # here would erase them on every beat.
        fields = {f"front.{k}": v for k, v in front.items()} if front else {}
        fs = (front or {}).get("state")
        if fs in ("serving", "flipping") and cur in ("serving", "flipping") and fs != cur:
            transition(a.dir, fs, if_state=["serving", "flipping"], fields=fields, container=a.container)
        else:
            transition(a.dir, None, fields=fields, heartbeat_only=True, container=a.container)
        return 0
    if a.cmd == "dead":
        transition(a.dir, "dead", cause=death_cause(a.dir, a.container, a.code), container=a.container)
        return 0
    if a.cmd == "finish":
        req = stop_request(a.dir)
        if req is not None:
            transition(a.dir, "dead", cause=req)
        else:
            transition(a.dir, "stopped_clean", if_state=["stopping"])
        st = read(a.dir)
        rc = rc_of(st, served(a.dir))
        cause = dict(st.get("cause") or make_cause("operator", "operator"))
        if cause.get("rc") != rc:
            cause["rc"] = rc
            transition(a.dir, None, cause=cause)
        return 0
    if a.cmd == "get":
        v = read(a.dir)
        for part in (a.key or "").split(".") if a.key else ():
            v = v.get(part) if isinstance(v, dict) else None
        print(json.dumps(v) if isinstance(v, (dict, list)) else ("" if v is None else v))
        return 0
    if a.cmd == "rc":
        print(rc_of(read(a.dir), served(a.dir)))
        return 0
    if a.cmd == "deadman":
        print(json.dumps(deadman_verdict(a.dir, a.tier, a.detail, name=a.name, group=a.group), sort_keys=True))
        return 0
    if a.cmd == "progress-check":
        s = a.stall_s
        if s is None:
            try:
                s = float(os.environ.get("PROGRESS_STALL_S", "") or PROGRESS_STALL_S_DEFAULT)
            except ValueError:
                s = PROGRESS_STALL_S_DEFAULT
        line = deadman_progress(a.dir, a.memo, s)
        if line:
            print(line)
        return 0
    if a.cmd == "health":
        code, why = health(a.dir)
        print(why)
        return code
    return 2


if __name__ == "__main__":
    sys.exit(main())


#: 30.09. RANK-DEATH (y4u D TP1 IndexError, lifecycle stayed "serving"
#: until DEADMAN_CRASH, 78 s): the scheduler's own exception path
#: writes the death -- no log parsing, no deadman interval.
RANK_EXCEPTION_CODE = "RANK_EXCEPTION"

#: NF 20.10. (rc26, boot ...dauer10201307): the kernel's cgroup OOM
#: killer SIGKILLed D TP0 (host journal: "Memory cgroup out of memory: Killed
#: process 1798627 (flliper::schedu) ... shmem-rss:72993760kB", memory: usage
#: 109051904kB, limit 109051904kB). A SIGKILLed rank writes nothing, so the
#: FIRST cause in state.json came from a SURVIVOR: TP2's gloo "Connection
#: closed by peer" as RANK_EXCEPTION -- the consequence filed as the cause, and
#: the death searched for as a code defect. The survivors CAN see the cause:
#: the container's own cgroup ``memory.events oom_kill`` counter. Every rank
#: arms a baseline at process start (:func:`arm_oom_witness`) and, at its own
#: death, files KERNEL_OOM_KILL instead of RANK_EXCEPTION when the counter
#: rose. RANK-UNITY: every rank of every group in the container applies the
#: SAME rule to the SAME counter, so whichever survivor writes first, the boot
#: gets one answer. The rank's own exception stays in ``detail_full`` and
#: ``exception_type`` -- nothing is overwritten, the attribution is added.
KERNEL_OOM_KILL_CODE = "KERNEL_OOM_KILL"

#: (baseline, armed): the cgroup oom_kill count read at this process's start.
_OOM_WITNESS = {"baseline": None, "armed": False}
#: the code the last :func:`note_rank_death` call decided on (for the log line)
_LAST_RANK_DEATH_CODE = {"code": RANK_EXCEPTION_CODE}


def _cgroup_memory_root() -> Optional[str]:
    """The cgroup2 directory this process's memory is accounted in.

    Same order as utils/watchdog.py ``_cgroup_memory_dir``: inside the LXC
    the namespaced root's ``.lxc`` child holds the serving processes; inside
    the docker container (cgroupns private) ``/sys/fs/cgroup`` IS the
    container's cgroup -- the one whose ``memory.max`` (104 GiB on NF) the
    kernel enforced on 20.10."""
    for path in ("/sys/fs/cgroup/.lxc", "/sys/fs/cgroup"):
        if os.path.exists(os.path.join(path, "memory.events")):
            return path
    return None


def cgroup_oom_kills(root: Optional[str] = None) -> Optional[int]:
    """``oom_kill`` from ``memory.events`` (cumulative), None if unreadable."""
    root = root if root is not None else _cgroup_memory_root()
    if root is None:
        return None
    try:
        with open(os.path.join(root, "memory.events")) as f:
            m = re.search(r"^oom_kill (\d+)", f.read(), re.M)
        return int(m.group(1)) if m else None
    except (OSError, ValueError):
        return None


def _cgroup_mib(root: Optional[str], name: str) -> Optional[int]:
    if root is None:
        return None
    try:
        with open(os.path.join(root, name)) as f:
            text = f.read().strip()
        return None if text == "max" else int(text) // (1024 * 1024)
    except (OSError, ValueError):
        return None


def arm_oom_witness(root: Optional[str] = None) -> Optional[int]:
    """Take this process's oom_kill BASELINE (first call wins). Called at the
    very start of a scheduler process, before any rank can have died. Never
    raises; returns the baseline (None = unreadable, witness stays silent)."""
    if not _OOM_WITNESS["armed"]:
        _OOM_WITNESS["armed"] = True
        try:
            _OOM_WITNESS["baseline"] = cgroup_oom_kills(root)
        except Exception:  # noqa: BLE001 -- a witness never stops a rank
            _OOM_WITNESS["baseline"] = None
    return _OOM_WITNESS["baseline"]


def oom_witness(root: Optional[str] = None) -> Optional[str]:
    """One sentence when the kernel's cgroup OOM killer killed something in
    this container since :func:`arm_oom_witness`, else None (also None when
    unarmed or unreadable: an absence of evidence is never a verdict).
    Never raises."""
    try:
        base = _OOM_WITNESS["baseline"]
        if base is None:
            return None
        root = root if root is not None else _cgroup_memory_root()
        now = cgroup_oom_kills(root)
        if now is None or now <= base:
            return None
        cur, mx = _cgroup_mib(root, "memory.current"), _cgroup_mib(root, "memory.max")
        return ("KERNEL OOM KILL in this container: %s/memory.events oom_kill %d -> %d since this "
                "rank started (memory.current=%s MiB, memory.max=%s MiB) -- the kernel's cgroup OOM "
                "killer SIGKILLed a process here; a SIGKILLed rank writes nothing, and this rank's "
                "own exception is the CONSEQUENCE (the host journal names the victim: 'Memory cgroup "
                "out of memory: Killed process')"
                % (root, base, now, "?" if cur is None else cur, "max" if mx is None else mx))
    except Exception:  # noqa: BLE001 -- a witness never stops a death path
        return None


def last_rank_death_code() -> str:
    """The code the last :func:`note_rank_death` of this process chose."""
    return _LAST_RANK_DEATH_CODE["code"]


def note_rank_death(d: Optional[str], *, group: Optional[str], tp_rank: int, pp_rank: int,
                    exc: BaseException, detail: str = "") -> bool:
    """The dying rank's lifecycle ``dead`` (origin rank, rc
    RC_DEAD_AFTER_SERVING once serving, else RC_DEAD_BEFORE_SERVING), written
    AT ONCE from the scheduler's exception handler through the one writer.
    First cause wins (a boot already dead or stopped stays as it is: the
    transition is a no-op). No state dir, no state.json, any error: False --
    the death path goes on regardless. Never raises."""
    if not d:
        return False
    try:
        st = read(d)
        if not st:
            return False
        cur = (st.get("lifecycle") or {}).get("state")
        rc = RC_DEAD_AFTER_SERVING if st.get("serving_since_ts") else RC_DEAD_BEFORE_SERVING
        g = group if group in ("P", "D") else None
        own = detail or "%s: %s" % (type(exc).__name__, exc)
        # KERNEL_OOM_KILL (NF 20.10.): same rule, same counter, every rank.
        witness = oom_witness()
        code = KERNEL_OOM_KILL_CODE if witness else RANK_EXCEPTION_CODE
        text = ("%s | this rank's own exception: %s" % (witness, own)) if witness else own
        _LAST_RANK_DEATH_CODE["code"] = code
        cause = make_cause(code, "rank", text[:2000],
                           group=g, rank="tp%dpp%d" % (int(tp_rank), int(pp_rank)),
                           exception_type=type(exc).__name__, rc=rc)
        out = transition(d, "dead", cause=cause, writer="rank")
        return (out.get("lifecycle") or {}).get("state") == "dead" and cur != "dead"
    except Exception:  # noqa: BLE001 -- the death path goes on regardless
        return False
