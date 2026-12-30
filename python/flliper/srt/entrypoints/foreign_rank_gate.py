# SPDX-License-Identifier: Apache-2.0
"""formhp-einecode-rangstart-e (12.11.2026, Linie A stage e): the pre-launch GATE and the rc-78 rule of a foreign rank, owned by the server.

``formhp_v100_container/v100_init.sh`` gated and supervised the V100 peers it started: (1) preflight (wrapper / V100 python / entry exist; a STATIC fault refuses with rc 0 -- no
docker restart loop on a config error), (2) the card must be EMPTY (``memory.used`` below ``DREI_V100_EMPTY_MIB``, waited up to ``DREI_V100_EMPTY_WAIT_S``; else rc 1 = docker retries),
(3) the prebuilt sm70 exchange library check (``--graphlib check`` in the peers' own environment; a miss is a WARNING and the peers JIT-build: boot A1 12.11.), (4) a peer that
dies with rc 78 (``EXIT_BUILD`` / ``EXIT_STATIC``: the entry's build fault, a missing prebuilt library when the boot does not build) is a STATIC fault no restart cures.
The server now starts the ranks (stages a-d), so the same rules live here, before ``launch_scheduler_rank``:

  * :func:`preflight` -- missing wrapper / python / entry = :class:`ForeignRankStaticFault` (exit code 78: the cure is a config change, not a restart);
  * :func:`card_empty_wait` -- the card (bound by stage c) must be empty; boot-time wait with a step (v100_init's loop, not a runtime poll), then :class:`ForeignRankRetry`
    (the card is busy: a restart may find it free);
  * :func:`graphlib_gate` -- ``<wrapper> python -I entry --graphlib check`` in the rank's own environment; rc != 0 = WARNING + ``FLLIPER_FORMHP_V100_GRAPHLIB_PREBUILT_ONLY=0`` on the
    rank's env (the very rule of aecf487ad9), no directory configured = named line, ``FLLIPER_FOREIGN_RANK_GRAPHLIB_CHECK=0`` = skipped named;
  * :func:`classify_exit` -- what an exit code means (78 = static); the engine's death message for a foreign rank uses it.

Switch ``FLLIPER_FOREIGN_RANK_GATE`` (default ON; 0 = no gate, named in the log). stdlib only; the subprocess runner is injectable.
What stays OUTSIDE (named, not done here): the ordered TEARDOWN of v100_init.sh (host GPU work ends first, then the peers exit by themselves, then TERM / KILL): the server's shutdown
kills its process tree at once; see the report of stage e.
"""

from __future__ import annotations

import dataclasses
import logging
import os
import subprocess
import time
from typing import Callable, Dict, Optional, Tuple

from flliper.srt import formhp_v100_home
from flliper.srt.entrypoints import foreign_rank as fr
from flliper.srt.entrypoints import foreign_rank_cards as fc

logger = logging.getLogger(__name__)

MARK = "FORMHP-FOREIGN-RANK-GATE"
ENV_GATE = "FLLIPER_FOREIGN_RANK_GATE"
ENV_GL_CHECK = "FLLIPER_FOREIGN_RANK_GRAPHLIB_CHECK"
ENV_GL_CHECK_S = "FLLIPER_FOREIGN_RANK_GRAPHLIB_CHECK_S"
ENV_EMPTY_MIB = "FLLIPER_FOREIGN_RANK_EMPTY_MIB"
ENV_EMPTY_WAIT_S = "FLLIPER_FOREIGN_RANK_EMPTY_WAIT_S"
ENV_EMPTY_STEP_S = "FLLIPER_FOREIGN_RANK_EMPTY_STEP_S"
EXIT_STATIC = 78     # v100_rank.EXIT_BUILD / formhp_v100_peer.EXIT_STATIC
PREBUILT_ONLY_ENV = "FLLIPER_FORMHP_V100_GRAPHLIB_PREBUILT_ONLY"
GRAPH_LIB_DIR_ENV = "FLLIPER_FORMHP_GRAPH_LIB_DIR"


class ForeignRankStaticFault(fr.ForeignRankError):
    """A fault no restart cures (config / build): the server's launch ends by name; ``exit_code`` is the code v100_rank / v100_init use."""

    exit_code = EXIT_STATIC


class ForeignRankRetry(fr.ForeignRankError):
    """A transient fault (the card is busy): a restart may find it free."""


Runner = Callable[[list, Dict[str, str], float], Tuple[int, str]]


def _run(argv: list, env: Dict[str, str], timeout: float) -> Tuple[int, str]:
    try:
        p = subprocess.run(argv, env=env, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        return 124, f"timeout after {timeout:g} s"
    return p.returncode, p.stdout + p.stderr


def gate_enabled(environ: Optional[Dict[str, str]] = None) -> bool:
    e = os.environ if environ is None else environ
    return str(e.get(ENV_GATE, "1")).strip().lower() not in ("0", "false", "off", "no")


def classify_exit(code: Optional[int]) -> str:
    """``running`` / ``clean`` / ``static`` (78: no restart cures it) / ``signal`` (negative) / ``error``."""
    if code is None:
        return "running"
    if code == 0:
        return "clean"
    if code == EXIT_STATIC:
        return "static"
    return "signal" if code < 0 else "error"


def preflight(spec: fr.ForeignRankSpec) -> None:
    for what, path in (("python", spec.python), ("entry", spec.entry)):
        if not os.path.isfile(path):
            raise ForeignRankStaticFault(f"foreign rank {spec.tp_rank}: {what} {path!r} missing ({formhp_v100_home.hint() if what == 'python' else 'is the source tree complete?'})")
    if spec.wrapper and not os.access(spec.wrapper, os.X_OK):
        raise ForeignRankStaticFault(f"foreign rank {spec.tp_rank}: wrapper {spec.wrapper!r} missing or not executable (nvv_c.sh next to v100_init.sh in the tree)")


def card_empty_wait(spec: fr.ForeignRankSpec, *, environ: Optional[Dict[str, str]] = None, cards_fn: Optional[Callable[[str], list]] = None,
                    sleep: Callable[[float], None] = time.sleep, monotonic: Callable[[], float] = time.monotonic) -> int:
    """The card must hold (almost) nothing before its rank starts (v100_init's rule: ``memory.used`` < ``DREI_V100_EMPTY_MIB`` = 64, waited <= 60 s in 5 s steps). Returns the
    used MiB seen last. A spec without bdf cannot be checked (named line, 0 returned)."""
    e = os.environ if environ is None else environ
    if not spec.bdf:
        logger.warning("%s rank %d has no bdf: the card-empty check is skipped", MARK, spec.tp_rank)
        return 0
    limit = int(e.get(ENV_EMPTY_MIB, 64))
    wait_s = float(e.get(ENV_EMPTY_WAIT_S, 60))
    step_s = float(e.get(ENV_EMPTY_STEP_S, 5))
    want = fc.normalize_bdf(spec.bdf)
    fetch = cards_fn or (lambda wrapper: fc.query_cards(wrapper))
    t0 = monotonic()
    while True:
        cards = [c for c in fetch(spec.wrapper) if c.bdf == want]
        if not cards:
            raise ForeignRankStaticFault(f"foreign rank {spec.tp_rank}: no card with bdf {want} in the namespace of {spec.wrapper or 'this process'}")
        used = cards[0].used_mib
        if used < limit:
            return used
        if monotonic() - t0 >= wait_s:
            raise ForeignRankRetry(f"foreign rank {spec.tp_rank}: card {want} still holds {used} MiB (limit {limit}) after {wait_s:g} s -- not started")
        logger.info("%s rank %d: card %s holds %d MiB (limit %d) -- waiting", MARK, spec.tp_rank, want, used, limit)
        sleep(step_s)


def _held_open(path: str) -> bool:
    """Does any process hold ``path`` open? (v100_init.sh: ``fuser -s``.) A scan of /proc/<pid>/fd links; a process that vanishes meanwhile is skipped."""
    real = os.path.realpath(path)
    try:
        pids = [n for n in os.listdir("/proc") if n.isdigit()]
    except OSError:
        return False
    for pid in pids:
        fd_dir = f"/proc/{pid}/fd"
        try:
            for fd in os.listdir(fd_dir):
                try:
                    if os.path.realpath(os.readlink(os.path.join(fd_dir, fd))) == real:
                        return True
                except OSError:
                    continue
        except OSError:
            continue
    return False


def clean_stale_shm(ranks, shm_dir: Optional[str] = None, environ: Optional[Dict[str, str]] = None) -> list:
    """The PREP step of v100_init.sh (start5karten order, 06.11.: peers read a dead boot's handshake): remove by EXACT name, only what no process holds open, the dead boot's
    ``formhp-detach-*.board``, ``formhp-swaps-*`` and, per foreign rank, ``formhp-v100-handshake-r<rank>.json`` / ``formhp-v100-reply-r<rank>.json`` / the rank ticket ``formhp-rank-ticket-r<rank>.json`` in ``FLLIPER_FORMHP_SHM_DIR``.
    Runs BEFORE any rank is spawned (the host rank writes its board / handshake while it constructs). Returns the removed names; a missing directory is a named line, not an error."""
    import glob

    e = os.environ if environ is None else environ
    d = shm_dir or e.get("FLLIPER_FORMHP_SHM_DIR", "")
    if not d or not os.path.isdir(d):
        logger.warning("%s stale-file cleanup skipped: %s is not a directory (FLLIPER_FORMHP_SHM_DIR)", MARK, d or "<unset>")
        return []
    names = sorted(glob.glob(os.path.join(d, "formhp-detach-*.board")) + glob.glob(os.path.join(d, "formhp-swaps-*")))
    for r in sorted(set(int(x) for x in ranks)):
        names += [os.path.join(d, f"formhp-v100-handshake-r{r}.json"), os.path.join(d, f"formhp-v100-reply-r{r}.json"), os.path.join(d, fr.TICKET_NAME.format(rank=r)),
                  os.path.join(d, f"formhp-pf2b-member-r{r}.json")]   # LA13A: the V100 member's stage reply of a dead boot
    removed = []
    for f in names:
        if not os.path.isfile(f):
            continue
        if _held_open(f):
            logger.info("%s PREP held open, kept: %s", MARK, f)
            continue
        try:
            os.unlink(f)
            removed.append(os.path.basename(f))
            logger.info("%s PREP removed %s", MARK, os.path.basename(f))
        except OSError as exc:
            logger.warning("%s PREP could not remove %s: %s", MARK, f, exc)
    return removed


def peer_supports_graphlib(entry: str) -> bool:
    """Does the TREE this entry belongs to carry the peer's ``--graphlib {check,build,path}`` mode (formhp-einecode B1: ``formhp_v100_peer.py`` handles it before any handshake)? The entry
    ``v100_rank.py`` sits in ``formhp_v100_container/`` next to ``../formhp_v100_peer.py``; a tree without B1 has no such mode, and asking it ends in the peer's argparse
    ("the following arguments are required: --shm-dir, --rank, --bdf", rc 2: boot BS2 97598b310f 13.11., both V100 ranks). An entry whose peer file cannot be found is assumed to
    support it (the check runs as before and speaks for itself)."""
    peer = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(entry)), "..", "formhp_v100_peer.py"))
    try:
        with open(peer, errors="replace") as fh:
            return "--graphlib" in fh.read()
    except OSError:
        return True


def graphlib_gate(spec: fr.ForeignRankSpec, *, environ: Optional[Dict[str, str]] = None, runner: Optional[Runner] = None) -> fr.ForeignRankSpec:
    """The prebuilt sm70 library check in the rank's own environment. Returns the spec, with the JIT fallback on its env when the check failed (never a refusal)."""
    e = os.environ if environ is None else environ
    env = fr.child_env(spec, dict(e))
    gl_dir = env.get(GRAPH_LIB_DIR_ENV, "")
    if str(e.get(ENV_GL_CHECK, "1")).strip().lower() in ("0", "false", "off", "no"):
        logger.info("%s rank %d: graphlib check OFF (%s=0) dir=%s", MARK, spec.tp_rank, ENV_GL_CHECK, gl_dir or "-")
        return spec
    if not gl_dir:
        logger.warning("%s rank %d: graphlib NONE: %s is not set -> the rank JIT-builds the sm70 exchange library in its own /tmp at the boot", MARK, spec.tp_rank, GRAPH_LIB_DIR_ENV)
        return spec
    if not peer_supports_graphlib(spec.entry):
        # this tree has no prebuilt-library machinery (no B1): there is nothing to check and nothing to fall back from -- the peer builds as it always did in this tree. Said as what it is.
        logger.info("%s rank %d: graphlib check SKIPPED: the peer of this tree (%s) has no --graphlib mode (B1 not in this tree) -- the rank builds its exchange library as this tree's peer always did; "
                    "the prebuilt-only cache arrives with B1", MARK, spec.tp_rank, os.path.basename(os.path.dirname(os.path.abspath(spec.entry))) or "?")
        return spec
    argv = ([spec.wrapper] if spec.wrapper else []) + [spec.python, "-I", spec.entry, "--graphlib", "check"]
    rc, out = (runner or _run)(argv, env, float(e.get(ENV_GL_CHECK_S, 180)))
    said = " ".join(ln for ln in out.splitlines() if "FORMHP-V100-GRAPHLIB-CHECK" in ln or "rror" in ln)[-600:]
    if rc != 0:
        logger.warning("%s rank %d: graphlib WARN: the prebuilt sm70 exchange library check failed (rc %d, dir %s): %s -- FALLBACK to the rank's own JIT build "
                       "(JIT-BUILD=0 violated this boot; build it with v100_graphlib.sh build on the box with CUDA 12.8)", MARK, spec.tp_rank, rc, gl_dir, said or "no output")
        keep = tuple(kv for kv in spec.env if kv[0] != PREBUILT_ONLY_ENV)
        return dataclasses.replace(spec, env=tuple(sorted(keep + ((PREBUILT_ONLY_ENV, "0"),))))
    logger.info("%s rank %d: graphlib check OK dir=%s: %s", MARK, spec.tp_rank, gl_dir, said)
    return spec


def run_gate(spec: fr.ForeignRankSpec, *, environ: Optional[Dict[str, str]] = None, runner: Optional[Runner] = None,
             cards_fn: Optional[Callable[[str], list]] = None) -> fr.ForeignRankSpec:
    """preflight -> card empty -> graphlib check. Returns the (possibly env-amended) spec to launch; raises the named faults."""
    if not gate_enabled(environ):
        logger.warning("%s %s=0: foreign rank %d starts WITHOUT the gate", MARK, ENV_GATE, spec.tp_rank)
        return spec
    preflight(spec)
    card_empty_wait(spec, environ=environ, cards_fn=cards_fn)
    return graphlib_gate(spec, environ=environ, runner=runner)


def mark_no_restart(why: str) -> bool:
    """A STATIC fault ends the container WITHOUT a docker restart (v100_init.sh refused with rc 0 for the same reason): the marker ``$DREI_TMP/boot_fail_norestart`` that
    ``drei_init.sh`` reads (§14e) -- the function the strict CXXWARM boot fail already uses, ``http_server._formhp_boot_fail_norestart``; its own copy of the 8 lines when that module
    is not importable (a unit test, a tool). Returns whether a marker was written. Never raises."""
    try:
        from flliper.srt.entrypoints.http_server import _formhp_boot_fail_norestart

        _formhp_boot_fail_norestart(why)
        return True
    except Exception:  # noqa: BLE001 -- the fallback below writes the same file
        pass
    try:
        d = os.environ.get("DREI_TMP", "/tmp/htsglang")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "boot_fail_norestart"), "w") as f:
            f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} pid={os.getpid()} {why}\n")
        logger.error("%s %s -- marker %s/boot_fail_norestart written: the container ends without a restart (a static fault would repeat)", MARK, why, d)
        return True
    except Exception as exc:  # noqa: BLE001
        logger.error("%s %s -- the no-restart marker could not be written: %r", MARK, why, exc)
        return False


def request_board_stop(shm_dir: Optional[str] = None, world: Optional[int] = None, environ: Optional[Dict[str, str]] = None) -> bool:
    """The board stop of the ordered teardown (review): ask the peers on the detach board to end by themselves -- ``DetachBoard.request_shutdown`` (the peers' stop predicate returns
    ``SHUTDOWN_REASON``). The newest ``formhp-detach-*.board`` of ``FLLIPER_FORMHP_SHM_DIR`` is this boot's (the dead boots' were removed by the PREP step). Best effort, never raises; returns
    whether a board was told."""
    import glob

    e = os.environ if environ is None else environ
    d = shm_dir or e.get("FLLIPER_FORMHP_SHM_DIR", "")
    w = world if world is not None else _BOARD_WORLD[0]
    if not d or not w:
        logger.warning("%s board stop skipped: no shm dir (%r) or world (%r)", MARK, d, w)
        return False
    boards = sorted(glob.glob(os.path.join(d, "formhp-detach-*.board")), key=os.path.getmtime)
    if not boards:
        logger.info("%s board stop: no board in %s (the host already removed it)", MARK, d)
        return False
    try:
        from flliper.srt.formhp_detach import DetachBoard

        b = DetachBoard(boards[-1], int(w), create=False)
        b.request_shutdown()
        logger.info("%s board stop: shutdown requested on %s (world %d)", MARK, os.path.basename(boards[-1]), int(w))
        return True
    except Exception as exc:  # noqa: BLE001 -- the TERM / KILL of the window follows anyway
        logger.warning("%s board stop failed on %s: %s: %s", MARK, boards[-1], type(exc).__name__, exc)
        return False


_BOARD_WORLD = [0]


def arm_board_stop(world: int) -> None:
    """Register the board stop with the ordered teardown of ``kill_process_tree`` (utils/common): ``world`` = TP world + external ranks, the board's size."""
    from flliper.srt.utils.common import register_late_stop_hook

    _BOARD_WORLD[0] = int(world)
    register_late_stop_hook(request_board_stop)


def ensure_shm_dir(spec: fr.ForeignRankSpec, environ: Optional[Dict[str, str]] = None) -> fr.ForeignRankSpec:
    """The host's handshake / board directory, EXPLICIT on the rank's command line (review B1: left to the rank's environment a missing FLLIPER_FORMHP_SHM_DIR is rc 78 'no shm dir' only
    after the launch). From the spec's own ``--shm-dir`` or ``FLLIPER_FORMHP_SHM_DIR``; created like v100_init.sh (``mkdir -p``); none = static fault before anything is spawned."""
    e = os.environ if environ is None else environ
    args = list(spec.args)
    d = args[args.index("--shm-dir") + 1] if "--shm-dir" in args and args.index("--shm-dir") + 1 < len(args) else e.get("FLLIPER_FORMHP_SHM_DIR", "")
    if not d:
        raise ForeignRankStaticFault(f"foreign rank {spec.tp_rank}: no shm dir -- set FLLIPER_FORMHP_SHM_DIR (the host's handshake / board directory) or pass --shm-dir in the rank's args")
    try:
        os.makedirs(d, exist_ok=True)
    except OSError as exc:
        raise ForeignRankStaticFault(f"foreign rank {spec.tp_rank}: shm dir {d!r} cannot be created: {exc}") from exc
    if "--shm-dir" in args:
        return spec
    return dataclasses.replace(spec, args=tuple(args) + ("--shm-dir", d))


def sync_external_peers(n_external: int, environ: Optional[Dict[str, str]] = None) -> int:
    """``FLLIPER_FORMHP_EXTERNAL_PEERS`` must equal the number of foreign ranks outside the TP world (review B2 / R3): the host waits ``FLLIPER_FORMHP_EXTERNAL_JOIN_S`` (300 s) at the
    board for exactly that many partners. Unset -> set to the count in THIS process' environment (the world's ranks inherit it when they are spawned: this runs before the first); a different
    value = static fault naming both numbers. Returns the count."""
    e = os.environ if environ is None else environ
    from flliper.srt.formhp_topology import EXTERNAL_PEERS_ENV

    raw = str(e.get(EXTERNAL_PEERS_ENV, "") or "").strip()
    if not raw:
        e[EXTERNAL_PEERS_ENV] = str(int(n_external))
        logger.info("%s %s was unset: set to %d (the number of foreign ranks outside the TP world)", MARK, EXTERNAL_PEERS_ENV, n_external)
        return int(n_external)
    try:
        have = int(raw)
    except ValueError:
        raise ForeignRankStaticFault(f"{EXTERNAL_PEERS_ENV}={raw!r} is not a number") from None
    if have != int(n_external):
        raise ForeignRankStaticFault(
            f"{EXTERNAL_PEERS_ENV}={have} but {int(n_external)} foreign rank(s) lie outside the TP world: the host would wait for the partners that are not there / not wait for one that is "
            f"(set it to {int(n_external)} or fix FLLIPER_FOREIGN_RANKS)"
        )
    return have


def gate_all(bound: Dict[int, fr.ForeignRankSpec], tp_size: int, *, environ: Optional[Dict[str, str]] = None, runner: Optional[Runner] = None,
             cards_fn: Optional[Callable[[str], list]] = None, sleep: Callable[[float], None] = time.sleep) -> Dict[int, fr.ForeignRankSpec]:
    """The gate of EVERY foreign rank, before the first process of the launch (review R6: a fault found after the host ranks started leaves a half-started world): preflight ->
    shm dir -> external-peer count -> stale files of a dead boot -> card empty -> prebuilt library check, rank by rank in rank order (one count, one cleanup for all). Returns the
    (possibly amended) specs; raises the named faults. The gate switch off returns the specs untouched (named in the log)."""
    if not gate_enabled(environ):
        logger.warning("%s %s=0: %d foreign rank(s) start WITHOUT the gate", MARK, ENV_GATE, len(bound))
        return dict(bound)
    ranks = sorted(bound)
    out = {r: bound[r] for r in ranks}
    for r in ranks:
        preflight(out[r])
    for r in ranks:
        out[r] = ensure_shm_dir(out[r], environ)
    sync_external_peers(len([r for r in ranks if r >= int(tp_size)]), environ)
    clear_fault_notes(ranks)
    clean_stale_shm(ranks, shm_dir=_arg_value(out[ranks[0]], "--shm-dir"), environ=environ)
    for r in ranks:
        card_empty_wait(out[r], environ=environ, cards_fn=cards_fn, sleep=sleep)
    for r in ranks:
        if fr.resolve_mode(out[r], tp_size) == "scheduler":
            logger.info("%s rank %d is a rank-world member (real scheduler): no V100 peer library check", MARK, r)
            continue
        out[r] = graphlib_gate(out[r], environ=environ, runner=runner)
    arm_board_stop(int(tp_size) + len([r for r in ranks if r >= int(tp_size)]))
    return out


def _arg_value(spec: fr.ForeignRankSpec, flag: str) -> Optional[str]:
    a = list(spec.args)
    return a[a.index(flag) + 1] if flag in a and a.index(flag) + 1 < len(a) else None


def fault_reason(proc_name: str) -> str:
    """The one-line reason a foreign scheduler entry left for the host (``foreign_scheduler_main._note_fault``: /tmp/foreign-rank-fault-r<rank>.txt), '' when there is none."""
    import re

    m = re.search(r"(\d+)$", str(proc_name))
    if not m:
        return ""
    try:
        with open(os.path.join("/tmp", f"foreign-rank-fault-r{int(m.group(1))}.txt")) as fh:
            return " ".join(fh.read().split())[:300]
    except OSError:
        return ""


def clear_fault_notes(ranks) -> None:
    """A note of an earlier boot must never explain this boot's death (the gate removes them before the launch)."""
    for r in ranks:
        try:
            os.unlink(os.path.join("/tmp", f"foreign-rank-fault-r{int(r)}.txt"))
        except OSError:
            pass


def death_note(proc_name: str, code: Optional[int]) -> str:
    """The sentence the engine appends to 'rank died during initialization' for a foreign rank."""
    kind = classify_exit(code)
    if kind == "static":
        reason = fault_reason(proc_name)
        if reason:
            return f" {proc_name} ended with rc {EXIT_STATIC}: a STATIC fault of the rank entry -- the rank says: {reason}"
        return (f" {proc_name} ended with rc {EXIT_STATIC}: a STATIC fault of the rank entry (build fault of v100_rank.py / missing prebuilt library when the boot does not "
                f"build) -- no restart cures it, see the rank's V100-LEAN FEHLER line")
    return ""
