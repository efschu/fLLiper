# SPDX-License-Identifier: Apache-2.0
"""The server's processes are forked from one that has already imported everything.

WHY. Every rank, the tokenizer process and the detokenizer imported torch, transformers and this tree on their own: some 700 MiB of private memory each, the same bytes seven times
(DeepSeek-V4.1, start 32, 27.12.2026: seven processes, 12.0 GiB private). Forked, they share those pages until one of them writes to a page. Measured on the CPU box: a child that then runs
the model's step tests for 40 s has 80 of the 718 MiB copied.

HOW. ``python -m flliper.launch_server`` imports what is the same for every card (:data:`NEUTRAL`), freezes the garbage collector's generations (``gc.freeze``, whose documentation names
this use) and forks the TEMPLATE, before it has a thread, an argument parsed or the CUDA driver awake (``card_free_import``). When the ranks are started the template forks one more
template a KIND of card -- a few modules take a decision by the card when they are imported --, that one imports the rest, and the ranks are forked from it. The two V100 ranks live behind
another driver in another interpreter: theirs is a template of its own, started through their wrapper (``entrypoints/foreign_rank``), with the same loop. It needs longest of all, 18 s, and
starts first, before the server's own imports (:func:`_ahead`).

A rank is a child of the SERVER, not of the template: it is forked twice and the middle one ends, and the server is the subreaper meanwhile. So ``psutil.Process().parent()``, the SIGQUIT to
the parent, PR_SET_PDEATHSIG, exit codes and the tree kill see what they saw with ``spawn``. The templates end when the last process is started (:func:`finish`): kept, they would hold a
copy of every page the ranks change.

NEVER A GUESS. A process is forked only where the child is the one ``spawn`` would have made; else it is started the old way and the log says why: the driver was awake at the fork; an
import asked something NVML cannot answer; an environment variable an import has READ changed since; the memory saver wants its hook preloaded (LD_PRELOAD works at an exec only); a wrapper
(numactl) stands before the interpreter. ``FLLIPER_RANK_TEMPLATE=0`` starts every process the old way.

Fremdprojekte: CPython's ``multiprocessing`` (PSF) carries it -- the pickled process object, the preparation data, the passed descriptors and the bootstrap are those of its forkserver
(``popen_forkserver``, ``spawn._main``). Own part: its forkserver stays alive as the parent of all, takes no environment per child and knows one kind of child. The idea is Android's zygote."""

from __future__ import annotations

import atexit
import ctypes
import functools
import gc
import importlib
import io
import logging
import os
import pickle
import resource
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import traceback
import types
from multiprocessing import connection, forkserver, popen_fork, popen_forkserver, popen_spawn_posix, reduction, resource_tracker, spawn, util
from multiprocessing.context import SpawnProcess, set_spawning_popen
from typing import Any, Callable, Dict, List, NoReturn, Optional, Sequence, Tuple, Union

from flliper import _compat_boot

logger = logging.getLogger(__name__)
EnvReads = _compat_boot.EnvReads

MARK = "RANK-TEMPLATE"
ENV = "FLLIPER_RANK_TEMPLATE"
#: 0 = the template behind another driver starts when the server has read its arguments, as before (:func:`_ahead`)
ENV_AHEAD = "FLLIPER_RANK_TEMPLATE_AHEAD"
#: what the server's main module imports before it looks at its arguments
FIRST = ("flliper.srt.server_args", "flliper.srt.utils", "flliper.srt.utils.common")
#: what the server and the detokenizer import both, and decide by the cards they see
SERVER = ("flliper.srt.managers.detokenizer_manager",)
#: the CuTe DSL reads these when it is imported: warnings only (to avoid too many logs), and to the console (or the level has no effect). The engine sets them for every process.
CUTE_LOG = {"CUTE_DSL_LOG_LEVEL": "30", "CUTE_DSL_LOG_TO_CONSOLE": "1"}
#: the same for every card and big: what the launcher's own imports leave out (roots; MiB with what they pull in: 18, 17, 11, 8, 3, 1, 1, 1, 1). A name that is gone costs nothing.
NEUTRAL = ("flliper.srt.mem_cache.hicache_storage", "torch._inductor.compile_fx", "flliper.srt.pdflip.d_seat_vram", "gguf", "flliper.srt.formhp_kvstream", "flliper.srt.managers.kv_session_offload",
           "flliper.srt.managers.pdflip_store_told", "flliper.srt.mem_cache.storage.file", "flliper.srt.pdflip.turn_anchor")
#: what a Form B rank imports on its way into service, the big ones (75, 26, 14, 11, 2 ... MiB with what they pull in)
FORM_B = ["flliper.srt.formhp_construct", "flliper.srt.layers.moe.formhp_swap_cascade", "flliper.srt.formhp_kv_elastic", "flliper.srt.formhp_chunk_fit", "flliper.srt.formhp_v100_room",
          "flliper.srt.formhp_peer_graph", "flliper.srt.layers.moe.formhp_bufswap_exec", "flliper.srt.layers.moe.formhp_formstore_build"]
#: objects frozen by the templates this process comes from (``pdflip/gc_instrument`` tells its own freeze from this one)
FROZEN = 0
#: how long a template may take for its imports before the process is started the old way
WAIT_S = 300.0
_CVD = "CUDA_VISIBLE_DEVICES"


def enabled(environ: Optional[Dict[str, str]] = None) -> bool:
    e = os.environ if environ is None else environ
    return str(e.get(ENV, "1")).strip().lower() not in ("0", "false", "off", "no") and sys.platform == "linux"


# ---------------------------------------------------------------------------------------------------------------------------------------------------------------- messages
def _send(sock: socket.socket, msg: Dict[str, Any], fds: Sequence[int] = ()) -> None:
    data = pickle.dumps((msg, len(fds)), protocol=pickle.HIGHEST_PROTOCOL)
    sock.sendall(struct.pack("<I", len(data)) + data)
    if fds:
        reduction.sendfds(sock, list(fds))


def _exactly(sock: socket.socket, n: int) -> bytes:
    out = b""
    while len(out) < n:
        got = sock.recv(n - len(out))
        if not got:
            raise EOFError("the other end is closed")
        out += got
    return out


def _recv(sock: socket.socket) -> Tuple[Dict[str, Any], List[int]]:
    msg, n = pickle.loads(_exactly(sock, struct.unpack("<I", _exactly(sock, 4))[0]))
    return msg, list(reduction.recvfds(sock, n)) if n else []


class TemplateError(RuntimeError):
    """The template says no, or is gone: the process is started the old way."""


class Channel:
    """The server's end of a template."""

    def __init__(self, sock: socket.socket, name: str, pid: int) -> None:
        self.sock, self.name, self.pid, self.told = sock, name, int(pid), False

    def ask(self, msg: Dict[str, Any], fds: Sequence[int] = ()) -> Dict[str, Any]:
        try:
            _send(self.sock, msg, fds)
            if not connection.wait([self.sock], WAIT_S):
                raise TemplateError(f"no answer within {WAIT_S:.0f} s")
            r, _ = _recv(self.sock)
        except (OSError, EOFError) as exc:
            raise TemplateError(f"the template is gone ({type(exc).__name__}: {exc})") from exc
        if "no" in r:
            raise TemplateError(r["no"])
        if not self.told and "facts" in r:
            self.told = True
            logger.info("%s %s: %s", MARK, self.name, r["facts"])
        return r

    def fits(self, env: Dict[str, str]) -> None:
        """A child for ``env`` would be the one ``spawn`` makes, as far as this template can tell; else :class:`TemplateError` with the reason."""
        self.ask({"op": "fits", "env": dict(env)})

    def fork(self, kind: str, env: Dict[str, str], fds: Sequence[int], **more: Any) -> int:
        """The pid of a new child of THIS process."""
        return int(self.ask(dict(op="fork", kind=kind, env=dict(env), main=os.getpid(), posture=_posture(), **more), fds)["pid"])

    def close(self) -> None:
        self.sock.close()


# ------------------------------------------------------------------------------------------------------------------------------------------------- the imports of a template
class _State:
    """What a template is good for."""

    def __init__(self) -> None:
        self.reads: Dict[str, str] = {}               # names the imports have read (and who did) ...
        self.env: Dict[str, str] = {}                 # ... out of this environment ...
        self.left: Dict[str, str] = {}                # ... which they left like this (torch writes TORCHINDUCTOR_CACHE_DIR behind its own question)
        self.writes: Dict[str, str] = {}              # what they have written to it (the child gets it on top of the server's)
        self.asked: List[str] = []                    # modules that decided by the kind of the card
        self.kind: Any = None                         # of the cards they saw
        self.no = ""                                  # why nothing may be forked here at all
        self.facts = ""

    def refuses(self, env: Dict[str, str]) -> str:
        """Why the child for ``env`` would not be the one ``spawn`` makes; '' = it would."""
        if self.no:
            return self.no
        stale = sorted(k for k in self.reads if env.get(k) not in (self.env.get(k), self.left.get(k)) and k not in (_CVD, ENV))
        if stale:
            return "changed since an import read it: " + ", ".join(f"{k} ({self.reads[k]})" for k in stale[:6])
        if self.asked and env.get(_CVD) != self.env.get(_CVD):
            from flliper.srt.card_free_import import kind_of, visible_cards

            k = kind_of(visible_cards(env))
            if k is None or k != self.kind:
                return f"imports decided for another kind of card ({', '.join(self.asked[:4])})"
        return ""


def _trim() -> None:
    try:
        ctypes.CDLL(None).malloc_trim(0)
    except Exception:  # noqa: BLE001 -- not glibc
        pass


def _settle(st: _State, guard: Any, reads: EnvReads, before: Dict[str, str], missing: List[str], t0: float) -> _State:
    """After the imports: is the process fit to be forked, and its heap frozen for it."""
    from flliper.srt import card_free_import as cf

    st.reads.update((k, w) for k, w in reads.names.items() if k != cf.NVML_CHECK)
    st.env = before
    st.left = dict(os.environ)
    st.writes = {k: v for k, v in st.left.items() if before.get(k) != v}
    st.asked = sorted(guard.asked)
    st.kind = cf.kind_of(cf.visible_cards()) if st.asked else None
    if cf.driver_awake():
        st.no = "an import woke the CUDA driver"
    elif guard.unanswered or _compat_boot.UNANSWERED:
        st.no = "an import asked what NVML does not know: " + "; ".join([*guard.unanswered, *_compat_boot.UNANSWERED][:3])
    else:
        loose = _loose_threads()
        if loose:
            by = [f"{n} came with {who}" for n, who in reads.threads.items()]
            st.no = "an import started a thread, which no child would have: " + ", ".join(loose[:4]) + (f" ({'; '.join(by[:3])})" if by else "")
    gc.collect()
    gc.freeze()
    global FROZEN
    FROZEN = gc.get_freeze_count()
    _trim()
    util._flush_std_streams()                                         # or every child prints it once more
    st.facts = f"{len(sys.modules)} modules, {_anon_mib():.0f} MiB to share, {time.monotonic() - t0:.1f} s" + (f", {len(st.asked)} decided by the card ({', '.join(st.asked[:4])})" if st.asked else "")
    if missing:                                                       # a child that wants it meets the same error itself
        st.facts += "; not importable here: " + "; ".join(missing[:3])
    return st


def _loose_threads() -> List[str]:
    """The threads a forked child would miss. OpenBLAS (numpy's and scipy's) starts its pools at import, but takes them down before a fork and starts them again at the next use, in either
    process: so this forks once, and what is still there afterwards has nobody who looks after it."""
    out = [t.name for t in threading.enumerate() if t is not threading.main_thread()]
    if not out:
        pid = os.fork()
        if pid == 0:
            os._exit(0)
        os.waitpid(pid, 0)
        for t in os.listdir("/proc/self/task"):
            if int(t) != os.getpid():
                try:
                    with open(f"/proc/self/task/{t}/comm") as f:
                        out.append(f"{f.read().strip()} (native)")
                except OSError:                                       # ended meanwhile
                    pass
    return out


def _anon_mib() -> float:
    try:
        with open("/proc/self/status") as f:
            return next(int(z.split()[1]) for z in f if z.startswith("RssAnon")) / 1024
    except (OSError, StopIteration, ValueError):
        return -1.0


def _import(names: Sequence[str]) -> List[str]:
    missing = []
    for n in names:
        try:
            importlib.import_module(n)
        except Exception as exc:  # noqa: BLE001 -- the caller decides whether it needed it
            missing.append(f"{n} ({type(exc).__name__}: {str(exc)[:120]})")
    return missing


# ----------------------------------------------------------------------------------------------------------------------------------------------------- inside a template
def _set_env(env: Dict[str, str]) -> None:
    for k in [k for k in os.environ if k not in env]:
        del os.environ[k]
    for k, v in env.items():
        if os.environ.get(k) != v:
            os.environ[k] = v


def _serve(sock: socket.socket, st: _State) -> NoReturn:
    """One request after the other until the server closes its end. Never returns into the frames it was forked from."""
    try:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        while True:
            try:
                msg, fds = _recv(sock)
            except EOFError:
                break
            try:
                if msg["op"] == "template":
                    r = _fork_template(msg, fds, sock, st)
                else:
                    no = st.refuses(msg["env"])
                    r = {"no": no} if no else {"facts": st.facts} if msg["op"] == "fits" else {"pid": _fork_child(msg, fds, sock, st), "facts": st.facts}
            except Exception as exc:  # noqa: BLE001 -- the server starts the process the old way
                r = {"no": f"{type(exc).__name__}: {exc}"}
            finally:
                for fd in fds:
                    os.close(fd)
            _send(sock, r)
    except BaseException:  # noqa: BLE001 -- the server sees the closed end
        traceback.print_exc()
    finally:
        os._exit(0)


def _title(name: str) -> None:
    try:
        import setproctitle

        setproctitle.setproctitle(name)
    except Exception:  # noqa: BLE001 -- a name for ``ps``
        pass


def _fork_template(msg: Dict[str, Any], fds: List[int], sock: socket.socket, st: _State) -> Dict[str, Any]:
    """The template of a kind of card: the same process, with the modules that look at the card."""
    no = st.refuses(msg["env"])
    if no:
        return {"no": no}
    pid = os.fork()
    if pid:
        return {"pid": pid}
    try:
        sock.close()
        _serve(socket.socket(fileno=os.dup(fds[0])), preload(msg["env"], msg["modules"], st))
    except BaseException:  # noqa: BLE001
        traceback.print_exc()
    finally:
        os._exit(1)


def preload(env: Dict[str, str], modules: Union[Sequence[str], Callable[[], Sequence[str]]], base: Optional[_State] = None) -> _State:
    from flliper.srt import card_free_import as cf

    st, t0 = _State(), time.monotonic()
    st.reads = dict(base.reads) if base is not None else {}
    _set_env(env)
    cf.forget_card_answers()
    _title("flliper::rank_template")
    with EnvReads() as reads:
        with cf.CardFree() as guard:
            missing = _import(modules() if callable(modules) else modules)
    return _settle(st, guard, reads, dict(env), missing, t0)


def _fork_child(msg: Dict[str, Any], fds: List[int], sock: socket.socket, st: _State) -> int:
    r, w = os.pipe()
    middle = os.fork()
    if middle == 0:
        try:
            pid = os.fork()
            if pid == 0:
                os.close(r)
                os.close(w)
                sock.close()
                _child(msg, fds, st)
            os.write(w, struct.pack("<i", pid))
        finally:
            os._exit(0)
    os.close(w)
    try:
        got = os.read(r, 4)
    finally:
        os.close(r)
        os.waitpid(middle, 0)
    if len(got) != 4:
        raise TemplateError("the fork failed")
    return struct.unpack("<i", got)[0]


def _posture() -> Dict[str, Any]:
    """What a process has from its parent besides environment and descriptors: the server has changed it since the template was forked (``set_ulimit``: 65 535 open files, 64 MiB of stack)."""
    return dict(limits=[(r, resource.getrlimit(r)) for r in sorted({getattr(resource, n) for n in dir(resource) if n.startswith("RLIMIT_")})], cpus=sorted(os.sched_getaffinity(0)),
                nice=os.getpriority(os.PRIO_PROCESS, 0), policy=(os.sched_getscheduler(0), os.sched_getparam(0).sched_priority))


def _take(posture: Dict[str, Any]) -> None:
    for r, v in posture["limits"]:
        if resource.getrlimit(r) != tuple(v):
            resource.setrlimit(r, tuple(v))
    if sorted(os.sched_getaffinity(0)) != posture["cpus"]:
        os.sched_setaffinity(0, posture["cpus"])
    if os.getpriority(os.PRIO_PROCESS, 0) != posture["nice"]:
        os.setpriority(os.PRIO_PROCESS, 0, posture["nice"])
    if (os.sched_getscheduler(0), os.sched_getparam(0).sched_priority) != tuple(posture["policy"]):
        os.sched_setscheduler(0, posture["policy"][0], os.sched_param(posture["policy"][1]))
    # the size of a new thread's stack: glibc takes it from the limit when a program starts
    soft, attr, libc = resource.getrlimit(resource.RLIMIT_STACK)[0], (ctypes.c_char * 64)(), ctypes.CDLL(None)
    size = 8 << 20 if soft == resource.RLIM_INFINITY else max(16384, soft + 4095 & ~4095)
    if libc.pthread_getattr_default_np(attr) == 0 and libc.pthread_attr_setstacksize(attr, ctypes.c_size_t(size)) == 0:
        libc.pthread_setattr_default_np(attr)


def _child(msg: Dict[str, Any], fds: List[int], st: _State) -> NoReturn:
    """The new process: what the interpreter's start would have left, then the work."""
    code = 1
    try:
        end = time.monotonic() + 10.0
        while os.getppid() != msg["main"]:                       # the middle one is ending: from here on the server is the parent
            if time.monotonic() > end:
                raise TemplateError(f"parent is {os.getppid()}, not the server ({msg['main']})")
            time.sleep(0.0005)
        signal.signal(signal.SIGINT, signal.default_int_handler)
        _set_env({**msg["env"], **{k: v for k, v in st.writes.items() if msg["env"].get(k) in (None, st.env.get(k))}})
        _take(msg["posture"])
        _compat_boot.CARDS = None                                # it may ask NVML itself now
        _forget_cards()                                          # same kind, maybe another card
        _fresh_random()
        gc.enable()
        if msg.get("cwd"):
            os.chdir(msg["cwd"])
        if msg["kind"] == "process":
            data, _alive, tracker = fds[:3]                       # _alive: the server's sentinel is the other end of it
            sys.modules["__main__"] = types.ModuleType("__main__")   # the server's stands half run where the template was forked; ``spawn`` runs it anew, as ``__mp_main__``
            forkserver._forkserver._inherited_fds = fds[3:]
            resource_tracker._resource_tracker._fd = tracker
            code = spawn._main(data, os.dup(data))
        else:
            mod, func = msg["call"]
            sys.argv = [mod, *msg["argv"]]
            code = getattr(importlib.import_module(mod), func)([str(fds[int(a[3:])]) if a.startswith("@fd") else a for a in msg["argv"]])
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 0 if exc.code is None else 1
    except BaseException:  # noqa: BLE001 -- what the interpreter prints at its end
        traceback.print_exc()
    finally:
        try:
            atexit._run_exitfuncs()
            util._flush_std_streams()
        finally:
            os._exit(int(code or 0) & 0xFF)


def _forget_cards() -> None:
    from flliper.srt.card_free_import import forget_card_answers

    forget_card_answers()


def _fresh_random() -> None:
    """``random`` reseeds itself after a fork; numpy's global generator does not."""
    np = sys.modules.get("numpy")
    if np is not None:
        np.random.seed()


# ----------------------------------------------------------------------------------------------------------------------------------------------------------- the server
_ROOT: Optional[Channel] = None
_KINDS: Dict[Any, Channel] = {}
_PRELOAD = ""
_LATER: List[Tuple[int, str]] = []                                    # said before there is a logger
_WHY = "FLLIPER_RANK_TEMPLATE_WHY"


def start() -> bool:
    """The first line of the server's main module, before its imports: does them (and more), and forks the templates on the way. The first one has what is the same for every card, the second
    what the server's own view of the cards decides (the detokenizer has the same view)."""
    global _ROOT, _PRELOAD
    if not enabled():
        why = os.environ.pop(_WHY, "")
        if why:
            os.environ.pop(ENV)
            _LATER.append((logging.WARNING, f"{MARK} off: {why} -- the server has started itself again; every process imports for itself, as before"))
        return False
    import flliper
    import torch

    early = getattr(flliper, "_launcher", None)
    try:
        if early is not None:                                         # the package's own imports: what they read is written down
            early.__exit__()
            os.environ.pop(_compat_boot.NVML_CHECK, None)
        if _ROOT is not None or early is None or torch.version.cuda is None:
            _LATER.append((logging.WARNING, f"{MARK} off: NVML names no card, or {_compat_boot.NVML_CHECK} is set -- every process imports for itself, as before"))
            return False
        _PRELOAD = os.environ.get("LD_PRELOAD", "")
        _ahead()
        on = _start(early)
        if not on:
            _leave_all()
        return on
    finally:
        _compat_boot.CARDS = None                                     # from here on this process may ask NVML itself


def _ahead() -> None:
    """The template behind another driver, before anything else: its interpreter takes 18 s to import what its ranks need, the server 21 s until it asks for it, and then all ranks stood there 12 s for these two. It asks for no
    card, and the server's environment may still change: before a rank is forked from it, it is asked whether it fits (``foreign_rank.prepare_template``), and a new one starts where it does not. Nothing this function reads
    from the environment counts as read by an import, and its modules read nothing when they are imported."""
    if not os.environ.get("FLLIPER_FOREIGN_RANKS", "").strip() or os.environ.get(ENV_AHEAD, "1").strip().lower() in ("0", "false", "off", "no"):
        return
    try:
        from flliper.srt.entrypoints import foreign_rank

        foreign_rank.prepare_ahead(sys.argv[1:])
    except Exception as exc:  # noqa: BLE001 -- it is started later then, or the launch says by name what is wrong
        _LATER.append((logging.WARNING, f"{MARK} none ahead behind another driver: {type(exc).__name__}: {str(exc)[:300]}"))


def _start(early: EnvReads) -> bool:
    from flliper.srt import card_free_import as cf

    global _ROOT
    st = None
    for names, needed, name in ((FIRST + NEUTRAL, FIRST, "for every card"), (SERVER, SERVER, "for the server's own view")):
        if names is SERVER:
            for k, v in CUTE_LOG.items():
                os.environ.setdefault(k, v)
        before, t0, base = dict(os.environ), time.monotonic(), st
        with EnvReads() as reads, cf.CardFree() as guard:
            missing = _import(names)
        fatal = [m for m in missing if m.split(" ", 1)[0] in needed]
        if guard.unanswered or _compat_boot.UNANSWERED or fatal:      # this process itself may have drawn a wrong conclusion: once more from the beginning, without
            why = "; ".join([*guard.unanswered[:2], *_compat_boot.UNANSWERED[:2], *fatal[:2]])
            _leave_all()
            util._flush_std_streams()
            os.execve(sys.executable, [sys.executable, *sys.orig_argv[1:]], {**before, ENV: "0", _WHY: why[:400]})
        st = _State()
        st.reads = dict(base.reads) if base is not None else {k: w for k, w in early.names.items() if k != cf.NVML_CHECK}
        reads.threads = {**(early.threads if base is None else {}), **reads.threads}
        st = _settle(st, guard, reads, before, [], t0)
        st.writes = {}                                                # they are in the server's environment, which every child gets
        ch = None if st.no else _fork_from_here(st, name)
        if ch is None:
            _LATER.append((logging.WARNING, f"{MARK} off {name}: {st.no} -- these processes import for themselves, as before"))
            if _ROOT is None:
                return False
        elif _ROOT is None:
            _ROOT = ch
            _LATER.append((logging.INFO, f"{MARK} ON pid={ch.pid}: {st.facts}; the ranks and the detokenizer are forked from it and share these pages until one writes to them ({ENV}=0: every "
                                         "process imports for itself)" + (f"; not found: {'; '.join(missing)}" if missing else "")))
        else:
            _KINDS[st.kind or _key()] = ch
    return True


def _fork_from_here(st: _State, name: str) -> Optional[Channel]:
    from flliper.srt.utils.common import _set_child_subreaper

    try:
        a, b = socket.socketpair()
        if not _set_child_subreaper():
            raise OSError("PR_SET_CHILD_SUBREAPER refused")
    except OSError as exc:
        st.no = str(exc)
        return None
    pid = os.fork()
    if pid == 0:
        a.close()
        for c in (_ROOT, *_OTHERS):
            if c is not None:
                c.close()                                             # the server's end: with a copy of it alive that template never sees its end
        _title("flliper::rank_template")
        _serve(b, st)
    b.close()
    return Channel(a, name, pid)


def _say() -> None:
    while _LATER:
        logger.log(*_LATER.pop(0))


def active() -> bool:
    _say()
    return _ROOT is not None


def _unlike_an_exec() -> str:
    """What only an exec can bring into the child."""
    if os.environ.get("LD_PRELOAD", "") != _PRELOAD:
        return "LD_PRELOAD=" + os.path.basename(os.environ.get("LD_PRELOAD", "")) + " takes an exec"
    if os.fsdecode(spawn.get_executable()) != sys.executable:
        return "a wrapper stands before the interpreter"
    return ""


def _key() -> Any:
    from flliper.srt.card_free_import import kind_of, visible_cards

    return kind_of(visible_cards())


def prepare(modules: Sequence[str]) -> None:
    """For the card(s) the environment shows NOW: a template with ``modules``, unless there is one. Does not wait for its imports, so the kinds of cards import side by side."""
    if not active():
        return
    why = _unlike_an_exec()
    key = _key() if not why else None
    if key is None or key in _KINDS:
        if why:
            logger.info("%s not for these ranks: %s", MARK, why)
        return
    a, b = socket.socketpair()
    try:
        pid = _ROOT.ask({"op": "template", "env": dict(os.environ), "modules": list(modules)}, [b.fileno()])["pid"]
        _KINDS[key] = Channel(a, "for " + " + ".join(c[1] for c in key), pid)
    except TemplateError as exc:
        a.close()
        logger.warning("%s no template for %s: %s", MARK, [c[1] for c in key], exc)
    finally:
        b.close()


def modules_for(architectures: Sequence[str]) -> List[str]:
    """What a scheduler rank has loaded when it serves: the scheduler, the module of its model, under Form B the big ones its construction brings."""
    out = ["flliper.srt.managers.scheduler"]
    if str(os.environ.get("FLLIPER_FORMHP", "")).strip().lower() in ("1", "true", "yes", "on"):
        out += FORM_B
    from flliper.srt.models.registry import index_model_classes

    have = index_model_classes("flliper.srt.models")
    return out + [have[a] for a in architectures if a in have]


def modules_of_a_rank(server_args: Any) -> List[str]:
    try:
        return modules_for(getattr(server_args.get_model_config().hf_config, "architectures", None) or ())
    except Exception as exc:  # noqa: BLE001 -- each rank imports it itself then
        logger.info("%s the model's module is not in the templates: %s: %s", MARK, type(exc).__name__, exc)
        return modules_for(())


class _Popen(popen_fork.Popen):
    """The parent's half of a child a template forks: ``popen_forkserver``'s descriptors, ``popen_fork``'s wait."""

    method = "template"
    DupFd = popen_forkserver._DupFd

    def __init__(self, process_obj: Any, channel: Channel) -> None:
        self._fds: List[int] = []
        self._channel = channel
        super().__init__(process_obj)

    def duplicate_for_child(self, fd: int) -> int:
        self._fds.append(fd)
        return len(self._fds) - 1

    def _launch(self, process_obj: Any) -> None:
        prep, buf = spawn.get_preparation_data(process_obj._name), io.BytesIO()
        set_spawning_popen(self)
        try:
            reduction.dump(prep, buf)
            reduction.dump(process_obj, buf)
        finally:
            set_spawning_popen(None)
        ends = [*os.pipe(), *os.pipe()]                               # the sentinel's read and write end, the data's
        sentinel, alive, data, w = ends
        try:
            self.pid = self._channel.fork("process", dict(os.environ), [data, alive, resource_tracker.getfd(), *self._fds])
        except BaseException:
            os.close(sentinel)
            os.close(w)
            raise
        finally:
            os.close(alive)
            os.close(data)
        self.sentinel = sentinel
        with open(w, "wb") as f:
            f.write(buf.getbuffer())
        self.finalizer = util.Finalize(self, util.close_fds, (sentinel,))


class _Process(SpawnProcess):
    """``multiprocessing.Process``, out of a template where one fits."""

    @staticmethod
    def _Popen(process_obj: Any) -> Any:
        why = _unlike_an_exec()
        if not why:
            for ch in dict.fromkeys(c for c in (_KINDS.get(_key()), _ROOT) if c is not None):
                try:
                    p = _Popen(process_obj, ch)
                    logger.info("%s pid=%d forked %s%s", MARK, p.pid, ch.name, f" (not {why})" if why else "")
                    return p
                except TemplateError as exc:
                    why = f"{ch.name}: {exc}"
        logger.info("%s a process starts the old way (its own imports): %s", MARK, why or "no template")
        return popen_spawn_posix.Popen(process_obj)


def process(**kw: Any) -> Any:
    """``multiprocessing.Process(**kw)`` for a rank or the detokenizer."""
    import multiprocessing as mp

    return _Process(**kw) if active() else mp.Process(**kw)


class ForkedChild:
    """The members of a ``subprocess.Popen`` its users need, over a child of ours that a template has forked."""

    def __init__(self, pid: int) -> None:
        self.pid, self.returncode = int(pid), None

    def poll(self) -> Optional[int]:
        if self.returncode is None:
            try:
                pid, sts = os.waitpid(self.pid, os.WNOHANG)
            except ChildProcessError:
                self.returncode = 255                                 # somebody else has taken its exit code
            else:
                if pid == self.pid:
                    self.returncode = os.waitstatus_to_exitcode(sts)
        return self.returncode

    def wait(self, timeout: Optional[float] = None) -> int:
        end = None if timeout is None else time.monotonic() + timeout
        while self.poll() is None:
            if end is not None and time.monotonic() >= end:
                raise subprocess.TimeoutExpired(f"pid {self.pid}", timeout)
            time.sleep(0.02)
        return self.returncode

    def send_signal(self, sig: int) -> None:
        if self.poll() is None:
            os.kill(self.pid, sig)

    def terminate(self) -> None:
        self.send_signal(signal.SIGTERM)

    def kill(self) -> None:
        self.send_signal(signal.SIGKILL)


# ------------------------------------------------------------------------------------------------------------------------------------- behind another driver / interpreter
_OTHERS: List[Channel] = []


def exec_template(argv: Sequence[str], env: Dict[str, str], cwd: Optional[str], name: str, ahead: bool = False) -> Optional[Channel]:
    """A template in another interpreter: ``argv`` + ``--template-fd N`` must end in :func:`serve_exec`. None when templates are off (``ahead``: the server's own come later)."""
    if not ahead and not active():
        return None
    a, b = socket.socketpair()
    p = subprocess.Popen([*argv, "--template-fd", str(b.fileno())], env=env, pass_fds=(b.fileno(),), cwd=cwd, stdin=subprocess.DEVNULL)
    b.close()
    ch = Channel(a, name, p.pid)
    ch.popen = p
    _send(a, {"env": env})
    _OTHERS.append(ch)
    return ch


def leave(ch: Channel) -> None:
    """A template of :func:`exec_template` nobody forks from: it ends, whatever it is doing."""
    _OTHERS.remove(ch)
    ch.close()
    ch.popen.kill()
    ch.popen.wait()


def _leave_all() -> None:
    for ch in list(_OTHERS):
        leave(ch)


def serve_exec(fd: int, modules: Sequence[str]) -> NoReturn:
    """The other side of :func:`exec_template`. What the wrapper has put into the environment (library path, preload hook) every child gets as well. ``modules``: names, or ``@`` and an architecture each: what
    :func:`modules_for` says a rank of that model needs (who starts it ahead has no list yet)."""
    import flliper

    early = getattr(flliper, "_launcher", None)
    if early is not None:
        early.__exit__()
        os.environ.pop(_compat_boot.NVML_CHECK, None)
    sock = socket.socket(fileno=fd)
    msg, _ = _recv(sock)
    here = dict(os.environ)
    st = preload(here, functools.partial(modules_for, [m[1:] for m in modules]) if modules[0].startswith("@") else modules)
    if early is None:
        st.no = st.no or "NVML names no card"
    else:
        st.reads.update((k, w) for k, w in early.names.items() if k != _compat_boot.NVML_CHECK)
        if st.no and early.threads:
            st.no += f" ({'; '.join(f'{n} came with {who}' for n, who in early.threads.items())})"
    st.env = msg["env"]
    st.writes = {**{k: v for k, v in here.items() if msg["env"].get(k) != v}, **st.writes}
    _serve(sock, st)


def finish() -> None:
    """Every process is started: the templates end, and with them the pages nobody else has any more."""
    global _ROOT
    if _ROOT is None and not _OTHERS:
        return
    chs = [c for c in (_ROOT, *_KINDS.values(), *_OTHERS) if c is not None]
    for c in chs:
        c.close()
    end = time.monotonic() + 5.0
    left = {c.pid for c in chs}
    while left and time.monotonic() < end:
        for pid in list(left):
            try:
                if os.waitpid(pid, os.WNOHANG)[0]:
                    left.discard(pid)
            except ChildProcessError:                                 # a kind's template is a child of the first one until that has ended
                if not os.path.exists(f"/proc/{pid}"):
                    left.discard(pid)
        time.sleep(0.01)
    for c in _OTHERS:
        c.popen.returncode = c.popen.returncode or 0
    _ROOT = None
    _KINDS.clear()
    _OTHERS.clear()
    try:
        ctypes.CDLL(None).prctl(36, 0, 0, 0, 0)                       # PR_SET_CHILD_SUBREAPER off: a rank's orphans go to the container's init again
    except Exception:  # noqa: BLE001
        pass
    logger.info("%s the templates have ended (%d)%s", MARK, len(chs), "" if not left else f"; still there: {sorted(left)}")
