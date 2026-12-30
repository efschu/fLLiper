# SPDX-License-Identifier: Apache-2.0
"""formhp-einecode-rangstart-a (12.11.2026, Linie A stage a): the server starts a scheduler rank in a FOREIGN interpreter.

WHY. The V100 ranks of Form B run under their own kernel driver (580 ``nvidia_v``, reachable only through the private mount
namespace of ``formhp_v100_container/nvv_c.sh``) and their own venv (torch 2.10+cu128 with sm_70; the server's interpreter is torch
2.11+cu130 without it). Today ``v100_init.sh`` starts them OUTSIDE the server. The goal: they are the server's
ranks TP3/TP4, started by the same launch loop (``Engine._launch_scheduler_processes``) like the 3080s.

WHAT THE LOOP CANNOT DO. ``mp.Process`` is started with the parent's interpreter. ``multiprocessing.spawn.set_executable`` (the
pattern of ``utils/numa_utils._mp_set_executable``) does NOT carry a foreign interpreter: the spawn preparation hands the child the
PARENT's ``sys.path``, the V100 python then loads the parent's stdlib and dies with ``No module named '_random'`` (measured 12.11.
in the running container, /opt/venv python 3.12.3 torch 2.11 -> /opt/flliper/v100 python 3.12.8 torch 2.10). Plain
``subprocess.Popen`` WORKS (same measurement: own mount namespace, ``device_count`` 2 = the two V100 under 580, torch 2.10.0+cu128,
``sm_70`` in the arch list, an inherited pipe fd carries the answer back).

THE CONTRACT (this module is stdlib-only on purpose: the child side of the contract lives in the entry that stage b adds):
  * ``FLLIPER_FOREIGN_RANKS`` = JSON list of rank specs, e.g.
    ``[{"tp_rank": 3, "bdf": "0000:14:00.0"}, {"tp_rank": 4, "bdf": "0000:11:00.0"}]``; unset = no foreign rank, the launch loop
    is byte-identical to before (default path unchanged). Fields: ``tp_rank`` (required), ``python`` (the card's venv python,
    default the V100 cards' own environment, ``formhp_v100_home``), ``wrapper`` (the namespace wrapper put BEFORE the python: default the tree's
    ``nvv_c.sh``; ``""`` = none), ``entry`` (the script the child runs; default the tree's ``v100_rank.py`` until stage b adds the
    lean rank entry), ``bdf``, ``gpu_id`` (the ordinal INSIDE the card's namespace, default 0), ``env`` (extra ``K: V``), ``args`` (extra argv).
  * argv of the child: ``[wrapper] python -I entry --ready-fd N --payload FILE --tp-rank R --gpu-id G [--bdf B] [args...]``.
    ``-I`` is load-bearing: no PYTHONPATH / user site of the server can reach the foreign interpreter (M3, and the entry sets its own path).
  * the ready channel is the SAME kind of ``multiprocessing.Pipe(duplex=False)`` the loop gives every rank: the child gets the write
    end as an inherited fd (``pass_fds``) and sends the usual ``{"status": "ready", ...}`` dict;
    ``Engine._wait_for_scheduler_ready`` reads it unchanged. The parent closes its copy of the write end (otherwise a dead child never
    produces EOF and the wait polls until its liveness check).
  * ``ForeignRankProc`` carries the few members the engine and the ``SubprocessWatchdog`` use of an ``mp.Process``
    (``pid``, ``is_alive``, ``exitcode``, ``join``, ``terminate``, ``kill``, ``name``, ``daemon``).
  * environment of the child = ``env -i`` like ``v100_init.sh``: PATH/HOME/LANG, PYTHONDONTWRITEBYTECODE, every ``FLLIPER_*`` of the
    server EXCEPT the named ones in ``PEER_ENV_EXCLUDED`` (the same list, pinned against the shell array by a test), the spec's own
    ``env``. Nothing else leaks (no PYTHONPATH, PYTHONHOME, VIRTUAL_ENV, CUDA_VISIBLE_DEVICES of the 595 world).

Switch ``FLLIPER_FOREIGN_RANK_LAUNCH`` (default 1). With 0 and a spec naming the rank the launch REFUSES by name (never a silent
missing rank: the world would wait for it).

Fremdprojekte: Python ``subprocess`` / ``multiprocessing.connection`` (PSF) carry the whole mechanism; the pattern of a wrapper before
the interpreter and a payload by reference is in-tree (``utils/numa_utils``, ``utils/spawn_payload``). Nothing built beyond that.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import re
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from flliper.srt import formhp_v100_home

logger = logging.getLogger(__name__)

MARK = "FORMHP-FOREIGN-RANK"
ENV_SPECS = "FLLIPER_FOREIGN_RANKS"
ENV_SWITCH = "FLLIPER_FOREIGN_RANK_LAUNCH"

#: Same names and same reasons as ``PEER_ENV_EXCLUDED`` in formhp_v100_container/v100_init.sh (a test pins the two against each other).
PEER_ENV_EXCLUDED: Tuple[str, ...] = (
    "FLLIPER_V100_TMS_DIR",
    "FLLIPER_V100_TMS_SO",
    "FLLIPER_REVISION_NF",
    "FLLIPER_NVCC",
    "FLLIPER_V100_NVCC",
    "FLLIPER_V100_CACHE",
    "FLLIPER_V100_1CAT_SO_DIR",
)

_FLLIPER_NAME = re.compile(r"^FLLIPER_[A-Z0-9_]+$")


class ForeignRankError(RuntimeError):
    """A foreign rank cannot be specified / started -- named, never a silent missing rank."""


@dataclasses.dataclass(frozen=True)
class ForeignRankSpec:
    tp_rank: int
    python: str = dataclasses.field(default_factory=formhp_v100_home.python)
    wrapper: str = ""               # "" = none; filled with the tree's nvv_c.sh by :func:`parse_specs` when the key is absent
    entry: str = ""
    bdf: str = ""
    gpu_id: int = 0
    env: Tuple[Tuple[str, str], ...] = ()
    args: Tuple[str, ...] = ()
    mode: str = "auto"           # "peer" (the lean peer entry, an external board rank), "scheduler" (the REAL run_scheduler_process of a rank-world member), "auto" = scheduler for tp_rank < tp_size, else peer


def _tree_container_dir() -> str:
    # <tree>/python/flliper/srt/entrypoints/foreign_rank.py -> <tree>/python/flliper/srt/layers/moe/formhp_v100_container
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.normpath(os.path.join(here, "..", "layers", "moe", "formhp_v100_container"))


_KNOWN = {"tp_rank", "python", "wrapper", "entry", "bdf", "gpu_id", "env", "args", "mode"}


def _promoted(raw: List[Any]) -> List[Any]:
    """formhp_topology.promote_specs over the environment of this process (the same view the planner and the launcher have of the specs)."""
    from flliper.srt import formhp_topology as _ft

    return _ft.promote_specs(raw, os.environ)


def apply_v100_as_rank(environ: Optional[Dict[str, str]] = None) -> int:
    """LA13B: ONE call in the launcher and in the server before the first rank is started. When ``FLLIPER_FOREIGN_RANKS`` has specs that :func:`_promoted` turns into world members (no explicit
    mode), the members are RANKS of the world -- nobody is outside it: ``FLLIPER_FORMHP_EXTERNAL_PEERS`` goes down by their number (what ``foreign_world_boot.WorldPlan.env`` sets by hand: 0) and
    ``DREI_V100_PEERS`` (the board peers v100_init.sh would start) is emptied, both named once. Returns the number of promoted members (0: nothing changed, the environment is untouched)."""
    e = os.environ if environ is None else environ
    raw_text = str(e.get(ENV_SPECS, "") or "").strip()
    if not raw_text:
        return 0
    try:
        raw = json.loads(raw_text)
    except ValueError:
        return 0
    from flliper.srt import formhp_topology as _ft

    if not isinstance(raw, list):
        return 0
    promoted = _ft.promote_specs(raw, e)
    n = sum(1 for a, b in zip(raw, promoted) if isinstance(a, dict) and a is not b and a.get("mode") in (None, "", "auto") and isinstance(b, dict) and b.get("mode") == "scheduler")
    if n <= 0:
        return 0
    have = str(e.get(_ft.EXTERNAL_PEERS_ENV, "") or "").strip()
    if have.isdigit() and int(have) > 0:
        new = max(0, int(have) - n)
        e[_ft.EXTERNAL_PEERS_ENV] = str(new)
        logger.info("%s V100-AS-RANK: %d foreign rank(s) without a mode are world members (real scheduler ranks, card profile sm70); %s %s -> %d (nobody is outside the world)", MARK, n, _ft.EXTERNAL_PEERS_ENV, have, new)
    if str(e.get("DREI_V100_PEERS", "") or "").strip():
        logger.info("%s V100-AS-RANK: DREI_V100_PEERS=%r emptied (no board peer is started by v100_init.sh: the ranks start with the others)", MARK, e.get("DREI_V100_PEERS"))
        e["DREI_V100_PEERS"] = ""
    return n


def refuse_external_peer(spec: ForeignRankSpec, tp_rank: int) -> None:
    """LA14: the EXTERNAL peer form of a V100 (the lean ``v100_rank.py`` entry, runner ``formhp_v100_peer.serve_rank``, board join) is retired -- the card profile sm70 names no foreign runner
    (``CardProfile.rank_peer_module`` is empty) and the server starts the card as a rank of the world through :mod:`foreign_scheduler_main`. A spec that still asks for ``"mode": "peer"``
    (or the old form through ``FLLIPER_FORMHP_V100_AS_RANK=0``) is a named launch refusal, never a half-started peer. Raises :class:`ForeignRankError`."""
    raise ForeignRankError(
        f"{ENV_SPECS} rank {int(tp_rank)} (bdf {spec.bdf or '-'}) is an EXTERNAL V100 peer (mode {spec.mode!r} resolved to 'peer'): that form is retired (LA14: no foreign runner for card profile sm70). "
        f"Name the rank with \"mode\":\"scheduler\" (or no mode: it is a world member) and leave FLLIPER_FORMHP_V100_AS_RANK unset"
    )


def parse_specs(text: Optional[str]) -> Dict[int, ForeignRankSpec]:
    """``FLLIPER_FOREIGN_RANKS`` -> ``{tp_rank: spec}``. Empty / unset -> ``{}``. Every defect is a named :class:`ForeignRankError`."""
    if text is None or not str(text).strip():
        return {}
    try:
        raw = json.loads(text)
    except ValueError as exc:
        raise ForeignRankError(f"{ENV_SPECS} is not JSON: {exc}") from exc
    if not isinstance(raw, list) or not raw:
        raise ForeignRankError(f"{ENV_SPECS} must be a non-empty JSON list of rank specs, got {type(raw).__name__}")
    raw = _promoted(raw)   # LA13B: a spec without an explicit mode is a world member (formhp_topology.promote_specs)
    out: Dict[int, ForeignRankSpec] = {}
    cdir = _tree_container_dir()
    for i, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ForeignRankError(f"{ENV_SPECS}[{i}] must be an object, got {type(item).__name__}")
        unknown = sorted(set(item) - _KNOWN)
        if unknown:
            raise ForeignRankError(f"{ENV_SPECS}[{i}] has unknown field(s) {unknown} (known: {sorted(_KNOWN)})")
        if "tp_rank" not in item or isinstance(item["tp_rank"], bool) or not isinstance(item["tp_rank"], int) or item["tp_rank"] < 0:
            raise ForeignRankError(f"{ENV_SPECS}[{i}] needs a non-negative integer tp_rank")
        r = int(item["tp_rank"])
        if r in out:
            raise ForeignRankError(f"{ENV_SPECS} names tp_rank {r} twice")
        env = item.get("env", {})
        if not isinstance(env, dict) or any(not isinstance(k, str) or not isinstance(v, (str, int, float)) for k, v in env.items()):
            raise ForeignRankError(f"{ENV_SPECS}[{i}].env must be an object of name -> scalar")
        args = item.get("args", [])
        if not isinstance(args, list) or any(not isinstance(a, str) for a in args):
            raise ForeignRankError(f"{ENV_SPECS}[{i}].args must be a list of strings")
        wrapper = item["wrapper"] if "wrapper" in item else os.path.join(cdir, "nvv_c.sh")
        entry = item["entry"] if item.get("entry") else os.path.join(cdir, "v100_rank.py")
        out[r] = ForeignRankSpec(
            tp_rank=r,
            python=str(item.get("python") or formhp_v100_home.python()),
            wrapper=str(wrapper or ""),
            entry=str(entry),
            bdf=str(item.get("bdf", "")),
            gpu_id=int(item.get("gpu_id", 0)),
            env=tuple(sorted((k, str(v)) for k, v in env.items())),
            args=tuple(args),
            mode=_mode_of(item, i),
        )
    return out


MODES = ("auto", "peer", "scheduler")
SCHEDULER_MAIN = "foreign_scheduler_main.py"


def _mode_of(item: Dict[str, Any], i: int) -> str:
    m = item.get("mode", "auto")
    if m not in MODES:
        raise ForeignRankError(f"{ENV_SPECS}[{i}].mode must be one of {MODES}, got {m!r}")
    return m


def resolve_mode(spec: ForeignRankSpec, tp_size: int) -> str:
    """``peer`` or ``scheduler``: a rank INSIDE the rank world (tp_rank < tp_size) is a scheduler rank (the real ``run_scheduler_process`` of the server, in the card's interpreter), a rank
    outside it an external board peer (the lean entry). An explicit mode wins."""
    if spec.mode != "auto":
        return spec.mode
    return "scheduler" if int(spec.tp_rank) < int(tp_size) else "peer"


def default_peer_entry() -> str:
    """The entry a spec without ``entry`` gets (the lean V100 rank entry of the tree)."""
    return os.path.join(_tree_container_dir(), "v100_rank.py")


def scheduler_main_path() -> str:
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), SCHEDULER_MAIN)


DEFAULT_PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"


def member_env_pairs(spec: ForeignRankSpec, profile_name: str = "sm70", environ: Optional[Dict[str, str]] = None) -> Tuple[Tuple[str, str], ...]:
    """What a rank-WORLD member behind the second driver needs in its environment that the peer line never carried (it builds nothing through torch's extension loader): the server's
    ``TORCH_CUDA_ARCH_LIST`` (8.6;12.0 ...) and the image's CUDA 13 toolkit are for the 3080s / the 5090 -- the barlink BAR1 extension, every ``load_inline`` JIT of this process builds for
    ITS card with ITS card profile's toolchain: ``CUDA_HOME`` = the profile's nvcc root (CUDA 12.8: CUDA 13 has no sm_70; torch 2.10+cu128 refuses a 13.0 toolkit), ``PATH`` with its bin first,
    ``TORCH_CUDA_ARCH_LIST`` = the profile's capability. Explicit ``spec.env`` words win. The toolkit missing = no CUDA_HOME word (the named JIT error then says so in the rank's log)."""
    e = os.environ if environ is None else environ
    from flliper.srt import formhp_card_profile as cp

    prof = cp.by_name(profile_name)
    out: Dict[str, str] = {}
    nvcc = prof.nvcc
    if nvcc and os.path.isfile(nvcc):
        root = os.path.dirname(os.path.dirname(nvcc))
        out["CUDA_HOME"] = root
        out["PATH"] = f"{root}/bin:{DEFAULT_PATH}"
    out["TORCH_CUDA_ARCH_LIST"] = f"{prof.capability[0]}.{prof.capability[1]}"
    # formhp-einecode LA12fix (boot LA12B5, TP3 + TP4: "the 5 cards' slots (109, 138, 138, 106, 106) sum to 597 > 512 experts"): ``child_env`` leaves FLLIPER_FOREIGN_RANKS out of the child
    # (the peer line never read it), but a rank-WORLD member's boot plan asks it (``formhp_topology.world_member_count`` / ``world_member_cards`` in ``formhp_prepare_process``): without it the
    # member solved a plan with NO external cards -- not the plan of TP0..TP2 (the same plan on every rank is the rule) and one that over-buys slots. The member gets the server's value as it is.
    if e.get(ENV_SPECS):
        out[ENV_SPECS] = e[ENV_SPECS]
    given = dict(spec.env)
    return tuple(sorted((k, v) for k, v in out.items() if k not in given))


def with_member_env(spec: ForeignRankSpec, **kw) -> ForeignRankSpec:
    """``spec`` with :func:`member_env_pairs` added to its env (a world member's launch)."""
    return dataclasses.replace(spec, env=tuple(sorted(tuple(spec.env) + member_env_pairs(spec, **kw))))


def external_specs(tp_size: int, environ: Optional[Dict[str, str]] = None) -> Dict[int, ForeignRankSpec]:
    """The specs OUTSIDE the TP world (``tp_rank >= tp_size``): foreign ranks the launch loop's ``range(tp_size)`` never reaches (the V100
    peers of Form B are external board ranks 3 and 4 beside a TP world of 3). Same switch rule as :func:`spec_for_rank`."""
    e = os.environ if environ is None else environ
    out = {r: s for r, s in parse_specs(e.get(ENV_SPECS)).items() if r >= int(tp_size)}
    if out and not launch_enabled(e):
        raise ForeignRankError(
            f"{ENV_SPECS} names foreign rank(s) {sorted(out)} outside the TP world but {ENV_SWITCH}=0: they would be missing "
            f"(remove them from {ENV_SPECS} or switch the launch on)"
        )
    return out


def launch_enabled(environ: Optional[Dict[str, str]] = None) -> bool:
    e = os.environ if environ is None else environ
    return str(e.get(ENV_SWITCH, "1")).strip().lower() not in ("0", "false", "off", "no")


def spec_for_rank(tp_rank: int, environ: Optional[Dict[str, str]] = None) -> Optional[ForeignRankSpec]:
    """The launch loop's one question per rank: is THIS rank a foreign one? ``None`` for every rank of a server without
    ``FLLIPER_FOREIGN_RANKS`` (the default path); a spec naming the rank while the switch is off is a named refusal."""
    e = os.environ if environ is None else environ
    specs = parse_specs(e.get(ENV_SPECS))
    spec = specs.get(int(tp_rank))
    if spec is None:
        return None
    if not launch_enabled(e):
        raise ForeignRankError(
            f"{ENV_SPECS} names tp_rank {tp_rank} as a foreign rank but {ENV_SWITCH}=0: the rank would be missing and the world would wait for it "
            f"(remove the rank from {ENV_SPECS} or switch the launch on)"
        )
    return spec


#: what the engine configured for ITS ranks (``_configure_nccl_env_for_colocation``, the CUDA connection count, torch switches) and a foreign rank needs once it is a member of the world
#: (review R2): passed from the server's environment to the child as they are.
_ENGINE_PASS = re.compile(r"^(NCCL_[A-Z0-9_]+|TORCH_[A-Z0-9_]+|CUDA_DEVICE_MAX_CONNECTIONS)$")
CUDA_CACHE_DEFAULT = "/root/.cache/flliper_v100/nv-compute-cache"
EVIDENCE_DEFAULT = "/var/lib/htsglang/evidence"


def child_env(spec: ForeignRankSpec, parent: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """``env -i`` like v100_init.sh's peer line: PATH/HOME/LANG, bytecode off, ``CUDA_CACHE_PATH`` (``DREI_V100_CUDA_CACHE``), ``FLLIPER_REVISION_NF``, the server's FLLIPER_* minus
    :data:`PEER_ENV_EXCLUDED` (named in ``DREI_V100_ENV_EXCLUDED`` like the shell does), the TMS pair (``DREI_V100_TMS_DIR`` when the package and a cu12 preload hook exist), the GPU core-dump
    pair (ON unless ``DREI_V100_GPU_COREDUMP=0``; file per rank in the evidence volume), what the engine configured for the world (NCCL_*, TORCH_*, CUDA_DEVICE_MAX_CONNECTIONS), the
    spec's ``env`` and last ``DREI_V100_PEER_ENV`` (K=V words: wins). Built from NOTHING: the server's Python world (PYTHONPATH, PYTHONHOME, VIRTUAL_ENV, CUDA_VISIBLE_DEVICES of the 595
    cards, LD_PRELOAD) cannot leak by construction."""
    import glob
    import shlex

    p = os.environ if parent is None else parent
    env: Dict[str, str] = {
        "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        "HOME": "/root",
        "LANG": "C.UTF-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "CUDA_CACHE_PATH": p.get("DREI_V100_CUDA_CACHE", CUDA_CACHE_DEFAULT),
    }
    if p.get("FLLIPER_REVISION_NF"):
        env["FLLIPER_REVISION_NF"] = p["FLLIPER_REVISION_NF"]
    seen_excluded = []
    for k in sorted(p):
        if _FLLIPER_NAME.match(k) and k not in (ENV_SPECS, ENV_SWITCH):
            if k in PEER_ENV_EXCLUDED:
                seen_excluded.append(k)
            else:
                env[k] = p[k]
        elif _ENGINE_PASS.match(k):
            env[k] = p[k]
    if seen_excluded:
        env["DREI_V100_ENV_EXCLUDED"] = ",".join(seen_excluded)
    evd = p.get("DREI_V100_LOG_DIR") or (p.get("FLLIPER_PDFLIP_EVIDENCE_DIR") or EVIDENCE_DEFAULT) + "/v100-peer"
    if str(p.get("DREI_V100_GPU_COREDUMP", "1")) != "0":
        env["CUDA_ENABLE_COREDUMP_ON_EXCEPTION"] = "1"
        env["CUDA_ENABLE_CPU_COREDUMP_ON_EXCEPTION"] = "0"
        env["CUDA_COREDUMP_FILE"] = f"{evd}/v100-r{spec.tp_rank}-%h.%p.nvcudmp"
    tms = formhp_v100_home.tms_dir(p)
    if os.path.isdir(os.path.join(tms, "torch_memory_saver")):
        hooks = sorted(glob.glob(os.path.join(tms, "torch_memory_saver_hook_mode_preload_cu12_ring_current.so"))) or sorted(
            glob.glob(os.path.join(tms, "torch_memory_saver_hook_mode_preload_cu12*.so")))
        if hooks:
            env["FLLIPER_V100_TMS_DIR"] = tms
            env["FLLIPER_V100_TMS_SO"] = hooks[0]
    for k, v in spec.env:
        env[k] = v
    for word in shlex.split(p.get("DREI_V100_PEER_ENV", "")):
        if "=" in word:
            k, _, v = word.partition("=")
            env[k] = v
    return env


def child_argv(spec: ForeignRankSpec, ready_fd: int, payload: str) -> List[str]:
    argv: List[str] = []
    if spec.wrapper:
        argv.append(spec.wrapper)
    argv += [spec.python, "-I", spec.entry, "--ready-fd", str(int(ready_fd)), "--payload", str(payload),
             "--tp-rank", str(spec.tp_rank), "--gpu-id", str(spec.gpu_id)]
    if spec.bdf:
        argv += ["--bdf", spec.bdf]
    argv += list(spec.args)
    return argv


class ForeignRankProc:
    """The members of an ``mp.Process`` the engine, ``_wait_for_scheduler_ready`` and ``SubprocessWatchdog`` use, over a ``Popen``."""

    def __init__(self, popen: subprocess.Popen, name: str):
        self._p = popen
        self.name = name
        self.daemon = False

    @property
    def pid(self) -> int:
        return self._p.pid

    @property
    def exitcode(self) -> Optional[int]:
        return self._p.poll()

    def is_alive(self) -> bool:
        return self._p.poll() is None

    def join(self, timeout: Optional[float] = None) -> None:
        try:
            self._p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            pass

    def terminate(self) -> None:
        if self._p.poll() is None:
            self._p.terminate()

    def kill(self) -> None:
        if self._p.poll() is None:
            self._p.kill()


#: the template of the rank-world members behind the second driver (srt/rank_template.py): (what stands before the entry, the channel, its working directory)
_TEMPLATE: Optional[Tuple[Tuple[str, str, str], Any, Optional[str]]] = None
#: what :func:`prepare_ahead` has started and :func:`prepare_template` has not looked at yet (:func:`_template_of`)
_AHEAD: Optional[Tuple[Tuple[str, str, str], Any, Optional[str], Dict[str, str], float]] = None


def _core_dir(environ: Optional[Dict[str, str]] = None) -> Optional[str]:
    """v100_init.sh: the peer's cwd is a core directory in the evidence volume, never the container's writable layer."""
    e = os.environ if environ is None else environ
    cand = os.path.join(e.get("FLLIPER_PDFLIP_EVIDENCE_DIR") or EVIDENCE_DEFAULT, "core", f"v100-peer-{time.strftime('%m%d_%H%M%S')}")
    try:
        os.makedirs(cand, exist_ok=True)
        return cand
    except OSError:
        return None


def _template_of(first: ForeignRankSpec, modules: Sequence[str], environ: Optional[Dict[str, str]] = None, ahead: bool = False) -> Tuple[Tuple[str, str, str], Any, Optional[str], Dict[str, str], float]:
    """The interpreter behind ``first``'s wrapper that becomes the template: (wrapper, python and entry; its channel; its folder; the environment it was started with; when)."""
    from flliper.srt import rank_template

    cwd, env = _core_dir(environ), child_env(first, environ)
    ch = rank_template.exec_template([*([first.wrapper] if first.wrapper else []), first.python, "-I", first.entry, "--template-modules", ",".join(modules)], env, cwd,
                                     f"behind {os.path.basename(first.wrapper) or first.python}", ahead=ahead)
    return (first.wrapper, first.python, first.entry), ch, cwd, env, time.monotonic()


def _architectures(argv: Sequence[str]) -> List[str]:
    """How the checkpoint of a server's command line names its model; [] = it cannot be read off yet."""
    for i, a in enumerate(argv):
        name, given, value = a.partition("=")
        if name in ("--model-path", "--model"):
            try:
                with open(os.path.join(value if given else argv[i + 1], "config.json"), encoding="utf-8") as fh:
                    return [str(x) for x in json.load(fh).get("architectures") or ()]
            except (OSError, ValueError, IndexError, AttributeError):
                return []
    return []


def prepare_ahead(argv: Sequence[str]) -> None:
    """:func:`prepare_template` as the server's first step (``rank_template._ahead``), for what the start's environment and the command line ``argv`` say by themselves: the cards of the ranks, their interpreter, the model.
    Nothing where they do not. The process's own environment is only read."""
    global _AHEAD
    from flliper.srt.entrypoints import foreign_rank_cards

    archs, env = _architectures(argv), dict(os.environ)
    if not archs or not launch_enabled(env):
        return
    apply_v100_as_rank(env)
    specs = [s for _r, s in sorted(foreign_rank_cards.bound_specs_from_env(env).items()) if s.mode == "scheduler"]
    if len(specs) < 2:
        return
    _AHEAD = _template_of(with_member_env(dataclasses.replace(specs[0], entry=scheduler_main_path()), environ=env), ["@" + a for a in archs], env, ahead=True)


def _ahead_fits(specs: Sequence[ForeignRankSpec]) -> bool:
    """Whether the ranks ``specs`` can be forked from the template :func:`prepare_ahead` has started: the same interpreter, the same for everything the wrapper decides by, and nothing an import has read has changed. Waits for
    its imports, which began before the server's own."""
    global _TEMPLATE, _AHEAD
    from flliper.srt import rank_template

    (like, ch, cwd, was, t0), _AHEAD = _AHEAD, None
    asked, now = time.monotonic(), child_env(specs[0])
    changed = sorted(k for k in {*now, *was} if now.get(k) != was.get(k))
    try:
        for s in specs:
            if (s.wrapper, s.python, s.entry) != like:
                raise rank_template.TemplateError("the ranks start through another interpreter")
            env = child_env(s)
            other = sorted(k for k in {*env, *was} if (k.startswith("LD_") or k in ("PATH", "FLLIPER_V100_TMS_SO")) and env.get(k) != was.get(k))
            if other:
                raise rank_template.TemplateError(f"another environment for the wrapper: {', '.join(other)}")
            ch.fits(env)
    except rank_template.TemplateError as exc:
        rank_template.leave(ch)
        logger.warning("%s the template that was started ahead does not fit, a new one is started: %s", MARK, exc)
        return False
    logger.info("%s the template was started %.1f s before it was asked for; it answered after %.1f s; changed since, and read by no import: %s", MARK, asked - t0, time.monotonic() - asked,
                ", ".join(changed[:24]) + (f" and {len(changed) - 24} more" if len(changed) > 24 else "") or "nothing")
    _TEMPLATE = (like, ch, cwd)
    return True


def prepare_template(specs: Sequence[ForeignRankSpec], modules: Sequence[str], least: int = 2) -> None:
    """ONE interpreter behind the wrapper for all rank-world members that start alike: it imports what they need, and :func:`launch_scheduler_rank` forks them from it (each V100 rank
    imported some 650 MiB for itself). They have the same driver, the same namespace and one card each (CUDA_VISIBLE_DEVICES = its UUID). Fewer than ``least`` members, or no templates:
    nothing. One that stands already (:func:`prepare_ahead`) is taken if it fits."""
    global _TEMPLATE
    from flliper.srt import rank_template

    if len(specs) < max(1, least) or not rank_template.active():
        return
    specs = [with_member_env(dataclasses.replace(s, entry=scheduler_main_path())) for s in specs]
    first = specs[0]
    if any((s.wrapper, s.python) != (first.wrapper, first.python) for s in specs):
        logger.info("%s no template: the ranks start through different interpreters", MARK)
        return
    if _AHEAD is not None and _ahead_fits(specs):
        return
    try:
        _TEMPLATE = _template_of(first, modules)[:3]
    except OSError as exc:
        logger.warning("%s no template: %s: %s", MARK, type(exc).__name__, exc)


def from_template(spec: ForeignRankSpec, payload: str, environ: Optional[Dict[str, str]],
                  call: Tuple[str, str] = ("flliper.srt.entrypoints.foreign_scheduler_main", "run")) -> Optional[Tuple["ForeignRankProc", Any]]:
    """The rank out of the template (``call`` with the arguments its own interpreter would get), or None: start it the old way."""
    import multiprocessing as mp

    from flliper.srt import rank_template

    if _TEMPLATE is None or _TEMPLATE[0] != (spec.wrapper, spec.python, spec.entry):
        return None
    reader, writer = mp.Pipe(duplex=False)
    argv = child_argv(spec, 0, payload)
    argv = argv[argv.index("--ready-fd"):]
    argv[argv.index("--ready-fd") + 1] = "@fd0"
    try:
        pid = _TEMPLATE[1].fork("call", child_env(spec, environ), [writer.fileno()], call=call, argv=argv, cwd=_TEMPLATE[2])
    except rank_template.TemplateError as exc:
        logger.warning("%s rank %d is started through its own interpreter: %s", MARK, spec.tp_rank, exc)
        reader.close()
        return None
    finally:
        writer.close()
    logger.info("%s rank %d forked pid=%d %s (bdf=%s)", MARK, spec.tp_rank, pid, _TEMPLATE[1].name, spec.bdf or "-")
    return ForeignRankProc(rank_template.ForkedChild(pid), f"foreign_TP{spec.tp_rank}"), reader


def launch_scheduler_rank(spec: ForeignRankSpec, payload: str, *, environ: Optional[Dict[str, str]] = None,
                          cwd: Optional[str] = None) -> Tuple[ForeignRankProc, Any]:
    """Start one foreign rank. Returns ``(proc, reader)``: ``reader`` is the read end of the ready pipe (a ``multiprocessing`` Connection)."""
    import multiprocessing as mp

    for what, path in (("python", spec.python), ("entry", spec.entry)):
        if not os.path.isfile(path):
            raise ForeignRankError(f"foreign rank {spec.tp_rank}: {what} {path!r} does not exist" + (f" ({formhp_v100_home.hint()})" if what == "python" else ""))
    if spec.wrapper and not os.access(spec.wrapper, os.X_OK):
        raise ForeignRankError(f"foreign rank {spec.tp_rank}: wrapper {spec.wrapper!r} is missing or not executable")
    forked = from_template(spec, payload, environ)
    if forked is not None:
        _stop_late(forked[0].pid, spec.tp_rank)
        return forked
    if cwd is None:
        cwd = _core_dir(environ)
    reader, writer = mp.Pipe(duplex=False)
    fd = writer.fileno()
    argv = child_argv(spec, fd, payload)
    t0 = time.monotonic()
    try:
        popen = subprocess.Popen(argv, env=child_env(spec, environ), pass_fds=(fd,), cwd=cwd, stdin=subprocess.DEVNULL)
    except OSError as exc:
        reader.close()
        writer.close()
        raise ForeignRankError(f"foreign rank {spec.tp_rank}: cannot start {argv[:3]}: {exc}") from exc
    writer.close()   # the child holds the only write end now: its death is EOF on ``reader``
    _stop_late(popen.pid, spec.tp_rank)
    logger.info("%s rank %d started pid=%d via %s %s (bdf=%s gpu_id=%d, %.0f ms)", MARK, spec.tp_rank, popen.pid,
                spec.wrapper or "-", spec.python, spec.bdf or "-", spec.gpu_id, (time.monotonic() - t0) * 1e3)
    return ForeignRankProc(popen, f"foreign_TP{spec.tp_rank}"), reader


def _stop_late(pid: int, tp_rank: int) -> None:
    """rangstart-f: the ordered teardown -- this pid is stopped AFTER the host side by kill_process_tree (utils/common.register_late_stop)."""
    try:
        from flliper.srt.utils.common import register_late_stop

        register_late_stop(pid)
    except Exception as exc:  # noqa: BLE001 -- without it the old kill-all-at-once applies; named
        logger.warning("%s rank %d: late-stop registration failed (%s: %s) -- the shutdown kills this rank with the rest", MARK, tp_rank, type(exc).__name__, exc)


TICKET_SCHEMA = "formhp-rank-ticket/1"
TICKET_NAME = "formhp-rank-ticket-r{rank}.json"


def _scalar(v: Any) -> Any:
    return v if isinstance(v, (str, int, float, bool)) or v is None else str(v)


def ticket_hash(body: Dict[str, Any]) -> str:
    """sha256 over the canonical JSON of the ticket WITHOUT its own ``sha256`` field."""
    import hashlib

    clean = {k: v for k, v in body.items() if k != "sha256"}
    return hashlib.sha256(json.dumps(clean, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def build_ticket(spec: ForeignRankSpec, *, server_args: Any, port_args: Any, tp_rank: int, pp_rank: int, coords: Tuple[int, int, int], n_external: int,
                 shm_dir: str, environ: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """The RANK TICKET: what a foreign rank needs of the server's ``ServerArgs`` / ``PortArgs``, as plain JSON. ``ServerArgs``
    does not import in the lean hull of the V100 interpreter (torch 2.10, no transformers), and a pickle of it by class reference could never be read there. Every value is a scalar the
    server read with ``getattr`` (a missing attribute is ``null``, never an error), the hash makes a half-written / altered / foreign file a named refusal. Sections: ``rank`` (placement),
    ``card`` (identity of the card, stage c), ``board`` (the host's handshake directory and wait), ``world`` (what stage 3 needs to join the boot agreement on the CPU group; informational
    until then), ``server`` (for the log)."""
    import time as _time

    e = os.environ if environ is None else environ
    env = dict(spec.env)
    ga = lambda o, n: _scalar(getattr(o, n, None))  # noqa: E731
    tp_size = int(getattr(server_args, "tp_size", 0) or 0)
    nccl_port = getattr(port_args, "nccl_port", None)
    dist_addr = getattr(server_args, "dist_init_addr", None)
    init_method = f"tcp://{dist_addr}" if dist_addr else (f"tcp://127.0.0.1:{nccl_port}" if nccl_port else None)
    body: Dict[str, Any] = {
        "schema": TICKET_SCHEMA,
        "boot": f"{os.getpid()}-{_time.time_ns()}",
        "server_pid": os.getpid(),
        "rank": {"tp_rank": int(tp_rank), "tp_size": tp_size, "pp_rank": int(pp_rank), "gpu_id": int(spec.gpu_id), "attn_cp_rank": int(coords[0]), "moe_dp_rank": int(coords[1]),
                 "moe_ep_rank": int(coords[2])},
        "card": {"bdf": spec.bdf, "profile": e.get("FLLIPER_FOREIGN_RANK_PROFILE", "sm70"), "uuid": env.get("FLLIPER_FOREIGN_RANK_CARD_UUID"),
                 "total_mib": _scalar(env.get("FLLIPER_FOREIGN_RANK_CARD_TOTAL_MIB"))},
        "board": {"shm_dir": shm_dir, "wait_s": float(e.get("DREI_V100_WAIT_S", e.get("DREI_V100_WAIT", 1200))), "external_peers": int(n_external)},
        "world": {"init_method": init_method, "nccl_port": _scalar(nccl_port), "dist_init_addr": _scalar(dist_addr), "world_size": tp_size + int(n_external), "cpu_backend": "gloo"},
        "server": {"model_path": ga(server_args, "model_path"), "served_model_name": ga(server_args, "served_model_name"), "host": ga(server_args, "host"), "port": ga(server_args, "port")},
    }
    body["sha256"] = ticket_hash(body)
    return body


def write_ticket(ticket: Dict[str, Any], shm_dir: str) -> str:
    """Atomic write (tmp + rename) of ``<shm_dir>/formhp-rank-ticket-r<rank>.json``; returns the path. The PREP step removes a dead boot's tickets by this exact name."""
    path = os.path.join(shm_dir, TICKET_NAME.format(rank=ticket["rank"]["tp_rank"]))
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(ticket, f, sort_keys=True, indent=1)
    os.replace(tmp, path)
    return path


def read_ticket(path: str) -> Dict[str, Any]:
    """Load and VERIFY a ticket (schema, hash); every defect a ``ValueError`` naming it. Pure stdlib: the rank entry has its own copy of the check in the lean hull (a test pins both)."""
    try:
        with open(path) as f:
            t = json.load(f)
    except (OSError, ValueError) as exc:
        raise ValueError(f"rank ticket {path!r} unreadable: {exc}") from exc
    if not isinstance(t, dict) or t.get("schema") != TICKET_SCHEMA:
        raise ValueError(f"rank ticket {path!r}: schema {t.get('schema') if isinstance(t, dict) else type(t).__name__!r}, want {TICKET_SCHEMA!r}")
    if t.get("sha256") != ticket_hash(t):
        raise ValueError(f"rank ticket {path!r}: sha256 mismatch (a half-written or altered file)")
    return t


def payload_path(payload: Any) -> str:
    """The file a ``spawn_payload.by_reference`` stand-in names; an inline object (not picklable standalone) is refused by name."""
    path = getattr(payload, "path", None)
    if not isinstance(path, str) or not path:
        raise ForeignRankError("the rank arguments are not picklable standalone (spawn_payload.by_reference returned the object itself): "
                               "a foreign rank gets its arguments by file reference only")
    return path
