"""v100_rank -- the LEAN entry of a Tesla V100 rank: ONE source tree, imported under the V100 interpreter (formhp-v100rank-1109, plan S1).

ONE code
for host, 3080 and V100. The V100 process stays a process of its own (torch 2.10+cu128 / driver 580 under nvv_c; nothing of that can be
shared), but it imports the SAME flliper tree. What stops a plain ``import flliper`` there is only the package ``__init__`` of the chain
(``flliper`` pulls transformers + the frontend, ``flliper.srt.layers.moe`` pulls moe_runner -> server_args -> configs); the modules below
them are light (plan ein-code-v100-host-1109: 70 modules, third parties only torch / numpy / triton / safetensors). So this entry:

  1. appends ``<tree>/python`` to ``sys.path`` (AFTER the venv: a name the venv has itself is never shadowed by the tree),
  2. arms the LEAN GUARD: a ``sys.meta_path`` finder that turns every import of transformers / sgl_kernel / flashinfer / msgspec into a
     NAMED ModuleNotFoundError (reason, importing module; one log line per package) -- a heavy or sm86-bound package never gets into the
     V100 process silently; code that guards its import (``except ImportError``) sees the package as absent, as it is in this venv,
  3. puts STUB packages in place of the four package ``__init__`` (``flliper``, ``.srt``, ``.srt.layers``, ``.srt.layers.moe``): a
     ``ModuleType`` with the real directory as ``__path__`` and a package ``ModuleSpec``, so the submodules import from the real files
     and the heavy ``__init__`` never runs,
  4. ``flliper._compat_boot.bridge_environ()`` (the canonical env spelling, as the first statement of the real ``flliper/__init__``),
  5. starts ``flliper.srt.layers.moe.formhp_v100_peer`` with ``runpy`` (``python -m`` semantics: ``__main__`` is the peer module).

One acceptance line per start, the peer log carries it:  ``V100-LEAN tree=<sha> module=<n> schwer=<k> profil=sm70 import_ms=<x> ...``
(``module`` = flliper modules loaded, stubs not counted; ``schwer`` = heavy packages found in ``sys.modules`` -- counted from the interpreter,
not from the guard's own bookkeeping; ``abgelehnt`` = the names the guard turned away.) The boot line stands BEFORE the peer's imports, so
it says little about them: the closing line ``V100-LEAN END module= schwer= abgelehnt=`` (atexit) carries the state at the END of the process;
acceptance = no ``ABGELEHNT`` line over the whole boot + the gate line ``OK``.

A BUILD FAULT of this entry itself (stub, guard, sys.path, required module, peer module missing) ends with rc ``EXIT_BUILD`` (78) after a named
``V100-LEAN FEHLER`` line + traceback: v100_init.sh refuses on it (no docker restart loop for a fault no restart cures).
A PROBE (``importlib.util.find_spec`` of a heavy name) answers None ("absent"); only a real import fails, named.

``--lean-dry-run`` (first argument) is the GATE mode: set up as above, import the required hull (``LEAN_ROOTS``, overridable by
``DREI_V100_LEAN_ROOTS`` = comma list), then the PEER CHAIN (the peer module and its by-path loaders, the stage's loaders, the 1Cat native ops
with ``cuda_ok=False``, the wheel's ``fused_gdn_prefill_post_conv``; ``DREI_V100_LEAN_CHAIN`` = comma list of loader names / ``off`` / ``auto``; by default every argument-free ``load_*_lib`` of the peer
beyond the fixed list is run as well, except the loaders named in the peer's ``GATE_SKIP_LOADERS`` and any whose name says it builds
(``build`` / ``jit`` as a word of the name): a loader never builds in the gate), print
the line, exit -- the peer is NOT started and NO DEVICE IS VISIBLE: the dry run sets ``CUDA_VISIBLE_DEVICES=""`` itself before any import (review S1 B1). It
can still touch the CUDA driver without a device: the 1Cat wheel's ``flash_qla`` import (``stage.load_onecat`` -> ``load_native_ops``) calls cuInit, which opens the
driver nodes but creates no context and no VRAM. rc 0 only if every required module and chain step went through, ``schwer=0``
and the hull itself loaded no ``vllm`` (the 1Cat wheel's top-level package; the stage's own loaders may import it).

The previous start path (``v100_init.sh``: ``DREI_V100_SCRIPT=<tree>/.../formhp_v100_peer.py``, the peer file started directly, never
importing flliper) stays as the named emergency path; there the AST test ``test_formhp_pf2b_v100stage_1109`` ("the peer imports no
flliper") still holds. For THIS path the guard and the LEAN line are the check.

Bytecode: ``-I`` ignores ``PYTHONDONTWRITEBYTECODE``, so ``main()`` sets ``sys.dont_write_bytecode`` itself (the gate and the peer start write no ``__pycache__`` into the tree).

stdlib only. S1 changes no logic of the peer: it only changes HOW the peer file is loaded.
"""
from __future__ import annotations

import atexit
import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import os
import re
import runpy
import sys
import time
import traceback
import types
from typing import Dict, List, Optional, Sequence, Tuple

#: heavy / sm86-bound packages that must never enter the V100 process (plan S1: transformers, sgl_kernel, flashinfer, msgspec)
HEAVY: Tuple[str, ...] = ("transformers", "sgl_kernel", "flashinfer", "msgspec")
#: the card profile of this entry (the card-profile module is a later stage; a V100 rank is sm70 by construction)
PROFILE = "sm70"
#: the packages whose real ``__init__`` must never run here
STUB_PACKAGES: Tuple[str, ...] = ("flliper", "flliper.srt", "flliper.srt.layers", "flliper.srt.layers.moe")
PEER_MODULE = "flliper.srt.layers.moe.formhp_v100_peer"
DRY_FLAG = "--lean-dry-run"
#: exit code of a BUILD FAULT of this entry itself (stub / guard / sys.path / required module / peer module missing): a static fault that a
#: restart cannot cure. v100_init.sh treats "dead rc=78 right after start" like its REFUSED (named line, STATE=refused, no docker restart loop).
EXIT_BUILD = 78
#: the loaders of the peer module the gate runs in the dry run (all by file path, no CUDA); DREI_V100_LEAN_CHAIN = comma list replaces them
#: ("off" = no chain) and drops the stage / 1Cat steps that depend on the real stage module
PEER_LOADERS: Tuple[str, ...] = ("load_forms_lib", "load_end2_lib", "load_experts_lib", "load_roundclock_lib", "load_fs_event_lib",
                                 "load_vis_lib", "load_ingest_lib", "load_pfkern_lib")
#: loaders the REAL peer has but a fixture peer (the tests' fake peers) need not: ``load_vramask_lib`` (desk/formhp-v100vramask-1110), ``load_pfpieces_lib`` and
#: ``load_peermemop_lib`` (normal imports since einecode S2): run when the peer has them, silently absent when it has not (review S1 B3: a merge of those branches does not
#: turn the loader-list test red). Every loader of the real peer is still run by the gate -- required or optional, none is skipped.
PEER_LOADERS_OPTIONAL: Tuple[str, ...] = ("load_vramask_lib", "load_pfpieces_lib", "load_peermemop_lib", "load_rows_lib")   # rows: formhp_peer_rows, the loader the gate inventory test (test_formhp_v100_rank_1109) found missing on B4 (einecode A-L did the same)
#: the peer's own list of ``load_*_lib`` names the gate must not run (attribute ``GATE_SKIP_LOADERS`` of the peer module), and the word rule below: a loader that
#: builds (nvcc / JIT) never runs automatically in the gate (review S1 B2)
SKIP_LOADERS_ATTR = "GATE_SKIP_LOADERS"
BUILDING_NAME = re.compile(r"(^|_)(build|jit)(_|$)")
#: plan "ein Code" S1 follow-up (10.11.): a loader the peer gets AFTER this list was written (``load_vramask_lib`` of desk/formhp-v100vramask-1110, ...)
#: must not slip past the gate: every ``load_*_lib`` of the peer module that takes no argument is run as well (DREI_V100_LEAN_CHAIN=auto = ONLY
#: these). The fixed list above stays the REQUIRED part (a renamed / dropped loader is a red step, not a silently smaller chain).
AUTO_LOADER_GLOB = ("load_", "_lib")
#: the required hull of the gate run: the modules the plan names for stages S1..S4 (roots of the 70-module closure)
LEAN_ROOTS: Tuple[str, ...] = (
    "flliper.srt.layers.moe.formhp_control",
    "flliper.srt.layers.moe.formhp_swap_cascade",
    "flliper.srt.layers.moe.formhp_graph_ops",
    "flliper.srt.layers.moe.formhp_v100_host",
    "flliper.srt.formhp_peer_graph",
    "flliper.srt.formhp_pf2b_exec",
    "flliper.srt.formhp_pf2b_link",
    "flliper.srt.formhp_pf2b_pools",
    "flliper.srt.formhp_pf2b_frame",
    "flliper.srt.formhp_pf2b_boot",
    "flliper.srt.formhp_pf2b_order",
    "flliper.srt.formhp_pf2b_program",
    # S5a (Ein Code): the stage service the V100 seat runs (the SAME WorkerStageService as the 3080), its region driver / END2 / card profile
    "flliper.srt.formhp_pf2b_stagesvc",
    "flliper.srt.formhp_pf2b_epreg",
    "flliper.srt.formhp_pf2b_end2",
    "flliper.srt.formhp_card_profile",
    "flliper.srt.formhp_pf2b_compute_1cat",     # the 1Cat stage compute part (the profile's builder; imports only light modules + torch)
    "flliper.srt.formhp_vram_ledger",
    "flliper.srt.formhp_vram_haus",
    "flliper.srt.formhp_plan",
    "flliper.srt.registry.nvml",
    "flliper.srt.environ",
    # einecode S2: the sources the V100 peer / experts / room import their protocol numbers, rules and instruments from (one definition each)
    "flliper.srt.layers.moe.formhp_exchange",
    # rangstart-b (12.11.): the event line of the rank entry (the server's ready message); stdlib only
    "flliper.srt.layers.moe.formhp_v100_rank_notice",
    # einecode R2b: the V100's exchange is the real FormhpExchangeV2 over the Bar1ExchangeTransport (the 3080's push transport) with the Bar1Like shim of the host window
    "flliper.srt.layers.moe.formhp_transport",
    "flliper.srt.layers.moe.formhp_v100_exchange",
    "flliper.srt.layers.moe.formhp_swap_direct",
    "flliper.srt.layers.moe.formhp_swap_codec",
    "flliper.srt.layers.moe.formhp_ack_bell",
    "flliper.srt.layers.moe.formhp_fs_event",
    "flliper.srt.layers.moe.formhp_v100_forms",
    "flliper.srt.layers.moe.formhp_v100_experts",
    "flliper.srt.formhp_detach",
    "flliper.srt.formhp_placement",
    "flliper.srt.formhp_rows",
    "flliper.srt.feature_effect",
    "flliper.srt.formhp_v100_events_effect",
    "flliper.srt.formhp_v100_room",
    # idleloop I3B5 (13.11.): the V100's idle wait on the host's events (formhp_peerwake: stdlib only) and the idle figure (formhp_idle_kpi + the NVML reader formhp_power_probe: stdlib + ctypes, torch only inside the function)
    "flliper.srt.formhp_peerwake",
    "flliper.srt.formhp_idle_kpi",
    "flliper.srt.layers.moe.formhp_power_probe",
)


def log(msg: str) -> None:
    print(f"[v100rank {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------
# the guard
# ---------------------------------------------------------------------------------------------------------------------------------
def _importer() -> str:
    """The module that asked for the import: the first frame outside importlib and this file."""
    f = sys._getframe(2)
    while f is not None:
        name = f.f_globals.get("__name__", "?")
        if not (str(name).startswith(("importlib", "_frozen_importlib")) or f.f_code.co_filename == __file__):
            return str(name)
        f = f.f_back
    return "?"


_REAL_FIND_SPEC = importlib.util.find_spec


class LeanGuard(importlib.abc.MetaPathFinder):
    """Meta-path finder in front of every other finder: heavy top-level names are refused BY NAME (ModuleNotFoundError is an
    ImportError: guarded code falls back as in a venv without the package; unguarded code ends the boot with the reason)."""

    def __init__(self, heavy: Sequence[str] = HEAVY) -> None:
        self.heavy = tuple(heavy)
        self.rejected: Dict[str, str] = {}   # top-level name -> first importing module
        self.probed: Dict[str, str] = {}     # top-level name -> first module that only PROBED for it (importlib.util.find_spec)

    def find_spec(self, fullname, path=None, target=None):  # noqa: ANN001
        top = fullname.partition(".")[0]
        if top not in self.heavy:
            return None
        who = _importer()
        first = top not in self.rejected
        self.rejected.setdefault(top, who)
        if first:
            log(f"V100-LEAN ABGELEHNT {top} (import {fullname}) importiert von {who}: schwer bzw. sm86-gebunden, gehoert nicht in den V100-Prozess")
        raise ModuleNotFoundError(f"V100-LEAN: {top} imported by {who} refused (heavy or bound to sm86, not in the V100 process)", name=fullname)


def install_guard(heavy: Sequence[str] = HEAVY) -> LeanGuard:
    for f in sys.meta_path:
        if isinstance(f, LeanGuard):
            return f
    g = LeanGuard(heavy)
    sys.meta_path.insert(0, g)
    _install_probe_answer(g)
    return g


def _install_probe_answer(g: LeanGuard) -> None:
    """A PROBE (``importlib.util.find_spec("flashinfer") is not None``, as torch/_import_utils.py and the 1Cat wheel's utils do) gets the answer
    "absent" (None), not an exception; only a real ``import`` of a heavy name fails, named (review-v100rank-s1 G4)."""
    def find_spec(name, package=None):  # noqa: ANN001
        top = str(name).partition(".")[0]
        if top in g.heavy and name not in sys.modules:
            g.probed.setdefault(top, _importer())
            return None
        return _REAL_FIND_SPEC(name, package)

    importlib.util.find_spec = find_spec


# ---------------------------------------------------------------------------------------------------------------------------------
# the stub packages
# ---------------------------------------------------------------------------------------------------------------------------------
def install_stubs(tree_py: str, packages: Sequence[str] = STUB_PACKAGES) -> List[str]:
    """Stub packages for the heavy ``__init__``. Returns one ``<name>(init=ja|nein)`` word per stub: ``init=ja`` = a real ``__init__.py``
    exists and is NOT run (``srt`` and ``srt.layers`` are namespace packages in this tree -- stubbed all the same, so a later ``__init__``
    cannot slip in)."""
    out: List[str] = []
    for name in packages:
        d = os.path.join(tree_py, *name.split("."))
        if not os.path.isdir(d):
            raise ImportError(f"V100-LEAN: stub package {name}: directory {d} missing (tree {tree_py})")
        if name in sys.modules:
            raise ImportError(f"V100-LEAN: {name} is imported already ({getattr(sys.modules[name], '__file__', None)}) -- the stub must come first")
        spec = importlib.machinery.ModuleSpec(name, None, is_package=True)
        spec.submodule_search_locations = [d]
        m = types.ModuleType(name)
        m.__spec__ = spec
        m.__path__ = [d]
        m.__package__ = name
        m.__v100_lean_stub__ = True
        sys.modules[name] = m
        parent, _, child = name.rpartition(".")
        if parent in sys.modules:
            setattr(sys.modules[parent], child, m)
        out.append(f"{name}(init={'ja' if os.path.isfile(os.path.join(d, '__init__.py')) else 'nein'})")
    return out


# ---------------------------------------------------------------------------------------------------------------------------------
# bookkeeping for the acceptance line
# ---------------------------------------------------------------------------------------------------------------------------------
def tree_python_dir() -> str:
    env = os.environ.get("DREI_V100_TREE_PYTHON")
    if env:
        return os.path.abspath(env)
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.abspath(os.path.join(here, *([os.pardir] * 5)))   # .../python/flliper/srt/layers/moe/formhp_v100_container -> .../python


def tree_rev(tree_py: str) -> str:
    """The tree's revision: the image's variable (FLLIPER_REVISION_NF / FLLIPER_REVISION), else .git/HEAD above the tree (a checkout)."""
    for k in ("FLLIPER_REVISION_NF", "FLLIPER_REVISION"):
        v = os.environ.get(k, "").strip()
        if v:
            return v[:12]
    d = tree_py
    for _ in range(4):
        g = os.path.join(d, ".git")
        if os.path.exists(g):
            return _git_head(d, g)
        d = os.path.dirname(d)
    return "unbekannt"


def _git_head(top: str, g: str) -> str:
    """HEAD of a checkout (``.git`` directory) or of a worktree (``.git`` file -> gitdir, refs in its commondir)."""
    try:
        gd = g
        if os.path.isfile(g):
            with open(g) as fh:
                gd = fh.read().strip().split(":", 1)[1].strip()
            gd = gd if os.path.isabs(gd) else os.path.join(top, gd)
        common = gd
        if os.path.isfile(os.path.join(gd, "commondir")):
            with open(os.path.join(gd, "commondir")) as fh:
                common = os.path.normpath(os.path.join(gd, fh.read().strip()))
        with open(os.path.join(gd, "HEAD")) as fh:
            head = fh.read().strip()
        if not head.startswith("ref:"):
            return head[:12]
        ref = head.split(":", 1)[1].strip()
        for base in (gd, common):
            p = os.path.join(base, ref)
            if os.path.isfile(p):
                with open(p) as fh:
                    return fh.read().strip()[:12]
    except (OSError, IndexError):
        pass
    return "unbekannt"


def count_modules() -> int:
    return sum(1 for k, m in sys.modules.items() if (k == "flliper" or k.startswith("flliper.")) and not getattr(m, "__v100_lean_stub__", False))


def count_heavy(heavy: Sequence[str] = HEAVY) -> int:
    return sum(1 for k in sys.modules if k.partition(".")[0] in heavy)


def shadowed(tree_py: str, venv_path: List[str]) -> List[str]:
    """Top-level names of the tree that the venv has too (the venv wins: the tree is appended behind it)."""
    out: List[str] = []
    try:
        names = sorted(os.listdir(tree_py))
    except OSError:
        return out
    for n in names:
        base = n[:-3] if n.endswith(".py") else n
        if base == "flliper" or base.startswith((".", "_")) or not base.isidentifier():
            continue
        if not (n.endswith(".py") or os.path.isdir(os.path.join(tree_py, n))):
            continue
        if importlib.machinery.PathFinder.find_spec(base, venv_path) is not None:
            out.append(base)
    return out


def lean_line(*, tree_py: str, t0: float, guard: LeanGuard, stubs: Sequence[str], extra: str = "") -> str:
    rej = ",".join(f"{k}<-{v}" for k, v in sorted(guard.rejected.items())) or "-"
    return (f"V100-LEAN tree={tree_rev(tree_py)} module={count_modules()} schwer={count_heavy()} profil={PROFILE} "
            f"import_ms={(time.perf_counter() - t0) * 1000:.0f} abgelehnt={rej} stubs={len(stubs)}{extra}")


def _auto_loaders(peer) -> List[str]:  # noqa: ANN001
    """Names of the peer module's argument-free ``load_*_lib`` functions in definition order (what the gate must cover although nobody listed it)."""
    import inspect

    out: List[str] = []
    skip = set(getattr(peer, SKIP_LOADERS_ATTR, ()) or ())
    for name, fn in list(vars(peer).items()):
        if not (name.startswith(AUTO_LOADER_GLOB[0]) and name.endswith(AUTO_LOADER_GLOB[1]) and inspect.isfunction(fn)):
            continue
        if name in skip or BUILDING_NAME.search(name[len(AUTO_LOADER_GLOB[0]):-len(AUTO_LOADER_GLOB[1])]):
            continue
        try:
            sig = inspect.signature(fn)
        except (TypeError, ValueError):
            continue
        if all(p.default is not p.empty or p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD) for p in sig.parameters.values()):
            out.append(name)
    return out


def _peer_chain() -> Tuple[int, List[str], str]:
    """The path the BOOT takes and the hull does not: the peer module itself and the loaders it runs by file path (forms / end2 / experts /
    roundclock / fs_event / vis / ingest), then the stage's compute part (normal import) and the 1Cat native ops (``load_native_ops(cuda_ok=False)``) and
    the wheel's ``fused_gdn_prefill_post_conv`` -- all under the guard, none touches CUDA. Returns (steps run, failed steps, 1Cat state)."""
    spec = os.environ.get("DREI_V100_LEAN_CHAIN", "")
    if spec.strip().lower() == "off":
        return 0, [], "aus"
    auto_only = spec.strip().lower() == "auto"
    explicit = tuple(x for x in spec.split(",") if x) if not auto_only else ()
    failed: List[str] = []
    n = 0

    def step(label, fn):
        nonlocal n
        n += 1
        try:
            return fn()
        except BaseException as exc:   # noqa: BLE001 -- named, whatever it raised
            failed.append(label)
            log(f"V100-LEAN FEHLT kette {label}: {type(exc).__name__}: {exc}")
            return None

    peer = step("peer-import", lambda: importlib.import_module(PEER_MODULE))
    if peer is None:
        return n, failed, "-"
    known = PEER_LOADERS + tuple(n for n in PEER_LOADERS_OPTIONAL if hasattr(peer, n))
    extra = [nm for nm in _auto_loaders(peer) if nm not in known] if not explicit else []
    loaders = explicit or ((() if auto_only else known) + tuple(extra))
    if extra:
        log(f"V100-LEAN KETTE zusaetzliche Lader des Peers (nicht in PEER_LOADERS, automatisch mitgeprueft): {','.join(extra)}")
    for name in loaders:
        step(name, lambda name=name: getattr(peer, name)())
    if not explicit and not auto_only and "load_ingest_lib" in loaders:   # the RAW form (GGUF / int4) loads a second module by path
        step("load_ingest_lib(raw)", lambda: peer.load_ingest_lib("raw"))
    onecat = "-"
    # the default chain: the stage's compute part (S5a: the SAME tree, a normal import), the 1Cat probe and the wheel. A tree WITHOUT that module (a fake test
    # tree) has no such step; the real tree has it, and LEAN_ROOTS makes its absence red ("pflicht")
    if not explicit and importlib.util.find_spec("flliper.srt.formhp_pf2b_compute_1cat") is not None:
        comp = step("compute-import", lambda: importlib.import_module("flliper.srt.formhp_pf2b_compute_1cat"))
        nat = step("compute.load_onecat", comp.load_onecat) if comp is not None else None
        if comp is not None:
            if importlib.util.find_spec("vllm") is None:
                onecat = "fehlt"
            else:
                onecat = "ja"
                if nat is not None:
                    step("onecat.load_native_ops", lambda: nat.load_native_ops(cuda_ok=False))
                step("vllm.fused_gdn_prefill_post_conv", lambda: importlib.import_module("vllm.model_executor.layers.fla.ops.fused_gdn_prefill_post_conv"))
    return n, failed, onecat


def dry_run(tree_py: str, t0: float, guard: LeanGuard, stubs: Sequence[str], shadow: Sequence[str]) -> int:
    """The gate: import the required hull, then the peer's own chain; no peer is started, no CUDA."""
    roots = tuple(x for x in os.environ.get("DREI_V100_LEAN_ROOTS", "").split(",") if x) or LEAN_ROOTS

    failed: List[str] = []
    for name in roots:
        try:
            importlib.import_module(name)
        except BaseException as exc:   # noqa: BLE001 -- the gate names every failing module, whatever it raised
            failed.append(name)
            log(f"V100-LEAN FEHLT {name}: {type(exc).__name__}: {exc}")
    try:   # NVML (stage S4) must not disturb the lean run: the import only, nvmlInit is not called
        import pynvml  # type: ignore

        nvml = getattr(pynvml, "__version__", "ja")
    except ImportError:
        nvml = "fehlt"
    vllm = sum(1 for k in sys.modules if k == "vllm" or k.startswith("vllm."))   # the HULL must not load the 1Cat package (the stage may, below)
    hull_ok = not failed and count_heavy() == 0 and vllm == 0
    steps, chain_failed, onecat = _peer_chain()
    ok = hull_ok and not chain_failed and count_heavy() == 0
    log(lean_line(tree_py=tree_py, t0=t0, guard=guard, stubs=stubs,
                  extra=f" pflicht={len(roots) - len(failed)}/{len(roots)} kette={steps - len(chain_failed)}/{steps} onecat={onecat} vllm_geladen={vllm} "
                        f"sonden={','.join(sorted(guard.probed)) or '-'} ueberdeckt={','.join(shadow) or '-'} pynvml={nvml} "
                        f"stub_init={'+'.join(stubs)} dry=1 {'OK' if ok else 'ROT'}"))
    return 0 if ok else 1


def _end_line(guard: LeanGuard, t_start: float) -> None:
    """The closing line (atexit): the state at the END of the process -- the boot line stands before the peer's imports and says little."""
    rej = ",".join(f"{k}<-{v}" for k, v in sorted(guard.rejected.items())) or "-"
    log(f"V100-LEAN END module={count_modules()} schwer={count_heavy()} abgelehnt={rej} laufzeit_s={time.perf_counter() - t_start:.1f}")


def build_fault(tree_py: str, exc: BaseException) -> int:
    log(f"V100-LEAN FEHLER beim Aufbau (tree {tree_py}): {type(exc).__name__}: {exc}")
    traceback.print_exc(file=sys.stdout)
    log(f"V100-LEAN BUILD-FAULT rc={EXIT_BUILD}: a fault of this entry itself (stub / guard / sys.path / required module), no restart cures it -- v100_init refuses")
    return EXIT_BUILD


#: stage b (Linie A, 12.11.): the RANK-ENTRY mode. The server (``entrypoints/foreign_rank.py``) starts this file with the server's rank contract
#: ``--ready-fd N --payload FILE --tp-rank R --gpu-id G --bdf B``; the entry translates it into the peer's own flags, names the process like a scheduler
#: rank, and sends the server's ready message at the moment the peer serves (event line: ``formhp_v100_rank_notice``). Without ``--ready-fd`` nothing changes
#: (the start of v100_init.sh and the gate).
RANK_FLAG = "--ready-fd"
NOTICE_MODULE = "flliper.srt.layers.moe.formhp_v100_rank_notice"
DEFAULT_WAIT_S = 1200.0   # v100_init.sh's DREI_V100_WAIT default


TICKET_SCHEMA = "formhp-rank-ticket/1"   # entrypoints/foreign_rank.py writes it; this lean entry reads and VERIFIES it (a test pins both hashes)


def load_rank_ticket(path: str) -> dict:
    """The rank ticket the server wrote for this rank (``foreign_rank.build_ticket``): a ServerArgs-free JSON extract with a sha256 over its canonical form. A defect is a ``ValueError``."""
    import hashlib
    import json

    try:
        with open(path) as f:
            t = json.load(f)
    except (OSError, ValueError) as exc:
        raise ValueError(f"--payload {path!r} is not a readable rank ticket: {exc}") from exc
    if not isinstance(t, dict) or t.get("schema") != TICKET_SCHEMA:
        raise ValueError(f"--payload {path!r}: schema {t.get('schema') if isinstance(t, dict) else type(t).__name__!r}, want {TICKET_SCHEMA!r}")
    clean = {k: v for k, v in t.items() if k != "sha256"}
    if t.get("sha256") != hashlib.sha256(json.dumps(clean, sort_keys=True, separators=(",", ":")).encode()).hexdigest():
        raise ValueError(f"--payload {path!r}: rank ticket sha256 mismatch (a half-written or altered file)")
    for sec in ("rank", "card", "board", "world", "server"):
        if not isinstance(t.get(sec), dict):
            raise ValueError(f"--payload {path!r}: rank ticket has no section {sec!r}")
    return t


class RankContract:
    """The parsed server contract of the rank-entry mode (flags + the verified rank ticket)."""

    def __init__(self, ready_fd: int, payload: str, tp_rank: int, gpu_id: int, bdf: str, shm_dir: str, wait_s: float, ticket: Optional[dict] = None, profile: str = "sm70"):
        self.ready_fd, self.payload, self.tp_rank, self.gpu_id, self.bdf, self.shm_dir, self.wait_s = ready_fd, payload, tp_rank, gpu_id, bdf, shm_dir, wait_s
        self.ticket, self.profile = ticket or {}, profile

    def peer_argv(self, argv0: str) -> List[str]:
        return [argv0, "--shm-dir", self.shm_dir, "--rank", str(self.tp_rank), "--bdf", self.bdf, "--wait-s", repr(float(self.wait_s))]


def parse_rank_contract(argv: Sequence[str], environ: Optional[Dict[str, str]] = None) -> Optional[RankContract]:
    """``None`` when the argv carries no ``--ready-fd`` (the old start); a ``ValueError`` naming the defect otherwise. The TICKET (``--payload``) is authoritative: bdf, shm dir, wait,
    gpu id and profile come from it; a flag that is given must AGREE with it (a mismatch is a refusal, never a silent pick)."""
    if RANK_FLAG not in list(argv)[1:]:
        return None
    import argparse

    class _P(argparse.ArgumentParser):
        def error(self, message):  # noqa: ANN001 -- argparse exits 2 by itself; a build fault names it instead
            raise ValueError(message)

    env = os.environ if environ is None else environ
    ap = _P(prog="v100_rank (rank entry)", add_help=False)
    ap.add_argument("--ready-fd", type=int, required=True)
    ap.add_argument("--payload", required=True)
    ap.add_argument("--tp-rank", type=int, required=True)
    ap.add_argument("--gpu-id", type=int, default=None)
    ap.add_argument("--bdf", default="")
    ap.add_argument("--shm-dir", default="")
    ap.add_argument("--wait-s", type=float, default=None)
    ns, extra = ap.parse_known_args(list(argv)[1:])
    if extra:
        raise ValueError(f"unknown rank-entry argument(s) {extra}")
    if ns.tp_rank < 0:
        raise ValueError("--tp-rank must be >= 0")
    try:
        os.fstat(ns.ready_fd)
    except OSError as exc:
        raise ValueError(f"--ready-fd {ns.ready_fd} is not an open descriptor: {exc}") from exc
    if not os.path.isfile(ns.payload):
        raise ValueError(f"--payload {ns.payload!r} does not exist")
    t = load_rank_ticket(ns.payload)
    rk, card, board = t["rank"], t["card"], t["board"]
    if int(rk.get("tp_rank", -1)) != ns.tp_rank:
        raise ValueError(f"--tp-rank {ns.tp_rank} disagrees with the rank ticket ({rk.get('tp_rank')})")
    bdf = card.get("bdf") or ""
    if ns.bdf and bdf and ns.bdf.lower()[-12:] != bdf.lower()[-12:]:
        raise ValueError(f"--bdf {ns.bdf} disagrees with the rank ticket ({bdf})")
    bdf = ns.bdf or bdf
    if not bdf:
        raise ValueError("no bdf: neither --bdf nor the rank ticket names the card of this V100")
    shm = ns.shm_dir or board.get("shm_dir") or env.get("FLLIPER_FORMHP_SHM_DIR", "")
    if ns.shm_dir and board.get("shm_dir") and ns.shm_dir != board["shm_dir"]:
        raise ValueError(f"--shm-dir {ns.shm_dir} disagrees with the rank ticket ({board['shm_dir']})")
    if not shm:
        raise ValueError("no shm dir: the rank ticket, --shm-dir or FLLIPER_FORMHP_SHM_DIR must name the host's handshake / board directory")
    wait = ns.wait_s if ns.wait_s is not None else float(board.get("wait_s") or env.get("DREI_V100_WAIT", DEFAULT_WAIT_S))
    gpu_id = ns.gpu_id if ns.gpu_id is not None else int(rk.get("gpu_id") or 0)
    if ns.gpu_id is not None and rk.get("gpu_id") is not None and ns.gpu_id != int(rk["gpu_id"]):
        raise ValueError(f"--gpu-id {ns.gpu_id} disagrees with the rank ticket ({rk['gpu_id']})")
    return RankContract(ns.ready_fd, ns.payload, ns.tp_rank, gpu_id, bdf, shm, wait, ticket=t, profile=card.get("profile") or env.get(RANK_PROFILE_ENV, PROFILE))


class RankReady:
    """The server's ready pipe (the write end, inherited as ``--ready-fd``): ONE message, then closed. ``Engine._wait_for_scheduler_ready`` reads
    ``{"status": "ready", ...}`` or any other status as a failed initialisation; a death without a message is EOF there."""

    def __init__(self, contract: RankContract):
        self.c = contract
        self.sent = False

    def send(self, status: str, **info) -> bool:
        if self.sent:
            return False
        self.sent = True
        try:
            from multiprocessing.connection import Connection

            conn = Connection(self.c.ready_fd, readable=False)
            try:
                conn.send(dict(status=status, rank=self.c.tp_rank, pid=os.getpid(), role="v100-peer", profile=PROFILE, **info))
            finally:
                conn.close()
            return True
        except Exception as exc:  # noqa: BLE001 -- the server then sees EOF; the entry's own log names it
            log(f"V100-RANK ready message ({status}) not sent: {type(exc).__name__}: {exc}")
            return False


RANK_PROFILE_ENV = "FLLIPER_FOREIGN_RANK_PROFILE"


def rank_peer_module(profile: str) -> str:
    """Stage d (Ein Code): WHAT the rank serves comes from the card profile (``CardProfile.rank_peer_module``), not from a constant of this entry. A profile without a
    foreign runner (sm86 / sm120: their ranks are scheduler ranks of the server's interpreter) is a named refusal."""
    cp = importlib.import_module("flliper.srt.formhp_card_profile")
    mod = cp.by_name(profile).rank_peer_module
    if not mod:
        raise ImportError(f"V100-RANK: card profile {profile!r} has no foreign rank runner (its ranks run through the scheduler of the server's interpreter)")
    return mod


def set_rank_title(tp_rank: int) -> str:
    """``flliper::scheduler_TP<n>`` like ``configure_scheduler_process`` names a scheduler rank; ``setproctitle`` when the venv has it. Without it the kernel thread name
    (``prctl PR_SET_NAME``) holds 15 characters: the long title would cut the TP number off (``flliper::schedu``), so the fallback is the short ``flliper_TP<n>``, which keeps it
    (review R4). Returns what was used (named in the log line)."""
    title = f"flliper::scheduler_TP{tp_rank}"
    try:
        import setproctitle  # type: ignore

        setproctitle.setproctitle(title)
        return "setproctitle"
    except Exception:  # noqa: BLE001 -- absent in the V100 venv is the expected case
        pass
    try:
        import ctypes

        ctypes.CDLL(None).prctl(15, short_rank_name(tp_rank).encode(), 0, 0, 0)   # PR_SET_NAME
        return "prctl:" + short_rank_name(tp_rank)
    except Exception:  # noqa: BLE001 -- a title never stops a rank
        return "none"


def short_rank_name(tp_rank: int) -> str:
    """The kernel thread name of a rank: at most 15 characters and always ending in the TP number."""
    name = f"flliper_TP{int(tp_rank)}"
    return name if len(name) <= 15 else f"TP{int(tp_rank)}"[-15:]   # a rank number beyond 5 digits: the number alone, never a cut-off number


def main(argv: Optional[Sequence[str]] = None) -> int:
    argv = list(sys.argv if argv is None else argv)
    dry = len(argv) > 1 and argv[1] == DRY_FLAG
    if dry:
        del argv[1]
    try:
        contract = parse_rank_contract(argv)
    except ValueError as exc:
        log(f"V100-RANK FEHLER (rank entry): {exc}")
        return EXIT_BUILD
    ready = RankReady(contract) if contract is not None else None
    if contract is not None:
        argv = contract.peer_argv(argv[0])   # the server's contract becomes the peer's own flags
    sys.argv[:] = argv
    sys.dont_write_bytecode = True   # ``python -I`` ignores PYTHONDONTWRITEBYTECODE: no __pycache__ into the tree (review S1 B6)
    if dry:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""   # the gate sees no device, whatever the caller's environment says (review S1 B1); before any import
    t0 = time.perf_counter()
    tree_py = tree_python_dir()
    orig_path = list(sys.path)
    try:
        if tree_py not in sys.path:
            sys.path.append(tree_py)
        # S5a: torch_memory_saver (the stage graphs' pool offload) lives in its own directory, not in the venv; `python -I` ignores PYTHONPATH, so it is added HERE,
        # after the venv and the tree (never shadows either); the preload hook itself comes from nvv_c.sh (LD_PRELOAD on this very process)
        tms_dir = os.environ.get("FLLIPER_V100_TMS_DIR", "")
        if tms_dir and os.path.isdir(os.path.join(tms_dir, "torch_memory_saver")) and tms_dir not in sys.path:
            sys.path.append(tms_dir)
            log(f"V100-LEAN TMS dir={tms_dir} preload={'ja' if 'torch_memory_saver' in os.environ.get('LD_PRELOAD', '') else 'nein'}")
        # S5a (Image A 58bd33b06, 10.11.): the switches the container hands this peer, by NAME (never values): the host and the peer must run the same code path, so a
        # missing FLLIPER_* shows here, in the first line of the peer log. ``excluded`` = what v100_init.sh withheld on purpose (its PEER_ENV_EXCLUDED list).
        _keys = sorted(k for k in os.environ if k.startswith("FLLIPER_"))
        _excl = os.environ.get("DREI_V100_ENV_EXCLUDED", "")
        log(f"V100-ENV flliper n={len(_keys)} keys={','.join(_keys) or '-'}" + (f" excluded={_excl}" if _excl else ""))
        guard = install_guard()
        stubs = install_stubs(tree_py)
        from flliper._compat_boot import bridge_environ

        bridge_environ()
        shadow = shadowed(tree_py, orig_path)
        peer_module = PEER_MODULE
        if contract is not None:
            peer_module = rank_peer_module(contract.profile)   # stage d: the card profile (from the rank ticket) names what the rank runs
        if not dry and importlib.util.find_spec(peer_module) is None:
            raise ImportError(f"V100-LEAN: {peer_module} not found under {tree_py}")
    except Exception as exc:   # noqa: BLE001 -- name the stage that failed, rc EXIT_BUILD
        if ready is not None:
            ready.send("failed", reason=f"V100-LEAN build fault: {type(exc).__name__}: {exc}"[:300])
        return build_fault(tree_py, exc)
    if dry:
        return dry_run(tree_py, t0, guard, stubs, shadow)
    log(lean_line(tree_py=tree_py, t0=t0, guard=guard, stubs=stubs, extra=f" ueberdeckt={','.join(shadow) or '-'} peer={peer_module}"))
    atexit.register(_end_line, guard, t0)
    if contract is not None:
        # LA14: the lean RANK MODE (formhp_scheduler_rank -> formhp_v100_peer.serve_rank) is RETIRED. A V100 rank is a rank of
        # the world: the server starts it through foreign_scheduler_main (run_scheduler_process in the clone venv). A ticket that still reaches this entry is a launch from an old start form -- named, rc 78.
        how = set_rank_title(contract.tp_rank)
        reason = (f"LA14: the lean rank entry is retired (rank {contract.tp_rank}, title {how}): name the V100 rank in FLLIPER_FOREIGN_RANKS with \"mode\":\"scheduler\" "
                  "(or without a mode) -- it then starts as a scheduler rank of the world")
        log(f"V100-RANK REFUSED {reason}")
        if ready is not None:
            ready.send("failed", reason=reason[:300])
        return EXIT_BUILD
    runpy.run_module(peer_module, run_name="__main__", alter_sys=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
