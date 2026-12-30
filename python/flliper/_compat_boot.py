"""First statement of the package: environment bridge and rig-state directory (RENAME_PLAN 8.7 step 2).

Runs before any module reads the environment, so every reader sees the canonical spelling and
child processes inherit it. The bridge itself is ``srt/name_compat.py`` (owned by the NF line,
also called by the launcher's ``build_env`` and the container entrypoint): ONE helper, not two.
A missing helper is an ImportError on purpose -- a silently skipped bridge would let profiles
that set the old spelling fall back to defaults, the most dangerous class of the rename.

What the bridge SAYS (F0-C): when both spellings of a variable are set with different values the
renamed one wins and one warning line names both variables (names only, never values: an env value
may be a key); when legacy-spelled variables were read through the mirror (after the rename) ONE
deprecation line lists them. Both are printed at most once per process; a child of a process that
already folded its environment sees only canonical spellings and says nothing.

This file spells no legacy name in one piece: the mechanical rename rewrites it too and the
announcement must read the same on both sides of it (test_name_compat_survives_rename).
"""

import logging
import os
import sys
from typing import Dict, List, Optional

_logger = logging.getLogger(__name__)

#: what this process has already announced (once per process)
_announced: Dict[str, bool] = {}
_announced_conflicts: set = set()

_LIST_MAX = 8


def _names(names: List[str]) -> str:
    names = sorted(set(names))
    more = len(names) - _LIST_MAX
    return ", ".join(names[:_LIST_MAX]) + (" (+%d more)" % more if more > 0 else "")


def reset_announcements() -> None:
    """Forget what was announced (tests only; a process announces once)."""
    _announced.clear()
    _announced_conflicts.clear()


def announce(report: Optional[Dict[str, List]]) -> List[str]:
    """Log what ``name_compat.canonical_env(..., report=...)`` found; returns the lines logged now.

    One warning per conflicting variable pair (the renamed value won), one deprecation line per
    process for the legacy-spelled variables that were read through the mirror."""
    out: List[str] = []
    if not report:
        return out
    for legacy, renamed in report.get("conflicts", ()):
        if (legacy, renamed) in _announced_conflicts:
            continue
        _announced_conflicts.add((legacy, renamed))
        out.append("compat: %s and %s are both set with different values; %s wins (the renamed variable)"
                   % (legacy, renamed, renamed))
    legacy_used = report.get("legacy", ())
    if legacy_used and not _announced.get("deprecation"):
        _announced["deprecation"] = True
        out.append("compat: DEPRECATED legacy-prefixed environment variable(s) were mirrored onto the new names: %s; "
                   "the legacy spelling is read for one release cycle, set the new names (FLLIPER_*, subsystem "
                   "FLLIPER_PDFLIP_*) instead" % _names(list(legacy_used)))
    for line in out:
        _logger.warning(line)
    return out


def bridge_environ(environ=None) -> None:
    from .srt.name_compat import canonical_env

    report: Dict[str, List] = {}
    canonical_env(os.environ if environ is None else environ, report=report)
    announce(report)


NVML_CHECK = "PYTORCH_NVML_BASED_CUDA_CHECK"

#: The cards as NVML knows them, ``[major, minor, name, uuid, bus id, cores, bytes]`` each, while this process must not ask it itself: driver 595's ``nvmlInit`` goes through libcuda, which
#: starts a thread that stays (seen on the server, 27.12.2026), and a process with a thread is no template (srt/rank_template.py). None = ask NVML.
CARDS = None
#: the same list, kept for srt/card_free_import
KNOWN = None


def cards_from_a_child():
    """What a child of this process hears from NVML, or None."""
    import json

    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:
        try:
            os.write(w, json.dumps(_ask_nvml()).encode())
        except Exception:  # noqa: BLE001 -- no NVML: the parent hears nothing
            pass
        finally:
            os._exit(0)
    os.close(w)
    with os.fdopen(r, "rb") as f:
        got = f.read()
    os.waitpid(pid, 0)
    return (json.loads(got) or None) if got else None


def _ask_nvml():
    import ctypes as C

    class Pci(C.Structure):
        _fields_ = [("legacy", C.c_char * 16), *((n, C.c_uint) for n in ("domain", "bus", "device", "id", "subsystem")), ("bus_id", C.c_char * 32)]

    n = C.CDLL("libnvidia-ml.so.1")

    def ok(rc):
        if rc != 0:
            raise OSError(f"NVML {rc}")

    ok(n.nvmlInit_v2())
    count, out = C.c_uint(), []
    ok(n.nvmlDeviceGetCount_v2(C.byref(count)))
    for i in range(count.value):
        h, major, minor, name, uuid, pci, cores, memory = C.c_void_p(), C.c_int(), C.c_int(), C.create_string_buffer(96), C.create_string_buffer(96), Pci(), C.c_uint(), (C.c_ulonglong * 3)()
        ok(n.nvmlDeviceGetHandleByIndex_v2(i, C.byref(h)))
        ok(n.nvmlDeviceGetCudaComputeCapability(h, C.byref(major), C.byref(minor)))
        ok(n.nvmlDeviceGetName(h, name, 96))
        ok(n.nvmlDeviceGetUUID(h, uuid, 96))
        ok(n.nvmlDeviceGetPciInfo_v3(h, C.byref(pci)))
        ok(n.nvmlDeviceGetMemoryInfo(h, C.byref(memory)))
        n.nvmlDeviceGetNumGpuCores(h, C.byref(cores))                    # 0 = an NVML without this question: only who asks for the number gets no answer
        out.append([major.value, minor.value, name.value.decode(), uuid.value.decode(), pci.bus_id.decode(), cores.value, memory[0]])
    return out


#: questions to ``pynvml`` the list has no answer to: whoever asked may have drawn a wrong conclusion
UNANSWERED = []


def _pynvml_asks_the_list():
    """The same for whoever asks through ``pynvml`` (``sgl_kernel`` does when it is imported): no call reaches the library while there is a list."""
    try:
        import pynvml as n
    except ImportError:
        return
    import functools
    import types

    def told():                                                          # srt/card_free_import writes down which import looked at the kind of the card
        q = getattr(sys.modules.get("flliper.srt.utils.common"), "_CARD_QUESTION", None)
        if q is not None:
            q("pynvml")

    def fact(*at):
        def f(h, *_):
            told()
            c = CARDS[h]
            return c[at[0]] if len(at) == 1 else tuple(c[k] for k in at)

        return f

    def pci(h):
        dom, bus, dev = CARDS[h][4].split(":")
        return types.SimpleNamespace(busId=CARDS[h][4], busIdLegacy=CARDS[h][4][-12:], domain=int(dom, 16), bus=int(bus, 16), device=int(dev.split(".")[0], 16))

    def of(k):
        def f(x):
            x = x.decode() if isinstance(x, bytes) else str(x)
            hit = [i for i, c in enumerate(CARDS) if c[k].lower().endswith(x.lower())]
            if not hit:
                raise n.NVMLError(n.NVML_ERROR_NOT_FOUND)
            return hit[0]

        return f

    def index(i):
        if not 0 <= int(i) < len(CARDS):
            raise n.NVMLError(n.NVML_ERROR_INVALID_ARGUMENT)
        return int(i)

    answers = dict(nvmlInit=lambda: None, nvmlInitWithFlags=lambda flags=0: None, nvmlShutdown=lambda: None, nvmlDeviceGetCount=lambda: len(CARDS), nvmlDeviceGetHandleByIndex=index,
                   nvmlDeviceGetIndex=lambda h: h, nvmlDeviceGetHandleByUUID=of(3), nvmlDeviceGetHandleByPciBusId=of(4), nvmlDeviceGetPciInfo=pci, nvmlDeviceGetCudaComputeCapability=fact(0, 1),
                   nvmlDeviceGetName=fact(2), nvmlDeviceGetUUID=fact(3), nvmlDeviceGetNumGpuCores=fact(5))
    for name, true in list(vars(n).items()):
        if not name.startswith("nvml") or not isinstance(true, types.FunctionType):
            continue

        def f(*a, _true=true, _name=name, _answer=answers.get(name), **k):
            if CARDS is None:
                return _true(*a, **k)
            if _answer is None:
                UNANSWERED.append(_name)
                raise n.NVMLError(n.NVML_ERROR_NOT_SUPPORTED)
            return _answer(*a, **k)

        setattr(n, name, functools.wraps(true)(f))


def _torch_asks_the_list():
    """``torch.cuda``'s two NVML questions (behind ``is_available`` and ``device_count``) are answered by :data:`CARDS` while there is one."""
    cuda = sys.modules["torch.cuda"]
    for name, answer in (("_raw_device_count_nvml", lambda: len(CARDS)), ("_raw_device_uuid_nvml", lambda: [c[3] for c in CARDS])):
        def f(true=getattr(cuda, name), answer=answer):
            return true() if CARDS is None else answer()

        setattr(cuda, name, f)


#: who walks the WHOLE environment when it is imported, and the prefix of the names it is after. Anybody else who walks it has read every name.
SCANS = {("flliper.srt.environ", "_convert_SGL_to_FLLIPER"): "SGL_", ("networkx.utils.backends", "_set_configs_from_environment"): "NETWORKX_", ("fsspec.config", "set_conf_env"): "FSSPEC",
         ("tqdm.utils", "<genexpr>"): "TQDM_"}


class EnvReads:
    """What the imports in the block leave behind that a forked child would not have as its own: ``names``, what they read from ``os.environ``, and ``threads``, the native threads they
    started, each with the import it came with."""

    @staticmethod
    def _tasks():
        out = {}
        try:
            with open("/proc/self/comm") as f:
                me = f.read().strip()
            for t in os.listdir("/proc/self/task"):
                try:
                    with open(f"/proc/self/task/{t}/comm") as f:
                        out[t] = f.read().strip()
                except OSError:                        # ended meanwhile
                    pass
        except OSError:
            return {}
        return {t: n for t, n in out.items() if n != me}                 # OpenBLAS's pools carry the process's name, and look after a fork themselves

    def _looking(self, true):
        def load(loader, module):
            r, now = true(loader, module), self._tasks()
            for n in [n for t, n in now.items() if t not in self._seen]:
                f, by = sys._getframe(1), []
                while f is not None and len(by) < 8:
                    if "importlib" not in f.f_code.co_filename and f.f_globals.get("__name__") != __name__:
                        by.append(f"{f.f_globals.get('__name__')}:{f.f_lineno}")
                    f = f.f_back
                self.threads[n] = f"{getattr(module, '__name__', None) or getattr(module, 'name', '?')} <- {' <- '.join(by)}"
            self._seen = now
            return r

        return load

    def __enter__(self):
        import importlib._bootstrap_external as be

        self.names = {}                                # name -> who read it first
        self.threads, self._seen, self._loaders = {}, self._tasks(), []
        for cls, name in ((be.SourceFileLoader, "exec_module"), (be.SourcelessFileLoader, "exec_module"), (be.ExtensionFileLoader, "create_module"), (be.ExtensionFileLoader, "exec_module")):
            true, own = getattr(cls, name), name in vars(cls)
            self._loaders.append((cls, name, true, own))
            setattr(cls, name, self._looking(true))
        self._cls = type(os.environ)
        true, names = self._cls.__getitem__, self.names
        self._true = true

        def __getitem__(env, key):
            if key not in names:
                f, walk = sys._getframe(1), False
                while f is not None and f.f_globals.get("__name__") in ("os", "collections.abc"):          # os.getenv, environ.get, .items(), .copy()
                    f, walk = f.f_back, walk or f.f_code.co_name == "__iter__"
                who = (f.f_globals.get("__name__", ""), f.f_code.co_name) if f is not None else ("", "")
                if key.startswith(SCANS.get(who, "")) or (not walk and who[0].startswith("flliper.")):
                    names[key] = ".".join(who)
            return true(env, key)

        self._cls.__getitem__ = __getitem__
        return self

    def __exit__(self, *exc):
        self._cls.__getitem__ = self._true
        for cls, name, true, own in self._loaders:
            setattr(cls, name, true) if own else delattr(cls, name)


def launcher_leaves_the_driver_asleep(environ=None, argv=None):
    """``python -m flliper.launch_server`` and the template behind another driver (``--template-modules``): nothing the package imports wakes the CUDA driver or asks NVML in this process -- the
    ranks are forked from it (srt/rank_template.py, whose ``start`` takes over). ``torch.cuda.is_available()`` asks NVML's list (:data:`CARDS`), and what the imports read from the environment
    is written down: -> :class:`EnvReads`, running. None in any other process, when the variable is set already, or without NVML."""
    global CARDS, KNOWN
    e = os.environ if environ is None else environ
    a = getattr(sys, "orig_argv", []) if argv is None else argv
    if not ({("-m", "flliper.launch_server"), ("-m", "flliper.srt.rank_template_check")} & set(zip(a, a[1:])) or "--template-modules" in a) or NVML_CHECK in e \
            or str(e.get("FLLIPER_RANK_TEMPLATE", "1")).strip().lower() in ("0", "false", "off", "no") or "torch" in sys.modules or not sys.platform.startswith("linux"):
        return None
    CARDS = KNOWN = cards_from_a_child()
    if CARDS is None:
        return None
    e[NVML_CHECK] = "1"
    sys.meta_path.insert(0, _TorchFinder(_torch_asks_the_list))
    reads = EnvReads().__enter__()
    _pynvml_asks_the_list()
    return reads


class _TorchFinder:
    """Meta-path finder for ``torch`` alone: ``after()`` runs behind its import; ``around(run, directory, module)`` runs it."""

    def __init__(self, after=None, around=None):
        self.after, self.around = after, around

    def find_spec(self, fullname, path=None, target=None):
        if fullname != "torch":
            return None
        import importlib.util

        sys.meta_path.remove(self)
        spec = importlib.util.find_spec("torch")
        if spec is not None and spec.loader is not None and spec.origin:
            run, directory = spec.loader.exec_module, os.path.dirname(spec.origin)

            def exec_module(module):
                run(module) if self.around is None else self.around(run, directory, module)
                if self.after is not None:
                    self.after()

            spec.loader.exec_module = exec_module
        return spec


def _exec_with_one_cuda(run, torch_dir, module):
    """PyTorch opens the libraries of every ``nvidia-*`` wheel on the path while it is imported (``torch._preload_cuda_deps``) and prefers the folder of the CUDA 12 wheels
    (``nvidia/cublas/lib``) to its own (``nvidia/cu13/lib``): an image that has both got a second cuBLAS, cuSPARSE, cuSOLVER, cuFFT, NVRTC and CUDA runtime in every process. The start of
    ``libcublasLt.so.12`` alone writes 82 MiB of tables (27.12.2026: /proc/<pid>/maps of each of the seven processes of a server). While torch is imported a library is taken from the folder
    of torch's own CUDA where that has one. ``FLLIPER_ONE_CUDA_BUILD=0``: as it was."""
    import ctypes
    import re

    try:
        with open(os.path.join(torch_dir, "version.py"), encoding="utf-8") as f:
            m = re.search(r"^cuda\b[^=]*= *['\"](\d+)\.", f.read(), re.M)
    except OSError:
        m = None
    if m is None:
        return run(module)
    true, own = ctypes.CDLL, "cu" + m.group(1)

    class CDLL(true):
        def __init__(self, name, *a, **k):
            super().__init__(library_of(name, own), *a, **k)

    ctypes.CDLL = CDLL
    try:
        return run(module)
    finally:
        ctypes.CDLL = true


def library_of(name, own):
    """``.../nvidia/<folder>/lib/libX.so.N`` -> the ``libX`` in ``.../nvidia/<own>/lib`` when there is one, else ``name``."""
    import glob

    head, base = os.path.split(str(name))
    root, sep, folder = head.rpartition("/nvidia/")
    if sep and folder.endswith("/lib") and folder != own + "/lib":
        same = sorted(glob.glob(os.path.join(glob.escape(root), "nvidia", own, "lib", base.split(".so")[0] + ".so.*[0-9]")))
        if same:
            return same[0]
    return name


def one_cuda_build(environ=None) -> None:
    e = os.environ if environ is None else environ
    if "torch" not in sys.modules and str(e.get("FLLIPER_ONE_CUDA_BUILD", "1")).strip().lower() not in ("0", "false", "off", "no"):
        sys.meta_path.insert(0, _TorchFinder(around=_exec_with_one_cuda))


def link_state_dir() -> None:
    """Called by the server entry points (launch_server, the flip launcher), never at import."""
    from .srt.compat_shims import link_legacy_cache_dir

    link_legacy_cache_dir()
