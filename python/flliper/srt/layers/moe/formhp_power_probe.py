# SPDX-License-Identifier: Apache-2.0
"""formhp_power_probe.py -- power/clock SAMPLING + a driver-call-proof watchdog for the G0 idle-power probe (measure-only by design).

WHY THIS FILE EXISTS (finding 11.11.): the old peerwait_cas_g0_1110.py HUNG in parked_streams_ctx -- with streams parked on
cuStreamWaitValue32 the process sat inside a blocking ctypes/driver call, the SIGALRM deadline handler never ran (Python signal handlers only
execute between bytecodes of the MAIN thread, not inside a blocking foreign call), and the probe never printed. This module's Watchdog is a real
thread (threading.Timer) that fires WHILE the main thread sits in libc/driver calls, cleans up (each hook in its OWN thread with its own grace so
one hung hook cannot block the exit) and then exits 124. faulthandler.dump_traceback_later is the second net at the C level.

MEASURE, DO NOT TOUCH: the probe only READS NVML state (pstate, SM/mem clock, power, utilization). Every setter path is gone on purpose
(the software must not play with the cards' clocks) -- no clock locking, no clock resetting, nowhere.

STANDALONE ON PURPOSE: stdlib + ctypes only, NO flliper import -- the probe loads it BY PATH under ``python -I`` (V100 venv and rig python), exactly
like formhp_peer_pfkern.py. NVML reads go through pynvml.py (nvidia-ml-py, BSD-3-Clause, single file, shipped next to this module by the wrapper's
scp step / the --helpers dir) when it is found there; without it the reader falls back to plain ctypes on libnvidia-ml.so.1 with ``c_void_p``
handles and EXPLICIT argtypes/restype on EVERY call (never bare ints, never implicit conversions). A missing capability or a NOT_SUPPORTED answer
lands as None PLUS its name in ``notes``, never as 0.

Pieces: NvmlReader (ctypes), PynvmlReader (on a loaded pynvml module), make_reader (prefers pynvml, falls back named), sample_window + summarize,
PowerAcceptance (limits: DEFAULT_MAX_WATTS per card kind + DEFAULT_MAX_SM_MHZ), Watchdog (arm/disarm/add_cleanup, exit_fn default os._exit, hook
grace 3 s default), run_supervised (child under a deadline, SIGKILL to exactly that pid, rc 124), the release-variant selection/aggregation.
"""

from __future__ import annotations

import ctypes as C
import faulthandler
import os
import queue
import statistics
import subprocess
import threading
import time

NVML_NOT_SUPPORTED = 3
NVML_NO_PERMISSION = 4
NVML_RC_NAMES = {NVML_NOT_SUPPORTED: "NOT_SUPPORTED", NVML_NO_PERMISSION: "NO_PERMISSION"}

#: power ceilings while the card is supposed to be idle (measured baseline 11.11.: parked memops held P2 / 1710 MHz / 124 W)
#: formhp-idle-kpi-1113 I3B5: the V100 ceiling is 50 W, not 75 W. Evidence for the card's two states (06.11.): V100s idle at
#: "100 % und ~66 W (statt ~40 W)" (an armed spin kernel resident vs. a quiet card). A 75 W ceiling would have passed the 66 W SPINNING card; 50 W = ~40 W quiet baseline + 25 % margin sits
#: between the two states (no V100 idle-power sample of a current boot exists yet: the first FORMHP-IDLEKPI line of a V100 is the number this ceiling is checked against).
DEFAULT_MAX_WATTS = {"3080": 60.0, "v100": 50.0}
DEFAULT_MAX_SM_MHZ = 450

#: fields one sample carries; None per field is legal (capability missing) and stays named
SAMPLE_FIELDS = ("pstate", "sm_mhz", "mem_mhz", "watts", "util")

CLOCK_SM = 1                  # NVML_CLOCK_SM
CLOCK_MEM = 2                 # NVML_CLOCK_MEM


def nvml_error_name(rc_or_exc) -> str:
    """A short NAME for an NVML refusal: from an int rc, an exception's .rc, or its ``rc=N`` text. Never a bare guess."""
    rc = None
    if isinstance(rc_or_exc, int):
        rc = rc_or_exc
    else:
        rc = getattr(rc_or_exc, "rc", None)
        if rc is None:
            text = str(rc_or_exc)
            import re  # local: tiny, only for the name extraction
            m = re.search(r"rc=(\d+)", text)
            rc = int(m.group(1)) if m else None
    if rc is None:
        return str(rc_or_exc) or "unknown"
    return NVML_RC_NAMES.get(int(rc), f"rc={int(rc)}")


def limits_for(card: str) -> tuple:
    """(max_watts, max_sm_mhz, key_used) for a card kind; r3/r4 (the V100 peers) and unknown names take the v100 ceiling -- the key names WHICH entry served."""
    key = card if card in DEFAULT_MAX_WATTS else "v100"
    return DEFAULT_MAX_WATTS[key], DEFAULT_MAX_SM_MHZ, key


#: the five release paths of the hung-wait diagnosis (NVIDIA forum 353972: a parked cuStreamWaitValue32 counts as persistent device activity and
#: can block the sync CUDA_MODULE_LOADING=LAZY needs for the first load of each kernel). One variant per supervised child process.
VARIANTS = ("v_cas_ctx2_lazy", "v_cas_ctx2_eager", "v_cas_ctx2_warm", "v_writevalue_same_ctx", "v_hostflag_store")
VARIANT_ENV = {"v_cas_ctx2_lazy": "LAZY", "v_cas_ctx2_eager": "EAGER", "v_cas_ctx2_warm": "LAZY"}


def select_variants(value) -> list:
    """Comma-separated variant names -> list; empty/None -> all five in order. An unknown name is refused BY NAME, never guessed around."""
    if value is None:
        return list(VARIANTS)
    text = str(value).strip()
    if not text:
        return list(VARIANTS)
    out = []
    for part in text.split(","):
        name = part.strip()
        if not name:
            continue
        if name not in VARIANTS:
            raise ValueError(f"variant {name!r} not in {VARIANTS}")
        out.append(name)
    if not out:
        return list(VARIANTS)
    return out


def summarize_variant_lines(lines, card: str = "?") -> tuple:
    """Collect `PEERWAIT-G0 step=variant:<name> card=.. ok|FAIL wake_us=.. W=.. pstate=..` lines -> (all_ok, summary_text).

    One token per variant on the summary line: `<name>=<ok|FAIL>/<wake_us>/<W>/<pstate>`; a variant with NO line counts as missing and breaks all_ok
    (absence says so, it is not a silent pass)."""
    seen: dict = {}
    for ln in lines or []:
        if "step=variant:" not in ln:
            continue
        tail = ln.partition("step=variant:")[2]
        toks = tail.split()
        if not toks:
            continue
        name, ok, vals = toks[0], None, {"wake_us": "-", "watts": "-", "pstate": "-"}
        for tok in toks[1:]:                              # the ok|FAIL token sits AFTER `card=<c>`: scan for it, then take the k=v fields
            if ok is None and tok in ("ok", "FAIL"):
                ok = tok == "ok"
                continue
            k, _, v = tok.partition("=")
            if k in ("wake_us", "W", "pstate"):
                vals[{"W": "watts"}.get(k, k)] = v
        seen[name] = (bool(ok), vals)
    tokens, all_ok = [], True
    for name in VARIANTS:
        if name not in seen:
            all_ok = False
            tokens.append(f"{name}=missing")
            continue
        ok, vals = seen[name]
        all_ok = all_ok and ok
        tokens.append(f"{name}={'ok' if ok else 'FAIL'}/{vals['wake_us']}/{vals['watts']}/{vals['pstate']}")
    return all_ok, "variants: " + " ".join(tokens)


class _Util(C.Structure):               # nvmlUtilization_t
    _fields_ = [("gpu", C.c_uint), ("memory", C.c_uint)]


class NvmlReader:
    """The five READ calls the probe needs, per ctypes. ``lib`` is swappable (the tests hand in a fake); default libnvidia-ml.so.1.

    The handle comes from the PCI bus id (nvmlDeviceGetHandleByPciBusId_v2 -- the ids from torch/nvidia-smi enumeration must not be trusted under
    CUDA_VISIBLE_DEVICES juggling); without a bus id the plain index call is the fallback and says so in ``notes``. The handle is held as a
    ``ctypes.c_void_p`` INSTANCE and every call gets explicit ``argtypes``/``restype`` BEFORE it runs: a bare Python int with no argtypes relies on
    implicit conversion and a pointer above 2**32 may come back truncated -- explicit types keep the full pointer width on every call.
    Every capability that answers NOT_SUPPORTED or is absent becomes None for that field PLUS its name in ``notes`` -- never 0.
    """

    def __init__(self, bus_id=None, index: int = 0, lib=None) -> None:
        self._l = lib if lib is not None else C.CDLL("libnvidia-ml.so.1")
        self.notes: list = []
        self.handle: C.c_void_p | None = None
        init = getattr(self._l, "nvmlInit_v2", None) or getattr(self._l, "nvmlInit", None)
        if init is None:
            raise RuntimeError("nvmlInit_v2 missing in this lib (NOT_SUPPORTED)")
        _bind(init, [], C.c_int)
        rc = int(init())
        if rc != 0:
            raise RuntimeError(f"nvmlInit_v2 rc={rc} ({nvml_error_name(rc)})")
        if bus_id:
            fn = getattr(self._l, "nvmlDeviceGetHandleByPciBusId_v2", None) or getattr(self._l, "nvmlDeviceGetHandleByPciBusId", None)
            if fn is not None:
                _bind(fn, [C.c_char_p, C.POINTER(C.c_void_p)], C.c_int)
                h = C.c_void_p()
                rc = int(fn(C.c_char_p(str(bus_id).encode()), C.byref(h)))
                if rc == 0:
                    self.handle = h
                else:
                    self.notes.append(f"handle-by-pci-busid: rc={rc} ({nvml_error_name(rc)})")
            else:
                self.notes.append("handle-by-pci-busid: NOT_SUPPORTED")
        if self.handle is None:
            fn = getattr(self._l, "nvmlDeviceGetHandleByIndex_v2", None) or getattr(self._l, "nvmlDeviceGetHandleByIndex", None)
            if fn is None:
                raise RuntimeError("nvmlDeviceGetHandleByIndex_v2 missing in this lib (NOT_SUPPORTED)")
            _bind(fn, [C.c_uint, C.POINTER(C.c_void_p)], C.c_int)
            h = C.c_void_p()
            rc = int(fn(C.c_uint(index), C.byref(h)))
            if rc != 0:
                raise RuntimeError(f"nvmlDeviceGetHandleByIndex rc={rc} ({nvml_error_name(rc)})")
            self.handle = h
            if bus_id:
                self.notes.append(f"handle: by-index fallback (index={index}) after the bus-id path")
            else:
                self.notes.append(f"handle: by-index (index={index}), no bus id given")

    def _note(self, text: str) -> None:
        if text not in self.notes:      # one named note per capability, not one per sample
            self.notes.append(text)

    def _uint_field(self, field: str, fname: str, *pre) -> None | int:
        fn = getattr(self._l, fname, None)
        if fn is None:
            self._note(f"{field}: {fname} NOT_SUPPORTED")
            return None
        _bind(fn, [C.c_void_p] + [C.c_uint] * len(pre) + [C.POINTER(C.c_uint)], C.c_int)
        out = C.c_uint(0)
        rc = int(fn(self.handle, *pre, C.byref(out)))       # self.handle is the c_void_p itself, never an int
        if rc == 0:
            return int(out.value)
        self._note(f"{field}: rc={rc} ({nvml_error_name(rc)})")
        return None

    def read(self) -> dict:
        """One sample: dict(pstate:int, sm_mhz:int, mem_mhz:int, watts:float, util:int); unavailable fields are None."""
        ps = self._uint_field("pstate", "nvmlDeviceGetPerformanceState")
        sm = self._uint_field("sm_mhz", "nvmlDeviceGetClockInfo", CLOCK_SM)
        mem = self._uint_field("mem_mhz", "nvmlDeviceGetClockInfo", CLOCK_MEM)
        mw = self._uint_field("watts", "nvmlDeviceGetPowerUsage")
        watts = None if mw is None else mw / 1000.0
        util = None
        fn = getattr(self._l, "nvmlDeviceGetUtilizationRates", None)
        if fn is None:
            self._note("util: nvmlDeviceGetUtilizationRates NOT_SUPPORTED")
        else:
            _bind(fn, [C.c_void_p, C.POINTER(_Util)], C.c_int)
            u = _Util()
            rc = int(fn(self.handle, C.byref(u)))
            if rc == 0:
                util = int(u.gpu)
            else:
                self._note(f"util: rc={rc} ({nvml_error_name(rc)})")
        return {"pstate": ps, "sm_mhz": sm, "mem_mhz": mem, "watts": watts, "util": util}


def _bind(fn, argtypes, restype) -> None:
    """Set explicit argtypes/restype on one ctypes callable; a fake lib whose objects reject attributes keeps working unchanged."""
    try:
        fn.argtypes = list(argtypes)
        fn.restype = restype
    except Exception:  # noqa: BLE001 -- plain-Python fakes may not need binding; the call itself still runs
        pass


class PynvmlReader:
    """Same read()/notes() contract as NvmlReader on TOP of a loaded pynvml module (nvidia-ml-py). Handles stay whatever the module returns."""

    def __init__(self, mod, bus_id=None, index: int = 0) -> None:
        self._m = mod
        self.notes: list = []
        self.handle = None
        mod.nvmlInit()
        if bus_id:
            try:
                self.handle = mod.nvmlDeviceGetHandleByPciBusId(str(bus_id).encode())
            except Exception as exc:  # noqa: BLE001
                self.notes.append(f"handle-by-pci-busid: {nvml_error_name(exc)}")
        if self.handle is None:
            try:
                self.handle = mod.nvmlDeviceGetHandleByIndex(int(index))
            except Exception as exc:  # noqa: BLE001
                raise RuntimeError(f"nvmlDeviceGetHandleByIndex refused [{nvml_error_name(exc)}]: {exc}") from None
            if bus_id:
                self.notes.append(f"handle: by-index fallback (index={index}) after the bus-id path")
            else:
                self.notes.append(f"handle: by-index (index={index}), no bus id given")

    def _note(self, text: str) -> None:
        if text not in self.notes:
            self.notes.append(text)

    def _call(self, field: str, fname: str, *pre):
        fn = getattr(self._m, fname, None)
        if fn is None:
            self._note(f"{field}: {fname} NOT_SUPPORTED")
            return None
        try:
            return fn(self.handle, *pre)
        except Exception as exc:  # noqa: BLE001 -- every refusal stays named, never a silent 0
            self._note(f"{field}: {nvml_error_name(exc)}")
            return None

    def read(self) -> dict:
        """One sample with the same keys as NvmlReader.read(); unavailable fields are None."""
        ps = self._call("pstate", "nvmlDeviceGetPerformanceState")
        sm = self._call("sm_mhz", "nvmlDeviceGetClockInfo", getattr(self._m, "NVML_CLOCK_SM", CLOCK_SM))
        mem = self._call("mem_mhz", "nvmlDeviceGetClockInfo", getattr(self._m, "NVML_CLOCK_MEM", CLOCK_MEM))
        mw = self._call("watts", "nvmlDeviceGetPowerUsage")
        watts = None if mw is None else int(mw) / 1000.0
        util = None
        u = self._call("util", "nvmlDeviceGetUtilizationRates")
        if u is not None:
            util = int(getattr(u, "gpu", getattr(u, "level", 0)))
        return {"pstate": None if ps is None else int(ps), "sm_mhz": None if sm is None else int(sm),
                "mem_mhz": None if mem is None else int(mem), "watts": watts,
                "util": None if util is None else int(util)}


def load_pynvml(search_dirs=()):
    """Import pynvml.py BY PATH from the helpers dirs, then this module's own directory; None when no candidate exists (the ctypes fallback is fine)."""
    import importlib.util
    import sys
    dirs = [d for d in search_dirs if d]
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in dirs:
        dirs.append(here)
    for d in dirs:
        cand = os.path.join(d, "pynvml.py")
        if os.path.isfile(cand):
            spec = importlib.util.spec_from_file_location("pynvml", cand)
            mod = importlib.util.module_from_spec(spec)
            sys.modules["pynvml"] = mod          # pynvml resolves its own errors AS CLASSES through sys.modules[__name__] -- it must be registered BEFORE exec
            spec.loader.exec_module(mod)
            return mod
    return None


def make_reader(bus_id=None, index: int = 0, search_dirs=(), lib=None, pynvml_module=None):
    """Preferred NVML path: a pynvml module (given directly or found in ``search_dirs``); else the ctypes reader, with the pynvml refusal named."""
    note = None
    mod = pynvml_module
    if mod is None:
        try:
            mod = load_pynvml(search_dirs)
        except Exception as exc:  # noqa: BLE001
            note = f"pynvml load failed [{nvml_error_name(exc)}]: {exc}"
    if mod is not None:
        try:
            r = PynvmlReader(mod, bus_id=bus_id, index=index)
        except Exception as exc:  # noqa: BLE001 -- the ctypes fallback still answers; the refusal stays named
            note = f"pynvml path refused [{nvml_error_name(exc)}]: {exc}"
            r = None
        if r is not None:
            if note:
                r.notes.insert(0, note)
            return r
    r = NvmlReader(bus_id=bus_id, index=index, lib=lib)
    if note:
        r.notes.insert(0, note)
    return r


def sample_window(read_fn, seconds: float, hz: float = 10.0, settle_s: float = 0.0) -> list:
    """``seconds`` of samples at ``hz``; everything before ``settle_s`` is dropped (the card needs its settle between phases)."""
    seconds = float(seconds)
    settle_s = float(settle_s)
    dt = 1.0 / max(float(hz), 1e-6)
    t0 = time.monotonic()
    deadline = t0 + max(seconds, settle_s + dt)
    out: list = []
    cap = int(seconds * max(float(hz), 1e-6)) + 8
    t = t0 + settle_s
    while len(out) < cap:
        if t >= deadline:
            break
        left = t - time.monotonic()
        if left > 0:
            time.sleep(left)
        out.append(read_fn())
        t += dt
    return out


def summarize(samples) -> dict:
    """Median/min/max per SAMPLE_FIELDS over the non-None readings; a field with no reading stays None (named absence, not 0)."""
    out: dict = {}
    for key in SAMPLE_FIELDS:
        vals = [s[key] for s in samples if s and s.get(key) is not None]
        if vals:
            out[key] = {"median": statistics.median(vals), "min": min(vals), "max": max(vals)}
        else:
            out[key] = None
    return out


class PowerAcceptance:
    """Acceptance for a phase's summary: (pstate deep enough OR SM clock low enough) AND watts under the ceiling.

    The OR is deliberate: a parked-memops card that keeps a high SM clock but still drops below its watt ceiling passes -- what must not happen is
    the 11.11. shape (P2 / 1710 MHz / 124 W while nothing runs). Every None that carries the decision is named in the text; None watts always FAIL.
    """

    def __init__(self, max_watts: float, max_sm_mhz: int, pstate_floor: int = 8) -> None:
        self.max_watts = float(max_watts)
        self.max_sm_mhz = int(max_sm_mhz)
        self.pstate_floor = int(pstate_floor)

    def evaluate(self, summary: dict) -> tuple:
        """-> (ok, text); the text names the measured medians AND the limits."""
        def med(field):
            entry = summary.get(field) if summary else None
            return None if entry is None else entry.get("median")

        w, ps, sm = med("watts"), med("pstate"), med("sm_mhz")
        limits = f"limits pstate>={self.pstate_floor} OR sm_mhz<={self.max_sm_mhz}, watt<={self.max_watts:g}"
        if w is None:
            return False, f"FAIL no watts sample in window ({limits})"
        w_txt = f"{w:g}"
        if ps is None and sm is None:
            return False, f"FAIL no pstate and no sm_mhz sample, measured watt={w_txt} W ({limits})"
        deep = ps is not None and ps >= self.pstate_floor
        low = sm is not None and sm <= self.max_sm_mhz
        quiet = w <= self.max_watts
        why = []
        if not quiet:
            why.append(f"watt {w_txt} > {self.max_watts:g}")
        if not (deep or low):
            why.append(f"pstate {ps} < {self.pstate_floor} and sm_mhz {sm} > {self.max_sm_mhz}")
        measured = f"measured pstate={ps} sm_mhz={sm} watt={w_txt}"
        if why:
            return False, f"FAIL {measured} ({limits}): {'; '.join(why)}"
        return True, f"ok {measured} ({limits})"


class Watchdog:
    """Deadline that fires INSIDE blocking driver calls: a timer thread, not a signal handler.

    On expiry: ONE named FAIL line, then every cleanup hook in its OWN thread with ``hook_grace_s`` grace each (a hung hook costs its grace, never
    the exit), then ``exit_fn(124)``. faulthandler.dump_traceback_later(seconds + 2, exit=True) backs it up at the C level; the timer cancels it
    when it fires or disarm() runs. exit_fn defaults to os._exit and is swappable in tests.
    """

    def __init__(self, card: str = "?", exit_fn=None, hook_grace_s: float = 3.0, out=None, faulthandler_net: bool = True) -> None:
        self.card = card
        self.exit_fn = exit_fn if callable(exit_fn) else os._exit
        self.hook_grace_s = float(hook_grace_s)
        self._out = out if callable(out) else (lambda s: print(s, flush=True))
        self.faulthandler_net = bool(faulthandler_net)
        self._hooks: list = []
        self._timer: threading.Timer | None = None

    def add_cleanup(self, name: str, fn) -> None:
        self._hooks.append((name, fn))

    def arm(self, name: str, seconds: float) -> None:
        self.disarm()
        if self.faulthandler_net:
            try:
                faulthandler.dump_traceback_later(float(seconds) + 2, exit=True)
            except Exception:  # noqa: BLE001 -- the net is best effort, the Timer is the real one
                pass
        timer = threading.Timer(float(seconds), self._fire, args=(name, float(seconds)))
        timer.daemon = True
        self._timer = timer
        timer.start()

    def disarm(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        if self.faulthandler_net:
            try:
                faulthandler.cancel_dump_traceback_later()
            except Exception:  # noqa: BLE001
                pass

    def _cancel_net(self) -> None:
        try:
            faulthandler.cancel_dump_traceback_later()
        except Exception:  # noqa: BLE001
            pass

    def _fire(self, name: str, seconds: float) -> None:
        self._cancel_net()
        self._out(f"PEERWAIT-G0 step={name} card={self.card} FAIL watchdog: {seconds:g} s exceeded inside a driver call")
        for hook_name, fn in self._hooks:
            def run(fn=fn):
                try:
                    fn()
                except Exception:  # noqa: BLE001 -- a hook that throws must not stop the next one or the exit
                    pass
            th = threading.Thread(target=run, name=f"watchdog-hook-{hook_name}", daemon=True)
            th.start()
            th.join(self.hook_grace_s)      # a hung hook costs only its grace
        self.exit_fn(124)


def run_supervised(argv, timeout_s: float, env=None, forward: bool = True) -> tuple:
    """Run ``argv`` as OUR child, forward stdout line by line, kill exactly that pid after the deadline -> rc 124.

    Never pkill/killall, never a foreign pid: subprocess.kill() signals only proc.pid. stdout+stderr stream through one pipe; a feeder thread keeps
    the deadline honest while the child is silent.
    """
    proc = subprocess.Popen(list(argv), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, text=True, bufsize=1)
    q: queue.Queue = queue.Queue()

    def feed() -> None:
        try:
            for ln in proc.stdout:  # type: ignore[union-attr]
                q.put(ln.rstrip("\n"))
        finally:
            q.put(None)

    feeder = threading.Thread(target=feed, daemon=True)
    feeder.start()
    lines: list = []
    deadline = time.monotonic() + float(timeout_s)
    finished = False
    while True:
        left = deadline - time.monotonic()
        if left <= 0:
            break
        try:
            item = q.get(timeout=min(left, 0.2))
        except queue.Empty:
            continue
        if item is None:
            finished = True
            break
        lines.append(item)
        if forward:
            print(item, flush=True)
    if finished:
        try:
            rc = proc.wait(timeout=10)
        except Exception:  # noqa: BLE001
            rc = 124
        return int(rc if rc is not None else 0), lines
    proc.kill()                              # SIGKILL to exactly proc.pid
    try:
        proc.wait(timeout=10)
    except Exception:  # noqa: BLE001
        pass
    return 124, lines
