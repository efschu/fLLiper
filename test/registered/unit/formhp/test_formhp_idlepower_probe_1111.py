# SPDX-License-Identifier: Apache-2.0
"""formhp-idlepower-probe-1111: the pure-CPU pieces of the idle-power MEASURING instrument (formhp_power_probe.py + the supervisor copy peerwait_idlepower_g0_1111.py).

The finding this serves (11.11.): with streams parked on cuStreamWaitValue32 the probe HUNG inside a blocking ctypes/driver call, the SIGALRM handler
never ran (signal handlers only execute between bytecodes of the main thread), and the card sat at P2 / 1710 MHz / 124 W while nothing ran. The fix parts that are
CPU-testable WITHOUT a card: the NvmlReader (swappable lib, NOT_SUPPORTED answers named, never 0; handle stays a c_void_p with explicit argtypes/restype so a pointer
above 2**32 survives EVERY call), the pynvml-preferred make_reader with its named ctypes fallback, sample_window's settle logic, summarize, the PowerAcceptance
condition (pstate OR sm against the ceiling, AND watt), the Watchdog (fires WHILE the main thread sits in libc sleep, cleanup hooks before the exit, a hung hook costs
only its grace), run_supervised (kills exactly its own child, rc 124), observe_run (pure READ: never builds the CUDA driver), the variant selection and the variant-line
aggregation, plus the source scan that keeps every NVML SET call and the nvidia-smi clock flags out of the three probe files. Everything runs with fakes -- no GPU, no
real NVML, serial, never -n. Each test docstring names its MUTANT (the minimal wrong implementation that must turn it red).

Runs CPU-only through bash /srv/flliper/gpu-arb/devtools/box_pytest.sh, serial, never -n."""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import ctypes
import importlib.util
import sys
import time
import types

import pytest

from flliper.srt.layers.moe import formhp_power_probe as pp
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

WRAPPER_PY = "/srv/flliper/work/peerwait_idlepower_g0_1111.py"


# ------------------------------------------------------------------ NVML reader fakes (no GPU, no real NVML)
def _mklib(*, pstate=8, sm=210, mem=9501, mw=48000, gpu_util=3, rc_ps=0, rc_mw=0, rc_sm=0, rc_mem=0, rc_util=0,
           handle=0x123, no_util=False, no_init=False):
    """A stand-in libnvidia-ml as a plain object: ctypes-byref pointers are written through ctypes.cast, exactly like the real struct-write."""
    calls: list = []

    def w_u(p, v):
        ctypes.cast(p, ctypes.POINTER(ctypes.c_uint))[0] = v

    def w_h(p, v):
        ctypes.cast(p, ctypes.POINTER(ctypes.c_void_p))[0] = v

    def init():
        calls.append("init")
        return 0

    def handle_by_bus(bid, p):
        calls.append(("bus", bid.value.decode() if hasattr(bid, "value") else str(bid)))
        w_h(p, handle)
        return 0

    def perf_state(h, p):
        w_u(p, pstate)
        return rc_ps

    def clock(h, which, p):
        calls.append(("clock", int(which)))
        w_u(p, sm if int(which) == pp.CLOCK_SM else mem)
        return rc_sm if int(which) == pp.CLOCK_SM else rc_mem

    def power(h, p):
        w_u(p, mw)
        return rc_mw

    def util(h, p):
        s = ctypes.cast(p, ctypes.POINTER(pp._Util))[0]
        s.gpu, s.memory = gpu_util, gpu_util
        return rc_util

    ns = {"nvmlInit_v2": init, "nvmlDeviceGetHandleByPciBusId_v2": handle_by_bus,
          "nvmlDeviceGetPerformanceState": perf_state, "nvmlDeviceGetClockInfo": clock,
          "nvmlDeviceGetPowerUsage": power, "nvmlDeviceGetUtilizationRates": util}
    if no_util:
        del ns["nvmlDeviceGetUtilizationRates"]
    if no_init:
        del ns["nvmlInit_v2"]
    return types.SimpleNamespace(**ns), calls


def test_nvml_reader_reads_all_five_fields_over_the_bus_id_handle():
    """Five read fields over the bus-id handle; the handle stays a ctypes c_void_p (never a bare int). MUTANT: store `h.value` as an int -> red on the isinstance check."""
    lib, calls = _mklib()
    r = pp.NvmlReader(bus_id="0000:21:00.0", lib=lib)
    assert isinstance(r.handle, ctypes.c_void_p) and r.handle.value == 0x123
    assert ("bus", "0000:21:00.0") in calls and "init" in calls
    s = r.read()
    assert s == {"pstate": 8, "sm_mhz": 210, "mem_mhz": 9501, "watts": 48.0, "util": 3}   # mW -> W
    assert r.notes == []


def test_nvml_reader_names_a_missing_capability_and_never_fakes_zero():
    """NOT_SUPPORTED / absent capability -> None WITH its name in notes, one named note per capability. MUTANT: return 0 instead of None -> red."""
    lib, _calls = _mklib(no_util=True, rc_mw=pp.NVML_NOT_SUPPORTED)
    r = pp.NvmlReader(bus_id="x", lib=lib)
    s = r.read()
    assert s["util"] is None and s["watts"] is None and s["pstate"] == 8                   # None WITH a name, never a silent 0
    joined = "; ".join(r.notes)
    assert "util" in joined and "NOT_SUPPORTED" in joined
    assert len(r.notes) == len(set(r.notes))                                                # one named note per capability, not one per sample


def test_nvml_reader_init_failure_is_named():
    """nvmlInit refuses -> RuntimeError naming the call. MUTANT: swallow the rc and keep going -> red (no raise)."""
    lib, _calls = _mklib(no_init=True)
    with pytest.raises(RuntimeError, match="nvmlInit_v2"):
        pp.NvmlReader(bus_id="x", lib=lib)


def test_handle_above_2pow32_survives_every_call_with_a_real_cfunctype_lib():
    """P1: a REAL ctypes.CFUNCTYPE fake library (not a SimpleNamespace) checks the pointer width end-to-end: handle 0x7F12_3456_7890 (> 2**32) must arrive at EVERY
    later call UNTRUNCATED, which holds because the handle stays a c_void_p and every call gets explicit argtypes/restype. MUTANT: store the handle as a bare int and
    drop argtypes/restype -> the recorded handle loses width / argtypes end up None -> red."""
    BIG = 0x7F1234567890
    seen: list = []
    keep: list = []

    def cb(bid, p):
        ctypes.cast(p, ctypes.POINTER(ctypes.c_void_p))[0] = BIG
        return 0

    def ps(h, p):
        seen.append(int(getattr(h, "value", h)))
        ctypes.cast(p, ctypes.POINTER(ctypes.c_uint))[0] = 8
        return 0

    def pw(h, p):
        seen.append(int(getattr(h, "value", h)))
        ctypes.cast(p, ctypes.POINTER(ctypes.c_uint))[0] = 48000
        return 0

    def mk(sig, fn):
        f = ctypes.CFUNCTYPE(*sig)(fn)
        keep.append(f)                                                                      # callbacks must outlive the call
        return f

    lib = types.SimpleNamespace(
        nvmlInit_v2=mk((ctypes.c_int,), lambda: 0),
        nvmlDeviceGetHandleByPciBusId_v2=mk((ctypes.c_int, ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)), cb),
        nvmlDeviceGetPerformanceState=mk((ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint)), ps),
        nvmlDeviceGetPowerUsage=mk((ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint)), pw),
    )
    r = pp.NvmlReader(bus_id="0000:21:00.0", lib=lib)
    assert r.handle.value == BIG
    s = r.read()
    assert s["pstate"] == 8 and s["watts"] == 48.0
    assert seen and all(v == BIG for v in seen), f"handle lost width in a call: {seen}"     # every follow-up call saw the FULL pointer
    for name in ("nvmlInit_v2", "nvmlDeviceGetHandleByPciBusId_v2", "nvmlDeviceGetPerformanceState", "nvmlDeviceGetPowerUsage"):
        f = getattr(lib, name)
        assert f.argtypes is not None and f.restype is ctypes.c_int                         # explicit types on EVERY call, no implicit conversion
    assert s["sm_mhz"] is None and any("nvmlDeviceGetClockInfo" in n for n in r.notes)      # absent call stays named


# ------------------------------------------------------------------ pynvml-preferred reader
def _fake_pynvml_module(**over):
    """A stand-in pynvml module (the nvidia-ml-py shape the reader needs) -- no GPU, no NVML."""
    from collections import namedtuple
    Util = namedtuple("Util", "gpu memory")

    def mod():
        m = types.ModuleType("pynvml_fake")
        m.NVML_CLOCK_SM, m.NVML_CLOCK_MEM = 1, 2
        m.nvmlInit = lambda: None
        m.nvmlDeviceGetHandleByPciBusId = lambda b: f"h:{b.decode()}"
        m.nvmlDeviceGetHandleByIndex = lambda i: f"h:{i}"
        m.nvmlDeviceGetPerformanceState = lambda h: 8
        m.nvmlDeviceGetClockInfo = lambda h, w: 210 if w == 1 else 9501
        m.nvmlDeviceGetPowerUsage = lambda h: 48000
        m.nvmlDeviceGetUtilizationRates = lambda h: Util(3, 3)
        for k, v in over.items():
            setattr(m, k, v)
        return m
    return mod()


def test_make_reader_prefers_the_pynvml_module_and_reads_the_same_fields():
    """With a pynvml module the SAME five fields come out; no ctypes path is touched. MUTANT: ignore pynvml_module and always build the ctypes reader -> red."""
    m = _fake_pynvml_module()
    r = pp.make_reader(bus_id="0000:21:00.0", pynvml_module=m)
    assert isinstance(r, pp.PynvmlReader)
    s = r.read()
    assert s == {"pstate": 8, "sm_mhz": 210, "mem_mhz": 9501, "watts": 48.0, "util": 3}
    assert r.notes == []


def test_pynvml_field_refusal_stays_named_in_the_reader():
    """One refusing pynvml call -> that FIELD is None with its name in notes, the other fields keep answering. MUTANT: swallow the refusal silently -> the named note is gone -> red."""
    def refuse(h):
        raise RuntimeError("nvmlPowerSounding rc=3")
    m = _fake_pynvml_module(nvmlDeviceGetPowerUsage=refuse)
    r = pp.make_reader(bus_id="x", pynvml_module=m)
    s = r.read()
    assert s["watts"] is None and s["pstate"] == 8 and s["sm_mhz"] == 210
    assert any("watts" in n and "NOT_SUPPORTED" in n for n in r.notes)                     # nvml_error_name turns rc=3 into its NAME


def test_make_reader_falls_back_to_ctypes_when_the_pynvml_handle_refuses():
    """When the pynvml module cannot even open a handle, make_reader falls back to the ctypes reader and NAMES the refusal. MUTANT: let the init exception escape -> red (no reader at all)."""
    def refuse(b):
        raise RuntimeError("no such pci bus rc=4")

    def also(b):
        raise RuntimeError("no such index rc=4")

    m = _fake_pynvml_module(nvmlDeviceGetHandleByPciBusId=refuse, nvmlDeviceGetHandleByIndex=also)
    r = pp.make_reader(bus_id="x", pynvml_module=m, lib=_mklib()[0])
    assert isinstance(r, pp.NvmlReader)
    assert any("pynvml path refused" in n for n in r.notes)                               # the fallback says WHY
    assert r.read()["pstate"] == 8


def test_load_pynvml_finds_the_single_file_by_path(tmp_path):
    """load_pynvml loads pynvml.py from a helpers dir by path (the scp-shipped single file). MUTANT: require a pip-installed package -> red (module not found)."""
    (tmp_path / "pynvml.py").write_text("NVML_CLOCK_SM = 1\nMARK = 'shipped-single-file'\n")
    m = pp.load_pynvml([str(tmp_path)])
    assert m is not None and m.MARK == "shipped-single-file"
    assert pp.load_pynvml([str(tmp_path / "nowhere")]) is None                              # absent dir -> None, the ctypes fallback is fine


# ------------------------------------------------------------------ sampling + summarize
def test_summarize_median_min_max_and_none_safety():
    """Median/min/max per field, None fields stay out WITHOUT poisoning the rest. MUTANT: include None in min() -> TypeError or wrong min -> red."""
    samples = [{"pstate": 8, "sm_mhz": 210, "mem_mhz": 405, "watts": 47.0, "util": 2},
               {"pstate": 8, "sm_mhz": 205, "mem_mhz": 405, "watts": 49.0, "util": None},   # the None field must not poison the others
               {"pstate": 0, "sm_mhz": 1710, "mem_mhz": None, "watts": None, "util": 40}]
    out = pp.summarize(samples)
    assert out["pstate"] == {"median": 8, "min": 0, "max": 8}
    assert out["watts"]["median"] == 48.0 and out["watts"]["min"] == 47.0 and out["watts"]["max"] == 49.0
    assert out["mem_mhz"]["max"] == 405                                                     # mem_mhz values [405,405], the None stays out
    assert out["util"]["median"] == pytest.approx(21.0)                                     # util values [2,40] -> median 21


def test_sample_window_drops_everything_before_the_settle():
    """The settle makes the driver time to drop toward P8 BEFORE measuring. MUTANT: sample from t=0 -> min(stamps) >= 0.03 red."""
    stamps: list = []

    def read_fn():
        stamps.append(time.monotonic() - t0)
        return {"pstate": 8, "sm_mhz": 210, "mem_mhz": 405, "watts": 48.0, "util": 1}

    t0 = time.monotonic()
    out = pp.sample_window(read_fn, 0.15, hz=50.0, settle_s=0.05)
    assert out and len(out) <= int(0.15 * 50) + 8
    assert min(stamps) >= 0.03                                                             # nothing measured inside the settle (tolerance for the scheduler)
    empty = pp.sample_window(lambda: {"watts": 1.0}, 0.15, hz=50.0, settle_s=1.0)          # settle beyond the window -> still >=1 late sample, never a hang
    assert len(empty) <= 3


# ------------------------------------------------------------------ acceptance
def test_acceptance_pstate_deep_but_watts_too_high_is_fail():
    """Watt ceiling is a HARD part of the acceptance -- MUTANT: drop the watt check and judge pstate only -> this turns red (ok would be True at 70 W)."""
    acc = pp.PowerAcceptance(max_watts=60.0, max_sm_mhz=450)
    summary = pp.summarize([{"pstate": 8, "sm_mhz": 210, "mem_mhz": 405, "watts": 70.0, "util": 0}])
    ok, text = acc.evaluate(summary)
    assert ok is False
    assert "70" in text and "60" in text                                                   # the measured value AND the limit are in the text


def test_acceptance_low_clock_with_ok_watts_passes_even_at_shallow_pstate():
    """OR-branch: low SM clock + ok watts passes at a shallow pstate; limits are named in the text. MUTANT: require BOTH pstate and clock -> red."""
    acc = pp.PowerAcceptance(max_watts=60.0, max_sm_mhz=450)
    summary = pp.summarize([{"pstate": 2, "sm_mhz": 210, "mem_mhz": 9501, "watts": 50.0, "util": 5}])
    ok, text = acc.evaluate(summary)
    assert ok is True and "sm_mhz=210" in text and "450" in text


def test_acceptance_parked_shape_p2_1710_124w_is_fail_and_names_the_shape():
    """The 11.11. shape (P2 / 1710 MHz / 124 W while idle) must FAIL with every number named. MUTANT: only compare watts -> pstate 2 would pass -> red."""
    summary = pp.summarize([{"pstate": 2, "sm_mhz": 1710, "mem_mhz": 9501, "watts": 124.0, "util": 30}])
    ok, text = pp.PowerAcceptance(60.0, 450).evaluate(summary)
    assert ok is False and "pstate 2" in text and "1710" in text and "124" in text


def test_acceptance_missing_watts_or_both_clock_sides_is_named_fail():
    """Absence is a named FAIL, never a silent pass. MUTANT: treat None watts as 0 -> the FAIL line disappears -> red."""
    ok, text = pp.PowerAcceptance(60.0, 450).evaluate(pp.summarize([{"watts": None, "pstate": 8, "sm_mhz": 210}]))
    assert ok is False and "no watts sample" in text
    ok2, text2 = pp.PowerAcceptance(60.0, 450).evaluate(pp.summarize([{"watts": 40.0, "pstate": None, "sm_mhz": None}]))
    assert ok2 is False and "pstate" in text2 and "sm_mhz" in text2


def test_limits_for_card_kinds():
    """Named per-card ceilings (3080 60 W, V100 50 W since I3B5 -- the 06.11. spinning V100 read ~66 W, the quiet one ~40 W; 450 MHz); the used key is returned too.
    MUTANT: one global ceiling for all kinds -> red on the V100 pair."""
    assert pp.limits_for("3080")[0] == 60.0 and pp.limits_for("v100")[0] == 50.0
    assert pp.limits_for("r3")[0] == 50.0 and pp.limits_for("r4")[1] == pp.DEFAULT_MAX_SM_MHZ
    w, sm, key = pp.limits_for("mystery")                                                  # unknown kind -> the v100 ceiling, SAYING which key was used
    assert (w, sm, key) == (50.0, pp.DEFAULT_MAX_SM_MHZ, "v100")


# ------------------------------------------------------------------ Watchdog
def test_watchdog_fires_while_the_main_thread_sits_in_a_libc_call():
    """The heart of the 11.11. fix: a THREAD timer must fire WHILE the main thread blocks inside ctypes' libc sleep (signal handlers would not). MUTANT: use
    signal.alarm instead of threading.Timer -> the exit lands after the sleep -> the < 2.0 s assert turns red."""
    seen: list = []
    wd = pp.Watchdog(card="t3080", exit_fn=lambda code: seen.append(("exit", code, time.perf_counter())), hook_grace_s=0.5, out=seen.append)
    t0 = time.perf_counter()
    wd.arm("park_power", 0.3)
    try:
        libc = ctypes.CDLL("libc.so.6")
    except OSError:
        libc = ctypes.CDLL(None)
    libc.sleep(3)
    wd.disarm()
    fails = [s for s in seen if isinstance(s, str)]
    assert fails and "FAIL watchdog: 0.3 s exceeded inside a driver call" in fails[0] and "step=park_power" in fails[0]
    exits = [s for s in seen if isinstance(s, tuple)]
    assert exits and exits[0][1] == 124
    assert exits[0][2] - t0 < 2.0                                                          # the exit came WHILE the sleep still ran, not after it
    assert time.perf_counter() - t0 >= 2.0                                                 # proof: the main thread was still inside the call


def test_watchdog_runs_cleanup_hooks_before_exit_and_a_hung_hook_costs_only_its_grace():
    """Cleanup hooks run BEFORE exit_fn; one hung hook only burns its grace. MUTANT: call exit_fn before the hooks -> hook-fast never lands -> red."""
    log: list = []
    wd = pp.Watchdog(card="t", exit_fn=lambda code: log.append(("exit", code)), hook_grace_s=0.3, out=log.append, faulthandler_net=False)
    wd.add_cleanup("fast", lambda: log.append("hook-fast"))
    wd.add_cleanup("hung", lambda: time.sleep(5))                                          # must not delay exit_fn beyond the mini grace
    t0 = time.perf_counter()
    wd.arm("setup", 0.1)
    time.sleep(1.0)
    names = [e for e in log if e in ("hook-fast",) or (isinstance(e, tuple))]
    assert names == ["hook-fast", ("exit", 124)]
    assert time.perf_counter() - t0 < 2.5                                                  # hung hook held its grace, nothing more


def test_watchdog_disarm_cancels_the_faulthandler_net():
    """After a clean disarm the C-level net must NOT dump-and-exit the process during the NEXT quiet phase. MUTANT: skip cancel_dump_traceback_later() -> the C net fires -> red."""
    seen: list = []
    wd = pp.Watchdog(card="t", exit_fn=seen.append, hook_grace_s=0.3, out=lambda s: None, faulthandler_net=True)
    wd.arm("cas_basic", 0.4)
    wd.disarm()
    time.sleep(0.9)                                                                        # the dumped deadline is 2.4 s; survive this window
    assert seen == []                                                                      # neither the timer nor the C-net fired


# ------------------------------------------------------------------ supervised child run
def test_run_supervised_kills_only_its_own_sleeping_child():
    """Deadline -> SIGKILL to exactly proc.pid -> rc 124. MUTANT: forget proc.kill() -> the child stays alive -> red on the gone-check."""
    code = "import os; print('PID', os.getpid(), flush=True); import time; time.sleep(60)"
    rc, lines = pp.run_supervised([sys.executable, "-I", "-c", code], 0.5)
    assert rc == 124
    pid = int([ln for ln in lines if ln.startswith("PID ")][0].split()[1])
    deadline = time.monotonic() + 2.0
    gone = False
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            gone = True
            break
        time.sleep(0.05)
    assert gone                                                                            # exactly THAT child is gone, nothing else was touched


def test_run_supervised_passes_through_a_healthy_child():
    """A healthy child's lines stream through in order with rc 0. MUTANT: forward only the last line -> red on the order/count assert."""
    rc, lines = pp.run_supervised([sys.executable, "-I", "-c", "print('PEERWAIT-G0 step=a card=x ok one', flush=True); print('two')"], 10.0)
    assert rc == 0
    assert lines == ["PEERWAIT-G0 step=a card=x ok one", "two"]


# ------------------------------------------------------------------ observe_run (supervisor copy): pure READ, never a CUDA context
def _load_wrapper():
    if not os.path.isfile(WRAPPER_PY):
        pytest.skip(f"the copy of the probe is not synced to this test host ({WRAPPER_PY})")   # box_pytest ships python/ + test/ only
    spec = importlib.util.spec_from_file_location("peerwait_idlepower_g0_1111", WRAPPER_PY)
    assert spec is not None and spec.loader is not None, f"wrapper missing at {WRAPPER_PY}"
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _FixedReader:
    notes: list = []

    def read(self):
        return {"pstate": 8, "sm_mhz": 210, "mem_mhz": 405, "watts": 48.0, "util": 3}


def test_observe_run_prints_median_min_max_and_never_builds_the_driver():
    """observe_run is the --observe-only body: NVML reads only. It must never call drv_factory (no CUDA context on a RUNNING server) and its line names median/min/max
    per field plus `no-cuda`. MUTANT: let observe_run call drv_factory first -> the drv-call counter is non-zero -> red."""
    wp = _load_wrapper()
    out: list = []
    drv_calls: list = []
    rc = wp.observe_run(pp, lambda: _FixedReader(), lambda: drv_calls.append(1), 0.1, "t3080", out=out.append)
    assert rc == 0 and drv_calls == []
    joined = "\n".join(out)
    assert "step=observe card=t3080 ok" in joined and "no-cuda" in joined
    assert "watts=48.0/48.0/48.0" in joined and "pstate=8/8/8" in joined                   # median/min/max per field
    assert "RESULT PASS" in joined


def test_observe_run_refuses_named_when_the_reader_answers_nothing():
    """No reading at all = FAIL with names, never a silent PASS. MUTANT: default empty fields to 0 -> PASS on nothing -> red."""
    wp = _load_wrapper()

    class _Dead:
        notes: list = []

        def read(self):
            return {k: None for k in pp.SAMPLE_FIELDS}

    out: list = []
    rc = wp.observe_run(pp, lambda: _Dead(), lambda: None, 0.1, "tv100", out=out.append)
    assert rc == 1 and any("step=observe card=tv100 FAIL" in s for s in out) and any("RESULT FAIL" in s for s in out)


# ------------------------------------------------------------------ the source stays a pure measuring instrument
def test_the_three_probe_files_carry_no_nvml_set_calls():
    """The instrument only READS: no NVML setter call, no nvidia-smi clock flag anywhere in probe, supervisor or wrapper. MUTANT: add one nvmlDeviceSetGpuLockedClocks
    call to NvmlReader.__init__ -> this scan turns red by name."""
    banned = ("SetGpuLockedClocks", "SetMemoryLockedClocks", "-lgc", "-lmc", "-rgc", "-rmc")
    files = [pp.__file__] + [f for f in (WRAPPER_PY, WRAPPER_PY[:-3] + ".sh") if os.path.isfile(f)]   # Exist on the rig host only; the module itself is always scanned
    for f in files:
        src = open(f).read()
        for tok in banned:
            assert tok not in src, f"{f} carries a clock-writing call/flag ({tok}) against the measure-only rule"


# ------------------------------------------------------------------ variant selection + aggregation
def test_select_variants_parser():
    """Comma list -> names; unknown names refused BY NAME. MUTANT: accept any name silently -> red on the raises."""
    assert pp.select_variants(None) == list(pp.VARIANTS)
    assert pp.select_variants("") == list(pp.VARIANTS)
    assert pp.select_variants("v_hostflag_store") == ["v_hostflag_store"]
    assert pp.select_variants("v_cas_ctx2_eager, v_hostflag_store ") == ["v_cas_ctx2_eager", "v_hostflag_store"]
    with pytest.raises(ValueError, match="v_nonsense"):
        pp.select_variants("v_nonsense")


def _vline(name, ok=True, wake="312/980", watts="48.1", pstate="8"):
    return f"PEERWAIT-G0 step=variant:{name} card=3080 {'ok' if ok else 'FAIL'} wake_us={wake} W={watts} pstate={pstate}"


def test_summarize_variant_lines_tables_every_variant():
    """Every variant lands in the table with ok + values. MUTANT: skip a variant with no line silently -> missing-token assert red."""
    lines = [_vline(v) for v in pp.VARIANTS]
    ok, text = pp.summarize_variant_lines(lines)
    assert ok is True and text.startswith("variants: ") and "v_cas_ctx2_lazy=ok/312/980/48.1/8" in text


def test_summarize_variant_lines_missing_or_failed_variant_breaks_the_table():
    """Missing or FAIL entries break all_ok and stay named. MUTANT: treat missing as ok -> red."""
    ok, text = pp.summarize_variant_lines([_vline("v_cas_ctx2_eager"), _vline("v_writevalue_same_ctx", ok=False, wake="-/-")])
    assert ok is False
    assert "v_cas_ctx2_lazy=missing" in text and "v_writevalue_same_ctx=FAIL/-/-/48.1/8" in text


# ------------------------------------------------------------------ the module stays import-lean (probe loads it under python -I)
def test_the_module_has_no_flliper_import_and_compiles():
    """The -I probe loads the helper BY PATH; package imports would break that. MUTANT: add `from flliper...` to the probe -> red."""
    import py_compile

    here = os.path.dirname(os.path.abspath(pp.__file__))
    src = open(os.path.join(here, "formhp_power_probe.py")).read()
    assert "\nfrom flliper" not in src and "\nimport flliper" not in src                   # the -I probe loads it by PATH, package imports would break it
    py_compile.compile(os.path.join(here, "formhp_power_probe.py"), doraise=True)
