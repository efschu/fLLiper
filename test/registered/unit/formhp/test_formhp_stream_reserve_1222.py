# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1222: ``torch.cuda.Stream()`` never hands out the compute stream a second time (formhp_stream_reserve).

Two worlds: a stand-in of torch's classes over c10's pool, and torch's OWN class -- objects of ``torch.cuda.Stream`` made without its constructor (that one needs a card;
``PyType_GenericAlloc`` leaves the C fields zero, ctypes writes id / card into them), in a process of its own. The stand-in alone had hidden the defect of 4225427335: a
Python class clears its weak references when it dies, torch's does not."""
from __future__ import annotations

import ast
import json
import os
import subprocess
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_stream_reserve as V  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

SRT = os.path.dirname(os.path.abspath(V.__file__))


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(V.ENV, raising=False)
    V._reset_for_tests()
    yield
    V._reset_for_tests()


def _torch():
    """torch/cuda/streams.py over c10/cuda/CUDAStream.cpp: 32 a card and priority, round robin, id = no. << 5 | type << 1 | 1; an external stream's id is its handle."""
    count = {}

    class _CudaStreamBase:
        __slots__ = ("stream_id", "device_index")            # no weak references: a module that takes one falls over here

        def __new__(cls, priority=0, stream_id=0, device_index=0, device_type=0, stream_ptr=0):
            s = object.__new__(cls)
            s.device_index = device_index
            if stream_ptr or stream_id or device_type:
                s.stream_id = stream_ptr or stream_id
            else:
                pri = max(0, min(3, -priority))
                n = count[(device_index, pri)] = count.get((device_index, pri), -1) + 1
                s.stream_id = (n % 32) << 5 | (pri + 1) << 1 | 1
            return s

    class Stream(_CudaStreamBase):
        __slots__ = ("__dict__",)

        def __new__(cls, device=None, priority=0, **kwargs):
            if device is not None:
                kwargs.setdefault("device_index", int(device))
            return super().__new__(cls, priority=priority, **kwargs)

    class ExternalStream(Stream):
        __slots__ = ()

        def __new__(cls, stream_ptr, device=None, **kwargs):
            return super().__new__(cls, stream_ptr=stream_ptr, device_index=int(device or 0), **kwargs)

    return Stream, ExternalStream


no = lambda s: s.stream_id >> 5  # noqa: E731


def test_torchs_round_robin_hands_out_the_compute_stream_again():
    """The device until c11 and the open door after it: the 35th draw IS the 3rd."""
    S, _X = _torch()
    d = [S(device=0) for _ in range(35)]
    assert no(d[34]) == no(d[2]) == 2


def test_a_reserved_stream_is_never_drawn_again(caplog):
    S, _X = _torch()
    assert V.install(S)
    with caplog.at_level("INFO"):
        d = [S(device=0) for _ in range(29)]
        V.reserve(d[2], "the compute stream")
        V.reserve(d[28], "the stream of the results' copies")
        late = [S(device=0) for _ in range(200)]
    assert {2, 28} & {no(s) for s in late} == set() and {no(s) for s in late} == set(range(32)) - {2, 28}
    assert [no(s) for s in late[:7]] == [29, 30, 31, 0, 1, 3, 4]              # only the reserved one is left out, the order stays
    assert "draw no. 35 on cuda:0 by test_formhp_stream_reserve_1222.py:" in caplog.text and "no. 2 is the compute stream, it gets no. 3" in caplog.text


def test_mutant_without_the_reservation_the_late_draw_gets_it():
    S, _X = _torch()
    V.install(S)
    d = [S(device=0) for _ in range(35)]
    assert no(d[34]) == 2


def test_the_first_32_draws_are_silent_and_every_later_one_names_its_caller(caplog):
    S, _X = _torch()
    V.install(S)

    def grow():
        return S(device=0)

    with caplog.at_level("INFO"):
        [S(device=0) for _ in range(32)]
        assert "draw no." not in caplog.text
        grow()
        [S(device=0) for _ in range(1000)]
    lines = [x for x in caplog.messages if "draw no." in x]
    assert "draw no. 33 on cuda:0 by" in lines[0] and " grow <MainThread>" in lines[0] and "it gets, perhaps with somebody else, no. 0" in lines[0]
    assert len(lines) == V.LATE_FIRST + 1001 // V.LATE_EVERY                  # a caller that draws one per call does not fill the log


def test_an_existing_stream_by_its_id_or_handle_is_no_draw(caplog):
    """``torch.cuda.current_stream()`` rebuilds the compute stream many times a round."""
    S, X = _torch()
    V.install(S)
    d = [S(device=0) for _ in range(3)]
    V.reserve(d[2], "the compute stream")
    n = dict(V._DRAWS)
    again = [S(stream_id=d[2].stream_id, device_index=0, device_type=1) for _ in range(100)]
    assert all(no(a) == 2 and type(a) is S for a in again) and X(0xBEEF0, device=0).stream_id == 0xBEEF0
    assert V._DRAWS == n and "draw no." not in caplog.text


def test_cards_and_priorities_apart():
    S, _X = _torch()
    V.install(S)
    a, b = S(device=0), S(device=1)
    V.reserve(a, "the compute stream")
    assert 0 not in {no(s) for s in [S(device=0) for _ in range(40)]} and 0 in {no(s) for s in [S(device=1) for _ in range(40)]}
    assert 0 in {no(s) for s in [S(device=0, priority=-3) for _ in range(40)]} and b is not None


def test_what_the_pool_cannot_draw_is_not_reserved():
    """The default stream (id 0), a driver stream (an even id), a CPU device's object, None: nothing to keep back, no complaint."""
    S, X = _torch()
    for st in (None, X(0xBEEF0, device=0), S(stream_id=0, device_index=0, device_type=1), object()):
        V.reserve(st, "x")
    assert V._RESERVED == {} and V._ST["errors"] == 0


def test_everything_reserved_still_ends(caplog):
    S, _X = _torch()
    V.install(S)
    [V.reserve(S(device=0), "all") for _ in range(32)]
    assert type(S(device=0)) is S


def test_an_error_in_here_costs_nothing(monkeypatch, caplog):
    S, _X = _torch()
    V.install(S)
    monkeypatch.setattr(V, "_drawn", lambda *a: (_ for _ in ()).throw(RuntimeError("books")))
    assert len([S(device=0) for _ in range(5)]) == 5 and V._ST["errors"] == 5 and caplog.text.count("torch's round robin serves") == 1


def test_the_switch_and_a_second_install(monkeypatch):
    S, _X = _torch()
    monkeypatch.setenv(V.ENV, "0")
    first = S(device=0)
    assert V.install(S) is False
    V.reserve(first, "the compute stream")
    assert V._RESERVED == {} and 0 in {no(s) for s in [S(device=0) for _ in range(40)]}
    monkeypatch.delenv(V.ENV)
    assert V.install(S) and V.install(S) and S.__new__ is S.__dict__["__new__"].__func__          # default on; wrapped once


@pytest.mark.parametrize("names_first", [False, True])
def test_it_lives_with_the_wrapper_that_names_the_streams(monkeypatch, names_first, caplog):
    import torch

    from flliper.srt import formhp_pfpool as P

    S, _X = _torch()
    S.cuda_stream = property(lambda s: 0x5000 + s.stream_id)
    monkeypatch.setattr(torch.cuda, "Stream", S)
    monkeypatch.setattr(P, "_STREAM_NAMES", {})
    if names_first:
        assert P.install_stream_names()
    V.install(S)
    assert P.install_stream_names()
    with caplog.at_level("INFO"):
        d = [S(device=0) for _ in range(3)]
        V.reserve(d[2], "the compute stream")
        d += [S(device=0) for _ in range(35)]
    assert 2 not in [no(s) for s in d[3:]]
    assert all("test_formhp_stream_reserve_1222.py" in P._STREAM_NAMES[s.cuda_stream] for s in d)
    assert "by test_formhp_stream_reserve_1222.py:" in caplog.text


# ------------------------------------------------------------------------------------------------------------------------- torch's own class, without a card
REAL = r'''
import ctypes, gc, json, os, sys, weakref
import torch
from torch.cuda import streams as T
S = torch.cuda.Stream
raw = ctypes.pythonapi.PyType_GenericAlloc; raw.restype = ctypes.py_object; raw.argtypes = [ctypes.py_object, ctypes.c_ssize_t]
def make(cls, sid, dev=0):
    s = raw(cls, 0)
    ctypes.c_int64.from_address(id(s) + 16).value = sid              # THPStream: stream_id, device_type, device_index (torch/csrc/Stream.h)
    ctypes.c_int64.from_address(id(s) + 24).value = 1
    ctypes.c_int64.from_address(id(s) + 32).value = dev
    return s
out = {"torch": torch.__version__}
# 1. what torch does with a weak reference to one of its streams (kept alive to the end: the reference points at freed memory afterwards)
hit = []; s = make(S, 3); keep = weakref.finalize(s, hit.append, 1); keep.atexit = False
out["fields"] = [s.stream_id, s.device_index]
del s; gc.collect(); out["told_of_the_death"] = len(hit)
# 2. the module on the real class: its constructor replaced by c10's round robin over real objects
n = [-1]
def pool(c, device=None, priority=0, **kw):
    if kw: return make(c, kw["stream_id"], kw.get("device_index", 0))
    n[0] += 1; return make(c, (n[0] % 32) << 5 | 3)
S.__new__ = staticmethod(pool)
from flliper.srt import formhp_stream_reserve as V
assert V.install()
d = [torch.cuda.Stream() for _ in range(3)]
V.reserve(d[2], "the compute stream")
late = []
for _ in range(500):                                                 # drawn and dropped, as the device's late callers do
    late.append(torch.cuda.Stream(device=None).stream_id >> 5)
out["late"] = sorted(set(late)); out["errors"] = V._ST["errors"]
out["rebuilt"] = torch.cuda.Stream(stream_id=d[2].stream_id, device_index=0, device_type=1).stream_id >> 5
print(json.dumps(out)); sys.stdout.flush(); os._exit(0)
'''


def test_on_torchs_own_class():
    env = dict(os.environ, PYTHONPATH=os.path.dirname(os.path.dirname(SRT)), CUDA_VISIBLE_DEVICES="")
    r = subprocess.run([sys.executable, "-W", "ignore", "-c", REAL], capture_output=True, text=True, timeout=170, env=env)
    assert r.returncode == 0, r.stderr[-2000:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out["fields"] == [3, 0] and out["errors"] == 0
    assert out["late"] == sorted(set(range(32)) - {2}) and out["rebuilt"] == 2
    if out["torch"].startswith("2.11."):
        assert out["told_of_the_death"] == 0                                  # why nothing in this tree may ask a weak reference whether a stream is still there


# ------------------------------------------------------------------------------------------------------------------------------------------- the tree
def test_no_weak_reference_to_a_stream_or_an_event_in_the_tree():
    """By name: ``weakref.ref / finalize / proxy(<something called stream or event>)``. The one there was (formhp_stream_names.note) holds the object now."""
    bad = []
    for base, _d, files in os.walk(SRT):
        for f in files:
            if not f.endswith(".py"):
                continue
            p = os.path.join(base, f)
            src = open(p, encoding="utf-8", errors="replace").read()
            if "weakref" not in src:
                continue
            for n in ast.walk(ast.parse(src)):
                if isinstance(n, ast.Call) and n.args and ast.unparse(n.func).split(".")[-1] in ("ref", "finalize", "proxy") and "weakref" in ast.unparse(n.func):
                    a = ast.unparse(n.args[0]).lower().split(".")[-1].split("[")[0]
                    if a in ("st", "stream", "s", "ev", "event") or a.endswith(("_stream", "_ev", "_event")):
                        bad.append(f"{os.path.relpath(p, SRT)}:{n.lineno} {ast.unparse(n)[:80]}")
    assert bad == []


def test_a_named_stream_is_held():
    from flliper.srt import formhp_stream_names as N

    S, _X = _torch()
    N._reset_for_tests()
    try:
        st = S(device=0)
        N.note("swap", st)
        N.note("swap", st)
        assert [(n, s.stream_id) for n, s in N.named()] == [("swap", st.stream_id)] and len(N._REG) == 1
    finally:
        N._reset_for_tests()


def test_the_ranks_arm_it_first_and_the_scheduler_reserves_its_two_streams():
    src = open(os.path.join(SRT, "managers", "scheduler.py")).read()
    mod = ast.parse(src)
    fn = next(n for n in mod.body if isinstance(n, ast.FunctionDef) and n.name == "run_scheduler_process")
    calls = [(n.lineno, ast.unparse(n.func)) for n in ast.walk(fn) if isinstance(n, ast.Call)]
    arm, made = [ln for ln, f in calls if f == "_arm_stream_reserve"], [ln for ln, f in calls if f == "Scheduler"]
    assert len(arm) == 1 and made and arm[0] < min(made)
    init = next(n for c in mod.body if isinstance(c, ast.ClassDef) and c.name == "Scheduler" for n in c.body if isinstance(n, ast.FunctionDef) and n.name == "init_overlap")
    said = [ast.unparse(n) for n in ast.walk(init) if isinstance(n, ast.Call) and ast.unparse(n.func) == "_reserve_stream"]
    assert [x.split("(")[1].split(",")[0] for x in said] == ["self.forward_stream", "self.copy_stream"]
