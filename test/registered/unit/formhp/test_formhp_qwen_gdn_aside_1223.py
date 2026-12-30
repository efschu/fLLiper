# SPDX-License-Identifier: Apache-2.0
"""qwen-v100-1223 (FORMHP-GDN-ASIDE): the accepted rows of a decode round go into the GDN states on a stream of their own, beside the draft of the next round. No card.

The real parts: csrc/mamba/gdn_state_fold.cuh's own PTX (nvcc, sm_120) in the emulator, the Triton kernels that move the ring's cursors (and the old fold) in Triton's interpreter, the real state pool
(HybridReqToTokenPool), the real CommitGraph, Recorder, program and C++ round engine; a card's streams are threads here, its captured graphs closures.
  * the kernel: every head of every layer and session against FP64, whatever the number of blocks; rings that wrap, the state left for the cache on the way, sessions that keep nothing; nobody else's
    memory; no two blocks on one word; planted faults are refused by the boot's own verdict;
  * the fold takes nothing out of a capture pool and reads no state the round's stream writes meanwhile, and the other way round;
  * rounds of ONE, FIVE and EIGHT sessions on the engine: every check pass finds the states whole and right, although the fold is still at work when the draft begins; what was not accepted leaves no
    trace; the switch between rounds; a stranger behind the read-done event;
  * the COUNTER-PROOF: the same rounds without the join, and a stranger behind the event as it was, DO read a state too early;
  * who fences the forward stream for a state fences the other stream too; the recorder refuses a round that never waits; the clock's line."""
from __future__ import annotations

import contextlib
import ctypes
import functools
import inspect
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import threading
import time
import types
from unittest import mock

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
INTERPRETS = os.environ.get("TRITON_INTERPRET") == "1"     # never set here: every worker imports every test file, and other files compile their Triton kernels
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_qwen_hc_prompt_1223 as T  # noqa: E402  -- nvcc and the includes
from flliper.jit_kernel import gdn_state_fold as K  # noqa: E402
from flliper.jit_kernel import utils as ju  # noqa: E402
from flliper.srt import formhp_tailclock as tc  # noqa: E402
from flliper.srt.layers.attention import formhp_commit_graph as cg  # noqa: E402
from flliper.srt.layers.attention import formhp_gdn_aside as A  # noqa: E402
from flliper.srt.layers.attention.mamba import mamba_state_scatter_triton as scatter  # noqa: E402
from flliper.srt.speculative import formhp_round_loop as rl  # noqa: E402
from flliper.srt.speculative import formhp_round_record as rr  # noqa: E402
from ptx_card_1223 import Card  # noqa: E402
from ptx_more_1223 import More  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=300, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

needs_nvcc = T.needs_nvcc
CUH = pathlib.Path(ju.__file__).resolve().parent / "csrc/mamba/gdn_state_fold.cuh"
MODULE = K._jit_gdn_state_fold_module
REAL_FOLD = K.fold


def interpreted(fn):
    """Triton looks for its interpreter once, at the first import: the test runs in a process of its own that has it."""
    @functools.wraps(fn)
    def run(*a, **kw):
        if INTERPRETS:
            return fn(*a, **kw)
        env = {**os.environ, "TRITON_INTERPRET": "1", "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
        node = os.environ.get("PYTEST_CURRENT_TEST", "").rsplit(" ", 1)[0].split("::", 1)[1]
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "-p", "no:xdist", f"{__file__}::{node}"], env=env, capture_output=True, text=True, timeout=1500)
        assert r.returncode == 0, (r.stdout + r.stderr)[-3000:]
    return run


# ---- the kernel's PTX, its one structure taken apart into parameters ---------------------------------------------------------------------------------------------------------------------
@functools.lru_cache(None)
def _ptx(k=128, v=128, ring=16, fault=()):
    import tvm_ffi.cpp as cpp

    got = {}

    def stop(_name, **kw):
        got.update(kw)
        raise T._Stop

    make = getattr(MODULE, "__wrapped__", MODULE)
    with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {"TVM_FFI_CACHE_DIR": d}), mock.patch.object(cpp, "load_inline", stop), ju.override_jit_cuda_arch(12, 0):
        with contextlib.suppress(T._Stop):
            make(k, v, ring)
        text = "\n".join(got["cuda_sources"]) + "\n"
        if fault:
            kernel = CUH.read_text(encoding="utf-8")
            assert kernel.count(fault[0]) >= 1, fault[0]
            changed = pathlib.Path(d) / CUH.name
            changed.write_text(kernel.replace(*fault), encoding="utf-8")
            assert text.count(str(CUH)) == 1
            text = text.replace(str(CUH), str(changed))
        cu = pathlib.Path(d) / "cuda.cu"
        cu.write_text(text, encoding="utf-8")
        inc = ["-I" + str(pathlib.Path(i).resolve()) for i in T._tvm_includes() + list(got.get("extra_include_paths", []))]
        r = subprocess.run([T._nvcc(), "-ptx", str(cu), "-o", str(cu) + ".ptx", "-Xcompiler", "-fPIC", "-arch=sm_120", *got.get("extra_cuda_cflags", []), *inc], capture_output=True, text=True, timeout=900)
        assert r.returncode == 0, r.stderr[-3000:]
        ptx = pathlib.Path(str(cu) + ".ptx").read_text(encoding="utf-8")
    body = next(b for b in re.split(r"(?=\.visible \.entry )", ptx) if b.startswith(".visible .entry") and "gdn_state_fold_kernel" in b.split("(")[0])
    decl = re.search(r"\.param \.align \d+ \.b8 (\w+)\[(\d+)\]", body)
    bases = {decl.group(1)}
    while True:                                                               # nvcc reads the structure through copies of its address
        more = {m.group(1) for m in re.finditer(r"mov\.[bu]64\s+(%rd\d+), ([%\w]+);", body) if m.group(2) in bases} - bases
        if not more:
            break
        bases |= more
    body = re.sub(r"ld\.param\.v2\.(\w)(\d+)(\s+)\{(%\w+), (%\w+)\}, \[([^\]+]+)(?:\+(\d+))?\];",
                  lambda m: "\n\t".join(f"ld.param.{m[1]}{m[2]}{m[3]}{m[4 + i]}, [{m[6]}+{int(m[7] or 0) + i * int(m[2]) // 8}];" for i in (0, 1)), body)
    fields, names = {}, "|".join(map(re.escape, bases))

    def field(m):
        off = int(m[3] or 0)
        assert fields.setdefault(off, m[1]) == m[1], (off, m[1], fields[off])
        return f"ld.param.{m[1]}{m[2]}[w_{off}]"

    body = re.sub(r"ld\.param\.(\w+)(\s+%\w+, )\[(?:" + names + r")(?:\+(\d+))?\]", field, body)
    body = re.sub(r"mov\.[bu]64\s+(?:" + names + r"), (?:" + names + r");", "", body)
    body = body.replace(decl.group(0), ",\n".join(f".param .{fields[o]} w_{o}" for o in sorted(fields)), 1)
    return ptx[:ptx.index(".visible .entry")] + body, tuple(sorted(fields)), int(decl.group(2))


def _bytes(t: torch.Tensor) -> np.ndarray:
    assert t.storage_offset() == 0
    return torch.empty(0, dtype=torch.uint8).set_(t.untyped_storage()).numpy()


INPUTS = ("d", "k", "dl", "kl", "g", "held", "first", "due", "slots", "rows", "kept", "snaps", "steps")


def emulated(fault=(), turns=None):
    """``K.fold`` with the kernel's own instructions; ``turns``: the blocks take turns by this seed, and what nothing orders is an error."""
    def fold(state, d, k, g, dl, kl, held, first, due, slots, rows, kept, snaps, steps, blocks):
        text, offs, size = _ptx(int(state.shape[4]), int(state.shape[3]), int(d.shape[3]), fault)
        mem, words = {}, []

        def at(name, t):
            if t is None:
                return 0
            mem[name] = _bytes(t)
            return name

        pool = dict(state=state, d=d, k=k, dl=dl, kl=kl, g=g)
        words += [(8, at(n, t)) for n, t in pool.items()]
        words += [(8, 0 if t is None else t.stride(i)) for n, t in pool.items() for i in (0, 1)]
        words += [(8, at(n, t)) for n, t in dict(held=held, first=first, due=due).items()]
        for n, t in dict(slots=slots, rows=rows, kept=kept, snaps=snaps, steps=steps).items():
            words += [(8, at(n, t)), (8, 0 if t is None else t.stride(0)), (8, 0 if t is None else int(t.dtype == torch.int64))]
        n = int(slots.shape[0])
        words += [(4, int(state.shape[0])), (4, n), (4, int(state.shape[2])), (4, int(k.shape[2]))]
        value, o = {}, 0
        for w, x in words:
            value[o] = x
            o += w
        assert o == size, "struct Fold is not what this test packs"
        blocks = min(int(blocks), int(state.shape[0]) * n * int(state.shape[2]) * (int(state.shape[3]) // 32))
        entry = re.search(r"\.entry (\w+)", text).group(1)
        if turns is None:
            More(text.replace("%nctaid.x", str(blocks)), entry).run((blocks, 1), int(state.shape[4]), [value[x] for x in offs], mem)
        else:
            Card(text, entry).launch(blocks, int(state.shape[4]), [value[x] for x in offs], mem, inputs=[i for i in INPUTS if i in mem], seed=turns)
    return fold


def conv_scatter(dst, src, slots, steps):
    """fused_conv_window_scatter_with_mask, which insists on a card."""
    for i, (s, t) in enumerate(zip(slots.tolist(), steps.tolist())):
        if s >= 0 and t >= 0:
            dst[:, s] = src[:, i, t]


@pytest.fixture
def cpu(monkeypatch):
    monkeypatch.setattr(scatter, "fused_conv_window_scatter_with_mask", conv_scatter)
    monkeypatch.setattr(K, "fold", emulated())
    monkeypatch.setattr(K, "load", lambda *a: None)
    monkeypatch.setattr(tc, "_CLOCK", None)
    A.reset_for_tests()
    yield monkeypatch
    A.reset_for_tests()


def bundle(sessions=8, layers=1, heads=6, keys=2, v=128, k=128, ring=16, low=True):
    """The real pool's commit bundle (heads and layers fewer than the model's 48 and 36)."""
    from flliper.srt.configs.mamba_utils import Mamba2CacheParams, Mamba2StateDType, Mamba2StateShape
    from flliper.srt.mem_cache.memory_pool import HybridReqToTokenPool

    shape = Mamba2StateShape.create(tp_world_size=1, intermediate_size=heads * v, n_groups=keys, num_heads=heads, head_dim=v, state_size=k, conv_kernel=4)
    ids = [i for i in range(4 * layers) if i % 4 != 3][:layers]
    pool = HybridReqToTokenPool(size=sessions, mamba_size=3 * sessions + 2, mamba_spec_state_size=sessions, max_context_len=64, device="cpu", enable_memory_saver=False,
                                cache_params=Mamba2CacheParams(shape=shape, layers=ids, dtype=Mamba2StateDType(conv=torch.bfloat16, temporal=torch.float32)), mamba_layer_ids=ids,
                                enable_mamba_extra_buffer=True, speculative_num_draft_tokens=8, enable_linear_replayssm_spec=True, linear_replayssm_cache_len=ring,
                                short_conv_layer_ids=[0, 1], short_conv_state_shape=(16, 3), ngram_context_len=2)
    backend = types.SimpleNamespace(linear_attn_backend=types.SimpleNamespace(req_to_token_pool=pool))
    b = cg.live_bundle(backend, pool.get_speculative_mamba2_params_all_layers())
    assert b.replay and b.ssm.shape == (layers, 3 * sessions + 3, heads, v, k) and b.d.shape == (layers, sessions + 1, heads, ring, v) and b.k.shape[2] == keys and len(b.ple_pairs) == 2
    if not low:
        b.rawv = b.rawk = None
    return b


def fill(b, seed):
    g = torch.Generator().manual_seed(seed)
    draw = lambda t, size: t.copy_((torch.randn(t.shape, generator=g) * size).to(t.dtype))  # noqa: E731
    draw(b.ssm, 0.5), draw(b.d, 0.2), draw(b.k, 0.09), draw(b.conv, 1.0)
    b.g.copy_(-torch.rand(b.g.shape, generator=g) * 0.3)
    for hi, lo in ((b.d, b.rawv), (b.k, b.rawk)):
        if lo is not None:
            lo.copy_((hi.float() * (torch.rand(hi.shape, generator=g) - 0.5) * 2.0 ** -8).to(lo.dtype))
    return g


def off(got, want):
    return float((got.double() - want).abs().max() / want.square().mean().sqrt())


def limit(rows):
    return A.allowed(rows)[1]


# ---- the kernel ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
CASES = {
    "all kinds of rows": dict(slots=[3, 9, -1, 5, 7], rows=[2, 1, 0, 5, 4], held=[8, 3, 0, 0, 1], first=[0, 14, 0, 6, 15], due=[1, 1, 0, 0, 1], snaps=[-1, 11, -1, -1, 12], steps=[-1, 1, 5, -1, 0]),
    "one session": dict(slots=[1], rows=[1], held=[5], first=[13], due=[1], snaps=[4], steps=[4]),
    "no snapshots": dict(slots=[2, 1], rows=[2, 1], held=[16, 1], first=[9, 0], due=[1, 1], snaps=None, steps=None),
}


@needs_nvcc
@pytest.mark.parametrize("low", [True, False])
@pytest.mark.parametrize("name", list(CASES))
def test_every_head_of_every_layer_and_session_is_the_exact_state(name, low):
    c, b = CASES[name], bundle(sessions=5, layers=2, low=low)
    fill(b, 11)
    n = len(c["slots"])
    for r, held, first, due in zip(c["rows"], c["held"], c["first"], c["due"]):
        if r:
            b.write_pos[r], b.cache_base[r], b.is_flush[r] = held, first, due
    ints = lambda x, dt: None if x is None else torch.tensor(x, dtype=dt)  # noqa: E731
    slots, rows, kept = ints(c["slots"], torch.int32), ints(c["rows"], torch.int64), ints(c["held"], torch.int64)
    snaps, steps = ints(c["snaps"], torch.int32), ints(c["steps"], torch.int64)
    before = {f: getattr(b, f).clone() for f in ("ssm", "d", "k", "g", "write_pos", "cache_base", "is_flush")}
    want = {(l, s): b.ssm[l, s].double() for l in range(2) for s in range(b.ssm.shape[1])}
    for l in range(2):
        for i in range(n):
            if c["slots"][i] >= 0 and c["due"][i]:
                want[l, c["slots"][i]] = A.exact(b, l, c["slots"][i], c["rows"][i], c["first"][i], c["held"][i])
            if snaps is not None and c["slots"][i] >= 0 and c["snaps"][i] >= 0 and c["steps"][i] >= 0:
                want[l, c["snaps"][i]] = A.exact(b, l, c["slots"][i], c["rows"][i], c["first"][i], c["steps"][i] + 1)
    results = []
    for blocks in (1, 7, 40):
        b.ssm.copy_(before["ssm"])
        emulated()(b.ssm, b.d, b.k, b.g, b.rawv, b.rawk, b.write_pos, b.cache_base, b.is_flush, slots, rows, kept, snaps, steps, blocks)
        for (l, s), w in want.items():
            assert off(b.ssm[l, s], w) < limit(max(c["held"])), (blocks, l, s, off(b.ssm[l, s], w))
        for f, t in before.items():
            assert f == "ssm" or torch.equal(getattr(b, f), t), f
        results.append(b.ssm.clone())
    touched = {c["slots"][i] for i in range(n) if c["slots"][i] >= 0 and c["due"][i]} | {s for s, t, q in zip(c["snaps"] or [], c["steps"] or [], c["slots"]) if s >= 0 and t >= 0 and q >= 0}
    for s in set(range(b.ssm.shape[1])) - touched:
        assert torch.equal(b.ssm[:, s], before["ssm"][:, s]), f"slot {s} is nobody's in this commit"
    assert all(torch.equal(r, results[0]) for r in results)                                  # which block does an item changes nothing about it


@needs_nvcc
def test_the_model_s_own_head_counts():
    b = bundle(sessions=1, heads=48, keys=16)
    fill(b, 3)
    b.write_pos[1], b.cache_base[1], b.is_flush[1] = 6, 12, 1
    want = A.exact(b, 0, 2, 1, 12, 6)
    emulated()(b.ssm, b.d, b.k, b.g, b.rawv, b.rawk, b.write_pos, b.cache_base, b.is_flush, torch.tensor([2]), torch.tensor([1]), torch.tensor([6]), None, None, 8)
    assert off(b.ssm[0, 2], want) < limit(6)


@needs_nvcc
@pytest.mark.parametrize("turns", [0, 1, 2])
def test_blocks_that_take_turns_never_meet_on_a_word(turns):
    b = bundle(sessions=2, heads=3, keys=1, k=64, v=32)
    fill(b, 5)
    b.write_pos[1:3], b.cache_base[1:3], b.is_flush[1:3] = torch.tensor([4, 2]), torch.tensor([15, 0]), 1
    want = [A.exact(b, 0, s, r, f, n) for s, r, f, n in ((1, 1, 15, 4), (2, 2, 0, 2), (5, 1, 15, 2))]
    want[2] = A.exact(b, 0, 1, 1, 15, 2)
    emulated(turns=turns)(b.ssm, b.d, b.k, b.g, b.rawv, b.rawk, b.write_pos, b.cache_base, b.is_flush, torch.tensor([1, 2]), torch.tensor([1, 2]), torch.tensor([4, 2]), torch.tensor([5, -1]),
                          torch.tensor([1, -1]), 4)
    assert max(off(b.ssm[0, s], w) for s, w in zip((1, 2, 5), want)) < limit(4)


FAULTS = {
    "the keys' low parts left out": ("bf(kh[c * K]) + bf(kl[c * K])", "bf(kh[c * K])"),
    "a ring that does not wrap for the updates": ("const int t = j * WARPS + warp, c = (first + t) & (L - 1);", "const int t = j * WARPS + warp, c = (t) & (L - 1);"),
    "a row that decays by itself too": ("(t < cut ? sum_cut : sum) - ends[j]", "(t < cut ? sum_cut : sum) - ends[j] + gh[(first + t) & (L - 1)]"),
    "the state for the cache a row early": ("static_cast<int>(step) + 1", "static_cast<int>(step)"),
    "another item's updates": ("add(h, key, s_up[half], cut, n);", "add(h, key, s_up[half ^ 1], cut, n);"),
    "a value row that stays behind": ("for (int r = 0; r < VR; ++r) st[r * K] = h[r];", "for (int r = 0; r < VR - 1; ++r) st[r * K] = h[r];"),
}


@needs_nvcc
@interpreted
def test_the_boot_s_verdict_lets_the_kernel_pass_and_every_planted_fault_not(cpu):
    b = bundle()
    for snapshots in (True, False):
        good, said = A.judge(b, {}, snapshots)
        assert good, said
        assert "FP64" in said and "Triton kernel on the same pool" in said
    for seats in (1, 2):                                                                      # a server with one or two seats: the look is taken with what there is
        good, said = A.judge(bundle(sessions=seats), {}, True)
        assert good, said
    for name, fault in FAULTS.items():
        cpu.setattr(K, "fold", emulated(fault))
        good, said = A.judge(b, {}, True)
        assert not good, f"{name}: {said}"
    real = emulated()
    cpu.setattr(K, "fold", lambda state, *a: (real(state, *a), state[0, 0].fill_(7.0)))
    good, said = A.judge(b, {}, True)
    assert not good and "belongs to no session" in said


@interpreted
def test_a_refused_pool_keeps_the_whole_commit_and_says_so_once(cpu, caplog):
    b = bundle()
    cpu.setattr(A, "judge", lambda *a: (False, "planted"))
    with caplog.at_level("INFO"):
        assert A.ready(b, 8, {}, True) is False and A.ready(b, 8, {}, True) is False
    assert "device" in (A.unfit(b, 8) or "device") or "pool is on" in A.unfit(b, 8)           # (no card here: the pool itself says no)
    assert sum("OFF" in r.message for r in caplog.records) == 1
    assert A.unfit(types.SimpleNamespace(replay=False), 1).startswith("the pool keeps a state for every drafted row")
    assert K.unfit(b.ssm.double(), b.d, b.k, b.g, None, None, 1) and K.unfit(b.ssm, b.d, b.k, b.g, b.rawv, None, 1)


def test_what_python_calls_is_what_the_launcher_declares():
    text = CUH.read_text(encoding="utf-8")
    declared = re.search(r"void gdn_state_fold\((.*?)\) \{", text, re.S).group(1)
    names = [re.sub(r"\s+", " ", p).strip().rsplit(" ", 1)[1] for p in re.split(r",\s*(?![^<]*>)", declared)]
    call = re.search(r"\.gdn_state_fold\((.*?)\)$", inspect.getsource(REAL_FOLD).strip(), re.S).group(1)
    passed = [re.sub(r"int\((\w+)\)", r"\1", a.strip()) for a in call.split(",")]
    assert passed == names == list(inspect.signature(REAL_FOLD).parameters)


# ---- a card's streams, as threads ------------------------------------------------------------------------------------------------------------------------------------------------------------------
class Streams(rl.HostSimDriver):
    """The simulated driver with more than one stream: each a thread that runs its work in order; an event is what was recorded LAST when a stream is told to wait for it (cuStreamWaitEvent)."""

    def __init__(self):
        super().__init__()
        self._queues, self._last, self.ran = {1: self._q}, {}, []
        self._cbs2 = (rl._LAUNCH_T(self._launch_on), rl._LAUNCH_T(self._record_on), rl._WAITEV_T(self._wait_on))
        self.ops.graph_launch, self.ops.event_record, self.ops.stream_wait_event = (ctypes.cast(c, rl.vp).value for c in self._cbs2)
        self.table = (self.ops.graph_launch, self.ops.event_record, self.ops.stream_wait_event)

    def stream_of(self, name):
        import queue

        h = len(self._queues) + 1
        q = self._queues[h] = queue.SimpleQueue()

        def loop():
            while True:
                item = q.get()
                if item is None:
                    return
                self._do(item)

        threading.Thread(target=loop, name=name, daemon=True).start()
        return h

    def _do(self, item):
        try:
            if item[0] == "wait":
                assert item[1].wait(60), "an event nobody records"
            elif item[0] == "graph":
                item[2]()
            else:
                item[2].set()
        except BaseException as exc:  # noqa: BLE001
            with self._lock:
                self._failed.append(exc)

    def _put(self, s, item):
        s = int(s or 1)
        if s == 1:
            self._q.put(("graph", 0, lambda: self._do(item)))
        else:
            self._queues[s].put(item)
        return 0

    def _launch_on(self, ex, s):
        fn = self._execs.get(int(ex or 0))
        return 400 if fn is None else self._put(s, ("graph", int(ex), fn))

    def _record_on(self, ev, s):
        self._last[int(ev)] = e = threading.Event()
        return self._put(s, ("record", int(ev), e))

    def _wait_on(self, s, ev, _flags):
        e = self._last.get(int(ev))
        return 0 if e is None else self._put(s, ("wait", e))

    def on(self, stream, fn):
        self._put(stream, ("graph", 0, fn))

    def settle(self, *streams):
        for s in streams or tuple(self._queues):
            e = threading.Event()
            self._put(s, ("record", 0, e))
            assert e.wait(120), f"stream {s} stands"
        f = self.take_failed()
        if f is not None:
            raise f


class Graph:
    """A captured graph: the closure, launched by its number."""

    card: Streams = None

    def __init__(self):
        self._g = self

    def capture(self, fn):
        self.fn = fn
        self.id = Graph.card.register(fn)

    def replay(self):
        self.fn()

    def raw_cuda_graph_exec(self):
        return self.id


class Tape(rr.Recorder):
    """The real recorder; a segment is the list of closures ``work`` got while it was open (on a card: what the capture saw)."""

    def __init__(self, card):
        super().__init__("tail", round_no=0, ring=8, device=torch.device("cpu"))
        self.card, self.part = card, None

    def __enter__(self):
        rr._TLS.rec = self
        self._begin_seg()
        return self

    def __exit__(self, et, ev, tb):
        try:
            if self._g is not None:
                self._end_seg()
            if et is None and self._beside is not None:
                raise rr.RecordUnsupported(f"{self._beside[1]} runs beside the round and nothing waits for it (no join)")
        finally:
            rr._TLS.rec = None
        return False

    def _begin_seg(self):
        self._g, self.part = Graph(), []

    def _end_seg(self, final=False, failed=False):
        g, part, self._g = self._g, self.part, None
        g.capture(lambda: [f() for f in part])
        self._seg += 1
        self.prog.add(rl.Op(rl.OP_GRAPH, a=rr.graph_exec(g), name=f"tail.seg{self._seg}"))
        self.graphs.append(g)

    def work(self, fn):
        self.part.append(fn)


ROUNDS = 6


class Rounds:
    """Decode rounds on the engine: check pass -> acceptance -> commit (the REAL CommitGraph, recorded) -> publish -> draft -> join -> sequence word. The check pass reads every state the round uses
    and holds it against the exact recurrence; it leaves eight rows a session in the ring, of which the acceptance keeps some."""

    def __init__(self, monkeypatch, sessions, seed=1, join=True, live=None, slow=0.0):
        self.card = Graph.card = Streams()
        self.n, self.rng, self.join, self.live = sessions, np.random.default_rng(seed), join, live
        self.b = bundle(sessions=max(sessions, 2), layers=2, heads=3, keys=1, k=64, v=32)
        self.gen = fill(self.b, seed)
        for state, inter in self.b.ple_pairs:
            inter.copy_(torch.randint(1, 100, inter.shape).to(inter.dtype))
        perm = self.rng.permutation(self.b.ssm.shape[1] - 1) + 1
        self.slots, self.rows = torch.tensor(perm[:sessions], dtype=torch.int32), torch.tensor(self.rng.permutation(max(sessions, 2))[:sessions] + 1, dtype=torch.int32)
        self.exact = {int(s): self.b.ssm[:, int(s)].double().clone() for s in self.slots}
        self.last = torch.zeros(sessions, dtype=torch.int64)
        self.worst, self.seen, self.spans, self.round, self.strange, self.seq = 0.0, 0, [], 0, [], torch.zeros(1, dtype=torch.int64)
        self.idle = torch.stack([self.b.ssm[:, s].clone() for s in range(self.b.ssm.shape[1]) if s not in self.exact])
        side = self.card.stream_of("beside")
        monkeypatch.setattr(cg, "private_capture_stream", lambda d: types.SimpleNamespace(cuda_stream=side))
        monkeypatch.setattr(rr, "fresh_event", lambda *a, **k: (object(), self.card.event()[1] + 1000 * 0))
        monkeypatch.setattr(A, "_driver", lambda: self.card.table)
        monkeypatch.setattr(A, "ready", lambda *a: True)
        monkeypatch.setattr(rr, "_REPLAY_STREAMS", {})
        monkeypatch.setattr(rr, "_REPLAY_NAMES", {})
        A._BESIDE.clear()
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        quick, spans = emulated(), self.spans

        def fold(*a):
            t = time.perf_counter()
            time.sleep(slow)
            quick(*a)
            spans.append(("fold", self.round, t, time.perf_counter()))

        monkeypatch.setattr(K, "fold", fold)
        self.graphs = cg.CommitGraph(graph_cls=Graph, require_cuda=False, selftest=lambda *a, **k: True, every=0, warmup=0)
        self.graphs._apart = True
        self.copy = torch._foreach_copy_
        monkeypatch.setattr(torch, "_foreach_copy_", lambda dst, src: rr.active().work(lambda: self.copy(dst, src)) if rr.active() is not None else self.copy(dst, src))
        assert self.graphs.run(self.b, self.slots, self.rows, self.last, None, None)                          # Python's round captures the key (nothing accepted yet: last is 0 -> one row)
        for i in range(sessions):                                                                              # ... and kept the first row of what the ring held
            pass
        self._start_over()

    def _start_over(self):
        self.gen = fill(self.b, 77)
        self.b.write_pos.zero_(), self.b.is_flush.zero_()
        self.exact = {int(s): self.b.ssm[:, int(s)].double().clone() for s in self.slots}
        self.idle = torch.stack([self.b.ssm[:, s].clone() for s in range(self.b.ssm.shape[1]) if s not in self.exact])

    # the parts of a round, run by the streams' threads
    def check_pass(self):
        t = time.perf_counter()
        for s, want in self.exact.items():
            got = self.b.ssm[:, s].clone()
            self.worst, self.seen = max(self.worst, off(got, want)), self.seen + 1
        g = self.gen
        for f, size in (("d", 0.2), ("k", 0.09)):
            x = getattr(self.b, f)
            x.copy_((torch.randn(x.shape, generator=g) * size).to(x.dtype))
        self.b.g.copy_(-torch.rand(self.b.g.shape, generator=g) * 0.3)
        self.b.write_pos.zero_(), self.b.is_flush.zero_()                                                       # the metadata of a check pass states the cursors anew
        self.spans.append(("check", self.round, t, time.perf_counter()))

    def accept(self):
        self.last.copy_(torch.tensor(self.rng.integers(-1, 8, self.n)))
        for i, s in enumerate(self.slots.tolist()):
            r, n = int(self.rows[i]), int(self.last[i]) + 1
            self.exact[s] = torch.stack([A.exact(types.SimpleNamespace(**{**self.b.__dict__, "ssm": self.exact[s][:, None]}), l, 0, r, int(self.b.cache_base[r]), n) for l in range(2)])
            for f in ("d", "k", "g", "rawv", "rawk"):                                                             # what was rejected must leave no trace
                x = getattr(self.b, f)[:, r]
                x[:, :, [(int(self.b.cache_base[r]) + t) % 16 for t in range(n, 16)]] = float("nan")

    def draft(self):
        t = time.perf_counter()
        time.sleep(0.01)
        self.spans.append(("draft", self.round, t, time.perf_counter()))

    def end(self):
        self.round += 1
        if self.live is not None:
            os.environ[A.ENV] = "1" if self.live[min(self.round, len(self.live) - 1)] else "0"
            A.refresh()

    def program(self, war=None):
        with Tape(self.card) as rec:
            rec.work(self.check_pass)
            rec.work(self.accept)
            assert self.graphs.run(self.b, self.slots, self.rows, self.last, None, None)
            rec.work(lambda: None)
            if war is not None:
                rec.engine_ops(rl.Op(rl.OP_RECORD, a=war, name="war_read_done"))
            rec.work(self.draft)
            if self.join:
                rec.join()
            else:
                rec._beside = None                                                                                # the planted fault: nobody waits
            rec.work(self.end)
        self.rec = rec
        p = rec.program()
        p.add(rl.Op(rl.OP_WRITE64, a=int(self.seq.data_ptr()), b=1, flags=rl.F_ROUND_VALUE, name="ring.seq"))
        return p

    def run(self, rounds=ROUNDS, war=None):
        e = rl.Engine(self.card, ring=8, spin_timeout_ns=0)
        try:
            p = self.program(war)
            e.set_program(0, p)
            for r in range(rounds):                                                                               # the host is a whole run ahead of the card, as in a RUN
                res = e.run_command(0, r, timeout_s=120)
                assert res.status == rl.DONE, e.describe_error(res)
            self.card.settle()
        finally:
            e.close()
        return p


@needs_nvcc
@interpreted
@pytest.mark.parametrize("sessions", [1, 5, 8])
def test_every_check_pass_finds_the_states_whole_while_the_fold_runs_beside_the_draft(cpu, sessions):
    r = Rounds(cpu, sessions, seed=sessions, slow=0.03)
    p = r.run()
    names = [op.name for op in p.ops]
    assert names.index("gdn.fold") < names.index("gdn.fold.join") < names.index("ring.seq") == len(names) - 1 and int(r.seq[0]) == ROUNDS
    assert r.round == ROUNDS and r.seen == ROUNDS * sessions and r.worst < 2e-5, r.worst
    r.check_pass()                                                                                                  # and behind the last round
    assert r.worst < 2e-5
    folds, drafts, checks = ({n: (a, z) for k, n, a, z in r.spans if k == kind} for kind in ("fold", "draft", "check"))
    assert all(drafts[n][0] < folds[n][1] for n in range(ROUNDS)), "the draft waited for the fold"                    # it began while the states were still being written
    assert all(checks[n + 1][0] >= folds[n][1] for n in range(ROUNDS - 1)), "a check pass began before the states were written"
    others = torch.stack([r.b.ssm[:, s] for s in range(r.b.ssm.shape[1]) if s not in r.exact])
    assert torch.equal(others, r.idle)                                                                                # nobody's slots
    assert A._BESIDE[0].counts() == (ROUNDS, 0, 0)
    for state, inter in r.b.ple_pairs:                                                                                # the small states went their way on the round's stream
        for i, s in enumerate(r.slots.tolist()):
            if int(r.last[i]) >= 0:
                assert torch.equal(state[:, s], inter[:, i, int(r.last[i])])


@needs_nvcc
@interpreted
@pytest.mark.parametrize("sessions", [1, 5, 8])
def test_counter_proof_without_the_join_a_check_pass_reads_a_state_too_early(cpu, sessions):
    r = Rounds(cpu, sessions, seed=sessions, slow=0.03, join=False)
    with contextlib.suppress(AssertionError):
        r.run()
    assert r.worst > 1e-3, r.worst


@needs_nvcc
@interpreted
def test_on_off_on_between_rounds_changes_nothing_about_the_states(cpu):
    cpu.setenv(A.ENV, "1")
    r = Rounds(cpu, 3, seed=9, live=[True, True, False, False, True, True, True, True])

    def in_front(b, slots, rows, last, snaps, steps):                                                                 # (Triton's interpreter cannot multiply BF16: the exact commit stands in for the old kernel)
        now = {}
        for i, s in enumerate(slots.tolist()):
            now[s] = [A.exact(b, l, s, int(rows[i]), int(b.cache_base[int(rows[i])]), int(last[i]) + 1) for l in range(b.ssm.shape[0])]
        for s, layers in now.items():
            for l, w in enumerate(layers):
                b.ssm[l, s] = w.float()
        for i in range(len(slots)):
            b.cache_base[int(rows[i])] = (int(b.cache_base[int(rows[i])]) + int(last[i]) + 1) % 16
        cg.side_states_body(b, slots, last, snaps, steps)
        r.spans.append(("whole", r.round, 0, 0))

    entry = next(iter(r.graphs._ents.values()))
    slots, rows, last, snaps, steps = entry.statics
    r.card._execs[entry.graph.id] = lambda: in_front(r.b, slots, rows, last, snaps, steps)
    e = rl.Engine(r.card, ring=8, spin_timeout_ns=0)
    try:
        e.set_program(0, r.program())
        for n in range(8):
            assert e.run_command(0, n, timeout_s=120).status == rl.DONE
            r.card.settle()                                                                                           # the word is read when the engine issues the round
    finally:
        e.close()
    assert r.worst < 2e-5 and r.round == 8
    assert [n for k, n, *_ in r.spans if k == "whole"] == [2, 3] and [n for k, n, *_ in r.spans if k == "fold"][-6:] == [0, 1, 4, 5, 6, 7]
    assert A._BESIDE[0].counts() == (6, 2, 0)


@needs_nvcc
@interpreted
def test_a_stranger_behind_the_read_done_event_sees_whole_states_and_behind_the_old_one_not(cpu):
    for behind in (True, False):
        r = Rounds(cpu, 2, seed=4, slow=0.05)
        war = r.card.event()[1]
        p = r.program(war)
        records = [i for i, op in enumerate(p.ops) if op.kind == rl.OP_RECORD and op.a == war]
        joined = next(i for i, op in enumerate(p.ops) if op.name == "gdn.fold.join")
        assert len(records) == 2 and records[0] < joined < records[1] and p.ops[records[1]].name == "war_read_done.behind"
        if not behind:
            del p.ops[records[1]]
        stranger, worst = r.card.stream_of("stranger"), []
        e = rl.Engine(r.card, ring=8, spin_timeout_ns=0)
        try:
            e.set_program(0, p)
            assert e.run_command(0, 0, timeout_s=120).status == rl.DONE
            r.card._wait_on(stranger, war, 0)
            r.card.on(stranger, lambda: worst.extend(off(r.b.ssm[:, s].clone(), w) for s, w in r.exact.items()))
            r.card.settle()
        finally:
            e.close()
        assert (max(worst) < 2e-5) is behind, (behind, worst)


@needs_nvcc
@interpreted
def test_python_s_own_rounds_fold_with_the_same_kernel_or_leave_the_commit_whole(cpu):
    r = Rounds(cpu, 2, seed=6)
    r.check_pass(), r.accept()
    assert r.graphs.run(r.b, r.slots, r.rows, r.last, None, None)
    r.check_pass()
    assert r.worst < 2e-5 and [k for k, *_ in r.spans].count("fold") == 2
    entry, called = next(iter(r.graphs._ents.values())), []
    entry.graph.fn = lambda: called.append("whole")
    cpu.setenv(A.ENV, "0")
    assert r.graphs.run(r.b, r.slots, r.rows, r.last, None, None) and called == ["whole"]
    cpu.setenv(A.ENV, "1")


# ---- what the two parts touch --------------------------------------------------------------------------------------------------------------------------------------------------------------------
@interpreted
def test_the_fold_allocates_nothing_and_the_two_parts_share_no_word_one_of_them_writes(cpu):
    from torch.utils._python_dispatch import TorchDispatchMode

    made = []

    class Watch(TorchDispatchMode):
        def __torch_dispatch__(self, func, types_, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            old = {id(t) for t in torch.utils._pytree.tree_leaves((args, kwargs or {})) if isinstance(t, torch.Tensor)}
            for t in torch.utils._pytree.tree_leaves(out):
                if isinstance(t, torch.Tensor) and id(t) not in old and not any(t.untyped_storage().data_ptr() == x.untyped_storage().data_ptr() for x in torch.utils._pytree.tree_leaves((args, kwargs or {}))
                                                                                  if isinstance(x, torch.Tensor)):
                    made.append(str(func))
            return out

    b = bundle(sessions=2)
    fill(b, 1)
    asked = []
    cpu.setattr(K, "fold", lambda *a: asked.append(a))
    spec = sys.modules["flliper.srt.layers.attention.fla.gdn_replayssm_spec_decode"] if "flliper.srt.layers.attention.fla.gdn_replayssm_spec_decode" in sys.modules else None
    from flliper.srt.layers.attention.fla import gdn_replayssm_spec_decode as spec  # noqa: F811

    order = []
    cpu.setattr(spec, "commit_gdn_replayssm_spec", lambda **kw: order.append(("advance", kw)))
    cpu.setattr(spec, "finish_gdn_replayssm_fold", lambda **kw: order.append(("finish", kw)))
    slots, rows, last, kept = torch.tensor([1, 2]), torch.tensor([1, 2]), torch.tensor([3, 0]), torch.empty(2, dtype=torch.int64)
    with Watch():
        A.fold_body(b, slots, rows, last, None, None, kept, 16)
    assert made == [] and kept.tolist() == [4, 1]
    assert [n for n, _ in order] == ["advance", "finish"] and order[0][1]["num_accepted"] is kept and order[0][1]["fold_every_commit"] is True
    assert order[0][1]["null_block_id"] == 0 and order[1][1]["null_block_id"] == -1
    written = {id(t): n for n, t in (("ssm", b.ssm), ("write_pos", b.write_pos), ("cache_base", b.cache_base), ("is_flush", b.is_flush), ("kept", kept))}
    touched = []
    cpu.setattr(scatter, "fused_conv_window_scatter_with_mask", lambda *a: touched.extend(a))
    cpu.setattr(cg, "_ple_scatter", lambda *a: touched.extend(a))
    A.rest_body(b, slots, last, None, None)
    assert len(touched) == 12 and not any(id(t) in written for t in touched)
    assert not any(t is x for t in asked[0] if isinstance(t, torch.Tensor) for x in (b.conv, *(p[0] for p in b.ple_pairs)))


@interpreted
def test_the_whole_commit_is_still_the_two_parts_together(cpu):
    """commit_body = its first half (the old kernels) and rest_body: nothing got lost on the way."""
    seen = []
    from flliper.srt.layers.attention.fla import gdn_replayssm_spec_decode as spec

    cpu.setattr(spec, "commit_gdn_replayssm_spec", lambda **kw: seen.append("advance"))
    cpu.setattr(spec, "commit_gdn_replayssm_circular", lambda **kw: seen.append("fold and finish"))
    cpu.setattr(scatter, "fused_conv_window_scatter_with_mask", lambda *a: seen.append("conv"))
    cpu.setattr(cg, "_ple_scatter", lambda *a: seen.append("ple"))
    b, x = bundle(sessions=2), torch.tensor([1, 2])
    cg.commit_body(b, x, x, x, x, x)
    assert seen == ["advance", "fold and finish", "conv", "conv", "ple", "ple", "ple", "ple"]


# ---- the recorder, the fences, the engine's operation, the clock --------------------------------------------------------------------------------------------------------------------------------
def test_a_round_that_never_waits_is_refused_and_two_at_once_too():
    Graph.card = Streams()
    args = rl.AsideC()
    args.done = 5
    with pytest.raises(rr.RecordUnsupported, match="nothing waits for it"):
        with Tape(Graph.card) as rec:
            rec.aside(args, "gdn.fold")
    with pytest.raises(rr.RecordUnsupported, match="still runs beside"):
        with Tape(Graph.card) as rec:
            rec.aside(args, "gdn.fold")
            rec.aside(args, "another")
    with Tape(Graph.card) as rec:
        assert rec.join() is False                                                                                     # nothing beside, nothing added
        rec.engine_ops(rl.Op(rl.OP_RECORD, a=7, name="earlier"))
        rec.aside(args, "gdn.fold")
        rec.engine_ops(rl.Op(rl.OP_RECORD, a=8, name="publish_ready"), rl.Op(rl.OP_RECORD, a=9, name="war_read_done"))
        assert rec.join() is True
    ops = [(op.name, op.a) for op in rec.prog.ops if op.kind in (rl.OP_RECORD, rl.OP_WAIT_EVENT)]
    assert ops == [("earlier", 7), ("publish_ready", 8), ("war_read_done", 9), ("gdn.fold.join", 5), ("war_read_done.behind", 9)]
    src = inspect.getsource(rr.Recorder.__exit__)
    assert 'getattr(self, "_beside", None) is not None' in src and "raise RecordUnsupported" in src                                        # the real exit has the same rule (Tape has its own, without a card)


def test_the_engine_s_operation_stops_at_the_first_call_that_fails():
    calls, fail = [], {"at": None}

    def fn(kind):
        def f(*a):
            calls.append((kind, *[int(x or 0) for x in a]))
            return 7 if fail["at"] == len(calls) else 0
        return f

    cbs = rl._LAUNCH_T(fn("launch")), rl._LAUNCH_T(fn("record")), rl._WAITEV_T(fn("wait"))
    a = rl.AsideC()
    a.graph_launch, a.event_record, a.stream_wait = (ctypes.cast(c, rl.vp).value for c in cbs)
    a.go, a.done, a.beside, a.here, a.whole, a.stream = 11, 12, 21, 22, 23, 5
    op = rl.aside_op(a)
    native = rl.NATIVE_FN(op.a)
    assert op.kind == rl.OP_NATIVE and native(op.b, 0, 3, 1) == 0
    assert calls == [("record", 11, 1), ("wait", 5, 11, 0), ("launch", 21, 5), ("record", 12, 5), ("launch", 22, 1)]
    for at in range(1, 6):
        calls.clear()
        fail["at"] = at
        assert native(op.b, 0, 3, 1) == 7 and len(calls) == at
    fail["at"] = None
    for own in (0, 1):                                                                                                  # switched off; or its own stream IS the round's
        calls.clear()
        a.stream = own
        assert native(op.b, 0, 4, 1) == 0 and calls == [("launch", 23, 1), ("record", 12, 1)]
    assert (a.rounds_beside, a.rounds_whole, a.refused) == (1, 2, 5)
    a.beside = 0
    assert native(op.b, 0, 5, 1) != 0


def test_who_fences_the_forward_stream_for_a_state_fences_the_other_stream_too(monkeypatch):
    from flliper.srt import formhp_seats
    from flliper.srt.managers.cache_controller import HiCacheController
    from flliper.srt.managers.scheduler import Scheduler

    beside, forward, spill = (types.SimpleNamespace(cuda_stream=i) for i in (31, 32, 33))
    monkeypatch.setattr(rr, "_REPLAY_STREAMS", {})
    monkeypatch.setattr(rr, "_REPLAY_NAMES", {})
    fences = lambda c: HiCacheController._load_fence_streams(c)  # noqa: E731
    assert fences(types.SimpleNamespace(load_fence_stream=forward)) == (forward,) and rr.beside_streams() == []
    rr.note_replay_stream(forward, "sched")
    rr.note_replay_stream(beside, rr.BESIDE)
    assert rr.beside_streams() == [beside]
    assert fences(types.SimpleNamespace(load_fence_stream=forward)) == (forward, beside) and fences(types.SimpleNamespace(load_fence_stream=(forward, spill))) == (forward, spill, beside)
    assert fences(types.SimpleNamespace(load_fence_stream=None)) == ()

    recorded = []

    class Event:
        def record(self, st=None):
            recorded.append(st)

    monkeypatch.setattr(formhp_seats, "_cuda", lambda: types.SimpleNamespace(Event=Event))
    formhp_seats._stream_fence(types.SimpleNamespace(forward_stream=forward, tree_cache=None))
    assert recorded == [None, forward, beside]

    waited = []
    s = types.SimpleNamespace(_war_barrier_enabled=True, forward_stream=forward, schedule_stream=types.SimpleNamespace(wait_stream=waited.append, wait_event=lambda e: waited.append(("event", e))),
                              model_worker=types.SimpleNamespace(war_fastpath_runner=types.SimpleNamespace(war_fastpath_read_done_event=None)))
    Scheduler._apply_war_barrier(s)
    assert waited == [forward, beside]


def test_the_clock_says_how_long_the_fold_took_and_what_the_round_waited():
    said = []
    clock = tc.TailClock("cpu", stamp_fn=lambda s: None, emit=said.append, draft_fn=lambda s: None)
    a = 1_000_000
    stretch = [0] * tc.SLOTS
    for i, n in enumerate(tc.CHAIN):
        stretch[tc.SLOT[n]] = a + 10_000 * (i + 1)
    accept, chain = stretch[tc.SLOT["accept"]], stretch[tc.SLOT["chain"]]
    inside = [0] * tc.DRAFT_SLOTS
    assert set(tc.BESIDE_SLOT.values()).isdisjoint(tc.DRAFT_SLOT.values()) and max(tc.BESIDE_SLOT.values()) < tc.DRAFT_SLOTS
    assert clock.take(stretch, chain + 5000, a - 900_000, a)
    inside[tc.BESIDE_SLOT["fold_begin"]], inside[tc.BESIDE_SLOT["fold_end"]] = accept - 50_000, accept - 20_000                # an earlier round's: the states were written in front of the draft
    clock.take_draft(inside, stretch)
    assert clock._folds == []
    for begin, end in ((accept + 2_000, chain - 10_000), (accept + 3_000, chain + 7_000)):
        inside[tc.BESIDE_SLOT["fold_begin"]], inside[tc.BESIDE_SLOT["fold_end"]] = begin, end
        clock.take_draft(inside, stretch)
    clock.flush()
    assert re.search(r" folds=2 fold_us=\d+/\d+ fold_from_us=3/3 fold_past_us=7/7", said[0]), said[0]
    assert clock.take(stretch, chain + 5000, a - 900_000, a) and "folds=" not in clock.flush()
    marks = []
    clock = tc.TailClock("cpu", stamp_fn=lambda s: None, emit=said.append, draft_fn=marks.append)
    with mock.patch.object(tc, "_CLOCK", clock):
        tc.beside("fold_begin"), tc.beside("fold_end")
    assert marks == [tc.BESIDE_SLOT["fold_begin"], tc.BESIDE_SLOT["fold_end"]]


def test_the_switch_reaches_the_programs_and_the_registry(monkeypatch, caplog):
    from flliper.srt import formhp_pf2b_switches as sw
    from flliper.srt.environ import envs

    assert A.ENV in sw.NAMES and envs.FLLIPER_FORMHP_GDN_ASIDE.get() == "1" and [A.blocks(n) for n in (1, 2, 3, 5, 8)] == [32, 32, 48, 80, 128]
    monkeypatch.setenv(A.BLOCKS_ENV, "48")
    assert A.blocks(1) == A.blocks(8) == 48
    b = object.__new__(A.Beside)
    b.handle, b.live, b._refs, b._driver, b._go, b._done = 77, True, [], (1, 2, 3), 4, 5
    x, y = b.args(6, 7, 8), b.args(9, 10, 11)
    assert (x.graph_launch, x.event_record, x.stream_wait, x.go, x.done, x.beside, x.here, x.whole, x.stream) == (1, 2, 3, 4, 5, 6, 7, 8, 77) and y.stream == 77
    monkeypatch.setattr(A, "_BESIDE", {0: b})
    with caplog.at_level("INFO"):
        monkeypatch.setenv(A.ENV, "0")
        assert A.refresh() is False and A.refresh() is False and x.stream == y.stream == 0 and b.args(1, 2, 3).stream == 0
        monkeypatch.setenv(A.ENV, "1")
        assert A.refresh() is True and x.stream == y.stream == 77
    x.rounds_beside, y.rounds_beside, y.rounds_whole = 3, 4, 2
    assert b.counts() == (7, 2, 0)
    del y                                                                                                               # a program that is gone is no program
    assert b.counts() == (3, 0, 0) and len(b._alive()) == 1
    assert [r.message.split(" (")[0] for r in caplog.records if A.MARK in r.message] == [f"{A.MARK} SET {A.ENV} -> 0", f"{A.MARK} SET {A.ENV} -> 1"]
    from flliper.srt.formhp_graphclock import FormhpGraphClock

    assert "_aside.refresh()" in inspect.getsource(FormhpGraphClock.run_sample)
    from flliper.srt.speculative.formhp_cxx_tail import CxxTail

    body = inspect.getsource(CxxTail._record_stretch)
    assert body.index("bonus32.copy_(rec_out[3]") < body.index("rec.join()")
