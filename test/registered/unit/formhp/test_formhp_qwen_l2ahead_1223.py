# SPDX-License-Identifier: Apache-2.0
"""qwen-v100-1223 (FORMHP-L2PF, ahead): a layer's weights go into the L2 while the 5090 waits for its partners and while the layer's block computes -- csrc/l2_prefetch.cuh's own PTX (nvcc, sm_120) in the
emulator, srt/formhp_l2pf over the REAL decoder layers (built on the meta device out of the model's own config), the REAL window, the REAL forwards of the two blocks. No card.

  * the kernel: every byte up to the limit asked for once and nothing else, a step at a time, in pieces the instruction takes; it ends when the wait has ended and the lead is over, not at an earlier
    round's stamp; it counts what it asked for; planted faults are found;
  * what is asked for: the hyper-connections in front of the block's way in, the way out in front of what comes behind the block, none of the routed experts, on this card;
  * where: beside the wait right before the window's tail and behind the card's own experts, beside the block between its way in and its core, only in a round whose window joins, once joined, nothing in
    a prompt's pass; a failure switches it off with a line and leaves the round as it was;
  * the live switches reach the words a recorded round reads; the line once a minute says what was asked for;
  * what Python calls is what the C++ launcher declares, in that order.
"""
from __future__ import annotations

import contextlib
import functools
import inspect
import itertools
import logging
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import types
from unittest import mock

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

try:
    import test_formhp_qwen_hc_prompt_1223 as T  # noqa: E402  -- nvcc and the includes
except ImportError:                                                        # a tree without the Qwen's prompt kernels: the same helpers
    import shutil

    class T:  # type: ignore[no-redef]
        class _Stop(Exception):
            pass

        @staticmethod
        def _nvcc():
            return next((c for c in (shutil.which("nvcc"), os.path.join(os.environ.get("CUDA_HOME", ""), "bin", "nvcc"), "/usr/local/cuda/bin/nvcc") if c and os.path.isfile(c)), None)

        @staticmethod
        def _tvm_includes():
            try:
                import tvm_ffi.libinfo as li

                return [li.find_include_path(), li.find_dlpack_include_path()]
            except Exception:  # noqa: BLE001
                return None

    T.needs_nvcc = pytest.mark.skipif(not (T._nvcc() and T._tvm_includes()), reason="needs nvcc (compile only, no device) and tvm_ffi headers")
from flliper.jit_kernel import l2_prefetch as K  # noqa: E402
from flliper.jit_kernel import utils as ju  # noqa: E402
from flliper.srt import formhp_l2pf as P  # noqa: E402
from flliper.test import ptx_emulator as E  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=120, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

needs_nvcc = T.needs_nvcc
CUH = pathlib.Path(ju.__file__).resolve().parent / "csrc/l2_prefetch.cuh"
MODULE = K._module
STEP, PIECE, LANES = 64 << 10, 32 << 10, 4
NOW = 1_000_000


# ---- the kernel's PTX --------------------------------------------------------------------------------------------------------------------------------------------------------------
@functools.lru_cache(None)
def _ptx(fault=()):
    import tvm_ffi.cpp as cpp

    got = {}

    def stop(_name, **kw):
        got.update(kw)
        raise T._Stop

    make = getattr(MODULE, "__wrapped__", MODULE)
    with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {"TVM_FFI_CACHE_DIR": d}), mock.patch.object(cpp, "load_inline", stop), ju.override_jit_cuda_arch(12, 0):
        with contextlib.suppress(T._Stop):
            make()
        text = "\n".join(got["cuda_sources"]) + "\n"
        for old, new in fault:
            assert old in text, old
            text = text.replace(old, new)
        cu = pathlib.Path(d) / "cuda.cu"
        cu.write_text(text, encoding="utf-8")
        inc = ["-I" + str(pathlib.Path(i).resolve()) for i in T._tvm_includes() + list(got.get("extra_include_paths", []))]
        r = subprocess.run([T._nvcc(), "-ptx", str(cu), "-o", str(cu) + ".ptx", "-Xcompiler", "-fPIC", "-arch=sm_120", *got.get("extra_cuda_cflags", []), *inc], capture_output=True, text=True, timeout=600)
        assert r.returncode == 0, r.stderr[-3000:]
        ptx = pathlib.Path(str(cu) + ".ptx").read_text(encoding="utf-8")
    body = next(b for b in re.split(r"(?=\.visible \.entry )", ptx) if b.startswith(".visible .entry") and "l2_ahead_kernel" in b.split("(")[0])
    name = re.search(r"\.b8 (\w+)\[(\d+)\]", body)
    bases = {re.search(r"mov\.b64\s+(%rd\d+), " + name.group(1) + ";", body).group(1)}
    while True:                                                               # nvcc 13.0 reads the structure through copies of its address
        more = {m.group(1) for m in re.finditer(r"mov\.[ub]64\s+(%rd\d+), (%rd\d+);", body) if m.group(2) in bases} - bases
        if not more:
            break
        bases |= more
    assert int(name.group(2)) == 8 * (2 * K.AHEAD_RANGES + 4)
    # the emulator knows single parameters: the structure's words as such
    body = re.sub(r"\[(?:" + "|".join(bases) + r")(?:\+(\d+))?\]", lambda m: f"[w_{int(m.group(1) or 0)}]", body)
    body = re.sub(r"mov\.[ub]64\s+(?:" + "|".join(bases) + r"), (?:" + "|".join([*bases, name.group(1)]) + r");", "", body)
    body = body.replace(name.group(0), "§", 1).replace(".param .align 8 §", ",\n".join(f".param .u64 w_{8 * i}" for i in range(int(name.group(2)) // 8)))
    return ptx[:ptx.index(".visible .entry")] + body


class Asked(E.Kernel):
    """The kernel with its requests written down, a clock that stands at ``NOW``, and a wait that may end after so many looks."""

    def __init__(self, fault=(), blocks=1, clock=NOW):
        text = _ptx(fault).replace("%globaltimer", str(clock)).replace("%nctaid.x", str(blocks))
        super().__init__(text, re.search(r"\.entry (\w+)", text).group(1))
        self.asks, self.order, self.looks, self.ends_after, self.at = [], [], 0, None, {}

    def _bulk(self, op, o, val, address, m, smem, bars):
        assert op == "cp.async.bulk.prefetch.L2.global", op
        a, n = address(o[0]), val(o[1], "u32")
        for t in np.nonzero(m)[0]:
            self.asks.append((int(a[t]), int(n[t])))
            self.order.append(("ask", int(n[t])))

    def _mem(self, addr, nbytes):
        addr = np.atleast_1d(addr)
        if nbytes == 4:                                                       # the last word of a step: every lane looks at its own
            for x in addr:
                assert any(lo <= int(x) and int(x) + 16 <= hi for lo, hi, _b, nm in self._bufs if nm[0] == "r"), hex(int(x))
                self.order.append(("look", int(x)))
            return np.zeros(4, np.uint8), np.zeros(len(addr), np.int64)
        buf, off = super()._mem(addr, nbytes)
        if buf is self._buffers.get("over"):
            self.looks += 1
            if self.ends_after is not None and self.looks > self.ends_after:
                buf.view(np.int64)[0] = NOW - 5
        return buf, off


def _go(sizes, most, blocks=3, put=None, over=0, lead=0, fault=(), ends_after=None):
    """(how often every 16 bytes of each range were asked for, the kernel, its counters) of one launch over ranges of ``sizes`` bytes."""
    k = Asked(fault, blocks)
    k.ends_after = ends_after
    mem = {f"r{i}": np.zeros(n, np.uint8) for i, n in enumerate(sizes)}
    mem.update(ctl=np.array([most, lead], np.int64).view(np.uint8), put=np.array([put or 0], np.int64).view(np.uint8), over=np.array([over], np.int64).view(np.uint8), said=np.zeros(16, np.uint8))
    pad = [0] * (K.AHEAD_RANGES - len(sizes))
    k.run((blocks, 1), 32, [f"r{i}" for i in range(len(sizes))] + pad + list(sizes) + pad + ["ctl", *(("put", "over") if put is not None else (0, 0)), "said"], mem)
    seen, at = [np.zeros(n // 16, np.int32) for n in sizes], {nm: lo for lo, _hi, _b, nm in k._bufs}
    for a, n in k.asks:
        i = next((i for i in range(len(sizes)) if at[f"r{i}"] <= a and a + n <= at[f"r{i}"] + sizes[i]), None)
        assert i is not None, f"{n} bytes at {a:#x} belong to no range"
        assert a % 16 == 0 and n % 16 == 0 and 0 < n <= PIECE, (a, n)
        seen[i][(a - at[f"r{i}"]) // 16:(a - at[f"r{i}"] + n) // 16] += 1
    return seen, k, mem["said"].view(np.int64).tolist()


SIZES = {"one large": (5 * STEP,), "a layer in small": (240, 4096, 100 * 1024, 100 * 1024, 9 * STEP + 48, 480), "twelve": (16, 32, STEP, 48, PIECE, PIECE + 16, 3 * STEP, 16, 16, 2 * STEP + 1024, 64, 4096)}


def _first(sizes, most):
    """What the first ``most`` bytes are, range by range."""
    out, left = [], most
    for n in sizes:
        out.append(np.where(np.arange(n // 16) < left // 16, 1, 0))
        left = max(0, left - n)
    return out


@needs_nvcc
@pytest.mark.parametrize("name", list(SIZES))
@pytest.mark.parametrize("blocks", [1, 3, 16])
def test_every_byte_up_to_the_limit_is_asked_for_once_and_nothing_else(name, blocks):
    sizes = SIZES[name]
    whole = sum(sizes)
    for most in (whole, 1 << 40, whole // 2 // 16 * 16, STEP, 3 * STEP + 16, 16, 0):
        seen, k, said = _go(sizes, most, blocks)
        assert all(np.array_equal(a, b) for a, b in zip(seen, _first(sizes, min(most, whole)))), (name, blocks, most)
        assert said == [min(most, whole), 1]
        # a lane has one step under way: between two looks at a last word there is no more than a step of requests
        run = 0
        for e in k.order:
            run = run + e[1] if e[0] == "ask" else 0
            assert run <= LANES * STEP
        assert sum(e[0] == "look" for e in k.order) == -(-min(most, whole) // STEP)
    assert _go(sizes, whole // 2 + 7, blocks)[2][0] == (whole // 2 + 7) // 16 * 16          # a limit off the 16-byte grid is cut down


@needs_nvcc
def test_it_ends_with_the_wait_and_not_with_an_earlier_rounds():
    sizes, whole = SIZES["a layer in small"], sum(SIZES["a layer in small"])
    at = lambda **kw: _go(sizes, 1 << 40, 2, **kw)[2]  # noqa: E731
    assert at(put=NOW - 100, over=NOW - 90) == [0, 1]                                          # over before it began
    assert at(put=NOW - 100, over=NOW - 90, lead=1000) == [whole, 1]                           # the lead still runs
    assert at(put=NOW - 100, over=NOW - 90, lead=90) == [0, 1] and at(put=NOW - 100, over=NOW - 90, lead=91) == [whole, 1]
    assert at(put=NOW - 100, over=NOW - 5000) == [whole, 1]                                    # the stamp of the round before: this one's wait still runs
    assert at(put=NOW - 100, over=0) == [whole, 1] and at(put=0, over=NOW - 90) == [whole, 1]  # nobody stamps this layer's request: only the bytes end it
    got = at(put=NOW - 100, over=0, ends_after=2)                                              # two steps a block, then the partners have answered
    assert 0 < got[0] < whole and got[0] % 16 == 0


FAULTS = {
    "the limit is not looked at": ("if (most < total) total = most & ~15ull;", "if (most < total) total = total & ~15ull;"),
    "the wait's end is not looked at": ("if (ended >= asked_at && ahead_now() >= ended + more) break;", "if (ended >= asked_at && ahead_now() < more) break;"),
    "an earlier round's stamp ends it": ("if (ended >= asked_at && ahead_now()", "if (ended != 0 && ahead_now()"),
    "the next range begins where the last one did": ("ro -= n;", "ro -= n - 16;"),
    "a piece reaches behind its range": ("if (left < take) take = left;", ""),
    "a step is left out": ("o0 += lanes * kAheadStep", "o0 += (lanes + 1) * kAheadStep"),
    "two lanes ask for the same": ("blockIdx.x * kAheadLanes + threadIdx.x, lanes", "blockIdx.x * kAheadLanes, lanes"),
}


@needs_nvcc
@pytest.mark.parametrize("name", list(FAULTS))
def test_a_planted_fault_is_found(name):
    sizes, whole = SIZES["a layer in small"], sum(SIZES["a layer in small"])

    def right():
        for most in (whole, whole // 2 // 16 * 16):
            seen, _k, said = _go(sizes, most, 3, fault=(FAULTS[name],))
            if said != [most, 1] or not all(np.array_equal(a, b) for a, b in zip(seen, _first(sizes, most))):
                return False
        return _go(sizes, whole, 2, put=NOW - 100, over=NOW - 90, fault=(FAULTS[name],))[2] == [0, 1] and _go(sizes, whole, 2, put=NOW - 100, over=NOW - 5000, fault=(FAULTS[name],))[2] == [whole, 1]

    try:
        ok = right()
    except AssertionError:
        ok = False
    assert not ok


# ---- what is asked for: the model's own layers --------------------------------------------------------------------------------------------------------------------------------------
class _One:
    """One rank, in every group."""

    def __getattr__(self, n):
        if n.endswith("_size") or n in ("size", "world_size"):
            return 1
        if n.endswith("_rank") or n == "rank":
            return 0
        raise AttributeError(n)


@functools.lru_cache(None)
def _layers():
    """The model's two kinds of decoder layer, built by their own classes on the meta device out of the model's own sizes: [GDN, GDN, attention, GDN]."""
    import dataclasses

    import flliper.srt.distributed.parallel_state as ps
    from flliper.srt.models import qwen3_5 as q35
    from flliper.srt.models import qwen4_exp as q4
    from flliper.srt.server_args import ServerArgs

    cfg = q4.Qwen4ExpTextConfig(hidden_size=2560, num_hidden_layers=4, num_attention_heads=24, num_key_value_heads=2, head_dim=256, linear_num_key_heads=16, linear_num_value_heads=48,
                                linear_key_head_dim=128, linear_value_head_dim=128, shared_expert_intermediate_size=640, moe_intermediate_size=640, num_experts=512, num_experts_per_tok=10,
                                layer_types=["linear_attention", "linear_attention", "full_attention", "linear_attention"], vocab_size=1024,
                                indexer_budget=2048, indexer_compress_ratio=4, indexer_head_dim=128, indexer_kv_heads=1, indexer_n_heads=4,
                                rope_parameters={'mrope_interleaved': True, 'mrope_section': [11, 11, 10], 'partial_rotary_factor': 0.25, 'rope_theta': 10000000, 'rope_type': 'default'})

    class Args:
        def __getattr__(self, n):
            f = ServerArgs.__dataclass_fields__.get(n)
            if f is None:
                raise AttributeError(n)
            return f.default if f.default is not dataclasses.MISSING else f.default_factory() if f.default_factory is not dataclasses.MISSING else None

    one, args, dt = _One(), Args(), torch.get_default_dtype()
    with contextlib.ExitStack() as st:
        for m in list(sys.modules.values()):
            if m is None or not getattr(m, "__name__", "").startswith("flliper"):
                continue
            for n, v in list(vars(m).items()):
                if n == "get_server_args":
                    st.enter_context(mock.patch.object(m, n, lambda: args))
                elif callable(v) and getattr(v, "__module__", "") == ps.__name__ and n.startswith("get_"):
                    st.enter_context(mock.patch.object(m, n, (lambda *a, **k: 1) if n.endswith("_size") else (lambda *a, **k: 0) if n.endswith("_rank") else (lambda *a, **k: one)))
        st.enter_context(mock.patch.object(q35, "LayerCommunicator", lambda *a, **k: None))
        st.enter_context(mock.patch.object(torch.cuda, "current_device", lambda: torch.device("meta")))
        st.callback(torch.set_default_dtype, dt)
        torch.set_default_dtype(torch.bfloat16)
        st.enter_context(torch.device("meta"))
        return tuple((q4.Qwen4ExpAttentionDecoderLayer if t == "full_attention" else q4.Qwen4ExpLinearDecoderLayer)(cfg, i, None, f"model.layers.{i}") for i, t in enumerate(cfg.layer_types))


def test_the_models_layers_in_the_order_they_read():
    gdn, _g, att, _h = _layers()
    assert gdn.L2PF_MID is True and att.L2PF_MID is True                                        # the two whose forwards call mid (the tests of the real forwards below)
    first, behind = P.reading_order(P._decoder_layer_tensors(gdn))
    hc = ["hc_norm.weight", "block_inject_weight.weight", "input_mix_weight_down.weight", "input_mix_weight_up.weight"]
    tail = [f"mlp_hyper_connection.{n}" for n in hc] + ["mlp.gate.weight", "mlp.shared_expert_gate.weight", "mlp.shared_expert.gate_up_proj.weight", "mlp.shared_expert.down_proj.weight"]
    assert [n for n, _t in first] == [f"attn_hyper_connection.{n}" for n in hc] + ["linear_attn.in_proj_qkvz.weight", "linear_attn.in_proj_ba.weight"]
    assert [n for n, _t in behind] == ["linear_attn.out_proj.weight"] + tail
    first, behind = P.reading_order(P._decoder_layer_tensors(att))
    assert [n for n, _t in first][:6] == [f"attn_hyper_connection.{n}" for n in hc] + ["qkv_proj.weight", "indexer.index_qk_proj.weight"] and all("indexer" in n for n, _t in first[6:])
    assert [n for n, _t in behind] == ["o_proj.weight"] + tail
    size = lambda ts: sum(t.numel() * t.element_size() for _n, t in ts) / 2**20  # noqa: E731
    assert 91 < size(P.reading_order(P._decoder_layer_tensors(gdn))[0]) < 95 and 53 < size(behind) < 56
    assert not any("experts" in n for ts in (first, behind) for n, _t in ts)
    # a layer of another model, without names of these kinds: as it is registered, beside the wait
    other = [("mixer.a.weight", torch.empty(4)), ("mixer.b.weight", torch.empty(4))]
    assert P.reading_order(other) == (other, [])


def test_a_model_with_other_names_keeps_its_order_and_its_smallest_size(world, monkeypatch):
    """The 95B: nothing in it calls mid, so everything stands beside the wait as it is registered, names that sound like Qwen's or not -- without the many small ones, which would fill the few places."""
    small, big = [(f"blocks.3.conn.{i}", torch.empty(64)) for i in range(20)], [("blocks.3.mixer.o_proj", torch.empty(1 << 18)), ("blocks.3.mixer.q_proj", torch.empty(1 << 17))]
    la = types.SimpleNamespace(layer_id=1, mlp=types.SimpleNamespace(experts=object()))
    monkeypatch.setattr(P, "_decoder_layer_tensors", lambda x: small + big)
    assert P.install(types.SimpleNamespace(layers=[la, la], start_layer=0), [1, 1]) == 2
    P.before_tail(2, 0, world.h)
    assert P._S.prepared and not P._S.broken, P._S.why
    assert P._S.wait[1].tolist() == P.plan_ranges(big, 96 << 20, 256 << 10) or [n for _a, n in P._S.wait[1].tolist()] == [n for _a, n in P.plan_ranges(big, 96 << 20, 256 << 10)]
    assert len(P._S.wait[1]) == 2 and not P._S.mid and P._S.lead_us == 0.0


# ---- where: the forks of a round -------------------------------------------------------------------------------------------------------------------------------------------------------
CPU = torch.device("cpu")


class _Stream:
    def __init__(self, log, name):
        self.log, self.name = log, name

    def wait_stream(self, other):
        self.log.append(("wait", self.name, other.name))


@pytest.fixture
def world(monkeypatch):
    """formhp_l2pf with the card's parts played: the streams, the kernel (it writes down what it is called with), the clock of the card."""
    for k in ("FLLIPER_FORMHP_L2PF", "FLLIPER_FORMHP_L2PF_MIB", "FLLIPER_FORMHP_L2PF_MID_MIB", "FLLIPER_FORMHP_L2PF_LEAD_US", "FLLIPER_FORMHP_L2PF_AT_TAIL"):
        monkeypatch.delenv(k, raising=False)
    P.reset_for_tests()
    w = types.SimpleNamespace(log=[], fail=None, capturing=False)
    w.main, w.side = _Stream(w.log, "main"), _Stream(w.log, "side")

    class Kernel:
        AHEAD_RANGES = K.AHEAD_RANGES
        load = staticmethod(lambda: None)

        @staticmethod
        def ahead(ranges, ctl, said, put=0, over=0, blocks=16):
            assert ranges.device == CPU and ranges.dtype == torch.int64 and ranges.dim() == 2 and 1 <= ranges.shape[0] <= K.AHEAD_RANGES and ctl.numel() == 2 and said.numel() == 2
            if w.fail is not None and w.fail(len([e for e in w.log if e[0] == "ask"])):
                raise RuntimeError("no launch")
            most = min(int(ctl[0]), int(ranges[:, 1].sum()))
            if put and w.over(put, over):
                most = 0
            said += torch.tensor([most, 1])
            w.log.append(("ask", int(ranges[0, 0]), most, put, over))

        touch = staticmethod(lambda *a: None)

    w.over = lambda put, over: torch.frombuffer((__import__("ctypes").c_int64 * 1).from_address(over), dtype=torch.int64)[0] >= torch.frombuffer((__import__("ctypes").c_int64 * 1).from_address(put), dtype=torch.int64)[0]

    @contextlib.contextmanager
    def on(stream):
        yield

    monkeypatch.setattr(P, "_kernel", lambda: Kernel)
    monkeypatch.setattr(P, "_cur", lambda d: w.main)
    monkeypatch.setattr(P, "_make_stream", lambda d: w.side)
    monkeypatch.setattr(P, "_stream_ctx", on)
    monkeypatch.setattr(P, "_l2_bytes", lambda d: 96 << 20)
    monkeypatch.setattr(P, "_capturing", lambda: w.capturing)
    monkeypatch.setattr(P, "_times", lambda k, st, d: "played")
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
    w.h = types.SimpleNamespace(is_cuda=True, device=CPU, shape=(8, 2560))
    yield w
    P.reset_for_tests()


class _Sized:
    """A weight's address and size, for ranges (nothing is allocated for 150 MiB a layer)."""

    def __init__(self, at, like):
        self.at, self.like, self.device = at, like, CPU

    is_contiguous = lambda self: True
    data_ptr = lambda self: self.at
    numel = lambda self: self.like.numel()
    element_size = lambda self: self.like.element_size()


def _armed(w, monkeypatch):
    """The model's four layers registered and the first eager window past; the log is empty again."""
    at = itertools.count(1 << 40, 1 << 30)
    real = {id(la): [(n, _Sized(next(at), t)) for n, t in P._decoder_layer_tensors(la)] for la in _layers()}
    monkeypatch.setattr(P, "_decoder_layer_tensors", lambda la: real[id(la)])
    assert P.install(types.SimpleNamespace(layers=list(_layers()), start_layer=0), [0, 1, 2, 3]) == 4
    P.before_tail(4, 0, w.h)
    P.after_window(4, 3, w.h)
    assert P._S.prepared and not P._S.broken, P._S.why
    w.log.clear()
    return real


def _owner(la):
    return getattr(la, "linear_attn", la)


def _round(w, h=None):
    h = h or w.h
    for o, la in enumerate(_layers()):
        P.mid(_owner(la), h)
        w.log.append(("experts", o))
        P.before_tail(4, o, h)
        w.log.append(("tail", o))
        P.after_window(4, o, h)


def test_a_rounds_forks_and_its_one_join(world, monkeypatch, caplog):
    with caplog.at_level(logging.INFO, logger=P.logger.name):
        real = _armed(world, monkeypatch)
        _round(world)
    first = {o: P.reading_order(real[id(la)])[0][0][1].at for o, la in enumerate(_layers())}
    out = {o: P.reading_order(real[id(la)])[1][0][1].at for o, la in enumerate(_layers())}
    there = {part[0][1].at: sum(t.numel() * t.element_size() // 16 * 16 for _n, t in part) for la in _layers() for part in P.reading_order(real[id(la)])}
    most = {**dict.fromkeys(first.values(), 64 << 20), **dict.fromkeys(out.values(), 32 << 20)}  # beside the wait two thirds of the 5090's L2 (the layers begin with a hyper-connection read), beside the block one
    fork = lambda at: [("wait", "side", "main"), ("ask", at, min(most[at], there[at]), 0, 0)]  # noqa: E731
    want = [("experts", 0), *fork(first[1]), ("tail", 0)]                                       # nothing beside layer 0's block: no wait in front of it asked for that layer
    for o in (1, 2):
        want += [*fork(out[o]), ("experts", o), *fork(first[o + 1]), ("tail", o)]
    want += [*fork(out[3]), ("experts", 3), ("tail", 3), ("wait", "main", "side")]              # the last layer has nobody behind it; the round joins once
    assert world.log == want
    assert "armed on cpu: 4 layers in the order they read" in caplog.text and "SET beside the wait at the most 64 MiB (on for 20 us behind it), beside the block 32 MiB" in caplog.text
    assert P._S.said[:, :, 1].tolist() == [[0, 0], [2, 1], [1, 1], [1, 1]]                      # (layer 1's first one is the round that armed it)


def test_the_words_of_the_wait_are_the_windows_own():
    from flliper.srt import formhp_graphclock as gc

    be = types.SimpleNamespace(xchg_ep=types.SimpleNamespace(trace=4096))
    assert P.wait_words(be, 5) == (4096 + 8 * (5 * gc.TRACE_STRIDE + gc.STORE_ENTER), 4096 + 8 * (5 * gc.TRACE_STRIDE + gc.WAIT_OK))
    assert P.wait_words(types.SimpleNamespace(xchg_ep=types.SimpleNamespace(trace=None)), 5) == (0, 0) == P.wait_words(object(), 5)


def test_what_belongs_to_no_decode_round_gets_no_fork_beside_a_block(world, monkeypatch):
    _armed(world, monkeypatch)
    gdn, other = _owner(_layers()[1]), _owner(_layers()[3])
    asks = lambda: sum(e[0] == "ask" for e in world.log)  # noqa: E731
    P.mid(gdn, world.h)                                                                         # a prompt's pass: no window asked for this layer
    assert asks() == 0
    P.before_tail(4, 0, world.h)
    P.mid(other, world.h)                                                                       # another layer than the one just asked for
    P.mid(gdn, types.SimpleNamespace(is_cuda=True, device=CPU, shape=(96, 2560)))               # wider than a decode window
    world.capturing = True
    P.mid(gdn, world.h)                                                                         # a capture that began behind the fork: it would never be joined there
    world.capturing = False
    assert asks() == 1
    P.mid(gdn, world.h)
    assert asks() == 2
    P.mid(types.SimpleNamespace(), world.h)                                                     # a model without ordinals (another server, the draft)
    P.after_window(4, 3, world.h)
    P.mid(gdn, world.h)                                                                         # behind the join
    assert asks() == 2 and world.log[-1] == ("wait", "main", "side")


def test_an_aborted_round_leaves_nothing_behind(world, monkeypatch):
    _armed(world, monkeypatch)
    P.before_tail(4, 0, world.h)
    P.before_tail(4, 1, world.h)                                                                # ... and the round dies here
    world.log.clear()
    _round(world)
    assert [e for e in world.log if e[0] == "wait" and e[1] == "main"] == [("wait", "main", "side")] and sum(e[0] == "ask" for e in world.log) == 6


@pytest.mark.parametrize("at", [1, 2])
def test_a_launch_that_fails_switches_it_off_and_the_round_still_joins(world, monkeypatch, caplog, at):
    _armed(world, monkeypatch)
    world.fail = lambda n: n == at
    with caplog.at_level(logging.ERROR, logger=P.logger.name):
        _round(world)
    assert P._S.broken and caplog.text.count("OFF beside the") == 1 and world.log[-1] == ("wait", "main", "side") and not P._S.open
    world.log.clear()
    world.fail = None
    _round(world)
    assert [e[0] for e in world.log] == ["experts", "tail"] * 4                                 # the old round, nothing else


def test_a_kernel_that_fails_its_self_test_never_serves(world, monkeypatch, caplog):
    monkeypatch.setattr(world, "over", lambda put, over: False)                                 # a kernel that does not see that the wait is over
    P.install(types.SimpleNamespace(layers=list(_layers()), start_layer=0), [0, 1, 2, 3])
    monkeypatch.setattr(P, "_decoder_layer_tensors", lambda la: [("in_proj.weight", torch.empty(1024))])
    with caplog.at_level(logging.WARNING, logger=P.logger.name):
        P.before_tail(4, 0, world.h)
    assert P._S.broken and "self-test, a wait that is over" in caplog.text
    world.log.clear()
    _round(world)
    assert [e[0] for e in world.log] == ["experts", "tail"] * 4


def test_the_switches_of_the_boot(world, monkeypatch):
    _armed(world, monkeypatch)
    monkeypatch.setenv("FLLIPER_FORMHP_L2PF", "0")
    _round(world)
    assert [e[0] for e in world.log] == ["experts", "tail"] * 4
    from flliper.srt.environ import envs

    monkeypatch.delenv("FLLIPER_FORMHP_L2PF")
    assert envs.FLLIPER_FORMHP_L2PF.get() is True and envs.FLLIPER_FORMHP_L2PF_AT_TAIL.get() is True and P.at_tail()
    monkeypatch.setenv("FLLIPER_FORMHP_L2PF_AT_TAIL", "0")
    assert not P.at_tail()


# ---- the live switches, and the line ---------------------------------------------------------------------------------------------------------------------------------------------------
def test_the_live_switches_reach_the_words_a_recorded_round_reads(world, monkeypatch, caplog):
    from flliper.srt import formhp_pf2b_switches as sw

    _armed(world, monkeypatch)
    words = P._S.ctl
    assert words.tolist() == [64 << 20, 20_000, 32 << 20, 0]
    names = ("FLLIPER_FORMHP_L2PF_MIB", "FLLIPER_FORMHP_L2PF_MID_MIB", "FLLIPER_FORMHP_L2PF_LEAD_US")
    assert set(names) <= set(sw.NAMES)
    with caplog.at_level(logging.INFO, logger=P.logger.name):
        for values, want in ((("32", "0", "-1"), [32, 20_000, 32]), (("96", "64", "5"), [96, 5_000, 64]), (("500", "-1", "0"), [96, 0, 0])):
            for n, v in zip(names, values):
                monkeypatch.setenv(n, v)
            before = caplog.text.count(" SET ")
            P.note_round([10.0, None, 30.0, 20.0])
            P.note_round([10.0, 20.0, 30.0, 20.0])
            assert P._S.ctl is words and words.tolist() == [want[0] << 20, want[1], want[2] << 20, 0] and caplog.text.count(" SET ") == before + 1
    world.log.clear()
    _round(world)
    asked = [e[2] >> 20 for e in world.log if e[0] == "ask"]
    assert asked == [93, 0, 80, 0, 93, 0]                                                       # 96 MiB are more than a layer has beside a wait; none beside a block


def test_the_line_once_a_minute_says_what_was_asked_for(world, monkeypatch, caplog):
    _armed(world, monkeypatch)
    P._S.said_t = -1e18
    with caplog.at_level(logging.INFO, logger=P.logger.name):
        for _ in range(3):
            _round(world)
        P.note_round([10.0, 20.0, 30.0, 40.0])                                                  # the counters set out
        P.note_round([10.0, 20.0, 30.0, 40.0])                                                  # ... and are read
        P.note_round([10.0, 20.0, 30.0, 40.0])                                                  # the next minute has not come
    lines = [r.message for r in caplog.records if " ROUND " in r.message]
    assert len(lines) == 1 and "p10=10.0 med=30.0 p90=40.0 (1 sampled rounds)" in lines[0] and "beside the wait 64.0 of 64.0 MiB, beside the block 32.0 of 32.0 MiB, 19 launches" in lines[0]
    monkeypatch.setattr(P, "_say", lambda st: (_ for _ in ()).throw(ValueError("x")))
    P.note_round([1.0])
    P.note_round([1.0])
    assert caplog.text.count("note_round failed") == 1


def test_the_graph_clock_hands_its_sampled_waits_on(monkeypatch):
    from flliper.srt import formhp_graphclock as gc

    src = inspect.getsource(gc.FormhpGraphClock._ingest)
    assert "_l2pf.note_round(peer_waits_us(self._h_x, self.layers))" in src
    x = torch.zeros((2, gc.TRACE_STRIDE), dtype=torch.int64)
    x[0, gc.WAIT_ENTER], x[0, gc.WAIT_OK] = 1_000, 26_000
    assert gc.peer_waits_us(x, 2) == [25.0, None]


# ---- the REAL window, the REAL blocks -----------------------------------------------------------------------------------------------------------------------------------------------------
def test_the_real_window_asks_between_the_cards_own_experts_and_the_wait(tmp_path, monkeypatch):
    import formhp_wp11_kit as kit
    import test_formhp_graph_window_v1025 as V

    made = V.cw.World(tmp_path)
    try:
        graph, be = V.attach(made)
        log, real = [], V.gw._l2pf.before_tail
        assert inspect.signature(real).parameters.keys() >= {"n_layers", "layer", "h", "words"}
        monkeypatch.setattr(V.gw._l2pf, "before_tail", lambda n, layer, h, words=(0, 0): log.append(("ask", n, layer, words)))
        monkeypatch.setattr(V.gw._l2pf, "after_window", lambda n, layer, h: log.append(("end", layer)))
        monkeypatch.setattr(V.gw._l2pf, "wait_words", lambda b, layer: ("words of", b is be, layer))
        experts, collect = made.host.host_experts, be.collect_peers
        made.host.host_experts = lambda *a, **k: (log.append(("experts", a[0])), experts(*a, **k))[1]
        be.collect_peers = lambda layer, total: (log.append(("tail", layer)), collect(layer, total))[1]
        V.run_round(made, graph, 3, 0)
    finally:
        made.world.stop.set()
        for t in made.world.threads:
            t.join(10.0)
        made.world.host.close()
    want = []
    for layer in range(kit.L):
        want += [("experts", layer), ("ask", kit.L, layer, ("words of", True, layer)), ("tail", layer), ("end", layer)]
    assert log == want
    src = inspect.getsource(V.gw.FormhpGraphWindow._run_window)
    assert src.index("_l2pf.before_tail(L, layer, h, _l2pf.wait_words(be, layer))") < src.index("be.window_tail(layer, total, door_slots.contiguous(), out)")
    assert src.count("_l2pf.before_tail(") == 2


def test_the_real_gdn_asks_between_its_projections_and_its_core(monkeypatch):
    from flliper.srt.models import qwen3_5 as qm

    me = object.__new__(qm.Qwen3_5GatedDeltaNet)
    torch.nn.Module.__init__(me)
    me.num_v_heads, me.num_k_heads, me.local_num_v_heads, me.local_num_k_heads, me.head_k_dim, me.head_v_dim = 4, 4, 4, 4, 8, 8
    log, x = [], torch.zeros(5, 32)
    me._forward_input_proj = lambda h: (log.append("way in"), (torch.zeros(5, 4 * 8 * 4), torch.zeros(5, 8)))[1]
    me.fix_query_key_value_ordering = lambda q, ba: (*(torch.zeros(5, 4, 8) for _ in range(4)), torch.zeros(5, 4), torch.zeros(5, 4))
    me.attn = lambda fb, **kw: (log.append("core"), torch.zeros(5, 4, 8))[1]
    me.norm = lambda y, z: y
    me.out_proj = lambda y: (log.append("way out"), (torch.zeros(5, 32), None))[1]
    monkeypatch.setattr(qm._l2pf, "mid", lambda owner, h: log.append(("ask", owner is me, h is x)))
    fb = types.SimpleNamespace(forward_mode=types.SimpleNamespace(is_extend_without_speculative=lambda: False, is_target_verify=lambda: True))
    me.forward(x, fb)
    assert log == ["way in", ("ask", True, True), "core", "way out"]


def test_the_real_attention_layer_asks_between_its_projections_and_the_attention(monkeypatch):
    from flliper.srt.models import qwen4_exp as qm

    me = object.__new__(qm.Qwen4ExpAttentionDecoderLayer)
    torch.nn.Module.__init__(me)
    log, x = [], torch.zeros(5, 32)
    me.is_qsa, me.alt_stream, me.is_nextn = False, None, False
    me._prepare_qkv_gate = lambda **kw: (log.append("way in"), (torch.zeros(5, 8), torch.zeros(5, 8), torch.zeros(5, 8), None))[1]
    me.attn = lambda q, k, v, fb, **kw: (log.append("attention"), torch.zeros(5, 8))[1]
    me.o_proj = lambda y: (log.append("way out"), (torch.zeros(5, 32), None))[1]
    monkeypatch.setattr(qm._l2pf, "mid", lambda owner, h: log.append(("ask", owner is me, h is x)))
    fb = types.SimpleNamespace(forward_mode=types.SimpleNamespace(is_extend_without_speculative=lambda: False, is_target_verify=lambda: True))
    args = {"positions": torch.arange(5), "hidden_states": x, "forward_batch": fb}
    params = inspect.signature(qm.Qwen4ExpAttentionDecoderLayer.self_attention).parameters
    me.self_attention(**{k: v for k, v in args.items() if k in params})
    assert log == ["way in", ("ask", True, True), "attention", "way out"]


# ---- the boot's own look at the card ------------------------------------------------------------------------------------------------------------------------------------------------------
def test_the_boot_times_the_blocks_what_stays_and_a_real_wait(world, monkeypatch):
    """_times with the card played: a fill of 1.6 TB/s that eight blocks do not reach, an L2 that keeps 60 MiB, a wait that ends."""
    monkeypatch.undo()
    P.reset_for_tests()
    st, log = P._S, []
    st.stream, st.lead_us, st.l2 = _Stream(log, "side"), 20.0, 96 << 20
    st.wait = {o: torch.tensor([[1 << 36 | o << 30, 80 << 20], [1 << 35 | o << 30, 480]]) for o in range(6)}
    clock, kept = [0.0], []
    rate = lambda blocks: 1.6e6 if blocks >= 16 else 1.0e6  # noqa: E731  -- bytes a us

    class Kernel:
        @staticmethod
        def ahead(ranges, ctl, said, put=0, over=0, blocks=16):
            n = int(ranges[0, 1])
            if put:
                log.append(("beside", n, blocks, int(ctl[1])))
                said += torch.tensor([min(n, int((Kernel.ns / 1000 + int(ctl[1]) / 1000) * rate(blocks))), 1])
                return
            clock[0] += n / rate(blocks)
            kept[:] = [int(ranges[0, 0]), min(n, 60 << 20)]

        @staticmethod
        def touch(address, nbytes, out, blocks):
            here = min(kept[1], nbytes) if kept and kept[0] == address else 0
            clock[0] += (nbytes - here) / 1.6e6 + here / 4e6
            kept.clear()

        @staticmethod
        def wait(words, ns):
            assert words.tolist() == [1, 0]
            log.append(("wait of", ns))

    waits = iter(w * 1000 for w in P.WAIT_US for _ in range(6))
    real = P._beside_a_wait

    def beside(k, st_, device, card, at, nbytes, ns):
        Kernel.ns = ns
        return real(k, st_, device, card, at, nbytes, ns)

    @contextlib.contextmanager
    def on(stream):
        yield

    def timer(fn, card, reps, warmup):
        t = clock[0]
        for _ in range(reps):
            fn()
        return (clock[0] - t) / reps

    monkeypatch.setattr(P, "_beside_a_wait", beside)
    monkeypatch.setattr(P, "_cur", lambda d: _Stream(log, "main"))
    monkeypatch.setattr(P, "_stream_ctx", on)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda d: types.SimpleNamespace(multi_processor_count=170))
    said = P._times(Kernel, st, CPU, card=types.SimpleNamespace(hold=lambda n: log.append(("hold",))), timer=timer)
    print(said)
    assert st.blocks == 16 and "64 MiB asked for in 8 blocks 67.1 us, 16 blocks 41.9 us, 32 blocks 41.9 us -> 16 blocks" in said
    assert "32 MiB 8.4 us (from memory 21.0)" in said and "80 MiB 28.8 us (from memory 52.4)" in said
    assert "beside a wait and 20 us behind it, of 80 MiB: 5 us 38 MiB, 25 us 69 MiB, 50 us 80 MiB" in said
    assert [e[1] for e in log if e[0] == "wait of"] == list(waits) and log[0] == ("hold",) and all(e[3] == 20_000 for e in log if e[0] == "beside")
    P.reset_for_tests()


def test_figures_that_cannot_be_had_leave_the_default(world, monkeypatch, caplog):
    """No large weights to find cold: said, and the default serves."""
    monkeypatch.undo()
    st = P._State()
    st.wait = {0: torch.tensor([[4096, 1 << 20]])}
    assert "not timed (too few large weights" in P._times(object(), st, CPU, card=object(), timer=lambda *a, **k: 1.0) and st.blocks == 16


# ---- the launcher --------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_the_calls_are_the_launchers(monkeypatch):
    src = CUH.read_text(encoding="utf-8")
    sig = lambda n: [p.strip().split()[-1] for p in re.search(r"inline void " + n + r"\(([^)]*)\)", src).group(1).split(",")]  # noqa: E731
    got = []
    mod = types.SimpleNamespace(ahead=lambda *a: got.append(("l2_ahead", a)), touch=lambda *a: got.append(("l2_touch", a)), wait=lambda *a: got.append(("l2_wait", a)))
    monkeypatch.setattr(K, "_module", lambda: mod)
    K.ahead("ranges", "ctl", "said", put=1, over=2, blocks=3)
    K.touch(1, 2, "out", 3)
    K.wait("words", 9)
    assert dict(zip(sig("l2_ahead"), got[0][1])) == {"ranges": "ranges", "ctl": "ctl", "put": 1, "over": 2, "said": "said", "blocks": 3} and len(sig("l2_ahead")) == len(got[0][1])
    assert dict(zip(sig("l2_touch"), got[1][1])) == {"address": 1, "bytes": 2, "out": "out", "blocks": 3}
    assert dict(zip(sig("l2_wait"), got[2][1])) == {"words": "words", "ns": 9}
    assert f"kAheadRanges = {K.AHEAD_RANGES};" in src and '("ahead", "l2_ahead"), ("touch", "l2_touch"), ("wait", "l2_wait")' in inspect.getsource(getattr(MODULE, "__wrapped__", MODULE))


@needs_nvcc
def test_it_holds_no_shared_memory_and_no_stack():
    """A block of it lies beside any other kernel's on an SM; below sm_90 (a card that never runs it) the file still compiles."""
    import tvm_ffi.cpp as cpp

    for arch in ((12, 0), (8, 6)):
        got = {}

        def stop(_name, _got=got, **kw):
            _got.update(kw)
            raise T._Stop

        make = getattr(MODULE, "__wrapped__", MODULE)
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {"TVM_FFI_CACHE_DIR": d}), mock.patch.object(cpp, "load_inline", stop), ju.override_jit_cuda_arch(*arch):
            with contextlib.suppress(T._Stop):
                make()
            cu = pathlib.Path(d) / "cuda.cu"
            cu.write_text("\n".join(got["cuda_sources"]) + "\n", encoding="utf-8")
            inc = ["-I" + str(pathlib.Path(i).resolve()) for i in T._tvm_includes() + list(got.get("extra_include_paths", []))]
            r = subprocess.run([T._nvcc(), "-c", str(cu), "-o", os.devnull, "-Xcompiler", "-fPIC", f"-arch=sm_{arch[0]}{arch[1]}", "-Xptxas", "-v", *got.get("extra_cuda_cflags", []), *inc],
                               capture_output=True, text=True, timeout=600)
        text = r.stdout + r.stderr
        assert r.returncode == 0, text[-3000:]
        part = text[text.index("l2_ahead_kernel"):]
        assert "bytes smem" not in part[:part.index("barriers")] and "0 bytes stack frame, 0 bytes spill stores" in part
