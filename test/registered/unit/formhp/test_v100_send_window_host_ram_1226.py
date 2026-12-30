# SPDX-License-Identifier: Apache-2.0
"""FORMHP-SEND-WINDOW to a partner whose window is a slice of the registered host file (HostStagedExchangeTransport): a world member that takes hit rows only.

1. a world with two partners in their own memory and two behind the host file, every class the real one (the links of test_formhp_qwen_mixed_inbox_1223): the window serves it, every byte is that of
   the way request by request, and five chunks over two slots with the answers queued beside them sum up;
2. the arrive word comes last: a partner that reads the moment it is there finds a finished request; the same look at a library that writes the word first finds the unfinished ones;
3. the CUDA source itself against a runtime that writes down what it is told: the stream writes the word, behind the kernel that has read its rows back; the same look at a source with the two the
   other way round fails;
4. a later flag stands behind the requests; what is refused; which function writes the word and how many blocks the rows;
5. the look of 2 at a card's writes, byte by byte, both ways round (needs a card: CUDA_VISIBLE_DEVICES=<one> pytest -s -k whole_the_moment)."""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
import threading
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))

import test_formhp_qwen_mixed_inbox_1223 as mixed
from flliper.srt.layers.moe import formhp_collect_window as CW
from flliper.srt.layers.moe import formhp_exchange as FX
from flliper.srt.layers.moe import formhp_pfcpp
from flliper.srt.layers.moe import formhp_prefill_compact as P
from flliper.srt.layers.moe import formhp_seat_put as SP
from flliper.srt.layers.moe import formhp_send_window as SW
from flliper.srt.layers.moe import formhp_transport as ft
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="stage-a-test-cpu")

CPU, H, K, E, SUB = torch.device("cpu"), mixed.H, mixed.K, 12, mixed.SUB
PEERS, HIT_ROWS = (1, 2, 3, 4), {3: 4, 4: 5}                     # ranks 3 and 4 lie behind the host file and take the rows that hit tiers 4 and 5
TIER = torch.tensor([0, 4, 1, 5, 0, 4, 2, 0, 5, 1, 4, 0], dtype=torch.uint8)
NVCC = "/usr/local/cuda/bin/nvcc" if os.path.exists("/usr/local/cuda/bin/nvcc") else shutil.which("nvcc")


@pytest.fixture(autouse=True)
def _way(monkeypatch):
    for m in (formhp_pfcpp, CW, SW):
        m.prepare(("cpu",), wait=True)
    assert SW.lib("cpu") is not None, SW._LOADER.failed
    for k, v in ((SW.ENV, "1"), (CW.ENV, "1"), ("FLLIPER_FORMHP_SE5_DEVCOLLECT", "1"), ("FLLIPER_FORMHP_SE5_DEVCOLLECT_MIN_ROWS", "0")):
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(FX.FormhpExchangeV2, "DC_ALLOW_CPU", True)
    # what a card writes through the pointer of a partner's window, and through its view of the registered file
    monkeypatch.setattr(ft.Bar1ExchangeTransport, "send_route", lambda t, dst: ft.SendRoute(int(t.bar1.registry[dst].tensor.data_ptr()), None, False))
    monkeypatch.setattr(ft.Bar1ExchangeTransport, "flag_word", lambda t, dst, off: (int(t.bar1.registry[dst].tensor.data_ptr()) + int(off), False))
    monkeypatch.setattr(ft.HostStagedExchangeTransport, "flag_word", lambda t, dst, off: (int(t.windows.tensor.data_ptr()) + t.windows.layout.span(dst, off, 4)[0], False))


class World:
    """A host and four partners on the links they agree on; the host file holds the windows of ranks 3 and 4."""

    def __init__(self, tmp_path, T, seed=5):
        tmp_path.mkdir(exist_ok=True)
        links, _lines, _down, _calls, _regs, self.geo = mixed._world(tmp_path)
        self.exs = {r: FX.FormhpExchangeV2(links[r].make(r), self.geo, r, dtype=torch.bfloat16) for r in range(5)}
        for ex in self.exs.values():
            ex.set_push_peers(list(HIT_ROWS))
        self.host, self.T, self.plan = self.exs[0], T, FX.plan_chunks(T, SUB)
        self.take(HIT_ROWS)
        g = torch.Generator().manual_seed(seed)
        self.h = torch.randn(T, H, generator=g).to(torch.bfloat16)
        self.ids = torch.randint(-1, E, (T, K), generator=g, dtype=torch.int32)
        self.w = torch.rand(T, K, generator=g)

    def take(self, hit_rows):
        self.host.set_compact_peers(hit_rows, tier_source=lambda: types.SimpleNamespace(tier_of=[TIER] * 4))

    def chunk(self, k):
        a = k * SUB
        return a, a + self.plan.counts[k]

    def hits(self, p, k):
        a, b = self.chunk(k)
        return P.rows_hit(TIER, self.ids[a:b], HIT_ROWS[p])

    def by_python(self, rnd, layer):
        for k in range(self.plan.n_chunks):
            a, b = self.chunk(k)
            for p in PEERS:
                self.host.place_request_chunk(p, self.h[a:b], self.ids[a:b], self.w[a:b], rnd, layer, k, self.plan.n_chunks, credit_known=True)

    def by_call(self, rnd, layer):
        sw = self.host.send_window_begin(rnd, self.plan, CPU, {})
        assert sw is not None, self.host._sw.named
        n = self.plan.n_chunks
        sw.put(rnd, layer, PEERS, 0, n, n, self.h, lambda _p: (self.ids, self.w), None)
        return sw

    def windows(self):
        t = self.host.transport
        return [t.own.windows.tensor.clone(), *(t.routes[p].bar1.registry[p].tensor.clone() for p in (1, 2))]


def _side(target, *args):
    out = []
    t = threading.Thread(target=lambda: out.append(target(*args)), daemon=True)
    t.start()

    def result():
        t.join(30)
        assert out, "the partner never came to an end"
        return out[0]

    return result


# ---------------------------------------------------------------------------------------------------------------------
# 1. the world
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("T", [5, 8, 13, 16])
def test_a_partner_behind_the_host_file_gets_the_bytes_of_the_way_request_by_request(tmp_path, caplog, T):
    caplog.set_level("INFO")
    a, b = World(tmp_path / "a", T), World(tmp_path / "b", T)
    a.by_python(1, 2)
    b.by_call(1, 2)
    b.host._sw.hd.close()                                                       # every request that was queued has run
    for i, (want, got) in enumerate(zip(a.windows(), b.windows())):
        assert bool(want.any()) and torch.equal(got, want), ("the host file", "rank 1", "rank 2")[i]
    on = [r.getMessage() for r in caplog.records if f"{SW.MARK} ON" in r.getMessage()]
    assert len(on) == 1 and "seats=0:all_rows/no_fence/put_stream,1:all_rows/no_fence/put_stream,2:hit_rows/no_fence/put_stream,3:hit_rows/no_fence/put_stream" in on[0]


def test_five_chunks_over_two_slots_with_the_answers_queued_beside_them_sum_up(tmp_path):
    w = World(tmp_path, 4 * SUB + 3)
    n = w.plan.n_chunks

    def request(p, k):
        """(its rows, how many a dense chunk has, how often the word was there before the header): a partner always answers, a stream that waits for it would wait forever."""
        early, ex = 0, w.exs[p]
        while True:
            try:
                got = (ex.await_request_compact if p in HIT_ROWS else ex.await_request)(0, 1, k, deadline_s=20.0)
                return int(got[0].shape[0]), got[4] if p in HIT_ROWS else None, early
            except FX.FormhpHeaderMismatch:
                early += 1

    def partner(p):
        early = 0
        for k in range(n):
            rows, dense, e = request(p, k)
            early, part = early + e, torch.full((rows, H), float(p * (k + 1)))
            if p in HIT_ROWS:
                w.exs[p].send_partial_compact(part, 0, 1, k, n, dense, deadline_s=20.0)
            else:
                w.exs[p].send_partial(part, 0, 1, k, n, deadline_s=20.0)
        return early

    assert w.host.collect_window_begin(0, w.plan, CPU)
    ends = [_side(partner, p) for p in PEERS]
    w.by_call(0, 1)
    assert [end() for end in ends] == [0] * len(PEERS), "a word in front of its request"
    got, want = torch.zeros(w.T, H), torch.zeros(w.T, H)
    w.host.collect_window_add(0, 1, got, n - 1)
    w.host.devcollect_round_end()
    for k in range(n):
        a, b = w.chunk(k)
        want[a:b] += 3.0 * (k + 1)
        for p in HIT_ROWS:
            want[a:b][w.hits(p, k)] += float(p * (k + 1))
    assert torch.equal(got, want) and w.host._sw.stats["requests"] == n * len(PEERS)


# ---------------------------------------------------------------------------------------------------------------------
# 2. the word comes last
# ---------------------------------------------------------------------------------------------------------------------
def _unfinished(w, p, windows):
    """Rank ``p`` reads every request the moment its word is there. -> those that were not what the host sent."""
    bad = []
    for rnd, layer in windows:
        for k in range(w.plan.n_chunks):
            (a, b), hit = w.chunk(k), w.hits(p, k)
            try:
                got = w.exs[p].await_request_compact(rnd, layer, k, deadline_s=20.0)
                same = got[3:] == (w.plan.n_chunks, b - a, True) and all(torch.equal(x, y[a:b][hit]) for x, y in zip(got, (w.h, w.ids, w.w)))
            except FX.FormhpHeaderMismatch:
                same = False
            if not same:
                bad.append((rnd, layer, k))
    return bad


def _library_that_writes_the_word_first(tmp_path):
    src = tmp_path / "src"
    shutil.copytree(formhp_pfcpp.CSRC_DIR, src)
    f, word, head = src / "formhp_send_sim.cpp", "            __atomic_store_n(flag, words[4], __ATOMIC_RELEASE);\n", "            std::memcpy(dst, head, FORMHP_SND_HEADER_BYTES);\n"
    text = f.read_text(encoding="utf-8")
    assert text.count(word) == text.count(head) == 1
    f.write_text(text.replace(word, "").replace(head, head + word + "            std::this_thread::sleep_for(std::chrono::milliseconds(300));\n"), encoding="utf-8")
    so = str(tmp_path / "libword_first.so")
    r = subprocess.run(["make", "-C", str(src), "-f", "formhp_send.mk", f"SND_SIM_SO={so}", so], capture_output=True, text=True)
    assert r.returncode == 0, (r.stdout + r.stderr)[-2000:]
    return SW.Lib("cpu", so)


@pytest.mark.parametrize("first", ["the rows", "the word"])
def test_a_partner_that_reads_the_moment_its_word_is_there_finds_a_finished_request(tmp_path, monkeypatch, first):
    if first == "the word":
        lb = _library_that_writes_the_word_first(tmp_path)
        monkeypatch.setattr(SW, "lib", lambda _kind: lb)
    w = World(tmp_path / "w", 2 * SUB)
    unfinished = {p: [] for p in HIT_ROWS}
    for at in [(rnd, layer) for rnd in range(4) for layer in range(4)][: 16 if first == "the rows" else 1]:
        looks = {p: _side(_unfinished, w, p, [at]) for p in HIT_ROWS}
        w.by_call(*at)
        for p, look in looks.items():
            unfinished[p] += look()
    if first == "the rows":
        assert unfinished == {3: [], 4: []}
    else:
        assert all(unfinished.values()), "a word in front of its rows has to be seen here"


# ---------------------------------------------------------------------------------------------------------------------
# 3. the CUDA source
# ---------------------------------------------------------------------------------------------------------------------
#: a CUDA runtime that runs nothing and writes down what it is told, in order: "<what> <stream> <address> <number>"
TOLD = r"""
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
static std::string told;
static std::map<const void*, std::string>& kernels() { static std::map<const void*, std::string> names; return names; }   // (asked while the library's constructors run)
static dim3 grid_, block_;
static size_t shared_;
static cudaStream_t stream_;
static cudaError_t say(const std::string& what, const void* stream, uint64_t at, uint64_t n)
{
    char line[256];
    snprintf(line, sizeof line, "%s %llu %llu %llu\n", what.c_str(), (unsigned long long) (uintptr_t) stream, (unsigned long long) at, (unsigned long long) n);
    told += line;
    return cudaSuccess;
}
struct Flag { void* stream; void* host_ptr; uint32_t value; int32_t mode, cuda_device, used; int64_t cuda_error; };        // FormhpPfFlag
extern "C" {
const char* told_take() { static std::string out; out.swap(told); told.clear(); return out.c_str(); }
int told_rc;                                                                                                              // what the write of a word answers
int told_flag(Flag* f) { say("word", f->stream, (uintptr_t) f->host_ptr, f->value); f->cuda_error = told_rc ? 46 : 0; return told_rc; }
cudaError_t cudaMemcpyAsync(void* to, const void*, size_t n, cudaMemcpyKind, cudaStream_t s) { return say("copy", s, (uintptr_t) to, n); }
cudaError_t cudaStreamWaitEvent(cudaStream_t s, cudaEvent_t e, unsigned) { return say("wait", s, (uintptr_t) e, 0); }
cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t s) { return say("event", s, (uintptr_t) e, 0); }
cudaError_t cudaEventQuery(cudaEvent_t) { return cudaSuccess; }
cudaError_t cudaEventCreateWithFlags(cudaEvent_t* e, unsigned) { static uintptr_t next = 1000; *e = (cudaEvent_t) ++next; return cudaSuccess; }
cudaError_t cudaEventDestroy(cudaEvent_t) { return cudaSuccess; }
cudaError_t cudaGetLastError() { return cudaSuccess; }
cudaError_t cudaGetDevice(int* d) { *d = 0; return cudaSuccess; }
cudaError_t cudaSetDevice(int) { return cudaSuccess; }
cudaError_t cudaFuncGetAttributes(cudaFuncAttributes*, const void*) { return cudaSuccess; }
unsigned __cudaPushCallConfiguration(dim3 grid, dim3 block, size_t shared, cudaStream_t s) { grid_ = grid, block_ = block, shared_ = shared, stream_ = s; return 0; }
cudaError_t __cudaPopCallConfiguration(dim3* grid, dim3* block, size_t* shared, void* s)
{
    *grid = grid_, *block = block_, *shared = shared_, *(cudaStream_t*) s = stream_;
    return cudaSuccess;
}
cudaError_t __cudaGetKernel(cudaKernel_t* k, const void* f) { *k = (cudaKernel_t) f; return cudaSuccess; }
cudaError_t cudaLaunchKernel(const void* f, dim3 grid, dim3, void** args, size_t, cudaStream_t s) { return say(kernels()[f], s, *(uint64_t*) args[0], grid.x); }
cudaError_t __cudaLaunchKernel(cudaKernel_t k, dim3 grid, dim3 block, void** args, size_t shared, cudaStream_t s) { return cudaLaunchKernel((const void*) k, grid, block, args, shared, s); }
void** __cudaRegisterFatBinary(void*) { static void* handle; return &handle; }
void __cudaRegisterFatBinaryEnd(void**) {}
void __cudaUnregisterFatBinary(void**) {}
void __cudaRegisterFunction(void**, const char* host, char*, const char* name, int, void*, void*, void*, void*, int*)
{
    kernels()[host] = std::string(name).find("pack_kernel") != std::string::npos ? "pack" : "scan";
}
char __cudaInitModule(void**) { return 1; }
}
"""


def _source():
    with open(os.path.join(formhp_pfcpp.CSRC_DIR, "formhp_send.cu"), encoding="utf-8") as f:
        return f.read()


def _the_word_first(text):
    """The source with the stream's write in front of the kernel instead of behind it."""
    a = text.index("        if (e == cudaSuccess && seat.flag_fn) {")
    b = text.index("        }\n", a) + len("        }\n")
    write, at, back = text[a:b], "        cudaError_t e;\n        if (seat.kind == FORMHP_SND_HITS) {\n", "            return rc ? rc : done(e, 1);\n"
    assert text.count(at) == write.count(back) == 1
    early = at.replace("e;", "e = cudaSuccess;").replace("        if (seat.kind", write.replace(back, "            if (rc) return rc;\n") + "        if (seat.kind")
    return text[:a].replace(at, early) + "        if (seat.flag_fn) return done(e, 0);\n" + text[b:]


def _compiled(tmp_path, text, *more):
    (tmp_path / "send.cu").write_text(text, encoding="utf-8")
    so = str(tmp_path / "libsend.so")
    r = subprocess.run([NVCC, "-std=c++17", "-gencode", "arch=compute_86,code=sm_86", "-gencode", "arch=compute_120,code=sm_120", "-O2", "-shared", "-Xcompiler", "-fPIC", "-I", formhp_pfcpp.CSRC_DIR,
                        *more, str(tmp_path / "send.cu"), "-o", so], capture_output=True, text=True)
    assert r.returncode == 0, (r.stdout + r.stderr)[-2000:]
    return so


def _built(tmp_path, text):
    (tmp_path / "told.cpp").write_text(TOLD, encoding="utf-8")
    lb = ctypes.CDLL(_compiled(tmp_path, text, "-cudart=none", "-Xlinker", "-Bsymbolic", str(tmp_path / "told.cpp")))      # (bound to its own runtime, not to torch's)
    lb.told_take.restype = ctypes.c_char_p
    return lb


class Told:
    """Two chunks of a window (100 and 40 rows of 64) to a partner with a window of its own (seat 0) and to one behind the host file (seat 1), and what the card was told for them."""

    SUB, H, K, OWN, FILE = 100, 64, 4, 11, 22                    # .. OWN, FILE: the two seats' streams

    def __init__(self, lb, blocks, answers=0):
        spec, p, rows = SW.OpenC(), SW.PutC(), self.SUB + 40
        slot = -(-(16 + self.SUB * (2 * self.H + 8 * self.K)) // 64) * 64
        self.win = [torch.zeros(64 + 2 * slot, dtype=torch.uint8) for _ in range(2)]
        self.keep = SW.words("cpu", CPU)
        t = [torch.zeros(rows, self.H, dtype=torch.bfloat16), torch.zeros(rows, self.K, dtype=torch.int32), torch.zeros(rows, self.K), torch.zeros(24, dtype=torch.uint8),
             torch.zeros(rows, dtype=torch.int64), torch.zeros(2, dtype=torch.int32), torch.zeros(2, dtype=torch.int32)]
        h, ids, w, tier, ridx, hits, hits_host = (int(x.data_ptr()) for x in t)
        for s, stream in enumerate((self.OWN, self.FILE)):
            c, base = spec.seat[s], int(self.win[s].data_ptr())
            c.in_use, c.stream, c.kind, c.code = 1, stream, (SW.HITS if s else SW.ALL), (4 if s else 0)
            c.fence, c.flag_fn, c.blocks = (0, ctypes.cast(lb.told_flag, ctypes.c_void_p).value, blocks) if s else (base, None, 0)
            for d in range(2):
                c.slot[d], c.flag[d] = base + 64 + d * slot, base + 4 * d
            p.ids[s], p.w[s] = ids, w
        spec.words_host, spec.words_card, spec.sink = (int(x.data_ptr()) for x in self.keep)
        spec.slot_bytes, spec.ring, spec.depth, spec.cuda_device, spec.hidden, spec.topk, spec.experts = slot, SW.RING, 2, -1, self.H, self.K, 24
        p.ridx[1], p.hits[1], p.hits_host[1], p.lists[1], p.ready, p.tier, p.h = ridx, hits, hits_host, 77, 55, tier, h
        p.rows, p.seq, p.use0, p.seat_mask, p.sub, p.k0, p.k1, p.n_chunks = rows, 9, 5, 3, self.SUB, 0, 2, 2
        hd = ctypes.c_void_p()
        assert lb.formhp_snd_open(ctypes.byref(spec), ctypes.byref(hd)) == 0
        lb.told_take()
        ctypes.c_int.in_dll(lb, "told_rc").value = answers
        assert lb.formhp_snd_put(hd, ctypes.byref(p)) == answers
        self.failed = (int(p.cuda_error), int(p.bad_seat), int(p.bad_chunk))
        self.all = [(what, int(st), int(at), int(n)) for what, st, at, n in (line.split() for line in lb.told_take().decode().splitlines())]
        lb.formhp_snd_close(hd)
        self.spec, self.sink = spec, int(self.keep[2].data_ptr())

    def on(self, stream):
        return [(what, at, n) for what, st, at, n in self.all if st == stream]


def _word_behind_its_rows(told, strips):
    c, (kernel, words) = told.spec.seat[1], (told.on(Told.FILE), int(told.keep[1].data_ptr()))
    assert [what for what, _at, _n in kernel[:4]] == ["wait", "scan", "event", "copy"] and kernel[3][1] == words + SW.RING * 4 * SW.WORDS, "the rows are made, then looked up, then the words"
    want = [x for d in range(2) for x in (("pack", c.slot[d], strips[d]), ("word", c.flag[d], 5))]
    assert kernel[4:] == want, "each word is the stream's own write, behind the kernel of its rows"


@pytest.mark.skipif(not NVCC, reason="no CUDA compiler here")
@pytest.mark.parametrize("blocks, strips", [(8, (8, 5)), (0, (13, 5))])
def test_on_the_card_the_stream_writes_the_word_behind_the_kernel_of_its_rows(tmp_path, blocks, strips):
    told = Told(_built(tmp_path, _source()), blocks)
    _word_behind_its_rows(told, strips)
    own, c = told.on(Told.OWN), told.spec.seat[0]                               # a partner with a window of its own: as ever
    for d, rows in enumerate((Told.SUB, 40)):
        part = own[2 + 6 * d: 8 + 6 * d]
        assert [at for _w, at, _n in part] == [c.slot[d], c.slot[d] + 16, c.slot[d] + 16 + rows * 128, c.slot[d] + 16 + rows * 144, told.sink, c.flag[d]] and {x[0] for x in part} == {"copy"}


@pytest.mark.skipif(not NVCC, reason="no CUDA compiler here")
def test_a_word_the_driver_refuses_is_named_with_its_number(tmp_path):
    told = Told(_built(tmp_path, _source()), 8, answers=1003)
    assert told.failed == (46, 1, 0) and [what for what, _at, _n in told.on(Told.FILE)[4:]] == ["pack", "word"], "nothing goes out behind it"


@pytest.mark.skipif(not NVCC, reason="no CUDA compiler here")
def test_a_source_that_writes_the_word_first_is_seen(tmp_path):
    told = Told(_built(tmp_path, _the_word_first(_source())), 8)
    assert [what for what, _at, _n in told.on(Told.FILE)[4:]] == ["word", "pack", "word", "pack"]
    with pytest.raises(AssertionError, match="behind the kernel of its rows"):
        _word_behind_its_rows(told, (8, 5))


# ---------------------------------------------------------------------------------------------------------------------
# 4. around it
# ---------------------------------------------------------------------------------------------------------------------
class Stream:
    """A stream whose work is over when the test says so."""

    def __init__(self):
        self.ops, self.done, self.cuda_stream, self.device = 0, 0, 7, types.SimpleNamespace(index=0)

    def record_event(self):
        ev = Event()
        ev.record(self)
        return ev


class Event:
    def record(self, stream):
        self.stream, self.at = stream, stream.ops

    def query(self):
        return self.stream.done >= self.at


def _staged(pinned=True):
    lay = ft.window_layout(1 << 19, 5)
    win = ft.SharedWindows(lay, torch.zeros(lay.total, dtype=torch.uint8), False, "")
    win.pinned = pinned                                                         # (a range that no driver knows: nothing to give back)
    t = ft.HostStagedExchangeTransport(win, 0)
    t.stream = Stream()
    return t


def test_a_later_flag_stands_behind_the_requests(monkeypatch):
    t, said = _staged(), []
    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(formhp_pfcpp, "stream_flag", lambda at, value, stream, _card: (said.append((at, value, stream)), "memop")[1])
    word = lambda: int(t.windows.view(3, 8, 4).view(torch.int32))  # noqa: E731
    rt = t.send_route(3)
    assert (rt.base, rt.stream, rt.fence, rt.host_word) == (t.graph_window_ptr(3), t.stream, False, True) and t.send_route(4).base != rt.base
    t.set_flag(3, 8, 7)
    assert word() == 7 and not said                                             # nothing under way: this thread stores it
    t.stream.ops += 1                                                           # the requests are queued ...
    rt.sent(2)
    t.set_flag(3, 8, 8)
    assert word() == 7 and said == [(rt.base + 8, 8, 7)]                        # ... and the flag behind them
    t.stream.done = t.stream.ops
    t.set_flag(3, 8, 9)
    assert word() == 9 and len(said) == 1


def test_a_window_the_card_cannot_write_names_no_address():
    assert _staged(pinned=False).send_route(3) is None


@pytest.mark.parametrize("how", ["every row", "no library", "off", "hostfunc"])
def test_what_is_not_ordered_leaves_request_by_request_and_says_why(tmp_path, monkeypatch, caplog, how):
    """Rows that go by copies, or no stream write: the word could be seen in front of them."""
    caplog.set_level("INFO")
    w = World(tmp_path, SUB)

    def ask(rnd):
        try:
            return w.host.send_window_begin(rnd, w.plan, CPU, {})
        except Exception as exc:  # noqa: BLE001
            raise AssertionError(f"refused by an error: {exc!r}") from exc

    with monkeypatch.context() as m:
        if how == "every row":
            w.take({4: 5})
        elif how == "no library":
            m.setattr(formhp_pfcpp, "lib", lambda _kind: None)
        else:
            m.setenv("FLLIPER_FORMHP_PF_STREAM_FLAG", how)
        assert ask(0) is None
    said = [r.getMessage() for r in caplog.records if " OFF for a round" in r.getMessage() and SW.MARK in r.getMessage()]
    assert len(said) == 1 and "seat 2 (rank 3): into host memory only rows a kernel writes, and behind them the stream's own flag write" in said[0]
    w.take(HIT_ROWS)
    assert ask(1) is not None


def test_the_word_and_the_rows_are_written_as_the_way_request_by_request_writes_them(tmp_path, monkeypatch):
    monkeypatch.setenv(SP.BLOCKS_ENV, "16")
    w = World(tmp_path, SUB)
    a = w.by_call(0, 0).hd
    fn = ctypes.cast(formhp_pfcpp.lib("cpu").formhp_pf_stream_flag, ctypes.c_void_p).value
    assert [(a.spec.seat[s].flag_fn, a.spec.seat[s].blocks) for s in range(4)] == [(None, 0), (None, 0), (fn, 16), (fn, 16)]
    assert w.by_call(1, 0).hd is a
    monkeypatch.setenv(SP.BLOCKS_ENV, "4")                                      # in the running server: the next round
    b = w.by_call(2, 0).hd
    assert b is not a and [b.spec.seat[s].blocks for s in range(4)] == [0, 0, 4, 4]


# ---------------------------------------------------------------------------------------------------------------------
# 5. the same look at a card's writes
# ---------------------------------------------------------------------------------------------------------------------
class Look:
    """A host with the Qwen's sizes and two partners behind the host file, four sub-chunks a window. Whoever sees a word looks at once: the header, and words all over the request."""

    H, K, E, SUB, D, HITS = 2560, 10, 512, 2048, 4, {1: 4, 2: 5}

    def __init__(self, directory, device):
        self.device, card = device, device.type == "cuda"
        base = dict(host_rank=0, peers=tuple(self.HITS), hidden_size=self.H, top_k=self.K, dtype_bytes=2, max_decode_rows=64, prefill_sub_chunk_rows=self.SUB, buffer_depth=self.D, layers_per_round=48,
                    window_bytes=1)
        probe = FX.FormhpExchangeGeometry(**base)
        self.geo = FX.FormhpExchangeGeometry(**{**base, "window_bytes": max(probe.required_host_window_bytes, probe.required_peer_window_bytes)})
        lay, path = ft.window_layout(self.geo.window_bytes, 3), os.path.join(directory, f"send-window-look-{os.getpid()}")
        with open(path, "wb") as f:
            f.truncate(lay.total)
        file = torch.from_file(path, shared=True, size=lay.total, dtype=torch.uint8)
        os.unlink(path)
        self.win = ft.SharedWindows(lay, file, card and ft.register_host_range(int(file.data_ptr()), lay.total), path)
        assert self.win.pinned is card
        self.own = ft.HostStagedExchangeTransport(self.win, 0, device=device if card else None)
        self.host = FX.FormhpExchangeV2(ft.RoutedExchangeTransport(0, self.own, {p: self.own for p in self.HITS}), self.geo, 0, dtype=torch.bfloat16)
        self.host.set_push_peers(list(self.HITS))
        self.plan = FX.plan_chunks(self.D * self.SUB, self.SUB)
        tier = torch.zeros(self.E, dtype=torch.uint8)
        tier[: self.E // 12], tier[self.E // 2: self.E // 2 + self.E // 12] = 4, 5
        tier = tier.to(device)
        self.host.set_compact_peers(self.HITS, tier_source=lambda: types.SimpleNamespace(tier_of=[tier] * 48))
        self.sets = [self._rows(tier, seed) for seed in (1, 2)]                 # in turn: what a slot held before is never what comes next

    def _rows(self, tier, seed):
        g, n = torch.Generator().manual_seed(seed), self.D * self.SUB
        h, w = torch.randn(n, self.H, generator=g).to(torch.bfloat16).to(self.device), torch.rand(n, self.K, generator=g).to(self.device)
        ids, want = torch.randint(0, self.E, (n, self.K), generator=g, dtype=torch.int32).to(self.device), {}
        for p, code in self.HITS.items():
            for k in range(self.D):
                a, b = k * self.SUB, (k + 1) * self.SUB
                order, go = P.compact_plan(P.rows_hit(tier, ids[a:b], code))
                want[p, k] = P.pack_reference((0, k, self.D, P.encode_rows(self.SUB, int(go))), h[a:b], ids[a:b], w[a:b], order, int(go)).cpu().numpy().view(np.uint32)
        return h, ids, w, want

    def words(self, p, at, n):
        return self.win.view(p, at, 4 * n).numpy().view(np.uint32)

    def run(self, windows):
        """-> (requests that were not whole when their word was seen, requests whose bytes are wrong, microseconds of a call)."""
        g, early, wrong, us = self.geo, [], [], []
        streams = {p: torch.cuda.Stream(self.device) for p in self.HITS} if self.device.type == "cuda" else {}
        for i in range(windows):
            (rnd, layer), (h, ids, w, want), ready = divmod(i, 48), self.sets[i % 2], None
            sw = self.host.send_window_begin(rnd, self.plan, self.device, streams)
            assert sw is not None, self.host._sw.named
            if streams:
                ready = torch.cuda.Event()
                ready.record(torch.cuda.current_stream(self.device))
            seq, use = FX.seq_of(rnd, layer, 48), self.host._use(rnd, layer, 0)
            out = {(p, k): (self.words(p, g.peer_req_arrive_flag(k), 1), self.words(p, g.peer_req_slot(k), len(want[p, k])), want[p, k]) for k in range(self.D) for p in self.HITS}
            spots = {key: np.linspace(4, len(ref) - 1, 257).astype(np.int64) for key, (_f, _s, ref) in out.items()}
            t0 = time.perf_counter()
            sw.put(rnd, layer, tuple(self.HITS), 0, self.D, self.D, h, lambda _p: (ids, w), ready)
            us.append((time.perf_counter() - t0) * 1e6)
            left, end = dict(out), time.monotonic() + 20.0
            while left:
                for key, (flag, slot, ref) in list(left.items()):
                    if flag[0] == use:
                        if slot[0] != seq or not np.array_equal(slot[1:4], ref[1:4]) or not np.array_equal(slot[spots[key]], ref[spots[key]]):
                            early.append((i, *key))
                        del left[key]
                assert time.monotonic() < end, f"window {i}: no word for {sorted(left)}"
            wrong += [(i, *key) for key, (_f, slot, ref) in out.items() if not np.array_equal(slot[4:], ref[4:])]
        return early, wrong, sorted(us)[len(us) // 2]

    def close(self):
        self.host._sw.hd.close()
        self.own.sync()
        self.win.close()


@pytest.mark.parametrize("first", ["the rows", "the word"])
@pytest.mark.parametrize("where", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not (torch.cuda.is_available() and NVCC), reason="no card, or no compiler for it"))])
def test_a_request_is_whole_the_moment_its_word_is_seen(tmp_path, monkeypatch, where, first):
    """``cuda``: one card, some 700 MiB of it, half a minute. The window is a file of /dev/shm that the driver has registered, as in a server."""
    if where == "cuda":
        for m in (formhp_pfcpp, SW):
            m.prepare(("cuda",), wait=True)
        monkeypatch.setattr(SP.SeatPutState, "ok", True)
        monkeypatch.setattr(SP.SeatPutState, "blocks", 8)
    if first == "the word":
        lb = SW.Lib("cuda", _compiled(tmp_path, _the_word_first(_source()))) if where == "cuda" else _library_that_writes_the_word_first(tmp_path)
        monkeypatch.setattr(SW, "lib", lambda _kind: lb)
    look = Look("/dev/shm" if where == "cuda" else str(tmp_path), torch.device(where, 0) if where == "cuda" else CPU)
    windows = (400 if first == "the rows" else 40) if where == "cuda" else 3
    early, wrong, us = look.run(windows)
    look.close()
    print(f"\n{where}, {first} first: {windows * 8} requests, {len(early)} not whole at their word, {len(wrong) if first == 'the rows' else '-'} wrong bytes, {us:.0f} us a call")
    if first == "the rows":
        assert (early, wrong) == ([], [])
    else:
        assert early, "a word in front of its rows has to be seen here"
