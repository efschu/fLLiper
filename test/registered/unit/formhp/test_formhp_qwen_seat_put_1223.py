# SPDX-License-Identifier: Apache-2.0
"""qwen-uebertrag-1223 (FORMHP-SEATPUT): a prompt's rows for a card that takes only those with a place on its experts, found once a range and packed with one kernel a sub-chunk.

No card here: the kernels' own text (jit_kernel/csrc/moe/seat_rows_put.cuh) runs on the host, every thread of a block a fiber, against formhp_prefill_compact's torch form, byte by byte -- and
drives the four-seat fabric of test_formhp_pfcompact_1106 through the exchange's own calls."""
from __future__ import annotations

import ctypes
import os
import pathlib
import re
import shutil
import subprocess

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

import flliper.jit_kernel as jk  # noqa: E402
import test_formhp_pfcompact_1106 as pfc  # noqa: E402
from flliper.jit_kernel import seat_rows_put as K  # noqa: E402
from flliper.srt.layers.moe import formhp_prefill_compact as pc  # noqa: E402
from flliper.srt.layers.moe import formhp_seat_put as SP  # noqa: E402
from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry, FormhpExchangeV2  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=90, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

torch.set_num_threads(1)
SRC = (pathlib.Path(jk.__file__).parent / "csrc" / "moe" / "seat_rows_put.cuh").read_text(encoding="utf-8")

_RUNNER = """
#include "experts_prompt_on_host.hpp"
#define SRP_ON_HOST
inline int __popc(uint32_t v) { return __builtin_popcount(v); }
inline long g_fences = 0;
inline void __threadfence_system() { ++g_fences; }
%s
extern "C" void scan(const int32_t* ids, const uint8_t* tier, int experts, int code, int rows, int topk, int sub, int64_t* ridx, int32_t* n, int32_t* n_host) {
  host_block::launch((unsigned) ((rows + sub - 1) / sub), srp::SCAN_THREADS, srp::SCAN_THREADS * 4, [&] { srp::scan_kernel(ids, tier, experts, code, rows, topk, sub, ridx, n, n_host); });
}
extern "C" long put(unsigned char* slot, const void* h, const int32_t* ids, const int32_t* w, const int64_t* ridx, const int32_t* n, int32_t* sink, int c, int H, int topk, unsigned w0, unsigned w1,
                    unsigned w2, int blocks) {
  g_fences = 0;
  const int strips = (c + srp::PACK_ROWS - 1) / srp::PACK_ROWS;
  host_block::launch((unsigned) (blocks > 0 ? std::min(blocks, strips) : strips), srp::PACK_THREADS, 64,
                     [&] { srp::pack_kernel(slot, reinterpret_cast<const uint4*>(h), ids, w, ridx, n, sink, c, H / 8, topk, w0, w1, w2); });
  return g_fences;
}
"""


def host_text(src: str) -> str:
    s = src[src.index("namespace srp {"): src.index("}  // namespace srp") + len("}  // namespace srp")]
    old = "extern __shared__ int32_t upto[];"
    assert s.count(old) == 1
    return s.replace(old, "int32_t* const upto = reinterpret_cast<int32_t*>(host_block::B->smem.data());")


@pytest.fixture(scope="module")
def build(tmp_path_factory):
    cxx = shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        pytest.skip("no C++ compiler")
    d, made, here = tmp_path_factory.mktemp("srp"), {}, pathlib.Path(__file__).parent
    # the harness lets a block's threads run from the first to the last between two barriers; a copy of it lets them run from the last to the first -- what only holds in one order shows in the other
    for back in (False, True):
        (d / str(back) / "formhp").mkdir(parents=True)
        (d / str(back) / "layers").mkdir()
        block = (here.parent / "layers" / "cuda_block_on_host.hpp").read_text()
        loop = "for (size_t i = 0; i < B->fibers.size(); ++i) {"
        assert block.count(loop) == 1
        (d / str(back) / "layers" / "cuda_block_on_host.hpp").write_text(block.replace(loop, "for (size_t i = B->fibers.size(); i-- > 0;) {") if back else block)
        shutil.copy(here / "experts_prompt_on_host.hpp", d / str(back) / "formhp")

    def make(src: str = SRC, name: str = "k", back: bool = False):
        if (src, back) in made:
            return made[(src, back)]
        name = f"{name}_{back}"
        (d / f"{name}.cpp").write_text(_RUNNER % host_text(src))
        p = subprocess.run([cxx, "-std=c++20", "-O2", "-mf16c", "-shared", "-fPIC", "-w", f"-I{d / str(back) / 'formhp'}", str(d / f"{name}.cpp"), "-o", str(d / f"{name}.so")], capture_output=True,
                           text=True, timeout=600)
        assert p.returncode == 0, p.stderr[-3000:]
        lib = ctypes.CDLL(str(d / f"{name}.so"))
        P, I, U = ctypes.c_void_p, ctypes.c_int, ctypes.c_uint
        lib.scan.argtypes, lib.put.argtypes, lib.put.restype = [P, P, I, I, I, I, I, P, P, P], [P, P, P, P, P, P, P, I, I, I, U, U, U, I], ctypes.c_long
        made[(src, back)] = lib
        return lib

    return make


def wired(monkeypatch, lib):
    """seat_rows_put's two calls go to the compiled text; what the launchers check of their tensors is checked here."""
    calls = []

    def scan(ids, tier, code, sub, ridx, n, n_host):
        rows, chunks = int(ids.shape[0]), -(-int(ids.shape[0]) // sub)
        assert ids.dtype == torch.int32 and tier.dtype == torch.uint8 and ridx.dtype == torch.int64 and n.dtype == n_host.dtype == torch.int32
        assert ids.is_contiguous() and ridx.shape == (rows,) and n.shape == n_host.shape == (chunks,) and 0 < sub <= K.MAX_SUB
        lib.scan(ids.data_ptr(), tier.data_ptr(), int(tier.shape[0]), int(code), rows, int(ids.shape[1]), int(sub), ridx.data_ptr(), n.data_ptr(), n_host.data_ptr())
        calls.append(("scan", rows))

    def put(slot, slot_bytes, h, ids, w, ridx, n, sink, seq, chunk, chunks, blocks=0):
        c, H, k = int(h.shape[0]), int(h.shape[1]), int(ids.shape[1])
        assert h.dtype == torch.bfloat16 and h.is_contiguous() and h.data_ptr() % 16 == 0 and slot % 16 == 0 and slot_bytes >= 16 + c * (2 * H + 8 * k) and H % 8 == 0
        assert ridx.shape == (c,) and n.shape == sink.shape == (1,) and w.dtype == torch.float32
        lib.put(slot, h.data_ptr(), ids.data_ptr(), w.data_ptr(), ridx.data_ptr(), n.data_ptr(), sink.data_ptr(), c, H, k, seq, chunk, chunks, blocks)
        calls.append(("put", chunk))

    monkeypatch.setattr(K, "scan", scan)
    monkeypatch.setattr(K, "put", put)
    monkeypatch.setattr(SP, "serves", lambda ids: SP.on())
    SP.reset_for_tests()
    return calls


@pytest.fixture(params=[False, True], ids=["first-to-last", "last-to-first"])
def kern(monkeypatch, build, request):
    monkeypatch.delenv(SP.ENV, raising=False)
    yield wired(monkeypatch, build(back=request.param))
    SP.reset_for_tests()


def problem(rows, topk, experts, code, share, seed):
    g = torch.Generator().manual_seed(seed)
    tier = torch.randint(0, 6, (experts,), generator=g, dtype=torch.uint8)
    tier[torch.rand(experts, generator=g) < share] = code
    ids = torch.randint(-3, experts + 3, (rows, topk), generator=g, dtype=torch.int32)      # masked places and numbers no expert has
    return tier, ids


@pytest.mark.parametrize("rows,topk,experts,sub", [(1, 1, 3, 1), (7, 3, 12, 3), (255, 4, 64, 256), (256, 10, 64, 256), (257, 2, 512, 256), (2048, 10, 512, 2048), (6500, 10, 512, 2048), (5000, 3, 100, 4096),
                                                  (9000, 2, 40, 8192)])
@pytest.mark.parametrize("share", [0.0, 0.03, 1.0])
def test_the_rows_that_go(kern, rows, topk, experts, sub, share):
    code = 4
    tier, ids = problem(rows, topk, experts, code, share, rows + topk)
    if share == 0.0:
        tier[tier == code] = 1
    r = SP.open_range(ids, tier, code, sub)
    for i in range(-(-rows // sub)):
        o, c = i * sub, min(sub, rows - i * sub)
        want, n = pc.compact_plan(pc.rows_hit(tier, ids[o: o + c], code))
        ridx, got_n, n_host = r.chunk(i, c)
        assert int(got_n) == int(n_host) == int(n) and torch.equal(ridx, want), (i, c, int(n), int(got_n))


@pytest.mark.parametrize("c,H,topk", [(1, 8, 1), (5, 16, 3), (8, 64, 10), (64, 2560, 10), (129, 256, 4), (300, 24, 7)])
@pytest.mark.parametrize("n", [0, 1, None])
@pytest.mark.parametrize("blocks", [0, 1, 3, 16, 64])
def test_the_slots_bytes(kern, c, H, topk, n, blocks):
    g = torch.Generator().manual_seed(c)
    n = c if n is None else min(n, c)
    h, ids, w = torch.randn(c, H, generator=g).to(torch.bfloat16), torch.randint(-1, 512, (c, topk), generator=g, dtype=torch.int32), torch.rand(c, topk, generator=g)
    for k in {n, c // 2, max(0, c - 1)}:
        ridx = torch.cat((torch.randperm(c, generator=g)[:k].sort().values, torch.arange(c - k)))
        buf = torch.full((16 + c * (2 * H + 8 * topk) + 96 + 16,), 0x5A, dtype=torch.uint8)
        slot = buf[-buf.data_ptr() % 16:][: 16 + c * (2 * H + 8 * topk) + 96]
        sink = torch.full((1,), -7, dtype=torch.int32)
        SP.put(slot, (2 ** 32 - 3, 5, 9), h, ids, w, ridx, torch.tensor([k], dtype=torch.int32), sink, blocks=blocks)
        want = pc.pack_reference((2 ** 32 - 3, 5, 9, pc.encode_rows(c, k)), h, ids, w, ridx, k)
        assert torch.equal(slot[: want.numel()], want) and bool((slot[want.numel():] == 0x5A).all()), (c, k)
        last = w[ridx[:k], -1].contiguous().view(torch.int32).tolist() if k else [int(slot[12:16].contiguous().view(torch.int32))]
        assert int(sink) in last                                                                 # every block has read back the last word it wrote


FAULTS = {
    "a prefix step too few": ("for (int d = 1; d < SCAN_THREADS; d *= 2) {", "for (int d = 1; d < SCAN_THREADS / 2; d *= 2) {"),
    "no barrier between two steps": ("    __syncthreads();\n    if (t & d)", "    if (t & d)"),
    "no barrier before the total": ("  }\n  __syncthreads();\n  const int n = upto[SCAN_THREADS - 1];", "  }\n  const int n = upto[SCAN_THREADS - 1];"),
    "the others from the front": ("else ridx[first + n + r - before] = r;", "else ridx[first + r - before] = r;"),
    "a number no expert has": ("if (e >= 0 && e < experts) any |= tier[e] == code;", "any |= tier[e < 0 ? 0 : min(e, experts - 1)] == code;"),
    "rows of the next sub-chunk": ("c = min(sub, rows - first)", "c = rows - first"),
    "weights where the ids are": ("int32_t* const to_w = to_ids + (int64_t) n * topk;", "int32_t* const to_w = to_ids + (int64_t) c * topk;"),
    "the block's rows from its first": ("h[ridx[p0 + u / units] * units + u % units]", "h[(ridx[p0] + u / units) * units + u % units]"),
    "a row too many": ("rows = min(n - p0, PACK_ROWS)", "rows = min(c - p0, PACK_ROWS)"),
    "no header when nothing goes": ("if (p0 != 0 && p0 >= n) return;", "if (p0 >= n) return;"),
    "a strip between two of a block's is nobody's": ("step = (int) gridDim.x * PACK_ROWS", "step = ((int) gridDim.x + 1) * PACK_ROWS"),
    "a block stops behind its first strip": ("for (; p0 < n; p0 += step) {", "for (; p0 < n; p0 = n) {"),
    "read back before the last strip": ("    end = p0 + rows;", "    if (end == 0) end = p0 + rows;"),
    "read back before the others wrote": ("  __threadfence_system();\n  __syncthreads();\n  if (t == 0) *sink", "  if (t == 0) *sink"),
}


def looks() -> None:
    """The start's own look, numbers no expert has beside tiers that begin and end with the seat's, a sub-chunk whose second block has nothing to send, and one that a single block writes."""
    ok, why = SP.selftest(256, 10, 512, "cpu", sub=300)
    assert ok, why
    tier, ids = problem(700, 3, 9, 4, 0.2, 11)
    tier[0] = tier[-1] = 4
    r = SP.open_range(ids, tier, 4, 512)
    for i, c in enumerate((512, 188)):
        want, n = pc.compact_plan(pc.rows_hit(tier, ids[i * 512: i * 512 + c], 4))
        assert int(r.chunk(i, c)[1]) == int(n) and torch.equal(r.chunk(i, c)[0], want)
    c, k, H = 9, 8, 64
    h, ids, w = torch.ones(c, H, dtype=torch.bfloat16), torch.zeros(c, 10, dtype=torch.int32), torch.rand(c, 10)
    buf = torch.zeros(16 + c * (2 * H + 80) + 16, dtype=torch.uint8)
    slot, sink = buf[-buf.data_ptr() % 16:][: 16 + c * (2 * H + 80)], torch.zeros(1, dtype=torch.int32)
    SP.put(slot, (1, 2, 3), h, ids, w, torch.arange(c), torch.tensor([k], dtype=torch.int32), sink)
    assert int(sink) == int(w[k - 1, -1:].contiguous().view(torch.int32))
    c, k = 40, 37                                          # five strips, one block: what is read back lies at the end of the last
    h, ids, w = torch.ones(c, H, dtype=torch.bfloat16), torch.zeros(c, 10, dtype=torch.int32), torch.rand(c, 10)
    buf = torch.zeros(16 + c * (2 * H + 80) + 16, dtype=torch.uint8)
    slot = buf[-buf.data_ptr() % 16:][: 16 + c * (2 * H + 80)]
    SP.put(slot, (1, 2, 3), h, ids, w, torch.arange(c), torch.tensor([k], dtype=torch.int32), sink, blocks=1)
    assert int(sink) == int(w[k - 1, -1:].contiguous().view(torch.int32))


def alone(fn) -> bool:
    """Does ``fn`` come through -- in a process of its own: a planted fault may write anywhere."""
    child = os.fork()
    if child == 0:
        os.dup2(os.open(os.devnull, os.O_WRONLY), 2)
        try:
            fn()
            os._exit(0)
        finally:
            os._exit(1)
    status = os.waitpid(child, 0)[1]
    return os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0


def test_the_looks_themselves(kern):
    assert alone(looks)


def test_few_blocks_write_every_strip_once_and_read_back_what_they_wrote_last(kern):
    """2 048 rows, 16 blocks: 128 rows each; the read-back of a block is the last word it stored, not that of its first strip."""
    c, H, topk, k = 300, 16, 10, 293
    h, ids, w = torch.randn(c, H).to(torch.bfloat16), torch.arange(c * topk, dtype=torch.int32).view(c, topk), torch.arange(c * topk, dtype=torch.float32).view(c, topk) + 0.5
    for blocks in (1, 5, 16, 37, 38, 1000):
        buf = torch.full((16 + c * (2 * H + 8 * topk) + 16,), 0x5A, dtype=torch.uint8)
        slot = buf[-buf.data_ptr() % 16:][: 16 + c * (2 * H + 8 * topk)]
        sink = torch.zeros(1, dtype=torch.int32)
        SP.put(slot, (1, 2, 3), h, ids, w, torch.arange(c), torch.tensor([k], dtype=torch.int32), sink, blocks=blocks)
        assert torch.equal(slot[: 16 + k * (2 * H + 8 * topk)], pc.pack_reference((1, 2, 3, pc.encode_rows(c, k)), h, ids, w, torch.arange(c), k))
        strips = [list(range(b, -(-k // 8), min(blocks, -(-c // 8)))) for b in range(min(blocks, -(-c // 8)))]
        ends = {min(k, 8 * s[-1] + 8) for s in strips if s}
        assert int(sink) in {int(w[e - 1, -1:].contiguous().view(torch.int32)) for e in ends}


@pytest.mark.parametrize("seen,want", [([(0, 0.30, 4.0), (64, 0.30, 3.4), (32, 0.30, 3.2), (16, 0.31, 3.1), (8, 0.36, 3.05)], 16),          # eight would do it, but the sending takes a fifth longer
                                       ([(0, 0.30, 3.02), (64, 0.30, 3.02), (32, 0.30, 3.019), (16, 0.30, 3.0185)], 0),                     # nobody costs a tenth less: as before
                                       ([(0, 0.30, 4.0), (64, 0.50, 3.0), (32, 0.60, 3.0)], 0),                                              # a slow sending is no choice
                                       ([(0, 0.30, 4.0), (64, 0.20, 3.5), (32, 0.21, 3.6)], 64)])
def test_the_number_that_costs_the_cards_own_work_least(seen, want):
    assert SP.choose(3.0, seen) == want


def test_who_says_how_many(monkeypatch):
    monkeypatch.delenv(SP.BLOCKS_ENV, raising=False)
    SP.SeatPutState.blocks = 32
    said = []
    monkeypatch.setattr(K, "put", lambda *a, blocks=0: said.append(blocks))
    args = (torch.zeros(16, dtype=torch.uint8), (1, 2, 3), None, None, None, None, None, None)
    for v, want in ((None, 32), ("auto", 32), ("0", 0), ("8", 8), ("viel", 32)):
        if v is not None:
            monkeypatch.setenv(SP.BLOCKS_ENV, v)
        SP.put(*args)
        assert said.pop() == want
    SP.put(*args, blocks=5)
    assert said == [5]
    SP.reset_for_tests()
    assert SP.SeatPutState.blocks == 0


@pytest.mark.parametrize("name", list(FAULTS))
def test_a_planted_fault_is_found(build, monkeypatch, name):
    old, new = FAULTS[name]
    assert SRC.count(old) == 1, name
    through = []
    for back in (False, True):
        wired(monkeypatch, build(SRC.replace(old, new), re.sub(r"\W", "_", name), back))
        through.append(alone(looks))
    SP.reset_for_tests()
    assert not all(through), "nobody saw it"


def test_the_starts_verdict_in_the_models_size(kern):
    ok, said = SP.selftest(2560, 10, 512, "cpu")
    assert ok and "0/256" in said and "256/256" in said and re.search(r" (\d+)/86;", said), said
    assert len(kern) == 1 + 6 * len(SP.BLOCKS)


def test_a_verdict_that_is_no_and_a_card_that_is_none(kern, monkeypatch, caplog):
    assert SP.boot(2560, 10, 512, torch.device("cpu"), 2048) is False and SP.SeatPutState.ok is None and not SP.on()
    monkeypatch.setattr(SP, "selftest", lambda *a, **k: (False, "bytes differ"))
    assert SP.boot(2560, 10, 512, torch.device("cuda"), 2048) is False and not SP.on() and "self-test FAILED" in caplog.text
    SP.reset_for_tests()
    monkeypatch.setattr(SP, "selftest", lambda *a, **k: (True, "fine"))
    monkeypatch.setattr(SP, "timing", lambda *a, **k: (False, "host time a sub-chunk: rows=2048 today 90 us new 91 us -> today"))
    assert SP.boot(2560, 10, 512, torch.device("cuda"), 2048) is False and "today 90 us" in SP.SeatPutState.why
    SP.reset_for_tests()
    monkeypatch.setattr(SP, "timing", lambda *a, **k: (True, "host time a sub-chunk: rows=2048 today 312 us new 21 us -> NEW"))
    monkeypatch.setattr(SP, "beside", lambda *a, **k: (16, "blocks that write a sending of 2048 rows -> 16"))
    caplog.set_level("INFO")
    assert SP.boot(2560, 10, 512, torch.device("cuda"), 2048) is True and SP.on() and SP.blocks_now() == 16 and "-> 16 (FLLIPER_FORMHP_SEATPUT_BLOCKS)" in caplog.text
    SP.reset_for_tests()
    monkeypatch.setattr(SP, "beside", lambda *a, **k: 1 / 0)                                       # not timed: the kernels serve all the same, one block for eight rows
    assert SP.boot(2560, 10, 512, torch.device("cuda"), 2048) is True and SP.on() and SP.blocks_now() == 0 and "blocks: not timed (ZeroDivisionError" in caplog.text
    monkeypatch.setenv(SP.ENV, "0")
    assert not SP.on()
    SP.reset_for_tests()
    looked = []
    monkeypatch.setattr(SP, "selftest", lambda *a, **k: looked.append(a) or (True, "fine"))
    assert SP.boot(2560, 10, 512, torch.device("cuda"), 2048) is False and not looked and "=0 at the boot" in SP.SeatPutState.why      # nothing of it touches the card
    monkeypatch.delenv(SP.ENV)
    assert SP.boot(2560, 10, 512, torch.device("cuda"), 2048) is False and not SP.on()            # and the switch file cannot turn on what nobody has judged
    SP.reset_for_tests()
    assert SP.boot(2560, 10, 512, torch.device("cuda"), 2 * K.MAX_SUB) is False and "sub-chunks of 16384 rows" in SP.SeatPutState.why
    SP.reset_for_tests()
    monkeypatch.setattr(SP, "selftest", lambda *a, **k: 1 / 0)
    assert SP.boot(2560, 10, 512, torch.device("cuda"), 2048) is False and "ZeroDivisionError" in SP.SeatPutState.why


# ----------------------------------------------------------------------------------------------------------------------------------------------- the exchange
def through(monkeypatch, geo, ranges):
    """Every round of the fabric opens the compact seat's rows first: the whole window at once, or its first ``ranges`` sub-chunks and then the rest, as a wavefront does. -> what the new way served"""
    served = {"open": 0, "found": 0, "old": 0, "new": False}
    real, found, old = FormhpExchangeV2.place_request_chunk, FormhpExchangeV2._place_found, pc.compact_plan

    def place(self, peer, h, ids, w, round_no, layer, k, n_chunks, **kw):
        whole = ids if ids._base is None else ids._base
        if peer in self._compact and k in (0, ranges):
            stop = min(whole.shape[0], ranges * geo.prefill_sub_chunk_rows) if k == 0 and ranges else whole.shape[0]
            served["open"] += bool(self.compact_open(peer, round_no, layer, k, n_chunks, whole[k * geo.prefill_sub_chunk_rows: stop]))
        return real(self, peer, h, ids, w, round_no, layer, k, n_chunks, **kw)

    def slot_of(self, peer, slot, device):
        if not served["new"]:
            return None                                                                          # the old way packs on the host, as it does for every CPU tensor
        off = self.geometry.peer_req_slot(slot)
        return self.transport.fabric.windows[peer][off: off + self.geometry.req_chunk_bytes]

    def seen(self, *a):
        served["new"] = True
        try:
            got = found(self, *a)
        finally:
            served["new"] = False
        served["found"] += bool(got)
        return got

    monkeypatch.setattr(FormhpExchangeV2, "place_request_chunk", place)
    monkeypatch.setattr(FormhpExchangeV2, "_compact_slot", slot_of)
    monkeypatch.setattr(FormhpExchangeV2, "_place_found", seen)
    monkeypatch.setattr(pc, "compact_plan", lambda hit: served.__setitem__("old", served["old"] + 1) or old(hit))
    return served


@pytest.mark.parametrize("mode", ["random", "none", "all"])
@pytest.mark.parametrize("ranges", [0, 1, 2])
def test_a_round_is_the_old_ways_round(kern, monkeypatch, mode, ranges):
    """Four seats, one of them compact, windows of three sub-chunks: the totals are the dense reference's and the old way's bit for bit, the seat got the same rows, nobody sorted any."""
    geo = pfc._geo(sub=4)
    tmap = pfc._tier_map4(seed=3)
    arenas = pfc._arenas(tmap)
    before = pfc._run_round(geo, tmap, arenas, compact=True, pull=False, mode=mode, T=11)
    SP.SeatPutState.ok = True
    served = through(monkeypatch, geo, ranges)
    now = pfc._run_round(geo, tmap, arenas, compact=True, pull=False, mode=mode, T=11)
    layers = len(now[0])
    assert served == {"open": layers * (2 if ranges else 1), "found": 3 * layers, "old": 0, "new": False}
    for layer in now[0]:
        assert torch.equal(now[0][layer], before[0][layer])
    for key, rows in now[1].items():
        assert all(torch.equal(a, b) for a, b in zip(rows, before[1][key]))
    ex = now[2]
    assert not ex._compact_open and not ex._compact_puts and ex.compact_stats.kernel_puts == 3 * layers


def test_the_old_way_serves_what_the_new_one_does_not(kern, monkeypatch):
    geo, tmap = pfc._geo(sub=4), pfc._tier_map4(seed=3)
    arenas = pfc._arenas(tmap)
    SP.SeatPutState.ok = True
    served = through(monkeypatch, geo, 0)
    # a pack that cannot be launched: that sub-chunk and all behind it go the old way, the round is right
    calls = []

    def refuses(*a, **_k):
        calls.append(a)
        raise RuntimeError("launch failed")

    monkeypatch.setattr(K, "put", refuses)
    now = pfc._run_round(geo, tmap, arenas, compact=True, pull=False, mode="random", T=11)
    assert len(calls) == 1 and SP.SeatPutState.ok is False and "launch failed" in SP.SeatPutState.why and served["found"] == 0 and served["old"] == 3 * len(now[0])
    # a look that cannot be launched
    SP.reset_for_tests()
    SP.SeatPutState.ok = True
    monkeypatch.setattr(K, "scan", refuses)
    now = pfc._run_round(geo, tmap, arenas, compact=True, pull=False, mode="random", T=11)
    assert SP.SeatPutState.ok is False and served["open"] == 1 and not now[2]._compact_open
    # the switch
    SP.reset_for_tests()
    SP.SeatPutState.ok = True
    monkeypatch.setenv(SP.ENV, "0")
    before = served["open"]
    pfc._run_round(geo, tmap, arenas, compact=True, pull=False, mode="random", T=11)
    assert served["open"] == before


def test_a_sub_chunk_across_two_ranges_goes_the_old_way(kern, monkeypatch):
    """A range that ends inside a sub-chunk has looked at only some of its rows: the put sees the length and finds them itself."""
    geo, tmap = pfc._geo(sub=4), pfc._tier_map4(seed=3)
    _fab, ex = pfc._world(geo)
    host = ex[0]
    host.set_compact_peers({pfc.X4: pfc.CODE[pfc.X4]}, lambda: tmap)
    SP.SeatPutState.ok = True
    ids, w = pfc._route(1, 8, tmap, "random", 0)
    ids = ids.to(torch.int32)
    h = pfc.kit.make_h(0, 1, 8)
    assert host.compact_open(pfc.X4, 3, 1, 0, 2, ids[:6])                                        # sub-chunk 1: two of its four rows
    served = through(monkeypatch, geo, 99)
    host.place_request_chunk(pfc.X4, h[4:8].contiguous(), ids[4:8].contiguous(), w[4:8].contiguous(), 3, 1, 1, 2, deadline_s=1.0)
    assert served["found"] == 0 and served["old"] == 1
    got = ex[pfc.X4].await_request_compact(3, 1, 1, deadline_s=1.0)
    want = pc.rows_hit(tmap.tier_of[1], ids[4:8], pfc.CODE[pfc.X4])
    assert torch.equal(got[1], ids[4:8][want]) and got[4] == 4


def test_who_is_not_opened(kern):
    geo, tmap = pfc._geo(sub=4), pfc._tier_map4(seed=3)
    _fab, ex = pfc._world(geo)
    ids = torch.zeros((8, pfc.kit.K), dtype=torch.int32)
    SP.SeatPutState.ok = True
    assert not ex[0].compact_open(pfc.X4, 3, 0, 0, 2, ids)                                       # no compact seat at all
    ex[0].set_compact_peers({pfc.X4: pfc.CODE[pfc.X4]}, lambda: tmap)
    assert not ex[0].compact_open(1, 3, 0, 0, 2, ids) and not ex[0].compact_open(pfc.X4, 3, 0, 0, 2, ids[:0])
    assert not ex[0].compact_open(pfc.X4, 3, 0, 0, 1, ids[:2])                                   # a decode window stays dense
    SP.SeatPutState.ok = None
    assert not ex[0].compact_open(pfc.X4, 3, 0, 0, 2, ids)                                       # the boot has not looked
    SP.SeatPutState.ok = True
    assert ex[0].compact_open(pfc.X4, 3, 0, 0, 2, ids) and len(ex[0]._compact_open) == 2
    ex[0].set_compact_peers({})
    assert not ex[0]._compact_open


def test_the_models_slots_lie_on_16_bytes():
    from flliper.srt import formhp_topology as topo

    base = dict(host_rank=0, peers=topo.peer_ranks(5), hidden_size=2560, top_k=10, dtype_bytes=2, max_decode_rows=64, prefill_sub_chunk_rows=2048, buffer_depth=4, layers_per_round=48, window_bytes=1,
                prefill_partial_bytes=2, decode_partial_bytes=4, partial_slot_bytes=2)
    p = FormhpExchangeGeometry(**base)
    base["window_bytes"] = max(p.required_host_window_bytes, p.required_peer_window_bytes)
    g = FormhpExchangeGeometry(**base)
    assert all(g.peer_req_slot(s) % 16 == 0 for s in range(4)) and g.req_chunk_bytes >= 16 + 2048 * (2 * 2560 + 80)


def test_the_worker_opens_each_seats_own_rows(monkeypatch):
    """FormhpHostRuntime's one line for both places a range goes out: compact seats only, each on its own put stream, with that seat's (masked) rows."""
    import contextlib
    import types

    from flliper.srt import formhp_worker_forward as fw

    seen, streams = [], []

    @contextlib.contextmanager
    def stream(s):
        streams.append(s)
        yield

    monkeypatch.setattr(fw.torch.cuda, "stream", stream)
    ex = types.SimpleNamespace(_compact={3: 4, 4: 5}, compact_open=lambda *a: seen.append(a) or True)
    rt = types.SimpleNamespace(exchange=ex)
    rows = {3: "rows of 3", 4: "rows of 4"}
    fw.FormhpHostRuntime._seat_rows_open(rt, (1, 2, 3, 4), {1: "a", 2: "b", 3: "c", 4: "d"}, 9, 5, 3, 7, rows.__getitem__)
    assert seen == [(3, 9, 5, 3, 7, "rows of 3"), (4, 9, 5, 3, 7, "rows of 4")] and streams == ["c", "d"]
    seen.clear()
    fw.FormhpHostRuntime._seat_rows_open(rt, (1, 2, 3), {}, 9, 5, 0, 7, rows.__getitem__)
    ex._compact = {}
    fw.FormhpHostRuntime._seat_rows_open(rt, (1, 2, 3), {3: "c"}, 9, 5, 0, 7, rows.__getitem__)
    assert not seen


@pytest.mark.parametrize("arch", [(8, 6), (12, 0)])
def test_the_kernels_compile(arch, tmp_path, monkeypatch):
    import tvm_ffi.cpp as cpp
    import tvm_ffi.libinfo as li

    from flliper.jit_kernel import utils as ju

    nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    if not os.path.exists(nvcc):
        pytest.skip("no nvcc")
    got = {}

    class Stop(Exception):
        pass

    def fake(name, **kw):
        got.update(kw)
        raise Stop()

    monkeypatch.setenv("TVM_FFI_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(cpp, "load_inline", fake)
    with ju.override_jit_cuda_arch(*arch), pytest.raises(Stop):
        getattr(K._jit_seat_rows_module, "__wrapped__", K._jit_seat_rows_module)()
    cu = tmp_path / "cuda.cu"
    cu.write_text("\n".join(got["cuda_sources"]) + "\n", encoding="utf-8")
    inc = [li.find_include_path(), li.find_dlpack_include_path()] + list(got.get("extra_include_paths", []))
    q = subprocess.run([nvcc, "-c", str(cu), "-o", str(tmp_path / "out"), "-Xcompiler", "-fPIC", f"-arch=sm_{arch[0]}{arch[1]}", "-Xptxas", "-v"] + list(got.get("extra_cuda_cflags", [])) +
                       ["-I" + str(pathlib.Path(i).resolve()) for i in inc], capture_output=True, text=True, timeout=1200)
    said = q.stdout + q.stderr
    assert q.returncode == 0, said[-3000:]
    assert set(re.findall(r"(\d+) bytes spill", said)) <= {"0"} and "scan_kernel" in said and "pack_kernel" in said


def test_a_call_keeps_the_interpreters_lock(monkeypatch):
    import types

    fns = {n: types.SimpleNamespace(release_gil=True) for n in K.NAMES}
    monkeypatch.setattr(K, "_jit_seat_rows_module", lambda: types.SimpleNamespace(**fns))
    assert K.launchers() == tuple(fns[n] for n in K.NAMES) and not any(f.release_gil for f in fns.values())
