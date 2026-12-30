# SPDX-License-Identifier: Apache-2.0
"""v100-1224: up to 64 rows of an EXL3 expert for ONE decoding of its weights on the Tesla V100 (formhp_csrc/formhp_v100_exl3_fat.cuh).

In a prompt of the 422B a V100 gets about 41 rows an expert and sub-chunk; x_gemv_runs_kernel takes the expert's weights apart anew for every eight (8 us a (row, expert) pair
against 1.9 on a 3080, 1.6 of a pass's 2.64 s the 5090 waits for the V100s). The new kernel does it once a run of up to 32 or 64.

CPU only, the UNMODIFIED kernel source on the host simulation: the run table at every width; the layer call at 32 and 64 rows a run is the one of eight within the tolerance contract, for one row to more
than two full runs, every bit rate, both codebooks, gated and one-matrix experts, with every work buffer poisoned; which width the switch names; what is refused. With a compiler that still targets sm_70: the registers
and the shared memory of the kernel, as the compiler counts them, are under the figures the source is built on. Speed and the card's own arithmetic are the card's to show."""
from __future__ import annotations

import os
import re
import shutil
import subprocess

import pytest
import torch

from flliper.srt.expfmt.kernel_impl import exl3_arena as XA
from flliper.srt.layers.formhp_tolerance import tol_pair
from flliper.srt.layers.moe import formhp_v100_exl3 as V
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=400, suite="stage-a-test-cpu")
ROWS = (8, 32, 64)


@pytest.fixture(scope="module")
def sim():
    return V.Exl3SimLib()


# ---- the run table ------------------------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("rows", ROWS)
def test_the_table_holds_every_local_slot_once_in_runs_filled_from_the_front(rows):
    g = torch.Generator().manual_seed(5)
    E, n, T, k = 40, 6, 150, 5
    own = torch.randperm(E, generator=g)[:n]
    g2l = torch.full((E,), -1, dtype=torch.int32)
    g2l[own] = torch.arange(n, dtype=torch.int32)
    ids = torch.randint(0, E, (T, k), generator=g, dtype=torch.int32)
    ids[:, 0] = int(own[0])                                                      # one expert in every token
    ids[3, 1], ids[4, 2] = -1, E + 7                                              # ids outside the layer
    work = V.Exl3Work(T, k, 128, 128, "cpu", runs_for=n)
    for again in range(2):                                                        # (the second time over what the first one left)
        r = V.build_runs(work, ids, g2l, n, rows)
        assert r == T * k // rows + n
        runs, loc = work.runs[: rows * r].view(r, rows), work.run_loc[:r]
        flat = ids.reshape(-1)
        local = torch.where((flat >= 0) & (flat < E), g2l[flat.clamp(0, E - 1).long()], torch.full_like(flat, -1))
        assert sorted(runs[runs >= 0].tolist()) == torch.nonzero(local >= 0).flatten().tolist()
        used = int((loc >= 0).sum())
        assert bool((loc[:used] >= 0).all()) and bool((loc[used:] == -1).all()) and bool((runs[used:] == -1).all())
        for i in range(used):
            sl = runs[i][runs[i] >= 0]
            assert 1 <= len(sl) <= rows and bool((runs[i][: len(sl)] >= 0).all()) and sl.tolist() == sorted(sl.tolist()) and bool((local[sl.long()] == loc[i]).all())
        per = [int((local == e).sum()) for e in range(n)]
        assert [int((loc[:used] == e).sum()) for e in range(n)] == [-(-c // rows) for c in per] and per[0] >= 150
    assert work.nbytes == V.work_bytes(T, k, 128, 128, runs_for=n)


def test_the_table_has_room_for_the_runs_of_every_width():
    for s, n in ((20480, 44), (20480, 96), (80, 1), (640, 512)):
        for rows in ROWS:
            assert (V.run_cap(s, n, rows) + 1) * rows <= V.table_entries(s, n) and V.run_cap(s, n, rows) <= V.run_cap(s, n)
    with pytest.raises(V.Exl3KernelError, match="runs of 16 rows"):
        V.build_runs(V.Exl3Work(4, 2, 128, 128, "cpu", runs_for=2), torch.zeros((4, 2), dtype=torch.int32), torch.zeros(2, dtype=torch.int32), 2, 16)


# ---- the numbers -------------------------------------------------------------------------------------------------------------------------------------------------------------------
def _arena(seed, n, H, I, k13, k2, cb, shards):
    g = torch.Generator().manual_seed(seed)
    r16 = lambda *sh: torch.randint(-32768, 32768, sh, generator=g, dtype=torch.int32).to(torch.int16)   # noqa: E731
    f16 = lambda *sh: (torch.randn(sh, generator=g) * 0.25).to(torch.float16)                            # noqa: E731
    return XA.Exl3ArenaBlock(r16(n, shards, H // 16, I // 16, 16 * k13), r16(n, I // 16, H // 16, 16 * k2), f16(n, shards, H), f16(n, shards, I), f16(n, I), f16(n, H), codebook=cb)


def _same(got, ref):
    """One result within the project's tolerance contract; rows without a local route are exact zeros in both."""
    ok, why, _worst = tol_pair(ref, got)
    assert ok, why
    assert torch.equal((got != 0).any(1), (ref != 0).any(1))


def _case(counts, seed, E=9):
    """Tokens of two routes that give local expert e exactly ``counts[e]`` rows (the even ones in the first column, the odd ones in the second); every other route is another tier's, two tokens have no
    local route at all."""
    g = torch.Generator().manual_seed(seed)
    n = len(counts)
    T = max(sum(counts[0::2]), sum(counts[1::2])) + 2
    own = torch.randperm(E, generator=g)[:n]
    g2l = torch.full((E,), -1, dtype=torch.int32)
    g2l[own] = torch.arange(n, dtype=torch.int32)
    foreign = [e for e in range(E) if e not in set(own.tolist())]
    ids = torch.tensor([foreign[:2]] * T, dtype=torch.int32)
    for col in (0, 1):
        where, at = torch.randperm(T - 2, generator=g), 0                          # (the last two tokens stay without)
        for e in range(col, n, 2):
            ids[where[at: at + counts[e]], col] = int(own[e])
            at += counts[e]
    return g, T, g2l, ids


def _answers(sim, blk, g2l, ids, g, rows, clamp=None):
    """The layer call at each width of a run (None = the per-slot kernels), every buffer full of NaN before it."""
    T, k = ids.shape
    H, I, sh = blk.hidden, blk.inter, int(blk.w13.shape[1])
    w = torch.rand((T, k), generator=g, dtype=torch.float32)
    h = (torch.randn((T, H), generator=g) * 0.5).to(torch.bfloat16)
    fields = {f: getattr(blk, f) for f in XA.FIELDS}
    out = {}
    for r in rows:
        work = V.Exl3Work(T, k, H, I, "cpu", runs_for=blk.num_experts, shards=sh)
        for t in (work.xg, work.xu, work.yg, work.yu, work.hm, work.yd, work.out):
            if t is not None:
                t.fill_(float("nan"))                                              # nothing the kernels read may be left from before
        args = (sim, work, fields, g2l, h, ids, w, blk.codebook, V.check_fields(fields, H, I), clamp)
        out[r] = (V.layer_call(*args) if r is None else V.layer_call_runs(*args, rows=r)).clone()
    return out


@pytest.mark.parametrize("counts", [(1, 7, 8, 9), (31, 32, 33, 41), (63, 64, 3), (65, 40), (130, 1)], ids=str)
def test_one_decoding_for_up_to_64_rows_computes_what_one_for_eight_does(sim, counts):
    """The widths a V100 meets: 41 rows an expert in the middle, a block of eight that is just full or has one row, a run that is just full or has one row more, two full runs and a rest."""
    g, T, g2l, ids = _case(counts, sum(counts))
    local = g2l[ids.long()]
    assert [int((local == e).sum()) for e in range(len(counts))] == list(counts)
    out = _answers(sim, _arena(31, len(counts), 128, 128, 3, 3, "mul1", 1), g2l, ids, g, ROWS, clamp=16.0)
    assert torch.isfinite(out[8]).all() and torch.equal((out[8] != 0).any(1), (local >= 0).any(1)), "every token with a local route has an answer, the others exact zeros"
    for r in (32, 64):
        _same(out[r], out[8])


@pytest.mark.parametrize("H,I,k13,k2,cb,shards", [(512, 128, 4, 4, "mul1", 2), (640, 128, 3, 3, "mul1", 1), (128, 384, 2, 5, "mcg", 2), (384, 128, 5, 2, "mul1", 1)])
def test_every_bit_rate_codebook_and_kind(sim, H, I, k13, k2, cb, shards):
    """k-slices of 2 to 10 tiles a warp: the weights are fetched four tiles at a time, so a slice that is no multiple of four, and one shorter than that."""
    g, T, g2l, ids = _case((35, 2), H + I)
    out = _answers(sim, _arena(7, 2, H, I, k13, k2, cb, shards), g2l, ids, g, ROWS, clamp=16.0 if shards == 1 else None)
    assert torch.isfinite(out[8]).all() and int((out[8] != 0).any(1).sum()) >= 35
    _same(out[64], out[8])
    _same(out[32], out[8])


# ---- the switch and what is refused ------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("said, rows", [(None, 8), ("", 8), ("8", 8), ("32", 32), ("64", 64), ("48", 8), ("0", 8), ("viel", 8)])
def test_the_switch_names_a_width_there_is_a_kernel_for(monkeypatch, said, rows):
    monkeypatch.delenv(V.ENV_RUN_ROWS, raising=False)
    if said is not None:
        monkeypatch.setenv(V.ENV_RUN_ROWS, said)
    assert V.run_rows() == rows


def test_the_running_servers_switch_file_turns_it(tmp_path, monkeypatch):
    import json

    from flliper.srt import formhp_pf2b_switches as SW

    f, seen = tmp_path / "switches.json", []
    monkeypatch.setenv(SW.FILE_ENV, str(f))
    monkeypatch.delenv(V.ENV_RUN_ROWS, raising=False)
    SW.reset_for_tests()
    try:
        for n, content in enumerate(({V.ENV_RUN_ROWS: "64"}, {}, {V.ENV_RUN_ROWS: 32})):
            f.write_text(json.dumps(content))
            os.utime(f, (1000 + n, 1000 + n))
            SW.apply()
            seen.append(V.run_rows())
        assert seen == [64, 8, 32]
    finally:
        SW.reset_for_tests()
        os.environ.pop(V.ENV_RUN_ROWS, None)


def test_what_the_new_kernel_does_not_compute_is_refused(sim):
    H, I = 128, 128
    blk, work = _arena(1, 2, H, I, 3, 3, "mul1", 1), V.Exl3Work(4, 2, H, I, "cpu", runs_for=2, shards=1)
    words = int(blk.w13[0].numel()) // 2
    good = dict(n_runs=2, rows=64, bits=3, codebook=2, k=H)
    call = lambda x=work.xg, **kw: (lambda a: sim.gemv_fat(blk.w13, words, 0, work.runs, work.run_loc, x, work.yg, None, None, a["k"], I, a["bits"], a["codebook"], a["n_runs"], a["rows"]))({**good, **kw})   # noqa: E731
    V.build_runs(work, torch.zeros((4, 2), dtype=torch.int32), torch.zeros(1, dtype=torch.int32), 1, 64)
    call()
    for bad in (dict(rows=16), dict(rows=8), dict(rows=128), dict(bits=6), dict(codebook=0), dict(n_runs=0), dict(k=100)):
        with pytest.raises(V.Exl3KernelError):
            call(**bad)
    with pytest.raises(V.Exl3KernelError):                                         # rows that do not begin at a multiple of 16 bytes: the card would stop there
        call(x=work.xg.reshape(-1)[4:])


# ---- the V100's library: which width a prompt's window gets ------------------------------------------------------------------------------------------------------------------------
class _Spy:
    """The simulation, with the grouped starts counted by their width; ``spoil`` = what happens to the answer of the wide kernel."""

    def __init__(self, sim, spoil=None):
        self._sim, self.starts, self.spoil = sim, [], spoil

    def __getattr__(self, name):
        return getattr(self._sim, name)

    def gemv_runs(self, *a):
        self.starts.append(8)
        self._sim.gemv_runs(*a)

    def gemv_fat(self, *a):
        self.starts.append(a[-1])
        self._sim.gemv_fat(*a)
        if self.spoil is not None:
            self.spoil(a)


H0 = I0 = 128
OWN = {0: [2, 0]}


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    import json

    from safetensors.torch import save_file

    d, t = str(tmp_path_factory.mktemp("fat")), {}
    for e in range(4):
        g = torch.Generator().manual_seed(60 + e)
        for name, ki, no in (("gate_proj", H0, I0), ("up_proj", H0, I0), ("down_proj", I0, H0)):
            b = f"model.language_model.layers.0.mlp.experts.{e}.{name}"
            t.update({b + ".trellis": torch.randint(-32768, 32768, (ki // 16, no // 16, 48), generator=g, dtype=torch.int32).to(torch.int16),
                      b + ".suh": (torch.randn(ki, generator=g) * 0.25).to(torch.float16), b + ".svh": (torch.randn(no, generator=g) * 0.25).to(torch.float16),
                      b + ".mul1": torch.zeros((), dtype=torch.int32)})
    save_file(t, os.path.join(d, "model-00001-of-00001.safetensors"))
    json.dump({"weight_map": {n: "model-00001-of-00001.safetensors" for n in t}}, open(os.path.join(d, "model.safetensors.index.json"), "w"))
    json.dump({"model_type": "qwen4_exp", "text_config": {"hidden_size": H0, "moe_intermediate_size": I0, "num_experts": 4, "num_experts_per_tok": 2, "num_hidden_layers": 1},
               "quantization_config": {"quant_method": "exl3", "bits": 3.05, "codebook": "mul1"}}, open(os.path.join(d, "config.json"), "w"))
    return d


def _make(ckpt, spy, lines, checked):
    from flliper.srt.layers.moe import formhp_v100_experts as X

    return X.make_experts(ckpt, OWN, torch.device("cpu"), decode_ladder=[1, 2], prefill_ladder=[24], log=lines.append, lib=spy, negative_control=checked)


@pytest.fixture(scope="module")
def _built(ckpt, sim):
    return _make(ckpt, _Spy(sim), [], checked=False)


@pytest.fixture
def library(_built, sim, monkeypatch):
    """The library as it stands behind a start without the switch, the counters at nought -> (library, simulation, its lines)."""
    monkeypatch.delenv(V.ENV_RUN_ROWS, raising=False)
    _built.lib, lines = _Spy(sim), []
    _built.log, _built._rows_ok, _built._rows_said = lines.append, {}, V.RUN_ROWS
    return _built, _built.lib, lines


def _window(T=20, seed=3):
    g = torch.Generator().manual_seed(seed)
    ids = torch.stack([torch.full((T,), 2), torch.where(torch.arange(T) < 9, 0, 3)], 1).to(torch.int32)      # one expert of this card in every row, the other one in nine
    return (torch.randn((T, H0), generator=g) * 0.5).to(torch.bfloat16), ids, torch.rand((T, 2), generator=g, dtype=torch.float32)


def test_the_width_is_turned_while_the_server_runs_and_its_kernel_is_tried_first(library, monkeypatch):
    lib, spy, lines = library
    h, ids, w = _window()
    today = lib._prefill(0, h, ids, w)
    assert spy.starts == [8, 8] and not lines and lib.work_pf.T == 24, "nobody asks for more: today's kernel, nothing tried, nothing said"
    spy.starts.clear()
    monkeypatch.setenv(V.ENV_RUN_ROWS, "64")
    _same(lib._prefill(0, h, ids, w), today)
    assert spy.starts == [8, 8, 64, 64, 64, 64], "the check (today's kernel, then the wide one), then the window itself"
    assert len(lines) == 2 and "the kernel of 64 rows a decoding against the one of 8" in lines[0] and "24 rows" in lines[0] and "within the tolerance contract" in lines[0] and "up to 64 rows" in lines[1]
    spy.starts.clear()
    lib._prefill(0, h, ids, w)
    monkeypatch.setenv(V.ENV_RUN_ROWS, "0")
    _same(lib._prefill(0, h, ids, w), today)
    assert "up to 8 rows" in lines[-1]
    monkeypatch.setenv(V.ENV_RUN_ROWS, "64")
    lib._prefill(0, h, ids, w)
    assert spy.starts == [64, 64, 8, 8, 64, 64], "tried once a process"
    assert lib.decode_into(lib.work_for(1), 0, h[:1], ids[:1], w[:1]) is not None and len(spy.starts) == 6, "a decode round does not go over runs"


def test_a_start_that_names_the_width_tries_it_before_a_prompt_comes(ckpt, sim, monkeypatch):
    from flliper.srt.layers.moe import formhp_v100_experts_exl3 as XE

    monkeypatch.setenv(V.ENV_RUN_ROWS, "64")
    monkeypatch.setattr(XE.V100ExpertsExl3, "_selfcheck_runs", lambda self, L: self.log("today's kernels are checked first"))      # (test_formhp_v100_experts_exl3_1121 runs it; a minute here)
    lines, spy = [], _Spy(sim)
    lib = _make(ckpt, spy, lines, checked=True)
    at = [k for k, x in enumerate(lines) if "today's kernels are checked first" in x or "the kernel of 64 rows a decoding against the one of 8" in x]
    assert len(at) == 2 and at[0] < at[1] and "against" in lines[at[1]] and spy.starts == [8, 8, 64, 64] and lib.run_rows() == 64


def _one_row_off(a):
    a[6][int(a[3][0])] += 0.01                                                   # (y of the first run's first slot)


def _nan(a):
    a[6][int(a[3][0])] = float("nan")


def _dies(a):
    raise V.Exl3KernelError("gemv_fat: CUDA error 700")


@pytest.mark.parametrize("spoil, word", [(_one_row_off, "off by"), (_nan, "non-finite values differ"), (_dies, "failed its check")])
def test_a_wide_kernel_that_is_not_todays_result_is_left_alone_by_name(library, monkeypatch, spoil, word):
    """The prompt goes on with eight rows; the server neither ends nor asks the kernel again."""
    lib, spy, lines = library
    spy.spoil = spoil
    monkeypatch.setenv(V.ENV_RUN_ROWS, "64")
    assert lib.run_rows() == 8 and lib.run_rows() == 8
    errors = [x for x in lines if "ERROR" in x]
    assert len(errors) == 1 == len(lines) and word in errors[0] and "eight rows a decoding, as before" in errors[0]
    spy.starts.clear()
    lib._prefill(0, *_window(4))
    assert spy.starts == [8, 8] and len(lines) == 1


def test_no_kernel_is_tried_while_a_graph_is_recorded(library, monkeypatch):
    lib, spy, _lines = library
    monkeypatch.setenv(V.ENV_RUN_ROWS, "32")
    monkeypatch.setattr(lib, "dev", torch.device("cuda", 0))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert lib.run_rows() == 8 and not spy.starts and not lib._rows_ok, "asked again when nothing is recorded"
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(lib, "dev", torch.device("cpu"))
    assert lib.run_rows() == 32 and spy.starts == [8, 8, 32, 32]


def test_the_streamed_experts_of_a_prompt_go_the_same_way(library, monkeypatch):
    """A cold expert the V100 takes from the host for one window (cold_tier_fn)."""
    from flliper.srt.layers.moe import formhp_v100_experts_exl3 as XE

    lib, spy, _lines = library
    blk = _arena(5, 2, H0, I0, 3, 3, "mul1", 2)
    h, _ids, w = _window()
    pos = torch.stack([torch.zeros(20), torch.where(torch.arange(20) < 9, 1, -1)], 1).to(torch.int32)
    run = XE.cold_tier_fn(lib)
    today = run(blk, h, pos, w)
    lib._rows_ok[32] = True
    monkeypatch.setenv(V.ENV_RUN_ROWS, "32")
    spy.starts.clear()
    _same(run(blk, h, pos, w), today)
    assert set(spy.starts) == {32} and bool((today != 0).any(1).all())


# ---- every address ---------------------------------------------------------------------------------------------------------------------------------------------------------------------
_WALLS = r"""
#include "formhp_v100_exl3_sim.cpp"
#include <cmath>
#include <vector>
// every array of the call in an allocation of exactly its size (a wall behind and before it), the kernel over runs of all lengths
template <class T> struct Exact {
    T* p;
    explicit Exact(size_t n) : p(static_cast<T*>(malloc(n * sizeof(T)))) {}
    ~Exact() { free(p); }
};
static uint32_t rnd() { static uint32_t s = 2463534242u; s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }
static int one(int k, int n, int kh, int cb, int rows, bool fused, const std::vector<int>& counts)
{
    const int runs = (int) counts.size() + 1, experts = (int) counts.size();     // the last run is unused
    int slots = 0;
    for (int c : counts) slots += c;
    const long long half = (long long) (k / 16) * (n / 16) * 4 * kh, words = fused ? 2 * half : half;
    Exact<uint32_t> tr(words * experts);
    for (long long i = 0; i < words * experts; ++i) tr.p[i] = rnd();
    Exact<uint16_t> x((size_t) slots * k), x2(fused ? (size_t) slots * k : 1);
    for (long long i = 0; i < (long long) slots * k; ++i) {
        x.p[i] = x_f2h((float) (rnd() % 2001) / 1000.f - 1.f);
        if (fused) x2.p[i] = x.p[i];
    }
    Exact<float> y((size_t) slots * n), y2(fused ? (size_t) slots * n : 1);
    for (long long i = 0; i < (long long) slots * n; ++i) {
        y.p[i] = NAN;
        if (fused) y2.p[i] = NAN;
    }
    Exact<int32_t> table((size_t) runs * rows), loc(runs);
    for (int i = 0; i < runs * rows; ++i) table.p[i] = -1;
    int at = 0;
    for (int r = 0; r < experts; ++r) {
        loc.p[r] = experts - 1 - r;                                              // (the last expert first: its words end where the allocation ends)
        for (int j = 0; j < counts[r]; ++j) table.p[r * rows + j] = slots - 1 - at++;
    }
    loc.p[runs - 1] = -1;
    if (formhp_v100x_sim_gemv_fat(tr.p, words, fused ? half : 0, table.p, loc.p, x.p, y.p, fused ? x2.p : nullptr, fused ? y2.p : nullptr, k, n, kh, cb, runs, rows)) return 1;
    for (long long i = 0; i < (long long) slots * n; ++i)
        if (!std::isfinite(y.p[i]) || (fused && !std::isfinite(y2.p[i]))) return 2;
    return 0;
}
int main()
{
    int bad = 0;                                                                  // (the rate in half bits)
    bad |= one(128, 128, 6, kCbMul1, 64, false, {64, 41, 1});
    bad |= one(384, 128, 6, kCbMul1, 64, false, {33, 9});                         // six tiles a warp: the second fetch is half a one
    bad |= one(128, 128, 10, kCbMcg, 64, true, {57, 8});
    bad |= one(384, 128, 5, kCbMul1, 64, true, {33, 9, 64});                      // 2.5 bits
    bad |= one(128, 256, 3, kCbMul1, 32, false, {32, 7});                         // 1.5
    bad |= one(128, 128, 7, kCbMul1, 64, false, {41});                            // 3.5
    bad |= one(128, 256, 8, kCbMul1, 32, true, {32, 1});
    bad |= one(640, 128, 4, kCbMcg, 32, false, {25});
    printf("walls %d\n", bad);
    return bad;
}
"""


def test_no_read_and_no_write_leaves_an_array(tmp_path):
    """AddressSanitizer and the array bounds of the compiler over the kernel source: each array of a call is an allocation of exactly its size, the shared memory and the register arrays have their declared
    ones. An address outside is what a V100 answers with an Xid that takes the partner down."""
    cxx = os.environ.get("CXX") or shutil.which("g++")
    if cxx is None:
        pytest.skip("no g++")
    csrc = os.path.dirname(V.SIM_SRC)
    (tmp_path / "walls.cpp").write_text(_WALLS)
    exe = str(tmp_path / "walls")
    r = subprocess.run([cxx, "-std=c++17", "-O1", "-g", "-mf16c", "-pthread", "-Wno-unknown-pragmas", "-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-I", csrc, str(tmp_path / "walls.cpp"), "-o", exe],
                       capture_output=True, text=True, cwd=csrc)
    assert r.returncode == 0, r.stderr[-2000:]
    r = subprocess.run([exe], capture_output=True, text=True, timeout=600, env={**os.environ, "ASAN_OPTIONS": "detect_leaks=0"})
    assert r.returncode == 0 and "walls 0" in r.stdout, (r.returncode, r.stdout[-300:], r.stderr[:1500])


# ---- the card's limits -------------------------------------------------------------------------------------------------------------------------------------------------------------
def _nvcc():
    from flliper.srt.layers.moe import formhp_v100_launch as LM

    for p in (os.environ.get("FLLIPER_V100_NVCC", ""), LM.NVCC_DEFAULT, "/usr/local/cuda/bin/nvcc", shutil.which("nvcc") or ""):
        if p and os.path.exists(p):
            r = subprocess.run([p, "--list-gpu-arch"], capture_output=True, text=True)
            if "compute_70" in r.stdout:
                return p, LM.NVCC_FLAGS
    pytest.skip("no nvcc that targets sm_70 on this host")


def test_the_compiler_counts_no_more_registers_than_the_source_is_built_on(tmp_path):
    """What a V100 has (CUDA C++ Programming Guide 12.9, Table 28): 65 536 registers an SM, 255 a thread, 96 KB of shared memory. The source says how many blocks an SM must hold at once."""
    nvcc, flags = _nvcc()
    src = open(V.DEPS[1], encoding="utf-8").read()
    said = {m[1]: m[2] for m in re.finditer(r"constexpr int (kFat\w+|kV100\w+) = ([^;]+);", src)}
    assert (said["kV100RegsPerSm"], said["kV100RegsPerThread"], said["kV100SharedPerSm"], said["kV100SharedStatic"]) == ("65536", "255", "96 * 1024", "48 * 1024")
    r = subprocess.run([nvcc, *flags, "-Xptxas", "-v", V.SRC, "-o", str(tmp_path / "x.so")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    fat = re.findall(r"entry function '\S*x_gemv_fat_kernelILi(\d+)ELi(\d)ELi(\d)E\S*' for 'sm_70'.*?Used (\d+) registers, used \d+ barriers, (\d+) bytes smem", r.stderr, re.S)
    assert len(fat) == 2 * (7 + 4)                                              # runs of 32 / 64 rows x (seven rates of mul1, four of mcg)
    for bits, _cb, groups, regs, shared in ((int(v) for v in m) for m in fat):
        assert shared == 4 * 8 * 32 * 4
        most = V.FAT_REGS[8 * groups]
        assert regs <= most and 65536 // (128 * ((regs + 7) // 8 * 8)) >= V.FAT_BLOCKS[8 * groups], (bits, groups, regs)
