# SPDX-License-Identifier: Apache-2.0
"""formhp-exl3-1121 (v100): the EXL3 expert kernels of the Tesla V100 (formhp_csrc/formhp_v100_exl3_kernels.cuh, layers/moe/formhp_v100_exl3.py).


CPU only: the UNMODIFIED kernel source runs on the host simulation (formhp_v100_exl3_sim.cpp: blocks of std::threads, the Volta mma.m8n8k4 and the
warp shuffle as warp exchanges, fp16 through F16C) through THIS module's own layer call. Pinned:
  * the kernels' decode of every one of the 65536 states equals the codec's table bit for bit -- mul1 (the checkpoint's codebook) and mcg;
  * one layer call (pre, gemv gate + up, mid, gemv down, post) equals the format's float64 reference within the fp16 intermediates' error, for
    several row counts, bit rates 2..5 and the half steps 1.5 / 2.5 / 3.5 (mul1), with and without an activation limit (gate/up and down apart), both codebooks, a width of 3 and of 5 Hadamard blocks (no multiple of the 4
    warps of a glue block) and the REAL geometry 2560 -> 640 at K 4, top-10;
  * Form B's mask: an expert that is not on this card adds EXACTLY 0 -- a row of foreign experts is all zeros and the result is finite although
    every work buffer was filled with NaN (a masked slot is never read);
  * the buffers between the starts share one piece of memory: a call is the same bit for bit with everything spoilt that a start does not read, no start writes where it reads, and what is booked is what is asked for;
  * what the kernels do not compute is refused by name before a launch (K 6, a rate off the half steps, a non-contiguous field, dtypes, 3INST);
  * the device source compiles for sm_70 with the V100 libraries' own nvcc flags (-Werror), when an nvcc that still targets sm_70 is here.
What only the card can show (PTX scheduling, the device's fp16 instructions, speed) is the device check's.
"""

from __future__ import annotations

import os
import shutil
import subprocess

import numpy as np
import pytest
import torch

from flliper.srt.expfmt import exl3_codec as C
from flliper.srt.expfmt.kernel_impl import exl3_arena as XA
from flliper.srt.layers.moe import formhp_v100_exl3 as V


@pytest.fixture(scope="module")
def sim():
    return V.Exl3SimLib()


def _arena(seed, n, H, I, k13, k2, cb="mul1"):
    g = torch.Generator().manual_seed(seed)
    r16 = lambda *sh: torch.randint(-32768, 32768, sh, generator=g, dtype=torch.int32).to(torch.int16)   # noqa: E731
    f16 = lambda *sh: (torch.randn(sh, generator=g) * 0.25).to(torch.float16)                            # noqa: E731
    return XA.Exl3ArenaBlock(r16(n, 2, H // 16, I // 16, int(16 * k13)), r16(n, I // 16, H // 16, int(16 * k2)), f16(n, 2, H), f16(n, 2, I), f16(n, I),
                             f16(n, H), codebook=cb)


def _call(sim, blk, E, T, k, seed, poison=True, own=None):
    """A layer call over ``blk`` held as the local experts ``own`` (global ids) of ``E``; -> (out fp32, reference float64, ids, g2l)."""
    g = torch.Generator().manual_seed(1000 + seed)
    n, H, I = blk.num_experts, blk.hidden, blk.inter
    own = torch.randperm(E, generator=g)[:n] if own is None else torch.as_tensor(own)
    g2l = torch.full((E,), -1, dtype=torch.int32)
    g2l[own] = torch.arange(n, dtype=torch.int32)
    ids = torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(T)]).to(torch.int32)
    w = torch.rand((T, k), generator=g, dtype=torch.float32)
    h = (torch.randn((T, H), generator=g) * 0.5).to(torch.bfloat16)
    work = V.Exl3Work(T, k, H, I, "cpu")
    if poison:
        for t in (work.xg, work.xu, work.yg, work.yu, work.hm, work.yd, work.out):
            t.fill_(float("nan"))
    fields = {f: getattr(blk, f) for f in XA.FIELDS}
    out = V.layer_call(sim, work, fields, g2l, h, ids, w, blk.codebook).clone()
    local = g2l[ids.long()]                                           # the format's own reference takes local ids (-1 = elsewhere)
    ref = XA.masked_moe(h.float(), blk, local, w, out_fp32=True).double()
    return out, ref, ids, g2l


def _rel(out, ref):
    return float((out.double() - ref).norm() / ref.norm().clamp_min(1e-30))


@pytest.mark.parametrize("cb", ["mul1", "mcg"])
def test_the_kernels_decode_every_state_like_the_codec(sim, cb):
    got = sim.codes(cb)
    want = torch.from_numpy(C.codebook_table(cb).copy())
    assert got.dtype == torch.float16 and torch.equal(got.view(torch.int16), want.view(torch.int16))


@pytest.mark.parametrize("H, I, k13, k2, cb, T, k, n, E", [
    (512, 256, 4, 4, "mul1", 1, 4, 3, 8),
    (512, 256, 4, 4, "mul1", 3, 4, 3, 8),
    (512, 384, 3, 5, "mul1", 2, 4, 3, 8),        # 3 Hadamard blocks of width: no multiple of the 4 warps of a glue block
    (512, 256, 5, 2, "mul1", 2, 3, 2, 6),
    (512, 256, 2, 3, "mcg", 2, 3, 2, 6),
    (512, 256, 4, 4, "mul1", 8, 2, 4, 6),        # eight rows: experts repeat over rows
    (512, 384, 2.5, 2.5, "mul1", 3, 4, 3, 8),    # the half steps (DeepSeek V4.1 in EXL3 2.5 bpw)
    (512, 256, 1.5, 3.5, "mul1", 2, 3, 2, 6),
    (512, 256, 3, 2.5, "mul1", 2, 3, 2, 6),
])
def test_a_layer_call_equals_the_reference_and_masks_what_is_not_on_the_card(sim, H, I, k13, k2, cb, T, k, n, E):
    blk = _arena(7, n, H, I, k13, k2, cb)
    out, ref, ids, g2l = _call(sim, blk, E, T, k, seed=int(k13 * 10 + k2 + T))
    assert torch.isfinite(out).all(), "a masked slot's (NaN-filled) scratch was read"
    assert _rel(out, ref) < 3e-3, (_rel(out, ref), "fp16 rotated inputs / activation against the float64 reference")
    local = g2l[ids.long()]
    assert (local < 0).any() and (local >= 0).any(), "the case must hold foreign AND local routes"


def test_a_row_of_foreign_experts_is_exactly_zero_and_local_rows_do_not_depend_on_it(sim):
    blk = _arena(11, 2, 512, 256, 4, 4)
    T, k, E = 3, 3, 8
    g2l = torch.full((E,), -1, dtype=torch.int32)
    g2l[torch.tensor([5, 1])] = torch.arange(2, dtype=torch.int32)
    ids = torch.tensor([[5, 0, 1], [2, 3, 4], [7, 1, 6]], dtype=torch.int32)              # row 1: nothing is local
    g = torch.Generator().manual_seed(3)
    w = torch.rand((T, k), generator=g, dtype=torch.float32)
    h = (torch.randn((T, 512), generator=g) * 0.5).to(torch.bfloat16)
    fields = {f: getattr(blk, f) for f in XA.FIELDS}
    work = V.Exl3Work(T, k, 512, 256, "cpu")
    for t in (work.xg, work.xu, work.yg, work.yu, work.hm, work.yd, work.out):
        t.fill_(float("nan"))
    out = V.layer_call(sim, work, fields, g2l, h, ids, w, "mul1").clone()
    assert torch.count_nonzero(out[1]) == 0 and torch.isfinite(out).all()
    ids2 = ids.clone()
    ids2[1] = torch.tensor([-1, 99, 3], dtype=torch.int32)                                 # ids outside the layer's experts: masked, never an address
    out2 = V.layer_call(sim, work, fields, g2l, h, ids2, w, "mul1").clone()
    assert torch.equal(out2, out)
    one = V.Exl3Work(1, k, 512, 256, "cpu")
    solo = V.layer_call(sim, one, fields, g2l, h[2:3], ids[2:3], w[2:3], "mul1")
    assert torch.equal(solo[0], out[2]), "a row's result depends on the other rows of the call"


def test_the_real_geometry_2560_to_640_at_k4_top10(sim):
    blk = _arena(21, 3, 2560, 640, 4, 4)
    out, ref, ids, g2l = _call(sim, blk, 512, 1, 10, seed=5, own=[17, 300, 511])
    hit = int((g2l[ids.long()] >= 0).sum())
    if hit == 0:                                                                            # make the single row route to the three local experts
        g2l2 = torch.full((512,), -1, dtype=torch.int32)
        g2l2[ids[0, :3].long()] = torch.arange(3, dtype=torch.int32)
        out, ref, ids, g2l = _call(sim, blk, 512, 1, 10, seed=5, own=ids[0, :3].tolist())
        hit = int((g2l[ids.long()] >= 0).sum())
    assert hit == 3 and torch.isfinite(out).all() and _rel(out, ref) < 3e-3, (hit, _rel(out, ref))
    assert V.work_bytes(1, 10, 2560, 640) == V.Exl3Work(1, 10, 2560, 640, "cpu").nbytes and V.STARTS == 5


def test_the_run_table_sorts_the_local_slots_by_expert_and_cuts_runs_of_eight():
    """The grouped gemv's table (``build_runs``): every slot whose expert is on this card exactly once, an expert's slots in runs of at most 8
    in the tokens' order, another tier's slots and ids outside the layer nowhere, the runs past the last one unused."""
    g = torch.Generator().manual_seed(5)
    E, n, T, k = 40, 6, 37, 5
    own = torch.randperm(E, generator=g)[:n]
    g2l = torch.full((E,), -1, dtype=torch.int32)
    g2l[own] = torch.arange(n, dtype=torch.int32)
    ids = torch.randint(0, E, (T, k), generator=g, dtype=torch.int32)
    ids[:, 0] = own[0].to(torch.int32)                                    # one expert in EVERY token: 37 slots = 5 runs
    ids[3, 1], ids[4, 2] = -1, E + 7                                      # ids outside the layer
    work = V.Exl3Work(T, k, 512, 256, "cpu", runs_for=n)
    r = V.build_runs(work, ids, g2l, n)
    assert r == V.run_cap(T * k, n) == (T * k) // 8 + n
    runs, run_loc = work.runs[: 8 * r].view(r, 8), work.run_loc[:r]
    flat = ids.reshape(-1)
    local = torch.where((flat >= 0) & (flat < E), g2l[flat.clamp(0, E - 1).long()], torch.full_like(flat, -1))
    used = runs[runs >= 0]
    assert sorted(used.tolist()) == torch.nonzero(local >= 0).flatten().tolist()                      # every local slot once, nothing else
    n_used = int((run_loc >= 0).sum())
    assert bool((run_loc[:n_used] >= 0).all()) and bool((run_loc[n_used:] == -1).all()) and bool((runs[n_used:] == -1).all())
    for i in range(n_used):
        sl = runs[i][runs[i] >= 0]
        assert 1 <= len(sl) <= 8 and bool((runs[i][: len(sl)] >= 0).all()), "a run is filled from its row 0"
        assert bool((local[sl.long()] == run_loc[i]).all())                                           # ONE expert a run
        assert sl.tolist() == sorted(sl.tolist())                                                     # in the tokens' order
    per = {e: int((local == e).sum()) for e in range(n)}
    assert [int((run_loc[:n_used] == e).sum()) for e in range(n)] == [(c + 7) // 8 for c in per.values()] and per[0] == 37 + int((local.view(T, k)[:, 1:] == 0).sum())
    with pytest.raises(V.Exl3KernelError, match="no run tables"):
        V.build_runs(V.Exl3Work(T, k, 512, 256, "cpu"), ids, g2l, n)
    with pytest.raises(V.Exl3KernelError, match="runs, the work area holds"):
        V.build_runs(work, ids, g2l, n + 9)
    assert V.work_bytes(T, k, 512, 256, runs_for=n) == work.nbytes and V.run_cap(0, 0) == 1


@pytest.mark.parametrize("H,I,k13,k2,cb,T,k,n,E", [(512, 256, 4, 4, "mul1", 20, 4, 3, 8), (512, 256, 3, 5, "mcg", 11, 3, 2, 6),
                                                    (512, 256, 2.5, 2.5, "mul1", 20, 4, 3, 8)])
def test_the_grouped_layer_call_is_the_per_slot_layer_call_bit_for_bit(sim, H, I, k13, k2, cb, T, k, n, E):
    """FINDING boot X3A23 (22.11.): the V100 decided a 13 236-token prefill piece (7.76 s; the 5090 waited 3.88 s of it, both 3080 were
    done after 0.7 s) -- the per-slot gemv over every slot of every 2048-row step, one decode of an expert per row that routes to it. The grouped
    gemv multiplies up to 8 rows of ONE expert in the 8 rows of the mma: the same numbers bit for bit (the REAL kernels on the host), with a
    grid of runs. Few experts over many rows here: full runs, partial runs, several runs of one expert, slots of another tier."""
    blk = _arena(31, n, H, I, k13, k2, cb)
    g = torch.Generator().manual_seed(77)
    own = torch.randperm(E, generator=g)[:n]
    g2l = torch.full((E,), -1, dtype=torch.int32)
    g2l[own] = torch.arange(n, dtype=torch.int32)
    foreign = [e for e in range(E) if e not in set(own.tolist())]
    ids = torch.stack([torch.tensor(foreign)[torch.randperm(len(foreign), generator=g)[:k]] for _ in range(T)]).to(torch.int32)
    for t in range(T):
        if t % 5:                                                         # every fifth token keeps no local route at all
            ids[t, 0] = int(own[0])                                       # ONE expert in most tokens: more rows than one run holds
            if t % 3 == 0:
                ids[t, 1] = int(own[1 + t % (n - 1)])
    w = torch.rand((T, k), generator=g, dtype=torch.float32)
    h = (torch.randn((T, H), generator=g) * 0.5).to(torch.bfloat16)
    fields = {f: getattr(blk, f) for f in XA.FIELDS}
    ref_work = V.Exl3Work(T, k, H, I, "cpu")
    ref = V.layer_call(sim, ref_work, fields, g2l, h, ids, w, blk.codebook).clone()
    work = V.Exl3Work(T, k, H, I, "cpu", runs_for=n)
    for t in (work.xg, work.xu, work.yg, work.yu, work.hm, work.yd, work.out):
        t.fill_(float("nan"))                                              # nothing the grouped path reads may be left from before
    got = V.layer_call_runs(sim, work, fields, g2l, h, ids, w, blk.codebook).clone()
    assert torch.equal(got, ref), float((got - ref).abs().max())
    local = g2l[ids.long()]
    assert (T < 12 or int((local == 0).sum()) > 8) and int((local > 0).sum()) > 0, "the case must make an expert's rows longer than one run"
    f64 = XA.masked_moe(h.float(), blk, local, w, out_fp32=True).double()
    assert _rel(got, f64) < 2e-3 and bool((got[::5] == 0).all())
    # a shorter call uses the head of the same work area (the tail of a chunked prefill)
    got2 = V.layer_call_runs(sim, work, fields, g2l, h[:7], ids[:7], w[:7], blk.codebook).clone()
    ref2 = V.layer_call(sim, ref_work, fields, g2l, h[:7], ids[:7], w[:7], blk.codebook).clone()
    assert torch.equal(got2, ref2)
    with pytest.raises(V.Exl3KernelError, match="work area"):
        V.layer_call_runs(sim, work, fields, g2l, h, ids[:, :1], w, blk.codebook)


BUFFERS = ("xg", "xu", "yg", "yu", "hm", "yd")
#: what a start of a layer call reads of the work area and what it writes, in the order of the call
STARTS = ((("pre",), (), ("xg", "xu")), (("gemv", "gemv_runs", "gemv_fat"), ("xg", "xu"), ("yg", "yu")), (("mid", "mid1"), ("yg", "yu"), ("hm",)),
          (("gemv", "gemv_runs", "gemv_fat"), ("hm",), ("yd",)), (("post",), ("yd",), ()))


class _Spoils:
    """The simulation, but in front of every start all of the work area that this start does not read is filled with NaN: whoever is read already has to be free for the next one, and nobody may count on more."""

    def __init__(self, sim, work):
        self.sim, self.work, self.seen = sim, work, []

    def __getattr__(self, name):
        start = getattr(self.sim, name)

        def call(*a, **kw):
            names, reads, _writes = STARTS[len(self.seen)]
            assert name in names, (name, self.seen)
            self.seen.append(name)
            keep = {b: getattr(self.work, b).clone() for b in reads if getattr(self.work, b) is not None}
            self.work.steps.fill_(255)
            for b, was in keep.items():
                getattr(self.work, b).copy_(was)
            start(*a, **kw)
            for b, was in keep.items():                                    # (nobody writes where he reads: on a card the blocks of a start run side by side)
                assert torch.equal(getattr(self.work, b).contiguous().view(torch.uint8), was.view(torch.uint8)), (name, b)

        return call


@pytest.mark.parametrize("shards", [2, 1])
@pytest.mark.parametrize("rows", [0, 8, 32, 64])                            # (0 = a slot a run, the decode's way)
def test_a_buffer_takes_the_room_of_those_that_are_read_already(sim, shards, rows):
    H, I, T, k, n, E = 512, 256, 20, 4, 3, 6
    g = torch.Generator().manual_seed(50 + rows + shards)
    r16 = lambda *sh: torch.randint(-32768, 32768, sh, generator=g, dtype=torch.int32).to(torch.int16)   # noqa: E731
    f16 = lambda *sh: (torch.randn(sh, generator=g) * 0.25).to(torch.float16)                            # noqa: E731
    fields = {"w13": r16(n, shards, H // 16, I // 16, 64), "w2": r16(n, I // 16, H // 16, 64), "su13": f16(n, shards, H), "sv13": f16(n, shards, I), "su2": f16(n, I), "sv2": f16(n, H)}
    g2l = torch.full((E,), -1, dtype=torch.int32)
    g2l[torch.tensor([4, 0, 3])] = torch.arange(n, dtype=torch.int32)
    ids = torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(T)]).to(torch.int32)
    w, h = torch.rand((T, k), generator=g, dtype=torch.float32), (torch.randn((T, H), generator=g) * 0.5).to(torch.bfloat16)
    make = lambda: V.Exl3Work(T, k, H, I, "cpu", runs_for=n if rows else 0, shards=shards)   # noqa: E731
    call = lambda lib, work: (V.layer_call_runs if rows else V.layer_call)(lib, work, fields, g2l, h, ids, w, "mul1", clamp=4.0, **(dict(rows=rows) if rows else {})).clone()   # noqa: E731
    apart = make()
    for b in BUFFERS:                                                       # .. against buffers that share nothing
        if getattr(apart, b) is not None:
            setattr(apart, b, torch.zeros_like(getattr(apart, b)))
    want, work = call(sim, apart), make()
    spoils = _Spoils(sim, work)
    got = call(spoils, work)
    assert len(spoils.seen) == V.STARTS and torch.isfinite(got).all() and float(got.abs().max()) > 0.0
    assert torch.equal(got, want)


@pytest.mark.parametrize("H,I,shards", [(5120, 2304, 2), (512, 2560, 2), (4096, 6144, 1), (512, 4096, 1), (6144, 256, 1)])
def test_no_start_writes_where_it_reads(H, I, shards):
    """.. by the addresses, whichever of the pairs is the longest."""
    slots = 6
    size, at = V.step_layout(slots, H, I, shards)
    width = {"xg": 2 * H, "xu": 2 * H, "yg": 4 * I, "yu": 4 * I, "hm": 2 * I, "yd": 4 * H}
    assert set(at) == {b for b in BUFFERS if shards == 2 or b not in ("xu", "yu")}
    spans = {b: (a, a + slots * width[b]) for b, a in at.items()}
    assert all(0 <= a < b <= size and a % 256 == 0 for a, b in spans.values()) and max(b for _a, b in spans.values()) == size
    for _names, reads, writes in STARTS:
        live = sorted(spans[b] for b in reads + writes if b in spans)
        assert all(a[1] <= b[0] for a, b in zip(live, live[1:])), (_names, live)
    assert size < slots * sum(width[b] for b in at)


@pytest.mark.parametrize("shards", [2, 1])
@pytest.mark.parametrize("runs_for", [0, 5])
def test_what_is_booked_is_what_the_work_area_keeps(shards, runs_for):
    """Every tensor the class holds, a storage once: one more of them that nobody books, or a second room for a buffer, shows here."""
    T, k, H, I = 40, 3, 512, 256
    work = V.Exl3Work(T, k, H, I, "cpu", runs_for=runs_for, shards=shards)
    held = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in vars(work).values() if torch.is_tensor(t)}
    assert sum(held.values()) == V.work_bytes(T, k, H, I, runs_for=runs_for, shards=shards) == work.nbytes


def test_the_activation_limit_of_a_gated_expert(sim, monkeypatch):
    """DeepSeek V4 / V4.1 ``swiglu_limit``: silu(min(g, c)) * clip(u, -c, c), taken from the boot's expert kind; the inputs reach far beyond it."""
    from flliper.srt.expfmt import entry as EE
    from flliper.srt.expfmt.registry import ExpertKind

    blk = _arena(9, 3, 512, 384, 2.5, 2.5)
    free, ref_free, *_ = _call(sim, blk, 8, 4, 4, seed=5)
    assert _rel(free, ref_free) < 3e-3
    peak = max(float(abs(x).max()) for s in range(3) for x in XA.slot_weights(blk, s)[:2])
    kind = ExpertKind(clamp=0.02 * peak)
    monkeypatch.setattr(EE, "current_kind", lambda: kind)
    out, ref, *_ = _call(sim, blk, 8, 4, 4, seed=5)
    assert _rel(out, ref) < 3e-3 and _rel(out, ref_free) > 0.1


def test_a_half_step_exists_with_mul1_only(sim):
    blk = _arena(9, 2, 512, 256, 2.5, 2.5, "mcg")
    work = V.Exl3Work(1, 2, 512, 256, "cpu")
    with pytest.raises(V.Exl3KernelError, match="refused the call"):
        V.layer_call(sim, work, {f: getattr(blk, f) for f in XA.FIELDS}, torch.zeros(4, dtype=torch.int32), torch.zeros((1, 512), dtype=torch.bfloat16),
                     torch.zeros((1, 2), dtype=torch.int32), torch.ones((1, 2)), "mcg")
    with pytest.raises(V.Exl3KernelError, match="half bit"):
        V.half_bits(2.25)


def test_what_the_kernels_do_not_compute_is_refused_by_name(sim):
    blk = _arena(1, 2, 512, 256, 4, 4)
    fields = {f: getattr(blk, f) for f in XA.FIELDS}
    assert V.check_fields(fields, 512, 256) == {"slots": 2, "k13": 4, "k2": 4, "shards": 2}
    six = _arena(1, 2, 512, 256, 6, 4)
    with pytest.raises(V.Exl3KernelError, match="K 6 / 4"):
        V.check_fields({f: getattr(six, f) for f in XA.FIELDS}, 512, 256)
    bad = dict(fields)
    bad["w2"] = torch.zeros((2, 16, 32, 60), dtype=torch.int16)
    with pytest.raises(V.Exl3KernelError, match="half steps"):
        V.check_fields(bad, 512, 256)
    bad = dict(fields)
    bad["su13"] = fields["su13"].float()
    with pytest.raises(V.Exl3KernelError, match="su13"):
        V.check_fields(bad, 512, 256)
    bad = dict(fields)
    bad["sv2"] = torch.zeros((2, 1024), dtype=torch.float16)[:, ::2]
    with pytest.raises(V.Exl3KernelError, match="not contiguous"):
        V.check_fields(bad, 512, 256)
    with pytest.raises(V.Exl3KernelError, match="missing"):
        V.check_fields({"w13": fields["w13"]}, 512, 256)
    with pytest.raises(V.Exl3KernelError, match="multiples of 128"):
        V.check_fields(fields, 500, 256)
    with pytest.raises(V.Exl3KernelError, match="blockIdx.y"):
        V.Exl3Work(4000, 10, 512, 256, "cpu")
    work = V.Exl3Work(1, 2, 512, 256, "cpu")
    g2l = torch.zeros(4, dtype=torch.int32)
    h, ids, w = torch.zeros((1, 512), dtype=torch.bfloat16), torch.zeros((1, 2), dtype=torch.int32), torch.ones((1, 2))
    with pytest.raises(V.Exl3KernelError, match="dtypes"):
        V.layer_call(sim, work, fields, g2l, h.float(), ids, w, "mul1")
    with pytest.raises(V.Exl3KernelError, match="work area"):
        V.layer_call(sim, work, fields, g2l, h, torch.zeros((2, 2), dtype=torch.int32), w, "mul1")
    with pytest.raises(V.Exl3KernelError, match="3inst"):
        V.layer_call(sim, work, fields, g2l, h, ids, w, "3inst")


def test_the_device_source_compiles_for_sm70_with_the_v100_libraries_flags(tmp_path):
    from flliper.srt.layers.moe import formhp_v100_launch as LM

    nvcc = next((p for p in (LM.NVCC_DEFAULT, "/usr/local/cuda/bin/nvcc", shutil.which("nvcc") or "") if p and os.path.exists(p)), None)
    if nvcc is None:
        pytest.skip("no nvcc on this host")
    out = str(tmp_path / "libformhp_v100_exl3.so")
    r = subprocess.run([nvcc, *LM.NVCC_FLAGS, V.SRC, "-o", out], capture_output=True, text=True)
    if r.returncode and "sm_70" in (r.stderr + r.stdout) and "not supported" in (r.stderr + r.stdout).lower():
        pytest.skip("this nvcc no longer targets sm_70")
    assert r.returncode == 0, (r.stderr or r.stdout)[-2000:]
    sym = subprocess.run(["nm", "-D", out], capture_output=True, text=True).stdout
    for name in ("abi", "pre", "gemv", "gemv_runs", "mid", "post"):
        assert f" T formhp_v100_exl3_{name}" in sym, name
