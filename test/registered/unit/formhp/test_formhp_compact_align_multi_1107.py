# SPDX-License-Identifier: Apache-2.0
"""formhp-detalign-1031 kernels kept by formhp-p3-1107: the keep_dead / multi-CTA ``compact_align`` Triton programs (the deterministic ``moe_align_block_size_det`` wrapper and its switch are REMOVED, no determinism). Former header: a deterministic ``moe_align_block_size`` for every Marlin MoE chain of Form B (CPU only: the Triton program under
TRITON_INTERPRET=1, the sm_120 / sm_86 compile in a subprocess without the interpreter).

Why. The sgl-kernel align (> 64 buckets) places the lanes of an expert with ``atomicAdd`` (count_and_sort_expert_tokens_kernel): the order
inside an expert's region changes from launch to launch. Marlin cuts the k loop by the BLOCK's rank among the valid blocks, so a token that
lands in an expert's second block one launch and its first the next gets another fp32 summation order -- other bf16 bits, greedy decoding is
not reproducible (the coherence gate's "2 variants out of 3"). ``moe_align_block_size_det`` is the drop-in with the lanes of an expert in
ascending order.

Pinned:
  * the semantics against a python-loop model of the in-tree align (``num_experts + 1`` buckets, -1 = bucket 0 -> expert id -1 blocks):
    the same lanes per expert, the same padding, the same expert_ids / num_tokens_post_padded, the same sentinel; only the ORDER is fixed;
  * N repeated launches on an expert with more lanes than ``block_size_m`` give the same bits, and an input permutation (another token
    holding the expert's lanes) gives exactly the canonical layout of THAT input -- while the atomics model gives several layouts;
  * Triton program == torch reference == loop model for ``keep_dead`` as for the compact form (integer arithmetic, every shape grid);
  * (the chains with a rank-dependent stand-in Marlin: test_formhp_detalign_chains_1031.py);
  * dispatch: default ON, the switch, the lane limit, the capture rule (a variant never launched eagerly is not compiled inside a capture);
  * the Triton program compiles for sm_120 and sm_86 in every variant the wrapper launches (subprocess, no interpreter).
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

import flliper.srt.layers.moe.formhp_compact_align as CA  # noqa: E402
from flliper.srt.layers.moe import fused_moe_triton as pkg  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=90, suite="base-a-test-cpu")

_PY = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "python"))


# --------------------------------------------------------------------------------------------------------------------------
# models of the two aligns (python loops)
# --------------------------------------------------------------------------------------------------------------------------
def sgl_model(ids: torch.Tensor, bs: int, num_experts: int, order=None):
    """The in-tree align's structure: ``num_experts + 1`` buckets (id + 1), bucket 0 = the -1 lanes, every bucket padded to a block
    multiple with the sentinel ``numel``, expert_ids = bucket - 1. ``order`` (a callable list -> list) shuffles the lanes of a bucket:
    the atomics model (the real kernel's order is the arrival order of the threads). Without it: ascending (the deterministic form)."""
    flat = ids.reshape(-1).tolist()
    n = len(flat)
    nb = num_experts + 1
    pad = n * bs if n < nb else n + nb * (bs - 1)
    sorted_ids = [n] * pad
    expert_ids = []
    pos = 0
    for b in range(nb):
        lanes = [i for i, x in enumerate(flat) if x + 1 == b]
        if not lanes:
            continue
        if order is not None:
            lanes = order(lanes)
        k = (len(lanes) + bs - 1) // bs
        sorted_ids[pos:pos + len(lanes)] = lanes
        expert_ids += [b - 1] * k
        pos += k * bs
    return sorted_ids, expert_ids, pos


def same3(a, b):
    return len(a) == len(b) == 3 and all(x.dtype == y.dtype and x.shape == y.shape and torch.equal(x, y) for x, y in zip(a, b))


def _ids(t, k, s, seed, dead=0.35):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, s, (t, k), generator=g, dtype=torch.int32)
    ids[torch.rand(t, k, generator=g) < dead] = -1
    return ids


def _hot(t, k, s, hot_slot, hot_lanes, seed):
    """An expert with ``hot_lanes`` lanes (more than one block) among ordinary lanes, dead lanes mixed in."""
    ids = _ids(t, k, s, seed)
    flat = ids.reshape(-1)
    pos = torch.randperm(flat.numel(), generator=torch.Generator().manual_seed(seed + 1))[:hot_lanes]
    flat[pos] = hot_slot
    return flat.reshape(t, k)


# --------------------------------------------------------------------------------------------------------------------------
# semantics against the in-tree align
# --------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("t,k", [(1, 10), (4, 10), (9, 3), (17, 10), (48, 10)])
@pytest.mark.parametrize("bs", [8, 16, 64])
@pytest.mark.parametrize("s", [3, 92, 134])
def test_keep_dead_triton_equals_reference_and_the_sgl_structure(t, k, bs, s):
    for seed, dead in ((1, 0.0), (2, 0.4), (3, 1.0)):
        ids = _ids(t, k, s, seed * 100 + t + bs + s, dead)
        a = CA.compact_align_triton(ids, bs, s, keep_dead=True)
        assert same3(a, CA.compact_align_reference(ids, bs, s, keep_dead=True))
        srt, eid, total = sgl_model(ids, bs, s)
        assert int(a[2]) == total
        assert a[0][:total].tolist() == srt[:total], "same lanes per expert, same padding, ascending order inside an expert"
        assert a[1][: total // bs].tolist() == eid
        assert (a[0][total:] == t * k).all(), "the tail is the sentinel (numel)"
        assert a[0].numel() <= -(-len(srt) // bs) * bs, "never longer than the in-tree align's static length (up to the block multiple)"
        assert a[0].numel() % bs == 0 and a[1].numel() == a[0].numel() // bs


def test_sets_per_expert_and_padding_equal_the_atomics_model_in_every_order():
    ids = _hot(12, 10, 40, 7, 30, 5)
    bs, s = 8, 40
    det = CA.compact_align_reference(ids, bs, s, keep_dead=True)
    g = torch.Generator().manual_seed(9)
    for _ in range(8):
        atomics = sgl_model(ids, bs, s, order=lambda lanes: [lanes[i] for i in torch.randperm(len(lanes), generator=g).tolist()])
        total = atomics[2]
        assert int(det[2]) == total and det[1][: total // bs].tolist() == atomics[1]
        # block by block: the same set of lanes in each block's expert region (the order inside a REGION is what the atomics change; the
        # region = all blocks of one expert), padding included
        pos = 0
        for e in sorted(set(atomics[1])):
            nblk = atomics[1].count(e)
            lo, hi = pos, pos + nblk * bs
            assert sorted(det[0][lo:hi].tolist()) == sorted(atomics[0][lo:hi]), e
            pos = hi


def test_hot_expert_is_run_to_run_identical_and_follows_the_input_permutation():
    """> block_size_m lanes on one expert (30 lanes, blocks of 8): N launches, and shuffled inputs, always the canonical layout of the input."""
    bs, s = 8, 40
    base = _hot(12, 10, s, 7, 30, 5)
    first = CA.compact_align_triton(base, bs, s, keep_dead=True)
    for _ in range(12):
        assert same3(CA.compact_align_triton(base, bs, s, keep_dead=True), first)
    g = torch.Generator().manual_seed(21)
    for _ in range(10):
        perm = torch.randperm(base.numel(), generator=g)
        mixed = base.reshape(-1)[perm].reshape(base.shape).contiguous()  # another arrival order of the same multiset of lanes
        out = CA.compact_align_triton(mixed, bs, s, keep_dead=True)
        srt, eid, total = sgl_model(mixed, bs, s)
        assert int(out[2]) == total and out[0][:total].tolist() == srt[:total] and out[1][: total // bs].tolist() == eid
        # inside the hot expert: strictly ascending lane ids (padding sentinel last), whatever the input order was
        b0 = eid.index(7) * bs
        region = [x for x in out[0][b0:b0 + eid.count(7) * bs].tolist() if x < mixed.numel()]
        assert region == sorted(region) and len(region) == int((mixed == 7).sum()) >= 30


def test_the_atomics_model_has_several_layouts_the_deterministic_one_has_one():
    """The red form: the model of the sgl align gives different sorted_token_ids launch to launch on the same input."""
    bs, s = 8, 40
    ids = _hot(12, 10, s, 7, 30, 5)
    g = torch.Generator().manual_seed(3)
    shuffle = lambda lanes: [lanes[i] for i in torch.randperm(len(lanes), generator=g).tolist()]  # noqa: E731
    atomics = {tuple(sgl_model(ids, bs, s, order=shuffle)[0]) for _ in range(20)}
    det = {tuple(CA.compact_align_triton(ids, bs, s, keep_dead=True)[0].tolist()) for _ in range(20)}
    assert len(atomics) > 1 and len(det) == 1


def test_a_lane_changes_block_only_in_the_atomics_model():
    """The block of a lane: the deterministic form fixes it (lane rank // block_size); the atomics model moves lanes between blocks."""
    bs, s = 8, 40
    ids = _hot(12, 10, s, 7, 30, 5)
    srt, eid, total = sgl_model(ids, bs, s)
    blk = {lane: i // bs for i, lane in enumerate(srt[:total]) if lane < ids.numel()}
    hot_lanes = [i for i, x in enumerate(ids.reshape(-1).tolist()) if x == 7]
    first_blk = eid.index(7)
    for r, lane in enumerate(hot_lanes):
        assert blk[lane] == first_blk + r // bs
    g = torch.Generator().manual_seed(1)
    moved = 0
    for _ in range(10):
        a = sgl_model(ids, bs, s, order=lambda lanes: [lanes[i] for i in torch.randperm(len(lanes), generator=g).tolist()])
        moved += sum(1 for lane in hot_lanes if a[0].index(lane) // bs != blk[lane])
    assert moved > 0


def test_out_of_range_ids_int64_noncontiguous_and_degenerate_shapes():
    g = torch.Generator().manual_seed(5)
    ids = torch.randint(-4, 100, (12, 7), generator=g)  # ids < -1 and >= S are dropped (the sgl op would write out of bounds)
    a = CA.compact_align_triton(ids, 16, 92, keep_dead=True)
    assert same3(a, CA.compact_align_reference(ids, 16, 92, keep_dead=True))
    kept = torch.where((ids >= -1) & (ids < 92), ids, torch.full_like(ids, 10**6))  # dropped lanes: an id no bucket takes
    srt, eid, total = sgl_model(kept, 16, 92)
    assert int(a[2]) == total and a[0][:total].tolist() == srt[:total] and a[1][: total // 16].tolist() == eid
    wide = torch.randint(-1, 20, (12, 14), generator=g).to(torch.int32)
    view = wide[:, ::2]
    assert not view.is_contiguous()
    assert same3(CA.compact_align_triton(view, 8, 20, keep_dead=True), CA.compact_align_reference(view.contiguous(), 8, 20, keep_dead=True))
    for ids1 in (torch.tensor([[5]], dtype=torch.int32), torch.tensor([[-1]], dtype=torch.int32), torch.zeros((0, 4), dtype=torch.int32)):
        assert same3(CA.compact_align_triton(ids1, 8, 6, keep_dead=True), CA.compact_align_reference(ids1, 8, 6, keep_dead=True))
    alldead = CA.compact_align_triton(torch.full((6, 4), -1, dtype=torch.int32), 8, 10, keep_dead=True)
    assert int(alldead[2]) == 24 and (alldead[1][:3] == -1).all(), "all lanes dead: three blocks of expert -1, as the sgl align"
    # the compact form (no dead blocks) is unchanged: id -1 gets no block
    c = CA.compact_align_triton(torch.full((6, 4), -1, dtype=torch.int32), 8, 10)
    assert int(c[2]) == 0


def test_rank_pass_matches_the_old_lower_triangle_form_on_big_hot_windows():
    """The reworked rank pass (running cursor + in-chunk compare) against the reference on the shapes that cross many lane chunks."""
    g = torch.Generator().manual_seed(77)
    for t, k, bs, s in [(48, 10, 8, 134), (64, 10, 64, 134), (32, 10, 16, 92), (64, 8, 32, 255), (100, 10, 8, 134)]:
        ids = torch.randint(0, s, (t, k), generator=g).to(torch.int32)
        ids = torch.where(torch.rand(t, k, generator=g) < 0.4, torch.full_like(ids, -1), ids)
        hot = torch.rand(t, k, generator=g) < 0.3
        ids = torch.where(hot, torch.full_like(ids, 3), ids)  # a hot expert crossing several chunks and blocks
        for keep in (False, True):
            assert same3(CA.compact_align_triton(ids, bs, s, keep_dead=keep), CA.compact_align_reference(ids, bs, s, keep_dead=keep)), (t, k, bs, s, keep)


# --------------------------------------------------------------------------------------------------------------------------
# dispatch
# --------------------------------------------------------------------------------------------------------------------------






# --------------------------------------------------------------------------------------------------------------------------
# sm_120 / sm_86 compile (subprocess, no interpreter, no card)
# --------------------------------------------------------------------------------------------------------------------------
def _compile_in_subprocess(cc: int) -> str:
    code = textwrap.dedent(
        f"""
        import os
        os.environ.pop("TRITON_INTERPRET", None)
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        import torch
        import flliper.srt.layers.moe.formhp_compact_align as CA
        from flliper.test.triton_compile_check import capture, compile_all
        with capture(CA, "_compact_align_kernel") as rec:
            # every (block size, bucket count, keep_dead, id dtype) the wrappers launch: the real wrapper, the launch is recorded
            for keep in (False, True):
                for bs in (8, 16, 48, 64):
                    for s in (1, 134, 255, 511):
                        if CA.triton_supported(s, keep):
                            CA.compact_align_triton(torch.zeros((4, 10), dtype=torch.int32), bs, s, keep_dead=keep)
                CA.compact_align_triton(torch.zeros((4, 10), dtype=torch.int64), 8, 134, keep_dead=keep)
        print("LAUNCHES", len(rec))
        res = compile_all(rec, cc={cc})
        bad = [(v, e) for v, e in res if e]
        print("COMPILED", len(res), "FAILED", len(bad))
        for v, e in bad[:5]:
            print("ERR", v, e)
        """
    )
    env = dict(os.environ, PYTHONPATH=_PY, CUDA_VISIBLE_DEVICES="")
    env.pop("TRITON_INTERPRET", None)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=1500)
    return r.stdout + r.stderr


@pytest.mark.parametrize("cc", [120, 86])
def test_the_align_kernel_compiles_for_the_card(cc):
    out = _compile_in_subprocess(cc)
    launches = int(out.split("LAUNCHES")[1].split()[0])
    assert launches >= 30, out[-1500:]  # the recorder saw the wrapper's real launches (not 0)
    assert "FAILED 0" in out, out[-3000:]




# --------------------------------------------------------------------------------------------------------------------------
# formhp-detalign-1031 (2/2): the multi-CTA counting sort (prefill lanes, decode T ~ 48 on the 3080)
# --------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("keep", [False, True])
@pytest.mark.parametrize("bs,s,ch", [(8, 40, 16), (16, 134, 32), (64, 92, 64), (8, 255, 24)])
def test_multi_cta_equals_the_one_program_form_and_the_reference(bs, s, ch, keep):
    g = torch.Generator().manual_seed(bs * 1000 + s + ch)
    for t, k, dead, hot in ((7, 10, 0.3, False), (23, 10, 0.4, True), (30, 10, 1.0, False), (30, 10, 0.0, True)):
        ids = torch.randint(0, s, (t, k), generator=g).to(torch.int32)
        ids = torch.where(torch.rand(t, k, generator=g) < dead, torch.full_like(ids, -1), ids)
        if hot:   # one expert crossing several chunks and several blocks
            ids = torch.where(torch.rand(t, k, generator=g) < 0.35, torch.full_like(ids, 3), ids)
        multi = CA.compact_align_triton(ids, bs, s, keep_dead=keep, multi=ch)
        assert same3(multi, CA.compact_align_triton(ids, bs, s, keep_dead=keep, multi=0)), (t, k, dead, hot)
        assert same3(multi, CA.compact_align_reference(ids, bs, s, keep_dead=keep)), (t, k, dead, hot)


def test_multi_cta_matches_the_sgl_structure_model_and_is_run_to_run_identical():
    bs, s = 8, 40
    ids = _hot(40, 10, s, 7, 120, 5)   # 400 lanes, a hot expert of > 120 lanes over many chunks of 32
    first = CA.compact_align_triton(ids, bs, s, keep_dead=True, multi=32)
    for _ in range(6):
        assert same3(CA.compact_align_triton(ids, bs, s, keep_dead=True, multi=32), first)
    srt, eid, total = sgl_model(ids, bs, s)
    assert int(first[2]) == total and first[0][:total].tolist() == srt[:total] and first[1][: total // bs].tolist() == eid
    assert (first[0][total:] == ids.numel()).all()
    # chunk sizes do not change a single bit (the chunking is a schedule, not a semantic)
    for ch in (8, 16, 64, 400, 512):
        assert same3(CA.compact_align_triton(ids, bs, s, keep_dead=True, multi=ch), first), ch


def test_default_plan_threshold_and_lane_limit(monkeypatch):
    monkeypatch.delenv(CA.MULTI_MIN_LANES_ENV, raising=False)
    assert CA.multi_min_lanes() == CA.MULTI_MIN_LANES == 192   # formhp-alignband-1101 (was 2048)
    assert CA.multi_plan(80, 256, 16) is None and CA.multi_plan(160, 256, 16) is None and CA.multi_plan(192, 256, 16) is None   # bs1 / bs2 windows stay one program
    assert CA.multi_plan(480, 256, 16) == (64, 8)   # formhp-alignband-1101: the bs6 verify window (T=48, k=10) is split over 8 CTAs of 64 lanes
    assert CA.multi_plan(2049, 256, 16) == (64, 33) and CA.multi_plan(20480, 256, 16) == (512, 40)  # a prefill chunk of ~2 k rows
    assert CA.multi_plan(100_000, 256, 16) == (512, 196)
    assert CA.multi_plan(CA.MAX_TRITON_LANES, 256, 16)[1] <= CA.MULTI_MAX_CHUNKS
    monkeypatch.setenv(CA.MULTI_MIN_LANES_ENV, "0")
    assert CA.multi_plan(5, 64, 8) is not None
    monkeypatch.setenv(CA.MULTI_MIN_LANES_ENV, "100000")
    assert CA.multi_plan(5000, 64, 8) is None
    monkeypatch.setenv(CA.MULTI_MIN_LANES_ENV, "junk")
    assert CA.multi_min_lanes() == 192






def test_multi_cta_kernels_compile_for_the_card():
    """sm_120 and sm_86, no interpreter: the three kernels over every shape class (SP 64 / 256 / 512, chunk 64 / 256 / 512, few and many chunks,
    keep_dead on / off, int32 / int64 ids); cuobjdump must show no local memory (no spill)."""
    code = textwrap.dedent("""
        import os, shutil, subprocess, tempfile
        os.environ.pop("TRITON_INTERPRET", None); os.environ["CUDA_VISIBLE_DEVICES"] = ""
        import torch, triton
        from triton.backends.compiler import GPUTarget
        from triton.compiler import ASTSource
        import flliper.srt.layers.moe.formhp_compact_align as CA
        from flliper.test.triton_compile_check import capture, _signature
        import contextlib
        recs = []
        with contextlib.ExitStack() as stack:
            recorders = [stack.enter_context(capture(CA, name)) for name in ("_align_hist_kernel", "_align_scan_kernel", "_align_scatter_kernel")]
            for keep in (False, True):
                for bs in (8, 64):
                    for s, n in ((40, 3000), (134, 4800), (134, 20480), (255, 100000), (511, 60000)):
                        if CA.triton_supported(s, keep):
                            CA.compact_align_triton(torch.zeros(n, dtype=torch.int32), bs, s, keep_dead=keep)
            CA.compact_align_triton(torch.zeros(4800, dtype=torch.int64), 8, 134, keep_dead=True)
            CA.compact_align_triton(torch.zeros(480, dtype=torch.int32), 8, 134, keep_dead=True, multi=64)   # the small-chunk shape
        for r in recorders:
            recs += r
        print("LAUNCHES", len(recs))
        for cc in (120, 86):
            seen, bad, spills = set(), [], 0
            for ln in recs:
                sig, cx, attrs, options, key = _signature(ln)
                tag = (ln.fn.__name__, key)
                if tag in seen:
                    continue
                seen.add(tag)
                try:
                    k = triton.compile(ASTSource(fn=ln.fn, signature=sig, constexprs=cx, attrs=attrs), target=GPUTarget("cuda", cc, 32), options=options)
                    with tempfile.NamedTemporaryFile(suffix=".cubin", delete=False) as f:
                        f.write(k.asm["cubin"]); path = f.name
                    out = subprocess.run([shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump", "--dump-resource-usage", path], capture_output=True, text=True).stdout
                    os.unlink(path)
                    if "LOCAL:0" not in out.replace(" ", ""):
                        spills += 1
                except Exception as exc:
                    bad.append((tag[0], str(exc)[:200]))
            print("CC", cc, "VARIANTS", len(seen), "FAILED", len(bad), "LOCAL_SPILL", spills)
            for b in bad[:3]:
                print("ERR", b)
    """)
    env = dict(os.environ, PYTHONPATH=_PY, CUDA_VISIBLE_DEVICES="")
    env.pop("TRITON_INTERPRET", None)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=1800)
    out = r.stdout + r.stderr
    assert int(out.split("LAUNCHES")[1].split()[0]) >= 60, out[-1500:]
    for cc in (120, 86):
        line = [l for l in out.splitlines() if l.startswith(f"CC {cc} ")]
        assert line and "FAILED 0" in line[0] and "LOCAL_SPILL 0" in line[0], out[-2500:]


# --------------------------------------------------------------------------------------------------------------------------
# formhp-detalign-1031 (2/2): the GGUF MoE-MMQ paths use the same deterministic align
# --------------------------------------------------------------------------------------------------------------------------


