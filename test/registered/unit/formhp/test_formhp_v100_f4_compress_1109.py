"""v100rest-1109: the F4 key compression of the V100 stage (torch form) against the HOST's own code, by TOLERANCE (never bit equality).

The host's compression chain (qsa_indexer.QSAIndexer._compress_planned_groups, eager form): ``average_pool_qsa_keys`` (fp32 mean of the group's
``ratio`` raw keys, CAST BACK to the key dtype = ``index_state_dtype``) -> ``normalize_compressed_keys`` (``k_layernorm`` = GemmaRMSNorm, effective
weight ``1 + w``, then the attention's own RoPE at the position of the FIRST member of the group) -> stored at compressed cell ``pos // ratio``.

The V100 stage's torch form (``formhp_pf2b_compute_1cat.compress_group_keys`` + ``group_store_locs``) keeps the fp32 mean (no cast back before the norm)
and applies its own RoPE: a KNOWN, allowed difference (<= 1 ulp of the key dtype before the norm) that the tolerance below must contain.

Reference and function under test are SEPARATED: ``host_reference`` is the only place that touches the host code; ``COMPRESS`` is the function
under test (the same signature a later 1Cat kernel replacement must serve): swap ``COMPRESS`` / ``STORE_LOCS`` and every case runs unchanged.
"""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys
import types
from unittest.mock import patch

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

pytest.importorskip("triton", reason="the host's qsa kernel module imports triton at module level")

from flliper.srt.layers.attention.qsa.kernel import average_pool_qsa_keys  # noqa: E402
from flliper.srt.layers.attention.qsa.qsa_indexer import QSAIndexer  # noqa: E402
from flliper.srt import formhp_pf2b_compute_1cat as VS  # noqa: E402
from flliper.srt.layers.rotary_embedding.mrope import MRotaryEmbedding  # noqa: E402
from flliper.srt.server_args import ServerArgs, set_global_server_args_for_scheduler  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")



@pytest.fixture(autouse=True)
def _host_context():
    """MRotaryEmbedding reads the exec config bag at init (``get_server_args``) and the CPU switch of the rotary base: the bare pytest process gets both
    (the same two lines test_mrope_axis_map_34446 uses)."""
    with patch("flliper.srt.layers.rotary_embedding.base._is_cpu", True):
        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))
        torch.manual_seed(0)
        yield


HEAD_DIM = 128
RATIO = 4
HIDDEN = 64
EPS = 1e-6
ROPE_BASE = 1.0e6

#: the function under test and its store-location helper (the seam a 1Cat kernel replaces)
COMPRESS = VS.compress_group_keys
STORE_LOCS = VS.group_store_locs

#: tolerance per key dtype: fp32 is the same arithmetic up to the cast-back; fp16 contains the host's cast of the fp32 mean to fp16 before the norm
#: (relative 2^-11 on the mean, carried through the norm) plus the fp16 rounding of the stored result
TOL = {torch.float32: dict(atol=2e-5, rtol=2e-5), torch.float16: dict(atol=4e-3, rtol=4e-3)}


def _host_indexer(dtype, rotary_dim=HEAD_DIM):
    cfg = types.SimpleNamespace(indexer_n_heads=4, indexer_kv_heads=1, indexer_head_dim=HEAD_DIM, indexer_budget=2048, indexer_compress_ratio=RATIO,
                                hidden_size=HIDDEN, rms_norm_eps=EPS)
    rotary = MRotaryEmbedding(head_size=HEAD_DIM, rotary_dim=rotary_dim, max_position_embeddings=4096, base=ROPE_BASE, is_neox_style=True,
                              dtype=dtype, mrope_section=None, mrope_interleaved=False)
    prev = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        idx = QSAIndexer(cfg, layer_id=0, quant_config=None, rotary_emb=rotary)
    finally:
        torch.set_default_dtype(prev)
    return idx


def _k_weight(idx, dtype, seed):
    g = torch.Generator().manual_seed(seed)
    w = (torch.randn(HEAD_DIM, generator=g) * 0.1).to(dtype)
    with torch.no_grad():
        idx.k_layernorm._weight_loader(idx.k_layernorm.weight, w)
    return w


def host_reference(idx, raw_keys: torch.Tensor, pos0: int, n_groups: int) -> torch.Tensor:
    """The HOST's compressed keys of ``n_groups`` complete groups starting at ``pos0`` (a multiple of RATIO): [n_groups, HEAD_DIM] in the key
    dtype, exactly the eager chain of ``_compress_planned_groups`` (pool -> normalize_compressed_keys at the first member's position)."""
    groups = raw_keys[: n_groups * RATIO].view(n_groups, RATIO, 1, HEAD_DIM)
    pooled = average_pool_qsa_keys(groups)                                           # fp32 mean, cast back to the key dtype
    first_pos = torch.arange(n_groups, dtype=torch.long) * RATIO + pos0              # rope position of each group's first member
    return idx.normalize_compressed_keys(pooled, first_pos).reshape(n_groups, HEAD_DIM)


def stage_compress(raw_keys, pos, k_weight_raw, dtype):
    """The function under test, fed the way the stage feeds it: effective weight 1 + w in the compute dtype, inv_freq of the attention RoPE."""
    inv = 1.0 / (ROPE_BASE ** (torch.arange(0, HEAD_DIM, 2, dtype=torch.float32) / HEAD_DIM))
    w_eff = (1.0 + k_weight_raw.float()).to(dtype)
    return COMPRESS(raw_keys, pos, w_eff, inv, HEAD_DIM, EPS, RATIO)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16], ids=["fp32", "fp16"])
@pytest.mark.parametrize("pos0", [0, 8, 3000])
@pytest.mark.parametrize("length", [4, 8, 16, 64, 5, 7, 10, 13, 3, 1, 22], ids=lambda n: f"len{n}")
def test_stage_compression_matches_the_host_code_within_tolerance(dtype, pos0, length):
    idx = _host_indexer(dtype)
    wraw = _k_weight(idx, dtype, seed=length * 7 + pos0)
    g = torch.Generator().manual_seed(1000 + length + pos0)
    raw = (torch.randn(length, HEAD_DIM, generator=g) * 1.5).to(dtype)              # the segment's raw index keys (idx_proj output, k part)
    pos = torch.arange(pos0, pos0 + length, dtype=torch.int64)
    n_groups = length // RATIO                                                       # complete groups inside the segment; an open tail group is not stored
    got_rows = stage_compress(raw, pos, wraw, dtype).to(dtype)                       # [W, HEAD_DIM]: row i = the group STARTING at row i

    cell0, scratch = 1000, 999999
    locs = STORE_LOCS(pos, pos0 + length, RATIO, cell0, scratch)
    starts = (locs != scratch).nonzero().flatten().tolist()
    assert starts == [RATIO * k for k in range(n_groups)], "a complete group is stored at its START row, an open tail group writes scratch"
    assert [int(locs[r]) for r in starts] == [cell0 + (pos0 + r) // RATIO for r in starts], "storage cell = pos // ratio"
    if n_groups == 0:
        assert bool((locs == scratch).all())
        return
    want = host_reference(idx, raw, pos0, n_groups)
    got = got_rows[starts]
    torch.testing.assert_close(got.float(), want.float(), **TOL[dtype])
    # the RoPE position matters: the same keys at another start position must NOT agree (the test would pass a position-blind implementation)
    if pos0 == 0:
        other = host_reference(idx, raw, 4, n_groups)
        assert not torch.allclose(got.float(), other.float(), **TOL[dtype])


def test_the_known_difference_the_host_casts_the_mean_back_before_the_norm_is_inside_the_tolerance():
    """Isolate the allowed deviation: the host's pool casts the fp32 mean to fp16 BEFORE the norm, the stage keeps fp32. Large-magnitude keys make
    the cast visible (measured: up to 1 fp16 ulp, 0.0039 at |x| ~ 4); the gap to the host must stay inside the fp16 tolerance. Bit equality is
    NOT a goal and is not asserted."""
    dtype = torch.float16
    idx = _host_indexer(dtype)
    wraw = _k_weight(idx, dtype, seed=5)
    g = torch.Generator().manual_seed(77)
    raw = (torch.randn(64, HEAD_DIM, generator=g) * 40.0).to(dtype)
    pos = torch.arange(0, 64, dtype=torch.int64)
    got = stage_compress(raw, pos, wraw, dtype).to(dtype)[::RATIO]
    want = host_reference(idx, raw, 0, 16)
    gap = (got.float() - want.float()).abs().max().item()
    assert gap <= TOL[dtype]["atol"] + TOL[dtype]["rtol"] * want.float().abs().max().item(), gap


@pytest.mark.parametrize("length", [4, 6, 9])
def test_an_open_tail_group_writes_scratch_and_never_a_real_cell(length):
    pos = torch.arange(8, 8 + length, dtype=torch.int64)
    locs = STORE_LOCS(pos, 8 + length, RATIO, 100, -1)
    complete = length // RATIO
    assert int((locs != -1).sum()) == complete
    assert all(int(l) == 100 + (8 + r) // RATIO for r, l in enumerate(locs.tolist()) if l != -1)


# =====================================================================================================================================
# v100qsa-1109: the SAME reference, three functions under test
#   torch_f4            the torch rebuild (compress_group_keys + idx_loc) -- the named fallback
#   pre_indexer_emul    a torch emulation of the wheel kernel's METADATA semantics: it reads k_work / ck_end / ks_slot / cu / pos out of the REAL
#                       Meta.image and does mean -> fp16 -> norm(raw w + 1) -> RoPE(table at the FIRST position) -> store at the group's LAST-row cell
#   pre_indexer_triton  the real 1Cat kernel (vendored verbatim under fixtures_v100qsa/), TRITON_INTERPRET=1 on the CPU in a subprocess
# Criterion for all: per cell rel_l2 <= 2e-2 and cos >= 0.999 against the host code; the written cells ARE the complete groups and nothing else.
# NEVER bit equality. The key rotation is on rotary_dim = idx_dim / 2 = 64 dims (the NF indexer; the kernel rotates D / 2).
# =====================================================================================================================================
HOST_RD = 64
FIXTURES = pathlib.Path(__file__).parent / "fixtures_v100qsa"

#: (pos0, length) per request of one block; every pos0 is on the QSA grain (micro-batches are cut there)
SCENARIOS = {
    "one-aligned": [(0, 16)],
    "open-tail-1": [(0, 13)],
    "no-group": [(0, 3)],
    "prefix-two-reqs": [(8, 22), (0, 4)],
    "three-reqs": [(16, 6), (0, 9), (40, 8)],
}


def _scenario(segs, seed=3):
    from flliper.srt import formhp_pf2b_compute_1cat as VS_

    reqs = [(i, p0, ln) for i, (p0, ln) in enumerate(segs)]
    pages = VS_.Pages(reqs, VS_.G)
    W, n = sum(ln for _p, ln in segs), len(segs)
    m = VS_.Meta(W, n, ppr=pages.ppr, ippr=pages.ippr, dev="cpu", pin=False, ring=1)
    vs, st = [], 0
    for i, (p0, ln) in enumerate(segs):
        vs.append(VS_.Seg(req=i, start=st, length=ln, prefix=p0, pos0=p0))
        st += ln
    img = m.image(VS_.Block(seq=0, pass_no=0, row0=0, rows=W, layer0=0, layer1=1, segs=tuple(vs)), 0, pages)
    v = {nm: m._view(img, nm).clone() for nm in m.spans}
    g = torch.Generator().manual_seed(seed)
    return dict(pages=pages, m=m, v=v, W=W, n=n, segs=list(segs), vs=vs, raw=(torch.randn(W, HEAD_DIM, generator=g) * 1.5).to(torch.float16),
                q=(torch.randn(W, 4 * HEAD_DIM, generator=g)).to(torch.float16), wk=(torch.randn(HEAD_DIM, generator=g) * 0.1).to(torch.float16),
                wq=(torch.randn(HEAD_DIM, generator=g) * 0.1).to(torch.float16))


def _expected_cells(sc):
    """{(request index, absolute group): cell} of the COMPLETE groups of every segment (the host stores nothing else)."""
    out = {}
    for i, (p0, ln) in enumerate(sc["segs"]):
        for g in range(p0 // RATIO, (p0 + ln) // RATIO):
            out[(i, g)] = int(sc["pages"].icell(i, g))
    return out


def _new_ik(sc):
    pg = sc["pages"]
    return torch.zeros(pg.ipages_total, pg.page, 1, HEAD_DIM, dtype=torch.float16)


def variant_torch_f4(sc):
    pos = sc["v"]["pos"]
    inv = 1.0 / (ROPE_BASE ** (torch.arange(0, HOST_RD, 2, dtype=torch.float32) / HOST_RD))
    w_eff = (1.0 + sc["wk"].float()).to(torch.float16)
    rows = VS.compress_group_keys(sc["raw"], pos, w_eff, inv, HOST_RD, EPS, RATIO).to(torch.float16)
    ik = _new_ik(sc)
    ik.view(-1, HEAD_DIM).index_copy_(0, sc["v"]["idx_loc"], rows)
    ik[sc["pages"].iscratch_page].zero_()              # the scratch page absorbs every row that stores nothing
    return dict(ik=ik)


def emulate_pre_indexer(sc, *, rope_at_last=False, raw_weight_plus=0.0):
    """The wheel kernel's K work in torch, driven ONLY by the metadata of Meta.image (k_work, ck_end, ks_slot, cu, pos) and the cos|sin table."""
    v, R = sc["v"], RATIO
    tab = VS.rope_cos_sin_table(max(int(v["pos"].max()) + 1, 1), HOST_RD, ROPE_BASE, "cpu")
    ik, ks = _new_ik(sc), torch.zeros(sc["pages"].scratch_slot + 1, R, HEAD_DIM, dtype=torch.float16)
    cu, pos, kw = v["cu"].tolist(), v["pos"], v["k_work"].view(-1, 2).tolist()
    w = sc["wk"].float() + 1.0 + raw_weight_plus
    for req, wi in kw:
        if req < 0:
            continue
        qs, qe = cu[req], cu[req + 1]
        qlen, chunk_end = qe - qs, int(pos[qe - 1])
        chunk_start = chunk_end - qlen + 1
        ngroups = (chunk_end + 1) // R - chunk_start // R
        if wi < ngroups:
            end_position = ((chunk_start + R) // R) * R - 1 + wi * R
            slot = int(v["ck_end"][qs + end_position - chunk_start])
            if slot >= 0:
                first = end_position - (R - 1)
                src = sc["raw"][qs + first - chunk_start: qs + end_position - chunk_start + 1].float()
                pooled = (src.sum(0) / R).to(torch.float16).float()                      # mean fp32 -> fp16 (the V100 route)
                y = pooled * torch.rsqrt(pooled.pow(2).mean() + EPS) * w
                at = end_position if rope_at_last else first
                cos, sin = tab[at, : HOST_RD // 2], tab[at, HOST_RD // 2:]
                r0, r1 = y[: HOST_RD // 2], y[HOST_RD // 2: HOST_RD]
                out = torch.cat([r0 * cos - r1 * sin, r1 * cos + r0 * sin, y[HOST_RD:]])
                ik.view(-1, HEAD_DIM)[slot] = out.to(torch.float16)
        if wi == 0:                                                                  # work 0 commits the ring (after its reads)
            for token in range(qe - min(qlen, R), qe):
                ks.view(-1, HEAD_DIM)[int(v["ks_slot"][token])] = sc["raw"][token]
    return dict(ik=ik, ks=ks)


def variant_pre_indexer_emul(sc):
    return emulate_pre_indexer(sc)


def _triton_unavailable(stderr: str) -> bool:
    """The LAST traceback line is an import error naming triton (the word 'interpreter' stands in every traceback under TRITON_INTERPRET: never a reason)."""
    last = (stderr.strip().splitlines() or [""])[-1]
    return last.startswith(("ModuleNotFoundError", "ImportError")) and "triton" in last


def variant_pre_indexer_triton(sc):
    runner = FIXTURES / "run_pre_indexer_interp.py"
    kernel = FIXTURES / "wheel_qsa_pre_indexer_1cat.py"
    if not (runner.exists() and kernel.exists()):
        pytest.skip(f"the vendored wheel kernel / its runner is missing under {FIXTURES}")
    v, pg = sc["v"], sc["pages"]
    ik, ks = _new_ik(sc), torch.zeros(pg.scratch_slot + 1, RATIO, HEAD_DIM, dtype=torch.float16)
    qfull = torch.cat([sc["q"], sc["raw"]], dim=1).contiguous()                 # idx_proj output [q (4x128) | k (128)]: kernel inputs are the SAME views
    d = dict(q=qfull[:, : 4 * HEAD_DIM], k=qfull[:, 4 * HEAD_DIM:], pos=v["pos"], cos_sin=VS.rope_cos_sin_table(max(int(v["pos"].max()) + 1, 1), HOST_RD, ROPE_BASE, "cpu"),
             qw=sc["wq"], kw=sc["wk"], eps=EPS, q_out=torch.zeros(sc["W"], 4, HEAD_DIM, dtype=torch.float16), ks=ks, ks_slot=v["ks_slot"],
             slot32=v["slot32"], cu=v["cu"], ik=ik, ck_end=v["ck_end"], k_work=v["k_work"], ratio=RATIO)
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        pin, pout = os.path.join(td, "in.pt"), os.path.join(td, "out.pt")
        torch.save(d, pin)
        env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="")
        r = subprocess.run([sys.executable, str(runner), pin, pout], capture_output=True, text=True, env=env, timeout=600)
        if r.returncode != 0:
            tail = (r.stderr.strip().splitlines() or ["?"])[-1][:300]
            if _triton_unavailable(r.stderr):       # ONLY an unambiguous import / availability error is a skip; a crash in the kernel is RED
                pytest.skip(f"triton is not importable on this box: {tail}  (device-test item: idx_compress_vs_ref form=wheel)")
            raise AssertionError(f"the wheel kernel under TRITON_INTERPRET failed:\n{r.stderr[-1500:]}")
        out = torch.load(pout)
    return dict(ik=out["ik"], ks=out["ks"], q_out=out["q_out"])


VARIANTS = {"torch_f4": variant_torch_f4, "pre_indexer_emul": variant_pre_indexer_emul, "pre_indexer_triton": variant_pre_indexer_triton}


def _set_k_weight(idx, w):
    with torch.no_grad():
        idx.k_layernorm._weight_loader(idx.k_layernorm.weight, w)


def _rel(a, b):
    a, b = a.float().flatten(), b.float().flatten()
    return float((a - b).norm() / b.norm().clamp_min(1e-12)), float(torch.dot(a, b) / (a.norm() * b.norm()).clamp_min(1e-12))


def check_against_host(sc, got, *, rel=2e-2, cos=0.999):
    """The cells written == the complete groups; each cell within tolerance of the host's key (rel_l2, cosine)."""
    idx = _host_indexer(torch.float16, rotary_dim=HOST_RD)
    _set_k_weight(idx, sc["wk"])
    pg, ik = sc["pages"], got["ik"].clone()
    ik[pg.iscratch_page].zero_()
    flat = ik.view(-1, HEAD_DIM)
    written = set(torch.nonzero(flat.float().abs().sum(-1) > 0).flatten().tolist())
    exp = _expected_cells(sc)
    assert written == set(exp.values()), (sorted(written), sorted(exp.values()))
    for i, (p0, ln) in enumerate(sc["segs"]):
        ng = (p0 + ln) // RATIO - p0 // RATIO
        if not ng:
            continue
        st = sc["vs"][i].start
        want = host_reference(idx, sc["raw"][st: st + ln], p0, ng)
        for k in range(ng):
            r, c = _rel(flat[exp[(i, p0 // RATIO + k)]], want[k])
            assert r <= rel and c >= cos, (i, k, r, c)


def check_ring(sc, got):
    """The ring holds the raw keys of the last min(len, R) rows of every request at slot * R + pos % R (a copy, no arithmetic)."""
    ks = got["ks"].view(-1, HEAD_DIM)
    for i, (p0, ln) in enumerate(sc["segs"]):
        st, slot = sc["vs"][i].start, sc["pages"].slot_of(i)
        for p in range(p0 + ln - min(ln, RATIO), p0 + ln):
            assert torch.equal(ks[slot * RATIO + p % RATIO], sc["raw"][st + p - p0]), (i, p)


@pytest.mark.parametrize("variant", list(VARIANTS))
@pytest.mark.parametrize("name", list(SCENARIOS))
def test_every_variant_matches_the_host_code_within_tolerance(variant, name):
    sc = _scenario(SCENARIOS[name])
    got = VARIANTS[variant](sc)
    check_against_host(sc, got)
    if "ks" in got:
        check_ring(sc, got)


def test_the_written_cells_are_the_hosts_ck_locs_without_the_open_tail():
    """Structure against formhp_pf2b_exec.ck_locs: its slot set is every group START of the rows (incl. the start of an open end group); the stage
    writes only COMPLETE groups -- so the stored cells are ck_locs minus (at most) one open-tail start per request, nothing else."""
    from flliper.srt import formhp_pf2b_exec as EX

    for name, segs in SCENARIOS.items():
        sc = _scenario(segs)
        stored = set(_expected_cells(sc).values())
        # the 1-to-1 meaning of "slot // ratio" for these requests: token slot = pages.cell0(req) + pos (the stage's flat KV cells) -> locs // R
        ck = set()
        for i, (p0, ln) in enumerate(segs):
            ics = EX.ck_locs(torch.arange(p0, p0 + ln, dtype=torch.long) + p0 * 0, list(range(p0, p0 + ln)), RATIO)
            ck |= {(i, int(c)) for c in ics}
        starts = {(i, p // RATIO) for i, (p0, ln) in enumerate(segs) for p in range(p0, p0 + ln) if p % RATIO == 0}
        assert ck == starts, name
        have = {(i, g) for (i, g) in _expected_cells(sc)}
        open_tail = {(i, (p0 + ln) // RATIO) for i, (p0, ln) in enumerate(segs) if (p0 + ln) % RATIO and (p0 + ln) // RATIO * RATIO >= p0}
        assert starts - have <= open_tail and have <= starts, name
        assert len(stored) == len(have)


def test_the_kernels_input_views_satisfy_its_asserts():
    """qsa_pre_indexer asserts shape / stride / dtype of its inputs: the stage's views of the idx_proj output (row stride 640, last stride 1) hold."""
    sc = _scenario(SCENARIOS["three-reqs"])
    full = torch.cat([sc["q"], sc["raw"]], dim=1)
    q, k = full[:, : 4 * HEAD_DIM], full[:, 4 * HEAD_DIM:]
    assert q.shape == (sc["W"], 512) and k.shape == (sc["W"], HEAD_DIM) and q.stride(-1) == 1 and k.stride(-1) == 1 and q.stride(0) == 640
    assert sc["v"]["k_work"].view(-1, 2).shape[1] == 2 and sc["v"]["ck_end"].dtype == torch.int64 and sc["v"]["cu"].dtype == torch.int32


# ---- mutants of the wiring: each turns the check red ---------------------------------------------------------------------------------
def test_mutant_ck_end_at_the_start_row_instead_of_the_last_row_is_red():
    sc = _scenario(SCENARIOS["prefix-two-reqs"])
    il = sc["v"]["idx_loc"].clone()                                                  # the torch rebuild's START-row placement fed to the kernel's field
    sc["v"]["ck_end"] = torch.where(il != sc["pages"].iscratch_cell, il, torch.full_like(il, -1))
    with pytest.raises(AssertionError):
        check_against_host(sc, emulate_pre_indexer(sc))


def test_mutant_rope_at_the_last_instead_of_the_first_position_is_red():
    sc = _scenario(SCENARIOS["prefix-two-reqs"])
    check_against_host(sc, emulate_pre_indexer(sc))                                  # the real wiring is green ...
    with pytest.raises(AssertionError):
        check_against_host(sc, emulate_pre_indexer(sc, rope_at_last=True))           # ... the mutant is not


def test_mutant_effective_weight_given_to_a_kernel_that_adds_one_is_red():
    """Design section 3: the table holds 1 + w, the kernel adds the 1 -> it must get w. Feeding it 1 + w (=> effective 2 + w) is red."""
    sc = _scenario(SCENARIOS["one-aligned"])
    with pytest.raises(AssertionError):
        check_against_host(sc, emulate_pre_indexer(sc, raw_weight_plus=1.0))


def test_mutant_no_work_item_zero_for_a_request_without_a_group_leaves_its_ring_stale_and_is_red():
    sc = _scenario(SCENARIOS["no-group"])
    got = emulate_pre_indexer(sc)
    check_ring(sc, got)
    kw = sc["v"]["k_work"].view(-1, 2)
    kw[:, 0] = -1                                                                    # the request's work item 0 is gone
    with pytest.raises(AssertionError):
        check_ring(sc, emulate_pre_indexer(sc))


# ---- the device test's instruments (formhp_pf2b_compute_1cat.check_idx_against_reference / check_ring_tail) run on the SAME variants ----------------------
def _idxp_of(sc):
    return torch.cat([sc["q"], sc["raw"]], dim=1)                                  # idx_proj output [W, 4 * 128 | 128], fp16


@pytest.mark.parametrize("variant", list(VARIANTS))
@pytest.mark.parametrize("name", ["prefix-two-reqs", "three-reqs"])
def test_the_device_instrument_agrees_with_every_variant_and_catches_a_corrupted_key(variant, name):
    sc = _scenario(SCENARIOS[name])
    got = VARIANTS[variant](sc)
    v = sc["v"]
    w_q, w_k = (1.0 + sc["wq"].float()).half(), (1.0 + sc["wk"].float()).half()
    qi = got.get("q_out", torch.zeros(sc["W"], 4, HEAD_DIM, dtype=torch.float16))
    r = VS.check_idx_against_reference(_idxp_of(sc), qi, got["ik"].view(-1, HEAD_DIM), v["pos"][: sc["W"]], v["idx_loc"][: sc["W"]],
                                       sc["pages"].iscratch_cell, w_q, w_k, ROPE_BASE)
    assert r["groups"] == len(_expected_cells(sc)) and r["k_rel_max"] <= 2e-2 and r["k_cos_min"] >= 0.999, r
    if "q_out" in got:                                                              # the kernel's q branch: Gemma-norm + RoPE of the q heads
        assert r["q_rel"] <= 2e-2 and r["q_cos"] >= 0.999, r
    bad = got["ik"].clone()
    cell = next(iter(_expected_cells(sc).values()))
    bad.view(-1, HEAD_DIM)[cell] += 0.5                                              # one stored key off by a clear margin
    r2 = VS.check_idx_against_reference(_idxp_of(sc), qi, bad.view(-1, HEAD_DIM), v["pos"][: sc["W"]], v["idx_loc"][: sc["W"]],
                                        sc["pages"].iscratch_cell, w_q, w_k, ROPE_BASE)
    assert not (r2["k_rel_max"] <= 2e-2 and r2["k_cos_min"] >= 0.999), r2


@pytest.mark.parametrize("variant", ["pre_indexer_emul", "pre_indexer_triton"])
@pytest.mark.parametrize("name", ["open-tail-1", "prefix-two-reqs", "three-reqs", "no-group"])
def test_the_ring_tail_instrument_agrees_with_the_kernel_ring_and_catches_a_stale_ring(variant, name):
    sc = _scenario(SCENARIOS[name])
    got = VARIANTS[variant](sc)
    v, m = sc["v"], sc["m"]
    # n_ks of THIS image: the Meta that built the scenario's image holds it
    res = VS.check_ring_tail(got["ks"].view(-1, HEAD_DIM), v["ks_tail"], m.n_ks, _idxp_of(sc), sc["vs"])
    assert res["equal"] and res["n_ks"] == res["expected"] == sum((p0 + ln) % RATIO for p0, ln in sc["segs"])
    if res["n_ks"]:
        stale = got["ks"].clone()
        stale.view(-1, HEAD_DIM)[int(v["ks_tail"][0])] += 1.0
        assert not VS.check_ring_tail(stale.view(-1, HEAD_DIM), v["ks_tail"], m.n_ks, _idxp_of(sc), sc["vs"])["equal"]


def _fake_run(stderr):
    return lambda *a, **k: subprocess.CompletedProcess(a[0] if a else [], 1, stdout="", stderr=stderr)


def test_a_crash_in_the_kernel_under_the_interpreter_is_red_never_a_skip(monkeypatch):
    sc = _scenario(SCENARIOS["one-aligned"])
    crash = ("Traceback (most recent call last):\n  File \"triton/runtime/interpreter.py\", line 1, in run\n"
             "RuntimeError: kernel crashed inside the Interpreter (interpreter) of the wheel")
    monkeypatch.setattr(subprocess, "run", _fake_run(crash))
    with pytest.raises(AssertionError, match="failed"):
        variant_pre_indexer_triton(sc)
    nie = "Traceback (most recent call last):\nNotImplementedError: interpreter has no tl.something"
    monkeypatch.setattr(subprocess, "run", _fake_run(nie))
    with pytest.raises(AssertionError):
        variant_pre_indexer_triton(sc)


def test_only_a_missing_triton_is_a_skip(monkeypatch):
    sc = _scenario(SCENARIOS["one-aligned"])
    monkeypatch.setattr(subprocess, "run", _fake_run("Traceback (most recent call last):\nModuleNotFoundError: No module named 'triton'"))
    with pytest.raises(pytest.skip.Exception):
        variant_pre_indexer_triton(sc)
    assert not _triton_unavailable("ModuleNotFoundError: No module named 'torch'")
