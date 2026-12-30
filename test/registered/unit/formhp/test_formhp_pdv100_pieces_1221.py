"""pd-v100 (21.12.2026): a chunk in PIECES (formhp_pdv100_block.block_forward with ``mix_rows`` / ``ffn_rows`` --
 the chunk is the weight stream's unit, its rows should cost
only their streams on the card).

Pinned: the block program over the small model with the mixer in pieces of 3 rows and the feed-forward half in pieces of 2 (an anchor cut
inside a piece, one ON a piece boundary, chunks of 13 and 9 rows) equals the whole-chunk program -- the streams, the GDP states, every anchor
snapshot, the sparse-MQA rows (index keys, K / V) -- within the GEMMs' float32 order by row count; the conv chain in steps IS the chain (the
same bits); the indexer step shrinks with the depth and stays a multiple of 16; the balanced chunk bounds never leave a short tail.
Mutants: the sparse-MQA piece at the chunk's first position (not its own), a GDP state restarted each piece -- both caught.
"""

from __future__ import annotations

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_formhp_pdv100_worker_1221 as WT  # noqa: E402

from flliper.srt import formhp_pdv100_block as B  # noqa: E402
from flliper.srt import formhp_pdv100_moe as MO  # noqa: E402
from flliper.srt import formhp_pdv100_proc as PR  # noqa: E402
from flliper.srt.models import mistral_large_5 as M  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

ckpt = WT.ckpt
CUTS = (4, 9)                       # chunk 0: 4 inside the mixer piece [3, 6), 9 on the boundary of [6, 9) / [9, 12)


def _run(ckpt, mix, ffn, sdsa_first=None, fresh_state=False):
    params, w, cfg = ckpt
    m = WT._dequant_model(WT._model(ckpt))
    st = WT._tm_stage(m)
    kern = WT.CpuKernels(tm_stage=st)
    kern.mix_rows, kern.ffn_rows = mix, ffn
    for b in WT._moe_blocks(m):
        kern.tm_blocks[id(m.blocks[str(b)].moe)] = MO.tm_block_from_raw(st, MO.expert_tensors(m.blocks[str(b)].moe))
    if sdsa_first is not None:
        base = kern.sdsa
        kern.sdsa = lambda mixer, x, rows, first_pos: base(mixer, x, rows, sdsa_first(first_pos))
    if fresh_state:
        orig = B.gdp_mixer

        def restart(mixer, x, s, kernels, cuts=()):
            s.S.zero_()
            s.conv = None
            return orig(mixer, x, s, kernels, cuts)
        B.gdp_mixer = restart
    try:
        gdp = {i: B.new_gdp_state(m.blocks[str(i)].mixer, "cpu") for i in m.block_ids if m.blocks[str(i)].spec.mixer == M.MIXER_GDP}
        rows = WT._rows(m, cfg)
        outs, snaps, pos = [], {}, 0
        for c, x in enumerate(WT._inputs(cfg)):
            x = x.clone()
            for i in m.block_ids:
                x, sn = B.block_forward(m.blocks[str(i)], x, gdp.get(i), kern, CUTS if c == 0 else (), rows, pos)
                if sn:
                    snaps[(c, i)] = sn
            outs.append(x)
            pos += int(x.shape[0])
    finally:
        if fresh_state:
            B.gdp_mixer = orig
    return outs, gdp, rows, snaps


def _rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12)).item()


def _close(ref, got, tol=2e-3):
    (o0, g0, r0, s0), (o1, g1, r1, s1) = ref, got
    bad = []
    for a, b in zip(o0, o1):
        bad.append(("streams", _rel(b, a)))
    for i in g0:
        bad.append((f"gdp {i}", _rel(g1[i].S, g0[i].S)))
    if set(s0) != set(s1):
        return False, [("snapshot keys", 1.0)]
    for key in s0:
        if len(s0[key]) != len(s1[key]):
            return False, [(f"snapshots {key}", 1.0)]
        for a, b in zip(s0[key], s1[key]):
            bad.append((f"snap {key}", _rel(b.S, a.S)))
    n = sum(int(x.shape[0]) for x in o0)
    for L in r0.ik:
        bad.append((f"index {L}", float((r0.ik[L][:n] != r1.ik[L][:n]).float().mean())))
        bad.append((f"k {L}", float((r0.k[L][:n] != r1.k[L][:n]).float().mean())))
    worst = max(bad, key=lambda kv: kv[1])
    return worst[1] <= tol, bad


def test_pieces_equal_the_whole_chunk(ckpt):
    ref = _run(ckpt, None, None)
    ok, bad = _close(ref, _run(ckpt, 3, 2))
    assert ok, sorted(bad, key=lambda kv: -kv[1])[:5]
    assert len(ref[3][(0, next(iter(ref[1])))]) == len(CUTS)         # the anchors are there (one per cut)


def test_mutant_sdsa_piece_at_the_chunks_first_position_is_caught(ckpt):
    """The mutant drops the piece's offset: its rows land on the chunk's first positions."""
    ref = _run(ckpt, None, None)
    seen = {}

    def first_of_chunk(p):
        base = 0 if p < WT.T1 else WT.T1
        seen[p] = base
        return base
    ok, _ = _close(ref, _run(ckpt, 3, 2, sdsa_first=first_of_chunk))
    assert not ok and any(p != b for p, b in seen.items())


def test_mutant_gdp_state_restarted_each_piece_is_caught(ckpt):
    ref = _run(ckpt, None, None)
    ok, _ = _close(ref, _run(ckpt, 3, 2, fresh_state=True))
    assert not ok


def test_conv_in_steps_is_the_chain(ckpt):
    m = WT._model(ckpt)
    mixer = next(m.blocks[str(i)].mixer for i in m.block_ids if m.blocks[str(i)].spec.mixer == M.MIXER_GDP)
    c = int(mixer.q_conv1d.shape[0] + mixer.k_conv1d.shape[0] + mixer.v_conv1d.shape[0])
    g = torch.Generator().manual_seed(3)
    raw = (torch.randn(29, c, generator=g) * 0.7).to(torch.float16)
    tail = (torch.randn(int(mixer.q_conv1d.shape[1]) - 1, c, generator=g) * 0.7).to(torch.float16)
    for t0 in (None, tail):
        y0, n0 = mixer._conv_chain(raw, t0)
        y1, n1 = B.conv_rows(mixer, raw, t0, step=4)
        assert torch.equal(y0, y1) and torch.equal(n0, n1)


def test_index_step_shrinks_with_the_depth():
    assert B.index_step(256, 4096, 4) == 256
    s = B.index_step(256, 1 << 20, 4)
    assert 16 <= s < 256 and s % 16 == 0 and s * (1 << 20) * 12 <= B.INDEX_STEP_BYTES
    assert B.index_step(256, 1 << 30, 4) == 16


def test_balanced_chunk_bounds():
    assert PR.chunk_bounds(40000, 32768) == [0, 20000, 40000]
    assert PR.chunk_bounds(32767, 16384) == [0, 16383, 32767]
    assert PR.chunk_bounds(32769, 16384) == [0, 10923, 21846, 32769]
    assert PR.chunk_bounds(100, 300) == [0, 100]
    for n, c in ((1, 8), (17, 8), (65536, 65536), (200000, 49152)):
        b = PR.chunk_bounds(n, c)
        d = [y - x for x, y in zip(b, b[1:])]
        assert b[0] == 0 and b[-1] == n and max(d) <= c and max(d) - min(d) <= 1
