"""Packed products of 6, 8 and 12 rows (models/deepseek_v41_exl3_rows.py): the kernel as it stands over the host simulation, against this tree's own decoder of the format."""
import ctypes

import numpy as np
import pytest
import torch

from flliper.srt.expfmt import exl3_codec as C
from flliper.srt.models import deepseek_v41_exl3_rows as X


@pytest.fixture(scope="module")
def sim():
    return X.Wide("cpu", "sim")


def _pack(k, n, bits, seed):
    g = np.random.default_rng(seed)
    signs = lambda m: (g.choice([-1.0, 1.0], m) * g.uniform(0.5, 1.5, m)).astype(np.float16)  # noqa: E731
    return {"trellis": torch.from_numpy(g.integers(-32768, 32768, (k // 16, n // 16, 16 * bits), dtype=np.int16)), "suh": torch.from_numpy(signs(k)), "svh": torch.from_numpy(signs(n) * np.float16(0.05))}


def _weight(p):
    return torch.from_numpy(np.asarray(C.reconstruct_weight(p["trellis"].numpy(), p["suh"].numpy(), p["svh"].numpy(), "mul1"), dtype=np.float32))


def _rows(*s, seed=9):
    return torch.randn(s, generator=torch.Generator().manual_seed(seed)).half()


def _off(got, want):
    return float((got.float() - want).norm() / want.norm())


@pytest.mark.parametrize("tokens, bits, k, out, split, kind", [
    (6, 5, 256, (128,), 1, torch.float32), (8, 6, 256, (256,), 2, torch.float32), (12, 5, 384, (128,), 3, torch.float16), (8, 5, 640, (128,), 2, torch.float32),          # (five parts in two slices: two and three)
    (6, 5, 384, (256, 128), 2, torch.float16), (8, 5, 1024, (128,), 1, torch.float16), (8, 5, 1152, (128,), 0, torch.float32)])                                    # (matrices of two widths; as much as a slice may have; one more)
def test_the_products(sim, tokens, bits, k, out, split, kind):
    packs, a = [_pack(k, n, bits, i + 1) for i, n in enumerate(out)], _rows(tokens, k)
    ys = [torch.full((tokens, n), float("nan"), dtype=kind) for n in out]
    assert sim.launch(a, packs, ys, split=split) == 0 and sim.split == (split or 2)
    for y, p in zip(ys, packs):
        assert _off(y, a.float() @ _weight(p)) < (2e-3 if kind == torch.float16 else 1e-3)
    assert not sim.work[False][0].any()                              # (the counters are zeros again)


@pytest.mark.parametrize("tokens", [6, 8])
def test_matrices_with_rows_of_their_own(sim, tokens):
    """The output groups of the attention; the shared expert's workspace is another one."""
    packs, a = [_pack(256, 128, 5, i + 1) for i in range(3)], _rows(3, tokens, 256)
    y = torch.empty((3, tokens, 128), dtype=torch.float16)
    sim.work[False][1].fill_(float("nan"))
    sim.launch(a, packs, list(y.unbind(0)), side=True, split=2)
    assert all(_off(y[i], a[i].float() @ _weight(packs[i])) < 2e-3 for i in range(3)) and bool(sim.work[False][1].isnan().all())


def test_whichever_block_is_the_last_one(sim):
    p, a, got = _pack(384, 128, 5, 1), _rows(8, 384), []
    for backwards in (0, 1):
        sim.lib.formhp_exl3_rows_sim_backwards(backwards)
        y = torch.empty((8, 128))
        sim.launch(a, [p], [y], split=3)
        got.append(y)
    sim.lib.formhp_exl3_rows_sim_backwards(0)
    assert torch.equal(*got)


@pytest.mark.parametrize("k, out, tokens", [(5120, (1280, 512), 8), (1280, (32768,), 8), (1280, (32768,), 12), (4096, (1024,) * 8, 8), (8192, (5120,), 8), (8192, (5120,), 12), (5120, (2304, 2304), 6), (1280, (4096,), 6)])
def test_the_slices_of_the_model_s_products(sim, k, out, tokens):
    """What the launch chooses on a 5090 (170 SMs) fits its shared memory and the workspace, and gives every SM work."""
    assert X.takes(k, out, 80, tokens)
    wide = len(out) * max(out)
    f = sim.lib.formhp_exl3_rows_sim_choice
    split = f(ctypes.byref(X.Rows(mats=len(out), widest=max(out), k=k, M=tokens, bits=5, room=X.ROOM)), 170, 100 << 10)
    parts = -(-(k // 128) // split)
    assert split >= 1 and parts * tokens <= X.SLICE and tokens * wide * split <= X.ROOM and wide // 128 * split >= 170


@pytest.mark.parametrize("k, out, words, tokens", [(1280, (32768,), 80, 4), (1280, (32768,), 80, 7), (1280, (32768,), 80, 16), (1280, (32768,), 48, 8), (1280, (32704,), 80, 8), (1200, (128,), 80, 8), (5120, (129280,), 96, 6),
                                                   (128, (128,) * 9, 80, 8)])
def test_what_it_leaves_alone(k, out, words, tokens):
    """Other numbers of tokens, three bits, no parts of 128, the head (more sums than the workspace has room for), nine matrices."""
    assert not X.takes(k, out, words, tokens)


def test_it_refuses_what_it_is_not_written_for(sim):
    p, a, y = _pack(256, 128, 5, 1), _rows(6, 256), torch.empty((6, 128))
    for bad in (dict(a=a.float()), dict(a=a[:4]), dict(outs=[y.double()]), dict(outs=[y[:, :64]]), dict(outs=[y, y]), dict(packs=[_pack(128, 128, 5, 1)]), dict(a=_rows(2, 6, 256))):
        with pytest.raises(ValueError, match="times"):
            sim.launch(**{**dict(a=a, packs=[p], outs=[y]), **bad})
    with pytest.raises(RuntimeError, match="no number of slices"):
        sim.launch(_rows(8, 1152), [_pack(1152, 128, 5, 1)], [torch.empty((8, 128))], split=1)


def test_more_columns_than_counters(sim):
    """The library looks for itself, whatever its caller has asked."""
    p, a, y = _pack(256, 128, 5, 1), _rows(6, 256), torch.empty((6, 128))
    at = lambda v: (ctypes.c_void_p * X.MATS)(v.data_ptr())  # noqa: E731
    r = dict(B=at(p["trellis"]), suh=at(p["suh"]), svh=at(p["svh"]), C=at(y), A=a.data_ptr(), counters=sim.work[False][0].data_ptr(), partials=sim.work[False][1].data_ptr(), n=(ctypes.c_int32 * X.MATS)(128),
             ld=(ctypes.c_int32 * X.MATS)(128), room=X.ROOM, mats=1, M=6, k=256, bits=5, fp32=1)
    assert [sim._launch(ctypes.byref(X.Rows(**r, widest=128 * v, split=s)), None) for v, s in ((X.COLUMNS + 1, 1), (X.COLUMNS, 99))] == [-1, -2]


def test_a_matrix_of_any_block_that_lies_otherwise_is_named():
    good = {f"layers.{l}.attn.wo_b": _pack(256, 128, 5, l) for l in range(3)}
    good = {n: {w: v.clone() for w, v in p.items()} for n, p in good.items()}
    if X.misplaced(good):
        pytest.skip("this allocator does not keep 16 bytes")
    off = torch.zeros(good["layers.2.attn.wo_b"]["trellis"].numel() + 1, dtype=torch.int16)[1:].view_as(good["layers.2.attn.wo_b"]["trellis"])
    assert "layers.2.attn.wo_b" in X.misplaced({**good, "layers.2.attn.wo_b": {**good["layers.2.attn.wo_b"], "trellis": off}})
    assert X.misplaced({**good, "mtp.0.attn.wo_b": {**good["layers.2.attn.wo_b"], "trellis": off}}) == ""


def test_its_switch(monkeypatch):
    monkeypatch.setenv(X.ENV, "0")
    assert X.of(torch.device("cpu")) == (None, f"{X.ENV}=0") and X.booked_mib() == 0
    monkeypatch.delenv(X.ENV)
    assert X.booked_mib() == 8


def test_the_workspaces_are_what_the_ledger_gives(sim):
    assert sum(v.nbytes for place in sim.work.values() for v in place) == X.booked_mib() << 20
