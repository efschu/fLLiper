"""Whole matrices of GGUF blocks as fp16 (formhp_gguf_unpack.cuh, host simulation), and a prompt's experts through the EXL3 experts' way with them (gguf_unpack.add_experts over exl3_recon)."""
import shutil

import pytest
import torch

gguf = pytest.importorskip("gguf")
from flliper.srt.expfmt.kernel_impl import exl3_recon, gguf_routed as gr, gguf_unpack as gu_

H, I = 1024, 256


@pytest.fixture(autouse=True)
def lib(tmp_path_factory, monkeypatch):
    if shutil.which("g++") is None or shutil.which("make") is None:
        pytest.skip("needs make and g++")
    monkeypatch.setenv("FLLIPER_FORMHP_GRAPH_LIB_DIR", str(tmp_path_factory.getbasetemp()))
    assert gr.load("sim") is not None


@pytest.mark.parametrize("t", [19, 16])
@pytest.mark.parametrize("rows,cols", [(64, 1024), (1024, 256)])
def test_a_matrix(t, rows, cols):
    """Against gguf-py, for two of three matrices in an order of their own; every value within one step of fp16."""
    b = gr.made(t, 3, rows, cols, 0.02, torch.Generator().manual_seed(t))
    first = torch.tensor([b[2].data_ptr(), b[0].data_ptr()], dtype=torch.int64)
    w = torch.full((2, cols, rows), 7.0, dtype=torch.float16)
    gu_.unpack(first, w, t)
    for got, e in zip(w, (2, 0)):
        want = torch.from_numpy(gguf.dequantize(b[e].numpy(), gguf.GGMLQuantizationType(t))).T
        assert torch.equal(got, want.half()) or float((got.float() - want).abs().max() / want.abs().max()) < 1e-3
        assert float((got.float() - want).norm() / want.norm()) < 5e-4


class Real:
    """The products of exllamav3_ext, by their contract."""

    def exl3_moe_rows(self, x, token, start, count, out):
        out.copy_(x[torch.cat([token[int(s): int(s) + int(n)] for s, n in zip(start, count)])])

    def hgemm_ragged(self, a, w, c, counts):
        at = 0
        for e, n in enumerate(counts):
            c[at: at + n] = (a[at: at + n].float() @ w[e].float()).to(c.dtype)
            at += n

    def silu_mul(self, g, u, out, limit):
        g, u = g.float(), u.float()
        if limit > 0:
            g, u = g.clamp(max=limit), u.clamp(-limit, limit)
        out.copy_(torch.nn.functional.silu(g) * u)


@pytest.mark.parametrize("t1,t2", [(19, 19), (19, 16), (16, 16)])
def test_a_prompts_experts(t1, t2, monkeypatch):
    monkeypatch.setattr(exl3_recon, "_BUF", {})
    monkeypatch.setenv(exl3_recon.ENV_ROWS, "40")
    g = torch.Generator().manual_seed(t1 + t2)
    gu, down = gr.made(t1, 5, 2 * I, H, 0.05 if t1 == 19 else 0.007, g), gr.made(t2, 5, H, I, 0.02 if t2 == 19 else 0.006, g)
    gu[4], down[4] = 255, 255                                    # nobody asks for it
    x, w = torch.randn((60, H), generator=g).half(), torch.rand((60, 3), generator=g) + 0.1
    ids = torch.stack([torch.randperm(4, generator=g)[:3] for _ in range(60)]).to(torch.int32)
    ids[torch.rand(ids.shape, generator=g) < 0.3] = -1
    counts, plus = torch.bincount(ids[ids >= 0], minlength=5).tolist(), torch.randn((60, H), generator=g)
    out = plus.clone()
    gu_.add_experts(Real(), x, gu, down, t1, t2, ids, w, 10.0, counts, out)
    want = gr.exact(x, gu, down, t1, t2, ids, w, 10.0)
    assert float((out.double() - plus - want).norm() / want.norm()) < 3e-3
    swapped = torch.where(ids == 1, 2, torch.where(ids == 2, 1, ids))
    assert float((gr.exact(x, gu, down, t1, t2, swapped, w, 10.0) - want).norm() / want.norm()) > 0.3      # (the bound means something)
    with pytest.raises(RuntimeError, match="WRONG ROW COUNTS"):
        gu_.add_experts(Real(), x, gu, down, t1, t2, ids, w, 10.0, [counts[1], counts[0] + 1, *counts[2:]], out)


def test_other_blocks_at_the_same_address(monkeypatch):
    """The addresses are kept per field: one of another type in the same memory has its own."""
    monkeypatch.setattr(exl3_recon, "_BUF", {})
    g = torch.Generator().manual_seed(8)
    room = [torch.empty((3 * 2 * H * 264,), dtype=torch.uint8) for _ in range(2)]
    x, w, ids = torch.randn((12, H), generator=g).half(), torch.rand((12, 2), generator=g) + 0.1, torch.randint(0, 3, (12, 2), dtype=torch.int32, generator=g)
    for t in (19, 16):
        fields = []
        for at, (rows, cols) in zip(room, ((2 * I, H), (H, I))):
            b = gr.made(t, 3, rows, cols, 0.05 if t == 19 else 0.006, g)
            fields.append(at[: b.numel()].view(b.shape).copy_(b))
        out = torch.zeros((12, H))
        gu_.add_experts(Real(), x, *fields, t, t, ids, w, 10.0, torch.bincount(ids.flatten(), minlength=3).tolist(), out)
        want = gr.exact(x, *fields, t, t, ids, w, 10.0)
        assert float((out.double() - want).norm() / want.norm()) < 3e-3


def test_what_it_does_not_take():
    b = gr.made(19, 1, 64, 256, 0.02, torch.Generator().manual_seed(1))
    at = torch.tensor([b.data_ptr()], dtype=torch.int64)
    with pytest.raises(ValueError):
        gu_.unpack(at, torch.zeros((1, 256, 64)), 19)
    with pytest.raises(RuntimeError, match="does not take"):
        gu_.unpack(at, torch.zeros((1, 256, 64), dtype=torch.float16), 12)
    with pytest.raises(RuntimeError, match="does not take"):
        gu_.unpack(at, torch.zeros((1, 256, 48), dtype=torch.float16), 19)


def test_a_card_is_asked_before_it_unpacks(monkeypatch):
    """A V100 had never run these launches (29.12.). One that writes something else, or nothing, computes no stage; one that is right is asked once."""
    lib, key = gr.load("sim"), "cpu"
    lib.formhp_gguf_unpack_run.argtypes, lib.formhp_gguf_unpack_run.restype = [gu_.ctypes.POINTER(gu_.Args), gu_.ctypes.c_void_p], gu_.ctypes.c_int
    monkeypatch.setattr(gu_, "_SOUND", {})
    gu_.sound(torch.device("cpu"), lib)
    assert gu_._SOUND == {key: ""}
    asked, probe = [], gu_._probe
    monkeypatch.setattr(gu_, "_probe", lambda *a: asked.append(a[2]) or probe(*a))
    gu_.sound(torch.device("cpu"), lib)
    assert not asked
    monkeypatch.setattr(gu_, "_launch", lambda *_a: None)        # .. a launch that does nothing
    gu_._SOUND.clear()
    for _ in range(2):
        with pytest.raises(RuntimeError, match="refused at its first call: it does not say what the formats say"):
            gu_.sound(torch.device("cpu"), lib)
    assert asked == [19, 16]
