# SPDX-License-Identifier: Apache-2.0
"""FLLIPER_ML5_GDP_PIECE_ROWS: the prompt kernels of the linear attention take the rows of a pass a piece at a time. The conv of a piece starts on the last rows of the one before, the recurrence on its state,
a snapshot is taken in the piece it lies in: the same numbers to the last bit, and the fp32 rows (113 KB each in the 422B) stand for one piece instead of the pass. Packed projections write side by side into the
rows themselves. No card here: the kernels by their reference forms."""
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.models import ml5_exl3 as X3  # noqa: E402
from flliper.srt.models import mistral_large_5 as M  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402
from test_v100_gdp_conv_prep_1221 import _mixer  # noqa: E402
from test_v100_gdp_cut_once_1222 import CUTS, card, pool, run  # noqa: E402,F401

register_cpu_ci(est_time=25, suite="base-a-test-cpu")

SWITCH = "FLLIPER_ML5_GDP_PIECE_ROWS"


@pytest.mark.parametrize("piece", [1, 2, 3, 7, 16, 40])
@pytest.mark.parametrize("name", ["one", "track and turn anchor", "before the tail's width", "at the start", "at the end", "everywhere"])
@pytest.mark.parametrize("fresh", [True, False])
def test_a_pass_in_pieces_is_the_pass_at_once(card, monkeypatch, name, piece, fresh):  # noqa: F811
    """47 rows of two requests, with the snapshots of a prefix tree, a turn anchor, at the piece's edges and inside: outputs, snapshots and both final states."""
    m = _mixer(monkeypatch)
    x = (torch.randn(47, 128, generator=torch.Generator().manual_seed(2)) * 0.5).to(torch.bfloat16)
    track = {0: [(c, torch.tensor([3 + j])) for j, c in enumerate(CUTS[name])]}
    monkeypatch.setenv(SWITCH, "0")
    want = run(m, x, [0, 40, 47], [fresh, False], track, True, monkeypatch)
    assert max(n for k, n in card.calls if k == "prep") == 40
    card.calls.clear()
    monkeypatch.setenv(SWITCH, str(piece))
    stops, delta = [], M.GDPMixer._prompt_delta
    monkeypatch.setattr(M.GDPMixer, "_prompt_delta", lambda self, *a, **k: (stops.extend(k["cuts"]), delta(self, *a, **k))[1])
    got = run(m, x, [0, 40, 47], [fresh, False], track, True, monkeypatch)
    for a, b in zip(got, want):
        assert torch.equal(a, b)
    assert len(stops) == len(CUTS[name])                   # each snapshot once, also the one at the edge of two pieces
    preps = [n for k, n in card.calls if k == "prep"]
    assert sum(preps) == 47 and max(preps) == min(piece, 40) and len(preps) == -(-40 // piece) + -(-7 // piece)
    assert sum(n for k, n in card.calls if k == "scan") == 47


def test_without_snapshots_and_through_three_turns(card, monkeypatch):  # noqa: F811
    m = _mixer(monkeypatch)
    x = (torch.randn(90, 128, generator=torch.Generator().manual_seed(9)) * 0.5).to(torch.bfloat16)
    out = {}
    for piece in ("0", "8", "13"):
        monkeypatch.setenv(SWITCH, piece)
        s, conv = pool(m)
        with torch.no_grad():
            ys = [m.extend_pool(x[a:b], s, conv, torch.tensor([2]), [0, b - a], [a == 0]) for a, b in ((0, 37), (37, 39), (39, 90))]
        out[piece] = (torch.cat(ys), s, conv)
    for piece in ("8", "13"):
        assert all(torch.equal(a, b) for a, b in zip(out[piece], out["0"])), piece


# ------------------------------------------------------------------------------------------------------------ packed projections
def _packed(monkeypatch, m):
    """The mixer's q, k, v, gate and out weights as packed ones (their dequantised form is the weight itself)."""
    class Packed:
        is_cuda, calls = False, []

        def __init__(self, w, name):
            self.w, self.shape, self.name = w.detach().float(), tuple(w.shape), name

        def dequant(self):
            Packed.calls.append(self.name)
            return self.w

    for n in ("wq", "wk", "wv", "wo_gate", "wo"):
        w = getattr(m, n)
        m._parameters.pop(n, None)
        m.__dict__[n] = Packed(w, n)
    m.w_in = None
    monkeypatch.setattr(X3, "X3Weight", Packed)
    monkeypatch.setattr(X3, "_few_rows", lambda rows: False)
    monkeypatch.setattr(M._mmvf, "_interp", lambda: True)
    return Packed


def test_the_products_lie_side_by_side(monkeypatch):
    m = _mixer(monkeypatch)
    P = _packed(monkeypatch, m)
    x = (torch.randn(21, 128, generator=torch.Generator().manual_seed(4)) * 0.5).to(torch.bfloat16)
    y = X3.side_by_side(x, (m.wq, m.wk, m.wv))
    want = torch.cat([torch.nn.functional.linear(x.float(), w.w).to(torch.float16) for w in (m.wq, m.wk, m.wv)], -1)
    assert y.dtype == torch.float16 and torch.equal(y, want) and P.calls == ["wq", "wk", "wv"]
    with pytest.raises(X3.Ml5Exl3Error):
        X3.side_by_side(x[:, :64], (m.wq,))


def test_the_card_writes_every_product_into_its_columns(monkeypatch):
    """The unpacked weight and the product as on the card: the extension gets the scratch and the columns of the one block, nothing else is made."""
    seen = []

    class Ext:
        @staticmethod
        def reconstruct_had_slice(buf, tr, su, sv, k, mcg, mul1, n0):
            buf.copy_(tr[:, n0:n0 + buf.shape[1]])

        @staticmethod
        def hgemm_recon(a, b, c):
            seen.append((tuple(c.shape), c.stride(0), c.storage_offset()))
            c.copy_((a.float() @ b.float()).to(c.dtype))

    from flliper.srt.expfmt.kernel_impl import exl3_cuda
    from flliper.srt.layers.quantization import exl3 as Q

    monkeypatch.setattr(exl3_cuda, "ext", lambda: Ext)
    monkeypatch.setattr(X3, "_few_rows", lambda rows: False)
    monkeypatch.setattr(Q, "UNPACK_SLICE_N", 24)
    monkeypatch.setattr(Q, "_unpack_buffer", lambda dev, n: torch.empty(n, dtype=torch.float16))
    g = torch.Generator().manual_seed(1)

    class W:
        is_cuda, bits = True, 3

        def __init__(self, n, name):
            self.t, self.shape, self.name = torch.randn(32, n, generator=g).to(torch.float16), (n, 32), name

        def part(self, which):
            return self.t if which == "trellis" else torch.zeros(self.shape[0])

    ws = [W(16, "a"), W(40, "b"), W(8, "c")]
    x = torch.randn(5, 32, generator=g).to(torch.bfloat16)
    y = X3.side_by_side(x, ws)
    want = torch.cat([(x.float() @ w.t.float()).to(torch.float16) for w in ws], -1)
    assert torch.equal(y, want)
    assert seen == [((5, 16), 64, 0), ((5, 24), 64, 16), ((5, 16), 64, 40), ((5, 8), 64, 56)]
    assert torch.equal(X3.linear(x, ws[1]), (x.float() @ ws[1].t.float()).to(torch.float16).to(torch.bfloat16))


@pytest.mark.parametrize("k_in,n_out", [(5632, 22528), (22528, 5632), (5632, 15360), (5632, 8192), (1536, 5632)])
def test_no_matrix_takes_more_of_the_card_than_the_plan_has_booked(monkeypatch, k_in, n_out):
    """MUTANT (all columns at once): the 422B's widest layers make a scratch of 242 MiB, booked were 60, and it stays."""
    from flliper.srt import formhp_construct as FC
    from flliper.srt import formhp_plan as FP
    from flliper.srt.expfmt.kernel_impl import exl3_cuda
    from flliper.srt.layers.quantization import exl3 as Q

    made, columns = [], []

    class Ext:
        reconstruct_had_slice = staticmethod(lambda buf, tr, su, sv, k, mcg, mul1, n0: columns.append((n0, int(buf.shape[1]), int(sv.shape[0]))))
        hgemm_recon = staticmethod(lambda a, b, c: None)

    class W:
        is_cuda, bits, shape = True, 3, (n_out, k_in)
        part = staticmethod(lambda which: torch.empty(n_out, device="meta"))

    monkeypatch.setattr(exl3_cuda, "ext", lambda: Ext)
    monkeypatch.setattr(Q, "_unpack_buffer", lambda dev, n: made.append(2 * n) or torch.empty(n, dtype=torch.float16, device="meta"))
    X3._unpacked_gemm(torch.empty((3, k_in), dtype=torch.float16, device="meta"), W(), torch.empty((3, n_out), dtype=torch.float16, device="meta"))
    assert max(made) <= X3.UNPACK_MIB << 20 and all(n0 % 128 == 0 and left == n_out - n0 for n0, _n, left in columns)
    assert sum(n for _n0, n, _l in columns) == n_out and [n0 for n0, _n, _l in columns] == [sum(n for _a, n, _l in columns[:i]) for i in range(len(columns))]
    had = exl3_cuda.host_work_buffers_plan_mib()
    monkeypatch.setattr(FP, "_MODEL_PROFILE", {"exl3_buffers_mib": FC.ml5_exl3_buffers_mib()})
    now = exl3_cuda.host_work_buffers_plan_mib()
    assert now == 224 and had == 256 and now >= exl3_cuda.PLAN_SCRATCH_MIB + exl3_cuda.PLAN_GROUPED_MIB + X3.UNPACK_MIB, "less than before, and all of it is in there"


@pytest.mark.parametrize("piece", ["1024", "9", "1"])
def test_a_packed_mixer_in_pieces(card, monkeypatch, piece):  # noqa: F811
    """The rows as the packed products wrote them, rounded a piece at a time, against the way before: each product rounded on its own, then concatenated."""
    m = _mixer(monkeypatch)
    _packed(monkeypatch, m)
    monkeypatch.setattr(X3, "linear", lambda x, w, bias=None, out_dtype=None: torch.nn.functional.linear(x.float(), w.dequant()).to(torch.float16).to(out_dtype or x.dtype))   # (as the card: fp16 first)
    x = (torch.randn(47, 128, generator=torch.Generator().manual_seed(2)) * 0.5).to(torch.bfloat16)
    track = {0: [(17, torch.tensor([3])), (32, torch.tensor([4]))]}
    monkeypatch.setenv(SWITCH, "0")
    assert m.packed_rows(x) is None
    want = run(m, x, [0, 40, 47], [True, False], track, True, monkeypatch)
    monkeypatch.setenv(SWITCH, piece)
    assert m.packed_rows(x).dtype == torch.float16
    card.calls.clear()
    got = run(m, x, [0, 40, 47], [True, False], track, True, monkeypatch)
    for a, b in zip(got, want):
        assert torch.equal(a, b)
    assert max(n for k, n in card.calls if k == "prep") == min(int(piece), 40)


def test_who_goes_another_way(card, monkeypatch):  # noqa: F811
    m = _mixer(monkeypatch)
    x = torch.zeros(20, 128, dtype=torch.bfloat16)
    assert m.packed_rows(x) is None                        # its projections are not packed
    _packed(monkeypatch, m)
    assert m.packed_rows(x) is not None
    assert m.packed_rows(x.float()) is None
    for what in ("few rows", "no conv prep", "no prompt kernels", "no card"):
        with monkeypatch.context() as mp:
            if what == "few rows":
                mp.setattr(X3, "_few_rows", lambda rows: True)
            elif what == "no conv prep":
                mp.setenv("FLLIPER_ML5_GDP_CONV_PREP", "0")
            elif what == "no prompt kernels":
                mp.setattr(M.GDPMixer, "prompt_unfit", lambda self, dev: "no")
            else:
                mp.setattr(M._mmvf, "_interp", lambda: False)
            assert m.packed_rows(x) is None, what


@pytest.mark.parametrize("raw, packed, plain", [(None, 1024, 0), ("", 1024, 0), ("512", 512, 512), ("0", 0, 0), ("off", 0, 0), ("x", 1024, 0)])
def test_the_switch(monkeypatch, raw, packed, plain):
    from flliper.srt import formhp_pf2b_switches as sw

    monkeypatch.delenv(SWITCH, raising=False)
    if raw is not None:
        monkeypatch.setenv(SWITCH, raw)
    assert (M.gdp_piece_rows(True), M.gdp_piece_rows(False)) == (packed, plain)
    assert SWITCH in sw.NAMES
