# SPDX-License-Identifier: Apache-2.0
"""EXL3 routed experts at the half-step rates 1.5 / 2.5 / 3.5 and gated experts with an activation limit (DeepSeek V4 / V4.1 ``swiglu_limit``):
codec, rows, format word, CPU kernel -- CPU only. The arithmetic is held to the float64 oracle of the reference codec; the bit positions to a
literal reading of the stream (ExLlamaV3 v1.7.6 ``frac.cu``: element i takes floor(K) bits, the odd ones one more, its state is the 16 bits before its end)."""

from __future__ import annotations

import os

import numpy as np
import pytest
import torch

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt.expfmt import entry as EE  # noqa: E402
from flliper.srt.expfmt import exl3_codec as C  # noqa: E402
from flliper.srt.expfmt.descriptor import ExpertFormatError, FormatDescriptor, FormatStageRefused  # noqa: E402
from flliper.srt.expfmt.kernel_impl import exl3_arena as XA  # noqa: E402
from flliper.srt.expfmt.kernel_impl import exl3_cpu as XC  # noqa: E402
from flliper.srt.expfmt.kernel_impl import exl3_cuda as XG  # noqa: E402
from flliper.srt.expfmt.kernel_impl import exl3_rows as XR  # noqa: E402
from flliper.srt.expfmt.registry import ExpertKind  # noqa: E402

H, I, LIMIT = 256, 384, 10.0
HALF = (1.5, 2.5, 3.5)


@pytest.fixture()
def kind(monkeypatch):
    def put(clamp):
        k = ExpertKind(clamp=float(clamp))
        monkeypatch.setattr(EE, "current_kind", lambda: k)
        return k

    return put


def _states_literal(words: np.ndarray, k: float) -> np.ndarray:
    bits = "".join(f"{int(w):032b}" for w in words)
    ka, end, out = int(k), 0, []
    for i in range(256):
        end += ka + (i & 1 if k != ka else 0)
        out.append(int("".join(bits[(end - 16 + j) % len(bits)] for j in range(16)), 2))
    assert end == len(bits)
    return np.array(out, dtype=np.uint16)


@pytest.mark.parametrize("k", HALF + (2, 3))
def test_states_follow_the_stream(k):
    t = np.random.default_rng(3).integers(-32768, 32768, (2, 3, int(16 * k)), dtype=np.int16)
    got = C.decode_states(t)
    for a in range(2):
        for b in range(3):
            assert np.array_equal(got[a, b], _states_literal(t[a, b].view(np.uint32), k))


def test_a_rate_is_never_cut_to_an_int():
    assert C.as_rate(2.5) == 2.5 and C.as_rate(3.0) == 3 and isinstance(C.as_rate(3.0), int)
    for bad in (2.25, 0, 9, 4.5):
        with pytest.raises(C.Exl3CodecError):
            C.as_rate(bad)
    for w in (8, 20, 72, 136):
        with pytest.raises(C.Exl3CodecError):
            C.rate_of_words(w)
    assert C.linear_bytes(5120, 2304, 2.5) == 3701248                      # one DeepSeek V4.1 projection as shipped
    assert sum(XR.row_bytes(5120, 2304, 2.5, 2.5, 2)) >= 3 * 3701248 == XA.slot_bytes(5120, 2304, 2.5, 2.5, 2)
    assert FormatDescriptor("trellis", 2.5, 256, "float16", "exl3", codebook="mul1").ckpt_matrix_bytes(256, 256) \
        - FormatDescriptor("trellis", 2, 256, "float16", "exl3", codebook="mul1").ckpt_matrix_bytes(256, 256) == 256 * 256 // 16
    with pytest.raises(ExpertFormatError):
        FormatDescriptor("trellis", 4.5, 256, "float16", "exl3", codebook="mul1")
    assert len({XC.type_byte(k, "mul1", d) for k in (1, 1.5, 2, 2.5, 3, 3.5, 4) for d in (False, True)}) == 14


@pytest.mark.parametrize("clamp", (0.0, LIMIT))
@pytest.mark.parametrize("k13,k2", ((2.5, 2.5), (1.5, 3.5), (3, 2.5), (3, 3)))
def test_cpu_kernel_against_the_oracle(kind, k13, k2, clamp):
    knd = kind(clamp)
    if not XC.needs_x3(knd, (k13, k2)):
        pytest.skip("an integer rate without a limit runs the older kernels")
    g = torch.Generator().manual_seed(11)
    e = XC.synthetic_rows(H, I, k13, k2, g, "mul1", 2)
    x = torch.randn(9, H, generator=g)
    blk = XR.block_from_rows(e.gu.reshape(1, -1), e.down.reshape(1, -1), H, I, k13, k2, "mul1")
    wg, wu, wd = XA.slot_weights(blk, 0)
    # rows scaled so that the limit is far away, near and far exceeded on both branches
    peak = max(float(np.abs(x[0].double().numpy() @ wg).max()), 1e-9)
    x = x * (torch.tensor([0.1, 0.5, 1.0, 2.0, 5.0, 20.0, 0.3, 8.0, 1.5]) * LIMIT / peak)[:, None]
    xd = x.double().numpy()
    a, b = xd @ wg, xd @ wu
    assert (a > LIMIT).any() and (np.abs(b) > LIMIT).any() and (np.abs(b) < LIMIT).any()
    ref = torch.from_numpy(XA.activation_f64(2)(a, b) @ wd)
    out = XC.expert_forward(e, x)
    rel = (out.double() - ref).norm(dim=1) / ref.norm(dim=1)
    assert float(rel.max()) < XC.X3_BOUND, rel
    for t in range(len(x)):
        assert torch.equal(XC.expert_forward(e, x[t:t + 1]), out[t:t + 1])   # the token group changes no bit
    if clamp:                                                                # without the limit it is another function: the test can tell
        other = torch.from_numpy(XA.activation_f64(2, 0.0)(a, b) @ wd)
        assert float(((out.double() - other).norm(dim=1) / other.norm(dim=1)).max()) > 0.1


def test_the_limit_reaches_every_stage_or_is_refused(kind):
    from flliper.srt.expfmt.kernel_impl import grouped_cpu as GC

    kind(LIMIT)
    assert XG.kind_words(2, None) == (True, XG.ACT_SILU, XG.ACT_SILU, LIMIT)
    with pytest.raises(FormatStageRefused):
        GC.kind_struct()
    kind(0.0)
    assert XG.kind_words(2, None)[3] == 0.0 and not XC.needs_x3(None, (3, 4)) and XC.needs_x3(None, (2.5, 3))
    GC.kind_struct()
    assert ExpertKind().key == "swiglu" and ExpertKind(clamp=10.0).key == "swiglu:10"
    with pytest.raises(ExpertFormatError):
        ExpertKind(clamp=float("nan"))
