# SPDX-License-Identifier: Apache-2.0
"""nemochonk-422b-1225: the MTP head's routed experts out of an EXL3 file, all of them or a part."""
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.expfmt.kernel_impl import exl3_arena as XA  # noqa: E402
from flliper.srt.models import mistral_large_5 as M  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")
H, I, E = 256, 384, 6


def _tensors(g, a, b, k):
    sg = lambda n: torch.where(torch.rand(n, generator=g) < 0.5, -1.0, 1.0)   # noqa: E731
    return {"trellis": torch.randint(-32768, 32768, (a // 16, b // 16, int(16 * k)), generator=g, dtype=torch.int32).to(torch.int16),
            "suh": ((torch.rand(a, generator=g) + 0.5) * sg(a) * 0.05).half(), "svh": ((torch.rand(b, generator=g) + 0.5) * sg(b)).half()}


def _file(path, have, k, k2=None):
    from safetensors.torch import save_file

    g, out = torch.Generator().manual_seed(3), {}
    for e in range(E):
        for m, (a, b) in (("w1", (H, I)), ("w2", (I, H))):
            t = _tensors(g, a, b, k if m == "w1" or k2 is None else k2)
            if e in have:
                out.update({f"experts.{e}.{m}.{n}": v for n, v in t.items()})
    save_file(out, str(path), metadata={"codebook": "mul1"})
    return str(path)


def _moe():
    u8 = lambda *s: torch.nn.Parameter(torch.zeros(*s, dtype=torch.uint8), requires_grad=False)   # noqa: E731
    m = torch.nn.Module()
    m.num_experts, m.marlin, m.experts_x3 = E, None, None
    m.experts_w1_packed, m.experts_w2_packed, m.experts_w1_scale, m.experts_w2_scale = u8(E, I, H // 2), u8(E, H, I // 2), u8(E, I, H // 32), u8(E, H, I // 32)
    return m


@pytest.mark.parametrize("k", [2, 3, 2.5])
def test_a_part_of_the_experts_gives_what_all_give_without_the_others(tmp_path, monkeypatch, k):
    seen = []
    monkeypatch.setattr(XA, "masked_moe", lambda x, arena, ids, w, out_fp32: seen.append((arena, ids, w)) or x)
    full, part = _moe(), _moe()
    assert M.mtp_experts_from_exl3(full, _file(tmp_path / "a", range(E), k), torch.device("cpu")) == E and "x3_slot" not in full.__dict__
    assert M.mtp_experts_from_exl3(part, _file(tmp_path / "b", (1, 4, 5), k), torch.device("cpu")) == 3
    assert part.experts_x3.k13 == k and part.experts_x3.num_experts == 3 and part.experts_w1_packed.numel() == 0
    assert part.x3_slot.tolist() == [-1, 0, -1, -1, 1, 2]
    for e, s in ((1, 0), (4, 1), (5, 2)):
        assert all(torch.equal(a[e], b[s]) for a, b in zip(full.experts_x3.tensors(), part.experts_x3.tensors()))
    ids, w, x = torch.tensor([[1, 0], [5, 4]], dtype=torch.int32), torch.ones(2, 2), torch.zeros(2, H)
    M.LatentShortcutMoE.routed(part, x, ids, w)
    M.LatentShortcutMoE.routed(full, x, ids, w)
    assert seen[0][1].tolist() == [[0, -1], [2, 1]] and seen[1][1].tolist() == ids.tolist()


def test_a_file_of_another_head_is_refused(tmp_path):
    m = _moe()
    m.num_experts = 4
    with pytest.raises(ValueError):
        M.mtp_experts_from_exl3(m, _file(tmp_path / "c", range(E), 3), torch.device("cpu"))


def test_two_rates_and_half_steps_and_who_computes_them(tmp_path, monkeypatch):
    real = XA.activation_f64
    monkeypatch.setattr(XA, "activation_f64", lambda shards, clamp=None: real(shards, 16.0))             # (a boot reads it from the checkpoint)
    m = _moe()
    assert M.mtp_experts_from_exl3(m, _file(tmp_path / "d", range(E), 2, 1.5), torch.device("cpu")) == E
    b = m.experts_x3
    assert (b.k13, b.k2) == (2, 1.5) and isinstance(b.k13, int) and (b.hidden, b.inter) == (H, I)
    assert XA.check_block(b, H) is None                                       # the reference reads the half steps too
    xh, ih, wh = torch.randn(3, H).half().float(), torch.tensor([[0, 5], [2, -1], [1, 3]], dtype=torch.int32), torch.ones(3, 2)
    assert torch.isfinite(XA.masked_moe(xh, b, ih, wh, out_fp32=True)).all()
    full = _moe()
    M.mtp_experts_from_exl3(full, _file(tmp_path / "e", range(E), 3), torch.device("cpu"))
    x, ids, w = torch.randn(3, H).half().float(), torch.tensor([[0, 5], [2, -1], [1, 3]], dtype=torch.int32), torch.ones(3, 2)
    assert XA.check_block(full.experts_x3, H) is None and torch.isfinite(XA.masked_moe(x, full.experts_x3, ids, w, out_fp32=True)).all()


def test_the_plan_books_the_file_not_the_checkpoints_experts(tmp_path, monkeypatch):
    from flliper.srt import formhp_construct as FC

    monkeypatch.delenv(M.MTP_EXL3_ENV, raising=False)
    assert FC._mtp_exl3_bytes() == 0
    f = _file(tmp_path / "g", range(E), 3)
    monkeypatch.setenv(M.MTP_EXL3_ENV, f)
    assert FC._mtp_exl3_bytes() == os.path.getsize(f)


def test_a_serving_deadline_above_the_default_is_the_captured_waits_floor(monkeypatch):
    from flliper.srt import formhp_boot_window as BW

    monkeypatch.setitem(BW._STATE, "path", "")
    monkeypatch.setattr(BW, "SERVING_DEADLINE_S", 10.0)
    assert BW.host_floor_ns() == 0
    monkeypatch.setattr(BW, "SERVING_DEADLINE_S", 60.0)
    assert BW.host_floor_ns() == 60_000_000_000
