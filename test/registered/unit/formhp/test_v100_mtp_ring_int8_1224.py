"""FORMHP-MTP-RING: the MTP drafter's K/V of Mistral Large 5 (the 95B and the 422B) in int8 with an FP16 scale per 64 values.

A drafter's K/V is int8, not FP8, not BF16. Qwen's ring had that form already; here the one K/V head x 256 of Mistral gets it, in rows of 272 B (264 B of codes and
scales, padded to 16), and the target's own writer writes them. CPU only: the writer and both readers run in the Triton interpreter."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from flliper.srt import formhp_kvint8 as ki
from flliper.srt.speculative import formhp_mtp_ring as mr
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="stage-a-test-cpu")


@pytest.fixture()
def mistral(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_MTP_RING", "1")
    monkeypatch.delenv(mr.CELLS_ENV, raising=False)
    monkeypatch.setattr(ki, "switch_on", lambda: False)
    monkeypatch.setattr(ki, "args_kv_dtype", lambda: "auto")
    monkeypatch.setattr(mr, "_sparse_mqa_model", lambda: True)
    return monkeypatch


def test_the_cells_are_int8_unless_bf16_is_asked_for(mistral):
    assert mr.ring_form() == "int8" and mr.ring_wanted()
    for word, form in (("int8", "int8"), ("bf16", "bf16"), ("BF16 ", "bf16")):
        mistral.setenv(mr.CELLS_ENV, word)
        assert mr.ring_form() == form
    mistral.setenv(mr.CELLS_ENV, "fp8")
    with pytest.raises(ValueError, match="not one of int8, bf16"):
        mr.ring_form()


def test_the_word_moves_mistrals_ring_alone(mistral):
    mistral.setenv(mr.CELLS_ENV, "bf16")
    mistral.setattr(ki, "switch_on", lambda: True)                       # Qwen under --kv-cache-dtype int8_g64
    assert mr.ring_form() == "int8"
    mistral.setattr(ki, "switch_on", lambda: False)
    mistral.setattr(mr, "_sparse_mqa_model", lambda: False)              # another model under auto keeps its draft pool
    assert mr.ring_form() is None


@pytest.mark.parametrize("seats, mib, bf16", [(8, 153.4, 288.8), (2, 51.1, 96.3)])
def test_what_it_takes(seats, mib, bf16):
    g = mr.geometry(seats + 1, 32768, mr.RING_MAX_T, kv_heads=1, head_dim=256)
    assert g.row_bytes == 272 and g.row_bytes % mr.ALIGN == 0 and g.fmt == "int8"
    assert g.bytes_total / 2**20 == pytest.approx(mib, abs=0.05) and g.bytes_bf16() / 2**20 == pytest.approx(bf16, abs=0.05)
    assert mr.geometry(3, 128, 2).row_bytes == 528, "Qwen's two heads as before"


@pytest.mark.parametrize("word, heads", [("", 1), ("bf16", 1), ("", 2)])
def test_the_plan_books_what_the_worker_makes(mistral, word, heads):
    from flliper.srt import formhp_construct as fc
    from flliper.srt import formhp_model_geometry as fmg

    mistral.setenv(mr.CELLS_ENV, word)
    mistral.setenv("FLLIPER_FORMHP_MTP_WINDOW", "64")
    mistral.setattr(fmg, "from_checkpoint", lambda path: SimpleNamespace(kv_heads=heads, head_dim=256))
    booked = fc.mtp_ring_geometry("/m", 8)
    ring = mr.MtpDraftRing(mr.geometry(9, mr.ring_window(), mr.RING_MAX_T, kv_heads=heads, head_dim=256, fmt=mr.ring_form()))
    assert booked == ring.geo and booked.bytes_total == ring.bytes()
    mistral.setenv("FLLIPER_FORMHP_MTP_RING", "0")
    assert fc.mtp_ring_geometry("/m", 8) is None


def test_the_solved_plan_carries_it(mistral):
    from flliper.srt import formhp_construct as fc

    def post():
        p = fc.solve_boot_plan(fc.BootInputs(budgets_mib=(32607, 20480, 20480), drafter="mtp", seats=6)).plan.posts
        return p.mtp_gib * 2**30, p.source

    (small, says), _ = post(), mistral.setenv(mr.CELLS_ENV, "bf16")
    (big, said), cells = post(), 2 * (7 * mr.geometry(7, mr.ring_window(), mr.RING_MAX_T).cells + 1)
    assert big - small == pytest.approx(cells * (1024 - 528), abs=1.0)   # (no checkpoint here: two heads)
    assert "MiB (int8, 2 x 256)" in says and "MiB (bf16, 2 x 256)" in said


def rows(n, heads, dim, seed, spread=True):
    """Rows as a layer's projections give them: one value far above the others here and there, a group of zeros, rows of very different size."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn((n, heads, dim), generator=g) * (torch.rand((n, 1, 1), generator=g) * 4 if spread else 1.0)
    x[torch.rand((n, heads, dim), generator=g) < 0.004] *= 30
    x[1::7, :, :64] = 0
    return x.to(torch.bfloat16)


@pytest.mark.parametrize("dim", [64, 256])
@pytest.mark.parametrize("interpreted", [False, True])
def test_the_targets_writer_fills_the_ring(monkeypatch, dim, interpreted):
    if interpreted:
        pytest.importorskip("triton")
        monkeypatch.setenv("TRITON_INTERPRET", "1")
    ring = mr.MtpDraftRing(mr.geometry(3, 40, 2, kv_heads=1, head_dim=dim))
    k, v = rows(6, 1, dim, 1), rows(6, 1, dim, 2)
    seat, pos = torch.tensor([0, 2, 2, 1, 3, 1]), torch.tensor([5, 0, ring.geo.cells + 7, 9, 4, -1])   # (a wrapped position; a seat and a position outside the ring)
    ring.write(seat, pos, k, v)
    at = [5, 2 * ring.geo.cells, 2 * ring.geo.cells + 7, ring.geo.cells + 9]
    for buf, x in ((ring.k, k), (ring.v, v)):
        assert torch.equal(buf[at], ki.quantize_rows(x[:4], mr.ALIGN))
        rest = torch.ones(buf.shape[0], dtype=torch.bool)
        rest[at + [ring.hole]] = False
        assert not bool(buf[rest].any()), "a row outside the ring goes to the hole, nowhere else"
        assert not bool(buf[:, dim + dim // 64 * 2:].any()), "the pad stays zero"
    back = mr.unpack_rows(ring.k[at], 1, dim, "int8")
    step = ki.quantize_rows(k[:4], mr.ALIGN)[:, dim: dim + dim // 64 * 2].contiguous().view(torch.float16).float().repeat_interleave(64, 1)
    assert bool(((back[:, 0] - k[:4, 0].float()).abs() <= 0.5001 * step).all())


@pytest.mark.parametrize("kernel", ["split", "single"])
def test_the_readers_kernels_read_mistrals_rows(monkeypatch, kernel):
    """Sixteen query heads over the one K/V head, 272-byte rows whose scales lie before the pad: the kernels against the torch form, over a wrapped window, a seat that starts late and an empty one."""
    pytest.importorskip("triton")
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_MTP_RING_KERNEL", kernel)
    dim = 256
    ring = mr.MtpDraftRing(mr.geometry(3, 100, 2, kv_heads=1, head_dim=dim))
    n = ring.geo.cells + 30
    k, v = rows(n, 1, dim, 3) * 0.5, rows(n, 1, dim, 4)
    ring.write(torch.zeros(n, dtype=torch.long), torch.arange(n), k, v)
    ring.write(torch.ones(50, dtype=torch.long), torch.arange(50), k[:50] * 2, v[:50])
    ring.reset(1, 20)
    q = torch.randn((4, 16, dim), generator=torch.Generator().manual_seed(5)) * 0.6
    seat, pos = torch.tensor([0, 1, 1, 2]), torch.tensor([n - 1, 49, 10, -1])
    got, ref = mr.window_attention(q, ring, seat, pos), mr.window_attention_reference(q, ring, seat, pos)
    size = v.float().abs().max()
    assert float((got - ref).abs().max()) < 2e-3 * float(size), float((got - ref).abs().max())
    assert not bool(got[2:].any()), "a window that is empty is a row of zeros"
    lo = n - ring.geo.window                                              # and the torch form is attention over what was written, a step of int8 away
    att = torch.softmax(q[0].float() @ k[lo:, 0].float().T * dim ** -0.5, -1) @ v[lo:, 0].float()
    assert float((ref[0] - att).abs().max()) < 0.02 * float(size)


def test_the_start_says_what_the_cells_are(mistral):
    line = mr.on_line(mr.MtpDraftRing(mr.geometry(2, 64, 2, kv_heads=1, head_dim=256, fmt=mr.ring_form())))
    assert "format=int8" in line and "row_bytes=272" in line
    assert "format=bf16" in mr.on_line(mr.MtpDraftRing(mr.geometry(2, 64, 2, kv_heads=1, head_dim=256, fmt="bf16")))


# ------------------------------------------------------------------------------------------------------------------------------ the card is asked before the ring is made
FAULTS = [("nothing", None), ("reader", "attention is off by"), ("writer", "more than one step off"), ("spill", "a K row nobody wrote"), ("build", "RuntimeError: no such kernel")]


@pytest.fixture()
def card(monkeypatch):
    """A "card" that is this machine: the reader and the writer in torch, and the one thing it does wrong."""
    ring_was = dict(mr._ACTIVE)
    mr._ACTIVE.update(ring=None, rids={})
    mr._ACTIVE.pop("fell", None)
    monkeypatch.setenv("FLLIPER_FORMHP_MTP_WINDOW", "300")
    monkeypatch.delenv(mr.CELLS_ENV, raising=False)
    plain, store, looked = mr.window_attention, ki.quant_store, []

    def with_fault(fault):
        def reader(q, ring, *a, **kw):
            looked.append(ring.geo)
            if fault == "build":
                raise RuntimeError("no such kernel")
            return plain(q, ring, *a, **kw) * (1.05 if fault == "reader" else 1.0)

        def writer(k, v, k_buf, v_buf, loc, *a, **kw):
            on_card = getattr(k_buf, "_base", None) is not None and k_buf._base is getattr(with_fault, "k", None)
            store(k * (1.05 if fault == "writer" and on_card else 1.0), v, k_buf, v_buf, loc, *a, **kw)
            if fault == "spill" and on_card:
                k_buf[0 if int(loc[0]) else -2] = 3

        made = mr.MtpDraftRing.__init__

        def first_is_the_card(self, geo, device="cpu"):
            made(self, geo, device)
            if getattr(with_fault, "k", None) is None:
                with_fault.k = self.k

        monkeypatch.setattr(mr, "window_attention", reader)
        monkeypatch.setattr(ki, "quant_store", writer)
        monkeypatch.setattr(mr.MtpDraftRing, "__init__", first_is_the_card)
        with_fault.k = None
        return looked

    yield with_fault
    mr._ACTIVE.clear()
    mr._ACTIVE.update(ring_was)


def geo_of(heads=1):
    return mr.geometry(3, 300, mr.RING_MAX_T, kv_heads=heads, head_dim=256, fmt="int8")


@pytest.mark.parametrize("fault, says", FAULTS)
def test_what_a_card_does_wrong_is_named(card, fault, says):
    looked = card(fault)
    why = mr.cells_fault(geo_of(), "cpu", 16)
    assert (why is None) if says is None else (why is not None and says in why), why
    assert not looked or (looked[0].window, looked[0].kv_heads, looked[0].seats) == (300, 1, 2), "the served window's own kernels"


@pytest.mark.parametrize("fault, says", FAULTS)
def test_a_card_that_does_it_wrong_starts_with_bf16_cells(card, monkeypatch, caplog, fault, says):
    """The start goes on, loudly; and the next one who asks for the ring gets the one there is."""
    card(fault)
    monkeypatch.setattr(mr, "norm_device", lambda d: SimpleNamespace(type="cuda", __eq__=None))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    asked, plain = [], mr._cells_fault
    monkeypatch.setattr(mr, "_cells_fault", lambda geo, dev, heads: asked.append(heads) or plain(geo, torch.device("cpu"), heads))
    with caplog.at_level("ERROR"):
        got = mr.settle(geo_of(), "cuda", 16)
    assert asked == [16] and got == (geo_of() if says is None else mr.geometry(3, 300, mr.RING_MAX_T, kv_heads=1, head_dim=256, fmt="bf16"))
    said = [r.getMessage() for r in caplog.records if "FALLBACK" in r.getMessage()]
    assert (said == []) if says is None else (len(said) == 1 and says in said[0] and "FORMHP-MTP-RING FALLBACK" in said[0])
    mr._ACTIVE["ring"] = object()
    assert mr.settle(geo_of(), "cuda", 16) == got and asked == [16]
    assert mr.settle(mr.geometry(3, 300, fmt="bf16"), "cuda").fmt == "bf16"


def test_who_insists_on_int8_gets_no_other_start(card, monkeypatch):
    card("reader")
    monkeypatch.setenv(mr.CELLS_ENV, "int8")
    monkeypatch.setattr(mr, "norm_device", lambda d: SimpleNamespace(type="cuda"))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(mr, "cells_fault", lambda geo, dev, heads: "its attention is off by 3")
    with pytest.raises(RuntimeError, match="off by 3 .FLLIPER_FORMHP_MTP_RING_CELLS=bf16 starts with the cells of before"):
        mr.settle(geo_of(), "cuda")


def test_the_worker_installs_what_the_card_can_do(card, monkeypatch):
    """install_once, what EAGLEWorkerV2._configure_mtp_ring calls: the ring has the cells the card was found good for."""
    card("nothing")
    monkeypatch.setattr(mr, "settle", lambda geo, device, heads=None: __import__("dataclasses").replace(geo, fmt="bf16") if heads == 32 else geo)
    ring = mr.install_once(geo_of(), "cpu", heads=32)
    assert ring.geo.fmt == "bf16" and ring.k.shape[1] == 512 and mr.install_once(geo_of(), "cpu", heads=32) is ring
