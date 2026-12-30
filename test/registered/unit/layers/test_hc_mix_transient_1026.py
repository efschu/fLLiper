# SPDX-License-Identifier: Apache-2.0
"""formhp-dense-1026 (formb22 OOM 26.10.): the hyper-connection MIX of a prefill chunk in row blocks, and the plan's booking of its transient.
CPU only.

formb22 died in ``GatedResidual.mix`` (quantized path): a 16k-row chunk asked 260 MiB with 49 MiB free; the chain it ran peaked at 1050 MiB and no
plan post held it. Pinned:
  * the blocked / early-freed / in-place chain is BIT-IDENTICAL to the original statements, at row counts below, at and far above the block size
    (row-wise ops, even split, no block in the <= 16-row W8A16 lane);
  * its MEASURED peak (live bytes of every tensor the executed chain creates, over a stub linear that allocates what the W8A8 lane allocates) is
    <= the plan's booking for 4096 and 16384 rows, within 10 % of it (the booking is not slack), and the original chain's measured peak is
    >= 8x the booking at 4096 rows (37x at 16384) (so the test would see the incident again);
  * the plan books it: ``FormHPPosts.measured_formb`` carries the post, the host card's fixed terms and the plan line name it, ``solve_boot_plan``
    adds the boot note with the booked MiB, blocking off books the whole-chunk peak;
  * block sizes: even split, never <= 16 rows, budget 0 = one block.
"""

from __future__ import annotations

import os
# formhp-vramledger-1029: this file compares the default-posts plan with a caller-posts plan (the corridor arithmetic) --
# the Notaus path; the VRAM ledger plan (default ON) is tested in test_formhp_vramledger_1029.py
os.environ.setdefault("FLLIPER_FORMHP_VRAMLEDGER", "0")

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import types
import weakref

import pytest
import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from flliper.srt.layers import hc_mix_transient as tr
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=90, suite="base-a-test-cpu")

HC, HS, LOW = 4, 2560, 320
MIB = 1 << 20


# ----------------------------------------------------------------------------------------------------------------------------
# a GatedResidual with row-wise stub linears that allocate what the W8A8 lane allocates (q e4m3 + per-token scale + the output)
# ----------------------------------------------------------------------------------------------------------------------------
def _stub_linear(out_features: int, in_features: int, seed: int):
    """A row-wise stand-in for the W8A8 lane: allocates exactly what the lane allocates (the e4m3 activations, the per-token scale, the output) and
    nothing else of size, computes a deterministic row-wise function."""
    g = torch.Generator().manual_seed(seed)
    const = (torch.randn(out_features, generator=g) * 0.1).to(torch.bfloat16)
    width = in_features // 64 if in_features % 64 == 0 else in_features
    cols = torch.arange(out_features) % width          # built once, outside the measured chain

    def lin(x):
        rows, k = x.shape
        q = torch.empty((rows, k), dtype=torch.float8_e4m3fn)          # the per-token activation quantiser's output
        xs = torch.empty((rows, 1), dtype=torch.float32)                # its scales
        grp = x[:, ::64] if k % 64 == 0 else x                          # a strided VIEW [rows, k / 64]: allocates nothing
        y = torch.empty((rows, out_features), dtype=x.dtype)
        torch.index_select(grp, 1, cols, out=y)
        y.mul_(0.01).add_(const)
        del q, xs, grp
        return y, None

    return lin


def _gr():
    from flliper.srt.layers.hyperconnection import GatedResidual

    gr = object.__new__(GatedResidual)
    gr.hc_count, gr.hidden_size, gr.params_dtype = HC, HS, torch.bfloat16
    gr.input_mix_weight_down = _stub_linear(LOW, HC * HS, 1)
    gr.input_mix_weight_up = _stub_linear(HC * HS, LOW, 2)
    gr.config = types.SimpleNamespace(hc_lowrank=LOW)
    return gr


def _legacy(gr, normed):
    """The statements of the quantized mix as they were at 1ebe39559 (the ones that died on formb22)."""
    hc, hs = gr.hc_count, gr.hidden_size
    down, _ = gr.input_mix_weight_down(normed)
    w = F.silu(down / hc)
    up, _ = gr.input_mix_weight_up(w)
    w = torch.sigmoid(up).unflatten(-1, (hc, hs))
    mixed_input = (w * normed.unflatten(-1, (hc, hs))).mean(dim=-2)
    return mixed_input.to(gr.params_dtype)


class LivePeak(TorchDispatchMode):
    """Peak of the live bytes of every tensor STORAGE created while active (a storage is live while any tensor viewing it is)."""

    def __init__(self):
        super().__init__()
        self.live = 0
        self.peak = 0
        self._refs = {}

    def _track(self, t):
        if not isinstance(t, torch.Tensor) or t.numel() == 0:
            return
        key = t.untyped_storage().data_ptr()
        n = self._refs.get(key)
        if n is None:
            self._refs[key] = [1, t.untyped_storage().nbytes()]
            self.live += t.untyped_storage().nbytes()
            self.peak = max(self.peak, self.live)
        else:
            n[0] += 1
        weakref.finalize(t, self._drop, key)

    def ignore(self, t):
        """The caller's input: its storage is not a transient of the chain, however many views of it the chain takes."""
        self._refs[t.untyped_storage().data_ptr()] = [10**9, 0]

    def _drop(self, key):
        n = self._refs.get(key)
        if n is None:
            return
        n[0] -= 1
        if n[0] <= 0:
            self.live -= n[1]
            del self._refs[key]

    def __torch_dispatch__(self, func, types_, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        for t in (out if isinstance(out, (tuple, list)) else (out,)):
            self._track(t)
        return out


def _measure(fn, normed):
    """Peak live bytes of the tensors ``fn(normed)`` creates beyond ``normed`` itself and the returned output."""
    with LivePeak() as lp:
        lp.ignore(normed)
        out = fn(normed)
        peak = lp.peak
        outbytes = out.untyped_storage().nbytes()
    return peak, outbytes


def _normed(rows, seed=3):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(rows, HC * HS, generator=g) * 1.5).to(torch.bfloat16)


# ----------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("rows,budget", [(5, 32), (100, 32), (500, 1), (3000, 1), (3000, 32), (3000, 0)])
def test_the_blocked_chain_is_bit_identical_to_the_original_statements(monkeypatch, rows, budget):
    from flliper.srt.environ import envs

    monkeypatch.setattr(envs.FLLIPER_FORMHP_HC_MIX_BLOCK_MIB, "get", lambda: budget)
    gr = _gr()
    x = _normed(rows)
    got = gr._mix_quantized_unfused(x)
    want = _legacy(gr, x)
    assert got.dtype == want.dtype and got.shape == want.shape
    assert torch.equal(got, want)
    if budget == 1 and rows >= 500:
        assert tr.block_rows(rows, 1) == tr.MIN_BLOCK_ROWS and len(tr.block_sizes(rows, tr.MIN_BLOCK_ROWS)) > 1   # it did run in blocks


@pytest.mark.parametrize("rows", [4096, 16384])
def test_measured_peak_is_under_the_booking_and_the_booking_is_not_slack(rows):
    gr = _gr()
    x = _normed(rows)
    book_mib = tr.transient_mib(rows, tr.DEFAULT_BLOCK_MIB, HC, HS, LOW)
    peak, outbytes = _measure(gr._mix_quantized_unfused, x)
    transient = peak - outbytes        # the output rows are the layer's activation, not a transient
    assert transient <= book_mib * MIB, (rows, transient / MIB, book_mib)
    assert transient >= 0.9 * book_mib * MIB, (rows, transient / MIB, book_mib)
    # the original chain at the same rows: the incident's size (the 16384-row legacy is asserted analytically below, it needs 1 GiB of RAM)
    if rows == 4096:
        lpeak, lout = _measure(lambda t: _legacy(gr, t), x)
        assert (lpeak - lout) >= 8 * book_mib * MIB
        assert abs(lpeak / MIB - tr.legacy_transient_mib(rows, HC, HS, LOW)) < 0.01 * tr.legacy_transient_mib(rows, HC, HS, LOW)  # model incl. the mean


def test_the_legacy_chain_at_16384_rows_is_the_incident():
    assert round(tr.legacy_transient_mib(16384, HC, HS, LOW)) == 1050
    assert tr.legacy_transient_mib(16384, HC, HS, LOW) > 30 * tr.transient_mib(16384, tr.DEFAULT_BLOCK_MIB, HC, HS, LOW)


def test_blocks_are_an_even_split_and_never_in_the_small_t_lane():
    for rows in (17, 64, 65, 1564, 1565, 4096, 16384, 65536):
        blk = tr.block_rows(rows, 32)
        sizes = tr.block_sizes(rows, blk)
        assert sum(sizes) == rows and max(sizes) - min(sizes) <= 1 and max(sizes) <= max(blk, 1)
        if len(sizes) > 1:
            assert min(sizes) > 16
    assert tr.block_rows(16384, 0) == 16384 and tr.block_sizes(16384, 16384) == [16384]
    assert tr.block_rows(10, 32) == 10


def test_stage_model_numbers():
    s = tr.stage_bytes_per_row(HC, HS, LOW)
    assert s == {"down_linear": 10240 + 4 + 640, "up_linear": 640 + 320 + 4 + 20480, "gate_mix": 20480}
    assert tr.peak_bytes_per_row(HC, HS, LOW) == 21444 and tr.legacy_peak_bytes_per_row(HC, HS, LOW) == 67200


# ----------------------------------------------------------------------------------------------------------------------------
def test_the_plan_books_the_mix_transient_on_the_host_card(monkeypatch):
    from flliper.srt import formhp_construct as fc
    from flliper.srt import formhp_plan as fp

    monkeypatch.delenv("FLLIPER_FORMHP_HC_MIX_BLOCK_MIB", raising=False)
    # the fixed post exists without the chunk room (formhp-hostslots-1026: with it the chunk fit prices it and the room lends it)
    boot = fc.solve_boot_plan(fc.BootInputs(budgets_mib=(32607, 20480, 20480), context_tokens=65536, prefill_chunk_tokens=16384,
                                            chunk_room=False))
    posts = boot.plan.posts
    booked = posts.hc_mix_transient_gib * 1024
    assert abs(booked - fp.hc_mix_transient_mib(16384)) < 1e-9 and 25 < booked < 35
    notes = [n for n in boot.notes if n.startswith("FORMHP-HC-MIX booked")]
    assert len(notes) == 1 and f"{booked:.1f} MiB" in notes[0] and "16384-row" in notes[0] and "1050 MiB" in notes[0]
    from flliper.srt.formhp_plan import FormHPPlan  # noqa: F401  (the plan line is a method of the boot plan)

    assert "hc mix transient" in "\n".join(fc.plan_lines(boot))
    # the host card pays for it
    off = fc.solve_boot_plan(fc.BootInputs(budgets_mib=(32607, 20480, 20480), context_tokens=65536, prefill_chunk_tokens=16384,
                                           posts=__import__("dataclasses").replace(posts, hc_mix_transient_gib=0.0)))
    assert abs((boot.plan.fixed_gib[0] - off.plan.fixed_gib[0]) - posts.hc_mix_transient_gib) < 1e-9
    # booking >= the measured peak of the executed chain at the planned chunk (the row-count test above measures it; here the numbers meet)
    assert booked >= tr.transient_mib(16384, 32, HC, HS, LOW) - 1e-9


def test_blocking_off_books_the_whole_chunk(monkeypatch):
    from flliper.srt import formhp_plan as fp

    monkeypatch.setenv("FLLIPER_FORMHP_HC_MIX_BLOCK_MIB", "0")
    assert round(fp.hc_mix_transient_mib(16384)) == round(21444 * 16384 / MIB)         # one block: the early-freed chain at 16384 rows
    monkeypatch.delenv("FLLIPER_FORMHP_HC_MIX_BLOCK_MIB")
    assert fp.hc_mix_transient_mib(16384) < 32 and fp.hc_mix_transient_mib(4096) < 32


def test_spec_posts_do_not_book_it():
    from flliper.srt import formhp_plan as fp

    assert fp.FormHPPosts.section_2_3(mtp_gib=2.51).hc_mix_transient_gib == 0.0
