# SPDX-License-Identifier: Apache-2.0
"""formhp-dense-1026 (formb25 OOM 26.10., ``F.conv1d`` in ``Qwen4ExpPLELayer._short_conv`` asked 140 MiB at the 16384-row chunk): the PLE short
conv's extend path held padded_seq, conv_input, conv_output, the gathered rows and the silu result at once (5 x [rows, 10240] bf16 = 100 KiB per row).
CPU only. Pinned:
  * the fixed ``_short_conv`` returns BIT-IDENTICAL rows and writes the BIT-IDENTICAL conv state (window, track snapshot) as the statements of
    6bb2558c8 (kept below verbatim as ``legacy_short_conv``): one request (the view path), several requests of unequal length (the padded path),
    a track snapshot (``conv_input`` is still alive for it), the target-verify branch (intermediate cache) and a one-row decode extend;
  * its MEASURED peak (live bytes of every tensor the executed chain creates, plus ``x``, which the caller holds throughout -- formhp-hcpeak-1028)
    is <= the plan's booking (``ple_short_conv_transient_mib``) at 4096 and 16384 rows and the booking within 1 % of it, on the padded one-request
    and on the packed multi-request path; the legacy chain measured at 4096 rows is 5 copies beside x (the incident);
  * the plan books it: post, host terms, plan line, boot note ``FORMHP-PLE-CONV booked``.
"""

from __future__ import annotations

import os
# formhp-vramledger-1029: this file compares the default-posts plan with a caller-posts plan (the corridor arithmetic) --
# the Notaus path; the VRAM ledger plan (default ON) is tested in test_formhp_vramledger_1029.py
os.environ.setdefault("FLLIPER_FORMHP_VRAMLEDGER", "0")

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import weakref
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

import flliper.srt.models.qwen4_exp as q
from flliper.srt.layers import hc_mix_transient as tr
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=90, suite="base-a-test-cpu")

MIB = 1 << 20
K, DIL = 4, 3
S = (K - 1) * DIL  # 9 window columns

# ---- the statements of 6bb2558c8, verbatim (names resolve in qwen4_exp's namespace) ----------------------------------------------
def legacy_short_conv(
    self,
    x: torch.Tensor,
    forward_batch: ForwardBatch,
    batch: _PLEBatch,
) -> torch.Tensor:
    if x.shape[0] == 0:
        return x
    pool = get_req_to_token_pool()
    conv_state = pool.short_conv_layer_cache(self.layer_id)

    if batch.use_decode_fast_path:
        # With row_width=1 the padded/transpose path is x.unsqueeze(-1),
        # and each state boundary is a one-column shift; conv and SiLU stay native.
        from flliper.kernels.ops.qwen4_ple import (
            can_fuse_qwen4_short_conv_state,
            fused_qwen4_short_conv_state,
        )

        fused_state = can_fuse_qwen4_short_conv_state(
            conv_state, batch.state_indices, x
        )
        if fused_state:
            conv_input = fused_qwen4_short_conv_state(
                conv_state, batch.state_indices, x
            )
        else:
            state = conv_state.index_select(0, batch.state_indices).to(
                dtype=x.dtype
            )
            conv_input = torch.cat([state, x.unsqueeze(-1)], dim=-1)
        conv_output = F.conv1d(
            conv_input,
            self.conv1d.weight.to(dtype=x.dtype),
            bias=None,
            dilation=self.short_conv_dilation,
            groups=self.conv_channels,
        ).squeeze(-1)
        next_state = conv_input[:, :, batch.row_width :]
        if not fused_state:
            conv_state[batch.state_indices] = next_state.to(dtype=conv_state.dtype)

        track = _ple_track_targets(forward_batch, batch)
        if track is not None:
            track_indices, _ = track
            conv_state[track_indices] = next_state.to(dtype=conv_state.dtype)
        return F.silu(conv_output)

    state = conv_state.index_select(0, batch.state_indices).to(dtype=x.dtype)
    padded_seq = x.new_zeros(
        (batch.lengths.shape[0], batch.row_width, self.conv_channels)
    )
    padded_seq[batch.req_indices, batch.token_offsets] = x
    conv_input = torch.cat([state, padded_seq.transpose(1, 2)], dim=-1)
    conv_output = F.conv1d(
        conv_input,
        self.conv1d.weight.to(dtype=x.dtype),
        bias=None,
        dilation=self.short_conv_dilation,
        groups=self.conv_channels,
    ).transpose(1, 2)

    if batch.mode.is_target_verify():
        intermediate_cache = pool.short_conv_layer_intermediate_cache(self.layer_id)
        if intermediate_cache is not None:
            if self.short_conv_state_len:
                intermediate_state = (
                    conv_input.unfold(2, self.short_conv_state_len, 1)[
                        :, :, 1 : batch.row_width + 1
                    ]
                    .permute(0, 2, 1, 3)
                    .contiguous()
                )
            else:
                intermediate_state = x.new_empty(
                    (
                        batch.lengths.shape[0],
                        batch.row_width,
                        self.conv_channels,
                        0,
                    )
                )
            valid_steps = batch.valid_tokens.reshape(
                batch.lengths.shape[0], batch.row_width, 1, 1
            )
            intermediate_state = torch.where(
                valid_steps,
                intermediate_state,
                torch.zeros_like(intermediate_state),
            )
            intermediate_cache[: batch.lengths.shape[0], : batch.row_width].copy_(
                intermediate_state.to(dtype=intermediate_cache.dtype)
            )
    else:
        state_cols = torch.arange(
            self.short_conv_state_len, device=x.device, dtype=torch.long
        )

        def _gather_at(offsets: torch.Tensor) -> torch.Tensor:
            return conv_input.gather(
                2,
                (offsets.unsqueeze(1) + state_cols.unsqueeze(0))
                .unsqueeze(1)
                .expand(-1, self.conv_channels, -1),
            )

        next_state = _gather_at(batch.lengths)
        conv_state[batch.state_indices] = next_state.to(dtype=conv_state.dtype)

        # Same boundary mamba uses, into the slot the radix tree reads.
        track = _ple_track_targets(forward_batch, batch)
        if track is not None:
            track_indices, track_offsets = track
            conv_state[track_indices] = _gather_at(track_offsets).to(
                dtype=conv_state.dtype
            )
        # TURN ANCHOR: the second track's window, same gather (registered
        # as required whether or not the default track ran)
        turn = _ple_turn_rows(forward_batch, "ple_conv")
        if turn is not None:
            conv_state[turn.dst_phys] = (
                conv_input.index_select(0, turn.rows_dev)
                .gather(
                    2,
                    (turn.offsets_dev.unsqueeze(1) + state_cols.unsqueeze(0))
                    .unsqueeze(1)
                    .expand(-1, self.conv_channels, -1),
                )
                .to(dtype=conv_state.dtype)
            )
            turn.done.add("ple_conv")

    return F.silu(conv_output[batch.req_indices, batch.token_offsets])



# the names the legacy body resolves in this module, delegated to the (monkeypatched) ones of qwen4_exp
def get_req_to_token_pool():
    return q.get_req_to_token_pool()


def _ple_track_targets(forward_batch, batch):
    return q._ple_track_targets(forward_batch, batch)


def _ple_turn_rows(forward_batch, kind):
    return q._ple_turn_rows(forward_batch, kind)


# ----------------------------------------------------------------------------------------------------------------------------
class LivePeak(TorchDispatchMode):
    """Peak of the live bytes of every tensor STORAGE created while active (a storage is live while any tensor viewing it is)."""

    def __init__(self):
        super().__init__()
        self.live = 0
        self.peak = 0
        self._refs = {}

    def ignore(self, t):
        self._refs[t.untyped_storage().data_ptr()] = [10**9, 0]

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


class Pool:
    def __init__(self, slots, channels, dtype, intermediate=None):
        g = torch.Generator().manual_seed(4)
        self.cache = torch.randn(slots, channels, S, generator=g).to(dtype)
        self.inter = intermediate

    def short_conv_layer_cache(self, layer_id):
        return self.cache

    def short_conv_layer_intermediate_cache(self, layer_id):
        return self.inter


def _layer(channels, dtype):
    g = torch.Generator().manual_seed(9)
    return SimpleNamespace(layer_id=1, conv1d=SimpleNamespace(weight=(torch.randn(channels, 1, K, generator=g) * 0.3).to(dtype)),
                           short_conv_dilation=DIL, short_conv_state_len=S, conv_channels=channels)


def _batch(lengths, mode=None, valid=None):
    from flliper.srt.model_executor.forward_batch_info import ForwardMode

    lengths_t = torch.tensor(lengths)
    width = int(max(lengths))
    req = torch.cat([torch.full((n,), i, dtype=torch.long) for i, n in enumerate(lengths)])
    off = torch.cat([torch.arange(n) for n in lengths])
    total = int(sum(lengths))
    return q._PLEBatch(
        mode=mode or ForwardMode.EXTEND, use_decode_fast_path=False, physical_tokens=total, processed_tokens=total, lengths=lengths_t,
        row_width=width, req_indices=req, token_offsets=off,
        valid_tokens=valid if valid is not None else torch.ones(len(lengths) * width, dtype=torch.bool),
        state_indices=torch.arange(len(lengths)) + 1, ngram_context=None, ngram_eos_token_id=None)


@pytest.fixture
def harness(monkeypatch):
    state = {"pool": None, "track": None}
    monkeypatch.setattr(q, "get_req_to_token_pool", lambda: state["pool"])
    monkeypatch.setattr(q, "_ple_track_targets", lambda fb, b: state["track"])
    monkeypatch.setattr(q, "_ple_turn_rows", lambda fb, kind: None)
    return state


def _both(harness, lengths, channels=64, dtype=torch.bfloat16, track=None, mode=None, inter=None, valid=None):
    """Run the fixed and the legacy ``_short_conv`` on identical inputs and pools; (out_new, state_new, out_old, state_old)."""
    g = torch.Generator().manual_seed(21)
    x = torch.randn(int(sum(lengths)), channels, generator=g).to(dtype)
    layer = _layer(channels, dtype)
    outs = []
    for fn in (q.Qwen4ExpPLELayer._short_conv, legacy_short_conv):
        harness["pool"] = Pool(len(lengths) + 2, channels, dtype, intermediate=None if inter is None else inter.clone())
        harness["track"] = track
        batch = _batch(lengths, mode=mode, valid=valid)
        out = fn(layer, x.clone(), SimpleNamespace(), batch)
        outs.append((out, harness["pool"].cache.clone(), None if inter is None else harness["pool"].inter.clone()))
    return outs


@pytest.mark.parametrize("lengths", [[1], [9], [64], [300], [200, 77], [5, 130, 41], [16, 16]])
def test_the_fixed_extend_path_is_bit_identical_to_the_statements_of_6bb2558c8(harness, lengths):
    (new, state_new, _), (old, state_old, _) = _both(harness, lengths)
    assert new.shape == old.shape and new.dtype == old.dtype and torch.equal(new, old)
    assert torch.equal(state_new, state_old)


def test_a_track_snapshot_still_reads_the_state_windows(harness):
    track = (torch.tensor([2]), torch.tensor([37]))
    (new, state_new, _), (old, state_old, _) = _both(harness, [130], track=track)
    assert torch.equal(new, old) and torch.equal(state_new, state_old)
    assert not torch.equal(state_new[2], Pool(3, 64, torch.bfloat16).cache[2])      # the snapshot really wrote slot 2


def test_the_target_verify_branch_is_unchanged(harness):
    from flliper.srt.model_executor.forward_batch_info import ForwardMode

    inter = torch.zeros(4, 8, 64, S).to(torch.bfloat16)
    valid = torch.tensor([True] * 7 + [False] + [True] * 8)
    (new, state_new, inter_new), (old, state_old, inter_old) = _both(
        harness, [8, 8], mode=ForwardMode.TARGET_VERIFY, inter=inter, valid=valid)
    assert torch.equal(new, old) and torch.equal(state_new, state_old) and torch.equal(inter_new, inter_old)
    assert float(inter_new.abs().sum()) > 0


def test_a_zero_row_extend_returns_x(harness):
    harness["pool"] = Pool(3, 64, torch.bfloat16)
    x = torch.zeros(0, 64, dtype=torch.bfloat16)
    assert q.Qwen4ExpPLELayer._short_conv(_layer(64, torch.bfloat16), x, SimpleNamespace(), _batch([1])) is x


# ----------------------------------------------------------------------------------------------------------------------------
def _measure(fn, layer, x, batch, fb=None):
    with LivePeak() as lp:
        lp.ignore(x)
        out = fn(layer, x, fb if fb is not None else SimpleNamespace(), batch)
        peak = lp.peak
        outbytes = out.untyped_storage().nbytes()
    return peak, outbytes


@pytest.mark.parametrize("rows", [4096, 16384])
def test_measured_peak_is_under_the_booking_and_the_booking_is_not_slack(harness, rows):
    c = 10240
    g = torch.Generator().manual_seed(2)
    x = torch.randn(rows, c, generator=g).to(torch.bfloat16)
    layer = _layer(c, torch.bfloat16)
    harness["pool"] = Pool(3, c, torch.bfloat16)
    peak, outbytes = _measure(q.Qwen4ExpPLELayer._short_conv, layer, x, _batch([rows]))
    book = tr.ple_short_conv_transient_mib(rows, 4, 2560)
    # formhp-hcpeak-1028: x is alive for the whole call (the caller's ``gated_value_normed``), so the real peak is the measured
    # peak of everything the chain creates PLUS x; the returned rows are the second conv-made copy at the peak
    real = peak + x.untyped_storage().nbytes()
    assert real <= book * MIB, (rows, real / MIB, book)
    assert book * MIB <= 1.25 * real, (rows, real / MIB, book)
    assert book * MIB <= 1.01 * real, (rows, real / MIB, book)   # exact to the index slack, not a margin
    assert outbytes == rows * c * 2
    if rows == 4096:
        harness["pool"] = Pool(3, c, torch.bfloat16)
        lpeak, _ = _measure(legacy_short_conv, layer, x, _batch([rows]))
        assert abs(lpeak / MIB - tr.ple_short_conv_legacy_mib(rows, 4, 2560)) < 0.02 * tr.ple_short_conv_legacy_mib(rows, 4, 2560)
        assert lpeak >= 2.4 * peak


@pytest.mark.parametrize("lengths", [[3000, 1096], [2048, 1024, 1024], [64, 64], [100, 28]])
def test_packed_path_peak_is_under_the_booking(harness, lengths):
    """formhp-hcpeak-1028: the multi-request extend (``_ple_short_conv_packed``) holds x + packed + conv out at ``F.conv1d`` and
    x + conv out + rows_out at the ``index_select`` -- three copies with x, as booked (128- and 256-row chunks included)."""
    c = 10240
    rows = int(sum(lengths))
    g = torch.Generator().manual_seed(3)
    x = torch.randn(rows, c, generator=g).to(torch.bfloat16)
    layer = _layer(c, torch.bfloat16)
    layer._short_conv_packed = lambda *a: q.Qwen4ExpPLELayer._short_conv_packed(layer, *a)
    called = []
    orig = q._ple_short_conv_packed

    def spy(*a, **k):
        called.append(1)
        return orig(*a, **k)

    harness["pool"] = Pool(len(lengths) + 2, c, torch.bfloat16)
    q_spy = pytest.MonkeyPatch()
    q_spy.setattr(q, "_ple_short_conv_packed", spy)
    try:
        peak, outbytes = _measure(q.Qwen4ExpPLELayer._short_conv, layer, x, _batch(lengths),
                                  SimpleNamespace(extend_seq_lens_cpu=list(lengths)))
    finally:
        q_spy.undo()
    assert called, "the packed path did not run"
    real = peak + x.untyped_storage().nbytes()
    book = tr.ple_short_conv_transient_mib(rows, 4, 2560, requests=len(lengths))
    assert real <= book * MIB, (lengths, real / MIB, book)
    assert book * MIB <= 1.25 * real, (lengths, real / MIB, book)
    assert outbytes == rows * c * 2


def test_the_legacy_chain_at_16384_rows_is_the_incident():
    assert round(tr.ple_short_conv_legacy_mib(16384, 4, 2560)) == 1600 and round(tr.ple_short_conv_transient_mib(16384, 4, 2560)) == 962


def test_the_booking_counts_x_beside_the_two_conv_copies():
    """formhp-hcpeak-1028 (review r_qh6 hint 2): 3 x [rows, 10240] bf16 + 32 B index per row; the pre-fix booking was 2 copies."""
    assert tr.ple_short_conv_peak_bytes_per_row(4, 2560) == 3 * 10240 * 2 + 32
    win = 6 * 10240 * 9 * 2 / MIB
    for rows, mib in ((128, 7.5) , (256, 15.0)):
        assert abs(tr.ple_short_conv_transient_mib(rows, 4, 2560) - (rows * (61440 + 32) / MIB + win)) < 1e-9
        assert abs(tr.ple_short_conv_transient_mib(rows, 4, 2560) - win - mib) < 0.01


# ----------------------------------------------------------------------------------------------------------------------------
def test_the_plan_books_the_short_conv_transient_on_the_host_card(monkeypatch):
    import dataclasses

    from flliper.srt import formhp_construct as fc
    from flliper.srt import formhp_plan as fp

    # the fixed post exists without the chunk room (formhp-hostslots-1026: with it the chunk fit prices it and the room lends it)
    boot = fc.solve_boot_plan(fc.BootInputs(budgets_mib=(32607, 20480, 20480), context_tokens=65536, prefill_chunk_tokens=16384,
                                            chunk_room=False))
    posts = boot.plan.posts
    want = 16384 * (3 * 10240 * 2 + 32) / MIB + 6 * 10240 * 9 * 2 / MIB   # 3 x [16384, 10240] bf16 + index + the window buffers of one request
    assert abs(posts.ple_conv_transient_gib * 1024 - want) < 1e-9 and abs(fp.ple_short_conv_transient_mib(16384) - want) < 1e-9
    notes = [n for n in boot.notes if n.startswith("FORMHP-PLE-CONV booked")]
    assert len(notes) == 1 and f"{want:.1f} MiB" in notes[0] and "16384-row" in notes[0] and "1600 MiB" in notes[0]
    assert "ple conv transient" in "\n".join(fc.plan_lines(boot))
    off = fc.solve_boot_plan(fc.BootInputs(budgets_mib=(32607, 20480, 20480), context_tokens=65536, prefill_chunk_tokens=16384,
                                           posts=dataclasses.replace(posts, ple_conv_transient_gib=0.0)))
    assert abs((boot.plan.fixed_gib[0] - off.plan.fixed_gib[0]) - posts.ple_conv_transient_gib) < 1e-9


def test_spec_posts_do_not_book_it():
    from flliper.srt import formhp_plan as fp

    assert fp.FormHPPosts.section_2_3(mtp_gib=2.51).ple_conv_transient_gib == 0.0
