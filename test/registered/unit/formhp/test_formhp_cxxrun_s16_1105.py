# SPDX-License-Identifier: Apache-2.0
"""cxx-dauerschleife-1105 §16 (chain_gate: draft lengths as DATA). 230dc: ``python_round chain_gate`` = gate_launch "short" (2395 skips:
a row shorter than the 2048-token draft window -- every new agent conversation starts short). The DFlash draft now plans on the length
BOUNDS (every row = window + block kv entries, today's split: for full windows today's plan bit for bit), the device lengths reach the
kernels through the wrapper's indptr buffers (copied on the device, in the Python path and in the engine's recording), the kv indices take
a fixed capacity per row; FlashInfer's planned chunk count (the fLLiper §16 prefill patch, marker + probe: formhp_fi_lendata) keeps the
work layout valid for every length <= the bound. Rows shorter than the window then draft early, chain and replay like full ones."""

from __future__ import annotations

import inspect
import types

import pytest

torch = pytest.importorskip("torch")

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=10, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

W, B = 2048, 8


def test_the_launch_gate_takes_short_rows_only_under_length_data():
    from flliper.srt.speculative import dflash_draft_chain as dc

    lo, up = torch.tensor([300, 5000]), torch.tensor([300 + 2 * B, 5000 + 2 * B])
    assert dc.gate_launch(seq_lens_exact=lo, nxt_kv_lens=up, bs=2, block=B, window=W) == "short"
    assert dc.gate_launch(seq_lens_exact=lo, nxt_kv_lens=up, bs=2, block=B, window=W, len_data=True) is None
    # gate 1 (the KV reserve of N+1's block) stays
    assert dc.gate_launch(seq_lens_exact=lo, nxt_kv_lens=lo + B, bs=2, block=B, window=W, len_data=True) == "kv_reserve"


def test_the_early_draft_needs_no_window_long_rows_under_length_data(monkeypatch):
    from flliper.srt.managers import pdflip_d_hostgap as hg

    monkeypatch.setattr(hg, "pending_lower_bound", lambda ready: torch.tensor([100, 3000]))
    assert hg.early_draft_window_exact(object(), 2, W, 1) is False
    assert hg.early_draft_window_exact(object(), 2, W, 1, len_data=True) is True
    assert hg.early_draft_window_exact(object(), 2, W, 64, len_data=True) is False  # page size 1 only
    assert hg.early_draft_window_exact(object(), 2, W, 1, upper=torch.tensor([50, 3000]), len_data=True) is False  # the belt stays


def test_the_bounds_signature_does_not_depend_on_the_lengths():
    from flliper.srt.layers.attention import flashinfer_backend as fb

    w1, w2 = types.SimpleNamespace(), types.SimpleNamespace()
    fb._cxx_note_plan_sig(w1, 2, torch.tensor([0, 308, 2364]), len_split=W + B)
    fb._cxx_note_plan_sig(w2, 2, torch.tensor([0, 2056, 4112]), len_split=W + B)
    assert w1._formhp_plan_sig == w2._formhp_plan_sig == (2, "bounds", W + B)
    w3 = types.SimpleNamespace()
    fb._cxx_note_plan_sig(w3, 2, torch.tensor([0, 308, 2364]))
    assert w3._formhp_plan_sig == (2, (0, 308, 2364))  # the old signature without length data


def test_kv_indices_take_a_fixed_capacity_per_row():
    from flliper.srt.speculative.dflash_info import DFlashVerifyInput

    x = DFlashVerifyInput.__new__(DFlashVerifyInput)
    x.draft_token_num, x.ragged_verify_layout, x.custom_mask = B, None, None
    r2t = torch.arange(4 * 4096, dtype=torch.int32).view(4, 4096)
    rpi = torch.tensor([1, 3])
    for lens in ([300, 2000], [17, 2048]):
        pk = torch.tensor(lens, dtype=torch.int32)
        x.len_data_split = 0
        a = x.generate_attn_arg_prefill(rpi, pk, int(pk.sum()), r2t)
        x.len_data_split = W + B
        b = x.generate_attn_arg_prefill(rpi, pk, int(pk.sum()), r2t)
        assert int(b[0].numel()) == 2 * (W + B) and int(a[0].numel()) == int(pk.sum()) + 2 * B
        assert torch.equal(a[1], b[1]) and torch.equal(a[2], b[2])            # same indptrs (device arithmetic)
        n = int(a[1][-1])
        assert torch.equal(a[0][:n], b[0][:n])                                # same indices where the kernels read


def test_the_draft_plan_takes_the_bounds_and_copies_the_real_lengths():
    """Review T2 (06.11.): behaviour on CPU with a fake wrapper -- the split only for the DFlash draft's plain paged plan, the host plan
    vectors on the bounds, the round's real indptrs / last-page lengths copied into the wrapper's buffers, a host vector left alone, the
    bounds signature independent of the lengths."""
    from flliper.srt.layers.attention import flashinfer_backend as fb
    from flliper.srt.speculative.spec_info import SpecInputType

    si = types.SimpleNamespace(spec_input_type=SpecInputType.DFLASH_VERIFY, len_data_split=W + B, draft_token_num=B)
    assert fb._len_split_of(si, False, None, False) == W + B
    assert fb._len_split_of(si, True, None, False) == 0 and fb._len_split_of(si, False, torch.ones(1), False) == 0
    assert fb._len_split_of(si, False, None, True) == 0 and fb._len_split_of(None, False, None, False) == 0
    assert fb._len_split_of(types.SimpleNamespace(spec_input_type=None, len_data_split=W + B), False, None, False) == 0
    bs = 3
    qo_b, kv_b, last_b = fb._len_data_bounds(bs, B, W + B)
    assert kv_b.tolist() == [0, W + B, 2 * (W + B), 3 * (W + B)] and qo_b.tolist() == [0, B, 2 * B, 3 * B]
    wr = types.SimpleNamespace(_qo_indptr_buf=torch.zeros(bs + 1, dtype=torch.int32), _paged_kv_indptr_buf=torch.zeros(bs + 1, dtype=torch.int32),
                               _paged_kv_last_page_len_buf=torch.zeros(bs, dtype=torch.int32))
    real_kv = torch.tensor([0, 108, 2164, 2689], dtype=torch.int32)  # rows of 100, 2048 and 517 tokens + the block
    fb._len_data_copies(wr, qo_b, real_kv, torch.ones(bs, dtype=torch.int32))
    assert wr._paged_kv_indptr_buf.tolist() == real_kv.tolist() and wr._qo_indptr_buf.tolist() == qo_b.tolist()
    assert wr._paged_kv_last_page_len_buf.tolist() == [1, 1, 1]
    wr2 = types.SimpleNamespace(_paged_kv_indptr_buf=torch.zeros(bs + 1, dtype=torch.int32, device="meta"))
    fb._len_data_copies(wr2, None, real_kv, None)  # a source on another device than the buffer: left alone (no error)
    w1, w2 = types.SimpleNamespace(), types.SimpleNamespace()
    fb._cxx_note_plan_sig(w1, bs, real_kv, len_split=W + B)
    fb._cxx_note_plan_sig(w2, bs, kv_b, len_split=W + B)
    assert w1._formhp_plan_sig == w2._formhp_plan_sig == (bs, "bounds", W + B)


def test_the_worker_switch_sets_the_split_on_the_draft_spec_info(monkeypatch):
    from flliper.srt.speculative import dflash_worker_v2 as dw

    monkeypatch.delenv("FLLIPER_FORMHP_DRAFT_LEN_DATA", raising=False)
    monkeypatch.setattr(dw, "_compact_page", lambda w: 1)
    w = types.SimpleNamespace(use_compact_draft_cache=True, draft_window_size=W, block_size=B,
                              _draft_block_spec_info=types.SimpleNamespace(len_data_split=0), _draft_len_data_kernel_ok=lambda: True)
    assert dw.DFlashWorkerV2._draft_len_data(w) is True and w._draft_block_spec_info.len_data_split == W + B
    # the kernel check fails (unpatched FlashInfer): off, the split stays 0 -- today's chain_gate
    w3 = types.SimpleNamespace(use_compact_draft_cache=True, draft_window_size=W, block_size=B,
                               _draft_block_spec_info=types.SimpleNamespace(len_data_split=0), _draft_len_data_kernel_ok=lambda: False)
    assert dw.DFlashWorkerV2._draft_len_data(w3) is False and w3._draft_block_spec_info.len_data_split == 0
    monkeypatch.setenv("FLLIPER_FORMHP_DRAFT_LEN_DATA", "0")
    w2 = types.SimpleNamespace(use_compact_draft_cache=True, draft_window_size=W, block_size=B,
                               _draft_block_spec_info=types.SimpleNamespace(len_data_split=0))
    assert dw.DFlashWorkerV2._draft_len_data(w2) is False and w2._draft_block_spec_info.len_data_split == 0


def test_a_short_row_is_chained_and_consumed_bit_for_bit_under_length_data(monkeypatch):
    """§16 on the stub worker of test_formhp_devdraft_b3_1028: a row shorter than the draft window (10 < W) launches the chain under length
    data (no "short" skip), and round N+1 consumes it with the old path's block bit for bit; with FLLIPER_FORMHP_DRAFT_LEN_DATA=0 the
    same row is skipped as "short"."""
    import torch

    import test_formhp_devdraft_b3_1028 as b3

    for on in (True, False):
        monkeypatch.setenv("FLLIPER_FORMHP_DRAFT_LEN_DATA", "1" if on else "0")
        w = b3._worker(monkeypatch)
        w._draft_block_spec_info = types.SimpleNamespace(len_data_split=0)
        w._draft_len_data_kernel_ok = lambda: True  # the patched FlashInfer (its own tests: marker + probe)
        w._draft_chain.mode = "armed"
        draft = b3._Draft(w)
        reqs = [b3._Req(2), b3._Req(4)]
        rnd = b3._Round(reqs, [10, 59], [64, 84], b3._di())  # watermark >= length + 2 blocks (gate 1)
        w._fwd_seq += 1
        nd = b3._end_of_round(w, draft, rnd, bonus=[11, 12], new_seq=[12, 60])
        st = w._draft_chain
        if not on:
            assert st.skip.get("short", 0) == 1 and nd.formhp_chain_mark is None
            continue
        assert st.skip.get("short", 0) == 0 and nd.formhp_chain_mark is not None, dict(st.skip)
        assert w._draft_block_spec_info.len_data_split == b3.W + b3.B
        chained = w._draft_block_tokens_buf[:2].clone()
        w._fwd_seq += 1
        args = b3._prep_round(w, b3._Round(reqs, [12, 60], [64, 84], nd), [11, 12], [12, 60])
        want_blk, _ = b3._old_block(w, draft, args)
        assert w._draft_chain_consume(draft, args) is True
        assert st.hit == 1 and torch.equal(args[9], want_blk) and torch.equal(chained, want_blk)


def test_the_bounds_vectors_are_todays_host_plan_of_full_windows():
    from flliper.srt.layers.attention import flashinfer_backend as fb

    qo, kv, last = fb._len_data_bounds(3, B, W + B)
    assert qo.tolist() == [0, B, 2 * B, 3 * B] and kv.tolist() == [0, W + B, 2 * (W + B), 3 * (W + B)] and last.tolist() == [1, 1, 1]
    assert qo.device.type == kv.device.type == "cpu" and qo.dtype == kv.dtype == torch.int32
    assert fb._len_data_bounds(3, B, W + B)[1] is kv  # cached per (bs, q, split): no allocation per round


def test_the_marker_counts_the_patch_sites(tmp_path):
    from flliper.srt.speculative import formhp_fi_lendata as fil

    d = tmp_path / "flashinfer" / "attention"
    d.mkdir(parents=True)
    (d / "prefill.cuh").write_text("x\n// fLLiper §16 a\ny\n// fLLiper §16 b\n")
    assert fil.marker_sites(tmp_path) == 2
    (d / "prefill.cuh").write_text("stock")
    assert fil.marker_sites(tmp_path) == 0
    assert fil.marker_sites(tmp_path / "nowhere") == -1


def test_check_is_off_by_name_without_the_marker_and_once_per_shape(monkeypatch, caplog):
    import logging

    from flliper.srt.speculative import formhp_fi_lendata as fil

    caplog.set_level(logging.INFO)
    fil._RESULT.clear()
    calls = []
    monkeypatch.setattr(fil, "marker_sites", lambda root=None: 0)
    monkeypatch.setattr(fil, "probe", lambda *a: calls.append(a) or (True, "-"))
    ok, why = fil.check(torch.device("cpu"), 16, 4, 128, torch.bfloat16, torch.bfloat16, W, B)
    assert ok is False and why.startswith("fi_unpatched") and not calls
    assert fil.check(torch.device("cpu"), 16, 4, 128, torch.bfloat16, torch.bfloat16, W, B) == (ok, why)
    assert sum("FORMHP-DRAFT-LEN-DATA OFF by=fi_unpatched" in m for m in caplog.messages) == 1
    fil._RESULT.clear()
    monkeypatch.setattr(fil, "marker_sites", lambda root=None: 2)
    monkeypatch.setattr(fil, "probe", lambda *a: (False, "lens [2048, 1, 1027] max_abs per row [0.0, 2.1, 0.4]"))
    ok, why = fil.check(torch.device("cpu"), 16, 4, 128, torch.bfloat16, torch.bfloat16, W, B)
    assert ok is False and why.startswith("fi_probe:")  # the marker alone is not enough: an unpatched AOT module of the same name
    fil._RESULT.clear()

    def boom(*a):
        raise RuntimeError("no kernel")

    monkeypatch.setattr(fil, "probe", boom)
    ok, why = fil.check(torch.device("cpu"), 16, 4, 128, torch.bfloat16, torch.bfloat16, W, B)
    assert ok is False and why.startswith("fi_probe_error: RuntimeError")
    fil._RESULT.clear()
    monkeypatch.setattr(fil, "probe", lambda *a: (True, "ok"))
    assert fil.check(torch.device("cpu"), 16, 4, 128, torch.bfloat16, torch.bfloat16, W, B) == (True, "ok")
    fil._RESULT.clear()
