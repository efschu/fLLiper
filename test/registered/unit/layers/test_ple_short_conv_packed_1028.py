"""formhp-pleconv-1028: the PLE short conv of a multi-request extend runs packed, not padded to the longest request.

formb126 (ec9e5fddc, 28.10.) died in Qwen4ExpPLELayer on TP0 (wanted 192 MiB, free 145 MiB) on a bs=2 extend of
8795 + 1024 rows: the padded layout made padded_seq / conv_input / conv_output 2 x 8795 rows each. Pinned here on CPU:

1. the packed path (CPU lengths present) and the padded path (no CPU lengths: the old code) of the SAME ``_short_conv`` give
   bit-equal rows, next state, track snapshot and turn-anchor window -- for lopsided lengths, a zero-length request, and
   dilation > 1;
2. the packed input holds rows + bs*S columns, never bs * max_len (the arithmetic of the OOM pass);
3. a single request and a verify keep their own paths (the packed one is not entered).
"""

import functools
from types import SimpleNamespace

import pytest
import torch

from flliper.srt.layers.formhp_tolerance import tol_pair
from flliper.srt.model_executor.forward_batch_info import ForwardMode
from flliper.srt.models import qwen4_exp as Q
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

C = 12  # channels (depthwise conv)
K = 3  # kernel


class _Turn:
    def __init__(self, rows, offsets, dst):
        self.rows_dev = torch.tensor(rows, dtype=torch.long)
        self.offsets_dev = torch.tensor(offsets, dtype=torch.long)
        self.dst_phys = torch.tensor(dst, dtype=torch.long)
        self.done = {"gdn"}
        self.need = set()

    def __len__(self):
        return int(self.rows_dev.shape[0])


def _setup(lengths, dilation=1, seed=0, track=True, turn=True, slots=16):
    g = torch.Generator().manual_seed(seed)
    s = (K - 1) * dilation
    bs = len(lengths)
    rows = sum(lengths)
    x = torch.randn(rows, C, generator=g, dtype=torch.float64)
    weight = torch.randn(C, 1, K, generator=g, dtype=torch.float64)
    conv_state = torch.randn(slots, C, s, generator=g, dtype=torch.float64)
    lens = torch.tensor(lengths, dtype=torch.long)
    qsl = torch.cat([lens.new_zeros(1), torch.cumsum(lens, 0)])
    pos = torch.arange(rows)
    req = (torch.searchsorted(qsl, pos, right=True) - 1).clamp(min=0, max=bs - 1)
    off = pos - qsl.index_select(0, req)
    state_idx = torch.arange(1, bs + 1, dtype=torch.long)
    batch = Q._PLEBatch(
        mode=ForwardMode.EXTEND,
        use_decode_fast_path=False,
        physical_tokens=rows,
        processed_tokens=rows,
        lengths=lens,
        row_width=max(lengths),
        req_indices=req,
        token_offsets=off,
        valid_tokens=off < lens.index_select(0, req),
        state_indices=state_idx,
        ngram_context=None,
        ngram_eos_token_id=None,
    )
    fb = SimpleNamespace(forward_mode=ForwardMode.EXTEND, extend_seq_lens_cpu=list(lengths))
    if track:
        fb.mamba_track_indices = torch.arange(bs + 4, bs + 4 + bs, dtype=torch.long)
        fb.mamba_track_mask = torch.ones(bs, dtype=torch.bool)
        aligned = torch.tensor([max(0, n - 2) for n in lengths], dtype=torch.long)
        fb.mamba_track_aligned_lens = lambda: aligned
    else:
        fb.mamba_track_indices = None
        fb.mamba_track_mask = None
    fb.pdflip_turn_tracks = _Turn([bs - 1, 0], [lengths[-1] // 2, 1 if lengths[0] else 0],
                                  [slots - 1, slots - 2]) if turn else None
    layer = SimpleNamespace(
        layer_id=3,
        conv1d=SimpleNamespace(weight=weight),
        short_conv_dilation=dilation,
        short_conv_state_len=s,
        conv_channels=C,
    )
    layer._short_conv_packed = functools.partial(Q.Qwen4ExpPLELayer._short_conv_packed, layer)
    return layer, x, conv_state, fb, batch


def _run(monkeypatch, layer, x, conv_state, fb, batch):
    pool = SimpleNamespace(short_conv_layer_cache=lambda _l: conv_state,
                           short_conv_layer_intermediate_cache=lambda _l: None)
    monkeypatch.setattr(Q, "get_req_to_token_pool", lambda: pool)
    return Q.Qwen4ExpPLELayer._short_conv(layer, x, fb, batch)


@pytest.mark.parametrize(
    "lengths,dilation",
    [
        ([8795 // 100, 1024 // 100], 1),  # the OOM pass's shape, scaled: long deep extend + short new request
        ([17, 76], 1),  # short tail + long new request (formb126 n=62/71)
        ([5, 0, 9, 1], 2),  # zero-length request, dilation 2
        ([1, 1, 1], 3),  # mixed-mode style one-token rows
    ],
)
def test_packed_equals_padded(monkeypatch, lengths, dilation):
    layer, x, cs0, fb, batch = _setup(lengths, dilation)
    cs_pad = cs0.clone()
    fb_pad = SimpleNamespace(**vars(fb))
    fb_pad.extend_seq_lens_cpu = None  # the old padded path
    if fb.pdflip_turn_tracks is not None:
        t = fb.pdflip_turn_tracks
        fb_pad.pdflip_turn_tracks = _Turn(t.rows_dev.tolist(), t.offsets_dev.tolist(), t.dst_phys.tolist())
    want = _run(monkeypatch, layer, x, cs_pad, fb_pad, batch)

    called = {}
    orig = Q._ple_short_conv_packed

    def spy(*a, **kw):
        called["n"] = called.get("n", 0) + 1
        return orig(*a, **kw)

    monkeypatch.setattr(Q, "_ple_short_conv_packed", spy)
    cs_pk = cs0.clone()
    got = _run(monkeypatch, layer, x, cs_pk, fb, batch)
    assert called.get("n") == 1, "a multi-request extend with CPU lengths must take the packed path"
    ok, why, _worst = tol_pair(want, got)      # another number of threads sums in another order
    assert ok, why
    assert torch.equal(cs_pk, cs_pad)  # next state + track snapshot + turn window, same slots: moved rows, no arithmetic
    assert "ple_conv" in fb.pdflip_turn_tracks.done


def test_packed_input_is_rows_plus_states_not_bs_times_max():
    lengths = [8795, 1024]  # formb126 #969 EXTENT n=79
    s = K - 1
    x = torch.zeros(sum(lengths), 4)
    seen = {}
    real_conv1d = Q.F.conv1d

    def conv(inp, *a, **kw):
        seen["cols"] = int(inp.shape[-1])
        return real_conv1d(inp, *a, **kw)

    lens = torch.tensor(lengths)
    qsl = torch.cat([lens.new_zeros(1), torch.cumsum(lens, 0)])
    pos = torch.arange(sum(lengths))
    req = (torch.searchsorted(qsl, pos, right=True) - 1).clamp(0, 1)
    off = pos - qsl.index_select(0, req)
    orig = Q.F.conv1d
    Q.F.conv1d = conv
    try:
        rows_out, wins = Q._ple_short_conv_packed(x, torch.zeros(2, 4, s), torch.zeros(4, 1, K), 1, s, lens, req, off,
                                                  [(None, lens)])
    finally:
        Q.F.conv1d = orig
    assert seen["cols"] == sum(lengths) + 2 * s  # 9823 columns -- the padded layout had 2 x (8795 + s) = 17594
    assert rows_out.shape == (sum(lengths), 4)
    assert wins[0].shape == (2, 4, s)


def test_single_request_and_verify_keep_their_paths(monkeypatch):
    monkeypatch.setattr(Q, "_ple_short_conv_packed", lambda *a, **k: pytest.fail("packed path entered"))
    layer, x, cs, fb, batch = _setup([23], 1, track=False, turn=False)
    _run(monkeypatch, layer, x, cs, fb, batch)  # one request: the view path, as before
    layer, x, cs, fb, batch = _setup([4, 4], 1, track=False, turn=False)
    fb.extend_seq_lens_cpu = [4, 4, 1]  # lengths that do not cover the rows exactly: the padded path
    _run(monkeypatch, layer, x, cs, fb, batch)
