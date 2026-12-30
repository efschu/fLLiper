"""nemochonk-1220 (k33p): a PREFILL draft extend attends on the MTP ring only the rows it reads.

Device 20.12. (K3'' 9dd33284ee, Mistral Large 5 MTP, ring on: window 32768, 16 query heads, 1 K/V head, hd 256): the draft extend
of every prefill chunk inside the last 32768 tokens ran the ring's dense window attention for ALL its 3925 rows --
FEATURE-EFFECT mtp-ring-attn 137 921 / 152 520 us a chunk (IMPL_GAP; a decode call 0.27 ms) -- although the draft extend reads
only the LAST row of each request (CaptureHiddenMode.LAST, return_logprob False). The 58k first turn took 14.0 s against 12.4 s.

What is pinned here (CPU; the attention is the fp32 reference ``window_attention_reference`` off CUDA):
  * the rows the draft reads (the last of each request) are EXACTLY the rows of the full path, every other row is zero;
  * the K/V cells of EVERY row are written as before (the ring the next draft reads is the same);
  * only those rows reach the attention (the mutant -- the switch off, the old path -- attends all of them), and the time of a
    call drops accordingly;
  * every case that reads more rows keeps the full path: return_logprob (SPEC_TRACE teacher forcing), CaptureHiddenMode.FULL,
    decode / verify / draft-extend-v2 modes, no host copy of the extend lengths, lengths that do not add up.
"""

import time
import types

import pytest
import torch

from flliper.srt.model_executor.forward_batch_info import CaptureHiddenMode, ForwardMode
from flliper.srt.speculative import formhp_mtp_ring as mring

HQ, HKV, HD = 4, 1, 64


def _ring(window=48, seats=4, max_t=2):
    geo = mring.geometry(seats, window, max_t, kv_heads=HKV, head_dim=HD, fmt="bf16")
    return mring.MtpDraftRing(geo, device="cpu")


def _batch(lens, seats, prefix, mode=ForwardMode.EXTEND, **kw):
    fb = types.SimpleNamespace(
        forward_mode=mode,
        req_pool_indices=torch.tensor(seats, dtype=torch.int64),
        extend_seq_lens=torch.tensor(lens, dtype=torch.int32),
        extend_seq_lens_cpu=list(lens),
        return_logprob=False,
        capture_hidden_mode=CaptureHiddenMode.LAST,
    )
    for k, v in kw.items():
        setattr(fb, k, v)
    pos = torch.cat([torch.arange(p, p + n, dtype=torch.int64) for p, n in zip(prefix, lens)])
    return fb, pos


def _qkv(t, seed=0):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(t, HQ * HD, generator=g)
    k = torch.randn(t, HKV * HD, generator=g)
    v = torch.randn(t, HKV * HD, generator=g)
    return q, k, v


def _attend(ring, fb, pos, q, k, v, monkeypatch, switch="1", rows_seen=None):
    monkeypatch.setenv(mring.PREFILL_LAST_ENV, switch)
    monkeypatch.setitem(mring._ACTIVE, "ring", ring)
    if rows_seen is not None:
        real = mring.window_attention

        def counting(qq, *a, **kw):
            rows_seen.append(int(qq.shape[0]))
            return real(qq, *a, **kw)

        monkeypatch.setattr(mring, "window_attention", counting)
    return mring.attend(q, k, v, pos, fb, HQ, HKV, HD, HD ** -0.5)


def _prefilled(ring, seats, upto):
    """Cells of earlier positions (a chunk before this one), so the window reaches back into written cells."""
    for s, n in zip(seats, upto):
        if n:
            t = n
            q, k, v = _qkv(t, seed=100 + s)
            ring.write(torch.full((t,), s, dtype=torch.int64), torch.arange(t, dtype=torch.int64),
                       k.reshape(t, HKV, HD), v.reshape(t, HKV, HD))


def test_the_read_rows_equal_the_full_path_and_the_rest_is_zero(monkeypatch):
    lens, seats, prefix = [37, 21], [1, 3], [40, 0]
    t = sum(lens)
    q, k, v = _qkv(t)
    r_full, r_last = _ring(), _ring()
    _prefilled(r_full, seats, prefix)
    _prefilled(r_last, seats, prefix)
    fb, pos = _batch(lens, seats, prefix)
    full = _attend(r_full, fb, pos, q, k, v, monkeypatch, switch="0")
    last = _attend(r_last, fb, pos, q, k, v, monkeypatch, switch="1")
    read = [lens[0] - 1, t - 1]
    assert torch.equal(last[read], full[read])
    rest = [i for i in range(t) if i not in read]
    assert torch.count_nonzero(last[rest]) == 0
    assert torch.count_nonzero(full[read]) > 0
    # the cells of EVERY row are written as before: the ring the next draft reads is the same
    assert torch.equal(r_last.k, r_full.k) and torch.equal(r_last.v, r_full.v)


def test_only_the_read_rows_reach_the_attention_mutant_attends_all(monkeypatch):
    lens, seats, prefix = [30, 9, 14], [0, 1, 2], [0, 5, 60]
    t = sum(lens)
    q, k, v = _qkv(t, seed=3)
    fb, pos = _batch(lens, seats, prefix)
    seen = []
    _attend(_ring(), fb, pos, q, k, v, monkeypatch, switch="1", rows_seen=seen)
    assert seen == [3]
    seen_mut = []
    _attend(_ring(), fb, pos, q, k, v, monkeypatch, switch="0", rows_seen=seen_mut)   # mutant: the path of before
    assert seen_mut == [t]


@pytest.mark.parametrize("case", ["return_logprob", "capture_full", "decode", "verify", "draft_extend_v2", "no_cpu_lens",
                                  "lens_mismatch", "one_row_each"])
def test_every_reader_of_more_rows_keeps_the_full_path(monkeypatch, case):
    lens, seats, prefix = [12, 7], [0, 1], [0, 0]
    kw = {}
    mode = ForwardMode.EXTEND
    if case == "return_logprob":
        kw["return_logprob"] = True
    elif case == "capture_full":
        kw["capture_hidden_mode"] = CaptureHiddenMode.FULL
    elif case == "decode":
        mode = ForwardMode.DECODE
    elif case == "verify":
        mode = ForwardMode.TARGET_VERIFY
    elif case == "draft_extend_v2":
        mode = ForwardMode.DRAFT_EXTEND_V2
    elif case == "no_cpu_lens":
        kw["extend_seq_lens_cpu"] = None
    elif case == "lens_mismatch":
        kw["extend_seq_lens_cpu"] = [12, 6]
    elif case == "one_row_each":
        lens = [1, 1]
    fb, pos = _batch(lens, seats, prefix, mode=mode, **kw)
    t = int(pos.shape[0])
    assert mring.prefill_read_rows(fb, t) is None


def test_mixed_mode_reads_the_last_row_of_each_request(monkeypatch):
    lens, seats, prefix = [10, 1, 1], [0, 1, 2], [0, 33, 50]
    fb, pos = _batch(lens, seats, prefix, mode=ForwardMode.MIXED)
    monkeypatch.setenv(mring.PREFILL_LAST_ENV, "1")
    rows = mring.prefill_read_rows(fb, sum(lens))
    assert rows.tolist() == [9, 10, 11]


def test_the_call_time_drops_with_the_rows_mutant_is_the_full_path(monkeypatch):
    """us a call, new against the old path (the switch off), at a prefill chunk of 128 rows over a 512-cell window. The device
    numbers this stands for: 3925 rows x 32768 cells, 138-153 ms a chunk -> one row a request, a decode-sized call (0.27 ms)."""
    lens, seats, prefix = [128], [0], [512]
    q, k, v = _qkv(128, seed=7)
    fb, pos = _batch(lens, seats, prefix)
    r_old, r_new = _ring(window=512, seats=1), _ring(window=512, seats=1)
    _prefilled(r_old, seats, prefix)
    _prefilled(r_new, seats, prefix)
    t0 = time.perf_counter()
    old = _attend(r_old, fb, pos, q, k, v, monkeypatch, switch="0")
    t_old = time.perf_counter() - t0
    t0 = time.perf_counter()
    new = _attend(r_new, fb, pos, q, k, v, monkeypatch, switch="1")
    t_new = time.perf_counter() - t0
    assert torch.equal(new[-1], old[-1])
    print(f"ring prefill attend: old {t_old * 1e6:.0f} us, new {t_new * 1e6:.0f} us ({t_old / max(t_new, 1e-9):.0f}x)")
    assert t_new * 20 < t_old
