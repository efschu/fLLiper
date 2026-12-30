"""pd-v100 1223: the streaming BF16 kernel for few rows (jit_kernel/bf16_rows) -- what can be held without a card: both lists of variants, the limits of a block, what a call may bring. The arithmetic and
the times are the card check's (karte/pdv100/q8_probe/vorlauf_bf16.py)."""
from __future__ import annotations

import os
import re

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.jit_kernel import bf16_rows as br
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")
SHAPES = [(16384, 2560), (2560, 6144), (13312, 2560), (248320, 2560), (1280, 2560), (640, 2560), (512, 2560), (2560, 640), (96, 2560), (15360, 2560), (6144, 2560), (2560, 7680), (2560, 4096), (10240, 2560)]


def test_python_and_source_name_the_same_variants_and_a_block_holds_them():
    src = open(os.path.join(os.path.dirname(br.__file__), "csrc", "gemm", "bf16_rows.cuh")).read()
    s = src[src.index("#define BF16_ROWS_VARIANTS"): src.index("namespace {", src.index("#define BF16_ROWS_VARIANTS"))]
    assert tuple(tuple(int(v) for v in m) for m in re.findall(r"BF16R\((\d+), (\d+), (\d+), (\d+)\)", s)) == br.VARIANTS
    for ct, rt, kw, xs in br.VARIANTS:
        assert rt * kw * ct * 128 * 4 <= 48 * 1024, "the warps' partial sums lie in the block's static shared memory (48 KiB)"
        assert 32 * rt * kw <= 1024 and xs in (8, 16)


@pytest.mark.parametrize("n, k", SHAPES)
def test_every_matrix_of_a_round_has_variants_at_every_number_of_rows(n, k):
    for m in range(1, 65):
        got = br.candidates(m, n, k)
        assert len(got) >= 3, (m, n, k)
        for ct, rt, kw, _xs in got:
            assert n % (16 * rt) == 0 and kw <= k // 128 and (m + 8 * ct - 1) // (8 * ct) <= 2 and (ct == 1 or 8 * ct < 2 * m)


def test_a_call_that_does_not_fit_is_said_before_the_card():
    w = torch.zeros(32, 256, dtype=torch.bfloat16)
    x = torch.zeros(8, 256, dtype=torch.bfloat16)
    ok = lambda a, b: br.fits(a, b) == ((int(a.data_ptr()) | int(b.data_ptr())) % 32 == 0)          # (the CPU's allocations are 64-byte lines)
    assert ok(x, w) and ok(x[:1], w)
    assert not br.fits(x.float(), w) and not br.fits(x, w.float()) and not br.fits(torch.zeros(65, 256, dtype=torch.bfloat16), w)
    assert not br.fits(x[:, :128], w) and not br.fits(torch.zeros(8, 320, dtype=torch.bfloat16), torch.zeros(32, 320, dtype=torch.bfloat16))      # K = 320: no whole spans
    assert not br.fits(x, torch.zeros(24, 256, dtype=torch.bfloat16)) and not br.fits(torch.zeros(8, 512, dtype=torch.bfloat16)[:, ::2], w)
    assert not br.fits(torch.zeros(8, 264, dtype=torch.bfloat16)[:, 8:], w) or (2 * 264) % 32 == 0                                               # rows that do not start on a 32-byte line
    assert br.unfit_device(torch.device("cpu"))


# ------------------------------------------------------------------------------------------------------------------------------------- its place in the start's race
N, K = 1024, 2560


class _Clock:
    """The race's timer: what ``cost`` says the last kernel that ran costs."""

    def __init__(self, cost):
        self.cost, self.ran = cost, None

    def __call__(self, fn):
        self.ran = None
        fn()
        return self.cost(self.ran)


def _race(monkeypatch, cost, wrong=()):
    from flliper.srt.layers.quantization import formhp_bf16_gemv as bg

    bg.reset()
    clock = _Clock(cost)

    def kernel(x, w, cfg):
        clock.ran = (int(x.shape[0]), cfg)
        y = torch.nn.functional.linear(x, w)
        return y * 1.5 if cfg in wrong else y

    def serve(x):
        clock.ran = (int(x.shape[0]), "today")
        return torch.nn.functional.linear(x, W)

    W = torch.randn(N, K, generator=torch.Generator().manual_seed(1)).to(torch.bfloat16)
    return bg, bg.decide_stream(N, K, W, "cpu", serve=serve, timer=clock, kernel=kernel), W


def test_every_number_of_rows_has_its_own_winner_and_the_smallest_gain_counts(monkeypatch):
    seen = {r: br.preferred(r, N, K)[:4] for r in (8, 16, 32, 64)}
    fast = {8: seen[8][1], 32: seen[32][-1]}
    bg, got, _w = _race(monkeypatch, lambda ran: 10.0 if ran[1] == "today" else 9.99 if fast.get(ran[0]) == ran[1] else 10.0)
    assert {r: v and v[0] for r, v in got.items()} == {8: fast[8], 16: None, 32: fast[32], 64: None}          # equal is no gain, a hundredth is one
    assert got[8][1:] == (9.99, 10.0)
    assert bg.stream_bucket(1) == 8 and bg.stream_bucket(8) == 8 and bg.stream_bucket(9) == 16 and bg.stream_bucket(33) == 64


def test_a_variant_with_wrong_values_never_serves_however_fast(monkeypatch):
    bad = br.preferred(8, N, K)[0]
    _bg, got, _w = _race(monkeypatch, lambda ran: 10.0 if ran[1] == "today" else 1.0 if ran[1] == bad else 9.0, wrong=(bad,))
    assert got[8] is not None and got[8][0] != bad and got[8][1] == 9.0


def test_the_call_takes_the_winner_and_a_first_call_inside_a_capture_changes_nothing(monkeypatch):
    from flliper.srt.layers.quantization import formhp_bf16_gemv as bg

    bg.reset()
    w = torch.randn(N, K).to(torch.bfloat16)
    x = torch.randn(2, 4, K).to(torch.bfloat16)
    ran, state = [], {"capture": True}

    class _Dev:
        index = 0

    class _T(torch.Tensor):
        device = _Dev()

    monkeypatch.setattr(bg, "_is_cuda", lambda t: True)
    monkeypatch.setattr(bg, "_capturing", lambda: state["capture"])
    monkeypatch.setattr(bg, "_split_k", lambda x, w, bias=None: ran.append("as before"))
    monkeypatch.setattr(bg, "_race_room", lambda *a, **k: True)
    monkeypatch.setattr(br, "fits", lambda a, b: True)
    monkeypatch.setattr(br, "unfit_device", lambda d: None)
    monkeypatch.setattr(br, "mm", lambda a, b, cfg: (ran.append(cfg), torch.nn.functional.linear(a, b))[1])
    cfg = br.preferred(8, N, K)[0]
    monkeypatch.setattr(bg, "decide_stream", lambda n, k, W, dev, serve: {8: (cfg, 1.0, 2.0), 16: None, 32: None, 64: None})
    xs = x.as_subclass(_T)
    assert bg.maybe(xs, w, None) is None and ran == ["as before"]                                                # first met inside a capture: the kernel of before
    state["capture"] = False
    y = bg.maybe(xs, w, None)
    assert ran[-1] == cfg and y.shape == (2, 4, N) and torch.equal(y.as_subclass(torch.Tensor), torch.nn.functional.linear(x, w))
    assert bg.maybe(torch.randn(12, K).to(torch.bfloat16).as_subclass(_T), w, None) is None and ran[-1] == "as before"        # nine to sixteen rows: no winner there
    state["capture"] = True
    assert bg.maybe(xs, w, None) is not None and ran[-1] == cfg                                                  # decided: a recorded round takes the same kernel
    monkeypatch.setenv("FLLIPER_FORMHP_BF16_ROWS", "0")
    assert bg.maybe(xs, w, None) is None and ran[-1] == "as before"
    bg.reset()


def test_the_tries_of_eight_rows_hold_what_the_card_found_fastest():
    # the card check of 23.12. (RTX 5090, 8 rows, cold): the fastest variant of every shape of a round
    found = {(16384, 2560): (1, 1, 20, 16), (2560, 6144): (1, 1, 24, 16), (13312, 2560): (1, 2, 10, 16), (1280, 2560): (1, 1, 20, 16), (512, 2560): (1, 1, 20, 16), (2560, 640): (1, 1, 5, 16),
             (96, 2560): (1, 1, 20, 16), (15360, 2560): (1, 1, 20, 16), (6144, 2560): (1, 1, 20, 16), (2560, 7680): (1, 1, 20, 16), (2560, 4096): (1, 1, 16, 16)}
    from flliper.srt.layers.quantization import formhp_bf16_gemv as bg

    for (n, k), cfg in found.items():
        assert cfg in br.preferred(8, n, k)[: bg.STREAM_TRIES], (n, k)
        for rows in bg.STREAM_ROWS:
            assert sorted(br.preferred(rows, n, k)) == sorted(br.candidates(rows, n, k)) and br.preferred(rows, n, k)
