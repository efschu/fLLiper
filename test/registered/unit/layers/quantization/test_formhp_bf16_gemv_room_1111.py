# SPDX-License-Identifier: Apache-2.0
"""formhp-verteiler-1111 case (a) (CPU only): the BF16-GEMV race decides BEFORE it allocates its fp32 oracle.

int11 (boot 39de6c29f9_092534): the race's ``w.float()`` (an fp32 copy of the whole weight, n*k*4 B) demanded
60 MiB at 1 MiB free during the capture warm-up, unbooked -- a class-C allocation past the Hauptverteiler (a false OOM
that also drove OOM-RESERVE +128 MiB). Fix: ``_race_room`` reads the card's free VRAM (the distributor's one read Stelle
formhp_vram_mapper.frei when restored, else the driver) and ``maybe`` skips the race when free < oracle + hard line.
"""
from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.layers.quantization import formhp_bf16_gemv as bg  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

MIB = 1 << 20


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delitem(sys.modules, "flliper.srt.formhp_vram_mapper", raising=False)  # the mapper is restored later; test the driver fallback
    bg._DECISIONS.clear()
    yield
    bg._DECISIONS.clear()


def _free(monkeypatch, mib):
    monkeypatch.setattr(bg.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(bg.torch.cuda, "mem_get_info", lambda dev=None: (int(mib * MIB), int(32000 * MIB)))


def test_race_room_gates_on_free_vs_full_price_plus_hard_line(monkeypatch):
    # n=6144 k=2560 -> oracle 60 MiB; the FULL price adds x/base/flush(128)/graph margin, the FULL hard line reserve+step
    bucket = (64, 64, (8,))
    need = bg._race_price_mib(6144, 2560, bucket) + bg._race_hard_line_mib()
    assert need > 60.0 + 400.0                                                  # B2: more than the bare oracle + 400
    _free(monkeypatch, need - 1.0)
    assert bg._race_room(6144, 2560, types.SimpleNamespace(index=0), bucket) is False   # 1 MiB short: skip
    _free(monkeypatch, need)
    assert bg._race_room(6144, 2560, types.SimpleNamespace(index=0), bucket) is True    # exactly price + hard line
    _free(monkeypatch, need + 1000.0)
    assert bg._race_room(6144, 2560, types.SimpleNamespace(index=0), bucket) is True


def test_hard_line_includes_reserve_and_oom_step(monkeypatch):
    # B1: the hard line is near-OOM 400 + user reserve + OOM step, not just 400
    from flliper.srt import formhp_chunk_fit as cf
    monkeypatch.setattr(cf, "user_reserve_bytes", lambda: 256 * MIB)
    monkeypatch.setattr(cf, "lend_keep_oom_step_mib", lambda: 256)
    assert bg._race_hard_line_mib() == pytest.approx(400.0 + 256.0 + 256.0)


def test_price_includes_flush_x_base(monkeypatch):
    # B2: the price carries the 128 MiB flush buffer + x.float() + the bf16 base, not only the oracle
    monkeypatch.setenv("FLLIPER_FORMHP_FP8_AUTOTUNE_FLUSH_MIB", "128")
    p = bg._race_price_mib(6144, 2560, (64, 64, (8,)))
    oracle = 6144 * 2560 * 4 / MIB
    assert p >= oracle + 128.0                                                  # at least oracle + flush
    assert p > oracle + 128.0                                                   # x + base + graph margin on top


def test_race_room_unreadable_skips(monkeypatch):
    monkeypatch.setattr(bg.torch.cuda, "is_available", lambda: True)

    def boom(dev=None):
        raise RuntimeError("no driver")
    monkeypatch.setattr(bg.torch.cuda, "mem_get_info", boom)
    assert bg._race_room(6144, 2560, types.SimpleNamespace(index=0)) is False   # never allocate past the distributor


def test_race_room_uses_the_mapper_when_present(monkeypatch):
    seen = []
    fake = types.SimpleNamespace(frei=lambda card=0, why="": seen.append((card, why)) or 100000.0)
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_vram_mapper", fake)
    assert bg._race_room(6144, 2560, types.SimpleNamespace(index=0)) is True
    assert seen == [(0, "gemv-race-oracle")]                                    # the distributor's one read Stelle


def _maybe_env(monkeypatch, room):
    monkeypatch.setattr(bg, "_HAS_TRITON", True)
    monkeypatch.setattr(bg, "enabled", lambda: True)
    monkeypatch.setattr(bg, "_capturing", lambda: False)
    monkeypatch.setattr(bg, "_is_cuda", lambda t: True)
    monkeypatch.setattr(bg, "_race_room", lambda n, k, dev, bucket=None: room)
    monkeypatch.setattr(bg, "bucket_of", lambda m: (64, 64, (8,)))
    calls = []
    monkeypatch.setattr(bg, "decide", lambda *a, **k: calls.append(1) or None)
    return calls


def test_maybe_skips_the_race_when_no_room(monkeypatch):
    calls = _maybe_env(monkeypatch, room=False)
    x = torch.zeros(8, 2560, dtype=torch.bfloat16)
    w = torch.zeros(6144, 2560, dtype=torch.bfloat16)
    assert bg.maybe(x, w, None) is None
    assert calls == []                                                       # decide() never ran: no unbooked oracle
    assert bg._DECISIONS[(None, 6144, 2560, 64)] is None                       # cuBLAS serves this shape


def test_maybe_runs_the_race_when_room(monkeypatch):
    calls = _maybe_env(monkeypatch, room=True)
    x = torch.zeros(8, 2560, dtype=torch.bfloat16)
    w = torch.zeros(6144, 2560, dtype=torch.bfloat16)
    bg.maybe(x, w, None)
    assert calls == [1]                                                      # the gate let the race through


def test_the_gate_is_wired_before_decide():
    import inspect
    src = inspect.getsource(bg._split_k)
    assert "_race_room(n, k, dev, bucket)" in src and src.index("_race_room(n, k, dev, bucket)") < src.index("decide(n, k, bucket, weight, dev)")
    assert '_fvl.scope("gemv-race-oracle"' in src                              # B2: book before allocating, not just check


def test_a_failed_race_really_calls_oom_caught(monkeypatch):
    """Review on 65b05d399b: the except branch of maybe() must REALLY call oom_caught("gemv-race", exc), so a caught race
    OOM is named and does not drive the OOM step. decide() raises -> the except fires -> oom_caught is called."""
    from flliper.srt import formhp_vram_ledger as vl
    calls = _maybe_env(monkeypatch, room=True)
    seen = []
    monkeypatch.setattr(vl, "oom_caught", lambda why, exc=None: seen.append((why, type(exc).__name__)))

    def boom(*a, **k):
        raise torch.cuda.OutOfMemoryError("simulated race OOM")
    monkeypatch.setattr(bg, "decide", boom)
    x = torch.zeros(8, 2560, dtype=torch.bfloat16)
    w = torch.zeros(6144, 2560, dtype=torch.bfloat16)
    assert bg.maybe(x, w, None) is None                                       # cuBLAS fallback
    assert seen and seen[0][0] == "gemv-race"                                 # oom_caught really triggered in the except
    assert bg._DECISIONS[(None, 6144, 2560, 64)] is None
