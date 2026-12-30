# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1219 (k23): the WHOLE pinned K/V host copy (FORMHP-KVSTREAM without a stage form) is booked at the host sub-account.

Device 20.12. (ks1, Mistral Large 5 with the K/V stream, boot 2de6dc385b): "FORMHP-KVSTREAM ON: the QSA layers' K/V live in pinned host
RAM (1.13 GiB for 147457 rows x 8 layers, torch.bfloat16)" and 0 x "FORMHP-HOSTKONTO book kv_host"; the host-RAM plan of the same boot
said "kv_stream_gib=0.02". Without a stage form (no K/V ladder: Form B without a pdflip group) ``formhp_kvstream._host_copy_alloc`` pins
the copy whole through ``alloc_pinned``, which booked nothing, and the plan priced the staged boot stage at 1 byte an element.

Pinned here:
  * the whole copy books ``kv_host`` BEFORE it is pinned (room first, like the staged copy) and once per buffer;
  * a refused pinning books the bytes back (no relief event) and raises as before;
  * the staged path keeps its own bookings (no second whole booking);
  * a zero-width buffer (a rank without a K/V head) books nothing;
  * the plan: Form B without a group plans the WHOLE copy, 'auto' prices the model dtype (the geometry's act_bytes).
"""

from __future__ import annotations

import os
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402  # isort:skip
import torch  # noqa: E402

from flliper.srt import formhp_host_konto as HK  # noqa: E402
from flliper.srt import formhp_hostkv as hk  # noqa: E402
from flliper.srt import formhp_kvstream as ks  # noqa: E402
from flliper.srt.pdflip import d_seat_vram as V  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

MIB = HK.MIB


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    for e in (HK.ENV, hk.ENV, "FLLIPER_PDFLIP_GROUP", "FLLIPER_FORMHP_KV_STAGE_TOKENS"):
        monkeypatch.delenv(e, raising=False)
    HK.reset_for_tests()
    hk.reset_for_tests()
    yield
    HK.reset_for_tests()
    hk.reset_for_tests()


def _konto(monkeypatch, avail: int = 100_000 * MIB):
    k = HK.HostKonto(avail_fn=lambda: avail, floor_bytes=10 * MIB, clock=lambda: 1.0)
    monkeypatch.setattr(HK, "konto", lambda: k)
    return k


def _no_form_with_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(V, "stage_form", lambda env=None: None)


def test_the_whole_copy_is_booked_before_it_is_pinned_once_per_buffer(monkeypatch):
    k = _konto(monkeypatch)
    _no_form_with_cuda(monkeypatch)
    seen = []
    monkeypatch.setattr(ks, "alloc_pinned", lambda shape, dtype=None: seen.append(k.posts.get("kv_host", 0))
                        or (torch.zeros(shape, dtype=torch.uint8), 1))
    rows, rb = 147_464, 512                                   # the ks1 pool: 147457 rows rounded to the stream's blocks, one bf16 K head of 256
    for _ in range(2 * 8):                                    # K and V of 8 attention layers
        t, _ptr = ks._host_copy_alloc((rows, rb), 4098)
        assert tuple(t.shape) == (rows, rb)
    assert seen[0] == rows * rb                               # the FIRST pinning already found its bytes booked
    assert seen == [(i + 1) * rows * rb for i in range(16)]
    assert k.posts["kv_host"] == 16 * rows * rb               # 1.13 GiB: the size the KVSTREAM ON line names
    assert abs(k.posts["kv_host"] / 2**30 - 1.125) < 0.01
    books = [ln for ln in HK.LINES if ln.startswith("FORMHP-HOSTKONTO book kv_host")]
    assert len(books) == 16 and "whole pinned K/V host copy" in books[0]


def test_a_refused_pinning_books_back_without_a_relief_event_and_raises(monkeypatch):
    k = _konto(monkeypatch)
    _no_form_with_cuda(monkeypatch)
    relief = []
    k.add_listener(lambda: relief.append("event"))
    k.add_sized_listener(lambda freed: relief.append(freed))

    def refuse(shape, dtype=None):
        raise RuntimeError("cannot pin (sim)")

    monkeypatch.setattr(ks, "alloc_pinned", refuse)
    with pytest.raises(RuntimeError):
        ks._host_copy_alloc((1024, 512), 1024)
    assert k.posts.get("kv_host", 0) == 0                     # every booking went back (both attempts: the branch and the way out)
    assert relief == []                                       # a rollback is no relief event (formhp_hostkv F3)
    assert any(ln.startswith("FORMHP-HOSTKONTO release kv_host") and "refused" in ln for ln in HK.LINES)


def test_the_staged_path_keeps_its_own_bookings(monkeypatch):
    k = _konto(monkeypatch)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(V, "stage_form", lambda env=None: SimpleNamespace(tokens=(65536, 131072)))
    calls = []
    monkeypatch.setattr(hk, "alloc_host_staged", lambda shape, boot_rows: calls.append(tuple(shape)) or (torch.zeros(shape, dtype=torch.uint8), 7))
    monkeypatch.setattr(ks, "alloc_pinned", lambda shape, dtype=None: pytest.fail("no whole copy with a stage form"))
    out = ks._host_copy_alloc((100, 512), 66048)
    assert out[1] == 7 and calls == [(100, 512)]
    assert k.posts.get("kv_host", 0) == 0                     # the (patched) staged path books its mapped steps itself, never the whole copy


def test_a_zero_width_buffer_books_nothing(monkeypatch):
    k = _konto(monkeypatch)
    _no_form_with_cuda(monkeypatch)
    monkeypatch.setattr(ks, "alloc_pinned", lambda shape, dtype=None: (torch.zeros(shape, dtype=torch.uint8), 1))
    ks._host_copy_alloc((1024, 0), 1024)                       # a rank without a K/V head (an expert peer of an uneven plan)
    assert k.posts.get("kv_host", 0) == 0 and not any("kv_host" in ln for ln in HK.LINES)


def test_without_the_account_nothing_is_booked_and_the_copy_still_comes(monkeypatch):
    monkeypatch.setenv(HK.ENV, "0")
    HK.reset_for_tests()
    _no_form_with_cuda(monkeypatch)
    monkeypatch.setattr(ks, "alloc_pinned", lambda shape, dtype=None: (torch.zeros(shape, dtype=torch.uint8), 1))
    t, _ = ks._host_copy_alloc((64, 512), 64)
    assert tuple(t.shape) == (64, 512) and HK.konto().posts == {}


import flliper.srt.mem_cache.sparse_mqa_kv_pool  # noqa: E402,F401 -- first imported while a test plays a CUDA box, its quantization imports ask the absent card


def _plan_env(monkeypatch, dtype: str):
    import flliper.srt.formhp_model_geometry as fmg

    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_KV_STREAM", "1")
    geo = SimpleNamespace(kind="geometry", attn_layers=8, kv_heads=1, head_dim=256, act_bytes=2)   # Mistral Large 5
    monkeypatch.setattr(fmg, "_BOOT_GEO", geo)
    monkeypatch.setattr("flliper.srt.runtime_context.get_server_args",
                        lambda: SimpleNamespace(max_total_tokens=147456, page_size=1, kv_cache_dtype=dtype))


def test_the_plan_prices_the_whole_copy_of_a_form_b_server_without_group(monkeypatch):
    from flliper.srt.formhp_kvstream import host_copy_gib
    from flliper.srt.formhp_plan import kv_stream_host_gib

    _plan_env(monkeypatch, "auto")
    gib = kv_stream_host_gib()
    assert gib == pytest.approx(host_copy_gib(8, 1 * 256 * 2, 147456 + 1), abs=1e-9)   # bf16 rows, every row: what the build pins
    assert abs(gib - 1.125) < 0.01                                                      # was 0.02 (4098 rows at 1 byte)


def test_the_plan_keeps_explicit_dtypes_and_the_staged_ladder(monkeypatch):
    from flliper.srt.formhp_kvstream import host_copy_gib
    from flliper.srt.formhp_plan import kv_stream_host_gib

    _plan_env(monkeypatch, "fp8_e4m3")
    assert kv_stream_host_gib() == pytest.approx(host_copy_gib(8, 256 * 1, 147457), abs=1e-9)   # an explicit fp8 cache: 1 byte
    monkeypatch.setenv("FLLIPER_PDFLIP_GROUP", "D")                                            # Qwen's group D: the ladder stages the copy
    monkeypatch.setenv("FLLIPER_FORMHP_KV_STAGE_TOKENS", "4096,8192")
    hk.reset_for_tests()
    assert kv_stream_host_gib() == pytest.approx(host_copy_gib(8, 256 * 1, 4096 + 2), abs=1e-9)
