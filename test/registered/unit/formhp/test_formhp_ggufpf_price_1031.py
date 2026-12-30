# SPDX-License-Identifier: Apache-2.0
"""formhp-ggufpf-1031: the planner prices a GGUF tier call at the FUSED chain's peak only while the fused chain serves on the card.

formhp-ggufops-1031 (002727720) replaced the ~55 small torch kernels of ``gguf_arena._llama`` by four Triton launches
(``_llama_fused``): no ``where`` copies of g / u / y any more. The old price (formhp-ggufroom-1031) books 343 040 B per token
(H 2560, I 640, k 10); the fused chain holds 201 200 B (prep 24k incl. the llama.cpp MMQ routing + xf 4H + gu 8kI + h 4kI + y 4kH +
max(q8_1 of h at K padded to 512, ksum out 4H)). The lower price is only safe while the fused chain actually serves, so it is
coupled to the card's self-test verdict (``gguf_fuse._STATE``):

* no verdict yet (the boot plan runs before ``prepare_types``) -> the OLD price,
* verdict "ok" -> the fused price,
* a FAILED verdict (the fused chain fell back to the old torch chain) -> the OLD price again, automatically,
* FLLIPER_FORMHP_GGUF_FUSE=0 or FLLIPER_FORMHP_GGUF_FUSE_PRICE=0 -> the OLD price,
* the planner's memo (``formhp_plan.tier_transient_excess_bytes``) carries the verdict in its key: a verdict that arrives or fails
  re-prices the next pass,
* NVFP4 / every Marlin entry: byte-equal (excess 0, price key None).

Mutants named in the tests: price fused without a verdict; keep the fused price after a FAILED verdict; memo without the verdict.
CPU only, one file, plain pytest, never -n.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_expert_format as E  # noqa: E402
from flliper.srt import formhp_plan as P  # noqa: E402
from flliper.srt.expfmt.kernel_impl import gguf_fuse as F  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

H, I, K = 2560, 640, 10
OLD_PER_TOKEN = 4 * H + 20 * K * I + 8 * K * H  # lane skip on (default): 343 040
FUSED_PER_TOKEN = 4 * H + 24 * K + 12 * K * I + 4 * K * H + max(K * 1024 * 9 // 8, 4 * H)  # 201 200
MARLIN_PER_TOKEN = K * max(2 * I, H) * 2 + K * I * 2 + H * 2 + K * 4


class _Geo:
    hidden, moe_intermediate, top_k, act_bytes = H, I, K, 2


@pytest.fixture
def card(monkeypatch):
    """A fake card 0 for the verdict lookup (no CUDA in the test env); the fused chain's options present; a clean state."""
    for env in ("FLLIPER_FORMHP_GGUF_FUSE", "FLLIPER_FORMHP_GGUF_FUSE_PRICE", "FLLIPER_FORMHP_GGUF_LANE_SKIP", "FLLIPER_FORMHP_GGUF_ARITH"):
        monkeypatch.delenv(env, raising=False)
    monkeypatch.setattr(F, "_price_device_key", lambda: 0)
    monkeypatch.setattr(F, "_HAS_TRITON", True)
    monkeypatch.setattr(F, "_OPTS", {"enable_fp_fusion": False, "enable_reflect_ftz": False})
    saved = dict(F._STATE)
    F._STATE.clear()
    cur = E.current() if E._entry._CURRENT is not None else None
    E.set_current(E.FORMATS["gguf"])
    P._TIER_EXCESS_MEMO.clear()
    yield F._STATE
    F._STATE.clear()
    F._STATE.update(saved)
    E.set_current(cur)
    P._TIER_EXCESS_MEMO.clear()


def _price(rows=2048):
    return E.FORMATS["gguf"].prefill_tier_transient_bytes(rows, H, I, K)


def test_constants_from_the_code():
    assert OLD_PER_TOKEN == 343040
    assert FUSED_PER_TOKEN == 201200


def test_no_verdict_prices_the_old_chain(card):
    # mutant "price fused without a verdict" fails here: the boot plan runs before prepare_types
    assert F.price_verdict() == "no-verdict"
    assert _price() == 2048 * OLD_PER_TOKEN


def test_passed_verdict_prices_the_fused_chain(card):
    card[0] = "ok"
    assert F.price_verdict() == "fused" and F.fused_priced()
    assert _price() == 2048 * FUSED_PER_TOKEN
    assert _price(1) == FUSED_PER_TOKEN


def test_failed_verdict_falls_back_to_the_old_price(card):
    card[0] = "ok"
    assert _price() == 2048 * FUSED_PER_TOKEN
    # the self-test FAILED on this card (gguf_fuse.prepare keeps the reason): the old torch chain serves -> its peak is booked again
    card[0] = "ksum(mask=True, rsf=None, add=None, out=torch.float32) differs"
    assert F.price_verdict().startswith("failed: ")
    assert _price() == 2048 * OLD_PER_TOKEN


def test_switches_price_the_old_chain(card, monkeypatch):
    card[0] = "ok"
    monkeypatch.setenv("FLLIPER_FORMHP_GGUF_FUSE", "0")
    assert _price() == 2048 * OLD_PER_TOKEN
    monkeypatch.delenv("FLLIPER_FORMHP_GGUF_FUSE")
    monkeypatch.setenv("FLLIPER_FORMHP_GGUF_FUSE_PRICE", "0")
    assert F.price_verdict().startswith("price-switch-off")
    assert _price() == 2048 * OLD_PER_TOKEN
    monkeypatch.delenv("FLLIPER_FORMHP_GGUF_FUSE_PRICE")
    assert _price() == 2048 * FUSED_PER_TOKEN


def test_triton_without_the_exact_options_prices_the_old_chain(card, monkeypatch):
    card[0] = "ok"
    monkeypatch.setattr(F, "_OPTS", {})
    assert _price() == 2048 * OLD_PER_TOKEN


def test_other_card_verdict_does_not_price_this_card(card, monkeypatch):
    card[1] = "ok"  # a verdict for another card of the process
    assert _price() == 2048 * OLD_PER_TOKEN
    monkeypatch.setattr(F, "_price_device_key", lambda: 1)
    assert _price() == 2048 * FUSED_PER_TOKEN


def test_price_never_runs_the_selftest(card, monkeypatch):
    called = []
    monkeypatch.setattr(F, "prepare", lambda d: called.append(d) or True)
    monkeypatch.setattr(F, "selftest", lambda d: called.append(d) or (True, ""))
    _price()
    F.price_verdict()
    assert called == []
    assert card == {}


def test_a16_keeps_the_marlin_price(card, monkeypatch):
    card[0] = "ok"
    monkeypatch.setenv("FLLIPER_FORMHP_GGUF_ARITH", "a16")
    assert _price(7) == 7 * MARLIN_PER_TOKEN


def test_planner_memo_follows_the_verdict(card):
    # mutant "memo without the verdict" fails here: the first price (old) would be served after the verdict arrived
    geo = _Geo()
    c = 2048
    old_excess = c * (OLD_PER_TOKEN - MARLIN_PER_TOKEN)
    fused_excess = c * (FUSED_PER_TOKEN - MARLIN_PER_TOKEN)
    assert P.tier_transient_excess_bytes(c, geo=geo) == old_excess
    card[0] = "ok"
    assert P.tier_transient_excess_bytes(c, geo=geo) == fused_excess
    card[0] = "swiglu(mask=True) differs"
    assert P.tier_transient_excess_bytes(c, geo=geo) == old_excess


def test_nvfp4_and_marlin_entries_unchanged(card):
    card[0] = "ok"
    geo = _Geo()
    for name in ("nvfp4", "int4g128"):
        f = E.FORMATS[name]
        assert f.prefill_tier_price_key() is None
        assert f.prefill_tier_transient_bytes(2048, H, I, K) == 2048 * MARLIN_PER_TOKEN
        assert P.tier_transient_excess_bytes(4096, fmt=f, geo=geo) == 0


def test_price_key_is_the_verdict(card):
    assert E.FORMATS["gguf"].prefill_tier_price_key() == ("no-verdict", False, False)
    card[0] = "ok"
    assert E.FORMATS["gguf"].prefill_tier_price_key() == ("fused", False, False)
