# SPDX-License-Identifier: Apache-2.0
"""The shape of the fixed EXL3 launch's tiles, chosen by the clock at the start (models/deepseek_v41_tiles.py): which products are compared, that a round's launch names the fastest, that nothing else changes, and that no error
ends a start."""

import logging

import pytest
import torch
from test_deepseek_v41_few_rows_1229 import SMS, Ext, _trunk, lib  # noqa: F401

from flliper.srt.expfmt.kernel_impl import exl3_cuda
from flliper.srt.models import deepseek_v41_few_rows as F
from flliper.srt.models import deepseek_v41_tiles as K
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


class Shaped(Ext):
    """The library with its four shapes; the rule takes the third, or the first where that does not fit. ``wrong`` = a shape with another answer, ``deaf`` = one it launches the rule's for."""

    def __init__(self, path, wrong=0, deaf=0, shapes=4):
        super().__init__(path)
        self.wrong, self.deaf, self.shapes, self.named = wrong, deaf, shapes, []

    def exl3_gemm_num_kernel_shapes(self):
        return self.shapes

    def exl3_gemm_shape_compat(self, shape, m, k, n, bits, half):
        assert 1 <= shape <= self.shapes and bits in (3, 5, 6) and half is False
        return n % (128 * shape) == 0

    def exl3_gemm(self, a, tr, y, suh, had, svh, shape, mcg, mul1, sms):
        self.named.append((int(a.shape[0]), int(tr.shape[1]) * 16, shape, sms))
        rule = 3 if int(tr.shape[1]) * 16 % 384 == 0 else 1
        super().exl3_gemm(a, tr, y, suh, had, svh, -1, mcg, mul1, sms)
        if sms == 0:
            return 0
        if shape == self.wrong:
            y.mul_(1.1)
        return rule if shape in (-1, self.deaf) else shape


@pytest.fixture()
def there(lib, monkeypatch):  # noqa: F811
    def make(**how):
        e = Shaped(lib().__file__, **how)
        monkeypatch.setattr(exl3_cuda, "ext", lambda: e)
        from flliper.srt.layers.quantization import exl3

        monkeypatch.setattr(exl3, "gemm_force_sms", lambda device: 8)          # (the test's matrices are small: a card of eight blocks)
        return e

    monkeypatch.delenv(K.ENV, raising=False)
    return make


def test_the_fastest_shape_is_named_and_only_where_there_is_a_choice(there, caplog):
    e, t = there(), _trunk()
    t.few = {F.key_of(t.packed, ("layers.0.attn.wq_b",), 3, False): True}                                 # this one has a kernel for few rows
    asked = []

    def times(ways, device):
        us = []
        for w in ways:
            e.named.clear(), w()
            assert len(e.named) in (1, 3)                                                                 # every block of the product, or the one there is
            us.append({-1: 21.0, 4: 15.0}.get(e.named[0][2], 27.0))
            asked.append(e.named[0])
        return us

    with caplog.at_level(logging.INFO):
        K.settle(t, (3, 8, 12), times=times)
    wide = {key[1][0]: shape for key, shape in t.tiles.items()}
    assert wide == {512: 4, 1024: 4}, "wq_b and the head have a tile of 512 columns, wo_b (256) and the search (128) do not"
    assert {key[3] for key in t.tiles if key[1] == (512,)} == {8, 12} and {key[3] for key in t.tiles if key[1] == (1024,)} == {3, 8, 12}
    assert all(sms == 8 for _, _, _, sms in asked), "the number of blocks stays the card's: no tuner"
    assert "wq_b 8: 1) 7.0, 2) 9.0, 4) 5.0 -> 4" in caplog.text and "(stays)" not in caplog.text.split("wq_b")[0]
    e.named.clear()
    for T in (3, 5, 8):
        t.lin("layers.2.attn.wq_b", torch.ones(T, 128)), t.lin("layers.2.attn.wo_b", torch.ones(T, 256))
    assert [(T, n, shape, sms) for T, n, shape, sms in e.named] == [(3, 512, -1, 0), (3, 256, -1, 8), (5, 512, -1, 8), (5, 256, -1, 8), (8, 512, 4, 8), (8, 256, -1, 8)]


def test_the_rule_s_shape_stays_where_no_other_is_faster(there, caplog):
    there()
    t = _trunk()
    with caplog.at_level(logging.INFO):
        K.settle(t, (8,), times=lambda ways, device: [w() is None or 9.0 for w in ways])
    assert t.tiles == {} and "(stays)" in caplog.text and "0 of" in caplog.text


@pytest.mark.parametrize("how, says", [({"wrong": 2}, "off the rule's answer"), ({"deaf": 4}, "asked for shape 4, the library launched 1")])
def test_another_answer_or_another_kernel_keeps_the_rule(there, caplog, how, says):
    there(**how)
    t = _trunk()
    with caplog.at_level(logging.INFO):
        K.settle(t, (8,), times=lambda ways, device: [w() is None or 9.0 for w in ways])
    assert t.tiles == {} and "NOT IN USE" in caplog.text and says in caplog.text


@pytest.mark.parametrize("why", ["switched off", "one shape", "a card with more blocks than tiles", "an older library", "the library's own tuner"])
def test_a_start_without_a_choice(there, caplog, monkeypatch, why):
    e, t = there(shapes=1 if why == "one shape" else 4), _trunk()
    if why == "switched off":
        monkeypatch.setenv(K.ENV, "0")
    if why == "a card with more blocks than tiles":
        from flliper.srt.layers.quantization import exl3

        monkeypatch.setattr(exl3, "gemm_force_sms", lambda device: SMS)
    if why == "the library's own tuner":
        from flliper.srt.layers.quantization import exl3

        monkeypatch.setattr(exl3, "gemm_force_sms", lambda device: 0)
    if why == "an older library":
        monkeypatch.setattr(Shaped, "exl3_gemm_num_kernel_shapes", property(lambda self: (_ for _ in ()).throw(AttributeError("no such name"))))
    with caplog.at_level(logging.INFO):
        K.settle(t, (8,), times=lambda ways, device: pytest.fail("timed"))
    assert t.tiles == {}
    assert {"switched off": f"{K.ENV}=0", "an older library": "NOT IN USE", "the library's own tuner": "own tuner chooses"}.get(why, "") in caplog.text
    e.named.clear(), t.lin("layers.0.attn.wq_b", torch.ones(8, 128))
    assert [shape for _, _, shape, _ in e.named] == [-1]


def test_a_prompt_s_rows_and_a_server_without_a_card_are_left_alone(there, monkeypatch):
    from flliper.srt.layers.quantization import exl3

    there()
    t = _trunk()
    assert K.settle(t, (8,)) == {}                                                                     # (no card, no clock given)
    monkeypatch.setattr(exl3, "unpack_min_rows", lambda: 8)
    K.settle(t, (6, 8, 12), times=lambda ways, device: [w() is None or 9.0 - i for i, w in enumerate(ways)])
    assert {key[3] for key in t.tiles} == {6}, "from there on the weight is unpacked"


def test_the_drafter_s_products_are_asked_with_its_own_rows(there, caplog):
    """Five rows for every conversation of a launch, and as many as it reads a round with; what the rounds have found stays. Its bundles, and what has no choice, are not asked."""
    e, t = there(), _trunk()
    for i in range(1, 3):
        for p in ("trellis", "suh", "svh"):
            t.packed.setdefault(f"mtp.{i}.attn.wq_b", {})[p] = t.packed["mtp.0.attn.wq_b"][p].clone()
        t.packed[f"mtp.{i}.attn.wq_b"]["trellis"][0, 0, 0] += i
    t.packed["mtp.0.main_proj"] = {"trellis": torch.zeros((48, 64, 48), dtype=torch.int16), "suh": torch.ones(768).half(), "svh": torch.ones(1024).half()}
    t.tiles = {("a round's",): 2}
    rows = []

    def times(ways, device):
        us = []
        for w in ways:
            e.named.clear(), w()
            rows.append((e.named[0][:2], len(e.named)))
            us.append({-1: 20.0, 2: 10.0}.get(e.named[0][2], 30.0))
        return us

    with caplog.at_level(logging.INFO):
        K.settle_drafter(t, 5, (1, 2, 4), (8, 24), times=times)
    assert {r for r in rows} == {((T, 1024), 1) for T in (8, 24, 5, 10, 20)} | {((T, 512), 3) for T in (5, 10, 20)}, "(main_proj and the head have 1024 columns, each stands there once)"
    keys = [F.key_of(t.packed, (n,), T, False) for n, T in (("mtp.0.main_proj", 8), ("mtp.0.main_proj", 24), ("mtp.2.attn.wq_b", 5), ("mtp.2.attn.wq_b", 20), ("head", 5), ("head", 20))]
    assert all(t.tiles[k] == 2 for k in keys) and t.tiles["a round's",] == 2 and len(t.tiles) == 1 + 2 + 3 + 3
    assert F.key_of(t.packed, ("layers.0.attn.wq_b",), 5, False) not in t.tiles, "a round's has five bits"
    assert "the drafter's products, us a launch" in caplog.text and "wq_b 5: 1) 6.7, 2) 3.3, 4) 10.0 -> 2" in caplog.text
    e.named.clear(), t.lin("mtp.1.attn.wq_b", torch.ones(10, 128)), t.lin("mtp.1.attn.wq_b", torch.ones(9, 128))
    assert [shape for _, _, shape, _ in e.named] == [2, -1]


def test_a_drafter_that_goes_wrong_leaves_the_rounds_theirs(there, caplog):
    there(wrong=2)
    t = _trunk()
    t.tiles = {("a round's",): 4}
    with caplog.at_level(logging.INFO):
        K.settle_drafter(t, 5, (1,), (8,), times=lambda ways, device: [w() is None or 9.0 for w in ways])
    assert t.tiles == {("a round's",): 4} and "NOT IN USE for the drafter's products" in caplog.text
    assert K.settle_drafter(t, 5, (1,), (8,)) == t.tiles                                                 # (no card, no clock given)


def test_the_head_goes_through_the_card_s_l2_before_every_timing(there, monkeypatch):
    """What is timed stands in the card's memory, as in a round: the work in front of it is a product with the head."""
    e, t = there(), _trunk()
    t.home = type("Card", (), {"type": "cuda"})()
    seen = []

    def times(ways, device, ahead):
        e.named.clear(), ahead()
        seen.append([v[:2] for v in e.named])
        return [9.0 for _ in ways]

    real = torch.zeros
    monkeypatch.setattr(K, "card_times", times)
    monkeypatch.setattr(torch, "zeros", lambda *a, device=None, **k: real(*a, **k))
    monkeypatch.setattr(K, "_race", lambda trunk, what, blocks, key, shapes, times: {1: times([None], trunk.home)[0]})
    K.settle_drafter(t, 5, (1,), (8,))
    assert seen and all(v == [(1, 1024)] for v in seen)
