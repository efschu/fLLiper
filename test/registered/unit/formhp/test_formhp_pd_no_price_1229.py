# SPDX-License-Identifier: Apache-2.0
"""FORMHP-CHUNK-FIT: a prompt that DeepSeek-V4.1 computes in wide pieces or through all cards (FORMHP-PD) teaches the price of a pass nothing, and what it books stays its own business. The card is the made-up allocator of
test_formhp_paketr_1103, the peak watch is the real one; which passes are such ones is held in test_deepseek_v41_pd_1228 and test_deepseek_v41_lead_1228. The figures are a run's: 102 499 tokens through all cards stood in the
books as "a pass of 8038 rows took 3672 MiB, 559 over its booking". CPU only, plain pytest."""
import logging
import os
import sys
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import test_formhp_paketr_1103 as PR  # noqa: E402
from test_formhp_pd_card_1228 import books  # noqa: E402  (up here: that module asks for a card, and the fixtures put another torch.cuda in its place)

from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_vram_ledger as L  # noqa: E402
from flliper.srt import formhp_vram_rest as rest  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

MIB, PD = 1 << 20, "flliper.srt.models.deepseek_v41_pd"
card = PR.card
A0, RES0, FREE0 = 12000, 13000, 12000
ROWS, TOOK = 7074, 2542                                         # an ordinary pass
PIPE = (8038, 3672)                                             # 102 499 tokens through all cards
PIECE = (8092, 5141)                                            # a wide piece of 43 156
EMPTY = (8032, 0)                                               # tokens that were computed before


@pytest.fixture
def pd(card, monkeypatch):
    """The model's module, as far as it is asked: ``n`` counts."""
    said = {"n": 7}
    monkeypatch.setitem(sys.modules, PD, NS(OTHER_PASSES=said))
    monkeypatch.setattr(cf, "OTHER_PASS_STATS", {"kept_out": 0})
    monkeypatch.setattr(cf, "_stage_pass_now", lambda: False)
    rest.reset_for_tests()
    yield said
    rest.reset_for_tests()


class Run:
    """A server's passes one behind the other: every one is decided, runs, and is taken down by the decision of the next."""

    def __init__(self):
        self.fit, self.ct = cf.ChunkFit(16384, 64), 0
        self.decide()

    def decide(self, booked=3113):
        PR._set(A0, RES0, FREE0)
        self.fit.decide(forward_ct=self.ct)
        self.fit._booked_mib = booked

    def forward(self, rows, took, other=None):
        """``other``: the module's count, where the prompt goes another way."""
        self.ct += 1
        if other is not None:
            other["n"] += 1
        PR._touch(A0 + took, RES0 + took)
        self.fit.note_forward(self.ct, rows)

    def one(self, rows, took, other=None):
        self.forward(rows, took, other)
        self.decide()

    def knows(self):
        f = self.fit
        return f.sample, f._good, tuple(f.demand_points), f.demand_mib_per_row, rest.pass_over_mib(), rest.pass_rest_mib()


def test_what_goes_another_way_teaches_no_price(pd, caplog):
    """The pipeline, a wide piece, a pass that found its tokens computed: price, floor, demand and the rest beside the next pass stay. Said once. Counter-check: the same passes without the word teach every one of these."""
    r = Run()
    r.one(ROWS, TOOK)
    was = r.knows()
    assert was[0] == (ROWS, TOOK * MIB) and was[1] is not None and was[2] and was[4] == rest.PASS_OVER_MIB
    with caplog.at_level(logging.INFO):
        for rows, took in (PIPE, EMPTY, EMPTY, PIECE, EMPTY):
            r.one(rows, took, pd)
            assert r.knows() == was, (rows, took)
    assert cf.OTHER_PASS_STATS["kept_out"] == 5 and sum("kept out of the prices" in m.getMessage() for m in caplog.records) == 1
    alone = Run()
    alone.one(ROWS, TOOK)
    alone.one(*PIPE)
    assert alone.knows()[0] == (PIPE[0], PIPE[1] * MIB) and alone.knows()[4] == PIPE[1] - 3113 == 559
    alone.one(*PIECE)
    assert alone.knows()[4] == PIECE[1] - 3113 > 2000
    empty = Run()
    empty.one(ROWS, TOOK)
    empty.one(*EMPTY)
    assert empty.fit._good[0] == EMPTY[0], "a width that fits wherever a pass without work has run"


def test_the_next_ordinary_pass_has_a_reading_of_its_own(pd):
    """Behind the pipeline an ordinary pass that takes a little more than the last one: that much is learned, not the pipeline's peak, which torch still shows. Nobody resets the counter but the watch."""
    r = Run()
    r.one(ROWS, TOOK)
    r.one(*PIPE, pd)
    assert PR._Alloc.cuda.peak_alloc < (A0 + PIPE[1]) * MIB, "the decision opens a reading of its own"
    r.one(7400, 2700)
    assert r.fit.sample == (7400, 2700 * MIB) and rest.pass_over_mib() == rest.PASS_OVER_MIB and cf.OTHER_PASS_STATS["kept_out"] == 1


def test_an_ordinary_pass_in_the_same_reading_learns_nothing(pd):
    """No decision lies between the pipeline's pass and a short question's: the peak since the last decision is the pipeline's, and the last pass that ran an ordinary one. MUTANT (the last pass alone is asked): 5141 MiB for 7 400
    rows."""
    r = Run()
    r.one(ROWS, TOOK)
    was = r.knows()
    r.forward(*PIECE, pd)
    r.forward(7400, 2700)
    r.decide()
    assert r.knows() == was
    r.one(7400, 2700)
    assert r.fit.sample == (7400, 2700 * MIB)


def test_what_it_books_stays_booked(pd, monkeypatch, tmp_path):
    """A wide piece stands in the card's books while its pass is taken down, with every byte it asked for, until it gives them back itself; and the next pass is priced as it was."""
    led = books(L, tmp_path / "books.json")
    monkeypatch.setitem(L._CARD, "ledger", led)
    r = Run()
    r.one(ROWS, TOOK)
    price = lambda: int(cf.effective_need_bytes(8192, r.fit.sample, mib_per_row=r.fit.demand_mib_per_row, fit=r.fit.demand_fit()))  # noqa: E731
    before = price()
    r.forward(*PIECE, pd)
    led.hold("a prompt's middle", 5000.0, lent=True, reserved=True)
    r.decide()
    assert led.scopes["a prompt's middle"] == 5000.0 and price() == before and cf.OTHER_PASS_STATS["kept_out"] == 1
    led.hold("a prompt's middle", 0)
    assert "a prompt's middle" not in led.scopes


def test_its_cold_experts_are_not_the_next_passs(pd, monkeypatch):
    """What passes of up to 4 096 rows took is kept apart by whether they streamed experts: the pipeline's pass has streamed some, the next one none. MUTANT (nobody counts them off): the next one is taken for one that did."""
    streamed = [100]
    monkeypatch.setattr(cf, "cold_streamed", lambda: streamed[0])
    r = Run()
    r.one(ROWS, TOOK)
    r.fit._took_cold()
    streamed[0] = 900
    r.one(*PIPE, pd)
    assert r.fit._took_cold() is False


def test_refused_memory_makes_the_next_pass_narrower_all_the_same(pd, monkeypatch):
    refused = [0]
    monkeypatch.setattr(cf._SA, "refused", lambda _torch: refused[0])
    r = Run()
    r.one(ROWS, TOOK)
    r.forward(*PIPE, pd)
    refused[0] = 2
    r.decide()
    assert r.fit._good is None and r.fit._refused_width() is not None and r.fit.sample == (ROWS, TOOK * MIB)


def test_a_model_without_it(card, monkeypatch):
    """EXL3's models, Qwen, ...: the module is not there, nobody loads it, and every pass is learned as before."""
    monkeypatch.delitem(sys.modules, PD, raising=False)
    monkeypatch.setattr(cf, "_stage_pass_now", lambda: False)
    monkeypatch.setattr(cf, "OTHER_PASS_STATS", {"kept_out": 0})
    r = Run()
    r.one(ROWS, TOOK)
    r.one(*PIPE)
    assert PD not in sys.modules and cf._other_passes() == 0 and r.fit.sample == (PIPE[0], PIPE[1] * MIB) and cf.OTHER_PASS_STATS["kept_out"] == 0
    monkeypatch.setitem(sys.modules, PD, NS())
    assert cf._other_passes() == 0
    rest.reset_for_tests()
