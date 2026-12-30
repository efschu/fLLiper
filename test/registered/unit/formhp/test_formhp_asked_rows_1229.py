# SPDX-License-Identifier: Apache-2.0
"""FORMHP-CHUNK-FIT: a prompt pass somebody asks log probabilities of takes more, and is booked with it. DeepSeek-V4.1 computes of a prompt's end only the rows the last one depends on in its upper blocks; with log probabilities it
computes them all, and works the prompt's own out of them. Passes of 4 097 rows took 2 710 MiB at the most with them, their neighbours 1 986 to 2 262. What it is comes from the sizes of what is made. Any user can ask that.

The real price functions; a scheduler made of the two lists the hook reads. CPU only, plain pytest."""
import json
import os
import sys
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import test_formhp_price_measured_1229 as PM  # noqa: E402

from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_construct as FC  # noqa: E402
from flliper.srt import formhp_pass_price as PP  # noqa: E402
from flliper.srt import formhp_pfpool as pool  # noqa: E402
from flliper.srt import formhp_plan as P  # noqa: E402
from flliper.srt import formhp_scheduler_hooks as H  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

MIB, ROOM = 1 << 20, PM.ROOM
model = PM.model
#: the model's own text settings, as far as the sizes ask for them
TEXT = {"hidden_size": 5120, "hc_mult": 4, "vocab_size": 129280}
WIDTHS = (1, 64, 65, 700, 1088, 1281, 2000, 2815, 2816, 3136, 4000, 4096, 4097, 9000, 16384)


@pytest.fixture
def asked(model, monkeypatch, tmp_path):
    """The profile with the figures of the model's sizes; nobody asks yet."""
    (tmp_path / "config.json").write_text(json.dumps({"text_config": TEXT}))
    more = FC.ds41_all_rows(str(tmp_path))
    P.set_model_profile({**PM.PROFILE, **more})
    monkeypatch.setitem(cf.ASKED, "rows", False)
    return more["all_rows"]


def _sched(half=None, waits=()):
    return NS(chunked_req=half, waiting_queue=list(waits))


def test_what_it_takes_by_the_sizes_of_what_is_made(asked):
    """Four residual streams of every row in fp32, its last row and the copy for the head; 64 rows of logits three times over."""
    assert asked["row_bytes"] == 4 * 5120 * (4 + 2) and asked["mib"] == pytest.approx(3 * 64 * 129280 * 4 / MIB + FC.DS41_ASKED_MISFIT_MIB)
    assert cf.asked_bytes(4096) == 0
    cf.note_asked([NS(return_logprob=True)])
    r = PM.Run()
    assert r.books(4096) >= 2710 and r.books(4097) >= 2710, "the dearest that was seen, at 4 097 rows"
    assert r.books(1088) >= 1338
    assert cf.asked_bytes(4096) == int(4096 * asked["row_bytes"] + asked["mib"] * MIB)


@pytest.mark.parametrize("begin", ("nothing yet", "a long prompt", "all"))
def test_the_price_has_it_where_somebody_asks_and_nowhere_else(asked, begin):
    r = PM._begins()[begin]()
    fit = cf.ChunkFit(16384, 64)
    plain = {n: r.books(n) for n in WIDTHS}
    booked = {n: fit._missed_now(n) for n in WIDTHS}
    H.note_asked(_sched(None, [NS(return_logprob=False), NS(return_logprob=True)]))
    for n in WIDTHS:
        assert r.books(n) == pytest.approx(plain[n] + cf.asked_bytes(n) / MIB) and fit._missed_now(n) == booked[n] + cf.asked_bytes(n) > booked[n]
    PM._rises(r)
    H.note_asked(_sched(NS(return_logprob=False), [NS()]))
    assert {n: r.books(n) for n in WIDTHS} == plain


def test_a_kept_pool_does_not_pay_for_it(asked, monkeypatch):
    monkeypatch.setattr(cf, "_kept_rows", lambda: 8192)
    credit = lambda _r: 9000 * MIB  # noqa: E731
    price = lambda r: 2000 * MIB  # noqa: E731
    was = cf._net_of_pool(price(4000), 4000, price, credit)
    H.note_asked(_sched(NS(return_logprob=True)))
    assert cf._net_of_pool(price(4000), 4000, price, credit) == was + cf.asked_bytes(4000) and cf.ChunkFit(16384, 64)._missed_now(4000) == cf.asked_bytes(4000)


def test_who_is_asked(asked):
    ask, no = NS(return_logprob=True), NS(return_logprob=False)
    for sched, want in ((_sched(ask), True), (_sched(None, [no, NS(return_logprob=False, is_prefill_only=True)]), True), (_sched(NS(return_hidden_states=True)), True), (_sched(no, [ask]), True), (_sched(None, [no, no]), False), (_sched(), False), (_sched(None, [NS()]), False), (NS(chunked_req=None, waiting_queue=None), False)):
        H.note_asked(sched)
        assert cf.ASKED["rows"] is want
    H.note_asked(NS())                                       # (a stand-in without the lists: said, and nothing raised)


def test_a_few_rows_go_without_a_decision_only_where_nobody_asks(asked, monkeypatch):
    monkeypatch.setattr(H, "room_seats", lambda s: 4)
    monkeypatch.setattr(cf, "uncached_rows", lambda r: 40)
    monkeypatch.setattr(H, "short_rest_edge", lambda rows: 64)
    for r in (NS(return_logprob=True), NS(is_prefill_only=True)):
        s = _sched(None, [NS(), r])
        s.forward_ct = 1
        assert H._short_rest(s, NS())[0] == "every row is asked for"


@pytest.mark.parametrize("room, why", [(235, "the card is short"), (236, None)])
def test_a_few_rows_behind_a_long_conversation_pay_for_what_they_stage(monkeypatch, room, why):
    """100 MiB by its width and 136 for the keys and values behind 262 000 tokens. MUTANTS: they are left out (235 MiB are enough); they are worked out before it is said whose they are (the last pass's: none)."""
    from flliper.srt import formhp_kvstream as KS
    from flliper.srt import formhp_pfpool as PP

    monkeypatch.setitem(KS._STAGE, "reqs", ())
    monkeypatch.setitem(KS._STAGE, "rem", None)
    monkeypatch.setattr(PP, "set_pass_prefix", lambda p: None)
    monkeypatch.setattr(H, "room_seats", lambda s: 4)
    monkeypatch.setattr(H, "pass_prefix_forecast", lambda s: 262000)
    monkeypatch.setattr(H, "pass_staging_forecast", lambda s: [(262000, 100)])
    monkeypatch.setattr(cf, "uncached_rows", lambda r: 100)
    monkeypatch.setattr(cf, "short_rest_bytes", lambda rows: 100 * MIB)
    monkeypatch.setattr(cf, "short_rest_room", lambda: room * MIB)
    monkeypatch.setattr(cf, "_kv_staging", lambda rows: 136 * MIB if KS._STAGE["reqs"] == ((262000, 100),) and KS._STAGE["rem"] == rows == 100 else 0)
    s = _sched(None, [NS()])
    s.forward_ct = 1
    assert H._short_rest(s, NS(measure_open=lambda rows: False)) == (why, 100, 236 * MIB, room * MIB)


def test_no_line_of_the_wide_passes_learns_it(asked, monkeypatch):
    """MUTANT (handed on whole): 8 192 rows are priced 1.2 GiB dearer behind one such pass."""
    said = []
    monkeypatch.setattr(PP, "note", lambda *a, **k: said.append(a))
    monkeypatch.setattr(pool, "note_widen_peak", lambda *a, **k: said.append(a))
    lp = {"id": 5, "rows": 8192, "res_start": 9000 * MIB, "pool_start": 0, "pool_after": 3000 * MIB, "own_peak": 0}
    monkeypatch.setattr(pool, "_LASTPASS", {**pool._LASTPASS, **lp})
    fit = cf.ChunkFit(16384, 64)
    monkeypatch.setattr(cf, "_ACTIVE_FIT", [fit])
    for ran in (True, False):
        fit._asked_ran = ran
        assert cf.asked_of_the_last(8192) == (cf.asked_bytes(8192, True) if ran else 0) == pool._asked_of(8192)
        pool.note_outside((9000 + 3000 + 1500) * MIB, 0)
        assert bool(said) is not ran, "counter-check: one that nobody asks that of is learned"


def test_it_stands_in_the_cards_book_by_its_own_name(asked, monkeypatch):
    from flliper.srt import formhp_vram_ledger as L

    said = {}
    monkeypatch.setattr(L, "name_parts", lambda name, parts: said.update(parts))
    fit = cf.ChunkFit(16384, 64)
    H.note_asked(_sched(NS(return_logprob=True)))
    fit._name_missed(3000)
    assert said == {cf.ASKED_NAME: pytest.approx(cf.asked_bytes(3000) / MIB)}
    said.clear()
    fit._name_missed(8192)
    assert said == {cf.ASKED_NAME: pytest.approx(cf.asked_bytes(8192) / MIB), PM.TABLE["name"]: pytest.approx(PM.TABLE["mib"])}


def test_such_a_pass_is_no_price_of_the_ones_nobody_asks_that_of(asked, monkeypatch):
    """What it took beyond its item is learned, the item is not."""
    fit = cf.ChunkFit(16384, 64)
    monkeypatch.setattr(fit, "_took_cold", lambda: True)
    more = cf.asked_bytes(4000, True) // MIB
    lp = {"rows": 4000, "res_start": 9000 * MIB, "pool_start": 0, "pool_after": 1800 * MIB, "own_peak": (9000 + 1800 + 900) * MIB, "emptied": 0, "returned": 0}
    fit._asked_ran = True
    fit._note_took_pool(lp, (9000 + 1800 + 900) * MIB)
    assert cf.TOOK[4096][4] // MIB in (2700 - more - 1, 2700 - more, 2700 - more + 1)
    cf.TOOK.clear()
    fit._asked_ran = False
    fit._note_took_pool(lp, (9000 + 1800 + 900) * MIB)
    assert cf.TOOK[4096][4] == 2700 * MIB


def test_who_only_waited_is_no_part_of_the_pass_that_ran(asked, monkeypatch):
    """Priced for him all the same: he might have been taken. MUTANT (what the decision was told counts): 725 MiB go off a pass of 4 096 rows that nobody asked that of, and the next one is priced too low."""
    fit = cf.ChunkFit(16384, 64)
    fit._asked_ran = True
    s = NS(_formhp_chunk_fit=fit)
    H._book_launch(s, NS(extend_num_tokens=0, reqs=[NS(return_logprob=False)]))
    assert fit._asked_ran is False
    H._book_launch(s, NS(extend_num_tokens=0, reqs=[NS(return_logprob=False), NS(return_logprob=True)]))
    assert fit._asked_ran is True
    H._book_launch(NS(_formhp_chunk_fit=NS()), NS(extend_num_tokens=0, reqs=()))
    H._book_launch(NS(), None)


def test_a_few_rows_of_it_do_not_make_the_next_short_questions_dear(asked, monkeypatch):
    """Twice the dearest of the last eight is the price of a pass of up to 64 rows. MUTANT (it is learned like the others): one such question, and the next eight are priced for 700 MiB."""
    monkeypatch.setattr(cf, "_ACTIVE_FIT", [cf.ChunkFit(16384, 64)])
    fit = cf._ACTIVE_FIT[-1]
    for _ in range(cf.SHORT_SURE):
        cf.note_short_pass(40, 20 * MIB)
    was = cf.short_pass_bytes(40)
    fit._asked_ran = True
    cf.note_short_pass(40, 350 * MIB)
    assert cf.short_pass_bytes(40) == was and len(cf.SHORT_TOOK) == cf.SHORT_SURE
    fit.short_rest(40, 64)
    cf.note_short_pass(40, 30 * MIB)
    assert cf.short_pass_bytes(40) > was, "the next one without it is learned again"


def test_every_other_model_keeps_its_prices_to_the_byte():
    """The Qwen, the 95B, the 422B: their profiles have no such figures."""
    for prof in ({"pass_over_mib": 60.0}, {"pass_saturates": True}, {k: v for k, v in PM.PROFILE.items()}):
        P.set_model_profile(prof)
        r = PM.Run().passes(*PM.TOOK[:12])
        H.note_asked(_sched())
        fit = cf.ChunkFit(16384, 64)
        plain, booked = {n: r.books(n) for n in WIDTHS}, {n: fit._missed_now(n) for n in WIDTHS}
        H.note_asked(_sched(NS(return_logprob=True)))
        assert cf.ASKED["rows"] and {n: r.books(n) for n in WIDTHS} == plain and {n: fit._missed_now(n) for n in WIDTHS} == booked
        H.note_asked(_sched())


def test_no_checkpoint_no_figures(tmp_path):
    assert FC.ds41_all_rows(str(tmp_path / "nothing")) == {}


def test_the_width_is_sized_behind_the_question():
    """MUTANT (the question comes behind the first price): the pass is sized by what the last one was asked."""
    import inspect

    src = inspect.getsource(H.chunk_fit_width)
    assert src.count("note_asked(self)") == 1 and src.index("note_asked(self)") < src.index("short_rest_width(self, fit)") < src.index("fit.decide(")


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
