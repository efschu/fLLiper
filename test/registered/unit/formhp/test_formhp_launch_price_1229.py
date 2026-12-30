# SPDX-License-Identifier: Apache-2.0
"""ds41-1229: a prompt pass is booked for what it really reads, and lent expert rows go back for that.

What was seen (DeepSeek-V4.1, four seats): short prompts, seven seconds of rest in which 16 levels of experts (6 777 MiB) were lent to the 5090, then a text of 4 097 tokens that had been read once before, asked with
the log probabilities of all its tokens. "FORMHP-LAYERPF plan ... prompt_rows=1", "FORMHP-SHORT-ROOM rows=64 priced=695 MiB ... levels=16 of 16 stay", "EXTENT ... 0, 4097": the forecast counted what the tree holds, the
admission may take nothing of it for such a request. The card was full in the first block, and it was the server's end.

Real are the tree, the request with its admission's own match, the forecasts of the scheduler's hooks, the chunk fit's booking, the card's ledger, the short pass's rule and the lend; the card, the exchange and the
prices are the test's. CPU only, plain pytest."""

from __future__ import annotations

import os
import sys
import types
from array import array

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

from test_formhp_passpost_1219 import CHUNK, _led  # noqa: E402
from test_formhp_short_room_1225 import LEVEL, World  # noqa: E402
from test_formhp_vramledger_1029 import _store  # noqa: E402,F401 -- autouse
from flliper.srt import formhp_chunk_fit as CF  # noqa: E402
from flliper.srt import formhp_lend_rows as LR  # noqa: E402
from flliper.srt import formhp_scheduler_hooks as H  # noqa: E402
from flliper.srt import formhp_short_room as SR  # noqa: E402
from flliper.srt import formhp_vram_ledger as VL  # noqa: E402
from flliper.srt.managers import schedule_batch as SB  # noqa: E402
from flliper.srt.managers.schedule_batch import Req  # noqa: E402
from flliper.srt.mem_cache.base_prefix_cache import InsertParams  # noqa: E402
from flliper.srt.mem_cache.radix_cache import RadixCache, RadixKey  # noqa: E402
from flliper.srt.model_executor.forward_batch_info import ForwardMode  # noqa: E402
from flliper.srt.sampling.sampling_params import SamplingParams  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

MIB, WIDTH, TEXT, LEVELS = 1 << 20, 8192, 4097, 11


def price(rows):
    """MiB of a pass of ``rows`` rows."""
    return 650.0 + 0.5 * rows


class Server:
    """A scheduler in front of its passes: the queue, the forecasts, the decision's booking, the admission, the last step in front of the launch."""

    def __init__(self, monkeypatch, tmp_path, *, pass_ready=None):
        self.w = World(monkeypatch, tmp_path, card=5000.0, levels=LEVELS)
        self.w.idle_tick = lambda was=self.w.idle_tick, **_k: was()
        monkeypatch.setitem(VL._CARD, "ledger", _led(20000, 5400))
        monkeypatch.setattr(SB, "get_server_args", lambda: types.SimpleNamespace(speculative_algorithm=None, strip_thinking_cache=False))      # (a request asks whether the start drafts: formhp_chunk_fit.wants_all_rows)
        monkeypatch.setattr(CF, "effective_need_bytes", lambda rows, *a, **k: int(price(rows) * MIB))
        for name in ("_side_pause", "_note_closed_out_of_run"):
            monkeypatch.setattr(H, name, lambda *a, **k: None)
        monkeypatch.setattr(H, "_sweep_before_prefill", lambda batch: None)
        self.fit = CF.ChunkFit(WIDTH, 64)
        self.model = types.SimpleNamespace(pass_ready=pass_ready or (lambda reqs: None))
        self.s = types.SimpleNamespace(_formhp_chunk_fit=self.fit, forward_ct=1, chunked_req=None, waiting_queue=[], page_size=64, running_batch=types.SimpleNamespace(reqs=[]), max_running_requests=4,
                                       tree_cache=RadixCache.create_simulated(), result_queue=[], get_num_allocatable_reqs=lambda bs: 4, _formhp_kvelastic_broken="none here",
                                       tp_worker=types.SimpleNamespace(model_runner=types.SimpleNamespace(model=self.model)))

    def asks(self, tokens, **how):
        req = Req(f"r{self.s.forward_ct}", "", array("q", tokens), SamplingParams(max_new_tokens=1), return_logprob="logprobs_from" in how, extra_key=how.get("extra_key"),
                  positional_embed_overrides=how.get("embeds"))
        req.logprob_start_len = how.get("logprobs_from", -1)
        self.s.waiting_queue.append(req)
        return req

    def passes(self, between=None):
        """The queue's next pass, up to its launch: -> (rows it was foreseen with, rows it reads, MiB free on the card when it launches)."""
        s, req = self.s, self.s.waiting_queue[0]
        H._lend_tick(True, s)                                                     # (the round's tick: a prompt waits)
        H.head_match_ahead(s), H.match_again(s)
        first, more = H.pass_shape_forecast(s)
        eff = int(price(WIDTH) * MIB)
        hold_b, hold_rows = self.fit._carried_hold(WIDTH, eff, None, first, more, False)
        self.fit._booked_as = (None, WIDTH, eff, hold_rows, hold_b)
        self.fit._book_pass(*self.fit._booked_as)
        self.fit._pend = WIDTH
        if between is not None:
            between()
        s.waiting_queue.pop(0)
        req.init_next_round_input(s.tree_cache)                                   # the admission
        rows = min(WIDTH, len(req.full_untruncated_fill_ids) - len(req.prefix_indices))
        H.handback_pre_run(s, types.SimpleNamespace(forward_mode=ForwardMode.EXTEND, extend_num_tokens=rows, reqs=[req]))
        free = self.w.free()
        self.fit.note_forward(s.forward_ct, rows, 1)
        s.forward_ct += 1
        done = req.origin_input_ids[: (len(req.prefix_indices) + rows) // 64 * 64]                    # (whole pages are kept)
        s.tree_cache.insert(InsertParams(key=RadixKey(token_ids=done, extra_key=req.extra_key), value=torch.arange(len(done), dtype=torch.int64)))
        return int(first), rows, free

    def rests(self):
        """Seconds without a prompt: experts are lent again."""
        self.w.now += 7.0
        self.w.grow(LEVELS)


@pytest.fixture
def server(monkeypatch, tmp_path):
    yield lambda **kw: Server(monkeypatch, tmp_path, **kw)
    LR.reset_for_tests()
    SR.reset_for_tests()


def words(n, own=1):
    return list(range(own * 100000, own * 100000 + n))


def test_short_prompts_a_rest_and_a_long_one_read_before_with_all_its_log_probabilities(server):
    """The crash, step by step."""
    srv = server()
    srv.asks(words(TEXT), logprobs_from=0)
    first, rows, free = srv.passes()
    assert (first, rows) == (TEXT, TEXT) and free >= price(TEXT)                  # read for the first time: priced right all along
    for own in (2, 3, 4):
        srv.rests()
        srv.asks(words(1000, own))
        first, rows, free = srv.passes()
        assert (first, rows) == (1000, 1000) and free >= price(1000)
    srv.rests()
    assert srv.w.z.lent_levels() == LEVELS and srv.w.free() < price(TEXT)
    srv.asks(words(TEXT), logprobs_from=0)
    first, rows, free = srv.passes()
    assert rows == TEXT and free >= price(TEXT), "it reads the whole text again, and the card has the room for that"
    assert first == TEXT and srv.fit.wider_launches == 0, "and it was foreseen: nothing had to be put right in front of the launch"
    assert srv.w.z.lent_levels() < LEVELS


def test_the_same_question_without_log_probabilities_costs_no_lent_row(server):
    srv = server()
    srv.asks(words(TEXT))
    srv.passes()
    srv.rests()
    srv.asks(words(TEXT))
    first, rows, _free = srv.passes()
    assert first == rows == 1 and srv.w.z.lent_levels() >= LEVELS - 1


PICTURE = object()
#: how a text that was read before is asked again -> the tokens of it the pass reads at the least
WAYS = {
    "log probabilities of every token": (dict(logprobs_from=0), TEXT),
    "log probabilities from the middle on": (dict(logprobs_from=1000), TEXT - 1000),
    "log probabilities of the answer only": (dict(logprobs_from=-1), 1),
    "tokens with embeddings of their own": (dict(embeds=PICTURE), TEXT),
    "another strength of the projection (:abl)": (dict(extra_key="abl"), TEXT),
}


@pytest.mark.parametrize("way", WAYS)
def test_every_way_a_known_text_is_asked_again_is_foreseen_as_it_is_read(server, way):
    how, least = WAYS[way]
    srv = server()
    srv.asks(words(TEXT))
    srv.passes()
    srv.rests()
    srv.asks(words(TEXT), **how)
    first, rows, free = srv.passes()
    assert rows == first == least, "the forecast is the admission's own figure"
    assert srv.fit.wider_launches == 0 and (rows < 1024 or free >= price(rows))


def test_the_text_leaves_the_cache_between_the_forecast_and_the_admission(server, caplog):
    """Whatever the reason, and also one nobody has thought of: a pass that carries more than was foreseen is booked anew in front of its launch, and the lent rows go back for what it carries."""
    srv = server()
    srv.asks(words(TEXT))
    srv.passes()
    srv.rests()
    srv.asks(words(TEXT))
    first, rows, free = srv.passes(between=srv.s.tree_cache.reset)
    assert first == 1 and rows == TEXT and free >= price(TEXT)
    assert srv.fit.wider_launches == 1 and "FORMHP-CHUNK-FIT LAUNCH the pass reads 4097 rows, " in caplog.text
    assert VL.held_mib(CHUNK) == price(TEXT)


@pytest.mark.parametrize("why", ["it is too short", "it has pictures", "it asks for log probabilities", "a stage fails"])
def test_a_prompt_the_pipeline_does_not_take_finds_the_room_of_an_ordinary_pass(server, why):
    """The pipeline over all cards is asked behind the booking (``pass_ready``) and changes nothing of it: a long prompt's pass is booked as the ordinary pass it is if nobody else reads it."""
    asked = []

    def pass_ready(reqs):
        asked.append((len(reqs), VL.held_mib(CHUNK), srv.w.free()))
        if why == "a stage fails":
            raise RuntimeError("stage 2 of the pipeline does not answer")

    srv = server(pass_ready=pass_ready)
    n = 2000 if why == "it is too short" else 40000
    srv.asks(words(n), **({"logprobs_from": 0} if "log" in why else {}))
    if why == "it has pictures":
        srv.s.waiting_queue[0].multimodal_inputs = types.SimpleNamespace()
    first, rows, free = srv.passes()
    assert (first, rows) == (n, min(n, WIDTH))
    (reqs, held, there), = asked
    assert reqs == 1 and held == price(rows) and (there >= held or srv.w.z.lent_levels() == 0)


def test_a_launch_as_foreseen_or_smaller_is_not_booked_again(server):
    srv = server()
    fit = srv.fit
    assert fit.book_launch(100) is False                                          # nothing was decided
    fit._booked_as, fit._pend = (None, WIDTH, int(price(WIDTH) * MIB), 1024, int(price(1024) * MIB)), WIDTH
    fit._book_pass(*fit._booked_as)
    assert fit.book_launch(1024) is False and fit.book_launch(0) is False and VL.held_mib(CHUNK) == price(1024)
    assert fit.book_launch(1025) is True and VL.held_mib(CHUNK) == price(1025) and fit.book_launch(1025) is False
    assert fit.book_launch(WIDTH + 500) is True and VL.held_mib(CHUNK) == price(WIDTH + 500)      # (more than the width asked for: priced at what it carries)
    fit._pend = None
    assert fit.book_launch(WIDTH + 900) is False                                  # (a pass without a decision has its own rule: FORMHP-SHORT-REST)


def test_a_prompt_under_way_is_asked_for_what_is_left_of_it(server):
    """Its first token is a limit for the admission alone: what it has read stands."""
    srv = server()
    req = srv.asks(words(20000), logprobs_from=0)
    srv.s.waiting_queue.clear()
    req.prefix_indices = torch.arange(16000)
    srv.s.chunked_req = req
    assert H.pass_shape_forecast(srv.s)[0] == 4000 and H._lend_pass_ask(srv.s)[1] == 4032


def test_the_limit():
    ask = lambda **k: CF.cache_limit(types.SimpleNamespace(**k), 100)
    assert ask() == ask(return_logprob=True, logprob_start_len=-1) == ask(return_logprob=False, logprob_start_len=0) == ask(return_logprob=True, logprob_start_len=100) == 100
    assert ask(return_logprob=True, logprob_start_len=0) == 0 and ask(return_logprob=True, logprob_start_len=40) == 40 and ask(positional_embed_overrides=object()) == 0
    assert ask(return_logprob=True, logprob_start_len=0, session=types.SimpleNamespace(streaming=True)) == 100
    seen = dict(origin_input_ids=list(range(100)), prefix_indices=list(range(64)), host_hit_length=0, num_matched_prefix_tokens=64)
    assert CF.uncached_rows(types.SimpleNamespace(**seen)) == 36 and CF.uncached_rows(types.SimpleNamespace(**seen, return_logprob=True, logprob_start_len=10)) == 90
