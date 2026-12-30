# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1222: the server ends -- every open request hears why, and nothing of it reaches the cache or the disk tier.

The HTTP side runs for real: the tokenizer manager's own abort path, its SIGQUIT handler, the coroutine a client's request waits in (stream and plain). The scheduler
side: the last words through the real message encoding, and the real decode result path with a request that would FINISH in the round the card gave up -- the one moment
a decode's rows and states go into the tree and from there to the disk tier.
* every open request (running, waiting, parked: whatever the HTTP process still holds) gets a 503 with the reason; then the diagnostics, then the kill;
* the reason is the failed rank's, also when its words arrive after the signal; a rank that says nothing: a general text; a second signal changes nothing;
* no loop, no open request, a broken manager, a crash dump folder: the end comes at once, as before;
* a finished request of a healthy round is cached and persisted; one of the round the card gave up is not;
* mutants: the kill at once (no client hears a word); without the round's look its rows go into the tree and to the disk tier.
"""
from __future__ import annotations

import asyncio
import json
import os
import pickle
import types
from http import HTTPStatus
from unittest import mock

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import fastapi  # noqa: E402
import pytest  # noqa: E402

from flliper.srt import formhp_graph_window as gw  # noqa: E402
from flliper.srt import formhp_l3d as l3d  # noqa: E402
from flliper.srt import formhp_named_end as ne  # noqa: E402
from flliper.srt import formhp_round_accept as ra  # noqa: E402
from flliper.srt.managers import io_struct  # noqa: E402
from flliper.srt.managers import tokenizer_manager as tmod  # noqa: E402
from flliper.srt.managers.io_struct import AbortReq, GenerateReqInput  # noqa: E402
from flliper.srt.managers.scheduler_components import batch_result_processor as brp  # noqa: E402
from flliper.srt.managers.tokenizer_manager import ReqState, SignalHandler, TokenizerManager  # noqa: E402
from flliper.srt.observability.req_time_stats import APIServerReqTimeStats  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

ABORT = 0x01_02_000000000038


class CardGaveUp(RuntimeError):
    pass


def _tm(crash_dump_folder=""):
    tm = TokenizerManager.__new__(TokenizerManager)
    tm.server_args = mock.MagicMock(weight_version="1", skip_tokenizer_init=False)
    tm.rid_to_state = {}
    tm.enable_metrics = tm.enable_trace = tm.enable_lora = tm.incremental_streaming_output = False
    tm.crash_dump_folder, tm._subprocess_watchdog = crash_dump_folder, None
    tm.request_logger = mock.MagicMock()
    tm.request_metrics_exporter_manager = mock.MagicMock(**{"exporter_enabled.return_value": False})
    return tm


def _open(tm, rid, stream):
    obj = mock.Mock(spec=GenerateReqInput, rid=rid, stream=stream, return_logprob=False, lora_path=None, log_metrics=False, background=False, sampling_params={})
    st = ReqState(out_list=[], finished=False, event=asyncio.Event(), obj=obj, time_stats=APIServerReqTimeStats())
    tm.rid_to_state[rid] = st
    return obj


async def _client(tm, obj, log):
    """What a request's handler awaits; -> what the client hears."""
    try:
        async for out in tm._wait_one_response(obj):
            log.append((obj.rid, "event", out["meta_info"]["finish_reason"]))
    except fastapi.HTTPException as e:
        log.append((obj.rid, "answer", {"status_code": e.status_code, "message": e.detail}))


async def _serve(monkeypatch, tm, before=None, after=None, signals=1, grace=0.25, words=0.08):
    """Four open requests; the signal; -> the order of what happened."""
    monkeypatch.setattr(ne, "GRACE_S", grace)
    monkeypatch.setattr(ne, "WORDS_S", words)
    log = []
    monkeypatch.setattr(TokenizerManager, "dump_requests_before_crash", lambda self: log.append(("-", "diagnostics", len(self.rid_to_state))))
    monkeypatch.setattr(tmod, "kill_process_tree", lambda pid: log.append(("-", "kill", None)))
    tasks = [asyncio.ensure_future(_client(tm, _open(tm, f"r{i}", stream=bool(i % 2)), log)) for i in range(4)]
    await asyncio.sleep(0.01)
    if before is not None:
        before(tm)
    for _ in range(signals):
        SignalHandler(tm).running_phase_sigquit_handler()
    if after is not None:
        await asyncio.sleep(words / 2)
        after(tm)
    t0 = asyncio.get_running_loop().time()
    while not any(w == "kill" for _r, w, _x in log) and asyncio.get_running_loop().time() - t0 < 3:
        await asyncio.sleep(0.01)
    for t in tasks:
        t.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    return log


def _words(exc=None, msgpack=False):
    """The failed rank's message as the HTTP process receives it: through the real encoding (pickle: this build's default; msgpack: the other one)."""
    sent = []
    sched = types.SimpleNamespace(ipc_channels=types.SimpleNamespace(send_to_tokenizer=types.SimpleNamespace(send_output=lambda o, r=None: sent.append(o))))
    assert ne.tell(sched, exc or CardGaveUp("deadline_done raised by participant 2\n at seq 56")) is True and len(sent) == 1
    return io_struct.msgpack_decode(io_struct.msgpack_encode(sent[0])) if msgpack else pickle.loads(pickle.dumps(sent[0], pickle.HIGHEST_PROTOCOL))


def _heard(log):
    return {r: (w, x) for r, w, x in log if r != "-"}


@pytest.mark.parametrize("msgpack", [False, True])
def test_every_open_request_hears_the_reason_and_then_the_server_ends(monkeypatch, msgpack):
    msg = _words(msgpack=msgpack)
    assert msg.abort_all is True
    log = asyncio.run(_serve(monkeypatch, _tm(), before=lambda tm: tm._handle_abort_req(msg)))
    heard = _heard(log)
    assert sorted(heard) == ["r0", "r1", "r2", "r3"]
    for rid, (what, x) in heard.items():
        assert what == ("event" if int(rid[1]) % 2 else "answer")          # a stream its error event, a plain request its error answer
        assert int(x["status_code"]) == 503 and "CardGaveUp: deadline_done raised by participant 2 at seq 56" in x["message"]
    assert isinstance(heard["r1"][1]["status_code"], HTTPStatus)            # what the stream's error event asks for (serving_chat)
    assert [w for _r, w, _x in log][-2:] == ["diagnostics", "kill"] and len(log) == 6


def test_a_stream_client_reads_the_reason_in_its_error_event():
    """The bytes a chat client's stream carries (serving_chat asks for an HTTPStatus: a bare number would end the stream like a normal one, without the reason)."""
    from flliper.srt.entrypoints.openai.protocol import ChatCompletionRequest
    from flliper.srt.entrypoints.openai.serving_chat import OpenAIServingChat

    async def go(msgpack):
        tm = _tm()
        front = types.SimpleNamespace(
            model_config=mock.Mock(is_multimodal=False, hf_config=mock.Mock(architectures=["LlamaForCausalLM"])), chat_template_name="llama-3",
            tokenizer=mock.Mock(chat_template=None, bos_token_id=1), create_abort_task=mock.Mock(), generate_request=lambda obj, raw=None: tm._wait_one_response(obj),
            server_args=mock.Mock(enable_cache_report=False, tool_call_parser=None, reasoning_parser=None, stream_response_default_include_usage=False))
        chat = OpenAIServingChat(front, types.SimpleNamespace(chat_template_name="llama-3", jinja_template_content_format=None, completion_template_name=None,
                                                              reasoning_config=None, force_reasoning=False))
        got, obj = [], _open(tm, "s", stream=True)

        async def client():
            async for line in chat._generate_chat_stream(obj, ChatCompletionRequest(model="x", messages=[{"role": "user", "content": "Hi?"}], stream=True), None):
                got.append(line)

        t = asyncio.ensure_future(client())
        await asyncio.sleep(0.01)
        tm._handle_abort_req(_words(msgpack=msgpack))
        await asyncio.wait_for(t, 5)
        return got

    for msgpack in (False, True):
        errors = [json.loads(x[len("data: "):])["error"] for x in asyncio.run(go(msgpack)) if '"error"' in x]
        assert len(errors) == 1 and int(errors[0]["code"]) == 503 and "CardGaveUp: deadline_done raised by participant 2 at seq 56" in errors[0]["message"], errors


def test_words_that_come_after_the_signal_are_still_the_reason(monkeypatch):
    msg = _words()
    log = asyncio.run(_serve(monkeypatch, _tm(), after=lambda tm: tm._handle_abort_req(msg)))
    assert len(_heard(log)) == 4 and all("CardGaveUp" in x["message"] for _w, x in _heard(log).values())


def test_a_rank_that_says_nothing_leaves_a_general_reason(monkeypatch):
    log = asyncio.run(_serve(monkeypatch, _tm()))
    assert len(_heard(log)) == 4 and all(int(x["status_code"]) == 503 and ne.GENERAL in x["message"] for _w, x in _heard(log).values())


def test_a_second_signal_does_not_cut_the_answers_off(monkeypatch):
    log = asyncio.run(_serve(monkeypatch, _tm(), signals=3))
    assert len(_heard(log)) == 4 and [w for _r, w, _x in log].count("kill") == 1 and log[-1][1] == "kill"


def test_without_an_open_request_the_end_comes_at_once(monkeypatch):
    calls = []

    async def go():
        ne.before_kill(_tm(), lambda: calls.append("kill"))
        assert calls == ["kill"]

    asyncio.run(go())
    ne.before_kill(_tm(), lambda: calls.append("no loop"))
    ne.before_kill(mock.Mock(), lambda: calls.append("a stand-in"))
    ne.before_kill(object(), lambda: calls.append("broken"))
    assert calls == ["kill", "no loop", "a stand-in", "broken"]


def test_a_crash_dump_lists_the_open_requests_as_before(monkeypatch):
    msg = _words()
    log = asyncio.run(_serve(monkeypatch, _tm(crash_dump_folder="/tmp/x"), grace=0.05, before=lambda tm: tm._handle_abort_req(msg)))
    assert log[0] == ("-", "diagnostics", 4) and log[1][1] == "kill"


def test_mutant_words_before_the_signal_and_the_kill_cuts_the_answers_off(monkeypatch):
    """The words come first: nothing is open any more when the signal is here -- but the answers are not written yet."""
    msg = _words()

    def before(tm):
        tm._handle_abort_req(msg)
        tm.__dict__.pop("_named_end_n")                       # the mutant: "none open" is taken for "nobody waits"

    assert _heard(asyncio.run(_serve(monkeypatch, _tm(), before=before))) == {}


def test_the_last_words_never_raise():
    assert ne.tell(None, CardGaveUp("x")) is False
    broken = types.SimpleNamespace(ipc_channels=types.SimpleNamespace(send_to_tokenizer=types.SimpleNamespace(send_output=mock.Mock(side_effect=OSError("gone")))))
    assert ne.tell(broken, None) is False


def test_mutant_the_kill_at_once_and_no_client_hears_a_word(monkeypatch):
    monkeypatch.setattr(ne, "before_kill", lambda tm, kill: kill())
    log = asyncio.run(_serve(monkeypatch, _tm()))
    assert _heard(log) == {}


def test_the_scheduler_names_its_reason_right_before_the_signal():
    src = open(os.path.join(os.path.dirname(tmod.__file__), "scheduler.py")).read()
    a, b = src.index("formhp_named_end.tell(scheduler, scheduler_exc)"), src.index("parent_process.send_signal(signal.SIGQUIT)\n        # Opt-in")
    assert 0 < b - a < 200


# ---- nothing of the failed round reaches the cache or the disk tier ---------------------------------------------------------------------------------
class Req:
    kv_spill_state = grammar = multimodal_inputs = session = None
    is_retracted = return_logprob = return_hidden_states = False
    spec_verify_ct = 0
    finished_reason = None
    mamba_lazy_is_insert = True

    def __init__(self, rid, ends):
        self.rid, self.ends, self.done, self.output_ids, self.time_stats = rid, ends, False, [], mock.MagicMock()

    def finished(self):
        return self.done

    def update_finish_state(self, n):
        self.done = self.ends


class Tree:
    def __init__(self):
        self.nodes = []


class Tier:
    """The disk tier's place behind the real module hooks (formhp_l3d.on_finished asks for the instance's own tree)."""

    def __init__(self, tree):
        self.tree, self.disk = tree, []

    def on_finished(self, tree, req, key):
        self.disk.append(req.rid)


@pytest.fixture
def side(monkeypatch):
    tree = Tree()
    tier = Tier(tree)
    monkeypatch.setattr(l3d, "_L3D", tier)
    from flliper.srt.managers.schedule_batch import ScheduleBatch  # noqa: F401
    from flliper.srt.speculative.spec_info import SpeculativeAlgorithm

    def release_kv_cache(req, tree_cache, is_insert=True):
        if is_insert:                                                       # cache_finished_req: the path into the tree, at its end the disk tier's hook
            tree_cache.nodes.append(req.rid)
            l3d.on_finished(tree_cache, req, "key")

    monkeypatch.setattr(brp, "release_kv_cache", release_kv_cache)
    monkeypatch.setattr(brp, "get_server_args", lambda: types.SimpleNamespace(enable_mamba_extra_buffer_lazy=lambda: False))

    class P(brp.SchedulerBatchResultProcessor):
        def _is_weightless_worker(self): return False
        def _is_form_a_worker(self): return False
        def _normalize_decode_outputs(self, **kw): return kw["next_token_ids"], None
        def _maybe_update_reasoning_tokens(self, *a, **k): return None
        def _mamba_prefix_cache_update(self, *a, **k): return None
        def _maybe_collect_routed_experts(self, *a, **k): return None
        def _maybe_collect_indexer_topk(self, *a, **k): return None

    streamed = []
    proc = P(is_generation=True, disaggregation_mode=brp.DisaggregationMode.NULL, enable_overlap=True, enable_overlap_mlx=False,
             server_args=types.SimpleNamespace(disaggregation_decode_enable_offload_kvcache=False, enable_metrics=False, enable_hisparse=False),
             model_config=types.SimpleNamespace(is_encoder_decoder=False), token_to_kv_pool_allocator=mock.MagicMock(), tree_cache=tree, hisparse_coordinator=None,
             req_to_token_pool=mock.MagicMock(), decode_offload_manager=None, metrics_collector=mock.MagicMock(),
             metrics_reporter=types.SimpleNamespace(num_generated_tokens=0, gen_tokens_total=0, forward_ct_decode=0, report_decode_stats=lambda *a, **k: None,
                                                    update_spec_metrics=lambda *a, **k: None),
             draft_worker=None, model_worker=types.SimpleNamespace(), logprob_result_processor=mock.MagicMock(),
             output_streamer=types.SimpleNamespace(stream_output=lambda reqs, *a, **k: streamed.append([(r.rid, list(r.output_ids)) for r in reqs])),
             abort_request=lambda *a, **k: None, kv_session_offload=None)

    g = gw.FormhpGraphRuntime.__new__(gw.FormhpGraphRuntime)
    g.state = gw.GraphState("cpu")
    g.stats = gw.GraphStats(4, 16, g.state, heat=True)
    g.rt = types.SimpleNamespace(exchange=types.SimpleNamespace(liveness=None), tier_map=types.SimpleNamespace(num_experts=16), _cursor=types.SimpleNamespace(round=7),
                                 collector=None, observe=None, swap_bytes_source=None, overflow_threshold=0)
    g.errors, g._door_late_seen = [], 0
    ra.install(g)

    def round_of(reqs, abort=0):
        """One decode round's result as the scheduler takes it over: the card's words are in the mirror when the wait is over."""
        def synchronize():
            g.state.d_state[gw.ST_ABORT] = abort
            g.stats.snapshot_async()

        batch = types.SimpleNamespace(reqs=reqs, return_logprob=False, spec_algorithm=SpeculativeAlgorithm.NONE, batch_size=lambda: len(reqs))
        proc.process_batch_result_decode(batch, types.SimpleNamespace(copy_done=types.SimpleNamespace(synchronize=synchronize), routed_experts_output=None,
                                         indexer_topk_output=None, logits_output=None, next_token_ids=[[5]] * len(reqs), can_run_cuda_graph=False, num_correct_drafts=0,
                                         speculative_num_draft_tokens=None, num_block_accept_tokens=None, num_cap_tokens=None))

    yield types.SimpleNamespace(round=round_of, tree=tree, tier=tier, streamed=streamed)
    ra.install(None)


def test_a_healthy_round_is_cached_and_persisted_the_one_the_card_gave_up_is_not(side):
    a, b = Req("a", ends=True), Req("b", ends=True)
    side.round([a, b.__class__("c", ends=False)])
    assert side.tree.nodes == ["a"] and side.tier.disk == ["a"] and len(side.streamed) == 1
    with pytest.raises(gw.FormhpGraphWindowAborted):
        side.round([b], abort=ABORT)
    assert side.tree.nodes == ["a"] and side.tier.disk == ["a"] and len(side.streamed) == 1 and b.output_ids == []


def test_mutant_without_the_look_its_rows_go_into_the_tree_and_to_the_disk_tier(side, monkeypatch):
    monkeypatch.setattr(ra, "accept", lambda result: None)
    b = Req("b", ends=True)
    side.round([b], abort=ABORT)
    assert side.tree.nodes == ["b"] and side.tier.disk == ["b"] and side.streamed == [[("b", [5])]]
