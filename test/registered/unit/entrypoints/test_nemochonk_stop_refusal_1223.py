# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1223: what a client hears while the server goes down -- over the real HTTP routes, with the real serving classes and the tokenizer manager's real gate.

The device, 23.12. (the first stop in the middle of requests): a request that came during the drain got "400 BadRequestError: The server is shutting down". A client drops a 400
as its own mistake; 503 it sends again. handle_request had an arm for it, but every handler catches ValueError itself first.
* a new request during a stop: 503 on /v1/chat/completions, /v1/completions, /v1/messages (type overloaded_error), stream or not, and on /generate; a real mistake stays 400;
* an open stream of the agents' route (/v1/messages) that the drain ends: an ``error`` event of type overloaded_error, then the closing frames -- never a finished answer;
* mutant: the handlers' own arm as before answers 400.
"""
from __future__ import annotations

import asyncio
import json
import os
import types
from unittest import mock

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.test.test_utils import maybe_stub_sgl_kernel  # noqa: E402

maybe_stub_sgl_kernel()

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from flliper.srt.entrypoints import http_server as hs  # noqa: E402
from flliper.srt.entrypoints.anthropic.serving import AnthropicServing  # noqa: E402
from flliper.srt.entrypoints.openai import serving_base  # noqa: E402
from flliper.srt.entrypoints.openai.serving_chat import OpenAIServingChat  # noqa: E402
from flliper.srt.entrypoints.openai.serving_completions import OpenAIServingCompletion  # noqa: E402
from flliper.srt.managers import shutdown_gate as gate  # noqa: E402
from flliper.srt.managers import tokenizer_manager as tmod  # noqa: E402
from flliper.srt.managers.io_struct import GenerateReqInput  # noqa: E402
from flliper.srt.managers.tokenizer_manager import ReqState, TokenizerManager  # noqa: E402
from flliper.srt.observability.req_time_stats import APIServerReqTimeStats  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

DOWN = "is shutting down"


class Front(TokenizerManager):
    """The real manager's gate, wait and abort paths; no model, no scheduler."""

    def __init__(self, down, mistake=False):
        self.gracefully_exit, self.mistake, self.server_status, self.rid_to_state, self.sent = down, mistake, None, {}, []
        self.server_args = mock.MagicMock(weight_version="1", skip_tokenizer_init=False, shutdown_drain_timeout_s=0.2, tokenizer_worker_num=1, tool_call_parser=None, reasoning_parser=None,
                                          enable_cache_report=False, stream_response_default_include_usage=False)
        self.enable_metrics = self.enable_trace = self.enable_lora = self.incremental_streaming_output = False
        self.disaggregation_mode, self.crash_dump_folder, self._subprocess_watchdog = None, "", None
        self.request_logger = mock.MagicMock(log_requests=False)
        self.request_metrics_exporter_manager = mock.MagicMock(**{"exporter_enabled.return_value": False})
        self.model_config = mock.Mock(is_multimodal=False, hf_config=mock.Mock(architectures=["LlamaForCausalLM"]))
        self.tokenizer, self.chat_template_name = mock.Mock(chat_template=None, bos_token_id=1), "llama-3"
        self._dispatch_to_scheduler = lambda req: self.sent.append(type(req).__name__)

    async def generate_request(self, obj, request=None):
        if self.mistake:
            raise ValueError("Prompt cannot be empty")
        self._init_req_state(obj, request)                    # the gate; refuses once the drain has begun
        async for out in self._wait_one_response(obj):
            yield out

    def create_abort_task(self, obj):
        return None


def _obj(stream):
    return mock.Mock(spec=GenerateReqInput, rid="r-" + str(id(object())), stream=stream, is_single=True, received_time=0.0, external_trace_header=None, bootstrap_room=None, return_logprob=False,
                     lora_path=None, log_metrics=False, background=False, sampling_params={}, _formhp_front=None)


class Chat(OpenAIServingChat):
    """The real class; only the way from messages to token ids is cut off (it asks for a tokenizer)."""

    def _validate_request(self, request):
        return None

    def _convert_to_internal_request(self, request, raw_request=None):
        return _obj(bool(request.stream)), request


class Completion(OpenAIServingCompletion):
    def _validate_request(self, request):
        return None

    def _convert_to_internal_request(self, request, raw_request=None):
        return _obj(bool(request.stream)), request


@pytest.fixture
def client(monkeypatch):
    def make(down=True, mistake=False):
        tm = Front(down, mistake)
        tpl = types.SimpleNamespace(chat_template_name="llama-3", jinja_template_content_format=None, completion_template_name=None, reasoning_config=None, force_reasoning=False)
        chat = Chat(tm, tpl)
        for k, v in dict(openai_serving_chat=chat, openai_serving_completion=Completion(tm, tpl), anthropic_serving=AnthropicServing(chat)).items():
            monkeypatch.setattr(hs.app.state, k, v, raising=False)
        monkeypatch.setattr(hs, "_global_state", types.SimpleNamespace(tokenizer_manager=tm), raising=False)
        monkeypatch.setattr(serving_base, "guard_generate_stream", lambda r, **k: r)
        monkeypatch.setattr(hs, "guard_generate_stream", lambda r, **k: r)
        return TestClient(hs.app, raise_server_exceptions=False)

    return make


CHAT = {"model": "x", "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 4}
WAYS = [("/v1/chat/completions", CHAT), ("/v1/chat/completions", {**CHAT, "stream": True}), ("/v1/completions", {"model": "x", "prompt": "Hi"}), ("/v1/completions", {"model": "x", "prompt": "Hi", "stream": True})]


@pytest.mark.parametrize("path,body", WAYS)
def test_a_new_request_during_a_stop_is_503(client, path, body):
    r = client().post(path, json=body)
    assert r.status_code == 503 and DOWN in r.text and r.json()["error"]["code"] == 503


@pytest.mark.parametrize("path,body", WAYS)
def test_a_real_mistake_stays_400(client, path, body):
    r = client(down=False, mistake=True).post(path, json=body)
    assert r.status_code == 400 and "Prompt cannot be empty" in r.text


def _events(text):
    out = []
    for block in text.split("\n\n"):
        d = [x[5:].strip() for x in block.splitlines() if x.startswith("data:")]
        if d and d[0] != "[DONE]":
            out.append(json.loads(d[0]))
    return out


def test_the_agents_route_says_overloaded(client):
    r = client().post("/v1/messages", json=CHAT)
    assert r.status_code == 503 and r.json()["error"]["type"] == "overloaded_error" and DOWN in r.text
    ev = _events(client().post("/v1/messages", json={**CHAT, "stream": True}).text)
    err = [e for e in ev if e["type"] == "error"]
    assert len(err) == 1 and err[0]["error"]["type"] == "overloaded_error" and DOWN in err[0]["error"]["message"]
    ev = _events(client(down=False, mistake=True).post("/v1/messages", json={**CHAT, "stream": True}).text)
    assert [e["error"]["type"] for e in ev if e["type"] == "error"] == ["invalid_request_error"]


def test_the_native_route_says_so_too(client):
    r = client().post("/generate", json={"text": "Hi", "sampling_params": {}, "stream": True})
    (e,) = [x["error"] for x in _events(r.text) if "error" in x]
    assert e["code"] == 503 and e["retryable"] is True and DOWN in e["message"]
    (e,) = [x["error"] for x in _events(client(down=False, mistake=True).post("/generate", json={"text": "Hi", "sampling_params": {}, "stream": True}).text) if "error" in x]
    assert e["code"] == 400 and e["retryable"] is False


def test_an_open_stream_of_the_agents_route_ends_with_an_error_event(monkeypatch):
    """The drain's budget is over while an agent reads its answer: an error event it sends again on, the block closed, and no stop reason of a finished answer before it."""
    monkeypatch.setattr(gate, "DRAIN_POLL_INTERVAL_S", 0.01)
    monkeypatch.setattr(gate, "END_OPEN_GRACE_S", 0.1)
    monkeypatch.setattr(tmod, "kill_process_tree", lambda *a, **k: None)
    monkeypatch.setattr(tmod, "collect_scheduler_processes", lambda *a, **k: [])
    from flliper.srt.entrypoints.anthropic.protocol import AnthropicMessagesRequest
    from flliper.srt.entrypoints.openai.protocol import ChatCompletionRequest

    async def go():
        tm = Front(False)
        chat = Chat(tm, types.SimpleNamespace(chat_template_name="llama-3", jinja_template_content_format=None, completion_template_name=None, reasoning_config=None, force_reasoning=False))
        s, obj, got = AnthropicServing(chat), _obj(True), []

        async def agent():
            async for f in s._generate_anthropic_stream(obj, ChatCompletionRequest(**CHAT, stream=True), AnthropicMessagesRequest(**CHAT, stream=True), None):
                got.append(f)

        t = asyncio.ensure_future(agent())
        await asyncio.sleep(0.05)
        st = tm.rid_to_state[obj.rid]
        st.out_list.append({"text": "half an ans", "output_ids": [1, 2], "meta_info": {"id": obj.rid, "finish_reason": None, "prompt_tokens": 3, "completion_tokens": 2, "cached_tokens": 0}})
        st.event.set()
        await asyncio.sleep(0.05)
        tm.gracefully_exit = True
        with pytest.raises(SystemExit):
            await asyncio.wait_for(tm.sigterm_watchdog(), 8)
        await asyncio.wait_for(t, 5)
        return _events("".join(got)), tm.sent

    ev, sent = asyncio.run(go())
    kinds = [e["type"] for e in ev]
    assert "half an ans" in json.dumps(ev) and kinds[-2:] == ["error", "message_stop"] and "message_delta" not in kinds      # message_delta carries the stop reason of a finished answer
    assert ev[-2]["error"]["type"] == "overloaded_error" and "Send it again" in ev[-2]["error"]["message"]
    assert kinds.count("content_block_start") == kinds.count("content_block_stop") and sent == ["AbortReq", "ShutdownReq"]


def test_mutant_the_handlers_own_arm_answers_400(client, monkeypatch):
    monkeypatch.setattr(serving_base.OpenAIServingBase, "value_error_response", lambda self, e: self.create_error_response(str(e)))
    assert client().post(*[WAYS[0][0]], json=WAYS[0][1]).status_code == 400
    assert APIServerReqTimeStats and ReqState                                    # (kept imported: the manager builds both)
