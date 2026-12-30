# SPDX-License-Identifier: Apache-2.0
"""A question with a video, to a server that lends its image encoder the memory for one request (``FLLIPER_FORMHP_VISION=lease``): HTTP 400 and a sentence that says it takes none.

That encoder knows still images alone. Qwen3.8's video was fetched, taken apart and sent all the way to it, and came back as "503", which a client sends again. Mistral's processor has no videos and let it fall, and the model
answered about something it had never seen; DeepSeek's template has a note for the place ("[Unsupported video]"). The question is refused before anything is fetched: on /v1/chat/completions and /v1/responses where the prompt is made, on /generate, which makes none, where the media are handed
to the processor. (/v1/messages has no videos.)

What runs is the server's, over HTTP, with the engine's stand-in of ``test_tool_calls_on_responses``; behind /generate the token manager's own way of a request up to the processor."""

from __future__ import annotations

import asyncio
import os
import pathlib
import types
from unittest import mock

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
from test_tool_calls_on_responses import MODELS, TEXT, server  # noqa: E402,F401  (a fixture)

from flliper.srt.managers.io_struct import GenerateReqInput  # noqa: E402
from flliper.srt.managers.tokenizer_manager import TokenizerManager  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

QWEN = (pathlib.Path(__file__).resolve().parents[1] / "anthropic" / "nf_formb_chat_template_1109.jinja").read_text(encoding="utf-8")
#: a template that has no word for a video, as Mistral's tokenizer: nothing of it is in the prompt
OTHERS = "{% for m in messages %}{% for c in m.content %}{% if c.type == 'text' %}{{ c.text }}{% elif c.type == 'image' %}<image>{% endif %}{% endfor %}{% endfor %}"
VIDEO, SOUND, IMAGE = ({"type": f"{k}_url", f"{k}_url": {"url": f"data:{m};base64,AAAA"}} for k, m in (("video", "video/mp4"), ("audio", "audio/wav"), ("image", "image/png")))
NO_VIDEOS = "This server takes text and images, but no videos. Single frames of a video can be sent as images."


@pytest.fixture
def ask(server, monkeypatch):  # noqa: F811
    """-> (HTTP status, the error's sentence, what the engine was asked)"""
    engine, http = server("qwen3_coder")
    engine.answer, engine.model_config.is_multimodal = MODELS["qwen3_coder"][4] + TEXT, True
    http.app.state.openai_serving_chat.template_manager.jinja_template_content_format = "openai"

    def go(route, stream, *parts, template=QWEN, vision="lease"):
        engine.tokenizer.chat_template = template
        monkeypatch.setenv("FLLIPER_FORMHP", "1" if vision else "0")
        monkeypatch.setenv("FLLIPER_FORMHP_VISION", vision or "")
        del engine.asked[:]
        turn = [{"role": "user", "content": [*parts, {"type": "input_text" if route == "/v1/responses" else "text", "text": "What is it?"}]}]
        r = http.post(route, json={"model": "m", "stream": stream, "input" if route == "/v1/responses" else "messages": turn})
        return r.status_code, r.json()["error"]["message"] if r.status_code != 200 else None, list(engine.asked)

    return go


WAYS = pytest.mark.parametrize("route, stream", [(r, s) for r in ("/v1/chat/completions", "/v1/responses") for s in (False, True)])


@WAYS
@pytest.mark.parametrize("template", [QWEN, OTHERS], ids=["qwen", "others"])
def test_a_video_is_refused_with_a_sentence(ask, route, stream, template):
    assert ask(route, stream, VIDEO, template=template) == (400, NO_VIDEOS, [])
    assert ask(route, stream, IMAGE, VIDEO, template=template) == (400, NO_VIDEOS, []), "an image beside it changes nothing"


@WAYS
def test_sound_is_refused_as_well(ask, route, stream):
    assert ask(route, stream, SOUND, template=OTHERS) == (400, "This server takes text and images, but no audio.", [])
    assert ask(route, stream, SOUND, VIDEO, template=OTHERS)[:2] == (400, "This server takes text and images, but no videos and no audio. Single frames of a video can be sent as images.")
    assert ask(route, stream, SOUND) == (400, "This server takes text and images, but no audio.", []), "Qwen3.8's own template has nothing to say to it any more"


@WAYS
def test_a_tokenizer_that_encodes_the_request_itself_is_not_asked(ask, route, stream, monkeypatch, caplog):
    """Mistral's (mistral_common): it has no word for a video and says so in its own terms. The client hears the server's sentence, and the log has a line and no traceback. MUTANTS (the refusal comes behind the template; the
    refusal is written with its traceback)."""
    from flliper.srt.entrypoints.openai import serving_chat

    def its_own(self, *a, **k):
        raise ValueError("'video' is not a valid ChunkTypes")

    seen = []
    real = serving_chat.OpenAIServingChat._process_messages
    monkeypatch.setattr(serving_chat.OpenAIServingChat, "_apply_default_chat_template_kwargs", lambda self, request: seen.append(1) or its_own(self))
    assert ask(route, stream, VIDEO) == (400, NO_VIDEOS, []) and not seen
    assert ask(route, stream, IMAGE)[1] == "'video' is not a valid ChunkTypes" and seen, "(the stand-in would have said it)"
    assert not [r for r in caplog.records if r.exc_info] and real is serving_chat.OpenAIServingChat._process_messages


@WAYS
def test_everything_else_goes_on(ask, route, stream):
    status, _, (asked,) = ask(route, stream, IMAGE)
    assert status == 200 and asked.image_data and not asked.video_data
    status, _, (asked,) = ask(route, stream)
    assert status == 200 and not asked.contains_mm_input()
    for vision in ("resident", None):                              # an encoder that stays on the card has the videos, too; and so has a server that is none of this kind
        status, _, (asked,) = ask(route, stream, VIDEO, vision=vision)
        assert status == 200 and asked.video_data


class Processor:
    """What the media are handed to. It notes that it was asked, and that is the end of the test's way."""

    async def process_mm_data_async(self, **kw):
        raise LookupError("asked")


def handed_over(monkeypatch, vision, **media):
    """The token manager's own way of a request of /generate -> None when the processor is asked, else the refusal"""
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_VISION", vision)
    tm = object.__new__(TokenizerManager)
    tm.server_args = mock.Mock(language_only=False, limit_mm_data_per_request=None)
    tm.model_config = types.SimpleNamespace(hf_config=types.SimpleNamespace(architectures=["M"]))
    tm.mm_processor, tm.d_mm_item_cache, tm.p_known_image_cache, tm.pdflip_tok_ahead, tm.mm_lane_refusal = Processor(), None, None, None, None
    tm.max_req_input_len = None
    obj = GenerateReqInput(input_ids=[1, 2, 3], sampling_params={"max_new_tokens": 1}, **media)
    obj.normalize_batch_and_arguments()
    try:
        asyncio.run(tm._tokenize_one_request(obj))
    except LookupError:
        return None
    except ValueError as e:
        return str(e)
    raise AssertionError("neither")


@pytest.mark.parametrize("video", ["data:video/mp4;base64,AAAA", ["data:video/mp4;base64,AAAA"], b"AAAA", [{"format": "processor_output", "feature": 1}]], ids=["a_text", "a_list", "bytes", "taken_apart"])
def test_generate_refuses_it_before_the_processor(monkeypatch, video):
    assert handed_over(monkeypatch, "lease", video_data=video) == NO_VIDEOS
    assert handed_over(monkeypatch, "lease", video_data=video, image_data=["data:image/png;base64,AAAA"]) == NO_VIDEOS
    assert handed_over(monkeypatch, "resident", video_data=video) is None


def test_generate_hands_over_what_the_encoder_knows_and_what_needs_none(monkeypatch):
    image = {"image_data": ["data:image/png;base64,AAAA"]}
    assert handed_over(monkeypatch, "lease", **image) is None
    assert handed_over(monkeypatch, "lease", video_data=[None], **image) is None, "nothing is in it"
    assert handed_over(monkeypatch, "lease", video_data=[{"format": "precomputed_embedding", "feature": 1}]) is None, "encoded already"
    assert handed_over(monkeypatch, "lease", audio_data=["data:audio/wav;base64,AAAA"]) == "This server takes text and images, but no audio."
