# SPDX-License-Identifier: Apache-2.0
"""The whitespace a chat template writes between the end of the thinking and the answer: ``</think>\\n\\n`` for Qwen.

WHY. A model writes there what its template always showed it: Qwen the blank line, with a probability of 1. An answer that is held to a format (a schema, a choice, a forced tool call) begins with the
format's first character, and a mask that begins there forbids the blank line. The model is then in a place it does not know and is unsure of the words behind it: valid JSON with a wrong name in it, 7 of
100 answers to one question, and the right name with 16 to 61 % where the blank line gives it 99.9 %.

SO this whitespace MAY stand there, once, beside the first character of the format. Nobody forces it. It belongs neither to the format -- the grammar never sees it (constrained/reasoner_grammar_backend) --
nor to the answer: the parser takes it off the content again (parser/reasoning_parser). Both go by the same rule, :meth:`AnswerGap.taken`: the tokens behind the end of the thinking, as far as they are the
template's. What may stand there is read from the template the server renders with. One that writes nothing there (DeepSeek-V4.1), or a conversation written by mistral_common, keeps the masks it had.

ORIGIN. To let it pass beside the grammar and to drop it from the content is the way of vLLM's pull request #66761 (open, Apache-2.0, https://github.com/vllm-project/vllm/pull/66761), which lets every model
write up to two newlines. That it depends on the model's template is xgrammar's (Apache-2.0): its tool tags carry it by model (``THINK_SUFFIX`` in builtin_structural_tag.py). SGLang begins with the format at once.

``FLLIPER_GRAMMAR_ANSWER_GAP`` (default 1); 0 = a format begins at once, as before."""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

# 1: the whitespace the chat template writes between the thinking and an answer may stand in front of a format; 0: a format begins at once behind the thinking
ENV = "FLLIPER_GRAMMAR_ANSWER_GAP"


def on() -> bool:
    return os.environ.get(ENV, "1").strip().lower() not in ("0", "false", "off", "no")


@dataclass(frozen=True)
class AnswerGap:
    """``pieces[i]`` is the text of token ``ids[i]``. Without tokens (:data:`NONE`) nothing may stand there."""

    ids: Tuple[int, ...] = ()
    pieces: Tuple[str, ...] = ()

    def __bool__(self) -> bool:
        return bool(self.ids)

    @property
    def text(self) -> str:
        return "".join(self.pieces)

    def taken(self, ids: Sequence[int]) -> int:
        """How many of the tokens ``ids`` behind the end of the thinking are the template's whitespace. The first token that is not ends it for good."""
        n = 0
        for theirs, ours in zip(ids, self.ids):
            if theirs != ours:
                break
            n += 1
        return n

    def meets_a_stop(self, sampling_params: Any) -> bool:
        """A stop of the request that this whitespace alone fulfils would end the answer in front of its first character."""
        get = lambda name: getattr(sampling_params, name, None) or ()  # noqa: E731
        return (
            any(s and s in self.text for s in get("stop_strs"))
            or any(i in get("stop_token_ids") for i in self.ids)
            or any(re.search(p, self.text) for p in get("stop_regex_strs"))
        )


NONE = AnswerGap()


# -- what the template writes ------------------------------------------------------------------------------------------

_QUESTION, _THOUGHT, _ANSWER = "Question", "Thought", "Answer"
#: (id of the tokenizer, end marker, template) -> (the tokenizer: as long as it is held its id is its own, what the template writes)
_READ: Dict[Tuple[int, str, Any], Tuple[Any, AnswerGap]] = {}


def template_text(tokenizer: Any, think_end: str, chat_template: Optional[str] = None) -> str:
    """What the template writes between ``think_end`` and the text of an answer. First it is asked for a finished turn with a thought and an answer, the text a model learns from; a template that leaves the
    thought out there is asked for the prompt with the thinking turned off, where some write the empty thought themselves. "" = nothing, or it does not say."""
    kw: Dict[str, Any] = {"tokenize": False}
    if chat_template:
        kw["chat_template"] = chat_template
    question = {"role": "user", "content": _QUESTION}
    turn = {"role": "assistant", "content": _ANSWER, "reasoning_content": _THOUGHT, "thinking": _THOUGHT}
    for messages, more, behind in (
        ([question, turn], {"add_generation_prompt": False}, _ANSWER),
        ([question], {"add_generation_prompt": True, "enable_thinking": False, "thinking": False}, ""),
    ):
        try:
            text = tokenizer.apply_chat_template(messages, **more, **kw)
        except Exception:  # noqa: BLE001 -- no template, or one that refuses such a conversation: the next question, or nothing
            continue
        if not isinstance(text, str) or think_end not in text:
            continue
        rest = text.rpartition(think_end)[2]
        gap = rest[: len(rest) - len(rest.lstrip())]
        if (rest[len(gap):].startswith(behind) if behind else rest == gap):
            return gap
    return ""


def read(tokenizer: Any, think_end: str, chat_template: Optional[str] = None) -> AnswerGap:
    """The template's whitespace behind ``think_end`` as the tokens a model writes for it there."""
    if tokenizer is None or getattr(tokenizer, "_chat_template_tokenizes", False):  # (mistral_common writes the conversation as tokens: [/THINK] and the answer, nothing between them)
        return NONE
    own = getattr(tokenizer, "chat_template", None)
    key = (id(tokenizer), think_end, chat_template or (own if isinstance(own, str) else None))
    if key not in _READ:
        gap = NONE
        text = template_text(tokenizer, think_end, chat_template)
        if text:
            try:
                ids = [int(i) for i in tokenizer.encode(think_end + text, add_special_tokens=False)]
                alone = [int(i) for i in tokenizer.encode(think_end, add_special_tokens=False)]
                pieces = [tokenizer.decode([i]) for i in ids[len(alone):]]
                if ids[: len(alone)] == alone and "".join(pieces) == text:
                    gap = AnswerGap(tuple(ids[len(alone):]), tuple(pieces))
                else:
                    logger.warning("ANSWER-GAP none: the template writes %r behind %r, but that is no run of tokens of its own (%s)", text, think_end, ids)
            except Exception as e:  # noqa: BLE001 -- a tokenizer that cannot do it: as before
                logger.warning("ANSWER-GAP none: the template writes %r behind %r, but the tokenizer does not encode it: %r", text, think_end, e)
        _READ[key] = (tokenizer, gap)
    return _READ[key][1]


def _taken_off(detector: Any) -> bool:
    """Does the parser take it off again? It does where the base class says when the thinking is over."""
    from flliper.srt.parser.reasoning_parser import BaseReasoningFormatDetector as Base

    return getattr(type(detector), "parse_streaming_increment", None) is Base.parse_streaming_increment


def of_parser(tokenizer: Any, detector: Any) -> AnswerGap:
    """For the routes: ``tokenizer`` carries the template they render with."""
    return read(tokenizer, detector.think_end_token) if on() and _taken_off(detector) else NONE


def of_server(server_args: Any, tokenizer: Any, detector: Any) -> AnswerGap:
    """For the scheduler, whose tokenizer does not know of a template the server was started with."""
    if not on() or not _taken_off(detector):
        return NONE
    template, at = None, getattr(server_args, "chat_template", None)
    if isinstance(at, str) and at.endswith(".jinja") and os.path.isfile(at):
        from flliper.srt.parser.jinja_template_utils import read_jinja_template

        template = read_jinja_template(at)
    else:
        own = getattr(tokenizer, "chat_template", None)
        if isinstance(own, dict) and own:
            template = own.get(getattr(server_args, "hf_chat_template_name", None) or next(iter(own)))
    return read(tokenizer, detector.think_end_token, template)


def wanted(request: Any) -> bool:
    """Is the answer to ``request`` held to a format from its first character on? A tool call that nobody forces leaves the text in front of it free, and what the model writes there stays as it is."""
    if getattr(request, "regex", None) is not None or getattr(request, "ebnf", None) is not None:
        return True
    if getattr(getattr(request, "response_format", None), "type", "text") != "text":
        return True
    return bool(getattr(request, "tools", None)) and getattr(request, "tool_choice", None) not in (None, "auto", "none")


# -- off the answer again ----------------------------------------------------------------------------------------------


class GapCut:
    """Takes it off the head of ONE answer, whole or chunk by chunk. Where the answer's tokens are known they decide, by the rule the grammar let them pass by; else its characters do."""

    def __init__(self, gap: AnswerGap):
        self.gap = gap
        self.at_head = False  # the thinking is over, and what the answer begins with is not decided
        self._over = False
        self._held = ""

    @classmethod
    def of(cls, request: Any, tokenizer: Any, detector: Any) -> Optional["GapCut"]:
        """For an answer to ``request``; None = there is nothing to take off: no format, or a template that writes nothing there."""
        gap = of_parser(tokenizer, detector) if request is not None and wanted(request) else NONE
        return cls(gap) if gap else None

    def begin(self) -> None:
        """The thinking ended with its marker: what comes now is the answer."""
        if not self._over:
            self._over = self.at_head = True

    def feed(self, text: str, ids: Optional[Sequence[int]] = None, final: bool = False) -> str:
        """The next characters of the answer, without the template's. ``ids``: the answer's tokens so far; ``final``: nothing comes behind this."""
        if not self.at_head:
            return text
        self._held += text
        want = self.gap.text
        if ids is not None:
            n = self.gap.taken(ids)
            if n == len(ids) < len(self.gap.ids) and not final:
                return ""  # so far it is the template's whitespace, and more of it may follow
            want = "".join(self.gap.pieces[:n])
        if not final and len(self._held) < len(want) and want.startswith(self._held):
            return ""  # its characters are still arriving
        self.at_head = False
        text, self._held = self._held, ""
        return text[len(want):] if text.startswith(want) else text

    def whole(self, answer: str, ids: Optional[Sequence[int]] = None) -> str:
        """A whole answer at once."""
        self.begin()
        return self.feed(answer, ids, final=True)

    def split(self, detector: Any, text: str) -> Any:
        """``detector.parse_streaming_increment(text)`` with the content cut: a stream whose tokens nobody knows."""
        inside = detector._in_reasoning
        ret = detector.parse_streaming_increment(text)
        if not detector._in_reasoning and (inside or detector.stripped_think_start):
            self.begin()
        ret.normal_text = self.feed(ret.normal_text)
        return ret

    def end(self, detector: Any) -> Any:
        """``detector.finish()`` of such a stream, with the characters still kept back here."""
        ret = detector.finish()
        ret.normal_text = self.feed(ret.normal_text, final=True)
        return ret
