import inspect
import logging
from typing import Any, Dict, List, Optional, Sequence, Tuple, Type

from flliper.srt.entrypoints.openai.protocol import ChatCompletionRequest
from flliper.srt.function_call.hunyuan_detector import resolve_hunyuan_tokens
from flliper.srt.parser.answer_gap import GapCut
from flliper.srt.parser.harmony_parser import HarmonyParser

logger = logging.getLogger(__name__)


class StreamingParseResult:
    """Result of streaming incremental parsing."""

    def __init__(
        self,
        normal_text: Optional[str] = None,
        reasoning_text: Optional[str] = None,
    ):
        self.normal_text = normal_text or ""
        self.reasoning_text = reasoning_text or ""


class BaseReasoningFormatDetector:
    """Base class providing two sets of interfaces: one-time and streaming incremental."""

    #: nemochonk-1219 (f1): True when the MODEL writes ``think_start_token`` itself and may answer without it (Mistral:
    #: "[THINK] .. [/THINK] answer", the think block is optional -- mistral_common's own grammar reads ``think? json``).
    #: False = the think block is open from the first output token on (the template prefills the start token: Qwen).
    #: Read by the scheduler (reasoning counter) and by the reasoner grammar (where the grammar begins).
    think_opened_by_model = False

    def __init__(
        self,
        think_start_token: str,
        think_end_token: str,
        think_excluded_tokens: Optional[List[str]] = None,
        force_reasoning: bool = False,
        stream_reasoning: bool = True,
        tool_start_token: Optional[str] = None,
        continue_final_message: bool = False,
        previous_content: str = "",
        thinks_internally: bool = False,
        reasoning_default: str = "always",
    ):
        self.think_start_token = think_start_token
        self.think_end_token = think_end_token
        self.think_excluded_tokens = think_excluded_tokens
        self.tool_start_token = tool_start_token
        self.force_reasoning = force_reasoning
        self._in_reasoning = force_reasoning
        self.stream_reasoning = stream_reasoning
        self.thinks_internally = thinks_internally
        self.reasoning_default = reasoning_default

        self._buffer = ""
        self.stripped_think_start = False
        self.think_start_self_label = ""

        self.continue_final_message = continue_final_message
        if self.continue_final_message:
            self.previous_content = previous_content
            self.previous_count = len(previous_content)
        else:
            self.previous_content = ""
            self.previous_count = 0

        if self.think_start_token in self.previous_content:
            self._in_reasoning = True
        if self.think_end_token in self.previous_content:
            self._in_reasoning = False

    def detect_and_parse(self, text: str) -> StreamingParseResult:
        """
        One-time parsing: Detects and parses reasoning sections in the provided text.
        Returns both reasoning content and normal text separately.
        """
        in_reasoning = self._in_reasoning or self.think_start_token in text

        if not in_reasoning:
            return StreamingParseResult(normal_text=text)

        # The text is considered to be in a reasoning block.
        think_start_text = self.think_start_token + self.think_start_self_label
        processed_text = text
        while processed_text.startswith(think_start_text):
            processed_text = processed_text[len(think_start_text) :]

        if (
            self.think_end_token not in processed_text
            and self.think_end_token not in self.previous_content
        ):
            # Check for tool_start_token interruption
            if (
                in_reasoning
                and self.tool_start_token is not None
                and self.tool_start_token in processed_text
            ):
                # Find the first occurrence of tool_start_token and split there
                tool_idx = processed_text.find(self.tool_start_token)
                reasoning_text = processed_text[:tool_idx]
                # Preserve tool_start_token in normal text
                normal_text = processed_text[tool_idx:]
                return StreamingParseResult(
                    normal_text=normal_text, reasoning_text=reasoning_text
                )
            # Assume reasoning was truncated before end token
            return StreamingParseResult(reasoning_text=processed_text)

        # Extract reasoning content
        if self.think_end_token in processed_text:
            splits = processed_text.split(self.think_end_token, maxsplit=1)
            reasoning_text = splits[0]
            normal_text = splits[1]

            return StreamingParseResult(
                normal_text=normal_text, reasoning_text=reasoning_text
            )
        else:
            # think_end_token is in self.previous_content for continue_final_message=True case
            return StreamingParseResult(normal_text=processed_text)

    def parse_streaming_increment(self, new_text: str) -> StreamingParseResult:
        """
        Streaming incremental parsing for reasoning content.
        Handles partial reasoning tags and content.

        If stream_reasoning is False:
            Accumulates reasoning content until the end tag is found
        If stream_reasoning is True:
            Streams reasoning content as it arrives
        """
        self._buffer += new_text
        current_text = self._buffer

        think_start_text = self.think_start_token + self.think_start_self_label

        # If the current text is a prefix of the think token, keep buffering
        tokens_to_check = [think_start_text, self.think_end_token]
        if self.tool_start_token:
            tokens_to_check.append(self.tool_start_token)
        if any(
            token.startswith(current_text) and token != current_text
            for token in tokens_to_check
        ):
            return StreamingParseResult()

        # Strip `<think>` token if present
        if not self.stripped_think_start and think_start_text in current_text:
            current_text = current_text.replace(think_start_text, "", 1)
            self.stripped_think_start = True
            self._in_reasoning = True

        # Handle end of reasoning block
        if self._in_reasoning and self.think_end_token in current_text:
            end_idx = current_text.find(self.think_end_token)

            reasoning_text = current_text[:end_idx]

            self._buffer = ""
            self._in_reasoning = False
            normal_text = current_text[end_idx + len(self.think_end_token) :]

            return StreamingParseResult(
                normal_text=normal_text, reasoning_text=reasoning_text
            )

        # Continue with reasoning content
        if self._in_reasoning:
            # Check for tool_start_token interruption
            if self.tool_start_token and self.tool_start_token in current_text:
                tool_idx = current_text.find(self.tool_start_token)
                reasoning_text = current_text[:tool_idx]
                # Preserve tool_start_token in normal text
                normal_text = current_text[tool_idx:]
                self._buffer = ""
                self._in_reasoning = False
                return StreamingParseResult(
                    normal_text=normal_text, reasoning_text=reasoning_text
                )
            if self.stream_reasoning:
                # Stream the content immediately
                self._buffer = ""
                return StreamingParseResult(reasoning_text=current_text)
            else:
                return StreamingParseResult()

        # If we're not in a reasoning block return as normal text
        if not self._in_reasoning:
            self._buffer = ""
            return StreamingParseResult(normal_text=current_text)

        return StreamingParseResult()

    def _strip_leading_think_start(self, text: str) -> str:
        think_start_text = self.think_start_token + self.think_start_self_label
        if text.startswith(think_start_text):
            return text[len(think_start_text) :]
        return text

    def finish(self) -> StreamingParseResult:
        """Flush reasoning buffered under stream_reasoning=False when the stream ends
        before the end token (e.g. max_tokens cut it short), instead of dropping it.

        Port of upstream #32225 without the #30533 force_nonempty_content
        streaming accumulator (this tree applies force_nonempty_content only in
        the non-streaming detect_and_parse of the detectors that take it). With
        stream_reasoning=True the reasoning was already emitted chunk by chunk,
        so only an incomplete end-tag fragment can remain and it is dropped.
        """
        if not self._in_reasoning:
            return StreamingParseResult()

        # stream_reasoning=False never clears _buffer, so the opening think token
        # (stripped only from the base class's local view) survives here.
        buffer = self._strip_leading_think_start(self._buffer)
        self._buffer = ""

        if not self.stream_reasoning and buffer:
            return StreamingParseResult(reasoning_text=buffer)

        return StreamingParseResult()


class DeepSeekR1Detector(BaseReasoningFormatDetector):
    """
    Detector for DeepSeek-R1 model.
    Assumes reasoning format:
      (<think>)*(.*)</think>
    Returns all the text before the </think> tag as `reasoning_text`
    and the rest of the text as `normal_text`.

    Supported models:
      - DeepSeek-R1: Always generates thinking content without <think> start tag
      - DeepSeek-R1-0528: Generates thinking content with <think> start tag

    Format patterns:
      - DeepSeek-R1: "I need to think about this...</think>The answer is 42."
      - DeepSeek-R1-0528: "<think>I need to think about this...</think>The answer is 42."

    Args:
        stream_reasoning (bool): If False, accumulates reasoning content until the end tag.
            If True, streams reasoning content as it arrives.
    """

    def __init__(
        self,
        stream_reasoning: bool = True,
        force_reasoning: bool = True,
        continue_final_message: bool = False,
        previous_content: str = "",
    ):
        # DeepSeek-R1 is assumed to be reasoning until `</think>` token
        super().__init__(
            "<think>",
            "</think>",
            force_reasoning=True,
            stream_reasoning=stream_reasoning,
            continue_final_message=continue_final_message,
            previous_content=previous_content,
        )
        # https://github.com/sgl-project/sglang/pull/3202#discussion_r1950153599


class Qwen3Detector(BaseReasoningFormatDetector):
    """
    Detector for Qwen3 models (e.g., Qwen/Qwen3-235B-A22B).
    Assumes reasoning format:
      (<think>)*(.*)</think>

    Qwen3 models released before 07/2025 supports switching between thinking mode and normal
    mode using `enable_thinking` parameter in the request parameter.
      - enable_thinking=True: "<think>reasoning content</think>The answer is 42."
      - enable_thinking=False: "The answer is 42." (no thinking tokens)

    Args:
        stream_reasoning (bool): If False, accumulates reasoning content until the end tag.
            If True, streams reasoning content as it arrives.
    """

    def __init__(
        self,
        stream_reasoning: bool = True,
        force_reasoning: bool = False,
        continue_final_message: bool = False,
        previous_content: str = "",
    ):
        think_excluded_tokens = [
            "<tool_call>",
            "</tool_call>",
            "<|im_end|>",
            "<|endoftext|>",
        ]
        super().__init__(
            "<think>",
            "</think>",
            think_excluded_tokens=think_excluded_tokens,
            force_reasoning=force_reasoning,
            stream_reasoning=stream_reasoning,
            # Qwen3.5 sometimes opens ``<tool_call>`` without closing
            # ``</think>``; treat it as an implicit reasoning close.
            tool_start_token="<tool_call>",
            continue_final_message=continue_final_message,
            previous_content=previous_content,
            thinks_internally=True,
            reasoning_default="enable_thinking",
        )


class KimiDetector(BaseReasoningFormatDetector):
    """
    Detector for Kimi Thinking model.
    Assumes reasoning format:
      ◁think▷*(.*)◁/think▷
    Returns all the text before the ◁/think▷ tag as `reasoning_text`
    and the rest of the text as `normal_text`.
    """

    def __init__(
        self,
        stream_reasoning: bool = True,
        force_reasoning: bool = False,
        continue_final_message: bool = False,
        previous_content: str = "",
    ):
        super().__init__(
            "◁think▷",
            "◁/think▷",
            force_reasoning=False,
            stream_reasoning=stream_reasoning,
            continue_final_message=continue_final_message,
            previous_content=previous_content,
        )


class KimiK2Detector(BaseReasoningFormatDetector):
    """
    Detector for Kimi K2 models.
    Assumes reasoning format:
      (<think>)*(.*)</think>

    Kimi K2 can switch from reasoning to tool-call section with
    `<|tool_calls_section_begin|>` before emitting `</think>`.
    """

    def __init__(
        self,
        stream_reasoning: bool = True,
        force_reasoning: bool = False,
        continue_final_message: bool = False,
        previous_content: str = "",
    ):
        think_excluded_tokens = [
            "<think>",
            "<|tool_calls_section_begin|>",
            "<|tool_call_begin|>",
            "<|tool_call_argument_begin|>",
            "<|tool_call_section_end|>",
            "<|tool_call_end|>",
            "[EOS]",
            "<|im_end|>",
            "<|end_header_id|>",
            "[EOT]",
        ]
        super().__init__(
            "<think>",
            "</think>",
            think_excluded_tokens=think_excluded_tokens,
            force_reasoning=force_reasoning,
            stream_reasoning=stream_reasoning,
            tool_start_token="<|tool_calls_section_begin|>",
            continue_final_message=continue_final_message,
            previous_content=previous_content,
            reasoning_default="thinking",
        )


class Glm45Detector(BaseReasoningFormatDetector):
    """
    Detector for GLM-4.5 models.
    Assumes reasoning format:
      (<think>)*(.*)</think>

    GLM-4.5 uses `<tool_call>` as the tool start token to switch from reasoning mode to normal mode.

    Args:
        stream_reasoning (bool): If False, accumulates reasoning content until the end tag.
            If True, streams reasoning content as it arrives.
    """

    def __init__(self, stream_reasoning: bool = True, force_reasoning: bool = False):
        think_excluded_tokens = [
            "<tool_call>",
            "</tool_call>",
            "<eop>",
            "<|user|>",
            "<|endoftext|>",
        ]
        super().__init__(
            "<think>",
            "</think>",
            think_excluded_tokens=think_excluded_tokens,
            force_reasoning=force_reasoning,
            stream_reasoning=stream_reasoning,
            tool_start_token="<tool_call>",
            thinks_internally=True,
            reasoning_default="enable_thinking",
        )


class GptOssDetector(BaseReasoningFormatDetector):
    """
    Detector for T4-style reasoning format (GPT-OSS), using the HarmonyParser.
    """

    def __init__(
        self,
        stream_reasoning: bool = True,
        force_reasoning: bool = True,
        continue_final_message: bool = False,
        previous_content: str = "",
    ):
        super().__init__(
            "<|channel|>analysis<|message|>",
            "<|end|>",
            force_reasoning=force_reasoning,
            stream_reasoning=stream_reasoning,
            continue_final_message=continue_final_message,
            previous_content=previous_content,
        )
        self.parser = HarmonyParser()

    def detect_and_parse(self, text: str) -> StreamingParseResult:
        events = self.parser.parse(text)
        # Flush the buffer for one-shot parsing
        events += self.parser.parse("")

        reasoning_text = "".join(
            [e.content for e in events if e.event_type == "reasoning"]
        )
        normal_parts = []
        for e in events:
            if e.event_type == "normal":
                normal_parts.append(e.content)
            elif e.event_type == "tool_call":
                # Use raw_text to preserve structural markers for function call detector
                normal_parts.append(e.raw_text if e.raw_text else e.content)
        normal_text = "".join(normal_parts)
        # Tool call events preserve raw text with structural markers

        return StreamingParseResult(
            normal_text=normal_text,
            reasoning_text=reasoning_text,
        )

    def parse_streaming_increment(self, new_text: str) -> StreamingParseResult:
        events = self.parser.parse(new_text)

        reasoning_text = "".join(
            [e.content for e in events if e.event_type == "reasoning"]
        )
        normal_parts = []
        for e in events:
            if e.event_type == "normal":
                normal_parts.append(e.content)
            elif e.event_type == "tool_call":
                # Use raw_text to preserve structural markers for function call detector
                normal_parts.append(e.raw_text if e.raw_text else e.content)
        normal_text = "".join(normal_parts)

        return StreamingParseResult(
            normal_text=normal_text,
            reasoning_text=reasoning_text,
        )


class MiniMaxAppendThinkDetector(BaseReasoningFormatDetector):
    """
    Append `<think>` token to the beginning of the text.
    """

    def __init__(
        self,
        stream_reasoning: bool = True,
        force_reasoning: bool = False,
        continue_final_message: bool = False,
        previous_content: str = "",
    ):
        # scheduler.py need `reasoning_parser.detector.think_end_token`
        super().__init__(
            "<think>",
            "</think>",
            force_reasoning=force_reasoning,
            stream_reasoning=stream_reasoning,
            continue_final_message=continue_final_message,
            previous_content=previous_content,
        )
        self.is_first_chunk = False

    def parse_streaming_increment(self, new_text: str) -> StreamingParseResult:
        if not self.is_first_chunk:
            self.is_first_chunk = True
            new_text = self.think_start_token + new_text
        return StreamingParseResult(normal_text=new_text)

    def detect_and_parse(self, text: str) -> StreamingParseResult:
        return StreamingParseResult(normal_text=self.think_start_token + text)


class Nemotron3Detector(BaseReasoningFormatDetector):
    """
    Detector for Nemotron3 model.
    Uses the same reasoning format as DeepSeek-R1: (<think>)*(.*)</think>

    """

    def __init__(
        self,
        stream_reasoning: bool = True,
        force_reasoning: bool = False,
        continue_final_message: bool = False,
        previous_content: str = "",
        force_nonempty_content: bool = False,
    ):
        super().__init__(
            "<think>",
            "</think>",
            force_reasoning=force_reasoning,
            stream_reasoning=stream_reasoning,
            continue_final_message=continue_final_message,
            previous_content=previous_content,
            reasoning_default="enable_thinking",
        )
        self._force_nonempty_content = force_nonempty_content

    def detect_and_parse(self, text: str) -> StreamingParseResult:
        ret = super().detect_and_parse(text)
        if self._force_nonempty_content and not ret.normal_text:
            ret.normal_text, ret.reasoning_text = ret.reasoning_text, ret.normal_text
        return ret


class MiniMaxM3Detector(BaseReasoningFormatDetector):
    """MiniMax-M3 detector. Format: (<mm:think>)*(.*)</mm:think>.

    In multi-turn chats M3 prefixes earlier non-thinking turns with a bare
    ``</mm:think>``, so a non-thinking reply may open with one stray closer; drop it unless thinking.
    """

    def __init__(
        self,
        stream_reasoning: bool = True,
        force_reasoning: bool = False,
        continue_final_message: bool = False,
        previous_content: str = "",
        force_nonempty_content: bool = False,
    ):
        super().__init__(
            "<mm:think>",
            "</mm:think>",
            force_reasoning=force_reasoning,
            stream_reasoning=stream_reasoning,
            continue_final_message=continue_final_message,
            previous_content=previous_content,
        )
        self._lead_buffer = ""
        self._checked_leading_close = False
        self._force_nonempty_content = force_nonempty_content

    def detect_and_parse(self, text: str) -> StreamingParseResult:
        if not self._in_reasoning and text.lstrip().startswith(self.think_end_token):
            text = text.lstrip()[len(self.think_end_token) :]
        ret = super().detect_and_parse(text)
        if self._force_nonempty_content and not ret.normal_text:
            ret.normal_text, ret.reasoning_text = ret.reasoning_text, ret.normal_text
        return ret

    def parse_streaming_increment(self, new_text: str) -> StreamingParseResult:
        # ``</mm:think>`` is a single token, so a stray leading closer arrives whole.
        if not self._checked_leading_close and not self._in_reasoning:
            self._lead_buffer += new_text
            stripped = self._lead_buffer.lstrip()
            if not stripped:
                return StreamingParseResult()
            self._checked_leading_close = True
            if stripped.startswith(self.think_end_token):
                new_text = stripped[len(self.think_end_token) :]
            else:
                new_text = self._lead_buffer
            self._lead_buffer = ""
            if not new_text:
                return StreamingParseResult()
        return super().parse_streaming_increment(new_text)


class MistralDetector(BaseReasoningFormatDetector):
    """
    Detector for Mistral models with reasoning (e.g., Mistral-Small-4-119B-2603).
    Assumes reasoning format:
      [THINK]reasoning content[/THINK]answer

    Reasoning is optional — it only appears when reasoning_effort="high" is set.
    When reasoning_effort="none", the model outputs directly without thinking tokens.
    """

    think_opened_by_model = True

    def __init__(
        self,
        stream_reasoning: bool = True,
        force_reasoning: bool = False,
        continue_final_message: bool = False,
        previous_content: str = "",
    ):
        super().__init__(
            "[THINK]",
            "[/THINK]",
            force_reasoning=force_reasoning,
            stream_reasoning=stream_reasoning,
            continue_final_message=continue_final_message,
            previous_content=previous_content,
            reasoning_default="mistral",
        )


class HunyuanDetector(BaseReasoningFormatDetector):
    """
    Detector for Hunyuan models (e.g., tencent/Hunyuan-A13B-Instruct).

    Like Glm45Detector but uses ``<tool_calls>`` (plural) as the tool start token.
    """

    def __init__(
        self,
        stream_reasoning: bool = True,
        force_reasoning: bool = False,
        continue_final_message: bool = False,
        previous_content: str = "",
        tokenizer=None,
    ):
        t = resolve_hunyuan_tokens(tokenizer)
        think_open = t["think"]
        think_close = (
            "</" + think_open[1:] if think_open.startswith("<") else think_open
        )
        super().__init__(
            think_open,
            think_close,
            force_reasoning=force_reasoning,
            stream_reasoning=stream_reasoning,
            tool_start_token=t["tool_calls"],
            continue_final_message=continue_final_message,
            previous_content=previous_content,
        )


class Gemma4Detector(BaseReasoningFormatDetector):
    """Gemma4 reasoning detector."""

    def __init__(
        self,
        stream_reasoning: bool = True,
        force_reasoning: bool = False,
        continue_final_message: bool = False,
        previous_content: str = "",
    ):
        super().__init__(
            "<|channel>",
            "<channel|>",
            force_reasoning=force_reasoning,
            stream_reasoning=stream_reasoning,
            continue_final_message=continue_final_message,
            previous_content=previous_content,
            reasoning_default="explicit_enable_thinking",
        )
        self.think_start_self_label = "thought\n"


class _DeepSeekV3Detector(Qwen3Detector):
    """DeepSeek-V3 reuses Qwen3 tokens but requires explicit thinking=True to enable."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.reasoning_default = "explicit_thinking"


class DeepSeekV41Detector(Qwen3Detector):
    """DeepSeek-V4.1: the prompt ends with ``<think>`` unless the request turns thinking off. When it
    does is the chat template's rule (:func:`deepseek_v41_thinks`)."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.reasoning_default = "deepseek-v41"


def deepseek_v41_thinks(kwargs: Optional[dict], reasoning_effort: Any = None) -> bool:
    """The first lines of DeepSeek-V4.1's chat template: ``thinking_mode``, else ``thinking``, else
    ``enable_thinking``, else every effort but "none"."""
    kw = kwargs or {}
    if kw.get("thinking_mode") is not None:
        return kw["thinking_mode"] == "thinking"
    for name in ("thinking", "enable_thinking"):
        if kw.get(name) is not None:
            return bool(kw[name])
    return kw.get("reasoning_effort", reasoning_effort) != "none"


class _MimoDetector(Qwen3Detector):
    """MIMO reuses Qwen3 tokens but requires explicit enable_thinking=True to enable."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.reasoning_default = "explicit_enable_thinking"


class _PoolsideV1Detector(Qwen3Detector):
    """Poolside v1 (Laguna-XS.2) reuses Qwen3 <think> tokens but the HF chat template
    defaults `enable_thinking=False`; reasoning is opt-in via `enable_thinking=True`."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.reasoning_default = "explicit_enable_thinking"


class Apertus2509Detector(BaseReasoningFormatDetector):
    """
    Detector for Apertus 2509 models

    Reasoning blocks are delimited by:
        <|inner_prefix|> ... <|inner_suffix|>
    """

    def __init__(
        self,
        stream_reasoning: bool = True,
        force_reasoning: bool = False,
        continue_final_message: bool = False,
        previous_content: str = "",
        force_nonempty_content: bool = False,
    ):
        super().__init__(
            "<|inner_prefix|>",
            "<|inner_suffix|>",
            force_reasoning=False,
            stream_reasoning=stream_reasoning,
            continue_final_message=continue_final_message,
            previous_content=previous_content,
        )
        self._force_reasoning = force_reasoning
        self._force_nonempty_content = force_nonempty_content
        self._tool_start_token = "<|tools_prefix|>["
        self._tool_end_token = "<|tools_suffix|>"
        self._reasoning_acc: str = ""
        self._in_inner_tool: bool = False

    @staticmethod
    def _ends_with_partial_token(buffer: str, token: str) -> int:
        for i in range(1, min(len(buffer) + 1, len(token))):
            if token.startswith(buffer[-i:]):
                return i
        return 0

    def detect_and_parse(self, text: str) -> StreamingParseResult:
        blocks = self.detect_and_parse_block_sequence(text)
        reasoning_parts = [t for k, t in blocks if k == "reasoning"]
        text_parts = [t for k, t in blocks if k == "text"]
        ret = StreamingParseResult(
            normal_text="".join(text_parts),
            reasoning_text="".join(reasoning_parts),
        )
        if self._force_nonempty_content and not ret.normal_text:
            ret.normal_text, ret.reasoning_text = ret.reasoning_text, ret.normal_text
        return ret

    def detect_and_parse_block_sequence(self, text: str) -> list[tuple[str, str]]:
        """Return an ordered sequence of blocks: [("reasoning"|"text", content), ...]"""
        start_tok = self.think_start_token
        end_tok = self.think_end_token
        blocks: list[tuple[str, str]] = []
        cursor = 0

        # continue_final_message can resume inside an existing inner
        if self._in_reasoning:
            if (e := text.find(end_tok, cursor)) == -1:
                blocks.extend(self._split_inner_reasoning(text[cursor:]))
                blocks.append(("text", ""))
                return blocks
            blocks.extend(self._split_inner_reasoning(text[cursor:e]))
            cursor = e + len(end_tok)

        while True:
            if (s := text.find(start_tok, cursor)) == -1:
                # Always include the trailing text block (may be empty)
                blocks.append(("text", text[cursor:]))
                break
            if s > cursor:
                blocks.append(("text", text[cursor:s]))

            cursor = s + len(start_tok)
            if (e := text.find(end_tok, cursor)) == -1:
                blocks.extend(self._split_inner_reasoning(text[cursor:]))
                blocks.append(("text", ""))
                break
            blocks.extend(self._split_inner_reasoning(text[cursor:e]))
            cursor = e + len(end_tok)

        last_idx = len(blocks) - 1
        blocks = [
            (k, t)
            for i, (k, t) in enumerate(blocks)
            if not (k == "text" and t == "" and i != last_idx)
        ]

        return blocks

    def _split_inner_reasoning(self, inner_text: str) -> list[tuple[str, str]]:
        """
        Split content inside <|inner_prefix|>...<|inner_suffix|> into:
          - ("reasoning", <thoughts text>)
          - ("text", <|tools_prefix|>[...]<|tools_suffix|>) for any tool calls inside reasoning
        """
        tool_start = self._tool_start_token
        tool_end = self._tool_end_token
        out: list[tuple[str, str]] = []
        cursor = 0

        while True:
            if (s := inner_text.find(tool_start, cursor)) == -1:
                if (tail := inner_text[cursor:]) != "":
                    out.append(("reasoning", tail))
                break
            if s > cursor:
                out.append(("reasoning", inner_text[cursor:s]))

            if (e := inner_text.find(tool_end, s)) == -1:
                out.append(("text", inner_text[s:]))
                break

            out.append(("text", inner_text[s : e + len(tool_end)]))
            cursor = e + len(tool_end)

        return out

    def parse_streaming_increment(self, new_text: str) -> StreamingParseResult:
        self._buffer += new_text

        out_reasoning = ""
        out_normal = ""

        start_tok = self.think_start_token
        end_tok = self.think_end_token
        tool_start = self._tool_start_token
        tool_end = self._tool_end_token

        while True:
            if not self._in_reasoning:
                if (s := self._buffer.find(start_tok)) == -1:
                    if partial := self._ends_with_partial_token(
                        self._buffer, start_tok
                    ):
                        out_normal += self._buffer[:-partial]
                        self._buffer = self._buffer[-partial:]
                    else:
                        out_normal += self._buffer
                        self._buffer = ""
                    return StreamingParseResult(
                        normal_text=out_normal, reasoning_text=out_reasoning
                    )

                out_normal += self._buffer[:s]
                self._buffer = self._buffer[s + len(start_tok) :]
                self._in_reasoning = True
                self._reasoning_acc = ""
                self._in_inner_tool = False
                continue

            if self._in_inner_tool:
                if (end_pos := self._buffer.find(tool_end)) == -1:
                    if (
                        hold := self._ends_with_partial_token(self._buffer, tool_end)
                    ) != 0:
                        out_normal += self._buffer[:-hold]
                        self._buffer = self._buffer[-hold:]
                    else:
                        out_normal += self._buffer
                        self._buffer = ""
                    return StreamingParseResult(
                        normal_text=out_normal, reasoning_text=out_reasoning
                    )

                out_normal += self._buffer[: end_pos + len(tool_end)]
                self._buffer = self._buffer[end_pos + len(tool_end) :]
                self._in_inner_tool = False
                continue

            pos_tool = self._buffer.find(tool_start)
            pos_end = self._buffer.find(end_tok)

            if pos_tool == -1 and pos_end == -1:
                if self.stream_reasoning:
                    if (
                        hold := max(
                            self._ends_with_partial_token(self._buffer, end_tok),
                            self._ends_with_partial_token(self._buffer, tool_start),
                        )
                    ) != 0:
                        out_reasoning += self._buffer[:-hold]
                        self._buffer = self._buffer[-hold:]
                    else:
                        out_reasoning += self._buffer
                        self._buffer = ""
                return StreamingParseResult(
                    normal_text=out_normal, reasoning_text=out_reasoning
                )

            next_pos = min(p for p in [pos_tool, pos_end] if p != -1)

            if pos_end != -1 and pos_end == next_pos:
                reasoning_chunk = self._buffer[:pos_end]
                if self.stream_reasoning:
                    out_reasoning += reasoning_chunk
                else:
                    self._reasoning_acc += reasoning_chunk
                    out_reasoning += self._reasoning_acc
                    self._reasoning_acc = ""
                self._buffer = self._buffer[pos_end + len(end_tok) :]
                self._in_reasoning = False
                continue

            reasoning_chunk = self._buffer[:pos_tool]
            if self.stream_reasoning:
                out_reasoning += reasoning_chunk
            else:
                self._reasoning_acc += reasoning_chunk
            self._buffer = self._buffer[pos_tool:]
            self._in_inner_tool = True
            continue


class CohereCommand4Detector(BaseReasoningFormatDetector):
    """Detector for Cohere Command4 / Command-A family (incl. cohere2_moe and
    cohere2_vision Command-A-Plus).

    Generated format (the assistant prefix in the chat template already emits
    ``<|START_THINKING|>`` when ``reasoning=True``, so the *generated* text
    typically begins inside the thinking block):

        thinking_content<|END_THINKING|><|START_TEXT|>final_answer<|END_TEXT|>

    When ``reasoning=False`` the chat template emits both START/END_THINKING
    in the prefix and the generated text is just::

        <|START_TEXT|>final_answer<|END_TEXT|>

    This detector returns:
      - ``reasoning_text`` = the thinking block (between START_THINKING and
        END_THINKING, with the START tag stripped if the model echoed it).
      - ``normal_text`` = the content between ``<|START_TEXT|>`` and
        ``<|END_TEXT|>``, with both markers stripped. If no ``<|START_TEXT|>``
        appears (the model exhausted max_new_tokens still inside thinking),
        ``normal_text`` is the empty string.

    Matches the public token names from the model's
    ``special_tokens_map.json`` (``<|START_THINKING|>`` etc.).
    """

    TEXT_START_TOKEN = "<|START_TEXT|>"
    TEXT_END_TOKEN = "<|END_TEXT|>"
    # When the model decides to call tools instead of producing a final text
    # block, it emits an action block instead of a text block. The reasoning
    # parser must leave that block intact so the downstream tool-call parser
    # can pick it up.
    ACTION_START_TOKEN = "<|START_ACTION|>"

    def __init__(
        self,
        stream_reasoning: bool = True,
        force_reasoning: bool = True,
        continue_final_message: bool = False,
        previous_content: str = "",
    ):
        # The chat template puts <|START_THINKING|> in the assistant prefix
        # when reasoning is enabled, so the *generated* text usually starts
        # already inside thinking. ``force_reasoning=True`` makes the base
        # detector treat the leading bytes as reasoning even though the
        # generated stream typically does not echo <|START_THINKING|>.
        super().__init__(
            think_start_token="<|START_THINKING|>",
            think_end_token="<|END_THINKING|>",
            force_reasoning=force_reasoning,
            stream_reasoning=stream_reasoning,
            continue_final_message=continue_final_message,
            previous_content=previous_content,
        )
        # Streaming state machine. The model emits, in order:
        #   1. reasoning  (between START_THINKING [in prefix] and END_THINKING)
        #   2. either ``<|START_TEXT|>...<|END_TEXT|>`` (final answer) or
        #      ``<|START_ACTION|>...<|END_ACTION|>`` (tool calls) -- never both.
        # When ``reasoning=False`` the chat template emits both START/END
        # thinking in the prefix and step 1 is empty; the generated stream
        # then starts directly with the text or action block.
        self._reasoning_done = False
        self._saw_text_start = False
        self._saw_text_end = False
        self._in_action_mode = False

    @classmethod
    def _strip_text_markers(cls, raw: str) -> str:
        """Extract the substring between ``<|START_TEXT|>`` and
        ``<|END_TEXT|>``. If ``<|START_TEXT|>`` is absent but a
        ``<|START_ACTION|>`` block is present, the model produced a tool
        call instead of a text answer -- return the raw text untouched so
        the downstream tool-call parser can pick up the action block. If
        neither marker is present (ran out of tokens still inside
        thinking) return ``""``. If ``<|END_TEXT|>`` is absent (stop token
        or max_new_tokens cut the stream off inside the text block) return
        everything after ``<|START_TEXT|>``.
        """
        if not raw:
            return ""
        s = raw.find(cls.TEXT_START_TOKEN)
        if s == -1:
            if cls.ACTION_START_TOKEN in raw:
                return raw
            return ""
        s += len(cls.TEXT_START_TOKEN)
        tail = raw[s:]
        e = tail.find(cls.TEXT_END_TOKEN)
        if e == -1:
            return tail
        return tail[:e]

    def detect_and_parse(self, text: str) -> StreamingParseResult:
        # Direct parse: split on the (single) ``<|END_THINKING|>`` token if
        # present. Anything before is reasoning, anything after is the
        # final-text block. If no END_THINKING but a START_TEXT exists,
        # we're in the reasoning=False case (chat template emitted both
        # START/END thinking in the prefix; the model only generated the
        # text block). Otherwise the model exhausted tokens still thinking
        # and ``normal_text`` ends up empty -- matching the convention of
        # the other detectors in this module (DeepSeekR1, Qwen3, ...). The
        # empty content is propagated as ``message.content = None`` by
        # serving_chat, and downstream code is expected to treat that as
        # "no answer" rather than falling back to ``reasoning_content``.
        end_think_idx = text.find(self.think_end_token)
        text_start_idx = text.find(self.TEXT_START_TOKEN)
        action_start_idx = text.find(self.ACTION_START_TOKEN)
        if end_think_idx != -1:
            reasoning = text[:end_think_idx]
            rest = text[end_think_idx + len(self.think_end_token) :]
        elif text_start_idx != -1:
            reasoning = text[:text_start_idx]
            rest = text[text_start_idx:]
        elif action_start_idx != -1:
            # reasoning=False + tool call: chat template emitted both
            # START/END thinking in the prefix, the model only generated
            # an action block. Treat the prefix before the action block as
            # (probably empty) reasoning so the action block reaches the
            # tool-call parser intact.
            reasoning = text[:action_start_idx]
            rest = text[action_start_idx:]
        else:
            reasoning = text
            rest = ""

        # Some checkpoints echo the START_THINKING token even though the
        # chat template put it in the prefix; drop it if so.
        think_start_text = self.think_start_token + self.think_start_self_label
        if reasoning.startswith(think_start_text):
            reasoning = reasoning[len(think_start_text) :]

        return StreamingParseResult(
            normal_text=self._strip_text_markers(rest),
            reasoning_text=reasoning,
        )

    def parse_streaming_increment(self, new_text: str) -> StreamingParseResult:
        """Streaming parse. Custom state machine -- we don't reuse the base
        class because Cohere's "reasoning=False" path (the model emits no
        ``<|END_THINKING|>``, just goes straight to a text or action block)
        is fundamentally incompatible with the base detector's
        ``force_reasoning`` semantics."""
        self._buffer += new_text
        buf = self._buffer

        if not self._reasoning_done:
            # Look for any marker that ends reasoning: an explicit
            # END_THINKING, or an implicit transition via the start of the
            # final-text or action block (reasoning=False case).
            markers = (
                (self.think_end_token, "think_end"),
                (self.TEXT_START_TOKEN, "text"),
                (self.ACTION_START_TOKEN, "action"),
            )
            first_pos = None
            first_marker = None
            first_kind = None
            for marker_text, kind in markers:
                p = buf.find(marker_text)
                if p != -1 and (first_pos is None or p < first_pos):
                    first_pos, first_marker, first_kind = p, marker_text, kind
            if first_pos is None:
                # No marker seen yet. Stream the reasoning prefix, but keep
                # enough tail in the buffer to recognise a marker split
                # across chunk boundaries.
                if not self.stream_reasoning:
                    return StreamingParseResult()
                max_keep = max(len(m) for m, _ in markers) - 1
                if len(buf) > max_keep:
                    head = buf[:-max_keep]
                    self._buffer = buf[-max_keep:]
                    return StreamingParseResult(reasoning_text=head)
                return StreamingParseResult()

            reasoning_chunk = buf[:first_pos]
            if first_kind == "think_end":
                self._buffer = buf[first_pos + len(first_marker) :]
            else:
                # Implicit reasoning-end: leave the start-of-block marker in
                # the buffer for the post-thinking branch below to consume.
                self._buffer = buf[first_pos:]
            self._reasoning_done = True
            if reasoning_chunk:
                return StreamingParseResult(reasoning_text=reasoning_chunk)
            buf = self._buffer

        # Reasoning is closed. Decide between text-stripping and
        # action-passthrough on first sight of a marker.
        if self._in_action_mode:
            if not buf:
                return StreamingParseResult()
            self._buffer = ""
            return StreamingParseResult(normal_text=buf)

        if not self._saw_text_start:
            s_text = buf.find(self.TEXT_START_TOKEN)
            s_action = buf.find(self.ACTION_START_TOKEN)
            picks = [
                (p, k) for p, k in ((s_text, "text"), (s_action, "action")) if p != -1
            ]
            if not picks:
                max_keep = (
                    max(len(self.TEXT_START_TOKEN), len(self.ACTION_START_TOKEN)) - 1
                )
                if len(buf) > max_keep:
                    self._buffer = buf[-max_keep:]
                return StreamingParseResult()
            picks.sort()
            first_pos, first_kind = picks[0]
            if first_kind == "action":
                self._in_action_mode = True
                out_normal = buf[first_pos:]
                self._buffer = ""
                return StreamingParseResult(normal_text=out_normal)
            # Found <|START_TEXT|>. Drop everything up to and including the
            # marker -- text content streams next.
            self._buffer = buf[first_pos + len(self.TEXT_START_TOKEN) :]
            self._saw_text_start = True
            buf = self._buffer

        if self._saw_text_start and not self._saw_text_end:
            e = buf.find(self.TEXT_END_TOKEN)
            if e == -1:
                # Emit everything except a possible partial END_TEXT tail.
                keep = len(self.TEXT_END_TOKEN) - 1
                if len(buf) > keep:
                    out_normal = buf[:-keep]
                    self._buffer = buf[-keep:]
                    return StreamingParseResult(normal_text=out_normal)
                return StreamingParseResult()
            out_normal = buf[:e]
            self._buffer = buf[e + len(self.TEXT_END_TOKEN) :]
            self._saw_text_end = True
            return StreamingParseResult(normal_text=out_normal)

        return StreamingParseResult()

    def finish(self) -> StreamingParseResult:
        # _in_reasoning stays pinned True here (phase tracked via _reasoning_done), so
        # the base finish() would misfile a truncated answer tail as reasoning.
        buffer = self._buffer
        self._buffer = ""
        if not self._reasoning_done:
            return StreamingParseResult(
                reasoning_text=self._strip_leading_think_start(buffer)
            )
        if self._saw_text_start and not self._saw_text_end:
            return StreamingParseResult(normal_text=buffer)
        return StreamingParseResult()


def _find_all(text: str, piece: str) -> List[int]:
    out, i = [], text.find(piece)
    while i >= 0:
        out.append(i)
        i = text.find(piece, i + 1)
    return out


def _splits_like_the_base(detector) -> bool:
    """The detector cuts reasoning from content with the base class's own methods (its markers are all it adds)."""
    kind = type(detector)
    return all(getattr(kind, name) is getattr(BaseReasoningFormatDetector, name)
               for name in ("detect_and_parse", "parse_streaming_increment", "finish"))


#: (id of the tokenizer, marker text) -> the marker's token id, None when the text is not exactly ONE token
_MARKER_IDS: Dict[Tuple[int, str], Optional[int]] = {}
_NOTED = {"on": False, "text": 0}


def marker_token_id(tokenizer, marker: str) -> Optional[int]:
    key = (id(tokenizer), marker)
    if key not in _MARKER_IDS:
        try:
            ids = tokenizer.encode(marker, add_special_tokens=False)
            _MARKER_IDS[key] = int(ids[0]) if len(ids) == 1 else None
        except Exception:  # noqa: BLE001 -- a tokenizer that cannot encode the marker: the text decides
            _MARKER_IDS[key] = None
    return _MARKER_IDS[key]


class ThinkByTokens:
    """WHERE a think block ends is read from the tokens, not searched in the text (nemochonk-1219, f1h).

    An answer's text can hold the end marker's CHARACTERS without the block ending there: the model quotes its request
    inside its reasoning ("... genau die acht Zeichen [/THINK] ..."), and a split at the first such text cut the
    reasoning short and put its rest into the content (device 20.12., probe 1c of karte/front/chk_front.py; the
    same request without a grammar). The scheduler already knows the place: its reasoning counter
    (``Req.update_reasoning_tokens``, reported as ``meta_info["reasoning_tokens"]``) counts the output tokens through the
    first END-MARKER TOKEN. That number is taken as the truth here -- nothing is counted a second time -- and only
    translated into a place in the text. With R = reasoning_tokens and ids = the output ids:

    * R == 0 for a format whose block the model opens itself: no think block, everything is content;
    * ids[R - 1] is not the end marker: the block has not ended, everything is reasoning, whatever the text spells;
    * ids[R - 1] is the end marker: its characters begin where the text of ids[: R - 1] ends. That length comes from the
      tokenizer (ONE decode of the reasoning ids with the request's decode switches); the marker is taken at that place,
      or within less than its own length of it (the detokenizer decodes in steps: its text can differ from a one-shot
      decode by a character where bytes were incomplete); an answer whose text does not print the marker at all (the
      request's decode switches skip the token) is cut at the length itself.

    A stream hands its text on while the block is open and decides the same way, chunk by chunk; when the detokenizer
    held text back (an incomplete character behind the marker) the marker's characters arrive a chunk after its token,
    and the split waits for them.

    Used for a detector that splits with the base class's own methods and whose end marker is ONE token of the
    tokenizer -- Mistral's [/THINK] as well as </think>; not when the prompt already holds a part of the answer
    (``continue_final_message``: the counter starts at the first NEW token and knows nothing of a block opened or closed
    before it). Whenever the numbers do not fit (no count for the request, more ids than counted without an end marker,
    a tokenizer that cannot decode) the text decides, as before, and the case is named in the log.

    Unchanged from the text split: the start marker is stripped at the head of the answer, a tool-call start inside an
    open block ends it (``tool_start_token``), ``stream_reasoning=False`` hands the reasoning on in one piece.

    ``gap`` (parser/answer_gap; None = nothing to do) takes the chat template's whitespace off the head of an answer that is
    held to a format -- by the tokens behind the end marker, the rule by which the grammar let them stand there.
    """

    _OPEN, _AWAIT, _CONTENT, _TEXT = range(4)

    def __init__(self, detector, tokenizer, start_id: Optional[int], end_id: int, skip_special_tokens: bool = True,
                 spaces_between_special_tokens: bool = True):
        self.detector = detector
        self.tokenizer = tokenizer
        self.start_id = start_id
        self.end_id = end_id
        self.decode_kwargs = dict(skip_special_tokens=bool(skip_special_tokens),
                                  spaces_between_special_tokens=bool(spaces_between_special_tokens))
        self._state = self._OPEN
        self._ids: List[int] = []           # a stream of id deltas: the output ids so far
        self._pending = ""                  # text received and not handed on yet
        self._base = 0                      # characters of the answer handed on before ``_pending``
        self._held: List[str] = []          # reasoning kept back under stream_reasoning=False
        self._want: Optional[int] = None    # where the answer's text shows the end marker (set once its token is seen)
        self._prints: Optional[bool] = None # the answer's text shows the end marker's characters at all
        self.gap: Optional[GapCut] = None
        self._behind: Optional[List[int]] = []  # the tokens behind the end marker, as long as ``gap`` looks at them

    @classmethod
    def make(cls, detector, tokenizer, request=None) -> Optional["ThinkByTokens"]:
        if tokenizer is None or not _splits_like_the_base(detector) or getattr(detector, "continue_final_message", False):
            return None
        end_id = marker_token_id(tokenizer, detector.think_end_token)
        if end_id is None:
            return None
        # the counter's own rule (Scheduler.init_tokenizer): a start id only for a format whose block the model opens
        start_id = marker_token_id(tokenizer, detector.think_start_token) if detector.think_opened_by_model else None
        kwargs = getattr(request, "chat_template_kwargs", None) or {}
        if not _NOTED["on"]:
            _NOTED["on"] = True
            logger.info("REASONING-SPLIT by tokens: detector=%s end marker %r = token %d, start token %s -- a think block "
                        "ends at the scheduler's reasoning count (meta_info reasoning_tokens), never at the marker's text",
                        type(detector).__name__, detector.think_end_token, end_id, start_id)
        return cls(detector, tokenizer, start_id, end_id,
                   skip_special_tokens=getattr(request, "skip_special_tokens", True) if request is not None else True,
                   spaces_between_special_tokens=kwargs.get("spaces_between_special_tokens", True))

    # -- the place in the text ---------------------------------------------------------------------------------------

    def _strip_start(self, text: str) -> str:
        start = self.detector.think_start_token + self.detector.think_start_self_label
        while start and text.startswith(start):
            text = text[len(start):]
        return text

    def _text_len(self, ids: Sequence[int]) -> Optional[int]:
        """Characters of the answer's text before the end marker: the text of the ids in front of it."""
        try:
            return len(self.tokenizer.decode(list(ids), **self.decode_kwargs))
        except Exception as e:  # noqa: BLE001
            self._note("the tokenizer could not decode the reasoning ids (%r)" % (e,))
            return None

    def _printed(self) -> bool:
        """The answer's text shows the end marker's characters (False: the request's decode switches skip the token)."""
        if self._prints is None:
            try:
                self._prints = bool(self.tokenizer.decode([self.end_id], **self.decode_kwargs))
            except Exception:  # noqa: BLE001
                self._prints = True
        return self._prints

    def _span(self, text: str, want: int) -> Optional[Tuple[int, int]]:
        """(first, behind) of the end marker in ``text``, expected at ``want``; None = it is not here (yet)."""
        if not self._printed():
            return (want, want) if 0 <= want <= len(text) else None
        marker = self.detector.think_end_token
        if want >= 0 and text.startswith(marker, want):
            return want, want + len(marker)
        near = [h for h in _find_all(text, marker) if abs(h - want) < len(marker)]
        if near:
            h = min(near, key=lambda i: abs(i - want))
            return h, h + len(marker)
        return None

    def _note(self, why: str) -> None:
        _NOTED["text"] += 1
        if _NOTED["text"] <= 20:
            logger.warning("REASONING-SPLIT by TEXT for one answer (%s): %s -- the marker's first occurrence in the text "
                           "decides (count %d of this process)", type(self.detector).__name__, why, _NOTED["text"])

    # -- a whole answer ----------------------------------------------------------------------------------------------

    def split(self, text: str, output_ids, reasoning_tokens, completion_tokens=None) -> Optional["StreamingParseResult"]:
        """One-time parsing. None = the numbers give no place for this answer (the caller lets the text decide)."""
        if output_ids is None or not isinstance(reasoning_tokens, int) or isinstance(reasoning_tokens, bool):
            return None
        n = completion_tokens if isinstance(completion_tokens, int) and not isinstance(completion_tokens, bool) else len(output_ids)
        if not 0 < n <= len(output_ids) or not 0 <= reasoning_tokens <= n:
            return None
        r = reasoning_tokens
        if r == 0:
            if self.start_id is None or output_ids[0] == self.start_id:
                return None                                 # nothing was counted for this request
            return StreamingParseResult(normal_text=text)
        rest = None
        if output_ids[r - 1] == self.end_id:
            want = self._text_len(output_ids[: r - 1])
            span = None if want is None else self._span(text, want)
            if span is None:
                if want is not None:
                    self._note("the answer's text has no end marker at character %d of %d" % (want, len(text)))
                return None
            text, rest = text[: span[0]], text[span[1]:]
        elif r != n:
            self._note("%d of %d output tokens counted and the last counted one is not the end marker" % (r, n))
            return None
        text = self._strip_start(text)
        if rest is None:
            tool = self.detector.tool_start_token
            if tool is not None and tool in text:
                i = text.find(tool)
                return StreamingParseResult(normal_text=text[i:], reasoning_text=text[:i])
            return StreamingParseResult(reasoning_text=text)
        if self.gap is not None:
            rest = self.gap.whole(rest, output_ids[r:n])
        return StreamingParseResult(normal_text=rest, reasoning_text=text)

    # -- a stream ----------------------------------------------------------------------------------------------------

    def _by_text(self, why: str) -> "StreamingParseResult":
        """From here on the detector's text split decides; what was kept back goes through it."""
        self._note(why)
        self._state = self._TEXT
        text, self._pending = self._pending, ""
        held, self._held = "".join(self._held), []
        ret = self._increment(text)
        if held:
            ret.reasoning_text = held + ret.reasoning_text
        return ret

    def _increment(self, text: str) -> "StreamingParseResult":
        return self.detector.parse_streaming_increment(text) if self.gap is None else self.gap.split(self.detector, text)

    def _end_of_text(self) -> "StreamingParseResult":
        return self.detector.finish() if self.gap is None else self.gap.end(self.detector)

    def _take(self, block: bool = True) -> str:
        """The text kept back, handed on; at the head of an answer that HAS a think block without its start marker."""
        text, self._pending = self._pending, ""
        out = self._strip_start(text) if (block and self._base == 0) else text
        self._base += len(text)
        return out

    def _content(self, reasoning: str, content: str) -> "StreamingParseResult":
        """The block is over (or there is none): the rest of the stream is content."""
        self._state = self._CONTENT
        self.detector._in_reasoning = False                 # nothing is left for the detector's finish()
        self.detector._buffer = ""
        held, self._held = "".join(self._held), []
        self._ids = []
        return StreamingParseResult(normal_text=content, reasoning_text=held + reasoning)

    def _close(self, ids_before: Optional[Sequence[int]], ids_behind: Sequence[int] = (), final: bool = False) -> "StreamingParseResult":
        if self._want is None:
            self._want = self._text_len(ids_before)
            if self._want is None:
                return self._by_text("no text length of the reasoning ids")
        span = self._span(self._pending, self._want - self._base)
        if span is None:
            if final:
                return self._by_text("the stream ended without the end marker's characters at character %d" % self._want)
            self._state = self._AWAIT                       # the marker's token is here, its characters are not yet
            return StreamingParseResult()
        text, self._pending = self._pending, ""
        body = text[: span[0]]
        if self._base == 0:
            body = self._strip_start(body)
        self._base += len(text)
        rest, self._behind = text[span[1]:], list(ids_behind)
        if self.gap is not None:
            self.gap.begin()
            rest = self.gap.feed(rest, self._behind)
        return self._content(body, rest)

    def _answer_ids(self, output_ids, reasoning_tokens, cumulative_ids: bool) -> Optional[List[int]]:
        """The tokens behind the end marker so far. None = a chunk came without its own: the characters decide."""
        if self._behind is None or output_ids is None or (cumulative_ids and not isinstance(reasoning_tokens, int)):
            self._behind = None
        elif cumulative_ids:
            self._behind = list(output_ids[reasoning_tokens:])
        else:
            self._behind.extend(output_ids)
        return self._behind

    def feed(self, new_text: str, output_ids, reasoning_tokens, completion_tokens=None,
             cumulative_ids: bool = False) -> "StreamingParseResult":
        """One chunk of a stream: its text, the output ids (this chunk's, or all so far with ``cumulative_ids``) and the
        counter's value with it."""
        if self._state == self._TEXT:
            return self._increment(new_text)
        if self._state == self._CONTENT:
            if self.gap is not None and self.gap.at_head:
                new_text = self.gap.feed(new_text, self._answer_ids(output_ids, reasoning_tokens, cumulative_ids))
            return StreamingParseResult(normal_text=new_text)
        self._pending += new_text
        r = reasoning_tokens
        n = completion_tokens if isinstance(completion_tokens, int) and not isinstance(completion_tokens, bool) else None
        if output_ids is None or not isinstance(r, int) or isinstance(r, bool):
            return self._by_text("a chunk came without output ids / a reasoning count")
        if cumulative_ids:
            ids = output_ids
            n = len(ids) if n is None else n
        else:
            self._ids.extend(output_ids)
            ids = self._ids
            n = len(ids) if n is None else n
            if n != len(ids):
                return self._by_text("%d output ids received, %d completion tokens reported" % (len(ids), n))
        if n > len(ids) or not 0 <= r <= n:
            return self._by_text("%d ids, %d completion tokens, %d reasoning tokens" % (len(ids), n, r))
        if n == 0:
            return StreamingParseResult()
        if self._state == self._AWAIT:
            return self._close(None, ids[r:n])
        if r == 0:
            if self.start_id is None or ids[0] == self.start_id:
                return self._by_text("nothing was counted for this request")
            return self._content("", self._take(block=False))
        if ids[r - 1] == self.end_id:
            return self._close(ids[: r - 1], ids[r:n])
        if r != n:
            return self._by_text("%d of %d output tokens counted and the last counted one is not the end marker" % (r, n))
        start = self.detector.think_start_token + self.detector.think_start_self_label
        if self._base == 0 and start.startswith(self._pending) and self._pending != start:
            return StreamingParseResult()                   # the start marker is still arriving
        text = self._take()
        tool = self.detector.tool_start_token
        if tool is not None and tool in text:
            i = text.find(tool)
            return self._content(text[:i], text[i:])
        if self.detector.stream_reasoning:
            return StreamingParseResult(reasoning_text=text)
        self._held.append(text)
        return StreamingParseResult()

    def finish(self) -> "StreamingParseResult":
        """The stream ended: hand on what is still kept back."""
        if self._state == self._TEXT:
            return self._end_of_text()
        if self._state == self._CONTENT:
            return StreamingParseResult()                   # (kept back here is at most a part of the template's whitespace)
        if self._state == self._AWAIT:
            ret = self._close(None, final=True)
            if self._state == self._TEXT:
                end = self._end_of_text()
                ret.reasoning_text += end.reasoning_text
                ret.normal_text += end.normal_text
            return ret
        text = self._take()                                 # the block was cut before its end
        held, self._held = "".join(self._held), []
        self.detector._buffer = ""
        return StreamingParseResult(reasoning_text=held + text)


class ReasoningParser:
    """
    Parser that handles both streaming and non-streaming scenarios for extracting
    reasoning content from model outputs.

    Args:
        model_type (str): Type of model to parse reasoning from
        stream_reasoning (bool): If False, accumulates reasoning content until complete.
            If True, streams reasoning content as it arrives.
        request, tokenizer: of the answer. When the request holds it to a format, the whitespace the chat template writes
            between the reasoning and the answer is taken off the content (parser/answer_gap).
    """

    DetectorMap: Dict[str, Type[BaseReasoningFormatDetector]] = {
        "apertus2509": Apertus2509Detector,
        "deepseek-r1": DeepSeekR1Detector,
        "deepseek-v3": _DeepSeekV3Detector,
        "deepseek-v4": _DeepSeekV3Detector,
        "deepseek-v41": DeepSeekV41Detector,
        "glm45": Glm45Detector,
        "hunyuan": HunyuanDetector,
        "gpt-oss": GptOssDetector,
        "kimi": KimiDetector,
        "kimi_k2": KimiK2Detector,
        "mimo": _MimoDetector,
        "poolside_v1": _PoolsideV1Detector,
        "qwen3": Qwen3Detector,
        "qwen3-thinking": Qwen3Detector,
        "minimax": Qwen3Detector,
        "minimax-append-think": MiniMaxAppendThinkDetector,
        "minimax-m3": MiniMaxM3Detector,
        "step3": DeepSeekR1Detector,
        "step3p5": DeepSeekR1Detector,
        "mistral": MistralDetector,
        "nemotron_3": Nemotron3Detector,
        "interns1": Qwen3Detector,
        "gemma4": Gemma4Detector,
        "cohere_command4": CohereCommand4Detector,
    }

    def __init__(
        self,
        model_type: Optional[str] = None,
        stream_reasoning: bool = True,
        force_reasoning: Optional[bool] = None,
        request: ChatCompletionRequest = None,
        tokenizer=None,
    ):
        if not model_type:
            raise ValueError("Model type must be specified")

        detector_class = self.DetectorMap.get(model_type.lower())
        if not detector_class:
            raise ValueError(f"Unsupported model type: {model_type}")

        chat_template_kwargs = getattr(request, "chat_template_kwargs", None) or {}

        # Special cases where we override force_reasoning
        if model_type.lower() in {
            "qwen3-thinking",
            "gpt-oss",
            "minimax",
        }:
            force_reasoning = True

        # M3 consumes the <mm:think> start tag only for thinking_mode=enabled
        # (absent from output → must force); mirror serving_chat's M3 branch.
        if model_type.lower() == "minimax-m3" and force_reasoning is None:
            force_reasoning = chat_template_kwargs.get("thinking_mode") == "enabled"

        # Only pass force_reasoning if explicitly set, let detectors use their defaults
        kwargs = {"stream_reasoning": stream_reasoning}
        if force_reasoning is not None:
            kwargs["force_reasoning"] = force_reasoning

        if (
            request is not None
            and isinstance(request, ChatCompletionRequest)
            and request.continue_final_message
            and request.messages[-1].role == "assistant"
        ):
            kwargs["continue_final_message"] = True
            kwargs["previous_content"] = request.messages[-1].content

        if chat_template_kwargs.get("force_nonempty_content") is True:
            kwargs["force_nonempty_content"] = True

        if tokenizer is not None:
            sig = inspect.signature(detector_class)
            if "tokenizer" in sig.parameters:
                kwargs["tokenizer"] = tokenizer

        self.detector = detector_class(**kwargs)
        # nemochonk-1219 (f1h): given an answer's ids and the scheduler's reasoning count, the think block's end is read
        # from the tokens (ThinkByTokens). Built on the first call that brings them -- a parser that is only asked for its
        # markers (the scheduler's boot, the grammar backend) does nothing new here.
        self._tokenizer = tokenizer
        self._request = request
        self.by_tokens: Optional[ThinkByTokens] = None
        self._by_tokens_tried = False
        self._stream_by_text = False
        self._gap = GapCut.of(request, tokenizer, self.detector)

    def _truth(self) -> Optional[ThinkByTokens]:
        if not self._by_tokens_tried:
            self._by_tokens_tried = True
            self.by_tokens = ThinkByTokens.make(self.detector, self._tokenizer, self._request)
            if self.by_tokens is not None:
                self.by_tokens.gap = self._gap
        return self.by_tokens

    def parse_non_stream(self, full_text: str, output_ids=None, reasoning_tokens=None,
                         completion_tokens=None) -> Tuple[Optional[str], Optional[str]]:
        """Non-streaming call: one-time parsing. ``output_ids`` / ``reasoning_tokens`` / ``completion_tokens``: the answer's
        ids and the scheduler's counts for it (f1h) -- given, the think block ends at its marker TOKEN."""
        ret = None
        if reasoning_tokens is not None and self._truth() is not None:
            ret = self.by_tokens.split(full_text, output_ids, reasoning_tokens, completion_tokens)
        if ret is None:
            ret = self.detector.detect_and_parse(full_text)
            if self._gap is not None and full_text.endswith(self.detector.think_end_token + ret.normal_text):
                ret.normal_text = self._gap.whole(ret.normal_text)
        return ret.reasoning_text, ret.normal_text

    def parse_non_stream_blocks(self, full_text: str) -> list[dict]:
        """Non-streaming call: return an ordered sequence of reasoning/text blocks"""
        if hasattr(self.detector, "detect_and_parse_block_sequence"):
            seq = self.detector.detect_and_parse_block_sequence(full_text)
            return [{"type": k, "text": t} for k, t in seq]

        ret = self.detector.detect_and_parse(full_text)
        blocks: list[dict] = []
        if ret.reasoning_text:
            blocks.append({"type": "reasoning", "text": ret.reasoning_text})
        blocks.append({"type": "text", "text": ret.normal_text or ""})
        return blocks

    def parse_stream_chunk(
        self, chunk_text: str, output_ids=None, reasoning_tokens=None, completion_tokens=None,
        cumulative_ids: bool = False,
    ) -> Tuple[Optional[str], Optional[str]]:
        """Streaming call: incremental parsing. With the chunk's ``output_ids`` (all ids so far when ``cumulative_ids``)
        and the scheduler's counts (f1h) the think block ends at its marker TOKEN. A stream whose first chunk comes
        without them is split by the text throughout; a later chunk without them hands the rest to the text split."""
        if not self._stream_by_text and (reasoning_tokens is not None or self.by_tokens is not None):
            if self._truth() is not None:
                ret = self.by_tokens.feed(chunk_text, output_ids, reasoning_tokens, completion_tokens, cumulative_ids)
                return ret.reasoning_text, ret.normal_text
        self._stream_by_text = True
        if self._gap is None:
            ret = self.detector.parse_streaming_increment(chunk_text)
        else:
            ret = self._gap.split(self.detector, chunk_text)
        return ret.reasoning_text, ret.normal_text

    def parse_stream_end(self) -> Tuple[Optional[str], Optional[str]]:
        """Streaming call: flush any detector-specific buffered state once
        the stream ends."""
        if self.by_tokens is not None and not self._stream_by_text:
            ret = self.by_tokens.finish()
        elif self._gap is not None:
            ret = self._gap.end(self.detector)
        else:
            ret = self.detector.finish()
        return ret.reasoning_text, ret.normal_text
