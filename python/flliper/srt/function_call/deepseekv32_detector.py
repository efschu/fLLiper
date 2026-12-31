import json
import logging
import re
from typing import Optional

from flliper.srt.entrypoints.openai.protocol import Tool
from flliper.srt.function_call.base_format_detector import BaseFormatDetector
from flliper.srt.function_call.core_types import (
    StreamingParseResult,
    StructureInfo,
    ToolCallItem,
    _GetInfoFunc,
)
from flliper.srt.function_call.growing_json import GrowingJson

logger = logging.getLogger(__name__)


class _OpenCall:
    """
    A call whose end is still to come, as far as it has been read. The next chunk is read on from here
    and not from the beginning of the call. Offsets are the buffer's, which only grows until the call is
    taken out of it.
    """

    def __init__(self, body: int, self_closed: bool):
        self.body = body  # where what the call holds begins
        self.self_closed = self_closed  # `<invoke name="x"/>`: it holds nothing
        self.seen = body  # its end does not begin before this
        self.at = body  # read up to here
        self.direct: Optional[bool] = None  # one JSON object instead of parameters in tags
        self.begun = False  # something of the arguments has been written out
        # The parameter that is open: its name, where its value begins, and the value if it is no text.
        self.key = ""
        self.value: Optional[int] = None
        self.json: Optional[GrowingJson] = None

    def open_parameter(self, key: str, is_text: bool, value: int):
        self.key, self.value, self.at = key, value, value
        self.json = None if is_text else GrowingJson(value)

    def ending(self) -> str:
        """What closes the arguments where they stand: an answer can be cut off at any place."""
        if self.direct:
            return ""
        if not self.begun:
            return "{}"
        if self.value is None:
            return "}"
        if self.json is not None:
            return self.json.ending + "}"
        return '"}' if self.at > self.value else "}"


class DeepSeekV32Detector(BaseFormatDetector):
    """
    Detector for DeepSeek V3.2 model function call format.

    The DeepSeek V3.2 format uses XML-like DSML tags to delimit function calls.
    Supports two parameter formats:

    Format 1 - XML Parameter Tags:
    ```
    <｜DSML｜function_calls>
        <｜DSML｜invoke name="function_name">
        <｜DSML｜parameter name="param_name" string="true">value</｜DSML｜parameter>
        ...
    </｜DSML｜invoke>
    </｜DSML｜function_calls>
    ```

    Format 2 - Direct JSON:
    ```
    <｜DSML｜function_calls>
        <｜DSML｜invoke name="function_name">
        {
            "param_name": "value"
        }
    </｜DSML｜invoke>
    </｜DSML｜function_calls>
    ```

    Examples:
    ```
    <｜DSML｜function_calls>
        <｜DSML｜invoke name="get_favorite_tourist_spot">
        <｜DSML｜parameter name="city" string="true">San Francisco</｜DSML｜parameter>
    </｜DSML｜invoke>
    </｜DSML｜function_calls>

    <｜DSML｜function_calls>
        <｜DSML｜invoke name="get_favorite_tourist_spot">
        { "city": "San Francisco" }
    </｜DSML｜invoke>
    </｜DSML｜function_calls>
    ```

    Key Components:
    - Tool Calls Section: Wrapped between `<｜DSML｜function_calls>` and `</｜DSML｜function_calls>`
    - Individual Tool Call: Wrapped between `<｜DSML｜invoke name="...">` and `</｜DSML｜invoke>`
    - Parameters: Either XML tags or direct JSON format
    - Supports multiple tool calls

    Reference: DeepSeek V3.2 format specification
    """

    def __init__(self):
        super().__init__()
        self.bot_token = "<｜DSML｜function_calls>"
        self.eot_token = "</｜DSML｜function_calls>"
        self.invoke_end_token = "</｜DSML｜invoke>"
        self.parameter_head_regex = (
            r'<｜DSML｜parameter\s+name="([^"]+)"\s+string="([^"]+)"\s*>'
        )
        self.parameter_end_token = "</｜DSML｜parameter>"
        self.parameter_regex = (
            self.parameter_head_regex + "(.*?)" + self.parameter_end_token
        )
        self.function_calls_regex = (
            r"<｜DSML｜function_calls>(.*?)</｜DSML｜function_calls>"
        )
        # Long-form `<｜DSML｜invoke name="x">...</｜DSML｜invoke>` and the
        # self-closing `<｜DSML｜invoke name="x"/>` shape V4 emits for zero-arg
        # tools. The `end` group is empty when the closer hasn't streamed in.
        self.invoke_regex = (
            r'<｜DSML｜invoke\s+name="(?P<name>[^"]+)"\s*'
            r"(?:(?P<self_close>/>)"
            r"|>(?P<body>.*?)(?P<end>(?:</｜DSML｜invoke>|$)))"
        )
        self.invoke_head_regex = (
            r'<｜DSML｜invoke\s+name="(?P<name>[^"]+)"\s*(?:(?P<self_close>/>)|>)'
        )
        self.current_tool_id = -1
        # The call a stream is in the middle of.
        self._open: Optional[_OpenCall] = None

    def has_tool_call(self, text: str) -> bool:
        """Check if the text contains a deepseek v32 format tool call."""
        return self.bot_token in text or "<｜DSML｜invoke" in text

    @staticmethod
    def _unpack_invoke_match(m: "re.Match[str]") -> tuple[str, str, bool]:
        """Returns (name, body, is_complete) for an invoke_regex match.

        Self-closing invokes have empty body and are always complete.
        Long-form bodies are always strings (possibly empty); they're
        incomplete when matched against `$` because the closing tag
        hasn't streamed in yet.
        """
        name = m.group("name").strip()
        if m.group("self_close"):
            return name, "", True
        return name, m.group("body"), bool(m.group("end"))

    @staticmethod
    def _json_value(text: str):
        """A value that is no text (`string="false"`): JSON, or a text after all where it is none."""
        try:
            return json.loads(text.strip())
        except ValueError:
            return text.strip()

    def _parse_parameters_from_xml(self, invoke_content: str) -> str:
        """
        Parse parameters from either XML-like format or JSON format to str.

        Supports two formats:
        1. XML parameter tags: <｜DSML｜parameter name="..." string="...">value</｜DSML｜parameter>
        2. Direct JSON: { "key": "value" }
        """
        # First, try to parse as direct JSON (new format)
        invoke_content_stripped = invoke_content.strip()
        if invoke_content_stripped.startswith("{") and invoke_content_stripped.endswith(
            "}"
        ):
            return invoke_content_stripped

        # Fall back to XML parameter tag parsing (original format)
        parameters = {}
        for match in re.finditer(self.parameter_regex, invoke_content, re.DOTALL):
            name, is_text, value = match.group(1), match.group(2) == "true", match.group(3)
            # A text is taken as it is, to its last blank and line break.
            parameters[name] = value if is_text else self._json_value(value)

        return json.dumps(parameters, ensure_ascii=False)

    def detect_and_parse(self, text: str, tools: list[Tool]) -> StreamingParseResult:
        """
        One-time parsing: Detects and parses tool calls in the provided text.

        :param text: The complete text to parse.
        :param tools: List of available tools.
        :return: ParseResult indicating success or failure, consumed text, leftover text, and parsed calls.
        """
        idx = text.find(self.bot_token)
        normal_text = text[:idx].removesuffix("\n\n") if idx != -1 else text
        if self.bot_token not in text:
            return StreamingParseResult(normal_text=normal_text, calls=[])

        calls = []
        try:
            # Extract content between function_calls tags
            function_calls_match = re.search(
                self.function_calls_regex,
                text,
                re.DOTALL,
            )
            if not function_calls_match:
                return StreamingParseResult(normal_text=normal_text, calls=[])

            function_calls_content = function_calls_match.group(1)

            # Find all invoke blocks
            for invoke_match in re.finditer(
                self.invoke_regex, function_calls_content, re.DOTALL
            ):
                func_name, invoke_content, _ = self._unpack_invoke_match(invoke_match)
                func_args = self._parse_parameters_from_xml(invoke_content)
                # construct match_result for parse_base_json
                match_result = {"name": func_name, "parameters": json.loads(func_args)}
                calls.extend(self.parse_base_json(match_result, tools))

            return StreamingParseResult(normal_text=normal_text, calls=calls)
        except Exception as e:
            logger.error(f"Error in detect_and_parse: {e}")
            # return the normal text if parsing fails
            return StreamingParseResult(normal_text=text)

    def parse_streaming_increment(
        self, new_text: str, tools: list[Tool]
    ) -> StreamingParseResult:
        """
        Streaming incremental parsing tool calls for DeepSeekV32 format.
        Supports multiple consecutive invoke blocks and argument streaming.
        """
        self._buffer += new_text
        current_text = self._buffer

        if self._open is None:
            # Check if buffer contains any DSML markers or ends with potential tag prefix
            # This handles partial/streaming DSML content
            dsml_markers = ["｜DSML｜", "<｜", "</｜"]
            potentially_dsml = any(marker in current_text for marker in dsml_markers)

            # Also check if text ends with start of a tag (to handle "<" arriving separately)
            dsml_prefixes = ["<", "<｜", "</", "</｜"]
            ends_with_prefix = any(
                current_text.rstrip().endswith(prefix) for prefix in dsml_prefixes
            )

            if (
                not self.has_tool_call(current_text)
                and not potentially_dsml
                and not ends_with_prefix
            ):
                # The blank line in front of a block of calls belongs to the block, as in ``detect_and_parse``.
                # Whether it is one is not known before the next chunk: given away as text it came back with the
                # client's message, the chat template wrote its own beside it, and no cache knew the calls again.
                at = len(current_text) - self._begins_a_block(current_text)
                self._buffer, current_text = current_text[at:], current_text[:at]
                for e_token in [self.eot_token, self.invoke_end_token]:
                    if e_token in current_text:
                        current_text = current_text.replace(e_token, "")
                return StreamingParseResult(normal_text=current_text)

        all_calls: list[ToolCallItem] = []
        try:
            # Loop to handle multiple consecutive invoke blocks
            while True:
                if self._open is None:
                    head = re.search(self.invoke_head_regex, current_text)
                    if not head:
                        break
                    self._open = _OpenCall(head.end(), bool(head.group("self_close")))

                    # Initialize state if this is the first tool call
                    if self.current_tool_id == -1:
                        self.current_tool_id = 0
                        self.prev_tool_call_arr = []
                        self.streamed_args_for_tool = [""]

                    # Ensure arrays are large enough for current tool
                    while len(self.prev_tool_call_arr) <= self.current_tool_id:
                        self.prev_tool_call_arr.append({})
                    while len(self.streamed_args_for_tool) <= self.current_tool_id:
                        self.streamed_args_for_tool.append("")

                    # Send tool name if not sent yet
                    if not self.current_tool_name_sent:
                        name = head.group("name").strip()
                        self.prev_tool_call_arr[self.current_tool_id] = {"name": name}
                        all_calls.append(
                            ToolCallItem(
                                tool_index=self.current_tool_id,
                                name=name,
                                parameters="",
                            )
                        )
                        self.current_tool_name_sent = True

                call, tool_id = self._open, self.current_tool_id
                end = (
                    call.body
                    if call.self_closed
                    else current_text.find(self.invoke_end_token, call.seen)
                )
                is_over = end >= 0
                if not is_over:
                    call.seen = max(
                        call.body, len(current_text) - len(self.invoke_end_token) + 1
                    )

                if is_over and not call.begun:
                    # Nothing of its arguments was sent on the way: they are parsed in one go.
                    arguments = self._parse_parameters_from_xml(
                        current_text[call.body : end]
                    )[len(self.streamed_args_for_tool[tool_id]) :]
                else:
                    arguments = self._read_on(call, current_text, end if is_over else None)

                if arguments:
                    all_calls.append(
                        ToolCallItem(
                            tool_index=tool_id, name=None, parameters=arguments
                        )
                    )
                    self.streamed_args_for_tool[tool_id] += arguments
                self.prev_tool_call_arr[tool_id]["arguments"] = (
                    self.streamed_args_for_tool[tool_id]
                    + ("" if is_over else call.ending())
                )

                if not is_over:
                    # Wait for more chunks until the end of the call has come.
                    break

                # Remove the completed tool call from buffer and look for the next one.
                self._buffer = current_text = current_text[
                    end if call.self_closed else end + len(self.invoke_end_token) :
                ]
                self._open = None
                self.current_tool_id += 1
                self.current_tool_name_sent = False

            # No more invoke blocks found
            return StreamingParseResult(normal_text="", calls=all_calls)

        except Exception as e:
            logger.error(f"Error in parse_streaming_increment: {e}")
            self._open = None
            return StreamingParseResult(normal_text=current_text)

    def _read_on(self, call: _OpenCall, text: str, end: Optional[int]) -> str:
        """
        What comes next of the arguments, as JSON: all that no later chunk can change.

        ``end``: where the call ends in ``text``, None while that is still to come.
        """
        limit = len(text) if end is None else end
        if call.direct is None:
            first = re.compile(r"\S").search(text, call.at, limit)
            if first is None:
                return ""
            call.direct = first.group() == "{"
            if call.direct:
                call.at = first.start()
        if call.direct:
            # It is JSON already. A blank at its end may be the last of it, and not a part.
            to = limit if end is not None else self._before(self.invoke_end_token, text, call.at)
            written = text[call.at : to].rstrip()
            call.at += len(written)
            call.begun = call.begun or bool(written)
            return written

        written = ""
        while True:
            if call.value is None:
                head = re.compile(self.parameter_head_regex).search(text, call.at, limit)
                if head is None:
                    break
                call.open_parameter(head.group(1), head.group(2) == "true", head.end())

            to = text.find(self.parameter_end_token, call.at, limit)
            is_tagged = to >= 0
            is_whole = is_tagged or end is not None
            if not is_tagged:
                to = limit if is_whole else self._before(self.parameter_end_token, text, call.at)

            is_new = call.at == call.value if call.json is None else not call.json.sent
            if call.json is None:
                more = json.dumps(text[call.at : to], ensure_ascii=False)[1:-1]
                call.at = to
                more = ('"' if is_new and (more or is_whole) else "") + more
                more += '"' if is_whole else ""
            elif is_whole:
                value = self._json_value(text[call.value : to])
                more = json.dumps(value, ensure_ascii=False)[call.json.sent :]
            else:
                more = call.json.more(text, to)
                call.at = call.json.at

            if more:
                if is_new:
                    key = json.dumps(call.key, ensure_ascii=False)
                    written += f"{', ' if call.begun else '{'}{key}: "
                written += more
                call.begun = True
            if not is_whole:
                break
            call.value = None
            call.at = to + (len(self.parameter_end_token) if is_tagged else 0)

        if end is not None:
            written += "}" if call.begun else "{}"
        return written

    def _begins_a_block(self, text: str) -> int:
        """How many characters at the end of ``text`` may be the beginning of "blank line, block of calls"."""
        lead = "\n\n" + self.bot_token
        for n in range(min(len(text), len(lead) - 1), 0, -1):
            if lead.startswith(text[-n:]):
                return n
        return 0

    def _before(self, token: str, text: str, start: int) -> int:
        """Where the end tag ``token`` may have begun at the end of ``text``, else the end of it."""
        tail = text[max(start, len(text) - len(token)) :]
        return len(text) - self._ends_with_partial_token(tail, token)

    def structure_info(self) -> _GetInfoFunc:
        return lambda name: StructureInfo(
            begin=f'<｜DSML｜invoke name="{name}">',
            end="</｜DSML｜invoke>",
            trigger="<｜DSML｜invoke",
        )

    def get_structural_tag_name(self) -> str:
        return "deepseek_v3_2"
