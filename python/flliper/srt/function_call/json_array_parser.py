import re
from typing import List, Optional

from flliper.srt.entrypoints.openai.protocol import Tool
from flliper.srt.function_call.base_format_detector import BaseFormatDetector
from flliper.srt.function_call.core_types import StreamingParseResult, ToolCallItem
from flliper.srt.function_call.growing_json import GrowingJson

# A call as far as its arguments, in the order that is asked for. (The base class reads any other.)
_UP_TO_ARGUMENTS = re.compile(
    r'[^{]*\{\s*"name"\s*:\s*"(?:[^"\\]|\\.)*"\s*,\s*"(?:parameters|arguments)"\s*:\s*(?=\{)'
)


class JsonArrayParser(BaseFormatDetector):
    """
    Parser for JSON array tool calls when JSON schema constraints are active.

    This parser is used when tool_choice="required" or a specific tool is named,
    bypassing model-specific parsers in favor of direct JSON array parsing.
    """

    def __init__(self):
        super().__init__()
        # Configure for JSON array parsing
        self.bot_token = "["
        self.eot_token = "]"
        self.tool_call_separator = ","
        # The arguments of the call that is open, once they have begun
        self._arguments: Optional[GrowingJson] = None

    def has_tool_call(self, text: str) -> bool:
        """
        Check if the given text contains a JSON tool call (array or single object).
        """
        return "[" in text or "{" in text

    def detect_and_parse(self, text: str, tools: List[Tool]) -> StreamingParseResult:
        """
        Parse JSON tool calls using the base class implementation.
        """
        raise NotImplementedError(
            "Detect and parse not supported for JSON schema constraints."
        )

    def parse_streaming_increment(
        self, new_text: str, tools: List[Tool]
    ) -> StreamingParseResult:
        """
        Streaming incremental parsing with tool validation: all that has come, be it the end of a call and
        the whole of the next.

        The base class takes a call apart anew with every chunk. Here it reads the name and the end of one;
        the arguments between them are read on from where the last chunk stopped.
        """
        self._buffer += new_text
        normal_text, calls = "", []
        while True:
            stands = (self.current_tool_id, self.current_tool_name_sent)
            if self._arguments is None and self.current_tool_name_sent:
                head = _UP_TO_ARGUMENTS.match(self._buffer)
                self._arguments = GrowingJson(head.end()) if head else None
            if self._arguments is not None:
                calls += self._more_arguments(self._arguments, self.current_tool_id)
                if not self._arguments.is_over:
                    break

            result = super().parse_streaming_increment("", tools)
            normal_text += result.normal_text
            calls += [call for call in result.calls if call.name or call.parameters]
            if not self.current_tool_name_sent:
                self._arguments = None
            if stands == (self.current_tool_id, self.current_tool_name_sent):
                break
        return StreamingParseResult(normal_text=normal_text, calls=calls)

    def _more_arguments(self, arguments: GrowingJson, tool_id: int) -> List[ToolCallItem]:
        more = arguments.more(self._buffer, len(self._buffer))
        self.streamed_args_for_tool[tool_id] += more
        while len(self.prev_tool_call_arr) <= tool_id:
            self.prev_tool_call_arr.append({})
        # (what the arguments are if the answer is cut off here)
        self.prev_tool_call_arr[tool_id]["arguments"] = (
            self.streamed_args_for_tool[tool_id] + arguments.ending
        ) or "{}"
        return [ToolCallItem(tool_index=tool_id, parameters=more)] if more else []

    def structure_info(self) -> callable:
        """
        Return a function that creates StructureInfo for constrained generation.
        This is not used for JSON schema constraints as they are handled
        by the constraint backends directly.
        """
        raise NotImplementedError("structure_info not used for JSON schema constraints")
