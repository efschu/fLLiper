from typing import List, Optional

from flliper.srt.entrypoints.openai.protocol import Tool
from flliper.srt.function_call.core_types import StreamingParseResult
from flliper.srt.function_call.deepseekv4_detector import DeepSeekV4Detector

_DSML = "｜DSML｜"


def _spaced(text: str) -> str:
    """V4's pattern with V4.1's tag names: ``<｜DSML｜ invoke``, ``<｜DSML｜ parameter``."""
    return text.replace(_DSML + "invoke", _DSML + " invoke").replace(
        _DSML + "parameter", _DSML + " parameter"
    )


class DeepSeekV41Detector(DeepSeekV4Detector):
    """
    Detector for DeepSeek V4.1 model function call format: V4's, with tag names that
    begin with a space and the block called ``calls``.

    ```
    <｜DSML｜ calls>
    <｜DSML｜ invoke name="get_weather">
    <｜DSML｜ parameter name="city" string="true">Berlin</｜DSML｜ parameter>
    </｜DSML｜ invoke>
    </｜DSML｜ calls>
    ```

    Reference: encoding/encoding.py of the model's repository
    """

    def __init__(self):
        super().__init__()
        self.bot_token = f"<{_DSML} calls>"
        self.eot_token = f"</{_DSML} calls>"
        self.function_calls_regex = rf"<{_DSML} calls>(.*?)</{_DSML} calls>"
        self.invoke_end_token = _spaced(self.invoke_end_token)
        self.invoke_head_regex = _spaced(self.invoke_head_regex)
        self.invoke_regex = _spaced(self.invoke_regex)
        self.parameter_head_regex = _spaced(self.parameter_head_regex)
        self.parameter_end_token = _spaced(self.parameter_end_token)
        self.parameter_regex = _spaced(self.parameter_regex)

    def has_tool_call(self, text: str) -> bool:
        return self.bot_token in text or f"<{_DSML} invoke" in text

    def parse_streaming_increment(
        self, new_text: str, tools: List[Tool]
    ) -> StreamingParseResult:
        # What the model says before its first call may arrive in one piece with the
        # call (a speculative round yields several tokens): it is text, not a part of it.
        if self.current_tool_id != -1:
            return super().parse_streaming_increment(new_text, tools)
        text = self._buffer + new_text
        at = text.find(self.bot_token)
        if at <= 0:
            return super().parse_streaming_increment(new_text, tools)
        self._buffer = ""
        rest = super().parse_streaming_increment(text[at:], tools)
        return StreamingParseResult(
            normal_text=text[:at].removesuffix("\n\n") + (rest.normal_text or ""),
            calls=rest.calls,
        )

    def get_structural_tag_name(self) -> Optional[str]:
        # xgrammar's "deepseek_v4" writes V4's tag names
        return None

    def supports_structural_tag(self) -> bool:
        # Neither does a tag around a JSON body: the names it would write (V3.2's) are not
        # read back here, and this model writes its parameters as tags of their own. A
        # forced call is constrained to JSON instead, as for every format without tags; a
        # free one is not constrained, "strict" or not.
        return False
