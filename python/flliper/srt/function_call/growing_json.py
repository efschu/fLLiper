import json
import re

# What counts on the way through a JSON value: an escaped character, a quote, a bracket, a comma, a colon.
_MARKS = re.compile(r'\\.|["\[\]{},:]', re.DOTALL)
_OPEN_ESCAPE = re.compile(r"\\u[0-9a-fA-F]{0,3}")


class GrowingJson:
    """
    A JSON value on its way, written out as ``json.dumps`` writes the whole of it: :meth:`more` gives what is
    new, as far as no later chunk can change it, and ``json.dumps(whole)[sent:]`` is the rest. Offsets are
    those of the text it stands in, which may grow behind the value and does not change before it.

    It is read once, whatever the chunks are. Written out it is as if it ended behind its last whole element,
    or inside the text it stands in: that is done when it has grown by an eighth, or by 2 KB, and not with
    every chunk.
    """

    def __init__(self, start: int):
        self.start = start
        self.at = start  # read up to here
        self.is_over = False  # its brackets are closed again
        self.sent = 0  # how much of what is written out has been given away
        self.ending = ""  # what closes that
        self._closing = ""  # what closes the brackets that are open, the innermost first
        self._quoted = False  # inside a string ...
        self._is_value = True  # ... that is a value and no key
        self._mark = ""  # the last mark outside of the strings
        self._escape = start  # the last escaped character
        self._comma, self._comma_closing = start, ""  # the last comma, and what closed the brackets there
        self._weighed = 0  # how long it was when it was last written out

    def more(self, text: str, to: int) -> str:
        """What is new of it in ``text[: to]``."""
        if not self.is_over:
            self._read(text, to)
        cut, ending = self._comma, self._comma_closing
        if self._quoted and self._is_value:
            cut, ending = self.at, '"' + self._closing
            if _OPEN_ESCAPE.fullmatch(text, self._escape, cut):
                cut = self._escape

        length = cut - self.start
        if length - self._weighed < max(1, min(2048, self._weighed // 8)):
            return ""
        self._weighed = length
        try:
            value = json.loads(text[self.start : cut] + ending)
        except ValueError:
            return ""
        written = json.dumps(value, ensure_ascii=False)
        written = written[: len(written) - len(ending)]
        # (the first half of a character that JSON writes as two: the other one is still to come)
        if len(written) <= self.sent or "\ud800" <= written[-1] <= "\udbff":
            return ""
        new, self.sent, self.ending = written[self.sent :], len(written), ending
        return new

    def _read(self, text: str, to: int):
        at = self.at
        for mark in _MARKS.finditer(text, at, to):
            at, ch = mark.end(), mark[0]
            if ch == '"':
                if not self._quoted:
                    self._is_value = self._mark == ":" or self._closing[:1] != "}"
                self._quoted = not self._quoted
            elif ch[0] == "\\":
                self._escape = mark.start()
            elif not self._quoted:
                self._mark = ch
                if ch in "[{":
                    self._closing = ("]" if ch == "[" else "}") + self._closing
                elif ch in "]}":
                    self._closing = self._closing[1:]
                    if not self._closing:
                        self.at, self.is_over = at, True
                        return
                elif ch == "," and self._closing:
                    self._comma, self._comma_closing = mark.start(), self._closing
        # (a backslash at the very end: the character it belongs to is still to come)
        self.at = to - 1 if at < to and text[to - 1] == "\\" else to
