# SPDX-License-Identifier: Apache-2.0
"""A call of DeepSeek's with a long argument, in a stream of thousands of chunks. With every chunk the reader took the whole call apart anew, wrote all of its arguments out as JSON and compared them a character at a time with what they
had been: 3.5 ms a chunk at 40 KB, 36 s together. It runs in the thread that hands out every answer of the server, so all of them waited: next to one call of 160 KB, or three of 40, five others went at half their speed.

It reads on from where it stopped now, and sends what no later chunk can change. What arrives is what arrived.

A forced call (``tool_choice``: "required" or a name) is JSON without tags, of any model, and has a reader of its own that did the same: 5.7 s for 10 KB."""

from __future__ import annotations

import json
import random
import types

import pytest

from flliper.srt.entrypoints.openai.protocol import Function, Tool
from flliper.srt.function_call import base_format_detector, deepseekv32_detector, growing_json
from flliper.srt.function_call.deepseekv4_detector import DeepSeekV4Detector
from flliper.srt.function_call.deepseekv32_detector import DeepSeekV32Detector
from flliper.srt.function_call.deepseekv41_detector import DeepSeekV41Detector
from flliper.srt.function_call.json_array_parser import JsonArrayParser
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

TOOLS = [Tool(type="function", function=Function(name=n, parameters={"type": "object"})) for n in ("write", "check")]
FILE = 'def f(x):\n    return {"a": [x, "b\\\\c"], "d": \'{\'}  # "quoted" {brace} <｜ </\n'
D = "｜DSML｜"
#: a reader, what stands between the marker and the name of a tag, the name of the block
READERS = {"V4.1": (DeepSeekV41Detector, " ", " calls"), "V4": (DeepSeekV4Detector, "", "tool_calls"), "V3.2": (DeepSeekV32Detector, "", "function_calls")}
SCRAPS = ['"', "\\", "{", "}", "[", "]", "\n", " ", "a", "ö", "<", "</", "｜", ", ", ": ", "parameter", "invoke", "\t", "1", "x" * 40, "</｜DSML", "e"]


def said(r, n):
    return "".join(r.choice(SCRAPS) for _ in range(r.randrange(n)))


def value(r, deep=0):
    kind = r.randrange(7 if deep < 3 else 4)
    if kind < 4:
        return [None, True, r.choice([-1.5, 7, 1e20, 0]), said(r, 14)][kind]
    return [value(r, deep + 1) for _ in range(r.randrange(5))] if kind < 6 else {said(r, 5): value(r, deep + 1) for _ in range(r.randrange(5))}


def written(name, arguments, space=" ", r=None):
    """A call as the model writes it: parameters in tags. (``r``: now and then one JSON object instead, a tag that closes itself, other JSON for the same)"""
    r = r or types.SimpleNamespace(random=lambda: 1, choice=lambda of: of[0])
    if r.random() < 0.15:
        return f'<{D}{space}invoke name="{name}">\n{json.dumps(arguments, ensure_ascii=r.random() < 0.5)}\n</{D}{space}invoke>'
    if not arguments and r.random() < 0.5:
        return f'<{D}{space}invoke name="{name}"/>'
    tags = [f'<{D}{space}parameter name="{k}" string="{"true" if isinstance(v, str) else "false"}">' + (v if isinstance(v, str) else json.dumps(v, ensure_ascii=r.random() < 0.5, indent=r.choice([None, None, 1])))
            + f"</{D}{space}parameter>" for k, v in arguments.items()]
    return f'<{D}{space}invoke name="{name}">\n' + "\n".join(tags) + f"\n</{D}{space}invoke>"


def forced(calls, keys=("name", "parameters"), r=None):
    """Forced calls as the grammar lets a model write them."""
    how = {"ensure_ascii": r.random() < 0.5, "indent": r.choice([None, None, 1])} if r else {}
    return json.dumps([{k: name if k == "name" else arguments for k in keys} for name, arguments in calls], **how)


def some_calls(r):
    return [[r.choice(["write", "check"]), {f"p{i}": value(r) if r.random() < 0.5 else said(r, 30) for i in range(r.randrange(4))}] for _ in range(r.randrange(1, 4))]


def pieces_of(text, r):
    at = 0
    while at < len(text):
        to = at + r.choice([1, 2, 3, 4, 7, 15, 60, 10**6])
        yield text[at:to]
        at = to


def read(reader, pieces, look=lambda reader: None):
    beside, calls = "", {}
    for piece in pieces:
        got = reader.parse_streaming_increment(piece, TOOLS)
        beside += got.normal_text or ""
        for c in got.calls:
            of = calls.setdefault(c.tool_index, ["", ""])
            of[0], of[1] = of[0] + (c.name or ""), of[1] + (c.parameters or "")
        look(reader)
    return beside, [[n, json.loads(a)] for n, a in calls.values()]


@pytest.mark.parametrize("form", READERS)
def test_any_calls_in_any_pieces(form):
    new, space, block = READERS[form]
    for seed in range(400):
        r = random.Random(seed)
        calls = some_calls(r)
        text = "I look.\n\n" * r.randrange(2) + f"<{D}{block}>\n" + "\n".join(written(n, a, space, r) for n, a in calls) + f"\n</{D}{block}>"
        beside, got = read(new(), pieces_of(text, r))
        assert got == calls, seed
        if form == "V4.1":                                                               # (the older two lose what comes in one piece with a call, as ever)
            assert beside.strip() == ("I look." if text[0] == "I" else ""), seed


@pytest.mark.parametrize("keys", [("name", "parameters"), ("name", "arguments"), ("parameters", "name")], ids="-".join)
def test_any_forced_calls_in_any_pieces(keys):
    """Also when the end of one and the whole of the next come in one piece, and nothing behind them that would ask the reader once more."""
    for seed in range(400):
        r = random.Random(seed)
        calls = some_calls(r)
        assert read(JsonArrayParser(), pieces_of(forced(calls, keys, r), r))[1] == calls, seed


@pytest.mark.parametrize("step", [1, 3, 8])
@pytest.mark.parametrize("form", ["tags", "forced"])
def test_an_answer_can_be_cut_off_at_any_place(form, step):
    """What was sent, and what closes it there (``prev_tool_call_arr``, the chat route sends the rest of it at the end of a stream): valid, a beginning of the whole, and never taken back."""
    whole = {"path": "a.py", "edits": [{"old": "a, b", "new": "c"}, [1, 2.5, [3, "}"]], {}], "n": 12, "text": FILE}
    sent = [""]

    def look(reader):
        if not reader.prev_tool_call_arr:
            return
        now, stands = reader.streamed_args_for_tool[0], reader.prev_tool_call_arr[0]["arguments"]
        stands = stands if isinstance(stands, str) else json.dumps(stands, ensure_ascii=False)       # (as the chat route does it)
        assert now.startswith(sent[-1]) and stands.startswith(now)
        sent.append(now)
        got = json.loads(stands)
        assert list(got) == list(whole)[: len(got)] and FILE.startswith(got.get("text", ""))
        for k, v in list(got.items())[:-1]:
            assert v == whole[k]

    reader, text = (DeepSeekV41Detector(), f"<{D} calls>\n" + written("write", whole) + f"\n</{D} calls>") if form == "tags" else (JsonArrayParser(), forced([["write", whole]]))
    assert read(reader, [text[i : i + step] for i in range(0, len(text), step)], look)[1] == [["write", whole]]
    assert len(set(sent)) > (len(FILE) // step // 2 if form == "tags" else min(12, len(FILE) // step // 2)), "it comes as it is written, not at the end (a text in tags with every chunk, JSON whenever an eighth is new)"


@pytest.mark.parametrize("step", range(1, 8))
@pytest.mark.parametrize("whole", [[{"old": 'say "x", \\ [' + str(i), "new": "a, }b"} for i in range(60)], [{"path": "a.py", "new": FILE * 30}], {"text": "ä\\u00e4 😀" * 300}], ids=["many", "one_long", "a_text"])
def test_a_list_comes_as_it_is_written(whole, step):
    """Before its end is there, all but the last eighth of it, also of a long text that stands in it. Commas, brackets and quotes in a text are none of the list's own"""
    text = f"<{D} calls>\n" + written("write", {"edits": whole}).replace("😀", "\\ud83d\\ude00")
    text = text[: text.index(f"</{D} parameter>") - 1]
    reader = DeepSeekV41Detector()
    for i in range(0, len(text), step):
        reader.parse_streaming_increment(text[i : i + step], TOOLS)
    came, is_all = json.dumps(json.loads(reader.prev_tool_call_arr[0]["arguments"])["edits"], ensure_ascii=False), json.dumps(whole, ensure_ascii=False)
    same = next((i for i in range(len(is_all)) if came[i : i + 1] != is_all[i]), len(is_all))
    assert not came[same:].strip('"]}') and same >= len(is_all) * 7 // 8 - 30


@pytest.mark.parametrize("form", ["tags", "forced"])
@pytest.mark.parametrize("arguments, times", [
    ({"path": "a.py", "text": FILE * 100}, 2), ({"edits": [{"old": FILE * 2, "new": "x"}] * 40}, 30), ({"rows": list(range(6000))}, 30),
], ids=["text", "edits", "numbers"])
def test_what_was_read_is_not_read_again(monkeypatch, arguments, times, form):
    """All that is parsed and written out on the way, against the length of the call: a few times that, however many chunks there are. And it is parsed only where it is JSON."""
    work = [0]

    def loads(text):
        work[0] += len(text)
        try:
            return json.loads(text)
        except ValueError:
            pytest.fail(f"no JSON: ...{text[-60:]}")

    def dumps(of, **kw):
        out = json.dumps(of, **kw)
        work[0] += len(out)
        return out

    def partly(text, flags):
        work[0] += len(text)
        return real(text, flags)

    real = base_format_detector._partial_json_loads
    monkeypatch.setattr(base_format_detector, "_partial_json_loads", partly)
    for module in (deepseekv32_detector, growing_json):
        monkeypatch.setattr(module, "json", types.SimpleNamespace(dumps=dumps, loads=loads))
    monkeypatch.setattr(DeepSeekV32Detector, "_parse_parameters_from_xml", lambda *_a: pytest.fail("the call was taken apart as a whole"))
    reader, text = (DeepSeekV41Detector(), f"<{D} calls>\n" + written("write", arguments) + f"\n</{D} calls>") if form == "tags" else (JsonArrayParser(), forced([["write", arguments], ["check", {}]]))
    got = read(reader, [text[i : i + 4] for i in range(0, len(text), 4)])[1]
    assert got == [["write", arguments]] + [["check", {}]] * (form == "forced")
    assert work[0] < (times + 32) * len(text), work[0] / len(text)
