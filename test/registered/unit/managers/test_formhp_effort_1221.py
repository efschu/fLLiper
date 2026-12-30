"""The reasoning effort a chat
request sent and the one the model was given -- per request in FORMHP-REQ-DONE (effort=<sent>-><given>) and counted per given level in
/v1/loads (effort_counts, missing = none sent; effort_pairs). Observation only.

Pinned: the note / take / count semantics; the Mistral tokenizer's wrapper notes what it maps (xhigh -> max) and the default for a
request without one; the line gets the field at its end (and none for a completions request); /v1/loads carries the counters (all /
effort) and not for another section. Mutant: the line without the field -- caught."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from flliper.srt import formhp_effort as FE
from flliper.srt.managers import tokenizer_manager as TM
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setattr(FE, "COUNTS", {})
    monkeypatch.setattr(FE, "PAIRS", {})
    FE.take()


def test_note_take_count():
    FE.note("xhigh", "max")
    assert FE.take() == ("xhigh", "max") and FE.take() is None              # taken once
    FE.count(("xhigh", "max"))
    FE.count(("low", "low"))
    FE.count(("-", "high"))                                                 # none sent: the model's default -> "missing"
    FE.count(None)                                                          # a completions request: not counted
    snap = FE.snapshot()
    assert snap["effort_counts"] == {"max": 1, "low": 1, "missing": 1}
    assert snap["effort_pairs"] == {"xhigh->max": 1, "low->low": 1, "-->high": 1}
    assert FE.field(("xhigh", "max")) == "effort=xhigh->max" and FE.field(None) == ""


class FakeMistralCommonTokenizer:
    """The attributes patch_mistral_common_tokenizer reads, the model's effort settings (low / high / max, default high)."""

    def __init__(self):
        self.calls = []
        rs = SimpleNamespace(values=[SimpleNamespace(value=v) for v in ("low", "high", "max")], default=SimpleNamespace(value="high"))
        self.tokenizer = SimpleNamespace(_instruct_request_normalizer=SimpleNamespace(_model_settings_builder=SimpleNamespace(reasoning_effort=rs)))
        self.chat_template = None

    def add_special_tokens(self, d, *a, **k):
        return 0

    def convert_tokens_to_ids(self, v):
        return 0

    def decode(self, *a, **k):
        return ""

    def batch_decode(self, *a, **k):
        return []

    def get_added_vocab(self):
        return {}

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append(dict(kwargs))
        return [1, 2, 3]


def test_the_mistral_wrapper_notes_sent_and_given(monkeypatch):
    """The decision 21.12.: no effort sent -> low, an unknown effort (xhigh / medium) -> low,
    a known one (low / high / max) as sent."""
    from flliper.srt.utils.hf_transformers import mistral_utils as MU

    monkeypatch.delenv("FLLIPER_ML5_REASONING_DEFAULT", raising=False)
    monkeypatch.delenv("FLLIPER_ML5_REASONING_FOREIGN", raising=False)
    tok = MU.patch_mistral_common_tokenizer(FakeMistralCommonTokenizer())
    tok.apply_chat_template([{"role": "user", "content": "hi"}], reasoning_effort="xhigh")
    assert tok.calls[-1]["reasoning_effort"] == "low" and FE.take() == ("xhigh", "low")
    tok.apply_chat_template([{"role": "user", "content": "hi"}], reasoning_effort="medium")
    assert tok.calls[-1]["reasoning_effort"] == "low" and FE.take() == ("medium", "low")
    tok.apply_chat_template([{"role": "user", "content": "hi"}])
    assert tok.calls[-1]["reasoning_effort"] == "low"                       # none sent: low, not the model's high
    assert FE.take() == ("-", "low")
    for e in ("low", "high", "max"):                                        # a known effort is honoured as sent
        tok.apply_chat_template([{"role": "user", "content": "hi"}], reasoning_effort=e)
        assert tok.calls[-1]["reasoning_effort"] == e and FE.take() == (e, e)


def test_the_old_mapping_stays_reachable(monkeypatch):
    """FLLIPER_ML5_REASONING_DEFAULT=model / FOREIGN=nearest: the model's own default and the nearest-rank mapping (mutant guard:
    the new default must come from the switch, not be hard-wired)."""
    from flliper.srt.utils.hf_transformers import mistral_utils as MU

    monkeypatch.setenv("FLLIPER_ML5_REASONING_DEFAULT", "model")
    monkeypatch.setenv("FLLIPER_ML5_REASONING_FOREIGN", "nearest")
    tok = MU.patch_mistral_common_tokenizer(FakeMistralCommonTokenizer())
    tok.apply_chat_template([{"role": "user", "content": "hi"}], reasoning_effort="xhigh")
    assert tok.calls[-1]["reasoning_effort"] == "max" and FE.take() == ("xhigh", "max")
    tok.apply_chat_template([{"role": "user", "content": "hi"}])
    assert "reasoning_effort" not in tok.calls[-1] and FE.take() == ("-", "high")


def test_the_request_line_ends_with_the_effort():
    meta = {"prompt_tokens": 100, "cached_tokens": 50, "completion_tokens": 20, "finish_reason": {"type": "stop"}}
    ln = TM._formhp_req_done_line("r1", meta, 0.2, 1.0, 64, ("xhigh", "max"))
    assert ln.startswith("FORMHP-REQ-DONE rid=r1 pp=100") and ln.endswith("end=stop effort=xhigh->max"), ln
    plain = TM._formhp_req_done_line("r2", meta, 0.2, 1.0, 64)
    assert plain.endswith("end=stop") and "effort=" not in plain


def _drive(coro):
    """The handler's coroutine to its end without an event loop (it awaits only the fake below; the test box allows no loop's socketpair)."""
    try:
        coro.send(None)
    except StopIteration as stop:
        return stop.value
    raise RuntimeError("the handler awaited something real")


def test_v1_loads_carries_the_counters():
    from flliper.srt.entrypoints import v1_loads as VL

    FE.count(("low", "low"))

    class FakeTM:
        """The scheduler's loads: unknown sections refused (the real one raised -> HTTP 500 on ?include=effort)."""

        calls = []

        async def get_loads(self, include=None, dp_rank=None):
            FakeTM.calls.append(include)
            if include and any(x not in ("core", "memory", "spec", "lora", "disagg", "queues", "all") for x in include):
                raise ValueError(f"unknown section in {include}")
            return []

    out = _drive(VL.get_loads(dp_rank=None, include=None, format=None, tokenizer_manager=FakeTM()))
    assert out["effort_counts"] == {"low": 1} and out["effort_pairs"] == {"low->low": 1}
    out2 = _drive(VL.get_loads(dp_rank=None, include="effort", format=None, tokenizer_manager=FakeTM()))
    assert out2["effort_counts"] == {"low": 1}
    out3 = _drive(VL.get_loads(dp_rank=None, include="core", format=None, tokenizer_manager=FakeTM()))
    assert "effort_counts" not in out3
    out4 = _drive(VL.get_loads(dp_rank=None, include="core,effort", format=None, tokenizer_manager=FakeTM()))
    assert out4["effort_counts"] == {"low": 1}
    assert ["core"] in FakeTM.calls and not any(c and "effort" in c for c in FakeTM.calls)     # never handed to the scheduler
    n = len(FakeTM.calls)
    _drive(VL.get_loads(dp_rank=None, include="effort", format=None, tokenizer_manager=FakeTM()))
    assert len(FakeTM.calls) == n                                                              # effort alone: no scheduler round
