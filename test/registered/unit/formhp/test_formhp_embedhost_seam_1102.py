# SPDX-License-Identifier: Apache-2.0
"""formhp-embedhost-fix-1102: 230u / 230v ran the OOM at the arena on card 0 (1 MiB free) because the Form B plan deducted the 1.184 GiB embedding
table and the host never moved it. Cause: the committed ``Qwen4ExpModel._build_embed_tokens`` still said ``return VocabParallelEmbedding(...)`` -- the
seam (``formhp_embed_host.maybe_install``) sat BELOW that return, dead code (the repo's own test_no_unreachable_after_return named it:
"qwen4_exp.py:3020 in _build_embed_tokens() (unreachable after the return on line 2999)"). The unit tests only ever called ``maybe_install(force=True)``.
This file runs the REAL builder, pins that the seam is reachable, that a plan deduction without an installed table is a hard stop right after the load
(``verify_after_load``) and that the seam never takes a silent return after the plan's cut."""

from __future__ import annotations

import ast
import os
import types
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ["TRITON_INTERPRET"] = "1"

import pytest
import torch
import torch.nn as nn

from flliper.srt import formhp_embed_host as eh
from flliper.srt import formhp_heads as hh
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

QWEN4 = Path(__file__).resolve().parents[4] / "python" / "flliper" / "srt" / "models" / "qwen4_exp.py"


@pytest.fixture(autouse=True)
def _state(tmp_path, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_EMBED_HOST_MARKER", str(tmp_path / "embed-host-off.json"))
    monkeypatch.delenv("FLLIPER_FORMHP_EMBED_HOST_RETRY", raising=False)
    eh.reset_for_tests()
    yield
    eh.reset_for_tests()


def _builder_fn():
    tree = ast.parse(QWEN4.read_text())
    for cls in ast.walk(tree):
        if isinstance(cls, ast.ClassDef) and cls.name == "Qwen4ExpModel":
            for fn in cls.body:
                if isinstance(fn, ast.FunctionDef) and fn.name == "_build_embed_tokens":
                    return fn
    raise AssertionError("Qwen4ExpModel._build_embed_tokens not found")


def test_the_seam_in_the_real_builder_is_reachable():
    """no ``return`` before the statement that calls maybe_install (the committed tree had ``return VocabParallelEmbedding(`` above it)"""
    fn = _builder_fn()
    seam_i = next(i for i, st in enumerate(fn.body) if "maybe_install" in ast.unparse(st))
    for st in fn.body[:seam_i]:
        for node in ast.walk(st):
            if isinstance(node, ast.Return):
                # the early returns of the other worlds are inside ``if`` blocks; a top-level return above the seam is the defect
                assert node not in fn.body, f"unconditional return at line {node.lineno} above the embed seam (line {fn.body[seam_i].lineno})"
    assert isinstance(fn.body[-1], ast.Return) and ast.unparse(fn.body[-1].value) == "_embed"


class _Cfg:
    vocab_size, hidden_size, tie_word_embeddings = 70, 32, False


def _stub_self():
    return types.SimpleNamespace(pp_group=types.SimpleNamespace(is_first_rank=True), _defer_embed=False, _embed_quant_config=None)


def test_the_real_builder_installs_the_host_table_when_the_plan_took_it_off_the_card(monkeypatch, caplog):
    from flliper.srt.models import qwen4_exp as q4

    from test_formhp_embedhost_1102 import _FakeEmbed  # the pieces of VocabParallelEmbedding the swap touches

    monkeypatch.setattr(q4, "VocabParallelEmbedding", lambda *a, **k: _FakeEmbed(rows=70, hidden=32))
    monkeypatch.setattr(q4, "skip_on_worker", lambda *a, **k: None)
    monkeypatch.setattr(q4, "is_dp_attention_enabled", lambda: False)
    monkeypatch.setattr(q4, "vocab_is_unsharded", lambda: True)
    monkeypatch.setattr(hh, "host_only_heads_enabled", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(eh, "_alloc_host", lambda rows, hidden, dtype: torch.empty((rows, hidden), dtype=dtype))
    eh._PLAN.update(decided=True, nbytes=70 * 32 * 2, reason="", facts={})
    with caplog.at_level("INFO"):
        emb = q4.Qwen4ExpModel._build_embed_tokens(_stub_self(), _Cfg(), None, "model.language_model")
    assert getattr(emb, "_embed_host", None) is not None and tuple(emb.weight.shape) == (1, 32)
    assert any("seam reached" in r.getMessage() for r in caplog.records) and any("on:" in r.getMessage() for r in caplog.records)
    assert eh._CALLS and eh._CALLS[-1][1] == "installed"


def test_the_mtp_and_nextn_builds_keep_their_module(monkeypatch):
    from flliper.srt.models import qwen4_exp as q4

    from test_formhp_embedhost_1102 import _FakeEmbed

    built = []
    monkeypatch.setattr(q4, "VocabParallelEmbedding", lambda *a, **k: built.append(1) or _FakeEmbed(rows=70, hidden=32))
    monkeypatch.setattr(q4, "skip_on_worker", lambda *a, **k: None)
    monkeypatch.setattr(q4, "is_dp_attention_enabled", lambda: False)
    monkeypatch.setattr(q4, "vocab_is_unsharded", lambda: True)
    monkeypatch.setattr(hh, "host_only_heads_enabled", lambda: True)
    eh._PLAN.update(decided=True, nbytes=1, reason="", facts={})
    emb = q4.Qwen4ExpModel._build_embed_tokens(_stub_self(), _Cfg(), None, "mtp.embed_tokens")
    assert getattr(emb, "_embed_host", None) is None and emb.weight.shape[0] == 70 and not eh._CALLS


# ---------------------------------------------------------------------------------------------------------------------------
# verify_after_load: a plan cut without an installed table is a hard stop, never a run
# ---------------------------------------------------------------------------------------------------------------------------
def _runner(embed, *, draft=False, worker=False):
    inner = types.SimpleNamespace(embed_tokens=embed)
    return types.SimpleNamespace(model=types.SimpleNamespace(model=inner), is_draft_worker=draft, is_form_a_worker=worker)


def test_a_plan_cut_without_an_installed_table_aborts_after_the_load():
    from test_formhp_embedhost_1102 import _FakeEmbed

    eh._PLAN.update(decided=True, nbytes=1271398400, reason="", facts={"tp_size": 1})
    with pytest.raises(eh.FormhpEmbedHostAbort, match="still the resident") as ei:
        eh.verify_after_load(_runner(_FakeEmbed(rows=70, hidden=32)))
    assert "NONE (the seam was never reached)" in str(ei.value)  # the call log is in the message


def test_the_abort_names_the_seam_calls_when_there_were_some():
    from test_formhp_embedhost_1102 import _FakeEmbed

    eh._PLAN.update(decided=True, nbytes=1, reason="", facts={})
    eh._seam("model.language_model.embed_tokens", "stays resident (meta build (a probe))")
    with pytest.raises(eh.FormhpEmbedHostAbort, match="meta build"):
        eh.verify_after_load(_runner(_FakeEmbed()))


def test_nothing_to_verify_when_the_table_is_in_place_or_the_plan_kept_it_or_it_is_not_the_host():
    from test_formhp_embedhost_1102 import _FakeEmbed

    placed = _FakeEmbed()
    placed._embed_host = torch.zeros(70, 32)
    eh._PLAN.update(decided=True, nbytes=1, reason="", facts={})
    eh.verify_after_load(_runner(placed))  # in place: fine
    eh.verify_after_load(_runner(_FakeEmbed(), draft=True))  # the draft runner
    eh.verify_after_load(_runner(_FakeEmbed(), worker=True))  # a worker rank
    eh.verify_after_load(_runner(types.SimpleNamespace(weight=None)))  # an absent vocabulary module
    eh._PLAN.update(decided=False)
    eh.verify_after_load(_runner(_FakeEmbed()))  # the plan kept the post: nothing deducted
    eh._PLAN.update(decided=None)
    eh.verify_after_load(_runner(_FakeEmbed()))  # no plan ran here (a classic boot)


def test_the_hook_sits_between_the_load_and_the_heads_line_in_model_runner():
    src = (QWEN4.parents[1] / "model_executor" / "model_runner.py").read_text()
    i = src.index("_fehv.verify_after_load(self)")
    assert src.index("self.load_model()") < i < src.index("log_heads_line(self)", i)


def test_no_silent_classic_return_after_the_plans_cut(monkeypatch):
    from test_formhp_embedhost_1102 import _FakeEmbed

    monkeypatch.setattr(hh, "host_only_heads_enabled", lambda: False)
    eh._PLAN.update(decided=True, nbytes=1, reason="", facts={})
    with pytest.raises(eh.FormhpEmbedHostAbort, match="host_only_heads_enabled"):
        eh.maybe_install(_FakeEmbed(), "model.embed_tokens")
    eh.reset_for_tests()
    m = _FakeEmbed()
    assert eh.maybe_install(m, "model.embed_tokens") is m  # no plan: a classic boot, nothing said, nothing changed


def test_the_host_table_is_cpu_even_under_a_default_device_context(monkeypatch):
    """formb230w: the model is built under torch.device(<cuda|meta>); the host table must still be a CPU tensor."""
    import torch

    from flliper.srt import formhp_embed_host as eh

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)  # no card here: pin_memory off, the device argument is what matters
    with torch.device("meta"):
        t = eh._alloc_host(4, 8, torch.bfloat16)
    assert t.device.type == "cpu" and tuple(t.shape) == (4, 8)
