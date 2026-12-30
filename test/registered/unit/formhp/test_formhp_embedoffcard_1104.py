# SPDX-License-Identifier: Apache-2.0
"""formhp-embedoffcard-1104 (D1): the Form B host's embed_tokens module is BUILT on meta when the plan took its table
off the card -- the 1.184 GiB table is never cut on the card. CPU only, fakes (the tag-pool behaviour on a card: test_formhp_embedoffcard_gpu_1104.py).

Before: the build cut the table on the card inside the memory saver's live 'weights' tag pool, the seam freed it, torch kept the 1214 MiB segment
reserved for the whole boot (the model-level hc mixer's two 6553600-B weights split its front) -- every NVFP4 boot since 02.11., the plan's
~9.6 expert slots never arrived. Pinned here:
  * the real builder builds the module under meta exactly when the seam will move the table (plan cut, switch on, host world, a card, not a probe);
    the placeholder lands on the device the build would have used; the checkpoint rows go into the host table; the gather equals F.embedding;
  * NOT on meta: the plan kept the table / no plan, the switch FLLIPER_FORMHP_EMBED_HOST_META_BUILD=0, an MTP / nextn build, a probe build (ambient meta),
    no card; a true probe build is still a probe for the facts;
  * a plan cut the runtime cannot follow (tp 2) still aborts -- a meta module never runs;
  * the FEATURE-EFFECT line: OK with no table-sized pinned segment, HARM with the 230br snapshot's segment.
"""

from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ["TRITON_INTERPRET"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from flliper.srt import formhp_embed_host as eh  # noqa: E402
from flliper.srt import formhp_heads as hh  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

from test_formhp_embedhost_1102 import _FakeEmbed  # noqa: E402  -- the pieces of VocabParallelEmbedding the swap touches


@pytest.fixture(autouse=True)
def _state(tmp_path, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_EMBED_HOST_MARKER", str(tmp_path / "embed-host-off.json"))
    monkeypatch.delenv("FLLIPER_FORMHP_EMBED_HOST_RETRY", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_EMBED_HOST_META_BUILD", raising=False)
    eh.reset_for_tests()
    yield
    eh.reset_for_tests()


class _Cfg:
    vocab_size, hidden_size, tie_word_embeddings = 70, 32, False


def _stub_self(nextn=False):
    return types.SimpleNamespace(pp_group=types.SimpleNamespace(is_first_rank=True), _defer_embed=False, _embed_quant_config=None, is_nextn=nextn)


def _world(monkeypatch, *, plan=True, built=None, tp=1):
    """The real builder with the fake module; ``built`` collects the device each fake's weight was cut on."""
    from flliper.srt.models import qwen4_exp as q4

    def _mk(*a, **k):
        m = _FakeEmbed(rows=70, hidden=32, tp=tp)
        if built is not None:
            built.append(m.weight.device.type)
        return m

    monkeypatch.setattr(q4, "VocabParallelEmbedding", _mk)
    monkeypatch.setattr(q4, "skip_on_worker", lambda *a, **k: None)
    monkeypatch.setattr(q4, "is_dp_attention_enabled", lambda: False)
    monkeypatch.setattr(q4, "vocab_is_unsharded", lambda: True)
    monkeypatch.setattr(hh, "host_only_heads_enabled", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(eh, "_alloc_host", lambda rows, hidden, dtype: torch.empty((rows, hidden), dtype=dtype, device="cpu"))
    if plan is not None:
        eh._PLAN.update(decided=plan, nbytes=70 * 32 * 2 if plan else 0, reason="", facts={})
    return q4


def test_the_real_builder_builds_on_meta_when_the_plan_took_the_table_off_the_card(monkeypatch, caplog):
    built = []
    q4 = _world(monkeypatch, built=built)
    with caplog.at_level("INFO"):
        emb = q4.Qwen4ExpModel._build_embed_tokens(_stub_self(), _Cfg(), None, "model.language_model")
    assert built == ["meta"]                                    # the table was never cut on any real device
    assert emb._embed_host_build_device.type == "cpu"           # the ambient device (here the CPU default; on the host the loader's cuda)
    assert emb.weight.device.type == "cpu" and tuple(emb.weight.shape) == (1, 32)  # the placeholder where the build would have put the table
    assert tuple(emb._embed_host.shape) == (70, 32) and emb._embed_host.device.type == "cpu"
    assert emb._embed_host_meta_built is True and eh._CALLS[-1][1] == "installed"
    msgs = [r.getMessage() for r in caplog.records]
    assert any("meta build:" in m for m in msgs) and any("built on meta, never on the card" in m for m in msgs)
    ckpt = torch.randn(64, 32).to(torch.bfloat16)
    emb.weight.weight_loader(emb.weight, ckpt)
    ids = torch.tensor([[0, 5, 63], [3, 3, 69]])
    assert torch.equal(emb(ids).view(torch.int16), F.embedding(ids, emb._embed_host.data).view(torch.int16))
    assert torch.equal(emb._embed_host.data[:64].view(torch.int16), ckpt.view(torch.int16))


@pytest.mark.parametrize("case", ["plan_kept", "no_plan", "switch_off", "mtp", "nextn", "probe", "no_card"])
def test_where_the_build_stays_as_before(monkeypatch, case):
    built = []
    q4 = _world(monkeypatch, built=built, plan={"plan_kept": False, "no_plan": None}.get(case, True))
    name, stub = "model.language_model", _stub_self()
    if case == "switch_off":
        monkeypatch.setenv("FLLIPER_FORMHP_EMBED_HOST_META_BUILD", "0")
    if case == "mtp":
        name = "mtp.embed_tokens"
    if case == "nextn":
        stub = _stub_self(nextn=True)
    if case == "no_card":
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert eh._meta_build_wanted() is not None or case in ("mtp", "nextn", "probe")
    if case == "probe":
        # a probe: the ambient device is already meta -- the scope says so and records nothing
        with torch.device("meta"):
            with eh.build_scope(name) as st:
                pass
        assert st["device"] is None and "probe" in st["why_not"]
        return
    if case == "no_card":
        with pytest.raises(eh.FormhpEmbedHostAbort):  # plan cut + no card: the seam aborts as before (nothing silent)
            q4.Qwen4ExpModel._build_embed_tokens(stub, _Cfg(), None, name)
        assert built == ["cpu"]
        return
    emb = q4.Qwen4ExpModel._build_embed_tokens(stub, _Cfg(), None, name)
    assert built == ["cpu"] and getattr(emb, "_embed_host_build_device", None) is None


def test_a_true_probe_build_is_still_a_probe_for_the_facts():
    m = _FakeEmbed()
    m.weight = torch.nn.Parameter(torch.empty(70, 32, dtype=torch.bfloat16, device="meta"), requires_grad=False)
    assert eh.runtime_facts(m).meta is True and "meta build" in str(eh.reason_ineligible(m))
    m._embed_host_build_device = torch.device("cpu")  # the builder's mark: built on meta ON PURPOSE
    assert eh.runtime_facts(m).meta is False and eh.reason_ineligible(m) is None


def test_a_plan_cut_the_runtime_cannot_follow_still_aborts_under_the_meta_build(monkeypatch):
    built = []
    q4 = _world(monkeypatch, built=built, tp=2)
    with pytest.raises(eh.FormhpEmbedHostAbort, match="tp_size 2"):
        q4.Qwen4ExpModel._build_embed_tokens(_stub_self(), _Cfg(), None, "model.language_model")
    assert built == ["meta"]  # built on meta, then the hard stop: a meta module never runs


def _snap(*segs):
    return {"segments": [{"total_size": t, "active_size": a} for t, a in segs]}


def test_the_effect_line_is_ok_without_and_harm_with_the_table_sized_segment():
    emb = types.SimpleNamespace(_embed_host_gib=1271398400 / 2**30, _embed_host_meta_built=True)
    ok = eh.effect_after_load(emb, snapshot=_snap((20 << 20, 13107200), (1272971264, 1272971264)))
    assert "name=embed-host-offcard" in ok and "verdict=OK" in ok and "p50=0 " in ok and "build=meta" in ok
    # 230br after load: seg 1272971264, active 13107200 (the hc mixer's two blocks); the lm_head's own segment is fully active
    bad = eh.effect_after_load(types.SimpleNamespace(_embed_host_gib=1271398400 / 2**30, _embed_host_meta_built=False),
                               snapshot=_snap((1272971264, 13107200), (1272971264, 1271398400)))
    assert "verdict=HARM" in bad and "max=1202 " in bad and "build=card" in bad
    mib, n, big = eh.pinned_inactive(_snap((1272971264, 13107200), (100 << 20, 0), (128 << 20, 100 << 20)))
    assert n == 1 and round(mib) == 1202 and round(big) == 1202  # an empty segment (active 0) and a 28 MiB rest are not pins


def test_the_hook_runs_the_effect_line_after_the_load(monkeypatch):
    seen = []
    monkeypatch.setattr(eh, "effect_after_load", lambda emb, snapshot=None: seen.append(emb))
    placed = _FakeEmbed()
    placed._embed_host = torch.zeros(70, 32)
    eh._PLAN.update(decided=True, nbytes=1, reason="", facts={})
    inner = types.SimpleNamespace(embed_tokens=placed)
    eh.verify_after_load(types.SimpleNamespace(model=types.SimpleNamespace(model=inner), is_draft_worker=False, is_form_a_worker=False))
    assert seen == [placed]
