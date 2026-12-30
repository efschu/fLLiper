# SPDX-License-Identifier: Apache-2.0
"""formhp-embedhost-1102: the Form B host's embed_tokens table lives in pinned host RAM, gathered by a UVA kernel. CPU only.

Pinned: the gather kernel equals F.embedding bit for bit (Triton interpreter: no card), an id outside the table writes zeros, the module swap
(placeholder on the card, the real table behind the module's own weight_loader, the quant method that gathers), the eligibility (quantised /
sharded / non-16-bit / meta / switch off stay resident), the plan side (embed_head_gib less the embedding under the same conditions, nothing
when the checkpoint is quantised, the head is not tied, or the switch is off) and the heads line.
"""

from __future__ import annotations

import json
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ["TRITON_INTERPRET"] = "1"  # the kernel on CPU tensors; set before the first kernel build

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

from flliper.srt import formhp_construct as fc
from flliper.srt import formhp_embed_host as eh
from flliper.srt import formhp_plan as fp
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

GIB = 1024.0**3


@pytest.fixture(autouse=True)
def _state(tmp_path, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_EMBED_HOST_MARKER", str(tmp_path / "embed-host-off.json"))
    monkeypatch.delenv("FLLIPER_FORMHP_EMBED_HOST_RETRY", raising=False)
    eh.reset_for_tests()
    yield
    eh.reset_for_tests()


def _bits(t):
    return t.view(torch.int16) if t.dtype in (torch.bfloat16, torch.float16) else t


def test_the_kernel_gathers_the_rows_bit_for_bit_and_zeroes_ids_outside_the_table():
    torch.manual_seed(0)
    rows, hidden = 1000, 300  # hidden is not a multiple of the block: the column mask
    table = torch.randn(rows, hidden).to(torch.bfloat16)
    ids = torch.randint(0, rows, (3, 5))
    ids[0, 0], ids[0, 1], ids[2, 4] = rows + 5, -1, rows - 1
    out = eh.gather_interpreted(table, ids, block_h=128)
    ref = F.embedding(ids.clamp(0, rows - 1), table)
    ref[0, 0] = 0
    ref[0, 1] = 0
    assert out.shape == (3, 5, hidden) and out.dtype == torch.bfloat16
    assert torch.equal(_bits(out), _bits(ref))
    assert torch.equal(_bits(out[2, 4]), _bits(table[rows - 1]))
    # the production width: 2560 = 2.5 blocks of 1024
    t2 = torch.randn(64, 2560).to(torch.bfloat16)
    i2 = torch.tensor([0, 63, 7, 7])
    assert torch.equal(_bits(eh.gather_interpreted(t2, i2)), _bits(F.embedding(i2, t2)))


def test_gather_on_cpu_ids_is_the_plain_embedding_and_keeps_the_shape():
    table = torch.randn(50, 16).to(torch.bfloat16)
    ids = torch.tensor([[1, 2], [49, 0]])
    assert torch.equal(_bits(eh.gather(table, ids)), _bits(F.embedding(ids, table)))
    assert eh.gather(table, torch.empty(0, dtype=torch.long)).shape == (0, 16)


class _FakeEmbed(nn.Module):
    """The pieces of VocabParallelEmbedding the swap touches: weight (+ attrs), weight_loader (tp 1: copy + zero-fill), quant method."""

    def __init__(self, rows=70, hidden=32, dtype=torch.bfloat16, tp=1, quant=None, org=64):
        super().__init__()
        from flliper.srt.layers.quantization.unquant import UnquantizedEmbeddingMethod

        self.tp_size = tp
        self.org_vocab_size = org
        self.vocab_partition_sizes = None
        self.quant_method = quant if quant is not None else UnquantizedEmbeddingMethod()
        w = Parameter_(torch.empty(rows, hidden, dtype=dtype))
        w.input_dim, w.output_dim, w.weight_loader = 1, 0, self.weight_loader
        self.register_parameter("weight", w)

    def weight_loader(self, param, loaded_weight):
        param[: loaded_weight.shape[0]].data.copy_(loaded_weight)
        param[loaded_weight.shape[0]:].data.fill_(0)

    def forward(self, ids):
        return self.quant_method.embedding(self, ids.long())


def Parameter_(t):
    return nn.Parameter(t, requires_grad=False)


def test_the_swap_loads_into_the_host_table_and_the_module_gathers_from_it():
    m = _FakeEmbed()
    eh.maybe_install(m, "model.embed_tokens", force=True)
    assert tuple(m.weight.shape) == (1, 32)                       # the card holds a one-row placeholder
    assert tuple(m._embed_host.shape) == (70, 32) and m._embed_host.dtype == torch.bfloat16
    assert "_embed_host" not in dict(m.named_parameters())         # not a registered parameter: device_loading_context leaves it alone
    ckpt = torch.randn(64, 32).to(torch.bfloat16)                  # the checkpoint has the 64 real rows, the module pads to 70
    m.weight.weight_loader(m.weight, ckpt)                          # what the model's load_weights calls
    assert torch.equal(_bits(m._embed_host.data[:64]), _bits(ckpt)) and float(m._embed_host.data[64:].float().abs().sum()) == 0.0
    ids = torch.tensor([[0, 5, 63], [3, 3, 69]])
    assert torch.equal(_bits(m(ids)), _bits(F.embedding(ids, m._embed_host.data)))
    m.quant_method.process_weights_after_loading(m)               # the loader's post-load call: the self-test (no card: the wiring only)
    assert m._embed_host is not None


@pytest.mark.parametrize("build,why", [
    (lambda: _FakeEmbed(tp=2), "tp_size"),
    (lambda: _FakeEmbed(dtype=torch.float32), "16-bit"),
    (lambda: _FakeEmbed(quant=object()), "quantised table"),
])
def test_what_the_swap_cannot_take_stays_resident(build, why):
    m = build()
    assert why in str(eh.reason_ineligible(m))
    w0 = m.weight
    eh.maybe_install(m, "model.embed_tokens", force=True)
    assert m.weight is w0 and getattr(m, "_embed_host", None) is None


def test_the_switch_and_the_meta_build_keep_the_module_as_built(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_EMBED_HOST", "0")
    eh.reset_for_tests()
    m = _FakeEmbed()
    assert eh.reason_ineligible(m) == "FLLIPER_FORMHP_EMBED_HOST=0"
    eh.maybe_install(m, "model.embed_tokens", force=True)
    assert getattr(m, "_embed_host", None) is None and m.weight.shape[0] == 70
    monkeypatch.delenv("FLLIPER_FORMHP_EMBED_HOST")
    eh.reset_for_tests()
    mm = _FakeEmbed()
    mm.weight = nn.Parameter(torch.empty(70, 32, dtype=torch.bfloat16, device="meta"), requires_grad=False)
    assert "meta" in str(eh.reason_ineligible(mm))


def test_not_the_form_b_host_world_nothing_changes(monkeypatch):
    import flliper.srt.formhp_heads as fh

    monkeypatch.setattr(fh, "host_only_heads_enabled", lambda: False)
    m = _FakeEmbed()
    w0 = m.weight
    eh.maybe_install(m, "model.embed_tokens")  # no force: the classic / Form A boot
    assert m.weight is w0


def test_the_build_seam_skips_the_mtp_and_draft_tables():
    import inspect

    from flliper.srt.models import qwen4_exp

    src = inspect.getsource(qwen4_exp.Qwen4ExpModel._build_embed_tokens)
    assert "formhp_embed_host.maybe_install" in src and 'startswith("mtp")' in src and "is_nextn" in src


# ------------------------------------------------------------------------------------------------------------------ the plan side
def _ckpt(tmp_path, tensors):
    save_file(tensors, str(tmp_path / "model-00001.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {n: "model-00001.safetensors" for n in tensors}}))
    return str(tmp_path)


def _tensors(extra=None, head=True):
    bf = lambda *s: torch.zeros(*s, dtype=torch.bfloat16)  # noqa: E731
    t = {"model.embed_tokens.weight": bf(640, 256), "model.layers.0.mlp.gate.weight": bf(16, 32), "mtp.layers.0.mlp.fc.weight": bf(8, 8),
         "mtp.embed_tokens.weight": bf(640, 256)}
    if head:
        t["lm_head.weight"] = bf(640, 256)
    t.update(extra or {})
    return t


def _post(tmp_path, tensors, monkeypatch, *, host_only=True):
    import flliper.srt.formhp_heads as fh

    monkeypatch.setattr(fh, "host_only_heads_enabled", lambda: host_only)
    return fc._measure_posts(fp.FormHPPosts.measured_formb(mtp_gib=2.51), _ckpt(tmp_path, tensors))


EMB = 640 * 256 * 2


def test_the_plan_books_the_head_alone_when_the_embedding_moves_to_host_ram(tmp_path, monkeypatch):
    posts, why = _post(tmp_path, _tensors(), monkeypatch)
    assert abs(posts.embed_head_gib * GIB - EMB) < 1.0, posts.embed_head_gib * GIB   # lm_head only; the mtp embedding was never counted
    assert "embedding on the host RAM" in posts.source


@pytest.mark.parametrize("label", ["switch_off", "quantised_embedding", "tied_head", "not_form_b"])
def test_the_plan_keeps_the_whole_post_when_the_embedding_stays(tmp_path, monkeypatch, label):
    if label == "switch_off":
        monkeypatch.setenv("FLLIPER_FORMHP_EMBED_HOST", "0")
        eh.reset_for_tests()
        t, ho = _tensors(), True
    elif label == "quantised_embedding":
        t, ho = _tensors({"model.embed_tokens.weight_scale": torch.zeros(640, 8, dtype=torch.float16)}), True
    elif label == "tied_head":
        t, ho = _tensors(head=False), True
    else:
        t, ho = _tensors(), False
    posts, why = _post(tmp_path, t, monkeypatch, host_only=ho)
    want = EMB if label == "tied_head" else 2 * EMB
    assert abs(posts.embed_head_gib * GIB - want) < 1.0
    assert "embedding on the host RAM" not in posts.source


def _meta(dtype="BF16", shape=(640, 256)):
    return {"dtype": dtype, "shape": list(shape)}


def test_the_plan_side_facts_go_through_the_same_decision_function():
    ok = {"model.embed_tokens.weight": (EMB, _meta())}
    assert eh.plan_decide(ok, has_head=True) == EMB and eh.plan_decision() is True
    assert eh.plan_decide(ok, has_head=False) == 0 and eh.plan_decision() is False                 # tied head
    assert eh.plan_decide({"model.embed_tokens.weight": (EMB, _meta()), "model.embed_tokens.scales": (9, _meta("F16", (640, 8)))}, True) == 0
    assert eh.plan_decide({"model.embed_tokens.weight": (EMB, _meta("F32"))}, True) == 0           # not 16-bit
    assert eh.plan_decide({"model.embed_tokens.weight": (EMB, None)}, True) == 0                   # unreadable header: stays booked
    assert eh.plan_decide({"a.embed_tokens.weight": (1, _meta()), "b.embed_tokens.weight": (1, _meta())}, True) == 0
    assert eh.plan_decide({}, True) == 0
    # the module's facts and the header's facts agree on what is eligible (one function)
    assert eh.decide(eh.ckpt_facts(ok, True)) is None and eh.decide(eh.runtime_facts(_FakeEmbed(), tied=False)) is None
    assert eh.decide(eh.runtime_facts(_FakeEmbed(dtype=torch.float32))) == eh.decide(eh.ckpt_facts({"model.embed_tokens.weight": (EMB, _meta("F32"))}, True))


def test_a_speculative_worker_that_reads_the_weight_keeps_the_table_resident(monkeypatch):
    import types

    import flliper.srt.server_args as sa

    # formhp-mtp-embedhost-1105: NEXTN / EAGLE share the target's MODULES (fnFL2 H1b, the switch default on) -> the table moves to host RAM too
    for algo, want_ok in (("DFLASH", True), ("dflash", True), (None, True), ("EAGLE", True), ("EAGLE3", False), ("NEXTN", True), ("MTP", False)):
        monkeypatch.setattr("flliper.srt.runtime_context.get_server_args", lambda a=algo: types.SimpleNamespace(speculative_algorithm=a))
        assert eh.speculative_ok() is want_ok, algo
    monkeypatch.setattr("flliper.srt.runtime_context.get_server_args", lambda: types.SimpleNamespace(speculative_algorithm="EAGLE3"))
    assert "get_embed_and_head" in str(eh.reason_ineligible(_FakeEmbed()))
    assert eh.plan_decide({"model.embed_tokens.weight": (EMB, _meta())}, True) == 0  # the plan keeps the post, too


def test_an_mtp_draft_that_shares_the_modules_reads_the_host_table(monkeypatch):
    # MTP live 230cn: with the table resident the MTP host ran ~10 expert slots per layer below DFlash (113 vs 123) and ~2x the cold
    # lookups per verify. A NEXTN / EAGLE draft built without vocab tables shares the target's MODULE -> the table goes to host RAM; every
    # case in which the draft takes the WEIGHT keeps it resident.
    import types

    import flliper.srt.formhp_heads as fh
    import flliper.srt.server_args as sa

    def args(**kw):
        base = dict(speculative_algorithm="NEXTN", speculative_token_map=None, speculative_draft_kv_only=False,
                    speculative_draft_placement="split")
        base.update(kw)
        return types.SimpleNamespace(**base)

    cases = [
        (args(), True),
        (args(speculative_algorithm="EAGLE"), True),
        (args(speculative_token_map="/x/map.pt"), False),                 # hot-token head: a sliced copy of the WEIGHT
        (args(speculative_draft_kv_only=True), False),                    # the draft-KV producer keeps its own embedding
        (args(speculative_algorithm="EAGLE3"), False),
    ]
    for a, want in cases:
        monkeypatch.setattr("flliper.srt.runtime_context.get_server_args", lambda a=a: a)
        assert eh.speculative_ok() is want, a
    monkeypatch.setattr("flliper.srt.runtime_context.get_server_args", lambda: args(speculative_draft_placement="solo"))
    monkeypatch.setattr(fh, "vocab_is_unsharded", lambda: True)            # Form B host-only heads: the solo host shares the modules
    assert eh.speculative_ok() is True
    monkeypatch.setattr(fh, "vocab_is_unsharded", lambda: False)           # solo over a sharded vocab gathers FULL tensors
    assert eh.speculative_ok() is False
    monkeypatch.setattr("flliper.srt.runtime_context.get_server_args", lambda: args())
    monkeypatch.setenv("FLLIPER_PDFLIP_DRAFT_SHARE_EMBED", "0")            # the share switched off: built tables, weights handed over
    assert eh.speculative_ok() is False
    monkeypatch.delenv("FLLIPER_PDFLIP_DRAFT_SHARE_EMBED")
    assert eh.decide(eh.runtime_facts(_FakeEmbed())) is None                # the build seam moves the table
    assert eh.plan_decide({"model.embed_tokens.weight": (EMB, _meta())}, True) > 0   # and the plan takes it out of the card post


def test_plan_mirror_agrees_with_the_worker_build_decision(monkeypatch):
    # the plan-time mirror and eagle_worker_v2.draft_vocab_shared_at_build decide the same on the host (solo_is_host) for every input
    import itertools
    import types

    import flliper.srt.formhp_heads as fh

    try:
        from flliper.srt.speculative.eagle_worker_v2 import draft_vocab_shared_at_build
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"worker import: {exc}")
    for enabled, tmap, kv_only, solo, unsharded in itertools.product((True, False), repeat=5):
        monkeypatch.setenv("FLLIPER_PDFLIP_DRAFT_SHARE_EMBED", "1" if enabled else "0")
        monkeypatch.setattr(fh, "vocab_is_unsharded", lambda u=unsharded: u)
        sa = types.SimpleNamespace(speculative_token_map="m" if tmap else None, speculative_draft_kv_only=kv_only,
                                   speculative_draft_placement="solo" if solo else "split")
        want = draft_vocab_shared_at_build(enabled=enabled, is_eagle3=False, has_token_map=tmap, draft_kv_only=kv_only, solo_active=solo,
                                           solo_is_host=True, form_a_dense_unsharded=unsharded)
        assert eh.draft_shares_vocab_modules(sa) is want, (enabled, tmap, kv_only, solo, unsharded)


def test_the_worker_shares_a_host_table_as_a_module():
    try:
        from flliper.srt.speculative.eagle_worker_v2 import target_shares_vocab_modules
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"worker import: {exc}")
    emb = _FakeEmbed()
    assert target_shares_vocab_modules(None, emb) is False                  # a resident table: the weight may be handed over
    emb._embed_host = torch.zeros(4, 8)                                     # FORMHP-EMBED-HOST: the weight is a one-row placeholder
    assert target_shares_vocab_modules(None, emb) is True


def test_get_embed_and_head_refuses_a_host_table_by_name():
    import types

    from flliper.srt.models import qwen3_5, qwen3_vl

    # the two Qwen3_5 classes and the Qwen3-VL base the Qwen4-Exp target actually inherits it from
    classes = list({c for c in vars(qwen3_5).values() if isinstance(c, type) and c.__module__ == qwen3_5.__name__ and "get_embed_and_head" in c.__dict__})
    classes.append(qwen3_vl.Qwen3VLForConditionalGeneration)
    assert len(classes) == 3, classes
    from flliper.srt.models.qwen4_exp import Qwen4ExpForConditionalGeneration

    assert Qwen4ExpForConditionalGeneration.get_embed_and_head is qwen3_vl.Qwen3VLForConditionalGeneration.get_embed_and_head
    m = _FakeEmbed()
    eh.maybe_install(m, "model.embed_tokens", force=True)
    holder = types.SimpleNamespace(model=types.SimpleNamespace(embed_tokens=m), pp_group=types.SimpleNamespace(is_first_rank=True, is_last_rank=False),
                                   lm_head=None)
    for c in classes:
        with pytest.raises(RuntimeError, match="host-resident"):
            c.get_embed_and_head(holder)
    plain = _FakeEmbed()
    holder.model.embed_tokens = plain
    holder.lm_head = types.SimpleNamespace(weight="head")
    for c in classes:
        assert c.get_embed_and_head(holder)[0] is plain.weight


# ------------------------------------------------------------------------------------------------------------------ plan and runtime must agree
def test_the_build_seam_follows_the_plan(monkeypatch):
    ok = {"model.embed_tokens.weight": (EMB, _meta())}
    # plan said off: an eligible runtime leaves the table alone
    eh.plan_decide({"model.embed_tokens.weight": (EMB, _meta()), "model.embed_tokens.scales": (9, _meta())}, True)
    m = _FakeEmbed()
    w0 = m.weight
    eh.maybe_install(m, "model.embed_tokens", force=True)
    assert m.weight is w0 and getattr(m, "_embed_host", None) is None
    # plan said on: the runtime installs
    eh.reset_for_tests()
    assert eh.plan_decide(ok, True) == EMB
    m = _FakeEmbed()
    eh.maybe_install(m, "model.embed_tokens", force=True)
    assert m._embed_host is not None


@pytest.mark.parametrize("build", [lambda: _FakeEmbed(tp=2), lambda: _FakeEmbed(dtype=torch.float32), lambda: _FakeEmbed(quant=object())])
def test_a_plan_that_deducted_the_table_aborts_when_the_runtime_cannot_move_it(build, tmp_path):
    eh.plan_decide({"model.embed_tokens.weight": (EMB, _meta())}, True)
    m = build()
    with pytest.raises(eh.FormhpEmbedHostAbort, match="took the .* table off the card"):
        eh.maybe_install(m, "model.embed_tokens", force=True)
    assert os.path.exists(str(tmp_path / "embed-host-off.json"))


def test_an_install_that_raises_after_the_plan_deducted_aborts_too(monkeypatch, tmp_path):
    eh.plan_decide({"model.embed_tokens.weight": (EMB, _meta())}, True)

    def boom(module, name):
        raise MemoryError("pinned allocation failed")

    monkeypatch.setattr(eh, "install", boom)
    with pytest.raises(eh.FormhpEmbedHostAbort, match="installing the host table .* failed"):
        eh.maybe_install(_FakeEmbed(), "model.embed_tokens", force=True)
    # without a plan decision the old behaviour: named, the table stays
    eh.reset_for_tests()
    m = _FakeEmbed()
    eh.maybe_install(m, "model.embed_tokens", force=True)
    assert getattr(m, "_embed_host", None) is None and m.weight.shape[0] == 70


def _marker(tmp_path):
    return tmp_path / "embed-host-off.json"


def test_a_selftest_marker_is_read_only_for_the_launcher_and_consumed_by_the_build_process(monkeypatch, tmp_path, caplog):
    # boot N: the build process aborts (self-test) and leaves a one-shot marker
    m = _FakeEmbed()
    eh.plan_decide({"model.embed_tokens.weight": (EMB, _meta())}, True)
    eh.maybe_install(m, "model.embed_tokens", force=True)
    _with_fake_card(monkeypatch)
    monkeypatch.setattr(eh, "gather", lambda table, ids, **k: torch.zeros(ids.numel(), table.shape[1], dtype=table.dtype))
    with pytest.raises(eh.FormhpEmbedHostAbort):
        eh.selftest(m)
    assert json.loads(_marker(tmp_path).read_text())["kind"] == "selftest"
    # boot N+1, the LAUNCHER process (plan lines): it reads the marker and does not touch it
    eh.reset_for_tests()
    with caplog.at_level("WARNING", logger=eh.logger.name):
        assert eh.on() is False
    assert "OFF for this boot" in caplog.text and _marker(tmp_path).exists()
    assert eh.plan_decide({"model.embed_tokens.weight": (EMB, _meta())}, True) == 0          # its plan keeps the post: consistent
    # boot N+1, the BUILD process (TP0): same marker visible, its plan agrees, the build seam consumes it after its decision
    eh.reset_for_tests()
    assert eh.on() is False and _marker(tmp_path).exists()
    assert eh.plan_decide({"model.embed_tokens.weight": (EMB, _meta())}, True) == 0
    mm = _FakeEmbed()
    w0 = mm.weight
    eh.maybe_install(mm, "model.embed_tokens", force=True)
    assert mm.weight is w0 and not _marker(tmp_path).exists()
    # boot N+2: normal
    eh.reset_for_tests()
    assert eh.on() is True


def test_a_mismatch_marker_is_persistent_until_the_revision_or_worker_changes(monkeypatch, tmp_path):
    eh.plan_decide({"model.embed_tokens.weight": (EMB, _meta())}, True)
    with pytest.raises(eh.FormhpEmbedHostAbort):
        eh.maybe_install(_FakeEmbed(tp=2), "model.embed_tokens", force=True)
    info = json.loads(_marker(tmp_path).read_text())
    assert info["kind"] == "mismatch" and info["fp"] == eh._fingerprint() and info["plan_facts"]["tp_size"] == 1
    for _ in range(3):                                        # restart loop: every boot sees it, none deletes it
        eh.reset_for_tests()
        assert eh.on() is False
        assert eh.plan_decide({"model.embed_tokens.weight": (EMB, _meta())}, True) == 0
        eh.maybe_install(_FakeEmbed(), "model.embed_tokens", force=True)
        assert _marker(tmp_path).exists()
    monkeypatch.setattr(eh, "CODE_REV", "v5")                  # a code fix: the marker is stale
    eh.reset_for_tests()
    assert eh.on() is True
    import types

    import flliper.srt.server_args as sa

    monkeypatch.setattr(eh, "CODE_REV", "v4")
    monkeypatch.setattr("flliper.srt.runtime_context.get_server_args", lambda: types.SimpleNamespace(speculative_algorithm="EAGLE", dtype="auto", tp_size=1))
    eh.reset_for_tests()
    assert eh.on() is True                                      # another speculative worker: stale as well
    monkeypatch.setenv("FLLIPER_FORMHP_EMBED_HOST_RETRY", "1")
    monkeypatch.undo()
    monkeypatch.setenv("FLLIPER_FORMHP_EMBED_HOST_MARKER", str(_marker(tmp_path)))
    monkeypatch.setenv("FLLIPER_FORMHP_EMBED_HOST_RETRY", "1")
    eh.reset_for_tests()
    assert eh.on() is True and _marker(tmp_path).exists()


# ------------------------------------------------------------------------------------------------------------------ plan facts from the runtime's sources
def test_the_plan_reads_the_tie_flag_from_config_json_like_the_build_seam(monkeypatch, tmp_path):
    t = _tensors()                                  # lm_head tensor present
    (tmp_path / "config.json").write_text(json.dumps({"text_config": {"tie_word_embeddings": True}}))
    posts, _ = _post(tmp_path, t, monkeypatch)
    assert abs(posts.embed_head_gib * GIB - 2 * EMB) < 1.0 and eh.plan_decision() is False and "tied" in _PLAN_reason()
    import shutil

    d2 = tmp_path / "b"
    d2.mkdir()
    (d2 / "config.json").write_text(json.dumps({"text_config": {"tie_word_embeddings": False}}))
    eh.reset_for_tests()
    posts, _ = _post(d2, _tensors(), monkeypatch)
    assert abs(posts.embed_head_gib * GIB - EMB) < 1.0 and eh.plan_decision() is True
    shutil.rmtree(d2)


def _PLAN_reason():
    return eh._PLAN["reason"]


def test_the_plan_reads_tp_partition_and_dtype_from_the_boot_sources(monkeypatch):
    import types

    import flliper.srt.formhp_heads as fh
    import flliper.srt.server_args as sa

    ok = {"model.embed_tokens.weight": (EMB, _meta())}
    monkeypatch.setattr("flliper.srt.runtime_context.get_server_args", lambda: types.SimpleNamespace(speculative_algorithm="DFLASH", dtype="auto", tp_size=3))
    monkeypatch.setattr(fh, "vocab_is_unsharded", lambda: True)
    assert eh.plan_decide(ok, True) == EMB                                  # Form B host world: unsharded, tp 1
    monkeypatch.setattr(fh, "vocab_is_unsharded", lambda: False)             # a sharded vocabulary: tp 3 like the runtime's module would be
    eh.reset_for_tests()
    assert eh.plan_decide(ok, True) == 0 and "tp_size 3" in _PLAN_reason()
    import flliper.srt.distributed.utils as du

    monkeypatch.setattr("flliper.srt.runtime_context.get_server_args", lambda: types.SimpleNamespace(speculative_algorithm="DFLASH", dtype="auto", tp_size=1))
    monkeypatch.setattr(du, "tp_vocab_ratios", lambda tp: [3, 2])
    eh.reset_for_tests()
    assert eh.plan_decide(ok, True) == 0 and "ratio-weighted" in _PLAN_reason()
    monkeypatch.setattr(fh, "vocab_is_unsharded", lambda: True)
    monkeypatch.setattr("flliper.srt.runtime_context.get_server_args", lambda: types.SimpleNamespace(speculative_algorithm="DFLASH", dtype="float32", tp_size=1))
    eh.reset_for_tests()
    assert eh.plan_decide(ok, True) == 0 and "16-bit" in _PLAN_reason()      # the boot dtype is not 16-bit: the built table is not either


def test_the_mismatch_message_names_both_fact_sets(tmp_path):
    eh.plan_decide({"model.embed_tokens.weight": (EMB, _meta())}, True)
    with pytest.raises(eh.FormhpEmbedHostAbort) as ei:
        eh.maybe_install(_FakeEmbed(dtype=torch.float32), "model.embed_tokens", force=True)
    msg = str(ei.value)
    assert "plan facts" in msg and "runtime facts" in msg and "bits16" in msg


def test_the_heads_line_reports_the_host_table_as_host_bytes_and_none_on_the_card():
    from flliper.srt.formhp_heads import _module_rows_bytes

    m = _FakeEmbed(rows=70, hidden=32)
    assert _module_rows_bytes(m)["bytes"] == 70 * 32 * 2 and "host_bytes" not in _module_rows_bytes(m)
    eh.maybe_install(m, "model.embed_tokens", force=True)
    info = _module_rows_bytes(m)
    assert info["bytes"] == 0 and info["host_bytes"] == 70 * 32 * 2 and info["rows"] == 70


def test_the_heads_line_prints_host_bytes_for_a_host_table_and_keeps_total_on_the_card():
    import types

    from flliper.srt import formhp_heads as fh

    m = _FakeEmbed(rows=70, hidden=32)
    eh.maybe_install(m, "model.embed_tokens", force=True)
    runner = types.SimpleNamespace(model=types.SimpleNamespace(model=types.SimpleNamespace(embed_tokens=m), lm_head=None),
                                   tp_rank=0)
    line = fh.heads_line(runner)
    assert f"embed_tokens[tp=1 rows=70 bytes=0 host_bytes={70 * 32 * 2}]" in line, line
    assert "lm_head[absent bytes=0]" in line and "total_bytes=0 " in line, line
    plain = _FakeEmbed(rows=70, hidden=32)  # card-resident: no host_bytes field at all
    runner.model.model.embed_tokens = plain
    assert "host_bytes" not in fh.heads_line(runner)


# ------------------------------------------------------------------------------------------------------------------ the self-test
def _with_fake_card(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")  # `.to("cpu")`: the 'card' is this CPU
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)


def test_the_selftest_passes_on_a_kernel_that_equals_the_reference(monkeypatch, caplog):
    m = _FakeEmbed()
    eh.maybe_install(m, "model.embed_tokens", force=True)
    m.weight.weight_loader(m.weight, torch.randn(64, 32).to(torch.bfloat16))
    _with_fake_card(monkeypatch)
    with caplog.at_level("INFO", logger=eh.logger.name):
        assert eh.selftest(m) is True
    assert "selftest PASSED" in caplog.text and m._embed_host is not None and m._embed_host_checked


def test_a_failing_kernel_is_a_hard_stop_with_a_marker_not_a_resident_table(monkeypatch, caplog, tmp_path):
    m = _FakeEmbed()
    eh.maybe_install(m, "model.embed_tokens", force=True)
    m.weight.weight_loader(m.weight, torch.randn(64, 32).to(torch.bfloat16))
    _with_fake_card(monkeypatch)
    monkeypatch.setattr(eh, "gather", lambda table, ids, **k: torch.zeros(ids.numel(), table.shape[1], dtype=table.dtype))  # wrong rows
    with caplog.at_level("INFO", logger=eh.logger.name):
        with pytest.raises(eh.FormhpEmbedHostAbort, match="self-test failed"):
            eh.selftest(m)
    assert "ABORT" in caplog.text and (tmp_path / "embed-host-off.json").exists()
    assert tuple(m.weight.shape) == (1, 32)        # nothing was put back on the card: the plan booked 0 for it


def test_a_kernel_that_raises_is_a_hard_stop_too(monkeypatch):
    m = _FakeEmbed()
    eh.maybe_install(m, "model.embed_tokens", force=True)
    _with_fake_card(monkeypatch)

    def boom(*a, **k):
        raise RuntimeError("cuPointerGetAttribute: cpu tensor")

    monkeypatch.setattr(eh, "gather", boom)
    with pytest.raises(eh.FormhpEmbedHostAbort):
        eh.selftest(m)
