"""#68a: ONE predicate for "is this tensor transposed".

fnFL2v87 died from the asymmetry: the CONSUMER decided based on the method
of the LAYER (three class names), the WORKER based on the quant_config of the MODEL
("CompressedTensors" in ...) -- and that hits more. The worker transposed
tensors that the consumer never touched:

    RuntimeError: The size of tensor a (2560) must match the size of
    tensor b (80) at non-singleton dimension 1

The test that was missing sets BOTH sides against the same name list.
"""
import pathlib
import types

import pytest

_ROOT = pathlib.Path(__file__).resolve().parents[2] / "python" / "flliper"


def _strip_comments(text):
    return "\n".join(z for z in text.split("\n") if not z.lstrip().startswith("#"))


_LAYER = _strip_comments((_ROOT / "srt/layers/moe/fused_moe_triton/layer.py").read_text())
_QWEN = _strip_comments((_ROOT / "srt/models/qwen4_exp.py").read_text())


def test_there_is_only_one_list():
    # The class names may appear in exactly ONE place. Two lists are
    # two truths, and the second was wider.
    assert _LAYER.count('"CompressedTensorsWNA16MarlinMoE"') == 1
    assert 'CompressedTensorsWNA16MarlinMoE' not in _QWEN


def test_consumer_calls_the_shared_predicate():
    assert "ct_method_transposes(method)" in _LAYER


def test_worker_calls_the_same_predicate():
    assert "ct_method_transposes(" in _QWEN
    # and NICHT the model type anymore
    assert '"CompressedTensors" in method' not in _QWEN


def test_predicate_decides_on_the_method():
    import sys, importlib
    m = importlib.import_module("flliper.srt.layers.moe.fused_moe_triton.layer")

    class CompressedTensorsWNA16MoE: ...
    class CompressedTensorsW8A8Int8: ...      # compressed-tensors, but NOT in the list

    assert m.ct_method_transposes(CompressedTensorsWNA16MoE()) is True
    assert m.ct_method_transposes(CompressedTensorsW8A8Int8()) is False, (
        "exactly this case was v87: a compressed-tensors schema that the "
        "Consumer NICHT transposed"
    )
    assert m.ct_method_transposes(None) is False


def test_without_layer_answer_is_false():
    # A false hit may cost speed, never correctness: if the
    # worker not the layer, the consumer transposes itself.
    import importlib
    q = importlib.import_module("flliper.srt.models.qwen4_exp")
    model = types.SimpleNamespace(get_submodule=lambda n: (_ for _ in ()).throw(AttributeError()))
    assert q._expert_layer_for_name("model.layers.0.mlp.experts.1.w.weight_packed", model) is None
    assert q._is_ct_wna16_expert_shard("model.layers.0.mlp.experts.1.w.weight_packed", model) is False


def test_lock_is_gone_and_reason_named():
    src = (_ROOT / "srt/models/qwen4_exp.py").read_text()
    i = src.index("def weight_post_load")
    block = src[i : src.index("def weight_name_needed", i)]
    assert "DEFECT and locked" not in block, "the old lock is still there"
    assert "_is_ct_wna16_expert_shard(name, self)" in block, (
        "the worker transposes without asking the shared predicate"
    )
    assert "tensor.t()" in block
    # The SECOND reason (post_load serial per file) must stay named --
    # it is NOT resolved, and whoever flips the switch must know that.
    assert "serially per file" in block
