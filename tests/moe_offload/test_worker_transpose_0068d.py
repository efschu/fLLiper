"""#68d: Worker transpose and consumer must ask the SAME method.

fnFL2w59 died after 7,3 s with "The size of tensor a (2560) must match the
size of tensor b (80)". Reason: `_is_ct_wna16_expert_shard` asked
`layer.quant_method`, the consumer in `_weight_loader_impl` asked
`self.scheme`. The names in `_CT_TRANSPOSING_METHODS` are SCHEMA names --
`quant_method` never hit one, so the worker never transposed, and the
consumer anyway skipped its own transposition because of
`FLLIPER_LOAD_TRANSPOSE_IN_WORKER=1`. Nobody transposed.
"""
import inspect
import types

from flliper.srt.layers.moe.fused_moe_triton import layer as fml


class CompressedTensorsWNA16MarlinMoE:
    """Carries only the NAME -- exactly the one the code checks against."""


class CompressedTensorsMoEMethod:
    """The `quant_method` under which the schema hangs. Does NOT transpose."""


def test_schema_wins_over_quant_method():
    layer = types.SimpleNamespace(
        quant_method=CompressedTensorsMoEMethod(),
        scheme=CompressedTensorsWNA16MarlinMoE(),
    )
    assert not fml.ct_method_transposes(layer.quant_method), (
        "the quant_method is not in _CT_TRANSPOSING_METHODS -- exactly "
        "that's why `layer.quant_method` was the wrong question"
    )
    assert fml.ct_method_transposes(fml.ct_effective_method(layer))


def test_without_schema_quant_method_counts():
    layer = types.SimpleNamespace(quant_method=CompressedTensorsWNA16MarlinMoE())
    assert fml.ct_method_transposes(fml.ct_effective_method(layer))


def test_ktep_wrapper_is_unwrapped():
    class KTEPWrapperMethod:
        gpu_method = CompressedTensorsWNA16MarlinMoE()

    layer = types.SimpleNamespace(quant_method=KTEPWrapperMethod())
    assert fml.ct_method_transposes(fml.ct_effective_method(layer))


def test_consumer_asks_the_same_function():
    """The consumer must not write out the chain a second time --
    otherwise the two sides drift apart again."""
    src = inspect.getsource(fml.FusedMoE._weight_loader_impl)
    code = "\n".join(z for z in src.split("\n") if not z.lstrip().startswith("#"))
    assert "ct_effective_method(self)" in code
    assert "self.scheme" not in code, (
        "the consumer resolves the method itself again"
    )


def test_worker_asks_the_same_function():
    from flliper.srt.models import qwen4_exp

    src = inspect.getsource(qwen4_exp._is_ct_wna16_expert_shard)
    code = "\n".join(z for z in src.split("\n") if not z.lstrip().startswith("#"))
    assert "ct_effective_method(layer)" in code
    assert 'getattr(layer, "quant_method"' not in code, (
        "the worker only asks the quant_method again -- that was the w59 root"
    )


def test_worker_predicate_on_real_name(monkeypatch):
    """The crosscheck on the predicate itself, not on the source: a layer,
    whose SCHEMA is transposed and whose quant_method is not -- exactly the
    shape of the checkpoint on which w59 died."""
    from flliper.srt.models import qwen4_exp

    experts = types.SimpleNamespace(
        quant_method=CompressedTensorsMoEMethod(),
        scheme=CompressedTensorsWNA16MarlinMoE(),
    )

    class _Model:
        def get_submodule(self, file_path):
            if file_path.endswith("layers.7.mlp.experts"):
                return experts
            raise AttributeError(file_path)

    name = "model.language_model.layers.7.mlp.experts.3.down_proj.weight_packed"
    assert qwen4_exp._is_ct_wna16_expert_shard(name, _Model()) is True
    # no expert tensor -> never
    assert not qwen4_exp._is_ct_wna16_expert_shard(
        "model.layers.7.mlp.gate.weight", _Model()
    )


def test_fused_entry_also_knows_the_ack():
    """devindex `where scheme kinds=read path~layers/moe` found a SECOND
    reader of the method chain: `weight_loader_fused`. It transposes with
    its own, narrower name list -- without the ack this would be a
    second transposition on a tensor the worker has already
    rotated."""
    src = inspect.getsource(fml.FusedMoE.weight_loader_fused)
    code = "\n".join(z for z in src.split("\n") if not z.lstrip().startswith("#"))
    assert "ct_effective_method(self)" in code
    assert "not transpose_done_in_worker(self)" in code
    assert "self.scheme" not in code


def test_68f_counter_counts_transposed_and_offered(monkeypatch):
    """Without this number, at the end of a boot 'the switch achieved
    nothing' and 'the switch never engaged' are not distinguishable -- w58 (Env
    never arrived) and w59 (predicate always said no) each cost one boot."""
    import torch
    from flliper.srt.models import qwen4_exp as qx

    monkeypatch.setenv("FLLIPER_LOAD_TRANSPOSE_IN_WORKER", "1")
    experts = types.SimpleNamespace(
        quant_method=CompressedTensorsMoEMethod(),
        scheme=CompressedTensorsWNA16MarlinMoE(),
    )

    class _M:
        def get_submodule(self, file_path):
            if file_path.endswith(".experts"):
                return experts
            raise AttributeError(file_path)

    vor = qx.worker_transpose_counts()
    t = torch.arange(6, dtype=torch.int32).reshape(2, 3)
    qx.Qwen4ExpForConditionalGeneration.weight_post_load(
        _M(), "model.layers.0.mlp.experts.3.gate_proj.weight_packed", t
    )
    qx.Qwen4ExpForConditionalGeneration.weight_post_load(
        _M(), "model.layers.0.self_attn.q_proj.weight", t
    )
    nach = qx.worker_transpose_counts()
    assert nach[0] - vor[0] == 1, "rotated counted wrong"
    assert nach[1] - vor[1] == 2, "offered counted wrong"


def test_68f_counter_holds_no_references():
    """An instrument must not hold on to what is measured (21.09.: the
    sampler held frames over its wait = +450 MiB reserved, two boots
    dead). Here stand two ints, no tensors."""
    from flliper.srt.models import qwen4_exp as qx

    assert all(isinstance(x, int) for x in qx._WORKER_TRANSPOSED)
    assert len(qx._WORKER_TRANSPOSED) == 2
