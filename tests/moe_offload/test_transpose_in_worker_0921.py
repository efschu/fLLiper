"""#66 (21.09.): the transposition of the expert shards moves out of the
main thread into the file workers.

MEASURED fnFL2v84/v85 (FLLIPER_LOAD_PROFILE=1, three ranks in agreement): 43-50 % of the
load time is spent in layer.py `loaded_weight.t().contiguous()`, serial, while
the eight workers are in threading.wait and the NVMe at queue depth 0,64 only
reports 40-60 % read load.

THE ONE PROPERTY this test secures: the transposition happens
EXACTLY ONCE. Twice silently loads wrong.
"""

import os
import types

import pytest
import torch

from flliper.srt.models import qwen4_exp as qx
from flliper.srt.layers.moe.fused_moe_triton import layer as fml


class _CT:
    """A compressed-tensors quant_config, as the model carries it."""
    __class__ = type("CompressedTensorsConfig", (), {})


def _experts_module(transposing=True):
    """A FusedMoE-like module: the transposing method depends on the
    SCHEMA, not on `quant_method` -- exactly the shape of the checkpoint on
    which w59 died."""
    m = types.SimpleNamespace(quant_method=object())
    if transposing:
        m.scheme = type("CompressedTensorsWNA16MarlinMoE", (), {})()
    return m


def _model(quant="CompressedTensorsConfig", transposing=True):
    """A model that answers `get_submodule` -- without that the
    worker does not find the layer and answers False, and the test then checks
    only its own dummy (the gap through which w59 fell)."""
    qc = type(quant, (), {})()
    experts = _experts_module(transposing and quant == "CompressedTensorsConfig")

    class _M(types.SimpleNamespace):
        def get_submodule(self, file_path):
            if file_path.endswith(".experts"):
                return experts
            raise AttributeError(file_path)

    return _M(quant_config=qc)


# -- the switch -----------------------------------------------------------

def test_off_by_default(monkeypatch):
    monkeypatch.delenv("FLLIPER_LOAD_TRANSPOSE_IN_WORKER", raising=False)
    assert qx._transpose_in_worker() is False


def test_env_switches_only_the_worker(monkeypatch):
    """#68e: the env activates the worker. Whether the consumer skips its own
    transposition is NOT decided by it, but by the ack at the
    layer -- otherwise it also skips where the worker did nothing
    (fnFL2w59, "2560 vs 80")."""
    for raw, want in (("1", True), ("0", False), ("", False), ("ja", False)):
        monkeypatch.setenv("FLLIPER_LOAD_TRANSPOSE_IN_WORKER", raw)
        assert qx._transpose_in_worker() is want, raw
        # the env alone acknowledges NOTHING
        assert fml.transpose_done_in_worker(types.SimpleNamespace()) is False, raw


def test_ack_is_on_the_layer():
    leer = types.SimpleNamespace()
    assert fml.transpose_done_in_worker(leer) is False
    setattr(leer, fml.CT_WORKER_TRANSPOSED_ATTR, True)
    assert fml.transpose_done_in_worker(leer) is True


# -- what the worker touches and what not -----------------------------------

def test_only_compressed_tensors_expert_shards(monkeypatch):
    m = _model()
    yes = [
        "model.layers.0.mlp.experts.3.gate_proj.weight_packed",
        "model.layers.0.mlp.experts.3.down_proj.weight_scale",
        "model.layers.9.mlp.experts.511.up_proj.weight_zero_point",
    ]
    no = [
        "model.layers.0.self_attn.q_proj.weight",      # kein Expert
        "model.layers.0.mlp.experts.3.gate_proj.g_idx",  # falsches Suffix
        "model.embed_tokens.weight",
    ]
    for n in yes:
        assert qx._is_ct_wna16_expert_shard(n, m) is True, n
    for n in no:
        assert qx._is_ct_wna16_expert_shard(n, m) is False, n


def test_a_non_compressed_tensors_model_is_never_touched():
    m = _model(quant="AWQConfig", transposing=False)
    assert qx._is_ct_wna16_expert_shard(
        "model.layers.0.mlp.experts.3.gate_proj.weight_packed", m
    ) is False
    assert qx._is_ct_wna16_expert_shard("x", types.SimpleNamespace(quant_config=None)) is False


# -- the property: exactly once -----------------------------------------

def test_worker_transposes_once_and_acks(monkeypatch):
    """The lock of fnFL2v87 fell with #68a: both sides
    ask the same method (#68d), and the consumer reads the ack
    at the layer instead of an env (#68e). What stays is the property --
    EXACTLY ONCE."""
    src = torch.arange(2560 * 80, dtype=torch.int32).reshape(2560, 80)
    name = "model.layers.0.mlp.experts.3.gate_proj.weight_packed"

    monkeypatch.setenv("FLLIPER_LOAD_TRANSPOSE_IN_WORKER", "1")
    m = _model()
    out = qx.Qwen4ExpForConditionalGeneration.weight_post_load(m, name, src)
    assert out.shape == (80, 2560)
    assert torch.equal(out, src.t())
    # and the consumer knows it now -- from the LAYER, not from the Env
    layer = m.get_submodule("model.layers.0.mlp.experts")
    assert fml.transpose_done_in_worker(layer) is True

    monkeypatch.setenv("FLLIPER_LOAD_TRANSPOSE_IN_WORKER", "0")
    m2 = _model()
    out2 = qx.Qwen4ExpForConditionalGeneration.weight_post_load(m2, name, src)
    assert out2 is src                                    # from: unchanged
    layer2 = m2.get_submodule("model.layers.0.mlp.experts")
    assert fml.transpose_done_in_worker(layer2) is False  # -> Verbraucher tut es


def test_no_ack_when_worker_did_nothing(monkeypatch):
    """The asymmetry that w59 died on: if the worker says
    no for this layer, the consumer must NOT skip it -- not even if the
    env is on."""
    monkeypatch.setenv("FLLIPER_LOAD_TRANSPOSE_IN_WORKER", "1")
    src = torch.arange(2560 * 80, dtype=torch.int32).reshape(2560, 80)
    m = _model(transposing=False)   # Layer there, method does not transpose
    out = qx.Qwen4ExpForConditionalGeneration.weight_post_load(
        m, "model.layers.0.mlp.experts.3.gate_proj.weight_packed", src
    )
    assert out is src
    layer = m.get_submodule("model.layers.0.mlp.experts")
    assert fml.transpose_done_in_worker(layer) is False


def test_the_consumer_reads_the_switch_at_the_right_place():
    import inspect

    src = inspect.getsource(fml.FusedMoE._weight_loader_impl)
    assert "_needs_ct_transpose and transpose_done_in_worker(self)" in src
    # (21.09.): the consumer no longer materializes -- `.t()` without
    # `.contiguous()`, because every endpoint of this path copies anyway and
    # a `copy_` strided sources resorts itself (ONE copy instead of two,
    # 2.24x on the large shard). At the SWITCH that changes nothing: if it reads
    # presents itself as "done in the worker", the consumer lets the transposition
    # still entirely off.
    assert "loaded_weight.t() if _needs_ct_transpose else loaded_weight" in src


def test_foreign_name_is_never_touched(monkeypatch):
    """What is not an expert tensor passes through unchanged -- even with
    the switch turned on."""
    monkeypatch.setenv("FLLIPER_LOAD_TRANSPOSE_IN_WORKER", "1")
    t = torch.arange(8, dtype=torch.int32)
    out = qx.Qwen4ExpForConditionalGeneration.weight_post_load(
        _model(), "irgendein.name.ohne.experts", t
    )
    assert out is t


# -- the seam in the loader -----------------------------------------------------

def test_the_loader_applies_it_in_the_worker():
    import inspect

    from flliper.srt.model_loader import weight_utils as wu

    src = inspect.getsource(wu.buffered_multi_thread_safetensors_weights_iterator)
    assert "post_load" in src
    assert "result = {k: post_load(k, v) for k, v in result.items()}" in src
    # and NOT encapsulated -- a half-transformed sentence loads silently wrong
    i = src.index("result = {k: post_load(k, v)")
    assert "try:" not in src[max(0, i - 200):i]
    # #68c: the pread path has already applied `post_load`, per thread or
    # per tensor -- BOTH branches of `pread_safetensors_file`. If the
    # Loop above also for it, would be twice.
    ps = inspect.getsource(wu.pread_safetensors_file)
    assert ps.count("post_load") >= 2, (
        "a branch of pread_safetensors_file does not apply post_load -- "
        "exactly that is what fnFL2w59 died of"
    )


def test_the_loader_hands_the_models_hook_over():
    import inspect

    from flliper.srt.model_loader import loader as ld

    src = inspect.getsource(ld.DefaultModelLoader._get_all_weights)
    assert 'self._weight_post_load = getattr(model, "weight_post_load", None)' in src
    assert "self._weight_post_load = None" in src
    it = inspect.getsource(ld.DefaultModelLoader._get_weights_iterator)
    assert 'post_load=getattr(self, "_weight_post_load", None)' in it
