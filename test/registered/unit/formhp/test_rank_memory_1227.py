"""The private host memory of the server's processes (27.12.2026: seven processes, 12 GiB for DeepSeek-V4.1): what a process no longer loads."""

import importlib
import os
import subprocess
import sys
import types

import pytest


# ------------------------------------------------------------------------------------------------------------------------------------ one CUDA in a process
def _tree(tmp, names):
    for n in names:
        p = tmp / n
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("")
    return str(tmp)


def test_library_comes_from_torchs_own_cuda(tmp_path):
    from flliper._compat_boot import library_of

    r = _tree(tmp_path, ["nvidia/cublas/lib/libcublasLt.so.12", "nvidia/cu13/lib/libcublasLt.so.13", "nvidia/cu13/lib/libcublasLt.so", "nvidia/cu13/lib/libcublas.so.13", "nvidia/cudnn/lib/libcudnn.so.9"])
    assert library_of(r + "/nvidia/cublas/lib/libcublasLt.so.12", "cu13") == r + "/nvidia/cu13/lib/libcublasLt.so.13"
    assert library_of(r + "/nvidia/cublas/lib/libcublas.so.12", "cu13") == r + "/nvidia/cu13/lib/libcublas.so.13"
    for same in ("/nvidia/cudnn/lib/libcudnn.so.9", "/nvidia/cu13/lib/libcublas.so.13", "/torch/lib/libtorch_global_deps.so"):       # no other one, the own one, not a wheel of theirs
        assert library_of(r + same, "cu13") == r + same
    assert library_of(r + "/nvidia/cublas/lib/libcublasLt.so.12", "cu12") == r + "/nvidia/cublas/lib/libcublasLt.so.12"              # the V100 ranks' torch is a CUDA 12 build
    assert library_of(None, "cu13") is None and library_of("libc.so.6", "cu13") == "libc.so.6"


def test_only_torchs_import_sees_the_other_cdll(tmp_path, monkeypatch):
    import ctypes

    from flliper import _compat_boot as B

    (tmp_path / "version.py").write_text("cuda: Optional[str] = '13.0'\n")
    r, seen, true = _tree(tmp_path, ["nvidia/cublas/lib/libcublas.so.12", "nvidia/cu13/lib/libcublas.so.13"]), [], ctypes.CDLL

    def body(module):
        with pytest.raises(OSError) as e:                              # an empty file is no library: the loader names what it was given
            ctypes.CDLL(r + "/nvidia/cublas/lib/libcublas.so.12")
        seen.append(str(e.value))

    B._exec_with_one_cuda(body, str(tmp_path), types.ModuleType("torch"))
    assert "cu13/lib/libcublas.so.13" in seen[0] and ctypes.CDLL is true


# ------------------------------------------------------------------------------------------------------------------------------- the model, not every model
def test_index_names_what_the_modules_register():
    from flliper.srt.models import registry as R

    idx = R.index_model_classes("flliper.srt.models")
    assert len(idx) > 50 and idx["DeepseekV41ForCausalLM"].endswith(".deepseek_v41_server")
    here = [a for a, m in sorted(idx.items()) if m.rsplit(".", 1)[1] in ("deepseek_v41_server", "bert", "gemma4_mm", "qwen4_exp", "mistral_large_5", "llama", "qwen2")]
    assert len(here) >= 8
    for arch in here:
        m = importlib.import_module(idx[arch])
        assert arch in dict(R._entries(m))


def test_a_class_is_imported_when_it_is_asked_for(monkeypatch):
    from flliper.srt.models import registry as R

    r, done = R._ModelRegistry(), []

    class A:
        pass

    class B:
        pass

    def load(name):
        done.append(name)
        if name == "broken":
            raise ImportError("no such kernel here")
        return types.SimpleNamespace(EntryClass=[A, B])

    monkeypatch.setattr(R.importlib, "import_module", load)
    r.models.indexed.update({"A": "two", "B": "two", "C": "broken"})
    assert r.get_supported_archs() == {"A", "B", "C"} and done == []
    assert "C" not in r.models and r.get_supported_archs() == {"A", "B"} and r.models.get("C", 7) == 7
    assert r.resolve_model_cls(["B"]) == (B, "B") and r.models["A"] is A and done == ["broken", "two"]
    with pytest.raises(ValueError, match="not supported"):
        r._raise_for_unsupported(["C"])
    with pytest.raises(KeyError):
        r.models["C"]


# --------------------------------------------------------------------------------------------------------------------------------------------- lazy module
def test_lazy_module_runs_at_its_first_use(tmp_path, monkeypatch):
    from flliper.srt.utils.lazy_module import lazy_module

    (tmp_path / "late_1227.py").write_text("import os\nos.environ['LATE_1227'] = 'ran'\nx = 5\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delenv("LATE_1227", raising=False)
    m = lazy_module("late_1227")
    assert "LATE_1227" not in os.environ and lazy_module("late_1227") is m
    assert m.x == 5 and os.environ["LATE_1227"] == "ran"
    with pytest.raises(ImportError):
        lazy_module("not_there_1227")
    gone = lazy_module("not_there_1227", optional=True)                       # who only loads the file that names it goes on
    assert not hasattr(gone, "__file__") and "not_there_1227" not in sys.modules
    with pytest.raises(ImportError, match="not_there_1227"):
        gone.get_num_sms()


def test_the_scheduler_brings_no_second_cublas():
    """The scheduler's import opens neither deep_gemm (a CUDA 13 build, on the V100s beside their CUDA 12 torch) nor every model."""
    code = ("import sys, flliper.srt.managers.scheduler, flliper.srt.models.registry as R; m = sys.modules; "
            "print('deep_gemm._C' in m, 'flliper.srt.models.qwen4_exp' in m, len(R.ModelRegistry.get_supported_archs()) > 50)")
    out = subprocess.run([sys.executable, "-W", "ignore", "-c", code], capture_output=True, text=True, timeout=300)
    assert out.stdout.split() == ["False", "False", "True"], out.stderr[-2000:]


# --------------------------------------------------------------------------------------------------------------------------------------------- tokenizers
def test_one_tokenizer_for_a_rank(monkeypatch):
    from flliper.srt.utils.hf_transformers import tokenizer as T

    asked = []
    monkeypatch.setattr(T, "get_tokenizer", lambda *a, **k: asked.append((a, k)) or object())
    T._rank_tokenizer.cache_clear()
    sa = types.SimpleNamespace(tokenizer_path="/m", tokenizer_mode="auto", trust_remote_code=False, revision=None, tokenizer_backend="huggingface")
    try:
        assert T.rank_tokenizer(sa) is T.rank_tokenizer(sa)
        assert asked == [(("/m",), dict(tokenizer_mode="auto", trust_remote_code=False, revision=None, tokenizer_backend="huggingface"))]
    finally:
        T._rank_tokenizer.cache_clear()


def test_a_partner_has_no_tokenizer(monkeypatch):
    from flliper.srt.entrypoints.foreign_scheduler_main import partner_without_tokenizer
    from flliper.srt.rank_role import RankRolePlan

    plan = RankRolePlan(("host", "worker", "worker"))
    assert [plan.is_worker(r) for r in range(3)] == [False, True, True]
    sa = types.SimpleNamespace(skip_tokenizer_init=False)
    sa.override = lambda who, **k: vars(sa).update(k)
    monkeypatch.setenv("FLLIPER_FORMHP", "0")
    assert not partner_without_tokenizer(sa, 1) and sa.skip_tokenizer_init is False
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    assert partner_without_tokenizer(sa, 1) and sa.skip_tokenizer_init is True


def test_silencing_vllm_does_not_import_it(tmp_path, monkeypatch):
    """The V100 ranks' interpreter has vLLM installed beside it: quieting its log loaded it into each of them. (That the scheduler's import does not load it either: test_rank_template_1227.)"""
    from flliper.srt.utils import common, post_import_hook

    (tmp_path / "vllm").mkdir()
    (tmp_path / "vllm" / "__init__.py").write_text("")
    (tmp_path / "vllm" / "logger.py").write_text("import logging\nlogger = logging.getLogger('vllm')\nlogger.setLevel(logging.INFO)\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    for m in ("vllm", "vllm.logger"):
        monkeypatch.delitem(sys.modules, m, raising=False)
    try:
        common.suppress_other_loggers()
        assert "vllm" not in sys.modules
        assert importlib.import_module("vllm.logger").logger.level == 30                               # and whoever imports it finds it quiet
    finally:
        post_import_hook.uninstall("vllm.logger")
        for m in ("vllm", "vllm.logger"):
            sys.modules.pop(m, None)


def test_the_one_way_that_needs_vllm_still_gets_it(monkeypatch):
    """marlin_utils.MarlinLinearMethod.apply calls vLLM's marlin_gemm (every model uses this file, not only DeepSeek): it is imported there, with the same arguments, and its absence is an error
    there."""
    import torch

    from flliper.srt.layers.quantization import marlin_utils as M

    asked = []
    ops = types.ModuleType("vllm._custom_ops")
    ops.marlin_gemm = lambda *a: asked.append(a) or torch.full((a[4], a[5]), 2.0)
    pkg = types.ModuleType("vllm")
    pkg._custom_ops = ops
    layer = types.SimpleNamespace(B=torch.zeros(3), s=torch.zeros(1, 7), workspace=torch.zeros(4))
    method, x = M.MarlinLinearMethod.__new__(M.MarlinLinearMethod), torch.ones(2, 5, 6)
    monkeypatch.setitem(sys.modules, "vllm", None)                                                   # not installed
    with pytest.raises(ImportError):
        method.apply(layer, x)
    monkeypatch.setitem(sys.modules, "vllm", pkg)
    monkeypatch.setitem(sys.modules, "vllm._custom_ops", ops)
    out = method.apply(layer, x, bias=torch.ones(7))
    assert out.shape == (2, 5, 7) and bool((out == 3.0).all())
    (x2, b, s, w, m, n, k), = asked
    assert (tuple(x2.shape), m, n, k) == ((10, 6), 10, 7, 6) and b is layer.B and s is layer.s and w is layer.workspace
