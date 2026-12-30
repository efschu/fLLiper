# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1223: the memory plan runs on EVERY rank, also on the V100 workers, whose environment has neither sgl_kernel nor flashinfer.

THE METAL (23.12., the first start of Qwen behind Mistral Large 5's changes): ranks 3 and 4 died in formhp_plan.peer_prefill_transient_mib_for -> formhp_peer_scratch.
planned_marlin_call -> the import of fused_marlin_moe, which takes sgl_kernel at module level as soon as a card is there. The plan wanted three lines of arithmetic from it (c9765eb9c7);
they stand in layers/moe/marlin_call_rules now.

  * the plan's peer posts come out without the two libraries, with a card present, and are the numbers a rank with them gets;
  * no function of the plan, the construction or the ledger imports a module that takes one of the libraries at module level, but for the two places named here."""
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="stage-a-test-cpu")

import ast
import json
import os
import pathlib
import subprocess
import sys
import textwrap

import pytest

import flliper

ROOT = pathlib.Path(flliper.__file__).parent
LIBS = ("sgl_kernel", "flashinfer")

_RANK = textwrap.dedent(
    """
    import importlib.abc, json, sys, types
    class Missing(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if BLOCK and name.split(".")[0] in ("sgl_kernel", "flashinfer"): raise ModuleNotFoundError(f"No module named {name!r}", name=name)
    BLOCK = sys.argv[1] == "1"
    sys.meta_path.insert(0, Missing())
    import torch
    import flliper.srt.configs                                               # transformers' lazy imports look for the card's libraries themselves: before there is one
    import flliper.srt.utils as U
    import flliper.srt.utils.common as C
    torch.cuda.is_available = lambda: True                                   # a card is there, a V100: what the module-level imports ask
    C.get_device_capability_no_init = lambda *a: (7, 0)
    for m in (U, C): m.is_cuda = lambda: True
    from flliper.srt import formhp_plan as P
    from flliper.srt.expfmt import entry
    out = []
    kinds = ({}, {"is_gated": False, "activation": "clamped_relu2", "clamp_limit": 16.0})
    for words, geo in zip(kinds, (types.SimpleNamespace(num_experts=512, top_k=10, hidden=2560, moe_intermediate=640), types.SimpleNamespace(num_experts=512, top_k=10, hidden=768, moe_intermediate=4096))):
        entry.current_kernel_words = lambda words=words: dict(words)
        out.append(P.peer_prefill_transient_mib_for(geo))
    loaded = sorted(m for m in sys.modules if m.split(".")[0] in ("sgl_kernel", "flashinfer") or m.endswith("fused_marlin_moe"))
    print("RES", json.dumps([out, loaded]))
    """
)


def _rank(block: bool):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=os.pathsep.join([str(ROOT.parent), os.environ.get("PYTHONPATH", "")]))
    p = subprocess.run([sys.executable, "-c", _RANK, "1" if block else "0"], env=env, capture_output=True, text=True, timeout=600)
    line = [l for l in p.stdout.splitlines() if l.startswith("RES ")]
    assert line, p.stderr[-2500:]
    return json.loads(line[0][4:])


def test_the_peer_posts_come_out_without_the_libraries():
    got, loaded = _rank(True)
    want, _ = _rank(False)
    assert loaded == [] and got == want and all(x > 0 for x in got)
    # what the call itself would hold: 2048 rows x 10 lanes of BF16, the second cache and the larger of the first product and the output
    from flliper.srt.layers.moe.marlin_call_rules import marlin_cache_numels

    assert marlin_cache_numels(2048, 10, 2560, 640, 1280, False) == (2048 * 10 * 2560, 2048 * 10 * 640)
    assert marlin_cache_numels(2048, 10, 768, 4096, 4096, True) == (2048 * 10 * 768, 2048 * 10 * 4096)


def _takes_a_library(path: pathlib.Path):
    """The module-level imports of the libraries that nothing catches (also behind ``if is_cuda``)."""
    def walk(body):
        for b in body:
            if isinstance(b, ast.Try) and b.handlers:
                continue
            if isinstance(b, (ast.If, ast.With, ast.Try)):
                yield from walk(b.body)
                yield from walk(getattr(b, "orelse", []))
            elif isinstance(b, ast.ImportFrom) and b.module and b.module.split(".")[0] in LIBS:
                yield b.lineno
            elif isinstance(b, ast.Import) and any(a.name.split(".")[0] in LIBS for a in b.names):
                yield b.lineno
    return list(walk(ast.parse(path.read_text(encoding="utf-8")).body))


#: (file, function): why its import is no danger to a rank without the libraries
KNOWN = {
    ("srt/formhp_construct.py", "_native_fp8_refusal"): "asks whether the native FP8 path exists; its caller takes any failure as no",
    ("srt/layers/moe/formhp_peer_scratch.py", "_fm"): "only for a device the caller holds (marlin_use_atomic_add)",
}


@pytest.mark.parametrize("name", ["srt/formhp_plan.py", "srt/formhp_construct.py", "srt/formhp_chunk_fit.py", "srt/formhp_vram_ledger.py", "srt/layers/moe/formhp_peer_scratch.py",
                                  "srt/layers/moe/marlin_call_rules.py", "srt/formhp_expert_format.py", "srt/formhp_selftest_report.py", "srt/expfmt/entry.py"])
def test_nobody_on_the_plans_way_takes_a_library_by_the_back_door(name):
    path = ROOT / name
    if not path.exists():
        pytest.skip("not in this tree")
    assert _takes_a_library(path) == []
    found = {}
    for fn in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for n in ast.walk(fn):
            mods = [n.module] if isinstance(n, ast.ImportFrom) and n.module and not n.level else [a.name for a in n.names] if isinstance(n, ast.Import) else []
            if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "import_module" and n.args and isinstance(n.args[0], ast.Constant):
                mods.append(str(n.args[0].value))
            for m in mods:
                if not m.startswith("flliper."):
                    continue
                src = ROOT.parent.joinpath(*m.split("."))
                src = src.with_suffix(".py") if src.with_suffix(".py").exists() else src / "__init__.py"
                if src.exists() and _takes_a_library(src):
                    found[(name, fn.name)] = m
    assert set(found) <= set(KNOWN), {k: v for k, v in found.items() if k not in KNOWN}


def test_the_plan_never_asks_for_the_calls_module():
    """``planned_marlin_call(None, device=None)`` is the plan's question (a seat it does not hold): it must not reach ``_fm``."""
    from flliper.srt.layers.moe import formhp_peer_scratch as ps

    real, ps._fm = ps._fm, lambda: pytest.fail("the plan loaded fused_marlin_moe")
    try:
        assert ps.planned_marlin_call(None, device=None)[0] in (True, False)
        assert ps.cache_numels(16, 10, 768, 4096, False, True) == (16 * 10 * 768, 16 * 10 * 4096)
    finally:
        ps._fm = real
