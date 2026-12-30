# SPDX-License-Identifier: Apache-2.0
"""What DeepSeek-V4.1's modules and the kernels of its GGUF experts make up for the questions they ask at a start names its type. torch's default type is the loaded model's while it is loaded (model_loader.utils.set_default_torch_dtype: bf16) and fp32 in a test: numbers that name
none are others there than here, and the question is answered by an error no test has seen."""
import ast
import pathlib

import pytest

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

ROOT = pathlib.Path(__file__).resolve().parents[4] / "python" / "flliper"
FILES = sorted((ROOT / "srt" / "models").glob("deepseek_v41*.py")) + [ROOT / "kernels" / "ops" / "sampling" / n for n in ("row_sampler.py", "row_taker.py")] + [ROOT / "srt" / "speculative" / "formhp_row_sampler.py"] + \
    sorted((ROOT / "srt" / "expfmt" / "kernel_impl").glob("gguf_*.py"))
ALWAYS, WITH_A_FRACTION = {"rand", "randn", "normal", "zeros", "ones", "empty", "eye", "linspace", "logspace"}, {"full", "tensor", "as_tensor", "scalar_tensor", "arange"}
#: (file, what stands in the line): the type of the model is meant, or it is made while the server answers and never at a start
MEANT = {("deepseek_v41_vision.py", "nn.Parameter("), ("deepseek_v41_rows.py", 'device="meta"'), ("deepseek_v41_direction.py", '"placeholders"'), ("deepseek_v41_server.py", "home = torch.empty(0).device"),
         ("deepseek_v41.py", "pre = torch.zeros((T, c.hc), device=self.device)"), ("deepseek_v41_pd.py", "self.pre = torch.zeros((n, c.hc), device=self.h.device)"), ("deepseek_v41_trace.py", "generator=torch.Generator().manual_seed(1229)"),
         ("gguf_arena.py", "dead = torch.rand((T, K), generator=gen) < 0.65")}


def _fraction(n: ast.AST) -> bool:
    return any(isinstance(x, ast.Constant) and isinstance(x.value, float) or isinstance(x, ast.BinOp) and isinstance(x.op, ast.Div) or isinstance(x, ast.Call) and getattr(x.func, "id", "") == "float" for x in ast.walk(n))


def without_a_type(source: str):
    """(line, its text) of every call of torch's in ``source`` that takes the default type for numbers with a fraction."""
    lines, out = source.splitlines(), []
    for n in ast.walk(ast.parse(source)):
        f = getattr(n, "func", None)
        if not (isinstance(n, ast.Call) and isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id == "torch") or any(k.arg in ("dtype", None) for k in n.keywords):
            continue
        if any(isinstance(a, ast.Attribute) and getattr(a.value, "id", "") == "torch" for a in n.args):          # (named by its place)
            continue
        if f.attr in ALWAYS or f.attr in WITH_A_FRACTION and any(_fraction(a) for a in (n.args[1:] if f.attr == "full" else n.args)):
            out.append((n.lineno, lines[n.lineno - 1].strip()))
    return sorted(out)


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.name)
def test_every_number_made_up_names_its_type(path):
    bad = [(line, text[:160]) for line, text in without_a_type(path.read_text(encoding="utf-8")) if not any(path.name == f and what in text for f, what in MEANT)]
    assert not bad, f"{path.name}: torch's default type is the model's while it is loaded: {bad}"


def test_it_sees_one():
    """The line that kept a server from drawing its drafts, and others of its kind."""
    seen = without_a_type("import torch\na = l.scatter_(1, peaks, 9.0 + 5.0 * torch.rand(rows, 24, generator=g))\nb = torch.linspace(0, n - 1, k).long()\nc = torch.full((3,), 0.5)\nd = torch.tensor([1.0, 2.0])\n"
                          "e = torch.full((3,), -1)\nf = torch.zeros(3, torch.float32)\ng = torch.rand(3, dtype=torch.float32)\nh = torch.arange(5)\ni = torch.tensor([1, 2])\n")
    assert [line for line, _text in seen] == [2, 3, 4, 5]
