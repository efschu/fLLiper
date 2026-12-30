# SPDX-License-Identifier: Apache-2.0
"""What ``pip install`` puts into the package is every file of ``python/flliper`` that the code can read.

``[tool.setuptools.package-data]`` named two folders, ``srt`` and ``jit_kernel``. The headers in ``flliper/kernels/jit/include`` (the JIT kernels of the
sparse attention are built against them), the tuned configurations in ``flliper/kernels/ops`` and ``flliper/test/long_prompt.txt`` were in neither. A
checkout has them, an installed package had not: the first kernel that includes one of these headers failed to compile. With ``.git`` next to the
sources setuptools-scm adds every tracked file, so only an archive or a copied tree showed it.

setuptools itself says here what it would pack (its ``build_py`` step, nothing is built), run on a copy of the tree without ``.git``."""

import json
import os
import pathlib
import re
import shutil
import subprocess
import sys

import pytest

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

PYTHON = pathlib.Path(__file__).resolve().parents[4] / "python"

#: files nothing reads at run time
UNREAD = {".clang-format", ".gitignore"}
#: what a build or a run leaves in a working tree
MADE = re.compile(r"(^|/)(__pycache__|build|[^/]*\.egg-info)(/|$)|\.(pyc|pyo|so|o)$|(^|/)_version\.py$")

ASK = """
import json, os, sys
os.chdir(sys.argv[1])
from setuptools import Distribution
d = Distribution({"script_name": "setup.py"})
d.parse_config_files()
b = d.get_command_obj("build_py")
b.ensure_finalized()
out = {os.path.normpath(m[2]) for m in b.find_all_modules()}
for _package, src, _build, names in b.data_files:
    out |= {os.path.normpath(os.path.join(src, n)) for n in names}
print("PACKED " + json.dumps(sorted(out)))
"""


def _tree():
    out = set()
    for d, dirs, files in os.walk(PYTHON / "flliper"):
        dirs[:] = [x for x in dirs if x != "__pycache__"]
        rel = os.path.relpath(d, PYTHON)
        out |= {f"{rel}/{f}" for f in files if not MADE.search(f"{rel}/{f}")}
    return out


@pytest.fixture(scope="module")
def packed(tmp_path_factory):
    pytest.importorskip("setuptools")
    src = tmp_path_factory.mktemp("package")
    shutil.copy(PYTHON / "pyproject.toml", src / "pyproject.toml")
    (src / "README.md").write_text("x")
    for f in _tree():                       # the names decide, not the contents
        p = src / f
        p.parent.mkdir(parents=True, exist_ok=True)
        p.touch()
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    r = subprocess.run([sys.executable, "-W", "ignore", "-c", ASK, str(src)], capture_output=True, text=True, env=env, timeout=300)
    line = [x for x in r.stdout.splitlines() if x.startswith("PACKED ")]
    assert line, (r.stdout + r.stderr)[-2000:]
    return set(json.loads(line[0][len("PACKED "):]))


def test_every_file_of_the_tree_is_in_the_package(packed):
    missing = sorted(f for f in _tree() - packed if os.path.basename(f) not in UNREAD)
    assert not missing, f"{len(missing)} files are in the tree and not in the package: {missing[:20]}"


def test_the_kernel_sources_find_their_headers_in_the_package(packed):
    """The class of file that broke: a ``.cuh`` of the package that includes a header by a name of the package."""
    roots = ["flliper/jit_kernel/include", "flliper/jit_kernel/csrc", "flliper/kernels/jit/include"]
    own = {f[len(r) + 1:].split("/")[0] for r in roots for f in _tree() if f.startswith(r + "/")}
    seen, lost = 0, []
    for f in sorted(packed):
        if not f.endswith((".cuh", ".cu", ".h", ".hpp")) or not f.startswith("flliper/jit_kernel/csrc/"):
            continue
        for inc in re.findall(r'^\s*#\s*include\s*<([^>]+)>', (PYTHON / f).read_text(errors="replace"), re.M):
            if inc.split("/")[0] not in own or "/" not in inc:
                continue
            seen += 1
            if not any(f"{r}/{inc}" in packed for r in roots):
                lost.append((f, inc))
    assert seen > 50 and not lost, (seen, lost[:10])


#: an outside module of the code below: the distribution the package has to ask for, by itself or through one it asks for
COMES_WITH = {"triton": "torch", "safetensors": "transformers", "tokenizers": "transformers", "regex": "transformers", "yaml": "transformers",
              "pyarrow": "datasets", "pynvml": "nvidia-ml-py", "zmq": "pyzmq", "flashinfer": "flashinfer-python", "sgl_kernel": "sglang-kernel",
              "torch_memory_saver": "torch-memory-saver", "cuda": "cuda-python"}
#: looked for and done without
OPTIONAL = {"vllm"}


def test_the_package_asks_for_every_module_the_expert_server_imports():
    """``greenlet`` was used by default and asked for by nobody: an installed package fell back to threads without a word."""
    import ast
    import tomllib

    name = lambda x: re.sub(r"[-_.]+", "-", re.split(r"[\s;<>=!\[~]", x.strip())[0]).lower()  # noqa: E731
    asked = {name(x) for x in tomllib.loads((PYTHON / "pyproject.toml").read_text())["project"]["dependencies"]}
    srt, lost, seen = PYTHON / "flliper" / "srt", {}, set()
    for p in [*srt.glob("formhp_*.py"), *srt.glob("layers/**/formhp_*.py"), *srt.glob("speculative/formhp_*.py")]:
        for n in ast.walk(ast.parse(p.read_text())):
            mods = [a.name for a in n.names] if isinstance(n, ast.Import) else [n.module] if isinstance(n, ast.ImportFrom) and not n.level else []
            for m in {m.split(".")[0] for m in mods if m} - set(sys.stdlib_module_names) - {"flliper"} - OPTIONAL:
                seen.add(m)
                if name(COMES_WITH.get(m, m)) not in asked:
                    lost.setdefault(m, p.name)
    assert "torch" in seen and "greenlet" in seen and not lost, lost
