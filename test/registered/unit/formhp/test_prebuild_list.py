# SPDX-License-Identifier: Apache-2.0
"""``python -m flliper.srt.prebuild`` compiles the server's own libraries ahead of the first start. Every library this tree can compile is in one of its two lists, or named beside them with the reason why it is not. What
the lists compile is written down by stand-ins for the compilers: nothing is really compiled, and no card is needed. What the tree has is read from the tree: source files, makefiles, calls of torch's extension builder."""
import ast
import fnmatch
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys

import pytest

import flliper
from flliper.srt import prebuild

ROOT = os.path.dirname(os.path.abspath(flliper.__file__))
SOURCES = (".cu", ".cpp", ".cc", ".cxx", ".c")
MAKEFILES = ("Makefile", "CMakeLists.txt")
BUILDERS = ("load", "load_inline")
LISTS = ("RTX", "V100")
ATTENTION = ("flliper.srt.models.deepseek_v41_prompt_attn", "build_library", {"kind": "cuda"})

#: runs a list in a process of its own, as the program does: ``argv`` = the list, the file it writes to, the tree
RUN = r"""
import hashlib, json, os, sys, types

import torch.utils.cpp_extension as X

name, record, root = sys.argv[1:]
say = lambda **k: open(record, "a").write(json.dumps(k) + "\n")


def builder(name, sources=(), *a, **k):
    f = sys._getframe(1)
    say(call=f"{os.path.relpath(f.f_code.co_filename, root)}:{f.f_code.co_name}", files=[os.path.abspath(s) for s in sources], sha=[hashlib.sha256(open(s, "rb").read()).hexdigest() for s in sources])
    return types.SimpleNamespace(__file__=f"<{name}>")


X.load = builder
X.load_inline = lambda name, *a, **k: _inline(name)


def _inline(name):
    f = sys._getframe(2)
    say(call=f"{os.path.relpath(f.f_code.co_filename, root)}:{f.f_code.co_name}", files=[], sha=[])
    return types.SimpleNamespace(__file__=f"<{name}>")


from flliper.srt import prebuild

for i, (module, function, args) in enumerate(getattr(prebuild, name)):
    say(job=[name, i])
    try:
        prebuild._call(module, function, args, {"RTX": ["8.6", "12.0"], "V100": ["7.0"]}[name])
    except Exception as exc:                         # (one that loads what it has built finds an empty file)
        say(failed=f"{type(exc).__name__}: {str(exc)[:300]}")
"""

#: a stand-in for a compiler: writes down where it is called and with what, and leaves an empty file under the name it is given. Asked for its version it is the real one
COMPILER = """#!/bin/sh
out=; prev=
for a in "$@"; do [ "$prev" = -o ] && out=$a; prev=$a; done
if [ -z "$out" ]; then [ -n "{real}" ] && exec "{real}" "$@"; echo 13.3.0; exit 0; fi
{{ printf 'cc\\t%s' "$PWD"; printf '\\t%s' "$@"; echo; }} >> "{record}"
: > "$out"
"""
MAKE = """#!/bin/sh
{{ printf 'make\\t%s' "$PWD"; printf '\\t%s' "$@"; echo; }} >> "{record}"
exec "{real}" "$@"
"""


def tree(root=ROOT):
    """What can be compiled here: source files and makefiles below ``root``, and "file:function" where torch's extension builder is called."""
    found = set()
    for folder, _dirs, names in os.walk(root):
        for n in names:
            path = os.path.join(folder, n)
            rel = os.path.relpath(path, root)
            if n.endswith(SOURCES) or n.endswith(".mk") or n in MAKEFILES:
                found.add(rel)
            elif n.endswith(".py") and rel.startswith("srt" + os.sep) and not n.startswith("test_"):
                with open(path, encoding="utf-8") as f:
                    text = f.read()
                if "cpp_extension" in text:
                    found |= {f"{rel}:{where}" for where in calls(ast.parse(text))}
    return found


def calls(node, inside="<module>"):
    """The functions in which torch's extension builder is called."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.Call):
            f = child.func
            if isinstance(f, ast.Name) and f.id in BUILDERS or isinstance(f, ast.Attribute) and f.attr in BUILDERS and isinstance(f.value, ast.Attribute) and f.value.attr == "cpp_extension":
                yield inside
        yield from calls(child, child.name if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) else inside)


def included(files, root=ROOT):
    """``files`` and what they include of the tree, however deep."""
    found, todo = set(), list(files)
    while todo:
        rel = todo.pop()
        if rel in found or not os.path.isfile(os.path.join(root, rel)):
            continue
        found.add(rel)
        with open(os.path.join(root, rel), encoding="utf-8", errors="replace") as f:
            todo += [os.path.normpath(os.path.join(os.path.dirname(rel), n)) for n in re.findall(r'^[ \t]*#[ \t]*include[ \t]*"([^"]+)"', f.read(), re.M)]
    return found


def lost(have, made):
    """What of ``have`` is neither built nor named with a reason."""
    return sorted(s for s in have - made if not any(fnmatch.fnmatchcase(s, p) for p in prebuild.NOT_HERE))


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    """(list, number of the entry) -> what it has compiled, as :func:`tree` names it."""
    make = shutil.which("make")
    if make is None:
        pytest.skip("needs make: it says what a makefile compiles")
    runs = [(name, tmp_path_factory.mktemp(name)) for name in LISTS]
    runs = [(start(name, tmp, make), str(tmp / "record")) for name, tmp in runs]
    out = {}
    for run, record in runs:
        _said, err = run.communicate(timeout=600)
        assert run.returncode == 0, err[-3000:]
        out.update(read(record))
    return out


def start(name, tmp, make):
    record, bin_ = str(tmp / "record"), tmp / "cuda" / "bin"
    bin_.mkdir(parents=True)
    for n in ("nvcc", "g++", "gcc", "cc", "c++"):
        (bin_ / n).write_text(COMPILER.format(record=record, real=shutil.which(n) or ""))
    (bin_ / "make").write_text(MAKE.format(record=record, real=make))
    for f in bin_.iterdir():
        f.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if not re.fullmatch(r"FLLIPER_.*(_SO|_DIR|_CACHE)|MAKEFLAGS|MAKELEVEL|ARCH", k)}
    env.update({"NVCC": str(bin_ / "nvcc"), "FLLIPER_V100_NVCC": str(bin_ / "nvcc"), "CXX": str(bin_ / "g++"), "CC": str(bin_ / "gcc"), "CUDA_HOME": str(tmp / "cuda"), "CUDA_VISIBLE_DEVICES": "",
                "PATH": f"{bin_}{os.pathsep}{env.get('PATH', '')}", "PYTHONPATH": os.pathsep.join([os.path.dirname(ROOT), env.get("PYTHONPATH", "")])})
    for k, d in (("HOME", "home"), ("TMPDIR", "tmp"), ("XDG_CACHE_HOME", "cache")):
        (tmp / d).mkdir()
        env[k] = str(tmp / d)
    (tmp / "run.py").write_text(RUN)
    return subprocess.Popen([sys.executable, str(tmp / "run.py"), name, record, ROOT], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def read(record):
    """(list, number of the entry) -> what it had compiled."""
    by_bytes, out, now = {}, {}, None
    for rel in tree():
        if ":" not in rel:
            with open(os.path.join(ROOT, rel), "rb") as f:
                by_bytes[hashlib.sha256(f.read()).hexdigest()] = rel
    with open(record, encoding="utf-8") as f:
        for line in f.read().splitlines():
            if line.startswith("{"):
                line = json.loads(line)
                if "job" in line:
                    now = out.setdefault(tuple(line["job"]), set())
                elif "call" in line:
                    now |= {line["call"]} | {by_bytes[h] for h in line["sha"] if h in by_bytes}         # (a source may be compiled from a copy)
                continue
            tool, folder, *args = line.split("\t")
            if tool == "make":
                folder = args[args.index("-C") + 1] if "-C" in args else folder
                files = [args[args.index("-f") + 1]] if "-f" in args else ["Makefile"]
            else:
                files = [a for a in args if a.endswith(SOURCES)]
            now |= included({os.path.relpath(os.path.join(folder, n), ROOT) for n in files})
    return out


def test_every_library_is_in_a_list_or_named_with_a_reason(made):
    have, built = tree(), set().union(*made.values())
    assert not lost(have, built), "neither compiled by flliper.srt.prebuild (RTX, V100) nor named in its NOT_HERE"
    idle = [p for p in prebuild.NOT_HERE if not any(fnmatch.fnmatchcase(s, p) for s in have - built)]
    assert not idle, "NOT_HERE names what is not there, or what the lists compile"
    assert all(len(why) > 10 for why in prebuild.NOT_HERE.values())


def test_every_entry_compiles_something_of_its_own(made):
    jobs = [(name, i) for name in LISTS for i in range(len(getattr(prebuild, name)))]
    assert sorted(made) == sorted(jobs) and all(made.values()), [getattr(prebuild, n)[i] for n, i in jobs if not made.get((n, i))]
    for name in LISTS:
        what = [frozenset(made[name, i]) for i in range(len(getattr(prebuild, name)))]
        assert len(set(what)) == len(what)


@pytest.mark.parametrize("new", ["srt/layers/moe/formhp_csrc/formhp_new.mk", "srt/layers/moe/formhp_csrc/formhp_new.cu", "srt/models/new.py:_build", "srt/new/CMakeLists.txt"])
def test_one_that_somebody_adds_and_forgets_is_missed(made, new):
    assert lost(tree() | {new}, set().union(*made.values())) == [new]


def test_the_tree_is_read_as_the_compilers_see_it(tmp_path):
    (tmp_path / "srt" / "k").mkdir(parents=True)
    (tmp_path / "srt" / "k" / "a.cu").write_text('#include "b.cuh"\n  #  include "../c.h"\n// #include "d.h"\n#include <e.h>\n')
    (tmp_path / "srt" / "k" / "b.cuh").write_text('#include "a.cu"\n')
    for n in ("c.h", "d.h", "e.h"):
        (tmp_path / "srt" / n).write_text("")
        (tmp_path / "srt" / "k" / n).write_text("")
    (tmp_path / "srt" / "k" / "a.mk").write_text("")
    (tmp_path / "srt" / "m.py").write_text("import torch.utils.cpp_extension\nfrom torch.utils.cpp_extension import load\nx = load(name='x')\ndef f():\n    def g():\n"
                                           "        return torch.utils.cpp_extension.load_inline(name='y')\n    json.load(z)\n")
    (tmp_path / "srt" / "n.py").write_text("import json\njson.load(x)\nload(y)\n")
    assert tree(str(tmp_path)) == {"srt/k/a.cu", "srt/k/a.mk", "srt/m.py:<module>", "srt/m.py:g"}
    assert included({"srt/k/a.cu"}, str(tmp_path)) == {"srt/k/a.cu", "srt/k/b.cuh", "srt/c.h"}


def test_the_attention_kernel_is_built_for_every_card_by_its_own_compiler(made):
    """A V100 has not the tensor cores of the others: its launch is another file (and the prompt's streams go into both libraries)."""
    csrc = "srt/layers/moe/formhp_csrc/"
    assert made["RTX", prebuild.RTX.index(ATTENTION)] == {csrc + n for n in ("formhp_ds41_attn.mk", "formhp_ds41_attn.cu", "formhp_ds41_attn.cuh", "formhp_ds41_round.cuh", "formhp_ds41_streams.cuh")}
    here = [files for (name, _i), files in made.items() if name == "V100" and any("ds41_attn" in f for f in files)]
    assert here == [{csrc + n for n in ("formhp_ds41_attn_sm70.cu", "formhp_ds41_attn_sm70.cuh", "formhp_ds41_attn.cuh", "formhp_ds41_streams.cuh")}]
