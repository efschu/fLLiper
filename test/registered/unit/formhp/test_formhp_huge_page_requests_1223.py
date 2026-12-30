# SPDX-License-Identifier: Apache-2.0
"""qwen-uebertrag-1223 (q7b): who asks the kernel for 2 MiB pages, and when are they first written.

The same trap three times: numpy's arrays while a GGUF loads (25.09., 670 s of kernel time), numpy's arrays while serving (30.09.), the reserve rows of the host RAM (23.12., the start of the
Qwen died after 169 s). With the host's THP defrag=madvise the FIRST WRITE of an advised page searches for a free 2 MiB block at once, in the thread that writes; on a host that has run for a day
beside tens of GiB of pinned memory there is none, and each write pays 0.1 s and more. So a mapping may ask for huge pages only when nobody waits for its first write: while the server loads, never
in a round, in a grow, or in anything with a deadline.

This test finds every request in the tree. A new one fails here until it stands in ALLOWED with the reason why its first write cannot stall anybody."""
from __future__ import annotations

import ast
import os
import re

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import flliper.srt as srt

ROOT = os.path.dirname(os.path.abspath(list(srt.__path__)[0]))              # (flliper.srt has no __init__.py: no __file__ either)
#: (file, function) -> why its first write stalls nobody. Gone through on 23.12. with the log of boot 8eff6d0d80
ALLOWED = {
    ("srt/layers/moe/formhp_cpu_store.py", "build_cpu_tier"): "the CPU tier's arena, read from the checkpoint by a background thread while the weights load (0.10 s in that boot: no CPU experts)",
    ("srt/layers/moe/formhp_cpu_tier.py", "place"): "the same arena on the way without the store; one call, in the construction of the CPU pools (formhp_construct), before the server listens",
    ("srt/layers/moe/formhp_peer_cold.py", "_map_file"): "the shared cold file, written once in the construction; shared memory gets huge pages only where the host's shmem_enabled allows it (never, on 23.12.)",
    ("srt/layers/moe/formhp_peer_cold.py", "_open_round"): "the same file on the rank that creates it",
}
SKIP = ("multimodal_gen",)


def _is_request(call: ast.Call) -> bool:
    """``x.madvise(... HUGEPAGE ...)`` or libc's ``madvise(..., 14)``; MADV_NOHUGEPAGE (15) is the opposite."""
    f = call.func
    name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
    if "madvise" not in str(name).lower():
        return False
    for a in list(call.args) + [k.value for k in call.keywords]:
        for n in ast.walk(a):
            word = n.attr if isinstance(n, ast.Attribute) else n.id if isinstance(n, ast.Name) else n.value if isinstance(n, ast.Constant) else None
            if isinstance(word, str) and "HUGEPAGE" in word and "NOHUGEPAGE" not in word:
                return True
            if word == 14 and not isinstance(word, bool):
                return True
    return False


def requests_in(src: str):
    """The functions of one Python source that ask for huge pages."""
    out = []

    def walk(node, fn):
        for c in ast.iter_child_nodes(node):
            inner = c.name if isinstance(c, (ast.FunctionDef, ast.AsyncFunctionDef)) else fn
            if isinstance(c, ast.Call) and _is_request(c):
                out.append(fn)
            walk(c, inner)

    walk(ast.parse(src), "<module>")
    return out


def requests_in_c(src: str):
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    src = re.sub(r"//[^\n]*", "", src)
    return re.findall(r"\bmadvise\s*\([^;]*?(?:MADV_HUGEPAGE|,\s*14\s*\))", src)


def _tree():
    for d, ds, fs in os.walk(ROOT):
        ds[:] = [x for x in ds if x not in SKIP and x != "__pycache__"]
        for f in fs:
            p = os.path.join(d, f)
            yield os.path.relpath(p, ROOT), p


def test_every_request_for_huge_pages_is_known():
    found = {}
    for rel, p in _tree():
        if rel.endswith(".py"):
            src = open(p, encoding="utf-8", errors="replace").read()
            if "madvise" in src:
                for fn in requests_in(src):
                    found[(rel, fn)] = found.get((rel, fn), 0) + 1
        elif rel.endswith((".c", ".cc", ".cpp", ".h", ".hpp", ".cu", ".cuh")):
            src = open(p, encoding="utf-8", errors="replace").read()
            if "madvise" in src and requests_in_c(src):
                found[(rel, "<c>")] = 1
    new = sorted(set(found) - set(ALLOWED))
    assert not new, f"asks for 2 MiB pages: {new} -- when is this memory first written, and who waits for it? See the head of this file"
    assert not sorted(set(ALLOWED) - set(found)), "an entry of ALLOWED is gone from the tree: take it out"


def test_the_finder_sees_every_way_of_asking():
    assert requests_in("def f(mm):\n    mm.madvise(mmap.MADV_HUGEPAGE)\n") == ["f"]
    assert requests_in("def f(mm):\n    mm.madvise(getattr(mmap, 'MADV_HUGEPAGE', 14))\n") == ["f"]
    assert requests_in("def f(a, n):\n    libc.madvise(ctypes.c_void_p(a), ctypes.c_size_t(n), 14)\n") == ["f"]
    assert requests_in("def f(a, n):\n    _madvise(a, n, _MADV_HUGEPAGE)\n") == ["f"]
    assert requests_in("def f(mm):\n    def g():\n        mm.madvise(MADV_HUGEPAGE)\n    g()\n") == ["g"]
    assert requests_in("def f(mm):\n    mm.madvise(mmap.MADV_NOHUGEPAGE)\n    mm.madvise(mmap.MADV_DONTNEED)\n") == []
    assert requests_in("def f(mm):\n    mm.madvise(getattr(mmap, 'MADV_NOHUGEPAGE', 15))\n") == []
    assert requests_in_c("void f() { madvise(p, n, MADV_HUGEPAGE); }") and requests_in_c("madvise(p, n, 14);")
    assert not requests_in_c("// madvise(p, n, MADV_HUGEPAGE)\nmadvise(p, n, MADV_DONTNEED);")


def test_the_place_of_23_12_would_have_been_found():
    old = ("def append_reserve_rows(cpu_arenas, tables, source=None):\n    mm = _mmap.mmap(-1, 1 << 21, flags=_mmap.MAP_PRIVATE | _mmap.MAP_ANONYMOUS)\n    try:\n"
           "        mm.madvise(_mmap.MADV_HUGEPAGE)\n    except (OSError, AttributeError):\n        pass\n")
    assert requests_in(old) == ["append_reserve_rows"] and ("srt/formhp_kv_elastic.py", "append_reserve_rows") not in ALLOWED
