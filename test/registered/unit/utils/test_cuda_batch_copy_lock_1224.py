"""ONE lock over the driver's batched copies (flliper/srt/utils/cuda_batch_copy).

NVBug 7147021 (https://github.com/NVIDIA/cuCascade/issues/313): Xid 32, or silently wrong data with several streams at work, on the driver of our Marlin cards (595.58.03) and on 580.82.07; a
self-test with a handful of pieces does not find it.

The tree is walked here: every file that names one of these calls in its CODE (comments and docstrings do not count) has to be one of the four known ones and has to ask the lock in front of the
call. The Python ways are driven with the lock closed and with it open, the C++ word is compiled.
"""

from __future__ import annotations

import ctypes
import io
import os
import re
import shutil
import subprocess
import tokenize
from pathlib import Path

import pytest

import flliper
from flliper.srt import formhp_pdv100_worker as W
from flliper.srt.pdflip import weight_exchange_transport as tp
from flliper.srt.server_args import ServerArgs
from flliper.srt.utils import cuda_batch_copy as lock
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=40, suite="base-a-test-cpu")
ROOT = Path(flliper.__file__).resolve().parents[2]
CALL = re.compile(r"\bcud?a?Memcpy(3D)?BatchAsync(_v2)?(_ptsz)?\b|\bcuMemcpy(3D)?BatchAsync(_v2)?(_ptsz)?\b")
PY = {"python/flliper/srt/formhp_pdv100_worker.py", "python/flliper/srt/pdflip/weight_exchange_transport.py"}
CC = {"python/flliper/jit_kernel/csrc/kvcacheio/staged_write_back.cuh", "sgl-kernel/csrc/kvcacheio/transfer.cu"}


def _py_code(text: str) -> str:
    """The code of a Python file: its names, and its strings only where they are one word (what getattr, hasattr and dlsym take); no comments, no docstrings, no messages."""
    out = []
    for t in tokenize.generate_tokens(io.StringIO(text).readline):
        if t.type == tokenize.NAME:
            out.append(t.string)
        elif t.type == tokenize.STRING:
            s = t.string.strip("rbuRBUfF").strip("\"'")
            if re.fullmatch(r"\w+", s):
                out.append(s)
    return " ".join(out)


def _cc_code(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    return re.sub(r"//[^\n]*", " ", text)


def _callers(root: Path):
    py, cc = set(), set()
    for top in ("python/flliper", "sgl-kernel", "csrc", "rust", "tools", "scripts"):
        for dirpath, dirs, files in os.walk(root / top):
            dirs[:] = [d for d in dirs if d not in ("__pycache__", ".git", "target", "node_modules", "3rdparty")]
            for name in files:
                end = os.path.splitext(name)[1]
                if end not in (".py", ".cu", ".cuh", ".cpp", ".cc", ".cxx", ".c", ".h", ".hpp", ".rs", ".in"):
                    continue
                path = Path(dirpath) / name
                try:
                    text = path.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                if "BatchAsync" not in text:
                    continue
                code = _py_code(text) if end == ".py" else _cc_code(text)
                if CALL.search(code):
                    (py if end == ".py" else cc).add(path.relative_to(root).as_posix())
    return py, cc


@pytest.fixture(autouse=True)
def _closed(monkeypatch):
    monkeypatch.delenv(lock.ENV, raising=False)
    monkeypatch.setattr(lock, "_SAID", set())
    tp.reset_batch_copier_cache()
    yield
    tp.reset_batch_copier_cache()


# ------------------------------------------------------------------------------------------------------------------------------------------------ the tree
def test_every_way_to_such_a_call_asks_the_lock():
    py, cc = _callers(ROOT)
    here = {n for n in CC if (ROOT / n.split("/")[0]).is_dir()}                            # an installed tree has no sgl-kernel sources
    assert py == PY and cc == here, "a new way to the driver's batched copies: it asks flliper/srt/utils/cuda_batch_copy first, copies piece by piece when told no, and is named here"
    for name in py:
        code = _py_code((ROOT / name).read_text(encoding="utf-8"))
        assert "cuda_batch_copy why_not" in code, name


@pytest.mark.parametrize("name, body, call", [
    ("python/flliper/jit_kernel/csrc/kvcacheio/staged_write_back.cuh", "inline bool try_copy_page_first_pages_batch(", "call_cuda_memcpy_batch_async("),
    ("sgl-kernel/csrc/kvcacheio/transfer.cu", "inline void transfer_kv_page_first_direct_impl(", "cudaMemcpyBatchAsync"),
])
def test_the_cxx_ways_leave_in_front_of_the_call(name, body, call):
    if not (ROOT / name).exists():
        pytest.skip("no sources of the kernel library in this tree")
    code = _cc_code((ROOT / name).read_text(encoding="utf-8"))
    fn = code[code.index(body):]
    asked = re.search(r"if \(!batch_copy_unlocked\(\)\) \{\s*(return false;|fallback_to_page_copy\(\);\s*return;)\s*\}", fn)
    assert asked and asked.end() < fn.index(call)
    assert len(re.findall(r"dlsym\([^)]*cudaMemcpyBatchAsync", code)) == 1                 # and there is no second way to the symbol in the file


def test_the_walk_finds_a_new_way(tmp_path):
    for top, name, text in (("python/flliper", "a.py", 'fn = getattr(lib, "cudaMemcpyBatchAsync")\n'), ("python/flliper", "b.py", "rc = drv.cuMemcpy3DBatchAsync_v2(n)\n"),
                            ("python/flliper", "only_words.py", '"""about cudaMemcpyBatchAsync"""\n# cudaMemcpyBatchAsync\nx = "it calls cudaMemcpyBatchAsync"\n'),
                            ("sgl-kernel/csrc", "c.cu", "void f() { cuMemcpyBatchAsync(d, s); }\n"), ("csrc", "only_words.h", "// cudaMemcpyBatchAsync\n/* cuMemcpyBatchAsync */\n")):
        (tmp_path / top).mkdir(parents=True, exist_ok=True)
        (tmp_path / top / name).write_text(text)
    assert _callers(tmp_path) == ({"python/flliper/a.py", "python/flliper/b.py"}, {"sgl-kernel/csrc/c.cu"})


# ------------------------------------------------------------------------------------------------------------------------------------------------ the word
@pytest.mark.parametrize("value, opened", [(None, False), ("", False), ("0", False), ("1", True), ("true", False), ("10", False), (" 1 ", True)])
def test_exactly_one_opens_it(monkeypatch, value, opened):
    env = {} if value is None else {lock.ENV: value}
    assert lock.unlocked(env) is opened and bool(lock.why_not("here", env)) is not opened


def test_a_closed_way_says_so_once(caplog):
    caplog.set_level("INFO", logger=lock.logger.name)
    assert "NVBug 7147021" in lock.why_not("the test") and "NVBug 7147021" in lock.why_not("the test") and lock.why_not("another")
    said = [r.getMessage() for r in caplog.records if lock.MARK in r.getMessage()]
    assert len(said) == 2 and "the test copies piece by piece" in said[0] and lock.ENV in said[0]


@pytest.mark.skipif(shutil.which("g++") is None, reason="no compiler")
@pytest.mark.parametrize("name", sorted(CC))
def test_the_cxx_word_is_the_same(tmp_path, name):
    if not (ROOT / name).exists():
        pytest.skip("no sources of the kernel library in this tree")
    text = (ROOT / name).read_text(encoding="utf-8")
    fn = re.search(r"inline bool batch_copy_unlocked\(\) \{.*?\n\}\n", text, re.S).group(0)
    (tmp_path / "w.cpp").write_text("#include <cstdlib>\n" + fn + "int main() { return batch_copy_unlocked() ? 7 : 3; }\n")
    subprocess.run(["g++", "-o", str(tmp_path / "w"), str(tmp_path / "w.cpp")], check=True)
    for value, code in ((None, 3), ("", 3), ("0", 3), ("1", 7), ("10", 3), ("true", 3)):
        env = {k: v for k, v in os.environ.items() if k != lock.ENV}
        if value is not None:
            env[lock.ENV] = value
        assert subprocess.run([str(tmp_path / "w")], env=env).returncode == code, value


# ------------------------------------------------------------------------------------------------------------------------------------------------ the Python ways
class _Runtime:
    """A CUDA 12.9 runtime that has the call: who gets as far as asking for its version is past the lock."""

    def __init__(self):
        self.asked = []
        self.cudaMemcpyBatchAsync = lambda *a: self.asked.append("copy") or 0

        def version(p):
            self.asked.append("version")
            ctypes.cast(p, ctypes.POINTER(ctypes.c_int))[0] = 12090
            return 0

        self.cudaRuntimeGetVersion = version


def test_the_v100_stage_goes_piece_by_piece(monkeypatch):
    from flliper.srt import formhp_pdv100_kvshm as kvs

    rt = _Runtime()
    monkeypatch.setattr(kvs, "_cudart_lib", lambda: rt)
    monkeypatch.setenv("FLLIPER_PDV100_BATCH_COPY", "1")                                   # its own switch does not open the lock
    bc = W.BatchCopy(0)
    assert bc.fn is None and not bc.ok and "NVBug 7147021" in bc.why and not rt.asked
    assert "NVBug 7147021" in bc.selftest("cpu") and bc([1], [2], [3], 4) is False
    monkeypatch.setenv(lock.ENV, "1")
    bc = W.BatchCopy(0)
    assert bc.fn is rt.cudaMemcpyBatchAsync and rt.asked == ["version"] and bc.why == "found, not tested yet"


def test_the_weight_exchange_gets_no_copier(monkeypatch):
    ops = tp.CudartDeviceOps.__new__(tp.CudartDeviceOps)
    ops.path = "libcudart.so.13"
    ops.lib = ops.lib_held = _Runtime()
    copier, why = ops.batch_copier(0)
    assert copier is None and "NVBug 7147021" in why and not ops.lib.asked
    assert tp.get_batch_copier(ops, 0) == (None, why)


def test_the_flag_of_the_host_cache_alone_does_not_bring_the_route_back(monkeypatch):
    from unittest import mock

    def layout():
        a = ServerArgs(model_path="dummy", enable_hierarchical_cache=True, hicache_storage_backend="file", hicache_mem_layout="page_first_direct", hicache_allow_page_first_direct=True)
        with mock.patch("flliper.srt.server_args.is_cuda", return_value=True):
            a._handle_hicache()
        return a.hicache_mem_layout

    assert layout() == "layer_first"
    monkeypatch.setenv(lock.ENV, "1")
    assert layout() == "page_first_direct"
