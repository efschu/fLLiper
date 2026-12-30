"""nemochonk-1222 (pd84): the CPU kernels' libraries stay between two boots, bound to source, flags and compiler, and are whole or built again
(formhp_cpu_lib_cache).

Every boot was silent for ~23 s: all ranks compiled the same two files again (py-spy 22.12.), their directory lay in the container.
 The host had been switched off hard ten minutes
before: a file cut short must not stop a boot for good.

A real g++ and the real modules; mutants: the compiler not in the name, the wholeness not asked."""

from __future__ import annotations

import builtins
import ctypes
import importlib
import os
import re
import shutil
import stat
import subprocess

import pytest

from flliper.srt import formhp_bg_cpp as BG
from flliper.srt import formhp_cpu_lib_cache as LC
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

GXX = shutil.which("g++")
pytestmark = pytest.mark.skipif(GXX is None, reason="no g++")


@pytest.fixture(autouse=True)
def _own_dir(tmp_path, monkeypatch):
    monkeypatch.setenv(LC.ENV, str(tmp_path / "libs"))
    monkeypatch.delenv("CXX", raising=False)
    LC.compiler_tag.cache_clear()
    yield
    LC.compiler_tag.cache_clear()


def _other_compiler(tmp_path, says="g++ (Another) 99.1"):
    """A compiler that says it is another one and compiles like ours."""
    p = tmp_path / "bin" / "g++"
    p.parent.mkdir(exist_ok=True)
    p.write_text(f'#!/bin/sh\nif [ "$1" = --version ]; then echo "{says}"; exit 0; fi\nexec {GXX} "$@"\n')
    p.chmod(p.stat().st_mode | stat.S_IXUSR)
    return str(p)


def _counted(monkeypatch):
    n = []
    real = subprocess.run

    def run(cmd, *a, **kw):
        if isinstance(cmd, list) and "-o" in cmd:
            n.append(cmd)
        return real(cmd, *a, **kw)
    monkeypatch.setattr(subprocess, "run", run)
    return n


def test_the_second_boot_builds_nothing_and_another_compiler_builds_its_own(tmp_path, monkeypatch):
    n = _counted(monkeypatch)
    a = BG.build_library()
    assert len(n) == 1 and LC.whole(a)
    LC.compiler_tag.cache_clear()                                   # another process, the same image
    assert BG.build_library() == a and len(n) == 1
    monkeypatch.setenv("CXX", _other_compiler(tmp_path))
    b = BG.build_library()
    assert b != a and os.path.basename(a) == os.path.basename(b) and len(n) == 2, "the same source, another compiler: another directory"
    monkeypatch.delenv("CXX")
    assert BG.build_library() == a and len(n) == 2


def test_mutant_without_the_compiler_in_the_name(tmp_path, monkeypatch):
    monkeypatch.setattr(LC, "compiler_tag", lambda cxx: "same")
    LC.compiler_tag.cache_clear = lambda: None
    with pytest.raises(AssertionError):
        test_the_second_boot_builds_nothing_and_another_compiler_builds_its_own(tmp_path, monkeypatch)


def test_the_compilers_tag_moves_with_the_program_itself(tmp_path):
    """The same words from another file (a compiler updated in place under the same version) are another compiler."""
    p = _other_compiler(tmp_path)
    a = LC.compiler_tag(p)
    LC.compiler_tag.cache_clear()
    assert LC.compiler_tag(p) == a and len(a) == 12
    with open(p, "a") as f:
        f.write("# patched\n")
    LC.compiler_tag.cache_clear()
    assert LC.compiler_tag(p) != a
    assert LC.compiler_tag(str(tmp_path / "nothing")) == f"pid{os.getpid()}"      # one that does not answer shares nothing


@pytest.mark.parametrize("cut", [0, 100, 5000, -1])
def test_a_library_cut_short_is_built_again(monkeypatch, cut):
    n = _counted(monkeypatch)
    so = BG.build_library()
    size = os.path.getsize(so)
    with open(so, "r+b") as f:
        f.truncate(cut if cut >= 0 else size - 1)
    assert not LC.whole(so)
    assert BG.build_library() == so and len(n) == 2 and LC.whole(so) and os.path.getsize(so) == size


def test_mutant_the_file_only_has_to_exist(monkeypatch):
    monkeypatch.setattr(LC, "whole", lambda p: True)
    with pytest.raises(AssertionError):
        test_a_library_cut_short_is_built_again(monkeypatch, 5000)


def test_one_the_loader_refuses_is_built_again_once(tmp_path):
    bad, good, asked = str(tmp_path / "bad.so"), BG.build_library(), []
    with open(bad, "wb") as f:
        f.write(b"no library")

    def build(force=False):
        asked.append(force)
        return good if force else bad
    lib = LC.load(build)
    assert isinstance(lib, ctypes.CDLL) and asked == [False, True]
    assert isinstance(LC.load(lambda force=False: good, ctypes.PyDLL), ctypes.PyDLL)


MODS = ("formhp_bg_cpp", "layers.moe.formhp_cpu_nvfp4_avx2", "layers.moe.formhp_plan_cpp", "layers.moe.formhp_window_launch",
        "expfmt.kernel_impl.gguf_cpu", "expfmt.kernel_impl.grouped_cpu")


def _reached(src, dirs):
    """Every file of ours that ``src`` includes, through all the headers."""
    seen, todo = set(), [src]
    while todo:
        p = os.path.realpath(todo.pop())
        if p in seen:
            continue
        seen.add(p)
        with open(p, errors="replace") as f:
            for name in re.findall(r'^[ \t]*#[ \t]*include[ \t]*"([^"]+)"', f.read(), re.M):
                hit = [os.path.join(d, name) for d in (os.path.dirname(p), *dirs) if os.path.isfile(os.path.join(d, name))]
                todo += hit[:1]                                     # (none: a name behind an #if of another platform)
    return seen


def _read_for_the_name(monkeypatch, mod):
    """The files ``build_library`` reads before it asks for the library: what its name is made of."""
    seen, real = set(), builtins.open

    class Asked(Exception):
        pass

    def opened(p, *a, **kw):
        if isinstance(p, str):
            seen.add(os.path.realpath(p))
        return real(p, *a, **kw)

    def ready(so, force=False):
        raise Asked
    with monkeypatch.context() as m:
        m.setattr(builtins, "open", opened)
        m.setattr(LC, "ready", ready)
        with pytest.raises(Asked):
            mod.build_library()
    return seen


@pytest.mark.parametrize("name", MODS)
def test_the_librarys_name_covers_every_file_it_is_made_of(monkeypatch, name):
    """The directory stays between two trees now: a header the name does not cover would leave a library of the header before."""
    mod = importlib.import_module("flliper.srt." + name)
    reached = _reached(mod.CSRC, getattr(mod, "_INCLUDES", ()))
    missing = reached - _read_for_the_name(monkeypatch, mod)
    assert os.path.realpath(mod.CSRC) in reached and not missing, sorted(missing)


def test_mutant_a_header_left_out_of_the_name(monkeypatch):
    mod = importlib.import_module("flliper.srt.layers.moe.formhp_cpu_nvfp4_avx2")
    monkeypatch.setattr(mod, "CSRC_DEPS", mod.CSRC_DEPS[1:] if isinstance(mod.CSRC_DEPS, tuple) else list(mod.CSRC_DEPS)[1:])
    with pytest.raises(AssertionError, match="formhp_"):
        test_the_librarys_name_covers_every_file_it_is_made_of(monkeypatch, "layers.moe.formhp_cpu_nvfp4_avx2")


def test_every_module_that_compiles_for_the_cpu_uses_it():
    """The six that shared the old directory; the old ``_cache_dir()`` without a compiler is nobody's any more."""
    root = os.path.dirname(BG.__file__)
    for m in MODS:
        m = m.replace(".", "/") + ".py"
        src = open(os.path.join(root, m)).read()
        assert "_libs.ready(" in src and "_libs.publish(" in src and "_libs.load(" in src, m
        assert "os.replace(" not in src and "_cache_dir()" not in src and LC.ENV not in src, m
