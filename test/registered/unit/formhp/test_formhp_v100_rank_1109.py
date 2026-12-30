"""formhp-v100rank-1109 (plan S1): the V100 rank imports the SAME flliper tree (v100_rank.py).

What is pinned, with real processes and no GPU:
  - the LEAN GUARD refuses transformers / sgl_kernel / flashinfer / msgspec BY NAME (one log line per package, importing module named);
    guarded code (``except ImportError``) falls back; light packages are untouched
  - the STUB packages: the heavy ``__init__`` of flliper / flliper.srt.layers.moe never runs (a fake tree whose ``__init__`` writes a
    sentinel); the submodules import from the real files; bridge_environ runs; the peer module runs as ``__main__`` with the container's argv
  - the acceptance line ``V100-LEAN tree= module= schwer= profil=sm70 import_ms= ...``; the gate mode ``--lean-dry-run`` (no peer, no CUDA)
  - the REAL tree's required hull imports under the test interpreter (and, where /opt/flliper/v100 exists, under the V100 venv: the GATE)
  - v100_init.sh: the default starts v100_rank.py (START-WEG lean); DREI_V100_SCRIPT=<peer file> is the named NOTWEG
How it stands next to the AST test of test_formhp_pf2b_v100stage_1109.py ("the peer and its by-path modules import no flliper"): that test
keeps guarding the EMERGENCY path (the peer file started directly); for the v100_rank path the guard + the LEAN line are the check.
Mutants (each must turn the matching assertion red): guard not armed, a stub dropped, the emergency path as the default.
"""

import importlib.util
import json
import os
import re
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
CDIR = ROOT / "python/flliper/srt/layers/moe/formhp_v100_container"
RANK_PY = CDIR / "v100_rank.py"
INIT_SH = CDIR / "v100_init.sh"
V100_PY = Path("/opt/flliper/v100/bin/python")

_LINE = re.compile(r"V100-LEAN tree=(\S+) module=(\d+) schwer=(\d+) profil=(\S+) import_ms=(\d+) abgelehnt=(\S+) stubs=(\d+)(.*)")


def _clean_env(**extra):
    """The test interpreter's environment minus every switch of the lean entry, so a developer's shell cannot steer a test."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("DREI_V100", "FLLIPER_REVISION"))}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.update(extra)
    return env


def _parse(out):
    ms = [m for m in map(_LINE.search, out.splitlines()) if m]
    assert ms, f"no V100-LEAN acceptance line in:\n{out}"
    m = ms[-1]
    return dict(tree=m[1], module=int(m[2]), schwer=int(m[3]), profil=m[4], import_ms=int(m[5]), abgelehnt=m[6], stubs=int(m[7]), rest=m[8],
                line=m[0])


# ---------------------------------------------------------------------------------------------------------------------------------
# a fake tree: heavy ``__init__`` that write a sentinel, a light module, a peer that records how it was started
# ---------------------------------------------------------------------------------------------------------------------------------
def _fake_tree(tmp_path):
    py = tmp_path / "tree" / "python"
    sent = tmp_path / "sentinel.txt"
    moe = py / "flliper/srt/layers/moe"
    moe.mkdir(parents=True)
    w = lambda p, s: p.write_text(textwrap.dedent(s))  # noqa: E731
    w(py / "flliper/__init__.py", f"open({str(sent)!r}, 'a').write('flliper-init\\n')\nimport msgspec\n")
    w(py / "flliper/_compat_boot.py", f"def bridge_environ():\n    open({str(sent)!r}, 'a').write('bridge\\n')\n")
    w(moe / "__init__.py", f"open({str(sent)!r}, 'a').write('moe-init\\n')\nimport flashinfer\n")
    w(moe / "probe_mod.py", "X = 1\n")
    w(moe / "probe_heavy.py", "import transformers\n")
    w(moe / "probe_guarded.py", "try:\n    import sgl_kernel\n    HAVE = True\nexcept ImportError:\n    HAVE = False\n")
    w(moe / "formhp_v100_peer.py", f"""
        from __future__ import annotations
        import dataclasses, json, sys
        @dataclasses.dataclass
        class Rec:   # resolves its string annotations through sys.modules[__module__]: needs the __main__ semantics of ``python -m``
            a: int = 1
            b: "Rec | None" = None
        def load_ok():
            return 1
        def load_bad():
            raise RuntimeError("loader broke")
        def main():
            main_mod = sys.modules['__main__']
            open({str(tmp_path / 'peer.json')!r}, 'w').write(json.dumps(dict(
                name=__name__, argv=sys.argv, file=__file__, path=sys.path, rec=repr(Rec()),
                main_is_me=(main_mod.__dict__ is globals()), flliper_stub=getattr(sys.modules['flliper'], '__v100_lean_stub__', False))))
            return 7
        if __name__ == '__main__':
            sys.exit(main())
        """)
    return py, sent


def _run_rank(rank_src, tmp_path, tree_py, *args, roots=None, chain="off", timeout=60):
    env = _clean_env(DREI_V100_TREE_PYTHON=str(tree_py), DREI_V100_LEAN_CHAIN=chain)
    if roots is not None:
        env["DREI_V100_LEAN_ROOTS"] = roots
    p = subprocess.run([sys.executable, "-I", str(rank_src), *args], env=env, capture_output=True, text=True, timeout=timeout, cwd=str(tmp_path))
    return p.returncode, p.stdout + p.stderr


def _mutant(tmp_path, old, new, name="v100_rank_mut.py"):
    src = RANK_PY.read_text()
    assert src.count(old) == 1, f"mutation anchor not unique: {old!r}"
    m = tmp_path / name
    m.write_text(src.replace(old, new))
    return m


def _lean_ok(rc, out, sent):
    """The assertions a healthy lean run satisfies: dry run rc 0, schwer=0, 4 stubs, no heavy ``__init__`` ran, the bridge did."""
    assert rc == 0, out
    d = _parse(out)
    assert d["schwer"] == 0 and d["stubs"] == 4 and d["profil"] == "sm70", d["line"]
    seen = sent.read_text().split() if sent.exists() else []
    assert seen == ["bridge"], f"a heavy __init__ ran or the bridge did not: {seen}\n{out}"
    return d


# ---------------------------------------------------------------------------------------------------------------------------------
# guard
# ---------------------------------------------------------------------------------------------------------------------------------
GUARD_PROBE = textwrap.dedent(
    r'''
    import importlib.util, json, os, sys
    spec = importlib.util.spec_from_file_location("v100_rank_probe", sys.argv[1])
    vr = importlib.util.module_from_spec(spec); sys.modules["v100_rank_probe"] = vr; spec.loader.exec_module(vr)
    fake = sys.argv[2]
    sys.path.insert(0, fake)   # in front: a real transformers of the test venv must not win over the recording fake
    guard = vr.install_guard()
    res = {}
    for name in ("transformers", "transformers.models.auto", "sgl_kernel", "flashinfer", "msgspec", "lightpkg"):
        try:
            __import__(name)
            res[name] = "loaded"
        except ModuleNotFoundError as exc:
            res[name] = "refused:" + str(exc)
    try:   # guarded code sees the package as absent
        try:
            import msgspec as _m
            res["guarded"] = "loaded"
        except ImportError:
            res["guarded"] = "fallback"
    except BaseException as exc:
        res["guarded"] = "crash:" + repr(exc)
    import importlib.util as iu
    def _probe(n):
        try:
            return iu.find_spec(n) is None
        except ModuleNotFoundError:
            return "raised"
    res["probe_heavy"] = [_probe(n) for n in ("transformers", "transformers.models", "sgl_kernel", "flashinfer", "msgspec")]
    res["probe_light"] = iu.find_spec("lightpkg") is not None
    res["heavy_in_modules"] = sorted(k for k in sys.modules if k.partition(".")[0] in vr.HEAVY)
    print("RESULT " + json.dumps(res))
    '''
)


def _fake_heavy(tmp_path):
    fake = tmp_path / "fakepkgs"
    for n in ("transformers", "sgl_kernel", "flashinfer", "msgspec", "lightpkg"):
        (fake / n).mkdir(parents=True)
        (fake / n / "__init__.py").write_text(f"open({str(tmp_path / 'loaded.txt')!r}, 'a').write('{n}\\n')\n")
    (fake / "transformers/models").mkdir()
    (fake / "transformers/models/__init__.py").write_text("")
    return fake


def _guard_probe(rank_src, tmp_path):
    fake = _fake_heavy(tmp_path)
    probe = tmp_path / "probe.py"
    probe.write_text(GUARD_PROBE)
    p = subprocess.run([sys.executable, "-I", str(probe), str(rank_src), str(fake)], env=_clean_env(), capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stdout + p.stderr
    res = json.loads(next(x for x in p.stdout.splitlines() if x.startswith("RESULT "))[7:])
    loaded = (tmp_path / "loaded.txt").read_text().split() if (tmp_path / "loaded.txt").exists() else []
    return res, loaded, p.stdout


def _guard_ok(res, loaded, out):
    for n in ("transformers", "transformers.models.auto", "sgl_kernel", "flashinfer", "msgspec"):
        assert res[n].startswith("refused:V100-LEAN:"), (n, res[n])
        assert n.partition(".")[0] in res[n]   # named
    assert res["lightpkg"] == "loaded" and loaded == ["lightpkg"], (res, loaded)
    assert res["guarded"] == "fallback"
    # a PROBE answers "absent" (None) -- also where the package really exists (the fake dir is in front) -- and loads nothing
    assert res["probe_heavy"] == [True] * 5 and res["probe_light"] is True, res
    assert res["heavy_in_modules"] == [], res["heavy_in_modules"]
    # ONE log line per refused package, naming the importer
    for n in ("transformers", "sgl_kernel", "flashinfer", "msgspec"):
        assert len([x for x in out.splitlines() if f"V100-LEAN ABGELEHNT {n} " in x]) == 1, out


def test_guard_refuses_heavy_packages_by_name_and_leaves_light_ones(tmp_path):
    res, loaded, out = _guard_probe(RANK_PY, tmp_path)
    _guard_ok(res, loaded, out)


def test_mutant_probe_answer_missing_makes_find_spec_raise_or_find(tmp_path):
    m = _mutant(tmp_path, "    _install_probe_answer(g)\n    return g", "    return g")
    res, loaded, out = _guard_probe(m, tmp_path)
    with pytest.raises(AssertionError):
        _guard_ok(res, loaded, out)


def test_mutant_guard_not_armed_loads_transformers(tmp_path):
    m = _mutant(tmp_path, "    sys.meta_path.insert(0, g)\n    _install_probe_answer(g)\n    return g", "    _install_probe_answer(g)\n    return g")
    res, loaded, out = _guard_probe(m, tmp_path)
    assert "transformers" in loaded   # the mutant really lets the heavy package in ...
    with pytest.raises(AssertionError):   # ... and the assertions see it
        _guard_ok(res, loaded, out)


# ---------------------------------------------------------------------------------------------------------------------------------
# stubs + peer start + acceptance line (fake tree)
# ---------------------------------------------------------------------------------------------------------------------------------
def test_stubs_keep_the_heavy_init_from_running_and_the_hull_imports(tmp_path):
    py, sent = _fake_tree(tmp_path)
    rc, out = _run_rank(RANK_PY, tmp_path, py, "--lean-dry-run", roots="flliper.srt.layers.moe.probe_mod,flliper.srt.layers.moe.probe_guarded")
    d = _lean_ok(rc, out, sent)
    assert d["abgelehnt"] == "sgl_kernel<-flliper.srt.layers.moe.probe_guarded"   # a guarded import is refused AND named
    assert "pflicht=2/2" in d["rest"] and " OK" in d["rest"] and "dry=1" in d["rest"]
    assert d["module"] == 3   # _compat_boot + the two required modules; the stubs are not counted
    assert "init=ja" in d["rest"] and "flliper.srt(init=nein)" in d["rest"]   # which stub hides a real __init__ is in the line


def test_dry_run_is_red_when_a_required_module_pulls_a_heavy_package(tmp_path):
    py, sent = _fake_tree(tmp_path)
    rc, out = _run_rank(RANK_PY, tmp_path, py, "--lean-dry-run", roots="flliper.srt.layers.moe.probe_mod,flliper.srt.layers.moe.probe_heavy")
    assert rc == 1, out
    assert "V100-LEAN FEHLT flliper.srt.layers.moe.probe_heavy: ModuleNotFoundError: V100-LEAN: transformers imported by " \
           "flliper.srt.layers.moe.probe_heavy" in out, out
    d = _parse(out)
    assert d["abgelehnt"] == "transformers<-flliper.srt.layers.moe.probe_heavy" and "pflicht=1/2" in d["rest"] and "ROT" in d["rest"]
    assert d["schwer"] == 0   # counted from sys.modules: the refusal worked, nothing heavy got in


def _peer_run(tmp_path, src=RANK_PY):
    py, sent = _fake_tree(tmp_path)
    rc, out = _run_rank(src, tmp_path, py, "--shm-dir", "/x", "--rank", "3", "--bdf", "0000:14:00.0", "--wait-s", "1200")
    return py, sent, rc, out


def _peer_ok(py, sent, rc, out, tmp_path):
    assert rc == 7, out   # the peer's own exit code goes through
    rec = json.loads((tmp_path / "peer.json").read_text())
    # ``python -m`` semantics (runpy alter_sys=True): __main__ IS the peer module (dataclasses resolve), argv[0] is the peer file
    assert rec["name"] == "__main__" and rec["main_is_me"] is True and rec["flliper_stub"] is True and rec["rec"] == "Rec(a=1, b=None)", rec
    assert rec["file"].endswith("formhp_v100_peer.py") and rec["argv"][0] == rec["file"], rec
    assert rec["argv"][1:] == ["--shm-dir", "/x", "--rank", "3", "--bdf", "0000:14:00.0", "--wait-s", "1200"]
    # the tree comes BEHIND the venv: a name the venv has is never shadowed by the tree
    assert rec["path"][-1] == str(py) and rec["path"].index(str(py)) > 0, rec["path"]
    d = _parse(out)
    assert d["schwer"] == 0 and d["stubs"] == 4 and d["profil"] == "sm70" and d["module"] == 1   # only _compat_boot yet: no preload in the boot
    assert "dry=1" not in d["rest"] and sent.read_text().split() == ["bridge"]
    # the closing line (atexit) carries the state at the END of the process
    end = [x for x in out.splitlines() if "V100-LEAN END " in x]
    assert len(end) == 1 and re.search(r"V100-LEAN END module=\d+ schwer=0 abgelehnt=- laufzeit_s=", end[0]), out
    assert out.index("V100-LEAN tree=") < out.index("V100-LEAN END ")


def test_peer_runs_as_main_with_the_containers_argv_after_the_acceptance_line(tmp_path):
    _peer_ok(*_peer_run(tmp_path), tmp_path)


def test_end_line_reports_what_the_peer_loaded_and_what_the_guard_refused(tmp_path):
    py, sent = _fake_tree(tmp_path)
    (py / "flliper/srt/layers/moe/formhp_v100_peer.py").write_text(
        "import sys\nimport flliper.srt.layers.moe.probe_mod\ntry:\n    import msgspec\nexcept ImportError:\n    pass\nsys.exit(0)\n")
    rc, out = _run_rank(RANK_PY, tmp_path, py, "--shm-dir", "/x")
    end = next(x for x in out.splitlines() if "V100-LEAN END " in x)
    assert rc == 0 and "module=2 schwer=0 abgelehnt=msgspec<-__main__" in end, out   # module: _compat_boot + probe_mod; the boot line said module=1


@pytest.mark.parametrize("old,new", [
    ("runpy.run_module(peer_module, run_name=\"__main__\", alter_sys=True)", "runpy.run_module(peer_module, run_name=\"__main__\", alter_sys=False)"),   # rangstart-d: peer_module = PEER_MODULE unless the rank entry's card profile names another
    ("sys.path.append(tree_py)", "sys.path.insert(0, tree_py)"),
    ("    atexit.register(_end_line, guard, t0)\n", ""),
], ids=["alter_sys_false", "tree_in_front_of_the_venv", "no_end_line"])
def test_mutants_of_the_peer_start_are_red(tmp_path, old, new):
    m = _mutant(tmp_path, old, new)
    py, sent = _fake_tree(tmp_path)
    rc, out = _run_rank(m, tmp_path, py, "--shm-dir", "/x", "--rank", "3", "--bdf", "0000:14:00.0", "--wait-s", "1200")
    with pytest.raises(AssertionError):
        _peer_ok(py, sent, rc, out, tmp_path)
    # the control: the unmutated entry passes the same assertions on the same tree
    (tmp_path / "peer.json").unlink(missing_ok=True)
    sent.unlink(missing_ok=True)
    _peer_ok(*_peer_run(tmp_path / "ctl"), tmp_path / "ctl")


def test_peer_chain_runs_the_loaders_and_names_a_failing_one(tmp_path):
    py, sent = _fake_tree(tmp_path)
    rc, out = _run_rank(RANK_PY, tmp_path, py, "--lean-dry-run", roots="flliper.srt.layers.moe.probe_mod", chain="load_ok")
    d = _parse(out)
    assert rc == 0 and "kette=2/2" in d["rest"], out   # peer-import + load_ok
    rc, out = _run_rank(RANK_PY, tmp_path, py, "--lean-dry-run", roots="flliper.srt.layers.moe.probe_mod", chain="load_ok,load_bad")
    d = _parse(out)
    assert rc == 1 and "kette=2/3" in d["rest"] and "ROT" in d["rest"], out
    assert "V100-LEAN FEHLT kette load_bad: RuntimeError: loader broke" in out


def _fake_peer_with_late_loaders(py):
    """A peer that has a loader nobody listed (``load_late_lib``, like load_vramask_lib of a later branch), one that breaks, and one that needs an argument."""
    f = py / "flliper/srt/layers/moe/formhp_v100_peer.py"
    f.write_text(f.read_text().replace("def main():", textwrap.dedent("""
        def load_late_lib():
            return 1
        def load_boom_lib():
            raise RuntimeError("late loader broke")
        def load_needs_arg_lib(form):
            raise AssertionError("must not be called: it takes an argument")
        def main():""").lstrip("\n"), 1))


def test_auto_chain_covers_a_peer_loader_nobody_listed_and_names_a_broken_one(tmp_path):
    """ein-code S1 follow-up: a ``load_*_lib`` added to the peer later (load_vramask_lib ...) is run by the gate without an edit of the list."""
    py, sent = _fake_tree(tmp_path)
    _fake_peer_with_late_loaders(py)
    rc, out = _run_rank(RANK_PY, tmp_path, py, "--lean-dry-run", roots="flliper.srt.layers.moe.probe_mod", chain="auto")
    d = _parse(out)
    assert rc == 1 and "kette=2/3" in d["rest"], out   # peer-import + load_late_lib ok, load_boom_lib red; load_needs_arg_lib is not called
    assert "V100-LEAN FEHLT kette load_boom_lib: RuntimeError: late loader broke" in out and "load_needs_arg_lib" not in out.replace("zusaetzliche", ""), out
    assert "V100-LEAN KETTE zusaetzliche Lader des Peers" in out and "load_late_lib,load_boom_lib" in out, out
    # explicit list = exactly that list (no auto step)
    rc, out = _run_rank(RANK_PY, tmp_path, py, "--lean-dry-run", roots="flliper.srt.layers.moe.probe_mod", chain="load_late_lib")
    assert rc == 0 and "kette=2/2" in _parse(out)["rest"] and "KETTE zusaetzliche" not in out, out


def test_mutant_auto_discovery_off_lets_a_late_loader_slip_past_the_gate(tmp_path):
    m = _mutant(tmp_path, "    extra = [nm for nm in _auto_loaders(peer) if nm not in known] if not explicit else []\n", "    extra = []\n")
    py, sent = _fake_tree(tmp_path)
    _fake_peer_with_late_loaders(py)
    rc, out = _run_rank(m, tmp_path, py, "--lean-dry-run", roots="flliper.srt.layers.moe.probe_mod", chain="auto")
    assert rc == 0 and "kette=1/1" in _parse(out)["rest"], out   # the mutant misses the broken loader: green where the real entry is red (control above)


def test_fixed_loader_list_names_every_argument_free_loader_of_the_real_peer():
    """The real peer, by AST (no import): each ``load_*_lib`` that takes no required argument is in PEER_LOADERS -- the gate chain is not a smaller
    set than what the boot calls (load_pfkern_lib was missing from the list on 10.11.)."""
    import ast

    spec = importlib.util.spec_from_file_location("v100_rank_list", RANK_PY)
    vr = importlib.util.module_from_spec(spec)
    sys.modules["v100_rank_list"] = vr
    spec.loader.exec_module(vr)
    tree = ast.parse((CDIR.parent / "formhp_v100_peer.py").read_text())
    names = [n.name for n in tree.body if isinstance(n, ast.FunctionDef) and n.name.startswith("load_") and n.name.endswith("_lib")
             and len(n.args.args) == len(n.args.defaults)]
    known = set(vr.PEER_LOADERS) | set(vr.PEER_LOADERS_OPTIONAL)   # the optional names exist on other branches (vramask, pf3080): a merge of them stays green
    assert names and set(names) <= known, sorted(set(names) - known)
    assert "load_pfkern_lib" in vr.PEER_LOADERS and {"load_vramask_lib", "load_pfpieces_lib", "load_peermemop_lib", "load_rows_lib"} == set(vr.PEER_LOADERS_OPTIONAL)


_NINE = ("load_forms_lib", "load_end2_lib", "load_experts_lib", "load_stage_lib", "load_roundclock_lib", "load_fs_event_lib", "load_vis_lib", "load_ingest_lib",
         "load_pfkern_lib")


def _fake_peer_default_mode(py, *, extra=""):
    """A peer with all nine fixed loaders (``load_ingest_lib(form="fast")`` takes an argument, the gate also calls it with "raw") plus ``extra`` source."""
    f = py / "flliper/srt/layers/moe/formhp_v100_peer.py"
    body = "\n".join(f"def {n}(form='fast'):\n    return None\n" if n == "load_ingest_lib" else f"def {n}():\n    return None\n" for n in _NINE)
    f.write_text(f.read_text().replace("def main():", body + extra + "\ndef main():", 1))


def test_default_mode_runs_the_fixed_list_the_raw_ingest_and_every_late_loader(tmp_path):
    """Review S1 B4: the DEFAULT mode (no DREI_V100_LEAN_CHAIN) with a late loader -- 9 fixed + raw ingest + the late ones; a broken late loader is red."""
    py, sent = _fake_tree(tmp_path)
    _fake_peer_default_mode(py, extra="def load_late_lib():\n    return 1\ndef load_boom_lib():\n    raise RuntimeError('late loader broke')\n"
                                      "def load_vramask_lib():\n    return 2\n")
    rc, out = _run_rank(RANK_PY, tmp_path, py, "--lean-dry-run", roots="flliper.srt.layers.moe.probe_mod", chain="")
    d = _parse(out)
    # steps: peer-import + 9 fixed + raw ingest + load_vramask_lib (OPTIONAL, present) + load_late_lib + load_boom_lib = 14; boom is red
    assert rc == 1 and "kette=13/14" in d["rest"] and "ROT" in d["rest"], out
    assert "V100-LEAN FEHLT kette load_boom_lib: RuntimeError: late loader broke" in out, out
    assert "zusaetzliche Lader des Peers" in out and "load_late_lib,load_boom_lib" in out and "load_vramask_lib," not in out.split("zusaetzliche")[1].split("\n")[0], out
    # the same peer without the broken loader is green
    py2, _s2 = _fake_tree(tmp_path / "ok")
    _fake_peer_default_mode(py2, extra="def load_late_lib():\n    return 1\n")
    rc, out = _run_rank(RANK_PY, tmp_path / "ok", py2, "--lean-dry-run", roots="flliper.srt.layers.moe.probe_mod", chain="")
    assert rc == 0 and "kette=12/12" in _parse(out)["rest"], out   # peer-import + 9 + raw + late (no optional present)


def test_mutant_default_mode_without_the_late_loaders_is_green_where_the_real_entry_is_red(tmp_path):
    m = _mutant(tmp_path, "    loaders = explicit or ((() if auto_only else known) + tuple(extra))", "    loaders = explicit or (tuple(extra) if auto_only else known)")
    py, sent = _fake_tree(tmp_path)
    _fake_peer_default_mode(py, extra="def load_boom_lib():\n    raise RuntimeError('late loader broke')\n")
    rc, out = _run_rank(m, tmp_path, py, "--lean-dry-run", roots="flliper.srt.layers.moe.probe_mod", chain="")
    # peer-import + the 8 fixed loaders + raw ingest = 10 (load_stage_lib left PEER_LOADERS with the stage module, S5a; the fake peer's extra ``load_stage_lib`` is a late loader now)
    assert rc == 0 and "kette=10/10" in _parse(out)["rest"] and "FEHLT kette load_boom_lib" not in out, out   # the mutant never runs the late loader
    rc, out = _run_rank(RANK_PY, tmp_path, py, "--lean-dry-run", roots="flliper.srt.layers.moe.probe_mod", chain="")
    assert rc == 1 and "kette=11/12" in _parse(out)["rest"] and "FEHLT kette load_boom_lib" in out, out   # the real entry: red


def test_building_loaders_never_run_in_the_gate(tmp_path):
    """Review S1 B2: a loader that builds is not run automatically -- by the peer's GATE_SKIP_LOADERS and by the word rule (build / jit in the name)."""
    py, sent = _fake_tree(tmp_path)
    _fake_peer_default_mode(py, extra=(
        "GATE_SKIP_LOADERS = ('load_graph_kernels_lib',)\n"
        "def load_graph_kernels_lib():\n    raise AssertionError('builds with nvcc: must not run in the gate')\n"
        "def load_build_kernels_lib():\n    raise AssertionError('named build: must not run in the gate')\n"
        "def load_jit_ops_lib():\n    raise AssertionError('named jit: must not run in the gate')\n"
        "def load_rebuilt_lib():\n    return 1\n"      # \"rebuilt\" is not the word build: runs
    ))
    rc, out = _run_rank(RANK_PY, tmp_path, py, "--lean-dry-run", roots="flliper.srt.layers.moe.probe_mod", chain="")
    assert rc == 0 and "kette=12/12" in _parse(out)["rest"], out   # peer-import + 9 + raw + load_rebuilt_lib
    assert "load_rebuilt_lib" in out and "load_graph_kernels_lib" not in out and "load_build_kernels_lib" not in out and "load_jit_ops_lib" not in out, out
    # mutant: no skip rule at all -> the building loaders run and the gate is red
    m = _mutant(tmp_path, "        if name in skip or BUILDING_NAME.search(name[len(AUTO_LOADER_GLOB[0]):-len(AUTO_LOADER_GLOB[1])]):\n            continue\n", "")
    rc, out = _run_rank(m, tmp_path, py, "--lean-dry-run", roots="flliper.srt.layers.moe.probe_mod", chain="")
    assert rc == 1 and "must not run in the gate" in out, out


def test_dry_run_sets_cuda_visible_devices_empty_itself_and_writes_no_bytecode(tmp_path):
    """Review S1 B1 / B6: the dry run sees no device whatever the caller's environment says, and ``python -I`` (which ignores PYTHONDONTWRITEBYTECODE) leaves
    no __pycache__ in the tree."""
    py, sent = _fake_tree(tmp_path)
    rec = tmp_path / "rec.json"
    (py / "flliper/srt/layers/moe/probe_env.py").write_text(
        f"import json, os, sys\nopen({str(rec)!r}, 'w').write(json.dumps(dict(cvd=os.environ.get('CUDA_VISIBLE_DEVICES'), nobc=sys.dont_write_bytecode)))\n")
    env = _clean_env(DREI_V100_TREE_PYTHON=str(py), DREI_V100_LEAN_CHAIN="off", DREI_V100_LEAN_ROOTS="flliper.srt.layers.moe.probe_env", CUDA_VISIBLE_DEVICES="0,1")
    env.pop("PYTHONDONTWRITEBYTECODE", None)
    p = subprocess.run([sys.executable, "-I", str(RANK_PY), "--lean-dry-run"], env=env, capture_output=True, text=True, timeout=60, cwd=str(tmp_path))
    assert p.returncode == 0, p.stdout + p.stderr
    got = json.loads(rec.read_text())
    assert got == {"cvd": "", "nobc": True}, got
    assert not list((py.parent).rglob("__pycache__")), list(py.parent.rglob("__pycache__"))
    # mutants: each line removed -> the matching assertion turns red
    for old, key, want in (('        os.environ["CUDA_VISIBLE_DEVICES"] = ""   # the gate sees no device, whatever the caller\'s environment says (review S1 B1); before any import\n', "cvd", "0,1"),
                           ("    sys.dont_write_bytecode = True   # ``python -I`` ignores PYTHONDONTWRITEBYTECODE: no __pycache__ into the tree (review S1 B6)\n", "nobc", False)):
        mm = tmp_path / ("mut_" + key)
        mm.mkdir()
        m = _mutant(mm, old, "        pass\n" if key == "cvd" else "")
        rec.unlink()
        for pc in py.parent.rglob("__pycache__"):
            pass
        p = subprocess.run([sys.executable, "-I", str(m), "--lean-dry-run"], env=env, capture_output=True, text=True, timeout=60, cwd=str(mm))
        assert p.returncode == 0, p.stdout + p.stderr
        assert json.loads(rec.read_text())[key] == want, key


def test_probes_of_the_hull_are_reported_and_answer_none(tmp_path):
    py, sent = _fake_tree(tmp_path)
    (py / "flliper/srt/layers/moe/probe_probe.py").write_text("import importlib.util\nHAVE = importlib.util.find_spec('flashinfer') is not None\n")
    rc, out = _run_rank(RANK_PY, tmp_path, py, "--lean-dry-run", roots="flliper.srt.layers.moe.probe_probe")
    assert rc == 0 and "sonden=flashinfer " in _parse(out)["rest"] and _parse(out)["abgelehnt"] == "-", out


@pytest.mark.parametrize("dropped", ["flliper", "flliper.srt.layers.moe"])
def test_mutant_a_missing_stub_lets_the_heavy_init_run(tmp_path, dropped):
    full = '("flliper", "flliper.srt", "flliper.srt.layers", "flliper.srt.layers.moe")'
    kept = tuple(x for x in ("flliper", "flliper.srt", "flliper.srt.layers", "flliper.srt.layers.moe") if x != dropped)
    m = _mutant(tmp_path, f"STUB_PACKAGES: Tuple[str, ...] = {full}", f"STUB_PACKAGES: Tuple[str, ...] = {kept!r}")
    py, sent = _fake_tree(tmp_path)
    rc, out = _run_rank(m, tmp_path, py, "--lean-dry-run", roots="flliper.srt.layers.moe.probe_mod")
    with pytest.raises(AssertionError):
        _lean_ok(rc, out, sent)
    # the control: the unmutated entry passes the very same assertions on the very same tree
    sent.unlink(missing_ok=True)
    rc, out = _run_rank(RANK_PY, tmp_path, py, "--lean-dry-run", roots="flliper.srt.layers.moe.probe_mod")
    _lean_ok(rc, out, sent)


def test_a_missing_package_directory_is_a_named_boot_error(tmp_path):
    py = tmp_path / "t" / "python"
    py.mkdir(parents=True)
    rc, out = _run_rank(RANK_PY, tmp_path, py, "--lean-dry-run")
    assert rc == 78, out   # EXIT_BUILD: v100_init refuses on it, no restart loop
    assert "V100-LEAN FEHLER beim Aufbau" in out and "stub package flliper: directory" in out and "BUILD-FAULT rc=78" in out, out


def test_tree_rev_reads_the_image_variable_then_git_head(tmp_path):
    spec = importlib.util.spec_from_file_location("v100_rank_rev", RANK_PY)
    vr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vr)
    old = {k: os.environ.pop(k, None) for k in ("FLLIPER_REVISION_NF", "FLLIPER_REVISION")}
    try:
        g = tmp_path / "repo/.git"
        (g / "refs/heads").mkdir(parents=True)
        (g / "HEAD").write_text("ref: refs/heads/x\n")
        (g / "refs/heads/x").write_text("0123456789abcdef0123\n")
        (tmp_path / "repo/python").mkdir()
        assert vr.tree_rev(str(tmp_path / "repo/python")) == "0123456789ab"
        os.environ["FLLIPER_REVISION_NF"] = "feedface00112233"
        assert vr.tree_rev(str(tmp_path / "repo/python")) == "feedface0011"
        os.environ.pop("FLLIPER_REVISION_NF")
        assert vr.tree_rev(str(tmp_path)) == "unbekannt"
    finally:
        for k, v in old.items():
            if v is not None:
                os.environ[k] = v


# ---------------------------------------------------------------------------------------------------------------------------------
# the real tree
# ---------------------------------------------------------------------------------------------------------------------------------
def _roots_n():
    spec = importlib.util.spec_from_file_location("v100_rank_n", RANK_PY)
    vr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vr)   # stdlib only, no side effect at import
    return len(vr.LEAN_ROOTS)


def _interp_has(py, mods):
    code = "import importlib.util as u,sys; sys.exit(0 if all(u.find_spec(m) for m in %r) else 1)" % (list(mods),)
    return subprocess.run([str(py), "-I", "-c", code], capture_output=True, timeout=60).returncode == 0


def test_real_tree_required_hull_imports_lean_under_the_test_interpreter():
    """The hull part of the gate, with the interpreter the unit tests run in (needs torch / numpy / triton / safetensors, the V100 venv's third
    parties). The peer chain needs the 1Cat wheel's files: it runs in the gate below."""
    if not _interp_has(sys.executable, ("torch", "numpy", "triton", "safetensors")):
        pytest.skip("test interpreter lacks torch/numpy/triton/safetensors")
    p = subprocess.run([sys.executable, "-I", str(RANK_PY), "--lean-dry-run"], env=_clean_env(CUDA_VISIBLE_DEVICES="", DREI_V100_LEAN_CHAIN="off"),
                       capture_output=True, text=True, timeout=300)
    out = p.stdout + p.stderr
    assert p.returncode == 0, out
    d = _parse(out)
    n = _roots_n()
    assert d["schwer"] == 0 and d["profil"] == "sm70" and f"pflicht={n}/{n}" in d["rest"] and "vllm_geladen=0" in d["rest"], d["line"]
    assert d["abgelehnt"] == "-" or "<-" in d["abgelehnt"]   # a guarded optional import may be refused; named, never silent


def test_real_peer_help_through_v100_rank_is_the_peers_help():
    """argv / exit code go through: ``--help`` ends in the peer's argparse (rc 0, prog = the peer file), under the guard and the stubs."""
    if not _interp_has(sys.executable, ("torch", "numpy")):
        pytest.skip("test interpreter lacks torch/numpy")
    p = subprocess.run([sys.executable, "-I", str(RANK_PY), "--help"], env=_clean_env(CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True, timeout=300)
    out = p.stdout + p.stderr
    assert p.returncode == 0 and "usage: formhp_v100_peer.py" in out and "--shm-dir" in out, out
    assert re.search(r"V100-LEAN END module=\d+ schwer=0 ", out), out   # the closing line is there on a normal end as well
    p = subprocess.run([sys.executable, "-I", str(RANK_PY)], env=_clean_env(CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True, timeout=300)
    assert p.returncode == 2 and "required" in (p.stdout + p.stderr), p.stdout + p.stderr   # missing mandatory arguments: the peer's rc 2


@pytest.mark.skipif(not V100_PY.exists(), reason="the V100 venv exists on the host only (the host); run this test there")
def test_gate_v100_venv_pure_import_run_without_cuda():
    """S1 GATE: the V100 venv (torch 2.10+cu128), ONE process, no GPU, no peer: the required hull imports, the peer's chain (peer module, its
    by-path loaders, the stage's loaders, the 1Cat native ops with cuda_ok=False, fused_gdn_prefill_post_conv) goes through under the guard,
    nothing heavy is loaded; and ``--help`` runs the peer's argparse through v100_rank."""
    env = {"PATH": "/usr/bin:/bin", "HOME": "/root", "PYTHONDONTWRITEBYTECODE": "1", "CUDA_VISIBLE_DEVICES": ""}
    if os.environ.get("FLLIPER_REVISION_NF"):
        env["FLLIPER_REVISION_NF"] = os.environ["FLLIPER_REVISION_NF"]
    t0 = time.time()
    p = subprocess.run([str(V100_PY), "-I", str(RANK_PY), "--lean-dry-run"], env=env, capture_output=True, text=True, timeout=300)
    wall = time.time() - t0
    out = p.stdout + p.stderr
    assert p.returncode == 0, out
    d = _parse(out)
    n = _roots_n()
    m = re.search(r"kette=(\d+)/(\d+)", d["rest"])
    assert d["schwer"] == 0 and d["profil"] == "sm70" and d["abgelehnt"] == "-" and f"pflicht={n}/{n}" in d["rest"], d["line"]
    assert m and m[1] == m[2] and int(m[2]) >= 18 and "onecat=ja" in d["rest"], d["line"]
    assert "vllm_geladen=0" in d["rest"] and "ueberdeckt=-" in d["rest"] and "pynvml=fehlt" not in d["rest"], d["line"]   # pynvml (S4) is there and does not disturb
    assert d["module"] >= 50 and d["import_ms"] < 30000 and wall < 60, (d["line"], wall)
    print("GATE", d["line"], f"wall={wall:.1f}s")
    h = subprocess.run([str(V100_PY), "-I", str(RANK_PY), "--help"], env=env, capture_output=True, text=True, timeout=300)
    assert h.returncode == 0 and "usage: formhp_v100_peer.py" in h.stdout and "V100-LEAN END" in h.stdout, h.stdout + h.stderr


# ---------------------------------------------------------------------------------------------------------------------------------
# v100_init.sh: the default start path
# ---------------------------------------------------------------------------------------------------------------------------------
def _incontainer():
    p = Path(__file__).with_name("test_formhp_v100_incontainer_1109.py")
    spec = importlib.util.spec_from_file_location("incontainer_helpers_1109", p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["incontainer_helpers_1109"] = mod
    spec.loader.exec_module(mod)
    return mod


def _init_run(tmp_path, ic, *, notweg=False, init_sh=None, rank_body=None, modes="3:follow,4:follow", ends_alone=False, selflocate=False, init_text=None, outside=False):
    """v100_init.sh with a fake tree (DREI_V100_TREE) holding the fake peer as v100_rank.py AND as formhp_v100_peer.py (so a wrong default would
    START fine and only the START-WEG line gives it away); DREI_V100_SCRIPT unset = the default."""
    d, _shm, _ev, env = ic._setup(tmp_path, modes=modes)
    tree = tmp_path / "faketree"
    cd = tree / "python/flliper/srt/layers/moe/formhp_v100_container"
    cd.mkdir(parents=True)
    (cd / "v100_rank.py").write_text(rank_body or ic.FAKE_PEER)
    (cd.parent / "formhp_v100_peer.py").write_text(ic.FAKE_PEER)
    env.pop("DREI_V100_SCRIPT")
    env["DREI_V100_TREE"] = str(tree)
    if selflocate:   # the script is a copy INSIDE the tree, with nvv_c.sh beside it; neither DREI_V100_TREE nor DREI_V100_NVV is set
        import shutil

        shutil.copy(INIT_SH, cd / "v100_init.sh")
        if init_text is not None:
            (cd / "v100_init.sh").write_text(init_text)
        (cd / "nvv_c.sh").write_text(ic.FAKE_NVV)
        (cd / "nvv_c.sh").chmod(0o755)
        (cd / "v100_init.sh").chmod(0o755)
        init_sh = cd / "v100_init.sh"
        env.pop("DREI_V100_TREE")
        env.pop("DREI_V100_NVV")
    if outside:   # a COPY of the script outside any tree (the old /opt/drei bind), DREI_V100_TREE not set, DREI_V100_NVV as the starter gives it
        import shutil

        out_dir = tmp_path / "outside"
        out_dir.mkdir()
        shutil.copy(INIT_SH, out_dir / "v100_init.sh")
        if init_text is not None:
            (out_dir / "v100_init.sh").write_text(init_text)
        (out_dir / "v100_init.sh").chmod(0o755)
        init_sh = out_dir / "v100_init.sh"
        env.pop("DREI_V100_TREE")
    if notweg:
        env["DREI_V100_SCRIPT"] = str(d / "peer.py")
    old = ic.INIT_SH
    if init_sh is not None:
        ic.INIT_SH = init_sh
    try:
        p = ic._start(env)
        ic._wait_for(lambda: (not ends_alone and ic._recs(d, 3) and ic._recs(d, 4)) or p.p.poll() is not None, 15)
        if p.p.poll() is None and not ends_alone:
            p.term()   # docker stop: the host ends first, the "follow" peers end with it
        rc, out = ic._finish(p)
    finally:
        ic.INIT_SH = old
    return d, rc, out, tree, _ev


def _sha12(p):
    import hashlib

    return hashlib.sha1(Path(p).read_bytes()).hexdigest()[:12]


def _default_is_lean(out, tree):
    rank = tree / "python/flliper/srt/layers/moe/formhp_v100_container/v100_rank.py"
    assert "V100-INIT START-WEG lean: " + str(rank) in out, out


def test_default_start_path_is_v100_rank_and_the_emergency_path_is_named(tmp_path):
    ic = _incontainer()
    d, rc, out, tree, _ev = _init_run(tmp_path / "a", ic)
    _default_is_lean(out, tree)
    assert ic._recs(d, 3) and ic._recs(d, 4), out   # the peers were started from the tree's v100_rank.py with the same argv as before
    a = ic._recs(d, 3)[0]["argv"]
    assert a[a.index("--rank") + 1] == "3" and "--shm-dir" in a and "--bdf" in a and "--wait-s" in a
    # the init log shows the hash of the entry AND of the peer file
    cd = tree / "python/flliper/srt/layers/moe"
    assert f"v100_rank.py ({_sha12(cd / 'formhp_v100_container/v100_rank.py')}) peer-file {cd / 'formhp_v100_peer.py'} ({_sha12(cd / 'formhp_v100_peer.py')})" in out, out
    d2, rc2, out2, _t, _e = _init_run(tmp_path / "b", ic, notweg=True)
    assert "V100-INIT START-WEG NOTWEG: DREI_V100_SCRIPT=" in out2 and "START-WEG lean" not in out2, out2


def test_mutant_emergency_path_as_the_default_is_caught_by_the_start_weg_line(tmp_path):
    ic = _incontainer()
    src = INIT_SH.read_text()
    old = "RANK_SCRIPT=$TREE/python/flliper/srt/layers/moe/formhp_v100_container/v100_rank.py"
    assert src.count(old) == 1
    mut = tmp_path / "v100_init_mut.sh"
    mut.write_text(src.replace(old, "RANK_SCRIPT=$TREE/python/flliper/srt/layers/moe/formhp_v100_peer.py"))
    d, rc, out, tree, _ev = _init_run(tmp_path / "m", ic, init_sh=mut)
    # the mutant STARTS the peers fine (the fake tree has the peer file): it is not red because of a missing file ...
    assert ic._recs(d, 3) and ic._recs(d, 4), out
    # ... but the START-WEG line gives the wrong default away
    with pytest.raises(AssertionError):
        _default_is_lean(out, tree)
    assert "V100-INIT START-WEG NOTWEG" in out


def test_init_script_locates_its_own_tree_nvv_and_rank_without_a_second_copy(tmp_path):
    """ein-code S1 (start script = one source tree as well): v100_init.sh finds nvv_c.sh and v100_rank.py in the tree it sits in -- no /opt/drei copy,
    no DREI_V100_TREE / DREI_V100_NVV needed (image entrypoint = the image tree's script; a worktree mounted into the container works the same)."""
    ic = _incontainer()
    d, rc, out, tree, ev = _init_run(tmp_path, ic, selflocate=True)
    _default_is_lean(out, tree)
    assert "/opt/drei/nvv_c.sh" not in out and "refused" not in out.lower().replace("not refused", ""), out
    assert (d / "r3.json").exists() or ic._recs(d, 3), out   # the fake peer ran under the tree's nvv_c.sh and the tree's v100_rank.py


def test_mutant_init_script_default_tree_is_the_image_path_not_its_own(tmp_path):
    ic = _incontainer()
    src = INIT_SH.read_text()
    old = 'TREE=${DREI_V100_TREE:-$(cd "$HERE/../../../../../.." && pwd)}'
    assert src.count(old) == 1
    d, rc, out, tree, ev = _init_run(tmp_path, ic, selflocate=True, init_text=src.replace(old, "TREE=${DREI_V100_TREE:-/opt/flliper/src-nf}"), ends_alone=True)
    with pytest.raises(AssertionError):
        _default_is_lean(out, tree)   # the mutant looks for v100_rank.py in the image path: not the tree it sits in
    d2, rc2, out2, tree2, ev2 = _init_run(tmp_path / "ctl", ic, selflocate=True)   # control: the real script passes
    _default_is_lean(out2, tree2)


def test_init_script_outside_a_tree_without_drei_v100_tree_is_a_named_refusal(tmp_path):
    """Review S1 B5: a copy of v100_init.sh outside a source tree (the old /opt/drei bind) and no DREI_V100_TREE: REFUSED by name (rc 0, no restart loop),
    not a "//python/..." path. The bash guard is pinned by its text."""
    ic = _incontainer()
    d, rc, out, tree, ev = _init_run(tmp_path, ic, outside=True, ends_alone=True)
    assert rc == 0 and "V100-INIT REFUSED: v100_init.sh sits outside a source tree" in out and "set DREI_V100_TREE=<tree>" in out, out
    assert "//python" not in out and not (d / "init.log").exists(), out   # the host (fake drei_init) was never started
    assert "STATE=refused" in (ev / "v100-peer/current.env").read_text()
    s = INIT_SH.read_text()
    assert re.search(r'^\[ -n "\$\{BASH_VERSION:-\}" \] \|\| exec bash "\$0" "\$@"', s, re.M)


def test_mutant_init_script_without_the_outside_guard_refuses_with_the_misleading_path(tmp_path):
    ic = _incontainer()
    src = INIT_SH.read_text()
    old = '[ -n "${DREI_V100_SCRIPT:-}" ] || [ -n "${DREI_V100_TREE:-}" ] || [ -f "$HERE/v100_rank.py" ] || \\\n'
    assert src.count(old) == 1
    d, rc, out, tree, ev = _init_run(tmp_path, ic, outside=True, ends_alone=True, init_text=src.replace(old, "true || \\\n"))
    assert "sits outside a source tree" not in out and "REFUSED" in out and "peer script" in out, out   # the guard is what names the cause


def test_a_build_fault_of_v100_rank_rc78_is_refused_not_retried(tmp_path):
    """G2: rc 78 right after start = a static fault of the entry itself -> REFUSED (container ends rc 0, STATE=refused, host NOT started); any
    other early death keeps the retry (rc 1, docker restarts the form)."""
    ic = _incontainer()
    d, rc, out, tree, ev = _init_run(tmp_path / "f", ic, rank_body="import sys\nprint('V100-LEAN FEHLER beim Aufbau (fake)')\nsys.exit(78)\n", ends_alone=True)
    assert rc == 0, out
    assert "V100-INIT REFUSED: rank " in out and "rc 78 = build fault of v100_rank.py" in out and "no restart loop" in out, out
    assert "ABORT" not in out and not (d / "init.log").exists()   # the host (fake drei_init) was never started
    assert "STATE=refused" in (ev / "v100-peer/current.env").read_text()
    d2, rc2, out2, _t, _e = _init_run(tmp_path / "g", ic, rank_body=ic.FAKE_PEER, modes="3:exit_now,4:serve", ends_alone=True)
    assert rc2 == 1 and "V100-INIT ABORT" in out2 and "REFUSED" not in out2, out2


def test_init_script_default_text_pins_v100_rank_not_the_peer_file():
    s = INIT_SH.read_text()
    assert re.search(r"^SCRIPT=\$\{DREI_V100_SCRIPT:-\$RANK_SCRIPT\}$", s, re.M)
    assert re.search(r"^RANK_SCRIPT=\$TREE/python/flliper/srt/layers/moe/formhp_v100_container/v100_rank\.py$", s, re.M)
    assert "FLLIPER_REVISION_NF=$FLLIPER_REVISION_NF" in s   # the tree's revision reaches the peer's clean env (the LEAN line's tree=)


def test_every_flliper_switch_of_the_container_reaches_the_peer_and_only_the_named_exclusions_and_foreign_variables_do_not(tmp_path):
    """S5a / Image A 58bd33b06 (10.11.): the peer runs the SAME switches as the host -- EVERY FLLIPER_* variable of the container (not only the PF2b prefix) is passed, one K=V
    argument each (a value with a space survives); the only exceptions are the NAMED ones (PEER_ENV_EXCLUDED, each with its reason in the script); nothing else of the
    container's environment leaks in; the init line names the passed variables and the exclusions (names only, never values), the peer gets the exclusions as DREI_V100_ENV_EXCLUDED."""
    ic = _incontainer()
    d, shm, ev, env = ic._setup(tmp_path / "e", modes="3:follow,4:follow")
    env.update({"FLLIPER_FORMHP_PF2B_STATE_REQS": "7", "FLLIPER_FORMHP_PF2B_MANIFEST_KIB": "512", "FLLIPER_FORMHP_PF2B_NOTE": "two words",
                "FLLIPER_FORMHP_PF2B_MEMOP": "1",                       # the switch that was missing in Image A
                "FLLIPER_FORMHP_PEER_CARDS": "x", "FLLIPER_X": "1", "SOME_FOREIGN_VAR": "no", "FLLIPER_lower": "no-not-a-switch-name",
                "FLLIPER_V100_TMS_DIR": "/container/own/tms",           # excluded: the script owns this path
                "FLLIPER_NVCC": "/usr/local/cuda-13/bin/nvcc", "FLLIPER_V100_NVCC": "/x/nvcc",
                "FLLIPER_V100_CACHE": "/x/cache", "FLLIPER_V100_1CAT_SO_DIR": "/x/so"})   # the toolchain names: excluded too, each with its reason
    p = ic._start(env)
    ic._wait_for(lambda: (ic._recs(d, 3) and ic._recs(d, 4)) or p.p.poll() is not None, 15)
    if p.p.poll() is None:
        p.term()
    rc, out = ic._finish(p)
    pe = ic._recs(d, 3)[0]["env"]
    assert pe["FLLIPER_FORMHP_PF2B_STATE_REQS"] == "7" and pe["FLLIPER_FORMHP_PF2B_MANIFEST_KIB"] == "512", out
    assert pe["FLLIPER_FORMHP_PF2B_NOTE"] == "two words"                                      # no word splitting
    assert pe["FLLIPER_FORMHP_PF2B_MEMOP"] == "1" and pe["FLLIPER_X"] == "1" and pe["FLLIPER_FORMHP_PEER_CARDS"] == "x", "all FLLIPER_* arrive, not only the PF2b prefix"
    assert "SOME_FOREIGN_VAR" not in pe and "FLLIPER_lower" not in pe and "LEAK_ME" not in pe
    assert pe.get("FLLIPER_V100_TMS_DIR") != "/container/own/tms", "the excluded path of the container never reaches the V100 peer"
    for nm in ("FLLIPER_NVCC", "FLLIPER_V100_NVCC", "FLLIPER_V100_CACHE", "FLLIPER_V100_1CAT_SO_DIR"):
        assert nm not in pe, f"the excluded toolchain name {nm} must not reach the peer"                           # the V100 keeps its own sm_70 toolchain values
    assert set(pe["DREI_V100_ENV_EXCLUDED"].split(",")) == {"FLLIPER_V100_TMS_DIR", "FLLIPER_NVCC", "FLLIPER_V100_NVCC",
                                                            "FLLIPER_V100_CACHE", "FLLIPER_V100_1CAT_SO_DIR"}
    line = [ln for ln in out.splitlines() if "V100-INIT ENV passed=" in ln][0]
    assert "FLLIPER_FORMHP_PF2B_MANIFEST_KIB" in line and "FLLIPER_FORMHP_PF2B_NOTE" in line and "FLLIPER_X" in line and "n=" in line
    excl = line.split("excluded=", 1)[1]
    assert set(excl.split(",")) == {"FLLIPER_V100_TMS_DIR", "FLLIPER_NVCC", "FLLIPER_V100_NVCC",
                                    "FLLIPER_V100_CACHE", "FLLIPER_V100_1CAT_SO_DIR"}                              # the init line names all five exclusions
    assert "two words" not in line and "512" not in line and "/container/own/tms" not in line                      # names only
    assert "/x/nvcc" not in line and "/usr/local/cuda-13" not in line and "/x/cache" not in line and "/x/so" not in line
    # the explicit DREI_V100_PEER_ENV still wins for a name it sets again; without a FLLIPER_ variable the line says none (and names no exclusion)
    d2, _s, _e, env2 = ic._setup(tmp_path / "f", modes="3:follow,4:follow")
    p2 = ic._start(env2)
    ic._wait_for(lambda: (ic._recs(d2, 3) and ic._recs(d2, 4)) or p2.p.poll() is not None, 15)
    if p2.p.poll() is None:
        p2.term()
    rc2, out2 = ic._finish(p2)
    line2 = [ln for ln in out2.splitlines() if "V100-INIT ENV" in ln][0]
    assert "passed=FLLIPER_PDFLIP_EVIDENCE_DIR n=1" in line2 and "excluded=" not in line2, out2     # the harness itself exports only the evidence dir; no exclusion is named when none applies


def test_the_exclusion_list_of_the_init_script_is_named_with_a_reason_each():
    """Every excluded name sits in PEER_ENV_EXCLUDED with a comment on its own line (no silent filter)."""
    s = INIT_SH.read_text()
    block = s[s.index("PEER_ENV_EXCLUDED=("):]
    block = block[: block.index("\n)\n")]
    names = [ln for ln in block.splitlines()[1:] if ln.strip()]
    assert names and all(re.match(r"\s+FLLIPER_[A-Z0-9_]+\s+#\s+\S", ln) for ln in names), names


def test_the_peer_logs_the_flliper_switches_it_received_by_name(tmp_path):
    """V100-ENV flliper n= keys= [excluded=] in the first lines of the peer log (the dry run shows the same line the gate sees)."""
    py, sent = _fake_tree(tmp_path)
    env = _clean_env(DREI_V100_TREE_PYTHON=str(py), DREI_V100_LEAN_CHAIN="off", DREI_V100_LEAN_ROOTS="flliper.srt.layers.moe.probe_mod",
                     FLLIPER_B="2", FLLIPER_A="1", DREI_V100_ENV_EXCLUDED="FLLIPER_V100_TMS_DIR", NOT_A_SWITCH="x")
    env = {k: v for k, v in env.items() if not k.startswith("FLLIPER_") or k in ("FLLIPER_A", "FLLIPER_B")}      # a developer's shell cannot change the count
    p = subprocess.run([sys.executable, "-I", str(RANK_PY), "--lean-dry-run"], env=env, capture_output=True, text=True, timeout=60, cwd=str(tmp_path))
    out = p.stdout + p.stderr
    assert "V100-ENV flliper n=2 keys=FLLIPER_A,FLLIPER_B excluded=FLLIPER_V100_TMS_DIR" in out, out
    assert "NOT_A_SWITCH" not in out
