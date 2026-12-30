# SPDX-License-Identifier: Apache-2.0
"""formhp-einecode-rangstart-a (12.11.2026, Linie A stage a): the server starts a scheduler rank in a FOREIGN interpreter (the V100 ranks).

Measured on the rig the same day (the running container, torch 2.11 server python -> torch 2.10 V100 python): ``multiprocessing`` ``set_executable``
does NOT carry a foreign interpreter (the child inherits the parent's ``sys.path`` and dies with ``No module named '_random'``); ``subprocess.Popen`` with
an inherited pipe fd works. This file pins the module ``entrypoints/foreign_rank.py`` and the seam in ``Engine._launch_scheduler_processes``:

(1) the spec parser: unset = nothing (default path unchanged); every defect a named error; the switch off + a spec for the rank = a named refusal
(2) the child environment is ``env -i`` like v100_init.sh: FLLIPER_* of the server passed except the NAMED exclusions (pinned against the shell array), the
    server's Python world (PYTHONPATH, VIRTUAL_ENV, CUDA_VISIBLE_DEVICES, ...) never
(3) the argv: wrapper first, ``python -I entry --ready-fd ...``
(4) a REAL launch (a fake wrapper in front of a real interpreter): the ready dict arrives over the inherited fd, ``-I`` keeps PYTHONPATH out, the wrapper ran,
    the proc adapter carries pid / is_alive / exitcode / join, a dead child is EOF on the reader (the parent closed its write end)
(5) ``Engine._wait_for_scheduler_ready`` works over the adapter and the reader unchanged (ready and died)
(6) the seam in engine.py comes BEFORE the mp.Process path and is a no-op without the variable
"""
from __future__ import annotations

import os
import re
import stat
import sys
import textwrap

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from flliper.srt.entrypoints import foreign_rank as fr  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
ENGINE = os.path.join(ROOT, "python", "flliper", "srt", "entrypoints", "engine.py")
V100_INIT = os.path.join(ROOT, "python", "flliper", "srt", "layers", "moe", "formhp_v100_container", "v100_init.sh")

ENTRY = textwrap.dedent(
    """
    import os, sys
    from multiprocessing.connection import Connection
    a = dict(zip(sys.argv[1::2], sys.argv[2::2]))
    mode = os.environ.get("T_MODE", "ready")
    if mode == "die":
        sys.exit(3)
    w = Connection(int(a["--ready-fd"]), readable=False)
    w.send({"status": "ready", "pid": os.getpid(), "pythonpath": os.environ.get("PYTHONPATH"), "isolated": sys.flags.isolated,
            "fllip": {k: v for k, v in os.environ.items() if k.startswith("FLLIPER_")}, "argv": sys.argv[1:],
            "cvd": os.environ.get("CUDA_VISIBLE_DEVICES"), "venv": os.environ.get("VIRTUAL_ENV"), "exe": sys.executable})
    w.close()
    """
)


def _entry(tmp_path):
    p = tmp_path / "entry.py"
    p.write_text(ENTRY)
    return str(p)


def _wrapper(tmp_path):
    p = tmp_path / "fake_nvv.sh"
    p.write_text('#!/bin/sh\necho ran > "$T_WRAP_MARK"\nexec "$@"\n')
    p.chmod(p.stat().st_mode | stat.S_IXUSR)
    return str(p)


def _spec(tmp_path, **kw):
    base = dict(tp_rank=3, python=sys.executable, wrapper=_wrapper(tmp_path), entry=_entry(tmp_path), bdf="0000:14:00.0", gpu_id=0,
                env=(("T_WRAP_MARK", str(tmp_path / "mark")),), args=())
    base.update(kw)
    return fr.ForeignRankSpec(**base)


# ---------------------------------------------------------------------------------------------------------------- (1) specs
def test_unset_and_empty_are_no_foreign_rank():
    assert fr.parse_specs(None) == {} and fr.parse_specs("") == {} and fr.parse_specs("  ") == {}
    assert fr.spec_for_rank(3, {}) is None, "the default path: no variable, no foreign rank"


def test_a_good_spec_gets_the_tree_defaults(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_V100_AS_RANK", "0")   # LA13B: the tree defaults of a spec as the old external form had them (with the switch ON a mode-less spec is a member on the scheduler clone)
    s = fr.parse_specs('[{"tp_rank": 3, "bdf": "0000:14:00.0"}, {"tp_rank": 4}]')
    assert sorted(s) == [3, 4]
    assert s[3].python == "/opt/flliper/v100/bin/python" and s[3].wrapper.endswith("formhp_v100_container/nvv_c.sh") and s[3].entry.endswith("v100_rank.py")
    assert s[3].bdf == "0000:14:00.0" and s[3].gpu_id == 0


def test_an_explicit_empty_wrapper_means_none():
    assert fr.parse_specs('[{"tp_rank": 3, "wrapper": ""}]')[3].wrapper == ""


@pytest.mark.parametrize("text,needle", [
    ("{", "not JSON"), ("{}", "non-empty JSON list"), ("[]", "non-empty JSON list"), ("[3]", "must be an object"),
    ('[{"bdf": "x"}]', "tp_rank"), ('[{"tp_rank": -1}]', "tp_rank"), ('[{"tp_rank": true}]', "tp_rank"),
    ('[{"tp_rank": 3, "color": 1}]', "unknown field"), ('[{"tp_rank": 3}, {"tp_rank": 3}]', "twice"),
    ('[{"tp_rank": 3, "env": [1]}]', "env must be"), ('[{"tp_rank": 3, "args": "x"}]', "args must be"),
])
def test_every_defect_is_a_named_error(text, needle):
    with pytest.raises(fr.ForeignRankError, match=needle):
        fr.parse_specs(text)


def test_switch_off_with_a_spec_for_the_rank_refuses_by_name_and_leaves_other_ranks_alone():
    env = {fr.ENV_SPECS: '[{"tp_rank": 3}]', fr.ENV_SWITCH: "0"}
    with pytest.raises(fr.ForeignRankError, match="FLLIPER_FOREIGN_RANK_LAUNCH=0"):
        fr.spec_for_rank(3, env)
    assert fr.spec_for_rank(0, env) is None, "a rank that is not named is never touched"
    assert fr.spec_for_rank(3, {fr.ENV_SPECS: '[{"tp_rank": 3}]'}) is not None, "the switch defaults ON"


# ---------------------------------------------------------------------------------------------------------------- (2) environment
def test_child_env_is_env_i_plus_fllip_minus_the_named_exclusions(tmp_path):
    parent = {"PATH": "/x", "HOME": "/h", "PYTHONPATH": "/server/site", "PYTHONHOME": "/server", "VIRTUAL_ENV": "/opt/venv", "CUDA_VISIBLE_DEVICES": "0",
              "LD_PRELOAD": "/x.so", "FLLIPER_FORMHP_THING": "1", "FLLIPER_NVCC": "/cuda13/nvcc", "FLLIPER_V100_NVCC": "/c/nvcc", "OTHER": "z",
              fr.ENV_SPECS: "[]", fr.ENV_SWITCH: "1"}
    e = fr.child_env(_spec(tmp_path, env=(("ONE", "1"),)), parent)
    assert e["FLLIPER_FORMHP_THING"] == "1" and e["ONE"] == "1"
    for gone in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "CUDA_VISIBLE_DEVICES", "LD_PRELOAD", "FLLIPER_NVCC", "FLLIPER_V100_NVCC", "OTHER", fr.ENV_SPECS, fr.ENV_SWITCH):
        assert gone not in e, gone
    assert e["PATH"].startswith("/usr/local/sbin") and e["HOME"] == "/root" and e["PYTHONDONTWRITEBYTECODE"] == "1"


def test_the_spec_may_set_a_scrubbed_name_itself():
    e = fr.child_env(fr.ForeignRankSpec(tp_rank=3, env=(("CUDA_VISIBLE_DEVICES", "1"),)), {"CUDA_VISIBLE_DEVICES": "0"})
    assert e["CUDA_VISIBLE_DEVICES"] == "1"


def test_exclusion_list_is_the_one_of_v100_init():
    text = open(V100_INIT).read()
    m = re.search(r"PEER_ENV_EXCLUDED=\((.*?)\n\)", text, re.S)
    names = tuple(re.findall(r"^\s*(FLLIPER_[A-Z0-9_]+)", m.group(1), re.M))
    assert set(names) == set(fr.PEER_ENV_EXCLUDED) and len(names) == len(fr.PEER_ENV_EXCLUDED), (names, fr.PEER_ENV_EXCLUDED)


# ---------------------------------------------------------------------------------------------------------------- (3) argv
def test_argv_layout(tmp_path):
    s = _spec(tmp_path, args=("--x", "1"))
    a = fr.child_argv(s, 7, "/tmp/p.pkl")
    assert a[0] == s.wrapper and a[1] == s.python and a[2] == "-I" and a[3] == s.entry
    assert a[4:10] == ["--ready-fd", "7", "--payload", "/tmp/p.pkl", "--tp-rank", "3"] and "--bdf" in a and a[-2:] == ["--x", "1"]
    b = fr.child_argv(_spec(tmp_path, wrapper="", bdf=""), 7, "p")
    assert b[0] == sys.executable and "--bdf" not in b


# ---------------------------------------------------------------------------------------------------------------- (4) real launch
def test_real_launch_ready_dict_over_the_inherited_fd(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", "/server/site-packages")        # the server's world: must NOT arrive
    monkeypatch.setenv("VIRTUAL_ENV", "/opt/venv")
    monkeypatch.setenv("FLLIPER_FORMHP_THING", "42")
    monkeypatch.setenv("FLLIPER_NVCC", "/cuda13/nvcc")
    spec = _spec(tmp_path)
    proc, reader = fr.launch_scheduler_rank(spec, "/tmp/payload.pkl")
    try:
        assert reader.poll(30), "no ready message from the child"
        got = reader.recv()
    finally:
        proc.join(30)
    assert got["status"] == "ready" and got["pid"] == proc.pid, "exec all the way down: the Popen pid IS the interpreter"
    assert got["isolated"] == 1 and got["pythonpath"] is None and got["venv"] is None and got["cvd"] is None
    assert got["fllip"].get("FLLIPER_FORMHP_THING") == "42" and "FLLIPER_NVCC" not in got["fllip"]
    assert got["argv"][got["argv"].index("--tp-rank") + 1] == "3" and "--bdf" in got["argv"]
    assert os.path.exists(tmp_path / "mark"), "the wrapper ran before the interpreter"
    assert proc.exitcode == 0 and not proc.is_alive() and proc.name == "foreign_TP3" and proc.daemon is False


def test_the_parent_closes_its_write_end_of_the_ready_pipe(tmp_path, monkeypatch):
    """Not left to garbage collection: a kept reference to the write end would make a dead child silent (no EOF)."""
    import multiprocessing as mp

    real = mp.Pipe
    closed = []

    def spy(duplex=False):
        r, w = real(duplex=duplex)
        orig = w.close

        def close():
            closed.append(True)
            orig()

        w.close = close
        return r, w

    monkeypatch.setattr(mp, "Pipe", spy)
    proc, reader = fr.launch_scheduler_rank(_spec(tmp_path), "/tmp/payload.pkl")
    assert closed, "launch_scheduler_rank must close the parent's copy of the write end itself"
    reader.poll(30)
    reader.recv()
    proc.join(30)


def test_a_dead_child_is_eof_on_the_reader_and_visible_on_the_adapter(tmp_path):
    spec = _spec(tmp_path, env=(("T_WRAP_MARK", str(tmp_path / "mark")), ("T_MODE", "die")))
    proc, reader = fr.launch_scheduler_rank(spec, "/tmp/payload.pkl")
    proc.join(30)
    assert proc.exitcode == 3 and not proc.is_alive()
    assert reader.poll(5), "EOF must wake the reader: the parent's copy of the write end has to be closed"
    with pytest.raises(EOFError):
        reader.recv()


def test_launch_refuses_missing_python_entry_and_wrapper_by_name(tmp_path):
    with pytest.raises(fr.ForeignRankError, match="python"):
        fr.launch_scheduler_rank(_spec(tmp_path, python=str(tmp_path / "nope")), "p")
    with pytest.raises(fr.ForeignRankError, match="entry"):
        fr.launch_scheduler_rank(_spec(tmp_path, entry=str(tmp_path / "nope.py")), "p")
    with pytest.raises(fr.ForeignRankError, match="wrapper"):
        fr.launch_scheduler_rank(_spec(tmp_path, wrapper=str(tmp_path / "nope.sh")), "p")


def test_an_inline_payload_is_refused_by_name():
    with pytest.raises(fr.ForeignRankError, match="file reference"):
        fr.payload_path(object())
    assert fr.payload_path(type("R", (), {"path": "/tmp/x.pkl"})()) == "/tmp/x.pkl"


# ---------------------------------------------------------------------------------------------------------------- (5) engine over the adapter
def _wait_fn():
    import importlib

    return importlib.import_module("flliper.srt.entrypoints.engine")._wait_for_scheduler_ready


def test_engine_wait_for_ready_reads_the_foreign_rank_unchanged(tmp_path):
    spec = _spec(tmp_path)
    proc, reader = fr.launch_scheduler_rank(spec, "/tmp/payload.pkl")
    infos = _wait_fn()([reader], [proc])
    proc.join(30)
    assert infos[0]["status"] == "ready"


def test_engine_wait_for_ready_names_a_dead_foreign_rank(tmp_path):
    spec = _spec(tmp_path, env=(("T_WRAP_MARK", str(tmp_path / "mark")), ("T_MODE", "die")))
    proc, reader = fr.launch_scheduler_rank(spec, "/tmp/payload.pkl")
    with pytest.raises(RuntimeError, match="Rank 0 scheduler died during initialization \\(exit code: 3\\)"):
        _wait_fn()([reader], [proc])


# ---------------------------------------------------------------------------------------------------------------- (6) the seam
def test_seam_comes_before_the_mp_process_path_and_without_the_variable_it_is_a_noop():
    src = open(ENGINE).read()
    a = src.index("foreign_rank.spec_for_rank(tp_rank)")
    b = src.index("reader, writer = mp.Pipe(duplex=False)", a)
    c = src.index("proc = mp.Process(", a)
    assert a < b < c, "the foreign branch must sit in front of the mp.Pipe / mp.Process path"
    seg = src[a:b]
    assert "continue" in seg and "_launch_foreign(_foreign, tp_rank, pp_rank)" in seg
    closure = src[src.index("def _launch_foreign("):a]
    assert "launch_scheduler_rank" in closure and "build_ticket" in closure and "write_ticket" in closure   # stage 2: a rank ticket, no pickle
    assert fr.spec_for_rank(0, {}) is None


# ---------------------------------------------------------------------------------------------------------------- (7) ranks outside the TP world
def test_external_specs_are_the_ranks_the_world_loop_never_reaches():
    env = {fr.ENV_SPECS: '[{"tp_rank": 1}, {"tp_rank": 3, "bdf": "0000:14:00.0"}, {"tp_rank": 4}]'}
    assert sorted(fr.external_specs(3, env)) == [3, 4], "ranks 3 and 4 lie outside a TP world of 3 (the Form B V100 peers)"
    assert sorted(fr.external_specs(2, env)) == [3, 4] and sorted(fr.external_specs(4, env)) == [4]
    assert fr.external_specs(5, env) == {}, "promoted into the world: the loop over range(tp_size) starts them, nothing is started twice"
    assert fr.external_specs(3, {}) == {}


def test_external_specs_with_the_switch_off_refuse_by_name():
    env = {fr.ENV_SPECS: '[{"tp_rank": 3}]', fr.ENV_SWITCH: "0"}
    with pytest.raises(fr.ForeignRankError, match="outside the TP world"):
        fr.external_specs(3, env)
    assert fr.external_specs(4, env) == {}, "nothing named outside the world: nothing to refuse"


def test_engine_starts_external_ranks_in_the_same_launch_before_the_readiness_wait():
    src = open(ENGINE).read()
    a = src.index("foreign_rank.external_specs(server_args.tp_size)")
    assert src.index("_launch_foreign(_fs, _r, 0)", a) > a
    assert "pp_size != 1 or server_args.nnodes != 1" in src[a:a + 600], "pure single-node TP only"
    b = src.index("# Launch the data parallel controller", a)
    assert a < b, "inside the dp_size == 1 branch, next to the world's ranks"
    w = src.index("def wait_for_ready():", a)
    assert a < w, "started BEFORE the readiness wait that covers scheduler_procs"
    assert "(0, 0, 0) if _tp_rank >= server_args.tp_size" in src


# ---------------------------------------------------------------------------------------------------------------- (8) review R1 / R2: the peer line of v100_init.sh
def test_child_env_has_what_v100_inits_peer_line_has(tmp_path):
    tms = tmp_path / "tms"
    (tms / "torch_memory_saver").mkdir(parents=True)
    (tms / "torch_memory_saver_hook_mode_preload_cu12_ring_current.so").write_text("")
    parent = {"FLLIPER_REVISION_NF": "abc123", "FLLIPER_NVCC": "/n", "FLLIPER_V100_TMS_DIR": "/other", "DREI_V100_TMS_DIR": str(tms), "FLLIPER_PDFLIP_EVIDENCE_DIR": "/evd",
              "DREI_V100_CUDA_CACHE": "/cache/x", "NCCL_P2P_DISABLE": "1", "NCCL_MAX_CTAS": "8", "TORCH_NCCL_ASYNC_ERROR_HANDLING": "1", "CUDA_DEVICE_MAX_CONNECTIONS": "32",
              "CUDA_VISIBLE_DEVICES": "0", "CUDA_FOO": "x", "DREI_V100_PEER_ENV": 'FLLIPER_FORMHP_PEERWAIT_MEMOP=0 FLLIPER_X="a b"'}
    e = fr.child_env(_spec(tmp_path, tp_rank=4, env=(("FLLIPER_X", "from-spec"),)), parent)
    assert e["CUDA_CACHE_PATH"] == "/cache/x" and e["FLLIPER_REVISION_NF"] == "abc123"
    assert e["DREI_V100_ENV_EXCLUDED"] == "FLLIPER_NVCC,FLLIPER_REVISION_NF,FLLIPER_V100_TMS_DIR", "the exclusions the server had, named like the shell names them"
    assert e["CUDA_ENABLE_COREDUMP_ON_EXCEPTION"] == "1" and e["CUDA_ENABLE_CPU_COREDUMP_ON_EXCEPTION"] == "0" and e["CUDA_COREDUMP_FILE"] == "/evd/v100-peer/v100-r4-%h.%p.nvcudmp"
    assert e["FLLIPER_V100_TMS_DIR"] == str(tms) and e["FLLIPER_V100_TMS_SO"].endswith("preload_cu12_ring_current.so")
    assert e["NCCL_P2P_DISABLE"] == "1" and e["NCCL_MAX_CTAS"] == "8" and e["TORCH_NCCL_ASYNC_ERROR_HANDLING"] == "1" and e["CUDA_DEVICE_MAX_CONNECTIONS"] == "32"
    assert "CUDA_VISIBLE_DEVICES" not in e and "CUDA_FOO" not in e, "only the three named families of the engine reach the child"
    assert e["FLLIPER_FORMHP_PEERWAIT_MEMOP"] == "0" and e["FLLIPER_X"] == "a b", "DREI_V100_PEER_ENV words win, last"


def test_core_dump_pair_off_and_no_tms_without_the_package(tmp_path):
    e = fr.child_env(_spec(tmp_path), {"DREI_V100_GPU_COREDUMP": "0", "DREI_V100_TMS_DIR": str(tmp_path / "nope")})
    assert "CUDA_ENABLE_COREDUMP_ON_EXCEPTION" not in e and "CUDA_COREDUMP_FILE" not in e
    assert "FLLIPER_V100_TMS_DIR" not in e and "FLLIPER_V100_TMS_SO" not in e
    assert e["CUDA_CACHE_PATH"] == fr.CUDA_CACHE_DEFAULT and "DREI_V100_ENV_EXCLUDED" not in e


def test_the_names_of_the_peer_line_are_in_both_the_shell_and_the_python():
    shell = open(V100_INIT).read()
    py = open(fr.__file__).read()
    for name in ("CUDA_CACHE_PATH", "FLLIPER_REVISION_NF", "DREI_V100_ENV_EXCLUDED", "FLLIPER_V100_TMS_DIR", "FLLIPER_V100_TMS_SO", "PYTHONDONTWRITEBYTECODE", "DREI_V100_PEER_ENV",
                 "DREI_V100_TMS_DIR", "DREI_V100_CUDA_CACHE"):
        assert name in shell and name in py, name
    # the GPU core-dump words (formhp-xid31-1112) arrived in v100_init.sh with their own commit: where the shell has them, the Python has the same ones; the Python always has them
    core = ("CUDA_ENABLE_COREDUMP_ON_EXCEPTION", "CUDA_ENABLE_CPU_COREDUMP_ON_EXCEPTION", "CUDA_COREDUMP_FILE", "DREI_V100_GPU_COREDUMP")
    assert all(n in py for n in core)
    assert all(n in shell for n in core) or not any(n in shell for n in core), "the shell has the core-dump words as a set or not at all"


def test_the_launch_runs_in_a_core_directory_of_the_evidence_volume(tmp_path):
    entry = tmp_path / "e.py"
    entry.write_text("import os, sys\nfrom multiprocessing.connection import Connection\na = dict(zip(sys.argv[1::2], sys.argv[2::2]))\nc = Connection(int(a['--ready-fd']), readable=False)\nc.send({'cwd': os.getcwd()})\nc.close()\n")
    spec = fr.ForeignRankSpec(tp_rank=3, python=sys.executable, wrapper="", entry=str(entry))
    proc, reader = fr.launch_scheduler_rank(spec, "/tmp/p.pkl", environ={"FLLIPER_PDFLIP_EVIDENCE_DIR": str(tmp_path / "evd")})
    try:
        assert reader.poll(30)
        cwd = reader.recv()["cwd"]
    finally:
        proc.join(30)
    assert cwd.startswith(str(tmp_path / "evd" / "core" / "v100-peer-")), cwd
