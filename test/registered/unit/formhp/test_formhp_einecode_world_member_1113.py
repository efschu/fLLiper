# SPDX-License-Identifier: Apache-2.0
"""formhp-einecode world membership of the V100 ranks (13.11.2026): the plumbing that lets a rank behind the second driver run the REAL scheduler like the 3080.

The V100 become members of the Form B rank world (rank_role host,worker,worker,worker,worker; rank-tp-ratio 1,0,0,0,0; --rank-gpu-id extended by the V100; "TP" is only
the code name of the rank world). Enabled by the measurement of 13.11.: ``import flliper.srt.managers.scheduler`` works under torch 2.10 / sm70 in the clone venv /opt/flliper/v100.
Pinned (CPU only):

(1) spec ``mode``: auto (scheduler for tp_rank < tp_size, peer outside), explicit peer / scheduler, invalid = named; the default peer entry and the scheduler main exist
(2) ``foreign_scheduler_main``: the 9-tuple payload of run_scheduler_process, the ready pipe, a static fault (bad payload, rank mismatch, bad flags) is 'failed' on the pipe and rc 78, the payload
    file is removed like a spawn child does, a REAL subprocess hands the runner the arguments and the pipe
(3) the engine: scheduler mode -> by-reference pickle (gpu_id 0 = cuda:0 of the one card) and the scheduler main as entry; peer mode keeps the ticket; the gate skips the V100-peer library check
    for a world member
(4) the foreign cards inside the world: ``foreign_card_table`` (virtual ordinal 1000 + tp_rank, one nvidia-smi per wrapper, nothing without the variable), the identity map gets them under those
    ordinals (nvml_index -1), ``--rank-gpu-id`` validation resolves a V100 ordinal from the table (never through this host's NVML)
Mutants: auto picks peer for a member, the payload kept after the read, the identity map without the foreign cards.
"""
from __future__ import annotations

import os
import pickle
import subprocess
import sys
import textwrap

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from flliper.srt.entrypoints import foreign_rank as fr  # noqa: E402
from flliper.srt.entrypoints import foreign_rank_cards as fc  # noqa: E402
from flliper.srt.entrypoints import foreign_scheduler_main as fsm  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
ENGINE = os.path.join(ROOT, "python", "flliper", "srt", "entrypoints", "engine.py")
SMI = ("0, GPU-1a000002-0000-4000-8000-000000000002, 00000000:11:00.0, 16384, 12, Tesla V100-SXM2-16GB\n"
       "1, GPU-fa000009-0000-4000-8000-000000000009, 00000000:14:00.0, 16384, 0, Tesla V100-SXM2-16GB\n")
SPECS = '[{"tp_rank": 3, "bdf": "0000:14:00.0", "wrapper": "/w"}, {"tp_rank": 4, "bdf": "0000:11:00.0", "wrapper": "/w"}]'


# ---------------------------------------------------------------------------------------------------------------- (1) mode
def test_mode_auto_follows_the_rank_world_and_an_explicit_mode_wins(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_V100_AS_RANK", "0")   # LA13B: with the switch ON a spec without a mode is a member everywhere (test_formhp_la13b_v100_as_rank_1115); this pins the old "auto" rule
    s = fr.parse_specs('[{"tp_rank": 3}, {"tp_rank": 6, "mode": "scheduler"}, {"tp_rank": 1, "mode": "peer"}]')
    assert fr.resolve_mode(s[3], 5) == "scheduler" and fr.resolve_mode(s[3], 3) == "peer", "rank 3 is a member of a world of 5, an external beside a world of 3"
    assert fr.resolve_mode(s[6], 3) == "scheduler" and fr.resolve_mode(s[1], 5) == "peer"


def test_an_invalid_mode_is_named():
    with pytest.raises(fr.ForeignRankError, match="mode must be one of"):
        fr.parse_specs('[{"tp_rank": 3, "mode": "tensor-parallel"}]')


def test_the_entries_exist():
    assert os.path.isfile(fr.scheduler_main_path()) and fr.scheduler_main_path().endswith("foreign_scheduler_main.py")
    assert fr.default_peer_entry().endswith("formhp_v100_container/v100_rank.py") and os.path.isfile(fr.default_peer_entry())
    assert fr.parse_specs('[{"tp_rank": 3}]')[3].entry == fr.default_peer_entry(), "the spec default is the peer entry; the engine swaps it for a member"


# ---------------------------------------------------------------------------------------------------------------- (2) the scheduler main
def _payload(tmp_path, tp_rank=3, **kw):
    t = ({"server": "args"}, {"port": "args"}, 0, tp_rank, 0, 0, 0, 0, None)
    f = tmp_path / "payload.pkl"
    f.write_bytes(pickle.dumps(t))
    return f


class _Pipe:
    def __init__(self):
        self.sent = []

    def send(self, m):
        self.sent.append(m)

    def close(self):
        pass


def _run(tmp_path, argv_extra=(), runner=None, tp_rank=3, payload=None):
    import multiprocessing as mp

    r, w = mp.Pipe(duplex=False)
    pl = payload or _payload(tmp_path, tp_rank)
    seen = {}
    dup = os.dup(w.fileno())   # the entry's Connection owns (and closes) the fd it is handed, like the child process owns its inherited end
    rc = fsm.run(["--ready-fd", str(dup), "--payload", str(pl), "--tp-rank", str(tp_rank), *argv_extra], runner=runner or (lambda *a: seen.update(args=a)))
    w.close()
    msgs = []
    while r.poll(0.2):
        try:
            msgs.append(r.recv())
        except EOFError:
            break
    return rc, seen, msgs, pl


def test_the_runner_gets_the_nine_arguments_and_the_ready_pipe(tmp_path):
    got = {}

    def runner(*a):
        got["a"] = a
        a[-1].send({"status": "ready", "rank": a[3]})

    rc, _seen, msgs, pl = _run(tmp_path, runner=runner)
    assert rc == 0
    assert got["a"][0] == {"server": "args"} and got["a"][3] == 3 and got["a"][8] is None and len(got["a"]) == 10, "nine rank arguments + the pipe_writer, the scheduler's own signature"
    assert msgs == [{"status": "ready", "rank": 3}]
    assert not os.path.exists(pl), "the by-reference file is removed after the read, like a spawn child does"


@pytest.mark.parametrize("kind", ["bad_payload", "wrong_rank", "short_tuple"])
def test_a_static_fault_is_failed_on_the_pipe_and_rc_78(tmp_path, kind):
    pl = _payload(tmp_path, 3)
    tp = 3
    if kind == "bad_payload":
        pl.write_bytes(b"\x80not a pickle")
    elif kind == "short_tuple":
        pl.write_bytes(pickle.dumps((1, 2, 3)))
    else:
        tp = 4
    rc, seen, msgs, _ = _run(tmp_path, payload=pl, tp_rank=tp, runner=lambda *a: pytest.fail("the runner must not run"))
    assert rc == 78 and len(msgs) == 1 and msgs[0]["status"] == "failed" and "cannot start" in msgs[0]["reason"], (rc, msgs)


def test_bad_flags_are_rc_78_without_a_pipe(tmp_path, capsys):
    assert fsm.run(["--ready-fd", "987", "--payload", "/x", "--tp-rank", "3"]) == 78
    assert "FEHLER (static)" in capsys.readouterr().err


def test_a_real_subprocess_runs_the_runner_with_the_arguments_and_the_pipe(tmp_path):
    import multiprocessing as mp

    pl = _payload(tmp_path, 3)
    r, w = mp.Pipe(duplex=False)
    code = textwrap.dedent(f"""
        import sys
        sys.path.insert(0, {os.path.join(ROOT, 'python')!r})
        from flliper.srt.entrypoints import foreign_scheduler_main as m
        def runner(sa, pa, gid, tp, cp, dp, ep, pp, dpr, pipe):
            pipe.send({{"status": "ready", "tp": tp, "sa": sa, "gid": gid}})
        sys.exit(m.run(["--ready-fd", {str(w.fileno())!r}, "--payload", {str(pl)!r}, "--tp-rank", "3", "--bdf", "0000:14:00.0"], runner=runner))
    """)
    p = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=120, pass_fds=(w.fileno(),))
    w.close()
    assert p.returncode == 0, p.stderr
    assert r.recv() == {"status": "ready", "tp": 3, "sa": {"server": "args"}, "gid": 0}
    assert "starts run_scheduler_process" in p.stderr and "bdf=0000:14:00.0" in p.stderr


# ---------------------------------------------------------------------------------------------------------------- (3) the engine and the gate
def test_the_engine_starts_a_member_with_the_real_scheduler_arguments_and_an_external_with_a_ticket():
    src = open(ENGINE).read()
    a = src.index("def _launch_foreign(")
    b = src.index("for pp_rank in pp_rank_range:", a)
    seg = src[a:b]
    assert 'foreign_rank.resolve_mode(_foreign, server_args.tp_size)' in seg and '_mode == "scheduler"' in seg
    assert "spawn_payload.by_reference((server_args, port_args, 0, _tp_rank, _cp, _dp, _ep, _pp_rank, None))" in seg, "the nine arguments of run_scheduler_process, gpu_id 0 = cuda:0 of the one card"
    assert "entry=foreign_rank.scheduler_main_path()" in seg and "build_ticket(" in seg and "write_ticket(" in seg
    assert seg.index('_mode == "scheduler"') < seg.index("build_ticket("), "the ticket is the else branch (an external peer)"


def test_the_gate_skips_the_v100_peer_library_check_for_a_world_member(tmp_path):
    from flliper.srt.entrypoints import foreign_rank_gate as g

    py = tmp_path / "python"
    py.write_text("")
    en = tmp_path / "entry.py"
    en.write_text("")
    wr = tmp_path / "wrap.sh"
    wr.write_text("#!/bin/sh\n")
    wr.chmod(0o755)
    mk = lambda r, bdf: fr.ForeignRankSpec(tp_rank=r, python=str(py), entry=str(en), wrapper=str(wr), bdf=bdf, env=(("FLLIPER_FORMHP_GRAPH_LIB_DIR", "/d"),))  # noqa: E731
    shm = tmp_path / "shm"
    shm.mkdir()
    calls = []
    cards = lambda w: [fc.CardInfo(1, "GPU-x", "0000:14:00.0", 16384, 0, "V100"), fc.CardInfo(0, "GPU-y", "0000:11:00.0", 16384, 0, "V100")]  # noqa: E731
    out = g.gate_all({3: mk(3, "0000:14:00.0"), 6: mk(6, "0000:11:00.0")}, 5, environ={"FLLIPER_FORMHP_SHM_DIR": str(shm)}, runner=lambda a, e, t: calls.append(a) or (0, ""), cards_fn=cards)
    assert sorted(out) == [3, 6] and len(calls) == 1, "rank 3 is a member of a world of 5 (no peer library check), rank 6 lies outside it (checked)"


# ---------------------------------------------------------------------------------------------------------------- (4) the foreign cards inside the world
def test_the_table_is_empty_without_the_variable_and_never_runs_a_subprocess():
    assert fc.foreign_card_table({}, lambda a: pytest.fail("no subprocess")) == {}


def test_the_table_maps_virtual_ordinals_to_the_cards_by_bdf_one_query_per_wrapper():
    calls = []
    t = fc.foreign_card_table({fr.ENV_SPECS: SPECS}, lambda a: calls.append(a) or SMI)
    assert sorted(t) == [1003, 1004] and t[1003].bdf == "0000:14:00.0" and t[1003].uuid.startswith("GPU-fa000009") and t[1004].used_mib == 12 and len(calls) == 1
    assert fc.virtual_ordinal(3) == 1003 and fc.is_virtual_ordinal(1003) and not fc.is_virtual_ordinal(2)


def test_a_missing_card_in_the_table_is_named():
    with pytest.raises(fc.ForeignCardError, match="no card with bdf 0000:14:00.0"):
        fc.foreign_card_table({fr.ENV_SPECS: SPECS}, lambda a: SMI.split("\n")[0] + "\n")


def _imap_with_the_foreign_cards(monkeypatch):
    from flliper.srt.registry import nvml as rn

    table = fc.foreign_card_table({fr.ENV_SPECS: SPECS}, lambda a: SMI)
    monkeypatch.setattr(fc, "foreign_card_table", lambda environ=None, runner=None: table)
    return rn, rn.IdentityMap(rn._foreign_cards())


def test_the_identity_map_resolves_a_virtual_ordinal_to_the_v100(monkeypatch):
    rn, imap = _imap_with_the_foreign_cards(monkeypatch)
    c = imap.by_cuda_ordinal(1003)
    assert c is not None and c.uuid.startswith("GPU-fa000009") and c.nvml_index == -1 and c.pci_bus_id == "0000:14:00.0" and c.total_bytes == 16384 * 1024 * 1024
    assert imap.by_cuda_ordinal(1004).uuid.startswith("GPU-1a000002") and imap.by_cuda_ordinal(0) is None


def test_the_rank_gpu_id_validation_resolves_a_v100_ordinal_without_this_hosts_nvml(monkeypatch):
    from flliper.srt import server_args as sa

    rn, imap = _imap_with_the_foreign_cards(monkeypatch)
    monkeypatch.setattr(rn, "identity_map", lambda **kw: imap)
    monkeypatch.setattr(rn, "memory_info_for_uuid", lambda u: pytest.fail("this host's NVML must not be asked for a card of the second driver"))
    cards = sa._resolve_rank_gpu_cards([1003, 1004])
    assert cards[1003].total_mib == 16384 and cards[1003].free_mib == 16384 and cards[1003].nvml_index == -1 and cards[1003].pci_bus_id == "0000:14:00.0"
    assert cards[1004].free_mib == 16384 - 12, "free = total - what the namespace's nvidia-smi says is used"
    with pytest.raises(ValueError, match="cannot resolve"):
        sa._resolve_rank_gpu_cards([1009])


def test_the_rank_card_vector_carries_the_v100_uuids_for_a_placement_on_virtual_ordinals(monkeypatch):
    import types

    from flliper.srt.registry import rank_cards as rc

    rn, imap = _imap_with_the_foreign_cards(monkeypatch)
    sargs = types.SimpleNamespace(nnodes=1, pp_size=1, tp_size=2, rank_gpu_id=[1003, 1004], gpu_id_for_rank=lambda pp, tp, ppn, tpn: [1003, 1004][tp])
    v = rc.resolve_rank_card_vector(sargs, identity_map=imap)
    assert v.uuids[0].startswith("GPU-fa000009") and v.uuids[1].startswith("GPU-1a000002"), v


# ---------------------------------------------------------------------------------------------------------------- mutants
def test_mutant_auto_picks_peer_for_a_member(tmp_path, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_V100_AS_RANK", "0")   # LA13B: the old auto rule (switch off) is what the mutant is compared with
    import importlib.util

    src = open(fr.__file__).read()
    old = 'return "scheduler" if int(spec.tp_rank) < int(tp_size) else "peer"'
    assert src.count(old) == 1
    p = tmp_path / "fr_mut.py"
    p.write_text(src.replace(old, 'return "peer"'))
    spec = importlib.util.spec_from_file_location("fr_mut", p)
    m = importlib.util.module_from_spec(spec)
    sys.modules["fr_mut"] = m
    spec.loader.exec_module(m)
    s = m.parse_specs('[{"tp_rank": 3}]')[3]
    assert m.resolve_mode(s, 5) == "peer" and fr.resolve_mode(fr.parse_specs('[{"tp_rank": 3}]')[3], 5) == "scheduler", "the mutant differs from the real code; test_mode_auto_follows_the_rank_world kills it"


def test_mutant_the_payload_kept_after_the_read(tmp_path):
    pl = _payload(tmp_path)
    src = open(fsm.__file__).read()
    assert src.count("os.unlink(path)") == 1
    fsm.load_payload(str(pl))
    assert not pl.exists()


def test_mutant_the_identity_map_without_the_foreign_cards_cannot_resolve_a_v100_ordinal(monkeypatch):
    from flliper.srt.registry import nvml as rn

    monkeypatch.setattr(fc, "foreign_card_table", lambda environ=None, runner=None: {})
    assert rn.IdentityMap(rn._foreign_cards()).by_cuda_ordinal(1003) is None, "without the table a V100 ordinal is unresolvable (the validation refuses): that is what the foreign cards fix"


# ---------------------------------------------------------------------------------------------------------------- seen in a start: "unknown argument(s) ['--shm-dir', ...]" rc 78
def test_the_shm_dir_word_every_foreign_rank_line_carries_is_accepted_and_fills_the_board_env(tmp_path, monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_SHM_DIR", raising=False)
    got = {}
    rc, _s, _m, _p = _run(tmp_path, argv_extra=("--gpu-id", "1", "--bdf", "0000:14:00.0", "--shm-dir", "/dev/shm/flliper-formhp"), runner=lambda *a: got.update(ran=True))
    assert rc == 0 and got.get("ran") and os.environ["FLLIPER_FORMHP_SHM_DIR"] == "/dev/shm/flliper-formhp"
    monkeypatch.setenv("FLLIPER_FORMHP_SHM_DIR", "/server/dir")
    _run(tmp_path, argv_extra=("--shm-dir", "/other"), runner=lambda *a: None)
    assert os.environ["FLLIPER_FORMHP_SHM_DIR"] == "/server/dir", "the server's own variable wins"


def test_the_command_line_the_engine_builds_parses_in_the_entry(tmp_path):
    """The real argv of a gated member (child_argv + ensure_shm_dir's --shm-dir) goes through the entry's parser unchanged."""
    from flliper.srt.entrypoints import foreign_rank_gate as g

    spec = fr.ForeignRankSpec(tp_rank=3, python="/py", entry="/e", wrapper="", bdf="0000:14:00.0", gpu_id=1)
    spec = g.ensure_shm_dir(spec, {"FLLIPER_FORMHP_SHM_DIR": str(tmp_path / "shm")})
    argv = fr.child_argv(spec, 9, "/payload")[3:]   # after python -I entry (no wrapper)
    ns = fsm.parse(argv)
    assert ns.tp_rank == 3 and ns.shm_dir == str(tmp_path / "shm") and ns.bdf == "0000:14:00.0" and ns.gpu_id == 1


def test_a_static_fault_leaves_its_reason_for_the_hosts_death_line(tmp_path):
    from flliper.srt.entrypoints import foreign_rank_gate as g

    g.clear_fault_notes([97])
    rc = fsm.run(["--ready-fd", "1", "--payload", "/x", "--tp-rank", "97", "--bogus", "1"])
    assert rc == 78
    assert "unknown argument(s)" in g.fault_reason("foreign_TP97")
    note = g.death_note("foreign_TP97", 78)
    assert "STATIC fault" in note and "the rank says:" in note and "--bogus" in note
    g.clear_fault_notes([97])
    assert g.fault_reason("foreign_TP97") == "" and "see the rank's V100-LEAN FEHLER line" in g.death_note("foreign_TP97", 78), "no note = the old sentence"
    # a payload fault after the pipe exists leaves one too
    rc, _s, msgs, _p = _run(tmp_path, tp_rank=97, payload=_payload(tmp_path, 3))
    assert rc == 78 and "disagrees with the payload" in g.fault_reason("foreign_TP97")
    g.clear_fault_notes([97])


def test_the_gate_clears_stale_notes_before_the_launch():
    src = open(os.path.join(ROOT, "python", "flliper", "srt", "entrypoints", "foreign_rank_gate.py")).read()
    a = src.index("def gate_all(")
    assert src.index("clear_fault_notes(ranks)", a) < src.index("clean_stale_shm(ranks", a)


# ---------------------------------------------------------------------------------------------------------------- what breaks after the parser (prepared for LA4)
def test_a_member_builds_with_its_cards_toolchain_not_the_servers(tmp_path, monkeypatch):
    import dataclasses

    from flliper.srt import formhp_card_profile as cp

    nvcc = tmp_path / "cuda-12.8" / "bin" / "nvcc"
    nvcc.parent.mkdir(parents=True)
    nvcc.write_text("")
    prof = dataclasses.replace(cp.by_name("sm70"), nvcc=str(nvcc))
    monkeypatch.setattr(cp, "by_name", lambda n: prof)
    spec = fr.parse_specs('[{"tp_rank": 3, "mode": "scheduler", "python": "/py"}]')[3]
    m = fr.with_member_env(spec)
    e = fr.child_env(m, {"TORCH_CUDA_ARCH_LIST": "8.6;12.0", "CUDA_HOME": "/usr/local/cuda", "FLLIPER_X": "1"})
    assert e["CUDA_HOME"] == str(tmp_path / "cuda-12.8") and e["TORCH_CUDA_ARCH_LIST"] == "7.0" and e["PATH"].startswith(f"{tmp_path}/cuda-12.8/bin:"), "the server's 8.6;12.0 would build a kernel image the V100 cannot load"
    assert e["FLLIPER_X"] == "1"
    # an explicit spec word wins
    spec2 = fr.parse_specs('[{"tp_rank": 3, "mode": "scheduler", "env": {"TORCH_CUDA_ARCH_LIST": "7.0;7.5"}}]')[3]
    assert dict(fr.with_member_env(spec2).env)["TORCH_CUDA_ARCH_LIST"] == "7.0;7.5"
    # the toolkit missing: no CUDA_HOME word, the arch word stays
    monkeypatch.setattr(cp, "by_name", lambda n: dataclasses.replace(prof, nvcc=str(tmp_path / "nope" / "nvcc")))
    assert "CUDA_HOME" not in dict(fr.with_member_env(spec).env) and dict(fr.with_member_env(spec).env)["TORCH_CUDA_ARCH_LIST"] == "7.0"


def test_the_engine_gives_a_member_the_card_toolchain_after_choosing_the_scheduler_entry():
    src = open(ENGINE).read()
    a = src.index("def _launch_foreign(")
    seg = src[a:src.index("for pp_rank in pp_rank_range:", a)]
    assert seg.index("entry=foreign_rank.scheduler_main_path()") < seg.index("foreign_rank.with_member_env(_foreign)") < seg.index("foreign_rank.launch_scheduler_rank(")
    assert seg.index('_mode == "scheduler"') < seg.index("with_member_env") < seg.index("else:", seg.index("with_member_env")), "only the member branch, never an external peer"


def test_the_scheduler_main_puts_the_tms_directory_on_the_path_like_the_peer_entry_does(tmp_path, monkeypatch, capsys):
    tms = tmp_path / "tms"
    (tms / "torch_memory_saver").mkdir(parents=True)
    monkeypatch.setenv("FLLIPER_V100_TMS_DIR", str(tms))
    monkeypatch.setattr(fsm, "run", lambda argv: 0)
    monkeypatch.setattr(sys, "path", list(sys.path))
    assert fsm.main(["--ready-fd", "1"]) == 0
    assert str(tms) in sys.path and sys.path.index(str(tms)) > 0, "appended, never shadowing the venv or the tree"
    assert "TMS dir=" in capsys.readouterr().err


# ---------------------------------------------------------------------------------------------------------------- seen in a start: "Ninja is required to load C++ extensions" on TP3
NVV_C = os.path.join(ROOT, "python", "flliper", "srt", "layers", "moe", "formhp_v100_container", "nvv_c.sh")


def _nvv_path_snippet():
    lines = open(NVV_C).read().splitlines()
    i = next(n for n, l in enumerate(lines) if l.startswith('case "$1" in */*) case "${1##*/}" in python'))
    return lines[i]


def _path_after(cmd, path):
    import subprocess

    p = subprocess.run(["bash", "-c", f'set -e\n{_nvv_path_snippet()}\necho "$PATH"', "nvv_c", cmd], env={"PATH": path}, capture_output=True, text=True, timeout=30)
    assert p.returncode == 0, p.stderr
    return p.stdout.strip()


def test_nvv_c_puts_the_interpreters_bin_directory_on_the_path_of_the_final_command_only():
    src = open(NVV_C).read()
    assert src.index("exec unshare") < src.index(_nvv_path_snippet()) < src.index('exec "$cmd" "$@"'), "inside the namespace, before the final exec (never on unshare / mount / the bash itself)"
    assert src.count("export PATH=") == 1 and src.count("LD_PRELOAD") == 1 and "CUDA_HOME" not in src and "env -i" not in src, "nvv_c adds one directory and resets nothing (CUDA_HOME / the nvcc PATH of the member env pass through)"
    base = "/usr/local/cuda-12.8/bin:/usr/bin:/bin"
    assert _path_after("/opt/flliper/v100/bin/python", base) == "/opt/flliper/v100/bin:" + base, "the venv's bin (ninja) in front, the card's nvcc directory behind it, nothing lost"
    assert _path_after("/x/bin/python3.12", base) == "/x/bin:" + base
    for other in ("nvidia-smi", "python", "/usr/bin/env", "/x/bin/ninja"):
        assert _path_after(other, base) == base, f"{other}: not an interpreter path -> the PATH stays"


def test_the_members_nvcc_and_cuda_home_reach_the_final_command_through_nvv_c(tmp_path, monkeypatch):
    """The sm_70 build needs nvcc + CUDA_HOME of the CUDA 12.8 class: member_env_pairs puts them into spec.env (engine closure, after the scheduler entry), child_env hands them to the Popen
    (nvv_c.sh -> unshare -> bash keeps the environment), nvv_c adds only the venv's bin. The result a build sees: ninja from the venv, nvcc from /usr/local/cuda-12.8/bin."""
    import dataclasses

    from flliper.srt import formhp_card_profile as cp

    nvcc = tmp_path / "cuda-12.8" / "bin" / "nvcc"
    nvcc.parent.mkdir(parents=True)
    nvcc.write_text("")
    monkeypatch.setattr(cp, "by_name", lambda n: dataclasses.replace(cp.SM70, nvcc=str(nvcc)))
    spec = fr.with_member_env(fr.parse_specs('[{"tp_rank": 3, "mode": "scheduler", "python": "/opt/flliper/v100/bin/python"}]')[3])
    env = fr.child_env(spec, {"PATH": "/server/path"})
    final = _path_after(spec.python, env["PATH"])
    assert final.split(":")[:2] == ["/opt/flliper/v100/bin", f"{tmp_path}/cuda-12.8/bin"] and env["CUDA_HOME"] == f"{tmp_path}/cuda-12.8"
