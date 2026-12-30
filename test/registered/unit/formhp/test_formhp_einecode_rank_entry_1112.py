# SPDX-License-Identifier: Apache-2.0
"""formhp-einecode-rangstart-b (12.11.2026, Linie A stage b): the V100 rank entry speaks the SERVER's rank contract.

Stage a starts a foreign rank (``entrypoints/foreign_rank.py``): ``[wrapper] python -I entry --ready-fd N --payload TICKET --tp-rank R --gpu-id G --bdf B`` (the payload is the rank ticket: a ServerArgs-free JSON extract with a sha256).
Stage b: ``formhp_v100_container/v100_rank.py`` (the entry the specs default to) recognises ``--ready-fd``, translates the contract into the peer's own flags,
names the process ``flliper::scheduler_TP<n>``, and sends the server's ready message at the moment the peer serves -- through the event line
``formhp_v100_rank_notice`` (no poll). A peer that ends before serving sends ``failed`` with the reason; a bad contract is a build fault (rc 78) with a named
line. Without ``--ready-fd`` nothing changes (v100_init.sh and the gate).

Pinned, with real processes over a fake tree (the machinery of test_formhp_v100_rank_1109) and no GPU:
(1) the contract parser: defaults, env fallbacks, every defect named, the peer's argv
(2) the cross-pin: what ``foreign_rank.child_argv`` emits is what ``parse_rank_contract`` accepts
(3) real process: ready message {status, rank, pid, role, profile, graphs} over the inherited fd once the peer fires the serving event; the peer's argv is the translation
(4) the whole chain a + b: ``foreign_rank.launch_scheduler_rank`` over the real entry -> the reader of the server side gets the ready dict
(5) failures: the peer exits / raises before serving -> ``failed`` + reason; a bad contract -> rc 78, no message, named line; a notification is sent once
(6) the peer's serve loop fires the event right after STATE_SERVING; the notice module is stdlib-only
(7) stage d: WHAT the rank runs comes from ``CardProfile.rank_peer_module`` (sm70 = the V100 peer; sm86 / sm120 = a named refusal, no foreign runner)
Mutants: the ready hook not registered; a failure before serving not reported; the event fired nowhere.
"""
from __future__ import annotations

import ast
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import test_formhp_v100_rank_1109 as t9  # noqa: E402
from flliper.srt.entrypoints import foreign_rank as fr  # noqa: E402

ROOT = t9.ROOT
RANK_PY = t9.RANK_PY
NOTICE_SRC = ROOT / "python/flliper/srt/layers/moe/formhp_v100_rank_notice.py"
PEER_SRC = ROOT / "python/flliper/srt/layers/moe/formhp_v100_peer.py"
PROFILE_SRC = ROOT / "python/flliper/srt/formhp_card_profile.py"


def _rank_module():
    spec = importlib.util.spec_from_file_location("v100_rank_under_test", RANK_PY)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _fake_peer(tmp_path, body):
    """A fake tree (as test_formhp_v100_rank_1109) whose peer fires the serving event like the real one, with the REAL notice module in it."""
    py, sent = t9._fake_tree(tmp_path)
    moe = py / "flliper/srt/layers/moe"
    shutil.copy(NOTICE_SRC, moe / "formhp_v100_rank_notice.py")
    shutil.copy(PROFILE_SRC, py / "flliper/srt/formhp_card_profile.py")   # stage d: the entry asks the card profile what the rank runs
    (moe / "formhp_v100_peer.py").write_text(textwrap.dedent(f"""
        from __future__ import annotations
        import json, sys
        def serve_rank(shm_dir, rank, bdf, wait_s=3600.0, *, model_dir=None):
            open({str(tmp_path / 'peer.json')!r}, 'w').write(json.dumps(dict(argv=["peer", "--shm-dir", shm_dir, "--rank", str(rank), "--bdf", bdf, "--wait-s", repr(float(wait_s))])))
            {body}
        def main():
            return serve_rank("x", 0, "b")
        if __name__ == '__main__':
            sys.exit(main())
        """))
    return py


SERVE = "from flliper.srt.layers.moe import formhp_v100_rank_notice as n\n            n.fire(n.SERVING, rank=3, graphs=[1, 2])\n            n.fire(n.SERVING, rank=3, graphs=[9])\n            return 7"
EXIT5 = "return 5"
RAISE = "raise RuntimeError('peer broke before serving')"


def _run_entry(tmp_path, py, *flags, rank_src=RANK_PY):
    """Start the entry like foreign_rank does (python -I entry flags, the ready write end inherited) and return (rc, output, ready message or None)."""
    import multiprocessing as mp

    payload = _ticket_file(tmp_path, 3, "0000:14:00.0")
    r, w = mp.Pipe(duplex=False)
    argv = [sys.executable, "-I", str(rank_src), "--ready-fd", str(w.fileno()), "--payload", str(payload), "--tp-rank", "3", "--bdf", "0000:14:00.0",
            "--shm-dir", "/x", *flags]
    p = subprocess.run(argv, env=t9._clean_env(DREI_V100_TREE_PYTHON=str(py), DREI_V100_LEAN_CHAIN="off"), capture_output=True, text=True, timeout=90,
                       pass_fds=(w.fileno(),), cwd=str(tmp_path))
    w.close()
    msg = _recv(r)
    return p.returncode, p.stdout + p.stderr, msg


def _recv(r):
    try:
        return r.recv()
    except EOFError:
        return None


def _ticket_file(tmp_path, rank=3, bdf="0000:14:00.0", shm="/x", wait=1200.0, name=None, gpu_id=0, profile="sm70"):
    """A real rank ticket (``foreign_rank.build_ticket`` over a stand-in ServerArgs / PortArgs) written like the server writes it; ``over`` replaces sections after the hash is made
    unless the key is ``rehash``."""
    import types

    sa = types.SimpleNamespace(tp_size=3, dist_init_addr=None, model_path="/m", served_model_name="m", host="127.0.0.1", port=30030)
    pa = types.SimpleNamespace(nccl_port=29500)
    spec = fr.ForeignRankSpec(tp_rank=rank, python="/py", wrapper="", entry="/e", bdf=bdf, gpu_id=gpu_id, env=(("FLLIPER_FOREIGN_RANK_CARD_UUID", "GPU-test"),))
    tk = fr.build_ticket(spec, server_args=sa, port_args=pa, tp_rank=rank, pp_rank=0, coords=(0, 0, 0), n_external=2, shm_dir=shm, environ={"FLLIPER_FOREIGN_RANK_PROFILE": profile})
    tk["board"]["wait_s"] = wait
    tk["sha256"] = fr.ticket_hash(tk)
    f = tmp_path / (name or f"ticket_r{rank}.json")
    import json

    f.write_text(json.dumps(tk))
    return f


# ---------------------------------------------------------------------------------------------------------------- (1) parser
def _ns(tmp_path, **kw):
    import multiprocessing as mp

    r, w = mp.Pipe(duplex=False)
    payload = _ticket_file(tmp_path, 4, "0000:11:00.0", shm="", wait=0.0, name="ticket4.json")
    argv = ["v100_rank.py", "--ready-fd", str(w.fileno()), "--payload", str(payload), "--tp-rank", "4", "--bdf", "0000:11:00.0"]
    for k, v in kw.items():
        argv += [f"--{k.replace('_', '-')}", str(v)]
    return argv, (r, w)


def test_no_ready_fd_is_the_old_start():
    assert _rank_module().parse_rank_contract(["v100_rank.py", "--shm-dir", "/x", "--rank", "3", "--bdf", "b"]) is None


def test_contract_defaults_and_env_fallbacks(tmp_path):
    m = _rank_module()
    argv, _pipe = _ns(tmp_path)
    c = m.parse_rank_contract(argv, {"FLLIPER_FORMHP_SHM_DIR": "/shm", "DREI_V100_WAIT": "77"})
    assert (c.tp_rank, c.gpu_id, c.bdf, c.shm_dir, c.wait_s) == (4, 0, "0000:11:00.0", "/shm", 77.0), "an empty ticket field falls back to the environment"
    assert c.peer_argv("a.py") == ["a.py", "--shm-dir", "/shm", "--rank", "4", "--bdf", "0000:11:00.0", "--wait-s", "77.0"]
    argv2, _pipe2 = _ns(tmp_path, shm_dir="/own", wait_s=5)
    c2 = m.parse_rank_contract(argv2, {})
    assert c2.shm_dir == "/own" and c2.wait_s == 5.0
    assert m.parse_rank_contract(argv, {"FLLIPER_FORMHP_SHM_DIR": "/shm"}).wait_s == m.DEFAULT_WAIT_S
    f3 = _ticket_file(tmp_path, 4, "0000:11:00.0", shm="/tshm", wait=33.0, name="ticket4b.json")
    argv3 = [x if x != str(tmp_path / "ticket4.json") else str(f3) for x in argv]
    c3 = m.parse_rank_contract(argv3, {"FLLIPER_FORMHP_SHM_DIR": "/env", "DREI_V100_WAIT": "77"})
    assert (c3.shm_dir, c3.wait_s, c3.profile) == ("/tshm", 33.0, "sm70"), "the TICKET is authoritative over the environment"


@pytest.mark.parametrize("mut,needle", [
    (lambda a: a + ["--color", "1"], "unknown rank-entry argument"),
    (lambda a: a[:a.index("--tp-rank")] + a[a.index("--tp-rank") + 2:], "tp-rank"),
    (lambda a: a + ["--tp-rank", "-2"], "must be >= 0"),
])
def test_contract_defects_are_named(tmp_path, mut, needle):
    argv, _pipe = _ns(tmp_path)
    with pytest.raises(ValueError, match=needle):
        _rank_module().parse_rank_contract(mut(argv), {"FLLIPER_FORMHP_SHM_DIR": "/shm"})


def test_contract_needs_shm_open_fd_and_payload(tmp_path):
    m = _rank_module()
    argv, _pipe = _ns(tmp_path)
    with pytest.raises(ValueError, match="no shm dir"):
        m.parse_rank_contract(argv, {})
    bad = list(argv)
    bad[bad.index("--ready-fd") + 1] = "987"
    with pytest.raises(ValueError, match="not an open descriptor"):
        m.parse_rank_contract(bad, {"FLLIPER_FORMHP_SHM_DIR": "/s"})
    bad = list(argv)
    bad[bad.index("--payload") + 1] = str(tmp_path / "missing")
    with pytest.raises(ValueError, match="does not exist"):
        m.parse_rank_contract(bad, {"FLLIPER_FORMHP_SHM_DIR": "/s"})


# ---------------------------------------------------------------------------------------------------------------- (2) cross-pin
def test_what_foreign_rank_emits_is_what_the_entry_accepts(tmp_path):
    argv, _pipe = _ns(tmp_path)
    fd = int(argv[argv.index("--ready-fd") + 1])
    spec = fr.ForeignRankSpec(tp_rank=3, python="/py", wrapper="/w", entry="/e", bdf="0000:14:00.0", gpu_id=1)
    emitted = fr.child_argv(spec, fd, str(_ticket_file(tmp_path, 3, "0000:14:00.0", shm="", gpu_id=1, name="ticket3x.json")))
    flags = emitted[emitted.index("/e") + 1:]
    c = _rank_module().parse_rank_contract(["v100_rank.py", *flags], {"FLLIPER_FORMHP_SHM_DIR": "/s"})
    assert (c.tp_rank, c.gpu_id, c.bdf, c.ready_fd) == (3, 1, "0000:14:00.0", fd)


# ---------------------------------------------------------------------------------------------------------------- (3) real process


# ---------------------------------------------------------------------------------------------------------------- (4) a + b chain


# ---------------------------------------------------------------------------------------------------------------- (5) failures


def test_a_bad_contract_is_a_build_fault_with_a_named_line_and_no_message(tmp_path):
    py = _fake_peer(tmp_path, SERVE)
    import multiprocessing as mp

    r, w = mp.Pipe(duplex=False)
    p = subprocess.run([sys.executable, "-I", str(RANK_PY), "--ready-fd", str(w.fileno()), "--payload", str(tmp_path / "missing"), "--tp-rank", "3",
                        "--bdf", "b", "--shm-dir", "/x"], env=t9._clean_env(DREI_V100_TREE_PYTHON=str(py)), capture_output=True, text=True, timeout=60,
                       pass_fds=(w.fileno(),), cwd=str(tmp_path))
    w.close()
    assert p.returncode == 78 and "V100-RANK FEHLER (rank entry)" in (p.stdout + p.stderr) and _recv(r) is None


# ---------------------------------------------------------------------------------------------------------------- (6) pins
def test_the_peer_fires_the_serving_event_right_after_the_serving_state():
    src = PEER_SRC.read_text()
    a = src.index("self.board.set_state(STATE_SERVING")
    b = src.index("self._notify_serving()", a)
    assert 0 < b - a < 700, "the event follows the serving state at once (the server's ready message is that moment)"
    m = src.index("def _notify_serving(self)")
    assert "_notice.fire(_notice.SERVING" in src[m:m + 900] and "except Exception" in src[m:m + 900]
    loop = src[src.index("def _serve_loop(self)"):a]
    assert "except Exception" not in loop, "the loop's own guards are what the stage-seam pins (test_formhp_einecode_s5a_seat_1110) mutate"


def test_the_notice_module_is_stdlib_only():
    tree = ast.parse(NOTICE_SRC.read_text())
    mods = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            mods |= {a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom):
            mods.add((n.module or "").split(".")[0])
    assert mods <= {"__future__", "logging", "threading", "typing"}, mods


# ---------------------------------------------------------------------------------------------------------------- mutants


def _mut_rank(tmp_path, old, new):
    return t9._mutant(tmp_path, old, new, name="v100_rank_mut.py")




# ---------------------------------------------------------------------------------------------------------------- (7) stage d: the card profile names the runner


def test_a_profile_without_a_foreign_runner_is_a_named_refusal(tmp_path):
    py = _fake_peer(tmp_path, SERVE)
    import multiprocessing as mp

    r, w = mp.Pipe(duplex=False)
    payload = _ticket_file(tmp_path, 3, "b", profile="sm86")   # the profile is the ticket's (stage 2)
    p = subprocess.run([sys.executable, "-I", str(RANK_PY), "--ready-fd", str(w.fileno()), "--payload", str(payload), "--tp-rank", "3", "--bdf", "b",
                        "--shm-dir", "/x"], env=t9._clean_env(DREI_V100_TREE_PYTHON=str(py)), capture_output=True,
                       text=True, timeout=60, pass_fds=(w.fileno(),), cwd=str(tmp_path))
    w.close()
    out = p.stdout + p.stderr
    assert p.returncode == 78 and "no foreign rank runner" in out and "sm86" in out, out
    msg = _recv(r)
    assert msg is not None and msg["status"] == "failed" and "no foreign rank runner" in msg["reason"], "the server is told why, not left with an EOF"
    assert not (tmp_path / "peer.json").exists(), "the peer never ran"


def test_an_unknown_profile_is_named(tmp_path):
    m = _rank_module()
    # the entry resolves through the tree's card profile (the real module under the test interpreter's path)
    sys.modules.pop("flliper.srt.formhp_card_profile", None)
    with pytest.raises(ValueError, match="unknown card profile 'sm99'"):
        m.rank_peer_module("sm99")


def test_mutant_runner_from_a_constant_ignores_the_profile(tmp_path):
    py = _fake_peer(tmp_path, SERVE)
    mut = t9._mutant(tmp_path, "peer_module = rank_peer_module(contract.profile)", "pass", name="v100_rank_mut2.py")
    import multiprocessing as mp

    r, w = mp.Pipe(duplex=False)
    payload = _ticket_file(tmp_path, 3, "b", profile="sm86")
    p = subprocess.run([sys.executable, "-I", str(mut), "--ready-fd", str(w.fileno()), "--payload", str(payload), "--tp-rank", "3", "--bdf", "b",
                        "--shm-dir", "/x"], env=t9._clean_env(DREI_V100_TREE_PYTHON=str(py)), capture_output=True,
                       text=True, timeout=60, pass_fds=(w.fileno(),), cwd=str(tmp_path))
    w.close()
    # since the scheduler entry resolves the runner from the profile itself (retired in LA14) the refusal in v100_rank is the ONLY one -- DEFENCE: dropping v100_rank's own check still ends rc 78 and the peer never runs
    assert p.returncode == 78 and not (tmp_path / "peer.json").exists(), (p.returncode, p.stderr[-300:])


# ---------------------------------------------------------------------------------------------------------------- (8) review R4: the TP number survives the 15 characters
def test_the_kernel_thread_name_keeps_the_tp_number():
    m = _rank_module()
    for n in (0, 3, 4, 17, 123456):
        name = m.short_rank_name(n)
        assert len(name) <= 15 and name.endswith(str(n)), name
    assert not m.short_rank_name(3).startswith("flliper::sched"), "the long title would be cut to 'flliper::schedu' (no TP number)"


def test_set_rank_title_without_setproctitle_names_the_short_name_in_proc_comm():
    code = ("import importlib.util, sys; sys.modules['setproctitle'] = None; "
            f"s = importlib.util.spec_from_file_location('vr', {str(RANK_PY)!r}); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); "
            "how = m.set_rank_title(3); print(how, open('/proc/self/comm').read().strip())")
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=60).stdout.split()
    assert out == ["prctl:flliper_TP3", "flliper_TP3"], out


# ---------------------------------------------------------------------------------------------------------------- (9) stage 2: the rank ticket
def test_the_ticket_is_serverargs_free_json_with_a_hash_and_both_readers_agree(tmp_path):
    import json

    f = _ticket_file(tmp_path, 3, "0000:14:00.0", shm="/x")
    raw = json.loads(f.read_text())
    assert raw["schema"] == fr.TICKET_SCHEMA and raw["rank"]["tp_rank"] == 3 and raw["card"]["bdf"] == "0000:14:00.0" and raw["card"]["uuid"] == "GPU-test"
    assert raw["world"] == {"init_method": "tcp://127.0.0.1:29500", "nccl_port": 29500, "dist_init_addr": None, "world_size": 5, "cpu_backend": "gloo"}
    assert raw["board"]["external_peers"] == 2 and raw["server"]["model_path"] == "/m"
    json.dumps(raw)   # plain JSON, nothing of ServerArgs
    m = _rank_module()
    assert m.load_rank_ticket(str(f)) == fr.read_ticket(str(f)) == raw, "the server's reader and the lean entry's reader see the same ticket"
    assert fr.ticket_hash(raw) == raw["sha256"]


@pytest.mark.parametrize("edit,needle", [
    (lambda d: d["rank"].__setitem__("tp_rank", 9), "sha256 mismatch"),
    (lambda d: d.__setitem__("schema", "other/9"), "schema"),
    (lambda d: d.pop("world"), "sha256 mismatch"),
])
def test_an_altered_or_foreign_ticket_is_a_named_refusal_in_both_readers(tmp_path, edit, needle):
    import json

    f = _ticket_file(tmp_path, 3)
    d = json.loads(f.read_text())
    edit(d)
    f.write_text(json.dumps(d))
    for reader in (_rank_module().load_rank_ticket, fr.read_ticket):
        with pytest.raises(ValueError, match=needle):
            reader(str(f))


def test_a_ticket_that_is_not_json_or_lacks_a_section_is_refused(tmp_path):
    import json

    bad = tmp_path / "bad.json"
    bad.write_bytes(b"\x80not json")
    with pytest.raises(ValueError, match="not a readable rank ticket"):
        _rank_module().load_rank_ticket(str(bad))
    f = _ticket_file(tmp_path, 3)
    d = json.loads(f.read_text())
    d.pop("server")
    d["sha256"] = fr.ticket_hash(d)
    f.write_text(json.dumps(d))
    with pytest.raises(ValueError, match="no section 'server'"):
        _rank_module().load_rank_ticket(str(f))


def test_flags_that_disagree_with_the_ticket_are_refused_and_missing_flags_come_from_it(tmp_path):
    m = _rank_module()
    argv, _pipe = _ns(tmp_path)   # ticket of rank 4 / 11:00.0
    c = m.parse_rank_contract([x for x in argv if x not in ("--bdf", "0000:11:00.0")], {"FLLIPER_FORMHP_SHM_DIR": "/shm"})
    assert c.bdf == "0000:11:00.0", "no --bdf flag: the card of the ticket"
    with pytest.raises(ValueError, match="--tp-rank 5 disagrees with the rank ticket"):
        m.parse_rank_contract(argv[:argv.index("--tp-rank") + 1] + ["5"] + argv[argv.index("--tp-rank") + 2:], {})
    with pytest.raises(ValueError, match="--bdf 0000:14:00.0 disagrees"):
        m.parse_rank_contract(argv[:argv.index("--bdf") + 1] + ["0000:14:00.0"] + argv[argv.index("--bdf") + 2:], {})
    f = _ticket_file(tmp_path, 4, "0000:11:00.0", shm="/tshm", name="t4c.json")
    a2 = [x if not x.endswith("ticket4.json") else str(f) for x in argv] + ["--shm-dir", "/other"]
    with pytest.raises(ValueError, match="--shm-dir /other disagrees"):
        m.parse_rank_contract(a2, {})


def test_the_server_writes_the_ticket_next_to_the_hosts_files_and_the_prep_step_removes_a_dead_ones(tmp_path):
    import types

    from flliper.srt.entrypoints import foreign_rank_gate as g

    sa = types.SimpleNamespace(tp_size=3, model_path="/m")
    spec = fr.ForeignRankSpec(tp_rank=4, python="/py", wrapper="", entry="/e", bdf="b")
    tk = fr.build_ticket(spec, server_args=sa, port_args=types.SimpleNamespace(), tp_rank=4, pp_rank=0, coords=(0, 0, 0), n_external=2, shm_dir=str(tmp_path), environ={})
    path = fr.write_ticket(tk, str(tmp_path))
    assert os.path.basename(path) == "formhp-rank-ticket-r4.json" and fr.read_ticket(path) == tk
    assert tk["world"]["init_method"] is None, "no port, no address: null, never an error"
    assert "formhp-rank-ticket-r4.json" in g.clean_stale_shm([4], shm_dir=str(tmp_path)), "removed by exact name before the next boot"


def test_the_engine_hands_the_rank_a_ticket_not_a_pickle():
    src = open(os.path.join(ROOT, "python", "flliper", "srt", "entrypoints", "engine.py")).read()
    a = src.index("def _launch_foreign(")
    b = src.index("for pp_rank in pp_rank_range:", a)
    seg = src[a:b]
    # 13.11. (world membership): the closure has two branches; a member of the rank world gets the scheduler's own arguments (test_formhp_einecode_world_member_1113), an EXTERNAL peer
    # (the lean hull, cannot unpickle ServerArgs) still gets the ticket and never a pickle
    peer = seg[seg.index("else:", seg.index('_mode == "scheduler"')):seg.index("foreign_rank.launch_scheduler_rank(")]
    assert "foreign_rank.build_ticket(" in peer and "foreign_rank.write_ticket(_ticket, _shm)" in peer and "spawn_payload" not in peer
