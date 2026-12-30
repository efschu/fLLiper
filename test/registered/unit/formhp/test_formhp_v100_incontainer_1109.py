"""formhp-v100inct-1109: the V100 peers start, are watched and stop INSIDE the NF container (v100_init.sh + nvv_c.sh).


Real processes, no GPU: a fake nvv (execs its command; answers ``nvidia-smi`` from a file), fake peers (python, record argv / env /
the moment they get SIGTERM and whether the host was alive then), a fake drei_init (bash: marker file while alive). What is pinned:
  - order: peers before the host; teardown: host gone FIRST, then the peers (the PEER-TERM-HOLD order of 82dfdc4e1)
  - a dead peer stops the host (TERM, KILL after the deadline) and the container ends rc 1 (docker restarts the whole form)
  - the V100-empty check, stale shm files by exact name, the clean peer env, refusals with rc 0, the no-peers exec path
  - the scope of the process scans: only processes carrying this start's host token are ever waited for / killed
"""

import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
CDIR = ROOT / "python/flliper/srt/layers/moe/formhp_v100_container"
INIT_SH = CDIR / "v100_init.sh"
NVV_C = CDIR / "nvv_c.sh"

FAKE_PEER = textwrap.dedent(
    r'''
    import json, os, signal, sys, time
    a = sys.argv[1:]
    rank = a[a.index("--rank") + 1]
    d = os.environ["FAKE_DIR"]
    modes = dict(x.split(":", 1) for x in os.environ.get("FAKE_MODES", "").split(",") if x)
    mode = modes.get(rank, "serve")
    rec = os.path.join(d, f"peer-r{rank}.rec")
    def w(**kw):
        with open(rec, "a") as f:
            f.write(json.dumps(kw) + "\n")
    def _alive(name):   # a pid file of the fake host's children (same pid namespace as this peer)
        try:
            pid = int(open(os.path.join(d, name)).read())
        except (OSError, ValueError):
            return None   # no such child
        try:
            return open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()[0] not in ("Z", "X")
        except OSError:
            return False  # gone (reaped)
    w(ev="start", pid=os.getpid(), argv=a, env=dict(os.environ), t=time.time(), sid=os.getsid(0))
    def on_term(*_):
        w(ev="term", t=time.time(), host_alive=os.path.exists(os.path.join(d, "host_alive")),
          straggler_alive=_alive("straggler.pid"), foreign_alive=_alive("foreign.pid"), host_pid_alive=_alive("host.pid"))
        if mode != "ignore_term":
            sys.exit(15)
    signal.signal(signal.SIGTERM, on_term)
    if mode.startswith("exit_now"):
        sys.exit(2)
    t0 = time.time()
    while True:
        if mode.startswith("die_after=") and time.time() - t0 > float(mode.split("=")[1]):
            w(ev="die", t=time.time())
            sys.exit(3)
        if mode == "follow" and time.time() - t0 > 0.5 and not os.path.exists(os.path.join(d, "host_alive")):
            w(ev="follow_exit", t=time.time())
            sys.exit(0)
        time.sleep(0.05)
    '''
)

FAKE_INIT = textwrap.dedent(
    r'''
    #!/bin/bash
    D=$FAKE_DIR
    echo "pid=$$ args=$* token=${DREI_V100_HOST_TOKEN:-}" >> $D/init.log
    touch $D/host_alive
    case "${FAKE_INIT_MODE:-run}" in
      run) trap 'echo TERM >> $D/init.log; rm -f $D/host_alive; exit 143' TERM; while :; do sleep 0.05; done ;;
      exit*) sleep ${FAKE_INIT_DELAY:-1}; rm -f $D/host_alive; exit ${FAKE_INIT_RC:-0} ;;
      ignore_term) echo $$ > $D/host.pid; trap 'echo TERM-IGNORED >> $D/init.log' TERM; while :; do sleep 0.05; done ;;
      straggler) bash -c 'exec 3</dev/urandom; echo $$ > '"$D"'/straggler.pid; exec sleep 600' &
                 env -u DREI_V100_HOST_TOKEN bash -c 'exec 3</dev/urandom; echo $$ > '"$D"'/foreign.pid; exec sleep 600' &
                 sleep 0.5; rm -f $D/host_alive; exit 0 ;;
    esac
    '''
).lstrip()

FAKE_NVV = textwrap.dedent(
    r'''
    #!/bin/bash
    if [ "$1" = nvidia-smi ]; then cat "$FAKE_SMI_OUT"; exit ${FAKE_SMI_RC:-0}; fi
    exec "$@"
    '''
).lstrip()


def _setup(tmp_path, *, modes="3:serve,4:serve", init_mode="run", smi="00000000:11:00.0, 0, GPU-1a000002-0000-4000-8000-000000000002\n00000000:14:00.0, 0, GPU-fa000009-0000-4000-8000-000000000009\n", extra=None,
           peers="3@0000:14:00.0,4@0000:11:00.0"):
    d = tmp_path / "fake"
    d.mkdir(parents=True)
    (d / "peer.py").write_text(FAKE_PEER)
    for name, body in (("init.sh", FAKE_INIT), ("nvv", FAKE_NVV)):
        (d / name).write_text(body)
        (d / name).chmod(0o755)
    (d / "smi.txt").write_text(smi)
    shm = tmp_path / "shm"
    shm.mkdir()
    ev = tmp_path / "ev"
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "FAKE_DIR": str(d), "FAKE_INIT_MODE": init_mode, "FAKE_SMI_OUT": str(d / "smi.txt"),
        "LEAK_ME": "container-only",
        "DREI_V100_PEERS": peers,
        "DREI_V100_INIT": str(d / "init.sh"), "DREI_V100_NVV": str(d / "nvv"),
        "DREI_V100_PY": sys.executable, "DREI_V100_SCRIPT": str(d / "peer.py"), "DREI_V100_SCAN_PY": sys.executable,
        "DREI_V100_SHM_DIR": str(shm), "DREI_V100_LOG_DIR": str(ev / "v100-peer"), "FLLIPER_PDFLIP_EVIDENCE_DIR": str(ev),
        "DREI_V100_CUDA_CACHE": str(tmp_path / "cc"),
        "DREI_V100_PEER_ENV": f"FAKE_DIR={d} FAKE_MODES={modes}",
        "DREI_V100_ALIVE_S": "0.5", "DREI_V100_EMPTY_STEP_S": "0.2", "DREI_V100_EMPTY_WAIT_S": "1",
        "DREI_V100_PEER_EXIT_S": "1", "DREI_V100_PEER_KILL_S": "1", "DREI_V100_HOST_STOP_S": "2", "DREI_V100_HOST_GONE_S": "1",
        "DREI_V100_HOST_DEVS": "1:9",  # /dev/urandom stands in for a 595 device file
    }
    env.update(extra or {})
    return d, shm, ev, env


_NS = None


def _ns_prefix():
    """Run the wrapper in its OWN pid namespace (unshare --pid --mount-proc --kill-child): its process scans and KILLs can only ever reach
    the test's processes, whatever a mutant of the token scope does (09.11.: a mutant without the token check, run outside a namespace,
    KILLed rsyslogd of the test machine -- it held /dev/urandom, the device that stands in for a 595 node here), and every fake process
    dies with the namespace. Root: plain; otherwise a user namespace (-r). None = not available."""
    global _NS
    if _NS is None:
        _NS = []
        for pre in (["unshare", "--pid", "--fork", "--mount-proc", "--kill-child"], ["unshare", "-r", "--pid", "--fork", "--mount-proc", "--kill-child"]):
            try:
                if subprocess.run(pre + ["true"], capture_output=True, timeout=10).returncode == 0:
                    _NS = pre
                    break
            except (OSError, subprocess.SubprocessError):
                pass
    return _NS


def _need_ns():
    if not _ns_prefix():
        pytest.skip("no private pid namespace (unshare --pid --mount-proc): this test KILLs processes found by a /proc scan")


class _Run:
    def __init__(self, env):
        self.p = subprocess.Popen(_ns_prefix() + ["bash", str(INIT_SH), "serve", "--x"], env=env, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True)

    def wrapper_pid(self):
        """The wrapper's pid in THIS namespace (the child of unshare, or the Popen itself)."""
        if not _ns_prefix():
            return self.p.pid
        f = f"/proc/{self.p.pid}/task/{self.p.pid}/children"
        assert _wait_for(lambda: open(f).read().split() != [], 5), "unshare has no child"
        return int(open(f).read().split()[0])

    def term(self):
        os.kill(self.wrapper_pid(), signal.SIGTERM)

    def communicate(self, timeout):
        return self.p.communicate(timeout=timeout)

    @property
    def returncode(self):
        return self.p.returncode


def _start(env):
    return _Run(env)


def _recs(d, rank):
    import json

    p = d / f"peer-r{rank}.rec"
    return [json.loads(line) for line in p.read_text().splitlines()] if p.exists() else []


def _wait_for(pred, timeout=10.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if pred():
            return True
        time.sleep(0.05)
    return False


def _finish(p, timeout=30):
    try:
        out, _ = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        # a hanging wrapper (a red mutant) must not outlive the test: KILL to unshare -> --kill-child ends the namespace's init,
        # the kernel then kills every process of that pid namespace
        pp = getattr(p, "p", p)
        pp.kill()
        out, _ = pp.communicate(timeout=10)
        pytest.fail(f"wrapper still running after {timeout}s (killed):\n{out}")
    return p.returncode, out


def test_no_peers_execs_drei_init_unchanged(tmp_path):
    d, _shm, _ev, env = _setup(tmp_path, init_mode="exit", extra={"DREI_V100_PEERS": "", "FAKE_INIT_RC": "7", "FAKE_INIT_DELAY": "0"})
    p = _start(env)
    rc, out = _finish(p)
    assert rc == 7, out
    line = (d / "init.log").read_text()
    want = 1 if _ns_prefix() else p.p.pid
    assert f"pid={want} " in line, line   # exec: same pid as the wrapper, as the old --entrypoint drei_init.sh
    assert "args=serve --x" in line and line.rstrip().endswith("token=")   # no host token on the old path
    assert not (d / "peer-r3.rec").exists()


def test_docker_stop_host_first_then_peers_clean_env_stale_files(tmp_path):
    d, shm, ev, env = _setup(tmp_path, modes="3:follow,4:serve")
    for n in ("formhp-v100-handshake-r3.json", "formhp-v100-reply-r4.json", "formhp-swaps-715-abc", "formhp-detach-x.board", "keep.txt",
              "formhp-v100-handshake-r5.json"):
        (shm / n).write_text("old")
    p = _start(env)
    assert _wait_for(lambda: (d / "init.log").exists() and len(_recs(d, 3)) and len(_recs(d, 4))), p.stdout
    st3, st4 = _recs(d, 3)[0], _recs(d, 4)[0]
    # stale files of a dead boot: by exact name, foreign ranks / other files kept
    assert sorted(os.listdir(shm)) == ["formhp-v100-handshake-r5.json", "keep.txt"]
    # peers started BEFORE the host, with the start5karten argv, a clean env and their own session
    assert st3["t"] < (d / "init.log").stat().st_mtime
    # ONE card per rank (boot E4b 13.11.: rank 3 held a context on rank 4's card): each peer is started with CUDA_VISIBLE_DEVICES = the UUID of ITS card (found by BDF in the namespace)
    assert st3["env"]["CUDA_VISIBLE_DEVICES"] == "GPU-fa000009-0000-4000-8000-000000000009" and st4["env"]["CUDA_VISIBLE_DEVICES"] == "GPU-1a000002-0000-4000-8000-000000000002", (st3["env"].get("CUDA_VISIBLE_DEVICES"), st4["env"].get("CUDA_VISIBLE_DEVICES"))
    a = st4["argv"]
    assert a[a.index("--rank") + 1] == "4" and a[a.index("--bdf") + 1] == "0000:11:00.0" and a[a.index("--wait-s") + 1] == "1200"
    assert a[a.index("--shm-dir") + 1] == str(shm)
    assert "LEAK_ME" not in st4["env"] and "DREI_V100_HOST_TOKEN" not in st4["env"]
    assert st4["env"]["PYTHONDONTWRITEBYTECODE"] == "1" and st4["env"]["FAKE_DIR"] == str(d)
    assert st4["sid"] == st4["pid"]
    assert "token=v100init-" in (d / "init.log").read_text()
    time.sleep(0.5)
    p.term()   # docker stop -> tini -> this script
    rc, out = _finish(p)
    assert rc == 143, out
    assert "TERM" in (d / "init.log").read_text()
    # rank 3 followed the host by itself, rank 4 got TERM -- and only once the host was gone
    assert [r["ev"] for r in _recs(d, 3)] == ["start", "follow_exit"], _recs(d, 3)
    terms = [r for r in _recs(d, 4) if r["ev"] == "term"]
    assert len(terms) == 1 and terms[0]["host_alive"] is False, _recs(d, 4)
    assert "host gone" in out and "still up 1s after the host -> TERM" in out
    cur = (ev / "v100-peer/current.env").read_text()
    assert "STATE=ended\\ rc=143" in cur and "PEER_r4_STATE=stopped\\ rc=" in cur
    logs = sorted(x.name for x in (ev / "v100-peer").iterdir())
    assert any(x.startswith("peer-r3-") for x in logs) and any(x.startswith("init-") for x in logs)


def test_dead_peer_stops_host_and_ends_rc1(tmp_path):
    d, _shm, _ev, env = _setup(tmp_path, modes="3:serve,4:die_after=1.0")
    p = _start(env)
    rc, out = _finish(p)
    assert rc == 1, out
    assert "V100-PEER DEAD rank 4" in out and "TERM to drei_init" in out
    assert "TERM" in (d / "init.log").read_text()
    t3 = [r for r in _recs(d, 3) if r["ev"] == "term"]
    assert len(t3) == 1 and t3[0]["host_alive"] is False


def test_host_ignoring_term_is_killed_after_deadline(tmp_path):
    _need_ns()
    d, _shm, _ev, env = _setup(tmp_path, modes="3:serve,4:die_after=0.8", init_mode="ignore_term")
    t0 = time.time()
    p = _start(env)
    rc, out = _finish(p)
    assert rc == 1, out
    assert "TERM-IGNORED" in (d / "init.log").read_text()
    assert "host still up 2s after TERM -> KILL" in out
    assert time.time() - t0 < 20


def test_docker_stop_host_ignoring_term_killed_before_the_peers(tmp_path):
    """review-v100inct-1109: the starters stop with `docker stop -t 30` and the host never ended within 30 s (09.11.: three stops of
    31-32 s). Without an own deadline on the docker-stop path docker's SIGKILL took host and peers at once. Now the host gets
    DREI_V100_TERM_HOST_S, then KILL; the peers are TERMed only once the host process is gone."""
    _need_ns()
    d, _shm, _ev, env = _setup(tmp_path, init_mode="ignore_term", extra={"DREI_V100_TERM_HOST_S": "1.5"})
    p = _start(env)
    assert _wait_for(lambda: (d / "host.pid").exists() and len(_recs(d, 3)) and len(_recs(d, 4))), "not started"
    time.sleep(0.3)
    t0 = time.time()
    p.term()
    rc, out = _finish(p)
    assert time.time() - t0 < 15, out
    assert rc == 137, out   # drei_init KILLed: its rc, docker never restarts a stopped container
    assert "TERM-IGNORED" in (d / "init.log").read_text()
    assert "KILL to every host process after 1.5s" in out and "host still up 1.5s after TERM -> KILL" in out, out
    for rank in (3, 4):
        terms = [r for r in _recs(d, rank) if r["ev"] == "term"]
        assert len(terms) == 1 and terms[0]["host_pid_alive"] is False, _recs(d, rank)


def test_v100_not_empty_retries_without_starting_anything(tmp_path):
    d, _shm, _ev, env = _setup(tmp_path, smi="00000000:11:00.0, 0, GPU-1a000002-0000-4000-8000-000000000002\n00000000:14:00.0, 7600, GPU-fa000009-0000-4000-8000-000000000009\n")
    rc, out = _finish(_start(env))
    assert rc == 1 and "V100 still 7600 MiB used by others" in out, out
    assert not (d / "init.log").exists() and not (d / "peer-r3.rec").exists()


def test_nvidia_smi_failure_and_bad_spec_refuse_rc0(tmp_path):
    d, _shm, _ev, env = _setup(tmp_path, extra={"FAKE_SMI_RC": "17"})
    rc, out = _finish(_start(env))
    assert rc == 0 and "REFUSED: nvv_c nvidia-smi failed" in out, out
    assert not (d / "init.log").exists()
    d2, _s, _e, env2 = _setup(tmp_path / "b", peers="3@bogus")
    rc, out = _finish(_start(env2))
    assert rc == 0 and "REFUSED: DREI_V100_PEERS entry '3@bogus'" in out, out
    d3, _s, _e, env3 = _setup(tmp_path / "c", peers="3@0000:14:00.0,3@0000:11:00.0")
    rc, out = _finish(_start(env3))
    assert rc == 0 and "names rank 3 twice" in out, out


def test_peer_dead_at_start_host_not_started(tmp_path):
    d, _shm, _ev, env = _setup(tmp_path, modes="3:serve,4:exit_now")
    rc, out = _finish(_start(env))
    assert rc == 1 and "PEERS DEAD right after start rank 4" in out, out
    assert not (d / "init.log").exists()
    assert any(r["ev"] == "term" for r in _recs(d, 3))   # the survivor is not left behind


def test_host_straggler_holding_a_device_is_killed_before_the_peers(tmp_path):
    _need_ns()
    d, _shm, _ev, env = _setup(tmp_path, init_mode="straggler")
    rc, out = _finish(_start(env))
    assert rc == 0, out
    assert "HOST STRAGGLER" in out, out
    terms = [r for r in _recs(d, 4) if r["ev"] == "term"]
    assert len(terms) == 1, _recs(d, 4)
    # the token-carrying straggler was dead when the peer got TERM; a holder WITHOUT the host token (docker exec tool) is never touched
    assert terms[0]["straggler_alive"] is False and terms[0]["foreign_alive"] is True, terms


def test_nvv_c_static_checks_and_syntax():
    for f in (INIT_SH, NVV_C):
        assert os.access(f, os.X_OK), f
        r = subprocess.run(["bash", "-n", str(f)], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
    r = subprocess.run(["bash", str(NVV_C)], capture_output=True, text=True)
    assert r.returncode == 2 and "usage" in r.stderr
    src = NVV_C.read_text()
    # same bind set as host:/usr/local/bin/nvv, plus the private /dev/char of the probe finding 09.11.
    for frag in ("unshare -m --propagation private", "mount --bind /dev/nvidia_vctl /dev/nvidiactl", "mount --bind /dev/null $f",
                 "mount --bind /dev/nvidia_v-uvm /dev/nvidia-uvm", "mount --bind /dev/nvidia_v-caps /dev/nvidia-caps",
                 "mount --bind /proc/driver/nvidia_v /proc/driver/nvidia", "mount -t tmpfs -o mode=0755,size=64k nvv_c_char /dev/char"):
        assert frag in src, frag


def test_stop_before_host_started_ends_without_starting_it(tmp_path):
    d, _shm, _ev, env = _setup(tmp_path, smi="00000000:11:00.0, 0, GPU-1a000002-0000-4000-8000-000000000002\n00000000:14:00.0, 7600, GPU-fa000009-0000-4000-8000-000000000009\n", extra={"DREI_V100_EMPTY_WAIT_S": "30"})
    p = _start(env)
    time.sleep(1.0)   # inside the V100-empty wait
    p.term()
    rc, out = _finish(p)
    assert rc == 143 and "stop signal before the host started" in out, out
    assert not (d / "init.log").exists()
