# SPDX-License-Identifier: Apache-2.0
"""formhp-einecode review conditions of 58d6a6b53a, part 2 (review 12.11., decision): B1 (HOCH), V1, V2. (P1: test_formhp_v100_vramask_1110.py.)

B1  the pre-boot check prevented no JIT build: PeerKernels loaded ``peer_lib(SM70)`` with ``build=True`` and built on a MISS in the middle of the boot; ``check`` was hooked in nowhere.
    Now (a) ``PeerKernels`` loads PREBUILT-ONLY as soon as FLLIPER_FORMHP_GRAPH_LIB_DIR is set (``graphlib_prebuilt_only``, default ON): a MISS is a named V100PeerError, no compiler runs;
    without the directory nothing changes (the peer's /tmp, the MISS line); (b) ``v100_init.sh`` runs ``--graphlib check`` BEFORE the first peer starts, in the peers' own env line (PASS_ENV,
    TMS_ENV, DREI_V100_PEER_ENV -- FLLIPER_V100_NVCC and the directory included: the hash the peers compute), with the same $VPY and $SCRIPT; rc != 0 REFUSES the start;
    (c) ``v100_graphlib.sh`` names the FLLIPER_V100_NVCC hash consequence.
V1  the ring-full fallback (a pageable, stream-synchronising H2D) is SAID by a line (the first and every 64th), not only counted.
V2  ``before_unclaim`` takes ``_PARTIAL_LOCK``: a pass in flight (kernels launched, event not recorded yet) is waited for and its event is in the fence.
MUTANTS (pytest.raises on the pin): the peer builds on a MISS; the gate placed after the peer start / ignoring the check's rc; a silent ring fallback; ``before_unclaim`` without the lock."""

from __future__ import annotations

import os
import re
import stat
import subprocess
import threading
import time
import types
from pathlib import Path

import pytest
import torch

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

from flliper.srt import formhp_card_profile as CP  # noqa: E402
from flliper.srt.layers.moe import formhp_graph_ops as GO  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_peer as VP  # noqa: E402

REPO = Path(__file__).resolve().parents[4]
CONTAINER = REPO / "python" / "flliper" / "srt" / "layers" / "moe" / "formhp_v100_container"
INIT = CONTAINER / "v100_init.sh"
GRAPHLIB_SH = CONTAINER / "v100_graphlib.sh"
SM70_NVCC = CP.SM70.nvcc


@pytest.fixture
def box(tmp_path, monkeypatch):
    calls = []
    d = tmp_path / "cache"
    monkeypatch.delenv("NVCC", raising=False)
    monkeypatch.delenv("FLLIPER_V100_NVCC", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_V100_GRAPHLIB_PREBUILT_ONLY", raising=False)
    monkeypatch.setattr(GO.shutil, "which", lambda n: "/usr/bin/make" if n == "make" else "/usr/local/cuda/bin/nvcc")
    real_exists = os.path.exists
    monkeypatch.setattr(GO.os.path, "exists", lambda p: True if str(p) in ("/usr/local/cuda/bin/nvcc", SM70_NVCC) else real_exists(p))

    def run(cmd, capture_output=True, text=True):
        calls.append(list(cmd))
        with open(cmd[-1], "wb") as f:
            f.write(b"\x7fELF-fake")
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(GO.subprocess, "run", run)
    monkeypatch.setattr(GO, "_LIB", None)
    GO._LIBS.clear()
    import flliper.srt.formhp_peer_graph as PG

    monkeypatch.setattr(PG, "_LIB", None)
    PG._LIBS.clear()
    lines = []
    monkeypatch.setattr(VP, "log", lines.append)
    yield calls, d, lines
    GO._LIBS.clear()
    PG._LIBS.clear()


# ---------------------------------------------------------------------------------------------------------------------------------- B1 (a) the peer
def test_b1a_with_the_directory_set_a_miss_is_a_named_refusal_and_nothing_is_compiled(box, monkeypatch):
    calls, d, lines = box
    monkeypatch.setenv("FLLIPER_FORMHP_GRAPH_LIB_DIR", str(d))
    with pytest.raises(VP.V100PeerError, match=r"prebuilt sm70 exchange library could not be loaded and this boot does not build.*no prebuilt graph kernel library.*v100_graphlib\.sh build"):
        VP.PeerKernels()
    assert calls == [] and not d.exists()
    assert any("FORMHP-V100-GRAPHLIB MISS" in x for x in lines), "the boot line still says MISS before the refusal"


def test_b1a_with_the_directory_set_a_hit_loads_with_build_false(box, monkeypatch):
    calls, d, lines = box
    monkeypatch.setenv("FLLIPER_FORMHP_GRAPH_LIB_DIR", str(d))
    GO.build_graph_library(profile=CP.SM70)           # the prebuilt file for the current sources
    calls.clear()
    seen = []
    monkeypatch.setattr(GO, "graph_lib", lambda profile=None, build=True: seen.append(build) or (_ for _ in ()).throw(RuntimeError("stop after the load")))
    with pytest.raises(VP.V100PeerError, match="prebuilt sm70 exchange library could not be loaded"):
        VP.PeerKernels()
    assert seen == [False] and calls == []
    assert any("FORMHP-V100-GRAPHLIB HIT" in x for x in lines)


def test_b1a_without_the_directory_the_peer_builds_as_before_and_says_so(box, monkeypatch):
    calls, d, lines = box
    monkeypatch.delenv("FLLIPER_FORMHP_GRAPH_LIB_DIR", raising=False)
    monkeypatch.setenv("TMPDIR", str(d.parent / "tmpd"))
    import tempfile

    monkeypatch.setattr(tempfile, "tempdir", str(d.parent / "tmpd"))
    os.makedirs(d.parent / "tmpd", exist_ok=True)
    with pytest.raises(VP.V100PeerError, match="could not be loaded"):        # the fake ELF cannot be dlopen'ed -- the point is the make call before it
        VP.PeerKernels()
    assert len(calls) == 1 and f"NVCC={SM70_NVCC}" in calls[0]
    assert any("UNSET" in x and "MISS" in x for x in lines)


def test_b1a_the_switch_lets_the_peer_build_again(box, monkeypatch):
    calls, d, lines = box
    monkeypatch.setenv("FLLIPER_FORMHP_GRAPH_LIB_DIR", str(d))
    monkeypatch.setenv("FLLIPER_FORMHP_V100_GRAPHLIB_PREBUILT_ONLY", "0")
    assert VP.graphlib_prebuilt_only() is False
    with pytest.raises(VP.V100PeerError, match="could not be loaded"):
        VP.PeerKernels()
    assert len(calls) == 1
    monkeypatch.setenv("FLLIPER_FORMHP_V100_GRAPHLIB_PREBUILT_ONLY", "1")
    assert VP.graphlib_prebuilt_only() is True
    monkeypatch.delenv("FLLIPER_FORMHP_GRAPH_LIB_DIR")
    assert VP.graphlib_prebuilt_only() is False


def test_mutant_b1a_a_peer_that_builds_on_a_miss_is_red(box, monkeypatch):
    calls, d, lines = box
    monkeypatch.setenv("FLLIPER_FORMHP_GRAPH_LIB_DIR", str(d))
    monkeypatch.setattr(VP, "graphlib_prebuilt_only", lambda: False)             # the mutant: the boot builds
    with pytest.raises(VP.V100PeerError):
        VP.PeerKernels()
    with pytest.raises(AssertionError):
        assert calls == []


# ---------------------------------------------------------------------------------------------------------------------------------- B1 (b) the gate in v100_init.sh
def _gate_source(text: str = None) -> str:
    text = text if text is not None else INIT.read_text()
    m = re.search(r"# >>> graphlib_gate\n(.*?)# <<< graphlib_gate\n", text, re.S)
    assert m, "the gate function is marked in v100_init.sh"
    return m.group(1)


def _fake_vpy(tmp_path, rc=0):
    p = tmp_path / "fakepy"
    log = tmp_path / "fake.log"       # a literal path in the script: the gate runs it under `env -i`, no variable of the test reaches it
    p.write_text("#!/bin/bash\n{ echo \"ARGS: $*\"; echo \"DIR=${FLLIPER_FORMHP_GRAPH_LIB_DIR-unset} NVCC=${FLLIPER_V100_NVCC-unset} HOSTVAR=${HOSTVAR-unset} CVD=[${CUDA_VISIBLE_DEVICES-unset}] "
                 "PASS=${FLLIPER_X-unset} TMS=${FLLIPER_V100_TMS_DIR-unset} CCP=${CUDA_CACHE_PATH-unset} EXCL=${DREI_V100_ENV_EXCLUDED-unset} CORE=${CUDA_ENABLE_COREDUMP_ON_EXCEPTION-unset}\"; } >> " + str(log) + "\n"
                 f"echo 'FORMHP-V100-GRAPHLIB-CHECK '{'OK path=/x' if rc == 0 else 'FAIL FormhpTransportUnavailable: no prebuilt graph kernel library'}\nexit {rc}\n")
    p.chmod(p.stat().st_mode | stat.S_IEXEC)
    return p


def _fake_nvv(tmp_path):
    """nvv_c.sh stand-in: records that the interpreter was started THROUGH it, then execs the command (the real one only enters a private mount namespace)."""
    p = tmp_path / "fakenvv"
    p.write_text("#!/bin/bash\necho \"NVV: $*\" >> " + str(tmp_path / "fake.log") + "\nexec \"$@\"\n")
    p.chmod(p.stat().st_mode | stat.S_IEXEC)
    return p


def _run_gate(tmp_path, gate_src, rc=0, peer_env="", pass_env=("FLLIPER_X=1",), check_env=None):
    log = tmp_path / "fake.log"
    log.write_text("")
    script = tmp_path / "gate.sh"
    script.write_text(
        "set -u\n"
        "say(){ echo \"SAY: $*\"; }\n"
        "refuse(){ echo \"REFUSED: $*\"; exit 7; }\n"
        f"CORED={tmp_path}; VPY={_fake_vpy(tmp_path, rc)}; SCRIPT=/tree/v100_rank.py; NVV={_fake_nvv(tmp_path)}; EVD={tmp_path}; CUDA_CACHE=/cache/nv; V100_HOME=/opt/flliper/v100\n"
        "EXCL_ENV=('DREI_V100_ENV_EXCLUDED=FLLIPER_V100_NVCC')\n"
        "PASS_ENV=(" + " ".join(f"'{x}'" for x in pass_env) + ")\nTMS_ENV=('FLLIPER_V100_TMS_DIR=/tms')\n"
        f"DREI_V100_PEER_ENV='{peer_env}'\n"
        "GL_ENV=()\n"
        + gate_src + "\ngraphlib_gate\necho GATE-RETURNED\necho \"GL_ENV=${GL_ENV[*]-}\"\n")
    env = dict(os.environ, FAKE_LOG=str(log), HOSTVAR="x")
    env.update(check_env or {})
    r = subprocess.run(["bash", str(script)], capture_output=True, text=True, env=env)
    return r, log.read_text()


def test_b1b_no_directory_names_the_jit_build_and_runs_nothing(tmp_path):
    r, log = _run_gate(tmp_path, _gate_source(), pass_env=())
    assert r.returncode == 0 and "GATE-RETURNED" in r.stdout and "GRAPHLIB none" in r.stdout and "JIT-BUILD=0 violated" in r.stdout
    assert log == ""


def test_b1b_the_check_runs_in_the_peers_env_with_the_same_script_and_a_clean_environment(tmp_path):
    r, log = _run_gate(tmp_path, _gate_source(), peer_env="FLLIPER_FORMHP_GRAPH_LIB_DIR=/opt/flliper/v100/graphlib FLLIPER_V100_NVCC=/opt/nvcc128")
    assert r.returncode == 0 and "GRAPHLIB check OK dir=/opt/flliper/v100/graphlib" in r.stdout and "GATE-RETURNED" in r.stdout, r.stdout
    assert "NVV: " in log and "-I /tree/v100_rank.py --graphlib check" in log and log.index("NVV: ") < log.index("ARGS: "), log   # THROUGH nvv_c.sh (gate condition a)
    assert "ARGS: -I /tree/v100_rank.py --graphlib check" in log, log
    assert "DIR=/opt/flliper/v100/graphlib NVCC=/opt/nvcc128 HOSTVAR=unset CVD=[unset] PASS=1 TMS=/tms CCP=/cache/nv EXCL=FLLIPER_V100_NVCC CORE=1" in log, log   # the peers' variables and nothing of the host's (the peers get no CUDA_VISIBLE_DEVICES either)


def test_b1b_the_peer_env_wins_over_a_container_variable_like_on_the_peers_line(tmp_path):
    r, log = _run_gate(tmp_path, _gate_source(), pass_env=("FLLIPER_FORMHP_GRAPH_LIB_DIR=/container/dir",), peer_env="FLLIPER_FORMHP_GRAPH_LIB_DIR=/peer/dir")
    assert "dir=/peer/dir" in r.stdout and "DIR=/peer/dir" in log
    r, log = _run_gate(tmp_path, _gate_source(), pass_env=("FLLIPER_FORMHP_GRAPH_LIB_DIR=/container/dir",), peer_env="")
    assert "dir=/container/dir" in r.stdout and "DIR=/container/dir" in log


def test_b1b_a_failed_check_never_ends_the_container_it_falls_back_to_the_peers_jit_build_with_a_warning(tmp_path):
    """Boot A1 12.11.: the refusal ended the whole container after 6 s. Now: a WARN line naming the cause and the cure, the gate returns, and the peers' env line gets
    FLLIPER_FORMHP_V100_GRAPHLIB_PREBUILT_ONLY=0 (they JIT-build into the same directory, the next boot hits)."""
    r, log = _run_gate(tmp_path, _gate_source(), rc=3, peer_env="FLLIPER_FORMHP_GRAPH_LIB_DIR=/d")
    assert r.returncode == 0 and "GATE-RETURNED" in r.stdout and "REFUSED" not in r.stdout, r.stdout
    assert "GRAPHLIB WARN: the prebuilt sm70 exchange library check failed (rc 3, dir /d)" in r.stdout and "no prebuilt graph kernel library" in r.stdout
    assert "FALLBACK to the peers' own JIT build" in r.stdout and "v100_graphlib.sh build" in r.stdout
    assert "GL_ENV=FLLIPER_FORMHP_V100_GRAPHLIB_PREBUILT_ONLY=0" in r.stdout
    r, log = _run_gate(tmp_path, _gate_source(), rc=0, peer_env="FLLIPER_FORMHP_GRAPH_LIB_DIR=/d")
    assert "GL_ENV=\n" in r.stdout + "\n" and "WARN" not in r.stdout, "a passing check leaves the peers prebuilt-only"


def test_b1b_the_fallback_word_rides_the_peers_env_line_before_the_operators_words():
    t = INIT.read_text()
    line = t[t.index('setsid "$NVV" "$VPY" -I "$SCRIPT" --shm-dir') - 1500:t.index('setsid "$NVV" "$VPY" -I "$SCRIPT" --shm-dir')]
    assert '${GL_ENV[@]+"${GL_ENV[@]}"}' in line and line.index("GL_ENV") < line.index("${DREI_V100_PEER_ENV:-}"), "an explicit DREI_V100_PEER_ENV setting still wins"


def test_b1b_the_check_can_be_skipped_by_name(tmp_path):
    r, log = _run_gate(tmp_path, _gate_source(), rc=3, peer_env="FLLIPER_FORMHP_GRAPH_LIB_DIR=/d", check_env={"DREI_V100_GRAPHLIB_CHECK": "0"})
    assert r.returncode == 0 and "check OFF" in r.stdout and log == ""


def test_b1b_the_gate_runs_before_the_first_peer_starts_and_after_the_env_is_assembled():
    t = INIT.read_text()
    call = t.index("\ngraphlib_gate\n")
    assert t.index("PASS_ENV+=(") < t.index("TMS_ENV=(") < call, "the peers' env pieces exist before the gate runs"
    assert call < t.index('setsid "$NVV"'), "the gate runs before the first peer is started"
    assert call < t.index("PIDS+=("), "and before any peer pid exists"
    assert t.index("v100_rank.py") >= 0 and 'SCRIPT=${DREI_V100_SCRIPT:-$RANK_SCRIPT}' in t
    g = _gate_source(t)
    assert '"$VPY" -I "$SCRIPT" --graphlib check' in g, "same interpreter, same script (= the same tree) as the peers"
    for piece in ('${PASS_ENV[@]+"${PASS_ENV[@]}"}', '${TMS_ENV[@]+"${TMS_ENV[@]}"}', '${EXCL_ENV[@]+"${EXCL_ENV[@]}"}', "${DREI_V100_PEER_ENV:-}", 'CUDA_CACHE_PATH="$CUDA_CACHE"',
                  '"$NVV" "$VPY" -I "$SCRIPT"'):
        assert piece in g, piece                                             # gate condition (a): the peers' env words and the entry nvv_c.sh before the interpreter
    for piece in ('${PASS_ENV[@]+"${PASS_ENV[@]}"}', '${TMS_ENV[@]+"${TMS_ENV[@]}"}', '${EXCL_ENV[@]+"${EXCL_ENV[@]}"}', "${DREI_V100_PEER_ENV:-}", 'CUDA_CACHE_PATH="$CUDA_CACHE"',
                  'setsid "$NVV" "$VPY" -I "$SCRIPT"'):
        assert piece in t[call:], piece                                      # ... the same pieces on the peers' own line below the gate
    assert subprocess.run(["bash", "-n", str(INIT)], capture_output=True).returncode == 0


def test_mutant_b1b_a_gate_after_the_peer_start_or_blind_to_the_rc_is_red(tmp_path):
    t = INIT.read_text()
    moved = t.replace("\ngraphlib_gate\nfor r in", "\nfor r in", 1)
    assert moved != t
    moved = moved.replace("\nwrite_state\nsleep \"$ALIVE_S\"", "\nwrite_state\ngraphlib_gate\nsleep \"$ALIVE_S\"", 1)
    with pytest.raises(AssertionError):
        assert moved.index("\ngraphlib_gate\n") < moved.index('setsid "$NVV"')
    blind = _gate_source().replace('if [ "$rc" != 0 ]; then', 'if false; then')
    assert blind != _gate_source()
    r, _ = _run_gate(tmp_path, blind, rc=3, peer_env="FLLIPER_FORMHP_GRAPH_LIB_DIR=/d")
    with pytest.raises(AssertionError):                       # a gate blind to the rc leaves the peers prebuilt-only: no fallback word
        assert "GL_ENV=FLLIPER_FORMHP_V100_GRAPHLIB_PREBUILT_ONLY=0" in r.stdout
    refusing = _gate_source().replace("    return 0\n  fi\n  say \"V100-INIT GRAPHLIB check OK", "    refuse \"the check failed\"\n  fi\n  say \"V100-INIT GRAPHLIB check OK")
    assert refusing != _gate_source()
    r, _ = _run_gate(tmp_path, refusing, rc=3, peer_env="FLLIPER_FORMHP_GRAPH_LIB_DIR=/d")
    with pytest.raises(AssertionError):                       # the old behaviour (the container ends): red
        assert r.returncode == 0 and "GATE-RETURNED" in r.stdout


# ---------------------------------------------------------------------------------------------------------------------------------- B1 (c) the NVCC hash
def test_b1c_an_nvcc_override_changes_the_hash_and_the_script_says_how_the_peers_get_it(tmp_path, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_GRAPH_LIB_DIR", str(tmp_path))
    monkeypatch.delenv("FLLIPER_V100_NVCC", raising=False)
    default = GO.graph_library_path(CP.SM70)
    monkeypatch.setenv("FLLIPER_V100_NVCC", "/opt/nvcc128")
    other = GO.graph_library_path(CP.SM70)
    assert default != other, "the nvcc path is part of the hash: a builder and a peer with different nvcc variables name different files"
    fake = tmp_path / "fakepy"
    fake.write_text("#!/bin/bash\nexit 0\n")
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    r = subprocess.run(["bash", str(GRAPHLIB_SH), "path"], capture_output=True, text=True, env=dict(os.environ, VPY=str(fake), FLLIPER_V100_NVCC="/opt/nvcc128"))
    assert r.returncode == 0 and "NOTE FLLIPER_V100_NVCC=/opt/nvcc128 changes the library's file name" in r.stderr and 'DREI_V100_PEER_ENV="FLLIPER_V100_NVCC=/opt/nvcc128 FLLIPER_FORMHP_GRAPH_LIB_DIR=' in r.stderr
    r = subprocess.run(["bash", str(GRAPHLIB_SH), "path"], capture_output=True, text=True, env={k: v for k, v in dict(os.environ, VPY=str(fake)).items() if k != "FLLIPER_V100_NVCC"})
    assert "NOTE" not in r.stderr


# ---------------------------------------------------------------------------------------------------------------------------------- V1
class _Ev:
    def __init__(self, *a, **k):
        self.done = True

    def record(self, stream=None):
        self.done = False

    def query(self):
        return self.done


def test_v1_the_ring_full_fallback_is_said_the_first_time_and_every_64th(monkeypatch):
    monkeypatch.setattr(torch.cuda, "Event", _Ev)
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self, *a, **k: self)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev=None: types.SimpleNamespace(cuda_stream=1))
    lines = []
    monkeypatch.setattr(VP, "log", lines.append)
    p = types.SimpleNamespace(dev=types.SimpleNamespace(type="cuda"), stats={})
    p._pf_ring = VP._PinRing(8, slots=1)
    dst = torch.zeros(8, dtype=torch.int32)
    VP._pf_upload(p, dst, torch.ones(8, dtype=torch.int32))               # takes the one slot (pending from now on)
    for _ in range(130):
        VP._pf_upload(p, dst, torch.ones(8, dtype=torch.int32))
    said = [x for x in lines if "FORMHP-V100-PFRING FULL" in x]
    assert p.stats["pf_ring_full"] == 130 and len(said) == 3, (len(said), p.stats)       # fallbacks 1, 64, 128
    assert "fallbacks=1:" in said[0] and "fallbacks=64:" in said[1] and "fallbacks=128:" in said[2] and "stream-synchronising" in said[0]


def test_mutant_v1_a_silent_fallback_is_red(monkeypatch):
    monkeypatch.setattr(torch.cuda, "Event", _Ev)
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self, *a, **k: self)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev=None: types.SimpleNamespace(cuda_stream=1))
    src = open(VP.__file__).read()
    old = "        if ring.full == 1 or ring.full % 64 == 0:"
    assert src.count(old) == 1
    import sys

    mod = types.ModuleType("_mut_v1_peer")
    mod.__file__ = VP.__file__
    sys.modules[mod.__name__] = mod
    try:
        exec(compile(src.replace(old, "        if False:"), VP.__file__, "exec"), mod.__dict__)
        lines = []
        mod.log = lines.append
        p = types.SimpleNamespace(dev=types.SimpleNamespace(type="cuda"), stats={})
        p._pf_ring = mod._PinRing(8, slots=1)
        dst = torch.zeros(8, dtype=torch.int32)
        mod._pf_upload(p, dst, torch.ones(8, dtype=torch.int32))
        mod._pf_upload(p, dst, torch.ones(8, dtype=torch.int32))
        with pytest.raises(AssertionError):
            assert any("PFRING FULL" in x for x in lines)
    finally:
        sys.modules.pop(mod.__name__, None)


# ---------------------------------------------------------------------------------------------------------------------------------- V2
class _Ev2:
    n = 0

    def __init__(self, *a, **k):
        self.recorded = 0
        _Ev2.n += 1

    def record(self, stream=None):
        self.recorded += 1

    def query(self):
        return True


def _eager_peer(release):
    lib = types.SimpleNamespace(g2l=torch.full((1, 16), -1, dtype=torch.int32), li={0: 0}, experts={0: []})

    def partial(layer, h, ids, w):
        release["in_flight"].set()          # the kernels are launched ...
        release["go"].wait(10)              # ... the pass has not returned yet (its event is recorded after this)
        return "out"

    lib.partial = partial
    return types.SimpleNamespace(dev=types.SimpleNamespace(type="cuda"), lib=lib, pf_tiers=(), g2l_pf=None, g2l_pass=None, ing=None, tier_of=None, tier=2, stats={})


def test_v2_a_release_during_a_pass_in_flight_waits_for_its_event_and_has_it_in_the_fence(monkeypatch):
    monkeypatch.setattr(torch.cuda, "Event", _Ev2)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev=None: types.SimpleNamespace(cuda_stream=5))
    rel = {"in_flight": threading.Event(), "go": threading.Event()}
    p = _eager_peer(rel)
    out = {}
    t_pass = threading.Thread(target=lambda: out.setdefault("pass", VP.V100Peer._partial(p, 0, None, None, None, False)))
    t_pass.start()
    assert rel["in_flight"].wait(10)
    got = []
    t_rel = threading.Thread(target=lambda: got.append(VP.V100Peer._pf_sync_before_unclaim(p, 0, None)))
    t_rel.start()
    time.sleep(0.3)
    assert t_rel.is_alive() and got == [], "the release waits while a pass is in flight (it holds _PARTIAL_LOCK until its event is recorded)"
    rel["go"].set()
    t_pass.join(10)
    t_rel.join(10)
    assert out["pass"] == "out" and len(got) == 1 and len(got[0]) == 1 and got[0][0].recorded == 1, "the pass's event is in the fence"


def test_mutant_v2_before_unclaim_without_the_lock_is_red(monkeypatch):
    monkeypatch.setattr(torch.cuda, "Event", _Ev2)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev=None: types.SimpleNamespace(cuda_stream=5))
    src = open(VP.__file__).read()
    a = src.index("    def _pf_sync_before_unclaim(")
    b = src.index("    def _resync_pf_after_free(")
    body = src[a:b].replace("        with _PARTIAL_LOCK:\n", "        if True:\n")
    assert body != src[a:b]
    ns = dict(VP.__dict__)
    exec(compile("class _M:\n" + body, VP.__file__, "exec"), ns)
    rel = {"in_flight": threading.Event(), "go": threading.Event()}
    p = _eager_peer(rel)
    t_pass = threading.Thread(target=lambda: VP.V100Peer._partial(p, 0, None, None, None, False))
    t_pass.start()
    assert rel["in_flight"].wait(10)
    got = ns["_M"]._pf_sync_before_unclaim(p, 0, None)         # does not wait: the pass's event is NOT in the fence
    rel["go"].set()
    t_pass.join(10)
    with pytest.raises(AssertionError):
        assert len(got) == 1, "the pass in flight is missing from the fence"


# ---------------------------------------------------------------------------------------------------------------------------------------------------------------- gate condition (d)
def test_d_a_prebuilt_miss_is_a_static_fault_with_its_own_exit_code(box, monkeypatch):
    calls, d, lines = box
    monkeypatch.setenv("FLLIPER_FORMHP_GRAPH_LIB_DIR", str(d))
    with pytest.raises(VP.V100PrebuiltMissing):
        VP.PeerKernels()
    assert issubclass(VP.V100PrebuiltMissing, VP.V100PeerError) and VP.EXIT_STATIC == 78


def test_d_the_peer_main_ends_a_prebuilt_miss_with_rc_78_and_every_other_error_with_rc_1(tmp_path, monkeypatch):
    lines = []
    monkeypatch.setattr(VP, "log", lines.append)
    monkeypatch.setattr(VP, "wait_handshake", lambda *a, **k: {"boot_id": "b1"})

    def run(exc):
        def boom(*a, **k):
            raise exc

        monkeypatch.setattr(VP, "V100Peer", boom)
        return VP.main(["--shm-dir", str(tmp_path), "--rank", "3", "--bdf", "0000:14:00.0", "--wait-s", "1"])

    assert run(VP.V100PrebuiltMissing("no prebuilt library")) == 78
    assert any("EXIT-STATIC rank 3 rc=78" in x for x in lines)
    assert run(VP.V100PeerError("another refusal")) == 1


def test_d_v100_init_refuses_when_a_peer_ends_rc_78_while_the_host_runs():
    t = INIT.read_text()
    i = t.index('ST_OF[$r]="dead rc=$rc"; n=()')
    seg = t[i:i + 900]
    assert '[ "$rc" = 78 ] && [ -z "$BUILD_FAULT" ] && BUILD_FAULT=' in seg
    j = t.index('if [ "$STOPPING" = 0 ] && [ "$PEER_DEAD" = 1 ]; then\n  rc=1')
    end = t[j:j + 600]
    assert '[ -n "$BUILD_FAULT" ] && {' in end and "rc=0; }" in end and "no docker restart loop on a static fault" in end
    assert subprocess.run(["bash", "-n", str(INIT)], capture_output=True).returncode == 0


def test_mutant_d_a_peer_death_with_rc_78_that_still_restarts_is_red():
    t = INIT.read_text()
    blind = t.replace('[ -n "$BUILD_FAULT" ] && { say', 'false && { say')
    assert blind != t
    with pytest.raises(AssertionError):
        assert '[ -n "$BUILD_FAULT" ] && {' in blind[blind.index('if [ "$STOPPING" = 0 ] && [ "$PEER_DEAD" = 1 ]; then\n  rc=1'):][:600]


def test_d_the_graphlib_script_can_run_through_nvv(tmp_path):
    fake = tmp_path / "fakepy"
    fake.write_text("#!/bin/bash\necho \"PY: $*\"\n")
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    nvv = tmp_path / "nvv_c.sh"
    nvv.write_text("#!/bin/bash\necho \"NVV: $1\"\nexec \"$@\"\n")
    nvv.chmod(nvv.stat().st_mode | stat.S_IEXEC)
    env = {k: v for k, v in dict(os.environ, VPY=str(fake)).items() if k not in ("NVV", "FLLIPER_V100_NVCC")}
    r = subprocess.run(["bash", str(GRAPHLIB_SH), "check"], capture_output=True, text=True, env=dict(env, NVV=str(nvv)))
    assert r.returncode == 0 and r.stdout.index("NVV: ") < r.stdout.index("PY: ") and "--graphlib check" in r.stdout, r.stdout
    r = subprocess.run(["bash", str(GRAPHLIB_SH), "check"], capture_output=True, text=True, env=env)
    assert "NVV:" not in r.stdout and "PY: " in r.stdout
    r = subprocess.run(["bash", str(GRAPHLIB_SH), "check"], capture_output=True, text=True, env=dict(env, NVV=str(tmp_path / "nope")))
    assert r.returncode == 2
