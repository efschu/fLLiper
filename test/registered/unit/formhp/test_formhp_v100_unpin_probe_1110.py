# SPDX-License-Identifier: Apache-2.0
"""v100_unpin_probe_1110: the device probe script (v100_unpin_probe_1110.py, copied verbatim next to this test) dry-run on a FAKE
card -- PASS with the real PeerWindow code of the lazy branch (loaded by path), and every fault (no unpin / leak / Xid / two BAR1 runs) turns it into FAIL."""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import v100_unpin_probe_1110 as P  # noqa: E402

from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

PEER = pathlib.Path(__file__).resolve().parents[4] / "python/flliper/srt/layers/moe/formhp_v100_peer.py"


def _sub(peer, *args):
    """The probe in a process of its own (S5a: it builds the lean hull -- stub packages, the heavy-package guard -- which must never happen inside the
    test process, flliper is imported there already). -> (rc, stdout)"""
    r = subprocess.run([sys.executable, "-I", str(pathlib.Path(P.__file__)), "--peer-file", str(peer), "--dry-run", *args], capture_output=True, text=True,
                       timeout=240, env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "CUDA_VISIBLE_DEVICES": ""})
    return r.returncode, r.stdout + r.stderr


def _run(capsys, *extra):
    return _sub(PEER, "--sizes-mib", "4,8,16", *extra)


def test_dry_run_passes_on_the_real_peerwindow_code(capsys):
    rc, out = _run(capsys)
    assert rc == 0, out
    lines = out.strip().splitlines()
    assert lines[-1].startswith("UNPIN-PROBE RESULT PASS"), lines[-3:]
    for card in ("0000:14:00.0", "0000:11:00.0"):
        for c in (1, 2, 3):
            for step in ("pin", "descriptor", "rw", "close", "free", "dmesg"):
                assert any(f"step={step}-c{c} card={card} ok" in ln for ln in lines), (step, c, card)
    assert not any(" FAIL " in ln for ln in lines)
    assert "rc=0, live 0" in out and "BAR1 unpin" in out


@pytest.mark.parametrize("fault,step", [("no-unpin", "dmesg"), ("leak", "free"), ("xid", "xid"), ("runs2", "abort")])
def test_every_fault_is_a_fail(capsys, fault, step):
    rc, out = _run(capsys, "--fault", fault)
    assert rc == 1 and "UNPIN-PROBE RESULT FAIL" in out.strip().splitlines()[-1], out
    assert f"step={step}" in out and any(f"step={step}" in ln and " FAIL " in ln or (step == "abort" and "abort-c1" in ln and "FAIL" in ln) for ln in out.splitlines()), out


def test_a_busy_card_aborts_before_any_pin(capsys):
    rc, out = _sub(PEER, "--sizes-mib", "4", "--max-used-mib", "10")
    assert rc == 1 and "step=busy" in out and "step=pin" not in out


def test_descriptor_format_is_the_hosts_epreg_not_a_copy():
    """einecode S2: the probe has no slot format of its own -- it calls the epreg functions of the tree its lean hull imported."""
    src = pathlib.Path(P.__file__).read_text()
    assert "def pack_reply" not in src and "def unpack_reply" not in src and "REPLY_MAGIC" not in src and "self.epreg.pack_reply(" in src


def test_the_probe_reaches_the_tree_only_through_the_lean_hull():
    """S5a: no plain ``import flliper`` (its heavy __init__), the hull's stubs + guard instead; and the peer file holds no second pin implementation."""
    src = pathlib.Path(P.__file__).read_text()
    assert "import flliper" not in src and "from flliper" not in src
    assert "install_stubs" in src and "install_guard" in src and 'import_module("flliper.srt.formhp_pf2b_epreg")' in src
    peer = PEER.read_text()
    assert "NV_ESC_NVV_BAR1_UNPIN" not in peer and "UNPIN_FMT" not in peer and "fcntl.ioctl" not in peer and "PIN_FMT" not in peer


def _farm(src: pathlib.Path, dst: pathlib.Path, parts: list, replace: dict) -> None:
    """A tree of symlinks over ``src`` in which the file chain ``parts`` is real and the files of ``replace`` (name -> text) at its end are rewritten."""
    dst.mkdir(parents=True, exist_ok=True)
    for e in src.iterdir():
        if parts and e.name == parts[0]:
            _farm(e, dst / e.name, parts[1:], replace)
        elif not parts and e.name in replace:
            (dst / e.name).write_text(replace[e.name])
        elif e.name != "__pycache__":
            (dst / e.name).symlink_to(e)


def test_a_second_pin_implementation_in_the_peer_is_a_load_failure(tmp_path, capsys):
    """Mutant: the peer file carries its own unpin constant again -> the probe refuses to load (one implementation: epreg)."""
    tree = tmp_path / "python"
    _farm(PEER.parents[4], tree, ["flliper", "srt", "layers", "moe"], {"formhp_v100_peer.py": PEER.read_text() + "\nNV_ESC_NVV_BAR1_UNPIN = 241\n"})
    rc, out = _sub(tree / "flliper/srt/layers/moe/formhp_v100_peer.py", "--sizes-mib", "4")
    assert rc == 1 and "step=load" in out and "second pin implementation" in out, out
