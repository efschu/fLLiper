# SPDX-License-Identifier: Apache-2.0
"""formhp-v100h-z1b27-1115 (Plan step 8 V100H): the V100 WORLD MEMBERS' free VRAM reaches the household.

Boot Z1B26 (8313e102f8): ``FORMHP-PF2B-STAGES V100 v100a is no STAGE candidate in this plan: no current free figure (no household / no answer of its NVML and no fresh board word) [#1; asks 1, nvml 0, word7 0]``,
``FORMHP-PLATZ ... 3:p2[P=? ...] c3:nvml-nicht-lesbar`` (formhp_placer._p_peer), ``VRAMBOSS KONTO card=3 armed: ... frei=noch nicht gemessen ... live={-}``. In the member world (LA14) the V100s are ranks of the TP world: no
join, so no ``vram.ask_sock`` reached the host (``register_v100_households`` lives in the dead ExternalJoin); the host process cannot load the V100's NVML (595 driver, the V100 live in their own mount namespace) and
``formhp_peer_vram.nvml_free_mib`` answered None for them.

Now (default ON, ``FLLIPER_FORMHP_V100_MEMBER_VRAMASK``): the member starts the SAME ``VramAsker`` the V100 peer of the Z1B17 line used and puts a ``vram`` section into its member reply (ask socket, driver, total, pid,
pid namespace) -- or the NAMED reason it has none (``vram.error``: libnvidia-ml missing, no bus id, the switch); the host reads the reply lazily at the first ask of the card, registers the socket with the same client and asks it
as a seat is asked (a pending event); ``nvml_free_mib`` / ``v100_free_now`` give the figure. No episode behaviour changes (the member's reply stays the seatless one).

  M1  the real VramAsker on a socket in a temp dir, a fake NVML: the member's reply carries the vram section; the host's ``nvml_free_mib(3)`` and ``v100_free_now(3)`` give the member's free MiB
  M2  every failure is NAMED: NVML does not load -> ``vram.error`` in the reply, the host's line names it, no figure; the switch off -> no socket, no figure; no reply file / no vram section -> named once
  M3  the seatless reply is unchanged (pf2b_stage 0, pf2b_owner 0, pf2b_lease 0, pf2b_unused_ok 1) and carries the vram section beside it
  M4  a card below 3 (a 3080) never goes to the member path

MUTANTS (each must fail on its own): the host fallback removed, the reply without the section, the v100_free_now member branch removed."""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import pathlib
import shutil
import sys
import tempfile
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_peer_vram as PV  # noqa: E402
from flliper.srt import formhp_peer_vramask as VM  # noqa: E402
from flliper.srt import formhp_pf2b_stagesvc as SS  # noqa: E402
from flliper.srt import formhp_vram_haus as VH  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_vramask as LIB  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

SRT = pathlib.Path(SS.__file__).parent
CAUGHT = (AssertionError, pytest.fail.Exception, AttributeError, KeyError)
_N = [0]
FREE_MIB, TOTAL_MIB = 5000.0, 16144.0


def _mutant(fname, old, new, tag):
    path = SRT / fname
    src = path.read_text()
    assert src.count(old) == 1, old
    _N[0] += 1
    name = f"_mutant_z1b27_{tag}_{_N[0]}"
    spec = importlib.util.spec_from_loader(name, loader=None)
    m = importlib.util.module_from_spec(spec)
    m.__file__ = str(path)
    sys.modules[name] = m
    exec(compile(src.replace(old, new), str(path), "exec"), m.__dict__)
    return m


class FakeNvml:
    """libnvidia-ml of the V100's namespace: (free, total) bytes"""
    driver = "580.65.06"

    def __init__(self, bdf):
        self.bdf = bdf

    def memory(self):
        return int(FREE_MIB * (1 << 20)), int(TOTAL_MIB * (1 << 20))


class BrokenNvml:
    def __init__(self, bdf):
        raise OSError("libnvidia-ml.so.1: cannot open shared object file: No such file or directory")


def _lib(nvml):
    return types.SimpleNamespace(on=LIB.on, ENV=LIB.ENV, sweep_dead_sockets=LIB.sweep_dead_sockets, VASK_RE=LIB.VASK_RE, sock_path=LIB.sock_path, wire_path=LIB.wire_path, VramAsker=LIB.VramAsker,
                                 NvmlMem=nvml)


@pytest.fixture
def shm(monkeypatch):
    d = tempfile.mkdtemp(prefix="v1b27")
    monkeypatch.setenv("FLLIPER_FORMHP_SHM_DIR", d)
    monkeypatch.delenv("FLLIPER_FORMHP_V100_MEMBER_VRAMASK", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_V100_VRAMASK", raising=False)
    monkeypatch.delenv("FLLIPER_BOOT_TAG", raising=False)
    VM.reset_members()
    VM._NAMED_ONCE.clear()
    VM._S["client"] = None
    VM._S["socks"].clear()
    monkeypatch.setattr(VM, "MEMBER_RETRY_S", 0.0)
    monkeypatch.setattr(VM, "MEMBER_ASK_MIN_S", 0.0)
    yield d
    ask = getattr(SS, "_test_askers", [])
    c = VM._S.get("client")
    if c is not None and hasattr(c, "close"):
        c.close()
    VM._S["client"] = None
    VM._S["socks"].clear()
    VM.reset_members()
    shutil.rmtree(d, ignore_errors=True)


def _svc(rank=3, card="rank3", seatless="v100a"):
    svc = object.__new__(SS.WorkerStageService)
    svc.rank, svc.card, svc.vram, svc.vramask, svc.seatless = rank, card, {}, None, seatless
    return svc


def _start(svc, shm_dir, nvml=FakeNvml, boot="bootx1"):
    return SS._member_vram_start(svc, types.SimpleNamespace(device=None), lib=_lib(nvml), bdf="0000:14:00.0", shm_dir=shm_dir, boot_id=boot)


def _free_with_wait(card, secs=3.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < secs:
        v = PV.nvml_free_mib(card)
        if v is not None:
            return v
        time.sleep(0.05)
    return None


def scenario_member_to_household(mod_pv=PV, mod_ss=SS, shm_dir=None):
    svc = _svc()
    vram = mod_ss._member_vram_start(svc, types.SimpleNamespace(device=None), lib=_lib(FakeNvml), bdf="0000:14:00.0", shm_dir=shm_dir, boot_id="bootx1")
    assert vram.get("ask_sock") and vram["nvml_driver"] == "580.65.06" and vram["total_mib"] == pytest.approx(TOTAL_MIB), vram
    assert mod_ss.write_member_reply(svc) is not None
    got = _free_with_wait(3) if mod_pv is PV else None
    if mod_pv is not PV:
        t0 = time.monotonic()
        while got is None and time.monotonic() - t0 < 3.0:
            got = mod_pv.nvml_free_mib(3)
            time.sleep(0.05)
    assert got == pytest.approx(FREE_MIB), got
    return svc


def test_m1_the_members_free_reaches_nvml_free_mib_and_v100_free_now(shm):
    svc = scenario_member_to_household(shm_dir=shm)
    assert VH.v100_free_now(3) == (pytest.approx(FREE_MIB), "nvml")
    assert VH.v100_free_now(4) is None                                    # a card without a member reply: no figure, as before
    assert svc.vramask.answered >= 1


def test_mutant_m1_without_the_host_fallback_the_boots_none_returns(shm):
    mut = _mutant("formhp_peer_vram.py", "    if v is not None or int(card) < 3:\n        return v", "    return v", "m1a")
    svc = _svc()
    SS._member_vram_start(svc, types.SimpleNamespace(device=None), lib=_lib(FakeNvml), bdf="0000:14:00.0", shm_dir=shm, boot_id="b2")
    SS.write_member_reply(svc)
    with pytest.raises(CAUGHT):
        scenario_member_to_household(mut, shm_dir=shm)


def test_mutant_m1_without_the_v100_free_now_member_branch_is_caught(shm):
    scenario_member_to_household(shm_dir=shm)
    mut = _mutant("formhp_vram_haus.py", "        if int(card) >= 3:\n            try:\n                from flliper.srt import formhp_peer_vramask as _nvm", "        if False:\n            try:\n                from flliper.srt import formhp_peer_vramask as _nvm", "m1c")
    with pytest.raises(CAUGHT):
        assert mut.v100_free_now(3) == (pytest.approx(FREE_MIB), "nvml")


def test_m2_nvml_that_does_not_load_is_named_in_the_reply_and_on_the_host(shm, caplog):
    svc = _svc()
    with caplog.at_level(logging.WARNING):
        vram = _start(svc, shm, nvml=BrokenNvml)
    assert "ask_sock" not in vram and vram["error"].startswith("OSError: libnvidia-ml.so.1"), vram
    assert any("member NOT AVAILABLE rank=3" in r.getMessage() for r in caplog.records)
    SS.write_member_reply(svc)
    with caplog.at_level(logging.WARNING):
        assert PV.nvml_free_mib(3) is None
    assert any("member card 3: the member has NO ask socket: OSError: libnvidia-ml.so.1" in r.getMessage() for r in caplog.records), [r.getMessage() for r in caplog.records]
    assert VH.v100_free_now(3) is None


def test_m2_the_switch_off_opens_no_socket_and_gives_no_figure(shm, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_V100_MEMBER_VRAMASK", "0")
    svc = _svc()
    vram = _start(svc, shm)
    assert "ask_sock" not in vram and "FLLIPER_FORMHP_V100_MEMBER_VRAMASK=0" in vram["error"] and svc.vramask is None
    SS.write_member_reply(svc)
    assert PV.nvml_free_mib(3) is None


def test_m2_no_reply_file_and_no_vram_section_are_named_once(shm, caplog):
    with caplog.at_level(logging.WARNING):
        assert PV.nvml_free_mib(3) is None and PV.nvml_free_mib(3) is None
    assert sum("member card 3: no reply file of this boot yet" in r.getMessage() for r in caplog.records) == 1
    p = pathlib.Path(shm) / "formhp-pf2b-member-r4.json"
    p.write_text(json.dumps({"rank": 4, "card": "v100b", "pf2b_stage": 0, "pf2b_unused_ok": 1}))
    with caplog.at_level(logging.WARNING):
        assert PV.nvml_free_mib(4) is None
    assert any("member card 4: its reply carries no vram section" in r.getMessage() for r in caplog.records)


def test_m3_the_seatless_reply_is_unchanged_and_carries_the_vram_section(shm):
    svc = _svc()
    _start(svc, shm)
    rep = SS.member_reply(svc)
    assert (rep["pf2b_stage"], rep["pf2b_owner"], rep["pf2b_lease"], rep["pf2b_unused_ok"]) == (0, 0, 0, 1), rep
    assert rep["vram"]["ask_sock"] and rep["vram"]["nvml_driver"] == "580.65.06"


def test_mutant_m3_a_reply_without_the_vram_section_is_caught(shm):
    mut = _mutant("formhp_pf2b_stagesvc.py", '    if getattr(svc, "vram", None):\n        rep["vram"] = dict(svc.vram)', '    if False:\n        rep["vram"] = dict(svc.vram)', "m3")
    svc = _svc()
    _start(svc, shm)
    with pytest.raises(CAUGHT):
        assert mut.member_reply(svc)["vram"]["ask_sock"]


def test_m4_a_3080_card_never_goes_to_the_member_path(shm, monkeypatch):
    called = []
    monkeypatch.setattr(VM, "member_free_mib", lambda card, ask=True: called.append(card))
    assert PV.nvml_free_mib(1) is None and PV.nvml_free_mib(2) is None and not called
