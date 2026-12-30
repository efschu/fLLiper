# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-switches-1123 (86) -- the PF2b switches of a running server follow a file; the real state of an episode's plan is written for offline arithmetic.

That afternoon: 8 device runs in 5.4 h, ~40 min each, 3-4 min of it measuring, one change a run; four runs lost to mistakes that were arithmetic over
tables the server has (the ring's selection, a cut without its memory sum).

(1) a named switch is set, one that is no longer named gets its BOOT value back (also without the file); only FLLIPER_FORMHP_PF2B_* names; the label;
(2) an unreadable file changes nothing; the same file is applied once;
(3) the snapshot of a plan round-trips, and ``replan`` answers a cut offline: placed or the refusal by name.
"""
import json
import os
import re

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest

from flliper.srt import formhp_pf2b_lbpool as LB
from flliper.srt import formhp_pf2b_snapshot as SN
from flliper.srt import formhp_pf2b_switches as SW
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

A, B, C = SW.PREFIX + "PIECE_ROWS", SW.PREFIX + "ROOM_CACHE", SW.PREFIX + "TEST_ONLY_X"


@pytest.fixture()
def sw(tmp_path, monkeypatch):
    f = tmp_path / "switches.json"
    monkeypatch.setenv(SW.FILE_ENV, str(f))
    monkeypatch.setenv(A, "16384")              # a boot value
    monkeypatch.delenv(B, raising=False)
    monkeypatch.delenv(C, raising=False)
    SW.reset_for_tests()
    yield f
    SW.reset_for_tests()


def _write(f, obj, bump=[0]):
    f.write_text(json.dumps(obj))
    bump[0] += 1
    os.utime(f, (1000 + bump[0], 1000 + bump[0]))        # a new signature whatever the clock's grain


def test_1_a_named_switch_is_set_and_gets_its_boot_value_back(sw, caplog):
    assert SW.apply() == {}                                # no file: nothing
    _write(sw, {A: "8192", B: 0, "label": "variant 3", "PATH": "/x", "FLLIPER_OTHER": "1"})
    with caplog.at_level("INFO"):
        ch = SW.apply("test")
    assert ch == {A: "8192", B: "0"} and os.environ[A] == "8192" and os.environ[B] == "0" and SW.label() == "variant 3"
    assert "NOT taken" in caplog.text and "FLLIPER_OTHER" in caplog.text and os.environ.get("FLLIPER_OTHER") is None and os.environ["PATH"] != "/x"
    assert SW.apply("again") == {}                         # the same file: applied once
    _write(sw, {B: "0", C: "5"})                           # A is no longer named: its BOOT value; C is new
    assert SW.apply() == {A: None, C: "5"} and os.environ[A] == "16384" and os.environ[C] == "5" and SW.label() == ""
    sw.unlink()                                            # the file is gone: every switch has its boot value (B and C were unset at the boot)
    assert SW.apply() == {B: None, C: None} and B not in os.environ and C not in os.environ and os.environ[A] == "16384"


def test_1b_the_wavefront_switch_by_its_exact_name(sw, monkeypatch, caplog):
    """pd63: FLLIPER_FORMHP_PF_OVERLAP rides the file (the wavefront off for one measurement, then the entry REMOVED:
    the boot value back) -- exactly that name: a relative (_MEMTRACE) stays refused; formhp_pf_overlap.enabled() follows at once.
    (nemochonk-1223: _A_CHUNKS is a name of its own now, test_formhp_pf_cut_1223.)"""
    from flliper.srt import formhp_pf_overlap as PFO

    W, W2 = "FLLIPER_FORMHP_PF_OVERLAP", "FLLIPER_FORMHP_PF_OVERLAP_MEMTRACE"
    monkeypatch.delenv(W, raising=False)
    monkeypatch.delenv(W2, raising=False)
    assert PFO.enabled() is True                           # the boot value: unset = on
    _write(sw, {W: "0", W2: "3", "label": "wavefront off"})
    with caplog.at_level("INFO"):
        ch = SW.apply("test")
    assert ch == {W: "0"} and os.environ[W] == "0" and W2 not in os.environ
    assert "NOT taken" in caplog.text and W2 in caplog.text and "PF_OVERLAP=0" in caplog.text
    assert PFO.enabled() is False                          # read at its call: the next prefill chunk runs sequentially
    _write(sw, {"label": "wavefront back"})                # the entry REMOVED (not set to "1")
    assert SW.apply() == {W: None} and W not in os.environ and PFO.enabled() is True


def test_1c_the_thread_names_itself_and_its_file(sw, caplog, monkeypatch):
    """pd63b: start() names the poll thread and whether its file is there -- without a file apply() logs nothing (22.12.: the Mistral
    server's thread looked missing while a tool wrote another server's file)."""
    monkeypatch.setattr(SW, "POLL_S", 0.05)
    # nemochonk-1222 (order pollution): the poll thread is a once-per-process daemon without a stop, and an earlier test of the
    # same process can have started it (formhp_l3d.py's attach starts it) -- then the first call here already says "running".
    # This test asks what a FRESH process logs: the thread reference is forgotten for it (restored afterwards).
    monkeypatch.setitem(SW._ST, "thread", None)
    with caplog.at_level("INFO"):
        assert SW.start() is True
        assert SW.start() is True                          # the second call: the same thread, named again
    text = caplog.text
    assert "poll thread started" in text and "poll thread running" in text and str(sw) in text and "(absent)" in text
    monkeypatch.setenv(SW.FILE_ENV, "")
    with caplog.at_level("INFO"):
        assert SW.start() is False
    assert "poll thread off" in caplog.text


def test_2_an_unreadable_file_changes_nothing(sw, caplog):
    _write(sw, {A: "4096"})
    SW.apply()
    sw.write_text("{ not json")
    os.utime(sw, (5000, 5000))
    with caplog.at_level("WARNING"):
        assert SW.apply() == {} and os.environ[A] == "4096" and "not readable" in caplog.text
    sw.write_text("[1, 2]")
    os.utime(sw, (6000, 6000))
    assert SW.apply() == {} and os.environ[A] == "4096"
    os.environ[SW.FILE_ENV] = ""
    assert SW.apply() == {} and SW.start() is False        # no file named: no thread


def _toy_plan():
    """6 layers x 8 experts; card 1 (tier 1) holds experts 0-2 of every layer in rows 0-2 of 3 rows a layer; everything else lies on the 5090 (tier 0)."""
    L, E = 6, 8
    T = np.zeros((L, E), np.uint8)
    T[:, :3] = 1
    SL = np.full((L, E), -1, np.int16)
    SL[:, 3:] = np.arange(5)
    slot_of = {(l, e): e for l in range(L) for e in range(3)}
    card = {"card": 1, "tier": 1, "slots": {l: 3 for l in range(L)}, "slot_of": slot_of, "row_b": 100, "stage_layers": [4, 5], "dense_bytes": 0,
            "min_rows": 0, "work_mib": 0.0, "peer_src": {}, "peer_layers": [], "p2p": True}
    return T, SL, card


def test_3_the_plan_of_an_episode_is_written_and_a_cut_is_answered_offline(tmp_path, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_SNAPSHOT_DIR", str(tmp_path))
    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_SNAPSHOT", raising=False)
    T, SL, card = _toy_plan()
    SN.note_plan(7, T, SL, None, {1: [4, 5]}, [card], host_tier=0)
    import threading

    ring = type("R", (), {"lock": threading.Lock(), "lru": {(0, 3): 0, (1, 4): 1}, "keep": frozenset({(0, 3)}), "n_slots": 9, "free_slots": [5, 6],
                          "inflight": {}, "stride": 64})()
    p = SN.dump(7, ring=ring, extra={"card_free_mib": 2403})
    assert p and os.path.exists(p)
    snap = SN.load(p)
    assert snap["meta"]["episode"] == 7 and snap["meta"]["ring"] == {"n_slots": 9, "free": 2, "inflight": 0, "stride": 64}
    assert snap["meta"]["extra"]["card_free_mib"] == 2403 and snap["ring_lru"].tolist() == [[0, 3], [1, 4]] and snap["ring_keep"].tolist() == [[0, 3]]
    assert np.array_equal(snap["T"], T) and len(snap["slot_of_1"]) == 18
    # the cut of the snapshot: 2 stage layers = 10 experts to place into the 12 live rows of the 4 other layers
    (c1, cp), = SN.replan(snap, {1: [4, 5]})
    assert c1 == 1 and isinstance(cp, LB.CardPool) and len(cp.pool) == 10 and cp.resident == 6
    # one layer more does not fit whole (15 experts, 9 live rows): since the stage cards land the rest themselves (formhp-pf2b-stagestream-1123) the answer
    # is "9 placed, 6 landed per piece" -- in milliseconds instead of a device run
    (_c, cp3), = SN.replan(snap, {1: [3, 4, 5]})
    assert isinstance(cp3, LB.CardPool) and len(cp3.pool) == 9 and len(cp3.stream) == 6
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_SNAPSHOT", "0")
    assert SN.dump(7) == ""


def test_4_the_prompt_arena_follows_the_file_in_the_same_boot(sw, monkeypatch, caplog):
    """nemochonk-1222 (v100, plan 22.12. Punkt 9: arena on / off in the SAME boot): the arena's switch rides the file, its admission reads it at
    every pass, and the boot value comes back."""
    from flliper.srt import formhp_kvstream as KV

    monkeypatch.delenv("FLLIPER_FORMHP_KVS_ARENA", raising=False)
    monkeypatch.setattr(KV, "persist_on", lambda: True)
    monkeypatch.setattr(KV, "_ARENA_OFF", {})
    assert KV.arena_on()
    _write(sw, {"FLLIPER_FORMHP_KVS_ARENA": "0"})
    with caplog.at_level("INFO"):
        assert SW.apply() == {"FLLIPER_FORMHP_KVS_ARENA": "0"}
    assert "NOT taken" not in caplog.text and not KV.arena_on()
    assert KV.arena_admit(4096, 1 << 30, 0) == 0 and KV._STAGE["arena_why"] == "switch-off"
    _write(sw, {})
    assert SW.apply() == {"FLLIPER_FORMHP_KVS_ARENA": None} and KV.arena_on()


def test_5_the_line_names_a_switch_so_that_it_can_be_found(sw, caplog):
    """nemochonk-1222: ab_schalter59.py waited for its switch in the poll line; a name without the FORMHP prefix had lost its first 15 letters."""
    from flliper.srt import formhp_pf2b_switches as S

    assert S._short("FLLIPER_ML5_W8A16_PREFILL_KERNEL") == "FLLIPER_ML5_W8A16_PREFILL_KERNEL"
    assert S._short("FLLIPER_FORMHP_L3D_PERSIST") == "L3D_PERSIST" and S._short("FLLIPER_FORMHP_PF2B_EXEC") == "EXEC"
    for name in S.NAMES:
        assert S._short(name) and name.endswith(S._short(name)) and not S._short(name)[0].isdigit(), name


def test_6_every_switch_of_the_list_is_read_in_the_running_code():
    """nemochonk-1224 (every new switch that can act in the running server stands in the list from its first commit on, and a test checks it). A name nobody reads is a typo or a dead entry: the file would
    say it is set and nothing would change. MUTANT: a letter of a name in the list changed."""
    import pathlib
    import re

    srt = pathlib.Path(SW.__file__).resolve().parent
    text = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in [*srt.rglob("*.py"), *srt.parent.joinpath("jit_kernel").rglob("*.py"), *srt.parent.joinpath("kernels").rglob("*.py")] if p.name not in ("formhp_pf2b_switches.py", "environ.py"))
    read = set(re.findall(r"FLLIPER_[A-Z0-9_]+", text)) | {SW.PREFIX + m for m in re.findall(r'PREFIX \+ "([A-Z0-9_]+)"', text)}
    missing = [n for n in SW.NAMES if n not in read and not re.search(rf'"{n[len("FLLIPER_FORMHP_"):]}"', text)]
    assert missing == []
    assert "FLLIPER_FORMHP_PF_OVERLAP_TRACK_LISTS" in SW.NAMES and "FLLIPER_FORMHP_PFPOOL_OUTTRACE_EVERY" in SW.NAMES and "FLLIPER_FORMHP_TWINS" in SW.NAMES


#: named in the module's comments although the switch file does not turn them: read once, at the boot
ONLY_AT_THE_BOOT = {"FLLIPER_ML5_WINDOW_FORK", "FLLIPER_FORMHP_PEER_BOTH_ROWS", "FLLIPER_FORMHP_MTP_PROBE", "FLLIPER_FORMHP_MTP_RULE_NODES"}


def test_6_every_switch_the_module_describes_is_one_the_file_turns():
    """On one line a name had been put into a comment beside the list instead of the list: described, asked for in a measurement's plan, and without any effect in the running
    server. Nothing said so."""
    with open(SW.__file__, encoding="utf-8") as f:
        described = {m for line in f if line.lstrip().startswith("#") for m in re.findall(r"FLLIPER_[A-Z0-9_]+", line)}
    dead = sorted(n for n in described - set(SW.NAMES) - ONLY_AT_THE_BOOT if not n.startswith(tuple(SW.PREFIXES)))
    assert len(described) > 10 and not dead, f"described, but no switch file reaches them: {dead}"
    assert all(n.startswith("FLLIPER_") and n.count("FLLIPER_") == 1 for n in SW.NAMES)      # (a comma that is missing between two of them makes one name of both)
