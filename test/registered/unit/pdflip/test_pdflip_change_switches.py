# SPDX-License-Identifier: Apache-2.0
"""The switches of a change between the phases come from a file when the change asks (pdflip/change_switches.py), and the lanes' lookahead of the 27B is on by default and follows that file."""

import json
import logging
import os
from types import SimpleNamespace

import pytest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt.environ import envs  # noqa: E402
from flliper.srt.pdflip import change_switches as CS  # noqa: E402
from flliper.srt.pdflip import deposit_lookahead as DL  # noqa: E402
from flliper.srt.pdflip import form as FM  # noqa: E402

NAME = "FLLIPER_PDFLIP_DEPOSIT_LANE_LOOKAHEAD"


@pytest.fixture
def file(tmp_path, monkeypatch):
    """The switch file of a server whose evidence folder is ``tmp_path``; it does not exist yet."""
    for k in (NAME, CS.FILE_ENV, FM.FORM_ENV, "FLLIPER_PDFLIP_DEPOSIT_LANE_LOOKAHEAD_GROUPS"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("FLLIPER_PDFLIP_EVIDENCE_DIR", str(tmp_path))
    CS.reset_for_tests()
    yield tmp_path / CS.FILE_NAME
    CS.reset_for_tests()


def _write(p, obj):
    """As a tool does it: whole and in one step."""
    new = p.with_suffix(".neu")
    new.write_text(obj if isinstance(obj, str) else json.dumps(obj))
    os.replace(new, p)


def _form(profile):
    arch, experts, draft, kv = ("dense", "none", "dflash", "paged_dcp") if profile == "qwen27b" else ("moe", "offload", "mtp", "qsa_forma")
    return FM.PdFlipForm(arch=arch, experts=experts, draft=draft, p_draft="none", kv=kv, flip="family", vision="off", profile=profile, model="m").env_value()


def test_without_a_file_the_own_value_holds(file):
    assert CS.path() == str(file)
    assert CS.value(NAME) is None
    assert CS.on(NAME, True) is True and CS.on(NAME, False) is False


@pytest.mark.parametrize("word,want", [("0", False), ("1", True), (0, False), (1, True), ("off", False), ("on", True), (False, False), (True, True), ("", False)])
def test_the_file_goes_before_the_own_value(file, word, want):
    _write(file, {NAME: word, "label": "a"})
    assert CS.on(NAME, True) is want and CS.on(NAME, False) is want


def test_a_name_without_a_word_has_its_own_value(file):
    _write(file, {NAME: None})
    assert CS.value(NAME) is None
    assert CS.on(NAME, True) is True and CS.on(NAME, False) is False


def test_every_ask_sees_the_file_as_it_is_now(file):
    seen = []
    for obj in ({NAME: "0"}, {NAME: "1"}, {"label": "b"}, {NAME: "0"}):
        _write(file, obj)
        seen.append(CS.on(NAME, True))
    file.unlink()
    seen.append(CS.on(NAME, True))
    assert seen == [False, True, True, False, True]


def test_a_file_of_the_same_size_and_time_is_still_another_file(file):
    _write(file, {NAME: "1"})
    t = os.stat(file).st_mtime_ns
    assert CS.on(NAME, False) is True
    _write(file, {NAME: "0"})
    os.utime(file, ns=(t, t))
    assert CS.on(NAME, True) is False


@pytest.mark.parametrize("text", ["{", "[1]", "\"x\"", ""])
def test_a_file_that_cannot_be_read_changes_nothing_and_is_named_once(file, caplog, text):
    _write(file, text)
    with caplog.at_level(logging.WARNING):
        assert CS.on(NAME, True) is True and CS.on(NAME, False) is False
        CS.value(NAME)
    assert len([r for r in caplog.records if "cannot be read" in r.getMessage()]) == 1


def test_other_names_are_refused_by_name(file, caplog):
    _write(file, {"FLLIPER_PDFLIP_D_TOKEN_PLACEMENT": "x", NAME: "0"})
    with caplog.at_level(logging.WARNING):
        assert CS.on(NAME, True) is False
        CS.value(NAME)
    said = [r.getMessage() for r in caplog.records if "not taken" in r.getMessage()]
    assert len(said) == 1 and "FLLIPER_PDFLIP_D_TOKEN_PLACEMENT" in said[0]
    with pytest.raises(KeyError):
        CS.value("FLLIPER_PDFLIP_D_TOKEN_PLACEMENT")


def test_a_change_of_the_answer_is_said_once(file, caplog):
    with caplog.at_level(logging.INFO):
        for obj in ({NAME: "0"}, {NAME: "0", "label": "again"}, {NAME: "1"}):
            _write(file, obj)
            CS.value(NAME), CS.value(NAME)
    said = [r.getMessage() for r in caplog.records if CS.MARK in r.getMessage() and NAME in r.getMessage()]
    assert len(said) == 2 and "=0 " in said[0] and "=1 " in said[1]


def test_own_path_and_no_file_at_all(file, tmp_path, monkeypatch):
    _write(file, {NAME: "0"})
    monkeypatch.setenv(CS.FILE_ENV, "")
    assert CS.on(NAME, True) is True          # an empty name = no file, although one lies in the folder
    other = tmp_path / "elsewhere.json"
    _write(other, {NAME: "0"})
    monkeypatch.setenv(CS.FILE_ENV, str(other))
    assert CS.on(NAME, True) is False


def test_the_27b_runs_the_lookahead_on_both_groups(file, monkeypatch):
    monkeypatch.setenv(FM.FORM_ENV, _form("qwen27b"))
    assert DL.lookahead_on("P") is True
    assert DL.lookahead_on("D") is True
    _write(file, {DL.SWITCH_D: "0"})          # the decode group's sleep has the pause beside the next deposit instead
    assert DL.lookahead_on("D") is False and DL.lookahead_on("P") is True
    _write(file, {})
    monkeypatch.setenv(NAME, "0")
    assert DL.lookahead_on("P") is False
    monkeypatch.delenv(NAME)
    _write(file, {NAME: "0"})
    assert DL.lookahead_on("P") is False
    assert DL.lookahead_on("D") is False
    _write(file, {NAME: "1"})
    assert DL.lookahead_on("P") is True
    assert DL.lookahead_on("D") is True


def test_only_the_27b_states_it_for_its_decode_group(file, monkeypatch):
    monkeypatch.setenv(FM.FORM_ENV, _form("nextflash"))
    assert DL.lookahead_on("P") is True and DL.lookahead_on("D") is False


def test_a_leg_asks_once(file, monkeypatch):
    """A leg that began with the lanes ahead ends with them, whatever the file says meanwhile."""
    from flliper.srt.managers.scheduler_components.weight_updater import SchedulerWeightUpdaterManager as M

    asked = []
    real = CS.value
    monkeypatch.setattr(CS, "value", lambda name: asked.append(name) or real(name))
    stub = SimpleNamespace(_pdflip_group_name=lambda: "P", _pdflip_xchg_deposit_pair_lanes=lambda flip: ([], set()), _pdflip_device_index=lambda: -1)
    _write(file, {NAME: "1"})
    with M._pdflip_h111b_scope.__get__(stub)(SimpleNamespace(epoch=None), ["weights_0", "weights_1"]) as look:
        assert look is None                   # no lane between cards on this rank
    assert asked == [NAME]


def test_the_own_value_is_the_one_the_registry_gives(file, monkeypatch):
    assert bool(envs.FLLIPER_PDFLIP_DEPOSIT_LANE_LOOKAHEAD.get()) is False
    monkeypatch.setenv(FM.FORM_ENV, _form("nextflash"))
    assert DL.lookahead_on("P") is True
