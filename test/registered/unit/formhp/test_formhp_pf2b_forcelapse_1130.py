# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-forcelapse-1130 (409): a FORCE named by the switch file is a test's force and ends by itself.

30.11.: a measuring tool set FLLIPER_FORMHP_PF2B_FORCE_FIRST_N=5000, the server crashed under it, the tool died
without putting the file back, and the file outlived two boots: 20 forced episodes nobody asked for, 15 real requests ABORTED
("WIDE-REFUSED rows=63424 ... requests=1 aborted"), one more crash. The file's force now counts as 0 when the file is older
than the process (another boot's), older than its lifetime, or past its own ``valid_until`` -- the other switches of the file stand."""
import json
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.srt import formhp_pf2b_switches as SW
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

F, A = SW.FORCE_KEY, SW.PREFIX + "PIECE_ROWS"
REAL_START = SW._proc_start
T0 = 1_000_000.0            # this process's start in the test's clock


@pytest.fixture()
def sw(tmp_path, monkeypatch):
    f = tmp_path / "switches.json"
    monkeypatch.setenv(SW.FILE_ENV, str(f))
    monkeypatch.setenv(F, "60")                 # the start chain's boot value
    monkeypatch.setenv(A, "16384")
    monkeypatch.delenv(SW.FORCE_LAPSE_ENV, raising=False)
    monkeypatch.delenv(SW.FORCE_TTL_ENV, raising=False)
    SW.reset_for_tests()
    monkeypatch.setattr(SW, "_proc_start", lambda: T0)
    clock = {"t": T0 + 100.0}
    monkeypatch.setattr(SW, "_now", lambda: clock["t"])
    yield f, clock
    SW.reset_for_tests()


def _write(f, obj, mtime):
    f.write_text(json.dumps(obj))
    os.utime(f, (mtime, mtime))


def test_409_a_force_written_in_this_boot_stands(sw):
    f, clock = sw
    _write(f, {F: "5000", A: "24576"}, T0 + 90.0)
    assert SW.apply("t") == {F: "5000", A: "24576"} and os.environ[F] == "5000"
    assert SW.apply("t") == {}, "the same file, the force still alive: applied once"


def test_409_the_force_of_another_boot_counts_as_zero_the_other_switches_stand(sw, caplog):
    """The state of 30.11.: the file, a process started after it."""
    f, clock = sw
    _write(f, {F: "5000", A: "24576", SW.PREFIX + "HOST_WIDE": "8"}, T0 - 142.0)
    with caplog.at_level("WARNING"):
        ch = SW.apply("poll")
    assert os.environ[F] == "0" and ch[F] == "0", "not 5000, and not the chain's 60 either: the file names the switch, its force has ended"
    assert os.environ[A] == "24576" and os.environ[SW.PREFIX + "HOST_WIDE"] == "8"
    assert "FORCE NOT TAKEN" in caplog.text and "142 s before this process started" in caplog.text and "FORCE_FIRST_N=5000" in caplog.text
    assert SW.apply("poll") == {}, "one line, not one per poll"
    _write(f, {F: "5000", A: "24576"}, T0 + 100.0)                  # the tool writes it again in this boot: the force is taken
    assert SW.apply("poll")[F] == "5000" and os.environ[F] == "5000"


def test_409_a_zero_or_no_force_in_an_old_file_is_no_lapse(sw, caplog):
    f, clock = sw
    _write(f, {F: "0", A: "24576"}, T0 - 5000.0)                     # the operating file: older than the boot, no force
    with caplog.at_level("WARNING"):
        assert SW.apply("poll") == {F: "0", A: "24576"}
    assert "FORCE NOT TAKEN" not in caplog.text
    _write(f, {A: "8192"}, T0 - 4000.0)                              # the force no longer named: the boot value
    assert SW.apply("poll") == {F: None, A: "8192"} and os.environ[F] == "60"


def test_409_the_force_lapses_by_itself_after_its_lifetime(sw, caplog):
    """The tool died, the server did not restart: without this the force stood until somebody looked."""
    f, clock = sw
    _write(f, {F: "5000"}, T0 + 100.0)
    assert SW.apply("poll") == {F: "5000"}
    clock["t"] = T0 + 100.0 + SW.FORCE_TTL_DEFAULT_S - 1.0
    assert SW.apply("poll") == {} and os.environ[F] == "5000"
    clock["t"] = T0 + 100.0 + SW.FORCE_TTL_DEFAULT_S + 1.0
    with caplog.at_level("WARNING"):
        assert SW.apply("poll") == {F: "0"}, "the same file, applied again the moment its force ends"
    assert os.environ[F] == "0" and "FORCE NOT TAKEN" in caplog.text and "a force lives 1800 s" in caplog.text
    assert SW.apply("poll") == {}


def test_409_the_files_own_end_and_the_lifetime_switch(sw, monkeypatch):
    f, clock = sw
    _write(f, {F: "5000", SW.UNTIL_KEY: T0 + 400.0}, T0 + 100.0)
    assert SW.apply("poll") == {F: "5000"}, "valid_until is the file's own key: not named as refused, not a switch"
    assert SW.UNTIL_KEY not in os.environ
    clock["t"] = T0 + 401.0
    assert SW.apply("poll") == {F: "0"}
    monkeypatch.setenv(SW.FORCE_TTL_ENV, "0")                        # no lifetime: only the boot rule and valid_until end a force
    _write(f, {F: "7"}, T0 + 100.0)
    clock["t"] = T0 + 10 ** 6
    assert SW.apply("poll") == {F: "7"} and SW.force_lapse((T0 + 100.0, 1), {F: "7"}) == ""


def test_409_the_switch_gives_the_behaviour_of_before(sw, monkeypatch):
    f, clock = sw
    monkeypatch.setenv(SW.FORCE_LAPSE_ENV, "0")
    _write(f, {F: "5000"}, T0 - 142.0)
    assert SW.apply("poll") == {F: "5000"} and os.environ[F] == "5000"


def test_409_the_file_gone_gives_the_boot_value_and_the_start_time_is_read(sw, monkeypatch):
    f, clock = sw
    _write(f, {F: "5000"}, T0 - 142.0)
    assert SW.apply("poll") == {F: "0"}
    f.unlink()
    assert SW.apply("poll") == {F: None} and os.environ[F] == "60", "no file: the chain's value -- the chain's business"
    SW._ST.pop("t0", None)
    t = REAL_START()
    assert 0.0 <= SW._IMPORT_T - t < 30 * 86400.0 and REAL_START() == t, "the process's start: not later than the import, read once"
