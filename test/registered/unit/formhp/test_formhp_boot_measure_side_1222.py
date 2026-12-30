# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1222 (v100): the boot measure's file is read and written by the tree's side thread, not by the scheduler between a pass and its first token.

c11's log at 40-80k: 41 ms after the pass when the turn's row count was new to the store, 27 when it was not; the store holds 2 000 row counts (310 KB), so nearly every
real turn is new. Pinned: the scheduler's thread touches no file, many new sizes make one write, a reader of this process sees what was collected, an earlier boot's
higher worst stays, a write that fails loses nothing, and without the side thread the caller writes as before."""
import json
import logging
import os
import threading
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_boot_measure as B  # noqa: E402
from flliper.srt import formhp_round_side as RS  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=15, suite="base-a-test-cpu")
MIB = 1 << 20


@pytest.fixture
def store(monkeypatch, tmp_path):
    path = str(tmp_path / "m.json")
    monkeypatch.setenv("FLLIPER_FORMHP_BOOT_MEASURE_FILE", path)
    monkeypatch.setattr(B, "WRITE_AFTER_S", 0.05)
    monkeypatch.setattr(RS, "_on", True)
    B._SEEN_MAX.clear(), B._PEND.clear()
    B.arm("k", chunk_rows=8192, boot="b1", model="m", card_total_mib=32607)
    yield path
    RS.unregister(B.JOB)
    B._ACTIVE.clear(), B._SEEN_MAX.clear(), B._PEND.clear()


def chunk(rows, transient, cache):
    return B.on_chunk(rows, peak_alloc=(1000 + transient) * MIB, start_alloc=1000 * MIB, peak_reserved=(1000 + transient + cache) * MIB)


def rows_of(path):
    return json.load(open(path))["k"]["rows"] if os.path.exists(path) else {}


def wait(cond, s=5.0):
    end = time.monotonic() + s
    while not cond() and time.monotonic() < end:
        time.sleep(0.005)
    return cond()


def test_the_schedulers_thread_touches_no_file_and_many_sizes_make_one_write(store, monkeypatch, caplog):
    who = []
    load, replace = B._load, B.os.replace
    monkeypatch.setattr(B, "_load", lambda p: who.append(("read", threading.get_ident())) or load(p))
    monkeypatch.setattr(B.os, "replace", lambda a, b: who.append(("write", threading.get_ident())) or replace(a, b))
    monkeypatch.setattr(B, "WRITE_AFTER_S", 0.3)
    with caplog.at_level(logging.INFO):
        assert chunk(100, 10, 20)                                                  # the job's first look may write this one alone
        for r in range(101, 160):
            assert chunk(r, 10, 20) and chunk(r, 10, 20) is None                   # the same again: known
            time.sleep(0.003)                                                      # one after the other, as turns come
        assert wait(lambda: len(rows_of(store)) == 60)
    assert who and all(t != threading.get_ident() for _w, t in who)
    assert sum(w == "write" for w, _t in who) <= 4                                 # not 60: they wait for each other
    assert rows_of(store)["159"] == {**rows_of(store)["159"], "transient_mib": 10.0, "cache_mib": 20.0, "boot": "b1"}
    assert wait(lambda: sum("recorded key=k rows=" in r.getMessage() for r in caplog.records) == 60)      # (said behind the write)


def test_a_reader_of_this_process_does_not_wait_for_the_side_thread(store, monkeypatch):
    monkeypatch.setattr(B, "WRITE_AFTER_S", 60.0)
    chunk(2048, 300, 500)
    chunk(4096, 500, 500)
    m = B.lookup("k", 8192)
    assert m.transient_mib == pytest.approx(900.0) and B.post_mib("k", 4096)[0] == pytest.approx(1000.0)


def test_an_earlier_boots_higher_worst_stays_and_is_known_from_then_on(store):
    json.dump({"k": {"rows": {"500": {"transient_mib": 90.0, "cache_mib": 10.0, "boot": "b0", "t": 1}}, "model": "m", "card_total_mib": 1}, "other": {"rows": {}}}, open(store, "w"))
    chunk(500, 80, 9)
    B.flush()
    assert rows_of(store)["500"]["boot"] == "b0" and B._SEEN_MAX[(store, "k", 500)] == (90.0, 10.0) and chunk(500, 85, 10) is None
    chunk(500, 80, 30)                                                             # one of the two is new
    B.flush()
    assert (rows_of(store)["500"]["transient_mib"], rows_of(store)["500"]["cache_mib"], rows_of(store)["500"]["boot"]) == (90.0, 30.0, "b1")
    assert "other" in json.load(open(store))


def test_a_write_that_fails_loses_nothing(store, monkeypatch, caplog):
    monkeypatch.setattr(B, "_side_job", lambda: True)                              # the test is the side thread
    real = B.os.replace
    monkeypatch.setattr(B.os, "replace", lambda a, b: (_ for _ in ()).throw(OSError("disk full")))
    chunk(700, 10, 20)
    assert B.flush() == [] and "disk full" in caplog.text and (store, "k", 700) in B._PEND
    chunk(700, 15, 20)                                                             # a newer worst meanwhile
    monkeypatch.setattr(B.os, "replace", real)
    assert B.flush() == [(store, "k", 700)] and rows_of(store)["700"]["transient_mib"] == 15.0 and not B._PEND


def test_without_the_side_thread_the_caller_writes(store, monkeypatch):
    monkeypatch.setattr(RS, "_on", False)
    chunk(300, 1, 2)
    assert rows_of(store)["300"]["cache_mib"] == 2.0 and (RS._W[0] is None or B.JOB not in RS._W[0].jobs)


def test_record_says_whether_the_store_changed(store):
    assert B.record("k", 64, 5.0, 5.0) is True and B.record("k", 64, 5.0, 4.0) is False
    B._SEEN_MAX.clear()                                                            # another process: it has to look
    assert B.record("k", 64, 5.0, 5.0) is False and B.record("k", 64, 5.0, 6.0) is True


def test_the_callers_part_is_short(store):
    """310 KB in the store, as in operation: what the scheduler pays for a new row count (read + write there cost 11-14 ms)."""
    json.dump({"k": {"rows": {str(r): {"transient_mib": 1.5, "cache_mib": 2.5, "boot": "boot_nemochonk_formb5_v100_0b97331263_x", "t": 1766400000} for r in range(1, 2300)},
                     "model": "m", "card_total_mib": 32607}}, open(store, "w"), indent=1, sort_keys=True)
    chunk(1, 9, 9)
    wait(lambda: not B._PEND)
    cost = []
    for r in range(3000, 3040):
        t = time.perf_counter()
        chunk(r, 9, 9)
        cost.append((time.perf_counter() - t) * 1e3)
    assert sorted(cost)[len(cost) // 2] < 1.0 and wait(lambda: "3039" in rows_of(store))
