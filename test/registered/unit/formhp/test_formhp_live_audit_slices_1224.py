# SPDX-License-Identifier: Apache-2.0
"""FORMHP-LIVE-AUDIT, one home at a time (qwen-1224).

In one go the audit of the live experts read 48 homes for 475 to 998 ms, and the exchange planned nothing meanwhile. Now the bytes from host storage are fetched before, the exchange stands while ONE slot is read, the
comparison comes behind; and every live expert of the 5090 is looked at once in half an hour. Real are the audit, its thread and the gates of the driver; one test compares real homes (the bench of the audit's first
tests, a minute on a CPU), the others say what a comparison found."""
from __future__ import annotations

import os
import sys
import threading
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

np = pytest.importorskip("numpy")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flliper.srt.layers.moe import formhp_live_audit as LA  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=70, suite="base-a-test-cpu")

#: 3 homes on the host card, 2 on each partner, 2 on the CPU
TIERS = [0, 0, 0, 1, 1, 2, 2, 3, 3]


def wait(what, s=20.0):
    end = time.monotonic() + s
    while not what() and time.monotonic() < end:
        time.sleep(0.0005)
    assert what()


@pytest.fixture
def bench(monkeypatch):
    for k in ("_SLICE", "_S", "_N", "_SWEEP_MIN"):
        monkeypatch.delenv("FLLIPER_FORMHP_LIVE_AUDIT" + k, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_LIVE_AUDIT_BOOT_N", "3")
    tier_of = np.array([TIERS])
    tables = types.SimpleNamespace(tier_of=tier_of, slot_of=np.arange(9).reshape(1, 9), cpu_row=np.where(tier_of == 3, np.arange(9) - 7, -1))
    drv = types.SimpleNamespace(executor=types.SimpleNamespace(tables=tables), mover=types.SimpleNamespace(device="cpu"), live_map=types.SimpleNamespace(version=0), state="idle", IDLE="idle", disabled=None,
                                _done=threading.Event(), _audit_busy=False)
    drv._done.set()
    aud = LA.LiveAudit(drv, object())
    aud._like = lambda t, l, home: None
    aud._store = lambda like, l, e: (("bytes of", l, e), (1.0, 1.0, 1.0))
    aud._compare = lambda t, l, e, home, ref=None, later=False: ("equal", "")
    yield drv, aud
    if aud._work is not None:
        aud._work.put("end")


def boundary(aud, late=60.0):
    """One round boundary of the scheduler, ``late`` seconds behind the clock, when the audit's thread has nothing in hand. -> did the exchange stand for a home?"""
    if aud.open is not None:
        wait(lambda: aud.open is None or aud.open["ready"] is not None)
        if aud.open is None:
            return False
    n = aud.open["slices"] if aud.open is not None else 0
    o = aud.open
    stood = aud.maybe_start(now=time.monotonic() + late)
    if stood:
        wait(lambda: o["slices"] > n or aud.open is None)
        assert not aud.busy
    return stood


def through(aud, most=200):
    """Boundaries until the open audit is over. -> how many homes the exchange stood for"""
    n, k = aud.audits, 0
    aud.hours = getattr(aud, "hours", 0) + 1                                      # an hour behind the one before: due
    assert aud.open is None and not aud.maybe_start(now=time.monotonic() + 3600 * aud.hours) and aud.open is not None
    while aud.audits == n or aud.open is not None:
        k += bool(boundary(aud))
        assert k < most
        if aud.open is not None:
            wait(lambda: aud.open is None or aud.open["ready"] is not None)
    return k


def test_the_exchange_stands_for_one_read_only(bench, caplog):
    drv, aud = bench
    caplog.set_level("INFO")
    did = []
    store = aud._store
    aud._store = lambda *a: did.append(("host storage", drv._audit_busy)) or store(*a)
    aud._compare = lambda t, l, e, home, ref=None, later=False: did.append((f"read {t}", drv._audit_busy)) or (lambda: did.append(("compared", drv._audit_busy)) or ("equal", ""), "")
    assert through(aud) == 9
    reads = [x for x in did if x[0].startswith("read")]
    assert all(busy for _w, busy in reads) and not any(busy for w, busy in did if not w.startswith("read")), "host storage and the comparison need nobody to stand"
    assert [w for w, _ in reads[:4]] == ["read 0", "read 1", "read 2", "read 3"], "the tiers in turn"
    assert [w for w, _ in did[:4]] == ["host storage", "read 0", "compared", "host storage"], "the next home's bytes are fetched at once"
    line, = [r.getMessage() for r in caplog.records if "FORMHP-LIVE-AUDIT audit=1 " in r.getMessage()]
    assert "host=3/0/0 peer1=2/0/0 peer2=2/0/0 cpu=2/0/0 findings=0" in line and "9 times; round through the 5090: 3 of 3" in line
    assert not aud.maybe_start(now=time.monotonic()) and aud.open is None, "the next audit is due after its period"


def test_every_home_comes_once_in_a_round(bench, monkeypatch):
    drv, aud = bench
    monkeypatch.setenv("FLLIPER_FORMHP_LIVE_AUDIT_BOOT_N", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_LIVE_AUDIT_N", "1")
    seen = []
    aud._compare = lambda t, l, e, home, ref=None, later=False: seen.append((t, e, home)) or ("equal", "")
    for _ in range(6):
        assert through(aud) == 4
    host = [e for t, e, _h in seen if t == 0]
    assert sorted(host[:3]) == sorted(host[3:]) == [0, 1, 2], "each once, then each again"
    assert all(h == (e - 7 if t == 3 else e) for t, e, h in seen)


@pytest.mark.parametrize("homes, tier, boot, env, want", [
    (5504, 0, False, "", 92), (13292, 1, False, "", 56), (5504, 0, True, "", 92), (300, 0, False, "", 5), (3, 0, False, "", 2), (1, 0, False, "", 1), (0, 3, False, "", 0), (100, 0, True, "", 16),
    (5504, 0, False, "60,60", 46), (5504, 0, False, "0", 2), (5504, 1, False, "30,0", 2), (5504, 0, False, "nonsense", 92),
])
def test_how_many_an_audit_takes(monkeypatch, homes, tier, boot, env, want):
    for k in ("_S", "_N", "_BOOT_N"):
        monkeypatch.delenv("FLLIPER_FORMHP_LIVE_AUDIT" + k, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_LIVE_AUDIT_SWEEP_MIN", env)
    assert LA.homes_an_audit(tier, homes, boot) == want


def test_an_expert_that_moved_on_is_not_read(bench):
    drv, aud = bench
    read = []
    aud._compare = lambda t, l, e, home, ref=None, later=False: read.append(e) or ("equal", "")
    assert not aud.maybe_start(now=time.monotonic() + 60)
    wait(lambda: aud.open["ready"] is not None)
    gone = aud.open["ready"][3]
    drv.executor.tables.tier_of[0, gone] = 3                                      # it went to the CPU while its bytes were fetched
    assert not aud.maybe_start(now=time.monotonic() + 60) and not drv._audit_busy and not read
    assert boundary(aud) and read and read[0] != gone


def test_the_exchange_stands_a_tenth_of_the_time_at_the_most(bench):
    _drv, aud = bench
    aud._compare = lambda *a, **k: time.sleep(0.02) or ("equal", "")
    assert not aud.maybe_start(now=time.monotonic() + 60)
    assert boundary(aud, late=0.0)
    wait(lambda: aud.open["ready"] is not None)
    assert not aud.maybe_start(now=time.monotonic()) and not aud.maybe_start(now=time.monotonic() + 0.1)
    assert boundary(aud, late=0.4)


def test_a_map_that_moves_costs_one_home(bench):
    drv, aud = bench
    n = []

    def compare(t, l, e, home, ref=None, later=False):
        n.append(t)
        if len(n) in (2, 7):
            drv.live_map.version += 1                                             # a loan while the home is read
            return "differ", "bytes of another expert"
        return "equal", ""

    aud._compare = compare
    assert through(aud) == 11 and aud.last["map_moved"] is False and aud.last["findings"] == []
    assert {k: x["checked"] for k, x in aud.last["res"].items()} == {"host": 3, "peer1": 2, "peer2": 2, "cpu": 2}, "others in the place of the two"


def test_a_map_that_never_stands_ends_the_audit(bench, caplog):
    drv, aud = bench
    caplog.set_level("INFO")

    def compare(*_a, **_k):
        drv.live_map.version += 1
        return "differ", "bytes of another expert"

    aud._compare = compare
    assert through(aud) == LA.SLICE_LOST and aud.last["map_moved"] is True and "map_moved=1" in caplog.text and "FINDING" not in caplog.text


def test_it_waits_while_the_exchange_works(bench):
    drv, aud = bench
    assert not aud.maybe_start(now=time.monotonic() + 60) and boundary(aud)
    wait(lambda: aud.open["ready"] is not None)
    for busy in ({"state": "staging_down"}, {"_done": threading.Event()}):
        old = {k: getattr(drv, k) for k in busy}
        drv.__dict__.update(busy)
        assert not aud.maybe_start(now=time.monotonic() + 60) and aud.open["slices"] == 1
        drv.__dict__.update(old)
    assert boundary(aud) and aud.open["slices"] == 2


@pytest.mark.parametrize("where", ["_store", "_read"])
def test_what_fails_lets_go(bench, caplog, where):
    drv, aud = bench
    setattr(aud, where, lambda *a, **k: 1 / 0)
    aud.maybe_start(now=time.monotonic() + 60)
    if where == "_read":
        wait(lambda: aud.open["ready"] is not None)
        assert aud.maybe_start(now=time.monotonic() + 60)
    wait(lambda: aud.open is None and not aud.busy and "failed: ZeroDivisionError" in caplog.text)             # (its thread lets go first and says why behind that)
    assert drv._audit_busy is False
    del aud.__dict__[where]
    aud._compare = lambda *a, **k: ("equal", "")
    aud._store = lambda *a: ((), (1.0, 1.0, 1.0))
    assert through(aud) == 9, "and the next one runs"


@pytest.fixture
def rescue(monkeypatch):
    from flliper.srt.layers.moe import formhp_nan_response as nr

    asked = []
    monkeypatch.setattr(nr, "confirmed", lambda l, e, t, home, why: asked.append((l, e, t, home)))
    return asked


def test_a_wrong_expert_is_confirmed_at_once_and_its_neighbours_come_first(bench, rescue, caplog):
    """Same layer, same exchange -- now, not half an hour later."""
    drv, aud = bench
    drv._recent_moves = [(0, 7, 3, 0, 11), (0, 2, 0, 2, 12), (0, 5, 2, 5, 12), (0, 8, 3, 1, 12), (0, 6, 1, 6, 12), (0, 0, 0, 0, 13)]   # 2 came with 5 and 8; 6 has moved on since (it lives on tier 2)
    aud.round, aud.round_of = {0: [1, 0, 2]}, {0: 3}                              # expert 2 is the round's first
    seen = []
    aud._compare = lambda t, l, e, home, ref=None, later=False: seen.append((t, e)) or (("differ", "garbage") if e == 2 else ("equal", ""))
    n = through(aud)
    assert seen[:2] == [(0, 2), (0, 2)] and rescue == [(0, 2, 0, 2)], "twice in a row: confirmed, and once"
    assert set(seen[2:6]) == {(2, 5), (3, 8), (0, 0), (0, 1)}, "with the same exchange, in the same layer on the same card; not who has moved on"
    assert n == 9 + 1 + 4 and aud.last["res"]["host"]["differ"] == 2 and "4 expert(s) that came with the same exchange as layer 0 expert 2 (exchange 12)" in caplog.text


def test_a_false_alarm_is_not_rescued(bench, rescue):
    drv, aud = bench
    aud.round, aud.round_of = {0: [1, 0, 2]}, {0: 3}
    first = [1]
    aud._compare = lambda t, l, e, home, ref=None, later=False: ("differ", "read while it was written") if e == 2 and first and first.pop() else ("equal", "")
    assert through(aud) == 9 + 1 + 2 and rescue == [] and aud.last["res"]["host"]["differ"] == 1


def test_a_layer_full_of_garbage_ends(bench, rescue):
    drv, aud = bench
    drv._recent_moves = [(0, e, t, 0, 5) for e, t in enumerate(TIERS)]
    aud._compare = lambda t, l, e, home, ref=None, later=False: ("differ", "garbage")
    through(aud)
    assert sorted(set(rescue)) == [(0, e, t, e - 7 if t == 3 else e) for e, t in enumerate(TIERS)], "every one confirmed, and the audit is over"


def test_a_scale_that_is_no_number_needs_no_second_look(bench, rescue):
    drv, aud = bench
    aud.round, aud.round_of = {0: [1, 0, 2]}, {0: 3}
    seen = []
    aud._compare = lambda t, l, e, home, ref=None, later=False: seen.append(e) or (("nonfinite", "nan") if e == 2 else ("equal", ""))
    through(aud)
    assert seen[0] == 2 and seen[1] != 2 and rescue[0] == (0, 2, 0, 2)


def test_a_record_host_storage_does_not_have_is_skipped(bench):
    _drv, aud = bench
    aud._store = lambda like, l, e: None if e in (0, 4) else ((), (1.0, 1.0, 1.0))
    assert through(aud) == 7 and aud.last["res"]["host"] == {"checked": 2, "differ": 0, "skipped": 1} and aud.last["res"]["peer1"]["skipped"] == 1


def test_a_slots_bytes_are_taken_first_and_compared_when_asked():
    """The comparison itself (``_compare``): what the exchange stands for is the taking of the slot's bytes."""
    torch = pytest.importorskip("torch")
    row = lambda x: types.SimpleNamespace(gu=torch.full((4,), x, dtype=torch.uint8), down=torch.full((4,), x, dtype=torch.uint8))  # noqa: E731
    taken = []

    def slots_into_rows(groups, dsts, defer):
        taken.append(groups)
        dsts[0].gu.fill_(7), dsts[0].down.fill_(7)
        return [(1.0, 1.0, 1.0)]

    drv = types.SimpleNamespace(store=types.SimpleNamespace(cpu={0: [row(0)]}, host=types.SimpleNamespace(blocks={0: "the 5090's block"})), mover=types.SimpleNamespace(slots_into_rows=slots_into_rows))
    aud, ref = LA.LiveAudit(drv, object()), (row(7), (1.0, 1.0, 1.0))
    judge, _ = aud._compare(0, 0, 3, 5, ref=ref, later=True)
    assert callable(judge) and taken == [[("the 5090's block", [5])]]
    assert judge() == ("equal", "")
    ref[0].gu[2] = 9
    assert judge()[0] == "differ" == aud._compare(0, 0, 3, 5, ref=ref)[0]


def test_in_one_go_as_before(bench, monkeypatch):
    drv, aud = bench
    monkeypatch.setenv("FLLIPER_FORMHP_LIVE_AUDIT_SLICE", "0")
    assert aud.maybe_start(now=time.monotonic() + 60)
    wait(lambda: not aud.busy)
    assert aud.audits == 1 and aud.last["res"]["host"]["checked"] == 3 and aud._work is None


def test_it_waits_by_name_while_a_graph_is_recorded(bench):
    from flliper.srt.formhp_capture_gate import CAPTURE_GATE

    _drv, aud = bench
    assert not aud.maybe_start(now=time.monotonic() + 60)
    wait(lambda: aud.open["ready"] is not None)
    with CAPTURE_GATE.capture():
        assert aud.maybe_start(now=time.monotonic() + 60)
        time.sleep(0.3)
        assert aud.busy and aud.open["slices"] == 0
        assert any(w == "live_audit" for w, _t, _c, _ms in CAPTURE_GATE.named()), CAPTURE_GATE.named()
    wait(lambda: not aud.busy and aud.open["slices"] == 1)


def test_it_finds_what_the_audit_in_one_go_finds(monkeypatch, caplog):
    """Real homes, real landings: garbage in one slot of a partner and in one CPU row."""
    import test_formhp_e1fix_1103 as E

    monkeypatch.delenv("FLLIPER_FORMHP_LIVE_AUDIT_SLICE", raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_LIVE_AUDIT_BOOT_N", "3")
    drv, aud, peers = E._audit_driver()
    peers[0][0].w13[4].view(E.torch.uint8).reshape(-1)[5] ^= 0x01
    drv.store.cpu[0][0].gu.view(E.torch.uint8).reshape(-1)[9] ^= 0x01
    assert through(aud) == 9 + 2 + 2                                              # each of the two once more, and each one's neighbour on its card
    res = aud.last["res"]
    assert res["host"] == {"checked": 3, "differ": 0, "skipped": 0} and res["peer1"]["differ"] >= 2 and res["cpu"]["differ"] >= 2 and res["peer2"]["differ"] == 0
    assert "FINDING peer1 layer=0 expert=4 home=4 differ" in caplog.text and "CONFIRMED tier=1 layer=0 expert=4 home=4" in caplog.text and "CONFIRMED tier=3 layer=0 expert=7 home=0" in caplog.text
    aud._work.put("end")
