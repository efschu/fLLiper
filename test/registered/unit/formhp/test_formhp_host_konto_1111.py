# SPDX-License-Identifier: Apache-2.0
"""formhp-hostkonto-1111 (FORMHP-HOSTKONTO, Baustelle Hauptverteiler Host-RAM, Stueck 4/4): the HOST sub-account of the
Hauptverteiler -- bookings are NEVER refused, room is made first through givers by ascending benefit, and every relief event
fires the listeners (the refused KV grow's retry). CPU only; avail_fn/clock are seams, /proc is never read here.

Pinned:
  * enough MemAvailable: book posts, no giver is asked; the line names post total, account total, MemAvailable; negatives return;
  * too little avail: givers are asked ASCENDING benefit, the ask is capped at the need (no giver after coverage), ``exclude``
    skips a name; the SAME booking stands anyway (granted True always, shortfall named in a WARN -- never a no);
  * a raising giver is skipped-with-WARN and the next one still runs; unreadable avail (None): no givers, no exception;
  * relief events fire listeners (negative booking, bytes given); listeners never raise through;
  * hostkv wiring: ensure_rows books BEFORE the driver create, refuses book back, a trim releases; the default room seam
    asks the account's giveers; give_prefetch gives only ABOVE level_rows;
  * note_l2_arena books the DIFFERENCE on a repeated path; kv_stream_host_gib with the staged form books boot rows only,
    without it the whole copy; kv_host_prefetch registers once;
  * switch FLLIPER_FORMHP_HOST_KONTO=0: book does nothing and asks nothing; Hauptverteiler.host is the account and brief()
    carries " host:...G".
"""

from __future__ import annotations

import os
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402  # isort:skip
import torch  # noqa: E402

from flliper.srt import formhp_host_konto as HK  # noqa: E402
from flliper.srt import formhp_hostkv as hk  # noqa: E402
from flliper.srt import formhp_kvstream as ks  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

from test_formhp_hostkv_stage_1111 import FakeDriver  # noqa: E402

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

MIB = HK.MIB
G = 2 * 1024 * 1024


def _konto(avail: int = 1000 * MIB, floor: int = 10 * MIB):
    HK.reset_for_tests()
    hk.reset_for_tests()
    hk.set_worker_inline(True)
    return HK.HostKonto(avail_fn=lambda: avail, floor_bytes=floor, clock=lambda: 1.0)


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.delenv(HK.ENV, raising=False)
    monkeypatch.delenv(hk.ENV, raising=False)
    HK.reset_for_tests()
    hk.reset_for_tests()
    hk.set_worker_inline(True)
    yield
    HK.reset_for_tests()
    hk.reset_for_tests()


# ---------------------------------------------------------------- a) plain bookings
def test_book_with_room_never_calls_givers():
    k = _konto()
    asked = []
    k.register_giver("g1", lambda need: asked.append(need) or 0, 1.0)
    r = k.book("kv_host", 5 * MIB, "grow")
    assert r.granted and r.freed == 0 and r.shortfall == 0 and r.avail == 1000 * MIB
    assert asked == []
    assert k.posts == {"kv_host": 5 * MIB} and k.total() == 5 * MIB
    ln = HK.LINES[-1]
    assert ln.startswith("FORMHP-HOSTKONTO book kv_host +5.00 MiB") and "post total 5.00 MiB" in ln \
        and "account total 5.00 MiB" in ln and "MemAvailable 1000.00 MiB" in ln and "why=grow" in ln
    r2 = k.book("kv_host", -2 * MIB, "trim")            # a return, not a refusal
    assert k.posts["kv_host"] == 3 * MIB and r2.granted and r2.freed == 0
    assert "release kv_host -2.00 MiB" in HK.LINES[-1]


# ---------------------------------------------------------------- b) giver order, exclude, cap
def test_givers_run_ascending_benefit_excluding_and_capped():
    k = _konto(avail=8 * MIB, floor=10 * MIB)           # book 5 -> need = 5 + 10 - 8 = 7 MiB
    order = []

    def mk(name, give):
        def fn(need):
            order.append((name, int(need)))
            return give * MIB
        return fn

    k.register_giver("tail", mk("tail", 99), 5.0)       # last by benefit: never asked after coverage
    k.register_giver("high", mk("high", 9), 3.0)
    k.register_giver("low", mk("low", 4), 1.0)
    k.register_giver("mid", mk("mid", 5), 2.0)
    r = k.book("kv_host", 5 * MIB, "why")
    assert [o[0] for o in order] == ["low", "mid"]      # ascending benefit; HIGH/tail are never asked after coverage
    assert order[0][1] == 7 * MIB and order[1][1] == 3 * MIB   # the second sees only the REMAINDER
    assert r.freed == 9 * MIB and r.shortfall == 0 and granted_ok(r)
    assert any("give low need 7.00 MiB freed 4.00 MiB (benefit 1)" in l for l in HK.LINES)
    assert [g.calls for g in k.givers if g.name in ("high", "tail")] == [0, 0]   # not asked: coverage, then the loop break


def granted_ok(r):
    return r.granted is True


def test_exclude_skips_a_name():
    k = _konto(avail=8 * MIB, floor=10 * MIB)
    order = []
    k.register_giver("other", lambda need: order.append("other") or 4 * MIB, 1.0)
    k.register_giver("mine", lambda need: order.append("mine") or 9 * MIB, 2.0)
    r = k.book("mine", 5 * MIB, "retry")                 # the post's own name is excluded from the ask
    assert order == ["other"]                            # "mine" excluded, "other" still asked
    assert r.freed == 4 * MIB and r.shortfall == 3 * MIB


# ---------------------------------------------------------------- c) never a no, error isolation, unreadable avail
def test_all_givers_zero_still_books_with_named_shortfall():
    k = _konto(avail=8 * MIB, floor=10 * MIB)
    k.register_giver("a", lambda need: 0, 1.0)
    k.register_giver("b", lambda need: 0, 2.0)
    r = k.book("kv_host", 5 * MIB, "why")
    assert r.granted is True and r.shortfall > 0 and k.posts["kv_host"] == 5 * MIB
    assert any("above the floor after every giver -- booked anyway" in l for l in HK.LINES)
    assert k.snapshot()["shortfalls"] == 1


def test_raising_giver_is_skipped_the_next_still_runs():
    k = _konto(avail=8 * MIB, floor=10 * MIB)

    def boom(need):
        raise RuntimeError("arena gone")

    k.register_giver("boom", boom, 1.0)
    k.register_giver("good", lambda need: 6 * MIB, 2.0)
    r = k.book("kv_host", 5 * MIB, "why")
    assert any("WARN give boom failed" in l for l in HK.LINES)
    assert r.freed == 6 * MIB and granted_ok(r)


def test_unreadable_avail_no_givers_no_exception():
    k = HK.HostKonto(avail_fn=lambda: None, floor_bytes=10 * MIB, clock=lambda: 0.0)
    called = []
    k.register_giver("g", lambda need: called.append(need) or MIB, 1.0)
    r = k.book("kv_host", 5 * MIB, "why")
    assert called == [] and granted_ok(r) and r.avail is None
    assert "MemAvailable ? MiB" in HK.LINES[-1] and k.posts["kv_host"] == 5 * MIB


def test_relief_events_fire_listeners_only_when_bytes_came_back():
    k = _konto()
    hits = []

    def relief():
        hits.append(1)

    k.add_listener(relief)
    k.add_listener(relief)                               # re-registering is once
    assert len(k.listeners) == 1
    k.book("kv_host", 3 * MIB, "grow")                  # a plain booking is NOT a relief event
    assert hits == []
    k.book("kv_host", -MIB, "trim")                     # bytes returned -> the listener fires ONCE
    assert len(hits) == 1
    k.book("kv_host", -MIB, "trim")
    assert len(hits) == 2


# ---------------------------------------------------------------- d) hostkv bookings at the account
def test_hostkv_books_before_mapping_and_returns_on_refusal_and_trim(monkeypatch):
    k = _konto(avail=1000 * MIB)
    monkeypatch.setattr(HK, "konto", lambda: k)
    calls: list = []
    drv = FakeDriver(log=calls)
    tick = [0]

    def clock():
        tick[0] += 1
        calls.append("konto")
        return float(tick[0])

    k.clock = clock
    hk.alloc_host_staged((100000, 512), 4096, driver=drv, as_tensor=lambda p, n: torch.zeros((int(n),), dtype=torch.uint8))
    names = [c[0] if isinstance(c, tuple) else c for c in calls]
    assert names[0] == "attr"                           # stage geometry (NUMA id) is no account matter...
    assert names.index("konto") < names.index("create")  # ...the BOOK comes before the mapping (ensure_rows)
    assert k.posts["kv_host"] == G
    hk._STAGE.ensure_rows(9000, why="grow")             # one more chunk, booked first
    assert k.posts["kv_host"] == 3 * G
    hk._STAGE.trim_rows(4000, why="back")               # whole chunk above the level: released at the account too
    assert k.posts["kv_host"] == G and hk.mapped_rows() == G // 512
    assert any(l.startswith("FORMHP-HOSTKONTO release kv_host") for l in HK.LINES)


def test_refused_grow_books_back(monkeypatch):
    k = _konto(avail=1000 * MIB)
    monkeypatch.setattr(HK, "konto", lambda: k)
    drv = FakeDriver(fail_always=True)
    hk.set_room(lambda need, why: 0)
    with pytest.raises(RuntimeError):                   # the BOOT mapping refuses -> cleanup + raise (A-A4)
        hk.alloc_host_staged((1000, 512), 512, driver=drv, as_tensor=lambda p, n: torch.zeros((int(n),), dtype=torch.uint8))
    assert k.posts.get("kv_host", 0) == 0               # booked before, returned after the refusal


# ---------------------------------------------------------------- e) the default room seam asks OTHER givers, but never the kv_host one itself
def test_room_seam_default_calls_the_account_givers(monkeypatch):
    k = _konto()
    monkeypatch.setattr(HK, "konto", lambda: k)
    seen: list = []
    k.register_giver("arena_like", lambda need: seen.append(int(need)) or 20 * MIB, 1.0)   # another consumer's room
    drv = FakeDriver(fail_at=2)                         # boot ok; the grow's first attempt fails once
    hk.alloc_host_staged((100000, 512), 4096, driver=drv, as_tensor=lambda p, n: torch.zeros((int(n),), dtype=torch.uint8))
    res = hk._STAGE.ensure_rows(9000, why="e")
    assert res.refused is None and hk.mapped_rows() == 3 * G // 512
    assert len(seen) == 1 and seen[0] > 0               # the OTHER giver was asked ONCE with the need
    assert hk.stats()["room_freed_bytes"] == 20 * MIB
    assert any("give arena_like " in l for l in HK.LINES)


def test_kv_host_grow_skips_its_own_prefetch_giver(monkeypatch):  # F1b: exclude=(post,) matches the giver name
    k = _konto(avail=1 * MIB, floor=8 * MIB)            # tight -> book tries make_room for the kv_host grow
    monkeypatch.setattr(HK, "konto", lambda: k)
    hk._attach_konto()                                  # registers the kv_host giver + retry listener
    drv = FakeDriver()
    hk.alloc_host_staged((100000, 512), 4096, driver=drv, as_tensor=lambda p, n: torch.zeros((int(n),), dtype=torch.uint8))
    before = [g.calls for g in k.givers if g.name == "kv_host"][0]
    hk._STAGE.ensure_rows(9000, why="grow")
    g = [gg for gg in k.givers if gg.name == "kv_host"][0]
    assert g.calls == before                            # the kv_host giver was NOT consulted for a kv_host grow
    assert hk.mapped_rows() == 3 * G // 512             # the grow still landed on its own


def test_give_prefetch_only_above_the_level():
    hk.reset_for_tests()
    hk.set_worker_inline(True)
    drv = FakeDriver()
    hk.alloc_host_staged((100000, 512), 4096, driver=drv, as_tensor=lambda p, n: torch.zeros((int(n),), dtype=torch.uint8))
    hk._STAGE.ensure_rows(9000, why="two")              # boot G + chunk [G,3G)
    hk._STAGE.level_rows = G // 512                     # the scheduler stands on the BOOT level; the chunk above is prefetch
    freed = hk.give_prefetch(20 * MIB)
    assert freed == 2 * G and hk.mapped_rows() == G // 512
    assert hk.give_prefetch(20 * MIB) == 0              # idempotent; level rows always stay mapped
    hk.give_prefetch(0)


# ---------------------------------------------------------------- f) plan-side and attach
def test_note_l2_arena_books_the_difference(monkeypatch):
    import flliper.srt.formhp_plan as fp

    k = _konto()
    monkeypatch.setattr(HK, "konto", lambda: k)
    fp.note_l2_arena("/dev/shm/arena-786432.bin", 10 * MIB)
    fp.note_l2_arena("/dev/shm/arena-786432.bin", 10 * MIB)     # the SAME path again: no doubling
    assert k.posts == {"l2_arena:arena-786432.bin": 10 * MIB}
    fp.note_l2_arena("/dev/shm/arena-786432.bin", 12 * MIB)     # only the difference moves the post
    assert k.posts["l2_arena:arena-786432.bin"] == 12 * MIB
    assert any("file size, resident part follows" in l for l in HK.LINES)


def test_kv_stream_host_gib_books_only_boot_rows_when_staged(monkeypatch):
    import flliper.srt.formhp_model_geometry as fmg
    from flliper.srt.formhp_kvstream import host_copy_gib
    from flliper.srt.formhp_plan import kv_stream_host_gib

    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setenv("FLLIPER_PDFLIP_GROUP", "D")       # k23: the build stages only with a stage form -- the K/V ladder of group D
    monkeypatch.setenv("FLLIPER_FORMHP_KV_STREAM", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_KV_STAGE_TOKENS", "4096,8192")
    geo = SimpleNamespace(kind="geometry", attn_layers=12, kv_heads=2, head_dim=256)
    monkeypatch.setattr(fmg, "_BOOT_GEO", geo)
    monkeypatch.setattr("flliper.srt.runtime_context.get_server_args",
                        lambda: SimpleNamespace(max_total_tokens=65536, page_size=64, kv_cache_dtype="fp8_e4m3"))
    hk.reset_for_tests()                                  # staged ON by default -> BOOT rows only (boot_tokens + 2 pages)
    staged = kv_stream_host_gib()
    assert staged == pytest.approx(host_copy_gib(12, 2 * 256 * 1, min(65536 + 64, 4096 + 2 * 64)), abs=1e-9)
    monkeypatch.setenv(hk.ENV, "0")
    hk.reset_for_tests()
    full = kv_stream_host_gib()                           # unstaged: the whole pool copy again
    assert full == pytest.approx(host_copy_gib(12, 2 * 256 * 1, 65536 + 64), abs=1e-9) and full > staged
    monkeypatch.delenv(hk.ENV)
    monkeypatch.delenv("FLLIPER_PDFLIP_GROUP")
    hk.reset_for_tests()
    solo = kv_stream_host_gib()                           # k23: Form B without a group has no stage form -- the build pins WHOLE
    assert solo == pytest.approx(full, abs=1e-9)


def test_attach_konto_registers_once():
    _konto()
    hk._attach_konto()                                    # the attach works on the account's own singleton
    hk._attach_konto()
    k = HK.konto()
    assert [(g.name, g.benefit) for g in k.givers] == [("kv_host", 1.0)]     # named after its post -> self-excluding (F1b)
    assert len(k.sized_listeners) == 1 and k.listeners == []   # on_release (with the released bytes), once


# ---------------------------------------------------------------- g) switch off, the boss's host line
def test_switch_off_books_and_calls_nothing(monkeypatch):
    monkeypatch.setenv(HK.ENV, "0")
    HK.reset_for_tests()
    assert HK.enabled() is False
    k = HK.konto()
    called = []
    k.register_giver("g", lambda need: called.append(need) or MIB, 1.0)
    k.add_listener(lambda: called.append("listen"))
    r = k.book("kv_host", 5 * MIB, "why")
    assert granted_ok(r) and k.posts == {} and called == []
    assert HK.LINES == []


def test_hauptverteiler_carries_the_host_account():
    from flliper.srt.formhp_vram_haus import Hauptverteiler

    hv = Hauptverteiler()
    assert isinstance(hv.host, HK.HostKonto)
    hv.host.book("kv_host", 3 * MIB, "x")
    b = hv.brief()
    assert " host:" in b                                  # the host sub-account rides along in the brief line
    assert "host:0.0G" in b                               # 3 MiB -- a card brief is not affected by it


# ---------------------------------------------------------------- h) the review fixes F1/F3/F6
def test_f1_grow_under_the_stage_lock_with_a_reentrant_giver_returns(monkeypatch):
    """F1: ensure_rows holds the stage lock while the DEFAULT room maker runs the account; a giver that is not the
    booked post's own name IS consulted -- it trims on the same thread, re-entering the held lock. With a plain Lock
    the second `with self.lock` self-blocks and the bounded join stays empty."""
    import threading as _th

    k = HK.HostKonto(avail_fn=lambda: 100000 * MIB, floor_bytes=MIB, clock=lambda: 0.0)
    monkeypatch.setattr(HK, "konto", lambda: k)
    hk.reset_for_tests()
    hk.set_room(None)                                    # keep the DEFAULT room wrapper (konto.make_room, exclude=("kv_host",))
    hk.set_worker_inline(False)                          # a real thread + the lock, like production
    k.register_giver("probe", lambda need: hk.give_prefetch(int(need)), 1.0)   # another consumer: NOT excluded
    drv = FakeDriver(fail_at=2)                          # boot create lands; the grow's FIRST attempt fails once -> room runs
    hk.alloc_host_staged((100000, 512), 4096, driver=drv, as_tensor=lambda p, n: torch.zeros((int(n),), dtype=torch.uint8))
    st = hk._STAGE
    done = _th.Event()

    def _grow() -> None:
        st.ensure_rows(9000, why="f1")                   # holds st.lock while the room maker -> give_fn -> trim_rows re-enters it
        done.set()

    t = _th.Thread(target=_grow, daemon=True)
    t.start()
    assert done.wait(10), hk.LINES                       # returns; a self-deadlock would leave the event unset
    assert k.givers[0].calls == 1                        # the probe giver really was consulted inside the grow (via make_room)
    assert hk.stats()["room_calls"] == 1 and hk.mapped_rows() == 3 * G // 512   # the retry after the room completed the step
    hk.set_worker_inline(True)


def test_f3_refused_grow_does_not_spin_its_own_retry(monkeypatch):
    """F3: the rollback booking must not fire retry_pending -- otherwise refused -> rollback -> retry -> refused loops hot."""
    k = _konto(avail=1000 * MIB)                         # ample avail so the booking itself is not a relief test
    monkeypatch.setattr(HK, "konto", lambda: k)
    hk.set_worker_inline(True)
    drv = FakeDriver()                                   # boot maps cleanly
    hk.alloc_host_staged((100000, 512), 4096, driver=drv, as_tensor=lambda p, n: torch.zeros((int(n),), dtype=torch.uint8))
    st = hk._STAGE
    k.add_listener(hk.retry_pending)
    drv.fail_always = True                               # every grow from now on is refused
    hk.before_cap(9000, 16)                              # refused -> rollback booked back with notify=False
    hk.retry_pending()                                   # ONE explicit retry on top of what the rollback did NOT trigger
    assert drv.n_create <= 5                             # boot(1)+refused-grow(<=2)+retry(<=2): a bounded handful, not a loop
    assert st.want_tokens is not None                    # still pending for the NEXT real event


def test_f3_real_firing_events_do_notify():
    """Contrast to F3: a TRIM that actually frees bytes still fires its listener exactly once."""
    k = _konto()
    fired: list = []
    k.add_listener(lambda: fired.append(1))
    k.book("kv_host", 5 * MIB, "grow")
    assert fired == []                                   # a plain booking is not relief
    k.book("kv_host", -2 * MIB, "trim")
    assert len(fired) == 1                               # a return of bytes IS relief, fired exactly once


def test_f6_concurrent_bookings_and_a_reentrant_listener():
    """F6: two threads read-modify-write the same post. The read is made SLOW on purpose (a dict subclass that yields
    the GIL right after reading) so an unguarded book() loses updates for sure; only the account lock keeps the sum
    exact."""
    import threading as _th
    import time as _t

    class _SlowDict(dict):
        """A read that yields between READ and WRITE -- the race window a plain dict's GIL atomicity would hide."""

        def get(self, key, default=None):
            v = super().get(key, default)
            _t.sleep(0)                                  # switch point INSIDE the read-modify-write window
            return v

    k = HK.HostKonto(avail_fn=lambda: 100000 * MIB, floor_bytes=MIB, clock=lambda: 0.0)
    k.posts = _SlowDict()

    def churn(sign):
        for _ in range(2000):
            k.book("kv_host", sign * MIB, "churn")

    t1 = _th.Thread(target=churn, args=(1,))
    t2 = _th.Thread(target=churn, args=(-1,))
    t1.start(); t2.start(); t1.join(20); t2.join(20)
    assert k.posts["kv_host"] == 0                       # equal +/- counts: only the lock keeps it exactly zero


def test_f6_listener_that_books_does_not_block():
    k = HK.HostKonto(avail_fn=lambda: 100000 * MIB, floor_bytes=MIB, clock=lambda: 0.0)
    box: list = []

    def relistening():
        k.book("inner", MIB, "from listener")            # book inside a listener callback
        box.append(1)

    k.add_listener(relistening)
    k.book("outer", MIB, "x")
    k.book("outer", -MIB, "trim")                         # negative -> notify -> relistening -> book(...)
    assert box == [1] and k.posts["inner"] == MIB        # no deadlock, the inner booking landed


def test_sized_listener_gets_the_released_bytes_and_plain_listeners_still_fire():
    k = _konto()
    seen, plain = [], []
    k.add_sized_listener(lambda n: seen.append(n))
    k.add_listener(lambda: plain.append(1))
    k.book("p", 5 * MIB, "up")
    k.book("p", -3 * MIB, "down")                         # a release: the amount rides on the event
    assert seen == [3 * MIB] and plain == [1]
    k.register_giver("g", lambda need: need, 1.0)
    k.make_room(2 * MIB, "room")                          # a giver's bytes ride on the event too
    assert seen[-1] == 2 * MIB


