# SPDX-License-Identifier: Apache-2.0
"""formhp-hostram-1111 (FORMHP-KV-HOSTSTAGE, Baustelle Hauptverteiler Host-RAM): the streamed K/V host copy grows with the KV
stage instead of standing pinned whole at boot. CPU only (FakeDriver, as_tensor injection like born_temporal, granule 2 MiB;
CUDA is a monkeypatched stub so the STAGED path really runs on this CPU box -- box_pytest leaves CUDA_VISIBLE_DEVICES empty).

Pinned (review round 11.11. on d977d28543):
  * alloc_host_staged reserves the FULL VA at boot and maps only ceil(boot_rows * row_bytes / granule) * granule bytes; every
    grow adds exactly ONE chunk per region and never re-maps already mapped bytes; row_bytes 528 computes in bytes; mapped_rows
    caps at rows_full;
  * trim_rows unmaps only WHOLE chunks completely above the level, keeps partial ones, is idempotent; mapped_rows afterwards
    matches the remaining chunks;
  * A-B1: _host_copy_alloc takes the staged path ONLY when pdflip.d_seat_vram.stage_form() names a form (no form -> alloc_pinned,
    the copy must cover all rows); boot rows come from EXACTLY that form's tokens[0] + two pages;
  * A-B2: every mapped chunk gets set_access_host(dev, numa) -- BOTH views -- and never the device-only set_access;
  * A-A4: a refused BOOT mapping cleans its region (unmap + address_free), raises, and _host_copy_alloc falls back to the plain
    pinned copy with one WARN; LayerStream.selftest with mapped_rows()==0 is a named RuntimeError, not a forced block 0;
  * A-A1/A2: one page worker (inline seam in these tests; one real-thread case): a covering ask maps nothing, growth maps one
    stage ahead as a job, shrink reads NO live page on the scheduler side -- it queues an event-guarded trim that never cuts
    below the level the scheduler asked for later;
  * the hook order: growth maps BEFORE the cap engages, the cap lifts ONLY on the scheduler thread (consume_lift in
    _engage_kv_cap / _reopen_admission), shrink trims AFTER the cap; inactive -> plain cap byte-identical;
  * A-B3: a refused grow keeps its want WITH its tokens; retry_pending maps them on the worker and flags the lift; a smaller
    event maps its own prefix and leaves the bigger want alone; the relief event (the room maker / a release) fires retry_pending;
  * the boot lines: ON once, grow / trim / REFUSED per event with their numbers, LINES capped.
"""

from __future__ import annotations

import os
import threading
import time
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_host_konto as HK  # noqa: E402
from flliper.srt import formhp_hostkv as hk  # noqa: E402
from flliper.srt import formhp_kvstream as ks  # noqa: E402
from flliper.srt.pdflip import d_seat_vram as V  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

G = 2 * 1024 * 1024  # the fake granule: 2 MiB
MIB = 1024 * 1024
LADDER = "4096,8192,16384"  # pinned stage list: the prefetch's "next stage" is deterministic in these tests


class FakeDriver:
    """The VmmDriver seam with an ordered call log (the same log the hook-order test reads)."""

    def __init__(self, log=None, fail_at=None, fail_always=False, fail_access=None):
        self.calls = log if log is not None else []
        self.n_create = 0
        self.n_access = 0
        self.fail_at = fail_at  # create fails on this 1-based create number once (None = never)
        self.fail_access = fail_access  # set_access_host fails on this 1-based access number once (None = never)
        self.fail_always = fail_always
        self.next_ptr = 0x400000

    def device(self, ordinal=None):
        return 0

    def attr(self, attr, dev):
        self.calls.append(("attr", int(attr), int(dev)))
        return 3  # a NUMA node id

    def granularity(self, device, loc_id):
        return G

    def reserve(self, size, align):
        self.calls.append(("reserve", int(size), int(align)))
        p = self.next_ptr
        self.next_ptr += int(size)
        return p

    def create(self, size, device, loc_id):
        self.n_create += 1
        self.calls.append(("create", int(size), bool(device), int(loc_id)))
        if self.fail_always or (self.fail_at is not None and self.n_create == int(self.fail_at)):
            raise RuntimeError("sim out of memory")
        return self.n_create

    def map(self, ptr, size, handle):
        self.calls.append(("map", int(ptr), int(size)))

    def set_access(self, ptr, size, dev):  # must NOT be reached by the staged form (A-B2)
        self.calls.append(("access", int(ptr), int(size)))
        self.n_access += 1

    def set_access_host(self, ptr, size, dev, numa):
        self.calls.append(("access_host", int(ptr), int(size), int(dev), int(numa)))
        self.n_access += 1
        if self.fail_access is not None and self.n_access == int(self.fail_access):
            raise RuntimeError("sim access refused")

    def release(self, handle):
        self.calls.append(("release", int(handle)))

    def unmap(self, ptr, size):
        self.calls.append(("unmap", int(ptr), int(size)))

    def address_free(self, ptr, size):
        self.calls.append(("free", int(ptr), int(size)))


def _as_tensor(ptr, nbytes):
    return torch.zeros((int(nbytes),), dtype=torch.uint8)


def _stage(rows=100000, rb=512, boot=4096, log=None, **kw):
    drv = FakeDriver(log=log, **kw)
    hk.alloc_host_staged((rows, rb), boot, driver=drv, as_tensor=_as_tensor)
    return drv, hk._STAGE


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.delenv(hk.ENV, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_KV_HOST_STEP_MIB", "4096")   # these tests pin the one-chunk-per-grow arithmetic; the granule STEP has its own tests (section n)
    hk.reset_for_tests()
    HK.reset_for_tests()
    hk.set_worker_inline(True)          # these tests read the book right after the call
    yield
    hk.reset_for_tests()
    HK.reset_for_tests()
    hk.set_worker_inline(False)         # the production default: a later file's page jobs run on the page thread again (test hygiene 22.12.)


# ---------------------------------------------------------------- a) regions: boot prefix, one chunk per grow, byte math
def test_boot_maps_only_the_stage_prefix_and_reserve_covers_the_whole_va():
    drv, st = _stage(rows=100000, rb=512, boot=1000)
    assert [c for c in drv.calls if c[0] == "reserve"] == [("reserve", 25 * G, G)]
    assert st.mapped_bytes() == G and st.mapped_rows() == G // 512
    assert [c for c in drv.calls if c[0] == "create"] == [("create", G, False, 3)]  # HOST_NUMA, never device
    t, ptr = hk.alloc_host_staged((100000, 512), 1000, driver=drv, as_tensor=_as_tensor)
    assert tuple(t.shape) == (100000, 512) and t.dtype == torch.uint8 and ptr > 0
    assert len(st.regions) == 2 and st.mapped_rows() == G // 512
    maps = [c for c in drv.calls if c[0] == "map"]
    assert len(maps) == 2 and maps[1][1] != maps[0][1]


def test_grow_adds_exactly_one_chunk_per_region_and_never_remaps():
    drv, st = _stage(rows=100000, rb=512, boot=1000)
    before = [c for c in drv.calls if c[0] == "map"]
    res = hk._STAGE.ensure_rows(5000, why="pytest")
    assert res.refused is None and res.rows_now == 2 * G // 512 and res.delta_bytes == G
    after = [c for c in drv.calls if c[0] == "map"]
    assert len(after) == len(before) + 1
    assert after[-1] == ("map", before[0][1] + G, G)
    assert st.mapped_bytes() == 2 * G and hk.mapped_rows() == 2 * G // 512
    r2 = hk._STAGE.ensure_rows(3000, why="smaller")
    assert r2.delta_bytes == 0 and len([c for c in drv.calls if c[0] == "map"]) == len(after)
    assert sum(1 for l in hk.LINES if f"grow rows {G // 512}->{2 * G // 512} mapped" in l and "(+2.0 MiB)" in l) == 1


def test_row_bytes_528_computes_in_bytes_and_rows_full_caps_the_reads():
    drv, st = _stage(rows=100000, rb=528, boot=2000)
    assert st.mapped_bytes() == G
    assert hk.mapped_rows() == G // 528
    hk._STAGE.ensure_rows(4000, why="528")
    assert st.mapped_bytes() == 2 * G and hk.mapped_rows() == 2 * G // 528
    hk._STAGE.ensure_rows(10 ** 9, why="cap")
    assert hk.mapped_rows() == 100000


# ---------------------------------------------------------------- b) trim: whole chunks only, idempotent
def test_trim_unmaps_only_whole_chunks_above_the_level_and_is_idempotent():
    drv, st = _stage(rows=100000, rb=528, boot=2000)
    hk._STAGE.ensure_rows(4500, why="two")
    hk._STAGE.ensure_rows(8000, why="three")
    assert st.mapped_bytes() == 3 * G
    freed = hk._STAGE.trim_rows(4100, why="back")
    assert freed == G
    assert st.mapped_bytes() == 2 * G and hk.mapped_rows() == 2 * G // 528
    assert hk._STAGE.trim_rows(4100, why="again") == 0
    freed = hk._STAGE.trim_rows(3900, why="lower")
    assert freed == G and hk.mapped_rows() == G // 528
    hk.reset_for_tests()
    hk.set_worker_inline(True)
    drv2, st2 = _stage(rows=1000, rb=528, boot=900)
    assert st2.mapped_bytes() == G
    assert hk._STAGE.trim_rows(100, why="tiny") == 0
    assert hk.mapped_rows() == 1000


# ---------------------------------------------------------------- c) refusal: unwind, room once, named, never an exception
def test_failed_create_in_the_third_region_unwinds_and_the_room_retry_grows():
    log = []
    drv = FakeDriver(log=log, fail_at=6)
    hk.alloc_host_staged((100000, 512), 1000, driver=drv, as_tensor=_as_tensor)
    hk.alloc_host_staged((100000, 512), 1000, driver=drv, as_tensor=_as_tensor)
    hk.alloc_host_staged((100000, 512), 1000, driver=drv, as_tensor=_as_tensor)
    hk.set_room(lambda need, why: 20 * 1024 * 1024)
    first = len([c for c in drv.calls if c[0] == "map"])
    res = hk._STAGE.ensure_rows(9000, why="roomretry")
    assert res.refused is None and hk.mapped_rows() == 3 * G // 512
    s = hk.stats()
    assert s["room_calls"] == 1 and s["room_freed_bytes"] == 20 * 1024 * 1024 and s["refusals"] == 0
    unwinds = [c for c in drv.calls if c[0] == "unmap"]
    assert len(unwinds) == 2
    maps = [c for c in drv.calls if c[0] == "map"]
    assert len(maps) == first + 3 + 2


def test_refusal_is_named_and_stays_quiet_and_only_released_bytes_retry_it(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_KV_STAGE_TOKENS", LADDER)
    drv, st = _stage(rows=100000, rb=512, boot=4096)
    drv.fail_always = True
    hk.set_room(lambda need, why: 0)
    t_eff = hk.before_cap(9000, 16)                    # A-a: the map runs as a page job (inline here) and is refused; the cap holds at what is covered
    assert t_eff == ((G // 512 - 32) // 16) * 16
    s = hk.stats()
    assert s["refusals"] == 1 and s["room_calls"] == 1 and hk.mapped_rows() == G // 512
    assert st.want_tokens == 9000 and st.missing_bytes > 0
    refused = [l for l in hk.LINES if "REFUSED" in l]
    assert len(refused) == 1 and "sim out of memory" in refused[0] and "retried when that much host RAM has been released" in refused[0]
    drv.fail_always = False
    n = len(drv.calls)
    hk.retry_pending()                                  # nothing released since the refusal: no attempt (A-c)
    hk.on_release(st.missing_bytes - 1)                 # not enough yet
    assert len(drv.calls) == n and hk.mapped_rows() == G // 512
    hk.on_release(1)                                    # the released bytes reach the missing ones: the retry maps
    assert hk.mapped_rows() >= 9032 and st.missing_bytes == 0
    assert hk.before_cap(9000, 16) == 9000              # the next ask is covered
    # the covered ask also ran the ONE-STAGE-AHEAD prefetch (next ladder stage 16384 -> ceil(16416*512/G) = 5 G)
    assert hk.mapped_rows() == 5 * G // 512 and hk._STAGE.want_tokens is None


def test_a_map_ahead_of_the_need_that_is_refused_is_not_asked_for_at_every_beat(monkeypatch):
    """The index cap asks for the rows behind the mapped ones at every beat, some hundred times a second. MUTANT (what came of it is not looked at): 2 000 refusals a minute, each with a booking and a call of the driver."""
    now = [100.0]
    monkeypatch.setattr(hk.time, "monotonic", lambda: now[0])
    drv, st = _stage(rows=100000, rb=512, boot=4096)
    drv.fail_always = True
    hk.set_room(lambda need, why: 0)
    n = lambda: hk.stats()["refusals"]  # noqa: E731

    def beats(k):
        for _ in range(k):
            now[0] += 0.004
            hk._prefetch_job(st, 9000, "index cap")

    beats(200)
    assert n() == 1 and st.missing_bytes == 0, "asked once, and who needs rows is not held up by it"
    hk.on_release(st.ahead[0] - 1)
    beats(10)
    assert n() == 1
    hk.on_release(1)
    beats(10)
    assert n() == 2, "as much came free as was lacking: asked again, and refused again"
    now[0] += hk.AHEAD_AGAIN_S
    beats(10)
    assert n() == 3, "memory that came free outside the account is found, too"
    drv.fail_always = False
    st.ensure_rows(6000, why="an allocation waits", must=True)
    assert hk.mapped_rows() >= 6000, "who needs rows asks the driver at once"
    now[0] += hk.AHEAD_AGAIN_S
    beats(1)
    assert hk.mapped_rows() >= 9000 and st.ahead is None and n() == 3


def test_covering_ask_touches_no_driver_and_prefetch_maps_one_ahead(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_KV_STAGE_TOKENS", LADDER)
    drv, st = _stage(rows=100000, rb=512, boot=4096)    # boot maps ceil(4096*512/G) = 1 G = rows 4096
    del drv.calls[:]
    assert hk.before_cap(4000, 16) == 4000              # rows_for 4032 fits into the mapped 4096 rows
    # the ASK itself maps nothing (need_total 0 -> no chunk for "why=tokens 4000"); the ONE job that runs is the
    # prefetch for the next ladder stage above 4000 (= 4096 -> rows ceil(4128*512/G) = 2 G -> one chunk of G)
    assert [c for c in drv.calls if c[0] == "create"] == [("create", G, False, 3)]
    assert hk.mapped_rows() == 2 * G // 512
    assert sum(1 for l in hk.LINES if f"grow rows {G // 512}->{2 * G // 512} mapped" in l and "why=prefetch above 4000" in l) == 1
    assert sum(1 for l in hk.LINES if "why=tokens 4000" in l) == 0     # the covering ask made no grow line of its own


def test_failed_set_access_rolls_the_mapping_back_and_the_retry_maps_that_address_again():
    hk.set_room(lambda need, why: 0)
    drv = FakeDriver(fail_access=1)                     # the FIRST set_access_host fails after create+map+release succeeded
    hk.alloc_host_staged((100000, 512), 4096, driver=drv, as_tensor=_as_tensor)
    names = [c[0] for c in drv.calls if c[0] in ("reserve", "create", "map", "release", "access_host", "unmap")]
    assert names == ["reserve", "create", "map", "release", "access_host",   # attempt 1: map ok, access fails
                     "unmap",                                                  # the half-made chunk is given back NOW
                     "create", "map", "release", "access_host"]              # attempt 2: the whole step lands
    maps = [c for c in drv.calls if c[0] == "map"]
    assert len(maps) == 2 and maps[0][1:] == maps[1][1:]
    i_un = names.index("unmap")
    assert maps[0] and names.index("map", i_un) > i_un
    st = hk._STAGE
    assert st.mapped_bytes() == G and st.mapped_rows() == G // 512 and st.regions[0].chunks == [(0, G)]
    s = hk.stats()
    assert s["refusals"] == 0 and s["room_calls"] == 1


def test_wanted_tokens_survive_a_smaller_event_and_only_reraise_at_their_level(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_KV_STAGE_TOKENS", LADDER)
    drv = FakeDriver()
    hk.alloc_host_staged((200000, 512), 4096, driver=drv, as_tensor=_as_tensor)   # boot maps G -> rows G//512
    hk.set_room(lambda need, why: 0)
    drv.fail_always = True
    assert hk.before_cap(100000, 16) == (G // 512 - 32) // 16 * 16
    st = hk._STAGE
    assert st.want_tokens == 100000
    drv.fail_always = False
    hk.on_release(st.missing_bytes)                       # a release of the missing bytes: the retry maps min(want, ask) = 100000 rows
    assert hk.mapped_rows() >= 100032 and st.want_tokens == 100000
    assert hk.before_cap(40000, 16) == 40000              # a smaller ask: covered, the bigger want stays
    assert st.want_tokens == 100000
    assert hk.before_cap(100000, 16) == 100000            # the ask reaches the wanted level: covered, the want is served
    assert st.want_tokens is None


def test_numa_attr_is_the_mappers_constant_not_a_second_literal():
    from flliper.srt.formhp_vram_mapper import _CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID

    drv = FakeDriver()
    assert hk._numa_of(drv, 5) == 3
    assert drv.calls == [("attr", _CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, 5)]
    drv2 = FakeDriver()
    drv2.attr = lambda a, d: -1
    assert hk._numa_of(drv2, 0) == 0


# ---------------------------------------------------------------- d) the hook order: map before the cap, trim after it, cap lifts only here
def test_hook_growth_never_maps_on_the_scheduler_path_and_the_cap_holds_at_the_cover(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_KV_STAGE_TOKENS", LADDER)
    calls = []
    drv = FakeDriver(log=calls)
    hk.alloc_host_staged((100000, 512), 4096, driver=drv, as_tensor=_as_tensor)
    del calls[:]

    def plain(alloc, tokens, page):
        calls.append(("plain", tokens))
        return tokens // max(1, page)

    live_calls = []
    # monkeypatch, not an assignment: the census stand-in leaked into every later file (d_kv_stage_runtime_251c read 3 for 4 -- test hygiene 22.12.)
    monkeypatch.setattr(V, "_engage_kv_cap_plain", plain)
    monkeypatch.setattr(V, "max_live_page", lambda alloc: live_calls.append(1) or 40)
    hk._STAGE.worker.run = lambda job: calls.append(("queued", job.__name__))     # the page thread never runs here: nothing may map on the caller's thread
    try:
        alloc = SimpleNamespace(num_pages=10 ** 6, page_size=16)
        covered_tokens = ((G // 512 - 32) // 16) * 16
        assert V._engage_kv_cap(alloc, 8000, 16) == covered_tokens // 16
        names = [c[0] for c in calls]
        assert "map" not in names and "create" not in names, "A-a: an uncovered ask never maps on the scheduler thread"
        assert ("queued", "_job") in calls and ("plain", covered_tokens) in calls, calls
        assert hk._R.deficit == 8000 and hk._R.cap == covered_tokens
        assert live_calls == []                          # A-3: the scheduler side reads no live page anymore
    finally:
        pass


def test_hook_shrink_trims_after_the_cap_on_the_worker_level(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_KV_STAGE_TOKENS", LADDER)
    hk.reset_for_tests()
    hk.set_worker_inline(True)
    calls = []
    drv = FakeDriver(log=calls)
    hk.alloc_host_staged((100000, 512), 4096, driver=drv, as_tensor=_as_tensor)
    hk._STAGE.ensure_rows(9000, why="up")                # chunk [G, 3G): rows floor(3G/512)
    del calls[:]

    def plain(alloc, tokens, page):
        calls.append(("plain", tokens))
        return tokens // max(1, page)

    live_calls = []
    monkeypatch.setattr(V, "_engage_kv_cap_plain", plain)          # monkeypatch, not an assignment (test hygiene 22.12.)
    monkeypatch.setattr(V, "max_live_page", lambda alloc: live_calls.append(1) or 3)
    try:
        # the caller lowered the cap to 300 tokens; its own floor check ran BEFORE (floor_callable), so the trim only
        # follows the NEW LEVEL: ceil(332 * 512 / G) = G -> every whole chunk above G goes, AFTER the cap
        V._engage_kv_cap(SimpleNamespace(num_pages=10 ** 6, page_size=16), 300, 16)
    finally:
        pass
    assert [c[0] for c in calls] == ["plain", "unmap"]
    assert hk.mapped_rows() == G // 512 and live_calls == []


def test_hook_waiting_trim_never_cuts_below_a_later_grow(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_KV_STAGE_TOKENS", LADDER)
    hk.reset_for_tests()
    hk.set_worker_inline(False)                          # the REAL thread: the trim job waits while the scheduler grows
    drv, st = _stage(rows=200000, rb=512, boot=9000)     # boot maps ceil(9000*512/G)=3G -> rows 3G//512=6144
    gate = threading.Event()
    st.worker.run(gate.wait)                             # park the worker so the trim job provably QUEUES
    rows_low = hk.after_cap(300, 16)                     # threaded: queues the trim, returns its eventual bytes
    assert rows_low >= 0
    assert st.level_rows == 332                          # the scheduler's new level
    st.level_rows = 6000                                 # the later grow raises the level BEFORE the job drains
    gate.set()
    done = threading.Event()
    st.worker.run(lambda: done.set())                    # queue barrier: after it, the trim job has run
    assert done.wait(20)
    assert hk.mapped_rows() >= 6000                      # trim ran at max(332, level) -- the grow's rows stayed
    hk.set_worker_inline(True)


def test_real_page_thread_runs_its_jobs():
    hk.reset_for_tests()
    hk.set_worker_inline(False)                           # inline OFF: the real daemon thread takes the jobs
    drv = FakeDriver()
    hk.alloc_host_staged((200000, 512), 4096, driver=drv, as_tensor=_as_tensor)
    st = hk._STAGE
    assert st.worker.inline is False
    ev = threading.Event()
    st.worker.run(ev.set)
    assert ev.wait(20)                                     # one daemon thread named formhp-hostkv
    before = hk.mapped_rows()
    res_ev = threading.Event()
    box: list = []

    def _job() -> None:
        try:
            box.append(st.ensure_rows(80000, why="thread"))
        except Exception as exc:  # noqa: BLE001 -- named into the box, the assert below shows it
            box.append(f"EXC {type(exc).__name__}: {exc}")
        res_ev.set()

    st.worker.run(_job)
    assert res_ev.wait(20), box
    assert hk.mapped_rows() > before, box                 # the map really happened off the caller's thread
    hk.set_worker_inline(True)


# ---------------------------------------------------------------- e2) review fixes F2/F4/F5/F7
def test_f5_shrink_drops_level_even_with_prefetch_above():
    """F5: after_cap sets level_rows BEFORE the early return, so a shrink onto fewer rows than the prefetch holds drops
    the level and a following give_prefetch trims down to it."""
    drv = FakeDriver()
    hk.alloc_host_staged((200000, 512), 4096, driver=drv, as_tensor=_as_tensor)   # boot maps ceil(4096*512/G)=G
    hk._STAGE.ensure_rows(9000, why="two")               # rows ceil(9032*512/G)=3G -> rows 6144
    assert hk.mapped_rows() == 3 * G // 512
    assert hk.after_cap(300, 16) >= 0                    # shrink onto rows ceil(332*512/G)=G
    assert hk._STAGE.level_rows == 332                   # the level dropped to the new ask (NOT stuck at 6144)
    assert hk.mapped_rows() == G // 512                  # the whole chunk above G went back
    assert hk.give_prefetch(20 * G) == 0                 # already at the level


def test_f6_room_during_a_grow_sees_the_fixed_level(monkeypatch):
    """F2/K6: before_cap fixes level_rows BEFORE ensure_rows, so the room maker that runs DURING a failing grow sees
    THIS ask's rows -- its give (give_prefetch trims to the level) cannot take back what this grow needs. With the old
    order (level after ensure) the room still sees the PREVIOUS level."""
    monkeypatch.setattr(hk, "_next_stage_tokens", lambda tokens: None)   # focus on the room path: no prefetch here
    hk.reset_for_tests()
    hk.set_worker_inline(True)
    seen_level: list = []
    hk.set_room(lambda need, why: seen_level.append(hk._STAGE.level_rows) or 0)   # what does the room see MID-grow?
    drv = FakeDriver(fail_at=2)                        # boot create lands; the grow's first attempt fails -> room runs
    hk.alloc_host_staged((200000, 512), 4096, driver=drv, as_tensor=_as_tensor)   # boot maps ceil(4096*512/G) = G
    assert hk.before_cap(8192, 512) == ((G // 512 - 1024) // 512) * 512   # A-a: the cap holds at the cover; the map job (inline) was refused once, retried, mapped
    assert seen_level == [9216]                        # during the room the level IS this ask's rows already (F2)
    assert hk.mapped_rows() == 3 * G // 512 and hk._STAGE.level_rows == 9216
    assert hk.stats()["room_calls"] == 1


def test_f7_two_layer_pool_gets_k_and_v_regions_with_the_form_boot_rows(monkeypatch):
    """F7: with a real stage form the staged path builds TWO regions per buffer (K + V) and the boot rows follow the
    form's tokens[0] + two pages."""
    calls = []
    drv = FakeDriver(log=calls)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)         # the staged boot reads the device index
    monkeypatch.setattr(V, "stage_form", lambda env=None: SimpleNamespace(tokens=(65536, 131072)))
    hk.reset_for_tests()
    hk.set_worker_inline(True)
    t, p = hk.alloc_host_staged((1000, 512), ks._host_copy_boot_rows(1000, 64), driver=drv, as_tensor=_as_tensor)
    hk.alloc_host_staged((1000, 512), ks._host_copy_boot_rows(1000, 64), driver=drv, as_tensor=_as_tensor)
    assert hk._STAGE.regions and len(hk._STAGE.regions) == 2          # two buffers -> two regions
    boot = ks._host_copy_boot_rows(1000, 64)                           # min(1000, 65536+128) -> capped at the pool rows
    assert boot == 1000 and hk.mapped_rows() >= boot                  # every region mapped its boot prefix
    assert len([c for c in calls if c[0] == "reserve"]) == 2


# ---------------------------------------------------------------- e) A-B1/A-B2/A-A4: which form the boot builds
def test_staged_only_with_a_stage_form_otherwise_alloc_pinned(monkeypatch):
    """A-B1/K10: BOTH sides counted -- without a stage form ONLY alloc_pinned runs (the staged call count stays 0),
    with a form ONLY alloc_host_staged runs with the form's boot rows."""
    calls = {"plain": [], "staged": []}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    ohk = hk.alloc_host_staged
    op = ks.alloc_pinned
    hk.alloc_host_staged = lambda shape, boot_rows: calls["staged"].append((tuple(shape), boot_rows)) or (torch.zeros(shape, dtype=torch.uint8), 7)
    ks.alloc_pinned = lambda shape, dtype=None: calls["plain"].append(tuple(shape)) or (torch.zeros(shape, dtype=torch.uint8), 1)
    try:
        monkeypatch.setattr(V, "stage_form", lambda env=None: None)
        out = ks._host_copy_alloc((64, 512), 32)
        assert calls["plain"] == [(64, 512)] and calls["staged"] == []          # no form: the whole pinned copy
        assert tuple(out[0].shape) == (64, 512) and hk._STAGE is None
        monkeypatch.setattr(V, "stage_form", lambda env=None: SimpleNamespace(tokens=(65536, 131072)))
        out2 = ks._host_copy_alloc((100, 512), 66048)
        assert calls["plain"] == [(64, 512)]                                    # no SECOND plain call
        assert calls["staged"] == [((100, 512), 66048)] and out2[1] == 7        # the staged path took the ask
    finally:
        hk.alloc_host_staged = ohk
        ks.alloc_pinned = op


def test_boot_rows_are_exactly_the_boot_cap_plus_two_pages(monkeypatch):
    monkeypatch.setattr(V, "stage_form", lambda env=None: SimpleNamespace(tokens=(65536, 131072)))
    assert ks._host_copy_boot_rows(2_000_000, 16) == min(2_000_000, 65536 + 32)   # kv_stage_boot_cap: form.tokens[0]
    assert ks._host_copy_boot_rows(500, 1) == min(500, 65536 + 2)                 # a small pool keeps its full rows
    monkeypatch.setattr(V, "stage_form", lambda env=None: None)                   # no form: the elastic's own boot stage
    from flliper.srt import formhp_kv_elastic as ke

    assert ks._host_copy_boot_rows(2_000_000, 16) == min(2_000_000, int(ke.boot_tokens()) + 32)


def test_every_chunk_gets_both_views_never_the_device_only_access():
    drv, st = _stage(rows=100000, rb=512, boot=2000)
    hk._STAGE.ensure_rows(9000, why="two")
    hosts = [c for c in drv.calls if c[0] == "access_host"]
    olds = [c for c in drv.calls if c[0] == "access"]
    assert len(hosts) == 2 and olds == []                 # boot chunk + grow chunk, BOTH views each
    assert hosts[0] == ("access_host", st.regions[0].ptr, G, st.dev, st.numa)


def test_refused_boot_mapping_cleans_up_and_raises_and_the_fallback_pins_whole(monkeypatch):
    drv = FakeDriver(fail_always=True)                     # every BOOT create is refused
    hk.set_room(lambda need, why: 0)
    with pytest.raises(RuntimeError) as ei:
        hk.alloc_host_staged((1000, 512), 512, driver=drv, as_tensor=_as_tensor)
    assert "boot mapping refused" in str(ei.value)
    names = [c[0] for c in drv.calls]
    assert names.count("create") == 2                      # both attempts of ONE step
    assert "free" in names                                 # A-A4: the reserved VA went back with the refused region
    assert hk._STAGE.regions == [] and hk.mapped_rows() == 0
    s = hk.stats()                                      # the BOOT step asked room once and refused by name (quiet like every boot step)
    assert s["refusals"] == 1 and s["room_calls"] == 1
    # the _host_copy_alloc side: the raise is caught, ONE WARN line, the plain pinned copy answers
    seen = []
    ohk = hk.alloc_host_staged

    def staged(shape, boot_rows):
        raise RuntimeError("boot mapping refused (sim out of memory)")

    hk.alloc_host_staged = staged
    op = ks.alloc_pinned
    ks.alloc_pinned = lambda shape, dtype=None: seen.append("plain") or (torch.zeros(shape, dtype=torch.uint8), 1)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(V, "stage_form", lambda env=None: SimpleNamespace(tokens=(65536,)))
    try:
        out = ks._host_copy_alloc((64, 512), 32)
        assert seen == ["plain"] and tuple(out[0].shape) == (64, 512)      # fallback whole, as before
    finally:
        hk.alloc_host_staged = ohk
        ks.alloc_pinned = op


def test_alloc_pinned_fallback_without_cuda_is_unchanged():
    t, ptr = ks.alloc_pinned((64, 512))
    assert tuple(t.shape) == (64, 512) and t.dtype == torch.uint8 and ptr == int(t.data_ptr())
    t2, ptr2 = ks._host_copy_alloc((64, 512), 32)          # no CUDA -> the same alloc_pinned path
    assert tuple(t2.shape) == (64, 512) and hk._STAGE is None and hk.active() is False


def test_on_line_names_the_stage_only_when_one_is_active():
    plan = ks.StreamPlan(n_q_max=2, cap=4, n_slots=1024)
    off = ks.on_line(plan, 12, 512, 100000, "fp8")
    assert "FORMHP-KVSTREAM ON" in off and "host copy staged" not in off
    drv, st = _stage(rows=100000, rb=512, boot=4096)
    on = ks.on_line(plan, 12, 512, 100000, "fp8")
    assert "host copy staged" in on and on.startswith(off)


# ---------------------------------------------------------------- f) boot lines
def test_lines_on_once_and_every_event_once():
    drv = FakeDriver()
    hk.alloc_host_staged((100000, 512), 4096, driver=drv, as_tensor=_as_tensor)
    hk.alloc_host_staged((100000, 512), 4096, driver=drv, as_tensor=_as_tensor)     # same stage, second region
    hk._STAGE.ensure_rows(9000, why="event")
    hk._STAGE.trim_rows(4000, why="event")
    assert sum(1 for l in hk.LINES if l.startswith("FORMHP-KV-HOSTSTAGE ON:")) == 1
    assert sum(1 for l in hk.LINES if "boot rows 4096" in l) == 1
    assert sum(1 for l in hk.LINES if "why=boot" in l) == 0
    assert sum(1 for l in hk.LINES if f"grow rows {G // 512}->{3 * G // 512} mapped" in l and "(+8.0 MiB)" in l) == 1
    assert sum(1 for l in hk.LINES if f"trim rows {3 * G // 512}->{G // 512} mapped" in l and "(-8.0 MiB)" in l) == 1
    assert all(l.startswith("FORMHP-KV-HOSTSTAGE") for l in hk.LINES)


def test_lines_are_capped():
    drv, st = _stage()
    for i in range(300):
        hk._STAGE.ensure_rows(5000 + i, why=f"l{i}")
    assert len(hk.LINES) <= hk.LINES_CAP


# ---------------------------------------------------------------- i) review re-check of 789c0659b0 / a20930d659: L1 L2 L3 + Stau (flows, not single calls)
class _CapStub:                                                                   # a weakref-able allocator stand-in
    num_pages = 10 ** 6
    page_size = 16


def _inline_stage(rows=200000, boot=4096, **kw):
    drv, st = _stage(rows=rows, rb=512, boot=boot, **kw)
    hk.set_room(lambda need, why: 0)                  # nobody can make room: a refusal is final until the retry
    return drv, st


class _LockProbeEvent:
    """A CUDA Event stand-in whose synchronize() records whether the stage lock was free, then blocks until released."""
    release = threading.Event()
    started = threading.Event()
    lock_free: list = []
    stage = None

    def record(self):
        pass

    def synchronize(self):
        got = type(self).stage.lock.acquire(blocking=False)
        type(self).lock_free.append(bool(got))
        if got:
            type(self).stage.lock.release()
        type(self).started.set()
        assert type(self).release.wait(10)


def test_l3_the_trim_job_waits_for_its_event_outside_the_lock_and_a_grow_landing_meanwhile_is_not_cut_back(monkeypatch):
    hk.set_worker_inline(False)
    drv, st = _inline_stage()
    _LockProbeEvent.release, _LockProbeEvent.started, _LockProbeEvent.lock_free, _LockProbeEvent.stage = threading.Event(), threading.Event(), [], st
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "Event", _LockProbeEvent)
    st.ensure_rows(9000, why="mapped")                # rows 9032 mapped: the shrink below has something to trim
    st.level_rows = 9032
    hk.after_cap(300, 16)                             # queues the trim job: synchronize on the Event, then trim to max(rows, level)
    assert _LockProbeEvent.started.wait(10)
    st.level_rows = 60032                             # the scheduler's later grow: its level lands first...
    st.ensure_rows(60032, why="grow meanwhile")       # ...and its rows are mapped WHILE the job waits in its synchronize
    grown = hk.mapped_rows()
    assert grown >= 60032
    _LockProbeEvent.release.set()
    done = threading.Event()
    st.worker.run(done.set)
    assert done.wait(10)
    assert _LockProbeEvent.lock_free == [True], "no lock held during the event wait"
    assert hk.mapped_rows() >= grown >= 60032, "the trim read the NEW level inside its lock: the grow that landed meanwhile is not cut back"


def test_l3_trim_rows_never_synchronizes_the_device_inside(monkeypatch):
    drv, st = _inline_stage()
    st.ensure_rows(9000, why="mapped")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: pytest.fail("trim_rows called torch.cuda.synchronize"))
    st.level_rows = 0
    assert st.trim_rows(1, why="shrink") > 0
    st.ensure_rows(9000, why="again")
    assert st.trim_rows(1, why="give", never_read_only=True) >= 0


def _hold_driver_phase(st):
    """A page thread that stands in the driver phase (holds ``map_lock``) until released: (release_event, thread)."""
    held, entered = threading.Event(), threading.Event()

    def holder():
        with st.map_lock:
            entered.set()
            assert held.wait(10)

    th = threading.Thread(target=holder)
    th.start()
    assert entered.wait(10)
    return held, th


def test_l3_give_prefetch_keeps_what_was_asked_since_the_last_completed_trim():
    drv, st = _inline_stage()
    st.ensure_rows(9000, why="mapped")                # chunks to rows 9032 -> ceil: 6144 .. 10240
    st.level_rows, st.high_water_rows = 4096, 9032    # a shrink lowered the level, but a waiting shrink still reads up to the water
    before = hk.mapped_rows()
    assert hk.give_prefetch(10 ** 12) == 0 and hk.mapped_rows() == before
    # a COMPLETED shrink trim makes its target the new floor (inside the same lock hold), after which the headroom goes back
    st.trim_rows(4096, why="completed shrink")
    assert st.high_water_rows == 4096
    st.ensure_rows(9000, why="prefetch again")        # mapped but never asked: above the water
    assert hk.give_prefetch(10 ** 12) > 0 and hk.mapped_rows() <= 4096 + G // 512


def test_l3_before_cap_records_the_water_it_maps_up_to():
    drv, st = _inline_stage()
    st.high_water_rows = 0
    hk.before_cap(9000, 16)
    assert st.high_water_rows >= hk.rows_for_tokens(9000, 16), st.high_water_rows


def test_b1_ensure_rows_covered_returns_while_the_driver_phase_is_held():
    drv, st = _inline_stage()
    held, th = _hold_driver_phase(st)
    out = []
    caller = threading.Thread(target=lambda: out.append(st.ensure_rows(100, why="covered")))
    caller.start()
    caller.join(2)
    assert not caller.is_alive() and out[0].refused is None and out[0].delta_bytes == 0, "ensure_rows decides 'covered' under the short bookkeeping lock only"
    held.set()
    th.join(10)




# ---------------------------------------------------------------- j) review re-check of d515504d16: N1 (group cap), A-a..A-e, B1 again under the new flow
class _GroupSched:
    """A scheduler whose group MIN is this rank's vector against a scripted peer (``peer``: list, callable(vals) -> list, or None = alone)."""

    def __init__(self):
        self.peer = None
        self.calls = []
        self.waiting_queue = []
        self.running_batch = SimpleNamespace(batch_is_full=False)

    def _pdflip_group_min_ints(self, vals):
        self.calls.append(list(vals))
        peer = self.peer(vals) if callable(self.peer) else self.peer
        return [min(int(a), int(b)) for a, b in zip(vals, peer)] if peer is not None else [int(v) for v in vals]


def _engaged(monkeypatch):
    engaged = []
    monkeypatch.setattr(V, "_engage_kv_cap_plain", lambda a, t, p: engaged.append((int(t), int(p))) or int(t) // max(1, int(p)))
    return engaged


def _deficit_flow(monkeypatch, peer_cover=3000):
    """Stage event for ask 8000 on a rank that covers it, against a peer that covers only ``peer_cover``: the group cap is the peer's."""
    drv, st = _inline_stage()
    st.ensure_rows(9000, why="mapped")                # this rank covers 8000 (rows 9032 mapped)
    jobs = []
    st.worker.run = jobs.append                       # page jobs are collected, not run: the test scripts what the peer reports
    alloc = _CapStub()
    sched = _GroupSched()
    hk.note_scheduler(sched)
    engaged = _engaged(monkeypatch)
    sched.peer = lambda vals: [peer_cover]
    V._engage_kv_cap(alloc, 8000, 16)
    st._test_jobs = jobs
    return drv, st, alloc, sched, engaged


def test_n1_the_engaged_cap_is_the_group_min_not_the_rank_local_value(monkeypatch):
    drv, st, alloc, sched, engaged = _deficit_flow(monkeypatch)
    assert engaged == [(3000, 16)], "the cap every rank engages is the MIN over the ranks (a rank-local cap diverges available_size)"
    assert hk._R.deficit == 8000 and hk._R.cap == 3000 and st.cap_tokens == 3000
    assert len(sched.calls) == 1 and sched.calls[0][0] == 8000, "this rank offered what it covers: the whole ask"
    rows = hk.mapped_rows()
    for job in [j for j in st._test_jobs if getattr(j, "__name__", "") == "_job"]:
        job()                                         # the shrink side runs: it follows the ASK (replicated), not the group cap
    assert hk.mapped_rows() == rows >= 9032, "rows mapped for the ask stay mapped while another rank still waits for its own"


def test_n1_a_rank_whose_host_copy_stayed_pinned_still_joins_the_verdict_with_its_ask(monkeypatch):
    hk.reset_for_tests()                              # no staged stage on this rank (alloc_pinned fallback)
    alloc = _CapStub()
    sched = _GroupSched()
    hk.note_scheduler(sched)
    engaged = _engaged(monkeypatch)
    sched.peer = lambda vals: [2000]
    V._engage_kv_cap(alloc, 5000, 16)
    assert sched.calls == [[5000]], "joins the collective with its full ask"
    assert engaged == [(2000, 16)] and hk._R.deficit == 5000


def test_n1_without_a_scheduler_or_off_its_thread_the_local_value_stands_and_no_collective_runs(monkeypatch):
    drv, st = _inline_stage()
    st.ensure_rows(9000, why="mapped")
    engaged = _engaged(monkeypatch)
    V._engage_kv_cap(_CapStub(), 8000, 16)            # boot / no scheduler noted: local, no group
    assert engaged == [(8000, 16)]
    sched = _GroupSched()
    sched.peer = [1000]
    hk.note_scheduler(sched)
    out = []
    t = threading.Thread(target=lambda: out.append(hk.group_cap(8000, 8000)))
    t.start()
    t.join(10)
    assert out == [8000] and sched.calls == [], "A-d: another thread never enters the collective"
    t2 = threading.Thread(target=lambda: hk.event_tick(sched))
    hk._R.deficit = 8000
    t2.start()
    t2.join(10)
    assert sched.calls == [] and engaged == [(8000, 16)], "A-d: the event lift runs on the scheduler thread only"


def test_n1_the_event_lifts_the_group_cap_once_every_rank_covers_and_opens_the_gate(monkeypatch):
    drv, st, alloc, sched, engaged = _deficit_flow(monkeypatch)
    hk.note_allocator(alloc, 16)
    sched.running_batch.batch_is_full = True
    sched.peer = lambda vals: [10 ** 9]            # the peer's map finished: it covers everything
    sched.waiting_queue = [object()]
    assert hk.event_due(sched)
    hk.event_tick(sched)
    assert engaged[-1] == (8000, 16), engaged
    assert sched.running_batch.batch_is_full is False, "and the batch-full gate of the last NO_TOKEN opens"
    assert hk._R.deficit is None and hk._R.cap == 8000 and st.cap_tokens == 8000 and st.want_tokens is None


def test_a_a_an_uncovered_ask_never_maps_on_the_scheduler_thread_and_the_job_maps_on_the_page_thread():
    hk.set_worker_inline(False)
    drv, st = _inline_stage()
    gate = threading.Event()
    st.worker.run(gate.wait)                          # park the page thread
    n_create = sum(1 for c in drv.calls if c[0] == "create")
    t0 = time.perf_counter()
    t_eff = hk.before_cap(9000, 16)
    assert time.perf_counter() - t0 < 1.0
    assert t_eff == ((G // 512 - 32) // 16) * 16, "the cap this rank can stand behind is what the boot rows cover"
    assert sum(1 for c in drv.calls if c[0] == "create") == n_create and st.retry_queued is True and st.want_tokens == 9000
    gate.set()
    done = threading.Event()
    st.worker.run(done.set)
    assert done.wait(10)
    assert hk.mapped_rows() >= 9032 and st.retry_queued is False
    hk.set_worker_inline(True)


def test_a_c_no_proc_reading_the_retry_threshold_is_the_missing_amount_from_release_events():
    assert not hasattr(hk, "_mem_available_kib") and not hasattr(hk, "_relieved")
    drv, st = _inline_stage()
    drv.fail_always = True
    hk.before_cap(9000, 16)
    miss = st.missing_bytes
    assert miss > 0 and st.freed_since == 0
    drv.fail_always = False
    n = len(drv.calls)
    hk.on_release(miss // 2)
    hk.on_release(miss // 2 - 1)
    assert len(drv.calls) == n
    hk.on_release(2)
    assert len(drv.calls) > n and hk.mapped_rows() >= 9032


def test_a_e_the_grow_books_the_difference_when_a_giver_on_the_same_thread_took_its_chunks_back(monkeypatch):
    drv, st = _inline_stage()
    st.ensure_rows(9000, why="mapped")
    booked = []
    monkeypatch.setattr(hk, "_bk", lambda post, nbytes, why, notify=True: booked.append((post, int(nbytes), why)))
    st.room = lambda need, why: (setattr(st, "level_rows", 0), setattr(st, "high_water_rows", 0), st.trim_rows(1, why="giver", never_read_only=True))[-1]
    drv.fail_at = drv.n_create + 1                    # the grow's first create fails: the room maker runs and takes the prefetch chunks back
    res = st.ensure_rows(60000, why="grow")
    assert res.refused is None
    first = booked[0]
    moved = [b for b in booked if b[2] == "room giver moved the need"]
    assert len(moved) == 1 and moved[0][1] > 0, booked
    assert first[0] == "kv_host" and first[1] > 0


def test_a1_an_overtaken_trim_job_does_not_cut_only_the_newest_shrink_trims():
    drv, st = _inline_stage()
    q = []
    st.worker.run = q.append
    st.ensure_rows(9000, why="up")
    st.ensure_rows(16400, why="up more")              # two chunks: the cut at the lower level takes the upper one
    q.clear()
    hk.after_cap(4096, 16)                            # shrink 1: job 1
    st.level_rows = max(st.level_rows, 16416)         # up again (the scheduler's grow raised the level)
    hk.after_cap(8192, 16)                            # shrink 2: job 2
    jobs = [j for j in q if getattr(j, "__name__", "") == "_job"]
    assert len(jobs) == 2
    n_unmaps = sum(1 for c in drv.calls if c[0] == "unmap")
    rows_before = hk.mapped_rows()
    jobs[0]()                                         # the OLD job runs first (after its own, older event)
    assert sum(1 for c in drv.calls if c[0] == "unmap") == n_unmaps and hk.mapped_rows() == rows_before, "overtaken: it must not cut"
    jobs[1]()
    assert hk.mapped_rows() < rows_before and hk.mapped_rows() >= 8192 + 32


def test_b1_covered_and_uncovered_asks_and_the_giver_never_wait_for_a_mapping_in_flight():
    hk.set_worker_inline(False)
    drv, st = _inline_stage()
    st.ensure_rows(9000, why="mapped")
    held, th = _hold_driver_phase(st)                 # the page thread stands in the driver phase
    out = []
    probe = threading.Thread(target=lambda: out.append((hk.before_cap(3000, 16), hk.before_cap(60000, 16), hk.give_prefetch(10 ** 12), hk.retry_pending())))
    probe.start()
    probe.join(3)
    assert not probe.is_alive(), "neither a covered nor an uncovered ask waits for the driver phase (the uncovered one queues its map)"
    assert out[0][0] == 3000 and out[0][2] == 0 and out[0][3] is None
    held.set()
    th.join(10)
    done = threading.Event()
    st.worker.run(done.set)
    assert done.wait(10)
    assert hk.mapped_rows() >= 60032, "the queued map job ran after the driver phase"
    hk.set_worker_inline(True)


def test_b1_a_trim_in_flight_is_out_of_the_book_so_a_covered_ask_stays_covered():
    drv, st = _inline_stage()
    st.worker.run = lambda job: None
    st.ensure_rows(9000, why="mapped")
    inside, gate = threading.Event(), threading.Event()
    real_unmap = drv.unmap

    def slow_unmap(ptr, size):
        inside.set()
        assert gate.wait(10)
        real_unmap(ptr, size)

    drv.unmap = slow_unmap
    st.level_rows = 0
    trimmer = threading.Thread(target=lambda: st.trim_rows(1, why="shrink"))
    trimmer.start()
    assert inside.wait(10)
    out = []
    covered = threading.Thread(target=lambda: out.append(hk.before_cap(3000, 16)))
    covered.start()
    covered.join(2)
    assert not covered.is_alive() and out == [3000], "rows under the boot prefix stay covered while a trim unmaps above"
    uncovered = threading.Thread(target=lambda: out.append(hk.before_cap(9000, 16)))
    uncovered.start()
    uncovered.join(2)
    assert not uncovered.is_alive() and out[1] == ((G // 512 - 32) // 16) * 16, "rows the trim took out of the book are NOT covered: the cap holds at the boot cover"
    gate.set()
    trimmer.join(10)


def test_b1_the_bookkeeping_wait_is_measured_and_the_lines_stay_event_driven():
    drv, st = _inline_stage()
    st.worker.run = lambda job: None
    hk.before_cap(3000, 16)
    entered, release = threading.Event(), threading.Event()

    def holder():
        with st.lock:
            entered.set()
            assert release.wait(10)

    th = threading.Thread(target=holder)
    th.start()
    assert entered.wait(10)
    caller = threading.Thread(target=lambda: hk.before_cap(3000, 16))
    caller.start()
    caller.join(0.3)
    assert caller.is_alive()
    release.set()
    caller.join(10)
    th.join(10)
    assert st.lock_wait_ms_max >= 200.0 and hk.stats()["lock_wait_ms_max"] >= 200.0
    assert any("WAIT the scheduler thread stood" in ln for ln in hk.LINES)


def test_hooks_the_replicated_event_points_are_wired():
    from pathlib import Path

    from flliper.srt import formhp_scheduler_hooks as SH
    from flliper.srt import formhp_seats as SE
    from flliper.srt import formhp_vram_haus as H

    seats = Path(SE.__file__).read_text()
    i = seats.index("def note_request_end(req: Any = None) -> None:")
    body = seats[i: seats.index("\n\n\n", i)]
    assert body.index("_hkv.note_request_end()") < body.index("rt = _RT"), "A-b: the hook stands before the runtime check"
    hooks = Path(SH.__file__).read_text()
    j = hooks.index("def round_tick(self) -> None:")
    rt = hooks[j:]
    assert rt.index("_hkv.event_due(self)") < rt.index("_mods = _TICK_MODS if _TICK_MODS is not None else _bind_tick_mods()")
    assert "retry_pending_on_event" not in Path(H.__file__).read_text(), "pass_start / request_end are no decision (and no wake) points of the cap"




def test_n1_the_events_are_a_request_end_a_finished_map_job_and_the_queue_and_idle_costs_nothing(monkeypatch):
    drv, st, alloc, sched, engaged = _deficit_flow(monkeypatch)
    hk._R.last_waiting = 0
    hk._R.event_flag = False                          # (the commit already saw this rank cover the ask and set it)
    sched.waiting_queue = []
    assert hk.event_due(sched) is False
    hk.note_request_end()                             # A-b: a request ended
    assert hk.event_due(sched) is True
    n = len(sched.calls)
    hk.event_tick(sched)
    assert len(sched.calls) == n + 1 and hk._R.event_flag is False
    assert hk.event_due(sched) is False
    sched.waiting_queue = [object()]                  # the waiting queue changed (an arrival)
    assert hk.event_due(sched) is True
    hk._R.last_waiting = 1
    hk._map_done_event()                              # Q2: a map job finished
    assert hk.event_due(sched) is True
    hk._R.deficit = None
    hk._R.event_flag = False
    assert hk.event_due(sched) is False
    hk.note_request_end()
    hk._map_done_event()
    assert hk._R.event_flag is False, "no deficit: neither a request end nor a finished job writes the flag"


def test_n1_the_event_with_a_peer_still_short_lifts_only_to_its_cover(monkeypatch):
    drv, st, alloc, sched, engaged = _deficit_flow(monkeypatch)
    hk.note_allocator(alloc, 16)
    sched.peer = lambda vals: [5000]
    hk.event_tick(sched)
    assert engaged[-1] == (5000, 16) and hk._R.deficit == 8000
    n = len(engaged)
    hk.event_tick(sched)                              # nothing moved: no new cap
    assert len(engaged) == n


def test_q2_a_successful_map_job_sets_the_event_and_rings_the_run_loop_bell(monkeypatch):
    from flliper.srt import formhp_runwake as RW

    rung = []
    monkeypatch.setattr(RW, "bell", lambda kind: rung.append(kind))
    drv, st, alloc, sched, engaged = _deficit_flow(monkeypatch, peer_cover=10 ** 9)
    hk.note_allocator(alloc, 16)
    # a refused first attempt leaves a deficit (this rank cannot map); the later retry succeeds
    drv.fail_always = True
    st.level_rows = st.high_water_rows = 0
    hk._R.deficit = 20000
    hk._R.ask = 20000
    st.ask_tokens, st.want_tokens, st.page_hint = 20000, 20000, 16
    st.worker.run = lambda job: job()
    hk.retry_pending(force=True)
    assert st.missing_bytes > 0 and hk._R.event_flag is False and rung == []
    drv.fail_always = False
    hk.on_release(st.missing_bytes)                   # the released bytes reach the missing ones: the retry maps and SUCCEEDS
    assert hk._R.event_flag is True and rung == ["hostkv"], "Q2: the job's success is the event, and the bell wakes the RUN loop"
    assert hk.event_due(sched) is True


def test_q2_a_job_that_finished_before_the_deficit_was_written_is_caught_at_the_commit(monkeypatch):
    from flliper.srt import formhp_runwake as RW

    rung = []
    monkeypatch.setattr(RW, "bell", lambda kind: rung.append(kind))
    drv, st = _inline_stage()
    st.ensure_rows(9000, why="mapped")                # the rows cover 8000 already (the job ran between before_cap and the verdict)
    hk._R.deficit = None
    hk._commit(3000, 8000, catch_up=True)             # the group cap came out below the ask (a peer was short)
    assert hk._R.deficit == 8000 and hk._R.event_flag is True and rung == ["hostkv"]


def test_q1_a_must_growth_maps_synchronously_so_the_relief_cap_is_never_below_the_need(monkeypatch):
    """The formb111 relief: the stage grows, ``_engage_kv_cap`` runs (NOT patched here), the allocation retries at once. The cap must stand at the need."""
    from flliper.srt import formhp_kv_elastic as K
    from flliper.srt.mem_cache import common as C

    class _Ex:
        def __init__(self):
            self.tokens, self.counters = 4000, {}

        def grow(self, tokens_to, *, sync_max=None, why="", waiting=""):
            self.tokens = tokens_to

    hk.reset_for_tests()
    hk.set_worker_inline(False)                       # the real page thread: nothing may be left to it
    monkeypatch.setenv("FLLIPER_FORMHP_KV_RELIEF_WAIT_S", "2")
    drv, st = _inline_stage(rows=400000)
    alloc = _CapStub()
    monkeypatch.setattr(V, "_kv_allocator", lambda s: alloc)
    monkeypatch.setattr(V, "_page_size", lambda s: 16)
    engaged = _engaged(monkeypatch)
    C.clear_extend_relief_providers()
    ms = SimpleNamespace(stage_tokens=(4000, 12000, 30000), stage=0, pending=None)
    sched = SimpleNamespace(_formhp_mem_sched=ms)
    K._register_kv_relief(sched, _Ex())
    gate = threading.Event()
    st.worker.run(gate.wait)                          # the page thread is parked: an asynchronous map would leave the cap at the cover
    freed = C._attempt_extend_relief(5000)
    gate.set()
    C.clear_extend_relief_providers()
    assert freed == 12000 - 4000
    assert engaged and engaged[-1][0] == 12000, f"the cap stands at the grown stage, not at the cover: {engaged}"
    assert hk.mapped_rows() >= 12032
    assert hk._R.deficit is None
    hk.set_worker_inline(True)


def test_q1_the_stage_grow_of_a_running_batch_is_a_must_growth_the_admission_grow_is_not():
    from pathlib import Path

    from flliper.srt import formhp_kv_elastic as KE

    text = Path(KE.__file__).read_text()
    i = text.index("hostram Q1: growth the RUNNING requests need")
    chunk = text[i: i + 900]
    assert "bool(rids) and int(used) + int(ms.air_tokens) > _tokens_before_grow" in chunk and "must_growth()" in chunk
    assert text.count("_tokens_before_grow = int(ex.tokens)") == 1


def test_q1_a_must_scope_is_thread_local_and_nests():
    assert hk.must_active() is False
    with hk.must_growth():
        with hk.must_growth():
            assert hk.must_active() is True
        assert hk.must_active() is True
        seen = []
        t = threading.Thread(target=lambda: seen.append(hk.must_active()))
        t.start()
        t.join(5)
        assert seen == [False], "another thread (the page thread) is never in the scope"
    assert hk.must_active() is False


def test_q1_a_must_growth_that_is_refused_physically_leaves_the_cap_at_the_cover_and_keeps_the_want():
    drv, st = _inline_stage()
    drv.fail_always = True
    t_eff = hk.before_cap(9000, 16, must=True)
    assert t_eff == ((G // 512 - 32) // 16) * 16 and st.want_tokens == 9000 and st.missing_bytes > 0
    assert any("MUST grow" in ln and "REFUSED" in ln for ln in hk.LINES)


def test_note_scheduler_names_a_group_of_more_than_one_rank():
    sched = _GroupSched()
    sched.ps = SimpleNamespace(tp_size=2)
    hk.note_scheduler(sched)
    assert any("WARN the group is 2 ranks" in ln for ln in hk.LINES)
    hk.reset_for_tests()
    s1 = _GroupSched()
    s1.ps = SimpleNamespace(tp_size=1)
    hk.note_scheduler(s1)
    assert not any("WARN the group is" in ln for ln in hk.LINES)


def test_q2_the_events_own_verdict_never_re_arms_itself_while_a_peer_stays_short(monkeypatch):
    drv, st, alloc, sched, engaged = _deficit_flow(monkeypatch)
    hk.note_allocator(alloc, 16)
    hk._R.event_flag = False
    for _ in range(5):
        hk.event_tick(sched)                          # the peer still covers 3000 only
        assert hk._R.event_flag is False and hk.event_due(sched) is False, "no per-iteration re-check"


def test_q1_a_must_growth_skips_the_group_collective(monkeypatch):
    drv, st = _inline_stage()
    st.ensure_rows(9000, why="mapped")
    alloc = _CapStub()
    sched = _GroupSched()
    hk.note_scheduler(sched)
    engaged = _engaged(monkeypatch)
    with hk.must_growth():
        V._engage_kv_cap(alloc, 8000, 16)
    assert sched.calls == [] and engaged == [(8000, 16)], "an emergency's entry is not replicated: no collective"
    V._engage_kv_cap(alloc, 8000, 16)
    assert len(sched.calls) == 1, "the ordinary stage event does join the verdict"


# ---------------------------------------------------------------- k) review re-check of bdaec23268: A1 (must engage at the stage tick), A2 (the must mapping's duration)
def test_a2_the_must_mapping_duration_is_in_the_grow_line_and_the_stats():
    drv, st = _inline_stage()
    real_create = drv.create

    def slow_create(size, device, loc):
        time.sleep(0.05)
        return real_create(size, device, loc)

    drv.create = slow_create
    assert hk.before_cap(9000, 16, must=True) == 9000
    s = hk.stats()
    assert s["must_grows"] == 1 and s["must_ms_max"] >= 40.0, s
    grow = [ln for ln in hk.LINES if "grow rows" in ln and "why=must 9000" in ln]
    assert len(grow) == 1 and "took=" in grow[0]
    took = float(grow[0].split("took=")[1].split("ms")[0])
    assert took >= 40.0, grow
    must = [ln for ln in hk.LINES if "MUST grow to 9000 tokens mapped synchronously" in ln]
    assert len(must) == 1 and "scheduler thread held" in must[0]


# ---------------------------------------------------------------- l) review re-check of 4b3d982225: B1 (no attempt per round), B2 (only the demand's rows), B3, H1 (pre-map), the tick by behaviour
def _deficit_state(monkeypatch, ask=60000, fail=True):
    """A rank whose admission-driven grow to ``ask`` was refused physically: the group cap stands at the boot cover, the stage ask is the whole stage."""
    drv, st = _inline_stage(rows=200000)
    alloc = _CapStub()
    engaged = _engaged(monkeypatch)
    drv.fail_always = fail
    V._engage_kv_cap(alloc, ask, 16)
    cover = ((G // 512 - 32) // 16) * 16
    assert hk._R.deficit == ask and hk._R.cap == cover and engaged == [(cover, 16)]
    return drv, st, alloc, engaged, cover


def test_b2_a_must_maps_only_the_rows_of_the_demand_and_the_rest_of_the_stage_goes_to_the_page_thread(monkeypatch):
    drv, st, alloc, engaged, cover = _deficit_state(monkeypatch, fail=False)
    drv.fail_always = False
    jobs = []
    st.worker.run = jobs.append                       # page jobs are collected: the synchronous part is what this test looks at
    # (the first refusal-free attempt of the admission grow was inline and mapped everything; undo it to model a job still pending)
    st.level_rows = st.high_water_rows = 0
    st.trim_rows(1, why="model: the page thread has not mapped yet")
    st.level_rows = st.high_water_rows = hk.rows_for_tokens(60000, 16)
    hk._R.cap, st.missing_bytes, st.freed_since, st.want_tokens, st.retry_queued = cover, 0, 0, None, False
    jobs.clear()                                      # (the trim above rang a release event: that job is not this test's)
    assert hk.must_engage(alloc, 16, cover + 1000) is True
    target = cover + 1008                             # the demand rounded up to the page
    cap_now = min(60000, ((hk.mapped_rows() - 32) // 16) * 16)
    assert engaged[-1] == (cap_now, 16) and cap_now >= target, engaged   # A1: the cap goes to what the mapped rows COVER (granule slack), not to the demand
    assert hk.mapped_rows() >= target + 32 and hk.mapped_rows() < hk.rows_for_tokens(60000, 16), "only the demand's rows map synchronously"
    assert hk._R.deficit == 60000 and hk._R.ask == 60000 and st.ask_tokens == 60000 and st.want_tokens == 60000, "the stage ask is still the whole stage"
    assert any(getattr(j, "__name__", "") == "_job" for j in jobs), "the rest maps on the page thread"
    for j in [j for j in jobs if getattr(j, "__name__", "") == "_job"]:
        j()
    assert hk.mapped_rows() >= 60032 and hk._R.event_flag is True, "the page job's success is the event that lifts the cap"


def test_b1_after_a_physical_refusal_no_attempt_per_round_while_the_demand_grows_until_bytes_are_released(monkeypatch):
    drv, st, alloc, engaged, cover = _deficit_state(monkeypatch)
    assert hk.must_engage(alloc, 16, cover + 500) is True and st.must_refused is True and hk._R.cap == cover   # the one refused must
    n = len(drv.calls)
    for d in range(cover + 600, cover + 600 + 50 * 40, 40):                  # N rounds, the demand grows every round
        assert hk.must_engage(alloc, 16, d) is False
    assert len(drv.calls) == n, "no driver access (no booking, no cuMemCreate, no room giver) while the refusal stands"
    drv.fail_always = False
    st.freed_since = st.missing_bytes - 1
    assert hk.must_engage(alloc, 16, cover + 5000) is False and len(drv.calls) == n
    hk.on_release(1)                                                         # the released bytes reach what the attempt lacked
    assert hk.must_engage(alloc, 16, cover + 5000) is True and len(drv.calls) > n
    assert engaged[-1][0] >= cover + 5008 and st.must_refused is False


def test_b3_the_refusal_block_ends_with_the_deficit(monkeypatch):
    drv, st, alloc, engaged, cover = _deficit_state(monkeypatch)
    hk.must_engage(alloc, 16, cover + 500)
    assert st.must_refused is True
    hk._commit(60000, 60000)                          # the group cap reached the ask: no deficit
    assert hk._R.deficit is None and st.must_refused is False and st.missing_bytes == 0
    drv.fail_always = True
    V._engage_kv_cap(alloc, 70000, 16)                # a later deficit starts clean
    assert hk._R.deficit == 70000 and st.must_refused is False


def test_h1_the_demand_approaching_the_cap_starts_the_pre_map_beside_the_rounds(monkeypatch):
    drv, st, alloc, engaged, cover = _deficit_state(monkeypatch, fail=False)
    sched = _GroupSched()
    sched._formhp_mem_sched = SimpleNamespace(air_tokens=400)
    hk.note_scheduler(sched)
    jobs = []
    st.worker.run = jobs.append
    st.level_rows = st.high_water_rows = 0
    st.trim_rows(1, why="model: nothing mapped beyond the boot rows")
    st.level_rows = st.high_water_rows = hk.rows_for_tokens(60000, 16)
    hk._R.cap, st.missing_bytes, st.freed_since, st.want_tokens, st.retry_queued = cover, 0, 0, 60000, False
    jobs.clear()                                      # (the trim above rang a release event: that job is not this test's)
    assert hk.must_engage(alloc, 16, cover - 2000) is False and jobs == [], "far below the cap: nothing"
    assert hk.must_engage(alloc, 16, cover - 100) is False
    assert any(getattr(j, "__name__", "") == "_job" for j in jobs), "within one air of the cap: the page thread maps the rest of the ask now"
    assert engaged[-1] == (cover, 16), "no must engage: the demand is still inside the cap"
    jobs.clear()
    st.retry_queued = False
    st.missing_bytes, st.freed_since = 4096, 0        # a refusal waits for a release: no pre-map attempt (it would fail again)
    assert hk.must_engage(alloc, 16, cover - 100) is False and jobs == []


def test_a1_the_stage_tick_engages_a_must_by_behaviour_when_the_running_demand_outgrows_the_cap(monkeypatch):
    import test_formhp_kvfloor_1101 as FT
    from flliper.srt import formhp_kv_elastic as KE

    KE.set_boot_tokens(None)
    KE.install(None)
    try:
        w, caps = FT._world(monkeypatch, floor=4)
        drv, st = _inline_stage(rows=200000)
        engaged = _engaged(monkeypatch)
        st.worker.run = lambda job: None
        alloc = _CapStub()
        s = FT._s(running=[FT._r("a1", 1500, out=10), FT._r("a2", 1500, base=10 ** 6, out=10)])
        s.token_to_kv_pool_allocator = alloc
        monkeypatch.setattr(V, "_kv_allocator", lambda sc: alloc)
        hk._R.deficit, hk._R.cap, hk._R.ask = 7000, 1000, 7000     # a refused admission grow left the cap at 1000 of 7000
        st.ask_tokens, st.want_tokens, st.page_hint, st.missing_bytes = 7000, 7000, 1, 0
        KE.scheduler_tick(s)                                       # the running seats hold ~3000 tokens: far above the cap
        assert any(t > 1000 for t, _p in engaged), f"the tick engaged a must: {engaged}"
        assert hk._R.deficit == 7000 and hk._R.ask == 7000, "the stage ask stays whole"
    finally:
        KE.set_boot_tokens(None)
        KE.install(None)


def test_b1_a_release_alone_unblocks_the_next_must(monkeypatch):
    drv, st, alloc, engaged, cover = _deficit_state(monkeypatch)
    assert hk.must_engage(alloc, 16, cover + 500) is True and st.must_refused is True
    drv.fail_always = False
    st.worker.run = lambda job: None                  # no page job: only the release accounting can unblock
    st.freed_since = st.missing_bytes - 1
    assert hk.must_engage(alloc, 16, cover + 700) is False and st.must_refused is True
    st.freed_since = st.missing_bytes
    assert hk.must_engage(alloc, 16, cover + 700) is True and st.must_refused is False
    assert engaged[-1][0] >= cover + 704 and engaged[-1][0] == min(60000, ((hk.mapped_rows() - 32) // 16) * 16)


# ---------------------------------------------------------------- m) review re-check of a99fe4af9b: A1 (cap = cover, refusal kept, no prefetch under a refusal), A2 (steps), A3 (event kick)
def _model_pending_rest(monkeypatch, ask=60000):
    """A deficit whose rest has NOT been mapped (the page job is parked): only the boot rows are mapped, the stage ask is the whole stage."""
    drv, st, alloc, engaged, cover = _deficit_state(monkeypatch, ask=ask, fail=False)
    jobs = []
    st.worker.run = jobs.append
    st.level_rows = st.high_water_rows = 0
    st.trim_rows(1, why="model: nothing mapped beyond the boot rows")
    st.level_rows = st.high_water_rows = hk.rows_for_tokens(ask, 16)
    hk._R.cap, st.missing_bytes, st.freed_since, st.want_tokens, st.retry_queued, st.must_refused = cover, 0, 0, ask, False, False
    jobs.clear()
    return drv, st, alloc, engaged, cover, jobs


def test_a1_after_a_successful_must_the_cap_is_the_cover_and_the_next_rounds_inside_it_run_no_must(monkeypatch):
    drv, st, alloc, engaged, cover, jobs = _model_pending_rest(monkeypatch)
    assert hk.must_engage(alloc, 16, cover + 1000) is True
    cap = ((hk.mapped_rows() - 32) // 16) * 16
    assert engaged[-1] == (cap, 16) and cap > cover + 1008 and hk._R.cap == cap, "the cap is what the mapped rows cover, granule slack included"
    n_lines = sum(1 for ln in hk.LINES if "MUST engage" in ln)
    for demand in range(cover + 1100, cap, 150):      # the next decode rounds: the demand (it carries the air) grows inside the slack
        assert hk.must_engage(alloc, 16, demand) is False
    assert sum(1 for ln in hk.LINES if "MUST engage" in ln) == n_lines, "no must per round"


def test_a1_a_must_success_does_not_forget_the_refusal_of_the_rest_and_forces_no_rest_attempt(monkeypatch):
    drv, st, alloc, engaged, cover = _deficit_state(monkeypatch)          # the admission grow to 60000 was refused physically
    missing = st.missing_bytes
    assert missing > 0 and st.want_tokens == 60000
    drv.fail_always = False                                               # a small map would work now, the big one still lacks bytes (no release came)
    jobs = []
    st.worker.run = jobs.append
    assert hk.must_engage(alloc, 16, cover + 500) is True
    assert st.missing_bytes == missing and st.want_tokens == 60000, "only a success that covers the want forgets the refusal that waits for it"
    assert st.refusal_waiting() is True
    assert not any(getattr(j, "__name__", "") == "_job" for j in jobs), "no forced rest attempt against a waiting refusal"


def test_a1_no_prefetch_while_a_refusal_waits_for_a_release(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_KV_STAGE_TOKENS", LADDER)
    drv, st = _inline_stage(rows=200000)
    jobs = []
    st.worker.run = jobs.append
    hk.before_cap(3000, 16)                           # covered by the boot rows
    assert any(getattr(j, "__name__", "") != "_job" for j in jobs) and jobs, "control: a covered ask queues the one-stage-ahead prefetch"
    jobs.clear()
    st.missing_bytes, st.freed_since, st.want_tokens = 4096, 0, 60000     # a refusal of the BIGGER want waits for a release
    hk.before_cap(3000, 16)
    assert jobs == [], "no prefetch under a refusal"
    assert st.missing_bytes == 4096, "a covered smaller ask does not forget the refusal of the bigger want"
    n = len(drv.calls)
    hk._prefetch_job(st, 60000, "queued earlier")     # a prefetch queued BEFORE the refusal runs into it: it does nothing
    assert len(drv.calls) == n


def test_a2_a_big_grow_maps_in_bounded_steps_and_a_later_refusal_keeps_the_earlier_steps(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_KV_HOST_STEP_MIB", "8")
    drv, st = _inline_stage(rows=200000)
    holds = []

    class _CountLock:
        def __init__(self, real):
            self.real = real

        def __enter__(self):
            self.real.acquire()
            holds.append(1)

        def __exit__(self, *a):
            self.real.release()

        def acquire(self, *a, **k):
            return self.real.acquire(*a, **k)

        def release(self):
            self.real.release()

    st.map_lock = _CountLock(st.map_lock)
    sizes = []
    real_create = drv.create

    def spy_create(size, device, loc):
        sizes.append(size)
        return real_create(size, device, loc)

    drv.create = spy_create
    res = st.ensure_rows(60032, why="big")
    assert res.refused is None and hk.mapped_rows() >= 60032
    assert len(holds) >= 4, f"one map_lock hold per step, not one for the whole rest: {len(holds)}"
    assert max(sizes) <= 8 * 2 ** 20, f"no single create beyond the step: {max(sizes)}"
    assert sum(1 for ln in hk.LINES if "grow rows" in ln and "why=big" in ln) == 1, "one grow line for the whole call"
    # a refusal in a later step: the earlier steps stay mapped, delta_bytes is what is still missing for the whole ask
    hk.reset_for_tests()                               # (alloc_host_staged keeps the first stage of the process: a second one needs a clean module)
    hk.set_worker_inline(True)
    drv2, st2 = _inline_stage(rows=200000)
    st2.room = None
    real2 = drv2.create
    n0 = drv2.n_create

    def dying_create(size, device, loc):
        if drv2.n_create >= n0 + 2:                    # two steps went through (one region each), every create after that fails
            raise RuntimeError("sim out of memory")
        return real2(size, device, loc)

    drv2.create = dying_create
    res2 = st2.ensure_rows(60032, why="big refused")
    assert res2.refused is not None and hk.mapped_rows() > 4096, "earlier steps stay mapped"
    assert res2.delta_bytes == st2._need_total(60032) > 0


def test_a3_a_request_end_starts_one_forced_attempt_on_the_page_thread_while_a_refusal_waits(monkeypatch):
    drv, st, alloc, engaged, cover = _deficit_state(monkeypatch)          # refused, waiting for a release
    assert st.refusal_waiting() is True
    sched = _GroupSched()
    hk.note_scheduler(sched)
    jobs = []
    st.worker.run = jobs.append
    hk.note_request_end()
    hk.event_tick(sched)
    assert sum(1 for j in jobs if getattr(j, "__name__", "") == "_job") == 1, "host RAM freed outside the konto: a request end retries once, on the page thread"
    jobs.clear()
    st.retry_queued = False
    st.missing_bytes, st.freed_since = 0, 0           # nothing waits: no forced attempt at the next event
    hk._R.deficit = hk._R.deficit or 60000
    hk.note_request_end()
    hk.event_tick(sched)
    assert not any(getattr(j, "__name__", "") == "_job" for j in jobs)


def test_a1_an_uncovered_admission_ask_forces_no_attempt_against_a_refusal_that_waits(monkeypatch):
    drv, st, alloc, engaged, cover, jobs = _model_pending_rest(monkeypatch)
    jobs.clear()
    st.missing_bytes, st.freed_since, st.want_tokens = 4096, 0, 60000        # the rest's refusal waits for a release
    hk.before_cap(9000, 16)                                                   # an uncovered ask: the cap holds at the cover, no failing attempt
    assert not any(getattr(j, "__name__", "") == "_job" for j in jobs)
    st.freed_since = 4096                                                     # released: the retry may run
    hk.before_cap(9000, 16)
    assert any(getattr(j, "__name__", "") == "_job" for j in jobs)


def test_the_on_line_names_what_the_page_id_door_does_not_cover():
    hk.reset_for_tests()
    hk.set_worker_inline(True)
    _stage()
    on = [ln for ln in hk.LINES if "ON: reserved VA" in ln]
    assert len(on) == 1 and "page-id door" in on[0] and "not against the mapped rows" in on[0]


# ---------------------------------------------------------------- n) review short check of hf7d6: A2 (one granule per step, hand-over to a must), A3 (MemAvailable once), NIEDRIG (no progress is a refusal)
def test_a2_the_default_step_is_one_granule_of_the_widest_region(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_KV_HOST_STEP_MIB", raising=False)
    drv, st = _inline_stage(rows=200000)
    assert st._step_rows() == G // 512, "one granule (2 MiB) of a 512-byte row region"
    sizes = []
    real = drv.create
    drv.create = lambda size, device, loc: (sizes.append(size), real(size, device, loc))[1]
    assert st.ensure_rows(30000, why="steps").refused is None
    assert sizes and max(sizes) <= G and len(sizes) >= 6, sizes
    monkeypatch.setenv("FLLIPER_FORMHP_KV_HOST_STEP_MIB", "8")
    assert st._step_rows() == 8 * 2 ** 20 // 512


def test_a2_a_concurrent_must_gets_the_map_lock_after_at_most_one_page_step_and_the_page_thread_stands_aside(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_KV_HOST_STEP_MIB", raising=False)
    drv, st = _inline_stage(rows=200000)
    log = []
    inside3, gate3 = threading.Event(), threading.Event()
    real = drv.create
    page_calls = [0]

    def create(size, device, loc):
        who = threading.current_thread().name
        log.append(who)
        if who == "page":
            page_calls[0] += 1
            if page_calls[0] == 3:
                inside3.set()
                assert gate3.wait(20)
        return real(size, device, loc)

    drv.create = create
    page = threading.Thread(target=lambda: st.ensure_rows(60032, why="page job"), name="page")
    must_out = []
    must = threading.Thread(target=lambda: must_out.append(st.ensure_rows(30032, why="must", measure=True, must=True)), name="must")
    page.start()
    assert inside3.wait(20)                                   # the page thread stands in step 3 (holds map_lock)
    must.start()
    for _ in range(2000):                                     # the must registers for the hand-over, then blocks on map_lock
        if st._must_tids:
            break
        time.sleep(0.005)
    assert st._must_tids
    gate3.set()
    must.join(30)
    page.join(30)
    assert must_out and must_out[0].refused is None and hk.mapped_rows() >= 60032
    k = log.index("must")
    assert log[:k] == ["page", "page", "page"], f"the must came right after the running step: {log[:k + 1]}"
    last_must = len(log) - 1 - log[::-1].index("must")
    assert all(w == "must" for w in log[k: last_must + 1]), "the page thread stood aside until the must was done"
    assert "page" in log[last_must + 1:], "and went on afterwards"
    assert st.lock_wait_ms_max >= 0.0 and not st._must_tids


def test_niedrig_a_step_without_progress_is_a_named_refusal_never_a_success(monkeypatch):
    drv, st = _inline_stage(rows=200000)
    monkeypatch.setattr(st, "_grow_step", lambda rows, rows_full, why, measure: (hk.EnsureResult(st.mapped_rows(), 0, None), 0.0))
    res = st.ensure_rows(20000, why="stuck")
    assert res.refused is not None and "no progress" in res.refused and res.delta_bytes > 0
    t_eff = hk.before_cap(20000, 16, must=True)
    assert t_eff == ((G // 512 - 32) // 16) * 16, "a must over rows nothing mapped keeps the cap at the cover"


def test_a3_the_event_kick_reads_memavailable_once_and_starts_only_when_it_reaches_the_missing_bytes(monkeypatch):
    drv, st, alloc, engaged, cover = _deficit_state(monkeypatch)
    sched = _GroupSched()
    hk.note_scheduler(sched)
    jobs = []
    st.worker.run = jobs.append
    st.missing_bytes, st.freed_since = 64 * MIB, 0
    reads = []
    kon = HK.konto()
    monkeypatch.setattr(kon, "avail_fn", lambda: reads.append(1) or 10 * MIB)        # less than the refusal lacked
    hk.note_request_end()
    hk.event_tick(sched)
    assert len(reads) == 1 and not any(getattr(j, "__name__", "") == "_job" for j in jobs), "an attempt destined to fail is not started"
    monkeypatch.setattr(kon, "avail_fn", lambda: reads.append(1) or 80 * MIB)
    hk.note_request_end()
    hk.event_tick(sched)
    assert len(reads) == 2 and sum(1 for j in jobs if getattr(j, "__name__", "") == "_job") == 1
    jobs.clear()
    st.retry_queued = False
    monkeypatch.setattr(kon, "avail_fn", lambda: None)                               # unreadable: allowed
    hk.note_request_end()
    hk.event_tick(sched)
    assert sum(1 for j in jobs if getattr(j, "__name__", "") == "_job") == 1


def test_a2_before_cap_must_registers_for_the_hand_over_and_leaves_it():
    drv, st = _inline_stage(rows=200000)
    seen = []
    real_grow = st._grow_step

    def spy(rows, rows_full, why, measure):
        seen.append(dict(st._must_tids))
        return real_grow(rows, rows_full, why, measure)

    st._grow_step = spy
    hk.before_cap(9000, 16, must=True)
    assert seen and all(threading.get_ident() in d for d in seen), "registered while its steps run"
    assert st._must_tids == {}, "and gone afterwards"
    seen.clear()
    hk.before_cap(20000, 16)                           # an ordinary (asynchronous) ask is no must: the job runs on the page thread, inline here
    assert all(not d for d in seen)
