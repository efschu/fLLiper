# SPDX-License-Identifier: Apache-2.0
"""formhp-xid31-1112 (boot hf6z, Xid 31 FAULT_PDE READ in the V100's expert arena at offset 11246 MiB, in the middle of LAND job 118): the granule ledger of the arena.

Source of the defect (read, not guessed): ``ChunkLedger`` counts every granule (a slot is 2.64 MiB, a granule 2 MiB: neighbour slots SHARE granules) and its doc said "not thread
safe, the caller serialises" -- but NOBODY serialised: the swap thread (LAND claims, ``end_job``'s releases), the serve loop (the COMMIT's ``release`` of outgoing experts) and the
lend thread all reach it. A lost read-modify-write on ``ref`` frees a granule a LIVE neighbour still stands on. T0.3 (LAND without a host sync per expert) turned the LAND from a
slow stream of claims into a burst, which is what made the overlap with the serve loop's releases likely.

Pinned here: (1) ONE re-entrant lock around every count change (the mutant without it is red: the lock must be owned inside the driver calls); (2) neighbours in a shared granule:
the first release keeps the granule, a double release is refused BY NAME (``ArenaReleaseRefused``, a ValueError subclass) and unmaps nothing; (3) ``V100Ingest._unclaim`` refuses a
slot that is not FREE (LANDED / LIVE) and waits for EVERY fence stream before the granules go; (4) ``end_job`` hands a failed expert's slot back behind ONE batch fence on the
landing stream(s) and the card's current stream; (5) the ring entry carries the first granule's address and the counts before / after (``addr``), the ARENA-EVENT line the
detail; (6) the V100 init exports the GPU core dump variables (on by default, ``DREI_V100_GPU_COREDUMP=0`` off, never a CPU core)."""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import os
import subprocess
import sys
import threading
from unittest import mock

import pytest
import torch

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import flliper.srt.mem_cache.kv_vmm_backing as backing  # noqa: E402
from flliper.srt.layers.moe import formhp_arena_1cat as A  # noqa: E402
from flliper.srt.layers.moe import formhp_arena_vmm as VM  # noqa: E402

from test_formhp_arena_ledger_1110 import SLOT, _covered, _fields  # noqa: E402
from v100lend_fakes import G, FakeDriver, _fake_torch  # noqa: E402

MOE = os.path.dirname(os.path.abspath(A.__file__))


@pytest.fixture
def env():
    drv = FakeDriver()
    with mock.patch.multiple(backing, _driver=lambda: drv, torch=_fake_torch()):
        yield drv


# ----------------------------------------------------------------------------------------------------------------------------- (1) the lock
def test_every_count_change_runs_under_the_ledger_lock(env):
    vf, _ = _fields(env)
    L = vf.ledger
    owned = []
    real_commit, real_decommit = L.arena.commit_span, L.arena.decommit_span

    def commit(*a, **k):
        owned.append(L._lk._is_owned())
        return real_commit(*a, **k)

    def decommit(*a, **k):
        owned.append(L._lk._is_owned())
        return real_decommit(*a, **k)

    L.arena.commit_span, L.arena.decommit_span = commit, decommit
    vf.claim("w13", 0, SLOT)
    vf.release("w13", 0, SLOT)
    vf.claim("w13", 0, SLOT)
    vf.release_many([("w13", 0, SLOT)])
    assert owned and all(owned), "a driver map / unmap outside the lock is the race of boot hf6z"


def test_concurrent_claims_and_releases_keep_the_counts_exact(env):
    vf, _ = _fields(env, slots=40)
    L = vf.ledger
    errs = []

    def swap_thread():          # LAND claims / end_job releases of its own slots (even slots)
        try:
            for _ in range(8):
                for s in range(0, 40, 2):
                    vf.claim("w13", s * SLOT, (s + 1) * SLOT)
                for s in range(0, 40, 2):
                    vf.release("w13", s * SLOT, (s + 1) * SLOT)
        except Exception as exc:  # noqa: BLE001
            errs.append(exc)

    def serve_thread():         # the COMMIT's releases of its slots (odd slots, sharing granules with the even ones)
        try:
            for _ in range(8):
                for s in range(1, 40, 2):
                    vf.claim("w13", s * SLOT, (s + 1) * SLOT)
                for s in range(1, 40, 2):
                    vf.release("w13", s * SLOT, (s + 1) * SLOT)
        except Exception as exc:  # noqa: BLE001
            errs.append(exc)

    ts = [threading.Thread(target=swap_thread), threading.Thread(target=serve_thread)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(timeout=120)
    assert not errs, errs
    assert not any(t.is_alive() for t in ts)
    assert L.ref == {} and L.committed_bytes() == 0 and L.experts_bytes() == 0       # every count came back to exactly zero


# ----------------------------------------------------------------------------------------------------------------------------- (2) neighbours
def test_neighbours_share_a_granule_the_first_release_keeps_it_the_last_frees_it(env):
    vf, _ = _fields(env)
    L = vf.ledger
    vf.claim("w13", 0, SLOT)                           # slot 0 -> granule 0
    vf.claim("w13", SLOT, 2 * SLOT)                    # slot 1 -> granules 0 (shared) and 1
    assert L.ref[("w13", 0)] == 2
    assert vf.release("w13", 0, SLOT) == 0             # slot 0 leaves: granule 0 stays for slot 1
    assert L.ref[("w13", 0)] == 1 and env.mapped(vf.base + vf.offsets["w13"]) is not None
    assert vf.release("w13", SLOT, 2 * SLOT) == 2 * G  # the last occupant: both granules go back
    # NOTE (why V100Ingest._unclaim checks the SLOT state): the ledger alone cannot tell slot 0's second release from slot 1's first while slot 1 holds count 1 -- the count
    # of a shared granule is shared. Only the owner of the slot table can refuse the second one (test_unclaim_refuses_a_slot_that_is_not_free...).


def test_a_release_that_would_fall_below_zero_changes_nothing_and_is_named(env):
    vf, _ = _fields(env)
    L = vf.ledger
    vf.claim("w13", SLOT, 2 * SLOT)                    # slot 1 only: granules 0 and 1
    vf.release("w13", SLOT, 2 * SLOT)
    assert L.ref == {}
    before = (dict(L.ref), dict(L.claimed), env.physical())
    with pytest.raises(VM.ArenaReleaseRefused, match="double release"):
        vf.release("w13", SLOT, 2 * SLOT)
    assert (dict(L.ref), dict(L.claimed), env.physical()) == before        # all-or-nothing
    with pytest.raises(VM.ArenaReleaseRefused):
        VM.release_slots(vf, {"w13": (vf.va("w13"), SLOT, 40)}, [1])
    assert any(d[4] < 0 for d in L.last_detail), "the refused call leaves its evidence (count after < 0)"


# ----------------------------------------------------------------------------------------------------------------------------- (3) _unclaim
class _Ev:
    log = []

    def __init__(self, name="ev"):
        self.name = name

    def record(self, st):
        _Ev.log.append(("record", getattr(st, "name", st)))

    def synchronize(self):
        _Ev.log.append(("sync", self.name))


class _St:
    def __init__(self, name):
        self.name = name


def _ing(state=A.FREE, owner=-1):
    ing = object.__new__(A.V100Ingest)
    ing.state = {0: [state, A.FREE]}
    ing.owner = {0: [owner, -1]}
    ing.stats = {}
    ing.dev = torch.device("cpu")
    calls = []

    class X:
        def release_slot(self, L, slot):
            calls.append(("release_slot", L, slot))

    ing.x = X()
    return ing, calls


def test_unclaim_refuses_a_slot_that_is_not_free_by_name_and_releases_nothing():
    for st, word in ((A.LANDED, "LANDED"), (A.LIVE, "LIVE")):
        ing, calls = _ing(state=st, owner=7)
        with pytest.raises(A.V100IngestError, match=f"still {word}"):
            ing._unclaim(0, 0)
        assert calls == [] and ing.stats["unclaim_refused"] == 1


def test_unclaim_waits_for_every_fence_stream_before_the_granules_go():
    _Ev.log = []
    ing, calls = _ing()
    fences = [_Ev("landing"), _Ev("round")]
    orig = ing.x.release_slot

    def rec(L, slot):
        _Ev.log.append(("release", L, slot))
        orig(L, slot)

    ing.x.release_slot = rec
    ing._unclaim(0, 0, fences)
    assert _Ev.log == [("sync", "landing"), ("sync", "round"), ("release", 0, 0)]


def test_fence_streams_records_one_event_per_distinct_stream(monkeypatch):
    _Ev.log = []
    monkeypatch.setattr(torch.cuda, "Event", _Ev)
    ing, _ = _ing()
    a, b = _St("landing"), _St("round")
    evs = ing._fence_streams(a, b, a, None)
    assert len(evs) == 2 and _Ev.log == [("record", "landing"), ("record", "round")]


def test_end_job_gives_a_failed_slot_back_behind_one_batch_fence_and_the_neighbour_stays_mapped():
    src = open(os.path.join(MOE, "formhp_arena_1cat.py"), encoding="utf-8").read()
    end = src[src.index("    def end_job(self)"):]
    end = end[:end.index("    def _write_slot")]
    assert "gfence = self._fence_streams(" in end and "torch.cuda.current_stream(self.dev)" in end        # landing stream(s) AND the card's current stream
    assert end.count("self._unclaim(L, slot, gfence)") == 1
    assert end.index("gfence = self._fence_streams(") < end.index("self._unclaim(L, slot, gfence)")      # the fence is recorded BEFORE the first slot goes
    assert "self.state[L][slot] = FREE" in end and end.index("self.state[L][slot] = FREE") < end.index("self._unclaim(L, slot, gfence)")


def test_release_waits_on_the_calling_threads_stream_too():
    src = open(os.path.join(MOE, "formhp_arena_1cat.py"), encoding="utf-8").read()
    rel = src[src.index("    def release(self, L: int, e: int"):]
    rel = rel[:rel.index("    def sync_g2l")]
    assert "cur = torch.cuda.current_stream(self.dev)" in rel and "self._unclaim(L, l, [ev] + (self._fence_streams(cur) if cur is not st else []) + self._before_unclaim(L, st))" in rel


# ----------------------------------------------------------------------------------------------------------------------------- (5) evidence
def test_the_ring_entry_carries_the_first_granules_address_and_counts_and_the_line_the_detail(env, tmp_path):
    import flliper.srt.formhp_arena_ackring as R

    vf, _ = _fields(env)
    lines = []
    vf.log = lines.append
    ring = vf.attach_ring(str(tmp_path), 3, capacity=64)
    assert ring is not None
    VM.claim_slot(vf, {"w13": (vf.va("w13"), SLOT, 40)}, 1, layer=5)             # slot 1 touches granules 0 (shared) and 1
    VM.release_slots(vf, {"w13": (vf.va("w13"), SLOT, 40)}, [1], None, layer=5)
    rd = R.AckRingReader(R.ring_path(str(tmp_path), 3))
    acks = [a for a in rd.drain() if a["ev"] in ("land", "release_many")]
    land, rel = acks[0], acks[1]
    assert land["ev"] == "land" and land["ref_before"] == 0 and land["ref_after"] == 1 and "va_mib" in land
    assert rel["ev"] == "release_many" and rel["ref_before"] == 1 and rel["ref_after"] == 0
    ev_lines = [l for l in lines if "FORMHP-ARENA-EVENT" in l and " ev=land " in l]
    assert ev_lines and " detail=w13:g0@" in ev_lines[-1] and "r0->1" in ev_lines[-1]
    assert R.pack_addr(5 << 20, 2, 1) & 0xFFFFFFFF == 5 and (R.pack_addr(0, 0, -1) >> 48) == 0xFFFF


def test_the_land_event_names_the_granules_of_every_field_and_the_mapping_changes_of_that_call(env):
    vf, _ = _fields(env)
    lines = []
    vf.log = lines.append
    rows = {"w13": (vf.va("w13"), SLOT, 40), "w2": (vf.va("w2"), SLOT // 2, 40)}
    VM.claim_slot(vf, rows, 1, layer=5)
    VM.release_slots(vf, rows, [1], None, layer=5)
    land = [l for l in lines if "FORMHP-ARENA-EVENT" in l and " ev=land " in l][-1]
    assert "w13:g0@" in land and "w2:g" in land                                  # formhp-xid31-1112 A3: both fields, not only the last one's detail
    assert " window=unsink@" in land and ",map@" in land                         # the un-sink -> map pair of that call, each with its VA
    rel = [l for l in lines if "FORMHP-ARENA-EVENT" in l and " ev=release_many " in l][-1]
    assert " window=unmap@" in rel and ",sinkmap@" in rel                        # the decommit's un-map -> sink map pair


def test_the_arena_trace_marks_one_calls_changes_only(env):
    vf, _ = _fields(env)
    ar = vf.arena
    m0 = ar.trace_mark()
    VM.claim_slot(vf, {"w13": (vf.va("w13"), SLOT, 40)}, 0, layer=1)
    m1 = ar.trace_mark()
    VM.claim_slot(vf, {"w13": (vf.va("w13"), SLOT, 40)}, 7, layer=1)
    first = ar.trace_since(m0)
    second = ar.trace_since(m1)
    assert first and second and len(second) < len(first) + len(second)
    assert all(e[0] >= m1 for e in second) and [e[2] for e in second][:1] == ["unsink"]


# ----------------------------------------------------------------------------------------------------------------------------- (6) core dump
def test_the_v100_init_exports_the_gpu_core_dump_variables():
    path = os.path.join(MOE, "formhp_v100_container", "v100_init.sh")
    txt = open(path, encoding="utf-8").read()
    assert "CUDA_ENABLE_COREDUMP_ON_EXCEPTION=1" in txt and "CUDA_ENABLE_CPU_COREDUMP_ON_EXCEPTION=0" in txt
    assert 'CUDA_COREDUMP_FILE=$EVD/v100-r$r-%h.%p.nvcudmp' in txt and 'DREI_V100_GPU_COREDUMP:-1' in txt
    assert '${CORE_ENV[@]+"${CORE_ENV[@]}"}' in txt                    # it reaches the peer's `env -i` start
    assert subprocess.run(["bash", "-n", path]).returncode == 0


# ----------------------------------------------------------------------------------------------------------------------------- review A2 (12.11.): the owner's view follows BEFORE the memory goes
def _release_world(monkeypatch, hook):
    _Ev.log = []
    monkeypatch.setattr(torch.cuda, "Event", _Ev)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev=None: _St("current"))
    ing, calls = _ing(state=A.LANDED, owner=5)
    ing.local_of = lambda L, e: 0
    ing._fence = {}
    ing._g2l_store = lambda L, e, v, st: _Ev.log.append(("g2l_store", e, v))
    ing._sync_experts_list = lambda L: None
    ing.stats = {"release": 0}
    ing.before_unclaim = hook
    orig = ing.x.release_slot
    ing.x.release_slot = lambda L, slot: (_Ev.log.append(("release", L, slot)), orig(L, slot))
    return ing


def test_release_gives_the_owners_view_a_turn_before_the_slots_memory_goes_and_waits_for_its_event(monkeypatch):
    seen = {}

    def hook(L, st):
        seen["state_when_called"] = ing.state[L][0]
        _Ev.log.append(("hook", L, getattr(st, "name", st)))
        return [_Ev("view-sync")]

    ing = _release_world(monkeypatch, hook)
    ing.release(0, 5, stream=_St("round"))
    assert seen["state_when_called"] == A.FREE                                  # the slot is FREE (the view derives from the table), its g2l clear is queued ...
    names = [e for e in _Ev.log]
    assert names.index(("g2l_store", 5, -1)) < names.index(("hook", 0, "round")) < names.index(("sync", "view-sync")) < names.index(("release", 0, 0))   # ... the view's event is waited for before the release
    assert ing.stats["release"] == 1


def test_release_many_waits_for_the_views_event_too_and_a_seat_without_a_view_is_as_before(monkeypatch):
    ing = _release_world(monkeypatch, lambda L, st: [_Ev("view-sync")])
    ing.x.release_slots = lambda L, slots, fence: _Ev.log.append(("release_slots", L, list(slots), fence))
    ing.state = {0: [A.LANDED, A.LANDED]}
    ing.owner = {0: [5, 6]}
    ing.local_of = lambda L, e: {5: 0, 6: 1}[int(e)]
    ing.release_many(0, [5, 6], stream=_St("round"))
    rel = [i for i, e in enumerate(_Ev.log) if e[0] == "release_slots"]
    syn = [i for i, e in enumerate(_Ev.log) if e == ("sync", "view-sync")]
    assert syn and rel and syn[0] < rel[0]
    ing2 = _release_world(monkeypatch, None)                                    # no view: no extra wait, the old single call
    ing2.x.release_slots = lambda L, slots, fence: _Ev.log.append(("release_slots", L, list(slots), "plain"))
    ing2.state = {0: [A.LANDED, A.LANDED]}
    ing2.owner = {0: [5, 6]}
    ing2.local_of = lambda L, e: {5: 0, 6: 1}[int(e)]
    ing2.release_many(0, [5, 6], stream=_St("round"))
    assert ("release_slots", 0, [0, 1], "plain") in _Ev.log


def test_mutant_release_without_the_before_unclaim_hook_is_red(monkeypatch):
    called = []
    ing = _release_world(monkeypatch, lambda L, st: called.append(L) or [_Ev("view-sync")])
    monkeypatch.setattr(A.V100Ingest, "_before_unclaim", lambda self, L, st: [])
    ing.release(0, 5, stream=_St("round"))
    with pytest.raises(AssertionError):
        assert called == [0]


def test_the_peer_wires_the_hook_and_its_body_syncs_the_view_on_the_round_stream_then_records_an_event():
    import ast as _ast

    src = open(os.path.join(MOE, "formhp_v100_peer.py"), encoding="utf-8").read()
    w = src[src.index("    def _wire_arena_free_hook(self)"):src.index("    def _resync_pf_after_free(self")]
    assert "ing.before_unclaim = self._pf_sync_before_unclaim" in w
    body = w[w.index("    def _pf_sync_before_unclaim"):]
    assert body.index("self._sync_g2l_pf([L])") < body.index("ev.record(st)") and "torch.cuda.stream(st)" in body
