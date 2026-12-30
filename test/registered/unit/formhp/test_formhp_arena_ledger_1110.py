# SPDX-License-Identifier: Apache-2.0
"""S5b v3 core (nothing held in advance, every MiB an expert place, the Hauptverteiler decides): the CHUNK LEDGER of an expert arena on VMM.

The fake driver below is the one of the v100lend tests: it keeps the device's invariants (a VA chunk is mapped once, an un-map names a mapped chunk, physical bytes =
created and not released) and COUNTS commits and decommits. Real ``KvVmmArena`` over it.

  (1) boot: nothing is committed (physical 0 + the one replacement page); every granule of every field is covered by the page; ``FORMHP-ARENA`` says free_unused 0;
  (2) claim: an occupant backs exactly the granules it touches (a slot smaller than a granule shares one: backed once, kept until the LAST occupant leaves);
      release: the memory goes back to the driver, the VA stays covered, NVML-free rises by exactly that;
  (3) refcount over LAND / eviction (displacement) / LEND / RETURN in every order: the physical bytes always equal 2 MiB x granules with a count;
  (4) a refused backing (device OOM) rolls the WHOLE claim back: no granule counted, none half-mapped;
  (5) a double release is an error, not a negative count;
  (6) MUTANT "full boot commit" (demand=False, the v2 path): the boot line shows free_unused > 0 and the ledger is absent -- the acceptance test below is red on it.
Acceptance (the evidence line): free_unused_mib < ONE granule per field after any sequence."""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import os
import sys
from unittest import mock

import pytest
import torch

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import flliper.srt.mem_cache.kv_vmm_backing as backing  # noqa: E402
from flliper.srt.layers.moe import formhp_arena_vmm as VM  # noqa: E402

from v100lend_fakes import G, MIB, FakeDriver, _fake_torch  # noqa: E402

SLOT = 1638400          # w13 bytes of one expert (1.5625 MiB): smaller than a granule, 5 slots do not tile granules


@pytest.fixture
def env():
    drv = FakeDriver()
    with mock.patch.multiple(backing, _driver=lambda: drv, torch=_fake_torch()):
        yield drv


class _Dev:
    index = 0


def _fields(env, demand=True, slots=40, log=lambda s: None):
    sizes = {"w13": slots * SLOT, "w2": slots * (SLOT // 2)}
    kv = backing
    # VmmFields asks the device attributes; a stand-in tensor_of skips the real device (the CPU double) but keeps the real arena
    vf = VM.VmmFields(torch.device("cpu"), sizes, kv=kv, tensor_of=lambda f, o, nb, dt, sh: torch.zeros(sh, dtype=dt), log=log, demand=demand)
    if vf.ledger is not None:
        vf.ledger.zero = None
    return vf, sizes


def _covered(env, vf, field, nbytes):
    base = vf.base + vf.offsets[field]
    return all(env.mapped(base + i * G) is not None for i in range(-(-nbytes // G)))


def test_boot_commits_nothing_and_covers_every_granule_with_the_one_page(env):
    vf, sizes = _fields(env)
    assert env.physical() == G, "only the replacement page exists as physical memory"          # the 0xFF page
    assert vf.arena.backed_bytes == 0 and vf.ledger.committed_bytes() == 0
    assert all(_covered(env, vf, f, n) for f, n in sizes.items()), "an uncovered VA is a fault for a stray read"
    line = vf.arena_line(3)
    assert "committed_mib=0.0" in line and "experts_mib=0.0" in line and "free_unused_mib=0.0" in line and "sink_pages=1" in line and f"granule_kib={G >> 10}" in line


def test_a_claim_backs_exactly_the_granules_it_touches_and_a_shared_granule_stays_until_the_last_occupant_leaves(env):
    vf, _ = _fields(env)
    n0 = env.physical()
    b = vf.claim("w13", 0, SLOT)                         # slot 0: bytes [0, 1.5625 MiB) -> granule 0
    assert b == G and env.physical() == n0 + G
    assert vf.claim("w13", SLOT, 2 * SLOT) == G          # slot 1: [1.5625, 3.125) MiB -> granules 0 (shared) and 1: only granule 1 is new
    assert env.physical() == n0 + 2 * G and vf.ledger.ref[("w13", 0)] == 2
    assert vf.release("w13", 0, SLOT) == 0               # granule 0 still has slot 1
    assert env.physical() == n0 + 2 * G
    assert vf.release("w13", SLOT, 2 * SLOT) == 2 * G    # the last occupant: both granules go back
    assert env.physical() == n0 and vf.ledger.committed_bytes() == 0
    assert _covered(env, vf, "w13", 2 * SLOT), "released memory is covered by the page again, the VA never moves"


def test_physical_bytes_always_equal_the_granules_with_a_count_over_land_displacement_lend_and_return(env):
    import random

    vf, sizes = _fields(env)
    L = vf.ledger
    base_phys = env.physical()
    rnd = random.Random(1110)
    occupied = set()
    for step in range(400):
        s = rnd.randrange(0, 40)
        lo, hi = s * SLOT, (s + 1) * SLOT
        if s in occupied:
            vf.release("w13", lo, hi)           # displacement or a lend of this slot
            occupied.discard(s)
        else:
            vf.claim("w13", lo, hi)             # LAND / RETURN
            occupied.add(s)
        want = len({c for t in occupied for c in range((t * SLOT) // G, -(-((t + 1) * SLOT) // G))})
        assert env.physical() == base_phys + want * G and L.committed_bytes() == want * G
        assert L.experts_bytes() == len(occupied) * SLOT
        assert L.free_unused_bytes() == want * G - len(occupied) * SLOT      # exact: scattered occupants waste the rest of their granules (physics, not a leak)
    assert _covered(env, vf, "w13", 40 * SLOT)


def test_dense_placement_the_hosts_lowest_free_slot_keeps_free_unused_under_one_granule_per_field(env):
    """The acceptance of the evidence line holds for the placement the Hauptverteiler makes (lowest free slot on land, highest on displacement): the waste is the
    boundary granule only."""
    import random

    vf, _ = _fields(env)
    L = vf.ledger
    rnd = random.Random(7)
    occupied = []
    for _ in range(300):
        if occupied and (rnd.random() < 0.45 or len(occupied) == 40):
            s = max(occupied)
            vf.release("w13", s * SLOT, (s + 1) * SLOT)
            occupied.remove(s)
        else:
            s = min(set(range(40)) - set(occupied))
            vf.claim("w13", s * SLOT, (s + 1) * SLOT)
            occupied.append(s)
        assert L.free_unused_bytes() < G, (len(occupied), L.free_unused_bytes())


def test_a_refused_backing_rolls_the_whole_claim_back(env):
    vf, _ = _fields(env)
    vf.claim("w13", 0, SLOT)
    n_phys, n_ref = env.physical(), dict(vf.ledger.ref)
    env.oom_after_creates = env.creates + 1             # the first new granule of the claim is created, the second is refused
    with pytest.raises(VM.ArenaCommitRefused) as ei:
        vf.claim("w13", 4 * SLOT, 8 * SLOT)             # needs several new granules
    assert env.physical() == n_phys and vf.ledger.ref == n_ref, "no granule counted, none left backed"
    assert "OutOfMemory" in ei.value.code or "OUT_OF_MEMORY" in str(ei.value) or ei.value.code
    assert _covered(env, vf, "w13", 8 * SLOT)
    env.oom_after_creates = None
    assert vf.claim("w13", 4 * SLOT, 8 * SLOT) > 0     # the retry at the next event works


def test_a_double_release_is_an_error(env):
    vf, _ = _fields(env)
    vf.claim("w13", 0, SLOT)
    vf.release("w13", 0, SLOT)
    with pytest.raises(ValueError, match="double release"):
        vf.release("w13", 0, SLOT)


def test_mutant_the_full_boot_commit_is_red_against_the_acceptance(env):
    """demand=False is the v2 path: every cap slot backed at the boot. The acceptance (nothing held in advance) must fail on it."""
    vf, sizes = _fields(env, demand=False)
    assert vf.ledger is None
    assert env.physical() == G + sum(-(-n // G) * G for n in sizes.values()), "v2: the whole field is backed at the boot"
    with pytest.raises(AssertionError):
        assert env.physical() == G, "nothing may be held in advance"             # the v3 boot assertion of the first test, on the mutant
    assert "free_unused_mib=-1" in vf.arena_line(3) and "FULL boot commit" not in vf.arena_line(3)


def test_the_arena_line_keeps_its_wording(env):
    vf, _ = _fields(env)
    vf.claim("w13", 0, SLOT)
    line = vf.arena_line(4, lend_tail=2 * MIB)
    for key in ("FORMHP-ARENA card=4", "reserved_mib=", "committed_mib=2.0", "experts_mib=1.6", "free_unused_mib=0.4", "lend_tail_mib=2.0", "sink_pages=1", "granule_kib=2048"):
        assert key in line, line


# ---- the slot spans / the lend on a demand arena ------------------------------------------------------------------------------------------------------------------
def _rows(vf, L=0, cap=40, a=0):
    """The ``field_rows`` of a layer that starts at expert slot ``a`` of the arena: {field: (VA of the layer's first row, bytes of ONE expert, cap)}."""
    per = {"w13": SLOT, "w2": SLOT // 2}
    return {f: (vf.va(f, a * per[f]), per[f], cap) for f in per}


def test_slot_spans_are_the_rows_the_lend_uses_and_claim_release_slot_move_all_fields_together(env):
    vf, _ = _fields(env)
    rows = _rows(vf, a=4)
    spans = VM.slot_spans(vf, rows, 3)
    assert spans == [("w13", (4 + 3) * SLOT, (4 + 4) * SLOT), ("w2", (4 + 3) * (SLOT // 2), (4 + 4) * (SLOT // 2))]
    n0 = env.physical()
    got = VM.claim_slot(vf, rows, 3)
    assert got == env.physical() - n0 and got > 0 and vf.ledger.experts_bytes() == SLOT + SLOT // 2
    assert VM.release_slot(vf, rows, 3) == got and env.physical() == n0
    with pytest.raises(ValueError):
        VM.slot_spans(vf, rows, 40)                                   # outside the layer's cap


def test_claim_slot_is_all_or_nothing_across_the_fields(env):
    vf, _ = _fields(env)
    rows = _rows(vf)
    real = vf.ledger.claim
    calls = []

    def flaky(field, lo, hi):
        calls.append(field)
        if field == "w2":
            raise VM.ArenaCommitRefused("w2 refused", "OOM")
        return real(field, lo, hi)

    vf.ledger.claim = flaky
    n0, ref0 = env.physical(), dict(vf.ledger.ref)
    with pytest.raises(VM.ArenaCommitRefused):
        VM.claim_slot(vf, rows, 5)
    assert calls == ["w13", "w2"] and env.physical() == n0 and vf.ledger.ref == ref0, "the first field's backing is rolled back with the refusal"


def test_a_demand_arena_has_nothing_to_unmap_at_a_lend_and_nothing_to_map_at_a_return(env):
    """The bytes of a slot nobody owns are already given back (they went with the displaced expert): the lend is the SLOT STATE (LENT), not a memory event."""
    from flliper.srt import formhp_peer_rows as PR

    vf, _ = _fields(env)
    fields = {f: (vf.va(f), vf.offsets[f], vf.sizes[f]) for f in vf.sizes}
    be = PR.ReleaseBackend(vf.arena, fields, demand=True)
    va = vf.va("w13", 10 * SLOT)
    n0 = env.physical()
    assert be.lend_range(va, 6 * SLOT) == 0 and be.back_range(va, 6 * SLOT) == 0 and env.physical() == n0 and be.released_bytes() == 0
    with pytest.raises(PR.ReleaseError):
        be.lend_range(vf.base + (1 << 40), SLOT)                       # a range outside every field is still refused
    old = PR.ReleaseBackend(vf.arena, fields)                          # the v2 backend un-maps (nothing backed here, so 0 as well) -- the flag is what differs
    assert old.demand is False


def test_the_peer_picks_the_demand_backend_from_the_fields_flag():
    src = open(os.path.join(os.path.dirname(VM.__file__), "formhp_v100_peer.py")).read()
    assert 'demand=bool(getattr(vm, "demand", False))' in src


def test_every_expert_form_claims_a_slot_when_it_places_an_expert():
    """Pin the wiring in the source: the four forms place experts only after ``claim_slot`` (the fast form's loop, the grouped form's loop, tm and int4), and the lazy
    ingests claim before they write and un-claim when the LAND fails."""
    moe = os.path.dirname(VM.__file__)
    for name, n in (("formhp_v100_experts.py", 2), ("formhp_v100_experts_tm.py", 1), ("formhp_v100_experts_int4.py", 1)):
        text = open(os.path.join(moe, name)).read()
        assert text.count("self.claim_slot(L, l)") == n, name
        assert text.count("def claim_slot") >= 1 and text.count("def release_slot") >= 1, name
    for name in ("formhp_arena_1cat.py", "formhp_arena_1cat_raw.py"):
        text = open(os.path.join(moe, name)).read()
        assert "self._claim(L, slot)" in text and "self._unclaim(L, slot" in text and ("self._unclaim(L, l, ev)" in text or "self._unclaim(L, l, [ev]" in text), name   # xid31-1112: the un-claims now carry fences


# ---- VMM-DRIFT: yield 0 expected on a demand card; the host registry zeroes the ceiling for it -------------------------------------------------------------------
def test_the_drift_guard_expects_zero_yield_on_a_demand_arena_and_the_shared_formula_otherwise(env):
    from flliper.srt import formhp_peer_rows as PR

    vf, _ = _fields(env)
    fields = {f: (vf.va(f), vf.offsets[f], vf.sizes[f]) for f in vf.sizes}
    say = []
    per = {"w13": SLOT, "w2": SLOT // 2}
    layers = {0: (0, 40)}
    for demand in (True, False):
        be = PR.ReleaseBackend(vf.arena, fields, demand=demand)
        lend = PR.ReleaseLend(be, {}, 3, None, layers=layers, nsh=1, per_sub_vmm=per, logf=say.append)
        assert lend.predicted_yield({0: 10}) == (0 if demand else PR.plan_yield(layers, {0: 10}, 1, per, be.granule))
    lend = PR.ReleaseLend(PR.ReleaseBackend(vf.arena, fields, demand=True), {}, 3, None, layers=layers, nsh=1, per_sub_vmm=per, logf=say.append)
    assert lend._drift_guard({0: 10}, 0) == 0.0 and lend.stats["drift_events"] == 0 and not say           # measured 0 == predicted 0: silent
    assert lend._drift_guard({0: 10}, 6 * G) == 6.0 * 2 and lend.stats["drift_events"] == 1               # a demand card that released 12 MiB: named
    assert say and "VMM-DRIFT" in say[-1] and "mode=demand" in say[-1] and "predicted_mib=0.0" in say[-1]
    old = PR.ReleaseLend(PR.ReleaseBackend(vf.arena, fields, demand=False), {}, 3, None, layers=layers, nsh=1, per_sub_vmm=per, logf=say.append)
    pred = old.predicted_yield({0: 10})
    assert old._drift_guard({0: 10}, pred) == 0.0 and old._drift_guard({0: 10}, pred - 4 * G) == -8.0       # mutant 'the release backend gave back less than the formula': named


def test_the_host_registry_keeps_the_tail_yield_of_a_demand_geometry_as_the_value_of_displacing_it():
    from flliper.srt import formhp_peer_release as REL

    geo = {"v": 2, "backend": "release", "why": "registered", "granule": G, "chunk": G, "nsh": 4, "expert_bytes": 2764848,
           "fields": {"w13": {"per_sub": 409600, "vmm": 1}, "w2": {"per_sub": 204800, "vmm": 1}}, "layers": [[0, 0, 40], [1, 160, 40]]}
    full, why = REL.parse_geometry(dict(geo, demand=0))
    dem, why2 = REL.parse_geometry(dict(geo, demand=1))
    assert full is not None and dem is not None and not full.demand and dem.demand
    assert REL.layer_yield(full, 0, 40) > 0 and REL.layer_yield(dem, 0, 40) == REL.layer_yield(full, 0, 40) and REL.layer_yield(dem, 1, 10) == REL.layer_yield(full, 1, 10)
    # the victim run's gain is realised at the DISCARD (immediate decommit), so the planner's ceiling stays; only the LEND-time measurement is 0 (the drift guard)
    assert REL.parse_geometry(geo)[0].demand is False                 # no field = the v2 meaning


def test_the_claim_path_has_no_host_ram_staging_for_stage_bytes():
    """The rule (PF2b, 10.11.): a stage's bytes come P2P from the card they lie on (dense from the 5090, experts from their card), never through host RAM. The v3 claim only BACKS the
    slot's own granules in the arena (cuMemMap of a fresh handle + a device-side zero); where the bytes come from stays the LAND path's (the lane / BAR1 half of the arena hook),
    which v3 does not touch. Pinned: nothing of the ledger / claim helpers allocates pinned or CPU memory, and the offload of graph pools (scratch content) is the only RAM use."""
    import ast
    import inspect

    from flliper.srt.layers.moe import formhp_arena_1cat as ING
    from flliper.srt.layers.moe import formhp_arena_1cat_raw as RAW

    srcs = [inspect.getsource(VM.ChunkLedger), inspect.getsource(VM.claim_slot), inspect.getsource(VM.release_slot), inspect.getsource(VM.VmmFields._zero_va)]
    for cls in (ING.V100Ingest, RAW.V100RawIngest):
        srcs += [inspect.getsource(cls._claim), inspect.getsource(cls._unclaim)]
    for src in srcs:
        for node in ast.walk(ast.parse(__import__("textwrap").dedent(src))):
            if isinstance(node, ast.Attribute):
                assert node.attr not in ("pin_memory", "cpu", "numpy", "from_numpy", "tobytes"), node.attr
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                assert node.value != "cpu"


# ---- release_many: a victim RUN is ONE grouped decommit per run, waited for by an event ------------------------------------------------------------------------------
class _Ev:
    def __init__(self):
        self.n = 0

    def synchronize(self):
        self.n += 1


def _spy(vf):
    calls = []
    real = vf.arena.decommit_span

    def spy(off, lo, hi, **kw):
        calls.append((off, lo, hi, "after" in kw))
        return real(off, lo, hi, **kw)
    vf.arena.decommit_span = spy
    return calls


def test_release_many_gives_a_contiguous_run_back_with_one_decommit_per_field_and_the_same_bytes_as_single_releases(env):
    vfa, _ = _fields(env)
    vfb, _ = _fields(env)
    rows_a, rows_b = _rows(vfa), _rows(vfb)
    for s in range(12):
        VM.claim_slot(vfa, rows_a, s)
        VM.claim_slot(vfb, rows_b, s)
    one_by_one = sum(VM.release_slot(vfb, rows_b, s) for s in range(4, 12))
    calls = _spy(vfa)
    ev = _Ev()
    got = VM.release_slots(vfa, rows_a, list(range(4, 12)), ev)
    assert got == one_by_one and got > 0
    assert vfa.ledger.committed_bytes() == vfb.ledger.committed_bytes() and vfa.ledger.ref == vfb.ledger.ref
    assert len(calls) == 2, f"one decommit per field for one contiguous run, got {calls}"      # w13 and w2
    assert all(c[3] for c in calls) and ev.n == 2, "waited for by the event, per call"


def test_release_many_groups_scattered_slots_into_runs_and_shared_granules_stay(env):
    vf, _ = _fields(env)
    rows = _rows(vf)
    for s in range(20):
        VM.claim_slot(vf, rows, s)
    calls = _spy(vf)
    VM.release_slots(vf, rows, [0, 1, 2, 3, 4, 5, 12, 13, 14, 15, 16, 17], _Ev())
    w13 = [c for c in calls if c[0] == vf.offsets["w13"]]
    assert len(w13) == 2 and w13[0][1] < w13[1][1], f"two separate runs of granules in w13: {w13}"
    # a granule that still has an occupant (slot 6 shares granule 4 with slot 5 etc.) is not given back
    assert all(vf.ledger.ref.get(("w13", c), 0) >= 1 for c in range((6 * SLOT) // G, -(-(12 * SLOT) // G) - 1))


def test_release_many_is_all_or_nothing_on_a_double_release(env):
    vf, _ = _fields(env)
    rows = _rows(vf)
    for s in range(6):
        VM.claim_slot(vf, rows, s)
    VM.release_slot(vf, rows, 3)
    before, claimed = dict(vf.ledger.ref), dict(vf.ledger.claimed)
    with pytest.raises(ValueError, match="double release"):
        VM.release_slots(vf, rows, [1, 2, 3], _Ev())
    assert vf.ledger.ref == before and vf.ledger.claimed == claimed, "the counts of slots 1 and 2 are untouched"


def test_a_fence_replaces_the_device_wide_synchronize_in_decommit_span(env):
    calls = {"dev": 0}
    t = _fake_torch()
    t.cuda.synchronize = lambda *a, **k: calls.__setitem__("dev", calls["dev"] + 1)
    with mock.patch.object(backing, "torch", t):
        vf, _ = _fields(env)
        rows = _rows(vf)
        for s in range(8):
            VM.claim_slot(vf, rows, s)
        n0 = calls["dev"]
        ev = _Ev()
        VM.release_slots(vf, rows, [2, 3, 4, 5], ev)
        assert calls["dev"] == n0 and ev.n >= 1, "no device-wide synchronize while a fence is given"
        VM.release_slot(vf, rows, 6)                                 # the single release without a fence keeps the old (safe) behaviour
        assert calls["dev"] > n0


def test_the_ingests_release_many_is_one_event_for_the_run_and_wired_to_the_grouped_release():
    import inspect

    from flliper.srt.layers.moe import formhp_arena_1cat as ING
    from flliper.srt.layers.moe import formhp_arena_1cat_raw as RAW

    for cls in (ING.V100Ingest, RAW.V100RawIngest):
        src = inspect.getsource(cls.release_many)
        assert src.count("torch.cuda.Event()") == 1 and "_unclaim_many" in src and "name a slot twice" in src
        assert "release_slots" in inspect.getsource(cls._unclaim_many)


# ---- arena3 account contract (roomoom, 10.11.): gapless seq per card, signed delta_bytes, committed_mib as the cross-check, FORMHP-ARENA-EVENT as the measuring line --------------
def test_the_boot_line_carries_seq_1_and_committed_zero(env):
    said = []
    vf, _ = _fields(env, log=said.append)
    line = vf.arena_line(0)
    assert vf.seq == 1 and " seq=1" in line and "committed_mib=0.0" in line and vf.last_ack is None


def _lender(env, vf, cap=20, layers=2):
    import numpy as np

    from flliper.srt import formhp_peer_rows as PR
    from flliper.srt.layers.moe import formhp_arena_1cat as ING

    per = {"w13": SLOT, "w2": SLOT // 2}
    fields = {f: (vf.va(f), vf.offsets[f], vf.sizes[f]) for f in vf.sizes}
    backend = PR.ReleaseBackend(vf.arena, fields, demand=True, events=vf.event)
    ing = object.__new__(ING.V100Ingest)
    ing.cap = {L: cap for L in range(layers)}
    ing.owner = {L: np.full(cap, -1, dtype=np.int32) for L in range(layers)}
    ing.state = {L: np.array([ING.FREE] * cap, dtype=np.int8) for L in range(layers)}
    ing.E, ing.dev = 512, "cpu"
    rows = {L: _rows(vf, L, cap, L * cap) for L in range(layers)}
    lend = PR.ReleaseLend(backend, {L: (0, PR.SimpleLayout(r)) for L, r in rows.items()}, 3, ing, layers={L: (L * cap, cap) for L in range(layers)}, nsh=1,
                          per_sub_vmm=per, logf=lambda m: None)
    return PR, lend, rows


def test_seq_is_gapless_over_land_release_lend_return_and_every_nack_and_the_deltas_sum_to_committed(env):
    said = []
    vf, _ = _fields(env, log=said.append)
    PR, lend, rows = _lender(env, vf)
    acks = []

    def take(x):
        acks.append(x if isinstance(x, dict) else x.arena)

    for s in (0, 1, 2, 7):                                         # LAND x4 (slots 0-2 share granules)
        VM.claim_slot(vf, rows[0], s, layer=0)
        take(vf.last_ack)
    VM.claim_slot(vf, rows[1], 3, layer=1)
    take(vf.last_ack)
    VM.release_slots(vf, rows[0], [0, 1], layer=0)                 # release_many
    take(vf.last_ack)
    take(lend.apply(PR.rows_cells(3, {0: 10, 1: 10}), PR.OP_LEND | (1 << 2)))      # LEND (nothing above the rows kept is LIVE)
    take(lend.apply(PR.rows_cells(3, {0: 10, 1: 10}), PR.OP_RETURN | (1 << 2)))    # RETURN
    res = lend.apply(PR.rows_cells(3, {9: 1}), PR.OP_LEND | (1 << 2))              # NACK: a layer this card does not have
    assert res.nack is not None
    take(res)
    real = vf.ledger.claim

    def refuse(field, lo, hi):
        raise VM.ArenaCommitRefused("no memory", "OOM")

    vf.ledger.claim = refuse
    with pytest.raises(VM.ArenaCommitRefused):
        VM.claim_slot(vf, rows[1], 15, layer=1)                    # NACK of a LAND
    take(vf.last_ack)
    vf.ledger.claim = real
    with pytest.raises(ValueError):
        VM.release_slots(vf, rows[0], [11], layer=0)               # NACK of a release (a double / foreign release)
    take(vf.last_ack)
    VM.claim_slot(vf, rows[0], 4, layer=0)                         # life goes on after the NACKs
    take(vf.last_ack)

    seqs = [a["seq"] for a in acks]
    assert seqs == list(range(2, 2 + len(acks))), seqs             # gapless and monotonic, the boot line owns 1
    evs = [a["ev"] for a in acks]
    assert evs == ["land"] * 5 + ["release_many", "lend", "return", "lend_nack", "land_nack", "release_nack", "land"], evs
    assert all(a["delta_bytes"] > 0 for a in acks if a["ev"] == "land") and next(a for a in acks if a["ev"] == "release_many")["delta_bytes"] < 0
    assert all(a["delta_bytes"] == 0 for a in acks if a["ev"] in ("lend", "return", "lend_nack", "land_nack", "release_nack")), "LEND / RETURN on a demand arena and a NACK move no bytes"
    run = 0
    for a in acks:                                                 # the account books ONLY the deltas: after every call the sum IS the arena's committed bytes
        run += a["delta_bytes"]
        assert run == a["committed_bytes"], (a, run)
    assert run == vf.ledger.committed_bytes() == env.physical() - G, "physical = the ledger's granules + the ONE replacement page"
    lines = [x for x in said if x.startswith("FORMHP-ARENA-EVENT")]
    assert len(lines) == len(acks) and all(f"seq={a['seq']}" in ln and f"ev={a['ev']}" in ln for ln, a in zip(lines, acks))
    assert all(k in lines[0] for k in ("card=", "layer=", "slots=", "delta_mib=", "committed_mib=", "experts_mib=", "seq="))
    assert vf.arena_line(0).endswith(f"seq={seqs[-1]}"), "the status line names the last seq"


def test_an_aborted_record_takes_a_seq_too(env):
    vf, _ = _fields(env)
    PR, lend, rows = _lender(env, vf)
    plan, res = lend.plan(PR.rows_cells(3, {0: 10}), PR.OP_LEND | (1 << 2))
    assert plan is not None and res is None
    lend.abort(plan, "quiet window never granted")
    assert lend.abort_ack["ev"] == "lend_nack" and lend.abort_ack["seq"] == 2 and lend.abort_ack["delta_bytes"] == 0 and lend.abort_ack["nack"] == "aborted"
