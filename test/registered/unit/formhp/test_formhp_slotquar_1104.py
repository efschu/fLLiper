# SPDX-License-Identifier: Apache-2.0
"""slotquar-1104: 230bm (a866b33f6, ..._1104_124042.D.log) -- nine DOWN landings in a row with non-finite global scales on the SAME
two 3080 spare slots (seat0 layer 43 slots 21 and 74), five different experts, finite sources; the 9th tripped the non-finite limit and the swap
went DISABLED. The spare pick (``_remap_flip``: the lowest free slot) handed the same slots to every next job.

Pinned: (1) the slots of a drop leave the spare pick (``_spares`` / ``_spare_counts``) -- rotation; EVERY drop counts toward the disable limit
(v2, review S2: a drop on quarantined slots is a LEAK line), mass corruption still disables by name; the gate stays hard (a dropped job commits
nothing); the gate's ``bad_slots`` reach the quarantine (S1); seat -> tier through ``seat_of_tier`` (S3, N partner cards). (2) the first
quarantine of a slot logs a byte diff of every field / sidecar against its source, classed page / scale_word / bitflip; a scale word reads its
whole 4 KiB page (S4); the source only while it is the expert's mapped home (S5); on a daemon thread. Mutants (review K1..K9): the gate hands
no slots; a repeat does not count; the slot is handed out again; the spare counts ignore the quarantine; no per-layer / total cap; always
PEER1; the diag synchronous; the wrong bdown index. CPU only, never -n."""

from __future__ import annotations

import logging
import os
import sys
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt import formhp_quarantine as fq  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_direct as sd  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

import test_formhp_nanscale_1029 as nz  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

L, E, CAP = 48, 16, 96


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for v in ("FLLIPER_FORMHP_SWAP_SLOT_QUARANTINE", "FLLIPER_FORMHP_SWAP_NONFINITE_DROP_MAX",
              "FLLIPER_FORMHP_SWAP_NONFINITE_DROP"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setitem(sc._P2P_FORCE, "left", 0)
    monkeypatch.setattr(fe, "on", lambda: True)
    fe.reset_for_tests()
    fq.QUARANTINE.clear()
    yield
    fe.reset_for_tests()
    fq.QUARANTINE.clear()


def _driver():
    """Layer 43 of seat0 (TIER_PEER1): slots 0..20 live (experts 0..20), the spares 21.. free."""
    tier_of = np.full((L, 512), sc.TIER_CPU, dtype=np.int64)
    slot_of = np.full((L, 512), -1, dtype=np.int64)
    for e in range(21):
        tier_of[43, e], slot_of[43, e] = sc.TIER_PEER1, e
    d = object.__new__(sc.CascadeSwapDriver)
    d.executor = SimpleNamespace(tables=SimpleNamespace(tier_of=tier_of, slot_of=slot_of, cpu_row=np.full((L, 512), -1, dtype=np.int64)))
    d._caps = {(43, sc.TIER_PEER1): CAP}
    d.slot_bound = None
    d.skips = {}
    d.job = None
    d.state = "staging_down"
    d.mailbox = None
    return d


def _exc(slots, seat=0, layer=43):
    err = sc.ScaleNonfiniteError("DOWN landing: test")
    err.bad_slots = [(seat, layer, 100 + i, s) for i, s in enumerate(slots)]
    return err


def _drop(d, slots, jid):
    d.job = SimpleNamespace(id=jid, bdown=[])
    return sc.CascadeSwapDriver._nonfinite_drop(d, d.job, _exc(slots), diagnose=False)


def test_230bm_the_dropped_slots_leave_the_spare_pick(caplog):
    d = _driver()
    assert sc.CascadeSwapDriver._spares(d, 43, sc.TIER_PEER1)[:2] == [21, 22]
    with caplog.at_level(logging.INFO):
        assert _drop(d, [21, 74], 1614) is True
    sp = sc.CascadeSwapDriver._spares(d, 43, sc.TIER_PEER1)
    assert 21 not in sp and 74 not in sp and sp[0] == 22            # RED before: the next job got 21 and 74 again (pop(0))
    counts = sc.CascadeSwapDriver._spare_counts(d, sc.TIER_PEER1)
    assert int(counts[43]) == CAP - 21 - 2
    msgs = [r.getMessage() for r in caplog.records]
    assert any("SLOTQUAR quarantined seat0:layer43:slot21 (expert 100), seat0:layer43:slot74" in m for m in msgs)


def test_230bm_one_drop_instead_of_nine():
    """230bm replayed: every job takes the two lowest spares (``_remap_flip``: ``spares(l, dt).pop(0)``); the slots 21 / 22 are defective (the
    gate fires whenever a job lands there), the others are sound (the job commits: ``_nonfinite_run`` = 0). Before: nine drops on the same
    slots, the 9th disabled the swap. Now: ONE drop, the next job rotates past the quarantined slots and commits."""
    d = _driver()
    defective, drops = {21, 22}, 0
    for jid in range(1614, 1623):
        sp = sc.CascadeSwapDriver._spares(d, 43, sc.TIER_PEER1)
        pick = sp[:2]
        hit = [s for s in pick if s in defective]
        if hit:
            drops += 1
            assert _drop(d, hit, jid) is True
        else:
            d._nonfinite_run = 0                                    # the commit entry resets the run
    assert drops == 1 and sc.CascadeSwapDriver._spares(d, 43, sc.TIER_PEER1)[:2] == [23, 24]
    c = fe._FEATURES[sc.SLOTQ_FE].counters
    assert c["slots_quarantined"] == 2 and c["drops_distinct_slots"] == 1 and "drops_repeat" not in c and "swap_disabled" not in c


def test_a_drop_on_quarantined_slots_is_a_leak_and_counts(caplog):
    """Review S2 / probe Q1: 50 drops on the same two slots never disabled the swap (run stayed 1). A drop on slots that are quarantined
    already went past the pick -- a LEAK line, and the limit bites at the 9th drop as before slotquar."""
    d = _driver()
    with caplog.at_level(logging.ERROR):
        res = [_drop(d, [21, 74], jid) for jid in range(1614, 1623)]
    assert res == [True] * 8 + [False] and d._nonfinite_run == 9   # RED in v1: run stayed 1, the swap never disabled
    leak = [r.getMessage() for r in caplog.records if "SLOTQUAR LEAK" in r.getMessage()]
    assert len(leak) == 8 and "seat0:layer43:slot21, seat0:layer43:slot74" in leak[0], leak[:1]
    c = fe._FEATURES[sc.SLOTQ_FE].counters
    assert c["drops_distinct_slots"] == 1 and c["drops_repeat"] == 8 and c["swap_disabled"] == 1


def test_mass_corruption_on_fresh_slots_still_disables_by_name(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_NONFINITE_DROP_MAX", "3")
    d = _driver()
    for i, jid in enumerate(range(10, 13)):
        assert _drop(d, [30 + i], jid) is True
    assert _drop(d, [40], 13) is False                              # the 4th drop with a new slot: the old disable path
    assert fe._FEATURES[sc.SLOTQ_FE].counters["swap_disabled"] == 1


def test_the_caps_bound_the_quarantine_and_then_the_drop_counts():
    d = _driver()
    _drop(d, list(range(21, 21 + sc.SLOTQ_MAX_PER_LAYER)), 1)
    assert len(sc.CascadeSwapDriver._slotq_of(d, 43, sc.TIER_PEER1)) == sc.SLOTQ_MAX_PER_LAYER
    run0 = d._nonfinite_run
    _drop(d, [90], 2)                                               # beyond the per-layer cap: not quarantined, counts
    assert 90 not in sc.CascadeSwapDriver._slotq_of(d, 43, sc.TIER_PEER1) and d._nonfinite_run == run0 + 1
    c = fe._FEATURES[sc.SLOTQ_FE].counters
    assert c["drops_over_cap"] == 1 and "drops_repeat" not in c        # review S7 / Q5: a refused slot is no repeat


def test_the_total_cap_bounds_the_quarantine_across_layers():
    """Review K6: SLOTQ_MAX in all -- 8 layers x 8 slots fill it, the next slot in a ninth layer is refused (and named as over the cap)."""
    d = _driver()
    per = sc.SLOTQ_MAX // sc.SLOTQ_MAX_PER_LAYER
    for i in range(per):
        assert sc.CascadeSwapDriver._slotq_add(d, [(0, i, 200 + j, 30 + j) for j in range(sc.SLOTQ_MAX_PER_LAYER)]) == (sc.SLOTQ_MAX_PER_LAYER, 0)
    assert sum(len(v) for v in d._slotq.values()) == sc.SLOTQ_MAX
    assert sc.CascadeSwapDriver._slotq_add(d, [(0, per + 1, 300, 40)]) == (0, 1)
    assert not sc.CascadeSwapDriver._slotq_of(d, per + 1, sc.TIER_PEER1)


def test_switch_off_is_the_old_behaviour(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_SLOT_QUARANTINE", "0")
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_NONFINITE_DROP_MAX", "2")
    d = _driver()
    assert _drop(d, [21], 1) and _drop(d, [21], 2) and not _drop(d, [21], 3)
    assert 21 in sc.CascadeSwapDriver._spares(d, 43, sc.TIER_PEER1)


class _Sync:
    """``threading.Thread`` whose start runs the target here (the diag's line becomes visible to the test)."""

    def __init__(self, target, name, daemon):
        self.t = target

    def start(self):
        self.t()


def _diag_driver(damage=None):
    """Layer 0: the 5090 source block (expert 21 lives on its slot 4: the dropped DOWN left it there), seat0's 3080 block whose slot 5
    holds the landing's copy of it; ``damage`` then hits the 3080 block."""
    host = nz._block(1)
    peers = {0: {0: nz._block(100)}}
    lanes = sd.DirectLanes.in_process(peers)
    for f in sd._fields():
        sd.field_rows(getattr(peers[0][0], f))[5].copy_(sd.field_rows(getattr(host, f))[4])   # the landing copied src slot 4 -> dst 5
    if damage is not None:
        damage(peers[0][0])
    d = _driver()
    d.executor.tables.tier_of[0, 21], d.executor.tables.slot_of[0, 21] = sc.TIER_HOST, 4
    d.mailbox = SimpleNamespace(bar=lanes)
    d.store = SimpleNamespace(host=SimpleNamespace(blocks={0: host}))
    return d, peers


def _diag_line(caplog, d, slots=((0, 0, 21, 5),), src_of=None):
    caplog.clear()
    with caplog.at_level(logging.ERROR):
        sc.CascadeSwapDriver._slotq_add(d, list(slots), {(0, 21): 4} if src_of is None else src_of)
    diag = [r.getMessage() for r in caplog.records if "SLOTQUAR DIAG" in r.getMessage()]
    assert len(diag) == 1, [r.getMessage() for r in caplog.records]
    return diag[0]


def _diag(monkeypatch, caplog, damage):
    d, _p = _diag_driver(damage)
    monkeypatch.setattr(sc.threading, "Thread", _Sync)
    return _diag_line(caplog, d)


def test_diag_classes_a_misdirected_block_a_scale_word_and_a_bitflip(monkeypatch, caplog):
    """(a) a whole block of foreign bytes -> class=page (the driver), (b) only the scale word -> class=scale_word (the write
    path), (c) single bits -> class=bitflip; the line carries the run, the addresses and the 4 KiB / 64 KiB page indices."""
    def block(b):
        sd.field_rows(b.w13)[5][:1024].copy_(torch.arange(1024, dtype=torch.int64).to(torch.uint8))   # 1 KiB of foreign bytes
    m = _diag(monkeypatch, caplog, block)
    assert "class=page" in m and "w13: " in m and "longest_run=" in m and "page4k=" in m and "page64k=" in m, m

    def word(b):
        b.gs13[5] = float("nan")
    m = _diag(monkeypatch, caplog, word)
    assert "class=scale_word" in m and "w13: equal" in m, m

    def flip(b):
        r = sd.field_rows(b.w2)[5]
        r[17] = r[17] ^ 0x04
    m = _diag(monkeypatch, caplog, flip)
    assert "class=bitflip" in m and "w2: 1 B / 1 bit differ" in m, m


def test_first_quarantine_diffs_every_field_against_the_source(monkeypatch, caplog):
    """(2) one line per slot: field, first differing offset, bytes; a NaN global scale in the 3080 slot vs a finite source."""
    def word(b):
        b.gs13[5] = float("nan")                                                                 # ... except one global-scale word
    m = _diag(monkeypatch, caplog, word)
    assert "seat0 layer 0 slot 5 expert 21 src_5090_slot=4" in m and "w13: equal" in m and "gs13: " in m
    assert "gs13: equal" not in m and "off=0.." in m and "class=scale_word" in m
    assert "0 unexplained neighbour(s) non-finite" in m, m                                                   # S4: the page was read, no neighbour hit


def test_a_misdirected_page_over_the_scale_words_is_class_page(monkeypatch, caplog):
    """Review S4 / Q4: gs13 has 2 B per expert -- a page written over the gs13 range (every slot NaN) looked like ``scale_word`` in v1. The
    word's whole 4 KiB page is read: its non-finite NEIGHBOURS make the class ``page`` (the driver), and how many a live expert references."""
    def page(b):
        b.gs13[:] = float("nan")
    d, _p = _diag_driver(page)
    d.executor.tables.tier_of[0, 7], d.executor.tables.slot_of[0, 7] = sc.TIER_PEER1, 2   # a live expert on neighbour slot 2
    monkeypatch.setattr(sc.threading, "Thread", _Sync)
    m = _diag_line(caplog, d)
    assert "class=page" in m and "class=scale_word" not in m, m
    assert f"{nz.E - 1} unexplained neighbour(s) non-finite" in m and "(1 referenced by a live expert)" in m, m


def test_r1_two_bad_slots_of_one_drop_on_one_page_are_no_page(monkeypatch, caplog):
    """Re-review V1 / probe R1 (230bm: slots 21 and 74 of ONE drop share one gs13 page): only their two scale words NaN, everything else
    equal to the source. v2 made each the other's "non-finite neighbour" -> class=page (the driver); they explain themselves (this drop /
    quarantined), the class stays the word's."""
    def two(b):
        for f in sd._fields():
            sd.field_rows(getattr(b, f))[6].copy_(sd.field_rows(getattr(host, f))[3])   # the landing copied src slot 3 -> dst 6
        b.gs13[5] = float("nan")
        b.gs13[6] = float("nan")
    host = None
    d, peers = _diag_driver()
    host = d.store.host.blocks[0]
    two(peers[0][0])
    d.executor.tables.tier_of[0, 22], d.executor.tables.slot_of[0, 22] = sc.TIER_HOST, 3
    monkeypatch.setattr(sc.threading, "Thread", _Sync)
    caplog.clear()
    with caplog.at_level(logging.ERROR):
        sc.CascadeSwapDriver._slotq_add(d, [(0, 0, 21, 5), (0, 0, 22, 6)], {(0, 21): 4, (0, 22): 3})
    diag = [r.getMessage() for r in caplog.records if "SLOTQUAR DIAG" in r.getMessage()]
    assert len(diag) == 2, diag
    for m, other in zip(diag, (6, 5)):
        assert "class=scale_word" in m and "class=page" not in m, m                             # RED in v2: class=page
        assert "0 unexplained neighbour(s) non-finite" in m and f"1 known bad (this drop / quarantined) [{other}]" in m, m
    # a slot quarantined EARLIER explains itself too: a later drop's diag does not count it either
    peers[0][0].gs13[7] = float("nan")
    with caplog.at_level(logging.ERROR):
        caplog.clear()
        sc.CascadeSwapDriver._slotq_add(d, [(0, 0, 23, 7)], {})
    m = [r.getMessage() for r in caplog.records if "SLOTQUAR DIAG" in r.getMessage()][0]
    assert "0 unexplained neighbour(s) non-finite" in m and "2 known bad (this drop / quarantined) [5, 6]" in m, m


def test_r2_a_page_of_finite_foreign_words_is_not_claimed_seen(monkeypatch, caplog):
    """Re-review V2 / probe R2: every gs13 word of the page replaced by a finite foreign value (7.0) -- no neighbour is non-finite, and a
    3080-resident neighbour has no second copy to compare with. The class must not claim "only the word": it names what was not checked."""
    def finite(b):
        b.gs13[:] = 7.0
    m = _diag(monkeypatch, caplog, finite)
    assert "class=scale_word(no_nonfinite_neighbour;finite_foreign_content_not_checked)" in m, m   # RED in v2: bare class=scale_word
    assert "0 unexplained neighbour(s) non-finite" in m and " bit differ" in m.split("gs13: ", 2)[-1], m


def test_the_source_is_compared_only_while_it_is_the_mapped_home(monkeypatch, caplog):
    """Review S5: the 5090 row is read on the daemon later -- the expert may have moved on (foreign bytes), or KV-elastic unmapped the tail
    (an illegal address). Neither is read nor compared; the line names why."""
    monkeypatch.setattr(sc.threading, "Thread", _Sync)
    d, _p = _diag_driver(lambda b: b.gs13.__setitem__(5, float("nan")))
    d.executor.tables.tier_of[0, 21], d.executor.tables.slot_of[0, 21] = sc.TIER_PEER1, 9
    m = _diag_line(caplog, d)
    assert "src moved (expert 21 now tier 1 slot 9)" in m and "w13: dst[:8]=" in m and "w13: equal" not in m and "class=unknown" in m, m
    d, _p = _diag_driver(lambda b: b.gs13.__setitem__(5, float("nan")))
    d.slot_bound = lambda l: 3
    m = _diag_line(caplog, d)
    assert "src slot 4 beyond the mapped 5090 prefix 3" in m and "w13: equal" not in m, m


def test_the_diag_runs_on_a_daemon_thread_not_on_the_caller(monkeypatch, caplog):
    """Review K8: the diag reads every field over the lanes -- never on the scheduler thread. ``_slotq_add`` only starts the thread."""
    started = []

    class _Rec:
        def __init__(self, target, name, daemon):
            self.name, self.daemon = name, daemon

        def start(self):
            started.append((self.name, self.daemon))

    d, _p = _diag_driver(lambda b: b.gs13.__setitem__(5, float("nan")))
    monkeypatch.setattr(sc.threading, "Thread", _Rec)
    with caplog.at_level(logging.ERROR):
        assert sc.CascadeSwapDriver._slotq_add(d, [(0, 0, 21, 5)], {(0, 21): 4}) == (1, 0)
    assert started == [("formhp-slotquar-diag", True)]
    assert not [r for r in caplog.records if "SLOTQUAR DIAG" in r.getMessage()]                 # nothing read on this thread


def test_the_gate_hands_its_slots_through_the_drop_into_the_quarantine(monkeypatch, caplog):
    """Review S1 / K1 + K9: the gate is the only source of ``bad_slots`` in the live form. The real hook (``_down_landed_gate`` over
    in-process lanes) raises with the slot; the drop quarantines it and diagnoses it against the 5090 source slot named by the job's
    ``bdown`` item (seat, -1, layer, expert, source tier, source slot)."""
    d, peers = _diag_driver(lambda b: b.gs13.__setitem__(5, float("nan")))
    d.seat_of_tier = {sc.TIER_PEER1: 0}
    job = SimpleNamespace(id=1614, flip=True, bdown=[(0, -1, 0, 21, sc.TIER_HOST, 4)], cdirect=set(),
                          flip_dst={(0, 21): (sc.TIER_PEER1, 5)}, step=lambda *a: None)
    d.job = job
    with pytest.raises(sc.ScaleNonfiniteError) as ei:
        sc.CascadeSwapDriver._down_landed_gate(d, job)
    assert ei.value.bad_slots == [(0, 0, 21, 5)]                                                 # RED with K1 (the gate hands [])
    monkeypatch.setattr(sc.threading, "Thread", _Sync)
    with caplog.at_level(logging.ERROR):
        assert sc.CascadeSwapDriver._nonfinite_drop(d, job, ei.value, diagnose=False) is True
    assert sc.CascadeSwapDriver._slotq_of(d, 0, sc.TIER_PEER1) == {5}
    diag = [r.getMessage() for r in caplog.records if "SLOTQUAR DIAG" in r.getMessage()]
    assert len(diag) == 1 and "src_5090_slot=4 class=scale_word" in diag[0], diag             # RED with K9 (src_5090_slot=0)


def test_seat_to_tier_follows_seat_of_tier_for_n_peers():
    """Review S3 / Q2 (partner cards generic for N): the tier of a seat is the inverse of ``seat_of_tier`` -- with
    {PEER1: 1, PEER2: 0} seat 0 is PEER2; a third peer never lands on TIER_CPU; an unknown seat is not quarantined (and counts)."""
    d = _driver()
    d.seat_of_tier = {sc.TIER_PEER1: 1, sc.TIER_PEER2: 0, 7: 2}
    assert sc.CascadeSwapDriver._slotq_add(d, [(0, 43, 100, 21), (1, 43, 101, 22), (2, 43, 102, 23), (5, 43, 103, 24)]) == (3, 1)
    assert sc.CascadeSwapDriver._slotq_of(d, 43, sc.TIER_PEER2) == {21}                          # RED in v1: TIER_PEER1 + 0
    assert sc.CascadeSwapDriver._slotq_of(d, 43, sc.TIER_PEER1) == {22}
    assert sc.CascadeSwapDriver._slotq_of(d, 43, 7) == {23} and not sc.CascadeSwapDriver._slotq_of(d, 43, sc.TIER_CPU)


def test_two_peers_in_one_layer_lists_and_counts_agree():
    """Probe Q3 as a test: two peers in the same layer, one quarantined slot each -- ``_spares`` and ``_spare_counts`` agree per tier."""
    d = _driver()
    d.seat_of_tier = {sc.TIER_PEER1: 0, sc.TIER_PEER2: 1}
    for e in range(21, 30):
        d.executor.tables.tier_of[43, e], d.executor.tables.slot_of[43, e] = sc.TIER_PEER2, e - 21
    d._caps[(43, sc.TIER_PEER2)] = CAP
    sc.CascadeSwapDriver._slotq_add(d, [(0, 43, 100, 50), (1, 43, 101, 60)])
    for tier, live in ((sc.TIER_PEER1, 21), (sc.TIER_PEER2, 9)):
        sp = sc.CascadeSwapDriver._spares(d, 43, tier)
        assert len(sp) == CAP - live - 1 and int(sc.CascadeSwapDriver._spare_counts(d, tier)[43]) == len(sp)
    assert 50 not in sc.CascadeSwapDriver._spares(d, 43, sc.TIER_PEER1) and 60 in sc.CascadeSwapDriver._spares(d, 43, sc.TIER_PEER1)
    assert 60 not in sc.CascadeSwapDriver._spares(d, 43, sc.TIER_PEER2) and 50 in sc.CascadeSwapDriver._spares(d, 43, sc.TIER_PEER2)


def test_the_gate_reads_the_seat_of_the_tier_not_tier_minus_one():
    """Review S3 at the gate's hook: with {PEER1: 1, PEER2: 0} a PEER2 destination is read on seat 0 (v1 read seat 1: the wrong card)."""
    peers = {0: {0: nz._block(100)}, 1: {0: nz._block(110)}}
    lanes = sd.DirectLanes.in_process(peers)
    peers[0][0].gs2[3] = float("inf")
    job = SimpleNamespace(id=12, flip=True, bdown=[], cdirect={(0, 22)}, flip_dst={(0, 22): (sc.TIER_PEER2, 3)}, step=lambda *a: None)
    drv = SimpleNamespace(mailbox=SimpleNamespace(bar=lanes), store=SimpleNamespace(host=SimpleNamespace(blocks={0: nz._block(1)})),
                          seat_of_tier={sc.TIER_PEER1: 1, sc.TIER_PEER2: 0})
    with pytest.raises(sc.ScaleNonfiniteError, match="layer=0 expert=22 -> seat0:3"):
        sc.CascadeSwapDriver._down_landed_gate(drv, job)


def test_the_on_line_comes_at_the_driver_start(caplog):
    """Review S7: a boot without a drop must show the switch (live check rule 03.11.) -- the line comes from the driver's __init__."""
    import inspect

    with caplog.at_level(logging.INFO):
        assert sc.slotq_announce({sc.TIER_PEER1: 0, sc.TIER_PEER2: 1}) is True
    assert any("FORMHP-SWAP SLOTQUAR ON" in r.getMessage() and "seat_of_tier {1: 0, 2: 1}" in r.getMessage() for r in caplog.records)
    assert "slotq_announce(self.seat_of_tier)" in inspect.getsource(sc.CascadeSwapDriver.__init__)


def test_the_switches_are_registered_default_on():
    from flliper.srt.environ import envs

    assert envs.FLLIPER_FORMHP_SWAP_SLOT_QUARANTINE.get() is True
