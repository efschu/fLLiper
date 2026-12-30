# SPDX-License-Identifier: Apache-2.0
"""formhp-hf6z-1112 (way (a), review B1 + B3 of 7503adc068): the L3 anchor book's per-path rule (``excess_plan``, FLLIPER_FORMHP_L3_ANCHOR_MAX_PER_PATH = 4) takes the SHALLOWEST inner anchors
of a chain first. Chunk anchors the tree's cap released on device + L2 and whose FILE it kept would lengthen the chain: the previous round's N-1 / backup files would fall first and the chunk
anchors be deleted again right after their write. A cap-kept anchor occupies NO slot and is never taken by the path rule (a fork's treatment); only the normal LRU / share plan may take it.
B3: the book's REAL census of the kept files (n, bytes) replaces the upper-bound estimate."""
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(__file__)

from flliper.srt.mem_cache import l3_anchor_policy as ap


def _chain(cap_kept):
    """backup (4k), the previous round's N-1 (22k), four chunk anchors of the running long round, the current leaf: a 7-deep single-child chain."""
    bk = ap.AnchorBook()
    keys = ["backup", "n1", "c1", "c2", "c3", "c4", "leaf"]
    depths = [4096, 22016, 26112, 30208, 34304, 38400, 40000]
    prev = None
    for k, d in zip(keys, depths):
        bk.note(k, d, prev, now=1000.0)
        bk.bind_stem(k, k + ".mamba")
        prev = k
    for k in cap_kept:
        bk.mark_cap_kept(k)
    return bk


def test_cap_kept_chunk_anchors_take_no_slot_so_the_previous_rounds_files_stay():
    bk = _chain(["c1", "c2", "c3", "c4"])
    assert bk.excess_plan(lambda st: True, 4) == [], "backup, N-1 and the leaf are 3 slots <= 4: nothing is over, the chunk anchors are not taken either"
    bk2 = _chain(["c1", "c2", "c3", "c4"])
    assert bk2.excess_plan(lambda st: True, 2) == ["backup.mamba"], "tighter bound: the rule takes the shallowest NON-kept inner anchor, never a cap-kept one"


def test_mutant_without_the_mark_the_previous_rounds_files_fall_first_and_the_chunk_anchors_follow():
    bk = _chain([])
    plan = bk.excess_plan(lambda st: True, 4)
    assert plan[:2] == ["backup.mamba", "n1.mamba"], plan      # the hf6y/7503adc068 behaviour: N-1 and backup of the previous round go first
    assert "c1.mamba" in plan


def test_the_mark_goes_with_the_anchor_forget_and_re_anchoring():
    bk = _chain(["c1"])
    assert bk.cap_kept("c1")
    bk.unmark_capped("c1")                                      # an insert re-anchored the node: an anchor again, the path rule counts it
    assert not bk.cap_kept("c1")
    bk.mark_cap_kept("c2")
    bk.forget("c2")
    assert not bk.cap_kept("c2")


def test_the_real_census_counts_the_kept_files_the_store_holds_and_their_bytes():
    bk = _chain(["c1", "c2", "c3"])
    sizes = {"c1.mamba": 59, "c2.mamba": 59}                    # c3's file is not in the store (never written / evicted)
    assert bk.cap_kept_census(sizes.get) == (2, 118)
    assert bk.cap_kept_census(lambda st: None) == (0, 0)


def test_the_module_census_reads_every_registered_store(monkeypatch):
    bk = _chain(["c1", "c2"])
    monkeypatch.setattr(ap, "BOOK", bk)
    ev = type("Ev", (), {"_lru": {"c1.mamba": 100, "c2.mamba": 50}})()
    monkeypatch.setattr(ap, "_EVICTORS", {ev}, raising=False)
    assert ap.cap_kept_census() == (2, 150)


def test_the_bound_drops_the_OLDEST_marks_never_all_at_once(monkeypatch):
    """review of linec: a wholesale clear at BOOK_MAX would bring the 230bh write-delete loop back for every kept anchor at once."""
    monkeypatch.setattr(ap, "BOOK_MAX", 4)
    bk = ap.AnchorBook()
    for i in range(6):
        bk.mark_cap_kept("k%d" % i)
    assert [k for k in ("k0", "k1", "k2", "k3", "k4", "k5") if bk.cap_kept(k)] == ["k2", "k3", "k4", "k5"], "the two oldest left, the four newest stay"
    bk.mark_cap_kept("k2")                                       # re-marking refreshes its age
    bk.mark_cap_kept("k6")
    assert bk.cap_kept("k2") and not bk.cap_kept("k3")
