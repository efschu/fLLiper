"""The pages of an earlier shape of a server stay in its store until there has to be room, and go first then. A page whose ending nobody has on record stays.

Another split over the cards moves the identity in every file's name. The record of the group named the endings of the last start alone, and the start after that took every page of the shape before for an orphan and
removed it: whoever tried another split twice had lost all conversations. The real store and the launcher's look at it, on the CPU (the world of test_formhp_l3_key_rule_1225)."""

import json
import os
from pathlib import Path

import pytest
import torch

from flliper.srt.mem_cache import l3_anchor_policy as policy
from flliper.srt.mem_cache import l3_key_rule as rule
from flliper.srt.mem_cache.hicache_storage import HiCacheFile, HiCacheStorageConfig
from flliper.srt.mem_cache.pdflip_store_gates import PdFlipStoreIndexBlind
from flliper.srt.pdflip import launcher
from flliper.test.ci.ci_register import register_cpu_ci
from test_formhp_l3_key_rule_1225 import WINDOW, _files, _hash, _page, world  # noqa: F401 -- (the fixture)

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

ONE, TWO, THREE = "1" * 16, "2" * 16, "3" * 16


def _start(w, identity, group="D", cap=10**9):
    """One start in the shape ``identity``: the launcher's look at the store, then the rank's own."""
    w.said.clear()
    w.mp.setattr(policy, "BOOK", policy.AnchorBook())
    w.mp.setenv("FLLIPER_PDFLIP_GROUP", group)
    launcher.l3_persist_attach(w.said.append, str(w.root), False)
    return HiCacheFile(HiCacheStorageConfig(
        tp_rank=0, tp_size=1, pp_rank=0, pp_size=1, attn_cp_rank=0, attn_cp_size=1, is_mla_model=False, enable_storage_metrics=False, is_page_first_layout=False, model_name="Model",
        model_identity_hash=rule.named(identity), canonical_kv_page=WINDOW, extra_config={"max_size": str(cap), "max_size_scope": "shared", "min_free_space": "0", "eviction_ratio": "1.0"}))


def _record(w, group="D"):
    return json.loads((w.root / f"L3_SUFFIXES.{group}.json").read_text())


def _put(be, *numbers):
    assert all(be.set(_hash(i), _page(i)) for i in numbers)


def _reads(be, i):
    got = be.get(_hash(i), torch.zeros(WINDOW.spec.page_bytes, dtype=torch.uint8))
    return got is not None and bool((got == i).all())


def test_a_shape_that_was_tried_takes_nothing_away_and_the_way_back_finds_everything(world):  # noqa: F811
    """MUTANTS: the record names the last start's endings alone (the pages of ONE are on no record from the third start on) / the start removes what is on none (as it was: gone with that start)."""
    _put(_start(world, ONE), 1, 2, 3)
    _put(_start(world, TWO), 4, 5)
    before = _files(world)
    assert len(before) == 5
    for shape in (TWO, TWO, THREE, THREE, TWO):
        be = _start(world, shape)
        assert _files(world) == before and any("orphans=0" in s for s in world.said), (shape, world.said)
        assert len(be._evictor._lru) == len(before)                                      # (all of them count against the cap and can be taken)
        assert not be.exists(_hash(1)) and be.exists(_hash(4)) is (shape == TWO)
    be = _start(world, ONE)
    assert _files(world) == before and all(_reads(be, i) for i in (1, 2, 3)) and not be.exists(_hash(4))
    assert not set(_record(world)["suffixes"]) & set(_record(world)["were"])             # (what is written today is not among what was)


def test_when_there_has_to_be_room_the_pages_of_the_shape_before_go_first(world):  # noqa: F811
    """They are the YOUNGER files here: MUTANT, they stand in the order of the times like all others, and the pages somebody may still read go."""
    _put(_start(world, ONE), 1, 2, 3)
    be = _start(world, TWO)
    _put(be, 4, 5, 6)
    del be
    for p in world.root.rglob("*.bin"):
        t = 1_700_000_000 + (1000 if ONE in p.name else 0)
        os.utime(p, (t, t))
    (world.root / "L3_INDEX.snap").unlink(missing_ok=True)                               # (its times are of before)
    for p in world.root.glob("L3_JOURNAL.*"):
        p.unlink()
    world.mp.setenv("FLLIPER_HICACHE_FILE_BACKEND_EVICT_OFFPATH", "0")
    be = _start(world, TWO)
    assert sum(ONE in n for n in _files(world)) == 3
    full = be._evictor._directory_bytes_locked()                                         # (with all that counts: the journals and records occupy more than the pages here)
    be._evictor.set_limits(max_size_bytes=full)
    assert sum(ONE in n for n in _files(world)) == 3, "what fits stays"
    _put(be, 7, 8)
    left = _files(world)
    assert sum(TWO in n for n in left) >= 4 and all(be.exists(_hash(i)) for i in (4, 5, 6)), left
    assert sum(ONE in n for n in left) <= 1, left


def test_the_other_groups_pages_are_nobodys_former_ones(world):  # noqa: F811
    """Two groups write into one store. MUTANT: what stands in the other group's record counts as an earlier shape of this one, and its pages go first."""
    _put(_start(world, ONE, group="P"), 1)
    be = _start(world, TWO, group="D")
    assert be._l3_former == () and "were" in _record(world, "D") and _record(world, "D")["were"] == []
    assert not any(ONE in s for s in be._evictor._old_suffixes)
    _start(world, TWO, group="P")
    assert any(ONE in s for s in _record(world, "P")["were"])


def _strange(w, n, ending="_Model_ffffffffffffffff_0_1"):
    """``n`` pages under an ending no server of this store has ever had, each as large as a page of the store or larger."""
    (w.root / "cd").mkdir(exist_ok=True)
    for i in range(n):
        (w.root / "cd" / f"cd{i:062x}{ending}.bin").write_bytes(b"x" * 4096)


@pytest.mark.parametrize("journal", [True, False])
def test_a_server_starts_and_wakes_beside_more_of_them_than_it_has_pages_itself(world, journal, caplog):  # noqa: F811
    """No start removes them any more, and the check whether the index sees the folder counted them as pages it does not see: ``Refusing the launch``. MUTANTS: the start leaves them out of the count, and the look behind a sleep does not / nobody says that
    they were left out."""
    _put(_start(world, ONE), 1)
    _strange(world, 9)
    (world.root / "L3_INDEX.snap").unlink(missing_ok=True)
    with caplog.at_level("INFO"):
        be = _start(world, ONE)
        assert "graded without 9 file(s)" in caplog.text and "carry another identity" in caplog.text
        if not journal:
            be._evictor._journal_reader = None
        caplog.clear()
        got = be._evictor.rescan()
    assert got["seen_entries"] == 10 and got["indexed_entries"] == 1 and "graded without 9 file(s)" in caplog.text and _reads(be, 1)
    assert sum("ffffffff" in n for n in _files(world)) == 9
    assert be._evictor._directory_bytes_locked() > 9 * 4096, "they count against the cap all the same"


@pytest.mark.parametrize("since", ["the last start", "this one"])
def test_pages_of_its_own_that_it_does_not_see_still_stop_it(world, since):  # noqa: F811
    """What the check is there for: they carry this server's identity, under an ending its index leaves out, whenever they were written. MUTANTS: whatever is on no record is left out of the count / whatever was there before the start."""
    _put(_start(world, ONE), 1)
    if since == "the last start":
        _strange(world, 9, f"_Model_{ONE}_R6_0_3")
        (world.root / "L3_INDEX.snap").unlink(missing_ok=True)
        with pytest.raises(PdFlipStoreIndexBlind, match="What you can do"):
            _start(world, ONE)
        return
    be = _start(world, ONE)
    _strange(world, 9, f"_Model_{ONE}_R6_0_3")
    be._evictor._journal_reader = None
    with pytest.raises(PdFlipStoreIndexBlind, match="What you can do"):
        be._evictor.rescan()


@pytest.mark.parametrize("walk", [False, True])
def test_a_page_with_an_ending_on_no_record_stays_and_is_named(world, walk):  # noqa: F811
    """An old store's pages put into this one by hand, under the endings of another identity: they were all gone behind the next start."""
    _put(_start(world, ONE), 1)
    strange = world.root / "ab" / f"ab{'0' * 62}_Model_ffffffffffffffff_0_1.bin"
    strange.parent.mkdir(exist_ok=True)
    strange.write_bytes(b"x" * 4096)
    mine = Path(world.root) / "ab" / "beach.bin"
    mine.write_bytes(b"y" * 4096)
    (world.root / "L3_INDEX.snap").unlink(missing_ok=True)                               # (put in behind the server's back: it is not in the index)
    for step in range(3):
        if walk:
            (world.root / "L3_INDEX.snap").unlink(missing_ok=True)
        be = _start(world, ONE)
        assert strange.exists() and mine.exists() and _reads(be, 1), step
        line = next(s for s in world.said if s.startswith("L3-PERSIST reuse"))
        assert "files=1 " in line and "orphans=2" in line and "beach" in line and "they stay" in line, line
