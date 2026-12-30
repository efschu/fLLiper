"""F1 + F3 on the L3 pair gate (l3-qsa-paar-1106; boots 230ej / 230ek / 230v6b).

Metal. Boot 1106_121648 (D TP0) starts holding and still holds in its
last line::

    L3-SIDECAR-COUPLE writer=write_behind n=358 kv=4 qsa_on_disk=0 qsa_written=0
      qsa_busy=0 qsa_pending=0 qsa_missing=4 kv_unpaired=4 held_total=4
    L3-SIDECAR-COUPLE writer=write_behind n=11264 kv=256 ... qsa_pending=0
      qsa_missing=256 kv_unpaired=256 held_total=2595850

Boot 1106_150140 still found twins in the arena (``qsa_pending=241
qsa_missing=15``) and ended at ``held_total=1210990``; its
``L3-REUSE WRITE-BEHIND pass=1744 ... new=940 pending=0 refused=0 unpaired=802``
held 802 of 940 new pages in ONE pass. Live in 230ek a whole agent
session came back without its history::

    FORMHP-REPREFILL rid=b968756406904602bd2dc5faea901ee1 prompt=446118
      matched=27648 (device=0 host=27648 store=0) computed=418470

with the store itself unchanged, and the read side answering ``FORMHP ... asked=20
readable=0 arena_hits=0 why=no-file`` -- the KV file itself is missing, because the
pair rule held it while its index was already gone.

Why BOTH of the gate's sources go silent together: ``_stat_stems`` answers from the
SHARED L3 INDEX first ("a stem it does not name is not on disk"), while the sidecar's
own ``#1459`` index add only follows its chunk's write -- inside that window the file
exists and the index is silent. And the QSA index has no arena home in this layout
(``unified_radix_cache._plain_sidecar_transfers``: it "reaches the store only through
batch_set_v2"), so the arena branch cannot rescue it either. The heal (F1) closes
exactly that window; the pair rule itself is unchanged -- still never KV without its
index.

Pinned here (CPU only; index / disk / arena answers are stubbed, the gate, the heal
and the lines are the real ones):
  1. F1: a twin the index does not name but the DISK holds is found, counted in
     ``twin_healed``, and its KV page goes to L3 -- and the heal is what does it:
     with ``FLLIPER_L3_PAIR_TWIN_HEAL=0`` the same state holds the page
     (mutant "F1 entfaellt").
  2. the pair rule stands: a twin in NEITHER tier keeps its KV page out of L3.
  3. F3: held stems are NAMED and counted DISTINCT -- ``held_distinct`` counts stems
     while ``held_total`` sums them per pass, so a second pass over the SAME stems
     moves only the total (mutant "Zeile fehlt").
"""
from __future__ import annotations

import logging
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt.mem_cache.hicache_storage import HiCacheFile  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="stage-a-test-cpu")

KV_TOTAL = 64
Q_TOTAL = 32
SFX = "_NF_898fe1bf"


class _Win:
    def __init__(self, total_bytes):
        self.total_bytes = total_bytes


class _Index:
    """The shared L3 index: it names stems, and ``add`` makes it name them."""

    def __init__(self, listed):
        self.listed = set(listed)
        self.adds = 0

    def add(self, stems):
        self.adds += 1
        self.listed.update(stems)
        return len(stems)


class _Arena:
    def __init__(self, slot_bytes, slots_found=()):
        self.slot_bytes = slot_bytes
        self.path = "arena-%d.bin" % int(slot_bytes)
        self._found = set(slots_found)

    def find_slots(self, stems):
        return [(0 if s in self._found else -1, 2) for s in stems]


def _backend(tmp_path, monkeypatch, *, listed, disk, qsa_slots=(), with_index=True):
    """A HiCacheFile whose three answers (shared index / disk / QSA arena) are the
    ones the metal showed. ``disk`` is what a plain stat finds, ``listed`` is what
    the index names -- the heal's whole point is that the two can differ.
    ``with_index=False`` is the no-index shape (no arena dir, index switch off)."""
    be = object.__new__(HiCacheFile)
    be.file_path = str(tmp_path)
    be.metadata_cache = None
    be.dcp_owner_mode = False
    be._key_geom = {"is_mla_model": False}
    be.kv_config_suffix = SFX
    be._kv_config_suffix_is_group_wide = True
    be.config_suffix = SFX + "_0_1"
    be._config_suffix_is_group_wide = False
    be.canonical_kv_page = _Win(KV_TOTAL)
    be._canonical_kv_extents = _Win(KV_TOTAL)
    be.canonical_qsa_page = _Win(Q_TOTAL)
    be.canonical_mamba_blob = None
    be.canonical_draft_page = None
    idx = _Index(listed)
    q_arena = _Arena(Q_TOTAL, qsa_slots)
    be._arenas = {Q_TOTAL: q_arena}
    be._l3idx_tried = True                  # no lazy open attempt inside a test
    be._l3idx = idx if with_index else None

    def _stat_stems(stems, use_index=True):
        out = {}
        for s in stems:
            if use_index and (be._l3idx is None or s not in idx.listed):
                continue
            if s in disk:
                out[s] = disk[s]
        return out

    be._stat_stems = _stat_stems
    be._arena_for = lambda total_bytes: q_arena if int(total_bytes) == Q_TOTAL else None
    monkeypatch.setenv("FLLIPER_L3_PAIR_TWIN_HEAL", "1")
    HiCacheFile._L3PAIR_SAID = {}
    return be, idx


def _stem(i):
    return "hh%02d%s" % (i, SFX)


def _twin(i):
    return "hh%02d.qsa_indexer%s" % (i, SFX)


def _gate(be, stems):
    return be._l3_pair_gate(_Arena(KV_TOTAL), stems, "write_behind", copy_sidecars=False)


def test_twin_on_disk_but_unlisted_is_healed_and_its_kv_page_goes_to_l3(tmp_path, monkeypatch):
    """The metal's state: the sidecar file IS on disk, the shared index is silent."""
    be, idx = _backend(tmp_path, monkeypatch, listed=set(), disk={_twin(0): Q_TOTAL})
    allowed, cnt = _gate(be, [_stem(0)])
    assert allowed == {_stem(0)}, cnt
    assert cnt["twin_healed"] == 1 and cnt["qsa_missing"] == 0 and cnt["kv_unpaired"] == 0, cnt
    assert _twin(0) in idx.listed and idx.adds == 1, "the heal adds the stem it verified"


def test_heal_off_is_the_old_form_and_holds_the_same_page(tmp_path, monkeypatch):
    """Mutant "F1 entfaellt": switched off, the identical state holds the page --
    so it is the heal, not the passage of time, that releases the pair."""
    be, idx = _backend(tmp_path, monkeypatch, listed=set(), disk={_twin(0): Q_TOTAL})
    monkeypatch.setenv("FLLIPER_L3_PAIR_TWIN_HEAL", "0")
    allowed, cnt = _gate(be, [_stem(0)])
    assert allowed == set(), cnt
    assert cnt["kv_unpaired"] == 1 and cnt["qsa_missing"] == 1 and cnt["twin_healed"] == 0, cnt
    assert idx.adds == 0, "off must not touch the shared index"


def test_a_twin_in_neither_tier_still_holds_the_pair_rule(tmp_path, monkeypatch):
    """Never KV alone: the heal only helps when the disk really holds the twin."""
    be, _idx = _backend(tmp_path, monkeypatch, listed=set(), disk={})
    allowed, cnt = _gate(be, [_stem(0)])
    assert allowed == set() and cnt["kv_unpaired"] == 1 and cnt["twin_healed"] == 0, cnt


def test_the_heal_also_works_without_a_shared_index(tmp_path, monkeypatch):
    """No index at all (no arena dir, index off): the disk alone answers, so the
    pair still lands -- the heal never depends on the index being there."""
    be, _idx = _backend(tmp_path, monkeypatch, listed=set(), disk={_twin(0): Q_TOTAL},
                        with_index=False)
    allowed, cnt = _gate(be, [_stem(0)])
    assert allowed == {_stem(0)} and cnt["twin_healed"] == 1, cnt


def test_an_index_listed_twin_needs_no_heal_and_no_second_stat(tmp_path, monkeypatch):
    """The common path stays one batched answer: no index add, nothing healed."""
    be, idx = _backend(tmp_path, monkeypatch, listed={_twin(0)}, disk={_twin(0): Q_TOTAL})
    allowed, cnt = _gate(be, [_stem(0)])
    assert allowed == {_stem(0)} and cnt["twin_healed"] == 0 and cnt["qsa_on_disk"] == 1, cnt
    assert idx.adds == 0


def test_a_twin_waiting_in_the_qsa_arena_stays_waiting_not_unpaired(tmp_path, monkeypatch):
    """The arena branch is untouched by the heal: a twin that only still waits in
    the QSA arena is ``qsa_pending``, and its KV page is not counted unpaired."""
    be, _idx = _backend(tmp_path, monkeypatch, listed=set(), disk={}, qsa_slots=[_twin(0)])
    allowed, cnt = _gate(be, [_stem(0)])
    assert cnt["qsa_pending"] == 1 and cnt["kv_unpaired"] == 0 and cnt["twin_healed"] == 0, cnt
    assert allowed == set(), cnt


def test_held_stems_are_named_and_counted_distinct(tmp_path, monkeypatch, caplog):
    """Mutant "Zeile fehlt": ``held_distinct`` / ``held_first`` must stand in the
    line, and a second pass over the SAME stems moves only the per-pass sum."""
    be, _idx = _backend(tmp_path, monkeypatch, listed=set(), disk={})
    stems = [_stem(i) for i in range(3)]
    with caplog.at_level(logging.INFO):
        _gate(be, stems)
        _gate(be, stems)
    lines = [m for m in caplog.messages if "L3-SIDECAR-COUPLE writer=write_behind" in m]
    assert lines, "the gate must name what it held back"
    last = lines[-1]
    assert "held_distinct=3" in last, last
    assert "held_total=6" in last, last
    assert "held_first=%s" % stems[0] in last, last


def test_the_on_line_names_the_switch_state_once_per_change(tmp_path, monkeypatch, caplog):
    """§3b: an ON line with the inputs, and a named BLOCKED line when the switch is
    off -- never silence."""
    be, _idx = _backend(tmp_path, monkeypatch, listed=set(), disk={_twin(0): Q_TOTAL})
    stems = [_stem(0), _stem(1)]
    with caplog.at_level(logging.INFO):
        _gate(be, stems)                 # healed k0, held k1 -> ON line
        _gate(be, stems)                 # same state again -> no second ON line
    ons = [m for m in caplog.messages if m.startswith("L3PAIR ON")]
    assert len(ons) == 1, ons
    assert "asked=2 healed=1 held=1 held_distinct=1" in ons[0], ons[0]
    HiCacheFile._L3PAIR_SAID = {}
    monkeypatch.setenv("FLLIPER_L3_PAIR_TWIN_HEAL", "0")
    with caplog.at_level(logging.INFO):
        _gate(be, stems)
    blocked = [m for m in caplog.messages if m.startswith("L3PAIR BLOCKED")]
    assert blocked and "reason=switch_off" in blocked[0], blocked


def test_the_verdict_reads_held_distinct_from_the_counters(tmp_path, monkeypatch):
    """Review B2 (07.11.): ``held_distinct`` is booked through ``_fe.count`` into
    ``f.counters``; a verdict that reads it from ``f.samples`` pinned it at 0 forever.
    The FEATURE-EFFECT extras must carry the counter's number."""
    from flliper.srt import feature_effect as _fe

    be, _idx = _backend(tmp_path, monkeypatch, listed=set(), disk={})
    stems = [_stem(i) for i in range(3)]
    _gate(be, stems)
    _gate(be, stems)                     # same stems again: distinct cardinality stays 3
    f = _fe._FEATURES.get("l3pair-twin")
    assert f is not None, "the gate must register its feature"
    booked = int(f.counters.get("held_distinct", 0))
    assert booked >= len(be._l3_pair_distinct), f.counters
    _verdict, _why, extra = f.verdict_fn(f, 180.0)
    assert "held_distinct=%d" % booked in extra, extra
