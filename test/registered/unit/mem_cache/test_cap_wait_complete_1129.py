# SPDX-License-Identifier: Apache-2.0
"""(367) formhp-capwaitcomplete-1129: the per-path anchor cap does not release an anchor whose host copy is written but not completed.

THE METAL (boot ..._94c2188bb0_1129_154839.D.log, image Z1E13). The turn end of a 126k request published its tail
("PDFLIP PUBLISH-SPLIT n=8 node=372 pieces=31 ... tail_tokens=3328"); one second later the next request's cap took that chunk anchor:
"PATH-CAP-TAKE node=372 depth=126208 ... secured_before=1 by=host kv_l3=0", "MAMBA-EVICT-UNSECURED ... node=372 depth=126208 ... site=cap
... via=_pdflip_cap_release<...<_pdflip_cap_drain<_finish_write_through_ack<_s108_ack ... held=0 ... host_too=1", "ARENA-FREE
reason=mamba_free_pending slots=1 first=[3]", "L3ANCHOR CAP-KEPT n=6 node=372 depth=126208 secured=0". The same prompt 24 s later:
"ANCHOR-ASYNC read ... depth=126208 ok=0", "FORMHP-REPREFILL ... prompt=126243 session_prefix_known=125952 matched=0 ... lost=125952
cause=anchor_miss:branch_point_never_anchored". Four boots of 29.11. carry 4 / 5 / 6 / 4 such frees, the boot of 28.11. none.

WHY. With the QSA pair rule a direct write's slots complete BEHIND the index write ("QSA-PAIR KV-COMPLETE AFTER INDEX ... waited_ms=66..473");
its ack has already cleared the node's pending id and lock and runs the cap's drain. ``ArenaMambaPoolHost.free`` of a row that is still in
``_pending`` discards the slot.

Pinned here:
  * the pool (REAL arena, the harness of test_arena_mamba_direct_1427): the wall -- a written, uncompleted anchor freed is gone under its
    stem; completed first it stays COMPLETE when the reference goes; ``write_pending`` tells the two apart, False for staging rows;
  * the tree (REAL UnifiedRadixCache, the harness of test_formhp_ankerlimit_1110): ``_pdflip_cap_release`` answers "not yet" while the pool
    says pending and keeps device AND host copy; the completion (``_qsa_pair_settle``) drains the cap's deferred set; the switch restores
    the old release; a pool that cannot tell / raises changes nothing; the wait is named once per node.
"""
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(__file__)

import logging
import shutil
import time

import pytest
import torch

from flliper.srt.mem_cache import unified_radix_cache as U
from flliper.srt.mem_cache.storage.file.hicache_arena import ShmArena
from flliper.srt.mem_cache.unified_cache_components.tree_component import ComponentType

from test_arena_mamba_direct_1427 import S, TOTAL, _device_pool, _pool
from test_formhp_ankerlimit_1110 import _d_env, _round
from test_mamba_anchor_interval_path_cap_0924 import _fixture, _node_at

needs_gcc = pytest.mark.skipif(shutil.which("gcc") is None, reason="needs gcc")
URC = U.UnifiedRadixCache
STEM = "h9.mamba.sfx"


# ------------------------------------------------------------------------------------------------------------- the pool, real arena
def _written(tmp_path):
    arena = ShmArena(str(tmp_path / "mamba.bin"), TOTAL, 8)
    p = _pool(arena)
    rows = p.alloc_write(["h9"])
    assert rows is not None and p.is_arena_id(int(rows[0]))
    p.backup_from_device_all_layer(_device_pool(), rows, torch.tensor([3]), "direct")   # the bytes are in the slot
    p._backend.l3_listed = lambda stems: [False for _ in stems]                          # no L3 copy yet (the write-behind has not run)
    p._backend._l3idx = object()
    return arena, p, rows


@needs_gcc
def test_metal_a_written_uncompleted_anchor_freed_is_gone_under_its_stem(tmp_path):
    """The wall of the metal: the bytes are written, the ack came, the completion has not -- ``free`` discards the slot."""
    arena, p, rows = _written(tmp_path)
    assert p.write_pending(rows) is True
    assert p.free(rows) == 1
    slot, state = arena.find_slots([STEM])[0]
    assert not (slot >= 0 and state == 2), "a pending row freed left a COMPLETE slot: the metal's loss is not reproduced"
    assert p.anchor_held("h9") is False, "no arena slot, no L3 copy: the anchor exists nowhere"
    assert p.write_pending(rows) is False


@needs_gcc
def test_completed_first_the_anchor_stays_complete_when_the_reference_goes(tmp_path):
    """What the release finds after the wait: the slot COMPLETE under its stem, unreferenced -- findable, and the write-behind copies it."""
    arena, p, rows = _written(tmp_path)
    assert p.complete_write(rows) == 1
    assert p.write_pending(rows) is False
    assert p.free(rows) == 1
    assert arena.find_slots([STEM]) == [(int(rows[0]) - S, 2)]
    assert p.anchor_held("h9") is True


@needs_gcc
def test_write_pending_is_false_for_staging_rows_and_empty_values(tmp_path):
    arena, p, rows = _written(tmp_path)
    assert p.write_pending(None) is False
    assert p.write_pending(torch.empty(0, dtype=torch.int64)) is False
    assert p.write_pending(torch.tensor([0, S - 1])) is False, "staging rows carry read-backs: never pending"
    assert p.write_pending(torch.tensor([0, int(rows[0])])) is True, "one pending arena row among others is enough"
    p.arena = None
    assert p.write_pending(rows) is False, "an unbound pool cannot tell: as before"


# ------------------------------------------------------------------------------------------------------------- the tree, real cache
class _Pool:
    """The one question the cap asks of the anchor pool."""

    def __init__(self, pending=True, raises=False):
        self.pending, self.raises, self.asked = pending, raises, 0

    def write_pending(self, host_value):
        self.asked += 1
        if self.raises:
            raise RuntimeError("unreadable")
        return bool(self.pending)


@pytest.fixture
def tree(monkeypatch):
    _d_env(monkeypatch)
    monkeypatch.delenv("FLLIPER_PDFLIP_CAP_WAIT_COMPLETE", raising=False)
    for k in ("_cap_wait_complete_n", "_cap_wait_complete_nodes"):
        monkeypatch.setattr(URC, k, 0, raising=False)
    fx = _fixture()
    prompt = list(range(700, 700 + 41))
    _round(fx, "a", prompt, 9)
    _round(fx, "b", prompt, 17)
    node = _node_at(fx.cache, 16, prompt=prompt[:16])
    cd = node.component_data[ComponentType.MAMBA]
    assert cd.value is not None and cd.lock_ref == 0 and node.write_through_pending_id is None
    cd.host_value = torch.tensor([7])            # the anchor's host row: written by the turn end, the ack came
    return fx, node, cd, fx.cache.components[ComponentType.MAMBA]


def _with_pool(monkeypatch, pool):
    monkeypatch.setattr(URC, "_pdflip_mamba_pool", lambda self: pool, raising=False)
    return pool


def test_metal_the_release_waits_while_the_host_copy_is_not_completed(tree, monkeypatch, caplog):
    """The metal's second: pending id cleared, lock gone, the row still pending. The old release freed device and host here."""
    fx, node, cd, mc = tree
    pool = _with_pool(monkeypatch, _Pool(pending=True))
    with caplog.at_level(logging.INFO):
        assert fx.cache._pdflip_cap_release(node, mc) is False
        assert fx.cache._pdflip_cap_release(node, mc) is False
    assert cd.value is not None and cd.host_value is not None, "a copy left although its only host copy was not complete"
    assert pool.asked == 2 and URC._cap_wait_complete_n == 2 and URC._cap_wait_complete_nodes == 1
    said = [r.getMessage() for r in caplog.records if "PATH-CAP WAIT-COMPLETE" in r.getMessage()]
    assert len(said) == 1 and f"node={node.id}" in said[0] and "depth=16" in said[0], said
    pool.pending = False                          # the completion came
    assert fx.cache._pdflip_cap_release(node, mc) is True
    assert cd.value is None and cd.host_value is None


def test_the_completion_drains_the_caps_deferred_set(tree, monkeypatch):
    """The event that releases the waiting anchor: ``_qsa_pair_settle`` completed the slots (the ack's own drain ran before)."""
    fx, node, cd, mc = tree
    pool = _with_pool(monkeypatch, _Pool(pending=True))
    node._pdflip_capped = True
    fx.cache._pdflip_cap_deferred = {node.id: node}
    assert fx.cache._pdflip_cap_drain() == 0 and node.id in fx.cache._pdflip_cap_deferred, "the ack's drain: not yet"
    completed = []

    def complete(self, n):
        completed.append(n.id)
        pool.pending = False                      # complete_write took the row out of the pool's pending set
        return True

    monkeypatch.setattr(URC, "_pdflip_direct_complete", complete)
    fx.cache._qsa_pair_deferred = {41: ([node], time.perf_counter())}
    fx.cache._qsa_pair_op_of = {id(node): 41}
    assert URC._qsa_pair_settle(fx.cache, 41, "ack") == 1
    assert completed == [node.id]
    assert node.id not in fx.cache._pdflip_cap_deferred, "the completion did not drain the cap: the anchor waits for some later ack"
    assert cd.value is None and cd.host_value is None


def test_a_settle_without_waiting_anchors_never_runs_the_drain(tree, monkeypatch):
    fx, node, cd, mc = tree
    _with_pool(monkeypatch, _Pool(pending=False))
    ran = []
    monkeypatch.setattr(URC, "_pdflip_cap_drain", lambda self: ran.append(1) or 0)
    monkeypatch.setattr(URC, "_pdflip_direct_complete", lambda self, n: True)
    fx.cache._pdflip_cap_deferred = {}
    fx.cache._qsa_pair_deferred = {5: ([node], time.perf_counter())}
    fx.cache._qsa_pair_op_of = {id(node): 5}
    assert URC._qsa_pair_settle(fx.cache, 5, "ack") == 1 and ran == []


def test_the_switch_restores_the_old_release(tree, monkeypatch):
    fx, node, cd, mc = tree
    pool = _with_pool(monkeypatch, _Pool(pending=True))
    monkeypatch.setenv("FLLIPER_PDFLIP_CAP_WAIT_COMPLETE", "0")
    assert fx.cache._pdflip_cap_release(node, mc) is True
    assert cd.value is None and cd.host_value is None and pool.asked == 0


@pytest.mark.parametrize("pool", [None, object(), _Pool(raises=True)], ids=["no_pool", "pool_without_the_question", "probe_raises"])
def test_a_pool_that_cannot_tell_changes_nothing(tree, monkeypatch, pool):
    """DEADLOCK DIRECTION: the wait hangs on a positive answer only -- no pool, an old pool, a raising probe: the release as before."""
    fx, node, cd, mc = tree
    _with_pool(monkeypatch, pool)
    assert fx.cache._pdflip_cap_release(node, mc) is True
    assert cd.value is None and cd.host_value is None


def test_a_device_only_anchor_is_not_asked(tree, monkeypatch):
    """The guard is about a HOST copy in flight: without one the older rules decide (here: device-only, unpublished -> not yet)."""
    fx, node, cd, mc = tree
    pool = _with_pool(monkeypatch, _Pool(pending=True))
    cd.host_value = None
    fx.cache._pdflip_cap_release(node, mc)
    assert pool.asked == 0


def test_a_locked_or_write_pending_anchor_answers_before_the_pool_is_asked(tree, monkeypatch):
    fx, node, cd, mc = tree
    pool = _with_pool(monkeypatch, _Pool(pending=True))
    node.write_through_pending_id = 99
    assert fx.cache._pdflip_cap_release(node, mc) is False and pool.asked == 0
    node.write_through_pending_id = None
    fx.cache.inc_lock_ref(node)
    assert fx.cache._pdflip_cap_release(node, mc) is False and pool.asked == 0
