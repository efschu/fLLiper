# SPDX-License-Identifier: Apache-2.0
"""MAMBA-ID-GUARD (formhp-mamba-id-1112): the range check at every writer of a node's mamba id, and the refusal of a resume from a bad id.

hf6s: ``MAMBA-COW-WATCH BAD kind=cow which=src node=1393 value=1353536 pool_rows=170`` (1 353 536 = 21 149 x 64: a page-aligned KV token index in a
mamba id table), then the assert in ``t[:, src]`` of the prefix-resume COW and the dead process. Hermetic, CPU only: the REAL UnifiedRadixCache harness of
test_formhp_ankerlimit_1110 (rounds drive the real insert / commit path, so the guard's hooks run); the CUDA branch (pinned slot + event) is modelled by a fake slot.
"""
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(__file__)

import logging

import pytest
import torch

from flliper.srt.mem_cache import mamba_cow_watch as mcw
from flliper.srt.mem_cache import mamba_id_guard as mig
from flliper.srt.mem_cache.unified_cache_components.tree_component import ComponentType

from array import array

from flliper.srt.managers.schedule_batch import Req
from flliper.srt.mem_cache.base_prefix_cache import MatchPrefixParams
from flliper.srt.mem_cache.radix_cache import RadixKey
from flliper.srt.sampling.sampling_params import SamplingParams

from test_formhp_ankerlimit_1110 import _d_env, _node_at, _round, _fixture


def _resume(fx, rid, prompt):
    """The admission's prefix-resume match: with the request and cow_mamba=True, the path ``finalize_match_result`` plans the COW on."""
    req = Req(rid=rid, origin_input_text="", origin_input_ids=array("q", prompt), sampling_params=SamplingParams(temperature=0, max_new_tokens=1))
    req.output_ids = array("q")
    req.full_untruncated_fill_ids = array("q", prompt)
    req.swa_uuid_for_lock = None
    req.extra_key = None
    mr = fx.cache.match_prefix(MatchPrefixParams(key=RadixKey(array("q", prompt)), req=req, cow_mamba=True))
    return req, mr


class _N:
    """A weak-referenceable node stand-in (SimpleNamespace is not)."""

    def __init__(self, id):
        self.id = id


@pytest.fixture
def fx(monkeypatch):
    _d_env(monkeypatch)
    mig._STAT.update({"sets": 0, "dropped": 0, "bad": 0, "refused": 0})
    return _fixture()


def _anchor_node(fx, depth=40):
    prompt = list(range(700, 700 + 41))
    for k, end in enumerate((9, 17, 25, 33, 41)):
        _round(fx, f"r{k}", prompt, end)
    return prompt, _node_at(fx.cache, depth, prompt=prompt[:depth])


def test_the_writers_record_the_set_time_ids_on_the_node(fx):
    prompt, n = _anchor_node(fx)
    assert mig._STAT["sets"] > 0
    host = n.__dict__.get("_mig_host")
    v = n.component_data[ComponentType.MAMBA].value
    assert host == [int(x) for x in v.reshape(-1).tolist()] and not n.__dict__.get("_mig_bad")


def test_a_bad_id_at_set_is_named_with_value_kv_label_chain_and_ptr(fx, caplog):
    prompt, n = _anchor_node(fx)
    caplog.set_level(logging.ERROR, logger=mig.logger.name)
    n.component_data[ComponentType.MAMBA].value = torch.tensor([1353536], dtype=torch.int64)
    mig._STAT["bad"] = 0
    mig.note_set(fx.cache, n, n.component_data[ComponentType.MAMBA].value, "test_setter")
    ln = [m for m in caplog.messages if m.startswith("MAMBA-ID-GUARD BAD AT SET")]
    assert len(ln) == 1, caplog.messages
    assert "value=1353536" in ln[0] and "kv_loc_shaped=" in ln[0] and "site=test_setter:" in ln[0] and "ptr=0x" in ln[0], ln[0]
    assert n._mig_bad and mig.host_text(n) == "1353536"


def test_a_resume_from_a_bad_id_is_refused_by_name_and_reprefills_instead_of_the_cow(fx, caplog):
    prompt, n = _anchor_node(fx)
    n.component_data[ComponentType.MAMBA].value = torch.tensor([1353536], dtype=torch.int64)
    mig.note_set(fx.cache, n, n.component_data[ComponentType.MAMBA].value, "test_setter")
    caplog.set_level(logging.ERROR, logger=mig.logger.name)
    req, mr = _resume(fx, "next", list(prompt[:40]) + [999, 998])  # resumes at the anchor of depth 40 -- the poisoned node
    assert len(mr.device_indices) != 40, "the resume from the bad id must not happen"
    assert any(m.startswith("MAMBA-ID-DEFECT") and "node=%s" % n.id in m and "set_host=1353536" in m for m in caplog.messages), caplog.messages
    assert getattr(req, "mamba_cow_src_index", None) is None, "no COW source was planned from the bad id"


def test_mutant_without_the_guard_the_resume_goes_ahead_to_the_bad_id(fx, monkeypatch):
    prompt, n = _anchor_node(fx)
    n.component_data[ComponentType.MAMBA].value = torch.tensor([1353536], dtype=torch.int64)
    monkeypatch.setenv("FLLIPER_MAMBA_ID_GUARD", "0")
    mig.note_set(fx.cache, n, n.component_data[ComponentType.MAMBA].value, "test_setter")
    req, mr = _resume(fx, "next", list(prompt[:40]) + [999, 998])
    assert len(mr.device_indices) == 40 and req.mamba_cow_src_index is not None, "guard off: the old behaviour (the COW would assert on the card)"


def test_a_good_node_and_a_replaced_value_are_not_refused(fx):
    prompt, n = _anchor_node(fx)
    v = n.component_data[ComponentType.MAMBA].value
    assert not mig.node_refused(n, v)
    n._mig_bad = True
    assert not mig.node_refused(n, v.clone()), "the answer belongs to the tensor that was set; a different tensor is not judged by it"


class _Ev:
    """A fake CUDA event: ``query`` is the test's switch."""
    instances = []

    def __init__(self):
        self.done = True
        _Ev.instances.append(self)

    def record(self):
        pass

    def query(self):
        return self.done


@pytest.fixture
def cuda_model(monkeypatch):
    """The pinned-slot branch on a CPU tensor: forced async path, fake events, a clean ring."""
    mig._RING.clear()
    mig._PENDING.clear()
    mig._DROP_SAID[0] = False
    _Ev.instances.clear()
    monkeypatch.setattr(mig, "_force_async", True)
    monkeypatch.setattr(mig, "_new_event", _Ev)
    yield
    mig._RING.clear()
    mig._PENDING.clear()


def test_the_cuda_branch_never_waits_the_answer_arrives_when_the_event_is_done(fx, cuda_model, monkeypatch):
    prompt, n = _anchor_node(fx)
    mig._PENDING.clear()
    bad = torch.tensor([21149 * 64], dtype=torch.int64)
    n.component_data[ComponentType.MAMBA].value = bad
    _Ev.instances.clear()
    monkeypatch.setattr(mig, "_new_event", lambda: (lambda e: (setattr(e, "done", False), e)[1])(_Ev()))     # copies that have not finished
    mig.note_set(fx.cache, n, bad, "t")
    assert len(mig._PENDING) == 1 and not n._mig_bad and mig.host_text(n) == "-", "event not done: no verdict, no wait"
    _Ev.instances[-1].done = True
    mig.poll()
    assert not mig._PENDING and n._mig_bad and mig.host_text(n) == str(21149 * 64)


def test_the_ring_never_leaks_slots_come_back_over_far_more_than_64_sets_of_nodes_nobody_resumes(fx, cuda_model):
    """Review A1: slots used to come back only at the COW of the very node -- a leaf nobody resumes held its slot for ever and after ~64 sets the guard was mute."""
    prompt, n = _anchor_node(fx)
    mig._PENDING.clear()
    for i in range(300):
        nd = _N(id=i)
        mig.note_set(fx.cache, nd, torch.tensor([3], dtype=torch.int64), "t")        # events are done at once (fake): the next call's poll frees the slot
    assert mig._STAT["dropped"] == 0 and len(mig._RING) <= 2, (mig._STAT, len(mig._RING))
    bad_node = _N(id=999)
    mig.note_set(fx.cache, bad_node, torch.tensor([1353536], dtype=torch.int64), "t")
    mig.poll()
    assert bad_node._mig_bad, "still armed after 300 sets"


def test_with_every_slot_busy_a_set_is_dropped_named_once_and_the_guard_recovers(fx, cuda_model, caplog, monkeypatch):
    caplog.set_level(logging.WARNING, logger=mig.logger.name)
    held = []
    def busy():
        e = _Ev()
        e.done = False
        held.append(e)
        return e
    monkeypatch.setattr(mig, "_new_event", busy)
    nodes = [_N(id=i) for i in range(mig.RING + 5)]
    for nd in nodes:
        mig.note_set(fx.cache, nd, torch.tensor([3], dtype=torch.int64), "t")
    assert mig._STAT["dropped"] == 5
    lines = [m for m in caplog.messages if m.startswith("MAMBA-ID-GUARD dropped a set")]
    assert len(lines) == 1, caplog.messages
    for e in held:
        e.done = True
    mig.poll()
    monkeypatch.setattr(mig, "_new_event", _Ev)
    again = _N(id=1000)
    mig.note_set(fx.cache, again, torch.tensor([1353536], dtype=torch.int64), "t")
    mig.poll()
    assert again._mig_bad, "recovered once the copies finished"


def test_a_dead_node_and_a_node_set_again_get_no_stale_verdict_and_free_their_slot(fx, cuda_model, monkeypatch):
    import gc

    bad = torch.tensor([1353536], dtype=torch.int64)
    held = []
    def busy():
        e = _Ev()
        e.done = False
        held.append(e)
        return e
    monkeypatch.setattr(mig, "_new_event", busy)
    a = _N(id=1)
    mig.note_set(fx.cache, a, bad, "t")
    mig.note_set(fx.cache, a, torch.tensor([3], dtype=torch.int64), "t")             # set again: the first answer is for a value nobody reads
    b = _N(id=2)
    mig.note_set(fx.cache, b, bad, "t")
    del b
    gc.collect()
    for e in held:
        e.done = True
    mig.poll()
    assert not a._mig_bad, "the verdict of the replaced set must not mark the node"
    assert not mig._PENDING and all(s["free"] for s in mig._RING), "all slots are back"


def test_mamba_cow_watch_poll_also_judges_the_guards_finished_copies(fx, cuda_model):
    bad = torch.tensor([1353536], dtype=torch.int64)
    nd = _N(id=7)
    mig.note_set(fx.cache, nd, bad, "t")
    assert not nd._mig_bad
    mcw.poll()
    assert nd._mig_bad


def test_the_node_keeps_a_weak_reference_to_the_value_not_a_strong_one(fx):
    import gc, weakref

    prompt, n = _anchor_node(fx)
    v = torch.tensor([5], dtype=torch.int64)
    n.component_data[ComponentType.MAMBA].value = v
    mig.note_set(fx.cache, n, v, "t")
    assert isinstance(n._mig_val, weakref.ReferenceType) and n._mig_val() is v
    n.component_data[ComponentType.MAMBA].value = None
    del v
    gc.collect()
    assert n._mig_val() is None, "the guard does not keep the id tensor alive"


def test_a_refused_node_loses_the_id_without_the_allocator_and_the_next_match_ends_at_the_predecessor(fx, caplog):
    prompt, n = _anchor_node(fx)
    mc = fx.cache.components[ComponentType.MAMBA]
    free_before = fx.pool.mamba_allocator.available_size()
    ev_before = fx.cache.component_evictable_size_[ComponentType.MAMBA]
    n.component_data[ComponentType.MAMBA].value = torch.tensor([1353536], dtype=torch.int64)
    mig.note_set(fx.cache, n, n.component_data[ComponentType.MAMBA].value, "t")
    caplog.set_level(logging.ERROR, logger=mig.logger.name)
    req, mr = _resume(fx, "n1", list(prompt[:40]) + [999, 998])
    assert len(mr.device_indices) != 40
    assert n.component_data[ComponentType.MAMBA].value is None, "the bad id is released from the node"
    assert fx.cache.component_evictable_size_[ComponentType.MAMBA] == ev_before - 1
    assert fx.pool.mamba_allocator.available_size() == free_before, "the id never went back to the allocator"
    assert not fx.cache.lru_lists[ComponentType.MAMBA].in_list(n)
    req2, mr2 = _resume(fx, "n2", list(prompt[:40]) + [999, 998])
    assert 0 < len(mr2.device_indices) < 40, "the next match ends at the predecessor anchor, not the root: %d" % len(mr2.device_indices)
    assert len([m for m in caplog.messages if m.startswith("MAMBA-ID-DEFECT")]) == 1, "refused ONCE: the second match never meets the bad id"


def test_the_refusal_is_off_on_a_replica_tree_but_the_guard_still_names_the_set(fx, monkeypatch, caplog):
    prompt, n = _anchor_node(fx)
    n.component_data[ComponentType.MAMBA].value = torch.tensor([1353536], dtype=torch.int64)
    caplog.set_level(logging.ERROR, logger=mig.logger.name)
    mig.note_set(fx.cache, n, n.component_data[ComponentType.MAMBA].value, "t")
    monkeypatch.setattr(type(fx.cache), "_chainmiss_local_tree", staticmethod(lambda tree: False))
    req, mr = _resume(fx, "n1", list(prompt[:40]) + [999, 998])
    assert len(mr.device_indices) == 40, "no per-rank refusal on a replica tree (rank divergence)"
    assert any(m.startswith("MAMBA-ID-GUARD BAD AT SET") for m in caplog.messages)


def test_d_seat_compact_repoint_and_set_value_and_l15_remap_are_guarded(fx, caplog):
    from flliper.srt.pdflip.d_seat_compact import TreeView

    prompt, n = _anchor_node(fx)
    caplog.set_level(logging.ERROR, logger=mig.logger.name)
    tv = TreeView(fx.cache)
    orig = n.component_data[ComponentType.MAMBA].value
    tv.repoint(n, 1353536)                                         # a host int: judged at once
    ln = [m for m in caplog.messages if m.startswith("MAMBA-ID-GUARD BAD AT SET")]
    assert len(ln) == 1 and "value=1353536" in ln[0] and "d_seat_compact.repoint" in ln[0], caplog.messages
    caplog.clear()
    tv.set_value(n, orig)                                          # the rollback puts the original back: a good value, no line
    assert not [m for m in caplog.messages if m.startswith("MAMBA-ID-GUARD BAD")] and not n._mig_bad
    from flliper.srt.pdflip import l15_bind

    n.component_data[ComponentType.MAMBA].value = torch.tensor([1353536], dtype=torch.int64)
    l15_bind.rewrite_tree_node = getattr(l15_bind, "rewrite_tree_node", None)
    mig.note_set(None, n, n.component_data[ComponentType.MAMBA].value, "l15_bind.remap")      # no cache handle: the last known rows
    assert n._mig_bad


def test_the_cow_witness_line_carries_the_set_time_value_next_to_the_read_one(caplog):
    caplog.set_level(logging.ERROR, logger=mcw.logger.name)
    mcw.capture("cow", 170, [torch.tensor([1353536], dtype=torch.int64)], meta=[("rid1", 1393, "set_via_x", "1353536")], which=["src"], via="v")
    ln = [m for m in caplog.messages if m.startswith("MAMBA-COW-WATCH BAD")]
    assert len(ln) == 1 and "value=1353536 set_host=1353536 pool_rows=170" in ln[0], ln
    caplog.clear()
    mcw.capture("cow", 170, [torch.tensor([1353536], dtype=torch.int64)], meta=[("rid1", 1393, "set_via_x")], which=["src"], via="v")   # the old 3-tuple still works
    assert any("set_host=-" in m for m in caplog.messages)


def test_a_failing_guard_is_named_once_never_silent_never_raising(fx, caplog, monkeypatch):
    prompt, n = _anchor_node(fx)
    caplog.set_level(logging.WARNING, logger=mig.logger.name)
    caplog.clear()
    mig._UNAVAILABLE_SAID[0] = False

    def boom(cache):
        raise RuntimeError("pin_memory requires CUDA")
    monkeypatch.setattr(mig, "pool_rows", boom)
    v = torch.tensor([3], dtype=torch.int64)
    mig.note_set(fx.cache, n, v, "x")                      # raises inside -> named, not raised
    mig.note_set(fx.cache, n, v, "x")                      # again: still ONE line
    lines = [m for m in caplog.messages if m.startswith("MAMBA-ID-GUARD unavailable")]
    assert len(lines) == 1 and "note_set" in lines[0] and "RuntimeError" in lines[0] and "pin_memory requires CUDA" in lines[0], caplog.messages
    monkeypatch.undo()
    mig._UNAVAILABLE_SAID[0] = False
    caplog.clear()
    mig._PENDING.append({"slot": object()})               # a broken pending entry (the event query fails): poll names it
    mig.poll()
    assert any(m.startswith("MAMBA-ID-GUARD unavailable (poll") for m in caplog.messages), caplog.messages
    mig._PENDING.clear()
