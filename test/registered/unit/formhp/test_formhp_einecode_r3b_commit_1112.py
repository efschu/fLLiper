# SPDX-License-Identifier: Apache-2.0
"""formhp-einecode R3b (decision 12.11., Ein Code, line A): the V100's COMMIT steps as ``PeerControl.commit_hooks`` (``pre_commit`` / ``post_cells``).

PeerControl's COMMIT is "bytes (``data.commit``), then the map (``apply_cells``)". The V100's is more: the orphans of an older cascade job, the WHOLE-record refusal with rollback and a NACK
(NACK_FP + 4 x u16), the g2l views (``_sync_g2l`` on the round stream), the release of the outgoing slots, the landed-copy book, the mirror's gaps. R3b adds the hook point and puts the
V100's steps behind it -- as the SAME two bodies the V100's own ``_apply_one`` (the named fallback until R3c) runs: ``V100Peer._commit_plan`` / ``_commit_after``.

Pinned (CPU, plain pytest, never -n; no card):
  C1  PeerControl without hooks is the 3080's COMMIT byte for byte: ``data.commit`` first, then ``apply_cells``, the ack carries the digest; nothing else is called
  C2  the hook protocol: ``pre_commit`` runs BEFORE the cells (tables unchanged, the cells and the job as sent) and TAKES THE PLACE of ``data.commit``; ``post_cells`` runs right AFTER
      ``apply_cells`` (tables changed); a refusal = NACK_FP + the detail on the wire, the map unchanged, ``post_cells`` NOT called, the record counts as applied (the next record is in sequence)
  C3  DIFFERENTIAL: the same records through the V100's own ``_apply_one`` and through PeerControl + V100CommitHooks give the same tables, the same arena (held / released slots), the same
      landed-copy book, the same ``_sync_g2l`` calls, the same swap counters, and the same answer on the wire (digest / NACK detail) -- COMMIT that moves an own expert away (release), a refusal
      (no slot), orphan release at a later job, a job-0 record that must leave an open job's landed copy alone, a mirror gap, a cell outside the map
  C4  the touch rule: the V100's own COMMIT path moves the tier-map view's version (PeerControl's digest cache would otherwise answer for the old map)
MUTANTS (pytest.raises on the pin): hooks ignored (the 3080 path runs ``data.commit`` + cells without the V100's steps); ``data.commit`` called in addition to ``pre_commit``; ``post_cells`` before
the cells; a refusal that still applies the cells; the old path without ``touch``."""

from __future__ import annotations

import contextlib
import os
import struct
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

import test_formhp_v100_room_1106 as RM  # noqa: E402  (its V100Peer fakes: FakeIngest, Win, the record writer; one definition of the stand-in)
from flliper.srt.layers.moe import formhp_control as ctl  # noqa: E402

P = RM.P            # the peer module as that test loads it
T4, T5, CPU, HOST = RM.T4, RM.T5, RM.TIER_CPU, RM.TIER_HOST


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    RM.vr.reset_for_tests()
    monkeypatch.setattr(torch.cuda, "stream", lambda s=None: contextlib.nullcontext())
    monkeypatch.setenv("FLLIPER_FORMHP_ACKFP_NOSYNC", "0")
    yield


# ---------------------------------------------------------------------------------------------------------------------------------- the PeerControl world
def _world(tier_of, slot_of, cpu_row, tier_map=None, data=None):
    """A real HostControl and ONE real PeerControl over the in-process fabric; the peer's map = ``tier_map`` (default: a V100TierMapView over copies of the tables)."""
    from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry, FormhpExchangeV2
    from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap
    from flliper.srt.layers.moe.formhp_transport import FabricTransport, InProcessFabric

    L = tier_of.shape[0]
    base = dict(host_rank=0, peers=(1,), hidden_size=64, top_k=2, dtype_bytes=2, max_decode_rows=4, prefill_sub_chunk_rows=4, buffer_depth=2, layers_per_round=L, window_bytes=1)
    probe = FormhpExchangeGeometry(**base)
    base["window_bytes"] = max(probe.required_host_window_bytes, probe.required_peer_window_bytes)
    geo = ctl.geometry_with_control(FormhpExchangeGeometry(**base), 64)
    fabric = InProcessFabric()
    ex = {r: FormhpExchangeV2(FabricTransport(fabric, r), geo, r, dtype=torch.bfloat16) for r in (0, 1)}
    host_map = ExpertTierMap(torch.from_numpy(tier_of.copy()), torch.from_numpy(slot_of.copy()), torch.from_numpy(cpu_row.copy()), device="cpu")
    host = ctl.HostControl(ex[0], 64)
    host.attach_map(host_map)
    pc = ctl.PeerControl(ex[1], tier_map, 64, data=data)
    return host, pc


def _wire_ack(host, pc):
    lay = pc.layout
    flag = int(host.ex._read_u32(lay.ack_flag(pc.seat)))
    word = bytes(host.ex.window[lay.ack_fp(pc.seat):lay.ack_fp(pc.seat) + 16].numpy().tobytes())
    return flag, word


class _Hooks:
    """A recording hook object over a PeerControl's tables."""

    def __init__(self, view, refuse=None):
        self.view, self.refuse, self.calls = view, refuse, []

    def pre_commit(self, seq, cells, job):
        self.calls.append(("pre", int(seq), int(job), np.asarray(cells).tolist(), int(self.view.tier_of[0, 3])))
        return self.refuse

    def post_cells(self, seq, cells, job):
        self.calls.append(("post", int(seq), int(job), int(self.view.tier_of[0, 3])))


class _Data:
    def __init__(self):
        self.calls = []

    def commit(self, cells, job):
        self.calls.append(("commit", int(job), np.asarray(cells).tolist()))


def _tabs(L=2, E=16):
    return np.zeros((L, E), np.uint8), np.full((L, E), -1, np.int16), np.full((L, E), -1, np.int32)


def _digest_after(tabs, cells):
    t, s, r = (a.copy() for a in tabs)
    for l, e, tt, ss, rr in cells:
        t[l, e], s[l, e], r[l, e] = tt, ss, rr
    return P.tier_map_digest_np(t, s, r)


# ---------------------------------------------------------------------------------------------------------------------------------- C1
def test_c1_without_hooks_the_commit_is_the_3080s_bytes_then_map():
    tabs = _tabs()
    view = P.V100TierMapView(*(a.copy() for a in tabs))
    data = _Data()
    host, pc = _world(*tabs, tier_map=view, data=data)
    assert pc.commit_hooks is None
    cells = np.array([[0, 3, 2, 4, -1]], np.int32)
    host.send(cells, _digest_after(tabs, cells), kind=ctl.KIND_COMMIT, job=7)
    assert pc.apply_pending() == 1
    assert data.calls == [("commit", 7, cells.tolist())] and int(view.tier_of[0, 3]) == 2
    flag, word = _wire_ack(host, pc)
    assert word[:8] == _digest_after(tabs, cells) and flag == pc.counter_base + 1 and host.verify()


# ---------------------------------------------------------------------------------------------------------------------------------- C2
def test_c2_pre_commit_before_the_cells_post_cells_after_and_no_data_commit():
    tabs = _tabs()
    view = P.V100TierMapView(*(a.copy() for a in tabs))
    data = _Data()
    host, pc = _world(*tabs, tier_map=view, data=data)
    pc.commit_hooks = hk = _Hooks(view)
    cells = np.array([[0, 3, 2, 4, -1], [1, 5, 3, -1, 9]], np.int32)
    host.send(cells, _digest_after(tabs, cells), kind=ctl.KIND_COMMIT, job=7)
    assert pc.apply_pending() == 1
    assert hk.calls == [("pre", pc.counter_base + 1, 7, cells.tolist(), 0), ("post", pc.counter_base + 1, 7, 2)], hk.calls   # before: tier 0, after: tier 2
    assert data.calls == [], "pre_commit TAKES THE PLACE of data.commit"
    assert _wire_ack(host, pc)[1][:8] == _digest_after(tabs, cells) and host.verify()


def test_c2b_a_refusal_is_a_nack_the_map_is_unchanged_and_the_next_record_is_in_sequence():
    tabs = _tabs()
    view = P.V100TierMapView(*(a.copy() for a in tabs))
    data = _Data()
    host, pc = _world(*tabs, tier_map=view, data=data)
    pc.commit_hooks = hk = _Hooks(view, refuse=("no free local slot", (0, 3, 2, 2)))
    cells = np.array([[0, 3, 2, 4, -1]], np.int32)
    d0 = ctl.tier_map_digest(view)
    host.send(cells, _digest_after(tabs, cells), kind=ctl.KIND_COMMIT, job=7)
    assert pc.apply_pending() == 1
    flag, word = _wire_ack(host, pc)
    assert word[:8] == ctl.NACK_FP and struct.unpack("<4H", word[8:16]) == (0, 3, 2, 2) and flag == pc.counter_base + 1
    assert [c[0] for c in hk.calls] == ["pre"], "post_cells is NOT called for a refused record"
    assert ctl.tier_map_digest(view) == d0 and int(view.tier_of[0, 3]) == 0 and data.calls == []
    assert pc.n_applied == 1 and pc.next_want == pc.counter_base + 2
    hk.refuse = None                                                     # the peer serves on: the next record is applied
    host.expected_fp = None                                              # (the HOST's own bookkeeping: a refused COMMIT stays a named divergence there -- not under test)
    cells2 = np.array([[1, 1, 2, 0, -1]], np.int32)
    host.send(cells2, _digest_after(tabs, cells2), kind=ctl.KIND_COMMIT, job=8)
    assert pc.apply_pending() == 1 and int(view.tier_of[1, 1]) == 2 and _wire_ack(host, pc)[1][:8] == _digest_after(tabs, cells2)


def test_c2c_a_raising_pre_commit_applies_nothing():
    tabs = _tabs()
    view = P.V100TierMapView(*(a.copy() for a in tabs))
    host, pc = _world(*tabs, tier_map=view)

    class Boom(_Hooks):
        def pre_commit(self, seq, cells, job):
            raise RuntimeError("scale check failed")

    pc.commit_hooks = Boom(view)
    cells = np.array([[0, 3, 2, 4, -1]], np.int32)
    host.send(cells, _digest_after(tabs, cells), kind=ctl.KIND_COMMIT, job=1)
    with pytest.raises(RuntimeError, match="scale check failed"):
        pc.apply_pending()
    assert int(view.tier_of[0, 3]) == 0


# ---------------------------------------------------------------------------------------------------------------------------------- C3 differential
SCENARIOS = {}


def scenario(f):
    SCENARIOS[f.__name__] = f
    return f


@scenario
def s_own_expert_moves_away():
    """A KV-elastic style record (job 0): an own expert goes to the CPU tier, another cell moves on the host -- the outgoing slot is released, the g2l rows of both layers synced."""
    return dict(peer={}, records=[(P.KIND_COMMIT, 0, [(0, 10, CPU, -1, 3), (1, 30, HOST, 2, -1)])])


@scenario
def s_refused_without_slot():
    """cap 2 and full: an incoming expert with neither a landed copy nor a DOWN row for this job is refused WHOLE; expert 10 is not released either."""
    return dict(peer=dict(cap=2), records=[(P.KIND_COMMIT, 9, [(0, 20, T4, 2, -1), (0, 10, HOST, 5, -1)])])


@scenario
def s_orphan_of_an_older_job_is_released_at_the_next_cascade_record():
    return dict(peer=dict(cap=4, landed={(0, 20): 5}, loc_extra={(0, 20): 2}, tier_extra={(0, 20): HOST}), records=[(P.KIND_COMMIT, 6, [(1, 31, HOST, 1, -1)])])


@scenario
def s_job_zero_leaves_an_open_jobs_landed_copy_alone():
    return dict(peer=dict(cap=4, landed={(0, 20): 5}, loc_extra={(0, 20): 2}, tier_extra={(0, 20): HOST}), records=[(P.KIND_COMMIT, 0, [(0, 20, CPU, -1, 7)])])


@scenario
def s_mirror_gap_is_named_and_counted():
    return dict(peer=dict(cap=4, pf_tiers=(T5,)), records=[(P.KIND_COMMIT, 0, [(0, 40, T5, 0, -1)])])


@scenario
def s_two_records_in_sequence():
    return dict(peer={}, records=[(P.KIND_COMMIT, 0, [(0, 10, CPU, -1, 3)]), (P.KIND_COMMIT, 0, [(1, 33, HOST, 0, -1)])])


@scenario
def s_a_cell_outside_the_map():
    return dict(peer={}, records=[(P.KIND_COMMIT, 0, [(0, 600, HOST, 0, -1)])], raises=True)


def _old_peer(spec):
    p = RM._peer(cap=spec["peer"].get("cap", 3))
    for (L, e), slot in spec["peer"].get("loc_extra", {}).items():
        p.ing.loc[(L, e)] = slot
    for (L, e), t in spec["peer"].get("tier_extra", {}).items():
        p.tier_of[L, e] = t
    p._landed_by = dict(spec["peer"].get("landed", {}))
    p.pf_tiers = tuple(spec["peer"].get("pf_tiers", ()))
    p.n_experts = RM.E_
    return p


def _snap(p):
    sw = p.stats["swap"]
    return dict(tier_of=p.tier_of.tolist(), slot_of=p.slot_of.tolist(), cpu_row=p.cpu_row.tolist(), loc=sorted(p.ing.loc.items()), released=list(p.ing.released),
                landed_by=sorted(p._landed_by.items()), synced=[list(x) for x in p.synced],
                swap={k: sw.get(k, 0) for k in ("committed_in", "released", "nacks", "orphans")}, mirror_gaps=p.stats.get("mirror_gaps", 0),
                records=p.stats["records"], n_applied=p.n_applied)


def _run_old(spec):
    p = _old_peer(spec)
    answers = []
    for kind, job, cells in spec["records"]:
        RM._post(p, kind, job, cells, fp=bytes(8) if spec.get("raises") else None)
        p._apply_control()
        flag, word = RM._ack(p)
        answers.append(("nack", word[8:16]) if word[:8] == P.NACK_FP else ("digest", word[:8]))
    return p, answers


def _run_new(spec):
    p = _old_peer(spec)
    view = P.V100TierMapView(p.tier_of, p.slot_of, p.cpu_row)          # ONE memory with the peer's tables
    p.tier_map = view
    tabs = (p.tier_of.copy(), p.slot_of.copy(), p.cpu_row.copy())
    host, pc = _world(*tabs, tier_map=view)
    hooks = P.V100CommitHooks(p)
    pc.commit_hooks = pc.record_hooks = hooks          # R3c: one hooks object; pre_record releases the orphans of an older job
    pc.ack_note = p._ctl_ack_note                       # the record counter / the V100 NACK line (review A2)
    pc.settle_hook = p._ctl_settle
    p.control = pc                                      # n_applied / _inflight of the seat live in the control
    answers = []
    cur = [a.copy() for a in tabs]
    for kind, job, cells in spec["records"]:
        arr = np.asarray(cells, np.int32).reshape(-1, 5)
        try:
            fp = _digest_after(tuple(cur), cells)
        except IndexError:                  # a cell outside the map: no digest exists, the peer refuses before it compares
            fp = bytes(8)
        host.send(arr, fp, kind=kind, job=job)
        pc.apply_pending()
        flag, word = _wire_ack(host, pc)
        if word[:8] == ctl.NACK_FP:
            answers.append(("nack", word[8:16]))
        else:
            answers.append(("digest", word[:8]))
            for l, e, tt, ss, rr in cells:
                cur[0][l, e], cur[1][l, e], cur[2][l, e] = tt, ss, rr
    return p, answers


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_c3_the_same_records_through_the_old_path_and_through_peercontrol_give_the_same_peer(name):
    spec = SCENARIOS[name]()
    if spec.get("raises"):
        with pytest.raises(P.V100PeerError, match="outside the 2 x 512 map"):
            _run_old(spec)
        with pytest.raises(P.V100PeerError, match="outside the 2 x 512 map"):
            _run_new(spec)
        return
    po, ao = _run_old(spec)
    pn, an = _run_new(spec)
    assert ao == an, (ao, an)
    assert _snap(po) == _snap(pn)


def test_c3b_the_scenarios_cover_what_they_claim():
    po, ao = _run_old(s_own_expert_moves_away())
    assert po.ing.released == [(0, 10)] and po.synced == [[0, 1]] and ao[0][0] == "digest"
    po, ao = _run_old(s_refused_without_slot())
    assert ao[0][0] == "nack" and po.ing.released == [] and po.stats["swap"]["nacks"] == 1
    po, ao = _run_old(s_orphan_of_an_older_job_is_released_at_the_next_cascade_record())
    assert po.stats["swap"]["orphans"] == 1 and po.ing.local_of(0, 20) is None
    po, ao = _run_old(s_job_zero_leaves_an_open_jobs_landed_copy_alone())
    assert po.ing.local_of(0, 20) is not None and po._landed_by == {(0, 20): 5}
    po, ao = _run_old(s_mirror_gap_is_named_and_counted())
    assert po.stats["mirror_gaps"] == 1


# ---------------------------------------------------------------------------------------------------------------------------------- C4 touch
def test_c4_the_old_commit_path_moves_the_views_version():
    p = _old_peer(s_own_expert_moves_away())
    p.tier_map = P.V100TierMapView(p.tier_of, p.slot_of, p.cpu_row)
    v0 = p.tier_map.version
    RM._post(p, P.KIND_COMMIT, 0, [(0, 10, CPU, -1, 3)])
    p._apply_control()
    assert p.tier_map.version == v0 + 1
    # a refused record moves nothing
    q = _old_peer(s_refused_without_slot())
    q.tier_map = P.V100TierMapView(q.tier_of, q.slot_of, q.cpu_row)
    RM._post(q, P.KIND_COMMIT, 9, [(0, 20, T4, 2, -1)])
    q._apply_control()
    assert q.tier_map.version == 0


# ---------------------------------------------------------------------------------------------------------------------------------- MUTANTS
def test_mutant_hooks_ignored_is_red():
    """The 3080's path for a V100 peer: data.commit + cells and nothing of the V100's steps -> the differential pin sees the missing release / g2l sync."""
    spec = s_own_expert_moves_away()
    po, ao = _run_old(spec)
    p = _old_peer(spec)
    view = P.V100TierMapView(p.tier_of, p.slot_of, p.cpu_row)
    p.tier_map = view
    tabs = (p.tier_of.copy(), p.slot_of.copy(), p.cpu_row.copy())
    host, pc = _world(*tabs, tier_map=view)          # no commit_hooks
    cells = np.array(spec["records"][0][2], np.int32)
    host.send(cells, _digest_after(tabs, spec["records"][0][2]), kind=P.KIND_COMMIT, job=0)
    pc.apply_pending()
    with pytest.raises(AssertionError):
        assert _snap(po) == _snap(p)


def test_mutant_data_commit_in_addition_to_pre_commit_is_red():
    src = open(ctl.__file__).read()
    old = "            elif self.data is not None:\n"
    assert src.count(old) == 1
    import types as _t
    import sys as _s

    mod = _t.ModuleType("_mut_ctl_r3b")
    mod.__file__ = ctl.__file__
    _s.modules[mod.__name__] = mod
    try:
        exec(compile(src.replace(old, "            if self.data is not None:\n"), ctl.__file__, "exec"), mod.__dict__)
        tabs = _tabs()
        view = P.V100TierMapView(*(a.copy() for a in tabs))
        data = _Data()
        host, _ = _world(*tabs, tier_map=view)
        # a PeerControl of the mutant module on the same kind of world
        from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry, FormhpExchangeV2
        from flliper.srt.layers.moe.formhp_transport import FabricTransport, InProcessFabric

        base = dict(host_rank=0, peers=(1,), hidden_size=64, top_k=2, dtype_bytes=2, max_decode_rows=4, prefill_sub_chunk_rows=4, buffer_depth=2, layers_per_round=2, window_bytes=1)
        probe = FormhpExchangeGeometry(**base)
        base["window_bytes"] = max(probe.required_host_window_bytes, probe.required_peer_window_bytes)
        geo = ctl.geometry_with_control(FormhpExchangeGeometry(**base), 64)
        fab = InProcessFabric()
        ex = {r: FormhpExchangeV2(FabricTransport(fab, r), geo, r, dtype=torch.bfloat16) for r in (0, 1)}
        from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap

        hm = ExpertTierMap(*(torch.from_numpy(a.copy()) for a in tabs), device="cpu")
        h = ctl.HostControl(ex[0], 64)
        h.attach_map(hm)
        pc = mod.PeerControl(ex[1], view, 64, data=data)
        pc.commit_hooks = _Hooks(view)
        cells = np.array([[0, 3, 2, 4, -1]], np.int32)
        h.send(cells, _digest_after(tabs, cells), kind=ctl.KIND_COMMIT, job=1)
        pc.apply_pending()
        with pytest.raises(AssertionError):
            assert data.calls == [], "data.commit ran next to pre_commit"
    finally:
        _s.modules.pop(mod.__name__, None)


def test_mutant_a_refusal_that_applies_the_cells_is_red():
    tabs = _tabs()
    view = P.V100TierMapView(*(a.copy() for a in tabs))
    host, pc = _world(*tabs, tier_map=view)

    class Applying(_Hooks):
        def pre_commit(self, seq, cells, job):
            ctl.apply_cells(view, cells)           # the mutant applies the cells although it refuses
            return ("no slot", (0, 3, 2, 2))

    pc.commit_hooks = Applying(view)
    cells = np.array([[0, 3, 2, 4, -1]], np.int32)
    host.send(cells, _digest_after(tabs, cells), kind=ctl.KIND_COMMIT, job=1)
    pc.apply_pending()
    with pytest.raises(AssertionError):
        assert int(view.tier_of[0, 3]) == 0, "the refused record was applied"


def test_mutant_post_cells_without_its_plan_is_a_named_error():
    p = _old_peer(s_own_expert_moves_away())
    hk = P.V100CommitHooks(p)
    with pytest.raises(P.V100PeerError, match="post_cells without its pre_commit plan"):
        hk.post_cells(5, np.zeros((0, 5), np.int32), 0)


def test_mutant_the_old_path_without_touch_is_red():
    src = open(P.__file__).read()
    old = "        self._map_moved()   # R3b touch rule: the numpy tables moved behind the tier-map view's back\n"
    assert src.count(old) == 1
    import types as _t
    import sys as _s

    mod = _t.ModuleType("_mut_peer_r3b")
    mod.__file__ = P.__file__
    _s.modules[mod.__name__] = mod
    try:
        exec(compile(src.replace(old, ""), P.__file__, "exec"), mod.__dict__)
        p = _old_peer(s_own_expert_moves_away())
        p.__class__ = mod.V100Peer
        p.tier_map = mod.V100TierMapView(p.tier_of, p.slot_of, p.cpu_row)
        RM._post(p, P.KIND_COMMIT, 0, [(0, 10, CPU, -1, 3)])
        p._apply_control()
        with pytest.raises(AssertionError):
            assert p.tier_map.version == 1
    finally:
        _s.modules.pop(mod.__name__, None)
