# SPDX-License-Identifier: Apache-2.0
"""formhp-einecode R3c (decision 12.11., Ein Code, line A): the V100 seat applies its control records through the 3080's ``PeerControl`` (default ON; ``FLLIPER_FORMHP_V100_PEERCONTROL=0`` = the
V100's own ``_apply_one`` / ``_ack`` / ``_settle``, the named fallback).

What is wired (formhp_v100_peer / formhp_v100_exchange / formhp_control):
  * ``V100ControlExchange``: the exchange surface PeerControl needs, READS through the CPU mapping of the seat's window (never the device tensor), the ANSWER through the seat's own staging
    (``_ack_put`` / ``_ack_flag`` / ``_ack_ring``);
  * ``V100ControlHooks`` (commit_hooks + record_hooks): ``pre_record`` = ROWS / STAGE / PREPARE / LAND handling as OUTCOMES (ack | nack | inflight), the orphan release of an older job in the old
    order (not for ROWS / STAGE), ``pre_commit`` with the map's guards BEFORE a byte lands (review A1) / ``post_cells``;
  * ``settle_hook`` (the V100's bookkeeping of a finished job, once, right before its answer), ``ack_note`` (record counter + log lines, review A2), ``ctl_jumped`` (stamp_skip), ``ring_after_ack``;
  * ``n_applied`` / ``_inflight`` of the seat live in the control when there is one (properties).

Pinned (CPU, plain pytest, never -n; no card):
  R1  the V100's EXISTING control tests (test_formhp_v100_room_1106: refusals, orphans, job-0 landed copy, reuse, one tier per expert) run through PeerControl (the same functions, a peer built
      with the control and a consistent control layout): the SAME assertions hold
  R2  DIFFERENTIAL, own path vs PeerControl, over ROWS (other tiers / no lend / refused by code / nothing to do / in flight + completion), STAGE (no service: ARM naming / not naming this rank,
      GO; a service answering None / a refusal / a deferred build that finishes ok and refused), cascade (other tiers, no swap lane, a cell outside the map, a refusal at the boundary), COMMIT: the
      same tables, arena, landed-copy book, swap counters, record counter, applied count and the same answer on the wire (digest / NACK detail)
  R3  review A1: a record the map's guards refuse (a TIER_CPU cell without its row) leaves NO row booked (``PeerSwapData.commit`` not reached) -- the refusal is raised before a byte lands
  R4  review A2: the COMMIT path counts ``stats['records']`` and writes the V100 NACK line with the fingerprint; the applied count / records are in the differential
  R5  stamps: a passed stamp inside a catch-up jump counts ``stamp_skip`` (never ``stamp_late``), without a jump ``stamp_late``
  R6  reads never touch the device tensor (the exchange has none); the answer lands in the host window with the fingerprint first and the flag last (ack staging, ring by kind)
  R7  the switch: ``FLLIPER_FORMHP_V100_PEERCONTROL=0`` builds no control (named line); the layout the handshake names must be the one PeerControl computes (named refusal)
MUTANTS (pytest.raises on the pin): a read through the device tensor; the settle bookkeeping after the answer; an outcome without ``n_applied``; ``pre_record`` that releases orphans for ROWS."""

from __future__ import annotations

import contextlib
import os
import queue
import struct
import sys
import threading
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=40, suite="base-a-test-cpu")

import test_formhp_v100_room_1106 as RM  # noqa: E402
from flliper.srt import formhp_pf2b_order as OR  # noqa: E402
from flliper.srt.layers.moe import formhp_control as ctl  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_exchange as VX  # noqa: E402
from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry  # noqa: E402

P = RM.P
T4, T5, CPU, HOST = RM.T4, RM.T5, RM.TIER_CPU, RM.TIER_HOST
LAYERS, EXPERTS = RM.L_, RM.E_


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    RM.vr.reset_for_tests()
    monkeypatch.setattr(torch.cuda, "stream", lambda s=None: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "set_device", lambda d=None: None)
    monkeypatch.setenv("FLLIPER_FORMHP_ACKFP_NOSYNC", "0")
    monkeypatch.delenv("FLLIPER_FORMHP_V100_PEERCONTROL", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_PEER_ACK_NOW", raising=False)
    yield


def _geo():
    base = dict(host_rank=0, peers=(1, 2, 3, 4), hidden_size=64, top_k=2, dtype_bytes=2, max_decode_rows=4, prefill_sub_chunk_rows=4, buffer_depth=2, layers_per_round=LAYERS, window_bytes=1)
    probe = FormhpExchangeGeometry(**base)
    base["window_bytes"] = max(probe.required_host_window_bytes, probe.required_peer_window_bytes)
    return ctl.geometry_with_control(FormhpExchangeGeometry(**base), 64)


GEO = _geo()
LAY = ctl.ControlLayout.of(GEO, 64)
SEAT = GEO.seat_of(3)
LAYOUT = {"inbox_flag": LAY.inbox_flag, "inbox_header": LAY.inbox_header, "inbox_cells": LAY.inbox_cells, "max_cells": 64, "ack_flag": LAY.ack_flag(SEAT), "ack_fp": LAY.ack_fp(SEAT)}


def _mk(new: bool, **kw):
    """The room test's V100 stand-in with a REAL control layout; ``new`` = the control built the way V100Peer.__init__ builds it."""
    p = RM._peer(**kw)
    p.g = GEO
    p.win = RM.Win(GEO.window_bytes)
    p.host = types.SimpleNamespace(t=torch.zeros(GEO.window_bytes, dtype=torch.uint8))
    p.ctl = dict(LAYOUT)
    p.tier_map = P.V100TierMapView(p.tier_of, p.slot_of, p.cpu_row)     # ONE memory with the peer's tables
    p.n_applied = 0
    p.control = None
    p._ctl_round = None
    p.board = None
    p._lend_q = queue.Queue()
    p._release_idle_for_done_job = lambda: None
    p.stage_svc = None
    p.lend = None
    p._ss = None
    if new:
        p._build_control()
        assert p.control is not None
    return p


def _post(p, kind, job, cells, fp=None, stamp=0):
    seq = (p.cb + p.n_applied + 1) % P.SEQ_MODULUS
    if fp is None:
        t, sl, r = p.tier_of.copy(), p.slot_of.copy(), p.cpu_row.copy()
        if kind == P.KIND_COMMIT:
            for l, e, tt, ss, rr in cells:
                t[l, e], sl[l, e], r[l, e] = tt, ss, rr
        fp = P.tier_map_digest_np(t, sl, r)
    L = LAYOUT
    struct.pack_into("<I", p.win.b, L["inbox_flag"], seq)
    struct.pack_into("<4I", p.win.b, L["inbox_header"], seq, len(cells), kind, job)
    p.win.b[L["inbox_header"] + 16:L["inbox_header"] + 24] = fp
    p.win.b[L["inbox_header"] + 24:L["inbox_header"] + 32] = ctl.write_stamp(stamp) if stamp else bytes(8)
    arr = np.asarray(cells, "<i4").reshape(-1, 5)
    p.win.b[L["inbox_cells"]:L["inbox_cells"] + arr.nbytes] = arr.tobytes()
    return seq


def _answer(p):
    flag = struct.unpack_from("<I", bytes(p.host.t[LAYOUT["ack_flag"]:LAYOUT["ack_flag"] + 4].numpy()))[0]
    word = bytes(p.host.t[LAYOUT["ack_fp"]:LAYOUT["ack_fp"] + 16].numpy())
    return flag, ("nack", word[8:16]) if word[:8] == P.NACK_FP else ("digest", word[:8])


def _drive(p, round_no=None):
    """One boundary: apply, let an in-flight job finish, the next boundary closes it. Waits for a waiter / swap / lend thread (bounded)."""
    p._apply_control(round_no)
    inf = p._inflight
    if inf is not None:
        assert inf[2].done.wait(30)
        deadline = threading.Event()
        for _ in range(200):                       # the answer may be sent from the waiter thread
            if _answer(p)[0] == inf[0]:
                break
            deadline.wait(0.01)
    p._apply_control(round_no)


def _snap(p):
    sw = p.stats["swap"]
    return dict(tier_of=p.tier_of.tolist(), slot_of=p.slot_of.tolist(), cpu_row=p.cpu_row.tolist(), loc=sorted(p.ing.loc.items()) if p.ing is not None else None,
                released=list(p.ing.released) if p.ing is not None else None, landed_by=sorted(p._landed_by.items()), synced=[list(x) for x in p.synced],
                swap={k: sw.get(k, 0) for k in ("committed_in", "released", "nacks", "orphans", "landed", "prepared", "reused")}, mirror_gaps=p.stats.get("mirror_gaps", 0),
                records=p.stats["records"], n_applied=p.n_applied, inflight=p._inflight is not None, stage={k: v for k, v in (p.stats.get("stage") or {}).items() if k != "ms"} or None, rows={k: v for k, v in (p.stats.get("rows") or {}).items() if k != "ms"} or None)   # (ms is a measurement)


# ---------------------------------------------------------------------------------------------------------------------------------------------- R1
ROOM_TESTS = ["test_a_land_without_a_free_slot_is_refused_at_the_boundary_and_the_peer_serves_on", "test_a_land_refused_on_the_swap_thread_releases_what_this_job_landed",
              "test_a_commit_without_land_and_without_slot_is_refused_whole", "test_landed_copies_of_a_dropped_job_are_released_at_the_next_cascade_record_not_at_a_kv_record",
              "test_a_kv_record_naming_an_open_jobs_landed_copy_keeps_it_and_the_commit_does_not_reingest", "test_a_kv_record_still_releases_this_tiers_own_expert",
              "test_a_land_of_a_copy_held_already_is_reused", "test_one_tier_per_expert_after_a_refusal_the_sum_stays_correct"]


@pytest.mark.parametrize("name", ROOM_TESTS)
def test_r1_the_v100_control_tests_hold_through_peercontrol(name, monkeypatch):
    """The room test's own functions, unchanged: only the peer they build is another (PeerControl behind V100ControlHooks) and its control layout is the real one."""
    for k, v in LAYOUT.items():
        monkeypatch.setitem(RM.CTL, k, v)
    orig = RM._peer

    def peer(**kw):
        p = orig(**kw)
        p.g = GEO
        p.win = RM.Win(GEO.window_bytes)
        p.host = types.SimpleNamespace(t=torch.zeros(GEO.window_bytes, dtype=torch.uint8))
        p.ctl = dict(LAYOUT)
        p.tier_map = P.V100TierMapView(p.tier_of, p.slot_of, p.cpu_row)
        p.n_applied = 0
        p.control = None
        p._ctl_round = None
        p.board = None
        p._lend_q = queue.Queue()
        p._release_idle_for_done_job = lambda: None
        p._build_control()
        assert p.control is not None
        return p

    monkeypatch.setattr(RM, "_peer", peer)
    getattr(RM, name)()


# ---------------------------------------------------------------------------------------------------------------------------------------------- R2
class _Lend:
    """A lend stand-in: ``plan`` answers per the scenario, ``execute`` returns a result."""

    def __init__(self, mode):
        self.mode, self.executed = mode, []

    def plan(self, cells, job):
        if self.mode == "refuse":
            return None, types.SimpleNamespace(nack="no spare tail", detail=(int(cells[0][0]), 7, 1, 2))
        if self.mode == "nothing":
            return None, types.SimpleNamespace(nack=None, detail=(0, 0, 0, 0))
        return {"layers": [int(cells[0][0])], "op": job & 3}, types.SimpleNamespace(nack=None)

    def execute(self, plan):
        self.executed.append(plan)
        return types.SimpleNamespace(nack=None, detail=(0, 0, 0, 0), released_mib=3.5)

    def abort(self, plan, why):
        return why


def _setup_rows(p, mode):
    if mode == "none":
        p.lend = None
        p.lend_geometry = None
    else:
        p.lend = _Lend(mode)
        p.lend_geometry = {"why": "ok"}
    p.request_quiet = lambda reason: contextlib.nullcontext()


def _setup_stage(p, mode):
    p.stage_svc = None if mode.startswith("nosvc") else object()
    sb = {}

    def peer_apply(cells, job):
        if mode == "svc_none":
            return None
        if mode == "svc_refuse":
            return "no region this episode"
        b = OR.StageBuild(job)
        sb["b"] = b
        threading.Timer(0.05, lambda: b.finish(None if mode == "svc_deferred_ok" else "build failed", (OR.OP_ARM, 1, 2, 3))).start()
        return b

    p._ss = types.SimpleNamespace(peer_apply=peer_apply)
    p._stage_done = lambda h, t: None


ROWS_CELLS = {"other": [(0, -1, T5, 8, 0)], "mine": [(0, -1, T4, 8, 0)]}


def _scn_rows(mode, cells):
    def run(p):
        _setup_rows(p, mode)
        job = 1 | (4 << 2)
        _post(p, P.KIND_ROWS, job, ROWS_CELLS[cells])
        _drive(p)
    return run


def _scn_stage(mode, op):
    def run(p):
        _setup_stage(p, mode)
        cells = [(0, 0, 0, 0, 0)] * 3
        if mode == "nosvc_names":
            cells = [(0, 0, 0, 0, 0), (0, 0, 0, 0, 0), (0, 0, 0, 0, 0)]
        _post(p, P.KIND_STAGE, OR.job_word(op, 1), cells)
        _drive(p)
    return run


def _scn_cascade(variant):
    def run(p):
        if variant == "other_tiers":
            _post(p, P.KIND_PREPARE, 7, [(0, 20, T5, 2, 0)])
        elif variant == "no_swap_lane":
            p.ing = None
            _post(p, P.KIND_LAND, 7, [(0, 20, T4, 2, 0)])
        elif variant == "outside_map":
            _post(p, P.KIND_LAND, 7, [(0, 900, T4, 2, 0)])
        elif variant == "refused_at_the_boundary":
            class Refusal(RuntimeError):
                swap_refusal = True
                detail = (0, 20, 3, 3)

            def land_async(cells, job):
                raise Refusal("no spare row at the slot the host named")

            p.data = types.SimpleNamespace(land_async=land_async, prepare_async=land_async, commit=lambda c, j: None)
            _post(p, P.KIND_LAND, 7, [(0, 20, T4, 2, 0)])
        _drive(p)
    return run


def _scn_commit(variant):
    def run(p):
        if variant == "own_expert_moves_away":
            _post(p, P.KIND_COMMIT, 0, [(0, 10, CPU, -1, 3), (1, 30, HOST, 2, -1)])
        elif variant == "refused":
            _post(p, P.KIND_COMMIT, 9, [(0, 20, T4, 2, -1), (0, 10, HOST, 5, -1)], fp=b"\x01" * 8)
        elif variant == "static_refuse":      # a seat started without a swap lane (ing None): an expert assigned to it that it does not hold is refused by name
            p.ing = None
            _post(p, P.KIND_COMMIT, 0, [(0, 20, T4, 2, -1)], fp=b"\x03" * 8)
        elif variant == "static_ok":          # ... and a record that names nothing of this tier applies as ever
            p.ing = None
            _post(p, P.KIND_COMMIT, 0, [(1, 30, HOST, 2, -1)])
        elif variant == "mirror_gap":
            p.pf_tiers = (T5,)
            _post(p, P.KIND_COMMIT, 0, [(0, 40, T5, 0, -1)])
        _drive(p)
    return run


SCENARIOS = {
    "rows_other_tiers": (_scn_rows("ok", "other"), {}),
    "rows_no_lend": (_scn_rows("none", "mine"), {}),
    "rows_refused": (_scn_rows("refuse", "mine"), {}),
    "rows_nothing": (_scn_rows("nothing", "mine"), {}),
    "rows_in_flight": (_scn_rows("ok", "mine"), {}),
    "stage_nosvc_not_naming": (_scn_stage("nosvc", OR.OP_ARM), {}),
    "stage_nosvc_go": (_scn_stage("nosvc", OR.OP_GO), {}),
    "stage_svc_none": (_scn_stage("svc_none", OR.OP_GO), {}),
    "stage_svc_refuse": (_scn_stage("svc_refuse", OR.OP_ARM), {}),
    "stage_deferred_ok": (_scn_stage("svc_deferred_ok", OR.OP_ARM), {}),
    "stage_deferred_refused": (_scn_stage("svc_deferred_nack", OR.OP_ARM), {}),
    "cascade_other_tiers": (_scn_cascade("other_tiers"), {}),
    "cascade_no_swap_lane": (_scn_cascade("no_swap_lane"), {}),
    "cascade_outside_map": (_scn_cascade("outside_map"), {}),
    "cascade_refused_at_the_boundary": (_scn_cascade("refused_at_the_boundary"), {"cap": 3}),
    "commit_own_expert_moves_away": (_scn_commit("own_expert_moves_away"), {}),
    "commit_refused": (_scn_commit("refused"), {"cap": 2}),
    "commit_mirror_gap": (_scn_commit("mirror_gap"), {"cap": 4}),
    "commit_static_refuse": (_scn_commit("static_refuse"), {}),
    "commit_static_ok": (_scn_commit("static_ok"), {}),
}


def _run(name, new):
    fn, kw = SCENARIOS[name]
    p = _mk(new, **kw)
    fn(p)
    return p, _answer(p)


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_r2_the_same_records_through_the_own_path_and_through_peercontrol_give_the_same_peer(name):
    po, ao = _run(name, False)
    pn, an = _run(name, True)
    assert ao == an, (name, ao, an)      # the same sequence flag and the same answer (digest / NACK detail) on the wire
    so, sn = _snap(po), _snap(pn)
    assert so == sn, {k: (so[k], sn[k]) for k in so if so[k] != sn[k]}


def test_r2b_the_scenarios_say_what_they_claim():
    po, ao = _run("rows_in_flight", False)
    assert ao[1][0] == "digest" and po.lend.executed and po.stats["rows"]["acks"] == 1
    po, ao = _run("rows_refused", False)
    assert ao[1][0] == "nack" and struct.unpack("<4H", ao[1][1])[:2] == (0, 7)
    po, ao = _run("stage_deferred_ok", False)
    assert ao[1][0] == "digest" and po.stats["stage"]["acks"] == 1
    po, ao = _run("stage_deferred_refused", False)
    assert ao[1][0] == "nack" and po.stats["stage"]["nacks"] == 1
    po, ao = _run("cascade_refused_at_the_boundary", False)
    assert ao[1][0] == "nack" and struct.unpack("<4H", ao[1][1]) == (0, 20, 3, 3)
    po, ao = _run("commit_own_expert_moves_away", False)
    assert po.ing.released == [(0, 10)] and po.stats["records"] == 1
    po, ao = _run("commit_static_refuse", False)
    assert ao[1][0] == "nack" and struct.unpack("<4H", ao[1][1])[:2] == (0, 20) and int(po.tier_of[0, 20]) == 0
    po, ao = _run("cascade_outside_map", False)
    assert ao[1][0] == "nack" and struct.unpack("<4H", ao[1][1]) == (0, 0, 0, 0)


# ---------------------------------------------------------------------------------------------------------------------------------------------- R3 / R4
def test_r3_a_record_the_maps_guards_refuse_books_no_row_before_the_guard_speaks():
    """A TIER_CPU cell without its CPU row is refused by ``check_cpu_rows`` -- in ``apply_cells`` AFTER ``pre_commit`` had landed the incoming expert (review A1). Now ``pre_commit`` asks the guard first:
    ``PeerSwapData.commit`` is not reached, no row is booked, nothing to roll back; the record is refused by name."""
    p = _mk(True, cap=4)
    called = []
    real = p.data.commit
    p.data.commit = lambda cells, job: (called.append(job), real(cells, job))[1]
    _post(p, P.KIND_COMMIT, 9, [(0, 20, T4, 2, -1), (0, 11, CPU, -1, -1)], fp=b"\x02" * 8)       # incoming expert 20 + a CPU cell without a row
    with pytest.raises(ctl.FormhpControlError, match="CPU|row"):
        p._apply_control()
    assert called == [] and p.ing.ingested == [] and p.ing.local_of(0, 20) is None, "no byte landed before the guard spoke"
    assert int(p.tier_of[0, 11]) == T4, "the map is unchanged"


def test_r3_mutant_a_guard_after_the_landing_is_red():
    """The R3b order (no guard in pre_commit): the incoming expert IS landed before ``apply_cells`` raises."""
    p = _mk(True, cap=4)
    hk = p.control.commit_hooks
    p.control.commit_hooks.pre_commit = lambda seq, cells, job: (setattr(hk, "_plan", None), (lambda plan: (setattr(hk, "_plan", plan), None)[1] if plan.refused is None else plan.refused)(p._commit_plan(int(seq), cells, int(job))))[1]
    called = []
    real = p.data.commit
    p.data.commit = lambda cells, job: (called.append(job), real(cells, job))[1]
    _post(p, P.KIND_COMMIT, 9, [(0, 20, T4, 2, -1), (0, 11, CPU, -1, -1)], fp=b"\x02" * 8)
    try:
        p._apply_control()
    except Exception:  # noqa: BLE001 -- the record is refused afterwards (by NACK or by the guard): the booking already happened
        pass
    with pytest.raises(AssertionError):
        assert called == [], "a row was booked before the guard"
