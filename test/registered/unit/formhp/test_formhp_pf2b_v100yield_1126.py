# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-v100yield-1126 (246): the residents of a V100's lent tail YIELD for one PF2b episode and come home at its end -- no cascade job, no table change.

Z1D47 (23560943f2), the cut with an attention layer on each V100: "V100-ROOM job=1769 peer-out: 233 move(s)" of a tail of 1090 experts,
"SWAP-PEER seat=2 job=1769 prepare n=193 ... ms=534.4 ... gbps=1.00", "SWAP job=1769 dropped in staging_down for a FORMHP-KVELASTIC grow", "episode=1
refused: ... the V100 rooms were not lent within 4 forwards [... tier 4: out-launched job=1769 moved=233 tail=1090, tier 5: out-launched job=1770
moved=206 tail=941 ...]" -- every episode of that cut. Emptying a tail through the cascade takes ten jobs at 1 GB/s; an episode takes 20-40 s.

Pinned here: the card's side (the real ``ReleaseLend`` over the real ChunkLedger on the fake VMM driver of v100lend_fakes), the host's way home, and the
gate (a layer-bound swap is not idle before the residents are home)."""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import os
import sys
import types
from unittest import mock

import numpy as np
import pytest
import torch

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import flliper.srt.mem_cache.kv_vmm_backing as backing  # noqa: E402
from flliper.srt import formhp_peer_release as REL  # noqa: E402
from flliper.srt import formhp_peer_rows as PR  # noqa: E402
from flliper.srt import formhp_pf2b_lbswap as LB  # noqa: E402
from flliper.srt import formhp_pf2b_v100yield as VY  # noqa: E402
from flliper.srt.layers.moe import formhp_arena_1cat as ING  # noqa: E402
from flliper.srt.layers.moe import formhp_arena_vmm as VM  # noqa: E402

from v100lend_fakes import FakeDriver, _fake_torch  # noqa: E402

SLOT = 1638400
TIER = 4
CAP = 20


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(VY.ON_ENV, raising=False)
    VY.reset_for_tests()
    PR.HOST_YIELD_LOST.clear()
    del LB.RETURNING[:]
    yield
    VY.reset_for_tests()
    PR.HOST_YIELD_LOST.clear()
    del LB.RETURNING[:]


@pytest.fixture
def env():
    drv = FakeDriver()
    with mock.patch.multiple(backing, _driver=lambda: drv, torch=_fake_torch()):
        yield drv


class _Form:
    """The card's 1Cat form store: a record of every expert but the ones in ``missing``."""

    def __init__(self, missing=()):
        self.missing = set(missing)
        self.asked, self.released = [], []

    def has(self, layer, expert):
        return (int(layer), int(expert)) not in self.missing

    def get_many(self, keys):
        self.asked.append(list(keys))
        return [None if (int(l), int(e)) in self.missing else torch.tensor([int(l), int(e)]) for l, e in keys]

    def views(self, rec):
        return {"w13": rec}

    def release_now(self, layer, expert):
        self.released.append((int(layer), int(expert)))


def _world(env, residents, layers=2, form=None):
    """A release lender over ``layers`` layers of CAP slots; ``residents`` = {layer: {slot: (expert, state)}}. The ingest's three calls of the way
    (release_many / ingest_form / publish) work on its slot lists like the real ones (owner / state), without a device."""
    sizes = {"w13": 2 * CAP * SLOT, "w2": 2 * CAP * (SLOT // 2)}
    vf = VM.VmmFields(torch.device("cpu"), sizes, kv=backing, tensor_of=lambda f, o, nb, dt, sh: torch.zeros(sh, dtype=dt), log=lambda s: None, demand=True)
    vf.ledger.zero = None
    per = {"w13": SLOT, "w2": SLOT // 2}
    backend = PR.ReleaseBackend(vf.arena, {f: (vf.va(f), vf.offsets[f], vf.sizes[f]) for f in vf.sizes}, demand=True, events=vf.event)
    ing = object.__new__(ING.V100Ingest)
    ing.cap = {L: CAP for L in range(layers)}
    ing.owner = {L: np.full(CAP, -1, dtype=np.int32) for L in range(layers)}
    ing.state = {L: np.array([ING.FREE] * CAP, dtype=np.int8) for L in range(layers)}
    ing.E, ing.dev = 512, "cpu"
    for L, d in residents.items():
        for slot, (e, st) in d.items():
            ing.owner[L][slot], ing.state[L][slot] = e, st
    calls = {"release": [], "ingest": [], "publish": [], "fail_ingest": set()}

    def release_many(L, es, stream=None):
        for e in es:
            l = ing.local_of(L, e)
            assert l is not None
            ing.owner[L][l], ing.state[L][l] = -1, ING.FREE
        calls["release"].append((int(L), [int(e) for e in es]))

    def ingest_form(L, e, rec, slot, stream=None):
        if (int(L), int(e)) in calls["fail_ingest"]:
            raise ING.V100IngestError(f"layer {L}: local slot {slot} could not be backed (device OOM) -- not landed, the slot stays free")
        assert ing.state[L][slot] == ING.FREE, (L, slot, int(ing.state[L][slot]))
        assert [int(x) for x in rec["w13"]] == [int(L), int(e)]            # the record of THIS expert
        ing.owner[L][slot], ing.state[L][slot] = e, ING.LANDED
        calls["ingest"].append((int(L), int(e), int(slot)))
        return slot

    def publish(L, e, stream=None):
        l = ing.local_of(L, e)
        ing.state[L][l] = ING.LIVE
        calls["publish"].append((int(L), int(e)))
        return l

    ing.release_many, ing.ingest_form, ing.publish, ing.form_supported = release_many, ingest_form, publish, lambda: True
    ing.ingest_form_many = None                    # (251) this world lands one by one unless a test hands it a group call
    rows = {L: {f: (vf.va(f, L * CAP * per[f]), per[f], CAP) for f in per} for L in range(layers)}
    logs = []
    lend = PR.ReleaseLend(backend, {L: (0, PR.SimpleLayout(r)) for L, r in rows.items()}, TIER, ing, layers={L: (L * CAP, CAP) for L in range(layers)}, nsh=1,
                          per_sub_vmm=per, logf=logs.append)
    form = form if form is not None else _Form()
    lend.yielder = VY.TailYield(ing, lambda: form, None, log=logs.append)
    return types.SimpleNamespace(lend=lend, ing=ing, form=form, calls=calls, logs=logs)


def _cells(kept, yield_=True):
    return PR.rows_cells(TIER, kept, yield_=yield_)


def _job(op, k=1):
    return (int(op) & 3) | (k << 2)


def test_246_the_cells_carry_the_mark():
    assert set(PR.rows_cells(TIER, {0: 3, 1: 3}, yield_=True)[:, 1].tolist()) == {PR.YIELD_ROWS_MARK}
    assert set(PR.rows_cells(TIER, {0: 3}, layerbound=True)[:, 1].tolist()) == {PR.LB_ROWS_MARK}
    assert set(PR.rows_cells(TIER, {0: 3})[:, 1].tolist()) == {-1}                      # the cells of before, byte for byte
    assert PR.nack_code_name(PR.NACK_YIELD_HOME) == "YIELD_HOME" and not PR.is_boot_code(PR.NACK_YIELD_HOME)


def test_246_the_tail_s_residents_yield_at_the_lend_and_come_home_at_the_return(env):
    """The round trip: the residents above the rows kept leave (their slots LENT with the tail), nothing below moves; the RETURN puts every one of them
    into ITS slot again, published where it was published."""
    w = _world(env, {0: {2: (7, ING.LIVE), 12: (40, ING.LIVE), 15: (41, ING.LANDED)}, 1: {11: (90, ING.LIVE)}})
    before = {L: (w.ing.owner[L].copy(), w.ing.state[L].copy()) for L in (0, 1)}
    r = w.lend.apply(_cells({0: 10, 1: 10}), _job(PR.OP_LEND_ROOM))
    assert r.nack is None, r.nack
    assert w.calls["release"] == [(0, [40, 41]), (1, [90])]
    assert w.lend.away == {0: [(12, ING.LIVE, 40), (15, ING.LANDED, 41)], 1: [(11, ING.LIVE, 90)]} and w.lend.away_n() == 3 and set(w.lend.status()) == {"released_mib", "lent_layers", "lend_state"}
    assert (w.ing.state[0][10:] == ING.LENT).all() and (w.ing.state[1][10:] == ING.LENT).all()
    assert w.ing.owner[0][2] == 7 and w.ing.state[0][2] == ING.LIVE                    # below the rows kept: untouched
    assert any("YIELD: 3 resident(s) of 2 layer(s) gave their slots up" in m for m in w.logs)
    r = w.lend.apply(_cells({0: 10, 1: 10}), _job(PR.OP_RETURN, 2))
    assert r.nack is None, r.nack
    for L in (0, 1):
        assert (w.ing.owner[L] == before[L][0]).all() and (w.ing.state[L] == before[L][1]).all()        # the arena of before
    assert w.calls["ingest"] == [(0, 40, 12), (0, 41, 15), (1, 90, 11)] and w.calls["publish"] == [(0, 40), (1, 90)]     # the LANDED one stays landed
    assert w.lend.away == {} and w.lend.state == "idle" and w.lend.stats["yielded"] == 3 and w.lend.stats["homed"] == 3
    assert sorted(w.form.released) == [(0, 40), (0, 41), (1, 90)]                      # the ring's slots went back behind the copies
    assert any("YIELD HOME: 3 resident(s) of 2 layer(s) back in their slots" in m for m in w.logs)


def test_246_without_the_mark_or_without_a_yielder_a_resident_refuses_the_lend_as_before(env):
    w = _world(env, {0: {12: (40, ING.LIVE)}})
    r = w.lend.apply(_cells({0: 10}, yield_=False), _job(PR.OP_LEND_ROOM))
    assert r.nack is not None and "expert 40 lives in local slot 12" in r.nack and r.detail[1] == 40
    assert w.calls["release"] == [] and w.ing.state[0][12] == ING.LIVE and w.lend.away == {}
    w.lend.yielder = None
    r = w.lend.apply(_cells({0: 10}), _job(PR.OP_LEND_ROOM, 2))
    assert r.nack is not None and "expert 40 lives in local slot 12" in r.nack
    assert w.calls["release"] == [] and (w.ing.state[0][10:12] == ING.FREE).all()      # nothing lent, nothing left


def test_246_a_resident_without_a_form_copy_refuses_the_lend_and_nothing_changes(env):
    """No way home, no yield: the guard asks the form store BEFORE anything leaves."""
    w = _world(env, {0: {12: (40, ING.LIVE), 13: (41, ING.LIVE)}}, form=_Form(missing={(0, 41)}))
    r = w.lend.apply(_cells({0: 10}), _job(PR.OP_LEND_ROOM))
    assert r.nack is not None and "cannot yield" in r.nack and "no record of 1 of them" in r.nack and r.detail[1] == PR.NACK_SLOT_STATE
    assert w.calls["release"] == [] and w.lend.away == {} and w.lend.state == "idle"
    assert w.ing.state[0][12] == ING.LIVE and w.ing.state[0][13] == ING.LIVE and (w.ing.state[0][14:] == ING.FREE).all()


def test_246_a_way_home_that_fails_is_a_named_nack_and_the_next_return_brings_the_rest(env):
    """A slot that cannot be backed (the stage still holds the card's memory): the RETURN is refused BY NAME, who is not home stays in ``away``, the
    next RETURN asks again -- never an ack over missing experts."""
    w = _world(env, {0: {12: (40, ING.LIVE), 13: (41, ING.LIVE), 14: (42, ING.LIVE)}})
    assert w.lend.apply(_cells({0: 10}), _job(PR.OP_LEND_ROOM)).nack is None
    w.calls["fail_ingest"].add((0, 41))
    r = w.lend.apply(_cells({0: 10}), _job(PR.OP_RETURN, 2))
    assert r.nack is not None and "2 of 3 resident(s) of the returned tails are NOT home" in r.nack and "could not be backed" in r.nack
    assert r.detail[1] == PR.NACK_YIELD_HOME and r.detail[2] == 2 and r.detail[3] == 1
    assert w.lend.away == {0: [(13, ING.LIVE, 41), (14, ING.LIVE, 42)]} and w.ing.state[0][12] == ING.LIVE and w.lend.stats["home_nacks"] == 1
    w.calls["fail_ingest"].clear()
    r = w.lend.apply(_cells({0: 10}), _job(PR.OP_RETURN, 3))                            # nothing is lent any more: the record still brings them home
    assert r.nack is None, r.nack
    assert w.lend.away == {} and [int(w.ing.owner[0][s]) for s in (12, 13, 14)] == [40, 41, 42] and (w.ing.state[0][12:15] == ING.LIVE).all()
    assert w.lend.apply(_cells({0: 10}), _job(PR.OP_RETURN, 4)).nack is None            # and a RETURN with nothing to do is acked unchanged, as before


def test_246_a_yield_that_fails_half_way_brings_everyone_home_and_refuses(env):
    w = _world(env, {0: {12: (40, ING.LIVE)}, 1: {11: (90, ING.LIVE)}})
    real = w.ing.release_many

    def release_many(L, es, stream=None):
        if int(L) == 1:
            raise ING.V100IngestError("layer 1 expert 90: not held, nothing to release")
        real(L, es, stream)
    w.ing.release_many = release_many
    r = w.lend.apply(_cells({0: 10, 1: 10}), _job(PR.OP_LEND_ROOM))
    assert r.nack is not None and "could not yield" in r.nack and "every resident is home again" in r.nack and r.detail[1] == PR.NACK_SLOT_STATE
    assert w.lend.away == {} and w.ing.owner[0][12] == 40 and w.ing.state[0][12] == ING.LIVE and w.ing.state[1][11] == ING.LIVE
    assert not (w.ing.state[0] == ING.LENT).any() and not (w.ing.state[1] == ING.LENT).any() and w.lend.state == "idle"


def test_246_the_geometry_says_whether_the_card_yields():
    g = {"v": 2, "backend": "release", "granule": 2 << 20, "nsh": 4, "fields": {"w13": {"per_sub": 1024, "vmm": 1}}, "layers": [(0, 0, 8)], "expert_bytes": 4096, "demand": 1}
    geo, why = REL.parse_geometry(dict(g, **{"yield": 1}))
    assert why == "" and geo.yields is True
    geo, why = REL.parse_geometry(g)
    assert why == "" and geo.yields is False                                            # a card that does not say so: the cascade's way, as before


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the host
# ---------------------------------------------------------------------------------------------------------------------------------------------
class _Drv:
    def __init__(self, waiting=(4, 5)):
        self.waiting, self.away, self.steps = list(waiting), [], []

    def peer_room_yield_go(self):
        out, self.waiting = self.waiting, []
        self.away = self.away + list(out)
        return out

    def peer_room_yield_away(self):
        return list(self.away)

    def peer_room_yield_step(self, back, why=""):
        self.steps.append((bool(back), str(why)))
        return list(self.away)


def test_246_go_and_the_way_home_on_the_host(caplog):
    d = _Drv()
    with caplog.at_level("INFO"):
        assert VY.go(d, 7) == [4, 5] and sorted(VY.AWAY) == [4, 5] and VY.away(d) == [4, 5]
        assert VY.go(d, 7) == []                                                       # nobody waits any more: no second LEND
        assert VY.step_home(d, "episode 7") == [4, 5] and VY.AWAY                      # the RETURNs are on their way
        d.away = [5]
        assert VY.step_home(d, "episode 7") == [5] and VY.AWAY
        d.away = []
        assert VY.step_home(d, "episode 7") == [] and not VY.AWAY
    assert d.steps == [(True, "episode 7")] * 3 and VY.STATS["home"] == 1
    msgs = [r.getMessage() for r in caplog.records]
    assert any("tail residents of V100 tier(s) [4, 5] yield for the episode" in m for m in msgs)
    assert any("residents of V100 tier(s) [4, 5] are home" in m for m in msgs)
    assert VY.go(object(), 1) == [] and VY.step_home(object(), "x") == []              # a driver without the calls (tests, the 3-card form): nothing


def test_246_residents_a_card_lost_end_today_s_path_by_name():
    d = _Drv()
    VY.go(d, 3)
    PR.HOST_YIELD_LOST[3] = "ROWS LEND job 9 refused with YIELD_HOME"
    with pytest.raises(VY.YieldLost) as ei:
        VY.step_home(d, "a pass of today's path")
    assert "card 3" in str(ei.value) and "ended by name instead of a wrong answer" in str(ei.value) and d.steps == []


def _swap(d):
    sw = object.__new__(LB.LayerSwap)
    sw.ing, sw.episode, sw.state, sw.lent, sw.committed, sw.on_returned = {"driver": d}, 7, "active", False, {"lent": False}, None
    sw.ops, sw.clock = None, {"steps": 0}
    return sw


def test_246_the_swap_is_not_idle_before_the_residents_are_home():
    """The gates of RETURNING (ensure_back, DfRun.offer / .switch) hold a forward of today's path / a decode batch while a V100's residents are away."""
    d = _Drv()
    sw = _swap(d)
    sw._v100_yield_go()
    assert sw.v100_yielded is True and sorted(VY.AWAY) == [4, 5]
    sw._idle()
    assert sw in LB.RETURNING and sw.state == "unlend" and sw._unlent_done is True
    assert sw.step() is True and sw in LB.RETURNING                                     # stepped again at every event: still away
    d.away = []
    assert sw.step() is False and sw not in LB.RETURNING and sw.state == "idle" and sw.v100_yielded is False and not VY.AWAY


def test_246_a_swap_without_a_yield_ends_as_before():
    sw = _swap(_Drv(waiting=()))
    sw._v100_yield_go()
    assert getattr(sw, "v100_yielded", False) is False
    sw._idle()
    assert sw not in LB.RETURNING and sw.state == "idle"


def test_246_the_forward_ends_by_name_when_the_residents_do_not_come_home(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_LB_UNLEND_S", "0.05")
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_LB_V100_HOME_S", "0.05")      # (309) the residents' own bound
    d = _Drv()
    sw = _swap(d)
    sw._v100_yield_go()
    sw._idle()
    with pytest.raises(LB.LayerSwapRefused) as ei:
        LB.ensure_back("a pass of today's path")
    assert "residents of a V100's lent tail are not home" in str(ei.value) and "ended by name instead of a wrong answer" in str(ei.value)


def test_309_the_forward_waits_for_the_residents_beyond_the_3080s_round_trip_bound(monkeypatch, caplog):
    """Z1D80: the 3080s' layers were back, v100a's 1646 residents were home 20 s after the put-back -- in the second the ONE 20-s
    bound ended the scheduler ("LayerSwapRefused ... not home within 20.0 s"). The residents' way home is work with its own bound."""
    import logging
    import threading

    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_LB_UNLEND_S", "0.05")
    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_LB_V100_HOME_S", raising=False)
    assert LB.v100_home_wait_s() == 120.0
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_LB_V100_HOME_S", "0.01")
    assert LB.v100_home_wait_s() == 0.05, "never below the 3080s' bound"
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_LB_V100_HOME_S", "10")
    monkeypatch.setattr(LB, "V100_HOME_SAY_S", 0.1)
    d = _Drv()
    sw = _swap(d)
    sw._v100_yield_go()
    sw._idle()
    assert sw in LB.RETURNING and sw._unlent_done is True
    timer = threading.Timer(0.4, lambda: setattr(d, "away", []))          # the residents are home 0.4 s later: 8 x the 3080s' bound
    timer.start()
    try:
        with caplog.at_level(logging.WARNING):
            LB.ensure_back("a pass of today's path")                       # before (309): LayerSwapRefused after 0.05 s
    finally:
        timer.cancel()
    assert sw not in LB.RETURNING and sw.state == "idle"
    assert "waits" in caplog.text and "for the residents of a V100's lent tail" in caplog.text and int(LB.STATS.get("v100_home_waits", 0)) >= 1


def test_249_the_residents_form_copies_are_pre_read_when_they_leave(env, monkeypatch):
    """The way home copies from the form store's ring: the reads start in the background the moment the residents leave (FormStore.prefetch), not
    when the host already waits for the RETURN's ack."""
    monkeypatch.delenv(VY.PREFETCH_ENV, raising=False)
    form = _Form()
    form.pre = []
    form.prefetch = lambda keys, limit=None: (form.pre.append(list(keys)), len(keys))[1]
    w = _world(env, {0: {12: (40, ING.LIVE), 15: (41, ING.LANDED)}, 1: {11: (90, ING.LIVE)}}, form=form)
    assert w.lend.apply(_cells({0: 10, 1: 10}), _job(PR.OP_LEND_ROOM)).nack is None
    assert form.pre == [[(0, 40), (0, 41)], [(1, 90)]] and w.lend.yielder.prefetched == 3 and form.asked == []      # nothing read in the foreground
    assert w.lend.apply(_cells({0: 10, 1: 10}), _job(PR.OP_RETURN, 2)).nack is None
    assert any("pre-reads started this boot 3" in m for m in w.logs)
    form.prefetch = lambda keys, limit=None: (_ for _ in ()).throw(OSError("ring busy"))                           # an optimisation: a failure is named, the yield goes on
    w2 = _world(env, {0: {12: (40, ING.LIVE)}}, form=form)
    assert w2.lend.apply(_cells({0: 10}), _job(PR.OP_LEND_ROOM)).nack is None and w2.lend.away == {0: [(12, ING.LIVE, 40)]}
    assert any("were not pre-read" in m for m in w2.logs)
    monkeypatch.setenv(VY.PREFETCH_ENV, "0")
    form.pre, form.prefetch = [], (lambda keys, limit=None: form.pre.append(list(keys)) or len(keys))
    w3 = _world(env, {0: {12: (40, ING.LIVE)}}, form=form)
    assert w3.lend.apply(_cells({0: 10}), _job(PR.OP_LEND_ROOM)).nack is None and form.pre == []                    # the switch off: read at the way home, as before


# ---------------------------------------------------------------------------------------------------------------------------------------------
# formhp-pf2b-v100yield-many-1126 (251): the residents come home in groups whose slots are backed in ONE call
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _many_ingest(monkeypatch, cap=8):
    import contextlib

    ing = object.__new__(ING.V100Ingest)
    ing.cap, ing.E, ing.dev = {0: cap}, 512, "cpu"
    ing.owner = {0: np.full(cap, -1, dtype=np.int32)}
    ing.state = {0: np.array([ING.FREE] * cap, dtype=np.int8)}
    ing._fence, ing.stats = {}, {"ingest": 0, "ingest_ms": []}
    ing.X = types.SimpleNamespace(NSH=2)
    ing.FORM_FIELD_ORDER = ("a",)
    arena = {"a": torch.zeros(cap * 2, 3)}
    calls = {"claims": [], "released": [], "fail": False}

    def claim_slots(L, slots):
        if calls["fail"]:
            raise RuntimeError("device OOM")
        calls["claims"].append((int(L), [int(s) for s in slots]))
        return 0
    ing.x = types.SimpleNamespace(view=lambda L: arena, claim_slots=claim_slots,
                                  release_slots=lambda L, slots, fence=None: calls["released"].append((int(L), [int(s) for s in slots])))
    ing._sync_experts_list = lambda L: None
    monkeypatch.setattr(ING.torch.cuda, "stream", lambda st: contextlib.nullcontext())
    return ing, arena, calls


def test_251_a_group_of_form_copies_lands_behind_one_backing_call(monkeypatch):
    """Z1D48: "YIELD HOME: 1045 resident(s) ... in 2861.0 ms [records read 886 | rows written 1968 | ...]" -- 1.9 ms a resident in single
    claims (one account event and one log line each)."""
    ing, arena, calls = _many_ingest(monkeypatch)
    rec = lambda x: {"a": torch.full((2, 3), float(x))}                             # noqa: E731
    got = ing.ingest_form_many(0, [(40, 5, rec(40)), (41, 2, rec(41)), (42, 7, rec(42))], stream=object())
    assert got == [5, 2, 7] and calls["claims"] == [(0, [5, 2, 7])]                 # ONE backing call for the group
    assert [int(ing.owner[0][s]) for s in (5, 2, 7)] == [40, 41, 42] and (ing.state[0][[5, 2, 7]] == ING.LANDED).all()
    assert float(arena["a"][10, 0]) == 40.0 and float(arena["a"][4, 0]) == 41.0 and float(arena["a"][15, 2]) == 42.0     # each copy in ITS slot's sub-rows
    assert ing.stats["ingest"] == 3 and ing.stats["form_many"] == 1
    for bad, text in (([(43, 5, rec(43))], "is not free"), ([(40, 1, rec(40))], "already on"), ([(44, 1, rec(1)), (45, 1, rec(2))], "named twice"),
                      ([(46, 9, rec(1))], "out of range")):
        with pytest.raises(ING.V100IngestError) as ei:
            ing.ingest_form_many(0, bad, stream=object())
        assert text in str(ei.value)
    assert len(calls["claims"]) == 1                                                # every check ran BEFORE anything was backed
    ing.state[0][3] = ING.LENT
    with pytest.raises(ING.V100IngestError) as ei:
        ing.ingest_form_many(0, [(47, 3, rec(47))], stream=object())
    assert "is LENT" in str(ei.value)
    calls["fail"] = True
    with pytest.raises(ING.V100IngestError) as ei:
        ing.ingest_form_many(0, [(48, 0, rec(48)), (49, 1, rec(49))], stream=object())
    assert "2 local slot(s) could not be backed" in str(ei.value) and (ing.state[0][[0, 1]] == ING.FREE).all() and int(ing.owner[0][0]) == -1
    assert ing.ingest_form_many(0, [], stream=object()) == []


def test_251_the_way_home_uses_the_group_call_and_a_refused_group_stays_away(env, monkeypatch):
    monkeypatch.delenv(VY.MANY_ENV, raising=False)
    w = _world(env, {0: {12: (40, ING.LIVE), 13: (41, ING.LANDED), 14: (42, ING.LIVE)}})
    groups, fail = [], {"on": False}

    def many(L, items, stream=None):
        if fail["on"]:
            raise ING.V100IngestError(f"layer {L}: {len(items)} local slot(s) could not be backed (device OOM) -- not landed, the slots stay free")
        groups.append((int(L), [(int(e), int(s)) for e, s, _r in items]))
        for e, s, _r in items:
            w.ing.owner[L][s], w.ing.state[L][s] = e, ING.LANDED
    w.ing.ingest_form_many = many
    assert w.lend.apply(_cells({0: 10}), _job(PR.OP_LEND_ROOM)).nack is None
    fail["on"] = True
    r = w.lend.apply(_cells({0: 10}), _job(PR.OP_RETURN, 2))
    assert r.nack is not None and "3 of 3 resident(s) of the returned tails are NOT home" in r.nack and r.detail[1] == PR.NACK_YIELD_HOME
    assert w.lend.away == {0: [(12, ING.LIVE, 40), (13, ING.LANDED, 41), (14, ING.LIVE, 42)]} and w.calls["ingest"] == []     # none of the group landed
    fail["on"] = False
    assert w.lend.apply(_cells({0: 10}), _job(PR.OP_RETURN, 3)).nack is None
    assert groups == [(0, [(40, 12), (41, 13), (42, 14)])] and w.calls["ingest"] == [] and w.calls["publish"] == [(0, 40), (0, 42)]
    assert w.lend.away == {} and [int(w.ing.state[0][s]) for s in (12, 13, 14)] == [ING.LIVE, ING.LANDED, ING.LIVE]
    monkeypatch.setenv(VY.MANY_ENV, "0")                                             # the switch off: one by one, as (246)
    w2 = _world(env, {0: {12: (40, ING.LIVE)}})
    w2.ing.ingest_form_many = lambda *a, **k: (_ for _ in ()).throw(AssertionError("not called"))
    assert w2.lend.apply(_cells({0: 10}), _job(PR.OP_LEND_ROOM)).nack is None and w2.lend.apply(_cells({0: 10}), _job(PR.OP_RETURN, 2)).nack is None
    assert w2.calls["ingest"] == [(0, 40, 12)]


# ---------------------------------------------------------------------------------------------------------------------------------------------
# formhp-pf2b-v100home-early-1126 (252): the residents come home BESIDE the put-back, once the V100 stages proved their STOP
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _early_run(monkeypatch, ok=True, end_sent=True, yielded=True):
    from flliper.srt import formhp_pf2b_exec as EX

    calls, asked = [], []
    page = types.SimpleNamespace(quorum=lambda ranks, epi: (asked.append((tuple(ranks), int(epi))), types.SimpleNamespace(ok=bool(state["ok"])))[1])
    state = {"ok": ok}
    monkeypatch.setattr(EX.E2, "page", lambda: page)
    run = types.SimpleNamespace(swap=types.SimpleNamespace(v100_yielded=yielded), end2=True, end_sent=end_sent, episode=3, _writers_v100={4: "0000:11:00.0", 3: "0000:14:00.0"},
                                env=types.SimpleNamespace(cascade=types.SimpleNamespace(peer_room_yield_step=lambda back, why="": calls.append((back, why)) or [])),
                                _stage_ranks=lambda: [1, 2, 3, 4])
    return EX, run, calls, asked, state


def test_252_the_return_goes_out_beside_the_put_back_once_the_v100_stages_stopped(monkeypatch):
    """Z1D49 (ba4ea04dd3): END at :46, "END2 STOP card=v100a ... teardown 1267" :47, "SWITCH back ... back_ms=3529.0" until :50, and only then the
    RETURNs (2.9 s each, one behind the other): 11 s from the episode's end to the residents' return."""
    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_V100_HOME_EARLY", raising=False)
    EX, run, calls, asked, state = _early_run(monkeypatch, ok=False)
    EX.EpisodeRun._v100_home_early(run)
    assert calls == [] and asked == [((3, 4), 3)]                    # the V100 ranks' STOP is not proven: their stages may stand, nothing is sent
    state["ok"] = True
    EX.EpisodeRun._v100_home_early(run)
    assert calls == [(True, "pf2b episode 3 end (beside the put-back)")] and run._v100_stops_seen is True
    EX.EpisodeRun._v100_home_early(run)                              # the fill's next pump: the acks are read, the page is not asked again
    assert len(calls) == 2 and len(asked) == 2


def test_252_nothing_early_without_the_end_a_yield_or_the_switch(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_V100_HOME_EARLY", raising=False)
    EX, run, calls, asked, _ = _early_run(monkeypatch, end_sent=False)
    EX.EpisodeRun._v100_home_early(run)
    assert calls == [] and asked == []                               # the stage cards were not told: C3 / the swap's end send the RETURN, as (246)
    EX, run, calls, asked, _ = _early_run(monkeypatch, yielded=False)
    EX.EpisodeRun._v100_home_early(run)
    assert calls == [] and asked == []
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_V100_HOME_EARLY", "0")
    EX, run, calls, asked, _ = _early_run(monkeypatch)
    EX.EpisodeRun._v100_home_early(run)
    assert calls == [] and asked == []


def test_252_the_put_back_asks_its_side_step_behind_the_card_exchange_and_never_stops_for_it(caplog):
    import inspect

    src = inspect.getsource(LB.LayerSwap.back)
    assert src.index('self._xput("back"') < src.index("self._host_give_back()") < src.index("self._side()") < src.index('self._fill_ring(jobs, f"BACK({why})"')
    fill = inspect.getsource(LB.LayerSwap._fill_ring)
    assert "if side is not None and self.clk() - t_side >= SIDE_STEP_S:" in fill and fill.index("f.pump()") < fill.index("side()")
    assert 'side = self._side if str(what).startswith("BACK(") else None' in fill and "what: str, t_end: float) -> None:" in fill      # the stand-ins' signature stays
    n = []
    sw = types.SimpleNamespace(side_step=lambda: (n.append(1), (_ for _ in ()).throw(RuntimeError("boom")))[1], episode=3)
    with caplog.at_level("WARNING"):
        LB.LayerSwap._side(sw)
        LB.LayerSwap._side(sw)
    assert len(n) == 2 and sum("the put-back's side step raised RuntimeError: boom" in r.getMessage() for r in caplog.records) == 1      # named once, never raised
    LB.LayerSwap._side(types.SimpleNamespace(side_step=None))        # no executor: nothing


# ---------------------------------------------------------------------------------------------------------------------------------------------
# formhp-pf2b-v100home-overlap-1128 (313): the way home reads ahead and waits for the card once
# ---------------------------------------------------------------------------------------------------------------------------------------------
class _Form313:
    """A form store with the calls the overlapped way uses; ``log`` keeps their order."""

    def __init__(self, log, keep=()):
        self.log, self.keep = log, frozenset(keep)

    def get_many(self, keys):
        self.log.append(("get", list(keys)))
        return [torch.tensor([int(l), int(e)]) for l, e in keys]

    def views(self, rec):
        return {"w13": rec}

    def prefetch(self, keys, limit=None):
        self.log.append(("pre", list(keys), limit))
        return len(keys)

    def set_keep(self, keep):
        self.keep = frozenset(keep)
        self.log.append(("keep", sorted(self.keep)))

    def release_after(self, layer, expert, event):
        self.log.append(("after", (int(layer), int(expert)), event))

    def release_now(self, layer, expert):
        self.log.append(("now", (int(layer), int(expert))))


def _yielder313(monkeypatch, form, fail=()):
    log = form.log
    ing = types.SimpleNamespace(
        ingest_form_many=lambda L, items, stream=None: (_ for _ in ()).throw(ING.V100IngestError("device OOM")) if int(L) in fail
        else log.append(("ingest", int(L), [(int(e), int(s)) for e, s, _r in items])),
        publish=lambda L, e: log.append(("publish", (int(L), int(e)))))
    said = []
    y = VY.TailYield(ing, lambda: form, None, said.append)
    monkeypatch.setattr(y, "_sync", lambda: log.append(("sync",)))
    return y, said


AWAY313 = {0: [(10, ING.LIVE, 40), (11, ING.LANDED, 41), (12, ING.LIVE, 42), (13, ING.LANDED, 43), (14, ING.LANDED, 44)],
           1: [(10, ING.LANDED, 90), (11, ING.LIVE, 91), (12, ING.LANDED, 92)]}


def test_313_the_way_home_reads_ahead_keeps_what_is_to_come_and_waits_for_the_card_once(monkeypatch):
    """Z1D81: "YIELD HOME: 2860 resident(s) of 41 layer(s) back in their slots in 10432.4 ms [records read 3229 | rows written 5045 | waited
    for the card 2152 ms" -- read, write, wait, group by group; the host's decode stood for it."""
    monkeypatch.delenv(VY.OVERLAP_ENV, raising=False)
    monkeypatch.delenv(VY.MANY_ENV, raising=False)
    monkeypatch.setattr(VY, "BATCH", 2)
    log = []
    form = _Form313(log, keep=[(7, 7)])
    y, _said = _yielder313(monkeypatch, form)
    monkeypatch.setattr(y, "_event", lambda: "EV")                      # a card: an event behind the group's copies
    done, why = y.home(AWAY313)
    assert why == "" and done == {0: 5, 1: 3}
    groups = [[(0, 40), (0, 41)], [(0, 42), (0, 43)], [(0, 44)], [(1, 90), (1, 91)], [(1, 92)]]
    assert [x[1] for x in log if x[0] == "get"] == groups
    # the records of the next THREE groups are asked for in the background BEFORE a group is read and written
    pre = [x for x in log if x[0] == "pre"]
    assert [p[1] for p in pre] == [sum(groups[i + 1: i + 4], []) for i in range(4)] and all(p[2] == len(p[1]) for p in pre)
    assert log.index(pre[0]) < log.index(("get", groups[0])) < log.index(pre[1]) < log.index(("get", groups[1]))
    # what is still to come is kept in the ring (a read's victim is a record that is home already); the keep of before comes back at the end
    keeps = [x[1] for x in log if x[0] == "keep"]
    assert keeps[0] == sorted([(7, 7)] + sum(groups, [])) and keeps[1] == sorted([(7, 7)] + sum(groups[1:], [])) and keeps[-1] == [(7, 7)]
    assert form.keep == frozenset([(7, 7)])
    # a group's slots go back behind its copies' event; the card is waited for ONCE, behind everything
    assert [x[1] for x in log if x[0] == "after"] == sum(groups, []) and all(x[2] == "EV" for x in log if x[0] == "after")
    assert not [x for x in log if x[0] == "now"] and [i for i, x in enumerate(log) if x[0] == "sync"] == [len(log) - 2]
    assert log[-1][0] == "keep" and [x[1] for x in log if x[0] == "publish"] == [(0, 40), (0, 42), (1, 91)]
    sp = y.split
    assert sp["overlap"] == 1 and sp["ahead"] == sum(len(p[1]) for p in pre) and sp["waits"] == 1
    assert "(313) overlap=1" in y.split_line() and "1 wait(s) for the card" in y.split_line()


def test_313_with_the_switch_off_or_off_a_card_a_group_is_read_written_and_waited_for_as_before(monkeypatch):
    monkeypatch.setattr(VY, "BATCH", 2)
    monkeypatch.setenv(VY.OVERLAP_ENV, "0")
    log = []
    y, _said = _yielder313(monkeypatch, _Form313(log))
    done, why = y.home(AWAY313)
    assert why == "" and done == {0: 5, 1: 3}
    assert not [x for x in log if x[0] in ("pre", "keep", "after")]
    assert [x[0] for x in log].count("sync") == 5 + 1 and [x[1] for x in log if x[0] == "now"] == [(0, 40), (0, 41), (0, 42), (0, 43), (0, 44), (1, 90), (1, 91), (1, 92)]
    assert y.split["overlap"] == 0 and y.split["waits"] == 6
    # the switch on, but no event to hang the slots on (off a card): the reads run ahead, the slots go back behind a wait as before
    monkeypatch.delenv(VY.OVERLAP_ENV, raising=False)
    log2 = []
    y2, _s = _yielder313(monkeypatch, _Form313(log2))
    assert y2.home(AWAY313) == ({0: 5, 1: 3}, "")
    assert len([x for x in log2 if x[0] == "pre"]) == 4 and not [x for x in log2 if x[0] == "after"] and len([x for x in log2 if x[0] == "now"]) == 8


def test_313_a_read_ahead_that_fails_is_named_once_and_a_group_that_fails_stops_the_way(monkeypatch):
    monkeypatch.delenv(VY.OVERLAP_ENV, raising=False)
    monkeypatch.setattr(VY, "BATCH", 2)
    log = []
    form = _Form313(log, keep=[(7, 7)])
    form.prefetch = lambda keys, limit=None: (_ for _ in ()).throw(OSError("ring busy"))
    y, said = _yielder313(monkeypatch, form)
    monkeypatch.setattr(y, "_event", lambda: "EV")
    assert y.home(AWAY313) == ({0: 5, 1: 3}, "")
    assert len([m for m in said if "reads group by group from here" in m]) == 1 and len([x for x in log if x[0] == "get"]) == 5
    # a group that does not land: the way stops there, its records go back at once, the card is waited for, the keep of before is back
    log3 = []
    form3 = _Form313(log3, keep=[(7, 7)])
    y3, _s = _yielder313(monkeypatch, form3, fail={1})
    monkeypatch.setattr(y3, "_event", lambda: "EV")
    done, why = y3.home(AWAY313)
    assert done == {0: 5, 1: 0} and why.startswith("layer 1: V100IngestError")
    assert [x[1] for x in log3 if x[0] == "now"] == [(1, 90), (1, 91)] and len([x for x in log3 if x[0] == "after"]) == 5
    assert form3.keep == frozenset([(7, 7)]) and [x[0] for x in log3][-2:] == ["sync", "keep"]


# ---------------------------------------------------------------------------------------------------------------------------------------------
# formhp-pf2b-v100fixed-ahead-1128 (314): the LEND asks the episode's stage layers into the ring instead of the leaving residents
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_314_the_lend_pre_reads_the_episodes_stage_layers_once_and_not_the_residents(env, monkeypatch):
    """Z1D81, v100b: the residents' pre-reads took the form file's readers right when the ARM read its three layers' 1536 records through
    the same 775-slot ring ("stage: experts whole 2613"), and were pushed out again before the way home ("records read 3229" there all the same)."""
    monkeypatch.delenv(VY.PREFETCH_ENV, raising=False)
    monkeypatch.delenv(VY.OVERLAP_ENV, raising=False)
    form = _Form()
    form.pre = []
    form.prefetch = lambda keys, limit=None: (form.pre.append(list(keys)), len(keys))[1]
    w = _world(env, {0: {12: (40, ING.LIVE), 15: (41, ING.LANDED)}, 1: {11: (90, ING.LIVE)}}, form=form)
    stage_keys = [(24, 0), (24, 1), (25, 0)]
    w.lend.yielder.ahead_keys_fn = lambda: list(stage_keys)
    assert w.lend.apply(_cells({0: 10, 1: 10}), _job(PR.OP_LEND_ROOM)).nack is None
    assert form.pre == [stage_keys], "ONE call an episode (the tail's layers leave one by one), and none for the residents"
    assert w.lend.yielder.ahead_started == 3 and w.lend.yielder.prefetched == 0
    assert w.lend.apply(_cells({0: 10, 1: 10}), _job(PR.OP_RETURN, 2)).nack is None
    assert any("(314) stage-layer records asked at the LENDs this boot 3" in m for m in w.logs)
    assert form.pre == [stage_keys, [(1, 90)]], "the way home reads the NEXT group ahead ((313)): the residents are read there, not at the LEND"
    # the next episode asks again (its LEND comes more than AHEAD_AGAIN_S later)
    w.lend.yielder._ahead_at -= 2 * VY.AHEAD_AGAIN_S
    assert w.lend.apply(_cells({0: 10, 1: 10}), _job(PR.OP_LEND_ROOM, 3)).nack is None and form.pre == [stage_keys, [(1, 90)], stage_keys]
    assert w.lend.apply(_cells({0: 10, 1: 10}), _job(PR.OP_RETURN, 4)).nack is None


def test_314_a_card_without_episode_layers_or_with_the_overlap_off_pre_reads_its_residents_as_before(env, monkeypatch):
    monkeypatch.delenv(VY.PREFETCH_ENV, raising=False)
    for keys_fn, overlap in ((lambda: [], "1"), (lambda: 1 / 0, "1"), (lambda: [(24, 0)], "0")):
        monkeypatch.setenv(VY.OVERLAP_ENV, overlap)
        form = _Form()
        form.pre = []
        form.prefetch = lambda keys, limit=None, _f=form: (_f.pre.append(list(keys)), len(keys))[1]
        w = _world(env, {0: {12: (40, ING.LIVE)}}, form=form)
        w.lend.yielder.ahead_keys_fn = keys_fn
        assert w.lend.apply(_cells({0: 10}), _job(PR.OP_LEND_ROOM)).nack is None
        assert form.pre == [[(0, 40)]] and w.lend.yielder.prefetched == 1                 # (249), as before
        assert w.lend.apply(_cells({0: 10}), _job(PR.OP_RETURN, 2)).nack is None


def test_314_the_members_episode_layers_are_the_cut_without_the_kept_range(monkeypatch):
    from flliper.srt import formhp_pf2b_bootspec as BSP
    from flliper.srt import formhp_pf2b_compute_1cat as C1
    from flliper.srt import formhp_pf2b_v100fixed as VF

    monkeypatch.delenv(VF.ENV, raising=False)
    monkeypatch.delenv(VF.EPISODIC_ENV, raising=False)
    monkeypatch.setenv(BSP.FIXED_CUT_ENV, "v100b:24-28,v100a:36-40")       # the chain g25ur38
    monkeypatch.setenv(BSP.FIXED_KEEP_ENV, "v100b:26-27,v100a:36-39")
    BSP.reset_for_tests()
    monkeypatch.setitem(C1._BOOT, "spec", {"layers": [24, 28], "rank": 4})
    keys = C1.episodic_ahead_keys()
    assert len(keys) == 711 and keys[0] == (24, 0) and keys[511] == (24, 511) and keys[512] == (25, 0) and {l for l, _e in keys} == {24, 25}
    assert {l for l, _e in C1.episodic_ahead_keys(limit=2000)} == {24, 25, 27}, "layer 26 stands for good"
    monkeypatch.setitem(C1._BOOT, "spec", {"layers": [36, 40], "rank": 3})
    assert {l for l, _e in C1.episodic_ahead_keys()} == {39}
    monkeypatch.setitem(C1._BOOT, "spec", {"layers": [36, 39], "rank": 3})
    assert C1.episodic_ahead_keys() == []                                              # today's cut: every stage layer stands for good
    monkeypatch.setitem(C1._BOOT, "spec", None)
    assert C1.episodic_ahead_keys() == []
    monkeypatch.setitem(C1._BOOT, "spec", {"layers": [24, 28], "rank": 4})
    monkeypatch.setenv(VF.EPISODIC_ENV, "0")
    assert C1.episodic_ahead_keys() == []
    BSP.reset_for_tests()



def test_318_the_way_home_says_what_the_writing_spent_on_backing_copies_and_publishing(monkeypatch):
    """Z1D83 v100b: "YIELD HOME: 2997 resident(s) ... [records read 462 | rows written 5914 | waited for the card 19 ms" -- 7.9 GiB in
    5.9 s = 1.3 GiB/s on a 3.3 GiB/s link and the same rate on v100a's wider one. Which part of the writing it is, no line said."""
    monkeypatch.delenv(VY.OVERLAP_ENV, raising=False)
    monkeypatch.delenv(VY.MANY_ENV, raising=False)
    monkeypatch.setattr(VY, "BATCH", 2)
    log = []
    form = _Form313(log)
    y, _said = _yielder313(monkeypatch, form)
    stats = {"form_claim_ms": 100.0, "form_copy_ms": 10.0}             # the arena's running clocks: what was there before the way is not the way's
    y.ing.stats = stats
    land = y.ing.ingest_form_many

    def many(L, items, stream=None):
        stats["form_claim_ms"] += 30.0 * len(items)                    # the arena counts per group (formhp_arena_1cat.ingest_form_many)
        stats["form_copy_ms"] += 2.0 * len(items)
        return land(L, items, stream=stream)

    y.ing.ingest_form_many = many
    assert y.home(AWAY313) == ({0: 5, 1: 3}, "")
    sp = y.split
    assert sp["claim_ms"] == 240.0 and sp["copy_ms"] == 16.0 and sp["publish_ms"] >= 0.0
    assert "(backing the slots 240 + issuing the copies 16 + publishing " in y.split_line()
    # an ingester without clocks (the single landings, an older arena): zeros, the line stands
    y2, _s = _yielder313(monkeypatch, _Form313([]))
    assert y2.home(AWAY313) == ({0: 5, 1: 3}, "") and y2.split["claim_ms"] == 0.0 and y2.split["copy_ms"] == 0.0
    assert "(backing the slots 0 + issuing the copies 0 + publishing " in y2.split_line()


def test_318_the_arena_counts_backing_and_copies_of_a_group_apart():
    import inspect

    from flliper.srt.layers.moe import formhp_arena_1cat as A1

    owners = [c for c in vars(A1).values() if inspect.isclass(c) and "ingest_form_many" in vars(c)]
    assert len(owners) == 1
    src = inspect.getsource(owners[0].ingest_form_many)
    i = src.index('self.stats["form_claim_ms"]')
    assert src.index("many(L, slots)") < i < src.index("with torch.cuda.stream(st):") < src.index('self.stats["form_copy_ms"]')


class _St320:
    def __init__(self):
        self.syncs = 0

    def synchronize(self):
        self.syncs += 1


def test_320_the_way_home_copies_on_the_cards_own_landing_stream(monkeypatch):
    """Z1D83 / Z1D84: both V100 wrote their residents home at 1.3 GiB/s (7.9 GiB in 5.9 s, 4.7 GiB in 3.5 s) on links that carry 3.3 and
    6.5 GiB/s, nothing left to wait for behind the calls -- the lend thread's current stream is the legacy default stream ((158) found the
    same for the ARM: 0.82 / 1.08 GiB/s there against 3.2 / 6.7 on the arena's own stream)."""
    monkeypatch.delenv(VY.OVERLAP_ENV, raising=False)
    monkeypatch.delenv(VY.MANY_ENV, raising=False)
    monkeypatch.delenv(VY.HOME_STREAM_ENV, raising=False)
    monkeypatch.setattr(VY, "BATCH", 2)
    log, streams = [], []
    form = _Form313(log)
    said = []
    ing = types.SimpleNamespace(ingest_form_many=lambda L, items, stream=None: streams.append(stream), publish=lambda L, e: None)
    y = VY.TailYield(ing, lambda: form, None, said.append)
    st = _St320()
    y.stream_fn = lambda: st
    assert y.home(AWAY313) == ({0: 5, 1: 3}, "")
    assert streams == [st] * 5                                         # every group lands on the card's landing stream
    assert st.syncs >= 1                                               # ... and THAT stream is waited for before the caller acks
    assert y.split["own_stream"] == 1 and "(320) copies on the card's own landing stream=1" in y.split_line()
    # the switch: the calling thread's stream, as before (the ingest is called as before)
    monkeypatch.setenv(VY.HOME_STREAM_ENV, "0")
    streams.clear()
    n = st.syncs
    assert y.home(AWAY313) == ({0: 5, 1: 3}, "")
    assert streams == [None] * 5 and st.syncs == n and y.split["own_stream"] == 0


def test_320_a_seat_without_such_a_stream_or_a_stream_that_cannot_be_had_goes_as_before(monkeypatch):
    monkeypatch.delenv(VY.HOME_STREAM_ENV, raising=False)
    monkeypatch.setattr(VY, "BATCH", 2)
    streams, said = [], []
    ing = types.SimpleNamespace(ingest_form_many=lambda L, items, stream=None: streams.append(stream), publish=lambda L, e: None)
    y = VY.TailYield(ing, lambda: _Form313([]), None, said.append)
    assert y.home(AWAY313) == ({0: 5, 1: 3}, "") and streams == [None] * 5 and y.split["own_stream"] == 0      # no stream_fn (an older seat)
    y.stream_fn = lambda: None                                          # the arena io has none (a CPU build)
    streams.clear()
    assert y.home(AWAY313) == ({0: 5, 1: 3}, "") and streams == [None] * 5
    y.stream_fn = lambda: (_ for _ in ()).throw(RuntimeError("no io"))
    streams.clear()
    assert y.home(AWAY313) == ({0: 5, 1: 3}, "") and streams == [None] * 5
    assert len([m for m in said if "landing stream could not be had" in m]) == 1


def test_320_the_seat_hands_the_arena_ios_stream_to_the_yielder():
    import inspect

    from flliper.srt import formhp_construct as FC
    from flliper.srt.layers.moe import formhp_onecat_tier as OT

    assert "stream_fn" in inspect.signature(OT.build_onecat_lend).parameters and "stream_fn" in inspect.signature(OT._yield_attach).parameters
    assert "lend.yielder.stream_fn = stream_fn" in inspect.getsource(OT._yield_attach)
    src = open(FC.__file__).read()
    i = src.index("_OT.build_onecat_lend(")
    assert 'stream_fn=lambda _d=data: getattr(getattr(_d, "io", None), "stream", None)' in src[i: i + 900]


def test_321_the_way_home_names_the_driver_calls_of_the_newly_backed_granules(monkeypatch):
    """Z1D85, the boot's 96 residents coming home: "rows written 318 (backing the slots 288 + issuing the copies 15 + publishing 8)" --
    3 ms a resident in the backing, five driver calls a granule; which of them, no line said."""
    monkeypatch.delenv(VY.OVERLAP_ENV, raising=False)
    monkeypatch.delenv(VY.MANY_ENV, raising=False)
    monkeypatch.setattr(VY, "BATCH", 2)
    arena = types.SimpleNamespace(span_ms={"n": 10, "create": 5.0, "unsink": 1.0, "map": 2.0, "access": 3.0})
    led = types.SimpleNamespace(ms_commit=11.0, ms_zero=4.0)
    form = _Form313([])
    y, _said = _yielder313(monkeypatch, form)
    y.ing.x = types.SimpleNamespace(vmm=types.SimpleNamespace(arena=arena, ledger=led))
    land = y.ing.ingest_form_many

    def many(L, items, stream=None):
        n = len(items)
        arena.span_ms["n"] += n
        for k, v in (("create", 1.5), ("unsink", 0.25), ("map", 0.5), ("access", 0.125)):
            arena.span_ms[k] += v * n
        led.ms_commit += 2.5 * n
        led.ms_zero += 1.0 * n
        return land(L, items, stream=stream)

    y.ing.ingest_form_many = many
    assert y.home(AWAY313) == ({0: 5, 1: 3}, "")
    g = y.split["granules"]
    assert g["n"] == 8 and g["create"] == 12.0 and g["unsink"] == 2.0 and g["map"] == 4.0 and g["access"] == 1.0 and g["zero"] == 8.0
    assert "; 8 granule(s) newly backed: create 12 | unsink 2 | map 4 | access 1 | zero fill 8 ms; " in y.split_line()
    # (370) what the four driver calls leave of the ledger's commit clock (8 x 2.5 = 20 ms) is the arena's own list work; a library without
    # the probe's clock reads 0
    assert "ms; (370) the arena's own list work 1 ms, of 'create' 0 ms reading the card's free memory)" in y.split_line()
    arena.span_ms["probe"] = 0.0
    y.ing.ingest_form_many = lambda L, items, stream=None: (arena.span_ms.__setitem__("probe", arena.span_ms["probe"] + 0.75 * len(items)),
                                                             many(L, items, stream=stream))[1]
    assert y.home(AWAY313) == ({0: 5, 1: 3}, "")
    assert y.split["granules"]["probe"] == 6.0 and "of 'create' 6 ms reading the card's free memory)" in y.split_line()
    # a card whose library keeps no such clocks: the line of before
    y2, _s = _yielder313(monkeypatch, _Form313([]))
    assert y2.home(AWAY313) == ({0: 5, 1: 3}, "") and "granule(s) newly backed" not in y2.split_line()


def test_321_the_arena_and_the_ledger_time_a_granules_backing_call_by_call():
    import inspect

    from flliper.srt.layers.moe import formhp_arena_vmm as AV
    from flliper.srt.mem_cache import kv_vmm_backing as KV

    src = inspect.getsource(KV.KvVmmArena.commit_span)
    order = [src.index(x) for x in ("_mem_create_reclaiming(", "self._unsink(offset, pos, pos + step)", "drv.cuMemMap(addr", "drv.cuMemSetAccess(addr", '_sm["access"] +=')]
    assert order == sorted(order) and '_sm["create"]' in src and '_sm["unsink"]' in src and '_sm["map"]' in src
    led = inspect.getsource(AV.ChunkLedger._claim_u)
    assert led.index("self.arena.commit_span(") < led.index("self.zero(") < led.index("self.ms_zero")
