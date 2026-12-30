"""formhp-pf2b-poolask-1111: the boot-captured V100 stage puts its BOOT POOL into the episode's ask at the Hauptverteiler
(review R7, 11.11.; Ein-Code-Boot-Stage).

The handshake's ``pf2b_stage_info.stage_bytes`` carries beside ``graph_need_mib`` a ``pool_mib`` (everything stage-resident between episodes:
Pools, weight bulk, activations, metas, graph pool -- what the ARM's resume brings back) and ``rewire_pending_mib`` (the estimate of the
outstanding rewire allocations). With ``pool_mib`` > 0 the stage's ONE ask IS pool + pending: the planner's stage need, the table's weight share
and the graph pool ride INSIDE that figure (never added on top), the region share is added by ``_region_need`` as usual, and the Posten split
still shows the measured graph pool (pf2b_graph = min(graph_need_mib, ask), the rest pf2b_stufe). Without a pool report every number stays as today.

CPU only (box_pytest.sh). The fakes are the existing _book tests' (test_formhp_pf2b_exec_1109.py, reused by import like qsarunner_1109).
"""

from __future__ import annotations

import importlib.util
import os
import time
import types

import pytest

from flliper.srt import formhp_pf2b_book as B
from flliper.srt import formhp_pf2b_boot as BT
from flliper.srt import formhp_pf2b_exec as X
from flliper.srt import formhp_pf2b_order as OR
from flliper.srt import formhp_pf2b_regions as RG
from flliper.srt import formhp_pf2b_stages as S
from flliper.srt.layers.moe import formhp_control as FC
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("pf2b_exec_tests_for_poolask", os.path.join(_HERE, "test_formhp_pf2b_exec_1109.py"))
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)           # the executor tests' fakes (FakeHaus / FakeSwap / batch / make / MR): reused, not rebuilt

W_PLAN = S.QSA_W_MIB + 3 * S.GDN_W_MIB      # the planner's dense-weight share of a V100 holding layers [4, 8) (as in qsarunner_1109)
W_FAKE = 4.0                                 # the exec tests' fake weight table: 1 MiB per layer (4 layers)

STAGES = [("5090", 0, 4), ("v100a", 4, 8)]
PLAN_NEED = {"5090": 100.0, "v100a": 100.0 + W_PLAN}       # the planner's ask already carries the V100's dense-weight share


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    X.reset_for_tests()
    OR.reset_for_tests() if hasattr(OR, "reset_for_tests") else None
    B._HOST_EXTRA["mib"] = 0.0
    monkeypatch.setattr(FC, "tier_map_digest", lambda m, prefer_host=False: b"fp000000")
    monkeypatch.setattr(RG, "plan_regions", lambda ms, segs, ho, **kw: types.SimpleNamespace(routes=T._all_routes(segs), regions={}))
    monkeypatch.setattr(BT, "fits", lambda rp, specs: None)
    yield
    X.reset_for_tests()


def rep3(**stage_bytes):
    """The rank-3 seat's handshake reply with the given stage_bytes (rank 4 keeps the minimal stage answer of the existing fakes)."""
    return {"pf2b_stage": 1, "rank": 3, "pf2b_stage_info": {"stage_bytes": dict(stage_bytes)}}, {"pf2b_stage": 1, "rank": 4}


def booked(stage_bytes):
    """Run one episode's booking with a rank-3 reply that reports exactly these stage_bytes -> (the V100 card's ONE ask, the run)."""
    r3, r4 = rep3(**stage_bytes)
    haus = {c: T.FakeHaus() for c in range(5)}
    ex, ep, ctl, holder, finals, _h = T.make(STAGES, haus=haus, swap=T.FakeSwap(), v100_seats=2, replies=[r3, r4],
                                             v100_starter=lambda *a, **k: 1)
    ep.plan = T.plan_of(STAGES, need=dict(PLAN_NEED))
    for _ in range(4):                                    # the event machine books within the first few forwards (never past book without a swap)
        ex.on_forward(T.MR, T.batch([8]))
        if haus[3].asks:
            break
    return haus[3].asks[0], ex.run


def test_pool_report_replaces_the_ask_and_splits_into_graph_and_stufe(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_KV_IN_AT_END", "0")     # (197) this scenario pins the pool figure alone: no KV_IN share at the episode's end
    """a) pool 900 + pending 40 + graph 300: the ask is EXACTLY pool + pending = 940 -- the planner's weights and the graph pool are NOT added on top
    (they are inside the pool figure) -- and the Posten still show the measured graph: pf2b_graph 300, pf2b_stufe 640."""
    ask, run = booked({"graph_need_mib": 300.0, "pool_mib": 900.0, "rewire_pending_mib": 40.0})
    assert abs(ask.need_mib - 940.0) < 1e-6, ask.need_mib
    d = dict(ask.posten)
    assert abs(d["pf2b_graph"] - 300.0) < 1e-6 and abs(d["pf2b_stufe"] - 640.0) < 1e-6
    assert abs(sum(d.values()) - ask.need_mib) < 0.01     # the Posten add up to the ONE ask
    assert run._graph_src == {3: "pool"} and run.phase != "ended"


def test_without_a_pool_report_the_ask_stays_on_the_planner_path():
    """b) regression: same constellation WITHOUT pool_mib -- today's arithmetic: planner need - planner weight share + table share + graph
    (100 + W_PLAN - W_PLAN + 4 + 300 = 404), Posten as before (graph measured)."""
    ask, run = booked({"graph_need_mib": 300.0})
    assert abs(ask.need_mib - (100.0 + W_FAKE + 300.0)) < 1e-6, ask.need_mib
    d = dict(ask.posten)
    assert abs(d["pf2b_graph"] - 300.0) < 1e-6 and abs(d["pf2b_stufe"] - (100.0 + W_FAKE)) < 1e-6
    assert run._graph_src == {3: "measured"}


def test_pool_without_graph_need_does_not_refuse_and_books_the_pool(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_KV_IN_AT_END", "0")     # (197) as above
    """c) pool 900 + pending 40, NO graph_need_mib: no "graph not measured" refusal (pool_mib suffices for a boot-captured stage),
    ask = pool + pending, the graph Posten is 0 and the stufe carries the rest."""
    ask, run = booked({"pool_mib": 900.0, "rewire_pending_mib": 40.0})
    assert run.phase != "ended" and "graph not measured" not in run.reason
    assert abs(ask.need_mib - 940.0) < 1e-6, ask.need_mib
    assert dict(ask.posten).get("pf2b_graph", 0.0) == 0.0 and abs(dict(ask.posten)["pf2b_stufe"] - 940.0) < 1e-6
    assert run.posten[3]["pf2b_graph"] == 0.0 and run._graph_src == {3: "pool"}


def test_unreadable_or_absent_pool_mib_behaves_like_no_report():
    """d) pool_mib "abc" / None: like NO pool report at all -- the planner-path ask of b) stands, the graph stays "measured"."""
    for pool in ("abc", None):
        ask, run = booked({"graph_need_mib": 300.0, "pool_mib": pool, "rewire_pending_mib": 40.0})
        assert abs(ask.need_mib - (100.0 + W_FAKE + 300.0)) < 1e-6, (pool, ask.need_mib)
        assert run._graph_src == {3: "measured"}


def _stages_me(prefix0=2000):
    return types.SimpleNamespace(plan=types.SimpleNamespace(stages=[S.Stage("5090", 0, 4, 1), S.Stage("v100a", 4, 8, 3)]), ep=types.SimpleNamespace(prefix0=prefix0))


def test_the_kv_in_share_uses_the_cards_own_formula_with_the_gdn_share_and_the_largest_request_prefix():
    """Review A1 (12.11.): the ask's KV_IN share = ``kv_in_bytes_of`` (the shared kv_payload_spec over the stage's QSA AND GDN layers, gdn_wb) -- the SAME function the
    card's ``V100Stage.kv_in_bytes`` calls -- at max(ep.prefix0, the batch's request prefixes) (the card's kv_in_prefix)."""
    from flliper.srt import formhp_pf2b_compute_1cat as C1

    me = _stages_me(2000)
    fam = X._qsa_layers(8)
    attn = [l for l in range(4, 8) if fam[l]]
    gdn = [l for l in range(4, 8) if not fam[l]]
    assert gdn, "the stage must hold GDN layers for this pin to mean anything"
    got = X.EpisodeRun._v100_kv_in_mib(me, 3)
    assert abs(got - C1.kv_in_bytes_of(attn, gdn, 2000) / float(1 << 20)) < 1e-9
    assert got > C1.kv_in_bytes_of(attn, [], 2000) / float(1 << 20) + 1.0              # the GDN state share is IN (about 3 MiB per GDN layer and request)
    # the card's own method gives the same number from the same function
    card = types.SimpleNamespace(attn_layers=attn, gdn_layers=gdn, spec=types.SimpleNamespace(kv_in_prefix=2000, state_in_link={"x": 1}, g=C1.G))
    assert abs(C1.V100Stage.kv_in_bytes(card) / float(1 << 20) - got) < 1e-9
    # a request whose own prefix is larger than the episode's initial one sizes it
    batch = types.SimpleNamespace(forward_mode=types.SimpleNamespace(is_extend=lambda: True), extend_seq_lens_cpu=[8], extend_prefix_lens_cpu=[5000],
                                  req_pool_indices=__import__("torch").tensor([1]), batch_size=1)
    big = X.EpisodeRun._v100_kv_in_mib(me, 3, batch)
    assert abs(big - C1.kv_in_bytes_of(attn, gdn, 5000) / float(1 << 20)) < 1e-9 and big > got
    assert X.EpisodeRun._v100_kv_in_mib(_stages_me(0), 3) == 0.0                       # no cached prefix: no buffer


def test_the_ask_of_a_pooled_stage_adds_that_share_on_top_of_pool_and_pending(monkeypatch):
    monkeypatch.setattr(X.EpisodeRun, "_v100_kv_in_mib", lambda self, rank, fb=None: 6.408 if rank == 3 else 0.0)
    ask, run = booked({"graph_need_mib": 300.0, "pool_mib": 900.0, "rewire_pending_mib": 40.0})
    assert abs(ask.need_mib - (940.0 + 6.408)) < 1e-6, ask.need_mib
    assert abs(sum(dict(ask.posten).values()) - ask.need_mib) < 0.01


def test_a_share_that_cannot_be_priced_is_a_named_refusal_never_zero(monkeypatch):
    def boom(self, rank, fb=None):
        raise RuntimeError("no payload spec")

    monkeypatch.setattr(X.EpisodeRun, "_v100_kv_in_mib", boom)
    r3, r4 = rep3(graph_need_mib=300.0, pool_mib=900.0, rewire_pending_mib=40.0)
    haus = {c: T.FakeHaus() for c in range(5)}
    ex, ep, ctl, holder, finals, _h = T.make(STAGES, haus=haus, swap=T.FakeSwap(), v100_seats=2, replies=[r3, r4], v100_starter=lambda *a, **k: 1)
    ep.plan = T.plan_of(STAGES, need=dict(PLAN_NEED))
    for _ in range(4):
        ex.on_forward(T.MR, T.batch([8]))
        if ex.run is not None and ex.run.phase == "ended":
            break
    assert not haus[3].asks and ex.run.phase == "ended" and "kv_in not priced" in ex.run.reason and "no payload spec" in ex.run.reason, ex.run.reason


def test_the_kv_in_share_is_booked_at_the_episodes_end_so_a_request_that_ran_on_during_the_prep_is_no_overrun(monkeypatch):
    """(197) Z1C96, the first five-card episode that reached READY: "END reason=break: KV_IN overrun: new request ... arrives with
    prefix 4288 above the booked 0" -- today's path had computed 4288 tokens of the SAME request while the episode was prepared. The share is
    priced at the episode's end (the largest prefix + the episode's rest): no request of the episode can arrive beyond it; a request with a
    still larger prefix stays the named overrun."""
    from flliper.srt import formhp_pf2b_compute_1cat as C1
    from flliper.srt.formhp_pf2b_passes import PassReq

    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_KV_IN_AT_END", raising=False)
    me = types.SimpleNamespace(plan=types.SimpleNamespace(stages=[S.Stage("5090", 0, 4, 1), S.Stage("v100a", 4, 7, 0)]),
                               ep=types.SimpleNamespace(prefix0=0, rest_rows=72064), passes=None)
    assert X.EpisodeRun._kv_in_prefix(me) == 72064
    got = X.EpisodeRun._v100_kv_in_mib(me, 3)
    assert got > 0.0, "booked at prefix 0 it was 0 B although the request brings the GDN layers' state"
    assert abs(got - C1.kv_in_bytes_of([], [4, 5, 6], 72064) / float(1 << 20)) < 1e-9
    assert abs(got - C1.kv_in_bytes_of([], [4, 5, 6], 1) / float(1 << 20)) < 1e-9, "a GDN layer's share is the same at every prefix > 0"
    me.kv_in_pre_booked = X.EpisodeRun._kv_in_prefix(me)
    assert X.EpisodeRun._kv_in_overrun(me, [PassReq("e15a", 16384, 4288)]) is None, "the request that ran on during the prep"
    why = X.EpisodeRun._kv_in_overrun(me, [PassReq("other", 16384, 90000)])
    assert why and "prefix 90000 above the booked 72064" in why
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_KV_IN_AT_END", "0")
    assert X.EpisodeRun._kv_in_prefix(me) == 0


def test_the_region_parts_are_said_once_per_layout(caplog):
    """(199) one line names what an episode's region is made of per owner and part; said again only when it changes."""
    import logging

    spec = lambda sizes: types.SimpleNamespace(sizes=tuple(sizes))  # noqa: E731
    rp = types.SimpleNamespace(owners=(0, 1, 3), regions={"req": spec([0, 64 << 20, 0, 32 << 20]), "hand": spec([8 << 20, 200 << 20, 0, 100 << 20])})
    me = types.SimpleNamespace(region_plan=rp, episode=4, plan=types.SimpleNamespace(width=2048), n_req=1, max_ctx=206478)
    X._EX.pop("region_parts_said", None)
    with caplog.at_level(logging.INFO):
        X.EpisodeRun._say_region_parts(me)
        X.EpisodeRun._say_region_parts(me)
    assert caplog.text.count("REGION PARTS MiB") == 1
    assert "3080a: req 64.0, hand 200.0 = 264.0" in caplog.text and "v100a: req 32.0, hand 100.0 = 132.0" in caplog.text and "5090: hand 8.0 = 8.0" in caplog.text
    rp.regions["hand"] = spec([8 << 20, 280 << 20, 0, 100 << 20])
    with caplog.at_level(logging.INFO):
        X.EpisodeRun._say_region_parts(me)
    assert caplog.text.count("REGION PARTS MiB") == 2 and "hand 280.0" in caplog.text
    X._EX.pop("region_parts_said", None)


def test_the_wait_for_an_episodes_close_tells_the_partner_cards_idle_and_busy_again(monkeypatch):
    """(204) Z1D06: 'LEASE card=v100a episode=3 ... release_ms=15231.4', 'END2 WAIT card=5090 ... missing=[3, 4] after_s=10' -- the V100's
    cuMemFree stood behind its armed idle spin while the scheduler thread waited for the close. IDLE before the wait, BUSY ALWAYS after it."""
    from flliper.srt import formhp_peerwake as PW

    rung = []
    monkeypatch.setattr(PW, "ring_idle", lambda: rung.append("idle"))
    monkeypatch.setattr(PW, "ring_busy", lambda: rung.append("busy"))
    monkeypatch.delenv(X.CLOSE_IDLE_ENV, raising=False)
    df = types.SimpleNamespace(resident=False, reload=lambda: setattr(df, "resident", True))
    run = types.SimpleNamespace(env=types.SimpleNamespace(dense_free=df), close_kept=False)

    def tick():
        rung.append("tick")
        df.resident = True                      # the close reached C3: the weights are back
        return 0

    ex = types.SimpleNamespace(run=None, closing=[run], tick=tick)
    monkeypatch.setattr(X, "_wait_until", lambda pred, deadline: pred())
    try:
        X.HostPassExecutor._dense_guard(ex)
    except AttributeError:
        pass                                    # (what follows the wait reads more of a real run than this stand-in has)
    assert rung[:3] == ["idle", "tick", "busy"], rung
    # a wait that raises still rings BUSY
    rung.clear()
    df.resident = False
    monkeypatch.setattr(X, "_wait_until", lambda pred, deadline: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError):
        X.HostPassExecutor._dense_guard(ex)
    assert rung == ["idle", "busy"]
    # switched off: nothing is rung
    rung.clear()
    monkeypatch.setenv(X.CLOSE_IDLE_ENV, "0")
    assert X._close_idle_begin() is False and rung == []
    X._close_idle_end(False)
    assert rung == []
    # nothing to wait for (the weights are resident): no ring at all
    monkeypatch.delenv(X.CLOSE_IDLE_ENV)
    df.resident = True
    X.HostPassExecutor._dense_guard(ex)
    assert rung == []


def test_the_stage_device_clock_sums_what_the_stream_did_per_block(monkeypatch):
    """(205) Z1D06: 483 ms a block on a 3080 stage against 223 ms of its timed forward, and no line said where the rest went (the take is
    queued: its wait reads as compute). Four stream events a block -> input wait / compute / puts / idle until the next block."""
    from flliper.srt import formhp_pf2b_stagesvc as SV

    class Ev:
        """A stand-in timing event: its 'time' is the number it was made with."""

        def __init__(self, t, done=True):
            self.t, self.done = float(t), done

        def query(self):
            return self.done

        def elapsed_time(self, other):
            return other.t - self.t

    st = types.SimpleNamespace(_dc=[], _dc_py={"hand": 20.0, "kv": 6.0, "aux": 4.0}, dev=types.SimpleNamespace(type="cpu"))
    assert SV._RealStage._dc_mark(st) is None                       # a CPU device: no marks
    assert SV._RealStage.devclock_line(st, "3080a", 3) is None      # nothing measured: no line
    # two whole blocks: 100 in, 220 compute, 30 puts; 50 idle between them; a third whose last mark is not complete
    st._dc = [[1, Ev(0), Ev(100), Ev(320), Ev(350)], [1, Ev(400), Ev(500), Ev(720), Ev(750)],
              [1, Ev(800), Ev(900), Ev(1120), Ev(1150, done=False)], [1, Ev(1200)]]
    ln = SV._RealStage.devclock_line(st, "3080a", 3)
    assert "DEVCLOCK card=3080a episode=3 blocks=2 of 4" in ln
    assert "waited for its input 100.0 | computed 220.0 | its puts 30.0 | idle until the next block 50.0 = 400.0" in ln
    assert "hand 10.0 | kv 3.0 | aux 2.0" in ln
    # a group of 8 blocks is one row: the figures are per BLOCK
    st._dc = [[8, Ev(0), Ev(800), Ev(2560), Ev(2800)]]
    ln = SV._RealStage.devclock_line(st, "3080b", 4)
    assert "blocks=8 of 8" in ln and "waited for its input 100.0 | computed 220.0 | its puts 30.0" in ln
    # the switch
    monkeypatch.setenv(SV.DEVCLOCK_ENV, "0")
    assert SV._devclock_on() is False
    monkeypatch.delenv(SV.DEVCLOCK_ENV)
    assert SV._devclock_on() is True
    # the thread's time inside a put: a stand-in stage without the clock takes nothing
    SV._dc_py_add(types.SimpleNamespace(), "hand", 0.0)
    py = types.SimpleNamespace(_dc_py={"hand": 0.0})
    SV._dc_py_add(py, "hand", time.perf_counter() - 0.01)
    assert py._dc_py["hand"] >= 9.0


def test_the_arm_waits_for_the_late_seats_answer_before_the_weights_go_out():
    """(208) Z1D08 / Z1C96, recurring: after a refused episode v100b's weight landing failed in EVERY episode -- 'BULK landing FAILED rank=4
    ... 313084 tile(s) never matched / wait status 1'. The control's verify never waits for its late seats (the V100s); the host queued the
    weights while v100b still armed, and the ARM's open_windows zeroed the lane behind them. The ARM counts as answered only with the late
    seats' ack words in; a refusal among them is taken like any other."""
    from flliper.srt import formhp_pf2b_order as OR
    from flliper.srt.layers.moe import formhp_control as C

    flags = {0: 7, 1: 7, 2: 6, 3: 6}                     # seats 2, 3 = the V100s: still at the record before the ARM (7)
    fps = {2: b"okokokok", 3: b"okokokok"}
    noted = []
    ctl = types.SimpleNamespace(
        lazy_seats=frozenset({2, 3}), counter_base=0, nacks=[], _late={},
        layout=types.SimpleNamespace(n_peers=4, ack_flag=lambda s: s, ack_fp=lambda s: s),
        ex=types.SimpleNamespace(_read_u32=lambda off: flags[off]),
        _ack_fp_bytes=lambda off: fps[off])
    ctl._note_nack = lambda n, kind, job, seat: (noted.append((n, kind, job, seat)),
                                                 ctl.nacks.append({"seq": n, "job": job, "kind": kind, "seat": seat, "peer": seat + 1}))
    ctl._check_late = lambda: None
    ctl.lazy_answered = lambda n, job=0: C.HostControl.lazy_answered(ctl, n, job)
    ctl.take_nacks = lambda job=None: C.HostControl.take_nacks(ctl, job)
    assert OR.host_lazy_state(ctl, 17, 7) == "pending", "no V100 answered the ARM yet"
    flags[2] = 7
    assert OR.host_lazy_state(ctl, 17, 7) == "pending", "one of two is not all"
    flags[3] = 7
    assert OR.host_lazy_state(ctl, 17, 7) == "acked" and noted == []
    # a refusal that is the seat's latest answer is booked and taken (no late entry had it)
    fps[3] = C.NACK_FP
    nk = []
    assert OR.host_lazy_state(ctl, 17, 7, nk) == "nacked"
    assert noted == [(7, C.KIND_STAGE, 17, 3)] and nk and nk[0]["seat"] == 3 and ctl.nacks == []
    # a seat that answered a LATER record already has answered this one (its word moved on): not asked for its old fingerprint
    flags[3] = 8
    assert OR.host_lazy_state(ctl, 17, 7) == "acked"
    # a control without late seats, a stand-in without the method, an unknown record number: nothing to wait for
    ctl.lazy_seats = frozenset()
    flags[2] = 1
    assert OR.host_lazy_state(ctl, 17, 7) == "acked"
    assert OR.host_lazy_state(types.SimpleNamespace(), 17, 7) == "acked"
    ctl.lazy_seats = frozenset({2})
    assert OR.host_lazy_state(ctl, 17, 0) == "acked"
    assert X.arm_answer_s() == 60.0


def test_the_framed_links_say_their_tiles_rereads_and_the_receive_kernels_time():
    """(210) Z1D14: with five cards a 3080 stage 'waited for its input 241.8' ms a block whether the sender framed directly or locally --
    the send is not it. One line a framed link at the stage's end: tiles / trailer_bad / reread, and the receive kernel's stream time."""
    from flliper.srt import formhp_pf2b_stagesvc as SV

    class Ev:
        def __init__(self, t, done=True):
            self.t, self.done = float(t), done

        def query(self):
            return self.done

        def elapsed_time(self, other):
            return other.t - self.t

    class St:
        link = "hand1 4->1"

        def __init__(self, c, marks=None):
            self.c, self.n = dict(c), 0
            if marks is not None:
                self.marks = marks

        def check(self):
            self.n += 1
            return 0

    rcv = types.SimpleNamespace(frame_stats=St({"handoffs": 53, "fences": 0, "tiles": 4_300_000, "trailer_bad": 4_300_000, "reread": 4_300_000, "final_bad": 0},
                                               marks=[(Ev(0), Ev(250)), (Ev(1000), Ev(1230)), (Ev(2000), Ev(2100, done=False))]))
    snd = types.SimpleNamespace(frame_stats=St({"handoffs": 0, "fences": 53, "tiles": 0, "trailer_bad": 0, "reread": 0, "final_bad": 0}))
    plain = types.SimpleNamespace(frame_stats=None)
    wire = types.SimpleNamespace(cache={("hand", 2, "r"): rcv, ("hand", 3, "s"): snd, ("kv", 2, "s"): plain})
    lines = SV.StageWire.frame_lines(wire, "3080a", 5)
    assert len(lines) == 2 and rcv.frame_stats.n == 1, "one line a FRAMED link, its counters read once"
    r = [x for x in lines if "link=hand2/r" in x][0]
    assert "card=3080a episode=5" in r and "tiles=4300000 trailer_bad=4300000 reread=4300000 final_bad=0" in r
    assert "recv_kernel_ms a hand-off: mean 240.0 max 250.0 (n=2" in r, "only the complete marks count"
    s_ = [x for x in lines if "link=hand3/s" in x][0]
    assert "fences=53" in s_ and "recv_kernel_ms" not in s_
    # a link whose counters cannot be read is named, the others still say theirs
    rcv.frame_stats.check = lambda: (_ for _ in ()).throw(RuntimeError("device gone"))
    lines = SV.StageWire.frame_lines(wire, "3080a", 5)
    assert any("not read (RuntimeError: device gone)" in x for x in lines) and any("link=hand3/s" in x for x in lines)


def test_the_host_lets_as_many_blocks_run_as_the_chain_has_stage_cards(monkeypatch):
    """(213) Z1D17, five cards: every stage card 'waited for the arrival' ~300 ms a block, none for a credit -- the host collected block k - 1
    right behind the hand-over of block k (two blocks under way), and a chain of FOUR stage cards needs ~0.9 s for a block. The lag is the
    chain's length - 1; three cards (two stage cards) keep the order of before; the group form of (87) is untouched."""
    monkeypatch.delenv(X.COLLECT_BEHIND_ENV, raising=False)
    assert [X.collect_behind_for(n) for n in (0, 1, 2, 3, 4)] == [1, 1, 1, 2, 3]
    monkeypatch.setenv(X.COLLECT_BEHIND_ENV, "1")
    assert X.collect_behind_for(4) == 1, "the switch: the order of before"
    monkeypatch.setenv(X.COLLECT_BEHIND_ENV, "4")
    assert X.collect_behind_for(2) == 4
    monkeypatch.setenv(X.COLLECT_BEHIND_ENV, "nonsense")
    assert X.collect_behind_for(4) == 3
    monkeypatch.delenv(X.COLLECT_BEHIND_ENV)
    host = X.HOST
    five = types.SimpleNamespace(n=5, segs=[(host, 0, 26), ("v100b", 26, 27), ("3080a", 27, 36), ("v100a", 36, 39), ("3080b", 39, 48)])
    five._remote = lambda si: five.segs[si][0] != host
    three = types.SimpleNamespace(n=3, segs=[(host, 0, 30), ("3080a", 30, 39), ("3080b", 39, 48)])
    three._remote = lambda si: three.segs[si][0] != host
    assert X._PassRunner._chain_behind(five) == 3 and X._PassRunner._chain_behind(three) == 1
    assert X._PassRunner._chain_behind(types.SimpleNamespace()) == 1, "an unknown chain: the order of before"
    # the group form reads its own lag: a chain's depth never switches the host to group collects
    g = types.SimpleNamespace(_collect_behind=lambda: 1)
    assert X._PassRunner._collect_group(g) == 0


def test_the_hosts_hand_over_stream_says_its_put_and_its_collect_a_block():
    """(215) Z1D18: with the chain's depth in force the first stage card still 'waited for the arrival 139.5' ms a block while the 5090's own
    block is 234 ms -- what the hand-over stream spends on a put and on the collect behind it was said by no line. Three marks a block."""

    class Ev:
        def __init__(self, t, done=True):
            self.t, self.done = float(t), done

        def query(self):
            return self.done

        def elapsed_time(self, other):
            return other.t - self.t

    run = types.SimpleNamespace(episode=3)
    assert X.handover_clock_line(run) is None
    # two whole blocks: put 150, collect 60, 30 between them; a third whose collect mark is not complete; a fourth with a put mark only
    run._ho_clock = [[Ev(0), Ev(150), Ev(210)], [Ev(240), Ev(390), Ev(450)], [Ev(480), Ev(630), Ev(690, done=False)], [Ev(700), Ev(850)]]
    ln = X.handover_clock_line(run)
    assert "HANDOVER-CLOCK episode=3 blocks=2" in ln
    assert "its put to the first stage card 150.0" in ln and "the collect behind it 60.0" in ln and "until the next block's put 30.0" in ln and "= 240.0" in ln
    # on a CPU run no mark is made and nothing is kept
    cpu = types.SimpleNamespace(episode=1)
    if not __import__("torch").cuda.is_available():
        assert X._ho_clock_mark(cpu) is None and not hasattr(cpu, "_ho_clock")


def test_253_the_blocks_behind_are_held_at_what_the_links_carry(monkeypatch, caplog):
    """Z1D49 (ba4ea04dd3), the switch file set by hand: 4 behind ran; 5 behind -- "CHAIN-DEPTH: 6 stage card(s) -> the host collects 5
    block(s) behind its hand-overs", 36 s later "card=v100b episode=28 pass 0: StageRefused: pass 1: a flag never came (wait status 1)", the server
    restarted. A number in a switch file must not end the server."""
    X._COLLECT_CAP_SAID.clear()
    monkeypatch.setenv(X.COLLECT_BEHIND_ENV, "5")
    with caplog.at_level("WARNING"):
        assert X.collect_behind_for(4) == 4 and X.collect_behind_for(4) == 4
    said = [r.getMessage() for r in caplog.records if "CHAIN-DEPTH: 5 block(s) behind the hand-overs asked" in r.getMessage()]
    assert len(said) == 1 and "held at 4 (the slots of the shallowest K/V link + of a stage's inbox)" in said[0]      # named once
    monkeypatch.delenv(X.COLLECT_BEHIND_ENV)
    assert X.collect_behind_for(6) == 4 and X.collect_behind_for(5) == 4 and X.collect_behind_for(4) == 3      # "auto" = stage cards - 1, under the same cap
    assert X.collect_behind_cap() == X.COLLECT_BEHIND_MAX == 4


def test_255_a_kv_link_is_as_deep_as_a_block_s_kv_fits_its_route(monkeypatch):
    """Z1D49 (ba4ea04dd3) episode 3: "BLOCK-CLOCK rank=4 ... computed 54.2 | ... sent 100.1 | aux + K/V 226.5 = 439.2" -- the link over the 17.8 MiB route was
    2 slots for a block of 2.2 MiB, the host collects three blocks behind: every stage card waited at every block for the 5090's next hand-over."""
    from flliper.srt import formhp_pf2b_regions as RG

    monkeypatch.delenv(RG.KV_LINK_DEPTH_ENV, raising=False)
    ring, blk = 4 * 4096 * 1088, 2048 * 1088
    got = {n: RG.kv_link_depth(ring, n * (blk + RG.KV_LINK_TAIL_BYTES)) for n in (1, 2, 3)}
    assert got == {1: 7, 2: 3, 3: 2}                                                   # one attention layer: 7 blocks; three: the link of before
    for n, d in got.items():
        L = X.byte_layout(ring, depth=d, framed=False)
        assert L.hc_row_bytes >= n * blk and L.required_bytes <= ring                  # ONE put a block, inside the route
        assert L.consumed_flag(d - 1) + 4 <= 64                                        # the credit words fit the 64-B credit block
    assert RG.kv_link_depth(1 << 30, blk) == RG.KV_LINK_DEPTH_MAX == 8                 # never more than the credit block carries
    assert RG.kv_link_depth(ring, 0) == 8 and RG.kv_link_depth(1024, blk) == 2
    monkeypatch.setenv(RG.KV_LINK_DEPTH_ENV, "4")
    assert RG.kv_link_depth(ring, blk) == 4                                            # a number caps it
    monkeypatch.setenv(RG.KV_LINK_DEPTH_ENV, "off")
    assert RG.kv_link_depth(ring, blk) == 2
    assert not RG.KV_LINK_DEPTH_ENV.startswith("FLLIPER_FORMHP_PF2B_")                 # boot-fixed: the switch file never changes it under an episode


def test_255_the_route_carries_the_depth_and_every_side_reads_it_there(monkeypatch):
    import inspect

    from flliper.srt import formhp_pf2b_compute_1cat as C1
    from flliper.srt import formhp_pf2b_regions as RG
    from flliper.srt import formhp_pf2b_stagesvc as SV

    monkeypatch.delenv(RG.KV_LINK_DEPTH_ENV, raising=False)
    assert RG.Route("kv", 1, 0, "r", 0, 16).depth == 2 and RG.Route("state", 1, 0, "r", 0, 16).depth == 2      # every other byte link: as before
    src = inspect.getsource(RG)                                                        # the module's text (a neighbour test stands in for plan_regions)
    assert "depth=kv_link_depth(kv_ring, n_attn * (int(handoff.width) * int(kv_cell_bytes) + KV_LINK_TAIL_BYTES))" in src
    want = 'depth=int(getattr(rt, "depth", 2) or 2)'
    assert want in inspect.getsource(X.Wire._layout) and want in inspect.getsource(SV).split("def next_use")[0]      # the host and a 3080 stage
    assert 'depth=int(getattr(rk, "depth", 2) or 2)' in inspect.getsource(C1)                                        # the V100 stage's kv_link
    L7 = X.byte_layout(4 * 4096 * 1088, depth=7, framed=False)
    assert [L7.slot_of(i) for i in range(9)] == [0, 1, 2, 3, 4, 5, 6, 0, 1]


def test_312_an_aux_link_is_as_deep_as_a_block_s_capture_fits_its_route(monkeypatch):
    """Z1D81 (a12e156008) 28.11., capture layer 25 on v100b (the stage right behind the 5090): "BLOCK-CLOCK rank=4 ... computed 114.0 | ...
    sent 13.6 | aux + K/V 241.3 = 410.9 -- ...: aux + gather 240.5 | waited for the K/V link's credit 0.0 | payload, fence, arrive 0.8" -- the aux link
    over a route laid for 4 slots was 2 slots; the K/V link's stall of (255) on the aux ring, 423 ms a block instead of 254."""
    import inspect

    from flliper.srt import formhp_pf2b_compute_1cat as C1
    from flliper.srt import formhp_pf2b_regions as RG

    monkeypatch.delenv(RG.AUX_LINK_DEPTH_ENV, raising=False)
    W, H = 2048, RG.AUX_HIDDEN
    for n_aux in (1, 2):
        pay = n_aux * W * H * 2
        ring = RG.aux_route_bytes(n_aux, W, depth=4, hidden=H)                         # what plan_regions lays (aux_depth = the K/V depth)
        d = RG.aux_link_depth(ring, pay)
        assert d == 4, "every slot the route was laid for is used"
        for framed in (True, False):                                                   # a V100 sends framed, a 3080 plain: ONE put a block either way
            L = X.byte_layout(ring, depth=d, framed=framed)
            assert L.hc_row_bytes >= pay and L.required_bytes <= ring and L.consumed_flag(d - 1) + 4 <= 64
    pay = W * H * 2
    assert RG.aux_link_depth(RG.aux_route_bytes(1, W, depth=16, hidden=H), pay) == RG.KV_LINK_DEPTH_MAX == 8      # never more than the credit block carries
    assert RG.aux_link_depth(RG.aux_route_bytes(1, W, depth=2, hidden=H), pay) == 2 and RG.aux_link_depth(1024, pay) == 2
    ring = RG.aux_route_bytes(1, W, depth=4, hidden=H)
    monkeypatch.setenv(RG.AUX_LINK_DEPTH_ENV, "3")
    assert RG.aux_link_depth(ring, pay) == 3                                           # a number caps it
    monkeypatch.setenv(RG.AUX_LINK_DEPTH_ENV, "off")
    assert RG.aux_link_depth(ring, pay) == 2                                           # the link of before
    assert not RG.AUX_LINK_DEPTH_ENV.startswith("FLLIPER_FORMHP_PF2B_")                # boot-fixed: the switch file never changes it under an episode
    # the route carries the depth; the host and a 3080 stage read it there ((255)'s lines), the V100 stage's aux link too
    src = inspect.getsource(RG)
    assert "depth=aux_link_depth(nb, n_aux * int(handoff.width) * int(aux_hidden) * 2))" in src
    assert 'depth=int(getattr(ra, "depth", 2) or 2), salt=aux_salt(li, me))' in inspect.getsource(C1)
    assert 'depth=2, salt=aux_salt' not in inspect.getsource(C1), "MUTANT: the V100's aux link with two slots whatever the route says"


def test_259_a_chain_with_the_5090_between_stage_cards_and_a_v100_does_not_start(monkeypatch):
    """Z1D54 (848bdce710), the first unforced 206k episode: "READY stages=5090:[0,26),v100b:[26,27),5090:[27,28),3080a:[28,36),v100a:[36,39),
    5090:[39,41),3080b:[41,48)", 36 s later "card=v100b episode=11 pass 0: StageRefused: pass 1: a flag never came (wait status 1)", the server restarted."""
    import inspect
    import types

    monkeypatch.delenv(X.V100_CHAIN_GUARD_ENV, raising=False)

    def plan(*segs):
        return types.SimpleNamespace(stages=[types.SimpleNamespace(card=c, l0=a, l1=b) for c, a, b in segs])

    bad = plan(("5090", 0, 26), ("v100b", 26, 27), ("5090", 27, 28), ("3080a", 28, 36), ("v100a", 36, 39), ("5090", 39, 41), ("3080b", 41, 48))
    why = X.v100_chain_refusal(bad)
    assert why and "layers [27,28), [39,41)" in why and "today's path instead" in why
    good = plan(("5090", 0, 26), ("v100b", 26, 27), ("3080a", 27, 36), ("v100a", 36, 39), ("3080b", 39, 48))
    assert X.v100_chain_refusal(good) is None                                           # the forced cut: the 5090 first and only there
    assert X.v100_chain_refusal(plan(("3080a", 30, 39), ("5090", 0, 30), ("3080b", 39, 48))) is None      # listed in another order: still first
    assert X.v100_chain_refusal(plan(("5090", 0, 20), ("3080a", 20, 29), ("5090", 29, 30), ("3080b", 30, 48))) is None      # no V100 in the chain: as before
    assert X.v100_chain_refusal(plan(("5090", 0, 26), ("v100b", 26, 27), ("5090", 27, 27), ("3080a", 27, 48))) is None      # an empty 5090 segment is none
    assert X.v100_chain_refusal(types.SimpleNamespace(stages=None)) is None and X.v100_chain_refusal(object()) is None
    monkeypatch.setenv(X.V100_CHAIN_GUARD_ENV, "0")
    assert X.v100_chain_refusal(bad) is None
    src = inspect.getsource(X.EpisodeRun._advance_events)
    assert src.index("_lbs.recut(self.plan") < src.index("_why_chain = v100_chain_refusal(self.plan)") < src.index('if self._book(model_runner, forward_batch) is False:')
