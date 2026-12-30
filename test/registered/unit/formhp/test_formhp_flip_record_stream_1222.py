# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1222 (B): the record of an expert switch goes out while round R still runs, stamped for round R+1.

 The world here is the in-process Form B: the real host runtime, two real 3080 runtimes on
their threads, the real control channel and exchange, the pre-armed layer-0 wait compiled from the kernel's own source for the CPU. Experts are exact integers and
are read BY ROW, so an expert computed twice, not at all or from an overwritten row is a wrong sum: every round is compared with the dense reference.

main's conditions: (1) every 3080 names the round it switched before, the host compares, a result of a wrong round is not used -- with the case that shows it matters;
(2) every interruption between R and R+1: a prefill, idle without R+1, the last request, another batch size, a late record, two switches in a row; (3) vacated rows
are overwritten only once R is over; (4) the runtime switch and every named fallback. Mutants: the kernel without the stamp, a record without the stamp, the host's
edit inside R, a vacated row overwritten inside R, no gate.
"""
from __future__ import annotations

import ctypes
import os
import subprocess
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("FLLIPER_FORMHP_PEER_PREARM_FULLGRAPH", "1")
os.environ.setdefault("TRITON_INTERPRET", "1")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

import formhp_wp11_kit as kit  # noqa: E402
import test_formhp_construct_wp11b as cw  # noqa: E402
import test_formhp_peerpipe_1026 as pp  # noqa: E402
from flliper.srt import formhp_devorder as DO  # noqa: E402
from flliper.srt import formhp_pf2b_switches as SW  # noqa: E402
from flliper.srt import formhp_table_gate as TG  # noqa: E402
from flliper.srt import formhp_wrong_sum as WS  # noqa: E402
from flliper.srt.formhp_placement import TIER_HOST, TIER_PEER1, TIER_PEER2  # noqa: E402
from flliper.srt.layers.moe import formhp_control as FC  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as SC  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=90, suite="base-a-test-cpu")

world, fabric_window_pointers = pp.world, pp.fabric_window_pointers
pg = pp.pg


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_ACK_BELL", "0")
    yield
    TG.reset_for_tests()
    WS.reset_for_tests()                                                   # (a sum that is wrong on purpose holds the disk until a scheduler takes it up: there is none here)


def _sim(tmp_path_factory, name, extra=""):
    out = str(tmp_path_factory.mktemp(name) / "libformhp_xchg_sim.so")
    r = subprocess.run(["make", "-C", pp.ops.CSRC_DIR, f"SIM_SO={out}"] + ([f"SIM_DEFS={extra}"] if extra else []) + [out], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    lib = ctypes.CDLL(out)
    pg.check_abi(lib)
    vp, i32 = ctypes.c_void_p, ctypes.c_int32
    lib.formhp_sim_peer_wait.argtypes = [pg.PeerEndpointC, vp, vp, vp, i32, i32, i32]
    lib.formhp_sim_peer_put.argtypes = [pg.PeerEndpointC, vp, i32, i32, i32]
    lib.formhp_sim_peer_arm_wait.argtypes = [pg.PeerEndpointC, vp, vp, vp, i32, i32, vp, vp, i32]
    lib._sim_path = out
    return lib


@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    return _sim(tmp_path_factory, "flipsim")


@pytest.fixture(scope="module")
def sim_mutant(tmp_path_factory):
    return _sim(tmp_path_factory, "flipsim_mut", "-DFORMHP_PEER_CTRL_HELD_MUTANT=1")


class Flip:
    """The world with switches as the exchange makes them: every moved expert's bytes sit in a FREE row of its new card before the record goes out."""

    def __init__(self, world, lib, armed=True):
        w = self.w = world(swap_cfg=cw.hot_cfg())
        self.host, self.parts = w.host, w.world.host
        hc = self.hc = self.parts.control
        hc.stamp_forbidden, hc.shadow = None, None                         # the cascade's wiring, not the lockstep driver's
        self.host.after_layer0 = lambda: hc.verify(block=False)
        TG.install(hc, lambda: int(self.host.round_no))
        self.tm = w.world.tier_maps["host"]
        self.next_row = 100
        self.vacated = []
        self.grs = pp.attach_prearmed(lib, w) if armed else {}
        for gr in self.grs.values():
            gr.idle_ctrl_event = pg.idle_ctrl_event_of(lib)                # the 3080s' idle spin watches the inbox itself, as on the device
        for _ in range(3):
            self.round(3)                                                  # the peers are armed for the next round from here on

    # -- one switch: expert a of the 5090 <-> expert b of a 3080, layer by layer ------------------------------------------------------------------
    def cells(self, layers=range(kit.L), tier=TIER_PEER1, pick=0):
        out = []
        for l in layers:
            on = lambda t: [e for e in range(kit.E) if int(self.tm.tier_of[l, e]) == t]  # noqa: E731
            a, b = on(TIER_HOST)[pick], on(tier)[pick]
            ra, rb = int(self.tm.slot_of[l, a]), int(self.tm.slot_of[l, b])
            n = self.next_row
            self.next_row += 1
            H_, P_ = self.w.arenas[TIER_HOST].rows, self.w.arenas[tier].rows
            H_[(l, n)], P_[(l, n)] = P_[(l, rb)], H_[(l, ra)]              # the copies of the exchange, into free rows
            out += [(l, a, tier, n, -1), (l, b, TIER_HOST, n, -1)]
            self.vacated += [(TIER_HOST, l, ra), (tier, l, rb)]
        return np.asarray(out, np.int32)

    def send(self, cells, stamp=None, **kw):
        """The 5090's tick before round R+1: the record out at once, stamped R+1."""
        self.pending = cells
        stamp = int(self.host.round_no) + 1 if stamp is None else stamp
        return self.hc.send(cells, FC.tier_map_digest(self.tm, extra=np.asarray(cells, np.int64)), stamp=stamp, round_ack=bool(stamp), **kw)

    def edit(self):
        """The 5090's own table edit: on its compute stream behind round R, before round R+1."""
        FC.apply_cells(self.tm, self.pending)
        self.pending = None

    def spoil_vacated(self):
        """The next copies land in the rows the switch vacated."""
        for tier, l, r in self.vacated:
            rows = self.w.arenas[tier].rows
            rows[(l, r)] = tuple(torch.full_like(x, 977.0) for x in rows[(l, r)])
        self.vacated = []

    # -- rounds ------------------------------------------------------------------------------------------------------------------------------------
    def round(self, T, at=None, check=True):
        """One forward; ``at`` = {layer: fn} runs fn right BEFORE that layer (0 = before the round's first request, the peers armed for it)."""
        rnd = int(self.host.round_no)
        bad = []
        for layer in range(kit.L):
            if at and layer in at:
                at[layer]()
            h = kit.make_h(rnd, layer, T)
            ids, wt = kit.make_route(rnd, layer, T)
            out = self.host.moe_forward(layer, h, ids, wt, shared_out=kit.shared_out(self.w.W, h))
            ref = kit.dense_reference(self.w.W, layer, h, ids, wt)
            if not (torch.equal(out.float(), ref.to(kit.DT).float()) or torch.equal(out.float(), ref)):
                bad.append((rnd, layer))
        assert not (check and bad), f"wrong expert sums in (round, layer) {bad}"
        res = types.SimpleNamespace(bad=bad)
        TG.launched(res)
        return res

    def switch_during(self, T, layer, **kw):
        """Round R with the record for R+1 sent right before ``layer`` of it; the host's edit behind R."""
        cells = self.cells(**kw)
        res = self.round(T, at={layer: lambda: self.send(cells)})
        self.edit()
        return res

    def declined(self):
        return {r: gr.soft_declines.get("ctrl", 0) for r, gr in self.grs.items()}

    def settled(self, n):
        """Record ``n`` applied and acked by both cards, one map everywhere."""
        t0 = time.monotonic()
        while not self.hc.acked() and time.monotonic() - t0 < 5.0:
            time.sleep(0.002)
        assert self.hc.n_sent == n and self.hc.acked() and self.hc.verify(block=False) and self.hc.expected_fp is None
        assert cw._maps_equal(self.w) and not self.w.world.errors


def _armed(f):
    """Both peers sit in the armed wait of the round that comes next."""
    t0 = time.monotonic()
    while time.monotonic() - t0 < 5.0:
        if all(gr.peer._cursor.round == f.host.round_no and gr.peer._cursor.next_layer == 0 for gr in f.grs.values()):
            time.sleep(0.03)
            return
        time.sleep(0.002)
    raise AssertionError("the peers did not arm")


# ------------------------------------------------------------------------------------------------------------------------------- the normal case
@pytest.mark.parametrize("layer", [0, 1, 3])
def test_a_record_sent_inside_round_r_switches_every_card_before_r_plus_1_and_no_round_is_given_up(sim, world, fabric_window_pointers, layer):
    f = Flip(world, sim)
    d0 = f.declined()
    for i in range(4):
        _armed(f)
        n = f.hc.n_sent + 1
        r = f.round(3) if i % 2 else None                                    # with and without a quiet round between two switches
        _armed(f)
        TG.accept(f.switch_during(3, layer, tier=TIER_PEER1 if i % 2 else TIER_PEER2))
        f.spoil_vacated()                                                    # R is over: the vacated rows take other bytes
        res = f.round(3)                                                     # R+1: exact on the new table
        TG.accept(res)                                                       # ... and every card said it switched before exactly this round
        f.settled(n)
        assert r is None or not r.bad
    assert f.declined() == d0, "a record for the round after made a card give its round up"
    f.w.close()


def test_a_record_two_rounds_ahead_is_held_over_a_whole_round(sim, world, fabric_window_pointers):
    """nemochonk-1223: the exchange's switch goes out right BEHIND the launch of round R, stamped R+1 -- with the host a round ahead of the cards that is while R-1 still runs. Every
    card holds it over R, armed round included, and switches before R+1."""
    f = Flip(world, sim)
    d0 = f.declined()
    for i in range(3):
        _armed(f)
        cells = f.cells(tier=TIER_PEER1 if i % 2 else TIER_PEER2)
        TG.accept(f.round(3, at={i: lambda: f.send(cells, stamp=int(f.host.round_no) + 2)}))      # R-1: exact, and so is
        _armed(f)
        assert not f.hc.acked()
        TG.accept(f.round(3))                                                # R: every card on the old table, the record in its inbox
        f.edit()                                                             # the 5090's own edit lies behind R
        f.spoil_vacated()
        TG.accept(f.round(3))                                                # R+1 on the new one
        f.settled(i + 1)
    assert f.declined() == d0, "a record for a later round made a card give a round up"
    f.w.close()


def test_mutant_a_kernel_that_does_not_read_the_stamp_gives_the_armed_round_up(sim_mutant, world, fabric_window_pointers):
    f = Flip(world, sim_mutant)
    d0 = f.declined()
    _armed(f)
    f.switch_during(3, 0)
    f.round(3)
    f.settled(1)                                                             # slower, never wrong: the round was served again behind a blind arm
    assert any(f.declined()[r] > d0[r] for r in d0)
    f.w.close()


def test_mutant_a_record_without_a_round_is_applied_too_early(sim, world, fabric_window_pointers):
    f = Flip(world, sim)
    _armed(f)
    cells = f.cells()
    res = f.round(3, at={0: lambda: f.send(cells, stamp=0)}, check=False)    # due at once: the cards switch BEFORE round R, the 5090 behind it
    assert res.bad


def test_mutant_the_hosts_edit_inside_round_r_is_a_wrong_sum(sim, world, fabric_window_pointers):
    f = Flip(world, sim)
    _armed(f)
    cells = f.cells()
    res = f.round(3, at={1: lambda: (f.send(cells), f.edit())}, check=False)
    assert res.bad


def test_mutant_a_vacated_row_overwritten_inside_round_r_is_a_wrong_sum(sim, world, fabric_window_pointers):
    """Condition 3: the rows are free only once R is over (the cards' own copies wait for R on the device; test_formhp_vacated_rows_1222 for the 3080's loads)."""
    f = Flip(world, sim)
    _armed(f)
    cells = f.cells()
    res = f.round(3, at={1: lambda: (f.send(cells), f.spoil_vacated())}, check=False)
    assert res.bad


# ------------------------------------------------------------------------------------------------------------------------ the interruptions
def test_a_prefill_between_r_and_the_next_decode_round(sim, world, fabric_window_pointers):
    f = Flip(world, sim)
    _armed(f)
    f.switch_during(3, 1)
    f.spoil_vacated()
    TG.accept(f.round(21))                                                   # R+1 is a prefill chunk: its cards switched before it
    f.settled(1)
    TG.accept(f.round(3))
    f.w.close()


def test_idle_without_r_plus_1_the_cards_switch_and_ack_on_their_own(sim, world, fabric_window_pointers):
    f = Flip(world, sim)
    _armed(f)
    f.switch_during(3, 1)
    f.settled(1)                                                             # no further round: applied at the boundary behind R, acked
    time.sleep(0.2)
    f.spoil_vacated()
    TG.accept(f.round(3))
    f.w.close()


def test_the_last_request_its_result_waits_for_the_cards_word(sim, world, fabric_window_pointers):
    """Finished or aborted: round R+1 is the last one, no launch follows -- the result of R+1 is asked for with the record unverified."""
    f = Flip(world, sim)
    _armed(f)
    f.switch_during(3, 1)
    f.host.after_layer0 = lambda: None                                       # the lagged check never runs again: only the gate is left
    res = f.round(3)
    assert f.hc.expected_fp is not None and f.hc._round_ack
    TG.accept(res)
    assert f.hc.expected_fp is None and not f.hc._round_ack and cw._maps_equal(f.w)
    assert (f.hc.round_acks_ok, f.hc.round_acks_wrong) == (2, 0)             # both 3080s' words compared -- what the acceptance reads (table_acks_ok / _wrong)
    f.w.close()


def test_the_result_of_round_r_itself_is_not_held(sim, world, fabric_window_pointers):
    f = Flip(world, sim)
    _armed(f)
    res = f.switch_during(3, 1)                                              # R: launched before the switch's round
    f.hc.verify = lambda **k: (_ for _ in ()).throw(AssertionError("round R's result asked for the ack of round R+1"))
    TG.accept(res)


def test_another_batch_size_in_round_r_plus_1(sim, world, fabric_window_pointers):
    f = Flip(world, sim)
    for T in (2, 4, 1, 3):
        _armed(f)
        n = f.hc.n_sent + 1
        f.switch_during(3, 1)
        f.spoil_vacated()
        TG.accept(f.round(T))
        f.settled(n)
        f.round(3)
    f.w.close()


def test_a_late_record_is_still_applied_before_r_plus_1(sim, world, fabric_window_pointers):
    """The record comes after R, the cards are armed for R+1 already: the old way (the armed round is given up, the record applied, the round served)."""
    f = Flip(world, sim)
    f.round(3)
    _armed(f)
    cells = f.cells()
    f.send(cells, stamp=int(f.host.round_no))
    f.edit()
    f.spoil_vacated()
    TG.accept(f.round(3))
    f.settled(1)
    f.w.close()


@pytest.mark.parametrize("late", [False, True])
def test_the_wake_behind_round_r_changes_no_round(sim, world, fabric_window_pointers, late):
    """An armed card sleeps on its request flag; the driver wakes it behind round R for a stamped record too. The wake is never taken for the request: neither by
    a card that is armed for R+1 without the record, nor by one that applied it in time and armed again."""
    f = Flip(world, sim)
    if late:
        f.round(3)
        _armed(f)
        f.send(f.cells(), stamp=int(f.host.round_no))
        f.edit()
    else:
        f.switch_during(3, 1)
        _armed(f)
    n = f.hc.peer_wakes
    f.hc._wake_idle_peers()
    assert f.hc.peer_wakes == n + 1
    time.sleep(0.05)
    f.spoil_vacated()
    TG.accept(f.round(3))
    f.settled(1)
    TG.accept(f.round(3))
    f.w.close()


def test_two_switches_in_a_row_and_a_third_before_the_ack_is_refused_untouched(sim, world, fabric_window_pointers):
    f = Flip(world, sim)
    _armed(f)
    f.switch_during(3, 1)
    second = f.cells(tier=TIER_PEER2, pick=1)
    res = f.round(3, at={2: lambda: f.send(second)})                         # R+1 on the first switch's table, the second record inside it
    f.edit()
    TG.accept(res)
    before = [x.clone() for x in (f.tm.tier_of, f.tm.slot_of)]
    n = f.hc.n_sent
    with pytest.raises(FC.FormhpPublishBusy):                                # one record at a time: the third waits for the second's acks
        for _ in range(2):
            f.send(f.cells(pick=2))
    assert f.hc.n_sent in (n, n + 1) and all(torch.equal(a, b) for a, b in zip(before, (f.tm.tier_of, f.tm.slot_of)))


# ---------------------------------------------------------------------------------------------------- condition 1: the round in the ack, the gate
def _late_card(f, rank):
    """A card whose record decision runs on a wrong count (one round behind): it holds the record one round too long -- round R+1 runs on its old table. Its exchange
    numbers the rounds right, or no round would complete."""
    peer = f.w.world.peers[rank]
    fn = peer.control.round_fn
    peer.control.round_fn = lambda: int(fn()) - 1


def test_a_card_that_switched_one_round_late_is_named_and_the_result_is_not_used(sim, world, fabric_window_pointers):
    f = Flip(world, sim)
    _armed(f)
    _late_card(f, min(f.w.world.peers))
    f.switch_during(3, 1)
    res = f.round(3, check=False)
    assert res.bad, "the case must be a real one: a silently wrong sum in round R+1"
    f.host.after_layer0 = lambda: None
    f.round(3, check=False)                                                  # one more round: now the card applies the record -- and says so
    r = int(f.host.round_no) - 2
    with pytest.raises(FC.FormhpTierMapDivergence, match=rf"switched before round \d+, the host before round {r} -- .*old table.*not taken over"):
        TG.accept(res)
    assert f.hc.round_acks_wrong == 1


def test_mutant_without_the_gate_the_wrong_result_passes(sim, world, fabric_window_pointers, monkeypatch):
    monkeypatch.setattr(FC.HostControl, "require_round", lambda self, end: None)
    f = Flip(world, sim)
    _armed(f)
    _late_card(f, min(f.w.world.peers))
    f.switch_during(3, 1)
    f.host.after_layer0 = lambda: None
    res = f.round(3, check=False)
    assert res.bad
    TG.accept(res)                                                           # taken over, wrong


def test_the_ack_word_carries_the_map_and_the_round():
    d = bytes(range(8))
    assert FC.ack_word(d, 0) == d and FC.ack_word(d, 5) != d
    assert FC.ack_round_of(FC.ack_word(d, 123456), d) == 123456
    assert FC.ack_round_of(FC.ack_word(bytes(8), 7), bytes([255] * 8)) is None   # another map: no round is read out of it


def test_an_unstamped_record_is_byte_for_byte_the_old_one(sim, world, fabric_window_pointers, monkeypatch):
    monkeypatch.setenv(FC.TABLE_ROUND_ENV, "0")                              # (with it on every record names a round: test_formhp_table_round_1225)
    f = Flip(world, sim)
    _armed(f)
    cells = f.cells()
    FC.apply_cells(f.tm, cells)
    f.hc.send(cells, FC.tier_map_digest(f.tm))
    p = f.w.world.peers[min(f.w.world.peers)]
    words = FC.hdr_words(p.exchange, f.hc.layout.inbox_header)
    assert int(words[2]) == FC.KIND_COMMIT and int(words[6]) == int(words[7]) == 0 and not f.hc._round_ack
    f.spoil_vacated()
    f.round(3)
    f.settled(1)
    f.w.close()


# ------------------------------------------------------------------------------------------------------- condition 4: the driver, its switch, its fallbacks
class _Streams:
    """Stand-in card streams: what is issued on which one, in order -- and WHEN the card is through with it: ``now`` is the host's clock, ``busy`` the time (ms) until
    which a stream still has work queued. ``pool`` = what ``torch.cuda.Stream()`` hands out: the compute stream itself, as 1a35351800 drew it on the device."""

    def __init__(self):
        self.log, self.cur, self.now, self.busy, self.own = [], "compute", 0.0, {"compute": 0.0}, []
        self.prio = []                                                         # the priority each stream of the driver's was asked with

    def patch(self, monkeypatch):
        s = self

        class Stream:
            def __init__(self, device=None, name="compute", handle=0x200):
                self.name, self.cuda_stream = name, handle

            def wait_event(self, ev):
                s.log.append((self.name, "wait", ev.on))

            def query(self):
                return s.busy.get(self.name, 0.0) <= s.now

        class ExternalStream(Stream):
            pass

        class Event:
            def __init__(self, blocking=False, enable_timing=False):
                self.on, self.at, self.timing = None, None, enable_timing

            def record(self, st=None):
                self.on = st.name if st is not None else s.cur
                self.at = max(s.now + 0.05, s.busy.get(self.on, 0.0))
                s.log.append((self.on, "event", self.on))

            def query(self):
                return self.at <= s.now

            def elapsed_time(self, other):
                assert self.timing and other.timing and self.at <= other.at, "a span between two time stamps, the earlier one first"
                return other.at - self.at

        class Ctx:
            def __init__(self, st):
                self.st = st

            def __enter__(self):
                self.old, s.cur = s.cur, self.st.name

            def __exit__(self, *a):
                s.cur = self.old

        def own_stream(dev, priority="default"):
            s.prio.append(priority)
            s.own.append(ExternalStream(name="record", handle=0x1000 + 16 * len(s.own)))
            return s.own[-1]

        main = Stream()
        monkeypatch.setattr(SC.torch.cuda, "current_stream", lambda dev=None: main)
        monkeypatch.setattr(SC.torch.cuda, "Stream", Stream)
        monkeypatch.setattr(SC.torch.cuda, "Event", Event)
        monkeypatch.setattr(SC.torch.cuda, "stream", Ctx)
        monkeypatch.setattr(DO, "own_stream", own_stream)
        return self

    def round(self, d, *, sent_at=3.0, ms=8.7, gap=0.0):
        """One round of ``ms`` on the compute stream; the switch before the next one is sent ``sent_at`` ms into it; then the round ends (and ``gap`` ms pass)."""
        t = self.now
        self.busy["compute"], self.now = t + ms, t + sent_at
        _flip(d)
        self.now = max(self.now, t + ms) + 1.0 + gap


def _driver(st):
    d = SC.CascadeSwapDriver.__new__(SC.CascadeSwapDriver)
    tm = types.SimpleNamespace(num_layers=1, num_experts=4, tier_of=torch.zeros((1, 4), dtype=torch.uint8), slot_of=torch.arange(4, dtype=torch.int16).reshape(1, 4),
                               cpu_row=torch.full((1, 4), -1, dtype=torch.int32))
    d.live_map = tm
    d.executor = types.SimpleNamespace(tables=types.SimpleNamespace(tier_of=np.zeros((1, 4), np.int64), slot_of=np.arange(4)[None].copy(), cpu_row=np.full((1, 4), -1)))
    d.sent = []
    d.control = types.SimpleNamespace(n_sent=0, gate=None, after_send=None, lazy_seats=frozenset(), stamp_forbidden=None, acked=lambda: True,
                                      send=lambda cells, fp, kind=None, job=None, stamp=0, round_ack=False: (st.log.append((st.cur, "put", stamp)),
                                                                                                          d.sent.append((stamp, round_ack))),
                                      _wake_idle_peers=lambda: st.log.append((st.cur, "wake", None)))
    d.host = types.SimpleNamespace(round_no=41)
    d.commit_ev_stats = {}
    d._replay_tick = True
    d._events_ok = lambda: True
    d._commit_pending = []
    d._note_record = lambda: None
    TG.install(d.control, lambda: 41)
    return d


def _flip(d):
    job = types.SimpleNamespace(id=1, ring=True, ring_cells=np.asarray([(0, 1, TIER_PEER1, 7, -1)], np.int32), moves=[(0, 1, TIER_HOST, 1, TIER_PEER1, 7)], programs=[], bufswap=True)
    SC.CascadeSwapDriver._flip_local_and_send(d, job)
    return job


def test_the_driver_puts_the_record_on_its_own_stream_and_the_replay_waits_for_it(monkeypatch):
    st = _Streams().patch(monkeypatch)
    d = _driver(st)
    _flip(d)
    st.now += 1.0
    _flip(d)
    one = [("compute", "event", "compute"), ("record", "event", "record"), ("record", "put", 41), ("record", "event", "record"), ("compute", "wait", "record"),
           ("compute", "wake", None)]                                         # a card that armed the next round already is woken from behind round R, never beside it
    assert st.log == one + one                                               # out at once, not behind the compute stream; the round launched next waits for it
    assert d.sent == [(41, True)] * 2 and d.commit_ev_stats["own_stream"] == 2
    d.commit_ev_stats.update({k: 0 for k in ("ev1", "sync1", "ev2", "sync2", "fences", "fence_ms")})
    d.control.round_acks_ok, d.control.round_gate_waits = 4, 1
    assert d._commit_ev_fmt().endswith("own_stream=2,table_acks_ok=4,table_acks_wrong=0,gate_waits=1/0.0ms,beside=0,late=0,behind=0,card_idle=1,lead_ms=0.00/0.00,streams=1")


# --------------------------------------------------------------------------- the device's finding (1a35351800, 22.12.): the "own" stream WAS the compute stream
def test_the_records_stream_is_the_drivers_never_one_of_the_pool(monkeypatch):
    """``torch.cuda.Stream()`` hands out 32 streams round robin: on the device the 35th call drew the compute stream, the record stood behind the round."""
    st = _Streams().patch(monkeypatch)
    assert SC.torch.cuda.Stream().cuda_stream == SC.torch.cuda.current_stream().cuda_stream      # the pool draws the compute stream, as on the device
    d = _driver(st)
    _flip(d)
    assert [x for x in st.log if x[1] == "put"] == [("record", "put", 41)] and d._rec_stream is st.own[0]
    assert d._rec_stream.cuda_stream != SC.torch.cuda.current_stream().cuda_stream


def test_a_fallback_that_draws_the_compute_stream_is_asked_again_and_named(monkeypatch, caplog):
    """The helper falls back to a pool stream when the driver makes none: the compute stream among them is refused."""
    st = _Streams().patch(monkeypatch)
    real, n = DO.own_stream, []
    monkeypatch.setattr(DO, "own_stream", lambda dev, **k: (n.append(1), SC.torch.cuda.Stream() if len(n) < 3 else real(dev))[1])
    d = _driver(st)
    _flip(d)
    assert len(n) == 3 and [x for x in st.log if x[1] == "put"] == [("record", "put", 41)]
    monkeypatch.setattr(DO, "own_stream", lambda dev, **k: SC.torch.cuda.Stream())
    d = _driver(st)
    with caplog.at_level("INFO"):
        _flip(d)
    assert "THE SAME: every record stands behind the round" in caplog.text


def test_the_card_says_for_every_record_whether_it_passed_the_round(monkeypatch):
    st = _Streams().patch(monkeypatch)
    d = _driver(st)
    for _ in range(4):
        st.round(d, sent_at=3.0, ms=8.7)                                      # through at 3.05, the compute stream reaches the switch at 8.7
    st.round(d, sent_at=8.4, ms=8.7)                                          # 0.25 ms before the round's end
    for _ in range(2 * SC.RECORD_BEHIND_ROW):
        st.round(d, sent_at=8.6, ms=8.7)                                      # sent late, 0.05 ms before the end: not the stream's fault, however often
    st.now += 100.0
    _flip(d)                                                                  # the card is drained: there is no round to pass
    st.now += 1.0
    d._judge_records()
    cs = d.commit_ev_stats
    assert (cs["rec_unjudged"], cs["rec_beside"], cs["rec_late"], cs.get("rec_behind", 0), cs["rec_card_idle"]) == (1, 4, 2 * SC.RECORD_BEHIND_ROW, 0, 1)
    assert cs["rec_lead_min"] == pytest.approx(0.25) and cs["rec_lead_ms"] == pytest.approx(3 * 5.65 + 0.25) and len(st.own) == 1


def test_mutant_the_pool_stream_of_the_device_is_counted_behind(monkeypatch):
    """The code of 1a35351800: the counter has to say what took a look into the running process on 22.12."""
    st = _Streams().patch(monkeypatch)
    monkeypatch.setattr(SC.CascadeSwapDriver, "_new_record_stream", lambda self, dev, cur: SC.torch.cuda.Stream(device=dev))
    d = _driver(st)
    for _ in range(4):
        st.round(d)
    d._judge_records()
    assert (d.commit_ev_stats["rec_behind"], d.commit_ev_stats.get("rec_beside", 0)) == (3, 0)
    assert ("compute", "put", 41) in st.log


def test_a_stream_that_shares_the_compute_streams_queue_is_replaced_a_few_times_at_most(monkeypatch, caplog):
    """Two streams on one hardware queue (CUDA_DEVICE_MAX_CONNECTIONS): the driver's own stream stands as well. Another one is taken -- not for ever."""
    st = _Streams().patch(monkeypatch)
    d = _driver(st)
    with caplog.at_level("INFO"):
        for _ in range(3 * SC.RECORD_BEHIND_ROW):
            st.busy["record"] = st.now + 8.7                                  # the record's stream stands until the round is through
            st.round(d)
        assert len(st.own) == 3 and caplog.text.count("another stream takes them") == 2
        st.busy.pop("record")
        for _ in range(6):
            st.round(d)
        assert d.commit_ev_stats["rec_beside"] >= 4 and len(st.own) == 3      # this one passes: it stays
        for _ in range(8 * SC.RECORD_BEHIND_ROW):
            st.busy["record"] = st.now + 8.7
            st.round(d)
    assert len(st.own) == SC.RECORD_STREAM_MAX == d._rec_stream_n
    assert set(st.prio) == {"default"}                                        # the highest priority neither helps nor hurts (measured, 22.12.)


def test_the_counter_never_holds_a_record_back(monkeypatch):
    st = _Streams().patch(monkeypatch)
    d = _driver(st)
    st.round(d)
    st.round(d)
    monkeypatch.setattr(SC.torch.cuda.Event, "elapsed_time", lambda self, other: (_ for _ in ()).throw(RuntimeError("no time stamp")))
    st.round(d)
    st.round(d)
    assert len(d.sent) == 4 and d.commit_ev_stats["rec_judge_errors"] >= 1


@pytest.mark.parametrize("why, change", [
    ("off", lambda d, m: m.setenv(SC.RECORD_STREAM_ENV, "0")),
    ("no_replay", lambda d, m: setattr(d, "_replay_tick", False)),
    ("no_events", lambda d, m: setattr(d, "_events_ok", lambda: False)),
    ("lanes", lambda d, m: setattr(d.control, "gate", lambda: None)),
    ("late_seats", lambda d, m: setattr(d.control, "lazy_seats", frozenset({2}))),
    ("no_stamp", lambda d, m: setattr(d.control, "stamp_forbidden", "lockstep")),
    ("stamp_off", lambda d, m: m.setenv("FLLIPER_FORMHP_ROUND_STAMP", "0")),
    ("no_gate", lambda d, m: TG.reset_for_tests()),
    ("no_round", lambda d, m: setattr(d.host, "round_no", 0)),
])
def test_every_other_case_goes_the_old_way_by_name(monkeypatch, why, change):
    st = _Streams()
    st.patch(monkeypatch)
    d = _driver(st)
    change(d, monkeypatch)
    _flip(d)
    at = 41 if why == "late_seats" else 0                                     # beside a V100 the record names its round on the compute stream, too (test_formhp_record_round_1225)
    assert d.sent == [(at, False)] and d.commit_ev_stats == {**d.commit_ev_stats, "own_stream_no_" + why: 1}
    assert ("compute", "put", at) in st.log and not any(x[0] == "record" for x in st.log)


def test_the_runtime_switch_carries_it_and_the_default_is_on(monkeypatch):
    monkeypatch.delenv(SC.RECORD_STREAM_ENV, raising=False)
    assert SC.record_stream_on() and SC.RECORD_STREAM_ENV in SW.NAMES


# ---------------------------------------------------------------------------------------------------- nemochonk-422b-1224: a V100 that is a member of the rank world
def _member(f, seats=(1,)):
    f.hc.lazy_seats, f.hc.member_seats = frozenset(seats), frozenset(seats)
    return f


def test_a_member_v100_switches_before_r_plus_1_like_a_3080(sim, world, fabric_window_pointers):
    f = _member(Flip(world, sim))
    for i in range(4):
        _armed(f)
        n = f.hc.n_sent + 1
        TG.accept(f.switch_during(3, 1, tier=TIER_PEER1 if i % 2 else TIER_PEER2))
        f.spoil_vacated()
        TG.accept(f.round(3))
        f.settled(n)
    assert f.hc.round_acks_ok == 8 and not f.hc._late, "the member's word was put off instead of read before the result"
    f.w.close()


def test_a_member_that_has_not_acked_yet_is_asked_without_waiting(sim, world, fabric_window_pointers, monkeypatch):
    """MUTANT: the check behind layer 0 left the late seats out of its question and then stood in a wait for them."""
    f = _member(Flip(world, sim))
    _armed(f)
    cells, slow = f.cells(), f.hc.layout.ack_flag(1)
    real, real_t = f.hc.ex._read_u32, getattr(f.hc.ex, "_try_read_u32", None)
    said = []

    def inside_r():
        f.send(cells)
        monkeypatch.setattr(f.hc.ex, "_read_u32", lambda off: (0 if off == slow else real(off)))
        if real_t is not None:
            monkeypatch.setattr(f.hc.ex, "_try_read_u32", lambda off, *a: (0 if off == slow else real_t(off, *a)))
        t0 = time.monotonic()
        said.append((f.hc.verify(block=False), time.monotonic() - t0, bool(f.hc._round_ack), dict(f.hc._late)))
        monkeypatch.setattr(f.hc.ex, "_read_u32", real)
        if real_t is not None:
            monkeypatch.setattr(f.hc.ex, "_try_read_u32", real_t)

    f.round(3, at={2: inside_r})
    f.edit()
    TG.accept(f.round(3))
    f.settled(1)
    ok, s_, open_, late = said[0]
    assert ok is False and s_ < 0.5 and open_ and not late
    f.w.close()


def test_a_v100_beside_the_world_still_refuses_the_round_ack(sim, world, fabric_window_pointers):
    f = Flip(world, sim)
    f.hc.lazy_seats = frozenset({1})
    with pytest.raises(FC.FormhpControlError, match="ack late"):
        f.send(f.cells())
    f.w.close()


def _boundary_switch(f, stamp, trial):
    """The old way: the record behind round R, the host's edit beside it, the peers woken."""
    _armed(f)
    f.send(f.cells(), stamp=stamp, trial=trial)
    f.edit()
    f.hc._wake_idle_peers()
    f.spoil_vacated()
    TG.accept(f.round(3))


def test_the_trial_counts_the_records_every_card_dated_right(sim, world, fabric_window_pointers):
    f = _member(Flip(world, sim))
    for _ in range(3):
        _boundary_switch(f, int(f.host.round_no), True)
        f.settled(f.hc.n_sent)
    assert f.hc.round_trials_ok == 3 and f.hc.round_trial_off == ""
    f.w.close()


def test_another_count_ends_the_trial_and_not_the_server(sim, world, fabric_window_pointers, monkeypatch):
    f = _member(Flip(world, sim))
    peer = sorted(f.grs)[1]
    ctl = f.grs[peer].peer.control
    real = FC.ack_word
    here = ctl
    monkeypatch.setattr(FC, "ack_word", lambda fp, r: real(fp, r))
    orig = type(ctl)._apply_one if hasattr(type(ctl), "_apply_one") else None
    assert orig is not None

    def off_by_two(self, *a, **kw):
        if self is here:
            self.serving_round = int(self.serving_round) + 2                      # this card numbers its rounds two higher
        return orig(self, *a, **kw)

    monkeypatch.setattr(type(ctl), "_apply_one", off_by_two)
    _boundary_switch(f, int(f.host.round_no), True)
    f.settled(1)
    assert "seat 1" in f.hc.round_trial_off and f.hc.round_trials_ok == 0
    f.w.close()
    g = _member(Flip(world, sim))                                                 # the same count outside the trial is a divergence by name, the result is not used
    here = g.grs[sorted(g.grs)[1]].peer.control
    with pytest.raises(FC.FormhpTierMapDivergence):
        _boundary_switch(g, int(g.host.round_no), False)


def test_the_cascade_goes_trial_then_stream_then_never(monkeypatch):
    ctl = types.SimpleNamespace(gate=None, after_send=None, lazy_seats=frozenset({2, 3}), member_seats=frozenset({2, 3}), round_trials_ok=0, round_trial_off="")
    ctl.roundless_seats = lambda: ctl.lazy_seats - ctl.member_seats
    d = types.SimpleNamespace(control=ctl, _replay_tick=True, host=types.SimpleNamespace(round_no=7))
    TG.install(ctl, lambda: 7)
    why = lambda: SC.CascadeSwapDriver._record_stream_why_not(d, True)  # noqa: E731
    assert why() == SC.RECORD_TRIAL
    ctl.round_trials_ok = SC.RECORD_TRIAL_N
    assert why() is None
    ctl.round_trial_off = "seat 3 says round 9"
    assert why() == "v100_count"
    ctl.member_seats = frozenset({2})
    assert why() == "late_seats"
    ctl.lazy_seats = ctl.member_seats = frozenset()
    ctl.round_trial_off = ""
    assert why() is None
