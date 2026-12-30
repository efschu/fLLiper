"""qwen-uebertrag-1223 (q14): a card with nothing to do in a whole prefill pass takes no part in it.

Device, 23.12.2026 (boot 2639e5248a, 14 336-row passes): the prefill relief hands every expert of the V100 behind the x2 link to the two 3080s, so the V100 had 0 rows -- and was still
sent 336 empty requests a pass, ran its expert pass over the padded width for each and was waited for: 0.57 of 2.3 s a pass.

The REAL protocol modules (the rig of test_formhp_qwen_relief_wavefront_1223: host runtime, two partner threads with their request loop, the exchange over the fake fabric):

  * the sum of a pass it sits out is the unrelieved pass's, bit for bit, in a wavefront and in a sequential pass; the card gets ONE header instead of a request per layer and sub-chunk;
  * decode rounds, narrow and wide passes in any order: its round count stays the host's, and it computes its experts again wherever it takes part;
  * it sits out only when EVERY expert it holds is covered: a missing record is read first, too many of them, an unreadable one or a switched-off relief leave it in;
  * a record that leaves the ring inside such a pass is read again; if that fails the pass ends by name, never with a short sum;
  * the V100's own serve loop: the header moves its count on, after the table records due at that round;
  * counter-checks: a host that still waits for the card, or a relief that does not keep its promise, fail these very assertions.
"""

from __future__ import annotations

import struct
import types

import pytest
import torch

import formhp_wp11_kit as kit
import test_formhp_idleload_v100_1112 as il
import test_formhp_pf_relief_1121 as rt
import test_formhp_pfovl_1026 as ovl
import test_formhp_qwen_relief_wavefront_1223 as q9
from flliper.srt import formhp_worker_forward as fw
from flliper.srt.layers.moe import formhp_exchange as fx
from flliper.srt.layers.moe import formhp_pf_relief as pr
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="stage-a-test-cpu")

L, SLOW, OWNER = kit.L, q9.SLOW, q9.OWNER
N_SLOW, N_CPU = q9.N_SLOW, q9.N_CPU
rigs = q9.rigs                       # the fixture (it switches sitting out OFF; every test here says what it wants)


@pytest.fixture(autouse=True)
def _on(rigs, monkeypatch):
    monkeypatch.delenv(pr.ENV_SIT_OUT, raising=False)


def _puts(r, peer):
    """The requests the host put to ``peer``: (round, layer, chunk) in order."""
    return [(e.round_no, e.layer, e.chunk) for e in r.traces[kit.HOST].events if e.kind == "put_request" and e.peer == peer]


def _all_records():
    return {(a, e) for a in range(L) for e in range(kit.E)}


class _Reading(rt._Store):
    """A ring that reads a missing record when it is leased (the real store does), except those that cannot be read."""

    def __init__(self, in_ring=None, unreadable=()):
        super().__init__(in_ring)
        self.unreadable, self.read = set(unreadable), []

    def lease(self, keys):
        if self.have is not None:
            for k in keys:
                k = (int(k[0]), int(k[1]))
                if k not in self.have and k not in self.unreadable:
                    self.have.add(k)
                    self.read.append(k)
        return super().lease(keys)


# ---------------------------------------------------------------------------------------------------------------------
# the pass
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("T, cuts", [(16, [8]), (21, [8]), (40, [16]), (40, [8, 24]), (61, [16, 32])])
def test_a_wavefront_pass_without_the_slow_card_gives_the_same_sum(rigs, T, cuts):
    toy, x, want = q9._reference(rigs, T)
    r = rigs()
    y = q9._wave(r, toy, x, cuts)
    assert torch.equal(y, want)
    assert r.slow_lookups == [] and _puts(r, SLOW) == [] and len(_puts(r, OWNER)) == L * -(-T // 8)      # nobody asked it, the other card got every sub-chunk
    assert (r.rl.stats["sat_out"], dict(r.rl.sit_not), r.rl.stats["remote_windows"], r.rl.stats["experts"]) == (1, {}, L, N_SLOW * L)
    assert r.host.cold_stream.calls == [] and r.rl._leases == {} and r.rl.store.busy == 0
    assert f" relief={L}/{L} relief_not=- sit_out={SLOW}" in [ln for ln in r.lines if "mode=wavefront" in ln][-1]
    assert r.ex[kit.HOST].stats["sat_out"] == 1 and r.ex[kit.HOST].prefill_peers == (OWNER, SLOW)         # the pass is through: everybody is back
    assert not r.errors


@pytest.mark.parametrize("T", [16, 21, 40])
def test_a_sequential_pass_without_the_slow_card_gives_the_same_sum(rigs, T):
    toy, x, want = q9._reference(rigs, T)
    r = rigs()
    y, _ = ovl.sequential(r, toy, x, [0])
    assert torch.equal(y, want) and r.slow_lookups == [] and _puts(r, SLOW) == [] and r.rl.stats["sat_out"] == 1 and not r.errors


def test_decode_rounds_narrow_and_wide_passes_in_any_order_keep_the_cards_in_step(rigs):
    T, m = 40, 16
    toy, x, want = q9._reference(rigs, T)
    r = rigs()
    passes = 0
    for i in range(3):
        assert torch.equal(q9._wave(r, toy, x, [m]), want), i                          # sat out
        for rows in (1, 3, 4):
            r.forward(rows)                                                            # decode rounds: checked against the dense reference inside, the slow card's experts included
        assert torch.equal(ovl.sequential(r, toy, x, [0])[0], want), i                 # sat out
        assert torch.equal(ovl.sequential(r, toy, x, [0])[0], want), i                 # ... twice in a row
        r.forward(7)                                                                   # one sub-chunk, more rows than a decode window: not relieved, the slow card computes
        passes += 3
    assert r.rl.stats["sat_out"] == passes and sum(r.slow_lookups) > 0 and not r.errors
    slow = r.peers[SLOW]
    ovl_deadline = fw.time.monotonic() + 5.0
    while slow.round_no < r.host.round_no and fw.time.monotonic() < ovl_deadline:      # the last round's header may still be on its way
        fw.time.sleep(0.001)
    assert slow.round_no == r.host.round_no and slow.rounds_sat_out == passes


@pytest.mark.parametrize("env, val, why", [(pr.ENV_SIT_OUT, "0", "switched_off"), (pr.ENV, "off", "no_relief")])
def test_the_switch_in_the_running_server_asks_the_card_again(rigs, monkeypatch, env, val, why):
    from flliper.srt import formhp_pf2b_switches as sw

    assert pr.ENV_SIT_OUT in sw.NAMES
    T, m = 40, 16
    toy, x, want = q9._reference(rigs, T)
    r = rigs()
    assert torch.equal(q9._wave(r, toy, x, [m]), want) and _puts(r, SLOW) == []
    monkeypatch.setenv(env, val)
    assert torch.equal(q9._wave(r, toy, x, [m]), want)
    assert len(_puts(r, SLOW)) == L * 5 and dict(r.rl.sit_not) == {why: 1} and f" sit_out=-:{why}" in r.lines[-1]
    monkeypatch.delenv(env)
    assert torch.equal(q9._wave(r, toy, x, [m]), want) and len(_puts(r, SLOW)) == L * 5 and r.rl.stats["sat_out"] == 2


# ---------------------------------------------------------------------------------------------------------------------
# who may sit out
# ---------------------------------------------------------------------------------------------------------------------
def _slow_experts(r, layer):
    return [int(e) for e in r.rl._plan(layer, True).by_peer[SLOW]]


def test_a_missing_record_is_read_before_the_pass_and_the_card_sits_out(rigs):
    T, m = 40, 16
    toy, x, want = q9._reference(rigs, T)
    r = rigs(store=_Reading())
    gone = {(1, _slow_experts(r, 1)[0]), (L - 1, _slow_experts(r, L - 1)[-1])}
    r.rl._plans.clear()
    r.rl.store.have = _all_records() - gone                                            # swaps moved these two onto the slow card a moment ago
    assert torch.equal(q9._wave(r, toy, x, [m]), want)
    assert set(r.rl.store.read) == gone and _puts(r, SLOW) == [] and r.rl.stats["sit_reads"] == 2 and r.rl.stats["experts"] == N_SLOW * L and r.rl.store.busy == 0


def test_too_many_missing_records_or_an_unreadable_one_leave_the_card_in(rigs, monkeypatch):
    T, m = 40, 16
    toy, x, want = q9._reference(rigs, T)
    r = rigs(store=_Reading())
    gone = {(1, _slow_experts(r, 1)[0]), (0, _slow_experts(r, 0)[0])}
    r.rl._plans.clear()
    r.rl.store.have = _all_records() - gone
    monkeypatch.setattr(pr, "SIT_OUT_READS", 1)
    assert torch.equal(q9._wave(r, toy, x, [m]), want)
    assert dict(r.rl.sit_not) == {"records_missing": 1} and r.rl.store.read == [] and sum(r.slow_lookups) > 0 and len(_puts(r, SLOW)) == L * 5
    monkeypatch.setattr(pr, "SIT_OUT_READS", 256)
    r.rl.store.unreadable = {sorted(gone)[0]}
    r.rl._plans.clear()
    assert torch.equal(q9._wave(r, toy, x, [m]), want)
    assert dict(r.rl.sit_not) == {"records_missing": 1, "record_unreadable": 1} and r.rl.stats.get("sat_out", 0) == 0 and r.rl.store.busy == 0 and not r.errors


def test_a_record_without_its_exact_scale_a_kept_expert_or_a_full_block_leave_the_card_in(rigs):
    T, m = 40, 16
    toy, x, want = q9._reference(rigs, T)
    for why, spoil in (("no_exact_scale", lambda r: setattr(r.rl.lander, "ok", False)),
                       ("no_seat", lambda r: r.rl.apply_control({"keep": 1})),
                       ("no_slot", lambda r: setattr(r.rl, "wave", 1)),
                       ("no_card_ready", lambda r: r.rl.table.set_ready(1, False) if hasattr(r.rl.table, "set_ready") else setattr(r.rl, "ready_cards", lambda: ()))):
        r = rigs()
        spoil(r)
        assert torch.equal(q9._wave(r, toy, x, [m]), want), why
        assert dict(r.rl.sit_not) == {why: 1} and len(_puts(r, SLOW)) == L * 5 and not r.errors, why


def test_a_record_that_leaves_the_ring_inside_the_pass_is_read_again(rigs, monkeypatch):
    T, m = 40, 16
    toy, x, want = q9._reference(rigs, T)
    r = rigs(store=_Reading())
    gone = (2, _slow_experts(r, 2)[0])
    real = r.rl.open_window

    def opening(round_no, layer, *a, **k):
        if layer == 1:                                                                 # another reader took its slot while the pass runs
            r.rl.store.have = _all_records() - {gone}
            r.rl._plans.pop((2, True), None)
        return real(round_no, layer, *a, **k)

    monkeypatch.setattr(r.rl, "open_window", opening)
    assert torch.equal(q9._wave(r, toy, x, [m]), want)
    assert r.rl.store.read == [gone] and _puts(r, SLOW) == [] and r.rl.stats["experts"] == N_SLOW * L


@pytest.mark.parametrize("wave", [True, False])
def test_a_promise_that_cannot_be_kept_ends_the_pass_by_name(rigs, monkeypatch, wave):
    T, m = 40, 16
    toy, x, _want = q9._reference(rigs, T)
    r = rigs(store=_Reading())
    gone = (2, _slow_experts(r, 2)[0])
    real = r.rl.open_window

    def opening(round_no, layer, *a, **k):
        if layer == 1:
            r.rl.store.have, r.rl.store.unreadable = _all_records() - {gone}, {gone}
            r.rl._plans.pop((2, True), None)
        return real(round_no, layer, *a, **k)

    monkeypatch.setattr(r.rl, "open_window", opening)
    with pytest.raises(Exception, match="sit this pass out"):
        q9._wave(r, toy, x, [m]) if wave else ovl.sequential(r, toy, x, [0])
    assert r.host._cursor.broken is not None


# ---------------------------------------------------------------------------------------------------------------------
# the header, both ends
# ---------------------------------------------------------------------------------------------------------------------
def test_the_header_is_one_slot_and_its_flag_and_a_wrong_list_is_refused(rigs):
    r = rigs()
    r.stop.set()
    for t in r.threads:
        t.join(10.0)                                                                   # nobody reads the windows now
    ex, g = r.ex[kit.HOST], r.geo
    with pytest.raises(fx.FormhpShapeMismatch):
        ex.sit_out(5, (OWNER, SLOW))                                                   # somebody has to compute
    with pytest.raises(fx.FormhpShapeMismatch):
        ex.sit_out(5, (99,))
    before = r.ex[OWNER].window.clone()
    assert ex.sit_out(5, (SLOW,)) == (SLOW,) and ex.prefill_peers == (OWNER,) and ex._seat_pairs(True) == [(0, OWNER)] and ex._seat_pairs(False) == [(0, OWNER), (1, SLOW)]
    w, base = r.ex[SLOW].window, g.peer_req_slot(0)
    assert struct.unpack("<4I", bytes(w[base: base + 16].tolist())) == (fx.seq_of(5, 0, g.layers_per_round), 0, 0, 0)
    assert r.ex[SLOW]._read_u32(g.peer_req_arrive_flag(0)) == ex._use(5, 0, 0)
    assert torch.equal(r.ex[OWNER].window, before)
    assert fx.FormhpExchangeV2.sits_out_header((fx.seq_of(5, 0, g.layers_per_round), 0, 0, 0), fx.seq_of(5, 0, g.layers_per_round))
    assert not fx.FormhpExchangeV2.sits_out_header((fx.seq_of(5, 0, g.layers_per_round), 0, 1, 8), fx.seq_of(5, 0, g.layers_per_round))
    assert ex.sit_out(6, ()) == () and ex.prefill_peers == (OWNER, SLOW)


def test_the_v100_serve_loop_moves_its_count_on_after_the_records_of_that_round(monkeypatch):
    p = il._peer(monkeypatch, [None, (il.SOFT_CHUNKS, 0, 0), (il.SOFT_CHUNKS, 0, 0), None], graphs=(8,))
    seen, armed = [], []
    p._apply_control = lambda round_no=None: seen.append(round_no) or 0
    p._serve_prefill_window = lambda *a: pytest.fail("a round the card sits out is no prefill window")
    p._arm_want = lambda: armed.append(p._ctl_round) or 0
    p._ctl_arm_off = lambda round_no: -1
    p.idle_split_on = False                                                            # one wait a round: the script is one entry a round
    assert il.P.V100Peer._serve_loop(p) == "script end"
    assert p.stats["sat_out_rounds"] == 2 and p.eager_calls == [] and p.stats["rounds"] == 4
    assert seen == [0, 1, 1, 2, 2, 3, 4] and armed == [0, 1, 2, 3, 4]                  # rounds 1 and 2: the boundary, then once more before the count moves


def test_the_3080_pieces_take_the_header_too():
    from flliper.srt import formhp_peer_pfgraph as pg

    adv = []
    cur = types.SimpleNamespace(next_layer=0, broken=None, round=9, advance_round=lambda: adv.append(1))
    rtm = types.SimpleNamespace(_cursor=cur, rounds_sat_out=0)
    g = types.SimpleNamespace(layers_per_round=48, peer_req_slot=lambda s: 0, buffer_depth=4, peer_req_arrive_flag=lambda s: 0)
    ex = types.SimpleNamespace(geometry=g, exchange_mode="put", _read_u32=lambda o: 7, _use=lambda r, l, k: 7, _read_header=lambda b: (fx.seq_of(9, 0, 48), 0, 0, 0))
    cls = next(c for c in vars(pg).values() if isinstance(c, type) and hasattr(c, "serve_window"))
    me = types.SimpleNamespace(ex=ex, g=g, _pieces_serve=lambda *a: pytest.fail("no window"))
    assert cls.serve_window(me, rtm) == 0 and adv == [1] and rtm.rounds_sat_out == 1


# ---------------------------------------------------------------------------------------------------------------------
# counter-checks
# ---------------------------------------------------------------------------------------------------------------------
def test_counter_check_a_host_that_waits_for_the_card_all_the_same_never_ends_the_pass(rigs, monkeypatch):
    T, m = 40, 16
    toy, x, _want = q9._reference(rigs, T)
    r = rigs()
    monkeypatch.setattr(fx.FormhpExchangeV2, "_seat_pairs", lambda self, prefill: list(enumerate(self._seat_order())))
    monkeypatch.setattr(r.host, "deadline_s", 0.5)
    with pytest.raises(Exception, match="(?i)deadline|expected|seat"):
        q9._wave(r, toy, x, [m])


def test_counter_check_a_relief_that_forgets_its_promise_loses_the_slow_cards_part(rigs, monkeypatch):
    T, m = 40, 16
    toy, x, want = q9._reference(rigs, T)
    r = rigs()
    real = r.rl._open_window

    def forgetful(round_no, layer, peers, cpu_ok):
        return None if layer == 1 else real(round_no, layer, peers, cpu_ok)

    monkeypatch.setattr(r.rl, "_open_window", forgetful)
    monkeypatch.setattr(r.host, "_pf_relief_kept", lambda *a: None)                    # ... and a host that swallows the error
    try:
        y = q9._wave(r, toy, x, [m])
    except Exception as exc:  # noqa: BLE001
        assert "sit this pass out" in str(exc)
        return
    assert not torch.equal(y, want)
