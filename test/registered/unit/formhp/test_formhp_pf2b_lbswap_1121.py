# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-layerbound-1121 (11): the host side of a layer-bound episode (formhp_pf2b_lbswap.LayerSwap) -- placement, guard, put-back.

The episode changes no routing table: it overwrites rows. Pinned here on the REAL lane board and the REAL 3080 loader (toy arena blocks, CPU): the
placement puts every missing expert of the stage layer into its pool row (card -> card for the 5090's expert, the ring record for the other), sends
the ROWS LEND with the layer-bound mark and writes the dense bytes into the lent layer; the end puts EVERY overwritten row back byte for byte before
anything else; a forward of today's path that comes while rows are out puts them back first; and a placement that fails leaves no foreign byte behind.
"""
from __future__ import annotations

import dataclasses
import os
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_pf2b_pool_1121 as PT  # noqa: E402
import test_formhp_pf2b_rawland_1121 as RL  # noqa: E402
from flliper.srt import formhp_pf2b_lbpool as LB  # noqa: E402
from flliper.srt import formhp_pf2b_lbswap as LS  # noqa: E402
from flliper.srt import formhp_pf2b_xfer as X  # noqa: E402

REC, ROWS = RL.REC, RL.ROWS
L, E = 3, 4
ME, OTHER, HOST = 1, 2, 0
OWN_ROWS = (1, 4)                     # the card's experts 0 and 1 of every layer; expert 2 is the 5090's, expert 3 the other 3080's
KEY = "model.layers.1.attn/weight"


def _val(l, e):
    return PT._Store.k((l, e)) + 1


class _Rows:
    """formhp_peer_rows as the lender sees it: the records sent, an answer per record."""
    OP_LEND, OP_RETURN, OP_LEND_ROOM = 1, 2, 3
    HOST_NOT_LENDABLE: dict = {}

    def __init__(self, lend_ok=True):
        self.sent, self.lend_ok, self.n = [], lend_ok, 0

    def enabled(self):
        return True

    def host_send(self, control, live_map, tier, kept, op, *, driver=None, dense_rows_by_layer=None, layerbound=False):
        self.n += 1
        self.sent.append((int(op), int(tier), dict(kept), dict(dense_rows_by_layer or {}), bool(layerbound)))
        return None, self.n

    def host_result(self, control, job, tier, op, *, driver=None, card=None):
        return True if op == self.OP_RETURN else self.lend_ok


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setenv(LS.WORK_MIB_ENV, "0")
    del LS.OUT[:]
    del LS.RETURNING[:]
    yield
    del LS.OUT[:]
    del LS.RETURNING[:]


def _rig(monkeypatch, *, p2p=True, lend_ok=True, bad=()):
    r = RL._rig(monkeypatch, n_layers=L)
    tier = np.zeros((L, E), np.int64)
    slot = np.full((L, E), -1, np.int64)
    for l in range(L):
        for row, e in zip(OWN_ROWS, (0, 1)):
            tier[l, e], slot[l, e] = ME, row
            r.blocks[l].w[row].fill_(_val(l, e))
        tier[l, 2], slot[l, 2] = HOST, 3 + l
        tier[l, 3], slot[l, 3] = OTHER, 0
    host_blocks = {l: SimpleNamespace(w=torch.zeros(8, REC, dtype=torch.uint8)) for l in range(L)}
    for l in range(L):
        host_blocks[l].w[3 + l].fill_(_val(l, 2))
    crossed = []

    def write_cross(seat, job, items, hb):
        if not p2p:
            return None
        for sl, e, s, dl, dr in items:
            r.blocks[dl].w[dr].copy_(hb[sl].w[s])
            crossed.append((sl, e, s, dl, dr))
        return REC * len(items)

    rows = _Rows(lend_ok)
    dense_written = []

    def start_dense(puts, srcs):
        for d in puts:
            flat = r.blocks[d.layer].w.view(-1)
            flat[d.byte_off: d.byte_off + d.nbytes].copy_(srcs[d.key].view(-1)[: d.nbytes])
            dense_written.append(d)
        return "ticket"

    ops = SimpleNamespace(start_dense=start_dense, done=lambda t: True, commit_ready=lambda: None, lender=None)
    arena = X.CardArena(card=1, tier=ME, fields={l: {"w": X.Field(0, REC, ROWS)} for l in range(L)},
                        slot_of={(l, e): int(slot[l, e]) for l in range(L) for e in (0, 1)})
    src = torch.arange(20, dtype=torch.uint8) + 100
    ing = dict(lanes=SimpleNamespace(write_cross=write_cross), control=object(), live_map=SimpleNamespace(host_tables=lambda: (tier, slot)),
               tiers={1: ME}, seat_of={1: 0}, host_blocks=host_blocks, host_tier=HOST, driver=None, rows_api=rows, tp_world=3,
               arenas_fn=lambda ranks: [arena], dense_need_fn=lambda by: ({1: [(KEY, 20)]}, {KEY: src}), ops_fn=lambda: ops, dense_align=4,
               board=r.board, store=PT._Store(bad=bad), fill_step=r.pl.at_round)
    sw = LS.LayerSwap({1: [1]}, ing, episode=5)
    before = [b.w.clone() for b in r.blocks]
    return SimpleNamespace(sw=sw, r=r, rows=rows, crossed=crossed, dense=dense_written, before=before, src=src, ing=ing)


def _same(g):
    return all(torch.equal(b.w, w0) for b, w0 in zip(g.r.blocks, g.before))


def _live_same(g):
    """Every row that carries an expert of the tier map is what it was. (A FREE buffer row of a lent layer may keep the stage's bytes: nobody routes to it, and the
    peer dropped any shadow copy on it at the LEND -- formhp_peer_rows.drop_tailed_shadows.)"""
    return all(torch.equal(b.w[row], w0[row]) for b, w0 in zip(g.r.blocks, g.before) for row in OWN_ROWS)


def test_the_placement_puts_the_stage_layers_experts_into_pool_rows_and_the_dense_into_the_lent_layer(monkeypatch):
    g = _rig(monkeypatch)
    sw = g.sw
    assert sw.ready and sw.state == "idle" and not sw.out and _same(g), "a built swap has written nothing"
    sw.place()
    cp = sw.plan.cards[0]
    assert cp.stage_layers == (1,) and cp.pool_layers == (0,) and cp.lent == {2: 0}
    assert sorted((l, e) for l, e, _p, _r in cp.pool) == [(1, 2), (1, 3)] and {(p, r) for _l, _e, p, r in cp.pool} == {(0, 1), (0, 4)}
    for l, e, p, row in cp.pool:
        assert g.r.blocks[p].w[row].tolist() == [_val(l, e)] * REC, f"pool row ({p}, {row}) does not carry expert ({l}, {e})"
    assert [(sl, e) for sl, e, _s, _dl, _dr in g.crossed] == [(1, 2)], "the 5090's expert goes card -> card, the other 3080's from the ring"
    assert torch.equal(g.r.blocks[1].w, g.before[1]), "the stage layer's own block was touched"
    # ONE lend record, with the layer-bound mark: layer 2 whole (0 rows kept), its dense rows named
    (op, tier, kept, dn, mark), = g.rows.sent
    assert (op, tier, kept, mark) == (g.rows.OP_LEND, ME, {2: 0}, True) and dn[2] >= 2
    (d,) = sw.plan.dense
    assert d.layer == 2 and d.nbytes == 20 and g.r.blocks[2].w.view(-1)[d.byte_off: d.byte_off + 20].tolist() == g.src.tolist()
    assert sw.state == "active" and sw.out and LS.OUT == [sw] and sw.plan.pool_of(1) == cp.pool and sw.plan.pool_of(2) == []
    assert g.r.data._shadow == {} and g.r.data._shadow_at == {}, "the fill booked a row"


def test_the_end_puts_every_overwritten_row_back_byte_for_byte_then_returns_the_lent_layer(monkeypatch):
    g = _rig(monkeypatch)
    g.sw.place()
    assert not _same(g)
    g.sw.request_end()
    assert _live_same(g) and not g.sw.out and LS.OUT == []
    assert torch.equal(g.r.blocks[0].w, g.before[0]) and torch.equal(g.r.blocks[1].w, g.before[1]), "a pool layer and the stage layer are byte for byte what they were"
    assert [s[0] for s in g.rows.sent] == [g.rows.OP_LEND, g.rows.OP_RETURN] and g.rows.sent[1][4] is True
    assert g.sw.state == "idle" and g.sw.step() is False
    assert LS.STATS["back"] >= 1


def test_the_put_back_rings_the_partner_cards_idle_before_its_first_load_and_busy_behind_it(monkeypatch):
    """(36) -- Z1B57: "BACK(episode end) of card 1 incomplete: done 0 of 5215, failed 0, open 64, waiting 5151", twice the 90-s deadline.
    The partner cards apply a lane's loads at a round head or on the IDLE ring; the placement was rung by its caller, the put-back by nobody -- after a real stage
    pass the cards stand BUSY. back() rings IDLE before its first load and BUSY behind the fill, whoever calls it, also when the fill ends by name."""
    g = _rig(monkeypatch)
    seen = []
    g.ing["quiet"] = lambda on: seen.append("idle" if on else "busy")
    post0 = g.ing["board"].post

    def post(*a, **kw):
        seen.append("post")
        return post0(*a, **kw)

    monkeypatch.setattr(g.ing["board"], "post", post)
    g.sw.place()
    assert "idle" not in seen and "busy" not in seen            # the placement's ring is its caller's (formhp_pf2b_exec._arm)
    del seen[:]
    g.sw.request_end()
    assert seen[0] == "idle" and seen[-1] == "busy" and seen.count("idle") == 1 == seen.count("busy") and "post" in seen[1:-1]
    assert _live_same(g) and not g.sw.out
    # a put-back that ends by name: the cards are BUSY again all the same, the swap stays OUT (ensure_back raises at the next forward)
    g2 = _rig(monkeypatch)
    seen2 = []
    g2.ing["quiet"] = lambda on: seen2.append("idle" if on else "busy")
    g2.sw.place()

    def no_fill(jobs, what, t_end):
        raise LS.LayerSwapRefused("the cards did not take the loads")

    monkeypatch.setattr(g2.sw, "_fill_ring", no_fill)
    with pytest.raises(LS.LayerSwapRefused):
        g2.sw.back("episode end")
    assert seen2 == ["idle", "busy"] and g2.sw.out


def _nacking(monkeypatch, g, n):
    """The card refuses the RETURN ``n`` times ("the stage pool still holds ... MiB"), then takes its layers back; n < 0 = it never does."""
    left = [n]
    res0 = g.rows.host_result

    def host_result(control, job, tier, op, **kw):
        if op == g.rows.OP_RETURN and left[0] != 0:
            left[0] -= 1
            return False
        return res0(control, job, tier, op, **kw)

    monkeypatch.setattr(g.rows, "host_result", host_result)


def test_a_forward_of_todays_path_waits_until_the_cards_took_their_lent_layers_back(monkeypatch):
    """(38) -- Z1B58: the 3080a refused the RETURN 960 times ("the stage pool still holds 22 MiB (2 block(s))"), the host asked again at
    every event and ran today's path meanwhile; the expert rows of the lent layers carried stage memory, every answer was garbage, /health green.
    The rows are back, the layers are not: the next forward of today's path waits (IDLE ring) until the card has taken them."""
    g = _rig(monkeypatch)
    rung = []
    monkeypatch.setattr(LS, "_quiet", lambda on: rung.append("idle" if on else "busy"))
    g.ing["quiet"] = lambda on: None                    # back()'s own ring: not this test's
    _nacking(monkeypatch, g, 3)
    g.sw.place()
    g.sw.request_end()
    assert g.sw in LS.RETURNING and g.sw.state == "unlend" and not g.sw.out and _live_same(g)        # every row is back; the layers are still lent
    assert LS.ensure_back("a pass of today's path") == 0
    assert LS.RETURNING == [] and g.sw.state == "idle" and int(g.sw.clock.get("unlend_nacks", 0)) == 3
    assert rung == ["idle", "busy"]
    assert LS.ensure_back("the next pass") == 0 and rung == ["idle", "busy"]                         # nothing returning: two list truth tests, no ring


def test_348_the_cards_are_told_again_while_a_forward_waits_for_the_lent_layers(monkeypatch, caplog):
    """Z1E01 (2b32b9cf97) 29.11.: "tier=1 REFUSED (NACK) RETURN job=1334: the stage pool still holds 20 MiB (1 block(s))", then
    "CONTROL-ACK-LATE record=1905 kind=ROWS job=1338 unacked 10.0 s of rounds ... by seats/ranks [(0, 1), (1, 2)]" -- the cards were told IDLE
    once at the wait's begin and never again; "Scheduler hit an exception", the server restarted."""
    g = _rig(monkeypatch)
    rung, again = [], []
    monkeypatch.setattr(LS, "_quiet", lambda on: rung.append("idle" if on else "busy"))
    monkeypatch.setattr(LS, "_ring_again", lambda: again.append(1))
    monkeypatch.setattr(LS, "RETURN_SAY_MS", 0.0)
    g.ing["quiet"] = lambda on: None
    _nacking(monkeypatch, g, 1)
    g.sw.place()
    g.sw.request_end()
    assert g.sw in LS.RETURNING
    # the cards answer only once they were told again twice (a card blocked in IDLE that missed the record's own wake)
    real_step = g.sw.step
    monkeypatch.setattr(g.sw, "step", lambda: real_step() if len(again) >= 2 else True)
    monkeypatch.setenv(LS.RETURN_RING_ENV, "0.5")
    LS.STATS.pop("return_rings", None)
    with caplog.at_level("INFO"):
        assert LS.ensure_back("a pass of today's path") == 0
    assert LS.RETURNING == [] and len(again) >= 2 and rung == ["idle", "busy"] and LS.STATS["return_rings"] == len(again)
    assert any("waited" in r.getMessage() and "the cards were told again" in r.getMessage() for r in caplog.records)
    # the switch: 0 = once at the begin, as before
    g2 = _rig(monkeypatch)
    again2 = []
    monkeypatch.setattr(LS, "_ring_again", lambda: again2.append(1))
    monkeypatch.setenv(LS.RETURN_RING_ENV, "0")
    _nacking(monkeypatch, g2, 3)
    g2.ing["quiet"] = lambda on: None
    g2.sw.place()
    g2.sw.request_end()
    assert LS.ensure_back("a pass of today's path") == 0 and again2 == [] and LS.return_ring_ms() == 0.0
    monkeypatch.delenv(LS.RETURN_RING_ENV)
    assert LS.return_ring_ms() == 20.0


def test_348_a_wait_for_a_records_answer_sends_the_control_wake_again(monkeypatch):
    g = _rig(monkeypatch)
    woke = []
    monkeypatch.setattr(LS, "_ctrl_again", lambda: woke.append(1))
    monkeypatch.setenv(LS.RETURN_RING_ENV, "10")
    t = [0.0]
    g.sw.clk = lambda: t[0]
    g.sw.sleep = lambda s: t.__setitem__(0, t[0] + 0.004)
    n = [0]

    def fn():
        n[0] += 1
        return True if n[0] > 12 else None

    assert g.sw._wait(fn, "a record", 10.0) is True
    assert len(woke) == 3 and g.sw.clock["ctrl_again"] == 3           # 12 polls of 4 ms: a wake every 10 ms of waiting (at 12, 24, 36 ms)
    with pytest.raises(TimeoutError):
        g.sw._wait(lambda: None, "a record that never comes", t[0] + 0.05)


def test_layers_that_do_not_come_back_end_the_forward_by_name_never_with_a_wrong_answer(monkeypatch):
    g = _rig(monkeypatch)
    rung = []
    monkeypatch.setattr(LS, "_quiet", lambda on: rung.append("idle" if on else "busy"))
    g.ing["quiet"] = lambda on: None
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_LB_UNLEND_S", "0.15")
    _nacking(monkeypatch, g, -1)
    g.sw.place()
    g.sw.request_end()
    with pytest.raises(LS.LayerSwapRefused) as ei:
        LS.ensure_back("a pass of today's path")
    msg = str(ei.value)
    assert "did not take their lent layers back within 0.1" in msg or "within 0.2" in msg
    assert "refusal(s)" in msg and "a pass of today's path" in msg and "instead of a wrong answer" in msg
    assert g.sw in LS.RETURNING and rung == ["idle", "busy"] and LS.STATS.get("return_stuck", 0) >= 1    # BUSY again also on this way out
    with pytest.raises(LS.LayerSwapRefused):                                                           # ... and every later forward the same
        LS.ensure_back("the next pass")
    assert LS.unlend_wait_s() == pytest.approx(0.15)
    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_LB_UNLEND_S")
    assert LS.unlend_wait_s() == 20.0


def test_the_stage_fills_its_rope_cache_outside_the_stage_pool():
    """(38) a RoPE cache without a lazy reserve is re-allocated by the fill and stays the module's buffer behind the episode: it must not lie in the lent
    rows. The step stands behind the pool's ``with`` block, not inside it."""
    import inspect

    from flliper.srt import formhp_pf2b_stagesvc as SV

    src = inspect.getsource(SV)
    lines = src.splitlines()
    i_with = next(i for i, ln in enumerate(lines) if ln.strip() == "with pool_ctx:")
    i_rope = next(i for i, ln in enumerate(lines) if 'step("rope cache"' in ln)
    ind = lambda ln: len(ln) - len(ln.lstrip())
    assert i_rope > i_with and ind(lines[i_rope]) == ind(lines[i_with])
    assert all(ind(ln) > ind(lines[i_with]) or not ln.strip() for ln in lines[i_with + 1: i_rope - 8])     # the block between is the pool's


def test_the_default_ring_is_the_peer_wake_and_never_raises(monkeypatch):
    from flliper.srt import formhp_peerwake as PW

    rung = []
    monkeypatch.setattr(PW, "ring_idle", lambda: rung.append("idle"), raising=False)
    monkeypatch.setattr(PW, "ring_busy", lambda: rung.append("busy"), raising=False)
    LS._quiet(True)
    LS._quiet(False)
    assert rung == ["idle", "busy"]

    def boom():
        raise RuntimeError("no ring on this boot")

    monkeypatch.setattr(PW, "ring_idle", boom, raising=False)
    LS._quiet(True)                                              # named nowhere, raised nowhere: the fill then waits for the next round head, as before


def test_a_forward_of_todays_path_while_rows_are_out_puts_them_back_first(monkeypatch):
    g = _rig(monkeypatch)
    assert LS.ensure_back("nothing is out") == 0
    g.sw.place()
    n0 = LS.STATS["back_by_guard"]
    assert LS.ensure_back("a decode batch") == 1
    assert _live_same(g) and not g.sw.out and LS.OUT == [] and LS.STATS["back_by_guard"] == n0 + 1
    assert g.sw.state == "active", "the guard puts rows back; the episode's end still returns the lent layer"
    g.sw.request_end()
    assert g.sw.state == "idle" and _live_same(g)


def test_without_direct_lanes_every_expert_comes_from_the_ring(monkeypatch):
    g = _rig(monkeypatch, p2p=False)
    g.sw.place()
    assert g.crossed == []
    for l, e, p, row in g.sw.plan.cards[0].pool:
        assert g.r.blocks[p].w[row].tolist() == [_val(l, e)] * REC
    g.sw.request_end()
    assert _live_same(g)


def test_a_refused_lend_ends_the_placement_by_name_with_nothing_written(monkeypatch):
    g = _rig(monkeypatch, lend_ok=False)
    with pytest.raises(LS.LayerSwapRefused) as ei:
        g.sw.place()
    assert "ROWS LEND refused" in str(ei.value)
    assert _same(g) and not g.sw.out and LS.OUT == [] and g.sw.state == "idle" and not g.sw.placed and g.crossed == []


def test_a_fill_that_fails_leaves_no_foreign_byte_behind(monkeypatch):
    g = _rig(monkeypatch, bad={(1, 3)})                 # the ring has no record of the other 3080's expert
    with pytest.raises(LS.LayerSwapRefused) as ei:
        g.sw.place()
    assert "FILL of card 1 incomplete" in str(ei.value)
    # (131) the dense write comes before the fill now: its bytes stay in FREE rows of the lent layer (nobody routes to them, as after every episode);
    # every row that carries an expert of the tier map is what it was -- the pool layer and the stage layer byte for byte
    assert _live_same(g) and torch.equal(g.r.blocks[0].w, g.before[0]) and torch.equal(g.r.blocks[1].w, g.before[1]), \
        "the 5090's expert had landed card -> card before the ring failed: it must be gone again"
    assert not g.sw.out and LS.OUT == [] and not g.sw.placed and g.sw.state == "idle"
    assert [s[0] for s in g.rows.sent] == [g.rows.OP_LEND, g.rows.OP_RETURN]


def test_131_the_placement_is_two_halves_and_the_arm_may_go_out_between_them(monkeypatch):
    """Z1C42: "arm 1177 | armwait 617" -- the stage cards built their stage (pool table + dense bytes, no expert row) only behind the whole placement."""
    monkeypatch.delenv(LS.ARM_EARLY_ENV, raising=False)
    g = _rig(monkeypatch)
    sw = g.sw
    sw.place_begin()
    (d,) = sw.plan.dense
    assert sw.begun and not sw.placed and sw.out and sw.state == "idle"
    assert g.r.blocks[2].w.view(-1)[d.byte_off: d.byte_off + 20].tolist() == g.src.tolist(), "the dense bytes are written: the stage's build reads them"
    assert sw.plan.pool_of(1), "the pool table is known: the manifest can be written"
    assert g.crossed == [] and torch.equal(g.r.blocks[0].w, g.before[0]), "no expert row is written in the first half"
    assert sw.arm_early_ok()
    sw.place_begin()                                     # asked again at the next event: nothing twice
    assert [s[0] for s in g.rows.sent] == [g.rows.OP_LEND]
    sw.place_finish()
    assert sw.placed and sw.state == "active" and not sw.arm_early_ok()
    for l, e, p_, row in sw.plan.cards[0].pool:
        assert g.r.blocks[p_].w[row].tolist() == [_val(l, e)] * REC
    sw.request_end()
    assert _live_same(g) and not sw.out
    # the switch off, and a stage card that lands experts itself: the whole placement before the ARM
    monkeypatch.setenv(LS.ARM_EARLY_ENV, "0")
    g = _rig(monkeypatch)
    g.sw.place_begin()
    assert not g.sw.arm_early_ok()
    g.sw.place_finish()
    g.sw.request_end()
    monkeypatch.delenv(LS.ARM_EARLY_ENV)
    g = _rig(monkeypatch)
    g.sw.place_begin()
    g.sw.plan.cards[0].stream = [(1, 3)]
    assert not g.sw.arm_early_ok()
    g.sw.place_finish()
    g.sw.request_end()
    # the second half without the first is named; a failure in the first half leaves nothing out
    g = _rig(monkeypatch)
    with pytest.raises(LS.LayerSwapRefused, match="second half without its first"):
        g.sw.place_finish()
    g = _rig(monkeypatch, lend_ok=False)
    with pytest.raises(LS.LayerSwapRefused):
        g.sw.place_begin()
    assert not g.sw.begun and not g.sw.out and _same(g)


def test_a_block_too_large_for_the_card_is_refused_before_anything_is_sent(monkeypatch):
    monkeypatch.setenv(LS.STREAM_ENV, "0")              # (86) with the stream on the rest is landed by the card itself (test_formhp_pf2b_stagestream_1123.py)
    g = _rig(monkeypatch)
    sw = LS.LayerSwap({1: [0, 1]}, g.ing, episode=6)    # two stage layers: 4 experts to place, 2 live rows in the one foreign layer
    with pytest.raises(LB.PoolRefused):
        sw.place()
    assert _same(g) and g.rows.sent == [] and LS.OUT == []


def test_the_builder_takes_the_3080_stages_and_names_a_v100_stage(monkeypatch):
    from flliper.srt import formhp_pf2b_program as P

    g = _rig(monkeypatch)
    st = lambda c, a, b: SimpleNamespace(card=c, l0=a, l1=b)  # noqa: E731
    names = {r: c for c, r in P.RANKS.items()}
    sw = LS.build(SimpleNamespace(stages=[st(names[1], 1, 2), st(names[0], 2, 3)]), None, None, g.ing, episode=3)
    assert isinstance(sw, LS.LayerSwap) and sw.by_card == {1: [1]} and sw.episode == 3
    assert LS.build(SimpleNamespace(stages=[st(names[0], 0, 3)]), None, None, g.ing) is None
    ext = sorted(P.EXTERNAL_CARDS)
    if ext:
        # (146) a V100 stage is the card's own business (its pool is placed by the member at the ARM): without a 3080 stage beside it the
        # layer-bound swap has nothing of its own -- named; switched off (LB_V100_STAGE=0): refused as before
        with pytest.raises(LB.PoolRefused) as ei:
            LS.build(SimpleNamespace(stages=[st(ext[0], 0, 1), st(names[0], 1, 3)]), None, None, g.ing)
        assert "without a 3080 stage" in str(ei.value)
        monkeypatch.setenv(LS.V100_STAGE_ENV, "0")
        with pytest.raises(LB.PoolRefused) as ei:
            LS.build(SimpleNamespace(stages=[st(ext[0], 0, 1), st(names[1], 1, 2), st(names[0], 2, 3)]), None, None, g.ing)
        assert "is not built" in str(ei.value)
        monkeypatch.delenv(LS.V100_STAGE_ENV)
        sw2 = LS.build(SimpleNamespace(stages=[st(names[0], 0, 1), st(ext[0], 1, 2), st(names[1], 2, 3)]), None, None, g.ing, episode=4)
        assert sw2.by_card == {1: [2]} and sw2.v100_stages == {int(P.RANKS[ext[0]]): [1]}


def _plan(segs):
    from flliper.srt import formhp_pf2b_stages as ST

    fam = ST.families(48)
    stages = [ST.Stage(c, a, b, sum(1 for x in range(a, b) if fam[x])) for c, a, b in segs]
    return ST.StagePlan(verdict="stages", reason="", width=4096, micro_batches=4, stages=stages, steady_ms=1.0, wall_ms=1.0, pf2a_ms=2.0, tokens=16384, prefix0=0,
                        bound="", swap_mib={}, need_mib={}, limit_mib={}, vram_ok=True, src="test")


def _segs(plan):
    return [(s.card, s.l0, s.l1) for s in plan.stages]


def test_the_cut_is_a_setting_the_planners_cut_is_capped_and_the_5090_takes_the_rest(monkeypatch):
    from flliper.srt import formhp_pf2b_program as P

    names = {r: c for c, r in P.RANKS.items()}
    h, a, b = names[0], names[1], names[2]
    monkeypatch.delenv(LS.CUT_ENV, raising=False)
    monkeypatch.delenv(LS.MAX_LAYERS_ENV, raising=False)
    p = _plan([(b, 0, 12), (a, 12, 25), (h, 25, 48)])                 # the planner's cut of 16.11.: 12 / 13 / 23
    q, note = LS.recut(p)
    # (25) the 5090 comes FIRST (the PLE layer 1 stays on it; the pass runner overlaps it with the partner cards only then), the partners keep their order
    assert _segs(q) == [(h, 0, 30), (b, 30, 39), (a, 39, 48)] and "cap 9" in note and "the 5090 first" in note
    assert [s.attn for s in q.stages] == [7, 2, 3], "the attention layers of each new range (id % 4 == 3)"
    q, note = LS.recut(_plan([(b, 0, 8), (a, 8, 16), (h, 16, 48)]))
    assert _segs(q) == [(h, 0, 32), (b, 32, 40), (a, 40, 48)] and note, "a cut inside the cap keeps its sizes, the 5090 moves to the front"
    assert LS.recut(_plan([(h, 0, 32), (b, 32, 40), (a, 40, 48)]))[1] == "", "the 5090 first and inside the cap: the planner's plan as it is"
    monkeypatch.setenv(LS.CUT_ENV, f"{a}:6,{b}:9")
    q, note = LS.recut(p)
    assert _segs(q) == [(h, 0, 33), (b, 33, 42), (a, 42, 48)] and LS.CUT_ENV in note
    q, _ = LS.recut(_plan([(a, 0, 12), (h, 12, 36), (b, 36, 48)]))    # the 5090 in the middle: to the front, the partners in the planner's order
    assert _segs(q) == [(h, 0, 33), (a, 33, 39), (b, 39, 48)]
    for s in q.stages[1:]:
        assert 1 not in range(int(s.l0), int(s.l1)), "no partner card holds the PLE layer"
    monkeypatch.setenv(LS.CUT_ENV, f"{a}:30,{b}:18")
    with pytest.raises(LB.PoolRefused):
        LS.recut(p)
    assert LS.recut(_plan([(h, 0, 48)]))[1] == ""


def test_the_put_back_follows_the_tables_of_its_own_moment(monkeypatch):
    """A table change during the episode (the cascade should be held; if it was not): a pool row whose expert left gets nothing, a pool row with ANOTHER expert gets
    that one, and an expert that moved INTO a free row of a lent layer is restored too (the stage's memory covered the whole layer)."""
    g = _rig(monkeypatch)
    g.sw.place()
    tier, slot = g.ing["live_map"].host_tables()
    cp = g.sw.plan.cards[0]
    (pl, r0), (_pl, r1) = sorted({(p, r) for _l, _e, p, r in cp.pool})
    e0 = next(e for e in range(E) if tier[pl, e] == ME and slot[pl, e] == r0)
    tier[pl, e0], slot[pl, e0] = HOST, 7                    # the expert of pool row r0 left the card
    tier[2, 3], slot[2, 3] = ME, 2                           # an expert moved into free row 2 of the lent layer 2
    items, drift = g.sw._back_items(cp)
    assert drift == 2 and (pl, e0, pl, r0) not in items and not any(i[0] == pl and i[3] == r0 for i in items)
    assert (2, 3, 2, 2) in items and sum(1 for i in items if i[0] == 2) == 3
    g.sw.request_end()
    assert g.r.blocks[2].w[2].tolist() == [_val(2, 3)] * REC and g.r.blocks[pl].w[r1].tolist() == g.before[pl][r1].tolist()
    assert LS.STATS.get("back_drift", 0) >= 2


def test_a_published_switch_inside_a_prefill_is_nudged_by_the_idle_ring(monkeypatch):
    """(23) device Z1B47: 'BUFSWAP-WAIT ... 0 group(s) in flight and 1 published' at every forward of a prefill -- the published switch waits for a decode round
    head. The hold tells the partner cards IDLE (they apply its record) and BUSY again; a group still in FLIGHT is not nudged (its loads are still writing)."""
    from types import SimpleNamespace as NS

    from flliper.srt import formhp_peerwake as PW
    from flliper.srt import formhp_pf2b_swapbuild as SB

    rung = []
    monkeypatch.setattr(PW, "ring_idle", lambda: rung.append("idle"))
    monkeypatch.setattr(PW, "ring_busy", lambda: rung.append("busy"))
    monkeypatch.setenv(SB.BUFSWAP_CLEAR_ENV, "1")

    def bx(flights, switched):
        return NS(flights=list(flights), switched=list(switched), hold_for_pf2b=lambda on, why="": None,
                  idle_for_pf2b=lambda: not flights and not switched)

    assert SB.bufswap_hold(NS(_bufswap=bx([], []))) is None and rung == []
    why = SB.bufswap_hold(NS(_bufswap=bx([], ["g1"])))
    assert why and "1 published" in why and rung == ["idle", "busy"]
    del rung[:]
    why = SB.bufswap_hold(NS(_bufswap=bx(["f1"], ["g1"])))
    assert why and rung == [], "a group in flight is not nudged"


def test_a_cut_that_gives_a_partner_card_the_ple_layer_is_refused_by_name(monkeypatch):
    """(25) the stage service has no PLE port: a plan whose 5090 segment does not cover the PLE layers is refused before anything is placed."""
    from flliper.srt import formhp_pf2b_stages as ST

    h, a, b = "5090", "3080a", "3080b"
    monkeypatch.delenv(LS.CUT_ENV, raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_PLE_LAYERS", raising=False)
    monkeypatch.setattr(ST, "PLE_LAYERS", frozenset({31}))
    with pytest.raises(LB.PoolRefused, match="PLE"):
        LS.recut(_plan([(b, 0, 12), (a, 12, 25), (h, 25, 48)]))        # -> 5090 0-29, 3080b 30-38 would hold layer 31
    monkeypatch.setattr(ST, "PLE_LAYERS", frozenset({1}))
    q, _ = LS.recut(_plan([(b, 0, 12), (a, 12, 25), (h, 25, 48)]))
    assert _segs(q)[0] == (h, 0, 30)


def test_146_the_cut_orders_the_stage_cards_and_names_v100_stages(monkeypatch):
    """(146) FLLIPER_FORMHP_PF2B_LB_CUT is the whole cut of the partner cards: sizes AND order behind the 5090, V100 stage cards included (the
    planner's forced plans are three-card plans). A V100 range holds GDN layers only (QSA = layers 3, 7, ..., 47)."""
    from flliper.srt import formhp_pf2b_stages as ST

    h, a, b = "5090", "3080a", "3080b"
    va, vb = sorted(c for c in ST.V100_CARDS)[:2]
    p = _plan([(h, 0, 30), (a, 30, 39), (b, 39, 48)])
    monkeypatch.setenv(LS.CUT_ENV, f"{vb}:2,{a}:9,{va}:3,{b}:9")
    q, note = LS.recut(p)
    got = [(s.card, int(s.l0), int(s.l1)) for s in q.stages]
    assert got == [(h, 0, 25), (vb, 25, 27), (a, 27, 36), (va, 36, 39), (b, 39, 48)], got
    assert "->" in note and vb in note
    fam = ST.families(48)
    assert not any(fam[x] for x in range(25, 27)) and not any(fam[x] for x in range(36, 39)), "the V100 ranges are GDN runs"
    # (218) the same sizes in the planner's order give a V100 the attention layer 47: allowed by default
    # (Z1D22: the old default refused every episode of a cut with an attention layer on a V100) -- refused by name only with the switch at 0
    monkeypatch.setenv(LS.CUT_ENV, f"{a}:9,{b}:9,{va}:3,{vb}:2")
    monkeypatch.delenv(LS.V100_QSA_ENV, raising=False)
    q, _ = LS.recut(p)
    assert [s.card for s in q.stages] == [h, a, b, va, vb] and any(fam[x] for x in range(int(q.stages[-1].l0), int(q.stages[-1].l1)))
    assert LS.v100_qsa_on(), "the default excludes attention layers from a V100 again"
    monkeypatch.setenv(LS.V100_QSA_ENV, "0")
    with pytest.raises(LS.LB.PoolRefused) as ei:
        LS.recut(p)
    assert "QSA" in str(ei.value) and LS.V100_QSA_ENV in str(ei.value)
    monkeypatch.delenv(LS.V100_QSA_ENV)
    # without V100 entries nothing changes for the three-card cut (the order of the entries is the planner's here)
    monkeypatch.setenv(LS.CUT_ENV, f"{a}:9,{b}:9")
    assert LS.recut(p)[1] == ""
    monkeypatch.setenv(LS.CUT_ENV, f"{b}:9,{a}:9")
    assert LS.recut(p)[1] == "", "a pure 3080 cut keeps the planner's order (only a cut that names a V100 binds the order)"


def test_146_the_swap_takes_v100_stages_without_planning_anything_for_them(monkeypatch):
    from flliper.srt import formhp_pf2b_program as P
    from flliper.srt import formhp_pf2b_stages as ST

    va = sorted(c for c in ST.V100_CARDS)[0]
    made = {}

    class _Swap:
        def __init__(self, by_card, ing, episode=0):
            made["by_card"] = dict(by_card)
            self.v100_stages = {}

    monkeypatch.setattr(LS, "LayerSwap", _Swap)
    ing = {"tp_world": 3, "tiers": {1: 1, 2: 2}}
    p = _plan([("5090", 0, 27), ("3080a", 27, 36), (va, 36, 39), ("3080b", 39, 48)])
    sw = LS.build(p, None, None, ing, episode=3)
    assert made["by_card"] == {1: list(range(27, 36)), 2: list(range(39, 48))}, "only the 3080 stages are the swap's"
    assert sw.v100_stages == {int(P.RANKS[va]): [36, 37, 38]} and sw.host_layers == list(range(0, 27))
    monkeypatch.setenv(LS.V100_STAGE_ENV, "0")
    with pytest.raises(LS.LB.PoolRefused):
        LS.build(p, None, None, ing, episode=3)
    monkeypatch.delenv(LS.V100_STAGE_ENV)
    with pytest.raises(LS.LB.PoolRefused) as ei:
        LS.build(_plan([("5090", 0, 45), (va, 45, 47)]), None, None, ing, episode=3)
    assert "without a 3080 stage" in str(ei.value)


def test_147_a_v100_stage_of_the_layer_bound_swap_gets_its_weight_jobs(monkeypatch):
    """(147) the dense weights of a V100 stage's layers travel as in the multi-sender form (v100_jobs -> the executor's phase "v100w"); nothing
    else of the V100 stage is the swap's."""
    from flliper.srt import formhp_pf2b_lbpool as LBP
    from flliper.srt import formhp_pf2b_program as P
    from flliper.srt import formhp_pf2b_stages as ST
    from flliper.srt import formhp_pf2b_swapbuild as SB

    va = sorted(c for c in ST.V100_CARDS)[0]
    asked = []
    monkeypatch.setattr(LBP, "on", lambda: True)
    monkeypatch.setattr(SB, "bufswap_hold", lambda drv: None)
    monkeypatch.setattr(SB, "_need", lambda k: None)
    monkeypatch.setattr(SB, "v100_jobs", lambda segs: asked.append(list(segs)) or ["job-a"])
    stub = SimpleNamespace(by_card={1: [27, 28], 2: [39, 40]}, v100_stages={int(P.RANKS[va]): [36, 37, 38]}, v100_jobs=[])
    monkeypatch.setattr(LS, "build", lambda plan, booking, mr, ing: stub)
    plan = SimpleNamespace(stages=[SimpleNamespace(card="5090", l0=0, l1=27), SimpleNamespace(card="3080a", l0=27, l1=29)])
    sw = SB.build(plan, None, None)
    assert sw is stub and asked == [[(va, 36, 39)]] and sw.v100_jobs == ["job-a"]
    asked.clear()
    stub2 = SimpleNamespace(by_card={1: [27]}, v100_stages={}, v100_jobs=[])
    monkeypatch.setattr(LS, "build", lambda plan, booking, mr, ing: stub2)
    assert SB.build(plan, None, None) is stub2 and asked == [] and stub2.v100_jobs == []


def test_the_cut_adds_a_v100_only_to_an_episode_it_can_serve_and_at_its_boot_width(monkeypatch):
    """(206) Z1D06 206k: the planner had dropped both V100 by name ("its boot pools hold 139264 per request"), the cut put them back -> three
    ARM NACKs, the card excluded for the boot. Z1D08 125k: a FORCED three-card plan priced at width 4096, the cut added the V100 -> "hand-off
    inbox layout differs". A card left out by name stays out; a boot-captured V100 the cut adds sets the episode's width."""
    from flliper.srt import formhp_pf2b_stages as ST

    h, a, b = "5090", "3080a", "3080b"
    va, vb = sorted(c for c in ST.V100_CARDS)[:2]
    monkeypatch.setenv(LS.CUT_ENV, f"{vb}:1,{a}:9,{va}:3,{b}:9")
    try:
        # 1. no boot capture known: the width stays the plan's (the pure form of before)
        p = _plan([(h, 0, 30), (a, 30, 39), (b, 39, 48)])
        q, note = LS.recut(p)
        assert [(s.card, int(s.l0), int(s.l1)) for s in q.stages] == [(h, 0, 26), (vb, 26, 27), (a, 27, 36), (va, 36, 39), (b, 39, 48)]
        assert q.width == 4096 and "width" not in note
        # 2. the V100 are boot-captured at 2048: the cut that adds them sets the width (and says so)
        ST.set_boot_ranges({va: (36, 39), vb: (26, 27)})
        ST.set_boot_width(2048)
        ST.set_boot_caps({va: (4, 270336), vb: (4, 270336)})
        q, note = LS.recut(p)
        assert q.width == 2048 and "width 4096 -> 2048" in note and q.micro_batches == 8
        assert [(s.card, int(s.l0), int(s.l1)) for s in q.stages] == [(h, 0, 26), (vb, 26, 27), (a, 27, 36), (va, 36, 39), (b, 39, 48)]
        # 3. the planner left one V100 out by name: it stays out, the 5090 takes its layer, the ranges behind do not move
        p2 = dataclasses.replace(p, dropped={vb: "the episode ends at 206478 tokens, its boot pools hold 139264 per request"})
        q, note = LS.recut(p2)
        assert [(s.card, int(s.l0), int(s.l1)) for s in q.stages] == [(h, 0, 27), (a, 27, 36), (va, 36, 39), (b, 39, 48)]
        assert f"left out of the cut: {vb} (the episode ends at 206478" in note and q.width == 2048
        # 3b. (206b) Z1D10: a forced THREE-card plan names every V100 "not in FLLIPER_FORMHP_PF2B_STAGE_CARDS" -- that is the case the
        # cut's entries exist for: both are added (every episode of that boot ran with three cards)
        p2b = dataclasses.replace(p, dropped={va: f"not in {ST.STAGE_CARDS_ENV}", vb: f"not in {ST.STAGE_CARDS_ENV}"})
        q, note = LS.recut(p2b)
        assert [(s.card, int(s.l0), int(s.l1)) for s in q.stages] == [(h, 0, 26), (vb, 26, 27), (a, 27, 36), (va, 36, 39), (b, 39, 48)]
        assert "left out" not in note and q.width == 2048
        # 4. a forced plan names nothing: the boot pools are asked here (an episode past them / with more requests than their slots)
        ST.set_boot_caps({va: (4, 139264), vb: (4, 139264)})
        p3 = dataclasses.replace(p, tokens=206478)
        q, note = LS.recut(p3)
        assert [(s.card, int(s.l0), int(s.l1)) for s in q.stages] == [(h, 0, 30), (a, 30, 39), (b, 39, 48)]
        assert "boot pools hold 139264" in note and q.width == 4096, "no V100 in the cut: the plan's width stands"
        ST.set_boot_caps({va: (4, 270336), vb: (4, 270336)})
        q, note = LS.recut(p, requests=5)
        assert [s.card for s in q.stages] == [h, a, b] and "5 requests" in note
    finally:
        ST.set_boot_ranges(None)
        ST.set_boot_width(None)
        ST.set_boot_caps(None)


def test_214_a_stage_card_books_what_the_blocks_behind_the_host_keep_live(monkeypatch):
    """(214) Z1D18, the first boot with the chain's depth ((213)): 'VRAMLEDGER OOM rank=2 ... tried 162 MiB with 3 MiB free ... open
    scopes={}' on the last stage card in the 206k episodes -- what a block sends home stays in the stage pool until the host collects it,
    and the host is now three blocks behind. Booked beside work_mib, per block behind beyond the first; the three-card form books nothing."""
    monkeypatch.delenv(LS.CHAIN_SIDE_MIB_ENV, raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_COLLECT_BEHIND", raising=False)
    assert LS.chain_work_mib(2) == 0.0 and LS.chain_work_mib(1) == 0.0 and LS.chain_work_mib(0) == 0.0
    assert LS.chain_work_mib(4) == 352.0 and LS.chain_work_mib(3) == 176.0
    monkeypatch.setenv(LS.CHAIN_SIDE_MIB_ENV, "200")
    assert LS.chain_work_mib(4) == 400.0
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_COLLECT_BEHIND", "1")      # the order of before: one block behind, nothing more to book
    assert LS.chain_work_mib(4) == 0.0
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_COLLECT_BEHIND", "4")
    assert LS.chain_work_mib(2) == 600.0
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_COLLECT_BEHIND", "5")      # (253) held at 4: the chain stands with 5 (Z1D49)
    assert LS.chain_work_mib(2) == 600.0


def test_260_a_plan_with_several_segments_a_card_gets_the_cut_like_any_other(monkeypatch):
    """Z1D56 (d6247c60cd), the first unforced 206k episode: "plan episode: verdict=stages ... stages=5090[0,26)v100b[26,27)5090[27,28)
    3080a[28,36)v100a[36,39)5090[39,40)3080b[40,48)" -- three 5090 segments, so ``recut`` ("a plan without ONE 5090 stage is left as it is") returned
    it uncut; the chain stood on Z1D54 / Z1D55 and is refused by (259) since. The forced episodes of the same boot ran the cut's chain."""
    from flliper.srt import formhp_pf2b_exec as EX
    from flliper.srt import formhp_pf2b_program as P

    names = {r: c for c, r in P.RANKS.items()}
    h, a, b, va, vb = names[0], names[1], names[2], names[3], names[4]
    monkeypatch.delenv(LS.MAX_LAYERS_ENV, raising=False)
    monkeypatch.setenv(LS.CUT_ENV, f"{vb}:1,{a}:9,{va}:3,{b}:9")
    p = _plan([(h, 0, 26), (vb, 26, 27), (h, 27, 28), (a, 28, 36), (va, 36, 39), (h, 39, 40), (b, 40, 48)])
    assert EX.v100_chain_refusal(p) is not None                       # as planned it is the chain (259) refuses
    q, note = LS.recut(p)
    assert _segs(q) == [(h, 0, 26), (vb, 26, 27), (a, 27, 36), (va, 36, 39), (b, 39, 48)]      # the cut's chain: the forced episodes' one
    assert "the planner's 7 segments of 5 cards are one stage a card for the cut" in note and LS.CUT_ENV in note
    assert EX.v100_chain_refusal(q) is None
    # the planner's other five-card form (a 3080 with two segments in front): the same chain
    p2 = _plan([(a, 0, 3), (h, 3, 24), (b, 24, 26), (vb, 26, 27), (h, 27, 28), (a, 28, 36), (va, 36, 39), (h, 39, 40), (b, 40, 48)])
    assert _segs(LS.recut(p2)[0]) == _segs(q)
    # one stage a card: nothing is merged, the note says nothing of it
    q3, note3 = LS.recut(_plan([(a, 0, 9), (b, 9, 18), (h, 18, 48)]))
    assert "one stage a card" not in note3 and _segs(q3)[0][0] == h


def test_263_a_v100_off_its_boot_range_is_left_out_and_a_card_the_episode_lost_does_not_come_back(monkeypatch):
    """Z1D55 (42241b544b), chain g25y: "DEGRADE episode: no stage is rejected for lack of room -- re-planning WITHOUT v100a (booking
    refused: card 3: household refused 7849 MiB (room ceiling 5882 MiB ...)", then "episode=9 READY stages=3080b:[0,3),5090:[3,26),v100b:[26,28),
    3080a:[28,39),5090:[39,40),3080b:[40,48)" (the degraded plan went through the cut unchanged, (260)) and "card=3080b episode=9 pass 0: AttributeError:
    'StageReqPool' object has no attribute 'get_ngram_context'" -- the server ended. With (260) alone the cut would name v100a again (the same booking,
    refused again) and, without it, lay v100b on layers 31-32 where its boot capture is for 26-27."""
    import types

    from flliper.srt import formhp_pf2b_exec as EX
    from flliper.srt import formhp_pf2b_program as P
    from flliper.srt import formhp_pf2b_stages as ST

    names = {r: c for c, r in P.RANKS.items()}
    h, a, b, va, vb = names[0], names[1], names[2], names[3], names[4]
    monkeypatch.delenv(LS.MAX_LAYERS_ENV, raising=False)
    old = dict(ST.boot_ranges())
    try:
        ST.set_boot_ranges({vb: (26, 28), va: (36, 41)})
        monkeypatch.setenv(LS.CUT_ENV, f"{vb}:2,{a}:8,{va}:5,{b}:7")                       # g25y
        q, _ = LS.recut(_plan([(a, 0, 10), (b, 10, 19), (h, 19, 48)]))
        assert _segs(q) == [(h, 0, 26), (vb, 26, 28), (a, 28, 36), (va, 36, 41), (b, 41, 48)], "the whole chain: every V100 on its boot range, nothing left out"
        p9 = _plan([(b, 0, 3), (h, 3, 26), (vb, 26, 28), (a, 28, 39), (h, 39, 40), (b, 40, 48)])      # episode 9's degraded plan
        assert (va, 36, 41) in _segs(LS.recut(p9)[0]), "the cut alone names v100a again: the episode must say what it lost"
        gone = EX._cut_without(types.SimpleNamespace(degrade_log=[([va], "booking refused: card 3: household refused 7849 MiB")], v100_dropped=None))
        assert set(gone) == {va} and "re-planned without it (booking refused: card 3" in gone[va]
        q, note = LS.recut(p9, without=gone)
        assert _segs(q) == [(h, 0, 33), (a, 33, 41), (b, 41, 48)], "v100a stays out, v100b cannot keep 26-27 without it: the three-card chain, the 5090 first"
        assert f"{va} (this episode was re-planned without it" in note
        assert f"{vb} (this cut would give it layers 31-32, its boot capture is for 26-27 only)" in note
        assert EX.v100_chain_refusal(q) is None
        # g25t without v100b: v100a keeps its range, the chain keeps it
        ST.set_boot_ranges({vb: (26, 27), va: (36, 39)})
        monkeypatch.setenv(LS.CUT_ENV, f"{vb}:1,{a}:9,{va}:3,{b}:9")
        q, note = LS.recut(_plan([(a, 0, 10), (b, 10, 19), (h, 19, 48)]), without={vb: "gone"})
        assert _segs(q) == [(h, 0, 27), (a, 27, 36), (va, 36, 39), (b, 39, 48)] and f"{vb} (gone)" in note
        # ... and without v100a the 5090 in front of v100b grows to 29 layers: v100b cannot keep layer 26 either -- the three-card chain
        q, note = LS.recut(_plan([(a, 0, 10), (b, 10, 19), (h, 19, 48)]), without={va: "gone"})
        assert _segs(q) == [(h, 0, 30), (a, 30, 39), (b, 39, 48)], _segs(q)
        assert f"{vb} (this cut would give it layers 29-29, its boot capture is for 26-26 only)" in note
        # a V100 dropped at the booking took the plan without a V100 stage: every V100 is gone for the cut
        assert set(EX._cut_without(types.SimpleNamespace(degrade_log=[], v100_dropped={va: 1234.0}))) == {va, vb}
        assert EX._cut_without(types.SimpleNamespace()) == {} and EX._cut_without(None) == {}
    finally:
        ST.set_boot_ranges(old)


# ---------------------------------------------------------------------------------------------------------------------- (273) the put-back's read-ahead
class _AheadStore:
    """The ring's face :meth:`LayerSwap.back_ahead` reads: what is in it (``lru``), what it keeps, the reads it was asked for."""

    def __init__(self, inside=(), keep=()):
        import threading

        self.lock, self.lru, self.keep = threading.Lock(), {k: i for i, k in enumerate(inside)}, frozenset(keep)
        self.asked, self.keeps = [], []

    def has(self, l, e):
        return True

    def set_keep(self, keys):
        self.keep = frozenset(keys)
        self.keeps.append(self.keep)

    def prefetch(self, keys, limit=None):
        self.asked.append((list(keys), limit))
        return len(keys)


def test_273_the_put_backs_records_are_known_before_it_and_read_ahead(monkeypatch):
    """Z1D64 (470320cf92): "BACK(episode end) card=rank1 rows=3122 mib=8232.4 wall_ms=1651.3 gib_s=4.87" -- the put-back read its
    records out of the form file (four O_DIRECT readers) while the placement's fill, read ahead, ran at 6.3-9.8 GiB/s a card."""
    g = _rig(monkeypatch)
    sw = g.sw
    assert sw.back_keys() == [] and sw.back_ahead() == (0, 0, 0), "nothing is out: nothing to read ahead"
    sw.place()
    cp = sw.plan.cards[0]
    want, _drift = sw._back_items(cp)                                            # what the put-back asks of the ring (no row comes home card -> card here)
    keys = sw.back_keys()
    assert keys == [(l, e) for l, e, _dl, _dr in want] and len(keys) >= 2
    # a row that comes home card -> card is not read ahead: the stage cards' exchange where the placement's was acked
    cp.peer = [(want[0][0], want[0][1], 0, 0, cp.card, want[0][3])]
    sw.peer_done = {int(cp.card): True}
    assert sw.back_keys() == keys[1:]
    sw.peer_done = {int(cp.card): False}
    assert sw.back_keys() == keys
    cp.peer = []
    # ... and the 5090's takes that are still out
    sw.host_taken = [SimpleNamespace(card=cp.card, layer=want[1][0], row=want[1][3])]
    assert sw.back_keys() == [k for i, k in enumerate(keys) if i != 1]
    sw.host_taken = []
    # the read-ahead: what the ring holds is not read again, the episode's keys leave the ring's keep, the reads are exactly the missing ones
    mine = {(9, 9), (9, 8)}
    st = _AheadStore(inside=[keys[0]], keep=mine | {(7, 7)})
    g.ing["store"] = st
    assert sw.back_ahead(mine) == (len(keys), 1, len(keys) - 1)
    assert st.keep == frozenset({(7, 7)}) and st.asked == [(keys[1:], len(keys) - 1)]
    assert (sw.clock["back_ahead"], sw.clock["back_ahead_present"], sw.clock["back_ahead_started"]) == (len(keys), 1, len(keys) - 1)
    # a ring without the background read (the stand-in of the other tests): counted, nothing asked, nothing raised
    g.ing["store"] = PT._Store()
    assert sw.back_ahead(mine)[0] == len(keys)
    sw.request_end()
    assert _live_same(g) and sw.back_keys() == []
