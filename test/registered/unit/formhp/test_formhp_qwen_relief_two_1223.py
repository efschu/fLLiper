"""qwen-uebertrag-1223 (q18): a partner card loads the next layer's relieved experts WHILE it computes this layer's.

Device, 23.12.2026 (boot 9a82c284cd, 14 336 rows a pass, both V100s sit out, the card clock of the 3080s): 1 750 of 2 170 ms of each 3080 are its own, 820 - 950 of them in the
relieved experts. Their compute is ~150 ms (0.45 M pairs; 2.1 M pairs of its own experts take 715 ms): the rest is the compute stream standing before 8 GB that may only land once the window
before has left the block.

The REAL partner side (and the WP11 rig with the real host side):
  * two shares side by side: the next one lands before the window's last sub-chunk, in every layer but the last; the sum is the unrelieved one, bit for bit;
  * a block with room for one share works as before, so does the switch;
  * a share loaded ahead whose row changed is loaded again, beside the stale one;
  * on the card a landing waits for the readers of the slots it takes over and for nobody else;
  * counter-check: a share that lands over the one being computed gives a wrong sum.
"""

from __future__ import annotations

import pytest
import torch

import formhp_wp11_kit as kit
import test_formhp_pf_relief_1121 as rt
import test_formhp_pfovl_1026 as ovl
import test_formhp_qwen_relief_wavefront_1223 as q9
from flliper.srt.layers.moe import formhp_pf_relief as pr
from flliper.test.ci.ci_register import register_cpu_ci
from test_formhp_qwen_relief_wavefront_1223 import rigs  # noqa: F401 -- the fixture

register_cpu_ci(est_time=30, suite="stage-a-test-cpu")

L, SHARE = kit.L, q9.N_SLOW + q9.N_CPU          # one partner card computes every relieved expert of a layer in this rig
T, CUTS = 40, [16]


def _rig(rigs, slots):  # noqa: F811
    """The rig with a block of ``slots`` slots at the partner card; what it lands and computes is noted in order."""
    r = rigs()
    r.rp.slots, r.rp.lander = slots, rt._Lander(slots)
    log = r.log = []
    land, tier = r.rp.lander.land, r.rp.tier_fn

    def landed(recs, codec, first=0):
        log.append(("land", int(recs[0][0]), first, first + len(recs)))
        return land(recs, codec, first)

    def computed(block, h, s, w):
        used = sorted({int(x) for x in s[s >= 0].tolist()})
        log.append(("compute", block[used[0]][0] if used else None, used[0] if used else None))
        return tier(block, h, s, w)

    r.rp.lander.land, r.rp.tier_fn = landed, computed
    return r


@pytest.mark.parametrize("wave", [True, False])
@pytest.mark.parametrize("slots", [2 * SHARE, 2 * SHARE + 3, 3 * SHARE])
def test_the_next_share_lands_beside_the_one_being_computed(rigs, wave, slots):  # noqa: F811
    toy, x, want = q9._reference(rigs, T)
    r = _rig(rigs, slots)
    for n in (1, 2):
        r.log.clear()
        y = q9._wave(r, toy, x, CUTS) if wave else ovl.sequential(r, toy, x, [0])[0]
        assert torch.equal(y, want) and not r.errors
        lands = {e[1]: i for i, e in enumerate(r.log) if e[0] == "land"}
        last = {e[1]: i for i, e in enumerate(r.log) if e[0] == "compute" and e[1] is not None}
        assert sorted(lands) == list(range(L)) and all(lands[k + 1] < last[k] for k in range(L - 1))        # before the window's last sub-chunk
        assert r.rp.stats["beside"] == r.rp.stats["ahead"] == n * (L - 1)
        spans = [e[2:4] for e in r.log if e[0] == "land"]
        assert all(b[0] >= a[1] or a[0] >= b[1] for a, b in zip(spans, spans[1:]))
    assert f"beside={2 * (L - 1)} " in r.rp.line()


@pytest.mark.parametrize("how", ["one share fits", "switch"])
def test_a_small_block_and_the_switch_load_one_after_the_other(rigs, monkeypatch, how):  # noqa: F811
    from flliper.srt import formhp_pf2b_switches as sw

    toy, x, want = q9._reference(rigs, T)
    r = _rig(rigs, 2 * SHARE - 1 if how == "one share fits" else 2 * SHARE)
    if how == "switch":
        assert pr.ENV_TWO in sw.NAMES
        monkeypatch.setenv(pr.ENV_TWO, "0")
    assert torch.equal(q9._wave(r, toy, x, CUTS), want)
    assert r.rp.stats["beside"] == 0 and r.rp.stats["ahead"] == L - 1 and r.rp.stats["windows"] == L
    if how == "switch":
        monkeypatch.delenv(pr.ENV_TWO)
        assert torch.equal(q9._wave(r, toy, x, CUTS), want) and r.rp.stats["beside"] == L - 1


def _peer(slots, rows=6):
    """A partner side alone: a table the test writes, a ring whose records are the bytes (layer, expert)."""
    st = rt._Store()
    table = pr.ReliefTable.create(None, L, 12, stride=2, rec_bytes=2, ring_bytes=int(st.ring.t.numel()), peer_slots_=slots, main_bytes=int(st.ring.t.numel()))
    p = pr.PfReliefPeer(1, "cpu", lambda _l: None, "", layers_per_round=L, n_experts=kit.E, sub_chunk_rows=8, tier_fn=lambda b, h, s, w: torch.zeros(h.shape[0], h.shape[1]),
                        lander=rt._Lander(slots), slots=slots, attach=lambda _p: (table, st.ring.t, st.ring.t))
    p.paths = {"tab": "t", "ring": "r"}
    assert p.tick()

    def row(layer, experts, armed=True, round_no=1):
        q = p._seq(round_no, layer)
        table.write_row(layer, q, round_no, [(int(e), 1, layer * kit.E + int(e)) for e in experts])
        if armed:
            table.arm_row(layer, q)

    return p, row


def _apply(p, st):
    ids = torch.zeros((2, kit.K), dtype=torch.int32)
    return p.apply(st, torch.zeros(2, kit.H), ids, torch.zeros(2, kit.K))


def test_a_share_whose_row_changed_is_loaded_again_beside_the_stale_one():
    p, row = _peer(6)
    row(0, [1, 2])
    row(1, [3, 4], armed=False)
    st0 = p.begin(1, 0)
    _apply(p, st0)
    assert p._staged.layer == 1 and (p._staged.first, p._staged.end) == (2, 4) and p.lander.block[0:4] == [(0, 1), (0, 2), (1, 3), (1, 4)]
    row(1, [3, 5])                                                # the tier map moved before the window came
    p.end_window(1, 0)
    st1 = p.begin(1, 1)
    assert st1.experts == (3, 5) and (st1.first, st1.end) == (0, 2) and p.lander.block[0:2] == [(1, 3), (1, 5)]      # window 0 is through: its slots are free again
    assert [int(st1.lut[e]) for e in (3, 5, 4)] == [0, 1, -1]


def test_shares_of_uneven_size_use_the_room_there_is():
    p, row = _peer(6)
    row(0, [1])
    row(1, [2, 3, 4, 5], armed=False)
    st0 = p.begin(1, 0)
    _apply(p, st0)
    assert (p._staged.first, p._staged.end) == (1, 5)             # four beside one
    p.end_window(1, 0)
    row(1, [2, 3, 4, 5])
    row(2, [6, 7], armed=False)
    st1 = p.begin(1, 1)
    assert st1 is p._staged
    _apply(p, st1)
    assert p._staged is st1 and p.stats["beside"] == 1            # one slot in front, one behind: two do not fit beside, they wait for the window's end
    p.end_window(1, 1)
    assert p._staged.layer == 2 and p._staged.first == 0


class _Ev:
    def __init__(self, log):
        self.log, self.name = log, None

    def record(self, stream=None):
        self.name = (stream.name if stream is not None else "?", len(self.log))
        self.log.append(("record", self.name))


class _Stream:
    def __init__(self, name, log):
        self.name, self.log = name, log

    def wait_event(self, ev):
        self.log.append(("wait", self.name, ev.name))


def test_on_the_card_a_landing_waits_only_for_the_readers_of_its_own_slots(monkeypatch):
    p, row = _peer(6)
    log = []
    compute, copy = _Stream("compute", log), _Stream("copy", log)
    p.cuda, p._copy_stream, p.lander.block = True, copy, []
    p._small = lambda t, dev: t
    monkeypatch.setattr(torch.cuda, "Event", lambda *a, **k: _Ev(log))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: compute)

    class _Ctx:
        def __init__(self, _s):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(torch.cuda, "stream", _Ctx)
    for layer, ex in enumerate(([1, 2, 3], [4, 5, 6], [7, 8, 9])):
        row(layer, ex)
    reads, waits = {}, {}
    for layer in range(3):
        n = len(log)
        st = p.begin(1, layer)
        for _ in range(2):
            _apply(p, st)
        reads[layer] = [e[1] for e in log[n:] if e[0] == "record" and e[1][0] == "compute"]
        waits[layer] = [e[2] for e in log[n:] if e[0] == "wait" and e[1] == "copy"]
        p.end_window(1, layer)
    assert waits[0] == []                                          # layer 1 lands beside layer 0's share, which is being computed: nothing to wait for
    assert waits[1] == [reads[0][-1]]                              # layer 2 takes over layer 0's slots: behind its LAST sub-chunk, not behind layer 1's
    assert [e for e in log if e[0] == "wait" and e[1] == "compute"]        # and every sub-chunk still waits for its own share to be there


def test_counter_check_a_share_that_lands_over_the_one_being_computed_gives_a_wrong_sum(rigs, monkeypatch):  # noqa: F811
    # 64 rows: the host sends a request as soon as its slot is free, so the partner is a sub-chunk further when the next share lands. Of 40 rows the ones hit then ask for no relieved expert
    toy, x, want = q9._reference(rigs, 64)
    r = _rig(rigs, 2 * SHARE)
    monkeypatch.setattr(pr.PfReliefPeer, "_place", lambda self, n: (0, True))
    assert not torch.equal(q9._wave(r, toy, x, CUTS), want)
