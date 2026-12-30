"""formhp-pf2b-runner-1108 S1j: a stage episode's VRAM is booked ONLY through the card's household (formhp_pf2b_book over formhp_vram_haus).

* one ask per stage card, all or nothing; a card without a household or a refused grant -> no episode and every grant already taken returns;
* the 5090's part is an EXTRA the chunk room's own ask carries (host_extra_bytes), never a second pass_start; 0 again after the end;
* the cascade hold (formhp_lendack consumer "pf2b") rides on begin / end, with the episode's own lapse bound (longer than the 8 s default);
* the prefix cells are in the mirror price (V1 KV_IN) and the program's KV_IN waits only before the first QSA layer.
"""

from __future__ import annotations

import types

from flliper.srt import formhp_lendack as LA
from flliper.srt import formhp_pf2b_book as B
from flliper.srt import formhp_pf2b_mirror as MI
from flliper.srt import formhp_pf2b_program as P
from flliper.srt import formhp_vram_haus as VH
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class FakeHaus:
    def __init__(self, ok=True):
        self.ok, self.asks, self.ends = ok, [], []

    def pass_start(self, ask):
        self.asks.append(ask)
        return VH.Grant(ok=self.ok, room_delta_mib=ask.need_mib, room_target_mib=ask.need_mib, from_free_mib=0.0, from_pool_mib=0.0,
                        lend_slots=7, to_partner=7, to_cpu=0, wait="", max_wait_ms=0.0, reason="fits" if self.ok else "min does not fit")

    def pass_end(self, next_admitted, event=-1, why="", room_mib=None):
        self.ends.append(why)


def test_booking_all_or_nothing_and_host_extra():
    hs = {1: FakeHaus(), 2: FakeHaus()}
    drv = types.SimpleNamespace(room_wanted=0.0)
    b = B.begin({1: 3000.0, 2: 2500.0}, 900.0, rows=4096, haus_get=hs.get, cascade=drv, episode_s=20.0)
    assert b.ok and b.lend_slots == {1: 7, 2: 7} and B.host_extra_bytes() == 900 * (1 << 20)
    assert [a.consumer for a in hs[1].asks] == ["pf2b-stage"] and hs[1].asks[0].min_mib == 3000.0
    assert drv.room_wanted > 0 and drv._lendack_bound["pf2b"] == 40.0
    assert LA.defer(drv, "job", clock=lambda: drv.room_wanted + 15.0)          # held past the 8 s default: the episode's own bound
    B.end(b, haus_get=hs.get, cascade=drv)
    assert B.host_extra_bytes() == 0 and drv.room_wanted == 0.0 and hs[1].ends == ["pf2b episode end"]


def test_no_household_or_refusal_books_nothing():
    hs = {1: FakeHaus()}
    b = B.begin({1: 3000.0, 2: 2500.0}, 900.0, rows=4096, haus_get=hs.get)
    assert not b.ok and "card 2: no VRAM household" in b.reason and hs[1].ends == ["pf2b episode not started"]
    assert B.host_extra_bytes() == 0
    hs = {1: FakeHaus(), 2: FakeHaus(ok=False)}
    b = B.begin({1: 3000.0, 2: 2500.0}, 900.0, rows=4096, haus_get=hs.get)
    assert not b.ok and "refused" in b.reason and hs[1].ends and hs[2].ends


def test_prefix_cells_priced_and_kv_in_waits_at_the_first_qsa_layer():
    qsa = [(l % 4) == 3 for l in range(8)]
    m0 = MI.mirror("3080a", 0, 8, qsa, prefix=0, episode_tokens=4096)
    m1 = MI.mirror("3080a", 0, 8, qsa, prefix=32768, episode_tokens=4096)
    assert m1.prefix_cell_bytes == 2 * 32768 * MI.KV_CELL_BYTES and m1.vram_bytes - m0.vram_bytes >= m1.prefix_cell_bytes
    assert m1.writeback_bytes == m0.writeback_bytes                                  # the prefix lives at home: nothing goes back
    prog = P.compose([("5090", 0, 4), ("3080a", 4, 8)], [256, 256], owners=["5090", "3080a"], qsa=qsa,
                     dense_ms=lambda c, l, r, j: 1.0, expert_ms=lambda c, r: 1.0, link_gbps={"5090": 10.0, "3080a": 10.0},
                     prefix_cells=1024)
    ops = prog.ops[("3080a", P.COMPUTE)]
    w = [i for i, o in enumerate(ops) if o.kind == P.WAIT and o.flag.startswith("kv_in:")]
    first_qsa_dense = next(i for i, o in enumerate(ops) if o.kind == P.DENSE and o.layer == 7)
    first_dense = next(i for i, o in enumerate(ops) if o.kind == P.DENSE)
    assert len(w) == 1 and first_dense < w[0] < first_qsa_dense                     # the GDN layers in front run before KV_IN lands
    puts = [o for o in prog.ops[("5090", P.HANDOFF)] if o.flag.startswith("kv_in:")]
    assert puts and puts[0].nbytes == 1024 * 1088 * 1


def test_refusal_cover_caps_the_next_cut():
    """S5a: a refusing household names what the card can give (Grant.covered_mib, up to its plan line); the next episode's cut takes it as
    that card's upper limit (plan(cap_mib)), a later grant clears it."""
    from flliper.srt import formhp_pf2b_stages as S

    class CovG(FakeHaus):
        def pass_start(self, ask):
            self.asks.append(ask)
            return types.SimpleNamespace(ok=False, covered_mib=1500.0, reason="Peer-Leihweg fehlt (S5b)", lend_slots=0, to_partner=0)

    B._COVER.clear()                         # earlier refusals of this module (7x Grant carries covered_mib itself: a refusal caps at it)
    hs = {1: CovG(), 2: FakeHaus()}
    b = B.begin({1: 3000.0, 2: 2500.0}, 0.0, rows=4096, haus_get=hs.get)
    assert not b.ok and B.cover_caps() == {"3080a": 1500.0}
    free = S.plan([13440] * 5, 0)
    capped = S.plan([13440] * 5, 0, cap_mib=B.cover_caps())
    # Decision 11.11.: the cover caps the LIMIT of 3080a, it no longer refuses the plan -- the need above the cap rides on the plan
    # and the episode's booking asks the Hauptverteiler for the room.
    assert capped.verdict == "stages" and capped.limit_mib.get("3080a", 0.0) <= 1500.0 + 1e-6, (capped.verdict, capped.limit_mib)
    assert capped.need_mib.get("3080a", 0.0) > capped.limit_mib.get("3080a", 0.0), capped.need_mib
    assert free.verdict == "stages" and free.need_mib.get("3080a", 0.0) > 1500.0
    hs[1] = FakeHaus()
    assert B.begin({1: 3000.0}, 0.0, rows=4096, haus_get=hs.get).ok and B.cover_caps() == {}
    B.end(B.Booking(False, {}, 0.0, ""), haus_get=hs.get)
