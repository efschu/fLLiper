# SPDX-License-Identifier: Apache-2.0
"""The experts in host RAM are page-locked for a card in ranges when the driver does not take them in one (formhp_peer_cold.register_share).

Starts 42 and 43 of the DeepSeek-V4.1 (27.12.): FORMHP-RAM-SHARE asked for 88.37 GiB in one call, was refused and took no expert for the first card; three seconds later the cold stream had 87.1 GiB of the
same file in 43 ranges. One way for both now: what the driver leaves out are the least used rows of every layer, nobody reads them in place, and one warning says how many GiB they are."""
from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flliper.srt.layers.moe import formhp_cold_stream as CS  # noqa: E402
from flliper.srt.layers.moe import formhp_peer_cold as PC  # noqa: E402
from flliper.srt.layers.moe import formhp_ram_share as RS  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

#: an expert of 3 x 512 bytes begins on a page at every eighth row alone
GU, DOWN, L, R = 1024, 512, 6, 300
PITCH = GU + DOWN


class Driver:
    """Pins ``total`` bytes in all, or nothing larger than ``call`` in one call."""

    def __init__(self, total=1 << 60, call=1 << 60):
        self.total, self.call, self.has, self.asked = total, call, {}, 0

    def register(self, addr, size):
        self.asked += 1
        if size > self.call or sum(self.has.values()) + size > self.total:
            return False
        self.has[int(addr)] = int(size)
        return True

    def unregister(self, addr):
        del self.has[int(addr)]


@pytest.fixture
def share(monkeypatch):
    arenas = {l: [types.SimpleNamespace(gu=np.zeros(GU, np.uint8), down=np.zeros(DOWN, np.uint8)) for _ in range(R - 10 * l)] for l in range(L)}
    monkeypatch.setattr(PC, "layer_geometry", lambda rows: ((GU,), (DOWN,), PITCH))
    monkeypatch.setattr(PC, "n_shared", len)
    monkeypatch.setattr(PC, "TAIL_BYTES", 8 * PITCH)
    monkeypatch.delenv(PC.PAGED_ENV, raising=False)
    monkeypatch.setattr(CS, "SPARE_PIN_BYTES", 40_000)
    sh = PC.create_local(PC.ColdShare.layout_for(arenas))
    for l, (start, n) in sh.regions().items():                                                      # the host has laid the rows out
        at = start + np.arange(n) * PITCH
        sh.offs[l, :n, 0], sh.offs[l, :n, 1] = at, at + GU
    locked = []
    monkeypatch.setattr(CS, "lock_rest", lambda cuts, mlock=None: locked.extend(cuts) or 0)
    sh.locked = locked
    return sh


def _held(sh, d, l, r):
    """Is the row in one registration, whole?"""
    a = sh.base_ptr() + sh.regions()[l][0] + r * PITCH
    return sum(p <= a and a + PITCH <= p + n for p, n in d.has.items()) == 1


def _whole(sh):
    return [(sh.base_ptr(), sh.size)]


def test_one_call_where_the_driver_takes_it(share, caplog):
    d = Driver()
    assert PC.register_share(share, d.register, d.unregister) == [(0, share.size)] and d.asked == 1 and list(d.has.items()) == _whole(share)
    assert share.first_out == {} and share.rows_here().sum() == share.fmt_rows_ok().sum() == sum(n for _s, n in share.regions().values())
    assert PC.register_share(share, d.register, d.unregister) == [(0, share.size)] and d.asked == 1  # whoever comes second finds it done
    assert "NOT REGISTERED" not in caplog.text and not share.locked


@pytest.mark.parametrize("large", [False, True])
def test_the_ranges_cover_the_file_and_no_row_lies_across_two(share, monkeypatch, large):
    monkeypatch.setattr(CS, "_large_arena", lambda size: large)
    monkeypatch.setattr(CS, "SPARE_PIN_BYTES", 0)
    d = Driver(call=share.size - 1)
    got = PC.register_share(share, d.register, d.unregister)
    assert d.asked == len(got) + (0 if large else 1)                                                 # a large one is never asked for whole
    at = 0
    for o, n in sorted(got):
        assert o == at and o % 4096 == 0
        at = o + n
    assert at == share.size and share.first_out == {} and all(_held(share, d, l, r) for l, (_s, n) in share.regions().items() for r in range(n))


@pytest.mark.parametrize("part", [0.97, 0.93, 0.5])
def test_what_the_driver_leaves_out_are_the_last_rows_of_every_layer(share, monkeypatch, caplog, part):
    monkeypatch.setattr(CS, "_large_arena", lambda size: True)
    d = Driver(total=int(share.size * part))
    with caplog.at_level("WARNING"):
        got = PC.register_share(share, d.register, d.unregister)
    ok, free = share.rows_here(), d.total - sum(d.has.values())
    assert free >= 40_000 and {share.base_ptr() + o: n for o, n in got} == d.has                      # .. and room for what else is page-locked
    for l, (_s, n) in share.regions().items():
        held = [_held(share, d, l, r) for r in range(n)]
        k = sum(held)
        assert held == [True] * k + [False] * (n - k) and share.first_out.get(l, n) == k              # the least used ones, and what is said of them is so
        assert ok[l, :n].tolist() == held
        if part > 0.9:
            assert k >= int(0.9 * n) - 8, "the rows in use are never what is left out"
    said = [r.getMessage() for r in caplog.records if "NOT REGISTERED" in r.getMessage()]
    out = share.size - sum(d.has.values())
    assert len(said) == 1 and f"{out / 2**30:.2f} of {share.size / 2**30:.2f} GiB" in said[0] and "refused the next one" in said[0]
    assert sum(n for _p, n in share.locked) == out                                                    # nor may the host page them out


@pytest.mark.parametrize("more", [0, 5_000_000])
def test_what_still_grows_is_left_room_for(share, monkeypatch, more):
    """The driver takes all of it, but the K/V and the states in host RAM come later: as many of the least used rows stay out as they need."""
    from flliper.srt import formhp_registered as REG

    monkeypatch.setattr(CS, "_large_arena", lambda size: True)
    monkeypatch.setattr(REG, "leave", lambda least, coming=0: least + more)
    d = Driver()
    got = PC.register_share(share, d.register, d.unregister)
    out, step = share.size - sum(d.has.values()), max(n for _o, n in got[-3:])
    assert 40_000 + more <= out < 40_000 + more + 2 * step and {share.base_ptr() + o: n for o, n in got} == d.has
    assert all(share.first_out.get(l, n) >= int(0.9 * n) - 8 for l, (_s, n) in share.regions().items()), "none of the rows in use"


def test_a_driver_that_takes_nothing(share, monkeypatch, caplog):
    d = Driver(total=0)
    assert PC.register_share(share, d.register, d.unregister) == [] and not share.rows_here().any()
    with pytest.raises(RuntimeError, match="refused the store"):
        RS._map_rows(share)


def test_both_that_need_it_get_the_same_ranges(share, monkeypatch):
    """The first card's own share comes first, the cold stream behind it registers nothing again and counts what there is."""
    from flliper.srt.layers.moe import formhp_transport as TR

    d = Driver(total=int(share.size * 0.95))
    monkeypatch.setattr(CS, "_large_arena", lambda size: True)
    monkeypatch.setattr(TR, "register_host_range", d.register)
    monkeypatch.setattr(TR, "unregister_host_range", d.unregister)
    monkeypatch.setitem(PC.SHARE, "share", share)
    RS._map_rows(share)
    asked, had = d.asked, dict(d.has)
    rep = CS.pin_cold_arenas({0: [types.SimpleNamespace(_arena=share.keep)]}, register=lambda a, n: pytest.fail("asked again"))
    assert d.asked == asked and d.has == had and rep.failed == 0 and rep.pinned == 1 and rep.pinned_bytes == sum(had.values()) and 1 < rep.pieces < rep.pieces_of
    assert f"pieces={rep.pieces}/{rep.pieces_of}" in rep.line()


def test_rows_meant_to_be_paged_stay_out_as_before(share, monkeypatch, caplog):
    monkeypatch.setenv(PC.PAGED_ENV, str(6 * 20 * PITCH / 2**30))
    monkeypatch.setattr(CS, "_large_arena", lambda size: True)
    d = Driver()
    got = PC.register_share(share, d.register, d.unregister)
    assert got == PC.pin_ranges(share.layout)[0] and share.first_out == {} and "NOT REGISTERED" not in caplog.text and not share.locked
    assert (share.rows_here() == share.fmt_rows_ok()).all() and 0 < share.rows_here().sum() < sum(n for _s, n in share.regions().values())


def test_the_split_gives_such_rows_to_a_card_that_registered_none():
    """``trade_paged`` by the first row the host's driver did not take, as by the first one that may be paged out."""
    pc = types.SimpleNamespace(paged_first={}, bare_cards=frozenset({3}), round={}, share=types.SimpleNamespace(R=20, offs=np.zeros((2, 20, 2), np.int64), first_out={1: 15}))
    split = {0: [1, 2, 16, 17], 3: [5, 6, 7]}
    assert PC.HostPeerCold._trade(pc, 0, split, None, None, lambda c: 0.0) == 0
    assert PC.HostPeerCold._trade(pc, 1, split, None, None, lambda c: 0.0) == 2 and sorted(split[3])[-2:] == [16, 17] and max(split[0]) < 15
    pc.paged_first = {1: 17}
    assert PC.HostPeerCold._trade(pc, 1, {0: [16], 3: [5]}, None, None, lambda c: 0.0) == 1            # the earlier of the two


@pytest.mark.parametrize("grows", [0, 300_000, 600_000])
def test_what_still_grows_comes_on_top_of_the_paged_rows(share, monkeypatch, grows):
    """``FLLIPER_FORMHP_COLD_PAGED_GIB`` and what is page-locked later. Where the driver has room for both nothing changes, a call a layer; else the next rows in the order of use stay out as well, of every layer, and those that
    are paged stay paged. MUTANT (as it was: paged rows, so nobody asks what is to come): the conversations or a copy buffer are refused."""
    from flliper.srt import formhp_registered as REG

    monkeypatch.setenv(PC.PAGED_ENV, str(200 * PITCH / 2**30))
    first = PC.paged_from(share.layout["regions"])
    kept = sum(n for _o, n in PC.pin_ranges(share.layout)[0])
    room, d = kept + 150_000, Driver()                                                               # (what the driver takes, less what this process has already)
    asked = []
    monkeypatch.setattr(REG, "look", lambda: {"the experts in RAM": sum(d.has.values())} if d.has else {})
    monkeypatch.setattr(REG, "limit", lambda: room), monkeypatch.setattr(REG, "UNSURE", 0.0)
    monkeypatch.setattr(REG, "to_come", lambda: asked.append(1) or ({"rows": grows} if grows else {}))
    got = PC.register_share(share, d.register, d.unregister)
    assert asked and {share.base_ptr() + o: n for o, n in got} == d.has and sum(d.has.values()) + grows <= room
    ends = {l: min(share.first_out.get(l, n), first[l]) for l, (_s, n) in share.regions().items()}
    if grows <= 150_000:
        assert len(got) == L and not share.first_out
    else:
        assert all(0.5 * first[l] <= ends[l] <= first[l] for l in ends) and sum(ends[l] < first[l] for l in ends) > L / 2, "the last of the layers, and of none all of it"
    for l, (_s, n) in share.regions().items():
        assert all(_held(share, d, l, r) for r in range(0, ends[l], 7)) and not any(_held(share, d, l, r) for r in range(first[l], n, 3))
        assert share.rows_here()[l, :ends[l]].all() and not share.rows_here()[l, ends[l]:].any()


def test_a_driver_that_refuses_a_layer_beside_paged_rows_gets_the_ranges(share, monkeypatch):
    """MUTANT (as it was): the layer it refused stays out whole, its busiest rows first."""
    monkeypatch.setenv(PC.PAGED_ENV, str(200 * PITCH / 2**30))
    first, kept = PC.paged_from(share.layout["regions"]), sum(n for _o, n in PC.pin_ranges(share.layout)[0])
    d = Driver(total=kept - 120_000)
    monkeypatch.setattr("flliper.srt.formhp_registered.to_come", dict)
    PC.register_share(share, d.register, d.unregister)
    assert all(share.first_out[l] >= 0.5 * first[l] for l in first) and sum(d.has.values()) > kept - 120_000 - 40_000 - 64 * PITCH
