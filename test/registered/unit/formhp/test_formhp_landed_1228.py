"""ds41-1228 FORMHP-LANDED: the experts no process registered come to the 5090 through the landing place, not through the driver's buffer inside the copy call.

  * such a row of a wave is copied into a place and stands for itself from there, the others stay where they are; the sums are those of before, bit for bit;
  * a place is taken again only once the card has read it, however late the card is;
  * the block has two users: a prompt that goes the wide pieces' way right behind one that went the cards' way, and the other way round, given up in the middle or not -- neither reads a place the other has written
    since, or writes one the other has still to read (the test that leaves the hand-over out finds both);
  * the rows of a layer's last wave set out with its first one: nobody waits for that, a place goes to the next row only once the card has read it and no thread writes into it any more, and a row that an exchange has
    written since is brought anew;
  * a block that cannot be had: one line, and everything as before."""

from __future__ import annotations

import os
import random
import sys
import time
import types
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("FLLIPER_FORMHP_PFHYB_WAIT_MEASURED", "0")

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))

import test_formhp_prefill_stream_1026 as p1

from flliper.srt.layers.moe import formhp_cold_stream as CS
from flliper.srt.layers.moe import formhp_landed as LD
from flliper.srt.layers.moe import formhp_landing as HOME
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

NS = types.SimpleNamespace
GU, DOWN = 48, 16


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    """A case may end with rows on their way. Their threads know addresses only: gone with the case, its landing place would be the next one's memory, and a late copy a wrong row in it. (A server's place stands as long as it does.)"""
    monkeypatch.setattr(LD, "_MINE", {"landed": None})
    monkeypatch.delenv(LD.ENV, raising=False)
    made, init = [], LD.Landed.__init__
    monkeypatch.setattr(LD.Landed, "__init__", lambda self, *a, **k: made.append(self) or init(self, *a, **k))
    yield
    for ld in made:
        if ld._pool is not None:
            ld._pool.shutdown(wait=True)


class Card:
    """A card as late as it may be: a copy runs when somebody waits for it, not before, and then it has to find the bytes it was queued for."""

    def __init__(self):
        self.queue, self.done, self.wrong = [], 0, 0

    def copy(self, sources, want):
        self.queue.append((list(sources), [w.clone() for w in want]))
        return Event(self, len(self.queue))

    def run(self, n):
        for sources, want in self.queue[self.done : n]:
            self.wrong += sum(not torch.equal(s.reshape(-1), w.reshape(-1)) for s, w in zip(sources, want))
        self.done = max(self.done, n)


class Event:
    def __init__(self, card, n):
        self.card, self.n = card, n

    def query(self):
        return self.card.done >= self.n

    def synchronize(self):
        self.card.run(self.n)


def _move(to, at, n):
    time.sleep(random.random() * 4e-4)                    # (a thread that comes late)
    return HOME.moved(to, at, n)


def _landing(slots=8, per=GU + DOWN):
    t = torch.zeros(slots * per, dtype=torch.uint8)
    return HOME.Landing("", per, slots, block=NS(t=t, pinned=True))


def _experts(rng, n):
    return [(torch.tensor([rng.randrange(256) for _ in range(GU)], dtype=torch.uint8).view(4, 12), torch.tensor([rng.randrange(256) for _ in range(DOWN)], dtype=torch.uint8)) for _ in range(n)]


def _wave(ld, card, some, far):
    """A wave of a pass that goes the cards' way."""
    gu, down = [g for g, _d in some], [d for _g, d in some]
    places = ld.sources(gu, down)
    assert len(places) == len(far) and all((gu[j] is not some[j][0]) == (j in far) for j in range(len(some)))
    ld.gone(places, card.copy(gu + down, [g for g, _d in some] + [d for _g, d in some]))


def _piece(land, card, threads, some, wave=4, give_up=None):
    """A piece of a prompt that goes the wide pieces' way, as ``HomeStore`` and ``Supply`` have it: sent for ahead, taken in order, copied a wave at a time, over when its copies are."""
    land.begin(list(range(len(some))))
    came = []

    def send(i, slot):
        at = land.ptr + slot * land.per
        jobs = [threads.submit(_move, at, int(some[i][0].data_ptr()), GU), threads.submit(_move, at + GU, int(some[i][1].data_ptr()), DOWN)]
        return lambda: sum(j.result() for j in jobs)

    for w in range(0, len(some), wave):
        now = list(range(w, min(len(some), w + wave)))
        land.ask(send, len(now))
        if give_up is not None and w >= give_up:
            break                                          # (the request is gone: what was sent for is still being written)
        used, sources, want = [], [], []
        for i in now:
            s = land.take(land.coming[i])
            used.append(s)
            sources += [land.block.t[s * land.per : s * land.per + GU], land.block.t[s * land.per + GU : (s + 1) * land.per]]
            want += list(some[i])
        came.append(card.copy(sources, want))
        for s in used:
            land.busy[s] = came[-1]
    if rng_ends():
        for ev in came:
            ev.synchronize()


def rng_ends():
    """``Supply.end`` waits for a piece's copies; a piece that failed on the way there does not."""
    return random.random() < 0.8


# ---- a wave ---------------------------------------------------------------------------------------------------------------------------------------
def test_only_the_rows_nobody_registered_go_that_way():
    rng, card, land = random.Random(1), Card(), _landing()
    some = _experts(rng, 6)
    known = {int(some[j][0].data_ptr()) for j in (0, 2, 3, 5)}
    asked = []
    ld = LD.Landed(lambda per: land, lambda at: asked.append(at) or at in known, _move)
    gu, down = [g for g, _ in some], [d for _, d in some]
    assert ld.sources(gu, down) == [0, 1]
    assert [g is s[0] for g, s in zip(gu, some)] == [d is s[1] for d, s in zip(down, some)] == [True, False, True, True, False, True]
    assert all(torch.equal(g, s[0]) and g.shape == s[0].shape and torch.equal(d, s[1]) for g, d, s in zip(gu, down, some))
    assert all(int(gu[j].data_ptr()) == land.ptr + i * land.per for i, j in enumerate((1, 4)))
    assert len(asked) == 6 and ld.sources([some[0][0]], [some[0][1]]) == [] and len(asked) == 6            # (a row is asked for once)
    line = ld.end_round(7)
    assert line.startswith("FORMHP-LANDED round=7 rows=2 waves=1 ") and ld.end_round(8) == ""


def test_a_place_is_taken_again_once_the_card_has_read_it():
    rng, card, land, lines = random.Random(2), Card(), _landing(slots=8), []
    ld = LD.Landed(lambda per: land, lambda at: False, _move, emit=lines.append)
    for rnd in range(6):
        for _ in range(7):
            some = _experts(rng, rng.randint(1, 8))
            _wave(ld, card, some, set(range(len(some))))
        assert card.done < len(card.queue)
        ld.end_round(rnd)
        assert card.done == len(card.queue) and not ld._busy
    assert card.wrong == 0 and len(lines) == 6


def test_what_does_not_fit_goes_the_drivers_way():
    rng, land = random.Random(3), _landing(slots=2)
    ld = LD.Landed(lambda per: land, lambda at: False, _move)
    some = _experts(rng, 3)
    gu, down = [g for g, _ in some], [d for _, d in some]
    assert ld.sources(gu, down) == [] and all(g is s[0] for g, s in zip(gu, some))                             # a wave longer than the block
    big = torch.zeros(GU + 1, dtype=torch.uint8)
    assert ld.sources([big], [some[0][1]]) == [] and ld.sources(gu[:2], down[:2]) == [0, 1]


# ---- two users ------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("handed_over", [True, False])
@pytest.mark.parametrize("seed", range(3))
def test_neither_way_reads_what_the_other_one_writes(seed, handed_over, monkeypatch):
    """Passes and pieces in any order, straight behind one another, ended or given up in the middle. The card runs as late as it may, the copying threads come late. ``handed_over`` False = without the hand-over: the
    test can tell."""
    if not handed_over:
        monkeypatch.setattr(HOME.Landing, "_quiet", lambda self: None)
    rng, card, land = random.Random(seed), Card(), _landing(slots=8)
    random.seed(seed)
    ld = LD.Landed(lambda per: land, lambda at: False, _move, emit=lambda line: None)
    assert ld._open(land.per)                              # (from the first pass on that needed it)
    way = []
    with ThreadPoolExecutor(3) as threads:
        keep = []                                          # (the experts live as long as the card may still ask for them)
        for _ in range(60):
            if rng.random() < 0.5:
                way.append("cards")
                for _ in range(rng.randint(1, 4)):
                    keep.append(_experts(rng, rng.randint(1, 6)))
                    _wave(ld, card, keep[-1], set(range(len(keep[-1]))))
                if rng.random() < 0.7:                     # (else the pass died: nobody called its end)
                    ld.end_round()
            else:
                way.append("pieces")
                keep.append(_experts(rng, rng.randint(3, 24)))
                _piece(land, card, threads, keep[-1], give_up=rng.choice((None, None, 4, 8)))
    card.run(len(card.queue))
    pairs = set(zip(way, way[1:]))
    assert {("cards", "pieces"), ("pieces", "cards")} <= pairs
    assert (card.wrong == 0) is handed_over, card.wrong


def test_a_place_somebody_has_not_come_back_from_is_nobodys(monkeypatch):
    """A piece was given up and one who was to send an expert for it says nothing: this way does with the other places, and with none at all the driver has its rows."""
    monkeypatch.setattr(HOME, "QUIET_S", 0.05)
    rng, land, writes = random.Random(7), _landing(slots=4), {0: True, 1: False, 2: True, 3: False}
    ld = LD.Landed(lambda per: land, lambda at: False, _move)
    assert ld._open(land.per)
    land.begin(range(4))
    land.ask(lambda i, _place: HOME.Sent(lambda: None, lambda: writes[i]))
    some = _experts(rng, 3)
    gu, down = [g for g, _ in some], [d for _, d in some]
    assert ld.sources(gu[:2], down[:2]) == [1, 3] and land.places == [1, 3]
    assert ld.sources(gu, down) == [] and gu[2] is some[2][0]
    land.begin(range(4))
    writes.update(dict.fromkeys(range(4), True))
    land.ask(lambda i, _place: HOME.Sent(lambda: None, lambda: True))
    assert ld.sources([some[0][0]], [some[0][1]]) == [] and land.places == []
    writes.update(dict.fromkeys(range(4), False))


# ---- before their wave ----------------------------------------------------------------------------------------------------------------------------
class Host:
    """A layer's rows in the host's RAM, none of them registered; ``swap`` writes another expert over one, as an exchange does: the row's generation moves first, then the bytes."""

    def __init__(self, rng, n):
        self.rng, self.rows, self.gen = rng, _experts(rng, n), [1] * n

    def swap(self, j):
        self.gen[j] += 1
        for t, new in zip(self.rows[j], _experts(self.rng, 1)[0]):
            t.copy_(new)

    def prepare(self, ld, js):
        return ld.prepare([self.rows[j][0] for j in js], [self.rows[j][1] for j in js], lambda i: ("row", self.gen[js[i]]))

    def wave(self, ld, card, js, whose=True, dies=False):
        """The wave ``js``: the card is asked for the bytes the rows hold NOW. ``dies`` = the call fails behind the copies: what it queued is still read (``GpuStreamColdWave._copy_wave``)."""
        gu, down = [self.rows[j][0] for j in js], [self.rows[j][1] for j in js]
        places = ld.sources(gu, down, (lambda i: ("row", self.gen[js[i]])) if whose else (lambda i: None))
        ld.gone(places, card.copy(gu + down, [self.rows[j][0] for j in js] + [self.rows[j][1] for j in js]))
        return places


def test_the_rows_of_the_last_wave_set_out_with_the_first_one():
    rng, card, land, moved, lines = random.Random(1), Card(), _landing(slots=8), [], []
    ld = LD.Landed(lambda per: land, lambda at: False, lambda to, at, n: moved.append(at) or _move(to, at, n), emit=lines.append)
    host = Host(rng, 6)
    assert host.prepare(ld, [2, 3, 4, 5]) == 4 and host.prepare(ld, [2, 3, 4, 5]) == 0                         # (once is enough)
    assert host.wave(ld, card, [0, 1]) == [4, 5] and host.wave(ld, card, [2, 3]) == [0, 1] and host.wave(ld, card, [4, 5]) == [2, 3]
    card.run(len(card.queue))
    assert card.wrong == 0 and len(moved) == len(set(moved)) == 12, "every matrix of every row once"
    assert "rows=6 waves=3 " in ld.end_round(3) and " early=4 " in lines[0]


@pytest.mark.parametrize("abandoned", [False, True])
def test_a_place_goes_to_the_next_row_only_when_the_card_has_read_it(abandoned):
    """Also when the window breaks off: the wave failed behind its copies, or none of its layer's waves comes any more. The card is as late as it may be."""
    rng, card, land = random.Random(2), Card(), _landing(slots=4)
    ld = LD.Landed(lambda per: land, lambda at: False, _move)
    host = Host(rng, 12)
    assert host.wave(ld, card, [0, 1, 2]) == [0, 1, 2]
    assert host.prepare(ld, [3, 4, 5, 6]) == 1, "one place is free: the others are still being read, and nobody waits for them"
    assert card.done == 0
    if abandoned:                                                                # (its pass is over without an end; the next one has other rows)
        assert sorted(host.wave(ld, card, [7, 8, 9])) == [0, 1, 3] or card.done > 0
    else:
        assert host.wave(ld, card, [3, 4, 5, 6])[0] == 3
    assert card.done >= 1, "the wave itself waited for the card"
    card.run(len(card.queue))
    assert card.wrong == 0


def test_a_copy_call_that_fails_leaves_its_places_to_the_card(monkeypatch):
    """What the call did queue may still read them: they are free behind that, not at once (``9367eefd9a`` had the like in the pieces' way)."""
    e = [p1.expert(10 * i + 1) for i in range(4)]
    cs = CS.GpuStreamColdWave({0: e}, device="cpu", wave=4, tier_fn=p1.marlin_dense_tier_fn, pin=False)
    land, card = _landing(slots=4, per=int(e[0].gu.numel() + e[0].down.numel())), Card()
    cs.landed = LD.Landed(lambda per: land, lambda at: False, _move)
    behind = []
    monkeypatch.setattr(cs, "_behind", lambda stream: behind.append(card.copy([], [])) or behind[-1])

    def fails(dst, src, non_blocking=False):
        raise RuntimeError("invalid argument")

    monkeypatch.setattr(torch, "_foreach_copy_", fails)
    bufs = (torch.zeros((4, *e[0].gu.shape), dtype=torch.uint8), torch.zeros((4, *e[0].down.shape), dtype=torch.uint8))
    with pytest.raises(CS.ColdCopyError):
        cs._copy_wave(e, [0, 1, 2], bufs, None)
    assert set(cs.landed._busy) == {0, 1, 2} and len(behind) == 1
    assert cs.landed.prepare([x.gu for x in e], [x.down for x in e], lambda j: 1) == 1 and card.done == 0        # the fourth place
    assert cs.landed.sources([e[0].gu.clone()], [e[0].down.clone()]) == [0] and card.done == 1                   # .. and the first one again, once the card is through


def test_a_layer_with_more_such_rows_than_places_goes_on_like_before():
    rng, card, land = random.Random(3), Card(), _landing(slots=4)
    ld = LD.Landed(lambda per: land, lambda at: False, _move)
    host = Host(rng, 14)
    t0 = time.perf_counter()
    assert host.prepare(ld, list(range(14))) == 4 and host.prepare(ld, list(range(14))) == 0
    assert time.perf_counter() - t0 < 5.0
    for w in range(0, 14, 3):                                                    # the rest sets out with its wave, one of the four gives its place away unread if it has to
        assert len(host.wave(ld, card, list(range(w, min(14, w + 3))))) == min(3, 14 - w)
    assert host.prepare(ld, [0, 1]) in (0, 1, 2)
    others = Host(rng, 9)                                                        # nobody asks for what set out: its places go to those that are asked for
    host.prepare(ld, list(range(14)))
    for w in range(0, 9, 3):
        others.wave(ld, card, [w, w + 1, w + 2])
    card.run(len(card.queue))
    assert card.wrong == 0 and ld.count["rows"] == 23


@pytest.mark.parametrize("told", [True, False])
def test_the_bytes_of_an_expert_that_was_exchanged_meanwhile_are_not_used(told):
    """Between the copy into the landing place and the wave an exchange writes another expert into the row. ``told`` False = nobody can tell whose bytes it holds: brought anew as well."""
    rng, card, land = random.Random(4), Card(), _landing(slots=8)
    ld = LD.Landed(lambda per: land, lambda at: False, _move)
    host = Host(rng, 4)
    assert host.prepare(ld, [0, 1, 2, 3]) == 4
    for e in ld._early.values():
        [j.result() for j in e.jobs]
    host.swap(1), host.swap(3)
    places = host.wave(ld, card, [0, 1, 2, 3], whose=told)
    assert places[0::2] == ([0, 2] if told else places[0::2]) and not {1, 3} & set(places[1::2]) or not told
    card.run(len(card.queue))
    assert card.wrong == 0 and ld.count["early"] == (2 if told else 0)
    assert host.prepare(ld, [1]) == 1
    host.swap(1)
    assert host.prepare(ld, [1]) == 1 and len(ld._early) == 1                    # .. and seen when the layer comes round again


@pytest.mark.parametrize("seed", range(6))
def test_passes_pieces_exchanges_and_breaks_in_any_order(seed):
    """Layers of up to twelve such rows through eight places; some passes break off in the middle, with rows on their way for waves that never come; the wide pieces' way takes the block over in between."""
    rng, card, land = random.Random(100 + seed), Card(), _landing(slots=8)
    random.seed(seed)
    ld = LD.Landed(lambda per: land, lambda at: False, _move, emit=lambda line: None)
    layers = [Host(rng, rng.randint(5, 12)) for _ in range(4)]
    early = 0
    with ThreadPoolExecutor(3) as threads:
        keep = []
        for _ in range(40):
            if rng.random() < 0.25:
                keep.append(_experts(rng, rng.randint(3, 24)))
                if ld.land is not None:
                    _piece(land, card, threads, keep[-1], give_up=rng.choice((None, None, 4, 8)))
                continue
            card.run(len(card.queue)) if rng.random() < 0.3 else None
            breaks = rng.random() < 0.3
            for l, host in enumerate(layers):
                js = list(range(len(host.rows)))
                host.prepare(ld, js)
                if l + 1 < len(layers) and rng.random() < 0.5:
                    layers[l + 1].prepare(ld, list(range(len(layers[l + 1].rows))))
                for w in range(0, len(js), 4):
                    if breaks and rng.random() < 0.2:
                        break
                    host.wave(ld, card, js[w : w + 4])
            assert ld.count["rows"] >= ld.count["early"]
            early += ld.count["early"]
            card.run(len(card.queue))                      # (an exchange waits until the card has read the rows it writes; what lies in the landing place is a copy)
            if not breaks:
                ld.end_round()
                assert not ld._early and not ld._busy
            for host in layers:
                for j in range(len(host.rows)):
                    if rng.random() < 0.3:
                        host.swap(j)
    card.run(len(card.queue))
    assert card.wrong == 0 and early > 100


# ---- the block ------------------------------------------------------------------------------------------------------------------------------------
def test_a_block_that_cannot_be_had_is_named_once(caplog):
    tries = []

    def make(per):
        tries.append(per)
        raise RuntimeError("the host has no page-locked memory left for the landing place")

    ld = LD._MINE["landed"] = LD.Landed(make, lambda at: False, _move)
    some = _experts(random.Random(5), 2)
    gu, down = [g for g, _ in some], [d for _, d in some]
    assert LD.usable()
    for _ in range(3):
        assert ld.sources(gu, down) == [] and all(g is s[0] for g, s in zip(gu, some))
    assert tries == [GU + DOWN] and not LD.usable() and caplog.text.count("FORMHP-LANDED OFF: RuntimeError: the host has no page-locked memory") == 1 and ld.end_round(1) == ""


def test_the_block_is_the_pieces_own(tmp_path, monkeypatch):
    """Whoever comes first makes it, the other one finds it; a host without page-locked memory leaves none behind that the pieces would take for one."""
    from flliper.srt import formhp_host_konto as KO
    from flliper.srt import formhp_pf2b_boot as BO

    made, noted = [], []
    monkeypatch.setattr(HOME, "HERE", {"landing": None})
    monkeypatch.setattr(KO, "note_shared", lambda post, n, why="": noted.append((post, n)))
    monkeypatch.setattr(BO, "host_cascade", lambda: NS(mailbox=NS(path=str(tmp_path / "box"))))
    monkeypatch.setattr(HOME, "Landing", lambda path, per: made.append(path) or NS(path=path, per=per, slots=32, block=NS(pinned=len(made) > 1), busy=[], filled=[], taken=0))
    with pytest.raises(RuntimeError, match="no page-locked memory"):
        LD._block(64)
    assert HOME.HERE == {"landing": None} and noted == []
    land = LD._block(64)
    assert HOME.HERE["landing"] is land is LD._block(64) and made == [str(tmp_path / "box") + ".bufswap-lanes-pd"] * 2 and noted == [("pd_landing", 32 * 64)]
    with pytest.raises(RuntimeError, match="experts of 64 bytes, not 65"):
        LD._block(65)


def test_the_switch(monkeypatch):
    from flliper.srt import formhp_pf2b_switches as sw

    assert LD.ENV in sw.NAMES and LD.on() and LD.usable()
    ld = LD.Landed(lambda per: _landing(), lambda at: False, _move)
    some = _experts(random.Random(5), 1)[0]
    for raw, there in (("0", False), ("off", False), ("1", True), ("", True)):
        monkeypatch.setenv(LD.ENV, raw)
        assert bool(ld.sources([some[0]], [some[1]])) is there is LD.usable()
    assert LD.ENV_EARLY in sw.NAMES and LD.early_on()
    ask = lambda: ld.prepare([some[0]], [some[1]], lambda j: 1)  # noqa: E731
    for raw, early, n in (("0", "1", 0), ("1", "0", 0), ("1", "1", 1)):
        monkeypatch.setenv(LD.ENV, raw), monkeypatch.setenv(LD.ENV_EARLY, early)
        assert ask() == n and LD.early_on() is bool(n)


# ---- the sums -------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("wide", [True, False])
def test_the_sums_are_those_of_before(wide):
    """The 5090's own stream over real experts: a layer's share, a second call on it for what the rows asked for late, the look-ahead -- and routed windows. All rows but the first two of a layer come that way."""
    def play(landed):
        arenas = {l: [p1.expert(100 * l + 10 * i + 1) for i in range(p1.E)] for l in range(3)}
        cs = CS.GpuStreamColdWave(arenas, device="cpu", wave=2, stream_all_min=1 if wide else 1 << 30, sub_chunk_rows=8, tier_fn=p1.marlin_dense_tier_fn, pin=False, prefetch=True, ring_slots=12, side_wave=2)
        cs.ring_rows_per_group = 1
        lines = []
        if landed:
            e = arenas[0][0]
            known = {int(x.gu.data_ptr()) for v in arenas.values() for x in v[:2]}
            cs.landed = LD.Landed(lambda per: _landing(slots=6, per=per), lambda at: at in known, _move, emit=lines.append)
            assert int(e.gu.numel() + e.down.numel()) > 0
            cs.ca_tier_version = lambda: 7
        out = []
        for rnd in range(2):
            for l in arenas:
                h, slots, w = p1.window(10 * rnd + l)
                if not wide:
                    cs.routed.begin(l, list(range(p1.E - 2)), int(h.shape[0]))
                out += [cs(l, h, slots, w, rows=list(range(p1.E - 2))), cs(l, h, slots, w, rows=[p1.E - 2, p1.E - 1])]
            if landed:
                assert cs.landed.end_round(rnd).startswith(f"FORMHP-LANDED round={rnd} rows=") and cs.landed.off == ""
            cs.end_round()
        return out, lines, cs.stats["side_calls"]

    (want, _none, _s), (got, lines, side) = play(False), play(True)
    assert len(want) == len(got) == 12 and all(torch.equal(a, b) for a, b in zip(want, got)) and any(bool(a.any()) for a in want)
    assert len(lines) == 2 and (side > 0) is wide
    assert all(int(s.split(" early=")[1].split()[0]) > 0 for s in lines), lines


def test_whose_bytes_a_row_holds():
    """The stream's own answer: another one after every write this process knows of and after every change of the tier map; none while the row is written, or without a map to ask."""
    from flliper.srt.layers.moe import formhp_row_gen as rg

    e, ver = [p1.expert(1), p1.expert(2)], [3]
    cs = CS.GpuStreamColdWave({0: e}, device="cpu", tier_fn=p1.marlin_dense_tier_fn, pin=False)
    assert cs._whose(e[0]) is None
    cs.ca_tier_version = lambda: ver[0]
    seen = [cs._whose(e[0])]
    rg.busy(e[0])
    assert cs._whose(e[0]) is None and cs._whose(e[1]) == seen[0]
    rg.stamp(e[0])
    seen.append(cs._whose(e[0]))
    ver[0] = 4
    seen.append(cs._whose(e[0]))
    assert None not in seen and len(set(seen)) == 3 and cs._whose(e[0]) == seen[-1]
    cs.ca_tier_version = lambda: 1 // 0
    assert cs._whose(e[0]) is None
