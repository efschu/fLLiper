"""p2p-rest-1228 FORMHP-WAY: at the start every pair of cards has a line for every purpose, and a way that has fallen back to the host's RAM is an error, never a line among others."""
import logging
import os
import threading
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

import test_formhp_einecode_la10_transport_1113 as la10
import test_formhp_qwen_mixed_inbox_1223 as q16
from flliper.srt import formhp_way_guard as G
from flliper.srt.layers.moe import formhp_transport as ft
from flliper.srt.layers.moe.formhp_card_paths import CardPaths

CARDS = ("RTX 5090", "RTX 3080", "RTX 3080", "V100", "V100")


@pytest.fixture(autouse=True)
def _fresh():
    G.forget()
    yield
    G.forget()


def _report(ways_of, world=5):
    """Every rank a thread, as at the detach. -> what rank 0 got."""
    out = {}

    def run(rv):
        out[rv.rank] = G.report(rv.gather, rv.rank, name=CARDS[rv.rank], ways=ways_of(rv.rank))

    ts = [threading.Thread(target=run, args=(rv,)) for rv in ft.ThreadRendezvous.make(world)]
    [t.start() for t in ts], [t.join(30) for t in ts]
    assert len(out) == world and all(v == out[0] for v in out.values()), "one verdict on every rank"
    return out[0]


def _lanes(gbps, writes=(), seats=(0, 1), why=()):
    lanes = types.SimpleNamespace(has_seat=lambda s: s in seats)
    p = CardPaths(lanes, None, None, -1)
    p.gbps, p.writes, p.why = dict(gbps), dict(writes), dict(why)
    lanes.paths = p
    return lanes


#: start 58 of DeepSeek, 28.12.: reader <- source and writer -> target, by seats, -1 = the 5090
READ = {(-1, 0): 26.4, (-1, 1): 26.4, (-1, 2): 13.9, (-1, 3): 14.0, (0, 1): 23.9, (0, 2): 12.6, (0, 3): 12.6, (1, 0): 23.9, (1, 2): 12.6, (1, 3): 12.6, (2, 0): 12.5, (2, 1): 12.6, (2, 3): 12.5,
        (3, 0): 12.6, (3, 1): 12.6, (3, 2): 12.5}
WRITE = {(-1, 2): 14.0, (-1, 3): 14.0, (2, 0): 12.3, (2, 1): 12.4, (3, 0): 12.3, (3, 1): 12.3}


def test_every_pair_has_its_line_with_way_and_rate_and_the_last_line_says_none_over_ram(caplog):
    direct = [G.Way("compute", a, b, G.BARLINK) for a, b in [(0, p) for p in (1, 2, 3, 4)] + [(p, 0) for p in (1, 2, 3, 4)]]
    with caplog.at_level(logging.INFO, logger=G.logger.name):
        got = _report(lambda r: [w for w in direct if w.src == r] + (G.of_lanes(_lanes(READ, WRITE), (1, 2, 3, 4), (3, 4)) if r == 0 else []))
    lines = [r.getMessage() for r in caplog.records]
    assert len(got) == 8 + 20 and not G.over_ram(got) and not [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert lines[-1] == "FORMHP-WAY 28 ways between 5 cards, none over the host's RAM" and len(lines) == 29
    assert "FORMHP-WAY swap V100 (rank 3) -> V100 (rank 4) (experts that change places): nvidia, 12.5 GB/s" in lines
    assert "FORMHP-WAY swap V100 (rank 3) -> RTX 3080 (rank 1) (experts that change places): barlink, 12.6 GB/s" in lines
    assert any(ln.startswith("FORMHP-WAY compute V100 (rank 4) -> RTX 5090 (rank 0)") and ln.endswith("barlink, 14.0 GB/s (measured for swap)") for ln in lines)
    assert any(ln.startswith("FORMHP-WAY compute RTX 5090 (rank 0) -> RTX 3080 (rank 1)") and ln.endswith("barlink, no rate measured") for ln in lines)


def test_one_way_that_falls_back_to_ram_is_an_error_with_its_reason_and_in_the_verdict(caplog):
    read, write = dict(READ), dict(WRITE)
    del read[-1, 3], write[3, 0]                      # the 5090 out of a V100: nobody else can do that for it
    with caplog.at_level(logging.INFO, logger=G.logger.name):
        got = _report(lambda r: G.of_lanes(_lanes(read, write, why={(-1, 3): "BAR1 took 40 of 14088 MiB of the arena"}), (1, 2, 3, 4), (3, 4)) if r == 0 else [])
    assert [(w.src, w.dst) for w in G.over_ram(got)] == [(4, 0)]
    err = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert err == ["FORMHP-WAY ERROR swap V100 (rank 4) -> RTX 5090 (rank 0) (experts that change places) goes over the host's RAM: BAR1 took 40 of 14088 MiB of the arena",
                   "FORMHP-WAY ERROR 1 of 20 ways between 5 cards go over the host's RAM: swap 4->0"]
    assert (4, 1) not in [(w.src, w.dst) for w in G.over_ram(got)], "a 3080 still reads what the V100 no longer writes"


def test_the_qwen_of_this_morning_its_v100s_swap_over_ram(caplog):
    """'FORMHP-CARD-PATHS rank 0: not opened (the expert rows differ from card to card)': only the 5090's lanes to the 3080s stand."""
    ways = G.of_lanes(types.SimpleNamespace(has_seat=lambda s: s in (0, 1)), (1, 2, 3, 4), (3, 4))
    direct = {(w.src, w.dst) for w in ways if w.way == G.BARLINK}
    assert direct == {(0, 1), (0, 2), (1, 0), (2, 0)} and len(G.over_ram(ways)) == 16
    assert G.of_lanes(None, (1, 2), ()) == [], "no cascade, no exchange"


def test_the_exchanges_own_routes_say_which_way_the_rows_and_the_sums_go(tmp_path):
    """The real link over fake regions: what the 3080s send and get is direct; a partner refused at the byte check stands out alone."""
    links, *_ = q16._world(tmp_path)
    ways = [w for r, l in enumerate(links) for w in G.of_transport(l.make(r), r)]
    assert {(w.src, w.dst) for w in ways} == {(0, p) for p in (1, 2, 3, 4)} | {(p, 0) for p in (1, 2, 3, 4)}, "a partner sends to the host alone"
    three = {(0, 1), (0, 2), (1, 0), (2, 0)}
    assert three.isdisjoint((w.src, w.dst) for w in G.over_ram(ways))
    links, *_ = q16._world(tmp_path, refuse=(2,))
    ways = [w for r, l in enumerate(links) for w in G.of_transport(l.make(r), r)]
    assert [(w.src, w.dst) for w in G.over_ram(ways) if (w.src, w.dst) in three] == [(2, 0)]
    odd = G.of_transport(types.SimpleNamespace(route_names=lambda: {1: "carrier pigeon"}), 0)
    assert G.over_ram(odd) and "nobody here knows" in odd[0].why, "a route nobody knows is no direct one"


def test_a_world_of_three_cards_is_clean_as_a_whole(tmp_path):
    geo = la10._geometry((1, 2))
    regs = {}
    links = la10._run_ranks(lambda rv: ft.select_exchange_link(rv, geo.window_bytes, group=object(), device=None or __import__("torch").device("cpu"), directory=str(tmp_path),
                                                               bar1_opener=la10._opener([], {}), bar1_up_opener=q16._up_opener([], regs), log=lambda _l: None), 3)
    ways = [w for r, l in enumerate(links) for w in G.of_transport(l.make(r), r)]
    assert len(ways) == 4 and not G.over_ram(ways)


def test_who_checked_a_way_is_heard_and_nobody_talks_an_error_away():
    host = types.SimpleNamespace(exchange=types.SimpleNamespace(transport=types.SimpleNamespace(route_names=lambda: {1: "bar1", 3: "host_staged"})))
    lanes = types.SimpleNamespace(has_seat=lambda s: s == 0)
    G.note("swap", 3, 0, G.BARLINK, 13.9)             # a landing window the lanes know nothing of
    G.note("compute", 0, 3, G.BARLINK, 11.0)          # ... but the route in service is another
    G.note("compute", 0, 1, G.BARLINK, 25.1)
    got = {w.key: w for w in G.collect(0, runtime=host, lanes=lanes, peers=(1, 3), members=(3,), module=types.SimpleNamespace(_groups={}))}
    assert got["swap", 3, 0][3:5] == (G.BARLINK, 13.9) and got["swap", 0, 3].way == G.RAM
    assert got["compute", 0, 3].way == G.RAM and got["compute", 0, 1].gbps == 25.1
    with pytest.raises(ValueError):
        G.note("swaps", 0, 1, G.BARLINK)
    with pytest.raises(ValueError):
        G.note("swap", 0, 1, "host")


def test_a_group_is_silent_until_a_tensor_goes_over_it(monkeypatch):
    from flliper.srt import formhp_detach as D

    def world(traffic, by="host"):
        c = types.SimpleNamespace(unique_name="tp:0", rank_in_group=0, barlink_comm=types.SimpleNamespace(traffic=traffic, state={"achieved": by}))
        monkeypatch.setattr(D, "multi_rank_coordinators", lambda _m=None: {"tp": c})
        return G.of_groups()

    assert world({}) == []
    bad = world({"all_reduce": [3, 4096]})
    assert G.over_ram(bad) and "tp:0 over host: 3 collective(s), 4096 B since the start" in bad[0].why
    assert not G.over_ram(world({"all_reduce": [3, 4096]}, by="bar1"))


def test_a_way_opened_later_is_said_the_moment_it_is_noted(caplog):
    _report(lambda r: [G.Way("compute", 0, 1, G.BARLINK, 25.0)] if r == 0 else [], world=2)
    with caplog.at_level(logging.INFO, logger=G.logger.name):
        G.note("supply", 3, 0, G.RAM, why="its rows go through the landing place")
        G.note("supply", 3, 0, G.RAM, why="its rows go through the landing place")
        G.note("routing", 0, 1, G.BARLINK, 24.0)
    said = [(r.levelno, r.getMessage()) for r in caplog.records]
    assert len(said) == 2 and said[0][0] == logging.ERROR and "supply card (rank 3) -> RTX 5090 (rank 0)" in said[0][1] and "landing place" in said[0][1]
    assert said[1][1].endswith("barlink, 24.0 GB/s")


def test_the_report_is_the_last_thing_all_ranks_do_together():
    import inspect

    from flliper.srt import formhp_detach as D

    src = inspect.getsource(D.detach_after_scheduler_init)
    at = [src.index(x) for x in ("mr._run_formhp_construct()", "_way.report(rv.gather, rv.rank, int(verdict.host_rank))", 'rv.gather("twin-built")', "release_group_transports(ps_mod)")]
    assert at == sorted(at)


# ---- in service --------------------------------------------------------------------------------------------------------------------------------------
def test_a_way_that_is_open_and_never_used_is_named_with_its_zero(caplog):
    """The Nano: a 5090 and two 3080s, the 3080s never change an expert between themselves."""
    pairs = {(-1, 0): 26.4, (-1, 1): 26.4, (0, 1): 23.9, (1, 0): 23.9}
    assert G.service({"host>peer1": 3}) == "", "no report yet: nothing is known to be open"
    _report(lambda r: G.of_lanes(_lanes(pairs), (1, 2), ()) if r == 0 else [], world=3)
    with caplog.at_level(logging.INFO, logger=G.logger.name):
        first = G.service({"host>peer1": 0, "cpu>host": 9}, now=100.0)
        assert first == "IN SERVICE swap, moves since the start: none; open, 0 moves: 0->1, 0->2, 1->0, 1->2, 2->0, 2->1"
        assert G.service({"host>peer1": 0}, now=160.0) == "", "nothing new"
        assert G.service({"host>peer1": 5, "peer1>host": 4, "host>peer2": 7, "peer2>host": 7}, now=220.0) == \
            "IN SERVICE swap, moves since the start: 0->1 5, 0->2 7, 1->0 4, 2->0 7; open, 0 moves: 1->2, 2->1"
        assert G.service({"host>peer1": 9, "peer1>host": 4, "host>peer2": 7, "peer2>host": 7}, now=280.0) == ""
        assert "0->1 90" in G.service({"host>peer1": 90, "peer1>host": 4, "host>peer2": 7, "peer2>host": 7}, now=220.0 + G.SERVICE_S)
    assert [r.levelno for r in caplog.records] == [logging.INFO] * 3 and all(r.getMessage().startswith("FORMHP-WAY IN SERVICE") for r in caplog.records)


def test_experts_that_do_go_over_ram_in_service_are_an_error(caplog):
    _report(lambda r: G.of_lanes(types.SimpleNamespace(has_seat=lambda s: s == 0), (1, 2), (2,)) if r == 0 else [], world=3)
    with caplog.at_level(logging.INFO, logger=G.logger.name):
        G.service({"host>peer1": 5, "peer2>host": 2}, now=1.0)
    assert caplog.records[-1].levelno == logging.ERROR
    assert caplog.records[-1].getMessage() == "FORMHP-WAY ERROR IN SERVICE swap, moves since the start: 0->1 5, 2->0 2 (2 OVER RAM); open, 0 moves: 0->2, 1->0, 1->2, 2->1"


def test_an_open_way_that_was_not_taken_is_an_error_too(caplog):
    """The start found every pair open; later the executor has an expert come out of the ring in RAM all the same (its counters, formhp_bufswap_exec.STATS): what ran counts, not what was open."""
    _report(lambda r: G.of_lanes(_lanes(READ, WRITE), (1, 2, 3, 4), (3, 4)) if r == 0 else [])
    moves = {"host>peer1": 5, "host>peer3": 9, "peer4>peer2": 3}
    assert "OVER RAM" not in G.service(moves, {"ram_in": 7, "loads_host": 3}, now=1.0)
    with caplog.at_level(logging.INFO, logger=G.logger.name):
        got = G.service(moves, {"ram_in": 7, "over_ram_host>seat2": 2, "over_ram_seat3>seat1": 1}, now=2.0)
    assert "0->1 5, 0->3 9 (2 OVER RAM), 4->2 3 (1 OVER RAM); open, 0 moves" in got and caplog.records[-1].levelno == logging.ERROR


def test_both_sides_call_a_pair_by_the_same_name():
    """The exchange counts, the report reads: the names come from the exchange's own code here. One that is called otherwise on one side only would be an error nobody hears of."""
    import inspect

    from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, peer_tier
    from flliper.srt.layers.moe import formhp_bufswap_exec as X
    from flliper.srt.layers.moe.formhp_swap_cascade import move_directions

    _report(lambda r: G.of_lanes(_lanes(READ, WRITE), (1, 2, 3, 4), (3, 4)) if r == 0 else [])
    tiers = {TIER_HOST: 0, **{peer_tier(s): s + 1 for s in range(4)}}
    pairs = [(a, b) for a in tiers for b in tiers if a != b]
    for a, b in pairs:
        name, = (k for k, v in move_directions([(0, 0, a, 0, b, 0)]).items() if v)
        assert G._ranks(name) == (tiers[a], tiers[b]), name
    name, = (k for k, v in move_directions([(0, 0, TIER_CPU, 0, TIER_HOST, 0)]).items() if v)
    assert G._ranks(name) is None, "what comes from the experts in RAM is no way between cards"
    if "xchg_way_failed" not in inspect.getsource(X):          # (it counts them since it gives a pair up that failed again and again: a tree that does the one has to do the other)
        pytest.skip("this tree's exchange does not count what it sends over RAM")
    was = dict(X.STATS)
    try:
        [X.STATS.pop(k) for k in list(X.STATS) if k.startswith(G.OVER)]
        seat_of = {t: r - 1 for t, r in tiers.items() if r}
        for n, (a, b) in enumerate(pairs, 1):
            X.BufSwapHost._over_ram(types.SimpleNamespace(drv=None), a, b, seat_of, n)
        text = G.service({}, X.STATS, now=5.0)
        assert all(f"{tiers[a]}->{tiers[b]} 0 ({n} OVER RAM)" in text for n, (a, b) in enumerate(pairs, 1)), text
    finally:
        X.STATS.clear()
        X.STATS.update(was)


# ---- the Qwen 27B: a change between two layouts --------------------------------------------------------------------------------------------------------
PAIRS = [(0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1)]          # the lanes p0 .. p5
BAR1 = {k: {"group": k, "requested": "bar1", "achieved": "bar1"} for k in ("world:0", "tp:0", "dcp:0")}


def _flip(groups=BAR1, refused=()):
    def lanes(r):
        own = [f"p{k}" for k, (s, _d) in enumerate(PAIRS) if s == r]
        return types.SimpleNamespace(cross_pairs=PAIRS, peers={k: object() for k in own if k not in refused}, refusals={k: "connect: no window served" for k in own if k in refused})

    return _report(lambda r: G.of_flip(r, lanes(r), groups if r == 0 else {}), world=3)


def test_the_change_of_the_27b_names_weights_groups_and_what_is_not_known_yet(caplog):
    with caplog.at_level(logging.INFO, logger=G.logger.name):
        got = _flip()
    lines = [r.getMessage() for r in caplog.records]
    assert len([w for w in got if w.purpose == "weights"]) == 6 and [w.purpose for w in got if w.open] == ["kv", "states"] and not G.over_ram(got)
    assert "FORMHP-WAY group every card (tensors of the ranks' common groups): barlink, no rate measured -- dcp:0 over bar1, tp:0 over bar1, world:0 over bar1" in lines
    assert "FORMHP-WAY weights RTX 3080 (rank 1) -> RTX 5090 (rank 0) (the weights, at the change between prefill and decode): barlink, no rate measured" in lines
    assert "FORMHP-WAY kv every card -> every card (the K/V, at the change between prefill and decode): not known yet -- known when the first change is over" in lines
    assert lines[-1] == "FORMHP-WAY 9 ways between 3 cards, none over the host's RAM; 2 not known yet: kv, states"


def test_after_the_first_change_the_verdict_comes_again_without_the_open_ways(caplog):
    _flip()
    with caplog.at_level(logging.INFO, logger=G.logger.name):
        G.change("kv", 0, 512 << 20, rank=0)
        assert not any("ways between" in r.getMessage() for r in caplog.records), "the states are still open"
        G.change("states", 0, 0, rank=0)
        assert caplog.records[-1].getMessage() == "FORMHP-WAY 9 ways between 3 cards, none over the host's RAM"
        n = len(caplog.records)
        G.change("kv", 0, 512 << 20, rank=0), G.change("states", 0, 0, rank=0)
        assert len(caplog.records) == n, "the same again is not said again"
    assert "FORMHP-WAY kv every card -> RTX 5090 (rank 0) (the K/V, at the change between prefill and decode): barlink, no rate measured -- change 1: nothing that lay on a card came out of the host's RAM" in \
        [r.getMessage() for r in caplog.records]


def test_bytes_that_lay_on_a_card_and_came_out_of_ram_are_an_error_where_they_had_room(caplog):
    _flip()
    with caplog.at_level(logging.INFO, logger=G.logger.name):
        full = G.change("kv", 900_000_000, 100_000_000, rank=1)
        G.change("states", 0, 0, rank=1)
        assert not G.over_ram([full]) and "900 MB that lay on a card came out of the host's RAM, 100 MB were free here: the card was full" in full.why
        assert caplog.records[-1].getMessage().endswith("none over the host's RAM") and not [r for r in caplog.records if r.levelno >= logging.ERROR]
        bad = G.change("kv", 900_000_000, 2_000_000_000, rank=1)
    assert G.over_ram([bad])
    err = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert err[0] == ("FORMHP-WAY ERROR kv every card -> RTX 3080 (rank 1) (the K/V, at the change between prefill and decode) goes over the host's RAM: change 2: 900 MB that lay on a card came out of the host's RAM, "
                      "2000 MB were free here")
    with pytest.raises(ValueError):
        G.change("compute", 1, 1, rank=0)


def test_a_lane_or_a_group_of_the_27b_that_falls_back_is_an_error():
    bad = G.over_ram(_flip(refused=("p3",)))
    assert [(w.purpose, w.src, w.dst, w.why) for w in bad] == [("weights", 1, 2, "connect: no window served")]
    groups = dict(BAR1, **{"dcp:0": {"group": "dcp:0", "requested": "bar1", "achieved": "gloo", "reason": "ENOMEM at the holder"}})
    bad = G.over_ram(_flip(groups))
    assert len(bad) == 1 and bad[0].why == "dcp:0 over gloo (asked for bar1: ENOMEM at the holder)"


class _Rank:
    """In place of ``bar1_lanes.LIVE`` and the process it stands for: every thread is a rank and finds its own lanes."""

    def __init__(self, lanes_of):
        self.lanes_of = lanes_of

    def __iter__(self):
        got = self.lanes_of(int(threading.current_thread().name))
        return iter(() if got is None else (got,))


def _start(monkeypatch, lanes_of, groups, world=3, **env):
    """:func:`G.flip_report` as every rank of a decode group calls it at its start. -> (what rank 0 got, how many ranks gathered)."""
    import torch.distributed as dist

    from flliper.srt import formhp_detach as D
    from flliper.srt.distributed.device_communicators import barlink
    from flliper.srt.pdflip import bar1_lanes

    out, gathered = {}, []
    quiet = types.SimpleNamespace(unique_name="tp:0", rank_in_group=0, barlink_comm=types.SimpleNamespace(traffic={}, state={"achieved": "bar1"}))
    monkeypatch.setattr(D, "multi_rank_coordinators", lambda _m=None: {"_TP": quiet})          # (at a start no tensor has gone over any)

    def all_gather_object(every, x, group=None):
        gathered.append(group.rank)
        every[:] = group.gather(x)

    monkeypatch.setattr(dist, "all_gather_object", all_gather_object)
    monkeypatch.setattr(barlink, "group_states", lambda: groups)
    monkeypatch.setattr(bar1_lanes, "LIVE", _Rank(lanes_of))
    monkeypatch.setattr(G, "card_name", lambda _d=None: "card")
    for k in ("FLLIPER_FORMHP", "FLLIPER_PDFLIP_DUAL_LAYOUT", "FLLIPER_PDFLIP_WEIGHT_SOURCE", bar1_lanes.ENV_ON):
        monkeypatch.delenv(k, raising=False)
    for k, v in dict({"FLLIPER_PDFLIP_GROUP": "D"}, **env).items():
        monkeypatch.setenv(k, v)

    def run(rv):
        out[rv.rank] = G.flip_report(types.SimpleNamespace(tp_rank=rv.rank, tp_size=world, tp_cpu_group=rv))

    ts = [threading.Thread(target=run, args=(rv,), name=str(rv.rank)) for rv in ft.ThreadRendezvous.make(world)]
    [t.start() for t in ts], [t.join(30) for t in ts]
    assert len(out) == world and all(v == out[0] for v in out.values()), "one verdict on every rank"
    return out[0], len(gathered)


def _lanes_of_27b(r, state="peers"):
    own = {f"p{k}": "connect: no window served" for k, (s, _d) in enumerate(PAIRS) if s == r}
    return types.SimpleNamespace(cross_pairs=PAIRS, **dict({"peers": {}, "refusals": {}}, **({state: own} if state else {})))


HOST = {k: {"group": k, "requested": "host", "achieved": "host"} for k in ("world:0", "tp:0")}


def test_a_server_of_one_group_has_no_change_to_report(monkeypatch, caplog):
    """The Qwen Flash-Next: Form B, and its start script calls its one group D. Its report comes at the detach; here every rank keeps silent, and none waits for the others."""
    with caplog.at_level(logging.INFO, logger=G.logger.name):
        assert _start(monkeypatch, lambda r: None, HOST, world=5, FLLIPER_FORMHP="1") == ([], 0)
    assert not [r.getMessage() for r in caplog.records if r.name == G.logger.name]


def test_a_server_that_changes_reports_its_lanes_as_before(monkeypatch, caplog):
    with caplog.at_level(logging.INFO, logger=G.logger.name):
        got, gathered = _start(monkeypatch, _lanes_of_27b, BAR1, FLLIPER_PDFLIP_WEIGHT_SOURCE="exchange")
    assert gathered == 3 and [w.purpose for w in got] == ["group"] + ["weights"] * 6 + ["kv", "states"] and not G.over_ram(got)
    lines = [r.getMessage() for r in caplog.records if r.name == G.logger.name]
    assert len(lines) == 10 and lines[-1] == "FORMHP-WAY 9 ways between 3 cards, none over the host's RAM; 2 not known yet: kv, states", "a line a way and the verdict: its groups do carry tensors in service"
    refused = G.over_ram(_start(monkeypatch, lambda r: _lanes_of_27b(r, "refusals"), BAR1, FLLIPER_PDFLIP_WEIGHT_SOURCE="exchange")[0])
    assert [(w.src, w.dst) for w in refused] == PAIRS and {w.why for w in refused} == {"connect: no window served"}


@pytest.mark.parametrize("env, why", [({"FLLIPER_PDFLIP_WEIGHT_SOURCE": "exchange"}, "this rank has built no lanes, its line PDFLIP-BAR1 says why"),
                                      ({"FLLIPER_PDFLIP_WEIGHT_SOURCE": "exchange", "FLLIPER_PDFLIP_BAR1_LANES": "0"}, "the lanes are switched off (FLLIPER_PDFLIP_BAR1_LANES=0)"),
                                      ({}, "the weights come out of the host's RAM at every change (FLLIPER_PDFLIP_WEIGHT_SOURCE=ring)")])
def test_a_server_that_changes_and_has_no_lanes_is_not_silent(monkeypatch, caplog, env, why):
    """No lanes is what the error is for, not a sign of a server that does not change."""
    with caplog.at_level(logging.INFO, logger=G.logger.name):
        got, gathered = _start(monkeypatch, lambda r: None, BAR1, **env)
    bad = G.over_ram(got)
    assert gathered == 3 and [(w.purpose, w.src, w.dst) for w in bad] == [("weights", *p) for p in PAIRS] and {w.why for w in bad} == {why}
    err = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert len(err) == 7 and err[-1].startswith("FORMHP-WAY ERROR 6 of 9 ways between 3 cards go over the host's RAM: weights 0->1, weights 0->2, ")


def test_a_lane_that_is_not_open_yet_is_named_and_is_no_pass(monkeypatch, caplog):
    with caplog.at_level(logging.INFO, logger=G.logger.name):
        got, _n = _start(monkeypatch, lambda r: _lanes_of_27b(r, "peers" if r else None), BAR1, FLLIPER_PDFLIP_WEIGHT_SOURCE="exchange")
    assert len(got) == 9 and [(w.src, w.dst) for w in got if w.purpose == "weights" and w.open] == [(0, 1), (0, 2)] and not G.over_ram(got)
    assert caplog.records[-1].getMessage().endswith("; 4 not known yet: weights 0->1, weights 0->2, kv, states")


def test_two_groups_that_both_stay_awake_report_their_common_groups_alone(monkeypatch):
    """The dual layout never changes: no lanes, nothing to hand over. What the decode group's cards send each other goes over its common groups, and one of them over RAM is an error there too."""
    dual = {"FLLIPER_PDFLIP_DUAL_LAYOUT": "1"}
    got, gathered = _start(monkeypatch, lambda r: None, BAR1, **dual)
    assert gathered == 3 and [(w.purpose, w.way) for w in got] == [("group", G.BARLINK)]
    bad = G.over_ram(_start(monkeypatch, lambda r: None, dict(BAR1, **{"dcp:0": {"requested": "bar1", "achieved": "gloo", "reason": "ENOMEM"}}), **dual)[0])
    assert [w.why for w in bad] == ["dcp:0 over gloo (asked for bar1: ENOMEM)"]


def test_the_report_at_the_detach_names_the_groups_no_tensor_goes_over(monkeypatch, caplog):
    """The Qwen's log says "world:0 ... ACHIEVED=host": the report says what that means for the ways between the cards. Nothing, until a tensor goes over one of them."""
    from flliper.srt import formhp_detach as D

    def report(**traffic):
        def group(name):
            return types.SimpleNamespace(unique_name=name, rank_in_group=0, barlink_comm=types.SimpleNamespace(traffic=traffic.get(name[:-2], {}), state={"achieved": "host"}))

        monkeypatch.setattr(D, "multi_rank_coordinators", lambda _m=None: {"_WORLD": group("world:0"), "_TP": group("tp:0"), "_OLD": types.SimpleNamespace(unique_name="pp:0")})
        monkeypatch.setattr(G, "collect", lambda rank, host: [G.Way("compute", 0, 1, G.BARLINK, 22.9)] + G.of_groups())
        caplog.clear()
        with caplog.at_level(logging.INFO, logger=G.logger.name):
            G.report(lambda x: [x, ("RTX 3080", [])], 0, name="RTX 5090")
        return [(r.levelno, r.getMessage()) for r in caplog.records]

    said = report()
    assert said[1:] == [(logging.INFO, "FORMHP-WAY the ranks' common groups (tp:0 over host, world:0 over host) are no way between cards: 0 tensors since the start. "
                                       "What the ranks tell each other there, numbers and names, comes from the processors"),
                        (logging.INFO, "FORMHP-WAY 1 ways between 2 cards, none over the host's RAM")]
    said = report(world={"all_reduce": [3, 4096]})
    assert "common groups (tp:0 over host) are no way" in said[2][1]
    assert [t for n, t in said if n == logging.ERROR] == ["FORMHP-WAY ERROR group RTX 5090 (rank 0) (tensors of the ranks' common groups) goes over the host's RAM: world:0 over host: 3 collective(s), 4096 B since the start",
                                                          "FORMHP-WAY ERROR 1 of 2 ways between 2 cards go over the host's RAM: group 0->0"]


def test_only_the_decode_group_reports_the_change():
    sched = types.SimpleNamespace(tp_rank=0, tp_size=1, tp_cpu_group=None)
    assert G.flip_report(sched, {}) == G.flip_report(sched, {"FLLIPER_PDFLIP_GROUP": "P"}) == []
    assert [w.purpose for w in G.flip_report(sched, {"FLLIPER_PDFLIP_GROUP": "D"})][-2:] == ["kv", "states"]


def test_pf2b_says_which_way_a_block_goes_from_the_sender_that_stands():
    from flliper.srt import formhp_pf2b_relay as RL

    RL.say_way(4, 1, None)
    RL.say_way(3, 2, object())
    got = {(w.src, w.dst): w for w in G.noted()}
    assert got[4, 1].way == G.BARLINK and got[3, 2].way == G.RAM and RL.ENV in got[3, 2].why
