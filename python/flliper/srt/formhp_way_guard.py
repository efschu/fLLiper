# SPDX-License-Identifier: Apache-2.0
"""FORMHP-WAY (p2p-rest-1228): how bytes get from one card to another, said at the start for every pair and purpose, and an error where they go over the host's RAM.

WHY. Whatever goes from card to card goes natively over the NVIDIA driver or over barlink. Two cards of this rig always have a direct way: barlink's BAR1 between a 5090, a 3080 and a V100,
the NVIDIA driver's own peer to peer between the V100s. Even so the V100s' rows and sums went through host memory since 13.11., the experts that left a V100 did, and a V100's hand-off did since 28.11. Every
one of them stood in the log, as a line like all the others. Here it is an ERROR line, and the last line of the report is the one an acceptance looks for:

    FORMHP-WAY 26 ways between 5 cards, none over the host's RAM
    FORMHP-WAY ERROR 4 of 26 ways between 5 cards go over the host's RAM: compute 0->3, ...

HOW. Whoever opens a way says so where he has checked it with real bytes (:func:`note`: purpose, from, to, way, GB/s, why). What nobody says is asked of the objects that carry the bytes in service
(:func:`collect`): the routes of this rank's exchange, the lanes of the cascade, the groups' transports. Every rank asks its own, the host prints (:func:`report`, collective, at the detach). A way opened later (the
first long prompt opens some) is printed the moment it is noted.

What a processor reads or writes itself is no way between cards and is not asked for: table records, acknowledgements, boards, gloo."""

from __future__ import annotations

import logging
import threading
from typing import Any, Callable, Dict, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)
MARK = "FORMHP-WAY"
BARLINK, NVIDIA, RAM, NONE = "barlink", "nvidia", "ram", "none"
WAYS = (BARLINK, NVIDIA, RAM, NONE)
PURPOSES: Dict[str, str] = {
    "compute": "rows to the experts, their sums back",
    "swap": "experts that change places",
    "supply": "experts for a prompt's pieces",
    "routing": "a piece's routing",
    "handoff": "a prompt's blocks from stage to stage",
    "group": "tensors of the ranks' common groups",
    "weights": "the weights, at the change between prefill and decode",
    "kv": "the K/V, at the change between prefill and decode",
    "states": "the recurrent states, at the change between prefill and decode",
}
#: in a pair: every card of the host, for a purpose whose bytes go from all of them to all
ALL = -1
#: the names the exchange gives its routes (formhp_transport.RoutedExchangeTransport.route_names); one that is not here is unknown, and that is an error too
ROUTES = {"bar1": BARLINK, "pin": BARLINK, "nvidia": NVIDIA, "host_staged": RAM, "shm": RAM}


class Way(NamedTuple):
    purpose: str
    src: int
    dst: int
    way: str
    gbps: Optional[float] = None
    why: str = ""

    @property
    def key(self) -> Tuple[str, int, int]:
        return self.purpose, self.src, self.dst

    @property
    def open(self) -> bool:
        """Nobody can say yet which way it goes: it has not gone."""
        return self.way == NONE


_LOCK = threading.Lock()
_NOTED: Dict[Tuple[str, int, int], Way] = {}
#: what the last report said, on the rank that printed it; the pairs of the exchange that have carried an expert since, and when that was last said
_SAID: List[Way] = []
_SERVICE: Dict[str, Any] = {"used": None, "t": 0.0}
#: of a change between two layouts, by purpose: how many there were, the bytes that came out of RAM, what was said last
_CHANGES: Dict[str, Dict[str, Any]] = {}
#: how the executor's counters of such experts begin (``BufSwapExec._over_ram``)
OVER = "over_ram_"
#: s between two lines about the moves in service while nothing new is to be said
SERVICE_S = 600.0
#: rank -> the card's name, once the report is out: from then on a new way is printed as it is noted
_NAMES: Dict[int, str] = {}


def note(purpose: str, src: int, dst: int, way: str, gbps: Optional[float] = None, why: str = "") -> Way:
    """``src`` -> ``dst`` (ranks) for ``purpose`` goes ``way``. ``gbps`` = measured with real bytes, None = nobody has; ``why`` = the true reason, for a way over RAM. The last word counts; a rate stays with its way."""
    if purpose not in PURPOSES or way not in WAYS:
        raise ValueError(f"{MARK}: purpose {purpose!r} / way {way!r}: known are {sorted(PURPOSES)} and {WAYS}")
    with _LOCK:
        old = _NOTED.get((purpose, int(src), int(dst)))
        if gbps is None and old is not None and old.way == way:
            gbps = old.gbps
        w = _NOTED[purpose, int(src), int(dst)] = Way(purpose, int(src), int(dst), way, None if gbps is None else float(gbps), str(why))
        late = dict(_NAMES) if old is None or (old.way, old.why) != (w.way, w.why) else {}
    if late:
        _say(w, late, {})
    return w


def noted() -> List[Way]:
    with _LOCK:
        return list(_NOTED.values())


def forget() -> None:
    """For the tests: a process that has noted and reported nothing."""
    with _LOCK:
        _NOTED.clear()
        _NAMES.clear()
        _SAID.clear()
        _CHANGES.clear()
        _SERVICE.update(used=None, t=0.0)


def over_ram(ways: Iterable[Way]) -> List[Way]:
    """Those that go over the host's RAM. Every one is an error: between two cards of a host there is a direct way."""
    return [w for w in ways if w.way == RAM]


# ---- what the objects say that carry the bytes ---------------------------------------------------------------------------------------------------------
def of_transport(transport: Any, rank: int, host_rank: int = 0) -> List[Way]:
    """The exchange's routes out of ``rank`` that carry bytes: from the host its rows to every partner, from a partner its sums to the host. [] = a transport without routes (one process, a test)."""
    names = getattr(transport, "route_names", None)
    out = []
    for dst, name in sorted((names() if callable(names) else {}).items()):
        if int(host_rank) not in (int(rank), int(dst)):
            continue
        way = ROUTES.get(str(name), RAM)
        out.append(Way("compute", int(rank), int(dst), way, None, "" if way != RAM else "the exchange's route is " + (f"{name}" if name in ROUTES else f"{name!r}, which nobody here knows")))
    return out


def of_lanes(lanes: Any, peers: Sequence[int], members: Sequence[int], host_rank: int = 0) -> List[Way]:
    """The cascade's ways, on the host: every ordered pair of cards. ``peers`` = the partners' ranks in their seats' order, ``members`` = the V100s among them."""
    if lanes is None:
        return []
    paths, has = getattr(lanes, "paths", None), getattr(lanes, "has_seat", None)
    ranks, v100 = [int(host_rank)] + [int(p) for p in peers], {int(m) for m in members}
    seat = {int(host_rank): -1, **{int(p): i for i, p in enumerate(peers)}}
    out = []
    for a in ranks:
        for b in ranks:
            if a == b:
                continue
            s, d, rate, why = seat[a], seat[b], None, ""
            read, write = (getattr(paths, "gbps", None) or {}).get((d, s)), (getattr(paths, "writes", None) or {}).get((s, d))
            if paths is not None and paths.ok(d, s):
                direct, rate = True, read
            elif paths is not None and paths.takes(s, d):
                direct, rate = True, write
            else:
                direct = -1 in (s, d) and callable(has) and bool(has(max(s, d)))
            if not direct:
                why = (getattr(paths, "why", None) or {}).get((d, s)) or ("no pair but the 5090's with a 3080 is open" if paths is None else "the start opened no way for this pair")
            out.append(Way("swap", a, b, RAM if not direct else NVIDIA if a in v100 and b in v100 else BARLINK, rate, why))
    return out


def _groups(module: Any = None) -> List[Tuple[int, str, str, int, int]]:
    """Of every common group of this rank that counts its tensors: (rank in it, name, transport, collectives, bytes) since the start."""
    from flliper.srt import formhp_detach as D

    out = []
    for name, c in D.multi_rank_coordinators(module).items():
        comm = getattr(c, "barlink_comm", None)
        traffic = getattr(comm, "traffic", None)
        if traffic is not None:
            n, b = (sum(v[i] for v in traffic.values()) for i in (0, 1))
            out.append((int(getattr(c, "rank_in_group", 0) or 0), str(getattr(c, "unique_name", name)), str((getattr(comm, "state", None) or {}).get("achieved", "?")), n, b))
    return out


def of_groups(module: Any = None) -> List[Way]:
    """The ranks' common groups: [] = no tensor has gone over one. One that carried some over host memory is an error with its bytes; a group has no pairs, so it stands as this rank's way to itself."""
    return [Way("group", me, me, BARLINK if by in ("bar1", "matrix") else RAM, None, f"{name} over {by}: {n} collective(s), {b} B since the start") for me, name, by, n, b in _groups(module) if n]


def collect(rank: int, host_rank: int = 0, *, runtime: Any = None, lanes: Any = None, peers: Optional[Sequence[int]] = None, members: Optional[Sequence[int]] = None, module: Any = None) -> List[Way]:
    """What this rank can say. A part that cannot be asked is named and leaves the others."""
    got: Dict[Tuple[str, int, int], Way] = {}

    def ask(what: str, f: Callable[[], Iterable[Way]]) -> None:
        try:
            for w in f():
                # two words about one way: the one over RAM stands, an error is never talked away
                if w.key not in got or w.way == RAM:
                    got[w.key] = w
        except Exception as exc:  # noqa: BLE001 -- an instrument
            logger.warning("%s rank %d: the %s could not be asked: %s: %s", MARK, rank, what, type(exc).__name__, exc)

    def exchange() -> List[Way]:
        rt = runtime
        if rt is None:
            from flliper.srt import formhp_worker_forward as fw

            rt = fw.get_formhp_host_runtime() if rank == host_rank else fw.get_formhp_peer_runtime()
        if rank != host_rank:
            return of_transport(getattr(getattr(rt, "exchange", None), "transport", None), rank, host_rank)
        from flliper.srt.layers.moe.formhp_lane import host_exchanges

        return [w for ex in host_exchanges(rt) for w in of_transport(getattr(ex, "transport", None), rank, host_rank)]

    def cascade() -> List[Way]:
        if rank != host_rank:
            return []
        from flliper.srt import formhp_topology as topo

        bar, p, m = lanes, peers, members
        if bar is None:
            from flliper.srt import formhp_pf2b_boot as boot

            bar = getattr(getattr(boot.host_cascade(), "mailbox", None), "bar", None)
        if p is None:
            from flliper.srt.distributed import parallel_state as ps

            world = topo.world_of(ps.get_tp_group())
            p, m = topo.peer_ranks(world), topo.member_ranks(world)
        return of_lanes(bar, p, m or (), host_rank)

    ask("exchange", exchange)
    ask("cascade", cascade)
    ask("groups", lambda: of_groups(module))
    for w in noted():                                        # who has opened a way and checked it knows best, and has the rate
        asked = got.get(w.key)
        got[w.key] = w if asked is None or w.way == RAM or w.purpose == "swap" or asked.way != RAM else asked
    return list(got.values())


# ---- the report ----------------------------------------------------------------------------------------------------------------------------------------
def card_name(device: Any = None) -> str:
    import torch

    if not torch.cuda.is_available():
        return "cpu"
    return torch.cuda.get_device_name(device).replace("NVIDIA ", "").replace("GeForce ", "").replace("Tesla ", "").split("-SXM")[0].split("-PCIE")[0]


def _card(r: int, names: Mapping[int, str]) -> str:
    return "every card" if r == ALL else f"{names.get(r, 'card')} (rank {r})"


def _pair(w: Way) -> str:
    return w.purpose + ("" if w.src == w.dst == ALL else f" {w.src}->{w.dst}")


def _say(w: Way, names: Mapping[int, str], rates: Mapping[Tuple[int, int, str], Tuple[float, str]]) -> None:
    what = f"{w.purpose} {_card(w.src, names)}" + (f" -> {_card(w.dst, names)}" if w.src != w.dst or w.src == ALL and w.purpose != "group" else "")
    if w.way == RAM:
        logger.error("%s ERROR %s (%s) goes over the host's RAM: %s", MARK, what, PURPOSES[w.purpose], w.why or "nobody said why")
        return
    if w.open:
        logger.info("%s %s (%s): not known yet%s", MARK, what, PURPOSES[w.purpose], f" -- {w.why}" if w.why else "")
        return
    rate, by = (w.gbps, "") if w.gbps is not None else rates.get((w.src, w.dst, w.way), (None, ""))
    logger.info("%s %s (%s): %s%s%s", MARK, what, PURPOSES[w.purpose], w.way, ", no rate measured" if rate is None else f", {rate:.1f} GB/s"
                + (f" (measured for {by})" if by else ""), f" -- {w.why}" if w.why else "")


def _verdict(ways: Sequence[Way], cards: int) -> None:
    """The line an acceptance looks for. It may come again, corrected by what has happened since: the last one counts, and one with ways that are not known yet is no pass."""
    bad, open_ = over_ram(ways), [w for w in ways if w.open]
    rest = f"; {len(open_)} not known yet: " + ", ".join(map(_pair, open_)) if open_ else ""
    if bad:
        logger.error("%s ERROR %d of %d ways between %d cards go over the host's RAM: %s%s", MARK, len(bad), len(ways), cards, ", ".join(map(_pair, bad)), rest)
    else:
        logger.info("%s %d ways between %d cards, none over the host's RAM%s", MARK, len(ways), cards, rest)


def report(gather: Callable[[Any], Sequence[Any]], rank: int, host_rank: int = 0, *, name: Optional[str] = None, ways: Optional[Sequence[Way]] = None) -> List[Way]:
    """COLLECTIVE: every rank gives its ways, the host prints a line a way and the verdict. -> all of them, on every rank."""
    mine = list(collect(rank, host_rank) if ways is None else ways)
    try:
        said = name or card_name()
    except Exception:  # noqa: BLE001
        said = "card"
    every = list(gather((said, [tuple(w) for w in mine])))
    names, got = {r: str(n) for r, (n, _w) in enumerate(every)}, {}
    for _n, some in every:
        for t in some:
            w = Way(*t)
            if w.key not in got or w.way == RAM:
                got[w.key] = w
    order = list(PURPOSES)
    out = sorted(got.values(), key=lambda w: (order.index(w.purpose), w.src, w.dst))
    if rank == host_rank:
        rates = {(w.src, w.dst, w.way): (w.gbps, w.purpose) for w in out if w.gbps is not None}
        for w in out:
            _say(w, names, rates)
        if ways is None:
            _say_silent_groups()
        _verdict(out, len(names))
    with _LOCK:
        _NAMES.update(names)
        _SAID[:] = out
    return out


def _say_silent_groups() -> None:
    """The common groups that stand and have carried no tensor, whatever they would run over: no way between cards, and said so, or a reader who finds "over host" in the log has to guess."""
    try:
        silent = [f"{name} over {by}" for _me, name, by, n, _b in _groups() if not n]
    except Exception as exc:  # noqa: BLE001 -- an instrument
        logger.warning("%s the common groups could not be asked: %s: %s", MARK, type(exc).__name__, exc)
        return
    if silent:
        logger.info("%s the ranks' common groups (%s) are no way between cards: 0 tensors since the start. What the ranks tell each other there, numbers and names, comes from the processors",
                    MARK, ", ".join(sorted(silent)))


def _ranks(direction: str) -> Optional[Tuple[int, int]]:
    """"host>peer1", "host>seat0" -> (0, 1); None = one end is no card."""
    def rank(x: str) -> Optional[int]:
        if x == "host":
            return 0
        kind, n = x[:4], x[4:]
        return int(n) + (kind == "seat") if kind in ("peer", "seat") and n.isdigit() else None

    a, _, b = direction.partition(">")
    a, b = rank(a), rank(b)
    return None if a is None or b is None else (a, b)


def service(moves: Mapping[str, int], stats: Optional[Mapping[str, Any]] = None, now: Optional[float] = None) -> str:
    """The exchange in service, asked where the cascade writes its own summary: ``moves`` = its totals by direction ("host>peer1", "peer1>peer2", "cpu>host" ...), ``stats`` = the executor's counters: it counts under
    "over_ram_<from>><to>" what it did send over RAM from one card to another, however open the way was at the start. A line when a pair carries its first expert or its first one over RAM, and every :data:`SERVICE_S`:
    the moves of every pair the start has opened, and by name those that are open and have carried none. "" = nothing to say."""
    import time

    done: Dict[Tuple[int, int], int] = {}
    over: Dict[Tuple[int, int], int] = {}
    for to, some in ((done, moves), (over, {str(k)[len(OVER):]: n for k, n in (stats or {}).items() if str(k).startswith(OVER)})):
        for k, n in some.items():
            p = _ranks(str(k))
            if p is not None and int(n):
                to[p] = to.get(p, 0) + int(n)
    now = time.monotonic() if now is None else float(now)
    with _LOCK:
        ways = {(w.src, w.dst): w for w in _SAID if w.purpose == "swap"}
        for p, n in done.items():                            # (what the start found no way for went over RAM, whoever counts)
            if p in ways and ways[p].way == RAM:
                over[p] = max(over.get(p, 0), n)
        used, state = {p for p in done if p in ways}, (frozenset(p for p in done if p in ways), frozenset(over))
        if not ways or (state == _SERVICE["used"] and now - float(_SERVICE["t"]) < SERVICE_S):
            return ""
        _SERVICE.update(used=state, t=now)
    each = ", ".join(f"{a}->{b} {done.get((a, b), 0)}" + (f" ({over[a, b]} OVER RAM)" if (a, b) in over else "") for a, b in sorted(used | set(over)))
    idle = [f"{a}->{b}" for a, b in sorted(ways) if (a, b) not in used and (a, b) not in over]
    text = f"IN SERVICE swap, moves since the start: {each or 'none'}" + (f"; open, 0 moves: {', '.join(idle)}" if idle else "")
    logger.log(logging.ERROR if over else logging.INFO, "%s %s%s", MARK, "ERROR " if over else "", text)
    return text


# ---- a server that changes between a layout for prefill and one for decode (pdflip) ----------------------------------------------------------------------
def of_flip(rank: int, lanes: Any, groups: Optional[Mapping[str, Mapping[str, Any]]] = None, *, pairs: Sequence[Tuple[int, int]] = (), missing: str = "", changes: bool = True) -> List[Way]:
    """What rank ``rank`` of the decode group can say: the lanes its weights leave over (``pdflip.bar1_lanes.Bar1Lanes``: mapped, or refused with a reason) and, rank 0 for all, the common groups, the K/V and the
    recurrent states: which way those two go nobody knows before they have gone (:func:`change`). ``lanes`` None = this rank has none: what it sends over ``pairs`` goes over RAM, ``missing`` is the reason.
    ``changes`` False = both groups stay awake: the common groups are all there is to say."""
    out = []
    for k, (s, d) in enumerate((getattr(lanes, "cross_pairs", None) or pairs) if changes else ()):
        key = f"p{k}"
        if int(s) != int(rank):
            continue
        if key in getattr(lanes, "peers", ()):
            out.append(Way("weights", int(s), int(d), BARLINK))
        elif lanes is None or key in lanes.refusals:
            out.append(Way("weights", int(s), int(d), RAM, None, str(missing if lanes is None else lanes.refusals[key])))
        else:                                                # (its thread is still at it; a lane nobody speaks of would be missing from the count and from the errors)
            out.append(Way("weights", int(s), int(d), NONE, None, "its lane is still being opened, the line PDFLIP-BAR1 setup says how that ended"))
    if int(rank) == 0:
        for name, e in sorted((groups or {}).items()):
            by = str(e.get("achieved", "?"))
            direct = by in ("bar1", "matrix")
            out.append(Way("group", ALL, ALL, BARLINK if direct else RAM, None, f"{name} over {by}" + ("" if direct else f" (asked for {e.get('requested', '?')}: {e.get('reason') or 'no reason said'})")))
        for what in ("kv", "states") if changes else ():     # (no switch says what went where: :func:`change` does, once a change has been)
            out.append(Way(what, ALL, ALL, NONE, None, "known when the first change is over"))
    # one line for all groups that stand well; one that does not has its own
    fine = [w for w in out if w.purpose == "group" and w.way != RAM]
    if len(fine) > 1:
        out = [w for w in out if w not in fine] + [Way("group", ALL, ALL, BARLINK, None, ", ".join(w.why for w in fine))]
    return out


def change(what: str, ram_bytes: int, room_bytes: int, rank: Optional[int] = None) -> Way:
    """A change between the two layouts is over on this rank. ``what`` ("kv", "states", "weights"): of the bytes that lay on a card when it began, ``ram_bytes`` came to this one out of the host's RAM; ``room_bytes`` =
    what was free here for them at that moment. What lay on no card any more (it came back from L2 or the disk) is not counted by the caller. Said at every change, with 0 too: a purpose nobody speaks of stays open,
    and an open one is no pass. An ERROR where they would have had room; on a full card the bytes are named and that is all."""
    n, room = int(ram_bytes), int(room_bytes)
    if n < 0 or room < 0 or what not in ("kv", "states", "weights"):
        raise ValueError(f"{MARK}: change({what!r}, {ram_bytes}, {room_bytes})")
    if rank is None:
        import torch.distributed as dist

        rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
    wrong = n > 0 and room >= n
    with _LOCK:
        c = _CHANGES.setdefault(what, {"n": 0, "bytes": 0, "said": None})
        c["n"], c["bytes"] = c["n"] + 1, c["bytes"] + n
        first, c["said"] = c["said"] is None or c["said"] != (wrong, n > 0), (wrong, n > 0)
        names, at = dict(_NAMES), c["n"]
    why = f"change {at}: " + ("nothing that lay on a card came out of the host's RAM" if not n else f"{n / 1e6:.0f} MB that lay on a card came out of the host's RAM, {room / 1e6:.0f} MB were free here"
                              + ("" if wrong else ": the card was full"))
    w = Way(what, ALL, int(rank), RAM if wrong else BARLINK, None, why)
    with _LOCK:
        _NOTED[w.key] = w
        for i, old in enumerate(_SAID):
            if old.purpose == what and old.open:
                _SAID[i] = w
        left = [x for x in _SAID if x.open]
        told = list(_SAID)
    if first or wrong:
        _say(w, names, {})
        if told and not left:
            _verdict(told + [x for x in noted() if x.purpose == what and x.key not in {y.key for y in told}], len(names))
    return w


def one_group() -> bool:
    """Form B: ONE group on all cards, which calls itself D all the same (the cache's rules go by that name). It changes to no other group. The very question by which the lanes of a change are built or left out, so
    that this report is silent exactly where no lane is due -- and never because one is missing. The environment answers it, on every rank alike."""
    from flliper.srt.managers.scheduler_components.weight_updater import _formhp_no_flip

    return _formhp_no_flip()


def _no_lanes() -> str:
    """Why this rank, whose server does change, has no lanes for its weights."""
    from flliper.srt.pdflip import bar1_lanes, weight_exchange

    if not weight_exchange.exchange_armed():
        return f"the weights come out of the host's RAM at every change ({weight_exchange.WEIGHT_SOURCE_ENV}={weight_exchange.weight_source()})"
    if not bar1_lanes.lanes_on():
        return f"the lanes are switched off ({bar1_lanes.ENV_ON}=0)"
    return "this rank has built no lanes, its line PDFLIP-BAR1 says why"


def flip_report(sched: Any, env: Optional[Mapping[str, str]] = None) -> List[Way]:
    """COLLECTIVE over the decode group of a server that has one for prefill beside it, at its start (the prefill group has no lanes yet, the decode's windows come later). [] = not that group, or a server of one
    group (:func:`one_group`): its report comes at the detach. A server that changes and has no lanes says so with an error a pair. Never raises for what cannot be asked."""
    import os

    env = os.environ if env is None else env
    if str(env.get("FLLIPER_PDFLIP_GROUP", "")).strip().upper() != "D" or one_group():
        return []
    rank, world, group = (getattr(sched, k, d) for k, d in (("tp_rank", 0), ("tp_size", 1), ("tp_cpu_group", None)))
    ps = getattr(sched, "ps", None)
    rank, world = int(getattr(ps, "tp_rank", rank) or 0), int(getattr(ps, "tp_size", world) or 1)
    mine: List[Way] = []
    try:
        from flliper.srt.distributed.device_communicators import barlink
        from flliper.srt.pdflip import bar1_lanes
        from flliper.srt.pdflip.weight_exchange_region import CROSS_PAIRS

        lanes = next(iter(bar1_lanes.LIVE), None)
        mine = of_flip(rank, lanes, barlink.group_states(), pairs=[p for p in CROSS_PAIRS if max(p) < world], missing=_no_lanes() if lanes is None else "",
                       changes=str(env.get("FLLIPER_PDFLIP_DUAL_LAYOUT", "")).strip() != "1")       # (the dual layout keeps both groups awake and never changes)
    except Exception as exc:  # noqa: BLE001 -- an instrument
        logger.warning("%s rank %d: the change's ways could not be asked: %s: %s", MARK, rank, type(exc).__name__, exc)

    def gather(x: Any) -> List[Any]:
        if world <= 1 or group is None:
            return [x]
        import torch.distributed as dist

        every: List[Any] = [None] * world
        dist.all_gather_object(every, x, group=group)
        return every

    return report(gather, rank, 0, ways=mine)
