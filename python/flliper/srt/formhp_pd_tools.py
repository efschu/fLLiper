# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PD, the pipeline put together out of what every process has: the tools of a partner card's stage (``formhp_pd_stage.Tools``), and the host's line (``formhp_pd_line.Line``).

A partner card computes blocks in a room it takes from its experts for the length of a prompt (``formhp_pd_room``): their dense weights, the place a piece comes to and is computed in, the ring of the experts that come
(``formhp_pd_store``, ``formhp_pd_supply``), and what the arithmetic needs beside it. What a block computes is the model's (:class:`Kind`, one a family of models); how a piece travels is the links' (``formhp_pd_link``).

Ranks: 0 = the host's card, 1 + s = the partner card of seat s. The same count everywhere in the pipeline.

What waits for an idle card (page-locking memory, streams, the first launches) happens at the boot in front of the card's first round (``formhp_pd_stage.rehearse``) or, where it needs what the host makes later, when the
first prompt opens and the card's round has left it."""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import torch

from flliper.srt.formhp_pd_plan import Segment

logger = logging.getLogger(__name__)
MARK = "FORMHP-PD"
#: 0 = no pipeline, 1 = the server goes by the measured times, 2 = whenever a prompt is long enough for two pieces
ENV, ENV_CUT, ENV_ROWS, ENV_RING = "FLLIPER_FORMHP_PD_LINE", "FLLIPER_FORMHP_PD_CUT", "FLLIPER_FORMHP_PD_LINE_ROWS", "FLLIPER_FORMHP_PD_LINE_RING"
LEVEL = 1
#: how many places for a piece a partner card has: with a second one the next piece comes while this one is computed, or waits for home
ENV_PLACES, PLACES = "FLLIPER_FORMHP_PD_PLACES", 1
#: the plan's word (``Plan.parts``) that the experts of a card's blocks stay with it for the length of a prompt, as far as there is room, and the switch: 1 = so, 0 = they come once a piece (not set: GGUF experts stay)
STAY, ENV_STAY = "stay", "FLLIPER_FORMHP_PD_STAY"
#: experts of a partner card's ring, and of one of its waves
RING, WAVE = 48, 16
#: what the working memory is larger than all that stands in it at a time: torch keeps what was freed in the pieces it was asked in, and gives none of a private pool's back for a request that fits into no piece (% of it, and
#: bytes); and what a packet's small parts take beside the streams
SPLIT, SLACK, SMALL = 15, 128 << 20, 4 << 20
#: s a card waits for the last copies of others into its room
TOUCH_S = 10.0


def level() -> int:
    """Asked in front of every long prompt, whatever model, and by every partner card at the boot: 0 = no prompt goes through all cards. Always so where a decode may compute beside a prompt (:func:`_beside`)."""
    try:
        asked = max(0, min(2, int((os.environ.get(ENV) or "").strip() or LEVEL)))
    except ValueError:
        asked = LEVEL
    return 0 if asked and (_others() or _beside()) else asked


_SAID: List[bool] = []                                       # (why there is no pipeline has been said in this process)


def _others() -> bool:
    """Are the experts of a format wide pieces have no kernel for? Then neither the host nor a partner card begins with one: a prompt goes the way of the runtime's passes, and the log says so at the boot."""
    from flliper.srt.formhp_pd_form import no_kernel

    why = no_kernel()
    if why is not None and "others" not in _WHY:
        _WHY.add("others")
        logger.warning("%s LINE off: %s: long prompts are read in passes with the partner cards", MARK, why)
    return why is not None


_WHY: set = set()


def _beside() -> bool:
    """May a decode compute while a prompt does (``formhp_pdconc``: FLLIPER_FORMHP_PREFILL_FIRST=0)? For a prompt that goes through them all cards let experts go, and others live in the rows of some, until it is through:
    a decode beside it would read those, and nothing would say so."""
    from flliper.srt import formhp_prefill_first

    if not formhp_prefill_first.pdconc_env_on():
        return False
    if not _SAID:
        _SAID.append(True)
        logger.warning("%s LINE off: %s=0 lets a decode compute beside a prompt, and it would read experts that have made room for a prompt that goes through all cards: long prompts go another way", MARK, formhp_prefill_first.ENV)
    return True


def stays() -> bool:
    """HOST, asked in front of every long prompt."""
    from flliper.srt import formhp_pd_form as form

    text = (os.environ.get(ENV_STAY) or "").strip().lower()
    return form.gguf() if not text else text not in ("0", "false", "off", "no")


def stock_ledger_gib(plan: Any, model_dir: str = "") -> float:
    """For the host's RAM ledger (``formhp_plan.host_ram_ledger``): GiB the partner cards may keep for experts that make room (``formhp_pd_room.keep_stock``), at the most: those of the layers no piece runs through, by their part
    of the layers. 0 where experts come with every piece. (A card whose driver takes less, or a host without the RAM, keeps less: the card's own line says how much.)"""
    from flliper.srt.formhp_pd_room import stock_most

    most = stock_most()
    if most == 0 or not stays() or not level():
        return 0.0
    if not model_dir:
        from flliper.srt.runtime_context import get_server_args

        model_dir = get_server_args().model_path
    kind, layers = kind_of(model_dir), int(plan.geometry.num_layers)
    if kind is None or layers <= kind.tables:
        return 0.0
    each = [float(g) * (layers - kind.tables) / layers for g in plan.expert_gib[1:]]
    return sum(each if most is None else (min(g, most / 2**30) for g in each))


def cut_of(text: str) -> Tuple[Segment, ...]:
    """"0:3 3:1 1:4 .." = rank:blocks, one segment behind the other."""
    out, at = [], 0
    for one in text.replace(",", " ").split():
        rank, _, n = one.partition(":")
        out.append(Segment(int(rank), at, at + int(n)))
        at = out[-1].end
    if not out or any(s.end <= s.first or s.rank < 0 for s in out):
        raise ValueError(f"{MARK}: {text!r} is no cut (rank:blocks ..)")
    return tuple(out)


def _end(order: Any) -> int:
    """Tokens of the whole prompt."""
    first, n, _tail = order.pieces[-1]
    return int(first) + int(n)


def places_of(plan: Any) -> int:
    """Places for a piece on every partner card, by the host's word for this prompt."""
    return max(1, int(plan.parts.get("places", 1)))


def _whole(n: int) -> int:
    return -(-int(n) // 4096) * 4096


class _Places:
    """A room as the links look at it: ``streams`` in as many places as the plan says, the other regions as they are."""

    def __init__(self, room: Any, places: int):
        self.room, self.n = room, places

    def __contains__(self, name: str) -> bool:
        return name in self.room

    def __getitem__(self, name: str) -> Any:
        r = self.room[name]
        if name != "streams" or self.n == 1:
            return r
        per = int(r.numel()) // self.n // 4096 * 4096
        return [r[i * per: (i + 1) * per] for i in range(self.n)]


def cut_text(cut: Sequence[Segment]) -> str:
    return " ".join(f"{s.rank}:{s.end - s.first}" for s in cut)


class Kind(NamedTuple):
    """What a family of models brings. ``stage()`` -> its stage on a partner card (``StageModel``)."""
    stage: Callable[[], Any]
    hidden: int
    inter: int
    experts: int                                             # of a block
    blocks: int                                              # a prompt's pieces run through 0 .. blocks - 1
    shards: int = 2                                          # matrices in an expert's first product (1 = not gated)
    cut: str = ""                                            # who computes what where nobody has said otherwise (:func:`cut_of`)
    layers: Optional[Mapping[int, int]] = None               # {block: the number of its experts' layer in the tables and arenas}, a block without experts is not in it; None = every block has some, by its own number

    def layers_of(self, blocks: Sequence[int]) -> List[int]:
        """The experts' layers of ``blocks``, in their order."""
        return [int(b) for b in blocks] if self.layers is None else [self.layers[b] for b in blocks if b in self.layers]

    @property
    def tables(self) -> int:
        """The layers of the experts' tables."""
        return self.blocks if self.layers is None else len(self.layers)

    def numbered(self, supply: Any) -> Any:
        """``supply`` for callers that count the model's blocks (the line, the service, the model's stage)."""
        if self.layers is not None:
            at, begin, lay, add = self.layers, supply.begin, supply.lay, supply.add
            supply.begin = lambda blocks, *a, **k: begin(self.layers_of(blocks), *a, **k)
            supply.lay = lambda block, *a, **k: lay(at[block], *a, **k)
            supply.add = lambda block, *a, **k: add(at[block], *a, **k)
        return supply


def kind_of(model_dir: str) -> Optional[Kind]:
    """By the checkpoint's own words; None = a model without stages."""
    import json

    try:
        with open(os.path.join(model_dir, "config.json")) as f:
            c = json.load(f)
    except (OSError, ValueError):
        return None
    if (c.get("architectures") or [""])[0] == "DeepseekV41ForCausalLM":
        from flliper.srt.models import deepseek_v41 as D
        from flliper.srt.models import deepseek_v41_keep as keep
        from flliper.srt.models import deepseek_v41_pd as PD
        from flliper.srt.models import deepseek_v41_stage as M

        cfg = D.V41Config.from_dir(model_dir)
        return Kind(lambda: M.Stage(cfg, dense=M.Dense(cfg, model_dir, back=keep.BACK)), cfg.hidden, cfg.inter, cfg.experts, max(cfg.kv_sources), cut=PD.CUT)
    if (c.get("architectures") or [""])[0] == "MistralLarge5ForCausalLM":
        import importlib

        name = "flliper.srt.models.ml5_stage"                # (loaded for this family alone)
        try:
            return importlib.import_module(name).kind(model_dir)
        except ModuleNotFoundError as exc:
            if exc.name != name:
                raise
            return None                                      # (nobody has written its stages yet: long prompts go another way there, and no start calls that a failure)
    return None


# ---- a partner card --------------------------------------------------------------------------------------------------------------------------------------
class CardTools:
    """``rank``'s, for a stage of ``kind``. All calls come from the thread that computes the stage."""

    def __init__(self, kind: Kind, rank: int, device: Any, ring: int = RING):
        self.kind, self.rank, self.device, self.ring = kind, int(rank), torch.device(device), int(ring)
        self.stream = torch.cuda.Stream(self.device) if self.device.type == "cuda" else None
        self.model = kind.stage()
        ready = getattr(getattr(self.model, "dense", None), "ready", None)
        if callable(ready):
            ready(self.device)                               # (what stays for good, outside any prompt's memory)
        self.kernel: Any = None
        self.station: Any = None
        #: of the prompt that is open: the card's store, its ends of the links
        self.here: Any = None
        self.hung: Any = None
        #: slots of its ring behind those that turn: whoever comes there stays for the prompt (``formhp_pd_supply.Supply.keep``)
        self.stay = 0
        #: {places for a piece: {"first:end": what a stage of these blocks takes}} (:meth:`gives`), and how many places there were when this was said last
        self.said: Dict[int, Dict[str, Tuple[float, float, float, float]]] = {}
        self.places = 0
        self.new, self.saying = False, threading.Lock()      # (the thread that keeps the RAM says it, too)
        self.again: Optional[Callable[[], None]] = None      # (says it again; while a prompt runs: behind it)

    # -- what the host's plan goes by
    def begins(self) -> None:
        """The card has been rehearsed and stands by: from here on this process keeps RAM for the experts that make room, and says what it has to give (:func:`gives_path`), again whenever that changes. Never raises."""
        from flliper.srt import formhp_pd_room as R

        try:
            c, self.places = R.card(self.rank), _places_now()
            below = set(self.kind.layers_of(range(self.kind.blocks)))
            above = [l for l in sorted(c.layers, reverse=True) if l not in below]
            self._say(c, above)
            self.again = lambda: self._say(c, above)
            if stays():
                R.keep_stock(c, above, self.again)
        except Exception as exc:  # noqa: BLE001 -- the host plans without this card's word: experts come with every piece then
            logger.warning("%s card %d does not say what it can keep for a prompt: %s: %s", MARK, self.rank, type(exc).__name__, str(exc)[:200])

    def _say(self, c: Any, above: Sequence[int]) -> None:
        path = gives_path(self.rank)
        if not os.path.exists(path):
            import atexit

            atexit.register(lambda: os.path.exists(path) and os.unlink(path))
        with self.saying:
            with open(f"{path}.new", "w") as f:
                f.write(self.gives(c, above).said())
            os.replace(f"{path}.new", path)

    def gives(self, c: Any, above: Sequence[int]) -> Any:
        """``formhp_pd_room.Gives``, by :meth:`sizes` itself: it is linear in the tokens of a piece, of the prompt and in front of it from some thousand on."""
        from flliper.srt import formhp_pd_room as R
        from flliper.srt.formhp_pd_plan import Plan
        from flliper.srt.formhp_pd_stage import StageOrder

        above = [(int(c.layers[l].nbytes), R.row_bytes(c.layers[l]) * len(c.live(l))) for l in above]
        places = self.places or _places_now()
        if places in self.said:                              # (what a stage takes is the same as long as the process lives)
            return R.Gives(above, 0 if c.stock is None else c.stock.nbytes, self.said[places])
        n, last = (8192, 32768), self.kind.blocks
        others = sorted({s.rank for s in cut_of(self.kind.cut)} - {0, self.rank}) if self.kind.cut else []

        def takes(a: int, e: int, width: int, tokens: int, before: int) -> int:
            cut = [Segment(0, 0, a), Segment(self.rank, a, e), *(Segment(r, e, e) for r in others), Segment(0, e, last)]                # (what goes home of a piece passes the cards behind)
            order = StageOrder(Plan(tuple(cut), width, 0.0, {"places": float(places)}), width, 0, 1, ((before, width, 0), (tokens - width, width, 1)))
            return sum(self.sizes(order, range(a, e), width, window=WINDOW).values())

        stage = {}
        for a in range(1, last):
            for e in range(a + 1, min(last - 1, a + LONGEST) + 1):
                at = takes(a, e, n[0], 1 << 17, 0)
                per = (takes(a, e, n[1], 1 << 17, 0) - at) / (n[1] - n[0])
                more, front = (takes(a, e, n[0], 1 << 20, 0) - at) / ((1 << 20) - (1 << 17)), (takes(a, e, n[0], 1 << 17, 1 << 16) - at) / (1 << 16)
                stage[f"{a}:{e}"] = at - per * n[0] - more * (1 << 17), per, more, front
        self.said[places] = stage                            # (whole, or not at all)
        return R.Gives(above, 0 if c.stock is None else c.stock.nbytes, stage)

    # -- the room
    def _kernel(self) -> Any:
        if self.kernel is None:
            from flliper.srt.formhp_pd_form import kernel

            self.kernel = kernel(self.device, self.kind.hidden, self.kind.inter, self.kind.shards)
        return self.kernel

    def _layers(self, blocks: Sequence[int]) -> List[int]:
        """The experts' layers of ``blocks``; of blocks that have none (a rehearsal's) any one, for the form of an expert."""
        return self.kind.layers_of(blocks) or [0]

    def _expert_parts(self, blocks: Sequence[int]) -> Tuple[int, int]:
        """Bytes of an expert's two parts in the ring."""
        from flliper.srt.layers.moe.formhp_peer_cold import SHARE

        gu, down = SHARE["share"].geometry_of(self._layers(blocks)[0])[:2]
        return int(torch.Size(gu).numel()), int(torch.Size(down).numel())

    def _expert_bytes(self, blocks: Sequence[int]) -> int:
        return sum(self._expert_parts(blocks))

    def sizes(self, order: Any, blocks: Sequence[int], width: int, stay: int = 0, window: Optional[int] = None) -> Dict[str, int]:
        """Bytes of the room's regions for pieces of ``width`` tokens: the dense weights, the compressed rows of the whole prompt, the one place a piece comes to, the ring (with ``stay`` slots that do not turn), and what is
        allocated while a segment runs."""
        b, first, front = self.model.bytes(blocks, width, _end(order)), order.pieces[0][0], sum(s.rank != 0 for s in order.plan.cut)
        places = 1 if self._alone(order) else places_of(order.plan)
        work = b["work"] + int(self._kernel().bytes) + (b["link"] if self._alone(order) else 0)              # (a rehearsal's pieces come from nowhere: they are made in the working memory)
        return {"weights": b["weights"], "tables": b["tables"], "streams": places * _whole(b["link"] + b["table"] * first + front * b["home"] + SMALL), "ring": ((order.ring or self.ring) + stay) * self._expert_bytes(blocks),
                "work": work + work * SPLIT // 100 + SLACK, **({"window": n} if (n := self._window(order.plan) if window is None else window) else {})}

    def _alone(self, order: Any) -> bool:
        """Is this the rehearsal? Nobody else is there then."""
        return {s.rank for s in order.plan.cut} == {self.rank}

    def _window(self, plan: Any) -> int:
        """What goes to a card nobody writes to passes through the memory of one that others see (0 = nothing does)."""
        from flliper.srt import formhp_pd_link as L

        paths, _own, ranks = _neighbours(self.rank)
        return int(L.window_bytes(plan, self.rank, L.ways(paths, ranks)))

    def room(self, order: Any, blocks: Sequence[int], alone: Callable[[], Any]) -> Any:
        """... and the ring in it, with the tables a kernel finds its places by: these are kept for good, so they are made out here, not in the room."""
        from flliper.srt import formhp_pd_room as R

        if self.again is not None and not self._alone(order) and places_of(order.plan) != self.places:                         # (the switch was turned: the next plan goes by these)
            self.places, self.new = places_of(order.plan), True
        turns, late = int(order.ring or self.ring), None
        self.stay = self._stays(order, blocks)
        if self.stay:
            gu, down = self._expert_parts(blocks)
            late = R.Late("ring", lambda a, b: slot_of(a, b, turns, turns + self.stay, gu, down))
        room = R.rooms(order.plan, lambda width: self.sizes(order, blocks, width, self.stay), rank=self.rank, alone=alone, late=late)
        logger.info("%s ROOM card %d: the states of its rows are %s", MARK, self.rank, "there" if getattr(getattr(room, "card", None), "ing", None) is not None else "not there")
        try:
            self._ring(order, blocks, room)
        except BaseException:                                # (whoever had moved in goes home first. If that fails, or the room's own experts do not come home, this is what is said: the card is lost)
            here, self.here = self.here, None
            if here is not None:
                here.done()
            R.give_back(room)
            raise
        return room

    def _stays(self, order: Any, blocks: Sequence[int]) -> int:
        """Slots for experts that stay for the prompt: one for every expert of ``blocks`` that does not stand here, as far as the rows of the upper blocks go (``formhp_pd_room.places``). The host says whether (:data:`STAY`)."""
        from flliper.srt import formhp_pd_room as R

        if self._alone(order) or len(order.pieces) < 2 or not order.plan.parts.get(STAY) or order.plan.parts.get("place"):            # (who moves in goes through the ring, and home through it)
            return 0
        c = R.card(self.rank)
        want = sum(self.kind.experts - len(c.live(l)) for l in self._layers(blocks))
        return R.places(c, R.giving(order.plan, sorted(c.layers)), lambda n: self.sizes(order, blocks, order.width, n), want)

    def _ring(self, order: Any, blocks: Sequence[int], room: Any) -> None:
        from flliper.srt import formhp_pd_store as ST

        alone, layers = {s.rank for s in order.plan.cut} == {self.rank}, self._layers(blocks)                      # (alone = the rehearsal: nobody else is there)
        self.here = here = ST.stage_here(layers, alone=alone)
        if not alone and int(here.store.depot.head[ST.OPEN]) != int(order.prompt):             # (by an older prompt's tables an expert would be read where another one stands by now)
            raise RuntimeError(f"{MARK}: the host has not said where the experts stand for prompt {order.prompt} (its word is of {int(here.store.depot.head[ST.OPEN])})")
        here.store.open_ring((order.ring or self.ring) + self.stay, memory=room["ring"], clear=room.clear if self.stay else None)
        for block in [here.store.ring, *(here.store.own(l) for l in layers)]:
            self._kernel().know(block)
        if order.plan.parts.get("place"):                                                      # (the host's word for this prompt: a switch turned while the server runs reaches its process alone)
            soon = min(k for k, s in enumerate(order.plan.cut) if s.rank == self.rank) <= 1    # (the first partner card's experts come before anybody else's, the later ones' leave home the link for its first piece)
            here.place(room, blocks, len(order.pieces), self._kernel().know, soon=soon)       # (experts of its blocks out of RAM into rows the upper blocks' ones leave for the length of the prompt)

    def inside(self, room: Any) -> Any:
        return room.work()

    def give_back(self, room: Any) -> None:
        """Not before nobody writes there any more: a neighbour's copy, or one that only passes through this card's window, may still be on its way when a prompt breaks off. Raises then, and the room stays."""
        from flliper.srt import formhp_pd_room as R

        hung, self.hung, t0 = self.hung, None, time.monotonic()
        while hung is not None and not hung.untouched():
            if time.monotonic() - t0 > TOUCH_S:
                raise RuntimeError(f"{MARK}: another card still copies into the room of card {self.rank} after {TOUCH_S:.0f} s")
            time.sleep(1e-4)
        here, self.here = self.here, None
        if here is not None:                                 # (whoever lived here for the prompt goes home through the ring: in front of the room, whether a supply was made or not)
            here.done()
        R.give_back(room)

    def owes(self, room: Any) -> int:
        """Bytes of its experts that are read from the model's files before the room is given back."""
        return int(room.owes)

    # -- what stands in it
    def links(self, order: Any, room: Any) -> Dict[int, Any]:
        from flliper.srt import formhp_pd_link as L

        if self.station is None:
            self.station = station_of(self.rank, self.device)
        self.hung = L.links(order.plan, self.rank, _Places(room, places_of(order.plan)), self.station, run=order.prompt, pieces=len(order.pieces))
        return self.hung

    def weights(self, order: Any, blocks: Sequence[int], room: Any) -> Any:
        self.model.open(blocks, self.device, room, _end(order))
        return self.model

    def supply(self, order: Any, blocks: Sequence[int], room: Any) -> Any:
        self._kernel().open()
        return self.kind.numbered(_Supply(self.here, self._kernel(), self.kind.experts, order.ring or self.ring, self.device, self.stay, len(order.pieces)))

    def leave(self) -> None:
        """(The card's answers to the others' questions go by the depot's word: they stop by themselves when the host shuts it.)"""
        if self.new:
            self.new = False
            try:
                self.again()
            except Exception as exc:  # noqa: BLE001 -- a plan by old sizes: the card looks for itself when it is asked
                logger.warning("%s card %d does not say what it can keep for a prompt: %s: %s", MARK, self.rank, type(exc).__name__, str(exc)[:200])

    # -- the rehearsal
    def probes(self) -> Sequence[Tuple[int, int]]:
        """Of the blocks this card has in the cut that holds now: what it never computes (a search through a whole prompt, on a V100) need not run here."""
        text = (os.environ.get(ENV_CUT) or "").strip() or self.kind.cut
        mine = tuple(b for s in (cut_of(text) if text else ()) if s.rank == self.rank for b in range(s.first, s.end))
        if mine:
            self.model.blocks = mine
        return self.model.probes()


#: blocks in a row that a partner card may be given; bytes of its room that pieces for others pass through, for a plan that has no cut yet (as large as any cut has asked for)
LONGEST, WINDOW = 6, 144 << 20


def _places_now() -> int:
    try:
        return max(1, int((os.environ.get(ENV_PLACES) or "").strip() or PLACES))
    except ValueError:
        return PLACES


def gives_path(rank: int) -> str:
    from flliper.srt.formhp_pd_stage import board_path

    return f"{board_path()}-gives-{int(rank)}"


_GIVES: Dict[int, Tuple[int, Any]] = {}


def gives(rank: int) -> Any:
    """HOST: what the card has said last (``formhp_pd_room.Gives``); None = nothing."""
    from flliper.srt.formhp_pd_room import Gives

    path = gives_path(rank)
    try:
        when = os.stat(path).st_mtime_ns
        if _GIVES.get(rank, (0, None))[0] != when:
            with open(path) as f:
                _GIVES[rank] = when, Gives.read(f.read())
    except (OSError, ValueError, TypeError):
        return None
    return _GIVES[rank][1]


def slot_of(a: int, b: int, turns: int, slots: int, gu: int, down: int) -> int:
    """The lowest slot that has one of the bytes ``a`` .. ``b`` - 1 of a ring (all gate / up parts lie in front of the down parts); 0 = one of the first ``turns``, which are needed at once."""
    ends = slots * gu
    some = ([a // gu] if a < ends else []) + ([max(0, a - ends) // down] if b > ends else [])
    return 0 if min(some) < turns else min(some)


def _Supply(here: Any, kernel: Any, experts: int, slots: int, device: Any, stay: int = 0, pieces: int = 0) -> Any:
    """A supply over the card's store that closes what it was opened with. ``stay`` = slots of the ring behind the ``slots`` that turn: the experts of all ``pieces`` are sent for at once then."""
    from flliper.srt import formhp_pd_supply as SU

    s = SU.Supply(here.store, kernel, lambda _b: experts, slots, min(WAVE, slots // 2), device if torch.device(device).type == "cuda" else None)

    s.keep(slots, stay)
    was = dict(getattr(here.store, "clock", {}))             # (the store and its clock are the same ones for every prompt)

    def close() -> None:
        t, clock = s.total, {k: v - was.get(k, 0) for k, v in getattr(here.store, "clock", {}).items()}
        logger.info("%s STAGE its experts in %d pieces: own %d, out of RAM %d, read from cards %d, sent by cards %d, left out %d; its host waited %.0f ms for some to be on their way, their loader %.0f ms for places%s", MARK,
                    pieces if stay else t["pieces"], t[SU.OWN] + t[SU.KEPT], t[SU.RAM], t[SU.CARD], t[SU.PUSH], t.get("left out", 0), t["wait_ms"], t["ring_ms"], "".join(f", {k} {v:.0f}" for k, v in clock.items() if v))
        kernel.forget(here.store.ring)
        kernel.close()
        here.done()

    s.close = close
    return s


def station_of(rank: int, device: Any) -> Any:
    """This process's end of the links, made once: page-locking its memory waits for an idle card, which a card is when its stage opens."""
    from flliper.srt import formhp_pd_link as L
    from flliper.srt import formhp_pd_stage as S

    paths, own, ranks = _neighbours(rank)
    return L.open_station(S.board_path() + "-links", rank, device, L.card_reach(paths, own, ranks) if paths is not None else L.Reach(), L.ways(paths, ranks))


def _neighbours(rank: int) -> Tuple[Any, Dict[int, Tuple[int, int]], List[int]]:
    """(the ways between the cards as they were measured at the boot, this card's arenas {layer: (address, bytes)}, the rank behind every seat). The host's arenas nobody else has mapped."""
    if rank == 0:
        from flliper.srt import formhp_pf2b_boot as boot

        paths, own = getattr(getattr(getattr(boot.host_cascade(), "mailbox", None), "bar", None), "paths", None), {}
    else:
        from flliper.srt.layers.moe import formhp_bufswap_peer as BP
        from flliper.srt.layers.moe import formhp_lent_stage as LS

        paths, own = BP.card_paths(LS.HERE.get("data")), {}
        for layer, m in (LS.HERE.get("mods") or {}).items():
            handle = m._formhp_direct_arena.handle
            own[int(layer)] = int(handle[0]), int(handle[2])
    return paths, own, [1 + s for s in sorted(paths.layouts)] if paths is not None else []


def wanted_here(model_dir: str, rank: int, device: Any) -> bool:
    """In a partner card's process, once its arena stands: does this model compute long prompts as a pipeline? Then the card is rehearsed in front of its first round and stands by."""
    from flliper.srt import formhp_pd_stage as S

    kind = kind_of(model_dir) if level() else None
    if kind is None:
        return False
    S.wanted(lambda: CardTools(kind, rank, device), rank)
    return True


# ---- the host -------------------------------------------------------------------------------------------------------------------------------------------
class HostLine(NamedTuple):
    """What the host's process has for its lead. ``home(blocks)`` = this card's supply for the blocks it computes itself."""
    line: Any
    depot: Any
    stages: Any
    here: Any
    kernel: Any
    checkpoint: str = ""


def host_line(home: Any, kind: Kind, device: Any, own: Callable[[int], Any], blocks: Sequence[int], slots: int, wave: int, cards: int = 5, checkpoint: str = "",
              rows: Sequence[int] = ()) -> HostLine:
    """The line, made when the first prompt asks for it. ``home`` = the model's home stage, ``own(l)`` = this card's arena of ANY layer of experts of the pipeline (the others ask for its experts), ``blocks`` = those it
    may compute. ``checkpoint`` = the model's folder, ``rows`` = the other layers whose arenas ``own`` knows: experts of its own blocks may live there for a prompt (``Here.stay``)."""
    from flliper.srt import formhp_pd_link as L
    from flliper.srt import formhp_pd_stage as S
    from flliper.srt import formhp_pd_store as ST
    from flliper.srt import formhp_peerwake as PW
    from flliper.srt.formhp_pd_form import kernel as made
    from flliper.srt.formhp_pd_line import Line
    from flliper.srt.formhp_pd_supply import Supply

    depot, blocks = ST.host_depot(cards, kind.tables, kind.experts), kind.layers_of(blocks)
    stages = S.Stages(S.Board.create(S.board_path(), cards), lambda on: (PW.ring_idle if on else PW.ring_busy)())
    station, here = station_of(0, device), ST.host_store(device, own, blocks)
    kernel = made(device, kind.hidden, kind.inter, kind.shards)
    for l in dict.fromkeys([*blocks, *rows]):                # (here, and not when a prompt runs: by then every tensor goes into the prompt's own pool)
        kernel.know(here.store.own(l))
    supply = kind.numbered(Supply(here.store, kernel, lambda _b: kind.experts, slots, wave, device))
    line = Line(home, stages, lambda order: L.links(order.plan, 0, (), station, run=order.prompt, pieces=len(order.pieces)), supply, device)
    logger.info("%s LINE ready: %d cards, blocks 0..%d of a long prompt run through all of them (%s=%d)", MARK, cards, kind.blocks - 1, ENV, level())
    return HostLine(line, depot, stages, here, kernel, str(checkpoint))
