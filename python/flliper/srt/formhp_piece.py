# SPDX-License-Identifier: Apache-2.0
"""qwen-1224 (FORMHP-PIECE): how many rows of ONE long prompt go through the model in one pass, switched while the server runs.

WHY. Reading is to get to 14 000 tokens a second; the build 66d275a49b reads 72 000 to 208 000 tokens at 7 200 to 8 600. A pass of 14 000 rows takes 1 456 ms: 77 us a row are the
5090's own work (projections, mixers, attention, hyper-connections, its experts), 385 ms come once a pass whatever its width (68 passes without a cold expert, 3 000 to 16 384 rows: Theil-Sen), and
150 to 330 ms of the scheduler lie behind every pass. Twice the rows a pass pay both once instead of twice, and a prompt of 20 000 tokens is one pass, not two. Basalt reads its first piece at 16 384
rows and the next ones at 64 000 (serve/loans.cpp, kHeadChunk).

WHAT. ``FLLIPER_FORMHP_PROMPT_ROWS`` (environment or switch file): the widest pass of ONE prompt whose rest is longer than ``--chunked-prefill-size``. 0, unset or not above that size = as before. Whole
exchange pieces of 2 048 rows, at most :data:`WIDEST`: four ranges of four pieces, the most the wavefront runs and the ring holds of one range (a ring of two pieces, DeepSeek-V4.1's: four of two, 16 384 rows;
ds41-1228: and no range of such a pass is longer than that ring; 422b-1228: nor than ``--chunked-prefill-size``). The plan of the start does not change: it stays priced for ``--chunked-prefill-size``, a wide pass takes its room from the experts like any other.

* only while nobody else is there (:func:`company`: twice the width is twice the wait): a session that writes stands still for the length of a pass,
  a question that has come waits for its end -- 1.75 s for 16 384 rows, 2.4 for 24 576, 3.1 for 32 768 (measured: 419 ms a pass and 81 us a row). ``FLLIPER_FORMHP_PROMPT_ROWS_COMPANY=1`` = beside others,
  too. A pass that runs is not stopped: whoever comes into one waits for the rest of it once, the next passes are the old ones while somebody is there;
* such a pass carries its prompt alone (:func:`alone`): the draft's window pool has slots for one scheduler piece beside the running windows;
* its price (:func:`price`) is that of a pass of the old size plus what the further rows take, measured as soon as one ran; it teaches the prices of the old widths nothing (:func:`learn`): four ranges
  need less a row than two, by its measure a pass of 16 384 rows would be booked 600 to 700 MiB short;
* what does not fit is not read wider: the search for the width (formhp_chunk_fit) asks this price against the card like any other;
* a pass is no wider than its rows of the PLE table are read (:data:`READ_LEAD`): the four ranges come to the second layer within a tenth of a second, and the table gives 240 000 to 450 000 rows a
  second (16e) -- twice the 0.6 to 0.9 s between a prompt's intake and its first pass for 32 768 tokens. The first pass takes what is there, the next ones find theirs read behind it.

Fremdprojekte: Basalt (MIT) -- the two sizes; vLLM / SGLang take one ``max_num_batched_tokens`` / ``--chunked-prefill-size`` from the start, neither changes it in a running server."""
from __future__ import annotations

import collections
import logging
import os
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

MARK, ENV, COMPANY_ENV = "FORMHP-PIECE", "FLLIPER_FORMHP_PROMPT_ROWS", "FLLIPER_FORMHP_PROMPT_ROWS_COMPANY"
#: one piece of the exchange with the partner cards, the longest range (the ring's depth of them), and four ranges of that: the most the wavefront has
SUB_ROWS, RANGE_ROWS, WIDEST = 2048, 4 * 2048, 4 * 4 * 2048
MIB = 1 << 20
#: the tokens whose rows are read between the width's decision and the first range at the table, at the slowest rate seen (16 rows a token)
READ_LEAD = 2048
#: a measured wide pass speaks for widths up to a third above its own; the last so many a class of width are kept
SPEAKS, KEEP = 0.75, 4

#: ``--chunked-prefill-size`` as the scheduler last named it, and the cap of the last pass
STATE: Dict[str, Any] = {"base": 0, "cap": 0, "why": None, "passes": 0, "over_mib": 0.0, "read": 0, "cold_n": 0}
TOOK: Deque[Tuple[int, int]] = collections.deque(maxlen=8 * KEEP)


def asked() -> int:
    try:
        return max(0, int(float(str(os.environ.get(ENV, "") or "0").strip())))
    except ValueError:
        return 0


def ring() -> int:
    """The pieces the exchange's ring holds of a prompt's pass: the running server's, before there is one the environment's (``FLLIPER_FORMHP_PF_XCHG_DEPTH``)."""
    try:
        from flliper.srt.formhp_worker_forward import get_formhp_host_runtime

        return max(1, int(get_formhp_host_runtime().exchange.geometry.buffer_depth))
    except Exception:  # noqa: BLE001 -- no runtime (the plan of the start, a bare test)
        pass
    try:
        from flliper.srt.environ import envs

        return max(1, int(envs.FLLIPER_FORMHP_PF_XCHG_DEPTH.get()))
    except Exception:  # noqa: BLE001
        return RANGE_ROWS // SUB_ROWS


def range_rows(depth: int = 0, base: int = 0) -> int:
    """The longest range of such a pass: what a ring of ``depth`` pieces holds (0 = :func:`ring`), at most :data:`RANGE_ROWS`. The pieces of a longer one would wait for their own range's answers.

    422b-1228: and no longer than the scheduler's own piece (``base``, 0 = the one it last named). What a pass holds grows with its longest range, and the plan's post is measured on passes of that size: the 422B (4 096
    rows, a ring of four) read 11 111 rows in two ranges of 6 144 and 4 967 and held up to 4 078 MiB where 3 700 are booked (nacht79); in three of 4 096 at the most it held up to 3 570 (nacht78), in the same time."""
    b, most = int(base) or int(STATE["base"]), min(RANGE_ROWS, (int(depth) or ring()) * SUB_ROWS)
    return min(most, max(1, b // SUB_ROWS) * SUB_ROWS) if b > 0 else most


def widest(base: int) -> int:
    """The widest pass a long prompt may take: ``base`` (``--chunked-prefill-size``), or what the switch asks for."""
    base, v = int(base), asked() // SUB_ROWS * SUB_ROWS
    if not v > base > 0:
        return base
    return max(base, min(v, WIDEST // RANGE_ROWS * range_rows(base=base)))


def ranges(rows: int, depth: int = 0) -> int:
    """The ranges a pass of ``rows`` rows is read in at least: none longer than :func:`range_rows`."""
    return -(-int(rows) // range_rows(depth))


def not_ready(rows: int) -> Optional[str]:
    """Why a pass of ``rows`` rows may not run; None = it may. It is priced for ranges of at most :data:`RANGE_ROWS` rows: as ONE range it would work in four times the memory. So the ranges must have run
    in this boot, nothing may have refused them since, and as many as it takes must stand (built here, in front of the decision that books the pass).

    ds41-1228: a model with its own attention need not have run any: whether a pass of so many rows is cut is the runtime's word on the width alone (:func:`_would_not`). The first prompt of 11 970 tokens after a
    start (53) was read in two pieces for want of an earlier one.

    422b-1228: nor one with a backend of ours a range, once a pass that was not cut for its width alone showed that nothing else speaks against it (``formhp_pf_overlap.kind_ok``: the warm-up's do), and the backends stand
    (built here). Its first prompt of 14 000 tokens was read in four routed passes of 3 500, 2.7 s each (nacht79)."""
    try:
        from flliper.srt import formhp_pf_overlap as _pfo

        k = ranges(rows)
        if not _pfo.enabled() or _pfo.max_ranges() < k:
            return f"no {k} ranges"
        if _pfo.wave_ok_count() <= 0:
            why = _would_not(rows, k) if _pfo.own_attention() or _pfo.kind_ok() else ""
            if why is not None:
                return "no pass of this boot ran in ranges yet" + (f", and one of {rows} rows would not: {why}" if why else "")
        if _pfo.window_refusal() is not None:
            return f"the ranges were refused last: {_pfo.window_refusal()}"
        return (None if _pfo.own_attention() else _pfo.child_backends(k)[1]) or _pfo.prepare_children(k)
    except Exception as exc:  # noqa: BLE001 -- unreadable: the scheduler's size
        return f"{type(exc).__name__}: {str(exc)[:120]}"


def _would_not(rows: int, k: int) -> Optional[str]:
    """Why a pass of ``rows`` rows would not run in at least ``k`` ranges now, asked of the host's runtime as the model's forward asks it (``split_refusal``, ``range_cuts``); None = it would."""
    from flliper.srt.formhp_worker_forward import get_formhp_host_runtime

    rt = get_formhp_host_runtime()
    why = rt.split_refusal(int(rows))
    return why if why is not None else None if len(rt.range_cuts(int(rows))) + 1 >= k else f"fewer than {k} ranges"


def company(sched: Any) -> str:
    """Who would stand still for a wide pass; "" = nobody. The prompt it begins with does not count: it is the chunked request, or the first of the queue."""
    if str(os.environ.get(COMPANY_ENV, "0") or "0").strip().lower() in ("1", "true", "on", "yes"):
        return ""
    if len(getattr(getattr(sched, "running_batch", None), "reqs", None) or ()):
        return "somebody writes"
    waits = len(getattr(sched, "waiting_queue", None) or ()) - (0 if getattr(sched, "chunked_req", None) is not None else 1)
    return "somebody waits" if waits > 0 else ""


TABLE_WHY = "the PLE table is read"


def _wide_or_not(base: int, first_rem: Optional[int], table: Optional[Callable[[], Optional[int]]], others: str) -> Tuple[int, Optional[str]]:
    """(the cap, why it is not :func:`widest`)."""
    out = widest(base) if first_rem is not None and int(first_rem) > base else base
    why = (others or not_ready(out)) if out > base else None
    if why is not None:
        out = base
    read = table() if out > base and table is not None else None
    if read is not None and read + READ_LEAD < min(out, int(first_rem)):
        return max(base, (int(read) + READ_LEAD) // SUB_ROWS * SUB_ROWS), f"{TABLE_WHY} for {read} of them"
    return out, why


def coming(last: int, first_rem: Optional[int], table: Optional[Callable[[], Optional[int]]] = None, others: str = "") -> int:
    """What :func:`cap` will answer for the pass that is decided next, for whoever makes room for it before that (``last``: the last pass's cap). Nothing is said, nothing kept.

    The 5090's lent rows go back as soon as a prompt waits. Behind a short prompt that was for a pass of the scheduler's size: 440 experts; then the pass was decided at 11 970 rows, 80 more had to go, and that
    is a second switch of every card's tables: 750 ms in front of the prompt where one switch takes 330 to 490."""
    base = int(STATE["base"]) or int(last)
    return _wide_or_not(base, first_rem, table, others)[0] if base > 0 else int(last)


def cap(base: int, first_rem: Optional[int], table: Optional[Callable[[], Optional[int]]] = None, others: str = "") -> int:
    """The cap of the coming pass: the wide one only where the prompt it begins with is longer than an old piece (``first_rem`` = its rows still to read), nobody would stand still for it (``others``) and only
    as far as the table is read for it (``table()`` = the tokens it is read for by now; None = it sets no limit)."""
    base = STATE["base"] = int(base)
    out, why = _wide_or_not(base, first_rem, table, others)
    if why is not None and why.startswith(TABLE_WHY):
        STATE["read"] = int(STATE["read"]) + 1
    if (out, why) != (STATE["cap"], STATE["why"]):
        if out > base or STATE["cap"] > base or why is not None:
            logger.info("%s a prompt of %s rows is read in passes of up to %d%s (%s=%s; %d is the scheduler's)", MARK, first_rem, out, "" if why is None else f", not {widest(base)}: {why}", ENV,
                        os.environ.get(ENV, "") or "unset", base)
        STATE["cap"], STATE["why"] = out, why
    return out


def alone(width: int, first_rem: Optional[int], page: int) -> int:
    """A pass above the scheduler's size ends with its prompt: not a row for a second request (but what the page rounds up)."""
    base, page = int(STATE["base"]), max(1, int(page))
    if base <= 0 or int(width) <= base or first_rem is None:
        return int(width)
    return max(base, min(int(width), -(-int(first_rem) // page) * page))


def on_adder(adder: Any, width: int) -> None:
    """The scheduler's adder of a pass of ``width`` rows: above the old size its input budget is the width, and what lies above that size is the first request's alone."""
    base = over(width)
    adder.piece_solo_rows = base
    if base:
        adder.rem_input_tokens += max(0, int(width) - base)


def over(rows: int) -> int:
    """The scheduler's size where ``rows`` is wider than that, else 0."""
    base = int(STATE["base"])
    return base if 0 < base < int(rows) else 0


def _seen() -> List[Tuple[int, int]]:
    """(rows, bytes) a class of 4 096 rows: the dearest of its last passes, at the narrowest of them."""
    cls: Dict[int, List[Tuple[int, int]]] = {}
    for r, b in TOOK:
        cls.setdefault((r - 1) // 4096, []).append((r, b))
    return [(min(r for r, _b in v[-KEEP:]), max(b for _r, b in v[-KEEP:])) for v in cls.values()]


def _wider(took: int, rows: int, wide: int) -> int:
    """What a pass of ``wide`` rows takes at most where one of ``rows`` takes ``took``: as much a row. What a pass takes whatever its width is counted again with every row, so this is over what it will
    take, for any model -- a further row really takes 0.20 MiB of the 5090 with the Qwen (131 passes that began a pool, starts 16g2 and 16h, 2 048 to 16 384 rows), 0.19 with the 95B, 0.54 to 0.69 with
    the 422B (v100-1224; until then a constant of 0.155: 660 MiB short at 32 768 rows of the Qwen, and no figure for the others)."""
    return int(int(took) * max(1.0, int(wide) / max(1, int(rows))))


def price(rows: int, at_base: int) -> int:
    """Bytes a pass of ``rows`` rows takes, ``rows`` above the scheduler's size; ``at_base`` = the price of a pass of that size, with all its caution. Never falls with the rows (the search for the width
    halves its way through them)."""
    base, rows = int(STATE["base"]), int(rows)
    seen = _seen()
    beyond = [(r, _wider(b, r, rows)) for r, b in seen]
    near = [v for r, v in beyond if r >= SPEAKS * rows]
    least = max([int(at_base)] + [b for r, b in seen if r <= rows])                        # no less than a narrower one took
    if near:
        return max(least, min(near))
    return max(least, _wider(at_base, base, rows), max(beyond)[1] if beyond else 0)


def ring_unseen(rows: int) -> int:
    """The bytes of the cold experts' ring a pass of ``rows`` rows that just ended says nothing about: 0 where the 5090 streamed an expert from host RAM since the pass before it (the measure holds the ring), else
    the ring's price (a pass of 24 857 rows: only passes without a cold expert had been measured, the first one with some made its pool 1 122 MiB larger). Asked for every pass."""
    try:
        from flliper.srt import formhp_chunk_fit as CF

        now, was = CF.cold_streamed(), int(STATE["cold_n"])
        STATE["cold_n"] = 0 if now is None else int(now)
        return int(CF.ring_bytes(int(rows))) if now is not None and int(now) == was else 0
    except Exception:  # noqa: BLE001 -- unreadable: the pass counts as it was measured
        return 0


def learn(rows: int, took: int, priced: Optional[int] = None) -> bool:
    """A pass ended: ``took`` = the bytes of its pool and beside it. -> True where it was a wide one: then nobody else learns from it. One that streamed no cold expert counts with their ring on top."""
    ring = ring_unseen(rows)
    if not over(rows) or int(took) <= 0:
        return bool(over(rows))
    before = known_rows()
    TOOK.append((int(rows), int(took) + ring))
    st = STATE
    st["passes"] += 1
    if priced:
        st["over_mib"] = max(float(st["over_mib"]), (int(took) - int(priced)) / MIB)
    if st["passes"] <= 4 or int(rows) > before or st["passes"] % 64 == 0:
        logger.info("%s a pass of %d rows took %d MiB%s%s (%d wide passes so far, the most above its price %d MiB); the prices of up to %d rows stay as they are", MARK, int(rows), int(took) >> 20,
                    f" without a cold expert, counted with {ring >> 20} for their ring" if ring else "", "" if not priced else f", priced {int(priced) >> 20}", int(st["passes"]), int(st["over_mib"]), int(st["base"]))
    return True


def known_rows() -> int:
    """The widest pass above the scheduler's size that was measured; 0 = none."""
    return max((r for r, _b in TOOK), default=0)


def sig() -> Tuple[Any, ...]:
    """What :func:`price` reads besides its arguments (the price memo's key)."""
    return (int(STATE["base"]), tuple(TOOK))


def reset() -> None:
    """Tests."""
    STATE.update(base=0, cap=0, why=None, passes=0, over_mib=0.0, read=0, cold_n=0)
    TOOK.clear()
