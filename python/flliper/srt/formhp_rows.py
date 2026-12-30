# SPDX-License-Identifier: Apache-2.0
"""Form B rows per MoE window at bs > 1 (formhp-bs6-1026, 6 seats, as always).

WHY THIS EXISTS
---------------
Every row count of the Form B window was a literal 8: ``EXCHANGE_KW max_decode_rows=8`` (formhp_construct), the door slot
``FORMHP_DOOR_MAX_ROWS=8`` (formhp_door), ``construct_rank(door_rows=8)`` and the peers' device graphs for rows 1..8
(formhp_peer_graph). With DFlash2 (``--speculative-num-draft-tokens 8``) one verify window of ONE sequence is already 8 rows,
so the host captured bs 1 only (``formhp_capture_bs_cap`` drops every bucket above the slot) and a second seat ran the eager
window. Six seats verify 6 x 8 = 48 rows per window.

What is NOT bs1-fixed (checked 26.10., no kernel change needed): every kernel (door store / wait+copy, xchg put / wait_add,
peer wait / put) and the C++ poller read ``geom.max_rows`` at RUN time and copy with grid-stride loops; the exchange window
stride is ``max(max_decode_rows, prefill_sub_chunk_rows=2048)`` so its bytes do not change; the door adapter groups at most
64 rows per expert item at the time (``DoorRuntime``; 256 since formhp-seats-1109, :data:`DOOR_ADAPTER_MAX_ROWS`). So the row count is one number derived from the launch arguments every rank reads
alike, handed to the exchange geometry, the door layout and the peers' graph buckets.

THE NUMBERS
-----------
* ``tokens_per_bs``: the verify width of one sequence -- ``--speculative-num-draft-tokens`` with a drafter (DFlash2 block 8,
  MTP depth 3 -> 4), 1 without.
* ``decode_rows`` = ``max_running_requests x tokens_per_bs``, at least the protocol's 8, at most the adapter's :data:`DOOR_ADAPTER_MAX_ROWS` (256; above it the
  capture drops the buckets that do not fit, by name -- ``formhp_capture_bs_cap``). ``FLLIPER_FORMHP_DOOR_MAX_ROWS`` (environ.py,
  0 = derived) pins it.
* ``decode_buckets``: the row counts the host REPLAYS -- ``bs x tokens_per_bs`` for every decode capture size bs
  (``--cuda-graph-bs-decode``, else 1..max_running_requests) that fits ``decode_rows``. The peers capture exactly these
  (a captured host window pads to its bucket, so no other decode count ever reaches a peer); a smaller eager window (a tiny
  prefill) declines the peer graph and runs the peer's Python loop as before.

Fremdprojekte: none needed -- this is the existing Basalt-derived window (jesdga95/basalt, MIT: one verify window for the
whole batch, rows = batch x draft block) with its row count taken from the launch arguments instead of a literal.
"""

from __future__ import annotations

import logging
from typing import Any, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

__all__ = [
    "PROTOCOL_MIN_ROWS",
    "DOOR_ADAPTER_MAX_ROWS",
    "tokens_per_bs",
    "decode_rows",
    "plan_rows",
    "decode_buckets",
    "capture_bs_given",
    "V100_DENSE_ROWS",
    "V100_LEGACY_MAX_ROWS",
    "SEAT_LADDER",
    "seat_ladder",
    "decode_ladder",
    "ladder_for_seats",
    "whole_windows",
    "rung_for",
    "note_rungs",
    "priced_rows",
    "rows_line",
    "PREFILL_LADDER_BASE",
    "prefill_ladder",
    "prefill_floor",
    "window_class",
    "prefill_bucket_for",
    "chunk_budget_violation",
    "chunk_budget_unbounded_note",
    "window_refusal",
]

#: the door protocol's slot height before 26.10. (``FORMHP_DOOR_MAX_ROWS``): never go below it (the tests and the selftests
#: of formhp_csrc size against it)
PROTOCOL_MIN_ROWS = 8
#: ``DoorRuntime``: the adapter groups at most this many rows per expert in one item. formhp-seats-1109 (stage 4): 64 -> 256 = 32 seats x DFlash2 block 8 (the
#: peer loop already carries 256 rows, formhp_peer_loop.h FORMHP_PEER_LOOP_MAX_ROWS). A launch only reaches it with more than 8 seats (``decode_rows``).
#: formhp-v100bs32-1109 (ONE code): this is THE row cap -- the V100 decode work (``DECODE_WORK_MAX_TOKENS`` x4 forms), the V100 handshake's bucket check
#: (``MAX_DECODE_BUCKET`` of formhp_v100_host AND formhp_v100_peer) and the V100 route lanes (``ROUTE_MAX_LANES``) are DERIVED from it, never a second literal.
DOOR_ADAPTER_MAX_ROWS = 256
#: a peer that reports no cap of its own (a pre-v100bs32 reply) carries this many decode rows: the V100 seat's old limit. The seat runtime holds the admission at
#: ``V100_LEGACY_MAX_ROWS // tokens_per_bs`` seats only while such a V100 is registered (``formhp_seats.v100_seat_limit``); a V100 that reports ``max_decode_rows``
#: (reply field) lifts it.
V100_LEGACY_MAX_ROWS = 64
#: formhp-v100bs32-1109: the V100's profile -- EVERY row count 1..this is a rung (the host's compaction and its short extends produce arbitrary counts, and a count
#: without a graph is an eager round). Not costly: ONE DecodeWork with prefix views (formhp_v100_experts.DecodeWork.prefix).
V100_DENSE_ROWS = 64
#: formhp-seats-1109 stage 4 (V21): the host's graph-bucket ladder in SEATS -- every bs 1..8, then steps (larger buckets pay the graph pool, so the rungs above 8 are
#: sparse). THE one list: the host's profile (``--cuda-graph-bs-decode``: the profile nf-nvfp4-b derives it from this file by path, ``NF_FORMB_ROWS_PY`` -- formhp-sitze16-1110 review A4, no
#: ``seq``), ``formhp_seats.default_ladder`` and the V100 buckets all come from it.
SEAT_LADDER = (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 20, 24, 28, 32)


def tokens_per_bs(sa: Any) -> int:
    """Rows one running sequence puts into a decode / verify window."""
    algo = getattr(sa, "speculative_algorithm", None)
    if algo in (None, "", "NONE", "none"):
        return 1
    n = int(getattr(sa, "speculative_num_draft_tokens", None) or 0)
    if n <= 0:
        # EAGLE-family default when only steps are given: steps + 1 (the bonus token)
        n = int(getattr(sa, "speculative_num_steps", None) or 0) + 1
    return max(1, n)


def _seats(sa: Any) -> int:
    return max(1, int(getattr(sa, "max_running_requests", None) or 1))


def _env_rows() -> int:
    try:
        from .environ import envs   # package-relative: this file is also loaded BY PATH by the V100 peer (no usable package there: the ImportError below is the answer)

        return int(envs.FLLIPER_FORMHP_DOOR_MAX_ROWS.get() or 0)
    except Exception:  # noqa: BLE001 -- the registry is not importable (bare unit test): derived
        return 0


def decode_rows(sa: Any, *, env_rows: Optional[int] = None) -> int:
    """Rows of the decode / door slot for this launch (see module docstring)."""
    pinned = _env_rows() if env_rows is None else int(env_rows)
    if pinned > 0:
        return min(int(pinned), DOOR_ADAPTER_MAX_ROWS)
    want = max(_seats(sa) * tokens_per_bs(sa), *own_widths(sa), 0)
    return max(PROTOCOL_MIN_ROWS, min(int(want), DOOR_ADAPTER_MAX_ROWS))


def _env_plan_rows() -> int:
    try:
        from .environ import envs

        return int(envs.FLLIPER_FORMHP_PLAN_ROWS.get() or 0)
    except Exception:  # noqa: BLE001 -- the registry is not importable (bare unit test / the V100 peer's by-path load): derived
        return 0


def plan_rows(sa: Any, *, env_rows: Optional[int] = None) -> Tuple[int, str]:
    """nemochonk-1220 (v16): the rows of the decode window the boot PLAN prices -- the window model of the layer slots
    (``formhp_layer_slots.WindowCurves``) and of the class balance (``formhp_class_cost.WindowModel``) -- as ``(rows, how)``: the launch's
    full decode window, ``max_running_requests x tokens_per_bs`` (8 seats x MTP verify 4 = 32), at most :data:`DOOR_ADAPTER_MAX_ROWS`;
    ``FLLIPER_FORMHP_PLAN_ROWS`` > 0 pins it. Before, the window model took the ``rows`` field of the tier-cost
    store, i.e. the median decode rows of the LAST boot that wrote it: the same measured costs gave a different plan after a quiet boot
    (4 rows) than after a busier one (8 rows) -- K3 dry 20.12., today's inputs, only that field changed: class split
    [658, 981] at 4, [664, 975] at 8, host per layer [25..104] vs [1..121]. No PROTOCOL_MIN_ROWS floor here: that is the door slot's
    height, not the size of the window."""
    pinned = _env_plan_rows() if env_rows is None else int(env_rows)
    if pinned > 0:
        r = min(int(pinned), DOOR_ADAPTER_MAX_ROWS)
        return r, f"{r} rows pinned (FLLIPER_FORMHP_PLAN_ROWS)"
    seats, tpb = _seats(sa), tokens_per_bs(sa)
    r = max(1, min(seats * tpb, DOOR_ADAPTER_MAX_ROWS))
    return r, (f"{r} rows = the boot's decode window ({seats} seats x verify width {tpb}"
               + (f", capped at {DOOR_ADAPTER_MAX_ROWS}" if seats * tpb > DOOR_ADAPTER_MAX_ROWS else "") + ")")


def capture_bs_given(sa: Any) -> Optional[list]:
    """The decode graph batch sizes the launch NAMES (``--cuda-graph-bs-decode``, else ``cuda_graph_bs``), sorted; None = none given. THE one derivation of the host's capture
    list (formhp-v100bs32-1109, review: ``formhp_seats`` read it in four places with a different fallback than the V100 ladder -- they call this now)."""
    raw = getattr(sa, "cuda_graph_bs_decode", None) or getattr(sa, "cuda_graph_bs", None)
    if raw:
        return sorted({int(b) for b in raw if int(b) > 0})
    return None


def _capture_bs(sa: Any) -> Sequence[int]:
    """The captured decode bs of the launch: the named list, else the stock 1..max_running_requests."""
    given = capture_bs_given(sa)
    return given if given is not None else list(range(1, _seats(sa) + 1))


def _host_windows(bs_sizes: Sequence[int], tpb: int, top: int) -> set:
    """The row counts of the host's captured decode windows: ``bs x tokens_per_bs`` of every captured bs that fits ``top`` rows (the ONE formula of :func:`decode_buckets`,
    the 3080 peers' graph rows, and :func:`decode_ladder`, the V100 buckets)."""
    return {int(b) * int(tpb) for b in bs_sizes if 0 < int(b) * int(tpb) <= int(top)}


def decode_buckets(sa: Any, rows: Optional[int] = None) -> Tuple[int, ...]:
    """Row counts the host's captured decode / verify windows carry (the peers' graph buckets)."""
    r = decode_rows(sa) if rows is None else int(rows)
    tpb = tokens_per_bs(sa)
    out = sorted(_host_windows(_capture_bs(sa), tpb, r))
    if not out:
        out = [min(tpb, r)]
    return tuple(out)


def seat_ladder(cap: int) -> Tuple[int, ...]:
    """The host's explicit graph-bucket ladder for ``cap`` seats (formhp-seats-1109 V21: an explicit ladder, not 1..N): the stock rungs of :data:`SEAT_LADDER` up to
    ``cap``, ``cap`` itself the top rung. ``formhp_seats.default_ladder`` IS this function (no second list)."""
    cap = max(1, int(cap))
    out = [b for b in SEAT_LADDER if b <= cap]
    if out[-1] != cap:
        out.append(cap)
    return tuple(out)


def decode_ladder(max_running: int, tokens_per_bs: int, *, rows: Optional[int] = None, bs_sizes: Optional[Sequence[int]] = None,
                  dense_to: int = V100_DENSE_ROWS, cap: int = DOOR_ADAPTER_MAX_ROWS) -> Tuple[int, ...]:
    """formhp-v100bs32-1109 (ONE code): THE decode ladder in ROWS of a launch -- the only function that builds one (formhp-v100eager-1109's ``decode_ladder_rows`` and the
    host's seat ladder are folded into it). The V100 host hands it to its seats in the handshake (``decode_buckets``), the host replays exactly its rungs.

    * ``max_running`` sequences x ``tokens_per_bs`` verify rows; ``rows`` = the exchange's decode rows when it was pinned (default that product, at least
      PROTOCOL_MIN_ROWS), clamped to ``cap`` (the one row cap, :data:`DOOR_ADAPTER_MAX_ROWS`).
    * rungs = every count 1..min(top, ``dense_to``) (the V100 never runs eager, so every short extend has a graph -- :data:`V100_DENSE_ROWS`; the 3080 peers take the very same
      ladder since formhp-ladder3080-1110: one code, no per-card profile) UNION the host's decode windows ``bs x tokens_per_bs`` for every captured bs (``bs_sizes``; default the
      host's :func:`seat_ladder`) UNION the top. A host window above ``dense_to`` therefore always lands ON a rung: the host pads a batch of bs to its bucket, the padded
      rows route no expert (``topk_ids`` -1, formhp_seats ``padding_mask_on``) -- an in-between count never reaches a peer, so none needs a graph and none runs eager.
    Max running 6 x 8 -> 1..48; 8 x 8 -> 1..64; 16 x 8 -> 1..64, 80, 96, 128; 32 x 8 -> 1..64, 80, 96, 128, 160, 192, 224, 256."""
    seats, tpb = max(1, int(max_running)), max(1, int(tokens_per_bs))
    top = max(PROTOCOL_MIN_ROWS, seats * tpb) if rows is None else int(rows)
    top = min(top, int(cap))
    if top < 1:
        raise ValueError(f"decode ladder: rows {rows} leaves no rung")
    sizes = seat_ladder(seats) if bs_sizes is None else bs_sizes
    got = set(range(1, min(top, int(dense_to)) + 1)) | {top}
    got |= _host_windows(sizes, tpb, top)
    return tuple(sorted(got))


#: 0 = every count up to :data:`V100_DENSE_ROWS` has a rung on every launch, as before (:func:`whole_windows`)
THIN_ENV = "FLLIPER_FORMHP_THIN_LADDER"


def own_widths(sa: Any) -> Tuple[int, ...]:
    """The rows a decode round may have where the model chooses them itself, round by round (DeepSeek-V4.1's drafts: ``models.deepseek_v41_server.round_widths``); () = every other model:
    ``tokens_per_bs`` rows an answer. The slot is as high as the widest of them, and they are the rungs, as :func:`whole_windows` has it: what a prompt leaves over is filled up to the next one."""
    try:
        from .formhp_model_geometry import read_config       # (package-relative, as below: who loads this file by path has no launch to ask about)
    except ImportError:
        return ()
    path = getattr(sa, "model_path", None)
    if not path or (read_config(str(path)) or {}).get("architectures") != ["DeepseekV41ForCausalLM"]:
        return ()
    from .models.deepseek_v41_server import round_widths

    talks = getattr(sa, "talks", None) or getattr(sa, "max_running_requests", None)          # (a plan made for one conversation says how many there will be: formhp_construct.OneConversation)
    return round_widths(int(talks) if talks else None)


def whole_windows(sa: Any) -> bool:
    """Do this launch's rounds consist of whole windows alone, ``tokens_per_bs`` rows an answer? Mistral Large 5's do: a round of n answers has 4n rows, never a count between. Every rung a partner card records costs it memory
    for good (8 MiB on a 3080, 4 on a V100, 422B; 2 on a 3080, 95B), as many experts less, so those between are left out, and four seats need no more of them than one did. What a prompt leaves over, 5 to 7 or 9 to 15 rows, is
    filled up to the next rung with rows that ask for no expert (:func:`rung_for`): recorded as well, and priced as that rung. A model whose rounds have widths of its own (:func:`own_widths`) records those."""
    if not _thin() or tokens_per_bs(sa) < 2:
        return False
    try:
        from .configs.mistral_large_5 import read_params       # (package-relative, as the switches above: who loads this file by path has no launch to ask about)

        path = getattr(sa, "model_path", None)
        return bool(path) and read_params(path) is not None
    except Exception:  # noqa: BLE001 -- a model nobody can read, or no package: every count
        return False


def _thin() -> bool:
    import os

    return os.environ.get(THIN_ENV, "1").strip().lower() not in ("0", "false", "no", "off")


def rung_for(rows: int, rungs: Any) -> int:
    """The rung a window of so many rows is run at: its own, else the next one above; ``rows`` where there is none (a piece of a prompt's pass) or no ladder."""
    n = int(rows)
    return n if not rungs or n in rungs else min((int(r) for r in rungs if int(r) > n), default=n)


#: the rungs of this process's launch, once they are known (:func:`note_rungs`): what a pass of a few rows is priced as (formhp_chunk_fit)
_RUNGS: Any = frozenset()


def note_rungs(rungs: Any) -> None:
    global _RUNGS
    _RUNGS = frozenset(int(r) for r in rungs or ())


#: rows up to which a window that is launched from Python is a decode round's, where that is less than the slot has (:func:`pass_above`); 0 = the slot
_ABOVE = 0


def pass_above(sa: Any) -> int:
    """Rows above which a window from Python is a prompt pass's: as many as the widest round of ANSWERS has. A model may have wider recordings for prompts alone (DeepSeek-V4.1's ``read_widths``): the slot is as high as those,
    and a pass of as few rows, one that must not go through them, stays what it was: the partner cards take their share of its experts out of host RAM, and it has its clocks."""
    slot, own = decode_rows(sa), own_widths(sa)
    if not own:
        return slot
    from .models.deepseek_v41_server import read_widths

    reads = read_widths()
    return min(slot, max([PROTOCOL_MIN_ROWS, *(n for n in own if n not in reads)]))


def note_pass_above(rows: int) -> None:
    """Said once in this process, in front of everything that is built (formhp_construct)."""
    global _ABOVE
    _ABOVE = int(rows)


def few_rows(slot: int) -> int:
    """The rows up to which a window from Python takes the way of a decode round, in a slot of ``slot`` rows."""
    return min(int(slot), _ABOVE) if _ABOVE else int(slot)


def pass_rows(rows: int, max_decode_rows: int, rungs: Any) -> int:
    """The rows a prompt pass's window of ``rows`` goes out with, one chunk: as many, or a few more that ask for nobody, so that every card takes it for what it is (:func:`window_class`): above the floor, and no rung."""
    n = max(int(rows), prefill_floor(max_decode_rows) + 1)
    while n <= int(max_decode_rows) and n in rungs:
        n += 1
    return n


def priced_rows(rows: int) -> int:
    return rung_for(rows, _RUNGS)


def ladder_for_seats(sa: Any, rows: Optional[int] = None, *, cap: int = DOOR_ADAPTER_MAX_ROWS) -> Tuple[int, ...]:
    """formhp-sitze16-1110: THE decode ladder of a LAUNCH from its server args -- the one place that forms :func:`decode_ladder`'s argument list (seats, verify
    width, the host's captured bs list). The V100 host (``formhp_v100_host.ladder_for_launch``) and the 3080 peers (``formhp_construct.peer_graph_rows_for``) both call only this.
    ``rows`` = the exchange's decode rows (default: seats x tokens_per_bs, at least PROTOCOL_MIN_ROWS); ``cap`` = the row cap the card can carry (default the one cap, the V100 passes its
    ``MAX_DECODE_BUCKET``). Both clamp, so a launch above the cap gets the ladder up to the cap."""
    own = own_widths(sa)
    if own:
        return decode_ladder(1, 1, rows=min(decode_rows(sa) if rows is None else int(rows), int(cap)), bs_sizes=own, cap=int(cap), dense_to=1 if _thin() else V100_DENSE_ROWS)
    return decode_ladder(_seats(sa), tokens_per_bs(sa), rows=None if rows is None else min(int(rows), int(cap)), bs_sizes=_capture_bs(sa), cap=int(cap),
                         dense_to=tokens_per_bs(sa) if whole_windows(sa) else V100_DENSE_ROWS)


def rows_line(sa: Any, rows: int, buckets: Sequence[int]) -> str:
    """The one FORMHP-ROWS line (every rank, at construction)."""
    want = _seats(sa) * tokens_per_bs(sa)
    note = ""
    if want > rows:
        note = (f" -- {want} rows wanted exceed the slot: decode buckets above {rows} rows run the eager window "
                f"(door adapter cap {DOOR_ADAPTER_MAX_ROWS}, FLLIPER_FORMHP_DOOR_MAX_ROWS={_env_rows()})")
    return (f"FORMHP-ROWS seats={_seats(sa)} tokens_per_bs={tokens_per_bs(sa)} decode_rows={rows} "
            f"buckets={','.join(map(str, buckets))}{note}")


# ======================================================================================================================================
# v100-prefill-graph-1109: the PREFILL ladder of the V100 peers. Kept as separate functions
# at the END of the file (the decode ladder of the eager strand sits above): one base number, ``max_decode_rows`` of the handshake.
# ``formhp_v100_peer`` runs under ``python -I`` and cannot import this module -- it restates both functions; a test pins the two copies.
# ==========================================================================================================================================
#: first rung factor: the ladder doubles (x2): 64, 128, ... -- the design's measured choice (1.72 % padding loss over the real window mix)
PREFILL_LADDER_BASE = 2


def prefill_ladder(max_decode_rows: int, sub_chunk_rows: int) -> Tuple[int, ...]:
    """Row buckets of the V100 prefill pieces: every power of two above the decode buckets and below the sub-chunk, plus the sub-chunk itself
    (the biggest bucket is always S: no chunk has more dense rows, the peer checks that). ``max_decode_rows`` 48 -> (64, 128, 256, 512, 1024,
    2048); 64 -> (128, ..., 2048). A window whose dense rows are at most ``max_decode_rows`` is a DECODE window (the peer's ``is_prefill``)."""
    mdr, S = int(max_decode_rows), int(sub_chunk_rows)
    base = prefill_floor(mdr)
    if mdr < 1 or S <= base:
        raise ValueError(f"prefill_ladder: need 1 <= max_decode_rows and the sub_chunk_rows above its floor {base}, got {mdr}, {S}")
    out, r = [], 1
    while r < S:
        if r > base:
            out.append(r)
        r *= PREFILL_LADDER_BASE
    out.append(S)
    return tuple(out)


def prefill_floor(max_decode_rows: int) -> int:
    """formhp-v100bs32-1109 (review G3): the row count above which the PREFILL pieces own every window the decode graphs do not: ``min(max_decode_rows, V100_DENSE_ROWS)``.
    The decode ladder covers 1..V100_DENSE_ROWS densely, so with more than 8 seats (``max_decode_rows`` 72..256) a one-chunk window of 65..max_decode_rows rows that sits on
    no decode rung (a short prompt) must not be 'a decode window without a graph' (eager): it runs under a prefill piece. Below ``max_decode_rows`` 64 nothing changes."""
    return min(int(max_decode_rows), V100_DENSE_ROWS)


def window_class(rows: int, n_chunks: int, max_decode_rows: int, decode_buckets: Sequence[int]) -> str:
    """Which graph serves a window of ``rows`` dense rows in ``n_chunks`` chunks on a V100 seat: ``decode`` (a one-chunk window whose row count is a decode bucket),
    ``prefill`` (several chunks, more rows than ``max_decode_rows``, or a one-chunk window above :func:`prefill_floor` on no decode rung: a prefill piece, bucket by
    :func:`prefill_bucket_for`), ``eager`` (neither -- a count up to the floor that the decode ladder lacks: a defect, counted). With the decode ladder of
    :func:`decode_ladder` and the prefill ladder of :func:`prefill_ladder` every count 1..sub_chunk_rows is ``decode`` or ``prefill`` -- never ``eager``."""
    # a caller that asks often passes its OWN frozenset of rungs (the geometry caches one in __post_init__), so the membership test
    # costs nothing per window; a plain sequence is still accepted and made into a frozenset here
    rungs = decode_buckets if isinstance(decode_buckets, frozenset) else frozenset(int(b) for b in decode_buckets)
    if int(n_chunks) <= 1 and int(rows) in rungs:
        return "decode"
    if int(n_chunks) > 1 or int(rows) > int(max_decode_rows) or int(rows) > prefill_floor(max_decode_rows):
        return "prefill"
    return "eager"


def prefill_bucket_for(ladder: Sequence[int], dense_rows: int, n_chunks: int) -> int:
    """The bucket a prefill window runs in: a SINGLE chunk takes the smallest rung >= its dense rows (ceil, never floor: rows would be cut);
    several chunks always take the biggest rung S -- every non-final chunk has exactly S rows and the final one (whose size layer 0 does not
    know yet) is padded to S too. A chunk bigger than S is a protocol break (ValueError)."""
    top = int(ladder[-1])
    if int(dense_rows) < 1 or int(dense_rows) > top:
        raise ValueError(f"prefill window: chunk 0 announces {dense_rows} dense rows, the biggest bucket is {top} (1..{top} allowed)")
    if int(n_chunks) > 1:
        return top
    for r in ladder:
        if int(r) >= int(dense_rows):
            return int(r)
    return top


def window_refusal(rows: int, n_chunks: int, *, max_decode_rows: int, decode_buckets: Sequence[int], buffer_depth: int,
                   max_uses_per_window: int, seat_prefill: bool) -> Optional[Tuple[str, str]]:
    """The planner's refusal for ONE window BEFORE it is sent (P1, 10.11.): ``(key, text)`` or ``None`` when nothing refuses.
    The net knows three keys: ``n_chunks_budget`` (the window's counter block cannot carry the chunks), ``seat_prefill_off`` (a prefill
    window on a seat that takes no prefill rows) and ``window_eager`` (a count on no decode rung below the prefill floor). Host and peers
    classify a window the SAME way since S2a (``FormhpExchangeGeometry.is_prefill_window`` is :func:`window_class` over the boot-agreed
    ladder), so a one-chunk window above the floor is a prefill piece on both sides and needs no second verdict: the earlier
    ``partial_bytes_unequal`` case is gone. Ordered: budget (every class), then the seat limit, then ``eager``."""
    cls = window_class(rows, n_chunks, max_decode_rows, decode_buckets)
    n = int(n_chunks)
    if n >= 1 and (n - 1) // int(buffer_depth) >= int(max_uses_per_window):
        return ("n_chunks_budget",
                f"{n} chunks over {buffer_depth} buffered slots need {(n - 1) // int(buffer_depth)} window uses, "
                f"a window allows {max_uses_per_window}")
    if cls == "prefill" and not seat_prefill:
        return ("seat_prefill_off",
                f"a {rows}-row window in {n} chunk(s) is a prefill window and this seat takes no prefill rows")
    if cls == "eager":
        return ("window_eager",
                f"a {rows}-row window in {n} chunk(s) sits on no decode rung and below the prefill floor of {prefill_floor(max_decode_rows)}")
    return None


def chunk_budget_violation(chunked_prefill_size: Any, sub_chunk_rows: Any, buffer_depth: Any,
                           max_uses_per_window: Any, *, extra_rows: int = 0) -> Optional[str]:
    """The BOOT check behind :func:`window_refusal`'s ``n_chunks_budget``: ONE prefill pass carries at most
    ``chunked_prefill_size`` rows plus ``extra_rows`` more rows a mixed-chunk pass rides in the SAME pass (the running decode
    lines), and falls apart into ``ceil((chunked_prefill_size + extra_rows) / sub_chunk_rows)`` chunks; a window only rides
    ``(n - 1) // buffer_depth`` uses on its ``max_uses_per_window`` counter values. Returns the English sentence naming the
    breach (chunk count, every number, the mixed count when it is on, and the biggest ``chunked_prefill_size`` that still fits
    -- ``uses * depth * scr`` minus the mixed rows) or ``None`` when it fits.
    ``chunked_prefill_size`` None or <= 0 means CHUNKING IS OFF: no prefill pass bounds the window, so there is nothing to check
    (the named stand-in for that case is :func:`chunk_budget_unbounded_note`)."""
    if chunked_prefill_size is None:
        return None
    cps = int(chunked_prefill_size)
    if cps <= 0:
        return None
    scr, depth, uses = int(sub_chunk_rows), int(buffer_depth), int(max_uses_per_window)
    extra = int(extra_rows)
    n = -(-(cps + extra) // scr)                           # ceil: every row of the pass goes through a chunk
    if (n - 1) // depth >= uses:
        mixed = f" + {extra} mixed decode rows" if extra > 0 else ""
        return (f"a prefill pass of {cps} rows{mixed} in {scr}-row chunks is {n} chunks; over {depth} buffered slots that rides "
                f"{(n - 1) // depth} window uses on one window, and a window allows {uses} -- the biggest pass that fits is "
                f"{uses * depth * scr - extra} rows")
    return None


def chunk_budget_unbounded_note(sub_chunk_rows: Any, buffer_depth: Any, max_uses_per_window: Any) -> str:
    """formhp-pfrefuse-1110 (S3-Auflage): the BENANNTER Schutz when chunking is off (``chunked_prefill_size`` None or <= 0).
    Pure arithmetic, one sentence, no refusal: it names the biggest window the ring still bounds and where a longer prompt is
    turned away (the host's own send entry, by name) instead of a peer parking on an over-budget window."""
    scr, depth, uses = int(sub_chunk_rows), int(buffer_depth), int(max_uses_per_window)
    n = uses * depth                                       # the chunk count the biggest fitting window carries
    return (f"chunking is off: nothing bounds a prefill pass; the biggest window that fits is {uses * depth * scr} rows "
            f"({n} chunks of {scr}); a longer prompt is refused BY NAME at the host's send entry "
            f"(FORMHP-WINDOW-REFUSED key=n_chunks_budget), not by a parked peer")
