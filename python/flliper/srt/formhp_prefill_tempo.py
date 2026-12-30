"""FORMHP-PREFILL-TEMPO: how long computing so many tokens of a prompt takes on this server, by its own prompts.

Who can either wait for something or compute it asks here what the second costs (``formhp_l3d``: a request waits for the disk no longer than that). There is no rate in the code: a rate is this
model's, on these cards, and not the same for a short and a long prompt.

Every prompt this server computes is a sample: the tokens that were computed, and the time from its first pass to its first token (``pdflip.prefill_clock.prefill_seconds``; whatever ran in between
belongs to it, a prompt that waits would have to live with it as well). Of each size, a power of two, the last KEEP are held, and the middle one counts. Between two sizes the time is interpolated, beyond the
smallest and the largest it goes with the tokens. Until this start has SURE prompts of a size, the last starts' figure for it stands (``formhp_boot_measure``, per model and card): it is needed most
right behind a start, when every conversation is on the disk and nothing has been computed yet. In the first start that measures prompts at all, and until it has computed one, it is the rate of the last
start's passes (:func:`guess`), where the model keeps one.

Scheduler thread only. Fremdprojekte: the front's r_D probe (``prefill_clock``, taken: its clock), ``formhp_chunk_fit.longrest_pass_tok_s`` (the rate of ONE pass of a model with a chunk room: DeepSeek has none),
``formhp_chunk_auto.write_rate`` (written by hand from a measurement)."""

from __future__ import annotations

import collections
import logging
from typing import Any, Deque, Dict, Optional, Tuple

from flliper.srt import formhp_boot_measure as _store
from flliper.srt.pdflip.prefill_clock import prefill_seconds

logger = logging.getLogger(__name__)

MARK = "FORMHP-PREFILL-TEMPO"
#: prompts of a size that are held, and from how many on they count for themselves
KEEP, SURE = 9, 3
#: fewer computed tokens than this say nothing about more of them
MIN_TOKENS = 256
#: a size is written down again when its figure has moved by more than this share
MOVED = 0.1

_OWN: Dict[int, Deque[Tuple[int, float]]] = {}       # size (bit length of the tokens) -> this start's last prompts, (tokens computed, seconds)
_LAST: Dict[int, Tuple[int, float]] = {}             # .. the last starts' figure
_TOLD: Dict[int, float] = {}                         # .. seconds a token as they were written down last
_GUESS: Dict[str, float] = {}                        # tokens a second of the last start's passes


def arm(path: Optional[str] = None) -> int:
    """Once, when somebody begins to ask: what the last starts of this model on this card have measured. -> how many sizes"""
    _LAST.clear()
    try:
        key = _store.armed_key()
        _LAST.update(_store.prefill_table(key, path) if key else {})
        logger.info("%s of the last starts: %s; three prompts of a size and this start's own count", MARK, ", ".join(f"{n} tokens in {s:.1f} s" for n, s in sorted(_LAST.values())) or "nothing measured yet")
    except Exception as exc:  # noqa: BLE001 -- a help, never in the way
        logger.warning("%s what the last starts measured cannot be read (%s: %s)", MARK, type(exc).__name__, exc)
    return len(_LAST)


def guess(tok_s: Any) -> None:
    """The passes of the last start computed so many tokens a second (``formhp_class_cost.PrefillClock``, measured per model and cards); None or 0 = nobody has said so."""
    _GUESS.clear()
    if tok_s:
        _GUESS["tok_s"] = float(tok_s)


def _middle(of: Deque[Tuple[int, float]]) -> Tuple[int, float]:
    return sorted(of, key=lambda x: x[1] / x[0])[len(of) // 2]


def _figures() -> Dict[int, Tuple[int, float]]:
    return {**_LAST, **{c: _middle(of) for c, of in _OWN.items() if len(of) >= SURE or c not in _LAST}}


def note(tokens: int, seconds: float) -> None:
    """``tokens`` of a prompt were computed in ``seconds``."""
    if int(tokens) < MIN_TOKENS or not seconds > 0.0:
        return
    size = int(tokens).bit_length()
    of = _OWN.setdefault(size, collections.deque(maxlen=KEEP))
    of.append((int(tokens), float(seconds)))
    n, s = _middle(of)
    if len(of) >= SURE and abs(s / n - _TOLD.get(size, 0.0)) > MOVED * _TOLD.get(size, 0.0):
        _TOLD[size] = s / n
        _store.note_prefill({c: _middle(x) for c, x in _OWN.items() if len(x) >= SURE})


def on_prefilled(req: Any) -> None:
    """The prefill of ``req`` has ended, its first token is not in ``output_ids`` yet. (A request that had some was taken back and computed again: its clock runs from its first pass in this server.) Never raises."""
    try:
        s = prefill_seconds(getattr(req, "time_stats", None))
        if s is not None and not getattr(req, "output_ids", None):
            note(len(req.origin_input_ids) - int(getattr(req, "cached_tokens", 0) or 0), s)
    except Exception as exc:  # noqa: BLE001 -- an instrument never breaks the result path
        logger.debug("%s skipped: %r", MARK, exc)


def seconds(tokens: int) -> Optional[float]:
    """What computing ``tokens`` takes here; None = nobody has measured a prompt yet."""
    points = sorted(_figures().values())
    if not points:
        return int(tokens) / _GUESS["tok_s"] if _GUESS else None
    if int(tokens) <= 0:
        return 0.0
    under, over = [p for p in points if p[0] <= tokens], [p for p in points if p[0] > tokens]
    if under and over:
        (a, s), (b, t) = under[-1], over[0]
        return s + (t - s) * (int(tokens) - a) / (b - a)
    a, s = under[-1] if under else over[0]
    return s * int(tokens) / a


def _reset_for_tests() -> None:
    for d in (_OWN, _LAST, _TOLD, _GUESS):
        d.clear()
