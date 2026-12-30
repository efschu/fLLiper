# SPDX-License-Identifier: Apache-2.0
"""The compressed rows and index keys of a DeepSeek-V4.1 conversation take as much of the card as the conversation has tokens.

They were allocated once, as long as the context: 1 040 bytes a token, 1 040 MiB for 1 048 576 tokens, also for a conversation of ten thousand. Now they are the parts of a conversation in ``formhp_talks``: the addresses the
recorded rounds know stand from the start on, memory comes in chunks of :data:`CHUNK` tokens (32.5 MiB), one of them ahead, and the rest of what the plan has booked is room for experts.

What this model does with rows that have no memory, and why nobody ever touches one:

* A round's search loads the rows its tokens see and no others, whatever width it was recorded for (deepseek_v41_index_kernels). The search it stands in for reads the whole width: with ``FLLIPER_DS41_SEARCH=0`` at the start
  the tables are whole.
* A token that sees fewer than 512 rows picks some it does not see, the first ones there are; their weight is zero, but zero times no number is none. They lie in the first chunk, which an open conversation always has.
* The write of an unfinished group goes to the last row of its table, in nearly every round. These rows have memory as long as the conversation is open.
* A prompt writes ahead of the runtime, in wide pieces and through all cards: there is memory for all of it before its first piece (DeepseekV41ForCausalLM._state_for).
* Every round is announced where it gets its number (:meth:`deepseek_v41_step.Fixed.comes`), whoever launches it: the runtime's decode or the one that sends the next round ahead (deepseek_v41_ahead).

Memory goes back when an answer is over and its rows are in host RAM (deepseek_v41_keep.Keeper.tick), and what a prompt does not need of it behind its beginning. The first conversation's pages belong to the lent expert rows,
too (formhp_talks_pages): they change their owner, and where no expert has come in meanwhile the rows still stand there.

``FLLIPER_DS41_KV_GROWS=0`` (read at the start) = the whole length from the start on, as before."""

from __future__ import annotations

import logging
import os
from typing import Any, Callable, List, Optional, Sequence

import torch

from flliper.srt import formhp_talks as talks_

logger = logging.getLogger(__name__)
MARK, ENV = "DS41-TABLES", "FLLIPER_DS41_KV_GROWS"
#: tokens that get memory at once: 32.5 MiB. A lent level of experts is 424 MiB, finer steps would give the experts nothing; the first chunk holds every row a token may pick without seeing it (16 384 rows of block 20)
CHUNK = 32768
#: conversations at once at the most (--max-running-requests): what the rounds have rows for (deepseek_v41_server.ROUND_ROWS: three for each of them, or more where some of them have less to guess). A place is addresses only
#: until somebody sits on it, so one conversation has the card it had with four places
PLACES = 8
#: the fields of an expert row whose pages a conversation may have. (Not its scales: a row without memory has to show 0xFF there, formhp_row_guard.)
EXPERTS = ("w13", "w2")


def on() -> bool:
    return os.environ.get(ENV, "1").strip().lower() not in ("0", "false", "off", "no")


def rings(text: Any, wide: int, spare: int, stages: int = 0, reads: int = 0) -> List[talks_.Part]:
    """What a conversation has beside its tables, whatever its length, as formhp_talks lays it out: the windows of the rounds, the open groups, the windows of the drafter's ``stages`` (12.6 MiB). With one place on the card they
    are ordinary buffers and stand always; with several they come and go with the conversation. ``reads``: deepseek_v41_step.standing_rows."""
    from flliper.srt.models.deepseek_v41_step import OPEN, open_rows, standing_rows

    c, f32 = text.cfg, torch.float32
    ring, _between, drafts = standing_rows(c.window, int(wide), text.back, int(spare), int(reads))
    out = [talks_.Part("window", c.layers * ring, 4 * c.head_dim, 0, f32)]
    out += [talks_.Part(("open", s, w), open_rows(wide, reads), 4 * int(text.get(f"layers.{s}.attn.compressor.{w}.weight").shape[0]), 0, f32) for s in c.kv_sources if c.ratios[s] > 1 for w in OPEN]
    return out + ([talks_.Part("drafts", int(stages) * drafts, 4 * c.head_dim, 0, f32)] if stages else [])


def buffers(fixed: Any, talks: int, also: Sequence[talks_.Part]) -> Callable[[Any], torch.Tensor]:
    """name -> the buffer ``name`` of every conversation, [talks, rows, values a row]: on the reservation, or where nothing can grow (:func:`build` has said why) in memory of its own, every place whole."""
    if fixed.tables is not None:
        return fixed.tables.all
    whole = {name: torch.zeros((talks, *t.shape), dtype=t.dtype, device=t.device) for name, t in fixed._mine().items() if name != "window"}
    whole.update({p.name: torch.zeros((talks, p.rows, p.width // 4), dtype=p.dtype, device=fixed.window.device) for p in also if p.name in ("window", "drafts")})
    logger.warning("%s every one of the %d places stands whole from the start on, %.0f MiB", MARK, talks, sum(t.numel() * t.element_size() for t in whole.values()) / 2**20)
    return whole.__getitem__


def _experts_go(nbytes: int) -> None:
    """A prompt is about to begin and lacks so much: lent levels go back until it is free beside what the owner of the card keeps for others."""
    from flliper.srt import formhp_scheduler_hooks as hooks
    from flliper.srt import formhp_vram_rest as rest

    hooks.lend_give_room(nbytes / 2**20 + rest.user_reserve_mib(), MARK)


def build(dev: torch.device, parts: Sequence[talks_.Part], most: int, talks: int = 1, open_fields: Optional[Callable[..., Any]] = None, also: Sequence[talks_.Part] = ()) -> Optional[talks_.Talks]:
    """The tables on a reservation, the first conversation's open, and the lend knows of them; None (said) = in memory of their own, whole. Only where the 5090's experts stand on such a reservation themselves: nobody else would
    take the room. ``also``: more parts of every conversation (:func:`rings`)."""
    from flliper.srt import formhp_kv_index_vmm as KI
    from flliper.srt import formhp_lend_vmm as LV
    from flliper.srt.models import deepseek_v41_index as index

    why = f"{ENV}=0" if not on() else "FLLIPER_DS41_SEARCH=0: such a search reads rows no token sees" if not index.on() else "" if KI.wanted() else "the experts of this card lie in memory that is not lent"
    vf, booked = None, talks_.size_of(parts)                                 # (what the plan has: the tables of one conversation at full length)
    parts = [*also, *parts]
    if not why:
        from flliper.srt.layers.moe import formhp_arena_vmm as V

        vf, why = (open_fields or V.open_fields)(dev, {talks_.FIELD: int(talks) * talks_.step_of(parts, 2 << 20)}, logger.info, demand=True)
    if vf is not None:
        try:
            got = talks_.Talks(vf, parts, most, talks, CHUNK, booked=booked)
            if dev.type == "cuda":
                got.on_a_card().experts_go = _experts_go
            rows = LV.arena()
            if rows is not None:                                             # (the first conversation's pages are the lent rows' as well: nothing goes to the driver and back between two answers)
                got.share(rows.vf, EXPERTS)
            got.open(0, 1)
            KI.install(got)
            return got
        except Exception as exc:  # noqa: BLE001 -- said; the tables as they have always been
            why = f"{type(exc).__name__}: {exc}"
            try:
                vf.close()
            except Exception:  # noqa: BLE001
                pass
    logger.warning("%s the tables stand whole from the start on: %s", MARK, why)
    return None
