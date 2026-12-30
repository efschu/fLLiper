# SPDX-License-Identifier: Apache-2.0
"""A long prompt whose pass pool grows from piece to piece, while what the card has left and what the pool holds free stay one sum.

Start 44 of the DeepSeek-V4.1 (27.12., 100 962 tokens): thirteen pieces of 7 767 rows on one decision. The pool grew from 3 714 to 5 222 MiB, the driver's free bytes fell from 2 034 to 560,
their sum stood at 5 314. Nothing that lies beside the pool -- an answer's landing place, an upload, each on a stream of its own -- finds room inside it: from the fifth piece on they met OOMs, the thirty-first
ended the server. Three readings took the one for the other: the piece that is the one before it once more (FORMHP-SAME-AGAIN), the width that ran before "with no more room than now", and the bytes beside live
blocks that counted as room. The rule is every model's; so are the card and the pool here, the sizing object and the pool's accounts are the server's."""
from __future__ import annotations

import collections
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_pdconc as pdc  # noqa: E402
from flliper.srt import formhp_pass_price as PRICE  # noqa: E402
from flliper.srt import formhp_pfpool as pp  # noqa: E402
from flliper.srt import formhp_plan as plan  # noqa: E402
from flliper.srt import formhp_same_again as SA  # noqa: E402
from flliper.srt import formhp_vram_rest as REST  # noqa: E402
from flliper.srt import formhp_worker_forward  # noqa: E402,F401 -- (what a decision looks up there is loaded with the real torch, in front of the stand-in)
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

MIB = 1 << 20
#: MiB of start 44: the card, what lies outside torch, the general pool and what of it is live, the graphs' free bytes, what is left in the pass pool behind a pass, what a pass takes beside its pool
CARD, ELSE, GENERAL, LIVE, GRAPHS, LEFT, BESIDE = 32111, 12891, 13472, 12792, 237, 888, 770
#: the pool behind the first, the second .. pass of 7 767 rows in it
POOL, WIDE = (3714, 4538, 4700, 4700, 5220, 5220, 5222), 7767


class Card:
    """The card and torch's books of it. A pass is some rows: its pool, what lies beside it, how low the driver's free bytes went."""

    def __init__(self):
        self.pool = self.cached = self.old = self.passes = self.refused = self.peak = 0
        self.lowest, self.widths, self.more = CARD, [], {}                                          # ``more``: what a pass takes beyond every price, by its number

    def reserved(self):
        return GENERAL + self.pool + self.old + self.cached

    def allocated(self):
        return LIVE + (LEFT if self.pool or self.old else 0)

    def free(self):
        return CARD - ELSE - self.reserved()

    def empty(self):
        """empty_cache: the whole segments beside the pool go back, of a pool nobody keeps all but what lives in it."""
        self.cached = 0
        if "pass" not in pp._KEPT and self.pool:
            self.pool, self.old, self.passes = 0, LEFT + 32, 0

    def torch(self):
        stats = lambda *a, **k: {"inactive_split_bytes.all.current": (GENERAL - LIVE - GRAPHS) * MIB}      # noqa: E731  (none of a growing segment: torch leaves those out)
        return types.SimpleNamespace(cuda=types.SimpleNamespace(
            mem_get_info=lambda *a, **k: (self.free() * MIB, CARD * MIB), memory_reserved=lambda *a, **k: self.reserved() * MIB, memory_allocated=lambda *a, **k: self.allocated() * MIB,
            max_memory_allocated=lambda *a, **k: self.peak * MIB, max_memory_reserved=lambda *a, **k: self.peak * MIB, reset_peak_memory_stats=lambda *a, **k: None, memory_stats=stats,
            current_device=lambda: 0, empty_cache=self.empty))

    def runs(self, rows):
        """A pass: what the decision asked for in front of it (the kept pool dropped, the cache emptied), then its bytes. -> did the card have them"""
        want, start = bool(pp._DROP["want"]), self.pool
        if want:
            pp._KEPT.clear(), pp._LEND.update(rows_max=0), pp._DROP.update(want=False)
        if want or pp._EMPTY["want"]:
            self.empty()
        pp._EMPTY.update(want=False)
        share = rows / WIDE
        size = max(self.pool, int(POOL[min(self.passes, len(POOL) - 1)] * share))
        begin = self.reserved()
        beside = max(0, int(BESIDE * share) - self.cached) + self.more.get(len(self.widths) + 1, 0)
        self.lowest = min(self.lowest, self.free() - (size - self.pool) - beside)
        ok = self.free() >= size - self.pool + beside
        self.refused += not ok
        self.pool, self.cached, self.peak = size, self.cached + beside - self.more.get(len(self.widths) + 1, 0), begin + (size - self.pool) + beside
        self.old, self.passes = 0, self.passes + 1
        self.widths.append(rows)
        pp._KEPT["pass"] = types.SimpleNamespace(id=(0, 7), snapshot=lambda: [{"total_size": size * MIB, "is_expandable": True, "is_large": True, "blocks": [
            {"state": "active_allocated", "size": LEFT * MIB}, {"state": "inactive", "size": (size - LEFT) * MIB}]}])
        pp._LEND["rows_max"] = max(rows, int(pp._LEND["rows_max"]))
        pp.STATS["passes"] = int(pp.STATS["passes"]) + 1
        pp._LASTPASS.update(id=int(pp._LASTPASS["id"]) + 1, res_start=begin * MIB, pool_start=(0 if want else start) * MIB, pool_after=size * MIB, own_peak=self.peak * MIB, rows=rows)
        return ok


@pytest.fixture(autouse=True)
def _nothing_stays():
    """What the passes here teach the server's modules is taken back: they live as long as the process."""
    keep = [(v, v.copy()) for m in (cf, pp, PRICE, REST, SA) for name, v in list(vars(m).items()) if not name.startswith("__") and isinstance(v, (dict, list, set, collections.deque))]
    PRICE.reset()
    yield
    for v, was in keep:
        v.clear()
        (v.update if isinstance(v, (dict, set)) else v.extend)(was)


@pytest.fixture(params=["what its rows ask for", "every distinct expert"])
def card(request, monkeypatch):
    """Both kinds of model: a pass that costs its rows (Qwen, the 95B) and one that costs its distinct experts (the 422B, the DeepSeek-V4.1)."""
    for name in ("STATS", "_PASS", "_LEND", "_EMPTY", "_DROP", "_CREDIT_CACHE", "_LASTPASS", "_CTX", "_KEPT", "_SHARED_EXP"):
        monkeypatch.setattr(pp, name, dict(getattr(pp, name)))
    for name in ("_RATIO", "_PTS", "_OUTSIDE", "_FRESH", "_FRESH_ROWS", "_WIDEN", "_WIDEN_RET", "_PASS_MS", "_OUTSIDE_OOM"):
        monkeypatch.setattr(pp, name, [])
    pp._KEPT.clear(), pp._LEND.update(rows_max=0), pp._EMPTY.update(want=False), pp._DROP.update(want=False, assume=False), pp._CREDIT_CACHE.update(key=None)
    pp._PASS.update(active=False)
    pp._RATIO[:], pp._OUTSIDE[:] = [POOL[0] / WIDE], [BESIDE * MIB]
    pdc.reset_serial_rounds_for_tests()
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER", "0")
    monkeypatch.setattr(plan, "model_profile", lambda: {"pass_saturates": True} if request.param.startswith("every") else {})
    for name, fn in dict(on=lambda: True, min_rows=lambda: 1024, planned_form=lambda rows: (1, int(rows)), _expandable_usable=lambda: True).items():
        monkeypatch.setattr(pp, name, fn)
    for name, fn in dict(fill_transient_bytes=lambda: 0, side_transient_bytes=lambda: (0, 0), user_reserve_bytes=lambda: 0, graph_private_free_bytes=lambda: GRAPHS * MIB, _kv_staging=lambda rows: 0,
                         _effective_raw=lambda rows, *a, **k: int((1978 + 0.3226 * rows) * MIB) if rows >= 1024 else 885 * MIB).items():        # 4 484 MiB at 7 767 rows, the pool and what lies beside it
        monkeypatch.setattr(cf, name, fn)
    monkeypatch.setattr(cf.PW, "open_watch", lambda *a, **k: None, raising=False)
    c = Card()
    monkeypatch.setattr(SA, "refused", lambda torch=None: c.refused)
    monkeypatch.setattr(pp, "pass_peak_reserved", lambda i: c.peak * MIB)
    monkeypatch.setattr(SA, "PIECES", {"rid": None, "tokens": 0, "ran": [], "seen": None})
    monkeypatch.setitem(sys.modules, "torch", c.torch())
    return c


def _reads(card, tokens, again=True, caught=False):
    """The prompt piece by piece, as ``formhp_same_again`` and the hook in front of a pass do it. -> (the widths, why each was worked out; "" = it was the last one once more)"""
    fit, rec, done, why = cf.ChunkFit(WIDE, 1), None, 0, []
    card.fit = fit
    fit.sample = (6839, 4360 * MIB)
    req = types.SimpleNamespace(rid="a long one", origin_input_ids=range(tokens))
    sched = types.SimpleNamespace(chunked_req=None, _formhp_chunk_fit=fit)
    for ct in range(1, 200):
        left = tokens - done
        SA.begins(sched, fit)
        said = "nothing to go by" if rec is None or not again else "the last" if left <= rec["width"] else fit.again(ct, rec, done, (), left)
        rows = rec["width"] if not said else fit.decide(ct, first_rem=left, first_prefix=done)
        if said:
            note = fit.again_note()
            rec = None if note is None else dict(note, width=int(rows), cap=int(fit.cap))
        rows = min(int(rows), left)
        why.append(said)
        fit.note_forward(ct + 1, rows)
        assert card.runs(rows) or caught, f"piece {ct}, {rows} rows, met an OOM: {card.widths}, worked out: {why}"
        done += rows
        sched.chunked_req = req if done < tokens else None
        SA.note_end(sched)
        if done >= tokens:
            return why
    raise AssertionError(f"not read in 199 pieces: {card.widths[-9:]}")


def test_the_sum_stands_while_the_pool_grows(card):
    """What the three readings looked at."""
    seen = []
    for _ in POOL:
        card.runs(WIDE)
        pp._CREDIT_CACHE["key"] = None
        card.cached = 0
        seen.append((card.free(), pp.kept_free_bytes() // MIB))
    assert len({a + b for a, b in seen}) == 1 and seen[0][0] - seen[-1][0] == 1508, seen


@pytest.mark.parametrize("again", [True, False])
def test_no_piece_of_a_long_prompt_meets_an_oom(card, again):
    """With one decision for all its pieces, and with one for each (the width that ran before is a floor then)."""
    why = _reads(card, 100_962, again)
    assert card.refused == 0 and card.lowest > 0 and sum(card.widths) == 100_962
    assert min(card.widths[:-1]) >= 4096 and len(card.widths) <= 22, card.widths                    # narrower where it has to be, and no splinters: a pool that holds what a pass needs beside it goes
    assert not again or "the card has less beside the pool" in why, why


@pytest.mark.parametrize("again", [True, False])
def test_behind_a_refused_allocation_the_pieces_are_narrower_and_the_prompt_has_one_line(card, monkeypatch, caplog, again):
    """Something nobody booked takes 3 000 MiB in the fourth piece and in the seventh: somebody catches the OOM, the pass comes through. The next piece is narrower, and so is every one behind it."""
    monkeypatch.setitem(globals(), "POOL", (3000,))
    card.more = {4: 3000, 7: 3000}
    with caplog.at_level("INFO"):
        why = _reads(card, 100_962, again, caught=True)
    w = list(card.widths)
    assert card.refused >= 1 and w[2] == w[3] > 7000 and w[3] // 2 <= max(w[4:]) <= w[3] * 7 // 8, (w, why)
    assert not again or why[4] == "the card refused an allocation", why
    said = [r.getMessage() for r in caplog.records if r.getMessage().startswith(SA.OOM_MARK)]
    assert len(said) == 1 and f"refused {card.refused} allocations in {card.refused} of {len(w)} pieces" in said[0] and f"piece 4: 1 in {w[3]} rows, then {w[4]}" in said[0], said
    assert card.fit._refused_width() < w[3]                                                         # to the end of this prompt ..
    card.fit.half_read = None
    assert card.fit._refused_width() is None                                                        # .. and no further
    caplog.clear()
    card.more = {}
    _reads(card, 60_000, again)
    assert not [r for r in caplog.records if SA.OOM_MARK in r.getMessage()]                         # the next prompt met none: no line


def test_a_pool_that_stands_still_is_worked_out_once(card, monkeypatch):
    """Nothing is asked twice where the card's own part stays what it was: a pass pool that does not grow, and room beside it."""
    monkeypatch.setitem(globals(), "POOL", (3000,))
    why = _reads(card, 100_962)
    assert card.refused == 0 and len(set(card.widths[1:-1])) == 1 and card.widths[1] > 7000 and sum(1 for w in why if w) <= 3, (card.widths, why)


def test_the_bytes_beside_live_blocks_are_no_room(card):
    """443 MiB of the general pool lie beside live blocks; torch counts them, and nothing of a growing segment. The kept pool's free bytes were taken off that figure though they are not in it, and 0 was left."""
    assert pp.pinned_general_bytes(sys.modules["torch"]) == 443 * MIB
    card.runs(WIDE)
    assert pp.kept_split_free_bytes() == 0 and pp.pinned_general_bytes(sys.modules["torch"]) == 443 * MIB
    fixed = {"total_size": 100 * MIB, "blocks": [{"state": "active_allocated", "size": 30 * MIB}, {"state": "inactive", "size": 70 * MIB}]}
    pp._KEPT["pass"] = types.SimpleNamespace(id=(0, 7), snapshot=lambda: [fixed])
    assert pp.kept_split_free_bytes() == 70 * MIB                                                   # a segment of fixed size is in torch's figure, as before


def test_what_a_dropped_pool_gives_back():
    """Whole pieces of 20 MiB without a live block; a fixed segment all or nothing."""
    live, gone = (lambda m: {"state": "active_allocated", "size": m * MIB}), (lambda m: {"state": "inactive", "size": m * MIB})
    seg = lambda *b, exp=True, large=True: {"total_size": sum(x["size"] for x in b), "is_expandable": exp, "is_large": large, "blocks": list(b)}      # noqa: E731
    assert pp.segment_returns(seg(gone(35), live(10), gone(155))) == (20 + 140) * MIB               # 0 .. 35 holds one whole piece, 45 .. 200 the seven from 60 on
    assert pp.segment_returns(seg(gone(30), live(1), gone(9))) == 20 * MIB and pp.segment_returns(seg(live(1), gone(18), live(1))) == 0
    assert pp.segment_returns(seg(live(1), gone(7), large=False)) == 6 * MIB
    assert pp.segment_returns(seg(gone(33))) == 33 * MIB and pp.segment_returns(seg(gone(33), live(1), exp=False)) == 0 and pp.segment_returns(seg(gone(33), exp=False)) == 33 * MIB
