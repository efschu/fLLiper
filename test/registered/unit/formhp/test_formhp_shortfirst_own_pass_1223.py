# SPDX-License-Identifier: Apache-2.0
"""SCHEDULER_RULES R2 beside a long prompt that is being read: a short request gets a pass of its own, and a seat that is just being
mapped for it is waited for instead of a whole wide pass.

Device, 23.12.2026, Start 10 (7e4238c96b), prompts of 30-45 tokens beside one of 70 000: first tokens after 1.8-6.1 s. Admitted into a pass of 13 995 rows that ran 2.0 s;
the seat's pages were in place after 139 ms, the pass had gone, 1.9 s more.

The passes here are the scheduler's OWN lines (cut out of ``Scheduler._get_new_batch_prefill_raw`` / ``get_next_batch_to_run`` and run as they stand) around the real ``PrefillAdder``, the real
``formhp_short_first`` and the REAL seat count (``Scheduler._uniform_allocatable_reqs`` -> ``get_num_allocatable_reqs`` -> ``formhp_seats.admission_cap``, asked by the loop's own line); the
test's are the clock, the card (a time per row), the seats' runtime (how many have pages) and the request rows. Start 11 (8aff78c6f8) died on the count: this rig had taken the long prompt's seat
off by itself, the scheduler did not, two seats, the long prompt on one, two short ones admitted, row 3 without memory.
"""
import inspect
import os
import sys
import textwrap
import threading
import time
import types
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_scheduler_hooks as hooks  # noqa: E402
from flliper.srt import formhp_seats as fs  # noqa: E402
from flliper.srt import formhp_short_first as sf  # noqa: E402
from flliper.srt.managers import scheduler as sm  # noqa: E402
from flliper.srt.managers.schedule_batch import Req  # noqa: E402
from flliper.srt.managers.schedule_policy import AddReqResult, PrefillAdder  # noqa: E402
from flliper.srt.mem_cache.base_prefix_cache import DecLockRefResult, IncLockRefResult  # noqa: E402
from flliper.srt.server_args import ServerArgs, set_global_server_args_for_scheduler  # noqa: E402
from flliper.srt.utils.common import Range  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=25, suite="base-a-test-cpu")

WIDTH, PAGE = 14_336, 64
WIDE_MS_PER_ROW, NARROW_MS, NARROW_MS_PER_ROW = 0.125, 100.0, 1.0               # the device's: 14 000 rows 1.75 s; 45 rows 0.1-0.2 s, 300 rows 0.4-0.55 s


# ------------------------------------------------------------------------------------------------------------------------------------------- the scheduler's own lines
def _cut(fn, first, last, after=False):
    """The lines of ``fn`` from the one that contains ``first`` to the one that contains ``last`` (``after``: up to, not with it), dedented."""
    src = inspect.getsource(fn).splitlines()
    i = next(k for k, l in enumerate(src) if first in l)
    j = next(k for k, l in enumerate(src) if k >= i and last in l)
    return textwrap.dedent("\n".join(src[i: j + (0 if after else 1)]))


def _own_lines():
    raw = sm.Scheduler._get_new_batch_prefill_raw
    cont = _cut(raw, "_short_first = _formhp_short_first.before_chunk(self, adder, running_batch)", "_formhp_short_first.after_chunk(self, adder, _short_first)")
    after = _cut(raw, "if _formhp_short_first.alone(_short_first) and not adder.can_run_list:", "can_run_list: List[Req] = adder.can_run_list")
    count = _cut(raw, "_own_pass = _formhp_short_first.alone(_short_first)", "self.chunked_req.inflight_middle_chunks += 1")
    pack = _cut(raw, "_fc_token = _formhp_short_first.first_chunk_pack(self, adder, running_batch)", "_fc_token = _formhp_short_first.first_chunk_pack(self, adder, running_batch)")
    fresh = _cut(raw, "if adder.new_chunked_req is not None:", "self.chunked_req = adder.new_chunked_req")
    batch = _cut(raw, "new_batch = ScheduleBatch.init_new(", "new_batch.pdflip_anchor_tail_bodies = _tails_in_batch", after=True)
    seats = _cut(raw, "_carried_n = len(adder.can_run_list) if adder.multi_anchor_tails else 0", "_slot_held += _sits_out")
    full = _cut(raw, "if _count_veto and len(", "running_batch.batch_is_full = True")
    order = _cut(raw, "_formhp_short_first.short_before_long(self)", "_formhp_short_first.short_before_long(self)")
    body = "\n".join([order,
        "_short_first = None", "if self.chunked_req is not None:", "    self.chunked_req.init_next_round_input()", textwrap.indent(cont, "    "),
        "adder.chunked_req_outstanding = self.chunked_req is not None", "running_bs, _head_inputs, _count_veto = len(running_batch.reqs), None, True", seats, "def full():",
        textwrap.indent(full, "    "), "    return running_batch.batch_is_full", pack, "walk(self, adder, full)", after, "if not can_run_list:", "    return None",
        "self.waiting_queue = [x for x in self.waiting_queue if not any(x is r for r in can_run_list)]", fresh, count, "_tails_in_batch = ()", batch, "return new_batch"])
    ns = dict(vars(sm))
    ns["ScheduleBatch"] = NS(init_new=lambda reqs, *a, chunked_req=None, **k: NS(reqs=list(reqs), chunked_req=chunked_req))
    exec("def build(self, adder, running_batch, walk):\n" + textwrap.indent(body, "    "), ns)  # noqa: S102
    head = _cut(sm.Scheduler.get_next_batch_to_run, "if self.chunked_req.extend_range.end > len(self.chunked_req.prefix_indices)", "self.stash_chunked_request(self.chunked_req)")
    exec("def stash(self, _side_busy=False):\n" + textwrap.indent(head, "    "), ns)  # noqa: S102
    return ns["build"], ns["stash"]


BUILD, STASH = _own_lines()


def _req(rid, new, cached=0):
    r = MagicMock(spec=Req)
    r.rid, r.priority, r.output_ids = rid, 0, []
    r.origin_input_ids = r.full_untruncated_fill_ids = list(range(cached + new))
    r.prefix_indices = list(range(cached))
    r.num_matched_prefix_tokens, r.state_anchor_depth = cached, None
    r.host_hit_length = r.swa_host_hit_length = r.mamba_host_hit_length = 0
    r.sampling_params = NS(max_new_tokens=8, ignore_eos=False)
    r.time_stats = NS(wait_queue_entry_time=0.0)
    r.retracted_stain = r.born_spilled = r.born_spilled_deep = False
    r.last_node = r.mamba_pool_idx = r.extend_range = r.req_pool_idx = None
    r.inflight_middle_chunks = 0
    r.finished.return_value = r.needs_host_load_back.return_value = False
    r.set_extend_range = lambda a, b: setattr(r, "extend_range", Range(a, b))
    return r


def _tree():
    t = MagicMock()
    for f in ("full_evictable_size", "swa_evictable_size", "evictable_size"):
        getattr(t, f).return_value = 0
    t.disable = False
    t.inc_lock_ref.return_value, t.dec_lock_ref.return_value = IncLockRefResult(), DecLockRefResult()
    return t


class _Seats:
    """The seats' runtime: ``granted`` of them have pages, nobody opens another in here."""

    engaged, inflight, live = True, None, 0

    def __init__(self, granted, rows=None):
        self.granted = granted
        self.mapper = NS(ops=NS(posts=None if rows is None else NS(mapped_rows=rows)))

    def want(self, n):
        return self.granted

    def v100_seat_limit(self):
        return 0

    def drain(self, in_run=False):
        pass


class _Rows:
    def __init__(self, host):
        self.host = host

    free_slots = property(lambda self: self.host.free_rows)

    def available_size(self):
        return len(self.host.free_rows)


class _Host:
    """The scheduler of a Form B host: one long prompt half read, a queue, a card with a time per row. ``seats`` of eight have pages; request rows 1 .. seats are mapped (0 is the padding's)."""

    get_num_allocatable_reqs = sm.Scheduler.get_num_allocatable_reqs
    _uniform_allocatable_reqs = sm.Scheduler._uniform_allocatable_reqs
    _carried_slot_held = staticmethod(sm.Scheduler._carried_slot_held)
    _parked_carrier_discount = sm.Scheduler._parked_carrier_discount
    _pdflip_d_seat_cap = _tp_head_enforcer_gate = None

    def __init__(self, monkeypatch, long_new=70_000, seats=8, refuse=()):
        self.t, self.first, self.passes, self.computed = 0.0, {}, [], {}
        monkeypatch.setattr(sf, "time", NS(perf_counter=lambda: self.t / 1e3))
        monkeypatch.setattr(sf, "_match", lambda sched, req: None)
        monkeypatch.setattr(sf, "side_lane", lambda sched, creq: False)
        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))
        self._formhp_solo, self.tree_cache, self.waiting_queue, self.seats, self.refuse = True, _tree(), [], seats, refuse
        for n in ("token_to_kv_pool_allocator", "model_config", "enable_overlap", "spec_algorithm"):
            setattr(self, n, None)
        monkeypatch.setattr(fs, "_RT", _Seats(seats))
        monkeypatch.setattr(sm, "get_server_args", lambda: NS(pp_max_micro_batch_size=8))
        self._pdflip_d_seat_cap, self._tp_head_enforcer_gate = lambda: None, lambda: NS(enabled=False)
        self.admission_limiter, self.parked_decode_set = NS(current=8), NS(admission_headroom=lambda running, res: res, carrier_discount=lambda: 0)
        self.free_rows = list(range(1, 9))
        self.req_to_token_pool = _Rows(self)
        self.running_batch = NS(reqs=[], batch_is_full=False)
        self.long = self.chunked_req = _req("long", long_new)
        self._seat(self.long)
        self.arrive, self.stay = [], min(2, seats - 2)                               # [(ms, request)]; how many answers go on behind a pass
        self.sent, self.most, self.chunked_prefill_size = {}, None, WIDTH             # (``most``: --prefill-max-requests)
        self._pdflip_sa_pass = 0

    def _seat(self, r):
        """A request's row, the lowest free one, as the allocator gives it: the seat guard ends the server on a row without pages."""
        r.req_pool_idx = self.free_rows.pop(0)
        assert r.req_pool_idx <= self.seats, f"{r.rid} sits on row {r.req_pool_idx}, {self.seats} seats have pages"

    def _leave(self, r):
        self.free_rows = sorted(self.free_rows + [r.req_pool_idx])
        r.req_pool_idx = None

    def stash_chunked_request(self, req):
        assert self.computed.get(req.rid, 0) >= req.extend_range.end, "rows nobody computed go into the cache"
        req.prefix_indices = list(range(req.extend_range.end))

    def _walk(self, _self, adder, full):
        for r in list(self.waiting_queue):
            if full():
                break
            got = AddReqResult.OTHER if r.rid in self.refuse else adder.add_one_req(r, truncation_align_size=None)
            if got != AddReqResult.CONTINUE:
                break

    def step(self):
        """One pass: the scheduler's lines, then the card. -> the batch"""
        for a in [a for a in self.arrive if a[0] <= self.t]:
            self.arrive.remove(a)
            self.waiting_queue.append(a[1])
            self.sent[a[1].rid] = a[0]
        if self.chunked_req is not None and self.chunked_req.extend_range is not None:
            STASH(self)
        self._pdflip_sa_pass += 1
        self.running_batch.batch_is_full = False
        al = MagicMock()
        for f in ("full_available_size", "swa_available_size", "available_size"):
            getattr(al, f).return_value = 1_000_000
        rb = MagicMock()
        rb.reqs = list(self.running_batch.reqs)
        adder = PrefillAdder(page_size=PAGE, tree_cache=self.tree_cache, token_to_kv_pool_allocator=al, running_batch=rb, new_token_ratio=1.0, rem_input_tokens=1_000_000,
                             rem_chunk_tokens=WIDTH, num_mixed_decode_tokens=0, priority_scheduling_preemption_threshold=0, prefill_max_requests=self.most)
        counted = self.long.inflight_middle_chunks
        b = BUILD(self, adder, self.running_batch, self._walk)
        if b is None:
            return None
        rows = {r.rid: r.extend_range.end - r.extend_range.start for r in b.reqs}
        shorts = [r for r in b.reqs if r is not self.long]
        self.t += WIDE_MS_PER_ROW * sum(rows.values()) + (20.0 * len(shorts)) if "long" in rows else NARROW_MS + NARROW_MS_PER_ROW * sum(rows.values())
        for r in b.reqs:
            self.computed[r.rid] = r.extend_range.end
            if r.req_pool_idx is None:
                self._seat(r)
        for r in shorts:
            assert r.extend_range.end == len(r.origin_input_ids)                    # admitted whole, never a second continuation
            self.first[r.rid] = self.t - self.sent[r.rid]
        there = self.running_batch.reqs + shorts
        stay = there[max(0, len(there) - self.stay):]                                # answers end, the seats turn over
        for r in there[: len(there) - len(stay)]:
            self._leave(r)
        self.running_batch.reqs = stay
        if self.long.inflight_middle_chunks > counted:
            assert self.long in b.reqs
            self.long.inflight_middle_chunks -= 1                                    # the result of the piece
        self.passes.append((sorted(rows), rows.get("long", 0), b))
        return b

    def read(self, limit=200):
        for _ in range(limit):
            self.step()
            if self.chunked_req is None:
                return self.t
        raise AssertionError("the long prompt never ended")


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for k in ("FLLIPER_FORMHP_SHORT_PASS", "FLLIPER_FORMHP_SHORT_PASS_FRAC", "FLLIPER_FORMHP_SHORT_FIRST", "FLLIPER_FORMHP_SHORT_FIRST_ROWS", "FLLIPER_FORMHP_SEATS_PASS_WAIT_MS"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setitem(hooks.HAUS_CHAIN, "park", False)
    monkeypatch.setattr(cf, "PREFILL_ROUNDS", [])                                    # no pass measured, unless the test says so


# ------------------------------------------------------------------------------------------------------------------------------------------- the first long prompt after a start
def _warm(monkeypatch, n=12):
    """What the warm-up leaves: ``n`` passes of all widths, as the pass clock writes them down (a fixed part, then this card's time per row)."""
    monkeypatch.setattr(cf, "PREFILL_ROUNDS", [(r, NARROW_MS + WIDE_MS_PER_ROW * r) for r in (64, 128, 512, 1024, 2048, 4096, 8192, 14_336, 14_336, 8192, 64, 64)[:n]])


def _in_the_first_piece(monkeypatch, n, new=45, long_new=70_000):
    _warm(monkeypatch, n)
    h = _Host(monkeypatch, long_new=long_new)
    h.arrive = [(100.0, _req("kurz", new))]
    h.step()
    h._formhp_short_first = sf.State()                                               # its first piece ran as a new prompt's: the rule counts from the second on, the first it sees
    h.read()
    return h


def test_beside_the_very_first_long_prompt_a_short_one_is_in_the_next_pass(monkeypatch):
    h = _in_the_first_piece(monkeypatch, 12)
    assert [p[0] for p in h.passes[:3]] == [["long"], ["kurz"], ["long"]]
    assert h.first["kurz"] == pytest.approx(WIDTH * WIDE_MS_PER_ROW - 100.0 + NARROW_MS + 45 * NARROW_MS_PER_ROW)
    assert sum(p[1] for p in h.passes) == 70_000


def test_beside_one_of_two_pieces_too(monkeypatch):
    h = _in_the_first_piece(monkeypatch, 12, long_new=28_000)
    assert [p[0] for p in h.passes] == [["long"], ["kurz"], ["long"]]
    assert _in_the_first_piece(monkeypatch, 0, long_new=28_000).first["kurz"] > h.first["kurz"] + 1_000.0       # behind the second piece, or in it


def test_with_too_few_passes_measured_its_own_first_cycle_is_waited_for(monkeypatch):
    h = _in_the_first_piece(monkeypatch, cf.PREFILL_FIT_MIN_ROUNDS - 1)
    assert [p[0] for p in h.passes[:3]] == [["long"], ["long"], ["kurz"]]


def test_the_start_value_is_the_line_at_the_width_of_the_pass_and_goes_with_the_first_cycle(monkeypatch):
    _warm(monkeypatch)
    h = _Host(monkeypatch)
    assert sf._start_ms_per_row(h, h.long, WIDTH) == pytest.approx(NARROW_MS / WIDTH + WIDE_MS_PER_ROW)
    h.waiting_queue.append(_req("gross", 60_000))                                    # (somebody waits, nobody rides)
    h.step()
    st = sf.state(h)
    assert st.ms_per_row is None and st.start_ms_per_row == pytest.approx(NARROW_MS / WIDTH + WIDE_MS_PER_ROW)
    h.step()
    assert st.start_ms_per_row is None and st.ms_per_row == pytest.approx(WIDE_MS_PER_ROW)


def test_a_price_measured_on_d_goes_before_the_line(monkeypatch):
    _warm(monkeypatch)
    h = _Host(monkeypatch)
    price = NS(d_live_price=lambda: (lambda n, depth: 0.5 * n / 1000.0, "live", 0))
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_pdv100_adopt", price)
    assert sf._start_ms_per_row(h, h.long, WIDTH) == pytest.approx(0.5)
    price.d_live_price = lambda: None                                                # none yet
    assert sf._start_ms_per_row(h, h.long, WIDTH) == pytest.approx(NARROW_MS / WIDTH + WIDE_MS_PER_ROW)


def test_a_stream_of_them_from_the_start_on_takes_the_long_prompts_share_and_no_more(monkeypatch):
    _warm(monkeypatch)
    h = _Host(monkeypatch)
    n = 0
    for _ in range(200):
        while len(h.waiting_queue) < 3:
            n += 1
            h.waiting_queue.append(_req(f"k{n}", 45)), h.sent.update({f"k{n}": h.t})
        h.step()
        if h.chunked_req is None:
            break
    alone = 70_000 * WIDE_MS_PER_ROW
    assert h.chunked_req is None and h.first and h.t <= (1.0 + sf.share()) * alone + WIDTH * WIDE_MS_PER_ROW * sf.share()


# ------------------------------------------------------------------------------------------------------------------------------------------- the own pass
def _one_short(monkeypatch, own, new=45):
    monkeypatch.setenv("FLLIPER_FORMHP_SHORT_PASS", "1" if own else "0")
    h = _Host(monkeypatch)
    h.arrive = [(2_000.0, _req("kurz", new))]                                        # in the middle of the second piece
    end = h.read()
    return h, end


def test_a_short_request_has_its_first_token_behind_the_running_piece_and_its_own_narrow_pass(monkeypatch):
    before, end0 = _one_short(monkeypatch, own=False)
    h, end = _one_short(monkeypatch, own=True)
    running = 2 * WIDTH * WIDE_MS_PER_ROW - 2_000.0                                  # what the second piece still ran when it came
    assert before.first["kurz"] > running + 0.95 * WIDTH * WIDE_MS_PER_ROW           # with the long prompt's third piece
    assert h.first["kurz"] == pytest.approx(running + NARROW_MS + 45 * NARROW_MS_PER_ROW)
    k = next(i for i, p in enumerate(h.passes) if p[0] == ["kurz"])
    b = h.passes[k][2]
    assert b.chunked_req is None and b.contains_last_prefill_chunk is True and b.formhp_short_pass is True      # a batch of whole prompts: its first tokens are sampled
    assert h.passes[k - 1][1] == h.passes[k + 1][1] == WIDTH                         # the long prompt's pieces are the ones it had: nothing computed twice, nothing left out
    assert sum(p[1] for p in h.passes) == 70_000 and h.long.inflight_middle_chunks == 0
    assert end - (70_000 * WIDE_MS_PER_ROW) == pytest.approx(NARROW_MS + 45 * NARROW_MS_PER_ROW)       # and it is longer by that pass, by nothing else
    assert all(p[2].formhp_short_pass is False for i, p in enumerate(h.passes) if i != k)


def _places(h, talks):
    h.tp_worker, h.most = NS(model_runner=NS(model=NS(fixed=NS(talks=talks)))), 1
    return h


@pytest.mark.parametrize("talks", [4, 1])
def test_a_prompt_that_has_to_be_read_whole_is_not_interrupted_and_the_short_ones_come_before_the_next_long_one(monkeypatch, talks):
    """FORMHP-PLACES (DeepSeek-V4.1 with several places). While a long prompt is read a second long one comes, then two short ones. The first one's pieces follow each other: a pass between two of them would lie in the
    buffers it goes on from. Behind its end the short ones are read, then the second long one. Every other model: a pass of its own behind the running piece, as above."""
    h = _places(_Host(monkeypatch), talks)
    second = _req("next", 40_000)
    h.arrive = [(2_000.0, second), (2_300.0, _req("kurz", 45)), (2_500.0, _req("kurz 2", 30))]          # in the middle of the second piece
    if talks == 1:
        for _ in range(4):
            h.step()
        assert h.passes[2][0] == ["kurz"], [p[0] for p in h.passes]
        return
    h.read()
    assert [p[0] for p in h.passes] == [["long"]] * 5 and [p[1] for p in h.passes] == [WIDTH] * 4 + [70_000 - 4 * WIDTH]          # each of its rows once
    h.step(), h.step()
    h.long = second
    h.read()
    assert [p[0] for p in h.passes[5:]] == [["kurz"], ["kurz 2"]] + [["next"]] * 3 and h.computed["next"] == 40_000


def test_short_requests_without_end_do_not_keep_a_long_prompt_waiting(monkeypatch):
    """Every pass three more of them come: those that wait when the long prompt's turn has come go before it, once, and no more of them than are looked at."""
    h, n = _places(_Host(monkeypatch), 4), iter(range(1000))
    second, first = _req("next", 40_000), h.long
    h.arrive = [(2_000.0, second)]

    def flood():
        h.arrive += [(h.t, _req(f"k{next(n)}", 45)) for _ in range(3)]

    while h.chunked_req is not None:
        flood()
        h.step()
    assert [p[0] for p in h.passes] == [["long"]] * 5
    before, came_first = 0, h.waiting_queue.index(second)
    while h.chunked_req is not second:
        flood()
        h.long = second if h.waiting_queue[0] is second else first
        h.step()
        before += h.chunked_req is not second
    assert came_first == 6 and before == came_first + sf.scan_max() - 1, (came_first, before)
    for _ in range(2):                                                               # and it is not interrupted either
        flood()
        h.step()
    assert [p[0] for p in h.passes[-3:]] == [["next"]] * 3 and h.chunked_req is None


def test_who_is_short_and_who_goes_first(monkeypatch):
    h = _places(_Host(monkeypatch), 4)

    def order(*new, paused=()):
        h.chunked_req, h.waiting_queue = None, [_req(f"{i}:{u}", u, c) for i, (u, c) in enumerate(new)]
        for i in paused:
            h.waiting_queue[i]._places_paused = True
        sf.short_before_long(h)
        return [r.rid for r in h.waiting_queue]

    assert order((20_000, 0), (6_000, 0), (300, 90_000), (30_000, 0), (6_800, 0)) == ["1:6000", "2:300", "0:20000", "3:30000", "4:6800"]          # (half a pass's rows together)
    assert order((300, 0), (20_000, 0), (45, 0)) == ["0:300", "1:20000", "2:45"]          # (the first one is short: nobody waits for a long one)
    assert order((200, 90_000), (45, 0)) == ["0:200", "1:45"]                             # (a long conversation, few new tokens)
    assert order((20_000, 0), (45, 0), paused=(0,)) == ["0:20000", "1:45"] and order((20_000, 0), (30_000, 0), (45, 0), paused=(1,)) == ["0:20000", "1:30000", "2:45"]          # (one that was paused is the next)
    h.tp_worker = NS(model_runner=NS(model=NS(fixed=NS(talks=1))))
    assert order((20_000, 0), (45, 0)) == ["0:20000", "1:45"]


def test_the_continuation_is_not_counted_for_a_pass_it_sat_out(monkeypatch):
    h = _Host(monkeypatch)
    h.step(), h.step()
    h.waiting_queue.append(_req("kurz", 45))
    h.sent["kurz"] = h.t
    at = len(h.long.prefix_indices)
    h.step()
    assert h.passes[-1][0] == ["kurz"] and h.chunked_req is h.long and h.long.inflight_middle_chunks == 0
    assert (h.long.extend_range.start, h.long.extend_range.end) == (len(h.long.prefix_indices),) * 2 and len(h.long.prefix_indices) == at + WIDTH
    h.step()                                                                         # the scheduler's own question "is there a piece to cache?" says no (``stash`` would raise), then it goes on
    assert h.passes[-1][0] == ["long"] and h.long.extend_range.start == at + WIDTH


@pytest.mark.parametrize("seats", [2, 3, 8])
@pytest.mark.parametrize("own", [True, False])
def test_the_long_prompt_keeps_its_seat_while_it_sits_a_pass_out(monkeypatch, seats, own):
    """Start 11. ``_seat`` raises on a row without pages, as the server's guard does."""
    monkeypatch.setenv("FLLIPER_FORMHP_SHORT_PASS", "1" if own else "0")
    h = _Host(monkeypatch, seats=seats)
    h.stay = 0                                                                       # every answer ends with its pass: all seats but one are free at each
    h.step(), h.step(), h.step()
    h.arrive = [(h.t, _req(f"k{i}", 30)) for i in range(seats)]                      # one more than there are seats beside the long prompt
    sf.state(h).short_fixed_ms = 5.0                                                 # (measured: more than one pick a pass)
    h.step()
    took = [r for r in h.passes[-1][0] if r != "long"]
    assert len(took) == seats - 1 and ("long" in h.passes[-1][0]) is not own and len(h.waiting_queue) == 1
    if not own:
        assert h.passes[-1][1] == WIDTH - 2 * PAGE * (seats - 1)                     # the pass keeps rows (two pages each) for those that get in, not for the one that has no seat
    h.step(), h.step()
    assert not h.waiting_queue and h.long.req_pool_idx == 1                          # the last one got the seat that came free


@pytest.mark.parametrize("own", [True, False])
def test_a_row_without_pages_is_handed_to_nobody_even_when_the_count_is_wrong(monkeypatch, own):
    """The one request more waits in the queue instead of ending the server: the count says eight, three rows have pages (0 = the padding's, 1 = the long prompt's)."""
    monkeypatch.setenv("FLLIPER_FORMHP_SHORT_PASS", "1" if own else "0")
    h = _Host(monkeypatch, seats=8)
    h.stay = 0
    h.step(), h.step(), h.step()
    monkeypatch.setattr(fs, "_RT", _Seats(8, rows=3))
    h.seats = 2                                                                      # (``_seat`` raises on a row behind the second)
    h.arrive = [(h.t, _req(f"k{i}", 30)) for i in range(3)]
    sf.state(h).short_fixed_ms = 5.0
    for left in (2, None):
        h.step()
        assert left is None or len(h.waiting_queue) == left
    end = h.read()
    assert not h.waiting_queue and all(len([r for r in p[0] if r != "long"]) <= 1 for p in h.passes) and end < 60_000.0      # one after the other, nobody is forgotten


def test_the_row_of_an_answer_that_ended_is_free_when_it_was_given_back_and_not_before(monkeypatch):
    h = _Host(monkeypatch, seats=2)
    h.step(), h.step(), h.step()
    monkeypatch.setattr(fs, "_RT", _Seats(2, rows=3))
    gone = _req("fertig", 30)
    h._seat(gone)                                                                    # it runs no more (no member of the running batch), its row is still its own
    h.arrive = [(h.t, _req("kurz", 30))]
    h.step()
    assert [r.rid for r in h.waiting_queue] == ["kurz"] and "kurz" not in h.first
    h._leave(gone)
    h.step(), h.step()
    assert not h.waiting_queue and "kurz" in h.first


def test_seats_of_running_answers_count_in_the_own_pass_too(monkeypatch):
    h = _Host(monkeypatch, seats=3)
    h.step(), h.step(), h.step()
    h.arrive = [(h.t, _req("a", 30))]
    h.step()                                                                         # "a" stays: the long prompt and it hold two of three
    sf.state(h).short_fixed_ms = 5.0
    h.arrive = [(h.t, _req(f"k{i}", 30)) for i in range(3)]
    h.step(), h.step()
    for p in h.passes[4:]:
        assert len([r for r in p[0] if r != "long"]) <= 1


def test_a_stream_of_short_requests_never_holds_the_long_prompt_beyond_its_share(monkeypatch):
    alone = _Host(monkeypatch).read()
    h = _Host(monkeypatch)
    n = [0]
    step = h.step

    def flood():                                                                     # at every pass three more are waiting
        for _ in range(3):
            n[0] += 1
            h.arrive.append((h.t, _req(f"k{n[0]:03d}", 45)))
        return step()

    h.step = flood
    end = h.read()
    own = [p[1] == 0 for p in h.passes]
    assert any(own) and not any(a and b for a, b in zip(own, own[1:]))               # never two in a row
    assert end <= alone * (1.0 + sf.share()) + NARROW_MS + 3 * 64 * NARROW_MS_PER_ROW
    assert sum(p[1] for p in h.passes) == 70_000


def test_one_that_comes_during_a_narrow_pass_rides_in_the_piece_behind_it(monkeypatch):
    h = _Host(monkeypatch)
    h.step(), h.step()
    h.arrive = [(h.t - 1.0, _req("a", 45)), (h.t + 10.0, _req("b", 45))]
    h.step(), h.step(), h.step()
    assert [p[0] for p in h.passes[2:]] == [["a"], ["b", "long"], ["long"]]


@pytest.mark.parametrize("new,own", [(45, True), (1_400, True), (2_000, False), (6_000, False)])
def test_only_a_pass_that_is_narrow_beside_the_piece_it_goes_before(monkeypatch, new, own):
    h = _Host(monkeypatch)
    h.step(), h.step()
    h.arrive = [(h.t, _req("k", new))]
    h.step()
    assert h.passes[-1][0] == (["k"] if own else ["k", "long"])                      # more than an eighth of the piece rides, as before


def test_a_big_one_behind_the_short_one_does_not_slip_into_its_pass(monkeypatch):
    h = _Host(monkeypatch)
    h.step(), h.step()
    h.arrive = [(h.t, _req("k", 45)), (h.t, _req("gross", 8_000))]                   # more than half a pass: never a pick, but it would fit the pass whole
    h.step()
    assert h.passes[-1][0] == ["k"] and [r.rid for r in h.waiting_queue] == ["gross"]


def test_the_last_rows_of_the_long_prompt_take_it_along(monkeypatch):
    h = _Host(monkeypatch, long_new=2 * WIDTH + 300)
    h.step(), h.step()
    h.arrive = [(h.t, _req("k", 45))]
    h.step()
    assert h.passes[-1][0] == ["k", "long"] and h.chunked_req is None                # 300 rows are no wait worth a pass


def test_nobody_got_in_and_the_long_prompt_takes_the_pass_after_all(monkeypatch):
    h = _Host(monkeypatch, refuse=("k",))
    h.step(), h.step()
    h.arrive = [(h.t, _req("k", 45))]
    b = h.step()
    assert h.passes[-1][:2] == (["long"], WIDTH) and b.chunked_req is h.long and b.formhp_short_pass is False
    st = sf.state(h)
    assert st.own_empty == 1 and st.last["long_rows"] == WIDTH and h.waiting_queue[0].rid == "k"
    credit = st.credit_ms
    h.refuse = ()
    h.step()
    assert h.passes[-1][0] == ["k"]                                                  # asked again at the next pass, its credit came back
    assert st.credit_ms > credit


def test_a_room_that_is_being_moved_parks_the_long_prompt_itself(monkeypatch):
    h = _Host(monkeypatch)
    h.step(), h.step()
    h.arrive = [(h.t, _req("k", 45))]
    monkeypatch.setitem(hooks.HAUS_CHAIN, "park", True)
    assert h.step() is None and sf.state(h).own_last is False                        # the adder admits nobody in such a pass: no pass of the picks' own


def test_the_first_tokens_go_out_before_the_next_piece_is_planned():
    b = NS(formhp_short_pass=True)
    assert sf.result_now(b, NS(delay_sample_func=None)) is True
    assert sf.result_now(b, NS(delay_sample_func=lambda: None)) is False             # sampled later: its result is not there yet
    assert sf.result_now(NS(formhp_short_pass=False), NS()) is False and sf.result_now(None, None) is False and sf.result_now(b, None) is False
    src = inspect.getsource(sm.Scheduler.event_loop_overlap)
    assert "last_result_done = _pdflip_skip_first.result_now(batch, batch_result) or _formhp_short_first.result_now(batch, batch_result)" in src


# ------------------------------------------------------------------------------------------------------------------------------------------- in front of the first piece
def _together(monkeypatch, own, shorts=((45,), (30,)), behind=()):
    """A session's first request and the short ones it sends along: all of them in the queue when the first pass is planned."""
    monkeypatch.setenv("FLLIPER_FORMHP_SHORT_PASS", "1" if own else "0")
    monkeypatch.setattr(hooks, "room_seats", lambda sched: 7)
    h = _Host(monkeypatch)
    h._leave(h.long)                                                                 # it has not begun: no seat yet
    h.chunked_req = None
    h.waiting_queue = [h.long] + [_req(f"k{i}", *a) for i, a in enumerate(shorts)] + list(behind)
    h.sent = {r.rid: 0.0 for r in h.waiting_queue}
    return h


def test_the_short_ones_that_come_with_a_long_prompt_go_before_its_first_piece(monkeypatch):
    before = _together(monkeypatch, own=False)
    before.step()
    assert before.passes[0][0] == ["k0", "k1", "long"] and before.first["k0"] > 0.9 * WIDTH * WIDE_MS_PER_ROW
    h = _together(monkeypatch, own=True)
    b = h.step()
    assert h.passes[0][0] == ["k0", "k1"] and h.first["k0"] == pytest.approx(NARROW_MS + 75 * NARROW_MS_PER_ROW)
    assert b.chunked_req is None and b.contains_last_prefill_chunk is True and b.formhp_short_pass is True and h.chunked_req is None
    b = h.step()                                                                     # and the long one begins, whole: no first piece of the rows the others left over
    assert h.passes[1][:2] == (["long"], WIDTH) and b.chunked_req is h.long and h.long.extend_range.start == 0
    assert h.read() == pytest.approx(NARROW_MS + 75 * NARROW_MS_PER_ROW + 70_000 * WIDE_MS_PER_ROW) and sum(p[1] for p in h.passes) == 70_000


def test_a_second_long_prompt_behind_the_first_begins_no_piece_in_the_short_ones_pass(monkeypatch):
    h = _together(monkeypatch, own=True, behind=[_req("long2", 60_000)])
    h._walk = types.MethodType(lambda self, _s, adder, full: [adder.add_one_req(r, truncation_align_size=None) for r in list(self.waiting_queue)] and None, h)     # a walk that passes over a refused head
    b = h.step()
    assert h.passes[0][0] == ["k0", "k1"] and b.chunked_req is None and h.chunked_req is None and [r.rid for r in h.waiting_queue] == ["long", "long2"]


def test_once_per_long_prompt(monkeypatch):
    h = _together(monkeypatch, own=True)
    h.step()
    h.waiting_queue.append(_req("k9", 45))
    h.sent["k9"] = h.t
    h.step()
    assert h.passes[1][0] == ["long"] and "k9" not in h.first                        # the long prompt has waited once; the late one goes behind its first piece
    h.step(), h.step()                                                               # (this process' first long prompt: one piece alone gives its rate, as before)
    assert [p[0] for p in h.passes[2:]] == [["long"], ["k9"]]


# ------------------------------------------------------------------------------------------------------------------------------------------- the seat
class _Rt:
    engaged = True

    def __init__(self, kind="map", after=0.05):
        self.granted, self.stats, self.drained = 2, {}, 0
        self.inflight = NS(kind=kind, seats=4, done_ev=threading.Event())
        if after is not None:
            threading.Timer(after, self.inflight.done_ev.set).start()

    def drain(self, in_run=False):
        self.drained += 1
        if self.inflight is not None and self.inflight.done_ev.is_set():
            self.granted, self.inflight = self.inflight.seats, None


def test_a_seat_that_is_being_mapped_is_waited_for_once_and_not_for_ever(monkeypatch):
    rt = _Rt()
    monkeypatch.setattr(fs, "_RT", rt)
    ms = fs.wait_for_map()
    assert 20.0 < ms < 400.0 and rt.granted == 4 and fs.wait_for_map() == 0.0        # there; nothing more to wait for
    rt = _Rt(after=None)
    monkeypatch.setattr(fs, "_RT", rt)
    monkeypatch.setenv("FLLIPER_FORMHP_SEATS_PASS_WAIT_MS", "30")
    t0 = time.perf_counter()
    assert 25.0 < fs.wait_for_map() < 400.0 and rt.granted == 2 and rt.inflight is not None        # not within the bound: the pass goes without
    assert fs.wait_for_map() == 0.0 and time.perf_counter() - t0 < 1.0               # and the same job is not waited for again


@pytest.mark.parametrize("why", ["unmap", "off", "run", "asking", "no_runtime"])
def test_nothing_is_waited_for_where_no_page_comes_or_a_run_goes(monkeypatch, why):
    rt = _Rt(kind="unmap" if why == "unmap" else "map", after=None)
    monkeypatch.setattr(fs, "_RT", None if why == "no_runtime" else rt)
    if why == "off":
        monkeypatch.setenv("FLLIPER_FORMHP_SEATS_PASS_WAIT_MS", "0")
    monkeypatch.setitem(fs.IN_RUN, 0, True) if isinstance(fs.IN_RUN, dict) else monkeypatch.setattr(fs, "IN_RUN", [why == "run"])
    rt._asking = why == "asking"
    t0 = time.perf_counter()
    assert fs.wait_for_map() == 0.0 and rt.drained == 0 and time.perf_counter() - t0 < 0.2


def _sched(waiting, free, chunked=True):
    s = NS(chunked_req=_req("long", 70_000) if chunked else None, waiting_queue=waiting, running_batch=NS(reqs=[]))
    s.get_num_allocatable_reqs = lambda bs, slot_held=0: free + 1                    # ``free`` seats beside the long prompt's own
    return s


def test_the_pass_waits_only_for_a_short_request_without_a_seat_beside_a_half_read_prompt(monkeypatch):
    asked = []
    monkeypatch.setattr(fs, "wait_for_map", lambda: asked.append(1) or 139.0)
    assert hooks.seat_for_the_short(_sched([_req("k", 45)], 0), WIDTH) == 139.0
    assert hooks.seat_for_the_short(_sched([_req("k", 45)], 1), WIDTH) == 0.0        # it has a seat
    assert hooks.seat_for_the_short(_sched([_req("g", 30_000)], 0), WIDTH) == 0.0    # a long one behind the long one: not in this pass anyway
    assert hooks.seat_for_the_short(_sched([_req("k", 45)], 0, chunked=False), WIDTH) == 0.0        # no prompt is half read: the next iteration is there at once
    assert hooks.seat_for_the_short(_sched([], 0), WIDTH) == 0.0
    assert len(asked) == 1
    monkeypatch.setattr(fs, "wait_for_map", lambda: 1 / 0)
    assert hooks.seat_for_the_short(_sched([_req("k", 45)], 0), WIDTH) == 0.0        # never raises into the pass


def test_the_wait_stands_before_the_pass_is_priced():
    src = inspect.getsource(hooks.chunk_fit_width)
    assert src.index("seat_for_the_short(self, chunked_prefill_size)") < src.index("pass_shape_forecast(self") < src.index("set_pass_requests(pass_staging_forecast(self))")
