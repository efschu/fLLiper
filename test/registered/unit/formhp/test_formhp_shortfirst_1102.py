# SPDX-License-Identifier: Apache-2.0
"""formhp-shortfirst-1102: short queued prompts are admitted between the chunks of a long chunked prompt (CPU, fakes).

The sequence pinned is NF 26a8d41081 boot_..._1102_145213.D.log: one 266k prompt in 16128-row chunks at ~3900 tok/s,
``#running-req: 0``, 12 queued agent turns with a few thousand new tokens on a ~190k cached prefix; FORMHP-PFGAP queue_ms 185-193 s. A short
admission's measured extra in that boot: the pass with one more request ran 5190 ms against ~3900 for the long rows alone (+1.3 s).
"""

from __future__ import annotations

import os
import types

import pytest

from flliper.srt import formhp_short_first as sf
from flliper.srt.utils.common import Range  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=5, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

MS_PER_ROW = 1000.0 / 3900.0      # the long prompt alone
SHORT_FIXED_MS = 1300.0           # load-back / room of one short (pass: 5190 vs ~3900 ms)
DECODE_MS = 40.0                  # one decode round of the running seats per cycle
GRAIN = 256
WIDTH = 16128


class _Req:
    def __init__(self, rid, total, cached):
        self.rid = rid
        self.origin_input_ids = [0] * total
        self.output_ids = []
        self.num_matched_prefix_tokens = cached
        self.state_anchor_depth = None
        self.extend_range = None


class _Adder:
    page_size = 64

    def __init__(self, long_req, remaining):
        self.rem_chunk_tokens = WIDTH
        self.long = long_req
        self.remaining = remaining

    def scheduled_extent_for(self, req):
        return None

    def add_chunked_req(self, req):
        chunk = min(self.rem_chunk_tokens, self.remaining) // GRAIN * GRAIN if self.remaining > self.rem_chunk_tokens else self.remaining
        at = len(req.origin_input_ids) - self.remaining
        req.extend_range = Range(at, at + chunk)
        self.remaining -= chunk
        self.rem_chunk_tokens -= chunk
        return req if self.remaining > 0 else None


class _Sched:
    def __init__(self, long_req, shorts, seats=6):
        self._formhp_solo = True
        self.chunked_req = long_req
        self.waiting_queue = list(shorts)
        self.tree_cache = None
        self.running = []
        self.seats = seats

    def get_num_allocatable_reqs(self, running_bs, slot_held=0):
        return self.seats - running_bs + slot_held      # ``seats`` = beside the long prompt's own (the real count: test_formhp_shortfirst_own_pass_1223)


def _simulate(monkeypatch, *, on=True, n_short=12, short_new=2000, long_left=266_000, short_fixed=SHORT_FIXED_MS):
    monkeypatch.setenv("FLLIPER_FORMHP_SHORT_FIRST", "1" if on else "0")
    monkeypatch.setattr(sf, "_match", lambda sched, req: None)
    monkeypatch.setattr(sf, "side_lane", lambda sched, creq: False)
    clock = {"t": 0.0}
    monkeypatch.setattr(sf, "time", types.SimpleNamespace(perf_counter=lambda: clock["t"] / 1e3))
    long_req = _Req("long-a0d6e531", 270_000, 0)
    shorts = [_Req(f"short-{i:02d}", 190_000 + short_new, 190_000) for i in range(n_short)]
    sched = _Sched(long_req, shorts)
    remaining = long_left
    admitted_at = {}
    long_done_at = None
    while True:
        sched._pdflip_sa_pass = getattr(sched, "_pdflip_sa_pass", 0) + 1
        running = types.SimpleNamespace(reqs=list(sched.running))
        sched.running_batch = running
        sf.reserved_ms(sched, WIDTH, 64)   # the deadline width asks first (formhp_pdconc.pass_deadline_rows): the plan is made once
        adder = _Adder(long_req, remaining)
        tok = sf.before_chunk(sched, adder, running)
        sched.chunked_req = adder.add_chunked_req(long_req)
        sf.after_chunk(sched, adder, tok)
        remaining = adder.remaining
        long_rows = long_req.extend_range.length
        if sched.chunked_req is None:   # the long prompt's last chunk: it is done at the end of this pass; the queue goes on without it
            long_done_at = clock["t"] + long_rows * MS_PER_ROW + (DECODE_MS if sched.running else 0.0)
            for r in sched.waiting_queue:
                admitted_at.setdefault(r.rid, long_done_at)
            break
        # the waiting loop: FCFS, a request that does not fit ends the loop (no second continuation)
        new = []
        for r in list(sched.waiting_queue):
            need = sf._ceil(sf.uncached(r), 64)
            if sched.chunked_req is not None and need > adder.rem_chunk_tokens:
                break
            if len(sched.running) + len(new) >= sched.seats:
                break
            adder.rem_chunk_tokens -= need
            sched.waiting_queue.remove(r)
            new.append(r)
        cycle = long_rows * MS_PER_ROW + sum(short_fixed + sf.uncached(r) * MS_PER_ROW for r in new)
        cycle += DECODE_MS if sched.running else 0.0
        clock["t"] += cycle
        for r in new:
            admitted_at[r.rid] = clock["t"]
        sched.running.extend(new)
        if len(sched.running) > 0 and len(admitted_at) % 3 == 0:
            sched.running = sched.running[1:]   # a turn finishes now and then: the seats turn over
    return admitted_at, long_done_at, sched


def test_the_16_08_sequence_admits_the_short_turns_within_the_long_prompt(monkeypatch):
    """Red before formhp-shortfirst-1102: every short waited until the long prompt ended (the baseline below)."""
    admitted, long_done, sched = _simulate(monkeypatch, on=True)
    alone_ms = 266_000 * MS_PER_ROW
    inside = sorted(t for t in admitted.values() if t < long_done)
    assert len(inside) >= 8, f"only {len(inside)} of 12 got in while the long prompt ran"
    last = inside[-1]
    keep = alone_ms / long_done          # the long prompt's speed share (decode rounds of the admitted seats included)
    assert keep >= 1.0 / 1.5 - 0.03, f"the long prompt kept only {keep:.0%} of its speed (decode_share 0.5 -> >= 67 %)"
    st = sf.state(sched)
    assert st.ms_per_row == pytest.approx(MS_PER_ROW, rel=0.05)
    assert st.short_fixed_ms is not None and st.short_fixed_ms == pytest.approx(SHORT_FIXED_MS, rel=0.3)
    print(f"[16:08 sim] {len(inside)} of 12 shorts admitted while the long prompt ran, at {[round(x / 1e3, 1) for x in inside]} s; long "
          f"prompt {long_done / 1e3:.1f} s vs {alone_ms / 1e3:.1f} s alone = {keep:.0%} of its speed; baseline: all 12 at >= {alone_ms / 1e3:.1f} s")


def test_baseline_without_short_first_the_turns_wait_for_the_whole_long_prompt(monkeypatch):
    admitted, long_done, _ = _simulate(monkeypatch, on=False)
    assert min(admitted.values()) >= long_done and long_done == pytest.approx(266_000 * MS_PER_ROW, rel=0.01)


def test_the_share_is_the_pdconc_decode_share(monkeypatch):
    """Review 51 (1): no number of this module's own -- the long prompt yields to the short prompts what it yields to the decode."""
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC_DECODE_SHARE", "0.18")
    assert sf.share() == pytest.approx(0.18)
    admitted, long_done, _ = _simulate(monkeypatch, on=True)
    keep = 266_000 * MS_PER_ROW / long_done
    assert keep >= 1.0 / 1.18 - 0.03 and sum(1 for t in admitted.values() if t < long_done) >= 4
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC_DECODE_SHARE", "0")
    admitted, long_done, _ = _simulate(monkeypatch, on=True)
    assert not any(t < long_done for t in admitted.values())          # share 0: the long prompt yields nothing


def test_the_credit_has_no_cap_so_an_expensive_short_still_gets_through(monkeypatch):
    """Review 51 (2): a short whose measured fixed cost (a long load-back, an arena drop) is larger than several cycles' credit is admitted once
    enough cycles accrued -- a capped credit would hold it back forever."""
    admitted, long_done, sched = _simulate(monkeypatch, on=True, short_fixed=12_000.0, long_left=500_000)
    inside = sorted(t for t in admitted.values() if t < long_done)
    st = sf.state(sched)
    assert st.short_fixed_ms == pytest.approx(12_000.0, rel=0.1)
    assert len(inside) >= 2, f"the expensive short never got through again ({len(inside)} admitted)"
    gain_per_cycle = 0.5 * WIDTH * MS_PER_ROW
    assert st.short_fixed_ms > 4 * gain_per_cycle                       # bigger than the old cap (4 cycles of credit)


def test_no_pick_before_the_long_rate_is_measured_and_the_chunk_keeps_its_grain(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_SHORT_FIRST", raising=False)
    monkeypatch.setattr(sf, "_match", lambda sched, req: None)
    t = {"t": 0.0}
    monkeypatch.setattr(sf, "time", types.SimpleNamespace(perf_counter=lambda: t["t"]))
    long_req = _Req("L", 270_000, 0)
    sched = _Sched(long_req, [_Req("S", 192_000, 190_000)])
    a1 = _Adder(long_req, 200_000)
    tok = sf.before_chunk(sched, a1, None)
    assert tok["held"] == 0 and a1.rem_chunk_tokens == WIDTH     # the rate first
    a1.add_chunked_req(long_req)
    sf.after_chunk(sched, a1, tok)
    t["t"] += 16128 * MS_PER_ROW / 1e3
    a2 = _Adder(long_req, 200_000 - 16128)
    tok = sf.before_chunk(sched, a2, None)
    assert tok["held"] == sf._ceil(2000, 64) + 64 and a2.rem_chunk_tokens == WIDTH - tok["held"]
    a2.add_chunked_req(long_req)
    assert long_req.extend_range.length % GRAIN == 0                  # the adder's own floor cut the shorter chunk
    sf.after_chunk(sched, a2, tok)
    assert a2.rem_chunk_tokens >= tok["held"] and sched.waiting_queue[0].rid == "S"


def test_a_pick_the_adder_refused_gets_its_credit_back(monkeypatch):
    monkeypatch.setattr(sf, "_match", lambda sched, req: None)
    st = sf.State()
    st.long_rid, st.ms_per_row, st.last_t, st.credit_ms = "L", MS_PER_ROW, 0.0, 0.0
    st.last = {"picks": {"S": {"rows": 2000.0, "pred": 600.0}}, "long_rows": 14000}
    sf._account(st, {"S"}, 4.0)
    assert st.refunded_total == 1 and st.credit_ms >= 600.0


def test_only_the_form_b_solo_host_with_a_continuation_and_short_prompts(monkeypatch):
    long_req = _Req("L", 270_000, 0)
    sched = _Sched(long_req, [_Req("S", 192_000, 190_000)])
    a = _Adder(long_req, 100_000)
    sched._formhp_solo = False
    assert sf.before_chunk(sched, a, None) is None
    sched._formhp_solo, sched.chunked_req = True, None
    assert sf.before_chunk(sched, a, None) is None
    monkeypatch.setenv("FLLIPER_FORMHP_SHORT_FIRST", "0")
    sched.chunked_req = long_req
    assert sf.before_chunk(sched, a, None) is None and a.rem_chunk_tokens == WIDTH


def test_uncached_counts_device_plus_host_hit_and_the_state_anchor():
    r = _Req("x", 200_000, 190_000)
    assert sf.uncached(r) == 10_000
    r.state_anchor_depth = 180_000      # a Mamba prefix is usable only up to its state anchor
    assert sf.uncached(r) == 20_000
    r2 = _Req("y", 1000, 0)
    r2.num_matched_prefix_tokens = 0
    r2.prefix_indices, r2.host_hit_length = [0] * 300, 200
    assert sf.uncached(r2) == 500


def test_the_scheduler_calls_the_hook_around_the_continuation():
    path = os.path.join(os.path.dirname(sf.__file__), "managers", "scheduler.py")
    src = open(path).read()
    i = src.index("_formhp_short_first.before_chunk(self, adder, running_batch)")
    j = src.index("self.chunked_req = adder.add_chunked_req(self.chunked_req)", i)
    k = src.index("_formhp_short_first.after_chunk(self, adder, _short_first)", j)
    assert i < j < k < src.index("for req in self.waiting_queue:", k)


def _plan_sched(monkeypatch, n=3, fixed=1300.0):
    monkeypatch.setattr(sf, "_match", lambda sched, req: None)
    monkeypatch.setattr(sf, "side_lane", lambda sched, creq: False)
    long_req = _Req("L", 270_000, 0)
    sched = _Sched(long_req, [_Req(f"S{i}", 192_000, 190_000) for i in range(n)])
    sched.running_batch = types.SimpleNamespace(reqs=[])
    st = sf.state(sched)
    st.long_rid, st.ms_per_row, st.short_fixed_ms, st.credit_ms, st.last_t = "L", MS_PER_ROW, fixed, 100_000.0, None
    return sched, long_req, st


def test_reserved_ms_hands_the_deadline_the_picks_fixed_cost_and_the_chunk_commits_the_same_plan(monkeypatch):
    """Review 51 (3): a pass with picks runs a + b x rows + sum(fixed); the deadline width gets sum(fixed) before it decides."""
    sched, long_req, st = _plan_sched(monkeypatch)
    sched._pdflip_sa_pass = 7
    r = sf.reserved_ms(sched, WIDTH, 64)
    assert r == pytest.approx(3 * 1300.0) and list(st.plan) == ["S0", "S1", "S2"]
    credit = st.credit_ms
    assert sf.reserved_ms(sched, WIDTH, 64) == pytest.approx(r) and st.credit_ms == credit   # once per pass: no second plan / charge
    a = _Adder(long_req, 200_000)
    tok = sf.before_chunk(sched, a, sched.running_batch)
    assert list(tok["picks"]) == ["S0", "S1", "S2"] and st.credit_ms == credit
    # the deadline narrowed the final width: a pick that no longer fits is dropped and refunded
    sched2, long2, st2 = _plan_sched(monkeypatch)
    sched2._pdflip_sa_pass = 8
    sf.reserved_ms(sched2, WIDTH, 64)
    c0 = st2.credit_ms
    a2 = _Adder(long2, 200_000)
    a2.rem_chunk_tokens = 9000                     # cap 4500 rows: two picks of 2112 rows fit, the third not
    tok2 = sf.before_chunk(sched2, a2, sched2.running_batch)
    assert list(tok2["picks"]) == ["S0", "S1"] and st2.refunded_total == 1 and st2.credit_ms > c0


def test_without_a_pass_key_reserved_ms_does_not_plan(monkeypatch):
    sched, long_req, st = _plan_sched(monkeypatch)
    assert sf.reserved_ms(sched, WIDTH, 64) == 0.0 and st.plan == {}


def test_a_plan_whose_pass_never_reached_the_chunk_is_refunded(monkeypatch):
    sched, long_req, st = _plan_sched(monkeypatch)
    sched._pdflip_sa_pass = 1
    sf.reserved_ms(sched, WIDTH, 64)
    spent = 100_000.0 - st.credit_ms
    assert spent > 0
    sched._pdflip_sa_pass = 2                      # the pass declined before its chunk; the next one plans afresh
    sf.reserved_ms(sched, WIDTH, 64)
    assert st.credit_ms == pytest.approx(100_000.0 - spent)   # refunded, then charged once for the new plan


def test_a_side_lane_continuation_is_never_touched(monkeypatch):
    """Review 51 (4): a continuation on the PDCONC side lane (a side read live / side_takes_chunk) gets no picks, no held rows."""
    import sys

    fake = types.ModuleType("flliper.srt.formhp_pdconc")
    fake.decode_share = lambda: 0.5
    fake.side_read_active = lambda: False
    fake.side_chunk_in_flight = lambda: False
    fake.side_takes_chunk = lambda sched, rest: True
    fake.exact_rest_rows = lambda req: 100_000
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_pdconc", fake)
    monkeypatch.setattr(sf, "_match", lambda sched, req: None)
    long_req = _Req("L", 270_000, 0)
    sched = _Sched(long_req, [_Req("S", 192_000, 190_000)])
    st = sf.state(sched)
    st.long_rid, st.ms_per_row, st.credit_ms = "L", MS_PER_ROW, 100_000.0
    a = _Adder(long_req, 200_000)
    assert sf.before_chunk(sched, a, None) is None and a.rem_chunk_tokens == WIDTH and st.skips == {"side_lane": 1}
    fake.side_takes_chunk = lambda sched, rest: False
    fake.side_read_active = lambda: True
    assert sf.side_lane(sched, long_req) is True
    fake.side_read_active = lambda: False
    assert sf.side_lane(sched, long_req) is False
