"""(plan 4: "V100-Weiche (F2) hat drei Fehler"): F2 / F1 decide by what D really does.

(a) The boot before's live curve is the next boot's start value: formhp_pdv100_adopt keeps the live cells (per depth bin: ms per row, passes,
    stand, tree) in the evidence directory; a new process prices a cold 59k by them at once -- where the curve file of 21.12. said 9.03 s for
    a prompt that takes 4.2 -- and names their tree and stand. This boot's own passes replace a bin, a bin it never reached keeps its stand;
    another model's file, a broken one and a boot without an evidence directory start from the curve file as before.
(b) A short request's wait is ONE pass: db629b87f7 sent 55 new tokens to the V100 for "t_d_wait=6.90" beside a 58k prompt
    19 tokens for "9.03". D takes a short one into the next pass (formhp_short_first), so F2 waits for that pass only, by the picks' own rule
    -- pinned against the picks themselves: the pass passes_until_ride names is the pass before_chunk takes the request into, also in the
    first long prompt of a process (its rate starts from D's measured price). A request too long to ride waits for the whole queue as before.
(c) The switch at W8A16's price (~5.4 s a cold 59k): two decoding seats -> D, eight -> P.
Mutants: no store -> the file's price again, the 59k goes to P; no ride -> the 55 tokens go to P as on the device; no start rate -> the first
long prompt's next pass takes nobody.
"""

from __future__ import annotations

import json
import os
import sys
import time
import types
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_formhp_pdv100_adopt_1221 import _fx, _sched, group  # noqa: E402,F401  (the fixture)

from flliper.srt import formhp_pdv100_adopt as AD  # noqa: E402
from flliper.srt import formhp_short_first as SF  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402
from flliper.srt.utils.common import Range  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

FILE_RATE = 58870 / 9.03                                    # the curve file's 59k: 9.03 s
W8A8, W8A16 = 0.0707, 0.0917                                # ms per row: a cold 59k in 4.16 s / 5.40 s
WIDTH = 7359


def _boot(monkeypatch, evidence=None, said=None, model="NemoChonk", tree="aaaa111"):
    """A new process: no live pass, no stored cell read yet; ``evidence`` = its evidence directory (None = none)."""
    monkeypatch.setattr(AD, "_DLIVE", {"passes": None, "key": None, "built": None})
    monkeypatch.setattr(AD, "_DSTORE", {"tried": False, "path": "", "model": "", "tree": "", "cells": {}, "width": 0, "saved_key": None,
                                        "saved_t": 0.0, "writer": None})
    monkeypatch.setattr(AD, "D_LIVE_ON", True)
    monkeypatch.setattr(AD, "D_PRICE", lambda n, d: n / FILE_RATE)
    monkeypatch.setattr(AD, "F2_GATE", True)
    monkeypatch.setattr(AD, "_PPRICE", {"mtime": None, "grid": None})
    monkeypatch.setattr(AD, "_F2_SAID", {})
    monkeypatch.setattr(AD, "_REDIVERT_T", {})
    monkeypatch.setattr(AD, "tree_id", lambda *a, **k: tree)
    monkeypatch.delenv(AD.ENV_D_STORE, raising=False)
    if evidence is None:
        monkeypatch.delenv("FLLIPER_PDFLIP_EVIDENCE_DIR", raising=False)
        from flliper.srt import formhp_tier_cost as TC

        monkeypatch.setattr(TC, "EVIDENCE_MOUNT", "/nonexistent-evidence")
    else:
        monkeypatch.setenv("FLLIPER_PDFLIP_EVIDENCE_DIR", str(evidence))
    if said is not None:
        monkeypatch.setattr(AD, "_say", lambda t: said.append(t))
    return SimpleNamespace(server_args=SimpleNamespace(served_model_name=model, model_path="/m", chunked_prefill_size=8192))


def _cold(rate, n=58872, t0=None, width=WIDTH, d0=0):
    t, d = (time.time() - 60.0 if t0 is None else t0), d0
    while d < d0 + n:
        r = min(width, d0 + n - d)
        AD.note_d_pass(r, r * rate, d, now=t)
        d, t = d + r, t + r * rate / 1000.0


def _left_by_the_boot_before(monkeypatch, tmp_path, rate=W8A8, model="NemoChonk", tree="aaaa111"):
    s = _boot(monkeypatch, tmp_path, model=model, tree=tree)
    assert AD.d_store_load(s) == 0                                           # nothing there yet
    _cold(rate), _cold(rate)
    assert AD.d_store_tick(time.time(), wait=True)
    return os.path.join(str(tmp_path), AD.D_STORE_NAME)


class _Running:
    def __init__(self, n):
        self.reqs = [object()] * n

    def is_empty(self):
        return not self.reqs


def _s(fx, n_dec, sa, chunked=None, queue=()):
    s = _sched(fx)
    s.server_args = sa.server_args
    s.running_batch = _Running(n_dec)
    s.chunked_req = chunked
    s.waiting_queue = list(queue)
    s._formhp_solo = True
    return s


def _r(rid, n, prefix=0, **kw):
    return SimpleNamespace(rid=rid, origin_input_ids=list(range(n)), output_ids=[], prefix_indices=list(range(prefix)), multimodal_inputs=None,
                           return_logprob=False, extra_key=None, num_matched_prefix_tokens=prefix, **kw)


def _price_p(root, seconds):
    with open(os.path.join(root, AD.P_PRICE_NAME), "w") as f:
        json.dump({"grid": seconds if isinstance(seconds, list) else [[64, seconds], [65536, seconds]]}, f)


P_GRID = [[64, 1.34], [2048, 1.4], [8192, 5.57], [65536, 25.91]]            # db629b87f7's price (+ 0.6 fixed)


# -- (a) the boot before's curve ----------------------------------------------------------------------------------------------------------
def test_the_next_boot_starts_from_the_boot_befores_live_curve(group, monkeypatch, tmp_path):
    path = _left_by_the_boot_before(monkeypatch, tmp_path)
    body = json.load(open(path))
    assert body["model"] == "NemoChonk" and body["tree"] == "aaaa111" and body["width"] == WIDTH and body["utc"].endswith("Z")
    assert [c[0] for c in body["cells"]] == [0, 4096, 16384] and all(c[4] == "aaaa111" and abs(c[1] - W8A8) < 1e-6 for c in body["cells"])
    said = []
    sa = _boot(monkeypatch, tmp_path, said, tree="bbbb222")                  # the next boot: another tree, no pass yet
    m, fx = _fx(True)
    s = _s(fx, 2, sa)
    AD.poll(s)                                                               # the scheduler's first round reads it
    assert any("D live curve of the boot before" in x and "tree aaaa111" in x for x in said), said
    fn, src = AD._d_price_now(58870, 0)
    assert abs(fn(58870, 0) - 4.16) < 0.03, fn(58870, 0)
    assert src.startswith("D's live curve of the boot before as the start value: 3 depth bin(s) [0:70.7us/row (tree aaaa111, "), src
    _price_p(group, 25.91)
    assert AD._f2_to_p(s, _r("cold", 58872), group, 58870, 0) is False       # 4.16 x 3 = 12.5 s < 26.5 s: D, before any pass of this boot
    assert "the boot before" in said[-1] and said[-1].endswith("-> D"), said[-1]


def test_mutant_without_the_store_the_file_sends_the_first_59k_to_p(group, monkeypatch, tmp_path):
    _left_by_the_boot_before(monkeypatch, tmp_path)
    said = []
    sa = _boot(monkeypatch, tmp_path, said)
    monkeypatch.setenv(AD.ENV_D_STORE, "0")                                  # the state before: every boot starts from the file of 21.12.
    m, fx = _fx(True)
    s = _s(fx, 2, sa)
    AD.poll(s)
    _price_p(group, 25.91)
    assert AD._f2_to_p(s, _r("cold", 58872), group, 58870, 0) is True        # 9.03 x 3 = 27.1 s > 26.5 s: the decision again
    assert "t_d=9.03" in said[-1] and "D's curve file (start value; no live pass yet)" in said[-1], said[-1]


def test_this_boots_passes_replace_a_bin_and_a_deep_bin_keeps_its_stand(monkeypatch, tmp_path):
    sa = _boot(monkeypatch, tmp_path, tree="aaaa111")
    AD.d_store_load(sa)
    _cold(W8A8), _cold(W8A8)
    _cold(0.120, n=30000, d0=70000)                                          # the boot before also went to 100k
    assert AD.d_store_tick(time.time(), wait=True)
    sa = _boot(monkeypatch, tmp_path, tree="bbbb222")
    assert AD.d_store_load(sa) == 4
    for _ in range(8):
        _cold(W8A16)                                                         # this boot computes W8A16
    fn, src, deepest = AD.d_live_price()
    assert 5.39 < fn(58872, 0) < 5.60 and deepest == 65536                   # its own passes; from ~37k on towards the deep bin (at ~85k)
    assert abs(fn(29436, 0) - 29436 * W8A16 / 1000.0) < 0.01                 # what it measured itself is not moved by the boot before
    assert src.startswith("D live: 64 passes of this boot in 3 depth bin(s) [0:91.7us/row, 4096:91.7us/row, 16384:91.7us/row], width 7359"), src
    assert "the boot before for [65536:120.0us/row (tree aaaa111, " in src, src
    assert AD.d_store_tick(time.time() + 11.0, wait=True)
    cells = {c[0]: c for c in json.load(open(os.path.join(str(tmp_path), AD.D_STORE_NAME)))["cells"]}
    assert {b: c[4] for b, c in cells.items()} == {0: "bbbb222", 4096: "bbbb222", 16384: "bbbb222", 65536: "aaaa111"}
    assert abs(cells[65536][1] - 0.120) < 1e-6 and abs(cells[0][1] - W8A16) < 1e-6


def test_the_boots_first_slow_pass_does_not_replace_the_start_value(monkeypatch, tmp_path):
    """29e490000e: the first pass after READY took 5 s (681 us a row with the second one), the cold 59k was priced 8.21 s."""
    _left_by_the_boot_before(monkeypatch, tmp_path, rate=W8A16)
    sa = _boot(monkeypatch, tmp_path, tree="bbbb222")
    AD.d_store_load(sa)
    AD.note_d_pass(WIDTH, 5000.0, 0, now=time.time() - 5.0)                  # the cold pass, then normal ones
    AD.note_d_pass(WIDTH, WIDTH * W8A16, 0, now=time.time() - 4.0)
    fn, src, _deepest = AD.d_live_price()
    assert 5.3 < fn(58870, 0) < 5.5 and src.startswith("D live: 2 passes of this boot in 1 depth bin(s) [0:91.7us/row]"), (fn(58870, 0), src)
    # MUTANT: the rule before (the plain median of this boot's two passes)
    monkeypatch.setattr(AD, "D_PRIOR_N", 0)
    monkeypatch.setitem(AD._DLIVE, "key", None)
    monkeypatch.setattr(__import__("statistics"), "median_low", __import__("statistics").median)
    assert AD.d_live_price()[0](58870, 0) > 7.0


def test_ten_passes_of_this_boot_outvote_the_start_value(monkeypatch, tmp_path):
    _left_by_the_boot_before(monkeypatch, tmp_path, rate=W8A8)
    sa = _boot(monkeypatch, tmp_path, tree="bbbb222")
    AD.d_store_load(sa)
    for i in range(5):
        AD.note_d_pass(WIDTH, WIDTH * W8A16, 0, now=time.time() - 9.0 + i)
    assert abs(AD.d_live_price()[0](WIDTH, 0) * 1000.0 / WIDTH - W8A8) < 1e-6          # five against five: still the lower one
    for i in range(6):
        AD.note_d_pass(WIDTH, WIDTH * W8A16, 0, now=time.time() - 3.0 + i / 10.0)
    assert abs(AD.d_live_price()[0](WIDTH, 0) * 1000.0 / WIDTH - W8A16) < 1e-6         # a slower tree is believed after its own passes


def test_the_store_is_written_when_a_pass_came_and_not_every_round(monkeypatch, tmp_path):
    sa = _boot(monkeypatch, tmp_path)
    AD.d_store_load(sa)
    _cold(W8A8)
    t = time.time()
    assert AD.d_store_tick(t, wait=True)
    assert not AD.d_store_tick(t + 1.0, wait=True) and not AD.d_store_tick(t + 60.0, wait=True)     # nothing new
    _cold(W8A8)
    assert not AD.d_store_tick(t + 5.0, wait=True)                           # new passes, but < D_STORE_EVERY_S
    assert AD.d_store_tick(t + 60.0, wait=True)


@pytest.mark.parametrize("case", ["other-model", "broken", "no-evidence-dir"])
def test_no_usable_store_is_named_and_the_file_starts_the_price(monkeypatch, tmp_path, case):
    path = _left_by_the_boot_before(monkeypatch, tmp_path)
    if case == "broken":
        with open(path, "w") as f:
            f.write("{")
    said = []
    sa = _boot(monkeypatch, None if case == "no-evidence-dir" else tmp_path, said, model="Qwen" if case == "other-model" else "NemoChonk")
    assert AD.d_store_load(sa) == 0
    assert {"other-model": "not taken", "broken": "not readable", "no-evidence-dir": "none (no evidence directory"}[case] in said[-1], said
    fn, src = AD._d_price_now(58870, 0)
    assert abs(fn(58870, 0) - 9.03) < 1e-6 and src == "D's curve file (start value; no live pass yet)"
    if case == "no-evidence-dir":
        _cold(W8A8), _cold(W8A8)
        assert not AD.d_store_tick(time.time(), wait=True)                   # a temp dir is no memory of the boot before


def test_the_tree_is_read_from_the_mount_the_package_runs_from(tmp_path):
    mi = tmp_path / "mountinfo"
    mi.write_text("22 1 0:20 / / rw - overlay overlay rw\n"
                  "813 22 0:55 /work/serve-tree/6d3b533ea3/python /fl ro,relatime - zfs tank/x rw\n"
                  "814 22 0:55 /work /w rw,relatime - zfs tank/x rw\n")
    assert AD.tree_id("/fl/flliper/srt/formhp_pdv100_adopt.py", str(mi)) == "6d3b533ea3"
    assert AD.tree_id("/x/serve-tree/abcdef0123/python/flliper/a.py", str(tmp_path / "none")) == "abcdef0123"
    assert AD.tree_id("/usr/lib/python3/flliper/a.py", str(mi)) == "?"


# -- (b) the wait of a short request ------------------------------------------------------------------------------------------------------
def _long(n=58872, done=7359, chunk=7359):
    return _r("long", n, done, extend_range=Range(done - chunk, done))


def test_the_06_10_56_decision_55_tokens_beside_a_58k_prompt_stay_on_d(group, monkeypatch, tmp_path):
    said = []
    sa = _boot(monkeypatch, tmp_path, said)
    _cold(W8A8), _cold(W8A8)
    _price_p(group, P_GRID)
    m, fx = _fx(True)
    s = _s(fx, 2, sa, chunked=_long(done=0))
    SF.state(s).ms_per_row = W8A8
    assert AD._f2_to_p(s, _r("prefix-P", 3193, 3136), group, 55, 3136) is False
    ln = said[-1]
    assert "t_p=1.94 s" in ln and "t_d_wait=0.52 [rides D's next pass, 7359 rows, beside the 58872 tokens ahead (4.16 s)]" in ln, ln
    assert ln.endswith("-> D"), ln


def test_without_a_free_seat_the_short_one_still_stays_and_the_line_says_so(group, monkeypatch, tmp_path):
    said = []
    sa = _boot(monkeypatch, tmp_path, said)
    _cold(W8A16), _cold(W8A16)
    _price_p(group, P_GRID)
    m, fx = _fx(True)
    s = _s(fx, 7, sa, chunked=_long(done=0))                                 # seven decode, the long prompt has the eighth seat
    s.get_num_allocatable_reqs = lambda running: 0
    SF.state(s).ms_per_row = W8A16
    assert AD._f2_to_p(s, _r("late", 200), group, 200, 0) is False           # P's result would wait for a seat too, D's cost is a pass + 8 x 18 ms
    assert "no free seat now -- the result of P would wait for one too]" in said[-1] and said[-1].endswith("-> D"), said[-1]


def test_mutant_no_ride_sends_the_55_tokens_to_the_v100(group, monkeypatch, tmp_path):
    said = []
    sa = _boot(monkeypatch, tmp_path, said)
    _cold(W8A8), _cold(W8A8)
    _price_p(group, P_GRID)
    m, fx = _fx(True)
    s = _s(fx, 2, sa, chunked=_long(done=0))
    monkeypatch.setattr(SF, "passes_until_ride", lambda *a, **k: None)
    assert AD._f2_to_p(s, _r("prefix-P", 3193, 3136), group, 55, 3136) is True
    assert "t_d_wait=4.16 +" in said[-1] and said[-1].endswith("-> P"), said[-1]


def test_a_request_too_long_to_ride_waits_for_everything_ahead(group, monkeypatch, tmp_path):
    said = []
    sa = _boot(monkeypatch, tmp_path, said)
    _cold(W8A8), _cold(W8A8)
    _price_p(group, [[64, 1.0], [65536, 1.0]])
    m, fx = _fx(True)
    s = _s(fx, 0, sa, chunked=_long(done=7359))
    SF.state(s).ms_per_row = W8A8
    w, rule = AD.d_wait(s, _r("mid", 5000), 5000, AD._d_price_now(5000, 0)[0])      # > half a pass: one continuation at a time
    assert abs(w - (58872 - 7359) * W8A8 / 1000.0) < 0.02 and rule == ""
    w, rule = AD.d_wait(s, _r("short", 2000), 2000, AD._d_price_now(2000, 0)[0])
    assert abs(w - 0.520) < 0.01 and "next pass" in rule
    assert AD.d_wait(_s(fx, 2, sa), _r("alone", 5000), 5000, lambda n, d: 1.0) == (0.0, "")      # nothing ahead


def _pass_of_the_pick(s, sf_req, width=WIDTH, limit=12):
    """The admission's own passes: before_chunk / after_chunk until ``sf_req`` is picked. -> the pass number from now (1 = the next)."""
    clock = {"t": 100.0}
    real, SF.time = SF.time, types.SimpleNamespace(perf_counter=lambda: clock["t"])
    try:
        for k in range(1, limit + 1):
            s._pdflip_sa_pass = getattr(s, "_pdflip_sa_pass", 0) + 1
            ad = SimpleNamespace(rem_chunk_tokens=width, page_size=1, scheduled_extent_for=lambda r: None)
            tok = SF.before_chunk(s, ad, s.running_batch)
            s.chunked_req.extend_range = Range(0, ad.rem_chunk_tokens)
            SF.after_chunk(s, ad, tok)
            picks = list(tok["picks"])
            ms = s.chunked_req.extend_range.length * W8A8 + sum(tok["picks"][p]["rows"] * W8A8 for p in picks)
            s.waiting_queue = [r for r in s.waiting_queue if r.rid not in picks]
            clock["t"] += ms / 1000.0
            if sf_req.rid in picks:
                return k
    finally:
        SF.time = real
    return None


_RNG = __import__("random").Random(1222)
QUEUES = [((), 55), ((), 3600), ((1500,), 1500), ((3000,), 2000), ((3000, 3000), 2500), ((20000, 400), 700)] + \
    [(tuple(_RNG.choice((200, 900, 1800, 3000, 3600, 9000)) for _ in range(_RNG.randint(1, 7))), _RNG.choice((60, 700, 2000, 3500))) for _ in range(14)]


@pytest.mark.parametrize("queue, u", QUEUES)
def test_the_pass_f2_promises_is_the_pass_the_admission_takes(monkeypatch, tmp_path, queue, u):
    sa = _boot(monkeypatch, tmp_path)
    _cold(W8A8), _cold(W8A8)
    monkeypatch.setattr(SF, "_match", lambda sched, req: None)
    m, fx = _fx(True)
    s = _s(fx, 0, sa, chunked=_r("long", 400000, 7359, extend_range=Range(0, 7359)), queue=[_r(f"q{i}", n) for i, n in enumerate(queue)])
    s.get_num_allocatable_reqs = lambda bs: 8
    st = SF.state(s)
    st.ms_per_row, st.short_fixed_ms = W8A8, 0.0
    req = _r("me", u)
    n = SF.passes_until_ride(s, req, u, WIDTH)
    s.waiting_queue.append(req)
    assert n is not None and _pass_of_the_pick(s, req) == n, (queue, u, n)


def test_the_first_long_prompt_of_a_process_takes_a_short_one_into_its_next_pass(monkeypatch, tmp_path):
    _left_by_the_boot_before(monkeypatch, tmp_path)
    sa = _boot(monkeypatch, tmp_path)
    AD.d_store_load(sa)                                                      # D's price: the boot before's
    monkeypatch.setattr(SF, "_match", lambda sched, req: None)
    m, fx = _fx(True)
    req = _r("short", 400)
    s = _s(fx, 0, sa, chunked=_long(), queue=[req])
    s.get_num_allocatable_reqs = lambda bs: 8
    assert SF.state(s).ms_per_row is None and SF.passes_until_ride(s, req, 400, WIDTH) == 1
    assert _pass_of_the_pick(s, req) == 1
    assert SF.state(s).start_ms_per_row == pytest.approx(W8A8, rel=1e-3)


def test_mutant_without_a_start_rate_the_next_pass_takes_nobody(monkeypatch, tmp_path):
    sa = _boot(monkeypatch, tmp_path)                                        # no store, no pass: no measured price at all
    AD.d_store_load(sa)
    monkeypatch.setattr(SF, "_match", lambda sched, req: None)
    m, fx = _fx(True)
    req = _r("short", 400)
    s = _s(fx, 0, sa, chunked=_long(), queue=[req])
    s.get_num_allocatable_reqs = lambda bs: 8
    assert SF.passes_until_ride(s, req, 400, WIDTH) == 2                     # and F2 says so
    assert _pass_of_the_pick(s, req) == 2


# -- (c) the switch at W8A16's price --------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("n_dec, to_p", [(0, False), (2, False), (3, False), (4, True), (8, True)])
def test_a_cold_59k_two_seats_on_d_eight_on_p(group, monkeypatch, tmp_path, n_dec, to_p):
    sa = _boot(monkeypatch, tmp_path)
    _cold(W8A16), _cold(W8A16)                                               # 5.40 s
    _price_p(group, P_GRID)                                                  # 23.6 s + 0.6: P pays from (1 + n) x 5.4 s on
    m, fx = _fx(True)
    assert AD._f2_to_p(_s(fx, n_dec, sa), _r("cold", 58872), group, 58870, 0) is to_p


def test_a_queued_prompt_is_not_priced_again_in_every_round(group, monkeypatch, tmp_path):
    sa = _boot(monkeypatch, tmp_path)
    m, fx = _fx(True)
    q = [_r("a", 3000), _r("b", 3000)]
    s = _s(fx, 8, sa, queue=q)
    asked = []
    monkeypatch.setattr(AD, "maybe_divert", lambda sched, req: asked.append(req.rid) and False)
    for _ in range(50):
        assert AD.redivert_waiting(s) == 0
    assert asked == ["a", "b"]                                               # 50 decode rounds, one look a prompt
    monkeypatch.setattr(AD, "_REDIVERT_T", {k: v - 1.0 for k, v in AD._REDIVERT_T.items()})
    AD.redivert_waiting(s)
    assert asked == ["a", "b", "a", "b"]
