"""formhp-admit-backfill-1109 gap tests (audit, Fix-Stand 61758da98).

Three gaps of test_admission_backfill_1109.py, closed here with that file's fixture shape (solo-D doubles, funds-readable scheduler):
(a) the load-back term of the head's runway (admission_starvation.py :469-470, :502-505): the runway is the MAX of the funding part and
    the load-back part -- a candidate resident BETWEEN the two parts is admitted only while the lb term is in the max; drop it and the
    same candidate is held.
(b) the phase-sample trim keeps oldest+newest (:474-475): with a NONLINEAR funds ramp (middle sample deviating) the rate over the whole
    phase differs from the rate over the last two samples; only the whole-phase rate admits the candidate. Mutant M2 (trim to the last
    two samples) stays green on linear ramps -- this fixture is nonlinear on purpose.
(c) ``_bf_cap()`` (:358-365) reads the overtake cap LIVE: ``MAX_SCAN == 8 == the import-fallback``, so ``_bf_cap() == MAX_SCAN`` is green
    without the import; patch MAX_SCAN to values the fallback cannot produce and require the live read.
"""
from __future__ import annotations

import os
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_chunk_fit as CF  # noqa: E402
from flliper.srt import formhp_dstep as DS  # noqa: E402
from flliper.srt import formhp_layerpf as LP  # noqa: E402
from flliper.srt import formhp_pdconc as PDC  # noqa: E402
from flliper.srt.managers import admission_starvation as AS  # noqa: E402
from flliper.srt.mem_cache import lb_evict_budget as lbb  # noqa: E402
from flliper.srt.pdflip import d_admit_refusal as DAR  # noqa: E402
from flliper.srt.pdflip import hol_overtake as HOL  # noqa: E402

POOL = 1048576
HEAD_NEED = 366282          # head ctx 362186 + decode reserve 4096 (the boot episode's numbers)
RUNNING = 736159            # running ctx 732063 + reserve 4096
ROUND_MS = 40.0             # DSTEP's effective decode round, as in the 1109 fixture


class Clock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t

    def adv(self, s):
        self.t += s


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    from flliper.srt import feature_effect as fe

    fe.reset_for_tests()
    lbb.reset_for_tests()
    AS.reset_for_tests()
    for k in (AS.ENV, AS.BF_ENV, AS.AGE_ENV, AS.TINY_ENV, AS.MAX_ENV, AS.COOLDOWN_ENV, AS.X_ENV, AS.LOG_ENV):
        monkeypatch.delenv(k, raising=False)
    yield
    fe.reset_for_tests()
    lbb.reset_for_tests()
    AS.reset_for_tests()


def _r(rid, ctx, uncached=None, max_new=4096):
    req = SimpleNamespace(rid=rid, full_untruncated_fill_ids=list(range(ctx)), output_ids=[],
                          sampling_params=SimpleNamespace(max_new_tokens=max_new))
    if uncached is not None:
        setattr(req, DAR.XGATE_ATTR, (uncached, POOL))     # the X-gate's REFUSED-parts on the Req
    return req


def _sched(avail):
    """solo-D scheduler double with readable pool AND readable KV funds (mutable holder), like the 1109 fixture."""
    s = SimpleNamespace(token_to_kv_pool_allocator=SimpleNamespace(size=POOL, available_size=lambda: avail[0]),
                        tree_cache=SimpleNamespace(evictable_size=lambda: 0), chunked_req=None)
    s.__dict__[DAR.STATE_ATTR] = {"head1": {"t0": 975.0, "k": 3, "gates": {"loadback_no_room": 3},
                                            "last": ("loadback_no_room", "NO_TOKEN"), "nums": {}}}
    s.waiting_queue = [_r("head1", HEAD_NEED - 4096)]
    s.running_batch = SimpleNamespace(reqs=[_r("run", RUNNING - 4096)], is_empty=lambda: False)
    return s


def _engaged(monkeypatch, avail=None):
    clk = Clock()
    monkeypatch.setattr(AS, "_now", clk)
    avail = avail if avail is not None else [60000]
    s = _sched(avail)
    assert AS.pass_begin(s, s.running_batch, s.waiting_queue) == "head1"
    return s, clk, avail


def _next(s):
    """the next admission pass (the scheduler opens every pass with pass_begin; the head stays)."""
    assert AS.pass_begin(s, s.running_batch, s.waiting_queue) == "head1"


def _lines(monkeypatch, tok_s=5000.0):
    """prefill line 5000 tok/s, decode round 40 ms, no other estimate source."""
    monkeypatch.setitem(DS.EFF_ROUND, "ms", ROUND_MS)
    monkeypatch.setattr(CF, "longrest_pass_tok_s", lambda rows: tok_s)
    monkeypatch.setattr(CF, "wide_pass_line", lambda points=None: (0.0, 1000.0 / tok_s))   # the lane reads the lines once per pass (pass_begin): a, b ms/row
    monkeypatch.setattr(CF, "chunk_line", lambda points=None: (0.0, 1000.0 / tok_s))
    monkeypatch.setattr(LP, "learned_model", lambda: None)
    monkeypatch.setattr(PDC, "plain_rounds", lambda: [(6000, 6000.0 / tok_s * 1000.0)])


# ============================================================================================== (a) load-back term of the runway
def test_the_load_back_term_extends_the_runway_and_flips_the_verdict_to_admit(monkeypatch):
    """Gap (a): head_left 53865 rows over the funds rate (75000-60000)/20 = 750 rows/s is 71.8 s; the load-back book (need 115000, free
    20000 -> 35000 in the same 20 s) leaves lb_left 80000 rows over rate_lb 750 rows/s = 106.7 s. The runway is max(parts) = 106.7 s.
    A candidate resident 1.19 + 2500 x 40 ms = 101.2 s sits BETWEEN the parts: with the lb term it is admitted, without it (mutant: parts
    from the funding term alone) 101.2 > 71.8 holds it. The flip direction is the whole point of this test."""
    s, clk, avail = _engaged(monkeypatch)
    _lines(monkeypatch)
    adder = SimpleNamespace(can_run_list=[])
    lbb.note_refused("head1", 115000, 20000)                 # the head's own load-back: 95000 rows still short at the first sample
    assert AS.verdict(s, adder, _r("c0", 128005, uncached=5952, max_new=SHORT_A), s.running_batch) is not None    # one sample: held
    clk.adv(20.0)
    avail[0] = 75000
    lbb.note_refused("head1", 115000, 35000)                 # the eviction advanced 15000 rows: rate_lb 750 rows/s
    _next(s)
    assert AS.verdict(s, adder, _r("c1", 128005, uncached=5952, max_new=2500), s.running_batch) is None           # 71.8 < 101.2 < 106.7 -> admit
    st = AS.state_of(s)
    assert st.bf_rates == (750.0, 750.0, 80000.0)            # funds rate, lb rate, lb rows left -- the lb term is in the sample
    assert AS.STATS["backfill_pass"] == 1 and st.bf_n == 1


SHORT_A = 64              # first-pass holder, as in the 1109 fixture's SHORT_NEW


# ============================================================================================== (b) oldest+newest trim, nonlinear
def test_the_runway_rate_spans_oldest_and_newest_sample_not_the_last_two(monkeypatch):
    """Gap (b), mutant M2: funds NONLINEAR over the phase -- 60000 @t, 200000 @t+10, 75000 @t+20. Whole phase (kept by the trim):
    (75000-60000)/20 = 750 rows/s -> runway 53865/750 = 71.8 s. Last two samples (mutant): funds FALL 200000 -> 75000, running is flat ->
    no rate at all -> no_eta -> held. The candidate (resident 1.19 + 970 x 40 ms = 40.0 s) is held in pass 2 by the two-sample window of
    the YOUNG phase (200000-60000)/10 = 14000 rows/s -> runway 3.8 s, and admitted in pass 3 exactly because the trim keeps oldest+newest."""
    s, clk, avail = _engaged(monkeypatch)
    _lines(monkeypatch)
    adder = SimpleNamespace(can_run_list=[])
    cand = lambda i: _r(f"c{i}", 128005, uncached=5952, max_new=970)     # noqa: E731 -- fresh rids like the 1109 fixture's passes
    assert AS.verdict(s, adder, cand(0), s.running_batch) is not None            # pass 1: one sample -> no_eta held
    clk.adv(10.0)
    avail[0] = 200000
    _next(s)
    assert AS.verdict(s, adder, cand(1), s.running_batch) is not None            # pass 2: young rate 14000 -> runway 3.8 s < 40 s -> too_long held
    assert AS.STATS["backfill_refused_too_long"] >= 1 and AS.STATS["backfill_pass"] == 0
    clk.adv(10.0)
    avail[0] = 75000
    _next(s)
    assert AS.verdict(s, adder, cand(2), s.running_batch) is None                # pass 3: oldest+newest 750 rows/s -> runway 71.8 s > 40 s -> admit
    st = AS.state_of(s)
    assert len(st.bf_eta) == 2 and st.bf_eta[0][2] == 60000 and st.bf_eta[-1][2] == 75000   # oldest AND newest survived the trim
    assert st.bf_rates[0] == 750.0 and AS.STATS["backfill_pass"] == 1


# ============================================================================================== (c) _bf_cap reads the live MAX_SCAN
def test_bf_cap_follows_the_live_max_scan_not_the_import_fallback(monkeypatch):
    """Gap (c): MAX_SCAN == 8 == the fallback constant, so ``_bf_cap() == MAX_SCAN`` cannot tell them apart. Patch MAX_SCAN to values the
    fallback cannot produce: only the live module read answers 3 and 5; an import that fell through to ``return 8`` answers 8."""
    monkeypatch.setattr(HOL, "MAX_SCAN", 3)
    assert AS._bf_cap() == 3
    monkeypatch.setattr(HOL, "MAX_SCAN", 5)
    assert AS._bf_cap() == 5
