# SPDX-License-Identifier: Apache-2.0
"""formhp-prefill-first-1104 (plan v8 §4 P-0):
prefill-first is the CODE default (FLLIPER_FORMHP_PREFILL_FIRST, default ON), and the instrument line
FORMHP-PREFILL-FIRST-PAUSE reports the longest decode pause per prefill episode (no cap, no sync).

(1) Default env: the pdconc line is off everywhere its master switch is read (formhp_pdconc.on / side_booking_mib,
    formhp_pdconc_tsafe.enabled, formhp_lane.enabled / ready, formhp_plan.pdconc_lane_bytes) -- one raw-env predicate.
(2) DANGER DIRECTION (mutant "decode share / deadline active under prefill-first" -> red): with seats decoding, a long read's
    chunks run back to back, decode_turn never holds, deadline_on() is False.
(3) FLLIPER_FORMHP_PREFILL_FIRST=0 gives the Basalt line back (A/B reference); FLLIPER_FORMHP_PDCONC=0 still switches it off.
(4) The instrument: one line per episode with waiting seats, max_pause / dec_inside / first_pf_to_decode, nothing without seats,
    hooked once per pass on the scheduler after FORMHP-PFPAUSE; no CUDA, no sync in the module.
(5) The decode graphs' priority stays its own switch (formhp-prio-entkoppeln-1104 is a separate diff; here only: prefill-first
    does not touch FLLIPER_FORMHP_PDCONC_PRIO).
CPU only."""

from __future__ import annotations

import inspect
import os
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_pdconc as P  # noqa: E402
from flliper.srt import formhp_prefill_first as PF  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import test_formhp_pdconc_1029 as T0  # noqa: E402  (the stand-in scheduler drive + deterministic seats)

_SRT = Path(P.__file__).resolve().parent


@pytest.fixture(autouse=True)
def _production_default(monkeypatch):
    """conftest pins FLLIPER_FORMHP_PREFILL_FIRST=0 (the Basalt A/B reference) for the old suites -- here the production default."""
    monkeypatch.delenv("FLLIPER_FORMHP_PREFILL_FIRST", raising=False)
    monkeypatch.delenv(PF.LINE_ENV, raising=False)
    for k in list(os.environ):
        if k.startswith("FLLIPER_FORMHP_PDCONC"):
            monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_WIDE_ROUND", "0")        # nemochonk-1223: this golden is the exchange region alone
    monkeypatch.setenv("FLLIPER_FORMHP_PENALTY", "0")           # nemochonk-1224: nor the tables of the penalties
    P.reset_for_tests()
    PF.reset_for_tests()
    yield
    P.reset_for_tests()
    PF.reset_for_tests()


# ---------------------------------------------------------------------------------------------------------------------------
# (1) + (3) the switch
# ---------------------------------------------------------------------------------------------------------------------------
def test_default_is_prefill_first_and_the_pdconc_line_is_off_everywhere():
    from flliper.srt import formhp_pdconc_tsafe as TS
    from flliper.srt import formhp_plan as PL
    from flliper.srt.layers.moe import formhp_lane as LN

    assert PF.prefill_first_on() and not PF.pdconc_env_on()
    assert not P.on() and not P.deadline_on() and not P.side_on() and not P.green_on() and not P.routed_on()
    assert P.side_booking_mib() == 0
    assert not TS.enabled()
    assert not LN.enabled() and "FLLIPER_FORMHP_PREFILL_FIRST=1" in LN.ready()[1]
    assert PL.pdconc_lane_bytes() == 0
    assert "FLLIPER_FORMHP_PREFILL_FIRST=1" in PF.pdconc_off_why()


def test_prefill_first_zero_is_the_basalt_reference(monkeypatch):
    from flliper.srt import formhp_plan as PL
    from flliper.srt.layers.moe import formhp_lane as LN

    monkeypatch.setenv("FLLIPER_FORMHP_PREFILL_FIRST", "0")
    assert PF.pdconc_env_on() and P.on() and P.deadline_on() and LN.enabled()
    assert PL.pdconc_lane_bytes() > 0 and P.side_booking_mib() > 0
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC", "0")  # the old kill switch still works
    assert not PF.pdconc_env_on() and not P.on() and PF.pdconc_off_why() == "FLLIPER_FORMHP_PDCONC=0"


def test_explicit_pdconc_on_does_not_beat_prefill_first(monkeypatch):
    """The boot scripts set FLLIPER_FORMHP_PDCONC=0 (harmless); an explicit =1 alone does not bring the Basalt line back -- only
    FLLIPER_FORMHP_PREFILL_FIRST=0 does (named in the ON line)."""
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC", "1")
    assert not P.on()
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC", "0")
    assert not P.on()


def test_predicate_is_raw_env_and_rank_uniform():
    env = {"FLLIPER_FORMHP_PDCONC": "1"}
    assert not PF.pdconc_env_on(env)
    assert PF.pdconc_env_on({"FLLIPER_FORMHP_PREFILL_FIRST": "0"})
    assert not PF.pdconc_env_on({"FLLIPER_FORMHP_PREFILL_FIRST": "0", "FLLIPER_FORMHP_PDCONC": "off"})
    assert PF.prefill_first_on({"FLLIPER_FORMHP_PREFILL_FIRST": " "})  # blank = default ON
    # no runtime state, no torch: the lane geometry is solved from this on every rank
    src = inspect.getsource(PF)
    assert "import torch" not in src and "synchronize" not in src and ".item()" not in src


def test_prefill_first_leaves_the_decode_priority_alone(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC_PRIO", "0")
    assert not P.prio_on()
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC_PRIO", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_PREFILL_FIRST", "0")
    assert P.prio_on()  # =0 + PDCONC default on: priority on in either diff order


# ---------------------------------------------------------------------------------------------------------------------------
# (2) danger direction: no decode turn between chunks under prefill-first
# ---------------------------------------------------------------------------------------------------------------------------
def test_danger_no_decode_share_or_deadline_under_prefill_first(monkeypatch):
    held = []
    real = P.decode_turn

    def spy(sched, rb, lb=None):
        r = real(sched, rb, lb)
        held.append(r)
        return r

    monkeypatch.setattr(P, "decode_turn", spy)
    for total, width in ((3 * 16384, 16384), (16384, 4096)):  # a read beside the rule, and a short one (deadline turn before)
        held.clear()
        P.reset_for_tests()
        kinds, toks, st = T0.drive(total=total, width=width, seats=[T0.Seat(1), T0.Seat(2)])
        n = -(-total // width)
        assert kinds.startswith("P" * n), kinds  # every chunk back to back, the seats wait
        assert held and not any(held)
        assert not P.deadline_on()
    # same outputs as the serialized order (the gate never ran a turn)
    _, toks0, st0 = T0.drive(total=16384, width=4096, seats=[T0.Seat(1), T0.Seat(2)], gate=False)
    assert toks == toks0


def test_reference_basalt_line_still_interleaves(monkeypatch):
    """The mutant check's counterpart: under FLLIPER_FORMHP_PREFILL_FIRST=0 the same drive interleaves decode turns -- so the
    danger test above sees the switch, not a broken stand-in."""
    monkeypatch.setenv("FLLIPER_FORMHP_PREFILL_FIRST", "0")
    kinds, _, _ = T0.drive(total=3 * 16384, width=16384, seats=[T0.Seat(1), T0.Seat(2)])
    assert "PD" in kinds[: kinds.rindex("P") + 1], kinds


# ---------------------------------------------------------------------------------------------------------------------------
# (4) the instrument
# ---------------------------------------------------------------------------------------------------------------------------
class _FM:
    def __init__(self, k):
        self.k = k

    def is_extend(self):
        return self.k == "extend"

    def is_decode(self):
        return self.k == "decode"


class _B:
    def __init__(self, k, rows=0, reqs=()):
        self.forward_mode = _FM(k)
        self.extend_num_tokens = rows
        self.reqs = list(reqs)

    def is_empty(self):
        return not self.reqs


class _S:
    def __init__(self, seats):
        self.running_batch = _B("decode", reqs=[object()] * seats)
        self.chunked_req = None


def _fields(line):
    return dict(kv.split("=", 1) for kv in line.split(" (")[0].split()[1:])


def test_pause_line_prefill_first_episode():
    s = _S(seats=2)
    assert PF.note_iteration(s, _B("decode", reqs=[1, 2]), now=10.000) is None
    assert PF.note_iteration(s, _B("decode", reqs=[1, 2]), now=10.020) is None
    s.chunked_req = object()
    assert PF.note_iteration(s, _B("extend", rows=8192), now=10.040) is None
    assert PF.note_iteration(s, _B("extend", rows=8192), now=11.000) is None
    s.chunked_req = None
    assert PF.note_iteration(s, _B("extend", rows=4000), now=12.000) is None
    line = PF.note_iteration(s, _B("decode", reqs=[1, 2]), now=12.800)
    assert line is not None and line.startswith("FORMHP-PREFILL-FIRST-PAUSE ")
    f = _fields(line)
    assert f["mode"] == "prefill_first" and f["passes"] == "3" and f["rows"] == "20384" and f["seats"] == "2"
    assert f["pauses"] == "1" and f["dec_inside"] == "0"
    assert abs(float(f["max_pause_ms"]) - 2780.0) < 0.2  # last decode 10.020 -> 12.800
    assert abs(float(f["first_pf_to_decode_ms"]) - 2760.0) < 0.2
    assert f["boot_max_pause_ms"] == f["max_pause_ms"]
    assert "never capped" in line


def test_pause_line_counts_decode_turns_inside_the_basalt_episode(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PREFILL_FIRST", "0")
    s = _S(seats=1)
    PF.note_iteration(s, _B("decode", reqs=[1]), now=0.0)
    s.chunked_req = object()
    PF.note_iteration(s, _B("extend", rows=16384), now=0.1)
    PF.note_iteration(s, _B("decode", reqs=[1]), now=1.1)  # a turn between two chunks: 1100 ms pause
    PF.note_iteration(s, _B("decode", reqs=[1]), now=1.2)
    PF.note_iteration(s, _B("extend", rows=16384), now=1.3)
    s.chunked_req = None
    PF.note_iteration(s, _B("extend", rows=100), now=2.0)
    line = PF.note_iteration(s, _B("decode", reqs=[1]), now=3.6)  # 1.2 -> 3.6 = 2400 ms
    f = _fields(line)
    assert f["mode"] == "pdconc" and f["pauses"] == "2" and f["dec_inside"] == "2" and f["passes"] == "3"
    assert abs(float(f["max_pause_ms"]) - 2400.0) < 0.2


def test_no_line_without_waiting_seats_and_abandoned_gap():
    s = _S(seats=0)
    PF.note_iteration(s, None, now=0.0)
    PF.note_iteration(s, _B("extend", rows=100), now=1.0)
    s.running_batch = _B("decode", reqs=[1])  # the fresh request decodes now: no seat waited
    assert PF.note_iteration(s, _B("decode", reqs=[1]), now=2.0) is None
    # seats wait, then all of them leave during the episode: the gap is abandoned, not measured into the next decode
    PF.note_iteration(s, _B("extend", rows=100), now=3.0)
    s.running_batch = _B("decode", reqs=[])
    assert PF.note_iteration(s, None, now=4.0) is None
    assert PF._E["abandoned"] == 1 and not PF._E["open"]
    s.running_batch = _B("decode", reqs=[1])
    assert PF.note_iteration(s, _B("decode", reqs=[1]), now=60.0) is None


def test_line_switch_and_on_line(monkeypatch, caplog):
    caplog.set_level("INFO", logger=PF.logger.name)
    s = _S(seats=1)
    PF.note_iteration(s, _B("decode", reqs=[1]), now=0.0)
    msgs = [r.getMessage() for r in caplog.records]
    assert sum(m.startswith("FORMHP-PREFILL-FIRST on=1 pdconc_line=off") for m in msgs) == 1
    assert "why=FLLIPER_FORMHP_PREFILL_FIRST=1" in msgs[0] and "never capped" in msgs[0]
    monkeypatch.setenv(PF.LINE_ENV, "0")
    PF.reset_for_tests()  # formhp-pfcppenv-1105: the line switch is read once per process
    PF.note_iteration(s, _B("extend", rows=10), now=1.0)
    assert PF.note_iteration(s, _B("decode", reqs=[1]), now=2.0) is None


def test_scheduler_hooks_the_instrument_once_per_pass_after_pfpause():
    src = (_SRT / "managers" / "scheduler.py").read_text()
    a = src.index("_formhp_pfpause.emit(self, batch, _pf_ms)")
    b = src.index("_formhp_prefill_first.note_iteration(self, batch)")
    assert 0 < b - a < 200 and src.count("_formhp_prefill_first.note_iteration(") == 1
    assert "from flliper.srt import formhp_prefill_first as _formhp_prefill_first" in src


def test_the_rule_is_in_the_code():
    for mod in (PF, P):
        doc = inspect.getsource(mod)
        assert "the prefill goes" in doc and "the running decodes stand" in doc


# ---------------------------------------------------------------------------------------------------------------------------
# (6) plan golden under the PRODUCTION default (review prio-p0-1104 d): the exchange region without lane D, as a whole
# ---------------------------------------------------------------------------------------------------------------------------
LANE_D_BYTES = 4096 + 16 + 2 * (16 + 64 * 2560 * 4)  # PDCONC_LANE_ALIGN + host side (2 seats x 64 rows x hidden 2560 fp32) = 1 314 864
SIDE_MIB = 384 + (56 + 32) + 1  # flashinfer workspace + SIDE_CUBLAS_HOST_MIB + SIDE_EAGER_INPUT_MIB = 473


def _posts(fp):
    p = fp.FormHPPosts.measured_formb(mtp_gib=2.51)
    return round(p.dispatch_buffer_gib * (1 << 30)), p.host_runtime_gib * 1024.0, fp.host_runtime_items_gib(p)


def test_plan_golden_production_exchange_region_has_no_lane_d(monkeypatch):
    from flliper.srt import formhp_plan as fp

    monkeypatch.delenv("FLLIPER_FLASHINFER_WORKSPACE_SIZE", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_PDCONC_LANE", raising=False)
    assert fp.EXCHANGE_REGION_PEER_BYTES == fp.EXCHANGE_REGION_HOST_BYTES == 83_906_784
    assert fp.pdconc_lane_bytes() == 0 and fp.pdconc_side_mib() == 0
    disp, host_mib, items = _posts(fp)
    # the peer dispatch post = the BAR1 exchange region + the swap peer post, nothing else
    assert disp == 83_906_784 + fp.swap_peer_post_bytes()
    # the host runtime post = the formb16 census + the host inbox + the swap landing zone (no thread-B booking, no lane span)
    assert abs(host_mib - (fp.HOST_RUNTIME_NONCACHE_MIB + fp.draft_vocab_mib() + (83_906_784 + fp.swap_host_zone_bytes()) / (1 << 20))) < 1e-6
    assert items["exchange lane D (formhp-pdconc1b-lane-1029)"] == 0.0
    # the A/B reference books exactly lane D on both sides and thread B on the host -- and nothing else changes
    monkeypatch.setenv("FLLIPER_FORMHP_PREFILL_FIRST", "0")
    assert fp.pdconc_lane_bytes() == LANE_D_BYTES and fp.pdconc_side_mib() == SIDE_MIB
    disp_ab, host_ab, items_ab = _posts(fp)
    assert disp_ab - disp == LANE_D_BYTES
    assert abs((host_ab - host_mib) - (SIDE_MIB + LANE_D_BYTES / (1 << 20))) < 1e-6
    assert abs(items_ab["exchange lane D (formhp-pdconc1b-lane-1029)"] * (1 << 30) - LANE_D_BYTES) < 1e-3


def test_side_off_names_prefill_first_not_pdconc(monkeypatch):
    """Review prio-p0-1104 FIX: SideDriver.eligible and side_try_launch named "FLLIPER_FORMHP_PDCONC=0" in every boot under the new
    default -- the reason is prefill-first."""
    from types import SimpleNamespace

    kind, why = P.SideDriver.eligible(SimpleNamespace(disabled_why="", sched=SimpleNamespace()), object())
    assert kind == "off" and why.startswith("FLLIPER_FORMHP_PREFILL_FIRST=1") and "PDCONC=0" not in why
    P._off_said.clear()
    sched = SimpleNamespace()
    assert P.side_try_launch(sched, object()) is False
    assert [k for k in P._off_said if k.startswith("FLLIPER_FORMHP_PREFILL_FIRST=1")] and "FLLIPER_FORMHP_PDCONC=0" not in P._off_said
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC", "0")  # the old kill switch is still named as such
    assert P.SideDriver.eligible(SimpleNamespace(disabled_why="", sched=SimpleNamespace()), object())[1] == "FLLIPER_FORMHP_PDCONC=0"
    P._off_said.clear()


def test_pfpause_names_no_deadline_under_prefill_first(monkeypatch):
    """Review prio-p0-1104 mutant B12: FORMHP-PFPAUSE printed the module constant deadline_ms=1000 while the pdconc line was off
    (230br / 230bs) -- under the production default no deadline is in force: 0."""
    from flliper.srt import formhp_pfpause as PFP

    ctx = PFP._deadline_ctx()
    assert ctx.startswith("deadline_ms=0 "), ctx
    monkeypatch.setenv("FLLIPER_FORMHP_PREFILL_FIRST", "0")  # the Basalt reference: the deadline is in force again
    assert PFP._deadline_ctx().startswith("deadline_ms=1000 ")
