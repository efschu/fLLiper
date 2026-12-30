# SPDX-License-Identifier: Apache-2.0
"""qwen-uebertrag-1223 (q3): every reason why a prefill pass of Qwen3.8-Flash-Next does NOT run as overlapping ranges is counted, so that a new one shows.

Two times a new ForwardBatch field turned the overlap off for every wide pass and nobody saw it for weeks (``mamba_track_mask_cpu`` 11.11.-22.12., ``pdflip_turn_tracks``):
1327 passes of 4097 rows or more in Qwen's log of 7.-18.12., none overlapped.

  1. The serving extends of Qwen -- built by the REAL ``ForwardBatch.init_new``, with the DFlash worker's capture, the prefix tree's own track, turn anchors, one to seven
     requests, 65 to 16 384 rows -- go through the REAL decision (``Qwen4ExpModel._formhp_wavefront_layers``: runtime rule, cut, PLE cut, the GDN backend's metadata).
     The table of reasons is pinned: of 4096 rows or more nothing but ``multi_first_short`` (every request of the pass too short for a cut) runs sequentially.
  2. Every reason the source can give stands in :data:`REASONS` with the word who can meet it. A reason that is new fails here until someone says so.
  3. The round line carries the totals: ``passes=<overlapped>/<sequential> wide=... by=<reason:count>`` -- the last line of a run is the run's answer.
"""

from __future__ import annotations

import ast
import inspect
import os
import sys
import textwrap
import types
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_qwen_turn_cut_1223 as TC  # noqa: E402
import test_v100_wavefront_fields_1222 as WF  # noqa: E402
from flliper.srt import formhp_pf_overlap as pfo  # noqa: E402
from flliper.srt import formhp_worker_forward as fw  # noqa: E402
from flliper.srt.model_executor.forward_context import ForwardContext, forward_context  # noqa: E402
from flliper.srt.models import qwen4_exp as q  # noqa: E402
from flliper.srt.pdflip.turn_anchor import TurnTracks  # noqa: E402
from flliper.srt.speculative.spec_info import SpeculativeAlgorithm  # noqa: E402
from test_formhp_qwen_turn_cut_1223 import _env  # noqa: E402,F401 -- the fixture: grid 64, both PLE kinds

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=60, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

SUB, DEPTH, ALL_MIN = 2048, 4, 1728          # Qwen's boot of 18.12.: FORMHP-XCHG-RING sub_rows / depth, FORMHP-COLDSTREAM stream_all_min


def _runtime():
    """The host runtime as far as the decision reads it, with its real methods."""
    rt = types.SimpleNamespace(graph=None, cpu_tier=types.SimpleNamespace(max_rows=72), cold_stream=types.SimpleNamespace(stream_all_min=ALL_MIN), prefill_nosync=True,
                               observe=None, peer_cold=None,
                               exchange=types.SimpleNamespace(geometry=types.SimpleNamespace(prefill_sub_chunk_rows=SUB, buffer_depth=DEPTH)))
    for name in ("split_refusal", "range_cuts", "a_rows"):
        setattr(rt, name, types.MethodType(getattr(fw.FormhpHostRuntime, name), rt))
    return rt


def _model(seen):
    def loop(hs, residual, pos, fb, ple, aux, dflash, ple_prefetch=True):
        seen.append((int(hs.shape[0]), fb.extend_prefix_lens_cpu[0]))
        return hs, None

    layer = types.SimpleNamespace(is_nextn=False, _is_layer_to_capture=False)
    return types.SimpleNamespace(layers=[layer] * 4, start_layer=0, end_layer=4, _qwen4_layer_loop=loop,
                                 pp_group=types.SimpleNamespace(is_first_rank=True, is_last_rank=True))


def _serving_batch(monkeypatch, spans, turns, track=None):
    """Qwen's EXTEND: the operating batch of test_v100_wavefront_fields_1222 with the DFlash worker's marks and the turn descriptor ``prepare_for_extend`` hangs on."""
    fb = WF._operating_batch(monkeypatch, spans=tuple(spans), track=track)
    fb.spec_algorithm = SpeculativeAlgorithm.DFLASH
    if turns:
        t = TurnTracks(len(spans), need=("ple_conv", "ple_ngram"))
        for k, (r, x) in enumerate(turns):
            t.add(r, torch.tensor([30 + k]), x, *spans[r])
        fb.pdflip_turn_tracks = t
    return fb


def _decide(monkeypatch, spans, turns, track=None):
    """-> None = the pass ran as ranges, else the named reason."""
    fb = _serving_batch(monkeypatch, spans, turns, track)
    pool = TC.Pool([(0, 0)] * 12)
    parent = TC._backend(pool)
    pfo.set_backend_factory(lambda: TC._backend(pool))
    before = Counter(pfo.fallback_counts())
    seen = []
    T = int(fb.input_ids.shape[0])
    with forward_context(ForwardContext(attn_backend=parent)):
        parent.init_forward_metadata(fb)
        ple = q._prepare_ple_batch(fb.input_ids, fb, ngram_size=TC.NGRAM, ngram_eos_token_id=0)
        hs = torch.arange(T, dtype=torch.float32).unsqueeze(1)
        out = q.Qwen4ExpModel._formhp_wavefront_layers(_model(seen), hs, fb.positions, fb, ple, ())
    new = Counter(pfo.fallback_counts()) - before
    if out is not None:
        assert not new and torch.equal(out[0], hs) and len(seen) >= 2 and sum(n for n, _p in seen) == T
        return None
    if not new and T <= 72:
        return "decode_window"                                                               # a round of the decode's width: not counted, it is no prefill to overlap
    assert sum(new.values()) == 1, new
    return next(iter(new))


@pytest.fixture
def host(monkeypatch):
    monkeypatch.setattr(fw, "_HOST_RT", _runtime())
    monkeypatch.setattr(q, "get_req_to_token_pool", lambda: TC.Pool([(0, 0)] * 12))
    pfo.reset_range_policy(probe_every=0)
    yield
    pfo.set_backend_factory(None)
    pfo.reset_range_policy()


WIDTHS = (65, 200, 700, 1500, 1800, 2048, 3000, 4095, 4096, 4097, 5000, 6011, 8192, 10807, 14289, 16384)


def _turn_sets(p, n):
    """No anchor, one near the front, one in the middle, one at the last boundary inside, all three."""
    inside = [p + 64 * k for k in (1, n // 128, (n - 1) // 64) if 0 < 64 * k < n]
    return [[]] + [[(0, t)] for t in sorted(set(inside))] + ([[(0, t) for t in sorted(set(inside))]] if len(set(inside)) > 1 else [])


@pytest.mark.parametrize("least,wide", [("-1", 3072), ("2048", 4096)])
def test_one_request_every_wide_pass_overlaps(monkeypatch, host, least, wide):
    """v100-1224: half a sub-chunk is enough for the second range, so the line is at 3 072 rows; the Qwen starts with a whole one (formhp_model_switches): 4 096."""
    monkeypatch.setenv("FLLIPER_FORMHP_PF_OVERLAP_MIN_RANGE_ROWS", least)
    got = Counter()
    n = 0
    for T in WIDTHS:
        for p in (0, 64, 2048 + 64, 81920):
            for turns in _turn_sets(p, T):
                for track in ((True,), (False,)):
                    if turns and not track[0]:
                        continue                                                             # the scheduler plans a second track only beside the row's own (note_step)
                    why = _decide(monkeypatch, [(p, T)], turns, track)
                    got[(why, T >= wide)] += 1
                    n += 1
    # the whole table: a reason nobody counted here changes it
    small = {k[0]: v for k, v in got.items() if not k[1]}
    assert {k: v for k, v in got.items() if k[1]} == {(None, True): sum(v for k, v in got.items() if k[1])}, got
    assert set(small) == {"decode_window", "routed_window", "one_sub_chunk", "small_range"}, small
    assert sum(got.values()) == n >= 300


@pytest.mark.parametrize("short_a", ["1", "0"])
def test_several_requests_only_a_pass_of_short_ones_runs_sequentially(monkeypatch, host, short_a):
    """The cut that is never longer in front than behind (FLLIPER_FORMHP_PF_OVERLAP_SHORT_A) lands on 2 048, inside the first of three requests of 2 400 rows; at 4 096 it lay outside every one of them."""
    monkeypatch.setenv("FLLIPER_FORMHP_PF_OVERLAP_SHORT_A", short_a)
    cases = [
        ([(2048, 4992), (0, 3200)], [(0, 2048 + 640), (1, 1280)]),                            # the rest of one prompt and the head of the next
        ([(0, 131), (0, 25), (4096, 16128)], [(0, 64), (2, 4096 + 9984)]),                    # 771b674a:131, b005a462:25, 8d303263:16128
        ([(64, 4200), (0, 700), (128, 700), (0, 64), (0, 300), (0, 2048)], [(0, 64 + 4096), (5, 1984)]),
        ([(0, 2400), (0, 2400), (0, 2400)], [(1, 1280)]),                                     # A of the two-range rule (4096) lies outside every request; 2048 does not leave 2048
        ([(0, 900)] * 7, [(3, 640)]),
    ]
    got = []
    for spans, turns in cases:
        for t in ([], turns):
            got.append(_decide(monkeypatch, spans, t))
    assert got == [None] * 6 + ([None] * 2 if short_a == "1" else ["multi_first_short"] * 2) + ["multi_first_short"] * 2, got


def test_before_the_turn_kinds_every_wide_pass_with_an_anchor_ran_sequentially(monkeypatch, host):
    """The state of 9d6d001905 for Qwen (MUTANT): the backend does not say that it can, or the model does not name its side states."""
    assert _decide(monkeypatch, [(0, 8192)], [(0, 4096)]) is None
    pfo._TURN_CUT.pop("kinds")
    assert _decide(monkeypatch, [(0, 8192)], [(0, 4096)]) == "field:pdflip_turn_tracks"
    pfo.note_turn_cut_kinds("ple_conv", "ple_ngram")
    pfo._TURN_CUT["backend"] = False
    assert _decide(monkeypatch, [(0, 8192)], [(0, 4096)]) == "field:pdflip_turn_tracks"


# ---- 2. every reason the source can give ---------------------------------------------------------------------------------------------------------------------------
#: reason -> who meets it. "width": the pass is too narrow for a cut; "mix": a pass of several short requests; "boot": a switch, a phase or a failed part of the boot;
#: "no serving extend": batches Qwen's text service never builds; "defect": a cut that broke its own rule (named, the pass runs whole, exact)
REASONS = {
    "decode_window": "width", "routed_window": "width", "one_sub_chunk": "width", "small_range": "width", "split_rows": "width",
    "multi_first_short": "mix",
    "switched_off": "boot", "graph_dry_scope": "boot", "no_cold_stream": "boot", "prefill_nosync_off": "boot", "observe_reads_ids": "boot", "capture": "boot",
    "expert_distribution_recorder": "boot", "aux_capture": "boot", "no_backend_factory": "boot", "child_metadata": "boot", "pf2b_stage": "boot",
    "pipeline_parallel": "no serving extend", "mamba_virtual_slots": "no serving extend", "logprob": "no serving extend", "mode": "no serving extend",
    "field:pdflip_turn_tracks": "boot",          # FLLIPER_FORMHP_PF_OVERLAP_TURN=0 / a kind of state the model did not name
    "batch_size": "boot",                        # FLLIPER_FORMHP_PF_OVERLAP_MULTI=0
    "track_parent": "defect", "track_aligned_mid": "defect", "track_grid": "defect", "track_chunk_size": "defect", "cpu_lens": "defect", "extend_len": "defect",
    "token_fields": "defect", "multi_cpu_lens": "defect", "multi_extend_len": "defect", "multi_split_rows": "defect", "multi_rotate_k": "defect", "meta:rotate": "defect",
    "ple_layout": "defect", "ple_layout_multi": "defect", "ple_layout_rotate": "defect", "ple_ngram_context": "defect",
}


def _reasons_in(fn, names=("reason",)):
    """The string constants ``fn`` can give as a reason: returned, raised in a ForwardBatchSplitRefused, handed to ``fallback`` or assigned to ``names``."""
    out = set()

    def consts(e):
        if isinstance(e, ast.Constant) and isinstance(e.value, str):
            return {e.value}
        if isinstance(e, ast.IfExp):
            return consts(e.body) | consts(e.orelse)
        if isinstance(e, ast.Tuple) and e.elts:                                              # (nothing, reason)
            return consts(e.elts[-1])
        return set()

    for n in ast.walk(ast.parse(textwrap.dedent(inspect.getsource(fn)))):
        if isinstance(n, ast.Return) and n.value is not None:
            out |= consts(n.value)
        elif isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names for t in n.targets):
            out |= consts(n.value)
        elif isinstance(n, ast.Call):
            f = n.func
            name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
            if name in ("ForwardBatchSplitRefused", "fallback") and n.args:
                out |= consts(n.args[0])
    return out


def _all_reasons():
    fns = [fw.FormhpHostRuntime.split_refusal, q.Qwen4ExpModel._formhp_wavefront_layers, q._split_ple_batch_for_wavefront, q._split_ple_batch_multi, q._rotate_ple_batch,
           pfo.turn_refusal, pfo.batch_refusal, pfo.multi_refusal, pfo.build_children, pfo.build_children_multi, pfo.rotate_requests, pfo.multi_choose, pfo.track_plan,
           pfo.child_backends]
    return set().union(*(_reasons_in(f) for f in fns))


def test_every_reason_of_the_source_is_known():
    got = _all_reasons()
    assert got - set(REASONS) == set(), f"new reasons for a sequential pass: {sorted(got - set(REASONS))} -- who can meet them? Say so in REASONS and count them above"
    assert set(REASONS) - got == set(), f"reasons that no longer exist: {sorted(set(REASONS) - got)}"


def test_mutant_a_new_reason_fails_the_scan():
    def refusal(fb):
        if fb.batch_size > 3:
            return "a_new_reason"
        raise pfo.ForwardBatchSplitRefused("another_new_reason", "x")

    assert _reasons_in(refusal) == {"a_new_reason", "another_new_reason"}


# ---- 3. the totals on the round line ------------------------------------------------------------------------------------------------------------------------------
def test_the_round_line_carries_the_runs_totals():
    lines = []
    c = pfo.OverlapClock(0, emit=lines.append)
    for mode, T, why in (("wavefront", 14289, "-"), ("sequential", 200, "below_min_rows"), ("sequential", 3000, "small_range"), ("sequential", 700, "routed_window"),
                         ("sequential", 650, "routed_window"), ("wavefront", 6011, "-"), ("sequential", 8192, "field:something")):
        c.begin(1, T, mode=mode, m=2048 if mode == "wavefront" else 0)
        c.reason = why
        c.end(48)
    assert " passes=2/5 wide=2/1 by=routed_window:2,below_min_rows:1,small_range:1,field:something:1 (" in lines[-1]
    assert " passes=1/0 wide=1/0 by=- (" in lines[0]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
