# SPDX-License-Identifier: Apache-2.0
"""formhp-dense-1026 step 4: FORMHP-DENSECLOCK -- the GRAPHCLOCK ``dense`` term split into sub-blocks from captured events. CPU only
(``perf_counter`` stand-in for the CUDA events; the mechanism is the GRAPHCLOCK mark's).

Pinned:
  * marks are no-ops unless armed (the verify capture's ``start`` .. ``end``); disarm closes it; an unknown label is a programming error;
  * the default selection prices the first two layers >= 2 of EACH block kind (so a GDN and an attention layer are always there), an explicit
    csv / ``all`` / ``off`` work;
  * the segments telescope: a segment is named by the mark that ends it, the per-layer total is their sum, ``dense`` = total - moe;
  * a sample read after a later replay re-recorded the events is counted stale, a backwards chain is invalid -- never priced;
  * driven by FormhpGraphClock exactly like its own marks (``start`` / ``end`` arm / disarm, the sample is read with the GRAPHCLOCK sample,
    the line is written next to the GRAPHCLOCK line); the existing GRAPHCLOCK line is unchanged;
  * the call sites of the decoder layer / host MoE entry / window fire the labels in the layer's order.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import types

import pytest
import torch

from flliper.srt import formhp_denseclock as dc
from flliper.srt import formhp_graphclock as gc
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

# us per segment of a hand-made layer, by kind
GDN = {"hc_attn": 10, "block": 40, "hc_mlp": 12, "route": 6, "shared": 9, "prep": 5, "moe": 30, "hc_comb": 3}
ATTN = {"hc_attn": 10, "block": 60, "hc_mlp": 12, "route": 6, "shared": 9, "prep": 5, "moe": 30, "hc_comb": 3}


@pytest.fixture
def clock_t(monkeypatch):
    t = [100.0]
    monkeypatch.setattr(dc.time, "perf_counter", lambda: t[0])
    yield t
    dc._ARMED = None


def run_layers(t, kinds, spans=None):
    """One capture: layer i of kind kinds[i]; each mark advances the clock by the hand-made segment."""
    for i, kind in enumerate(kinds):
        sp = (spans or {}).get(kind) or (GDN if kind == "gdn" else ATTN)
        dc.dense_mark("in", i, kind)
        for seg in dc.SEGMENTS:
            t[0] += sp[seg] * 1e-6
            dc.dense_mark(seg)
    t[0] += 1.0  # whatever runs between the layers is nobody's segment


KINDS = ["gdn", "gdn", "gdn", "attn", "gdn", "gdn", "gdn", "attn"]  # layer 3 and 7 attention


def test_marks_are_noops_unless_armed_and_disarm_closes(clock_t):
    c = dc.DenseClock(cuda=False)
    run_layers(clock_t, KINDS)
    assert c._chain == [] and c._events == {}
    c.arm()
    dc.dense_mark("in", 2, "gdn")
    dc.dense_mark("hc_attn")
    c.disarm()
    n = len(c._chain)
    dc.dense_mark("block")
    assert len(c._chain) == n == 2
    with pytest.raises(ValueError):
        c.arm()
        dc.dense_mark("nonsense")


def test_default_selection_prices_the_first_two_layers_from_two_of_every_kind(clock_t):
    c = dc.DenseClock(cuda=False)
    c.arm()
    run_layers(clock_t, KINDS)
    c.disarm()
    # layers 0, 1 skipped (first window / PLE); kind gdn: 2 and 4; kind attn: 3 and 7; 5, 6 are over the per-kind cap
    assert c.sampled_layers == (2, 3, 4, 7)
    assert {l: k for l, k in c._kind.items()} == {2: "gdn", 3: "attn", 4: "gdn", 7: "attn"}


@pytest.mark.parametrize("spec,layers", [("2,5", (2, 5)), ("all", tuple(range(8))), ("off", ())])
def test_explicit_selection(clock_t, spec, layers):
    c = dc.DenseClock(cuda=False, spec=spec)
    c.arm()
    run_layers(clock_t, KINDS)
    c.disarm()
    assert c.sampled_layers == layers
    assert c.enabled == (spec != "off")


def test_segments_telescope_and_dense_is_total_minus_moe(clock_t):
    lines = []
    c = dc.DenseClock(cuda=False, emit=lines.append)
    c.arm()
    run_layers(clock_t, KINDS)
    c.disarm()
    assert c.read_sample(True)
    line = c.flush()
    assert lines == [line]
    kv = gc.parse_clock_line(line, "FORMHP-DENSECLOCK")
    assert kv["samples"] == "1" and kv["layers"] == "2,3,4,7" and kv["kinds"] == "gdn,attn"
    want_gdn = {k: float(v) for k, v in GDN.items()}
    for seg, us in want_gdn.items():
        assert kv[f"gdn_{seg}_us"] == f"{us:.1f}/{us:.1f}", (seg, kv[f"gdn_{seg}_us"])
    assert kv["attn_block_us"] == "60.0/60.0"
    total_gdn = sum(GDN.values())
    assert kv["gdn_total_us"] == f"{total_gdn:.1f}/{total_gdn:.1f}"
    assert kv["gdn_dense_us"] == f"{total_gdn - GDN['moe']:.1f}/{total_gdn - GDN['moe']:.1f}"
    assert kv["attn_total_us"] == f"{sum(ATTN.values()):.1f}/{sum(ATTN.values()):.1f}"
    # nothing left to say after the flush
    assert c.flush() is None


def test_a_slow_layer_shows_in_the_max_not_the_median(clock_t):
    c = dc.DenseClock(cuda=False)
    for slow in (False, False, True):
        c.arm()
        spans = {"gdn": dict(GDN, block=400)} if slow else None
        run_layers(clock_t, KINDS, spans)
        c.disarm()
        assert c.read_sample(True)
    kv = gc.parse_clock_line(c.flush(), "FORMHP-DENSECLOCK")
    # 3 samples x 2 gdn layers: median block = 40, max = 400
    assert kv["samples"] == "3" and kv["gdn_block_us"] == "40.0/400.0"


def test_stale_and_backwards_samples_are_not_priced(clock_t):
    c = dc.DenseClock(cuda=False)
    c.arm()
    run_layers(clock_t, KINDS)
    c.disarm()
    assert not c.read_sample(False)                  # a later replay re-recorded the events
    c._events[(2, "block")] = c._events[(2, "hc_attn")] - 1.0   # a mark of another replay: runs backwards
    assert not c.read_sample(True)
    kv = gc.parse_clock_line(c.flush(), "FORMHP-DENSECLOCK")
    assert kv["samples"] == "0" and kv["stale"] == "1" and kv["invalid"] == "1" and kv["gdn_block_us"] == "-"


def test_no_chain_no_noise():
    c = dc.DenseClock(cuda=False)
    assert not c.read_sample(True) and not c.read_sample(False)
    assert c.flush() is None


def test_graphclock_arms_reads_and_writes_the_line_next_to_its_own(clock_t):
    glines, dlines = [], []
    clk = gc.FormhpGraphClock(2, "cpu", every=1, per_line=2, emit=glines.append)
    assert clk.dense is not None
    clk.dense.emit = dlines.append
    # the verify capture: start .. layers .. end (the clock's own marks arm / disarm the dense one)
    clk.mark("start")
    run_layers(clock_t, KINDS)
    clk.mark("end")
    assert dc._ARMED is None
    X, D = _table_like(2)
    clk.xchg_trace.copy_(X)
    clk.door_trace.copy_(D)
    for _ in range(2):
        clk.before_replay()
        clk.after_replay()
    assert len(glines) == 1 and len(dlines) == 1
    kv = gc.parse_clock_line(dlines[0], "FORMHP-DENSECLOCK")
    assert kv["samples"] == "2" and kv["gdn_block_us"] == "40.0/40.0" and kv["attn_block_us"] == "60.0/60.0"
    # the GRAPHCLOCK line keeps its shape (no dense-block keys in it: the new line is separate)
    g = gc.parse_clock_line(glines[0])
    assert "gdn_block_us" not in g and g["samples"] == "2"


def test_graphclock_sample_after_a_later_replay_is_stale_for_the_dense_events(clock_t):
    dlines = []
    clk = gc.FormhpGraphClock(2, "cpu", every=1, per_line=1, emit=lambda s: None)
    clk.dense.emit = dlines.append
    clk.mark("start")
    run_layers(clock_t, KINDS)
    clk.mark("end")
    X, D = _table_like(2)
    clk.xchg_trace.copy_(X)
    clk.door_trace.copy_(D)
    clk.before_replay()
    clk.after_replay()          # cpu: read inside after_replay of the same replay: valid, one line
    assert len(dlines) == 1 and gc.parse_clock_line(dlines[0], "FORMHP-DENSECLOCK")["samples"] == "1"
    # a second sample whose events a LATER replay re-recorded before the poll: counted stale, not priced
    now = dc.time.perf_counter()
    clk._pending = (now, now, None)
    clk._pending_replays = clk._replays - 1
    clk.poll()
    kv = gc.parse_clock_line(dlines[1], "FORMHP-DENSECLOCK")
    assert kv["stale"] == "1" and kv["samples"] == "0"


def _table_like(layers):
    import test_formhp_graphclock_1026 as g

    return g._table(layers)


def test_env_off_means_no_dense_clock(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_DENSECLOCK", "off")
    clk = gc.FormhpGraphClock(2, "cpu", every=1)
    assert clk.dense is None


def test_the_decoder_layer_call_sites_fire_in_the_layers_order(clock_t, monkeypatch):
    """The real mixin methods on a stub layer: in, hc_attn | block, hc_mlp | hc_comb (route / shared / prep / moe are fired by the host
    MoE entry and the window, covered by their own suites' unchanged outputs and the kinds below)."""
    from flliper.srt.models import qwen4_exp as q

    seen = []
    real = q.dense_mark
    monkeypatch.setattr(q, "dense_mark", lambda label, layer=None, kind=None: (seen.append((label, layer, kind)), real(label, layer, kind)))

    class HC:
        def mix(self, x):
            return x, x

        def read(self, x, pending=None, moe=None):
            return self.mix(x)

        def combine(self, x, r):
            return x

    stub = types.SimpleNamespace(
        hc_count=4, hidden_size=8, ple=None, layer_id=5, DENSE_KIND="gdn", attn_hyper_connection=HC(), mlp_hyper_connection=HC())
    fb = types.SimpleNamespace(forward_mode=types.SimpleNamespace(is_idle=lambda: False))
    monkeypatch.setattr(q, "form_a_dense_is_unsharded", lambda: True)
    hs = torch.zeros(2, 32)
    h, r = q.Qwen4ExpLayerExtensionMixin._prepare_qwen4_exp_attn(stub, hs, None, fb, ple_batch=None)
    h, r = q.Qwen4ExpLayerExtensionMixin._prepare_qwen4_exp_mlp(stub, hs, r, fb)
    q.Qwen4ExpLayerExtensionMixin._postprocess_qwen4_exp_layer(stub, hs, r, fb)
    assert seen == [("in", 5, "gdn"), ("hc_attn", None, None), ("block", None, None), ("~combine", None, None), ("hc_mlp", None, None),
                    ("hc_comb", None, None)]
    assert q.Qwen4ExpLinearDecoderLayer.DENSE_KIND == "gdn" and q.Qwen4ExpAttentionDecoderLayer.DENSE_KIND == "attn"


# ------------------------------------------------------------------------------------------------ formhp-densefine-1026: FINE marks
def _fine_layer(t, layer, kind, fine_spans):
    """One layer whose segments carry fine marks: fine_spans = {segment: [(name, us), ...]}; the rest of each segment = 1 us."""
    dc.dense_mark("in", layer, kind)
    for seg in dc.SEGMENTS:
        for name, us in fine_spans.get(seg, []):
            t[0] += us * 1e-6
            dc.dense_mark("~" + name)
        t[0] += 1e-6
        dc.dense_mark(seg)


def test_fine_marks_split_a_segment_without_changing_it(clock_t):
    lines = []
    c = dc.DenseClock(cuda=False, emit=lines.append, spec="2")
    c.arm()
    fine = {"hc_attn": [("norm", 3), ("down", 5)], "block": [("in_proj", 30), ("split", 2), ("core", 10), ("gnorm", 2)],
            "hc_mlp": [("combine", 4), ("norm", 3), ("down", 5)]}
    _fine_layer(clock_t, 2, "gdn", fine)
    c.disarm()
    assert c.read_sample(True)
    line = c.flush()
    assert len(lines) == 2 and lines[0] == line and lines[1].startswith("FORMHP-DENSECLOCK-FINE rank=0 samples=1 ")
    kv = gc.parse_clock_line(line, "FORMHP-DENSECLOCK")
    assert kv["gdn_hc_attn_us"] == "9.0/9.0" and kv["gdn_block_us"] == "45.0/45.0" and kv["gdn_hc_mlp_us"] == "13.0/13.0"
    assert kv["gdn_route_us"] == "1.0/1.0"
    assert kv["gdn_total_us"] == "72.0/72.0"   # 9 + 45 + 13 + 5 x 1: the coarse line is the sum of the pieces
    fk = gc.parse_clock_line(lines[1], "FORMHP-DENSECLOCK-FINE")
    assert fk["gdn_hc_attn.norm_us"] == "3.0/3.0" and fk["gdn_hc_attn.down_us"] == "5.0/5.0" and fk["gdn_hc_attn.end_us"] == "1.0/1.0"
    assert fk["gdn_block.in_proj_us"] == "30.0/30.0" and fk["gdn_block.end_us"] == "1.0/1.0"
    # the recurring fine label (norm / down in both mixes) is one event per occurrence, priced in its own segment
    assert fk["gdn_hc_mlp.combine_us"] == "4.0/4.0" and fk["gdn_hc_mlp.norm_us"] == "3.0/3.0" and fk["gdn_hc_mlp.down_us"] == "5.0/5.0"
    assert "gdn_route.end_us" not in fk          # a segment without fine marks has no fine keys


def test_fine_off_and_unarmed_fine_marks_are_noops(clock_t):
    lines = []
    c = dc.DenseClock(cuda=False, emit=lines.append, spec="2", fine=False)
    dc.dense_mark("~norm")                                    # not armed: nothing
    c.arm()
    _fine_layer(clock_t, 2, "gdn", {"block": [("in_proj", 30)]})
    dc.dense_mark("~orphan")                                  # after the layer.s last coarse mark: no closing segment, never priced
    c.disarm()
    assert c.read_sample(True)
    c.flush()
    assert len(lines) == 1                                    # fine off: the coarse line only
    kv = gc.parse_clock_line(lines[0], "FORMHP-DENSECLOCK")
    assert kv["gdn_block_us"] == "31.0/31.0"                  # unchanged: the piece is still inside its segment


def test_fine_marks_in_an_unsampled_layer_are_ignored(clock_t):
    c = dc.DenseClock(cuda=False, spec="3")
    c.arm()
    _fine_layer(clock_t, 2, "gdn", {"block": [("in_proj", 30)]})   # layer 2 not sampled
    c.disarm()
    assert not any(k[1].startswith("~") for k in c._events)


def test_env_fine_switch(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_DENSECLOCK_FINE", "0")
    assert dc.denseclock_from_env(cuda=False).fine is False
    monkeypatch.delenv("FLLIPER_FORMHP_DENSECLOCK_FINE")
    assert dc.denseclock_from_env(cuda=False).fine is True
