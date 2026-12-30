# SPDX-License-Identifier: Apache-2.0
"""FORMHP-TAILCLOCK (qwen-ruecknahme-1223): the parts of a decode round between two check passes, from stamps of the card's own clock inside the recorded stretch.

The stamp kernel is a fake clock writing the same table, the RUN's trace ring is filled by the test as the engine's copies fill it; the reader is the graph clock's own ``run_sample``. The marks'
place in the worker's stretch is read from the worker's source (the stretch itself needs a card)."""
from __future__ import annotations

import inspect
import os
import re
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_p0_stamp_1107 as P0  # noqa: E402
from flliper.srt import formhp_graphclock as gc  # noqa: E402
from flliper.srt import formhp_tailclock as tk  # noqa: E402
from flliper.srt.speculative import dflash_worker_v2 as W  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

#: us; what the card spends between the end of a check pass and the begin of the next one
PARTS = {"before": 60, "accept": 900, "states": 300, "publish": 40, "draft_kv": 250, "next": 5, "chain": 600, "after": 120}


@pytest.fixture(autouse=True)
def _one_clock(monkeypatch):
    monkeypatch.setattr(tk, "_CLOCK", None)
    monkeypatch.delenv(tk.ENV, raising=False)


#: us inside the chain, by the place that ends the part; the walk's copies and the way back make up the rest of the 600
DRAFT_US = {"ids": 20, "map": 30, "l0": 60, "l1_norm": 2, "l1_conv_in": 6, "l1_qkv": 12, "l1_rope": 4, "l1_attn": 8, "l1_o": 6, "l1_conv_out": 3, "l1_mlp_norm": 2, "l1_mlp_conv": 6, "l1_gate_up": 14,
            "l1_down": 9, "l1": 3, "l2": 61, "l3": 62, "l4": 63, "norm": 2, "head": 150, "topk": 30, "lattice": 20, "walk": 10, "out": 7}


def _clock(dev, lines):
    c = tk.TailClock("cpu", stamp_fn=lambda slot: c.table.__setitem__(slot, dev.ns), emit=lines.append, draft_fn=lambda slot: c.draft_table.__setitem__(slot, dev.ns))
    return c


def _draft(dev, without=()):
    for name, us in DRAFT_US.items():
        dev.tick(us)
        if name not in without:
            tk.draft(name)
    dev.tick(PARTS["chain"] - sum(DRAFT_US.values()))


def _rounds(clk, dev, n, first=100, skip=(), without=(), stale=()):
    """``n`` rounds as the engine runs them: check pass, the copies behind it into the round's ring slot, the stretch."""
    X, D = P0.gc and __import__("test_formhp_graphclock_1026")._table(3)
    for er in range(first, first + n):
        dev.tick(PARTS["after"])
        for name, us in (("start", 0), ("l0", 200), ("lend", 12_800), ("end", 800)):
            dev.tick(us)
            clk.mark_trace[gc.STAMP_MARK_SLOT[name]] = dev.ns
        P0._land(clk, er, X, D)
        clk._run_ring["r"][er % clk.RUN_RING].copy_(clk.tailclock.table)              # what the replay's copy finds: the stretch of the round before
        clk._run_ring["q"][er % clk.RUN_RING].copy_(clk.tailclock.draft_table)
        dev.tick(PARTS["before"])
        for m, part in tk.PART_OF.items():
            if part == "chain" and er not in stale:
                _draft(dev, without)
            else:
                dev.tick(0 if part == "open" else PARTS[part])
            if er not in skip:
                tk.mark(m)


def _rig(dev):
    lines = []
    clk, glines, _dl, _base = P0._run_clock(dev, every=2, per_line=2)
    clk.tailclock = tk._CLOCK = _clock(dev, lines)
    clk._run_ring["r"] = torch.zeros((clk.RUN_RING, tk.SLOTS), dtype=torch.int64)
    clk._run_ring["q"] = torch.zeros((clk.RUN_RING, tk.DRAFT_SLOTS), dtype=torch.int64)
    P0._capture_all(clk, dev)
    return clk, lines


def _kv(line):
    return dict(p.split("=", 1) for p in line.split(" (")[0].split()[1:])


def test_the_parts_of_a_round_and_nothing_left_over():
    dev = P0.Dev()
    clk, lines = _rig(dev)
    _rounds(clk, dev, 6)
    for er in range(102, 106):                                                        # the consumer reads behind the engine
        clk.run_sample(er, round_no=er - 60)
    assert len(lines) == 2, lines
    kv = _kv(lines[0])
    assert kv["samples"] == "2" and kv["invalid"] == "0"
    for part, us in PARTS.items():
        assert kv[f"{part}_us"] == f"{us}/{us}", part
    assert kv["verify_ms"] == "13.80/13.80" and kv["rest_ms"] == f"{sum(PARTS.values()) / 1e3:.2f}/{sum(PARTS.values()) / 1e3:.2f}"
    assert kv["round_ms"] == f"{13.8 + sum(PARTS.values()) / 1e3:.2f}/{13.8 + sum(PARTS.values()) / 1e3:.2f}"


def test_the_draft_part_by_part_and_it_sums_to_the_chain():
    dev = P0.Dev()
    clk, lines = _rig(dev)
    _rounds(clk, dev, 6)
    for er in range(102, 106):
        clk.run_sample(er, round_no=er - 60)
    assert lines[1].startswith(tk.DRAFT_MARK + " rank=0 samples=2 ")
    kv = {k[:-3]: float(v.split("/")[0]) for k, v in _kv(lines[1]).items() if k.endswith("_us")}
    assert {k: v for k, v in kv.items() if k in DRAFT_US} == DRAFT_US and kv["chain"] == PARTS["chain"] and sum(v for k, v in kv.items() if k != "chain") == PARTS["chain"]


def test_a_place_that_is_never_stamped_adds_its_time_to_the_next_part():
    dev = P0.Dev()
    clk, lines = _rig(dev)
    _rounds(clk, dev, 6, without=("l1_conv_in", "l1_conv_out", "l1_mlp_conv"))        # a drafter without convolutions
    for er in range(102, 106):
        clk.run_sample(er, round_no=er - 60)
    kv = _kv(lines[1])
    assert "l1_conv_in_us" not in kv and kv["l1_qkv_us"] == "18/18" and kv["chain_us"] == "600/600"


def test_a_round_without_its_own_draft_gives_no_sample_of_one():
    dev = P0.Dev()
    clk, lines = _rig(dev)
    _rounds(clk, dev, 6, stale=(101, 103))                                            # no chained draft in these rounds: the table still holds an older one's stamps
    for er in range(102, 106):
        clk.run_sample(er, round_no=er - 60)
    assert len(lines) == 1 and _kv(lines[0])["samples"] == "2"                        # the stretch is measured, the draft is not guessed from another round's


def test_the_places_lie_in_the_models_own_order():
    """The names in the order the drafter's forward, one of its layers, the head and the sampler pass them = the order the evaluation walks."""
    from flliper.srt.models import dflash as m

    def places(fn):
        return re.findall(r'_clock\((f?"[\w{}]+")\)', inspect.getsource(fn))

    layer = places(m.DFlashDecoderLayer.forward)
    attn, mlp = places(m.DFlashAttention.forward), places(m.DFlashMLP.forward)
    i, j = layer.index('"l1_conv_out"'), layer.index('"l1_down"')
    fine = [x.strip('"') for x in layer[:i] + attn + layer[i:j] + mlp + layer[j:]]
    whole = [x.strip('f"') for x in places(m.DFlashDraftModel.forward)]
    assert whole == ["map", "l{i}", "norm"]
    head = [x.strip('"') for x in places(m.DFlash2DraftModel.compute_candidates)]
    tail = re.findall(r'_tailclock\.draft\("(\w+)"\)', inspect.getsource(W._SelectorDraftSampler.__call__))
    first = re.findall(r'_tailclock\.draft\("(\w+)"\)', inspect.getsource(W.DFlashWorkerV2._draft_chain_launch))
    assert tuple(first + ["map", "l0"] + fine + ["l1", "l2", "l3", "l4", "norm"] + head + tail) == tk.DRAFT
    assert m._FINE_LAYER == 1 and len(tk.DRAFT) <= tk.DRAFT_SLOTS


def test_a_round_without_the_stretch_before_it_is_counted_and_not_guessed():
    dev = P0.Dev()
    clk, lines = _rig(dev)
    _rounds(clk, dev, 4, skip=(101,))                                                 # round 101 was no recorded one: its stamps are round 100's
    clk.run_sample(102, round_no=42)
    clk._run_ring["st"][101 % clk.RUN_RING] = 85                                      # ... and the slot before the sample is another round's: nothing to subtract from
    clk.run_sample(102, round_no=42)
    assert len(lines) == 1 and _kv(lines[0])["samples"] == "0" and _kv(lines[0])["invalid"] == "1" and _kv(lines[0])["accept_us"] == "-"


def test_the_first_round_and_an_empty_table_give_no_sample():
    c = tk.TailClock("cpu", stamp_fn=lambda s: None, emit=lambda s: None)
    assert c.take([0] * tk.SLOTS, 50, 10, 20) is False and c.invalid == 1
    assert c.take(list(range(21, 21 + tk.SLOTS)), 50, 0, 20) is False                 # no begin of the check pass before
    assert c.take(list(range(21, 21 + tk.SLOTS)), 50, 10, 20) is True and c.take(list(range(21, 21 + tk.SLOTS)), 25, 10, 20) is False
    assert "samples=1 invalid=3" in c.flush() and c.flush() is None


def test_a_stamp_that_fails_never_ends_a_round(caplog):
    tk.mark("a_acc")                                                                  # no clock: nothing
    tk._CLOCK = c = tk.TailClock("cpu", stamp_fn=lambda s: 1 / 0)
    with caplog.at_level("WARNING"):
        tk.mark("a_acc"), tk.mark("a_mamba")
    assert c.errors == 2 and sum(tk.MARK in r.getMessage() for r in caplog.records) == 1


def test_off_and_without_a_card_there_is_no_clock(monkeypatch):
    assert tk.for_card(torch.device("cpu")) is None
    monkeypatch.setenv(tk.ENV, "0")
    assert tk.for_card(torch.device("cuda")) is None and tk._CLOCK is None
    clk, _l, _d, _b = P0._run_clock(P0.Dev())
    assert clk.tailclock is None                                                      # the graph clock of a CPU rank


def test_the_ring_carries_the_table_behind_the_replay():
    src = inspect.getsource(gc.FormhpGraphClock.run_engine_ops)
    assert 'self._run_ring["r"] = mk(self.tailclock.table)' in src and '("r", getattr(getattr(self, "tailclock", None), "table", None))' in src
    assert 'self._run_ring["q"] = mk(self.tailclock.draft_table)' in src and '("q", getattr(getattr(self, "tailclock", None), "draft_table", None))' in src
    assert src.index('("r", ') < src.index('("q", ') < src.index("OP_WRITE64")        # the slot's round stamp is written behind every copy


def test_every_part_of_the_workers_stretch_has_its_stamp_beside_its_host_mark():
    src = inspect.getsource(W)
    body = src[src.index("        def _round_tail(prefix_lens, seq_lens_pre_verify, on_publish):"):src.index("        _cxx_tail = _cxx_tail_mod.for_worker(self)")]
    marks = re.findall(r'_tailclock\.mark\("(\w+)"\)', body)
    assert marks == list(tk.PART_OF) and marks == [m for m in re.findall(r'_dstep\.mark\("(\w+)"\)', body)]     # the same places, in the same order
    assert body.index('_tailclock.mark("x_chain")') < body.index('_crec.mark("chain_end")')                      # a span mark ends the segment: a stamp behind it would be a launch of its own
