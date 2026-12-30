# SPDX-License-Identifier: Apache-2.0
"""formhp-coldsplit-1128 (306): the cold stream decides PER EXPERT whether a cold expert comes from its Marlin record in the form ring or from its ggml CPU row.

Counted on pf2b-snap-977-ep12.npz: 2586 experts of the 5090's
layers lie on the CPU tier (ggml rows of the RESERVE) AND as stream candidates in the form ring = 6.7 GiB twice. Until now one record outside the ring
sent the whole layer down the ggml path (formhp-coldring-1121), so every displaced expert needed its ggml row. Step 1 of the one store: the ring-held
experts of a layer are computed from their records, only the rest from ggml rows."""
from __future__ import annotations

import os
import pathlib
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_cold_form_1119 as F19  # noqa: E402
from flliper.srt.layers.moe import formhp_cold_stream as CS  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

IDS = np.array([5, 7, 9, 11])          # CPU row -> expert of layer 3
ROWS = [0, 1, 2, 3]
W = 2
H = 2


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_COLD_FORM_SPLIT", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_COLD_FORM_RING_ONLY", raising=False)
    yield


def _rig(monkeypatch, ring, store_cls=F19._RingStore):
    codec = F19._codec()
    st = store_cls(codec, ring=set(ring))
    monkeypatch.setattr(CS, "FORM_SOURCE", {"store": st, "codec_fn": lambda l: codec, "row_expert_fn": lambda l: IDS})
    cs = F19._cs()
    seen = []

    def tier(mb, h, slot, w):
        seen.append(slot.clone())
        return (slot >= 0).sum(1, keepdim=True).to(torch.float32).repeat(1, H)    # a row's value = its lookups served by THIS call

    cs.tier_fn = tier
    return cs, st, seen


def _window():
    # positions of every lookup's expert in ROWS (-1 = no cold lookup); 3 window rows, top-k 2
    pos = torch.tensor([[0, 2], [1, -1], [3, 0]], dtype=torch.int64)
    return pos, torch.zeros(3, 4), torch.ones(3, 2), torch.zeros(3, H)


def test_306_the_ring_held_experts_come_from_their_records_and_the_rest_is_handed_on_renumbered(monkeypatch):
    cs, st, seen = _rig(monkeypatch, ring={(3, 5), (3, 7)})           # rows 0, 1 in the ring; rows 2, 3 (experts 9, 11) not
    pos, h, w, out = _window()
    sg, sd = torch.tensor([1.0, 2.0, 3.0, 4.0]), torch.tensor([10.0, 20.0, 30.0, 40.0])
    got = cs._form_ring_part(3, ROWS, W, pos, h, w, out, None, sg, sd)
    assert got is not None
    rows_b, pos_b, sg_b, sd_b = got
    assert rows_b == [2, 3]
    assert pos_b.tolist() == [[-1, 0], [-1, -1], [1, -1]], "the rest's positions count in the REST's own order"
    assert sg_b.tolist() == [3.0, 4.0] and sd_b.tolist() == [30.0, 40.0]
    assert len(seen) == 1 and seen[0].tolist() == [[0, -1], [1, -1], [-1, 0]], "the form call sees only the ring-held lookups, packed"
    assert out[:, 0].tolist() == [1.0, 1.0, 1.0]                      # every window row had exactly one ring-held lookup
    assert st.reads == 1 and sorted(st.released) == [(3, 5), (3, 7)]   # ONE read call for the two records, both given back
    assert cs.stats["form_split"] == 1 and cs.stats["form_split_ring"] == 2 and cs.stats["form_split_rest"] == 2
    # the two parts together are the whole layer: every lookup is served exactly once
    served = (seen[0] >= 0).sum().item() + (pos_b >= 0).sum().item()
    assert served == (pos >= 0).sum().item()


def test_306_all_or_none_in_the_ring_changes_nothing(monkeypatch):
    for ring in ({(3, 5), (3, 7), (3, 9), (3, 11)}, set()):
        cs, st, seen = _rig(monkeypatch, ring=ring)
        pos, h, w, out = _window()
        assert cs._form_ring_part(3, ROWS, W, pos, h, w, out, None, None, None) is None
        assert not seen and st.reads == 0 and float(out.abs().sum()) == 0.0


def test_306_a_refused_record_computes_nothing(monkeypatch):
    class _Bad(F19._RingStore):
        def get_many(self, keys):
            recs = super().get_many(keys)
            eo = self.codec.exact_off
            recs[0][eo:eo + 8].view(torch.float32)[:] = float("nan")      # no finite exact pair: the layer must not take this record
            return recs

    cs, st, seen = _rig(monkeypatch, ring={(3, 5), (3, 7)}, store_cls=_Bad)
    pos, h, w, out = _window()
    assert cs._form_ring_part(3, ROWS, W, pos, h, w, out, None, None, None) is None
    assert not seen and float(out.abs().sum()) == 0.0, "nothing of the layer was computed: the ggml path takes it whole"
    assert cs.stats.get("form_split", 0) == 0


def test_306_switch_off_is_the_old_all_or_nothing(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_COLD_FORM_SPLIT", "0")
    cs, st, seen = _rig(monkeypatch, ring={(3, 5), (3, 7)})
    pos, h, w, out = _window()
    assert CS.form_split_on() is False
    assert cs._form_ring_part(3, ROWS, W, pos, h, w, out, None, None, None) is None and st.reads == 0


def test_306_the_grouped_layer_hands_the_rest_to_the_wave_path_when_it_cannot_group_it(monkeypatch):
    monkeypatch.setattr(CS, "form_stream_on", lambda: True)
    cs, st, seen = _rig(monkeypatch, ring={(3, 5), (3, 7)})
    cs._ring_big = None                                             # no grouped ring: the rest cannot run grouped here
    pos, h, w, out = _window()
    got = cs._grouped_layer(3, None, ROWS, W, [], [], [], pos, h, w, out, None, None, None, None, None)
    assert isinstance(got, tuple) and got[0] == "rest" and got[1] == [2, 3]
    assert got[2].tolist() == [[-1, 0], [-1, -1], [1, -1]]
    assert out[:, 0].tolist() == [1.0, 1.0, 1.0], "the ring-held part IS computed; only the rest is left to the caller"
    # a layer with every record in the ring still returns True, as before
    cs2, _st2, _seen2 = _rig(monkeypatch, ring={(3, 5), (3, 7), (3, 9), (3, 11)})
    cs2._ring_big = None
    pos, h, w, out = _window()
    assert cs2._grouped_layer(3, None, ROWS, W, [], [], [], pos, h, w, out, None, None, None, None, None) is True
    assert out[:, 0].tolist() == [2.0, 1.0, 2.0]


def test_306_the_caller_runs_the_wave_path_over_the_rest_only():
    src = pathlib.Path(CS.__file__).read_text()
    assert "if isinstance(done, tuple):" in src and "_tag, rows, pos, sg_all, sd_all = done" in src
    i = src.index("if isinstance(done, tuple):")
    j = src.index("in enumerate(() if done else win.cuts if win is not None else [(i, min(W, len(rows) - i)) for i in range(0, len(rows), W)]):")
    assert i < j, "the rest replaces rows / pos BEFORE the wave loop reads them"
    assert "ahead = []" in src[i:j]
