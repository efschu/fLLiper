# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1224: a number that is none is found in EVERY range and EVERY layer of a wide pass, and the report names the layer, the side of the experts
and the requests it belongs to -- with one, two, three and four ranges, over the real wavefront, the real host runtime with its partner threads and the real cut of the forward batch.

The tensors the model computes with stay sound; the guard gets a copy with one poisoned number. Its device side is the CPU: a slot buffer, copies and events that are done when somebody asks."""
from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "layers"))

import formhp_wp11_kit as kit
import test_formhp_pfovl_1026 as ovl
import test_nan_guard_flag_1105 as flag
from flliper.srt import formhp_pf_overlap as pfo
from flliper.srt.layers import nan_guard as G
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=40, suite="stage-a-test-cpu")

rig_factory = ovl.rig_factory
T = 40
CUTS = {1: [], 2: [16], 3: [8, 24], 4: [8, 16, 24]}
NAN, INF = float("nan"), float("inf")


def _batch(n, requests):
    """One wide pass as the scheduler hands it over: the piece of a long prompt, with the head of the next one behind it for two ``requests``."""
    rids = [f"prompt{n}"] + (["next"] if requests == 2 else [])
    kw = dict(rids=rids, batch_size=requests)
    if requests == 2:
        kw.update(req_pool_indices=torch.tensor([3, 5]), seq_lens=torch.tensor([4 + 32, 8]), seq_lens_cpu=torch.tensor([4 + 32, 8]), seq_lens_sum=4 + T, extend_seq_lens=torch.tensor([32, 8]),
                  extend_prefix_lens=torch.tensor([4, 0]), extend_start_loc=torch.tensor([0, 32]), extend_prefix_lens_cpu=[4, 0], extend_seq_lens_cpu=[32, 8])
    return ovl._fb(T=T, p=4, **kw)


def _pass(rig, toy, x, k, fb, poison):
    """The pass in ``k`` ranges, the guard asked where the model asks it: in front of and behind every layer's experts. -> the start of every range as its own forward batch has it."""
    cuts = CUTS[k]
    build = pfo.build_children_multi_k if int(fb.batch_size) > 1 else pfo.build_children_k
    children = build(fb, cuts) if cuts else [fb]
    st, bounds = ovl.ReqState(T), [0, *cuts, T]

    def body(i):
        a, b = bounds[i], bounds[i + 1]

        def look(tag, layer, t):
            bad = t.float().clone()
            if poison is not None and poison[:3] == (tag, layer, i):
                bad.reshape(-1)[-1] = poison[3]
            G.check(tag, flag._T(bad.tolist()), layer, children[i])

        def run():
            xi = x[a:b]
            for layer in range(kit.L):
                h = ovl.dense(toy, st, layer, xi, a)
                ids, w = ovl.route(toy, layer, h)
                look("mlp_in", layer, h)
                cur, sh = pfo.current(), kit.shared_out(toy.W, h)
                out = rig.host.moe_forward(layer, h, ids, w, shared_out=sh) if cur is None else rig.host.moe_forward_wavefront(cur[0], cur[1], layer, h, ids, w, sh)
                xi = torch.clamp(torch.round(h.float() + out.float() / 64.0), -3, 3).to(kit.DT)
                look("mlp_out", layer, xi)
            return xi

        return run

    if cuts:
        pfo.Wavefront(T, list(cuts)).run(*(body(i) for i in range(k)))
    else:
        body(0)()
    return [list(c.extend_prefix_lens_cpu) for c in children]


@pytest.mark.parametrize("requests", [1, 2])
@pytest.mark.parametrize("k", [1, 2, 3, 4])
def test_every_range_and_every_layer_is_watched_and_named(rig_factory, monkeypatch, k, requests):
    flag._setup(monkeypatch, arm_every=16)
    got = []
    monkeypatch.setattr(G, "_record_hit", lambda tag, layer, *a, **kw: got.append((tag, layer, list(kw["rids"]), list(kw["starts"]))))
    r = rig_factory()
    toy, x, n = ovl.make_toy(r), ovl.tokens(T), 0

    def one(poison):
        nonlocal n
        n, had = n + 1, len(got)
        G._ASYNC["sync_left"] = 0                                    # (behind a hit the guard looks synchronously for a while: that is another way, not the one under test)
        starts = _pass(r, toy, x, k, _batch(n, requests), poison)
        G.round_read()                                               # the cascade's tick at the next round's start
        flag._finish_reads()
        return got[had:], starts

    assert one(None)[0] == []                                        # a sound pass says nothing
    for layer in range(kit.L):
        for tag in ("mlp_in", "mlp_out"):
            for i in range(k):
                hits, starts = one((tag, layer, i, (NAN, INF, -INF)[(layer + i) % 3]))
                rids = [f"prompt{n}"] + (["next"] if requests == 2 and i == k - 1 else [])
                assert hits == [(tag, layer, rids, starts[i])], (tag, layer, i)
    assert one(None)[0] == []                                        # and nothing of it is left for the next one
    assert len(G._FP["sites"]) == kit.L * 2 * k                      # a slot a site and range, however many passes ran
    r.close()
