"""formhp-pf2b-runner-1108 S1g part 1: the runner's reference execution (formhp_pf2b_runner.MockDriver) of a real episode program on five mock
cards, against a sequential run of the same toy model -- COHERENCE (allclose; no bit-equality criterion).

Toy model with the structure that matters: every 4th layer "QSA" (causal attention over the prefix through a per-layer KV cache: needs every
earlier micro-batch of the layer on the same card), the others "GDN" (a recurrent state per layer), a router (top-2 of 8 experts) and experts
OWNED by all five cards (the owner table). Checked:

* the final hidden of every micro-batch equals the sequential run;
* the HOST holds every QSA layer's KV rows (its own layers + KV_OUT of the others) and every GDN layer's final state (its own + STATE_OUT) --
  the home mirror's write-back is complete before decode;
* with re-entered cards (segments) and with 1 or 2 micro-batches in flight;
* STAGECLOCK has a line per card with its fields, PREFILLCLOCK is written with mode=pf2b-stages.
"""

from __future__ import annotations

import collections

import numpy as np
import pytest

from flliper.srt import formhp_pf2b_program as P
from flliper.srt import formhp_pf2b_runner as R
from flliper.srt import formhp_pf2b_stages as S
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

L, D, E, TOPK = 12, 6, 8, 2
CARDS = list(S.OWNERS)


class Toy:
    def __init__(self, rows, seed=0):
        g = np.random.default_rng(seed)
        self.qsa = [(l % 4) == 3 for l in range(L)]
        self.Wv = g.normal(size=(L, D, D)) * 0.3
        self.Wg = g.normal(size=(L, D, D)) * 0.3
        self.Wr = g.normal(size=(L, D, E))
        self.We = g.normal(size=(L, E, D, D)) * 0.3
        self.owner_of = g.integers(0, len(CARDS), size=(L, E))
        self.x0 = g.normal(size=(sum(rows), D))
        self.off = np.concatenate([[0], np.cumsum(rows)])
        self.kv = collections.defaultdict(list)       # (card, layer) -> v rows so far
        self.st = {}                                    # (card, layer) -> state

    def embed(self, mb):
        return self.x0[self.off[mb]:self.off[mb + 1]].copy()

    def dense(self, card, layer, mb, x):
        if self.qsa[layer]:
            v = x @ self.Wv[layer]
            cache = self.kv[(card, layer)]
            out = np.empty_like(x)
            for t in range(x.shape[0]):
                cache.append(v[t])
                out[t] = x[t] + np.mean(cache, axis=0)
            return out, v
        s = self.st.get((card, layer), np.zeros(D))
        out = np.empty_like(x)
        for t in range(x.shape[0]):
            s = 0.9 * s + x[t] @ self.Wg[layer]
            out[t] = x[t] + s
        self.st[(card, layer)] = s
        return out, None

    def route(self, layer, out):
        logits = out @ self.Wr[layer]
        ids = np.argsort(-logits, axis=1)[:, :TOPK]
        sel = np.take_along_axis(logits, ids, axis=1)
        w = np.exp(sel - sel.max(axis=1, keepdims=True))
        return ids, w / w.sum(axis=1, keepdims=True)

    def experts(self, card, layer, out, ids, w):
        c = CARDS.index(card)
        y = np.zeros_like(out)
        for k in range(TOPK):
            for t in range(out.shape[0]):
                e = int(ids[t, k])
                if self.owner_of[layer, e] == c:
                    y[t] += w[t, k] * np.tanh(out[t] @ self.We[layer, e])
        return y

    def state(self, card, layer):
        return self.st[(card, layer)]


def sequential(rows):
    m = Toy(rows)
    out = {}
    for j in range(len(rows)):
        h = m.embed(j)
        for l in range(L):
            o, _ = m.dense("seq", l, j, h)
            ids, w = m.route(l, o)
            h = o + sum(m.experts(c, l, o, ids, w) for c in CARDS)
        out[j] = h
    kv = {l: np.array(m.kv[("seq", l)]) for l in range(L) if m.qsa[l]}
    st = {l: m.st[("seq", l)] for l in range(L) if not m.qsa[l]}
    return out, kv, st


SEGS = {
    "contiguous": [("5090", 0, 4), ("3080a", 4, 8), ("v100a", 8, 10), ("v100b", 10, 11), ("3080b", 11, 12)],
    "reentrant": [("v100a", 0, 3), ("5090", 3, 5), ("v100b", 5, 7), ("3080a", 7, 9), ("5090", 9, 10), ("3080b", 10, 12)],
}


@pytest.mark.parametrize("layout", sorted(SEGS))
@pytest.mark.parametrize("in_flight", [1, 2])
def test_pipelined_episode_equals_sequential(layout, in_flight):
    rows = [5, 4, 6, 3, 5]
    segs = SEGS[layout]
    m = Toy(rows)
    prog = P.compose(segs, rows, owners=CARDS, qsa=m.qsa, dense_ms=lambda c, l, r, j: 1.0, expert_ms=lambda c, r: 1.0,
                     link_gbps={c: 10.0 for c in CARDS}, in_flight=in_flight)
    P.check_program(prog)
    res = R.MockDriver(prog, m, qsa=m.qsa, timeout_s=10.0).run()
    ref_out, ref_kv, ref_st = sequential(rows)
    for j in range(len(rows)):
        assert np.allclose(res.out[j], ref_out[j], rtol=1e-10, atol=1e-12), f"mb {j}"
    for l, kv in ref_kv.items():
        home = np.concatenate([res.kv_home[(l, j)] for j in range(len(rows))])
        assert np.allclose(home, kv), f"KV of layer {l} not complete at home"
    for l, st in ref_st.items():
        assert np.allclose(res.state_home[l], st), f"GDN state of layer {l} not at home"
    lines = R.stageclock_lines(res, episode=3, tokens=sum(rows))
    assert {ln.split()[1] for ln in lines} == {f"card={c}" for c in CARDS}
    assert all(f in lines[0] for f in ("dense_ms=", "experts_ms=", "owner_ms=", "wait_ms=", "wall_ms="))
    assert R.prefillclock_line(episode=3, tokens=23, wall_ms=10.0).endswith("mode=pf2b-stages")


def test_a_missing_flag_is_a_named_deadlock_not_a_hang():
    rows = [4, 4]
    m = Toy(rows)
    prog = P.compose(SEGS["contiguous"], rows, owners=CARDS, qsa=m.qsa, dense_ms=lambda c, l, r, j: 1.0, expert_ms=lambda c, r: 1.0,
                     link_gbps={c: 10.0 for c in CARDS})
    key = ("3080a", P.COMPUTE)
    prog.ops[key] = [P.Op(P.WAIT, "3080a", P.COMPUTE, mb=0, layer=4, flag="never", value=1)] + prog.ops[key]
    with pytest.raises(R.RunnerDeadlock, match="never"):
        R.MockDriver(prog, m, qsa=m.qsa, timeout_s=1.0).run()
