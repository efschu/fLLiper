# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1224 FORMHP-RATIO-METER (speculative/formhp_ratio_meter.py): the instrument that says how often a drawn draft would be accepted.

1. the numbers: two chances per draft of the chain against the same two computed from full softmax rows in float64, and against counting draws;
2. what counts: only a draft that is the likeliest token of the row that made it, behind drafts that were accepted; greedy requests, new and changed seats do not;
3. the real recorder of the drafter's chain writes the rows aside, in a server started for it, and is as it was in any other;
4. the switch: off = nothing is touched; a number of rounds, a name, a new value measures again; an error ends the instrument, not the round."""

from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models"))

import pytest
import test_v100_draft_runner_real_1223 as DR
import torch
from test_v100_draft_runner_real_1223 import card  # noqa: F401 -- fixture: a card's streams and graphs

from flliper.srt.speculative import formhp_ratio_meter as M
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="stage-a-test-cpu")

V, SUB, W, SEATS = 5000, 600, 4, 9


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    M.reset_for_tests()
    monkeypatch.delenv(M.ENV, raising=False)
    monkeypatch.delenv(M.STEPS_ENV, raising=False)
    yield
    M.reset_for_tests()


class Server:
    """A worker, its draft extend's buffer and one batch, with logits that are made up: ``near`` = how close the drafter's row lies to the target's."""

    def __init__(self, seats=(3, 7), temps=(1.0, 1.0), top_ks=(1 << 30, 1 << 30), top_ps=(1.0, 1.0), min_ps=(0.0, 0.0), seed=1, near=0.6):
        self.g, self.near = torch.Generator().manual_seed(seed), near
        self.id_map = torch.randperm(V, generator=self.g)[:SUB].sort().values                                  # the drafter's smaller vocabulary
        self.buf = torch.full((SEATS * W, SUB), float("-inf"))
        dw = types.SimpleNamespace(cuda_graph_runner_for_draft_extend=types.SimpleNamespace(buffers=types.SimpleNamespace(next_token_logits_buffer=self.buf)), hot_token_id=self.id_map)
        pool = types.SimpleNamespace(req_to_token=torch.zeros((SEATS + 1, 4), dtype=torch.int32))
        self.worker = types.SimpleNamespace(draft_worker=dw, target_worker=types.SimpleNamespace(model_runner=types.SimpleNamespace(req_to_token_pool=pool)))
        self.set(seats, temps, top_ks, top_ps, min_ps)
        self.kept, self.seen = {}, []
        dw.speculative_num_steps, dw.device, dw.server_args = W - 1, "cpu", types.SimpleNamespace(max_running_requests=8)
        M.prepare(dw)

    def set(self, seats, temps, top_ks, top_ps, min_ps):
        f = lambda v, d=torch.float32: torch.tensor(v, dtype=d)  # noqa: E731
        self.seats, self.bs = f(seats, torch.int64), len(seats)
        self.si = types.SimpleNamespace(temperatures=f(temps).view(-1, 1), top_ks=f(top_ks, torch.int32), top_ps=f(top_ps), min_ps=f(min_ps), is_all_greedy=all(k == 1 for k in top_ks))

    def row(self):
        l = torch.randn(V, generator=self.g) * 2.0
        l[torch.randperm(V, generator=self.g)[:12]] += 9.0
        l[self.id_map[torch.randperm(SUB, generator=self.g)[:12]]] += 10.0
        return l

    def screened(self):
        """A row of the drafter's head: 64 finite logits."""
        row = self.row()[self.id_map]
        return torch.where(row >= torch.topk(row, 64).values[-1], row, torch.full_like(row, float("-inf")))

    def near_to(self, q, l):
        full = torch.full((V,), -30.0)
        full[self.id_map] = torch.where(torch.isfinite(q), q, torch.full_like(q, -30.0))
        return self.near * full + (1 - self.near) * l

    def round(self, drafts=None):
        """One decode round: the first drafts are the likeliest tokens of the rows kept from the last one, the chain's of its own; the target's rows are near the drafter's; new draft rows are left
        in the buffer."""
        logits = torch.stack([self.row() for _ in range(self.bs * W)])
        tok = torch.zeros((self.bs, W), dtype=torch.int64)
        acc = torch.randint(1, W + 1, (self.bs,), generator=self.g, dtype=torch.int32)
        dw = self.worker.draft_worker
        chain = [torch.stack([self.screened() for _ in range(self.bs)]) for _ in range(W - 2)]
        for i, rows in enumerate(chain):
            at = torch.stack([torch.nonzero(torch.isfinite(x))[:, 0] for x in rows])
            pick = torch.argmax(rows, dim=-1, keepdim=True)
            if i == 0:                                                                                         # as the head hands them over: block winners and the ones that were rescored
                shuffled = torch.stack([torch.randperm(64, generator=self.g) for _ in range(self.bs)])
                wide = torch.zeros((self.bs, 128), dtype=torch.int64)
                wide[:, 64:] = at.gather(1, shuffled)
                pick._dvocab_candidates = (wide, 64 + torch.argsort(shuffled, 1))
            rows._dvocab_pick = pick
            M.keep_step(dw, i + 1, rows)
        for b, s in enumerate(self.seats.tolist()):
            if s in self.kept:
                q = self.kept[s]
                logits[b * W] = self.near_to(q, logits[b * W])
                tok[b, 1] = self.id_map[int(torch.argmax(q))] if drafts is None else drafts[b]
                self.seen.append((1, logits[b * W].clone(), q.clone(), int(tok[b, 1])))
            for j, rows in enumerate(chain, start=2):
                logits[b * W + j - 1] = self.near_to(rows[b], logits[b * W + j - 1])
                tok[b, j] = self.id_map[int(torch.argmax(rows[b]))]
                if s in self.kept and drafts is None and int(acc[b]) >= j:
                    self.seen.append((j, logits[b * W + j - 1].clone(), rows[b].clone(), int(tok[b, j])))
        for b, s in enumerate(self.seats.tolist()):
            self.buf[b * W: (b + 1) * W] = 77.0                                                                 # (the rows of the drafts that were refused: never to be read)
            self.kept[s] = self.buf[b * W + int(acc[b]) - 1] = self.screened()
            self.kept[s] = self.kept[s].clone()
        vi = types.SimpleNamespace(draft_token_num=W, topk=1, draft_token=tok.reshape(-1).to(torch.int32))
        fwd = types.SimpleNamespace(verify_input=vi, bs=self.bs, logits_output=types.SimpleNamespace(next_token_logits=logits))
        batch = types.SimpleNamespace(req_pool_indices=self.seats.clone(), sampling_info=self.si)
        M.after_round(self.worker, batch, fwd, types.SimpleNamespace(accept_lens=acc))


def _probs(l, t, k, p, m):
    """The request's distribution over a row in float64, filter by filter."""
    w = torch.softmax(l.double() / t, -1)
    v, o = torch.sort(w, descending=True)
    v[min(k, V):] = 0.0
    v = v / v.sum()
    v[torch.cumsum(v, 0) - v >= p] = 0.0
    v = v / v.sum()
    v[v < m * v[0]] = 0.0
    out = torch.zeros_like(w)
    out[o] = v / v.sum()
    return out


CASES = {"plain": (1.0, 1 << 30, 1.0, 0.0), "warm, min-p": (0.7, 1 << 30, 1.0, 0.05), "top-k, top-p": (1.0, 20, 0.95, 0.0), "all": (1.3, 40, 0.9, 0.02)}


def _fields(line):
    return {f.split("=")[0]: f.split("=")[1] for f in line.split() if "=" in f}


@pytest.mark.parametrize("steps", [True, False])
@pytest.mark.parametrize("name", CASES)
def test_both_chances_are_those_of_the_full_distributions(monkeypatch, name, steps):
    t, k, p, m = CASES[name]
    rounds, near = 12, 2e-4 if p >= 1.0 else 2e-3                             # (a token at the edge of the top-p mass falls on either side in float32: a few per cent of one row)
    monkeypatch.setenv(M.ENV, f"{rounds}:{name}")
    if steps:
        monkeypatch.setenv(M.STEPS_ENV, "1")
    s = Server(temps=(t, t), top_ks=(k, k), top_ps=(p, p), min_ps=(m, m))
    lines = []
    monkeypatch.setattr(M.logger, "info", lambda f, *a: lines.append(f % a if a else f))
    for _ in range(rounds):
        s.round()
    a = b = 1.0
    today = drawn = 1.0
    for j in range(1, W if steps else 2):
        seen = [x for x in s.seen if x[0] == j]
        want = torch.zeros(2, dtype=torch.float64)
        for _j, l, q, x in seen:
            pr = _probs(l, t, k, p, m)
            full = torch.full((V,), -1e30)
            full[s.id_map] = torch.where(torch.isfinite(q), q, torch.full_like(q, -1e30))
            want += torch.stack([pr[x], torch.minimum(pr, _probs(full, t, k, p, m)).sum()])
        want /= len(seen)
        text = [z for z in lines if f"name={name} rounds={rounds} temperature={t:g} draft={j} n={len(seen)} " in z]
        assert len(text) == 1, (j, len(seen), [z[:120] for z in lines])
        got = _fields(text[0])
        m_ = next(iter(M._METERS.values()))
        assert m_.left == 0
        assert float(got["accepted_today"]) == pytest.approx(float(want[0]), abs=near)
        assert float(got["drawn64"]) == pytest.approx(float(want[1]), abs=near)
        assert float(want[1]) > float(want[0]) + 0.02, "the made-up rows have to tell the two apart"
        assert abs(float(got["gain64"].split("+-")[0]) - float(want[1] - want[0])) < near + 1e-4
        a, b = a * float(want[0]), b * float(want[1])
        today, drawn = today + a, drawn + b
    assert not any(f"draft={W if steps else 2} " in z for z in lines)
    total = _fields([z for z in lines if "TOKENS A ROUND" in z][0])
    assert float(total["from_the_chances_today"]) == pytest.approx(today, abs=6 * near) and float(total["from_the_chances_drawn"]) == pytest.approx(drawn, abs=6 * near)


def test_the_sum_of_the_smaller_ones_is_what_drawing_and_accepting_gives():
    """The rule the second number stands for, by counting: x drawn from q, kept with min(1, p / q), else drawn from what is left of p -- the text has the distribution p, and x comes through that often."""
    g = torch.Generator().manual_seed(4)
    p, q = (torch.softmax(torch.randn(12, generator=g) * 1.5, -1) for _ in range(2))
    n = 400000
    x = torch.multinomial(q, n, replacement=True, generator=g)
    kept = torch.rand(n, generator=g) * q[x] < p[x]
    rest = (p - q).clamp_min(0.0)
    y = torch.where(kept, x, torch.multinomial(rest / rest.sum(), n, replacement=True, generator=g))
    assert float((torch.bincount(y, minlength=12) / n - p).abs().max()) < 4e-3
    assert float(kept.float().mean()) == pytest.approx(float(torch.minimum(p, q).sum()), abs=3e-3)
    q_ = M.proposal(torch.log(q).sort(descending=True).values[None], torch.ones(1), torch.zeros(1, dtype=torch.int32), torch.ones(1), torch.zeros(1), 12)[0]
    assert torch.allclose(q_, q.sort(descending=True).values, atol=1e-6)


def _rows(n, before, g):
    """(p, q) [n, 16] of text whose difficulty follows the class of the token in front: the less likely that one was, the flatter the next row."""
    sharp = 0.2 + 0.45 * before.float()
    base = torch.randn((n, 16), generator=g) * sharp[:, None] * 1.6
    return torch.softmax(base, 1), torch.softmax(base + torch.randn((n, 16), generator=g) * 0.7, 1)


@pytest.mark.parametrize("n", [60000])
def test_the_chain_over_the_classes_finds_what_drawing_gives(n):
    """Rounds of today's rule are measured; the same text is then written with drawn drafts. The chain has to find that rule's tokens a round from the first alone; the three chances multiplied are too high."""
    g, edges = torch.Generator().manual_seed(2), torch.tensor(M.EDGES)
    data = torch.zeros((n, 3 * M.WIDE))
    before, alive, written = torch.full((n,), 4), torch.ones(n, dtype=torch.bool), torch.ones(n)
    for j in range(3):
        p, q = _rows(n, before, g)
        x = q.argmax(1)
        px, m = p.gather(1, x[:, None])[:, 0], torch.minimum(p, q)
        c = data[:, j * M.WIDE: (j + 1) * M.WIDE]
        c[:, 0], c[:, 1], c[:, 2] = alive.float(), px, m.sum(1)
        c[:, len(M.COLUMNS):].scatter_add_(1, torch.bucketize(p, edges), m)
        alive = alive & (torch.rand(n, generator=g) < px)
        written += alive.float()
        before = torch.bucketize(px, edges)
    today, drawn = M.chain(data, 3)
    assert today == pytest.approx(float(written.mean()), abs=0.02)
    before, alive, got = torch.full((n,), 4), torch.ones(n, dtype=torch.bool), torch.ones(n)
    product, a = 1.0, 1.0
    for j in range(3):
        p, q = _rows(n, before, g)
        x = torch.multinomial(q, 1, generator=g)
        alive = alive & (torch.rand(n, generator=g) * q.gather(1, x)[:, 0] < p.gather(1, x)[:, 0])
        got += alive.float()
        before = torch.bucketize(p.gather(1, x)[:, 0], edges)
        c = data[:, j * M.WIDE: (j + 1) * M.WIDE]
        a *= float(c[c[:, 0] > 0, 2].mean())
        product += a
    print(f"written with drawn drafts {float(got.mean()):.4f}, as a chain {drawn:.4f}, the chances multiplied {product:.4f}; today's rule {float(written.mean()):.4f}, as a chain {today:.4f}")
    assert abs(drawn - float(got.mean())) < 0.02 < product - float(got.mean()) - 0.01 and drawn > today + 0.1
    few = data[:40].clone()
    few[:, M.WIDE] = 0.0                                                        # nothing behind the first draft: one draft's worth
    assert M.chain(few, 3)[1] == pytest.approx(1.0 + float(few[:, 2].mean()), abs=1e-5)


def test_only_a_draft_that_was_made_from_the_kept_row_counts(monkeypatch):
    monkeypatch.setenv(M.ENV, "9:pairs")
    s, lines = Server(), []
    monkeypatch.setattr(M.logger, "info", lambda f, *a: lines.append(f % a if a else f))
    s.round()                                                                   # nothing kept yet
    s.round()                                                                   # two pairs
    s.round(drafts=[int(s.id_map[0]), int(s.id_map[1])])                         # drafts from somewhere else: none
    s.set((7, 5), (1.0, 1.0), (1 << 30, 1 << 30), (1.0, 1.0), (0.0, 0.0))        # seat 3 left, seat 5 is new, 7 moved to the first row
    s.round()                                                                   # one pair: seat 7
    s.set((7, 5), (1.0, 1.0), (1, 1 << 30), (1.0, 1.0), (0.0, 0.0))              # 7 is a greedy request now
    s.round()                                                                   # one pair: seat 5
    m = next(iter(M._METERS.values()))
    assert m.left == 4 and float(m.rec[: m.rows, 2].sum()) == 4.0
    s.set((7, 5), (1.0, 1.0), (1, 1), (1.0, 1.0), (0.0, 0.0))
    before = m.rows
    s.round()                                                                   # nobody has a temperature: not a round of the measurement
    assert m.left == 4 and m.rows == before


def test_off_is_off_and_a_new_value_measures_again(monkeypatch):
    s, lines = Server(), []
    monkeypatch.setattr(M.logger, "info", lambda f, *a: lines.append(f % a if a else f))
    for text in ("", "0", "nonsense", "-3"):
        monkeypatch.setenv(M.ENV, text)
        s.round()
    assert not M._METERS and not lines
    for want in ("3:a", "3:b"):
        monkeypatch.setenv(M.ENV, want)
        for _ in range(6):
            s.round()
        assert sum(f"name={want[-1]} rounds=3 temperature=1 draft=1 " in z for z in lines) == 1
        m = next(iter(M._METERS.values()))
        assert m.left == 0 and m.rec is None and m.ids is None, "its memory goes when it is through"
    monkeypatch.setenv(M.ENV, "50:c")
    for _ in range(4):
        s.round()
    monkeypatch.setenv(M.ENV, "0")
    s.round()
    assert any("name=c rounds=50 temperature=1 " in z for z in lines), "taken back before it was through: what there is"


def test_an_error_ends_the_instrument_and_not_the_round(monkeypatch):
    monkeypatch.setenv(M.ENV, "5:x")
    s, said = Server(), []
    monkeypatch.setattr(M.logger, "warning", lambda f, *a: said.append(f % a))
    s.round()
    s.si.min_ps = None
    s.round()
    s.round()
    assert len(said) == 1 and "stopped: " in said[0]
    assert next(iter(M._METERS.values())).left == 0


def test_the_first_three_steps_alone_are_those_of_the_draw():
    from flliper.kernels.ops.sampling import row_sampler as K

    g = torch.Generator().manual_seed(8)
    l = torch.randn((4, V), generator=g) * 3
    args = (torch.tensor([1.0, 0.8]), torch.tensor([0, 30], dtype=torch.int32), torch.tensor([1.0, 0.9]), torch.tensor([0.05, 0.0]))
    top, cut, mass, temp, _k = K.facts(l, *args, 2)
    for r in range(4):
        t, k, p, m = (float(a[r // 2]) for a in args)
        want = _probs(l[r], t, int(k) if k > 0 else 1 << 30, p, m)
        x = (top[r] - l[r]) / temp[r // 2]
        got = torch.where(x <= cut[r], torch.exp(-x), torch.zeros_like(x)) / mass[r].sum()
        assert torch.allclose(got.double(), want, atol=1e-6)


def test_the_worker_asks_behind_every_round_and_the_switch_stands_where_a_switch_has_to():
    import inspect

    from flliper.srt import formhp_pf2b_switches as S
    from flliper.srt.speculative import eagle_worker_v2 as E

    assert M.ENV in S.NAMES
    src = inspect.getsource(E.EAGLEWorkerV2)
    end = src.index("batch_output = self._mtp_round_tail(batch, _vf, on_publish, _h58_t)")
    ask = src.index("_ratio_meter.after_round(self, batch, _vf, batch_output)")
    assert end < ask < src.index("return batch_output", end), "behind the round's end, engine or Python"
    src = inspect.getsource(E.EagleDraftWorker)
    row = src.index("rows = logits_output.next_token_logits")
    pick = src.index("topk_index = _draft_top1(rows)", row)
    assert pick < src.index("_ratio_meter.keep_step(self, i + 1, rows)", row) < src.index("hidden_states = logits_output.hidden_states", pick)
    first = inspect.getsource(E.EagleDraftWorker.init_cuda_graphs)
    assert first.index("_ratio_meter.prepare(self)") < first.index("self.draft_worker.init_cuda_graphs("), "the places are there before a graph is recorded"


def test_without_the_start_switch_the_chain_is_as_it_was(monkeypatch):
    from flliper.srt.speculative import formhp_mtp_draft_vocab as D

    dw = types.SimpleNamespace(speculative_num_steps=3, device="cpu", server_args=types.SimpleNamespace(max_running_requests=8))
    M.prepare(dw)
    assert not hasattr(dw, "_ratio_rows") and not D._ratio_steps_on()
    M.keep_step(dw, 1, None)                                                    # returns before it looks at the row
    monkeypatch.setenv(M.STEPS_ENV, "1")
    M.prepare(dw)
    assert D._ratio_steps_on() and tuple(dw._ratio_rows[0].shape) == (3, 8, M.KEEP)
    dw.speculative_num_steps = 1
    M.prepare(dw)
    assert dw._ratio_rows is None, "a chain of one draft has no later ones"


def test_of_more_candidates_than_are_kept_the_likeliest_are():
    """A long list's row: 128 candidates, handed over in no order. The 64 with the largest logits are written aside. MUTANT: the first 64 as they come, the row's best often not among them."""
    g = torch.Generator().manual_seed(8)
    n, v, k = 6, 900, 128
    at = torch.stack([torch.randperm(v, generator=g)[:k] for _ in range(n)])
    row = torch.full((n, v), float("-inf")).scatter_(1, at, torch.randn((n, k), generator=g) * 3.0)
    pick = torch.stack([torch.randperm(300, generator=g)[:k] for _ in range(n)])
    row._dvocab_pick = torch.argmax(row, 1, keepdim=True)
    row._dvocab_pick._dvocab_candidates = (torch.zeros((n, 300), dtype=torch.int64).scatter_(1, pick, at), pick)
    held = torch.zeros((2, n, M.KEEP), dtype=torch.int64), torch.full((2, n, M.KEEP), float("nan"))
    M.keep_step(types.SimpleNamespace(_ratio_rows=held), 1, row)
    want = torch.topk(row, M.KEEP, dim=1)
    vals, order = torch.sort(held[1][1], dim=1, descending=True)
    assert torch.equal(vals, want.values) and torch.equal(held[0][1].gather(1, order), want.indices)


@pytest.mark.parametrize("on", [True, False])
def test_the_real_recorder_of_the_chain_writes_its_rows_aside(card, monkeypatch, on):  # noqa: F811
    """The drafter's own recorder through its constructor and the whole capture loop, with the real chain (draft_forward)."""
    if on:
        monkeypatch.setenv(M.STEPS_ENV, "1")
    w, _block = DR._worker(card)
    M.prepare(w)
    r = DR.EAGLEDraftCudaGraphRunner(w)
    assert card.recorded == len(DR.WIDTHS) and len(r.backend._graphs) == len(DR.WIDTHS)
    if not on:
        assert not hasattr(w, "_ratio_rows")
        return
    ids, vals = w._ratio_rows
    assert tuple(ids.shape) == (DR.STEPS, max(DR.WIDTHS), M.KEEP) and bool(torch.isnan(vals[0]).all()), "the first draft's row is not the chain's to write"
    n = DR.VOCAB
    for step in range(1, DR.STEPS):
        assert torch.equal(vals[step, :, :n], 5.0 * ids[step, :, :n].float()) and bool(torch.isnan(vals[step, :, n:]).all())
        assert sorted(ids[step, 0, :n].tolist()) == list(range(n))
