# SPDX-License-Identifier: Apache-2.0
"""With drafts that are drawn a request's text has the distribution it has without a drafter: whole rounds over a language of four tokens whose every probability is known. A round is what the server makes of it: five drafts one behind
the other, how sure of each (which hangs on the token in front), a width that is chosen by deepseek_v41_widths, rows that take their draft or say another token by deepseek_v41_take, and the text goes on behind the first one that did
not stand. Held against the numbers themselves, and against the same language written token by token. And three rules that look right and are not have to be seen: a draft that is taken too readily, one that is replaced out of all of p,
and a width that is chosen from the whole list."""
import itertools
import math

import pytest
import torch

from flliper.srt.models import deepseek_v41_take as T
from flliper.srt.models import deepseek_v41_widths as W
from flliper.srt.speculative.formhp_row_sampler import kept
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=240, suite="base-a-test-cpu")
V, LONG, OFF, TALKS = 4, 3, 1 << 30, 7000
#: a second row is dear and the ones behind it are not: a draft pays for its own row only if those behind it stand as well, which is where a look at them would show
ONE = {1: 10.0, 2: 14.0, 3: 14.6, 4: 15.2, 6: 16.4, 8: 17.5}
TWO = {2: 14.0, 3: 18.0, 4: 18.6, 6: 20.0, 8: 21.5, 12: 24.0}


class Language:
    """What the model says behind each token (``rows``), what the drafter says there (``sums``), and the one request everybody has. ``moods``: how good the drafter is behind each token, 1 = it says what the model says; None = it sees
    everything a little differently."""

    def __init__(self, seed, ask, moods=None):
        g = torch.Generator().manual_seed(seed)
        self.ask, self.heat = ask, ask[0]
        self.rows = torch.randn((V, V), generator=g, dtype=torch.float32) * 1.3
        self.sums = self.rows + torch.randn((V, V), generator=g, dtype=torch.float32) * 0.9
        w = torch.stack([kept(r.double(), *ask)[0] for r in self.rows])
        self.p = w / w.sum(-1, keepdim=True)
        if moods is not None:                                                  # (the rest of what it says goes to the token the model likes least)
            good = torch.tensor(moods, dtype=torch.float64)[:, None]
            mix = good * torch.softmax(self.rows.double() / self.heat, -1) + (1.0 - good) * torch.nn.functional.one_hot(self.rows.argmin(-1), V)
            self.sums = (mix.clamp_min(1e-12).log() * self.heat).float()
        self.q = torch.softmax(self.sums.double() / self.heat, -1)
        self.stands = torch.minimum(self.p, self.q).sum(-1).tolist()          # how likely a draft stands behind each token: what a drafter that knows itself would say

    def exact(self, first):
        """The probability of every text of :data:`LONG` tokens behind ``first``."""
        out = []
        for text in itertools.product(range(V), repeat=LONG):
            x, at = 1.0, first
            for t in text:
                x, at = x * float(self.p[at, t]), t
            out.append(x)
        return torch.tensor(out, dtype=torch.float64)


def _take(lang, front, drafts, take=None):
    """What rows behind the tokens ``front`` name, with ``drafts`` behind them (-1 = none)."""
    front, x, n = torch.tensor(front), torch.tensor(drafts), len(front)
    ask = [torch.full((n,), v, dtype=t) for v, t in zip(lang.ask, (torch.float32, torch.int32, torch.float32, torch.float32))]
    at = torch.where(x >= 0, front, -1)
    return (take or T.reference)(lang.rows[front], *ask, torch.rand(2 * n, dtype=torch.float32), at, x.clamp_min(0), lang.sums, torch.full((V,), lang.heat, dtype=torch.float32))[0].tolist()


def alone(lang, first, n=TALKS):
    """Token by token, nobody proposes anything."""
    texts = [[first] for _ in range(n)]
    for _ in range(LONG):
        for text, t in zip(texts, _take(lang, [t[-1] for t in texts], [-1] * n)):
            text.append(t)
    return texts


def _from_all(says, cost, inv):
    """MUTANT: the best round of the whole lists."""
    (s,) = says
    return [max((k for k in cost if k <= len(s.sure) + 1), key=lambda k: (1.0 + sum(math.prod(s.sure[: i + 1]) for i in range(k - 1))) / cost[k])]


def drafted(lang, first, together=1, grow=W.grow, take=None, copies=True):
    """... in rounds: ``together`` conversations share one. -> (the texts, rounds, tokens the rounds brought)"""
    g = torch.Generator().manual_seed(17)
    texts, usual, turn = [[first] for _ in range(TALKS)], W.Usual(5), [0] * TALKS
    usual.mean = [sum(lang.stands) / V] * 5
    rounds = brought = 0
    while True:
        groups = [k for k in range(0, TALKS, together) if any(len(t) <= LONG for t in texts[k: k + together])]
        if not groups:
            return texts, rounds, brought
        chain = [torch.tensor([t[-1] for t in texts])]
        for _ in range(5):
            chain.append(torch.multinomial(lang.q[chain[-1]], 1, generator=g)[:, 0])
        chain = torch.stack(chain, 1).tolist()                                 # [conversations, the known token and five drafts]
        front, behind, whose = [], [], []
        for k in groups:
            who = range(k, k + together)
            sures = {w: [min(0.999, lang.stands[t]) for t in chain[w][:5]] for w in who}

            def more(w):
                if not copies:
                    return sures[w]
                chain[w] += [(chain[w][-1] + 1) % V, (chain[w][-1] + 2) % V]    # (the text goes on from the last draft; no drawn ones)
                return [*sures[w], 0.6, 0.6]

            says = lambda who: [W.Said(sures[w], 5, usual.behind(sures[w]), lambda w=w: more(w)) for w in who]  # noqa: E731
            counts = grow(says(who), ONE if together == 1 else TWO, [1.0] if together == 1 else [1.0 / 0.115] * together)
            if not counts:                                                     # (one after the other)
                who = [min(who, key=lambda w: turn[w])]
                counts = grow(says(who), ONE, [1.0])
            for w, n in zip(who, counts):
                turn[w] = rounds + 1
                for j in range(n):
                    front.append(chain[w][j]), behind.append(chain[w][j + 1] if j + 1 < n and j < 5 else -1), whose.append((w, j, n))
            rounds += 1
        names, k = _take(lang, front, behind, take), 0
        while k < len(names):
            w, _j, n = whose[k]
            stood = 0
            while stood + 1 < n and names[k + stood] == chain[w][stood + 1]:
                stood += 1
            texts[w] += names[k: k + stood + 1]
            brought += stood + 1
            k += n


def _count(texts):
    return torch.bincount(torch.tensor([sum(t * V ** (LONG - 1 - i) for i, t in enumerate(text[1: LONG + 1])) for text in texts]), minlength=V ** LONG).double()


def _far(got, p):
    """Standard deviations of a chi-square between counts and probabilities (texts that are promised less than 6 times together as one)."""
    n, few = float(got.sum()), p * got.sum() < 6
    want, have = torch.cat([p[~few], p[few].sum()[None]]) * n, torch.cat([got[~few], got[few].sum()[None]])
    if float(want[-1]) < 1e-9:
        assert float(have[-1]) == 0, "a text the request rules out"
        want, have = want[:-1], have[:-1]
    free = want.numel() - 1
    return (float(((have - want) ** 2 / want).sum()) - free) / math.sqrt(2 * free)


def _apart(a, b):
    """... between two counts of as many texts."""
    both = a + b
    some = both >= 12
    return (float(((a - b)[some] ** 2 / both[some]).sum()) - int(some.sum()) + 1) / math.sqrt(2 * max(1, int(some.sum()) - 1))


ASKS = [(heat, k, p, 0.0) for heat in (0.6, 1.0) for k, p in ((OFF, 1.0), (3, 1.0), (OFF, 0.8), (3, 0.9))]


#: a drafter whose word hangs on the token in front as much as it can: behind the first token it is worth a row only if what follows is good, and that is so behind token 2 and not behind token 3
MOODY = (0.30, 0.45, 0.98, 0.03)


@pytest.mark.parametrize("together,moods", [(1, None), (2, None), (1, MOODY)], ids=["one", "two", "one, moody"])
@pytest.mark.parametrize("ask", ASKS, ids=lambda a: f"T{a[0]}-k{a[1] if a[1] != OFF else ''}-p{a[2]}")
def test_with_and_without_a_drafter(ask, together, moods):
    torch.manual_seed(1)
    lang = Language(3, ask, moods)
    texts, rounds, brought = drafted(lang, 0, together)
    got, want = _count(texts), lang.exact(0)
    assert abs(float(want.sum()) - 1.0) < 1e-9 and brought / rounds > (1.25 if moods is None else 1.02) * together       # (drafts do ride, and stand)
    assert abs(_far(got, want)) < 4.5
    plain = _count(alone(lang, 0))
    assert abs(_far(plain, want)) < 4.5 and abs(_apart(got, plain)) < 4.5


def _too_readily(logits, *a):
    """MUTANT: whatever p has at all is taken."""
    names, near = T.reference(logits, *a)
    at, x = a[5], a[6]
    fine = torch.stack([kept(l.double(), *(float(v[0]) if i != 1 else int(v[0]) for i, v in enumerate(a[:4])))[0] for l in logits]).gather(1, x[:, None])[:, 0] > 0
    return torch.where((at >= 0) & fine, x, names), near


def _out_of_all(logits, *a):
    """MUTANT: a draft that is turned down is replaced out of p, not out of what q leaves of it."""
    names, near = T.reference(logits, *a)
    n = len(logits)
    plain = T.reference(logits, *a[:4], torch.rand(2 * n, dtype=torch.float32), torch.full((n,), -1), *a[6:])[0]
    return torch.where((a[5] >= 0) & (names != a[6]), plain, names), near


@pytest.mark.parametrize("what", ["taken too readily", "replaced out of all of p", "a width out of the whole list"])
def test_a_rule_that_is_wrong_is_seen(what):
    torch.manual_seed(2)
    lang = Language(3, ASKS[4], MOODY if what.startswith("a width") else None)
    kw = {"taken too readily": dict(take=_too_readily), "replaced out of all of p": dict(take=_out_of_all), "a width out of the whole list": dict(grow=_from_all, copies=False)}[what]
    texts, _rounds, _brought = drafted(lang, 0, 1, **kw)
    assert _far(_count(texts), lang.exact(0)) > 10
