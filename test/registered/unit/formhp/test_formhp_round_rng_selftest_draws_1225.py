"""FORMHP-ROUND-RNG: one unlucky draw does not end a start, a source that is off still fails (CPU, the kernel replaced by torch)."""

import pytest
import torch

from flliper.srt.speculative import formhp_round_rng as R


class _Source:
    """The source's surface, its numbers from ``draw(word, shape)``."""

    def __init__(self, draw):
        self.device, self.seed, self.draw = torch.device("cpu"), 1, draw
        self.counter = torch.zeros(1, dtype=torch.int64)
        self.words = []

    def rand(self, *shape):
        word = int(self.counter.item())
        self.counter += 1
        if shape == (1 << 18,):
            self.words.append(word)
        return self.draw(word, shape)

    def save(self):
        return self.counter.clone()

    def restore(self, saved):
        self.counter.copy_(saved)


def _sound(word, shape):
    return torch.rand(shape, generator=torch.Generator().manual_seed(1000 + word))


def _bent(word, shape):
    return _sound(word, shape) ** 1.02


def _unlucky(times):
    big = {"n": 0}

    def draw(word, shape):
        if shape != (1 << 18,):
            return _sound(word, shape)
        big["n"] += 1
        return (_bent if big["n"] <= times else _sound)(word, shape)

    return draw


def test_the_bent_source_is_one_the_bound_catches():
    assert not R._statistics(_bent(3, (1 << 18,)))[0]
    assert R._statistics(_sound(3, (1 << 18,)))[0]


@pytest.mark.parametrize("times", [0, 1, 2])
def test_a_miss_by_chance_is_drawn_anew(times):
    src = _Source(_unlucky(times))
    ok, why = R.selftest(src)
    assert ok, why
    assert ("missed by chance" in why) == (times > 0)
    assert len(src.words) == times + 1 and len(set(src.words)) == times + 1  # another counter word each time
    assert int(src.counter.item()) == 0


def test_a_source_that_is_off_fails_every_draw():
    src = _Source(lambda w, s: _bent(w, s) if s == (1 << 18,) else _sound(w, s))
    ok, why = R.selftest(src)
    assert not ok and "statistics off in 3 of 3" in why
    assert len(src.words) == R.STAT_DRAWS


def test_a_value_outside_the_range_is_not_drawn_anew():
    def draw(word, shape):
        x = _sound(word, shape)
        if shape == (1 << 18,):
            x[7] = 1.0
        return x

    src = _Source(draw)
    ok, why = R.selftest(src)
    assert not ok and "outside" in why and len(src.words) == 1
