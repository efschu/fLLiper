"""formhp-central-1118 s: _ra_intersect_bytes as a merge walk -- the same sum as the old n x m double loop."""
import os
import random

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt import formhp_kv_elastic as KE  # noqa: E402


def _brute(a, b):
    tot = 0
    for alo, ahi in a:
        for blo, bhi in b:
            lo, hi = max(alo, blo), min(ahi, bhi)
            if hi > lo:
                tot += hi - lo
    return tot


def _ranges(rng, n, span):
    cuts = sorted(rng.sample(range(span), 2 * n))
    return [(cuts[2 * i], cuts[2 * i + 1]) for i in range(n)]


def test_merge_walk_equals_the_double_loop():
    rng = random.Random(1118)
    for _ in range(500):
        a = _ranges(rng, rng.randint(0, 12), 400)
        b = _ranges(rng, rng.randint(0, 12), 400)
        assert KE._ra_intersect_bytes(a, b) == _brute(a, b)


def test_edges_and_unsorted_input():
    assert KE._ra_intersect_bytes([], [(0, 10)]) == 0
    assert KE._ra_intersect_bytes([(0, 10)], [(10, 20)]) == 0          # touching, no overlap
    assert KE._ra_intersect_bytes([(0, 10)], [(0, 10)]) == 10
    assert KE._ra_intersect_bytes([(20, 30), (0, 10)], [(5, 25)]) == 10   # unsorted input is sorted first
    assert KE._ra_intersect_bytes([(0, 100)], [(10, 20), (30, 40), (90, 120)]) == 30
