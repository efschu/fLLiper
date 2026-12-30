"""nemochonk-422b-1223: the prefill relief stands aside when the record ring cannot hold one wave."""
from collections import Counter
from types import SimpleNamespace as NS

from flliper.srt import formhp_construct as FC
from flliper.srt.layers.moe import formhp_pf_relief as PR


def _r(n):
    r = object.__new__(PR.PfRelief)
    r.store, r.enabled, r.min_chunks, r.stats = NS(n_slots=n) if n else NS(), True, 2, {"small_skipped": 0}
    r._mc_env, r._limit_of = None, ()    # (the switch file named no numbers of its own)
    r._skip = -1                         # (no pass is too narrow by its rows)
    r.poll_control = lambda: None
    r.promise_nothing()
    r._pass, r.not_open, r.n_layers, r._staged = (-1, 0, 0, Counter()), Counter(), 48, None
    return r


def test_a_ring_below_one_wave_relieves_nothing():
    r = _r(96)
    assert not r.ring_serves() and r.open(1, 0, 4, None, None, ()) is None and r.open(1, 1, 4, None, None, ()) is None
    assert r.stats["small_skipped"] == 0 and r.not_open == {"ring_below_a_wave": 2}      # (main-1224: asked with the pass's switches, at its first window, and counted by name)
    assert _r(PR.WAVE_DEFAULT).ring_serves() and _r(0).ring_serves()


def test_the_v100_seats_are_found_by_their_kernel():
    from flliper.srt import formhp_topology as T

    cards = [NS(kernel="marlin"), NS(kernel="marlin"), NS(kernel=T.KERNEL_SM70_NVFP4_FP16)]
    v = FC.sm70_tiers(cards)
    assert frozenset(1 + s for s in range(3) if int(FC.peer_tier(s)) in v) == {3}
