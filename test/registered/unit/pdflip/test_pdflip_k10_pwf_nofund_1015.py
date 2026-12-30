"""K10 PW-F (NF h16p 15.10., D TP0-2): the no-fund wedge.

7 queued, 0 running, every pass the group-D HOL head refused NO_TOKEN by the H105d cut
(``FORM-A-CUT LOAD-BACK ROOM ... evicted=0``) while the peel paid nothing (backup wall,
``ARENA-DROP freed=0`` x3366). PW-R flapped on a rank-local 2 s memo (TP0
payable=516288 TP1 payable=0), PW-W needed price > budget, H106 a host refusal.
PW-F counts the pass itself -- replicated inputs only -- and answers the current head W50.
Hermetic, no CUDA.
"""
import inspect
import types

from flliper.srt.pdflip import d_wall_head as dw


def _q():
    return [types.SimpleNamespace(rid="pdflip-10-51", full_untruncated_fill_ids=list(range(88705)),
                                  prefix_indices=list(range(2944))),
            types.SimpleNamespace(rid="pdflip-21-67", full_untruncated_fill_ids=[], prefix_indices=[])]


def _nf(s, head="pdflip-10-51", running_empty=True, admitted=0, limit=3):
    return dw.pick_nofund_head(sched=s, head_rid=head, waiting=_q(), running_empty=running_empty,
                               admitted_n=admitted, limit=limit)


def test_pwf_hands_the_head_back_after_n_no_fund_passes_and_starts_over():
    s = types.SimpleNamespace()
    assert _nf(s) is None and _nf(s) is None
    got = _nf(s)
    assert got is not None and got.rid == "pdflip-10-51"
    assert dw.device_need_rows(got) == 88705 - 2944
    assert _nf(s) is None


def test_pwf_a_rotating_head_still_counts_and_the_current_head_goes():
    """K10: the H105d head changed (10-51, 33-80, 33-81) -- the wedge is the pass, not one rid."""
    s = types.SimpleNamespace()
    assert _nf(s, head="pdflip-21-67") is None
    assert _nf(s, head="pdflip-10-51") is None
    assert _nf(s, head="pdflip-21-67").rid == "pdflip-21-67"


def test_pwf_h3_followers_do_not_reset_the_heads_count():
    """H3 (review 1111): small/cofit followers admitted (admitted>0) or running (running_empty=False)
    do NOT reset the head's no-fund count -- the head is still refused. The old reset-on-follower behavior
    meant W50 never fired under a steady tiny-follower inflow (the int9/int10 wedge)."""
    for kw in ({"admitted": 1}, {"running_empty": False}, {"admitted": 2, "running_empty": False}):
        s = types.SimpleNamespace()
        _nf(s)
        _nf(s)                                          # count 2
        assert _nf(s, **kw).rid == "pdflip-10-51", kw   # count 3 -> fires DESPITE the followers


def test_pwf_no_refused_head_or_reset_starts_over():
    s = types.SimpleNamespace()
    _nf(s)
    _nf(s)
    assert _nf(s, head=None) is None                    # no refused head -> reset
    assert _nf(s) is None and _nf(s) is None            # starts over (count 1, 2)
    assert _nf(s) is not None                           # count 3 fires
    s = types.SimpleNamespace()
    _nf(s)
    _nf(s)
    dw.reset_nofund(s)                                  # the head was admitted / left
    assert _nf(s) is None


def test_pwf_h3_steady_tiny_follower_inflow_still_fires_w50():
    """The wedge of int9/int10: every pass the head is refused AND a tiny follower is admitted (HOL overtake).
    With H3 the head's count still reaches N and W50 fires; the old reset-on-admit never fired."""
    s = types.SimpleNamespace()
    fired = None
    for _ in range(3):
        fired = _nf(s, admitted=1, running_empty=False)   # a follower admitted and running every pass
    assert fired is not None and fired.rid == "pdflip-10-51"


def test_pwf_zero_is_off(monkeypatch):
    monkeypatch.setenv("FLLIPER_PDFLIP_D_NOFUND_REROUTE_N", "0")
    s = types.SimpleNamespace()
    for _ in range(100):
        assert dw.pick_nofund_head(sched=s, head_rid="pdflip-10-51", waiting=_q(), running_empty=True,
                                   admitted_n=0) is None


class _FlappingTree:
    """Each rank's rank-local wall reading, as K10 measured it: TP0 payable=reported, TP1 0."""

    def __init__(self, payable):
        self.payable = payable

    def evictable_size(self):
        return 516288

    def payable_evictable_size(self):
        return self.payable


def test_pwf_every_rank_answers_the_same_head_in_the_same_pass():
    """Mutant 'rank-local counter' dies here: the ranks carry DIFFERENT tree readings (K10
    TP0 payable=516288, TP1 0, TP2 513280) -- the verdict must not read them."""
    ranks = [types.SimpleNamespace(tree_cache=_FlappingTree(p)) for p in (516288, 0, 513280)]
    verdicts = []
    for _pass in range(5):
        verdicts.append([getattr(_nf(r, limit=4), "rid", None) for r in ranks])
    assert all(len(set(v)) == 1 for v in verdicts), verdicts
    assert [v[0] for v in verdicts] == [None, None, None, "pdflip-10-51", None]


def test_pwf_wiring_after_pw_w_and_reset_on_every_other_pass():
    from flliper.srt.managers import scheduler as sch

    src = inspect.getsource(sch)
    i_w = src.index("_pdflip_d_wall_head.pick_structural_wedge_head(")
    i_f = src.index("_pdflip_d_wall_head.pick_nofund_head(")
    i_r = src.index("_pdflip_d_wall_head.reset_nofund(self)")
    i_a = src.index("self._pdflip_answer_x_refusals(_x_refused, _head_inputs, wall_rows=_wall_rows)")
    assert i_w < i_f < i_r < i_a
    assert "admitted_n=len(adder.can_run_list)" in src
