"""L3KEEP-1028: the decode-time background publish runs while the waiting queue is HELD.

Metal (formb137/formb138, D TP0): every ``Decode batch`` line (146/79) carried ``#queue-req`` > 0 -- agents waited on
``D-ADMIT-REFUSED res=NO_TOKEN`` -- so ``bg_gate`` answered "waiting" on every tick: 0 ``PDFLIP-PUBLISH-SWEEP-BG``
lines, and the turn-end chains the full arena had refused (``S108 TURN-END-DEFER why=arena_claim``,
``deferred_open=63/35``) stayed device-only until the stop. A pure-decode last batch beside a waiting queue means the
admission took nothing; the gate opens then. A last batch that admitted (extend) keeps the old "waiting".
"""

import types

import pytest

from flliper.srt.managers import pdflip_flush_nonblock as nb


@pytest.fixture(autouse=True)
def _armed(monkeypatch):
    monkeypatch.setenv("FLLIPER_PDFLIP_GROUP", "D")
    monkeypatch.delenv("FLLIPER_PDFLIP_PUBLISH_SWEEP_BG", raising=False)
    monkeypatch.delenv("FLLIPER_PDFLIP_DUAL_LAYOUT", raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP", "1")


class _Batch:
    def __init__(self, n=1):
        self.reqs = [object()] * n

    def is_empty(self):
        return not self.reqs


class _Tree:
    def __init__(self):
        self.calls = []

    def publish_unbacked_sweep(self, max_issue=64, **kw):
        self.calls.append((max_issue, kw))
        return {"unbacked": 3, "issued": 1}


def _fm(decode):
    return types.SimpleNamespace(is_decode=lambda: decode)


def _sched(last=None, waiting=6):
    return types.SimpleNamespace(
        tp_rank=0, ps=types.SimpleNamespace(tp_rank=0), enable_hierarchical_cache=True, tree_cache=_Tree(),
        running_batch=_Batch(2), waiting_queue=[object()] * waiting, chunked_req=None, anchor_tails=None,
        pdflip_dormant=False, _engine_paused=False, forward_ct=64,
        last_batch=None if last is None else types.SimpleNamespace(forward_mode=_fm(last == "decode")))


def test_held_queue_behind_a_decode_batch_opens_the_gate():
    s = _sched(last="decode")
    assert nb.bg_gate(s) is None
    assert nb.bg_publish_tick(s) is not None
    assert s.tree_cache.calls == [(1, {"background": True, "bg_max_tokens": 8192})]


@pytest.mark.parametrize("last", ["extend", None])
def test_an_admitting_or_unknown_last_batch_keeps_waiting(last):
    s = _sched(last=last)
    assert nb.bg_gate(s) == "waiting"
    assert nb.bg_publish_tick(s) is None and s.tree_cache.calls == []


def test_a_raising_forward_mode_never_raises_and_keeps_waiting():
    s = _sched(last="decode")
    s.last_batch.forward_mode = types.SimpleNamespace(is_decode=lambda: 1 / 0)
    assert nb.bg_gate(s) == "waiting"


def test_outside_form_b_the_old_gate_stands(monkeypatch):
    """Review f1e921b0a: the 27B flip forms (no FLLIPER_FORMHP) keep "waiting" -- their D queue beside a decode
    batch is the T_halb set collecting, and the flip's flush is their backstop."""
    monkeypatch.delenv("FLLIPER_FORMHP", raising=False)
    s = _sched(last="decode")
    assert nb.bg_gate(s) == "waiting"
    assert nb.bg_publish_tick(s) is None and s.tree_cache.calls == []
