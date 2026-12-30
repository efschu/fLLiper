"""A 3080 waits for the host's relief files only when the host can make some (formhp_pf_relief.peer_has_work).

Every Mistral boot stood 33 s: no V100 seat, so the host attached no relief and made no shared file, and both 3080s waited their full 45 s for it
(29e490000e: "FORMHP-PFRELIEF not attached: no seat to relieve (... compact seats [])", "the host's shared files did not appear within 45 s",
no other line between).

Pinned: the peer's answer is the host's own rule over the same card table -- for the reference 3080s, for a slow-link V100 seat, for named seats, off and
malformed; the construct asks it before it builds the executor (whose attach is the wait). Mutant: a peer that does not ask."""

from __future__ import annotations

import inspect
from types import SimpleNamespace as NS

import pytest

from flliper.srt import formhp_construct as FC
from flliper.srt.layers.moe import formhp_pf_relief as PR
from flliper.srt.layers.moe import formhp_prefill_compact as PCM
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

R3080 = NS(name="RTX 3080", prefill_rows="", link_gbs=0.0)
V100_X4 = NS(name="V100", prefill_rows="", link_gbs=3.3)
V100_NAMED = NS(name="V100", prefill_rows="compact", link_gbs=13.3)


def _host_wants(cards, env):
    """What the host's _attach_pf_relief relieves: parse_seats over the compact seats in force."""
    try:
        return PR.parse_seats(env.get(PR.ENV), PCM.compact_seats(cards, env), env)
    except ValueError:
        return {}


@pytest.mark.parametrize("cards, env, want", [
    ([R3080, R3080], {}, False),                                      # the Mistral operation
    ([R3080, R3080, V100_X4], {}, True),                              # a V100 behind the slow link
    ([R3080, V100_NAMED], {}, True),
    ([R3080, V100_X4], {PCM.ENV: "off"}, False),
    ([R3080, R3080], {PR.ENV: "1=40"}, True),                          # a seat named by hand
    ([R3080, V100_X4], {PR.ENV: "0"}, False),
    ([R3080, V100_X4], {PR.ENV: "x=y"}, False),                        # malformed: the host attaches nothing
])
def test_the_peers_answer_is_the_hosts_rule(cards, env, want):
    assert PR.peer_has_work(cards, env) is want
    assert bool(_host_wants(cards, env)) is want


def test_the_construct_asks_before_it_builds_what_waits():
    src = inspect.getsource(FC)
    ask, build, wait = src.index("not _PR.peer_has_work(_pcards)"), src.index("_prt.pf_relief_peer = _PR.PfReliefPeer("), src.index("_rpx.attach_at_boot()")
    assert ask < build < wait
    assert 'getattr(_fl.prefill_runtime(parts.peer), "pf_relief_peer", None)' in src            # no executor -> nothing to attach -> no wait


def test_mutant_a_peer_that_does_not_ask_waits_out_its_time(tmp_path, monkeypatch):
    slept = []
    t = [0.0]
    monkeypatch.setattr(PR.time, "monotonic", lambda: t[0])
    monkeypatch.setattr(PR.time, "sleep", lambda s: (slept.append(s), t.__setitem__(0, t[0] + s)))
    p = PR.PfReliefPeer.__new__(PR.PfReliefPeer)
    p.table, p.card, p._failed, p._attach_fn, p.paths = None, 1, False, None, {"tab": str(tmp_path / "never"), "ring": str(tmp_path / "never2")}
    monkeypatch.delenv(PR.ENV_ATTACH_WAIT_S, raising=False)
    assert p.attach_at_boot() is False and sum(slept) >= 44.0                   # the 45 s
