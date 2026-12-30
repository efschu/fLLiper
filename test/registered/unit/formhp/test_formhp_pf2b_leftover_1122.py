# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-leftover-1122: the first refused RETURN of an episode names the tensors that still lie in the lent rows, and who holds them.

Z1B58 and Z1B59: after every PF2b episode the 3080a refused to take its lent layers back --
``FORMHP-PEER-ROWS tier=1 REFUSED (NACK) RETURN ...: the stage pool still holds 22 MiB (2 block(s))``, 960 and 2520 times; the 3080b never. The RoPE fill of
the ARM (moved out of the pool in (38)) was NOT it. A count names nobody: ``formhp_peer_rows.leftover_tensors`` looks at every live torch tensor once and
describes the ones whose storage lies in a pool range as ``shape dtype MiB <- holder``.

Pinned here, CPU only: a tensor inside a range is found once (views share a storage), one outside is not; the holder is named for an attribute, for a module
buffer and for a list; the scan never raises; one line per lend.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import logging

import pytest
import torch

from flliper.srt import formhp_peer_rows as PR


class _Stage:
    pass


def _rng(t):
    st = t.untyped_storage()
    return (int(st.data_ptr()), int(st.nbytes()))


def test_the_tensors_in_a_pool_range_are_found_with_their_holders():
    st = _Stage()
    st.kept_rows = torch.zeros(4, 8, dtype=torch.bfloat16)                 # an attribute of a stage object
    mod = torch.nn.Linear(2, 2)
    mod.register_buffer("cos_sin_cache", torch.zeros(16, 4))               # a module buffer
    bag = [torch.zeros(3, dtype=torch.int64)]                              # a list
    view = st.kept_rows[1:]                                                # a view: the same storage, named once
    other = torch.ones(5)                                                  # outside every range
    objs = [st.kept_rows, mod.cos_sin_cache, bag[0], view, other, "no tensor", 7]
    got = PR.leftover_tensors([_rng(st.kept_rows), _rng(mod.cos_sin_cache), _rng(bag[0])], objects=objs)
    assert len(got) == 3
    a = next(g for g in got if g.startswith("(4, 8) bfloat16"))
    b = next(g for g in got if g.startswith("(16, 4) float32"))
    c = next(g for g in got if g.startswith("(3,) int64"))
    assert "<- " in a and "_Stage.kept_rows" in a
    assert "Linear._buffers[cos_sin_cache]" in b
    assert "list(len 1)" in c
    one = PR.leftover_tensors([_rng(other)], objects=objs)
    assert len(one) == 1 and one[0].startswith("(5,) float32 0.0MiB <- ")
    assert PR.leftover_tensors([], objects=objs) == [] and PR.leftover_tensors([(1, 2)], objects=[object(), None]) == []


def test_the_cards_own_arena_is_not_a_leftover_and_the_largest_come_first():
    """(41) Z1B60: the scan listed twelve arena tensors ((135, 2) uint8, 354-362 MiB -- the lent rows are views into them) and cut the list. A storage larger
    than everything the pool holds live is no pool block. (42) Z1B61: sorted smallest first it listed 24 metadata tensors of a few bytes and was cut before the
    11-MiB blocks -- the largest come first."""
    arena = torch.zeros(4096, dtype=torch.uint8)                           # "the arena": larger than the pool's live bytes
    big = torch.zeros(300, dtype=torch.uint8)
    small = torch.zeros(100, dtype=torch.uint8)
    objs = [arena, small, big]
    rngs = [_rng(arena), _rng(big), _rng(small)]
    got = PR.leftover_tensors(rngs, objects=objs, max_bytes=400)
    assert len(got) == 2 and got[0].startswith("(300,) uint8") and got[1].startswith("(100,) uint8")
    assert PR.leftover_tensors(rngs, objects=objs)[0].startswith("(4096,) uint8")          # without the bound: all of them, largest first
    assert PR.leftover_tensors(rngs, limit=1, objects=objs, max_bytes=400) == [got[0], "..."]


def test_the_limit_and_a_scan_that_cannot_fail():
    ts = [torch.zeros(2) for _ in range(5)]
    got = PR.leftover_tensors([_rng(t) for t in ts], limit=3, objects=ts)
    assert len(got) == 4 and got[-1] == "..."
    assert PR.leftover_tensors("not ranges", objects=ts)[0].startswith("(scan failed: ")


@pytest.mark.parametrize("asked", ["", "0", "1"])
def test_the_search_for_the_holders_runs_on_request_only(monkeypatch, caplog, asked):
    """27.12.2026: a list of every object of the process can end another thread (gc_instrument.objects_tracked). The line with the figures stays, the names come when somebody asks."""
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_LEFTOVER_SCAN", asked) if asked else monkeypatch.delenv("FLLIPER_FORMHP_PF2B_LEFTOVER_SCAN", raising=False)
    for k, v in (("lends", 7), ("leftover_state", None), ("geo", {}), ("lent", {}), ("tier", 1), ("lib", None)):
        monkeypatch.setitem(PR._ST, k, v)
    looked = []
    monkeypatch.setattr(PR, "leftover_tensors", lambda *a, **k: looked.append(1) or ["(4096,) uint8 <- X.y"])
    with caplog.at_level(logging.WARNING):
        for _ in range(PR.LEFTOVER_STABLE_NACKS):
            PR._leftover_said(22 << 20)
    line = [r.getMessage() for r in caplog.records if "LEFTOVER after the episode" in r.getMessage()]
    assert len(line) == 1 and "22 MiB live" in line[0]
    assert (looked == [1] and "X.y" in line[0]) if asked == "1" else (looked == [] and "not looked for (FLLIPER_FORMHP_PF2B_LEFTOVER_SCAN=1" in line[0])


def test_the_scan_waits_until_the_live_figure_stands_still(monkeypatch, caplog):
    """(42) Z1B61: at the FIRST refused RETURN the stage was still being torn down (102 MiB live, the stage runner's metadata among the hits); what
    stays is what is there when the figure has stood for LEFTOVER_STABLE_NACKS refusals. One line per standing figure, at most three per lend."""
    for k, v in (("lends", 7), ("leftover_state", None), ("geo", {}), ("lent", {}), ("tier", 1), ("lib", None)):
        monkeypatch.setitem(PR._ST, k, v)
    N = PR.LEFTOVER_STABLE_NACKS
    lines = lambda: [r.getMessage() for r in caplog.records if "LEFTOVER after the episode" in r.getMessage()]
    with caplog.at_level(logging.WARNING):
        for _ in range(5):
            PR._leftover_said(102 << 20)                                   # the teardown is still running: the figure does not stand
        for _ in range(N - 1):
            PR._leftover_said(22 << 20)
        assert lines() == []
        PR._leftover_said(22 << 20)                                        # ... now it has stood N refusals
        assert len(lines()) == 1 and "22 MiB live" in lines()[0] and "tier=1" in lines()[0] and "largest first" in lines()[0]
        for _ in range(500):
            PR._leftover_said(22 << 20)                                    # the host asks thousands of times: one line for this figure
        assert len(lines()) == 1
        for live in (21, 20, 19):                                          # three more standing figures: two more lines, then silence
            for _ in range(N):
                PR._leftover_said(live << 20)
        assert len(lines()) == 3
    monkeypatch.setitem(PR._ST, "lends", 8)                                # the next episode counts for itself
    with caplog.at_level(logging.WARNING):
        for _ in range(N):
            PR._leftover_said(1 << 20)
    assert len(lines()) == 4


def test_the_stage_names_the_hand_overs_that_still_wait_for_their_credit():
    """(42) a sender's stream parked behind a credit wait never finishes; a payload recorded on it is never freed. At the stage's end every sender's queued
    waits are compared with the credit word: older than the use waited for = open."""
    import types

    from flliper.srt import formhp_pf2b_stagesvc as SV

    def word(v):
        return types.SimpleNamespace(view=torch.tensor(v, dtype=torch.int64))

    done = types.SimpleNamespace(_waits={1: (word(7), 7), 2: (word(9), 8)})                 # the credit is in (at or past the use)
    stuck = types.SimpleNamespace(_waits={3: (word(35), 37)})                                # use 37 waited for, the word stands at 35
    wrap = types.SimpleNamespace(_waits={4: (word(1), 0xFFFFFFFE)})                          # serial arithmetic: 1 is PAST 0xFFFFFFFE
    rcv = types.SimpleNamespace(_waits={5: (word(0), 99)})                                   # a receiver's entry is not a sender's wait
    wire = types.SimpleNamespace(cache={("hand", 2, "s"): done, ("kv", 2, "s"): stuck, ("aux", 2, "s"): wrap, ("state", 2, "r"): rcv})
    assert SV.StageWire.open_waits(wire) == ["kv2: credit at 35, waited for 37"]

