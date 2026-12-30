# SPDX-License-Identifier: Apache-2.0
"""formhp-einecode (review H-a on 8e9b42e8cd, 12.11.): the EAGER prefill pass (``V100Peer._partial``) reads a PASS-OWN copy of its layer's row.

The eager pass can run on another stream than the round stream (the stage thread's) while a publish (``_sync_g2l`` / the arena's free hook) rewrites ``g2l_pf`` in place on the round stream:
a row read between two such writes is a silent wrong answer. Fix: the pass copies ITS layer's row, derived from the slot table at that moment (``_pf_row``), into a static pass-own buffer
on the CALLING stream and reads that; nothing is queued on the round stream (an armed idle wait there would block it).
Pinned (CPU): the pass reads the pass buffer, not ``g2l_pf``; a later in-place rewrite of ``g2l_pf`` changes nothing the pass saw; the row is the slot table's at the pass start; the library's
own ``g2l`` is restored; a stub without the buffer keeps the in-place view. MUTANT: reading ``g2l_pf`` directly goes red."""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

import os
import types

import numpy as np
import pytest
import torch

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt.layers.moe import formhp_v100_peer as VP  # noqa: E402


def _peer(rows_seen):
    lib = types.SimpleNamespace(g2l=torch.full((2, 8), -1, dtype=torch.int32), li={0: 0, 1: 1}, experts={0: [], 1: []})
    seen = rows_seen

    def partial(layer, h, ids, w):
        seen.append(lib.g2l[lib.li[layer]].clone())      # what the pass READS, at the call
        return "out"

    lib.partial = partial
    ing = types.SimpleNamespace(state={0: np.array([1, 0, 2]), 1: np.array([0, 0, 0])}, owner={0: np.array([3, -1, 5]), 1: np.array([-1, -1, -1])})
    tier_of = np.full((2, 8), 9, dtype=np.int64)
    tier_of[0, 3] = 4
    tier_of[0, 5] = 4
    me = types.SimpleNamespace(lib=lib, ing=ing, tier_of=tier_of, pf_tiers=(4,), g2l_pf=torch.full_like(lib.g2l, 7), g2l_pass=torch.full_like(lib.g2l, -1), dev=torch.device("cpu"), tier=1)
    me._pf_row = lambda L: VP.V100Peer._pf_row(me, L)
    return me


def test_the_eager_pass_reads_its_own_copy_of_the_row_never_the_in_place_view():
    seen = []
    me = _peer(seen)
    out = VP.V100Peer._partial(me, 0, None, None, None, True)
    assert out == "out" and len(seen) == 1
    assert seen[0].tolist() == [-1, -1, -1, 0, -1, 2, -1, -1]                   # slots 0 and 2 are held; their experts 3 / 5 sit in the mirrored tier 4 -> the pass row names them
    assert not bool((seen[0] == 7).any())                                         # the in-place view (all 7 here) was NOT what the pass read
    me.g2l_pf.fill_(3)                                                           # a publish rewrites the view afterwards ...
    assert seen[0].tolist() == [-1, -1, -1, 0, -1, 2, -1, -1]                    # ... what the pass saw is its own
    assert me.lib.g2l.tolist() == [[-1] * 8, [-1] * 8]                           # the library's own (decode) g2l is back as it was


def test_a_stub_without_the_pass_buffer_keeps_the_in_place_view():
    seen = []
    me = _peer(seen)
    me.g2l_pass = None
    VP.V100Peer._partial(me, 0, None, None, None, True)
    assert bool((seen[0] == 7).all())


def test_mutant_the_pass_reads_the_in_place_view_is_red():
    seen = []
    me = _peer(seen)
    src_pb = me.g2l_pass
    me.g2l_pass = None                                                            # the mutant = the old code path (no pass copy)
    VP.V100Peer._partial(me, 0, None, None, None, True)
    with pytest.raises(AssertionError):
        assert not bool((seen[0] == 7).any())
    del src_pb
