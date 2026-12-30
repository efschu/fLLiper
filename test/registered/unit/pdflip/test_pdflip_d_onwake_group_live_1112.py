"""12.11. (review re-check of d515504d16, same class as N1): ``on_wake`` picked the KV stage from THIS rank's allocator freelist (``max_live_page``) and engaged
the cap from it with no collective -- two ranks with different live pages could pick different stages and engage different caps (different ``available_size``,
a collective hang). The live pages are now the group MAX (one ``_pdflip_group_min_ints`` of the negated value at this replicated point)."""

import os
import sys
import types

from flliper.test.test_utils import CustomTestCase  # noqa: F401

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_pdflip_d_kv_stage_runtime_251c as RT  # noqa: E402


def _wake(live_of_peer, record):
    from flliper.srt.environ import envs
    from flliper.srt.pdflip import d_seat_vram as dsv

    tms = RT.FakeTms()
    with RT._armed(tms, tokens="32,64,128,192", rows=40), envs.FLLIPER_PDFLIP_D_KV_STAGE_BY_DEMAND.override(True):
        r = RT._rank(tms)
        for p in list(tms.allocs):
            tms.pause(p)
        if live_of_peer is not None:
            def gmin(vals):
                record.append(list(vals))
                return [min(int(v), -int(live_of_peer)) for v in vals]

            r.sched._pdflip_group_min_ints = gmin
        dsv.on_wake(r.sched, types.SimpleNamespace(epoch="e1"), None)
        for c in r.caches:
            for buf in c._resident.values():
                tms.resume(buf.data_ptr())
        kv = types.SimpleNamespace(epoch="e1", handoff_n=2, parked_n=0, phase_kv_tokens=50)
        st = dsv.on_wake(r.sched, kv, RT._seats(2))
        return st, r


def test_the_wake_stage_is_chosen_from_the_groups_live_pages_not_this_ranks():
    st, r = _wake(None, [])
    assert (st.stage, st.stage_tokens) == (1, 64), "alone: the known tokens choose S1 as before"
    rec = []
    st2, r2 = _wake(100, rec)                      # a peer holds pages up to 100: the stage must hold them too
    assert rec and all(v == [0] for v in rec), rec  # this rank holds none: it offers -0 (the MAX direction is the MIN of the negated)
    assert st2.stage_tokens >= 100 and st2.stage > st.stage, (st2.stage, st2.stage_tokens)
    assert r2.kv_alloc.available_size() == st2.stage_tokens, "the cap this rank engaged is the stage the GROUP needs"
