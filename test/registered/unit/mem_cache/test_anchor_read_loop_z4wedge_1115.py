# SPDX-License-Identifier: Apache-2.0
"""Z4 admission wedge 15.11. (boot 28fba5e798, D-Log Z.179146 ff.): three long requests held for hours by the anchor read flow
(``ANCHOR-ASYNC read n=262144 ... ok=262114``, ``loop_skips(prefetch_pending=3(first=195aee5e...))``, py-spy MainThread in
``_pdflip_aor_fallback -> _s90b_device_attach -> load_to_device_per_layer`` on every scheduler pass).

THE LOOP: the flow resumes at the match end depth (kmd, a branch point that never had an anchor: S109R ``branch_point_never_anchored``) and
falls back to the shallower L3-secured anchor (the candidate). The candidate's device attach is async: the copy is issued, a pending attach
(``req._aor_attach``, told = candidate depth) is parked. The NEXT pass resumes the flow at kmd first: ``_s90b_device_attach(kmd)`` found the
pending attach of ANOTHER depth and abandoned it (``_aor_attach_abandon`` -> ``_aor_forget_tried`` voids the candidate's memo) BEFORE its own
``told in tried`` early return -- so the fallback read the candidate again, copied again, and was abandoned again by the next pass. The commit
never happens, the request stays held (``check_prefetch_progress`` False) and the admission skips it forever.

Rides the S90b/B2-2 fixture (the real UnifiedRadixCache over stub nodes): n1 = the L3-secured candidate (depth D_TOLD), n2 = the match end
(depth D_DEV, no anchor anywhere)."""
from __future__ import annotations

import time

import pytest
import torch

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(__file__)

from flliper.srt.environ import envs
from flliper.srt.mem_cache import anchor_async_read as aar
from flliper.srt.mem_cache.hicache_storage import PoolName
from flliper.srt.mem_cache.unified_cache_components.tree_component import ComponentType
from flliper.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from flliper.srt.pdflip import host_only_spill as HOS

import test_anchor_attach_async_linec_1112 as AA
import test_nf_rc29_s109c_anchor_reread_s109r_1021 as S109R

S90B = S109R.S90B
MAMBA = ComponentType.MAMBA
fake_cuda = AA.fake_cuda


class _KeyedBackend(S90B._Backend):
    """The store holds the candidate's anchor (n19200) only; the match end (n47808, a branch point) has none."""

    def batch_get_v2(self, transfers):
        t = transfers[0]
        self.calls.append((t.name, list(t.keys)))
        ok = list(t.keys) == ["n19200-last"]
        if ok:
            t.host_indices[0] = self.slot
        return {PoolName.MAMBA: [ok]}


def _world(monkeypatch):
    be = _KeyedBackend()
    t, n1, n2, hp, dev = S90B._ftree(monkeypatch, be)       # both nodes: device KV, no host copy, no state
    n1.pdflip_anchor_secured = True                          # the candidate: L3-secured, the fallback's only candidate
    monkeypatch.setattr(UnifiedRadixCache, "_pdflip_anchor_secured_holds", lambda self, node: True)
    monkeypatch.setattr(HOS, "form_a_host", lambda cache: True)
    t.ongoing_prefetch = {}
    t.__dict__["_aor_async_armed"] = True
    t._pdflip_mamba_pool = lambda: type("P", (), {"anchor_held": lambda s, h: False})()
    t.cache_controller.load_stream = AA._FakeStream()
    t.cache_controller._load_fence_streams = lambda: ()
    monkeypatch.setattr(UnifiedRadixCache, "_aor_attach_async_ok", staticmethod(lambda self, cc, site: True))
    return t, n1, n2, be, hp


def _req(rid):
    return S109R._req(rid=rid, key_match_depth=S90B.D_DEV, state_anchor_depth=0, full_untruncated_fill_ids=S90B.TOKENS)


def _drain(t, reqs, evs, passes):
    """``passes`` drain passes over the waiting requests; the load stream's copies finish at once (every event done)."""
    held = {}
    for _ in range(passes):
        for e in evs:
            e.done = True
        t.pdflip_aor_begin_pass()
        for r in reqs:
            t.pdflip_aor_prestart(r)
        held = {r.rid: (t.check_prefetch_progress(r.rid) is False) for r in reqs}
        time.sleep(0.003)    # the read thread
    return held


def test_the_fallback_attach_of_a_shallower_anchor_commits_and_the_request_is_released(monkeypatch, fake_cuda):
    """RED on 28fba5e798: the candidate's pending attach is abandoned by the next pass's kmd step -- the anchor is read and copied again every
    pass (be.calls grows with the passes), nothing is ever committed, the request stays held."""
    t, n1, n2, be, hp = _world(monkeypatch)
    req = _req("pdflip-z4-1")
    with envs.FLLIPER_PDFLIP_ANCHOR_ONLY_READ.override(True):
        held = _drain(t, [req], fake_cuda, 60)
    reads = [c for c in be.calls if c[1] == ["n19200-last"]]
    assert len(reads) <= 2, f"the candidate anchor was read {len(reads)} times in 60 passes (a loop)"
    assert n1.component_data[MAMBA].value is not None, "the shallower anchor was never committed to the node"
    assert held[req.rid] is False, "the request is still held by the anchor read flow"


def test_three_waiting_requests_are_all_released(monkeypatch, fake_cuda):
    """The wedge had three requests (195aee5e, 43356bf5, 4cc447e1) on the same path: none may stay held."""
    t, n1, n2, be, hp = _world(monkeypatch)
    reqs = [_req(f"pdflip-z4-{i}") for i in range(3)]
    with envs.FLLIPER_PDFLIP_ANCHOR_ONLY_READ.override(True):
        held = _drain(t, reqs, fake_cuda, 80)
    reads = [c for c in be.calls if c[1] == ["n19200-last"]]
    assert len(reads) <= 6, f"{len(reads)} reads of one anchor for three requests in 80 passes"
    assert not any(held.values()), held


def test_a_flow_that_keeps_restarting_is_capped_and_the_request_goes_on_without_the_anchor(monkeypatch, fake_cuda):
    """Whatever restarts a flow (any future path that voids the per-depth memo): per request at most FLOW_MAX_READS blob reads, then the flow is
    given up -- no hold, no more reads (``ANCHOR-FLOW-CAP``)."""
    t, n1, n2, be, hp = _world(monkeypatch)
    req = _req("pdflip-z4-cap")
    monkeypatch.setenv("FLLIPER_PDFLIP_ANCHOR_FLOW_MAX_READS", "3")
    with envs.FLLIPER_PDFLIP_ANCHOR_ONLY_READ.override(True):
        for _ in range(40):
            t.pdflip_aor_begin_pass()
            t.pdflip_aor_prestart(req)
            time.sleep(0.003)
            # a restart from scratch each pass: the memo and the job of the last pass are void (what the abandon did)
            for k in ("_aor_jobs", "_aor_flow", "_aor_missed", "_aor_stop", "_pdflip_aor_tried", "_pdflip_aor_tried_at", "_pdflip_s90b_tried_at", "_aor_attach"):
                req.__dict__.pop(k, None)
            t.__dict__.pop("_aor_pending", None)
    assert len(be.calls) <= 3 + 1, f"{len(be.calls)} blob reads for one request with a cap of 3"
    t.pdflip_aor_begin_pass()
    t.pdflip_aor_prestart(req)
    assert t.check_prefetch_progress(req.rid) is True, "a capped request must not be held"


def test_a_pending_attach_whose_copy_never_finishes_is_given_up_after_the_timeout(monkeypatch, fake_cuda):
    t, n1, n2, be, hp = _world(monkeypatch)
    req = _req("pdflip-z4-stuck")
    monkeypatch.setenv("FLLIPER_PDFLIP_ANCHOR_ATTACH_TIMEOUT_S", "0.05")
    with envs.FLLIPER_PDFLIP_ANCHOR_ONLY_READ.override(True):
        for _ in range(30):         # the events are never done
            t.pdflip_aor_begin_pass()
            t.pdflip_aor_prestart(req)
            time.sleep(0.01)
        t.pdflip_aor_begin_pass()
        t.pdflip_aor_prestart(req)
    assert t.check_prefetch_progress(req.rid) is True, "a copy that never finishes must not hold the request forever"
