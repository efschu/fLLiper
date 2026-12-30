"""Review of desk/formhp-decodeown-1107 @ 64951fd7a (07.11.): M1 / M2 / N2 (before the image) and H1 / H2 / N1 (before B3 / B4 go live).

  M1  the retained-row top-up keeps its 64-round target, whatever the grant (bs3: 3240 slots, not 12456)
  M2  with requests waiting the grant stays at STOCK_FLOOR (the held stock lowers the admission's available_size)
  N2  the share cut is a bisection with the result of the linear walk
  H1  a switch seals ONLY the rows that left; a row still in the successor (finished after the compose / a joined request that finished at once) stays open
  H2  set_program_live reads the pending word before the running program (a switch landing between the reads is never missed)
  N1  the GL-5 key is the deferred prompt's length + head + tail: a shared system prompt no longer matches every waiting request
"""

from __future__ import annotations

import random
import types

import pytest

torch = pytest.importorskip("torch")

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=10, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

from flliper.srt.speculative import formhp_decodeown as fdo  # noqa: E402
from flliper.srt.speculative import formhp_df_run as dfr  # noqa: E402
from flliper.srt.speculative import formhp_round_run_sched as rs  # noqa: E402


@pytest.fixture(autouse=True)
def _fresh():
    fdo.reset_for_tests()
    fdo.DEFER["list"] = None
    yield
    fdo.reset_for_tests()
    fdo.DEFER["list"] = None


# -- M1 ------------------------------------------------------------------------------------------------------------------------------------
def test_m1_the_topup_target_is_the_64_round_depth_whatever_the_grant():
    block, lag = 16, 2
    for bs in (1, 3, 6):
        per = 2 * bs * block
        assert dfr.topup_target(per, 256, lag) == dfr.topup_target(per, 64, lag) == per * (64 + lag + 1)
        assert dfr.topup_target(per, 40, lag) == per * (40 + lag + 1)           # a shorter grant needs no more than its own depth
    per3 = 2 * 3 * block
    assert dfr.topup_target(per3, 256, lag) < per3 * (256 + lag + 1) / 3.5      # the deeper grant would have asked ~4x
    assert dfr.topup_target(per3, 256, lag, 3 * block) == per3 * 67 + 3 * block  # the lead start's own translate rides along


def test_m1_the_offer_uses_it(monkeypatch):
    src = open(dfr.__file__).read()
    assert "top_to=top_cap if _mapper_topup_on() else 0" in src and "top_cap = topup_target(" in src


# -- M2 ------------------------------------------------------------------------------------------------------------------------------------
def _lengths_world(monkeypatch):
    st = dfr.DfRun.__new__(dfr.DfRun)
    st.grant = 256
    st.reserve_fn = lambda block: 2 * block
    st.w = types.SimpleNamespace(model_runner=types.SimpleNamespace(req_to_token_pool=types.SimpleNamespace(req_to_token=torch.zeros(8, 1 << 20))))
    req = types.SimpleNamespace(kv_committed_len=1000, sampling_params=types.SimpleNamespace(max_new_tokens=None), origin_input_ids=[1] * 10)
    batch = types.SimpleNamespace(reqs=[req], token_to_kv_pool_allocator=types.SimpleNamespace(page_size=1))
    return st, batch


def test_m2_with_requests_waiting_the_grant_stays_at_the_stock_floor(monkeypatch):
    # formhp-kvfree-1110: the cap is a SWITCH now (FLLIPER_FORMHP_STOCK_FLOOR_WAITING, default off); this is the former rule, asked for
    monkeypatch.setenv("FLLIPER_FORMHP_STOCK_FLOOR_WAITING", "1")
    st, batch = _lengths_world(monkeypatch)
    fdo.set_demand(False)
    g_free = st._lengths(batch, 1, 8, 2, (1, True, 256, True, None))[0]
    fdo.set_demand(True)
    g_wait = st._lengths(batch, 1, 8, 2, (1, True, 256, True, None))[0]
    assert g_free == 256 and g_wait == dfr.STOCK_FLOOR == 64
    assert fdo.snapshot()["counts"].get("stock_floor_waiting") == 1
    fdo.set_demand(False)


def test_m2_default_the_grant_is_not_capped_while_requests_wait(monkeypatch):
    """formhp-kvfree-1110: the RUN ends per EVENT, not on a round count; the room the held stock takes is kept free by FORMHP-KVFREE."""
    monkeypatch.delenv("FLLIPER_FORMHP_STOCK_FLOOR_WAITING", raising=False)
    st, batch = _lengths_world(monkeypatch)
    fdo.set_demand(True)
    try:
        assert st._lengths(batch, 1, 8, 2, (1, True, 256, True, None))[0] == 256
        assert not fdo.snapshot()["counts"].get("stock_floor_waiting")
    finally:
        fdo.set_demand(False)


def test_m2_the_scheduler_sets_the_demand_flag_before_the_offer():
    src = open(rs.__file__).read()
    assert "_dod.set_demand(bool(getattr(sched, \"waiting_queue\", None)))" in src
    assert src.index("_dod.set_demand(") < src.index("offer = st.worker.cxxrun_offer(batch)")


# -- N2 ------------------------------------------------------------------------------------------------------------------------------------
def test_n2_the_bisection_equals_the_linear_walk():
    rng = random.Random(7)
    for _ in range(200):
        n = rng.randint(1, 6)
        cur = [rng.randint(0, 5000) for _ in range(n)]
        comm = [rng.randint(0, 5000) for _ in range(n)]
        page, rd, lag, block = rng.choice([1, 16, 64]), rng.randint(8, 40), 2, 8
        pay = rng.randint(1000, 400000)
        share = int(pay * 0.25)
        reqs = [types.SimpleNamespace(kv_allocated_len=cur[i], kv_committed_len=min(comm[i], cur[i]) if rng.random() < .5 else comm[i]) for i in range(n)]
        alloc = types.SimpleNamespace(page_size=page)
        batch = types.SimpleNamespace(reqs=reqs, token_to_kv_pool_allocator=alloc)

        def cost(g):
            tot = 0
            for r in reqs:
                c0 = int(r.kv_allocated_len)
                nxt = max(c0, (int(r.kv_committed_len) + rd + (g + lag) * block + page - 1) // page * page)
                tot += nxt - c0
            return tot

        grant = rng.randint(65, 256)
        if cost(grant) <= share:
            want = grant
        else:
            want = dfr.STOCK_FLOOR
            for g in range(grant - 1, dfr.STOCK_FLOOR - 1, -1):
                if cost(g) <= share:
                    want = g
                    break
        import flliper.srt.mem_cache.common as common

        orig = getattr(common, "payable_size", None)
        common.payable_size = lambda a, _p=pay: _p
        try:
            st = dfr.DfRun.__new__(dfr.DfRun)
            assert st._kv_share_grant(batch, block, lag, rd, grant) == want
        finally:
            if orig is not None:
                common.payable_size = orig


# -- H1 ------------------------------------------------------------------------------------------------------------------------------------
class R:
    def __init__(self, rid):
        self.rid, self.origin_input_ids = rid, [rid] * 100

    def finished(self):
        return False


def _leave_stub(rel, comps_batches, plan):
    st = rs.SchedRun.__new__(rs.SchedRun)
    st.rel, st.plan, st.leave_on = rel, plan, True
    st.comps = [(10, comps_batches[0])]
    st.n_comps_seen, st.dead, st.leaves, st.joins = 0, {}, 0, 0
    st.batch = comps_batches[0]
    st.leave_refused = {}
    drv = types.SimpleNamespace(comps=[(20, 2)], consumed=types.SimpleNamespace(value=40), retire=lambda i: None, request=lambda *a, **k: None)
    return st, drv


def test_h1_a_switch_seals_only_the_rows_that_left_a_survivor_that_finished_after_the_compose_stays_open():
    old = types.SimpleNamespace(reqs=[R(0), R(1), R(2)])
    a, b, c = old.reqs                                  # b finished BEFORE the compose (leaves); c finished AFTER it and is still in the successor
    plan = types.SimpleNamespace(batch=types.SimpleNamespace(reqs=[a, c]), left=[b], joined=[], rows=2, pid=1, keep=[])
    ran = []
    rel = fdo.ReleaseList(covers=None)
    rel.add(b, lambda: ran.append("b"))
    rel.add(c, lambda: ran.append("c"))
    st, drv = _leave_stub(rel, [old], plan)
    rs._leave_step(None, st, drv)
    assert st.plan is None and st.leaves == 1
    sealed = {it[0].rid: it[2] for it in rel.items}
    assert sealed[2] is None                            # c's row computes on in the successor: its last round is not S - 1
    rel.due(100)
    assert ran == ["b"] and [it[0].rid for it in rel.items] == [2]
    assert rel.flush_all() == 1 and ran == ["b", "c"]  # the RUN's end (seal + flush) releases it


def test_h1_a_joined_request_that_finished_before_the_registration_is_in_the_releases_scope():
    old = types.SimpleNamespace(reqs=[R(0), R(1)])
    joined = R(5)
    plan = types.SimpleNamespace(batch=types.SimpleNamespace(reqs=[old.reqs[0], joined]), left=[old.reqs[1]], joined=[joined], rows=2, pid=1, keep=[])
    st = rs.SchedRun.__new__(rs.SchedRun)
    st.comps, st.plan = [(10, old)], plan
    live = rs._st_live(st)
    assert id(joined) in live and id(old.reqs[1]) in live          # covers() sees the composed successor, so the finish is deferred (not released inline)


# -- H2 ------------------------------------------------------------------------------------------------------------------------------------
def test_h2_set_program_live_reads_the_pending_word_before_the_running_program():
    import os
    from flliper.srt.speculative import formhp_round_loop as rl

    src = open(os.path.join(os.path.dirname(rl.__file__), "..", "layers", "moe", "formhp_csrc", "formhp_round_loop.cpp")).read()
    i = src.index("int formhp_rl_set_program_live")
    body = src[i:i + 1400]
    assert body.index("sw_pid1.load") < body.index("cur_prog.load")


# -- N1 ------------------------------------------------------------------------------------------------------------------------------------
def test_n1_a_shared_system_prompt_no_longer_matches_every_waiting_request_the_deferred_prompt_as_prefix_does():
    system = list(range(500, 600))                      # 100 tokens every agent shares
    deferred = types.SimpleNamespace(origin_input_ids=system + [1] * 300)
    rel = fdo.ReleaseList(covers=None)
    rel.add(deferred, lambda: None)
    other_agent = types.SimpleNamespace(origin_input_ids=system + [2] * 50)                       # same system prompt, different conversation
    follow_up = types.SimpleNamespace(origin_input_ids=system + [1] * 300 + [9, 9, 9])            # the next turn of the deferred conversation
    shorter = types.SimpleNamespace(origin_input_ids=system + [1] * 10)
    assert rel.matches([other_agent]) is False and rel.matches([shorter]) is False
    assert rel.matches([other_agent, follow_up]) is True
    assert rel.matches([]) is False
