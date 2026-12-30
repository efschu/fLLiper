"""formhp-vramdiff-1028 -- the prefill wavefront's range 0 runs on the calling thread; the pool and its booking are K - 1 children.

formb145 (bd5bc7a8a) against the LANG best formb129 (b23e310d5), both TP0 on the 5090:
  FORMHP-POOL-BUDGET 28385 -> 28033 MiB: the new post-pool item "prefill wavefront cuBLAS handles + workspaces" 352 MiB
  (4 children x (56 + 32), formhp-cublaswf-1028) -> boot KV stage 95424 -> 68736 tokens -> every grow paid the difference from host
  expert rows: host_slots 5396 vs 5252 at 131072 and 2468 vs 2324 at 524288 (144 rows = 3 ladder levels, ~380 MiB).
The calling thread only waited in Wavefront.run while its own cuBLAS handle + workspace for that stream sat idle (the ranges run
strictly one at a time on one stream), so range 0 runs there now and one child (75.9 MiB measured, 88 booked) comes back.
"""

from __future__ import annotations

import threading

import pytest

from flliper.srt import formhp_pf_overlap as pfo
from flliper.srt import formhp_plan as fp
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="stage-a-test-cpu")


@pytest.fixture
def pool(monkeypatch):
    # formhp-greenwf-1101: the booking / prewarm of the child-THREAD baton (FLLIPER_FORMHP_PF_GREENLET=0); the greenlet baton books 0
    monkeypatch.setattr(pfo, "greenlet_baton", lambda: False)
    p = pfo.ChildPool()
    monkeypatch.setattr(pfo, "_CHILD_POOL", p)
    calls = []
    lock = threading.Lock()

    def fake_prewarm(device, stream):
        with lock:
            calls.append((threading.get_ident(), device, stream))
        return {"ws_mib": 28.4, "drv_mib": 47.5, "ms": 0.1}

    monkeypatch.setattr(pfo, "_prewarm_thread", fake_prewarm)
    for v in ("FLLIPER_FORMHP_PF_OVERLAP", "FLLIPER_FORMHP_PF_OVERLAP_RANGES", "CUBLAS_WORKSPACE_CONFIG",
              "TORCH_CUBLASLT_UNIFIED_WORKSPACE", "CUBLASLT_WORKSPACE_SIZE"):
        monkeypatch.delenv(v, raising=False)
    pfo.note_measured_child_mib(None)
    p.calls = calls
    yield p
    pfo.note_measured_child_mib(None)
    for w in list(p._workers):
        w.stop()


def _wf(k):
    cuts = list(range(2, 2 * k, 2))
    return pfo.Wavefront(2 * k, cuts if len(cuts) > 1 else cuts[0])


def test_formb145_booking_is_k_minus_one_children(pool):
    # 4 ranges at most (auto ceiling): 3 children x (56 raw + 32 workspace) = 264 MiB, not 352
    assert pfo.max_ranges() == 4 and pfo.max_children() == 3
    assert pfo.cublas_booking_mib() == 3 * (56 + 32) == 264
    assert fp.host_post_pool_items_mib()[fp.PF_WAVEFRONT_CUBLAS_ITEM] == 264
    # formb145's FORMHP-POOL-BUDGET named 530 + 31 + 281 + 462 + 352 = 1656 MiB; the same reserve is 88 MiB smaller now. The reserve is the
    # sum of its named items (later items -- recordings, rings -- joined the list since; formb230d: 2048 MiB): the wavefront item is 264
    items = fp.host_post_pool_items_mib()
    assert fp.host_post_pool_reserve_mib() == int(sum(items.values()))
    assert items[fp.PF_WAVEFRONT_CUBLAS_ITEM] == 264


def test_two_ranges_need_one_child(pool, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PF_OVERLAP_RANGES", "2")
    assert pfo.max_children() == 1 and pfo.cublas_booking_mib() == 88


def test_range_zero_runs_on_the_calling_thread_and_the_pool_holds_k_minus_one(pool):
    me = threading.get_ident()
    for k in (2, 3, 4):
        idents = _wf(k).run(*(threading.get_ident for _ in range(k)))
        assert idents[0] == me
        assert me not in idents[1:] and len(set(idents[1:])) == k - 1
    assert pool.started == 3  # 4 ranges at most: 3 child threads ever


def test_the_construction_warms_k_minus_one_children(pool, monkeypatch):
    import types

    monkeypatch.setattr(pfo, "_cuda_live", lambda: True)
    monkeypatch.setattr(pfo.torch.cuda, "current_device", lambda: 0)
    fwd = types.SimpleNamespace(cuda_stream=0x2)
    monkeypatch.setattr(pfo.torch.cuda, "current_stream", lambda *a, **k: fwd)
    runner = types.SimpleNamespace(server_args=types.SimpleNamespace(disable_overlap_schedule=True), forward_stream=None)
    assert pfo.prewarm_at_construction(runner) is None
    assert len(pool.calls) == 3 and threading.get_ident() not in {c[0] for c in pool.calls}
    # a 4-range chunk later finds its 3 children warm: a lookup, no new prewarm
    assert pfo.prepare_children(4) is None and len(pool.calls) == 3
    assert set(_wf(4).run(*(threading.get_ident for _ in range(4)))[1:]) == {c[0] for c in pool.calls}


def test_the_baton_order_is_kept_with_range_zero_on_the_caller(pool):
    wf = _wf(2)
    order = []

    def body(i):
        def f():
            for step in range(3):
                order.append((i, step))
                wf.switch()
            return i
        return f

    assert wf.run(body(0), body(1)) == (0, 1)
    assert order == [(0, 0), (1, 0), (0, 1), (1, 1), (0, 2), (1, 2)]


def test_the_callers_wavefront_state_is_restored(pool):
    assert pfo.current() is None
    wf = _wf(3)
    seen = wf.run(pfo.current, pfo.current, pfo.current)
    assert [s[1] for s in seen] == [0, 1, 2] and all(s[0] is wf for s in seen)
    assert pfo.current() is None  # the calling thread is no wavefront child after the chunk


def test_an_exception_in_range_zero_reaches_the_caller_and_aborts_the_others(pool):
    wf = _wf(2)

    def bad():
        raise ValueError("range 0")

    def other():
        wf.switch()
        return 1

    with pytest.raises(ValueError, match="range 0"):
        wf.run(bad, other)
    assert pfo.current() is None
    assert pool.workers(1)[0].thread.is_alive() and pool.started == 1
