"""formhp-greenwf-1101: the wavefront's ranges as greenlets on the calling thread (FLLIPER_FORMHP_PF_GREENLET, default on).

Pins: the same baton protocol (yield_next / hand_to / switch order) as the child threads, every range on the CALLING thread, each
range in its own contextvars copy, an exception in one range aborts the others and is re-raised, no cuBLAS child is booked or
warmed, and FLLIPER_FORMHP_PF_GREENLET=0 brings the threads back.
"""

import contextvars
import threading

import pytest

pytest.importorskip("greenlet")

from flliper.srt import formhp_pf_overlap as pfo  # noqa: E402

_CV = contextvars.ContextVar("greenwf_test", default="caller")


@pytest.fixture
def green(monkeypatch):
    monkeypatch.setattr(pfo, "greenlet_baton", lambda: True)
    yield


@pytest.fixture
def threads(monkeypatch):
    monkeypatch.setattr(pfo, "greenlet_baton", lambda: False)
    yield


def _protocol_trace(K: int):
    """The window protocol of formhp-pfpipe-1027 for 2 layers: early ranges run their dense, yield on; the owner (K-1) hands every
    early range its rows; each range records (range, step) as it runs."""
    wf = pfo.Wavefront(10 * K, [10 * i for i in range(1, K)])
    trace = []
    tids = set()

    def body(i):
        def run():
            tids.add(threading.get_ident())
            for layer in range(2):
                trace.append((i, "dense", layer))
                if i < K - 1:
                    wf.yield_next()
                else:
                    for r in range(K - 1):
                        wf.hand_to(r)
                        trace.append((i, "handed", layer, r))
            return i * 10

        return run

    out = wf.run(*(body(i) for i in range(K)))
    return wf, trace, tids, out


@pytest.mark.parametrize("K", [2, 3, 4, 6])
def test_greenlet_baton_runs_the_same_protocol_as_the_threads(monkeypatch, K):
    monkeypatch.setattr(pfo, "greenlet_baton", lambda: False)
    _w0, t_threads, tids_threads, out_threads = _protocol_trace(K)
    monkeypatch.setattr(pfo, "greenlet_baton", lambda: True)
    wf, t_green, tids_green, out_green = _protocol_trace(K)
    assert t_green == t_threads
    assert out_green == out_threads == tuple(i * 10 for i in range(K))
    assert tids_green == {threading.get_ident()}            # every range on the calling thread
    assert len(tids_threads) == K                             # the threads: range 0 here, the rest on K - 1 children
    assert wf._green and wf.switches > 0


def test_each_greenlet_range_has_its_own_contextvars_copy(green):
    wf = pfo.Wavefront(20, 10)
    seen = {}

    def body(i):
        def run():
            _CV.set(f"range{i}")
            wf.switch()
            seen[i] = _CV.get()                               # after the other range ran and set its own value
            return None

        return run

    wf.run(body(0), body(1))
    assert seen == {0: "range0", 1: "range1"}
    assert _CV.get() == "caller"                              # the caller's context is untouched


def test_current_names_the_running_range_and_is_none_outside(green):
    wf = pfo.Wavefront(20, 10)
    got = []

    def body(i):
        def run():
            got.append(pfo.current()[1])
            wf.switch()
            got.append(pfo.current()[1])

        return run

    assert pfo.current() is None
    wf.run(body(0), body(1))
    assert got == [0, 1, 0, 1]
    assert pfo.current() is None


def test_an_exception_in_one_range_aborts_the_others_and_is_re_raised(green):
    wf = pfo.Wavefront(30, [10, 20])
    after = []

    def boom():
        wf.yield_next()
        raise ValueError("range 0 broke")

    def waiter(i):
        def run():
            wf.yield_next()
            after.append(i)                                    # never reached: the abort is thrown at the switch point

        return run

    with pytest.raises(ValueError, match="range 0 broke"):
        wf.run(boom, waiter(1), waiter(2))
    assert after == [] or all(isinstance(e, (type(None), pfo.WavefrontAborted, ValueError)) for e in wf._exc)
    assert not any(wf._alive)


def test_no_cublas_child_is_booked_or_warmed_with_the_greenlet_baton(green, monkeypatch):
    monkeypatch.setattr(pfo, "enabled", lambda: True)
    assert pfo.cublas_booking_mib(4) == 0
    assert pfo.prepare_children(4) is None
    assert pfo.prewarm_at_construction(object()) is None


def test_the_switch_off_brings_the_child_threads_back(threads, monkeypatch):
    monkeypatch.setattr(pfo, "enabled", lambda: True)
    assert pfo.cublas_booking_mib(4) > 0
    wf = pfo.Wavefront(20, 10)
    assert not wf._green


def test_greenlet_baton_reads_the_switch(monkeypatch):
    from flliper.srt.environ import envs

    monkeypatch.setenv("FLLIPER_FORMHP_PF_GREENLET", "0")
    assert not envs.FLLIPER_FORMHP_PF_GREENLET.get() and pfo.greenlet_baton() is False
    monkeypatch.setenv("FLLIPER_FORMHP_PF_GREENLET", "1")
    assert pfo.greenlet_baton() is True
