# SPDX-License-Identifier: Apache-2.0
"""formhp-pfrefuse-1110 S4: the geometry itself says no -- ``FormhpExchangeGeometry.window_refusal`` (the boot numbers as the one input) and the
named stop in ``FormhpExchangeV2.send_request`` BEFORE anything is put. Healthy windows come back None on both sides (a one-chunk window on no
decode rung is a prefill piece since S2a, so it is NOT a refusal); the send entry refuses on ``n_chunks_budget`` and ``seat_prefill_off`` only.
``window_eager`` (S4b) stays a COUNT -- a pinned, thin ladder runs that count peer-eager as before, the pin's warning names it -- so the geometry
answers None for it and a healthy user request never fails at the send entry. Without a ladder the geometry checks nothing beyond the wire rule.
MUTANT "window_refusal always None" must make the budget case silent -- the refusal hangs on that one function."""

from __future__ import annotations

import inspect
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_rows as R  # noqa: E402
from flliper.srt.layers.moe import formhp_exchange as X  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

MAX_DECODE_ROWS = 128
BUCKETS = tuple(range(1, 65)) + (80, 96, 128)          # the decode ladder of a 16-seat x block-8 launch


def _geo(**over):
    kw = dict(host_rank=0, peers=(1, 2), max_decode_rows=MAX_DECODE_ROWS, window_bytes=1 << 24, buffer_depth=2,
              max_uses_per_window=64, decode_buckets=BUCKETS)
    kw.update(over)
    return X.FormhpExchangeGeometry(**kw)


@pytest.mark.parametrize("rows, n_chunks", [(8, 1), (84, 1), (6000, 3), (96, 1), (2048, 2)])
def test_healthy_windows_are_no_refusal_at_all(rows, n_chunks):
    assert _geo().window_refusal(rows, n_chunks) is None


def test_the_two_refusal_keys_come_from_the_geometrys_own_numbers():
    g = _geo()
    key, text = g.window_refusal(8, 129)                                 # 129 chunks over 2 slots = 64 uses on a 64-use window
    assert key == "n_chunks_budget" and "129" in text
    key, text = g.window_refusal(84, 1, seat_prefill=False)              # a prefill piece on a seat that takes none
    assert key == "seat_prefill_off" and "84" in text


def test_an_eager_count_stays_a_count_and_never_refuses_a_request():
    # S4b: the count comes from a hand-pinned, thin ladder; it ran as a counted peer-eager pass before and still does
    g = _geo(max_decode_rows=64, decode_buckets=(1, 40))
    assert R.window_class(50, 1, 64, (1, 40)) == "eager"
    assert g.window_refusal(50, 1) is None                               # the send entry stays quiet: a healthy request goes through
    assert R.window_refusal(50, 1, max_decode_rows=64, decode_buckets=(1, 40), buffer_depth=2,
                            max_uses_per_window=64, seat_prefill=True)[0] == "window_eager"     # the pure function still knows it


def test_without_a_ladder_the_geometry_checks_nothing_beyond_the_wire_rule():
    bare = _geo(decode_buckets=())
    for rows, n_chunks in [(8, 1), (84, 1), (6000, 3), (8, 129)]:
        assert bare.window_refusal(rows, n_chunks) is None               # wire rule only: the class answers that, the net stays quiet


def test_the_refusal_sits_before_the_first_put_in_send_request():
    src = inspect.getsource(X.FormhpExchangeV2.send_request)
    assert "check_window(" in src                                                # one shared net: send_request and the production host path call it
    assert src.index("check_window(") < src.index("place_request_chunk(")        # nothing is sent when the window is refused
    cw = inspect.getsource(X.FormhpExchangeV2.check_window)
    assert "window_refusal(" in cw and "FormhpWindowRefused" in cw and "FORMHP-WINDOW-REFUSED" in cw


def test_check_window_raises_by_name_and_is_quiet_for_a_healthy_window(caplog):
    ex = X.FormhpExchangeV2.__new__(X.FormhpExchangeV2)                          # the check reads only the geometry
    ex.geometry = _geo()
    ex.check_window(84, 1)
    ex.check_window(6000, 3)
    with caplog.at_level("ERROR"):
        with pytest.raises(X.FormhpWindowRefused) as ei:
            ex.check_window(8, 129)
    assert ei.value.key == "n_chunks_budget" and ei.value.n_chunks == 129
    assert any("FORMHP-WINDOW-REFUSED key=n_chunks_budget" in r.getMessage() for r in caplog.records)
    with pytest.raises(X.FormhpWindowRefused) as ei:
        ex.check_window(84, 1, seat_prefill=False)
    assert ei.value.key == "seat_prefill_off"


def test_the_production_host_path_asks_the_net_before_its_first_put():
    # send_request has no production caller (the host places chunks itself): the net must sit in the two entries that precede the puts
    from flliper.srt import formhp_worker_forward as WF

    wb = inspect.getsource(WF.FormhpHostRuntime._window_body)
    assert "self._refuse_window(" in wb and wb.index("self._refuse_window(") < wb.index("put_on = ")
    os_ = inspect.getsource(WF.FormhpHostRuntime.open_split)
    assert "self._refuse_window(" in os_
    body = inspect.getsource(WF.FormhpHostRuntime._refuse_window)
    assert "check_window" in body and "_window_peers(" in body


def test_the_host_seam_refuses_before_any_put_and_passes_a_healthy_window():
    from flliper.srt import formhp_worker_forward as WF

    ex = X.FormhpExchangeV2.__new__(X.FormhpExchangeV2)
    ex.geometry = _geo()
    rt = WF.FormhpHostRuntime.__new__(WF.FormhpHostRuntime)
    rt.exchange = ex
    rt._refuse_window(84, 1)                                                    # healthy: no raise
    with pytest.raises(X.FormhpWindowRefused):
        rt._refuse_window(8, 129)                                               # over budget: named, nothing sent
    class _NoCheck:                                                             # a stub exchange without the net (older doubles) is not asked
        geometry = ex.geometry
    rt.exchange = _NoCheck()
    rt._refuse_window(8, 129)


def test_the_exception_names_key_rows_and_chunks_in_its_message():
    e = X.FormhpWindowRefused("n_chunks_budget", "a sentence", 8, 129)
    assert "FORMHP-WINDOW-REFUSED key=n_chunks_budget rows=8 n_chunks=129" in str(e)
    assert (e.key, e.rows, e.n_chunks) == ("n_chunks_budget", 8, 129)


def test_the_verdict_hangs_on_the_one_function_mutant_always_none(monkeypatch):
    g = _geo()
    assert g.window_refusal(8, 129)[0] == "n_chunks_budget"
    monkeypatch.setattr(X, "_window_refusal", lambda *a, **k: None)   # the geometry method asks the alias of formhp_rows.window_refusal bound in X (module-level import)
    assert g.window_refusal(8, 129) is None                              # silent net: the geometry only asks that one function
    monkeypatch.undo()
    assert g.window_refusal(8, 129)[0] == "n_chunks_budget"
