"""rc2.1g Pick 0e8faa7178 (27B Review V A2) on the NF line: a SHORT
rejected by D via W50 is re-queued for P to D's MEASURED Extent, not to the
char estimate that let it through.

27B V-5: est 9000 at X = min_work 10000 -> FLIP-ECONOMICS held it on an
empty D up to the fairness limit. On NF the launcher pins
``--flip-min-work-tokens 4096``; the same class hits a SHORT there, whose
estimate was below 4096, but D rejected it with an Extent > X. The test
takes the front preset (min_work follows X), like the 27B test, and
additionally the NF pin.

Hermetic, CPU: the REAL ``Front._requeue_after_x_refusal`` and the REAL
``Front._flip_economics_ok``; no sockets.
"""

from __future__ import annotations

import asyncio
import pytest
from types import SimpleNamespace

from flliper.srt.pdflip.front import Front

X = 10000
W50 = (b'{"error": {"message": "W50 PdFlipTpPrefillExceeded: this group may prefill at '
       b'most 12288 uncached tokens itself (--tp-prefill-max-tokens); this request\'s '
       b'extent after prefix matching is 13000. Refused by name so the caller re-routes '
       b'it through the prefill group -- never prefilled here silently."}}')
TEXT = "w" * 27000          # chars estimate 27000 // 3 + 1 = 9001 < X


def _front(**kw) -> Front:
    return Front("http://p", "http://d", "D", "t", "", 0, 0, {}, 45.0,
                 carrier_max_tokens=262144, tp_prefill_max_tokens=X, **kw)


def _requeue(body: bytes, **kw):
    async def run():
        f = _front(**kw)
        req = SimpleNamespace(path="/v1/chat/completions")
        task = asyncio.create_task(
            f._requeue_after_x_refusal(req, "pdflip-1-1", {}, TEXT, False, None, None, body))
        for _ in range(200):
            if f.queue:
                break
            await asyncio.sleep(0.005)
        est = f.queue[0].est_uncached if f.queue else None
        ok = f._flip_economics_ok(False)
        task.cancel()
        try:
            await task
        except (asyncio.CancelledError, Exception):  # noqa: BLE001
            pass
        return f, est, ok

    return asyncio.run(run())


def test_red_first_with_ds_extent_the_backlog_is_worth_its_flip():
    f, est, ok = _requeue(W50)
    assert f.flip_min_work_tokens == X, "Front default: min_work follows X"
    assert est == 13000
    assert ok is True, "13000 >= min_work 10000: P prefillt ihn jetzt"


def test_red_first_the_nf_pin_4096_class():
    # NF launcher form: min_work 4096 fixed; estimate 3001 < 4096, D says 13000.
    async def run():
        f = _front(flip_min_work_tokens=4096)
        req = SimpleNamespace(path="/v1/chat/completions")
        task = asyncio.create_task(
            f._requeue_after_x_refusal(req, "pdflip-1-2", {}, "w" * 9000, False, None, None, W50))
        for _ in range(200):
            if f.queue:
                break
            await asyncio.sleep(0.005)
        est, ok = f.queue[0].est_uncached, f._flip_economics_ok(False)
        task.cancel()
        try:
            await task
        except (asyncio.CancelledError, Exception):  # noqa: BLE001
            pass
        return est, ok

    est, ok = asyncio.run(run())
    assert (est, ok) == (13000, True)


@pytest.mark.usefixtures("decider_off")  # EZ-S2a: describes the S1 code (reachable until S4)


def test_without_a_parsed_extent_the_estimate_stands():
    _, est, ok = _requeue(b'{"error": "W50 PdFlipTpPrefillExceeded"}')
    assert est == 9001, "no measurement, no invented number"
    assert ok is False


def test_a_measurement_replaces_the_estimate_in_both_directions():
    """S56: the extent D
    NAMES is its exact number -- it replaces the front's whole-prompt estimate also when it is lower (rc15
    pdflip-14-74: 82066 -> D's 1878). Before S56 a measurement only ever raised the price."""
    _, est, _ = _requeue(W50.replace(b"is 13000", b"is 5000"))
    assert est == 5000
