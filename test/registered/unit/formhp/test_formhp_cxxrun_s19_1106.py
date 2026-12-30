# SPDX-License-Identifier: Apache-2.0
"""cxx-dauerschleife-1106 §19 (230dg restart: Qwen-agent requests reached the server during CXXWARM and joined the greedy
phases' batches -- a mixed batch takes the sampling key, so no greedy tail key was recorded; BOOT OK with tail=6 instead of 12 because the
verdict counted any armed key per bs; the phases took 252 s instead of 148 s): foreign requests WAIT while the warm phases run (health
probes and warm rids pass); a planned key family with no key at all gets its phases again (catch-up) and is named by the verdict; in the
masked form the catch-up no longer filters tail keys by narrowness (every key carries "/narrow", no phase is narrow)."""

from __future__ import annotations

import asyncio
import types

import pytest

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=10, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass


def _cw():
    from flliper.srt import formhp_cxxwarm as cw

    return cw


def test_foreign_requests_wait_until_the_warm_phases_are_over():
    cw = _cw()
    order = []

    async def main():
        cw._WARMING.set()

        async def foreign():
            await cw.hold_foreign("0f3a9c")
            order.append(("foreign", cw.warming()))

        async def warm():
            await cw.hold_foreign(cw.RID_PREFIX + "greedy-bs2-0-1")
            order.append(("warm", cw.warming()))

        async def health():
            await cw.hold_foreign(cw._health_prefix() + "_abc")
            order.append(("health", cw.warming()))

        t = [asyncio.ensure_future(x()) for x in (foreign, warm, health)]
        await asyncio.sleep(0.2)
        order.append(("phases-done", True))
        cw._WARMING.clear()
        await asyncio.gather(*t)

    try:
        asyncio.run(main())
    finally:
        cw._WARMING.clear()
    assert order[:2] in ([("warm", True), ("health", True)], [("health", True), ("warm", True)]), order
    assert order[2] == ("phases-done", True) and order[3] == ("foreign", False), order


def test_a_batch_with_one_foreign_rid_waits():
    cw = _cw()

    async def main():
        cw._WARMING.set()
        task = asyncio.ensure_future(cw.hold_foreign([cw.RID_PREFIX + "x", "agent-1"]))
        await asyncio.sleep(0.15)
        assert not task.done()
        cw._WARMING.clear()
        await task

    try:
        asyncio.run(main())
    finally:
        cw._WARMING.clear()


def test_run_sets_warming_only_while_the_phases_run(monkeypatch):
    cw = _cw()
    seen = []
    monkeypatch.setattr(cw, "_run", lambda *a, **k: (seen.append(cw.warming()), True)[1])
    sa = types.SimpleNamespace(max_running_requests=2, speculative_draft_window_size=2048, speculative_num_draft_tokens=8,
                               chunked_prefill_size=8192)
    assert cw.run(sa, lambda js: None, lambda: None) is True
    assert seen == [True] and not cw.warming()

    def boom(*a, **k):
        raise RuntimeError("x")

    monkeypatch.setattr(cw, "_run", boom)
    with pytest.raises(RuntimeError):
        cw.run(sa, lambda js: None, lambda: None)
    assert not cw.warming()


def _st(keys):
    return {"tail": {k: "armed" for k in keys}, "prep": {f"bs{b}/block8/g": "pass" for b in (1, 2)}, "chain": "armed",
            "tail_bs_armed": sorted({int(k.split("/")[0][2:]) for k in keys}), "prep_bs_pass": [1, 2], "run_rounds": 5}


def test_the_verdict_names_a_missing_greedy_family(monkeypatch):
    cw = _cw()
    monkeypatch.setattr(cw, "masked_form", lambda: True)
    only_sampling = [f"bs{b}/track=True/interval=256/narrow/sampling=selacc" for b in (1, 2)]
    miss = dict(cw.verdict(_st(only_sampling), 2))
    assert miss.get("tail:bs1/track=True/interval=256/narrow", "").startswith("no key of this family"), miss
    assert "tail:bs2/track=True/interval=256/narrow" in miss
    full = only_sampling + [f"bs{b}/track=True/interval=256/narrow" for b in (1, 2)]
    assert cw.verdict(_st(full), 2) == []


def test_the_catch_up_brings_the_phases_of_a_missing_family_in_the_masked_form(monkeypatch):
    cw = _cw()
    monkeypatch.setattr(cw, "masked_form", lambda: True)
    base = cw.plan(2, 2048, 8, 8192)
    missing = cw.missing_families(_st([f"bs{b}/track=True/interval=256/narrow/sampling=selacc" for b in (1, 2)]), 2)
    assert missing == [("tail", "bs1/track=True/interval=256/narrow"), ("tail", "bs2/track=True/interval=256/narrow")]
    extra = cw.catchup_phases(base, missing, 1)
    names = [p.name for p in extra]
    assert "catchup1-greedy-bs1" in names and "catchup1-greedy-bs2" in names, names
