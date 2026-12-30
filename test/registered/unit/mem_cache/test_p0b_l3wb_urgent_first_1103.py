"""P0B-F3 L3WB-URGENT-FIRST: the L3 write-behind reaches the KV pages a claim asked for although the anchor arena has work.

Boot A (03.11., D TP0): ``L3-REUSE WRITE-BEHIND pass ... arenas=1 ... budget=hit`` for 17 minutes, pages ==
anchor_pages, on_disk 0 for KV. Every pass visited the anchor arena first (540 L3WB-ANCHOR-FIRST), and a new 115 MB anchor
(~150 ms of write time) per pass used up the pass's ONE slice budget (25 ms, global ``deadline``, ``stop_all``): the KV
arena -- whose uncopied pages every arena claim of the scheduler thread was refused for (``l3_secured.request``) -- was never
reached. Without a copy no KV slot is free to claim, so the scheduler thread's publish loop never ended.

Pinned on the real C arenas and the real L3 index / evictor (the 540 scaffolding): a KV backlog of 1500 pages, an anchor
arena that gets two new anchors every pass at 30 ms each, one KV slot a claim requested. Danger direction (a page without a
copy / an anchor never written): the urgent KV page is on disk after ONE pass; the anchors are still written, every pass.
"""
from __future__ import annotations

import os
import shutil

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt.environ import envs  # noqa: E402
from flliper.srt.mem_cache import hicache_storage as HS  # noqa: E402
from flliper.srt.mem_cache import l3_secured as l3s  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

from test_l3wb_anchor_first_540 import (  # noqa: E402,F401  (the fixture is imported to stay autouse)
    A_TOTAL,
    SLICE_S,
    STEM_S,
    TOTAL,
    _awake_gate,
    _backend,
    _Clock,
    _no_quiet,
    _put,
)

register_cpu_ci(est_time=10, suite="stage-a-test-cpu")

pytestmark = pytest.mark.skipif(shutil.which("gcc") is None, reason="needs gcc")

ANCHOR_S = 30 / 1000   # the write time of one anchor in the model clock (115 MB at ~3.8 GB/s)
KV_STEMS = 1500


def _slow(be, clock, monkeypatch):
    real = be._stat_stems

    def slow(stems):
        clock.t += sum(ANCHOR_S if ".mamba" in s else STEM_S for s in stems)
        return real(stems)

    monkeypatch.setattr(be, "_stat_stems", slow)


def _kv_stem(be, i):
    return be._get_suffixed_key(f"{i:05d}" + "ab" * 30)


def _fresh_anchors(be, an, tag, n=2):
    sl, _g, _lo, _hi = an.complete_census()
    if len(sl):
        an.free_slots([int(x) for x in sl], reason="test")
    stems = [be._get_suffixed_key(f"{tag}{k}" + "f" * 60 + ".mamba") for k in range(n)]
    for k, st in enumerate(stems):
        _put(an, st, A_TOTAL, 9 + k)
    return stems


def _request(kv, be, i):
    stem = _kv_stem(be, i)
    slot = int(kv.find_slots([stem])[0][0])
    assert slot >= 0
    l3s.request(kv, [slot])
    return stem


def _setup(tmp_path, monkeypatch):
    be, kv, an = _backend(tmp_path, monkeypatch)
    clock = _Clock()
    monkeypatch.setattr(HS, "time", clock)
    _slow(be, clock, monkeypatch)
    for i in range(KV_STEMS):
        _put(kv, _kv_stem(be, i), TOTAL, i)
    return be, kv, an


def _pass(be, cont):
    tot = be.l3_write_behind_pass(budget_bytes=1 << 40, quiet=_no_quiet, cont=cont, slice_s=SLICE_S)
    return tot, bool(tot.get("sliced"))


def _passes(be, kv, an, n, urgent_every_pass=False):
    """``n`` passes; before each one two new anchors (the claim-driven Mamba anchors of a running agent). Returns
    (tot per pass, anchors put, requested KV stems)."""
    outs, anchors, asked = [], [], []
    cont = False
    for k in range(n):
        anchors += _fresh_anchors(be, an, f"p{k}_")
        if urgent_every_pass or k == 0:
            asked.append(_request(kv, be, 1400 - 20 * k))
        tot, cont = _pass(be, cont)
        outs.append(tot)
    return outs, anchors, asked


def test_the_urgent_kv_page_reaches_l3_in_one_pass_and_the_anchors_are_still_written(tmp_path, monkeypatch):
    be, kv, an = _setup(tmp_path, monkeypatch)
    outs, anchors, asked = _passes(be, kv, an, 1)
    assert be._stem_exists(asked[0]), "the page a claim asked for is on disk after ONE pass"
    assert all(be._stem_exists(a) for a in anchors), "the anchors are not skipped for it"
    assert outs[0]["anchor_written"] == 2 and outs[0]["urgent"] >= 1 and outs[0]["urgent_arenas"] >= 1


def test_anchors_do_not_starve_while_urgent_kv_pages_keep_coming(tmp_path, monkeypatch):
    """Danger direction: urgent-first must not lose an anchor write. Four passes, two new anchors and a new urgent KV
    request in each: every anchor is on disk after the pass it arrived in, every requested KV page too."""
    be, kv, an = _setup(tmp_path, monkeypatch)
    cont = False
    for k in range(4):
        anchors = _fresh_anchors(be, an, f"q{k}_")
        asked = _request(kv, be, 1400 - 20 * k)
        tot, cont = _pass(be, cont)
        assert all(be._stem_exists(a) for a in anchors), f"pass {k}: an anchor was left behind"
        assert be._stem_exists(asked), f"pass {k}: the requested KV page was left behind"
        assert tot["anchor_written"] == 2


def test_switch_zero_is_the_old_defect_the_kv_arena_is_never_reached(tmp_path, monkeypatch):
    """The boot A shape, reproduced with the switch at 0: the anchor arena's slice ends the pass, the KV arena is
    not reached, the requested page is not copied (and stays on every claim's keep list)."""
    be, kv, an = _setup(tmp_path, monkeypatch)
    with envs.FLLIPER_PDFLIP_L3WB_URGENT_FIRST.override(False):
        outs, anchors, asked = _passes(be, kv, an, 3, urgent_every_pass=True)
    assert not any(be._stem_exists(s) for s in asked), "starved: no requested KV page was written in three passes"
    assert all(be._stem_exists(a) for a in anchors)
    assert all(t["written"] == t["anchor_written"] for t in outs), "pages == anchor_pages (the boot A line)"


def test_the_arena_with_requests_goes_first_and_the_order_inside_a_group_is_kept(tmp_path, monkeypatch):
    be, kv, an = _setup(tmp_path, monkeypatch)
    order = []
    for name, ar in (("kv", kv), ("anchor", an)):
        real = ar.complete_census

        def spy(real=real, name=name):
            order.append(name)
            return real()

        monkeypatch.setattr(ar, "complete_census", spy)
    _fresh_anchors(be, an, "o_")
    _request(kv, be, 1400)
    order.clear()
    _pass(be, False)
    assert order[:2] == ["kv", "anchor"], order
    # both asked: the 540 order inside the group (anchor first)
    sl, _g, _lo, _hi = an.complete_census()
    l3s.request(an, [int(x) for x in sl])
    _request(kv, be, 1300)
    order.clear()
    tot, _c = _pass(be, False)
    assert order[:2] == ["anchor", "kv"], order


def test_no_request_keeps_the_540_order(tmp_path, monkeypatch):
    be, kv, an = _setup(tmp_path, monkeypatch)
    order = []
    for name, ar in (("kv", kv), ("anchor", an)):
        real = ar.complete_census

        def spy(real=real, name=name):
            order.append(name)
            return real()

        monkeypatch.setattr(ar, "complete_census", spy)
    _fresh_anchors(be, an, "n_")
    order.clear()
    tot, _c = _pass(be, False)
    assert order[:2] == ["anchor", "kv"], order
    assert tot["urgent_arenas"] == 0


def test_the_anchor_arena_and_an_arena_with_requests_each_get_a_slice_per_pass(tmp_path, monkeypatch):
    """Own budgets: the pass visits the requested KV arena AND the anchor arena -- ``slices`` counts both. P0D Fix 1c: an ordinary arena
    (no request) is no longer cut by the anchor slices that came before it (its budget starts when the preferred arenas are done): it gets
    its own first slice in the same pass (before 0d: ``slices == 1``, the KV arena was not reached behind the anchor arena)."""
    be, kv, an = _setup(tmp_path, monkeypatch)
    _fresh_anchors(be, an, "s_")
    tot, _c = _pass(be, False)
    assert tot["slices"] == 2 and tot["anchor_written"] == 2 and tot["urgent_arenas"] == 0, "no request: the ordinary arena gets its slice too (P0D 1c)"
    _fresh_anchors(be, an, "t_")
    _request(kv, be, 1400)
    tot, _c = _pass(be, True)
    assert tot["slices"] >= 2 and tot["anchor_written"] == 2 and tot["urgent"] >= 1


def test_live_lines_the_on_line_and_the_feature_effect_line(tmp_path, monkeypatch, caplog):
    import logging
    import re

    from flliper.srt import feature_effect as fe

    fe.reset_for_tests()
    HS.HiCacheFile._P0B_SAID.clear()
    be, kv, an = _setup(tmp_path, monkeypatch)
    try:
        with caplog.at_level(logging.INFO):
            _passes(be, kv, an, 1)
            fe._STATE["t0"] = fe._clock() - 1e6   # the window is due
            lines = [x for x in fe.tick() if "name=p0b-l3wb" in x]
    finally:
        fe.reset_for_tests()   # the window clock and the registered feature must not leak into other modules
    assert "P0B-F3 ON fn=l3_write_behind_pass urgent-first inputs: urgent_arenas=1" in caplog.text
    f = dict(re.findall(r"(\w+)=(\S+)", lines[0]))
    assert int(f["kv_pages"]) > 0 and int(f["anchor_pages"]) == 2 and int(f["urgent"]) >= 1 and f["verdict"] == "OK"
    print("LIVE-LINE", lines[0][:480])


def test_live_line_the_blocked_line_names_the_switch(tmp_path, monkeypatch, caplog):
    import logging

    HS.HiCacheFile._P0B_SAID.clear()
    be, kv, an = _setup(tmp_path, monkeypatch)
    with caplog.at_level(logging.INFO), envs.FLLIPER_PDFLIP_L3WB_URGENT_FIRST.override(False):
        _passes(be, kv, an, 1)
    assert "P0B-F3 BLOCKED fn=l3_write_behind_pass reason=switch_off" in caplog.text
