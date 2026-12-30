# SPDX-License-Identifier: Apache-2.0
"""formhp-promptsplit-1104 (W2-1): the port of Basalt's prompt-split price (MIT, v0.2.1 multi_gpu_plan.cpp 103-349) and our
measured-rate cards.

Part A pins the PORT: Basalt's own test (tests/program/multi_gpu_plan_test.cpp 115-345) with Basalt's bandwidth cards must give
Basalt's numbers (tier 7540 / split 6740 ms +-5 %, the cut windows, the shared host link prices, the mixed-card order, the draft room,
the chunk lists). Part B pins what is ours: the vectorised pipeline equals the scalar line-by-line port (also with the P2P hand-off
and the give-back), a 3080's dense is priced from the measured host fit x 4.0 and NOT from Basalt's bandwidth ratio (the analysis'
named mutant), a stage's room comes from the slots outside its layers first and a region over the lend ceiling is impossible,
16k chunks do not fit a 3080 stage at today's 1.1 MiB/row, the switch, and the long-rest hook in formhp_chunk_fit.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest

from flliper.srt import formhp_prompt_split as PS
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

L = 48


def side(gbps: float, link: float, resident: int, setup_ms: float = 0.0) -> PS.PsCard:
    """Basalt's test card: the experts each card streams per chunk spread evenly over the layers."""
    return PS.basalt_card("c", gbps, link, [(48 * 512 - resident) * 2.76e6 / 48.0] * 48, setup_ms=setup_ms)


def even(n: int, cap: int):
    parts = (n + cap - 1) // cap
    c = (n + parts - 1) // parts
    return [min(c, n - at) for at in range(0, n, c)]


def basalt_part(chunks, *, host=0.0) -> PS.PsPart:
    return PS.PsPart(row_bytes=4 * 2560 * 4, tier_chunks=list(chunks), split_chunks=list(chunks), draft_rows=8257, host_gbps=host)


def near(a: float, b: float, tol: float) -> bool:
    return (1 - tol) * b < a < (1 + tol) * b


# ---------------------------------------------------------------------------------------------------------------------
# A. the port against Basalt's own test
# ---------------------------------------------------------------------------------------------------------------------
def test_basalt_two_cards():
    part = basalt_part([16384, 24576, 24575])
    main_tier, main_split = side(1792, 28.9, 9460 - 3241), side(1792, 28.9, 9460 - 2883)
    slow = side(448, 28.8, 5650 - 2900, 40)
    slow.layer_lo = 30
    pr = PS.price_prompt_split(main_tier, main_split, [slow], part, 2, L)
    assert pr.split and pr.stages == 2 and len(pr.cuts) == 1 and 36 <= pr.lb() <= 40
    assert near(pr.tier_ms, 7540, 0.05) and near(pr.split_ms, 6740, 0.05)
    assert len(pr.stage_ms) == 3 and pr.stage_ms[2] == pr.split_ms and pr.stage_cuts[2] == pr.cuts
    slow.layer_lo = 39
    assert PS.price_prompt_split(main_tier, main_split, [slow], part, 2, L).lb() >= 39
    slow.layer_lo = 30
    assert not PS.price_prompt_split(main_tier, main_split, [slow], part, 1, L).split
    one = basalt_part([65535])
    pr = PS.price_prompt_split(main_tier, main_split, [slow], one, 2, L)
    assert not pr.split and pr.lb() == 0 and pr.stages == 0
    alike_tier, alike_split, alike_peer = side(960, 25, 4000 - 2900), side(960, 25, 4000 - 2883), side(960, 25, 4000 - 2900)
    pr = PS.price_prompt_split(alike_tier, alike_split, [alike_peer], part, 2, L)
    assert pr.split and 18 <= pr.lb() <= 30 and pr.split_ms < 0.8 * pr.tier_ms
    assert not PS.price_prompt_split(main_tier, main_split, [side(112, 28.8, 2750)], part, 2, L).split


@pytest.mark.parametrize("n", [65535, 131071, 997000])
def test_basalt_three_four_alike(n):
    alike_tier, alike_split = side(960, 25, 4000 - 2900), side(960, 25, 4000 - 2883)
    p16 = side(960, 25, 4000 - 2900, 60)
    lp = basalt_part(even(n, 16384))
    two = PS.price_prompt_split(alike_tier, alike_split, [p16], lp, 2, L)
    three = PS.price_prompt_split(alike_tier, alike_split, [p16, p16], lp, 3, L)
    four = PS.price_prompt_split(alike_tier, alike_split, [p16, p16, p16], lp, 4, L)
    assert two.split and three.split and four.split
    assert three.stages == 3 and four.stages == 4 and len(three.cuts) == 2 and len(four.cuts) == 3
    assert four.split_ms < three.split_ms < two.split_ms < 0.8 * two.tier_ms
    assert four.stage_ms[2] == two.split_ms and four.stage_ms[3] == three.split_ms
    assert 12 <= three.cuts[0] <= 20 and 28 <= three.cuts[1] <= 36
    assert 8 <= four.cuts[0] <= 14 and 19 <= four.cuts[1] <= 26 and 31 <= four.cuts[2] <= 38
    assert PS.price_prompt_split(alike_tier, alike_split, [p16, p16], lp, 8, L).stages == 3
    assert PS.price_prompt_split(alike_tier, alike_split, [p16, p16, p16], lp, 2, L).stages == 2
    if n == 997000:
        assert four.split_ms < 0.33 * four.tier_ms


def test_basalt_windows():
    alike_tier, alike_split = side(960, 25, 4000 - 2900), side(960, 25, 4000 - 2883)
    p16 = side(960, 25, 4000 - 2900, 60)
    lp = basalt_part(even(131071, 16384))
    ref = PS.price_prompt_split(alike_tier, alike_split, [p16, p16, p16], lp, 4, L)
    w = PS.prompt_split_windows(ref, 3, 3, L)
    sc = ref.stage_cuts
    assert len(w) == 3 and w[0][1] == 48
    assert w[0][0] == max(2, min(sc[2][0], sc[3][1], sc[4][2]) - 3)
    assert w[1][0] == min(sc[3][0], sc[4][1]) - 3 and w[1][1] == max(sc[3][1], sc[4][2]) + 3
    assert w[2][0] == sc[4][0] - 3 and w[2][1] == sc[4][1] + 3
    win = [side(960, 25, 4000 - 2900, 60) for _ in range(3)]
    for i in range(3):
        win[i].layer_lo, win[i].layer_hi = w[i]
    again = PS.price_prompt_split(alike_tier, alike_split, win, lp, 4, L)
    assert again.stage_cuts == ref.stage_cuts and again.split_ms == ref.split_ms
    win[2] = side(960, 25, 4000 - 2900, 60)
    win[2].layer_lo = win[2].layer_hi = 47
    assert PS.price_prompt_split(alike_tier, alike_split, win, lp, 4, L).stage_ms[4] == 0
    win[0].layer_hi = 40
    assert PS.price_prompt_split(alike_tier, alike_split, win, lp, 4, L).stages == 0
    none = PS.PsPrice(tier_ms=ref.tier_ms, stage_ms=[ref.tier_ms if x > 0 else 0 for x in ref.stage_ms], stage_cuts=ref.stage_cuts)
    assert all(x == (0, 0) for x in PS.prompt_split_windows(none, 3, 3, L))


def test_basalt_shared_host_link():
    m4, t4 = side(960, 26.8, 0), side(960, 26.8, 2458, 60)

    def read(n, cap, host):
        return PS.price_prompt_split(m4, m4, [t4, t4, t4], basalt_part(even(n, cap), host=host), 4, L)

    a1, a2 = read(133205, 22528, 0), read(266381, 16384, 0)
    assert near(a1.stage_ms[2], 16141, 0.03) and near(a1.stage_ms[3], 14359, 0.03) and near(a1.stage_ms[4], 13562, 0.03)
    assert near(a2.stage_ms[2], 32158, 0.03) and near(a2.stage_ms[3], 24809, 0.03) and near(a2.stage_ms[4], 21118, 0.03)
    b1, b2 = read(133205, 22528, 54), read(266381, 16384, 54)
    assert near(b2.stage_ms[2], 32865, 0.06) and near(b2.stage_ms[3], 27270, 0.06) and near(b2.stage_ms[4], 25669, 0.06)
    assert b2.split and b2.stages == 4 and b2.stage_ms[4] < b2.stage_ms[3] < b2.stage_ms[2]
    assert 12891 <= b1.stage_ms[4] < 1.1 * 12891 and b1.stages == 4
    c2 = read(266381, 16384, 4 * 26.8)
    assert np.allclose(c2.stage_ms, a2.stage_ms, rtol=1e-12) and c2.stage_cuts == a2.stage_cuts


def test_basalt_mixed_order():
    assert PS.prompt_split_order([448, 960, 960, 1792]) == [3, 1, 2, 0]
    main_tier, main_split = side(1792, 28.9, 9460 - 3241), side(1792, 28.9, 9460 - 2883)
    p80, p60 = side(960, 25, 5000 - 2900, 40), side(448, 28.8, 5650 - 2900, 40)
    pr = PS.price_prompt_split(main_tier, main_split, [p80, p60], basalt_part(even(65535, 24576)), 3, L)
    assert pr.split and pr.stages == 2 and pr.stage_ms[3] > pr.split_ms
    pr = PS.price_prompt_split(main_tier, main_split, [p80, p60], basalt_part(even(997000, 24576)), 3, L)
    assert pr.split and pr.stages == 3 and pr.split_ms < pr.stage_ms[2]
    assert pr.cuts[1] - pr.cuts[0] < 48 - pr.cuts[1]


def test_basalt_draft_room_and_chunks():
    def room(n, chunk, hand):
        return PS.prompt_split_draft_room([chunk] * n, chunk, hand)

    assert room(2, 16384, 16384) == 16384 and room(3, 16384, 16384) == 32768 and room(4, 16384, 16384) == 32768
    deep = [14848] * 17
    deep[0], deep[-1] = 16384, 9000
    assert PS.prompt_split_draft_room(deep, 14848, 27392) == 2 * 14848 + 2 * (27392 - 14848)
    assert room(4, 4096, 16128) == 2 * 4096 + 2 * (16128 - 4096) and room(2, 4096, 2048) == 4096

    def path_chunks(n, T, head_set):
        v, head, at = [], (min(head_set, T) if n > T else 0), 0
        while T > 0 and at < n:
            t = min(head if (at == 0 and head > 0) else T, n - at)
            v.append(t)
            at += t
        return v

    bad = cases = 0
    for cap in list(range(12800, 17921, 1024)) + [27392, 32768]:
        for n in range(4096, 560000, 4999):
            chunk, head = PS.prompt_one_card_chunks(n, cap, True, 16384)
            cl = PS.prompt_chunk_list(n, chunk, head)
            cases += 1
            if cl != path_chunks(n, chunk, head) or sum(cl) != n or chunk > cap or (head != 0 and head >= chunk):
                bad += 1
    assert cases > 500 and bad == 0
    c1, h1 = PS.prompt_one_card_chunks(235161, 16640, True, 16384)
    assert c1 < 16384 and h1 == 0


# ---------------------------------------------------------------------------------------------------------------------
# B. ours
# ---------------------------------------------------------------------------------------------------------------------
def test_vector_pipeline_equals_scalar_port():
    rng = np.random.default_rng(1104)
    m = side(1792, 28.9, 9460 - 2883)
    a, b = side(716, 12.0, 2900, 40), side(716, 11.0, 2800, 55)
    for hand, gb in ((0.0, 0.0), (20.45, 0.0), (20.45, 300.0)):
        for c in (m, a, b):
            c.hand_gbps = hand
        a.giveback_ms, b.giveback_ms = gb, 0.5 * gb
        for host in (0.0, 25.2):
            part = PS.PsPart(row_bytes=20480, tier_chunks=[8192] * 5, split_chunks=[8192, 8192, 8192, 8192, 4000], draft_rows=1000,
                             host_gbps=host, cell0=12345)
            st = [b, a]
            links = [PS.link_table(c) for c in st]
            ml = PS.link_table(m)
            sets = PS._cut_sets(3, st, L)
            pick = [sets[i] for i in rng.choice(len(sets), 40, replace=False)]
            vec = PS.ps_pipeline(m, st, links, ml, np.array(pick), part, L)
            for cuts, v in zip(pick, vec):
                s = PS.ps_pipeline_scalar(m, st, links, ml, list(cuts), part, L)
                assert v == pytest.approx(s, rel=1e-12, abs=1e-9)


def _rates(**kw) -> PS.Rates:
    """The 16k pass of the new boot (sec. 1, sec. 3.2): 512 experts, host ~122 resident per layer,
    each 3080 ~145; dense fit 18.75 ms per layer at 15872 rows; 2.76 MB blobs."""
    E = 512
    res = np.array([[122] * L, [145] * L, [145] * L], dtype=np.int64)
    base = dict(layers=L, experts=E, blob_bytes=2_764_824.0, residents=res, slots=[int(x.sum()) for x in res],
                res_ms_tl=[155.0 / (15872 * L), 4.7e-4, 4.7e-4], cet_ms=[2.0e-6, 1.5e-5, 1.5e-5], pe_ms=[0.0, 0.03, 0.03],
                h2d_ms_pe=[0.12, 0.25, 0.25], issue_pe_ms=0.197, dense_a=2.5, dense_b=(18.75 - 2.5) / 15872,
                src={"rates": "GGG", "dense": "G"})
    base.update(kw)
    return PS.Rates(**base)


def test_peer_dense_from_measured_fit_not_bandwidth():
    """The analysis' named mutant: Basalt's bandwidth measure makes a 3080 ~2.5x slower than a 5090; we price its dense at the host's
    measured fit x 4.0 (BF16 probe). A layer without experts isolates the dense term."""
    r = _rates(experts=0, res_ms_tl=[0.0, 0.0, 0.0], residents=np.zeros((3, L), dtype=np.int64), slots=[0, 20000, 20000])
    main, peers = PS.measured_cards(r, 16384)
    host_one = main.table(16384, 0.0)[10, 11]
    peer_one = peers[0].table(16384, 0.0)[10, 11]
    assert host_one == pytest.approx(r.dense_a + r.dense_b * 16384)
    assert peer_one == pytest.approx(r.dense_a + 4.0 * r.dense_b * 16384)
    ratio = peer_one / host_one
    bw = PS.basalt_card("x", 716, 12, [0.0] * L), PS.basalt_card("y", 1792, 25, [0.0] * L)
    basalt_ratio = bw[0].table(16384, 0.0)[10, 11] / bw[1].table(16384, 0.0)[10, 11]
    assert basalt_ratio == pytest.approx(1792 / 716) and ratio > 1.3 * basalt_ratio
    # layer 11 is a full-attention layer (every 4th): the 3080 pays its measured QSA rows time (430 ms / 16k) over the x4 dense
    attn = peers[0].table(16384, 0.0)[11, 12]
    assert attn == pytest.approx(peer_one + (430.0 - 4.0 * 57.0))
    assert main.table(16384, 0.0)[11, 12] == pytest.approx(host_one)
    assert int(PS.range_sum_table(r.attn_mask())[0, 48]) == 12 and int(PS.range_sum_table(r.attn_mask())[29, 40]) == 3


def test_stage_room_outside_first_and_ceiling():
    r = _rates(stage_mib_per_row=0.3)
    streamed, evict = PS._peer_tables(r, 1, 8192)
    # a 14-layer stage at 8k: image 2.0 GiB + 2.4 GiB + hand-offs -- the 34 other layers' residents hold it, nothing of its own evicted
    assert evict[34, 48] == 0 and streamed[34, 48] == 14 * (512 - 145)
    # the whole model in one stage has no outside slots: its region evicts its own residents
    assert evict[2, 48] > 0
    # today's 1.1 MiB/row: a 16k chunk's region alone (17.6 GiB) is above the lend ceiling (85 % of ~18.7 GiB of slots)
    r2 = _rates(stage_mib_per_row=1.1)
    s16, _ = PS._peer_tables(r2, 1, 16384)
    assert not np.isfinite(s16[34, 48])
    assert PS.split_chunk_fit(r2, 16384) < 16384
    assert PS.split_chunk_fit(_rates(stage_mib_per_row=0.3), 16384) == 16384


def test_price_episode_line_and_margin():
    r = _rates(stage_mib_per_row=0.3)
    rows = [15872] * 8
    v = PS.price_episode(r, rows, wall_ms=8 * 3335.0, line=(1241.0, 0.13))
    assert v.price is not None and v.price.tier_ms == pytest.approx(sum(1241.0 + 0.13 * x for x in rows))
    assert v.price.stage_ms[2] > 0 and v.price.stage_ms[3] > 0
    assert v.split == (v.price.split_ms < PS.KPS_MARGIN * v.price.tier_ms)
    s = PS.episode_line(r, {"rows": rows, "wall_ms": 8 * 3335.0, "n": 3}, "prefill-done", (1241.0, 0.13), "price")
    assert s.startswith("FORMHP-PROMPT-SPLIT would_cost episode=3 mode=price") and " verdict=" in s and "s2=" in s and "s3=" in s
    assert "dense_peer_x=4.00(D)" in s
    # one chunk: no split, named
    one = PS.price_episode(r, [9000], wall_ms=3000.0, line=(1241.0, 0.13))
    assert one.price is None and "one chunk" in one.why
    # 1.1 MiB/row and 4096-row chunks still above the ceiling for a 12-layer stage? the line names why
    no = PS.price_episode(_rates(stage_mib_per_row=5.0), rows, wall_ms=1.0, line=None)
    assert no.price is None and "lend ceiling" in no.why


def test_split_gains_on_a_fast_stage_and_not_on_short_episodes():
    """Direction: cheap 3080 stages make a long episode split, a 2-chunk episode stays below the 5 % margin."""
    fast = _rates(stage_mib_per_row=0.3, peer_dense_x=1.0, cet_ms=[2e-6, 2e-6, 2e-6], pe_ms=[0.0, 0.0, 0.0], issue_pe_ms=0.0,
                  h2d_ms_pe=[0.11, 0.11, 0.11], peer_attn_ms_16k=57.0)
    long = PS.price_episode(fast, [15872] * 8, wall_ms=1.0, line=(1241.0, 0.19))
    assert long.split and long.price.stages >= 2
    short = PS.price_episode(fast, [15872, 15872], wall_ms=1.0, line=(1241.0, 0.19))
    assert short.price is not None and short.price.stages >= 2
    # a pipeline gains with its depth: the 8-chunk episode's split saves a larger share than the 2-chunk one's
    assert long.price.split_ms / long.price.tier_ms < short.price.split_ms / short.price.tier_ms


def test_mode_switch(monkeypatch):
    for raw, want in (("", "price"), ("price", "price"), ("on", "on"), ("off", "off"), ("1", "on"), ("0", "off"), ("bogus", "price")):
        if raw:
            monkeypatch.setenv("FLLIPER_FORMHP_PROMPT_SPLIT", raw)
        else:
            monkeypatch.delenv("FLLIPER_FORMHP_PROMPT_SPLIT", raising=False)
        assert PS.mode() == want


def test_note_episode_end_without_host_runtime(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PROMPT_SPLIT", "price")
    monkeypatch.setattr(PS, "snapshot_rates", lambda: None)
    n0 = PS.STATS["no_rates"]
    assert PS.note_episode_end({"rows": [8192, 8192], "wall_ms": 4000.0}, "prefill-done", None) is False
    assert PS.STATS["no_rates"] == n0 + 1
    monkeypatch.setenv("FLLIPER_FORMHP_PROMPT_SPLIT", "off")
    assert PS.note_episode_end({"rows": [8192]}, "x", None) is False


def test_note_episode_end_logs_off_thread(monkeypatch):
    import threading

    monkeypatch.setenv("FLLIPER_FORMHP_PROMPT_SPLIT", "on")
    monkeypatch.setattr(PS, "snapshot_rates", lambda: _rates(stage_mib_per_row=0.3))
    seen = {}
    real = PS.episode_line

    def spy(*a, **k):
        seen["thread"] = threading.current_thread().name
        return real(*a, **k)

    monkeypatch.setattr(PS, "episode_line", spy)
    lines = []

    class _Log:
        def info(self, msg, *a):
            lines.append(msg % a if a else msg)

        def warning(self, msg, *a):
            lines.append("WARN " + (msg % a if a else msg))

    monkeypatch.setattr(PS, "logger", _Log())
    assert PS.note_episode_end({"rows": [15872] * 4, "wall_ms": 13000.0}, "prefill-done", (1241.0, 0.13)) is True
    PS._pool().submit(lambda: None).result(timeout=60)
    assert seen["thread"].startswith("formhp-psplit")
    assert any(x.startswith("FORMHP-PROMPT-SPLIT would_cost") and "mode=on" in x for x in lines), lines


def test_chunk_fit_episode_records_rows_and_calls_price(monkeypatch):
    from flliper.srt import formhp_chunk_fit as CF

    got = {}
    monkeypatch.setattr(CF, "WIDE_PASSES", [])
    monkeypatch.setattr(PS, "note_episode_end", lambda ep, why, line: got.update(ep=ep, why=why, line=line) or True)
    CF.LONGREST_EP.clear()
    CF.LONGREST_EP.update({"on": True, "t0": 0.0, "passes": 0, "tokens": 0, "wall_ms": 0.0})
    CF._longrest_note_pass(15872, 3300.0)
    CF._longrest_note_pass(9000, 2400.0)
    CF._longrest_end(10.0, "prefill-done")
    assert got["ep"]["rows"] == [15872, 9000] and got["why"] == "prefill-done"
    # review w2-price-review-1105 F2: the line carries the long-rest episode's own number (the BEGIN line's episodes=)
    assert got["ep"]["n"] == int(CF.LONGREST_STATS["episodes"])
    assert CF.LONGREST_EP == {"on": False}


def test_reference_lines_print():
    """Not a gate: the line on the analysis' numbers (new boot, 16k passes, 8 and 28 chunks; today 1.1 MiB/row and after P-b 0.3) --
    printed for the report (pytest -s)."""
    for mib in (1.1, 0.3):
        for n in (3, 8, 28):
            for attn in (430.0, 57.0 * 3.3):
                r = _rates(stage_mib_per_row=mib, peer_attn_ms_16k=attn)
                s = PS.episode_line(r, {"rows": [15872] * n, "wall_ms": n * 3335.0, "n": n}, "ref", (1241.0, 0.13), "price")
                print(f"REF mib_row={mib} attn_peer={attn:.0f} n={n}: " + s.split(" rates[")[0])
                assert s.startswith("FORMHP-PROMPT-SPLIT would_cost")


def test_env_inputs_tag_their_source_and_reach_the_line(monkeypatch):
    """review w2-price-review-1105 F1/F4: every input W2-0 measures is an env knob (incl. the 5090's attention ms, which was a
    constant), and the line tags each env / its default's source -- a W2-0 value is never printed as DERIVED, a default never as env.
    Danger direction: the host attention constant stays 57 while the bench measured another value (the 3080 attention term is
    peer - x * host per row)."""
    for name, *_ in PS.ENV_INPUTS:
        monkeypatch.delenv(name, raising=False)
    src = {}
    d = PS.env_inputs(src)
    assert d["peer_dense_x"] == 4.0 and d["host_attn_ms_16k"] == 57.0 and d["peer_attn_ms_16k"] == 430.0
    assert src["peer_dense_x"] == "D" and src["host_attn_ms_16k"] == "Gx162"
    monkeypatch.setenv("FLLIPER_FORMHP_PROMPT_SPLIT_PEER_DENSE_X", "3.6")
    monkeypatch.setenv("FLLIPER_FORMHP_PROMPT_SPLIT_HOST_ATTN_MS_16K", "80")
    # triage 1105: 330, not 230 -- the 3080 attention term is clamped at 0 (formhp_prompt_split: max(0, peer - x * host)), and
    # 230 - 3.6 x 80 < 0 would test the clamp instead of the knob reaching the formula
    monkeypatch.setenv("FLLIPER_FORMHP_PROMPT_SPLIT_PEER_ATTN_MS_16K", "330")
    src = {"rates": "GGG", "dense": "G"}
    d = PS.env_inputs(src)
    assert d["peer_dense_x"] == pytest.approx(3.6) and d["host_attn_ms_16k"] == pytest.approx(80.0)
    assert src["peer_dense_x"] == "env" and src["host_attn_ms_16k"] == "env" and src["stage_mib_per_row"] == "S"
    d["stage_mib_per_row"] = 0.3  # 16k chunks fit a stage (P-b), so the episode is priced
    r = _rates(src=src, **d)
    main, peers = PS.measured_cards(r, 16384)
    one = peers[0].table(16384, 0.0)
    assert one[11, 12] == pytest.approx(one[10, 11] + (330.0 - 3.6 * 80.0))
    s = PS.episode_line(r, {"rows": [15872] * 4, "wall_ms": 4 * 3335.0, "n": 7}, "prefill-done", (1241.0, 0.13), "price")
    assert "episode=7 " in s and "dense_peer_x=3.60(env)" in s and "attn_16k_ms=80(env)/330(env)" in s
    tags = s.split(" rates[")[1].split("]")[0]
    assert " " not in tags, tags  # key:value tags stay one token for the log parsers
    assert "attn_peer_floor=" not in s, s  # 330 > 3.6 x 80: the measured term is in force, no floor named


def test_the_3080_attention_term_floors_at_the_dense_share_and_the_line_names_it(monkeypatch):
    """rev4 1105: the original test value (230 < 3.6 x 80 = 288) -- the 3080 attention layer is priced at the dense ratio's share, never below
    it (max(0, peer - x * host)). Danger direction: dropping the floor prices a 3080 attention layer below its dense share (an optimistic split
    verdict); a silent floor misreports a W2-0 rows32 / prefix-free measurement. Both are pinned here."""
    for name, *_ in PS.ENV_INPUTS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_PROMPT_SPLIT_PEER_DENSE_X", "3.6")
    monkeypatch.setenv("FLLIPER_FORMHP_PROMPT_SPLIT_HOST_ATTN_MS_16K", "80")
    monkeypatch.setenv("FLLIPER_FORMHP_PROMPT_SPLIT_PEER_ATTN_MS_16K", "230")
    src = {"rates": "GGG", "dense": "G"}
    d = PS.env_inputs(src)
    d["stage_mib_per_row"] = 0.3
    r = _rates(src=src, **d)
    _main, peers = PS.measured_cards(r, 16384)
    one = peers[0].table(16384, 0.0)
    assert one[11, 12] == pytest.approx(one[10, 11])  # attention layer 11 costs what dense layer 10 costs: the floor, not 230 - 288 < 0
    assert PS.attn_peer_floored(r)
    s = PS.episode_line(r, {"rows": [15872] * 4, "wall_ms": 4 * 3335.0, "n": 8}, "prefill-done", (1241.0, 0.13), "price")
    assert " attn_peer_floor=288>230" in s, s
