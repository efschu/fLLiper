# SPDX-License-Identifier: Apache-2.0
"""formhp-v100set-1110: the merge of the V100 / 3080 work of 10.11. on ONE code (the rule: host, 3080 and V100 share one source tree, nothing twice).

(1) the live eager line is ONE mechanism (formhp_peer_pfpieces.eager_live_line): the V100 peer writes ``V100 EAGER ...`` and the 3080 peer ``3080 EAGER ...`` with the
    same fields, the 1st and every 64th event of a reason, a count never a clock; the 3080 names the prefill defect (``prefill_defect:<key>``) or the decode graph's last
    soft decline
(2) the bucket fallback (substitute / bucket_up) is the SHARED route: both cards' PrefillGraphs resolve to the same function object
(3) the 3080 decides "prefill window?" by formhp_rows.window_class like the V100 (formhp-v100bs32-1109 review G3)
"""
from __future__ import annotations

import inspect
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_formhp_peer_pfgraph_1110 as T  # noqa: E402,F401  (the 3080 stand-ins: make / Wire / rand_chunks ...)
import test_formhp_v100eagerlive_1110 as EL  # noqa: E402  (the V100 peer stand-ins: _peer / _live / _real_pfg ...)
from flliper.srt import formhp_peer_graph as pg  # noqa: E402
from flliper.srt import formhp_construct as fc  # noqa: E402
from flliper.srt import formhp_plan as fp  # noqa: E402
from flliper.srt import formhp_rows as R  # noqa: E402
from flliper.srt import formhp_vram_ledger as vl  # noqa: E402
from flliper.srt import formhp_worker_forward as fw  # noqa: E402
from flliper.srt.layers.moe import formhp_peer_pfpieces as pfp  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_peer as P  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")


def _field(line, key):
    for w in line.split():
        if w.startswith(key + "="):
            return w.split("=", 1)[1]
    raise AssertionError(f"{key} not in {line!r}")


def _serving(monkeypatch, **kw):
    """The 3080 pieces + a runtime stand-in that runs the REAL ``FormhpPeerRuntime._serve_rest`` (decode graph declines, the pieces are asked, then the eager loop)."""
    pieces, pf, experts, ex, rt, gr, logs, led = T.make(monkeypatch, **kw)
    gr.last_decline = ""
    rt._test_logs = logs
    rt.graph = types.SimpleNamespace(serve_round=lambda: None, pf=pieces, last_decline="")
    rt.rounds_served = 0
    rt.serve_layer = lambda layer: (rt._cursor.advance(), 5)[1]
    rt._eager_live_note = types.MethodType(fw.FormhpPeerRuntime._eager_live_note, rt)
    lines = []
    monkeypatch.setattr(fw.logger, "info", lambda fmt, *a: lines.append(fmt % a if a else fmt))

    def round_(rows, n_chunks=1):
        rt._cursor.next_layer = 0
        rt._cursor.broken = None
        ex.flag = 5
        ex.header = (pg.seq_of(rt._cursor.round, 0, T.LAYERS), 0, n_chunks, rows)
        pf.wire = T.Wire(T.rand_chunks([rows] * n_chunks))
        return fw.FormhpPeerRuntime._serve_rest(rt, T.LAYERS)

    return pieces, rt, lines, round_


def _live(lines):
    return [x for x in lines if x.startswith("3080 EAGER ")]


# ---------------------------------------------------------------------------------------------------------------------------------- (1) the live eager line
def test_1_a_noted_prefill_defect_is_counted_and_its_one_line_is_the_shared_note_eager(monkeypatch):
    pieces, rt, lines, round_ = _serving(monkeypatch, pull=True)   # the pull transport: the pieces refuse every window, the eager loop serves it
    for _ in range(130):
        round_(300)
    assert not _live(lines), "no second line: PrefillGraphs.note_eager wrote this window's line (1st, 64th, 128th)"
    assert rt._eager_by_reason == {"prefill_defect:pull_partials": 130}, "counted under the named reason"
    assert len([x for x in rt._test_logs if "FORMHP-PEER-PFGRAPH EAGER" in x]) == 3, "the shared note_eager line: 1st, 64th, 128th"
    assert pieces.pfg.stats["eager_prefill"] == 130


def test_1b_a_decode_graph_decline_without_a_prefill_defect_is_named_by_the_decline(monkeypatch):
    pieces, rt, lines, round_ = _serving(monkeypatch)
    rt.graph.last_decline = "ctrl"
    round_(5)                                                     # a decode-size window: not the pieces', the eager loop serves it
    live = _live(lines)
    assert len(live) == 1 and _field(live[0], "reason") == "ctrl" and _field(live[0], "total") == "1", live
    assert _field(live[0], "bs") == "-" and _field(live[0], "rank") == "1" and "seat=" not in live[0], "a 3080 peer has no seat number"
    rt.graph.last_decline = "rows"
    round_(5)
    live = _live(lines)
    assert len(live) == 2 and _field(live[1], "reason") == "rows" and _field(live[1], "total") == "2", live      # a new reason is named at once, total counts all
    assert pieces.pfg.stats["eager_prefill"] == 0, "not a prefill defect"
    for _ in range(63):
        round_(5)
    live = _live(lines)
    assert [_field(x, "n") for x in live if _field(x, "reason") == "rows"] == ["1", "64"], "the 1st and the 64th of a reason"


def test_1c_a_window_the_pieces_serve_writes_no_eager_line_and_a_cause_never_carries_over(monkeypatch):
    pieces, rt, lines, round_ = _serving(monkeypatch)
    assert round_(300) == 300                                     # served by the pieces: returns the rows of the window
    assert not _live(lines) and rt.rounds_served == 1
    pieces.pfg.off("a test reason")                              # the whole path off: every window is the named (noted) defect
    round_(300)
    assert not _live(lines) and rt._eager_by_reason == {"prefill_defect:pf_graph_off": 1}
    assert pieces.take_eager_cause() is None, "read once and cleared"
    pieces.pfg.off_why = None
    rt.graph.last_decline = "chunks"
    round_(5)
    assert _field(_live(lines)[-1], "reason") == "chunks", "the next round does not inherit the earlier cause"


def test_unequal_partial_bytes_no_longer_refuse_a_healthy_prefill_window(monkeypatch):
    # F1: a 100-row one-chunk window on no rung (mdr 256) is a PREFILL window for host and peers alike since S2a, so the pieces take it --
    # the host writes its partial in the prefill format too (partial_dtype goes through is_prefill_window). Unequal wire widths are no
    # refusal reason, and no named defect line is written: the window simply runs.
    pieces, rt, lines, round_ = _serving(monkeypatch, g=T.geometry(max_decode_rows=256, decode_buckets=tuple(range(1, 65)) + (128, 256),
                                                                  prefill_partial_bytes=4, decode_partial_bytes=2, partial_slot_bytes=4))
    assert round_(100) == 100, "the pieces serve the window the decode graph declined"
    assert not _live(lines) and rt.rounds_served == 1
    assert pieces.pfg.stats["eager_prefill"] == 0


def test_1d_the_v100_and_the_3080_write_the_same_fields_through_the_same_function(monkeypatch):
    assert P._pfpieces is pfp or P._pfpieces.eager_live_line.__code__.co_code == pfp.eager_live_line.__code__.co_code
    by_v, by_3 = {}, {}
    v = P._pfpieces.eager_live_line(by_v, "rows_gt_buckets", 100, 1, 7, rank=3, seat=1, label="V100 EAGER", every=P.EAGER_LIVE_EVERY)
    t = pfp.eager_live_line(by_3, "rows_gt_buckets", 100, 1, 7, rank=1, label="3080 EAGER")
    assert v == "V100 EAGER reason=rows_gt_buckets bs=- rows=100 chunks=1 n=1 total=7 rank=3 seat=1", v     # the line the watchers grep, byte for byte
    assert t == "3080 EAGER reason=rows_gt_buckets bs=- rows=100 chunks=1 n=1 total=7 rank=1", t
    for _ in range(62):
        assert pfp.eager_live_line(by_3, "rows_gt_buckets", 100, 1, 8, rank=1) is None
    assert pfp.eager_live_line(by_3, "rows_gt_buckets", 100, 1, 8, rank=1) is not None      # the 64th


def test_1e_the_live_line_sits_between_the_pieces_and_the_eager_loop(monkeypatch):
    src = inspect.getsource(fw.FormhpPeerRuntime._serve_rest)
    assert src.index("pf.serve_window(self)") < src.index("self._eager_live_note(pf)") < src.index("for layer in range(self._cursor.next_layer, L)"), \
        "the live line is written after the pieces declined and before the eager loop"


# ---------------------------------------------------------------------------------------------------------------------------------- (2) one route
def test_2_the_bucket_fallback_is_the_shared_route_of_both_cards(monkeypatch):
    # the V100 peer loads the pattern file BY PATH (python -I): the same FILE, a second module object; its subclass defines none of the shared methods
    assert os.path.samefile(P._pfpieces.__file__, pfp.__file__)
    shared = ("route", "substitute", "join_refusal", "note_up", "_complete", "note_eager", "note_window", "capture", "effect_line")
    assert not [n for n in shared if n in P.PrefillGraphs.__dict__], "the V100 subclass restates nothing of the shared pattern"
    assert inspect.getsource(P._pfpieces.PrefillGraphs.route) == inspect.getsource(pfp.PrefillGraphs.route)
    pieces, *_ = T.make(monkeypatch, build_only=True)
    assert type(pieces.pfg) is pfp.PrefillGraphs and pieces.pfg.route.__func__ is pfp.PrefillGraphs.route
    assert P.PrefillGraphs.NO_SUBSTITUTE == "NONE (join refused)" and pfp.PrefillGraphs.NO_SUBSTITUTE == "NONE (eager defect path)"


def test_2b_a_3080_window_of_a_failed_bucket_is_counted_up_once_named_and_never_eager(monkeypatch):
    pieces, pf, experts, ex, rt, gr, logs, led = T.make(monkeypatch, build_only=True)
    real = pieces._piece_body

    def flaky(L, B):
        if B == 256 and T.FakeGraph.capturing is not None:
            raise RuntimeError("cudaErrorStreamCaptureInvalidated (test)")
        real(L, B)

    monkeypatch.setattr(pieces, "_piece_body", flaky)
    gr.state.arm_dry()
    pieces.capture(T.POOL0)
    gr.state.clear_dry()
    for seed in (1, 2, 3):
        assert T.window(pieces, pf, ex, rt, T.rand_chunks([200], seed=seed)) == 200
    st = pieces.pfg.stats
    assert st["bucket_up"] == 3 and st["eager_prefill"] == 0 and st["hist"] == {512: 3}
    assert len([x for x in logs if " UP " in x]) == 1
    assert "bucket_up=3" in pieces.pfg.effect_line()


# ---------------------------------------------------------------------------------------------------------------------------------- (3) window_class on the 3080
def _many_seats(monkeypatch, **gkw):
    """A 3080 peer of a 32-seat form: max_decode_rows 256, decode rungs 1..64 + 128 + 256 (no rung between 65 and 127). Since S2a the SAME ladder
    rides in the geometry (boot-agreed), so the geometry's ``is_prefill_window`` IS the peers' ``window_class`` -- one source on both sides."""
    ladder = tuple(range(1, 65)) + (128, 256)
    pieces, pf, experts, ex, rt, gr, logs, led = T.make(monkeypatch, g=T.geometry(max_decode_rows=256, decode_buckets=ladder, **gkw))
    gr.rows = ladder
    return pieces, pf, experts, ex, rt, gr, logs


def test_3_a_one_chunk_window_on_no_decode_rung_above_the_floor_runs_under_a_prefill_piece(monkeypatch):
    pieces, pf, experts, ex, rt, gr, logs = _many_seats(monkeypatch)
    assert R.window_class(100, 1, 256, gr.rows) == "prefill"
    assert T.window(pieces, pf, ex, rt, T.rand_chunks([100], seed=5)) == 100, "65..mdr rows on no rung: a prefill piece, not the eager loop"
    assert pieces.pfg.stats["hist"] == {R.prefill_bucket_for(pieces.ladder, 100, 1): 1} and pieces.pfg.stats["eager_prefill"] == 0
    # on a decode rung / below the floor: the decode graph's, not this path's
    for rows in (7, 64, 128, 256):
        pf.wire = T.Wire(T.rand_chunks([rows]))
        ex.header = (pg.seq_of(rt._cursor.round, 0, T.LAYERS), 0, 1, rows)
        rt._cursor.next_layer = 0
        assert pieces.serve_window(rt) is None, rows
    assert pieces.pfg.stats["windows"] == 1
    # several chunks and rows above mdr stay the wire class's
    assert T.window(pieces, pf, ex, rt, T.rand_chunks([300], seed=6)) == 300


def test_3b_unequal_partial_bytes_no_longer_take_the_window_from_the_pieces(monkeypatch):
    pieces, pf, experts, ex, rt, gr, logs = _many_seats(monkeypatch, prefill_partial_bytes=4, decode_partial_bytes=2, partial_slot_bytes=4)
    pf.wire = T.Wire(T.rand_chunks([100]))
    ex.header = (pg.seq_of(rt._cursor.round, 0, T.LAYERS), 0, 1, 100)
    rt._cursor.next_layer = 0
    assert pieces.serve_window(rt) == 100, "one source: the geometry's class decides, the wire widths do not"
    assert pieces.pfg.stats["windows"] == 1 and pieces.pfg.stats["eager_prefill"] == 0
    assert pieces.take_eager_cause() is None                     # no named defect for a window that simply runs


def test_3c_the_decision_is_the_geometry_method_not_a_private_copy():
    src = inspect.getsource(T.PFG.PeerPfPieces._pieces_serve)
    assert src.count("is_prefill_window(") == 1                  # the geometry's own verdict, ONE call, no second copy of the rule
    assert "window_class(" not in src and "gr.rows" not in src   # no restated ladder next to it
    assert "_pieces_serve(dense0, h_n)" in inspect.getsource(T.PFG.PeerPfPieces.serve_window)


# ---------------------------------------------------------------------------------------------------------------------------------- (4) review follow-ups of formhp-v100eagerlive-1110
def test_4a_E1_a_prefill_defect_is_counted_under_its_own_cause_not_as_rows_gt_buckets(monkeypatch):
    M = EL.P
    out = EL._capture_log(M, monkeypatch)
    pf = EL._real_pfg(M, [])                                   # nothing captured: a defect window
    p = EL._peer(M, monkeypatch, [(EL.SOFT_ROWS, 20, 1), (EL.SOFT_ROWS, 5, 1), (EL.SOFT_CHUNKS, 5, 1)], pfg=pf, graphs=(8,),
                 g_extra=dict(decode_partial_bytes=2, prefill_partial_bytes=2))
    p.g.is_prefill = lambda rows, n: int(n) > 1 or int(rows) > 16
    M.V100Peer._serve_loop(p)
    st = p.stats
    assert [EL._field(x, "reason") for x in EL._live(out)] == ["rows_gt_buckets", "soft_chunks"], out      # the defect's line is the shared note_eager's
    assert st["eager_by_reason"] == {"prefill_defect:pieces_missing": 1, "rows_gt_buckets": 1, "soft_chunks": 1}
    # the old counter now means the same as the live reason (it counted the defect window too before)
    assert st["eager_rows_gt_buckets"] == st["eager_by_reason"]["rows_gt_buckets"] == 1 and st["eager_rows_max"] == 5
    assert st["eager_soft"] == 1 and st["eager_prefill_defect"] == 1
    assert st["eager_rounds"] == st["eager_rows_gt_buckets"] + st["eager_soft"] + st["eager_prefill_defect"] == 3


def test_4b_E2_the_breakdown_rides_the_feature_effect_fields(monkeypatch):
    p = EL._peer(EL.P, monkeypatch, [])
    p.graphs = {8: None}
    p.stats.update(eager_rounds=5, rounds=100, graph_rounds=95, eager_prefill_defect=2, eager_by_reason={"soft_chunks": 1, "prefill_defect:bucket_missing": 2, "rows_gt_buckets": 2})
    f = EL.P.V100Peer._eager_fields(p)
    assert "eager_by=prefill_defect:bucket_missing:2,rows_gt_buckets:2,soft_chunks:1" in f and "eager_prefill_defect=2" in f, f
    p.stats["eager_by_reason"] = {}
    assert "eager_by=-" in EL.P.V100Peer._eager_fields(p)


def test_4c_M_a_unequal_partial_bytes_window_is_prefill_on_both_sides(monkeypatch):
    # formhp-pfrefuse-v100-1110: the SAME ladder decides on BOTH sides -- the real Geometry (the handshake's decode_buckets) classes the 100-row gap window
    # as PREFILL even when the decode/prefill partial formats differ; the old named defect "partial_bytes_unequal" is gone with that
    from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry
    M = EL.P
    out = EL._capture_log(M, monkeypatch)
    p = EL._peer(M, monkeypatch, [(EL.SOFT_ROWS, 100, 1)], pfg=EL._real_pfg(M, [], ladder=(128, 256)), graphs=(8, 128),
                 g_extra=dict(decode_partial_bytes=2, prefill_partial_bytes=4))
    p.g = M.Geometry(host_rank=0, peers=(1, 2, 3), hidden_size=8, top_k=10, dtype_bytes=2, max_decode_rows=128, prefill_sub_chunk_rows=256, buffer_depth=4,
                     layers_per_round=2, window_bytes=1 << 16, max_uses_per_window=8, prefill_partial_bytes=4, decode_partial_bytes=2, partial_slot_bytes=4, decode_buckets=(8, 128))
    assert p.g.is_prefill(100, 1) is True and p.g.partial_bytes(100, 1) == p.g.prefill_partial_bytes, p.g.decode_buckets
    gx = FormhpExchangeGeometry(host_rank=0, peers=(1, 2, 3), hidden_size=8, top_k=10, dtype_bytes=2, max_decode_rows=128, prefill_sub_chunk_rows=256, buffer_depth=4,
                                layers_per_round=2, window_bytes=1 << 22, max_uses_per_window=8, prefill_partial_bytes=4, decode_partial_bytes=2, partial_slot_bytes=4, decode_buckets=(8, 128))
    assert gx.is_prefill_window(100, 1) == p.g.is_prefill(100, 1) is True, "host and V100 say the SAME class for the gap window"
    M.V100Peer._serve_loop(p)
    live = EL._live(out)
    # the pieces branch: with NOTHING captured in this harness the shared note_eager names THAT (pieces_missing); the formats are never a cause again
    assert live == [] and p.stats["eager_by_reason"] == {"prefill_defect:pieces_missing": 1} and p.stats["eager_rows_gt_buckets"] == 0, (live, out, p.stats)
    assert not any("partial_bytes_unequal" in x for x in out), out
    # EQUAL formats decide the SAME way (one rule, no second branch)
    out.clear()
    p2 = EL._peer(M, monkeypatch, [(EL.SOFT_ROWS, 100, 1)], pfg=EL._real_pfg(M, [], ladder=(128, 256)), graphs=(8, 128),
                  g_extra=dict(decode_partial_bytes=2, prefill_partial_bytes=2))
    p2.g = M.Geometry(host_rank=0, peers=(1, 2, 3), hidden_size=8, top_k=10, dtype_bytes=2, max_decode_rows=128, prefill_sub_chunk_rows=256, buffer_depth=4,
                      layers_per_round=2, window_bytes=1 << 16, max_uses_per_window=8, prefill_partial_bytes=2, decode_partial_bytes=2, partial_slot_bytes=2, decode_buckets=(8, 128))
    M.V100Peer._serve_loop(p2)
    assert p2.stats["eager_by_reason"] == p.stats["eager_by_reason"], "equal formats change nothing: same class, same branch"


# ---------------------------------------------------------------------------------------------------------------------------------- (5) review of pf3080: B2a B2b B3
def test_5_B2a_the_peergraph_pool_line_ends_before_the_prefill_pieces_and_counts_the_trim_once():
    mib = 1 << 20
    # free before the warm-ups 5000, after the last DECODE capture 4930 (decode cost 70), after the pieces and before the trim 4800, after the trim 4850
    line = pg.graph_pool_line(1, 0, 15, 5000 * mib, 4800 * mib, 4850 * mib, {64: 5 * mib}, free_decode_end=4930 * mib, pieces_mib=40)
    assert "15 round graphs cost 70.0 MiB" in line and "prefill pieces booked apart: 40.0 MiB" in line and "gave back 50.0 MiB" in line, line
    assert "150" not in line, "the pieces (and the trim) are not in the ladder's figure"
    # without free_decode_end (a peer without pieces / the old call) the figure is unchanged: free0 - free_end
    assert "15 round graphs cost 150.0 MiB" in pg.graph_pool_line(1, 0, 15, 5000 * mib, 4800 * mib, 4850 * mib)
    assert pg.graph_pool_line(1, 0, 15, None, None, None, free_decode_end=1) is None


def test_5b_B2a_the_measurement_is_taken_before_the_pieces_capture_in_the_source():
    src = inspect.getsource(pg.FormhpPeerGraphRuntime.capture)
    assert src.index("free_decode_end = _device_free_bytes(") < src.index("self.pf.capture(pool)") < src.index("graph_pool_report(")
    assert "free_decode_end=free_decode_end" in src


def test_5c_B2b_mutant_the_old_wire_rule_only_leaves_the_hole(monkeypatch):
    def run():
        pieces, pf, experts, ex, rt, gr, logs = _many_seats(monkeypatch)
        assert T.window(pieces, pf, ex, rt, T.rand_chunks([70], seed=7)) == 70, "a 70-row window (mdr 256, no rung): a prefill piece"
        assert T.window(pieces, pf, ex, rt, T.rand_chunks([100], seed=8)) == 100
        assert T.window(pieces, pf, ex, rt, T.rand_chunks([128 + 1], seed=9)) == 129

    run()
    # since F1 `g.is_prefill_window(dense0, h_n)` is what _pieces_serve does -- equivalent, no longer a mutant; the real difference is the OLD wire-only rule
    m = T.mutant(T.PFG, "        if not self._pieces_serve(dense0, h_n):\n", "        if not (h_n > 1 or dense0 > self.mdr):\n", "pfg_old_rule")
    monkeypatch.setattr(T, "PFG", m)
    assert T.caught(run), "the old wire rule only (rows > mdr or several chunks) must turn the 70-row window red"
    monkeypatch.undo()


def test_5d_B3_the_reset_of_the_abort_word_is_under_test_mutant_without_it_is_caught(monkeypatch):
    def run():
        pieces, pf, experts, ex, rt, gr, logs, led = T.make(monkeypatch)
        assert T.window(pieces, pf, ex, rt, T.rand_chunks([300], seed=1)) == 300 and pieces.pfg.stats["windows"] == 1

    run()
    m = T.mutant(T.PFG, "        st[ST_ABORT].fill_(0)\n        self.pf_state[K[\"FORMHP_PF_K\"]]", "        self.pf_state[K[\"FORMHP_PF_K\"]]", "pfg_no_abort_reset")
    monkeypatch.setattr(T, "PFG", m)
    assert T.caught(run), "without the reset every piece drains on the soft word the declined armed wait left"
    monkeypatch.undo()


def test_5e_B3_MX4_the_window_is_ordered_behind_the_driver_work_and_the_driver_work_behind_the_window_in_the_source():
    src = inspect.getsource(T.PFG.PeerPfPieces._run_window)
    assert src.index("self.stream.wait_stream(cur_stream)") < src.index("self._arm_window(round_no, n_chunks)"), "the control records / tier-map edits are in before the first piece"
    fin = src[src.index("finally:"):]
    assert "cur_stream.wait_event(ev)" in fin, "later driver work (control records, the next round) is ordered behind the window, also when the wait raised"


# ---------------------------------------------------------------------------------------------------------------------------------- (6) B4 plan seed, N4 build try, cold gap line
def test_6_B4_the_prefill_pieces_are_a_named_plan_seed_in_the_peer_runtime_post(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PEER_PFGRAPH", raising=False)
    seed = fp.peer_pf_pieces_seed_mib()
    assert seed == 87.0     # qwen-1226: counted (four starts measured 58, 68, 76, 86)
    on = fp.peer_runtime_measured_mib()
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_PFGRAPH", "0")
    assert fp.peer_pf_pieces_seed_mib() == 0.0, "no pieces, no item"
    off = fp.peer_runtime_measured_mib()
    assert on - off == pytest.approx(seed), "the post (hence the expert space the plan leaves) carries the seed"


def test_6b_B4_the_ledger_item_is_the_one_the_capture_books_so_the_measurement_replaces_the_seed(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PEER_PFGRAPH", raising=False)
    assert T.PFG.LEDGER_ITEM == fp.PEER_PF_PIECES_ITEM
    src = inspect.getsource(vl.entries_for_card)
    assert "_fp.PEER_PF_PIECES_ITEM" in src and "peer_pf_pieces_seed_mib(_fmg.boot_geometry())" in src
    # the capture's book() under the same name REPLACES the plan's seed entry (one entry, the measured value)
    led = vl.CardLedger.__new__(vl.CardLedger)
    import threading

    led.entries, led._lock = {}, threading.RLock()
    led.book(fp.PEER_PF_PIECES_ITEM, 60.0, "capture", "plan peer runtime item (SEED)")
    led.book(T.PFG.LEDGER_ITEM, 37.5, "capture", "measured after the prefill piece capture")
    assert [e.mib for e in led.entries.values() if e.name == fp.PEER_PF_PIECES_ITEM] == [37.5] and len(led.entries) == 1


def test_6c_B4_the_seed_is_carved_from_the_peer_runtime_lump_in_the_plan_entries(monkeypatch):
    # formhp_vramledger's own solve fixture is heavy; the carve is a pure function of the lump, read from the source: the seed comes after the other runtime items and before the rest
    src = inspect.getsource(vl.entries_for_card)
    assert src.index('"runtime: idle plan gap (formb170g)"') < src.index("_fp.PEER_PF_PIECES_ITEM") < src.index('"runtime: idle non-expert (driver-reserved, context, torch)"')
    assert "(SEED, replaced by the measurement at the capture)" in src


def test_6d_N4_a_raising_pieces_build_takes_only_the_pieces_down():
    import ast
    import textwrap

    fn = ast.parse(textwrap.dedent(inspect.getsource(pg.attach_peer_graph))).body[0]
    inside = []
    for node in ast.walk(fn):
        if isinstance(node, ast.Try):
            for sub in ast.walk(ast.Module(body=node.body, type_ignores=[])):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and sub.func.attr == "build" and getattr(sub.func.value, "id", "") == "_pfg":
                    inside.append(node)
                    break
    assert inside, "the build is in a try"
    inside.sort(key=lambda n: n.end_lineno - n.lineno)      # the innermost try (the whole attach has an outer one with its stage variable)
    assert inside[0].end_lineno - inside[0].lineno < 12, "the pieces' build sits in its OWN small try, not only in the attach's outer one"
    inside = inside[:1]
    handler = inside[0].handlers[0]
    assert not any(isinstance(n, ast.Raise) for n in ast.walk(handler)), "the handler does not re-raise: the decode graph still captures"
    assert "gr.pf = None" in ast.unparse(handler) and "ROT build FAILED" in ast.unparse(handler)


class _Log:
    def __init__(self):
        self.errors = []

    def error(self, fmt, *a):
        self.errors.append(fmt % a)


def test_7_cold_gap_a_loud_rot_line_once_when_pieces_are_on_and_the_cold_share_attaches(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PEER_PFGRAPH", raising=False)
    pieces, *_ = T.make(monkeypatch, build_only=True)
    log = _Log()
    monkeypatch.setattr(fc, "logger", log)
    peer = types.SimpleNamespace(graph=types.SimpleNamespace(pf=pieces))
    assert fc._pf_cold_gap_line(peer, object(), 1) is True
    assert len(log.errors) == 1 and log.errors[0].startswith(
        "FORMHP-PEER-PFGRAPH ROT cold-share active: prefill windows fall back eager (gap pf3080-cold, not built)"), log.errors
    # no pieces: nothing falls back because of the share
    assert fc._pf_cold_gap_line(types.SimpleNamespace(graph=types.SimpleNamespace(pf=None)), object(), 1) is False
    assert fc._pf_cold_gap_line(types.SimpleNamespace(), object(), 1) is False
    pieces.pfg.off("refused by name already")
    assert fc._pf_cold_gap_line(peer, object(), 1) is False
    assert len(log.errors) == 1
    pieces.pfg.off_why = None
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_PFGRAPH", "0")      # the switch off: the old behaviour, no line (and no pieces in a real boot)
    assert fc._pf_cold_gap_line(peer, object(), 1) is False


def test_7b_cold_gap_is_wired_into_the_peer_cold_attach_and_the_windows_are_named_cold_share(monkeypatch):
    src = inspect.getsource(fc.attach_peer_cold)
    assert src.index("peer.cold = fpc.PeerColdExecutor(") < src.index("_pf_cold_gap_line(parts.peer, share, seat)")
    # the windows themselves stay named + counted: an active share is the reason ``cold_share`` on the eager line
    pieces, pf, experts, ex, rt, gr, logs, led = T.make(monkeypatch, cold=types.SimpleNamespace(share=types.SimpleNamespace(active=True)))
    assert T.window(pieces, pf, ex, rt, T.rand_chunks([300], seed=2)) is None
    assert pieces.take_eager_cause() == ("prefill_defect:cold_share", 300, 1, True)
    assert pieces.pfg.stats["eager_prefill"] == 1


# ---------------------------------------------------------------------------------------------------------------------------------- (8) review of ladder3080b: A1 text, swap_cascade source of the post
def test_8_A1_the_pool_line_names_the_exec_per_rung_as_the_only_seed_replacement_and_the_flat_pool_apart():
    mib = 1 << 20
    per_rung = {64: 100 * mib, 63: 3 * mib, 62: 3 * mib, 61: 4 * mib}      # the largest rung is captured first and builds the one shared pool
    line = pg.graph_pool_line(1, 0, 64, 5000 * mib, 4700 * mib, 4740 * mib, per_rung, seed_mib=4.0)
    assert "ONLY the exec per rung replaces the seed of the ledger entry 'runtime: peer decode graph ladder': 3.00 MiB" in line, line          # median of the 3 later rungs
    assert "100.00 MiB builds the one shared pool, which stays in the plan gap" in line and "not a per-rung cost and not a seed replacement" in line, line
    assert line.startswith("FORMHP-PEERGRAPH-POOL rank 1 seat 0: 64 round graphs cost 260.0 MiB of the card = 4.06 MiB per rung incl. its arm graph against the booked seed 4 MiB per rung")
    # without per-rung captures (a stand-in / the old call): the total / rungs is explicitly NOT the replacement
    line2 = pg.graph_pool_line(1, 0, 15, 5000 * mib, 4850 * mib, 4900 * mib)
    assert "replaced by the EXEC per rung ALONE, not by this total / rungs" in line2, line2


def test_8b_swap_cascade_reads_the_peer_post_from_the_process_plan(monkeypatch):
    from flliper.srt.layers.moe import formhp_swap_cascade as sc

    monkeypatch.setattr(fc, "_PROCESS_BOOT", None)
    assert sc.peer_runtime_pending_mib() == pytest.approx(fp.peer_runtime_measured_mib()), "no plan (a unit run): the formula"
    plan = types.SimpleNamespace(plan=types.SimpleNamespace(posts=types.SimpleNamespace(peer_runtime_gib=2.5)))
    monkeypatch.setattr(fc, "_PROCESS_BOOT", (plan, "t"))
    assert sc.peer_runtime_pending_mib() == pytest.approx(2.5 * 1024.0), "the booted plan's own post (ladder rungs, pieces seed, a caller's posts)"
    assert "pending = peer_runtime_pending_mib()" in inspect.getsource(sc)


def test_9_the_seat_bound_function_is_read_by_the_join_line_not_dead(monkeypatch):
    from flliper.srt.layers.moe import formhp_v100_host as vh

    src = inspect.getsource(vh.write_handshake)
    assert "decode_seat_budget_mib(_b[-1], ladder=_b)" in src and "named seat bound" in src
    # the per-bucket formula: 64 buckets of the 7xc3 form = DECODE_SEAT_BUDGET_MIB_AT_64 (3.9 + 80), 71 buckets at 32 seats
    assert vh.decode_seat_budget_mib(64) == pytest.approx(vh.DECODE_SEAT_BUDGET_MIB_AT_64, abs=0.2)
    assert vh.decode_seat_budget_mib(256, ladder=range(71)) == pytest.approx(15.7 + vh.decode_graph_pool_est_mib(71), abs=0.05)
