# SPDX-License-Identifier: Apache-2.0
"""formhp-v100eager-1109 (b1): the V100 seats' graph buckets follow the real widest verify window (max_running x tokens_per_bs) up to 64 rows: EVERY row
count 1..hi has its graph (as 1..48 had), so no window of the host's compaction / short extends is eager; hi is 48 at max_running 6 and 64 at 8 (48 was
6 x 8, nothing else).

The old quadratic cost (one DecodeWork per row count: 64 rows = 128 MiB per seat, 128 = 506, 256 = 2 GiB; planner's recount bs32-kosten-nachrechnung-1109)
is gone because the work buffers are ONE DecodeWork of the largest rung with a prefix view per row count (3.9 MiB at 64); the graphs share ONE pool, which the
peer MEASURES after its capture and the host books in the household (owner graph) and names on the seat's line.

(0) the ladder has ONE source (formhp_rows): 1..hi up to 64; above 64 the host CLAMPS with a WARNING (a padded ladder needs the kernel branch)
(1) max_running 8 -> 1..64 complete, 6 -> 1..48; the cap is the physical 64 everywhere
(2) the launch ladder is formhp_rows' own, the join runs it
(3) booked MiB: ONE instance, bytes per row = the real allocation, the seat's named bound at 64 rows; ONE DecodeWork with prefix views of the same address
(4) every row count 1..64 replays its graph (a gap in the list = eager_rows_gt_buckets rises)
(5) the pack kernel assumption behind the views is pinned
(6) the peer takes the ladder: the named cap, the capture measures its cost (V100-GRAPH-POOL, reply graph_mib), the household books it
"""
from __future__ import annotations

import ast
import contextlib
import importlib.util
import inspect
import os
import sys
import textwrap
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_v100eager_1109 as ea  # noqa: E402
from flliper.srt import formhp_rows as fr  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_experts as X  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_experts_gguf as XG  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_experts_int4 as XI  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_experts_tm as TM  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_host as vh  # noqa: E402

P = ea.P
#: the seat's named bound at 64 rows (host constant): ONE DecodeWork 3.9 MiB + the graph pool estimate 80 MiB (formhp-v100vramconst-1110: boot 7xc3 measured 70 / 76 MiB)
BOUND_MIB_AT_64 = vh.DECODE_SEAT_BUDGET_MIB_AT_64


def _sa(seats, tpb=8):
    return types.SimpleNamespace(speculative_algorithm="DFLASH", speculative_num_draft_tokens=tpb, max_running_requests=seats,
                                 cuda_graph_bs_decode=list(range(1, seats + 1)))


def _lad(rows):
    """the host's default launch-less ladder of ``rows`` (decode_buckets_for's own call)"""
    return list(fr.decode_ladder(1, 1, rows=rows, bs_sizes=(), cap=vh.MAX_DECODE_BUCKET))


def _ex(rows):
    return types.SimpleNamespace(geometry=types.SimpleNamespace(max_decode_rows=rows))


# ------------------------------------------------------------------------------------------------------------------------------ (0) one source
def test_0_the_ladder_has_ONE_source_in_formhp_rows_every_count_up_to_64():
    assert fr.decode_ladder(8, 8) == tuple(range(1, 65))
    assert fr.decode_ladder(6, 8) == tuple(range(1, 49))
    assert fr.decode_ladder(8, 4) == tuple(range(1, 33))
    assert fr.decode_ladder(1, 1) == tuple(range(1, 9))   # the protocol floor of 8 rows
    # above 64 rows (formhp-v100bs32-1109): every count to 64, then the host's own rungs bs x 8 of its seat ladder, the top last
    wide = fr.decode_ladder(16, 8)
    assert wide == tuple(range(1, 65)) + (80, 96, 128), wide
    # the host's list IS that function (no second formula, no second function in the host module)
    assert _lad(64) == list(fr.decode_ladder(8, 8))
    assert not hasattr(vh, "decode_ladder") and not hasattr(fr, "decode_ladder_rows")
    # formhp-ladder3080b-1110 (B2): the launch ladder goes through the one argument list (ladder_for_seats -> decode_ladder); only the launch-less default calls decode_ladder itself
    assert "_fr.ladder_for_seats(" in inspect.getsource(vh.ladder_for_launch) and "_fr.decode_ladder(" not in inspect.getsource(vh.ladder_for_launch)
    assert "decode_ladder(" in inspect.getsource(fr.ladder_for_seats) and "_fr.decode_ladder(" in inspect.getsource(vh.decode_buckets_for)


# ------------------------------------------------------------------------------------------------------------------------------ (1) the buckets
def test_1_max_running_8_gives_1_to_64_complete_and_6_gives_1_to_48():
    assert vh.ladder_for_launch(_ex(64), _sa(8)) == list(range(1, 65))
    assert vh.ladder_for_launch(_ex(48), _sa(6)) == list(range(1, 49))
    assert 56 in vh.ladder_for_launch(_ex(64), _sa(8)) and 64 in vh.ladder_for_launch(_ex(64), _sa(8))
    assert vh.decode_buckets_for(64) == list(range(1, 65)) and vh.decode_buckets_for(48) == list(range(1, 49))


def test_1b_the_buckets_are_not_a_fixed_number():
    for seats, top in ((3, 24), (6, 48), (8, 64)):
        rows = fr.decode_rows(_sa(seats), env_rows=0)
        assert rows == top
        assert vh.ladder_for_launch(_ex(rows), _sa(seats)) == list(range(1, top + 1))


def test_1c_the_cap_is_one_number_everywhere_and_it_is_the_kernels_limit():
    assert vh.MAX_DECODE_BUCKET == P.MAX_DECODE_BUCKET == fr.DOOR_ADAPTER_MAX_ROWS == 256   # formhp-v100bs32-1109: ONE cap, derived (test_formhp_v100bs32_1109)
    for mod in (X, XG, XI, TM):
        assert mod.DECODE_WORK_MAX_TOKENS == vh.MAX_DECODE_BUCKET, mod.__name__


def test_1d_above_the_cap_the_top_is_clamped_with_a_warning_never_silently(caplog):
    import logging

    caplog.set_level(logging.WARNING)
    got = vh.ladder_for_launch(_ex(256), _sa(40))   # 40 x 8 = 320 rows wanted; the exchange's geometry is already clamped to 256 by formhp_rows
    assert got[-1] == 256 and got[:64] == list(range(1, 65))
    msgs = [m for m in caplog.messages if "V100 buckets stop at 256" in m]
    assert len(msgs) == 1 and "320 rows" in msgs[0] and "run eager" in msgs[0], caplog.messages
    caplog.clear()
    vh.ladder_for_launch(_ex(64), _sa(8))   # 8 x 8 = 64: nothing to say
    vh.ladder_for_launch(_ex(256), _sa(32))   # 32 x 8 = 256: the cap itself, nothing to say
    assert not [m for m in caplog.messages if "V100 buckets stop" in m]
    assert vh.decode_buckets_for(400)[-1] == 256


def test_1e_the_join_runs_the_launch_ladder_into_the_handshake():
    src = inspect.getsource(vh.begin_early_join)
    assert "ladder = ladder_for_launch(ex, server_args)" in src and "decode_buckets=ladder" in src


# ------------------------------------------------------------------------------------------------------------------------------ (3) booked MiB
def test_3_the_booked_decode_work_is_the_peers_plan_term_and_under_the_seats_bound():
    lad = _lad(64)
    plan = X.vram_plan({0: [0, 1, 2]}, decode_ladder=lad)["decode"]
    assert plan == X.decode_work_bytes(64)   # ONE instance of the top rung
    assert vh.decode_work_mib(lad) == pytest.approx(plan / 2 ** 20) and vh.decode_work_mib(lad) == pytest.approx(3.93, abs=0.02)
    # the seat: DecodeWork + the graph pool's upper estimate stays under the named bound
    assert vh.decode_work_mib(lad) + vh.GRAPH_POOL_EST_MAX_MIB <= BOUND_MIB_AT_64
    # the per-count instances of the old design held 128 MiB of DecodeWork alone at 64 rows: the bound (work + the measured pool, 84) stays under that
    assert BOUND_MIB_AT_64 < 100.0
    assert BOUND_MIB_AT_64 >= 76.0 + vh.decode_work_mib(lad)   # formhp-v100vramconst-1110: and over the measured worst seat (7xc3: 76 MiB pool + the work)


def test_3b_the_bytes_per_row_are_the_real_allocation():
    assert not hasattr(vh, "DECODE_WORK_BYTES_PER_ROW") and X.decode_work_bytes(1) == 64328   # einecode S2 C16: the host asks the experts' one formula
    assert vh.decode_work_mib([16]) == X.decode_work_bytes(16) / float(1 << 20)
    for T in (1, 7, 64):
        w = X.DecodeWork(T, torch.device("cpu"))
        real = sum(t.numel() * t.element_size() for t in (w.ids, w.wv, w.xin, w.gmeta, w.inter, w.vout, w.out))
        assert real == X.decode_work_bytes(T), (T, real, X.decode_work_bytes(T))


def _unique_bytes(views):
    """The bytes of the distinct storages behind the views (what the card really holds for the work buffers)."""
    seen = {}
    for v in views:
        for name in ("ids", "wv", "xin", "gmeta", "inter", "vout", "out"):
            t = getattr(v, name)
            seen[(name, t.untyped_storage().data_ptr())] = t.untyped_storage().nbytes()
    return sum(seen.values())


def test_3c_ONE_instance_the_booked_bytes_of_the_built_work_stay_under_the_bound():
    lad = _lad(64)
    base, views = X.build_decode_work(X.work_tokens(lad), torch.device("cpu"))
    assert sorted(views) == list(range(1, 65))
    assert _unique_bytes(views.values()) == X.decode_work_bytes(64)   # ONE instance behind 64 views
    assert _unique_bytes(views.values()) / 2 ** 20 + vh.GRAPH_POOL_EST_MAX_MIB <= BOUND_MIB_AT_64
    # per-count instances (the old way) would hold 128 MiB: the bound above is what tells the two apart
    per_count = sum(X.decode_work_bytes(T) for T in lad) / 2 ** 20
    assert per_count > 120 and per_count + vh.GRAPH_POOL_EST_MAX_MIB > BOUND_MIB_AT_64


def test_3d_every_row_count_is_a_prefix_view_of_the_same_memory():
    lad = _lad(64)
    base, views = X.build_decode_work(X.work_tokens(lad), torch.device("cpu"))
    assert all(v.base is base for v in views.values())
    for T, v in views.items():
        for name in ("ids", "wv", "xin", "gmeta", "inter", "vout", "out"):
            assert getattr(v, name).data_ptr() == getattr(base, name).data_ptr(), (T, name)   # the same address
            assert getattr(v, name).is_contiguous()
        fresh = X.DecodeWork(T, torch.device("cpu"))   # the per-count geometry equals a dedicated instance's
        assert (v.T, v.G, v.tp, v.fb, v.chunks) == (fresh.T, fresh.G, fresh.tp, fresh.fb, fresh.chunks)
        assert v.ids.shape == fresh.ids.shape and v.xin.shape == fresh.xin.shape and v.out.shape == fresh.out.shape and v.gmeta.shape == fresh.gmeta.shape
        assert v.gmeta_last == base.gmeta.data_ptr() + 8 * (T - 1)
    with pytest.raises(X.V100ExpertsError):
        base.prefix(65)


def test_3e_the_lib_builds_the_work_through_build_decode_work_and_the_plan_books_one_instance():
    assert "self.work_max, self.work = build_decode_work(work_tokens(decode_ladder), dev)" in inspect.getsource(X.V100Experts.__init__)
    assert "DecodeWork(T, dev) for T" not in inspect.getsource(X.V100Experts.__init__)
    assert "base.prefix(T)" in inspect.getsource(X.V100Experts.work_for)
    assert "decode_work_bytes(max(work_tokens(decode_ladder)))" in inspect.getsource(X.vram_plan)
    # rows 1..16 are always views (partial); a launch with 8 rows still has them
    assert X.work_tokens(_lad(8)) == tuple(range(1, 17)) and X.work_tokens(None)[-1] == 64
    assert X.vram_plan({0: [0]}, decode_ladder=_lad(48))["decode"] == X.decode_work_bytes(48)
    with pytest.raises(X.V100ExpertsError):
        X.work_tokens([0, 8])
    with pytest.raises(X.V100ExpertsError):
        X.work_tokens([8, 257])


def test_3f_the_join_line_prints_the_booked_mib(caplog, tmp_path):
    import logging

    import test_formhp_v100_join_1106 as jn

    hs = jn._handshake(3, str(tmp_path))
    hs["decode_buckets"] = _lad(64)
    caplog.set_level(logging.INFO)
    vh.write_handshake(str(tmp_path), hs)
    line = [m for m in caplog.messages if "decode_buckets=" in m][0]
    assert "(64 graphs, rows 1..64; booked DecodeWork 3.9 MiB per seat" in line, line


def test_3g_the_haushalt_books_the_measured_graph_pools_as_owner_graph(monkeypatch):
    import time

    from flliper.srt import formhp_vram_haus as haus

    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS", "1")
    haus.reset_for_tests()
    try:
        word = (0xA5 << 56) | (1500 & 0xFFFF) | (7 << 48)
        haus.register_v100(3, lambda: (word, time.monotonic_ns()), total_mib=16384, label="t", plan_mib=13000, graph_mib=21.5, work_mib=3.9)
        h = haus.get(3)
        assert h is not None and abs(h.snapshot.owners.get(haus.GRAPH, 0.0) - 21.5) < 1e-6, h.snapshot.owners
        haus.register_v100(4, lambda: (word, time.monotonic_ns()), total_mib=16384, plan_mib=13000)   # no pool measured: no owner row
        assert haus.GRAPH not in haus.get(4).snapshot.owners
    finally:
        haus.reset_for_tests()


def test_3h_the_join_names_the_seats_booking_from_the_peers_reply():
    src = inspect.getsource(vh.register_v100_households)
    assert 'vram.get("graph_mib")' in src and 'vram.get("work_mib")' in src and "graph_mib=gmib" in src and "booked per seat" in src


# ------------------------------------------------------------------------------------------------------------------------------ (4) eager or graph
def test_4_every_row_count_1_to_64_replays_its_graph_nothing_is_eager(monkeypatch):
    lad = vh.ladder_for_launch(_ex(64), _sa(8))
    S = ea.SOFT_ROWS
    script = []
    for r in range(1, 65):
        script += [(S, r, 1), None]
    p = ea._peer(monkeypatch, script, graphs=lad)
    P.V100Peer._serve_loop(p)
    s = p.stats
    assert s["eager_rows_gt_buckets"] == 0 and s["eager_rows_max"] == 0 and s["eager_rounds"] == 0, s
    assert s["graph_rounds"] == 64


def test_4b_a_gap_in_the_bucket_list_makes_the_counter_rise(monkeypatch):
    """The detector the mutants rely on: a count without a graph is eager and counted by cause."""
    lad = [r for r in vh.ladder_for_launch(_ex(64), _sa(8)) if r != 37]
    S = ea.SOFT_ROWS
    p = ea._peer(monkeypatch, [(S, 37, 1), (S, 64, 1), None], graphs=lad)
    P.V100Peer._serve_loop(p)
    assert p.stats["eager_rows_gt_buckets"] == 1 and p.stats["eager_rows_max"] == 37


def test_4c_before_the_fix_56_and_64_were_the_eager_ones(monkeypatch):
    S = ea.SOFT_ROWS
    # the launch of the 7xc3 form: max_decode_rows 64, the ladder stops at 48 -> 56 and 64 are DECODE-class windows without a graph (not prefill windows: formhp-v100set-1110 counts
    # a prefill defect under its own cause, so the stand-in geometry must say 64 rows, not the ladder's top 48)
    p = ea._peer(monkeypatch, [(S, 56, 1), (S, 64, 1), None], graphs=list(range(1, 49)))
    p.g.max_decode_rows, p.g.is_prefill = 64, (lambda rows, n: int(n) > 1 or int(rows) > 64)
    P.V100Peer._serve_loop(p)
    assert p.stats["eager_rows_gt_buckets"] == 2 and p.stats["eager_rows_max"] == 64


# ------------------------------------------------------------------------------------------------------------------------------ (5) pack kernel
def test_5_the_pack_kernel_assumption_that_makes_the_views_safe_is_pinned_in_its_source():
    """The views overlap in memory; that is safe because each call rewrites everything it later reads (checked on the kernel 09.11.). Pin the facts so a
    kernel edit that stops writing a whole range fails here and not as a wrong result."""
    src = inspect.getsource(getattr(X._v100_decode_pack, "fn", X._v100_decode_pack))
    # review G3: ONE needle per store line -- the ids fill AND the weight fill must each cover all G x K entries (a stale foreign id with weight 0 is NaN with an inf)
    lines = [ln for ln in src.splitlines() if "tl.store(" in ln]
    ids_fill = [ln for ln in lines if "tl.store(out_ids + f," in ln]
    w_fill = [ln for ln in lines if "tl.store(out_w + f," in ln]
    assert len(ids_fill) == 1 and "tl.full((FB,), -1, tl.int32)" in ids_fill[0] and "mask=f < G * KK" in ids_fill[0], ids_fill
    assert len(w_fill) == 1 and "tl.zeros((FB,), tl.float32)" in w_fill[0] and "mask=f < G * KK" in w_fill[0], w_fill
    assert src.count("mask=f < G * KK") == 2
    assert "mask=tt < T" in src                                                                                        # gmeta: all T rows
    assert "out_x + gi * HH + col" in src                                                                              # activations: row gi < G
    red = inspect.getsource(getattr(X._v100_decode_reduce, "fn", X._v100_decode_reduce))
    assert "gmeta + t * 2" in red   # reads its own token's groups only


# ------------------------------------------------------------------------------------------------------------------------------ (6) the peer
def test_6_the_peer_names_the_cap_hands_the_ladder_to_the_lib_and_measures_the_capture():
    vsrc = inspect.getsource(P.V100Peer)
    assert "r > MAX_DECODE_BUCKET" in inspect.getsource(P) and "r > 64" not in inspect.getsource(P)
    assert 'decode_ladder=sorted(int(b) for b in v["buckets"])' in vsrc
    cap = inspect.getsource(P.V100Peer._capture)
    assert "V100-GRAPH-POOL" in cap and "mem_get_info" in cap and "per_bucket" in cap
    assert "pool=pool" in cap   # the graphs share ONE pool
    assert '"graph_mib"' in vsrc and '"work_mib"' in vsrc


def test_6b_the_capture_measure_is_outside_every_graph_capture():
    fn = ast.parse(textwrap.dedent(inspect.getsource(P.V100Peer._capture))).body[0]
    for w in ast.walk(fn):
        if isinstance(w, ast.With) and any("graph(" in ast.unparse(i.context_expr) for i in w.items):
            assert "mem_get_info" not in ast.unparse(w), "cudaMemGetInfo inside a graph capture (the heartbeat's rule)"


def test_6c_the_handshake_validation_uses_the_named_cap():
    assert "MAX_DECODE_BUCKET" in inspect.getsource(P.validate_handshake)


def test_6d_the_peer_imports_only_the_trees_modules_of_the_one_list_and_nothing_heavy():
    """einecode S2: the old 'peer imports no flliper' pin is replaced by the ONE exact list (test_formhp_nocpu_1108.PEER_TREE_MODULES) plus 'nothing heavy'."""
    import os
    import sys

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import test_formhp_nocpu_1108 as nc

    got = nc.peer_tree_modules(P.__file__)
    assert got == nc.PEER_TREE_MODULES, (sorted(set(got) - set(nc.PEER_TREE_MODULES)), sorted(set(nc.PEER_TREE_MODULES) - set(got)))
    tree = ast.parse(inspect.getsource(P))
    for n in ast.walk(tree):
        names = [a.name for a in n.names] if isinstance(n, ast.Import) else [n.module or ""] if isinstance(n, ast.ImportFrom) else []
        assert not any(m.split(".")[0] in ("transformers", "sglang", "sgl_kernel", "flashinfer", "msgspec", "vllm") for m in names), names
