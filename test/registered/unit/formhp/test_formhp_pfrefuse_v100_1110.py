# SPDX-License-Identifier: Apache-2.0
"""formhp-pfrefuse-v100-1110: ONE window class on every side, ONE ladder in the handshake.

(1) the host's ``build_handshake`` takes the GEOMETRY's boot-agreed ladder first (``FormhpExchangeGeometry.decode_buckets``, S2a); the launch ladder
    (the ``decode_buckets`` argument of ``ladder_for_launch``) stays the fallback for geometries that carry none; the geometry section of the JSON keeps its fields (no new key)
(2) the peer's ``Geometry`` carries that same ladder (set by ``validate_handshake`` from the validated handshake list, NOT a wire field of the geometry section) and its
    ``is_prefill`` answers with the host's rule: wire rule first, then exactly ``formhp_rows.window_class`` over the ladder -- a table proves host / window_class / peer agree
(3) the gap window (one chunk, ``floor+1..max_decode_rows`` rows on no rung): the pieces serve it WITH the mirrored experts of the prefill view (g2l_pf), never without them;
    with the old wire-only rule the same check goes red (the mutant inside)
"""
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=25, suite="base-a-test-cpu")

import contextlib
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import torch  # noqa: E402
import pytest  # noqa: E402

import test_formhp_v100_join_1106 as jn  # noqa: E402   (the REAL handshake builder: _geometry / _tier_map / MAX_CELLS)
import test_formhp_v100_pfpass_1109 as PP  # noqa: E402  (make_peer / build / window: the piece harness on the CPU)
from flliper.srt import formhp_rows as R  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_host as vh  # noqa: E402
from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry  # noqa: E402

P = PP.P   # the peer module object (the same one pfpass drives)


def _geo(mdr=16, buckets=()):
    """The jn geometry with another decode top and (optionally) the boot-agreed ladder on it -- sized the way the exchange sizes itself."""
    base = dict(host_rank=0, peers=(1, 2, 3, 4), hidden_size=2560, top_k=10, dtype_bytes=2, max_decode_rows=mdr,
                prefill_sub_chunk_rows=2048, buffer_depth=4, layers_per_round=48, window_bytes=1, prefill_partial_bytes=2,
                decode_partial_bytes=2, partial_slot_bytes=2, decode_buckets=tuple(buckets))
    g = FormhpExchangeGeometry(**base)
    base["window_bytes"] = max(g.required_host_window_bytes, g.required_peer_window_bytes)
    return jn.geometry_with_control(FormhpExchangeGeometry(**base), jn.MAX_CELLS)


def _hs(g, buckets_arg):
    ctl_end = jn.ControlLayout.of(g, jn.MAX_CELLS).end
    return vh.build_handshake(geometry=g, rank=3, boot_id="pfrefuse-1110", tier_map=jn._tier_map(), prefill=True, max_cells=jn.MAX_CELLS, counter_base=0,
                              host_window={"kind": "shm", "path": "formhp-v100-host-r3.win", "size": ctl_end},
                              peer_window={"kind": "shm", "path": "formhp-v100-peer-r3.win"},
                              board_path="formhp-detach-golden.board", board_world=5, model_dir="/models/nf-nvfp4", deadline_s=300.0,
                              host_timeout_s=60.0, decode_buckets=buckets_arg, prefill_tiers=(5,))


# ---------------------------------------------------------------------------------------------------------------------------------- (1) ONE ladder in the handshake
def test_the_handshake_ladder_is_the_geometry_s_own_and_the_launch_list_is_only_the_fallback():
    # formhp-pfrefuse-v100-1110: geometry ladder wins when it carries one; a geometry WITHOUT one keeps the old behavior (argument, else the default ladder)
    hs = _hs(_geo(16, (1, 2, 3, 8, 16)), (1, 2, 4))
    assert hs["decode_buckets"] == [1, 2, 3, 8, 16], hs["decode_buckets"]
    hs2 = _hs(_geo(16, ()), (1, 2, 4))
    assert hs2["decode_buckets"] == [1, 2, 4], hs2["decode_buckets"]
    hs3 = _hs(_geo(16, ()), None)                       # neither: the default ladder up to the geometry's rows
    assert hs3["decode_buckets"] == list(R.decode_ladder(1, 1, rows=16, bs_sizes=(), cap=vh.MAX_DECODE_BUCKET)), hs3["decode_buckets"]
    # the geometry SECTION keeps its fields (the golden stays): the ladder rides the top-level key only
    assert "decode_buckets" not in hs["geometry"] and set(hs["geometry"]) == set(vh.GEOMETRY_FIELDS)


def test_the_pin_of_the_peer_graph_rows_env_lands_in_the_handshake_through_the_geometry(monkeypatch):
    """How the geometry gets its ladder (S2a): ``formhp_construct.peer_graph_rows_for`` with FLLIPER_FORMHP_PEER_GRAPH_ROWS set IS the ladder; build_handshake carries it."""
    from flliper.srt.formhp_construct import peer_graph_rows_for

    monkeypatch.setenv("FLLIPER_FORMHP_PEER_GRAPH_ROWS", "2,4,8")
    lad = peer_graph_rows_for(None, 16)
    assert tuple(lad) == (2, 4, 8), lad
    hs = _hs(_geo(16, lad), (1, 2, 4))                  # the launch list differs on purpose: the geometry's pin wins
    assert hs["decode_buckets"] == [2, 4, 8], hs["decode_buckets"]


# ---------------------------------------------------------------------------------------------------------------------------------- (2) host rule == peer rule
def test_the_peer_geometry_carries_the_handshake_ladder_and_both_sides_classify_identically(tmp_path):
    hs = jn._handshake(3, str(tmp_path))                # the REAL golden handshake (buckets 1, 2, 4, 6, 8; max_decode_rows 8)
    v = P.validate_handshake(hs)
    pg = v["geometry"]
    assert pg.decode_buckets == tuple(sorted(hs["decode_buckets"])) == (1, 2, 4, 6, 8), pg.decode_buckets
    assert "decode_buckets" not in P.GEOMETRY_FIELDS, "the ladder is NOT a wire field of the geometry section (the golden keeps its fields)"
    gd = hs["geometry"]
    gx = FormhpExchangeGeometry(**{f: (tuple(gd[f]) if f == "peers" else int(gd[f])) for f in vh.GEOMETRY_FIELDS},
                                decode_buckets=tuple(hs["decode_buckets"]))
    # ONE table, THREE rules: host (is_prefill_window), the shared classifier (window_class), the peer (Geometry.is_prefill from the validated handshake)
    for rows, n in ((1, 1), (2, 1), (3, 1), (4, 1), (5, 1), (6, 1), (7, 1), (8, 1), (9, 1), (16, 1), (2, 2), (8, 3)):
        host = gx.is_prefill_window(rows, n)
        shared = R.window_class(rows, n, gx.max_decode_rows, gx.decode_buckets) == "prefill"
        peer = pg.is_prefill(rows, n)
        assert host == shared == peer, (rows, n, host, shared, peer)
    # the gap rows on no rung (3, 5, 7 with the dense ladder of this boot) stay decode-class BELOW the floor of 8 rows: the floor of mdr=8 is min(8, 64) = 8
    assert pg.partial_bytes(9, 1) == pg.prefill_partial_bytes and pg.partial_bytes(3, 1) == pg.decode_partial_bytes


def test_without_a_ladder_the_old_wire_rule_alone_decides_both_sides():
    gx = FormhpExchangeGeometry(**dict(host_rank=0, peers=(1, 2, 3, 4), hidden_size=2560, top_k=10, dtype_bytes=2, max_decode_rows=128,
                                       prefill_sub_chunk_rows=2048, buffer_depth=4, layers_per_round=48, window_bytes=1 << 16, max_uses_per_window=64,
                                       prefill_partial_bytes=2, decode_partial_bytes=2, partial_slot_bytes=2))
    pg = P.Geometry(**dict(host_rank=0, peers=(1, 2, 3, 4), hidden_size=2560, top_k=10, dtype_bytes=2, max_decode_rows=128,
                           prefill_sub_chunk_rows=2048, buffer_depth=4, layers_per_round=48, window_bytes=1 << 16, max_uses_per_window=64,
                           prefill_partial_bytes=2, decode_partial_bytes=2, partial_slot_bytes=2))
    assert gx.decode_buckets == () and pg.decode_buckets == ()
    for rows, n in ((100, 1), (128, 1), (129, 1), (7, 2)):
        assert gx.is_prefill_window(rows, n) == pg.is_prefill(rows, n) == (int(n) > 1 or rows > 128), (rows, n)


# ---------------------------------------------------------------------------------------------------------------------------------- (3) the gap window serves WITH the mirror
def _cpu_cuda(monkeypatch):
    """The names ``_capture_prefill`` touches, stood in on the CPU (same setup as pfpass' cpu_cuda fixture)."""
    PP.FakeGraph.made = []
    PP.Rec.cur = None
    monkeypatch.setattr(torch.cuda, "stream", lambda s=None: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "CUDAGraph", PP.FakeGraph, raising=False)
    monkeypatch.setattr(torch.cuda, "Event", PP.FakeEvent, raising=False)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev=None: (9_000 << 20, 16 << 30))


def check_gap_window_serves_with_the_mirror(monkeypatch):
    _cpu_cuda(monkeypatch)
    # mdr 128, the boot's decode ladder 8/16/32/64: the one-chunk window of 100 rows sits on NO rung, above the floor -- formhp-pfrefuse-v100-1110: PREFILL on both sides
    p, host = PP.make_peer(monkeypatch, tiers=(5,), mdr=128, g_kw=dict(decode_buckets=(8, 16, 32, 64)))
    p.g2l_pf[0, 77] = 5                                 # the mirrored expert (77): in the PREFILL view only, never in the decode view
    assert int(p.lib.g2l[0, 77]) == 0                   # the decode view (FakeLib: zeros) does not hold it
    p._capture_prefill()                                # what PP.build does, with the mirror view armed before the capture
    assert PP.window(p, host, [(100, 100)]) is True, "the pieces take the gap window (the host sends it as a prefill window too)"
    assert p.lib.g2l_seen and all(g is p.g2l_pf and g is not p.lib.g2l for g in p.lib.g2l_seen), "the expert pass runs on the PREFILL view -- the mirrored expert is in the computation"
    assert {b for b in host.pass_widths} == {128} and len(host.pass_widths) == 48, host.pass_widths[:4]   # ceil of the ladder rung >= 100 rows
    assert all(int(host.partials[(L, 0)].shape[0]) == 100 for L in range(48))


def test_the_gap_window_is_prefill_for_the_pieces_and_computes_with_the_mirrored_experts(monkeypatch):
    check_gap_window_serves_with_the_mirror(monkeypatch)     # the real code: green
    # mutant (formhp-pfrefuse-v100-1110): the old wire-only rule -- the gap window would fall through and the mirrored expert would be MISSING from the count
    monkeypatch.setattr(P.Geometry, "is_prefill", lambda self, rows, n: int(n) > 1 or int(rows) > self.max_decode_rows)
    assert PP.caught(check_gap_window_serves_with_the_mirror, monkeypatch), "with the old rule the 100-row window is no prefill window for the peer"


def test_the_serve_loop_and_pieces_still_take_every_normal_window(monkeypatch):
    # the rule change must not move the classes that were already agreed: decode rungs, chunked windows, rows above max_decode_rows
    _cpu_cuda(monkeypatch)
    p, host = PP.make_peer(monkeypatch, mdr=128, g_kw=dict(decode_buckets=(8, 16, 32, 64)))
    p._capture_prefill()
    assert PP.window(p, host, [(2048, 2048), (50, 50)]) is True          # several chunks: the wire rule
    assert PP.window(p, host, [(129, 129)]) is True                      # above max_decode_rows: the wire rule
    assert PP.window(p, host, [(32, 32)]) is False, "rows ON a rung: decode class on every side -- the pieces do not take it"
