# SPDX-License-Identifier: Apache-2.0
"""formhp-v100bs32-1109: the V100 seats run under a CUDA graph at 16 / 32 seats too (more than 64 decode rows) -- ONE code for host and V100.

(1) ONE ladder: ``formhp_rows.decode_ladder`` is the only function that builds a ladder; the host's seat ladder (``formhp_seats.default_ladder``) IS
    ``formhp_rows.seat_ladder``; no second ladder list in the tree (mutant: a second source is found)
(2) the ladder per launch: 6, 8, 16, 32 seats; every host replay (bs x block of the captured bs) is a V100 bucket, every bucket above 64 rows is a host replay,
    every count up to 64 has a graph (mutants: a gap in the ladder, a missing top)
(3) the handshake carries it: ``begin_early_join`` hands the launch ladder to the join, the handshake's ``decode_buckets`` == the host's ladder for 6 / 8 / 16 / 32
    seats (mutant: a handshake without buckets takes the default and is red above 64 rows)
(4) the handshake above 64 rows: built by the host, validated by the peer's own ``validate_handshake`` (256 rows), 257 refused, the cap is ONE number
(5) the caps are DERIVED from ``formhp_rows.DOOR_ADAPTER_MAX_ROWS`` (the experts' DECODE_WORK_MAX_TOKENS x4 forms + the fast form, the host's and the peer's
    MAX_DECODE_BUCKET, the route's lane cap); no literal cap in a V100 module (mutant: a literal 64 is found)
(6) padded rows (live rows < bucket rows): the fast form's pack kernel treats ids -1 as foreign (Triton interpreter against a python reference); the exact header
    check of the peer's wait kernels stays (a padded window carries the BUCKET's rows)
(7) route at T = 256: 2560 lanes stay in the route kernels (the torch chain is the named fallback only above); the int4 decode body never takes the eager dequant path
(8) DecodeWork: ONE instance of the top rung (15.7 MiB at 256 rows), prefix views; the per-seat booking at 32 seats
(9) the V100 seat cap falls when the V100 reports its row cap in the handshake reply; a peer that reports none keeps 64 rows
"""
from __future__ import annotations

import ast
import importlib.util
import inspect
import os
import pathlib
import re
import sys
import textwrap
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_v100eager_1109 as ea  # noqa: E402
import test_formhp_v100_join_1106 as jn  # noqa: E402
from flliper.srt import formhp_rows as fr  # noqa: E402
from flliper.srt import formhp_seats as FS  # noqa: E402
from flliper.srt import formhp_vram_haus as haus  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_experts as X  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_experts_gguf as XG  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_experts_int4 as XI  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_experts_tm as TM  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_forms as F  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_host as vh  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_route as R  # noqa: E402
from flliper.srt.layers.moe.formhp_control import geometry_with_control  # noqa: E402
from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry  # noqa: E402

P = ea.P
SRT = pathlib.Path(fr.__file__).resolve().parent
MOE = SRT / "layers" / "moe"
SEATS = (6, 8, 16, 32)


def _sa(seats, tpb=8, profile="ladder"):
    """The launch's server args: DFlash2 block 8; the decode graph list is the profile's (``--cuda-graph-bs-decode``): the host's seat ladder, or None = 1..seats."""
    bs = list(fr.seat_ladder(seats)) if profile == "ladder" else None
    return types.SimpleNamespace(speculative_algorithm="DFLASH", speculative_num_draft_tokens=tpb, max_running_requests=seats, cuda_graph_bs_decode=bs)


def _ex(rows):
    return types.SimpleNamespace(geometry=types.SimpleNamespace(max_decode_rows=rows, peers=(1, 2, 3, 4)))


def _geometry(rows):
    """jn._geometry() with the decode rows of the launch (the host's exchange: 256 rows = 32 seats x block 8)."""
    base = dict(host_rank=0, peers=(1, 2, 3, 4), hidden_size=2560, top_k=10, dtype_bytes=2, max_decode_rows=rows,
                prefill_sub_chunk_rows=2048, buffer_depth=4, layers_per_round=48, window_bytes=1, prefill_partial_bytes=2,
                decode_partial_bytes=2, partial_slot_bytes=2)
    p = FormhpExchangeGeometry(**base)
    base["window_bytes"] = max(p.required_host_window_bytes, p.required_peer_window_bytes)
    return geometry_with_control(FormhpExchangeGeometry(**base), jn.MAX_CELLS)


def _handshake(rows, buckets, rank=3):
    from flliper.srt.layers.moe.formhp_control import ControlLayout

    g = _geometry(rows)
    ctl_end = ControlLayout.of(g, jn.MAX_CELLS).end
    return vh.build_handshake(
        geometry=g, rank=rank, boot_id="bs32", tier_map=jn._tier_map(), prefill=True, max_cells=jn.MAX_CELLS, counter_base=0,
        host_window={"kind": "shm", "path": "formhp-v100-host-r3.win", "size": ctl_end}, peer_window={"kind": "shm", "path": "formhp-v100-peer-r3.win"},
        board_path="formhp-detach-bs32.board", board_world=5, model_dir="/models/nf-nvfp4", deadline_s=300.0, host_timeout_s=60.0, decode_buckets=buckets)


# ---------------------------------------------------------------------------------------------------------------------------------- (1) ONE ladder
def test_1_the_seat_ladder_and_the_row_ladder_have_one_source_in_formhp_rows():
    assert FS.default_ladder(32) == fr.seat_ladder(32) == (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 20, 24, 28, 32)
    assert FS.default_ladder(6) == (1, 2, 3, 4, 5, 6) and FS.default_ladder(9) == (1, 2, 3, 4, 5, 6, 7, 8, 9) and FS.default_ladder(14) == (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14)
    assert "formhp_rows.seat_ladder" in inspect.getsource(FS.default_ladder) and not hasattr(FS, "DEFAULT_LADDER")
    # no second ladder function: the V100 host has none, the old eager-branch name is gone, the seats module only delegates
    assert not hasattr(vh, "decode_ladder") and not hasattr(fr, "decode_ladder_rows")
    # formhp-ladder3080b-1110 (B2): ONE source for both cards = formhp_rows.ladder_for_seats (formhp-sitze16-1110); the V100 host calls ONLY it (no argument list of its own),
    # and ladder_for_seats calls decode_ladder -- the chain V100 host / 3080 construction -> ladder_for_seats -> decode_ladder stays enforced
    _lfl = inspect.getsource(vh.ladder_for_launch)
    assert "_fr.ladder_for_seats(" in _lfl and "_fr.decode_ladder(" not in _lfl
    assert "decode_ladder(" in inspect.getsource(fr.ladder_for_seats)


def _second_sources(texts):
    """Files (name -> text) that carry their own copy of the seat ladder list or define a ladder builder: formhp_rows alone may."""
    bad = []
    for name, txt in texts.items():
        if name != "formhp_rows.py" and re.search(r"\(\s*1,\s*2,\s*3,\s*4,\s*5,\s*6,\s*7,\s*8,\s*10,\s*12,\s*16", txt):
            bad.append((name, "the seat ladder list"))
        for m in re.finditer(r"^\s*def (decode_ladder\w*|default_ladder|seat_ladder|ladder_rows\w*)\(", txt, re.M):
            if not (name == "formhp_rows.py" and m.group(1) in ("decode_ladder", "seat_ladder")) and not (name == "formhp_seats.py" and m.group(1) == "default_ladder"):
                bad.append((name, "def " + m.group(1)))
    return bad


def test_1b_no_second_ladder_source_in_the_tree_and_a_mutant_is_found():
    files = {p.name: p.read_text() for d in (SRT, MOE) for p in d.glob("formhp_*.py")}
    assert "formhp_rows.py" in files and "formhp_v100_host.py" in files
    assert _second_sources(files) == []
    mutant = dict(files)
    mutant["formhp_v100_host.py"] += "\nLADDER = (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 20)\n"
    assert _second_sources(mutant) == [("formhp_v100_host.py", "the seat ladder list")]
    mutant = dict(files)
    mutant["formhp_v100_host.py"] += "\ndef decode_ladder_rows(rows):\n    return range(1, rows + 1)\n"
    assert _second_sources(mutant) == [("formhp_v100_host.py", "def decode_ladder_rows")]


# ---------------------------------------------------------------------------------------------------------------------------------- (2) the ladder per launch
LADDER = {
    6: tuple(range(1, 49)),
    8: tuple(range(1, 65)),
    16: tuple(range(1, 65)) + (80, 96, 128),
    32: tuple(range(1, 65)) + (80, 96, 128, 160, 192, 224, 256),
}


@pytest.mark.parametrize("seats", SEATS)
def test_2_the_ladder_of_a_launch_is_dense_to_64_then_the_hosts_rungs(seats):
    assert fr.decode_ladder(seats, 8) == LADDER[seats]
    assert fr.decode_ladder(seats, 8, bs_sizes=fr.seat_ladder(seats)) == LADDER[seats]
    assert max(LADDER[seats]) == fr.decode_rows(_sa(seats)) == seats * 8


def _check_complete(ladder, sa):
    """The two directions of 'the host's ladder == the V100's buckets': every host replay has a graph, and nothing above the dense part is a bucket without a host replay."""
    rows = fr.decode_rows(sa)
    tpb = fr.tokens_per_bs(sa)
    host = {b * tpb for b in fr._capture_bs(sa) if 0 < b * tpb <= rows}
    miss = sorted(host - set(ladder))
    extra = sorted(r for r in ladder if r > fr.V100_DENSE_ROWS and r not in host)
    dense_gaps = [r for r in range(1, min(rows, fr.V100_DENSE_ROWS) + 1) if r not in ladder]
    return miss, extra, dense_gaps


@pytest.mark.parametrize("seats", SEATS)
def test_2b_host_ladder_equals_v100_buckets_both_ways(seats):
    sa = _sa(seats)
    got = vh.ladder_for_launch(_ex(fr.decode_rows(sa)), sa)
    assert got == list(LADDER[seats])
    assert _check_complete(got, sa) == ([], [], [])


def test_2c_the_mutants_of_the_ladder_are_found():
    sa = _sa(32)
    good = list(LADDER[32])
    assert _check_complete([r for r in good if r != 160], sa)[0] == [160]            # a gap on a host rung (Leiterluecke)
    assert _check_complete([r for r in good if r != 256], sa)[0] == [256]            # the top missing
    assert _check_complete([r for r in good if r != 37], sa)[2] == [37]              # a hole in the dense part: an eager window
    assert _check_complete(good + [100], sa)[1] == [100]                             # a bucket nobody replays
    # the default (no launch ladder: a handshake without buckets) misses the rungs above 64 rows at 16 / 32 seats, and only there
    for seats in (16, 32):
        sa = _sa(seats)
        dflt = vh.decode_buckets_for(fr.decode_rows(sa))
        assert _check_complete(dflt, sa)[0] != []
    for seats in (6, 8):
        sa = _sa(seats)
        assert _check_complete(vh.decode_buckets_for(fr.decode_rows(sa)), sa) == ([], [], [])


def test_2d_without_a_decode_graph_list_every_seat_count_is_a_rung():
    """No ``--cuda-graph-bs-decode``: the host captures bs 1..seats, so the host's windows are every multiple of the block; the V100's rungs follow."""
    sa = _sa(16, profile=None)
    lad = vh.ladder_for_launch(_ex(fr.decode_rows(sa)), sa)
    assert lad == list(range(1, 65)) + [72, 80, 88, 96, 104, 112, 120, 128]
    assert _check_complete(lad, sa) == ([], [], [])


# ---------------------------------------------------------------------------------------------------------------------------------- (3) the handshake
class _Join:
    seen = []

    def __init__(self, ex, board, tier_map, ranks, cards, **kw):
        _Join.seen.append(kw)

    def write_handshakes(self):
        pass


def _begin(monkeypatch, seats, ladder_fn=None):
    from flliper.srt import formhp_detach as det
    from flliper.srt import formhp_topology as topo

    _Join.seen = []
    monkeypatch.setattr(vh, "ExternalJoin", _Join)
    monkeypatch.setattr(vh, "_arm_faulthandler_file", lambda: None)
    monkeypatch.setattr(det, "board_dir", lambda: "/nonexistent")
    monkeypatch.setattr(topo, "peer_cards_from_env", lambda n: tuple(range(n)))
    monkeypatch.setattr(topo, "external_join_timeout_s", lambda: 5.0)
    if ladder_fn is not None:
        monkeypatch.setattr(vh, "ladder_for_launch", ladder_fn)
    sa = _sa(seats)
    ex = _ex(fr.decode_rows(sa))
    boot = types.SimpleNamespace(prefill_mirror_experts={}, inputs=types.SimpleNamespace(prefill_mirror=False))
    vh._EARLY_JOIN["join"] = None
    try:
        vh.begin_early_join(types.SimpleNamespace(external=(3, 4), path="/nonexistent/b"), ex, object(), boot=boot, server_args=sa, start_heartbeat=lambda: None, max_cells=1024)
    finally:
        vh._EARLY_JOIN["join"] = None
    return _Join.seen[-1]["decode_buckets"], sa


@pytest.mark.parametrize("seats", SEATS)
def test_3_the_join_hands_the_launch_ladder_to_the_handshake_for_6_8_16_32_seats(monkeypatch, seats):
    got, sa = _begin(monkeypatch, seats)
    assert got is not None, "begin_early_join handed NO buckets to the join: the V100 would capture the default ladder, not the host's"
    assert list(got) == list(LADDER[seats]) == list(fr.decode_ladder(seats, 8, rows=fr.decode_rows(sa), bs_sizes=fr._capture_bs(sa)))
    # ... and the handshake the join writes carries exactly that list
    hs = _handshake(fr.decode_rows(sa), got)
    assert hs["decode_buckets"] == list(LADDER[seats]) and _check_complete(hs["decode_buckets"], sa) == ([], [], [])


def test_3b_mutant_a_handshake_without_buckets_is_red_above_64_rows(monkeypatch):
    for seats in (16, 32):
        got, sa = _begin(monkeypatch, seats, ladder_fn=lambda ex, server_args: None)   # the mutant: begin_early_join without the launch ladder
        assert got is None
        hs = _handshake(fr.decode_rows(sa), got)   # build_handshake falls back to the default
        assert hs["decode_buckets"] != list(LADDER[seats]) and _check_complete(hs["decode_buckets"], sa)[0] != []


# ---------------------------------------------------------------------------------------------------------------------------------- (4) handshake > 64
def test_4_a_256_row_handshake_passes_the_peers_own_validation_and_257_is_refused():
    hs = _handshake(256, LADDER[32])
    assert hs["geometry"]["max_decode_rows"] == 256 and max(hs["decode_buckets"]) == 256 and len(hs["decode_buckets"]) == 71
    got = P.validate_handshake(hs)
    assert got is not None
    bad = dict(hs, decode_buckets=list(LADDER[32][:-1]) + [257])
    with pytest.raises(P.V100PeerError, match="decode_buckets"):
        P.validate_handshake(bad)


def test_4b_the_hosts_default_and_clamp_follow_the_one_cap():
    assert vh.decode_buckets_for(256)[-1] == 256 and vh.decode_buckets_for(300)[-1] == 256
    got = vh.decode_buckets_for(256, [1, 8, 80, 256, 300, 0])
    assert got == [1, 8, 80, 256]   # outside 1..min(rows, cap): dropped, as before


def test_4c_the_peer_reports_its_row_cap_in_the_reply_and_the_host_reads_it():
    src = inspect.getsource(P.V100Peer)
    assert "max_decode_rows=int(max(self.graphs))" in src   # the top rung actually captured, not the constant cap
    assert "max_decode_rows" in P.REPLY_DOC
    hsrc = inspect.getsource(vh.register_v100_households)
    assert '(jp.reply or {}).get("max_decode_rows")' in hsrc and "max_rows=" in hsrc


# ---------------------------------------------------------------------------------------------------------------------------------- (5) one cap
def test_5_every_cap_is_derived_from_the_one_constant():
    cap = fr.DOOR_ADAPTER_MAX_ROWS
    assert cap == 256
    assert vh.MAX_DECODE_BUCKET == P.MAX_DECODE_BUCKET == F.decode_rows_cap() == cap
    for mod in (X, XG, XI, TM):
        assert mod.DECODE_WORK_MAX_TOKENS == cap, mod.__name__
    assert R.ROUTE_MAX_LANES >= cap * 10 and R.ROUTE_MAX_LANES == 1 << (cap * R.ROUTE_TOPK_MAX - 1).bit_length() == 4096
    # a peer that reports no cap is the legacy seat of 64 rows (different name, different meaning: not a cap of this code)
    assert fr.V100_LEGACY_MAX_ROWS == 64


def _literal_caps(texts):
    """Assignments of a decode row cap to a number literal in a V100 module (a second source)."""
    bad = []
    pat = re.compile(r"^(DECODE_WORK_MAX_TOKENS|MAX_DECODE_BUCKET|ROUTE_MAX_LANES)\s*=\s*(\d+)\s*(#.*)?$", re.M)
    for name, txt in texts.items():
        for m in pat.finditer(txt):
            bad.append((name, m.group(1), int(m.group(2))))
    return bad


def test_5b_no_v100_module_carries_a_literal_cap_and_a_mutant_is_found():
    files = {p.name: p.read_text() for p in MOE.glob("formhp_v100_*.py")}
    assert {"formhp_v100_peer.py", "formhp_v100_host.py", "formhp_v100_route.py", "formhp_v100_experts_int4.py"} <= set(files)
    assert _literal_caps(files) == []
    mut = dict(files)
    mut["formhp_v100_experts_tm.py"] = mut["formhp_v100_experts_tm.py"].replace("DECODE_WORK_MAX_TOKENS = load_forms().decode_rows_cap()", "DECODE_WORK_MAX_TOKENS = 64")
    assert _literal_caps(mut) == [("formhp_v100_experts_tm.py", "DECODE_WORK_MAX_TOKENS", 64)]
    mut = dict(files)
    mut["formhp_v100_peer.py"] = mut["formhp_v100_peer.py"] + "\nMAX_DECODE_BUCKET = 64\n"   # einecode S2: the peer imports the constant, the mutant is a local literal override
    assert _literal_caps(mut) == [("formhp_v100_peer.py", "MAX_DECODE_BUCKET", 64)]


def test_5c_the_peer_and_the_route_read_the_cap_from_the_one_formhp_rows_module():
    """einecode S2 (553cd14384): the V100 side reads the cap through the tree's ONE ``formhp_rows`` (the normal import) -- no path-loaded twin; ``formhp_rows.py`` itself stays stdlib-only
    (it imports nothing of flliper, so the peer / the build tools can still load it by path where they have no tree)."""
    for name in ("formhp_v100_peer.py", "formhp_v100_forms.py", "formhp_v100_route.py"):
        assert "spec_from_file_location" not in (MOE / name).read_text() or name == "formhp_v100_peer.py", name
    rows_tree = ast.parse((SRT / "formhp_rows.py").read_text())
    for n in ast.walk(rows_tree):
        if isinstance(n, ast.Import):
            assert not any(a.name.split(".")[0] == "flliper" for a in n.names), n.lineno
        if isinstance(n, ast.ImportFrom):
            assert (n.module or "").split(".")[0] != "flliper", n.lineno


# ---------------------------------------------------------------------------------------------------------------------------------- (6) padded rows
def _pack_reference(ids, w, g2l, h, T, K=10, NS=4):
    """The pack kernel's documented semantics in python: sub-route c = j * NS + sh of token t is valid when its global id is >= 0 and held here; valid ones packed to
    the front, KK per group, the groups of all tokens back to back."""
    G = T * NS
    out_ids = np.full(G * K, -1, np.int32)
    out_w = np.zeros(G * K, np.float32)
    gmeta = np.zeros((T, 2), np.int32)
    xin = np.zeros((G, h.shape[1]), np.float16)
    gstart = 0
    for t in range(T):
        pos = 0
        for c in range(K * NS):
            j, sh = c // NS, c % NS
            gid = int(ids[t, j])
            loc = int(g2l[gid]) if gid >= 0 else -1
            if loc >= 0:
                dest = (gstart + pos // K) * K + pos % K
                out_ids[dest] = loc * NS + sh
                out_w[dest] = float(w[t, j])
                pos += 1
        g = (pos + K - 1) // K
        gmeta[t] = (gstart, g)
        for gi in range(gstart, gstart + g):
            xin[gi] = h[t].to(torch.float16).numpy()
        gstart += g
    return out_ids, out_w, gmeta, xin


def _run_pack(kernel, ids, w, g2l, h, T):
    wk = X.DecodeWork(T, torch.device("cpu"))
    kernel[(wk.G,)](ids, w, g2l, h, wk.ids, wk.wv, wk.xin, wk.gmeta, T, TP=wk.tp, KK=10, NS=4, CP=64, HH=h.shape[1], HB=4096, FB=wk.fb)
    hh = h.shape[1]   # the kernel's row stride is its HH argument: the activation rows are packed at that stride in the work's xin
    return wk.ids.numpy().copy(), wk.wv.numpy().copy(), wk.gmeta.numpy().copy(), wk.xin.reshape(-1)[:wk.G * hh].reshape(wk.G, hh).numpy().copy(), wk


def _padded_case(bucket, live, n_exp=64, held=40, hh=32, seed=0):
    gen = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, n_exp, (bucket, 10), generator=gen, dtype=torch.int32)
    ids[live:] = -1                                    # the host's mask: padded rows route no expert
    w = torch.rand(bucket, 10, generator=gen) + 0.1
    base = torch.full((n_exp + 1,), -1, dtype=torch.int32)
    base[0] = 7                                        # the word BEFORE the table: what an unguarded g2l[-1] read returns (a valid local id)
    g2l = base[1:]
    g2l[torch.randperm(n_exp, generator=gen)[:held]] = torch.arange(held, dtype=torch.int32)
    h = torch.randn(bucket, hh, generator=gen).bfloat16()
    return ids, w, g2l, h


def _mutant_pack(tmp_path):
    src = textwrap.dedent(inspect.getsource(getattr(X._v100_decode_pack, "fn", X._v100_decode_pack)))
    assert "okid" in src
    src = src.replace("mask=okid, other=-1", "mask=m, other=-1").replace("valid = okid & (loc >= 0)", "valid = m & (loc >= 0)")
    f = tmp_path / "pack_mutant.py"
    f.write_text("import triton\nimport triton.language as tl\n\n" + src)
    spec = importlib.util.spec_from_file_location("pack_mutant_1109", f)
    m = importlib.util.module_from_spec(spec)
    sys.modules["pack_mutant_1109"] = m
    spec.loader.exec_module(m)
    return m._v100_decode_pack


@pytest.mark.parametrize("bucket,live", [(16, 9), (24, 17), (16, 16), (40, 33)])
def test_6_padded_rows_route_no_expert_in_the_fast_forms_pack_kernel(bucket, live):
    ids, w, g2l, h = _padded_case(bucket, live)
    o_ids, o_w, gmeta, xin, wk = _run_pack(X._v100_decode_pack, ids, w, g2l, h, bucket)
    r_ids, r_w, r_gmeta, r_xin = _pack_reference(ids, w, g2l, h, bucket)
    assert np.array_equal(o_ids, r_ids) and np.array_equal(o_w, r_w) and np.array_equal(gmeta, r_gmeta) and np.array_equal(xin, r_xin)
    assert (gmeta[live:, 1] == 0).all(), "a padded row got a group"
    # the live rows alone (a window of exactly `live` rows) pack the same groups: the padding is invisible to them
    s_ids, s_w, s_gmeta, s_xin, _ = _run_pack(X._v100_decode_pack, ids[:live].contiguous(), w[:live].contiguous(), g2l, h[:live].contiguous(), live)
    assert np.array_equal(gmeta[:live], s_gmeta)
    n = int(gmeta[live - 1, 0] + gmeta[live - 1, 1]) * 10
    assert np.array_equal(o_ids[:n], s_ids[:n]) and np.array_equal(o_w[:n], s_w[:n])


def test_6b_the_padded_row_result_is_exactly_zero_through_the_reduce():
    bucket, live = 16, 9
    ids, w, g2l, h = _padded_case(bucket, live)
    _, _, gmeta, _, wk = _run_pack(X._v100_decode_pack, ids, w, g2l, h, bucket)
    wk.vout.copy_(torch.randn_like(wk.vout.float()).half())           # whatever the stages left in the activations rows
    X._v100_decode_reduce[(bucket, X.H // 512)](wk.vout, wk.gmeta, wk.out, HH=X.H, NS=4, BLOCK=512)
    assert bool((wk.out[live:] == 0).all()) and bool((wk.out[:live].abs().sum(1) > 0).all())


def test_6c_mutant_without_the_guard_the_padded_rows_route_an_expert(tmp_path):
    mut = _mutant_pack(tmp_path)
    ids, w, g2l, h = _padded_case(16, 9)
    _, _, gmeta, _, _ = _run_pack(mut, ids, w, g2l, h, 16)
    assert int(gmeta[9:, 1].sum()) > 0, "the mutant must route the padded rows (g2l[-1] = a valid slot): the test would not tell the guard from none"
    r_gmeta = _pack_reference(ids, w, g2l, h, 16)[2]
    assert not np.array_equal(gmeta, r_gmeta)


def test_6d_the_exact_row_check_stays_a_padded_window_carries_the_buckets_rows():
    """The protocol is unchanged: the wait kernels compare the header's row count EXACTLY with the graph's rows (SOFT_ROWS otherwise); the padded rows travel in the
    window (ids -1), so the header holds the bucket's rows and a graph exists for it."""
    cu = (MOE / "formhp_csrc" / "formhp_xchg_kernels.cu").read_text()
    arm = cu[cu.index("formhp_xchg_peer_arm_wait_kernel("):]
    arm = arm[:arm.index("formhp_peer_copy_request(ep, h_out")]
    assert "hdr.w != (uint32_t) n_rows" in arm and "soft = FORMHP_PEER_SOFT_ROWS" in arm
    assert "id != -1" in cu and "a masked verify row's lane" in cu                       # -1 is a masked lane in the C++ classify, as in the pack kernel now
    # the V100 peer replays the graph of the header's rows: a count between two rungs would be eager, the padded bucket never is
    assert "hdr_rows" in inspect.getsource(P.V100Peer._serve_loop) or "soft_rows" in inspect.getsource(P.V100Peer._serve_loop)


# ---------------------------------------------------------------------------------------------------------------------------------- (7) route at T = 256
def test_7_a_256_row_bucket_stays_in_the_route_kernels_with_padded_lanes():
    cap, K, n_exp = 300, 10, 512
    gen = torch.Generator().manual_seed(11)
    ids = torch.randint(0, n_exp, (256 * K,), generator=gen, dtype=torch.int32)
    ids[-24 * K:] = -1
    g2l = torch.full((n_exp,), -1, dtype=torch.int32)
    g2l[torch.randperm(n_exp, generator=gen)[:cap]] = torch.arange(cap, dtype=torch.int32)
    assert R.fits(256 * K, cap) and not R.fits(R.ROUTE_MAX_LANES + 1, cap)
    wk = R.RouteWork(R.ROUTE_MAX_LANES, 512, torch.device("cpu"))
    sidx, inv, offs = R.route_sort(ids, g2l, cap, wk)
    loc = torch.where(ids >= 0, g2l.index_select(0, ids.clamp(min=0).long()), torch.full_like(ids, -1))
    skey, rs = torch.sort(torch.where(loc >= 0, loc.long(), torch.full_like(loc.long(), cap)), stable=True)
    ro = torch.searchsorted(skey, torch.arange(cap + 1)).to(torch.int32)
    nv = int(ro[cap])
    assert torch.equal(offs, ro) and torch.equal(sidx[:nv], rs[:nv].to(torch.int32))
    # the padded lanes are foreign: none of them is among the live sorted lanes
    assert int((sidx[:nv] >= 232 * K).sum()) == 0


def test_7b_the_device_check_covers_the_wide_bucket_and_the_chain_is_named_above():
    logs = []
    R._VERIFIED.clear()   # the check is cached per device: run it again in THIS process
    assert R.verify(torch.device("cpu"), logs.append) is None, logs
    assert "2560-lane bucket" in inspect.getsource(R.verify)
    owner = types.SimpleNamespace(log=logs.append)
    R.say_chain(owner, R.ROUTE_MAX_LANES + 1, 10)
    R.say_chain(owner, R.ROUTE_MAX_LANES + 1, 10)
    assert sum("torch chain for a call of" in m for m in logs) == 1      # named, once


def test_7c_the_int4_decode_body_never_takes_the_eager_dequant_path_whatever_T():
    called = []
    o = object.__new__(XI.V100ExpertsInt4)
    o.cap = {0: 3}
    o._moe_kernel = lambda L, h, ids, w, out: called.append(("kernel", int(h.shape[0])))
    o._moe_dequant = lambda *a, **k: (_ for _ in ()).throw(AssertionError("the eager dequant path (host sync) inside a decode graph body"))
    for T in (8, 64, 65, 128, 256):
        wk = types.SimpleNamespace(T=T, out=torch.zeros(T, 4))
        h = torch.zeros(256, 4)
        ids = torch.zeros(256, 10, dtype=torch.int32)
        XI.V100ExpertsInt4.decode_into(o, wk, 0, h, ids, ids.float())
    assert called == [("kernel", T) for T in (8, 64, 65, 128, 256)]
    # partial() (an eager prefill window) keeps its threshold: the dequant path above DECODE_KERNEL_MAX_TOKENS
    assert XI.DECODE_KERNEL_MAX_TOKENS == 64 and "_moe_dequant" in inspect.getsource(XI.V100ExpertsInt4._moe)


# ---------------------------------------------------------------------------------------------------------------------------------- (8) DecodeWork
def test_8_one_decode_work_of_the_top_rung_prefix_views_for_all_71_rungs():
    lad = list(LADDER[32])
    base, views = X.build_decode_work(X.work_tokens(lad), torch.device("cpu"))
    assert base.T == 256 and set(lad) <= set(views) and len(lad) == 71
    assert X.decode_work_bytes(256) == 256 * 64328 and X.vram_plan({0: [0]}, decode_ladder=lad)["decode"] == X.decode_work_bytes(256)
    uniq = {}
    for v in views.values():
        for name in ("ids", "wv", "xin", "gmeta", "inter", "vout", "out"):
            t = getattr(v, name)
            assert t.data_ptr() == getattr(base, name).data_ptr()          # the same address: a prefix view, no copy
            uniq[(name, t.untyped_storage().data_ptr())] = t.untyped_storage().nbytes()
    assert sum(uniq.values()) == X.decode_work_bytes(256)                   # ONE instance behind every rung
    assert vh.decode_work_mib(lad) == pytest.approx(15.7, abs=0.05)
    # the per-count way (one instance per rung) would hold Sigma T x 62.8 KiB
    assert sum(X.decode_work_bytes(T) for T in lad) / 2 ** 20 > 150


def test_8b_the_seat_budget_at_32_seats_is_named_and_small():
    top = max(LADDER[32])
    work = vh.decode_work_mib(LADDER[32])
    h_bufs = top * (2560 * 2 + 10 * 4 + 10 * 4) / 2 ** 20            # the peer's h / ids / w buffers at the top bucket
    # formhp-v100vramconst2-1110: the pool estimate is per BUCKET (80 / 64 MiB each), the seat's buckets are its ladder (71 at 32 seats)
    assert vh.decode_seat_budget_mib(top, ladder=LADDER[32]) == pytest.approx(work + vh.decode_graph_pool_est_mib(len(LADDER[32]))) == pytest.approx(15.7 + 71 * 1.25, abs=0.1)
    assert work == pytest.approx(15.7, abs=0.05) and h_bufs == pytest.approx(1.27, abs=0.02)
    assert vh.decode_seat_budget_mib(64) == pytest.approx(vh.DECODE_SEAT_BUDGET_MIB_AT_64, abs=0.2)
    # per V100 seat, upper bound incl. the graph pool estimate (1.25 MiB per bucket since formhp-v100vramconst2-1110; 7xc3 measured 70 / 76 MiB at 64 buckets, the pre-7xc3 guess was a flat 20)
    assert vh.decode_seat_budget_mib(top, ladder=LADDER[32]) < 110.0


# ---------------------------------------------------------------------------------------------------------------------------------- (9) the V100 cap falls
class _RT:
    """Just what ``v100_seat_limit`` reads."""

    def __init__(self, cap_seats, tpb=8):
        self.zp = types.SimpleNamespace(cap_seats=cap_seats)
        self.tpb = tpb
        self._v100_said = False


@pytest.fixture
def clean_haus():
    haus.reset_for_tests()
    yield
    haus.reset_for_tests()


def test_9_the_seat_cap_falls_when_the_v100_reports_256_rows(clean_haus, caplog):
    import logging

    rt = _RT(32)
    f = FS.SeatRuntime.v100_seat_limit
    assert f(rt) is None                                              # no V100 in the world: no limit
    haus.register_v100(3, lambda: (0, 0), 16000.0, "v100a")           # a peer that reports no cap: the legacy 64 rows = 8 seats
    with caplog.at_level(logging.INFO, logger="flliper.srt.formhp_seats"):
        assert f(rt) == 8 and f(rt) == 8
    assert sum("V100-CAP" in r.getMessage() for r in caplog.records) == 1
    haus.reset_for_tests()
    haus.register_v100(3, lambda: (0, 0), 16000.0, "v100a", max_rows=256)    # it reports 256: the cap falls (32 seats x block 8)
    assert f(rt) is None
    haus.register_v100(4, lambda: (0, 0), 16000.0, "v100b")           # a second, older peer holds it again: the MINIMUM counts
    assert f(_RT(32)) == 8
    haus.reset_for_tests()
    haus.register_v100(3, lambda: (0, 0), 16000.0, "v100a", max_rows=128)
    assert f(_RT(32)) == 16 and f(_RT(8)) is None and f(_RT(32, tpb=4)) is None   # 128 rows = 16 seats of 8, 32 of 4


def test_9b_the_host_registers_the_reported_cap_from_the_reply():
    from flliper.srt.layers.moe import formhp_v100_host as H

    src = inspect.getsource(H.register_v100_households)
    assert 'max_rows=int((jp.reply or {}).get("max_decode_rows") or 0)' in src
    assert haus.v100_max_rows() is None


# ---------------------------------------------------------------------------------------------------------------------------------- (10) review G3: no eager above 64 rows
def _geo(mdr, **kw):
    d = dict(host_rank=0, peers=(1, 2, 3, 4), hidden_size=2560, top_k=10, dtype_bytes=2, max_decode_rows=mdr, prefill_sub_chunk_rows=2048, buffer_depth=4,
             layers_per_round=48, window_bytes=1, max_uses_per_window=64, prefill_partial_bytes=2, decode_partial_bytes=2, partial_slot_bytes=2)
    d.update(kw)
    return P.Geometry(**d)


def _classify_all(seats, ladder_override=None, floor_fn=None):
    """class of every one-chunk window of 1..2048 rows on a V100 seat of this launch: -> {'decode': n, 'prefill': n, 'eager': [rows]}"""
    sa = _sa(seats)
    mdr = fr.decode_rows(sa)
    dec = ladder_override if ladder_override is not None else fr.decode_ladder(seats, 8, rows=mdr, bs_sizes=fr._capture_bs(sa))
    plad = fr.prefill_ladder(mdr, 2048)
    out = {"decode": 0, "prefill": 0, "eager": []}
    for rows in range(1, 2049):
        cls = fr.window_class(rows, 1, mdr, dec)
        if cls == "prefill":
            assert fr.prefill_bucket_for(plad, rows, 1) >= rows        # a bucket that holds the rows (ceil), never cut
            out["prefill"] += 1
        elif cls == "decode":
            out["decode"] += 1
        else:
            out["eager"].append(rows)
    return out


@pytest.mark.parametrize("seats", SEATS)
def test_10_every_row_count_1_to_2048_is_a_decode_or_a_prefill_bucket_never_eager(seats):
    got = _classify_all(seats)
    assert got["eager"] == [], got["eager"][:10]
    assert got["decode"] + got["prefill"] == 2048
    # several chunks: always a prefill piece of the sub-chunk width
    sa = _sa(seats)
    assert fr.window_class(64, 2, fr.decode_rows(sa), range(1, 65)) == "prefill"


def test_10b_mutant_a_gap_in_the_decode_ladder_is_found():
    sa = _sa(8)
    dec = [r for r in fr.decode_ladder(8, 8) if r != 37]
    assert _classify_all(8, ladder_override=dec)["eager"] == [37]
    # the old floor (the prefill ladder starting over max_decode_rows) at 32 seats would leave 65..255 to nobody: modelled by a decode ladder without its rungs above 64
    dec32 = [r for r in fr.decode_ladder(32, 8) if r <= 64]
    got = _classify_all(32, ladder_override=dec32)
    assert got["eager"] == [] and got["prefill"] > 2048 - 64 - 7        # the floor makes them prefill windows, not eager: the rungs above 64 are only a shortcut


def test_10c_the_prefill_ladder_starts_above_the_dense_decode_rows():
    assert fr.prefill_floor(48) == 48 and fr.prefill_floor(64) == 64 and fr.prefill_floor(256) == 64
    assert fr.prefill_ladder(48, 2048) == (64, 128, 256, 512, 1024, 2048) and fr.prefill_ladder(64, 2048) == (128, 256, 512, 1024, 2048)
    for mdr in (128, 256):
        assert fr.prefill_ladder(mdr, 2048) == (128, 256, 512, 1024, 2048) == P.prefill_ladder(mdr, 2048)
    for mdr in (1, 8, 33, 48, 64, 100, 128, 255, 256, 1000):
        assert P.prefill_ladder(mdr, 2048) == fr.prefill_ladder(mdr, 2048), mdr
    assert P.V100_DENSE_ROWS == fr.V100_DENSE_ROWS == 64
    hs = _handshake(256, LADDER[32])
    assert hs["prefill_buckets"] == [128, 256, 512, 1024, 2048] and P.validate_handshake(hs) is not None
    bad = dict(hs, prefill_buckets=[64, 128, 256, 512, 1024, 2048])     # 64 is a decode rung (dense): not a prefill piece
    with pytest.raises(P.V100PeerError, match="prefill_buckets"):
        P.validate_handshake(bad)


@pytest.mark.parametrize("seats", (16, 32))
def test_10d_the_peer_sends_a_one_chunk_window_between_the_rungs_to_a_prefill_piece(seats):
    sa = _sa(seats)
    mdr = fr.decode_rows(sa)
    lad = tuple(fr.decode_ladder(seats, 8, rows=mdr, bs_sizes=fr._capture_bs(sa)))
    p = object.__new__(P.V100Peer)
    # formhp-pfrefuse-v100-1110: the ladder rides the GEOMETRY (handshake's decode_buckets), not the peer's own graphs dict
    p.g = _geo(mdr, decode_buckets=lad)
    p.graphs = {r: None for r in lad}
    served = [r for r in range(1, 2049) if r not in p.graphs and P.V100Peer._pieces_serve(p, r, 1)]
    assert served == [r for r in range(65, 2049) if r not in p.graphs]          # every count above the dense part that has no decode graph
    assert not any(P.V100Peer._pieces_serve(p, r, 1) for r in range(1, 65) if r not in p.graphs)   # (none exists)
    assert P.V100Peer._pieces_serve(p, 100, 2)                                  # several chunks: always
    # formhp-pfrefuse-v100-1110: unequal wire formats do NOT demote the window -- it is a PREFILL piece on BOTH sides, the partial rides the prefill format the geometry names
    p.g = _geo(mdr, decode_buckets=lad, prefill_partial_bytes=4, partial_slot_bytes=4)   # the slot must hold the 4-byte prefill partial (Geometry.__post_init__)
    assert P.V100Peer._pieces_serve(p, 100, 1) and P.V100Peer._pieces_serve(p, mdr + 1, 1)


def test_10e_mutant_the_wire_class_alone_leaves_the_hole(monkeypatch):
    p = object.__new__(P.V100Peer)
    p.g = _geo(256, decode_buckets=tuple(fr.decode_ladder(32, 8)))
    assert P.V100Peer._pieces_serve(p, 100, 1)                                  # the one rule: above the dense floor, on no rung -> prefill piece
    monkeypatch.setattr(P.Geometry, "is_prefill", lambda self, rows, n: int(n) > 1 or int(rows) > self.max_decode_rows)   # the pre-S2a wire-only rule
    assert not P.V100Peer._pieces_serve(p, 100, 1), "without the ladder branch the 100-row window falls through again -- the hole 10d pins shut"


# ---------------------------------------------------------------------------------------------------------------------------------- (11) review G5: the peer's check uses the one cap
def test_11_the_peers_bucket_check_reads_the_one_cap_not_a_literal(monkeypatch):
    src = inspect.getsource(P.validate_handshake)
    assert "r > MAX_DECODE_BUCKET" in src and not re.search(r"r\s*>\s*\d+", src)
    hs = _handshake(256, LADDER[16])               # top 128
    monkeypatch.setattr(P, "MAX_DECODE_BUCKET", 128)
    assert P.validate_handshake(hs) is not None
    with pytest.raises(P.V100PeerError, match="decode_buckets"):
        P.validate_handshake(dict(hs, decode_buckets=list(LADDER[16]) + [129]))   # a literal 256 would let 129 through


# ---------------------------------------------------------------------------------------------------------------------------------- (12) small review items
def test_12_the_peer_reports_the_top_rung_it_captured():
    assert "max_decode_rows=int(max(self.graphs))" in inspect.getsource(P.V100Peer)


def test_12b_the_capture_bs_list_has_one_derivation():
    for kw in ({"cuda_graph_bs_decode": [1, 2, 4]}, {"cuda_graph_bs": [1, 2, 3, 5]}, {"cuda_graph_bs_decode": [], "cuda_graph_bs": [2, 1]}, {}):
        sa = types.SimpleNamespace(speculative_algorithm="DFLASH", speculative_num_draft_tokens=8, max_running_requests=6, **kw)
        given = fr.capture_bs_given(sa)
        assert FS._graph_buckets(types.SimpleNamespace(server_args=sa)) == given
        assert list(fr._capture_bs(sa)) == (given if given is not None else [1, 2, 3, 4, 5, 6])
    src = inspect.getsource(FS)
    assert 'getattr(sa, "cuda_graph_bs_decode"' not in src       # no second reading of the profile in the seats module


def test_12c_the_seat_budget_is_named_per_form():
    lad = LADDER[32]
    fast = vh.decode_seat_budget_mib(256, ladder=lad)
    assert fast == pytest.approx(15.7 + vh.decode_graph_pool_est_mib(len(lad)), abs=0.05)      # 35.7 with the pre-7xc3 flat 20 MiB pool guess; now 1.25 MiB per bucket (7xc3: 70 / 76 MiB at 64)
    other = vh.decode_seat_budget_mib(256, "int4", lad)
    assert other == pytest.approx(31.4 + 18.75, abs=0.1) and abs(other - fast) > 1.0   # one out instance per rung + the chain buffers: NOT the fast form's number
    assert vh.decode_seat_budget_mib(64) == pytest.approx(vh.DECODE_SEAT_BUDGET_MIB_AT_64, abs=0.2)


# ---------------------------------------------------------------------------------------------------------------------------------- (13) review D1 -> formhp-pfrefuse-v100-1110: the note, no WARN
def _g(mdr, d, p):
    return types.SimpleNamespace(max_decode_rows=mdr, decode_partial_bytes=d, prefill_partial_bytes=p, peers=(1, 2, 3, 4))


def test_13_unequal_partial_formats_above_64_rows_are_said_once_as_info_nothing_runs_eager():
    w = vh.partial_format_note(_g(256, 4, 2))
    assert w and "WARN" not in w and "65..256" in w and "PREFILL window" in w and "nothing runs eager" in w
    assert vh.partial_format_note(_g(256, 2, 4)) and vh.partial_format_note(_g(128, 4, 2))
    # nothing to say: equal formats, or no window between the dense decode rows and max_decode_rows
    assert vh.partial_format_note(_g(256, 2, 2)) is None and vh.partial_format_note(_g(256, 4, 4)) is None
    assert vh.partial_format_note(_g(64, 4, 2)) is None and vh.partial_format_note(_g(48, 4, 2)) is None
    assert vh.partial_format_note(types.SimpleNamespace(max_decode_rows=256)) is None      # a geometry without the fields (tests): silent
    assert not hasattr(vh, "partial_format_warning"), "the old WARN described the eager escape F1 removed"


def test_13b_begin_early_join_says_the_note_at_info_only_for_the_unequal_case(monkeypatch, caplog):
    import logging

    caplog.set_level(logging.INFO)
    sa = _sa(32)
    for d, p, want in ((4, 2, 1), (2, 2, 0)):
        caplog.clear()
        ex = types.SimpleNamespace(geometry=_g(fr.decode_rows(sa), d, p))
        monkeypatch.setattr(vh, "ExternalJoin", _Join)
        monkeypatch.setattr(vh, "_arm_faulthandler_file", lambda: None)
        from flliper.srt import formhp_detach as det
        from flliper.srt import formhp_topology as topo

        monkeypatch.setattr(det, "board_dir", lambda: "/nonexistent")
        monkeypatch.setattr(topo, "peer_cards_from_env", lambda n: tuple(range(n)))
        monkeypatch.setattr(topo, "external_join_timeout_s", lambda: 5.0)
        boot = types.SimpleNamespace(prefill_mirror_experts={}, inputs=types.SimpleNamespace(prefill_mirror=False))
        vh._EARLY_JOIN["join"] = None
        try:
            vh.begin_early_join(types.SimpleNamespace(external=(3, 4), path="/nonexistent/b"), ex, object(), boot=boot, server_args=sa, start_heartbeat=lambda: None, max_cells=1024)
        finally:
            vh._EARLY_JOIN["join"] = None
        notes = [r for r in caplog.records if "nothing runs eager" in r.getMessage()]
        assert len(notes) == want and all(r.levelno == logging.INFO for r in notes), caplog.messages
        assert not any("WARN: max_decode_rows" in m for m in caplog.messages)
