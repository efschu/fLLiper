# SPDX-License-Identifier: Apache-2.0
"""formhp-sitze16-1110: NF_FORMB_SEATS=16 really switches bs9..16 -- the clamps that held bs9..16 shut are lifted TOGETHER (head = 7xc 437039f05 + padmask 2d1a42e3f + v100bs32 0f89df2d2).

(1) ONE source for every clamp: the host's and the peer's ``MAX_DECODE_BUCKET``, the four experts forms' ``DECODE_WORK_MAX_TOKENS`` and the route's ``ROUTE_MAX_LANES`` are derived from
    ``formhp_rows.DOOR_ADAPTER_MAX_ROWS`` (mutant: ANY ONE of the eight sites a literal 64 -> found, red); the chain's smallest value carries 12 / 16 / 32 seats at block 8
(2) the peer constant IS the host source (equality of the values, and the peer reads it by path, never an import of flliper: AST)
(3) the seat cap: a V100 that reports 128 / 256 rows lifts ``v100_seat_limit`` for 16 seats, the legacy 64 rows hold 8 (mutant: a peer that reports 64 keeps the V100-CAP at 8)
(4) the ladder for bs1..16 is complete: every bs has a bucket, the gapped ladder is accepted ONLY with the padding mask (MASK_WIRED = True of the padmask merge), the gapless list needs
    none; every bucket's window is a V100 rung, every row count of a 16-seat launch is a decode or a prefill window, never eager (the V100 never runs eager)
(5) the padding mask is armed by exactly the gapped ladder (and off with MASK_WIRED False -- mutant)
(6) the graph pools above bs8 stay in the pausable tag ``seat_graphs_big``
(8) review A2: the door/exchange kernels' row bound FORMHP_DOOR_ROWS_MAX is the ONE row cap too (header fall-back = the Python source, every build passes the define, the self-tests
    of DOOR-ROWS / TAIL / PUTGRID run at 128 and 256 rows); A3: the window-prep kernel bound is derived (and a wide-rows failure lowers it, named); A5: a missing formhp_rows.py is a named
    error; A6: the V100-CAP / SITZE16 ON line is a WARN and tells a LEGACY peer from a peer that reported 64
(7) every effect names itself: the ON lines (``SITZE16 ON`` of the seats, ``V100 LADDER ON`` of the V100 ladder) carry the ladder, the clamp values and the seat count
CPU only.
"""

from __future__ import annotations

import ast
import logging
import os
import re
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import pytest  # noqa: E402

import test_formhp_v100bs32_1109 as b32  # noqa: E402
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
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

P = b32.P
MOE = b32.MOE
TPB = 8  # DFlash2 block 8
SEATS16 = 16
LADDER16 = (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16)

#: every site of the 64-chain: (file under layers/moe, constant name). Each is a DERIVATION from the one cap, never a literal.
SITES = (
    ("formhp_v100_host.py", "MAX_DECODE_BUCKET"),
    ("formhp_v100_peer.py", "MAX_DECODE_BUCKET"),
    ("formhp_v100_experts.py", "DECODE_WORK_MAX_TOKENS"),
    ("formhp_v100_experts_int4.py", "DECODE_WORK_MAX_TOKENS"),
    ("formhp_v100_experts_gguf.py", "DECODE_WORK_MAX_TOKENS"),
    ("formhp_v100_experts_tm.py", "DECODE_WORK_MAX_TOKENS"),
    ("formhp_v100_route.py", "ROUTE_MAX_LANES"),
)
_FROM_THE_ONE_CAP = re.compile(r"decode_rows_cap\(\)|DOOR_ADAPTER_MAX_ROWS")
_IMPORTED_FROM_HOST = re.compile(r"@@")   # marker only: the peer names the constant in its formhp_v100_host import block (checked separately)


def _clamp_sources(texts):
    """-> [(file, name, why)] for every site that is NOT a derivation from the one cap (a literal, a missing line, another expression)."""
    bad = []
    for fname, name in SITES:
        m = re.search(rf"^{name}\s*=\s*(.+)$", texts[fname], re.M)
        if m is None and fname == "formhp_v100_peer.py" and _IMPORTED_FROM_HOST.search(texts[fname].replace(name, "@@" + name, 1)) and re.search(
                rf"formhp_v100_host import \((?:[^)]*\n)*?\s+{name},", texts[fname]):
            continue   # einecode S2 (553cd14384): the peer takes the host's MAX_DECODE_BUCKET by import -- ONE source, no assignment of its own
        if m is None:
            bad.append((fname, name, "no assignment"))
        elif not _FROM_THE_ONE_CAP.search(m.group(1)):
            bad.append((fname, name, m.group(1).strip()))
    return bad


def _runtime_clamps():
    """Every clamp value as the code runs it (the route's lanes are a lane count: rows = lanes / top-k max)."""
    return {
        "row_cap": fr.DOOR_ADAPTER_MAX_ROWS,
        "host.MAX_DECODE_BUCKET": vh.MAX_DECODE_BUCKET,
        "peer.MAX_DECODE_BUCKET": P.MAX_DECODE_BUCKET,
        "forms.decode_rows_cap": F.decode_rows_cap(),
        "experts": X.DECODE_WORK_MAX_TOKENS,
        "experts_int4": XI.DECODE_WORK_MAX_TOKENS,
        "experts_gguf": XG.DECODE_WORK_MAX_TOKENS,
        "experts_tm": TM.DECODE_WORK_MAX_TOKENS,
        "route_rows": R.ROUTE_MAX_LANES // R.ROUTE_TOPK_MAX,
    }


def _chain_min(clamps):
    return min(clamps.values())


# ---------------------------------------------------------------------------------------------------------------------------------- (1) one source
def test_1_every_clamp_of_the_chain_is_derived_from_the_one_cap():
    texts = {f: (MOE / f).read_text() for f, _ in SITES}
    assert _clamp_sources(texts) == []
    clamps = _runtime_clamps()
    assert set(clamps.values()) == {256}  # all rows clamps are the one cap...
    assert clamps["route_rows"] >= 256         # ...the route's lane cap is a power of two above rows x top-k max (4096 lanes)
    assert R.ROUTE_MAX_LANES == 1 << (fr.DOOR_ADAPTER_MAX_ROWS * R.ROUTE_TOPK_MAX - 1).bit_length()


@pytest.mark.parametrize("fname,name", SITES)
def test_1b_mutant_one_clamp_left_at_64_is_found(fname, name):
    texts = {f: (MOE / f).read_text() for f, _ in SITES}
    pat = re.compile(rf"^({name}\s*=\s*)(.+)$", re.M)
    if fname == "formhp_v100_peer.py":   # einecode S2: no assignment to turn into a literal -- the mutant is a local literal override after the import
        texts[fname] += f"\n{name} = 64\n"
    else:
        assert pat.search(texts[fname])
        texts[fname] = pat.sub(lambda m: m.group(1) + "64", texts[fname], count=1)
    assert _clamp_sources(texts) == [(fname, name, "64")]


def test_1c_the_chain_carries_12_16_32_seats_and_one_clamp_at_64_does_not():
    clamps = _runtime_clamps()
    for seats in (12, 16, 32):
        assert _chain_min(clamps) >= seats * TPB, seats
        assert fr.decode_rows(b32._sa(seats), env_rows=0) == seats * TPB   # the door's rows are not clamped below the launch
    for name in clamps:   # mutant: one clamp stays 64 -> bs9..16 (72..128 rows) do not fit
        mut = dict(clamps)
        mut[name] = 64
        assert _chain_min(mut) < 12 * TPB, name


def test_1d_the_legacy_64_is_only_the_old_peers_fall_back_never_a_cap_of_this_code():
    assert fr.V100_LEGACY_MAX_ROWS == 64 and fr.V100_DENSE_ROWS == 64
    # ``V100_MAX_ROWS`` (the old literal of formhp_rows.py:65) is gone from the tree
    for p in b32.SRT.rglob("*.py"):
        assert not re.search(r"\bV100_MAX_ROWS\b", p.read_text()), p


# ---------------------------------------------------------------------------------------------------------------------------------- (2) peer = host
def test_2_the_peer_constant_is_the_host_source():
    assert P.MAX_DECODE_BUCKET == vh.MAX_DECODE_BUCKET == fr.DOOR_ADAPTER_MAX_ROWS == F.decode_rows_cap()
    # einecode S2 (553cd14384): the peer imports every protocol definition from its ONE source -- MAX_DECODE_BUCKET comes from formhp_v100_host (no restated copy, no assignment, no path-loaded twin)
    assert P.MAX_DECODE_BUCKET is vh.MAX_DECODE_BUCKET
    src = (MOE / "formhp_v100_peer.py").read_text()
    tree = ast.parse(src)
    names = {a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and (n.module or "").endswith("formhp_v100_host") for a in n.names}
    assert "MAX_DECODE_BUCKET" in names
    assert not re.search(r"^MAX_DECODE_BUCKET\s*=", src, re.M)


# ---------------------------------------------------------------------------------------------------------------------------------- (3) seat cap
@pytest.fixture
def clean_haus():
    haus.reset_for_tests()
    yield
    haus.reset_for_tests()


def test_3_the_v100_seat_cap_lets_16_seats_through_when_the_peer_reports_128_or_256(clean_haus):
    f = FS.SeatRuntime.v100_seat_limit
    rt = b32._RT(SEATS16)
    assert f(rt) is None                                                       # no V100 in the world
    haus.register_v100(3, lambda: (0, 0), 16000.0, "v100a")                    # reports nothing: the legacy 64 rows = 8 seats
    assert f(rt) == 8
    haus.reset_for_tests()
    haus.register_v100(3, lambda: (0, 0), 16000.0, "v100a", max_rows=64)       # mutant: a peer whose cap stays 64 keeps bs9..16 shut
    assert f(rt) == 8
    for rows in (128, 256):
        haus.reset_for_tests()
        haus.register_v100(3, lambda: (0, 0), 16000.0, "v100a", max_rows=rows)
        haus.register_v100(4, lambda: (0, 0), 16000.0, "v100b", max_rows=rows)
        assert f(rt) is None, rows                                             # 128 rows = 16 seats of block 8


# ---------------------------------------------------------------------------------------------------------------------------------- (4) the ladder
def test_4_the_16_seat_ladder_is_the_stock_ladder_and_every_bs_1_to_16_has_a_bucket():
    assert FS.default_ladder(SEATS16) == LADDER16 == fr.seat_ladder(SEATS16)
    assert fr.capture_bs_given(b32._sa(SEATS16)) == list(LADDER16)
    for bs in range(1, SEATS16 + 1):
        b = FS.padded_bucket(bs, LADDER16)
        assert b is not None and b >= bs, bs
    assert FS.ladder_gaps(LADDER16, SEATS16) == [9, 11, 13, 14, 15]            # these replay a LARGER bucket, with padded rows


def test_4b_the_gapped_ladder_is_accepted_only_with_the_padding_mask():
    assert FS.MASK_WIRED is True                                               # padmask 2d1a42e3f: the Form B seam masks the padded rows (review F1/F2)
    ok, why = FS.buckets_ok(LADDER16, SEATS16, mask_ok=True)
    assert ok and "masked" in why
    ok, why = FS.buckets_ok(LADDER16, SEATS16, mask_ok=False)
    assert not ok and "nothing masks them" in why                              # without the mask: refused, not engaged
    ok, why = FS.buckets_ok(list(range(1, SEATS16 + 1)), SEATS16, mask_ok=False)
    assert ok and "gapless" in why                                             # the other way (a gapless --cuda-graph-bs-decode 1..16) needs no mask
    ok, _ = FS.buckets_ok(LADDER16[:-1], SEATS16, mask_ok=True)
    assert not ok                                                              # a ladder that stops at 12 has no graph for bs13..16


@pytest.mark.parametrize("seats", (12, 16))
def test_4c_every_bucket_window_is_a_v100_rung_and_no_row_count_runs_eager(seats):
    sa = b32._sa(seats)
    ladder = FS.default_ladder(seats)
    rungs = fr.decode_ladder(seats, TPB, bs_sizes=ladder)
    assert set(range(1, 65)) <= set(rungs)                                      # the dense zone: every short extend has a graph
    for bs in range(1, seats + 1):
        assert FS.padded_bucket(bs, ladder) * TPB in rungs, bs                  # the padded window of every bs lands ON a rung
    assert rungs[-1] == seats * TPB == fr.decode_rows(sa, env_rows=0)
    assert "exceed" not in fr.rows_line(sa, seats * TPB, fr.decode_buckets(sa, seats * TPB))
    mdr = seats * TPB
    for rows in range(1, 2049):
        assert fr.window_class(rows, 1, mdr, rungs) in ("decode", "prefill"), rows   # never eager


# ---------------------------------------------------------------------------------------------------------------------------------- (5) the mask
@pytest.fixture
def mask_env(monkeypatch):

    monkeypatch.setattr(FS, "armed", lambda *a, **k: True)
    saved = dict(FS._MASK)
    FS._MASK["on"] = None
    holder = {}
    monkeypatch.setattr("flliper.srt.runtime_context.get_server_args", lambda: holder["sa"])
    yield holder
    FS._MASK.clear()
    FS._MASK.update(saved)


def test_5_the_padding_mask_is_armed_by_the_gapped_ladder_only(mask_env, monkeypatch):
    mask_env["sa"] = b32._sa(SEATS16)
    assert FS.padding_mask_on() is True
    FS._MASK["on"] = None
    mask_env["sa"] = b32._sa(6)                                                 # 6 seats: the stock ladder 1..6 has no gap, nothing to mask
    assert FS.padding_mask_on() is False
    FS._MASK["on"] = None
    mask_env["sa"] = b32._sa(SEATS16)
    monkeypatch.setattr(FS, "MASK_WIRED", False)                                # mutant: the mask not wired -> not armed (and the gapped ladder is refused)
    assert FS.padding_mask_on() is False
    assert FS.buckets_ok(LADDER16, SEATS16)[0] is False


# ---------------------------------------------------------------------------------------------------------------------------------- (6) the big pool
def test_6_the_graph_pools_above_bs8_stay_in_the_pausable_tags():
    # bs32-1110 A3: one pausable tag PER RUNG above the small pool; the Hauptverteiler (formhp_vram_haus.GraphAccount) decides which rung is mapped
    assert FS.BIG_TAG == FS.rung_tag(10) == "seat_graphs_big10" and FS.DEFAULT_SMALL_BS == 8
    acc = haus.GraphAccount()
    for r in (10, 12, 16):
        acc.register(r, FS.DEFAULT_SMALL_BS)
    assert acc.needed(8) == [] and acc.needed(9) == [10] and acc.needed(16) == [10, 12, 16]
    # the bs > 8 buckets of the ladder are exactly the rungs that live in pausable tags
    assert [b for b in LADDER16 if b > FS.DEFAULT_SMALL_BS] == acc.rungs()


# ---------------------------------------------------------------------------------------------------------------------------------- (7) ON lines
def test_7_the_seats_on_line_names_ladder_clamps_and_seat_count(clean_haus):
    rt = b32._RT(SEATS16)
    haus.register_v100(3, lambda: (0, 0), 16000.0, "v100a", max_rows=256)
    line = FS.clamps_line(rt, LADDER16)
    assert "SITZE16 ON" in line and "seats=16" in line and "tokens_per_bs=8" in line and "rows=128" in line
    assert "ladder=[1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16]" in line and "padded_bs=[9, 11, 13, 14, 15]" in line
    assert "mask(wired=True" in line and "row_cap=256" in line
    assert "reported_rows=256(reported)" in line and "seat_limit=32" in line and "dense_rows=64" in line
    haus.reset_for_tests()
    haus.register_v100(3, lambda: (0, 0), 16000.0, "v100a")                     # an old peer: the line shows the held cap, not a hope
    assert "reported_rows=64(LEGACY: peer card(s) [3] reported none)" in FS.clamps_line(rt, LADDER16) and "seat_limit=8" in FS.clamps_line(rt, LADDER16)
    assert FS.clamps_missed(rt) is True
    haus.reset_for_tests()
    assert "reported_rows=no V100" in FS.clamps_line(rt, LADDER16) and FS.clamps_missed(rt) is False


def test_7b_the_try_engage_logs_the_on_line():
    import inspect

    src = inspect.getsource(FS.try_engage)
    assert '(logger.warning if clamps_missed(rt) else logger.info)("%s", clamps_line(rt, bl))' in src


def test_7c_the_v100_ladder_on_line(caplog):
    with caplog.at_level(logging.INFO, logger=vh.logger.name):
        ladder = vh.ladder_for_launch(b32._ex(128), b32._sa(SEATS16))
    assert ladder == list(range(1, 65)) + [80, 96, 128]
    msgs = [r.getMessage() for r in caplog.records if "V100 LADDER ON" in r.getMessage()]
    assert len(msgs) == 1
    assert "seats=16" in msgs[0] and "rows=128" in msgs[0] and "above_dense=[80, 96, 128]" in msgs[0] and "row cap 256" in msgs[0]


# ================================================================================================================================== review A2: the door kernels' row bound
import pathlib  # noqa: E402
import subprocess  # noqa: E402
import textwrap  # noqa: E402

import torch  # noqa: E402

import test_formhp_barput_1029 as bp  # noqa: E402
from flliper.srt.layers.moe import formhp_graph_ops as ops  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_peer as V100PEER  # noqa: E402

CSRC = pathlib.Path(ops.CSRC_DIR)


def _cuh_fallback(text):
    m = re.search(r"#ifndef FORMHP_DOOR_ROWS_MAX\s*\n#define FORMHP_DOOR_ROWS_MAX (\d+)\s*\n#endif", text)
    return int(m.group(1)) if m else None


def test_a2_the_kernels_row_bound_is_the_one_row_cap():
    cap = fr.DOOR_ADAPTER_MAX_ROWS
    assert ops.DOOR_ROWS_MAX == cap == 256
    assert _cuh_fallback((CSRC / "formhp_door_kernels.cuh").read_text()) == cap       # Python <-> .cuh equality (the header's number is only the direct-build fall-back)
    src = pathlib.Path(ops.__file__).read_text()
    assert not re.search(r"^DOOR_ROWS_MAX\s*=\s*\d+", src, re.M)                      # no second literal in graph_ops
    assert ops.door_rows_max_def() == f"DOOR_ROWS_MAX={cap}"
    assert "door_rows_max_def()" in src.split("def build_graph_library")[1].split("_LIB:")[0]   # the library build gets the define
    mk = (CSRC / "Makefile").read_text()
    assert mk.count("$(DOOR_ROWS_DEF)") == 7 and "-DFORMHP_DOOR_ROWS_MAX=$(DOOR_ROWS_MAX)" in mk   # door .o, xchg .o, GRAPH_SO, SIM_SO, DOOR_SIM_SO, both selftests
    pk = pathlib.Path(V100PEER.__file__).read_text()
    assert "rows_def" not in pk   # basis-13: formhp-einecode A-R1 (5deab22252, PF5 line): the peer loads peer_lib(SM70) built by graph_ops (``door_rows_max_def()`` above), no build of its own
    assert V100PEER.MAX_DECODE_BUCKET == cap


def test_a2_mutants_the_old_64_is_found():
    cuh = (CSRC / "formhp_door_kernels.cuh").read_text()
    assert _cuh_fallback(cuh.replace("#define FORMHP_DOOR_ROWS_MAX 256", "#define FORMHP_DOOR_ROWS_MAX 64")) == 64 != fr.DOOR_ADAPTER_MAX_ROWS
    # the cap is part of the library's cache key: another cap = another library, never a stale hit
    tag = ops._sources_tag()
    old = ops.DOOR_ROWS_MAX
    try:
        ops.DOOR_ROWS_MAX = 64
        assert ops._sources_tag() != tag
    finally:
        ops.DOOR_ROWS_MAX = old
    assert ops._sources_tag() == tag


@pytest.fixture(scope="module")
def xsim_wide(tmp_path_factory):
    """The exchange kernels over the host simulation, built the way the Python builders build them: through the Makefile with DOOR_ROWS_MAX from the one cap."""
    mp = pytest.MonkeyPatch()
    mp.setenv("DOOR_ROWS_MAX", str(fr.DOOR_ADAPTER_MAX_ROWS))
    try:
        yield bp._build(tmp_path_factory, "sitze16_wide")
    finally:
        mp.undo()


@pytest.mark.parametrize("rows", (128, 256))
def test_a2_the_tail_selftest_runs_at_the_wide_rows(xsim_wide, rows):
    x, d = bp._eps(2, max_rows=rows)
    ok, why = ops.tail_selftest(bp._tail_serial(xsim_wide), bp._tail_grid(xsim_wide, 3, 0), xep=x, dep=d, max_rows=rows, device="cpu", rows_set=(1, 8, rows))
    assert ok, why
    assert f"rows 1/8/{rows}" in why                  # the row count was NOT silently clipped to a 64 bound


@pytest.mark.parametrize("rows", (128, 256))
def test_a2_the_putgrid_selftest_runs_at_the_wide_rows(xsim_wide, rows):
    x, d = bp._eps(2, max_rows=rows)
    ok, why = ops.putdoor_selftest(bp._put_serial(xsim_wide), bp._put_grid(xsim_wide, 3, 0), xep=x, dep=d, experts=32, max_rows=rows, device="cpu", rows_set=(1, 8, rows))
    assert ok, why
    assert f"rows 1/8/{rows}" in why


def test_a2_mutant_a_64_bound_clips_the_selftest_rows_and_the_check_sees_it(xsim_wide, monkeypatch):
    monkeypatch.setattr(ops, "DOOR_ROWS_MAX", 64)     # mutant: the old literal
    x, d = bp._eps(2, max_rows=128)
    ok, why = ops.tail_selftest(bp._tail_serial(xsim_wide), bp._tail_grid(xsim_wide, 3, 0), xep=x, dep=d, max_rows=128, device="cpu", rows_set=(1, 8, 128))
    assert "rows 1/8/128" not in why                  # the 128-row case never ran: exactly what the test above would catch


# ================================================================================================================================== review A3: the window-prep bound
def _run(code):
    import sys as _sys
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="", PYTHONPATH=os.path.abspath(str(pathlib.Path(fr.__file__).resolve().parents[2])))
    p = subprocess.run([_sys.executable, "-c", textwrap.dedent(code)], env=env, capture_output=True, text=True, timeout=1500)
    out = [line for line in p.stdout.splitlines() if line.startswith("RES ")]
    assert out, p.stdout[-2000:] + p.stderr[-3000:]
    return out[0][4:]


def test_a3_the_kernel_bound_is_derived_from_the_row_cap():
    from flliper.srt.layers.moe import formhp_window_prep as wp

    assert wp.MAX_LOOKUPS == 1 << (fr.DOOR_ADAPTER_MAX_ROWS * wp.LOOKUP_TOPK_MAX - 1).bit_length() == 4096
    assert wp.MAX_LOOKUPS >= 128 * 10 and wp.PROVEN_LOOKUPS == 1024            # bs13..16 (104..128 rows x top-10) are inside the kernel now
    assert not re.search(r"^MAX_LOOKUPS\s*=\s*\d+\s*(#.*)?$", pathlib.Path(wp.__file__).read_text(), re.M)


def test_a3_the_selftest_covers_the_wide_rows_and_a_lowered_bound_declines_them():
    res = _run("""
        from flliper.srt.layers.moe import formhp_window_prep as wp
        prep = wp.WindowPrep(64, "cpu")
        ok, why = wp.selftest(prep, experts=64, top_k=10, rows=(104, 128), device="cpu")
        low = wp.WindowPrep(64, "cpu")
        low.max_lookups = wp.PROVEN_LOOKUPS            # the fall-back after a failed wide self-test
        ok2, why2 = wp.selftest(low, experts=64, top_k=10, rows=(128,), device="cpu")
        print("RES", ok, ok2, why2)
    """)
    assert res.startswith("True False ") and "declined rows=128" in res, res


def test_a3_an_oversize_window_is_named_once(caplog, monkeypatch):
    from flliper.srt.layers.moe import formhp_window_prep as wp

    prep = wp.WindowPrep(64, "cpu")
    prep.max_lookups = wp.PROVEN_LOOKUPS
    wp._SAID_CHAIN.clear()
    ids = torch.zeros((200, 10), dtype=torch.int64)
    args = dict(prep=prep, ids=ids, weights=torch.zeros((200, 10)), tier_row=torch.zeros(64, dtype=torch.uint8), slot_row=torch.zeros(64, dtype=torch.int16),
                cpu_row_row=torch.zeros(64, dtype=torch.int32), err=torch.zeros(1, dtype=torch.int64), cold1=torch.zeros(1, dtype=torch.int64), heat_row=None,
                tier_host=0, tier_cpu=3)
    if not wp._HAS_TRITON:
        pytest.skip("no triton")
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    with caplog.at_level(logging.WARNING, logger=wp.logger.name):
        assert wp.window_prep(**args) is None and wp.window_prep(**args) is None
    msgs = [r.getMessage() for r in caplog.records if "above the kernel's bound" in r.getMessage()]
    assert len(msgs) == 1 and "2000 lookups" in msgs[0] and "1024" in msgs[0]


def test_a3_the_wide_selftest_failure_lowers_the_bound_never_the_whole_kernel():
    import inspect

    from flliper.srt import formhp_graph_window as gw

    src = inspect.getsource(gw)
    assert "wp.wide_selftest(" in src and "wide self-test FAILED" in src and "wide self-test PASSED" in src
    assert "prep.max_lookups = wp.PROVEN_LOOKUPS" not in src      # the lowering lives in window_prep.wide_selftest (one place)


def test_b2_an_exception_of_the_wide_selftest_lowers_the_bound_and_is_named(monkeypatch):
    from flliper.srt.layers.moe import formhp_window_prep as wp

    def boom(*a, **k):  # mutant: the kernel does not translate at BLOCK 2048 / 4096 (Triton OutOfResources / a compiler error)
        raise RuntimeError("OutOfResources: out of resource: shared memory")

    kw = dict(experts=64, top_k=10, max_rows=128, device="cpu")
    # the raw self-test PROPAGATES the exception: without the guard the boot would crash here
    monkeypatch.setattr(wp, "window_prep", boom)
    with pytest.raises(RuntimeError, match="OutOfResources"):
        wp.selftest(wp.WindowPrep(64, "cpu"), experts=64, top_k=10, rows=(128,), device="cpu")
    prep = wp.WindowPrep(64, "cpu")
    assert prep.max_lookups == wp.MAX_LOOKUPS == 4096
    ok, why = wp.wide_selftest(prep, **kw)
    assert ok is False and "RuntimeError: OutOfResources" in why
    assert prep.max_lookups == wp.PROVEN_LOOKUPS == 1024                           # lowered to the proven bound, the kernel stays for the narrow buckets
    monkeypatch.undo()
    # a verdict (not an exception) of False lowers it too; a pass leaves it; nothing wide to test -> None
    monkeypatch.setattr(wp, "selftest", lambda prep, **k: (False, "differs at rows=128"))
    p2 = wp.WindowPrep(64, "cpu")
    ok2, why2 = wp.wide_selftest(p2, **kw)
    assert ok2 is False and "differs at rows=128" in why2 and p2.max_lookups == 1024
    seen = {}

    def passing(prep, **k):
        seen["rows"] = k["rows"]
        seen.setdefault("all", []).append(k["rows"])
        return True, "ok"

    monkeypatch.setattr(wp, "selftest", passing)
    p3 = wp.WindowPrep(64, "cpu")
    # bs32-1110 A2: one self-test per kernel BLOCK (rows 102 at BLOCK 1024, 128 at BLOCK 2048 for max_rows 128 and top-10), each in its own call
    ok3, why3 = wp.wide_selftest(p3, **kw)
    assert ok3 is True and why3.startswith("BLOCK:rows") and p3.max_lookups == 4096 and seen["rows"] == (128,) and seen["all"] == [(102,), (128,)]
    assert wp.wide_selftest(wp.WindowPrep(64, "cpu"), experts=64, top_k=10, max_rows=48, device="cpu")[0] is None
    # rows whose lookups exceed the bound are not tested (they run the chain anyway)
    p4 = wp.WindowPrep(64, "cpu")
    p4.max_lookups = 1024
    seen.clear()
    wp.wide_selftest(p4, experts=64, top_k=10, max_rows=256, device="cpu")
    assert seen["rows"] == (102,)


# ================================================================================================================================== review A5: a named error
def test_a5_rows_lib_is_the_trees_one_formhp_rows_module():
    """einecode S2 (553cd14384) replaced the path-loaded second instance (and its named 'formhp_rows.py not found at' error) by the normal import: the V100 side reads THE tree's module."""
    import flliper.srt.formhp_rows as the_module

    assert F.rows_lib() is the_module
    src = (MOE / "formhp_v100_forms.py").read_text()
    assert 'importlib.import_module("flliper.srt.formhp_rows")' in src and "spec_from_file_location" not in src


def test_a5_the_route_derives_its_lane_cap_from_the_same_module():
    src = (MOE / "formhp_v100_route.py").read_text()
    assert "from flliper.srt import formhp_rows" in src and "ROUTE_MAX_LANES = 1 << (_decode_rows_cap() * ROUTE_TOPK_MAX - 1).bit_length()" in src
    assert R.ROUTE_MAX_LANES == 1 << (fr.DOOR_ADAPTER_MAX_ROWS * R.ROUTE_TOPK_MAX - 1).bit_length()


# ================================================================================================================================== review A6: WARN + legacy told apart
def test_a6_the_v100_cap_is_a_warn_and_names_a_legacy_peer(clean_haus, caplog):
    f = FS.SeatRuntime.v100_seat_limit
    haus.register_v100(3, lambda: (0, 0), 16000.0, "v100a")                      # reported nothing = LEGACY
    with caplog.at_level(logging.INFO, logger="flliper.srt.formhp_seats"):
        assert f(b32._RT(SEATS16)) == 8
    recs = [r for r in caplog.records if "V100-CAP" in r.getMessage()]
    assert len(recs) == 1 and recs[0].levelno == logging.WARNING
    assert "reported NO max_decode_rows" in recs[0].getMessage() and "LEGACY" in recs[0].getMessage()
    caplog.clear()
    haus.reset_for_tests()
    haus.register_v100(3, lambda: (0, 0), 16000.0, "v100a", max_rows=64)         # REPORTED 64: another message
    with caplog.at_level(logging.INFO, logger="flliper.srt.formhp_seats"):
        assert f(b32._RT(SEATS16)) == 8
    recs = [r for r in caplog.records if "V100-CAP" in r.getMessage()]
    assert len(recs) == 1 and recs[0].levelno == logging.WARNING
    assert "REPORTED 64 rows" in recs[0].getMessage() and "LEGACY" not in recs[0].getMessage()


def test_a6_the_on_line_is_a_warn_when_the_target_is_missed(clean_haus):
    import inspect

    assert "(logger.warning if clamps_missed(rt) else logger.info)" in inspect.getsource(FS.try_engage)
    rt = b32._RT(SEATS16)
    haus.register_v100(3, lambda: (0, 0), 16000.0, "v100a", max_rows=128)
    assert FS.clamps_missed(rt) is False                                           # 128 rows = 16 seats: target met
    haus.reset_for_tests()
    haus.register_v100(3, lambda: (0, 0), 16000.0, "v100a", max_rows=64)
    assert FS.clamps_missed(rt) is True


# ================================================================================================================================== one argument list for the ladder (V100 host + 3080 peers)
@pytest.fixture
def _no_env_pins(monkeypatch):
    from flliper.srt.environ import envs

    monkeypatch.setattr(envs.FLLIPER_FORMHP_DOOR_MAX_ROWS, "get", lambda: 0)
    monkeypatch.setattr(envs.FLLIPER_FORMHP_PEER_GRAPH_ROWS, "get", lambda: "")


@pytest.mark.parametrize("seats", (6, 8, 16, 32))
def test_b1_ladder_for_seats_is_the_one_source_of_both_cards(seats, _no_env_pins):
    from flliper.srt import formhp_construct as fc

    sa = b32._sa(seats)
    rows = int(fc.exchange_kw_for(sa)["max_decode_rows"])
    one = fr.ladder_for_seats(sa, rows)
    assert one == fr.decode_ladder(seats, TPB, rows=rows, bs_sizes=fr._capture_bs(sa))
    assert list(one) == vh.ladder_for_launch(b32._ex(rows), sa)                  # the V100 buckets
    assert one == fc.peer_graph_rows_for(sa, rows)                               # the 3080 peers' graph rows
    assert fr.ladder_for_seats(sa) == fr.decode_ladder(seats, TPB, bs_sizes=fr._capture_bs(sa))   # default rows = seats x block


def test_b1b_the_cap_clamps_in_the_helper():
    sa = b32._sa(32)
    assert fr.ladder_for_seats(sa, 999)[-1] == fr.DOOR_ADAPTER_MAX_ROWS            # above the one cap: up to the cap
    assert fr.ladder_for_seats(sa, 256, cap=128)[-1] == 128                        # the V100's own cap argument clamps rows and ladder alike


def test_b1c_no_second_argument_list_and_the_3080_profile_constant_is_gone():
    import inspect

    from flliper.srt import formhp_construct as fc

    for fn in (vh.ladder_for_launch, fc.peer_graph_rows_for):
        calls = {n.func.attr for n in ast.walk(ast.parse(inspect.getsource(fn))) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
        assert "ladder_for_seats" in calls and "decode_ladder" not in calls, fn.__name__
    assert not hasattr(fr, "LADDER_DENSE_ROWS") and "LADDER_DENSE_ROWS" not in fr.__all__
    for p in b32.SRT.rglob("*.py"):
        assert "LADDER_DENSE_ROWS" not in p.read_text(), p
