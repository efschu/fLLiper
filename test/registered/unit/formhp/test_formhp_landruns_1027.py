"""formhp-landruns-1027: the flip's BAR1 UP landings of ALL layers of a seat go out in ONE unit (``SwapBar1Lanes.land_runs``).

formb115 (92d8f32fd, bs2-4): the flip landed every (seat, layer) run as its own staging unit -- up_bar1_to_host 15.4 + 13.0
units per job of ~1 expert, each a header D2H sync + ~20 torch calls (GIL hand-overs beside the scheduler thread). Checked:

* bytes: ``land_runs`` over several layers (push zone and BAR1 read, chunked by the staging room) lands exactly what the
  legacy per-run scatter lands, NaN exact scales keep the sidecar value;
* a wrong header (job / layer / expert) raises before any slot is written;
* torch calls per ``land_runs`` call are constant in the number of layers (push zone);
* ``_stage_up`` of a flip job builds ONE unit per seat for its BAR1 landings.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_formhp_lanegil_1027 import _Census, _block, _codec, _same_block  # noqa: E402

from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


def _fill_up(bar, seat, job, entries, src_blocks, rows_of):
    """Write UP slots ``k`` of ``seat`` (header + payload of expert slot ``a`` of ``src_blocks[l]``) through ``rows_of``."""
    codec = bar.codec
    for k, l, e, a in entries:
        r = rows_of(seat, k)
        r.zero_()
        sc._pack_block_rows_legacy(codec, src_blocks[l], [a], r)
        r[:, :16].copy_(torch.tensor([[job, l, e, 1]], dtype=torch.int32).view(torch.uint8).reshape(1, 16))


def _setup(push: bool):
    codec = _codec()
    bar = sc.SwapBar1Lanes.in_process(codec, slots=16, n_seats=2)
    if push:
        bar.in_process_up(n_seats=2)

        def rows_of(seat, k):
            b = bar.up_offset(seat, k)
            return bar.up_zone[b:b + bar.stride].view(1, bar.stride)
    else:
        def rows_of(seat, k):
            return bar.rows(seat, sc.UP, k, 1)
    return codec, bar, rows_of


ENTRIES = [(2, 0, 4, 1), (3, 0, 5, 3), (5, 2, 1, 0), (6, 1, 2, 5), (9, 3, 0, 2), (10, 3, 3, 4)]  # (k, layer, expert, src slot)
DST = {2: 5, 3: 0, 5: 2, 6: 4, 9: 3, 10: 1}  # k -> destination slot


def _runs(entries, blocks):
    by_layer = {}
    for k, l, e, _a in entries:
        by_layer.setdefault(l, []).append((k, e))
    return [([k for k, _e in v], l, [e for _k, e in v], blocks[l], [DST[k] for k, _e in v]) for l, v in by_layer.items()]


@pytest.mark.parametrize("push", [True, False])
def test_land_runs_bytes_equal_legacy(push, monkeypatch):
    codec, bar, rows_of = _setup(push)
    src = {l: _block(700 + l) for l in range(4)}
    _fill_up(bar, 1, 21, ENTRIES, src, rows_of)
    # a NaN exact scale on one row keeps the destination's sidecar value
    r = rows_of(1, 6)
    sc.exact_view(codec, r, sc._HDR_BYTES)[0, 0] = float("nan")
    if not push:  # two experts per staging chunk: the chunked BAR1 read path
        monkeypatch.setattr(sc, "staging_room_bytes", lambda dev: 2 * bar.stride)
    dst = {l: _block(800 + l) for l in range(4)}
    ref = {l: _block(800 + l) for l in range(4)}
    moved = bar.land_runs(1, 21, _runs(ENTRIES, dst))
    assert moved == len(ENTRIES) * bar.stride
    for k, l, _e, _a in ENTRIES:
        sc._scatter_rows_to_block_legacy(codec, ref[l], [DST[k]], rows_of(1, k).clone())
    for l in range(4):
        _same_block(dst[l], ref[l])
    assert bar.xfer.get("up_local" if push else "up", 0) == len(ENTRIES)


@pytest.mark.parametrize("push", [True, False])
@pytest.mark.parametrize("bad", ["job", "layer", "expert"])
def test_land_runs_wrong_header_raises_before_writing(push, bad):
    codec, bar, rows_of = _setup(push)
    src = {l: _block(710 + l) for l in range(4)}
    _fill_up(bar, 0, 30, ENTRIES, src, rows_of)
    hdr = rows_of(0, 9)[:, :16].view(torch.int32)
    hdr[0, {"job": 0, "layer": 1, "expert": 2}[bad]] += 1
    dst = {l: _block(820 + l) for l in range(4)}
    before = {l: _block(820 + l) for l in range(4)}
    with pytest.raises(sc.FormhpControlError, match="BAR1 UP slot 9 of seat 0"):
        bar.land_runs(0, 30, _runs(ENTRIES, dst))
    for l in range(4):
        _same_block(dst[l], before[l])  # no slot written: the headers are checked first


def test_land_run_single_layer_is_land_runs():
    codec, bar, rows_of = _setup(True)
    src = {0: _block(730)}
    ent = [(4, 0, 7, 2), (5, 0, 8, 4)]
    _fill_up(bar, 1, 5, ent, src, rows_of)
    a, b = _block(831), _block(831)
    bar.land_run(1, [4, 5], 5, 0, [7, 8], a, [1, 3])
    bar.land_runs(1, 5, [([4, 5], 0, [7, 8], b, [1, 3])])
    _same_block(a, b)


def test_land_runs_calls_constant_in_layers(monkeypatch):
    # formhp-upck-1110: the UP landing's checksum words come from the batched Triton kernel (2 launches; under TRITON_INTERPRET=1 the kernel BODY runs as
    # ~24 torch calls and its first call compiles) -- the census here is about the Python side not scaling with the layers, so the kernel is taken out
    # (its own pins: test_formhp_swap_upck_1110); the reference path of the snapshot is what is counted (unmarked rows: no checksum work at all).
    from flliper.srt.layers.moe import formhp_swap_rowck as _rowck

    monkeypatch.setattr(_rowck, "_HAVE_TRITON", False)
    res = {}
    for nl_ in (1, 12):
        codec, bar, rows_of = _setup(True)
        src = {l: _block(740 + l) for l in range(nl_)}
        ent = [(l, l, l % 6, l % 6) for l in range(nl_)]
        _fill_up(bar, 0, 3, ent, src, rows_of)
        dst = {l: _block(840 + l) for l in range(nl_)}
        runs = [([k], l, [e], dst[l], [a]) for k, l, e, a in ent]
        with _Census() as c:
            bar.land_runs(0, 3, runs)
        res[nl_] = c.n
    assert res[1] == res[12], res
    assert res[12] <= 25, res


def test_stage_up_flip_builds_one_unit_per_seat(monkeypatch):
    """The flip's BAR1 landings of a seat (several layers) arrive at the lanes as ONE unit calling land_runs once."""
    calls = []

    class _Bar:
        def land_runs(self, seat, job, runs):
            calls.append((seat, job, [(list(r[0]), r[1]) for r in runs]))
            return 0

    class _MB:
        bar = _Bar()
        codec = type("C", (), {"nbytes": 0})()
        stride = 64

    class _Store:
        mover = type("M", (), {"device": torch.device("cpu"), "bytes_h2d": 0, "bytes_d2h": 0})()

        class host:
            blocks = {l: object() for l in range(4)}

    class _Job:
        id = 7
        flip = True
        up = []
        cup_direct = []  # a4be9f805 (29.10. coldstart-1029): the CPU->card legs that skip the host-RAM round trip
        # (seat, k, layer, expert, peer_slot, spare, origin, host_addr)
        bup = [(0, 0, 0, 3, 0, 0, 0, 11), (0, 1, 2, 4, 0, 0, 0, 12), (0, 2, 3, 5, 0, 0, 0, 13),
               (1, 0, 1, 6, 0, 0, 0, 14)]
        dev_land = []
        staged = []
        xfer_bytes = 0
        stage_up_ms = 0.0
        path = {}

    drv = object.__new__(sc.CascadeSwapDriver)
    drv.mailbox = _MB()
    drv.store = _Store()
    lanes_seen = {}

    def _run_lanes(lanes, job, link=None):  # formhp-linkpace-1028: the stages pass their link direction
        lanes_seen.update({k: len(v) for k, v in lanes.items()})
        for v in lanes.values():
            for u in v:
                u()

    monkeypatch.setattr(drv, "_run_lanes", _run_lanes, raising=False)
    monkeypatch.setattr(drv, "_timed", lambda route, pairs, fn, job=None, link=None, step=None: (lambda: fn()),
                        raising=False)
    monkeypatch.setattr(drv, "_lane_share", lambda job, n: 1, raising=False)
    monkeypatch.setattr(drv, "_stage_bytes", lambda mv, job: 0, raising=False)
    monkeypatch.setattr(drv, "_batches", lambda xs: [xs], raising=False)
    drv._stage_up(_Job())
    assert lanes_seen == {"seat0": 1, "seat1": 1}
    assert sorted(calls) == [(0, 7, [([0], 0), ([1], 2), ([2], 3)]), (1, 7, [([0], 1)])]
