# SPDX-License-Identifier: Apache-2.0
"""formhp-upck-1110 (Ein Code, D): ONE host sync per UP landing, for EVERY card -- CPU only, plain pytest.

Boot 7xc4d: ``up_v100lane_to_host`` 0.63 GB/s at bs <= 4 -- the landing compared the sender's checksum words ROW BY ROW (one
``payload_checksum_row(...).cpu()`` per 2.64 MiB row, each a wait for the card behind its prefill kernels) plus a header sync and a meta sync.
The 3080 lane (``SwapBar1Lanes``) had the same loop. The fix lives ONCE in the shared lane: ``up_rows_snapshot`` brings ``rows[:, :44]`` and the
checksum words of ALL rows (``formhp_swap_rowck.rows_checksum``, bit-for-bit ``payload_checksum_row``) to the host in one D2H; the header check
leaves it for the verify that follows on the same rows; the V100 lane only states its profile (unmarked row = torn, format id, receipt rows).

Pinned:
  * the words of the batched checksum equal the per-row definition, and ``up_rows_snapshot`` carries header / sender words / flag / format id /
    recomputed words of every row;
  * a manipulated row is reported as bad -- exactly that (row, k) -- by the 3080 lane and by the V100 lane;
  * the sync count of a whole landing (header check + verify) is ONE ``Tensor.cpu`` call for the 3080 lane and for the V100 lane (spy);
  * MUTANT (the per-row sync back in ``_up_classify``): the same spy goes red;
  * the snapshot is consumed once and is never reused for other rows / another job (a re-look behind a flush fetches fresh bytes);
  * the offsets the snapshot assumes are the payload module's (format id at +40) and the checksum kernel guards an unaligned view.
"""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_rowck as ck  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_host as vh  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_lane_profile as vl  # noqa: E402
from flliper.srt.layers.quantization import nvfp4_expert_layouts as nl  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

pl = vl._pl   # the payload-format module the lane itself uses (formhp_swap_codec after the einecode move): one name for the test, never a second import path

N = 4   # experts of the block = rows of a job


@pytest.fixture(autouse=True)
def _every(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_P2P_CHECK", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_P2P_CHECK_EVERY", "1")


def _block(n: int = N, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randint(0, 256, s, dtype=torch.uint8, generator=g)  # noqa: E731
    return nl.MarlinExpertBlock(r(n, 160, 2560 * 4).view(torch.int32).reshape(n, 160, 2560), r(n, 40, 5120 * 4).view(torch.int32).reshape(n, 40, 5120),
                                r(n, 160, 1280).view(torch.float8_e4m3fn), r(n, 40, 2560).view(torch.float8_e4m3fn),
                                torch.randn(n, 1, generator=g).to(torch.bfloat16), torch.randn(n, 1, generator=g).to(torch.bfloat16))


class _Spy:
    """Counts the host syncs (``Tensor.cpu`` calls) between ``__enter__`` and ``__exit__``."""

    def __init__(self, monkeypatch):
        self.n = 0
        orig = torch.Tensor.cpu
        spy = self

        def cpu(t, *a, **k):
            spy.n += 1
            return orig(t, *a, **k)

        self._patch = lambda: monkeypatch.setattr(torch.Tensor, "cpu", cpu)

    def start(self):
        self.n = 0
        self._patch()
        return self


# ---------------------------------------------------------------------------------------------------------------- the 3080 lane (base)
def _lane3080(slots: int = 6):
    blk = _block()
    codec = sc.MarlinPayloadCodec.from_block(blk)
    lanes = sc.SwapBar1Lanes.in_process(codec, slots)
    lanes.in_process_up()
    return lanes, blk, codec


def _packed_3080(job: int = 5, n: int = N):
    """The 3080 marked every row (every=1) and pushed them into the 5090's zone: rows [0, n) of seat 0."""
    lanes, blk, codec = _lane3080()
    lanes.put_own_run(0, 0, job, 0, list(range(n)), blk, list(range(n)))
    assert lanes.check["up_marked"] == n
    lanes.push_up_rows(0, 0, n)
    return lanes, blk, codec


def _zone_rows(lanes, n: int) -> torch.Tensor:
    b = lanes.up_offset(0, 0)
    return lanes.up_zone[b:b + n * lanes.stride].view(n, lanes.stride)


def test_batched_words_equal_the_per_row_definition_and_the_snapshot_carries_every_field():
    lanes, _blk, codec = _packed_3080()
    rows = _zone_rows(lanes, N)
    got = ck.rows_checksum(rows, sc._HDR_BYTES, codec.nbytes)
    for j in range(N):
        assert got[j].tolist() == sc.payload_checksum_row(rows[j], codec.nbytes).tolist()
    snap = sc.up_rows_snapshot(rows, codec.nbytes)
    assert snap.shape == (N, sc._UP_SNAP_BYTES + 16) and snap.dtype == np.uint8
    assert np.ascontiguousarray(snap[:, :16]).view(np.int32).reshape(N, 4).tolist() == [[5, 0, e, 1] for e in range(N)]
    for j in range(N):
        assert np.ascontiguousarray(snap[j, 16:32]).view(np.int64).tolist() == got[j].tolist()          # the sender's words = the recomputed ones
        assert np.ascontiguousarray(snap[j, sc._UP_SNAP_BYTES:]).view(np.int64).tolist() == got[j].tolist()
        assert int(np.ascontiguousarray(snap[j, 32:36]).view(np.int32)[0]) == 1
    assert sc.up_rows_snapshot(rows, codec.nbytes, with_ck=False).shape == (N, sc._UP_SNAP_BYTES)


def test_the_snapshot_offsets_are_the_payload_modules():
    assert sc._UP_FID_OFF == pl.FORMAT_ID_OFFSET and sc._UP_SNAP_BYTES == pl.FORMAT_ID_OFFSET + 4
    assert sc._CK_OFF == 16 and sc._CK_FLAG == 32 and sc._HDR_BYTES == 64


def test_the_kernel_refuses_an_unaligned_storage_offset_to_the_reference_not_to_a_dead_kernel():
    base = torch.zeros(8192 * 2 + 2, dtype=torch.uint8)
    view = base[2:2 + 2 * 8192].view(2, 8192)            # storage_offset 2: not a multiple of 4 -> torch's int32 view would raise
    view[:, 64:64 + 4000] = torch.randint(0, 256, (2, 4000), dtype=torch.uint8)
    why = "rows not contiguous / row stride or storage offset not a multiple of 4"
    before = ck._STATE["fallback_why"].get(why, 0)
    with pytest.raises(RuntimeError, match="storage_offset"):   # the per-row definition cannot view such a row either: the guard is only the kernel's
        ck.rows_checksum(view, 64, 4000)
    assert ck._STATE["fallback_why"].get(why, 0) == before + 1 and ck._STATE["triton_failed"] == ""   # named, and the kernel is NOT marked dead for it


def test_a_manipulated_row_is_reported_as_exactly_that_row_by_the_3080_lane():
    lanes, _blk, _codec = _packed_3080()
    rows = _zone_rows(lanes, N)
    rows[2, sc._HDR_BYTES + 77] ^= 0x10                   # one payload byte of row 2 flipped on its way
    idx = [(j, j) for j in range(N)]
    lanes._check_up_headers(0, 5, rows, [(j, j, 0, j) for j in range(N)])
    assert lanes._up_classify(rows, idx, 5) == [(2, 2)]
    assert lanes.check["up_checked"] == N
    # the unmarked row of the 3080 (flag 0) is skipped, not bad (it marks every N-th only)
    rows[1, 32:36] = 0
    assert lanes._up_classify(rows, idx, 5, fresh=True) == [(2, 2)]


def _one_landing_3080(monkeypatch, n: int = N):
    lanes, blk, _codec = _packed_3080(n=n)
    monkeypatch.setattr(sc, "scatter_rows_multi", lambda *a, **k: None)   # the scatter's own syncs are not the check's
    spy = _Spy(monkeypatch).start()
    lanes.land_runs(0, 5, [(list(range(n)), 0, list(range(n)), blk, list(range(n)))])
    return spy.n, lanes


def test_a_3080_landing_costs_one_host_sync_not_one_per_row(monkeypatch):
    for n in (1, 3, N):
        syncs, lanes = _one_landing_3080(monkeypatch, n)
        assert syncs == 1, f"{n} rows: {syncs} host syncs"
        assert lanes.check["up_checked"] == n and lanes.check["mismatch"] == 0
        monkeypatch.undo()
        monkeypatch.setenv("FLLIPER_FORMHP_SWAP_P2P_CHECK", "1")
        monkeypatch.setenv("FLLIPER_FORMHP_SWAP_P2P_CHECK_EVERY", "1")


def test_mutant_the_per_row_sync_back_in_the_classification_is_red(monkeypatch):
    def per_row(self, rows, idx, job, *, count=True, fresh=False):   # the old loop: one .cpu() per row (+ the meta sync)
        meta = np.ascontiguousarray(rows[:, sc._CK_OFF:sc._CK_FLAG + 4].cpu().numpy())
        words = meta[:, :16].copy().view(np.int64).reshape(-1, 2)
        flags = meta[:, 16:20].copy().view(np.int32).reshape(-1)
        bad = []
        for j, k in idx:
            if int(flags[j]) != 1:
                continue
            got = sc.payload_checksum_row(rows[j], self.codec.nbytes).cpu().numpy()
            if got.tolist() != words[j].tolist():
                bad.append((int(j), int(k)))
        return bad

    monkeypatch.setattr(sc.SwapBar1Lanes, "_up_classify", per_row)
    with pytest.raises(AssertionError, match="host syncs"):
        syncs, _ = _one_landing_3080(monkeypatch)
        assert syncs == 1, f"{N} rows: {syncs} host syncs"


def test_the_snapshot_is_consumed_once_and_never_reused_for_other_rows_or_another_job():
    lanes, _blk, codec = _packed_3080()
    rows = _zone_rows(lanes, N)
    want = [(j, j, 0, j) for j in range(N)]
    lanes._check_up_headers(0, 5, rows, want)
    assert lanes._up_snap is not None
    a = lanes._up_snapshot_take(rows, 5)
    assert lanes._up_snap is None
    lanes._check_up_headers(0, 5, rows, want)
    snap_old = lanes._up_snap[1]
    rows[3, sc._HDR_BYTES + 5] ^= 0x01                    # the bytes change after the header check: a fresh look must see it
    fresh = lanes._up_snapshot_take(rows, 5, fresh=True)
    assert fresh[3, sc._UP_SNAP_BYTES:].tolist() != snap_old[3, sc._UP_SNAP_BYTES:].tolist()
    lanes._check_up_headers(0, 5, rows, want)
    other = lanes._up_snapshot_take(rows, 6)               # another job: not the stored one
    assert other is not lanes._up_snap and a.shape == other.shape


def test_a_header_that_does_not_match_raises_before_anything_is_kept():
    lanes, _blk, _codec = _packed_3080()
    rows = _zone_rows(lanes, N)
    with pytest.raises(sc.FormhpControlError, match="did not land"):
        lanes._check_up_headers(0, 9, rows, [(j, j, 0, j) for j in range(N)])   # job 9 asked, job 5 pushed
    assert lanes._up_snap is None


def test_the_3080_corruption_repair_path_still_lands_exact(monkeypatch):
    lanes, blk, _codec = _packed_3080(n=2)
    lanes.up_zone[lanes.up_offset(0, 1) + sc._HDR_BYTES + 11] ^= 0x5A    # the switch corrupted slot 1 on its way to the 5090
    z = _block(seed=0)
    lanes.land_run(0, [0, 1], 5, 0, [0, 1], z, [0, 1])
    assert lanes.check["mismatch"] == 1 and lanes.check["retry_ok"] == 1 and lanes.disabled.startswith("UP seat 0 job 5")


# ---------------------------------------------------------------------------------------------------------------- the V100 lane (same code)
def _lane_v100(tmp_path, slots: int = 6, up_ack: bool = False):
    blk = _block()
    codec = sc.MarlinPayloadCodec.from_block(blk)
    stride = vl.lane_stride(codec.nbytes)
    win = vh.ShmWindow.create(str(tmp_path / "stg.win"), slots * stride)
    zone = torch.zeros(slots * stride, dtype=torch.uint8)
    lane = vl.ring_lane(codec, slots, seat=2, tier=4, bdf="0000:14:00.0", mapping=vl.ShmLaneMapping(win), up_zone=zone)
    return lane, blk, codec, zone


def _v100_zone_rows(lane, codec, zone, n: int, job: int = 7) -> torch.Tensor:
    """What the V100 pushed: header (job, layer, expert, valid), its checksum words, the flag, the payload."""
    rows = zone[:n * lane.stride].view(n, lane.stride)
    g = torch.Generator().manual_seed(3)
    rows[:, sc._HDR_BYTES:sc._HDR_BYTES + codec.nbytes] = torch.randint(0, 256, (n, codec.nbytes), dtype=torch.uint8, generator=g)
    for j in range(n):
        rows[j, :16] = torch.tensor([job, 0, j, 1], dtype=torch.int32).view(torch.uint8)
        rows[j, 16:32] = sc.payload_checksum_row(rows[j], codec.nbytes).view(torch.uint8)
        rows[j, 32:36] = torch.tensor([1], dtype=torch.int32).view(torch.uint8)
    return rows


def test_a_manipulated_row_is_reported_as_exactly_that_row_by_the_v100_lane(tmp_path):
    lane, _blk, codec, zone = _lane_v100(tmp_path)
    rows = _v100_zone_rows(lane, codec, zone, N)
    rows[1, sc._HDR_BYTES + 900] ^= 0x04
    idx = [(j, j) for j in range(N)]
    lane._check_up_headers(2, 7, rows, [(j, j, 0, j) for j in range(N)])
    assert lane._up_classify(rows, idx, 7) == [(1, 1)]
    # the V100 always marks: an unmarked row is torn (bad), unlike the 3080's
    rows[3, 32:36] = 0
    assert lane._up_classify(rows, idx, 7, fresh=True) == [(1, 1), (3, 3)]
    # a payload stamped with another format is bad by name
    rows[3, 32:36] = torch.tensor([1], dtype=torch.int32).view(torch.uint8)
    rows[0, pl.FORMAT_ID_OFFSET:pl.FORMAT_ID_OFFSET + 4] = torch.tensor([pl.FORMAT_IDS["fp8"]], dtype=torch.int32).view(torch.uint8)
    assert lane._up_classify(rows, idx, 7, fresh=True) == [(0, 0), (1, 1)]


def test_a_v100_landing_check_costs_one_host_sync(tmp_path, monkeypatch):
    lane, _blk, codec, zone = _lane_v100(tmp_path)
    rows = _v100_zone_rows(lane, codec, zone, N)
    spy = _Spy(monkeypatch).start()
    lane._check_up_headers(2, 7, rows, [(j, j, 0, j) for j in range(N)])
    lane._verify_up(2, 7, rows, [(j, j) for j in range(N)])
    assert spy.n == 1, f"{spy.n} host syncs for header check + verify of {N} rows"
    assert lane.check["up_checked"] == N


def test_a_v100_corruption_is_refused_by_name_and_switches_the_lane_off(tmp_path):
    lane, _blk, codec, zone = _lane_v100(tmp_path)
    rows = _v100_zone_rows(lane, codec, zone, N)
    rows[2, sc._HDR_BYTES + 5] ^= 0x01
    lane._check_up_headers(2, 7, rows, [(j, j, 0, j) for j in range(N)])
    with pytest.raises(sc.LaneRefusedError, match=r"CHECKSUM MISMATCH.*slots \[2\]"):
        lane._verify_up(2, 7, rows, [(j, j) for j in range(N)])
    assert lane.disabled and lane.fx["refused_checksum"] == 1


def test_the_warm_up_is_the_shared_lanes_and_names_nothing_on_a_cpu_lane(tmp_path):
    lane, _blk, _codec, _zone = _lane_v100(tmp_path)
    assert "warm" not in vl.RingZoneProfile.METHODS and "_lane_device" not in vl.RingZoneProfile.METHODS   # not a profile copy: the base's
    assert lane.warm() == "" and lane._lane_device() is None
    l3, _b, _c = _lane3080()
    assert l3.warm() == "" and l3.warm(torch.device("cpu")) == ""


def test_the_3080_lane_warms_the_kernel_with_its_real_geometry_at_the_open(monkeypatch):
    lanes, _blk, codec = _lane3080()
    seen = {}
    monkeypatch.setattr(ck, "warm", lambda dev, **kw: seen.update(dev=dev, **kw) or "")
    assert lanes.warm(torch.device("cuda", 0)) == ""
    assert seen["stride"] == lanes.stride and seen["base"] == sc._HDR_BYTES and seen["nbytes"] == codec.nbytes
    monkeypatch.setattr(ck, "warm", lambda dev, **kw: "no triton")
    assert lanes.warm(torch.device("cuda", 0)) == "no triton"      # a failure is the caller's named warning (open_swap_bar1), the reference serves
    import inspect

    assert "lanes.warm(device)" in inspect.getsource(sc.open_swap_bar1)    # the 3080 / host open warms it at BOOT, not in the first job's staging unit


# ---------------------------------------------------------------------------------------------------------------- the 3080's DOWN read-back check
class _SyncSpy:
    """Counts the host-wait primitives a verify may use: ``torch.equal`` (a wait per call), ``Tensor.tolist`` / ``item`` / ``__bool__`` / ``cpu``."""

    def __init__(self, monkeypatch):
        self.n = {"equal": 0, "tolist": 0, "item": 0, "bool": 0, "cpu": 0}
        spy = self
        for key, owner, name in (("equal", torch, "equal"), ("tolist", torch.Tensor, "tolist"), ("item", torch.Tensor, "item"),
                                 ("bool", torch.Tensor, "__bool__"), ("cpu", torch.Tensor, "cpu")):
            orig = getattr(owner, name)

            def wrap(*a, __k=key, __o=orig, **kw):
                spy.n[__k] += 1
                return __o(*a, **kw)

            monkeypatch.setattr(owner, name, wrap)

    @property
    def total(self) -> int:
        return sum(self.n.values())


def _verify_down_only(monkeypatch, n: int = N):
    lanes, blk, _codec = _lane3080()
    lanes.addr = None                                   # the Python put path (the native one needs raw BAR1 addresses)
    stages = []
    orig_put = lanes._put

    def put(seat, off, src):
        orig_put(seat, off, src)
        stages.append(src)

    lanes._put = put
    lanes.put_block_run(0, 0, 3, 0, list(range(n)), blk, list(range(n)))       # writes (and verifies once, unspied, at every=1)
    chunk = stages[0].view(n, lanes.stride)
    checks = [(0, j, j) for j in range(n)]
    spy = _SyncSpy(monkeypatch)
    bad = lanes._verify_down(0, [chunk], checks)
    return bad, spy, lanes


def test_the_3080_down_read_back_check_costs_one_host_sync_per_chunk_not_one_per_row(monkeypatch):
    for n in (1, 3, N):
        bad, spy, lanes = _verify_down_only(monkeypatch, n)
        assert bad == [] and spy.n["equal"] == 0, spy.n
        assert spy.n["tolist"] == 1 and spy.total == 1, f"{n} rows: {spy.n}"
        monkeypatch.undo()
        monkeypatch.setenv("FLLIPER_FORMHP_SWAP_P2P_CHECK", "1")
        monkeypatch.setenv("FLLIPER_FORMHP_SWAP_P2P_CHECK_EVERY", "1")


def test_the_3080_down_read_back_check_names_exactly_the_corrupted_row(monkeypatch):
    lanes, blk, _codec = _lane3080()
    lanes.addr = None
    kept = []
    orig_put = lanes._put

    def put(seat, off, src):
        orig_put(seat, off, src)
        kept.append(src)

    lanes._put = put
    lanes.put_block_run(0, 0, 3, 0, list(range(N)), blk, list(range(N)))
    chunk = kept[0].view(N, lanes.stride)
    lanes.regions[0][lanes.offset(sc.DOWN, 2) + sc._HDR_BYTES + 9] ^= 0xFF          # the link corrupted slot 2 after it landed
    before = lanes.check["down_checked"]
    bad = lanes._verify_down(0, [chunk], [(0, j, j) for j in range(N)])
    assert bad == [(2, 2)] and lanes.check["down_checked"] == before + N


def test_mutant_a_wait_per_checked_row_in_the_down_check_is_red(monkeypatch):
    def per_row(self, seat, stages, checks):               # the old loop: torch.equal = one wait per checked row
        bad = []
        for si, j, k in checks:
            src = stages[si][j]
            back = torch.empty_like(src)
            self._get(seat, self.offset(sc.DOWN, k), back)
            self.check["down_checked"] += 1
            if not torch.equal(back, src):
                bad.append((si * 1_000_000 + j, int(k)))
        return bad

    monkeypatch.setattr(sc.SwapBar1Lanes, "_verify_down", per_row)
    with pytest.raises(AssertionError):
        bad, spy, _l = _verify_down_only(monkeypatch)
        assert bad == [] and spy.n["equal"] == 0 and spy.total == 1, spy.n


# ---------------------------------------------------------------------------------------------------------------- where the kernel does not serve
def test_without_the_kernel_the_words_are_computed_for_flagged_rows_only_and_in_one_more_sync(monkeypatch):
    lanes, _blk, codec = _packed_3080()
    rows = _zone_rows(lanes, N)
    rows[1, 32:36] = 0                                        # the 3080 marks every N-th row: row 1 is unmarked, never compared
    monkeypatch.setattr(ck, "_HAVE_TRITON", False)
    spy = _Spy(monkeypatch).start()
    snap = sc.up_rows_snapshot(rows, codec.nbytes)
    assert spy.n == 2
    for j in (0, 2, 3):
        assert np.ascontiguousarray(snap[j, sc._UP_SNAP_BYTES:]).view(np.int64).tolist() == sc.payload_checksum_row(rows[j], codec.nbytes).tolist()
    assert not snap[1, sc._UP_SNAP_BYTES:].any()               # no work for the unmarked row
    unmarked_all = _zone_rows(lanes, N).clone()
    unmarked_all[:, 32:36] = 0
    spy2 = _Spy(monkeypatch).start()
    sc.up_rows_snapshot(unmarked_all, codec.nbytes)
    assert spy2.n == 1                                         # nothing flagged: heads only


def test_reference_why_names_what_rows_checksum_counts():
    r = torch.zeros((2, 8192), dtype=torch.uint8)
    assert ck.reference_why(r, 64, 4001) == "payload bytes not a multiple of 4"
    assert ck.reference_why(r, 62, 4000) == "payload base not a multiple of 4"
    assert ck.reference_why(r.t().contiguous().t(), 64, 4000).startswith("rows not contiguous")
    assert ck.reference_why(torch.zeros((0, 8192), dtype=torch.uint8), 64, 4000) == ""


# ---- H5: the ONE proof line of warm() -- did Triton's disk cache serve the compile? (jit_build=0: Triton is not the nvcc build) ---------------------
WARM_RE = r"^FORMHP-SWAP-ROWCK WARM ms=\d+\.\d triton_cache=(hit|miss|unknown|not_run|failed) new_entries=(\d+|-) dir=\S+ kernel=triton jit_build=0$"


def test_cache_verdict_table():
    assert ck._cache_verdict(2, 2, True, False) == "hit"                       # kernel ran, cache grew by nothing: loaded from the plate
    assert ck._cache_verdict(2, 3, True, False) == "miss"                      # >=1 new entry: compiled here
    assert ck._cache_verdict(None, 3, True, False) == ck._cache_verdict(2, None, True, False) == "unknown"
    assert ck._cache_verdict(2, 2, False, False) == "not_run"                  # no launch at all (no CUDA): the counts say nothing
    assert ck._cache_verdict(2, 2, False, True) == ck._cache_verdict(2, 3, True, True) == "failed"


def test_cache_probe_counts_the_entry_dirs_under_the_env_folder(tmp_path, monkeypatch):
    (tmp_path / "k-aaa").mkdir()
    (tmp_path / "k-bbb").mkdir()
    (tmp_path / "stray.txt").write_text("x")                                   # not an entry: only subdirectories count
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    d, n = ck._cache_probe()
    assert d == str(tmp_path) and n == 2
    (tmp_path / "k-ccc").mkdir()
    assert ck._cache_probe() == (str(tmp_path), 3)                             # the SECOND probe sees the growth: the miss case
    miss = str(tmp_path / "gone")
    monkeypatch.setenv("TRITON_CACHE_DIR", miss)
    d3, n3 = ck._cache_probe()                                                 # folder not there yet: counts 0, never raises
    assert d3 == miss and n3 == 0
    f = tmp_path / "stray.txt"
    monkeypatch.setenv("TRITON_CACHE_DIR", str(f))                             # a FILE as cache folder: counted as None (unreadable), never raises
    assert ck._cache_probe()[1] is None


def test_warm_line_is_the_one_form_the_boot_check_greps():
    import re

    pat = re.compile(WARM_RE)
    assert pat.match(ck._warm_line(12.34, "hit", 0, "/root/.triton/cache"))
    assert ck._warm_line(12.34, "hit", 0, "/root/.triton/cache") == \
        "FORMHP-SWAP-ROWCK WARM ms=12.3 triton_cache=hit new_entries=0 dir=/root/.triton/cache kernel=triton jit_build=0"
    assert pat.match(ck._warm_line(7.5, "not_run", None, "")) and pat.match(ck._warm_line(0.0, "failed", 1, "/x/y"))


def test_warm_logs_exactly_one_proof_line_even_when_it_returns_the_empty_string(caplog, tmp_path, monkeypatch):
    import logging
    import re

    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    with caplog.at_level(logging.INFO, logger=ck.logger.name):
        got = ck.warm()                                                        # this box: CUDA_VISIBLE_DEVICES='' -> no launch: '' AND still the line (not_run)
    assert got == ""
    lines = [r.getMessage() for r in caplog.records if f"{ck.MARK} WARM" in r.getMessage()]
    assert len(lines) == 1 and re.compile(WARM_RE).match(lines[0]) and lines[0].split("dir=")[1].split(" kernel=")[0] == str(tmp_path)
    assert "triton_cache=not_run" in lines[0]                                  # nothing launched here: not_run, not a lying hit


def test_mutant_swapped_verdict_is_red():
    """Mutant: ``hit``/``miss`` swapped in _cache_verdict -- the table above turns red against it (source copy, replace; the pattern of test_formhp_v100_grouped_min_t_env_1110)."""
    import inspect

    src = inspect.getsource(ck._cache_verdict)
    assert '"miss" if n_after > n_before else "hit"' in src
    mut = src.replace('"miss" if n_after > n_before else "hit"', '"hit" if n_after > n_before else "miss"')
    ns: dict = {}
    exec(compile(mut, "<mutant>", "exec"), ck.__dict__, ns)  # noqa: S102 -- a copy of OUR OWN function source
    assert ck._cache_verdict(2, 2, True, False) == "hit" and ck._cache_verdict(2, 3, True, False) == "miss"
    assert ns["_cache_verdict"](2, 2, True, False) == "miss"                    # the swapped words: exactly what the table test refuses to accept
