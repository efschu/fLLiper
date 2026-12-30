# SPDX-License-Identifier: Apache-2.0
"""(382) formhp-dense-spill-1130: dense weights without a host mirror leave the card into ONE file on the NVMe and come back from it (CPU).

Why: the image phase needs more of the 5090 than the sources with a way back give (account Z1E22 29.11.: free 1119 + dense of PF2b's stage
layers 2600 + expert rows 12578 = 16297 MiB against 15927 + 400). The dense weights of the other layers have no copy off the card; a second page-locked
mirror (~3.7 GiB) is what the host does not have (2-9 GiB available in operation).

Pinned:
  * the file (REAL file, real bytes): block-aligned reservations, bit-exact round trips through a small buffer in chunks, unlinked at once (no file of
    another boot can be read back), ranges beyond the reservation / unaligned offsets / a closed file are named errors, the buffered fallback works;
  * the real ops (``TmsOps.spill_out`` / ``spill_in``, torch CPU tensors, the form store's PinnedBlock as the buffer): bit-exact, any dtype;
  * DenseFree with ``spill=`` (the fake saver of test_formhp_pf2bdensefree_1110): no host mirror is made, the pages really go, the reload reads the file
    and maps everything back; the file is written ONCE (a second release writes nothing, a weight written since goes to the SAME range); a tensor that
    HAS a host mirror keeps it; the PF2b call (no ``spill``) is unchanged and still makes its host mirror for a tensor the file already holds."""
from __future__ import annotations

import mmap
import os

import pytest

torch = pytest.importorskip("torch")

from flliper.srt import formhp_dense_spill as SP  # noqa: E402
from flliper.srt import formhp_pf2b_densefree as DF  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=15, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

from test_formhp_pf2bdensefree_1110 import FakeOps, MiB, _card_with_layers  # noqa: E402


def _buf(n):
    mm = mmap.mmap(-1, n, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)      # page-aligned, as O_DIRECT needs
    return torch.frombuffer(mm, dtype=torch.uint8), mm


@pytest.fixture
def spill(tmp_path):
    s = SP.SpillFile(str(tmp_path))
    yield s
    s.close()


# ------------------------------------------------------------------------------------------------------------------------- the file
def test_reservations_are_block_aligned_and_the_file_has_no_name(tmp_path, spill):
    assert spill.unlinked and os.listdir(tmp_path) == [], "the file must be gone from the directory: its bytes live with the descriptor"
    a, b, c = spill.reserve(1), spill.reserve(4096), spill.reserve(4097)
    assert (a, b, c) == (0, 4096, 8192) and spill.size == 8192 + 8192
    assert SP.pad(0) == 0 and SP.pad(1) == 4096 and SP.pad(4096) == 4096 and SP.pad(4097) == 8192
    with pytest.raises(SP.SpillError):
        spill.reserve(0)


@pytest.mark.parametrize("nbytes", [1, 4095, 4096, 4097, 3 * 4096 + 17, (1 << 20) + 5])
def test_a_round_trip_through_a_small_buffer_is_bit_exact(spill, nbytes):
    """The buffer (64 KiB) is smaller than the larger tensors: chunks, the last one padded to a block."""
    g = torch.Generator().manual_seed(nbytes)
    src = torch.randint(0, 256, (nbytes,), dtype=torch.uint8, generator=g)
    buf_t, buf_mm = _buf(64 << 10)
    other = spill.reserve(8192)                                   # a neighbour before ...
    off = spill.reserve(nbytes)
    after = spill.reserve(8192)                                   # ... and behind
    guard = torch.full((8192,), 0xA5, dtype=torch.uint8)
    SP.copy_out(guard, spill, other, buf_t, buf_mm)
    SP.copy_out(guard, spill, after, buf_t, buf_mm)
    assert SP.copy_out(src, spill, off, buf_t, buf_mm) == nbytes
    dst = torch.zeros(nbytes, dtype=torch.uint8)
    assert SP.copy_in(dst, spill, off, buf_t, buf_mm) == nbytes
    assert torch.equal(dst, src)
    for o in (other, after):                                      # the padding of a transfer never reaches a neighbour's range
        back = torch.zeros(8192, dtype=torch.uint8)
        SP.copy_in(back, spill, o, buf_t, buf_mm)
        assert torch.equal(back, guard)
    assert "written" in spill.line() and spill.stats["written"] == nbytes + 2 * 8192 and spill.stats["read"] == nbytes + 2 * 8192


def test_named_errors(spill):
    buf_t, buf_mm = _buf(8192)
    off = spill.reserve(4096)
    with pytest.raises(SP.SpillError, match="not on a 4096-byte block"):
        spill.write(off + 1, buf_mm, 10)
    with pytest.raises(SP.SpillError, match="beyond the reserved"):
        spill.read(off + 4096, buf_mm, 10)
    with pytest.raises(SP.SpillError, match="the buffer holds"):
        spill.reserve(64 << 10)
        spill.write(4096, buf_mm, 16 << 10)
    with pytest.raises(SP.SpillError, match="holds no block"):
        SP.copy_out(torch.zeros(8, dtype=torch.uint8), spill, off, torch.zeros(16, dtype=torch.uint8), bytearray(16))
    spill.close()
    with pytest.raises(SP.SpillError, match="closed"):
        spill.read(off, buf_mm, 10)
    spill.close()                                                 # idempotent


def test_no_directory_is_a_named_refusal(monkeypatch):
    monkeypatch.delenv(SP.DIR_ENV, raising=False)
    with pytest.raises(SP.SpillError, match="no directory"):
        SP.SpillFile(None)


def test_the_buffered_fallback_round_trips(tmp_path, monkeypatch):
    """A filesystem without O_DIRECT: the open falls back, the transfers work, the pages are dropped behind them (best effort)."""
    real = os.open
    monkeypatch.setattr(os, "open", lambda p, flags, mode=0o777: (_ for _ in ()).throw(OSError(22, "no O_DIRECT")) if flags & getattr(os, "O_DIRECT", 0)
                        else real(p, flags, mode))
    s = SP.SpillFile(str(tmp_path))
    monkeypatch.undo()
    try:
        assert s.direct is False
        buf_t, buf_mm = _buf(16 << 10)
        src = torch.arange(10000, dtype=torch.int64).view(-1).view(torch.uint8)
        off = s.reserve(int(src.numel()))
        SP.copy_out(src, s, off, buf_t, buf_mm)
        dst = torch.zeros_like(src)
        SP.copy_in(dst, s, off, buf_t, buf_mm)
        assert torch.equal(dst, src)
    finally:
        s.close()


def test_the_chunk_switch(monkeypatch):
    monkeypatch.delenv(SP.CHUNK_ENV, raising=False)
    assert SP.chunk_bytes() == 64 << 20
    monkeypatch.setenv(SP.CHUNK_ENV, "1")
    assert SP.chunk_bytes() == 1 << 20
    monkeypatch.setenv(SP.CHUNK_ENV, "x")
    assert SP.chunk_bytes() == 64 << 20


# ------------------------------------------------------------------------------------------------------------------------- the real ops
def test_the_real_ops_move_a_tensor_of_any_dtype_bit_exact(spill, monkeypatch):
    monkeypatch.setenv(SP.CHUNK_ENV, "1")                         # 1 MiB buffer: the 2.4 MiB tensor goes in three chunks
    ops = DF.TmsOps(spans=object())
    g = torch.Generator().manual_seed(7)
    for t in (torch.randn(300, 1000, generator=g, dtype=torch.float16), torch.randint(-128, 127, (4097,), dtype=torch.int8, generator=g),
              torch.randn(77, 13, generator=g, dtype=torch.float32)):
        want = t.clone()
        nb = int(t.numel()) * int(t.element_size())
        off = spill.reserve(nb)
        assert ops.spill_out(t, spill, off) == nb
        t.zero_()
        assert ops.spill_in(t, spill, off) == nb
        assert torch.equal(t, want)
    assert ops._spill_buf().nbytes == 1 << 20, "ONE transfer buffer, kept"


# ------------------------------------------------------------------------------------------------------------------------- DenseFree over the fake saver
class SpillOps(FakeOps):
    """The fake saver's ops plus the two spill transfers: they book what was written where and insist on mapped pages for the way back."""

    def __init__(self, card):
        super().__init__(card)
        self.out, self.back = [], []

    def spill_out(self, t, spill, offset):
        for o in range(t.off, t.off + t.nb, 4096):
            assert self.card.is_mapped(t.base, o), "a page left the card before its bytes were in the file"
        self.out.append((t.name, int(offset), t.nb))
        return t.nb

    def spill_in(self, t, spill, offset):
        for o in range(t.off, t.off + t.nb, 4096):
            assert self.card.is_mapped(t.base, o), "the file was read into an unmapped page"
        self.back.append((t.name, int(offset)))
        t._version += 1                                           # an in-place write raises the version, as torch does
        t.refilled = True
        return t.nb

    def restore(self, t, buf):
        super().restore(t, buf)
        t._version += 1


class FakeSpill:
    def __init__(self):
        self.size = 0

    def reserve(self, n):
        off = self.size
        self.size += SP.pad(n)
        return off


def test_a_spilling_release_makes_no_host_mirror_and_the_reload_reads_the_file():
    c, ts, other = _card_with_layers()
    ops, sp = SpillOps(c), FakeSpill()
    df = DF.DenseFree(ops)
    before = c.mapped_bytes()
    rep = df.release(ts, episode=-2, spill=sp)
    assert c.d2h == 0 and df._mirror == {}, "a host mirror was made although the release spills"
    assert rep.spill_new_mib == 24.0 and rep.mirror_new_mib == 0.0 and "spill_new=24MiB" in rep.line("release")
    assert rep.released_mib == 22.0 and before - c.mapped_bytes() == 22 * MiB, "the pages must really go"
    assert [n for n, _o, _nb in ops.out] == ["w0", "w1", "w2", "w3"] and [o for _n, o, _nb in ops.out] == [0, 6 * MiB, 12 * MiB, 18 * MiB]
    r2 = df.reload(-2)
    assert df.resident and c.mapped_bytes() == before
    assert r2.source == "host=0/peer=0/file=4" and sorted(n for n, _o in ops.back) == ["w0", "w1", "w2", "w3"]
    assert all(getattr(t, "refilled", False) for t in ts.values())


def test_the_file_is_written_once(monkeypatch):
    """The reload's in-place write raises every tensor's version; the file's copy is re-stamped, so the next pause writes nothing."""
    c, ts, _other = _card_with_layers()
    ops, sp = SpillOps(c), FakeSpill()
    df = DF.DenseFree(ops)
    df.release(ts, episode=-2, spill=sp)
    df.reload(-2)
    n_out, size = len(ops.out), sp.size
    rep = df.release(ts, episode=-3, spill=sp)
    assert len(ops.out) == n_out and sp.size == size and rep.spill_new_mib == 0.0
    df.reload(-3)
    # a weight written since: its copy is written again, into the SAME range
    ts["layers.1/w"]._version += 5
    rep = df.release(ts, episode=-4, spill=sp)
    assert rep.spill_new_mib == 6.0 and ops.out[-1] == ("w1", 6 * MiB, 6 * MiB) and sp.size == size
    df.reload(-4)


def test_a_tensor_with_a_host_mirror_keeps_it_and_the_pf2b_call_is_unchanged():
    c, ts, _other = _card_with_layers()
    ops, sp = SpillOps(c), FakeSpill()
    df = DF.DenseFree(ops)
    stage = {k: ts[k] for k in ("layers.2/w", "layers.3/w")}          # what a PF2b episode releases: host mirror, as always
    rep = df.release(stage, episode=1)
    assert c.d2h == 2 and rep.mirror_new_mib == 12.0 and rep.spill_new_mib == 0.0 and ops.out == []
    assert df.reload(1).source == "host=2/peer=0"
    # the image phase releases everything: the two mirrored tensors keep their mirror, the other two go to the file
    rep = df.release(ts, episode=-2, spill=sp)
    assert c.d2h == 2, "a second host mirror was made"
    assert [n for n, _o, _nb in ops.out] == ["w0", "w1"] and rep.spill_new_mib == 12.0 and rep.mirror_new_mib == 0.0
    assert df.reload(-2).source == "host=2/peer=0/file=2"
    # a PF2b episode over a tensor the FILE holds (no spill passed): it makes its host mirror as before, and the mirror is the source from then on
    rep = df.release({"layers.0/w": ts["layers.0/w"]}, episode=2)
    assert c.d2h == 3 and rep.mirror_new_mib == 6.0
    assert df.reload(2).source == "host=1/peer=0"
    rep = df.release(ts, episode=-3, spill=sp)
    assert [n for n, _o, _nb in ops.out] == ["w0", "w1"], "w0 has a host mirror now: nothing more goes to the file for it"
    assert df.reload(-3).source == "host=3/peer=0/file=1"


def test_an_ops_without_the_spill_transfers_falls_back_to_the_host_mirror():
    """DANGER DIRECTION: no silent loss -- an ops object that cannot spill mirrors in host RAM as before."""
    c, ts, _other = _card_with_layers()
    ops = FakeOps(c)
    df = DF.DenseFree(ops)
    rep = df.release(ts, episode=-2, spill=FakeSpill())
    assert c.d2h == 4 and rep.mirror_new_mib == 24.0 and rep.spill_new_mib == 0.0
    assert df.reload(-2).source == "host=4/peer=0"


def test_a_tensor_without_any_copy_is_a_named_failure():
    df = DF.DenseFree(FakeOps(_card_with_layers()[0]))
    with pytest.raises(DF.DenseReloadFailed, match="neither a host mirror nor a range of the spill file"):
        df._restore("nobody", object())


# ------------------------------------------------------------------------------------------------------------------------- (388) the PHYS instrument
class PhysOps(SpillOps):
    """The fake saver with a driver: ``free_bytes`` follows the mapped bytes -- except for the bases in ``stuck`` (their unmapped bytes never
    reach the driver: what the device showed for two thirds of a release, Z1E24 30.11.)."""

    TOTAL = 1 << 40

    def __init__(self, card, stuck=()):
        super().__init__(card)
        self.stuck = set(stuck)

    def free_bytes(self):
        gone = 0
        for base, size in self.card.size.items():
            if base in self.stuck:
                continue
            gone += size - sum(b - a for a, b in self.card.mapped[base])
        return self.TOTAL // 2 + gone


def test_388_the_release_names_what_reached_the_driver(caplog):
    import logging

    c, ts, _other = _card_with_layers()
    df = DF.DenseFree(PhysOps(c))
    with caplog.at_level(logging.INFO):
        rep = df.release(ts, episode=-1, spill=FakeSpill())
    assert "PHYS episode=-1 unmapped=22MiB driver_free=+22MiB (100 %)" in caplog.text and "segments 1: full 1 (22 MiB) partial 0" in caplog.text
    assert df.last_phys == {"virtual_mib": 22.0, "driver_mib": 22.0, "full": 1, "partial": 0, "none": 0} and rep.released_mib == 22.0
    assert not any(r.levelno >= logging.WARNING for r in caplog.records), "everything arrived: an INFO line"
    df.reload(-1)


def test_388_metal_bytes_the_plan_unmapped_that_never_reach_the_driver_are_a_warning(caplog):
    """DANGER DIRECTION (device Z1E24: "released=6294MiB", the card 1.9 GiB freer): ``released`` is the plan's count -- the instrument reads the
    driver and names the segments whose bytes did not arrive, by their first tensor."""
    import logging

    c, ts, _other = _card_with_layers()
    df = DF.DenseFree(PhysOps(c, stuck={0x10000000}))
    with caplog.at_level(logging.INFO):
        df.release(ts, episode=-2, spill=FakeSpill())
    assert "PHYS episode=-2 unmapped=22MiB driver_free=+0MiB (0 %)" in caplog.text and "none 1 (22 MiB)" in caplog.text
    assert "none: layers.0/w (22->+0)" in caplog.text
    assert any(r.levelno == logging.WARNING and "PHYS" in r.getMessage() for r in caplog.records)
    df.reload(-2)


def test_388_the_instrument_has_a_switch_and_an_ops_without_a_driver_reading_is_not_asked(monkeypatch, caplog):
    import logging

    c, ts, _other = _card_with_layers()
    monkeypatch.setenv(DF.PHYS_ENV, "0")
    df = DF.DenseFree(PhysOps(c))
    with caplog.at_level(logging.INFO):
        df.release(ts, episode=-1, spill=FakeSpill())
        df.reload(-1)
    assert "PHYS" not in caplog.text
    monkeypatch.delenv(DF.PHYS_ENV)
    c2, ts2, _o2 = _card_with_layers()
    df2 = DF.DenseFree(SpillOps(c2))                               # the fake ops of the older tests: no free_bytes
    with caplog.at_level(logging.INFO):
        df2.release(ts2, episode=-1, spill=FakeSpill())
    assert "PHYS" not in caplog.text


# ------------------------------------------------------------------------------------------------------------------------- (389) the whole allocation
def _whole_card(n=3, mb=80):
    """``n`` weights of ``mb`` MiB, each ALONE in its allocation and covering it wholly (a GDN layer's in_proj_qkvz in its own torch segment)."""
    from test_formhp_pf2bdensefree_1110 import FakeCard, FakeTensor

    c = FakeCard()
    ts = {}
    for i in range(n):
        base = 0x40000000 + i * 0x10000000
        c.alloc(base, mb * MiB)
        ts[f"model.layers.{i}.linear_attn/in_proj_qkvz.weight"] = FakeTensor(c, base, 0, mb * MiB, f"qkvz{i}")
    return c, ts


def test_389_metal_a_weight_that_fills_its_allocation_really_leaves_the_card(caplog):
    """DANGER DIRECTION, device Z1E25 30.11.: "PHYS episode=1 unmapped=2600MiB driver_free=+800MiB (31 %) ... none 35 (1800 MiB) ...
    none: model.layers.46.linear_attn/in_proj_qkvz.weight (80->+0)". The plan of what stays was EMPTY for such an allocation, and the saver reads
    an empty plan as its stock mapping: nothing went, the release counted 80 MiB given. One granule stays as the plan; the rest goes."""
    import logging

    c, ts = _whole_card()
    df = DF.DenseFree(PhysOps(c))
    before = c.mapped_bytes()
    with caplog.at_level(logging.INFO):
        rep = df.release(ts, episode=1)
    assert before - c.mapped_bytes() == 3 * 78 * MiB, "the pages must really go: all but one 2-MiB granule of each allocation"
    assert rep.released_mib == 3 * 78.0 and df.owed_mib == 3 * 78.0, "what is counted is what went"
    assert "PHYS episode=1 unmapped=234MiB driver_free=+234MiB (100 %)" in caplog.text and "full 3" in caplog.text
    assert "WHOLE-SEGMENT episode=1: 3 of 3 allocation(s)" in caplog.text
    for base in c.size:
        assert c.mapped[base] == [(0, 2 * MiB)], "exactly one granule stays mapped as the plan"
    df.reload(1)
    assert c.mapped_bytes() == before and df.resident and all(getattr(t, "refilled", False) for t in ts.values())
    caplog.clear()
    with caplog.at_level(logging.INFO):
        df.release(ts, episode=2)
    assert "WHOLE-SEGMENT" not in caplog.text and df.whole_segs == 6, "named once per boot, counted every time"
    df.reload(2)


def test_389_the_mutant_of_before_gives_nothing_and_the_instrument_says_so(monkeypatch, caplog):
    """The switch off = the empty plan of before: the fake saver follows the REAL contract (everything stays mapped), the release still counts
    the bytes -- and PHYS names it (this is the line the device printed)."""
    import logging

    monkeypatch.setenv(DF.WHOLE_KEEP_ENV, "0")
    c, ts = _whole_card()
    df = DF.DenseFree(PhysOps(c))
    before = c.mapped_bytes()
    with caplog.at_level(logging.INFO):
        rep = df.release(ts, episode=1)
    assert c.mapped_bytes() == before and rep.released_mib == 240.0, "nothing went, 240 MiB counted: the defect"
    assert "PHYS episode=1 unmapped=240MiB driver_free=+0MiB (0 %)" in caplog.text and "none 3 (240 MiB)" in caplog.text
    df.reload(1)


def test_389_an_allocation_of_one_granule_is_left_by_name():
    c, ts = _whole_card(n=1, mb=2)
    df = DF.DenseFree(PhysOps(c))
    rep = df.release(ts, episode=1)
    assert rep.released_mib == 0.0 and rep.left_mib == 2.0 and "one granule" in rep.why_left and df.resident


def test_389_a_shared_allocation_is_untouched_by_the_change():
    """A tensor beside a neighbour that stays (the plan was never empty): the same ranges as before the change."""
    c, ts, other = _card_with_layers()
    df = DF.DenseFree(PhysOps(c))
    rep = df.release(ts, episode=1)
    assert rep.released_mib == 22.0 and c.is_mapped(other.base, other.off) and getattr(df, "whole_segs", 0) == 0
    df.reload(1)

