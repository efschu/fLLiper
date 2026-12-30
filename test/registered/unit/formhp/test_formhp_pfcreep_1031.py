# SPDX-License-Identifier: Apache-2.0
"""formhp-pfcreep-1031: the kept prefill pass pool crept at a fixed chunk width on the AWQ boot.

Boot ``boot_weg2_dkrnfawqbbar1sw310311339_a1152642b4_1031_133928.D.log`` TP0, one 53726-token prompt in 2624-row chunks, lend from
PFPOOL PASS id=36 (WIDEN, fresh pool 2104 MiB) on:

    id=38 rows=2624 grow_mib=102   (#969 EXTENT 38016..40640)    2624 x 40640 B = 101.70 MiB -> 102 MiB segment
    id=39 rows=2624 grow_mib=110   (40640..43264)                2624 x 43264 B = 108.27 MiB -> 110
    id=40 rows=2624 grow_mib=116   (43264..45888)                2624 x 45888 B = 114.83 MiB -> 116
    id=41 rows=2624 grow_mib=122   (45888..48512)                2624 x 48512 B = 121.40 MiB -> 122
    id=42 rows=2624 grow_mib=128   (48512..51136)                2624 x 51136 B = 127.97 MiB -> 128

with PDFLIP-VRAM-PEAK start_allocated_mib=33490 and peak_allocated_mib=34526 flat over all of them: no leak. The growth is exactly
the QSA indexer's fp32 prefill logits [rows, prefix/4] (``qsa/mqa.py tilelang_qsa_mqa_prefill``, row-chunked at a 128 MiB budget)
rounded to torch's 2 MiB large-segment granule: each chunk's logits are rows x rows bytes larger than the last, torch never merges
blocks across segments and never returns a segment of a live private pool (CUDACachingAllocator.release_cached_blocks: only pools
with use_count 0), so every chunk cut a new segment and stranded the last one in the kept pool until the lend's give-back.

The repro below runs that allocation sequence through a CPU model of the caching allocator's large-block rules (best fit, split
when the rest > 1 MiB, merge only inside a segment, < 10 MiB -> 20 MiB segment, else rounded to 2 MiB, nothing released) with the
production row-chunk rule (``qsa_indexer._qsa_prefill_row_chunk_size``) and the production size rule (``formhp_pfpool.class_bytes``):
Notaus FLLIPER_FORMHP_PFPOOL_SIZE_CLASS=0 (= the old exact allocation) reproduces the boot's grow_mib 102/110/116/122/128; the size
class leaves the pool flat.

CPU only, one file, plain pytest, never -n.
"""

from __future__ import annotations

import logging
import os
import threading
from bisect import bisect_left, insort

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_pfpool as pp  # noqa: E402
from flliper.srt.layers.attention.qsa import mqa  # noqa: E402
from flliper.srt.layers.attention.qsa import qsa_indexer as qi  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

MIB = 1 << 20
K_SMALL = 1 * MIB          # kSmallSize
K_MIN_LARGE = 10 * MIB     # kMinLargeAlloc
K_LARGE_BUF = 20 * MIB     # kLargeBuffer (large_segment_size)
K_ROUND_LARGE = 2 * MIB    # kRoundLarge


class KeptPoolModel:
    """torch CUDACachingAllocator, large blocks of ONE private pool on ONE stream, default config (no max_split_size, no
    expandable segments -- torch disables those for user pools): best fit over the free blocks, split when the remainder exceeds
    kSmallSize, merge with free neighbours inside the segment only, a new segment of get_allocation_size() when nothing fits, and
    no segment ever released (the pool is alive)."""

    def __init__(self):
        self.free = []        # sorted (size, addr)
        self.blocks = {}      # addr -> [size, seg, is_free]
        self.seg_bytes = 0
        self._next = 0

    @staticmethod
    def _round(n):
        return max(512, -(-int(n) // 512) * 512)

    @staticmethod
    def _seg_size(n):
        if n < K_MIN_LARGE:
            return K_LARGE_BUF
        return -(-n // K_ROUND_LARGE) * K_ROUND_LARGE

    def malloc(self, nbytes):
        n = self._round(nbytes)
        assert n > K_SMALL, "the model covers the large pool only"
        i = bisect_left(self.free, (n, -1))
        if i < len(self.free):
            size, addr = self.free.pop(i)
        else:
            size = self._seg_size(n)
            addr = self._next
            self._next += size + (1 << 40)  # segments are never adjacent
            self.seg_bytes += size
            self.blocks[addr] = [size, addr, True]
        blk = self.blocks[addr]
        if size - n > K_SMALL:
            self.blocks[addr + n] = [size - n, blk[1], True]
            insort(self.free, (size - n, addr + n))
            blk[0] = n
        blk[2] = False
        return addr

    def release(self, addr):
        size, seg, _ = self.blocks[addr]
        self.blocks[addr][2] = True
        nxt = addr + size
        if nxt in self.blocks and self.blocks[nxt][1] == seg and self.blocks[nxt][2]:
            self.free.remove((self.blocks[nxt][0], nxt))
            size += self.blocks.pop(nxt)[0]
        prev = [a for a, b in self.blocks.items() if b[1] == seg and a + b[0] == addr and b[2]]
        if prev:
            p = prev[0]
            self.free.remove((self.blocks[p][0], p))
            size += self.blocks[p][0]
            del self.blocks[addr]
            addr = p
        self.blocks[addr] = [size, seg, True]
        insort(self.free, (size, addr))


HIDDEN = 2048
INDEX_HEADS = 32           # block_q = 128 // heads = 4 (2624 / 2590-row passes are multiples of it)
COMPRESS = 4               # QSA compressed addressing: keys = context // 4 (2624 x keys x 4 B = 2624 x context B, the boot)
LAYERS = 48                # full attention every 4th layer (layers 3, 7, ..., 47)
MOE_TRANSIENT_PER_ROW = 20480   # a model figure: one MoE layer's routed intermediates, freed before the next layer


def logits_alloc_bytes(rows, keys):
    """The production allocation of the indexer's prefill logits: row chunks by ``_qsa_prefill_row_chunk_size`` (128 MiB budget),
    padded to block_q, each [padded, keys] fp32 through ``formhp_pfpool.class_bytes`` (what ``mqa._logits_buffer`` allocates)."""
    block_q = max(1, 128 // INDEX_HEADS)
    rc = qi._qsa_prefill_row_chunk_size(rows, keys, INDEX_HEADS)
    out = []
    for s in range(0, rows, rc):
        r = min(rc, rows - s)
        out.append(pp.class_bytes((r + (-r) % block_q) * keys * 4))
    return out


def run_pass(pool, rows, context):
    """One prefill chunk of ``rows`` rows that ends at ``context`` tokens; returns the pool's growth in MiB."""
    before = pool.seg_bytes
    live = [pool.malloc(rows * HIDDEN * 2), pool.malloc(rows * HIDDEN * 4)]
    keys = context // COMPRESS
    for layer in range(LAYERS):
        if layer % 4 == 3:
            for nb in logits_alloc_bytes(rows, keys):
                pool.release(pool.malloc(nb))
        pool.release(pool.malloc(rows * MOE_TRANSIENT_PER_ROW))
    for a in live:
        pool.release(a)
    return (pool.seg_bytes - before) / MIB


#: the AWQ boot's lend (PFPOOL PASS id=36..43): (rows, context at the chunk end) from its #969 EXTENT lines
AWQ_LEND = [(2624, 35392), (2624, 38016), (2624, 40640), (2624, 43264), (2624, 45888), (2624, 48512), (2624, 51136),
            (2590, 53726)]


def _lend(seq):
    pool = KeptPoolModel()
    return [run_pass(pool, r, c) for r, c in seq]


@pytest.fixture
def routed(monkeypatch):
    """The kept pool routes the caller (a pool pass in flight on its stream)."""
    monkeypatch.setattr(pp, "routes_here", lambda: True)
    monkeypatch.delenv("FLLIPER_FORMHP_PFPOOL_SIZE_CLASS", raising=False)
    pp.STATS.pop("classed", None)
    pp.STATS.pop("classed_pad_mib", None)
    yield


def test_old_exact_logits_reproduce_the_boot_staircase(routed, monkeypatch):
    """Notaus = the pre-fix allocation: grow_mib 102 / 110 / 116 / 122 / 128 at PASS id=38..42 exactly, 0 at id=43 (the logits are
    row-chunked at the 128 MiB budget from there on: the creep ends at the budget). id=37 grew 2 MiB on the boot: its fresh pool
    held another free block >= 95.1 MiB that this model does not carry -- the model cuts a 96 MiB segment there."""
    monkeypatch.setenv("FLLIPER_FORMHP_PFPOOL_SIZE_CLASS", "0")
    g = _lend(AWQ_LEND)
    assert g[2:7] == [102.0, 110.0, 116.0, 122.0, 128.0]
    assert g[7] == 0.0
    assert sum(g[1:]) > 500  # stranded in the kept pool until the give-back


def test_size_class_keeps_the_kept_pool_flat(routed):
    g = _lend(AWQ_LEND)
    assert g[1:] == [0.0] * 7
    assert pp.STATS["classed"] > 0


def test_narrow_chunks_long_prompt_bound(routed, monkeypatch):
    """A 128k prompt in 1024-row chunks: the old staircase strands GiBs (a new 2 MiB class every other chunk up to the budget);
    with size classes at most the 16 / 32 / 64 MiB blocks stay behind."""
    seq = [(1024, c) for c in range(16384, 131072 + 1, 1024)]
    monkeypatch.setenv("FLLIPER_FORMHP_PFPOOL_SIZE_CLASS", "0")
    old = sum(_lend(seq)[1:])
    monkeypatch.delenv("FLLIPER_FORMHP_PFPOOL_SIZE_CLASS")
    new = sum(_lend(seq)[1:])
    assert old > 2048, old
    assert new <= 32 + 64 + 128, new


def test_wide_chunks_hide_the_logits_either_way(routed, monkeypatch):
    """The NVFP4 boot (``..._dkrnfnvfp4bbar1sw310311421_..._142155.D.log``) ran 10752-row chunks: its logits sit at the 128 MiB
    budget from the second chunk on and fit the wider per-row blocks -- no creep there, with or without the class (the width, not
    the expert format, decides; NVFP4's pool sequence is unchanged)."""
    seq = [(10752, 10752 * k) for k in range(1, 6)]
    monkeypatch.setenv("FLLIPER_FORMHP_PFPOOL_SIZE_CLASS", "0")
    old = _lend(seq)
    monkeypatch.delenv("FLLIPER_FORMHP_PFPOOL_SIZE_CLASS")
    new = _lend(seq)
    assert old[1:] == [0.0] * 4 and new[1:] == [0.0] * 4
    assert old[0] == new[0]


# -- the production helpers ------------------------------------------------------------------------------------------------


def test_class_bytes_rules(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PFPOOL_SIZE_CLASS", raising=False)
    monkeypatch.setattr(pp, "routes_here", lambda: False)
    assert pp.class_bytes(101 * MIB) == 101 * MIB          # not inside a pool pass: exact
    monkeypatch.setattr(pp, "routes_here", lambda: True)
    assert pp.class_bytes(9 * MIB) == 9 * MIB              # below kMinLargeAlloc: shares 20 MiB segments anyway
    assert pp.class_bytes(int(101.7 * MIB)) == 128 * MIB
    assert pp.class_bytes(128 * MIB) == 128 * MIB
    assert pp.class_bytes(10 * MIB) == 16 * MIB
    monkeypatch.setenv("FLLIPER_FORMHP_PFPOOL_SIZE_CLASS", "0")
    assert pp.class_bytes(int(101.7 * MIB)) == int(101.7 * MIB)


@pytest.mark.parametrize("fill", [None, 0.0, -float("inf")])
def test_context_buffer_same_values_and_strides(monkeypatch, fill):
    monkeypatch.delenv("FLLIPER_FORMHP_PFPOOL_SIZE_CLASS", raising=False)
    monkeypatch.setattr(pp, "routes_here", lambda: True)
    rows, cols = 2624, 1100            # 11.0 MiB fp32 -> a 16 MiB block
    t = pp.context_buffer((rows, cols), torch.float32, "cpu", fill)
    assert tuple(t.shape) == (rows, cols) and t.is_contiguous() and t.stride() == (cols, 1)
    assert t.untyped_storage().nbytes() == 16 * MIB
    if fill is not None:
        ref = torch.zeros((rows, cols)) if fill == 0.0 else torch.full((rows, cols), fill)
        assert torch.equal(t, ref)
    monkeypatch.setattr(pp, "routes_here", lambda: False)
    t2 = pp.context_buffer((rows, cols), torch.float32, "cpu", fill)
    assert t2.untyped_storage().nbytes() == rows * cols * 4


def test_mqa_logits_buffer_goes_through_the_class(monkeypatch):
    """``tilelang_qsa_mqa_prefill`` / ``_decode`` allocate their logits with ``mqa._logits_buffer``."""
    import inspect

    src = inspect.getsource(mqa.tilelang_qsa_mqa_prefill) + inspect.getsource(mqa.tilelang_qsa_mqa_decode)
    assert src.count("_logits_buffer(") == 2 and "torch.zeros((padded_rows, keys)" not in src
    monkeypatch.delenv("FLLIPER_FORMHP_PFPOOL_SIZE_CLASS", raising=False)
    monkeypatch.setattr(pp, "routes_here", lambda: True)
    lg = mqa._logits_buffer(2624, 10160, "cpu", 0.0)
    assert lg.untyped_storage().nbytes() == 128 * MIB and float(lg.abs().sum()) == 0.0
    monkeypatch.setattr(pp, "routes_here", lambda: False)
    lg = mqa._logits_buffer(2624, 10160, "cpu", -float("inf"))
    assert lg.untyped_storage().nbytes() == 2624 * 10160 * 4 and bool(torch.isinf(lg).all())


def test_routes_here_stream_and_thread(monkeypatch):
    monkeypatch.setattr(pp, "_capturing", lambda: False)
    saved = dict(pp._PASS)
    try:
        pp._PASS.update(active=False, pools=[], stream=0, thread=0)
        assert not pp.routes_here()
        pp._PASS.update(active=True, pools=[object()], stream=1234, thread=0)
        monkeypatch.setattr(pp, "_stream_handle", lambda _t: 1234)
        assert pp.routes_here()
        monkeypatch.setattr(pp, "_stream_handle", lambda _t: 99)   # another stream: the general pool
        assert not pp.routes_here()
        pp._PASS.update(stream=0, thread=threading.get_ident())    # per-thread route: this thread
        assert pp.routes_here()
        res = []
        th = threading.Thread(target=lambda: res.append(pp.routes_here()))
        th.start()
        th.join()
        assert res == [False]
    finally:
        pp._PASS.clear()
        pp._PASS.update(saved)


def test_creep_named_on_the_pass_line(monkeypatch, caplog):
    saved_lend, saved_last = dict(pp._LEND), dict(pp._LASTPASS)
    try:
        pp._LEND["rows_max"] = 2624
        assert pp.creep_bytes(2624, 2106 * MIB, 2208 * MIB) == 102 * MIB      # id=38: same width, the pool grew
        assert pp.creep_bytes(2624, 0, 2104 * MIB) == 0                         # a fresh pool
        assert pp.creep_bytes(2800, 2104 * MIB, 2300 * MIB) == 0               # a wider pass
        pp._LASTPASS.update(id=38, res_start=36786 * MIB, pool_start=2106 * MIB, pool_after=2208 * MIB, rows=2624, emptied=1,
                            cache_start=1269 * MIB, creep=102 * MIB)
        with caplog.at_level(logging.INFO, logger=pp.logger.name):
            pp.note_outside(37062 * MIB, 256 * MIB)
        line = [r.getMessage() for r in caplog.records if "FORMHP-PFPOOL PASS" in r.getMessage()][-1]
        assert "id=38 rows=2624" in line and "grow_mib=102" in line and "creep_mib=102" in line
    finally:
        pp._LEND.clear()
        pp._LEND.update(saved_lend)
        pp._LASTPASS.clear()
        pp._LASTPASS.update(saved_last)
        pp._OUTSIDE.clear()
