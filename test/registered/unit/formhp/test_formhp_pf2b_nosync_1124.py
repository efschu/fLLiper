# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-nosync-1124 (101): a PF2b pass's thread does not wait for the card where nothing needs the card's answer.

Z1C16 / Z1C19 profiles (py-spy + nvidia-smi): the 5090 at 8-58 % utilisation inside an episode, its scheduler thread the pace; "3 pieces a forward"
brought nothing ("host_ms sum=5371 max=1653": the thread stood in every hand-over). The thread and the card took turns at synchronising calls: a card
read per layer and block for the block's token slots, pageable copies, the tier map's range read, repeat_interleave's size read. CPU only: the
values must be those of before; the calls that read the card are counted."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from flliper.srt import formhp_pf2b_exec as EX
from flliper.srt import formhp_pf2b_meta as M
from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap, NO_ROW, NO_SLOT


def test_the_tier_map_classifies_without_a_range_read_and_masks_the_same():
    L, E = 2, 6
    tier = torch.tensor([[0, 0, 1, 1, 2, 2], [1, 0, 2, 0, 1, 2]], dtype=torch.uint8)
    slot = torch.arange(L * E, dtype=torch.int16).reshape(L, E)
    row = torch.full((L, E), NO_ROW, dtype=torch.int32)
    tm = ExpertTierMap(tier, slot, row, device="cpu")
    for ids in (torch.tensor([[0, 3, 5], [2, 2, 4]]), torch.tensor([[0, -1, 5], [-1, -1, 4]]), torch.tensor([1, -1, 3])):
        a = tm.classify(1, ids)
        b = tm.classify(1, ids, noread=True)
        assert torch.equal(a.tier_of_ids, b.tier_of_ids) and torch.equal(a.local_slot, b.local_slot) and torch.equal(a.cpu_row, b.cpu_row)
        assert a.masks.keys() == b.masks.keys() and all(torch.equal(a.masks[k], b.masks[k]) for k in a.masks)
    reads = []
    real = torch.aminmax
    try:
        torch.aminmax = lambda *x, **k: reads.append(1) or real(*x, **k)
        tm.classify(0, torch.tensor([[0, -1, 5]]), noread=True)
        assert reads == []                                             # no read to the host
        tm.classify(0, torch.tensor([[0, -1, 5]]))
        assert reads == [1]                                            # the checked call of before
    finally:
        torch.aminmax = real
    from flliper.srt import formhp_pf2b_lbpool as LP
    from flliper.srt import formhp_pf2b_lbswap as LS

    assert LS._noread() == {"noread": True} and LP._noread() == {"noread": True}
    import os

    os.environ["FLLIPER_FORMHP_PF2B_NOSYNC"] = "0"                      # the runtime switch turns (101) off as a whole, per call
    try:
        assert LS._noread() == {} and LP._noread() == {}
    finally:
        del os.environ["FLLIPER_FORMHP_PF2B_NOSYNC"]


def test_the_blocks_spec_and_ids_are_built_once_per_block_and_pass(monkeypatch):
    monkeypatch.delenv(EX.NOSYNC_ENV, raising=False)
    card_reads, fills = [], []

    class Locs:
        def __init__(self, v):
            self.v = v

        def tolist(self):
            card_reads.append(1)                                       # on the rig: a device read (a wait for the stream)
            return self.v

    pools = SimpleNamespace(locs=lambda slot, p, n: Locs(list(range(100 + p, 100 + p + n))))
    seg = SimpleNamespace(req=0, prefix=4, pos0=4, length=3, start=0)
    blk = SimpleNamespace(seq=5, rows=3, segs=(seg,))
    meta = SimpleNamespace(fill=lambda spec, input_ids=None: fills.append((spec, input_ids)))
    run = SimpleNamespace(_meta=meta, lb_sender=None, episode=1, _finite_done={(0, 1), (1, 2)})
    fb = SimpleNamespace(input_ids=torch.arange(50, 60), out_cache_loc=torch.zeros(1, dtype=torch.int64))
    pr = SimpleNamespace(run=run, order=SimpleNamespace(width=4, max_reqs=1), slot_of={0: 9}, pools=pools, _rows_of=lambda b: torch.tensor([2, 3, 4]),
                         _blk_cache={})
    monkeypatch.setattr(M, "run_stage", lambda mr, meta, l0, l1, x, **k: torch.zeros(3, 2))
    monkeypatch.setattr(EX, "_aux_sink", lambda *a: __import__("contextlib").nullcontext())
    monkeypatch.setattr(M, "finite_probe_on", lambda: False)
    for l in range(3):                                                 # three layers of the same block
        EX._real_stage(None, fb, blk, l, l + 1, None if l == 0 else torch.zeros(3, 2), l == 0, pr)
    assert card_reads == [1] and len(fills) == 3                       # ONE card read for the block, the metadata filled per call
    assert fills[0][0] is fills[2][0] and fills[0][1] is fills[2][1]
    assert fills[0][0].locs == (104, 105, 106) and fills[0][1].tolist() == [52, 53, 54]
    monkeypatch.setenv(EX.NOSYNC_ENV, "0")                             # the switch: as before, a read per call
    card_reads.clear()
    for l in range(2):
        EX._real_stage(None, fb, blk, l, l + 1, None, l == 0, pr)
    assert card_reads == [1, 1]


def test_the_metadata_fill_and_the_small_index_copies_carry_the_values_of_before(monkeypatch):
    monkeypatch.delenv(EX.NOSYNC_ENV, raising=False)
    meta = M.StageMeta(8, 2)
    spec = M.StageBatchSpec(5, (3, 1), (10, 0), (2, 3), (0, 2), (10, 11, 0, 1, 2), (70, 71, 20, 21, 22))
    meta.fill(spec, input_ids=torch.tensor([5, 6, 7, 8, 9]))
    assert meta.positions[:5].tolist() == [10, 11, 0, 1, 2] and meta.out_cache_loc[:5].tolist() == [70, 71, 20, 21, 22]
    assert meta.req_pool_indices[:2].tolist() == [3, 1] and meta.extend_seq_lens[:2].tolist() == [2, 3] and meta.input_ids[:5].tolist() == [5, 6, 7, 8, 9]
    locs = torch.arange(100, 164)
    a = EX.ck_locs(locs, list(range(0, 64)), 8)
    monkeypatch.setenv(EX.NOSYNC_ENV, "0")
    assert torch.equal(a, EX.ck_locs(locs, list(range(0, 64)), 8)) and a.numel() == 8
    assert torch.equal(EX.h2d(torch.tensor([1, 2, 3]), "cpu"), torch.tensor([1, 2, 3]))


def test_repeat_interleave_gets_its_size_from_the_hosts_own_lengths():
    # the premise of the change in qwen_sparse_attn_backend: output_size = the sum of the same lengths gives the same mapping
    rep = torch.tensor([2, 0, 3], dtype=torch.long)
    a = torch.repeat_interleave(torch.arange(3, dtype=torch.int32), rep)
    b = torch.repeat_interleave(torch.arange(3, dtype=torch.int32), rep, output_size=int(sum([2, 0, 3])))
    assert torch.equal(a, b)
    import flliper.srt.layers.attention.qwen_sparse_attn_backend as Q

    src = open(Q.__file__).read()
    assert '{"output_size": int(sum(int(v) for v in _ext_cpu))}' in src and "len(_ext_cpu) == int(batch_size)" in src


def test_the_census_is_off_by_default_and_never_in_the_way(monkeypatch):
    monkeypatch.delenv(EX.SYNC_DEBUG_ENV, raising=False)
    with EX.sync_census("host pass", 3):
        x = 1
    assert x == 1
    monkeypatch.setenv(EX.SYNC_DEBUG_ENV, "1")                          # no card here: still a plain scope
    with EX.sync_census("host pass", 3):
        x = 2
    assert x == 2


def test_107_the_parts_and_the_side_are_switchable_at_run_time(monkeypatch):
    from flliper.srt import formhp_blocking_sync as BS

    for k in ("FLLIPER_FORMHP_PF2B_NOSYNC", "FLLIPER_FORMHP_PF2B_NOSYNC_PARTS", "FLLIPER_FORMHP_PF2B_NOSYNC_SIDE"):
        monkeypatch.delenv(k, raising=False)
    assert all(BS.pf2b_nosync(p) for p in ("cache", "h2d", "arg", "fill", "noread", "osize"))
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_NOSYNC_PARTS", "h2d, arg")
    assert BS.pf2b_nosync("h2d") and BS.pf2b_nosync("arg") and not BS.pf2b_nosync("fill") and not BS.pf2b_nosync("noread")
    assert EX.nosync_on("h2d") and not EX.nosync_on("cache") and EX.nosync_on()
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_NOSYNC_PARTS", "all")
    monkeypatch.setattr(BS, "formb_peer_role", lambda: False)                 # the 5090's scheduler
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_NOSYNC_SIDE", "stage")
    assert not BS.pf2b_nosync("fill")
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_NOSYNC_SIDE", "host")
    assert BS.pf2b_nosync("fill")
    monkeypatch.setattr(BS, "formb_peer_role", lambda: True)                  # a partner card's worker
    assert not BS.pf2b_nosync("fill")
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_NOSYNC_SIDE", "stage")
    assert BS.pf2b_nosync("fill")
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_NOSYNC", "0")
    assert not BS.pf2b_nosync("fill") and not EX.nosync_on()


def test_108_a_take_makes_the_chain_wait_for_the_consuming_stream(monkeypatch):
    """formhp-pf2b-takeorder-1124 (108). Z1C26 / Z1C23: with the host's waits gone, the K/V a stage card sent home was applied from a
    buffer the NEXT block's land had already written into (the allocator hands a dropped buffer's block to the next take; the chain's stream did not
    know the consuming stream's reader) -- non-finite values at the stage card's first QSA layer, the server halted by name."""
    from flliper.srt import formhp_pf2b_link as LK

    order = []

    class Chain:
        cuda = True
        device = "cuda:0"

        def depends_on(self, stream):
            order.append(("depends_on", stream))

        def link(self, flag, want, **kw):
            order.append(("link", kw.get("label")))
            return object()

    class Out:
        is_cuda = True
        device = "cuda:0"

    L = SimpleNamespace(slot_of=lambda s: s % 2, use_of=lambda s: s // 2 + 1, hc_row_bytes=4, framed=False, arrive_flag=lambda k: k, consumed_flag=lambda k: 8 + k)
    rcv = SimpleNamespace(L=L, chain=Chain(), inbox=None, credit=None)
    monkeypatch.setattr(LK.DO.Word, "of", staticmethod(lambda t, o: ("word", o)))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev=None: ("stream-of", dev))
    assert LK.FlagHandoffReceiver.take(rcv, 3, 2, Out()) is not None
    assert order == [("depends_on", ("stream-of", "cuda:0")), ("link", "hand k1 u2")]      # the wait is queued BEFORE the land
    # a host / CPU chain: nothing to order (the CPU build lands on the calling thread)
    order.clear()
    rcv.chain.cuda = False
    LK.FlagHandoffReceiver.take(rcv, 4, 2, Out())
    assert order == [("link", "hand k0 u3")]
    src = open(LK.__file__).read()
    assert src.index("self.chain.depends_on(torch.cuda.current_stream(out_hc.device))") < src.index("ln = self.chain.link(DO.Word.of(self.inbox, L.arrive_flag(k))")


# -- formhp-pf2b-nosync2-1124 (113): the waits Z1C29's census named inside the 5090's layer sweep ------------------------------------------------------
def test_113_a_stage_forward_registers_its_host_lengths_for_the_gdn_chunk_tables(monkeypatch):
    """Z1C29: 552 of a pass's 709 waits were FLA's chunk tables (23 GDN layers x 8 blocks x 3)."""
    from types import SimpleNamespace

    import torch

    from flliper.srt import formhp_pf2b_meta as M
    from flliper.srt.layers.attention.fla import index as FI

    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_NOSYNC", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_NOSYNC_PARTS", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_NOSYNC_SIDE", raising=False)
    qsl = torch.tensor([0, 130, 2048], dtype=torch.int32)
    lin = SimpleNamespace(forward_metadata=SimpleNamespace(query_start_loc=qsl))
    backend = SimpleNamespace(linear_attn_backend=lin, forward_metadata=None)
    fb = SimpleNamespace(extend_seq_lens_cpu=[130, 1918])
    assert M.note_host_lens(backend, fb) is True
    assert FI._host_seq_lens(qsl) == (130, 1918)
    # the tables from the host lengths are the stock tables
    stock_i = FI._prepare_chunk_indices.__wrapped__(torch.tensor([0, 130, 2048]), 64) if hasattr(FI._prepare_chunk_indices, "__wrapped__") else None
    got_i = FI.prepare_chunk_indices(qsl, 64)
    got_o = FI.prepare_chunk_offsets(qsl, 64)
    assert got_i.shape == (3 + 30, 2) and got_i[:4].tolist() == [[0, 0], [0, 1], [0, 2], [1, 0]] and got_o.tolist() == [0, 3, 33]
    if stock_i is not None:
        assert torch.equal(got_i.long(), stock_i.long())
    # lengths that cannot be this tensor's are refused; the part's switch and a backend without a linear part leave the stock path
    assert M.note_host_lens(backend, SimpleNamespace(extend_seq_lens_cpu=[1, 2, 3])) is False
    qsl2 = torch.tensor([0, 64], dtype=torch.int32)
    lin.forward_metadata = SimpleNamespace(query_start_loc=qsl2)
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_NOSYNC_PARTS", "cache,h2d")
    assert M.note_host_lens(backend, SimpleNamespace(extend_seq_lens_cpu=[64])) is False and FI._host_seq_lens(qsl2) is None
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_NOSYNC_PARTS", "fla")
    assert M.note_host_lens(backend, SimpleNamespace(extend_seq_lens_cpu=[64])) is True
    assert M.note_host_lens(SimpleNamespace(), SimpleNamespace(extend_seq_lens_cpu=[64])) is False
    assert M.note_host_lens(backend, SimpleNamespace()) is False


def test_113_the_qsa_layers_take_the_request_slots_from_the_host(monkeypatch):
    from types import SimpleNamespace

    import torch

    from flliper.srt import formhp_pf2b_meta as M
    from flliper.srt.layers.attention import qwen_sparse_attn_backend as Q

    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_NOSYNC", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_NOSYNC_PARTS", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_NOSYNC_SIDE", raising=False)

    class _Dev:                                             # a device tensor's stand-in: a read is counted
        def __init__(self, vals):
            self.vals, self.reads, self.shape = list(vals), 0, (len(vals),)

        def tolist(self):
            self.reads += 1
            return list(self.vals)

    sp = SimpleNamespace(req_slots=(7, 3))
    fb = M._host_mirror(SimpleNamespace(req_pool_indices=_Dev([7, 3])), sp)
    assert getattr(fb, M.REQ_SLOTS_HOST) == [7, 3]
    assert Q._req_slots_host(fb) == [7, 3] and fb.req_pool_indices.reads == 0
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_NOSYNC_PARTS", "cache,h2d,arg,fill,noread,osize")      # the parts of (101): the read of before
    assert Q._req_slots_host(fb) == [7, 3] and fb.req_pool_indices.reads == 1
    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_NOSYNC_PARTS", raising=False)
    plain = SimpleNamespace(req_pool_indices=_Dev([5]))                                         # any other batch: the read
    assert Q._req_slots_host(plain) == [5] and plain.req_pool_indices.reads == 1
    stale = SimpleNamespace(req_pool_indices=_Dev([5, 6]), pf2b_req_slots_host=[5])              # a mirror of another size is not trusted
    assert Q._req_slots_host(stale) == [5, 6] and stale.req_pool_indices.reads == 1
