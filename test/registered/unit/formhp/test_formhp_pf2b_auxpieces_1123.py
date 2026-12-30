# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-auxpieces-1123 (86) -- a stage pass of several pieces hands its DFLASH features PIECE BY PIECE; a wide forward never reaches today's path.

Z1C02 (79a383a9e9): the first stage pass wider than the scheduler's chunk (45 813 rows, pieces [8, 8, 7]) ran out of memory at its END
("tried 1120 MiB with 143 MiB free" = the logits processor's cat of 5 capture layers x 45 813 rows x 2560 bf16; before it the same bytes twice more) and
its abort handed the same 45 813-row batch to today's path ("Fatal Python error: Aborted"). And the draft's window pool takes one scheduler chunk a round
("32897 draft slots = 1 + chunk 16384 + 8 x (2048 + 8)").

(1) AuxPieces: put per (capture layer, block), taken per piece = the rows ``torch.cat(aux, dim=-1)`` gives at the piece's home rows; parked in system RAM
    or kept; a piece is released when taken;
(2) the parking buffer is the episode's: reused, grown; not to be had = named, the captures stay where they are;
(3) the draft worker writes pieces as it writes forwards: the same rows / slots / positions as ONE call, one mapper round a piece, the tails once;
(4) the logits processor gets the requests' last rows alone: the same pruned rows as from [T, H] (the real pruning code);
(5) the pass's end with the piece list: nothing of the pass's width; a missing capture is a named abort;
(6) a forward wider than today's path takes that is no stage pass: its requests aborted, an output of its own, today's path does not run;
(7) several pieces a pass only with the hand-over; the width limit when the captures are not parked.
"""
from __future__ import annotations

import os
import sys
import types
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_pf2b_auxpieces as AP  # noqa: E402
from flliper.srt import formhp_pf2b_exec as EX  # noqa: E402
from flliper.srt import formhp_pf2b_hostroom as HR  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=4, suite="base-a-test-cpu")

H, LAYERS = 6, (3, 17, 40)
MIB = 1 << 20


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for k in (AP.ON_ENV, AP.PARK_ENV, HR.PIECE_ENV, HR.PIECES_ENV, HR.WIDE_ENV, HR.WHOLE_ENV):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setitem(EX._EX, "wide_rows", 0)
    monkeypatch.setitem(EX._EX, "aux_row", None)
    HR.reset_for_tests()
    yield
    HR.reset_for_tests()


def _pass(blocks, pad=2):
    """``blocks`` = [(seq, home rows)]; -> (per-layer [T, H] reference, per (layer, seq) capture with ``pad`` scratch rows behind the real ones)."""
    T = sum(len(h) for _s, h in blocks)
    g = torch.Generator().manual_seed(7)
    ref = {l: torch.randn(T, H, generator=g).to(torch.bfloat16) for l in LAYERS}
    caps = {}
    for l in LAYERS:
        for seq, home in blocks:
            real = ref[l][torch.as_tensor(home)]
            caps[(l, seq)] = torch.cat([real, torch.full((pad, H), 99.0, dtype=real.dtype)])
    return T, ref, caps


BLOCKS = [(0, [0, 1, 2, 3]), (1, [4, 5, 6]), (2, [7, 8, 12, 13]), (3, [9, 10, 11]), (4, [14])]      # block 2 / 3: two requests' rows interleave
PIECES = [[0, 1], [2, 3], [4]]


def _desc():
    by = dict(BLOCKS)
    return [[(seq, len(by[seq]), torch.tensor(by[seq])) for seq in p] for p in PIECES]



@pytest.fixture(autouse=True)
def _the_episodes_own_parking_buffer(monkeypatch):
    """(142) the default is ONE kept buffer per process; these tests pin the episode's own (test_142 takes the default itself)."""
    monkeypatch.setenv(AP.PARK_KEEP_ENV, "0")
    AP.reset_for_tests()
    yield
    AP.reset_for_tests()


@pytest.mark.parametrize("parked", [False, True])
def test_1_pieces_equal_the_cat_of_the_layers_at_the_pieces_rows(parked):
    T, ref, caps = _pass(BLOCKS)
    host = AP.AuxPark().ensure(len(LAYERS), T, H, torch.bfloat16, torch.device("cpu")) if parked else None
    ap = AP.AuxPieces(LAYERS, H, torch.bfloat16, torch.device("cpu"), _desc(), host=host)
    assert AP.is_pieces(ap) and len(ap) == 3 and ap.rows == T and not AP.is_pieces(torch.zeros(1))
    order = [(40, 4), (3, 0), (17, 0), (40, 0), (3, 1), (17, 1), (40, 1), (3, 2), (17, 2), (40, 2), (3, 3), (17, 3), (40, 3), (3, 4)]
    for l, seq in order:                                 # any order: the host's layers at the capture, a stage card's at the collect
        ap.put(l, seq, caps[(l, seq)])
    assert ap.missing() == [(17, 4)]
    with pytest.raises(RuntimeError, match="piece 2: no capture"):
        ap.take(2)
    ap.put(17, 4, caps[(17, 4)])
    assert ap.missing() == []
    want = torch.cat([ref[l] for l in LAYERS], dim=-1)   # what the logits processor's FULL capture stores: [T, layers x H]
    seen = []
    for k in range(len(ap)):
        idx, hid = ap.take(k)
        assert hid.shape == (len(idx), len(LAYERS) * H) and hid.dtype == torch.bfloat16
        assert torch.equal(hid, want[idx])               # the padding rows (99) are nowhere
        seen += idx.tolist()
    assert sorted(seen) == list(range(T))                # every row of the forward exactly once
    with pytest.raises(RuntimeError, match="taken already"):
        ap.take(0)
    if parked:
        assert ap.caps == {} and ap.stats["card_peak"] == 0 and ap.stats["parked_bytes"] == T * len(LAYERS) * H * 2
    else:
        assert ap.caps == {} and ap.stats["card_bytes"] == 0 and ap.stats["card_peak"] == T * len(LAYERS) * H * 2
    assert "pieces=3" in ap.line() and f"parked={int(parked)}" in ap.line()
    assert AP.row_bytes(5, 2560) == 25600                # Z1C02: 45 813 rows x 25.6 KB = 1118 MiB, the allocation that failed


def test_1b_a_wrong_capture_or_piece_list_is_named():
    with pytest.raises(ValueError, match="home rows"):
        AP.AuxPieces(LAYERS, H, torch.bfloat16, torch.device("cpu"), [[(0, 3, torch.tensor([0, 1]))]])
    ap = AP.AuxPieces(LAYERS, H, torch.bfloat16, torch.device("cpu"), [[(0, 2, torch.tensor([0, 1]))]])
    with pytest.raises(ValueError, match="expected"):
        ap.put(3, 0, torch.zeros(2, H + 1, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="parking buffer"):
        AP.AuxPieces(LAYERS, H, torch.bfloat16, torch.device("cpu"), [[(0, 2, torch.tensor([0, 1]))]], host=torch.zeros(len(LAYERS), 1, H, dtype=torch.bfloat16))
    ap.put(3, 0, torch.zeros(2, H, dtype=torch.bfloat16))
    ap.release()
    assert ap.caps == {} and ap.host is None


def test_2_the_parking_buffer_is_the_episodes(monkeypatch, caplog):
    park = AP.AuxPark()
    a = park.ensure(3, 100, H, torch.bfloat16, torch.device("cpu"))
    assert a.shape == (3, 100, H) and park.allocs == 1 and not park.pinned
    assert park.ensure(3, 60, H, torch.bfloat16, torch.device("cpu")) is a and park.allocs == 1          # the next pass: the same buffer
    b = park.ensure(3, 200, H, torch.bfloat16, torch.device("cpu"))
    assert b.shape == (3, 200, H) and park.allocs == 2                                                    # a wider pass: grown
    assert park.release() == 3 * 200 * H * 2 and park.buf is None

    def boom(*a_, **k_):
        raise MemoryError("no host memory")

    monkeypatch.setattr(torch, "empty", boom)
    with caplog.at_level("WARNING"):
        assert AP.AuxPark().ensure(3, 10, H, torch.bfloat16, torch.device("cpu")) is None
    assert "stay on the card" in caplog.text
    monkeypatch.undo()
    assert AP.on() and AP.park_on()
    os.environ[AP.PARK_ENV] = "0"
    try:
        assert not AP.park_on()
    finally:
        del os.environ[AP.PARK_ENV]


# -- (3) the draft worker ---------------------------------------------------------------------------------------------------------------------

def _worker(window=True, cap=10 ** 9):
    from flliper.srt.speculative.dflash_worker_v2 import DFlashWorkerV2 as W

    calls, rounds, tails = [], [], []
    mapper = SimpleNamespace(ctx_cap=cap, begin_round=lambda: rounds.append(len(calls)))
    w = SimpleNamespace(_solo_pool_mapper=mapper, _window_pool=window)
    w._append_target_hidden_to_draft_kv_by_loc = lambda *, target_hidden, cache_loc, positions: calls.append((target_hidden, cache_loc, positions))
    w._window_pool_mark_prefill_tails = lambda batch, m: tails.append(len(calls))
    w._solo_pool_keep_mask = types.MethodType(W._solo_pool_keep_mask, w)
    w._prefill_pieces_to_draft_kv = types.MethodType(W._prefill_pieces_to_draft_kv, w)
    return w, calls, rounds, tails


def _filled():
    T, ref, caps = _pass(BLOCKS)
    ap = AP.AuxPieces(LAYERS, H, torch.bfloat16, torch.device("cpu"), _desc())
    for k, v in caps.items():
        ap.put(k[0], k[1], v)
    return T, torch.cat([ref[l] for l in LAYERS], dim=-1), ap


def test_3_the_worker_writes_pieces_as_it_writes_forwards():
    T, want, ap = _filled()
    cache_loc = torch.arange(T) * 3 + 1000               # the forward's draft-KV slots, row by row
    positions = torch.arange(T) + 50
    batch = SimpleNamespace(out_cache_loc=cache_loc, reqs=[], prefix_lens=[50, 0], extend_lens=[9, 6])
    w, calls, rounds, tails = _worker()
    assert w._prefill_pieces_to_draft_kv(batch, ap, positions) == T
    assert len(calls) == 3 and rounds == [0, 1, 2] and tails == [3]      # one mapper round BEFORE each piece's write, the tails once after the last
    by_slot = {}
    for hid, cl, pos in calls:
        for i in range(len(cl)):
            by_slot[int(cl[i])] = (hid[i], int(pos[i]))
    # the same (slot -> features, position) as ONE call over the whole forward would write
    assert sorted(by_slot) == cache_loc.tolist()
    for r in range(T):
        hid, pos = by_slot[int(cache_loc[r])]
        assert torch.equal(hid, want[r]) and pos == int(positions[r])
    assert ap.caps == {}                                                  # every piece released when taken
    # no piece (an aborted wide pass): nothing written, no round, no tail mark
    w2, calls2, rounds2, tails2 = _worker()
    empty = AP.AuxPieces(LAYERS, H, torch.bfloat16, torch.device("cpu"), [])
    assert w2._prefill_pieces_to_draft_kv(batch, empty, positions) == 0 and calls2 == [] and rounds2 == [] and tails2 == []


def test_344_only_the_end_of_each_request_is_parked_and_written_when_the_draft_keeps_a_window(monkeypatch):
    """Z1D96: "AUXPIECES pieces=9 rows=202368 ... parked_mib=4940", then "DFLASH small solo pool: LRU reclaim of 20352 draft slots" -- every
    piece's write threw the one before it out of a pool of 32 897 slots; Z1D97: "parking buffer ... x 212992 rows ... = 5200 MiB pinned=1" on a host with
    0.3-4.0 GiB available."""
    monkeypatch.delenv(AP.TAIL_ENV, raising=False)
    AP.reset_for_tests()
    assert AP.tail_rows() == 0 and AP.tail_keep(_desc(), [9, 6], 3) is not None, "no window pool noted: the switch is off (every row), the rule itself works"
    assert AP.note_window_pool(True, 2) == 2 and AP.tail_rows() == AP.TAIL_ROWS == 16384
    monkeypatch.setenv(AP.TAIL_ENV, "1")
    assert AP.tail_rows() == 2, "never less than the window"
    monkeypatch.setenv(AP.TAIL_ENV, "0")
    assert AP.tail_rows() == 0
    monkeypatch.setenv(AP.TAIL_ENV, "3")
    assert AP.tail_rows() == 3
    assert AP.note_window_pool(False, 2048) == 0 and AP.tail_rows() == 0, "a pool that mirrors every row: nothing is dropped"
    AP.note_window_pool(True, 2)
    # the forward of BLOCKS: request 0 = rows 0-8, request 1 = rows 9-14; the last 3 rows of each: 6-8 and 12-14
    keep = AP.tail_keep(_desc(), [9, 6], 3)
    assert keep == {1, 2, 4}, "block 1 holds row 6, block 2 rows 7 / 8 / 12 / 13, block 4 row 14; block 0 (rows 0-3) and block 3 (rows 9-11) hold no end"
    assert AP.tail_keep(_desc(), [9, 6], 100) == {0, 1, 2, 3, 4} and AP.tail_keep(_desc(), [], 3) is None and AP.tail_keep(_desc(), [9, 6], 0) is None
    assert AP.tail_keep(_desc(), [9, 5], 3) is None, "home rows outside the requests' rows: nothing is dropped"
    T, ref, caps = _pass(BLOCKS)
    ap = AP.AuxPieces(LAYERS, H, torch.bfloat16, torch.device("cpu"), _desc(), keep=keep)
    by = dict(BLOCKS)
    kept_rows = sum(len(by[q]) for q in keep)
    assert ap.rows == kept_rows == 8 and ap.rows_all == T and sorted(ap.slot) == [1, 2, 4]
    for k, v in caps.items():
        ap.put(k[0], k[1], v)
    assert ap.missing() == [] and ap.stats["dropped_puts"] == len(LAYERS) * 2 and ap.stats["puts"] == len(LAYERS) * 3
    want = torch.cat([ref[l] for l in LAYERS], dim=-1)
    cache_loc = torch.arange(T) * 3 + 1000
    positions = torch.arange(T) + 50
    batch = SimpleNamespace(out_cache_loc=cache_loc, reqs=[], prefix_lens=[50, 0], extend_lens=[9, 6])
    w, calls, rounds, tails = _worker()
    assert w._prefill_pieces_to_draft_kv(batch, ap, positions) == kept_rows
    assert len(calls) == 3 and tails == [3], "piece 0 hands on block 1 alone, piece 1 block 2, piece 2 block 4: one write each, the tails once"
    got = {}
    for hid, cl, pos in calls:
        for i in range(len(cl)):
            got[int(cl[i])] = (hid[i], int(pos[i]))
    rows_kept = sorted(r for q in keep for r in by[q])
    assert sorted(got) == [int(cache_loc[r]) for r in rows_kept], "exactly the kept blocks' rows, each at its own slot"
    for r in rows_kept:
        hid, pos = got[int(cache_loc[r])]
        assert torch.equal(hid, want[r]) and pos == int(positions[r])
    assert "kept for the draft: the end of each request, 8 of 15 rows in 3 block(s)" in ap.line()
    # a piece wholly before the end hands on nothing and asks no capture
    one = AP.AuxPieces(LAYERS, H, torch.bfloat16, torch.device("cpu"), _desc(), keep={4})
    for k, v in caps.items():
        one.put(k[0], k[1], v)
    i0, h0 = one.take(0)
    assert int(i0.numel()) == 0 and tuple(h0.shape) == (0, len(LAYERS) * H) and one.missing() == []
    i2, h2 = one.take(2)
    assert i2.tolist() == [14] and torch.equal(h2[0], want[14])
    # parked: the buffer holds the kept rows only
    host = torch.zeros(len(LAYERS), kept_rows, H, dtype=torch.bfloat16)
    pk = AP.AuxPieces(LAYERS, H, torch.bfloat16, torch.device("cpu"), _desc(), host=host, keep=keep)
    for k, v in caps.items():
        pk.put(k[0], k[1], v)
    assert pk.stats["parked_bytes"] == kept_rows * len(LAYERS) * H * 2
    i1, h1 = pk.take(1)
    assert i1.tolist() == by[2] and torch.equal(h1, want[torch.tensor(by[2])])
    # the growth cap of the parking buffer follows the tail
    from flliper.srt import formhp_pf2b_hostroom as HR

    HR.reset_for_tests()
    try:
        monkeypatch.delenv(HR.PASS_BLOCKS_MAX_ENV, raising=False)
        monkeypatch.delenv(AP.TAIL_ENV)
        HR.episode_ready(7, 2048, layerbound=True)
        assert AP.park_cap_rows() == 9 * 2048, "16384 rows = 8 blocks + the one the cut falls into (450 MiB), not 64 blocks (3200 MiB)"
        AP.note_window_pool(False, 0)
        assert AP.park_cap_rows() == 64 * 2048
    finally:
        HR.reset_for_tests()
        AP.reset_for_tests()


def test_343_a_piece_wider_than_the_schedulers_chunk_is_written_in_rounds_of_one_chunk(monkeypatch):
    """Z1D97, pieces of 20 blocks: "DFLASH small solo pool exhausted: need 12160 more draft slots but only 4096 reclaimable of 32897
    total", the scheduler died. The pool takes one scheduler chunk a round; 12-block pieces (24 576 rows) fit only beside idle windows."""
    from flliper.srt.speculative import dflash_worker_v2 as WM

    monkeypatch.delenv(WM.PIECE_ROUND_SPLIT_ENV, raising=False)
    T, want, ap = _filled()                                              # pieces of 7, 7 and 1 rows (see _desc)
    sizes = [b1 - b0 for b0, b1 in ap.bounds]
    cache_loc = torch.arange(T) * 3 + 1000
    positions = torch.arange(T) + 50
    batch = SimpleNamespace(out_cache_loc=cache_loc, reqs=[], prefix_lens=[50, 0], extend_lens=[9, 6])
    w, calls, rounds, tails = _worker()
    w.server_args = SimpleNamespace(chunked_prefill_size=3)
    assert WM._pieces_round_rows(w) == 3
    assert w._prefill_pieces_to_draft_kv(batch, ap, positions) == T
    want_calls = sum(-(-n // 3) if n > 3 else 1 for n in sizes)
    assert len(calls) == want_calls > len(sizes) and rounds == list(range(want_calls)) and tails == [want_calls], "one mapper round before EVERY write"
    assert max(len(cl) for _h, cl, _p in calls) <= 3, "no round wider than the chunk"
    w5, calls5, _r5, _t5 = _worker()
    w5.server_args = SimpleNamespace(chunked_prefill_size=5)             # 7 rows over a chunk of 5: even parts 4 + 3, not 5 + 2
    _T5, _w5, ap5 = _filled()
    assert w5._prefill_pieces_to_draft_kv(batch, ap5, positions) == T and [len(cl) for _h, cl, _p in calls5] == [4, 3, 4, 3, 1]
    by_slot = {}
    for hid, cl, pos in calls:
        for i in range(len(cl)):
            by_slot[int(cl[i])] = (hid[i], int(pos[i]))
    assert sorted(by_slot) == cache_loc.tolist(), "every row once, at its own slot"
    for r in range(T):
        hid, pos = by_slot[int(cache_loc[r])]
        assert torch.equal(hid, want[r]) and pos == int(positions[r])
    # a piece within the chunk: one round, the tensors handed on whole (no slice)
    T2, _w2, ap2 = _filled()
    w2, calls2, rounds2, _t2 = _worker()
    w2.server_args = SimpleNamespace(chunked_prefill_size=16384)
    assert w2._prefill_pieces_to_draft_kv(batch, ap2, positions) == T2 and len(calls2) == len(sizes) and rounds2 == list(range(len(sizes)))
    # the switch off / no server args: one round a piece, as before
    monkeypatch.setenv(WM.PIECE_ROUND_SPLIT_ENV, "0")
    assert WM._pieces_round_rows(w) == 0
    monkeypatch.delenv(WM.PIECE_ROUND_SPLIT_ENV)
    assert WM._pieces_round_rows(SimpleNamespace()) == 0
    # not the window pool: no rounds at all, no split
    _T3, _w3, ap3 = _filled()
    w3, calls3, rounds3, _t3 = _worker(window=False)
    w3.server_args = SimpleNamespace(chunked_prefill_size=3)
    assert w3._prefill_pieces_to_draft_kv(batch, ap3, positions) == T and len(calls3) == len(sizes) and rounds3 == []


def test_3b_the_full_context_solo_pool_drops_over_cap_requests_per_piece():
    """Not the window pool: ``_solo_pool_filter_prefill``'s rule (requests whose prompt reaches the ctx cap are never drafted) as a row mask."""
    T, want, ap = _filled()
    cache_loc = torch.arange(T) + 1000
    positions = torch.arange(T)
    reqs = [SimpleNamespace(origin_input_ids=list(range(9))), SimpleNamespace(origin_input_ids=list(range(500)))]
    batch = SimpleNamespace(out_cache_loc=cache_loc, reqs=reqs, prefix_lens=[0, 0], extend_lens=[9, 6])      # rows 0-8 = request 0, rows 9-14 = request 1
    w, calls, rounds, tails = _worker(window=False, cap=100)
    assert w._prefill_pieces_to_draft_kv(batch, ap, positions) == 9 and rounds == [] and tails == []         # no window pool: no rounds, no tails
    slots = sorted(int(x) for _h, cl, _p in calls for x in cl)
    assert slots == [1000 + r for r in range(9)]                                                             # request 1 (500 >= cap 100): not one row
    for hid, cl, _p in calls:
        assert torch.equal(hid, want[cl - 1000])
    w3, calls3, _r, _t = _worker(window=False, cap=5)
    _T, _w, ap3 = _filled()
    assert w3._prefill_pieces_to_draft_kv(batch, ap3, positions) == 0 and calls3 == []                       # nobody under the cap
    assert w3._solo_pool_keep_mask(SimpleNamespace(reqs=reqs[:1], prefix_lens=[0], extend_lens=[9])) is False
    w4, _c, _r, _t = _worker(window=False, cap=10 ** 6)
    assert w4._solo_pool_keep_mask(batch) is None


# -- (4) / (5) the logits and the pass's end ------------------------------------------------------------------------------------------------------

def _fb(lens, capture=True):
    from flliper.srt.model_executor.forward_batch_info import CaptureHiddenMode, ForwardMode

    T = sum(lens)
    return SimpleNamespace(
        forward_mode=ForwardMode.EXTEND, return_logprob=False, capture_hidden_mode=CaptureHiddenMode.FULL if capture else CaptureHiddenMode.NULL,
        next_token_logits_buffer=None, extend_seq_lens=torch.tensor(lens, dtype=torch.int32), extend_seq_lens_cpu=list(lens),
        extend_logprob_start_lens_cpu=[0] * len(lens), top_logprobs_nums=None, token_ids_logprobs=None, extend_input_logprob_token_ids_gpu=None,
        padded_static_len=-1, is_prefill_only=False, global_num_tokens_gpu=None, dp_local_start_pos=None, dp_local_num_tokens=None,
        global_dp_buffer_len=None, global_num_tokens_for_logprob_cpu=None, global_num_tokens_for_logprob_gpu=None, mm_input_embeds=None,
        multi_item_delimiter_indices=None, input_ids=torch.zeros(T, dtype=torch.int64), reqs=[], rids=[])


class _LP:
    """The model's logits processor: records what it is given and prunes with the REAL code."""

    def __init__(self):
        self.seen = []

    def __call__(self, input_ids, hidden_states, lm_head, md, aux):
        from flliper.srt.layers.logits_processor import LogitsProcessor

        self.seen.append((hidden_states, md, aux))
        pruned = LogitsProcessor._get_pruned_states(None, hidden_states, None, aux, md)[0]
        return SimpleNamespace(next_token_logits=pruned.float().sum(-1, keepdim=True), hidden_states=hidden_states, cross_aux_hidden_states=None)


def _mr(lp, capture=True):
    inner = SimpleNamespace(hidden_size=H, _dflash_completed_layer_ids=LAYERS, hyper_connection_mixer=SimpleNamespace(mix=lambda rows: (rows, None)))
    model = SimpleNamespace(model=inner, logits_processor=lp, lm_head=None, capture_aux_hidden_states=capture)
    return SimpleNamespace(model=model, dtype=torch.bfloat16, server_args=SimpleNamespace(chunked_prefill_size=8, max_prefill_tokens=8))


def test_4_the_logits_processor_gets_the_last_rows_alone():
    from flliper.srt.layers.logits_processor import LogitsMetadata, LogitsProcessor

    lens = [9, 6]
    fb = _fb(lens)
    last = torch.randn(2, H).to(torch.bfloat16)
    lp = _LP()
    out = EX._compact_logits(_mr(lp).model, fb, last)
    hid, md, aux = lp.seen[0]
    assert hid is last and aux is None and md.extend_seq_lens.tolist() == [1, 1] and md.extend_seq_lens_cpu == [1, 1]
    # the form of before: [T, H] with the rows at the requests' last indices, pruned with the batch's own metadata -- the same rows
    full = torch.zeros(sum(lens), H, dtype=last.dtype)
    full[torch.tensor([8, 14])] = last
    old = LogitsProcessor._get_pruned_states(None, full, None, None, LogitsMetadata.from_forward_batch(fb))[0]
    assert torch.equal(old, last) and torch.equal(out.next_token_logits, last.float().sum(-1, keepdim=True))
    assert EX._compact_logits_ok(fb)
    for k, v in (("padded_static_len", 16), ("multi_item_delimiter_indices", [1]), ("return_logprob", True)):
        bad = _fb(lens)
        setattr(bad, k, v)
        assert not EX._compact_logits_ok(bad)


def _pr(lp, sink, lens=(9, 6)):
    fb = _fb(list(lens))
    reqs = [SimpleNamespace(rid=f"r{i}", rows=n) for i, n in enumerate(lens)]
    run = SimpleNamespace(passes=SimpleNamespace(ordinal={r.rid: i for i, r in enumerate(reqs)}), episode=3)
    rows = {i: torch.full((H,), float(i + 1)).to(torch.bfloat16) for i in range(len(lens))}
    return SimpleNamespace(mr=_mr(lp), fb=fb, reqs=reqs, run=run, logit_rows=rows, aux={}, aux_sink=sink, pb=SimpleNamespace(blocks=[], pass_no=2))


def test_5_the_passes_end_holds_nothing_of_the_passes_width(caplog):
    T, want, ap = _filled()
    lp = _LP()
    pr = _pr(lp, ap)
    with caplog.at_level("INFO"):
        out = EX._final_logits(pr)
    hid, md, aux = lp.seen[0]
    assert tuple(hid.shape) == (2, H) and aux is None                 # no [T, H], no per-layer [T, H], no cat
    assert out.hidden_states is ap and "leave piece by piece" in caplog.text
    assert torch.equal(hid, torch.stack([pr.logit_rows[0], pr.logit_rows[1]]))
    # a capture that never came: a named abort of the pass (as the form of before names "N of M micro-batches captured")
    ap2 = AP.AuxPieces(LAYERS, H, torch.bfloat16, torch.device("cpu"), _desc())
    with pytest.raises(EX.StageAbort, match="capture"):
        EX._final_logits(_pr(_LP(), ap2))
    assert EX._dflash_single_capture(pr.mr, pr.fb)
    assert not EX._dflash_single_capture(_mr(lp, capture=False), pr.fb) and not EX._dflash_single_capture(pr.mr, _fb([3], capture=False))


def test_5b_the_captures_of_a_wide_pass_go_to_the_piece_list(monkeypatch):
    lp = _LP()
    pr = _pr(lp, None)
    blocks = [SimpleNamespace(seq=s) for s, _h in BLOCKS]
    by = dict(BLOCKS)
    pr._rows_of = lambda blk: torch.tensor(by[blk.seq])
    pieces = [[blocks[0], blocks[1]], [blocks[2], blocks[3]], [blocks[4]]]
    ap = EX._aux_pieces_for(pr, pieces)
    assert AP.is_pieces(ap) and len(ap) == 3 and ap.host is not None and pr.run._aux_park.allocs == 1      # parked in the episode's buffer
    assert pr.run._aux_row == (len(LAYERS) * H * 2, pr.fb.input_ids.device, True)
    assert EX._aux_pieces_for(pr, pieces).host is pr.run._aux_park.buf and pr.run._aux_park.allocs == 1    # the next pass reuses it
    assert ap.park is pr.run._aux_park
    monkeypatch.setenv(AP.PARK_ENV, "0")
    assert EX._aux_pieces_for(pr, pieces).host is None
    monkeypatch.setenv(AP.ON_ENV, "0")
    assert EX._aux_pieces_for(pr, pieces) is None                                                          # the switch: the form of before
    monkeypatch.delenv(AP.ON_ENV)
    monkeypatch.setattr(EX, "_dual_capture_active", lambda: True)
    assert EX._aux_pieces_for(pr, pieces) is None                                                          # the cross-algorithm dual capture: its own fields


# -- (6) a wide forward never reaches today's path ----------------------------------------------------------------------------------------------

class _Req:
    def __init__(self, rid, done=False):
        self.rid, self._done, self.skip_radix_cache_insert, self.to_finish = rid, done, False, None

    def finished(self):
        return self._done


def _executor(monkeypatch, on_forward_out=None):
    ex = EX.HostPassExecutor(env_factory=lambda: None, ep_source=lambda: None)
    guards = []
    monkeypatch.setattr(ex, "_on_forward", lambda mr, fb: on_forward_out)
    monkeypatch.setattr(ex, "_count_streamed_decode", lambda fb: None)
    monkeypatch.setattr(ex, "_dense_guard", lambda: guards.append("dense"))
    monkeypatch.setattr(EX, "_lb_guard", lambda why: guards.append(why))
    return ex, guards


def test_6_a_wide_forward_that_is_no_stage_pass_ends_aborted_with_an_output_of_its_own(monkeypatch, caplog):
    lp = _LP()
    mr = _mr(lp)                                         # today's path takes 8 rows a forward
    fb = _fb([15])
    fb.reqs = [_Req("a"), _Req("b", done=True)]
    ex, guards = _executor(monkeypatch)
    with EX._ABORT_LOCK:
        del EX._ABORT_MAILBOX[:]
    monkeypatch.setitem(EX._EX, "wide_rows", 15)         # the seam asked for a wide pass
    with caplog.at_level("ERROR"):
        out = ex.on_forward(mr, fb)
    assert out is not None and "WIDE-REFUSED rows=15 cap=8 requests=1 aborted" in caplog.text
    assert AP.is_pieces(out.hidden_states) and len(out.hidden_states) == 0                 # no draft features of a pass that did not finish
    hid, md, aux = lp.seen[0]
    assert tuple(hid.shape) == (1, H) and float(hid.abs().sum()) == 0.0 and aux is None    # a row a request for the sampler, nothing of 15 rows
    assert fb.reqs[0].skip_radix_cache_insert and fb.reqs[0].to_finish is not None and fb.reqs[1].to_finish is None
    with EX._ABORT_LOCK:
        assert [r for r, _m in EX._ABORT_MAILBOX] == ["a"] and "wider than today's path takes (8)" in EX._ABORT_MAILBOX[0][1]
        del EX._ABORT_MAILBOX[:]
    assert guards == ["an aborted wide pass", "dense"] and EX._EX["wide_rows"] == 0
    # marked already by the pass's own abort (_abort_pass): no second mailbox entry
    monkeypatch.setitem(EX._EX, "wide_rows", 15)
    ex.on_forward(mr, fb)
    with EX._ABORT_LOCK:
        assert EX._ABORT_MAILBOX == []


def test_6b_a_forward_within_todays_width_or_without_the_seams_note_goes_todays_path(monkeypatch):
    lp = _LP()
    mr = _mr(lp)
    ex, guards = _executor(monkeypatch)
    fb = _fb([15])
    fb.reqs = [_Req("a")]
    assert ex.on_forward(mr, fb) is None and guards == ["a pass of today's path", "dense"]           # no note of the seam: not a wide pass of PF2b
    assert fb.reqs[0].to_finish is None and lp.seen == []
    del guards[:]
    monkeypatch.setitem(EX._EX, "wide_rows", 8)
    small = _fb([8])
    small.reqs = [_Req("c")]
    assert ex.on_forward(mr, small) is None and small.reqs[0].to_finish is None                      # 8 rows = the scheduler's chunk: today's path
    # a stage pass that ran: its output, nothing refused
    done = SimpleNamespace(next_token_logits=1)
    ex2, guards2 = _executor(monkeypatch, on_forward_out=done)
    monkeypatch.setitem(EX._EX, "wide_rows", 15)
    assert ex2.on_forward(mr, fb) is done and guards2 == [] and fb.reqs[0].to_finish is None and EX._EX["wide_rows"] == 0
    # an output of its own cannot be formed (a padded layout): the form of before, named
    monkeypatch.setitem(EX._EX, "wide_rows", 15)
    padded = _fb([15])
    padded.padded_static_len = 16
    padded.reqs = [_Req("p")]
    ex3, guards3 = _executor(monkeypatch)
    assert ex3.on_forward(mr, padded) is None and guards3 == ["a pass of today's path", "dense"]
    assert EX._wide_cap(SimpleNamespace(server_args=SimpleNamespace(chunked_prefill_size=16384, max_prefill_tokens=16384))) == 16384
    assert EX._wide_cap(SimpleNamespace()) == 0


# -- (7) the width ------------------------------------------------------------------------------------------------------------------------------

def _ready():
    HR.episode_ready(1, 2048, layerbound=True)
    with HR.block_scope():
        assert HR.note_block(2048, 0, 714 * MIB, 600 * MIB, 1)


def test_7_several_pieces_only_with_the_hand_over_and_the_limit_without_parking(monkeypatch):
    order = SimpleNamespace(plan_segments=lambda: [("5090", 0, 30), ("3080a", 30, 39), ("3080b", 39, 48)])
    run = SimpleNamespace(phase="ready", went=True, lb_sender=object(), order=order, ep=SimpleNamespace(forced=None), _aux_row=None)
    monkeypatch.setitem(EX._EX, "ex", SimpleNamespace(run=run))
    monkeypatch.setenv(HR.PIECES_ENV, "cards")
    monkeypatch.setattr(EX, "_dual_capture_active", lambda: False)
    assert EX._pass_pipeline() == (3, False)
    monkeypatch.setenv(AP.ON_ENV, "0")
    assert EX._pass_pipeline() == (1, False)             # without the hand-over a pass stays within the scheduler's chunk
    monkeypatch.delenv(AP.ON_ENV)
    monkeypatch.setattr(EX, "_dual_capture_active", lambda: True)
    assert EX._pass_pipeline() == (1, False)             # the dual capture: not this hand-over's
    monkeypatch.setattr(EX, "_dual_capture_active", lambda: False)
    # parked (the default): the pass's end holds one piece like a pass within the cap -- no limit from here
    assert EX._wide_rows_max() is None
    run._aux_row = (25600, "cuda:0", True)
    assert EX._wide_rows_max() is None
    # not parked: 25.6 KB a row on the card beside one piece's assembly (16384 x 25.6 KB = 400 MiB) and the card's line (1024 MiB)
    run._aux_row = (25600, "cuda:0", False)
    monkeypatch.setattr(EX, "_card_free_bytes", lambda dev: 2443 * MIB)        # Z1C05 "frei=2443"
    assert EX._wide_rows_max() == (2443 * MIB - 1024 * MIB - 16384 * 25600) // 25600 == 41738
    monkeypatch.setattr(EX, "_card_free_bytes", lambda dev: 900 * MIB)
    assert EX._wide_rows_max() == 0
    monkeypatch.setenv(AP.PARK_ENV, "0")
    run._aux_row = None
    monkeypatch.setitem(EX._EX, "aux_row", None)
    assert EX._wide_rows_max() == 0                      # unknown and not parked: the scheduler's cap
    # the pass's width under the limit
    _ready()
    f = HR.episode_pass_rows
    assert f(4992, 100000, 16384, True, pieces=3) == 49152
    assert f(4992, 100000, 16384, True, pieces=3, wide_rows_max=41738) == 40960            # whole blocks of what the card has free
    assert f(4992, 100000, 16384, True, pieces=3, wide_rows_max=0) == 16384                # never below the cap: the pass that is priced
    assert f(4992, 100000, 16384, True, pieces=3, wide_rows_max=None) == 49152
    assert f(4992, 38069, 16384, True, pieces=3, rest_ok=True, wide_rows_max=20000) == 18432
    # the seam notes a pass wider than the cap for on_forward
    monkeypatch.delenv(AP.PARK_ENV)
    run._aux_row = (25600, "cuda:0", True)
    monkeypatch.setattr(EX, "_sched_alone", lambda sched: True)
    monkeypatch.setitem(EX._EX, "wide_rows", 0)
    monkeypatch.setenv(HR.PIECES_BY_REST_ENV, "0")            # (178) off: the cards' three pieces, as this test prices them
    assert EX.episode_pass_rows(4992, 100000, None, 16384) == 49152 and EX._EX["wide_rows"] == 49152
    monkeypatch.setitem(EX._EX, "wide_rows", 0)
    monkeypatch.setenv(HR.PIECES_ENV, "1")
    assert EX.episode_pass_rows(4992, 100000, None, 16384) == 16384 and EX._EX["wide_rows"] == 0


@pytest.mark.parametrize("sync_free", [False, True])
def test_3c_on_the_real_window_pool_a_wide_forward_fits_only_piece_by_piece(sync_free):
    """The draft's window pool (speculative/dflash_solo_pool.DraftKVSlotMapper) at the boot's sizing rule, scaled: slots = 1 + chunk + max_running x
    (W + block). A forward of THREE chunks written in one round leaves the reclaim no untouched slot ("DFLASH small solo pool exhausted" -- what Z1C02's
    45 813 rows would have met behind the out-of-memory); the same rows as three pieces, one round each, fit, and the request's window is whole."""
    from flliper.srt.speculative.dflash_solo_pool import DraftKVSlotMapper
    from flliper.srt.speculative.dflash_worker_v2 import DFlashWorkerV2 as W

    Wn, block, mrr, chunk = 32, 8, 2, 128
    slots = 1 + chunk + mrr * (Wn + block)

    def mapper():
        return DraftKVSlotMapper(num_global_slots=4096, num_draft_slots=slots, ctx_cap=Wn, device=torch.device("cpu"), sync_free=sync_free)

    T = 3 * chunk
    cache_loc = torch.arange(1, T + 1, dtype=torch.int64)              # global slot 0 is the allocator's dummy
    m1 = mapper()
    m1.begin_round()
    with pytest.raises(RuntimeError, match="small solo pool exhausted"):
        m1.translate_write(cache_loc)                                  # one forward of three chunks = one round

    m = mapper()
    w = SimpleNamespace(_solo_pool_mapper=m, _window_pool=True)
    w._append_target_hidden_to_draft_kv_by_loc = lambda *, target_hidden, cache_loc, positions: m.translate_write(cache_loc)
    w._window_pool_mark_prefill_tails = lambda batch, mp: mp.mark_window_tail(cache_loc[-Wn:])
    w._prefill_pieces_to_draft_kv = types.MethodType(W._prefill_pieces_to_draft_kv, w)
    desc = [[(k, chunk, torch.arange(k * chunk, (k + 1) * chunk))] for k in range(3)]
    ap = AP.AuxPieces((3,), H, torch.bfloat16, torch.device("cpu"), desc)
    for k in range(3):
        ap.put(3, k, torch.zeros(chunk, H, dtype=torch.bfloat16))
    batch = SimpleNamespace(out_cache_loc=cache_loc, reqs=[], prefix_lens=[0], extend_lens=[T])
    assert w._prefill_pieces_to_draft_kv(batch, ap, torch.arange(T)) == T
    win = m.translate_read(cache_loc[-Wn:])
    assert int((win > 0).sum()) == Wn                                  # the request's window (its last W rows): every row mapped, no hole


def test_5c_both_capture_routes_feed_the_piece_list(monkeypatch):
    """The host's own capture layers (the model loop's capture call, ``_aux_sink``) and a stage card's (the collect, ``_aux_in``) put into the pass's piece
    list instead of the per-block dict -- the real rows only (a stage's capture is the full width, scratch last)."""
    from flliper.srt.models import qwen4_exp as Q

    lp = _LP()
    pr = _pr(lp, None, lens=(4,))
    blk = SimpleNamespace(seq=0, rows=6)                              # 4 real rows + 2 scratch rows
    pr._rows_of = lambda b: torch.arange(4)
    pr.aux_sink = EX._aux_pieces_for(pr, [[blk]])
    # the host's layers 3 and 17 (layer 40 is a stage card's)
    hc = 2
    stream = torch.randn(4, hc * H).to(torch.bfloat16)
    with EX._aux_sink(pr, blk, 0, 20):
        y3 = Q.dflash_completed_layer_capture(stream, hc, H)
        y17 = Q.dflash_completed_layer_capture(stream * 2, hc, H)
    assert pr.aux == {} and sorted(pr.aux_sink.got) == [(0, 0), (1, 0)]
    # the stage card's layer 40 at the collect: bf16 [layers, block rows, H] over the aux link
    remote = torch.randn(1, 6, H).to(torch.bfloat16)

    def recv(rcv, use, n, buf):
        buf.copy_(remote.contiguous().view(torch.uint8).reshape(-1)[:n])

    monkeypatch.setattr(EX, "recv_bytes", recv)
    monkeypatch.setattr(EX, "byte_puts", lambda n, L: 1)
    pr.n, pr.segs, pr._remote = 2, [("5090", 0, 30), ("3080a", 30, 48)], (lambda si: si == 1)
    pr._li, pr._rank = (lambda si: si), (lambda si: 1)
    pr.wire = SimpleNamespace(receiver=lambda kind, li, rank: SimpleNamespace(L=None), next_use=lambda *a, **k: 0)
    EX._PassRunner._aux_in(pr, blk)
    assert pr.aux == {} and pr.aux_sink.missing() == []
    idx, hid = pr.aux_sink.take(0)
    assert torch.equal(hid, torch.cat([y3, y17, remote[0, :4]], dim=-1)) and idx.tolist() == [0, 1, 2, 3]
    # without the piece list (a pass within one piece): the dict of before
    pr2 = _pr(_LP(), None, lens=(4,))
    with EX._aux_sink(pr2, blk, 0, 20):
        Q.dflash_completed_layer_capture(stream, hc, H)
    assert list(pr2.aux) == [3] and 0 in pr2.aux[3]


def test_2b_the_parking_buffer_goes_with_the_episode(caplog):
    park = AP.AuxPark()
    park.ensure(3, 100, H, torch.bfloat16, torch.device("cpu"))
    run = SimpleNamespace(episode=5, _aux_park=park, lb_sender=None)
    with caplog.at_level("INFO"):
        EX._host_room_end(run)
    assert run._aux_park is None and park.buf is None and "parking buffer released" in caplog.text
    EX._host_room_end(SimpleNamespace(episode=6, lb_sender=None))          # an episode without a wide pass: nothing to release, nothing raised


def test_140_a_parking_buffer_that_cannot_be_pinned_is_taken_unpinned(monkeypatch, caplog):
    """Z1C52: "no parking buffer of 1200 MiB in system RAM (AcceleratorError: CUDA error: out of memory" -- the PIN failed (the host at
    6.7 GiB available), the captures stayed on the card and every later pass of the 125k request took one piece (16 384 rows in 4.4 s)."""
    import logging

    from flliper.srt import formhp_capture_gate as CG

    def no_pin(cond, fn, *a, **kw):
        raise RuntimeError("CUDA error: out of memory")

    monkeypatch.setattr(CG, "gated_pin_if", no_pin)
    monkeypatch.delenv(AP.PARK_UNPINNED_ENV, raising=False)
    card = SimpleNamespace(type="cuda")
    park = AP.AuxPark()
    with caplog.at_level(logging.WARNING):
        b = park.ensure(3, 16, H, torch.bfloat16, card)
    assert b is not None and tuple(b.shape) == (3, 16, H) and park.pinned is False and park.allocs == 1 and park.why == ""
    assert "could not be PINNED" in caplog.text and "taken unpinned" in caplog.text
    assert park.ensure(3, 8, H, torch.bfloat16, card) is b, "the buffer is the episode's: a narrower pass reuses it"
    # the switch: the captures stay on the card, as before
    monkeypatch.setenv(AP.PARK_UNPINNED_ENV, "0")
    p2 = AP.AuxPark()
    assert p2.ensure(3, 16, H, torch.bfloat16, card) is None and "out of memory" in p2.why


def test_140b_the_parking_buffer_is_taken_before_the_width_is_decided(monkeypatch, caplog):
    """Z1C52: "PFGAP pass=76 rows=81920", "no parking buffer of 2000 MiB", the captures of the whole pass on the 5090 unbooked,
    "VRAMLEDGER OOM rank=0 ... tried 192 MiB with 137 MiB free" -- the width was decided on the SWITCH's word, the buffer asked for in the pass."""
    run = SimpleNamespace(phase="ready", went=True, episode=11, _aux_row=None, _aux_shape=(3, H, torch.bfloat16, torch.device("cpu")))
    monkeypatch.setitem(EX._EX, "ex", SimpleNamespace(run=run))
    monkeypatch.setitem(EX._EX, "aux_row", None)
    monkeypatch.setitem(EX._EX, "aux_shape", None)
    monkeypatch.delenv(AP.PARK_ENV, raising=False)
    monkeypatch.setenv(AP.PARK_KEEP_ENV, "0")                 # the episode's own buffer (the kept one: test_142)
    # the rows the seam's pass would carry: the pipeline's bound, only for a request alone with more than the cap left
    _ready()
    monkeypatch.setenv(HR.PIECES_ENV, "cards")
    assert EX._wide_want(3, 100000, 16384, True) == 49152
    assert EX._wide_want(5, 100000, 16384, True) == 81920 == 5 * 16384
    assert EX._wide_want(12, 250000, 16384, True) == 12 * 16384 == 196608                   # (339) twelve pieces fit one GO of 128 blocks
    assert EX._wide_want(20, 300000, 16384, True) == HR.GO_BLOCKS_MAX * 2048 == 262144      # ... and never more than it carries
    assert EX._wide_want(5, 60000, 16384, True) == 60000
    assert EX._wide_want(3, 100000, 16384, False) == 0 and EX._wide_want(3, 16000, 16384, True) == 0 and EX._wide_want(1, 100000, 16384, True) == 0
    # the buffer in hand: no limit from here, and the pass finds the same buffer
    assert EX._wide_rows_max(400) is None
    park = run._aux_park
    assert park.buf is not None and tuple(park.buf.shape) == (3, 400, H) and run._aux_row == (3 * H * 2, torch.device("cpu"), True)
    assert park.ensure(3, 300, H, torch.bfloat16, torch.device("cpu")) is park.buf and park.allocs == 1
    assert EX._wide_rows_max(0) is None and park.allocs == 1                  # no wide pass in sight: nothing is asked for
    # not to be had: the limit is what the card has free for the captures NOW, said by name
    monkeypatch.setattr(AP.AuxPark, "ensure", lambda self, *a, **k: setattr(self, "why", "MemoryError: none") or None)
    monkeypatch.setattr(EX, "_card_free_bytes", lambda dev: 2443 * MIB)
    with caplog.at_level("WARNING"):
        lim = EX._wide_rows_max(800)
    rb = 3 * H * 2
    assert lim == (2443 * MIB - 1024 * MIB - 16384 * rb) // rb and run._aux_row == (rb, torch.device("cpu"), False)
    assert "no parking buffer for a pass of 800 rows" in caplog.text and "MemoryError: none" in caplog.text


def test_142_one_parking_buffer_for_the_boot_pinned_once(monkeypatch, caplog):
    """Z1C54: every episode of a long request "the parking buffer of 1200 / 2000 MiB could not be PINNED (AcceleratorError: CUDA
    error: out of memory" (the host at 2.7 GiB available) and ran unpinned -- 38.0-41.1 s for 124 801 tokens where today's path took 30.8-31.2 s;
    the boot's first episodes had had a pinned buffer and gave it back at their end."""
    import logging

    from flliper.srt import formhp_capture_gate as CG

    AP.reset_for_tests()
    monkeypatch.delenv(AP.PARK_KEEP_ENV, raising=False)
    # (142b) by default the kept buffer GROWS with the asks (Z1C56: 2000 MiB at the boot's first stage pass took the dense release's page-locked memory)
    monkeypatch.delenv(AP.PARK_KEEP_ROWS_ENV, raising=False)
    assert AP.park_keep_rows() == 0
    p0 = AP.park_of(SimpleNamespace())
    b_small = p0.ensure(3, 16, H, torch.bfloat16, torch.device("cpu"))
    assert tuple(b_small.shape) == (3, 16, H) and p0.ensure(3, 8, H, torch.bfloat16, torch.device("cpu")) is b_small
    assert tuple(p0.ensure(3, 40, H, torch.bfloat16, torch.device("cpu")).shape) == (3, 40, H) and p0.allocs == 2 and AP.park_of(SimpleNamespace()) is p0
    AP.reset_for_tests()
    monkeypatch.setenv(AP.PARK_KEEP_ROWS_ENV, "64")
    cpu = torch.device("cpu")
    r1, r2 = SimpleNamespace(), SimpleNamespace()
    park = AP.park_of(r1)
    assert park is AP.park_of(r2) and park.kept and not hasattr(r1, "_aux_park"), "ONE buffer of the process, not the run's"
    b = park.ensure(3, 1, H, torch.bfloat16, cpu)                        # the boot's first stage pass: made for the widest pass at once
    assert tuple(b.shape) == (3, 64, H) and park.allocs == 1
    assert park.ensure(3, 48, H, torch.bfloat16, cpu) is b and park.ensure(3, 64, H, torch.bfloat16, cpu) is b and park.allocs == 1
    # a card: the pin fails at the boot's first ask -> unpinned (140); later asks try again, and the buffer is the pinned one from then on
    AP.reset_for_tests()
    calls = {"n": 0}

    def pin(flag, ctor, *a, **kw):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise RuntimeError("CUDA error: out of memory")
        kw.pop("what", None)
        return ctor(*a, **kw)

    monkeypatch.setattr(CG, "gated_pin_if", pin)
    card = SimpleNamespace(type="cuda")
    park = AP.park_of(r1)
    b0 = park.ensure(3, 1, H, torch.bfloat16, card)
    assert b0 is not None and not park.pinned and calls["n"] == 1
    assert park.ensure(3, 16, H, torch.bfloat16, card) is b0 and not park.pinned and calls["n"] == 2          # the retry failed: the same buffer
    with caplog.at_level(logging.INFO):
        b1 = park.ensure(3, 16, H, torch.bfloat16, card)
    assert b1 is not b0 and park.pinned and tuple(b1.shape) == (3, 64, H) and "PINNED now" in caplog.text
    assert park.ensure(3, 64, H, torch.bfloat16, card) is b1 and calls["n"] == 3                                  # pinned: no further ask
    # the switch: the episode's own buffer, as before
    monkeypatch.setenv(AP.PARK_KEEP_ENV, "0")
    p_ep = AP.park_of(r2)
    assert p_ep is r2._aux_park and not p_ep.kept and p_ep is not park
    AP.reset_for_tests()


def test_170_a_refused_pin_names_the_hosts_and_the_cards_room():
    """Z1C74: "the parking buffer of 1200 MiB could not be PINNED (AcceleratorError: CUDA error: out of memory" -- with a host that had
    10 GiB free five minutes before. The line now carries what was free at the refusal (host and card); "" when nothing can be read."""
    from flliper.srt import formhp_pf2b_auxpieces as AXm

    t = AXm.pin_room_text()
    assert t == "" or (t.startswith(" | at this moment: ") and "host MemAvailable " in t and " MiB, MemFree " in t)
    import inspect

    assert "pin_room_text()" in inspect.getsource(AXm), "the refusal's line carries it"


def test_174_a_refused_take_returns_torchs_cache_and_is_tried_once_more(monkeypatch, caplog):
    """Z1C80: the draft worker's take of a piece asked 400 MiB with 325 MiB driver-free while gigabytes lay free in torch's cache --
    "torch.OutOfMemoryError", "Scheduler hit an exception", the server gone. The take returns the cache once and tries again; another kind of
    error and a CPU buffer are untouched; a second refusal is raised."""
    import logging
    import types

    import torch as _t

    from flliper.srt import formhp_pf2b_auxpieces as AXm

    dev = types.SimpleNamespace(type="cuda", index=0)
    calls = {"empty": 0, "alloc": 0}
    real_empty = _t.empty

    def fake_empty(shape, dtype=None, device=None):
        if device is dev:
            calls["alloc"] += 1
            if calls["alloc"] == 1:
                raise RuntimeError("CUDA out of memory. Tried to allocate 400.00 MiB")
            return real_empty(shape, dtype=dtype)
        return real_empty(shape, dtype=dtype) if device is None else real_empty(shape, dtype=dtype, device=device)

    monkeypatch.setattr(AXm.torch, "empty", fake_empty)
    monkeypatch.setattr(AXm.torch.cuda, "empty_cache", lambda: calls.__setitem__("empty", calls["empty"] + 1))
    monkeypatch.setattr(AXm.torch.cuda, "mem_get_info", lambda d=None: (325 << 20, 32110 << 20))
    monkeypatch.setitem(AXm.TAKE_STATS, "retried", 0)
    monkeypatch.setitem(AXm.TAKE_STATS, "failed", 0)
    with caplog.at_level(logging.WARNING):
        t = AXm._take_alloc((4, 6), _t.bfloat16, dev, 2)
    assert tuple(t.shape) == (4, 6) and calls == {"empty": 1, "alloc": 2} and AXm.TAKE_STATS["retried"] == 1
    assert "piece 2: the card refused the piece's" in caplog.text and "the take is tried once more" in caplog.text
    # a second refusal is raised (and counted)
    calls.update(alloc=-10**6)

    def always(shape, dtype=None, device=None):
        if device is dev:
            raise RuntimeError("CUDA out of memory.")
        return real_empty(shape, dtype=dtype)

    monkeypatch.setattr(AXm.torch, "empty", always)
    with pytest.raises(RuntimeError):
        AXm._take_alloc((4, 6), _t.bfloat16, dev, 3)
    assert AXm.TAKE_STATS["failed"] == 1
    # another error is not retried
    monkeypatch.setattr(AXm.torch, "empty", lambda shape, dtype=None, device=None: (_ for _ in ()).throw(ValueError("shape")))
    e0 = calls["empty"]
    with pytest.raises(ValueError):
        AXm._take_alloc((4, 6), _t.bfloat16, dev, 4)
    assert calls["empty"] == e0


# ------------------------------------------------------------------------------------------------- formhp-pf2b-parkexact-1127 (287)
class _ExactBlk:
    def __init__(self, nbytes, pinned=True):
        self.t, self.pinned, self.nbytes, self.released = torch.zeros(int(nbytes), dtype=torch.uint8), pinned, int(nbytes), 0

    def release(self):
        self.released += 1
        return True


def test_287_the_parking_buffer_is_one_mapping_of_exactly_its_size_and_a_replaced_one_goes_at_a_later_ask(monkeypatch, caplog):
    """Z1D71, the pin census of rank 0: "2048 MiB in blocks (1608 MiB used) = 1 x bfloat16[5, 65856, 2560]"; Z1D68: the 2981-MiB
    buffer of a 125k pass took a 4096-MiB block -- torch's pinned allocator rounds up to a power of two."""
    import logging
    from types import SimpleNamespace as NS

    from flliper.srt import formhp_capture_gate as CGm

    AP.reset_for_tests()
    monkeypatch.delenv(AP.PARK_EXACT_ENV, raising=False)
    monkeypatch.delenv(AP.PARK_KEEP_ROWS_ENV, raising=False)
    monkeypatch.setenv(AP.PARK_GROW_CAP_ENV, "0")                  # (287)'s own way: the replaced block goes at a LATER ask ((337) below: at once when unread)
    for k in AP.EXACT_STATS:
        monkeypatch.setitem(AP.EXACT_STATS, k, 0)
    blocks, pin_ok, torch_pins = [], [True], []
    monkeypatch.setattr(AP, "_exact_block", lambda nb: blocks.append(_ExactBlk(nb, pin_ok[0])) or blocks[-1])
    monkeypatch.setattr(CGm, "gated_pin_if", lambda flag, ctor, *a, **kw: torch_pins.append(a) or ctor(*a, **{k: v for k, v in kw.items() if k != "what"}))
    card, Hh = NS(type="cuda"), 6
    park = AP.park_of(NS())
    with caplog.at_level(logging.INFO):
        b = park.ensure(5, 64, Hh, torch.bfloat16, card)
    assert tuple(b.shape) == (5, 64, Hh) and len(blocks) == 1 and blocks[0].nbytes == 5 * 64 * Hh * 2, "exactly the buffer's bytes"
    assert int(b.data_ptr()) == int(blocks[0].t.data_ptr()) and park.pinned and torch_pins == [], "the buffer IS the mapping; torch's allocator was not asked"
    assert "ONE registered mapping of exactly that size" in caplog.text
    assert park.ensure(5, 48, Hh, torch.bfloat16, card) is b and len(blocks) == 1
    # a wider pass: a new mapping of exactly ITS size; the old block is retired with the event of its last read, not released
    ev = NS(done=False)
    ev.query = lambda: ev.done
    park.read_ev = ev
    b2 = park.ensure(5, 100, Hh, torch.bfloat16, card)
    assert tuple(b2.shape) == (5, 100, Hh) and len(blocks) == 2 and blocks[1].nbytes == 5 * 100 * Hh * 2
    assert blocks[0].released == 0 and [x[0] for x in AP._RETIRED] == [blocks[0]], "a copy of the pass before may still be queued"
    park.ensure(5, 100, Hh, torch.bfloat16, card)                  # a later ask, the old buffer's last read still runs: it stays
    assert blocks[0].released == 0 and len(AP._RETIRED) == 1
    ev.done = True
    park.ensure(5, 100, Hh, torch.bfloat16, card)                  # ... the read has passed: the block goes back to the host
    assert blocks[0].released == 1 and AP._RETIRED == [] and blocks[1].released == 0 and AP.EXACT_STATS["released"] == 1
    # the registration refused (no page-locked memory): the allocator's way of before, the refused mapping is dropped at once
    pin_ok[0] = False
    b3 = park.ensure(5, 200, Hh, torch.bfloat16, card)
    assert tuple(b3.shape) == (5, 200, Hh) and blocks[2].released == 1 and len(torch_pins) == 1 and AP.EXACT_STATS["refused"] == 1
    assert [x[0] for x in AP._RETIRED] == [blocks[1]], "the mapping this buffer replaced is retired as any other"
    # the switch: torch's allocator, no mapping
    AP.reset_for_tests()
    monkeypatch.setenv(AP.PARK_EXACT_ENV, "0")
    n0 = len(blocks)
    AP.park_of(NS()).ensure(5, 64, Hh, torch.bfloat16, card)
    assert len(blocks) == n0 and len(torch_pins) == 2
    # an episode's own park (the keep off) that is given up: its block is retired too
    monkeypatch.delenv(AP.PARK_EXACT_ENV)
    monkeypatch.setenv(AP.PARK_KEEP_ENV, "0")
    pin_ok[0] = True
    AP.reset_for_tests()
    run = NS()
    p2 = AP.park_of(run)
    p2.ensure(5, 64, Hh, torch.bfloat16, card)
    assert p2.release() == 5 * 64 * Hh * 2 and [x[0] for x in AP._RETIRED] == [blocks[-1]]
    assert AP.reap_retired() == 1 and blocks[-1].released == 1
    AP.reset_for_tests()



def test_341_past_the_cap_the_buffer_grows_in_steps_so_a_pass_a_few_rows_wider_maps_nothing(monkeypatch, caplog):
    """Z1D96: "x 202304 rows ... = 4939 MiB ... allocation #3", "x 202368 rows ... = 4940 MiB ... allocation #4" (the same prompt, 64 rows
    more), "x 203776 rows ... = 4975 MiB ... allocation #5" -- three page-locked mappings of 4.9 GiB between READY and GO: 38.4 / 38.5 / 39.3 s
    against 36.6 / 36.2 / 35.9 s for the requests whose buffer stood."""
    import logging
    from types import SimpleNamespace as NS

    from flliper.srt import formhp_capture_gate as CGm
    from flliper.srt import formhp_pf2b_hostroom as HR

    AP.reset_for_tests()
    HR.reset_for_tests()
    monkeypatch.delenv(AP.PARK_EXACT_ENV, raising=False)
    monkeypatch.delenv(AP.PARK_KEEP_ROWS_ENV, raising=False)
    monkeypatch.delenv(AP.PARK_GROW_CAP_ENV, raising=False)
    monkeypatch.delenv(HR.PASS_BLOCKS_MAX_ENV, raising=False)
    blocks = []
    monkeypatch.setattr(AP, "_exact_block", lambda nb: blocks.append(_ExactBlk(nb, True)) or blocks[-1])
    monkeypatch.setattr(CGm, "gated_pin_if", lambda flag, ctor, *a, **kw: ctor(*a, **{k: v for k, v in kw.items() if k != "what"}))
    card, Hh = NS(type="cuda"), 2
    assert AP.park_step_rows(202304) == 202304, "no READY episode: exactly the asking pass"
    park = AP.park_of(NS())
    park.ensure(5, 64, Hh, torch.bfloat16, card)
    try:
        HR.episode_ready(7, 2048, layerbound=True)
        assert AP.PARK_STEP_BLOCKS == 4
        # the three passes of Z1D96: one size
        assert AP.park_step_rows(202304) == AP.park_step_rows(202368) == AP.park_step_rows(203776) == 204800
        assert AP.park_step_rows(204800) == 204800 and AP.park_step_rows(204801) == 212992
        assert AP.park_step_rows(128 * 2048 - 5) == 128 * 2048, "never more than one GO carries"
        monkeypatch.setenv(HR.PASS_BLOCKS_MAX_ENV, "100")
        assert AP.park_step_rows(99 * 2048 + 1) == 100 * 2048 and AP.park_step_rows(100 * 2048 + 7) == 100 * 2048 + 7, "the asking pass itself is the floor"
        monkeypatch.delenv(HR.PASS_BLOCKS_MAX_ENV)
        with caplog.at_level(logging.INFO):
            b = park.ensure(5, 202304, Hh, torch.bfloat16, card)      # the first 206k pass: past the cap of 64 blocks
        assert tuple(b.shape) == (5, 204800, Hh) and len(blocks) == 2
        assert "past the cap in steps of 4 blocks: 2496 rows more than this pass asks" in caplog.text and "grown at once" not in caplog.text
        assert park.ensure(5, 202368, Hh, torch.bfloat16, card) is b and park.ensure(5, 203776, Hh, torch.bfloat16, card) is b and len(blocks) == 2, \
            "the pass 64 / 1472 rows wider maps nothing"
        # a pass below the cap still goes to the cap at once ((337)), not to a step
        AP.reset_for_tests()
        blocks.clear()
        park = AP.park_of(NS())
        park.ensure(5, 64, Hh, torch.bfloat16, card)
        assert tuple(park.ensure(5, 120640, Hh, torch.bfloat16, card).shape) == (5, 64 * 2048, Hh)
        # the switch of (337) off: exactly the asking pass, as before
        monkeypatch.setenv(AP.PARK_GROW_CAP_ENV, "0")
        assert tuple(park.ensure(5, 202304, Hh, torch.bfloat16, card).shape) == (5, 202304, Hh)
    finally:
        HR.reset_for_tests()
        AP.reset_for_tests()


def test_337_a_buffer_that_must_grow_grows_once_to_the_widest_pass_and_frees_its_predecessor_first(monkeypatch, caplog):
    """Z1D94: "allocation #1 ... 1659 MiB", "#2 ... x 120640 rows ... 2945 MiB", "#3 ... x 122880 rows ... 3000 MiB" -- the first 206k
    request stood 9 s between its READY and its GO while 3000 MiB were page-locked beside the 2945 still mapped (the host at 3.4 GiB available,
    38 GiB in swap): 50.4 s against 40.8."""
    import logging
    from types import SimpleNamespace as NS

    from flliper.srt import formhp_capture_gate as CGm
    from flliper.srt import formhp_pf2b_hostroom as HR

    AP.reset_for_tests()
    HR.reset_for_tests()
    monkeypatch.delenv(AP.PARK_EXACT_ENV, raising=False)
    monkeypatch.delenv(AP.PARK_KEEP_ROWS_ENV, raising=False)
    monkeypatch.delenv(AP.PARK_GROW_CAP_ENV, raising=False)
    monkeypatch.setenv(HR.PASS_BLOCKS_MAX_ENV, "8")
    for k in list(AP.EXACT_STATS):
        monkeypatch.setitem(AP.EXACT_STATS, k, 0)
    blocks = []
    monkeypatch.setattr(AP, "_exact_block", lambda nb: blocks.append(_ExactBlk(nb, True)) or blocks[-1])
    monkeypatch.setattr(CGm, "gated_pin_if", lambda flag, ctor, *a, **kw: ctor(*a, **{k: v for k, v in kw.items() if k != "what"}))
    card, Hh = NS(type="cuda"), 6
    assert AP.park_cap_rows() == 0, "no READY episode: no cap known"
    park = AP.park_of(NS())
    b = park.ensure(5, 64, Hh, torch.bfloat16, card)
    assert tuple(b.shape) == (5, 64, Hh) and len(blocks) == 1, "the boot's first allocation stays exactly its pass ((142b))"
    try:
        HR.episode_ready(7, 2048, layerbound=True)
        assert AP.park_cap_rows() == 8 * 2048
        monkeypatch.delenv(HR.PASS_BLOCKS_MAX_ENV)                   # (339) a GO of 128 blocks: the growth still goes to 64 blocks (3200 MiB), not to 6400
        assert AP.PARK_CAP_BLOCKS == 64 and AP.park_cap_rows() == 64 * 2048
        monkeypatch.setenv(HR.PASS_BLOCKS_MAX_ENV, "8")
        ev = NS(done=True)
        ev.query = lambda: ev.done
        park.read_ev = ev
        with caplog.at_level(logging.INFO):
            b2 = park.ensure(5, 100, Hh, torch.bfloat16, card)       # the first WIDER pass: to the cap at once
        assert tuple(b2.shape) == (5, 8 * 2048, Hh) and len(blocks) == 2 and "grown at once to the widest pass a GO carries" in caplog.text
        assert blocks[0].released == 1 and AP._RETIRED == [], "the predecessor went back to the host BEFORE its successor was mapped (its last read had passed)"
        assert AP.EXACT_STATS["released_now"] == 1
        assert park.ensure(5, 9000, Hh, torch.bfloat16, card) is b2 and park.ensure(5, 8 * 2048, Hh, torch.bfloat16, card) is b2 and len(blocks) == 2, "no third mapping"
        # a predecessor that is still read is retired as before (released at a later ask)
        AP.reset_for_tests()
        blocks.clear()
        park = AP.park_of(NS())
        park.ensure(5, 64, Hh, torch.bfloat16, card)
        ev2 = NS(done=False)
        ev2.query = lambda: ev2.done
        park.read_ev = ev2
        park.ensure(5, 100, Hh, torch.bfloat16, card)
        assert blocks[0].released == 0 and [x[0] for x in AP._RETIRED] == [blocks[0]]
        # the switch off: exactly the asking pass, the predecessor retired
        AP.reset_for_tests()
        blocks.clear()
        monkeypatch.setenv(AP.PARK_GROW_CAP_ENV, "0")
        park = AP.park_of(NS())
        park.ensure(5, 64, Hh, torch.bfloat16, card)
        assert tuple(park.ensure(5, 100, Hh, torch.bfloat16, card).shape) == (5, 100, Hh) and [x[0] for x in AP._RETIRED] == [blocks[0]]
    finally:
        HR.episode_end(7)
        HR.reset_for_tests()
        AP.reset_for_tests()
