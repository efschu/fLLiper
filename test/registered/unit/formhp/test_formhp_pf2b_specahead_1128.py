# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-specahead-1128 / formhp-pf2b-ownstreams-1128 (317): the 5090 computes a piece WHILE the stage cards compute the piece before.

Z1D83 (f057efae99), chain g25u (the 5090 24 layers, v100b first behind it), 28.11., every episode: 'HANDOVER-CLOCK ... put
16-18 | the collect behind it 168-181 | until the next block's put 185-246 (the piece's compute it waits for)' -- the hand-over stream
stood a whole piece's compute after each hand-over (Z1D82, chain g25t: 0.0), 'layer by layer ... calls=192 ms=23754' = 124 ms a call
against 72. The clock of (129): 'slowest: l0:1857+0+12' -- a piece's FIRST layer stood 1.9 s, its other 23 together 1.7 s. py-spy: 36 % of
the layer loop in ``pools.locs(...).tolist()``, issued once a piece; native dumps: 'cuMemcpyDtoHAsync_v2 <- cudaMemcpyAsync <-
tensor_to_list'. The read of the card into pageable memory, issued right behind a piece's hand-over, came back when that hand-over was
through. CPU only: WHEN the reads are made, that the values are those of before, which streams the side streams are."""
from __future__ import annotations

import contextlib
import logging
import types
from types import SimpleNamespace

import torch

from flliper.srt import formhp_devorder as DO
from flliper.srt import formhp_pf2b_exec as EX
from flliper.srt import formhp_pf2b_lbswap as LB
from flliper.srt import formhp_pf2b_meta as M
from flliper.srt import formhp_pf2b_sender as SD
from flliper.srt.formhp_pf2b_program import ReqSeg

W, N = 4, 4


def _blk(seq, pos0, n=N):
    return SimpleNamespace(seq=seq, rows=n, segs=(ReqSeg(req=0, start=0, length=n, prefix=pos0, pos0=pos0),))


def _world(monkeypatch, wide=3, stage=None):
    """Six blocks of one request in two pieces of three; the card's id read and what is queued are written into ONE list in their order."""
    log, fills = [], []

    class Locs:
        def __init__(self, v):
            self.v = v

        def tolist(self):
            log.append("read")                                         # on the rig: cuMemcpyDtoHAsync into pageable memory
            return self.v

    blocks = [_blk(i, i * N) for i in range(6)]
    pieces = [blocks[:3], blocks[3:]]
    pools = SimpleNamespace(locs=lambda slot, p, n: Locs(list(range(100 + p, 100 + p + n))))
    meta = SimpleNamespace(width=64, fill=lambda spec, input_ids=None: fills.append((spec, input_ids)))
    run = SimpleNamespace(clock={}, lb_sender=object(), episode=7, _meta=meta, _meta_wide=meta, _finite_done=set())
    fb = SimpleNamespace(input_ids=torch.arange(1000, 1000 + 6 * N), out_cache_loc=torch.zeros(1, dtype=torch.int64))

    def rows_of(b):
        return torch.cat([torch.arange(int(s.pos0), int(s.pos0) + int(s.length)) for s in b.segs if int(s.req) >= 0])

    ns = SimpleNamespace(pb=SimpleNamespace(blocks=blocks, pass_no=1), run=run, segs=[("5090", 0, 2), ("v100b", 2, 3)],
                         stage_fn=EX._real_stage if stage is None else stage, mr=None, fb=fb, wide_any=True, pad_in=0, n=2,
                         order=SimpleNamespace(width=W, max_reqs=1), slot_of={0: 9}, pools=pools, _rows_of=rows_of, _blk_cache={})
    ns._remote = lambda si: si > 0
    ns._host_wide = lambda: wide
    for name in ("_spec_ahead", "_layerwise_applies"):
        setattr(ns, name, types.MethodType(getattr(EX._PassRunner, name), ns))
    monkeypatch.delenv(EX.NOSYNC_ENV, raising=False)
    monkeypatch.delenv(EX.SPEC_AHEAD_ENV, raising=False)
    monkeypatch.setattr(M, "run_stage", lambda mr, meta, l0, l1, x, **k: torch.zeros(int(sum(len(s.locs) for s in [fills[-1][0]])), 2))
    monkeypatch.setattr(EX, "_aux_sink", lambda *a: contextlib.nullcontext())
    monkeypatch.setattr(SD, "stage_sender_scope", lambda s: contextlib.nullcontext())
    monkeypatch.setattr(M, "finite_probe_on", lambda: False)
    return ns, pieces, log, fills


def _piece(ns, piece, wide, layers=2):
    for wb, _parts in EX.wide_calls(list(piece), wide):
        for l in range(layers):
            EX._real_stage(None, ns.fb, wb, l, l + 1, None if l == 0 else torch.zeros(int(wb.rows), 2), l == 0, ns)


def test_317_every_pieces_id_read_is_made_before_the_first_hand_over(monkeypatch):
    ns, pieces, log, fills = _world(monkeypatch)
    assert ns._spec_ahead(pieces) == 2 and log == ["read", "read"]     # one wide call a piece: both read NOW
    _piece(ns, pieces[0], 3)
    log.append("hand-over of piece 0 queued")
    _piece(ns, pieces[1], 3)                                           # Z1D83: this piece's read stood 1.9 s behind that hand-over
    assert log == ["read", "read", "hand-over of piece 0 queued"]
    assert len(fills) == 4
    assert fills[0][0].locs == tuple(range(100, 112)) and fills[0][1].tolist() == list(range(1000, 1012))
    assert fills[2][0].locs == tuple(range(112, 124)) and fills[2][1].tolist() == list(range(1012, 1024))     # the values of before
    assert fills[2][0] is fills[3][0]                                  # the cache of (101): one spec for the piece's layers
    c = ns.run.clock
    assert c["idread_n"] == 2 and c["idread_ahead"] == 2 and c["idread_ms"] >= 0.0 and c["idread_max"] <= c["idread_ms"] + 1e-9


def test_317_the_values_are_those_of_a_read_at_the_pieces_first_layer(monkeypatch):
    ns, pieces, _log, fills = _world(monkeypatch)
    ns._spec_ahead(pieces)
    _piece(ns, pieces[1], 3, layers=1)
    ahead = (fills[-1][0].locs, fills[-1][1].tolist())
    ns2, pieces2, log2, fills2 = _world(monkeypatch)
    monkeypatch.setenv(EX.SPEC_AHEAD_ENV, "0")
    assert ns2._spec_ahead(pieces2) == 0 and log2 == []                # the switch: nothing read ahead
    _piece(ns2, pieces2[1], 3, layers=1)
    assert log2 == ["read"] and (fills2[-1][0].locs, fills2[-1][1].tolist()) == ahead


def test_317_a_call_the_read_ahead_did_not_see_reads_at_its_first_layer(monkeypatch):
    ns, pieces, log, _fills = _world(monkeypatch, wide=3)
    assert ns._spec_ahead(pieces) == 2
    log.clear()
    _piece(ns, pieces[1], 1, layers=2)                                 # (117): the width changed since -- three calls of one block
    assert log == ["read", "read", "read"]                             # as before: once a call, at its first layer


def test_317_nothing_is_read_ahead_for_a_toy_stage_or_without_the_cache(monkeypatch):
    ns, pieces, log, _f = _world(monkeypatch, stage=lambda *a: None)
    assert ns._spec_ahead(pieces) == 0 and log == []
    ns, pieces, log, _f = _world(monkeypatch)
    monkeypatch.setenv(EX.NOSYNC_ENV, "0")                             # (101) off: a read per call, nothing kept
    assert ns._spec_ahead(pieces) == 0 and log == []


def test_317_a_read_ahead_that_fails_is_named_once_and_the_pass_goes_on(monkeypatch, caplog):
    ns, pieces, _log, _f = _world(monkeypatch)
    ns.pools.locs = lambda *a: (_ for _ in ()).throw(RuntimeError("no table"))
    with caplog.at_level(logging.INFO):
        assert ns._spec_ahead(pieces) == 0 and ns._spec_ahead(pieces) == 0
    said = [r.getMessage() for r in caplog.records if "SPEC-AHEAD not made" in r.getMessage()]
    assert len(said) == 1 and "RuntimeError: no table" in said[0]


class _Ev:
    def __init__(self, t, done=True):
        self.t, self.done = t, done

    def query(self):
        return self.done

    def elapsed_time(self, other):
        return other.t - self.t


def test_317_the_marks_line_says_what_stood_in_the_compute_stream_between_two_pieces():
    run = SimpleNamespace(_ho_marks=[(_Ev(0.0), _Ev(1500.0), 30.0)], _ho_gaps=[(_Ev(0.0), _Ev(1490.0)), (_Ev(10.0), _Ev(12.0)), (_Ev(0.0), _Ev(9.0, done=False))],
                          clock={"idread_n": 8, "idread_ahead": 8, "idread_ms": 12.4, "idread_max": 4.0})
    line = EX.handover_marks_line(run)
    assert line.startswith("hand-overs=1 through_ms sum=1500 max=1500 host_ms sum=30 max=30 unread=0 | compute stream between two pieces: ")
    assert "n=2 ms sum=1492 max=1490" in line and "id reads=8 (ahead 8) thread ms sum=12 max=4" in line
    assert EX.piece_start_text(SimpleNamespace(clock={})) == "" and EX.piece_start_text(SimpleNamespace()) == ""


def test_317_the_streams_line_is_said_once_and_names_one_handle_for_both(caplog):
    run = SimpleNamespace(episode=3)
    with caplog.at_level(logging.INFO):
        EX._handover_streams_say(run, SimpleNamespace(cuda_stream=0x30420C40), SimpleNamespace(cuda_stream=0x30420C40))
        EX._handover_streams_say(run, SimpleNamespace(cuda_stream=1), SimpleNamespace(cuda_stream=2))
    said = [r.getMessage() for r in caplog.records if "HANDOVER STREAMS" in r.getMessage()]
    assert len(said) == 1 and "compute handle=0x30420c40 hand-over handle=0x30420c40 same=true own=False" in said[0]
    run2 = SimpleNamespace(episode=4)
    with caplog.at_level(logging.INFO):
        EX._handover_streams_say(run2, SimpleNamespace(cuda_stream=0), SimpleNamespace(cuda_stream=0))      # the CPU / the legacy stream: no claim
    assert "same=false" in [r.getMessage() for r in caplog.records if "HANDOVER STREAMS" in r.getMessage()][-1]


def test_317_a_named_stream_is_the_processes_one_and_never_the_pool(monkeypatch):
    made, pool = [], []
    monkeypatch.setattr(DO, "_NAMED_STREAMS", {})
    monkeypatch.setattr(DO, "own_stream", lambda device, **k: made.append(str(device)) or SimpleNamespace(cuda_stream=100 + len(made)))
    monkeypatch.setattr(torch.cuda, "Stream", lambda device=None, **k: pool.append(str(device)) or SimpleNamespace(cuda_stream=7))
    monkeypatch.delenv(DO.PF2B_OWN_STREAMS_ENV, raising=False)
    dev = torch.device("cuda:0")
    a, b, c = DO.pf2b_stream(dev, "pf2b-handover"), DO.pf2b_stream(dev, "pf2b-handover"), DO.pf2b_stream(dev, "pf2b-copy")
    assert a is b and a is not c and DO.stream_handle(a) != DO.stream_handle(c) and made == ["cuda:0", "cuda:0"] and pool == []
    assert DO.pf2b_stream(torch.device("cuda:1"), "pf2b-handover") is not a          # a card's own
    monkeypatch.setenv(DO.PF2B_OWN_STREAMS_ENV, "0")                                 # the switch: a pool stream, as before
    assert DO.stream_handle(DO.pf2b_stream(dev, "pf2b-handover")) == 7 and pool == ["cuda:0"]
    assert DO.stream_handle(None) == 0 and DO.stream_handle(SimpleNamespace(cuda_stream=None)) == 0


def test_317_the_5090s_copy_streams_are_named_streams(monkeypatch):
    asked = []
    monkeypatch.setattr(DO, "pf2b_stream", lambda device, name: asked.append((str(device), name)) or SimpleNamespace(cuda_stream=len(asked)))
    w = SimpleNamespace(device=torch.device("cuda:0"), _cstream=None, _dstream=None)
    cs, ds = LB.FormWave._copy_stream(w), LB.FormWave._dep_stream(w)
    assert asked == [("cuda:0", "pf2b-copy"), ("cuda:0", "pf2b-dep")] and cs is not ds
    assert LB.FormWave._copy_stream(w) is cs and LB.FormWave._dep_stream(w) is ds and len(asked) == 2      # kept by the wave
    assert LB.FormWave._copy_stream(SimpleNamespace(device=torch.device("cpu"), _cstream=None)) is None


def test_317_the_piece_start_mark_needs_a_hand_over_before_it(monkeypatch):
    run = SimpleNamespace(_ho_last_c=None)
    EX._piece_start_mark(run)                                          # a pass's first piece: nothing to measure against
    assert getattr(run, "_ho_gaps", None) is None
