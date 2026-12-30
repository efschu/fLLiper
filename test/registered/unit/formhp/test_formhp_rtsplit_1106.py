# SPDX-License-Identifier: Apache-2.0
"""formhp-rtsplit-1106 FORMHP-RTSPLIT (plan-1106 P2 measurement): the five instants of a prefill window per partner seat, joined on the side
thread, a line every 20 s and FEATURE-EFFECT pf-rt-split.

Pinned here (CPU only, one file, plain pytest, never -n):

  * the board: a host creates the file, a peer stamper attaches and writes wake / send / flag + the tag LAST; a record without its tag
    (a half-written one) or with another round's tag is never joined;
  * the join: put / land / launch / gpu / slack are the differences of the stamps, in ms; a negative land is clamped and counted;
  * every partner seat of the group is carried (the 5-card form: seats 0..3), a seat without peer stamps is named UNPAIRED;
  * only SMALL passes (tokens <= small_rows) and one-chunk windows enter the statistics;
  * rt_share_ms = sum over windows of max over seats (land + launch) + the host's read, observed on FEATURE-EFFECT pf-rt-split;
  * the line has the ON/summary fields; a MUTANT that drops the join, the tag or a hook site turns the check red (the line may not go
    missing silently on the new path);
  * section 3c: the module reads no device (no torch, no sync / item / cpu), the hooks sit in prefill-window code only;
  * the standard instruments are still written: FORMHP-PFBAL carries rt_priced_ms (stored on ``PfBal.last``), the knob off creates no file.
"""

from __future__ import annotations

import os
import re

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.srt import formhp_rtsplit as RS
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

MS = 1_000_000
_TAG = RS.tag_of      # the real tag function, captured before a mutant replaces it


@pytest.fixture()
def board(tmp_path):
    p = str(tmp_path / "rts")
    b = RS.Board.create(p)
    yield b
    b.close()


def _host(board, **kw):
    lines = []
    h = RS.HostSide(board, emit=lines.append, fe_on=False, **kw)
    h.lines_out = lines
    return h


def _peer_write(board, seat, rnd, layer, wake, send, flag, rows=212, n_chunks=1, tag=True):
    """What PeerStamper does, with chosen instants (ns)."""
    i = board.base(rnd, seat, layer)
    a = board.a
    a[i + RS.W_TAG] = 0
    a[i + RS.W_WAKE], a[i + RS.W_SEND], a[i + RS.W_FLAG] = wake, send, flag
    a[i + RS.W_ROWS], a[i + RS.W_NCH] = rows, n_chunks
    if tag:
        a[i + RS.W_TAG] = _TAG(rnd, layer)


def _window(h, rnd, layer, seats, *, put=(1_000 * MS, 1_001 * MS), c0=1_010 * MS, c1=1_012 * MS, read=0.5, n_chunks=1, rows=212):
    for s in seats:
        h._puts[(rnd, layer, s)] = [put[0], put[1]]
    h.window_end(rnd, layer, rows, n_chunks, seats, c0, c1, 0.0, read)


def _full_round(h, board, rnd=5, tokens=212, seats=(0, 1), layers=3, n_chunks=1, skip_peer=()):
    for layer in range(layers):
        base = layer * 100 * MS
        for s in seats:
            if s in skip_peer:
                continue
            # put 1000..1001 ms, wake +0.6, send +1.8 (launch 1.2), flag +3.0 (gpu 1.2); host collects at 1010 (slack = 1010 - 1004.8)
            _peer_write(board, s, rnd, layer, base + 1_001 * MS + int(0.6 * MS), base + 1_001 * MS + int(1.8 * MS),
                        base + 1_001 * MS + int(3.0 * MS) + s * MS // 2)
        _window(h, rnd, layer, list(seats), put=(base + 1_000 * MS, base + 1_001 * MS), c0=base + 1_010 * MS, c1=base + 1_012 * MS,
                n_chunks=n_chunks, rows=tokens)
    h.round_end(rnd, tokens, 97.0, side_alive=True)


def test_board_roundtrip_and_stamper(tmp_path):
    p = RS.path_for("k1", str(tmp_path))
    b = RS.Board.create(p)
    st = RS.PeerStamper("some-share-path", 0, str(tmp_path))
    assert st.path != p                      # another key
    st = RS.PeerStamper.__new__(RS.PeerStamper)
    RS.PeerStamper.__init__(st, "", 1, str(tmp_path))
    st.path = p
    st.begin(7, 2)
    st.sent(7, 2)
    st.done(7, 2, 212, 1)
    i = b.base(7, 1, 2)
    assert int(b.a[i + RS.W_TAG]) == _TAG(7, 2)
    assert 0 < int(b.a[i + RS.W_WAKE]) <= int(b.a[i + RS.W_SEND]) <= int(b.a[i + RS.W_FLAG])
    assert int(b.a[i + RS.W_ROWS]) == 212 and int(b.a[i + RS.W_NCH]) == 1
    b.close()
    assert RS.Board.attach(p) is None        # the host removed it at exit; an absent file attaches nothing


def test_join_components_and_rt_share(board):
    h = _host(board)
    _full_round(h, board, seats=(0, 1), layers=3)
    h.process(min_age_s=0.0)
    d0, d1 = h.acc.seat[0], h.acc.seat[1]
    assert d0["put"] == [pytest.approx(1.0)] * 3
    assert d0["land"] == [pytest.approx(0.6)] * 3 and d0["launch"] == [pytest.approx(1.2)] * 3 and d0["gpu"] == [pytest.approx(1.2)] * 3
    assert d1["gpu"] == [pytest.approx(1.7)] * 3                   # seat 1 flagged 0.5 ms later
    assert d0["slack"][0] == pytest.approx(1010 - 1004.0)          # collect begin - flag (1001 + 3.0)
    assert h.acc.cnt[0]["paired"] == 3 and h.acc.cnt[0]["early"] == 3
    # rt_share per window = max(land + launch) = 1.8, + read 0.5 -> 3 windows
    assert h.acc.share == [pytest.approx(3 * (1.8 + 0.5))]
    assert h.acc.small_passes == 1 and h.acc.large_passes == 0


def test_every_partner_seat_is_carried_and_an_unstamped_seat_is_named(board):
    h = _host(board, log_every_s=0.0)
    _full_round(h, board, seats=(0, 1, 2, 3), skip_peer=(3,), layers=2)   # the 5-card form: 2 x 3080 + 2 x V100 = seats 0..3
    h.process(min_age_s=0.0, now=1e9)
    line = h.lines_out[-1]
    for s in (0, 1, 2):
        assert re.search(rf"seat{s}=n:2,", line), line
    assert "seat3=UNPAIRED(n=2," in line
    assert "rt_share_ms=p50:" in line and "soll<=" in line and "rt_priced_ms p50 97.00" in line
    assert line.startswith(RS.MARK)


def test_stale_or_half_written_record_is_not_joined(board):
    h = _host(board)
    # another round's record (round 4) in the slot of round 5's ring position is a different slot (DEPTH 4): write round 1 into round 5's slot
    _peer_write(board, 0, 1, 0, 1_001 * MS, 1_002 * MS, 1_003 * MS)
    _window(h, 5, 0, [0])
    # and a record whose tag was never written (the peer died between the stamps)
    _peer_write(board, 1, 5, 1, 1_001 * MS, 1_002 * MS, 1_003 * MS, tag=False)
    _window(h, 5, 1, [1])
    h.round_end(5, 212, 0.0, side_alive=True)
    h.process(0.0)
    assert h.acc.cnt[0]["unpaired"] == 1 and h.acc.cnt[0]["paired"] == 0
    assert h.acc.cnt[1]["unpaired"] == 1 and h.acc.cnt[1]["paired"] == 0
    assert "land" not in h.acc.seat[0]


def test_only_small_passes_and_one_chunk_windows_count(board):
    h = _host(board, small=1024)
    _full_round(h, board, rnd=6, tokens=4096, seats=(0,), layers=2)     # a large pass
    _full_round(h, board, rnd=7, tokens=212, seats=(0,), layers=2, n_chunks=2)   # multi-chunk windows
    h.process(0.0)
    assert h.acc.large_passes == 1 and h.acc.small_passes == 0 and h.acc.multi_windows == 2
    assert h.acc.cnt == {}                                               # no seat statistics from either


def test_negative_land_is_clamped_and_counted(board):
    h = _host(board)
    _peer_write(board, 0, 5, 0, 1_000 * MS + 100, 1_002 * MS, 1_004 * MS)   # woke before the host's put call returned
    _window(h, 5, 0, [0], put=(999 * MS, 1_001 * MS))
    h.round_end(5, 212, 0.0, side_alive=True)
    h.process(0.0)
    assert h.acc.cnt[0]["neg_land"] == 1 and h.acc.seat[0]["land"] == [0.0]


def test_late_partial_is_slack_negative(board):
    h = _host(board)
    _peer_write(board, 0, 5, 0, 1_001 * MS, 1_002 * MS, 1_020 * MS)       # the flag comes after the host began collecting at 1010
    _window(h, 5, 0, [0], c0=1_010 * MS, c1=1_021 * MS)
    h.round_end(5, 212, 0.0, side_alive=True)
    h.process(0.0)
    assert h.acc.seat[0]["slack"] == [pytest.approx(-10.0)] and h.acc.cnt[0]["late"] == 1


def test_fe_feature_is_observed(board):
    from flliper.srt import feature_effect as fe

    fe.reset_for_tests()
    h = RS.HostSide(board, emit=lambda l: None, fe_on=True)
    _full_round(h, board, seats=(0, 1), layers=2)
    h.process(0.0)
    f = fe._FEATURES.get(RS.FE_NAME)
    assert f is not None and "rt_share_ms" in f.hyp.metric
    with fe._LOCK:
        fe._merge_locked()
    assert f.samples.get("metric") == [pytest.approx(2 * (1.8 + 0.5))]
    fe.reset_for_tests()


# ---- the mutants and the sites --------------------------------------------------------------------------------------------------
def _line_ok(h):
    return bool(h.lines_out) and "rt_share_ms=p50:" in h.lines_out[-1] and "seat0=n:" in h.lines_out[-1]


def _run(board, h):
    _full_round(h, board, seats=(0, 1), layers=2)
    h.process(min_age_s=0.0, now=1e9)


def test_the_line_is_written_on_the_new_path(board):
    h = _host(board, log_every_s=0.0)
    _run(board, h)
    assert _line_ok(h)


def test_mutant_line_missing_is_red(board, monkeypatch):
    monkeypatch.setattr(RS.HostSide, "_summarize", lambda self, w: None)
    h = _host(board, log_every_s=0.0)
    _run(board, h)
    assert not _line_ok(h)


def test_mutant_tag_never_written_is_red(board, monkeypatch):
    real = RS.tag_of
    monkeypatch.setattr(RS, "tag_of", lambda r, l: real(r, l) + 1)    # the host joins against another tag
    h = _host(board, log_every_s=0.0)
    _run(board, h)
    assert not _line_ok(h)


def test_mutant_join_dropped_is_red(board, monkeypatch):
    monkeypatch.setattr(RS.HostSide, "_join", lambda self, ent: None)
    h = _host(board, log_every_s=0.0)
    _run(board, h)
    assert not _line_ok(h)


WF = os.path.join(os.path.dirname(RS.__file__), "formhp_worker_forward.py")
SITES = ("rts.put_begin(round_no, layer, rts_seat[peer])", "rts.put_end(round_no, layer, rts_seat[peer])", "rts.window_end(",
         "rts_c[0] = time.perf_counter_ns()", "_rts_r.round_end(", "rts = self._rts_host(self.peer_cold)", "rts.begin(round_no, layer)",
         "rts.sent(round_no, layer)", "rts.done(round_no, layer, rows, n_chunks)", "_rts.put_begin(sp.round_no, sp.layer")


def _sites_missing(src):
    return [s for s in SITES if s not in src]


def test_hook_sites_present_and_mutant_is_red():
    src = open(WF).read()
    assert _sites_missing(src) == []
    for s in SITES:                                      # a hook removed anywhere -> the check names it
        assert _sites_missing(src.replace(s, "# gone")) == [s]


def test_hooks_sit_in_prefill_window_code_only():
    src = open(WF).read()
    # the peer stamper is asked only for a prefill window (more chunks than one or more rows than a decode window)
    m = re.search(r"def _rts_peer\(.*?return r\n", src, re.S)
    assert m and "if not (g.is_prefill_window(rows, n_chunks)):\n            return None" in m.group(0)      # one rule for every place that asks (formhp_exchange)
    # the round end stays on the prefill clock path (the same block as PREFILLCLOCK's end_window), not in a decode round
    i = src.index("_rts_r = getattr(self, \"_rts\", None)")
    assert "pclk.end_window(times" in src[i - 3000:i]


def test_module_reads_no_device_section_3c():
    src = open(RS.__file__).read()
    code = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith("#"))
    for bad in ("import torch", "synchronize", ".item(", ".cpu(", "cuda."):
        assert bad not in code.split('"""', 2)[-1], bad


def test_knob_off_makes_no_file_and_no_recorder(tmp_path, monkeypatch):
    monkeypatch.setattr(RS, "DIR", str(tmp_path))
    monkeypatch.setenv("FLLIPER_FORMHP_RTSPLIT", "0")
    RS.reset_for_tests()
    assert RS.host("x") is None
    assert list(tmp_path.iterdir()) == []
    assert RS.PeerStamper.open("x", 0) is None
    RS.reset_for_tests()
    monkeypatch.delenv("FLLIPER_FORMHP_RTSPLIT")
    h = RS.host("x")
    assert h is not None and len(list(tmp_path.iterdir())) == 1
    h.board.close()
    RS.reset_for_tests()


def test_pfbal_stores_the_priced_rt_for_the_line():
    """The standard FORMHP-PFBAL instrument still writes rt_priced_ms and now keeps it for FORMHP-RTSPLIT."""
    from flliper.srt.layers.moe import formhp_peer_cold as PC
    from flliper.srt.layers.moe import formhp_pfbal as PB

    lines = []
    bal = PB.PfBal(cuda=False, emit=lines.append, rt_on=True, copy_mode="stall", dense_overlap=0.0, hostside=False)
    tab = PC.RateModel().table()
    tab[:, PC.ST_M_N] = 0.0
    T = 256
    tm = bal.terms(tab, T, None, rt_T=2.0)
    split, fin = PB.waterfill(list(range(300)), tm.fixed, tm.cost, [1 << 30, 500, 500])
    for layer in range(4):
        bal.window(layer, 0.0, 0.010, 0.010, fin, tm.rt, tm)
    counts = {"host": len(split[0]), "peer1": len(split[1]), "peer2": len(split[2])}
    line = bal.end_round(round_no=1, tokens=T, wall_ms=100.0, mode="routed", split=counts, resident={"host": 16, "peer1": 140, "peer2": 140},
                         host_meas_ms=10.0, host_ingress_ms=1.0, rates=tab, blob_bytes=1 << 20, peers_cold_room=0)
    m = re.search(r"rt_priced_ms=([\d.]+)", line)
    assert m and float(m.group(1)) == pytest.approx(bal.last["rt_priced_ms"], abs=0.06) and bal.last["rt_priced_ms"] == pytest.approx(8.0)


# ---- the rig: host and peer hooks end to end (WP11 rig: peers served in threads of this process) --------------------------------
@pytest.fixture
def rig_factory():
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    import test_formhp_worker_forward_wp11 as wp11

    rigs = []

    def make(**kw):
        r = wp11.Rig(**kw)
        rigs.append(r)
        return r

    yield make
    for r in rigs:
        r.stop.set()
        for t in r.threads:
            t.join(10.0)


def test_rig_prefill_pairs_host_and_peer_stamps(rig_factory, tmp_path, monkeypatch):
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    import test_formhp_peercold_1026 as pcold
    from flliper.srt.layers.moe import formhp_pfbal as PB

    monkeypatch.setattr(RS, "DIR", str(tmp_path))
    RS.reset_for_tests()
    rig = rig_factory()
    pcold._wire(rig)
    rig.host.prefillclock.emit = lambda line: None
    rig.host.peer_cold.bal = PB.PfBal(cuda=False, emit=lambda l: None, rt_on=True, copy_mode="serial", dense_overlap=0.0)
    rig.forward(12)
    rig.close()
    h = RS._HOST["obj"]
    assert h is not None, "the host window never asked for its recorder"
    h.process(min_age_s=0.0)
    # the rig's prefill windows are multi-chunk (counted, kept out of the small-pass statistics) -- the PEERS' hooks still ran: tagged records
    tags = h.board.a[RS.HDR:][:: RS.REC]
    seats_stamped = {(k // RS.LAYERS) % RS.SEATS for k in range(len(tags)) if int(tags[k]) != 0}
    assert h.rounds_joined == 1 and h.acc.windows > 0 and h.acc.multi_windows == h.acc.windows
    assert len(seats_stamped) == 2, seats_stamped      # both 3080 seats of the rig wrote wake / send / flag
    h.board.close()
    RS.reset_for_tests()


# ---- review of section 86 (86-1 / 86-2 / 86-3) -------------------------------------------------------------------------------------
RTS_SITE = "rts = self._rts_host(self.peer_cold) if (plan.n_chunks > 0 and g.is_prefill_window(T, plan.n_chunks)) else None"


def test_86_1_the_host_stamps_prefill_windows_only_and_a_mutant_is_named():
    src = open(WF).read()
    assert RTS_SITE in src
    mutant = src.replace(RTS_SITE, "rts = self._rts_host(self.peer_cold) if plan.n_chunks > 0 else None")
    assert RTS_SITE not in mutant            # an eager decode window would be stamped and its record joined with the next prefill


def test_86_1_layer_0_of_a_new_round_drops_windows_nobody_collected(board):
    h = _host(board)
    _window(h, 4, 3, [0])                    # a window of a round that never closed
    assert len(h._wins) == 1
    h.put_begin(5, 0, 0)                     # layer 0 of the next round
    assert h._wins == [] and h._puts == {(5, 0, 0): h._puts[(5, 0, 0)]}


def test_86_2_a_record_torn_or_overwritten_after_the_snapshot_is_unpaired(board, monkeypatch):
    h = _host(board)
    _peer_write(board, 0, 5, 0, 1_001 * MS, 1_002 * MS, 1_003 * MS)
    _window(h, 5, 0, [0])
    h.round_end(5, 212, 0.0, side_alive=True)
    monkeypatch.setattr(board, "tag_live", lambda r, s, l: 0)        # the slot was rewritten (or the peer is mid-write) after the snapshot copy
    h.process(0.0)
    assert h.acc.cnt[0]["unpaired"] == 1 and h.acc.cnt[0]["paired"] == 0
    assert RS.DEPTH >= 16


def test_86_3_recreating_the_board_does_not_truncate_a_mapping_a_peer_holds(tmp_path):
    p = str(tmp_path / "rts")
    b1 = RS.Board.create(p)
    b1.a[RS.HDR] = 7
    peer = RS.Board.attach(p)
    assert peer is not None
    b2 = RS.Board.create(p)                  # same path, a fresh boot of the host: no O_TRUNC (a mapping beyond EOF would SIGBUS the peer)
    assert int(peer.a[RS.HDR]) == 0 and int(b2.a[0]) == RS.MAGIC and int(peer.a[0]) == RS.MAGIC   # zeroed, magic last, the old mapping still readable
    b2.close()


def test_a_large_passes_stamps_say_what_was_the_peers_own_time(board, caplog):
    """nemochonk-422b-1223 (nacht29): the peers' stamps of a large pass were written and dropped; the split took the 5090's overload for theirs."""
    import logging

    h = _host(board, small=1024)
    _peer_write(board, 0, 6, 0, 1_005 * MS, 1_010 * MS, 1_040 * MS)
    _window(h, 6, 0, [0], put=(1_000 * MS, 1_002 * MS), c0=1_020 * MS, c1=1_041 * MS)
    h.round_end(6, 4096, 0.0, side_alive=True)
    with caplog.at_level(logging.INFO, logger=RS.logger.name):
        h.process(0.0)
        assert {k[1]: v for k, v in h.acc.large.items()} == {"put": [2.0], "land": [3.0], "work": [35.0], "slack": [-20.0]} and h.acc.cnt == {}
        h._summarize(20.0)
    assert "RTSPLIT-LARGE passes=1 seat0=n:1,put:2.00,land:3.00,work:35.00,slack:-20.00" in caplog.text
