"""formhp-tuisignal-1109 (package S): the minimal server signal for the server TUI -- no new Python tick, no
new work in the round path.

  S1  statusseite merged (tests: test_formhp_statusseite_1109.py, updated for layout v2)
  S2  * the composition generation ``gen`` in every round record (record word 15, upper half; ONE plain load in the engine's put_status; 0 for a
        COMMAND round and for a v1 page) -- production writer test + a MUTANT build (gen not written) that must read 0;
      * the seat block (Zeile -> Anfrage) in the page header @320 / @640: field values, rows > 8, hex / non-hex rid, limit None, two alternating
        slots (a composition composed AHEAD of the engine stays readable), seqlock (an odd cseq is never returned), a writer that dies mid-block,
        the FEATURE-EFFECT line once, never raises, no page -> False;
      * the layout: the seat slots overlap none of the existing header fields / engine block / prefill block, and stay inside the header;
      * the TUI's mapping contract (``StatusPageReader.rows_for`` / ``acc_gen``): a record's acc[] maps through the gen of the round it belongs to,
        also on the first record after a switch;
      * the two call sites (RUN start, switch compose) are the only callers, sit after the start / the gen, and not in a round function.
  S3  ``rid_rows=`` on the PFGAP line: present, at most 8 entries, sum == ``rows=``, the rest in ``rid_rows_rest=``, unknown length "-".
  S4  (test_formhp_req_done_line_1108.py) FORMHP-REQ-DONE merged, REQ-LIVE absent.
"""

from __future__ import annotations

import ast
import ctypes
import logging
import os
import re
import shutil
import struct
import subprocess
import tempfile
import threading
import types

import pytest

torch = pytest.importorskip("torch")

from flliper.srt import formhp_pfgap as G  # noqa: E402
from flliper.srt import formhp_statuspage as sp  # noqa: E402
from flliper.srt import formhp_statuspage_reader as R  # noqa: E402
from flliper.srt.speculative import formhp_round_loop as rl  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=60, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001 -- bare checkout
    pass

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
PY = os.path.join(ROOT, "python", "flliper")
CSRC = os.path.join(PY, "srt", "layers", "moe", "formhp_csrc")

SLOT, RING_N, OFF_TOK, OFF_COMMIT, OFF_NSL = 320, 8, 64, 192, 256


@pytest.fixture(scope="module")
def L():
    return rl.lib()


@pytest.fixture(autouse=True)
def _fresh(monkeypatch, tmp_path):
    monkeypatch.setenv("FLLIPER_FORMHP_SHM_DIR", str(tmp_path))
    monkeypatch.delenv("FLLIPER_FORMHP_STATUSPAGE", raising=False)
    sp.reset_for_tests()
    yield
    sp.reset_for_tests()


class FakeRing:
    def __init__(self):
        self.buf = (ctypes.c_uint8 * (SLOT * RING_N))()
        self.host = ctypes.addressof(self.buf)
        self.slot_bytes, self.ring, self.off_commit = SLOT, RING_N, OFF_COMMIT
        for s in range(RING_N):
            for r in range(8):
                struct.pack_into("<i", self.buf, s * SLOT + OFF_COMMIT + 4 * r, self.commit(s, r))

    @staticmethod
    def commit(slot, row):
        return 1 + (slot * 3 + row) % 9

    def seq_op(self):
        return rl.Op(rl.OP_STAGE64, a=self.host, b=1, flags=rl.F_RING_A | rl.F_ROUND_VALUE, ring_stride=SLOT, user=RING_N, name="fake.seq")


def make_engine(L, ring=RING_N):
    return rl.Engine(rl.HostSimDriver(), ring=ring, L=L)


def reader():
    pages = R.find_pages(os.environ["FLLIPER_FORMHP_SHM_DIR"])
    assert len(pages) == 1, pages
    return R.StatusPageReader(pages[0])


def fake_req(rid, prompt=100, out=3, limit=256, cached=64):
    return types.SimpleNamespace(rid=rid, origin_input_ids=[1] * prompt, output_ids=[2] * out,
                                 sampling_params=types.SimpleNamespace(max_new_tokens=limit), cached_tokens=cached)


# ---------------------------------------------------------------------------------------------------------------------------------
# S2 layout: the seat slots overlap nothing
# ---------------------------------------------------------------------------------------------------------------------------------
def _defines():
    hdr = open(os.path.join(CSRC, "formhp_statuspage.h")).read()
    out = {}
    for name, val in re.findall(r"#define (FHPSP_[A-Z_0-9]+) (\d+)u?\b", hdr):
        out[name] = int(val)
    return out


def test_header_regions_do_not_overlap_and_c_header_equals_reader():
    d = _defines()
    assert d["FHPSP_VERSION"] == R.VERSION == 2 and R.SUPPORTED_VERSIONS == (1, 2)
    for c_name, r_val in (("FHPSP_OFF_SEATS", R.OFF_SEATS), ("FHPSP_SEAT_STRIDE", R.SEAT_STRIDE), ("FHPSP_SEAT_SLOTS", R.SEAT_SLOTS),
                          ("FHPSP_SEAT_ROWS", R.SEAT_ROWS), ("FHPSP_SEAT_ENTRY", R.SEAT_ENTRY), ("FHPSP_SEAT_HDR", R.SEAT_HDR)):
        assert d[c_name] == r_val, c_name
    assert R.SEAT_BYTES == R.SEAT_HDR + R.SEAT_ROWS * R.SEAT_ENTRY == 288 <= R.SEAT_STRIDE
    # every region of the header: [start, end)
    regions = {
        "fixed header fields": (0, 88),
        "engine block": (R.OFF_ENGINE, R.OFF_ENGINE + 12 * 8),
        "prefill block (reserved: pseq .. t_end_ns)": (R.OFF_PREFILL, R.OFF_PREFILL + 64),
    }
    for k in range(R.SEAT_SLOTS):
        regions[f"seat slot {k}"] = (R.OFF_SEATS + k * R.SEAT_STRIDE, R.OFF_SEATS + k * R.SEAT_STRIDE + R.SEAT_BYTES)
    items = sorted(regions.items(), key=lambda kv: kv[1])
    for (na, (a0, a1)), (nb, (b0, b1)) in zip(items, items[1:]):
        assert a1 <= b0, f"{na} [{a0},{a1}) overlaps {nb} [{b0},{b1})"
    assert items[-1][1][1] <= R.HDR
    # @320 is the entwurf's seat block (cseq @320, gen @328, t_ns @336, rows @344, first entry @352)
    assert R.OFF_SEATS == 320 and R.OFF_SEATS + R.SEAT_HDR == 352


def test_seat_writes_touch_only_their_slots(tmp_path, L):
    """Everything outside the two seat slots is bit-identical after seat blocks were written (no stray store into the header fields, the engine
    block, the prefill block or the ring)."""
    eng = make_engine(L)
    try:
        page = sp._PAGE
        before = bytes(page.mm[:])
        assert sp.put_seats(11, [fake_req("ab" * 8)])
        assert sp.put_seats(12, [fake_req("cd" * 8)])
        after = bytes(page.mm[:])
        s0, s1 = R.OFF_SEATS, R.OFF_SEATS + R.SEAT_STRIDE
        for a, b in ((0, s0), (s0 + R.SEAT_BYTES, s1), (s1 + R.SEAT_BYTES, R.TOTAL)):
            assert before[a:b] == after[a:b], (a, b)
        assert before[s0:s0 + R.SEAT_BYTES] != after[s0:s0 + R.SEAT_BYTES] and before[s1:s1 + R.SEAT_BYTES] != after[s1:s1 + R.SEAT_BYTES]
        assert after[s0 + R.SEAT_BYTES: s1] == bytes(R.SEAT_STRIDE - R.SEAT_BYTES)       # the stride padding stays zero
    finally:
        eng.close()


# ---------------------------------------------------------------------------------------------------------------------------------
# S2 gen in the round record (production writer) + mutant
# ---------------------------------------------------------------------------------------------------------------------------------
def _gate_run(L, gen, rows=3):
    """One steady-gate RUN of 5 rounds on the host-simulated engine; returns (records, reader, engine closed afterwards by the caller)."""
    eng = make_engine(L)
    ring = FakeRing()
    eng.status_ring(ring)
    g = rl.SteadyGateC()
    g.ring_host, g.slot_bytes, g.ring_n = ring.host, SLOT, RING_N
    g.off_tokens, g.off_commit, g.off_nsl = OFF_TOK, OFF_COMMIT, OFF_NSL
    g.rows, g.block, g.lag, g.n_stop = rows, 2, 1, 0
    g.gen = gen
    F = 40
    g.first_round, g.stop_round = F, F + 5
    for r in range(rl.GATE_MAX_ROWS):
        g.max_len[r] = 1 << 60
    g.reserve = 0
    prog = rl.Program(keep=[g], rows=rows, kind=rl.PK_DECODE)
    prog.add(rl.steady_gate_op(g, L))
    prog.add(ring.seq_op())
    eng.set_program(7, prog)
    eng.set_stop(F + 100)
    rd = reader()
    assert eng.submit(7, F, run=True) == 0
    assert eng.wait(10.0) is not None
    recs, _e = rd.poll()
    return eng, rd, recs


def test_run_records_carry_the_gate_generation_and_command_rounds_carry_zero(L):
    GEN = (1 << 40) | 0x1234567        # the low 32 bits travel
    eng, rd, recs = _gate_run(L, GEN)
    try:
        assert len(recs) == 6
        assert [x.gen for x in recs] == [0x1234567] * 6      # RUN rounds incl. the declined last record
        for x in recs[1:]:
            assert x.lag == 1 and x.acc_round == x.round - 1   # the gen word shares word 15 with lag: lag is untouched
        # COMMAND rounds (no gate): gen 0
        prog = rl.Program(rows=3, kind=rl.PK_DECODE)
        prog.add(rl.Op(rl.OP_NOP))
        eng.set_program(5, prog)
        assert eng.run_command(5, 70).status == rl.DONE
        recs2, _ = rd.poll()
        assert [(x.round, x.gen, x.lag) for x in recs2] == [(70, 0, 1)]
    finally:
        eng.close()


def test_mutant_gen_not_written_reads_zero_and_the_mapping_goes_red(L, tmp_path):
    """MUTANT: a library built from sources where the gen store is removed. The same scenario then yields gen 0 on every record, i.e. the
    assertions of the production test above fail and the TUI mapping (rows_for) finds no seat block."""
    work = tmp_path / "mut"
    work.mkdir()
    for f in ("formhp_round_loop.cpp", "formhp_round_loop.h", "formhp_statuspage.h"):
        shutil.copy(os.path.join(CSRC, f), work / f)
    cpp = (work / "formhp_round_loop.cpp").read_text()
    old = "(uint64_t) lag | ((uint64_t) (g != nullptr ? (uint32_t) __atomic_load_n(&g->gen, __ATOMIC_RELAXED) : 0u) << 32),"
    assert old in cpp
    (work / "formhp_round_loop.cpp").write_text(cpp.replace(old, "(uint64_t) lag,"))
    so = str(work / "libmut.so")
    cxx = os.environ.get("CXX") or shutil.which("g++")
    cmd = [cxx, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-pthread", "-fPIC", "-shared", str(work / "formhp_round_loop.cpp"), "-o", so]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    Lm = rl.lib(path=so)
    eng, rd, recs = _gate_run(Lm, 77)
    try:
        assert [x.gen for x in recs] == [0] * 6                       # the mutant: the gen never reaches the page
        assert sp.put_seats(77, [fake_req("ab" * 8)])
        assert rd.rows_for(recs[2]) is None                           # -> no mapping, the TUI test is red
    finally:
        eng.close()
    # and the production library maps the very same scenario
    sp.reset_for_tests()
    eng2, rd2, recs2 = _gate_run(L, 77)
    try:
        assert sp.put_seats(77, [fake_req("ab" * 8), fake_req("cd" * 8), fake_req("ef" * 8)])
        blk = rd2.rows_for(recs2[2])
        assert blk is not None and blk.gen == 77 and blk.rows == 3
    finally:
        eng2.close()


def test_put_status_gen_is_one_plain_load():
    """Structure: put_status gains ONE load of g->gen (relaxed atomic) and nothing else new -- the forbidden-token list of the statusseite test
    still holds, and the gen expression is in the record's last word."""
    cpp = open(os.path.join(CSRC, "formhp_round_loop.cpp")).read()
    i = cpp.index("void put_status(")
    body = cpp[i: cpp.index("// the engine block at a command's / run's begin", i)]
    code = "\n".join(line.split("//", 1)[0] for line in body.splitlines())
    assert code.count("->gen") == 1 and "__atomic_load_n(&g->gen, __ATOMIC_RELAXED)" in code
    assert "(uint64_t) lag | ((uint64_t) (g != nullptr ? (uint32_t) __atomic_load_n(&g->gen, __ATOMIC_RELAXED) : 0u) << 32)," in code


# ---------------------------------------------------------------------------------------------------------------------------------
# S2 seat block (Python writer) <-> reader
# ---------------------------------------------------------------------------------------------------------------------------------
def test_seat_block_fields_and_row_order(L, caplog):
    caplog.set_level(logging.INFO)
    eng = make_engine(L)
    try:
        rd = reader()
        assert rd.seats() == []                                     # never written: nothing (cseq 0)
        reqs = [fake_req("0123456789abcdefXYZ", prompt=181924, out=0, limit=8192, cached=181760),
                fake_req("ab7a7cd3" + "0" * 24, prompt=12, out=7, limit=None, cached=0),
                fake_req("warmup-not-hex", prompt=5, out=1, limit=0, cached=0)]
        assert sp.put_seats(9, reqs) is True
        (blk,) = rd.seats()
        assert (blk.gen, blk.rows, blk.slot) == (9, 3, 0) and blk.t_ns > 0
        a, b, c = blk.rows_list
        assert a == R.SeatRow(rid64=0x0123456789ABCDEF, prompt=181924, out0=0, limit=8192, cached=181760)
        assert b == R.SeatRow(rid64=0xAB7A7CD300000000, prompt=12, out0=7, limit=0, cached=0)   # max_new_tokens None -> 0 (default)
        assert c.rid64 == 0 and c.prompt == 5 and c.out0 == 1                                    # non-hex rid -> 0, the rest still carried
        eff = [r.getMessage() for r in caplog.records if "FEATURE-EFFECT name=statuspage-seats state=on" in r.getMessage()]
        assert len(eff) == 1                                        # once, at the first write
        assert sp.put_seats(10, reqs[:1])
        eff = [r.getMessage() for r in caplog.records if "FEATURE-EFFECT name=statuspage-seats state=on" in r.getMessage()]
        assert len(eff) == 1
    finally:
        eng.close()


def test_more_than_eight_rows_clamp_entries_but_keep_the_true_count(L):
    eng = make_engine(L)
    try:
        rd = reader()
        assert sp.put_seats(3, [fake_req(f"{i:016x}", prompt=i) for i in range(11)])
        (blk,) = rd.seats()
        assert blk.rows == 11 and len(blk.rows_list) == 8 and [r.prompt for r in blk.rows_list] == list(range(8))
    finally:
        eng.close()


def test_two_slots_alternate_so_a_composition_ahead_of_the_engine_stays_readable(L):
    eng = make_engine(L)
    try:
        rd = reader()
        sp.put_seats(5, [fake_req("a" * 16)])
        sp.put_seats(6, [fake_req("b" * 16), fake_req("c" * 16)])   # composed ahead: gen 5's rounds still run
        gens = {b.gen: b for b in rd.seats()}
        assert set(gens) == {5, 6} and gens[5].slot == 0 and gens[6].slot == 1 and gens[6].rows == 2
        sp.put_seats(7, [fake_req("d" * 16)])                      # the third composition replaces the OLDEST (5)
        assert {b.gen for b in rd.seats()} == {6, 7}
        assert [b.gen for b in rd.seats()] == [6, 7]               # newest last
    finally:
        eng.close()


def test_odd_cseq_is_never_returned_and_a_dead_writer_is_recovered(L):
    eng = make_engine(L)
    try:
        page, rd = sp._PAGE, reader()
        sp.put_seats(5, [fake_req("a" * 16)])
        struct.pack_into("<Q", page.mm, R.OFF_SEATS, 5)            # slot 0 "being written" (odd)
        assert rd.seats(tries=2) == []
        assert rd.retries >= 2
        struct.pack_into("<Q", page.mm, R.OFF_SEATS, 4)            # closed again
        assert [b.gen for b in rd.seats()] == [5]
        # the writer died after the odd mark: the next write to that slot goes odd+1 / even and the block is whole again
        struct.pack_into("<Q", page.mm, R.OFF_SEATS, 7)
        sp._SEAT["next"] = 0
        assert sp.put_seats(8, [fake_req("e" * 16)])
        (blk,) = [b for b in rd.seats() if b.gen == 8]
        assert blk.slot == 0 and struct.unpack_from("<Q", page.mm, R.OFF_SEATS)[0] % 2 == 0
    finally:
        eng.close()


def test_concurrent_reader_never_sees_a_torn_block(L):
    """The production writer against a reader loop: every block read is internally consistent (prompt == gen * 10 + row)."""
    eng = make_engine(L)
    try:
        rd = reader()
        stop = threading.Event()
        bad = []

        def write():
            g = 1
            while not stop.is_set():
                sp.put_seats(g, [fake_req(f"{g:016x}", prompt=g * 10 + i) for i in range(6)])
                g += 1

        t = threading.Thread(target=write, daemon=True)
        t.start()
        seen = 0
        for _ in range(3000):
            for b in rd.seats():
                seen += 1
                if [r.prompt for r in b.rows_list] != [b.gen * 10 + i for i in range(6)] or any(r.rid64 != b.gen for r in b.rows_list):
                    bad.append(b)
        stop.set()
        t.join(5.0)
        assert seen > 100 and not bad, (seen, bad[:2])
    finally:
        eng.close()


def test_put_seats_without_page_gen_zero_or_a_failing_request_never_raises(L, monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    assert sp.put_seats(5, [fake_req("a" * 16)]) is False          # no page yet
    eng = make_engine(L)
    try:
        assert sp.put_seats(0, [fake_req("a" * 16)]) is False      # gen 0 = COMMAND path: no composition to map
        assert sp.put_seats(None, [fake_req("a" * 16)]) is False

        class Boom:
            @property
            def rid(self):
                raise RuntimeError("rid broke")

        assert sp.put_seats(5, [Boom()]) is False                  # swallowed
        assert sp.put_seats(5, [Boom()]) is False
        warn = [r for r in caplog.records if "seat block write failed" in r.getMessage()]
        assert len(warn) == 1                                       # logged ONCE
        assert sp.put_seats(5, [fake_req("a" * 16)]) is True       # and the page still works
    finally:
        eng.close()
    assert sp.put_seats(5, [fake_req("a" * 16)]) is False          # engine closed: the page is released
    monkeypatch.setenv("FLLIPER_FORMHP_STATUSPAGE", "0")
    sp.reset_for_tests()
    eng = make_engine(L)
    try:
        assert eng.status_path is None and sp.put_seats(5, [fake_req("a" * 16)]) is False
    finally:
        eng.close()


def test_v1_page_is_still_readable_and_has_no_seats(tmp_path):
    page = sp.Page(str(tmp_path), 0)
    raw = bytearray(open(page.path, "rb").read())
    struct.pack_into("<I", raw, 8, 1)
    old = tmp_path / "formhp-status-r0-v1.page"
    old.write_bytes(bytes(raw))
    rd = R.StatusPageReader(str(old))
    assert rd.hdr["version"] == 1 and rd.seats() == []
    struct.pack_into("<I", raw, 8, 4)
    bad = tmp_path / "formhp-status-r0-v4.page"
    bad.write_bytes(bytes(raw))
    with pytest.raises(R.PageError, match="version"):
        R.StatusPageReader(str(bad))


# ---------------------------------------------------------------------------------------------------------------------------------
# S2 the TUI's mapping contract: gen pairs a record with its seat block; acc[] maps through the gen of ITS round
# ---------------------------------------------------------------------------------------------------------------------------------
def _put_rec(page, n, rnd, gen, acc_round=None, acc=(), lag=1):
    """A synthetic record n of the page (the layout's own struct), with the seqlock words."""
    off = R.HDR + (n % R.RING) * R.REC
    accb = bytes(list(acc) + [0] * (8 - len(acc)))
    data = R._REC_FMT.pack(rnd, 1000 + rnd, 10, 0, 0, 7, 3, 1, 0, len(acc) or 3, R.NONE_ROUND if acc_round is None else acc_round, accb,
                           sum(acc), len(acc), 0, 0, 0, 0, 0, 0, 0, lag, gen)
    struct.pack_into("<Q", page.mm, off, 2 * n + 1)
    page.mm[off + 8: off + R.REC] = data
    struct.pack_into("<Q", page.mm, off, 2 * n + 2)
    struct.pack_into("<Q", page.mm, R.OFF_HEAD, n + 1)


def test_rows_for_pairs_a_record_with_its_seat_block_and_acc_with_the_round_it_belongs_to(L):
    eng = make_engine(L)
    try:
        page, rd = sp._PAGE, reader()
        A = [fake_req(f"{0xA0 + i:016x}", prompt=100 + i) for i in range(3)]
        B = [fake_req(f"{0xB0 + i:016x}", prompt=200 + i) for i in range(2)]
        sp.put_seats(5, A)
        sp.put_seats(6, B)                      # composed ahead; rounds 0..3 still gen 5
        for n in range(4):
            _put_rec(page, n, 100 + n, 5, acc_round=None if n == 0 else 99 + n, acc=(2, 3, 4) if n else ())
        # round 104 is the FIRST round of gen 6; its accept is still that of round 103 (gen 5, three rows)
        _put_rec(page, 4, 104, 6, acc_round=103, acc=(2, 3, 4))
        _put_rec(page, 5, 105, 6, acc_round=104, acc=(5, 1))     # round 104 is gen 6: two rows
        recs, _ = rd.poll()
        assert [x.gen for x in recs] == [5, 5, 5, 5, 6, 6]
        first_after = recs[4]
        assert rd.acc_gen(first_after) == 5 and first_after.gen == 6          # the record's own gen would mis-map the 3 accept rows
        blk = rd.rows_for(first_after)
        assert blk.gen == 5 and [r.rid64 for r in blk.rows_list] == [0xA0, 0xA1, 0xA2]
        assert list(first_after.acc) == [2, 3, 4] and len(blk.rows_list) == len(first_after.acc)
        nxt = rd.rows_for(recs[5])
        assert nxt.gen == 6 and [r.rid64 for r in nxt.rows_list] == [0xB0, 0xB1] and list(recs[5].acc) == [5, 1]
        # a gen with no block (not yet written / evicted) is None, never a wrong block
        _put_rec(page, 6, 106, 9, acc_round=105, acc=(1, 1))
        recs, _ = rd.poll()
        assert rd.rows_for(recs[0]) is not None                # acc of round 105 (gen 6)
        _put_rec(page, 7, 107, 9, acc_round=106, acc=(1, 1))
        recs, _ = rd.poll()
        assert rd.rows_for(recs[0]) is None                    # acc of round 106 (gen 9): its block was never written
    finally:
        eng.close()


# ---------------------------------------------------------------------------------------------------------------------------------
# S2 call sites
# ---------------------------------------------------------------------------------------------------------------------------------
def _func(path, name):
    tree = ast.parse(open(path).read())
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(name)


def _calls_in(fn, attr):
    return [n for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == attr]


def test_put_seats_is_called_only_at_the_two_composition_events():
    sched = os.path.join(PY, "srt", "speculative", "formhp_round_run_sched.py")
    dfs = os.path.join(PY, "srt", "speculative", "formhp_df_switch.py")
    ts = _func(sched, "try_start")
    (c1,) = _calls_in(ts, "put_seats")
    starts = [n for n in ast.walk(ts) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "start"]
    assert starts and c1.lineno > max(n.lineno for n in starts)          # after the successful driver.start(...)
    src1 = ast.get_source_segment(open(sched).read(), c1)
    assert "gate" in src1 and "gen" in src1 and "reqs" in src1
    cp = _func(dfs, "_compose")
    (c2,) = _calls_in(cp, "put_seats")
    gen_assign = [n for n in ast.walk(cp) if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "gen" for t in n.targets)]
    assert gen_assign and c2.lineno > gen_assign[0].lineno
    assert ast.get_source_segment(open(dfs).read(), c2).replace(" ", "") == "_sps.put_seats(gen,new.reqs)"
    # no other caller in the whole srt tree (the round functions, the tails, the scheduler call none), and no loop / timer around the two
    callers = []
    for dp, _d, files in os.walk(os.path.join(PY, "srt")):
        for f in files:
            if f.endswith(".py"):
                src = open(os.path.join(dp, f), errors="replace").read()
                if "put_seats" in src:
                    callers.append(f)
    assert sorted(callers) == ["formhp_df_switch.py", "formhp_round_run_sched.py", "formhp_statuspage.py"]
    for fn, call in ((ts, c1), (cp, c2)):
        for node in ast.walk(fn):
            if isinstance(node, (ast.For, ast.While)):
                assert not any(n is call for n in ast.walk(node)), "put_seats inside a loop"


# ---------------------------------------------------------------------------------------------------------------------------------
# S3 rid_rows= on the PFGAP line
# ---------------------------------------------------------------------------------------------------------------------------------
def _pf_batch(lens, rids=None, rows=None):
    reqs = [types.SimpleNamespace(rid=(rids[i] if rids else f"r{i:07d}xxxx"), time_stats=None) for i in range(len(lens))]
    fm = types.SimpleNamespace(is_extend=lambda: True)
    return types.SimpleNamespace(forward_mode=fm, reqs=reqs, extend_num_tokens=sum(lens) if rows is None else rows, extend_lens=list(lens))


def _emit(batch):
    G.begin()
    return G.emit(types.SimpleNamespace(chunked_req=None, waiting_queue=[]), batch, 12.0)


def _parse_rid_rows(line):
    m = re.search(r" rid_rows=(\S+)", line)
    assert m, line
    ents = [] if m.group(1) == "-" else [tuple(e.split(":")) for e in m.group(1).split(",")]
    rest = re.search(r" rid_rows_rest=(\d+):(\d+)", line)
    return ents, (int(rest.group(1)), int(rest.group(2))) if rest else (0, 0)


def test_pfgap_line_carries_rid_rows_and_the_sum_is_rows(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PFGAP", raising=False)
    line = _emit(_pf_batch([164], rids=["ab7a7cd3-ffff"]))
    assert line.startswith("FORMHP-PFGAP pass=") and "rows=164 reqs=1 first=ab7a7cd3-ffff chunked=0 sched_ms=12.0" in line
    ents, rest = _parse_rid_rows(line)
    assert ents == [("ab7a7cd3", "164")] and rest == (0, 0)
    line = _emit(_pf_batch([1000, 2048, 52]))
    ents, rest = _parse_rid_rows(line)
    assert [(r, int(t)) for r, t in ents] == [("r0000000", 1000), ("r0000001", 2048), ("r0000002", 52)]
    assert sum(int(t) for _r, t in ents) + rest[1] == 3100 and f"rows=3100 reqs=3" in line
    # the new field sits before the prose (parsers that read key=value tokens never meet it inside the explanation)
    assert line.index(" rid_rows=") < line.index("(scheduler-thread ms of this prefill pass")


def test_pfgap_rid_rows_is_capped_at_eight_entries_and_the_rest_is_summed(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PFGAP", raising=False)
    lens = [10 * (i + 1) for i in range(11)]
    line = _emit(_pf_batch(lens))
    ents, rest = _parse_rid_rows(line)
    assert len(ents) == 8 and [int(t) for _r, t in ents] == lens[:8]
    assert rest == (3, sum(lens[8:]))
    assert sum(int(t) for _r, t in ents) + rest[1] == sum(lens) and f"rows={sum(lens)} reqs=11" in line


def test_pfgap_rid_rows_unknown_length_is_a_dash_and_rids_are_sanitised(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PFGAP", raising=False)
    b = _pf_batch([5], rids=["a b,c:d-xyz"], rows=5)
    b.extend_lens = None                              # no lens, no extend_input_len on the request: unknown, never a guess
    line = _emit(b)
    ents, _ = _parse_rid_rows(line)
    assert ents == [("a_b_c_d-", "-")]
    assert G.rid_rows_text([], None, 0) == "rid_rows=-"


def test_pfgap_rid_rows_helper_is_not_a_second_line_or_a_tick():
    src = open(os.path.join(PY, "srt", "formhp_pfgap.py")).read()
    tree = ast.parse(src)
    fn = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "rid_rows_text"][0]
    names = {n.attr for n in ast.walk(fn) if isinstance(n, ast.Attribute)} | {n.id for n in ast.walk(fn) if isinstance(n, ast.Name)}
    assert not names & {"logger", "threading", "Thread", "Timer", "sleep", "time", "perf_counter"}
    assert src.count("rid_rows_text(") == 2        # the definition and the ONE use in the line


# ---------------------------------------------------------------------------------------------------------------------------------
# review tuisignal-1109 A1: the generation is unique over the PROCESS, and the newest block of a gen wins
# ---------------------------------------------------------------------------------------------------------------------------------
def test_a1_two_drivers_get_disjoint_generations_and_no_per_driver_counter_is_left():
    from flliper.srt.speculative import formhp_round_run as rr

    a, b = types.SimpleNamespace(gen_rows={}), types.SimpleNamespace(gen_rows={})
    ga = [rr.RunDriver.new_gen(a, 3) for _ in range(5)]
    gb = [rr.RunDriver.new_gen(b, 2) for _ in range(5)]
    ga2 = [rr.RunDriver.new_gen(a, 3) for _ in range(3)]
    allg = ga + gb + ga2
    assert len(set(allg)) == len(allg) and 0 not in allg                       # disjoint over both drivers (a per-driver counter repeated 1..5)
    assert allg == sorted(allg) or sorted(ga) == ga                            # only growing per driver
    assert set(a.gen_rows) == set(ga + ga2) and set(b.gen_rows) == set(gb) and a.gen_rows[ga[0]] == 3 and b.gen_rows[gb[0]] == 2
    assert "_gen_next" not in open(os.path.join(PY, "srt", "speculative", "formhp_round_run.py")).read()


def test_a1_rows_for_takes_the_newest_block_when_two_carry_the_same_gen(L):
    eng = make_engine(L)
    try:
        page, rd = sp._PAGE, reader()
        sp.put_seats(1, [fake_req("a" * 16)])                                  # driver B, gen 1 (slot 0) ...
        sp.put_seats(1, [fake_req("c" * 16), fake_req("d" * 16)])              # ... and driver C's gen 1 (slot 1): the same number, the younger block
        _put_rec(page, 0, 10, 1)
        recs, _ = rd.poll()
        blk = rd.rows_for(recs[0])
        assert blk.slot == 1 and [r.rid64 for r in blk.rows_list] == [0xCCCCCCCCCCCCCCCC, 0xDDDDDDDDDDDDDDDD]
        assert [b.slot for b in rd.seats()] == [0, 1]                          # oldest first, as documented
    finally:
        eng.close()


def test_put_seats_is_one_precompiled_pack():
    src = open(os.path.join(PY, "srt", "formhp_statuspage.py")).read()
    fn = [n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef) and n.name == "put_seats"][0]
    packs = [n for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "pack_into"]
    assert len([p for p in packs if isinstance(p.func.value, ast.Name) and p.func.value.id == "_SEAT_BLOCK"]) == 1
    assert "bytearray" not in ast.get_source_segment(src, fn) and "bytes(" not in ast.get_source_segment(src, fn)
