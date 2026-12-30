"""WP15 part A: spin-door runtime -- CUDA kernels (compile checks only) and the C++ CPU poller (run on CPU).

Design: nf-formb-design-1025.md 3.1 / 4.4 / R6; protocol: formhp_door.py (WP6, single source of the constants).
No GPU is touched (CUDA_VISIBLE_DEVICES is cleared; nvcc only compiles). The C++ poller is built as a shared library with
g++ and driven over ctypes by a Python "producer" that plays side P of the protocol on the SAME shared memory: the poller is a
real thread on a real mailbox, the scenarios are those of the WP6 model (lost wakeup, stale read, abort, deadline,
CPU-descheduled, late DONE, external watchdog), and every aborted run is also checked with the model's own
``DoorModel.final_violations`` and (where the model has the reason) against the model's reachable outcomes.
"""

import ctypes
import mmap
import os
import random
import re
import shutil
import struct
import subprocess
import sys
import time

import pytest

from flliper.srt.layers.moe import formhp_door as D
from flliper.srt.layers.moe import formhp_door_model as M
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=400, suite="stage-a-test-cpu")

os.environ["CUDA_VISIBLE_DEVICES"] = ""
CSRC = os.path.join(os.path.dirname(os.path.abspath(D.__file__)), "formhp_csrc")
NVCC = "/usr/local/cuda/bin/nvcc"
CUOBJDUMP = "/usr/local/cuda/bin/cuobjdump"
C = D.C

# ---------------------------------------------------------------------------------------------- ctypes mirror of the C API
u32, u64, i32 = ctypes.c_uint32, ctypes.c_uint64, ctypes.c_int32


class Geom(ctypes.Structure):
    _fields_ = [("max_rows", u32), ("hidden", u32), ("topk", u32), ("nslot", u32)]


class TierCall(ctypes.Structure):
    _fields_ = [("seq", u64), ("layer", u32), ("n_rows", u32), ("x", ctypes.c_void_p), ("ids", ctypes.c_void_p),
                ("w", ctypes.c_void_p), ("out", ctypes.c_void_p), ("geom", Geom)]


TIER_FN = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(TierCall))


class Cfg(ctypes.Structure):
    _fields_ = [("door", ctypes.c_void_p), ("geom", Geom), ("mirrors", ctypes.c_void_p * 8), ("n_mirrors", i32), ("self", i32),
                ("layers_per_round", u64), ("first_seq", u64), ("deadline_req_ns", u64), ("spin_ns", u64), ("sleep_ns", u64),
                ("probe_mask", u64), ("n_cpus", i32), ("cpus", i32 * 64), ("nice", i32), ("tier", TIER_FN),
                ("tier_user", ctypes.c_void_p)]


class Status(ctypes.Structure):
    _fields_ = [("outcome", i32), ("tid", i32), ("setup_errno", i32), ("nice_errno", i32), ("abort_reason", u64),
                ("abort_word_seen", u64), ("next_seq", u64), ("last_done_seq", u64), ("served", u64), ("spin_reads", u64),
                ("sleeps", u64)]


STORE_TRACE = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_uint64)

RUNNING, EXIT_RELEASED, EXIT_ABORTED_SELF, EXIT_PRECHECK, EXIT_STOPPED, EXIT_ERROR = range(6)


@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    if shutil.which("g++") is None:
        pytest.skip("g++ needed")
    out = str(tmp_path_factory.mktemp("poller") / "libformhp_door_poller.so")
    subprocess.check_call(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-pthread", "-fPIC", "-shared",
                           os.path.join(CSRC, "formhp_door_poller.cpp"), "-o", out])
    L = ctypes.CDLL(out)
    L.formhp_poller_cfg_defaults.argtypes = [ctypes.POINTER(Cfg)]
    L.formhp_poller_create.argtypes = [ctypes.POINTER(Cfg)]
    L.formhp_poller_create.restype = ctypes.c_void_p
    for n in ("start", "join"):
        getattr(L, f"formhp_poller_{n}").argtypes = [ctypes.c_void_p]
    L.formhp_poller_request_stop.argtypes = [ctypes.c_void_p]
    L.formhp_poller_destroy.argtypes = [ctypes.c_void_p]
    L.formhp_poller_status.argtypes = [ctypes.c_void_p, ctypes.POINTER(Status)]
    L.formhp_abort_external.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), i32, u64, u64]
    L.formhp_set_store_trace.argtypes = [STORE_TRACE]
    L.formhp_pool_create.restype = ctypes.c_void_p
    L.formhp_pool_add.argtypes = [ctypes.c_void_p, ctypes.POINTER(Cfg)]
    for n in ("start_all", "request_stop_all", "join_all", "destroy"):
        getattr(L, f"formhp_pool_{n}").argtypes = [ctypes.c_void_p]
    L.formhp_pool_status.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(Status)]
    L.formhp_spin_wait_scripted.argtypes = [ctypes.POINTER(u64), ctypes.c_size_t, ctypes.POINTER(u64), ctypes.c_size_t, u64,
                                            ctypes.c_int64, u64, u64, u64, ctypes.POINTER(u64), ctypes.POINTER(u64),
                                            ctypes.POINTER(u64)]
    L.formhp_spin_wait_scripted.restype = ctypes.c_int
    return L


# ---------------------------------------------------------------------------------------------- the producer side (Python)
class SharedMailbox(D.BytesMailbox):
    """BytesMailbox over anonymous shared memory: the C++ poller thread sees the very same bytes (aligned u64 words)."""

    def __init__(self, layout):
        super().__init__(layout)
        self.mm = mmap.mmap(-1, layout.total_bytes)
        self._anchor = ctypes.c_char.from_buffer(self.mm)
        self.base = ctypes.addressof(self._anchor)
        self.buf = self.mm

    def load_u64(self, off):
        assert off % 8 == 0
        return ctypes.c_uint64.from_address(self.base + off).value

    def store_u64(self, off, value):
        assert off % 8 == 0
        ctypes.c_uint64.from_address(self.base + off).value = value & D.U64_MASK


class Mirrors:
    def __init__(self):
        self.mm = mmap.mmap(-1, 8 * D.MIRROR_BYTES)
        self._anchor = ctypes.c_char.from_buffer(self.mm)
        self.base = ctypes.addressof(self._anchor)

    def addr(self, i):
        return self.base + i * D.MIRROR_BYTES

    def load(self, i):
        return ctypes.c_uint64.from_address(self.addr(i)).value

    def store(self, i, v):
        ctypes.c_uint64.from_address(self.addr(i)).value = v


def _bf16_bits(n, seed):
    rnd = random.Random(seed)
    return [0x3F80 + rnd.randrange(0x40) for _ in range(n)]


class Rig:
    """One door + mirrors + one C++ poller + the Python producer's primitives."""

    def __init__(self, lib, rows=4, hidden=16, topk=2, lpr=2, tier=None, **over):
        self.lib = lib
        self.lay = D.MailboxLayout(rows, hidden, topk, 1)
        self.mb = SharedMailbox(self.lay)
        self.mir = Mirrors()
        self.lpr = lpr
        self.cfg = Cfg()
        lib.formhp_poller_cfg_defaults(ctypes.byref(self.cfg))
        self.cfg.door = self.mb.base
        self.cfg.geom = Geom(rows, hidden, topk, 1)
        for i in range(2):
            self.cfg.mirrors[i] = self.mir.addr(i)
        self.cfg.n_mirrors = 2
        self.cfg.layers_per_round = lpr
        self.cfg.deadline_req_ns = 5_000_000_000  # tests that need a short deadline say so
        for k, v in over.items():
            if k == "cpus":
                self.cfg.n_cpus = len(v)
                for i, c in enumerate(v):
                    self.cfg.cpus[i] = c
            else:
                setattr(self.cfg, k, v)
        self._tier_py = tier
        if tier is not None:
            self._tier_c = TIER_FN(lambda user, call: tier(call.contents))
            self.cfg.tier = self._tier_c
        self.h = lib.formhp_poller_create(ctypes.byref(self.cfg))
        assert self.h

    def start(self):
        assert self.lib.formhp_poller_start(self.h) == 0
        return self

    def status(self):
        s = Status()
        self.lib.formhp_poller_status(self.h, ctypes.byref(s))
        return s

    def wait_exit(self, timeout=5.0):
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            s = self.status()
            if s.outcome != RUNNING:
                return s
            time.sleep(0.001)
        raise AssertionError(f"poller still running after {timeout}s: next_seq={self.status().next_seq}")

    def stop(self):
        self.lib.formhp_poller_request_stop(self.h)
        return self.wait_exit()

    def close(self):
        if self.h:
            self.lib.formhp_poller_destroy(self.h)
            self.h = None

    # ---- producer P
    def payload(self, n_rows, seed, ids=None, w=None):
        lay = self.lay
        x = struct.pack(f"<{n_rows * lay.hidden}H", *_bf16_bits(n_rows * lay.hidden, seed))
        ids = ids if ids is not None else [(seed + i) % 512 for i in range(n_rows * lay.topk)]
        w = w if w is not None else [0.25 * (i + 1) for i in range(n_rows * lay.topk)]
        buf = bytearray(lay.req_trailer_off)
        buf[: len(x)] = x
        buf[lay.req_ids_off : lay.req_ids_off + 4 * len(ids)] = struct.pack(f"<{len(ids)}i", *ids)
        buf[lay.req_w_off : lay.req_w_off + 4 * len(w)] = struct.pack(f"<{len(w)}f", *w)
        return bytes(buf), x, ids, w

    def p_publish(self, seq, n_rows, seed=1):
        pl, x, ids, w = self.payload(n_rows, seed)
        self.mb.publish_request(seq, n_rows, pl)
        return x, ids, w

    def p_wait_done(self, seq, deadline_ns=2_000_000_000):
        return D.spin_wait(lambda: self.mb.load_u64(D.OFF_DONE), seq, lambda: self.mir.load(D.PARTICIPANT_HOST), deadline_ns,
                           relax=lambda: time.sleep(0))

    def resp_rows(self, seq, n_rows):
        off = self.lay.resp_slot_off(seq)
        return bytes(self.mb.buf[off : off + n_rows * self.lay.hidden * 4])

    def p_abort(self, reason, seq):
        """Python reference of P's abort procedure: op order of DoorModel.ops_for('P')."""
        mb, mir = self.mb, self.mir
        aw = D.abort_word(reason, D.PARTICIPANT_HOST, seq)
        diag = D.OFF_DIAG
        won = mb.load_u64(diag + 8 * D.DIAG_CLAIM) == 0
        if won:
            mb.store_u64(diag + 8 * D.DIAG_CLAIM, aw)
        for i in (D.PARTICIPANT_CPU, D.PARTICIPANT_HOST):  # mirror_other, mirror_self
            if mir.load(i) == 0:
                mir.store(i, aw)
        mb.store_u64(D.OFF_REQ, D.RELEASE_WORD)  # P releases the word it normally writes
        if won:
            for idx, v in ((D.DIAG_BEAT, mb.load_u64(D.OFF_BEAT)), (D.DIAG_REQ_SEEN, mb.load_u64(D.OFF_REQ)),
                           (D.DIAG_DONE_SEEN, mb.load_u64(D.OFF_DONE)), (D.DIAG_WANT, seq)):
                mb.store_u64(diag + 8 * idx, v)
            mb.store_u64(diag + 8 * D.DIAG_PUBLISHED, aw)
        return aw

    # ---- evidence
    def diag(self, idx):
        return self.mb.load_u64(D.OFF_DIAG + 8 * idx)

    def abort_word(self):
        return self.diag(D.DIAG_CLAIM)


class StoreTrace:
    """Context manager: records every protocol store of the poller (and the watchdog entry) as (name, value) in program order."""

    def __init__(self, lib, rig):
        self.lib, self.rig, self.events = lib, rig, []
        names = {rig.mb.base + D.OFF_REQ: "req", rig.mb.base + D.OFF_DONE: "done", rig.mb.base + D.OFF_BEAT: "beat"}
        diag_names = {D.DIAG_CLAIM: "claim", D.DIAG_PUBLISHED: "published", D.DIAG_BEAT: "beat", D.DIAG_REQ_SEEN: "req_seen",
                      D.DIAG_DONE_SEEN: "done_seen", D.DIAG_WANT: "want", D.DIAG_ELAPSED_NS: "elapsed", D.DIAG_LAST_VALUE: "last"}
        for idx, n in diag_names.items():
            names[rig.mb.base + D.OFF_DIAG + 8 * idx] = "diag." + n
        for i in range(2):
            names[rig.mir.addr(i)] = f"mirror{i}"
        tr = rig.mb.base + rig.lay.resp_slot_off(1) + rig.lay.resp_trailer_off
        names[tr] = "resp.nrows"
        names[tr + 8] = "resp.stamp"
        self.names = names
        self.cb = STORE_TRACE(lambda a, v: self.events.append((self.names.get(a, f"other@{a:x}"), v)))

    def __enter__(self):
        self.lib.formhp_set_store_trace(self.cb)
        return self

    def __exit__(self, *exc):
        self.lib.formhp_set_store_trace(STORE_TRACE(0))

    def seq(self, drop=("beat",)):
        return [n for n, _ in self.events if n not in drop]


def _as_model_ops(names, mirror_map):
    """Collapse a store-name sequence to the model's abort op vocabulary."""
    ops = []
    for n in names:
        if n == "diag.claim":
            op = "claim"
        elif n in mirror_map:
            op = mirror_map[n]
        elif n in ("req", "done"):
            op = "release"
        elif n == "diag.published":
            op = "dready"
        elif n.startswith("diag."):
            op = "dfields"
        else:
            raise AssertionError(n)
        if op != "dfields" or not ops or ops[-1] != "dfields":
            ops.append(op)
    return ops


@pytest.fixture
def rigs(lib):
    made = []

    def make(**kw):
        r = Rig(lib, **kw)
        made.append(r)
        return r

    yield make
    for r in made:
        r.close()


_OUTCOMES = {}


def model_outcomes():
    if "o" not in _OUTCOMES:
        _OUTCOMES["o"] = M.explore(M.Config(rounds=2, layers=2, deadline_p=True, deadline_c=True, ext_abort=True)).outcomes
    return _OUTCOMES["o"]


def check_against_model(rig, p_status, c_status="ABORTED"):
    """The model's terminal invariants on the REAL final mailbox; and membership in the model's reachable outcomes."""
    claim = rig.abort_word()
    pub = rig.diag(D.DIAG_PUBLISHED)
    st = M.S(req=rig.mb.load_u64(D.OFF_REQ), done=rig.mb.load_u64(D.OFF_DONE), mirP=rig.mir.load(0), mirC=rig.mir.load(1),
             claim=claim, dfields=1 if pub else 0, dready=pub, p_pc=p_status, c_pc=c_status)
    model = M.DoorModel(M.Config(rounds=1, layers=1, deadline_p=True, deadline_c=True, ext_abort=True))
    assert model.final_violations(st) == []
    reason = D.ABORT_REASON_NAMES[D.decode_abort_word(claim)[0]] if claim else "none"
    if reason in ("deadline_done", "deadline_req", "peer_gone"):
        assert (p_status, c_status, reason) in model_outcomes(), (p_status, c_status, reason)
    return reason


# ======================================================================================================= C++ poller on CPU
def test_poller_defaults_come_from_the_generated_header(lib):
    cfg = Cfg()
    lib.formhp_poller_cfg_defaults(ctypes.byref(cfg))
    assert (cfg.geom.max_rows, cfg.geom.hidden, cfg.geom.topk, cfg.geom.nslot) == (
        C["FORMHP_DOOR_MAX_ROWS"], C["FORMHP_DOOR_HIDDEN"], C["FORMHP_DOOR_TOPK"], C["FORMHP_DOOR_NSLOT"])
    assert cfg.deadline_req_ns == C["FORMHP_DOOR_DEADLINE_REQ_NS"]
    assert cfg.spin_ns == C["FORMHP_DOOR_POLLER_SPIN_NS"] and cfg.sleep_ns == C["FORMHP_DOOR_POLLER_SLEEP_NS"]
    assert cfg.probe_mask == C["FORMHP_DOOR_POLLER_PROBE_MASK"]
    assert cfg.layers_per_round == C["FORMHP_DOOR_LAYERS_PER_ROUND"] and cfg.self == C["FORMHP_PARTICIPANT_CPU"]
    assert cfg.first_seq == 1


def test_clean_rounds_default_geometry_data_path_and_orderly_stop(lib, rigs):
    """Every seq of 4 rounds x 3 layers, default geometry (8 x 2560 x 10), n_rows 0..8: the response is the bf16 rows widened,
    stamp == seq, n_rows echoed; then an orderly stop (HOST_RELEASE through the mirrors) ends the thread."""
    g = D.MailboxLayout()
    r = rigs(rows=g.max_rows, hidden=g.hidden, topk=g.topk, lpr=3).start()
    seq = 0
    for rnd in range(4):
        for layer in range(3):
            seq += 1
            n = (seq * 3) % (g.max_rows + 1)
            x, _, _ = r.p_publish(seq, n, seed=seq)
            code, v = r.p_wait_done(seq)
            assert (code, v) == (D.WAIT_OK, seq)
            assert r.mb.read_response(seq) == (n, seq)
            want = b"".join(struct.pack("<I", w << 16) for w in struct.unpack(f"<{n * g.hidden}H", x))
            assert r.resp_rows(seq, n) == want
    s = r.status()
    assert s.served == 12 and s.last_done_seq == 12 and s.outcome == RUNNING
    assert r.mir.load(0) == 0 and r.mir.load(1) == 0 and r.abort_word() == 0
    s = r.stop()
    assert s.outcome == EXIT_STOPPED and s.abort_reason == D.C["FORMHP_ABORT_HOST_RELEASE"]
    assert r.mb.load_u64(D.OFF_DONE) == 12  # a stop publishes no DONE
    assert check_against_model(r, "OK") == "host_release"
    assert r.mb.load_u64(D.OFF_BEAT) > 0


def test_tier_receives_exactly_what_p_published(lib, rigs):
    seen = []

    def tier(call):
        n, h, k = call.n_rows, call.geom.hidden, call.geom.topk
        seen.append((call.seq, call.layer, n, ctypes.string_at(call.x, n * h * 2),
                     list(struct.unpack(f"<{n * k}i", ctypes.string_at(call.ids, n * k * 4))),
                     list(struct.unpack(f"<{n * k}f", ctypes.string_at(call.w, n * k * 4)))))
        return 0

    r = rigs(rows=4, hidden=16, topk=2, lpr=3, tier=tier).start()
    sent = []
    for seq in range(1, 8):
        n = 1 + seq % 4
        x, ids, w = r.p_publish(seq, n, seed=100 + seq)
        sent.append((seq, (seq - 1) % 3, n, x, ids, w))
        assert r.p_wait_done(seq)[0] == D.WAIT_OK
    assert seen == sent
    r.stop()


def test_idle_wait_has_no_deadline_and_sleeping_poller_wakes(lib, rigs):
    """Between rounds the wait is idle: 5x the in-round deadline of silence is not an abort, the poller sleeps (WDSPIN-1023:
    no unbounded spin) and still wakes for the next request. In-round the deadline applies."""
    r = rigs(lpr=2, spin_ns=20_000, sleep_ns=100_000, deadline_req_ns=30_000_000).start()
    time.sleep(0.15)
    s = r.status()
    assert s.outcome == RUNNING and s.sleeps > 100 and r.abort_word() == 0
    beat0 = r.mb.load_u64(D.OFF_BEAT)
    time.sleep(0.05)
    assert r.mb.load_u64(D.OFF_BEAT) > beat0  # alive while idle: the heartbeat advances
    r.p_publish(1, 2)
    assert r.p_wait_done(1)[0] == D.WAIT_OK
    r.p_publish(2, 2)  # layer 1: in-round, answered inside the deadline
    assert r.p_wait_done(2)[0] == D.WAIT_OK
    time.sleep(0.12)  # idle again at the round boundary
    assert r.status().outcome == RUNNING
    r.p_publish(3, 2)
    assert r.p_wait_done(3)[0] == D.WAIT_OK
    r.stop()


def test_no_lost_wakeup_under_random_publish_timing(lib, rigs):
    """layers_per_round=1: every wait is an idle wait; publish after random delays that straddle the spin window, the sleep
    and the wake-up. Every request must be answered (>= predicate, re-read after every sleep)."""
    r = rigs(lpr=1, spin_ns=30_000, sleep_ns=60_000).start()
    rnd = random.Random(7)
    for seq in range(1, 301):
        time.sleep(rnd.choice([0, 0, 1e-5, 5e-5, 1e-4, 3e-4, 2e-3]))
        r.p_publish(seq, 1 + seq % 4, seed=seq)
        assert r.p_wait_done(seq, 3_000_000_000)[0] == D.WAIT_OK, seq
    assert r.status().served == 300 and r.abort_word() == 0
    r.stop()


def test_skipped_request_is_a_protocol_abort(lib, rigs):
    r = rigs(lpr=3).start()
    r.p_publish(1, 1)
    assert r.p_wait_done(1)[0] == D.WAIT_OK
    r.p_publish(3, 1)  # seq 2 never published: REQ jumps to 3, the >= wait passes, the consumer must notice
    s = r.wait_exit()
    assert s.outcome == EXIT_ABORTED_SELF and s.abort_reason == C["FORMHP_ABORT_PROTOCOL"]
    assert D.decode_abort_word(r.abort_word()) == (C["FORMHP_ABORT_PROTOCOL"], D.PARTICIPANT_CPU, 2)
    assert r.mb.load_u64(D.OFF_DONE) == D.RELEASE_WORD and r.mir.load(0) != 0 and r.mir.load(1) != 0
    assert r.p_wait_done(2)[0] == D.WAIT_ABORTED  # P is released, not hung
    assert check_against_model(r, "ABORTED") == "protocol"
    assert r.diag(D.DIAG_WANT) == 2 and r.diag(D.DIAG_LAST_VALUE) == 3


def test_stale_payload_flag_before_payload_is_caught_by_the_stamp(lib, rigs):
    """Mutant flag_before_payload on real memory: P raises REQ = 2 before it wrote request 2; the slot still carries request
    1's trailer. The consumer's stamp check refuses to compute on it."""
    r = rigs(lpr=3).start()
    r.p_publish(1, 2)
    assert r.p_wait_done(1)[0] == D.WAIT_OK
    r.mb.store_u64(D.OFF_REQ, 2)  # flag first
    s = r.wait_exit()
    time.sleep(0.02)
    r.p_publish(2, 2)  # the payload arrives too late to matter
    assert s.outcome == EXIT_ABORTED_SELF and s.abort_reason == C["FORMHP_ABORT_PROTOCOL"]
    assert r.diag(D.DIAG_LAST_VALUE) == 2 and D.decode_abort_word(r.abort_word())[2] == 2
    assert r.mb.load_u64(D.OFF_DONE) in (D.RELEASE_WORD,)  # DONE 2 was never published for the stale slot
    assert check_against_model(r, "ABORTED") == "protocol"


def test_row_count_over_the_slot_is_an_overflow_abort(lib, rigs):
    r = rigs(rows=4, lpr=2).start()
    trailer = r.lay.req_slot_off(1) + r.lay.req_trailer_off
    r.mb.store_u64(trailer, 5)
    r.mb.store_u64(trailer + 8, 1)
    r.mb.store_u64(D.OFF_REQ, 1)
    s = r.wait_exit()
    assert s.outcome == EXIT_ABORTED_SELF and s.abort_reason == C["FORMHP_ABORT_OVERFLOW"]
    assert r.diag(D.DIAG_LAST_VALUE) == 5
    check_against_model(r, "ABORTED")


def test_cpu_tier_error_aborts_and_releases_p(lib, rigs):
    r = rigs(lpr=2, tier=lambda call: 3).start()
    r.p_publish(1, 2)
    code, v = r.p_wait_done(1)
    assert code == D.WAIT_ABORTED and v == D.RELEASE_WORD
    s = r.wait_exit()
    assert s.outcome == EXIT_ABORTED_SELF and s.abort_reason == C["FORMHP_ABORT_CPU_TIER"]
    assert r.resp_rows(1, 1) == bytes(r.lay.hidden * 4)  # nothing half-published
    check_against_model(r, "ABORTED")


def test_deadline_in_round_aborts_with_fresh_reread_and_releases_p(lib, rigs):
    """Layer 0 answered, layer 1 never arrives: after DEADLINE_REQ the poller raises DEADLINE_REQ, sets BOTH mirrors, releases
    DONE and publishes a complete record; P's wait on DONE passes as ABORTED."""
    r = rigs(lpr=2, deadline_req_ns=40_000_000).start()
    r.p_publish(1, 1)
    assert r.p_wait_done(1)[0] == D.WAIT_OK
    t0 = time.monotonic()
    s = r.wait_exit(3.0)
    dt = time.monotonic() - t0
    assert s.outcome == EXIT_ABORTED_SELF and s.abort_reason == C["FORMHP_ABORT_DEADLINE_REQ"]
    assert dt < 1.0
    assert D.decode_abort_word(r.abort_word()) == (C["FORMHP_ABORT_DEADLINE_REQ"], D.PARTICIPANT_CPU, 2)
    assert r.diag(D.DIAG_ELAPSED_NS) >= 40_000_000 and r.diag(D.DIAG_WANT) == 2
    assert r.diag(D.DIAG_BEAT) > 0  # the heartbeat copy: it advanced, this was "nothing arrived", not "poller descheduled"
    assert r.p_wait_done(2)[0] == D.WAIT_ABORTED
    assert r.mir.load(0) == r.mir.load(1) == r.abort_word()  # sticky mirrors, first reason stays
    assert check_against_model(r, "ABORTED") == "deadline_req"


def test_cpu_descheduled_scenario_p_times_out_first(lib, rigs):
    """WP6 test_cpu_descheduled_scenario on the real thread: the poller is stuck in its compute (descheduled) while P's wait
    expires; P aborts (DEADLINE_DONE, releases REQ, sets mirrors). The late poller finds its mirror set (PRECHECK) and leaves
    WITHOUT publishing a DONE."""
    entered = []

    def slow(call):
        entered.append(call.seq)
        time.sleep(0.4)
        return 0

    r = rigs(lpr=2, tier=slow).start()
    r.p_publish(1, 2)
    code, _ = r.p_wait_done(1, deadline_ns=50_000_000)
    assert code == D.WAIT_TIMEOUT
    r.p_abort(D.ABORT_DEADLINE_DONE, 1)
    s = r.wait_exit(3.0)
    assert entered == [1]
    assert s.outcome == EXIT_PRECHECK
    assert r.mb.load_u64(D.OFF_DONE) == 0 and r.mb.read_response(1) == (0, 0)  # nobody published anything
    assert s.abort_word_seen == r.abort_word() and s.last_done_seq == 0
    assert check_against_model(r, "ABORTED") == "deadline_done"


def test_late_done_then_p_aborts_poller_leaves_without_hanging(lib, rigs):
    """WP6 test_late_done_after_abort_is_not_consumed: C answered seq 1 (DONE = 1 stays), P gives up afterwards. The poller,
    waiting for seq 2, is released by REQ == RELEASE_WORD and exits; nothing it did is consumed."""
    r = rigs(lpr=2).start()
    r.p_publish(1, 1)
    assert r.p_wait_done(1)[0] == D.WAIT_OK
    r.p_abort(D.ABORT_DEADLINE_DONE, 2)
    s = r.wait_exit()
    assert s.outcome == EXIT_RELEASED and s.last_done_seq == 1
    assert r.mb.load_u64(D.OFF_DONE) == 1  # P does not write DONE; the poller did not touch it after the abort
    assert check_against_model(r, "ABORTED") == "deadline_done"


def test_external_watchdog_writes_only_mirrors_and_diag(lib, rigs):
    r = rigs(lpr=2).start()
    time.sleep(0.02)
    arr = (ctypes.c_void_p * 2)(r.mir.addr(0), r.mir.addr(1))
    r.lib.formhp_abort_external(r.mb.base, arr, 2, D.ABORT_PEER_GONE, 0)
    s = r.wait_exit()
    assert s.outcome == EXIT_RELEASED
    assert r.mb.load_u64(D.OFF_REQ) == 0 and r.mb.load_u64(D.OFF_DONE) == 0  # no wait word touched by the watchdog
    assert D.decode_abort_word(r.abort_word()) == (D.ABORT_PEER_GONE, D.WHO_WATCHDOG, 0)
    assert r.mir.load(0) != 0 and r.mir.load(1) != 0
    assert check_against_model(r, "ABORTED") == "peer_gone"


def test_external_abort_during_compute_is_seen_by_the_precheck(lib, rigs):
    def slow(call):
        time.sleep(0.25)
        return 0

    r = rigs(lpr=2, tier=slow).start()
    r.p_publish(1, 1)
    time.sleep(0.08)
    arr = (ctypes.c_void_p * 2)(r.mir.addr(0), r.mir.addr(1))
    r.lib.formhp_abort_external(r.mb.base, arr, 2, D.ABORT_PEER_GONE, 1)
    s = r.wait_exit(3.0)
    assert s.outcome == EXIT_PRECHECK and r.mb.load_u64(D.OFF_DONE) == 0
    check_against_model(r, "ABORTED")


def test_response_is_published_in_model_order_payload_trailer_then_done(lib, rigs):
    """Mutant done_before_payload on the C++ side: the trailer words are stored BEFORE the DONE flag, DONE is the last store."""
    r = rigs(lpr=2)
    with StoreTrace(lib, r) as tr:
        r.start()
        r.p_publish(1, 2)
        assert r.p_wait_done(1)[0] == D.WAIT_OK
        r.stop()
    names = [n for n in tr.seq(drop=("beat",)) if n in ("resp.nrows", "resp.stamp", "done")]
    assert names[:3] == ["resp.nrows", "resp.stamp", "done"], names
    assert dict(tr.events)["done"] == 1


def test_poller_abort_op_order_is_the_models(lib, rigs):
    """DoorModel.ops_for('C') = claim, mirror_other, mirror_self, release, dfields, dready -- stored in exactly this order by the
    poller for a deadline abort and for a protocol abort (the published word is the LAST store, the mirrors precede the release)."""
    cfg = M.Config(rounds=1, layers=1, deadline_c=True)
    want = M.DoorModel(cfg).ops_for("C")
    assert want == ["claim", "mirror_other", "mirror_self", "release", "dfields", "dready"]
    mm = {"mirror0": "mirror_other", "mirror1": "mirror_self"}  # the poller is participant 1
    r = rigs(lpr=2, deadline_req_ns=30_000_000)
    with StoreTrace(lib, r) as tr:
        r.start()
        r.p_publish(1, 1)
        assert r.p_wait_done(1)[0] == D.WAIT_OK
        r.wait_exit(3.0)
    names = tr.seq()
    assert names[-11:] == ["diag.claim", "mirror0", "mirror1", "done", "diag.beat", "diag.req_seen", "diag.done_seen", "diag.want",
                           "diag.elapsed", "diag.last", "diag.published"]
    assert _as_model_ops(names[-11:], mm) == want
    r2 = rigs(lpr=3)
    with StoreTrace(lib, r2) as tr2:
        r2.start()
        r2.p_publish(1, 1)
        assert r2.p_wait_done(1)[0] == D.WAIT_OK
        r2.p_publish(3, 1)  # skipped seq
        r2.wait_exit()
    assert _as_model_ops(tr2.seq()[-11:], mm) == want


def test_watchdog_op_order_is_the_models_and_writes_no_wait_word(lib, rigs):
    r = rigs(lpr=2)
    want = M.DoorModel(M.Config(rounds=1, layers=1, ext_abort=True)).ops_ext()
    assert want == ["claim", "mirror_P", "mirror_C", "dfields", "dready"]
    with StoreTrace(lib, r) as tr:
        arr = (ctypes.c_void_p * 2)(r.mir.addr(0), r.mir.addr(1))
        r.lib.formhp_abort_external(r.mb.base, arr, 2, D.ABORT_PEER_GONE, 0)
    names = tr.seq()
    assert "req" not in names and "done" not in names
    assert _as_model_ops(names, {"mirror0": "mirror_P", "mirror1": "mirror_C"}) == want


def test_mirrors_are_sticky_and_first_reason_wins(lib, rigs):
    r = rigs(lpr=2).start()
    first = D.abort_word(D.ABORT_PEER_GONE, D.WHO_WATCHDOG, 0)
    r.mir.store(1, first)  # a mirror set by somebody before anything else
    r.wait_exit()
    r.p_abort(D.ABORT_DEADLINE_DONE, 1)  # a later aborter must not overwrite it
    assert r.mir.load(1) == first
    assert r.mir.load(0) != 0


def test_pinning_nice_and_a_refused_affinity(lib, rigs):
    allowed = sorted(os.sched_getaffinity(0))
    r = rigs(lpr=2, cpus=[allowed[-1]], nice=5).start()
    time.sleep(0.05)
    s = r.status()
    assert s.tid > 0 and s.outcome == RUNNING and s.setup_errno == 0
    assert os.sched_getaffinity(s.tid) == {allowed[-1]}
    assert os.getpriority(os.PRIO_PROCESS, s.tid) == 5 and s.nice_errno == 0
    r.stop()
    bad = rigs(lpr=2, cpus=[1000]).start()  # a CPU that does not exist: refuse to run unpinned
    s = bad.wait_exit()
    assert s.outcome == EXIT_ERROR and s.setup_errno != 0


def test_destroy_without_stop_joins_and_does_not_abort_peers(lib, rigs):
    r = rigs(lpr=2).start()
    time.sleep(0.02)
    r.close()
    assert r.mir.load(0) == 0 and r.mir.load(1) == 0 and r.abort_word() == 0


def test_pool_serves_two_doors(lib):
    pool = lib.formhp_pool_create()
    rigs_ = []
    try:
        for _ in range(2):
            r = Rig(lib, lpr=2)
            lib.formhp_poller_destroy(r.h)  # only the mailbox/cfg are used; the pool owns its own pollers
            r.h = None
            assert lib.formhp_pool_add(pool, ctypes.byref(r.cfg)) == len(rigs_)
            rigs_.append(r)
        assert lib.formhp_pool_start_all(pool) == 0
        for r in rigs_:
            r.p_publish(1, 2)
            assert r.p_wait_done(1)[0] == D.WAIT_OK
        lib.formhp_pool_request_stop_all(pool)
        lib.formhp_pool_join_all(pool)
        for i in range(2):
            s = Status()
            assert lib.formhp_pool_status(pool, i, ctypes.byref(s)) == 0
            assert s.outcome == EXIT_STOPPED and s.served == 1
        assert lib.formhp_pool_status(pool, 2, ctypes.byref(Status())) == -1
    finally:
        lib.formhp_pool_destroy(pool)


def test_create_refuses_bad_configs(lib):
    mb = SharedMailbox(D.MailboxLayout(4, 16, 2, 1))
    cfg = Cfg()
    lib.formhp_poller_cfg_defaults(ctypes.byref(cfg))
    cfg.geom = Geom(4, 16, 2, 1)
    cfg.door = mb.base + 8  # unaligned
    assert not lib.formhp_poller_create(ctypes.byref(cfg))
    cfg.door = mb.base
    cfg.probe_mask = 10  # not 2^k - 1
    assert not lib.formhp_poller_create(ctypes.byref(cfg))
    cfg.probe_mask = 15
    cfg.n_mirrors = 9
    assert not lib.formhp_poller_create(ctypes.byref(cfg))


# ---------------------------------------------------------------------- C++ spin_wait twin == Python reference (differential)
def _py_run(word_seq, abort_seq, want, deadline, step, mask):
    counts = {"w": 0, "a": 0}
    clock = {"t": 0}

    def lw():
        v = word_seq[min(counts["w"], len(word_seq) - 1)]
        counts["w"] += 1
        return v

    def la():
        v = abort_seq[min(counts["a"], len(abort_seq) - 1)] if abort_seq else 0
        counts["a"] += 1
        return v

    def ck():
        clock["t"] += step
        return clock["t"]

    code, v = D.spin_wait(lw, want, la, deadline, clock_ns=ck, probe_mask=mask)
    return code, v, counts["w"], counts["a"]


def test_cpp_spin_wait_equals_python_reference_on_random_scripts(lib):
    rnd = random.Random(20251025)
    n_checked = 0
    for _ in range(3000):
        want = rnd.randrange(1, 20)
        n_w = rnd.randrange(1, 14)
        vals = [rnd.choice([0, want - 1, want, want + rnd.randrange(0, 3), D.RELEASE_WORD]) if rnd.random() < 0.25 else rnd.randrange(0, want)
                for _ in range(n_w)]
        n_a = rnd.randrange(0, 5)
        avals = [rnd.choice([0, 0, 0, 7]) for _ in range(n_a)]
        mask = rnd.choice([0, 1, 3, 15])
        deadline = rnd.choice([None, 0, 25, 100])
        step = rnd.choice([1, 10, 50])
        if deadline is None and not (vals[-1] >= want or (avals and avals[-1] != 0)):
            continue  # an idle wait that would never end: nothing to compare
        py = _py_run(vals, avals, want, deadline, step, mask)
        warr = (u64 * len(vals))(*vals)
        aarr = (u64 * max(len(avals), 1))(*(avals or [0]))
        v, wr, ar = u64(), u64(), u64()
        code = lib.formhp_spin_wait_scripted(warr, len(vals), aarr, len(avals), want, -1 if deadline is None else deadline, step,
                                             mask, 100_000, ctypes.byref(v), ctypes.byref(wr), ctypes.byref(ar))
        assert (code, v.value, wr.value, ar.value) == py, (vals, avals, want, deadline, step, mask)
        n_checked += 1
    assert n_checked > 2000


# ------------------------------------------------------------------------------------- constants only via the generated header
def test_no_protocol_number_is_restated_in_the_runtime_sources():
    forbidden = [str(C[n]) for n in ("FORMHP_DOOR_DEADLINE_DONE_NS", "FORMHP_DOOR_DEADLINE_REQ_NS", "FORMHP_DOOR_DEADLINE_PREFILL_NS",
                                     "FORMHP_DOOR_POLLER_SPIN_NS", "FORMHP_DOOR_POLLER_SLEEP_NS", "FORMHP_DOOR_PROBE_MASK",
                                     "FORMHP_DOOR_HIDDEN", "FORMHP_DOOR_CTRL_BYTES")]
    forbidden += ["0xffffffffffffffff", "0xFFFFFFFFFFFFFFFF", "UINT64_MAX", "1023", "1024"]
    pat = re.compile(r"(?<![\w.])(" + "|".join(re.escape(f) for f in forbidden) + r")(?![\w.])", re.I)
    # regr-1031: the door's own sources -- formhp_csrc/ grew by the exchange / zc / exprec / pf kernels since (their __launch_bounds__(1024)
    # and FORMHP_PC_GEOMETRY = 1023 are not door protocol numbers)
    sources = [f for f in os.listdir(CSRC) if f.startswith("formhp_door") and f.endswith((".cu", ".cuh", ".cpp", ".hpp", ".h"))]
    assert len(sources) >= 7
    hits = []
    for f in sources:
        for no, line in enumerate(open(os.path.join(CSRC, f)), 1):
            code = re.sub(r"//.*$", "", line)  # comments may name numbers
            code = re.sub(r"/\*.*?\*/", "", code)
            if pat.search(code):
                hits.append((f, no, line.strip()))
    assert not hits, hits
    for f in sources:
        incl = re.findall(r'^\s*#\s*include\s+"([^"]+)"', open(os.path.join(CSRC, f)).read(), re.M)
        if f != "formhp_door_common.h":
            assert not any(i.endswith("formhp_door_protocol.h") for i in incl), f  # one include point: formhp_door_common.h


# ==================================================================================================== nvcc: compile checks only
needs_nvcc = pytest.mark.skipif(not os.path.exists(NVCC), reason="nvcc needed")


def _nvcc(args, **kw):
    return subprocess.run([NVCC, "-std=c++17", *args], capture_output=True, text=True, check=True, **kw)


KERNELS = ("formhp_door_store_kernel", "formhp_door_wait_kernel", "formhp_door_copy_resp_kernel", "formhp_door_respond_kernel",
           "formhp_round_advance_kernel", "formhp_door_wait_copy_kernel", "formhp_door_copy_resp_serial_kernel",  # the last two: formhp-o-1025
           # regr-1031: the door kernels added since (credit store, wait+copy with cold skip, fused wait+add rows, its self-test)
           "formhp_door_store_credit_kernel", "formhp_door_wait_copy_skip_kernel", "formhp_door_wait_add_rows_kernel",
           "formhp_door_add_rows_selftest_kernel")


@pytest.fixture(scope="module")
def cubins(tmp_path_factory):
    d = tmp_path_factory.mktemp("cubin")
    out = {}
    for arch in ("sm_86", "sm_120"):
        o = str(d / f"k_{arch}.o")
        res = _nvcc([f"-arch={arch}", "-Xptxas", "-v,-Werror", "-Werror", "all-warnings", "-c",
                     os.path.join(CSRC, "formhp_door_kernels.cu"), "-o", o])
        out[arch] = (o, res.stderr)
    ptx = str(d / "k.ptx")
    _nvcc(["-arch=sm_86", "-ptx", os.path.join(CSRC, "formhp_door_kernels.cu"), "-o", ptx])
    out["ptx"] = open(ptx).read()
    return out


@needs_nvcc
@pytest.mark.parametrize("arch", ["sm_86", "sm_120"])
def test_kernels_compile_small_and_graph_capturable(cubins, arch):
    """Resource facts that decide capturability: no stack, no spills, tiny static smem, endpoint well under the 4 KiB kernel
    parameter limit (also a static_assert in the header), every kernel present."""
    log = cubins[arch][1]
    blocks = re.split(r"ptxas info\s+: Compiling entry function ", log)[1:]
    assert len(blocks) == len(KERNELS), [b[:60] for b in blocks]
    for b in blocks:
        name = re.match(r"'_Z\d+(\w+?)(?:18|P|i)", b)
        assert "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads" in b, b
        smem = re.search(r"(\d+) bytes smem", b)
        # regr-1031: 260 B (4 + 64 x 4 + 8 + alignment) -- the DOOR-ROWS kernels (71a0c8514 formhp-fenster-1027) keep the row list in static smem (s_row[FORMHP_DOOR_ROWS_MAX]);
        # formhp-sitze16-1110: FORMHP_DOOR_ROWS_MAX is the one row cap (256), so 4 + 256 x 4 + 8 + alignment
        from flliper.srt.formhp_rows import DOOR_ADAPTER_MAX_ROWS as _cap
        assert (int(smem.group(1)) if smem else 0) <= 4 * _cap + 16
        regs = int(re.search(r"Used (\d+) registers", b).group(1))
        assert regs <= 64, (name, regs)
        cm = re.search(r"(\d+) bytes cmem\[0\]", b)
        if cm:
            assert int(cm.group(1)) <= 4096


@needs_nvcc
def test_kernels_use_the_intended_memory_instructions(cubins):
    ptx = cubins["ptx"]
    for need in ("ld.acquire.sys.global.u64", "ld.relaxed.sys.global.u64", "ld.mmio.relaxed.sys.global.u64",
                 "st.release.sys.global.u64", "st.relaxed.sys.global.u64", "fence.acq_rel.sys", "%globaltimer",
                 "st.global.wt.v4.u32", "ld.global.cv.v4.u32"):
        assert need in ptx, need
    assert re.search(r"(fence\.sc\.sys|membar\.sys)", ptx)  # __threadfence_system
    assert re.search(r"atom(\.sys)?\.global(\.sys)?\.cas\.b64|atom\.sys\.global\.cas\.b64", ptx)  # atomicCAS_system claim
    if os.path.exists(CUOBJDUMP):
        sass = subprocess.run([CUOBJDUMP, "-sass", cubins["sm_86"][0]], capture_output=True, text=True, check=True).stdout
        for need in ("LDG.E.64.STRONG.SYS", "STG.E.64.STRONG.SYS", "ATOMG.E.CAS.64.STRONG.SYS", "MEMBAR.ALL.SYS"):
            assert need in sass, need
        sass120 = subprocess.run([CUOBJDUMP, "-sass", cubins["sm_120"][0]], capture_output=True, text=True, check=True).stdout
        assert "STRONG.SYS" in sass120 and "MEMBAR.ALL.SYS" in sass120


def _strip_comments(text):
    return re.sub(r"/\*.*?\*/", "", re.sub(r"//[^\n]*", "", text), flags=re.S)


def test_launchers_are_plain_one_block_stream_launches():
    src = _strip_comments(open(os.path.join(CSRC, "formhp_door_kernels.cu")).read())
    launches = re.findall(r"<<<([^>]*)>>>", src)
    assert len(launches) == len(KERNELS)  # store, respond, wait, copy (MLP), copy (serial, A/B baseline), wait+copy (fused), round advance,
    # + credit store, wait+copy skip, wait+add rows, add-rows self-test (regr-1031)
    for cfg in launches:
        grid, _block, smem, stream = [p.strip() for p in cfg.split(",")]
        assert grid == "1" and smem == "0" and stream == "stream", cfg
    kern = _strip_comments(open(os.path.join(CSRC, "formhp_door_kernels.cuh")).read()
                           + open(os.path.join(CSRC, "formhp_door_device.cuh")).read())
    for bad in ("cooperative", "cudaMalloc", "cudaMemcpy", "cudaStreamSynchronize", "cudaDeviceSynchronize", "cudaLaunchHostFunc",
                "malloc(", "printf", "extern __shared__", "atomicAdd"):
        assert bad not in kern and bad not in src, bad


@needs_nvcc
def test_gpu_selftest_builds_for_sm86_and_sm120(tmp_path):
    """The GPU parity program (run later in a window) compiles and links for both architectures, with and without the
    store-kernel fence A/B switch. NOT executed here."""
    srcs = [os.path.join(CSRC, f) for f in ("formhp_door_gpu_selftest.cu", "formhp_door_kernels.cu", "formhp_door_poller.cpp")]
    arch = ["-gencode", "arch=compute_86,code=sm_86", "-gencode", "arch=compute_120,code=sm_120"]
    for tag, extra in (("fence", []), ("nofence", ["-DFORMHP_STORE_FENCE_ALL_THREADS=0"])):
        out = str(tmp_path / f"selftest_{tag}")
        _nvcc([*arch, "-O2", *extra, "-Xcompiler", "-pthread,-Wall", *srcs, "-o", out])
        assert os.path.exists(out)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
