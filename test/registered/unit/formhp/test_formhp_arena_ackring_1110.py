# SPDX-License-Identifier: Apache-2.0
"""arena3 (Image C): ONE ack stream per card (formhp_arena_ackring + VmmFields.attach_ring).

The defect (review, 10.11.): seq counted over ALL arena events, but the host saw only the ack of a ROWS record -> a seq gap after every LAND; after a peer restart seq began at 1 again and
the account dropped every ack as "old". Pinned here: every event is in the stream in seq order (also several between two host reads), an epoch change is named (ev=boot first), a
full ring never blocks and never overwrites and ends in ev=resync with the lost count, a restart re-initialises the file in place.
Real files (tmp_path), real writer + reader; the arena is the real ChunkLedger on the fake VMM driver of v100lend_fakes.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import os
import sys
import time
from unittest import mock

import numpy as np
import pytest
import torch

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import flliper.srt.mem_cache.kv_vmm_backing as backing  # noqa: E402
from flliper.srt import formhp_arena_ackring as AR  # noqa: E402
from flliper.srt import formhp_peer_rows as PR  # noqa: E402
from flliper.srt.layers.moe import formhp_arena_vmm as VM  # noqa: E402

from v100lend_fakes import FakeDriver, _fake_torch  # noqa: E402

SLOT = 1638400


@pytest.fixture
def env():
    drv = FakeDriver()
    with mock.patch.multiple(backing, _driver=lambda: drv, torch=_fake_torch()):
        yield drv


def _fields(env, slots=40, log=None):
    sizes = {"w13": slots * SLOT, "w2": slots * (SLOT // 2)}
    vf = VM.VmmFields(torch.device("cpu"), sizes, kv=backing, tensor_of=lambda f, o, nb, dt, sh: torch.zeros(sh, dtype=dt), log=log or (lambda s: None), demand=True)
    vf.ledger.zero = None
    return vf


def _rows(vf, cap=20, a=0):
    per = {"w13": SLOT, "w2": SLOT // 2}
    return {f: (vf.va(f, a * per[f]), per[f], cap) for f in per}


def _lender(vf, cap=20, layers=2):
    from flliper.srt.layers.moe import formhp_arena_1cat as ING

    per = {"w13": SLOT, "w2": SLOT // 2}
    backend = PR.ReleaseBackend(vf.arena, {f: (vf.va(f), vf.offsets[f], vf.sizes[f]) for f in vf.sizes}, demand=True, events=vf.event)
    ing = object.__new__(ING.V100Ingest)
    ing.cap = {L: cap for L in range(layers)}
    ing.owner = {L: np.full(cap, -1, dtype=np.int32) for L in range(layers)}
    ing.state = {L: np.array([ING.FREE] * cap, dtype=np.int8) for L in range(layers)}
    ing.E, ing.dev = 512, "cpu"
    rows = {L: _rows(vf, cap, L * cap) for L in range(layers)}
    lend = PR.ReleaseLend(backend, {L: (0, PR.SimpleLayout(r)) for L, r in rows.items()}, 3, ing, layers={L: (L * cap, cap) for L in range(layers)}, nsh=1, per_sub_vmm=per,
                          logf=lambda m: None)
    return lend, rows


def test_every_event_is_in_the_stream_in_seq_order_also_when_many_lie_between_two_host_reads(env, tmp_path):
    said = []
    vf = _fields(env, log=said.append)
    w = vf.attach_ring(str(tmp_path), 3)
    assert w is not None and os.path.basename(w.path) == "formhp-arena-r3.ring"             # generic name: no "v100" in it
    rd = AR.AckRingReader(AR.ring_path(str(tmp_path), 3))
    lend, rows = _lender(vf)
    first = rd.drain()
    assert [a["ev"] for a in first] == ["boot"] and first[0]["seq"] == 1 and first[0]["new_epoch"] is True and first[0]["committed_bytes"] == 0
    # a burst between two reads: LANDs, a discard, LEND, RETURN, a NACK, a refused LAND, a refused release
    for s in (0, 1, 2, 7):
        VM.claim_slot(vf, rows[0], s, layer=0)
    VM.release_slots(vf, rows[0], [0, 1], layer=0)
    lend.apply(PR.rows_cells(3, {0: 10, 1: 10}), PR.OP_LEND | (1 << 2))
    lend.apply(PR.rows_cells(3, {0: 10, 1: 10}), PR.OP_RETURN | (1 << 2))
    lend.apply(PR.rows_cells(3, {9: 1}), PR.OP_LEND | (1 << 2))                              # NACK: unknown layer
    real = vf.ledger.claim
    vf.ledger.claim = lambda f, lo, hi: (_ for _ in ()).throw(VM.ArenaCommitRefused("no memory", "OOM"))
    with pytest.raises(VM.ArenaCommitRefused):
        VM.claim_slot(vf, rows[1], 15, layer=1)
    vf.ledger.claim = real
    with pytest.raises(ValueError):
        VM.release_slots(vf, rows[0], [11], layer=0)
    got = rd.drain()
    assert [a["seq"] for a in got] == list(range(2, 2 + len(got)))                           # gapless, monotonic, no event missing
    assert [a["ev"] for a in got] == ["land"] * 4 + ["release_many", "lend", "return", "lend_nack", "land_nack", "release_nack"], [a["ev"] for a in got]
    assert all(a["epoch"] == w.epoch for a in got) and not any(a.get("new_epoch") for a in got)
    run = 0
    for a in got:                                                                            # the account books ONLY deltas: the sum is the arena's committed bytes after every ack
        run += a["delta_bytes"]
        assert run == a["committed_bytes"], a
    assert run == vf.ledger.committed_bytes()
    assert rd.drain() == [] and not rd.pending()
    # the ROWS record's own ack is a COPY of a stream entry (same seq): the account sees each seq once
    res = lend.apply(PR.rows_cells(3, {0: 10}), PR.OP_LEND | (1 << 2))
    nxt = rd.drain()
    assert [a["ev"] for a in nxt] == ["lend"] and nxt[0]["seq"] == res.arena["seq"]


def test_a_new_epoch_starts_at_seq_1_with_ev_boot_and_the_reader_names_it(env, tmp_path):
    vf = _fields(env)
    vf.attach_ring(str(tmp_path), 4, epoch=111)
    rd = AR.AckRingReader(AR.ring_path(str(tmp_path), 4))
    rows = _rows(vf)
    VM.claim_slot(vf, rows, 0, layer=0)
    a = rd.drain()
    assert [(x["ev"], x["seq"], x["epoch"]) for x in a] == [("boot", 1, 111), ("land", 2, 111)] and a[0]["new_epoch"]
    VM.claim_slot(vf, rows, 3, layer=0)                                                      # the peer "restarts": a NEW arena object over the SAME file, seq 1 again
    committed_before = vf.ledger.committed_bytes()
    vf2 = _fields(env)
    vf2.attach_ring(str(tmp_path), 4, epoch=222)
    b = rd.drain()
    assert b and b[0]["ev"] == "boot" and b[0]["seq"] == 1 and b[0]["epoch"] == 222 and b[0]["new_epoch"] is True and b[0]["committed_bytes"] == 0
    assert rd.epochs == 2 and committed_before > 0 and vf2.seq == 1
    VM.claim_slot(vf2, _rows(vf2), 0, layer=0)
    c = rd.drain()
    assert [(x["ev"], x["seq"], x["epoch"]) for x in c] == [("land", 2, 222)] and not c[0].get("new_epoch")


def test_the_boot_entry_carries_the_committed_bytes_of_the_moment(env, tmp_path):
    vf = _fields(env)
    VM.claim_slot(vf, _rows(vf), 0, layer=0)                                                 # an event BEFORE the ring: the stream starts with the real stand, not with 0
    vf.attach_ring(str(tmp_path), 5)
    rd = AR.AckRingReader(AR.ring_path(str(tmp_path), 5))
    a = rd.drain()
    assert a[0]["ev"] == "boot" and a[0]["seq"] == 1 and a[0]["committed_bytes"] == vf.ledger.committed_bytes() > 0
    assert vf.seq == 1


def test_a_full_ring_never_blocks_never_overwrites_and_ends_in_a_named_resync(env, tmp_path):
    said = []
    vf = _fields(env, log=said.append)
    vf.attach_ring(str(tmp_path), 6, capacity=8)
    rd = AR.AckRingReader(AR.ring_path(str(tmp_path), 6))
    rows = _rows(vf, 20)
    t0 = time.perf_counter()
    for i in range(30):                                                                      # the host reads nothing: 1 boot + 29 events into 8 entries
        VM.claim_slot(vf, rows, i % 20, layer=0) if i < 20 else VM.release_slots(vf, rows, [i - 20], layer=0)
    assert time.perf_counter() - t0 < 5, "a full ring must not stall the arena"
    assert vf.ring.lost_total == 30 - 7 and any("FORMHP-ARENA-RING FULL" in s for s in said)
    got = rd.drain()
    assert [a["seq"] for a in got] == [1, 2, 3, 4, 5, 6, 7, 8] and all(a["ev"] in ("boot", "land") for a in got)    # the first 8 are intact (nothing overwritten)
    VM.claim_slot(vf, rows, 12, layer=0)                                                     # room again: the next entry is the resync
    after = rd.drain()
    assert [a["ev"] for a in after] == ["resync"] and after[0]["lost"] == 30 - 7 and after[0]["seq"] == 32      # events 9..31 were dropped; this one is seq 32
    assert after[0]["committed_bytes"] == vf.ledger.committed_bytes() and any("FORMHP-ARENA-RING RESYNC" in s for s in said)
    VM.claim_slot(vf, rows, 13, layer=0)
    nxt = rd.drain()
    assert [a["ev"] for a in nxt] == ["land"] and nxt[0]["seq"] == after[0]["seq"] + 1 and "lost" not in nxt[0]


def test_seq_runs_on_over_lost_events_so_the_account_sees_the_hole_only_through_the_resync_entry(env, tmp_path):
    vf = _fields(env)
    vf.attach_ring(str(tmp_path), 7, capacity=4)
    rd = AR.AckRingReader(AR.ring_path(str(tmp_path), 7))
    rows = _rows(vf, 20)
    for i in range(10):
        VM.claim_slot(vf, rows, i, layer=0)
    rd.drain()
    VM.claim_slot(vf, rows, 11, layer=0)
    e = rd.drain()[0]
    assert e["ev"] == "resync" and e["seq"] == 12 and e["lost"] == 7               # events 5..11 dropped (boot 1, 2..4 written); the event that finds room (seq 12) is the resync


def test_a_missing_or_not_ready_file_is_an_empty_stream_not_an_error(tmp_path):
    rd = AR.AckRingReader(str(tmp_path / "formhp-arena-r9.ring"))
    assert rd.drain() == [] and not rd.pending()
    (tmp_path / "formhp-arena-r9.ring").write_bytes(b"\0" * 64)
    assert rd.drain() == [] and not rd.pending()


def test_a_restart_reinitialises_the_file_in_place_a_mapped_reader_follows(env, tmp_path):
    w1 = AR.AckRingWriter(AR.ring_path(str(tmp_path), 2), 1, capacity=16, boot_ack={"ev": "boot", "committed_bytes": 0})
    rd = AR.AckRingReader(AR.ring_path(str(tmp_path), 2))
    w1.push({"ev": "land", "seq": 2, "layer": 1, "slots": 1, "delta_bytes": 2 << 20, "committed_bytes": 2 << 20})
    assert [a["seq"] for a in rd.drain()] == [1, 2]
    size = os.path.getsize(AR.ring_path(str(tmp_path), 2))
    w2 = AR.AckRingWriter(AR.ring_path(str(tmp_path), 2), 2, capacity=16, boot_ack={"ev": "boot", "committed_bytes": 0})
    assert os.path.getsize(AR.ring_path(str(tmp_path), 2)) == size               # same file, never shortened under a mapped reader
    got = rd.drain()
    assert [(a["ev"], a["epoch"]) for a in got] == [("boot", 2)] and got[0]["new_epoch"]


def test_the_ack_dict_keys_are_the_accounts_keys_plus_epoch(env, tmp_path):
    vf = _fields(env)
    vf.attach_ring(str(tmp_path), 8)
    rd = AR.AckRingReader(AR.ring_path(str(tmp_path), 8))
    rd.drain()
    VM.claim_slot(vf, _rows(vf), 0, layer=4)
    a = rd.drain()[0]
    for k in ("ev", "layer", "slots", "delta_bytes", "committed_bytes", "committed_mib", "experts_mib", "seq", "epoch"):
        assert k in a, k
    assert a["layer"] == 4 and a["slots"] == 1 and a["experts_mib"] > 0


def test_the_peer_attaches_the_ring_when_it_builds_the_lend_and_the_names_are_generic():
    import inspect

    from flliper.srt.layers.moe import formhp_v100_peer as vp

    assert "attach_ring(self.shm_dir, self.rank)" in inspect.getsource(vp.V100Peer._build_lend)
    assert "v100" not in os.path.basename(AR.ring_path("/x", 1))
    src = open(VM.__file__).read()
    assert "from flliper" not in src and "import flliper" not in src                         # the arena module still loads by path under the lean guard
