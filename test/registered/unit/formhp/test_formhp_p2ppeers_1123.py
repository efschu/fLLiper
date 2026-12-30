# SPDX-License-Identifier: Apache-2.0
"""formhp-p2ppeers-1123: the 3080s bind EACH OTHER's expert arena through BAR1 (the path the 5090 has had since 28.10.). CPU only, plain pytest.

``open_adopted_regions`` was general
all along (``sources``); the one call named only the 5090 (``sources=[host_rank]``). Now the 3080 seats are OPTIONAL sources: a phase of its own after
the mandatory one, whose failure never takes the 5090's lanes away; and a boot probe proves every directed 3080 -> 3080 pair before anything uses it.

The collectives run here as THREADS, one per rank, over a gather that blocks until every rank contributed -- a rank that leaves a collective early or
gathers once more than the others hangs the test (the boot's failure shape), it does not pass silently.
"""

from __future__ import annotations

import ctypes
import inspect
import os
import threading
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest
import torch

from flliper.srt.distributed.device_communicators import barlink_user_region as ur
from flliper.srt.layers.moe import formhp_swap_direct as sd

SLOT = ur.USER_REGION_CHECK_SLOT
CPU = torch.device("cpu")


class World:
    """A gather over ``n`` rank threads: call k of every rank meets call k of the others (a barrier per call)."""

    def __init__(self, n: int):
        self.n = n
        self.cond = threading.Condition()
        self.calls = {}
        self.tls = threading.local()
        self.count = [0] * n

    def gather(self, obj):
        r = self.tls.rank
        with self.cond:
            k = self.count[r]
            self.count[r] += 1
            box = self.calls.setdefault(k, {})
            box[r] = obj
            self.cond.notify_all()
            if not self.cond.wait_for(lambda: len(box) == self.n, timeout=20):
                raise TimeoutError(f"rank {r}: gather {k} met only ranks {sorted(box)} -- the collective is out of step")
            return [box[i] for i in range(self.n)]

    def run(self, fn):
        out, errs = [None] * self.n, [None] * self.n

        def body(r):
            self.tls.rank = r
            try:
                out[r] = fn(r)
            except BaseException as exc:  # noqa: BLE001
                errs[r] = exc

        ths = [threading.Thread(target=body, args=(r,)) for r in range(self.n)]
        for t in ths:
            t.start()
        for t in ths:
            t.join(30)
        assert not any(t.is_alive() for t in ths), "a rank hangs in a collective"
        for e in errs:
            if e is not None:
                raise e
        return out


class FakeCuda:
    """``memcpy_async`` as a synchronous host copy (the stand-in BAR1 is the other rank's tensor in this process)."""

    def __init__(self):
        self.copies = 0

    def memcpy_async(self, dst, src, n, stream):
        ctypes.memmove(int(dst), int(src), int(n))
        self.copies += 1


class FakeBinder:
    def __init__(self, allocs, fail=None):
        self.allocs, self.fail, self.bound, self.unbound = allocs, fail, [], []

    def _bind_region(self, owner, bdf, fd, kind, size):
        if self.fail:
            raise RuntimeError(self.fail)
        m = types.SimpleNamespace(dev_ptr=int(self.allocs[owner][int(fd)].data_ptr()), owner=owner, kind=kind)
        self.bound.append(m)
        return m

    def _resolve_region(self, m):
        self.unbound.append(m)


def _world3(alloc_bytes=4 * SLOT + 4096):
    """Rank 0 = the 5090 (owns nothing), ranks 1 / 2 = the 3080s with two allocations each; check area at the tail."""
    allocs = {0: [], 1: [torch.zeros(alloc_bytes, dtype=torch.uint8) for _ in range(2)], 2: [torch.zeros(alloc_bytes, dtype=torch.uint8) for _ in range(2)]}
    return allocs, alloc_bytes - 3 * SLOT


def _run_optional(monkeypatch, fail_rank=None, corrupt=False):
    import torch.distributed as dist

    w = World(3)
    allocs, c_off = _world3()
    monkeypatch.setattr(dist, "all_gather_object", lambda box, obj, group=None: box.__setitem__(slice(None), w.gather(obj)))
    monkeypatch.setattr(ur, "pending_cuda_error", lambda cuda, device=None, **k: "")
    regions, reps, binders = {}, {}, {}

    def rank_fn(r):
        binder = FakeBinder(allocs, fail="cudaHostRegister(IoMemory) failed: 208" if r == fail_rank else None)
        cuda = FakeCuda()
        if corrupt and r == 1:   # rank 1's writes land shifted by one byte: rank 2 must see a wrong pattern
            real = cuda.memcpy_async
            cuda.memcpy_async = lambda d, s_, n, st: real(d + (1 if n == SLOT else 0), s_, n - (1 if n == SLOT else 0), st)
        region = types.SimpleNamespace(cuda=cuda, binder=binder, peers={}, opt_sources=[], fence_word=torch.zeros(1, dtype=torch.int32),
                                       own_tensor=lambda i, _r=r: allocs[_r][i])
        owned = [(int(t.data_ptr()), 0, int(t.numel()), c_off) for t in allocs[r]]
        sizes = [[int(t.numel()) for t in allocs[k]] for k in range(3)]
        checks = [[c_off for _ in allocs[k]] for k in range(3)]
        foreign = [[0, 1] for _ in range(3)]   # the "fd" of allocation i of an owner = i
        rep = {}
        ur._bind_optional(None, region, [1, 2], foreign, ["b0", "b1", "b2"], sizes, checks, owned, 3, r, CPU, "formhp-arena", rep)
        regions[r], reps[r], binders[r] = region, rep, binder
        return region

    w.run(rank_fn)
    return regions, reps, binders, allocs, c_off


def test_the_3080s_bind_each_other_and_the_5090_binds_nothing_new(monkeypatch):
    regions, reps, binders, allocs, c_off = _run_optional(monkeypatch)
    assert [regions[r].opt_sources for r in range(3)] == [[1, 2]] * 3                # one verdict on every rank
    assert sorted(regions[1].peers) == [(2, 0), (2, 1)] and sorted(regions[2].peers) == [(1, 0), (1, 1)]
    assert regions[0].peers == {} and binders[0].bound == []                          # the 5090 is no optional source: its mappings are the mandatory phase's
    assert regions[1].peers[(2, 1)].dev_ptr == int(allocs[2][1].data_ptr())           # the mapping of the OTHER card's allocation
    assert all(reps[r]["peer_reason"] == "" for r in range(3))
    for r in (1, 2):                                                                  # every check area is zero again (it is the arena's tail)
        for t in allocs[r]:
            assert int(t[c_off:].abs().sum()) == 0
    assert all(not b.unbound for b in binders.values())


def test_one_3080_cannot_bind_then_no_rank_holds_an_optional_mapping_and_nothing_raises(monkeypatch):
    regions, reps, binders, _allocs, _c = _run_optional(monkeypatch, fail_rank=2)
    assert [regions[r].opt_sources for r in range(3)] == [[], [], []]
    assert all(regions[r].peers == {} for r in range(3))
    assert len(binders[1].bound) == 2 and len(binders[1].unbound) == 2                # rank 1 bound, then gave its two mappings back
    assert all("rank 2" in reps[r]["peer_reason"] and "208" in reps[r]["peer_reason"] for r in range(3))


def test_a_pattern_that_landed_wrong_is_seen_by_the_owner_and_undoes_every_optional_mapping(monkeypatch):
    regions, reps, binders, _allocs, _c = _run_optional(monkeypatch, corrupt=True)
    assert all(regions[r].opt_sources == [] and regions[r].peers == {} for r in range(3))
    assert all("rank 1 -> rank 2" in reps[r]["peer_reason"] and "bytes differ" in reps[r]["peer_reason"] for r in range(3))
    assert len(binders[2].unbound) == 2


def test_the_mandatory_phase_is_untouched_and_the_optional_one_comes_after_it():
    src = inspect.getsource(ur.open_adopted_regions)
    assert src.index('rep["stage"], rep["reason"] = "ok", ""') < src.index("_bind_optional(")    # the region stands before the optional phase starts
    body = inspect.getsource(ur._bind_optional)
    assert "region.close()" not in body and "return fail(" not in body                 # it can never take the mandatory mappings away
    assert body.count("dist.all_gather_object(") == 2                                  # every rank gathers exactly twice, whatever happened locally
    one = inspect.getsource(sd.open_swap_direct)
    assert "sources=[host_rank]" in one and "optional_sources=(seats if peers_on() and len(seats) > 1 else ())" in one


def test_probe_rounds_every_directed_pair_once_and_one_writer_per_tail():
    assert sd.peer_rounds(2) == [[(0, 1), (1, 0)]]
    for n in (2, 3, 4, 5):
        rounds = sd.peer_rounds(n)
        pairs = [p for rnd in rounds for p in rnd]
        assert sorted(pairs) == sorted((a, b) for a in range(n) for b in range(n) if a != b)
        for rnd in rounds:
            assert sorted(t for _s, t in rnd) == list(range(n))                       # every tail written by exactly one seat in a round
    assert sd.peer_rounds(1) == []


#: bytes of one field of an expert here: the probe writes its material until 256 MiB have gone over
ROW = 1 << 16


def _mods(seed):
    g = torch.Generator().manual_seed(seed)
    return {l: types.SimpleNamespace(**{name: torch.randint(0, 255, (3, ROW), dtype=torch.uint8, generator=g) for _f, name in sd._field_params()})
            for l in range(2)}


def _run_probe(monkeypatch, probe_result=True, opt=(1, 2), garble=False):
    w = World(3)
    monkeypatch.setenv(sd.ADDR_CHECK_ENV, "0")
    monkeypatch.setattr(sd, "_gather", lambda group, obj: w.gather(obj))
    from flliper.srt.layers.moe import formhp_swap_engine as se

    monkeypatch.setattr(se, "prepare", lambda devices=(), wait=False: None)
    seats = [1, 2]
    n_b = sd.SELFTEST_EXPERTS * ROW * len(sd._field_params())
    tails = {r: torch.zeros(n_b + 64, dtype=torch.uint8) for r in seats}
    every = {0: ({}, {}, (-1, -1)), 1: ({}, {}, (0, 8)), 2: ({}, {}, (0, 8))}
    lanes_of, probed = {}, []

    def rank_fn(r):
        cuda = FakeCuda()
        if garble and r == 1:
            real = cuda.memcpy_async

            def bad(d, s_, n, st, _real=real):
                _real(d, s_, n, st)
                if n == n_b and any(int(d) == int(tails[t].data_ptr()) + 8 for t in seats):
                    ctypes.memset(int(d) + 3, 0x5A, 1)      # one byte of what rank 1 wrote lands wrong
            cuda.memcpy_async = bad
        region = types.SimpleNamespace(opt_sources=list(opt), ptr=lambda owner, i: int(tails[owner].data_ptr()), fence=lambda owner, stream=None: None,
                                       own_tensor=lambda i, _r=r: tails[_r])
        lanes = types.SimpleNamespace(sm_area={}, peer_seats=["unset"], peer_why="unset", peer_rate="")

        def d2d(seat, _r=r):
            probed.append((_r, seat))
            return probe_result if not isinstance(probe_result, dict) else probe_result[_r]

        lanes.d2d_probe = d2d
        sd._peer_probe(None, CPU, lanes, region, every, seats, r, 0, _mods(r), lambda: 0, cuda, {})
        lanes_of[r] = lanes
        return lanes

    w.run(rank_fn)
    return lanes_of, probed, tails


def test_the_probe_writes_the_other_cards_tail_bit_exact_and_names_the_seats(monkeypatch):
    lanes, probed, tails = _run_probe(monkeypatch)
    assert lanes[1].peer_seats == [1] and lanes[2].peer_seats == [0]                  # a 3080: the OTHER seat
    assert lanes[0].peer_seats == [0, 1]                                              # the 5090: the seats that have the path among each other
    assert all(lanes[r].peer_why == "" for r in range(3))
    assert sorted(probed) == [(1, 1), (2, 0)]                                         # the moves probe on every directed pair, by its writer
    n = sd.SELFTEST_EXPERTS
    assert torch.equal(tails[2][8:8 + sd._arena_bytes(_mods(1), n).numel()], sd._arena_bytes(_mods(1), n))   # rank 1's experts lie in rank 2's tail
    assert torch.equal(tails[1][8:8 + sd._arena_bytes(_mods(2), n).numel()], sd._arena_bytes(_mods(2), n))
    assert 1 in lanes[2].sm_area or 0 in lanes[2].sm_area                             # the moves probe got its material
    assert "raw: write" in lanes[1].peer_rate and "GB/s" in lanes[1].peer_rate


def test_a_wrong_byte_on_the_way_is_refused_on_every_rank_and_leaves_no_lazy_probe(monkeypatch):
    lanes, probed, _t = _run_probe(monkeypatch, garble=True)
    assert all(lanes[r].peer_seats == [] for r in range(3))
    assert all("rank 1 -> rank 2" in lanes[r].peer_why and "differing" in lanes[r].peer_why for r in range(3))
    assert probed == []                                                               # the moves probe never ran over a path that is not bit-exact
    assert lanes[1].sm_area == {} and lanes[2].sm_area == {}                          # a 3080 never retries lazily (it could meet the 5090's probe in the tail)


def test_a_moves_probe_that_does_not_pass_switches_the_pair_path_off_uniformly(monkeypatch):
    lanes, _p, _t = _run_probe(monkeypatch, probe_result={1: True, 2: None})
    assert all(lanes[r].peer_seats == [] for r in range(3))
    assert all("moves probe did not pass on rank(s) [2]" in lanes[r].peer_why for r in range(3))


def test_no_optional_binding_no_probe_and_the_reason_is_kept(monkeypatch):
    lanes, probed, _t = _run_probe(monkeypatch, opt=())
    assert probed == [] and all(lanes[r].peer_seats == [] for r in range(3))
    assert all(lanes[r].peer_why for r in range(3))


def test_switch_default_on_and_named():
    assert sd.peers_on() is True
    os.environ[sd.PEERS_ENV] = "0"
    try:
        assert sd.peers_on() is False
    finally:
        del os.environ[sd.PEERS_ENV]
    assert sd.PEERS_ENV == "FLLIPER_FORMHP_SWAP_P2P_PEERS"
