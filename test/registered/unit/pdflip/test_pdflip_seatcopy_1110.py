# SPDX-License-Identifier: Apache-2.0
"""formhp-seatcopy-1110 (CPU only): the seat compaction's state copy allocates nothing.

Befund (A-line probe boot 220316): 'FORMHP-SEATCOMPACT REFUSED reason=error CompactRefused: copy failed before any node moved: OutOfMemoryError: CUDA out of memory.
Tried to allocate 1.37 GiB ... 929.06 MiB is free'. d_seat_compact.execute -> MambaPool.copy_from: ``t[:, dst] = t[:, src]`` -- the advanced index on the right materialises
[layers, n_moves, ...] as a torch tensor past the Hauptverteiler (n_moves x ~110 MiB). ``copy_from_inplace`` copies slot by slot between two views (no temporary): same bytes,
allocation delta 0. The Fancy-index form is the MUTANT these tests are red against.
"""
from __future__ import annotations

import importlib.util
import logging
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402
from torch.utils._python_dispatch import TorchDispatchMode  # noqa: E402

from flliper.srt.pdflip import d_seat_compact as C  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _load(name, mod):
    spec = importlib.util.spec_from_file_location(mod, os.path.join(os.path.dirname(__file__), name))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


T = _load("test_pdflip_d_seat_compact_0930.py", "_t_compact_sc")


class _Allocs(TorchDispatchMode):
    """Records every NEW storage an op creates (an output whose storage is none of the pool's own) and every advanced-index gather."""

    def __init__(self, own):
        super().__init__()
        self.own = own
        self.new_bytes = 0
        self.gathers = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        name = str(func)
        if "index" in name and "put" not in name and "copy" not in name:
            self.gathers += 1
        for o in (out if isinstance(out, (tuple, list)) else (out,)):
            if isinstance(o, torch.Tensor) and o.numel() and o.untyped_storage().data_ptr() not in self.own:
                self.new_bytes += o.numel() * o.element_size()
        return out


def _own_storages(mp):
    mc = mp.mamba_cache
    return {t.untyped_storage().data_ptr() for t in list(mc.conv) + [mc.temporal]}


def _snapshot(mp):
    mc = mp.mamba_cache
    return [t.clone() for t in list(mc.conv) + [mc.temporal]]


def _slot_numel_bytes(mp):
    mc = mp.mamba_cache
    return sum(t[:, 0].numel() * t.element_size() for t in list(mc.conv) + [mc.temporal])


def test_the_inplace_copy_is_byte_identical_to_the_gather_copy():
    _c1, p1, _n1 = T._tree([10, 20, 30])
    _c2, p2, _n2 = T._tree([10, 20, 30])
    src, dst = [10, 20, 30], [1, 2, 3]
    p1.mamba_pool.copy_from(torch.tensor(src), torch.tensor(dst))
    p2.mamba_pool.copy_from_inplace(src, dst)
    for a, b in zip(_snapshot(p1.mamba_pool), _snapshot(p2.mamba_pool)):
        assert torch.equal(a, b)
    for d, s in zip(dst, src):                                 # and the destinations hold exactly the sources
        for x, y in zip(T._bytes_at(p2, d), T._bytes_at(p2, s)):
            assert torch.equal(x, y)


def test_the_inplace_copy_allocates_nothing_the_gather_copy_allocates_n_moves_slots():
    _c, pool, _n = T._tree([10, 20, 30])
    mp = pool.mamba_pool
    own = _own_storages(mp)
    with _Allocs(own) as rec_old:
        mp.copy_from(torch.tensor([10, 20, 30]), torch.tensor([1, 2, 3]))
    assert rec_old.gathers >= 1 and rec_old.new_bytes >= 3 * _slot_numel_bytes(mp)         # the MUTANT form: a temporary of n_moves slots
    with _Allocs(own) as rec_new:
        mp.copy_from_inplace([10, 20, 30], [4, 5, 6])
    assert rec_new.gathers == 0 and rec_new.new_bytes == 0, (rec_new.gathers, rec_new.new_bytes)


def test_execute_copies_through_the_inplace_form_and_moves_the_states(monkeypatch):
    cache, pool, nodes = T._tree([10, 20, 30])
    mal = pool.mamba_allocator
    view = C.TreeView(cache)
    plan, _ = C.plan_for(C.used_ids(mal.slot_used), view.anchors(), 7)
    before = {s: T._bytes_at(pool, s) for s in nodes}
    monkeypatch.setattr(type(pool.mamba_pool), "copy_from", lambda *a, **k: (_ for _ in ()).throw(AssertionError("the gather copy must not run")))
    res = C.execute(cache, mal, view, plan)
    assert res.moved == len(plan.moves) == 3
    for a, d in plan.moves:
        for x, y in zip(before[int(a.slot)], T._bytes_at(pool, int(d))):
            assert torch.equal(x, y)


def test_a_pool_without_the_inplace_copy_falls_back_named_once(monkeypatch, caplog):
    cache, pool, nodes = T._tree([10, 20, 30])
    mal = pool.mamba_allocator
    view = C.TreeView(cache)
    plan, _ = C.plan_for(C.used_ids(mal.slot_used), view.anchors(), 7)
    monkeypatch.setattr(type(pool.mamba_pool), "copy_from_inplace", None)
    C._GATHER_SAID.clear()
    with caplog.at_level(logging.WARNING):
        res = C.execute(cache, mal, view, plan)
    assert res.moved == 3
    assert sum("has no copy_from_inplace" in r.getMessage() for r in caplog.records) == 1


def test_siblings_are_copied_slot_by_slot(monkeypatch):
    _c, pool, _n = T._tree([10, 20, 30])
    mp = pool.mamba_pool
    calls = []

    class Sib:
        def copy_slots(self, s, d):
            calls.append((s.tolist(), d.tolist()))

        def reset_slots(self, i):
            pass

    monkeypatch.setattr(mp, "_slot_siblings", [Sib()], raising=False)
    mp.copy_from_inplace([10, 20], [1, 2])
    assert calls == [([10], [1]), ([20], [2])]                 # one slot of a sibling's state is the most a temporary can be


def test_a_length_mismatch_is_refused_by_name():
    _c, pool, _n = T._tree([10, 20, 30])
    with pytest.raises(ValueError, match="copy_from_inplace"):
        pool.mamba_pool.copy_from_inplace([10, 20], [1])
