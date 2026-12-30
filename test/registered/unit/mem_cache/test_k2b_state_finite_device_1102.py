# SPDX-License-Identifier: Apache-2.0
"""K2B-1102: the GDN state's finite check runs ON THE DEVICE, on the copy stream, before the D2H (module
``flliper.srt.mem_cache.state_finite``); the L2 slot carries the answer as a bit and the L3 writers read only that bit.
The same reduction after a load's H2D strikes a poisoned stem (file moved aside only if inode and mtime still match).

THE METAL (02.11.): 83 GDN states in L3 held NaN; L3-CSUM blessed them, every later boot restored NaN from layer 4 on.
Strand 1's first form scanned each ~115 MB blob on the CPU in the writer; this keeps its layout registration, sidecar
fields, load move-aside and tests (test_l3_state_finite_1102.py, the host fallback for UNKNOWN bits) and moves the
check onto the device. CPU only: torch CPU tensors stand in for the device state; events are host doubles.
"""
from __future__ import annotations

import os
import threading
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.mem_cache import hicache_storage as hs  # noqa: E402
from flliper.srt.mem_cache import state_finite as sf  # noqa: E402

L, SLOTS, ROWS = 6, 16, 8
TOTAL = 4096   # a registered state layout size (the writer only checks registered layouts)


class Ev:
    def __init__(self, *a, **k):
        self.done = threading.Event()

    def record(self, *a):
        self.done.set()

    def query(self):
        return self.done.is_set()

    def synchronize(self):
        self.done.wait(5)


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setattr(sf, "_event_factory", lambda: Ev)
    monkeypatch.setattr(sf, "_REG", {})
    monkeypatch.setitem(hs._STATE_LAYOUTS, TOTAL, [[(0, 16, 4, "f4")]])
    monkeypatch.delenv("FLLIPER_FORMHP_L3_STATE_FINITE", raising=False)


def _state():
    temporal = torch.randn(L, ROWS, 3, 4)
    conv = torch.randn(L, ROWS, 5, 2)
    return temporal, conv


def _pool(arena):
    pool = types.SimpleNamespace(arena=arena, arena_slots=SLOTS)
    sf.register(arena, pool)
    return pool


def _arena():
    return types.SimpleNamespace(slots=SLOTS, slot_stem=lambda s: "stem-%d.mamba_x" % s,
                                 slot_view=lambda s, n: (_ for _ in ()).throw(AssertionError("host scan of a slot with a bit")))


def test_device_check_sets_the_slot_bit_before_the_d2h():
    """A finite state -> FINITE; layer 3 poisoned (one NaN in the conv rows, one inf in temporal) -> NON-FINITE, first
    bad layer 3, 2 values. RED before: no device check existed (strand 1 scanned on the CPU in the writer)."""
    arena = _arena()
    pool = _pool(arena)
    temporal, conv = _state()
    assert sf.check_before_d2h(pool, temporal, conv, torch.tensor([2]), torch.tensor([5]))
    temporal[3, 1, 0, 0] = float("inf")
    conv[3, 1, 4, 1] = float("nan")
    conv[5, 6, 0, 0] = float("nan")   # a row the next op does not copy
    assert sf.check_before_d2h(pool, temporal, conv, torch.tensor([7]), torch.tensor([1]))
    assert sf.verdict(arena, 2) == (sf.FINITE, -1, 0)
    assert sf.verdict(arena, 7) == (sf.NONFINITE, 3, 2)
    assert sf.verdict(arena, 9) == (sf.UNKNOWN, -1, 0)   # no check on record


def test_230ad_register_before_the_pool_knows_its_arena_still_sizes_the_bits():
    """Boot 230ad (26a8d4108): ``ArenaMambaPoolHost.bind`` registers BEFORE it sets ``self.arena`` / ``arena_slots``;
    the bit arrays were sized 0 and all 8 armed anchors read UNKNOWN at the write-behind (``L3-STATE-FINITE
    unverified``). RED before: verdict UNKNOWN. Now sized by the registered arena (and grown on demand)."""
    arena = _arena()
    pool = types.SimpleNamespace(arena=None, arena_slots=0)   # the pool as bind leaves it at the register call
    sf.register(arena, pool)
    pool.arena, pool.arena_slots = arena, SLOTS
    temporal, conv = _state()
    assert sf.check_before_d2h(pool, temporal, conv, torch.tensor([4]), torch.tensor([0]))
    assert sf.verdict(arena, 4) == (sf.FINITE, -1, 0)
    # a slot beyond the registered size (arena grown / re-bound) grows the arrays instead of reading UNKNOWN forever
    assert sf.check_before_d2h(pool, temporal, conv, torch.tensor([SLOTS + 3]), torch.tensor([1]))
    assert sf.verdict(arena, SLOTS + 3)[0] == sf.FINITE


def test_review38_forget_during_a_growth_is_never_lost(monkeypatch):
    """Review 38: ``forget_slot`` (a re-claimed slot: its old FINITE bit no longer describes its bytes) racing a growth of
    the arrays in ``check_before_d2h``. The growth is held after its copy, before the swap, until the forget has run (or 0.5 s). RED
    before (no lock in forget_slot): the UNKNOWN went into the old array, the swap dropped it, the slot stayed FINITE."""
    import numpy as np

    arena = _arena()
    pool = _pool(arena)
    temporal, conv = _state()
    assert sf.check_before_d2h(pool, temporal, conv, torch.tensor([3]), torch.tensor([0]))
    assert sf.verdict(arena, 3)[0] == sf.FINITE
    in_growth, forgot = threading.Event(), threading.Event()
    real_cat = np.concatenate
    held = []

    def cat(arrs, *a, **k):
        out = real_cat(arrs, *a, **k)   # the copy is taken ...
        if not held:                     # ... and held before the growth swaps it in (the lost-update window)
            held.append(1)
            in_growth.set()
            forgot.wait(0.5)   # with the lock the forget cannot run now: the growth goes on after the timeout
        return out

    monkeypatch.setattr(np, "concatenate", cat)

    def _forget():
        in_growth.wait(5)
        sf.forget_slot(arena, 3)
        forgot.set()

    t = threading.Thread(target=_forget)
    t.start()
    assert sf.check_before_d2h(pool, temporal, conv, torch.tensor([SLOTS + 5]), torch.tensor([1]))   # grows the arrays
    t.join(5)
    monkeypatch.setattr(np, "concatenate", real_cat)
    assert held, "the growth did not run"
    assert sf.verdict(arena, 3)[0] == sf.UNKNOWN, "the forget of a re-claimed slot was lost in the growth"


def test_bind_registers_before_it_sets_the_arena_which_is_why_register_sizes_by_arena():
    from pathlib import Path

    from flliper.srt.mem_cache.pool_host import arena_mamba_pool as amp

    bind = Path(amp.__file__).read_text().split("    def bind(", 1)[1].split("\n    def ", 1)[0]
    assert bind.index("_sf.register(arena, self)") < bind.index("self.arena = arena")


def test_the_bit_is_unknown_until_the_check_completed():
    arena = _arena()
    pool = _pool(arena)
    temporal, conv = _state()

    class Late(Ev):
        def record(self, *a):
            pass   # the copy stream has not reached the event yet
    sf._event_factory = lambda: Late
    sf.check_before_d2h(pool, temporal, conv, torch.tensor([4]), torch.tensor([0]))
    assert sf.verdict(arena, 4)[0] == sf.UNKNOWN
    pool._finite_state["pending"][0][0].done.set()
    assert sf.verdict(arena, 4)[0] == sf.FINITE


def test_writer_reads_only_the_bit_and_never_persists_a_poisoned_state(monkeypatch):
    """``_l3_state_gate`` (write-behind + claim-room sink): a FINITE bit is written with ``finite_src=device`` WITHOUT a
    host scan; a NON-FINITE bit is dropped (named, first bad layer); an UNKNOWN bit falls back to strand 1's host check.
    RED before (strand 1's CPU form): every blob was scanned on the host (``slot_view`` raises here)."""
    arena = _arena()
    pool = _pool(arena)
    temporal, conv = _state()
    sf.check_before_d2h(pool, temporal, conv, torch.tensor([1]), torch.tensor([0]))
    conv[2, 3, 0, 0] = float("nan")
    sf.check_before_d2h(pool, temporal, conv, torch.tensor([2]), torch.tensor([3]))
    w = object.__new__(hs.HiCacheFile)
    bad, extras = w._l3_state_gate(arena, [(1, TOTAL, "s1.mamba_x"), (2, TOTAL, "s2.mamba_x")], "test")
    assert bad == {1}
    assert extras[0] == {"finite": True, "finite_src": "device"} and extras[1] is None
    # UNKNOWN: the host check decides (the fallback is counted, never unchecked)
    seen = []
    monkeypatch.setattr(arena, "slot_view", lambda s, n: seen.append(s) or bytes(TOTAL))
    monkeypatch.setattr(hs, "state_check", lambda view, total: {"finite": False, "first_bad_layer": 0, "bad_layers": 1,
                                                                "bad_values": 1, "layer_crc": [0]})
    bad2, _ = w._l3_state_gate(arena, [(9, TOTAL, "s9.mamba_x")], "test")
    assert seen == [9] and bad2 == {0}


def test_kv_pages_are_never_selected_by_size_alone():
    """Only a registered state layout is checked; a KV / QSA page of another size passes untouched."""
    arena = _arena()
    _pool(arena)
    w = object.__new__(hs.HiCacheFile)
    bad, extras = w._l3_state_gate(arena, [(3, 32768, "k3")], "test")
    assert bad == set() and extras == [None]


def test_a_same_sized_non_state_blob_is_never_checked_on_write_or_load():
    """Review 35: selection by stem KIND, not byte size alone. A KV / QSA page whose size equals a registered
    state layout (TOTAL) and whose slot has no device bit is neither scanned on the write (``slot_view`` raises) nor on
    the load. RED before: ``int(total) in _STATE_LAYOUTS`` alone selected it."""
    arena = _arena()
    _pool(arena)
    w = object.__new__(hs.HiCacheFile)
    bad, extras = w._l3_state_gate(arena, [(5, TOTAL, "ab12cd_tp1_nf"), (6, TOTAL, "ab12cd.qsa_indexer_kv")], "test")
    assert bad == set() and extras == [None, None]
    assert w._l3_state_load_ok(arena, 5, "ab12cd_tp1_nf", "", TOTAL) is True
    assert hs.is_state_stem("ab12cd.mamba_kv") and not hs.is_state_stem("ab12cd_tp1_nf")


def test_load_side_device_check_strikes_a_poisoned_stem_and_moves_only_the_same_file(tmp_path):
    """After the H2D on the load stream: a non-finite state is named, its stem struck from the L3 index and the evictor,
    and its file moved aside ONLY if inode and mtime still match what the fill read; a rewritten file stays."""
    arena = _arena()
    pool = _pool(arena)
    temporal, conv = _state()
    removed, forgot = [], []
    paths = {s: str(tmp_path / ("stem-%d.mamba_x" % s)) for s in (4, 5)}
    for p in paths.values():
        with open(p, "wb") as f:
            f.write(b"x" * 64)
    backend = types.SimpleNamespace(
        _sharded_path=lambda stem: str(tmp_path / stem),
        _evictor=types.SimpleNamespace(l3_index=types.SimpleNamespace(remove=lambda ks: removed.extend(ks)),
                                       forget=lambda ks: forgot.extend(ks)),
        _l3_fill_stat={})
    for s in (4, 5):
        st = os.stat(paths[s])
        backend._l3_fill_stat["stem-%d.mamba_x" % s] = (st.st_ino, st.st_mtime_ns)
    # stem 5's file is rewritten after the fill read it: not the same file any more
    os.replace(paths[5], paths[5] + ".old")
    with open(paths[5], "wb") as f:
        f.write(b"y" * 64)
    temporal[1, 0, 0, 0] = float("nan")
    temporal[2, 2, 0, 0] = float("nan")
    assert sf.check_after_h2d(pool, temporal, conv, torch.tensor([0, 2]), torch.tensor([4, 5]))
    struck = sf.settle_loads(pool, backend=backend)
    assert struck == ["stem-4.mamba_x", "stem-5.mamba_x"]
    assert removed == struck and forgot == struck
    assert os.path.exists(paths[4] + hs.L3_STATE_BAD_SUFFIX) and not os.path.exists(paths[4])
    assert os.path.exists(paths[5]) and not os.path.exists(paths[5] + hs.L3_STATE_BAD_SUFFIX)


def test_switch_off_arms_nothing(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_L3_STATE_FINITE", "0")
    arena = _arena()
    pool = _pool(arena)
    temporal, conv = _state()
    assert not sf.check_before_d2h(pool, temporal, conv, torch.tensor([1]), torch.tensor([0]))
    assert sf.verdict(arena, 1)[0] == sf.UNKNOWN


def test_the_mamba_arena_pool_checks_before_its_d2h_and_registers_at_bind():
    """Wiring: the check sits in ``ArenaMambaPoolHost.backup_from_device_all_layer`` before the write kernel / the
    per-layer copies (both D2H forms), the load check after ``_load_states_all_layers``' H2D, the registration in bind."""
    from pathlib import Path

    from flliper.srt.mem_cache.pool_host import arena_mamba_pool as amp

    src = Path(amp.__file__).read_text()
    body = src.split("    def backup_from_device_all_layer(", 1)[1].split("\n    def ", 1)[0]
    assert body.index("_sf.check_before_d2h(") < body.index("self._mamba_write_kernel(")
    assert "_sf.check_after_h2d(" in src.split("    def _load_states_all_layers(", 1)[1].split("\n    def ", 1)[0]
    assert "_sf.register(arena, self)" in src.split("    def bind(", 1)[1].split("\n    def ", 1)[0]
