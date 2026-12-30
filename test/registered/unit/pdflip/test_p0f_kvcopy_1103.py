"""P0F (Paket 0f, 03.11.): the KV page move off the scheduler thread's blocking path, plus two A/B switches.

THE METAL (230bd, boot ..._3d7bdca996_1103_202913, TP0): ``FORMHP-KV-BACK move 983040->851968 ... mib=1253.5 ms=2475.6
phases_ms=...exec:2393.0`` -- 10 moves, 17.0 s on the scheduler thread (D-DECODE-GAP spans rt_kv 21.6 s); stack (p767 open_ms 2023 /
2031): ``_shrink_to -> kv_down._move_locked -> d_kv_compact.execute_moves -> d_seat_vram.copy:1454`` = ``u8[:, dst] = u8[:, src]``,
one gather building a temporary of the whole move (1.25 GB) on a full card.

THE FIX (``FLLIPER_FORMHP_KVCOPY``, default ``tiled``): upstream's in-place ``copy_all_layer_kv_cache_tiled`` (the kernel of
``MHATokenToKVPool.move_kv_cache``) over whole page blocks, no temporary, the first copy of a process read back; ``chunked`` = the
gather in pieces of bounded temporary; ``off`` = the old one-shot gather.

DANGER DIRECTION: a moved page that is not byte-identical in every layer of every tensor (silent KV corruption). Pinned here on CPU:
every path equals the old gather byte for byte; the tiled path's pointers / strides / page indices are run through a memmove
emulator of the kernel's address arithmetic; a self-test mismatch turns tiled off and the chunked gather redoes the move.
Mutants (red here): stride of one row instead of a page block; layer base without the layer offset; no redo after a failed proof;
chunk bound ignored (one piece); publish switch inverted.
"""
from __future__ import annotations

import ctypes
import os
import re
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.managers import overlap_utils as ou  # noqa: E402
from flliper.srt.pdflip import d_seat_vram as dsv  # noqa: E402


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    for k in (dsv.KVCOPY_ENV, dsv.KVCOPY_CHUNK_ENV, "FLLIPER_FORMHP_PUBLISH_BLOCKING"):
        monkeypatch.delenv(k, raising=False)
    dsv._KVCOPY.update(proven=False, tiled_broken=False, tiled_errors=0, said=False)
    yield
    dsv._KVCOPY.update(proven=False, tiled_broken=False, tiled_errors=0, said=False)


def _geom(name, layers, slots, slot_bytes):
    return dsv.KvTensorGeom(dsv.SlotTensorGeom(name, layers, slots, slot_bytes, layers * slots * slot_bytes), 1, 0)


def _copier(P=4, pages=12, specs=((3, 16), (2, 32))):
    """Tensors [layers, slots, slot_bytes] of random bytes, slots = (pages + 1) * P."""
    g = torch.Generator().manual_seed(7)
    born, tensors = [], {}
    for i, (layers, sb) in enumerate(specs):
        slots = (pages + 1) * P
        t = torch.randint(0, 256, (layers * slots * sb,), dtype=torch.uint8, generator=g)
        born.append((t.data_ptr(), _geom("k%d" % i, layers, slots, sb)))
        tensors[t.data_ptr()] = t
    return dsv.KvPageCopier(born, tensors, P), tensors


def _snapshot(tensors):
    return {k: v.clone() for k, v in tensors.items()}


def _restore(tensors, snap):
    for k, v in tensors.items():
        v.copy_(snap[k])


SRC, DST = [1, 2, 5, 7, 8], [9, 3, 11, 0, 10]   # disjoint, unsorted


def _reference(copier, tensors, snap):
    _restore(tensors, snap)
    n = copier._copy_gather(SRC, DST)
    return n, _snapshot(tensors)


def _equal(a, b):
    return all(torch.equal(a[k], b[k]) for k in a)


def test_chunked_equals_the_old_gather_byte_for_byte(monkeypatch):
    c, tensors = _copier()
    snap = _snapshot(tensors)
    n_ref, ref = _reference(c, tensors, snap)
    for mib in ("64", "0.0001"):                         # one piece / one page per piece
        monkeypatch.setenv(dsv.KVCOPY_CHUNK_ENV, mib)
        _restore(tensors, snap)
        assert c._copy_chunked(SRC, DST) == n_ref
        assert _equal(_snapshot(tensors), ref)


def test_chunked_bounds_the_temporary(monkeypatch):
    """At most chunk bytes of gathered temporary per piece (a 1-byte bound -> one page per piece)."""
    c, tensors = _copier()
    monkeypatch.setenv(dsv.KVCOPY_CHUNK_ENV, "0.000001")
    sizes = []
    real_getitem = torch.Tensor.__getitem__

    def spy(self, idx):
        out = real_getitem(self, idx)
        if isinstance(idx, tuple) and len(idx) == 2 and isinstance(idx[1], torch.Tensor):
            sizes.append(out.numel())
        return out

    monkeypatch.setattr(torch.Tensor, "__getitem__", spy)
    c._copy_chunked(SRC, DST)
    # per tensor: layers * 1 page * P * slot_bytes
    assert sizes and max(sizes) <= max(3 * 4 * 16, 2 * 4 * 32)
    assert len(sizes) == 2 * len(SRC)


def _memmove_launch(calls):
    """The kernel's address arithmetic on host memory: for every layer pointer, row ``tgt[j]`` of ``stride`` bytes <- row ``src[j]``."""

    def launch(data_ptrs, strides, tgt, src, n, cap, cfg):
        calls.append((int(n), int(cap)))
        assert n <= cap
        for l in range(int(data_ptrs.numel())):
            base, stride = int(data_ptrs[l]), int(strides[l])
            for j in range(int(n)):
                ctypes.memmove(base + int(tgt[j]) * stride, base + int(src[j]) * stride, stride)

    return launch


def test_tiled_pointers_strides_and_pages_equal_the_old_gather():
    c, tensors = _copier()
    snap = _snapshot(tensors)
    n_ref, ref = _reference(c, tensors, snap)
    _restore(tensors, snap)
    calls = []
    assert c._copy_tiled(SRC, DST, _launch=_memmove_launch(calls)) == n_ref
    assert _equal(_snapshot(tensors), ref), "every layer of every tensor byte-identical to the old gather"
    assert dsv._KVCOPY["proven"] and not dsv._KVCOPY["tiled_broken"]
    assert all(cap == calls[0][1] for _n, cap in calls), "one Triton specialisation (num_locs_upper fixed)"


def test_tiled_launches_in_pieces_of_cap_pages():
    c, tensors = _copier(P=4, pages=300, specs=((1, 16),))
    calls = []
    src = list(range(0, 150))
    dst = list(range(150, 300))
    c._copy_tiled(src, dst, _launch=_memmove_launch(calls))
    cap = calls[0][1]
    assert [n for n, _ in calls] == [cap] * (150 // cap) + ([150 % cap] if 150 % cap else [])


def test_a_failed_self_test_turns_tiled_off_and_redoes_the_move():
    c, tensors = _copier()
    snap = _snapshot(tensors)
    _n, ref = _reference(c, tensors, snap)
    _restore(tensors, snap)
    c._copy_tiled(SRC, DST, _launch=lambda *a, **k: None)   # a kernel that copied nothing
    assert dsv._KVCOPY["tiled_broken"] is True
    assert _equal(_snapshot(tensors), ref), "the chunked gather redid the move"
    assert c._tiled_ok() is False


def test_dispatch_modes(monkeypatch):
    c, tensors = _copier()
    seen = []
    monkeypatch.setattr(dsv.KvPageCopier, "_copy_gather", lambda self, s, d: seen.append("gather") or 1)
    monkeypatch.setattr(dsv.KvPageCopier, "_copy_chunked", lambda self, s, d: seen.append("chunked") or 1)
    monkeypatch.setattr(dsv.KvPageCopier, "_copy_tiled", lambda self, s, d: seen.append("tiled") or 1)
    monkeypatch.setenv(dsv.KVCOPY_ENV, "off")
    c.copy(SRC, DST)
    monkeypatch.delenv(dsv.KVCOPY_ENV)
    c.copy(SRC, DST)                         # default tiled, but CPU tensors: not tiled-able -> chunked
    monkeypatch.setattr(dsv.KvPageCopier, "_tiled_ok", lambda self: True)
    c.copy(SRC, DST)
    assert seen == ["gather", "chunked", "tiled"]
    assert dsv.kvcopy_mode() == "tiled"


def test_a_tiled_launch_error_falls_back_to_chunked(monkeypatch):
    c, tensors = _copier()
    snap = _snapshot(tensors)
    _n, ref = _reference(c, tensors, snap)
    _restore(tensors, snap)
    monkeypatch.setattr(dsv.KvPageCopier, "_tiled_ok", lambda self: True)

    def boom(self, s, d):
        raise RuntimeError("triton")

    monkeypatch.setattr(dsv.KvPageCopier, "_copy_tiled", boom)
    c.copy(SRC, DST)
    assert _equal(_snapshot(tensors), ref) and dsv._KVCOPY["tiled_errors"] == 1


@pytest.mark.parametrize("path", ["tiled", "chunked"])
def test_a_page_beyond_the_tensor_is_refused(path):
    c, tensors = _copier(pages=4)
    with pytest.raises(dsv.KvCopyRefused):
        if path == "tiled":
            c._copy_tiled([1], [99], _launch=_memmove_launch([]))
        else:
            c._copy_chunked([1], [99])


# ------------------------------------------------------------------------------------------------ (b) publish event blocking
def test_publish_event_blocking_default_on(monkeypatch):
    assert ou._p0f_publish_event_kwargs("cuda:0") == {"blocking": True}
    assert ou._p0f_publish_event_kwargs("cpu") == {}, "torch.cpu.Event has no blocking flag"
    for off in ("0", "off", "false", "no"):
        monkeypatch.setenv("FLLIPER_FORMHP_PUBLISH_BLOCKING", off)
        assert ou._p0f_publish_event_kwargs("cuda:0") == {}


def test_the_deferred_event_is_created_with_the_switch():
    src = Path(ou.__file__).read_text()
    assert ").Event(**_p0f_publish_event_kwargs(self.device))" in src


# ------------------------------------------------------------------------------------------------ (a) NOSYNC stays OUT of the Form B profiles
ROOT = Path(__file__).resolve().parents[4]


@pytest.mark.parametrize("prof", ["nf-nvfp4-b.env", "nf-int4-b.env"])
def test_form_b_profiles_do_not_set_d_cache_nosync(prof):
    """Review p0e-v2-p0f (b): the deferred bound check lets an out-of-pool row into the transfer before it is checked -- a precision
    risk (precision is never traded). Not in the Form B profiles; the device-side mask is an open item."""
    p = ROOT / "tools" / "profiles" / "profconv" / prof
    if not p.exists():
        pytest.skip("profiles not in this tree")
    assert "FLLIPER_PDFLIP_D_CACHE_NOSYNC" not in p.read_text()


# ------------------------------------------------------------------------------------------------ the anchor save's finite count
@pytest.mark.parametrize("mib", ["64", "0.0001", "0"])
def test_grouped_finite_counts_equal_the_per_layer_counts(monkeypatch, mib):
    """Stallcatch (MainThread 6 s in state_finite._counts): layers in groups -- the counts stay exact (NaN, +inf, -inf
    counted per layer and row, temporal + conv), whatever the group size."""
    from flliper.srt.mem_cache import state_finite as sf

    g = torch.Generator().manual_seed(3)
    L, slots = 7, 9
    temporal = torch.randn(L, slots, 4, 5, generator=g)
    conv = torch.randn(L, slots, 3, 2, generator=g)
    temporal[2, 4, 1, 1] = float("nan")
    temporal[6, 4, 0, :] = float("inf")
    conv[0, 1, 2, 0] = float("-inf")
    conv[5, 8, :, :] = float("nan")
    didx = torch.tensor([4, 1, 8], dtype=torch.int64)
    monkeypatch.setenv(sf._GROUP_ENV, "0")
    ref = sf._counts(temporal, conv, didx)
    monkeypatch.setenv(sf._GROUP_ENV, mib)
    got = sf._counts(temporal, conv, didx)
    assert torch.equal(got, ref)
    assert int(ref[2, 0]) == 1 and int(ref[6, 0]) == 5 and int(ref[0, 1]) == 1 and int(ref[5, 2]) == 6


def test_finite_groups_bound_the_transient(monkeypatch):
    from flliper.srt.mem_cache import state_finite as sf

    temporal = torch.zeros(48, 4, 1024)        # 4 KiB per row per layer (float32 1024)
    conv = torch.zeros(48, 4, 256)              # 1 KiB
    monkeypatch.setenv(sf._GROUP_ENV, "0.01")   # 10485 B -> 2 layers of 1 row (5 KiB each)
    assert sf._group_layers(temporal, conv, 1) == 2
    monkeypatch.setenv(sf._GROUP_ENV, "64")
    assert sf._group_layers(temporal, conv, 1) == 48
    monkeypatch.setenv(sf._GROUP_ENV, "0")
    assert sf._group_layers(temporal, conv, 1) == 1


# ------------------------------------------------------------------------------------------------ v2 (review p0e-v2-p0f)
def test_v2_overlapping_source_and_target_take_the_old_gather(monkeypatch):
    """(a) the tiled / chunked copy need disjoint pages; an overlap takes the one-shot gather (reads every source first)."""
    c, tensors = _copier()
    seen = []
    monkeypatch.setattr(dsv.KvPageCopier, "_copy_gather", lambda self, s, d: seen.append("gather") or 1)
    monkeypatch.setattr(dsv.KvPageCopier, "_copy_chunked", lambda self, s, d: seen.append("chunked") or 1)
    monkeypatch.setattr(dsv.KvPageCopier, "_copy_tiled", lambda self, s, d: seen.append("tiled") or 1)
    monkeypatch.setattr(dsv.KvPageCopier, "_tiled_ok", lambda self: True)
    c.copy([1, 2, 3], [3, 4, 5])                 # page 3 is source AND target
    c.copy([1, 2], [4, 5])
    assert seen == ["gather", "tiled"]


def test_v2_overlap_gather_is_correct():
    """The overlap case through the real copy: the result is the old gather's (sources read before any write)."""
    c, tensors = _copier()
    snap = _snapshot(tensors)
    src, dst = [1, 2, 3], [3, 4, 5]
    c._copy_gather(src, dst)
    ref = _snapshot(tensors)
    _restore(tensors, snap)
    c.copy(src, dst)
    assert _equal(_snapshot(tensors), ref)


def test_v2_self_test_checksum_catches_a_write_outside_the_targets():
    """(a) Soll: a kernel that copies the targets right but ALSO writes a non-target page -- the page read-back cannot see it, the
    non-target checksum does: the rank stops by name (KvCopyCorruption, not an Exception)."""
    c, tensors = _copier()
    good = _memmove_launch([])

    def stray(data_ptrs, strides, tgt, src, n, cap, cfg):
        good(data_ptrs, strides, tgt, src, n, cap, cfg)
        base, stride = int(data_ptrs[0]), int(strides[0])
        ctypes.memset(base + 6 * stride, 0x5A, 4)          # page 6: neither a source nor a target

    with pytest.raises(dsv.KvCopyCorruption):
        c._copy_tiled(SRC, DST, _launch=stray)
    assert dsv._KVCOPY["tiled_broken"] is True
    assert issubclass(dsv.KvCopyCorruption, RuntimeError), "v3 (B2): the scheduler's `except Exception as scheduler_exc` sees it"


def test_v2_self_test_checksum_passes_a_clean_copy():
    c, tensors = _copier()
    c._copy_tiled(SRC, DST, _launch=_memmove_launch([]))
    assert dsv._KVCOPY["proven"] and not dsv._KVCOPY["tiled_broken"]


# ------------------------------------------------------------------------------------------------ v2 publish_blocking FEATURE-EFFECT
def test_v2_publish_blocking_feature_effect(monkeypatch):
    from flliper.srt import feature_effect as fe

    monkeypatch.setenv("FLLIPER_FEATURE_EFFECT", "1")
    fe.reset_for_tests()
    try:
        for rq in (0.7, 0.75, 0.8):
            ou.p0f_publish_note(rq, 26.8, 0.4)
        f = fe._FEATURES["publish_blocking"]
        v, why, extra = ou._p0f_publish_verdict(f, 60.0)
        assert v == "OK" and "blocking=1" in extra and "d_wait_overhang_ms_p50=26.4" in extra
        for rq in (1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0, 2.1):
            ou.p0f_publish_note(rq, 26.8, 0.4)
        v, why, _ = ou._p0f_publish_verdict(f, 60.0)
        assert v == "HARM" and "spin_reference_0.80" in why
        monkeypatch.setenv("FLLIPER_FORMHP_PUBLISH_BLOCKING", "0")
        v, why, extra = ou._p0f_publish_verdict(f, 60.0)
        assert v == "OK" and "blocking=0" in extra, "the spin form is the reference, never HARM"
    finally:
        fe.reset_for_tests()


def test_v2_dstep_line_feeds_publish_blocking():
    src = (Path(dsv.__file__).resolve().parents[1] / "formhp_dstep.py").read_text()
    assert "p0f_publish_note(" in src and 'self._series["d_wait"]' in src



# ------------------------------------------------------------------------------------------------ v3 (review p0e-v2-p0f, Nachtrag)
def test_v3_checksum_takes_no_int64_copy_of_the_tensor(monkeypatch):
    """B1: the checksum reads the bytes as int64 words in place -- no upcast of a tensor (230bd TP0: 12 GB of KV would need ~96 GB);
    every byte-to-int64 conversion touches at most 8 bytes, every gathered temporary stays within the chunk bound."""
    c, tensors = _copier(P=4, pages=200, specs=((3, 64),))
    t = next(iter(tensors.values()))
    monkeypatch.setenv(dsv.KVCOPY_CHUNK_ENV, "0.01")                 # 10 KiB pieces
    calls = []
    real_sum, real_to = torch.Tensor.sum, torch.Tensor.to

    def spy_sum(self, *a, **k):
        calls.append(("sum", self.dtype, int(self.numel()) * int(self.element_size()), k.get("dtype")))
        return real_sum(self, *a, **k)

    def spy_to(self, *a, **k):
        out = real_to(self, *a, **k)
        if out.dtype != self.dtype:
            calls.append(("to", self.dtype, int(self.numel()) * int(self.element_size()), out.dtype))
        return out

    monkeypatch.setattr(torch.Tensor, "sum", spy_sum)
    monkeypatch.setattr(torch.Tensor, "to", spy_to)
    geom, per = c.items[0][1], c.items[0][2]
    dsv.KvPageCopier._non_target_sum(t, geom, per, DST)
    assert all(k is None for op, _d, _b, k in calls if op == "sum"), "no sum(dtype=...) upcast"
    assert all(b <= 8 for op, _d, b, _k in calls if op == "to"), "byte->int64 only for the < 8 rest bytes"
    tensor_bytes = int(t.numel()) * int(t.element_size())
    big = [b for op, _d, b, _k in calls if op == "sum" and b > 10 * 1024 + 8]
    assert big == [tensor_bytes], "one in-place word sum over the tensor, the target pieces within the bound"


def test_v3_word_sum_is_exact_mod_2_64_including_rest_and_misaligned_start():
    import numpy as np

    g = torch.Generator().manual_seed(11)
    b = torch.randint(0, 256, (1003,), dtype=torch.uint8, generator=g)
    for lo in (0, 1, 3, 8):
        x = b[lo:]
        n = x.numel()
        head = (-int(x.data_ptr())) % 8
        ref = int(x[:head].to(torch.int64).sum()) if head else 0
        body = (n - head) // 8 * 8
        ref += int(np.frombuffer(x[head:head + body].numpy().tobytes(), dtype=np.int64).astype(object).sum()) if body else 0
        ref += int(x[head + body:].to(torch.int64).sum())
        assert dsv._word_sum(x) == ref & dsv._MASK64


def test_v3_a_proof_that_cannot_be_taken_is_not_retried_and_tiled_goes_off(monkeypatch):
    """B1: the checksum failing (e.g. an OOM) marks the proof attempted AND tiled off -- no new attempt on every move."""
    c, tensors = _copier()

    def boom(*a, **k):
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(dsv.KvPageCopier, "_non_target_sum", staticmethod(boom))
    with pytest.raises(RuntimeError):
        c._copy_tiled(SRC, DST, _launch=_memmove_launch([]))
    assert dsv._KVCOPY["proven"] is True and dsv._KVCOPY["tiled_broken"] is True
    assert c._tiled_ok() is False


def test_v3_corruption_is_not_swallowed_by_the_copy_fallback(monkeypatch):
    """B2: copy()'s tiled fallback (`except Exception` -> chunked) re-raises KvCopyCorruption."""
    c, tensors = _copier()
    monkeypatch.setattr(dsv.KvPageCopier, "_tiled_ok", lambda self: True)

    def corrupt(self, s, d):
        raise dsv.KvCopyCorruption("x")

    monkeypatch.setattr(dsv.KvPageCopier, "_copy_tiled", corrupt)
    with pytest.raises(dsv.KvCopyCorruption):
        c.copy(SRC, DST)


def _moves_setup(monkeypatch):
    from types import SimpleNamespace as NS

    from flliper.srt.pdflip import d_kv_compact as KC

    monkeypatch.setattr(KC, "_take_pages", lambda allocator, pages, counts=None: True)
    monkeypatch.setattr(KC, "kv_fence_begin", lambda streams: NS(close=lambda: None))
    plan = NS(moves=[(NS(node=None), [1], [2])], moved_pages=1)
    alloc = NS(is_not_in_free_group=True, free_pages=None, release_pages=None)
    return KC, plan, alloc


def test_v3_execute_moves_lets_corruption_through_and_refuses_the_rest(monkeypatch):
    """B2: execute_moves turns a copy error into CompactRefused -- except KvCopyCorruption, which reaches the death path."""
    from types import SimpleNamespace as NS

    KC, plan, alloc = _moves_setup(monkeypatch)

    def raiser(exc):
        def copy(src, dst):
            raise exc
        return NS(copy=copy, page_size=1)

    with pytest.raises(dsv.KvCopyCorruption):
        KC.execute_moves(None, alloc, plan, raiser(dsv.KvCopyCorruption("stray write")))
    with pytest.raises(KC.CompactRefused):
        KC.execute_moves(None, alloc, plan, raiser(RuntimeError("launch")))


def test_v3_kv_down_does_not_switch_itself_off_on_corruption(monkeypatch):
    """B2: KvDown.__call__'s `except Exception` (-> 'KV-DOWN OFF for this boot') re-raises KvCopyCorruption: the scheduler's
    `except Exception as scheduler_exc` then takes the normal death path (traceback, flight recorder, SIGQUIT, Docker restart)."""
    from types import SimpleNamespace as NS

    from flliper.srt import formhp_kv_down as KD

    monkeypatch.setattr(KD, "on", lambda: True)
    kd = object.__new__(KD.KvDown)
    kd.broken = None
    kd.ms = NS(compactor=object())

    def corrupt(want, end, floor):
        raise dsv.KvCopyCorruption("stray write")

    kd._pass = corrupt
    with pytest.raises(dsv.KvCopyCorruption):
        kd(1, False, 1)
    assert not kd.broken and kd.ms.compactor is not None
    try:
        raise dsv.KvCopyCorruption("x")
    except Exception as scheduler_exc:   # the shape of run_scheduler_process's handler
        assert isinstance(scheduler_exc, dsv.KvCopyCorruption)



# ------------------------------------------------------------------------------------------------ v4 (review Nachtrag 2): the Form B chain
def _tick_setup(monkeypatch, step):
    from types import SimpleNamespace as NS

    from flliper.srt import formhp_kv_elastic as KE

    ex = NS(hold=lambda b: None, land=lambda: None, fill_free=lambda: None, _fill_job=None, clock=lambda: 0.0,
            _need_win=NS(note=lambda *a: None), _round_clock=NS(tick=lambda *a: None), _fill_settle=lambda why: None,
            tokens=0, k=0)
    monkeypatch.setattr(KE, "installed", lambda: ex)
    monkeypatch.setattr(dsv, "_kv_allocator", lambda sched: None)
    monkeypatch.setattr(dsv, "_page_size", lambda sched: 64)
    monkeypatch.setattr(KE, "release_tick", lambda ex: None)
    monkeypatch.setattr(KE, "room_copy_tick", lambda ex: None)
    monkeypatch.setattr(KE, "demand_census", lambda sched: NS(used=0, incoming=0))
    monkeypatch.setattr(KE, "floor_on", lambda: False)
    monkeypatch.setattr(KE, "ahead_tick", lambda *a, **k: None)
    ms = NS(air_demand=None, _rids=None, stage=0, pending=None, air_tokens=0, step=step, compactor=None)
    sched = NS(_formhp_mem_sched=ms, running_batch=None, forward_stream=None)
    return KE, sched


def _kv_down_raising(monkeypatch, exc):
    from types import SimpleNamespace as NS

    from flliper.srt import formhp_kv_down as KD

    monkeypatch.setattr(KD, "on", lambda: True)
    kd = object.__new__(KD.KvDown)
    kd.broken = None
    kd.ms = NS(compactor=object())

    def _pass(want, end, floor):
        raise exc

    kd._pass = _pass
    return kd


def test_v4_corruption_from_the_compactor_passes_scheduler_tick_and_the_round_tick_to_the_scheduler_exc_path(monkeypatch):
    """Review Nachtrag 2: compactor (KvDown, D-MEM-SCHED's hook) -> MemSched.step -> formhp_kv_elastic.scheduler_tick (whose
    `except Exception` would say 'KV-ELASTIC BROKEN' and go on on corrupted KV) -> formhp_scheduler_hooks._round_tick_bound ->
    an `except Exception as scheduler_exc` handler (run_scheduler_process's shape)."""
    from flliper.srt import formhp_scheduler_hooks as H

    kd = _kv_down_raising(monkeypatch, dsv.KvCopyCorruption("stray write"))
    KE, sched = _tick_setup(monkeypatch, lambda *a, **k: kd(1, False, 1))
    with pytest.raises(dsv.KvCopyCorruption):
        KE.scheduler_tick(sched)
    assert not getattr(sched, "_formhp_kvelastic_broken", None), "never 'BROKEN, the KV stays'"
    reached = []
    try:
        H._round_tick_bound(sched, (KE, None, None, None, None))
    except Exception as scheduler_exc:   # run_scheduler_process: `except Exception as scheduler_exc`
        reached.append(scheduler_exc)
    assert reached and isinstance(reached[0], dsv.KvCopyCorruption)


def test_v4_other_executor_errors_still_end_in_broken(monkeypatch):
    """The guard stays for everything else: a plain error of the step names the executor BROKEN and the loop goes on."""

    def boom(*a, **k):
        raise RuntimeError("executor")

    KE, sched = _tick_setup(monkeypatch, boom)
    assert KE.scheduler_tick(sched) is None
    assert "RuntimeError: executor" in sched._formhp_kvelastic_broken
