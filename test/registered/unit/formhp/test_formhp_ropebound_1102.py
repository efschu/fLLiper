# SPDX-License-Identifier: Apache-2.0
"""formhp-ropebound-1102 + formhp-ropeuvm-1102. CPU only; the kernel runs through Triton's interpreter in a subprocess (like test_fused_qk_rope_mrope_34446).

FAB0 boot_..._104755, gpucore.726: ``_fused_qk_rmsnorm_rope_gate_kernel<<<(64,26,1),(128,1,1)>>>`` block (62,7,0) died on the ``LDG.E`` of the cos/sin cache.
The registers of the faulting thread: pos x stride (R20:R21) = 0, the address = the cache base itself -- position 0 (a padded token; the prefill registry zero-pads
positions), a FILLED row of the 65536. So not a junk padded position, not a position above the reservation, not an unfilled row: the managed (UVM) PAGE could not be
served while the card had 1 MiB free. Two changes: the kernel counts + clamps a position outside the cache rows (device flag, ``take_bad_positions`` names it), and the
managed reservation is advised ``SET_ACCESSED_BY`` its device (an evicted page is read through the mapping, not faulted back into a card with no free block).
"""

from __future__ import annotations

import ctypes
import json
import logging
import os
import subprocess
import sys
import textwrap
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

_WORKER = textwrap.dedent("""
    import json, os
    os.environ["TRITON_INTERPRET"] = "1"
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "99")
    import torch
    from flliper.srt.layers import fused_qk_rmsnorm_rope_gate as mod

    mod._enable_pdl = lambda device: False
    torch.manual_seed(0)
    T, HQ, HKV, HD, ROWS = 4, 2, 1, 64, 16
    DT = torch.float16
    q_gate = torch.randn(T, HQ * 2 * HD).to(DT)
    k = torch.randn(T, HKV * HD).to(DT)
    qw = (0.1 * torch.randn(HD)).to(DT)
    kw = (0.1 * torch.randn(HD)).to(DT)
    cache = torch.randn(ROWS, HD).float()

    def run(positions, amap=None):
        return mod.fused_qk_gemma_rmsnorm_rope_gate(q_gate, k, qw, kw, cache, positions, 1e-6, HQ, HKV, HD, HD, has_gate=True, mrope_axis_map=amap)

    out = {}
    good = torch.tensor([1, 5, 9, 15], dtype=torch.int64)
    q0, k0, _ = run(good)
    out["clean_flag"] = int(mod._bad_pos_flag(q_gate.device).item())
    bad = torch.tensor([1, 99, 9, -3], dtype=torch.int64)  # token 1 above the rows, token 3 negative
    qb, kb, _ = run(bad)
    out["flag_after_bad"] = int(mod._bad_pos_flag(q_gate.device).item())
    clamped = torch.tensor([1, 0, 9, 0], dtype=torch.int64)
    qc, kc, _ = run(clamped)
    out["bad_equals_row0"] = bool(torch.equal(qb, qc) and torch.equal(kb, kc))
    out["good_rows_unchanged"] = bool(torch.equal(qb[0], q0[0]) and torch.equal(qb[2], q0[2]))
    out["take"] = int(mod.take_bad_positions(reset=True, where="test"))
    out["flag_after_take"] = int(mod._bad_pos_flag(q_gate.device).item())
    # mrope: axis map over the lanes; one axis row out of range
    lanes = HD // 2
    amap = (torch.arange(lanes) % 3).to(torch.int32)
    pos3 = torch.stack([torch.tensor([1, 2, 3, 4]), torch.tensor([1, 2, 3, 4]), torch.tensor([1, 2, 3, 400])]).to(torch.int64)
    run(pos3, amap)
    out["mrope_flag"] = int(mod._bad_pos_flag(q_gate.device).item())
    print("__RESULT__" + json.dumps(out))
    """)


def _probe():
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="99")
    proc = subprocess.run([sys.executable, "-c", _WORKER], capture_output=True, text=True, timeout=900, env=env)
    marks = [l for l in proc.stdout.splitlines() if l.startswith("__RESULT__")]
    assert marks, f"no result\nexit={proc.returncode}\nstdout:\n{proc.stdout[-1500:]}\nstderr:\n{proc.stderr[-2500:]}"
    return json.loads(marks[-1][len("__RESULT__"):])


def test_the_kernel_counts_and_clamps_a_position_outside_the_cache_rows():
    r = _probe()
    assert r["clean_flag"] == 0  # valid positions: nothing counted
    assert r["flag_after_bad"] == 6  # 2 bad tokens x (2 Q heads + 1 K head) programs
    assert r["bad_equals_row0"] and r["good_rows_unchanged"]  # read as row 0, the other rows untouched
    assert r["take"] == 6 and r["flag_after_take"] == 0  # take_bad_positions reads and resets
    assert r["mrope_flag"] >= 1  # the mrope branch counts too (axis row 2 of token 3 out of range)


def test_take_bad_positions_names_itself(caplog):
    import torch

    from flliper.srt.layers import fused_qk_rmsnorm_rope_gate as mod

    dev = torch.device("cpu")
    mod._BAD_POS_FLAGS.clear()
    mod._BAD_POS_SAID[0] = 0
    mod._bad_pos_flag(dev).fill_(3)
    with caplog.at_level(logging.ERROR):
        assert mod.take_bad_positions(where="unit") == 3
    assert any("FORMHP-ROPE-BOUND 3" in r.getMessage() and "unit" in r.getMessage() for r in caplog.records)
    assert mod.take_bad_positions() == 0
    mod._BAD_POS_FLAGS.clear()


class _Lib:
    def __init__(self, rc=0, raises=False):
        self.calls, self.rc, self.raises = [], rc, raises

    def cuMemAdvise(self, ptr, nbytes, advice, dev):
        if self.raises:
            raise AttributeError("undefined symbol: cuMemAdvise")
        self.calls.append((ptr.value, nbytes.value, advice.value, dev.value))
        return self.rc


def _buf(lib):
    from flliper.srt.layers.rotary_embedding import lazy_cos_sin_cache as lc

    b = object.__new__(lc.ManagedRowBuffer)
    b._lib, b._ptr, b._nbytes = lib, 0x762592000000, 512 << 20
    return lc, b


def test_the_managed_reservation_is_advised_accessed_by_its_device(monkeypatch):
    import torch

    lc, b = _buf(_Lib())
    monkeypatch.delenv("FLLIPER_ROPE_LAZY_ACCESSED_BY", raising=False)
    assert b._advise_accessed_by(torch.device("cuda", 0)) is True
    assert b._lib.calls == [(0x762592000000, 512 << 20, lc.CU_MEM_ADVISE_SET_ACCESSED_BY, 0)] and lc.CU_MEM_ADVISE_SET_ACCESSED_BY == 5


def test_a_refused_or_missing_advice_is_named_and_never_fails_the_cache(monkeypatch, caplog):
    import torch

    _lc, b = _buf(_Lib(rc=1))
    with caplog.at_level(logging.WARNING):
        assert b._advise_accessed_by(torch.device("cuda", 0)) is False
    assert "refused rc=1" in caplog.text
    _lc, b2 = _buf(_Lib(raises=True))
    with caplog.at_level(logging.WARNING):
        assert b2._advise_accessed_by(torch.device("cuda", 0)) is False
    assert "unavailable" in caplog.text


def test_the_notaus_gives_no_advice(monkeypatch):
    import torch

    _lc, b = _buf(_Lib())
    monkeypatch.setenv("FLLIPER_ROPE_LAZY_ACCESSED_BY", "0")
    assert b._advise_accessed_by(torch.device("cuda", 0)) is False and b._lib.calls == []


# ---------------------------------------------------------------------------------------------------------------------------------
# review of ropebound: the unfilled range is host-preferred; a batch without a host length mirror still fills the cache
# ---------------------------------------------------------------------------------------------------------------------------------
class _LibAll:
    def __init__(self, rc=0, raises=False):
        self.calls, self.rc, self.raises = [], rc, raises

    def cuMemAdvise(self, ptr, nbytes, advice, dev):
        if self.raises:
            raise AttributeError("undefined symbol: cuMemAdvise")
        self.calls.append((ptr.value, nbytes.value, advice.value, dev.value))
        return self.rc


def _mbuf(lib, accessed_by=True):
    from flliper.srt.layers.rotary_embedding import lazy_cos_sin_cache as lc

    b = object.__new__(lc.ManagedRowBuffer)
    b._lib, b._ptr, b._nbytes, b.accessed_by = lib, 0x762592000000, 1048576 * 128 * 4, accessed_by
    return lc, b


def test_the_unfilled_range_is_preferred_on_the_host(monkeypatch):
    lc, b = _mbuf(_LibAll())
    monkeypatch.delenv("FLLIPER_ROPE_LAZY_UNFILLED_CPU", raising=False)
    assert b.prefer_cpu_from_row(65536, 128) is True
    off = 65536 * 128 * 4
    assert b._lib.calls == [(0x762592000000 + off, b._nbytes - off, lc.CU_MEM_ADVISE_SET_PREFERRED_LOCATION, lc.CU_DEVICE_CPU)]
    assert lc.CU_MEM_ADVISE_SET_PREFERRED_LOCATION == 3 and lc.CU_DEVICE_CPU == -1
    assert b.prefer_cpu_from_row(10**9, 128) is False  # nothing unfilled


def test_host_preferred_rows_need_the_device_mapping_and_honour_the_notaus(monkeypatch, caplog):
    _lc, b = _mbuf(_LibAll(), accessed_by=False)
    assert b.prefer_cpu_from_row(65536, 128) is False and b._lib.calls == []  # without ACCESSED_BY every read would fault
    _lc, b = _mbuf(_LibAll())
    monkeypatch.setenv("FLLIPER_ROPE_LAZY_UNFILLED_CPU", "0")
    assert b.prefer_cpu_from_row(65536, 128) is False and b._lib.calls == []
    monkeypatch.delenv("FLLIPER_ROPE_LAZY_UNFILLED_CPU")
    _lc, bad = _mbuf(_LibAll(rc=1))
    with caplog.at_level(logging.WARNING):
        assert bad.prefer_cpu_from_row(65536, 128) is False
    assert "refused rc=1" in caplog.text
    _lc, gone = _mbuf(_LibAll(raises=True))
    with caplog.at_level(logging.WARNING):
        assert gone.prefer_cpu_from_row(65536, 128) is False
    assert "unavailable" in caplog.text


def test_the_advice_comes_before_the_first_fill_touches_a_tail_page(monkeypatch):
    import torch

    from flliper.srt.layers.rotary_embedding import lazy_cos_sin_cache as lc

    order = []

    class _FakeBuf:
        def __init__(self, rows, cols, device):
            self.tensor = torch.zeros(rows, cols)
            self.accessed_by = True
            order.append("alloc")

        def prefer_cpu_from_row(self, first_row, cols):
            order.append(("prefer", first_row, cols))
            return True

    monkeypatch.setattr(lc, "ManagedRowBuffer", _FakeBuf)
    monkeypatch.setattr(lc, "lazy_chunk_rows", lambda: 8)
    class _Mod:  # weak-referenceable (the lazy registry holds modules in a WeakSet)
        def _build_cos_sin_rows(self, a, b, device, dtype):
            order.append("fill")
            return torch.ones(b - a, 4)

    mod = _Mod()
    cache = lc.reserve(mod, 32, 4, torch.device("cuda", 0), torch.float32)
    assert order == ["alloc", ("prefer", 8, 4), "fill"] and float(cache[:8].sum()) == 32.0
    lc._LAZY_MODULES.discard(mod)
    lc._refresh_min_filled()


def _runner(monkeypatch, recorded, margin=3):
    from flliper.srt.layers.rotary_embedding import lazy_cos_sin_cache as lc
    from flliper.srt.model_executor.model_runner import ModelRunner

    monkeypatch.setattr(lc, "any_installed", lambda: True)
    monkeypatch.setattr(lc, "ensure_capacity_for_position", lambda needed, extra=0: recorded.append((needed, extra)))
    monkeypatch.setenv("FLLIPER_ROPE_LAZY_VERIFY", "0")
    r = object.__new__(ModelRunner)
    r._rope_bound_tick, r._rope_lazy_batch_margin = 0, margin
    r.server_args = types.SimpleNamespace(speculative_num_draft_tokens=8)
    return r, ModelRunner._ensure_rope_cache_for_batch


class _Dev:
    """A device length tensor that counts its host reads."""

    reads = 0

    def __init__(self, v):
        self.v = v

    def numel(self):
        return 1

    def max(self):
        _Dev.reads += 1
        return self.v


def _fb(**kw):
    base = dict(forward_mode=types.SimpleNamespace(is_extend=lambda: False), seq_lens_cpu=None, seq_lens=None, spec_info=None,
                mrope_positions=None, multimodal_inputs=None)
    base.update(kw)
    return types.SimpleNamespace(**base)


def test_a_batch_without_a_host_mirror_fills_up_to_the_reservation_bound(monkeypatch):
    import torch

    rec = []
    r, ensure = _runner(monkeypatch, rec)
    spec = types.SimpleNamespace(nxt_kv_lens_cpu=torch.tensor([100, 250]))
    ensure(r, _fb(spec_info=spec))
    assert rec == [(250 + 3, 0)]  # RED on e10dca391: nothing -- the hook returned at ``seq_lens_cpu is None``


def test_without_a_mirror_or_a_reservation_the_device_length_is_read_once_per_16_batches(monkeypatch):
    rec = []
    r, ensure = _runner(monkeypatch, rec)
    _Dev.reads = 0
    dev = _Dev(500)
    ensure(r, _fb(seq_lens=dev))
    assert rec[-1] == (500 + 3, 0) and _Dev.reads == 1
    for i in range(1, 16):  # the batches between ride the last bound + the slack of one round each
        ensure(r, _fb(seq_lens=dev))
        assert rec[-1] == (500 + 8 * i + 3, 0)
    assert _Dev.reads == 1
    dev.v = 700
    ensure(r, _fb(seq_lens=dev))  # the 17th: read again
    assert rec[-1] == (700 + 3, 0) and _Dev.reads == 2


def test_nothing_known_means_no_fill_and_a_mirror_still_wins(monkeypatch):
    import torch

    rec = []
    r, ensure = _runner(monkeypatch, rec)
    ensure(r, _fb())
    assert rec == []  # no mirror, no reservation, no device length: nothing to fill against
    ensure(r, _fb(seq_lens_cpu=torch.tensor([40, 90])))
    assert rec == [(93, 0)]  # the mirror: unchanged behaviour
