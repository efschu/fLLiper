"""hostram-audit-1103 point 6: ``pin_torch_mib`` is a SIZE, so it reads HELD bytes.

Measured on the audited boot 1103_214945 (audit table): ``pin_torch_mib=128205``
after 21 min while ``pin_torch_held_mib=3435`` -- torch 2.11's host allocator
``active_bytes.current`` drifts upward past the host's whole RAM, while the
allocator actually keeps 3.4 GiB. The sized field must not ride a drifting
counter: ``pin_torch_mib`` reads ``allocated_bytes.current`` (active + cached =
held); the drifting ``active_bytes.current`` stays on the line as
``pin_torch_active_mib`` (review 1104 T2) and only backs ``pin_torch_mib`` up
when HELD is the absent key (the own registered posts stay visible as
``pin_posts_mib``).

Hermetic (CPU): torch is a stub module with the two real key names.
"""

from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt.pdflip import mem_rank as mr  # noqa: E402

MIB = 1 << 20


def _kv(line: str) -> dict:
    out = {}
    for tok in line.split():
        if "=" in tok:
            k, _, v = tok.partition("=")
            out[k] = v
    return out


def _fake_torch(stats):
    t = types.ModuleType("torch")
    t.cuda = types.SimpleNamespace(memory=types.SimpleNamespace(host_memory_stats=lambda: stats))
    return t


def _pin_fields(monkeypatch, stats) -> dict:
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(stats))
    return _kv(mr.MemRankProbe("TP0", group="D", rank=0).line())


def test_drifted_active_counter_does_not_size_the_post(monkeypatch):
    """The audited case: active drifted to 125 GiB, held is 3.4 GiB -- the
    sized field carries what is HELD."""
    stats = {"active_bytes.current": 128205 * MIB, "allocated_bytes.current": 3435 * MIB}
    kv = _pin_fields(monkeypatch, stats)
    assert kv["pin_torch_mib"] == "%.1f" % (3435.0)
    assert kv["pin_torch_held_mib"] == "%.1f" % (3435.0)
    # the drifting active value stays on the line as its own field (review 1104 T2):
    # the drift itself must remain measurable
    assert kv["pin_torch_active_mib"] == "%.1f" % (128205.0)
    # the raw reading still keeps both values for whoever wants the comparison
    assert mr.read_pinned_torch() == (128205 * MIB, 3435 * MIB)


def test_held_alone_sizes_the_post(monkeypatch):
    kv = _pin_fields(monkeypatch, {"allocated_bytes.current": 512 * MIB})
    assert kv["pin_torch_mib"] == "512.0" and kv["pin_torch_held_mib"] == "512.0"
    assert kv["pin_torch_active_mib"] == "-1"


def test_active_only_falls_back_to_active(monkeypatch):
    """An older torch without the held key: the sized field falls back to what
    is checked out -- better than -1 with a real allocator in use."""
    kv = _pin_fields(monkeypatch, {"active_bytes.current": 128 * MIB})
    assert kv["pin_torch_mib"] == "128.0" and kv["pin_torch_held_mib"] == "-1"
    assert kv["pin_torch_active_mib"] == "128.0"


def test_no_keys_never_a_default_zero(monkeypatch):
    kv = _pin_fields(monkeypatch, {})
    assert kv["pin_torch_mib"] == "-1" and kv["pin_torch_held_mib"] == "-1"
    assert kv["pin_torch_active_mib"] == "-1"
