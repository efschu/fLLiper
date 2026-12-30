# SPDX-License-Identifier: Apache-2.0
"""formhp-pfpoolsnap-1102: the kept pools' MemPool.snapshot() is read WITHOUT allocation traces. CPU only, plain pytest.

``torch.cuda.MemPool.snapshot(include_traces=True)`` is torch's default: 218-492 ms with the OWED-ALLOC history armed, per
chunk-fit decision (``kept_free_bytes``) and in ``pass_scope``. Only block / segment sizes and states are read, so the sizes
are the same without traces. Pinned: every reader passes include_traces=False; an old torch (no argument) gets the plain call
and the same numbers; FLLIPER_FORMHP_PFPOOL_SNAP_NOTRACES=0 = the old call with traces.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_pfpool as PP  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

MIB = 1 << 20
SEGS = [{"total_size": 1000 * MIB, "blocks": [{"state": "inactive", "size": 300 * MIB},
                                              {"state": "active_allocated", "size": 700 * MIB}]},
        {"total_size": 500 * MIB, "blocks": [{"state": "inactive", "size": 500 * MIB}]}]


class _NewPool:
    """torch 2.x: snapshot(include_traces=True) by default; records how it was called."""

    def __init__(self):
        self.calls = []

    def snapshot(self, include_traces=True):
        self.calls.append(include_traces)
        return [dict(s, traces=[object()] * 1000) for s in SEGS] if include_traces else list(SEGS)


class _OldPool:
    """an older torch: snapshot(self) takes no argument."""

    def __init__(self):
        self.calls = 0

    def snapshot(self):
        self.calls += 1
        return list(SEGS)


@pytest.fixture(autouse=True)
def _kept(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PFPOOL_SNAP_NOTRACES", raising=False)
    monkeypatch.setattr(PP, "_KEPT", {})
    yield


def _all_readers():
    return (PP.kept_free_bytes(), PP.kept_bytes(), PP.kept_split_free_bytes(), PP._shared_free_bytes(),
            PP._shared_whole_free_bytes(), PP._pool_has_live_blocks(list(PP._KEPT.values())[0]))


def test_every_reader_asks_without_traces(monkeypatch):
    p = _NewPool()
    PP._KEPT["pass"] = p
    got = _all_readers()
    assert p.calls and set(p.calls) == {False}  # RED on the old code: every call came with traces (True)
    assert got[0] == 800 * MIB and got[1] == 1500 * MIB and got[2] == 300 * MIB and got[5] is True


def test_the_numbers_are_the_same_as_with_traces(monkeypatch):
    p = _NewPool()
    PP._KEPT["pass"] = p
    new = _all_readers()
    monkeypatch.setenv("FLLIPER_FORMHP_PFPOOL_SNAP_NOTRACES", "0")  # Notaus: the old call
    p2 = _NewPool()
    PP._KEPT["pass"] = p2
    old = _all_readers()
    assert new == old and set(p2.calls) == {True}


def test_an_old_torch_without_the_argument_gets_the_plain_call():
    p = _OldPool()
    PP._KEPT["pass"] = p
    got = _all_readers()
    assert p.calls >= 6 and got[0] == 800 * MIB and got[1] == 1500 * MIB


def test_a_real_error_inside_snapshot_still_reads_as_unreadable():
    class _Bad:
        def snapshot(self, include_traces=True):
            raise RuntimeError("boom")

    PP._KEPT["pass"] = _Bad()
    assert PP.kept_free_bytes() == 0 and PP.kept_bytes() == 0
