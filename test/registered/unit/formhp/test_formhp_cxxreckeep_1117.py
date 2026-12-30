# SPDX-License-Identifier: Apache-2.0
"""formhp-cxxreckeep-1117: while the boot's C++ recording runs, the give-back's budget keeps the recordings' booked graph-pool need free
(``formhp_cxxrec.keep_bytes``); armed/run -> the posten, idle/done/failed/not active -> 0; the env value 0 books nothing."""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
from flliper.srt import formhp_chunk_fit as CF  # noqa: E402
from flliper.srt import formhp_cxxrec as CR  # noqa: E402


def test_keep_only_while_recording(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_CXXREC_KEEP_MIB", raising=False)
    monkeypatch.setattr(CR, "ACTIVE", [True])
    for st, want in (("armed", 1024 << 20), ("run", 1024 << 20), ("done", 0), ("failed", 0), ("idle", 0)):
        monkeypatch.setattr(CR._REC, "state", st)
        assert CR.keep_bytes() == want, st
    monkeypatch.setattr(CR, "ACTIVE", [False])
    monkeypatch.setattr(CR._REC, "state", "run")
    assert CR.keep_bytes() == 0
    monkeypatch.setattr(CR, "ACTIVE", [True])
    monkeypatch.setenv("FLLIPER_FORMHP_CXXREC_KEEP_MIB", "0")
    assert CR.keep_bytes() == 0


def test_the_giveback_budget_subtracts_it(monkeypatch):
    fit = object.__new__(CF.ChunkFit)
    monkeypatch.setattr(CF, "_cxxrec_keep_bytes", lambda: 0)
    monkeypatch.setenv("FLLIPER_FORMHP_GIVEBACK_DRVLINE", "0")
    b0, _ = fit._giveback_budget(8 << 30, 1 << 30, 1 << 30, 0, 0, 0, False)
    monkeypatch.setattr(CF, "_cxxrec_keep_bytes", lambda: 1024 << 20)
    b1, _ = fit._giveback_budget(8 << 30, 1 << 30, 1 << 30, 0, 0, 0, False)
    assert b0 - b1 == 1024 << 20
