# SPDX-License-Identifier: Apache-2.0
"""formhp-roompartial-1102: 230t, stage 917504 (k=42 slots/layer, about 939 MiB of expert slots still lendable): 240
chunk-room grows were refused with only the FULL refusal ("no host slot count frees 9803 MiB beside the KV stage") on the line; the
halving fallback tried smaller rooms and swallowed why each was refused. Named now, so the next boot says why no partial landed."""

from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt import formhp_chunk_fit as cf
from flliper.srt import formhp_kv_elastic as ke
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

MIB = 1 << 20


class _Arena:
    slots_boot = 175

    def mapped(self, k):
        return int(k) * 127 * MIB


class _Ex:
    def __init__(self, partial_error):
        self.transient = 0
        self.k = 42
        self.arena = _Arena()
        self.room_owed = False
        self.sets = []
        self.err = partial_error

    def set_transient(self, n):
        self.sets.append(int(n))
        if int(n) > 900 * MIB:
            raise ke.ElasticRefused(f"no host slot count frees {int(n) // MIB} MiB beside the KV stage")
        raise ke.ElasticRefused(self.err)

    def give_back_fit(self, want, budget):
        return max(int(want), int(self.transient) - max(0, int(budget)))


def _rounds(fixed=394.0, per_tok=0.168, toks=(64, 64, 200, 500, 900, 1500, 2500, 4000, 9000, 16384)):
    return [(t, fixed + per_tok * t) for t in toks]


def test_the_reason_of_the_smaller_tries_is_named(monkeypatch, caplog):
    monkeypatch.setattr(cf, "PREFILL_ROUNDS", _rounds())
    monkeypatch.setattr(cf, "room_min_saved_chunks", lambda: 2)
    ex = _Ex("ready: a swap job is in flight")
    monkeypatch.setattr(ke, "installed", lambda: ex)
    f = cf.ChunkFit(16384, 64)
    f._avail = 146 * MIB
    with caplog.at_level("INFO"):
        f.room(64, 34635, decode_live=True, long_queued=False)
    line = next(r.getMessage() for r in caplog.records if "FORMHP-CHUNK-ROOM host expert slots give" in r.getMessage())
    assert "no host slot count frees" in line  # the full refusal, as before
    assert "smaller try(ies) refused too" in line and "a swap job is in flight" in line
    assert len(ex.sets) >= 3  # the halving ran
