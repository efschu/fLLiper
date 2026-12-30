# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1224: two ranks of a boot compile the same small library at the same moment (formhp_peer_rows / formhp_room_alias.build_allocator).

Qwen, 24.12.2026: "FORMHP-PEER-ROWS register failed on peer2: ... undefined symbol: fhpr_add". Both ranks wrote the SAME source file; one opened it anew -- empty -- while the other's compiler read
it, and an empty source compiles without an error. Here the other rank does just that, in the moment before this one's compiler starts."""
from __future__ import annotations

import ctypes
import os
import subprocess

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.srt import formhp_peer_rows, formhp_room_alias
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="stage-a-test-cpu")


@pytest.mark.parametrize("mod", [formhp_peer_rows, formhp_room_alias])
def test_a_rank_that_begins_to_write_does_not_empty_the_others_source(mod, tmp_path, monkeypatch):
    real, seen, me = subprocess.run, [], os.getpid()
    cc_of = lambda cmd: next(a for a in cmd if a.endswith(".c"))  # noqa: E731

    def run(cmd, **kw):
        seen.append(cc_of(cmd))
        if len(seen) == 1:                                                      # the other rank comes to the same place now: it opens ITS source and has not written yet
            monkeypatch.setattr(os, "getpid", lambda: me + 1)

            def stop(cmd2, **_kw):
                seen.append(cc_of(cmd2))
                open(cc_of(cmd2), "w").close()                                  # (what the first rank's compiler would see between the other's open and its write)
                raise RuntimeError("the other rank is not done yet")

            monkeypatch.setattr(subprocess, "run", stop)
            assert mod.build_allocator(str(tmp_path))[0] is None
            monkeypatch.setattr(os, "getpid", lambda: me)
        return real(cmd, **kw)

    monkeypatch.setattr(subprocess, "run", run)
    path, why = mod.build_allocator(str(tmp_path))
    assert why == "compiled" and len(set(seen)) == 2, seen
    assert ctypes.CDLL(path).fhpr_add is not None
    assert not os.path.exists(seen[0]) and mod.build_allocator(str(tmp_path)) == (path, "cached")
