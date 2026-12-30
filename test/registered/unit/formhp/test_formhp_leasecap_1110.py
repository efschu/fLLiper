# SPDX-License-Identifier: Apache-2.0
"""formhp-pfgap-1110 (component "prefill"): the LEASE-CAP counting line at the PF2b LEND, taken over from B's S5a patch.
The line decides nothing: per granted rank the LEND size against the Hauptverteiler's live cap (``BOSS.live_cap_mib``, roomoom). CPU only, plain pytest, never -n."""

from __future__ import annotations

import inspect
import logging
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def test_lease_cap_lines_count_over_and_never_refuse(monkeypatch, caplog):
    from flliper.srt import formhp_pf2b_exec as XE
    from flliper.srt import formhp_vram_haus as vh

    caps = {1: 500.0, 2: None, 3: 8.0, 4: 100.0}
    monkeypatch.setattr(vh.BOSS, "live_cap_mib", lambda card=0: caps[int(card)])
    seen = []
    orig = vh.BOSS._count
    monkeypatch.setattr(vh.BOSS, "_count", lambda k, n=1: seen.append(k) or orig(k, n))
    run = types.SimpleNamespace(episode=11, lease_cap={})
    caplog.set_level(logging.INFO)
    grants = {1: 300 << 20, 2: 300 << 20, 3: 12 << 20, 4: 100 << 20}
    XE.EpisodeRun._lease_cap_lines(run, grants)
    lines = [r.getMessage() for r in caplog.records if "FORMHP-PF2B LEASE-CAP" in r.getMessage()]
    assert len(lines) == 4
    assert "rank=1 grant=300.0 live_cap=500.0 ok" in lines[0] and "rank=2 grant=300.0 live_cap=- nocap" in lines[1]
    assert "rank=3 grant=12.0 live_cap=8.0 over" in lines[2] and "rank=4 grant=100.0 live_cap=100.0 ok" in lines[3]
    assert run.lease_cap == {1: "ok", 2: "nocap", 3: "over", 4: "ok"} and seen == ["lease_cap_over"]  # counted once, for the one rank over
    # a failing reading never breaks the LEND
    monkeypatch.setattr(vh.BOSS, "live_cap_mib", lambda card=0: (_ for _ in ()).throw(RuntimeError("x")))
    XE.EpisodeRun._lease_cap_lines(run, grants)


def test_lease_cap_is_written_right_after_the_lend_record_goes_out():
    from flliper.srt import formhp_pf2b_exec as XE

    src = inspect.getsource(XE.EpisodeRun)
    i = src.index("self.lend_job, self.t_lend = job, time.perf_counter()")
    j = src.index("self._lease_cap_lines(grants)")
    assert i < j < src.index('self.phase = "lendwait"', i)


def test_the_episode_run_carries_the_verdicts():
    from flliper.srt import formhp_pf2b_exec as XE

    assert "self.lease_cap: Dict[int, str] = {}" in inspect.getsource(XE.EpisodeRun.__init__)
