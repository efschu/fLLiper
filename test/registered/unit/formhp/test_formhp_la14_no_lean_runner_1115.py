# SPDX-License-Identifier: Apache-2.0
"""LA14 (build list point 2): no sm70 path reaches ``formhp_v100_peer.serve_rank`` any more.

  * ``CardProfile.SM70.rank_peer_module`` is empty (one source: the runner of a foreign rank does not exist), like sm86 / sm120;
  * the lean entry is gone (``formhp_scheduler_rank.py`` deleted); ``v100_rank.rank_peer_module`` refuses sm70 by name (ImportError) and the rank mode of v100_rank ends rc 78 "retired";
  * the server's launch loop refuses the external form (``mode`` "peer", also the old form through ``FLLIPER_FORMHP_V100_AS_RANK=0``) with ``foreign_rank.refuse_external_peer`` BEFORE a rank ticket is
    written or a process is started; a spec without a mode is a member (scheduler_main), never a peer;
  * source pin: nobody in the tree resolves a runner for sm70 any more (the only readers of ``rank_peer_module`` are the one refusing one).
CPU only, plain pytest, never -n."""

from __future__ import annotations

import importlib
import os
import pathlib
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from flliper.srt import formhp_card_profile as cp  # noqa: E402
from flliper.srt.entrypoints import foreign_rank as fr  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

SRT = pathlib.Path(fr.__file__).parent.parent


def test_no_card_profile_names_a_foreign_runner():
    assert cp.SM70.rank_peer_module == "" and cp.SM86.rank_peer_module == "" and cp.SM120.rank_peer_module == ""
    assert all(not p.rank_peer_module for p in cp.PROFILES.values())


def test_the_lean_scheduler_entry_module_is_gone_and_the_rank_entry_refuses():
    assert not (SRT / "formhp_scheduler_rank.py").exists()                      # LA14 (3): nothing resolves a runner for a rank any more
    src = (SRT / "layers/moe/formhp_v100_container/v100_rank.py").read_text()
    assert 'raise ImportError(f"V100-RANK: card profile {profile!r} has no foreign rank runner' in src
    assert "formhp_scheduler_rank" not in src.replace("(formhp_scheduler_rank -> formhp_v100_peer.serve_rank)", "")
    assert "V100-RANK REFUSED" in src and "return EXIT_BUILD" in src


def test_no_code_path_names_serve_rank_as_a_runner():
    callers = []
    for p in SRT.rglob("*.py"):
        if "/tests" in str(p) or p.name == "formhp_v100_peer.py":
            continue
        for n, ln in enumerate(p.read_text(errors="replace").splitlines(), 1):
            if ("RUNNER_FUNC" in ln or "resolve_runner(" in ln or ".serve_rank(" in ln) and not ln.lstrip().startswith(("#", '"', "``")):
                callers.append((p.name, n))
    assert callers == [], callers


def test_the_external_peer_form_is_a_named_launch_refusal():
    spec = fr.parse_specs('[{"tp_rank": 3, "bdf": "0000:14:00.0", "mode": "peer"}]')[3]
    assert fr.resolve_mode(spec, 5) == "peer"
    with pytest.raises(fr.ForeignRankError, match="EXTERNAL V100 peer.*retired"):
        fr.refuse_external_peer(spec, 3)


def test_a_spec_without_a_mode_never_gets_there(monkeypatch):
    spec = fr.parse_specs('[{"tp_rank": 3, "bdf": "0000:14:00.0"}]')[3]
    assert fr.resolve_mode(spec, 3) == "scheduler" and spec.python == "/opt/flliper/v100/bin/python"
    monkeypatch.setenv("FLLIPER_FORMHP_V100_AS_RANK", "0")                 # the old form: the spec is a peer again -> the launch refuses it
    old = fr.parse_specs('[{"tp_rank": 3, "bdf": "0000:14:00.0"}]')[3]
    assert fr.resolve_mode(old, 3) == "peer"
    with pytest.raises(fr.ForeignRankError):
        fr.refuse_external_peer(old, 3)


def test_the_launch_loop_refuses_before_a_ticket_or_a_process():
    src = (SRT / "entrypoints/engine.py").read_text()
    a = src.index("def _launch_foreign(")
    seg = src[a:src.index("for pp_rank in pp_rank_range:", a)]
    peer = seg[seg.index("else:", seg.index('_mode == "scheduler"')):]
    assert peer.index("foreign_rank.refuse_external_peer(") < peer.index("foreign_rank.build_ticket(") < peer.index("foreign_rank.launch_scheduler_rank(")


def test_the_only_readers_of_rank_peer_module_are_the_two_refusing_ones():
    readers = []
    for p in SRT.rglob("*.py"):
        if "/tests" in str(p):
            continue
        for n, ln in enumerate(p.read_text(errors="replace").splitlines(), 1):
            if "by_name(" in ln and ".rank_peer_module" in ln:   # a CODE read of the field (docstrings only name it)
                readers.append((p.name, n))
    assert sorted({r[0] for r in readers}) == ["v100_rank.py"], readers
