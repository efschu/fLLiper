# SPDX-License-Identifier: Apache-2.0
"""formhp-einecode graphlib check vs the tree's peer (13.11.2026, finding of boot BS2 97598b310f, both V100 ranks): "graphlib WARN: the prebuilt sm70 exchange library check failed (rc 2 ...):
formhp_v100_peer.py: error: the following arguments are required: --shm-dir, --rank, --bdf".

Cause (Datei:Zeile): the server's gate ``foreign_rank_gate.graphlib_gate`` (stage e, 4c8b9d07c9, in BS2) runs ``<wrapper> python -I <entry> --graphlib check`` (foreign_rank_gate.py:182 before this fix);
the ``--graphlib {check,build,path}`` mode of the peer (formhp-einecode B1, 5af6548ceb / 58d6a6b53a: ``formhp_v100_peer.py`` main handles it before any handshake, ``v100_graphlib.sh``) is NOT in the BS2
tree. The peer there parses the word as an unknown argument set and ends in argparse, rc 2 -> a WARN that blames a missing prebuilt library and a JIT fallback env nobody reads. Pinned: a tree
whose peer has no ``--graphlib`` mode is not asked (INFO line "SKIPPED ... B1 not in this tree", the spec untouched, no fallback word); a tree that has it is asked as before; an unreadable peer file is
"supported" (the check speaks for itself).
Mutant: the old gate (always asks).
"""
from __future__ import annotations

import logging
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from flliper.srt.entrypoints import foreign_rank as fr  # noqa: E402
from flliper.srt.entrypoints import foreign_rank_gate as g  # noqa: E402


def _tree(tmp_path, peer_text):
    """<tree>/formhp_v100_peer.py + <tree>/formhp_v100_container/v100_rank.py, like the real layout."""
    cont = tmp_path / "moe" / "formhp_v100_container"
    cont.mkdir(parents=True)
    (tmp_path / "moe" / "formhp_v100_peer.py").write_text(peer_text)
    (cont / "v100_rank.py").write_text("")
    py = tmp_path / "python"
    py.write_text("")
    return fr.ForeignRankSpec(tp_rank=3, python=str(py), entry=str(cont / "v100_rank.py"), wrapper="", bdf="0000:14:00.0", env=(("FLLIPER_FORMHP_GRAPH_LIB_DIR", "/d"),))


def test_a_tree_without_the_peers_graphlib_mode_is_not_asked(tmp_path, caplog):
    s = _tree(tmp_path, "def main():\n    ap.add_argument('--shm-dir', required=True)\n")
    calls = []
    with caplog.at_level(logging.INFO):
        out = g.graphlib_gate(s, environ={}, runner=lambda a, e, t: calls.append(a) or (2, "formhp_v100_peer.py: error: the following arguments are required: --shm-dir, --rank, --bdf"))
    assert calls == [] and out == s, "no process, the spec untouched (no PREBUILT_ONLY=0 fallback word nobody reads)"
    text = " ".join(r.getMessage() for r in caplog.records)
    assert "graphlib check SKIPPED" in text and "B1 not in this tree" in text and "WARN" not in text
    assert all(r.levelno < logging.WARNING for r in caplog.records)


def test_a_tree_with_the_mode_is_asked_as_before(tmp_path):
    s = _tree(tmp_path, "if '--graphlib' in _args:\n    return graphlib_main(_args)\n")
    calls = []
    out = g.graphlib_gate(s, environ={}, runner=lambda a, e, t: calls.append(a) or (0, "FORMHP-V100-GRAPHLIB-CHECK ok"))
    assert len(calls) == 1 and calls[0][-2:] == ["--graphlib", "check"] and out == s
    bad = g.graphlib_gate(s, environ={}, runner=lambda a, e, t: (3, "no prebuilt graph kernel library"))
    assert dict(bad.env)[g.PREBUILT_ONLY_ENV] == "0", "a real failed check still falls back with the named WARN (the rule of aecf487ad9)"


def test_an_unreadable_peer_file_counts_as_supported(tmp_path):
    s = _tree(tmp_path, "x")
    os.unlink(tmp_path / "moe" / "formhp_v100_peer.py")
    assert g.peer_supports_graphlib(s.entry) is True
    calls = []
    g.graphlib_gate(s, environ={}, runner=lambda a, e, t: calls.append(a) or (0, ""))
    assert len(calls) == 1


def test_the_real_tree_of_this_checkout_is_classified_by_its_peer_file():
    root = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
    entry = os.path.join(root, "python", "flliper", "srt", "layers", "moe", "formhp_v100_container", "v100_rank.py")
    peer = open(os.path.join(root, "python", "flliper", "srt", "layers", "moe", "formhp_v100_peer.py")).read()
    assert g.peer_supports_graphlib(entry) is ("--graphlib" in peer)


def test_mutant_the_old_gate_always_asks(tmp_path):
    src = open(g.__file__).read()
    assert src.count("    if not peer_supports_graphlib(spec.entry):") == 1
    s = _tree(tmp_path, "nothing")
    assert g.peer_supports_graphlib(s.entry) is False, "with the capability check removed this tree would be asked (the finding); the first test kills that mutant"
