# SPDX-License-Identifier: Apache-2.0
"""formhp-einecode onecard (13.11.2026): ONE visible card per V100 rank.

Finding at the running boot E4b (``nvv_c.sh nvidia-smi --query-compute-apps`` in the container): pid 2142323 (v100_rank.py --rank 3) held 13602 MiB on its own card
00000000:14:00.0 AND 308 MiB on 00000000:11:00.0, the card of rank 4 (pid 2142327, 6852 MiB there). Cause, at the code: both V100 ranks started WITHOUT CUDA_VISIBLE_DEVICES
(v100_init.sh's peer line is ``env -i`` with no such word; foreign_rank.child_env did not set it either), so each saw BOTH cards in the 580 namespace (index 0 = 11:00.0, index 1 =
14:00.0). The peer then enumerates the cards (``for i in range(torch.cuda.device_count()): torch.cuda.get_device_properties(i)``, formhp_v100_peer.py, the first torch.cuda use of the
process) and every thread that never calls set_device runs on the DEFAULT device 0 -- a context on device 0 is what the 308 MiB are. Rank 4's own card is index 0, which hides the effect
for it. Project rule: one physical card per process, cuda:0 unambiguous, identity by UUID.

Pinned here:
(1) v100_init.sh: the query carries the UUID; section 3b maps every rank's BDF to the UUID of ITS card in the namespace (an unknown BDF refuses by name); the peer's ``env -i`` line carries
    CUDA_VISIBLE_DEVICES=<that UUID>; the shell section is RUN with a fake nvidia-smi answer (the real bash, two ranks, two cards)
(2) the rank start of the server: ``foreign_rank_cards.bind`` puts CUDA_VISIBLE_DEVICES = the card's UUID into the spec's env; two ranks on two cards get two different single UUIDs
    (no comma list), each the UUID of the card with ITS bdf -- also when the cards are listed in reverse; the child really receives it
(3) the peer refuses BEFORE touching a card when it sees more than one (pure ``onecard_violation``, switch FLLIPER_V100_ONECARD, the check sits before the enumeration loop)
Mutants: the shell without the word on the peer line; bind without the word; the peer without the check.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import textwrap

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from flliper.srt.entrypoints import foreign_rank as fr  # noqa: E402
from flliper.srt.entrypoints import foreign_rank_cards as fc  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
V100_INIT = os.path.join(ROOT, "python", "flliper", "srt", "layers", "moe", "formhp_v100_container", "v100_init.sh")
PEER = os.path.join(ROOT, "python", "flliper", "srt", "layers", "moe", "formhp_v100_peer.py")

SMI_REAL_SHAPE = textwrap.dedent(
    """\
    0, GPU-1a000002-0000-4000-8000-000000000002, 00000000:11:00.0, 16384, 0, Tesla V100-SXM2-16GB
    1, GPU-fa000009-0000-4000-8000-000000000009, 00000000:14:00.0, 16384, 0, Tesla V100-SXM2-16GB
    """
)
U11 = "GPU-1a000002-0000-4000-8000-000000000002"
U14 = "GPU-fa000009-0000-4000-8000-000000000009"


# ---------------------------------------------------------------------------------------------------------------- (1) the shell
def _section_3b() -> str:
    t = open(V100_INIT).read()
    a = t.index("# ---- 3b. ONE card per rank")
    b = t.index("# ---- 4. peers")
    return t[a:b]


def _run_3b(q: str, ranks_bdfs: dict):
    decl = "declare -A BDF_OF=() UUID_OF=()\nRANKS=()\n" + "".join(f'RANKS+=("{r}"); BDF_OF[{r}]="{b}"\n' for r, b in ranks_bdfs.items())
    script = ("say(){ echo \"SAY $*\"; }\nrefuse(){ echo \"REFUSE $*\"; exit 7; }\nNVV=/fake/nvv_c.sh\n" + decl + f"q='{q}'\n" + _section_3b()
              + "for r in \"${RANKS[@]}\"; do echo \"UUID $r ${UUID_OF[$r]}\"; done\n")
    p = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=30)
    return p.returncode, p.stdout


def _csv(rows):
    return "\n".join(f"{b}, {used}, {u}" for b, used, u in rows)


def test_the_query_carries_the_uuid_and_the_peer_line_carries_the_word():
    t = open(V100_INIT).read()
    assert "--query-gpu=pci.bus_id,memory.used,uuid" in t
    line = [ln for ln in t.splitlines() if "PYTHONDONTWRITEBYTECODE=1" in ln and "setsid" not in ln]
    assert any('CUDA_VISIBLE_DEVICES="${UUID_OF[$r]}"' in ln for ln in line), "the peers' env -i words carry the card of THEIR rank (both peer and gate lines are checked below)"
    peer_start = t.index('setsid "$NVV" "$VPY" -I "$SCRIPT" --shm-dir "$SHM" --rank "$r"')
    assert 'CUDA_VISIBLE_DEVICES="${UUID_OF[$r]}"' in t[peer_start - 900:peer_start], "the word is on the very line that starts the peer"


def test_the_shell_maps_each_rank_bdf_to_the_uuid_of_its_card():
    rc, out = _run_3b(_csv([("00000000:11:00.0", 0, U11), ("00000000:14:00.0", 0, U14)]), {3: "0000:14:00.0", 4: "0000:11:00.0"})
    assert rc == 0, out
    assert f"UUID 3 {U14}" in out and f"UUID 4 {U11}" in out, out
    assert U14 != U11


def test_the_mapping_is_by_bdf_not_by_listing_order_and_ignores_case():
    rc, out = _run_3b(_csv([("00000000:14:00.0", 0, U14), ("00000000:11:00.0", 0, U11)]), {3: "0000:14:00.0", 4: "0000:11:00.0"})
    assert f"UUID 3 {U14}" in out and f"UUID 4 {U11}" in out, out
    rc, out = _run_3b(_csv([("00000000:1A:00.0", 0, U14)]), {3: "0000:1a:00.0"})
    assert rc == 0 and f"UUID 3 {U14}" in out, out


def test_an_unknown_bdf_refuses_by_name_before_any_peer_starts():
    rc, out = _run_3b(_csv([("00000000:11:00.0", 0, U11)]), {3: "0000:14:00.0"})
    assert rc == 7 and "REFUSE no V100 with bdf 0000:14:00.0 (rank 3)" in out, out


# ---------------------------------------------------------------------------------------------------------------- (2) the rank start of the server
def _spec(rank, bdf, **kw):
    base = dict(tp_rank=rank, python="/py", wrapper="/w", entry="/e", bdf=bdf)
    base.update(kw)
    return fr.ForeignRankSpec(**base)


def test_two_ranks_two_cards_two_different_single_uuids():
    cards = fc.parse_smi(SMI_REAL_SHAPE)
    for listing in (cards, list(reversed(cards))):
        b3 = fc.bind(_spec(3, "0000:14:00.0"), listing)
        b4 = fc.bind(_spec(4, "0000:11:00.0"), listing)
        e3, e4 = fr.child_env(b3, {}), fr.child_env(b4, {})
        assert e3["CUDA_VISIBLE_DEVICES"] == U14 and e4["CUDA_VISIBLE_DEVICES"] == U11
        for e in (e3, e4):
            assert "," not in e["CUDA_VISIBLE_DEVICES"] and e["CUDA_VISIBLE_DEVICES"].startswith("GPU-"), "exactly one card, by UUID"
        assert e3["CUDA_VISIBLE_DEVICES"] != e4["CUDA_VISIBLE_DEVICES"]


def test_a_rank_without_a_bound_card_does_not_inherit_the_servers_visible_devices():
    e = fr.child_env(_spec(3, "0000:14:00.0"), {"CUDA_VISIBLE_DEVICES": "0,1,2"})
    assert "CUDA_VISIBLE_DEVICES" not in e, "never the 595 world's list (the peer then refuses by name, see (3))"


def test_the_child_really_receives_the_one_card(tmp_path):
    entry = tmp_path / "e.py"
    entry.write_text("import os, sys\nfrom multiprocessing.connection import Connection\na = dict(zip(sys.argv[1::2], sys.argv[2::2]))\nc = Connection(int(a['--ready-fd']), readable=False)\n"
                     "c.send({'cvd': os.environ.get('CUDA_VISIBLE_DEVICES')})\nc.close()\n")
    spec = fc.bind(fr.ForeignRankSpec(tp_rank=3, python=sys.executable, wrapper="", entry=str(entry), bdf="0000:14:00.0"), fc.parse_smi(SMI_REAL_SHAPE))
    proc, reader = fr.launch_scheduler_rank(spec, "/tmp/p.pkl", environ={"CUDA_VISIBLE_DEVICES": "0,1,2", "FLLIPER_PDFLIP_EVIDENCE_DIR": str(tmp_path / "evd")})
    try:
        assert reader.poll(30)
        got = reader.recv()
    finally:
        proc.join(30)
    assert got == {"cvd": U14}


# ---------------------------------------------------------------------------------------------------------------- (3) the peer
def _peer_fn(name):
    import ast

    tree = ast.parse(open(PEER).read())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    ns = {"os": os, "Optional": __import__("typing").Optional}
    exec(compile(ast.Module(body=[node], type_ignores=[]), PEER, "exec"), ns)
    return ns[name]


def test_the_peer_names_a_rank_that_sees_more_than_its_card():
    v = _peer_fn("onecard_violation")
    assert v(1, "GPU-x") is None and v(0, None) is None
    msg = v(2, None)
    assert "sees 2 cards" in msg and "one card per rank" in msg and "CUDA_VISIBLE_DEVICES=None" in msg and "UUID" in msg
    assert "CUDA_VISIBLE_DEVICES='0,1'" in v(3, "0,1")


def test_the_peer_check_is_strict_by_default_and_switchable(monkeypatch):
    f = _peer_fn("onecard_strict")
    monkeypatch.delenv("FLLIPER_V100_ONECARD", raising=False)
    assert f() is True
    monkeypatch.setenv("FLLIPER_V100_ONECARD", "0")
    assert f() is False


def test_the_check_sits_before_the_enumeration_that_touches_every_card():
    src = open(PEER).read()
    a = src.index("_why = onecard_violation(_n_vis")
    b = src.index("for i in range(_n_vis):", a)
    c = src.index("torch.cuda.get_device_properties(i)", a)
    assert a < b < c, "device_count() creates no context; the first get_device_properties(i) may"
    assert "raise V100PeerError(_why)" in src[a:a + 300]


# ---------------------------------------------------------------------------------------------------------------- mutants
def test_mutant_shell_peer_line_without_the_word_is_red():
    t = open(V100_INIT).read()
    m = t.replace(' CUDA_VISIBLE_DEVICES="${UUID_OF[$r]}"', "")
    assert m != t
    peer_start = m.index('setsid "$NVV" "$VPY" -I "$SCRIPT" --shm-dir "$SHM" --rank "$r"')
    assert 'CUDA_VISIBLE_DEVICES="${UUID_OF[$r]}"' not in m[peer_start - 900:peer_start], "the mutant is caught by the first test above"


def test_mutant_bind_without_the_word_is_red(tmp_path):
    import importlib.util

    src = open(fc.__file__).read()
    old = '("CUDA_VISIBLE_DEVICES", c.uuid), '
    assert src.count(old) == 1
    p = tmp_path / "fc_mut.py"
    p.write_text(src.replace(old, ""))
    spec = importlib.util.spec_from_file_location("fc_mut_onecard", p)
    m = importlib.util.module_from_spec(spec)
    sys.modules["fc_mut_onecard"] = m
    spec.loader.exec_module(m)
    b = m.bind(_spec(3, "0000:14:00.0"), m.parse_smi(SMI_REAL_SHAPE))
    assert "CUDA_VISIBLE_DEVICES" not in dict(b.env), "the mutant lets the rank see both cards (test_two_ranks_two_cards... pins the word)"


def test_mutant_peer_without_the_check_is_red():
    src = open(PEER).read()
    m = src.replace("        _why = onecard_violation(_n_vis, os.environ.get(\"CUDA_VISIBLE_DEVICES\"))\n", "        _why = None\n")
    assert m != src and "raise V100PeerError(_why)" in m
    assert "_why = onecard_violation(_n_vis" not in m, "the mutant never asks; the source pin above fails"
