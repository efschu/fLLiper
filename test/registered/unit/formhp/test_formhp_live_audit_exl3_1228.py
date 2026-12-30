# SPDX-License-Identifier: Apache-2.0
"""FORMHP-LIVE-AUDIT over EXL3 experts: a row is the checkpoint's bytes on every card and in the RAM, so it is held against the file itself, whether anybody opened a storage or not. The checkpoint, its reader, the rows
and the audit are real; the cards are the processor."""
from __future__ import annotations

import os
import sys
import threading
import time
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

np = pytest.importorskip("numpy")
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flliper.srt import runtime_context as RC  # noqa: E402
from flliper.srt.layers.moe import formhp_live_audit as LA  # noqa: E402
from flliper.srt.layers.moe import formhp_nan_response as NR  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as SC  # noqa: E402

import test_formhp_exl3_onematrix_1222 as X  # noqa: E402
import test_formhp_v100_experts_exl3_1121 as G  # noqa: E402  (.. and one whose experts are gated: two matrices in front, as DeepSeek-V4.1's)
from test_formhp_exl3_onematrix_1222 import ckpt  # noqa: E402, F401  (a made-up checkpoint: two layers of four experts)

#: where they live: the host's card 0, the 3080s 1 and 2, the RAM 3, a V100 4; the row has the expert's number
TIERS = [[0, 1, 2, 3], [3, 0, 4, 1]]


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for n in ("", "_S", "_N", "_SWEEP_MIN", "_SLICE"):
        monkeypatch.delenv("FLLIPER_FORMHP_LIVE_AUDIT" + n, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_LIVE_AUDIT_BOOT_N", "9")
    monkeypatch.setattr(SC, "_AUDIT", {"source": None, "why": ""})
    monkeypatch.setattr(LA, "_SAID", {"line": None, "first": None})
    monkeypatch.setattr(NR, "_CONFIRMED", type(NR._CONFIRMED)(maxlen=256))


def driver(d, wrong=(), seats=(0, 1)):
    """``wrong``: {(layer, expert): whose bytes stand in his home instead}; ``seats``: the partner cards the host's reads."""
    wrong, of = dict(wrong), lambda l, e: X._expert(d, l, e)          # noqa: E731
    block = lambda l: X.XA.block_from_projections([of(l, wrong.get((l, e), e)) for e in range(X.E)])          # noqa: E731
    cards, tier_of = {0: [block(0), block(1)], 1: [block(0), block(1)]}, np.array(TIERS)
    home = np.tile(np.arange(X.E), (2, 1))

    def pull(seat, l, row, rows):
        for f, x in rows.items():
            x.copy_(getattr(cards[seat][l], f)[row])

    drv = NS(executor=NS(tables=NS(tier_of=tier_of, slot_of=np.where(tier_of == 3, -1, home), cpu_row=np.where(tier_of == 3, home, -1))), mover=NS(device=None), live_map=NS(version=0), cards=cards,
             store=NS(cpu=[[X.XR.rows_from_projections(*of(l, wrong.get((l, e), e))) for e in range(X.E)] for l in (0, 1)], host=NS(blocks=[block(0), block(1)])),
             mailbox=NS(bar=NS(paths=NS(ok=lambda reader, seat: reader == -1 and seat in seats, pull=pull))), state="idle", IDLE="idle", disabled=None, _done=threading.Event())
    drv._done.set()
    return drv


def audited(drv, d):
    aud = LA.LiveAudit(drv, LA.FileRows(d))
    assert aud.maybe_start(now=100.0, background=False)
    return aud.last


def who(got):
    return sorted(f.split(" home=")[0] for f in got["findings"])


def test_every_home_is_the_files_expert_and_a_wrong_one_is_found(ckpt):  # noqa: F811
    """The bytes of ANOTHER expert: nothing in the row says whose they are, no scale is odd, every sum is a number."""
    d, _raw = ckpt
    X._boot(d)
    got = audited(driver(d), d)
    assert got["findings"] == [] and {n: r["checked"] for n, r in got["res"].items()} == {"host": 2, "peer1": 2, "peer2": 1, "cpu": 2}, got
    assert not sum(r["skipped"] for r in got["res"].values())
    assert who(audited(driver(d, {(0, 0): 1, (1, 3): 2, (0, 2): 0, (1, 0): 3}), d)) == ["cpu layer=1 expert=0", "host layer=0 expert=0", "peer1 layer=1 expert=3", "peer2 layer=0 expert=2"]


@pytest.mark.parametrize("field", X.XA.FIELDS)
def test_one_bit_of_any_field(ckpt, field):  # noqa: F811
    d, _raw = ckpt
    X._boot(d)
    drv = driver(d)
    for blk, row in ((drv.store.host.blocks[1], 1), (drv.cards[1][0], 2)):
        getattr(blk, field)[row].reshape(-1).view(torch.uint8)[7] ^= 1
    got = audited(drv, d)
    assert who(got) == ["host layer=1 expert=1", "peer2 layer=0 expert=2"] and all(f"{field}: 1 bytes from byte 7 on" in f for f in got["findings"])


def rounds(drv, until, seconds=20.0):
    """The scheduler's boundaries until the audit's thread has said what it found."""
    end = time.monotonic() + seconds
    while not until() and time.monotonic() < end:
        LA.tick(drv)
        time.sleep(0.002)
    assert until()


def test_nobody_has_to_open_a_storage_and_a_finding_is_named_only(ckpt, monkeypatch, caplog):  # noqa: F811
    """As the server runs it: one home at a time beside the rounds. A wrong one is looked at twice before it counts, and no exchange stops for it."""
    d, _raw = ckpt
    X._boot(d)
    monkeypatch.setattr(RC, "get_server_args", lambda: NS(model_path=d))
    drv = driver(d, {(1, 3): 0})
    with caplog.at_level("INFO"):
        rounds(drv, lambda: getattr(drv, "_live_audit", None) is not None and drv._live_audit.audits >= 1)
    drv._live_audit._work.put("end")
    said = [r.getMessage() for r in caplog.records]
    (line,) = [m for m in said if m.startswith(LA.MARK + " O")]
    assert " ON: the live experts of host, peer1, peer2, cpu are held against the checkpoint's file; those of 1 static partner card(s) are not looked at (each looks at its own: FORMHP-V100-BYTES)" in line
    assert [m for m in said if "CONFIRMED tier=1 layer=1 expert=3" in m and "named only" in m] and not NR._CONFIRMED


def test_a_card_whose_rows_nobody_reads_is_named(ckpt):  # noqa: F811
    d, _raw = ckpt
    X._boot(d)
    drv = driver(d, {(0, 2): 0}, seats=(0,))
    assert "those of peer2 are NOT looked at: this card does not read their rows" in LA._covers(drv, LA.FileRows(d))
    got = audited(drv, d)
    assert got["findings"] == [] and got["res"]["peer2"] == {"checked": 0, "differ": 0, "skipped": 0} and got["res"]["peer1"]["checked"] == 2
    drv.mailbox.bar.paths = None
    assert LA.LiveAudit(drv, LA.FileRows(d)).tiers() == (("host", 0), ("cpu", 3))


def test_a_model_that_is_no_directory_here_is_said(ckpt, monkeypatch, caplog):  # noqa: F811
    d, _raw = ckpt
    X._boot(d)
    monkeypatch.setattr(RC, "get_server_args", lambda: NS(model_path="org/model"))
    with caplog.at_level("INFO"):
        LA.tick(driver(d))
    (line,) = [r.getMessage() for r in caplog.records if r.getMessage().startswith(LA.MARK + " O")]
    assert " OFF" in line and "'org/model' is no directory of this machine" in line


@pytest.mark.parametrize("bits", [{0: (4, 4), 1: (3, 5)}, {0: (2.5, 2.5), 1: (2.5, 3)}])
def test_gated_experts_and_half_bits(tmp_path, bits):
    """DeepSeek-V4.1-Flash: gate and up in one field, 2.5 bits. The file's record is the slot of a card and the row in RAM, byte for byte, and no other expert's."""
    raw = G._ckpt(str(tmp_path / "gated"), bits)
    src = LA.FileRows(str(tmp_path / "gated"))
    for l in bits:
        blk = G.XA.block_from_projections([raw[(l, e)] for e in range(G.E)])
        drv = NS(store=NS(host=NS(blocks={l: blk}), cpu={l: [X.XR.rows_from_projections(*raw[(l, e)]) for e in range(G.E)]}), mailbox=None)
        aud = LA.LiveAudit(drv, src)
        for e in range(G.E):
            want = aud._store(None, l, e)
            assert aud._compare(0, l, e, e, ref=want) == ("equal", "") and aud._compare(3, l, e, e, ref=want) == ("equal", "")
            assert aud._compare(0, l, e, (e + 1) % G.E, ref=want)[0] == "differ" and aud._compare(3, l, e, (e + 1) % G.E, ref=want)[0] == "differ"
