# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-corridorblocks-1125 (223): the corridor admission cuts a pass of a READY layer-bound PF2b episode in WHOLE BLOCKS.

Z1D25 (3581f3568d) and Z1D27 (660442e3f8), a 206k request each: "[#656 CORRIDOR-ADMISSION] NARROWED this prefill chunk from 81920 to
74624 tokens" (78272 in Z1D25) -- behind the PF2b seam that had fixed the pass at 40 blocks of 2048. The stage pipeline got 36 blocks + 896 rows; both V100
stages stood 30 s on "pass 2: a flag never came (wait status 1)", "PEER-DEAD rank 3", the server was gone. The corridor's grid is 64 tokens (the GDN
prefill's own); an episode's is its block. CPU only, plain pytest, never -n."""
from __future__ import annotations

import sys
import types


def test_223_an_episodes_pass_is_cut_in_whole_blocks(monkeypatch):
    from flliper.srt.managers import corridor_admission as CA   # in the test: the import at collection changed what a later test file saw (torch's device)

    hr = types.SimpleNamespace(live_width=lambda: 2048)
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_pf2b_hostroom", hr)
    assert CA._pf2b_whole_blocks(81920, 74624) == 73728          # Z1D27: 36 blocks + 896 rows -> 36 blocks
    assert CA._pf2b_whole_blocks(81920, 78272) == 77824          # Z1D25: 38 blocks + 448 rows -> 38 blocks
    assert CA._pf2b_whole_blocks(81920, 73728) == 73728          # whole already
    assert CA._pf2b_whole_blocks(81920, 1024) == 2048            # a stage pass is never below one block (its need is the block's)
    # no stage pass: today's path keeps the corridor's own grid
    assert CA._pf2b_whole_blocks(4032, 3968) == 3968 and CA._pf2b_whole_blocks(2048, 1024) == 1024
    hr.live_width = lambda: 0                                    # no READY episode
    assert CA._pf2b_whole_blocks(81920, 74624) == 74624
    hr.live_width = lambda: (_ for _ in ()).throw(RuntimeError("unreadable"))
    assert CA._pf2b_whole_blocks(81920, 74624) == 74624          # never an error out of the gate
    monkeypatch.delitem(sys.modules, "flliper.srt.formhp_pf2b_hostroom")
    assert CA._pf2b_whole_blocks(81920, 74624) == 74624          # PF2b not loaded


def _hr(width=2048, calls=8, episode=16):
    return types.SimpleNamespace(live_width=lambda: width, host_wide_now=lambda: calls, _LIVE={"episode": episode})


def test_270_a_stage_pass_is_priced_by_one_host_call_not_by_its_width(monkeypatch, caplog):
    """Z1D62 (4b1a4df8cc): "NARROWED this prefill chunk from 81920 to 26624 tokens: the card can fund 797 MiB of forward transient
    after relief and the full width prices at 2381 MiB" -- the episode took four passes instead of three (36.97 s against 34.55 s)."""
    import logging

    from flliper.srt.managers import corridor_admission as CA

    monkeypatch.delenv(CA.PF2B_BY_CALL_ENV, raising=False)
    monkeypatch.setitem(CA._PF2B_BY_CALL, "kept", 0)
    monkeypatch.setitem(CA._PF2B_BY_CALL, "said_episode", -1)
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_pf2b_hostroom", _hr())
    mib = 1024 * 1024
    price = lambda rows: rows * (2381.0 * mib / 81920.0)         # noqa: E731 -- the log's own figure: 29 KB a token
    assert CA._pf2b_stage_call_rows(81920) == 16384              # HOST_WIDE 8 x 2048
    with caplog.at_level(logging.INFO):
        assert CA._pf2b_keeps_width(81920, 26624, 797.0 * mib, price) is True        # one call = 476 MiB <= 797: the pass keeps 40 blocks
        assert CA._pf2b_keeps_width(81920, 26624, 797.0 * mib, price) is True
    said = [r.getMessage() for r in caplog.records if "keeps its 81920 tokens" in r.getMessage()]
    assert len(said) == 1 and "16384 rows = 476 MiB" in said[0] and "funds 797 MiB" in said[0] and "cut it to 26624" in said[0], said   # once per episode
    assert CA._PF2B_BY_CALL["kept"] == 2
    # one host call does not fit either: cut as before (whole blocks, (223))
    assert CA._pf2b_keeps_width(81920, 8192, 300.0 * mib, price) is False
    # a pass no wider than one call, no READY episode, the switch off, PF2b not loaded, an unreadable module, an unpriced call: the corridor's figure
    assert CA._pf2b_stage_call_rows(16384) == 0 and CA._pf2b_keeps_width(16384, 8192, 797.0 * mib, price) is False
    assert CA._pf2b_keeps_width(81920, 26624, 797.0 * mib, lambda rows: None) is False
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_pf2b_hostroom", _hr(width=0))
    assert CA._pf2b_stage_call_rows(81920) == 0
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_pf2b_hostroom", _hr())
    monkeypatch.setenv(CA.PF2B_BY_CALL_ENV, "0")
    assert CA._pf2b_stage_call_rows(81920) == 0 and CA._pf2b_keeps_width(81920, 26624, 797.0 * mib, price) is False
    monkeypatch.delenv(CA.PF2B_BY_CALL_ENV)
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_pf2b_hostroom", types.SimpleNamespace(live_width=lambda: (_ for _ in ()).throw(RuntimeError("x"))))
    assert CA._pf2b_stage_call_rows(81920) == 0
    monkeypatch.delitem(sys.modules, "flliper.srt.formhp_pf2b_hostroom")
    assert CA._pf2b_stage_call_rows(81920) == 0


def test_270_the_gate_asks_the_call_price_before_it_cuts():
    import inspect

    from flliper.srt.managers import corridor_admission as CA

    src = inspect.getsource(CA.PrefillAdmissionGate.granted_width)
    i, j = src.index("_pf2b_keeps_width(requested, granted, budget, price)"), src.index("_pf2b_whole_blocks(requested, granted)")
    assert i < j, "the pass that keeps its width is never counted as a cut"
    assert src.index("self.cuts += 1") > i
