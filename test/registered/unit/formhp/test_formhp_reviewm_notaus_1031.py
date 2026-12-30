# SPDX-License-Identifier: Apache-2.0
"""formhp-reviewm-1031 (H1): the narrow emergency brakes FLLIPER_FORMHP_MOE_LEAN_FMT and FLLIPER_FORMHP_ZC_PEERS_FMT (default ON) -- CPU only."""

from __future__ import annotations

import logging
import os
import sys
import types

os.environ.setdefault("TRITON_INTERPRET", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.environ import envs  # noqa: E402
from flliper.srt.expfmt import entry as EN  # noqa: E402
from flliper.srt.layers.moe import formhp_moe_lean as lean  # noqa: E402
from flliper.srt.layers.moe import formhp_zc as Z  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402
from test_formhp_expfmt_more_marlin_1030 import D_AWQ, D_FP8C, D_GPTQ_ACT, D_I8, H  # noqa: E402
from test_formhp_moe_lean_1029 import _arena  # noqa: E402
from test_formhp_moe_lean_fmt_1031 import _grouped_arena  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")


def test_both_switches_are_registered_and_default_on(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_MOE_LEAN_FMT", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_ZC_PEERS_FMT", raising=False)
    assert envs.FLLIPER_FORMHP_MOE_LEAN_FMT.get() is True and envs.FLLIPER_FORMHP_ZC_PEERS_FMT.get() is True
    assert lean.lean_fmt_on() is True
    assert Z.peers_enabled(True) and Z.peers_enabled(False)
    for existing in ("FLLIPER_FORMHP_MOE_LEAN", "FLLIPER_FORMHP_ZC_PEERS"):  # unchanged
        assert getattr(envs, existing).get() is True


@pytest.mark.parametrize("d", [D_AWQ, D_GPTQ_ACT, D_I8, D_FP8C], ids=lambda d: d.key)
def test_lean_fmt_off_keeps_only_nvfp4_and_int4_sym_on_the_lean_chain(d, monkeypatch, caplog):
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    h = torch.randn(4, H).to(torch.bfloat16)
    arena = _grouped_arena(d)
    monkeypatch.delenv("FLLIPER_FORMHP_MOE_LEAN_FMT", raising=False)
    assert lean.lean_applies(h, arena, "filtered") is True                 # default ON: every format
    monkeypatch.setenv("FLLIPER_FORMHP_MOE_LEAN_FMT", "0")
    lean._REFUSED.clear()
    with caplog.at_level(logging.WARNING):
        assert lean.lean_applies(h, arena, "filtered") is False
        assert lean.lean_applies(h, arena, "filtered") is False
    assert caplog.text.count("FLLIPER_FORMHP_MOE_LEAN_FMT=0") == 1         # named, once
    monkeypatch.setenv("FLLIPER_FORMHP_MOE_LEAN", "0")                     # the wide switch is untouched and still wins
    monkeypatch.setenv("FLLIPER_FORMHP_MOE_LEAN_FMT", "1")
    assert lean.lean_applies(h, arena, "filtered") is False


def test_lean_fmt_off_leaves_nvfp4_and_int4_sym_on_the_lean_chain(monkeypatch):
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_MOE_LEAN_FMT", "0")
    EN.set_current(None)
    nv = _arena()
    h = torch.randn(4, 64).to(torch.bfloat16)
    assert lean.lean_applies(h, nv, "filtered")
    i4 = _arena()
    i4.gs13 = i4.gs2 = None
    i4.s13 = torch.zeros(i4.s13.shape[0], 1, i4.s13.shape[2], dtype=torch.bfloat16)
    i4.s2 = torch.zeros(i4.s2.shape[0], 1, i4.s2.shape[2], dtype=torch.bfloat16)
    assert lean.lean_applies(h, i4, "filtered")


def test_peers_enabled_truth_table(monkeypatch):
    for zp, fm_, path, want in [("1", "1", True, True), ("1", "0", True, False), ("1", "0", False, True), ("0", "1", True, False),
                                ("0", "1", False, False), ("1", "1", False, True)]:
        monkeypatch.setenv("FLLIPER_FORMHP_ZC_PEERS", zp)
        monkeypatch.setenv("FLLIPER_FORMHP_ZC_PEERS_FMT", fm_)
        assert Z.peers_enabled(path) is want, (zp, fm_, path)


def test_attach_peer_zc_format_path_off_only_by_the_fmt_switch(monkeypatch, caplog):
    monkeypatch.setattr(Z, "_SHARE", None)
    ex = types.SimpleNamespace(rank=1, geometry=types.SimpleNamespace(seat_of=lambda r: 0, hidden_size=H, top_k=3, max_decode_rows=8))
    peer = types.SimpleNamespace(exchange=ex)
    dev = torch.device("cuda", 0)
    monkeypatch.setenv("FLLIPER_FORMHP_ZC_PEERS_FMT", "0")
    monkeypatch.setattr(Z, "zc_wfmt", lambda: -1)                           # the generic format path
    with caplog.at_level(logging.INFO):
        assert Z.attach_peer_zc(peer, device=dev) is None
    assert "FLLIPER_FORMHP_ZC_PEERS_FMT=0, generic format path" in caplog.text
    caplog.clear()
    monkeypatch.setattr(Z, "zc_wfmt", lambda: 1)                            # a slot-kernel format (INT4 g128): not touched by the switch
    with caplog.at_level(logging.INFO):
        assert Z.attach_peer_zc(peer, device=dev) is None                   # still None: no shared board here -- but NOT by the fmt switch
    assert "ZC_PEERS_FMT=0, generic" not in caplog.text and "no shared board" in caplog.text
