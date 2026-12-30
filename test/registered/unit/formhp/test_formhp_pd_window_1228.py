# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PD: the windows a prompt's end sends to the partner cards when its lower blocks have been computed without them. Start 53 (28.12.) ended here: "FormhpSequenceDisagreement: layer 20 window has
2549 rows, the pass started with 16" -- a partner card holds every window of a pass against the first one. Real partner loops on the CPU, and the rule itself over whole prompts of the toy model."""
import types

import pytest
import torch
from test_deepseek_v41_ahead_1227 import text_of
from test_deepseek_v41_keep_1227 import Chat, chat, toy  # noqa: F401
from test_deepseek_v41_pd_1228 import wide  # noqa: F401
from test_deepseek_v41_step_1227 import torch_forms  # noqa: F401
from test_formhp_prompt_split_1227 import hyt, kit, rig_factory  # noqa: F401

from flliper.srt import formhp_worker_forward as fw
from flliper.srt.models import deepseek_v41_server as S


def windows_of(x, monkeypatch):
    """(block, rows) of every window that would go to the partner cards, in order."""
    out, real = [], x.text.experts
    monkeypatch.setattr(x.text, "experts", lambda l, h, ids, w: out.append((l, int(h.shape[0]))) or real(l, h, ids, w))
    monkeypatch.setattr(x.text, "idle", lambda l, rows=0: out.append((l, max(16, rows))))
    return out


def held(windows, blocks):
    """The partner cards' rule (``FormhpPeerRuntime._serve_rest``): a pass is a window of every block, in their order, none with more rows than the first one has. -> the passes' first windows."""
    assert windows and len(windows) % blocks == 0
    passes = [windows[a: a + blocks] for a in range(0, len(windows), blocks)]
    for p in passes:
        assert [l for l, _n in p] == list(range(blocks)) and max(n for _l, n in p) == p[0][1], p
    return [p[0][1] for p in passes]


@pytest.mark.parametrize("n,pieces,rows,end", [(150, (), 80, True), (260, (64, 64), 72, True), (201, (16,) * 9, 90, True), (200, (30,) * 4, 48, False), (100, (), 100, True)])
def test_every_pass_begins_with_its_widest_window(wide, monkeypatch, n, pieces, rows, end):  # noqa: F811
    x = wide(rows, end)
    out = windows_of(x, monkeypatch)
    x.ask(text_of(n, n), 1, pieces=pieces, judged=False)
    first = held(out, x.text.cfg.layers)
    owed = x.text.owed(max(x.text.cfg.kv_sources))
    assert first == ([max(16, min(n, owed))] if end else [n - x.middle.count["tokens"]])          # one pass, the prompt's end; the wide pieces ask nobody


def test_the_rule_is_the_partner_cards_own(rig_factory, monkeypatch):  # noqa: F811
    """Real loops: windows nobody reads in front of ones that have forty rows. As wide as those at the beginning, the pass goes through, every sum exact; with sixteen rows a partner card refuses it."""
    me = types.SimpleNamespace(cfg=types.SimpleNamespace(hidden=kit.H, top_k=kit.K), home=torch.device("cpu"))
    said, served = [], fw.FormhpPeerRuntime._serve_rest

    def heard(self, blocks):
        try:
            return served(self, blocks)
        except Exception as exc:
            said.append(str(exc))
            raise

    monkeypatch.setattr(fw.FormhpPeerRuntime, "_serve_rest", heard)
    for first in (40, 0):
        rig, _calls = hyt._hyb_rig(rig_factory, True)
        host = rig.host
        host.prefillclock.emit = lambda line: None
        monkeypatch.setattr(fw, "get_formhp_host_runtime", lambda: host)

        def go():
            rnd = host.round_no
            for layer in range(kit.L):
                if layer < 2:
                    S.DeepseekV41ForCausalLM._idle(me, layer, 0 if layer else first)
                    assert not host.idle_window
                else:
                    h, (ids, w) = kit.make_h(rnd, layer, 40), kit.make_route(rnd, layer, 40)
                    out = host.moe_forward(layer, h, ids, w, shared_out=kit.shared_out(rig.W, h))
                    assert torch.equal(out.float(), kit.dense_reference(rig.W, layer, h, ids, w).to(kit.DT).float())

        if first:
            go(), go()
            rig.forward(12)                                                                     # (an ordinary pass behind them)
            rig.close()
            assert not said
        else:
            with pytest.raises(Exception):
                go()
            assert said and "layer 2 window has 40 rows, the pass started with 16" in said[0], said


def test_the_wide_window_nobody_reads(monkeypatch):
    tier, seen = torch.tensor([[3, 1, 0, 0, 2, 0], [3, 3, 1, 4, 0, 1]], dtype=torch.uint8), []
    rt = types.SimpleNamespace(tier_map=types.SimpleNamespace(host_tables=lambda: (tier, None, None)), cpu_tier=types.SimpleNamespace(max_rows=8), idle_window=False)
    monkeypatch.setattr(fw, "get_formhp_host_runtime", lambda: rt)
    monkeypatch.setattr(fw, "formhp_host_routed", lambda l, h, ids, w: seen.append((l, h, ids, w, rt.idle_window)))
    me = types.SimpleNamespace(cfg=types.SimpleNamespace(hidden=32, top_k=3), home=torch.device("cpu"))
    S.DeepseekV41ForCausalLM._idle(me, 0, 2549), S.DeepseekV41ForCausalLM._idle(me, 1, 40), S.DeepseekV41ForCausalLM._idle(me, 1)
    assert [tuple(h.shape) for _l, h, *_r in seen] == [(2549, 32), (40, 32), (16, 32)] and all(flag for *_r, flag in seen) and not rt.idle_window
    assert not any(bool(w.any()) or bool(h.any()) for _l, h, _i, w, _f in seen) and seen[0][2][5].tolist() == [2, 3, 5] and seen[1][2][5].tolist() == [0, 1, 2]
