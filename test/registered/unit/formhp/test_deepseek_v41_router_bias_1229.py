# SPDX-License-Identifier: Apache-2.0
"""The routers' bias of DeepSeek-V4.1 as it was published, instead of the F16 an EXL3 export has: where it stands in, where it does not, that every way a card reads its weights has it, that it changes picks, and the log's line."""
import json
import struct
import types

import pytest
import torch
from safetensors.torch import save_file

from flliper.srt.models import deepseek_v41_router as R
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

NAME = "layers.{}.ffn.gate.bias".format


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(R.ENV, raising=False)
    monkeypatch.setattr(R, "_SEEN", {"exact": 0, "rounded": 0, "own": 0})


def test_the_table():
    t = R._table()
    assert sorted(t) == sorted(NAME(l) for l in range(40)) and all(v.shape == (384,) and v.dtype == torch.float32 and bool(v.isfinite().all()) for v in t.values())
    # what it is for: F16 puts experts together that are apart
    assert all(len(v.half().unique()) < 0.75 * len(v.unique()) for v in t.values()) and max(float((v - v.half().float()).abs().max()) for v in t.values()) > 0.015


def test_the_published_values_stand_in_for_their_own_rounding_and_for_nothing_else(monkeypatch):
    t = R._table()
    for l in (0, 39):
        got = R.exact(NAME(l), t[NAME(l)].half())
        assert got.dtype == torch.float32 and torch.equal(got, t[NAME(l)])
    assert R.line().startswith("DS41 router bias: fp32, 2 blocks with the published values, 0 as")
    other = t[NAME(3)].half().clone()
    other[7] += 0.5                                              # (another model of this kind: tuned, or merged)
    assert R.exact(NAME(3), other) is other and R.exact(NAME(3), t[NAME(4)].half()).dtype == torch.float16
    assert R.line().startswith("DS41 router bias: fp16, 2 blocks as the checkpoint has them (they are not")
    for name, x in (("layers.3.ffn.gate.bias_vl", torch.zeros(384)), ("layers.3.ffn.gate.weight", torch.zeros((384, 4)).half()), ("mtp.0.ffn.gate.bias", torch.zeros(128).half()), (NAME(3), t[NAME(3)])):
        assert R.exact(name, x) is x


def test_the_way_back(monkeypatch):
    monkeypatch.setenv(R.ENV, "fp16")
    x = R._table()[NAME(5)].half()
    assert R.exact(NAME(5), x) is x and R.line().startswith("DS41 router bias: fp16, 1 blocks as the checkpoint has them (FLLIPER_DS41_ROUTER_BIAS=fp16)")
    monkeypatch.setenv(R.ENV, "bf16")
    with pytest.raises(ValueError, match="fp32"):
        R.exact(NAME(5), x)


def test_a_checkpoint_with_the_values_in_f32_keeps_them():
    x = R._table()[NAME(5)] + 1.0
    assert R.exact(NAME(5), x) is x and R.line().startswith("DS41 router bias: fp32, 0 blocks with the published values, 1 as")


def test_the_host_and_a_partner_card_read_the_same(tmp_path):
    """The host's text model and a stage of the pipeline: the same values, in fp32, out of a file that has them in F16."""
    from flliper.srt.models import deepseek_v41_server as S
    from flliper.srt.models import deepseek_v41_stage as ST

    t = R._table()[NAME(2)]
    save_file({NAME(2): t.half(), "layers.2.ffn_norm.weight": torch.arange(8.0).to(torch.bfloat16)}, str(tmp_path / "a.safetensors"))
    raw = (tmp_path / "a.safetensors").read_bytes()
    size = struct.unpack("<Q", raw[:8])[0]
    head = {k: v for k, v in json.loads(raw[8: 8 + size]).items() if k != "__metadata__"}
    names = {n: {"file": "a.safetensors", "dtype": ST._DTYPES[e["dtype"]], "shape": tuple(e["shape"]), "bytes": e["data_offsets"][1] - e["data_offsets"][0], "at": 8 + size + e["data_offsets"][0]} for n, e in head.items()}
    cls = next(c for c in vars(ST).values() if isinstance(c, type) and hasattr(c, "_read") and hasattr(c, "_stands"))
    me, jobs, at = types.SimpleNamespace(names=lambda: names, dir=str(tmp_path)), [], 0
    for n in names:
        jobs.append((n, at, cls._stands(n, names[n])))
        at += -(-jobs[-1][2] // ST.ALIGN) * ST.ALIGN
    out = cls._read(me, jobs, at)
    there = {n: out[a: a + s].view(torch.float32) for n, a, s in jobs}
    assert torch.equal(there[NAME(2)], t) and torch.equal(there["layers.2.ffn_norm.weight"], torch.arange(8.0))
    trunk = types.SimpleNamespace(plain={}, packed={}, home=torch.device("cpu"), piece=None, beside=0)
    trunk._stand = types.MethodType(S._Trunk._stand, trunk)
    S._Trunk.put(trunk, NAME(2), R.exact(NAME(2), t.half()))
    assert torch.equal(S._Trunk.get(trunk, NAME(2)), there[NAME(2)])


def test_it_changes_picks():
    """Scores as close as a router's are: the sums are made and compared in fp32, and some tokens get another sixth expert."""
    t = R._table()[NAME(9)]
    s = 1.0 + 0.15 * torch.randn((4000, 384), generator=torch.Generator().manual_seed(0))
    a, b = ((s + x).topk(6, -1).indices.sort(-1).values for x in (t, t.half().float()))
    share = float((a != b).any(-1).float().mean())
    assert 0.005 < share < 0.2, share


@pytest.mark.parametrize("start", ["fp32", "fp16"])
def test_it_is_turned_while_the_server_runs(monkeypatch, caplog, start):
    """In front of a prompt, over the very tensors the recorded rounds read; to and fro, and to nothing else than the two."""
    monkeypatch.setenv(R.ENV, start)
    t, other = R._table(), R._table()[NAME(1)].half()
    other[3] += 1.0                                              # (not the published model's)
    plain = {NAME(l): R.exact(NAME(l), t[NAME(l)].half()).float() for l in (0, 39)} | {NAME(1): R.exact(NAME(1), other).float(), "layers.0.ffn.gate.bias_vl": torch.zeros(384)}
    kept, at, x = {n: v.clone() for n, v in plain.items()}, {n: v.data_ptr() for n, v in plain.items()}, R.Turned(plain)

    def holds(mode):
        for l in (0, 39):
            assert torch.equal(plain[NAME(l)], t[NAME(l)] if mode == "fp32" else t[NAME(l)].half().float())
        assert all(torch.equal(plain[n], kept[n]) for n in (NAME(1), "layers.0.ffn.gate.bias_vl")) and at == {n: v.data_ptr() for n, v in plain.items()}

    holds(start)
    assert not x.look()
    with caplog.at_level("INFO", logger=R.logger.name):
        for mode in ("fp16", "fp32", "fp16") if start == "fp32" else ("fp32", "fp16", "fp32"):
            monkeypatch.setenv(R.ENV, mode)
            caplog.clear()
            assert x.look() and not x.look()
            holds(mode)
            assert [r.getMessage()[:22] for r in caplog.records] == [f"DS41 router bias: {mode}"] and caplog.records[0].getMessage().endswith("turned while the server runs")
        monkeypatch.setenv(R.ENV, "bf16")
        caplog.clear()
        assert not x.look() and not x.look() and len(caplog.records) == 1
        holds(mode)


def test_the_server_turns_it_in_front_of_a_prompt_alone():
    """Behind the rounds' landing and before the prompt's first block; never in a round."""
    import inspect

    from flliper.srt.models import deepseek_v41_server as S

    code = inspect.getsource(S.DeepseekV41ForCausalLM.forward)
    decode, prompt = code.index("return self._round_step(self.decode_graph_rung_for"), code.index("self._router_bias.look()")
    assert decode < code.index("self.rounds_ahead.land()") < prompt < code.index("slots = [int(x)") and code.count("_router_bias.look") == 1
