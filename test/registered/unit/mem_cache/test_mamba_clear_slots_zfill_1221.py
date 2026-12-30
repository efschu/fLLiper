"""nemochonk-1221 (zfill): MambaPool.clear_slots runs at every admitted request -- in a profile of the 95B two index-put kernels of 963 / 959 us
(the recurrent states) and one of 12 us (the conv rows) outside the graph, torch's gather/scatter kernel over an expanded zero tensor.

Pinned (CPU): index_fill_ zeroes exactly the given slots of every conv layer and of the temporal state, every other slot bit for bit as
before -- the same tensors as the index-put form (the switch off); a MUTANT filling dim 0 (the layers) instead of dim 1 (the slots) is
caught; FLLIPER_MAMBA_SLOT_ZERO_FILL on by default."""
import inspect
import textwrap
import types

import pytest
import torch

from flliper.srt.mem_cache import memory_pool as MP

SWITCH = "FLLIPER_MAMBA_SLOT_ZERO_FILL"


def _pool(seed=0):
    g = torch.Generator().manual_seed(seed)
    conv = [torch.randn(4, 9, 3, 16, generator=g).to(torch.bfloat16), torch.randn(4, 9, 3, 8, generator=g).to(torch.bfloat16)]
    temporal = torch.randn(4, 9, 2, 8, 16, generator=g)
    p = types.SimpleNamespace(_slot_siblings=[], mamba_cache=types.SimpleNamespace(conv=conv, temporal=temporal))
    p.clear_slots = types.MethodType(MP.MambaPool.clear_slots, p)
    return p


def _state(p):
    return [t.clone() for t in p.mamba_cache.conv] + [p.mamba_cache.temporal.clone()]


@pytest.mark.parametrize("idx", [[3], [0, 8], [2, 5, 6]])
def test_index_fill_zeroes_the_slots_like_the_index_put(monkeypatch, idx):
    monkeypatch.setenv(SWITCH, "1")
    a = _pool()
    before = _state(a)
    a.clear_slots(torch.tensor(idx))
    monkeypatch.setenv(SWITCH, "0")
    b = _pool()
    b.clear_slots(torch.tensor(idx))
    for x, y, z in zip(_state(a), _state(b), before):
        assert torch.equal(x, y), "index_fill_ and the index-put form differ"
        keep = [s for s in range(x.shape[1]) if s not in idx]
        assert torch.equal(x[:, keep], z[:, keep]) and bool((x[:, idx] == 0).all())


def test_mutant_filling_the_layers_is_caught(monkeypatch):
    src = textwrap.dedent(inspect.getsource(MP.MambaPool.clear_slots))
    a = "self.mamba_cache.temporal.index_fill_(1, idx, 0)"
    assert src.count(a) == 1
    ns = {}
    exec(compile(src.replace(a, "self.mamba_cache.temporal.index_fill_(0, idx.clamp_max(3), 0)"), "<zfill-mutant>", "exec"),
         vars(MP), ns)
    monkeypatch.setenv(SWITCH, "1")
    p = _pool()
    p.clear_slots = types.MethodType(ns["clear_slots"], p)
    p.clear_slots(torch.tensor([2, 5]))
    t = p.mamba_cache.temporal
    ok = bool((t[:, [2, 5]] == 0).all()) and not bool((t[2] == 0).all())      # what the right code leaves
    assert not ok, "the mutant went unnoticed"


def test_the_switch_is_on_by_default_and_turns_in_the_running_server(monkeypatch):
    monkeypatch.delenv(SWITCH, raising=False)
    assert MP.slot_zero_fill_on()
    monkeypatch.setenv(SWITCH, "0")
    assert not MP.slot_zero_fill_on()
    from flliper.srt.formhp_pf2b_switches import NAMES

    assert SWITCH in NAMES
    assert "index_fill_(1, idx, 0)" in inspect.getsource(MP.MambaPool.clear_slots)
