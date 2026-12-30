# SPDX-License-Identifier: Apache-2.0
"""FORMHP-L3D and FORMHP-ONE-PIECE: a conversation on the disk does not know how the state pool lies in memory. What a server with the layers one behind the other wrote is read by one whose slots lie in one piece, and the
other way round, through the CPU's view of a slot in host RAM and through the card's copy.

The servers, the tree and the disk are test_formhp_l3d_1221's; here the pool's tensors are laid anew under it (formhp_one_piece.Entry). MUTANT: the old distances in a new pool."""
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(__file__)

import pytest
import torch

import test_formhp_l3d_1221 as T
from flliper.srt import formhp_l3d as L3
from flliper.srt import formhp_one_piece as O
from flliper.srt import formhp_statecache as S
from test_formhp_l3d_1221 import _no_tier_left_behind  # noqa: F401

GRANULE = 4096


@pytest.fixture
def lay(monkeypatch):
    """``lay(how)``: the next server's pool lies so: "layers" (as the fixture has it) or "pieces"; ``view`` = the CPU sees the slots."""
    real, how = T.build_fixture, {}
    S._STATE.clear()

    def build(cfg):
        cache, allocator, pool = real(cfg)
        mc = cache.req_to_token_pool.mamba_pool.mamba_cache
        t, conv = mc.temporal, list(mc.conv)
        layers, slots = int(t.shape[0]), int(t.shape[1])
        S._STATE.clear()
        if how["lie"] == "pieces":
            entry = O.slot_entry(layers, tuple(t.shape[2:]), t.dtype, [tuple(c.shape[2:]) for c in conv], conv[0].dtype, GRANULE)
            raw = torch.zeros(slots * entry.bytes, dtype=torch.uint8)
            object.__setattr__(mc, "temporal", entry.view(raw, slots, "ssm"))
            object.__setattr__(mc, "conv", [entry.view(raw, slots, k) for k in entry.parts if k != "ssm"])
            S._STATE.update(entry=entry, raw=raw, t=mc.temporal)
        sb = int(t[0, 0].numel()) * t.element_size()
        S._STATE.update(ptr=int(mc.temporal.data_ptr()), slots=slots, slot_bytes=sb, cpu_view=how["view"], cpu_ids=[True] * slots, zone=None)
        return cache, allocator, pool

    monkeypatch.setattr(T, "build_fixture", build)
    yield lambda lie, view: how.update(lie=lie, view=view)
    S._STATE.clear()


def _came_back(monkeypatch, tmp_path, lay, first, then, view):
    """A session of the first server, asked for again at the second. -> the states as they were and as they came, the second server."""
    (tmp_path / "l3").mkdir()
    root = tmp_path / "l3" / "nc-direct"
    lay(first, view)
    s1, prompt, out, states = T._session(monkeypatch, root)
    d = max(states)
    assert s1.l3.stats["ssm_cpu_out" if view else "ssm_dev_out"] >= 1 and not s1.l3.stats["ssm_dev_out" if view else "ssm_cpu_out"]
    lay(then, view)
    s2 = T._Server(monkeypatch, root)
    assert s2.verdict == "match", "the same store: how the pool lies is nobody's identity"
    nxt = list(prompt) + list(out) + [7001 + i for i in range(40)]
    _req, lk, rj = s2.arrive_and_restore("b-arrive", nxt)
    assert lk.answer is not None and rj is not None and rj.ok and rj.d == d, rj and rj.why
    assert s2.l3.stats["ssm_cpu_in" if view else "ssm_dev_in"] == 1
    r2 = s2.req("b", nxt)
    assert len(r2.prefix_indices) == d
    T._check_rows(s2, r2, nxt, d)
    return states[d], s2.state_of(dict(s2.path_states())[d]), s2


@pytest.mark.parametrize("view", [True, False])
@pytest.mark.parametrize("first,then", [("layers", "pieces"), ("pieces", "layers"), ("pieces", "pieces")])
def test_a_conversation_comes_back_however_the_pool_lies(monkeypatch, tmp_path, lay, first, then, view):
    (t_was, c_was), (t_now, c_now), s2 = _came_back(monkeypatch, tmp_path, lay, first, then, view)
    assert bool(t_was.any()) and torch.equal(t_now, t_was) and all(torch.equal(a, b) for a, b in zip(c_now, c_was))
    if then == "pieces":                                       # nothing beside its own slot was written
        entry, raw = S.one_piece(), S._STATE["raw"].view(-1, S.one_piece().bytes)
        mine = {sid for _d, sid in s2.path_states()}
        assert mine and all(bool(raw[k].any()) == (k in mine) for k in range(raw.shape[0])) and entry.bytes % GRANULE == 0


def test_mutant_the_old_distances_in_a_new_pool(monkeypatch, tmp_path, lay):
    def old(sid):
        sb = int(S._STATE["slot_bytes"])
        return int(S._STATE["ptr"]) + int(sid) * sb, int(S._STATE["slots"]) * sb, sb

    monkeypatch.setattr(L3, "_layer_span", old)
    (t_was, _c), (t_now, _c2), _s2 = _came_back(monkeypatch, tmp_path, lay, "layers", "pieces", True)
    assert not torch.equal(t_now, t_was)
