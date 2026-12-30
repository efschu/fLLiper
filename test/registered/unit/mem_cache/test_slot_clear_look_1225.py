# SPDX-License-Identifier: Apache-2.0
"""FORMHP-SLOT-CLEAR: the start's look at what empties a new request's recurrent state. A fault nobody notices is planted in every state and both ways: a layer left out, the layers taken for the slots, the
neighbour emptied too, a conv state or a side state forgotten, almost zero, a zero with a sign."""
import types

import pytest
import torch

from flliper.srt import formhp_selftest_report as REP
from flliper.srt import formhp_statecache as SC
from flliper.srt.mem_cache import memory_pool as MP
from flliper.srt.mem_cache import slot_clear as C
from flliper.srt.mem_cache.ple_state_pool import NGramPool, ShortConvPool
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=12, suite="base-a-test-cpu")

LAYERS, SLOTS, EOS = 4, 9, 11


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(MP.SLOT_FILL_ENV, raising=False)
    monkeypatch.setattr(MP, "_SLOT_WAY", [None])
    monkeypatch.setattr(SC, "_STATE", {})


def _pool(clear=None):
    conv = [torch.zeros(LAYERS, SLOTS, 3, 16, dtype=torch.bfloat16), torch.zeros(LAYERS, SLOTS, 3, 8, dtype=torch.bfloat16)]
    p = types.SimpleNamespace(mamba_cache=types.SimpleNamespace(conv=conv, temporal=torch.zeros(LAYERS, SLOTS, 2, 8, 16)))
    p._slot_siblings = [ShortConvPool(size=SLOTS - 1, state_shape=(6, 3), layer_ids=[0, 2], dtype=torch.bfloat16, device="cpu"), NGramPool(size=SLOTS - 1, context_len=3, eos_token_id=EOS, device="cpu")]
    p.clear_slots = types.MethodType(clear or MP.MambaPool.clear_slots, p)
    return p


def _holder(p, free=(3, 4, 5, 6)):
    return types.SimpleNamespace(mamba_pool=p, mamba_allocator=types.SimpleNamespace(free_slots=torch.tensor(free)))


def _all(p):
    return [*p.mamba_cache.conv, p.mamba_cache.temporal, p._slot_siblings[0].conv_state, p._slot_siblings[1].context]


def _born(p):
    return all(bool((t == 0).all()) for t in _all(p)[:-1]) and bool((_all(p)[-1] == EOS).all())


@pytest.mark.parametrize("env,used", [(None, "the fill kernel"), ("0", "the index-put")])
def test_both_ways_are_looked_at_and_the_pool_is_left_as_it_was_born(monkeypatch, caplog, env, used):
    if env is not None:
        monkeypatch.setenv(MP.SLOT_FILL_ENV, env)
    p, ways = _pool(), []
    real = MP.MambaPool.clear_slots
    p.clear_slots = lambda idx: (ways.append((MP.slot_zero_fill_on(), idx.tolist())), real(p, idx))[1]
    with caplog.at_level("INFO"):
        line = C.at_the_start(_holder(p))
    assert ways == [(False, [3, 5])] * 2 + [(True, [3, 5])] * 2 and _born(p) and MP._SLOT_WAY == [None]
    assert line.startswith("FORMHP-SLOT-CLEAR selftest ok: slots 3 and 5, full of garbage in 4 layers (2 conv states, the recurrent state, ShortConvPool, NGramPool)") and f"in use: {used} (" in line
    assert "slot 4 beside them keeps its own" in line and [r.levelname for r in caplog.records if r.getMessage() == line] == ["INFO"]
    assert REP.verdict(line) is True and REP.name_of(line) == "FORMHP-SLOT-CLEAR"


def _wrong(how):
    """clear_slots as it is, and then the fault."""
    def clear(self, idx):
        c, rows = self.mamba_cache, _all(self)
        kept = [t.clone() for t in rows]
        MP.MambaPool.clear_slots(self, idx)
        if how == "a layer left out":
            c.temporal[LAYERS - 1] = kept[2][LAYERS - 1]
        elif how == "the layers taken for the slots":
            c.temporal.copy_(kept[2])
            c.temporal.index_fill_(0, idx.clamp_max(LAYERS - 1), 0)
        elif how == "the neighbour emptied too":
            c.temporal[:, idx + 1] = 0
        elif how == "a conv state forgotten":
            c.conv[1].copy_(kept[1])
        elif how == "one slot of two":
            c.conv[0][:, idx[1]] = kept[0][:, idx[1]]
        elif how == "almost zero":
            c.temporal[1, idx[0], 0, 0, 0] = 1e-38
        elif how == "a zero with a sign":
            c.conv[0][2, idx[1], 0, 0] = -0.0
        elif how == "the conv rows of the embedding table forgotten":
            rows[3].copy_(kept[3])
        elif how == "the token rows forgotten":
            rows[4].copy_(kept[4])
        elif how == "the neighbour's token row emptied too":
            rows[4][idx + 1] = EOS
    return clear


FAULTS = ["a layer left out", "the layers taken for the slots", "the neighbour emptied too", "a conv state forgotten", "one slot of two", "almost zero", "a zero with a sign",
          "the conv rows of the embedding table forgotten", "the token rows forgotten", "the neighbour's token row emptied too"]


@pytest.mark.parametrize("how", FAULTS)
def test_a_fault_of_the_fill_kernel_leaves_the_index_put(monkeypatch, caplog, how):
    wrong, right = _wrong(how), MP.MambaPool.clear_slots
    p = _pool(lambda self, idx: (wrong if MP.slot_zero_fill_on() else right)(self, idx))
    with caplog.at_level("INFO"):
        line = C.at_the_start(_holder(p))
    assert line.startswith("FORMHP-SLOT-CLEAR SELFTEST FAILED: the fill kernel does not empty a slot (SlotClearError: ") and _born(p)
    assert [r.levelname for r in caplog.records if r.getMessage() == line] == ["ERROR"] and REP.verdict(line) is False and REP.name_of(line) == "FORMHP-SLOT-CLEAR"
    monkeypatch.setenv(MP.SLOT_FILL_ENV, "1")
    assert not MP.slot_zero_fill_on()                                   # whatever the switch says in the running server
    for t in _all(p):
        t[:] = 5
    p.clear_slots(torch.tensor([2]))
    assert all(bool((t[:, 2] == 0).all()) for t in _all(p)[:4]) and bool((p.mamba_cache.temporal[:, 1] == 5).all())


@pytest.mark.parametrize("how", FAULTS)
def test_a_fault_of_the_index_put_ends_the_start(how):
    p = _pool(_wrong(how))
    with pytest.raises(C.SlotClearError, match="FORMHP-SLOT-CLEAR SELFTEST FAILED: the index-put does not empty a slot"):
        C.at_the_start(_holder(p))
    assert _born(p) and MP._SLOT_WAY == [None]


@pytest.mark.parametrize("fill", [True, False])
def test_a_look_that_could_not_be_made_is_no_verdict(caplog, fill):
    def clear(self, idx):
        if MP.slot_zero_fill_on() == fill:
            raise RuntimeError("out of memory")
        MP.MambaPool.clear_slots(self, idx)

    p = _pool(clear)
    line = C.at_the_start(_holder(p))
    assert f"SELFTEST FAILED: {'the fill kernel' if fill else 'the index-put'} could not be looked at (RuntimeError: out of memory)" in line and MP._SLOT_WAY == [False] and _born(p)


def test_the_slots_are_free_and_have_pages(monkeypatch):
    p = _pool()
    a = types.SimpleNamespace(free_slots=torch.tensor([8, 1, 6, 5, 7]), _zone_pend_n=lambda: 2)
    assert C.free_slots(types.SimpleNamespace(mamba_pool=p, mamba_allocator=a)) == ((5, 6, 7), "")
    assert C.free_slots(_holder(p, free=(3, 4))) == (None, "fewer than three free slots (2)")
    assert C.at_the_start(_holder(p, free=(3, 4))) == "FORMHP-SLOT-CLEAR not looked at: fewer than three free slots (2)"
    assert "names no free slots" in C.free_slots(types.SimpleNamespace(mamba_pool=p, mamba_allocator=None))[1]
    monkeypatch.setattr(SC, "_STATE", {"hot": 5, "slots": 40})          # the pool whose snapshots lie in host RAM: the ids its own self-test uses
    assert C.free_slots(_holder(p)) == ((5, 38, 39), "")
    monkeypatch.setattr(SC, "selftest_ids", lambda st: (0, 0, 0, "no two of them"))
    assert C.free_slots(_holder(p)) == (None, "no two of them")


def test_a_card_without_recurrent_states_says_nothing(caplog):
    assert C.at_the_start(types.SimpleNamespace()) is None and C.at_the_start(None) is None
    p = _pool()
    p.mamba_cache.temporal = torch.zeros(0, SLOTS, 2, 8, 16)
    assert C.at_the_start(_holder(p)) is None and not caplog.records


def test_the_start_looks_once_the_pool_has_its_pages(monkeypatch):
    """The runner's own lines behind the pools, run as they stand: the look comes after the pool's ids are drawable, not on a draft worker."""
    import ast
    import inspect

    from flliper.srt.model_executor import model_runner_kv_cache_mixin as MX

    tree = ast.parse(inspect.getsource(MX))
    block = [n for n in ast.walk(tree) if isinstance(n, ast.If) and "_slot_clear.at_the_start" in ast.unparse(n)][-1]
    assert ast.unparse(block.test) == "not self.is_draft_worker"
    calls = [ast.unparse(c.func) for s in block.body for c in ast.walk(s) if isinstance(c, ast.Call)]
    assert calls.index("_fb_gdn_limit") < calls.index("_fb_sc.engage") < calls.index("_slot_clear.at_the_start") < calls.index("_dsv.note_capture_context")
