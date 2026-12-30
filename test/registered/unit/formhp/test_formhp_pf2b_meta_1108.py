"""formhp-pf2b-runner-1108 S1i: the stage metadata builder (formhp_pf2b_meta) on the CPU.

* the spec of a micro-batch from its argument block (request slots, prefix / extend / start, positions, token slots);
* the static buffers keep their ADDRESSES across blocks (what a captured graph replays from) and carry every block's values; the scratch spec
  puts every row on the scratch slot;
* the ForwardBatch carries capture_prepare's EXTEND field set on views of those buffers;
* request / token slots on a runner's pools: the pool's own alloc, a fresh GDN state, the req_to_token row, release;
* pp_view runs a layer range through the model's PP stage path and restores the module.
"""

from __future__ import annotations

import types

import pytest
import torch

from flliper.srt import formhp_pf2b_meta as M
from flliper.srt import formhp_pf2b_passes as PS
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _blocks():
    ep = PS.EpisodePasses(8, 4)
    p0 = ep.pass_blocks([PS.PassReq("A", 12, 0), PS.PassReq("B", 4, 0, True)], last=False)
    p1 = ep.pass_blocks([PS.PassReq("A", 8, 12, True)], last=True)
    return p0.blocks + p1.blocks


def test_spec_static_buffers_and_forward_batch():
    base = {0: 1000, 1: 2000}
    blks = _blocks()
    meta = M.StageMeta(8, 4, scratch_slot=9, scratch_loc=7000)
    addr = (meta.positions.data_ptr(), meta.out_cache_loc.data_ptr(), meta.seq_lens.data_ptr())
    seen = []
    for b in blks:
        sp = M.batch_spec(b, lambda o: 10 + o, lambda o, p, n: range(base[o] + p, base[o] + p + n))
        meta.fill(sp, torch.arange(b.rows))
        fb = M.forward_batch(meta, mrope=True, factory=lambda **kw: types.SimpleNamespace(**kw))
        assert (meta.positions.data_ptr(), meta.out_cache_loc.data_ptr(), meta.seq_lens.data_ptr()) == addr
        assert fb.positions.data_ptr() == addr[0] and fb.extend_num_tokens == b.rows and fb.mrope_positions.shape == (3, b.rows)
        assert list(fb.seq_lens_cpu) == [p + e for p, e in zip(sp.prefix, sp.extend)]
        assert fb.out_cache_loc.tolist() == [base[s.req] + s.pos0 + i for s in b.segs for i in range(s.length)]
        seen.append((sp.req_slots, sp.prefix, sp.extend))
    assert seen[0] == ((10,), (0,), (8,)) and seen[1] == ((10, 11), (8,0), (4, 4)) and seen[2] == ((10,), (12,), (8,))
    sc = meta.scratch()
    assert sc.req_slots == (9,) and sc.locs[0] == 7000 and sc.rows == 8
    with pytest.raises(ValueError, match="exceeds"):
        M.StageMeta(4, 1).fill(M.batch_spec(blks[1], lambda o: o, lambda o, p, n: range(n)))


class FakePool:
    def __init__(self):
        self.req_to_token = torch.zeros(4, 64, dtype=torch.int32)
        self.req_index_to_mamba_index_mapping = torch.zeros(4, dtype=torch.int64)
        self.mamba_pool = types.SimpleNamespace(cleared=[], clear_slots=lambda phys: self.mamba_pool.cleared.append(int(phys[0])))
        self.free_rows = [0, 1, 2, 3]
        self.freed = []

    def alloc(self, reqs):
        rows = [self.free_rows.pop(0) for _ in reqs]
        for r, q in zip(rows, reqs):
            q.req_pool_idx = r
            self.req_index_to_mamba_index_mapping[r] = 50 + r
        return rows

    def get_mamba_indices(self, idx):
        return self.req_index_to_mamba_index_mapping[idx]

    def translate_mamba_indices(self, idx):
        return idx

    def free(self, req):
        self.freed.append(req.req_pool_idx)


class FakeAlloc:
    page_size = 4

    def __init__(self):
        self.next, self.freed = 100, []

    def alloc(self, n):
        t = torch.arange(self.next, self.next + n)
        self.next += n
        return t

    def free(self, t):
        self.freed.append(int(t.numel()))


def test_runner_slots_use_the_pools():
    r = types.SimpleNamespace(req_to_token_pool=FakePool(), token_to_kv_pool_allocator=FakeAlloc())
    sl = M.RunnerSlots(r, max_ctx=10)
    assert sl.req_slot(0) == 0 and sl.loc_of(0, 2, 3) == [102, 103, 104]
    assert sl.loc_of(1, 0, 2) == [112, 113]                       # 10 positions rounded up to the page (12)
    assert r.req_to_token_pool.req_to_token[1, :10].tolist() == list(range(112, 122))
    assert r.req_to_token_pool.mamba_pool.cleared == [50, 51]     # a fresh GDN state per request
    with pytest.raises(ValueError, match="beyond"):
        sl.loc_of(0, 8, 4)
    sl.release()
    assert sorted(r.req_to_token_pool.freed) == [0, 1] and r.token_to_kv_pool_allocator.freed == [12, 12]


class LM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList([torch.nn.Identity() for _ in range(6)])
        self.start_layer, self.end_layer = 0, 6
        self.pp_group = types.SimpleNamespace(is_first_rank=True, is_last_rank=True, world_size=1, rank_in_group=0)


def test_pp_view_and_find():
    outer = torch.nn.Module()
    outer.model = LM()
    lm = M.find_layer_model(outer)
    real = lm.pp_group
    with M.pp_view(lm, 2, 4, first=False, last=True):
        assert (lm.start_layer, lm.end_layer) == (2, 4) and not lm.pp_group.is_first_rank and lm.pp_group.is_last_rank
    assert (lm.start_layer, lm.end_layer) == (0, 6) and lm.pp_group is real
    with pytest.raises(ValueError, match="outside"):
        with M.pp_view(lm, 4, 9, first=False, last=True):
            pass
    with pytest.raises(RuntimeError, match="decoder-loop"):
        M.find_layer_model(torch.nn.Linear(2, 2))


class LMReadOnly(torch.nn.Module):
    """The shape of the REAL model (Qwen3_5ForCausalLM / Qwen4ExpVLModel): the range is two read-only properties over private fields."""

    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList([torch.nn.Identity() for _ in range(6)])
        self._start_layer, self._end_layer = 0, 6
        self.pp_group = types.SimpleNamespace(is_first_rank=True, is_last_rank=True, world_size=1, rank_in_group=0)

    @property
    def start_layer(self):
        return self._start_layer

    @property
    def end_layer(self):
        return self._end_layer


def test_pp_view_on_a_model_with_read_only_range_properties():
    """(24) device Z1B48: "property 'start_layer' of 'Qwen4ExpVLModel' object has no setter" at the first stage pass. The range is written to the
    fields behind the properties and restored -- also when the body raises; a property that reads something else is named, not run."""
    lm = LMReadOnly()
    real = lm.pp_group
    with M.pp_view(lm, 2, 4, first=False, last=False) as v:
        assert v is lm and (lm.start_layer, lm.end_layer) == (2, 4) and not lm.pp_group.is_first_rank and not lm.pp_group.is_last_rank
        assert lm.pp_group._pf2b_real is real
    assert (lm.start_layer, lm.end_layer) == (0, 6) and lm.pp_group is real
    with pytest.raises(KeyError):
        with M.pp_view(lm, 1, 3, first=True, last=False):
            raise KeyError("body")
    assert (lm.start_layer, lm.end_layer) == (0, 6) and lm.pp_group is real

    class Elsewhere(LMReadOnly):
        @property
        def start_layer(self):
            return 0

    e = Elsewhere()
    with pytest.raises(RuntimeError, match="did not take"):
        with M.pp_view(e, 2, 4, first=False, last=False):
            pass
    assert (e._start_layer, e._end_layer) == (0, 6) and e.pp_group is not None

    class NoField(torch.nn.Module):
        layers = [0, 1, 2]
        pp_group = None
        start_layer = property(lambda self: 0)
        end_layer = property(lambda self: 3)

    with pytest.raises(RuntimeError, match="read-only property without the field"):
        with M.pp_view(NoField(), 0, 2, first=True, last=False):
            pass


def test_the_real_model_classes_have_the_fields_pp_view_writes():
    """The classes the device runs: their range IS a read-only property (were it a plain attribute again, the old write would do) and __init__ sets
    the fields behind it."""
    import inspect

    from flliper.srt.models import qwen3_5, qwen4_exp

    for cls in (qwen4_exp.Qwen4ExpVLModel, qwen4_exp.Qwen4ExpModel):
        for pub in ("start_layer", "end_layer"):
            d = inspect.getattr_static(cls, pub)
            assert isinstance(d, property) and d.fset is None, (cls.__name__, pub)
    src = inspect.getsource(qwen3_5.Qwen3_5ForCausalLM.__init__)
    assert "self._start_layer" in src and "self._end_layer" in src


def test_pp_view_sets_the_ple_flag_of_the_range():
    """(25) device Z1B49: the worker's model spans all layers with a placeholder at the PLE layer, so its build-time ``_stage_has_ple`` is true and the
    forward of ANY stage range built the PLE batch from a pool without a PLE port. In the view the flag is the range's and comes back afterwards."""
    lm = LMReadOnly()
    lm.has_ple, lm._stage_has_ple = True, True
    lm.layers[1].ple = object()                       # the worker's placeholder: not None
    with M.pp_view(lm, 2, 6, first=False, last=False):
        assert lm._stage_has_ple is False
    assert lm._stage_has_ple is True
    with M.pp_view(lm, 0, 2, first=True, last=False):
        assert lm._stage_has_ple is True
    with pytest.raises(KeyError):
        with M.pp_view(lm, 3, 5, first=False, last=False):
            assert lm._stage_has_ple is False
            raise KeyError("body")
    assert lm._stage_has_ple is True and (lm.start_layer, lm.end_layer) == (0, 6)
    plain = LM()                                       # a model without the flag is not given one
    with M.pp_view(plain, 1, 3, first=False, last=True):
        assert not hasattr(plain, "_stage_has_ple")
