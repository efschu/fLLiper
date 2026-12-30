# SPDX-License-Identifier: Apache-2.0
"""formhp-roomoom-1110 (V215-A, CPU only): the mamba COW copy has a BOUNDED intermediate.

7xc4d d15fc67a6: ``model_runner._maybe_execute_deferred_mamba_cow_and_clear`` -> ``memory_pool.copy_from`` -> ``temporal[:, dst] = temporal[:, src]`` allocated a
[layers, n, ...] gather of 108 MiB (36 layers x 3 MiB x 1 slot) with 87.75 MiB free: the scheduler died. ``_cow_copy_chunked`` copies in layer groups (and slot groups) whose
gathered bytes stay under ``FLLIPER_FORMHP_COW_CHUNK_MIB`` (default 8)."""
import pytest
import torch

from flliper.srt.mem_cache import memory_pool as mp
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

L, SLOTS, SLOT_ELEMS = 36, 20, 256 * 1024     # float32 -> 1 MiB per (layer, slot): a scaled-down 7xc4d (3 MiB x 36)


def _t():
    g = torch.Generator().manual_seed(1110)
    return torch.randn((L, SLOTS, SLOT_ELEMS // 1024, 1024), generator=g)


def _count_gathers(monkeypatch):
    """The element count of every gather the chunked copy reads (the intermediate of ``t[l0:l1, s_i]``)."""
    seen = []
    orig = mp._cow_copy_chunked

    def spy(t, src, dst):
        real_getitem = torch.Tensor.__getitem__

        def gi(self, idx):
            r = real_getitem(self, idx)
            if self is t and isinstance(idx, tuple) and len(idx) == 2 and isinstance(idx[1], torch.Tensor):
                seen.append(r.numel() * r.element_size())
            return r
        monkeypatch.setattr(torch.Tensor, "__getitem__", gi)
        try:
            return orig(t, src, dst)
        finally:
            monkeypatch.setattr(torch.Tensor, "__getitem__", real_getitem)
    return seen, spy


@pytest.mark.parametrize("n", [1, 3, 8])
def test_the_result_is_the_old_assignment(monkeypatch, n):
    monkeypatch.setenv("FLLIPER_FORMHP_COW_CHUNK_MIB", "4")
    t, ref = _t(), _t()
    src, dst = torch.arange(1, 1 + n), torch.arange(1 + n, 1 + 2 * n)
    ref[:, dst] = ref[:, src]
    mp._cow_copy_chunked(t, src, dst)
    assert torch.equal(t, ref)


def test_the_intermediate_never_exceeds_the_budget_where_one_slot_fits(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_COW_CHUNK_MIB", "8")
    seen, spy = _count_gathers(monkeypatch)
    t = _t()
    spy(t, torch.tensor([1]), torch.tensor([5]))      # 36 layers x 1 MiB x 1 slot = 36 MiB in one gather before
    assert seen and max(seen) <= 8 << 20, seen
    assert len(seen) == 5                              # 8 layers per group -> ceil(36 / 8)


def test_many_slots_are_grouped_so_a_layer_of_all_of_them_stays_under_the_budget(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_COW_CHUNK_MIB", "4")
    seen, spy = _count_gathers(monkeypatch)
    t = _t()
    spy(t, torch.arange(1, 7), torch.arange(7, 13))   # one layer x 6 slots = 6 MiB > 4 MiB: slots go in groups of 4 and 2, layer by layer
    assert max(seen) <= 4 << 20, seen


def test_mutant_the_single_gather_is_over_the_budget(monkeypatch):
    """MUTANT: chunking off (budget 0 = the old form): the whole [36, 1, ...] gather = 36 MiB -- the bound assertion of the test above is red against it."""
    monkeypatch.setenv("FLLIPER_FORMHP_COW_CHUNK_MIB", "0")
    seen, spy = _count_gathers(monkeypatch)
    t = _t()
    spy(t, torch.tensor([1]), torch.tensor([5]))
    with pytest.raises(AssertionError):
        assert seen and max(seen) <= 8 << 20, seen


def test_copy_from_uses_the_chunked_copy_for_conv_and_temporal():
    import inspect

    src = inspect.getsource(mp.MambaPool.copy_from) if hasattr(mp, "MambaPool") else ""
    assert src.count("_cow_copy_chunked(") == 2 and "temporal[:, dst_indices] =" not in src
