"""(21.09.): the CT-WNA16 transposition as ONE copy instead of two.

`loaded_weight.t().contiguous()` was 43 % of the load time on all three ranks
(fnFL2v84/v85, 222720 expert shards, ~50 s per rank). `.t()` alone costs
nothing -- only strides; expensive was `.contiguous()`, which materializes a full reordered
copy, BEFORE the consumer copies the tensor a second time.
Every endpoint of this path is a `copy_` (or a
`param_data[expert_id] = ...`, which is the same thing), and `copy_` reorders
strided sources itself. So the reordering still happens exactly
once -- fused into the copy that falls anyway.

The question this test answers is not "is it faster" (that is
measured), but "do the same bytes arrive".
"""

import inspect

import pytest
import torch

from flliper.srt.layers.moe.fused_moe_triton import layer as L


# The four shard forms of the checkpoint (int32 packed), checkpoint layout
# [out, in/pack] against the param layout [E, in/pack, out].
SHAPES = [(2560, 80), (640, 320), (320, 20), (80, 80)]


@pytest.mark.parametrize("shape", SHAPES)
def test_fused_copy_lands_the_same_bytes(shape):
    """Die Kernfrage: `dst.copy_(src.t())` == `dst.copy_(src.t().contiguous())`."""
    torch.manual_seed(1234)
    src = torch.randint(-(2**31), 2**31 - 1, shape, dtype=torch.int32)
    alt = torch.empty(shape[1], shape[0], dtype=torch.int32)
    neu = torch.empty(shape[1], shape[0], dtype=torch.int32)
    alt.copy_(src.t().contiguous())  # the old form
    neu.copy_(src.t())  # the new one
    assert torch.equal(alt, neu)


@pytest.mark.parametrize("shape", SHAPES)
def test_narrow_on_the_strided_view_lands_the_same_bytes(shape):
    """The path leads through `narrow` (narrow_padded_param_and_loaded_weight),
    before copying -- narrow is stride-neutral, but that is exactly the
    assumption this test pins down instead of taking it on faith."""
    torch.manual_seed(99)
    src = torch.randint(-(2**31), 2**31 - 1, shape, dtype=torch.int32)
    t_alt = src.t().contiguous()
    t_neu = src.t()
    n = t_alt.shape[0] // 2
    for dim in (0, 1):
        k = t_alt.shape[dim] // 2
        a = t_alt.narrow(dim, 0, k)
        b = t_neu.narrow(dim, 0, k)
        dst_a = torch.empty(a.shape, dtype=torch.int32)
        dst_b = torch.empty(b.shape, dtype=torch.int32)
        dst_a.copy_(a)
        dst_b.copy_(b)
        assert torch.equal(dst_a, dst_b), (shape, dim)
    assert n >= 0


@pytest.mark.parametrize("shape", SHAPES)
def test_setitem_assignment_is_a_copy_not_an_alias(shape):
    """`param_data[expert_id] = loaded_weight` is an endpoint of this path.
    If it were an alias, a strided tensor would lie as weight in the model -- but it
    is `__setitem__`, so a copy, and after that the target is
    contiguous."""
    torch.manual_seed(7)
    src = torch.randint(-(2**31), 2**31 - 1, shape, dtype=torch.int32)
    param = torch.zeros(2, shape[1], shape[0], dtype=torch.int32)
    param[1] = src.t()
    assert param[1].is_contiguous()
    assert torch.equal(param[1], src.t().contiguous())
    # and the memory really is that of the parameter, not that of the source
    assert param[1].data_ptr() != src.data_ptr()


def test_the_consumer_no_longer_materialises():
    """The row itself -- so that a regression stands out."""
    src = inspect.getsource(L.FusedMoE._weight_loader_impl)
    assert "loaded_weight.t() if _needs_ct_transpose else loaded_weight" in src
    assert "loaded_weight.t().contiguous()" not in src


def test_the_one_holding_path_materialises_itself():
    """The fp8-shared path holds the tensor fixed (`_pending_fp8_shared_*`),
    instead of passing it through a `copy_` -- so it materializes it itself."""
    src = inspect.getsource(L.FusedMoE._maybe_load_fp8_shared_expert_as_fp4)
    assert "if not loaded_weight.is_contiguous():" in src
    assert "loaded_weight = loaded_weight.contiguous()" in src
    # and specifically BEFORE storing into the dicts
    i_guard = src.index("is_contiguous()")
    i_store = src.index("_pending_fp8_shared_weights[key]")
    assert i_guard < i_store


def test_no_consumer_on_the_path_needs_contiguity():
    """The reason why the omission is safe: along the whole path of the
    loading helper there is no `view`/`reshape`/`data_ptr`/`from_blob` that
    presupposes contiguity. If that changes in the future, this test will fail."""
    for fn in (
        L.FusedMoE._load_model_weight_or_group_weight_scale,
        L.FusedMoE._load_per_channel_weight_scale,
        L.FusedMoE._load_w13,
        L.FusedMoE._load_w2,
        L.FusedMoE._load_single_value,
        L.FusedMoE._load_g_idx,
    ):
        src = inspect.getsource(fn)
        for bad in ("loaded_weight.view(", "loaded_weight.reshape(", "loaded_weight.data_ptr("):
            assert bad not in src, (fn.__name__, bad)
