"""formhp-ckptrehome-1101: a tensor process_weights_after_loading KEEPS on a checkpoint-pool storage (the HC mixers' in-place INT8
codes, formb230d/e/f int4 KEPT pool=ckpt) is copied out once per storage, aliases re-pointed, values unchanged. CPU only (allow_cpu)."""

import torch

from flliper.srt.layers.quantization.compressed_tensors.schemes import compressed_tensors_wNa16 as W


class _M(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight_packed = torch.nn.Parameter(torch.arange(64, dtype=torch.int32).view(8, 8), requires_grad=False)
        self.weight_scale = torch.nn.Parameter(torch.ones(8, 2, dtype=torch.bfloat16), requires_grad=False)
        self.weight_shape = torch.nn.Parameter(torch.tensor([8, 32]), requires_grad=False)


def test_rehome_moves_kept_storage_and_keeps_aliases():
    m = _M()
    wp = m.weight_packed
    m.hc_codes = wp.data.view(torch.int8).view(8, 32)            # the in-place row-major view, same storage
    m.hc_scales = m.weight_scale.data                             # a scale kept as is
    m._ckpt_born_ptrs = {int(wp.untyped_storage().data_ptr()), int(m.weight_scale.untyped_storage().data_ptr())}
    old_wp, old_ws = int(wp.untyped_storage().data_ptr()), int(m.weight_scale.untyped_storage().data_ptr())
    ref = m.hc_codes.clone()
    shape_ptr = int(m.weight_shape.untyped_storage().data_ptr())
    moved = W.rehome_ckpt_left(m, allow_cpu=True)
    assert moved == 64 * 4 + 16 * 2
    assert m.weight_packed is wp                                   # the Parameter object stays
    assert int(m.weight_packed.untyped_storage().data_ptr()) != old_wp
    assert int(m.weight_scale.untyped_storage().data_ptr()) != old_ws
    assert m.hc_codes.untyped_storage().data_ptr() == m.weight_packed.untyped_storage().data_ptr()   # alias stays an alias
    assert m.hc_scales.untyped_storage().data_ptr() == m.weight_scale.untyped_storage().data_ptr()
    assert torch.equal(m.hc_codes, ref) and tuple(m.hc_codes.shape) == (8, 32)
    assert int(m.weight_shape.untyped_storage().data_ptr()) == shape_ptr                         # not ckpt-born: untouched
    assert not hasattr(m, "_ckpt_born_ptrs")


def test_rehome_without_marks_is_a_noop():
    m = _M()
    p = int(m.weight_packed.untyped_storage().data_ptr())
    assert W.rehome_ckpt_left(m, allow_cpu=True) == 0
    assert int(m.weight_packed.untyped_storage().data_ptr()) == p


def test_rehome_replaced_tensor_moves_nothing():
    m = _M()
    m._ckpt_born_ptrs = {int(m.weight_packed.untyped_storage().data_ptr())}
    m.weight_packed.data = torch.zeros(4, 4, dtype=torch.int32)    # the repack replaced it: nothing kept
    assert W.rehome_ckpt_left(m, allow_cpu=True) == 0


def test_orphaned_ckpt_parameter_is_released_whoever_holds_it():
    # formb230g int4 KEPT-BY-OTHER: Humming registered NEW Parameter objects; a name-keyed dict outside the module kept the old ones
    m = _M()
    W._note_ckpt_born(m, m.weight_packed, m.weight_scale, allow_cpu=True)
    holder = {"model.layers.0.x.weight_packed": m.weight_packed}
    old = m.weight_packed
    m.register_parameter("weight_packed", torch.nn.Parameter(torch.zeros(4, 4, dtype=torch.int32), requires_grad=False))
    got = W.rehome_ckpt_left(m, allow_cpu=True)
    assert got == 64 * 4 + 16 * 2                         # the orphan released, the still registered scale moved
    assert holder["model.layers.0.x.weight_packed"] is old and old.numel() == 0
    assert m.weight_packed.numel() == 16 and m.weight_scale.numel() == 16
