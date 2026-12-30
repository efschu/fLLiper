"""formhp-keptby-1101: the KEPT transient pool names the module tensors that hold its live blocks (formb230d/e int4 died at the KV sizing
with pool=ckpt live 2.5-2.8 GiB and no name). CPU only: tensors on the CPU stand in for the pool's blocks (allow_cpu)."""

import logging

import torch

from flliper.srt.managers import pdflip_memory_saver as pm


class _Lin(torch.nn.Module):
    def __init__(self, prefix, n, k):
        super().__init__()
        self.prefix = prefix
        self.weight_packed = torch.nn.Parameter(torch.zeros(n, k, dtype=torch.int32), requires_grad=False)
        self.extra = torch.zeros(4, dtype=torch.float32)        # a tensor attribute outside the block ranges below


def test_keptby_names_the_holders_of_live_blocks(caplog):
    a = _Lin("model.layers.3.linear_attn.out_proj", 64, 32)
    b = _Lin("model.layers.4.mlp.shared_expert.down_proj", 16, 16)
    st = a.weight_packed.untyped_storage()
    blocks = [(int(st.data_ptr()), int(st.nbytes()))]           # only a's weight is "live in the pool"
    with caplog.at_level(logging.WARNING):
        pm._name_kept_blocks(blocks, "after-load pool=ckpt", allow_cpu=True)
    line = [r.getMessage() for r in caplog.records if "KEPT-BY" in r.getMessage()]
    assert line and "weight_packed int32 (64, 32)" in line[0] and "linear_attn" in line[0]
    assert "(16, 16)" not in line[0]                            # b is outside the live blocks
    assert "live named" in line[0]
    del b


_CACHE = {}


def test_keptby_other_names_tensors_held_outside_modules(caplog):
    # formb230f int4: 2.2 of 2.8 GiB of the KEPT ckpt pool were held outside any module (a library cache, a list) -- named by tensor object
    t = torch.zeros(48, 48, dtype=torch.float16)
    _CACHE["humming_ws"] = t
    st = t.untyped_storage()
    with caplog.at_level(logging.WARNING):
        pm._name_kept_blocks([(int(st.data_ptr()), int(st.nbytes()))], "after-load pool=ckpt", allow_cpu=True)
    line = [r.getMessage() for r in caplog.records if "KEPT-BY-OTHER" in r.getMessage()]
    assert line and "float16 (48, 48)" in line[0] and "humming_ws" in line[0]
    _CACHE.clear()


def test_keptby_without_blocks_says_nothing(caplog):
    with caplog.at_level(logging.WARNING):
        pm._name_kept_blocks([], "x", allow_cpu=True)
    assert not [r for r in caplog.records if "KEPT-BY" in r.getMessage()]
