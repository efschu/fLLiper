"""WP11d -- the Form B tier module repacks to Marlin IN PLACE (no second copy of the experts on the card).

First Form B boot on metal (image formb4, boot ...0056): both 3080 peers died with ``cu_mem_create`` OOM
(CUresult 2) right after the loader finished, at ``avail mem=19.16 GiB`` with 17.05 / 16.21 GiB of planned experts.
The plan is right for the steady state (peer: 20.00 budget = 2.95 fixed + 17.05 experts; free after load
19.16 - 17.05 = 2.11 GiB = runtime 1.75 - context 0.84 + dispatch 0.20 + corridor 1.0, to the digit). What it did not
book is the repack: the checkpoint-format tensors are born in per-chunk saver pools (FLLIPER_PDFLIP_WEIGHT_CHUNK_LAYERS=3,
16 pools) and every repack output is a NEW tensor born back in the same pool; the freed checkpoint-format block stays a
cached segment of a pool that only that chunk can reuse and is never handed back (pdflip_memory_saver.outside_tag_pool,
"a tag pool is cached per tag for the whole boot"). Per 3-layer band one layer's bytes stay stuck: 137 x 2.6367 MiB x
48/48... = 0.36 GiB, 16 bands = 5.8 GiB > the 2.11 GiB the card has left.

The Marlin layout of an NVFP4 expert is byte-for-byte as large as the native one, so the repack can write back over the
same expert (``reuse_storage``): zero new bytes. These tests pin that on CPU with the stand-in repack of the H68b tests.
"""

import types

import pytest

try:
    import torch

    from flliper.srt.layers.quantization import marlin_utils_fp4 as M
    from flliper.test.ci.ci_register import register_cpu_ci
except RuntimeError as _import_err:  # pragma: no cover
    pytest.skip(f"#249 import chain: {_import_err}", allow_module_level=True)

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

E_, H_, I_ = 3, 128, 64  # experts, hidden, moe intermediate (as the H68b tests)


def _fake_repack(b_q_weight, perm, size_k, size_n, num_bits):
    """Shape-true stand-in for gptq_marlin_repack: [K/8, N] -> [K/16, 2N] int32, content-dependent."""
    assert num_bits == 4 and b_q_weight.shape == (size_k // 8, size_n)
    return (b_q_weight.reshape(size_k // 16, size_n * 2) * 3 + 1).contiguous()


def _make_layer(seed=0):
    g = torch.Generator().manual_seed(seed)
    layer = torch.nn.Module()
    layer.quant_config = types.SimpleNamespace(group_size=16)
    layer.moe_runner_config = types.SimpleNamespace(is_gated=True)
    layer.intermediate_size_per_partition = I_
    layer.params_dtype = torch.bfloat16
    P = lambda t: torch.nn.Parameter(t, requires_grad=False)  # noqa: E731
    layer.w13_weight = P(torch.randint(0, 256, (E_, 2 * I_, H_ // 2), generator=g, dtype=torch.uint8))
    layer.w2_weight = P(torch.randint(0, 256, (E_, H_, I_ // 2), generator=g, dtype=torch.uint8))
    layer.w13_weight_scale = P((torch.rand(E_, 2 * I_, H_ // 16, generator=g) * 4 + 0.25).to(torch.float8_e4m3fn))
    layer.w2_weight_scale = P((torch.rand(E_, H_, I_ // 16, generator=g) * 4 + 0.25).to(torch.float8_e4m3fn))
    layer.w13_weight_scale_2 = P(torch.rand(E_, generator=g) * 1e-3 + 1e-5)
    layer.w2_weight_scale_2 = P(torch.rand(E_, generator=g) * 1e-3 + 1e-5)
    return layer


class H:  # the names the tests below use
    fake_repack = staticmethod(_fake_repack)
    make_layer = staticmethod(_make_layer)
    fake_workspace = staticmethod(lambda device, max_blocks_per_sm=1: torch.zeros(8, dtype=torch.int, device=device))


@pytest.fixture
def cpu_kernels(monkeypatch):
    monkeypatch.setattr(M, "gptq_marlin_repack", H.fake_repack, raising=False)
    monkeypatch.setattr(M, "marlin_make_workspace", H.fake_workspace)


BIG = ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")


def test_reuse_storage_gives_the_same_bytes_in_the_same_memory(cpu_kernels):
    ref, new = H.make_layer(), H.make_layer()
    M.prepare_moe_nvfp4_layer_for_marlin_inplace(ref, device=torch.device("cpu"))
    ptr = {n: getattr(new, n).data.data_ptr() for n in BIG}
    ids = {n: id(p) for n, p in new.named_parameters()}
    M.prepare_moe_nvfp4_layer_for_marlin_inplace(new, device=torch.device("cpu"), reuse_storage=True)
    for n in BIG:
        a, b = getattr(ref, n).data, getattr(new, n).data
        assert a.shape == b.shape and a.dtype == b.dtype and b.is_contiguous(), n
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8)), n
        assert b.data_ptr() == ptr[n], f"{n}: a new tensor was allocated"
    assert ids == {n: id(p) for n, p in new.named_parameters()}  # Parameter objects kept
    for n in ("w13_weight_scale_2", "w2_weight_scale_2"):
        assert torch.equal(getattr(ref, n).data, getattr(new, n).data)


def test_the_stock_path_still_allocates_new_tensors(cpu_kernels):
    layer = H.make_layer()
    ptr = {n: getattr(layer, n).data.data_ptr() for n in BIG}
    M.prepare_moe_nvfp4_layer_for_marlin_inplace(layer, device=torch.device("cpu"))
    assert all(getattr(layer, n).data.data_ptr() != ptr[n] for n in BIG)


def test_no_storage_is_allocated_for_the_big_tensors(cpu_kernels, monkeypatch):
    """The only ``torch.empty`` of the repack under reuse is the (E,1) global scales' copy and the permutation stub."""
    layer = H.make_layer()
    made = []
    real = torch.empty
    monkeypatch.setattr(torch, "empty", lambda *a, **k: made.append((a, k)) or real(*a, **k))
    monkeypatch.setattr(torch, "empty_like", lambda t, **k: made.append(("like", tuple(t.shape))) or real(t.shape, dtype=t.dtype))
    M.prepare_moe_nvfp4_layer_for_marlin_inplace(layer, device=torch.device("cpu"), reuse_storage=True)
    big = [m for m in made if m[0] and isinstance(m[0][0], tuple) and len(m[0][0]) == 3]
    assert big == [], big


def test_a_source_that_is_not_one_byte_per_element_or_not_contiguous_takes_the_stock_path(cpu_kernels):
    layer = H.make_layer()
    # non-contiguous (a transposed view with the same shape semantics is not what a Parameter holds; use a stride trick)
    w = layer.w13_weight.data
    padded = torch.zeros(E_, 2 * I_, H_ // 2 + 4, dtype=torch.uint8)
    padded[..., : H_ // 2] = w
    layer.w13_weight = torch.nn.Parameter(padded[..., : H_ // 2], requires_grad=False)
    assert not layer.w13_weight.data.is_contiguous()
    ref = H.make_layer()
    ref.w13_weight = torch.nn.Parameter(w.clone(), requires_grad=False)
    M.prepare_moe_nvfp4_layer_for_marlin_inplace(ref, device=torch.device("cpu"))
    M.prepare_moe_nvfp4_layer_for_marlin_inplace(layer, device=torch.device("cpu"), reuse_storage=True)
    assert torch.equal(ref.w13_weight.data, layer.w13_weight.data)


def test_the_quant_method_asks_for_reuse_only_on_a_form_b_tier_module(monkeypatch):
    from flliper.srt.layers.quantization import modelopt_quant as MQ

    seen = []
    monkeypatch.setattr(MQ, "prepare_moe_nvfp4_layer_for_marlin_inplace",
                        lambda lyr, outputs_survive, reuse_storage: seen.append((outputs_survive, reuse_storage)))
    from flliper.srt.layers.moe import expert_offload as eo

    monkeypatch.setattr(eo, "presplit_expert_offload_after_repack", lambda lyr: None)
    meth = object.__new__(MQ.ModelOptNvFp4FusedMoEMethod)
    for tier, staged, want in ((True, False, True), (False, False, False), (True, True, False), (False, True, False)):
        layer = torch.nn.Module()
        layer._formhp_tier_module = tier
        layer._moe_nvfp4_host_staged = staged
        meth._marlin_repack_and_presplit(layer)
        assert seen[-1] == (not staged, want), (tier, staged)


def test_load_ledger_names_expert_bytes_against_the_plan_and_never_raises():
    from flliper.srt import formhp_construct as fc

    boot = fc.solve_boot_plan(fc.BootInputs(budgets_mib=(32607, 20480, 20480)))
    slots = boot.slots_of("peer1")
    # a fake model with ONE layer holding exactly 1/48 of the tier's expert bytes
    per_layer = boot.inputs.geometry.expert_layer_bytes * slots
    exp = torch.nn.Module()
    exp.w = torch.nn.Parameter(torch.empty(per_layer, dtype=torch.uint8), requires_grad=False)
    blk = types.SimpleNamespace(mlp=types.SimpleNamespace(experts=exp))
    out = fc.log_load_ledger(types.SimpleNamespace(tp_rank=1, gpu_id=0), boot, "peer1",
                             types.SimpleNamespace(layers=[blk]))
    assert out is not None
    assert abs(out["expert_gib"] * 48 - out["plan_expert_gib"]) < 1e-6
    assert fc.log_load_ledger(None, boot, "peer1", None) is not None or True  # a broken input is a warning, not a raise
