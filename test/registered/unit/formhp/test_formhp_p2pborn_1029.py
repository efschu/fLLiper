# SPDX-License-Identifier: Apache-2.0
"""formhp-p2pborn-1029 -- the 3080's expert arena is BORN in its exportable allocations: no move, no per-layer peak. CPU only.

formb175 (e984d7aba, boot_weg2_..._1029_004112): "FORMHP-SWAP p2p=off on rank 1 (direct: arena adoption: layer 2: its
allocation of 553 MiB does not fit the free 661 MiB less the near-OOM line 400 MiB)", rank 2 the same (548 of 651) -- the
move copy-then-repoint needs a whole layer beside the old one, and every host <-> 3080 move stayed in the RAM mailbox.

Now a Form B 3080 peer creates the four big Marlin fields (w13 / w2 / s13 / s2) as views of ONE exportable allocation per
MoE layer at ``create_weights``; the loader fills them in place, the tier module's Marlin repack (``reuse_storage``) writes
back over the same bytes, the open copies only the two [E, 1] global scales into reserved rows. Pinned:

  * REPRO (full 3080, free - 400 below one layer): the old move refuses ("does not fit"), the born arena opens -- the only
    allocation at the open is the small self-test one (booked); the near-OOM line stays hard for it;
  * born + loader + in-place repack: every field bit-identical to the stock path, the big fields still at their offsets,
    the global scales land in their reserved rows (bit-identical), the layout carries the real per-expert sizes;
  * MUTANT GUARD (danger: the arena silently re-allocated by the loader / repack -> the 5090 writes bytes nobody reads):
    a big field that left its allocation is refused by name;
  * the MoE method's hook: only a Form B tier module on a 3080 PEER with the direct path on (not the host, not host-staged,
    not with FLLIPER_FORMHP_SWAP_P2P_DIRECT[_BORN]=0) gets views; create_weights builds all four fields from them;
  * the plan books the per-layer rounding + the self-test allocation, nothing transient.
"""

from __future__ import annotations

import inspect
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_construct as fc  # noqa: E402
from flliper.srt import formhp_plan as fp  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_direct as sd  # noqa: E402
from flliper.srt.layers.quantization import marlin_utils_fp4 as M  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

E_, H_, I_ = 3, 128, 64  # experts, hidden, moe intermediate (the wp11d / H68b shapes)
BIG = ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")


def _fake_repack(b_q_weight, perm, size_k, size_n, num_bits):
    assert num_bits == 4 and b_q_weight.shape == (size_k // 8, size_n)
    return (b_q_weight.reshape(size_k // 16, size_n * 2) * 3 + 1).contiguous()


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_SWAP_P2P_DIRECT", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_SWAP_P2P_DIRECT_BORN", raising=False)
    monkeypatch.setattr(M, "gptq_marlin_repack", _fake_repack, raising=False)
    monkeypatch.setattr(M, "marlin_make_workspace", lambda device, max_blocks_per_sm=1: torch.zeros(8, dtype=torch.int))


SPECS = [("w13", (E_, 2 * I_, H_ // 2), torch.uint8), ("w2", (E_, H_, I_ // 2), torch.uint8),
         ("s13", (E_, 2 * I_, H_ // 16), torch.float8_e4m3fn), ("s2", (E_, H_, I_ // 16), torch.float8_e4m3fn)]


def _alloc(store):
    def alloc(size):
        buf = torch.zeros(int(size), dtype=torch.uint8)
        store.append(buf)
        return ("h", len(store) - 1, int(size)), buf

    return alloc


def _fill(seed, layer):
    """What the checkpoint loader does: write the shards INTO the parameters (in place)."""
    g = torch.Generator().manual_seed(seed)
    layer.w13_weight.data.copy_(torch.randint(0, 256, (E_, 2 * I_, H_ // 2), generator=g, dtype=torch.uint8))
    layer.w2_weight.data.copy_(torch.randint(0, 256, (E_, H_, I_ // 2), generator=g, dtype=torch.uint8))
    layer.w13_weight_scale.data.copy_((torch.rand(E_, 2 * I_, H_ // 16, generator=g) * 4 + 0.25).to(torch.float8_e4m3fn))
    layer.w2_weight_scale.data.copy_((torch.rand(E_, H_, I_ // 16, generator=g) * 4 + 0.25).to(torch.float8_e4m3fn))
    layer.w13_weight_scale_2 = torch.nn.Parameter(torch.rand(E_, generator=g) * 1e-3 + 1e-5, requires_grad=False)
    layer.w2_weight_scale_2 = torch.nn.Parameter(torch.rand(E_, generator=g) * 1e-3 + 1e-5, requires_grad=False)


def _shell():
    layer = torch.nn.Module()
    layer.quant_config = types.SimpleNamespace(group_size=16)
    layer.moe_runner_config = types.SimpleNamespace(is_gated=True)
    layer.intermediate_size_per_partition = I_
    layer.params_dtype = torch.bfloat16
    return layer


def _born_layer(store, seed=0):
    """A tier-module MoE layer as create_weights builds it on a peer with the born arena, then loaded."""
    layer = _shell()
    views = sd.born_tensors(layer, SPECS, alloc=_alloc(store))
    assert views is not None
    for (f, _shape, _dt), name in zip(SPECS, BIG):
        setattr(layer, name, torch.nn.Parameter(views[f], requires_grad=False))
    _fill(seed, layer)
    return layer


def _stock_layer(seed=0):
    layer = _shell()
    for (_f, shape, dt), name in zip(SPECS, BIG):
        setattr(layer, name, torch.nn.Parameter(torch.empty(shape, dtype=dt), requires_grad=False))
    _fill(seed, layer)
    return layer


def _repack(layer, reuse=True):
    M.prepare_moe_nvfp4_layer_for_marlin_inplace(layer, device=torch.device("cpu"), reuse_storage=reuse)


def _bytes(t):
    return t.detach().contiguous().reshape(-1).view(torch.uint8)


# ------------------------------------------------------------------------------------------------------------------------------
# 1. the repro: a full 3080
# ------------------------------------------------------------------------------------------------------------------------------
def test_repro_formb175_a_full_3080_moves_nothing_and_opens_the_direct_arena():
    """RED on the old code (e984d7aba): the move needs a whole layer beside the old one; with free - 400 below that it refused
    'layer N: its allocation ... does not fit the free ... less the near-OOM line' and the boot stayed on the mailbox."""
    store_b = []
    born = {l: _born_layer(store_b, seed=l) for l in range(3)}
    for m in born.values():
        _repack(m)
    stock = {l: _stock_layer(seed=l) for l in range(3)}
    for m in stock.values():
        _repack(m, reuse=False)
    layer_bytes = max(sd.layer_layout(m, l, world=3)[0].size for l, m in stock.items())
    selftest_bytes = sd._align(sd._align(sd.SELFTEST_EXPERTS * sd._align(
        max(sd.layer_layout(m, l, world=3)[0].expert_bytes for l, m in stock.items()))) + 3 * sd.CHECK_SLOT)
    margin = 400 << 20
    free = lambda: margin + max(selftest_bytes, layer_bytes - 1)  # noqa: E731 -- pays the self-test, not a layer
    assert layer_bytes > selftest_bytes
    old = sd.adopt_layers(stock, _alloc([]), world=3, free_bytes=free, margin=margin, allow_move=True)  # the e984d7aba move
    assert old.order == [] and "does not fit the free" in old.why
    n0 = len(store_b)
    new = sd.adopt_layers(born, _alloc(store_b), world=3, free_bytes=free, margin=margin)
    assert new.why == "" and new.order == [0, 1, 2] and new.born == 3 and new.moved_bytes == 0
    assert len(store_b) == n0 + 1 and new.selftest is not None  # the only allocation at the open: the self-test rows


def test_the_near_oom_line_stays_hard_for_the_selftest_allocation():
    store = []
    born = {0: _born_layer(store)}
    _repack(born[0])
    ad = sd.adopt_layers(born, _alloc(store), world=3, free_bytes=lambda: (400 << 20) + 4096, margin=400 << 20)
    assert ad.selftest is None and "self-test allocation" in ad.why and "near-OOM line 400" in ad.why


# ------------------------------------------------------------------------------------------------------------------------------
# 2. born + loader + in-place repack
# ------------------------------------------------------------------------------------------------------------------------------
def test_born_arena_survives_the_in_place_repack_bit_identical_to_the_stock_path():
    store = []
    layer = _born_layer(store, seed=7)
    arena = layer._formhp_direct_arena
    base = arena.buf.data_ptr()
    ref = _stock_layer(seed=7)
    _repack(ref, reuse=False)
    _repack(layer)
    for name in BIG + ("w13_weight_scale_2", "w2_weight_scale_2"):
        assert torch.equal(_bytes(getattr(layer, name)), _bytes(getattr(ref, name))), name
    lay, why = sd.adopt_born(layer, 4, arena)
    assert why == "" and lay.layer == 4
    for (f, _s, _d), name in zip(SPECS, BIG):
        off, per, n = lay.fields[f]
        assert getattr(layer, name).data_ptr() == base + off, name  # still the born views
        assert per * n == getattr(layer, name).numel() * getattr(layer, name).element_size()
    for f, name in sd.GS_FIELDS:
        off, per, n = lay.fields[f]
        p = getattr(layer, name)
        assert p.data_ptr() == base + off and n == E_ and per == p.element_size() * (p.numel() // E_)
        assert torch.equal(_bytes(p), _bytes(getattr(ref, name))), name  # moved into its row bit-identical
    assert lay.check_off + 3 * sd.CHECK_SLOT <= lay.size


def test_mutant_guard_a_field_that_left_its_born_allocation_is_refused():
    store = []
    layer = _born_layer(store)
    _repack(layer)
    layer.w2_weight.data = layer.w2_weight.data.clone()  # e.g. a loader seam that re-allocates
    lay, why = sd.adopt_born(layer, 2, layer._formhp_direct_arena)
    assert lay is None and "w2_weight is no longer the view" in why
    ad = sd.adopt_layers({2: layer}, _alloc(store), world=3)
    assert ad.order == [] and "w2_weight is no longer the view" in ad.why


def test_born_tensors_refused_falls_back_to_the_stock_path():
    layer = _shell()

    def bad(size):
        raise RuntimeError("cuMemCreate OOM")

    assert sd.born_tensors(layer, SPECS, alloc=bad) is None and not hasattr(layer, "_formhp_direct_arena")


# ------------------------------------------------------------------------------------------------------------------------------
# 3. the MoE method's hook
# ------------------------------------------------------------------------------------------------------------------------------
def test_born_for_create_only_on_a_peer_tier_module_with_the_switch_on(monkeypatch):
    calls = []
    monkeypatch.setattr(sd, "born_tensors", lambda layer, specs, **k: calls.append(layer) or {"ok": True})
    monkeypatch.setattr(sd.torch.cuda, "is_available", lambda: True)
    role = {"r": "peer1"}
    monkeypatch.setattr(fc, "role_of_current_process", lambda: role["r"])
    tier = types.SimpleNamespace(_formhp_tier_module=True)
    assert sd.born_for_create(tier, SPECS) == {"ok": True}
    assert sd.born_for_create(types.SimpleNamespace(_formhp_tier_module=False), SPECS) is None
    assert sd.born_for_create(tier, SPECS, host_staged=True) is None
    role["r"] = "host"
    assert sd.born_for_create(tier, SPECS) is None
    role["r"] = None
    assert sd.born_for_create(tier, SPECS) is None
    role["r"] = "peer2"
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_P2P_DIRECT_BORN", "0")
    assert sd.born_for_create(tier, SPECS) is None
    monkeypatch.delenv("FLLIPER_FORMHP_SWAP_P2P_DIRECT_BORN")
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_P2P_DIRECT", "0")
    assert sd.born_for_create(tier, SPECS) is None
    assert len(calls) == 1


def test_create_weights_really_builds_the_four_big_fields_in_the_born_allocation(monkeypatch):
    """The real ModelOptNvFp4FusedMoEMethod.create_weights on a tier-module layer: the four big parameters are views of the
    born allocation (the hook's specs = the stock shapes / dtypes), the global scales stay ordinary tensors."""
    from flliper.srt.layers.quantization import modelopt_quant as MQ

    store = []
    monkeypatch.setattr(sd, "born_for_create",
                        lambda layer, specs, host_staged=False: sd.born_tensors(layer, specs, alloc=_alloc(store)))
    meth = object.__new__(MQ.ModelOptNvFp4FusedMoEMethod)
    meth.quant_config = types.SimpleNamespace(is_checkpoint_nvfp4_serialized=True, is_nvfp4_online=False, group_size=16,
                                              is_checkpoint_fp8_serialized=False)
    meth.enable_flashinfer_trtllm_moe = False
    meth.use_marlin_fallback = True
    monkeypatch.setattr(MQ.ModelOptNvFp4FusedMoEMethod, "_nvfp4_host_staging_device", lambda self, layer: None)
    layer = torch.nn.Module()
    layer.num_local_experts = layer.num_experts = E_
    layer.moe_runner_config = types.SimpleNamespace(is_gated=True)
    layer._formhp_tier_module = True
    meth.create_weights(layer, E_, H_, I_, torch.bfloat16, weight_loader=lambda *a, **k: None)
    arena = layer._formhp_direct_arena
    base = arena.buf.data_ptr()
    for (f, shape, dt), name in zip(SPECS, BIG):
        p = getattr(layer, name)
        assert tuple(p.shape) == shape and p.dtype == dt, name
        assert p.data_ptr() == base + arena.layout.fields[f][0], name
    assert not (base <= layer.w13_weight_scale_2.data_ptr() < base + arena.buf.numel())
    layer2 = torch.nn.Module()
    layer2.num_local_experts = layer2.num_experts = E_
    layer2.moe_runner_config = types.SimpleNamespace(is_gated=True)
    layer2._formhp_tier_module = False  # not a tier module: the stock path, the hook is never asked
    meth.create_weights(layer2, E_, H_, I_, torch.bfloat16, weight_loader=lambda *a, **k: None)
    assert not hasattr(layer2, "_formhp_direct_arena") and len(store) == 1


def test_create_weights_builds_the_four_big_fields_from_the_born_views():
    from flliper.srt.layers.quantization import modelopt_quant as MQ

    src = inspect.getsource(MQ.ModelOptNvFp4FusedMoEMethod.create_weights)
    assert "born_for_create(" in src and 'host_staged=_moe_dev == "cpu"' in src
    for f in ("w13", "w2", "s13", "s2"):
        assert f'data=_born["{f}"] if _born is not None else torch.empty(' in src, f
    assert src.index("born_for_create(") < src.index('data=_born["w13"]')


# ------------------------------------------------------------------------------------------------------------------------------
# 4. the plan
# ------------------------------------------------------------------------------------------------------------------------------
def test_the_plan_books_rounding_and_the_selftest_allocation_nothing_transient():
    g = 2 << 20
    want = 48 * g + sd._align(sd.SELFTEST_EXPERTS * sd._align(fp.EXPERT_LAYER_BYTES) + 3 * sd.CHECK_SLOT, g)
    assert sd.direct_peer_post_bytes(48, fp.EXPERT_LAYER_BYTES) == want
    assert fp.swap_peer_post_bytes() == want and want < fp.swap_bar1_peer_bytes(fp.swap_bar1_booked_slots())


# ------------------------------------------------------------------------------------------------------------------------------
# 5. an abort costs net 0 MiB (second formb175 finding: boot_..._1029_004905, OOM deaths on both 3080s after a partial move)
# ------------------------------------------------------------------------------------------------------------------------------
class _Ledger:
    """A fake card: every allocation and free counted in bytes."""

    def __init__(self):
        self.live = 0
        self.n_alloc = 0

    def alloc(self, size):
        self.live += int(size)
        self.n_alloc += 1
        return ("h", self.n_alloc, int(size)), torch.zeros(int(size), dtype=torch.uint8)

    def free(self, h):
        self.live -= int(h[2])


def test_repro_formb175_regression_a_non_born_layer_aborts_before_any_allocation():
    """RED on e984d7aba: the production path moved layers 0-2 into new allocations, then refused layer 3 -- the moved layers'
    old bytes stayed in the tag pool (doubled), the boot died of OOM. Now one non-born layer aborts with NOTHING allocated and
    nothing re-pointed."""
    store = []
    mods = {0: _born_layer(store, 0), 1: _born_layer(store, 1), 2: _stock_layer(2), 3: _born_layer(store, 3)}
    for m in mods.values():
        _repack(m, reuse=hasattr(m, "_formhp_direct_arena"))
    gs_ptr = {l: m.w13_weight_scale_2.data_ptr() for l, m in mods.items()}
    led = _Ledger()
    ad = sd.adopt_layers(mods, led.alloc, world=3, free=led.free)
    assert led.n_alloc == 0 and led.live == 0 and ad.order == [] and ad.selftest is None
    assert "layer 2: not born" in ad.why
    assert all(m.w13_weight_scale_2.data_ptr() == gs_ptr[l] for l, m in mods.items())  # nothing re-pointed


def test_a_broken_born_layer_late_in_the_list_also_aborts_before_any_change():
    store = []
    mods = {l: _born_layer(store, l) for l in range(3)}
    for m in mods.values():
        _repack(m)
    mods[2].s13 = None
    mods[2].w13_weight_scale.data = mods[2].w13_weight_scale.data.clone()
    gs_ptr = {l: m.w2_weight_scale_2.data_ptr() for l, m in mods.items()}
    led = _Ledger()
    ad = sd.adopt_layers(mods, led.alloc, world=3, free=led.free)
    assert led.n_alloc == 0 and "layer 2: w13_weight_scale is no longer the view" in ad.why
    assert all(m.w2_weight_scale_2.data_ptr() == gs_ptr[l] for l, m in mods.items())


def test_every_later_failure_hands_the_selftest_allocation_back():
    store = []
    mods = {l: _born_layer(store, l) for l in range(2)}
    for m in mods.values():
        _repack(m)
    led = _Ledger()
    ad = sd.adopt_layers(mods, led.alloc, world=3, free=led.free)
    assert ad.why == "" and ad.selftest is not None and led.n_alloc == 1 and led.live > 0
    sd.release_selftest(ad, led.free)  # what open_swap_direct does on region / geometry / self-test failure
    assert led.live == 0 and ad.selftest is None
    sd.release_selftest(ad, led.free)  # idempotent
    assert led.live == 0


def test_open_swap_direct_releases_the_selftest_on_every_failure_path():
    src = inspect.getsource(sd.open_swap_direct)
    # after adoption every way out is abandon(): the vote, the region open, the geometry check and the self-test (adoptundo);
    # abandon hands the self-test allocation back (born: the only allocation of the open)
    assert src.count("return abandon(") >= 4
    a0 = src.index("def abandon(")
    a = src[a0:src.index("return None, reason", a0)]
    assert "release_selftest(adopted, free)" in a


def test_undo_never_moves_a_born_layer_back():
    """formhp-adoptundo-1029 copies moved layers back into torch storage on an abandoned open; a BORN layer's allocation is its
    weights (nothing paid twice) -- moving it back would need a whole layer of torch memory, the formb175 peak again."""
    store = []
    born = _born_layer(store, 1)
    _repack(born)
    led = _Ledger()
    ad = sd.adopt_layers({1: born}, led.alloc, world=3, free=led.free)
    ptr = born.w13_weight.data_ptr()
    freed = []
    back = sd.undo_adopted({1: born}, ad, lambda h: freed.append(h))
    assert back == 0 and freed == [] and born.w13_weight.data_ptr() == ptr


def test_the_opt_in_move_stops_when_the_old_bytes_do_not_return_to_the_driver():
    """allow_move (not production): the measured free VRAM must get the old bytes back after each layer (a tag pool keeps
    them: formb175) -- else the move stops by name instead of doubling the arena."""
    stock = {l: _stock_layer(l) for l in range(3)}
    for m in stock.values():
        _repack(m, reuse=False)
    card = {"free": 4 << 30}
    led = _Ledger()

    def alloc(size):
        card["free"] -= int(size)  # the new allocation comes off the card; the freed old one never comes back
        return led.alloc(size)

    ad = sd.adopt_layers(stock, alloc, world=3, free_bytes=lambda: card["free"], margin=400 << 20, allow_move=True,
                         granule=0)
    assert ad.order == [0] and "did not return to the driver" in ad.why
    card2 = {"free": 4 << 30}
    stock2 = {l: _stock_layer(l) for l in range(3)}
    for m in stock2.values():
        _repack(m, reuse=False)

    def alloc_ok(size):  # the old bytes DO come back (released to the driver): the move goes on
        return led.alloc(size)

    ad2 = sd.adopt_layers(stock2, alloc_ok, world=3, free_bytes=lambda: card2["free"], margin=400 << 20, allow_move=True,
                          granule=0)
    assert ad2.why == "" and ad2.order == [0, 1, 2]
