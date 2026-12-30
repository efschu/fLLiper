# SPDX-License-Identifier: Apache-2.0
"""formhp-bornmove-1110 -- a 3080 peer's arena allocations (born AND moved) are registered for the ROWS lend. CPU only.

7xc boot (boot_weg2_dkrnfnvfp4bbar1sw311100109_5d7fa924a5_1110_010944.D.log, lines 838-848), TP1 and TP2 in the same second:
  ``FORMHP-SWAP-P2P-DIRECT selftest ...; arena born=48 moved=0 (... 17594 MiB in 48 allocations)``
  ``FORMHP-PEER-ROWS tier=1: no born arena on this peer (...) -- ROWS records of this tier are refused``
The desk verdict (pf2b-pf2a-verdict-1110, point 4) read this as "NVFP4 is not born_in_place, its arena comes over the move path". It is not:
``NVFP4.born_in_place`` is True (the ExpertFormat default), the arenas ARE born (born=48). The registration looked in the wrong object:
``form_a_moe_blocks`` yields ``(layer_id, mlp)`` and ``born_tensors`` / ``adopt_layers`` / ``open_swap_direct`` work on ``mlp.experts``; ``register_born`` asked
``mlp`` itself for ``_formhp_direct_arena``. Pinned here:

  * REPRO: blocks as the construction passes them (``mlp`` with ``.experts``) -> every layer registered, ROWS LEND acked (red on the old lookup);
  * the geometry is keyed by the block's ORDINAL (tier map / ROWS cells / open_swap_direct), not by the model's layer id;
  * the global scales carry their REAL width (as ``adopt_born`` / the lanes have them), so a pool range never runs into the dense views PF2b writes
    at the end of a tail (the reserved 8 B width would);
  * the opt-in MOVE path (``adopt_layers(allow_move=True)``) records its allocation too and the peer registers it; ``undo_adopted`` takes it back;
  * MUTANTS: lookup on ``mlp`` (the old code) -> nothing registered; move path not registered -> the moved layers are refused;
  * the boot line names ``born=N moved=M`` and the layers without an arena; the host's first ``lendable_mib`` reading per card is logged.
"""

from __future__ import annotations

import logging
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_peer_rows as pr  # noqa: E402
from flliper.srt.layers.moe import formhp_control as fc  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_direct as sd  # noqa: E402
from flliper.srt.layers.quantization import marlin_utils_fp4 as M  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

E_, H_, I_ = 3, 128, 64
BIG = ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")
SPECS = [("w13", (E_, 2 * I_, H_ // 2), torch.uint8), ("w2", (E_, H_, I_ // 2), torch.uint8),
         ("s13", (E_, 2 * I_, H_ // 16), torch.float8_e4m3fn), ("s2", (E_, H_, I_ // 16), torch.float8_e4m3fn)]
T = 1
LIDS = (10, 11, 12)      # the model's layer ids: they differ from the ordinals 0, 1, 2 (dense layers in front)


def _fake_repack(b_q_weight, perm, size_k, size_n, num_bits):
    return (b_q_weight.reshape(size_k // 16, size_n * 2) * 3 + 1).contiguous()


class _FakeLib:
    def __init__(self):
        self.ranges, self.live_b = [], {}

    def fhpr_reset(self):
        if self.live_b:
            return 0
        self.ranges = []
        return 1

    def fhpr_add(self, b, n):
        self.ranges.append((b, n))
        return 1

    def fhpr_live(self):
        return sum(self.live_b.values())

    def fhpr_peak(self):
        return self.fhpr_live()

    def fhpr_fails(self):
        return 0

    def fhpr_total(self):
        return sum(n for _b, n in self.ranges)

    def fhpr_blocks(self):
        return len(self.live_b)


class _TierMap:
    def __init__(self, tier_of, slot_of):
        self._t = (np.asarray(tier_of), np.asarray(slot_of), None)

    def host_tables(self):
        return self._t


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for k in ("FLLIPER_FORMHP_SWAP_P2P_DIRECT", "FLLIPER_FORMHP_SWAP_P2P_DIRECT_BORN", "FLLIPER_FORMHP_PEER_ROWS"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(M, "gptq_marlin_repack", _fake_repack, raising=False)
    monkeypatch.setattr(M, "marlin_make_workspace", lambda device, max_blocks_per_sm=1: torch.zeros(8, dtype=torch.int))
    # no gcc on a test host: the allocator is a seam (its C code is pinned in test_formhp_vramhaus_s5b_1108)
    monkeypatch.setattr(pr, "build_allocator", lambda cache_dir=None: ("/fake/fhpr.so", "test"))
    monkeypatch.setattr(pr, "_load", lambda path: _FakeLib())
    pr.reset_for_tests()
    yield
    pr.reset_for_tests()


def _alloc(store):
    def alloc(size):
        buf = torch.zeros(int(size), dtype=torch.uint8)
        store.append(buf)
        return ("h", len(store) - 1, int(size)), buf

    return alloc


def _fill(seed, layer):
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


def _repack(layer, reuse=True):
    M.prepare_moe_nvfp4_layer_for_marlin_inplace(layer, device=torch.device("cpu"), reuse_storage=reuse)


def _born_layer(store, seed):
    layer = _shell()
    views = sd.born_tensors(layer, SPECS, alloc=_alloc(store))
    assert views is not None
    for (f, _shape, _dt), name in zip(SPECS, BIG):
        setattr(layer, name, torch.nn.Parameter(views[f], requires_grad=False))
    _fill(seed, layer)
    _repack(layer)
    return layer


def _stock_layer(seed):
    layer = _shell()
    for (_f, shape, dt), name in zip(SPECS, BIG):
        setattr(layer, name, torch.nn.Parameter(torch.empty(shape, dtype=dt), requires_grad=False))
    _fill(seed, layer)
    _repack(layer, reuse=False)
    return layer


def _blocks(layers):
    """What ``form_a_moe_blocks`` yields: ``(layer_id, mlp)`` -- the experts module hangs on ``mlp.experts``."""
    return [(lid, types.SimpleNamespace(experts=lay)) for lid, lay in zip(LIDS, layers)]


def _born_world():
    store = []
    layers = [_born_layer(store, s) for s in range(3)]
    adopted = sd.adopt_layers({i: m for i, m in enumerate(layers)}, _alloc(store), world=3)
    assert not adopted.why and adopted.born == 3          # the production adoption: born=3 moved=0 (the boot's born=48 moved=0)
    return layers, adopted


def _moved_world():
    store = []
    layers = [_stock_layer(s) for s in range(3)]
    mods = {i: m for i, m in enumerate(layers)}
    adopted = sd.adopt_layers(mods, _alloc(store), world=3, allow_move=True)
    assert not adopted.why and adopted.born == 0 and len(adopted.order) == 3
    return layers, adopted, mods, store


def _tmap(layers=3, kept=2):
    tier_of = np.full((layers, 8), 0)
    slot_of = np.full((layers, 8), -1)
    for l in range(layers):
        for e in range(kept):
            tier_of[l, e], slot_of[l, e] = T, e
    return _TierMap(tier_of, slot_of)


# ----------------------------------------------------------------------------------------------------------------------------------------
def test_repro_nvfp4_born_arena_on_experts_is_registered_and_a_lend_is_acked(caplog):
    """RED on the old lookup (7xc): ``arena born=48`` and ``no born arena`` side by side -- the registration asked ``mlp``, not ``mlp.experts``."""
    assert sd._fmt().born_in_place is True          # the verdict's premise ("NVFP4 is not born_in_place") does not hold
    layers, adopted = _born_world()
    with caplog.at_level(logging.INFO):
        assert pr.register_born(_blocks(layers), T) is None
    assert sorted(pr._ST["geo"]) == [0, 1, 2]
    for i, lay in enumerate(layers):
        base, geo_lay = pr._ST["geo"][i]
        assert base == int(lay._formhp_direct_arena.buf.data_ptr())
        assert geo_lay.fields == adopted.layouts[i].fields       # the lanes' geometry, global scales with their real width
    line = [r.getMessage() for r in caplog.records if "ON:" in r.getMessage()][0]
    assert "born=3 moved=0" in line and "3 of 3 MoE layers" in line
    res = pr.apply(pr.rows_cells(T, {0: 2, 1: 2, 2: 2}), fc.ROWS_LEND | 4, _tmap(), T)
    assert res.nack is None and set(pr._ST["lent"]) == {0, 1, 2}


def test_geometry_is_keyed_by_ordinal_not_by_layer_id():
    layers, _ = _born_world()
    pr.register_born(_blocks(layers), T)
    assert 10 not in pr._ST["geo"] and 0 in pr._ST["geo"]      # the tier map / the ROWS cells / open_swap_direct count blocks, not model layers


def test_global_scale_range_uses_the_real_width_never_into_the_dense_views():
    """The 5090 addresses a dense view with the lanes' (real) global-scale width (``lanes.ptr``); a pool range cut with the reserved 8 B would reach into it."""
    layers, adopted = _born_world()
    pr.register_born(_blocks(layers), T)
    real = adopted.layouts[0].fields["gs13"]
    assert real[1] < sd.GS_RESERVE                             # bf16 [E, 1] -> 2 B, not 8
    kept, dense = 1, 1
    base, lay = pr._ST["geo"][0]
    ranges = pr.tail_ranges(pr._ST["geo"], {0: (kept, dense)})
    top_of_pool = base + real[0] + (real[2] - dense) * real[1]  # the first byte of the dense rows in the lanes' geometry
    gs = (base + real[0] + kept * real[1], (real[2] - dense - kept) * real[1])
    assert gs in ranges and gs[0] + gs[1] <= top_of_pool       # the pool ends where the dense rows begin
    reserved_end = base + real[0] + (real[2] - dense) * sd.GS_RESERVE
    assert reserved_end > top_of_pool                          # (the reserved width would have reached into them)


def test_moved_arena_is_registered_too_and_undo_takes_it_back(caplog):
    layers, adopted, mods, store = _moved_world()
    with caplog.at_level(logging.INFO):
        assert pr.register_born(_blocks(layers), T) is None
    for i, lay in enumerate(layers):
        base, geo_lay = pr._ST["geo"][i]
        assert base == int(store[i].data_ptr()) and geo_lay.fields == adopted.layouts[i].fields
    line = [r.getMessage() for r in caplog.records if "ON:" in r.getMessage()][0]
    assert "born=0 moved=3" in line
    assert pr.apply(pr.rows_cells(T, {0: 2}), fc.ROWS_LEND | 4, _tmap(), T).nack is None
    # the adoption goes back (formhp-adoptundo): no pool range may point into a freed allocation
    freed = []
    sd.undo_adopted(mods, adopted, freed.append)
    assert len(freed) == 3 and all(getattr(m, "_formhp_moved_arena", None) is None for m in layers)
    pr.reset_for_tests()
    why = pr.register_born(_blocks(layers), T)
    assert why and "no born or moved arena" in why and pr._ST["lib"] is None


def test_mutant_old_lookup_on_mlp_registers_nothing(monkeypatch):
    """MUTANT = the old code: ``getattr(mlp, '_formhp_direct_arena')`` -> nothing registered, every ROWS of the tier refused (the 7xc boot)."""
    layers, _ = _born_world()

    def old_lookup(m):
        a = getattr(m, "_formhp_direct_arena", None)
        return None if a is None else (int(a.buf.data_ptr()), a.layout, "born")

    monkeypatch.setattr(pr, "_arena_of", old_lookup)
    why = pr.register_born(_blocks(layers), T)
    assert why and pr._ST["geo"] == {}
    assert pr.apply(pr.rows_cells(T, {0: 2}), fc.ROWS_LEND | 4, _tmap(), T).nack.startswith("no stage pool")


def test_mutant_move_path_not_registered_refuses_the_moved_layers(monkeypatch):
    layers, _a, _m, _s = _moved_world()
    real = pr._arena_of

    def born_only(m):
        got = real(m)
        return got if got is not None and got[2] == "born" else None

    monkeypatch.setattr(pr, "_arena_of", born_only)
    assert pr.register_born(_blocks(layers), T) is not None and pr._ST["geo"] == {}


def test_partial_arenas_register_the_rest_and_name_the_missing(caplog):
    layers, _ = _born_world()
    bl = _blocks(layers)
    bl[1] = (LIDS[1], types.SimpleNamespace(experts=types.SimpleNamespace()))     # layer 1 has no arena
    with caplog.at_level(logging.INFO):
        assert pr.register_born(bl, T) is None
    assert sorted(pr._ST["geo"]) == [0, 2]
    line = [r.getMessage() for r in caplog.records if "ON:" in r.getMessage()][0]
    assert "2 of 3 MoE layers" in line and "NO arena on layers [1]" in line
    assert "no born arena" in pr.apply(pr.rows_cells(T, {1: 2}), fc.ROWS_LEND | 4, _tmap(), T).nack


def test_switch_off_registers_nothing(monkeypatch):
    layers, _ = _born_world()
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_ROWS", "0")
    assert pr.register_born(_blocks(layers), T) == "FLLIPER_FORMHP_PEER_ROWS=0" and pr._ST["geo"] == {}


def test_host_lendable_mib_names_its_first_reading_per_card(monkeypatch, caplog):
    monkeypatch.setattr(pr, "peer_room_info", lambda: {1: {"ceiling_mib": 2966.0, "lend_ok": True}})
    with caplog.at_level(logging.INFO):
        assert pr.lendable_mib(1) == 2966.0
        assert pr.lendable_mib(1) == 2966.0          # the second reading of the same state is silent
        assert pr.lendable_mib(2) == 0.0             # a card without a row: named, value 0
    msgs = [r.getMessage() for r in caplog.records if "HOST card=" in r.getMessage()]
    assert len(msgs) == 2 and "card=1 lendable_mib=2966 lend_ok=True" in msgs[0] and "card=2 lendable_mib=0 lend_ok=False (no row" in msgs[1]


def test_construction_call_site_still_passes_the_blocks_untouched():
    import inspect

    from flliper.srt import formhp_construct as fcn

    src = inspect.getsource(fcn)
    assert "_fpr.register_born(blocks, TIER_OF_ROLE[role])" in src
