# SPDX-License-Identifier: Apache-2.0
"""formhp-einecode stage LA9: the V100 rank comes through ``load_model`` -- the card profile decides what the TIER module is built from.

Pinned (CPU, everything the card itself would do is injected):
(1) the FusedMoE seam: a tier module under profile sm70 gets ``OneCatTierMoEMethod`` (no Marlin, no expert fields), under sm86 / sm120 / no profile the stock method (``None`` from
    ``tier_moe_method_for``, ``get_quant_method`` runs as before); the seam stands BEFORE ``get_quant_method`` in ``fused_moe_triton/layer.py``
(2) the loader veto ``routed_expert_needed``: the experts of the rank's OWN tier are not read through the model loader on a 1cat card, are on a Marlin card; another tier's never
(3) ``finish_tier_modules`` after ``load_model``: the 1cat library is built ONCE with the assignment in arena-row order, the host's ladders, spare 0, and the soll line
    ``FORMHP-TIER-MODULE ... profile=sm70 kernel_lib=1cat method=OneCatTierMoEMethod ... model_loader_expert_bytes=0``; a Marlin card gets the line with its stock method and builds nothing;
    slots that are not 0..n-1 (R6) and expert tensors in a 1cat tier module are named refusals
(4) ``OneCatTierExperts``: host slots -> expert ids through the library's positional table (-1 stays foreign), fp32 / bf16 results as ``MarlinTierExperts``
(5) plan R1: the swap codec is answered by ONE gather every rank calls (5-rank world: the gather count is equal on every rank whether the V100 ranks throw or not; a throwing rank
    never leaves the others in the mailbox collective)
Mutants: the loader veto always True; the seam after ``get_quant_method``; a codec vote only on the ranks that built.
"""
from __future__ import annotations

import logging
import os
import sys
import threading
import types

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from flliper.srt import formhp_card_profile as cp  # noqa: E402
from flliper.srt import formhp_construct as fc  # noqa: E402
from flliper.srt.formhp_placement import PlacementTables, TIER_PEER1, TIER_HOST  # noqa: E402
from flliper.srt.layers.moe import formhp_onecat_tier as ot  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
SRT = os.path.join(ROOT, "python", "flliper", "srt")


@pytest.fixture(autouse=True)
def _clean():
    fc.set_process_profile(None)
    fc.set_process_boot(None)
    fc._ONECAT.clear()
    yield
    fc.set_process_profile(None)
    fc.set_process_boot(None)
    fc._ONECAT.clear()


def _tables(L=3, E=8, own=(1, 3, 4)):
    """tier 1 (peer1) holds experts ``own`` on every layer with slots 0..n-1; the rest sits on the host tier."""
    tier_of = np.full((L, E), TIER_HOST, dtype=np.uint8)
    slot_of = np.full((L, E), -1, dtype=np.int16)
    cpu_row = np.full((L, E), -1, dtype=np.int32)
    for layer in range(L):
        for k, e in enumerate(own):
            tier_of[layer, e] = TIER_PEER1
            slot_of[layer, e] = k
        host = [e for e in range(E) if e not in own]
        for k, e in enumerate(host):
            slot_of[layer, e] = k
    return PlacementTables(tier_of, slot_of, cpu_row, {TIER_HOST: E - len(own), TIER_PEER1: len(own)}, "test")


def _boot(**kw):
    # formhp-z2b2-1116: finish_tier_modules computes the card's peer headroom from the plan first (plan.slots, the card budgets, no overridden counts)
    return types.SimpleNamespace(tables=_tables(**kw), plan=types.SimpleNamespace(slots=(5, 3, 3, 3)),
                                 inputs=types.SimpleNamespace(model_dir="/ckpt", budgets_mib=(32000, 20000, 20000, 16000), capacity_override=None))


def _set_boot(role="peer1", **kw):
    fc.set_process_boot(_boot(**kw), role)


@pytest.fixture
def form_b(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP", "1")


# ---------------------------------------------------------------------------------------------------------------- (1) the seam
def test_the_profile_picks_the_tier_method_stock_cards_get_none():
    m = cp.SM70.tier_moe_method(None, "model.layers.3.mlp.experts")
    assert isinstance(m, ot.OneCatTierMoEMethod) and m.profile is cp.SM70
    assert cp.SM86.tier_moe_method(None, "p") is None and cp.SM120.tier_moe_method(None, "p") is None
    assert cp.SM70.experts_via_model_loader() is False and cp.SM86.experts_via_model_loader() and cp.SM120.experts_via_model_loader()
    assert cp.SM86.build_tier_experts("/c", {}, None) is None, "a Marlin card builds no library here: its experts are the module's own tensors"


def test_tier_moe_method_for_follows_the_process_profile():
    fc.set_process_profile(cp.SM70)
    assert isinstance(fc.tier_moe_method_for(None, "p"), ot.OneCatTierMoEMethod)
    fc.set_process_profile(cp.SM86)
    assert fc.tier_moe_method_for(None, "p") is None


def test_the_method_creates_no_expert_fields_repacks_nothing_and_refuses_a_model_forward():
    layer = torch.nn.Module()
    m = ot.OneCatTierMoEMethod(cp.SM70)
    m.create_weights(layer, 134, 2560, 640, torch.bfloat16)
    assert not list(layer.parameters()) and layer._formhp_onecat_shape == (134, 2560, 640)
    assert m.process_weights_after_loading(layer) is None and m.create_moe_runner(layer, None) is None
    with pytest.raises(ot.OneCatTierError, match="no model forward"):
        m.apply(layer, None)


def test_the_seam_stands_before_get_quant_method_and_only_for_the_tier_module():
    src = open(os.path.join(SRT, "layers", "moe", "fused_moe_triton", "layer.py")).read()
    a = src.index("self.quant_method = tier_moe_method_for(self, prefix)")
    b = src.index("self.quant_method = quant_config.get_quant_method(self, prefix)", a)
    assert src.rindex("if self._formhp_tier_module:", 0, a) > src.rindex("else:", 0, src.rindex("if self._formhp_tier_module:", 0, a)) - 1 and a < b
    assert "if self.quant_method is None and quant_config is not None:" in src[a:b + 200], "the stock lookup runs only when the profile gave no method"


# ---------------------------------------------------------------------------------------------------------------- (2) the loader veto
NAME = "model.language_model.layers.1.mlp.experts.{e}.up_proj.weight"


def test_the_loader_does_not_read_a_1cat_cards_own_experts_but_a_marlin_cards(form_b):
    _set_boot()
    fc.set_process_profile(cp.SM70)
    assert fc.routed_expert_needed(NAME.format(e=3), 8) is False, "own tier (expert 3): the library reads it, not the model loader"
    assert fc.routed_expert_needed(NAME.format(e=0), 8) is False, "another tier: never read here"
    fc.set_process_profile(cp.SM86)
    assert fc.routed_expert_needed(NAME.format(e=3), 8) is True, "a Marlin card: unchanged"
    assert fc.routed_expert_needed(NAME.format(e=0), 8) is False
    fc.set_process_profile(None)
    fc._PROFILE_SET = True   # 'no profile' (a desk): the stock behaviour
    assert fc.routed_expert_needed(NAME.format(e=3), 8) is True


def test_mutant_a_veto_that_ignores_the_profile_would_read_the_experts_on_the_v100(form_b):
    _set_boot()
    fc.set_process_profile(cp.SM70)
    src = open(fc.__file__).read()
    assert "return prof is None or prof.experts_via_model_loader()" in src
    assert fc.routed_expert_needed(NAME.format(e=3), 8) is False


# ---------------------------------------------------------------------------------------------------------------- (3) finish_tier_modules
class _Mod(torch.nn.Module):
    def __init__(self, method_name, n=3, with_loader_tensor=False):
        super().__init__()
        self._formhp_tier_module = True
        self.num_local_experts = n
        self.quant_method = type(method_name, (), {})()
        if with_loader_tensor:
            self.register_parameter("w13_weight", torch.nn.Parameter(torch.zeros(n, 4, 4, dtype=torch.uint8), requires_grad=False))


def _runner(mods, rank=3):
    model = torch.nn.Module()
    for i, m in enumerate(mods):
        model.add_module(f"l{i}", m)
    return types.SimpleNamespace(model=model, tp_rank=rank, gpu_id=0, is_draft_worker=False)


class _FakeLib:
    def __init__(self, assignment):
        self.experts = {int(L): list(v) for L, v in assignment.items()}
        self.plan = {"total": 5000 << 20}
        self.dev = torch.device("cpu")


def _patch_runtime(monkeypatch):
    monkeypatch.setattr(fc, "exchange_kw_for", lambda sa: {"max_decode_rows": 48, "decode_buckets": (1, 2, 4, 8, 16, 32, 48), "sub_chunk_rows": 2048})
    import flliper.srt.runtime_context as rc

    monkeypatch.setattr(rc, "get_server_args", lambda: types.SimpleNamespace())


def test_finish_tier_modules_builds_the_1cat_library_once_with_the_soll_line(form_b, monkeypatch, caplog):
    _patch_runtime(monkeypatch)
    _set_boot(role="peer1")
    fc.set_process_profile(cp.SM70)
    calls = []

    def make(model_dir, assignment, device, **kw):
        calls.append((model_dir, assignment, device, kw))
        kw["log"]("[v100x] VRAM plan cuda:0 (Tesla V100): ... -> 4000 MiB to place out of 15000 MiB free (card 16144 MiB): margin 1234 MiB")
        return _FakeLib(assignment)

    mods = [_Mod("OneCatTierMoEMethod") for _ in range(3)]
    runner = _runner(mods)
    with caplog.at_level(logging.INFO):
        lib = fc.finish_tier_modules(runner, make=make)
    assert lib is not None and len(calls) == 1, "ONE make_experts per rank"
    md, assignment, device, kw = calls[0]
    assert md == "/ckpt" and assignment == {0: [1, 3, 4], 1: [1, 3, 4], 2: [1, 3, 4]}, "arena-row order of the rank's tier (slot 0 = expert 1, ...)"
    assert kw["spare"] == 0 and kw["decode_ladder"] == [1, 2, 4, 8, 16, 32, 48] and kw["prefill_ladder"][-1] == 2048 and kw.get("prefill_graph", True) is True
    assert all(m._formhp_onecat_lib is lib for m in mods) and fc._ONECAT["lib"] is lib and runner._formhp_onecat_lib is lib
    line = next(r.getMessage() for r in caplog.records if r.getMessage().startswith("FORMHP-TIER-MODULE"))
    for token in ("rank=3", "role=peer1", "profile=sm70", "kernel_lib=1cat", "method=OneCatTierMoEMethod", "layers=3", "experts=9", "spare=0", "model_loader_expert_bytes=0",
                  "plan_mib=5000", "margin_mib=1234"):
        assert token in line, (token, line)


def test_a_marlin_card_gets_the_line_with_its_stock_method_and_builds_nothing(form_b, monkeypatch, caplog):
    _patch_runtime(monkeypatch)
    _set_boot(role="peer1")
    fc.set_process_profile(cp.SM86)
    runner = _runner([_Mod("ModelOptNvFp4FusedMoEMethod", with_loader_tensor=True) for _ in range(2)], rank=1)
    with caplog.at_level(logging.INFO):
        out = fc.finish_tier_modules(runner, make=lambda *a, **k: pytest.fail("a Marlin card builds no 1cat library"))
    assert out is None and not fc._ONECAT
    line = next(r.getMessage() for r in caplog.records if r.getMessage().startswith("FORMHP-TIER-MODULE"))
    assert "profile=sm86" in line and "kernel_lib=sglang" in line and "method=ModelOptNvFp4FusedMoEMethod" in line and "layers=2" in line
    assert "model_loader_expert_bytes=96" in line, "the loader's tensors on a Marlin card are counted (2 modules x 3*4*4 uint8 = 96 B)"


def test_finish_is_silent_without_form_b_a_draft_or_a_plan(monkeypatch):
    assert fc.finish_tier_modules(_runner([])) is None              # FLLIPER_FORMHP unset
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    assert fc.finish_tier_modules(_runner([])) is None              # no process boot
    _set_boot()
    r = _runner([])
    r.is_draft_worker = True
    assert fc.finish_tier_modules(r) is None


def test_slots_that_are_not_the_rows_are_a_named_refusal_R6(form_b, monkeypatch):
    _patch_runtime(monkeypatch)
    b = _boot()
    b.tables.slot_of[1, 3] = 7   # a hole: the host names slot 7 for the second expert
    fc.set_process_boot(b, "peer1")
    fc.set_process_profile(cp.SM70)
    with pytest.raises(fc.FormhpConstructError, match="layer 1 of tier .*not 0..2"):
        fc.finish_tier_modules(_runner([_Mod("OneCatTierMoEMethod")]), make=lambda *a, **k: pytest.fail("not reached"))


def test_expert_tensors_in_a_1cat_tier_module_are_a_named_refusal(form_b, monkeypatch):
    _patch_runtime(monkeypatch)
    _set_boot()
    fc.set_process_profile(cp.SM70)
    with pytest.raises(fc.FormhpConstructError, match="loader veto .* did not hold"):
        fc.finish_tier_modules(_runner([_Mod("OneCatTierMoEMethod", with_loader_tensor=True)]), make=lambda *a, **k: pytest.fail("not reached"))


def test_the_runner_calls_finish_when_its_own_weights_are_loaded_and_before_the_experts_are_asked_for():
    """In front of the barrier at the end of the load (test_formhp_tier_before_barrier_1229), or behind it where that is switched off."""
    src = open(os.path.join(SRT, "model_executor", "model_runner.py")).read()
    end = src.index("        if self._tier_before_barrier():\n            self._finish_form_b_tier()\n        self._wait_for_every_rank()\n")
    assert src.index("    def load_model(self):") < src.index("Load weight end. ") < end
    assert src.index("            self.load_model()\n") < src.index("        if not self._tier_before_barrier():\n            self._finish_form_b_tier()\n") < src.index("self._attach_layer_fingerprint()")


# ---------------------------------------------------------------------------------------------------------------- (4) the adapter
class _AdLib:
    """decode_into / _prefill of a fake library: out[t] = sum_j w[t, j] * (id + 1) * h[t] for id >= 0 (a function of the ID, so a wrong slot -> id translation shows)."""

    def __init__(self):
        self.experts = {0: [5, 9, 3], 2: [7]}
        self.dev = torch.device("cpu")
        self.calls = []

    def work_for(self, T):
        return ("wk", T)

    def _core(self, h, ids, w):
        f = torch.where(ids >= 0, (ids + 1).to(torch.float32), torch.zeros(()))
        return ((w * f).sum(dim=1, keepdim=True) * h.to(torch.float32))

    def decode_into(self, wk, layer, h, ids, w):
        self.calls.append(("decode", layer, int(h.shape[0])))
        return self._core(h, ids, w)

    def _prefill(self, layer, h, ids, w):
        self.calls.append(("prefill", layer, int(h.shape[0])))
        return self._core(h, ids, w)


def test_the_adapter_translates_host_slots_to_expert_ids_and_keeps_foreign_foreign():
    lib = _AdLib()
    ad = ot.OneCatTierExperts(lib, decode_max_tokens=4)
    h = torch.ones(2, 3, dtype=torch.bfloat16)
    slots = torch.tensor([[0, 2], [1, -1]], dtype=torch.int32)    # layer 0: rows 0,1,2 = experts 5, 9, 3
    w = torch.tensor([[0.5, 0.25], [1.0, 7.0]], dtype=torch.float32)
    want0 = 0.5 * (5 + 1) + 0.25 * (3 + 1)
    want1 = 1.0 * (9 + 1) + 0.0
    out = ad(0, h, slots, w)
    assert out.dtype == torch.float32 and out.shape == (2, 3)
    assert torch.allclose(out[0], torch.full((3,), want0)) and torch.allclose(out[1], torch.full((3,), want1)), "slot -1 contributes exactly 0 whatever its weight"
    assert ad.ids_of(0, slots).tolist() == [[5, 3], [9, -1]]
    b = ad.call_bf16(0, h, slots, w)
    assert b.dtype == torch.bfloat16 and b.is_contiguous() and torch.allclose(b.float(), out, atol=0.1)
    assert ad.call_bf16_masked(0, h, slots, w).dtype == torch.bfloat16
    assert lib.calls and all(c[0] == "decode" for c in lib.calls), "T <= decode_max_tokens takes the decode kernels"
    big = ad(2, torch.ones(9, 3, dtype=torch.bfloat16), torch.zeros(9, 1, dtype=torch.int32), torch.ones(9, 1))
    assert lib.calls[-1] == ("prefill", 2, 9) and torch.allclose(big, torch.full((9, 3), 8.0)), "more rows than the decode rungs: the prefill pass, expert 7 -> id + 1 = 8"
    with pytest.raises(ot.OneCatTierError, match="never the host"):
        ad.call_add(0, h, slots, w, None)


def test_the_adapter_returns_a_copy_the_next_call_does_not_overwrite():
    lib = _AdLib()
    ad = ot.OneCatTierExperts(lib, decode_max_tokens=8)
    h = torch.ones(1, 2, dtype=torch.bfloat16)
    first = ad(0, h, torch.tensor([[0]], dtype=torch.int32), torch.tensor([[1.0]]))
    ad(0, h, torch.tensor([[1]], dtype=torch.int32), torch.tensor([[1.0]]))
    assert torch.allclose(first, torch.full((1, 2), 6.0))


# ---------------------------------------------------------------------------------------------------------------- (5) R1: the gather count
class _Group:
    """One rank of an N-thread world: ``all_gather_object`` through a barrier, counted per rank (``bounded_gather_object`` takes this path for a group without a cpu_group)."""

    def __init__(self, shared, rank, world):
        self._s, self.rank_in_group, self.world_size, self.cpu_group = shared, rank, world, None
        self.gathers = 0

    def all_gather_object(self, obj):
        self.gathers += 1
        self._s["slots"][self.rank_in_group] = obj
        self._s["bar"].wait()
        out = list(self._s["slots"])
        self._s["bar"].wait()
        return out


def _world(world, builders):
    shared = {"bar": threading.Barrier(world, timeout=30.0), "slots": [None] * world}
    groups = [_Group(shared, r, world) for r in range(world)]
    results = [None] * world

    def run(r):
        results[r] = fc._swap_codec_uniform(groups[r], builders[r])

    ts = [threading.Thread(target=run, args=(r,)) for r in range(world)]
    [t.start() for t in ts]
    [t.join(60) for t in ts]
    assert not any(t.is_alive() for t in ts)
    return groups, results


def test_R1_the_codec_vote_is_one_gather_on_every_rank_whether_or_not_the_v100_ranks_throw():
    def boom():
        raise RuntimeError("MarlinExpertBlock.from_layer: no Marlin tensors on a 1cat tier module")

    ok = [lambda: "codec"] * 5
    groups, res = _world(5, ok)
    assert [g.gathers for g in groups] == [1] * 5 and all(r == ("codec", "") for r in res)
    mixed = [ok[0], ok[1], ok[2], boom, boom]            # ranks 3 and 4 are the V100
    groups, res = _world(5, mixed)
    assert [g.gathers for g in groups] == [1] * 5, "the gather count is the same on every rank: nobody skips a collective"
    assert all(r[0] is None for r in res) and len({r[1] for r in res}) == 1, "the verdict is the same on every rank"
    assert "rank 3: RuntimeError" in res[0][1] and "rank 4: RuntimeError" in res[0][1] and "no Marlin tensors" in res[0][1]


def test_R1_the_construction_raises_on_the_vote_before_open_swap_mailbox():
    src = open(fc.__file__).read()
    a = src.index("codec, _why_codec = _swap_codec_uniform(")
    b = src.index("sc.open_swap_mailbox(", a)
    c = src.index("raise FormhpConstructError(_why_codec)", a)
    assert a < c < b, "the uniform refusal comes BEFORE the mailbox collective on every rank"


def test_mutant_a_vote_only_on_the_ranks_that_built_would_leave_the_others_waiting():
    # the mutant of _swap_codec_uniform: the throwing rank returns without gathering -> the other four wait in the barrier (here: the barrier times out)
    def mutant(group, build):
        try:
            codec = build()
        except Exception as exc:  # noqa: BLE001
            return None, str(exc)                 # NO gather
        group.all_gather_object("")
        return codec, ""

    shared = {"bar": threading.Barrier(2, timeout=1.0), "slots": [None] * 2}
    groups = [_Group(shared, r, 2) for r in range(2)]
    errs = []

    def run(r):
        try:
            mutant(groups[r], (lambda: 1) if r == 0 else (lambda: (_ for _ in ()).throw(RuntimeError("x"))))
        except threading.BrokenBarrierError:
            errs.append(r)

    ts = [threading.Thread(target=run, args=(r,)) for r in range(2)]
    [t.start() for t in ts]
    [t.join(10) for t in ts]
    assert errs == [0], "the rank that built waits alone: exactly what the uniform vote prevents"


def test_the_real_library_accepts_exactly_the_arguments_build_onecat_experts_passes():
    import inspect

    try:
        from flliper.srt.layers.moe import formhp_v100_experts as X
    except Exception as exc:  # noqa: BLE001 -- no triton / 1Cat module on this box: the injection tests above carry the logic
        pytest.skip(f"formhp_v100_experts not importable here: {type(exc).__name__}: {exc}")
    params = set(inspect.signature(X.V100Experts.__init__).parameters)
    assert {"spare", "decode_ladder", "prefill_graph", "prefill_ladder", "log", "selection"} <= params
    assert "assignment" in inspect.signature(X.make_experts).parameters and X.DECODE_MAX_TOKENS == 16
    seen = {}
    ot.build_onecat_experts("/c", {0: [1]}, "dev", spare=0, decode_ladder=[8, 1], prefill_ladder=[64, 128], prefill_graph=False, log=print, make=lambda *a, **k: seen.update(a=a, k=k))
    assert seen["a"] == ("/c", {0: [1]}, "dev") and seen["k"]["decode_ladder"] == [1, 8] and seen["k"]["prefill_graph"] is False and seen["k"]["prefill_ladder"] == (64, 128)
    assert set(seen["k"]) <= (params | {"prefill_graph"})


def test_v100cut_1118_the_default_cut_is_the_librarys_decode_ladder_top_not_16():
    """formhp-v100cut-1118: every decode rung the peer graph captures (1..work_max.T) takes the decode kernels; only rows above the ladder go through _prefill.
    P2B42: the old default 16 sent rungs 17..64 through _prefill (rank 3 compute 4.7 ms at 16 rows, 22.1 at 24, 29.2 at 64)."""
    lib = _AdLib()
    lib.work_max = types.SimpleNamespace(T=64)
    ad = ot.OneCatTierExperts(lib)
    assert ad.decode_max_tokens == 64
    for T in (17, 24, 64):
        ad(0, torch.ones(T, 3, dtype=torch.bfloat16), torch.zeros(T, 1, dtype=torch.int32), torch.ones(T, 1))
        assert lib.calls[-1][0] == "decode", (T, lib.calls[-1])
    ad(0, torch.ones(65, 3, dtype=torch.bfloat16), torch.zeros(65, 1, dtype=torch.int32), torch.ones(65, 1))
    assert lib.calls[-1][0] == "prefill", "above the ladder: the prefill pass"
    bare = _AdLib()                                  # a library without a ladder keeps the old 16
    assert ot.OneCatTierExperts(bare).decode_max_tokens == 16
