"""WP11b -- ONE REAL RANK's construction path (``construct_rank``) run by three threads, plus the process seams.

``construct_rank`` is what ``construct_for_model_runner`` calls in a rank process; every collaborator is injected
(transport factory, the boot-agreement gather), so three threads of this test are three rank processes: each takes
its role's experts out of FAKE model MoE blocks (the layer objects ``MarlinExpertBlock.from_layer`` reads), builds
its runtime, and agrees with the others through a thread-barrier ``all_gather_object``. Then the host serves windows
and the peers run their flag loops.
"""

from __future__ import annotations

import os
import pathlib
import threading
import time
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt import formhp_construct as fc
from flliper.srt import formhp_worker_forward as fw
from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2
from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k
from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeV2
from flliper.srt.layers.moe.formhp_transport import InProcessFabric, make_exchange_transport
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=90, suite="base-a-test-cpu")

pytestmark = pytest.mark.skipif(not k.cpu_has_avx2(), reason="needs avx2/fma/f16c for the CPU tier engine")

import test_formhp_construct_nvfp4_wp11b as nv  # noqa: E402  (synthetic NVFP4 source + helpers)

L, E, K, H = nv.L, nv.E, nv.K, nv.H


def fake_moe_blocks(arenas: fc.MarlinArenas):
    """The layer objects ``MarlinExpertBlock.from_layer`` reads (``mlp.experts.<param>.data``)."""
    out = []
    for ordinal in range(L):
        b = arenas.blocks[ordinal]
        d = lambda t: SimpleNamespace(data=t)
        experts = SimpleNamespace(
            w13_weight=d(b.w13), w2_weight=d(b.w2), w13_weight_scale=d(b.s13), w2_weight_scale=d(b.s2),
            w13_weight_scale_2=d(b.gs13), w2_weight_scale_2=d(b.gs2),
        )
        out.append((ordinal, SimpleNamespace(experts=experts)))
    return out


class ThreadGather:
    """``all_gather_object`` of three thread-ranks (the TP group's boot-time collective)."""

    def __init__(self, n=3):
        self.n = n
        self.slots = {}
        self.barrier = threading.Barrier(n)

    def for_rank(self, rank):
        def gather(obj):
            self.slots[rank] = obj
            self.barrier.wait(timeout=60)
            out = [self.slots[r] for r in range(self.n)]
            self.barrier.wait(timeout=60)
            return out

        return gather


@pytest.fixture(scope="module")
def src_and_arenas(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("rank")
    boot = nv.make_boot(tmp)
    src = nv.SyntheticNvfp4Source()
    gpu = {t: fc.MarlinArenas(fc.build_marlin_arenas(src, boot.tables, t)) for t in (TIER_HOST, TIER_PEER1, TIER_PEER2)}
    cpu = fc.build_cpu_arenas(src, boot.tables)
    return boot, src, gpu, cpu


def run_ranks(boot, gpu, cpu, boots=None, blocks=None):
    """Three threads, each constructing its role; returns (parts per rank, errors per rank)."""
    fabric = InProcessFabric()
    gather = ThreadGather()
    roles = ("host", "peer1", "peer2")
    tier = {"host": TIER_HOST, "peer1": TIER_PEER1, "peer2": TIER_PEER2}
    parts, errors = {}, {}

    def go(rank):
        role = roles[rank]
        try:
            b = (boots or {}).get(role, boot)
            mb = (blocks or {}).get(role) or fake_moe_blocks(gpu[tier[role]])
            cpu_priv = None
            if role == "host":
                cpu_priv = {l: [k.ExpertGGML(e.gu.clone(), e.down.clone(), e.sg, e.su, e.sd) for e in v] for l, v in cpu.items()}
            parts[rank] = fc.construct_rank(
                role, b, mb, make_transport=lambda r: make_exchange_transport("fabric", r, fabric=fabric),
                gather=gather.for_rank(rank), cpu_arenas=cpu_priv, sub_chunk_rows=8, max_decode_rows=4,
                deadline_s=20.0, door_rows=4, swaps=True)
        except BaseException as exc:  # noqa: BLE001
            errors[rank] = exc
            try:
                gather.barrier.abort()
            except Exception:  # noqa: BLE001
                pass

    threads = [threading.Thread(target=go, args=(r,)) for r in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(90)
    return parts, errors


def test_three_ranks_construct_agree_and_serve_end_to_end(src_and_arenas):
    boot, src, gpu, cpu = src_and_arenas
    parts, errors = run_ranks(boot, gpu, cpu)
    assert not errors, errors
    host, p1, p2 = parts[0], parts[1], parts[2]
    assert host.host is not None and p1.peer is not None and p2.peer is not None
    # three independent maps, one fingerprint (the boot agreement passed inside construct_rank)
    assert host.tier_map is not p1.tier_map
    assert len({fw.tier_map_fingerprint(x.tier_map) for x in (host, p1, p2)}) == 1
    assert host.exchange.exchange_mode == "put" and host.declaration["collectives_per_layer"] == 0
    # the host runtime got its CPU tier (door + poller), the cold-wave hook, the swap wiring and the instrument
    h = host.host
    assert h.cpu_service is not None and h.cold_wave is not None and h.driver is not None
    assert h.runtime.collector is not None and h.runtime.after_layer0 is not None and h.runtime.observe is not None
    assert p1.peer.control is not None and p1.peer.my_tier == TIER_PEER1 and p2.peer.my_tier == TIER_PEER2
    host.start()
    stop = threading.Event()
    errs = []
    ts = [threading.Thread(target=lambda p=p: _serve(p.peer, stop, errs), daemon=True) for p in (p1, p2)]
    for t in ts:
        t.start()
    try:
        with fw.CollectiveTrace(forbid=True).active() as trace:
            for T in (3, 12):
                rnd = host.host.runtime.round_no
                for layer in range(L):
                    h_, ids, wt = nv._stream(src, rnd, layer, T)
                    out = host.host.runtime.moe_forward(layer, h_, ids, wt)
                    assert nv.rel_err(out, nv.dense_moe(src, layer, h_, ids, wt)) < 0.04, (T, layer)
        assert trace.ops == []
    finally:
        stop.set()
        for t in ts:
            t.join(10)
        host.close()
    assert not errs, errs


def _serve(peer, stop, errs):
    try:
        peer.serve_forever(stop.is_set)
    except BaseException as exc:  # noqa: BLE001
        errs.append(exc)


def test_ranks_with_different_plans_are_refused_by_the_boot_agreement(src_and_arenas, tmp_path):
    boot, src, gpu, cpu = src_and_arenas
    other = nv.fc.solve_boot_plan(nv.tiny_inputs(tmp_path, seed=99, hidden=H, top_k=K, layers=L, experts=E,
                                                 caps=(3072, 2304, 1536)))
    assert not (other.tables.tier_of == boot.tables.tier_of).all()
    parts, errors = run_ranks(boot, gpu, cpu, boots={"peer2": other})
    assert errors  # every rank that got as far as the gather names the disagreement (or sees the broken barrier)
    assert any(isinstance(e, fw.FormhpSequenceDisagreement) and "tier_map" in str(e) for e in errors.values()), errors


def test_a_model_module_not_sized_to_the_tier_is_refused_by_name(src_and_arenas):
    boot, src, gpu, cpu = src_and_arenas
    wrong = fake_moe_blocks(gpu[TIER_PEER2])  # peer2's module (2 slots) given to peer1 (3 slots)
    parts, errors = run_ranks(boot, gpu, cpu, blocks={"peer1": wrong})
    assert isinstance(errors.get(1), fc.FormhpConstructError) and "construction seam local_expert_count" in str(errors[1])


def test_a_model_with_dense_layers_or_the_wrong_block_count_is_refused_by_name(src_and_arenas):
    boot, src, gpu, cpu = src_and_arenas
    blocks = fake_moe_blocks(gpu[TIER_PEER1])
    with pytest.raises(fc.FormhpConstructError, match="MoE blocks"):
        fc.construct_rank("peer1", boot, blocks[:-1], make_transport=lambda r: None, gather=lambda d: [d])
    shifted = [(lid + 1, m) for lid, m in blocks]
    with pytest.raises(fc.FormhpConstructError, match="layer ids"):
        fc.construct_rank("peer1", boot, shifted, make_transport=lambda r: None, gather=lambda d: [d])


# --------------------------------------------------------------------------
# seams: where the model code calls us (text pins, like the WP11 hook tests)
# --------------------------------------------------------------------------
SRT = pathlib.Path(fc.__file__).parent


def test_the_construction_and_loader_seams_are_present_once_each_and_behind_the_flag():
    runner = (SRT / "model_executor" / "model_runner.py").read_text()
    assert runner.count("formhp_prepare_process(self)") == 1
    # formhp-v-1025: TWO call sites of the idempotent construction -- init_cuda_graphs (every Form B target rank, rank-uniform: the host
    # captures and needs its runtime before the first forward) and the first forward (_forward_raw); one definition, one construct call.
    assert runner.count("self._run_formhp_construct()") == 2
    assert runner.count("construct_for_model_runner(self)") == 1
    assert runner.index("self._run_form_a_boot_gate()") < runner.rindex("self._run_formhp_construct()")
    init = runner[runner.index("def init_cuda_graphs"):]
    assert init.index("if formhp_active() and not self.is_draft_worker:") < init.index("self._run_formhp_construct()")
    assert runner.index("formhp_prepare_process(self)") < runner.index("        self.load_model()\n        flight_recorder.mark(")
    moe = (SRT / "models" / "qwen2_moe.py").read_text()
    # formhp-layerslots-1026: the seam sizes PER LAYER (the module's layer id)
    assert moe.count("_formhp_local(_moe_num_experts, is_nextn=is_nextn, layer_id=self.layer_id)") == 1
    assert moe.count("if _formhp_envs.FLLIPER_FORMHP.get():") == 3  # tier sizing + tier module scope + router (WP11c)
    assert moe.count("tier_module_scope as _formhp_tier_scope") == 1
    assert moe.count("router_wanted as _formhp_router_wanted") == 1
    qwen4 = (SRT / "models" / "qwen4_exp.py").read_text()
    assert qwen4.count("routed_expert_needed as _formhp_needed") == 1
    assert qwen4.count("expert_slot_for_load as _formhp_slot") == 1
    assert qwen4.count("fused 3-D expert tensors") == 1
    assert qwen4.count("if formhp_active() and expert_id < num_experts:") == 1
    assert qwen4.count("if formhp_active():") == 2  # weight_name_needed + the fused-tensor refusal


def test_the_runner_hook_is_a_noop_without_formhp_and_runs_once():
    from flliper.srt.model_executor.model_runner import ModelRunner

    fake = SimpleNamespace()
    ModelRunner._run_formhp_construct(fake)  # FLLIPER_FORMHP unset: returns before importing anything
    assert fake._formhp_construct_done is True
    ModelRunner._run_formhp_construct(fake)  # second call: the flag short-circuits


def test_process_seams_are_identity_when_form_b_is_off():
    fc.set_process_boot(None)
    assert fc.local_expert_count(512) == 512
    assert fc.expert_slot_for_load(5, 7) == 7
    assert fc.routed_expert_needed("model.language_model.layers.0.mlp.experts.9.up_proj.weight_scale", 512)


def test_without_cuda_peer_access_a_card_to_card_swap_is_priced_as_the_ram_bounce(src_and_arenas):
    """GPU window 25.10.: cudaDeviceCanAccessPeer is False for every pair, so the real entry hands the executor
    ``p2p_ok = False``: a host<->peer pair is planned as ``ram_bounce`` (4 x B link bytes), never as ``p2p``."""
    from flliper.srt.layers.moe.formhp_swaps import RecordingBackend, SwapExecutor, SwapExecutorConfig, build_pair_ops
    from flliper.srt.layers.moe.expert_heat_migration import TieredSwap

    boot, src, gpu, cpu = src_and_arenas
    tables = fc.mirror_tables(boot.tier_map())
    layer = 0
    hot_peer = int(next(e for e in range(E) if int(tables.tier_of[layer, e]) == TIER_PEER1))
    cold_host = int(next(e for e in range(E) if int(tables.tier_of[layer, e]) == TIER_HOST))
    swap = TieredSwap(promote=hot_peer, demote=cold_host, promote_from=TIER_PEER1, demote_from=TIER_HOST, gain=10.0)
    assert build_pair_ops(tables, layer, swap, 1000, lambda a, b: False).path == "ram_bounce"
    assert build_pair_ops(tables, layer, swap, 1000, lambda a, b: True).path == "p2p"
    from flliper.srt.layers.moe.formhp_transport import FabricTransport

    ex = FormhpExchangeV2(FabricTransport(InProcessFabric(), 0), fc.exchange_geometry(boot, sub_chunk_rows=8, max_decode_rows=4),
                          0, dtype=torch.bfloat16)
    parts = fc.construct_host(boot, fw.ReferenceTierExperts(lambda *a: None), ex, p2p_ok=lambda a, b: False)
    assert parts.executor._p2p_ok(TIER_HOST, TIER_PEER1) is False
