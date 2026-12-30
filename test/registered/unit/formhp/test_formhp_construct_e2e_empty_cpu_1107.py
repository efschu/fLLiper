# SPDX-License-Identifier: Apache-2.0
"""230v5j (07.11.): ``construct_for_model_runner`` run END TO END on the host with an EMPTY CPU tier (cpu_rest=0, every expert on a GPU,
two external V100 partners) and S5e prefill copies -- through ``place_reserve_and_copies`` -> ``construct_rank`` -> ``build_graph_door``.

The boot died because package S assigned the prefill copy rows (dict) to ``_rows``, the decode window's row count that goes to the door
as ``door_rows`` (TypeError in DoorRuntime.__init__, then in the eager fallback's CpuService). Fixed in c88eb111a by a name pin
(test_formhp_door_rows_name_1107, source text). This test runs the REAL function instead: the real 5-card tiny boot plan (synthetic NVFP4
checkpoint, cpu_rest=0, two copies per layer), the real CPU-arena build + copies, the real construct_rank with its graph branch, the real
build_graph_door + host_with_graph_or_eager + construct_host; CUDA-only collaborators are fakes, the C++ door runtime / engine are the
fakes of test_formhp_graph_wiring_v1025 through build_graph_door's runtime_factory / engine_factory hooks.

Pinned: the door gets ``door_rows`` as an int equal to max_decode_rows (48 = 6 seats x 8 draft tokens) -- the call AND the
DoorConfig the runtime factory sees; no FORMHP-GRAPH FALLBACK; ``boot.prefill_copy_rows`` is the copy dict {layer: {expert: row}} with
the copies as the LEADING rows; the external join ran before the attach. Red on c88eb111a^ (the dict reached the door: FORMHP-GRAPH
FALLBACK at stage door, then the eager CpuService's TypeError dict * int in formhp_door.req_rows_bytes -- the boot's second error).
The CPU store's background build (formhp_cpu_store.take) finds no safetensors index in the synthetic checkpoint and takes its named
serial fallback (build_cpu_arenas), which is the path that holds the real arenas here.

What is faked (CPU box, no CUDA): ``torch.cuda`` as seen by formhp_construct only (is_available/current_device -- so the function takes
its production CUDA branch), the TP group / gather (one rank), the exchange link (in-process fabric), the model's MoE blocks (the host's
Marlin arena of the plan), the checkpoint source (synthetic NVFP4), Marlin CUDA experts -> the CPU reference, the CUDA-only probes
(exprec self-test, peer order probe, cold stream, cuda checkpoints, kernel preflight, graph attach), the external join (board +
early join: fakes that record), core claims / main-thread pinning (never pin the test process). Switched off for the run: swap cascade
(mailbox = cross-process file), peer cold share (collective file), lane D (byte check needs live peers) -- none of them touch
``_rows`` / ``door_rows``.
"""

from __future__ import annotations

import dataclasses
import logging
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_construct as fc  # noqa: E402
from flliper.srt import formhp_topology as topo  # noqa: E402
from flliper.srt import formhp_worker_forward as fw  # noqa: E402
from flliper.srt.formhp_placement import TIER_HOST  # noqa: E402
from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

pytestmark = pytest.mark.skipif(not k.cpu_has_avx2(), reason="needs avx2/fma/f16c for the CPU tier engine")

import test_formhp_construct_nvfp4_wp11b as nv  # noqa: E402  (synthetic NVFP4 checkpoint, tiny geometry)
from test_formhp_construct_rank_wp11b import fake_moe_blocks  # noqa: E402
from test_formhp_construct_wp11b import tiny_inputs  # noqa: E402
from test_formhp_graph_wiring_v1025 import _FakeDoorRt, _FakeEngine  # noqa: E402

# v100a (x16, prefill) 768 MiB = 1 slot, v100b (x4, decode-only) 1536 MiB = 2 slots: the TP cards 4/3/2, cpu_rest = 0, and the x16 has
# no room to mirror the x4's experts -> two S5e CPU prefill copies per layer
CARDS = ("name=3080a,prefill=1;name=3080b,prefill=1;"
         "name=v100a,kernel=sm70_nvfp4_fp16,dtype=fp16,link=11.1,prefill=1,swaps=0,lane_d=0,pull=0,vram=768,bdf=0000:14:00.0;"
         "name=v100b,kernel=sm70_nvfp4_fp16,dtype=fp16,link=3.3,prefill=0,swaps=0,lane_d=0,pull=0,vram=1536,bdf=0000:11:00.0")
SEATS, DRAFT = 6, 8  # 230v5j: 6 seats x DFlash2 block 8 = 48 door rows


class _Cuda:
    """``torch.cuda`` as formhp_construct sees it on the rig (the rest of torch.cuda is the real one)."""

    is_available = staticmethod(lambda: True)
    current_device = staticmethod(lambda: 0)

    def __getattr__(self, name):
        return getattr(torch.cuda, name)


class _TorchOnTheRig:
    cuda = _Cuda()

    def __getattr__(self, name):
        return getattr(torch, name)


@pytest.fixture
def world(monkeypatch, tmp_path):
    from flliper.srt import distributed, form_a_worker_forward, formhp_bg_pin, formhp_detach, formhp_graph_wiring, formhp_sched_core
    from flliper.srt import runtime_context
    from flliper.srt.layers.moe import formhp_exprec, formhp_peer_order, formhp_transport, formhp_v100_host
    from flliper.srt.layers.moe.formhp_transport import InProcessFabric, make_exchange_transport

    for name, val in ((topo.PEER_CARDS_ENV, CARDS), (topo.EXTERNAL_PEERS_ENV, "2"), ("FLLIPER_FORMHP", "1"),
                      ("FLLIPER_FORMHP_PEER_DETACH", "1"), ("FLLIPER_FORMHP_SWAPS", "0"), ("FLLIPER_FORMHP_PEER_COLD", "0"),
                      ("FLLIPER_FORMHP_PDCONC_LANE", "0"),
                      ("FLLIPER_FORMHP_PF2_X4_PREFILL", "0")):   # the slow V100 takes no prefill rows: its experts need their copies in the CPU tier
        monkeypatch.setenv(name, val)
    for name in ("FLLIPER_FORMHP_DOOR_MAX_ROWS", "FLLIPER_FORMHP_PEER_GRAPH_ROWS", "FLLIPER_PDFLIP_GROUP"):
        monkeypatch.delenv(name, raising=False)

    # the real tiny 5-card plan: cpu_rest = 0 + S5e copies
    ext = topo.external_cards(2)
    inp = tiny_inputs(tmp_path, hidden=nv.H, top_k=nv.K, layers=nv.L, experts=nv.E, caps=(3072, 2304, 1536))
    inp = dataclasses.replace(inp, budgets_mib=(3072, 2304, 1536) + tuple(c.vram_mib for c in ext), external_cards=2,
                              prefill_mirror=fc._mirror_cards(3, ext))
    boot = fc.solve_boot_plan(inp)
    assert int(np.asarray(boot.tables.tier_of == fc.TIER_CPU).sum()) == 0 and boot.capacity[fc.TIER_CPU] == 0  # cpu_rest = 0
    copies = {l: list(v) for l, v in boot.prefill_cpu_copies.items()}
    assert copies and all(len(v) == 2 for v in copies.values()) and not boot.prefill_mirror_experts

    host_blocks = fake_moe_blocks(fc.MarlinArenas(fc.build_marlin_arenas(nv.SyntheticNvfp4Source(), boot.tables, TIER_HOST)))
    fab = InProcessFabric()
    link = types.SimpleNamespace(make=lambda r: make_exchange_transport("fabric", r, fabric=fab), name="fabric(test)", up_region=None,
                                 up_extra_offset=0, pinned=False, layout=None)
    rec = types.SimpleNamespace(door_calls=[], runtimes=[], joins=[], order=[])

    # the rank's process state and the model runner
    monkeypatch.setattr(fc, "torch", _TorchOnTheRig())
    monkeypatch.setattr(fw, "formhp_host_graph_blocker", lambda is_draft: None)
    monkeypatch.setattr(distributed, "get_tp_group", lambda: types.SimpleNamespace(world_size=3, rank_in_group=0, unique_name="tp", cpu_group=None))
    monkeypatch.setattr(form_a_worker_forward, "form_a_moe_blocks", lambda inner: host_blocks)
    monkeypatch.setattr(runtime_context, "get_server_args", lambda: types.SimpleNamespace(
        max_running_requests=SEATS, speculative_algorithm="DFLASH", speculative_num_draft_tokens=DRAFT, cuda_graph_bs_decode=None))
    monkeypatch.setattr(formhp_transport, "select_exchange_link", lambda rv, nbytes, **kw: link)
    monkeypatch.setattr(formhp_transport, "bounded_gather_object", lambda group, d, what: [d])
    monkeypatch.setattr(fc, "log_load_ledger", lambda *a, **kw: None)
    monkeypatch.setattr(fc, "_cuda_checkpoint", lambda step, device: "")
    monkeypatch.setattr(fc, "CheckpointExpertSource", lambda model_dir, *a, **kw: nv.SyntheticNvfp4Source())
    monkeypatch.setattr(fc, "MarlinTierExperts", fc.ReferenceMarlinExperts)
    monkeypatch.setattr(fc, "attach_cold_stream", lambda *a, **kw: None)
    monkeypatch.setattr(fc, "_lend_rows_wire", lambda *a, **kw: None)      # the lend works on real tier modules
    _tier_map = fc.BootPlan.tier_map
    monkeypatch.setattr(fc.BootPlan, "tier_map", lambda self, device="cpu": _tier_map(self, "cpu"))
    monkeypatch.setattr(formhp_exprec, "attach_card", lambda *a, **kw: {})
    monkeypatch.setattr(formhp_peer_order, "run_boot_probe", lambda *a, **kw: None)
    monkeypatch.setattr(formhp_sched_core, "claim", lambda *a, **kw: None)
    monkeypatch.setattr(formhp_bg_pin, "pin_main_thread", lambda *a, **kw: "test")
    monkeypatch.setattr(formhp_bg_pin, "start_main_thread_watch", lambda *a, **kw: None)

    # the external partners' early join (board + handshakes): recorded, every partner "serving" at once
    monkeypatch.setattr(formhp_detach, "open_early_board", lambda rv, world, *, external, directory=None: ("board", world, external))
    monkeypatch.setattr(formhp_detach, "fail_early_board", lambda why: True)

    def begin_early_join(board, ex, tier_map, **kw):
        rec.joins.append((board, kw.get("boot"), kw.get("spare_by_seat")))
        return types.SimpleNamespace(until_serving=lambda: rec.order.append("join"))

    monkeypatch.setattr(formhp_v100_host, "begin_early_join", begin_early_join)

    # the C++ door: the REAL build_graph_door with the fake runtime / engine (its hooks); kernel preflight + CUDA attach faked
    def runtime_factory(cfg, n_layers, n_experts):
        rec.runtimes.append(_FakeDoorRt(cfg, n_layers, n_experts))
        return rec.runtimes[-1]

    real_door = formhp_graph_wiring.build_graph_door
    real_or_eager = formhp_graph_wiring.host_with_graph_or_eager

    def build_graph_door(cpu_arenas, **kw):
        rec.door_calls.append(dict(kw, n_rows={l: len(v) for l, v in cpu_arenas.items()}))
        rec.order.append("door")
        return real_door(cpu_arenas, runtime_factory=runtime_factory, engine_factory=_FakeEngine, **kw)

    def attach_graph_runtime(rt, service, *, device, **kw):
        rec.order.append("attach")
        return types.SimpleNamespace(rt=rt, service=service, device=device)

    monkeypatch.setattr(formhp_graph_wiring, "build_graph_door", build_graph_door)
    monkeypatch.setattr(formhp_graph_wiring, "attach_graph_runtime", attach_graph_runtime)
    monkeypatch.setattr(formhp_graph_wiring, "host_with_graph_or_eager", lambda **kw: real_or_eager(preflight=lambda: None, **kw))

    runner = types.SimpleNamespace(model=types.SimpleNamespace(model=object()), tp_rank=0, gpu_id=0, is_draft_worker=False,
                                   _get_attention_backend=None)
    fc.set_process_boot(boot, "host")
    yield boot, copies, runner, rec
    parts = fc.get_rank_parts()
    fc.set_rank_parts(None)
    fc.set_host_parts(None)
    fc.set_process_boot(None)
    fw.install_formhp_host_runtime(None)
    if parts is not None:
        parts.close()


def test_host_construction_with_an_empty_cpu_tier_hands_the_door_an_int_row_count(world, caplog):
    boot, copies, runner, rec = world
    with caplog.at_level(logging.INFO):
        parts = fc.construct_for_model_runner(runner)

    rows = SEATS * DRAFT
    # the door: one build_graph_door call with door_rows = max_decode_rows (int), and the DoorConfig the runtime is made from carries it
    assert len(rec.door_calls) == 1, rec.door_calls
    door_rows = rec.door_calls[0]["door_rows"]
    assert type(door_rows) is int and door_rows == rows, f"door_rows={door_rows!r} (230v5j: the prefill copy rows dict reached the door)"
    assert len(rec.runtimes) == 1 and type(rec.runtimes[0].cfg.layout.max_rows) is int and rec.runtimes[0].cfg.layout.max_rows == rows
    assert rec.runtimes[0].started
    assert parts.graph is not None and "FORMHP-GRAPH FALLBACK" not in caplog.text  # the captured window, not the eager fall-back
    assert parts.host.cpu_service.tier.max_rows == rows

    # boot.prefill_copy_rows: the copy dict, the copies the LEADING rows of their layers (empty CPU tier), handed to the host's view
    assert isinstance(boot.prefill_copy_rows, dict)
    assert boot.prefill_copy_rows == {l: {e: j for j, e in enumerate(v)} for l, v in copies.items()}
    assert rec.door_calls[0]["n_rows"] == {l: len(copies.get(l, ())) for l in range(boot.num_layers)}  # only the copies in the door's pool
    reg = rec.runtimes[0].tiers[0].registered
    assert {l: sorted(v) for l, v in reg.items() if v} == {l: list(range(len(v))) for l, v in copies.items()}
    assert "FORMHP-PLAN prefill copies: %d CPU rows" % sum(len(v) for v in copies.values()) in caplog.text

    # the external partners joined BEFORE the graph attach (formhp-v100-1106), the host runtime is installed
    assert len(rec.joins) == 1 and rec.joins[0][1] is boot
    assert rec.order == ["join", "door", "attach"], rec.order
    assert fc.get_rank_parts() is parts and fw.get_formhp_host_runtime() is parts.host.runtime
