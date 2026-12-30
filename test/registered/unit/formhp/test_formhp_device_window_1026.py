"""formhp-cascadedev-1026 -- the cascade's peer side on a DEVICE window, CPU only.

Boot formb14 died at the FIRST swap-cascade job: ``formhp_control.PeerControl._apply_one`` did ``window[...].numpy()``
and on a real peer the exchange window is the BAR1 landing zone in the 3080's VRAM -- a CUDA tensor -- so torch raised
"can't convert cuda:0 device type tensor to numpy". Every unit test used a host-memory window, so none could see it.

``DeviceTensor`` is a CPU tensor that BEHAVES like a CUDA one where this bug class lives: ``.numpy()`` / ``np.asarray``
raise the same TypeError, ``.cpu()`` / ``.to("cpu")`` hand out an independent plain copy, and every op on it
(slices, views, index ops, in-place copies) stays a ``DeviceTensor`` (``torch.Tensor.__torch_function__`` keeps the
subclass), so a ``.numpy()`` anywhere downstream of a device tensor raises here too. The cascade world is run with the
PEERS' windows, tier maps and Marlin arenas device-like (the host keeps its pinned host-memory window, as in the real
boot: peer -> host is host-staged); the whole cascade (PREPARE, COMMIT, the acks, the maps, the bytes) must still work.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

from flliper.srt import formhp_construct as fc
from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2
from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k
from flliper.srt.layers.moe import formhp_control as ctl
from flliper.srt.layers.moe import formhp_swap_cascade as sc
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

pytestmark = pytest.mark.skipif(not k.cpu_has_avx2(), reason="needs avx2/fma/f16c for the CPU tier engine")

from test_formhp_construct_nvfp4_wp11b import E, L  # noqa: E402
from test_formhp_swap_cascade_1026 import _hot_ids, _run, _world, built  # noqa: E402,F401  (``built`` is a fixture)

_MSG = ("can't convert cuda:0 device type tensor to numpy. Use Tensor.cpu() to copy the tensor to host memory "
        "first.")


class DeviceTensor(torch.Tensor):
    """A CPU tensor that refuses what a CUDA tensor refuses (see the module docstring)."""

    def numpy(self, *a, **kw):  # noqa: D401 -- same text as torch's
        raise TypeError(_MSG)

    def __array__(self, *a, **kw):
        raise TypeError(_MSG)

    def cpu(self, *a, **kw):
        return self.as_subclass(torch.Tensor).clone()  # a D2H copy: independent of the "device" storage

    def to(self, *a, **kw):
        dev = kw.get("device")
        for x in a:
            if isinstance(x, (str, torch.device)):
                dev = x
            elif isinstance(x, torch.Tensor):
                dev = x.device
        if dev is not None and torch.device(dev).type == "cpu":
            return self.as_subclass(torch.Tensor).clone()
        return super().to(*a, **kw)


def device_like(t: torch.Tensor) -> DeviceTensor:
    """The SAME storage seen as a device tensor (writers through the original land in it, like a BAR1 window)."""
    return t.as_subclass(DeviceTensor)


def _device_peers(world, gpu_priv):
    """Make every tensor of the cascade that lives in VRAM on the real rig device-like: on the peers the exchange window
    (the BAR1 landing zone), the tier map and the Marlin arena fields; on the host the tier map and the 5090's Marlin
    arena (the host's exchange window stays host memory: peer -> host is host-staged)."""
    for r, ex in world.exchanges.items():
        if r != 0:
            ex.window = device_like(ex.window)
    for role in ("host", "peer1", "peer2"):
        tm = world.tier_maps[role]
        tm.tier_of, tm.slot_of, tm.cpu_row = device_like(tm.tier_of), device_like(tm.slot_of), device_like(tm.cpu_row)
    for tier in (TIER_HOST, TIER_PEER1, TIER_PEER2):
        for blk in gpu_priv[tier].blocks.values():
            for f in sc.MARLIN_FIELDS:
                setattr(blk, f, device_like(getattr(blk, f)))


def test_device_tensor_guard_refuses_numpy_like_cuda():
    w = device_like(torch.zeros(64, dtype=torch.uint8))
    for bad in (lambda: w.numpy(), lambda: w[8:40].view(torch.int32).numpy(), lambda: np.asarray(w[:4]),
                lambda: (w + 1).numpy(), lambda: w.view(torch.int32).view(-1, 4).numpy()):
        with pytest.raises(TypeError, match="cuda:0 device type tensor"):
            bad()
    host = w[8:40].cpu()
    assert type(host) is torch.Tensor and host.numpy().shape == (32,)
    host[0] = 7
    assert int(w[8]) == 0  # .cpu() is a copy, like a D2H


def test_control_apply_one_reads_a_device_window_through_cpu():
    """The exact formb14 site, without the world: one host window, one DEVICE peer window, a PREPARE-less COMMIT of
    table cells over the in-process fabric."""
    from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry, FormhpExchangeV2
    from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap
    from flliper.srt.layers.moe.formhp_transport import FabricTransport, InProcessFabric

    n_layers, n_exp = 2, 8
    base = dict(host_rank=0, peers=(1, 2), hidden_size=64, top_k=2, dtype_bytes=2, max_decode_rows=4,
                prefill_sub_chunk_rows=4, buffer_depth=2, layers_per_round=n_layers, window_bytes=1)
    probe = FormhpExchangeGeometry(**base)
    base["window_bytes"] = max(probe.required_host_window_bytes, probe.required_peer_window_bytes)
    geo = ctl.geometry_with_control(FormhpExchangeGeometry(**base), 16)
    fabric = InProcessFabric()
    ex = {r: FormhpExchangeV2(FabricTransport(fabric, r), geo, r, dtype=torch.bfloat16) for r in (0, 1, 2)}
    for r in (1, 2):
        ex[r].window = device_like(ex[r].window)

    def tmap(dev_like):
        tier = torch.zeros((n_layers, n_exp), dtype=torch.uint8)
        slot = torch.arange(n_exp, dtype=torch.int16).repeat(n_layers, 1)
        row = torch.full((n_layers, n_exp), -1, dtype=torch.int32)
        m = ExpertTierMap(tier, slot, row, device="cpu")
        if dev_like:
            m.tier_of, m.slot_of, m.cpu_row = device_like(m.tier_of), device_like(m.slot_of), device_like(m.cpu_row)
        return m

    host_map, peer_maps = tmap(False), {1: tmap(True), 2: tmap(True)}
    host = ctl.HostControl(ex[0], 16)
    peers = {r: ctl.PeerControl(ex[r], peer_maps[r], 16) for r in (1, 2)}
    cells = np.array([[0, 1, TIER_PEER1, 3, -1], [1, 2, TIER_CPU, -1, 5]], np.int32)
    ctl.apply_cells(host_map, cells)
    host.send(cells, ctl.tier_map_digest(host_map))
    for r in (1, 2):
        assert peers[r].pending()
        assert peers[r].apply_pending() == 1  # raised TypeError (.numpy() on a cuda window) before 16c0becba
        assert int(peer_maps[r].tier_of[0, 1]) == TIER_PEER1 and int(peer_maps[r].cpu_row[1, 2]) == 5
    assert host.verify(block=False)
    assert ctl.tier_map_digest(peer_maps[1]) == ctl.tier_map_digest(host_map)


@pytest.fixture
def pair_cascade(monkeypatch):
    """Exchanges on full cards = the pair cascade; the one distributor that plans since 18.11. lands an expert in a free row only (its data plane: test_formhp_swap_lfu_1026)."""
    monkeypatch.setenv("FLLIPER_FORMHP_CENTRAL_PLACE", "0")


@pytest.mark.parametrize("background", [False, True])
def test_whole_cascade_runs_with_device_like_peers(built, tmp_path, background, pair_cascade):
    """PREPARE (peer copies its outgoing experts out of its VRAM arena into the mailbox), COMMIT (incoming experts
    land in the arena, the map flips, the ack goes back) with every peer-side tensor refusing ``.numpy()``."""
    boot, src, gpu, cpu = built
    world, engine, col, gpu_priv, _cpu = _world(built, tmp_path, background=background)
    _device_peers(world, gpu_priv)
    world.start_peers()
    drv = world.host.driver
    tm0 = boot.tier_map()
    hot = {l: _hot_ids(tm0, l) for l in range(L)}
    for _ in range(40):
        _run(world, src, col, 1, hot)
        if drv.jobs_done >= 2 and drv.state == drv.IDLE:
            break
    _run(world, src, col, 2, hot)  # the last COMMIT is applied and acked by both peers
    assert drv.disabled is None, drv.disabled
    assert drv.jobs_done >= 2
    for p in world.peers.values():
        assert p.control.n_prepared >= 1 and p.control.data.stats["landed"] >= 1
    m = world.tier_maps
    for r in ("peer1", "peer2"):
        assert ctl.tier_map_digest(m["host"]) == ctl.tier_map_digest(m[r])
    world.close()
    drv.close()
    assert not world.errors, world.errors
    engine.close()
