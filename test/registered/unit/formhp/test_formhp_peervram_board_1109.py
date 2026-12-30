# SPDX-License-Identifier: Apache-2.0
"""formhp-vramboss-s4d-1109 D0b: why the 3080 accounts of the Hauptverteiler never got a board free (7xa boot
``boot_weg2_dkrnfnvfp4bbar1sw311091349_696afd4447_1109_134956.D.log``).

CAUSE (read in the log, then in the code): ``FORMHP-PEERCOLD off on rank 0/1/2 (... the CPU tier holds no shared row: nothing to share (only host-only RESERVE
rows))`` -- NF Form B keeps its experts on the GPUs, the CPU tier shares no row, so ``open_cold_share`` returns None. The peers' VRAM figures
(``formhp_peer_vram``: free / trimmable / price line / pool) lived ONLY on that share's board: ``attach_host`` ran from ``HostPeerCold`` and ``attach_peer`` from
``PeerColdExecutor`` -- neither exists without the share. So ``view(1/2)`` was None, ``cap_rows`` priced nothing ("v is None or free <= 0: continue", not a
filter that skipped the 3080s but a board that was never attached), ``KONTO card=1/2`` stayed ``frei=0 (-, alt)`` for the whole boot, "PEERROOM on" / "peer-vram-fit"
never appeared, and S4a / S4c were without an effect. (Hypotheses of the design: (i) ``attach_peer`` never ran: TRUE, as a consequence; (ii) wrong row: no, the row
is ``stats[card]``; (iii) another board: no board at all.)

FIX at the cause: a board-only share (``ColdShare.layout_board_only``, inactive, no region, nothing pinned) when there is no cold share, attached on the host
(``attach_host``) and the peers (``attach_peer``), published at the peer's round start and priced around a prefill round without a cold clock
(``board_round_rows`` / ``board_round_end``). Switch ``FLLIPER_FORMHP_PEER_VRAM_BOARD`` (default ON). CPU only; one file, plain pytest, never -n.
"""

from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import inspect  # noqa: E402

import pytest  # noqa: E402

from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_peer_vram as pv  # noqa: E402
from flliper.srt import formhp_vram_haus as vh  # noqa: E402
from flliper.srt.layers.moe import formhp_peer_cold as PC  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.fixture
def plan_first(monkeypatch):
    """formhp-a3width-1110 (b): these tests state the plan-FIRST arithmetic of formhp-peervram-1102 (a peer is planned to the plan line, the hard line only when the plan
    line gives < 1 page). Since (b) the plan line is soft at run time by default (FLLIPER_FORMHP_PEER_SOFT_PLAN, test_formhp_a3width_1110.py states that rule); the switch off
    is the bisect form these tests keep pinning."""
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_SOFT_PLAN", "0")

MIB = 1 << 20


class Cuda:
    def __init__(self, free, reserved, allocated, total=20480):
        self.free, self.reserved, self.allocated, self.total = free * MIB, reserved * MIB, allocated * MIB, total * MIB
        self.peak = self.allocated

    def mem_get_info(self, *a, **k):
        return self.free, self.total

    def memory_allocated(self, *a, **k):
        return self.allocated

    def memory_reserved(self, *a, **k):
        return self.reserved

    def max_memory_allocated(self, *a, **k):
        return self.peak

    def max_memory_reserved(self, *a, **k):
        return self.reserved

    def reset_peak_memory_stats(self, *a, **k):
        self.peak = self.allocated

    def empty_cache(self):
        pass


class Rv:
    """A single-process rendezvous (the TP group of one): what ``open_cold_share`` needs of ``GroupRendezvous``."""

    rank = 0

    def __init__(self, world=3):
        self.world = world

    def gather(self, x):
        return [x] * self.world

    def barrier(self):
        pass


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    pv.detach_peer()
    pv.detach_host()
    pv.MEM["cuda"] = None
    pv._P.update(watch=None, samples=pv.deque(maxlen=pv.WINDOW_ROUNDS), minfree=None, near=0, trims=0, trim_mib=0, trim_ms=0.0, said_b=0.0, n=0, last_free=None,
                 bd_on=False, bd_tokens=0)
    cf.CACHE_TRIM.update(n=0, mib=0, t=-1e9, skipped_side=0)
    monkeypatch.setattr(cf, "graph_private_free_bytes", lambda: 0)
    monkeypatch.setattr(vh, "register_peers", lambda *a, **k: ())          # the household arming has its own tests (haus3080); here only the board
    monkeypatch.setenv("FLLIPER_FORMHP_CHUNK_PLAN_LINE_MIB", "1024")
    yield
    pv.detach_peer()
    pv.detach_host()
    pv.MEM["cuda"] = None


def _board(n=3):
    return PC.create_local(PC.ColdShare.layout_board_only(n))


# ----------------------------------------------------------------------------------------------------------------------------------- the share
def test_board_only_layout_is_a_real_inactive_board():
    for n in (3, 5):
        sh = _board(n)
        assert sh.stats.shape == (n, PC.N_ST) and sh.n_cards == n
        assert int(sh.header[3]) == 0                                       # inactive: no peer waits for a cold owner stamp
        assert sh.regions() == {}
        assert sh.size == int(sh.layout["size"]) and sh.size >= sh.data_off
        sh.stats[n - 1, PC.ST_PV_FREE] = 123.0
        assert sh.stats[n - 1, PC.ST_PV_FREE] == 123.0


def test_the_7xa_state_open_cold_share_without_a_shared_row_is_none_the_board_only_one_opens():
    # the verdict of 7xa: no CPU-tier arenas to place -> no share at all (the board went with it)
    sh, why = PC.open_cold_share(Rv(), None, pin=False)
    assert sh is None and "no CPU tier" in why
    sh, why = PC.open_cold_share(Rv(3), None, pin=False, board_only=True)
    assert sh is not None and why == "" and sh.stats.shape == (3, PC.N_ST) and int(sh.header[3]) == 0 and sh.pinned is False


def test_the_construction_opens_and_attaches_the_board_only_share_when_there_is_no_cold_share():
    from flliper.srt import formhp_construct as FC

    src = inspect.getsource(FC)
    i = src.index("vram_board = None")
    j = src.index("if peer_share is None and _fpc.vram_board_enabled():", i)
    assert "board_only=True" in src[j:j + 900]
    assert "attach_vram_board(parts, vram_board, use_cuda=use_cuda)" in src
    assert "(mailbox, peer_share, vram_board)" in src                         # the mapping lives as long as the rank


def test_the_switch(monkeypatch):
    assert PC.vram_board_enabled() is True                                    # default ON
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_VRAM_BOARD", "0")
    assert PC.vram_board_enabled() is False


# ----------------------------------------------------------------------------------------------------------------------------------- publish / read
def test_repro_7xa_no_board_attached_means_no_figure_and_nothing_priced():
    assert pv.view(1) is None and pv.view(2) is None and pv.peer_cards() == []
    assert pv.cap_rows(8192, 64) == (8192, "", None)                          # no peer prices anything: S4a is without an effect


def test_peer_publishes_host_reads_over_the_board_only_share(monkeypatch):
    sh = _board(3)
    pv.attach_host(sh)
    assert pv.peer_cards() == [1, 2]
    assert pv.view(1)["free"] == 0.0                                          # not published yet
    pv.MEM["cuda"] = Cuda(free=1685, reserved=556, allocated=335)
    pv.attach_peer(sh, 1, "cpu")
    pv.set_room_geometry(2048, 0.0, 5120)
    got = pv.round_start(now=100.0)
    assert got is not None
    v = pv.view(1)
    assert v["free"] == 1685.0 and v["ret"] > 0 and v["sub"] == 2048.0 and v["sblob"] == 0.0
    assert pv.view(2)["free"] == 0.0                                          # the other peer's row is its own (it publishes on its own round start)


@pytest.mark.usefixtures("plan_first")
def test_a_peer_that_published_is_priced_by_the_chunk_fit(monkeypatch):
    sh = _board(3)
    pv.attach_host(sh)
    pv.MEM["cuda"] = Cuda(free=600, reserved=556, allocated=335)
    pv.attach_peer(sh, 2, "cpu")
    pv.set_room_geometry(2048, 0.0, 5120)
    pv.round_start(now=100.0)
    monkeypatch.setattr(pv, "model_price", lambda: (300.0, 0.2))                # the seed until the peer measured a line
    rows, note, binding = pv.cap_rows(16384, 64)                              # 821 MiB with the cache; a full sub-chunk takes 300 and 410 for its rows, half of those have to stay free beside it
    assert binding == "peer2" and rows == 1728, (rows, note)                  # before D0b: (16384, "", None)


def test_a_prefill_round_without_a_cold_clock_measures_the_price_line():
    sh = _board(3)
    pv.attach_host(sh)
    c = Cuda(free=2500, reserved=556, allocated=335)
    pv.MEM["cuda"] = c
    pv.attach_peer(sh, 1, "cpu")
    pv.set_room_geometry(2048, 0.0, 5120)
    assert pv.board_round_end() is None                                       # no round open: no-op
    for rows in (256, 512, 768, 1024, 1536, 2048, 640, 896):
        pv.board_round_rows(rows // 2)                                        # two chunks at layer 0 of one round
        pv.board_round_rows(rows - rows // 2)
        c.peak = c.allocated + int((40 + 0.05 * min(rows, 2048)) * MIB)
        out = pv.board_round_end()
        assert out is not None and out > 0
        assert pv.board_round_end() is None                                   # closed
    v = pv.view(1)
    assert v["rounds"] == 8.0 and v["b"] > 0.0 and v["a"] > 0.0, v


def test_hooks_sit_at_the_peer_serve_loop_and_close_only_the_runtime_that_opened_the_round():
    from flliper.srt import formhp_worker_forward as FW

    src = inspect.getsource(FW.FormhpPeerRuntime)
    assert "cold_t is None" in src and "_pvb.round_start" in src and "lanes_t.boundary_tick(self, _pvb.round_start)" in src
    assert "_pvb.board_round_rows(rows, round_no, id(self))" in src and "self._vb_open = True" in src
    assert 'getattr(self, "_vb_open", False)' in src and "_pvb.board_round_end()" in src
    assert src.index("self._vb_open = True") < src.index("_pvb.board_round_end()")


def test_attach_vram_board_host_and_peer(monkeypatch):
    from flliper.srt import formhp_construct as FC

    sh = _board(3)
    host = types.SimpleNamespace(host=object(), peer=None, role="host")
    assert FC.attach_vram_board(host, sh, use_cuda=False) is True
    assert pv.peer_cards() == [1, 2]
    geo = types.SimpleNamespace(seat_of=lambda r: 1, prefill_sub_chunk_rows=2048, hidden_size=5120)
    peer = types.SimpleNamespace(host=None, peer=object(), role="peer1", exchange=types.SimpleNamespace(geometry=geo, rank=2))
    assert FC.attach_vram_board(peer, sh, use_cuda=False) is False             # no CUDA: nothing to publish
    import torch

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    assert FC.attach_vram_board(peer, sh, use_cuda=True) is True
    assert pv._P["card"] == 2 and pv.view(2)["sub"] == 2048.0 and pv.view(2)["sblob"] == 0.0
    peer_bad = types.SimpleNamespace(host=None, peer=object(), role="peer7", exchange=types.SimpleNamespace(
        geometry=types.SimpleNamespace(seat_of=lambda r: 7, prefill_sub_chunk_rows=2048, hidden_size=5120), rank=9))
    assert FC.attach_vram_board(peer_bad, sh, use_cuda=True) is False          # a seat the board has no row for: named, no row of another seat
