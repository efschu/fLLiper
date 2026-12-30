# SPDX-License-Identifier: Apache-2.0
"""formhp-v100-1106 EARLY JOIN: the external V100 partners (ranks 3/4) join BEFORE the host's graph attach.

Boot 1106_185818: ``FORMHP-GRAPH FALLBACK eager (construction) ... stage attach: FormhpTransportUnavailable: rank 0 has no
route to rank 3 (routes: [1, 2])`` -- the route to a V100 was set by the join in the DETACH, 20-50 s after ``attach_graph_runtime``
(``CudaGraphBackend`` -> ``xchg_endpoint`` -> ``transport.graph_window_ptr`` for every partner). Now:

1. the detach board opens in the construction (``formhp_detach.open_early_board``, collective) -- slots registered, NO heartbeat thread;
2. ``construct_rank``, before the host runtime / the graph attach: host heartbeat on, handshakes written, then ``until_serving``:
   pinned -> map -> probe -> fingerprints -> ROUTE -> serving -> board SERVING;
3. the detach completes it (slots still SERVING, board unlinked) and takes the same board and heartbeat.

The board condition (06.11.): a V100 sees no live host before the host leads the join; a host that fails shows ERROR, a host
that dies falls silent -- the peer's own ``_fresh_handshake`` is the judge here."""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=40, suite="base-a-test-cpu")

import importlib.util
import inspect
import json
import os
import sys
import threading
import time
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt import formhp_construct as fc
from flliper.srt import formhp_detach as fd
from flliper.srt import formhp_topology as topo
from flliper.srt.layers.moe import formhp_graph_ops as ops
from flliper.srt.layers.moe import formhp_v100_host as vh
from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeV2
from flliper.srt.layers.moe.formhp_transport import (FabricTransport, FormhpTransportUnavailable, InProcessFabric,
                                                    RoutedExchangeTransport)

import test_formhp_v100_construct_1106 as vc  # noqa: E402  (the 5-card plan + the shm stub peers)

MOE = os.path.dirname(vh.__file__)


def _peer_mod():
    spec = importlib.util.spec_from_file_location("formhp_v100_peer_earlyjoin", os.path.join(MOE, "formhp_v100_peer.py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


P = _peer_mod()


@pytest.fixture(autouse=True)
def _x4_decode_only_seat(monkeypatch):
    """formhp-pf2-1107: with FLLIPER_FORMHP_PF2_X4_PREFILL (default ON) a card string that omits ``prefill=`` gives the slow-link x4 prefill rows (compact), so
    the S5d prefill mirror of its experts on the x16 is not built. These cases pin the decode-only x4 seat that the mirror exists for."""
    monkeypatch.setenv("FLLIPER_FORMHP_PF2_X4_PREFILL", "0")


@pytest.fixture
def env(monkeypatch, tmp_path):
    monkeypatch.setenv(topo.PEER_CARDS_ENV, vc.CARDS)
    monkeypatch.setenv(topo.EXTERNAL_PEERS_ENV, "2")
    monkeypatch.setenv("FLLIPER_FORMHP_SHM_DIR", str(tmp_path))
    fd.reset_early_board()
    vh.reset_early_join()
    yield tmp_path
    fd.reset_early_board()
    vh.reset_early_join()


class _Rv:
    rank, world = 0, 3

    def gather(self, obj):
        return [obj]


class _PtrRoute(FabricTransport):
    """A 3080 route of the host transport with the device-visible window pointer the captured kernels take (here: the CPU tensor)."""

    def graph_window_ptr(self, dst):
        return int(self.fabric.windows[dst].data_ptr())


class _PtrShmRoute(vh.ShmPeerRoute):
    """The shm route to a V100 stub, with the window pointer a ``PeerBar1Mapping`` hands the kernels (here: the mapped file)."""

    def graph_window_ptr(self, dst):
        return int(self.tensor.data_ptr())


def _routed_world(shm, boot):
    """Host on a REAL ``RoutedExchangeTransport`` (own = the shm inbox file, routes to the two 3080 ranks), 3080 exchanges on the
    fabric, the early board (slots registered, no heartbeat), two stub V100s waiting for their handshakes."""
    geo = fc.exchange_geometry(boot, sub_chunk_rows=16, max_decode_rows=8, buffer_depth=2, wire_slots=False, pdconc_lane=False)
    fab = InProcessFabric()
    own = vh.ShmHostTransport(fab, 0, os.path.join(shm, "formhp-host-window.win"))
    t = RoutedExchangeTransport(0, own, {1: _PtrRoute(fab, 0), 2: _PtrRoute(fab, 0)})
    ex = {0: FormhpExchangeV2(t, geo, 0, dtype=torch.bfloat16)}
    for r in (1, 2):
        ex[r] = FormhpExchangeV2(FabricTransport(fab, r), geo, r, dtype=torch.bfloat16)
    board = fd.open_early_board(_Rv(), 3, external=2, directory=shm)
    stubs = {r: vc._StubPeer(shm, r, delay=0.3) for r in (3, 4)}
    for s in stubs.values():
        s.start()
    return geo, ex, board, stubs


# ---------------------------------------------------------------------------------------------------------------------------------------
# 1. the routes to ranks 3/4 exist before the attach; xchg_endpoint builds all four partners' window pointers
# ---------------------------------------------------------------------------------------------------------------------------------------
def test_routes_to_the_v100s_exist_before_the_attach_and_the_endpoint_carries_all_four_windows(env, monkeypatch):
    shm = str(env)
    monkeypatch.setattr(vh, "ShmPeerRoute", _PtrShmRoute)
    monkeypatch.setenv("FLLIPER_FORMHP_V100_PEER_WINDOW", "shm")
    boot = vc._boot()
    geo, ex, board, stubs = _routed_world(shm, boot)
    assert geo.peers == (1, 2, 3, 4)
    t = ex[0].transport
    # the defect of boot 1106_185818: before the join, the endpoint cannot be built (no route to rank 3)
    with pytest.raises(FormhpTransportUnavailable, match=r"no route to rank 3 \(routes: \[1, 2\]\)"):
        ops.xchg_endpoint(ex[0], 0xD000)
    tmap = boot.tier_map("cpu")
    j = vh.begin_early_join(board, ex[0], tmap, boot=boot, server_args=SimpleNamespace(model_path="/m"), deadline_s=20.0,
                            max_cells=vh.boot_max_cells())
    assert vh.early_join() is j and j.step == "handshakes"
    assert all(os.path.exists(vh.handshake_path(shm, r)) for r in (3, 4))
    assert sorted(t.routes) == [1, 2]  # handshakes only: no route yet
    hb = fd.early_heartbeat()
    assert hb is not None and hb._t.is_alive()  # the host leads the join: its heartbeat runs
    joined = j.until_serving()
    # step 3 done: routed, SERVING, the board still linked (the detach unlinks it)
    assert sorted(t.routes) == [1, 2, 3, 4] and [jp.rank for jp in joined] == [3, 4]
    assert all(board.state(r) == fd.STATE_SERVING for r in (3, 4)) and os.path.exists(board.path)
    ep = ops.xchg_endpoint(ex[0], 0xD000)
    assert isinstance(ep, ops.XchgEndpointNC) and int(ep.n_peers) == 4
    want = [t.graph_window_ptr(p) for p in (1, 2, 3, 4)]
    assert [int(ep.peer_win[s]) for s in range(4)] == want and all(want) and len(set(want)) == 4
    assert want[2:] == [t.routes[3].tensor.data_ptr(), t.routes[4].tensor.data_ptr()]  # the V100 windows as the host maps them
    assert ops.xchg_endpoint_violation(ep) is None
    # step 4 (detach): the rest of the join, no second handshake
    hs_mtime = os.path.getmtime(vh.handshake_path(shm, 3))
    j.complete()
    assert j.step == "complete" and not os.path.exists(board.path)
    assert os.path.getmtime(vh.handshake_path(shm, 3)) == hs_mtime
    for s in stubs.values():
        s.ready.wait(5)
        assert s.err is None, s.err
    board.close()


def test_the_join_steps_run_in_order_only(env):
    shm = str(env)
    boot = vc._boot()
    geo, _fab, ex, board, stubs = vc._world(shm, boot)
    j = vh.ExternalJoin(ex[0], board, boot.tier_map("cpu"), (3, 4), topo.peer_cards_from_env(4)[2:], shm_dir=shm, boot_id="ej",
                        max_cells=vh.boot_max_cells(), model_dir="/m", peer_window_kind="shm", timeout_s=20.0)
    with pytest.raises(vh.V100JoinError, match="needs the handshakes"):
        j.until_serving()
    with pytest.raises(vh.V100JoinError, match="needs every partner SERVING"):
        j.complete()
    j.write_handshakes()
    with pytest.raises(vh.V100JoinError, match="written already"):
        j.write_handshakes()
    j.until_serving()
    j.complete()
    board.close()


def test_a_v100_that_dies_after_pinned_fails_the_wait_by_name(env):
    shm = str(env)
    boot = vc._boot()
    geo, _fab, ex, board, stubs = vc._world(shm, boot)
    j = vh.ExternalJoin(ex[0], board, boot.tier_map("cpu"), (3, 4), topo.peer_cards_from_env(4)[2:], shm_dir=shm, boot_id="ej",
                        max_cells=vh.boot_max_cells(), model_dir="/m", peer_window_kind="shm", timeout_s=20.0)
    j.write_handshakes()
    for s in stubs.values():
        s.ready.wait(5)
    board.set_state(4, fd.STATE_ERROR, "V100 died: CUDA error")
    with pytest.raises(vh.V100JoinError, match=r"board slots \[\(4, 'error', 'V100 died: CUDA error'\)\]"):
        j.until_serving()
    board.close()


# ---------------------------------------------------------------------------------------------------------------------------------------
# 2. construct_rank: the join begins as soon as the exchange + tier map stand, ends before the host runtime / the graph attach
# ---------------------------------------------------------------------------------------------------------------------------------------
def test_construct_rank_orders_the_join_before_the_host_and_the_attach():
    src = inspect.getsource(fc.construct_rank)
    i_ex = src.index("ex = FormhpExchangeV2(make_transport(rank)")
    i_tmap = src.index('tmap = boot.tier_map("cuda" if use_cuda else "cpu")')
    i_join = src.index("external_join(ex, tmap,")
    i_until = src.index(".until_serving()")
    i_host = src.index("host_with_graph_or_eager(")
    i_attach = src.index("attach_graph_runtime(")
    i_eager = src.index("parts.host = make_host(engine, None)")
    i_agree = src.index("boot_agreement(parts.declaration, gather)")
    assert i_ex < i_tmap < i_join < i_until < i_host < i_attach < i_agree
    assert i_until < i_eager  # the eager host too: routes before any window
    cfm = inspect.getsource(fc.construct_for_model_runner)
    assert cfm.index("open_early_board(") < cfm.index("construct_rank(") and "external_join=_ext_join" in cfm
    assert "_fdt.fail_early_board(" in cfm


def test_construct_rank_runs_the_join_on_the_host_before_construct_host(monkeypatch):
    """Three thread-ranks (the WP11b harness): the host's ``external_join`` is called with the exchange + the tier map the runtime gets,
    ``until_serving`` before ``construct_host``; the peers never call it."""
    k = pytest.importorskip("flliper.srt.layers.moe.formhp_cpu_nvfp4_avx2")
    if not k.cpu_has_avx2():
        pytest.skip("needs avx2/fma/f16c for the CPU tier engine")
    import test_formhp_construct_rank_wp11b as wp
    from flliper.srt.formhp_placement import TIER_HOST, TIER_PEER1, TIER_PEER2
    from flliper.srt.layers.moe.formhp_transport import make_exchange_transport

    tmp = __import__("tempfile").mkdtemp()
    boot = wp.nv.make_boot(__import__("pathlib").Path(tmp))
    src = wp.nv.SyntheticNvfp4Source()
    gpu = {t: fc.MarlinArenas(fc.build_marlin_arenas(src, boot.tables, t)) for t in (TIER_HOST, TIER_PEER1, TIER_PEER2)}
    cpu = fc.build_cpu_arenas(src, boot.tables)
    events = []
    real_host = fc.construct_host

    def rec_host(*a, **kw):
        events.append("construct_host")
        return real_host(*a, **kw)

    monkeypatch.setattr(fc, "construct_host", rec_host)

    class _J:
        def until_serving(self):
            events.append("until_serving")

    seen = {}

    def ext_join(ex, tmap, **kw):
        events.append("begin")
        seen.update(ex=ex, tmap=tmap, **kw)
        return _J()

    fabric = InProcessFabric()
    gather = wp.ThreadGather()
    roles = ("host", "peer1", "peer2")
    tier = {"host": TIER_HOST, "peer1": TIER_PEER1, "peer2": TIER_PEER2}
    parts, errors = {}, {}

    def go(rank):
        role = roles[rank]
        try:
            cpu_priv = None
            if role == "host":
                cpu_priv = {l: [k.ExpertGGML(e.gu.clone(), e.down.clone(), e.sg, e.su, e.sd) for e in v] for l, v in cpu.items()}
            parts[rank] = fc.construct_rank(
                role, boot, wp.fake_moe_blocks(gpu[tier[role]]), make_transport=lambda r: make_exchange_transport("fabric", r, fabric=fabric),
                gather=gather.for_rank(rank), cpu_arenas=cpu_priv, sub_chunk_rows=8, max_decode_rows=4, deadline_s=20.0, door_rows=4,
                swaps=True, external_join=ext_join)
        except BaseException as exc:  # noqa: BLE001
            errors[rank] = exc
            try:
                gather.barrier.abort()
            except Exception:  # noqa: BLE001
                pass

    th = [threading.Thread(target=go, args=(r,)) for r in range(3)]
    for x in th:
        x.start()
    for x in th:
        x.join(90)
    assert not errors, errors
    assert events[:3] == ["begin", "until_serving", "construct_host"] and events.count("begin") == 1
    assert seen["ex"] is parts[0].exchange and seen["tmap"] is parts[0].tier_map
    assert seen["deadline_s"] == 20.0 and seen["max_cells"] == fc.DEFAULT_MAX_CELLS
    for p in parts.values():
        p.close() if hasattr(p, "close") else None


# ---------------------------------------------------------------------------------------------------------------------------------------
# 3. the board order: no faked heartbeat before the join, ERROR on a failed host, silence on a dead one (the peer's own check)
# ---------------------------------------------------------------------------------------------------------------------------------------
def _handshake(shm, board, host_timeout_s):
    hs = {"boot_id": "b1", "board": {"path": board.path, "world": int(board.world)}, "geometry": {"host_rank": 0},
          "host_timeout_s": float(host_timeout_s)}
    vh.write_json_atomic(vh.handshake_path(shm, 3), hs)
    return vh.handshake_path(shm, 3)


def test_the_early_board_shows_a_live_host_only_while_it_leads_the_join(env):
    shm = str(env)
    board = fd.open_early_board(_Rv(), 3, external=2, directory=shm)
    hp = vh.handshake_path(shm, 3)
    # opened + registered: BOOT, one beat, NO heartbeat thread -- and no handshake, so the V100 waits
    assert board.state(0) == fd.STATE_BOOT and fd.early_heartbeat() is None
    seq0 = board.beat_seq(0)
    time.sleep(0.35)
    assert board.beat_seq(0) == seq0  # nothing beats before the host leads the join
    assert P._fresh_handshake(hp, shm, 3) is None
    # the host leads the join: heartbeat first, then the handshake -> fresh
    hb = fd.start_early_heartbeat(0.05)
    _handshake(shm, board, host_timeout_s=0.5)
    time.sleep(0.2)
    assert board.beat_seq(0) > seq0 + 1
    got = P._fresh_handshake(hp, shm, 3)
    assert isinstance(got, dict) and got["boot_id"] == "b1"
    # the host's construction fails: ERROR on its slot, the heartbeat stops -> stale for the V100
    assert fd.fail_early_board("host construction failed: RuntimeError: boom")
    assert not hb._t.is_alive() and board.state(0) == fd.STATE_ERROR
    why = P._fresh_handshake(hp, shm, 3)
    assert isinstance(why, str) and "host state=error" in why and "boom" in why
    board.unlink()
    board.close()


def test_a_host_that_dies_silently_makes_the_handshake_stale(env):
    shm = str(env)
    board = fd.open_early_board(_Rv(), 3, external=2, directory=shm)
    hb = fd.start_early_heartbeat(0.05)
    hp = _handshake(shm, board, host_timeout_s=0.3)
    assert isinstance(P._fresh_handshake(hp, shm, 3), dict)
    hb._stop.set()  # the process dies: the daemon thread stops beating, nobody writes the state
    hb._t.join(1.0)
    time.sleep(0.5)
    why = P._fresh_handshake(hp, shm, 3)
    assert isinstance(why, str) and "heartbeat silent" in why
    board.unlink()
    board.close()


def test_begin_early_join_starts_the_heartbeat_before_the_handshakes(env, monkeypatch):
    shm = str(env)
    boot = vc._boot()
    geo, _fab, ex, board, stubs = vc._world(shm, boot)
    order = []
    real_write = vh.write_handshake
    monkeypatch.setattr(vh, "write_handshake", lambda d, hs: (order.append(("handshake", hs["rank"])), real_write(d, hs))[1])
    monkeypatch.setenv("FLLIPER_FORMHP_V100_PEER_WINDOW", "shm")
    j = vh.begin_early_join(board, ex[0], boot.tier_map("cpu"), boot=boot, server_args=None, deadline_s=20.0,
                            max_cells=vh.boot_max_cells(), start_heartbeat=lambda: order.append("heartbeat"))
    assert order == ["heartbeat", ("handshake", 3), ("handshake", 4)]
    with pytest.raises(vh.V100JoinError, match="under way already"):
        vh.begin_early_join(board, ex[0], boot.tier_map("cpu"), boot=boot, start_heartbeat=lambda: None)
    j.until_serving()
    j.complete()
    board.close()


# ---------------------------------------------------------------------------------------------------------------------------------------
# 4. the detach takes the early board (no second board, no second heartbeat); a refused detach with external partners is named
# ---------------------------------------------------------------------------------------------------------------------------------------
def test_the_detach_takes_the_early_board(env):
    shm = str(env)
    early = fd.open_early_board(_Rv(), 3, external=2, directory=shm)
    opener = fd._early_board_opener(early)
    verdict, board = fd.run_detach_agreement(_RvDetach(), "host", requested=True, draft=None, board_opener=opener)
    assert board is early and verdict.board_path == early.path and board.state(0) == fd.STATE_BOOT
    with pytest.raises(fd.FormhpDetachError, match="early detach board .* asks for 3 \\+ 1"):
        opener(_Rv(), 3, external=1)
    src = inspect.getsource(fd.detach_after_scheduler_init)
    assert "_early_board_opener(_early)" in src and "early_heartbeat()" in src and "_ej.complete()" in src
    assert "join_from_env" not in src  # no second join in the detach
    early.unlink()
    early.close()


class _RvDetach(_Rv):
    world = 3

    def gather(self, obj):
        peer = lambda r: {"rank": r, "role": f"peer{r}", "requested": True, "pid": 1, "draft_head": None, "board_path": ""}
        return [dict(obj, draft_head={"ok": True}), peer(1), peer(2)]


def test_no_external_partner_no_early_board(env, monkeypatch):
    monkeypatch.delenv(topo.EXTERNAL_PEERS_ENV)
    assert topo.external_peers() == 0 and fd.early_board() is None
    board = fd.open_board(_Rv(), 3, directory=str(env))
    assert vh.begin_early_join(board, None, None) is None  # a board without external slots: no join, nothing started
    assert fd.early_heartbeat() is None
    board.close()


# ---------------------------------------------------------------------------------------------------------------------------------------
# 5. formhp-v100-room-1106: the reserve exists BEFORE the handshakes, rides in them per seat, and the cascade wires the very same one
# ---------------------------------------------------------------------------------------------------------------------------------------
def test_the_reserve_is_computed_before_the_handshake_and_is_the_one_the_cascade_wires(monkeypatch):
    import types

    import test_formhp_v100_room_1106 as rm
    from flliper.srt import formhp_plan
    from flliper.srt import formhp_tier_cost as tc

    monkeypatch.setenv("FLLIPER_FORMHP_EXTERNAL_PEERS", "2")
    monkeypatch.delenv("FLLIPER_FORMHP_V100_SPARE_SLOTS", raising=False)
    monkeypatch.setattr(tc, "plan_lend_peak_mib", lambda m, c, e=None: (64.0, 3, "peak 64 MiB of n=3 (test)"))
    monkeypatch.setattr(formhp_plan, "expert_layer_bytes", lambda *a, **k: 1 << 20)
    monkeypatch.setattr(rm.vr, "vram_fit", lambda asg, mib: (lambda r: r <= 10))
    cards = (topo.PeerCard(name="3080a", link_gbs=20.0), topo.PeerCard(name="3080b", link_gbs=20.0),
             topo.PeerCard(name="v100a", kernel=topo.KERNEL_SM70_NVFP4_FP16, act_dtype="fp16", link_gbs=11.1, vram_mib=16160),
             topo.PeerCard(name="v100b", kernel=topo.KERNEL_SM70_NVFP4_FP16, act_dtype="fp16", link_gbs=3.3, vram_mib=16160,
                           prefill=True, prefill_rows="compact"))
    d = rm._driver()
    boot = types.SimpleNamespace(inputs=types.SimpleNamespace(model_dir="/m", budgets_mib=(32000, 20000, 20000, 16160, 16160)),
                                 prefill_mirror_experts={})
    # the boot map the cascade mirrors (mirror_tables(tmap)) == executor.tables at wiring time
    monkeypatch.setattr(fc, "mirror_tables", lambda tmap: tmap)
    res = fc.v100_room_reserve(boot, d.executor.tables, cards)
    assert res and res[0] == {2: 10, 3: 10}
    ex = types.SimpleNamespace(tables=d.executor.tables, cfg=types.SimpleNamespace(tier_class=(0, 1, 1, 2, 1, 1)))
    rt = types.SimpleNamespace()
    calls = []
    monkeypatch.setattr(fc, "_v100_boot_reserve", lambda *a, **k: calls.append(1) or (_ for _ in ()).throw(AssertionError("recomputed")))
    fc._wire_v100_room(d, ex, rt, boot, cards, fc.external_swap_seats(cards), reserve=res)
    assert rt.v100_spare_by_seat == res[0] and not calls  # the same reserve, not a second computation
    rt2 = types.SimpleNamespace()
    fc._wire_v100_room(rm._driver(), ex, rt2, boot, cards, fc.external_swap_seats(cards), reserve=False)
    assert not hasattr(rt2, "v100_spare_by_seat")  # the handshakes carried none -> none wired
    # construct_rank: the reserve before the handshake, the same object into construct_host
    src = inspect.getsource(fc.construct_rank)
    assert src.index("v100_room_reserve(boot, tmap, _pcards)") < src.index("external_join(ex, tmap,") < src.index("host_with_graph_or_eager(")
    assert "spare_by_seat=(dict(v100_reserve[0]) if v100_reserve else None)" in src and "v100_reserve=v100_reserve," in src


def test_the_handshake_carries_the_reserve_per_seat(env, monkeypatch):
    shm = str(env)
    monkeypatch.setenv(topo.PEER_CARDS_ENV, vc.CARDS.replace("prefill=1,swaps=0", "prefill=1,swaps=1"))
    boot = vc._boot()
    geo, _fab, ex, board, stubs = vc._world(shm, boot)
    mb = SimpleNamespace(path=os.path.join(shm, "mailbox.shm"), n_seats=4, codec=SimpleNamespace(nbytes=4096),
                         tensor=torch.zeros(8192, dtype=torch.uint8), slots=2, stride=4096)
    cards = topo.peer_cards_from_env(4)[2:]
    assert cards[0].swaps and not cards[1].swaps
    j = vh.ExternalJoin(ex[0], board, boot.tier_map("cpu"), (3, 4), cards, shm_dir=shm, boot_id="ej", max_cells=vh.boot_max_cells(),
                        model_dir="/m", peer_window_kind="shm", timeout_s=20.0, swap_mailbox=mb, spare_by_seat={2: 7, 3: 9})
    j.write_handshakes()
    hs3 = json.load(open(vh.handshake_path(shm, 3)))
    hs4 = json.load(open(vh.handshake_path(shm, 4)))
    assert hs3["swap"]["spare_per_layer"] == 7 and hs3["swap"]["seat"] == 2 and "swap" not in hs4
    j.until_serving()
    j.complete()
    board.close()
