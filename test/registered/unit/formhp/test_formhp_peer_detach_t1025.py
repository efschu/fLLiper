"""formhp-t: Form B peer detach -- peers serve the exchange, the host scheduler is a world of one.

CPU only (CUDA_VISIBLE_DEVICES=""). What is pinned here:
  * the detach agreement: pure verdict, identical on every rank; mixed requests and a sharded draft head are
    refused BY NAME on EVERY rank (threads and real processes: the world stays in lockstep after a refusal);
  * the draft-head seam (FLLIPER_FORMHP_DRAFT_HEAD auto/host/sharded, the draft-worker declaration attribute);
  * the board (create/map/unlink, beats, states, reasons, shutdown record) and the liveness verdicts;
  * a REAL tiny Form B world (construct_in_process) whose peers run ``serve_detached_peer`` instead of a
    scheduler: decode + prefill windows stay exact vs the dense reference, host shutdown ends the peers, a peer
    that dies mid-round makes the host's window fail with FormhpPeerGone naming the rank within milliseconds
    (not the 10 s deadline);
  * real processes on a gloo world: real GroupCoordinator twin + in-place collapse (world_size 1, identity
    all_reduce, one-element all_gather_object), the torch.distributed guard (old group / WORLD -> named
    FormhpDetachedCollective), shutdown propagation, host death -> peers exit, peer SIGKILL / peer error ->
    the host names the rank;
  * the host TP=1 path skips: after the rebind the request broadcast, the HiCache all_reduce, the DFlash solo
    hidden/selector/draft-block broadcasts and SpecTpSync are NOT reached (and each test bites before the
    rebind);
  * the scheduler seam text (detach after Scheduler(), init info, peer serve, host_exit) and the launcher
    default.
"""

from __future__ import annotations

import dataclasses
import json
import os
import socket
import threading
import time
from types import SimpleNamespace

import pytest
import torch

import formhp_detach_proc_kit as pkit
import formhp_wp11_kit as kit
from flliper.srt import formhp_detach as d
from flliper.srt import formhp_worker_forward as fw
from flliper.srt.distributed.parallel_state_wrapper import ParallelState
from flliper.srt.layers.moe.formhp_exchange import FormhpPeerGone
from flliper.srt.layers.moe.formhp_transport import ThreadRendezvous
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=90, suite="base-a-test-cpu")

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))


# ----------------------------------------------------------------------------- helpers
def _decl(rank, role, req=True, ok=True, mods=()):
    dh = None
    if role == "host":
        dh = d.DraftHeadStatus(ok, "auto", "test", tuple(mods))
    return d.detach_declaration(rank, role, req, dh)


def _threads(fn, n=3, timeout=30.0):
    out, errs = [None] * n, [None] * n

    def run(r):
        try:
            out[r] = fn(r)
        except BaseException as exc:  # noqa: BLE001
            errs[r] = exc

    ts = [threading.Thread(target=run, args=(r,), daemon=True) for r in range(n)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(timeout)
        assert not t.is_alive(), "a rank hung"
    return out, errs


class _Shard:
    def __init__(self, start, end):
        self.org_vocab_start_index, self.org_vocab_end_index = start, end
        self.num_org_elements = end - start


class _VocabMod(torch.nn.Module):
    def __init__(self, tp, start, end, org):
        super().__init__()
        self.tp_size, self.org_vocab_size, self.shard_indices = tp, org, _Shard(start, end)


# ----------------------------------------------------------------------------- agreement (pure)
def test_verdict_is_a_pure_function_and_refusals_are_named():
    decls = [_decl(0, "host"), _decl(1, "peer1"), _decl(2, "peer2")]
    v = d.decide_detach(decls)
    assert v.detach and v.host_rank == 0 and v.peers == (1, 2)
    assert d.decide_detach(list(reversed(decls))) == v  # order of arrival does not matter
    off = d.decide_detach([_decl(0, "host", req=False), _decl(1, "peer1", req=False), _decl(2, "peer2", req=False)])
    assert not off.detach and "PEER_DETACH=0" in off.reason
    with pytest.raises(d.FormhpDetachRefused, match="differs between ranks"):
        d.decide_detach([_decl(0, "host"), _decl(1, "peer1"), _decl(2, "peer2", req=False)])
    with pytest.raises(d.FormhpDetachRefused, match=r"FORMHP-DETACH REFUSED.*not host-complete.*lm_head \(tp_size=3"):
        d.decide_detach([_decl(0, "host", ok=False, mods=("target.lm_head (tp_size=3, vocab rows [0,5) of 15)",)),
                         _decl(1, "peer1"), _decl(2, "peer2")])
    with pytest.raises(d.FormhpDetachRefused, match="exactly one host"):
        d.decide_detach([_decl(0, "peer0"), _decl(1, "peer1"), _decl(2, "peer2")])


def test_draft_head_seam(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP", "1")  # formhp_heads.vocab_is_unsharded: host-only heads default ON
    full = SimpleNamespace(lm_head=_VocabMod(1, 0, 15, 15), model=SimpleNamespace(embed_tokens=_VocabMod(1, 0, 15, 15)))
    shard = SimpleNamespace(lm_head=_VocabMod(3, 5, 10, 15), model=SimpleNamespace(embed_tokens=_VocabMod(1, 0, 15, 15)))
    draft = SimpleNamespace(draft_model=torch.nn.Sequential(torch.nn.Linear(2, 2)))
    assert d.draft_head_status(full, draft, mode="auto").ok
    st = d.draft_head_status(shard, draft, mode="auto")
    assert not st.ok and st.sharded == ("target.lm_head (tp_size=3, vocab rows [5,10) of 15)",)
    # a vocab-parallel module INSIDE the draft model is found too
    draft_sharded = SimpleNamespace(draft_model=torch.nn.ModuleDict({"head": _VocabMod(3, 0, 5, 15)}))
    st2 = d.draft_head_status(full, draft_sharded, mode="auto")
    assert not st2.ok and st2.sharded[0].startswith("draft_model.head")
    assert d.draft_head_status(shard, draft, mode="host").ok  # branch u declares itself by env
    declared = SimpleNamespace(draft_model=None, formhp_draft_head="host_full_vocab")
    assert d.draft_head_status(shard, declared, mode="auto").ok  # ... or by attribute
    assert not d.draft_head_status(full, draft, mode="sharded").ok
    assert d.draft_head_status(full, None, mode="auto").reason == "no speculative draft worker"
    # formhp-u's process-state predicate gates auto first (its False = the DFlash solo worker's sharded branch)
    from flliper.srt import formhp_heads

    monkeypatch.setattr(formhp_heads, "vocab_is_unsharded", lambda: False)
    st3 = d.draft_head_status(full, draft, mode="auto")
    assert not st3.ok and "vocab_is_unsharded() is False" in st3.reason
    monkeypatch.setattr(formhp_heads, "vocab_is_unsharded", lambda: True)
    assert d.draft_head_status(full, draft, mode="auto").ok
    monkeypatch.setenv("FLLIPER_FORMHP_DRAFT_HEAD", "bogus")
    with pytest.raises(d.FormhpDetachRefused, match="bogus"):
        d.draft_head_mode()


def test_env_defaults_on_under_formhp(monkeypatch):
    for k in ("FLLIPER_FORMHP_PEER_DETACH", "FLLIPER_FORMHP_DRAFT_HEAD"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    assert d.detach_requested() and d.draft_head_mode() == "auto"
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_DETACH", "0")
    assert not d.detach_requested()
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_DETACH", "1")
    monkeypatch.setenv("FLLIPER_FORMHP", "0")
    assert not d.detach_requested()  # inert without --formhp
    from flliper.srt.pdflip import formhp_launch as fl

    assert fl.FORMHP_ENV_DEFAULTS["FLLIPER_FORMHP_PEER_DETACH"] == "1"
    assert any(m == "flliper.srt.formhp_detach" for m, _ in fl.RUNTIME_MODULES)


def test_launcher_line_and_group_env_carry_detach():
    """The dry-run expectation: FORMHP-LAUNCH names peer_detach, group D's env carries the switch, --env-d wins."""
    import shlex

    from flliper.srt.pdflip import formhp_launch as fl

    words = shlex.join(fl.drafter_words(fl.FormHpOptions()))
    base = dict(formhp=True, teardown=False, extra_d=words, dual_layout=False, dual_share=False,
                formhp_drafter="dflash2", formhp_dense_quant="fp8", formhp_head_quant="fp8", formhp_kld_report="on",
                formhp_heat_prior="", model_path="")

    def run(env_d):
        ns = SimpleNamespace(**base, env_d=env_d)
        try:
            return ns, fl.apply_formhp(ns, ["--formhp"], {})
        except AttributeError as exc:  # the parsed namespace of this tree has more fields
            pytest.skip(f"namespace field missing for apply_formhp: {exc}")

    ns, line = run("")
    assert "peer_detach=on" in line and fl.parse_env_spec(ns.env_d)["FLLIPER_FORMHP_PEER_DETACH"] == "1"
    ns2, line2 = run("FLLIPER_FORMHP_PEER_DETACH=0")
    assert "peer_detach=off" in line2 and fl.parse_env_spec(ns2.env_d)["FLLIPER_FORMHP_PEER_DETACH"] == "0"


# ----------------------------------------------------------------------------- handshake (threads)
def test_handshake_threads_detach_board_unlinked(tmp_path):
    rvs = ThreadRendezvous.make(3)

    def rank(r):
        draft = d.DraftHeadStatus(True, "auto", "ok") if r == 0 else None
        return d.run_detach_agreement(
            rvs[r], "host" if r == 0 else f"peer{r}", requested=True, draft=draft,
            board_opener=lambda rv, w: d.open_board(rv, w, directory=str(tmp_path)))

    out, errs = _threads(rank)
    assert errs == [None] * 3, errs
    verdicts = [o[0] for o in out]
    assert len({(v.detach, v.host_rank, v.peers) for v in verdicts}) == 1 and verdicts[0].detach
    boards = [o[1] for o in out]
    assert not os.listdir(tmp_path), "the board file must be unlinked once every rank mapped it"
    for r in range(3):
        assert boards[0].state(r) == d.STATE_BOOT and boards[0].pid(r) == os.getpid()
    boards[2].set_state(2, d.STATE_ERROR, "peer2 boom")
    assert boards[0].state(2) == d.STATE_ERROR and boards[0].reason(2) == "peer2 boom"  # one shared page
    assert not boards[1].shutdown_requested()
    boards[0].request_shutdown()
    assert boards[1].shutdown_requested() and boards[2].shutdown_requested()


@pytest.mark.parametrize("case", ["mixed", "sharded"])
def test_handshake_threads_refusal_on_every_rank(case, tmp_path):
    rvs = ThreadRendezvous.make(3)

    def rank(r):
        req = not (case == "mixed" and r == 1)
        draft = d.DraftHeadStatus(case != "sharded", "auto", "x", () if case != "sharded" else ("m",)) if r == 0 else None
        return d.run_detach_agreement(rvs[r], "host" if r == 0 else f"peer{r}", requested=req, draft=draft,
                                      board_opener=lambda rv, w: d.open_board(rv, w, directory=str(tmp_path)))

    _out, errs = _threads(rank)
    assert all(isinstance(e, d.FormhpDetachRefused) for e in errs), errs
    assert len({str(e) for e in errs}) == 1  # the same refusal text on every rank
    assert not os.listdir(tmp_path)  # refused before any board


def test_liveness_verdicts(tmp_path):
    rvs = ThreadRendezvous.make(3)
    out, errs = _threads(lambda r: d.open_board(rvs[r], 3, directory=str(tmp_path)))
    b = out[0]
    for r in range(3):
        b.register(r)
    alive = {os.getpid(): True}
    mon = d.PeerHealthMonitor(b, (1, 2), stale_s=0.05, interval_s=0.0, alive=lambda pid: alive.get(pid, False))
    assert mon.poll() == {}
    b.set_state(1, d.STATE_ERROR, "RuntimeError: x")
    time.sleep(0.12)
    got = mon.poll()
    assert "state=error (RuntimeError: x)" in got[1]
    assert 2 not in got  # first stale read only
    got = mon.poll()
    assert "heartbeat silent" in got[2]
    # pid gone
    b2 = out[1]
    b2.register(2, pid=999_999_999)
    mon2 = d.PeerHealthMonitor(b2, (2,), stale_s=60, interval_s=0.0)
    assert "pid 999999999 is gone" in mon2.poll()[2]
    # the peer's stop predicate
    b.register(0)
    stop = d.peer_stop_predicate(b, 0, host_timeout_s=60, pid_every_s=0.0)
    assert stop() is None
    b.set_state(0, d.STATE_EXITED, "bye")
    assert stop() == "host state=exited (bye)"
    b.set_state(0, d.STATE_SERVING)
    b.request_shutdown()
    assert stop() == "host requested shutdown"


def test_zombie_counts_as_dead():
    import multiprocessing as mp

    p = mp.get_context("fork").Process(target=lambda: os._exit(0))
    p.start()
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and d.pid_alive(p.pid):
        time.sleep(0.01)
    assert not d.pid_alive(p.pid)  # exited, not reaped yet (zombie) -> dead
    p.join()
    assert d.pid_alive(os.getpid())


# ----------------------------------------------------------------------------- real tiny Form B world, detached peers
@pytest.fixture
def detached_world(tmp_path, monkeypatch):
    from test_formhp_construct_wp11b import World  # the WP11b CPU world (real solver, real runtimes)

    from flliper.srt import formhp_construct as fc

    # World.__init__ ends with start_peers() (the scheduler-era peer threads): the detached peers replace them
    monkeypatch.setattr(fc.FormhpWorld, "start_peers", lambda self: None)
    made = []

    def make(**kw):
        w = World(tmp_path, **kw)
        if w.world.host.cpu_service is not None:
            w.world.host.cpu_service.start()  # the half of start_peers that stays: the CPU door poller
        rvs = ThreadRendezvous.make(3)
        boards, _ = _threads(lambda r: d.open_board(rvs[r], 3, directory=str(tmp_path)))
        for r in range(3):
            boards[r].register(r)
        w.boards = boards
        w.results, w.errors = {}, {}
        w.peer_threads = []
        for r in (1, 2):
            def run(r=r):
                try:
                    w.results[r] = d.serve_detached_peer(w.world.peers[r], boards[r], r, 0, host_timeout_s=30)
                except BaseException as exc:  # noqa: BLE001
                    w.errors[r] = exc

            t = threading.Thread(target=run, daemon=True, name=f"detached-peer-{r}")
            t.start()
            w.peer_threads.append(t)
        w.monitor = d.PeerHealthMonitor(boards[0], (1, 2), stale_s=5.0, interval_s=0.001)
        w.host.exchange.liveness = w.monitor.check
        made.append(w)
        return w

    yield make
    for w in made:
        w.boards[0].request_shutdown()
        for t in w.peer_threads:
            t.join(10.0)
        w.world.host.close()


def test_detached_peers_serve_exact_windows_and_exit_on_host_shutdown(detached_world):
    w = detached_world()
    with fw.CollectiveTrace(forbid=True).active():
        for _ in range(3):
            w.forward(T=2)  # decode windows
        w.forward(T=13)  # a prefill pass: 2 sub-chunks of 8
    assert w.boards[0].state(1) == d.STATE_SERVING == w.boards[0].state(2)
    assert w.world.peers[1].rounds_served == 4 == w.world.peers[2].rounds_served
    w.boards[0].request_shutdown()
    w.boards[0].set_state(0, d.STATE_EXITED, "test host done")
    for t in w.peer_threads:
        t.join(10.0)
        assert not t.is_alive()
    assert w.results == {1: "host requested shutdown", 2: "host requested shutdown"} and not w.errors
    assert w.boards[0].state(1) == d.STATE_EXITED == w.boards[0].state(2)


def test_peer_death_mid_round_is_named_by_the_host_fast(detached_world):
    w = detached_world(deadline_s=10.0)
    w.forward(T=2)
    peer2 = w.world.peers[2]
    real = peer2.experts
    calls = {"n": 0}

    def dying(layer, h, slots, weights):
        calls["n"] += 1
        if layer == 2:
            raise RuntimeError("Marlin tier call failed (injected)")
        return real(layer, h, slots, weights)

    peer2.experts = dying
    t0 = time.monotonic()
    with pytest.raises(FormhpPeerGone, match=r"rank 2 is gone \(state=error \(RuntimeError: Marlin tier call failed"):
        w.forward(T=2, check=False)
    assert time.monotonic() - t0 < 5.0, "named long before the 10 s deadline"
    w.peer_threads[1].join(5.0)
    assert isinstance(w.errors.get(2), RuntimeError)
    assert w.boards[0].state(2) == d.STATE_ERROR


# ----------------------------------------------------------------------------- real processes on a gloo world
def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _run_procs(scenario, tmp_path, timeout=120.0):
    import multiprocessing as mp

    ctx = mp.get_context("spawn")
    out = tmp_path / "out"
    shm = tmp_path / "shm"
    out.mkdir()
    shm.mkdir()
    port = _free_port()
    procs = [ctx.Process(target=pkit.rank_main, args=(r, 3, port, scenario, str(out), str(shm))) for r in range(3)]
    for p in procs:
        p.start()
    deadline = time.monotonic() + timeout
    for p in procs:
        p.join(max(1.0, deadline - time.monotonic()))
    alive = [p.pid for p in procs if p.is_alive()]
    for p in procs:
        if p.is_alive():
            p.kill()
            p.join(5)
    assert not alive, f"{scenario}: rank processes hung: {alive}"
    res = {}
    for r in range(3):
        f = out / f"rank{r}.json"
        if f.exists():
            res[r] = json.loads(f.read_text())
            assert "exception" not in res[r], res[r]["exception"]
    assert not os.listdir(shm), "board file left in tmpfs"
    return res, [p.exitcode for p in procs]


def test_processes_shutdown_collapse_and_guard(tmp_path):
    res, codes = _run_procs("shutdown", tmp_path)
    h = res[0]
    assert h["tp_world_after"] == 1 and h["all_reduce_identity"] == [7.0, 7.0, 7.0]
    assert h["all_gather_object"] == [{"x": 1}] and h["twin_pg_all_reduce"] == [1.0, 1.0]
    assert "pre-detach multi-rank group" in h["guard"] and "formhp_detach_proc_kit.py" in h["guard"]
    assert "default WORLD group" in h["guard_world"]
    assert h["peer_states_serving"] == [d.STATE_SERVING, d.STATE_SERVING]
    assert h["peer_states_final"] == [d.STATE_EXITED, d.STATE_EXITED]
    assert res[1]["stop_reason"] == "host requested shutdown" == res[2]["stop_reason"]
    assert codes == [0, 0, 0]


def test_processes_host_death_ends_the_peers(tmp_path):
    res, codes = _run_procs("host_dies", tmp_path)
    for r in (1, 2):
        assert res[r]["stop_reason"].startswith("host pid") and res[r]["stop_reason"].endswith("is gone"), res[r]
        assert res[r]["served_s"] < 10.0


@pytest.mark.parametrize("scenario,needle", [("peer_killed", "is gone"), ("peer_error", "state=error (RuntimeError: fake peer")])
def test_processes_peer_death_named_by_host(scenario, needle, tmp_path):
    res, codes = _run_procs(scenario, tmp_path)
    h = res[0]
    assert [f[0] for f in h["failures"]] == [2] and needle in h["failures"][0][1]
    assert needle in h["check2"] and h["check1"] is None
    assert res[1]["stop_reason"] == "host requested shutdown"
    if scenario == "peer_error":
        assert "fake peer expert pass failed" in res[2]["peer_error"]


@pytest.mark.parametrize("scenario", ["mixed", "sharded"])
def test_processes_refusal_keeps_lockstep(scenario, tmp_path):
    res, codes = _run_procs(scenario, tmp_path)
    texts = {res[r]["refused"] for r in range(3)}
    assert len(texts) == 1 and all(res[r]["barrier_after_refusal"] for r in range(3))
    if scenario == "sharded":
        assert "FORMHP-DETACH REFUSED" in texts.pop()


# ----------------------------------------------------------------------------- host TP=1 path skips
class _Coord:
    """A GroupCoordinator stand-in with the identity fields the call sites read."""

    def __init__(self, world, rank=0):
        self.world_size, self.rank_in_group, self.ranks = world, rank, list(range(world))
        self.rank = rank
        self.cpu_group = object()
        self.device_group = object()


def _ps(n):
    return ParallelState(tp_rank=0, tp_size=n, pp_rank=0, pp_size=1, dp_rank=None, dp_size=1, attn_tp_rank=0,
                         attn_tp_size=n, attn_cp_rank=0, attn_cp_size=1, attn_dp_rank=0, attn_dp_size=1,
                         moe_ep_rank=0, moe_ep_size=1, moe_dp_rank=0, moe_dp_size=1, gpu_id=0)


def test_request_broadcast_not_reached_after_rebind():
    from flliper.srt.managers.scheduler_components.request_receiver import SchedulerRequestReceiver

    fn = SchedulerRequestReceiver._broadcast_reqs_across_ranks
    hits = []
    me = SimpleNamespace(server_args=SimpleNamespace(enable_dp_attention=False), ps=_ps(3), tp_group=_Coord(3),
                         tp_cpu_group=object(), _stamped_broadcast=lambda site, *a, **k: hits.append(site) or a[0])
    fn(me, ["req"])
    assert hits == ["request-broadcast/tp<-reqs"]  # bites: TP=3 broadcasts every loop iteration
    me.ps = d._replace_ps(me.ps)
    assert me.ps.tp_size == 1 and me.ps.attn_tp_size == 1 and me.ps.tp_rank == 0
    hits.clear()
    assert fn(me, ["req"]) == ["req"] and hits == []


def test_hicache_all_reduce_not_reached_after_rebind(monkeypatch):
    import torch.distributed as dist

    from flliper.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

    old_tp, old_attn = object(), object()
    twin = SimpleNamespace(cpu_group=object(), device_group=object())
    sizes = {id(old_tp): 3, id(old_attn): 3, id(twin.cpu_group): 1}
    calls = []
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: sizes[id(group)])
    monkeypatch.setattr(dist, "all_reduce", lambda t, op=None, group=None, async_op=False: calls.append(group) or None)
    tree = SimpleNamespace(attn_cp_group=None, attn_tp_group=old_attn, tp_group=old_tp, tp_world_size=3,
                           _wait_bounded=lambda work, label: None)
    UnifiedRadixCache._all_reduce_attn_groups(tree, torch.zeros(1), op=None)
    assert calls == [old_attn]  # bites
    sites = []
    d._scan_rebind(tree, "scheduler.tree_cache", {old_tp, old_attn}, set(), twin, sites)
    assert tree.tp_world_size == 1 and tree.tp_group is twin.cpu_group and tree.attn_tp_group is twin.cpu_group
    calls.clear()
    UnifiedRadixCache._all_reduce_attn_groups(tree, torch.zeros(1), op=None)
    assert calls == []
    assert any("tp_world_size: 3 -> 1" in s for s in sites)


@pytest.mark.parametrize("vocab_local", [False, True])
def test_dflash_solo_broadcasts_not_reached_after_collapse(monkeypatch, vocab_local):
    """vocab_local=False: the classic sharded solo (3 broadcasts per round at TP=3). vocab_local=True: formhp-u's
    host-only heads -- only the draft-block broadcast to the scheduler mirror is left, which detach removes."""
    from flliper.srt.speculative import dflash_worker_v2 as dw

    coord = _Coord(3)
    hits = []
    monkeypatch.setattr(dw, "get_tp_group", lambda: coord)
    monkeypatch.setattr(dw, "capture_safe_tp_broadcast", lambda g, tensors, src: hits.append(len(tensors)))
    monkeypatch.setattr(dw, "_is_all_greedy", lambda s: False)
    me = SimpleNamespace(_spec_solo_rank=0, _spec_solo_is_host=True, block_size=4, device="cpu",
                         selector=SimpleNamespace(top_k=2), _selector_sample=(torch.zeros(1, 3, 2, dtype=torch.int64),
                                                                              torch.zeros(1, 3, 2)),
                         _solo_hidden_dim=8, _solo_hs_dtype=torch.float32, _solo_hs_buf=None, _solo_hs_cap=0,
                         _solo_vocab_local=vocab_local)
    me._solo_hidden_broadcast_buf = lambda n: dw.DFlashWorkerV2._solo_hidden_broadcast_buf(me, n)
    W = dw.DFlashWorkerV2

    def one_round():
        W._solo_broadcast_draft_block(me, torch.zeros(1, 4, dtype=torch.int64))
        W._solo_broadcast_selector_sample(me, 1, object())
        W._solo_broadcast_draft_hidden(me, 3, torch.zeros(3, 8))

    one_round()
    assert hits == ([1] if vocab_local else [1, 2, 1])  # bites: what TP=3 still broadcasts per round
    # collapse: the SAME coordinator object becomes a world of one
    d.collapse_group(coord, _Coord(1))
    assert coord.world_size == 1 and coord._formhp_detached
    hits.clear()
    one_round()
    assert hits == []


def test_spec_tp_sync_rebuilt_and_scheduler_rebind():
    from flliper.srt.speculative.spec_tp_sync import SpecTpSync

    coord = _Coord(3)
    worker = SimpleNamespace(_tp_sync=SpecTpSync(coord))
    assert worker._tp_sync._sites  # bites: sites armed at TP=3
    old_cpu = coord.cpu_group
    twin = _Coord(1)
    d.collapse_group(coord, twin)

    @dataclasses.dataclass(frozen=True)
    class Comp:
        ps: object
        tp_group: object
        tp_cpu_group: object

    ctrl = SimpleNamespace(prefetch_sync_groups=[old_cpu], tp_group=old_cpu)
    tree = SimpleNamespace(tp_world_size=3, tp_group=old_cpu, cache_controller=ctrl)
    sched = SimpleNamespace(ps=_ps(3), tp_group=coord, tp_cpu_group=old_cpu, attn_tp_group=coord,
                            attn_tp_cpu_group=old_cpu, request_receiver=Comp(_ps(3), coord, old_cpu),
                            tree_cache=tree, tp_worker=SimpleNamespace(), draft_worker=worker)
    sites = d.rebind_host_scheduler(sched, twin, {old_cpu}, set())
    assert sched.ps.tp_size == 1 and sched.tp_cpu_group is twin.cpu_group and sched.attn_tp_cpu_group is twin.cpu_group
    assert sched.request_receiver.ps.tp_size == 1 and sched.request_receiver.tp_cpu_group is twin.cpu_group
    assert tree.tp_world_size == 1 and tree.tp_group is twin.cpu_group
    assert ctrl.prefetch_sync_groups == [] and ctrl.tp_group is twin.cpu_group
    assert worker._tp_sync._sites == frozenset()  # rebuilt over the collapsed coordinator
    assert any("SpecTpSync rebuilt" in s for s in sites)


def test_guard_blocks_old_and_unknown_multirank_groups_only():
    fake_dist = SimpleNamespace(group=SimpleNamespace(WORLD="WORLD"))
    sizes = {"old": 3, "own": 3, "twin": 1}
    fake_dist.get_world_size = lambda group=None: sizes[group]
    fake_dist.all_reduce = lambda t, op=None, group=None: "ran"
    fake_dist.broadcast_object_list = lambda objs, src=0, group=None: "ran"
    fake_dist.barrier = lambda group=None: "ran"
    g = d.DetachedCollectiveGuard(["old"], dist=fake_dist)
    g.poisoned_ids = {id("old")}
    g._is_pg = lambda obj: obj in sizes  # strings stand in for ProcessGroups here
    g.install()
    assert fake_dist.all_reduce(1, group="twin") == "ran"
    for grp, why in (("old", "pre-detach"), ("own", "3-rank group"), (None, "WORLD")):
        with pytest.raises(d.FormhpDetachedCollective, match=why):
            fake_dist.all_reduce(1, group=grp)
    with pytest.raises(d.FormhpDetachedCollective, match=r"test_formhp_peer_detach_t1025.py:\d+"):
        fake_dist.barrier()
    g.uninstall()
    assert fake_dist.barrier() == "ran"


# ----------------------------------------------------------------------------- seams (text pins)
def test_scheduler_seam_order():
    src = open(os.path.join(REPO, "python/flliper/srt/managers/scheduler.py")).read()
    i_sched = src.index("scheduler = Scheduler(\n            server_args,")
    i_det = src.index("_formhp_detach = detach_after_scheduler_init(scheduler)")
    i_info = src.index("pipe_writer.send(scheduler.get_init_info())")
    i_serve = src.index("_formhp_detach.serve()")
    i_loop = src.index("scheduler.run_event_loop()", i_serve)
    i_exit = src.index("_formhp_detach.host_exit(", i_loop)
    assert i_sched < i_det < i_info < i_serve < i_loop < i_exit
    assert "return" in src[i_serve:i_loop]  # the peer never reaches the event loop


def test_exchange_liveness_is_inert_by_default():
    from flliper.srt.layers.moe import formhp_exchange as fx

    src = open(fx.__file__).read()
    assert "self.liveness: Optional[Callable[[int], Optional[str]]] = None" in src


def test_collapse_set_includes_registry_only_coordinators(monkeypatch):
    import weakref

    class GC:
        def __init__(self, n, name):
            self.world_size, self.unique_name = n, name
            self.cpu_group, self.device_group = object(), object()

    tp, world, solo, hidden = GC(3, "tp:0"), GC(3, "world:0"), GC(1, "pp:0"), GC(3, "draft_tp:0")
    mod = SimpleNamespace(_TP=tp, _WORLD=world, _PP=solo, _ATTN_TP=tp,
                          _groups={g.unique_name: weakref.ref(g) for g in (tp, world, solo, hidden)})
    monkeypatch.setattr(d, "_coordinator_class", lambda: GC)
    got = d.multi_rank_coordinators(mod)
    # _ATTN_TP is the same object as _TP (listed once, under the first name), pp is 1-rank, draft_tp only in the registry
    assert len(got) == 3 and {id(v) for v in got.values()} == {id(tp), id(world), id(hidden)}
    assert "registry:draft_tp:0" in got
    twin = GC(1, "formhp_solo:0")
    names, old_cpu, old_dev = d.collapse_process_groups(got, twin)
    assert all(g.world_size == 1 and g.cpu_group is twin.cpu_group for g in (tp, world, hidden))
    assert tp.unique_name == "tp:0" and len(old_cpu) == 3 and len(old_dev) == 3
