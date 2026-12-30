# SPDX-License-Identifier: Apache-2.0
"""einecode-s5a-1110 step 2 + card profile: the V100 seat runs the SAME WorkerStageService as the 3080 (CPU, no CUDA).

Pinned: the card profile table (sm70 -> PinDriver / fp16 / graphs / 1Cat; sm86 / sm120 -> CudaDriver / bf16); ``install_seat`` registers ONE
WorkerStageService as the process's handler and installs the per-episode region config from the handshake geometry with the profile's region
driver (formhp_pf2b_boot.install_config); a deferred answer of the shared handler (a StageBuild) is acked by the peer at its completion with the
NACK text and detail; the peer imports the stage service and END2 from the tree and nothing else, and END2 / order are ONE instance in the process;
the serve loop's stage seam is guarded. Mutants: a path-loaded END2 (second instance) is red; a profile choosing the wrong driver is red.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

import ast
import inspect
import pathlib
import re
import sys
import threading
import time
import types

import pytest
import torch

from flliper.srt import formhp_card_profile as CP
from flliper.srt import formhp_pf2b_boot as BT
from flliper.srt import formhp_pf2b_end2 as E2
from flliper.srt import formhp_pf2b_epreg as EPR
from flliper.srt import formhp_pf2b_order as OR
from flliper.srt import formhp_pf2b_stagesvc as SS
from flliper.srt.layers.moe import formhp_v100_peer as VP

GEOM = dict(host_rank=0, peers=[1, 2, 3, 4], hidden_size=64, top_k=2, dtype_bytes=2, max_decode_rows=8, prefill_sub_chunk_rows=16, buffer_depth=2,
            layers_per_round=48, window_bytes=1 << 24, max_uses_per_window=64, prefill_partial_bytes=4, decode_partial_bytes=4, partial_slot_bytes=4)


@pytest.fixture(autouse=True)
def _reset():
    SS.reset_for_tests()
    BT.reset_for_tests()
    OR.reset_for_tests()
    yield
    SS.reset_for_tests()
    BT.reset_for_tests()
    OR.reset_for_tests()


# -- the card profile ----------------------------------------------------------------------------------------------------------------------------
def test_profile_table():
    assert CP.of_capability(7, 0) is CP.SM70 and CP.of_capability(8, 6) is CP.SM86 and CP.of_capability(8, 9) is CP.SM86
    assert CP.of_capability(9, 0) is CP.SM86 and CP.of_capability(12, 0) is CP.SM120
    with pytest.raises(ValueError, match="no card profile"):
        CP.of_capability(7, 5)
    with pytest.raises(ValueError, match="unknown card profile"):
        CP.by_name("sm99")
    p = CP.SM70
    assert (p.dtype_name, p.graph_required, p.kernel_lib, p.nvcc_arch, p.region_driver, p.arena_backend, p.pin_ioctls) == \
        ("float16", True, "1cat", "sm_70", "pin", "release", (240, 241))
    assert p.dtype() is torch.float16 and CP.SM86.dtype() is torch.bfloat16
    assert not CP.SM86.graph_required and CP.SM86.region_driver == "vmm" and CP.SM120.nvcc_arch == "sm_120"


def test_region_driver_follows_the_profile(monkeypatch):
    sentinel = object()
    monkeypatch.setattr(EPR, "CudaDriver", lambda: sentinel)
    q = lambda r: None  # noqa: E731
    d = CP.SM70.make_region_driver(q)
    assert isinstance(d, EPR.PinDriver) and d._quiet_fn is q
    assert CP.SM86.make_region_driver(q) is sentinel and CP.SM120.make_region_driver() is sentinel


def test_stage_builder_follows_the_profile():
    assert CP.SM86.stage_builder() is SS.build_real and CP.SM120.stage_builder() is SS.build_real
    b = CP.SM70.stage_builder()
    assert callable(b) and b is not SS.build_real


# -- install_seat --------------------------------------------------------------------------------------------------------------------------------
def test_install_seat_one_service_registered_and_the_region_config_from_the_handshake(monkeypatch):
    quiet_calls = []
    svc = SS.install_seat(rank=3, host_rank=0, device=torch.device("cpu"), profile=CP.SM70, geometry=dict(GEOM), bdfs={3: "0000:14:00.0"},
                          quiet=lambda r: quiet_calls.append(r))
    assert svc is SS.active() and svc.rank == 3 and svc.card == "v100a" and svc.tp_world == 3 and svc.host_rank == 0
    assert svc.profile is CP.SM70 and OR._PEER["handler"] == svc.handler
    cfg = BT.get()
    assert cfg.per_episode and cfg.rank == 3 and cfg.tp_world == 3 and cfg.host_rank == 0 and cfg.bdfs == {3: "0000:14:00.0"}
    assert tuple(cfg.ms.owners) == (0, 1, 2, 3, 4)              # the all-owner geometry: the V100 ranks are owners like the 3080s
    drv = cfg.driver()
    assert isinstance(drv, EPR.PinDriver) and drv is cfg.driver()   # one driver per process, the profile's
    assert drv.bdf(None) == "0000:14:00.0" and drv._quiet_fn is not None
    info = svc.reply_info()
    assert info["state"] == "listening" and info["profile"] == "sm70" and info["graph_required"] is True and "qsa" in info
    # the stage numbers: while the stage compute is refused (NO_STAGE_COMPUTE) the graph need is an explicit 0 WITH its reason -- never the seed
    assert info["stage_compute"] == 0 and info["stage_bytes"]["graph_need_mib"] == 0 and (info["stage_bytes"].get("graph_src", "") + info["stage_bytes"].get("graph_need_why", "")).startswith(("none", "not measured"))
    svc.stage_bytes = {"graph_need_mib": 123.5}                    # a compute part that measured its capture reports it as is
    assert svc.reply_info()["stage_bytes"]["graph_need_mib"] == 123.5


def test_install_seat_switch_off_is_none(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_STAGESVC", "0")
    assert SS.install_seat(rank=3, device=torch.device("cpu"), profile=CP.SM70, geometry=dict(GEOM)) is None
    assert SS.active() is None and BT.get() is None


def test_install_config_names_a_bad_geometry():
    bad = dict(GEOM)
    del bad["peers"]
    with pytest.raises(KeyError):
        BT.install_config(rank=3, tp_world=3, geometry=bad)
    assert BT.get() is None


def test_tp_world_of_follows_the_host_rank_table():
    assert SS.tp_world_of(3) == SS.tp_world_of(4) == 3


# -- the deferred answer through the peer ---------------------------------------------------------------------------------------------------------
class _Peer:
    def __init__(self, ss):
        self._ss, self.stage_svc, self.n_applied, self._inflight = ss, object(), 0, None
        self.acks, self.done = [], []
        self.fin = threading.Event()

    def _ack(self, seq, fp, msg, nack=None):
        self.acks.append((msg, nack))

    def _stage_done(self, h, t):
        self.done.append(h)
        self.fin.set()


def _fake_ss(res):
    # detached_round_async: the B1 seam of the seat's round loop (beside-itself pass start); detached_round stays for the 3080-shaped double
    return types.SimpleNamespace(peer_apply=lambda cells, job: res, detached_round=lambda rt: None, detached_round_async=lambda rt: None)


def test_a_deferred_nack_reaches_the_peers_ack_with_text_and_detail():
    sb = OR.StageBuild()
    p = _Peer(_fake_ss(sb))
    assert VP.V100Peer._apply_stage(p, 7, b"fp", None, OR.job_word(OR.OP_LEND, 5)) == 1
    assert p._inflight is not None and p._inflight[0] == 7 and p.n_applied == 1 and not p.done     # in flight, nothing acked yet
    sb.finish("lend: PinError x", detail=(1, 2, 3, 4))
    assert p.fin.wait(5.0)
    h = p.done[0]
    assert h.kind == "STAGE" and h.nack == "lend: PinError x" and tuple(h.nack_detail) == (1, 2, 3, 4) and h.done.is_set()


def test_a_deferred_ack_has_no_nack():
    sb = OR.StageBuild()
    p = _Peer(_fake_ss(sb))
    VP.V100Peer._apply_stage(p, 8, b"fp", None, OR.job_word(OR.OP_ARM, 5))
    sb.finish()
    assert p.fin.wait(5.0) and p.done[0].nack is None


def test_an_immediate_answer_acks_or_nacks_at_once():
    p = _Peer(_fake_ss(None))
    VP.V100Peer._apply_stage(p, 1, b"fp", None, OR.job_word(OR.OP_GO, 5))
    assert p.acks[-1][1] is None and p._inflight is None and p.n_applied == 0
    p = _Peer(_fake_ss("refused for a reason"))
    VP.V100Peer._apply_stage(p, 2, b"fp", None, OR.job_word(OR.OP_ARM, 5))
    assert p.acks[-1][1] is not None and "refused for a reason" in p.acks[-1][0] and p._inflight is None


# -- one instance, no V100 switch --------------------------------------------------------------------------------------------------------------
def test_end2_is_one_instance_in_the_hull(monkeypatch):
    assert VP.load_end2_lib() is E2 and "formhp_pf2b_end2_v100stage" not in sys.modules


def test_the_peer_has_no_path_load_of_end2_a_second_instance_cannot_come_back():
    """einecode S2: the emergency path (END2 loaded by file path = a second module object with its own registered page) is deleted -- the only way to END2 is the
    tree's import. A mutant that restores a path load is red here."""
    src = inspect.getsource(VP.load_end2_lib)
    assert "spec_from_file_location" not in src and "import_module" in src and not hasattr(VP, "END2_PY")


def test_the_peer_imports_the_tree_only_where_the_one_list_allows():
    """The peer-import pins are ONE list (test_formhp_nocpu_1108.PEER_TREE_MODULES): the exact set, the stage service and END2 among them."""
    import os

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import test_formhp_nocpu_1108 as nc

    got = nc.peer_tree_modules(VP.__file__)
    assert got == nc.PEER_TREE_MODULES, (sorted(set(got) - set(nc.PEER_TREE_MODULES)), sorted(set(nc.PEER_TREE_MODULES) - set(got)))
    assert "flliper.srt.formhp_pf2b_stagesvc" in got and "flliper.srt.formhp_pf2b_end2" in got


def _seam_ok(src):
    """The predicate of the B1 seam over any serve-loop source: the GO block starts the pass BESIDE the loop, guarded, and falls through to the round."""
    i = src.find("_sv.go and _sv.built is not None")
    j = src.find("self._ss.detached_round_async(_sv.rt)")
    assert 0 <= i < j, "the stage block must start the pass beside the loop"
    assert src.find("self._apply_control()") < src.find("self._quiet_boundary()") < i < j < src.find("self.d_state[0].fill_(round_no)"), "the seam order is wrong"
    assert "except Exception" in src[j:j + 400], "the pass start must be guarded"
    k = src.find("# arm words", j)
    assert 0 <= k and "continue" not in src[j:k], "the stage block must fall through to the round"


def test_the_stage_seam_of_the_serve_loop_is_guarded_and_shared():
    _seam_ok(inspect.getsource(VP.V100Peer._serve_loop))
    # SHARED, sharper: BOTH seats end in the SAME WorkerStageService.run_pass -- the 3080 through detached_round, the V100 seat through detached_round_async
    assert "svc.run_pass(" in inspect.getsource(SS.detached_round)
    assert "svc.start_seat_pass()" in inspect.getsource(SS.detached_round_async)
    assert "_seat_pass_main" in inspect.getsource(SS.WorkerStageService.start_seat_pass)     # the seat's thread target
    assert "self.run_pass(" in inspect.getsource(SS.WorkerStageService._seat_pass_main)      # ... and it runs the SAME pass function
    from flliper.srt import formhp_worker_forward as WF
    assert "_svc.detached_round(rt)" in inspect.getsource(WF._pf2b_detached_round)           # the 3080's round seam hands into the SAME stagesvc function


def test_mutants_of_the_stage_seam_are_red():
    """Mutants: the old inline form (``detached_round`` + the block's fall-through lost with it) and a pass start without the guard -- both break _seam_ok."""
    src = inspect.getsource(VP.V100Peer._serve_loop)
    _seam_ok(src)                                                                            # green against the real source
    inline = src.replace("self._ss.detached_round_async(_sv.rt)", "self._ss.detached_round(_sv.rt)")
    assert inline != src and inline.find("detached_round_async") == -1
    with pytest.raises(AssertionError, match="beside the loop"):
        _seam_ok(inline)
    noguard = src.replace("except Exception as exc:", "if True:", 1)
    assert "except Exception" not in noguard[noguard.find("detached_round_async") - 40:noguard.find("detached_round_async") + 300]
    with pytest.raises(AssertionError, match="must be guarded"):
        _seam_ok(noguard)


def test_no_v100_switch_in_the_shared_modules():
    """The V100 differs through the card profile only: the shared stage service / region driver code names no card generation."""
    root = pathlib.Path(SS.__file__).parent
    for name in ("formhp_pf2b_stagesvc.py", "formhp_pf2b_epreg.py"):
        tree = ast.parse((root / name).read_text())
        for node in ast.walk(tree):   # the CODE names none; a docstring may say which card a driver was written for
            body = getattr(node, "body", None)
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and body and isinstance(body[0], ast.Expr) \
                    and isinstance(getattr(body[0], "value", None), ast.Constant) and isinstance(body[0].value.value, str):
                body[0].value.value = ""
        src = ast.unparse(tree)
        hit = re.search(r"\bis_v100\b|\bif v100\b|sm_?70", src)
        assert hit is None, (name, hit)


# -- pfcpp for the card (the stream ops of the owner service / device-ordered chains) ---------------------------------------------------------------
def test_profile_make_args_and_cache_suffix(monkeypatch):
    monkeypatch.delenv("FLLIPER_NVCC", raising=False)
    a = CP.SM70.make_args()
    assert a[0] == "NVCC=/usr/local/cuda-12.8/bin/nvcc" and a[1].startswith("ARCH=") and "compute_70,code=sm_70" in a[1] and CP.SM70.cache_suffix() == "_sm70"
    assert CP.SM86.make_args() == [] and CP.SM120.make_args() == [] and CP.SM86.cache_suffix() == ""    # the 3080 / 5090 build and file names stay
    monkeypatch.setenv("FLLIPER_NVCC", "/x/nvcc")
    # A-R1 (review 12.11.): FLLIPER_NVCC is the HOST's compiler (CUDA 13, no sm_70: v100_init.sh) and moves only the profiles WITHOUT a compiler of their own; sm70 has its own variable
    assert CP.SM70.make_args()[0] == "NVCC=/usr/local/cuda-12.8/bin/nvcc" and CP.SM86.make_args() == ["NVCC=/x/nvcc"]
    monkeypatch.setenv("FLLIPER_V100_NVCC", "/v/nvcc")
    assert CP.SM70.make_args()[0] == "NVCC=/v/nvcc"


def _build_with(monkeypatch, tmp_path, profile):
    from flliper.srt.layers.moe import formhp_pfcpp as PF

    got = {}

    def run(args, **kw):
        got["args"] = list(args)
        pathlib.Path(args[-1]).write_bytes(b"x")
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(PF, "_cache_dir", lambda: str(tmp_path))
    monkeypatch.setattr(PF.subprocess, "run", run)
    monkeypatch.setattr(PF.shutil, "which", lambda n: "/usr/bin/" + n)
    monkeypatch.setattr(PF.os.path, "exists", lambda p: p == "/usr/local/cuda/bin/nvcc" or pathlib.Path(p).exists())
    so = PF.build_library("cuda", profile=profile)
    return so, got["args"]


def test_pfcpp_builds_for_the_cards_profile(monkeypatch, tmp_path):
    monkeypatch.delenv("FLLIPER_NVCC", raising=False)
    so, args = _build_with(monkeypatch, tmp_path, CP.SM70)
    assert so.endswith("_sm70.so") and any(a.startswith("ARCH=") and "compute_70" in a for a in args) and "NVCC=/usr/local/cuda-12.8/bin/nvcc" in args
    so2, args2 = _build_with(monkeypatch, tmp_path, CP.SM86)
    assert not so2.endswith("_sm86.so") and not any(a.startswith("ARCH=") for a in args2) and "NVCC=/usr/local/cuda/bin/nvcc" in args2   # 3080: unchanged


# -- the seat as a region owner: LEND -> peer_open over the profile's driver seam -> END2 FREED (the SAME shared functions as a 3080) ---------------------
def _fake_world(ranks=5, mib=64):
    import test_formhp_pf2b_epreg_1109 as T

    arenas = {T.BDF[r]: torch.zeros(mib << 20, dtype=torch.uint8) for r in range(ranks)}
    nxt = {T.BDF[r]: 0 for r in range(ranks)}
    log = []
    return T, arenas, nxt, log


def _plan5():
    from flliper.srt import formhp_pf2b_regions as RG

    sz = {"req": (0, 300000, 300000, 200000, 0), "part": (200000, 0, 0, 0, 0), "hand": (0, 500000, 70000, 90000, 0), "kv": (90000, 0, 0, 0, 0),
          "state": (100000, 120000, 0, 60000, 0)}
    return types.SimpleNamespace(regions={k: RG.RegionSpec(RG.REGION[k], v, ()) for k, v in sz.items()}, world=5, owners=(0, 1, 2, 3), tp_world=3)


def _seat_lent(episode=11):
    """The seat (rank 3, profile sm70, CPU double at the driver seam) with its region lent for ``episode`` and the board's END2 page registered as rank 3.
    -> (svc, page, hc, own, maps, log, T, mm)"""
    import mmap

    from flliper.srt.layers.moe import formhp_ack_bell as B

    T, arenas, nxt, log = _fake_world()
    E2.reset_for_tests()
    hc = EPR.EpisodeConfig(rank=0, tp_world=3, host_rank=0, ms=None, capacity=BT.Capacity(manifest_bytes=64 * 1024), bdfs={r: T.BDF[r] for r in range(5)},
                           driver_factory=lambda: T.FakeDriver(T.BDF[0], arenas, nxt, log))
    svc = SS.install_seat(rank=3, host_rank=0, device=torch.device("cpu"), profile=CP.SM70, geometry=dict(GEOM), bdfs={3: T.BDF[3]})
    cfg = BT.get()
    cfg._driver = T.FakeDriver(T.BDF[3], arenas, nxt, log)          # the profile's PinDriver swapped for the CPU double at the driver seam
    assert svc.rank == 3 and cfg.rank == 3
    size = E2.page_offset(5) + E2.page_bytes(5)
    mm = mmap.mmap(-1, size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
    B.Bell.init_at(mm, B.bell_offset(5))
    page = E2.End2Page.init_at(mm, 5)
    E2.register(page, 3)                  # what Board.register does through load_end2_lib: ONE module instance
    assert VP.load_end2_lib() is E2 and svc._end2_ready()
    lay = EPR.layout(_plan5(), manifest_bytes=64 * 1024)
    assert lay.total(3) > 0
    own = EPR.host_open(hc, lay, {1: T.BDF[1], 2: T.BDF[2], 3: T.BDF[3]}, episode=episode)
    cards = [OR.CardCell(r, *EPR.pack_bdf(T.BDF[r])) for r in (0, 1, 2, 3)]
    regs = [OR.RegionCell(0, w, o, lay.total(0)) for w, o in own.offsets.items()]
    cells = OR.lend_cells(episode, {3: lay.total(3)}, cards, regs, lease_offset=lay.part(0, "lease").offset, lease_slot=EPR.LEASE_SLOT)
    h = OR.peer_apply(cells, OR.job_word(OR.OP_LEND, episode))
    assert hasattr(h, "done") and h.done.wait(10) and h.nack_reason is None, getattr(h, "nack_reason", None)
    assert svc.lent and svc.lent["episode"] == episode and svc.lent["own"].nbytes == lay.total(3)
    raw = hc.driver().read(own.tensor, lay.part(0, "lease").offset + 3 * EPR.LEASE_SLOT, EPR.LEASE_SLOT)
    rsize, offs, _hu = EPR.unpack_reply(raw, episode)
    assert rsize == lay.total(3) and set(offs) == {0, 1, 2}                 # held as every other card; the same offsets a 3080 would answer
    replies, maps, _win = EPR.host_map(hc, lay, own, episode=episode, ranks=[3])  # the host maps rank 3 like any owner
    assert 3 in replies and 3 in maps
    return svc, page, hc, own, maps, log, T, mm


def _wait(pred, secs=10.0):
    t0 = time.time()
    while not pred() and time.time() - t0 < secs:
        time.sleep(0.02)
    return pred()


def test_the_seat_opens_its_region_at_the_lend_and_answers_end2_with_freed():
    svc, page, hc, own, maps, log, T, mm = _seat_lent()
    # END2: the writers show STOP, the seat unmaps / fences / writes STOP, then frees its region and answers FREED
    for w in (0, 1, 2):
        page.set_stop(w, 11)
    assert OR.peer_apply(OR.end_cells(OR.END_CANCEL, end2=True), OR.job_word(OR.OP_END, 11)) is None
    assert _wait(lambda: page.freed(3) == 11), (page.stop(3), page.freed(3), page.kept(3), page.failed_ep(3))
    assert page.stop(3) == 11 and page.kept(3) != 11
    assert ("free", T.BDF[3], 0) in [x[:3] for x in log if x[0] == "free"]
    assert svc.lent is None and not svc.kept_regions
    EPR.close_episode(hc.driver(), own, maps)
    E2.reset_for_tests()


def test_the_seat_keeps_its_region_named_when_a_writer_failed():
    """KEPT: one of the seat's writers FAILED its drain / fence (its work may still write into the region) -> STOP is written, but the region is NOT freed:
    KEPT(11) on the page, no FREED, the region held with a strong reference for the rest of the boot (the host counts it as pf2b_kept)."""
    svc, page, hc, own, maps, log, T, mm = _seat_lent()
    page.set_stop(0, 11)
    page.set_stop(1, 11)
    page.set_failed(2, 11)                                              # 3080b FAILED: no STOP from it, a FAILED(11) verdict
    assert OR.peer_apply(OR.end_cells(OR.END_CANCEL, end2=True), OR.job_word(OR.OP_END, 11)) is None
    assert _wait(lambda: page.kept(3) == 11), (page.stop(3), page.freed(3), page.kept(3), page.failed_ep(3))
    assert page.stop(3) == 11 and page.freed(3) != 11
    assert [e for e, r in svc.kept_regions] == [11] and svc.kept_regions[0][1] is not None
    assert not [x for x in log if x[0] == "free" and x[1] == T.BDF[3]], "the kept region must not be freed"
    E2.reset_for_tests()


# -- sticky CUDA errors (ported from the deleted V100 frame: END2 V3 answer 5) -------------------------------------------------------------------------
def test_sticky_cuda_text_detection():
    for text in ("CUDA error: an illegal memory access was encountered", "cudaErrorLaunchFailure", "CUDA_ERROR_ILLEGAL_ADDRESS (700)", "Xid 31",
                 "a Xid 79 fell off the bus"):
        assert SS.sticky_cuda(text), text
    assert not SS.sticky_cuda("the stream sync broke (test)") and not SS.sticky_cuda("") and not SS.sticky_cuda(None)
    assert not SS.sticky_cuda("error code 17 in the parser")             # a code only counts WITH its CUDA-error label


@pytest.mark.parametrize("text,sticky", [("CUDA error: an illegal memory access was encountered", 1), ("the stream sync broke (test)", 0)])
def test_a_failed_drain_names_a_sticky_context_and_does_not_promise_the_decode(text, sticky, caplog):
    import logging

    svc, page, hc, own, maps, log, T, mm = _seat_lent()
    caplog.set_level(logging.ERROR)

    def boom(_b):
        raise RuntimeError(text)
    svc._end2_drain = boom
    for w in (0, 1, 2):
        page.set_stop(w, 11)
    assert OR.peer_apply(OR.end_cells(OR.END_CANCEL, end2=True), OR.job_word(OR.OP_END, 11)) is None
    assert _wait(lambda: page.failed_ep(3) == 11), (page.stop(3), page.failed_ep(3))
    line = [r.getMessage() for r in caplog.records if "FAILED card=v100a" in r.getMessage()]
    assert len(line) == 1 and f"sticky={sticky}" in line[0], line
    assert ("context_lost" in line[0] and "decode goes on" not in line[0]) if sticky else ("decode goes on" in line[0] and "context_lost" not in line[0])
    assert page.stop(3) != 11 and svc.kept_regions                       # STOP withheld, the region held
    E2.reset_for_tests()
