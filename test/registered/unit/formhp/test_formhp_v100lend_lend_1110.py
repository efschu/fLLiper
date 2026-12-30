# SPDX-License-Identifier: Apache-2.0
"""v100lend-peer-1110 steps 4 - 6 (contract - 5.5, P3 / P4 / P5): the yield function, the NACK codes, the LENT slot state, the LEND / RETURN
lender over the VMM arena and its wiring into the V100 peer. CPU only: a real ``KvVmmArena`` over the fake driver of ``v100lend_fakes``, the real ``ReleaseLend`` and a bare
``V100Ingest`` slot table. The scenarios (``v100lend_scenarios``) are plain functions over the modules, so test_formhp_v100lend_mutants_1110 runs the same ones against mutants.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import contextlib
import importlib.util
import os
import pathlib
import sys
import threading
import time

import numpy as np
import pytest
import torch

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import flliper.srt.mem_cache.kv_vmm_backing as KV  # noqa: E402
from flliper.srt import formhp_peer_rows as PR  # noqa: E402
from flliper.srt.layers.moe import formhp_arena_1cat as ING  # noqa: E402
from flliper.srt.layers.moe import formhp_arena_1cat_raw as RAW  # noqa: E402

import v100lend_scenarios as S  # noqa: E402
from v100lend_fakes import G, MIB  # noqa: E402

MOE = pathlib.Path(ING.__file__).parent


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the lender (P4 / P5)
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_lend_return_roundtrip_prediction_equals_reality_and_nothing_leaks_or_moves():
    S.scn_roundtrip_and_prediction(KV, PR, ING)


def test_a_lent_tail_is_covered_by_the_replacement_page_everywhere():
    S.scn_sink_covers_every_chunk(KV, PR, ING)


def test_the_lent_chunks_are_given_back_to_the_driver():
    S.scn_physical_memory_is_given_back(KV, PR, ING)


def test_an_episode_never_frees_or_reserves_address_space():
    S.scn_no_address_free(KV, PR, ING)


def test_return_maps_every_chunk_again():
    S.scn_return_is_complete(KV, PR, ING)


def test_the_guard_refuses_a_live_expert_in_the_tail_with_its_id_and_changes_nothing():
    S.scn_live_expert_in_tail_is_a_nack(KV, PR, ING)


def test_the_guard_refuses_a_landed_slot_as_slot_state():
    S.scn_landed_slot_in_tail_is_slot_state(KV, PR, ING)


def test_only_the_boot_codes_ban_and_the_episode_codes_never_do():
    S.scn_boot_ban_only_for_the_boot_codes(KV, PR, ING)


def test_a_failed_un_map_rolls_back_to_the_boot_state_and_says_the_cuda_code():
    S.scn_decommit_failure_rolls_back(KV, PR, ING)


def test_a_refused_re_map_keeps_the_rest_lent_and_the_next_return_finishes():
    S.scn_reback_oom_keeps_the_rest_lent(KV, PR, ING)


def test_a_second_lend_of_a_lent_layer_with_other_rows_is_busy_and_the_same_rows_are_idempotent():
    with S.patched(KV) as drv:
        m = S.Mini(KV, PR, ING, drv)
        assert m.lend.apply(m.cells({0: 10}), m.lend_job()).nack is None
        before = m.arena.sunk_bytes
        assert m.lend.apply(m.cells({0: 10}), m.lend_job(2)).nack is None and m.arena.sunk_bytes == before
        r = m.lend.apply(m.cells({0: 12}), m.lend_job(3))
        assert r.detail[1] == PR.NACK_BUSY and m.arena.sunk_bytes == before
        assert m.lend.apply(m.cells({1: 10}), m.return_job(4)).nack is None            # a RETURN of a layer that is not lent: acked unchanged
        assert m.lend.apply(m.cells({0: 10}), m.return_job(5)).nack is None and m.arena.sunk_bytes == 0


def test_a_lend_while_a_return_is_in_flight_is_busy():
    with S.patched(KV) as drv:
        m = S.Mini(KV, PR, ING, drv)
        m.lend.apply(m.cells({0: 10}), m.lend_job())
        plan, res = m.lend.plan(m.cells({0: 10}), m.return_job(2))
        assert plan is not None and m.lend.state == "returning"
        r = m.lend.apply(m.cells({1: 10}), m.lend_job(3))
        assert r.detail[1] == PR.NACK_BUSY
        assert m.lend.execute(plan).nack is None and m.lend.state == "idle"


def test_other_tiers_cells_are_acked_unchanged():
    with S.patched(KV) as drv:
        m = S.Mini(KV, PR, ING, drv)
        r = m.lend.apply(m.cells({0: 3}, tier=1), m.lend_job())
        assert r.nack is None and r.cells == 0 and m.arena.sunk_bytes == 0


def test_the_wire_dispatch_goes_through_apply_for_a_registered_release_lender():
    with S.patched(KV) as drv:
        m = S.Mini(KV, PR, ING, drv)
        PR.reset_for_tests()
        try:
            PR.register_release(m.lend, S.TIER)
            r = PR.apply(m.cells({0: 0}), m.lend_job(), None, S.TIER)
            assert r.nack is None and m.arena.sunk_bytes > 0 and PR._ST["release"] is m.lend
        finally:
            PR.reset_for_tests()


def test_the_guard_and_marking_at_the_round_edge_take_well_under_a_millisecond_for_48_layers():
    with S.patched(KV) as drv:
        m = S.Mini(KV, PR, ING, drv, layers=48)
        cells = m.cells({L: 20 for L in range(48)})
        best = 1e9
        for k in range(5):
            n0 = len(drv.log)
            t0 = time.perf_counter()
            plan, res = m.lend.plan(cells, m.lend_job(k + 1))
            dt = (time.perf_counter() - t0) * 1e3
            assert plan is not None and res is None and len(drv.log) == n0, "plan() makes no driver call"
            best = min(best, dt)
            m.lend.abort(plan, "timing probe")
        assert best < 1.0, f"the Wächter took {best:.2f} ms on the round thread"


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the peer: Wächter on the round thread, VMM work on the lend thread in a quiet window, ack at completion
# ---------------------------------------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def peer_mod():
    spec = importlib.util.spec_from_file_location("formhp_v100_peer_lend1110", str(MOE / "formhp_v100_peer.py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


def _bare_peer(peer_mod, mini, events, monkeypatch):
    p = object.__new__(peer_mod.V100Peer)
    p.tier, p.rank, p.dev = S.TIER, 3, torch.device("cpu")
    p.lend, p.ing, p.lend_geometry = mini.lend, mini.ing, {"v": 2, "backend": "release", "why": "registered"}
    p.n_applied, p._inflight, p.stats, p.swap_stream = 0, None, {"swap": {}}, object()
    p._lend_q, p._lend_thread = peer_mod.queue.SimpleQueue(), None
    acks, done = [], threading.Event()

    def ack(seq, fp, what, count=True, nack=None, stream=None, prepare=False):
        events.append(("ack", threading.current_thread().name))
        acks.append((seq, what, nack))
        done.set()

    p._ack = ack

    @contextlib.contextmanager
    def quiet(reason):
        events.append(("quiet-enter", threading.current_thread().name, reason))
        yield
        events.append(("quiet-exit", threading.current_thread().name))

    p.request_quiet = quiet
    monkeypatch.setattr(torch.cuda, "set_device", lambda d: None)
    return p, acks, done


def test_the_peer_guards_on_the_round_thread_and_does_the_vmm_work_on_the_lend_thread_then_acks(peer_mod, monkeypatch):
    with S.patched(KV) as drv:
        m = S.Mini(KV, PR, ING, drv)
        events = []
        p, acks, done = _bare_peer(peer_mod, m, events, monkeypatch)
        n_before = len(drv.log)
        assert p._apply_rows(5, b"fp", m.cells({0: 4, 1: 4, 2: 4}), m.lend_job()) == 1
        assert p._inflight is not None and p.n_applied == 1
        assert done.wait(20), "no ack"
        calls = drv.log[n_before:]
        assert calls and all(t.startswith("v100-lend") for t, _c in calls), f"VMM call off the lend thread: {[c for c in calls if not c[0].startswith('v100-lend')][:3]}"
        kinds = [e[0] for e in events]
        assert kinds == ["quiet-enter", "quiet-exit", "ack"], events       # the ack only after the quiet window closed = after the work
        assert acks[0][2] is None and "ROWS job" in acks[0][1]
        assert m.arena.sunk_bytes > 0 and p.lend_status() == {"released_mib": round(m.arena.sunk_bytes / MIB, 1), "lent_layers": 3, "lend_state": "lent", "graph_need_mib": 0.0}
        assert p.stats["rows"]["acks"] == 1 and p.stats["rows"]["nacks"] == 0


def test_the_peer_refuses_a_live_expert_at_once_with_the_detail_and_never_starts_a_thread(peer_mod, monkeypatch):
    with S.patched(KV) as drv:
        m = S.Mini(KV, PR, ING, drv, n_live=30)
        events = []
        p, acks, done = _bare_peer(peer_mod, m, events, monkeypatch)
        assert p._apply_rows(6, b"fp", m.cells({1: 25}), m.lend_job()) == 1
        assert done.is_set() and acks[0][2] == (1, 25, 25, 25) and "REFUSED" in acks[0][1]
        assert p._inflight is None and p.n_applied == 0 and p._lend_thread is None and not drv.log_of("cuMemUnmap")


def test_a_peer_without_geometry_refuses_NO_GEOMETRY_the_boot_code(peer_mod, monkeypatch):
    with S.patched(KV) as drv:
        m = S.Mini(KV, PR, ING, drv)
        p, acks, done = _bare_peer(peer_mod, m, [], monkeypatch)
        p.lend, p.lend_geometry = None, {"v": 2, "backend": "none", "why": "CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED = 0 on device 0"}
        assert p._apply_rows(7, b"fp", m.cells({0: 4}), m.lend_job()) == 1
        assert acks[0][2] == (0, 0xF001, 0, 0) and "NO_GEOMETRY" in acks[0][1] and "VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED" in acks[0][1]
        assert p._apply_rows(8, b"fp", m.cells({0: 4}, tier=1), m.lend_job()) == 1 and "other tiers" in acks[1][1] and acks[1][2] is None


def test_a_quiet_window_that_is_never_granted_aborts_the_job_and_frees_the_slots(peer_mod, monkeypatch):
    with S.patched(KV) as drv:
        m = S.Mini(KV, PR, ING, drv)
        p, acks, done = _bare_peer(peer_mod, m, [], monkeypatch)

        @contextlib.contextmanager
        def never(reason):
            raise peer_mod.V100PeerError("quiet window 'rows-lend': not granted within 120 s")
            yield

        p.request_quiet = never
        assert p._apply_rows(9, b"fp", m.cells({0: 4}), m.lend_job()) == 1
        assert done.wait(20) and acks[0][2][1] == 0xF010 and "not granted" in acks[0][1]
        assert m.arena.sunk_bytes == 0 and m.lend.state == "idle" and not any(int(s) == ING.LENT for s in m.ing.state[0])


def test_the_join_answer_carries_vram_geometry_and_the_old_nack_text_is_gone():
    src = (MOE / "formhp_v100_peer.py").read_text()
    assert '"geometry": getattr(self, "lend_geometry"' in src
    assert "arena is plain torch memory, no row lattice" not in src
    assert "def load_rows_lib" in src and 'importlib.import_module("flliper.srt.formhp_peer_rows")' in src      # S1: the normal import, one module instance


def test_the_effect_lines_name_released_mib_and_the_nack_code():
    with S.patched(KV) as drv:
        m = S.Mini(KV, PR, ING, drv)
        m.lend.apply(m.cells({0: 4, 1: 4}), m.lend_job())
        m.ing.state[2][30] = ING.LIVE
        m.ing.owner[2][30] = 30
        m.lend.apply(m.cells({2: 20}), m.lend_job(2))
        text = "\n".join(m.lines)
        assert "FORMHP-PEER-ROWS tier=4 LEND" in text and "released_mib=" in text and " ms=" in text
        assert "REFUSED (NACK) LEND code=EXPERT" in text and "episode" in text
