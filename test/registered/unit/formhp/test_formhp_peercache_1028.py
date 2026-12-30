# SPDX-License-Identifier: Apache-2.0
"""formhp-peercache-1028: the peer gives the capture warm-ups' allocator cache back. CPU only.

formb171 (8dbf436b00, boot_..._1028_231156) FORMHP-PEER-VRAM: peer1 allocated 17512 reserved 18422 (cached free
910 MiB), peer2 17515 / 18376 (861); experts 16.827 GiB = 17231 MiB -> ~281 MiB non-expert in use. At FORMHP-LOAD-LEDGER
the cache was 309 / 288 MiB; between them the peer captured 13 graphs (FORMHP-PEERGRAPH ON, one eager
warm-up per row count up to 48 rows) and no peer site calls empty_cache.

Pinned (one file, plain pytest, never -n):
  * repro: trim_after_capture releases the cache and names before / after / freed / what stays (graph pool + live cache);
  * MUTANT GUARD (danger direction: empty_cache -> cudaFree synchronizes the device; with the C++ engine loop's kernel spinning
    the peer hangs): the trim runs inside capture() BEFORE _register_loop, after the last synchronize;
  * FLLIPER_FORMHP_PEER_CAPTURE_TRIM=0 = no release (named 'off');
  * the PEERGRAPH ON line carries trim=.
"""

from __future__ import annotations

import inspect
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_peer_graph as pg  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PEER_CAPTURE_TRIM", raising=False)
    yield


def _card(reserved=18422.0, allocated=17512.0, graph_pool=320.0):
    st = {"r": reserved, "a": allocated, "calls": 0}

    def stats():
        return st["r"], st["a"]

    def empty():
        st["calls"] += 1
        st["r"] = st["a"] + graph_pool  # the general-pool garbage goes, the graphs' private pool stays

    return st, stats, empty


def test_repro_formb171_the_capture_cache_goes_back():
    st, stats, empty = _card()
    line = pg.trim_after_capture("cuda:0", stats=stats, empty=empty)
    assert st["calls"] == 1
    assert line == "reserved=18422->17832 allocated=17512 freed=590MiB graph_pool+live_cache=320MiB"


def test_switch_off_keeps_the_cache(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_CAPTURE_TRIM", "0")
    st, stats, empty = _card()
    assert pg.trim_after_capture("cuda:0", stats=stats, empty=empty) == "off(reserved=18422 allocated=17512)"
    assert st["calls"] == 0


def test_mutant_guard_trim_runs_before_the_engine_loop_and_after_the_sync():
    src = inspect.getsource(pg.PeerGraphRound.capture) if hasattr(pg, "PeerGraphRound") else None
    if src is None:
        src = next(inspect.getsource(c.capture) for c in vars(pg).values()
                   if isinstance(c, type) and "capture" in vars(c) and "_register_loop" in inspect.getsource(c.capture))
    i_sync = src.rindex("torch.cuda.synchronize(self.device)")
    i_trim = src.index("trim_after_capture(")
    i_loop = src.index("self._register_loop()")
    assert i_sync < i_trim < i_loop


def test_the_peergraph_on_line_names_the_trim():
    src = inspect.getsource(pg)
    on = src[src.index('"FORMHP-PEERGRAPH ON rank %d'):]
    on = on[:on.index("int(gr.putgrid_ok))")]
    assert "trim=%s" in on and "gr.capture_trim" in on
