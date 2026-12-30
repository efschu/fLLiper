# SPDX-License-Identifier: Apache-2.0
"""formhp-einecode LA12j (CPU only, FAKE: the stand-in kernels of test_formhp_peer_pfgraph_1110): the rank-path prefill PIECES serve a COMPACT window on a seat that agreed the form.

Boot LA12B5h (858b519797): ``FORMHP-PEER-PFGRAPH EAGER rank=4: ... compact request header on a seat that did not agree compact rows -- defect path, counted`` on EVERY prefill window of the
V100 x4 (counted 1x .. 256x). Cause: ``PeerPfPieces`` built its endpoint ``compact=False`` (formhp_peer_pfgraph.py, the ``pf.endpoint(...)`` call) and ``_not_now`` refused any compact header, although
the host compacted that seat (``FORMHP-PFCOMPACT on: seats [3]``) and ``formhp_construct`` had set ``ex.request_compact`` on rank 4. The old V100 peer passed its handshake's ``prefill_rows`` there.
Fix: ``compact = ex.request_compact`` (default False: a 3080 seat is unchanged, byte for byte). METAL (only the card shows): the real kernels on the compact header (n hit rows, n = 0), the
compact answer's bytes at the host, the capture's pool cost.
"""
from __future__ import annotations

import pytest

import test_formhp_peer_pfgraph_1110 as T
from test_formhp_peer_pfgraph_1110 import FakeEx, LAYERS, make, rand_chunks, window  # noqa: F401
from flliper.srt import formhp_peer_graph as pg
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")


def _compact_header(dense, n):
    return (1 << 31) | (dense << 16) | n


def test_the_default_seat_does_not_agree_compact_and_is_unchanged(monkeypatch):
    pieces, pf, *_ = make(monkeypatch, build_only=True)
    assert pieces.compact_agreed is False and pf.endpoint_kw["compact"] is False


def test_a_seat_that_agreed_compact_builds_a_compact_endpoint_and_serves_the_compact_window(monkeypatch):
    monkeypatch.setattr(FakeEx, "request_compact", True, raising=False)
    pieces, pf, experts, ex, rt, gr, logs, led = make(monkeypatch)
    assert pieces.compact_agreed is True and pf.endpoint_kw["compact"] is True
    pf.wire = T.Wire(rand_chunks([120]))
    ex.header = (pg.seq_of(0, 0, LAYERS), 0, 1, _compact_header(300, 120))        # dense 300 rows, 120 hit rows in the slot
    rt._cursor.next_layer = 0
    pieces.gr.state.d_state[T.ST_ABORT] = pg.soft_word(pg.SOFT_ROWS, 99)
    got = pieces.serve_window(rt)
    assert got == 300                                                             # the window's DENSE rows (what the host's plan counts)
    assert pieces.pfg.stats["eager_prefill"] == 0 and not any("compact" in k for k in pieces.pfg.stats["eager_why"])
    assert any(e[0] == "put" for e in pf.log)                                     # the pieces answered


def test_a_compact_header_on_a_seat_that_did_not_agree_is_still_refused_by_name(monkeypatch):
    pieces, pf, experts, ex, rt, gr, logs, led = make(monkeypatch)
    pf.wire = T.Wire(rand_chunks([300]))
    ex.header = (pg.seq_of(0, 0, LAYERS), 0, 1, _compact_header(300, 120))
    assert pieces.serve_window(rt) is None
    assert any("compact request header" in k for k in pieces.pfg.stats["eager_why"]) and pieces.pfg.stats["eager_prefill"] == 1


def test_the_source_reads_the_agreement_from_the_exchange_not_from_a_constant():
    import inspect

    from flliper.srt import formhp_peer_pfgraph as PFG

    src = inspect.getsource(PFG.PeerPfPieces)
    assert 'self.compact_agreed = bool(getattr(self.ex, "request_compact", False))' in src and "compact=self.compact_agreed" in src
    assert "if compact and not self.compact_agreed:" in src and "compact=False, hdr_rereads" not in src


def test_a_refused_build_still_answers_a_compact_window_by_name_without_an_exception(monkeypatch):
    """Review A1 (review, LA12B5i): ``compact_agreed`` was set only inside ``_prepare``; a build that raised left the object standing, serve_window ran on it and ``_not_now`` died with an AttributeError."""
    monkeypatch.setattr(FakeEx, "request_compact", True, raising=False)

    def boom(lib):
        raise RuntimeError("boom: no prefill kernels")

    pieces, pf, experts, ex, rt, gr, logs, led = make(monkeypatch, attach=boom)
    assert pieces.pfg.off_why is not None and "prepare" in pieces.pfg.off_why
    assert pieces.compact_agreed is True                                       # known although _prepare never finished
    ex.header = (pg.seq_of(0, 0, LAYERS), 0, 1, _compact_header(300, 120))
    rt._cursor.next_layer = 0
    assert pieces.serve_window(rt) is None                                     # no exception, the eager loop serves
    assert pieces.pfg.stats["eager_prefill"] == 1 and any("prepare" in k for k in pieces.pfg.stats["eager_why"]), pieces.pfg.stats["eager_why"]
