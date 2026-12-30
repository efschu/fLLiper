"""formhp-peercold-hostonly-1128 (305): a peer's cold apply must survive CPU rows only the host knows.

RECURRING. Z1D13 / g25v (25.11., ``gpucore.977``) and Z1D78 / g25ur38 (28.11. ``gpucore.979`` on the 3080b
``gpucore.978`` on the 3080a): every boot whose cut left experts without a GPU place died in the peers' cold share of the warm prefill --
"FORMHP-PEERCOLD on (host): ... rows_shared=1854 rows_host_only=5395", then the device assert of torch's
``_scatter_gather_elementwise_kernel<128, 8, ... OpaqueType<8>, long>`` (5120 lanes = 512 rows x top-k 10; ``index_select`` with more than
16 indices is a ``gather`` inside torch), "Fatal Python error: Aborted", the host's ``FormhpPeerGone``, BOOT FAIL.

``PeerColdExecutor.apply`` indexed ``pos_lut`` (one entry per CPU row THIS card knows + 1) with the HOST's row numbers. On a CPU tensor
the same access raises ``IndexError`` -- which is what the mutant below shows."""
from __future__ import annotations

import os
import pathlib
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_peercold_1026 as pc26  # noqa: E402
import test_formhp_prefill_stream_1026 as ps  # noqa: E402
from flliper.srt.layers.moe import formhp_peer_cold as PC  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

SRC = pathlib.Path(PC.__file__)
KNOWN = 8           # CPU rows of the layer the peer's shared file holds
MINE = [1, 4, 6]    # the rows the host's split gave this card


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PEERCOLD_HOST_ONLY", raising=False)
    yield


def _peer(lines=None):
    arenas = {0: ps.arena(KNOWN)}
    sh = PC.create_local(PC.ColdShare.layout_for(arenas))
    sh.publish(pc26._place_into(sh, arenas))
    ex = PC.PeerColdExecutor(sh, 0, device="cpu", wave=4, tier_fn=ps.marlin_dense_tier_fn,
                             emit=(lines.append if lines is not None else (lambda line: None)), ring_max=4)
    return arenas, ex


def _window_with_host_only_rows():
    """The window of the device boots in small: lanes of rows the peer knows, lanes without a CPU row, and lanes whose row number lies
    behind the peer's table (147 = the register value of ``gpucore.979``, 11, and KNOWN itself = the first row behind the table)."""
    h, slots, w = ps.window(3, T=10, cold=KNOWN, n_rows=KNOWN)
    slots, w = slots.clone(), w.clone()
    free = (slots < 0).nonzero()
    assert free.shape[0] >= 3, "the window needs lanes without a CPU row to turn into host-only lanes"
    for (t, j), row in zip(free[:3].tolist(), (147, 11, KNOWN)):
        slots[t, j] = row
        w[t, j] = 0.75
    return h, slots, w, 3


def test_305_lanes_of_rows_only_the_host_knows_read_not_streamed_here_and_the_partial_is_the_cards_own_rows():
    arenas, ex = _peer()
    staged = ex.stage(0, MINE)
    assert int(staged.pos_lut.shape[0]) == KNOWN + 1, "one entry per row this card knows, + 1"
    h, slots, w, n_beyond = _window_with_host_only_rows()
    assert int(slots.max()) + 1 > int(staged.pos_lut.shape[0]), "the window carries row numbers behind the card's table"
    got = ex.apply(staged, h, slots, w)
    ref_slots, ref_w = PC.restrict_slots(slots, w, MINE, int(slots.max()) + 1)   # only this card's rows count
    ps.assert_near(got, ps.dense_reference(arenas[0], h, ref_slots, ref_w))
    # and a window without such rows is computed exactly as before
    h0, s0, w0 = ps.window(3, T=10, cold=KNOWN, n_rows=KNOWN)
    r0s, r0w = PC.restrict_slots(s0, w0, MINE, KNOWN)
    ps.assert_near(ex.apply(staged, h0, s0, w0), ps.dense_reference(arenas[0], h0, r0s, r0w))


def test_305_the_old_access_fails_on_such_a_window(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PEERCOLD_HOST_ONLY", "0")
    _arenas, ex = _peer()
    staged = ex.stage(0, MINE)
    h, slots, w, _n = _window_with_host_only_rows()
    with pytest.raises((IndexError, RuntimeError)):     # on a card: the device assert that killed the boots
        ex.apply(staged, h, slots, w)


def test_305_the_round_line_names_the_lanes(monkeypatch):
    lines = []
    _arenas, ex = _peer(lines)
    ex.clock.begin(False)
    staged = ex.stage(0, MINE)
    h, slots, w, n_beyond = _window_with_host_only_rows()
    ex.apply(staged, h, slots, w)
    assert int(ex.clock.host_only) == n_beyond
    ex.clock.end()
    assert f"host_only_lanes={n_beyond} " in ex.clock.last_line, ex.clock.last_line
    # a round without such lanes keeps the old line
    ex.clock.begin(False)
    h0, s0, w0 = ps.window(3, T=10, cold=KNOWN, n_rows=KNOWN)
    ex.apply(staged, h0, s0, w0)
    ex.clock.end()
    assert "host_only_lanes" not in ex.clock.last_line


def test_305_switch_default_on_and_the_mapping_is_in_the_source():
    assert PC.host_only_rows_on() is True
    src = SRC.read_text()
    assert "idx = torch.where(beyond, torch.zeros_like(idx), idx)" in src
    assert "pos = staged.pos_lut.index_select(0, idx).view(T, k)" in src
    assert "index_select(0, (cpu_slots.to(torch.int64) + 1).reshape(-1)).view(T, k)" not in src, "the unguarded access is gone from apply"
