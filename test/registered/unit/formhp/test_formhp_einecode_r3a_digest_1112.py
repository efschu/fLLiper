# SPDX-License-Identifier: Apache-2.0
"""formhp-einecode R3a (decision 12.11., Ein Code, line A): the V100's tier-map FINGERPRINT through the 3080's control end.

The V100 holds tier_of / slot_of / cpu_row as numpy (``V100Peer``), ``PeerControl`` digests an ``ExpertTierMap`` (``tier_map_digest``, cached under ``version``). The
bridge is ``V100TierMapView``: the ExpertTierMap surface over the numpy tables -- ``torch.from_numpy`` views, ONE memory, no copy, no device read.

Pinned (CPU, plain pytest, never -n; no card):
  D1  the bytes: ``tier_map_digest(view)`` == ``tier_map_digest_np(tables)`` == a hand-rolled sha256 reference (str(shape) + raw LE bytes, tier_of / slot_of / cpu_row, first
      8 bytes) == ``tier_map_digest`` of a REAL ExpertTierMap built from the same tables -- for several shapes and random tables, and again after edits
  D2  one memory: numpy writes show in the view's tensors and the other way round (``apply_cells`` writes the peer's numpy tables); ``shares_memory_with`` says so
  D3  the cache: ``PeerControl._digest_now`` over the view caches under ``version``; ``apply_cells`` (note_cells) moves it; a direct numpy edit needs ``touch``
  D4  the wire: a real HostControl COMMIT / PREPARE / LAND over the in-process fabric to a PeerControl whose map is the view -- the peer's ack carries the very bytes
      ``tier_map_digest_np`` computes over the peer's numpy tables, the host's verify agrees, the numpy tables hold the cells
  D5  refusals by name: wrong dtype / non-contiguous / read-only / shape mismatch
  D6  wiring: the V100Peer constructor builds the view over its own three tables, unconditionally (a seat without a swap lane has the map too)
MUTANTS (pytest.raises on the pin): a digest over swapped table order; a digest without the shape string; a view that COPIES (no shared memory); a view whose note_cells does
not move the version (a stale cache); a view over big-endian bytes of a table."""

from __future__ import annotations

import hashlib
import inspect
import os
import re

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.layers.moe import formhp_control as ctl  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_peer as VP  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=10, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

TIER_PEER3, TIER_CPU = 3, 3   # (cells below name tier numbers only; the digest does not care what they mean)


def _tables(L=6, E=16, seed=0):
    r = np.random.RandomState(seed)
    tier = r.randint(0, 5, size=(L, E)).astype(np.uint8)
    slot = r.randint(-1, 40, size=(L, E)).astype(np.int16)
    row = r.randint(-1, 300, size=(L, E)).astype(np.int32)
    return tier, slot, row


def _reference(tier, slot, row) -> bytes:
    """The digest format written out by hand, independent of every module under test: sha256 over (str(shape), little-endian bytes) of tier_of u8, slot_of i16,
    cpu_row i32, in this order; the first 8 bytes."""
    h = hashlib.sha256()
    for a, dt in ((tier, "<u1"), (slot, "<i2"), (row, "<i4")):
        h.update(str(tuple(a.shape)).encode())
        h.update(np.ascontiguousarray(a, dtype=dt).tobytes())
    return h.digest()[:8]


def _real_map(tier, slot, row):
    from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap

    return ExpertTierMap(torch.from_numpy(tier.copy()), torch.from_numpy(slot.copy()), torch.from_numpy(row.copy()), device="cpu")


def _all_digests(view, tabs):
    """The four independent computations of one map's fingerprint."""
    return {"view": ctl.tier_map_digest(view), "np": VP.tier_map_digest_np(*tabs), "ref": _reference(*tabs), "real": ctl.tier_map_digest(_real_map(*tabs))}


def _assert_one_digest(view, tabs):
    d = _all_digests(view, tabs)
    assert len(set(d.values())) == 1, {k: v.hex() for k, v in d.items()}
    assert len(d["view"]) == 8
    return d["view"]


# ---------------------------------------------------------------------------------------------------------------------------------------------
# D1 the bytes
# ---------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("shape,seed", [((6, 16), 0), ((1, 1), 1), ((48, 256), 2), ((3, 7), 3)])
def test_d1_the_view_digests_to_the_bytes_of_tier_map_digest_np(shape, seed):
    tabs = _tables(*shape, seed=seed)
    view = VP.V100TierMapView(*tabs)
    _assert_one_digest(view, tabs)


def test_d1b_after_edits_through_apply_cells_the_four_still_agree():
    tabs = _tables()
    view = VP.V100TierMapView(*tabs)
    d0 = _assert_one_digest(view, tabs)
    cells = np.array([[0, 3, 2, 5, -1], [4, 9, 3, -1, 77], [0, 3, 1, 6, -1]], np.int32)   # the last write of a cell wins (cell (0,3) twice)
    ctl.apply_cells(view, cells)
    d1 = _assert_one_digest(view, tabs)       # tabs ARE the view's memory: the numpy digest sees the edit as well
    assert d1 != d0
    assert (int(tabs[0][0, 3]), int(tabs[1][0, 3])) == (1, 6)
    assert (int(tabs[0][4, 9]), int(tabs[1][4, 9]), int(tabs[2][4, 9])) == (3, -1, 77)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# D2 one memory
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_d2_one_memory_both_ways():
    tabs = _tables()
    view = VP.V100TierMapView(*tabs)
    assert view.shares_memory_with(*tabs)
    tabs[0][2, 2] = 4
    tabs[1][2, 2] = 31
    tabs[2][2, 2] = 123
    assert (int(view.tier_of[2, 2]), int(view.slot_of[2, 2]), int(view.cpu_row[2, 2])) == (4, 31, 123)
    view.tier_of[1, 1] = 2
    assert int(tabs[0][1, 1]) == 2
    assert not view.shares_memory_with(*(t.copy() for t in tabs)), "a rebound table is told by name"
    assert (view.num_layers, view.num_experts) == (6, 16)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# D3 the cache
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _bare_control(view):
    """A PeerControl without its exchange (class-level defaults, as a test double has them): the digest cache is what is under test."""
    pc = ctl.PeerControl.__new__(ctl.PeerControl)
    pc.tier_map = view
    pc._fp_cache = None
    return pc


def test_d3_the_digest_is_cached_under_the_version_and_apply_cells_moves_it():
    tabs = _tables()
    view = VP.V100TierMapView(*tabs)
    pc = _bare_control(view)
    assert pc._cached_digest() is None                       # cold
    d0 = pc._digest_now()
    assert d0 == VP.tier_map_digest_np(*tabs) and pc._cached_digest() == d0 and view.version == 0
    ctl.apply_cells(view, np.array([[1, 1, 2, 3, -1]], np.int32))
    assert view.version == 1 and pc._cached_digest() is None, "the map moved: the cache of the old version answers nothing"
    d1 = pc._digest_now()
    assert d1 == VP.tier_map_digest_np(*tabs) and d1 != d0 and pc._cached_digest() == d1


def test_d3b_a_direct_numpy_edit_needs_touch():
    tabs = _tables()
    view = VP.V100TierMapView(*tabs)
    pc = _bare_control(view)
    d0 = pc._digest_now()
    tabs[0][0, 0] = (int(tabs[0][0, 0]) + 1) % 5               # the old _apply_one's way: behind the view's back
    assert pc._cached_digest() == d0 != VP.tier_map_digest_np(*tabs), "the documented rule: this is stale until touch()"
    view.touch()
    assert pc._cached_digest() is None
    assert pc._digest_now() == VP.tier_map_digest_np(*tabs)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# D4 the wire
# ---------------------------------------------------------------------------------------------------------------------------------------------
class _Data:
    def __init__(self):
        self.calls = []

    def land(self, cells, job):
        self.calls.append(("land", job))

    def prepare(self, cells, job):
        self.calls.append(("prepare", job))

    def commit(self, cells, job):
        self.calls.append(("commit", job))


def _world(tabs):
    from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry, FormhpExchangeV2
    from flliper.srt.layers.moe.formhp_transport import FabricTransport, InProcessFabric

    L = tabs[0].shape[0]
    base = dict(host_rank=0, peers=(1,), hidden_size=64, top_k=2, dtype_bytes=2, max_decode_rows=4, prefill_sub_chunk_rows=4, buffer_depth=2, layers_per_round=L,
                window_bytes=1)
    probe = FormhpExchangeGeometry(**base)
    base["window_bytes"] = max(probe.required_host_window_bytes, probe.required_peer_window_bytes)
    geo = ctl.geometry_with_control(FormhpExchangeGeometry(**base), 64)
    fabric = InProcessFabric()
    ex = {r: FormhpExchangeV2(FabricTransport(fabric, r), geo, r, dtype=torch.bfloat16) for r in (0, 1)}
    host_map = _real_map(*tabs)
    host = ctl.HostControl(ex[0], 64)
    host.attach_map(host_map)
    view = VP.V100TierMapView(*(t.copy() for t in tabs))
    data = _Data()
    peer = ctl.PeerControl(ex[1], view, 64, data=data)
    return host, host_map, peer, view, data


def _np_tabs(view):
    return view._np


def test_d4_a_commit_over_the_wire_acks_with_the_numpy_digest():
    tabs = _tables(4, 8, seed=7)
    host, host_map, peer, view, data = _world(tabs)
    cells = np.array([[0, 1, 2, 4, -1], [2, 5, 3, -1, 12], [3, 0, 1, 2, -1]], np.int32)
    ctl.apply_cells(host_map, cells)
    host.send(cells, ctl.tier_map_digest(host_map), kind=ctl.KIND_COMMIT, job=5)
    assert peer.apply_pending() == 1
    assert host.verify(), "the host read the peer's fingerprint and it agrees"
    assert data.calls == [("commit", 5)]
    np_digest = VP.tier_map_digest_np(*_np_tabs(view))
    assert np_digest == ctl.tier_map_digest(host_map), "the peer's numpy tables hold the host's map"
    assert (int(_np_tabs(view)[0][0, 1]), int(_np_tabs(view)[1][2, 5]), int(_np_tabs(view)[2][2, 5])) == (2, -1, 12)
    # the fingerprint word of the ack, as bytes
    lay = peer.layout
    got = bytes(host.ex.window[lay.ack_fp(peer.seat):lay.ack_fp(peer.seat) + 8].numpy().tobytes())
    assert got == np_digest


def test_d4b_prepare_and_land_ack_the_unchanged_map_digest_from_the_cache():
    tabs = _tables(4, 8, seed=8)
    host, host_map, peer, view, data = _world(tabs)
    cells = np.array([[1, 1, 3, 2, -1]], np.int32)
    dg = ctl.tier_map_digest(host_map)
    host.send(cells, dg, kind=ctl.KIND_PREPARE, job=9)
    assert peer.apply_pending() == 1 and host.verify()
    host.send(cells, dg, kind=ctl.KIND_LAND, job=9)
    assert peer.apply_pending() == 1 and host.verify()
    assert data.calls == [("prepare", 9), ("land", 9)]
    assert peer._cached_digest() == VP.tier_map_digest_np(*_np_tabs(view)) == dg, "no map change: one digest, cached under one version"
    assert view.version == 0


# ---------------------------------------------------------------------------------------------------------------------------------------------
# D5 refusals by name
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_d5_the_view_refuses_what_it_cannot_share():
    t, s, r = _tables()
    with pytest.raises(VP.V100PeerError, match="tier_of must be a writeable C-contiguous 2-D uint8"):
        VP.V100TierMapView(t.astype(np.int64), s, r)
    with pytest.raises(VP.V100PeerError, match="slot_of must be"):
        VP.V100TierMapView(t, s.astype(np.int32), r)
    with pytest.raises(VP.V100PeerError, match="cpu_row must be"):
        VP.V100TierMapView(t, s, np.asfortranarray(r))
    ro = t.copy()
    ro.flags["WRITEABLE"] = False
    with pytest.raises(VP.V100PeerError, match="tier_of must be"):
        VP.V100TierMapView(ro, s, r)
    with pytest.raises(VP.V100PeerError, match="table shapes differ"):
        VP.V100TierMapView(t, s[:, :-1].copy(), r)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# D6 wiring
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_d6_the_constructor_builds_the_view_over_its_own_tables_always():
    src = inspect.getsource(VP.V100Peer.__init__)
    m = re.search(r"^(\s*)self\.tier_of, self\.slot_of, self\.cpu_row = .*\n(?:\s*#.*\n)*(\s*)self\.tier_map = V100TierMapView\(self\.tier_of, self\.slot_of, self\.cpu_row\)\n", src, re.M)
    assert m is not None, "the view is built right behind the three tables"
    assert m.group(1) == m.group(2), "at the constructor's own indentation: not inside the `if self.ing is not None` block"
    assert "SimpleNamespace(tier_of=torch.from_numpy" not in src, "the half map of the S5a stage is gone"


# ---------------------------------------------------------------------------------------------------------------------------------------------
# D7 (review of R3a): the census of every writer of the three tables
# ---------------------------------------------------------------------------------------------------------------------------------------------
TABLE_NAMES = ("tier_of", "slot_of", "cpu_row")


def _table_writers(path):
    """(function name, line, table) of every assignment to a SUBSCRIPT of ``<anything>.tier_of`` / ``.slot_of`` / ``.cpu_row`` in the file, by AST."""
    import ast

    tree = ast.parse(open(path).read())
    out = []
    for cls in [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)] + [tree]:
        body = cls.body if isinstance(cls, ast.ClassDef) else [n for n in tree.body if isinstance(n, ast.FunctionDef)]
        for fn in [n for n in body if isinstance(n, ast.FunctionDef)]:
            name = f"{cls.name}.{fn.name}" if isinstance(cls, ast.ClassDef) else fn.name
            for n in ast.walk(fn):
                targets = n.targets if isinstance(n, ast.Assign) else [n.target] if isinstance(n, (ast.AugAssign, ast.AnnAssign)) else []
                for t in targets:
                    for y in ast.walk(t):
                        if isinstance(y, ast.Subscript) and isinstance(y.value, ast.Attribute) and y.value.attr in TABLE_NAMES:
                            out.append((name, n.lineno, y.value.attr))
    return sorted(set(out))


def test_d7_the_only_direct_writer_of_the_numpy_tables_is_the_old_apply_one_and_it_touches():
    import glob

    moe = os.path.dirname(VP.__file__)
    files = sorted(glob.glob(os.path.join(moe, "formhp_v100*.py")) + glob.glob(os.path.join(moe, "formhp_arena_1cat*.py")) +
                   [os.path.join(os.path.dirname(moe), "..", "formhp_pf2b_compute_1cat.py"), os.path.join(os.path.dirname(moe), "..", "formhp_peer_rows.py")])
    found = {}
    for f in files:
        if os.path.exists(f):
            for name, line, tab in _table_writers(f):
                found.setdefault((os.path.basename(f), name), set()).add(tab)
    assert found == {("formhp_v100_peer.py", "V100Peer._apply_one"): {"tier_of", "slot_of", "cpu_row"}}, found
    import inspect

    assert "self._map_moved()" in inspect.getsource(VP.V100Peer._apply_one), "the one direct writer moves the view's version (the touch rule)"
    assert '"touch"' in inspect.getsource(VP.V100Peer._map_moved)


def test_d7_mutant_a_new_writer_is_found_by_the_census(tmp_path):
    src = open(VP.__file__).read() + "\n\nclass Extra:\n    def sneak(self):\n        self.slot_of[0, 0] = 1\n"
    f = tmp_path / "peer_mut.py"
    f.write_text(src)
    names = {w[0] for w in _table_writers(str(f))}
    assert "Extra.sneak" in names and "V100Peer._apply_one" in names
    with pytest.raises(AssertionError):
        assert names == {"V100Peer._apply_one"}


# ---------------------------------------------------------------------------------------------------------------------------------------------
# MUTANTS
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _digest_swapped_order(tier, slot, row):
    h = hashlib.sha256()
    for a, dt in ((slot, "<i2"), (tier, "<u1"), (row, "<i4")):
        h.update(str(tuple(a.shape)).encode())
        h.update(np.ascontiguousarray(a, dtype=dt).tobytes())
    return h.digest()[:8]


def _digest_no_shape(tier, slot, row):
    h = hashlib.sha256()
    for a, dt in ((tier, "<u1"), (slot, "<i2"), (row, "<i4")):
        h.update(np.ascontiguousarray(a, dtype=dt).tobytes())
    return h.digest()[:8]


def test_mutant_swapped_table_order_is_red():
    tabs = _tables()
    view = VP.V100TierMapView(*tabs)
    assert _digest_swapped_order(*tabs) != ctl.tier_map_digest(view)       # the bytes pin sees it ...
    with pytest.raises(AssertionError):                                      # ... and the pin as a whole goes red on a reference with the order swapped
        assert _digest_swapped_order(*tabs) == VP.tier_map_digest_np(*tabs)


def test_mutant_digest_without_the_shape_string_is_red():
    tabs = _tables()
    with pytest.raises(AssertionError):
        assert _digest_no_shape(*tabs) == VP.tier_map_digest_np(*tabs)


def test_mutant_a_view_that_copies_is_red(monkeypatch):
    class Copying(VP.V100TierMapView):
        def __init__(self, t, s, r):
            super().__init__(t.copy(), s.copy(), r.copy())    # the mutant: its own memory

    tabs = _tables()
    bad = Copying(*tabs)
    assert not bad.shares_memory_with(*tabs)                  # the memory pin
    ctl.apply_cells(bad, np.array([[0, 0, 2, 1, -1]], np.int32))
    with pytest.raises(AssertionError):                       # the peer's numpy tables would never see the COMMIT: the digest pin goes red
        _assert_one_digest(bad, tabs)


def test_mutant_note_cells_without_the_version_is_a_stale_cache():
    class NoBump(VP.V100TierMapView):
        def note_cells(self, cells):
            pass

    tabs = _tables()
    view = NoBump(*tabs)
    pc = _bare_control(view)
    d0 = pc._digest_now()
    ctl.apply_cells(view, np.array([[0, 0, (int(tabs[0][0, 0]) + 1) % 5, 1, -1]], np.int32))
    with pytest.raises(AssertionError):                       # D3's pin: the cache must be gone after an edit
        assert pc._cached_digest() is None
    assert pc._cached_digest() == d0 != VP.tier_map_digest_np(*tabs)


def test_mutant_a_big_endian_table_is_refused_or_red():
    t, s, r = _tables()
    be = r.astype(">i4")
    with pytest.raises(VP.V100PeerError):                     # a table that is not the digest's dtype is refused at the door
        VP.V100TierMapView(t, s, be)
