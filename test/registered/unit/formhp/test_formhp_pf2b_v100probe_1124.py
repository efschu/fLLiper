# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-v100probe-1124 (143): one whole layer on a V100 alone -- its own view plus the views of other layers whose residents left, filled
through the arena's own calls (release_many / FormStore.get_many / ingest_form / publish), summed, and the arena restored and PROVEN. The stand-ins
keep the real contract: a view holds at most ``cap`` experts, an expert call answers only for the experts of ITS view, the record of
(layer, expert) is what a row computes with -- whatever view it stands in."""
from __future__ import annotations

import os
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_pf2b_v100probe as VP  # noqa: E402

E, H, K, CAP, LAYERS = 32, 8, 4, 8, 8
FREE, LANDED, LIVE, LENT = 0, 1, 2, 3


def _rec(layer: int, e: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(1000 * layer + e)
    return torch.randn(H, generator=g)


class _Form:
    def __init__(self):
        self.stats = {"hits": 0, "misses": 0}
        self.busy = set()
        self.none_for = set()
        self.calls = 0

    def has(self, layer, e):
        return 0 <= int(layer) < LAYERS and 0 <= int(e) < E

    def get_many(self, keys):
        self.calls += 1
        assert len(keys) <= VP.BATCH and not self.busy, "a batch's ring slots go back before the next batch is asked"
        out = []
        for l, e in keys:
            if (int(l), int(e)) in self.none_for:
                out.append(None)
                continue
            self.busy.add((int(l), int(e)))
            self.stats["misses"] += 1
            out.append(_rec(int(l), int(e)).clone())
        return out

    def views(self, rec):
        return {"v": rec}

    def release_now(self, layer, e):
        self.busy.discard((int(layer), int(e)))


class _Ing:
    """The arena: per layer ``cap`` rows; a row holds an expert NUMBER and the bytes that were copied into it."""

    def __init__(self, lib, residents=6):
        self.x, self.dev, self.E = lib, lib.dev, E
        self.cap = {L: CAP for L in range(LAYERS)}
        self.owner = {L: np.full(CAP, -1, dtype=np.int64) for L in range(LAYERS)}
        self.state = {L: np.zeros(CAP, dtype=np.int64) for L in range(LAYERS)}
        self.fail_ingest_after = None
        self.n_ingest = 0
        for L in range(LAYERS):
            for slot in range(residents):
                e = (5 * L + 3 * slot) % E
                self.owner[L][slot], self.state[L][slot] = e, LIVE
                lib.rows[L][slot] = _rec(L, e)
                lib.g2l[L, e] = slot

    def local_of(self, L, e):
        hit = np.nonzero((self.owner[L] == int(e)) & (self.state[L] != FREE))[0]
        return int(hit[0]) if hit.size else None

    def free_slots(self, L):
        return [int(x) for x in np.nonzero(self.state[L] == FREE)[0]]

    def release_many(self, L, es, *, stream=None):
        for e in es:
            slot = self.local_of(L, e)
            assert slot is not None
            self.x.g2l[L, int(e)] = -1
            self.owner[L][slot], self.state[L][slot] = -1, FREE
            self.x.rows[L][slot] = torch.full((H,), float("nan"))       # the row's memory is gone
        return []

    def ingest_form(self, L, e, rec, *, slot, stream=None):
        self.n_ingest += 1
        if self.fail_ingest_after is not None and self.n_ingest > self.fail_ingest_after:
            raise RuntimeError("no memory for the row")
        assert self.local_of(L, e) is None and self.state[L][slot] == FREE
        self.x.rows[L][slot] = rec["v"].clone()
        self.owner[L][slot], self.state[L][slot] = int(e), LANDED
        return slot

    def publish(self, L, e, *, stream=None):
        slot = self.local_of(L, e)
        self.x.g2l[L, int(e)] = slot
        self.state[L][slot] = LIVE
        return slot


class _Lib:
    def __init__(self):
        self.dev = torch.device("cpu")
        self.li = {L: L for L in range(LAYERS)}
        self.g2l = torch.full((LAYERS, E), -1, dtype=torch.int32)
        self.rows = {L: [torch.full((H,), float("nan")) for _ in range(CAP)] for L in range(LAYERS)}
        self.slab = 64

    def _prefill(self, layer, h, ids, w):
        """What the 1Cat call does: a routed lane whose expert stands in THIS layer's view adds w * (the bytes of its row); every other lane nothing."""
        out = torch.zeros(h.shape[0], H)
        g = self.g2l[int(layer)]
        for t in range(h.shape[0]):
            for k in range(ids.shape[1]):
                e = int(ids[t, k])
                if e < 0:
                    continue
                slot = int(g[e])
                if slot >= 0:
                    out[t] += float(w[t, k]) * self.rows[int(layer)][slot] * float(h[t].float().mean().abs() + 1.0)
        return out


def _world(residents=6):
    lib = _Lib()
    return lib, _Ing(lib, residents), _Form()


def _picture(lib, ing):
    return ({L: (ing.owner[L].tolist(), ing.state[L].tolist()) for L in range(LAYERS)}, lib.g2l.clone(),
            {L: torch.stack(lib.rows[L]).clone() for L in range(LAYERS)})


def _same_picture(a, b):
    return a[0] == b[0] and torch.equal(a[1], b[1]) and all(torch.equal(torch.nan_to_num(a[2][L], nan=7.0), torch.nan_to_num(b[2][L], nan=7.0))
                                                           for L in range(LAYERS))


def test_1_a_whole_layer_is_its_own_view_plus_pool_views_and_the_arena_comes_back(monkeypatch):
    lib, ing, form = _world()
    pic = _picture(lib, ing)
    r = VP.run(lib, ing, form, layer=7, rows=48, iters=2, top_k=K, hidden=H)
    # layer 7 holds 6 of 32 experts: 26 land in the rows of the residents of layers 0..4 (6 rows each; one row stays for the double)
    assert r["layer"] == 7 and r["own"] == 6 and r["landed"] == 26 and r["pool"] == [0, 1, 2, 3, 4] and r["views"] == 6
    assert r["cover"] and r["finite"] and r["resident_equal"] and r["double_equal"] is True and r["exact"]
    assert r["released"] == 30 and r["restored"] == 30 and r["file_reads"] == 26          # the placement's own reads
    assert form.stats["misses"] == 26 + 1 + 30, "the placement, the double, the way back -- every record through the store"
    assert r["full_ms"] > 0 and r["own_ms"] > 0 and len(r["view_ms"]) == 6
    assert _same_picture(pic, _picture(lib, ing)), "owner lists, states, the expert map and every row's bytes as before"
    assert not form.busy
    # the line names the figure the cut needs
    s = VP.line(r, rank=3, card="cuda:0")
    assert s.startswith("FORMHP-PF2B-V100PROBE rank=3") and "WHOLE LAYER full_ms p50=" in s and "a 16384-row piece" in s and "-> ok" in s


def test_2_the_sum_over_the_views_is_the_layers_expert_pass(monkeypatch):
    """Checked against the layer's records directly: every routed lane with ITS record, once."""
    lib, ing, form = _world()
    seen = {}
    real = lib._prefill

    def spy(layer, h, ids, w):
        seen["in"] = (h, ids, w)
        return real(layer, h, ids, w)

    lib._prefill = spy
    whole = {}
    orig_timed = VP._timed

    def timed(fn, dev, iters):
        got = fn()
        if isinstance(got, torch.Tensor) and "full" not in whole and len(seen) and got.shape[0] == 24:
            whole.setdefault("cands", []).append(got.clone())
        return orig_timed(fn, dev, iters)

    monkeypatch.setattr(VP, "_timed", timed)
    VP.run(lib, ing, form, layer=7, rows=24, iters=1, top_k=K, hidden=H)
    h, ids, w = seen["in"]
    want = torch.zeros(24, H)
    for t in range(24):
        for k in range(K):
            want[t] += float(w[t, k]) * _rec(7, int(ids[t, k])) * float(h[t].float().mean().abs() + 1.0)
    # the candidates: [own view alone, the whole layer, one view each ...] -- the whole layer is among them and equals the direct sum
    assert any(torch.allclose(c, want, atol=1e-5) for c in whole["cands"]), "the pooled sum is the layer's expert pass"
    assert not torch.allclose(whole["cands"][0], want, atol=1e-5), "its own view alone is only today's part"


def test_3_a_failure_inside_the_probe_is_named_and_the_arena_is_restored():
    lib, ing, form = _world()
    pic = _picture(lib, ing)
    form.none_for = {(7, e) for e in range(E) if ing.local_of(7, e) is None and e > 20}      # some records of the probed layer cannot be read
    with pytest.raises(VP.ProbeError) as ei:
        VP.run(lib, ing, form, layer=7, rows=16, iters=1, top_k=K, hidden=H)
    assert "the arena is restored and proven" in str(ei.value) or "no record" in str(ei.value)
    assert _same_picture(pic, _picture(lib, ing)) and not form.busy


def test_4_a_restore_that_cannot_be_proven_is_fatal():
    lib, ing, form = _world()
    ing.fail_ingest_after = 26 + 1 + 3          # the placement and the double land; the way back fails at its fourth row
    with pytest.raises(VP.ProbeRestoreError) as ei:
        VP.run(lib, ing, form, layer=7, rows=16, iters=1, top_k=K, hidden=H)
    assert "restore raised" in str(ei.value)


def test_5_nothing_is_touched_when_a_view_is_not_at_rest_or_the_pool_is_too_small():
    lib, ing, form = _world()
    ing.state[1][0] = LENT
    pic = _picture(lib, ing)
    with pytest.raises(VP.ProbeError) as ei:
        VP.run(lib, ing, form, layer=7, rows=16, iters=1, top_k=K, hidden=H)
    assert "not at rest" in str(ei.value) and _same_picture(pic, _picture(lib, ing)) and form.calls == 0
    lib, ing, form = _world(residents=3)        # 8 layers x 3 residents: 21 rows in the other views, 29 experts to land
    with pytest.raises(VP.ProbeError) as ei:
        VP.run(lib, ing, form, layer=7, rows=16, iters=1, top_k=K, hidden=H)
    assert "30 row(s) wanted, 21 found" in str(ei.value) and form.calls == 0
    with pytest.raises(VP.ProbeError):
        VP.run(lib, ing, form, layer=99, rows=16, iters=1, top_k=K, hidden=H)


def test_6_only_rows_that_carried_an_expert_are_used():
    """The card's free rows are backed only when an expert lands: the probe needs no VRAM of its own."""
    lib, ing, form = _world()
    used = []
    real = ing.ingest_form

    def spy(L, e, rec, *, slot, stream=None):
        used.append((L, slot))
        return real(L, e, rec, slot=slot, stream=stream)

    ing.ingest_form = spy
    VP.run(lib, ing, form, layer=7, rows=16, iters=1, top_k=K, hidden=H)
    assert used and all(slot < 6 for _L, slot in used), "rows 6 and 7 of every view were free before and stay free"


def test_7_the_switch_and_the_boot_hook(monkeypatch):
    monkeypatch.delenv(VP.ENV, raising=False)
    assert VP.setting() == "auto"
    monkeypatch.setenv(VP.ENV, "0")
    assert VP.setting() is None
    monkeypatch.setenv(VP.ENV, "41")
    assert VP.setting() == "41"
    lib, ing, form = _world()
    said = []
    # PeerSwapData keeps the card's arena io as ``io`` (Z1C56: the probe looked for ``arena_io`` and said nothing)
    peer = SimpleNamespace(experts=SimpleNamespace(lib=lib), control=SimpleNamespace(data=SimpleNamespace(io=SimpleNamespace(ing=ing, form=form))))
    got = {}

    def fake_run(lib_, ing_, form_, *, layer=None, rows=2048, iters=5, **kw):
        got.update(layer=layer, rows=rows, iters=iters)
        return {"layer": 41, "pool": [42], "own": 98, "landed": 414, "rows": rows, "views": 6, "full_ms": 30.0, "full_ms_min": 29.0, "view_ms": [5.0] * 6,
                "own_ms": 5.0, "own_ms_min": 4.9, "land_bytes": 414 * 2764880, "land_ms": 400.0, "ring_hits": 0, "file_reads": 414, "released": 490,
                "release_ms": 12.0, "restore_ms": 500.0, "restored": 490, "total_ms": 3000.0, "cover": True, "finite": True, "resident_equal": True,
                "double_equal": True, "exact": True}

    monkeypatch.setattr(VP, "run", fake_run)
    r = VP.at_member_boot(peer, rank=3, log=said.append)
    assert r is not None and got == {"layer": 41, "rows": 64, "iters": 5} and len(said) == 1          # rows capped by the library's slab
    assert "WHOLE LAYER full_ms p50=30.00" in said[0] and "= 240 ms a 16384-row piece" not in said[0] and "ms a 16384-row piece" in said[0]
    # a 3080 member (Marlin arenas, no 1Cat library): not this probe's card
    assert VP.at_member_boot(SimpleNamespace(experts=SimpleNamespace(arenas=object()), control=None), rank=1, log=said.append) is None and len(said) == 1
    # no form store: said, nothing run
    peer2 = SimpleNamespace(experts=SimpleNamespace(lib=lib), control=SimpleNamespace(data=SimpleNamespace(arena_io=SimpleNamespace(ing=ing, form=None))))
    assert VP.at_member_boot(peer2, rank=4, log=said.append) is None and "no form store" in said[-1]
    # a 1Cat member whose data plane is not found: SAID, never silent
    peer3 = SimpleNamespace(experts=SimpleNamespace(lib=lib), control=SimpleNamespace(data=SimpleNamespace(other=1)))
    assert VP.at_member_boot(peer3, rank=4, log=said.append) is None and "swap data plane was not found" in said[-1] and "other" in said[-1]
    # a named failure: the member boots on; a restore that cannot be proven: fatal
    monkeypatch.setattr(VP, "run", lambda *a, **k: (_ for _ in ()).throw(VP.ProbeError("layer 41: 3 record(s) missing")))
    assert VP.at_member_boot(peer, rank=3, log=said.append) is None and "NOT MEASURED" in said[-1]
    monkeypatch.setattr(VP, "run", lambda *a, **k: (_ for _ in ()).throw(VP.ProbeRestoreError("the slot lists differ")))
    with pytest.raises(VP.ProbeRestoreError):
        VP.at_member_boot(peer, rank=3, log=said.append)
    monkeypatch.setenv(VP.ENV, "0")
    monkeypatch.setattr(VP, "run", fake_run)
    assert VP.at_member_boot(peer, rank=3, log=said.append) is None
