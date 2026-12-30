# SPDX-License-Identifier: Apache-2.0
"""formhp-pfpy-1028: the prefill cold split without a Python call per (card, row) -- bit-identical to the old solve.

Finding (formb141 ``boot_..._66f9f8dbdd_1028_110132.D.log``, 6 agents): 79 of 93 prefill rounds in 5 min were < 2048 rows,
~870 ms each, every decode seat waiting meanwhile. round 7439 (465 rows, routed): FORMHP-PFPY ``assign_ms=76.8`` of py_ms 282.9.
The host-side Python of ``HostPeerCold.assign`` (48 layers, 233 CPU rows a layer, ~70 routed cold rows, top-10, 465 rows):
20.3 ms a round on the desk (CPU tensors, no device sync), 70 % of it ``waterfill`` -- a lambda + ``Terms.cost`` + the
eligibility count per (card, row) -- and a torch scalar index per routed row for the counts. Now: ``waterfill_mat`` on the
window's cost / readability matrices (one numpy pass in ``HostPeerCold._split``), the counts from numpy, and ONE device read
per routed window (the boolean-mask index was a second sync for its size): 11.4 ms a round.

Pinned here: ``waterfill_mat`` == ``waterfill`` exactly (splits and finish times, 400 random windows incl. probe, caps of 0,
host-only rows, routed ties); a routed ``HostPeerCold.assign`` gives the old split; the shifted bincount gives the old counts.
CPU only, one file, plain pytest, never -n.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import torch

from flliper.srt.layers.moe import formhp_peer_cold as PC
from flliper.srt.layers.moe import formhp_pfbal as PB
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


def _case(rng):
    n = 3
    m = int(rng.integers(0, 120))
    rows = sorted(rng.choice(400, size=m, replace=False).tolist()) if m else []
    rng.shuffle(rows)
    fixed = [float(x) for x in rng.choice([0.0, 1.25, 17.75, 300.0], size=n)] if rng.random() < 0.5 else \
        [float(x) for x in rng.random(n) * 30]
    if rng.random() < 0.5:  # stream-all: one cost per card
        per = [float(x) for x in rng.choice([0.1881, 0.1813, 0.1904, 0.2], size=n)]
        cost = lambda c, r, per=per: per[c]  # noqa: E731
    else:  # routed: per expert + per lookup x an integer count (ties likely)
        per = [float(x) for x in rng.random(n) * 0.2]
        comp = [float(x) for x in rng.random(n) * 0.01]
        cnt = {r: float(rng.integers(1, 6)) for r in rows}
        cost = lambda c, r, per=per, comp=comp, cnt=cnt: per[c] + comp[c] * float(cnt.get(r, 0.0))  # noqa: E731
    caps = [1 << 30] + [int(x) for x in rng.choice([0, 1, 5, 32, 64], size=n - 1)]
    k = int(rng.integers(0, 400))
    eligible = None if rng.random() < 0.3 else (lambda c, r, k=k: c == PC.CARD_HOST or r < k)
    probe = int(rng.choice([0, 1, 2]))
    return rows, fixed, cost, caps, eligible, probe


def test_waterfill_mat_is_bit_identical_to_waterfill():
    rng = np.random.default_rng(1028)
    for _ in range(400):
        rows, fixed, cost, caps, eligible, probe = _case(rng)
        want = PB.waterfill(rows, fixed, cost, caps, eligible=eligible, probe=probe)
        cmat = [[cost(c, r) for r in rows] for c in range(3)]
        emat = None if eligible is None else [[bool(eligible(c, r)) for r in rows] for c in range(3)]
        got = PB.waterfill_mat(rows, fixed, cmat, emat, caps, probe=probe)
        assert got[0] == want[0] and got[1] == want[1]


class _E:
    sg = su = sd = 1.0


def _pc(R=233, SH=111, L=4):
    sh = PC.create_local({"layers": L, "rows": R, "gu_shape": (1,), "down_shape": (1,), "size": 8 << 20, "expert_bytes": 128})
    sh.offs[:] = 0
    sh.offs[:, SH:, :] = -1
    pc = PC.HostPeerCold(sh, layers=L, stream_all_min=1 << 30)
    pc.stream_all_host_only = False
    tab = PC.RateModel().table()
    for c in range(3):
        tab[c, PC.ST_N] = 1
    tab[PC.CARD_P1, PC.ST_CAP] = tab[PC.CARD_P2, PC.ST_CAP] = 64
    pc.rates.table = lambda: tab.copy()
    pc.bal = PB.PfBal(cuda=False, emit=lambda line: None, rt_on=True, copy_mode="stall", dense_overlap=0.0, hostside=True)
    pc.bal.est.lat_ms = 5.3
    return pc, sh, tab, [_E() for _ in range(R)]


def test_routed_assign_gives_the_old_split_and_counts():
    rng = np.random.default_rng(7439)
    pc, sh, tab, arena = _pc()
    T, K, R = 465, 10, len(arena)
    for layer in range(4):
        s = np.full((T, K), -1, dtype=np.int32)
        m = rng.random((T, K)) < 0.17
        s[m] = rng.integers(0, R, size=int(m.sum()))
        slots = torch.from_numpy(s)
        pc.assign(layer, 100 + layer, slots, arena, T, stream=True, n_cold=5)
        got = pc.last[layer]
        # the old path: masked bincount, torch scalar counts, waterfill with the eligibility lambda
        live = slots[slots >= 0].to(torch.int64)
        bc = torch.bincount(live, minlength=R)
        rows = [int(r) for r in torch.nonzero(bc).reshape(-1).tolist()]
        counts = {r: float(bc[r]) for r in rows}
        terms = pc.bal.terms(pc._tab, T, counts, rt_T=pc._rt_ab[0] + pc._rt_ab[1] * T)
        offs = sh.offs[layer]
        want, fin = PB.waterfill(rows, terms.fixed, terms.cost, [int(tab[c, PC.ST_CAP]) for c in range(3)],
                                 eligible=lambda c, r: c == PC.CARD_HOST or (r < sh.R and offs[r, 0] >= 0),
                                 probe=int(pc.bal.probe))
        assert got == want
        assert pc.finish_of(layer) == [float(v) for v in fin]
    # an all-cold-free window: no rows, the stamp only
    pc.assign(0, 200, torch.full((T, K), -1, dtype=torch.int32), arena, T, stream=True, n_cold=5)
    assert all(v == [] for v in pc.last[0].values())


def test_assign_takes_the_cpu_splits_host_counts_without_a_device_read(monkeypatch):
    """formhp-pfpy-1028: a routed window whose CPU split already read its slots to the host hands the streamed rows' counts to
    the peer split -- the same split, no second bincount / device read of the same slots (48 syncs a routed round less)."""
    rng = np.random.default_rng(465)
    T, K = 465, 10
    ref, _sh, _tab, arena = _pc()
    R = len(arena)
    s = np.full((T, K), -1, dtype=np.int32)
    m = rng.random((T, K)) < 0.17
    s[m] = rng.integers(0, R, size=int(m.sum()))
    slots = torch.from_numpy(s)
    ref.assign(0, 300, slots, arena, T, stream=True, n_cold=5)
    want = ref.last[0]
    live = s[s >= 0]
    bc = np.bincount(live, minlength=R)
    counts_host = {int(r): float(bc[r]) for r in np.flatnonzero(bc)}
    pc, _sh2, _tab2, _arena2 = _pc()

    def no_read(*a, **k):
        raise AssertionError("assign read the slots again although the CPU split counted them")

    monkeypatch.setattr(PC.torch, "bincount", no_read)
    pc.assign(0, 300, slots, arena, T, stream=True, n_cold=5, counts_host=counts_host)
    assert pc.last[0] == want
    pc.assign(1, 301, slots, arena, T, stream=True, n_cold=5, counts_host={})  # the split found no live cold lookup
    assert all(v == [] for v in pc.last[1].values())
