# SPDX-License-Identifier: Apache-2.0
"""formhp-w64-1103 ROOM-CAP SEARCH: ``ChunkFit.room_cap_bytes`` finds the same cap with a bounded number of prices.

Boot 230at (desk/formhp-b230-1101 @ 5d5ab8d59, boot_weg2_dkrnfnvfp4bbar1sw311030415_5d5ab8d59e_1103_041522.D.log, TP0): FORMHP-PFGAP passes 120-145
``room_ms=915-1366 grow_ms=0.0`` and FEATURE-EFFECT room-churn ``grows=0 givebacks=0`` -- the room call changed nothing and cost a
second per pass. l.40949: ``host expert slots give 11616 MiB (was 11615) for a 16384-row chunk (fits 4160, remaining 255369) -> ok (lend cap 11616 MiB:
ceiling (no chunk count fits it))``; l.38272 ``a 1254 ms, b 154.1 ms/1k rows, 0.18 ms/MiB lent``. With 11616 MiB held (> the old 0.25 cap) the
loop's ``lend <= old`` break never fires: it priced every chunk count c = 1 .. rem/64 (4k-11k effective_need_bytes calls). The room_ms fell with the
rest (1366 ms at pass 120 -> 960 ms at pass 137, ~4160 rows per pass) -- a scan linear in the rest.

The reference below is the loop as it was (5d5ab8d59); the search must return the identical cap and decision text.

CPU only, plain pytest, never -n.
"""

from __future__ import annotations

import os
import random
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

MIB = 1 << 20


class _Arena:
    def __init__(self, slots_boot=160, mib_per_slot=85.4):
        self.slots_boot, self.mps = slots_boot, mib_per_slot

    def mapped(self, k):
        return int(int(k) * self.mps * MIB)


def _reference(f, ex, held, target, remaining):
    """``ChunkFit.room_cap_bytes`` at 5d5ab8d59 (formhp-latte-1029 93b1b1063 / lendcopy2-1030), verbatim after the adaptive-cap switch."""
    mapped = int(ex.arena.mapped(int(ex.arena.slots_boot)))
    old = int(cf.ROOM_MAX_ARENA_FRAC * mapped)
    hi = cf.room_ceiling_bytes(ex)
    rem = max(0, int(remaining))
    line = cf.chunk_line()
    if line is None or rem <= 0:
        return hi, ("ceiling (prefill line not measured)" if line is None else "ceiling")
    a, b = line
    per_mib = f.room_cost_ms_per_mib
    budget = int(f._avail) - cf.plan_line_mib() * MIB
    hull = f.demand_fit()
    best = None
    n_max = -(-rem // max(int(f.page), 1))
    c = 1
    while c <= n_max:
        w = min(int(f.cap), -(-(-(-rem // c)) // f.page) * f.page)
        need = cf.effective_need_bytes(f._room_price_rows(w, rem) if c == 1 else w, f.sample, mib_per_row=f.demand_mib_per_row, fit=hull)
        lend = int(held) + max(0, int(need) - budget) + (f._room_drift_bytes(w, rem) if c == 1 else 0)
        chunks = -(-rem // max(w, 1))
        if lend <= hi:
            cost = chunks * a + b * rem + per_mib * (lend / MIB) + f._lend_conv_ms(ex, int(lend) - int(held))
            if best is None or cost < best[0]:
                best = (cost, lend, chunks)
        if lend <= old:
            break
        c = max(c + 1, chunks + 1)
    if best is None:
        return hi, "ceiling (no chunk count fits it)"
    cap = max(old, int(best[1]))
    return cap, (f"priced: {best[2]} chunk(s), lend {best[1] // MIB} MiB, {best[0]:.0f} ms "
                 f"(a {a:.0f} ms, b {b * 1e3:.1f} ms/1k rows, {per_mib:.2f} ms/MiB lent)")


def _setup(monkeypatch, need_mib, *, ceiling_mib=11616, avail_mib=9370, line=(1254.0, 0.1541), per_mib=0.18, cap=16384, page=64,
           arena=None):
    calls = {"n": 0}

    def need(rows, *a, **k):
        calls["n"] += 1
        return int(need_mib(int(rows)) * MIB)

    monkeypatch.setattr(cf, "effective_need_bytes", need)
    monkeypatch.setattr(cf, "chunk_line", lambda points=None: line)
    monkeypatch.setattr(cf, "room_ceiling_bytes", lambda ex: int(ceiling_mib * MIB))
    monkeypatch.setattr(cf, "plan_line_mib", lambda: 1024)
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_ADAPTIVE_CAP", "1")
    f = cf.ChunkFit(cap, page)
    f._avail = int(avail_mib * MIB)
    f.room_cost_ms_per_mib = per_mib
    ex = types.SimpleNamespace(arena=arena or _Arena())
    return f, ex, calls


def _pre_fix_price(w):
    """The 230at price after PASS id=125 (l.41286): ratio 2.5162 MiB/row + ctx + outside 8049 - kept credit 187 + kv staging 256."""
    return 2.5162 * w + 26 + 8049 - 187 + 256


def _post_fix_price(w):
    """The same card with the outside / WIDEN terms of the pass's own peak: k=1 outside <= 1222 inside the kept 2560-row pool, a fresh wider pass at
    max(ratio + ctx + k=2 outside 834, 1.0691 MiB/row) + staging 336."""
    if w <= 2560:
        return 2.5162 * w + 122 + 1222 + 256 - 2347
    return max(2.5162 * w + 122 + 834, 1.0691 * w) + 336


@pytest.mark.parametrize("price", [_pre_fix_price, _post_fix_price], ids=["pre-fix-price", "post-fix-price"])
@pytest.mark.parametrize("remaining", [255369, 725671])
def test_repro_230at_room_cap_same_cap_and_bounded_prices(monkeypatch, price, remaining):
    f, ex, calls = _setup(monkeypatch, price)
    held = 11616 * MIB
    calls["n"] = 0
    ref = _reference(f, ex, held, 16384, remaining)
    ref_calls = calls["n"]
    calls["n"] = 0
    cap = f.room_cap_bytes(ex, held, 16384, remaining)
    assert (cap, f.last_room_cap[1]) == ref
    assert ref_calls >= remaining // 64 - remaining // 16384 - 2  # the full scan: every chunk count past the cap-wide ones (3976 / 11295 prices)
    # ~0.32 ms per price on the scheduler thread (pass 120: 1366 ms for ~4250 counts): <= 30 prices keeps the room call under 10 ms
    assert calls["n"] <= 30, (calls["n"], ref_calls)  # RED before (the scan itself): 3976 / 11295
    print(f"W64-ROOMCAP remaining={remaining} {price.__name__}: prices {ref_calls} -> {calls['n']}, cap {cap // MIB} MiB ({f.last_room_cap[1]})")


def test_the_held_room_below_old_still_ends_at_the_first_count_under_old(monkeypatch):
    f, ex, calls = _setup(monkeypatch, _post_fix_price)
    for held_mib in (0, 1000, 3000):
        ref = _reference(f, ex, held_mib * MIB, 16384, 255369)
        assert (f.room_cap_bytes(ex, held_mib * MIB, 16384, 255369), f.last_room_cap[1]) == ref


def _random_monotone(rng):
    base = rng.uniform(-3000, 9000)
    slope = rng.uniform(0.0, 4.5)
    jumps = sorted((rng.randrange(64, 16384), rng.uniform(0, 4000)) for _ in range(rng.randrange(0, 4)))
    flat = rng.random() < 0.2

    def need(w):
        v = base + (0.0 if flat else slope * w)
        for at, up in jumps:
            if w > at:
                v += up
        return v
    return need


def test_randomised_monotone_prices_give_the_reference_result(monkeypatch):
    """Every monotone price (the contract of effective_need_bytes that fit_rows already bisects on), any held / ceiling / old / line / rest:
    the identical cap and text as the full scan."""
    rng = random.Random(1103)
    for i in range(400):
        page = rng.choice((64, 128, 256))
        cap = page * rng.randrange(4, 129)
        f, ex, calls = _setup(monkeypatch, _random_monotone(rng), ceiling_mib=rng.uniform(500, 15000), avail_mib=rng.uniform(0, 12000),
                              line=(rng.choice((0.0, rng.uniform(1, 2000))), rng.uniform(0, 0.5)), per_mib=rng.choice((0.0, rng.uniform(0, 2))),
                              cap=cap, page=page, arena=_Arena(slots_boot=rng.randrange(20, 200), mib_per_slot=rng.uniform(20, 120)))
        held = int(rng.uniform(0, 14000) * MIB)
        remaining = rng.randrange(1, 60000)
        ref = _reference(f, ex, held, cap, remaining)
        got = (f.room_cap_bytes(ex, held, cap, remaining), f.last_room_cap[1])
        assert got == ref, (i, got, ref)
