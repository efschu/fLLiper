"""Form B WP12 part 2: the adaptive swap executor (CPU only).

Acceptance (design nf-formb-design-1025 §6 row WP12 plus the change of 25.10.:
strict order host > peers > CPU, peer -> host promotions by direct P2P):

* simulation over a drifting Zipf per layer: counts per tier invariant, every
  expert in exactly one tier, host-tier hit rate rises monotonically toward the
  oracle bound, strict order holds after convergence, bytes moved per step <=
  cap, P2P path for host<->peer pairs, no swap planned while a graph capture is
  flagged;
* the copy programs actually move the right bytes (TorchCopyBackend on CPU
  tensors, relayout = byte reversal so a missing relayout is caught).
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

import unittest

import numpy as np
import torch

from flliper.srt.layers.moe.expert_heat_migration import (
    DEFAULT_TIER_CLASS,
    TIER_CPU,
    TIER_HOST,
    TIER_PEER1,
    TIER_PEER2,
    HeatMigrationConfig,
    TieredSwap,
)
from flliper.srt.layers.moe.formhp_swaps import (
    EXPERT_LAYER_BYTES_NVFP4,
    GPU_TIERS,
    STAGE_A,
    STAGE_B,
    CopyKind,
    RecordingBackend,
    SwapExecutor,
    SwapExecutorConfig,
    TierTables,
    TorchCopyBackend,
    build_pair_ops,
    check_tier_invariants,
)
from flliper.test.test_utils import CustomTestCase

CAP = {TIER_HOST: 92, TIER_PEER1: 137, TIER_PEER2: 131, TIER_CPU: 152}  # design §2.3
B = EXPERT_LAYER_BYTES_NVFP4


def _zipf(n=512, s=1.0):
    w = 1.0 / np.arange(1, n + 1) ** s
    return w / w.sum()


class _World:
    """Drifting Zipf popularity per layer + oracle bounds."""

    def __init__(self, n_layers, seed, s=1.0):
        self.rng = np.random.default_rng(seed)
        self.L = n_layers
        self.w = _zipf(512, s)
        # perm[l][rank] = expert id holding that popularity rank
        self.perm = np.stack([self.rng.permutation(512) for _ in range(n_layers)])
        self._refresh()

    def _refresh(self):
        self.p = np.zeros((self.L, 512))
        for l in range(self.L):
            self.p[l, self.perm[l]] = self.w

    def drift(self, k=30, top=250):
        for l in range(self.L):
            ranks = self.rng.choice(top, size=k, replace=False)
            self.perm[l, ranks] = self.perm[l, self.rng.permutation(ranks)]
        self._refresh()

    def stale_order(self, sigma):
        """Best-first expert order from a stale/noisy ranking of the true heat."""
        order = []
        for l in range(self.L):
            noisy = np.log(self.p[l]) + self.rng.normal(0, sigma, 512)
            order.append(np.argsort(-noisy, kind="stable"))
        return np.stack(order)

    def mass(self, tables, tiers):
        m = 0.0
        t = np.asarray(tables.tier_of)
        for l in range(self.L):
            m += self.p[l][np.isin(t[l], tiers)].sum()
        return m / self.L

    def oracle(self, n_best):
        return float(np.sort(self.w)[::-1][:n_best].sum())


def _exec(world, order, *, cap_bytes=None, p2p_ok=lambda a, b: True, capture=None, max_swaps=8):
    tables = TierTables.initial(world.L, 512, CAP, order)
    hcfg = HeatMigrationConfig(
        enabled=True,
        period_forwards=1,
        min_observations=1,
        decay=0.5,
        hysteresis=0.25,
        min_gain=8.0,
        max_swaps=max_swaps,
    )
    cfg = SwapExecutorConfig(
        heat=hcfg,
        max_bytes_per_step=cap_bytes if cap_bytes is not None else 48 * 2 * B,
    )
    ex = SwapExecutor(
        tables, cfg, RecordingBackend(), graph_capture_active=capture, p2p_ok=p2p_ok
    )
    return tables, ex


def _feed(world, ex, n_lookups, rng, exact):
    for l in range(world.L):
        if exact:
            counts = {int(e): float(world.p[l, e] * n_lookups) for e in range(512)}
        else:
            c = rng.multinomial(n_lookups, world.p[l])
            nz = np.nonzero(c)[0]
            counts = {int(e): int(c[e]) for e in nz}
        ex.observe_counts(l, counts)


def _strict_order_holds(tables, world, n_lookups, hyst, min_gain):
    """Planner fixed point on the TRUE heat: no admissible pair is left."""
    t = np.asarray(tables.tier_of)
    cls = np.array(DEFAULT_TIER_CLASS)
    for l in range(world.L):
        heat = world.p[l] * n_lookups
        c = cls[t[l]]
        for u in range(3):
            for lo in range(u + 1, 3):
                if not ((c == u).any() and (c == lo).any()):
                    continue
                mn, mx = heat[c == u].min(), heat[c == lo].max()
                if not (mx <= mn * (1 + hyst) or mx - mn < min_gain):
                    return False, (l, u, lo, mn, mx)
    return True, None


class TestTables(CustomTestCase):
    def test_initial_satisfies_invariants_and_dtypes(self):
        order = np.stack([np.random.default_rng(l).permutation(512) for l in range(3)])
        tb = TierTables.initial(3, 512, CAP, order)
        check_tier_invariants(tb, CAP)
        self.assertEqual(tb.tier_of.dtype, np.uint8)
        self.assertEqual(tb.slot_of.dtype, np.int16)
        self.assertEqual(tb.cpu_row.dtype, np.int32)
        self.assertEqual(tb.tier_counts(0), CAP)

    def test_invariant_checker_catches_corruption(self):
        tb = TierTables.initial(1, 512, CAP)
        tb.slot_of[0, 0] = tb.slot_of[0, 1]  # duplicate slot
        with self.assertRaises(AssertionError):
            check_tier_invariants(tb, CAP)


class TestPairPrograms(CustomTestCase):
    def setUp(self):
        self.tb = TierTables.initial(1, 512, CAP)
        # ids: host 0..91, peer1 92..228, peer2 229..359, cpu 360..511
        self.host, self.peer1, self.peer2, self.cpu = 5, 100, 300, 400

    def _swap(self, up, dn):
        t = self.tb.tier_of[0]
        return TieredSwap(up, dn, int(t[up]), int(t[dn]), 1.0)

    def test_host_peer_pair_is_direct_p2p(self):
        prog = build_pair_ops(self.tb, 0, self._swap(self.peer1, self.host), B)
        self.assertEqual(prog.path, "p2p")
        self.assertEqual(prog.link_bytes, 2 * B)
        kinds = [o.kind for o in prog.ops if o.phase == 0]
        self.assertEqual(kinds, [CopyKind.P2P, CopyKind.P2P])
        # no host-RAM hop anywhere in the program
        self.assertFalse(
            any(o.kind in (CopyKind.H2D, CopyKind.D2H) for o in prog.ops)
        )

    def test_peer_cpu_and_host_cpu_pairs_are_h2d_d2h_with_relayout(self):
        for gpu_e in (self.host, self.peer1, self.peer2):
            prog = build_pair_ops(self.tb, 0, self._swap(self.cpu, gpu_e), B)
            self.assertEqual(prog.path, "h2d_d2h")
            kinds = sorted(o.kind.value for o in prog.ops)
            self.assertEqual(
                kinds, sorted(["h2d", "d2h", "relayout_c2g", "relayout_g2c"])
            )
            self.assertEqual(prog.link_bytes, 2 * B)
            # read-out phase precedes landing phase
            self.assertTrue(
                all(o.phase == 0 for o in prog.ops if o.kind in (CopyKind.D2H, CopyKind.RELAYOUT_C2G))
            )

    def test_no_peer_access_degrades_to_named_ram_bounce(self):
        prog = build_pair_ops(
            self.tb, 0, self._swap(self.peer1, self.host), B, p2p_ok=lambda a, b: False
        )
        self.assertEqual(prog.path, "ram_bounce")
        self.assertEqual(prog.link_bytes, 4 * B)

    def test_stale_plan_rejected(self):
        with self.assertRaises(ValueError):
            build_pair_ops(self.tb, 0, TieredSwap(100, 5, TIER_CPU, TIER_HOST, 1.0), B)

    def test_phase_hazard_freedom(self):
        # No op of phase 1 writes a location another op of the same pair reads in
        # phase 1, and phase 0 never writes a real (non-staging) slot.
        for up, dn in (
            (self.peer1, self.host),
            (self.peer2, self.host),
            (self.cpu, self.host),
            (self.cpu, self.peer1),
        ):
            for ok in (True, False):
                prog = build_pair_ops(self.tb, 0, self._swap(up, dn), B, p2p_ok=lambda a, b, ok=ok: ok)
                for o in prog.ops:
                    if o.phase == 0:
                        self.assertIn(o.dst_slot, (STAGE_A, STAGE_B))
                p1_reads = {(o.src_tier, o.src_slot) for o in prog.ops if o.phase == 1}
                p1_writes = [(o.dst_tier, o.dst_slot) for o in prog.ops if o.phase == 1]
                self.assertFalse(p1_reads & set(p1_writes))
                self.assertEqual(len(p1_writes), len(set(p1_writes)))


class TestCopyCorrectness(CustomTestCase):
    """The copy programs move the right bytes (CPU tensors stand in for the cards)."""

    NB = 16  # bytes per expert-layer in the model

    def _build(self, n_layers=3, n_experts=40, caps=None, p2p=True):
        caps = caps or {TIER_HOST: 6, TIER_PEER1: 10, TIER_PEER2: 8, TIER_CPU: 16}
        rng = np.random.default_rng(1)
        order = np.stack([rng.permutation(n_experts) for _ in range(n_layers)])
        tb = TierTables.initial(n_layers, n_experts, caps, order)
        # identity pattern of (layer, expert): bytes = f(l, e, i)
        def pattern(l, e):
            return ((torch.arange(self.NB, dtype=torch.int64) * 7 + l * 131 + e * 17) % 251).to(torch.uint8)

        arenas = {
            t: torch.zeros(n_layers, caps[t], self.NB, dtype=torch.uint8) for t in caps
        }
        for l in range(n_layers):
            for e in range(n_experts):
                t = int(tb.tier_of[l, e])
                if t == TIER_CPU:
                    # CPU layout = byte-reversed
                    arenas[t][l, tb.cpu_row[l, e]] = pattern(l, e).flip(0)
                else:
                    arenas[t][l, tb.slot_of[l, e]] = pattern(l, e)
        scratch = {t: torch.zeros(self.NB, dtype=torch.uint8) for t in GPU_TIERS}
        pin = {STAGE_A: torch.zeros(self.NB, dtype=torch.uint8), STAGE_B: torch.zeros(self.NB, dtype=torch.uint8)}

        def view(tier, layer, addr):
            return arenas[tier][layer, addr]

        def stage(tier, which):
            return pin[which] if tier == TIER_CPU else scratch[tier]

        def flip(src, dst):
            dst.copy_(src.flip(0))

        backend = TorchCopyBackend(view, stage, relayout_c2g=flip, relayout_g2c=flip)
        return tb, caps, arenas, pattern, backend

    def _verify(self, tb, caps, arenas, pattern):
        for l in range(tb.n_layers):
            for e in range(tb.n_experts):
                t = int(tb.tier_of[l, e])
                if t == TIER_CPU:
                    got = arenas[t][l, tb.cpu_row[l, e]].flip(0)
                else:
                    got = arenas[t][l, tb.slot_of[l, e]]
                self.assertTrue(torch.equal(got, pattern(l, e)), (l, e, t))

    def test_every_route_moves_the_right_bytes(self):
        tb, caps, arenas, pattern, backend = self._build()
        from flliper.srt.layers.moe.formhp_swaps import apply_pair_edit

        def exp_in(layer, tier):
            return int(np.nonzero(tb.tier_of[layer] == tier)[0][0])

        for l, (t_up, t_dn) in enumerate(
            [(TIER_PEER1, TIER_HOST), (TIER_CPU, TIER_PEER2), (TIER_CPU, TIER_HOST)]
        ):
            up, dn = exp_in(l, t_up), exp_in(l, t_dn)
            sw = TieredSwap(up, dn, t_up, t_dn, 1.0)
            prog = build_pair_ops(tb, l, sw, self.NB)
            backend.run_pair(prog)
            apply_pair_edit(tb, prog)
        self._verify(tb, caps, arenas, pattern)
        check_tier_invariants(tb, caps)

    def test_bounce_path_moves_the_right_bytes(self):
        tb, caps, arenas, pattern, backend = self._build()
        from flliper.srt.layers.moe.formhp_swaps import apply_pair_edit

        up = int(np.nonzero(tb.tier_of[0] == TIER_PEER2)[0][0])
        dn = int(np.nonzero(tb.tier_of[0] == TIER_HOST)[0][0])
        prog = build_pair_ops(
            tb, 0, TieredSwap(up, dn, TIER_PEER2, TIER_HOST, 1.0), self.NB,
            p2p_ok=lambda a, b: False,
        )
        self.assertEqual(prog.path, "ram_bounce")
        backend.run_pair(prog)
        apply_pair_edit(tb, prog)
        self._verify(tb, caps, arenas, pattern)

    def test_executor_end_to_end_bytes_follow_tables(self):
        tb, caps, arenas, pattern, backend = self._build(n_layers=3, n_experts=40)
        # Heat: make every layer's CPU/peer experts hotter than host ones.
        hcfg = HeatMigrationConfig(
            enabled=True, period_forwards=1, min_observations=1, decay=0.5,
            hysteresis=0.1, min_gain=1.0, max_swaps=4,
        )
        ex = SwapExecutor(
            tb,
            SwapExecutorConfig(heat=hcfg, expert_bytes=self.NB, max_bytes_per_step=10 * 2 * self.NB),
            backend,
        )
        rng = np.random.default_rng(9)
        w = 1.0 / np.arange(1, 41)
        w /= w.sum()
        perms = [rng.permutation(40) for _ in range(3)]
        for _ in range(60):
            for l in range(3):
                p = np.zeros(40)
                p[perms[l]] = w
                c = rng.multinomial(4000, p)
                ex.observe_counts(l, {int(e): int(c[e]) for e in np.nonzero(c)[0]})
            ex.step()
        self.assertGreater(ex.stats.swaps, 0)
        self._verify(tb, caps, arenas, pattern)
        check_tier_invariants(tb, caps)


class TestExecutorBehaviour(CustomTestCase):
    def test_no_planning_while_graph_capture_flagged(self):
        w = _World(4, seed=1)
        flag = {"on": True}
        tb, ex = _exec(w, w.stale_order(1.0), capture=lambda: flag["on"])
        before = (tb.tier_of.copy(), tb.slot_of.copy(), tb.cpu_row.copy())
        rng = np.random.default_rng(0)
        for _ in range(5):
            _feed(w, ex, 20000, rng, exact=False)
            rep = ex.step()
            self.assertEqual(rep.refused, "graph_capture")
        self.assertEqual(ex.stats.plan_calls, 0)  # the planner was never asked
        self.assertEqual(ex.stats.swaps, 0)
        self.assertEqual(ex.backend.events, [])  # nothing issued, no fence, no publish
        self.assertTrue(np.array_equal(before[0], tb.tier_of))
        self.assertTrue(np.array_equal(before[1], tb.slot_of))
        self.assertTrue(np.array_equal(before[2], tb.cpu_row))
        # capture ends: planning resumes, with the heat that kept accumulating
        flag["on"] = False
        rep = ex.step()
        self.assertIsNone(rep.refused)
        self.assertGreater(ex.stats.plan_calls, 0)
        self.assertGreater(len(rep.programs), 0)

    def test_event_order_copies_fence_publish(self):
        w = _World(2, seed=2)
        tb, ex = _exec(w, w.stale_order(1.5))
        _feed(w, ex, 20000, np.random.default_rng(0), exact=True)
        rep = ex.step()
        kinds = [k for k, _ in ex.backend.events]
        self.assertGreater(len(rep.programs), 0)
        self.assertEqual(kinds[-2:], ["fence", "publish"])
        self.assertTrue(all(k == "pair" for k in kinds[:-2]))

    def test_byte_cap_defers_and_layers_complete_later(self):
        w = _World(6, seed=3)
        cap = 6 * 2 * B  # 6 pairs per step
        tb, ex = _exec(w, w.stale_order(1.5), cap_bytes=cap)
        rng = np.random.default_rng(0)
        saw_deferred = False
        for _ in range(400):
            _feed(w, ex, 20000, rng, exact=True)
            rep = ex.step()
            self.assertLessEqual(rep.link_bytes, cap)
            saw_deferred |= rep.deferred > 0
            if not rep.programs and rep.deferred == 0 and ex.stats.steps > 20:
                break
        self.assertTrue(saw_deferred)
        ok, info = _strict_order_holds(tb, w, 20000, 0.25, 8.0)
        self.assertTrue(ok, info)

    def test_cap_smaller_than_a_pair_is_refused(self):
        tb = TierTables.initial(1, 512, CAP)
        with self.assertRaises(ValueError):
            SwapExecutor(tb, SwapExecutorConfig(max_bytes_per_step=B))

    def test_pinned_expert_stays(self):
        w = _World(1, seed=4)
        order = w.stale_order(0.5)
        tables = TierTables.initial(1, 512, CAP, order)
        pad = int(np.nonzero(tables.tier_of[0] == TIER_HOST)[0][-1])  # a host expert
        cfg = SwapExecutorConfig(
            heat=HeatMigrationConfig(enabled=True, period_forwards=1, min_observations=1,
                                     decay=0.5, hysteresis=0.25, min_gain=8.0, max_swaps=8),
            pinned={0: frozenset({pad})},
        )
        ex = SwapExecutor(tables, cfg)
        w.p[0, pad] = 0.0  # make the pinned expert cold: it would be the first victim
        for _ in range(60):
            _feed(w, ex, 20000, np.random.default_rng(0), exact=True)
            ex.step()
        self.assertEqual(int(tables.tier_of[0, pad]), TIER_HOST)


class TestDriftingZipfSimulation(CustomTestCase):
    N = 20000  # lookups per layer per step (a window of a few hundred forwards x 40)

    def _run_phase(self, w, tb, ex, rng, steps, exact, host_trace, gpu_trace, cap_bytes, counts_ref):
        for _ in range(steps):
            _feed(w, ex, self.N, rng, exact)
            rep = ex.step()
            self.assertIsNone(rep.refused)
            self.assertLessEqual(rep.link_bytes, cap_bytes)
            for l in range(w.L):
                self.assertEqual(tb.tier_counts(l), counts_ref)
            host_trace.append(w.mass(tb, [TIER_HOST]))
            gpu_trace.append(w.mass(tb, list(GPU_TIERS)))

    def test_exact_heat_strictly_monotone_to_oracle_and_ordered(self):
        L = 12
        w = _World(L, seed=7)
        tb, ex = _exec(w, w.stale_order(1.2), cap_bytes=24 * 2 * B)
        rng = np.random.default_rng(0)
        host, gpu = [], []
        h0, g0 = w.mass(tb, [TIER_HOST]), w.mass(tb, list(GPU_TIERS))
        self._run_phase(w, tb, ex, rng, 160, True, host, gpu, 24 * 2 * B, CAP)
        # monotone (exact heat => every swap raises the host / gpu mass or leaves it)
        self.assertTrue(all(b >= a - 1e-12 for a, b in zip([h0] + host, host)), "host rate not monotone")
        self.assertTrue(all(b >= a - 1e-12 for a, b in zip([g0] + gpu, gpu)), "gpu rate not monotone")
        self.assertGreater(host[-1], h0)
        # never above the oracle bound, and close to it after convergence
        o_host, o_gpu = w.oracle(CAP[TIER_HOST]), w.oracle(CAP[TIER_HOST] + CAP[TIER_PEER1] + CAP[TIER_PEER2])
        self.assertLessEqual(host[-1], o_host + 1e-9)
        self.assertLessEqual(gpu[-1], o_gpu + 1e-9)
        self.assertGreaterEqual(host[-1], 0.97 * o_host)
        self.assertGreaterEqual(gpu[-1], 0.99 * o_gpu)
        # strict order after convergence
        ok, info = _strict_order_holds(tb, w, self.N, 0.25, 8.0)
        self.assertTrue(ok, info)
        check_tier_invariants(tb, CAP)
        # routes: peer->host promotions happened, over P2P; cpu pairs over h2d/d2h
        st = ex.stats
        self.assertGreater(st.by_route.get((TIER_PEER1, TIER_HOST), 0) + st.by_route.get((TIER_PEER2, TIER_HOST), 0), 0)
        self.assertGreater(st.swaps_p2p, 0)
        self.assertGreater(st.swaps_h2d_d2h, 0)
        self.assertEqual(st.swaps_ram_bounce, 0)
        for prog in ex.backend.pairs:
            tiers = {prog.swap.promote_from, prog.swap.demote_from}
            if TIER_CPU not in tiers:
                self.assertEqual(prog.path, "p2p")
                self.assertEqual(len(tiers), 2)  # host<->peer only, never peer<->peer
                self.assertIn(TIER_HOST, tiers)
            else:
                self.assertEqual(prog.path, "h2d_d2h")

    def test_sampled_heat_with_drift_full_scale(self):
        L = 48  # full model layer count, real capacities
        w = _World(L, seed=11)
        cap = 48 * 2 * B
        tb, ex = _exec(w, w.stale_order(1.2), cap_bytes=cap)
        rng = np.random.default_rng(5)
        host, gpu = [], []
        h0 = w.mass(tb, [TIER_HOST])
        # phase 1: converge on the initial distribution
        self._run_phase(w, tb, ex, rng, 120, False, host, gpu, cap, CAP)
        # sampled heat: allow only a vanishing decline from sampling noise
        eps = 2e-3
        self.assertTrue(all(b >= a - eps for a, b in zip([h0] + host, host)))
        o_host = w.oracle(CAP[TIER_HOST])
        self.assertGreaterEqual(host[-1], 0.93 * o_host)
        self.assertLessEqual(host[-1], o_host + 1e-9)
        pre_drift = host[-1]
        # phase 2: drift, then recover toward the NEW oracle
        w.drift(k=30, top=250)
        drop = w.mass(tb, [TIER_HOST])
        self.assertLess(drop, pre_drift)  # the drift really hurt
        host2, gpu2 = [], []
        self._run_phase(w, tb, ex, rng, 120, False, host2, gpu2, cap, CAP)
        self.assertGreater(host2[-1], drop)
        self.assertGreaterEqual(host2[-1], 0.93 * w.oracle(CAP[TIER_HOST]))
        check_tier_invariants(tb, CAP)
        # strict order (sampled heat: order holds within noise on the TRUE heat for
        # the head of the ranking; check the hard part -- host holds hotter experts than CPU)
        t = np.asarray(tb.tier_of)
        for l in range(L):
            self.assertGreater(w.p[l][t[l] == TIER_HOST].min() * 1.6, w.p[l][t[l] == TIER_CPU].max())
        # routes
        self.assertEqual(ex.stats.swaps_ram_bounce, 0)
        self.assertGreater(ex.stats.swaps_p2p, 0)
        self.assertGreater(ex.stats.swaps_h2d_d2h, 0)
        # cap respected over the whole run
        self.assertLessEqual(ex.stats.link_bytes, ex.stats.steps * cap)

    def test_no_peer_access_runs_through_named_ram_bounce(self):
        w = _World(4, seed=13)
        cap = 40 * 2 * B
        tb, ex = _exec(w, w.stale_order(1.2), cap_bytes=cap, p2p_ok=lambda a, b: False)
        host, gpu = [], []
        self._run_phase(w, tb, ex, np.random.default_rng(0), 80, True, host, gpu, cap, CAP)
        self.assertEqual(ex.stats.swaps_p2p, 0)
        self.assertGreater(ex.stats.swaps_ram_bounce, 0)
        ok, info = _strict_order_holds(tb, w, self.N, 0.25, 8.0)
        self.assertTrue(ok, info)


if __name__ == "__main__":
    unittest.main()
