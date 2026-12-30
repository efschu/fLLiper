"""qwen-uebertrag-1223 (q9): the prefill relief of a slow-link card works in the windows of a wavefront pass.

Device, 23.12.2026 (boot 4ced88539f, a 72k prompt): the wavefront ran in every wide pass and with it the relief in none -- 3 333 cold experts a pass on the 5090 instead of
285, the card behind the x2 link last in all five passes (0.79 - 0.92 s each), 4 016 tok/s where December had 4 898.

The REAL protocol modules: the WP11 rig (host runtime, two partner threads with their request loop, the exchange over the fake fabric) under the causal toy model of the wavefront's own
tests. Partner 2 plays the card behind the slow link (relieved, keep 0), partner 1 the card that computes its experts and the CPU-tier experts from the shared rings.

  * the sum is the one of the unrelieved sequential pass, bit for bit (integer data), for two and more ranges;
  * the slow card computes NOTHING of a relieved wavefront pass, the host's cold stream is not even called, partner 1 has every one of their experts;
  * the wavefront and the relief turn off apart, each window that is not relieved is counted with its reason, a whole pass without one is named;
  * counter-checks: early requests that go out unmasked, or a relief that is not opened, fail these very assertions.
"""

from __future__ import annotations

import logging

import pytest
import torch

import formhp_wp11_kit as kit
import test_formhp_pf_relief_1121 as rt
import test_formhp_pfovl_1026 as ovl
import test_formhp_pfpipe_1027 as pipe
from flliper.srt import formhp_worker_forward as fw
from flliper.srt.layers.moe import formhp_pf_relief as pr
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="stage-a-test-cpu")

L = kit.L
SLOW, OWNER = kit.P2, kit.P1                      # peer ranks; the owner's board card is 1 + seat 0
N_SLOW, N_CPU = kit.COUNTS[fw.TIER_PEER2], kit.COUNTS[fw.TIER_CPU]


class _Cold(ovl.FakeColdStream):
    """The host card's cold stream: the live lookups of every call, and the rows it was told."""

    def __call__(self, layer, h, slots, w, rows=None):
        live = int((slots >= 0).sum())
        self.calls.append((layer, live, None if rows is None else list(rows)))
        if rows is not None:
            assert set(int(x) for x in slots[slots >= 0].tolist()) <= set(rows), "a lookup of a row the partner cards compute"
        return fw.reference_masked_partial(self.apply, layer, h, slots, w)


@pytest.fixture
def rigs(monkeypatch):
    """Rigs of the WP11 kit; ``relief=True``: with the relief on the host and partner 1 (the rings, the table of the relief's own tests)."""
    import test_formhp_worker_forward_wp11 as wp11

    for k in (pr.ENV, pr.ENV_OVERLAP, "FLLIPER_FORMHP_SHM_DIR", pr.ENV_CTL):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv(pr.ENV_SIT_OUT, "0")       # this file looks at what the slow card still answers; the passes it sits out: test_formhp_qwen_sit_out_1223
    made = []

    def make(relief=True, store=None, main=None):
        r = wp11.Rig()
        r.host.cold_stream = _Cold(r)
        r.host.pfpy = None
        r.lines = []
        if r.host.prefillclock is not None:
            r.host.prefillclock.emit = lambda line: None
        r.host.pfovl.emit = r.lines.append
        r.slow_lookups = []
        slow = r.peers[SLOW]
        name = next(n for n in ("experts", "tier_experts", "my_experts") if hasattr(slow, n))
        inner = getattr(slow, name)

        def counted(layer, h, slots, w):
            r.slow_lookups.append(int((slots >= 0).sum()))
            return inner(layer, h, slots, w)

        setattr(slow, name, counted)
        if relief:
            store = store if store is not None else rt._Store()
            main = main if main is not None else rt._Store()
            table = pr.ReliefTable.create(None, L, 8, stride=2, rec_bytes=2, ring_bytes=int(store.ring.t.numel()), peer_slots_=8, main_bytes=int(main.ring.t.numel()))
            r.rl = pr.PfRelief(r.tmap, {SLOW: (fw.TIER_PEER2, 0)}, store, lambda _l: None, "cpu", wave=8, min_chunks_=2, sub_chunk_rows=8, tier_fn=_tier_fn(r),
                               lander=rt._Lander(8), host_tier=fw.TIER_HOST, cpu_tier=fw.TIER_CPU, table=table, owner_cards=[1], layers_per_round=L, cpu_store=main)
            r.rp = pr.PfReliefPeer(1, "cpu", lambda _l: None, "", layers_per_round=L, n_experts=kit.E, sub_chunk_rows=8, tier_fn=_tier_fn(r), lander=rt._Lander(8), slots=8,
                                   attach=lambda _p: (table, store.ring.t, main.ring.t))
            r.rp.paths = {"tab": "t", "ring": "r"}
            assert r.rp.tick()
            r.host.pf_relief, r.peers[OWNER].pf_relief_peer = r.rl, r.rp
        made.append(r)
        return r

    yield make
    for r in made:
        r.stop.set()
        for t in r.threads:
            t.join(10.0)


def _tier_fn(r):
    def fn(block, h, slots, w):
        def apply(_layer, s, x):
            lay, e = block[int(s)]
            return kit.expert_forward(r.W.wgu[lay, e], r.W.wd[lay, e], x, r.W.kind)

        return fw.reference_masked_partial(apply, 0, h, slots, w)

    return fn


def _wave(r, toy, x, cuts):
    return pipe.wavefront_k(r, toy, x, cuts)[0]


def _reference(rigs, T, seed=3):
    r = rigs(relief=False)
    toy = ovl.make_toy(r)
    x = ovl.tokens(T, seed)
    y, _ = ovl.sequential(r, toy, x, [0])
    return toy, x, y


@pytest.mark.parametrize("T, cuts", [(16, [8]), (21, [8]), (40, [16]), (40, [8, 24]), (61, [16, 32])])
def test_a_relieved_wavefront_pass_gives_the_same_sum_without_the_slow_card_and_the_cold_stream(rigs, T, cuts):
    toy, x, want = _reference(rigs, T)
    r = rigs()
    y = _wave(r, toy, x, cuts)
    assert torch.equal(y, want)
    assert sum(r.slow_lookups) == 0 and len(r.slow_lookups) > 0                       # it answered every request, and had nothing to compute in any of them
    assert r.host.cold_stream.calls == []                                             # every CPU-tier expert went to the partner card
    s = r.rl.stats
    assert (s["wave_windows"], s["remote_windows"], s["experts"], s["cpu_experts"], s["cpu_host"]) == (L, L, N_SLOW * L, N_CPU * L, 0)
    assert r.rp.stats["experts"] == (N_SLOW + N_CPU) * L and r.rp.stats["windows"] == L
    assert not r.rl.not_open and r.rl._leases == {} and r.rl.store.busy == 0 and r.rl.cpu_store.busy == 0
    line = [ln for ln in r.lines if "mode=wavefront" in ln][-1]
    assert f" relief={L}/{L} relief_not=- " in line and f"split={L} joined=0" in line


def test_the_same_boot_runs_wavefront_and_sequential_passes_relieved_one_after_the_other(rigs):
    T, m = 40, 16
    toy, x, want = _reference(rigs, T)
    r = rigs()
    for i in range(3):
        assert torch.equal(_wave(r, toy, x, [m]), want), i
        y, _ = ovl.sequential(r, toy, x, [0])
        assert torch.equal(y, want), i
    assert r.rl.stats["remote_windows"] == 6 * L and r.rl.stats["wave_windows"] == 3 * L and sum(r.slow_lookups) == 0 and r.rl._closed == []


@pytest.mark.parametrize("env, val, wave_why, seq_why", [
    (pr.ENV_OVERLAP, "0", "switched_off_in_wavefront", None),      # the relief only in sequential passes, as before
    (pr.ENV, "off", "switched_off", "switched_off")])              # no relief at all
def test_the_relief_turns_off_apart_from_the_wavefront_in_the_running_server(rigs, monkeypatch, caplog, env, val, wave_why, seq_why):
    from flliper.srt import formhp_pf2b_switches as sw

    assert {env, "FLLIPER_FORMHP_PF_OVERLAP"} <= set(sw.NAMES)      # the switch file may name both
    T, m = 40, 16
    toy, x, want = _reference(rigs, T)
    r = rigs()
    assert torch.equal(_wave(r, toy, x, [m]), want) and sum(r.slow_lookups) == 0
    monkeypatch.setenv(env, val)
    with caplog.at_level(logging.WARNING, logger=pr.logger.name):
        assert torch.equal(_wave(r, toy, x, [m]), want)
        assert torch.equal(_wave(r, toy, x, [m]), want)
    assert sum(r.slow_lookups) > 0 and r.host.cold_stream.calls and dict(r.rl.not_open) == {wave_why: 2 * L}
    named = [c.getMessage() for c in caplog.records if "NOT OPEN in a whole prefill pass" in c.getMessage()]
    assert len(named) == 1 and f"reason={wave_why}:{L}" in named[0]                   # the first of its reason, then every 64th
    assert f" relief=0/{L} relief_not={wave_why}:{L} " in r.lines[-1]
    r.slow_lookups.clear()
    y, _ = ovl.sequential(r, toy, x, [0])
    assert torch.equal(y, want) and (sum(r.slow_lookups) > 0) == (seq_why is not None)
    monkeypatch.delenv(env)
    r.slow_lookups.clear()
    assert torch.equal(_wave(r, toy, x, [m]), want) and sum(r.slow_lookups) == 0      # on again, no restart
    assert "wave_windows=8" in r.rl.line() and f"not_open={wave_why}:" in r.rl.line()


def test_a_missing_record_leaves_only_its_expert_with_the_slow_card(rigs):
    T, m = 40, 16
    toy, x, want = _reference(rigs, T)
    r = rigs()
    gone = r.rl._plan(1, True).experts[0]
    r.rl.store.have = {(a, e) for a in range(L) for e in range(kit.E)} - {(1, gone)}  # it left the ring after the plan was made
    assert torch.equal(_wave(r, toy, x, [m]), want)
    n = len(r.slow_lookups) // L
    assert sum(r.slow_lookups[n: 2 * n]) > 0 and sum(r.slow_lookups[:n]) + sum(r.slow_lookups[2 * n:]) == 0      # layer 1 alone, and there only that expert
    assert r.rl.stats["experts"] == N_SLOW * L - 1 and r.rl.stats["missing"] == 1 and f" relief={L}/{L} relief_not=- " in r.lines[-1]


def test_records_nobody_may_take_leave_every_window_as_before_and_are_named(rigs):
    T, m = 40, 16
    toy, x, want = _reference(rigs, T)
    r = rigs()
    r.rl.lander.ok = False                                                            # no record carries its exact scale
    assert torch.equal(_wave(r, toy, x, [m]), want)
    assert dict(r.rl.not_open) == {"record_left": L} and r.rl.stats["remote_windows"] == 0 and sum(r.slow_lookups) > 0 and r.rl.store.busy == 0
    assert f" relief=0/{L} relief_not=record_left:{L} " in r.lines[-1]


def test_masked_rows_that_cannot_be_built_cost_the_window_its_relief_never_its_sum(rigs, monkeypatch):
    T, m = 40, 16
    toy, x, want = _reference(rigs, T)
    r = rigs()
    real, n = r.rl.payloads, []

    def failing(win, ids32, w32):
        n.append(win.key[1])
        if len(n) == 1:
            raise RuntimeError("no memory for the masks")
        return real(win, ids32, w32)

    monkeypatch.setattr(r.rl, "payloads", failing)
    assert torch.equal(_wave(r, toy, x, [m]), want)
    assert dict(r.rl.not_open) == {"failed": 1} and r.rl.stats["open_failed"] == 1 and r.rl.stats["wave_windows"] == L - 1 and r.rl._leases == {}


def test_a_window_that_joins_is_relieved_like_a_sequential_one(rigs, monkeypatch):
    T, m = 40, 16
    toy, x, want = _reference(rigs, T)
    r = rigs()
    monkeypatch.setattr(r.host, "split_refusal", lambda T_: "observe_reads_ids")       # range A may not put early: the whole window at once
    assert torch.equal(_wave(r, toy, x, [m]), want)
    assert sum(r.slow_lookups) == 0 and r.rl.stats["remote_windows"] == L and r.rl.stats["wave_windows"] == 0
    assert f"split=0 joined={L}" in r.lines[-1] and f" relief={L}/{L} " in r.lines[-1]


# ---------------------------------------------------------------------------------------------------------------------
# counter-checks
# ---------------------------------------------------------------------------------------------------------------------
def test_counter_check_early_requests_that_go_out_unmasked_are_summed_twice(rigs, monkeypatch):
    T, m = 40, 16
    toy, x, want = _reference(rigs, T)
    r = rigs()
    real = fw.FormhpHostRuntime._pfo_relief_rows

    def unmasked(self, sp, part):
        real(self, sp, part)
        part.wire = None

    monkeypatch.setattr(fw.FormhpHostRuntime, "_pfo_relief_rows", unmasked)
    assert not torch.equal(_wave(r, toy, x, [m]), want)


def test_counter_check_the_way_before_leaves_the_work_with_the_slow_card(rigs, monkeypatch):
    T, m = 40, 16
    toy, x, want = _reference(rigs, T)
    r = rigs()
    monkeypatch.setattr(fw.FormhpHostRuntime, "_pfo_relief_open", lambda self, sp: None)
    assert torch.equal(_wave(r, toy, x, [m]), want)
    assert sum(r.slow_lookups) > 0 and len(r.host.cold_stream.calls) == L and r.rl.stats["remote_windows"] == 0


def test_the_window_code_opens_before_the_first_early_put_and_masks_on_the_producers_stream():
    import inspect

    op = inspect.getsource(fw.FormhpHostRuntime.open_split)
    assert op.index("sp.rlf = self._pfo_relief_open(sp)") < op.index("self._pfo_add_part(sp, 0") < op.index("self._pfo_flush(sp)")
    ad = inspect.getsource(fw.FormhpHostRuntime._pfo_add_part)
    assert ad.index("self._pfo_relief_rows(sp, part)") < ad.index("part.ready_ev = _pfo_ready_event(part.h_wire)")   # the put streams wait for the masked rows too
    fl = inspect.getsource(fw.FormhpHostRuntime._pfo_flush_body)
    assert "(part.wire or {}).get(peer, (part.ids32, part.w32))" in fl and "ids_p[o : o + c], w_p[o : o + c]" in fl
    ho = inspect.getsource(fw.FormhpHostRuntime._pfo_hold_rows)
    assert "for iw in (part.wire or {}).values() for t in iw" in ho and "_pfo_hold_rows(self, part," in fl       # ... and hold them until they went out
    ra = inspect.getsource(fw.FormhpHostRuntime._pfo_put_range)                         # nemochonk-1224 (FORMHP-SEND-WINDOW): the same where a whole range goes out in one call
    assert "(part.wire or {}).get(peer, (part.ids32, part.w32))" in ra and "return ids_p[o:e], w_p[o:e]" in ra and ra.index("_pfo_hold_rows(self, part,") < ra.index("snd.put(")
