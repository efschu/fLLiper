# SPDX-License-Identifier: Apache-2.0
"""qwen-1223 (q19): where not all relieved cards can sit a prefill pass out, the one behind the slowest link still does.

Device, 23.12.2026: a single layer with more relieved experts than two shares hold (``no_slot``) kept BOTH V100s in the whole pass, the one behind the x2 link as well: 7 180 to 7 380 tok/s instead of
9 290 to 9 450 at the same width and with as many cold experts (start 13); 18 of 65 wide passes of start 12b ran so.

Three partner cards here, over the real protocol modules (the WP11 rig widened by one card): card 1 computes for the others, card 2 has the fast link, card 3 the slow one.

  * the pass's sum is the unrelieved one, bit for bit; card 3 is not asked at all, card 2 computes exactly its own experts;
  * the next pass asks anew: when both are covered again both sit out, and the records of card 2 stayed wanted meanwhile;
  * the switch, no link figures, or a slow card that is not covered either: as before;
  * the plans of the two forms are kept beside each other: a prompt's passes do not make them again and again."""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import threading

import numpy as np
import pytest
import torch

import formhp_wp11_kit as kit
import test_formhp_exchange_1025 as wp4
import test_formhp_pf_relief_1121 as rt
import test_formhp_pfovl_1026 as ovl
import test_formhp_qwen_relief_wavefront_1223 as q9
import test_formhp_worker_forward_wp11 as wp11
from flliper.srt import formhp_worker_forward as fw
from flliper.srt.formhp_placement import NO_ROW, NO_SLOT, PlacementTables, peer_tier
from flliper.srt.layers.moe import formhp_pf_relief as pr
from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry, FormhpExchangeV2
from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="stage-a-test-cpu")

L, E = kit.L, kit.E
OWNER, FAST, SLOW = 1, 2, 3
T_OWNER, T_FAST, T_SLOW = peer_tier(0), peer_tier(1), peer_tier(2)
COUNTS = {fw.TIER_HOST: 3, T_OWNER: 2, T_FAST: 3, T_SLOW: 2, fw.TIER_CPU: 2}
LINKS = {OWNER: 20.45, FAST: 11.1, SLOW: 3.3}


def _tier_map():
    rng = np.random.default_rng(5)
    tier, slot, row = np.full((L, E), fw.TIER_CPU, np.uint8), np.full((L, E), NO_SLOT, np.int16), np.full((L, E), NO_ROW, np.int32)
    for layer in range(L):
        order, pos = rng.permutation(E), 0
        for t in (fw.TIER_HOST, T_OWNER, T_FAST, T_SLOW):
            mine = order[pos: pos + COUNTS[t]]
            tier[layer, mine], slot[layer, mine] = t, np.arange(COUNTS[t], dtype=np.int16)
            pos += COUNTS[t]
        row[layer, order[pos:]] = np.arange(E - pos, dtype=np.int32)
    tables = PlacementTables(tier, slot, row, dict(COUNTS), "q19-test")
    tables.validate()
    return ExpertTierMap.from_placement(tables, device="cpu")


def _geometry():
    base = dict(host_rank=kit.HOST, peers=(OWNER, FAST, SLOW), hidden_size=kit.H, top_k=kit.K, dtype_bytes=2, max_decode_rows=4, prefill_sub_chunk_rows=8, buffer_depth=2, layers_per_round=L,
                window_bytes=1)
    probe = FormhpExchangeGeometry(**base)
    base["window_bytes"] = max(probe.required_host_window_bytes, probe.required_peer_window_bytes)
    return FormhpExchangeGeometry(**base)


class _Rig3(wp11.Rig):
    """The WP11 rig with a third partner card."""

    def __init__(self):
        self.geo, self.tmap, self.W = _geometry(), _tier_map(), kit.make_weights("exact")
        fabric = wp4.FakeFabric()
        fabric.reduce_acc = {}
        self.transports, self.ex = {}, {}
        for r in (kit.HOST, OWNER, FAST, SLOW):
            self.transports[r] = wp4.PutTransport(fabric, r)
            self.ex[r] = FormhpExchangeV2(self.transports[r], self.geo, r, dtype=wp4.DT, counter_start=0)
            fabric.register(r, self.ex[r].window)
        self.arenas = {t: kit.Arena(t, self.tmap, self.W) for t in COUNTS}
        self.stop, self.errors, self.threads = threading.Event(), [], []
        self.traces = {r: fw.FormhpFlagTrace(r, "host" if r == kit.HOST else "peer") for r in (kit.HOST, OWNER, FAST, SLOW)}
        self.peers, self.looked = {}, {}
        for r, t in ((OWNER, T_OWNER), (FAST, T_FAST), (SLOW, T_SLOW)):
            self.looked[r] = []
            self.peers[r] = fw.FormhpPeerRuntime(self.ex[r], self.tmap, t, self._counted(r, fw.ReferenceTierExperts(self.arenas[t].apply)), trace=self.traces[r], deadline_s=2.0)
        cpu = self.arenas[fw.TIER_CPU].apply
        self.mailbox, self.mirrors = wp11.door.BytesMailbox(wp11.door.MailboxLayout(max_rows=4, hidden=kit.H, topk=kit.K)), fw.DoorAbortMirrors()
        self.cpu_tier = fw.DoorCpuTier(self.mailbox, self.mirrors, layers_per_round=L, deadline_ns=10_000_000_000)
        self.poller = fw.DoorCpuPoller(self.mailbox, self.mirrors, lambda la, x, rows, w: fw.reference_masked_partial(cpu, la, x, rows, w), layers_per_round=L)
        self.host = fw.FormhpHostRuntime(self.ex[kit.HOST], self.tmap, fw.ReferenceTierExperts(self.arenas[fw.TIER_HOST].apply), cpu_tier=self.cpu_tier,
                                         cold_wave=lambda la, h, s, w: fw.reference_masked_partial(cpu, la, h, s, w), collector=wp11.CapturingCollector(L),
                                         trace=self.traces[kit.HOST], overflow_threshold=6)
        for p in self.peers.values():
            self._spawn(lambda p=p: p.serve_forever(self.stop.is_set))
        self._spawn(lambda: self.poller.run(self.stop.is_set))

    def _counted(self, rank, inner):
        def fn(layer, h, slots, w):
            self.looked[rank].append(int((slots >= 0).sum()))
            return inner(layer, h, slots, w)

        return fn


@pytest.fixture
def rigs(monkeypatch):
    for k in (pr.ENV, pr.ENV_OVERLAP, pr.ENV_SIT_OUT, pr.ENV_SIT_OUT_PART, "FLLIPER_FORMHP_SHM_DIR", pr.ENV_CTL):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv(pr.ENV_ALL_ROWS, "0")               # no limit by the width (test_formhp_qwen_sit_limit_1225): a few dozen rows would never send both home
    made = []

    def make(relief=True, slots=4, links=LINKS, store=None):
        r = _Rig3()
        made.append(r)
        r.host.cold_stream = q9._Cold(r)
        r.host.pfpy = None
        r.lines = []
        if r.host.prefillclock is not None:
            r.host.prefillclock.emit = lambda line: None
        r.host.pfovl.emit = r.lines.append
        if relief:
            store = store if store is not None else rt._Store()
            main = rt._Store()
            table = pr.ReliefTable.create(None, L, 8, stride=2, rec_bytes=2, ring_bytes=int(store.ring.t.numel()), peer_slots_=slots, main_bytes=int(main.ring.t.numel()))
            r.rl = pr.PfRelief(r.tmap, {FAST: (T_FAST, 0), SLOW: (T_SLOW, 0)}, store, lambda _l: None, "cpu", wave=8, min_chunks_=2, sub_chunk_rows=8, tier_fn=q9._tier_fn(r), lander=rt._Lander(8),
                               host_tier=fw.TIER_HOST, cpu_tier=fw.TIER_CPU, table=table, owner_cards=[1], layers_per_round=L, cpu_store=main, link_of=links)
            r.rp = pr.PfReliefPeer(1, "cpu", lambda _l: None, "", layers_per_round=L, n_experts=E, sub_chunk_rows=8, tier_fn=q9._tier_fn(r), lander=rt._Lander(8), slots=8,
                                   attach=lambda _p: (table, store.ring.t, main.ring.t))
            r.rp.paths = {"tab": "t", "ring": "r"}
            assert r.rp.tick()
            r.host.pf_relief, r.peers[OWNER].pf_relief_peer = r.rl, r.rp
        return r

    yield make
    for r in made:
        r.stop.set()
        for t in r.threads:
            t.join(10.0)


def _reference(rigs, T):
    r = rigs(relief=False)
    toy, x = ovl.make_toy(r), ovl.tokens(T, 3)
    return toy, x, ovl.sequential(r, toy, x, [0])[0]


def _asked(r, peer):
    return sum(e.kind == "put_request" and e.peer == peer for e in r.traces[kit.HOST].events)


@pytest.mark.parametrize("T, cuts", [(21, [8]), (40, [16]), (40, [8, 24]), (61, [16, 32])])
def test_the_slow_card_sits_the_pass_out_and_the_fast_one_computes_its_own(rigs, T, cuts):
    """Four places a layer: the five experts of the two cards do not fit, the slow card's two do."""
    toy, x, want = _reference(rigs, T)
    r = rigs()
    assert torch.equal(q9._wave(r, toy, x, cuts), want)
    n = L * -(-T // 8)
    assert (_asked(r, SLOW), _asked(r, FAST), _asked(r, OWNER)) == (0, n, n) and r.looked[SLOW] == [] and sum(r.looked[FAST]) > 0
    s = r.rl.stats
    assert (s["sat_out"], s["sat_part"], dict(r.rl.sit_not)) == (1, 1, {"no_slot(part)": 1}) and s["experts"] == COUNTS[T_SLOW] * L
    assert f" sit_out={SLOW}" in [ln for ln in r.lines if "mode=wavefront" in ln][-1] and r.rl._leases == {} and not r.errors
    assert torch.equal(ovl.sequential(r, toy, x, [0])[0], want) and _asked(r, SLOW) == 0 and s["sat_part"] == 2      # a pass in one piece as well


def test_the_next_pass_asks_anew_and_both_sit_out_when_both_are_covered(rigs):
    T, cuts = 40, [16]
    toy, x, want = _reference(rigs, T)
    r = rigs()
    assert torch.equal(q9._wave(r, toy, x, cuts), want)
    keys = r.rl.wanted_keys()
    assert len(keys) == (COUNTS[T_FAST] + COUNTS[T_SLOW]) * L                                 # the fast card's records stay wanted although it computes for itself now
    asked = _asked(r, FAST)
    r.rl.table.peer_slots = 8                                                                 # room for all of them again
    r.rl._plans.clear()
    r.rl._plans_of.clear()
    assert torch.equal(q9._wave(r, toy, x, cuts), want)
    assert _asked(r, FAST) == asked and _asked(r, SLOW) == 0 and (r.rl.stats["sat_out"], r.rl.stats["sat_part"]) == (2, 1) and r.rl.seats == r.rl.asked
    assert f" sit_out={FAST},{SLOW}" in r.lines[-1] and not r.errors


@pytest.mark.parametrize("why", ["switch", "no links", "equal links", "slow not covered"])
def test_as_before_where_it_cannot_or_shall_not(rigs, monkeypatch, why):
    from flliper.srt import formhp_pf2b_switches as sw

    T, cuts = 40, [16]
    toy, x, want = _reference(rigs, T)
    if why == "switch":
        assert pr.ENV_SIT_OUT_PART in sw.NAMES
        monkeypatch.setenv(pr.ENV_SIT_OUT_PART, "0")
    r = rigs(links={"no links": None, "equal links": {FAST: 3.3, SLOW: 3.3}}.get(why, LINKS), slots=1 if why == "slow not covered" else 4)
    assert torch.equal(q9._wave(r, toy, x, cuts), want)
    assert _asked(r, SLOW) == _asked(r, FAST) == L * 5 and dict(r.rl.sit_not) == {"no_slot": 1} and r.rl.seats == r.rl.asked and " sit_out=-:no_slot" in r.lines[-1] and not r.errors


@pytest.mark.parametrize("slots, sat, on_host", [(6, (SLOW,), 0), (7, (FAST, SLOW), 0), (5, (SLOW,), 0)])
def test_both_could_sit_out_but_not_where_that_leaves_cold_experts_with_the_host(rigs, monkeypatch, slots, sat, on_host):
    """Start 14, its first five minutes: both V100s sat out, their experts filled the 3080s' slots and 938 to 1 650 CPU-tier experts a pass stayed with the 5090. With the slow one alone out there is room
    for all of them (here: 3 + 2 relieved and 2 cold ones a layer)."""
    monkeypatch.setenv(pr.ENV_SIT_OUT_COLD_N, "1")                                             # the threshold of before; how many are few: test_formhp_qwen_relief_halves_1224
    T, cuts = 40, [16]
    toy, x, want = _reference(rigs, T)
    r = rigs(slots=slots)
    assert torch.equal(q9._wave(r, toy, x, cuts), want) and not r.errors
    assert r.rl.promised(r.rl._pass[0]) == sat and sum(ln[1] for ln in r.host.cold_stream.calls) == on_host
    assert (not r.looked[FAST]) == (FAST in sat) and not r.looked[SLOW]
    assert dict(r.rl.sit_not) == ({"host_cold(part)": 1} if len(sat) == 1 else {})
    from flliper.srt import formhp_pf2b_switches as sw

    for switch in (pr.ENV_SIT_OUT_COLD, pr.ENV_SIT_OUT_PART):                                  # as before: both, whatever it leaves behind
        assert switch in sw.NAMES
        monkeypatch.setenv(switch, "0")
        r.looked[FAST].clear()
        r.host.cold_stream.calls.clear()
        assert torch.equal(q9._wave(r, toy, x, cuts), want) and not r.looked[FAST] and not r.errors
        assert (sum(ln[1] for ln in r.host.cold_stream.calls) > 0) == (slots < 7)
        monkeypatch.setenv(switch, "1")


def test_the_plans_of_both_forms_are_kept(rigs, monkeypatch):
    T, cuts = 40, [16]
    toy, x, want = _reference(rigs, T)
    r = rigs()
    made = []
    real = pr.redirect_expert
    monkeypatch.setattr(pr, "redirect_expert", lambda *a: made.append(1) or real(*a))         # once for every plan that is made
    assert torch.equal(q9._wave(r, toy, x, cuts), want)
    first = len(made)
    for _ in range(3):
        assert torch.equal(q9._wave(r, toy, x, cuts), want)
    assert 0 < first <= 2 * 2 * L and len(made) == first                                      # the map did not move: not one plan is made again
    for keep in (1, 0):                                                                       # the control file's word replaces what a pass had chosen
        r.rl.apply_control({"keep": keep})
        assert r.rl.seats == r.rl.asked == {FAST: (T_FAST, keep), SLOW: (T_SLOW, keep)} and not r.rl._plans and not r.rl._plans_of
    assert torch.equal(q9._wave(r, toy, x, cuts), want) and r.rl.stats["sat_part"] == 5 and not r.errors


#: the partner cards as the start names them (docker command of start 13, 23.12.2026)
CARDS = ("name=3080a,link=20.45,prefill=1;name=3080b,link=20.45,prefill=1;name=v100a,kernel=sm70_nvfp4_fp16,dtype=fp16,link=11.1,prefill=1,pull=0,lane_d=0,swaps=1,vram=16144,bdf=0000:14:00.0;"
         "name=v100b,kernel=sm70_nvfp4_fp16,dtype=fp16,link=3.3,prefill=1,rows=compact,pull=0,lane_d=0,swaps=1,vram=16144,bdf=0000:11:00.0")


@pytest.mark.parametrize("cards", [CARDS, ""])
def test_the_start_attaches_the_relief_with_the_links_of_its_cards(cards, tmp_path, monkeypatch, caplog):
    """The start's own function, its tier map, table file and relief object real; the ring is the test's."""
    import types

    from flliper.srt import formhp_construct as fc

    monkeypatch.setenv("FLLIPER_FORMHP_PEER_CARDS", cards)
    monkeypatch.setenv("FLLIPER_FORMHP_SHM_DIR", str(tmp_path))
    main, path = rt._Store(), str(tmp_path / "mailbox")
    main.ring_path, main.stride, main.rec_bytes, main.n_slots = pr.relief_paths(path)["main"], 2, 2, int(main.ring.t.numel()) // 2
    a, b, fast, slow = rt.PEERS
    lane = types.SimpleNamespace(geometry=types.SimpleNamespace(peers=rt.PEERS, prefill_sub_chunk_rows=3, layers_per_round=L), compact_tiers=lambda: {fast: rt.CODE[fast], slow: rt.CODE[slow]},
                                 prefill_peers=rt.PEERS)
    driver, runtime = types.SimpleNamespace(form_marlin=main, form_marlin_args={"path": "-"}), types.SimpleNamespace(exchange=lane)
    with caplog.at_level("INFO"):
        rl = fc._attach_pf_relief(driver, runtime, None, rt._tier_map4(), types.SimpleNamespace(path=path, codec=lambda layer: None), "cpu")
    assert isinstance(rl, pr.PfRelief) and runtime.pf_relief is driver.pf_relief is rl, caplog.text[-600:]
    assert rl.asked == rl.seats == {fast: (rt.CODE[fast], 0), slow: (rt.CODE[slow], 0)} and rl.table is not None and rl.store is main
    assert rl.link_of == ({a: 20.45, b: 20.45, fast: 11.1, slow: 3.3} if cards else dict.fromkeys(rt.PEERS, 0.0))
