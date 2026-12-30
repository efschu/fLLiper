"""qwen-uebertrag-1223 (q17): a prefill pass asks for the records of its CPU-stage experts, so the partner cards compute them and not the host card.

Device, 23.12.2026 (boot cbfa805182, 48 minutes): of the CPU-stage experts of its relieved windows the partner cards had computed 15 439, the 5090 33 126 -- only those whose record a
swap had left in the one form ring went to the cards; in every wide pass of the first prompts the 5090 streamed 1 628 experts itself (144 + 28 ms of the card, 324 ms of its host thread) while
the 3080s had no request for 1.7 of 2.2 s.

The REAL relief in the WP11 rig (host runtime, partner threads, exchange over the fake fabric), as the server builds it with ONE store for everybody; the store reads in the background: a
record it is asked for is there from the next pass on.
  * the first pass computes what is missing itself and asks for it, the next one has nothing left to stream; the sum is the unrelieved one, bit for bit;
  * one wish for both kinds: the relieved seat's records are never pushed out for the CPU stage's;
  * nothing is asked while the server decodes, nothing twice, nothing when a switch says so; the switch gives the CPU stage back to the host card in the running server;
  * counter-check: without the wish the host card streams the same experts in every pass.
"""

from __future__ import annotations

import pytest
import torch

import formhp_wp11_kit as kit
import test_formhp_pf_relief_1121 as rt
import test_formhp_pfovl_1026 as ovl
import test_formhp_qwen_relief_wavefront_1223 as q9
from flliper.srt import formhp_worker_forward as fw
from flliper.srt.layers.moe import formhp_pf_relief as pr
from flliper.test.ci.ci_register import register_cpu_ci
from test_formhp_qwen_relief_wavefront_1223 import rigs  # noqa: F401 -- the fixture

register_cpu_ci(est_time=30, suite="stage-a-test-cpu")

L, SLOW, N_SLOW, N_CPU = kit.L, q9.SLOW, q9.N_SLOW, q9.N_CPU
T, CUTS = 40, [16]


class _Background(rt._Store):
    """The one ring: a record asked for is there after :meth:`arrive`."""

    def __init__(self, have):
        super().__init__(have)
        self.wishes, self.due = [], set()

    def want(self, keys):
        ks = [(int(a), int(b)) for a, b in keys]
        self.wishes.append(ks)
        miss = [k for k in ks if k not in self.have and k not in self.due]
        self.due.update(miss)
        return len(miss)

    def arrive(self):
        self.have |= self.due
        self.due = set()


def _keys(r, tier):
    t = r.tmap.host_tables()[0].numpy()
    return {(a, e) for a in range(L) for e in range(kit.E) if int(t[a, e]) == int(tier)}


def _one_store(rigs, monkeypatch):  # noqa: F811
    monkeypatch.setattr(pr, "RETRY_S", 0.0)                    # the plans look at the ring again in the next pass, not a second later
    probe = rigs()
    cold = _keys(probe, fw.TIER_CPU)
    assert len(cold) == N_CPU * L
    st = _Background({(a, e) for a in range(L) for e in range(kit.E)} - cold)
    r = rigs(store=st, main=st)
    r.rl.own_store, r.rl.store_ring = False, pr.RING_MAIN      # what formhp_construct builds: the host's ONE ring is the relief's store and the CPU stage's
    return r, st, cold


@pytest.mark.parametrize("wave", [True, False])
def test_the_second_pass_has_nothing_left_for_the_host_card(rigs, monkeypatch, wave):  # noqa: F811
    toy, x, want = q9._reference(rigs, T)
    r, st, cold = _one_store(rigs, monkeypatch)
    run = (lambda: q9._wave(r, toy, x, CUTS)) if wave else (lambda: ovl.sequential(r, toy, x, [0])[0])
    assert torch.equal(run(), want)
    first = len(r.host.cold_stream.calls)
    assert first > 0 and r.rl.stats["cpu_experts"] == 0                                                  # nothing was there: the host card computed them all
    assert st.due == cold and (r.rl.stats["cold_wanted"], r.rl.stats["cold_reads"]) == (N_CPU * L, N_CPU * L)
    assert torch.equal(run(), want) and len(r.host.cold_stream.calls) == 2 * first                       # still on their way: as before
    st.arrive()
    assert torch.equal(run(), want)
    assert len(r.host.cold_stream.calls) == 2 * first and r.rl.stats["cpu_experts"] == N_CPU * L         # ... and now not one call
    assert sum(r.slow_lookups) == 0 and not r.errors and f"cpu_wanted={N_CPU * L} cpu_reads={N_CPU * L}" in r.rl.line()


def test_one_wish_holds_both_kinds_and_is_not_repeated_when_all_is_there(rigs, monkeypatch):  # noqa: F811
    toy, x, _want = q9._reference(rigs, T)
    r, st, cold = _one_store(rigs, monkeypatch)
    q9._wave(r, toy, x, CUTS)
    both = [w for w in st.wishes if set(w) & cold]
    assert len(both) == 1 and set(both[0]) == cold | _keys(r, r.rl.seats[SLOW][0]) and both[0][0] not in cold     # the relieved seat's first: a short ring keeps those
    st.arrive()
    q9._wave(r, toy, x, CUTS)                                  # looks once more, starts nothing
    n = len(st.wishes)
    q9._wave(r, toy, x, CUTS)
    assert not [w for w in st.wishes[n:] if set(w) & cold]


def test_a_short_ring_keeps_the_relieved_seats_records(rigs, monkeypatch):  # noqa: F811
    r, st, cold = _one_store(rigs, monkeypatch)
    slow = _keys(r, r.rl.seats[SLOW][0])
    st.n_slots = len(slow) + 2 + 8
    r.rl.want_cold()
    assert len(st.wishes[-1]) == len(slow) + 2 and slow <= set(st.wishes[-1])


def test_a_decoding_server_does_not_ask_for_the_cpu_stage(rigs, monkeypatch):  # noqa: F811
    r, st, cold = _one_store(rigs, monkeypatch)
    monkeypatch.setattr(pr, "WANT_EVERY_S", 0.0)
    r.rl.tick()
    assert st.wishes and not any(set(w) & cold for w in st.wishes)


@pytest.mark.parametrize("env", [pr.ENV_CPU, pr.ENV_WANT_COLD, pr.ENV_WANT])
def test_the_switches_work_in_the_running_server(rigs, monkeypatch, env):  # noqa: F811
    from flliper.srt import formhp_pf2b_switches as sw

    toy, x, want = q9._reference(rigs, T)
    r, st, cold = _one_store(rigs, monkeypatch)
    monkeypatch.setenv(env, "0")
    assert torch.equal(q9._wave(r, toy, x, CUTS), want)
    assert not any(set(w) & cold for w in st.wishes) and r.host.cold_stream.calls
    assert env == pr.ENV_WANT or env in sw.NAMES
    monkeypatch.delenv(env)
    q9._wave(r, toy, x, CUTS)
    st.arrive()
    n = len(r.host.cold_stream.calls)
    assert torch.equal(q9._wave(r, toy, x, CUTS), want) and len(r.host.cold_stream.calls) == n
    if env == pr.ENV_CPU:
        monkeypatch.setenv(env, "0")                           # every record is there, the host card computes them all the same
        assert torch.equal(q9._wave(r, toy, x, CUTS), want) and len(r.host.cold_stream.calls) > n


def test_a_store_that_refuses_the_wish_costs_nothing(rigs, monkeypatch, caplog):  # noqa: F811
    toy, x, want = q9._reference(rigs, T)
    r, st, cold = _one_store(rigs, monkeypatch)
    real = st.want

    def refusing(keys):
        if set((int(a), int(b)) for a, b in keys) & cold:
            raise RuntimeError("the readers are gone")
        return real(keys)

    monkeypatch.setattr(st, "want", refusing)
    with caplog.at_level("WARNING", logger=pr.logger.name):
        assert torch.equal(q9._wave(r, toy, x, CUTS), want) and not r.errors
    assert "the CPU stage's records were not asked for" in caplog.text


def test_counter_check_without_the_wish_the_host_card_streams_them_in_every_pass(rigs, monkeypatch):  # noqa: F811
    toy, x, _want = q9._reference(rigs, T)
    r, st, _cold = _one_store(rigs, monkeypatch)
    monkeypatch.setattr(pr.PfRelief, "want_cold", lambda self: 0)
    for _ in range(3):
        q9._wave(r, toy, x, CUTS)
        st.arrive()
    n = len(r.host.cold_stream.calls)
    q9._wave(r, toy, x, CUTS)
    assert len(r.host.cold_stream.calls) > n and r.rl.stats["cpu_experts"] == 0
