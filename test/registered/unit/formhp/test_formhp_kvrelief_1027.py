"""formhp-kvrelief-1027: formb111 -- a 5249-token prefill under an engaged KV cap (196608), the grow refused by
KV-AHEAD, eviction 0 of 27072 evictable, EMPTY relief register -> PrefillOutOfPages killed the rank. The KV elastic is now the
extend allocation's relief provider: it grows on the spot (no KV-AHEAD bound), retries while the cascade is busy, lifts the cap."""

import types

import pytest

from flliper.srt import formhp_kv_elastic as K
from flliper.srt.mem_cache import common as C
from flliper.srt.pdflip import d_seat_vram as V
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="stage-a-test-cpu")


class _Ex:
    def __init__(self, refuse=0):
        self.tokens, self.refuse, self.calls, self.counters = 196608, refuse, [], {}

    def grow(self, tokens_to, *, sync_max=None, why="", waiting=""):
        self.calls.append((tokens_to, sync_max, why))
        if self.refuse:
            self.refuse -= 1
            raise K.ElasticRefused("the swap cascade is busy")
        self.tokens = tokens_to


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    C.clear_extend_relief_providers()
    class _Caps(list):
        musts = None

    caps = _Caps()
    monkeypatch.setattr(V, "_kv_allocator", lambda s: "alloc")
    monkeypatch.setattr(V, "_page_size", lambda s: 64)
    from flliper.srt import formhp_hostkv as _hkv

    musts = []
    monkeypatch.setattr(V, "_engage_kv_cap", lambda a, t, p: (caps.append(t), musts.append(_hkv.must_active())))
    caps.musts = musts
    yield caps
    C.clear_extend_relief_providers()


def _sched():
    ms = types.SimpleNamespace(stage_tokens=(93952, 131072, 196608, 262144, 327680), stage=2, pending=None)
    return types.SimpleNamespace(_formhp_mem_sched=ms)


def test_repro_formb111_a_failed_extend_grows_the_kv_without_the_ahead_bound_and_lifts_the_cap(_clean):
    sched, ex = _sched(), _Ex(refuse=2)  # the cascade is busy twice, then the grow passes
    K._register_kv_relief(sched, ex)
    freed = C._attempt_extend_relief(5249)
    assert freed == 262144 - 196608
    assert ex.calls[-1] == (262144, None, "relief")  # no sync_max: the KV-AHEAD bound never refuses the relief
    assert _clean == [262144] and sched._formhp_mem_sched.stage == 3 and ex.counters["relief"] == 1
    assert _clean.musts == [True], "hostram Q1: the relief's cap engage runs inside the must scope (the host rows map synchronously)"


def test_relief_gives_up_by_name_after_the_wait_and_never_raises(monkeypatch, _clean):
    monkeypatch.setenv("FLLIPER_FORMHP_KV_RELIEF_WAIT_S", "0.05")
    sched, ex = _sched(), _Ex(refuse=10 ** 9)
    K._register_kv_relief(sched, ex)
    assert C._attempt_extend_relief(5249) == 0 and _clean == []


def test_relief_wait_zero_registers_nothing(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_KV_RELIEF_WAIT_S", "0")
    K._register_kv_relief(_sched(), _Ex())
    assert not C._extend_relief_providers
