"""MistralLarge5Config.blocks parses the layer pattern once, however often the boot asks (configs/mistral_large_5._blocks_of).

The boot's plan asks per checkpoint tensor (58 686 reads on NemoChonk-Nano: 8 of the dry plan's 32 s under the profiler, on every rank), the loader too."""

from __future__ import annotations

import pytest

from flliper.srt.configs import mistral_large_5 as C
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=4, suite="base-a-test-cpu")

PATTERN = "M-M-M*EMEMEM*E"


@pytest.fixture
def cfg(monkeypatch):
    calls = []
    real = C.parse_hybrid_layer_pattern
    monkeypatch.setattr(C, "parse_hybrid_layer_pattern", lambda p: (calls.append(p), real(p))[1])
    C._blocks_of.cache_clear()
    c = C.MistralLarge5Config.__new__(C.MistralLarge5Config)
    object.__setattr__(c, "hybrid_layer_pattern", PATTERN)
    yield c, calls, real
    C._blocks_of.cache_clear()


def test_a_thousand_reads_parse_once_and_say_the_same(cfg):
    c, calls, real = cfg
    first = c.blocks
    assert all(c.blocks == first for _ in range(1000)) and first == real(PATTERN) and calls == [PATTERN]


def test_a_callers_change_of_its_list_stays_its_own(cfg):
    c, _calls, real = cfg
    c.blocks.clear()
    assert c.blocks == real(PATTERN)
    with pytest.raises(Exception):
        c.blocks[0].idx = 7                                   # the entries themselves are frozen


def test_another_pattern_is_parsed_anew_and_a_bad_one_is_refused_every_time(cfg):
    c, calls, real = cfg
    c.blocks
    object.__setattr__(c, "hybrid_layer_pattern", "M-*E")
    assert c.blocks == real("M-*E") and calls == [PATTERN, "M-*E"]
    object.__setattr__(c, "hybrid_layer_pattern", "-M")
    for _ in range(2):
        with pytest.raises(ValueError, match="unexpected"):
            c.blocks
