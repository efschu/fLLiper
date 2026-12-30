# SPDX-License-Identifier: Apache-2.0
"""FORMHP-KV-VMM-LATE-RETURN: torch's unused blocks go back to the driver when a page does not fit, not at a planning line.

A night run of the 422B: 1 633 returns in 13 minutes, with 888 to 1 834 MiB free, for pages of 2 MiB, up to 126 a second on the page thread beside the decode. The line was the VRAM ledger's runtime line
(1 836 MiB on the 5090, 1 044 of them for peaks that were not running), and not one of the returns brought anything: the blocks lay in the graphs' own pools.

A card made of numbers: free bytes, torch's unused blocks (those a return brings back, those of the graphs' pools it does not) and a driver that refuses a page it has no room for. CPU only."""
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(__file__)

import types

import pytest

from flliper.srt.mem_cache import kv_vmm_backing as B

MIB = 1 << 20
PAGE = 2 * MIB
CUBLAS = 56 * MIB
LINE = 1836


class _Card:
    def __init__(self, free, unused=0, private=0):
        self.free, self.unused, self.private = int(free), int(unused), int(private)
        self.returns = self.reads = self.pages = self.refused = 0
        cuda = types.SimpleNamespace(current_device=lambda: 0, mem_get_info=self._info, memory_reserved=lambda: 20000 * MIB + self.unused + self.private, memory_allocated=lambda: 20000 * MIB,
                                     empty_cache=self._empty)
        self.torch = types.SimpleNamespace(cuda=cuda)
        ok, oom = "ok", "oom"
        self.driver = types.SimpleNamespace(CUresult=types.SimpleNamespace(CUDA_SUCCESS=ok, CUDA_ERROR_OUT_OF_MEMORY=oom), cuMemCreate=self._create)

    def _info(self):
        self.reads += 1
        return self.free, 32607 * MIB

    def _empty(self):
        self.returns += 1
        self.free, self.unused = self.free + self.unused, 0

    def _create(self, step, prop, flags):
        if self.free < step:
            self.refused += 1
            return ("oom", None)
        self.free -= step
        self.pages += 1
        return ("ok", object())


@pytest.fixture
def card(monkeypatch):
    now = [1000.0]
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.delenv(B.LATE_RETURN_ENV, raising=False)
    monkeypatch.delenv(B.CORRIDOR_PROBE_ENV, raising=False)
    monkeypatch.setattr(B, "_time", types.SimpleNamespace(perf_counter=lambda: now[0], sleep=lambda s: None))
    monkeypatch.setattr(B, "_no_second_try_bytes", lambda: CUBLAS)
    monkeypatch.setattr(B, "_runtime_line_bytes", lambda: LINE * MIB)
    monkeypatch.setattr(B, "LATE_RETURN", {"ran": 0, "at_line": 0, "said_t": 0.0})
    monkeypatch.setattr(B, "CREATE_PROBE", dict.fromkeys(B.CREATE_PROBE, 0))            # (another file's pages were counted by the real clock)
    B._CORRIDOR_SEEN.clear()
    B._LEFT_BEHIND.clear()

    def make(**kw):
        c = _Card(**kw)
        monkeypatch.setattr(B, "torch", c.torch)
        monkeypatch.setattr(B, "_driver", lambda: c.driver)
        c.now = now
        return c

    yield make
    B._CORRIDOR_SEEN.clear()
    B._LEFT_BEHIND.clear()


def _pages(c, n, dt=0.0005):
    for _ in range(n):
        assert B._mem_create_reclaiming(PAGE, None) is not None
        c.now[0] += dt


def test_the_nights_run_asks_for_nothing(card):
    """888 to 1 834 MiB free, 1 180 MiB of unused blocks nobody can return. MUTANT: the runtime line -- a return at every one of the 473 pages."""
    c = card(free=1834 * MIB, private=1180 * MIB)
    _pages(c, 473)
    assert c.free == 888 * MIB and c.returns == 0 and c.refused == 0
    assert B.LATE_RETURN == {"ran": 0, "at_line": 473, "said_t": 0.0}
    assert c.reads <= 6                                                    # a reading stands for 50 ms


def test_the_last_page_that_fits_and_the_first_that_does_not(card):
    c = card(free=CUBLAS + PAGE, unused=700 * MIB)
    _pages(c, 1)
    assert c.returns == 0 and c.free == CUBLAS                             # fits exactly: nothing is asked back
    c = card(free=CUBLAS + PAGE - 1, unused=700 * MIB)
    _pages(c, 1)
    assert c.returns == 1 and c.refused == 0 and c.free == CUBLAS - 1 + 700 * MIB and B.LATE_RETURN["ran"] == 1      # one byte short: the blocks first, then the page


def test_what_a_return_left_behind_is_not_asked_for_again(card):
    """Down to the last page of the card: one return for the blocks that come back, none for the graphs' own, and the driver's refusal keeps its second try."""
    c = card(free=CUBLAS + PAGE - 1, unused=100 * MIB, private=1180 * MIB)
    _pages(c, 50)
    assert c.returns == 1
    c.now[0] += 1.0
    _pages(c, int(c.free // PAGE))
    assert c.returns == 1 and c.refused == 0 and c.free < PAGE             # the card is full, page after page, without another return
    with pytest.raises(RuntimeError, match="cuMemCreate failed"):
        B._mem_create_reclaiming(PAGE, None)
    assert c.returns == 2 and c.refused == 2                               # the driver said no: returned and tried once more, as ever
    c.unused = 64 * MIB                                                    # new blocks have come on top: they are worth a return
    _pages(c, 1)
    assert c.returns == 3 and c.refused == 2


def test_the_switch_and_a_rank_of_another_form_keep_the_line(card, monkeypatch):
    c = card(free=1700 * MIB, private=1180 * MIB)
    monkeypatch.setattr(B, "_late_return_on", lambda: False)
    monkeypatch.setattr(B, "_corridor_law_floor_bytes", lambda: LINE * MIB)
    _pages(c, 5)
    assert c.returns == 5 and B.LATE_RETURN["ran"] == 0
    monkeypatch.undo()
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setenv(B.LATE_RETURN_ENV, "0")
    assert B._late_return_on() is False
    monkeypatch.delenv(B.LATE_RETURN_ENV)
    assert B._late_return_on() is True
    monkeypatch.setenv("FLLIPER_FORMHP", "0")
    assert B._late_return_on() is False


def test_the_floor_is_what_cublas_takes_without_a_second_try(monkeypatch):
    from flliper.srt import formhp_pf_overlap as PFO
    from flliper.srt.managers import corridor_guard

    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.delenv(B.LATE_RETURN_ENV, raising=False)
    monkeypatch.setattr(corridor_guard, "corridor_floor_for_current_device", lambda *a, **k: pytest.fail("the line's derivation lists every card through NVML, 11 ms a page"))
    monkeypatch.setattr(PFO, "_sm_major", lambda: 9)
    assert B._corridor_law_floor_bytes() == PFO.CUBLAS_HANDLE_DRV_BYTES_SM90 == CUBLAS
    monkeypatch.setattr(PFO, "_sm_major", lambda: 8)
    assert B._corridor_law_floor_bytes() == PFO.CUBLAS_HANDLE_DRV_BYTES_OTHER
    monkeypatch.setitem(B.sys.modules, "flliper.srt.formhp_pf_overlap", None)
    assert B._corridor_law_floor_bytes() == 1                              # no such thread here: the page alone, and the look stays on


def test_the_minute_line_counts_both(card, caplog):
    c = card(free=1700 * MIB, private=1180 * MIB)
    _pages(c, 3)
    c.now[0] += B.CREATE_PROBE_SAY_S + 1
    with caplog.at_level("INFO", logger=B.logger.name):
        _pages(c, 1)
    assert "FORMHP-KV-VMM-LATE-RETURN torch's unused blocks went back 0 time(s), at the runtime line it would have been 4" in caplog.text
