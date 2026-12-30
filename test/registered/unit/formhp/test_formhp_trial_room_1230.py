# SPDX-License-Identifier: Apache-2.0
"""The timings of the prompt kernels at the start leave the card the room they say they leave (formhp_card_room.Trial).

A start of the Qwen: 3 221 MiB free in front of the prompt graphs, 33 while HC-PROMPT timed 14 336 rows, 13 while GDN-PROMPT timed 8 192, where 1 104 were to stay. What a width left in torch's cache was too small for the next one,
which asked the driver, and the room had counted that cache as free. The same rows here, on torch's rules for segments and blocks:

  * with the cache given back in front of every width the driver never has less than what is to stay free, and the same widths are timed as before;
  * a width that takes more than it was reckoned at says so, and the next one is reckoned by it;
  * the three timings ask for each width anew; the pools that stay for all of them are asked for once."""
from __future__ import annotations

import functools
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_allocstamp_1222 as A  # noqa: E402
from flliper.srt import formhp_card_room as CR  # noqa: E402
from flliper.srt.layers import formhp_card_timer as ct  # noqa: E402
from flliper.srt.layers import gdn_prompt as gp  # noqa: E402
from flliper.srt.layers import hc_read_prompt as hp  # noqa: E402
from flliper.srt.layers.attention.qsa import prompt_rows as pr  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")
MIB = 1 << 20


class Card(A.Allocator):
    """A card with ``free`` MiB, and torch's allocator on it: the smallest block that fits, else a segment of 2 MiB, of 20, or of whole 2 MiB from 10 on; what the driver has not got is looked for in the cache first."""

    def __init__(self, free):
        super().__init__()
        self.free_mib = self.lowest = free

    def driver(self):
        return self.free_mib - sum(b["size"] for s in self.segs for b in s["blocks"]) // MIB

    def malloc(self, size, stream=A.OWN, pool=(0, 0)):
        size = -(-int(size) // 512) * 512
        small = size <= MIB
        fit = [(b["size"], i, s) for s in self.segs if s["small"] == small for i, b in enumerate(s["blocks"]) if b["state"] == "inactive" and b["size"] >= size]
        if not fit:
            total = 2 * MIB if small else 20 * MIB if size < 10 * MIB else -(-size // (2 * MIB)) * 2 * MIB
            if total > self.driver() * MIB:
                self.empty_cache()
            if total > self.driver() * MIB:
                raise torch.cuda.OutOfMemoryError("CUDA out of memory.")
            self.segs.append({"stream": stream, "pool": pool, "small": small, "blocks": [{"state": "inactive", "size": total}]})
            self._count("allocated", small, segment=1, reserved_bytes=total)
            self.lowest = min(self.lowest, self.driver())
            return self.malloc(size, stream, pool)
        _n, i, s = min(fit, key=lambda x: x[:2])
        b = s["blocks"][i]
        if b["size"] - size > (0 if small else MIB):
            s["blocks"].insert(i + 1, {"state": "inactive", "size": b["size"] - size})
            b["size"] = size
        b["state"] = "active_allocated"
        self._count("allocated", small, allocation=1, active=1, allocated_bytes=b["size"])
        return b


@pytest.fixture
def card(monkeypatch):
    c = Card(3221)
    for k, v in dict(is_available=lambda: True, current_device=lambda: 0, mem_get_info=lambda *a: (c.driver() * MIB, 32607 * MIB), memory_snapshot=lambda *a, **k: c.list(), empty_cache=lambda: c.empty_cache(),
                     memory_reserved=lambda *a: sum(b["size"] for s in c.segs for b in s["blocks"])).items():
        monkeypatch.setattr(torch.cuda, k, v)
    monkeypatch.setattr(CR, "on_the_way_bytes", lambda *a: 0)
    return c


def hc(card, n):
    """What a width of the HC timing has at the same time: its FP32 random rows; the stream in BF16 beside them; the half in their place; the normed copy, what today's chain writes, the mixed rows."""
    first = card.malloc(n * 40960)
    x = card.malloc(n * 20480)
    card.free(first)
    held = [x] + [card.malloc(n * b) for b in (5120, 20480, 20480, 20480, 5120)]
    for b in held:
        card.free(b)


def gdn(card, n):
    """.. of the GDN timing: two FP32 copies of the rows while they are drawn, then the BF16 ones and what the chain writes."""
    a, b = card.malloc(n * 65536), card.malloc(n * 65536)
    card.free(a)
    x = card.malloc(n * 32768)
    card.free(b)
    held = [x] + [card.malloc(n * b) for b in (20480, 20480, 4096, 4096, 12288, 12288, 12288)]
    for b in held:
        card.free(b)


def timed(card, look, widths, per_row, free_mib):
    trial, went, said = CR.Trial("cuda:0", per_row, free_mib << 20, lambda: CR.available_bytes("cuda:0")), [], []
    for n in widths:
        why = trial.refuses(n)
        if not why:
            look(card, n)
            went.append(n)
        said.append(why or f"rows={n}{trial.took()}")
    return went, said


def cache(card, *mib):
    for b in [card.malloc(n * MIB) for n in mib]:
        card.free(b)


def both(card):
    """The two timings of a start behind their self-tests' caches."""
    cache(card, 300, 500, 468)
    a = timed(card, hc, hp.TIME_ROWS, hp.TIME_BYTES_PER_ROW, hp.FREE_MIB)
    card.empty_cache()
    cache(card, 146, 440, 440, 440, 424)
    return a, timed(card, gdn, gp.TIME_ROWS, gp.TIME_BYTES_PER_ROW, gp.FREE_MIB)


def test_what_is_to_stay_free_stays_free(card):
    (h, hs), (g, gs) = both(card)
    assert h == [512, 2048, 8192, 14336] and g == [128, 512, 2048, 8192] and "rows=14336 not timed (3291 MiB needed" in gs[-1]          # the widths of that start
    assert hs[2:] == ["rows=8192 [800 MiB]", "rows=14336 [1400 MiB]"] and "RECKONED" not in "".join(hs + gs)
    assert card.lowest >= 3221 - 1890 > 1104


def test_the_cache_of_the_width_in_front_is_what_was_missing(card, monkeypatch):
    """MUTANT: nobody gives it back."""
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    both(card)
    assert card.lowest < 400


def test_a_width_that_takes_more_makes_the_next_one_dearer(card):
    """MUTANT: it is said, and the next one is reckoned as before: 2 547 of 3 221 MiB."""
    went, said = timed(card, hc, (512, 8192, 14336), 40000, 2000)
    assert went == [512, 8192] and said[1] == "rows=8192 [800 MiB, RECKONED AT 312]"
    assert "rows=14336 not timed (3400 MiB needed, 3221 there)" in said[2] or "rows=14336 not timed (3399 MiB needed, 3221 there)" in said[2]


def test_off_a_card_nothing_is_given_back_and_nothing_is_said(monkeypatch):
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: 1 // 0)
    t = CR.Trial(torch.device("cpu"), 1000, 10, lambda: 5000)
    assert t.refuses(4) == "" and t.took() == "" and "rows=5 not timed" in t.refuses(5) and "rows=1 not timed" in t.refuses(1, beside=3991)


class Clock:
    t = 0.0


def test_each_timing_asks_for_every_width(monkeypatch):
    """MUTANT: the room asked once in front of the first width."""
    asked = []
    monkeypatch.setattr(ct, "launch_us", lambda fn, card, **k: 1.0)
    monkeypatch.setattr(ct, "sustained_us", lambda ways, card, **k: [1.0] * len(ways))
    monkeypatch.setattr(ct, "TorchCard", lambda dev: Clock())
    monkeypatch.setattr(gp, "_room", lambda dev: asked.append("gdn") or 1 << 40)
    monkeypatch.setattr(gp, "inputs", lambda n, dev, seed: (torch.zeros(1),) * 4)
    assert len(gp.timing(None, None, "cpu", (128, 512, 2048))[0]) == 3 and asked == ["gdn"] * 3
    asked.clear()
    gr = type("G", (), {"hc_norm": staticmethod(lambda x: x)})()
    monkeypatch.setattr(hp, "_room", lambda dev: asked.append("hc") or 1 << 40)
    monkeypatch.setattr(hp, "_stream", lambda gr, n, dev, seed: (torch.zeros(1), torch.zeros(1)))
    monkeypatch.setattr(hp.OneState, "ok", False)
    assert len(hp.timing(gr, "cpu", (512, 2048))[0]) == 2 and asked == ["hc"] * 2


def test_the_pools_that_stay_are_asked_for_once(monkeypatch):
    """MUTANT: the room asked behind the first width is without the pools, and they are asked for again."""
    heads, k = 4, 9
    geo = type("Geo", (), {"row_bytes": 1024, "head_dim": 8, "kv_heads": 2})()
    pools, made = 2 * pr.TIME_CELLS * geo.row_bytes, []
    room = [pools + (pr.FREE_MIB << 20) + 2 * MIB, (pr.FREE_MIB << 20) + 2 * MIB]
    monkeypatch.setattr(ct, "launch_us", lambda fn, card, **k: 1.0)
    monkeypatch.setattr(ct, "TorchCard", lambda dev: Clock())
    monkeypatch.setattr(pr, "_room", functools.partial(lambda left, dev: left.pop(0), list(room)))
    monkeypatch.setattr(pr, "_pool", lambda *a: made.append(1) or torch.zeros(1))
    monkeypatch.setattr(pr, "_q", lambda *a: torch.zeros(1))
    monkeypatch.setattr(pr, "_lists", lambda *a: torch.zeros(1))
    cells, said = pr.timing("cpu", heads, k, 1.0, geo, widths=(8, 64))
    assert [c.rows for c in cells] == [8, 64] and len(made) == 2, said
    monkeypatch.setattr(pr, "_room", lambda dev: room[0] - 3 * MIB)
    assert pr.timing("cpu", heads, k, 1.0, geo, widths=(8,))[0] == [] and len(made) == 2


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
