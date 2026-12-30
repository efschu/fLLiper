# SPDX-License-Identifier: Apache-2.0
"""qwen-uebertrag-1223 (FORMHP-CHUNK-NEED): a wide prompt pass is priced by what the last ones took, each with its cold experts. The passes are start 12b's of 23.12.2026 (73bcc007f2), MiB."""
from __future__ import annotations

import json
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.srt import formhp_chunk_fit as CF
from flliper.srt import formhp_chunk_need as CN

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=15, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

M = 1 << 20
#: (rows, MiB the pass took, cold experts of the 5090, a pool of its own)
FIRST = [(10816, 4418, 3738, True), (13504, 5438, 3738, True), (13504, 3455, 3738, False), (13504, 3400, 3738, False)]
LATER = [(13888, 4268, 1236, True), (13888, 3135, 1458, False), (14336, 4278, 1698, True), (14336, 3283, 1698, False), (14272, 4556, 1071, True), (14272, 4456, 1458, True), (13888, 4068, 1979, True)]


def _run(mem, passes):
    for rows, mib, cold, whole in passes:
        mem.note(rows, mib * M, cold, whole)
    return mem


def _mib(mem, rows=14336, cold=None):
    r, b = mem.price(cold)
    return b / M / r * rows


def test_the_first_bad_pass_does_not_price_the_boot():
    mem = _run(CN.NeedMemory(), FIRST)
    assert _mib(mem) > 5438                                                                                # it counts while nothing better is known
    _run(mem, LATER[:1])
    assert _mib(mem) == pytest.approx(4268 / 13888 * 14336 * CN.ALONE, abs=2) and mem.lowered == 1         # the very next prompt puts it right (alone: 5 % on top)
    _run(mem, LATER[1:])
    dearest = max(mib / rows for rows, mib, _c, whole in LATER if whole)
    assert _mib(mem) == pytest.approx(dearest * 14336, abs=2)                                              # from then on the dearest of the comparable ones, nothing on top
    assert all(mib / rows * 14336 <= _mib(mem) + 1 for rows, mib, _c, whole in LATER)                      # and none of them took more than it was priced at


def test_many_cold_experts_again_are_priced_like_the_first_time():
    mem = _run(CN.NeedMemory(), FIRST + LATER)
    assert _mib(mem, cold=1698) == _mib(mem) == _mib(mem, cold=2000)
    assert _mib(mem, 13504, 3738) >= 5438 - 1 and _mib(mem, 13504, 3000) < _mib(mem, 13504, 3738)
    alone = _run(CN.NeedMemory(), LATER)                                                                   # nothing dearer known: 0.7 MiB a cold expert (device: 1 700 -> 3 738 cold, 4 280 -> 5 438)
    assert _mib(alone, 13504, 3738) == pytest.approx(_mib(alone, 13504) + 0.7 * (3738 - alone.now.cold) * 13504 / alone.now.rows, rel=1e-3)
    assert _mib(alone, 13504, 3738) >= 5438


def test_a_pass_that_takes_more_counts_at_once_and_a_kept_pool_never_lowers():
    mem = _run(CN.NeedMemory(), LATER)
    was = _mib(mem)
    mem.note(14336, 3000 * M, 1698, False)                                                                 # inside a kept pool: only a floor
    assert _mib(mem) == was
    mem.note(14336, 5000 * M, 1698, False)
    assert _mib(mem) == pytest.approx(5000, abs=1)
    mem.note(2176, 1116 * M, 40, True)                                                                     # a narrow pass says nothing about the wide ones
    assert _mib(mem) == pytest.approx(5000, abs=1)


def test_what_a_boot_learned_begins_the_next(tmp_path):
    p = str(tmp_path / "need.json")
    assert CN.load_seed("k", p) is None and CN.load_seed(None, p) is None
    mem = _run(CN.NeedMemory(), LATER)
    CN.save("k", mem.now, p, wait=True)
    CN.save("other", CN.Point(8192, 9 * M, 0), p, wait=True)
    seed = CN.load_seed("k", p)
    assert seed.rows == mem.now.rows and seed.took == pytest.approx(mem.now.took * CN.SEED, rel=1e-6) and seed.cold == mem.now.cold and set(json.load(open(p))) == {"k", "other"}
    nxt = CN.NeedMemory(seed)
    assert nxt.price() == (seed.rows, seed.took) and "from the boot before" in nxt.line()
    nxt.note(2752, 1808 * M, 60, True)                                                                     # the warm phase's pass: scaled up it asked for 11.2 GiB (12b)
    assert nxt.price() == (seed.rows, seed.took)
    _run(nxt, LATER[:1])
    assert _mib(nxt) < seed.took / M / seed.rows * 14336 and not nxt.seeded
    for bad in ("", "[1]", '{"k": {"rows": 0, "took": 5, "cold": 0}}', '{"k": 7}'):
        open(p, "w").write(bad)
        assert CN.load_seed("k", p) is None


# ---- in the real ChunkFit ----------------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def fit(monkeypatch, tmp_path):
    from flliper.srt import formhp_boot_measure as BM
    from flliper.srt import formhp_pfpool as PP

    monkeypatch.setenv("FLLIPER_PDFLIP_EVIDENCE_DIR", str(tmp_path))
    monkeypatch.setattr(BM, "armed_key", lambda: "model/32607MiB/8seats")
    lp = {"id": 1, "pool_start": 0, "rows": 0}
    monkeypatch.setattr(PP, "last_pass", lambda: dict(lp))
    monkeypatch.setattr(CF.ChunkFit, "_cpu_tier_count", staticmethod(lambda: lp.get("cpu", 2500)))
    monkeypatch.setitem(CN.LAST_COLD, "rows", 0)
    f = CF.ChunkFit(16384, 64)

    def ran(rows, mib, cold, whole):
        lp.update(id=lp["id"] + 1, pool_start=0 if whole else 3700 * M, rows=rows)
        f._pool_pass_id0 = lp["id"] - 1
        CN.note_cold(rows, cold)
        f._need_begin()
        got = f._learn_need(rows, mib * M)
        if got:
            f.sample = f.need_mem.price()
        f._cpu_tier_n = CF.ChunkFit._cpu_tier_count()

    f.ran, f.lp = ran, lp
    return f


def test_the_fit_prices_the_next_prompt_lower_and_hands_it_to_the_next_boot(fit, tmp_path, caplog):
    caplog.set_level("INFO")
    for p in FIRST:
        fit.ran(*p)
    dear = CF.need_bytes(14336, fit.sample)
    for p in LATER:
        fit.ran(*p)
    assert CF.need_bytes(14336, fit.sample) < 0.85 * dear and "FORMHP-CHUNK-NEED price=" in caplog.text and "a pool of its own" in caplog.text
    fit.lp["cpu"] = 5600                                                                                   # more than twice the experts in host RAM: as many cold ones are to be expected
    low = fit.sample
    fit._need_begin()
    assert fit.sample[1] > low[1]
    fit.lp["cpu"] = 2500
    fit._need_begin()
    assert fit.sample == low
    import time

    for _ in range(100):
        if (tmp_path / "formhp-chunk-need.json").exists():
            break
        time.sleep(0.02)
    nxt = CF.ChunkFit(16384, 64)
    assert nxt.sample is None
    nxt._need_begin()
    assert nxt.sample is not None and nxt.sample[0] >= 13000 and "from the boot before" in caplog.text


def test_switched_off_it_is_the_worst_pass_of_the_boot(fit, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CHUNK_NEED", "0")
    fit._need_begin()
    assert fit.need_mem is None and fit.sample is None
    monkeypatch.setattr(CN, "on", lambda: (_ for _ in ()).throw(RuntimeError("x")))
    fit.sample = (13504, 5438 * M)
    fit._need_begin()
    assert fit.sample == (13504, 5438 * M)                                                                 # never into the pass


def test_the_places_it_is_asked_at():
    import inspect

    src = inspect.getsource(CF.ChunkFit)
    assert src.index("pending = self._collect(torch, forward_ct) is False") < src.index("self._need_begin()   # qwen-uebertrag-1223 FORMHP-CHUNK-NEED") < src.index("what the pass before taught is learned")
    assert "learned = self._learn_need(int(rows), int(peak))" in src and "self.sample = (rows, peak) if learned is None else self.need_mem.price()" in src
    from flliper.srt.layers.moe import formhp_cold_stream as CS

    assert "_cneed.note_cold(int(self.tokens), int(self.cold_experts))" in inspect.getsource(CS)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
