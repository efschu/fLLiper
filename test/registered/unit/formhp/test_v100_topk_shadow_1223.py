# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1223 (v100; do both selections take the same VALUES on real scores?): the measuring mode srt.ml5_topk_shadow. The card's kernels are the torch stand-in of
test_v100_topk_flashinfer_1223; the steps, the hook in the model's ``index_request_picks`` and everything the line counts are the real ones."""
import logging
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_v100_topk_flashinfer_1223 as T  # noqa: E402

from flliper.kernels.ops.attention import dsa_index_score as D  # noqa: E402
from flliper.kernels.ops.elementwise import sdsa_topk as K  # noqa: E402
from flliper.kernels.ops.elementwise import topk_flashinfer as F  # noqa: E402
from flliper.srt import formhp_pf2b_switches as sw  # noqa: E402
from flliper.srt import ml5_topk_shadow as S  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

_clean, TOPK = T._clean, T.TOPK


class Restless(T.Library):
    """The same picks in another order at every call, as a kernel of many blocks may return them."""

    def _pick(self, sc, lens, k):
        got = super()._pick(sc, lens, k)
        self.turn = getattr(self, "turn", 0) + 1
        return got.roll(self.turn, dims=1) if bool((got >= 0).all()) else got


@pytest.fixture(autouse=True)
def _off(monkeypatch):
    monkeypatch.delenv(S.ENV, raising=False)
    S._fresh("0", 0)
    yield
    S._fresh("0", 0)


def _step(monkeypatch, lib, *, ties=False, rows=9, n=700, short=False):
    """One step of a prefill as the served kernel leaves it: (scores, lengths, served picks, kernel)."""
    T._arm(monkeypatch, lib)
    g = torch.Generator().manual_seed(11)
    sc = torch.randn(rows, n, generator=g)
    if ties:
        sc = (sc * 4).round() / 4
    lens = torch.full((rows,), n, dtype=torch.int32)
    if short:
        lens[0] = 5
    run = F.prefill_topk("cpu", n, TOPK)
    return sc, lens, run(sc, lens, torch.empty((rows, TOPK), dtype=torch.int32)), run


def _line(caplog):
    got = [r for r in caplog.records if r.getMessage().startswith(S.NAME)]
    return got[-1].levelno, got[-1].getMessage(), len(got)


def test_equal_values_and_the_end_by_itself(monkeypatch, caplog):
    sc, lens, served, run = _step(monkeypatch, T.Library(), short=True)
    before = served.clone()
    assert not S.due()
    monkeypatch.setenv(S.ENV, "2")
    with caplog.at_level(logging.INFO):
        for _ in range(5):
            if S.due():
                S.look(sc, lens, served, run, 1500)
    lvl, line, n = _line(caplog)
    assert n == 1 and lvl == logging.INFO and "done: looks=2 keys=700..700" in line and not S.due() and torch.equal(served, before)
    assert "radix rows=8 other_values=0 other_set=0 twice_other_set=0 twice_other_order=0" in line and "cub rows=8 other_values=0 other_set=0" in line
    assert "tied_at_the_kth=0 most_left_out=0" in line and "exactly" in line
    monkeypatch.setenv(S.ENV, "1:again")
    assert S.due()
    monkeypatch.setenv(S.ENV, "0")
    with caplog.at_level(logging.INFO):
        assert not S.due()
    assert "taken out: looks=0" in _line(caplog)[1]


def test_ties_are_counted_and_another_set_at_a_tie_is_no_other_value(monkeypatch, caplog):
    sc, lens, served, run = _step(monkeypatch, T.Library(), ties=True)
    idx = [0, 2, 5, 8]
    want_tie = []
    for t in idx:
        last = sc[t].topk(TOPK).values[-1]
        want_tie.append(int((sc[t] == last).sum()) - int((sc[t].topk(TOPK).values == last).sum()))
    monkeypatch.setenv(S.ENV, "1")
    with caplog.at_level(logging.INFO):
        assert S.due()
        S.look(sc, lens, served, run, 1500)
    _lvl, line, _n = _line(caplog)
    assert min(want_tie) > 0 and f"tied_at_the_kth=4 most_left_out={max(want_tie)}" in line
    assert "radix rows=4 other_values=0 other_set=4" in line and "cub rows=4 other_values=0 other_set=4" in line                      # the stand-in takes the other end of a tie


def test_a_kernel_that_never_repeats_its_order_is_named(monkeypatch, caplog):
    sc, lens, served, run = _step(monkeypatch, Restless())
    monkeypatch.setenv(S.ENV, "1")
    with caplog.at_level(logging.INFO):
        assert S.due()
        S.look(sc, lens, served, run, 1500)
    line = _line(caplog)[1]
    assert line.count("other_values=0 other_set=0 twice_other_set=0 twice_other_order=4") == 2


def test_another_value_is_an_error(monkeypatch, caplog):
    lib = T.Library()
    sc, lens, served, run = _step(monkeypatch, lib)
    lib.fault = "the next best key"
    served = run(sc, lens, torch.empty_like(served))
    monkeypatch.setenv(S.ENV, "1")
    with caplog.at_level(logging.INFO):
        assert S.due()
        S.look(sc, lens, served, run, 1500)
    lvl, line, _n = _line(caplog)
    assert lvl == logging.ERROR and "OTHER VALUES" in line and "radix rows=4 other_values=4 other_set=4" in line and "cub rows=4 other_values=4" in line


def test_the_models_own_steps_are_looked_at_and_their_picks_stay(monkeypatch, caplog):
    from flliper.srt.mem_cache.sparse_mqa_kv_pool import quant_index_rows
    from flliper.srt.models import mistral_large_5 as M

    lib = T.Library()
    T._arm(monkeypatch, lib)
    monkeypatch.setattr(D, "dsa_index_scores_tile", T._tile)
    g = torch.Generator().manual_seed(3)
    ctx, rows = 700, 60
    q, w = (torch.randn(rows, 4, 128, generator=g) * 2).to(torch.bfloat16), torch.rand(rows, 4, generator=g) + 0.1
    tile = D.q_fp8_rows(q, w)
    keys = quant_index_rows(torch.randn(800, 128, generator=g).to(torch.bfloat16))
    page, pos = torch.randperm(800, generator=g)[:ctx].to(torch.int32), torch.arange(ctx - rows, ctx)

    def picks():
        sel = torch.full((rows, TOPK), -1, dtype=torch.int32)
        M.index_request_picks(sel, torch.empty(17 * ctx), 0, rows, ctx, 1500, pos, tile, q, w, keys, page, {}, TOPK)
        return sel

    plain = picks()
    calls = len(lib.calls)
    monkeypatch.setenv(S.ENV, "3")
    with caplog.at_level(logging.INFO):
        assert torch.equal(picks(), plain)
    line = _line(caplog)[1]
    assert "looks=3" in line and "radix rows=12 other_values=0" in line and "cub rows=12 other_values=0" in line                         # 17 rows a step: three of the four steps
    cubs = [c for c in lib.calls[calls:] if c[0] == "cub"]
    assert len(cubs) == 6 and all(c[1] == (4, 1500) for c in cubs)                                                                     # over the table's width, as a recorded pass
    assert not F._ARMED[0].streams                                                                                                     # no stream's work bytes were taken for it
    lib.calls.clear()
    assert torch.equal(picks(), plain) and {c[0] for c in lib.calls} == {"radix"}                                                       # ended by itself


def test_without_the_library_the_steps_are_left_alone(monkeypatch):
    monkeypatch.setenv(S.ENV, "1")
    assert F.cub_once(torch.zeros(2, 700), torch.tensor([700, 700], dtype=torch.int32), 1500, TOPK) is None
    assert S.ENV in sw.NAMES
    assert K.sdsa_topk_slots is not None


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
