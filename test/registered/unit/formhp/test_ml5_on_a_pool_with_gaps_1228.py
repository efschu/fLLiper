# SPDX-License-Identifier: Apache-2.0
"""Whoever works with Mistral Large 5's recurrent states, once more on a pool whose slots and rows do not lie one behind the other (FORMHP-ONE-PIECE): the suites that hold the runtime's passes against the sequence form -- prompts in
chunks, decode, checks and their commits, the prefix tree's snapshots and a turn's second one, the streamed K/V -- and those of the short and the wide read of a prompt's rest. Between two slots, and between two rows, lies garbage: who
counts on a dense pool, or reads what he has not written, is red here."""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "models")]
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import pytest  # noqa: E402

import test_formhp_wide_round_1223 as WT  # noqa: E402
import test_mistral_large_5_1219 as ML5T  # noqa: E402
from flliper.srt import formhp_statecache as S  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402
from test_formhp_wide_round_1223 import _env, _mask  # noqa: E402,F401 -- fixtures
from test_ml5_model_on_one_piece_1228 import in_one_piece  # noqa: E402

register_cpu_ci(est_time=240, suite="base-a-test-cpu")


class _Gaps:
    @classmethod
    def setUpClass(cls):
        cls.born, cls.kept = S.born_pool, []
        S.born_pool = in_one_piece(cls.kept)
        try:
            super().setUpClass()
        finally:
            S.born_pool = cls.born
        assert len(cls.kept) == 1 and not cls.r2t.mamba_pool.mamba_cache.temporal[0].is_contiguous()
        cls.r2t.mamba_pool.mamba_cache.temporal.zero_(), cls.r2t.mamba_pool.mamba_cache.conv[0].zero_()       # (as a pool is born; what lies between them stays garbage)

    @classmethod
    def tearDownClass(cls):
        k = cls.kept[0]
        for raw, e in ((k.raw, k.slot), (k.raw_r, k.row)):
            assert (raw.view(-1, e.bytes)[:, e.used:] == 0x7F).all(), "nobody writes between them"
        super().tearDownClass()


class TestPoolsWithGaps(_Gaps, ML5T.TestMistralLarge5RuntimePools):
    pass


class TestPoolsWithGapsStreamed(_Gaps, ML5T.TestMistralLarge5RuntimePoolsStreamed):
    pass


@pytest.fixture(autouse=True)
def _gaps(monkeypatch, request):
    if request.cls is None:                                    # (the chain drafter's model keeps a state a step; the block drafter's ring of records has a pool of its own)
        kept = []
        monkeypatch.setattr(S, "born_pool", in_one_piece(kept))
        yield
        assert kept, "the pool under this test is the dense one"
    else:
        yield


@pytest.mark.parametrize("n", [1, 2, 3, 7, 25, 31, 32, 33, 45, 63, 64])
def test_a_rest_in_wide_rounds_is_the_prompt_pass(n, monkeypatch):
    WT.test_a_rest_in_wide_rounds_is_the_prompt_pass(n, 4, False, monkeypatch)


@pytest.mark.parametrize("rests, keep, second", [([224], {0: 192}, [(0, 40), (0, 200)]), ([150], {0: 128}, [(0, 100), (0, 101), (0, 150)]), ([90, 70], {0: 64, 1: 64}, [(1, 3), (0, 64)]), ([20], {}, [(0, 7)]),
                                                  ([30], {0: 9}, [(0, 4), (0, 17), (0, 29)])])
def test_every_kept_state_of_a_long_rest(rests, keep, second, monkeypatch):
    WT.test_every_kept_state_of_a_long_rest(rests, keep, second, 4, False, monkeypatch)


def test_the_quickest_way_goes(monkeypatch):
    WT.test_the_quickest_way_goes(monkeypatch)


def test_the_start_records_the_wide_round(monkeypatch, caplog):
    """MUTANT (the records of all rows as one): FORMHP-WIDE-ROUND NOT recorded, an error in the log and red here."""
    from flliper.srt import formhp_worker_forward as wf
    from flliper.srt.model_executor.runner import decode_cuda_graph_runner as DG
    from flliper.srt.speculative import formhp_wide_round as WR
    import contextlib
    import types

    import torch

    w, _b = WT._world(monkeypatch, [25], 4, False, wide=False)
    g, seen = w.graphs, []
    r = g.model_runner
    r.spec_algorithm, r.model, r.tp_group, r.device = types.SimpleNamespace(is_speculative=lambda: True), torch.nn.Identity(), None, torch.device("cpu")
    r.attn_backend.linear_attn_backend.forward_metadata = WT.Metadata(torch.tensor([1]))
    monkeypatch.setattr(wf, "formhp_graph_hooks", lambda runner: types.SimpleNamespace(max_rows=32))
    monkeypatch.setattr(DG.torch_compile_decoration, "patch_model", lambda *a, **k: contextlib.nullcontext("forward"))
    g.capture_one_shape = lambda size, forward, stream, name: seen.append((size, name, getattr(w.m.p.mamba_pool, "verify_places", None) is not None))
    with caplog.at_level("INFO"):
        WR.capture(g, None)
    assert seen == [(1, "wide32", True)] and WR.of(r).W == 32 and "recorded: one request, 32 rows" in caplog.text
    assert "NOT recorded" not in caplog.text
    assert not [x.getMessage() for x in caplog.records if x.name == WR.logger.name and x.levelname in ("WARNING", "ERROR")]      # (others warn of what this test does: the same request ids once more)
    monkeypatch.setattr(WR, "_in_one_row", lambda pool, W: {"mamba_cache": WR.whole_rows(pool.mamba_cache.intermediate_ssm, 1, W)})
    del g._formhp_wide
    WR.capture(g, None)
    assert WR.of(r) is None and [x for x in caplog.records if x.levelname == "ERROR" and "NOT recorded" in x.getMessage()]
