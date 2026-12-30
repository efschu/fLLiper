# SPDX-License-Identifier: Apache-2.0
"""formhp-cxxguard-1101: 230p -- the CXXLOOP selftest's first engine run died in a DEVICE-SIDE ASSERT (gpucore.693: indexSelectSmallIndex<BFloat16,
long>, index -1); no Python except sees it. Pinned (CPU): the token-id check before the engine run (bad ids, the accept's -1 padding beyond ``commit`` is legal,
the abort leaves the engine unstarted and raises into the existing rollback), the read log (which named tensors a segment reads, where an index-like op's index
comes from), the switch."""
from __future__ import annotations

import logging
import os
import sys
import types

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flliper.srt.environ import envs
from flliper.srt.speculative import formhp_cxx_tail as ct
from flliper.srt.speculative import formhp_record_reads as rrd


def test_bad_ids_negative_out_of_range_and_the_legal_padding():
    assert rrd.bad_ids(torch.tensor([1, 2, 3]), 10) is None
    assert "min -1" in rrd.bad_ids(torch.tensor([1, -1, 3]), 10)
    assert ">= vocab 10" in rrd.bad_ids(torch.tensor([1, 10]), 10)
    assert rrd.bad_ids(torch.tensor([4294967295, 1], dtype=torch.int64), 10) is not None     # 0xFFFFFFFF as a positive int64: out of range
    assert rrd.bad_ids(None, 10) is None and rrd.bad_ids(torch.empty(0, dtype=torch.int64), 10) is None
    out = torch.tensor([[5, 6, -1, -1], [7, -1, -1, -1]])                                   # an accept output pads past the commit length
    assert rrd.bad_ids(out, 10, valid_prefix=[2, 1]) is None
    assert "min -1" in rrd.bad_ids(out, 10, valid_prefix=[3, 1])
    assert rrd.bad_ids(torch.tensor([1, 2]), None) is None                                   # no vocab known: only negatives are judged


def test_token_guard_names_every_finding():
    f = rrd.token_guard([("a", torch.tensor([0, 1]), None), ("b", torch.tensor([-1]), None), ("c", torch.tensor([99]), None)], 10)
    assert len(f) == 2 and f[0].startswith("b:") and f[1].startswith("c:")


def _tail(vocab=100):
    t = object.__new__(ct.CxxTail)
    mr = types.SimpleNamespace(model_config=types.SimpleNamespace(vocab_size=vocab))
    t.w = types.SimpleNamespace(draft_model_runner=mr, _draft_block_tokens_buf=torch.tensor([[1, 2], [3, 4], [0, 0]]))
    return t


def _ctx(draft):
    return types.SimpleNamespace(bs=2, draft_tokens=draft)


def _py_out(bonus=(5, 6)):
    return (torch.tensor([[5, 6, -1], [7, -1, -1]]), None, None, types.SimpleNamespace(bonus_tokens=torch.tensor(list(bonus))))


def _ref():
    return {"commit": torch.tensor([2, 1])}


def _entry():
    return types.SimpleNamespace(key=(2, True, 256))


def test_guard_passes_on_sane_tokens_and_ignores_the_padding_rows(caplog):
    t = _tail()
    with caplog.at_level(logging.INFO):
        t._pre_run_guard(_ctx(torch.tensor([1, 2, 3])), _py_out(), _ref(), {"small": []}, _entry())
    assert any("GUARD ok" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("which", ["draft", "block", "bonus", "out"])
def test_guard_aborts_before_the_engine_run_on_each_token_tensor(which, caplog):
    t = _tail()
    draft, out = torch.tensor([1, 2, 3]), _py_out()
    if which == "draft":
        draft = torch.tensor([1, -1, 3])
    elif which == "block":
        t.w._draft_block_tokens_buf = torch.tensor([[1, -1], [3, 4], [0, 0]])
    elif which == "bonus":
        out = _py_out(bonus=(5, -1))
    else:
        out = (torch.tensor([[5, -1, -1], [7, -1, -1]]), None, None, out[3])
    with caplog.at_level(logging.ERROR):
        with pytest.raises(RuntimeError, match="pre-run guard"):
            t._pre_run_guard(_ctx(draft), out, _ref(), {"small": []}, _entry())
    assert any("GUARD ABORT" in r.getMessage() and "no engine run was started" in r.getMessage() for r in caplog.records)


def test_a_padding_row_beyond_bs_is_not_a_finding():
    t = _tail()
    t.w._draft_block_tokens_buf = torch.tensor([[1, 2], [3, 4], [-1, -1]])
    t._pre_run_guard(_ctx(torch.tensor([1, 2, 3])), _py_out(), _ref(), {"small": []}, _entry())


def test_guard_switch_off_runs_nothing():
    t = _tail()
    with envs.FLLIPER_FORMHP_CXXLOOP_GUARD.override(False):
        t._pre_run_guard(_ctx(torch.tensor([-1])), _py_out(), _ref(), {"small": []}, _entry())


def test_the_guard_runs_before_the_engine_run_in_the_selftest_source():
    import inspect

    # formhp-mtp-cxxtail-1105 (E3): _record_and_test = _record_stretch + _install + _check_run; the engine run lives in _check_run
    assert "self._check_run(" in inspect.getsource(ct.CxxTail._record_and_test)
    src = inspect.getsource(ct.CxxTail._check_run)
    assert 0 < src.index("self._pre_run_guard(") < src.index("self.engine.run_command(")
    assert src.index("engine_ran = True") < src.index("self._pre_run_guard(")        # a guard abort is rolled back like a failed run


def test_readlog_names_the_tensors_a_segment_reads_and_the_source_of_an_index():
    table = torch.randn(10, 4)
    ids = torch.tensor([1, 2, 3])
    nm = rrd.NameMap([("small:ids", ids), ("static:table", table)], devices=("cpu",)).finish()
    seg = [0]
    log = rrd.ReadLog(nm, lambda: seg[0])
    with log:
        a = torch.index_select(table, 0, ids)                    # index = a named tensor
        seg[0] = 1
        mid = ids + 1                                            # an intermediate produced inside the "capture"
        b = torch.embedding(table, mid)
    assert a.shape == (3, 4) and b.shape == (3, 4)
    text = "\n".join(log.lines("k"))
    assert "seg=0 reads named: static:table" in text and "small:ids" in text
    assert "index_select" in text and "int64[3]:small:ids" in text                      # seg 0: idx comes from the tracked tensor
    assert "embedding" in text and "int64[3]:cap" in text                               # seg 1: idx produced inside the capture
    assert nm.label(mid) == "cap" and nm.label(table[2:4]) == "static:table"


def test_readlog_never_breaks_the_op_on_an_instrument_error(monkeypatch):
    nm = rrd.NameMap([], devices=("cpu",)).finish()
    log = rrd.ReadLog(nm, lambda: (_ for _ in ()).throw(RuntimeError("seg")))
    with log:
        r = torch.ones(2) + 1
    assert r.tolist() == [2.0, 2.0]


def test_token_named_picks_integer_token_tensors_only():
    named = [("w._draft_block_tokens_buf", torch.zeros(2, dtype=torch.int64)), ("w.logits", torch.zeros(2)), ("m.flag", torch.zeros(2, dtype=torch.bool)),
             ("v.bonus_tokens", torch.zeros(2, dtype=torch.int32)), ("m.map", torch.zeros(2, dtype=torch.int64))]
    assert [n for n, _t in rrd.token_named(named)] == ["w._draft_block_tokens_buf", "v.bonus_tokens"]
