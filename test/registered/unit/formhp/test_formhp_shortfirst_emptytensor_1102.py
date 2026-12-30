"""shortfirst-emptytensor-1102: formhp_short_first.uncached must not take the truth value of req.prefix_indices.

Crash 230ai-2 (boot ..._6237a6311d_1102_205826): RuntimeError 'Boolean value of Tensor with no values is ambiguous' in
uncached() at `len(getattr(req, "prefix_indices", ()) or ())` -- prefix_indices was an empty torch.Tensor. CPU only."""
import types

import torch

from flliper.srt import formhp_short_first as sf
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _req(prefix, host_hit=0, total=1000):
    return types.SimpleNamespace(origin_input_ids=list(range(total)), output_ids=[], num_matched_prefix_tokens=0,
                                 prefix_indices=prefix, host_hit_length=host_hit, state_anchor_depth=None)


def test_empty_tensor_prefix_is_zero_cached_not_a_crash():
    assert sf.uncached(_req(torch.empty(0, dtype=torch.int64))) == 1000


def test_tensor_prefix_counts_its_length():
    assert sf.uncached(_req(torch.arange(300), host_hit=200)) == 500


def test_none_and_missing_prefix():
    assert sf.uncached(_req(None)) == 1000
    r = _req(None)
    del r.prefix_indices
    assert sf.uncached(r) == 1000


def test_total_len_with_tensors():
    r = types.SimpleNamespace(origin_input_ids=torch.arange(10), output_ids=torch.empty(0))
    assert sf._total_len(r) == 10
