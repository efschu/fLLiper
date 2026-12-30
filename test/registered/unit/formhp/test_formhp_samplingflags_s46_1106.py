# SPDX-License-Identifier: Apache-2.0
"""§46: the batch-wide sampling flags follow the KEPT requests after a filter (230du: a selacc variant need_top_k=True with every row at
TOP_K_ALL -- a stale flag of a finished request -- failed its SEGGRAPH self-test, strict CXXWARM BOOT FAIL), and a SEGGRAPH self-test failure
names its first differing field / element."""

import inspect
import types

import torch

from flliper.srt.managers import schedule_batch as sb
from flliper.srt.sampling.sampling_params import TOP_K_ALL
from flliper.srt.speculative import formhp_segment_graph as sgm


def _req(top_k=TOP_K_ALL, top_p=1.0, min_p=0.0):
    return types.SimpleNamespace(sampling_params=types.SimpleNamespace(top_k=top_k, top_p=top_p, min_p=min_p))


def test_filtered_flags_are_read_again_from_the_kept_requests():
    si = types.SimpleNamespace(need_top_k_sampling=True, need_top_p_sampling=True, need_min_p_sampling=True, is_all_greedy=False,
                               is_any_greedy=False)
    sb._refresh_sampling_flags(si, [_req(), _req()])          # the request with top_k=20 / top_p=0.8 / min_p=0.1 finished
    assert (si.need_top_k_sampling, si.need_top_p_sampling, si.need_min_p_sampling, si.is_all_greedy, si.is_any_greedy) == \
        (False, False, False, False, False)
    sb._refresh_sampling_flags(si, [_req(top_k=20), _req(top_k=1, top_p=0.9)])
    assert (si.need_top_k_sampling, si.need_top_p_sampling, si.is_all_greedy, si.is_any_greedy) == (True, True, False, True)
    sb._refresh_sampling_flags(si, [_req(top_k=1), _req(top_k=0)])
    assert si.is_all_greedy is True
    sb._refresh_sampling_flags(None, [_req()])                  # nothing to refresh: no error
    sb._refresh_sampling_flags(si, [])


def test_filter_batch_refreshes_right_behind_the_sampling_filter():
    src = inspect.getsource(sb.ScheduleBatch.filter_batch)
    i = src.index("self.sampling_info.filter_batch(keep_indices, keep_indices_device)")
    assert src.index("_refresh_sampling_flags(self.sampling_info, self.reqs)") > i


def test_first_diff_names_the_field_and_the_element():
    a = (torch.tensor([1, 2, 3]), torch.tensor([0.5, 0.25, 1.0, 2.0]))
    b = (torch.tensor([1, 2, 3]), torch.tensor([0.5, 0.25, 1.0, 2.5]))
    d = sgm._first_diff(a, b, [], [], None, 0, None, None)
    assert d.startswith("out[1] (4,):float32 n_diff=1 first=3 eager=2.0 replay=2.5")
    assert sgm._first_diff(a, a, [torch.tensor([7])], [torch.tensor([7])], None, 0, None, None) == "-"
    m = sgm._first_diff(a, a, [torch.tensor([7, 9])], [torch.tensor([7, 8])], None, 0, None, None)
    assert m.startswith("mutable[0] (2,):int64 n_diff=1 first=1 eager=8 replay=9")
    assert sgm._first_diff(a, a, [], [], torch.tensor([0, 1]), 0, None, None) == "zero_check 0->1"
    assert "first_diff=%s" in inspect.getsource(sgm.SegmentGraph._first)
