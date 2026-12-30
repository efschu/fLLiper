# SPDX-License-Identifier: Apache-2.0
"""l3 (21.12., Befund C): the SAME prompt sent again resumes at the previous round's prompt-end anchor -- on the operation's tree settings.

Device 21.12. (operation 160a929921, D.log boot_..._150706): prompts of 59 533 / 65 660 tokens read ``FORMHP-REPREFILL ... matched=0 ...
lost=59392 cause=state_absent`` every ~30 s. Suspected: the per-path cap / _strict_make_room takes a fresh end state of an active session. Refuted here and
on the device: the identical prompt DOES resume at the prompt-end anchor on the REAL UnifiedRadixCache (CPU harnesses of
test_mamba_anchor_interval_path_cap_0924 and test_unified_radix_cache_unittest), plain and with the operation's settings -- EAGLE bigram keys + the
extra-buffer track (mamba_radix_cache_strategy='extra_buffer': the state sits at the TRACKED position below the chunk end, 59503 of 59533 on the device).
The device prompts were NOT identical: their paths part at depth 19 (node 217 [19, 7232), node 219 [7232, 14642); the old path's boundaries 7296 / 14746
are never split); FORMHP-REPREFILL's 1/64-sampled session chain could not see the difference (test_formhp_reprefill_exact_1221).
"""
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(__file__)

from array import array

import pytest
import torch

from flliper.srt.managers.schedule_batch import Req
from flliper.srt.mem_cache import unified_radix_cache as urc
from flliper.srt.mem_cache.base_prefix_cache import MatchPrefixParams
from flliper.srt.mem_cache.radix_cache import RadixKey
from flliper.srt.mem_cache.unified_cache_components.tree_component import ComponentType
from flliper.srt.runtime_context import get_context
from flliper.srt.sampling.sampling_params import SamplingParams

from test_mamba_anchor_interval_path_cap_0924 import _chunk, _fixture, _nodes, _req
from test_formhp_ankerlimit_1110 import _d_env
from test_unified_radix_cache_unittest import CacheConfig, build_fixture


def _finish_with_output(fx, req, prompt, out):
    """The round ends: the prompt's rest and ``out`` output tokens are written, the finished insert's key is prompt + output."""
    start = len(req.prefix_indices)
    total = len(prompt) + len(out)
    fx.pool.write((req.req_pool_idx, slice(start, total)), fx.allocator.alloc(total - start))
    req.set_extend_range(start, total)
    req.output_ids = array("q", out)
    req.kv_committed_len = total
    req.kv_allocated_len = total
    fx.cache.cache_finished_req(req, is_insert=True)


def _states(cache):
    return sorted(d for d, n in _nodes(cache) if n.component_data[ComponentType.MAMBA].value is not None)


@pytest.mark.parametrize("end_mark", [False, True], ids=["formb_no_end_mark", "end_mark_armed"])
def test_plain_harness_the_same_prompt_again_resumes_at_the_prompt_end_anchor(monkeypatch, end_mark):
    monkeypatch.setattr(urc, "_PDFLIP_END_ANCHOR", end_mark)
    _d_env(monkeypatch)
    fx = _fixture()
    prompt = list(range(700, 700 + 40))
    r1 = _req(fx, "a", prompt)
    for end in (12, 25, 37):
        _chunk(fx, r1, end)
    _finish_with_output(fx, r1, prompt, [9001, 9002, 9003])
    r2 = _req(fx, "b", prompt)
    assert len(r2.prefix_indices) == 37, (len(r2.prefix_indices), _states(fx.cache))


# --------------------------------------------------------------------------------------------- the operation's settings
class _Op:
    """build_fixture with EAGLE bigram keys + extra_buffer, driven like the scheduler drives a Form B round."""

    def __init__(self, monkeypatch, end_mark):
        monkeypatch.setattr(urc, "_PDFLIP_END_ANCHOR", end_mark)
        _d_env(monkeypatch)
        monkeypatch.setattr(get_context(), "_server_args", get_context()._server_args)      # (build_fixture publishes its own for the whole process: whoever comes behind this test finds what was there)
        cfg = CacheConfig(components=(ComponentType.FULL, ComponentType.MAMBA), enable_mamba_extra_buffer=True, is_eagle=True,
                          mamba_cache_size=24, kv_size=512, max_context_len=256)
        self.cache, self.allocator, self.pool = build_fixture(cfg)

    def req(self, rid, prompt):
        req = Req(rid=rid, origin_input_text="", origin_input_ids=array("q", prompt),
                  sampling_params=SamplingParams(temperature=0, max_new_tokens=8))
        self.pool.alloc([req])
        req.output_ids = array("q")
        req.full_untruncated_fill_ids = array("q", prompt)
        req.swa_uuid_for_lock = None
        req.extra_key = None
        mr = self.cache.match_prefix(MatchPrefixParams(key=RadixKey(array("q", prompt), limit=len(prompt) - 1), req=req, cow_mamba=True))
        req.prefix_indices = mr.device_indices.to(torch.int64)
        req.cache_protected_len = len(req.prefix_indices)
        req.last_node = mr.last_device_node
        self.cache.inc_lock_ref(req.last_node)
        if len(req.prefix_indices):
            self.pool.write((req.req_pool_idx, slice(0, len(req.prefix_indices))), req.prefix_indices)
        return req

    def chunk(self, req, end, track):
        start = len(req.prefix_indices)
        self.pool.write((req.req_pool_idx, slice(start, end)), self.allocator.alloc(end - start))
        req.set_extend_range(start, end)
        req.mamba_last_track_seqlen = track
        self.cache.cache_unfinished_req(req, chunked=True)

    def finish(self, req, prompt, out, track):
        start = len(req.prefix_indices)
        total = len(prompt) + len(out)
        self.pool.write((req.req_pool_idx, slice(start, total)), self.allocator.alloc(total - start))
        req.set_extend_range(start, total)
        req.output_ids = array("q", out)
        req.full_untruncated_fill_ids = array("q", list(prompt) + list(out))
        req.kv_committed_len = total
        req.kv_allocated_len = total
        req.mamba_last_track_seqlen = track
        self.cache.cache_finished_req(req, is_insert=True)


@pytest.mark.parametrize("end_mark", [False, True], ids=["formb_no_end_mark", "end_mark_armed"])
def test_operation_settings_the_same_prompt_again_resumes_at_the_prompt_end_anchor(monkeypatch, end_mark):
    op = _Op(monkeypatch, end_mark)
    prompt = list(range(700, 700 + 40))
    r1 = op.req("a", prompt)
    for end, track in ((12, 10), (25, 22), (40, 37)):     # the tracked state sits below each chunk end, like 59533 -> 59503
        op.chunk(r1, end, track)
    print("states after the prefill:", _states(op.cache))
    op.finish(r1, prompt, [9001, 9002, 9003, 9004], track=42)
    print("states after the finish:", _states(op.cache))
    r2 = op.req("b", prompt)
    print("resume of the identical prompt:", len(r2.prefix_indices), getattr(r2, "_rp_state", None))
    assert len(r2.prefix_indices) == 37, (len(r2.prefix_indices), _states(op.cache), getattr(r2, "_rp_state", None))
