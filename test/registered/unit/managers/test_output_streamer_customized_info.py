import unittest
from types import SimpleNamespace

from flliper.srt.disaggregation.utils import DisaggregationMode
from flliper.srt.managers.io_struct import unwrap_from_pickle
from flliper.srt.managers.scheduler_components.output_streamer import (
    _GenerationStreamAccumulator,
)
from flliper.srt.speculative.spec_info import SpeculativeAlgorithm
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class _FakeReq:
    def __init__(self, rid, output_ids, customized_info=None):
        self.rid = rid
        self.http_worker_ipc = None
        self.finished_reason = None
        self.finished_output = False
        self.finished_len = None
        self.stream = False
        self.sampling_params = SimpleNamespace(
            stream_interval=None,
            skip_special_tokens=True,
            spaces_between_special_tokens=True,
            no_stop_trim=False,
        )
        self.output_ids = output_ids
        self.output_ids_through_stop = output_ids
        self.send_token_offset = 0
        self.send_output_token_logprobs_offset = 0
        self.send_decode_id_offset = 0
        self.decoded_text = ""
        self.origin_input_ids = []
        self.reasoning_tokens = 0
        self.cached_tokens = 0
        self.retraction_count = 0
        self.time_stats = None
        self.mm_image_tokens = 0
        self.mm_audio_tokens = 0
        self.mm_video_tokens = 0
        self.multimodal_inputs = None
        self.customized_info = customized_info

    def finished(self):
        return False

    def init_incremental_detokenize(self):
        return self.output_ids_through_stop, 0

    def check_match_stop_str_prefix(self):
        return False


class TestReasoningNeverExceedsCompletion(unittest.TestCase):
    """nemochonk-1219 (f1e): a speculative accept run overshoots the stop -- the counter saw every accepted token, the
    output ends at ``finished_len``. Device 19.12.: 'completion=84 reasoning=85'."""

    def _acc(self):
        return _GenerationStreamAccumulator(
            return_logprob=False, return_hidden_states=False, return_routed_experts=False, return_indexer_topk=False,
            spec_algorithm=SpeculativeAlgorithm.NONE, disaggregation_mode=DisaggregationMode.NULL,
            default_stream_interval=1, default_force_stream_interval=1, get_cached_tokens_details=lambda req: None,
        )

    def test_the_reported_count_is_bounded_by_the_output_handed_over(self):
        from flliper.srt.managers.schedule_batch import Req

        # a request cut by the length cap INSIDE its think block: 84 tokens kept, the last accept run brought one more
        cut = _FakeReq("cut", list(range(100, 184)))
        counted = SimpleNamespace(_is_reasoning_over=False, reasoning_tokens=0, _reasoning_head_seen=False)
        Req.update_reasoning_tokens(counted, [34] + list(range(100, 180)), 35, 34)      # [THINK] + 80 tokens
        Req.update_reasoning_tokens(counted, [180, 181, 182, 183], 35, 34)             # the last run: 4 accepted, 3 kept
        self.assertEqual(counted.reasoning_tokens, 85)
        cut.reasoning_tokens = counted.reasoning_tokens
        # a request whose think block ended: the count stays what it is
        done = _FakeReq("done", [34, 1, 2, 35, 7, 8, 9])
        done.reasoning_tokens = 4
        acc = self._acc()
        acc.accept(req=cut)
        acc.accept(req=done)
        self.assertEqual(list(acc.completion_tokens), [84, 7])
        self.assertEqual(list(acc.reasoning_tokens), [84, 4])


class TestOutputStreamerCustomizedInfo(unittest.TestCase):
    def test_customized_info_is_padded_for_mixed_batches(self):
        accumulator = _GenerationStreamAccumulator(
            return_logprob=False,
            return_hidden_states=False,
            return_routed_experts=False,
            return_indexer_topk=False,
            spec_algorithm=SpeculativeAlgorithm.NONE,
            disaggregation_mode=DisaggregationMode.NULL,
            default_stream_interval=1,
            default_force_stream_interval=1,
            get_cached_tokens_details=lambda req: None,
        )

        accumulator.accept(req=_FakeReq("r0", [10, 11]))
        accumulator.accept(
            req=_FakeReq(
                "r1",
                [20, 21, 22],
                customized_info={"probe": [200, 201, 202]},
            )
        )
        accumulator.accept(req=_FakeReq("r2", [30], customized_info={"other": [300]}))

        payload = accumulator.to_payload(dp_rank=0, is_idle_batch=False)
        customized_info = unwrap_from_pickle(payload.customized_info)

        self.assertEqual(payload.output_ids, [[10, 11], [20, 21, 22], [30]])
        self.assertEqual(
            customized_info["probe"],
            [[None, None], [200, 201, 202], [None]],
        )
        self.assertEqual(
            customized_info["other"],
            [[None, None], [None, None, None], [300]],
        )


if __name__ == "__main__":
    unittest.main()
