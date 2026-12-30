"""--preferred-sampling-params must reach a chat request.

``to_sampling_params()`` always names temperature / top_p / top_k / min_p, so the merge in the tokenizer manager
(preferred first, the request's on top) never let an operator default through on /v1/chat/completions.

Priority: user value > --preferred-sampling-params > model generation config > OpenAI defaults.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from flliper.srt.entrypoints.openai.protocol import ChatCompletionRequest
from flliper.srt.entrypoints.openai.serving_chat import _preferred_sampling_defaults
from flliper.test.test_utils import CustomTestCase


def _tm(pref):
    return SimpleNamespace(server_args=SimpleNamespace(preferred_sampling_params=pref))


def _params(pref, model_cfg=None, **req):
    defaults = {**(model_cfg or {}), **_preferred_sampling_defaults(_tm(pref))}
    r = ChatCompletionRequest(model="x", messages=[{"role": "user", "content": "hi"}], **req)
    return r.to_sampling_params(stop=[], model_generation_config=defaults)


class TestPreferredSamplingChat(CustomTestCase):
    def test_default_reaches_a_silent_request(self):
        self.assertEqual(_params({"min_p": 0.005})["min_p"], 0.005)

    def test_the_request_wins(self):
        self.assertEqual(_params({"min_p": 0.005}, min_p=0.0)["min_p"], 0.0)
        self.assertEqual(_params({"min_p": 0.005}, min_p=0.1)["min_p"], 0.1)

    def test_over_the_model_config_and_only_the_named_key(self):
        p = _params({"min_p": 0.005}, model_cfg={"min_p": 0.2, "temperature": 0.7})
        self.assertEqual((p["min_p"], p["temperature"], p["top_p"]), (0.005, 0.7, 1.0))

    def test_unset_changes_nothing(self):
        self.assertEqual(_params(None)["min_p"], 0.0)

    def test_a_mock_or_a_string_counts_as_unset(self):
        self.assertEqual(_preferred_sampling_defaults(Mock()), {})
        self.assertEqual(_preferred_sampling_defaults(_tm("{")), {})

    def test_the_operators_dict_is_not_shared(self):
        pref = {"min_p": 0.005}
        _preferred_sampling_defaults(_tm(pref))["stop_token_ids"] = [1]
        self.assertEqual(pref, {"min_p": 0.005})


if __name__ == "__main__":
    unittest.main()
