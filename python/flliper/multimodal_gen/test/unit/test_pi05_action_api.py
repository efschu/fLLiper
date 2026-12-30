# SPDX-License-Identifier: Apache-2.0


import numpy as np

from flliper.multimodal_gen.runtime.entrypoints.vla.protocol import (
    action_raw_response,
    pack_msgpack,
    unpack_msgpack,
)


def test_action_raw_response_preserves_policy_payload_shape():
    actions = np.arange(6, dtype=np.float32).reshape(2, 3)
    output = {
        "actions": actions,
        "timings": {"preprocess_ms": 1.5},
    }

    response = action_raw_response(output)

    assert response["actions"] == actions.tolist()
    assert response["timings"] == output["timings"]


def test_action_raw_response_can_preserve_numpy_for_msgpack():
    actions = np.arange(6, dtype=np.float32).reshape(2, 3)

    response = action_raw_response({"actions": actions}, preserve_numpy=True)

    assert response["actions"] is actions


def test_msgpack_roundtrip_preserves_string_keys_and_numpy_payloads():
    payload = {
        "task": "pick",
        "array": np.arange(6, dtype=np.float32).reshape(2, 3),
        "scalar": np.float32(1.25),
    }

    decoded = unpack_msgpack(pack_msgpack(payload))

    assert decoded["task"] == "pick"
    np.testing.assert_array_equal(decoded["array"], payload["array"])
    assert decoded["scalar"] == payload["scalar"]
