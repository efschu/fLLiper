# SPDX-License-Identifier: Apache-2.0
"""What of DeepSeek-V4.1 is still to be page-locked when the experts in host RAM are (``formhp_registered.to_come``)."""
from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_hostkv as HK  # noqa: E402
from flliper.srt import formhp_pin_cache as PIN  # noqa: E402
from flliper.srt import formhp_plan as FP  # noqa: E402
from flliper.srt import formhp_registered as R  # noqa: E402
from flliper.srt import formhp_statecache as SC  # noqa: E402
from flliper.srt.layers.moe import formhp_peer_cold as PC  # noqa: E402
from flliper.srt.models import deepseek_v41_keep as K  # noqa: E402
from flliper.srt.models import deepseek_v41_server as S  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")
GIB, MIB, EXPERT = 1 << 30, 1 << 20, 11_100_000


@pytest.fixture(autouse=True)
def nobody_else(monkeypatch):
    R.forget()
    monkeypatch.setattr(HK, "_STAGE", None), monkeypatch.setitem(SC._STATE, "anchor", None), monkeypatch.setattr(PIN, "held_bytes", lambda: 97 * MIB), monkeypatch.setattr(FP, "expert_layer_bytes", lambda: EXPERT)
    monkeypatch.setattr(K, "_STORES", []), monkeypatch.setattr(S, "_ON_A_CARD", [False])
    for name in (PC.PAGED_ENV, "FLLIPER_FORMHP_LANDED", "FLLIPER_FORMHP_RAM_FAR", R.ENV_LIMIT):
        monkeypatch.delenv(name, raising=False)
    yield
    R.forget()


def test_what_of_it_still_grows(monkeypatch):
    """A prompt's copy buffers, the places for rows nobody registered, and its conversations' rows only where they are the driver's pages."""
    assert R.to_come() == {}, "another model's process has imported these files, too"
    monkeypatch.setattr(S, "_ON_A_CARD", [True]), monkeypatch.setenv(PC.PAGED_ENV, "6")
    store = types.SimpleNamespace(direct=False, sizes=[3 * GIB, GIB], nbytes=lambda: 100 * MIB)
    monkeypatch.setattr(K, "_STORES", [store])
    assert R.to_come() == {"a prompt's copy buffers": 913 * MIB, "places for rows nobody registered": 40 * EXPERT}
    store.direct = True
    assert R.to_come()["the conversations' rows in host RAM"] == 4 * GIB - 100 * MIB
    monkeypatch.setenv("FLLIPER_FORMHP_LANDED", "0"), monkeypatch.setattr(PIN, "held_bytes", lambda: 2 * GIB)
    assert R.to_come() == {"the conversations' rows in host RAM": 4 * GIB - 100 * MIB, "places for rows nobody registered": 8 * EXPERT}


@pytest.mark.parametrize("pinned,out", [(False, 0.0), (True, 8.1 + 119.4 + 0.89 + 0.41 - 125.7 * 0.97)])
def test_a_start_reckons_with_it(monkeypatch, caplog, pinned, out):
    """EXL3 with four seats: 37.6 GiB in front of 81.8 of experts. MUTANT (``deepseek_v41_keep.bytes_to_come`` or ``deepseek_v41_server.prompt_bytes_to_come`` is not there, as on a tree without them): "what is still to come is not
    reckoned", and nothing is left to anybody."""
    monkeypatch.setattr(S, "_ON_A_CARD", [True]), monkeypatch.setenv(PC.PAGED_ENV, "6")
    monkeypatch.setattr(K, "_STORES", [types.SimpleNamespace(direct=pinned, sizes=[int(8.1 * GIB)], nbytes=lambda: 0)])
    monkeypatch.setattr(R, "look", lambda: {"other cards' memory": int(37.6 * GIB)}), monkeypatch.setattr(R, "limit", lambda: int(125.7 * GIB))
    with caplog.at_level("INFO"):
        assert R.leave(0, int(81.8 * GIB)) / GIB == pytest.approx(out, abs=0.02)
    assert "still to come" in caplog.text and "not reckoned" not in caplog.text
