"""DFlash2 for Qwen3.8-Flash-Next (arch qwen4_exp): the ported CPU surface.

The DFlash2 drafter for the NF target (HF incoai/Qwen3.8-Flash-Next-DFlash2,
Apache-2.0) enters fLLiper through three seams, all pinned here on CPU:

1. checkpoint parse (headers only, no tensor loads): parse_dflash_draft_config
   reads the block/conv/selector/mask fields, resolve_target_layer_ids maps the
   trained capture ids for the 48-layer runtime target, and the checkpoint's
   fc.weight row count equals len(ids) * hidden_size -- the exact feature
   count the capture must produce (12800);
2. dflash_completed_layer_capture: the completed layer's hyper-connection
   stream projected by the mean over the hc axis (the same mixing the model
   head applies), the shape refusal, and the 0-token idle forward;
3. Qwen4ExpForConditionalGeneration.set_dflash_layers_to_capture: zero-based
   ids (NO qwen3_vl +1 offset), distinct-range validation, the named PP>1
   refusal, and clearing the per-layer in-layer capture flags.

The checkpoint itself lives on this rig's model cache; without it the
checkpoint test skips (the logic tests stay hermetic).
"""

import json
import os
import struct
from types import SimpleNamespace

import pytest
import torch

from flliper.srt.models.qwen4_exp import (
    Qwen4ExpForConditionalGeneration,
    dflash_completed_layer_capture,
)
from flliper.srt.speculative.dflash_utils import (
    get_dflash_attention_sliding_window_size,
    parse_dflash_draft_config,
)
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

DRAFTER_DIR = (
    "/models/Qwen3.8-Flash-Next-DFlash2-incoai"
)

# The trained capture ids of this drafter (config.dflash_config.target_layer_ids).
TRAINED_IDS = [5, 15, 25, 35, 45]
NF_TARGET_LAYERS = 48  # Qwen3.8-Flash-Next text config num_hidden_layers
NF_HC_COUNT = 4  # hyper-connection streams
NF_HIDDEN = 2560


def _safetensors_header(path: str) -> dict:
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        return json.loads(f.read(n))


@pytest.mark.skipif(
    not os.path.exists(os.path.join(DRAFTER_DIR, "config.json")),
    reason=f"drafter not downloaded at {DRAFTER_DIR}",
)
def test_nf_dflash2_drafter_config_parses_and_maps():
    with open(os.path.join(DRAFTER_DIR, "config.json")) as f:
        cfg = json.load(f)

    assert cfg["architectures"] == ["DFlash2DraftModel"]
    d = parse_dflash_draft_config(draft_hf_config=cfg)
    assert d.block_size == 8  # checkpoint block; --speculative-num-draft-tokens may lower it
    assert d.conv_kernel_size == 2
    assert d.conv_group_size == 16
    assert d.selector_rank == 256
    assert d.selector_top_k == 16
    assert d.num_target_layers == NF_TARGET_LAYERS
    assert d.mask_token_id == 248077

    # qwen4_exp capture-index mapping: the trained ids pass for the 48-layer
    # runtime target, in order, and the sliding-window draft attention keeps
    # its declared window (2048 -> window_left 2047).
    ids = d.resolve_target_layer_ids(
        target_num_layers=NF_TARGET_LAYERS, draft_num_layers=5
    )
    assert ids == TRAINED_IDS
    assert get_dflash_attention_sliding_window_size(cfg) == 2047

    # A 45-layer target cannot host id 45 -> refused, not silently truncated.
    with pytest.raises(ValueError, match="out-of-range"):
        d.resolve_target_layer_ids(target_num_layers=45, draft_num_layers=5)

    # Headers only: fc.weight is [hidden, len(ids)*hidden] -- the capture
    # feature count the loader builds against.
    header = _safetensors_header(os.path.join(DRAFTER_DIR, "model.safetensors"))
    fc = header["fc.weight"]
    assert fc["shape"] == [NF_HIDDEN, len(TRAINED_IDS) * NF_HIDDEN]  # [2560, 12800]
    assert fc["dtype"] == "BF16"
    assert header["hidden_norm.weight"]["shape"] == [NF_HIDDEN]


def test_nf_dflash2_completed_layer_capture_is_hc_mean():
    hc, hidden = NF_HC_COUNT, 8
    stream = torch.arange(3 * hc * hidden, dtype=torch.float32).view(
        3, hc * hidden
    )
    got = dflash_completed_layer_capture(stream, hc, hidden)
    want = stream.unflatten(-1, (hc, hidden)).mean(dim=-2)
    assert got.shape == (3, hidden)
    torch.testing.assert_close(got, want)
    # Pointwise check on row 0, feature 0: mean of the hc entries at that column.
    col0 = torch.tensor(
        [stream[0, j * hidden + 0] for j in range(hc)], dtype=torch.float32
    )
    assert torch.allclose(got[0, 0], col0.mean())


def test_nf_dflash2_completed_layer_capture_refuses_wrong_width():
    with pytest.raises(RuntimeError, match="hyper-connection"):
        dflash_completed_layer_capture(
            torch.zeros(2, 3 * 8 + 1), NF_HC_COUNT, 8
        )


def test_nf_dflash2_completed_layer_capture_idle_zero_rows():
    # TP padding ranks run 0-token forwards; the capture must pass through.
    got = dflash_completed_layer_capture(
        torch.zeros(0, NF_HC_COUNT * 8), NF_HC_COUNT, 8
    )
    assert got.shape == (0, 8)


def _stub(pp_world_size=1):
    layers = [SimpleNamespace(name=f"layer_{i}") for i in range(NF_TARGET_LAYERS)]
    for layer in layers:
        layer._is_layer_to_capture = True  # stale marker must be cleared
    model = SimpleNamespace(
        config=SimpleNamespace(num_hidden_layers=NF_TARGET_LAYERS),
        hidden_size=NF_HIDDEN,
        layers=layers,
    )
    stub = SimpleNamespace(
        pp_group=SimpleNamespace(
            world_size=pp_world_size, is_last_rank=pp_world_size == 1
        ),
        model=model,
        capture_aux_hidden_states=False,
    )
    return stub


def test_nf_dflash2_set_capture_arms_zero_based_ids():
    stub = _stub()
    Qwen4ExpForConditionalGeneration.set_dflash_layers_to_capture(stub, TRAINED_IDS)
    assert stub.capture_aux_hidden_states is True
    # NO +1 offset (the inherited qwen3_vl path offsets ids by 1; DFlash2 was
    # trained on zero-based, completed layer outputs).
    assert stub.model._dflash_completed_layer_ids == tuple(TRAINED_IDS)
    assert all(
        layer._is_layer_to_capture is False for layer in stub.model.layers
    )


def test_nf_dflash2_set_capture_refuses_pp_and_bad_ids():
    with pytest.raises(ValueError, match="PP1"):
        Qwen4ExpForConditionalGeneration.set_dflash_layers_to_capture(
            _stub(pp_world_size=2), TRAINED_IDS
        )
    with pytest.raises(ValueError, match="non-empty"):
        Qwen4ExpForConditionalGeneration.set_dflash_layers_to_capture(_stub(), [])
    with pytest.raises(ValueError, match="distinct"):
        Qwen4ExpForConditionalGeneration.set_dflash_layers_to_capture(
            _stub(), [5, 5, 15]
        )
    with pytest.raises(ValueError, match="outside"):
        Qwen4ExpForConditionalGeneration.set_dflash_layers_to_capture(
            _stub(), [5, 48]
        )
    with pytest.raises(ValueError, match="explicit layer_ids"):
        Qwen4ExpForConditionalGeneration.set_dflash_layers_to_capture(_stub(), None)


def test_nf_dflash2_selectable_while_nextn_stays_routed():
    # DFLASH stays its own algorithm; NEXTN (the NF default, MTP draft bundled
    # in the target checkpoint) keeps resolving to the EAGLE-family worker.
    from flliper.srt.arg_groups.speculative_hook import (
        _resolve_speculative_algorithm_alias,
    )
    from flliper.srt.speculative.spec_info import SpeculativeAlgorithm

    assert (
        _resolve_speculative_algorithm_alias("DFLASH", None) == "DFLASH"
    )
    assert _resolve_speculative_algorithm_alias("NEXTN", None) == "EAGLE"
    assert SpeculativeAlgorithm.from_string("DFLASH").is_dflash_family()
    assert SpeculativeAlgorithm.from_string("EAGLE").is_eagle()
