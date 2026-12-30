# SPDX-License-Identifier: Apache-2.0
"""formhp-einecode LA12c (CPU only): the capability walls a V100 rank-world MEMBER meets in the server's own load path (boot LA12B5b dea42f440d).

Wall 1 (belegt, D-Log boot_..._dea42f440d_1114_061601.D.log Z.416-417): model_runner.py load_model, ``get_device_capability(gpu_id)[1] < 5`` -> ``RuntimeError("fLLiper only supports sm75 and above.")``
(sm70 = (7, 0): the minor number 0 < 5). Wall 2 (read at model_loader/loader.py ``_enforce_capability_floor``, not yet reached by a boot): the quantization config's NVIDIA floor (modelopt NVFP4 80) against 70.
Both are skipped ONLY for the card profile of the V100 (``formhp_card_profile.member_capability_exempt``: --formhp on, kernel_lib 1cat, switch not 0); every other card keeps both walls.
UNTESTED here (no card): what lies behind load_model on sm70 (the dense / attention / kernel-selection walls of a worker rank), the 1Cat build in the member's JIT env.
"""
from __future__ import annotations

import os
import pathlib
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt import formhp_card_profile as cp
from flliper.srt.model_loader import loader as ld
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

SRT = pathlib.Path(cp.__file__).parent


def _card(monkeypatch, cap, formhp=True, hip=None, cuda=True):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: cap)
    monkeypatch.setattr(torch.version, "hip", hip, raising=False)
    import flliper.srt.formhp_worker_forward as fw

    monkeypatch.setattr(fw, "formhp_active", lambda: formhp)


def test_the_v100_member_is_exempt_with_form_b_on(monkeypatch):
    _card(monkeypatch, (7, 0))
    got = cp.member_capability_exempt(1)
    assert got is cp.SM70 and got.kernel_lib == "1cat"
    assert cp.member_capability_exempt() is cp.SM70


@pytest.mark.parametrize("cap", [(8, 6), (12, 0), (8, 0), (9, 0), (7, 5), (6, 1)], ids=lambda c: f"sm{c[0]}{c[1]}")
def test_every_other_card_keeps_the_walls(monkeypatch, cap):
    _card(monkeypatch, cap)
    assert cp.member_capability_exempt(0) is None, "only the 1cat profile (the V100) is exempt; a Marlin card or an unknown capability is not"


def test_without_form_b_or_cuda_or_with_the_switch_off_nothing_is_exempt(monkeypatch):
    _card(monkeypatch, (7, 0), formhp=False)
    assert cp.member_capability_exempt() is None, "a V100 in a server that is not Form B meets the wall as before"
    _card(monkeypatch, (7, 0), cuda=False)
    assert cp.member_capability_exempt() is None
    _card(monkeypatch, (7, 0), hip="6.0")
    assert cp.member_capability_exempt() is None
    _card(monkeypatch, (7, 0))
    monkeypatch.setenv(cp.MEMBER_CAPABILITY_ENV, "0")
    assert cp.member_capability_exempt() is None


def test_a_failing_probe_leaves_the_wall_standing(monkeypatch):
    _card(monkeypatch, (7, 0))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (_ for _ in ()).throw(RuntimeError("no device")))
    assert cp.member_capability_exempt() is None


# ---------------------------------------------------------------------------------------------------------------- the walls themselves are unchanged
def test_the_quantization_floor_still_refuses_an_sm70_card_that_is_not_exempt(monkeypatch):
    from flliper.srt.layers.quantization.modelopt_quant import ModelOptFp4Config

    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    monkeypatch.setattr(ld, "get_device_capability", lambda *a, **k: (7, 0))
    qc = ModelOptFp4Config(is_checkpoint_nvfp4_serialized=True, group_size=16, exclude_modules=[])
    assert qc.get_min_capability() == 80
    with pytest.raises(ValueError, match="not supported for the current GPU"):
        ld._enforce_capability_floor(qc, types.SimpleNamespace(quantization="modelopt_fp4"))
    monkeypatch.setattr(ld, "get_device_capability", lambda *a, **k: (8, 6))
    ld._enforce_capability_floor(qc, types.SimpleNamespace(quantization="modelopt_fp4"))   # sm86 passes as before


# ---------------------------------------------------------------------------------------------------------------- where the exemption stands (source pins)
def test_the_sm75_wall_raises_unless_the_member_exemption_answers():
    src = (SRT / "model_executor" / "model_runner.py").read_text()
    a = src.index('raise RuntimeError("fLLiper only supports sm75 and above.")')
    seg = src[a - 1500:a + 900]
    assert "get_device_capability(self.gpu_id)[1] < 5" in seg
    assert "_mem = member_capability_exempt(self.gpu_id)" in seg and "if _mem is None:" in seg
    assert seg.index("if _mem is None:") < seg.index('raise RuntimeError("fLLiper only supports sm75 and above.")') < seg.index("FORMHP-MEMBER-CAPABILITY rank")
    assert src.count('raise RuntimeError("fLLiper only supports sm75 and above.")') == 1, "one wall, not a second copy"


def test_the_capability_floor_call_is_guarded_by_the_exemption_and_names_the_skip():
    src = (SRT / "model_loader" / "loader.py").read_text()
    a = src.index("_mem = member_capability_exempt()")
    seg = src[a - 200:a + 900]
    assert "if _mem is None:\n                _enforce_capability_floor(quant_config, model_config)" in seg
    assert "FORMHP-MEMBER-CAPABILITY quantization" in seg
    assert src.count("                _enforce_capability_floor(quant_config, model_config)") == 1, "one call site, under the exemption check"
