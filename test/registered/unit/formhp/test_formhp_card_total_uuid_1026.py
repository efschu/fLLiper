"""Boot 1 26.10.: every rank solved its card budget from NVML index 0 (the 5090) because each rank sees its
own card as cuda:0 -- slots (134, 233, 226) > 512. _card_total_mib must resolve the rank's own card by UUID."""

import sys
import types
from types import SimpleNamespace

import pytest

from flliper.srt import formhp_construct as fc


def _fake_nvml(totals_by_uuid, index0_total):
    m = types.ModuleType("pynvml")
    m.nvmlInit = lambda: None
    m.nvmlDeviceGetHandleByUUID = lambda u: ("uuid", u)
    m.nvmlDeviceGetHandleByIndex = lambda i: ("index", i)

    def mem(h):
        kind, key = h
        total = totals_by_uuid[key] if kind == "uuid" else index0_total
        return SimpleNamespace(total=total << 20)

    m.nvmlDeviceGetMemoryInfo = mem
    return m


@pytest.mark.parametrize("uuid,total", [("GPU-aaaa", 32607), ("bbbb", 20480)])
def test_card_total_follows_the_rank_uuid_not_nvml_index(monkeypatch, uuid, total):
    nvml = _fake_nvml({"GPU-aaaa": 32607, "GPU-bbbb": 20480}, index0_total=32607)
    monkeypatch.setitem(sys.modules, "pynvml", nvml)
    props = SimpleNamespace(uuid=uuid, total_memory=1 << 30)
    monkeypatch.setattr(fc.torch.cuda, "get_device_properties", lambda i: props)
    assert fc._card_total_mib(SimpleNamespace(gpu_id=0)) == total


def test_card_total_falls_back_to_torch_without_nvml(monkeypatch):
    broken = types.ModuleType("pynvml")

    def boom():
        raise RuntimeError("no nvml")

    broken.nvmlInit = boom
    monkeypatch.setitem(sys.modules, "pynvml", broken)
    props = SimpleNamespace(uuid="GPU-x", total_memory=20480 << 20)
    monkeypatch.setattr(fc.torch.cuda, "get_device_properties", lambda i: props)
    assert fc._card_total_mib(SimpleNamespace(gpu_id=0)) == 20480
