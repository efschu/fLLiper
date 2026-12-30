"""formhp-vprepsync-1102 (NF 230t): DSTEP ``v_prep`` 57 ms median at bs6 (0.7-1.4 ms before); py-spy on TP0 (80 dumps, 49 main-thread stacks): 16 samples in
``compute_spec_mrope_positions (forward_batch_info.py:1096)`` under ``prepare_for_verify`` <- ``_verify_prep``, one more each in ``set_mamba_track_indices_from_reqs`` and
``generate_attn_arg_prefill``. Line 1096 was ``torch.tensor(_offs, dtype=int64, device=device)``: a copy from PAGEABLE host memory, on which the driver waits for the
stream -- the host sat until the previous round's verify / MoE window ended (the overlap scheduling lost) for every verify batch with a staged-YaRN request
(``request_offsets`` is None otherwise: the boots before had no such batch). Pinned staging + a non-blocking copy does not wait. Pinned: the helper's two paths, the
switch, that the mRoPE positions are the same values with and without the staged offsets."""
from __future__ import annotations

import importlib
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch

from flliper.srt.environ import envs
from flliper.srt.model_executor import forward_batch_info as fbi


def test_the_helper_gives_the_same_int64_values_on_cpu_and_both_cuda_paths_without_a_pageable_copy(monkeypatch):
    assert fbi._small_int64_to_device([0, 5, 262144], torch.device("cpu")).tolist() == [0, 5, 262144]
    calls = {"tensor": [], "to": []}
    real_tensor, real_to = torch.tensor, torch.Tensor.to

    def fake_tensor(values, **kw):
        calls["tensor"].append(dict(kw))
        kw = {k: v for k, v in kw.items() if k not in ("pin_memory", "device")}      # no card here: the values only
        return real_tensor(values, **kw)

    def fake_to(self, *a, **kw):
        calls["to"].append((a, dict(kw)))
        return self

    def run(fn):
        with monkeypatch.context() as m:                       # patched only around the call (pytest itself introspects torch.Tensor)
            m.setattr(torch, "tensor", fake_tensor)
            m.setattr(torch.Tensor, "to", fake_to)
            return fn()

    out = run(lambda: fbi._small_int64_to_device([0, 5], torch.device("cuda", 0)))
    assert out.tolist() == [0, 5]
    assert calls["tensor"][-1].get("pin_memory") is True and "device" not in calls["tensor"][-1]       # pinned staging ...
    assert calls["to"][-1][1].get("non_blocking") is True                                              # ... non-blocking: the host does not wait for the stream
    with envs.FLLIPER_FORMHP_MROPE_H2D_ASYNC.override(False):                                          # Notaus: the old pageable copy
        calls["tensor"].clear()
        run(lambda: fbi._small_int64_to_device([0, 5], torch.device("cuda", 0)))
        assert "pin_memory" not in calls["tensor"][-1] and str(calls["tensor"][-1].get("device")).startswith("cuda")


def _batch_and_fb(offsets):
    fb = object.__new__(fbi.ForwardBatch)
    fb.seq_lens = torch.zeros(3, dtype=torch.int64)
    positions = torch.tensor([[10, 11], [20, 21], [30, 31]])
    batch = types.SimpleNamespace(multimodal_inputs=[None, None, None], spec_info=types.SimpleNamespace(positions=positions), rope_stages=offsets)
    return fb, batch, positions


def test_the_staged_mrope_positions_are_the_same_values_with_and_without_the_async_copy(monkeypatch):
    ys = importlib.import_module("flliper.srt.layers.rotary_embedding.yarn_staged")        # (the one the batch imports from: another file of the same process may have left the package a copy)
    monkeypatch.setattr(ys, "request_offsets", lambda stages: [0, 7, 3] if stages else None)
    runner = types.SimpleNamespace(device=torch.device("cpu"))
    fb, batch, positions = _batch_and_fb([1, 2, 2])
    fb.compute_spec_mrope_positions(runner, batch)
    want = (positions + torch.tensor([[0], [7], [3]])).flatten().unsqueeze(0).repeat(3, 1)
    assert torch.equal(fb.mrope_positions, want) and fb._rope_staged_extra == 7
    with envs.FLLIPER_FORMHP_MROPE_H2D_ASYNC.override(False):
        fb2, batch2, _ = _batch_and_fb([1, 2, 2])
        fb2.compute_spec_mrope_positions(runner, batch2)
    assert torch.equal(fb2.mrope_positions, want)
    fb3, batch3, _ = _batch_and_fb(None)                                                       # no staged request: no offsets tensor at all (as before)
    fb3.compute_spec_mrope_positions(runner, batch3)
    assert torch.equal(fb3.mrope_positions, positions.flatten().unsqueeze(0).repeat(3, 1)) and fb3._rope_staged_extra == 0


def test_the_switch_defaults_on():
    assert bool(envs.FLLIPER_FORMHP_MROPE_H2D_ASYNC.get()) is True


def _extend_fb(monkeypatch):
    fb = object.__new__(fbi.ForwardBatch)
    fb.seq_lens_cpu = torch.tensor([7, 5])
    fb.forward_mode = fbi.ForwardMode.EXTEND
    batch = types.SimpleNamespace(multimodal_inputs=[None, None], extend_lens=[3, 2], prefix_lens=[4, 3], rope_stages=None)
    monkeypatch.setattr(fbi, "get_server_args", lambda: types.SimpleNamespace(rl_on_policy_target=None))
    return fb, batch


def test_the_extend_mrope_positions_are_pinned_on_cuda_only_and_the_values_never_change(monkeypatch):
    runner = types.SimpleNamespace(device=torch.device("cpu"))
    fb, batch = _extend_fb(monkeypatch)
    fb._compute_mrope_positions(runner, batch)
    want = torch.tensor([[4, 5, 6, 3, 4], [4, 5, 6, 3, 4], [4, 5, 6, 3, 4]])
    assert torch.equal(fb.mrope_positions, want) and fb.mrope_positions.dtype == torch.int64
    # a card: the staging tensor is pinned (pin_memory called), the copy is non-blocking, the Notaus restores the old call
    seen = {"pin": 0, "to": []}
    real_pin = torch.Tensor.pin_memory

    def fake_pin(self):
        seen["pin"] += 1
        return self

    def fake_to(self, *a, **kw):
        seen["to"].append(dict(kw))
        return self

    cuda_runner = types.SimpleNamespace(device=torch.device("cuda", 0))
    with monkeypatch.context() as m:
        m.setattr(torch.Tensor, "pin_memory", fake_pin)
        m.setattr(torch.Tensor, "to", fake_to)
        fb2, batch2 = _extend_fb(monkeypatch)
        fb2._compute_mrope_positions(cuda_runner, batch2)
        assert seen["pin"] == 1 and seen["to"][-1].get("non_blocking") is True
        seen["pin"] = 0
        with envs.FLLIPER_FORMHP_MROPE_EXTEND_H2D_ASYNC.override(False):
            fb3, batch3 = _extend_fb(monkeypatch)
            fb3._compute_mrope_positions(cuda_runner, batch3)
        assert seen["pin"] == 0                              # the old call: the cat result goes to the card as it is
    assert bool(envs.FLLIPER_FORMHP_MROPE_EXTEND_H2D_ASYNC.get()) is True


def test_the_positions_of_a_wide_piece_are_counted_as_a_tensor_not_as_three_lists_of_numbers(monkeypatch):
    """qwen-1224: 14 464 rows as three Python lists were 7 to 15 ms of the pause in front of every wide pass; the numbers, their type and a tensor of its own stay as they were."""
    runner = types.SimpleNamespace(device=torch.device("cpu"))
    lens, before = [14464, 1, 640], [202496, 5, 0]
    old = lambda a, n: torch.tensor([[pos for pos in range(a, a + n)]] * 3)  # noqa: E731 -- as it was written
    for stages, shift in ((None, [0, 0, 0]), ([1, 2, 1], [0, 262144, 0])):
        from flliper.srt.layers.rotary_embedding import yarn_staged as ys

        monkeypatch.setattr(ys, "request_offsets", lambda s, shift=shift: shift if s else None)
        for pick in ([0], [0, 1, 2]):
            fb, batch = _extend_fb(monkeypatch)
            fb.seq_lens_cpu = torch.tensor([before[i] + lens[i] for i in pick])
            batch.multimodal_inputs, batch.extend_lens, batch.prefix_lens = [None] * len(pick), [lens[i] for i in pick], [before[i] for i in pick]
            batch.rope_stages = stages
            monkeypatch.setattr(ys, "request_offsets", lambda s, o=[shift[i] for i in pick]: o if s else None)
            with monkeypatch.context() as m:
                m.setattr(torch, "tensor", lambda *a, **k: (_ for _ in ()).throw(AssertionError("a list of numbers")))
                fb._compute_mrope_positions(runner, batch)
            want = torch.cat([old(before[i], lens[i]) + (shift[i] if stages else 0) for i in pick], dim=1)
            got = fb.mrope_positions
            assert torch.equal(got, want) and got.dtype == want.dtype == torch.int64 and got.is_contiguous()
            got[0, 0] = -1                                                                            # its rows are its own, not one row seen three times
            assert int(got[1, 0]) == int(want[1, 0]) and int(got[2, 0]) == int(want[2, 0])
