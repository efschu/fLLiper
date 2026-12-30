# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1224 FORMHP-PREPARE-NOSYNC: preparing the next piece of a prompt and the head of its pass wait for no stream.

The schedule stream stands behind the running forward (``Scheduler._apply_war_barrier``), so one blocking read or copy while a piece is prepared holds the scheduler until the pass before has ended.
  * the indices of the tracked states, computed from the scheduler's lists, are the ones the reads from the card gave -- for both kinds of recurrent backend, any mix of rows, a padded batch, no tracked row;
  * with the lists nothing is read; without them, or switched off, the reads of before;
  * a request's track slots are read once, and again when their tensor was written to or replaced;
  * the hybrid mapping of a Form B host is written the way P-NOSYNC built for group P."""
from __future__ import annotations

import os
import random
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.layers.attention import hybrid_linear_attn_backend as B  # noqa: E402
from flliper.srt.managers import schedule_batch as SB  # noqa: E402
from flliper.srt.model_executor import forward_batch_info as FI  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

ENV = "FLLIPER_FORMHP_PREPARE_NOSYNC"
CHUNK = 64


@pytest.fixture(autouse=True)
def _args(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP", "1")           # a Form B process: everywhere else the stock paths
    args = types.SimpleNamespace(mamba_cache_chunk_size=CHUNK)
    monkeypatch.setattr(B, "get_server_args", lambda: args)
    monkeypatch.setattr(FI, "get_server_args", lambda: args)


def _backend(cls):
    b = cls.__new__(cls)
    b.device, b.conv_states_shape = "cpu", (1, 1, 3)
    return b


def _batch(rng, bs, pad=0, lists=True, mask=None):
    """A prompt pass as ``prepare_for_extend`` builds it: tensors and, beside them, the lists they were built from; ``pad`` rows behind them exist in the tensors only."""
    prefix = [rng.randrange(0, 40) * CHUNK for _ in range(bs)]
    extend = [rng.choice([CHUNK * rng.randrange(1, 9), rng.randrange(CHUNK, 700)]) for _ in range(bs)]
    mk = [rng.random() < 0.6 for _ in range(bs)] if mask is None else mask
    # the last boundary the piece reaches: exactly its end, or one token behind it / behind an earlier boundary (``_force_track_h``)
    sq = [p + e if rng.random() < 0.5 else p + e // CHUNK * CHUNK + rng.randrange(0, 2) for p, e in zip(prefix, extend)]
    sq = [min(s, p + e) if k else -1 for s, p, e, k in zip(sq, prefix, extend, mk)]
    z = [0] * pad
    starts = [sum(extend[:i]) for i in range(bs + pad)]
    fb = types.SimpleNamespace(
        extend_start_loc=torch.tensor(starts, dtype=torch.int32), extend_seq_lens=torch.tensor(extend + z, dtype=torch.int32), extend_prefix_lens=torch.tensor(prefix + z, dtype=torch.int32),
        mamba_track_mask=torch.tensor(mk + [False] * pad), mamba_track_seqlens=torch.tensor(sq + z, dtype=torch.int64), mamba_track_indices=torch.tensor([rng.randrange(1, 900) for _ in range(bs)] + z),
        extend_seq_lens_cpu=extend if lists else None, extend_prefix_lens_cpu=prefix if lists else None, mamba_track_mask_cpu=mk if lists else None, mamba_track_seqlens_cpu=sq if lists else None)
    fb.mamba_track_aligned_lens = types.MethodType(FI.ForwardBatch.mamba_track_aligned_lens, fb)
    n = bs + pad
    loc = torch.empty(n + 1, dtype=torch.int32)
    loc[:n], loc[n] = fb.extend_start_loc, fb.extend_start_loc[-1] + fb.extend_seq_lens[-1]
    slots = torch.tensor([rng.randrange(1, 900) for _ in range(n)], dtype=torch.int32)
    return fb, loc, slots


def _tracked(b, fb, loc, slots):
    """The indices, and the places of the states inside the pass as the GDN prompt kernels are told them (gdn_backend.init_forward_metadata sets None in front)."""
    b._track_h_cuts = None
    got = (b._init_track_conv_indices(loc, fb), *b._init_track_ssm_indices(slots, fb))
    return got, b._track_h_cuts


@pytest.mark.parametrize("cls", [B.MambaAttnBackendBase, B.Mamba2AttnBackend])
def test_the_lists_give_the_indices_the_card_was_asked_for(monkeypatch, cls):
    b, rng, seen = _backend(cls), random.Random(1224), set()
    for trial in range(400):
        fb, loc, slots = _batch(rng, rng.randrange(1, 5), pad=rng.randrange(0, 3))
        rows = B._track_rows_host(b, fb)
        assert [r[0] for r in rows] == fb.mamba_track_mask.nonzero().reshape(-1).tolist() and B._any_tracked(b, fb) is bool(rows)
        if not rows:
            continue
        got, cuts = _tracked(b, fb, loc, slots)
        monkeypatch.setenv(ENV, "0")
        assert B._track_rows_host(b, fb) is None
        want, places = _tracked(b, fb, loc, slots)
        monkeypatch.delenv(ENV)
        for g, w in zip(got, want):
            assert g.dtype == w.dtype and torch.equal(g, w), (trial, g, w)
        assert cuts == places and len(cuts) == int(want[1].numel()), (trial, cuts, places)
        seen.add((len(want[1]) > 0, len(want[3]) > 0))
    assert seen == {(True, False), (False, True), (True, True)}               # states out of ``h``, final states, both in one batch


def _metadata(monkeypatch, fb, slots):
    b = _backend(B.MambaAttnBackendBase)
    b.topk, b.req_to_token_pool = 1, types.SimpleNamespace(get_mamba_indices=lambda i: slots, translate_mamba_indices=lambda i: i)
    fb.batch_size, fb.req_pool_indices, fb._original_batch_size = len(slots), torch.arange(len(slots)), None
    fb.forward_mode = types.SimpleNamespace(is_decode_or_idle=lambda: False, is_extend=lambda **k: True, is_draft_extend_v2=lambda: False, is_target_verify=lambda: False)
    monkeypatch.setattr(B, "ForwardMetadata", lambda **kw: types.SimpleNamespace(**kw))
    return vars(b._forward_metadata(fb))


@pytest.mark.parametrize("mask", [[True, False, True], [False, False, False]])
def test_a_pass_asks_the_card_nothing_when_the_scheduler_knows(monkeypatch, mask):
    asked = []
    for name in ("any", "cpu", "item", "tolist"):
        real = getattr(torch.Tensor, name)
        monkeypatch.setattr(torch.Tensor, name, lambda self, *a, _r=real, _n=name, **k: asked.append(_n) or _r(self, *a, **k))
    got = {}
    for lists, switch in ((True, "1"), (False, "1"), (True, "0")):
        monkeypatch.setenv(ENV, switch)
        fb, _loc, slots = _batch(random.Random(7), 3, lists=lists, mask=mask)
        del asked[:]
        got[lists, switch] = _metadata(monkeypatch, fb, slots)
        assert bool(asked) is not (lists and switch == "1"), (lists, switch, asked)
    first = got.pop((True, "1"))
    assert first["has_mamba_track_mask"] is any(mask) and (first["track_conv_indices"] is not None) is any(mask)
    for other in got.values():
        assert first.keys() == other.keys()
        for k, v in first.items():
            assert torch.equal(v, other[k]) if isinstance(v, torch.Tensor) else v == other[k], k


def test_the_nanos_backend_keeps_its_own_plan_and_the_qwens_its_rows(monkeypatch):
    """GDP takes its snapshots between two parts of the sequence and prepares none of the base class's indices; GDN adds the tracked rows and their slots."""
    from flliper.srt.layers.attention.linear import gdn_backend as GDN
    from flliper.srt.layers.attention.linear import gdp_backend as GDP

    monkeypatch.setattr(GDP, "get_server_args", B.get_server_args)
    gdp = next(c for c in vars(GDP).values() if isinstance(c, type) and issubclass(c, B.MambaAttnBackendBase) and "_track_plan" in vars(c))
    rng = random.Random(3)
    for _ in range(60):
        fb, loc, slots = _batch(rng, rng.randrange(1, 5), pad=rng.randrange(0, 3), mask=None)
        p = _backend(gdp)
        assert p._init_track_conv_indices(loc, fb) is None and p._init_track_ssm_indices(slots, fb) == (None,) * 4
        md = types.SimpleNamespace(mamba_track_indices=fb.mamba_track_indices)
        got, want = p._track_plan(fb, md, B._track_rows_host(p, fb)), p._track_plan(fb, md)
        assert got.keys() == want.keys() and all(got[r][0] == want[r][0] and torch.equal(got[r][1], want[r][1]) for r in want)
        with pytest.raises(RuntimeError, match="track slots"):
            p._track_plan(fb, types.SimpleNamespace(mamba_track_indices=None), B._track_rows_host(p, fb))
        n = _backend(GDN.GDNAttnBackend)
        plan = []
        for switch in ("1", "0"):
            monkeypatch.setenv(ENV, switch)
            monkeypatch.setattr(B.MambaAttnBackendBase, "init_forward_metadata", lambda self, f: setattr(self, "forward_metadata", types.SimpleNamespace(has_mamba_track_mask=B._any_tracked(self, f))))
            n.init_forward_metadata(fb)
            plan.append(n.forward_metadata)
        monkeypatch.delenv(ENV)
        assert plan[0].has_mamba_track_mask == plan[1].has_mamba_track_mask
        if plan[0].has_mamba_track_mask:
            assert torch.equal(plan[0].mamba_track_mask_indices, plan[1].mamba_track_mask_indices) and torch.equal(plan[0].conv_states_mask_indices, plan[1].conv_states_mask_indices)


def test_a_requests_track_slots_are_read_once_and_again_when_they_changed(monkeypatch):
    reads = []
    real = torch.Tensor.tolist
    monkeypatch.setattr(torch.Tensor, "tolist", lambda self: reads.append(1) or real(self))
    req = types.SimpleNamespace(mamba_ping_pong_track_buffer=torch.tensor([31, 47]), mamba_next_track_idx=0)
    assert [SB._track_slot(req), SB._track_slot(req)] == [31, 31] and len(reads) == 1
    req.mamba_next_track_idx = 1
    assert SB._track_slot(req) == 47 and len(reads) == 1
    req.mamba_ping_pong_track_buffer[1:].fill_(48)                            # through a view: the tensor's own version counts it
    assert SB._track_slot(req) == 48 and len(reads) == 2
    req.mamba_ping_pong_track_buffer = torch.tensor([5, 6])
    assert SB._track_slot(req) == 6 and len(reads) == 3
    monkeypatch.setenv(ENV, "0")
    req.mamba_ping_pong_track_buffer.data = torch.tensor([8, 9])              # (a change no version counts: only the read of every piece sees it)
    assert SB._track_slot(req) == 9 and len(reads) == 3


def test_a_form_b_host_writes_the_mapping_without_a_wait(monkeypatch):
    import inspect

    from flliper.srt.managers import pdflip_p_overlap as P
    from flliper.srt.mem_cache import memory_pool as MP

    for k in ("FLLIPER_PDFLIP_P_NOSYNC", "FLLIPER_PDFLIP_D_CACHE_NOSYNC"):
        monkeypatch.delenv(k, raising=False)
    assert P.prepare_nosync_on() and not P.cache_path_nosync_on()
    assert "elif prepare_nosync_on():" in inspect.getsource(MP.HybridReqToTokenPool.alloc)
    moved = []
    monkeypatch.setattr(MP, "_pinned_device_rows", lambda rows, device: moved.append((rows, device)) or "rows")
    pool = types.SimpleNamespace(req_index_to_mamba_index_mapping=types.SimpleNamespace(is_cuda=True, device="cuda:0"))
    assert MP.HybridReqToTokenPool._nosync_mapping_rows(pool, [3, 4]) == "rows" and moved == [([3, 4], "cuda:0")]
    monkeypatch.setenv(ENV, "0")
    assert not P.prepare_nosync_on()
    monkeypatch.delenv(ENV)
    assert P.prepare_nosync_on()
    monkeypatch.delenv("FLLIPER_FORMHP")
    assert not P.prepare_nosync_on(), "a process that is no Form B rank keeps the stock paths"
