# SPDX-License-Identifier: Apache-2.0
"""qwen-mtp-1224 (FORMHP-MTP-PREFILL): behind a prompt pass the MTP drafter gives its ring the K/V of the rows a draft may read and runs
whole for each request's last row only.

The REAL drafter of the Qwen through its own constructors (Qwen4ExpForCausalLMMTP -> Qwen4ExpModel -> the attention layer, the
hyper-connections, the experts), small, on the CPU; the ring with its fp32 reference attention.
"""

from __future__ import annotations

import os
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

import pytest
import torch

from flliper.srt.model_executor.forward_batch_info import CaptureHiddenMode, ForwardMode
from flliper.srt.speculative import formhp_mtp_prefill as mp
from flliper.srt.speculative import formhp_mtp_ring as mr

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=60, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

H, HC, HEADS, KVH, HD, VOCAB, EXPERTS = 128, 4, 4, 2, 64, 96, 8


def _config():
    from flliper.srt.configs.qwen4_exp import Qwen4ExpTextConfig

    return Qwen4ExpTextConfig(
        hc_count=HC, hc_lowrank=16, hidden_size=H, num_attention_heads=HEADS, num_key_value_heads=KVH, head_dim=HD, vocab_size=VOCAB,
        num_hidden_layers=4, layer_types=["linear_attention"] * 3 + ["full_attention"], full_attention_interval=4, num_experts=EXPERTS,
        num_experts_per_tok=2, moe_intermediate_size=32, shared_expert_intermediate_size=32, intermediate_size=64, rms_norm_eps=1e-6,
        max_position_embeddings=4096, ple_layer_ids=[1],
        rope_parameters={"rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25},
    )


def _server_args():
    """ServerArgs with its declared defaults, no __post_init__ (no checkpoint here)."""
    import dataclasses

    from flliper.srt.server_args import ServerArgs

    sa = object.__new__(ServerArgs)
    for f in dataclasses.fields(ServerArgs):
        v = f.default if f.default is not dataclasses.MISSING else f.default_factory() if f.default_factory is not dataclasses.MISSING else None
        object.__setattr__(sa, f.name, v)
    for k, v in dict(model_path="dummy", tp_size=1, device="cpu", chunked_prefill_size=16384, speculative_algorithm="EAGLE",
                     speculative_num_draft_tokens=4, speculative_num_steps=3, speculative_eagle_topk=1).items():
        object.__setattr__(sa, k, v)
    return sa


@pytest.fixture(scope="module")
def world():
    """One process, one rank, the parallel groups and the server arguments a model constructor asks for."""
    import socket

    from flliper.srt.distributed import parallel_state as ps
    from flliper.srt.layers.dp_attention import initialize_dp_attention
    from flliper.srt.runtime_context import get_context

    if not torch.distributed.is_initialized():
        with socket.socket() as sk:
            sk.bind(("127.0.0.1", 0))
            port = sk.getsockname()[1]
        ps.init_distributed_environment(world_size=1, rank=0, local_rank=0, distributed_init_method=f"tcp://127.0.0.1:{port}", backend="gloo")
    if not ps.model_parallel_is_initialized():
        ps.initialize_model_parallel(tensor_model_parallel_size=1, expert_model_parallel_size=1, pipeline_model_parallel_size=1, backend="gloo")
    sa = _server_args()
    get_context().set_server_args(sa)
    initialize_dp_attention(server_args=sa, model_config=SimpleNamespace(hidden_size=H, dtype=torch.float32, hf_config=_config()))
    return sa


@pytest.fixture(scope="module")
def drafter(world):
    """The Qwen's drafter, built by its own constructors; the hyper-connections ask the card for their device while they are built."""
    from unittest import mock

    from flliper.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding  # noqa: F401 -- the target's head is shared in below
    from flliper.srt.models import qwen4_exp_mtp as M

    torch.manual_seed(1224)
    with mock.patch.object(torch.cuda, "current_device", lambda: "cpu"):
        m = M.Qwen4ExpForCausalLMMTP(_config(), None, "")
    m = m.to(torch.bfloat16)
    for n, q in m.named_parameters():
        q.data.normal_(0, 0.02 if "norm" in n else 0.5 / q.shape[-1] ** 0.5) if q.is_floating_point() else None
    for mod in m.modules():
        if hasattr(mod, "gemma_weight"):
            mod.gemma_weight = mod.weight.data + 1.0
    return m


def _batch(lens, prefixes, seats, ids):
    """A prompt pass as the worker hands it to the drafter: a real ForwardBatch."""
    from flliper.srt.model_executor.forward_batch_info import ForwardBatch

    n = sum(lens)
    pos = torch.cat([torch.arange(p, p + k) for p, k in zip(prefixes, lens)])
    fb = ForwardBatch(forward_mode=ForwardMode.EXTEND, batch_size=len(lens), input_ids=ids, req_pool_indices=torch.tensor(seats),
                      seq_lens=torch.tensor([p + k for p, k in zip(prefixes, lens)]), out_cache_loc=torch.arange(n), seq_lens_sum=n)
    fb.positions = pos
    fb.extend_seq_lens, fb.extend_seq_lens_cpu = torch.tensor(lens), list(lens)
    fb.extend_prefix_lens, fb.extend_prefix_lens_cpu = torch.tensor(prefixes), list(prefixes)
    fb.extend_start_loc = torch.cumsum(torch.tensor([0] + list(lens[:-1])), 0)
    fb.extend_num_tokens = n
    fb.capture_hidden_mode = CaptureHiddenMode.LAST
    fb.return_logprob = False
    return fb


WINDOW = 24


@pytest.fixture
def small(monkeypatch):
    """Passes of tens of rows: the thresholds follow; the ring attends with its fp32 reference (the kernel has its own tests)."""
    monkeypatch.setattr(mr, "window_attention", mr.window_attention_reference)
    monkeypatch.setattr(mp, "MIN_ROWS", 8)
    monkeypatch.setattr(mp, "STEP_ROWS", 16)
    monkeypatch.setenv(mp.SWITCH, "1")
    yield
    mr.install(None)


def _pass(drafter, monkeypatch, *, switch, lens, prefixes, seats, totals, seed=3, images=False):
    """One prompt pass through the drafter: (logits, hidden, ring, rows that met the experts)."""
    from flliper.srt.models.qwen2_moe import Qwen2MoeSparseMoeBlock

    n = sum(lens)
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, VOCAB, (n,), generator=g)
    hidden = torch.randn(n, HC * H, generator=g).to(torch.bfloat16)
    ring = mr.MtpDraftRing(mr.geometry(3, WINDOW, 4, kv_heads=KVH, head_dim=HD))
    ring.k.fill_(7), ring.v.fill_(7)                                       # a previous occupant's cells
    mr.install(ring)
    monkeypatch.setenv(mp.SWITCH, "1" if switch else "0")
    fb = _batch(lens, prefixes, seats, ids)
    fb.spec_info = SimpleNamespace(hidden_states=hidden)
    if images:
        monkeypatch.setattr(type(fb), "contains_mm_inputs", lambda self: True, raising=False)
    mr.note_prefill(ring, seats, [f"r{x}" for x in seats], prefixes)
    mp.note_first(fb, prefixes, totals, WINDOW)
    met = []
    whole = Qwen2MoeSparseMoeBlock.forward
    monkeypatch.setattr(Qwen2MoeSparseMoeBlock, "forward", lambda self, x, *a, **k: (met.append(int(x.shape[0])), whole(self, x, *a, **k))[1])
    try:
        with torch.no_grad():
            out = drafter.forward(ids, fb.positions, fb)
    finally:
        monkeypatch.setattr(Qwen2MoeSparseMoeBlock, "forward", whole)
    return out.next_token_logits.float(), out.hidden_states.float(), ring, met


def _cells(ring, seat, positions):
    at = ring.slots(torch.full((len(positions),), seat), torch.tensor(positions))
    return mr.dequantize_rows(ring.k[at], KVH, HD), mr.dequantize_rows(ring.v[at], KVH, HD)


CASE = dict(lens=[30, 20], prefixes=[0, 7], seats=[2, 0], totals=[30, 27])


def test_the_last_rows_and_the_window_are_the_whole_layers(drafter, small, monkeypatch):
    """Two requests in one pass, one of them behind a cached prefix. The first chain starts from the same token and hidden state, every
    cell a draft may read is the same, the experts meet two rows instead of fifty."""
    logits, hidden, ring, met = _pass(drafter, monkeypatch, switch=False, **CASE)
    assert met == [50]
    logits2, hidden2, ring2, met2 = _pass(drafter, monkeypatch, switch=True, **CASE)
    assert met2 == [2]
    assert logits2.shape == logits.shape == (2, VOCAB) and hidden2.shape == hidden.shape == (2, HC * H)
    # BF16 on the CPU: a row's sums may round differently in a batch of another size
    assert torch.allclose(logits2, logits, atol=2e-2 * float(logits.abs().max())) and torch.allclose(hidden2, hidden, atol=2e-2 * float(hidden.abs().max()))
    for seat, prefix, total in ((2, 0, 30), (0, 7, 27)):
        need = list(range(max(prefix, total - WINDOW), total))
        for a, b in zip(_cells(ring, seat, need), _cells(ring2, seat, need)):
            assert torch.allclose(a, b, atol=2e-2 * float(a.abs().max())), seat
    assert torch.equal(ring2.k[ring2.slots(torch.tensor([2] * 6), torch.arange(6))], torch.full((6, ring2.geo.row_bytes), 7, dtype=torch.uint8))   # 0 .. 5: before the window


def test_the_last_row_reads_the_cells_of_its_own_pass(drafter, small, monkeypatch):
    """Changing a row inside the window changes the last row's hidden state, changing one before it does not: the K/V steps run first."""
    base = _pass(drafter, monkeypatch, switch=True, **CASE)[1]
    real = torch.randn

    def changed(row):
        def f(*a, **k):
            t = real(*a, **k)
            if a[:2] == (50, HC * H):
                t = t.clone()
                t[row] *= -3.0
            return t
        return f

    monkeypatch.setattr(torch, "randn", changed(20))                                      # position 20 of request 0: inside 6 .. 29
    inside = _pass(drafter, monkeypatch, switch=True, **CASE)[1]
    monkeypatch.setattr(torch, "randn", changed(3))                                       # position 3: before its window
    before = _pass(drafter, monkeypatch, switch=True, **CASE)[1]
    monkeypatch.setattr(torch, "randn", real)
    assert not torch.equal(inside[0], base[0]) and torch.equal(inside[1], base[1])
    assert torch.equal(before, base)


def test_a_prompt_with_images_keeps_every_row(drafter, small, monkeypatch):
    """Its cells lie by the temporal position, not by the token's number: no row may be called 'before the window' by its number."""
    _l, _h, ring, met = _pass(drafter, monkeypatch, switch=True, images=True, **CASE)
    assert met == [2]
    assert not torch.equal(ring.k[ring.slots(torch.tensor([2]), torch.tensor([0]))], torch.full((1, ring.geo.row_bytes), 7, dtype=torch.uint8))


def _host_batch(**kw):
    d = dict(forward_mode=ForwardMode.EXTEND, return_logprob=False, capture_hidden_mode=CaptureHiddenMode.LAST, extend_seq_lens_cpu=[30, 20],
             req_pool_indices=torch.tensor([2, 0]))
    d.update(kw)
    return SimpleNamespace(**d)


def test_the_steps_cover_what_a_draft_may_read_and_nothing_twice(small):
    mr.install(mr.MtpDraftRing(mr.geometry(3, WINDOW, 4, kv_heads=KVH, head_dim=HD)))
    fb = _host_batch()
    mp.note_first(fb, [0, 7], [30, 27], WINDOW)
    assert getattr(fb, mp.FIRST) == [6, 0]
    p = mp.plan(fb, 50)
    assert p.last == (29, 49) and p.steps == ((6, 22), (22, 38), (38, 50))                 # one span across the two requests
    mp.note_first(fb, [0, 7], [90, 27], WINDOW)                                            # the first request's window starts behind this chunk
    assert mp.plan(fb, 50).steps == ((30, 46), (46, 50))
    mp.note_first(fb, [0, 0], [35, 35], WINDOW)
    assert mp.plan(fb, 50).steps == ((11, 27), (27, 30), (41, 50))                         # two spans: a gap before the second window
    # exact at the edge: the draft at total - 1 reads total - window .. total - 1
    assert getattr(fb, mp.FIRST) == [35 - WINDOW, 35 - WINDOW]


@pytest.mark.parametrize("why, change", [
    ("decode", dict(forward_mode=ForwardMode.DECODE)), ("draft extend", dict(forward_mode=ForwardMode.DRAFT_EXTEND_V2)),
    ("logprob", dict(return_logprob=True)), ("full capture", dict(capture_hidden_mode=CaptureHiddenMode.FULL)),
    ("no host lengths", dict(extend_seq_lens_cpu=None)), ("lengths do not add up", dict(extend_seq_lens_cpu=[30, 19])),
])
def test_every_other_forward_runs_whole(small, why, change):
    mr.install(mr.MtpDraftRing(mr.geometry(3, WINDOW, 4, kv_heads=KVH, head_dim=HD)))
    assert mp.plan(_host_batch(), 50) is not None
    assert mp.plan(_host_batch(**change), 50) is None, why


def test_no_ring_the_switch_and_a_small_pass_run_whole(small, monkeypatch):
    ring = mr.MtpDraftRing(mr.geometry(3, WINDOW, 4, kv_heads=KVH, head_dim=HD))
    assert mp.plan(_host_batch(), 50) is None                                              # no ring
    mr.install(ring)
    assert mp.plan(_host_batch(extend_seq_lens_cpu=[5, 4]), 9) is None                     # 7 rows besides the last ones < MIN_ROWS
    assert mp.plan(_host_batch(extend_seq_lens_cpu=[5, 5]), 10) is not None
    monkeypatch.setenv(mp.SWITCH, "0")
    assert mp.plan(_host_batch(), 50) is None


def test_the_switch_is_on_by_default_and_in_the_switch_file():
    from flliper.srt import formhp_pf2b_switches as sw
    from flliper.srt.environ import EnvBool, envs

    assert mp.SWITCH in sw.NAMES
    assert isinstance(envs.FLLIPER_FORMHP_MTP_PREFILL_KV, EnvBool) and envs.FLLIPER_FORMHP_MTP_PREFILL_KV.default is True


@pytest.mark.parametrize("kind", ["as shipped", "q8_0", "another method"])
def test_the_projections_kv_rows_alone_are_its_own_columns(drafter, kind):
    from flliper.srt import formhp_mtp_basalt as mb
    from flliper.srt.layers.quantization.formhp_mtp_quant_methods import FormhpMtpQ8_0LinearMethod, q8_0_matmul

    layer = drafter.model.layers[0]
    x = torch.randn(9, H).to(torch.bfloat16)
    first = 2 * layer.q_size
    real, calls = layer.qkv_proj, []
    try:
        if kind == "q8_0":
            w = mb.quantize_q8_0(real.weight.float())
            method = FormhpMtpQ8_0LinearMethod("mtp.layers.0.self_attn.qkv_proj", mb.MERGED_Q8["qkv_proj.weight"])
            proj = torch.nn.Module()
            proj.weight, proj.quant_method, proj.bias, proj._formhp_mtp_q8_k = torch.nn.Parameter(w, requires_grad=False), method, None, H
            want = q8_0_matmul(x, w, H)
            layer.qkv_proj = proj
        elif kind == "another method":
            class Whole(torch.nn.Module):
                def forward(self, y):
                    calls.append(int(y.shape[0]))
                    return real(y)

            want = real(x)[0]
            layer.qkv_proj = Whole()
        else:
            want = real(x)[0]
        got = layer._kv_projection(x)
    finally:
        layer.qkv_proj = real
    assert got.shape == (9, 2 * layer.kv_size) and torch.allclose(got.float(), want[:, first:].float(), atol=1e-2 * float(want.abs().max()))
    assert calls == ([9] if kind == "another method" else [])


def test_k_alone_is_the_layers_k(drafter):
    """The same norm and the same rope as the layer's own preparation gives k (and v untouched)."""
    layer = drafter.model.layers[0]
    x = torch.randn(11, H).to(torch.bfloat16)
    pos = torch.arange(100, 111)
    _q, k, v, _gate = layer._prepare_qkv_gate(pos, x, SimpleNamespace(forward_mode=ForwardMode.EXTEND))
    k2, v2 = layer._prepare_kv_alone(pos, x)
    assert torch.allclose(k2.float(), k.float(), atol=1e-2 * float(k.abs().max())) and torch.allclose(v2.float(), v.float(), atol=1e-2 * float(v.abs().max()))
    k3, _v3 = layer._prepare_kv_alone(pos + 50, x)
    assert not torch.allclose(k3.float(), k.float(), atol=1e-2 * float(k.abs().max()))      # it is turned by its position


def test_the_drafts_own_forward_is_no_pass_of_the_prompt(drafter, small, monkeypatch):
    """The chunk fit learns its price from ``last_pass``: the drafter's forward behind the pass must not report one."""
    from flliper.srt import formhp_layerpf as lpf
    from flliper.srt import formhp_pfpool as pool
    from flliper.srt.models import qwen4_exp as Q

    monkeypatch.setattr(Q, "formhp_active", lambda: True)
    scopes = []
    real = pool.pass_scope
    monkeypatch.setattr(pool, "pass_scope", lambda rows, ok: (scopes.append((rows, bool(ok))), real(rows, False))[1])
    lpf.note_pass(16384, 3, 6000)
    before = lpf.last_pass()
    for switch in (True, False):
        _pass(drafter, monkeypatch, switch=switch, **CASE)
    assert lpf.last_pass() == before
    assert scopes and not any(ok for _rows, ok in scopes)


COMPILE = r'''
import torch
from flliper.srt.layers import fused_qk_rmsnorm_rope_gate as F
from flliper.test import triton_compile_check as tcc

F._bad_pos_flag = lambda device: torch.zeros(1, dtype=torch.int32)
F._enable_pdl = lambda device: False
launches = []
for rows, table, pos, axes in ((2048, 2048, torch.zeros(2048, dtype=torch.int64), None), (77, 4096, torch.zeros((3, 77), dtype=torch.int64), torch.zeros(32, dtype=torch.int32))):
    k, w = torch.zeros(rows, 512, dtype=torch.bfloat16), torch.zeros(256, dtype=torch.bfloat16)
    with tcc.capture(F, "_fused_qk_rmsnorm_rope_gate_kernel") as r:
        F.fused_qk_gemma_rmsnorm_rope_gate(k, k, w, w, torch.zeros(table, 64), pos, 1e-6, 2, 2, 256, 64, has_gate=False, mrope_axis_map=axes)
    launches += r
res = tcc.compile_all(launches, cc=120)
bad = [(k, e) for k, e in res if e]
print("COMPILED", len(launches), len(res), bad[:3])
assert launches and res and not bad
print("KV-COMPILE OK")
'''


def test_the_kv_rows_kernel_compiles_for_the_5090():
    """The norm-and-rope kernel in the form the K/V rows call it (K as its query heads, no gate, text and mrope positions), at the model's sizes and dtypes, for sm_120."""
    import subprocess
    import sys

    pytest.importorskip("triton")
    env = {k: v for k, v in os.environ.items() if k != "TRITON_INTERPRET"}
    r = subprocess.run([sys.executable, "-c", COMPILE], env={**env, "CUDA_VISIBLE_DEVICES": ""}, capture_output=True, text=True, timeout=600)
    out = (r.stdout or "") + (r.stderr or "")
    if "No module named 'triton.backends.nvidia'" in out:
        pytest.skip("no NVIDIA Triton backend in this environment")
    assert r.returncode == 0 and "KV-COMPILE OK" in r.stdout, out[-3000:]
