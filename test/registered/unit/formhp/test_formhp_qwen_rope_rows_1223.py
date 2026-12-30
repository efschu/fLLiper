# SPDX-License-Identifier: Apache-2.0
"""qwen-v100-1223 (FORMHP-ROPE-ROWS): a forward fetches its rows of the RoPE table once (layers/rotary_embedding/window_rows). CPU only: the Triton kernels run in Triton's interpreter, the QSA
indexer's CUDA kernel as its own PTX in flliper.test.ptx_emulator; the fetch compiles for the 5090 and the 3080 (triton.compile, no device).

  * the rows are the table's bytes, a position outside is counted and read as row 0; the boot's self-test passes, finds a wrong fetch and one that raises, and then every layer reads the table;
  * a scope serves the positions it was opened for, their first n, several ranges in turns -- nobody else, and nobody once it is closed: the SAME batch object run three times with new positions gets
    new rows (a capture does that); nothing is held in a capture that comes before the self-test, for a 2-D (image) positions tensor, with the switch at 0;
  * the real readers: Qwen3_5AttentionDecoderLayer.forward_prepare_cuda_fused on the model's staged table, the QSA indexer's query kernel (which stores the REAL positions), the draft's block forward;
  * ``look`` names where the managed tables lie, once per change, never waits, never raises.
"""
from __future__ import annotations

import contextlib
import inspect
import logging
import os
import pathlib
import re
import struct
import subprocess
import sys
import tempfile
import types
from unittest import mock

os.environ["TRITON_INTERPRET"] = "1"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_qwen_hc_prompt_1223 as T  # noqa: E402  -- nvcc and the tvm headers
from test_formhp_pfovl_1026 import rig_factory  # noqa: E402,F401  -- the toy world of the prefill's ranges
from flliper.srt.layers import fused_qk_rmsnorm_rope_gate as qk  # noqa: E402
from flliper.srt.layers.rotary_embedding import lazy_cos_sin_cache as lz  # noqa: E402
from flliper.srt.layers.rotary_embedding import window_rows as W  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=120, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

ROWS, COLS = 4096, 64
CPU = torch.device("cpu")


def _rotary(rows=ROWS, cols=COLS, seed=0):
    return types.SimpleNamespace(cos_sin_cache=torch.randn(rows, cols, generator=torch.Generator().manual_seed(seed)), rotary_dim=cols)


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    monkeypatch.setattr(W, "_on_card", lambda t: True)
    monkeypatch.setattr(W, "_OK", {"ok": None})
    monkeypatch.setattr(W, "_LOCAL", {})
    monkeypatch.setattr(qk, "_enable_pdl", lambda device: False)
    monkeypatch.setattr(W._Look, "pending", None)
    monkeypatch.setattr(W._Look, "asked_at", float("-inf"))
    monkeypatch.setattr(W._Look, "said", {})
    qk._bad_pos_flag(CPU).zero_()
    assert W._HELD.get() == ()
    yield
    assert W._HELD.get() == ()


# ---- the fetch and the boot's self-test ---------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("dt", [torch.int64, torch.int32])
def test_the_rows_are_the_tables_and_a_position_outside_is_counted(dt):
    r = _rotary()
    at = torch.tensor([0, 5, ROWS - 1, 5, -1, ROWS, 77], dtype=dt)
    bad = torch.zeros(1, dtype=torch.int32)
    got = W.fetch(r.cos_sin_cache, at, bad)
    assert torch.equal(got, r.cos_sin_cache[[0, 5, ROWS - 1, 5, 0, 0, 77]]) and int(bad) == 2 and got.is_contiguous()


def test_the_self_test_passes_and_looks_only_at_rows_that_were_written(monkeypatch, caplog):
    r = _rotary()
    r.cos_sin_cache[1000:] = float("nan")                                                            # reserved, never filled
    r._lazy_cos_sin = lz.LazyCosSinState(ROWS, 1000, r.cos_sin_cache.data_ptr(), None)
    with caplog.at_level(logging.INFO, logger=W.logger.name):
        with W.scope(r, torch.arange(8)) as held:
            assert len(held) == 1
    assert "SELFTEST OK: 64 rows of 1000 filled are the table's, 2 positions outside it counted and read as row 0" in caplog.text
    assert int(qk._bad_pos_flag(CPU)) == 0                                                           # its own counter, no false alarm


@pytest.mark.parametrize("fault,said", [(lambda t, p, b: W_FETCH(t, (p + 1).clamp(max=ROWS - 1), b), "not the table's"),
                                        (lambda t, p, b: t.index_select(0, p.clamp(0, ROWS - 1).long()), "counted 0 of 2"),
                                        (lambda t, p, b: (_ for _ in ()).throw(RuntimeError("planted")), "RuntimeError: planted")])
def test_a_wrong_fetch_is_found_and_every_layer_reads_the_table(monkeypatch, caplog, fault, said):
    r, p = _rotary(), torch.arange(8)
    monkeypatch.setattr(W, "fetch", fault)
    with caplog.at_level(logging.INFO, logger=W.logger.name):
        for _ in range(2):
            with W.scope(r, p) as held:
                assert held == () and W.of(r, p)[0] is r.cos_sin_cache and W.of(r, p)[2] is False
    errors = [x.getMessage() for x in caplog.records if x.levelno == logging.ERROR]
    assert len(errors) == 1 and "SELFTEST FAILED" in errors[0] and said in errors[0]
    from flliper.srt import formhp_selftest_report as rep

    assert rep.verdict(errors[0], logging.ERROR) is False


W_FETCH = W.fetch


def test_a_fetch_that_raises_later_never_reaches_the_round(monkeypatch, caplog):
    r, p = _rotary(), torch.arange(8)
    with W.scope(r, p) as held:
        assert held
    monkeypatch.setattr(W, "fetch", lambda *a: (_ for _ in ()).throw(RuntimeError("planted")))
    with caplog.at_level(logging.ERROR, logger=W.logger.name):
        with W.scope(r, p) as held:
            assert held == () and W.of(r, p)[2] is False
        with W.scope(r, p) as held:
            assert held == ()
    assert caplog.text.count("every head reads the table itself from here on") == 1


# ---- the scope ----------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_who_gets_the_rows_and_who_does_not():
    r, other = _rotary(), _rotary(seed=1)
    p = torch.tensor([7, 9, 4000, 7, 12, 0, 1, 2])
    assert W.of(r, p) == (r.cos_sin_cache, p, False)
    with W.scope(r, p):
        table, at, fetched = W.of(r, p)
        assert fetched and torch.equal(table, r.cos_sin_cache[p]) and at.tolist() == list(range(8)) and at.dtype == p.dtype
        table, at, fetched = W.of(r, p[:5])                                                          # the indexer cuts the padded tail off
        assert fetched and torch.equal(table, r.cos_sin_cache[p[:5]]) and at.tolist() == list(range(5))
        for q in (p.clone(), p[1:], p[::2], p.view(2, 4), p[:0], p.to(torch.int32), torch.arange(9)):
            assert W.of(r, q) [2] is False and W.of(r, q)[1] is q
        assert W.of(other, p)[2] is False                                                            # another table
    assert W.of(r, p)[2] is False


def test_ranges_in_turns_and_scopes_inside_scopes():
    r, a, b = _rotary(), torch.arange(10, 74), torch.arange(500, 540)
    with W.scope(r, a, b) as held:
        assert len(held) == 2
        for p in (a, b, a, b):
            assert torch.equal(W.of(r, p)[0], r.cos_sin_cache[p])
        with W.scope(r, b):
            assert W.of(r, a)[2] is False and W.of(r, b)[2]
        assert W.of(r, a)[2]
    with pytest.raises(ValueError):
        with W.scope(r, a):
            raise ValueError("a layer fails")
    assert W._HELD.get() == ()


def test_a_range_with_its_callers_context_gets_the_rows_and_another_thread_reads_the_table():
    import contextvars
    import threading

    r, p, seen = _rotary(), torch.arange(8), []
    look = lambda: seen.append(W.of(r, p)[2])  # noqa: E731
    with W.scope(r, p):
        for target in (look, lambda ctx=contextvars.copy_context(): ctx.run(look)):
            t = threading.Thread(target=target)
            t.start()
            t.join()
    assert seen == [False, True]


def test_the_same_batch_run_again_gets_new_rows():
    """A capture runs its batch object twice to warm up and records the third run; a round writes new positions into the same tensor."""
    r, p = _rotary(), torch.arange(8)
    for start in (0, 100, 3000):
        p.copy_(torch.arange(start, start + 8))
        with W.scope(r, p):
            assert torch.equal(W.of(r, p)[0], r.cos_sin_cache[start:start + 8])


def test_captures(monkeypatch):
    r, p, capturing = _rotary(), torch.arange(8), [True]
    monkeypatch.setattr(W, "_capturing", lambda device: capturing[0])
    with W.scope(r, p) as held:                                                                      # before anything was looked at: the table, no verdict
        assert held == () and W._OK["ok"] is None
    capturing[0] = False
    with W.scope(r, p) as held:
        at = held[0].local.data_ptr()
    capturing[0] = True
    with W.scope(r, p) as held:                                                                      # the recording: fetched inside it, read by an index tensor whose address stays
        assert held and held[0].local.data_ptr() == at
    big = torch.arange(W.LOCAL_ROWS + 1)
    with W.scope(r, big) as held:                                                                    # no index tensor may be made for the recording's pool
        assert held == ()
    capturing[0] = False
    with W.scope(r, big) as held:
        assert torch.equal(held[0].table, r.cos_sin_cache[:W.LOCAL_ROWS + 1])


def test_what_is_never_fetched(monkeypatch):
    r, p = _rotary(), torch.arange(8)
    for bad in (torch.zeros(3, 8, dtype=torch.int64), torch.arange(16)[::2], p.float(), None, torch.arange(0)):
        with W.scope(r, bad) as held:
            assert held == ()
    with W.scope(types.SimpleNamespace(), p) as held:
        assert held == ()
    with W.scope(None, p) as held:
        assert held == ()
    with W.scope(r, p, use=False) as held:
        assert held == ()
    monkeypatch.setenv(W.ENV, "0")
    with W.scope(r, p) as held:
        assert held == ()
    from flliper.srt.environ import envs

    monkeypatch.delenv(W.ENV)
    assert str(envs.FLLIPER_FORMHP_ROPE_ROWS.get()) == "1"


# ---- the readers ---------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_the_attention_layers_own_projection_step_gives_the_same_q_k(monkeypatch):
    """forward_prepare_cuda_fused of the real class over the model's staged table, a request of stage 1 and one whose rows lie in stage 2's block."""
    from flliper.srt.layers.rotary_embedding.yarn_staged import StagedYaRNMRotaryEmbedding
    from flliper.srt.models.qwen3_5 import Qwen3_5AttentionDecoderLayer as Layer

    sig = inspect.signature(StagedYaRNMRotaryEmbedding.__init__).parameters
    kw = dict(head_size=64, rotary_dim=16, max_position_embeddings=4096, base=10000, is_neox_style=True, dtype=torch.float32, original_max_position=1024, scaling_factor=2.0, stages=2,
              mrope_section=[4, 2, 2], beta_fast=32, beta_slow=1, attn_factor=1.0, extrapolation_factor=1.0, original_max_position_embeddings=1024, mrope_interleaved=False)
    try:
        rope = StagedYaRNMRotaryEmbedding(**{k: v for k, v in kw.items() if k in sig})
        table = rope.cos_sin_cache
    except Exception:  # noqa: BLE001 -- the constructor asks for more of the model: its table is all that matters here
        table = torch.randn(4096, 16)
        rope = types.SimpleNamespace(cos_sin_cache=table, rotary_dim=16)
    heads, kv, dim, g = 4, 1, 64, torch.Generator().manual_seed(2)
    q_size, kv_size = heads * dim, kv * dim
    w = lambda *s: torch.randn(*s, generator=g).to(torch.bfloat16)  # noqa: E731
    qkv = w(6, 2 * q_size + 2 * kv_size)
    norm = lambda: types.SimpleNamespace(weight=torch.nn.Parameter(w(dim) * 0.1, requires_grad=False), variance_epsilon=1e-6)  # noqa: E731
    me = types.SimpleNamespace(qkv_proj=lambda h: (qkv.clone(), None), attn_output_gate=True, q_size=q_size, kv_size=kv_size, q_norm=norm(), k_norm=norm(), rotary_emb=rope, num_heads=heads,
                               num_kv_heads=kv, head_dim=dim)
    p = torch.tensor([0, 3, 1023, 1024 + 5, 2, int(table.shape[0]) - 1])
    import flliper.srt.models.qwen3_5 as mod

    seen = []                                                                                        # (the name is imported on CUDA only)
    monkeypatch.setattr(mod, "fused_qk_gemma_rmsnorm_rope_gate", lambda *a, **k: (seen.append(tuple(a[4].shape)), qk.fused_qk_gemma_rmsnorm_rope_gate(*a, **k))[1], raising=False)
    before = Layer.forward_prepare_cuda_fused(me, p, torch.zeros(6, 8))
    with W.scope(W.rotary_of([types.SimpleNamespace(), me]), p):
        after = Layer.forward_prepare_cuda_fused(me, p, torch.zeros(6, 8))
    assert seen == [tuple(table.shape), (6, 16)]                                                     # the table, then the six fetched rows
    assert all(torch.equal(a, b) for a, b in zip(before, after)) and before[0].abs().sum() > 0


def _indexer_ptx(by_pdl=False):
    import tvm_ffi.cpp as cpp

    from flliper.jit_kernel import utils as ju
    from flliper.kernels.jit import utils as kj
    from flliper.kernels.ops.attention import qsa_indexer as Q

    got = {}

    def stop(_name, **kw):
        got.update(kw)
        raise T._Stop

    make = getattr(Q._jit_qsa_indexer_module, "__wrapped__", Q._jit_qsa_indexer_module)
    with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {"TVM_FFI_CACHE_DIR": d}), mock.patch.object(cpp, "load_inline", stop), mock.patch.object(Q, "is_arch_support_pdl",
                                                                                                                                                             lambda: by_pdl):
        over = getattr(kj, "override_jit_cuda_arch", None) or ju.override_jit_cuda_arch
        with over(12, 0), contextlib.suppress(T._Stop):
            make(torch.float16, 128, True)                                                       # (the template takes both; the interpreter has no scalar bf16 conversion)
        cu, out = pathlib.Path(d) / "cuda.cu", pathlib.Path(d) / "k.ptx"
        cu.write_text("\n".join(got["cuda_sources"]) + "\n", encoding="utf-8")
        inc = ["-I" + str(pathlib.Path(i).resolve()) for i in T._tvm_includes() + list(got.get("extra_include_paths", []))]
        r = subprocess.run([T._nvcc(), "-ptx", str(cu), "-o", str(out), "-Xcompiler", "-fPIC", "-arch=sm_120", *got.get("extra_cuda_cflags", []), *inc], capture_output=True, text=True, timeout=1200)
        assert r.returncode == 0, (r.stdout + r.stderr)[-3000:]
        return out.read_text(encoding="utf-8")


#: struct QsaIndexQPrepParams, in order
FIELDS = (("qk", "Q"), ("q_out", "Q"), ("weight", "Q"), ("cos_sin_cache", "Q"), ("axis_map", "Q"), ("positions", "Q"), ("cache_loc", "Q"), ("key_state_buffer", "Q"), ("rope_position_buffer", "Q"),
          ("positions_stride", "q"), ("num_axes", "i"), ("num_q_heads", "i"), ("q_heads_padded", "i"), ("rotary_dim", "i"), ("rows_by_token", "i"), ("eps", "f"))


def _split_struct(ptx, entry):
    """The module with ``entry`` alone, its one struct parameter as a parameter an offset it reads, its threads' stacks in shared memory -> (ptx, [(offset, type)])."""
    i = re.search(rf"^.*\.entry\s+\w*{entry}\w*\s*\(", ptx, re.M).start()
    head, body = ptx[:ptx.index(".visible" if ".visible" in ptx else ".entry")], ptx[i:ptx.index("\n}\n", i) + 3]
    par = re.search(r"\.param\s+\.align\s+\d+\s+\.b8\s+(\w+)\[\d+\]", body)
    bases = re.findall(rf"mov\.b64\s+(%rd\d+), {par.group(1)};", body)
    copies = re.findall(r"mov\.[bu]64\s+(%rd\d+), (%rd\d+);", body)                                  # nvcc 13.0 copies the register once more
    while new := [d for d, src in copies if src in bases and d not in bases]:
        bases += new
    body = re.sub(rf"mov\.b64\s+%rd\d+, {par.group(1)};", "", body)
    body = re.sub(r"mov\.[bu]64\s+(%rd\d+), %rd\d+;", lambda m: "" if m.group(1) in bases else m.group(0), body)
    body = re.sub(rf"\[(?:{'|'.join([re.escape(b) for b in bases] + [par.group(1)])})(?:\+(\d+))?\]", lambda m: f"[at{int(m.group(1) or 0)}]", body)
    body = re.sub(r"ld\.param\.v2\.u32\s+\{(%\w+), (%\w+)\}, \[at(\d+)\];", lambda m: f"ld.param.u32 {m.group(1)}, [at{m.group(3)}];\n ld.param.u32 {m.group(2)}, [at{int(m.group(3)) + 4}];", body)
    reads = sorted({(int(o), t) for t, o in re.findall(r"ld\.param\.(\w+)\s+%\w+,\s*\[at(\d+)\]", body)})
    assert len({o for o, _t in reads}) == len(reads)
    body = body.replace(par.group(0), ", ".join(f".param .{t} at{o}" for o, t in reads))
    size = int(re.search(r"\.local \.align 8 \.b8\s+__local_depot\d+\[(\d+)\];", body).group(1))
    body = re.sub(r"\.local \.align 8 \.b8\s+__local_depot\d+\[\d+\];", f".shared .align 8 .b8 depot[{128 * size}];", body)
    body = re.sub(r"mov\.u64\s+%SPL, __local_depot\d+;", f"mov.u32 %r9001, %tid.x;\n mul.wide.u32 %rd9001, %r9001, {size};\n mov.u64 %rd9002, depot;\n add.u64 %rd9003, %rd9002, %rd9001;", body)
    return head + body.replace("%SPL", "%rd9003").replace("ld.local.", "ld.shared.").replace("st.local.", "st.shared."), reads


@T.needs_nvcc
def test_the_indexers_query_kernel_reads_the_fetched_rows_and_stores_the_real_positions():
    from ptx_more_1223 import More

    ptx, reads = _split_struct(_indexer_ptx(), "qsa_index_q_prep")
    tokens, heads, dim, rot, g = 5, 4, 128, 64, torch.Generator().manual_seed(3)
    table, p = torch.randn(ROWS, rot, generator=g), torch.tensor([7, 4000, 0, 77, 7])
    rand = lambda *s: torch.randn(*s, generator=g).to(torch.float16)  # noqa: E731
    src = dict(qk=rand(tokens, (heads + 1) * dim), weight=rand(dim) * 0.1, axis_map=torch.zeros(rot // 2, dtype=torch.int32), positions=p, cache_loc=torch.tensor([3, 1, 4, 0, 9]))
    b8 = lambda t: t.contiguous().view(torch.uint8).reshape(-1).numpy().copy()  # noqa: E731
    outs = []
    for by_token in (0, 1):
        bufs = {k: b8(v) for k, v in src.items()}
        bufs["cos_sin_cache"] = b8(table[p] if by_token else table)
        bufs.update(q_out=np.zeros(tokens * 8 * dim * 2, np.uint8), key_state_buffer=np.zeros(12 * dim * 2, np.uint8), rope_position_buffer=np.zeros(12 * 3 * 8, np.uint8))
        vals = dict(positions_stride=tokens, num_axes=1, num_q_heads=heads, q_heads_padded=8, rotary_dim=rot, rows_by_token=by_token, eps=1e-6)
        at, off = {}, 0
        for nm, ty in FIELDS:
            off = -(-off // struct.calcsize(ty)) * struct.calcsize(ty)
            at[off] = nm if nm in bufs else vals[nm]
            off += struct.calcsize(ty)
        More(ptx, "qsa_index_q_prep").run((tokens, 1), 128, [at[o] for o, _t in reads], bufs)
        outs.append(bufs)
    a, b = outs
    assert a["q_out"].any() and all((a[k] == b[k]).all() for k in ("q_out", "key_state_buffer", "rope_position_buffer"))
    stored = torch.from_numpy(b["rope_position_buffer"].copy()).view(torch.int64).view(12, 3)
    assert torch.equal(stored[[3, 1, 4, 0, 9]], p[:, None].expand(-1, 3))


def test_the_indexer_asks_for_the_rows_and_hands_the_positions_on():
    from flliper.kernels.ops.attention import qsa_indexer as Q
    from flliper.srt.layers.attention.qsa import qsa_indexer as I

    src = inspect.getsource(I.QSAIndexer.project_qk)
    assert src.index("window_rows.of(self.rotary_emb, positions)") < src.index("qk,\n                positions.long(),\n                rope_table,") < src.index("rows_by_token=by_token")
    cu = (pathlib.Path(Q.__file__).resolve().parents[3] / "jit_kernel/csrc/attention/qsa_indexer.cuh").read_text(encoding="utf-8")
    decl = re.search(r"^void qsa_index_q_prep\((.*?)\) \{", cu, re.S | re.M).group(1)
    call = re.search(r"module\.q_prep\((.*?)\n    \)", inspect.getsource(Q.qsa_index_q_norm_rope_store), re.S).group(1)
    assert decl.count(",") + 1 == len([x for x in call.split("\n") if x.strip()]) == 14 and decl.rstrip().endswith("bool rows_by_token")
    body = re.search(r"struct QsaIndexQPrepParams \{(.*?)\n\};", cu, re.S).group(1)
    assert [re.search(r"(\w+);", x).group(1) for x in body.strip().splitlines()] == [n for n, _t in FIELDS]


def test_the_drafts_block_forward_reads_fetched_rows(monkeypatch):
    """DFlashDraftModel.forward of the real class over layers that turn their q/k through RotaryEmbedding.forward_cuda."""
    from flliper.srt.layers.rotary_embedding import base
    from flliper.srt.models import dflash

    monkeypatch.setattr(base, "get_server_args", lambda: types.SimpleNamespace(rl_on_policy_target=None))
    r = base.RotaryEmbedding(head_size=64, rotary_dim=64, max_position_embeddings=256, base=10000, is_neox_style=True, dtype=torch.float32)
    calls = []
    monkeypatch.setattr(base, "apply_rope_with_cos_sin_cache_inplace", lambda positions, q, k, cos_sin_cache, **kw: calls.append((positions.clone(), cos_sin_cache.clone())))
    r.use_fallback_kernel = False
    p = torch.tensor([3, 250, 3, 9])

    def layer(positions, h, fb, residual):
        r.forward_cuda(positions, torch.zeros(4, 128), torch.zeros(4, 64))
        return h, residual

    ls = [types.SimpleNamespace(self_attn=types.SimpleNamespace(rotary_emb=r), run=layer) for _ in range(3)]

    class L:
        def __init__(self, ns):
            self.self_attn = ns.self_attn

        def __call__(self, *a):
            return layer(*a)

    me = types.SimpleNamespace(layers=[L(x) for x in ls], norm=lambda h, *a: h)
    dflash.DFlashDraftModel.forward(me, None, p, None, input_embeds=torch.zeros(4, 8))
    assert len(calls) == 3 and all(at.tolist() == [0, 1, 2, 3] and torch.equal(t, r.cos_sin_cache[p]) for at, t in calls)
    monkeypatch.setenv(W.ENV, "0")
    calls.clear()
    dflash.DFlashDraftModel.forward(me, None, p, None, input_embeds=torch.zeros(4, 8))
    assert len(calls) == 3 and all(at.tolist() == p.tolist() and t.shape == r.cos_sin_cache.shape for at, t in calls)


def test_the_models_loop_is_inside_one_scope():
    from flliper.srt.models import qwen4_exp as M

    src = inspect.getsource(M.Qwen4ExpModel.forward)
    a = src.index("with window_rows.scope(window_rows.rotary_of(self.layers), positions,")
    b = src.index("hidden_states, residual = self._qwen4_layer_loop(")
    assert a < b and src[a:b].count("\n") == 2 and "for_loop(forward_batch.forward_mode == ForwardMode.EXTEND or bool(_pf), bool(_pf), positions)" in src[a:b]
    assert src.index("window_rows.look(hc_rows)") < a < src.index("window_rows.look(hc_rows, after=True)")


def test_a_prompts_switch_and_a_captured_body(monkeypatch):
    from flliper.srt import formhp_pf2b_switches as sw
    from flliper.srt.environ import envs

    assert W.PROMPT_ENV in sw.NAMES and W.ENV not in sw.NAMES and str(envs.FLLIPER_FORMHP_ROPE_ROWS_PROMPT.get()) == "1"
    p, capturing = torch.arange(96), [False]
    monkeypatch.setattr(W, "_capturing", lambda device: capturing[0])
    assert W.for_loop(False, False, p) and W.for_loop(True, False, p)
    assert not W.for_loop(True, True, p)                                                             # a captured body outside its recording: this pass's rows would stay in the graph
    capturing[0] = True
    assert W.for_loop(True, True, p)
    monkeypatch.setenv(W.PROMPT_ENV, "0")                                                            # the switch file, while the server runs: the prompt's passes alone
    assert not W.for_loop(True, True, p) and not W.for_loop(True, False, p) and W.for_loop(False, False, p)


def test_a_recorded_body_replays_the_fetch_for_new_positions(monkeypatch):
    """What a CUDA graph does: the fetch and the layers' reads are recorded once, with their addresses, and run again after new positions were written into the static buffer."""
    r, p = _rotary(), torch.arange(96)
    with W.scope(r, p):                                                                              # the boot's eager loop: the verdict and the index tensor
        pass
    monkeypatch.setattr(W, "_capturing", lambda device: True)
    recorded, real = [], W._rope_rows_kernel

    class Kernel:
        def __getitem__(self, grid):
            return lambda *a, **k: (recorded.append((grid, a, k)), real[grid](*a, **k))[1]

    monkeypatch.setattr(W, "_rope_rows_kernel", Kernel())
    with W.scope(r, p, use=W.for_loop(True, True, p)):
        table, local, fetched = W.of(r, p)
    assert fetched and len(recorded) == 1
    p.copy_(torch.randint(0, ROWS, (96,)))
    grid, a, k = recorded[0]
    real[grid](*a, **k)
    assert torch.equal(table[local], r.cos_sin_cache[p])


@pytest.mark.parametrize("ranges", ["2", "3"])
def test_the_prefills_ranges_read_their_own_rows_while_they_take_turns(rig_factory, monkeypatch, ranges):
    """Qwen4ExpModel._formhp_wavefront_layers with the real Wavefront: every range gets the rows of ITS positions in every layer, and the result is the sequential loop's."""
    import test_formhp_pfovl_1026 as O

    import flliper.srt.models.qwen4_exp as q
    from flliper.srt import formhp_pf_overlap as pfo
    from flliper.srt import formhp_worker_forward as fw
    from flliper.srt.model_executor.forward_context import ForwardContext, forward_context

    monkeypatch.setenv("FLLIPER_FORMHP_PF_OVERLAP_RANGES", ranges)
    pfo.reset_range_policy(probe_every=0)
    rig, r, T_, p = rig_factory(), _rotary(), 40, 4
    toy = O.make_toy(rig)
    rig.host.route_fn = lambda mlp, h, fb: O.route(toy, mlp.layer, h)
    rig.host.shared_fn = lambda mlp, h: O.kit.shared_out(toy.W, h)
    parent = O._Backend("parent", O._Pool(None))
    pfo.set_backend_factory(lambda: O._Backend("child", parent.req_to_token_pool))
    seen, order, plain = [], [], fw.formhp_host_mlp

    def mlp(m, h, fb, layer):                                                                        # a layer's window: the ranges take turns here
        start = fb.extend_prefix_lens_cpu[0]
        at = here[start]
        table, local, fetched = W.of(r, at)
        seen.append(fetched and torch.equal(table, r.cos_sin_cache[at]) and local.tolist() == list(range(int(at.shape[0]))))
        order.append((layer, start))
        return plain(m, h, fb, layer)

    here = {}
    fw.install_formhp_host_runtime(rig.host)
    try:
        model = O._glue_model(toy, O.ReqState(T_), [])
        loop = model._qwen4_layer_loop

        def noting(hs, residual, pos, fb, *a, **kw):
            here[fb.extend_prefix_lens_cpu[0]] = pos
            return loop(hs, residual, pos, fb, *a, **kw)

        model._qwen4_layer_loop = noting
        for x in model.layers:
            x.rotary_emb = r
        monkeypatch.setattr(fw, "formhp_host_mlp", mlp)
        with forward_context(ForwardContext(attn_backend=parent)):
            got = q.Qwen4ExpModel._formhp_wavefront_layers(model, O.tokens(T_), torch.arange(p, p + T_), O._fb(T=T_, p=p), None, ())
        assert got is not None
    finally:
        fw.clear_formhp_runtimes()
        pfo.set_backend_factory(None)
        rig.close()
    starts = {s for _l, s in order}
    assert len(starts) == int(ranges) and len(seen) == int(ranges) * O.L and all(seen)
    assert any(a[1] != b[1] for a, b in zip(order, order[1:])) and W._HELD.get() == ()                  # they did take turns


def test_the_fetch_compiles_for_the_cards():
    code = """
import torch
from flliper.srt.layers.rotary_embedding import window_rows as W
from flliper.test import triton_compile_check as tcc
with tcc.capture(W, "_rope_rows_kernel") as rec:
    for cols in (64, 128):
        for dt in (torch.int64, torch.int32):
            W.fetch(torch.zeros(4096, cols), torch.zeros(8, dtype=dt), torch.zeros(1, dtype=torch.int32))
for cc in (120, 86):
    print("RESULT", cc, len(rec), tcc.compile_all(rec, cc=cc))
"""
    env = {k: v for k, v in os.environ.items() if k != "TRITON_INTERPRET"}
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=900, env=dict(env, CUDA_VISIBLE_DEVICES=""))
    lines = [x for x in r.stdout.splitlines() if x.startswith("RESULT")]
    assert r.returncode == 0 and len(lines) == 2, (r.stdout + r.stderr)[-2500:]
    assert all("rror" not in x for x in lines), lines
    print(lines)


# ---- the table goes to the host -----------------------------------------------------------------------------------------------------------------------------------------------------
class Driver:
    """The four calls ManagedRowBuffer makes, their arguments kept."""

    def __init__(self, advise=0, prefetch=0):
        self.calls, self.rc = [], dict(cuMemAdvise=advise, cuMemPrefetchAsync=prefetch, cuMemFree=0)

    def __getattr__(self, name):
        if name.startswith("cu"):
            return lambda *a: (self.calls.append((name, *[getattr(x, "value", x) for x in a])), self.rc[name])[1]
        raise AttributeError(name)


class Rope:
    """A rotary module with an installed managed table (host memory stands for it)."""

    def __init__(self, driver, rows=ROWS, filled=1000, mapped=True):
        self.cos_sin_cache, self.rotary_dim = torch.randn(rows, COLS), COLS
        buf = lz.ManagedRowBuffer.__new__(lz.ManagedRowBuffer)
        buf._lib, buf._ptr, buf._nbytes, buf.accessed_by, buf.tensor = driver, int(self.cos_sin_cache.data_ptr()), rows * COLS * 4, mapped, self.cos_sin_cache
        self._lazy_cos_sin = lz.LazyCosSinState(rows, filled, buf._ptr, buf)


@pytest.fixture
def account(monkeypatch):
    from flliper.srt import formhp_host_konto as hk

    hk.reset_for_tests()
    monkeypatch.setattr(lz, "_LAZY_MODULES", [])
    yield hk
    hk.reset_for_tests()


def test_a_table_whose_loops_fetch_goes_to_the_host_once_and_is_in_the_account(account, monkeypatch, caplog):
    drv = Driver()
    r, other, p = Rope(drv), Rope(Driver()), torch.arange(8)
    lz._LAZY_MODULES.extend([r, other])
    monkeypatch.setattr(W, "price", lambda *a: "rows=8 the price")
    with caplog.at_level(logging.INFO, logger=W.logger.name):
        for _ in range(3):
            with W.scope(r, p) as held:
                assert held and torch.equal(held[0].table, r.cos_sin_cache[:8])
    ptr, size = r._lazy_cos_sin.ptr, ROWS * COLS * 4
    assert drv.calls == [("cuMemAdvise", ptr, size, lz.CU_MEM_ADVISE_SET_PREFERRED_LOCATION, lz.CU_DEVICE_CPU), ("cuMemPrefetchAsync", ptr, 1000 * COLS * 4, lz.CU_DEVICE_CPU, None)]
    assert caplog.text.count("of written rows go to the host") == 1 and "card time: rows=8 the price" in caplog.text
    assert not other._lazy_cos_sin.backing._lib.calls                                                # a model whose loops open no scope keeps its table where it is
    assert account.konto().posts == {"rope_tables": 1000 * COLS * 4}
    r._lazy_cos_sin.filled = 4000                                                                    # a deeper position: the account follows at the next look
    monkeypatch.setattr(W, "_tables", lambda: [])
    W.look(64, stamp=Stamp, clock=lambda: 0.0)
    assert account.konto().posts == {"rope_tables": 4000 * COLS * 4}


@pytest.mark.parametrize("make,said", [(lambda: Rope(Driver(advise=101)), "refused rc=101"), (lambda: Rope(Driver(prefetch=801)), "cuMemPrefetchAsync refused rc=801"),
                                       (lambda: Rope(Driver(), mapped=False), "no mapping"), (lambda: Rope(types.SimpleNamespace(cuMemFree=lambda *a: 0)), "AttributeError")])
def test_a_driver_that_refuses_costs_only_the_move(account, monkeypatch, caplog, make, said):
    r, p = make(), torch.arange(8)
    lz._LAZY_MODULES.append(r)
    with caplog.at_level(logging.INFO, logger=W.logger.name):
        for _ in range(2):
            with W.scope(r, p) as held:
                assert held                                                                          # the rows are fetched all the same
    errors = [x.getMessage() for x in caplog.records if x.levelno == logging.ERROR]
    assert len(errors) == 1 and "could not go to the host" in errors[0] and said in errors[0] and account.konto().posts == {}


def test_what_never_moves(account, monkeypatch, caplog):
    p = torch.arange(8)
    drv = Driver()
    r = Rope(drv)
    monkeypatch.setattr(W, "_capturing", lambda device: True)
    with W.scope(r, p):
        pass
    assert not drv.calls and getattr(r._lazy_cos_sin, "homed", None) is None                         # inside a capture nothing is decided
    monkeypatch.setattr(W, "_capturing", lambda device: False)
    monkeypatch.setattr(W, "selftest", lambda *a: (False, "planted"))
    with W.scope(r, p):
        pass
    assert not drv.calls                                                                             # a failed self-test: the heads read the table, it stays on the card
    monkeypatch.setattr(W, "_OK", {"ok": True})
    monkeypatch.setenv(W.HOST_ENV, "0")
    with caplog.at_level(logging.WARNING, logger=W.logger.name):
        with W.scope(r, p) as held:
            assert held
    assert not drv.calls and "stays where the driver puts it (FLLIPER_FORMHP_ROPE_HOST=0)" in caplog.text
    from flliper.srt.environ import envs

    monkeypatch.delenv(W.HOST_ENV)
    assert str(envs.FLLIPER_FORMHP_ROPE_HOST.get()) == "1"


def test_the_price_reads_the_table_as_the_heads_do(monkeypatch):
    from flliper.srt.layers import formhp_card_timer as ct

    r, asked = _rotary(), []
    monkeypatch.setattr(ct, "launch_us", lambda fn, card: (fn(), asked[-1][2])[1])
    real = W.fetch
    monkeypatch.setattr(W, "fetch", lambda t, p, b: (asked.append((int(t.shape[0]), int(p.shape[0]), 90.0 if int(t.shape[0]) == ROWS else 3.0)), real(t, p, b))[1])
    text = W.price(r, torch.arange(8), card=object())
    timed = [a[:2] for a in asked if a[1] != 0]
    assert timed == [(ROWS, 8), (ROWS, 208), (8, 208), (ROWS, 8), (ROWS, 64), (ROWS, 1664), (64, 1664), (ROWS, 64)]
    assert text == ("rows=8 26 readers a token: the table 90.0 us, fetched rows 3.0 us, the one fetch 90.0 us; "
                    "rows=64 26 readers a token: the table 90.0 us, fetched rows 3.0 us, the one fetch 90.0 us")


def test_the_drafts_context_kv_is_built_from_fetched_rows(monkeypatch):
    """FusedKVMaterializeHelper._project_rows of the real class, whole and by tiles, with the real kernel: the same K and V as out of the table."""
    from flliper.kernels.ops.speculative import fused_kv_materialize as M

    cls = next(v for v in vars(M).values() if isinstance(v, type) and hasattr(v, "_project_rows"))
    layers, heads, dim, hidden, g = 3, 2, 64, 32, torch.Generator().manual_seed(5)
    me = cls.__new__(cls)
    kv = heads * dim
    me.n_layers, me.num_kv_heads, me.head_dim, me.kv_size, me.layer_out_dim, me.rotary_dim = layers, heads, dim, kv, 2 * kv, dim
    me.rotary_emb, me._mm_out_supported, me.device = _rotary(), True, CPU
    me._proj_workspace = me._k_workspace = me._v_workspace = None
    me.flat_kv_weight_t = torch.randn(hidden, layers * 2 * kv, generator=g)
    me.k_norm_weights, me.eps_values = torch.ones(layers, dim), torch.full((layers,), 1e-6)
    ctx, p, seen = torch.randn(6, hidden, generator=g), torch.tensor([9, 4000, 9, 0, 17, 18]), []
    real = M._fused_norm_rope_stacked
    monkeypatch.setattr(M, "_fused_norm_rope_stacked", lambda *a, **k: (seen.append(tuple(a[3].shape)), real(*a, **k))[1])
    monkeypatch.setenv(W.ENV, "0")
    before = [t.clone() for t in me._project_rows(ctx, p, me.rotary_emb.cos_sin_cache, False)]
    monkeypatch.delenv(W.ENV)
    after = me._project_rows(ctx, p, me.rotary_emb.cos_sin_cache, False)
    tile = me._project_rows(ctx[2:5], p[2:5], me.rotary_emb.cos_sin_cache, False)
    assert seen == [(ROWS, COLS), (6, COLS), (3, COLS)] and all(torch.equal(a, b) for a, b in zip(before, after)) and before[0].abs().sum() > 0
    assert all(torch.allclose(a[:, 2:5], b, rtol=1e-4, atol=1e-5) for a, b in zip(before, tile))      # (the projection of three rows is another product than of six)


# ---- where the tables lie ------------------------------------------------------------------------------------------------------------------------------------------------------
class Stamp:
    now, us, done = 0.0, 2.0, True

    def __init__(self):
        self.at = Stamp.now
        Stamp.now += Stamp.us

    def query(self):
        return Stamp.done

    def elapsed_time(self, other):
        return (other.at - self.at) / 1e3


def test_the_line_says_where_the_table_lies_once_per_change(monkeypatch, caplog):
    t = torch.zeros(65536, 64)
    monkeypatch.setattr(W, "_tables", lambda: [("StagedYaRNMRotaryEmbedding rows 0..65535 of 2621464 (16 MiB)", t.reshape(-1))])
    clock = [100.0]
    ask = lambda rows=64, **kw: W.look(rows, stamp=Stamp, clock=lambda: clock[0], **kw)  # noqa: E731
    monkeypatch.setattr(Stamp, "us", 2.0)
    monkeypatch.setattr(Stamp, "done", True)
    with caplog.at_level(logging.INFO, logger=W.logger.name):
        assert ask() is None and W._Look.pending is not None and len(W._Look.pending[1][0][1]) == 9         # eight blocks between nine stamps
        first = ask()
        assert "8 of 8 blocks of 2 MiB lie on the card, 0 on the host (read by the card in 2 .. 2 us each" in first and "before" not in first
        assert ask() is None and W._Look.pending is None                                                 # too early for another one
        monkeypatch.setattr(Stamp, "us", 85.0)
        assert ask(14336, after=True) is None and W._Look.pending is not None                            # behind a large pass: at once
        monkeypatch.setattr(Stamp, "done", False)
        assert ask() is None and W._Look.pending is not None                                             # the card has not answered: nobody waits
        monkeypatch.setattr(Stamp, "done", True)
        gone = ask()
        assert "0 of 8 blocks of 2 MiB lie on the card, 8 on the host (read by the card in 85 .. 85 us each" in gone and "behind a pass of 14336 rows; before: 8 of 8 on the card" in gone
        clock[0] += 11.0
        assert ask() is None and ask() is None                                                           # the same answer: nothing said
    assert caplog.text.count("FORMHP-ROPE-ROWS table") == 2


def test_a_table_we_sent_to_the_host_is_not_read_through_behind_every_pass(monkeypatch, caplog):
    """qwen-1224, start 15c: 272 blocks behind every wide pass -- 23 ms of the card between two passes of a prompt. MUTANT (as it was): asked again behind the next large pass."""
    t = torch.zeros(65536, 64)
    module = type("RotaryEmbedding", (), {"_lazy_cos_sin": types.SimpleNamespace(managed=True, homed=None)})()
    monkeypatch.setattr(lz, "_LAZY_MODULES", [module])
    monkeypatch.setattr(W, "_account", lambda: None)
    monkeypatch.setattr(W, "_tables", lambda: [("RotaryEmbedding rows 0..65535 of 2621464 (16 MiB)", t.reshape(-1)), ("Other rows 0..65535 (16 MiB)", t.reshape(-1))])
    for name, value in (("said", {}), ("homed_at", {}), ("pending", None), ("asked_at", float("-inf"))):
        monkeypatch.setattr(W._Look, name, value)
    clock = [100.0]
    ask = lambda rows=14336, after=True: W.look(rows, stamp=Stamp, clock=lambda: clock[0], after=after)  # noqa: E731
    names = lambda: [] if W._Look.pending is None else [n.split(" ")[0] for n, _e in W._Look.pending[1]]  # noqa: E731
    monkeypatch.setattr(Stamp, "us", 85.0)
    monkeypatch.setattr(Stamp, "done", True)
    ask()
    assert names() == ["RotaryEmbedding", "Other"]                                                   # nobody sent it anywhere yet: behind every large pass
    ask()
    assert names() == ["RotaryEmbedding", "Other"]
    module._lazy_cos_sin.homed = True
    ask()
    assert names() == ["RotaryEmbedding", "Other"]                                                   # .. once more after we sent it
    for _ in range(5):
        clock[0] += 2.0
        ask()
        assert names() == ["Other"]                                                                  # seen on the host: left alone; the driver's table is asked about as before
    clock[0] += W.HOMED_EVERY_S
    ask()
    assert names() == ["RotaryEmbedding", "Other"]
    monkeypatch.setattr(Stamp, "us", 2.0)                                                            # and should it lie on the card after all, it is asked about like any other
    ask()
    clock[0] += W.HOMED_EVERY_S
    ask()
    for _ in range(3):
        clock[0] += 1.0
        ask()
        assert W._Look.said["RotaryEmbedding"][0] == 8 and names() == ["RotaryEmbedding", "Other"]


def test_the_few_rows_behind_the_last_whole_block_are_no_block(monkeypatch, caplog):
    """Start 16: "RotaryEmbedding rows 0..1048583 .. 1 of 257 blocks of 2 MiB lie on the card" -- the eight rows behind the 256th block, read in 6 us from the host's memory; the draft's table, 512 MiB
    of it, was read through behind every wide pass on, 13 ms of the scheduler and 22 of the card. MUTANT (as it was): a stamp for the rest, too."""
    t = torch.zeros(1048576 // 64 + 8, 128)                                                          # (a 64th of it: four whole blocks and the eight rows)
    module = type("RotaryEmbedding", (), {"_lazy_cos_sin": types.SimpleNamespace(managed=True, homed=True)})()
    monkeypatch.setattr(lz, "_LAZY_MODULES", [module])
    monkeypatch.setattr(W, "_account", lambda: None)
    monkeypatch.setattr(W, "_tables", lambda: [("RotaryEmbedding rows 0..1048583 of 1048960 (512 MiB)", t.reshape(-1))])
    for name, value in (("said", {}), ("homed_at", {}), ("pending", None), ("asked_at", float("-inf"))):
        monkeypatch.setattr(W._Look, name, value)
    monkeypatch.setattr(Stamp, "done", True)
    monkeypatch.setattr(Stamp, "us", 85.0)
    whole = int(t.numel()) // (W.BLOCK_BYTES // 4)
    assert whole >= 1 and 0 < int(t.numel()) % (W.BLOCK_BYTES // 4) < W.BLOCK_BYTES // 8
    clock = [100.0]
    W.look(14336, stamp=Stamp, clock=lambda: clock[0], after=True)
    assert [len(evs) - 1 for _n, evs in W._Look.pending[1]] == [whole]
    for _ in range(3):
        clock[0] += 2.0
        W.look(14336, stamp=Stamp, clock=lambda: clock[0], after=True)
        assert W._Look.pending is None and W._Look.said["RotaryEmbedding"] == (0, whole)             # all of it on the host: left alone


def test_the_look_never_raises(monkeypatch, caplog):
    monkeypatch.setattr(W, "_tables", lambda: (_ for _ in ()).throw(RuntimeError("planted")))
    with caplog.at_level(logging.WARNING, logger=W.logger.name):
        assert W.look(64, stamp=Stamp) is None and W.look(64, stamp=Stamp) is None and W.look(14336, after=True, stamp=Stamp) is None
    assert caplog.text.count("no word on where the table lies any more") <= 2
    monkeypatch.setattr(W, "_capturing", lambda device: True)
    monkeypatch.setattr(W._Look, "asked_at", float("-inf"))
    assert W.look(64, stamp=lambda: pytest.fail("a stamp inside a capture")) is None


def test_only_managed_tables_are_looked_at(monkeypatch):
    mods = [types.SimpleNamespace(cos_sin_cache=torch.zeros(100, 4)) for _ in range(3)]
    mods[0]._lazy_cos_sin = types.SimpleNamespace(managed=True, filled=60, capacity=100, ptr=0)
    mods[1]._lazy_cos_sin = types.SimpleNamespace(managed=False, filled=60, capacity=100, ptr=0)
    monkeypatch.setattr(lz, "_LAZY_MODULES", mods)
    got = W._tables()
    assert len(got) == 1 and "rows 0..59 of 100" in got[0][0] and got[0][1].numel() == 240
