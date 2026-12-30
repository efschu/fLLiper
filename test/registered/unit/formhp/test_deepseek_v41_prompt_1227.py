"""A prompt's attention in one launch and its hyper-connections through ExLlamaV3's kernels, against the torch forms (Triton's interpreter on a machine without a card)."""
import dataclasses
import os
import subprocess
import sys
import types

import pytest
import torch

if not torch.cuda.is_available():
    os.environ["TRITON_INTERPRET"] = "1"

from flliper.srt.models import deepseek_v41 as D
from flliper.srt.models import deepseek_v41_kernels as K

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def _r(*shape, seed=0):
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed)).to(DEV)


def reference(q, turn, rope_dim, near, first, sink, scale, window, groups, table=None, pick=None, seen=None):
    """``V41Text.attention``'s torch form of the same tokens, before and after the rounding."""
    me, T = types.SimpleNamespace(dim=rope_dim), int(q.shape[0])
    q = D.Rope.turn(me, q.float(), turn)
    take = torch.arange(T, device=q.device)[:, None] + first + torch.arange(1 - window, 1, device=q.device)[None]
    rows = near.float()[take.clamp_min(0)]
    free = take < 0
    if pick is not None:
        rows = torch.cat([rows, D.unpack_rows(table[pick.clamp(0, len(table) - 1).flatten()]).unflatten(0, pick.shape)], 1)
        free = torch.cat([free, (pick < 0) | (pick >= seen[:, None])], 1)
    s = (q @ rows.transpose(1, 2)) * scale
    s = torch.cat([s.masked_fill(free[:, None], -torch.inf), sink[None, :, None].expand(T, -1, 1)], -1).softmax(-1)[..., :-1]
    o = D.Rope.turn(me, s @ rows, turn, back=True)
    group = lambda v: v.reshape(T, groups, -1).transpose(0, 1)  # noqa: E731
    return group(o), group(D.quant_e4m3(o))


@pytest.mark.parametrize("T,H,D_,k,first", [(3, 64, 512, 0, 700), (2, 64, 512, 512, 130), (4, 64, 512, 300, 5), (5, 8, 64, 40, 0), (6, 16, 128, 33, 60)])
def test_attend_is_the_torch_form(T, H, D_, k, first):
    rope_dim, window, groups = D_ // 8, 128, 8
    g = torch.Generator().manual_seed(T + H)
    q, sink, a = (_r(T, H, D_, seed=1) * 0.7).half(), _r(H, seed=2), torch.rand((T, rope_dim // 2), generator=g).to(DEV) * 6
    near = D.quant_e4m3(_r(first + T + 9, D_, seed=3))
    own = ()
    if k:
        table = D.pack_rows(_r(1500, D_, seed=4) * torch.logspace(-2, 0.5, 1500, device=DEV)[:, None])
        pick = torch.stack([torch.randperm(1500, generator=g)[:k].sort().values for _ in range(T)]).to(DEV)
        pick[0, -3:], pick[T - 1, :] = -1, torch.where(torch.arange(k, device=DEV) % 2 == 0, pick[T - 1], -1)
        own = table, pick, torch.arange(1400, 1400 + T, device=DEV)
    args = (q, (a.cos(), a.sin()), rope_dim, near, first, sink, D_ ** -0.5, window, groups, *own)
    plain, want = reference(*args)
    got = K.attend(*args)
    assert got.dtype == torch.float16 and got.shape == want.shape
    got = got.float()
    assert float((got - want).norm() / want.norm()) < 2e-2
    # a value on the border of two steps may fall either way after another last bit; nothing may be further off than the one step
    assert float((got != want).float().mean()) < 0.05
    most = plain.abs().unflatten(-1, (-1, 32)).amax(-1, keepdim=True).expand(-1, -1, -1, 32).flatten(-2)
    assert bool(((got - want).abs() <= 0.13 * plain.abs() + 2 ** -8 * most).all())


def test_a_short_and_a_long_prompt_run_the_same_kernel(monkeypatch):
    """Queries and rows in fp32 (a prompt under 512 tokens, straight from the packed product) or fp16 (a long one): the launch gets the same types, or the first long prompt behind a start compiles again."""
    from flliper.srt.models import deepseek_v41_attend as A

    seen = []

    class Kernel:
        def __getitem__(self, grid):
            return lambda *a, **k: seen.append(([v.dtype if torch.is_tensor(v) else type(v) for v in a], {n: v for n, v in k.items()}))

    monkeypatch.setattr(A, "attend", Kernel())
    table, turn, sink = D.pack_rows(_r(50, 64)), (_r(20, 4), _r(20, 4)), _r(8)
    for T, kind in ((20, torch.float32), (3, torch.float16)):
        q, near, pick = _r(T, 8, 64).to(kind), _r(T, 64).to(kind), torch.zeros((T, 4), dtype=torch.int64, device=DEV)
        for own in ((), (table, pick, pick[:, 0])):
            K.attend(q, tuple(v[:T] for v in turn), 8, near, 0, sink, 0.1, 128, 2, *own)
    assert len(seen) == 4 and seen[0] == seen[2] and seen[1] == seen[3] and seen[0] != seen[1]


def test_attend_reads_no_row_it_must_not():
    """The rows of later tokens, of tokens behind the window and of picks that are none hold NaN."""
    T, H, D_, first = 4, 8, 64, 140
    q, a, sink = _r(T, H, D_).half(), _r(T, 4, seed=1), _r(H, seed=2)
    table = D.pack_rows(_r(50, D_, seed=4))
    table[30:] = 0x7F                                                                     # (a scale of 0x7F is e4m3's NaN)
    pick = torch.tensor([[3, 7, -1, 40], [1, 2, 3, 4], [29, 31, 49, -1], [-1, -1, -1, -1]], device=DEV)
    seen = torch.full((T,), 30, device=DEV)
    for t in range(T):
        near = torch.full((first + T, D_), float("nan"), device=DEV)
        near[first + t - 127: first + t + 1] = _r(128, D_, seed=5)
        got = K.attend(q[t: t + 1], (a[t: t + 1].cos(), a[t: t + 1].sin()), 8, near, first + t, sink, 0.1, 128, 2, table, pick[t: t + 1], seen[t: t + 1])
        assert bool(got.isfinite().all()), t


class Ext:
    """``exllamav3_ext`` in torch, as ExLlamaV3's own fall-back writes it (modules/hyperconnections.py ``_mix_unfused``, ``apply_``)."""

    @staticmethod
    def hc_mix_num_chunks(R, row_len):
        return max(1, min(128, 512 // max(R, 1)))

    @staticmethod
    def hc_mix_carry(streams, fn, base, scale, rms_eps, hc_eps, iters, partials, post, comb, collapsed, pre_in, pre_out):
        R, H, D_ = streams.shape
        assert partials.shape == (R, Ext.hc_mix_num_chunks(R, H * D_), 2 * H + H * H + 1) and all(t.is_contiguous() and t.dtype == torch.float32 for t in (streams, fn, post, comb, collapsed, pre_in, pre_out))
        flat = streams.flatten(1)
        m = (flat @ fn.T) * torch.rsqrt(flat.square().mean(-1, keepdim=True) + rms_eps)
        a = (m[:, 2 * H:].view(-1, H, H) * scale[2] + base[2 * H:].view(H, H)).softmax(-1) + hc_eps
        a = a / (a.sum(-2, keepdim=True) + hc_eps)
        for _ in range(iters - 1):
            a = a / (a.sum(-1, keepdim=True) + hc_eps)
            a = a / (a.sum(-2, keepdim=True) + hc_eps)
        comb.copy_(a)
        post.copy_(2.0 * torch.sigmoid(m[:, H: 2 * H] * scale[1] + base[H: 2 * H]))
        collapsed.copy_((pre_in[..., None] * streams).sum(1))
        pre_out.copy_(torch.sigmoid(m[:, :H] * scale[0] + base[:H]) + hc_eps)

    @staticmethod
    def hc_apply(x, y, post, comb, wn, xw):
        assert x.is_contiguous() and y.is_contiguous() and wn is None and xw is None
        x.copy_(post[..., None] * y[:, None] + torch.matmul(comb.transpose(-1, -2), x))


def ext():
    if DEV == "cpu":
        return Ext
    from flliper.srt.expfmt.kernel_impl import exl3_cuda

    return exl3_cuda.ext()


@pytest.mark.parametrize("T,d", [(17, 64), (40, 320), (700, 5120)])
def test_hyper_is_the_torch_form(T, d):
    c = types.SimpleNamespace(hc=4, hc_iters=20, hc_eps=1e-6, eps=1e-20)
    me = types.SimpleNamespace(cfg=c, get={"s_fn": _r(24, 4 * d, seed=1) * 0.05, "s_scale": _r(3, seed=2), "s_base": _r(24, seed=3)}.__getitem__)
    me.balance = types.MethodType(D.V41Text.balance, me)
    h, pre, y = _r(T, 4, d) * torch.tensor([1.0, 30.0, 0.1, 3.0], device=DEV)[None, :, None], _r(T, 4, seed=4).sigmoid(), _r(T, d, seed=5)
    own, post, comb = D.V41Text.mixes(me, h, "s")
    want = D.V41Text.collapse(h, pre), own, post, comb
    after = D.V41Text.spread(y, h.clone(), post, comb)
    hy = K.Hyper(ext())
    got = hy.mix(h, pre, me.get("s_fn"), me.get("s_scale"), me.get("s_base"), c)
    for a, b in zip(got, want):
        assert a.dtype == torch.float32 and torch.allclose(a, b, rtol=2e-4, atol=1e-5 * float(b.abs().max()))
    hy.write(h, y, *got[2:])
    assert torch.allclose(h, after, rtol=2e-4, atol=1e-5 * float(after.abs().max()))


def test_a_prompt_through_the_hyper_launches(monkeypatch):
    """The whole model both ways, in pieces: rows, windows and tables. (``is_cuda`` is what turns them on: the toy says it for itself.)"""
    import test_deepseek_v41_step_1227 as S

    monkeypatch.setattr(K, "on", lambda t: False)
    m, emb = S.model()
    ids = torch.randint(0, S.VOCAB, (170,), generator=torch.Generator().manual_seed(6))
    want_st, got_st, dev = D.V41State.new(m.cfg), D.V41State.new(m.cfg), []
    seen, asked = [], []
    m.projected = lambda l, upd, site="mixer": asked.append((l, site)) or upd * (0.5 if site == "mixer" else 0.8)     # (a request's projection acts on both sublayers' updates, either way)
    for a, e in ((0, 40), (40, 57), (57, 57 + 100), (157, 170)):
        with monkeypatch.context() as c:
            c.setattr(D.V41Text, "hyper", lambda self, h: None)
            want = m.rows(ids[a:e], want_st, emb[ids[a:e]])
        with monkeypatch.context() as c:
            c.setattr(D.V41Text, "hyper", lambda self, h: (seen.append(1), K.Hyper(ext()))[1] if int(h.shape[0]) > 16 else None)
            got = m.rows(ids[a:e], got_st, emb[ids[a:e]])
        dev += ((want - got).norm(dim=-1) / want.norm(dim=-1)).tolist()
        assert got_st.pos == want_st.pos == e
    assert seen and sorted(dev)[len(dev) // 2] < 1e-4, sorted(dev)[::15]
    assert asked == [(l, site) for l in range(m.cfg.layers) for site in ("mixer", "ffn")] * 8


@pytest.mark.parametrize("kernel", [False, True])
def test_a_prompt_through_the_one_launch(kernel, monkeypatch):
    """``_attended`` hands the kernel the right rows: with a stand-in that computes the torch form the prompt is the torch form's. ``kernel``: every call of that prompt through the kernel itself, too
    (its own prompt would drift: a last bit less and this small random model picks other rows)."""
    import test_deepseek_v41_step_1227 as S

    monkeypatch.setattr(S, "HD", 64)                                                       # (a packed row of whole words, as the model's)
    m, emb = S.model()
    ids = torch.randint(0, S.VOCAB, (150,), generator=torch.Generator().manual_seed(6))
    monkeypatch.setattr(D, "ATTEND_ROWS", 24)
    monkeypatch.setattr(D.V41Text, "hyper", lambda self, h: None)
    want_st, got_st, dev, calls, real = D.V41State.new(m.cfg), D.V41State.new(m.cfg), [], [], K.attend

    def attend(q, turn, rd, near, first, sink, scale, window, groups, *own, block):
        plain, want = reference(q, turn, rd, near, first, sink, scale, window, groups, *own)
        calls.append((own != (), 0.0 if not kernel else float((real(q, turn, rd, near, first, sink, scale, window, groups, *own, block=block).float() - want).norm() / want.norm())))
        return want

    for a, e in ((0, 40), (40, 57), (57, 131), (131, 150)):
        with monkeypatch.context() as c:
            c.setattr(K, "on", lambda t: False)
            want = m.rows(ids[a:e], want_st, emb[ids[a:e]])
        with monkeypatch.context() as c:
            c.setattr(D, "small", lambda x: False)
            c.setattr(D, "_on_card", lambda x: True)
            c.setattr(torch, "float16", torch.float32)                                     # (the toy's products read fp32)
            c.setattr(K, "on", lambda t: False)
            c.setattr(K, "attend", attend)
            got = m.rows(ids[a:e], got_st, emb[ids[a:e]])
        dev += ((want - got).norm(dim=-1) / want.norm(dim=-1)).tolist()
    dev.sort()
    assert {own for own, _off in calls} == {True, False} and dev[len(dev) // 2] < 1e-4 and dev[-1] < 5e-2, dev[::15]
    assert max(off for _own, off in calls) < 2e-2, calls


@pytest.mark.parametrize("pieces,idle", [((90, 110), [[4, 5, 6, 7], []]), ((100, 40, 60), [[4, 5, 6, 7], [5, 6, 7], []]), ((130, 31), [[6, 7], []]), ((200,), [[]])])
def test_blocks_whose_rows_nobody_reads_go_out_empty(pieces, idle, monkeypatch):
    """Blocks 4 .. 7 owe the prompt's last token 61, 46, 31 and 16 tokens: a piece with as many behind it computes none there. The last row, the tables and what a decode finds stay the full form's."""
    import test_deepseek_v41_step_1227 as S

    monkeypatch.setattr(K, "on", lambda t: False)
    monkeypatch.setattr(D, "MIN_ROWS", 2)
    m, emb = S.model()
    m.taps = (2, 5, 7)                                                                     # (what the drafter reads: the rows before these blocks)
    n = sum(pieces)
    ids = torch.randint(0, S.VOCAB, (n + 20,), generator=torch.Generator().manual_seed(n))
    ref, st, a, plain, asked, empty = D.V41State.new(m.cfg), D.V41State.new(m.cfg), 0, m.experts, [], []
    for k, none in zip(pieces, idle):
        want = m.rows(ids[a:a + k], ref, emb[ids[a:a + k]])
        m.experts = lambda l, x, i, w: (asked.append(l), plain(l, x, i, w))[1]
        m.idle = empty.append
        got = m.rows(ids[a:a + k], st, emb[ids[a:a + k]], after=n - a - k)
        m.experts = plain
        a += k
        assert empty == none and sorted(asked + empty) == list(range(8)) and got.shape == want.shape
        asked.clear(), empty.clear()
    assert float((want[-1] - got[-1]).norm() / want[-1].norm()) < 2e-2
    for s in (3, 4):
        assert torch.equal(ref.rows[s][: n // m.cfg.ratios[s]], st.rows[s][: n // m.cfg.ratios[s]])
    for l in m.taps:
        assert st.tapped[l].shape == ref.tapped[l].shape == (m.cfg.window, m.cfg.hidden) and float((st.tapped[l] - ref.tapped[l]).norm() / ref.tapped[l].norm()) < 2e-2, l
    m.taps = ()
    for i in range(n, n + 20):
        want, got = (m.rows(ids[i:i + 1], s, emb[ids[i:i + 1]]) for s in (ref, st))
        assert float((want - got).norm() / want.norm()) < 2e-2, i


@pytest.mark.parametrize("pieces", [(90, 110), (200,), (100, 40, 60)])
def test_a_piece_hands_on_its_last_row_alone_and_keeps_nothing_it_has_read(pieces, monkeypatch):
    """What the server asks for (``last``): the row the full form ends with, zeros where the piece computes none up there. The embedding rows are gone when the first block computes."""
    import weakref

    import test_deepseek_v41_step_1227 as S

    monkeypatch.setattr(K, "on", lambda t: False)
    monkeypatch.setattr(D, "MIN_ROWS", 2)
    m, emb = S.model()
    n, a, plain, there = sum(pieces), 0, m.experts, []
    ids = torch.randint(0, S.VOCAB, (n,), generator=torch.Generator().manual_seed(n))
    ref, st = D.V41State.new(m.cfg), D.V41State.new(m.cfg)
    seen = []

    def embedded(rows):
        seen.append(weakref.ref(rows))
        return rows

    m.experts = lambda l, x, i, w: (there.append(seen[-1]() is not None), plain(l, x, i, w))[1]
    for k in pieces:
        after = n - a - k
        want = m.rows(ids[a:a + k], ref, embedded(emb[ids[a:a + k]]), after=after)
        got = m.rows(ids[a:a + k], st, embedded(emb[ids[a:a + k]]), after=after, last=True)
        a += k
        assert got.shape == (1, m.cfg.hidden) and torch.equal(got, want[-1:]) and st.pos == ref.pos == a
        assert bool(got.any()) == (after < m.owed(m.cfg.layers - 1))
    assert there and not any(there)


def test_the_last_piece_of_a_prompt_holds_what_the_upper_blocks_compute(monkeypatch):
    """Block 20 of DeepSeek-V4.1 owes the prompt's last 1 + 20 x 127 tokens: a piece with that many behind it skips the upper blocks, one with fewer computes them as well (start 37: 143 behind 5842). The model
    says the number to whoever cuts a prompt."""
    from flliper.srt import formhp_chunk_fit as CF
    from flliper.srt.models import deepseek_v41_server as S

    monkeypatch.setattr(D, "SKIP", True)
    monkeypatch.setattr(S, "PROMPT_TAIL", True)
    monkeypatch.setitem(CF.PROMPT_END, "rows", 0)
    text = types.SimpleNamespace(cfg=types.SimpleNamespace(layers=40, window=128, kv_sources=(2, 8, 14, 20)), back=0)
    text.owed = lambda l: D.V41Text.owed(text, l)
    computed = lambda l, T, after: T - D.V41Text.spared(text, l, T, after)  # noqa: E731
    say = lambda: S.DeepseekV41ForCausalLM._say_prompt_end(types.SimpleNamespace(text=text), 20) or CF.PROMPT_END["rows"]  # noqa: E731
    end = say()
    assert end == 2541 and [computed(l, 3444, end) for l in range(20, 40)] == [0] * 20
    assert computed(20, 3444, end - 1) > 0 and computed(20, 5842, 143) == 2398 and computed(20, end, 0) == end and computed(19, 3444, end) == 3444
    text.back = 8                                                                   # (a conversation that is kept can be taken up eight tokens in front of its end: their rows are computed, too)
    assert say() == 2549 and computed(39, 3444, 0) == 136
    monkeypatch.setattr(S, "PROMPT_TAIL", False)                                    # every block computes every token: no rest is dearer than its tokens
    assert say() == 0


def test_the_empty_window_asks_nobody(monkeypatch):
    from flliper.srt import formhp_worker_forward as F

    tier = torch.tensor([[3, 1, 0, 0, 2, 0], [3, 3, 1, 4, 0, 1]], dtype=torch.uint8)
    rt, seen = types.SimpleNamespace(tier_map=types.SimpleNamespace(host_tables=lambda: (tier, None, None)), cpu_tier=types.SimpleNamespace(max_rows=8)), []
    monkeypatch.setattr(F, "get_formhp_host_runtime", lambda: rt)
    monkeypatch.setattr(F, "formhp_host_routed", lambda l, h, ids, w: seen.append((l, h, ids, w)))
    for l in (0, 1):
        F.formhp_host_idle(l, 32, 3, "cpu", torch.bfloat16)
    (l, h, ids, w), (_l, _h, few, _w) = seen
    assert l == 0 and h.shape == (16, 32) and h.dtype == torch.bfloat16 and ids.shape == w.shape == (16, 3)
    assert ids.tolist() == [[2, 3, 5]] * 16 and not bool(w.any()) and not bool(h.any())                     # (this card's own, each once a row)
    assert few.tolist() == [[0, 1, 2]] * 16                                                                 # (it holds fewer than a row names: any, with weight 0)
    # a decode window of sixteen rows: the empty one has more, whoever says so. MUTANT (sixteen): the partner cards take it for a decode round's, in the middle of a prompt
    for door, geometry in ((types.SimpleNamespace(max_rows=16), None), (types.SimpleNamespace(), types.SimpleNamespace(max_decode_rows=16)), (types.SimpleNamespace(max_rows=8), types.SimpleNamespace(max_decode_rows=16))):
        rt.cpu_tier, rt.exchange = door, types.SimpleNamespace(geometry=geometry)
        F.formhp_host_idle(0, 32, 3, "cpu", torch.bfloat16)
        assert seen[-1][1].shape == (17, 32)


COMPILE = r"""
import sys
import triton, triton.language as tl
from triton.compiler import ASTSource
from triton.backends.compiler import GPUTarget
from flliper.srt.models.deepseek_v41_attend import attend as f
from triton.backends.nvidia.compiler import get_ptxas
arch, out = int(sys.argv[1]), sys.argv[2]
tool = get_ptxas(arch)                                             # (the one Triton itself uses for the card)
print("TOOL", getattr(tool, "path", tool), "triton", triton.__version__)
BH, BN, BW, warps, stages = [int(v) for v in sys.argv[3].split(",")]
f16, f32, i64, i32 = "*fp16", "*fp32", "*i64", "i32"
for own in (True, False):
    sig = dict(q_ptr=f16, c_ptr=f32, s_ptr=f32, v_ptr=f16, t_ptr="*i32" if own else f16, i_ptr=i64 if own else f16, n_ptr=i64 if own else f16, k_ptr=f32, o_ptr=f16, first=i32, own=i32, T=i32, unit="fp32", window=i32)
    con = dict(H=64, D=512, TURN=64, G=8, R=72 if own else 1, BLK=16, BH=BH, BN=BN, BW=BW, OWN=own)
    # what a launch knows of its arguments: pointers on 16 bytes, a window of 128 rows. Without it Triton loads no tile ahead, and num_stages costs no shared memory: 75 520 bytes here, 163 840 on the card
    told = {(i,): [("tt.divisibility", 16)] for i, n in enumerate(f.arg_names) if str(sig.get(n)).startswith("*") or n == "window"}
    k = triton.compile(ASTSource(fn=f, signature={n: sig.get(n, "constexpr") for n in f.arg_names}, constexprs=con, attrs=told), target=GPUTarget("cuda", arch, 32), options={"num_warps": warps, "num_stages": stages})
    open(f"{out}/{int(own)}.ptx", "w").write(k.asm["ptx"])
    print("SHARED", int(own), k.metadata.shared, flush=True)
"""


def compiled(tmp_path, tile=None, arch=120):
    """-> [(bytes of shared memory, registers, bytes spilled)] of the kernel with and without picked rows, as Triton and ptxas build it for a 5090. No card is needed for that."""
    import re

    env = dict(os.environ, TRITON_INTERPRET="0", CUDA_VISIBLE_DEVICES="", TRITON_CACHE_DIR=str(tmp_path / "cache"))
    r = subprocess.run([sys.executable, "-c", COMPILE, str(arch), str(tmp_path), ",".join(map(str, tile or K.ATTEND_TILE))], capture_output=True, text=True, env=env, timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    shared = {int(a): int(b) for a, b in re.findall(r"SHARED (\d) (\d+)", r.stdout)}
    tool, out = re.search(r"TOOL (\S+)", r.stdout).group(1), []
    for own in (1, 0):
        ptx = (tmp_path / f"{own}.ptx").read_text()
        assert "mma.sync" in ptx                                             # (the products run on the tensor cores)
        name = re.search(r"\.target (\w+)", ptx).group(1)
        v = subprocess.run([tool, "-v", f"--gpu-name={name}", str(tmp_path / f"{own}.ptx"), "-o", str(tmp_path / f"{own}.o")], capture_output=True, text=True, timeout=300)
        assert v.returncode == 0, v.stderr[-2000:] + r.stdout
        regs, spill = re.search(r"Used (\d+) registers", v.stderr + v.stdout), re.search(r"(\d+) bytes spill", v.stderr + v.stdout)
        out.append((shared[own], int(regs.group(1)) if regs else -1, int(spill.group(1)) if spill else 0))
    return out


def test_the_kernel_compiles_for_the_5090(tmp_path):
    """It fits a block's shared memory, and what it spills is the epilogue's (once a program): unpacked in another shape the picked rows spilled 7 772 bytes in every step."""
    pytest.importorskip("triton")
    got = compiled(tmp_path)
    for shared, regs, spill in got:
        assert shared <= 99 * 1024 and 0 < regs <= 255 and spill <= 1200, got


def real_config():
    """The checkpoint's figures."""
    return D.V41Config(hidden=5120, inter=2304, layers=40, heads=64, head_dim=512, rope_dim=64, groups=8, window=128, ratios=(0, 0) + (2,) * 18 + (1,) * 20, kv_sources=(2, 8, 14, 20),
                         index_sources=(2, 8, 14, 20, 24, 28, 32, 36), index_heads=32, index_dim=128, index_topk=512, candidate_layer=20, candidate_blocks=2048, candidate_size=8, rope_theta=1e4, compress_theta=1.6e5,
                         yarn={"factor": 16, "beta_fast": 32, "beta_slow": 1, "original_max_position_embeddings": 65536}, experts=384, top_k=6, route_scale=1.5, limit=10.0, eps=1e-20, hc=4, hc_iters=20, hc_eps=1e-6,
                         engram_layers=(), engram={}, vocab=129280, max_positions=1 << 20)


def real_text(dev, blocks=(0, 2, 3)):
    """(the model's figures, a text of its shapes with random packed weights in ``blocks``, its streams): the dense part of a block, no experts."""
    from flliper.srt.models.deepseek_v41_server import _Trunk

    c = real_config()
    t, g = _Trunk(c, dev), torch.Generator().manual_seed(1)
    n = c.hc
    packed = {"attn.wq_a": (5120, 1280), "attn.wkv": (5120, 512), "attn.wq_b": (1280, 32768), "attn.wo_b": (8192, 5120), "attn.indexer.wq_b": (1280, 4096), **{f"attn.wo_a.slice.{i}": (4096, 1024) for i in range(8)},
              **{f"ffn.shared_experts.{w}": s for w, s in (("w1", (5120, 2304)), ("w3", (5120, 2304)), ("w2", (2304, 5120)))}}
    plain = {"attn.attn_sink": (64,), "attn.q_norm.weight": (1280,), "attn.kv_norm.weight": (512,), "attn.compressor.wkv.weight": (512, 5120), "attn.compressor.wgate.weight": (512, 5120), "attn.compressor.norm.weight": (512,),
             "attn.indexer.wk.weight": (128, 512), "attn.indexer.k_norm.weight": (128,), "attn.indexer.weights_proj.weight": (32, 5120), "attn_norm.weight": (5120,), "ffn_norm.weight": (5120,), "ffn.gate.weight": (384, 5120),
             "ffn.gate.bias": (384,), **{f"hc_{s}_{w}": v for s in ("attn", "ffn") for w, v in (("fn", (24, 20480)), ("base", (24,)), ("scale", (3,)))}}
    for name, (k, m) in packed.items():
        parts = (torch.randint(-32768, 32768, (k // 16, m // 16, 80), dtype=torch.int16, generator=g), (torch.randn(k, generator=g) * 0.1 + 1).half(), (torch.randn(m, generator=g) * 0.001 + 0.01).half())
        for l in blocks:
            for part, v in zip(("trellis", "suh", "svh"), parts):
                t.put(f"layers.{l}.{name}.{part}", v)
    for name, shape in plain.items():
        v = torch.randn(shape, generator=g) * 0.02 + (1.0 if "norm" in name else 0.0)
        for l in blocks:
            t.put(f"layers.{l}.{name}", v)
    t.scratch()
    m = D.V41Text(c, t.lin, t.get, lambda l, x, ids, w: x, dev)
    m.raw, m.unpacked, m.product = t.plain.__getitem__, t.unpacked, t.product
    return c, m, n


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the times of a card")
def test_times(monkeypatch):
    """ms of the dense part of one block (its experts left out) for the two ranges of a prompt piece of 5 985 tokens: weights of the real shapes with random bits, 3 000 compressed rows, block 3 (reads
    another block's picks) and block 2 (writes rows and picks). ``card`` = the card's time, ``host`` = the thread's."""
    import time

    dev = torch.device("cuda:0")
    c, m, n = real_text(dev)
    for T, at in ((2048, 0), (3937, 2048)):
        got = {}
        for way in (("torch", "torch"), ("one launch", "torch"), ("one launch", "exllamav3")):
            monkeypatch.setattr(D, "ATTEND", way[0] != "torch"), monkeypatch.setattr(D, "HYPER", way[1] != "torch")
            for l in (3, 2):
                h, pre, ms = torch.randn((T, n, 5120), device=dev), torch.full((T, n), 0.25, device=dev), []
                for _ in range(6):
                    st = D.V41State.new(c)
                    st.pos, st.window[l], st.open[2] = at, D.quant_e4m3(torch.randn((min(at, 127), 512), device=dev)) if at else None, None
                    st.rows[2], st.keys[2] = D.pack_rows(torch.randn((4096, 512), device=dev)), torch.randn((4096, 128), device=dev).to(D.KEY_DTYPE)
                    pick = torch.rand((T, 3000), device=dev).topk(512).indices.sort(-1).values
                    shared = {"pick": torch.where(pick < (at + 1 + torch.arange(T, device=dev))[:, None] // 2, pick, -1)}
                    a, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    torch.cuda.synchronize()
                    a.record()
                    t0 = time.perf_counter()
                    m.block(l, h, pre, st, shared)
                    host = (time.perf_counter() - t0) * 1e3
                    e.record()
                    torch.cuda.synchronize()
                    ms.append((a.elapsed_time(e), host))
                got[way, l] = sorted(ms[2:])[2]
        for l in (3, 2):
            print(f"ZEIT {T} Token, Block {l}: " + " | ".join(f"Attention {a}, HC {b}: Karte {got[(a, b), l][0]:.1f} ms, Host {got[(a, b), l][1]:.1f}" for a, b in (("torch", "torch"), ("one launch", "torch"), ("one launch", "exllamav3"))))
