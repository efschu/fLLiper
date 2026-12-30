# SPDX-License-Identifier: Apache-2.0
"""DS41 SEARCH (models/deepseek_v41_index): the rows a token picks are the ones it picked before, in a prompt's pieces, in rounds, and where a conversation is taken up at an anchor. ``FLLIPER_DS41_SEARCH=0`` is
the search of before: every selection of a scenario runs both ways here, side by side. On the CPU the torch forms, the launches through Triton's interpreter; on a card the launches, with their times."""
import contextlib
import os
import re
import subprocess
import sys

import pytest
import torch

if not torch.cuda.is_available():
    os.environ["TRITON_INTERPRET"] = "1"

import test_deepseek_v41_keep_1227 as KT
import test_deepseek_v41_step_1227 as ST
from test_deepseek_v41_keep_1227 import chat, toy  # noqa: F401
from test_deepseek_v41_step_1227 import DEV, VOCAB, model

from flliper.srt.models import deepseek_v41 as D
from flliper.srt.models import deepseek_v41_index as I
from flliper.srt.models import deepseek_v41_kernels as K
from flliper.srt.models.deepseek_v41_step import Fixed

CARD = torch.cuda.is_available()
#: the search's own figures of the checkpoint (config.json)
REAL = dict(index_heads=32, index_dim=128, index_topk=512, candidate_blocks=2048, candidate_size=8)


@pytest.fixture
def cpu_forms(monkeypatch):
    """The first of equals, as ``topk`` takes them on a card (on the CPU it takes any), and the torch forms."""
    ST.first_of_equals.__wrapped__(monkeypatch) if hasattr(ST.first_of_equals, "__wrapped__") else _first(monkeypatch)
    if not CARD:
        monkeypatch.setattr(K, "on", lambda t: False)


def _first(monkeypatch):
    def topk(self, k, dim=-1, **kw):
        got = self.sort(dim=dim, descending=True, stable=True)
        return torch.return_types.topk((got.values.narrow(dim, 0, k), got.indices.narrow(dim, 0, k)))

    monkeypatch.setattr(torch.Tensor, "topk", topk)


@contextlib.contextmanager
def search(way):
    was = os.environ.get(I.ENV)
    os.environ[I.ENV] = way
    try:
        yield
    finally:
        os.environ.pop(I.ENV) if was is None else os.environ.__setitem__(I.ENV, was)


def _in_order(self, l, a, old, new):
    """The rounds' picks are the same rows, a copy of a row being that row, and stand in an order their scores allow. (Of rows that score the same either may stand in front, or be in at the last place: the two ways of summing round
    apart, and which of them is the greater then is up to the processor and its libraries.)"""
    (x, qr, cs, _seen, n, shared), t, c, r = a, self.text, self.text.cfg, f"layers.{l}.attn.indexer."
    q = D.quant_e2m1(t.rope[True].turn(t.lin(r + "wq_b", qr).float().unflatten(-1, (c.index_heads, c.index_dim)), cs), 32, False).double()
    w, places, all_ = (x @ t.get(r + "weights_proj.weight").T).double(), shared.get("places"), self._all["keys", c.source_of(l)]
    for i in range(int(old.shape[0])):
        keys = all_[0 if places is None else places.one if places.talk is None else int(places.talk[i])][:n]
        same = torch.unique(keys.view(torch.uint8), dim=0, return_inverse=True)[1]                          # (rows that are copies of one another have one number)
        s, (u, v) = w[i] @ (q[i] @ keys.double().T).relu(), (p[i][p[i] >= 0] for p in (old, new))
        assert torch.equal(same[u].sort().values, same[v].sort().values), ("other rows", l, n, i)
        assert ((s[u] - s[v]).abs() <= 1e-6 * s.abs().max()).all(), ("the same rows in an order their scores do not allow", l, n, i)


@pytest.fixture
def twin(monkeypatch, cpu_forms):
    """Every selection both ways; -> what was compared: (who, block, tokens, rows there are, did the candidates leave rows out)."""
    done = []

    def both(cls, f):
        def run(self, l, *a):
            shared, got = a[-1], {}
            for way, mine, other in (("0", "cand", "blocks"), ("1", "blocks", "cand")):
                own = {k: v for k, v in shared.items() if k != other}
                with search(way):
                    got[way] = f(self, l, *a[:-1], own)
                if mine in own:
                    shared[mine] = own[mine]
            old, new = got["0"], got["1"]
            if cls is Fixed:
                seen, n = a[3], a[4]
                old, new = (torch.where(p < seen[:, None], p, -1) for p in (old, new))
            else:
                n = int(a[4].shape[0])
            if cls is Fixed and not torch.equal(old, new):
                _in_order(self, l, a, old, new)
            else:
                assert torch.equal(old, new), (cls.__name__, l, n)
            done.append((cls.__name__, l, int(old.shape[0]), n, l > self_cfg(self).candidate_layer and "blocks" in shared))
            return got["1"]
        return run

    self_cfg = lambda s: s.cfg if hasattr(s, "cfg") else s.text.cfg  # noqa: E731
    for cls in (D.V41Text, Fixed):
        monkeypatch.setattr(cls, "_select", both(cls, cls._select))
    return done


def covered(done, who):
    return sum(1 for d in done if d[0] == who and d[4])


# ---- the scenarios of the other files, every selection both ways
@pytest.mark.parametrize("prompt", [1, 17, 71])
def test_rounds_behind_a_prompt(twin, prompt):
    ST.test_step_is_the_sequence_form(prompt)
    assert covered(twin, "V41Text") and covered(twin, "Fixed")


def test_a_prompt_behind_rounds(twin):
    ST.test_leaving_the_step_continues_the_sequence_form()
    assert covered(twin, "V41Text") and covered(twin, "Fixed")


@pytest.mark.parametrize("at", [23, 24, 25, 26, 47, 48, 49, 96, 97, 200, 333])
def test_pieces_that_end_at_every_edge_of_a_block(twin, at):
    """24 rows are all candidates, the 25th is the first that leaves one out; pieces end inside, at and behind a block of 4."""
    m, emb = model()
    ids = torch.randint(0, VOCAB, (at + 40,), generator=torch.Generator().manual_seed(at))
    st = D.V41State.new(m.cfg)
    for a, e in ((0, at), (at, at + 1), (at + 1, at + 40)):
        m.rows(ids[a:e], st, emb[ids[a:e]])
    assert covered(twin, "V41Text")


@pytest.mark.parametrize("after", [0, 100])
def test_a_long_prompt_whose_upper_blocks_leave_rows_out(twin, after, monkeypatch):
    monkeypatch.setattr(D, "MIN_ROWS", 8)
    m, emb = model()
    ids = torch.randint(0, VOCAB, (700,), generator=torch.Generator().manual_seed(9))
    st = D.V41State.new(m.cfg)
    m.rows(ids[:500], st, emb[ids[:500]], after=200)
    m.rows(ids[500:600], st, emb[ids[500:600]], after=after)
    if after:
        m.rows(ids[600:], st, emb[ids[600:]], after=0)
    assert covered(twin, "V41Text")


@pytest.mark.parametrize("n,filed", [(9, False), (30, True)])
def test_a_conversation_taken_up_at_an_anchor(twin, chat, n, filed):  # noqa: F811
    KT.test_the_thinking_falls_out_of_the_next_prompt(chat, n, filed)
    assert covered(twin, "V41Text") and covered(twin, "Fixed")


def test_two_conversations_in_turn(twin, chat):  # noqa: F811
    KT.test_two_conversations_in_turn(chat)
    assert covered(twin, "V41Text") and covered(twin, "Fixed")


def test_a_place_in_the_middle_of_a_group(twin, chat):  # noqa: F811
    KT.test_a_place_in_the_middle_of_a_group(chat)
    assert covered(twin, "V41Text") and covered(twin, "Fixed")


# ---- the checkpoint's own figures, made-up keys
def made_up(m, l, n, T, seed=0, equal=True):
    """What ``_select`` is called with, for ``T`` tokens at the end of ``n`` rows: keys as the tables hold them; with ``equal`` every seventh row is a copy of an earlier one (rows of one score)."""
    g, c = torch.Generator().manual_seed(seed), m.cfg
    keys = D.quant_e2m1(torch.randn((n, c.index_dim), generator=g) * torch.logspace(-1, 1, n)[torch.randperm(n, generator=g)][:, None], 32, False)
    if equal:
        keys[6::7] = keys[torch.randint(0, 6, (len(range(6, n, 7)),), generator=g)]
    r = c.ratios[l]
    pos = torch.arange(n * r - T, n * r)
    x, qr = torch.randn((T, c.hidden), generator=g), torch.randn((T, 24), generator=g)
    return x.to(DEV), qr.to(DEV), pos.to(DEV), keys.to(D.KEY_DTYPE).to(DEV)


@pytest.mark.parametrize("n", [511, 16383, 16384, 16385, 16393, 40000, 150001])
def test_the_checkpoint_s_figures(twin, n):
    """Blocks 4 (names candidates) and 6 (reads them) of the toy with 32 heads x 128, 512 picks, 2 048 blocks of 8, below, at and behind the 16 384 rows from which on candidates leave rows out."""
    m, _ = model(**REAL)
    x, qr, pos, keys = made_up(m, 4, n, 5)
    cs, shared = m.rope[True].at(pos), {}
    for l in (4, 6):
        m._select(l, x, qr, pos, cs, keys, shared)
    fx, seen, shared = Fixed(m, n + 7, wide=6), pos + 1, {}
    fx.keys[4][:n] = keys
    for l in (4, 6):                                                          # (a recording looks at more rows than there are: its width)
        fx._select(l, x, qr, cs, seen, n + 7, shared)
    want = n > 16384
    assert [d[4] for d in twin] == [False, want, False, n + 7 > 16384]


def test_equal_rows_at_the_last_place(twin):
    """All rows one and the same: the picks are the first 512, or the first 512 of the candidates: the blocks 0 .. 2 046 and the newest one."""
    m, _ = model(**REAL)
    x, qr, pos, keys = made_up(m, 4, 20001, 3)
    keys = keys[:1].expand(20001, -1).contiguous()
    shared, cs = {}, m.rope[True].at(pos)
    a, b = (m._select(l, x, qr, pos, cs, keys, shared) for l in (4, 6))
    assert torch.equal(a, torch.arange(512, device=DEV).expand(3, -1)) and torch.equal(a, b)
    assert shared["blocks"][0, :3].tolist() == [0, 1, 2] and shared["blocks"][0, -2:].tolist() == [2046, 2499]


def test_the_twin_sees_a_wrong_rule(monkeypatch, twin):
    """Candidates out of order would hand a tie at the last place to another row: the comparison above has to notice."""
    right = I.candidates
    monkeypatch.setattr(I, "candidates", lambda *a: right(*a).flip(-1))
    with pytest.raises(AssertionError):
        test_equal_rows_at_the_last_place(twin)


def test_the_switch_is_read_at_every_piece_and_a_piece_is_searched_one_way(cpu_forms):
    m, _ = model()
    x, qr, pos, keys = made_up(m, 4, 90, 4)
    cs = m.rope[True].at(pos)
    for way, key in (("0", "cand"), ("1", "blocks"), ("0", "cand")):
        shared = {}
        with search(way):
            a = m._select(4, x, qr, pos, cs, keys, shared)
        with search("1" if way == "0" else "0"):                              # flipped in the middle of a piece
            b = m._select(6, x, qr, pos, cs, keys, shared)
        assert set(shared) == {key} and a.shape == b.shape


def test_a_model_with_fewer_candidates_than_picks_is_searched_as_before(cpu_forms):
    m, _ = model(candidate_blocks=3)
    x, qr, pos, keys = made_up(m, 4, 90, 4)
    shared = {}
    m._select(4, x, qr, pos, m.rope[True].at(pos), keys, shared)
    assert not I.serves(m.cfg) and set(shared) == {"cand"}


# ---- the launches
def _case(T, H, D_, n, seed=0):
    g = torch.Generator().manual_seed(seed)
    q = D.quant_e2m1(torch.randn((T, H, D_), generator=g) * 3, 32, False).to(DEV)
    w, keys = torch.randn((T, H), generator=g).to(DEV) * 0.02, D.quant_e2m1(torch.randn((n, D_), generator=g), 32, False).to(D.KEY_DTYPE).to(DEV)
    return q, w, keys, (torch.randint(0, n + 1, (T,), generator=g)).to(DEV)


def _close(got, want, w):
    assert torch.equal(torch.isinf(got), torch.isinf(want))
    f = ~torch.isinf(want)
    assert float((got[f] - want[f]).abs().max()) <= 1e-6 * float(want[f].abs().max())


@pytest.mark.parametrize("T,H,D_,n", [(3, 2, 32, 5), (6, 4, 32, 300), (17, 3, 32, 200), (70, 2, 32, 129), (2, 32, 128, 140)])
def test_every_row_in_one_launch(T, H, D_, n):
    q, w, keys, seen = _case(T, H, D_, n)
    seen[0], seen[-1] = 0, n                                                   # (one token sees nothing, one all)
    _close(I.scored(q, w, keys, seen), I.scored_torch(q.clone(), w, keys, seen), w)


@pytest.mark.parametrize("T,H,D_,n,C,size", [(3, 2, 32, 90, 6, 4), (2, 32, 128, 700, 20, 8), (4, 5, 32, 331, 17, 8)])
def test_a_token_s_own_blocks_in_one_launch(T, H, D_, n, C, size):
    q, w, keys, seen = _case(T, H, D_, n, 1)
    seen[0] = n
    g = torch.Generator().manual_seed(2)
    blocks = torch.stack([torch.randperm(-(-n // size), generator=g)[:C].sort().values for _ in range(T)]).to(torch.int32).to(DEV)
    blocks[0, -1] = -(-n // size) - 1                                           # (the last block has fewer rows than the others: nothing behind the table is read as one)
    _close(I.scored_among(q, w, keys, seen, blocks, size), I.scored_among_torch(q.clone(), w, keys, seen, blocks, size), w)


def test_the_launches_pick_the_same_rows(monkeypatch):
    """Through ``_select`` and the round's, the launches against the search of before."""
    if not CARD:
        _first(monkeypatch)
    m, _ = model()
    x, qr, pos, keys = made_up(m, 4, 90, 5)
    cs, fx = m.rope[True].at(pos), Fixed(m, 128, wide=6)
    fx.keys[4][:90] = keys
    for who in ("prompt", "round"):
        got = {}
        for way in ("0", "1"):
            shared = {}
            monkeypatch.setattr(K, "on", lambda t, way=way: way == "1" or CARD)
            monkeypatch.setattr(D, "small", lambda t, way=way: way == "1")
            with search(way):
                p = [m._select(l, x, qr, pos, cs, keys, shared) if who == "prompt" else fx._select(l, x, qr, cs, pos + 1, 128, shared) for l in (4, 6)]
            got[way] = [torch.where(v < pos[:, None] + 1, v, -1) for v in p]
        assert all(torch.equal(a, b) for a, b in zip(got["0"], got["1"])), who


@pytest.mark.parametrize("budget", [90 * 4 * 2, 90 * 4 * 2 * 7, 90 * 4 * 2 * 131, 1 << 28])
def test_a_piece_goes_out_in_parts_that_are_one_kernel(monkeypatch, cpu_forms, budget):
    """However many rows there are, every part of a piece begins at an even token (8 bytes each in ``seen``), and the parts are the piece."""
    m, _ = model()
    x, qr, pos, keys = made_up(m, 4, 90, 150)
    cs, parts = m.rope[True].at(pos), []
    want = m._select(4, x, qr, pos, cs, keys, {})
    monkeypatch.setattr(D, "SCORE_BYTES", budget), monkeypatch.setattr(D, "_on_card", lambda t: True)
    monkeypatch.setattr(I, "scored", lambda q, w, keys, seen: parts.append((seen.storage_offset(), len(seen))) or I.scored_torch(q, w, keys, seen))
    assert torch.equal(m._select(4, x, qr, pos, cs, keys, {}), want)
    assert sum(n for _a, n in parts) == 150 and all(a % 2 == 0 for a, _n in parts), parts


COMPILE = r"""
import sys
import triton
from triton.compiler import ASTSource
from triton.backends.compiler import GPUTarget
from triton.backends.nvidia.compiler import get_ptxas
from flliper.srt.models import deepseek_v41_index as I
from flliper.srt.models import deepseek_v41_index_kernels as X
out, tool = sys.argv[1], get_ptxas(120)
print("TOOL", getattr(tool, "path", tool), "triton", triton.__version__)
f16, f32, i64, i32, u8 = "*fp16", "*fp32", "*i64", "i32", "*u8"
for name, f, sig, con, warps in (("prompt", X.every, dict(q_ptr=f16, w_ptr=f32, k_ptr=u8, n_ptr=i64, o_ptr=f32, T=i32, n=i32), dict(H=32, D=128, BM=I.TILE[0], BN=I.TILE[1]), I.TILE[2]),
                                 ("round", X.every, dict(q_ptr=f16, w_ptr=f32, k_ptr=u8, n_ptr=i64, o_ptr=f32, T=i32, n=i32), dict(H=32, D=128, BM=I.TILE_ROUND[0], BN=I.TILE_ROUND[1]), I.TILE_ROUND[2]),
                                 ("among", X.among, dict(q_ptr=f16, w_ptr=f32, k_ptr=u8, n_ptr=i64, b_ptr="*i32", o_ptr=f32, C=i32), dict(H=32, D=128, B=8, BB=16, BH=32), 4),
                                 ("round_of", X.every_of, dict(q_ptr=f16, w_ptr=f32, k_ptr=u8, n_ptr=i64, u_ptr=i64, o_ptr=f32, T=i32, n=i32, step=i32), dict(H=32, D=128, BM=I.TILE_ROUND[0], BN=I.TILE_ROUND[1]), I.TILE_ROUND[2]),
                                 ("among_of", X.among_of, dict(q_ptr=f16, w_ptr=f32, k_ptr=u8, n_ptr=i64, u_ptr=i64, b_ptr="*i32", o_ptr=f32, C=i32, step=i32), dict(H=32, D=128, B=8, BB=16, BH=32), 4)):
    told = {(i,): [("tt.divisibility", 16)] for i, n in enumerate(f.arg_names) if str(sig.get(n)).startswith("*")}
    k = triton.compile(ASTSource(fn=f, signature={n: sig.get(n, "constexpr") for n in f.arg_names}, constexprs=con, attrs=told), target=GPUTarget("cuda", 120, 32), options={"num_warps": warps, "num_stages": 2})
    open(f"{out}/{name}.ptx", "w").write(k.asm["ptx"])
    print("SHARED", name, k.metadata.shared, flush=True)
"""


def test_the_launches_compile_for_the_5090(tmp_path):
    env = dict(os.environ, TRITON_INTERPRET="0", CUDA_VISIBLE_DEVICES="", TRITON_CACHE_DIR=str(tmp_path / "cache"))
    r = subprocess.run([sys.executable, "-c", COMPILE, str(tmp_path)], capture_output=True, text=True, env=env, timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    tool, shared = re.search(r"TOOL (\S+)", r.stdout).group(1), dict(re.findall(r"SHARED (\w+) (\d+)", r.stdout))
    for name in ("prompt", "round", "among", "round_of", "among_of"):
        ptx = (tmp_path / f"{name}.ptx").read_text()
        assert "mma.sync" in ptx, name                                          # (the products run on the tensor cores)
        gpu = re.search(r"\.target (\w+)", ptx).group(1)
        v = subprocess.run([tool, "-v", f"--gpu-name={gpu}", str(tmp_path / f"{name}.ptx"), "-o", str(tmp_path / f"{name}.o")], capture_output=True, text=True, timeout=300)
        assert v.returncode == 0, v.stderr[-2000:]
        text = v.stderr + v.stdout
        regs, spill = re.search(r"Used (\d+) registers", text), re.search(r"(\d+) bytes spill", text)
        print("KERN", name, shared[name], regs and regs.group(1), spill and spill.group(1))
        assert int(shared[name]) <= 99 * 1024 and (spill is None or int(spill.group(1)) <= (64 if name == "prompt" else 0)), (name, shared[name], text[-400:])


# ---- the card: the times, and the same rows
#: tokens of a prompt; rows behind a piece of 8 192 tokens with 0, 80 000 and 300 000 in front of it (groups of two); the widths of the recordings, and where a round stands in them
TOKENS, ROWS, WIDTHS = 1024, (4096, 44000, 154000), ((65536, 45000), (262144, 80000), (1048576, 300000))


#: two rows (or blocks) whose scores are nearer to each other than this, as a part of the token's best one, may come out either way: 32 products are added up in fp32, in another order here and there
NEAR = 2e-6


def _parts(m, l, x, qr, cs):
    """The queries and the heads' weights as ``_select`` makes them."""
    c = m.cfg
    q = D.quant_e2m1(m.rope[True].turn(m.lin(f"layers.{l}.attn.indexer.wq_b", qr).float().unflatten(-1, (c.index_heads, c.index_dim)), cs), 32, False)
    return q, (x @ m.get(f"layers.{l}.attn.indexer.weights_proj.weight").T) * (c.index_dim ** -0.5 * c.index_heads ** -0.5)


def _exact(q, w, keys, seen, t):
    """fp64 scores of the rows token ``t`` sees."""
    return ((q[t].double() @ keys[: int(seen[t])].double().T).clamp_min(0) * w[t].double()[:, None]).sum(0)


def _named(s, size):
    """The best row of every block of ``size`` rows; the newest block is always named."""
    b = torch.nn.functional.pad(s, (0, -len(s) % size), value=-torch.inf).unflatten(0, (-1, size)).amax(-1)
    b[-1] = torch.inf
    return b


def judge_blocks(q, w, keys, seen, cand, blocks, size):
    """[tokens for which the two ways name different candidates], and how far such a block is from the last one that is named: ``cand`` bool [T, all blocks] of the search of before, ``blocks`` [T, C]."""
    mine = torch.zeros_like(cand).scatter_(1, blocks.long(), True) & (torch.arange(cand.shape[1], device=cand.device)[None] * size < seen[:, None])
    bad, worst = (mine != cand).any(-1).nonzero().flatten().tolist(), 0.0
    for t in bad:
        s = _exact(q, w, keys, seen, t)
        b = _named(s, size)
        last, d = float(b.topk(int(blocks.shape[1])).values[-1]), (mine[t] != cand[t]).nonzero().flatten()
        worst = max(worst, float((b[d] - last).abs().max()) / float(s.abs().max()))
    return bad, worst


def judge_rows(q, w, keys, seen, old, new, cand=None, size=1, but=()):
    """(tokens that pick other rows, how far such a row is from the last place, how often the new way has fp64's rows, how often the old one). The last place is the one AMONG THE ROWS THE TOKEN MAY PICK:
    ``cand`` bool [T, all blocks] = its candidates (the first run on a card, 28.12., was judged by the 512th of all rows: 0.064 for two rows 2e-8 apart). ``but`` = tokens that are not judged."""
    k, bad, worst, right = int(old.shape[1]), 0, 0.0, [0, 0]
    for t in (old.sort(-1).values != new.sort(-1).values).any(-1).nonzero().flatten().tolist():
        bad += 1
        if t in but:
            continue
        s = _exact(q, w, keys, seen, t)
        may = s if cand is None else torch.where(cand[t].repeat_interleave(size)[: len(s)], s, -torch.inf)
        top = may.topk(min(k, len(s)))
        a, b, true = ({i for i in v.tolist() if i >= 0} for v in (old[t], new[t], top.indices))
        worst = max([worst] + [abs(float(may[i]) - float(top.values[-1])) / float(s.abs().max()) for i in a ^ b])
        right[0] += b == true
        right[1] += a == true
    return bad, worst, *right


def told(m, l, x, qr, cs, keys, seen, got, note):
    """Both ways' picks of block ``l`` (``got[way, l]``; ``got[way]`` = what they left for the blocks behind) judged in fp64; -> the end of a ZEIT line."""
    c, (old, new) = m.cfg, (torch.where(got[way, l][1] < seen[:, None], got[way, l][1], -1) for way in ("0", "1"))
    cand, blocks = got["0"].get("cand"), got["1"].get("blocks")
    lists, off = ([], 0.0) if blocks is None or l < c.candidate_layer else judge_blocks(*_parts(m, c.candidate_layer, x, qr, cs), keys, seen, cand, blocks, c.candidate_size)
    among = cand if blocks is not None and l > c.candidate_layer else None
    bad, worst, mine, before = judge_rows(*_parts(m, l, x, qr, cs), keys, seen, old, new, among, c.candidate_size, lists if among is not None else ())
    assert worst < NEAR and off < NEAR, (note, l, bad, worst, lists, off)
    return f"andere Kandidaten {len(lists)} (Abstand {off:.1e}), andere Auswahl {bad} (Abstand zum letzten Platz {worst:.1e}; wie fp64: neu {mine}, alt {before})"


def test_two_rows_a_last_bit_apart_are_no_difference(cpu_forms):
    """Token 306 of the first run on a card: rows 3534 and 21782 are 2e-8 of the best score apart at the 512th place among its candidates. Added up from the last head to the first, the other one wins; a row that
    is really worse is found."""
    m, _ = model(**REAL)
    for l in (1, 4, 6):                                                        # (the toy's weights are drawn in the order they are asked for)
        m.get(f"layers.{l}.attn.indexer.wq_b"), m.get(f"layers.{l}.attn.indexer.weights_proj.weight")
    x, qr, pos, keys = (v[306:307] if len(v) == 1024 else v for v in made_up(m, 4, 44000, 1024, equal=False))
    cs, seen = m.rope[True].at(pos), pos + 1
    q, w = _parts(m, 4, x, qr, cs)
    blocks = I.candidates(I.scored_torch(q.clone(), w, keys, seen), seen, 2048, 8)
    cand = torch.zeros((1, 5500), dtype=torch.bool, device=DEV).scatter_(1, blocks.long(), True)
    q, w = _parts(m, 6, x, qr, cs)
    s = torch.where(cand[0].repeat_interleave(8)[: int(seen)], _exact(q, w, keys, seen, 0), -torch.inf).topk(520)
    rows, gap = s.indices, float(s.values[511] - s.values[512]) / float(_exact(q, w, keys, seen, 0).abs().max())
    assert {int(rows[511]), int(rows[512])} == {3534, 21782} and 0 < gap < 1e-7
    right, swapped, wrong = rows[None, :512], torch.cat([rows[:511], rows[512:513]])[None], torch.cat([rows[:511], rows[519:520]])[None]
    bad, off, mine, before = judge_rows(q, w, keys, seen, swapped, right, cand, 8)
    assert (bad, mine, before) == (1, 1, 0) and off < 1e-7
    assert judge_rows(q, w, keys, seen, right, wrong, cand, 8)[1] > NEAR
    assert judge_blocks(*_parts(m, 4, x, qr, cs), keys, seen, cand, blocks, 8) == ([], 0.0)
    b = _named(_exact(*_parts(m, 4, x, qr, cs), keys, seen, 0), 8).argsort(descending=True)
    assert judge_blocks(*_parts(m, 4, x, qr, cs), keys, seen, cand, torch.cat([b[:2047], b[2148:2149]])[None].int(), 8)[1] > NEAR


@pytest.mark.skipif(not CARD, reason="the times of a card")
def test_times():
    """ZEIT: the search of a prompt's tokens and of a round, before and now, at the rows of 80 000, 300 000 and a million tokens; the same rows; a recording replayed at another place."""
    import time

    began = time.perf_counter()
    m, _ = model(**REAL)
    I.prepare(DEV, wait=True), I.warm(DEV)
    print("KERNE " + ", ".join(f"{k.mark}: {k.off or 'da'}" for k in I._each(DEV)), flush=True)

    def timed(f, times=3):
        ms, got = [], None
        for _ in range(times):
            a, e = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            torch.cuda.synchronize(), a.record()
            got = f()
            e.record(), torch.cuda.synchronize()
            ms.append(a.elapsed_time(e))
        return sorted(ms)[len(ms) // 2], got

    T, H, Dk = TOKENS, m.cfg.index_heads, m.cfg.index_dim
    for n in ROWS:
        cs, got = None, {}
        for l, what in ((1, "alle Zeilen (Bloecke 2, 8, 14)"), (4, "nennt Kandidaten (20)"), (6, "nur Kandidaten (24 bis 36)")):
            if l != 6:
                x, qr, pos, keys = made_up(m, l, n, T, equal=False)
                cs, seen = m.rope[True].at(pos), (pos + 1) // m.cfg.ratios[l]
            for way in ("0", "1"):
                shared = got[way] if l == 6 else {}
                with search(way):
                    got[way, l] = timed(lambda: m._select(l, x, qr, pos, cs, keys, shared))
                got[way] = shared
            print(f"ZEIT Prompt, {T} Token, {n} Zeilen, {what}: vorher {got['0', l][0]:.2f} ms, jetzt {got['1', l][0]:.2f} (x 8 = {8 * got['0', l][0]:.0f} und {8 * got['1', l][0]:.0f} ms je 8192 Token); "
                  + told(m, l, x, qr, cs, keys, seen, got, n), flush=True)
    n = ROWS[1]
    x, qr, pos, keys = made_up(m, 4, n, T, equal=False)
    q, w = D.quant_e2m1(torch.randn((T, H, Dk), device=DEV), 32, False), torch.randn((T, H), device=DEV) * 0.02
    print(f"ZEIT Kacheln (Token, Zeilen, Warps), {T} Token x {n} Zeilen, nur Bewertung: " + " | ".join(f"{t} {timed(lambda: I.scored(q, w, keys, pos + 1, tile=t), 5)[0]:.2f} ms" for t in (
        (64, 128, 8), (32, 128, 4), (32, 256, 8), (16, 256, 4))) + f" | topk danach {timed(lambda s=I.scored(q, w, keys, pos + 1): s.topk(m.cfg.index_topk, -1, sorted=False))[0]:.2f}", flush=True)
    for ctx, at in WIDTHS:
        fx = Fixed(m, ctx, wide=6)
        x, qr, pos, keys = made_up(m, 4, at, 6, equal=False)
        fx.keys[4][:at], cs, seen, got = keys, m.rope[True].at(pos), pos + 1, {}
        for way in ("0", "1"):
            got[way] = shared = {}
            for l in (4, 6):
                with search(way):
                    got[way, l] = timed(lambda: fx._select(l, x, qr, cs, seen, ctx, shared))
            if "cand" in shared:                                                # (a round keeps them as fp32 flags, over the whole width)
                shared["cand"] = shared["cand"] > 0
        for l in (4, 6):
            print(f"ZEIT Runde, 6 Token, Breite {ctx}, {at} Zeilen, Block {'20' if l == 4 else '24'}: vorher {got['0', l][0]:.2f} ms, jetzt {got['1', l][0]:.2f}; "
                  + told(m, l, x, qr, cs, keys, seen, got, ctx), flush=True)
        if ctx == WIDTHS[1][0]:                                                      # recorded at one place, replayed at another: how far a token sees is read by the card
            place, s2 = pos.clone(), seen.clone()
            g = torch.cuda.CUDAGraph()
            with search("1"), torch.cuda.graph(g):
                shared = {}
                c2 = m.rope[True].at(place)
                out = [fx._select(l, x, qr, c2, s2, ctx, shared) for l in (4, 6)]
            for back in (0, 50000, at - 700):
                place.copy_(pos - back), s2.copy_(seen - back)
                g.replay()
                shared = {}
                with search("1"):
                    want = [fx._select(l, x, qr, m.rope[True].at(place), s2, ctx, shared) for l in (4, 6)]
                for a, b in zip(out, want):
                    assert torch.equal(torch.where(a < s2[:, None], a, -1).sort(-1).values, torch.where(b < s2[:, None], b, -1).sort(-1).values), back
        del fx
    print(f"ZEIT Test {time.perf_counter() - began:.0f} s", flush=True)
