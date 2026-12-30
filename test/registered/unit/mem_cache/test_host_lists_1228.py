"""FORMHP-HOST-LISTS (mem_cache/host_lists): the runtime's lists of token slots in host RAM hand out the slots the kernels hand out, count what they count, and concern no model but one that says it never
looks a slot up."""
import ast
import os
import pathlib
import random
import types

import pytest
import torch

os.environ.setdefault("TRITON_INTERPRET", "1")

from flliper.srt.mem_cache import common, host_lists
from flliper.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from flliper.srt.mem_cache.memory_pool import ReqToTokenPool

SRT = pathlib.Path(common.__file__).parents[1]
CPU = "cpu"


@pytest.fixture(autouse=True)
def server(monkeypatch):
    args = types.SimpleNamespace(dcp_size=1, attention_backend="triton", page_size=2)
    monkeypatch.setattr(common, "get_server_args", lambda: args)
    monkeypatch.setattr(common, "is_pin_memory_available", lambda *a: False)
    monkeypatch.setattr(PagedTokenToKVPoolAllocator, "_in_few_pieces", lambda *a: None)          # (it brings free pages that lie side by side to the front: a matter of the K/V's copies)


class Side:
    """A scheduler's half: requests come, get prompts in pieces, decode together, go."""

    def __init__(self, host, seats=4, tokens=400, ps=2):
        self.rows = host_lists.HostRows(seats, 300, CPU) if host else ReqToTokenPool(seats, 300, CPU, False)
        self.pages = host_lists.HostPages(tokens, ps, torch.float32, None) if host else PagedTokenToKVPoolAllocator(tokens, ps, torch.float32, CPU, None, True)
        self.tree = types.SimpleNamespace(token_to_kv_pool_allocator=self.pages, page_size=ps, req_to_token_pool=self.rows, supports_mamba=lambda: False, is_chunk_cache=lambda: True)
        self.batch, self.ps = None, ps

    def _made(self, reqs, prefix, lens):
        seq = torch.tensor(lens, dtype=torch.int64)
        return types.SimpleNamespace(reqs=reqs, prefix_lens=prefix, extend_lens=[b - a for a, b in zip(prefix, lens)], extend_num_tokens=sum(lens) - sum(prefix), device=CPU, seq_lens=seq.clone(),
                                     seq_lens_cpu=seq.clone(), orig_seq_lens=seq.clone(), seq_lens_sum=None, req_to_token_pool=self.rows, token_to_kv_pool_allocator=self.pages, tree_cache=self.tree,
                                     maybe_evict_swa=lambda: None, model_config=types.SimpleNamespace(is_encoder_decoder=False), req_pool_indices=None)

    def prompt(self, req, upto):
        """A piece of one request's prompt, up to ``upto``; it goes on behind what it has."""
        b = self._made([req], [len(req.prefix_indices)], [upto])
        out, who, _cpu = common.alloc_for_extend(b)
        b.req_pool_indices = who
        req.prefix_indices = self.rows.req_to_token[req.req_pool_idx, :upto].to(torch.int64)
        req.inflight_middle_chunks, req.kv_committed_len = 1, upto
        return out

    def step(self, reqs, lens):
        b = self._made(reqs, lens, lens)
        b.req_pool_indices = torch.tensor([r.req_pool_idx for r in reqs])
        return b, common.alloc_for_decode(b, 1)

    def row(self, r, n):
        return self.rows.req_to_token[r.req_pool_idx, :n].tolist()


def request(known=()):
    return types.SimpleNamespace(rid="r", req_pool_idx=None, prefix_indices=torch.tensor(known, dtype=torch.int64), inflight_middle_chunks=0, kv_committed_len=0, kv_allocated_len=0, decode_batch_idx=0,
                                 mamba_pool_idx=None)


@pytest.mark.parametrize("seed", range(4))
def test_the_slots_are_the_kernels(seed):
    """Prompts in pieces that end inside a page, answers of several requests, and slots that come back: the same names at the same places on both sides."""
    rng, sides = random.Random(seed), (Side(False), Side(True))
    live = []
    for _ in range(60):
        what = rng.random()
        if what < 0.3 and len(live) < 4 or not live:
            ends, at = [], 0
            for _ in range(rng.randint(1, 3)):
                at += rng.randint(1, 23)
                ends.append(at)
            twins = tuple(request() for _ in sides)
            for end in ends:
                got = [s.prompt(r, end) for s, r in zip(sides, twins)]
                assert torch.equal(*got)
            live.append([twins, at])
        elif what < 0.85:
            lens = [n for _t, n in live]
            (_a, x), (_b, y) = (s.step([t[i] for t, _n in live], lens) for i, s in enumerate(sides))
            assert torch.equal(x, y)
            for e in live:
                e[1] += 1
        else:
            twins, n = live.pop(rng.randrange(len(live)))
            for s, r in zip(sides, twins):
                s.pages.free(s.rows.req_to_token[r.req_pool_idx, :n].to(torch.int64))
                s.rows.free(r)
        for twins, n in live:
            assert sides[0].row(twins[0], n) == sides[1].row(twins[1], n)
        assert sides[0].pages.available_size() == sides[1].pages.available_size()
        every = [v for twins, n in live for v in sides[1].row(twins[1], n)]
        assert len(set(every)) == len(every) and 0 not in every


def test_several_tokens_a_step_are_so_many_steps():
    counts = [3, 0, 5]
    one, many = Side(True), Side(True)
    reqs = [[request() for _ in counts] for _ in range(2)]
    for s, rs in zip((one, many), reqs):
        for r, n in zip(rs, (7, 12, 20)):
            s.prompt(r, n)
    lens = [7, 12, 20]
    b, _ = many.step(reqs[1], lens)                               # (the step as it is planned: one token each, and its slots)
    b.seq_lens, b.seq_lens_cpu, b.orig_seq_lens = b.seq_lens + 1, b.seq_lens_cpu + 1, b.orig_seq_lens + 1
    for r in reqs[1]:
        r.kv_committed_len += 1
    host_lists.more(b, counts)
    assert b.seq_lens_cpu.tolist() == b.seq_lens.tolist() == b.orig_seq_lens.tolist() == [11, 13, 26] and [r.kv_committed_len for r in reqs[1]] == [11, 13, 26]
    assert [r.decode_batch_idx for r in reqs[1]] == counts
    seen = [v for r, n in zip(reqs[1], (11, 13, 26)) for v in many.row(r, n)]
    assert len(set(seen)) == len(seen)
    for r, n in zip(reqs[1], (11, 13, 26)):
        row = many.row(r, n)
        assert all(a + 1 == c for a, c in zip(row[::2], row[1::2])) and all(a % 2 == 0 for a in row[::2])               # (whole pages, a sequence's own)
    used = 400 - many.pages.available_size()
    assert used == sum(-(-n // 2) * 2 for n in (11, 13, 26))
    host_lists.more(b, [0, 0, 0])
    assert b.seq_lens_cpu.tolist() == [11, 13, 26]


def test_a_pool_that_is_empty_says_so():
    s = Side(True, tokens=20)
    r = request()
    s.prompt(r, 13)
    first, then = torch.tensor([13]), torch.tensor([30])
    before = s.pages.free_pages.clone()
    assert s.pages.alloc_extend(first, first, then, then, torch.tensor([s.row(r, 13)[-1]]), 17) is None and torch.equal(before, s.pages.free_pages)


def runner(model, **kw):
    a = PagedTokenToKVPoolAllocator(4096, 2, torch.float32, CPU, None, False)
    return types.SimpleNamespace(is_draft_worker=False, model=model, req_to_token_pool=ReqToTokenPool(2, 128, CPU, False), token_to_kv_pool_allocator=a,
                                 token_to_kv_pool=types.SimpleNamespace(k_buffer=[torch.zeros((4098, 1, 8))], v_buffer=[torch.zeros((4098, 1, 8))]), **kw)


def test_only_who_says_so_is_moved(monkeypatch):
    plain, own = types.SimpleNamespace(), types.SimpleNamespace(runtime_lists="host")
    for model in (plain, own):
        r = runner(model)
        before = (r.req_to_token_pool, r.token_to_kv_pool_allocator, r.token_to_kv_pool.k_buffer[0])
        host_lists.move(r)
        if model is plain:
            assert (r.req_to_token_pool, r.token_to_kv_pool_allocator) == before[:2] and r.token_to_kv_pool.k_buffer[0] is before[2] and not host_lists.here(r.req_to_token_pool)
        else:
            assert host_lists.here(r.req_to_token_pool) and type(r.token_to_kv_pool_allocator) is host_lists.HostPages and r.token_to_kv_pool.k_buffer[0].numel() == 0
            assert (r.req_to_token_pool.size, r.req_to_token_pool.max_context_len, r.token_to_kv_pool_allocator.available_size()) == (2, 128, 4096)
    r = runner(own)
    monkeypatch.setenv(host_lists.ENV, "0")
    host_lists.move(r)
    assert not host_lists.here(r.req_to_token_pool)
    monkeypatch.delenv(host_lists.ENV)
    r = runner(own)
    r.token_to_kv_pool_allocator = types.SimpleNamespace()        # (a pool of another kind: left as it is, and said)
    host_lists.move(r)
    assert not host_lists.here(r.req_to_token_pool)


def test_the_runtime_asks_in_four_places_and_nobody_else_goes_another_way():
    """Without the asking statement each of these functions is what it was: one ``if`` whose test names this module, or the one call behind the pools' making."""
    asked = []
    for path in SRT.rglob("*.py"):
        src = path.read_text()
        name = str(path.relative_to(SRT))
        if "host_lists" not in src or name == "mem_cache/host_lists.py":
            continue
        tree = ast.parse(src)
        for f in [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]:
            uses = [n for n in ast.walk(f) if isinstance(n, ast.Name) and n.id == "host_lists"]
            if not uses:
                continue
            asked.append((name, f.name))
            if (name, f.name) in host_lists.ASKED:
                ifs = [n for n in ast.walk(f) if isinstance(n, ast.If) and any(isinstance(m, ast.Name) and m.id == "host_lists" for m in ast.walk(n.test))]
                calls = [n for n in ast.walk(f) if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call) and ast.unparse(n.value) == "host_lists.move(self)"]
                assert len(ifs) + len(calls) == 1, (name, f.name)
                assert all("host_lists.here(" in ast.unparse(n.test) for n in ifs)
                inside = {id(m) for n in ifs + calls for m in ast.walk(n) if isinstance(m, ast.Name) and m.id == "host_lists"}
                assert {id(n) for n in uses} <= inside, (name, f.name)
    beside = [a for a in asked if a not in host_lists.ASKED]
    assert sorted(set(asked) - set(beside)) == sorted(host_lists.ASKED)
    assert {a[0] for a in beside} <= {"formhp_construct.py", "formhp_rounds_ahead.py", "mem_cache/state_radix_cache.py"}, beside      # (DeepSeek-V4.1's own plan, rounds and tree)
    says = [str(p.relative_to(SRT)) for p in (SRT / "models").glob("*.py") if "runtime_lists" in p.read_text()]
    assert says == ["models/deepseek_v41_server.py"]


def test_the_model_that_says_so_never_looks_a_slot_up():
    """By its source: no attribute of a batch or a runner that leads to a slot is read in any of its files."""
    for path in (SRT / "models").glob("deepseek_v41*.py"):
        read = {n.attr for n in ast.walk(ast.parse(path.read_text())) if isinstance(n, ast.Attribute)}
        assert not read & {"out_cache_loc", "req_to_token", "req_to_token_pool", "token_to_kv_pool", "attn_backend", "k_buffer", "v_buffer"}, path.name


def test_the_backend_that_has_nothing_to_do():
    b = host_lists.NoAttention()
    b.init_forward_metadata(None), b.init_forward_metadata_out_graph(None, in_capture=True), b.init_cuda_graph_state(1, 1)
    assert b.get_cuda_graph_seq_len_fill_value() == 1
    with pytest.raises(RuntimeError, match="computes its attention itself"):
        b.forward_extend(1, 2, 3)
