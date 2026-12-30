# SPDX-License-Identifier: Apache-2.0
"""FLLIPER_ML5_PASS_LOWPEAK: what a block of a prompt pass has read is gone as soon as the block is done with it. At the window of the experts -- the peak of a pass on the card -- a row then has its residual
streams once and the read of the shared expert, where it had its streams three times (as the mixer wrote them, as the block found them, as the embedding made them) and four reads. The small Mistral model on
the real host runtime with two partner threads, as in test_v100_wavefront_ml5_1221; every block is counted from its making to its last reference."""
from __future__ import annotations

import collections
import os
import threading
import types
import weakref

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402
from torch.utils._python_dispatch import TorchDispatchMode  # noqa: E402
from torch.utils._pytree import tree_flatten  # noqa: E402

from test_v100_wavefront_ml5_1221 import M, _body, _fb, _state, _wave, env, pfo, rigs, world  # noqa: E402,F401
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

SWITCH = "FLLIPER_ML5_PASS_LOWPEAK"
RANGES = "FLLIPER_FORMHP_PF_OVERLAP_RANGES"


class Alive(TorchDispatchMode):
    """The shapes of the blocks made since the start and still referenced by anybody."""

    def __init__(self):
        super().__init__()
        self.held = {}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        old = {t.untyped_storage()._cdata for t in tree_flatten((args, kwargs or {}))[0] if isinstance(t, torch.Tensor)}
        for t in tree_flatten(out)[0]:
            if isinstance(t, torch.Tensor):
                s = t.untyped_storage()
                k = s._cdata
                if k not in old and k not in self.held:
                    self.held[k] = tuple(t.shape)
                    weakref.finalize(s, self.held.pop, k, None)
        return out

    def rows(self, *tail):
        """Rows of all blocks [rows, *tail]."""
        return sum(s[0] for s in list(self.held.values()) if len(s) == len(tail) + 1 and s[1:] == tail)


@pytest.fixture
def looks(env, monkeypatch):
    """``(ordinal of the window, rows in it, streams' rows alive, reads' rows alive)`` at every range's entry into a window, and the same at every mixer."""
    got = types.SimpleNamespace(windows=[], mixers=[], alive=None, home=None)
    cfg = env.cfg
    S, D = int(cfg.num_residual_streams), int(cfg.hidden_size)
    window, mix = M.LatentShortcutMoE.routed_formb, M.MistralLarge5Block._pool_mix

    def note(where, which, n):
        if got.alive is not None:
            where.append((which, int(n), got.alive.rows(S, D), got.alive.rows(D)))

    def at_window(self, latent, *a, **k):
        note(got.windows, self.formb_ordinal, latent.shape[0])
        return window(self, latent, *a, **k)

    def at_mixer(self, x, *a, **k):
        note(got.mixers, self.spec.idx, x.shape[0])
        return mix(self, x, *a, **k)

    enter = pfo.Wavefront._enter_torch_state

    def counted_too(self, stack):
        """A range on a thread of its own (no greenlets): the count is the thread's, so it is entered there as well."""
        enter(self, stack)
        if got.alive is not None and threading.get_ident() != got.home:
            stack.enter_context(got.alive)

    monkeypatch.setattr(pfo.Wavefront, "_enter_torch_state", counted_too)
    monkeypatch.setattr(M.LatentShortcutMoE, "routed_formb", at_window)
    monkeypatch.setattr(M.MistralLarge5Block, "_pool_mix", at_mixer)
    return got


def _counted(got, fn):
    got.windows.clear()
    got.mixers.clear()
    got.alive, got.home = Alive(), threading.get_ident()
    try:
        with got.alive:
            return fn()
    finally:
        got.alive = None


def _last(windows):
    """The looks of the range that comes last into its window: every range's rows are in it."""
    by = collections.OrderedDict()
    for w in windows:
        by[w[0]] = w
    return list(by.values())


@pytest.mark.parametrize("world", ["plain"], indirect=True)
@pytest.mark.parametrize("T, ranges", [(24, "2"), (40, "3"), (24, "off")])
def test_a_row_is_there_once_when_the_experts_run(env, rigs, looks, monkeypatch, T, ranges):
    if ranges == "off":
        monkeypatch.setenv("FLLIPER_FORMHP_PF_OVERLAP", "0")
    else:
        monkeypatch.setenv(RANGES, ranges)
    monkeypatch.setenv(SWITCH, "1")
    _counted(looks, lambda: _wave(env, rigs(), 1, T))
    on = _last(looks.windows)
    monkeypatch.setenv(SWITCH, "0")
    _counted(looks, lambda: _wave(env, rigs(), 2, T))
    off = _last(looks.windows)
    assert [w[0] for w in on] == [w[0] for w in off] == list(range(len(on))) and len(on) >= 4
    n = 1 if ranges == "off" else int(ranges)
    assert sum(1 for _ in on) * n == len(looks.windows)
    assert [w[2] for w in on] == [T] * len(on), "the residual streams of every row, once"
    assert [w[3] for w in on] == [T] * len(on), "the read of the shared expert, and no other"
    assert min(w[2] for w in off) >= 2 * T and max(w[2] for w in off) >= 3 * T
    assert min(w[3] for w in off) >= 3 * T


@pytest.mark.parametrize("world", ["plain"], indirect=True)
def test_the_mixers_stand_beside_one_copy_of_the_streams(env, rigs, looks, monkeypatch):
    monkeypatch.setenv(SWITCH, "1")
    monkeypatch.setenv(RANGES, "2")
    T = 24
    _counted(looks, lambda: _wave(env, rigs(), 1, T))
    first = min(m[0] for m in looks.mixers)
    later = [m for m in looks.mixers if m[0] > first + 1]
    assert later and max(m[2] for m in later) <= T
    # ... its own two reads (the mixer's and the experts') and what the other range holds in its window
    assert max(m[3] for m in later) <= 2 * T


@pytest.mark.parametrize("T, ranges, step", [(24, "2", True), (40, "3", True), (24, "2", False), (24, "off", True), (24, "off", False)])
def test_the_values_and_the_state_are_the_same(env, rigs, monkeypatch, T, ranges, step):
    monkeypatch.setattr(M, "RESIDUAL_STEP", step)
    if ranges == "off":
        monkeypatch.setenv("FLLIPER_FORMHP_PF_OVERLAP", "0")
    else:
        monkeypatch.setenv(RANGES, ranges)
    monkeypatch.setenv(SWITCH, "0")
    ref = _wave(env, rigs(), 1, T)
    monkeypatch.setenv(SWITCH, "1")
    got = _wave(env, rigs(), 2, T)
    assert torch.equal(got, ref)
    for i, (a, b) in enumerate(zip(_state(env, 1, T), _state(env, 2, T))):
        assert torch.equal(a, b), f"state part {i}"


def _two(e, rig, a, b):
    """One pass of two requests: ``a`` rows of request 1 and ``b`` of request 2, both from their start."""
    from flliper.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
    from flliper.srt.model_executor.forward_context import ForwardContext, forward_context

    n = [a, b]
    fb = ForwardBatch(forward_mode=ForwardMode.EXTEND, batch_size=2, input_ids=torch.cat([e.tokens[:a], e.tokens[7:7 + b]]), req_pool_indices=torch.tensor([1, 2]), seq_lens=torch.tensor(n),
                      out_cache_loc=torch.cat([e.r2t.req_to_token[r, :k].to(torch.int64) for r, k in ((1, a), (2, b))]), seq_lens_sum=a + b)
    fb.positions = torch.cat([torch.arange(a), torch.arange(b)])
    fb.extend_seq_lens, fb.extend_prefix_lens = torch.tensor(n), torch.tensor([0, 0])
    fb.extend_seq_lens_cpu, fb.extend_prefix_lens_cpu = list(n), [0, 0]
    fb.extend_start_loc = torch.tensor([0, a])
    fb.seq_lens_cpu = torch.tensor(n)
    e.cur[0] = rig.host
    e.backend.init_forward_metadata(fb)
    with forward_context(ForwardContext(attn_backend=e.backend)):
        return e.model.pool_body(fb.input_ids, fb.positions, fb, None)


def _forms(monkeypatch, ranges):
    if ranges == "off":
        monkeypatch.setenv("FLLIPER_FORMHP_PF_OVERLAP", "0")
    else:
        monkeypatch.setenv(RANGES, ranges)


@pytest.mark.parametrize("T, ranges, step", [(24, "2", True), (40, "3", True), (24, "2", False), (24, "off", True), (24, "off", False)])
def test_nobody_reads_what_a_block_let_go(env, rigs, monkeypatch, T, ranges, step):
    """The check of the server (2): everything a block lets go is overwritten with NaN first. An answer that is still the one of before was made without reading any of it again."""
    monkeypatch.setattr(M, "RESIDUAL_STEP", step)
    _forms(monkeypatch, ranges)
    monkeypatch.setenv(SWITCH, "0")
    ref = _wave(env, rigs(), 1, T)
    gone = []
    over = M._overwrite
    monkeypatch.setattr(M, "_overwrite", lambda rows: (gone.extend(t.shape[0] for t in rows if t is not None), over(rows))[1])
    monkeypatch.setenv(SWITCH, "2")
    got = _wave(env, rigs(), 2, T)
    assert torch.equal(got, ref) and bool(torch.isfinite(got).all())
    for i, (a, b) in enumerate(zip(_state(env, 1, T), _state(env, 2, T))):
        assert torch.equal(a, b), f"state part {i}"
    moe = sum(1 for b in env.model.block_ids if env.model.blocks[str(b)].spec.ffn == M.FFN_MOE)
    dense = sum(1 for b in env.model.block_ids if env.model.blocks[str(b)].spec.ffn == M.FFN_DENSE)
    other = len(env.model.block_ids) - moe - dense
    assert sum(gone) == T * (5 * moe + 4 * dense + 3 * other)           # its rows, its read, the mixer's update; the shared read; the experts' read


@pytest.mark.parametrize("ranges", ["2", "off"])
def test_two_requests_in_one_pass(env, rigs, monkeypatch, ranges):
    _forms(monkeypatch, ranges)
    out = {}
    for on in ("0", "1", "2"):
        monkeypatch.setenv(SWITCH, on)
        rig = rigs()
        out[on] = (_two(env, rig, 24, 8), _state(env, 1, 24), _state(env, 2, 8), [ln for ln in rig.lines if "mode=wavefront" in ln])
    assert bool(out["0"][3]) is (ranges == "2"), out["0"][3]
    for on in ("1", "2"):
        assert torch.equal(out[on][0], out["0"][0]), on
        for k in (1, 2):
            assert all(torch.equal(a, b) for a, b in zip(out[on][k], out["0"][k])), (on, k)


@pytest.mark.parametrize("world", ["plain"], indirect=True)
def test_the_check_finds_a_late_reader(env, rigs, monkeypatch):
    """Somebody kept the rows a block had found and reads them once more behind it: with 1 nobody notices, with 2 every answer is NaN."""
    kept = []
    wr, end = M.WideConnection.write_read_norm, M.MistralLarge5Block._moe_end
    monkeypatch.setattr(M.WideConnection, "write_read_norm", lambda self, streams, *a, **k: (kept.append(streams), wr(self, streams, *a, **k))[1])

    def late(self, streams, *a, **k):
        old = kept.pop()
        return end(self, streams + 0.0 * old, *a, **k)

    monkeypatch.setattr(M.MistralLarge5Block, "_moe_end", late)
    monkeypatch.setenv("FLLIPER_FORMHP_PF_OVERLAP", "0")
    for on, sound in (("1", True), ("2", False)):
        monkeypatch.setenv(SWITCH, on)
        kept.clear()
        assert bool(torch.isfinite(_wave(env, rigs(), 1, 24)).all()) is sound


@pytest.mark.parametrize("world", ["plain"], indirect=True)
def test_a_pictures_rows_are_not_kept_beside_the_streams(env, rigs, looks, monkeypatch):
    """The rows of a pass with images are composed inside the pass: they are the streams' start and nothing reads them again."""
    from flliper.srt.model_executor.forward_context import ForwardContext, forward_context

    monkeypatch.setenv(SWITCH, "1")
    monkeypatch.setenv(RANGES, "2")
    T = 24
    rig = rigs()
    env.cur[0] = rig.host

    def run():
        fb = _fb(env, 1, 0, T)
        env.backend.init_forward_metadata(fb)
        with forward_context(ForwardContext(attn_backend=env.backend)):
            return env.model.pool_body(fb.input_ids, fb.positions, fb, lambda: env.model.embed_tokens[fb.input_ids].clone())

    got = _counted(looks, run)
    assert [w[3] for w in _last(looks.windows)] == [T] * len(_last(looks.windows))
    assert torch.equal(got, _wave(env, rigs(), 2, T))


@pytest.mark.parametrize("world", ["plain"], indirect=True)
def test_only_a_prompt_pass_of_this_host_hands_its_rows_over(env, rigs, monkeypatch):
    seen = []
    blocks = M.run_blocks

    def spy(b, ids, streams, **kw):
        seen.append(type(streams))
        return blocks(b, ids, streams, **kw)

    monkeypatch.setattr(M, "run_blocks", spy)
    monkeypatch.setenv(RANGES, "2")
    for on, kinds in (("1", [list, list]), ("0", [torch.Tensor, torch.Tensor])):
        monkeypatch.setenv(SWITCH, on)
        seen.clear()
        _wave(env, rigs(), 1, 24)
        assert seen == kinds
    monkeypatch.setenv(SWITCH, "1")
    monkeypatch.setattr(M, "_formb_extend_pass", lambda fb: False)     # (a decode round, a recorded graph, a server without partner cards)
    seen.clear()
    env.cur[0] = rigs().host
    _body(env, 2, 0, 8)
    assert seen == [torch.Tensor]


@pytest.mark.parametrize("step", [True, False])
def test_a_tensor_stays_the_callers(monkeypatch, step):
    """The loop over the blocks as everybody else calls it: nothing is taken from the caller, and the pair of the next block's reads is a tuple as before."""
    monkeypatch.setattr(M, "RESIDUAL_STEP", step)
    given = []

    class Block:
        def __init__(self, k):
            self.k = k

        def __call__(self, streams, nxt=None, pre=None):
            given.append((type(streams), type(pre)))
            s = M._taken(streams) + self.k
            return s if nxt is None else (s, (s * 2, None))

    blocks = {str(i): Block(i + 1) for i in range(3)}
    x = torch.ones(2, 3, 4)
    y = M.run_blocks(blocks, range(3), x)
    assert torch.equal(y, x + 6) and torch.equal(x, torch.ones(2, 3, 4))
    assert [g[0] for g in given] == [torch.Tensor] * 3
    if step:
        assert [g[1] for g in given] == [type(None), tuple, tuple]
    given.clear()
    box = [x.clone()]
    assert torch.equal(M.run_blocks(blocks, range(3), box), x + 6) and box == []
    assert [g[0] for g in given] == [list] * 3
    if step:
        assert [g[1] for g in given] == [type(None), list, list]
    assert torch.equal(M.run_blocks(blocks, [], [x]), x) and M.run_blocks(blocks, [], x) is x


@pytest.mark.parametrize("raw, on", [(None, True), ("", True), ("1", True), ("2", True), ("0", False), ("off", False), ("no", False)])
def test_the_switch_is_on_and_can_be_changed_while_the_server_runs(monkeypatch, raw, on):
    from flliper.srt import formhp_pf2b_switches as sw

    monkeypatch.delenv(SWITCH, raising=False)
    if raw is not None:
        monkeypatch.setenv(SWITCH, raw)
    assert M.pass_lowpeak_on() is on
    assert (type(M._handed(torch.zeros(1))) is M._Checked) is (raw == "2")
    assert SWITCH in sw.NAMES
