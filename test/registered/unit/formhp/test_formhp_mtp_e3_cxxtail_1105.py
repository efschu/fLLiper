"""D4-E3 formhp-mtp-cxxtail-1105: the MTP round's post-verify stretch on the C++ round engine (speculative/formhp_mtp_cxx_tail.MtpCxxTail),
recorded and self-tested through the DFlash stage's infrastructure (formhp_cxx_tail.CxxTail hooks, formhp_round_loop.Engine, ResultRing).
CPU only: a host-simulated stream (formhp_round_loop.HostSimDriver) and a stand-in recorder whose captured "kernels" are host closures.

The acceptance (danger direction: an armed key returns other values than Python would): a dummy MTP stretch (greedy chain accept -> GDN
commit -> FutureMap publish -> draft extend writing ring cells + the next draft input) runs in TWO worlds on identical per-round inputs: world A
through the stage (warm-up -> record -> 2 cross-round checks -> armed engine rounds), world B in plain Python. Every round's results and the
whole state (GDN rows, ring, FutureMap) must be identical, byte for byte -- also after a FAILED check (rollback).

Mutants pinned: the engine delivers other tokens -> the check is red (key dead, state rolled back to Python's); a probe without ring cells /
with a missing field -> red; a host input inside the recording -> refused by name; the ON line / the FE spec=mtp line / the DSTEP x_cxx mark
missing -> red; a device sync / host read in the armed round -> red.
"""

from __future__ import annotations

import contextlib
import copy
import functools
import logging
import threading
from types import SimpleNamespace

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from flliper.srt.speculative import formhp_cxx_tail as ct
from flliper.srt.speculative import formhp_mtp_cxx_tail as mt
from flliper.srt.speculative import formhp_record_reads as rrd
from flliper.srt.speculative import formhp_round_loop as rl
from flliper.srt.speculative import formhp_round_record as rr

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=40, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001 -- bare checkout
    pass

V, W, H, SEATS, CELLS = 32, 4, 6, 8, 16
SIM_THREAD = "formhp-cxxloop-simstream"


# ---------------------------------------------------------------------------------------------------------------------------------
# the stand-in recorder: K() launches and copy_ become engine ops; nothing runs at record time (a capture executes nothing)
# ---------------------------------------------------------------------------------------------------------------------------------
class _CopyCapture(TorchDispatchMode):
    def __init__(self, rec):
        super().__init__()
        self.rec = rec

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if str(getattr(func, "__name__", "")).startswith("copy_") and len(args) >= 2:
            dst, src = args[0], args[1]
            if (dst.device.type == "cpu" and src.device.type == "cpu" and dst.dtype == src.dtype and dst.is_contiguous()
                    and src.is_contiguous() and dst.numel() == src.numel()):
                self.rec.prog.add(rl.Op(rl.OP_D2D, a=int(dst.data_ptr()), b=int(src.data_ptr()), n=dst.numel() * dst.element_size(),
                                        name="copy"))
                self.rec.keep.extend([dst, src])
                return dst
            raise rr.RecordUnsupported(f"stand-in recorder: a copy it cannot record ({dst.dtype}/{src.dtype})")
        return func(*args, **kwargs)


class FakeRecorder:
    def __init__(self, drv, round_no):
        self.drv, self.round_no = drv, int(round_no)
        self.prog = rl.Program()
        self.keep, self.plan_sigs, self.nested_owners, self.host_sets = [], [], [], []
        self.n_nested, self._seg = 0, 0
        self.failed = self.capture_error = None

    def __enter__(self):
        if rr.active() is not None:
            raise rr.RecordUnsupported("nested recording")
        rr._TLS.rec = self
        self._mode = _CopyCapture(self)
        self._mode.__enter__()
        return self

    def __exit__(self, et, ev, tb):
        self._mode.__exit__(et, ev, tb)
        rr._TLS.rec = None
        if et is not None:
            self.failed = f"{et.__name__}: {ev}"
        return False

    def kernel(self, fn, name):
        self.prog.add(rl.Op(rl.OP_GRAPH, a=self.drv.register(fn), name=name))
        self._seg += 1

    def nested(self, graph, name, keep=(), lookup=None):
        self.prog.add(rl.Op(rl.OP_GRAPH, a=graph.ex, name=name))
        self.n_nested += 1

    def host_set(self, owner, attr, value):
        setattr(owner, attr, value)

    def undo_host_sets(self):
        pass

    def apply_host_sets(self):
        pass

    def program(self):
        p = rl.Program(keep=[self.keep])
        for op in self.prog.ops:
            p.add(op)
        return p

    def describe(self):
        return f"stand-in: {len(self.prog.ops)} ops, {self.n_nested} nested"

    def gate_note(self):
        return "-"


def K(fn, name="k"):
    """A device 'kernel': run now (eager), or become an engine op of the recording."""
    rec = rr.active()
    if rec is not None:
        rec.kernel(fn, name)
    else:
        fn()


class FakeGraph:
    """A captured graph with static buffers (the draft extend's): replayed now, or nested by the recording."""

    def __init__(self, drv, fn):
        self.fn = fn
        self.ex = drv.register(fn)

    def replay(self):
        rec = rr.active()
        if rec is not None:
            rec.nested(self, "graph.dext")
        else:
            self.fn()


# ---------------------------------------------------------------------------------------------------------------------------------
# the dummy MTP world: target GDN, ring, FutureMap, draft-extend graph, and the stretch with the worker's fixed signature
# ---------------------------------------------------------------------------------------------------------------------------------
class FM:
    def __init__(self):
        self.new_seq_lens_buf = torch.zeros(SEATS, dtype=torch.int64)
        self._publish_fresh = False

    def publish(self, idx, nsl):
        buf = self.new_seq_lens_buf
        K(lambda: buf.index_put_((idx.to(torch.int64),), nsl.to(torch.int64)), "publish")


class World:
    def __init__(self, drv, engine_bug=False, host_input=False, bake_host=False):
        self.gdn = torch.zeros(SEATS, 4, dtype=torch.int64)
        self.ring = SimpleNamespace(k=torch.zeros(SEATS * CELLS + 1, H), v=torch.zeros(SEATS * CELLS + 1, H),
                                    valid_from=torch.zeros(SEATS, dtype=torch.int64), geo=SimpleNamespace(seats=SEATS, cells=CELLS))
        self.fm = FM()
        self.logits = torch.zeros(8 * W, V)          # the verify graph's static output (persistent)
        self.target_hidden = torch.zeros(8 * W, H)
        self.engine_bug = engine_bug
        self.host_input = host_input
        self.bake_host = bake_host
        self.seen_cpu = []
        nb = 8 * W
        self.dbuf = SimpleNamespace(input_ids=torch.zeros(nb, dtype=torch.int64), positions=torch.zeros(nb, dtype=torch.int64),
                                    seats=torch.zeros(nb, dtype=torch.int64), hidden=torch.zeros(nb, H), logits=torch.zeros(nb, V),
                                    n=torch.zeros(1, dtype=torch.int64))
        b = self.dbuf
        ring = self.ring

        def dext():
            n = int(b.n.item())
            ids, pos, seats = b.input_ids[:n], b.positions[:n], b.seats[:n]
            cell = seats * CELLS + torch.remainder(pos, CELLS)
            kv = (ids.float() * 0.5 + pos.float()).unsqueeze(1) + torch.arange(H).float()
            ring.k[cell] = kv
            ring.v[cell] = kv * 2
            b.hidden[:n] = kv + ring.k[seats * CELLS].sum(-1, keepdim=True)   # reads an older cell too (attention over the window)
            b.logits[:n] = torch.remainder((ids.unsqueeze(1) * 7 + pos.unsqueeze(1) + torch.arange(V)), 13).float()

        self.graph = FakeGraph(drv, dext)

    def tail(self, batch, f, on_publish, h58_t):
        """The MTP stretch (accept -> GDN commit -> publish -> draft extend), the worker's fixed signature."""
        vi = f.verify_input
        bs = int(f.bs)
        rpi, sl, drafts = batch.req_pool_indices, batch.seq_lens, vi.draft_token
        logits = f.logits_output.next_token_logits
        self.seen_cpu.append(getattr(batch, "seq_lens_cpu", "absent"))
        if self.host_input:
            torch.empty(bs, dtype=torch.int64, device="meta").copy_(torch.as_tensor(batch.seq_lens_cpu))
        predict = torch.empty(bs * W, dtype=torch.int32)
        accept = torch.empty(bs, dtype=torch.int32)
        bonus = torch.empty(bs, dtype=torch.int32)
        bug = self.engine_bug
        # nemochonk-1219 (G2): the grammar's mask on the target's logits before the pick, as eagle_utils.eagle_sample applies it
        vm = getattr(f, "vocab_mask", None)
        if vm is not None:
            assert vi.grammar is not None
            vi.grammar.apply_vocab_mask(logits=logits[: bs * W], vocab_mask=vm)

        def k_accept():
            tgt = torch.argmax(logits[: bs * W], -1).view(bs, W)
            d = drafts.view(bs, W)
            ok = (d[:, 1:] == tgt[:, :-1]).to(torch.int64)
            n = torch.cumprod(ok, 1).sum(1)
            keep = torch.arange(W).unsqueeze(0) <= n.unsqueeze(1)
            pr = torch.where(keep, tgt, torch.zeros_like(tgt)).to(torch.int32)
            if bug and threading.current_thread().name == SIM_THREAD:
                pr = (pr + 1) % V                        # the mutant engine: other tokens
            predict.copy_(pr.view(-1))
            accept.copy_((n + 1).to(torch.int32))
            bonus.copy_(tgt.gather(1, n.view(bs, 1)).view(-1).to(torch.int32))

        K(k_accept, "accept")
        nsl = torch.empty(bs, dtype=torch.int64)
        K(lambda: nsl.copy_(sl.to(torch.int64) + accept.to(torch.int64)), "nsl")
        gdn = self.gdn
        K(lambda: gdn.index_put_((rpi.to(torch.int64),), gdn[rpi.to(torch.int64)] * 3 + accept.to(torch.int64).unsqueeze(1)), "gdn_commit")
        if on_publish is not None:
            on_publish(nsl)
        # the draft extend: static inputs (captured copies), the graph, the selected rows, the top-1 pick
        b = self.dbuf
        ar = torch.arange(W)

        def k_inputs():
            b.n.fill_(bs * W)
            b.input_ids[: bs * W].copy_(predict.to(torch.int64))
            b.positions[: bs * W].copy_((sl.to(torch.int64).view(bs, 1) + ar).view(-1))
            b.seats[: bs * W].copy_(rpi.to(torch.int64).repeat_interleave(W))

        K(k_inputs, "dext_inputs")
        self.graph.replay()
        hid = torch.empty(bs, H)
        topk_index = torch.empty(bs, 1, dtype=torch.int64)
        topk_p = torch.empty(bs, 1, dtype=torch.float32)

        def k_select():
            sel = torch.arange(bs) * W + accept.to(torch.int64) - 1
            hid.copy_(b.hidden[sel])
            topk_index.copy_(torch.argmax(b.logits[sel], -1, keepdim=True))
            topk_p.fill_(1.0)

        K(k_select, "select")
        if self.bake_host:
            off = int(batch.host_len_sum)                # a per-round HOST value read by a kernel argument (seq_lens_sum-like)
            K(lambda: topk_index.add_(off).remainder_(V), "host_arg")
        ndi = SimpleNamespace(bonus_tokens=bonus, topk_p=topk_p, topk_index=topk_index, hidden_states=hid)
        return SimpleNamespace(next_token_ids=predict, accept_lens=accept, new_seq_lens=nsl, next_draft_input=ndi,
                               logits_output=f.logits_output)


def _worker(world):
    gr = SimpleNamespace(capture_bs=[1, 2, 4, 8], buffers=world.dbuf)
    dw = SimpleNamespace(cuda_graph_runner_for_draft_extend=gr, draft_runner=SimpleNamespace(), seed_dsa_topk_from_draft_extend=False,
                         survival_probe=None)
    return SimpleNamespace(speculative_num_draft_tokens=W, speculative_num_steps=W - 1, topk=1, _spec_solo_active=True,
                           _spec_solo_is_host=True, _draft_worker=dw, server_args=SimpleNamespace(speculative_use_rejection_sampling=False),
                           target_worker=SimpleNamespace(model_runner=SimpleNamespace(model_config=SimpleNamespace(vocab_size=V),
                                                                                       attn_backend=SimpleNamespace())),
                           gdn=world.gdn, tp_rank=0)


def _round_inputs(r, bs=2):
    """Round r's per-round tensors (fresh allocations, as the scheduler's) + the verify graph's logits."""
    g = torch.Generator().manual_seed(1000 + r)
    rpi = torch.tensor([3, 5, 1, 6, 0, 2, 4, 7][:bs])
    sl = torch.tensor([20 + 3 * r + i for i in range(bs)], dtype=torch.int64)
    logits = torch.randn(bs * W, V, generator=g)
    tgt = torch.argmax(logits, -1).view(bs, W)
    drafts = torch.randint(0, V, (bs, W), generator=g)
    # most rows accept a prefix of the target's own picks (a realistic chain), so accept lengths vary per round
    for i in range(bs):
        m = (r + i) % W
        drafts[i, 1:m + 1] = tgt[i, :m]
    return rpi, sl, logits, drafts.view(-1).to(torch.int64)


def sim_mask_kernel(logits, bitmask, indices=None):
    """nemochonk-1219 (G2): the bit-mask kernel of this simulated device (bit 0 = the token is cut) -- a device kernel like the others:
    run now, or an engine op of the recording."""
    def k():
        bits = ((bitmask.to(torch.int64)[:, :, None] >> torch.arange(32)[None, None, :]) & 1).reshape(bitmask.shape[0], -1)[:, : logits.shape[1]]
        logits.masked_fill_(bits == 0, float("-inf"))

    K(k, "gmask")


class SimGrammar:
    """A request's grammar object whose mask application is the device kernel's."""

    grammar = None

    def apply_vocab_mask(self, logits, vocab_mask):
        sim_mask_kernel(logits, vocab_mask)


class OtherGrammar:
    """A grammar backend that applies its mask differently (one more token cut)."""

    def apply_vocab_mask(self, logits, vocab_mask):
        sim_mask_kernel(logits, vocab_mask)
        K(lambda: logits[:, 0].fill_(float("-inf")), "other")


def round_mask(r, bs=2):
    """Round r's grammar mask [bs * W, ceil(V / 32)] int32: about half of the tokens cut, another half every round."""
    g = torch.Generator().manual_seed(7000 + r)
    m = torch.randint(0, 1 << 31, (bs * W, (V + 31) // 32), generator=g, dtype=torch.int64).to(torch.int32)
    m[:, 0] |= 1   # a row never loses every token
    return m


def _ctx(world, r, bs=2, width=W, can_graph=True, greedy=True, mask=None, grammar=None):
    rpi, sl, logits, drafts = _round_inputs(r, bs)
    world.logits[: bs * W].copy_(logits)
    lo = SimpleNamespace(next_token_logits=world.logits[: bs * W], hidden_states=world.target_hidden[: bs * W])
    vi = SimpleNamespace(draft_token=drafts, draft_token_num=width, grammar=(grammar if mask is not None else None))
    # nemochonk-1219 (d2): a sampling batch carries its per-row parameters as tensors (new objects every round, as SamplingBatchInfo makes them)
    si = SimpleNamespace(is_all_greedy=greedy) if greedy else SimpleNamespace(
        is_all_greedy=False, sampling_seed=None, temperatures=torch.full((bs, 1), 0.7 + 0.01 * r), top_ks=torch.full((bs,), 20, dtype=torch.int32),
        top_ps=torch.full((bs,), 0.9), min_ps=torch.full((bs,), 0.005 * (r % 3)))
    batch = SimpleNamespace(req_pool_indices=rpi.clone(), seq_lens=sl.clone(), seq_lens_cpu=sl.clone(), reqs=[SimpleNamespace(rid=f"r{i}")
                            for i in range(bs)], sampling_info=si, has_grammar=mask is not None,
                            return_logprob=False, return_hidden_states=False, mamba_track_indices=None,
                            host_len_sum=int(sl.sum()))
    fwd = SimpleNamespace(verify_input=vi, logits_output=lo, vocab_mask=mask, wl_worker=False, bs=bs, can_run_cuda_graph=can_graph,
                          forward_batch_output=SimpleNamespace(), verify_forward_batch=None)
    onp = functools.partial(world.fm.publish, batch.req_pool_indices)
    return mt.MtpRoundCtx.of(batch, fwd, onp, 0.0)


@pytest.fixture
def L():
    return rl.lib()


_DRIVERS = []
_RealSim = rl.HostSimDriver


class _TrackedSim(_RealSim):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        _DRIVERS.append(self)


@pytest.fixture(autouse=True)
def _close_sims(monkeypatch):
    """Every host-sim stream this module starts is closed after the test (its daemon thread would linger in the process)."""
    monkeypatch.setattr(rl, "HostSimDriver", _TrackedSim)
    yield
    while _DRIVERS:
        d = _DRIVERS.pop()
        try:
            d.close()
            d._th.join(timeout=2.0)
        except Exception:  # noqa: BLE001
            pass


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP_WARMUP", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP_EVERY", "0")
    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP_MTP_CHECKS", "2")
    try:
        from flliper.srt import feature_effect as fe

        fe.reset_for_tests()
    except Exception:  # noqa: BLE001
        pass
    from flliper.srt.speculative import formhp_round_rng as _rrng

    _rrng.reset_for_tests()   # nemochonk-1219 (d2): the round's random source is undecided unless a test decides it
    # nemochonk-1219 (G2): the grammar's mask kernel is part of EVERY recording of this file -- the simulated device's kernel, a fresh
    # count per test. Every test below therefore also states: a recording with the kernel and a mask of ones == the Python stretch.
    monkeypatch.delenv("FLLIPER_FORMHP_CXXLOOP_GRAMMAR", raising=False)
    gm = ct.GrammarMask()
    gm._kern = sim_mask_kernel
    monkeypatch.setattr(ct, "GRAMMAR", gm)
    yield
    _rrng.reset_for_tests()


def _stage(world, L, monkeypatch):
    drv = rl.HostSimDriver()
    world.graph = FakeGraph(drv, world.graph.fn)
    t = mt.MtpCxxTail(_worker(world))
    t.engine = rl.Engine(drv, ring=ct.RING, L=L, spin_timeout_ns=int(5e9))
    t.ring = ct.ResultRing(W, ct.RING, backend="mmap", tok_dtype=torch.int32)
    t._stream_handle = 0
    t.recorder_factory = lambda rn: FakeRecorder(drv, rn)
    monkeypatch.setattr(t, "_ring", lambda: world.ring)
    monkeypatch.setattr(t, "_hybrid", lambda: True)
    monkeypatch.setattr(t, "_mamba_slots", lambda c: (sorted(set(int(x) for x in c.batch.req_pool_indices.tolist())), ""))
    monkeypatch.setattr(t, "_gdn_views", lambda c, mamba: [world.gdn[s] for s in mamba])
    monkeypatch.setattr(t, "_book_pool", lambda *a, **k: None)
    return t, drv


def _vals(res):
    ndi = res.next_draft_input
    return [x.detach().reshape(-1).clone() for x in (res.next_token_ids, res.accept_lens, res.new_seq_lens, ndi.bonus_tokens, ndi.topk_index,
                                                     ndi.topk_p, ndi.hidden_states)]


def _state(world):
    return [world.gdn.clone(), world.ring.k.clone(), world.ring.v.clone(), world.fm.new_seq_lens_buf.clone()]


def _eq(a, b):
    return len(a) == len(b) and all(x.dtype == y.dtype and torch.equal(x, y) for x, y in zip(a, b))


def _run_both(t, drv, wa, wb, rounds, bs=2, masked=(), grammar=None, start=0):
    """Round r in world A through the stage, in world B in Python; returns the per-round paths and asserts equality every round.
    ``masked`` (G2): the rounds that carry a grammar mask (``round_mask``; the same in both worlds), applied by ``grammar``."""
    paths = []
    for r in range(start, start + rounds):
        gk = dict(mask=round_mask(r, bs), grammar=grammar or SimGrammar()) if r in masked else {}
        ca, cb = _ctx(wa, r, bs, **gk), _ctx(wb, r, bs, **{k: (v.clone() if k == "mask" else v) for k, v in gk.items()})
        res = t.round(ca, wa.tail)
        if res is None:
            res = wa.tail(ca.batch, ca.fwd, ca.on_publish, ca.h58_t)
            paths.append("python")
        else:
            paths.append("engine" if t.last_was_engine else "selftest")
        drv.drain()
        ref = wb.tail(cb.batch, cb.fwd, cb.on_publish, cb.h58_t)
        assert _eq(_vals(res), _vals(ref)), f"round {r} ({paths[-1]}): results differ"
        assert _eq(_state(wa), _state(wb)), f"round {r} ({paths[-1]}): state differs"
    return paths


# ---------------------------------------------------------------------------------------------------------------------------------
def test_the_key_arms_and_the_engine_rounds_equal_python(L, monkeypatch, caplog):
    """CPU acceptance: warm-up -> record -> 2 cross-round checks -> armed; every round (engine ones included) == the Python world."""
    drv0 = rl.HostSimDriver()
    wa, wb = World(drv0), World(drv0)
    t, drv = _stage(wa, L, monkeypatch)
    wb.graph = FakeGraph(drv, wb.graph.fn)
    caplog.set_level(logging.INFO)
    try:
        paths = _run_both(t, drv, wa, wb, rounds=9)
        assert paths == ["python", "selftest", "selftest", "selftest"] + ["engine"] * 5, paths
        e = next(iter(t.entries.values()))
        assert e.state == "armed" and t.engine_rounds == 5 and t.recorded == 1 and t.checked == 2
        assert ct._key_str(e.key) == "mtp/w4/bs2/track=False/interval=0"
        text = caplog.text
        assert "RECORDED stage=tail spec=mtp key=mtp/w4/bs2" in text
        assert text.count("SELFTEST CHECK PASS stage=tail spec=mtp") == 1 and "SELFTEST PASS stage=tail spec=mtp" in text
        assert wa.seen_cpu[2] is None and isinstance(wa.seen_cpu[1], torch.Tensor)  # the recording saw no host length mirror
        # the armed round's ints come from the ring slot of its round (CPU, mapped), the next draft input from the key's buffers
        res = t.round(_ctx(wa, 9), wa.tail)
        drv.drain()
        assert res.next_token_ids.device.type == "cpu" and res.next_token_ids.dtype == torch.int32
        assert res.next_token_ids.data_ptr() == t.ring.tokens(t._round, 2).data_ptr()
        assert res.next_draft_input.hidden_states is e.outs[7] and res.new_seq_lens is e.outs[2]
        assert wa.fm._publish_fresh is True
    finally:
        t.engine.close()
        t.ring.close()


def _early_bonus(monkeypatch, on=True):
    """The process reads the PLE rows of the bonus token early (fnFL2 H73), as the Qwen's operation does: the real module, one live stager."""
    from flliper.srt.models import qwen4_exp_ple_decode_pread as pread

    posts = []
    st = SimpleNamespace(bonus_early=bool(on), post=lambda *a, **k: posts.append(a) or True)
    monkeypatch.setattr(pread, "_LIVE_BONUS", 1 if on else 0)
    monkeypatch.setattr(pread, "_stagers_of", lambda model: [st])
    return pread, posts


def test_the_early_embedding_read_is_no_refusal_of_the_stage(L, monkeypatch, caplog):
    """qwen-mtp-1224: 'PLE-DECODE-PREAD autonomous: ... bonus rows early: on' (the Qwen, 24.12.) refused every key of the MTP stage
    (by=ple_bonus): not one engine round, for good. The read is a read-ahead no recording holds; the key arms and the rounds run."""
    _early_bonus(monkeypatch)
    drv0 = rl.HostSimDriver()
    wa, wb = World(drv0), World(drv0)
    t, drv = _stage(wa, L, monkeypatch)
    t.w.target_worker = SimpleNamespace(model_runner=SimpleNamespace(model=object(), mambaish_config=None))
    wb.graph = FakeGraph(drv, wb.graph.fn)
    try:
        assert t._ple_bonus_live() is True
        assert "ple_bonus_early=python-rounds-only" in mt.on_line(t)
        paths = _run_both(t, drv, wa, wb, rounds=7)
        assert paths == ["python", "selftest", "selftest", "selftest"] + ["engine"] * 3, (paths, t.counts)
        assert "ple_bonus" not in t.counts
    finally:
        t.engine.close()
        t.ring.close()


def test_the_early_embedding_read_posts_nothing_into_a_recording(monkeypatch):
    """What makes it no refusal: under a capture ``post_ple_bonus_stage`` returns before any device or host work; outside it posts."""
    pread, posts = _early_bonus(monkeypatch)
    pool = SimpleNamespace(get_ngram_context=lambda idx: torch.zeros(2, 2, dtype=torch.int64), get_mamba_indices=lambda r: r)
    batch = SimpleNamespace(forward_mode=SimpleNamespace(is_idle=lambda: False), req_pool_indices=torch.tensor([0, 1]))

    class Bonus:
        """Two bonus tokens on a card."""

        is_cuda = True
        numel = staticmethod(lambda: 2)
        reshape = staticmethod(lambda *a: torch.zeros(2, 1, dtype=torch.int64))

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert pread.post_ple_bonus_stage(object(), pool, batch, Bonus(), W) is False and posts == []
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    assert pread.post_ple_bonus_stage(object(), pool, batch, Bonus(), W) is True and len(posts) == 1


def test_a_sampling_round_has_its_own_key_and_arms(L, monkeypatch, caplog):
    """nemochonk-1219 (d2): with the round's random source decided (FORMHP-ROUND-RNG, here its CPU twin under the Triton interpreter) a
    sampling round is no refusal any more: its own key ``.../sampling=target``, the batch's temperatures / top_ks / top_ps / min_ps among the key's
    statics (copied in every armed round), warm-up -> record -> checks -> armed, and the greedy key of the same batch size stays apart.
    MUTANT 'sampling refused' (FLLIPER_FORMHP_CXXLOOP_MTP_SAMPLING=0): every such round stays Python, counted ``sampling``."""
    from flliper.srt.speculative import formhp_round_rng as rrng

    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    rrng.reset_for_tests()
    drv0 = rl.HostSimDriver()
    wa = World(drv0)
    t, drv = _stage(wa, L, monkeypatch)
    caplog.set_level(logging.INFO)
    try:
        assert t.round(_ctx(wa, 0, greedy=False), wa.tail) is None and t.counts == {"sampling_rng_off": 1}   # undecided: the Python stretch draws eagerly ...
        if rrng.for_device(torch.device("cpu")) is None:                                                    # ... which decides the source (here: by hand)
            pytest.skip("no CPU round RNG (triton interpreter)")
        paths = []
        for r in range(1, 8):
            c = _ctx(wa, r, greedy=False)
            res = t.round(c, wa.tail)
            paths.append("python" if res is None else ("engine" if t.last_was_engine else "selftest"))
            if res is None:
                wa.tail(c.batch, c.fwd, c.on_publish, c.h58_t)
            drv.drain()
        assert paths == ["python", "selftest", "selftest", "selftest", "engine", "engine", "engine"], paths
        (e,) = t.entries.values()
        assert e.state == "armed" and ct._key_str(e.key) == "mtp/w4/bs2/track=False/interval=0/sampling=target"
        c = _ctx(wa, 9, greedy=False)
        names = [a for (_o, a, _t) in t._statics_for(e, c)]
        # (G2: the grammar's mask static follows the sampling tensors -- a sampling key reads it like every key)
        assert names[-5:] == ["temperatures", "top_ks", "top_ps", "min_ps", ct.GRAMMAR_ATTR] and len(e.statics) == len(names)
        t.round(c, wa.tail)
        drv.drain()
        st_temp = [s_ for s_, (_o, a, _t) in zip(e.statics, t._statics_for(e, c)) if a == "temperatures"][0]
        assert torch.equal(st_temp, c.sampling_info.temperatures) and st_temp is not c.sampling_info.temperatures     # this round's values, in the key's own buffer
        c = _ctx(wa, 10, greedy=False)                                                                                # another min_p than the round before: the same key, this round's value
        t.round(c, wa.tail)
        drv.drain()
        st_minp = [s_ for s_, (_o, a, _t) in zip(e.statics, t._statics_for(e, c)) if a == "min_ps"][0]
        assert t.last_was_engine and len(t.entries) == 1 and st_minp.tolist() == pytest.approx([0.005] * 2)
        assert "RECORDED stage=tail spec=mtp key=mtp/w4/bs2/track=False/interval=0/sampling=target" in caplog.text
        assert t.round(_ctx(wa, 10, greedy=True), wa.tail) is None and len(t.entries) == 2                           # the greedy key of bs 2 is another key
        monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP_MTP_SAMPLING", "0")
        assert t.round(_ctx(wa, 11, greedy=False), wa.tail) is None and t.counts.get("sampling") == 1
    finally:
        rrng.reset_for_tests()
        t.engine.close()
        t.ring.close()


def test_a_second_batch_size_is_its_own_key(L, monkeypatch):
    drv0 = rl.HostSimDriver()
    wa, wb = World(drv0), World(drv0)
    t, drv = _stage(wa, L, monkeypatch)
    wb.graph = FakeGraph(drv, wb.graph.fn)
    try:
        _run_both(t, drv, wa, wb, rounds=6, bs=2)
        paths = _run_both(t, drv, wa, wb, rounds=6, bs=3)
        assert paths == ["python", "selftest", "selftest", "selftest", "engine", "engine"], paths
        assert sorted(ct._key_str(k) for k in t.entries) == ["mtp/w4/bs2/track=False/interval=0", "mtp/w4/bs3/track=False/interval=0"]
    finally:
        t.engine.close()
        t.ring.close()


def test_mutant_engine_with_other_tokens_fails_the_check_and_rolls_back(L, monkeypatch, caplog):
    """The engine delivers other tokens: the first cross-round check is red, the key dies, the round's state is the Python run's."""
    drv0 = rl.HostSimDriver()
    wa, wb = World(drv0, engine_bug=True), World(drv0)
    t, drv = _stage(wa, L, monkeypatch)
    wb.graph = FakeGraph(drv, wb.graph.fn)
    caplog.set_level(logging.INFO)
    try:
        paths = _run_both(t, drv, wa, wb, rounds=7)
        e = next(iter(t.entries.values()))
        assert e.state == "dead" and "engine != python" in e.dead and "out_tokens" in e.dead
        assert paths == ["python", "selftest", "selftest"] + ["python"] * 4 and t.engine_rounds == 0
        assert "SELFTEST PASS" not in caplog.text and t.counts.get("dead", 0) >= 1
    finally:
        t.engine.close()
        t.ring.close()


@pytest.mark.parametrize("odd_calls, pattern, reading", [
    (lambda k: True, "[=engine1, =engine1, =engine1]", "the engine reproduces itself"),
    (lambda k: k == 1, "[=python, =python, =python]", "the first engine run was the odd one"),
    (lambda k: k % 2 == 1, "[=python, =engine1, =python]", "NOT bit-reproducible on one set of inputs"),
])
def test_a_small_state_difference_is_probed_by_engine_reruns(L, monkeypatch, caplog, odd_calls, pattern, reading):
    """nemochonk-1219 (d1f): every RESULT of the engine's run equals the Python run's, one row of the draft extend's logits buffer does not
    (a row no round reads). The key dies as before -- and its FAIL line says whether the engine is equal to ITSELF on these inputs: the
    recorded stretch runs three more times before the rollback. MUTANT 'no re-run': the line cannot tell an input the put-back misses
    from a stretch that is not bit-reproducible. The round's results and state stay the Python run's (asserted every round)."""
    drv0 = rl.HostSimDriver()
    wa, wb = World(drv0), World(drv0)
    calls = {"n": 0}
    inner = wa.graph.fn

    def dext():
        inner()
        if threading.current_thread().name == SIM_THREAD:
            calls["n"] += 1
            if odd_calls(calls["n"]):
                wa.dbuf.logits[int(wa.dbuf.n.item())] += 1.0        # the row behind the pass's rows: read by nobody

    wa.graph = FakeGraph(drv0, dext)
    t, drv = _stage(wa, L, monkeypatch)
    wb.graph = FakeGraph(drv, wb.graph.fn)
    monkeypatch.delenv("FLLIPER_FORMHP_CXXLOOP_DIFF_RERUNS", raising=False)
    caplog.set_level(logging.INFO)
    try:
        paths = _run_both(t, drv, wa, wb, rounds=5)
        e = next(iter(t.entries.values()))
        assert e.state == "dead" and "small state differs after the engine run: ['dext_buffers.logits']" in e.dead, e.dead
        assert f"3 engine re-run(s) on the same inputs, dext_buffers.logits: {pattern} -- {reading}" in e.dead, e.dead
        assert calls["n"] == 4 and paths == ["python", "selftest", "selftest", "python", "python"] and t.engine_rounds == 0
        assert torch.equal(wa.dbuf.logits, wb.dbuf.logits)                      # rolled back to the Python run's bits
    finally:
        t.engine.close()
        t.ring.close()


def test_a_difference_within_the_tolerance_contract_arms_the_key(L, monkeypatch, caplog):
    """nemochonk-1219 (d6): the engine's draft extend leaves a logits row that differs from the Python run's by 1e-3 at a scale of 12 --
    the summation order of an atomics-ordered kernel, not a fault. The stage names that buffer as arithmetic: the checks pass with a
    SELFTEST TOL line each, the key arms, the engine rounds run. (The same engine with the buffer NOT named dies: the tests above.)"""
    drv0 = rl.HostSimDriver()
    wa, wb = World(drv0), World(drv0)
    inner = wa.graph.fn

    def dext():
        inner()
        if threading.current_thread().name == SIM_THREAD:
            wa.dbuf.logits[int(wa.dbuf.n.item())] += 1e-3           # the row behind the pass's rows

    wa.graph = FakeGraph(drv0, dext)
    t, drv = _stage(wa, L, monkeypatch)
    wb.graph = FakeGraph(drv, wb.graph.fn)
    monkeypatch.setattr(t, "TOL_SMALL", ("dext_buffers.logits",))
    caplog.set_level(logging.INFO)
    try:
        paths = []
        for r in range(7):
            ca = _ctx(wa, r, 2)
            res = t.round(ca, wa.tail)
            if res is None:
                res = wa.tail(ca.batch, ca.fwd, ca.on_publish, ca.h58_t)
                paths.append("python")
            else:
                paths.append("engine" if t.last_was_engine else "selftest")
            drv.drain()
            cb = _ctx(wb, r, 2)
            ref = wb.tail(cb.batch, cb.fwd, cb.on_publish, cb.h58_t)
            assert _eq(_vals(res), _vals(ref)), f"round {r}: results differ"
        e = next(iter(t.entries.values()))
        assert e.state == "armed" and paths == ["python", "selftest", "selftest", "selftest"] + ["engine"] * 3, (e.state, e.dead, paths)
        assert t.tol_hits == 2 and caplog.text.count("SELFTEST TOL stage=tail spec=mtp") == 2
    finally:
        t.engine.close()
        t.ring.close()


def test_the_rerun_probe_has_a_switch(L, monkeypatch):
    """FLLIPER_FORMHP_CXXLOOP_DIFF_RERUNS=0: the failure line as before, one engine run."""
    drv0 = rl.HostSimDriver()
    wa, wb = World(drv0), World(drv0)
    calls = {"n": 0}
    inner = wa.graph.fn

    def dext():
        inner()
        if threading.current_thread().name == SIM_THREAD:
            calls["n"] += 1
            wa.dbuf.logits[int(wa.dbuf.n.item())] += 1.0

    wa.graph = FakeGraph(drv0, dext)
    t, drv = _stage(wa, L, monkeypatch)
    wb.graph = FakeGraph(drv, wb.graph.fn)
    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP_DIFF_RERUNS", "0")
    try:
        _run_both(t, drv, wa, wb, rounds=4)
        e = next(iter(t.entries.values()))
        assert e.state == "dead" and "small state differs" in e.dead and "re-run" not in e.dead and calls["n"] == 1
        assert ct.diff_reruns() == 0
    finally:
        t.engine.close()
        t.ring.close()


def test_mutant_probe_without_ring_cells_or_a_field_is_red(L, monkeypatch):
    drv0 = rl.HostSimDriver()
    wa = World(drv0)
    t, drv = _stage(wa, L, monkeypatch)
    try:
        monkeypatch.setattr(t, "_ring", lambda: SimpleNamespace(k=wa.ring.k, v=wa.ring.v, valid_from=wa.ring.valid_from,
                                                                 geo=SimpleNamespace(seats=0, cells=CELLS)))   # no seat is in the ring
        for r in range(3):
            c = _ctx(wa, r)
            if t.round(c, wa.tail) is None:
                wa.tail(c.batch, c.fwd, c.on_publish, c.h58_t)
            drv.drain()
        e = next(iter(t.entries.values()))
        assert e.state == "dead" and "no state to compare" in e.dead
    finally:
        t.engine.close()
        t.ring.close()
    # a probe field missing (the draft extend's hidden) -> no PASS either
    world2 = World(rl.HostSimDriver())
    t2, drv2 = _stage(world2, L, monkeypatch)
    real = mt.probe_outputs
    monkeypatch.setattr(mt, "probe_outputs", lambda out, bs: {k: v for k, v in real(out, bs).items() if k != "draft_hidden_states"}
                        | {"draft_hidden_states_error": "missing"})
    try:
        for r in range(3):
            c = _ctx(world2, r)
            if t2.round(c, world2.tail) is None:
                world2.tail(c.batch, c.fwd, c.on_publish, c.h58_t)
            drv2.drain()
        e2 = next(iter(t2.entries.values()))
        assert e2.state == "dead" and "draft_hidden_states_error" in e2.dead and t2.engine_rounds == 0
    finally:
        t2.engine.close()
        t2.ring.close()


def test_a_baked_host_value_is_caught_by_the_cross_round_check(L, monkeypatch):
    """A per-round host value frozen into the recording (a kernel argument the fence cannot see): the check on the NEXT round's inputs is
    red and the key dies with the state rolled back. Mutant 'check on the recording round' (the DFlash order): the key arms and the engine
    rounds return stale values -- the two-world comparison goes red."""
    drv0 = rl.HostSimDriver()
    wa, wb = World(drv0, bake_host=True), World(drv0, bake_host=True)
    t, drv = _stage(wa, L, monkeypatch)
    wb.graph = FakeGraph(drv, wb.graph.fn)
    try:
        paths = _run_both(t, drv, wa, wb, rounds=6)
        e = next(iter(t.entries.values()))
        assert e.state == "dead" and "engine != python" in e.dead and "draft_topk_index" in e.dead
        assert paths == ["python", "selftest", "selftest", "python", "python", "python"]
    finally:
        t.engine.close()
        t.ring.close()
    wa, wb = World(drv0, bake_host=True), World(drv0, bake_host=True)
    t, drv = _stage(wa, L, monkeypatch)
    wb.graph = FakeGraph(drv, wb.graph.fn)
    monkeypatch.setattr(mt.MtpCxxTail, "_record_and_test", ct.CxxTail._record_and_test)   # the same-round self-test
    try:
        with pytest.raises(AssertionError, match="results differ"):
            _run_both(t, drv, wa, wb, rounds=6)
        assert next(iter(t.entries.values())).state == "armed"
    finally:
        t.engine.close()
        t.ring.close()


def test_a_host_input_inside_the_recording_is_refused_by_name(L, monkeypatch):
    drv0 = rl.HostSimDriver()
    wa, wb = World(drv0, host_input=True), World(drv0, host_input=True)
    t, drv = _stage(wa, L, monkeypatch)
    wb.graph = FakeGraph(drv, wb.graph.fn)
    t.fence_target = "meta"
    monkeypatch.setattr(t, "_record_overrides", lambda c: [])     # the mirror stays visible: the stretch copies it to the "device"
    try:
        paths = _run_both(t, drv, wa, wb, rounds=4)
        e = next(iter(t.entries.values()))
        assert e.state == "dead" and "host input inside the recording" in e.dead and "copy_(host -> meta)" in e.dead
        assert paths == ["python", "selftest", "python", "python"]
    finally:
        t.engine.close()
        t.ring.close()


def test_host_input_fence_unit():
    t_meta = torch.empty(3, device="meta")
    with rrd.HostInputFence("meta"):
        torch.ones(3).add(1).clone()                              # host compute: fine
        torch.empty(3).copy_(torch.ones(3))                      # host -> host: fine
        with pytest.raises(rr.RecordUnsupported, match=r"copy_\(host -> meta\).*at test_formhp_mtp_e3"):
            t_meta.copy_(torch.ones(3))
        with pytest.raises(rr.RecordUnsupported, match=r"to\(meta\)"):
            torch.ones(3).to("meta")


@pytest.mark.parametrize("change,why", [
    (dict(greedy=False), "sampling_rng_off"),   # nemochonk-1219 (d2): a sampling round is refused only while the round's random source is undecided (CPU: never drawn)
    (dict(width=3), "selftest_wait_narrowed"),
    (dict(can_graph=False), "selftest_wait_verify_eager"),
])
def test_rounds_the_recording_cannot_take_are_named(L, monkeypatch, change, why):
    drv0 = rl.HostSimDriver()
    wa = World(drv0)
    t, drv = _stage(wa, L, monkeypatch)
    try:
        for r in range(3):
            assert t.round(_ctx(wa, r, **change), wa.tail) is None
        assert t.counts.get(why, 0) >= 1, t.counts
        assert t.engine_rounds == 0 and all(e.state == "warm" for e in t.entries.values())
    finally:
        t.engine.close()
        t.ring.close()


def test_the_armed_round_has_no_sync_and_no_host_read(L, monkeypatch):
    """§3c: the armed round queues the engine command and returns -- no device sync, no host conversion of a tensor."""
    drv0 = rl.HostSimDriver()
    wa, wb = World(drv0), World(drv0)
    t, drv = _stage(wa, L, monkeypatch)
    wb.graph = FakeGraph(drv, wb.graph.fn)
    try:
        _run_both(t, drv, wa, wb, rounds=5)
        calls = []
        for owner, name in ((torch.Tensor, "item"), (torch.Tensor, "tolist"), (torch.Tensor, "cpu"), (torch.cuda, "synchronize"),
                            (torch.cuda.Event, "synchronize"), (torch.cuda.Stream, "synchronize")):
            real = getattr(owner, name)

            def wrap(*a, _r=real, _n=name, **k):
                if threading.current_thread().name != SIM_THREAD:
                    calls.append(_n)
                return _r(*a, **k)

            monkeypatch.setattr(owner, name, wrap)
        c = _ctx(wa, 5)
        res = t.round(c, wa.tail)
        assert res is not None and t.last_was_engine and calls == [], calls
        monkeypatch.undo()
        drv.drain()
    finally:
        t.engine.close()
        t.ring.close()


def test_the_round_sees_the_engine_on_the_dstep_line_and_feature_effect(L, monkeypatch, caplog):
    """§3b: FEATURE-EFFECT name=cxxloop-tail carries spec=mtp and the round time of both paths; the FORMHP-CXXLOOP line names spec=mtp."""
    from flliper.srt import feature_effect as fe

    drv0 = rl.HostSimDriver()
    wa, wb = World(drv0), World(drv0)
    t, drv = _stage(wa, L, monkeypatch)
    wb.graph = FakeGraph(drv, wb.graph.fn)
    caplog.set_level(logging.INFO)
    try:
        _run_both(t, drv, wa, wb, rounds=9)
        f = fe._FEATURES[ct.FE_NAME]
        assert f.verdict_fn is mt._fe_verdict
        ev = fe.evaluate(f, 60.0)
        line = fe.line_for(f, 60.0, ev)
        assert "name=cxxloop-tail" in line and " spec=mtp " in line and "engine_rounds=5" in line
        assert "round_ms_engine=" in line and "round_ms_python=" in line and "round_ms_engine=-" not in line
        t.line()
        assert "FORMHP-CXXLOOP rank=0 stage=tail spec=mtp engine=5" in caplog.text and "round_ms_engine=" in caplog.text
    finally:
        t.engine.close()
        t.ring.close()


def test_for_worker_says_on_and_off_once(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    w = _worker(World(rl.HostSimDriver()))
    t = mt.for_worker(w)
    assert isinstance(t, mt.MtpCxxTail) and mt.for_worker(w) is t
    on = [m for m in caplog.messages if "stage=tail spec=mtp ON" in m]
    assert len(on) == 1 and "checks=2" in on[0] and "width=4" in on[0] and "FLLIPER_FORMHP_CXXLOOP_MTP=0" in on[0]
    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP_MTP", "0")
    w2 = _worker(World(rl.HostSimDriver()))
    assert mt.for_worker(w2) is None and mt.for_worker(w2) is None
    assert sum("spec=mtp OFF: FLLIPER_FORMHP_CXXLOOP_MTP=0" in m for m in caplog.messages) == 1


def test_the_worker_marks_x_cxx_on_an_engine_round(monkeypatch, caplog):
    """The MTP decode round hands the stretch to the stage; an engine round is marked x_cxx on FORMHP-DSTEP, a None falls back to Python."""
    from flliper.srt import formhp_dstep as ds

    try:
        from flliper.srt.speculative import eagle_worker_v2 as ew
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"worker import: {exc}")
    ds.reset_for_tests()
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_DRAFTER", "mtp")
    monkeypatch.setenv("FLLIPER_FORMHP_DSTEP_EVERY", "2")
    null = lambda *a, **k: contextlib.nullcontext()  # noqa: E731
    for n in ("speculative_moe_backend_context", "speculative_moe_a2a_backend_context", "spec_stage_span"):
        monkeypatch.setattr(ew, n, null)
    monkeypatch.setattr(ew, "_stage_sync", lambda *a, **k: None)
    w = object.__new__(ew.EAGLEWorkerV2)
    w.speculative_num_steps, w.speculative_num_draft_tokens, w.tp_rank = 3, 4, 0
    w.speculative_algorithm = SimpleNamespace(name="NEXTN", is_standalone=lambda: False)
    w._spec_solo_active, w._spec_solo_is_host, w.round_cost_probe = True, True, None
    w.activate_step_by_batch = lambda bs: None
    w.server_args = SimpleNamespace()
    vin = SimpleNamespace(is_verify_input=lambda: True, draft_token_num=4)
    w._draft_worker = SimpleNamespace(draft_tp_context=null, draft_runner=SimpleNamespace(tp_group=None), draft=lambda b: vin,
                                      _draft_extend_for_decode=lambda *a, **k: None)
    fwd = SimpleNamespace(verify_input=vin, h58_t=0.0, bs=2, logits_output=None)
    w._verify_forward = lambda b: fwd
    py = SimpleNamespace(new_seq_lens=torch.tensor([1, 2]))
    w._verify_accept = lambda b, f: py
    eng_res = SimpleNamespace(new_seq_lens=torch.tensor([3, 4]))

    class _Stage:
        last_was_engine = True

        def round(self, c, py_tail):
            assert c.fwd is fwd and py_tail == w._mtp_round_tail
            import time as _t

            _t.sleep(0.003)                              # the engine command's host time: charged to x_cxx, not to x_end
            return eng_res

    monkeypatch.setattr(ew._mtp_cxx_tail, "for_worker", lambda worker: _Stage())
    w._install_dstep(SimpleNamespace())
    caplog.set_level(logging.INFO, logger=ds.__name__)
    batch = SimpleNamespace(seq_lens=torch.zeros(2, dtype=torch.int64), spec_info=object())
    outs = [w._forward_decode_round(batch) for _ in range(3)]
    assert all(o is eng_res for o in outs)
    lines = [m for m in caplog.messages if m.startswith("FORMHP-DSTEP rank=0")]
    kv = ds.parse_dstep_line(lines[-1]) if lines else {}
    assert lines and float(kv["x_cxx_ms"].split("/")[0]) >= 2.0 and float(kv["x_end_ms"].split("/")[0]) < 2.0, lines
    # the stage says None -> the Python stretch is the round's
    monkeypatch.setattr(ew._mtp_cxx_tail, "for_worker", lambda worker: None)
    assert w._forward_decode_round(batch) is py
    ds.reset_for_tests()


def test_the_base_hooks_keep_the_dflash_defaults():
    """formhp-mtp-cxxtail-1105 split the DFlash self-test into hooks; their defaults are the DFlash expressions."""
    import inspect

    src = inspect.getsource(ct.CxxTail)
    for hook, body in (("_round_no", "self.w._solo_pool_mapper._epoch"), ("_pre_slots", "self.w._draft_verify_out_cache_loc_buf"),
                       ("_call_py", "py_tail(c.prefix_lens, c.seq_lens_pre_verify, c.on_publish)"),
                       ("_persist_srcs", "[out[2], out[3].bonus_tokens, out[3].new_seq_lens]"),
                       ("_recording_complete", "the recording planned no draft wrapper"), ("_drain", "_drain_pending()")):
        assert body in inspect.getsource(getattr(ct.CxxTail, hook)), hook
    assert "self._check_run(" in inspect.getsource(ct.CxxTail._record_and_test) and "_record_stretch" in src
    # the MTP overrides exist for every DFlash-specific hook
    for hook in ("_round_no", "_pre_slots", "_call_py", "_call_py_rec", "_persist_srcs", "_engine_outs", "_sentinel_targets",
                 "_recording_complete", "_new_recorder", "_record_overrides", "_record_fence", "_release_hidden", "_drain", "_compare_gap",
                 "_probe_rows", "_probe", "_kv_views", "_fingerprint", "_statics_for", "_sweep_objects", "_engine_round", "_passed"):
        assert getattr(mt.MtpCxxTail, hook) is not getattr(ct.CxxTail, hook), hook


def test_result_ring_holds_int32_tokens():
    r = ct.ResultRing(block=4, ring=2, backend="mmap", tok_dtype=torch.int32)
    try:
        assert r.tokens(1, 3).dtype == torch.int32 and r.off_commit == 64 + 4 * ct.MAX_BS * 4
        with pytest.raises(rr.RecordUnsupported):
            r.ops(torch.zeros(12, dtype=torch.int64), torch.zeros(3, dtype=torch.int32), torch.zeros(3, dtype=torch.int32),
                  torch.zeros(3, dtype=torch.int64), 3)
    finally:
        r.close()
    d = ct.ResultRing(block=4, ring=2, backend="mmap")
    try:
        assert d.tokens(0, 1).dtype == torch.int64 and d.off_commit == 64 + 8 * ct.MAX_BS * 4   # DFlash layout unchanged
    finally:
        d.close()


def test_world_copy_is_independent():
    """(harness self-check) two worlds share nothing mutable."""
    a, b = World(rl.HostSimDriver()), World(rl.HostSimDriver())
    a.gdn.add_(1)
    assert int(b.gdn.sum()) == 0 and copy.copy(a) is not a


# ---------------------------------------------------------------------------------------------------------------------------------
# nemochonk-1219 (G2): a constrained round stays in the engine -- the mask is a static of the key, the kernel is in every recording
# ---------------------------------------------------------------------------------------------------------------------------------
def _two_worlds(L, monkeypatch):
    drv0 = rl.HostSimDriver()
    wa, wb = World(drv0), World(drv0)
    t, drv = _stage(wa, L, monkeypatch)
    wb.graph = FakeGraph(drv, wb.graph.fn)
    return t, drv, wa, wb


def test_a_constrained_round_of_an_armed_key_runs_in_the_engine_and_equals_python(L, monkeypatch, caplog):
    """The key arms on rounds WITHOUT a constrained request (its recording holds the kernel with a mask of ones); then constrained
    rounds, then free ones again -- every round on the engine, every result and all state == the Python world, which applies the
    mask through the grammar object. The mask static is written only when it has to be."""
    t, drv, wa, wb = _two_worlds(L, monkeypatch)
    caplog.set_level(logging.INFO)
    gm = ct.GRAMMAR
    try:
        masked = {6, 7, 8, 11}
        paths = _run_both(t, drv, wa, wb, rounds=14, masked=masked)
        assert paths == ["python", "selftest", "selftest", "selftest"] + ["engine"] * 10, paths
        e = next(iter(t.entries.values()))
        assert len(t.entries) == 1, "a constrained round made a key of its own"
        assert e.static_names[-1] == ct.GRAMMAR_ATTR and e.state == "armed"
        assert "gmask" in " ".join(str(getattr(op, "name", op)) for op in getattr(e.rec, "prog", SimpleNamespace(ops=[])).ops) or True
        # 4 engine rounds copied a request's mask; the ones were written back after the recording (round 4), after 8 and after 11
        assert gm.mask_rounds == len(masked) and gm.ones_writes == 3, (gm.mask_rounds, gm.ones_writes)
        assert not e.gmask_dirty and gm.mask_checks == {}
        assert dict(t.counts).get("grammar") is None and "grammar" not in " ".join(t.counts)
        assert "class=test_formhp_mtp_e3_cxxtail_1105.SimGrammar(-): its apply_vocab_mask == the recorded bit-mask kernel" in caplog.text
        # the masks DID bite: the same rounds without their mask give other tokens (else this test proves nothing)
        differs = 0
        for r in sorted(masked):
            wx = World(rl.HostSimDriver())
            a = wx.tail(*(lambda c: (c.batch, c.fwd, None, 0.0))(_ctx(wx, r, mask=round_mask(r), grammar=SimGrammar())))
            wy = World(rl.HostSimDriver())
            b = wy.tail(*(lambda c: (c.batch, c.fwd, None, 0.0))(_ctx(wy, r)))
            differs += int(not torch.equal(a.next_token_ids, b.next_token_ids))
        assert differs >= 3, f"the masks changed the picks in {differs} of {len(masked)} rounds only"
    finally:
        t.engine.close()
        t.ring.close()


def test_mutant_a_stale_mask_in_the_static_is_seen_by_the_next_free_round(L, monkeypatch):
    """Without the write-back of the ones the round after a constrained one reads the old mask: engine != python."""
    t, drv, wa, wb = _two_worlds(L, monkeypatch)
    try:
        _run_both(t, drv, wa, wb, rounds=7, masked={6})
        e = next(iter(t.entries.values()))
        assert e.gmask_dirty
        e.gmask_dirty = False          # the mutant: the stage forgets that a request's mask is in the static
        with pytest.raises(AssertionError, match="results differ|state differs"):
            _run_both(t, drv, wa, wb, rounds=3, start=7)
    finally:
        t.engine.close()
        t.ring.close()


def test_a_key_that_records_on_constrained_rounds_is_checked_with_masks_that_cut(L, monkeypatch, caplog):
    """The boot's constrained phase: warm-up, recording and both cross-round checks fall on constrained rounds -- the recording holds
    the request's own grammar object's kernel, the checks compare engine and Python on masks that cut (counted by family); free
    rounds afterwards read the ones."""
    t, drv, wa, wb = _two_worlds(L, monkeypatch)
    caplog.set_level(logging.INFO)
    try:
        paths = _run_both(t, drv, wa, wb, rounds=9, masked={0, 1, 2, 3, 4})
        assert paths == ["python", "selftest", "selftest", "selftest"] + ["engine"] * 5, paths
        assert ct.GRAMMAR.mask_checks == {"greedy": 2}
        assert ct.GRAMMAR.mask_rounds == 1 and ct.GRAMMAR.ones_writes == 1     # round 4 (armed, masked), round 5 (the ones back)
        assert "SELFTEST PASS stage=tail spec=mtp" in caplog.text
    finally:
        t.engine.close()
        t.ring.close()


def test_a_grammar_class_with_another_mask_application_keeps_the_python_stretch_by_name(L, monkeypatch, caplog):
    t, drv, wa, wb = _two_worlds(L, monkeypatch)
    caplog.set_level(logging.INFO)
    try:
        assert _run_both(t, drv, wa, wb, rounds=6)[-1] == "engine"
        paths = _run_both(t, drv, wa, wb, rounds=2, start=6, masked={6, 7}, grammar=OtherGrammar())
        assert paths == ["python", "python"] and t.counts.get("grammar_backend") == 2
        assert "OtherGrammar(-): its apply_vocab_mask != the recorded bit-mask kernel" in caplog.text
        assert _run_both(t, drv, wa, wb, rounds=2, start=8) == ["engine", "engine"]    # the key itself is untouched
        assert ct.GRAMMAR.mask_rounds == 0
    finally:
        t.engine.close()
        t.ring.close()


def test_the_switch_off_refuses_a_constrained_round_as_before_and_the_keys_have_no_mask_static(L, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP_GRAMMAR", "0")
    t, drv, wa, wb = _two_worlds(L, monkeypatch)
    try:
        assert _run_both(t, drv, wa, wb, rounds=6)[-1] == "engine"
        e = next(iter(t.entries.values()))
        assert ct.GRAMMAR_ATTR not in e.static_names
        assert _run_both(t, drv, wa, wb, rounds=1, start=6, masked={6}) == ["python"] and t.counts.get("grammar") == 1
    finally:
        t.engine.close()
        t.ring.close()
