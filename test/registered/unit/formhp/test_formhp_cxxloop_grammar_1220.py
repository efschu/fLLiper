"""nemochonk-1219 (G2): a constrained round stays in the round engine -- the grammar's logit mask is a STATIC of every key of the tail
stage and the bit-mask kernel is part of every recording (formhp_cxx_tail.GrammarMask, formhp_mtp_cxx_tail.MtpCxxTail).

CPU, no engine, no recording: what is checked here is the stage's HOST logic around the mask --
  * the gate: which rounds are taken and the NAMED reason of every refusal (switch, no kernel, a mask that is no device bit mask of the
    logits' rows, no grammar object, a grammar class whose mask application is not the recorded kernel's -- probed with random logits,
    once per class);
  * the static item: the round's mask, or the ones of its shape; none with the switch off;
  * the copy rule: a clean mask static is NOT touched by a round without a mask; a request's mask is copied and makes it dirty; the
    ones are written back exactly once; a record / check copy leaves it dirty;
  * the MTP stage: its key no longer refuses a constrained round, its statics end with the mask, a recording round without a
    constrained request gets the stand-in grammar object and the kernel is run once before the capture;
  * the counter of check rounds WITH a mask that cuts, by key family.
That the recorded program replays the kernel on the device and that engine == python on a constrained round is the DEVICE self-test's
statement (cross-round checks, chk_front), not this file's.
"""

import logging
import types

import pytest
import torch

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

from flliper.srt.speculative import formhp_cxx_tail as ct  # noqa: E402
from flliper.srt.speculative import formhp_mtp_cxx_tail as mt  # noqa: E402

V = 4096 + 96
WORDS = (V + 31) // 32


def cpu_kernel(logits, bitmask, indices=None):
    """The bit-mask application in plain torch: bit 0 = the token is cut (-inf). What the Triton kernel does, on the CPU."""
    bits = ((bitmask.to(torch.int64)[:, :, None] >> torch.arange(32)[None, None, :]) & 1).reshape(bitmask.shape[0], -1)[:, : logits.shape[1]]
    logits.masked_fill_(bits == 0, float("-inf"))
    cpu_kernel.calls += 1


cpu_kernel.calls = 0


@pytest.fixture
def gm(monkeypatch):
    g = ct.GrammarMask()
    g._kern = cpu_kernel
    monkeypatch.setattr(ct, "GRAMMAR", g)
    monkeypatch.delenv("FLLIPER_FORMHP_CXXLOOP_GRAMMAR", raising=False)
    cpu_kernel.calls = 0
    return g


class Good:
    """A grammar object whose application IS the kernel's (keywords, as eagle_sample calls it)."""

    grammar = None

    def apply_vocab_mask(self, logits, vocab_mask):
        cpu_kernel(logits, vocab_mask)


class OffByOne:
    def apply_vocab_mask(self, logits, vocab_mask):
        cpu_kernel(logits, vocab_mask)
        logits[0, 7] = float("-inf") if torch.isfinite(logits[0, 7]) else 0.0


class Lazy:
    def apply_vocab_mask(self, logits, vocab_mask):
        return None


class Raising:
    def apply_vocab_mask(self, logits, vocab_mask):
        raise RuntimeError("boom")


def mask(rows, fill=None):
    m = torch.full((rows, WORDS), -1, dtype=torch.int32)
    if fill is not None:
        m[:, 1] = fill
    return m


def test_the_gate_takes_a_bit_mask_of_the_logits_rows_and_names_every_refusal(gm, monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    lg = torch.zeros(8, V)
    assert gm.gate(False, None, None, lg) == ""                      # a round without a constrained request
    assert gm.gate(True, None, None, lg) == ""                       # has_grammar, no mask this round: the ones
    assert gm.gate(True, mask(8, 5), Good(), lg) == ""
    assert gm.gate(True, mask(4, 5), Good(), lg) == "grammar_mask"   # rows are not the logits' rows
    assert gm.gate(True, mask(8, 5).to(torch.int64), Good(), lg) == "grammar_mask"
    assert gm.gate(True, mask(8, 5)[0], Good(), lg) == "grammar_mask"
    assert gm.gate(True, [1, 2], Good(), lg) == "grammar_mask"
    assert gm.gate(True, mask(8, 5), None, lg) == "grammar_object"
    assert gm.gate(True, mask(8, 5), object(), lg) == "grammar_object"
    assert gm.gate(True, mask(8, 5), OffByOne(), lg) == "grammar_backend"
    assert gm.gate(True, mask(8, 5), Lazy(), lg) == "grammar_backend"
    assert gm.gate(True, mask(8, 5), Raising(), lg) == "grammar_backend"
    lines = [r.getMessage() for r in caplog.records if " GRAMMAR stage=tail class=" in r.getMessage()]
    assert len(lines) == 4 and sum("run in the engine" in x for x in lines) == 1   # one probe per class, said once
    n = cpu_kernel.calls
    for _ in range(5):
        assert gm.gate(True, mask(8, 5), Good(), lg) == "" and gm.gate(True, mask(8, 5), OffByOne(), lg) == "grammar_backend"
    assert cpu_kernel.calls == n, "the class probe ran again"
    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP_GRAMMAR", "0")
    assert gm.gate(True, mask(8, 5), Good(), lg) == "grammar" and gm.gate(True, None, None, lg) == "grammar" and gm.gate(False, None, None, lg) == ""


def test_without_the_kernel_only_constrained_rounds_are_refused(gm):
    gm._kern, gm._kern_err = None, "ImportError: no triton"
    lg = torch.zeros(4, V)
    assert gm.gate(False, None, None, lg) == "" and gm.gate(True, mask(4, 5), Good(), lg) == "grammar_kernel"
    assert gm.item(object(), None, lg, V) is None and not gm.usable()


def test_the_probe_needs_a_mask_that_bites(gm, monkeypatch):
    lg = torch.zeros(2, V)
    monkeypatch.setattr(gm, "_kern", lambda logits, bitmask, indices=None: None)   # a kernel that cuts nothing: no witness
    ok, how = gm._probe(Lazy(), lg)
    assert not ok and "no witness" in how


def test_the_static_item_is_the_rounds_mask_or_the_ones_of_its_shape(gm, monkeypatch):
    lg = torch.zeros(8, V)
    own = types.SimpleNamespace()
    o, a, t = gm.item(own, None, lg, V)
    assert o is own and a == ct.GRAMMAR_ATTR and tuple(t.shape) == (8, WORDS) and t.dtype == torch.int32 and bool(t.eq(-1).all())
    assert gm.is_ones(t) and gm.item(own, None, lg, V)[2] is t            # one tensor per shape
    assert tuple(gm.item(own, None, lg, 2 * V)[2].shape) == (8, WORDS)    # never wider than the logits
    assert tuple(gm.item(own, None, lg, 64)[2].shape) == (8, 2)
    m = mask(8, 5)
    assert gm.item(own, m, lg, V)[2] is m and not gm.is_ones(m)
    assert not gm.is_ones(torch.full((8, WORDS), -1, dtype=torch.int32))   # identity, not content
    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP_GRAMMAR", "0")
    assert gm.item(own, m, lg, V) is None


def _stage():
    return ct.CxxTail.__new__(ct.CxxTail)


def test_a_clean_mask_static_is_not_touched_and_the_ones_come_back_once(gm):
    st = _stage()
    lg = torch.zeros(4, V)
    ones = gm.item(None, None, lg, V)[2]
    e = ct.Entry(key=(1,))
    e.statics = [torch.zeros(3, dtype=torch.int64), torch.full((4, WORDS), 123, dtype=torch.int32)]   # 123: a marker "never written"
    lens = torch.tensor([5, 6, 7])
    items_plain = [(None, "seq_lens", lens), (None, ct.GRAMMAR_ATTR, ones)]
    st._copy_statics(e, items_plain)
    assert torch.equal(e.statics[0], lens) and bool(e.statics[1].eq(123).all()), "a round without a mask wrote a clean mask static"
    assert (gm.mask_rounds, gm.ones_writes, e.gmask_dirty) == (0, 0, False)
    m = mask(4, 5)
    st._copy_statics(e, [(None, "seq_lens", lens + 1), (None, ct.GRAMMAR_ATTR, m)])
    assert torch.equal(e.statics[1], m) and torch.equal(e.statics[0], lens + 1) and e.gmask_dirty and gm.mask_rounds == 1
    st._copy_statics(e, items_plain)
    assert bool(e.statics[1].eq(-1).all()) and not e.gmask_dirty and gm.ones_writes == 1
    e.statics[1].fill_(123)
    for _ in range(3):
        st._copy_statics(e, items_plain)
    assert bool(e.statics[1].eq(123).all()) and gm.ones_writes == 1, "the ones were written more than once"
    # a record / check copy (from the self-test's clones): whatever it writes, the static is dirty afterwards
    st._copy_statics(e, items_plain, srcs=[lens, ones.clone()], written=True)
    assert bool(e.statics[1].eq(-1).all()) and e.gmask_dirty and gm.mask_rounds == 1
    st._copy_statics(e, items_plain)
    assert not e.gmask_dirty and gm.ones_writes == 2


def test_mutant_a_mask_left_in_the_static_would_constrain_the_next_free_round(gm):
    """Why the ones must come back: the static of a key is read by EVERY round of that key."""
    st = _stage()
    lg = torch.zeros(2, V)
    ones = gm.item(None, None, lg, V)[2]
    e = ct.Entry(key=(1,))
    e.statics = [ones.clone()]
    st._copy_statics(e, [(None, ct.GRAMMAR_ATTR, mask(2, 0))])
    left = e.statics[0].clone()
    st._copy_statics(e, [(None, ct.GRAMMAR_ATTR, ones)])
    free = torch.zeros(2, V)
    cpu_kernel(free, e.statics[0])
    assert bool(torch.isfinite(free).all())
    stale = torch.zeros(2, V)
    cpu_kernel(stale, left)
    assert bool(torch.isinf(stale).any())


def _mtp(monkeypatch):
    st = mt.MtpCxxTail.__new__(mt.MtpCxxTail)
    st.w = types.SimpleNamespace(_spec_solo_active=False, speculative_num_steps=3, topk=1)
    st._static_why = ""
    return st


def _ctx(bs=2, w=4, vocab_mask=None, grammar=None, has_grammar=False):
    lg = torch.zeros(bs * w, V)
    vi = types.SimpleNamespace(draft_token=torch.zeros(bs * w, dtype=torch.int64), retrieve_index=None, retrieve_next_token=None,
                               retrieve_next_sibling=None, grammar=grammar, draft_token_num=w)
    fwd = types.SimpleNamespace(verify_input=vi, vocab_mask=vocab_mask, wl_worker=False, bs=bs, can_run_cuda_graph=True)
    batch = types.SimpleNamespace(req_pool_indices=torch.arange(bs), seq_lens=torch.full((bs,), 9), has_grammar=has_grammar,
                                  return_logprob=False, return_hidden_states=False, forward_mode=None, mamba_track_indices=None)
    si = types.SimpleNamespace(is_all_greedy=True, vocab_size=V)
    return mt.MtpRoundCtx(batch=batch, bs=bs, fwd=fwd, on_publish=None, h58_t=0.0, verify_width=w,
                          logits_output=types.SimpleNamespace(next_token_logits=lg), draft_tokens=vi.draft_token, sampling_info=si)


def test_the_mtp_key_takes_a_constrained_round_and_its_statics_end_with_the_mask(gm, monkeypatch):
    st = _mtp(monkeypatch)
    free = _ctx()
    key, why = st._key(free)
    assert why == "" and key is not None
    m = mask(8, 5)
    con = _ctx(vocab_mask=m, grammar=Good(), has_grammar=True)
    assert st._key(con) == (key, ""), "a constrained round has a key of its own (it must share the free round's)"
    e = ct.Entry(key=key)
    it_free, it_con = st._statics_for(e, free), st._statics_for(e, con)
    assert [a for (_o, a, _t) in it_free] == [a for (_o, a, _t) in it_con] and it_free[-1][1] == ct.GRAMMAR_ATTR
    assert it_free[-1][0] is free.fwd and gm.is_ones(it_free[-1][2]) and it_con[-1][2] is m
    assert it_free[-1][2].shape == m.shape and it_free[-1][2].dtype == m.dtype
    assert st._key(_ctx(vocab_mask=m, grammar=OffByOne(), has_grammar=True)) == (None, "grammar_backend")
    assert st._key(_ctx(vocab_mask=mask(4, 5), grammar=Good(), has_grammar=True)) == (None, "grammar_mask")
    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP_GRAMMAR", "0")
    assert st._key(con) == (None, "grammar") and st._key(free) == (key, "")
    assert all(a != ct.GRAMMAR_ATTR for (_o, a, _t) in st._statics_for(e, free))


def test_a_recording_round_without_a_constrained_request_gets_the_stand_in_and_the_kernel_runs_before_the_capture(gm, monkeypatch):
    st = _mtp(monkeypatch)
    free = _ctx()
    e = ct.Entry(key=st._key(free)[0])
    items = st._statics_for(e, free)
    e.statics = [None if t is None else torch.empty_like(t) for (_o, _a, t) in items]
    e.static_names = [a for (_o, a, _t) in items]
    st._cur_e = e
    before = free.logits_output.next_token_logits.clone()
    ov = st._record_overrides(free)
    assert cpu_kernel.calls == 1, "the kernel was not run before the capture"
    assert torch.equal(free.logits_output.next_token_logits, before), "the warm call wrote the round's logits (it must take a clone)"
    stand = [(o, a, v) for (o, a, v) in ov if a == "grammar"]
    assert len(stand) == 1 and stand[0][0] is free.fwd.verify_input and isinstance(stand[0][2], ct.MaskApplier)
    lg = torch.zeros(8, V)
    stand[0][2].apply_vocab_mask(logits=lg, vocab_mask=mask(8, 0))    # called with keywords, as eagle_sample does
    assert bool(torch.isinf(lg[:, 32:64]).all()) and bool(torch.isfinite(lg[:, :32]).all())
    # a recording round WITH a constrained request keeps its own grammar object
    g = Good()
    con = _ctx(vocab_mask=mask(8, 5), grammar=g, has_grammar=True)
    assert not [x for x in st._record_overrides(con) if x[1] == "grammar"] and con.fwd.verify_input.grammar is g
    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP_GRAMMAR", "0")
    n = cpu_kernel.calls
    assert not [x for x in st._record_overrides(free) if x[1] == "grammar"] and cpu_kernel.calls == n


def test_check_rounds_with_a_mask_that_cuts_are_counted_by_family(gm):
    greedy, samp = (2, False, 0, False, None, "mtp/w4"), (2, False, 0, False, ("target",), "mtp/w4")
    gm.note_check(greedy, False)
    assert gm.mask_checks == {}
    gm.note_check(greedy, True)
    gm.note_check(greedy, True)
    gm.note_check(samp, True)
    assert gm.mask_checks == {"greedy": 2, "sampling": 1}
    d = gm.describe()
    assert "mask_checks=greedy:2,sampling:1" in d and "grammar=on" in d


def test_wiring_in_source():
    import inspect

    src = inspect.getsource(mt.MtpCxxTail)
    assert 'return None, "grammar"' not in src, "the MTP key refuses a constrained round by the old blanket reason again"
    assert src.count("self._copy_statics(e, items") == 2 and "torch._foreach_copy_" not in inspect.getsource(mt.MtpCxxTail._engine_round)
    assert "self._copy_statics(e, items)" in inspect.getsource(ct.CxxTail._engine_round)
    assert "e.gmask_dirty = True" in inspect.getsource(ct.CxxTail._record_stretch)


# ---- the boot: a constrained phase per key family, and the verdict that asks for its witness ------------------------------------------
def _args(backend="xgrammar"):
    return types.SimpleNamespace(grammar_backend=backend, max_running_requests=2, speculative_num_draft_tokens=4, chunked_prefill_size=4096,
                                 load_format="mistral")


def test_the_boot_plans_a_constrained_phase_in_front_of_each_familys_bs1_phase(monkeypatch):
    from flliper.srt import formhp_cxxwarm as cw

    for v in ("FLLIPER_FORMHP_CXXLOOP_GRAMMAR", "FLLIPER_FORMHP_CXXWARM_GRAMMAR", "FLLIPER_FORMHP_CXXLOOP_MTP_SAMPLING"):
        monkeypatch.delenv(v, raising=False)
    assert cw.mtp_grammar_warm(_args()) and not cw.mtp_grammar_warm(_args("none")) and not cw.mtp_grammar_warm(_args(None))
    names = [p.name for p in cw.plan_mtp(2, 4, 4096, grammar=True)]
    assert names.index("grammar-greedy-bs1") + 1 == names.index("greedy-bs1")
    assert names.index("grammar-sampling-bs1") + 1 == names.index("sampling-bs1")
    assert [n for n in names if n.startswith("grammar-")] == ["grammar-greedy-bs1", "grammar-sampling-bs1"]
    assert [p.name for p in cw.plan_mtp(2, 4, 4096)] == [n for n in names if not n.startswith("grammar-")]   # without it: the plan as before
    by = {p.name: p for p in cw.plan_mtp(2, 4, 4096, grammar=True)}
    g, s = by["grammar-greedy-bs1"], by["grammar-sampling-bs1"]
    assert g.bs == 1 and g.max_new == by["greedy-bs1"].max_new and s.max_new == by["sampling-bs1"].max_new
    pl = cw.payload(g, 262144, 1300)
    sp = pl["sampling_params"]
    assert sp["json_schema"] == cw.MTP_GRAMMAR_SCHEMA and sp["temperature"] == 0.0 and sp["max_new_tokens"] == g.max_new
    assert cw.payload(s, 262144, 1300)["sampling_params"]["temperature"] == 0.7
    import json

    sch = json.loads(cw.MTP_GRAMMAR_SCHEMA)
    assert sch["type"] == "array" and sch["minItems"] * 2 >= g.max_new, "the constrained text can end before the phase's last round"
    # a prompt of its own (no shared radix prefix with the plain phases)
    assert len({by[n].prompt_base for n in ("grammar-greedy-bs1", "grammar-sampling-bs1", "greedy-bs1", "prewarm", "grow")}) == 5
    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP_MTP_SAMPLING", "0")
    assert "grammar-sampling-bs1" not in [p.name for p in cw.plan_mtp(2, 4, 4096, grammar=True)]   # no sampling key: nothing to witness
    monkeypatch.delenv("FLLIPER_FORMHP_CXXLOOP_MTP_SAMPLING")
    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP_GRAMMAR", "0")
    assert not cw.mtp_grammar_warm(_args())
    monkeypatch.delenv("FLLIPER_FORMHP_CXXLOOP_GRAMMAR")
    monkeypatch.setenv("FLLIPER_FORMHP_CXXWARM_GRAMMAR", "0")
    assert not cw.mtp_grammar_warm(_args())


def test_the_verdict_asks_for_a_check_round_with_a_cutting_mask_per_family():
    from flliper.srt import formhp_cxxwarm as cw

    keys = {f"mtp/w4/bs{b}/track=True/interval=0{sfx}": "armed" for b in (1, 2) for sfx in ("", "/sampling=target")}
    st = {"spec": "mtp", "tail": keys, "tail_bs_armed": [1, 2], "engine_rounds": 50, "python_rounds": 20, "sampling_key": True,
          "grammar": True, "mask_checks": {"greedy": 2, "sampling": 1}, "grammar_line": "grammar=on"}
    assert cw.verdict_mtp(st, 2, grammar=True) == []
    miss = cw.verdict_mtp(dict(st, mask_checks={"greedy": 2}), 2, grammar=True)
    assert [k for k, _ in miss] == ["grammar:sampling"] and "never compared" in miss[0][1]
    assert [k for k, _ in cw.verdict_mtp(dict(st, mask_checks={}), 2, grammar=True)] == ["grammar:greedy", "grammar:sampling"]
    assert cw.verdict_mtp(dict(st, mask_checks={}), 2) == []                                  # the boot planned no constrained phase
    assert cw.verdict_mtp(dict(st, mask_checks={}, grammar=False), 2, grammar=True) == []      # the stage has no mask static (no kernel)
    assert [k for k, _ in cw.verdict_mtp(dict(st, mask_checks={"greedy": 1}, sampling_key=False,
                                              tail={k: v for k, v in keys.items() if "sampling" not in k}), 2, grammar=True)] == []
