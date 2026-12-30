"""The census must be able to separate SHARED bytes from OWN ones.

On 22.09. I claimed a mapping twice from ONE census line

    [vram-census] pp0tp0-draft after load: model tensors 3.92 GiB =
        {experts 1.32, embed_tokens 1.18, lm_head 1.18, ...}

and retracted it twice: first "the draft holds 2,36 GiB second copy",
then "that belongs to the target". NEITHER
follows from the line. `named_parameters()` shows a tensor SHARED via
`lm_head_from_target()` with its full bytes -- it
is not distinguishable there from an own one.

`data_ptr()` decides it: same address = same byte on the
card. Without a peer the line claims nothing, instead of something wrong.
"""

import unittest

import torch
import torch.nn as nn

from flliper.srt.model_executor.vram_family_census import shared_with


def _paar():
    """Target and draft: lm_head SHARED, embed_tokens OWN."""
    target = nn.Module()
    target.lm_head = nn.Linear(64, 512, bias=False)
    target.embed_tokens = nn.Embedding(512, 64)
    draft = nn.Module()
    draft.lm_head = target.lm_head          # the same tensor
    draft.embed_tokens = nn.Embedding(512, 64)   # a second copy
    return target, draft


def _named(m):
    return list(m.named_parameters()) + list(m.named_buffers())


class TestSharedVersusOwn(unittest.TestCase):
    def test_shared_tensor_is_detected(self):
        target, draft = _paar()
        fam, byt = shared_with(_named(draft), target)
        self.assertEqual(byt, target.lm_head.weight.numel() * 4)
        self.assertIn("lm_head", fam)

    def test_own_tensor_does_not_count_as_shared(self):
        target, draft = _paar()
        fam, _ = shared_with(_named(draft), target)
        self.assertNotIn("embed_tokens", fam,
                         "eine echte zweite Kopie darf nie als geteilt gelten")

    def test_without_peer_nothing_is_claimed(self):
        """The fallback: no statement rather than a wrong one."""
        _target, draft = _paar()
        self.assertEqual(shared_with(_named(draft), None), ({}, 0))

    def test_mutant_all_shared_is_caught(self):
        """Crosscheck: if you divide BOTH, the term must go to 100 %."""
        target, draft = _paar()
        draft.embed_tokens = target.embed_tokens
        named = _named(draft)
        _fam, byt = shared_with(named, target)
        self.assertEqual(byt, sum(t.numel() * t.element_size() for _n, t in named))

    def test_broken_peer_never_kills(self):
        """A census kills no boot -- not even with nonsense as a peer."""
        _target, draft = _paar()
        self.assertEqual(shared_with(_named(draft), object()), ({}, 0))


if __name__ == "__main__":
    unittest.main()


class TestCensusIsCalledWithPeer(unittest.TestCase):
    """The lesson of 22.09.: built is not wired.

    Seven instances in one day --
    --rank-auto-reserve-mib, the reporter, and the vocabulary share
    itself. Every time the code looked complete. That is why
    this test does not check the function, but its CALLER.
    """

    def test_scheduler_calls_census_with_peer(self):
        import inspect

        from flliper.srt.managers.scheduler import Scheduler

        source = inspect.getsource(Scheduler._maybe_init_draft_kv_producer)
        self.assertIn("log_vram_family_census", source,
                      "the peer census is not called")
        self.assertIn("peer=", source,
                      "without peer= the row says nothing about shared bytes")
        self.assertIn("tp_worker.model_runner.model", source,
                      "the peer must be the TARGET model")

    def test_it_comes_after_both_models(self):
        """Order, not just presence -- that is what killed #92."""
        import inspect

        from flliper.srt.managers.scheduler import Scheduler

        q = inspect.getsource(Scheduler._maybe_init_draft_kv_producer)
        self.assertLess(
            q.index("draft_runner.model"), q.index("log_vram_family_census"),
            "the census must stand AFTER the draft model, otherwise it measures nothing",
        )

    def test_model_runner_gets_no_peer(self):
        """Crosscheck: there it would always be None -- no peer present.

        The ModelRunner only holds `is_draft_worker` as a flag, no
        reference to the target runner. A peer argument there would have been
        the eighth instance of the class.
        """
        import inspect

        from flliper.srt.model_executor import model_runner as mr

        source = inspect.getsource(mr)
        i = source.index("log_vram_family_census(")
        self.assertNotIn("peer=", source[i:i + 400],
                         "the ModelRunner does not know its target, it may "
                         "keinen Peer vortaeuschen")


class TestReporterNamesThread162(unittest.TestCase):
    """Measure the decision instead of inferring it from the census.

    With tie_word_embeddings=False, `mtp_builds_own_lm_head` is exactly
    `not head_from_target`. The census showed a BUILT lm_head,
    so `.get()` was False -- even though the context manager runs. A
    ContextVar is THREAD-local; the thread name is therefore the
    difference between "switch broken" and "switch does not arrive".
    """

    def test_decision_formula_depends_only_on_switch(self):
        from flliper.srt.models.qwen3_5_mtp import mtp_builds_own_lm_head

        # unser Checkpoint: tie_word_embeddings = False
        self.assertFalse(mtp_builds_own_lm_head(True, False),
                         "with switch NICHTS may be built")
        self.assertTrue(mtp_builds_own_lm_head(False, False),
                        "is built without a switch -- that is w134/w136")

    def test_tie_word_embeddings_ist_nicht_deferrable(self):
        from flliper.srt.models.qwen3_5_mtp import mtp_builds_own_lm_head

        self.assertTrue(mtp_builds_own_lm_head(True, True),
                        "on tie, the head is its own embedding")

    def test_reporter_names_thread_and_both_inputs(self):
        import inspect

        from flliper.srt.models import qwen3_5_mtp as m

        q = inspect.getsource(m.build_mtp_lm_head)
        self.assertIn("#162 MTP-LM-HEAD", q)
        for field in ("current_thread", "from_target=", "tie_word_embeddings="):
            self.assertIn(field, q, f"{field} missing -- then the row says too little")

    def test_reporter_is_before_the_return(self):
        """Otherwise it never reports the deferred case."""
        import inspect

        from flliper.srt.models import qwen3_5_mtp as m

        q = inspect.getsource(m.build_mtp_lm_head)
        self.assertLess(q.index("#162 MTP-LM-HEAD"), q.index("Qwen3_5MtpLmHeadDeferred()"))


class TestDerivationFollowsBaseDecision163(unittest.TestCase):
    """Qwen4Exp-MTP bypassed the base's build path.

    `nn.Module.__init__` instead of `super().__init__`, lm_head allocated
    directly -- so that `build_mtp_lm_head` never ran and the
    deferred branch was dead. fnFL2w137 proved it: the line
    NEVER came, the census still showed lm_head 1.18 GiB.
    """

    def test_derivation_asks_base_decision(self):
        import inspect

        from flliper.srt.models.qwen4_exp_mtp import Qwen4ExpForCausalLMMTP

        q = inspect.getsource(Qwen4ExpForCausalLMMTP.__init__)
        self.assertIn("mtp_builds_own_lm_head", q)
        self.assertIn("Qwen3_5MtpLmHeadDeferred", q)

    def test_own_prefix_stays(self):
        """ONLY the decision is adopted, NOT the build.

        build_mtp_lm_head uses prefix="lm_head", this class
        "model.shared_head.head". Swapping the whole function
        would make it look for the weights under the wrong name.
        """
        import inspect

        from flliper.srt.models.qwen4_exp_mtp import Qwen4ExpForCausalLMMTP

        q = inspect.getsource(Qwen4ExpForCausalLMMTP.__init__)
        self.assertIn("model.shared_head.head", q)
        self.assertIn("use_attn_tp_group", q)

    def test_names_are_imported(self):
        """The trap of the day: a name missing in the module namespace.

        My own publish_expert_map hung today on exactly that, and an
        `except` would have swallowed it as 'failed'.
        """
        from flliper.srt.models import qwen4_exp_mtp as m

        for n in ("mtp_builds_own_lm_head", "Qwen3_5MtpLmHeadDeferred",
                  "_LM_HEAD_FROM_TARGET"):
            self.assertTrue(hasattr(m, n), f"{n} fehlt im Modulraum")
