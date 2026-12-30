# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""The baseclass of a backend for reasoner grammar-guided constrained decoding."""

import logging
from typing import List, Optional, Tuple, Union

import torch
from transformers import PreTrainedTokenizer, PreTrainedTokenizerFast

from flliper.srt.environ import envs
from flliper.srt.parser import answer_gap as _answer_gap
from flliper.srt.parser.reasoning_parser import ReasoningParser

from .base_grammar_backend import (
    BaseGrammarBackend,
    BaseGrammarObject,
    InvalidGrammarObject,
)

logger = logging.getLogger(__name__)


class ReasonerGrammarObject(BaseGrammarObject):
    """Wraps a grammar object to handle reasoning (think/generation) phases.

    State machine (must call maybe_init_reasoning before use):
      THINKING (tokens_in_think >= 0, tokens_after_end == -1)
        -> grammar not consulted, optional token filtering
      GENERATION (tokens_after_end >= 0)
        -> grammar consulted for accept/fill/rollback

    When enable_token_filter=True (strict mode), fill_vocab_mask filters
    excluded tokens during THINKING and enforces max_think_tokens budget.
    When the budget is exhausted, only think_end_id is allowed, forcing the
    model to exit the thinking phase.
    When enable_token_filter=False (non-strict mode), fill_vocab_mask is
    a no-op during THINKING.

    nemochonk-1219 (f1) -- a think block the MODEL opens (``think_start_id`` set: Mistral's [THINK], a reasoning format
    whose detector says ``think_opened_by_model``). The answer may begin with the start token or with the constrained
    text itself (mistral_common's grammar: ``think? SAFE_WS? %json``), so there is a state before the first token:
      HEAD (tokens_in_think == 0, tokens_after_end == -1)
        -> the mask is the grammar's first-token mask PLUS the start token
        -> the start token opens THINKING (tokens_in_think = 1); any other token is the grammar's first token
           (GENERATION, tokens_after_end = 1, no think block in this answer)
    Without ``think_start_id`` nothing changes: THINKING from the first token, as before.

    ``answer_gap`` -- the whitespace the chat template writes between the end of the thinking and the answer (parser/answer_gap; "\\n\\n" for Qwen, nothing for Mistral and DeepSeek-V4.1).
    Behind a think-end token of this answer, and there only, it may stand once in front of the format:
      GENERATION with an open gap (tokens_after_end == gap_taken < len(answer_gap.ids))
        -> the mask is the grammar's first-token mask PLUS the gap's next token
        -> that token is the wrapper's own (gap_taken + 1), the grammar does not see it; any other token is the grammar's first token and closes the gap for good
    So of the tokens after the end the first ``gap_taken`` are not the grammar's: a rollback gives the grammar's back first, then these.
    """

    def __init__(
        self,
        grammar: Optional[BaseGrammarObject],
        think_end_id: int,
        think_excluded_token_ids: Optional[List[int]] = None,
        max_think_tokens: int = -1,
        enable_token_filter: bool = False,
        token_filter_fn=None,
        allocate_vocab_mask_fn=None,
        move_vocab_mask_fn=None,
        apply_vocab_mask_fn=None,
        think_start_id: Optional[int] = None,
        allow_token_fn=None,
        answer_gap: _answer_gap.AnswerGap = _answer_gap.NONE,
    ):
        super().__init__()
        self.grammar = grammar
        self.think_end_id = think_end_id
        # the model opens its think block itself (HEAD state); needs a backend that can add a token to a filled mask
        self.think_start_id = think_start_id if allow_token_fn is not None else None
        self.allow_token_fn = allow_token_fn
        self._think_start_id_list = [think_start_id]
        self.answer_gap = answer_gap if allow_token_fn is not None else _answer_gap.NONE
        self.gap_taken = 0
        self.think_excluded_token_ids = think_excluded_token_ids
        self.max_think_tokens = max_think_tokens
        self.enable_token_filter = enable_token_filter
        self.token_filter_fn = token_filter_fn
        self.allocate_vocab_mask_fn = allocate_vocab_mask_fn
        self.move_vocab_mask_fn = move_vocab_mask_fn
        self.apply_vocab_mask_fn = apply_vocab_mask_fn
        self._think_end_id_list = [think_end_id]

        self.tokens_in_think = -1
        self.tokens_after_end = -1

    def maybe_init_reasoning(self, reasoning: bool):
        self.gap_taken = 0
        if reasoning:
            self.tokens_in_think = 0
            self.tokens_after_end = -1
        else:
            self.tokens_in_think = -1
            self.tokens_after_end = 0

    def _is_head(self):
        """Before the first token of an answer whose think block the model opens itself."""
        return (
            self.think_start_id is not None
            and self.tokens_in_think == 0
            and self.tokens_after_end == -1
        )

    def _is_thinking(self):
        return (
            self.tokens_in_think >= 0
            and self.tokens_after_end == -1
            and not self._is_head()
        )

    def _is_generation(self):
        return self.tokens_after_end >= 0

    def gap_open(self):
        """The next token may be the template's whitespace instead of the format's first: the thinking of this answer (tokens_in_think >= 0; a prompt that closed it has written the whitespace itself) is
        over, and nothing but that whitespace stands behind it."""
        return self.tokens_in_think >= 0 and self.tokens_after_end == self.gap_taken < len(self.answer_gap.ids)

    def transfer_state(self, token: int) -> None:
        if self._is_head():
            if token == self.think_start_id:
                self.tokens_in_think = 1  # the start token: THINKING
            else:
                self.tokens_after_end = 1  # the grammar's first token: no think block
        elif self._is_thinking():
            if token == self.think_end_id:
                self.tokens_after_end = 0
            else:
                self.tokens_in_think += 1
        elif self._is_generation():
            self.tokens_after_end += 1

    def rollback_state(self):
        if self._is_thinking():
            if self.tokens_in_think > 0:
                self.tokens_in_think -= 1  # 1 -> 0 with a start id: back to HEAD
        elif self._is_generation():
            if self.tokens_after_end == 0:
                self.tokens_after_end = -1
            elif self.tokens_after_end > 0:
                self.tokens_after_end -= 1
                if (
                    self.think_start_id is not None
                    and self.tokens_after_end == 0
                    and self.tokens_in_think == 0
                ):
                    self.tokens_after_end = -1  # the grammar's first token came from HEAD: back to HEAD

    def accept_token(self, token: int):
        # Track the last accepted token on the wrapper itself (mirroring
        # XGrammarGrammar.accept_token). Disaggregation's process_prebuilt uses
        # `grammar.current_token is None` to detect a retracted request whose
        # token was already accepted and must not be re-accepted. Without this,
        # a ReasonerGrammarObject's current_token stays None forever (the inner
        # grammar's is updated, not the wrapper's), so the guard never fires and
        # the token is accepted twice -> "Tokens not accepted" -> FINISH_ABORT.
        self.current_token = token
        if self._is_head():
            if token != self.think_start_id and self.grammar is not None:
                self.grammar.accept_token(token)
        elif self.gap_open() and token == self.answer_gap.ids[self.gap_taken]:
            self.gap_taken += 1
        elif self._is_generation() and self.grammar is not None:
            self.grammar.accept_token(token)
        self.transfer_state(token)

    def is_terminated(self):
        if self.grammar is not None:
            return self.grammar.is_terminated()
        return False

    def rollback(self, k):
        steps_after = min(k, max(0, self.tokens_after_end - self.gap_taken))
        if self.grammar is not None and steps_after > 0:
            self.grammar.rollback(steps_after)
        self.gap_taken = max(0, self.gap_taken - (k - steps_after))
        for _ in range(k):
            self.rollback_state()

    def _can_think_more(self):
        return self.max_think_tokens < 0 or self.tokens_in_think < self.max_think_tokens

    def _do_token_filter(self, vocab_mask, token_ids, idx, is_allowed=True):
        if self.token_filter_fn is not None:
            self.token_filter_fn(vocab_mask, token_ids, idx, is_allowed)

    def fill_vocab_mask(self, vocab_mask: torch.Tensor, idx: int) -> None:
        if self._is_head():
            # the grammar's first tokens, or the token that opens the think block
            if self.grammar is not None:
                self.grammar.fill_vocab_mask(vocab_mask, idx)
                self.allow_token_fn(
                    vocab_mask,
                    self._think_start_id_list,
                    idx,
                    is_allowed=True,
                    reset_vocab_mask=False,
                )
            return
        if self._is_thinking():
            if not self.enable_token_filter:
                return
            if self._can_think_more():
                self._do_token_filter(
                    vocab_mask, self.think_excluded_token_ids, idx, is_allowed=False
                )
            else:
                self._do_token_filter(
                    vocab_mask, self._think_end_id_list, idx, is_allowed=True
                )
            return
        if self._is_generation() and self.grammar is not None:
            self.grammar.fill_vocab_mask(vocab_mask, idx)
            if self.gap_open():
                self.allow_token_fn(
                    vocab_mask,
                    [self.answer_gap.ids[self.gap_taken]],
                    idx,
                    is_allowed=True,
                    reset_vocab_mask=False,
                )

    def allocate_vocab_mask(self, vocab_size, batch_size, device):
        if self.grammar is not None:
            return self.grammar.allocate_vocab_mask(vocab_size, batch_size, device)
        if self.allocate_vocab_mask_fn is not None:
            return self.allocate_vocab_mask_fn(vocab_size, batch_size, device)
        return None

    def move_vocab_mask(self, vocab_mask, device):
        if self.grammar is not None:
            return self.grammar.move_vocab_mask(vocab_mask, device)
        if self.move_vocab_mask_fn is not None:
            return self.move_vocab_mask_fn(vocab_mask, device)
        return vocab_mask

    @property
    def apply_vocab_mask(self):
        if self.grammar is not None:
            return self.grammar.apply_vocab_mask
        return self.apply_vocab_mask_fn

    def copy(self):
        new_obj = ReasonerGrammarObject(
            self.grammar.copy() if self.grammar is not None else None,
            self.think_end_id,
            self.think_excluded_token_ids,
            self.max_think_tokens,
            self.enable_token_filter,
            self.token_filter_fn,
            self.allocate_vocab_mask_fn,
            self.move_vocab_mask_fn,
            self.apply_vocab_mask_fn,
            self.think_start_id,
            self.allow_token_fn,
            self.answer_gap,
        )
        new_obj.tokens_in_think = self.tokens_in_think
        new_obj.tokens_after_end = self.tokens_after_end
        new_obj.gap_taken = self.gap_taken
        new_obj._finished = self._finished
        return new_obj

    @property
    def finished(self):
        if self.grammar is not None:
            return self.grammar.finished
        return self._finished

    @finished.setter
    def finished(self, finished):
        if self.grammar is not None:
            self.grammar.finished = finished
        else:
            self._finished = finished

    def try_jump_forward(self, tokenizer):
        if self.grammar is not None:
            return self.grammar.try_jump_forward(tokenizer)
        return None

    def jump_forward_str_state(self, helper):
        if self.grammar is not None:
            return self.grammar.jump_forward_str_state(helper)
        return None

    def jump_and_retokenize(self, old_output_ids, new_output_ids, next_state):
        if self.grammar is not None:
            return self.grammar.jump_and_retokenize(
                old_output_ids, new_output_ids, next_state
            )


class ReasonerGrammarBackend(BaseGrammarBackend):
    def __init__(
        self,
        grammar_backend: BaseGrammarBackend,
        reasoning_parser: ReasoningParser,
        tokenizer: Union[PreTrainedTokenizer, PreTrainedTokenizerFast],
        enable_strict_thinking: bool = False,
        answer_gap: _answer_gap.AnswerGap = _answer_gap.NONE,
    ):
        super().__init__()
        self.grammar_backend = grammar_backend
        think_end_ids = tokenizer.encode(
            reasoning_parser.detector.think_end_token, add_special_tokens=False
        )
        if not think_end_ids:
            raise ValueError(
                f"think_end_token '{reasoning_parser.detector.think_end_token}' "
                f"could not be encoded by the tokenizer."
            )
        if len(think_end_ids) != 1:
            raise ValueError(
                f"think_end_token '{reasoning_parser.detector.think_end_token}' "
                "must encode to exactly one token for constrained reasoning."
            )
        self.think_end_id = think_end_ids[0]
        # nemochonk-1219 (f1): a format whose think block the model opens itself -- the grammar object then begins in
        # HEAD (grammar's first token OR the start token) instead of assuming a think block that may never come. Needs
        # a backend that can add one token to a filled mask (set_token_filter: xgrammar); else the old behaviour.
        self.think_start_id = None
        self._allow_token_fn = None
        if getattr(reasoning_parser.detector, "think_opened_by_model", False):
            think_start_ids = tokenizer.encode(
                reasoning_parser.detector.think_start_token, add_special_tokens=False
            )
            if len(think_start_ids) == 1 and self.grammar_backend.is_support_token_filter:
                self.think_start_id = think_start_ids[0]
                self._allow_token_fn = self.grammar_backend.set_token_filter
            else:
                logger.warning(
                    "reasoning format %r opens its think block itself, but %s -- constrained requests assume a think "
                    "block at the head of every answer",
                    reasoning_parser.detector.think_start_token,
                    "its start token is not one token" if len(think_start_ids) != 1
                    else "the grammar backend cannot add a token to a mask",
                )
        self.answer_gap = _answer_gap.NONE
        if answer_gap and not self.grammar_backend.is_support_token_filter:
            logger.warning(
                "ANSWER-GAP none: the chat template writes %r behind %r, but this grammar backend cannot add a token to a mask -- a format begins at once",
                answer_gap.text, reasoning_parser.detector.think_end_token,
            )
        elif answer_gap:
            self.answer_gap = answer_gap
            self._allow_token_fn = self.grammar_backend.set_token_filter
            logger.info(
                "ANSWER-GAP %r = token(s) %s: the chat template writes it between %r and an answer, so it may stand there once in front of a format (json_schema, regex, ebnf, structural_tag, a forced "
                "tool call). The grammar does not see it and the content comes without it (%s=0: a format begins at once)",
                answer_gap.text, list(answer_gap.ids), reasoning_parser.detector.think_end_token, _answer_gap.ENV,
            )
        self._enable_strict_thinking = enable_strict_thinking
        self.think_excluded_token_ids = self._get_think_excluded_token_ids(
            reasoning_parser, tokenizer
        )
        self.max_think_tokens = envs.FLLIPER_MAX_THINK_TOKENS.get()
        if (
            self.enable_strict_thinking
            and self.think_excluded_token_ids is not None
            and not self.grammar_backend.is_support_token_filter
        ):
            raise ValueError(
                "Strict reasoning format requested but the grammar backend does not "
                "support token filtering. Use a grammar backend that supports token "
                "filtering (e.g., xgrammar) or disable strict reasoning mode."
            )
        self.enable_token_filter = (
            self.enable_strict_thinking
            and self.think_excluded_token_ids is not None
            and self.grammar_backend.is_support_token_filter
        )
        self._token_filter_fn = (
            self.grammar_backend.set_token_filter if self.enable_token_filter else None
        )

    def _get_think_excluded_token_ids(
        self,
        reasoning_parser: ReasoningParser,
        tokenizer: Union[PreTrainedTokenizer, PreTrainedTokenizerFast],
    ) -> Optional[List[int]]:
        excluded_ids = []
        if (not self.enable_strict_thinking) or (
            not reasoning_parser.detector.think_excluded_tokens
        ):
            return None
        for token in reasoning_parser.detector.think_excluded_tokens:
            new_ids = tokenizer.encode(token, add_special_tokens=False)
            if not new_ids:
                raise ValueError(
                    f"think_excluded_token '{token}' could not be encoded by the "
                    f"tokenizer. All excluded tokens must be encodable for strict "
                    f"reasoning mode to function correctly."
                )
            excluded_ids += new_ids
        return excluded_ids

    def _make_grammar_object(
        self, grammar: Optional[BaseGrammarObject], reasoning: bool
    ) -> ReasonerGrammarObject:
        obj = ReasonerGrammarObject(
            grammar=grammar,
            think_end_id=self.think_end_id,
            think_excluded_token_ids=self.think_excluded_token_ids,
            max_think_tokens=self.max_think_tokens,
            enable_token_filter=self.enable_token_filter,
            token_filter_fn=self._token_filter_fn,
            allocate_vocab_mask_fn=self.grammar_backend.allocate_vocab_mask,
            move_vocab_mask_fn=self.grammar_backend.move_vocab_mask,
            apply_vocab_mask_fn=self.grammar_backend.apply_vocab_mask,
            think_start_id=self.think_start_id,
            allow_token_fn=self._allow_token_fn,
            answer_gap=self.answer_gap,
        )
        obj.maybe_init_reasoning(reasoning)
        return obj

    def init_strict_reasoning_grammar(
        self, reasoning: bool
    ) -> Optional[BaseGrammarObject]:
        """Create a grammar object for strict token filtering only (no inner grammar)."""
        if not self.enable_strict_thinking:
            return None
        return self._make_grammar_object(None, reasoning)

    def _init_value_dispatch(
        self, key: Tuple[str, str], reasoning: bool
    ) -> Optional[BaseGrammarObject]:
        ret = self.grammar_backend._init_value_dispatch(key, reasoning)
        if ret is None or isinstance(ret, InvalidGrammarObject):
            return ret
        return self._make_grammar_object(ret, reasoning)
