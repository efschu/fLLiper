# SPDX-License-Identifier: Apache-2.0
"""Can this server hold an answer to a form (json_schema, response_format, regex, ebnf, structural_tag, strict tools, a tool call that is required)? One place says so, :func:`grammar_unsupported`; everybody who takes a
request in asks it first.

WHY. A rank that hosts the model for others (``--rank-role``, ``--weightless-kv-fastlane``) hands them the tokens at the end of every pass. Under the overlapped schedule a token that a grammar constrains is sampled later,
once the round before is through: the others would wait for tokens that do not come, so the pass raised instead, and the whole server ended with it. A server with ``--speculative-algorithm`` samples in its own worker,
which has a way for grammars (speculative/spec_grammar_overlap). A host by ``--rank-role`` without one has the way below, for :data:`HELD`; whatever else a grammar can be made of is refused there, and everything is
where the way does not lead.

TOKEN BY TOKEN. The mask of a token is what the grammar allows behind the token before it. So the result of a pass that gives a constrained request a token is taken over in the iteration that launched it
(:func:`at_once`), as that of a model's rounds ahead is (``formhp_rounds_ahead``), and the next pass is planned behind it: the automaton stands where the answer stands, the host samples in the pass as for any other
batch, and a request its last token has ended is in no further one. That holds for a prompt's first token as for every one behind it. A piece in the middle of a long prompt gives no token: its result comes when it
comes, as ever, and so does that of every batch without a grammar. The scheduler does not take it for granted: :func:`before_pass` looks through the results still under way, and a constrained request with a token
among them ends with an error instead of an answer sampled by the wrong mask.

A model that thinks first carries its grammar from the start; the automaton (constrained/reasoner_grammar_backend) lets everything pass until the token that ends the thinking and masks from the next one on. The change
comes between two passes, never inside of one. And a model that drafts by itself drafts nothing in such a pass (:func:`constrained`; models/deepseek_v41_server): one token a round.

WHO ASKS. The HTTP routes, in front of the first byte of an answer, streamed or not: 400. The tokenizer manager, for every other way in (a ``ValueError``, which the routes turn into 400). The scheduler's intake
(GrammarManager), for what comes past both: the request ends with an error. And should a batch with a grammar still be about to be computed, :func:`give_up` ends the constrained requests in it and nothing else.
They hand over themselves, not their arguments: a request is looked at first, and only one that asks for a form makes anybody look at how the server was started (:func:`_args_of`). Any other goes its way as before.

A TOOL CALL THAT NOBODY FORCES (tool_choice "auto") is constrained too, as soon as one of the tools says ``strict``, and agents say that all the time. There the form is a promise about a call the model may make, not what
the request is about: it is taken without it (:func:`free_call`), as a tool that is not strict always was."""

from __future__ import annotations

import logging
import os
from http import HTTPStatus
from typing import Any, Optional

logger = logging.getLogger(__name__)
#: what a request can hold its answer to, as the sampling parameters name it
KEYS = ("json_schema", "regex", "ebnf", "structural_tag")
#: ... and which of it a host without a speculative algorithm holds to, token by token
HELD = ("json_schema", "regex", "ebnf")
#: on a batch: no token of a constrained request in it is still under way
NOW = "formhp_grammar_now"


def grammar_unsupported(kind: Optional[str] = None, server_args: Any = None) -> Optional[str]:
    """Why this server cannot constrain an answer (``kind`` = to what, one of :data:`KEYS`; None = whatever it be, a grammar for the thinking too); None = it can. By the
    start's arguments and environment alone, so every process of the server says the same."""
    if server_args is None:
        from flliper.srt.runtime_context import get_server_args

        server_args = get_server_args()
    hosts = bool(getattr(server_args, "rank_role", None)) or bool(getattr(server_args, "weightless_kv_fastlane", False))
    if not hosts or getattr(server_args, "speculative_algorithm", None) is not None:
        return None
    drafts_itself = os.environ.get("FLLIPER_FORMHP_DRAFTER", "").strip().lower() not in ("", "0", "off", "none")
    if getattr(server_args, "disable_overlap_schedule", False) and not drafts_itself:
        return None
    if not _token_by_token(server_args):
        return "this server does not enforce the form of an answer for this model"
    if kind in HELD:
        return None
    return f"this server does not enforce {'a structural_tag' if kind == 'structural_tag' else 'every form of an answer'} for this model"


def _token_by_token(server_args: Any) -> bool:
    """Does the way without a speculative algorithm lead there: the overlapped loop of one process group, whose host is one by ``--rank-role``?"""
    get = lambda k, d: getattr(server_args, k, d)  # noqa: E731
    return bool(
        get("rank_role", None) and not get("weightless_kv_fastlane", False) and not get("disable_overlap_schedule", False) and not get("enable_pdmux", False)
        and get("pp_size", 1) == 1 and get("disaggregation_mode", "null") in (None, "null")
    )


def _args_of(server: Any) -> Any:
    """The arguments ``server`` was started with: its own (scheduler, grammar manager, tokenizer manager) or its tokenizer manager's (the serving classes). None = it has none, this process's count."""
    for s in (server, getattr(server, "tokenizer_manager", None)):
        args = getattr(s, "server_args", None)
        if args is not None:
            return args
    return None


def asked_for(sampling_params: Any) -> Optional[str]:
    """What the sampling parameters (a dict, an object, or a list of them for a batch) hold the answer to; None = nothing. An empty text is a form too: the grammar manager takes it for one."""
    if isinstance(sampling_params, (list, tuple)):
        return next((k for k in map(asked_for, sampling_params) if k), None)
    get = sampling_params.get if isinstance(sampling_params, dict) else lambda k: getattr(sampling_params, k, None)
    return next((k for k in KEYS if get(k) is not None), None) if sampling_params is not None else None


def refusal(sampling_params: Any, server: Any = None, tool_choice: Any = None) -> Optional[str]:
    """What ``server`` tells a request with these sampling parameters, and what to do instead; None = it is taken. ``tool_choice`` = the request's, where it has one: a call that has to be made is named as that."""
    key = asked_for(sampling_params)
    why = grammar_unsupported(key, _args_of(server)) if key else None
    if not why:
        return None
    if tool_choice in (None, "auto", "none"):
        others = [k for k in HELD if not grammar_unsupported(k, _args_of(server))]
        instead = f"Take {', '.join(others[:-1])} or {others[-1]}, or leave it out and write" if others else "Leave it out and write"
        return f"{_sentence(why)} The request asks for {key}. {instead} the schema or the format into the prompt instead."
    return f"{_sentence(why)} The request asks for a tool call that has to be made. Take tool_choice \"auto\" instead and say in the prompt which tool is to be called: the model's calls are parsed as usual."


def _sentence(why: str) -> str:
    return f"{why[0].upper()}{why[1:]}."


_SAID: set = set()


def free_call(constraint: Any, tool_choice: Any, server: Any = None) -> Any:
    """The constraint ``(kind, value)`` of a request's tools, or None where this server cannot hold to it and nobody forces a call: the model's tool calls are read as ever, their form is not enforced. Said once."""
    if constraint is None or tool_choice not in (None, "auto"):
        return constraint
    why = grammar_unsupported(constraint[0], _args_of(server))
    if not why:
        return constraint
    if "free_call" not in _SAID:
        _SAID.add("free_call")
        logger.warning("GRAMMAR: strict tools with tool_choice \"auto\" are taken without their constraint from here on: %s. The model's tool calls are parsed as ever, their form is not enforced", why)
    return None


def refuse(sampling_params: Any, server: Any = None, tool_choice: Any = None) -> None:
    """Raises ``ValueError`` where :func:`refusal` has something to say."""
    why = refusal(sampling_params, server, tool_choice)
    if why:
        raise ValueError(why)


def give_up(batch: Any, server: Any = None) -> int:
    """In front of a pass: the requests of ``batch`` whose answer a grammar constrains, on a server that cannot do that, end with an error behind this pass; it is computed without their grammars, the others go on as
    ever. -> how many."""
    info = getattr(batch, "sampling_info", None)
    grammars = getattr(info, "grammars", None)
    mine = [r for r in getattr(batch, "reqs", None) or () if getattr(r, "grammar", None) is not None]
    if not mine and not any(g is not None for g in grammars or ()):
        return 0
    args = _args_of(server)
    why = next((w for w in (grammar_unsupported(asked_for(getattr(r, "sampling_params", None)), args) for r in mine) if w), None) if mine else grammar_unsupported(None, args)
    if not why:
        return 0
    _end(batch, mine, why)
    logger.error("GRAMMAR: %d constrained request(s) got as far as a pass on a server that cannot constrain an answer: they end with an error, the others go on (%s)", len(mine), ", ".join(str(r.rid) for r in mine))
    return len(mine)


def _end(batch: Any, mine: Any, why: str, status: HTTPStatus = HTTPStatus.BAD_REQUEST, kind: str = "BadRequestError") -> None:
    from flliper.srt.managers.schedule_batch import FINISH_ABORT

    for r in mine:
        r.grammar = None
        if r.to_finish is None and r.finished_reason is None:
            r.to_finish = FINISH_ABORT(_sentence(why), status, kind)
    batch.has_grammar = False
    info = getattr(batch, "sampling_info", None)
    if info is not None:
        info.grammars = None


# ---- token by token -------------------------------------------------------------------------------------------------------------------------------
def applies(batch: Any) -> bool:
    """A batch with a grammar where a host by role samples for the others and no speculative worker does; the same answer on every rank."""
    if batch is None or not getattr(batch, "has_grammar", False) or not batch.spec_algorithm.is_none():
        return False
    from flliper.srt.rank_role import form_a_token_src_rank

    return form_a_token_src_rank() is not None


def before_pass(sched: Any, batch: Any) -> None:
    """In front of every pass (Scheduler.run_batch): what this server cannot hold to ends (:func:`give_up`); of the rest, may the tokens be sampled in this pass? Only if none before them is under way."""
    if samples_now(batch):
        setattr(batch, NOW, False)                                                                    # (a batch that decodes is the same one pass after pass: each is looked at anew)
    if give_up(batch, sched) or not applies(batch):
        return
    late = [r for r in batch.reqs if r.grammar is not None and _under_way(sched, batch, r)]
    if late:
        mine = [r for r in batch.reqs if r.grammar is not None]                                        # (the pass is sampled as a whole: with their grammars or without)
        _end(batch, mine, "this server could not hold the answer to its form", HTTPStatus.INTERNAL_SERVER_ERROR, "InternalServerError")
        logger.error("GRAMMAR: a constrained pass was launched beside a token it hangs on (%s): %d request(s) end with an error, the others go on", ", ".join(str(r.rid) for r in late), len(mine))
        return
    setattr(batch, NOW, True)


def _under_way(sched: Any, batch: Any, req: Any) -> bool:
    """Is a token of ``req`` among the results that are not taken over yet? Its passes among them, without the pieces in the middle of its prompt: those have none."""
    passes = sum(any(r is req for r in b.reqs) for b, _result in getattr(sched, "result_queue", None) or ())
    return passes > max(0, req.inflight_middle_chunks - int(_goes_on(sched, batch, req)))


def _goes_on(sched: Any, batch: Any, req: Any) -> bool:
    """Does the prompt of ``req`` go on behind this pass?"""
    return batch.forward_mode.is_extend() and any(req is o for o in (getattr(batch, "chunked_req", None), getattr(sched, "chunked_req", None)))


def at_once(sched: Any, batch: Any) -> bool:
    """Behind the launch: is the result taken over in this iteration? Where it has a token for a constrained request."""
    return applies(batch) and any(r.grammar is not None and not _goes_on(sched, batch, r) for r in batch.reqs)


def samples_now(batch: Any) -> bool:
    """The worker's question: may it sample this batch's constrained tokens in the pass?"""
    return bool(getattr(batch, NOW, False))


def constrained(forward_batch: Any) -> bool:
    """The model's question: does a grammar have a say in this pass's tokens?"""
    return getattr(getattr(forward_batch, "sampling_info", None), "grammars", None) is not None
