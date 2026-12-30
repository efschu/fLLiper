# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1's own drafter (DSpark, the checkpoint's ``mtp.*``) with fixed shapes: three blocks over the raw window only, 128 experts each (top 3).

It reads the mean of the target's streams before the target blocks (``dspark_target_layer_ids``) of every token that stands, and from the next known token
proposes ``block`` tokens at once: the known token and noise tokens run through the blocks together (each sees all of them), then a head adds a term that
depends on the token before (``markov_head``) and picks one after the other. The window is a ring by position as in ``deepseek_v41_step``: a round writes the
rows of ALL its tokens, those of dropped ones are masked by the position the next proposal starts at and written over by the next round. It is longer than the window by
two rounds: one may be dropped whole.

Fremdprojekt: the arithmetic follows DeepSeek's inference code of the checkpoint (MIT, ``DSparkAttention`` / ``DSparkBlock`` / ``DSparkMarkovHead``)."""

from __future__ import annotations

import os
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from flliper.srt.models import deepseek_v41 as D
from flliper.srt.models import deepseek_v41_markov
from flliper.srt.models.deepseek_v41_step import Places, attend, block, moe, queries, raw_rows, standing_rows


#: ``FLLIPER_DS41_DRAFT_SHORT`` (when the drafter is recorded) = 0 (default): each draft is picked out of the whole vocabulary; 1 = out of a short list, one token of every :data:`GROUP`; ``both`` = the start records the drafter
#: either way, and 1 / 0 in the switch file says from round to round which of the two drafts (to compare them in one start). Measured with this list at temperature 1: 0.2 ms a round quicker, and a round of prose lost 0.10 of the 0.74
#: drafts that stood. The whole vocabulary costs no more by now (deepseek_v41_markov)
ENV_SHORT, GROUP = "FLLIPER_DS41_DRAFT_SHORT", 32


def short_list() -> bool:
    return os.environ.get(ENV_SHORT, "0").strip().lower() not in ("0", "false", "off", "no")


#: conversations of a launch of the drafter at the most. Five and more take two launches: the widest kernel of its products has 32 rows and a conversation has five, so those of eight go over every matrix twice anyway; its step has
#: a kernel for up to four (deepseek_v41_markov.MOST); and the pool of its recordings stays as large as it is with four
LAUNCH = 4
#: ``FLLIPER_DS41_DRAFT_AT_ONCE`` (when the drafter is recorded; every round in the switch file) = 1 (default): one launch drafts for up to :data:`LAUNCH` conversations of a round; 0 = for two at the most, three and four take two launches one behind the other. Every product reads its
#: matrix out of the card's memory once a launch, the head alone 473 MiB: the host waited 3.5 ms for four conversations' drafts and 1.6 for one's
ENV_AT_ONCE = "FLLIPER_DS41_DRAFT_AT_ONCE"


def at_once() -> bool:
    return os.environ.get(ENV_AT_ONCE, "1").strip().lower() not in ("0", "false", "off", "no")


def launches(talks: int, most: int) -> List[Tuple[int, int]]:
    """The launches that draft for ``talks`` conversations, ``most`` a launch: (the first one's number, how many) each."""
    return [(a, min(most, talks - a)) for a in range(0, talks, most)]


#: MiB the driver keeps for one of the drafter's recordings, at the most: with eight places all 14 took 2 MiB of it together, 46 more are their pool's (DS41 drafter: its round is recorded). Seen in ONE start, and the driver takes
#: memory in whole pieces, some of which may have been there from the rounds' recordings. What covers more than that is the item "draft verify graph" (formhp_plan, 256 MiB): of it DeepSeek needs what one conversation's recordings
#: take, 100 MiB of the rounds' pool (deepseek_v41_server.POOL_SEEN) and 26 of the drafter's, which are booked nowhere else. Whoever makes that item smaller has to book the drafter's anew
RECORDING_MIB = 1


def twos_mib(talks: int) -> int:
    """MiB the drafter's recordings take more where a start of three conversations or more has one launch for up to :data:`LAUNCH` of them, and two of two beside it: 46 of its pool with four in the place of 26 with those of two alone
    (PDFLIP-GRAPH-POOL post-capture); all share that pool, whatever the number of places. Beyond it each number of conversations a second launch may have is a recording more. The sums the drafts are drawn from are none of it, they have
    a post of their own (deepseek_v41_markov.mib). For the plan."""
    return (20 if talks > 2 and at_once() else 0) + RECORDING_MIB * max(0, min(LAUNCH, talks - LAUNCH))


def both_ways() -> bool:
    return os.environ.get(ENV_SHORT, "").strip().lower() == "both"


class Drafter:
    """``experts(stage, x, ids, w)`` = the weighted sum of a stage's routed experts; ``embed(ids)`` = the text model's embedding rows."""

    #: one step of :meth:`_chain` in one launch (deepseek_v41_markov.Step); None = torch's three
    step: Any = None
    #: what the drafts are drawn with and from (deepseek_v41_markov.Draws); None = they are always the likeliest tokens
    draws: Any = None

    def __init__(self, text: D.V41Text, settings: Dict[str, Any], experts: Callable[[int, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
                 embed: Callable[[torch.Tensor], torch.Tensor], wide: int, raw: Optional[Callable[[str], torch.Tensor]] = None):
        c, dev = text.cfg, text.device
        self.text, self.experts, self.embed, self.wide = text, experts, embed, int(wide)
        self.raw = raw or text.get                              # (the markov head's two tables are read in their own dtype: 66 MiB each)
        self.block, self.stages, self.top_k = int(settings["dspark_block_size"]), int(settings["num_nextn_predict_layers"]), int(settings["dspark_num_experts_per_tok"])
        self.targets: Tuple[int, ...] = tuple(int(x) for x in settings["dspark_target_layer_ids"])
        #: the ring of the conversation everything outside a recording is about; of every one there may be [conversations, stages, rows, width] (deepseek_v41_step.Fixed)
        self.window = torch.zeros((self.stages, standing_rows(c.window, self.wide, text.back)[2], c.head_dim), dtype=torch.float32, device=dev)
        self.talk, self.talks, self._all = 0, 1, self.window[None]
        self.noise = torch.full((self.block - 1,), int(settings["dspark_noise_token_id"]), dtype=torch.int64, device=dev)
        self.ahead = torch.arange(self.block, device=dev)
        #: who wants the row each draft is picked from: (which draft, the row [1 or n, vocabulary], whose, what the short list would have picked or None); None = nobody (deepseek_v41_meter). The drafts come out of the whole rows then
        self.keep: Optional[Callable[[int, torch.Tensor, Any, Optional[torch.Tensor]], None]] = None
        self.short = short_list()
        self.step = self._one_launch()

    def _one_launch(self) -> Any:
        try:
            w1, w2 = (self.raw(f"mtp.{self.stages - 1}.markov_head.markov_{n}.weight") for n in ("w1", "w2"))
        except KeyError:                                         # (a drafter without this head)
            return None
        return deepseek_v41_markov.of(w1, w2)

    def draw(self, talks: int) -> None:
        """From now on a draft may be drawn from the drafter's own distribution (deepseek_v41_markov.Draws), for as many conversations as there may be. In front of the first recording."""
        try:
            w1, w2 = (self.raw(f"mtp.{self.stages - 1}.markov_head.markov_{n}.weight") for n in ("w1", "w2"))
        except KeyError:
            return
        self.draws = deepseek_v41_markov.draws_of(self.step, talks, self.block, int(w2.shape[0]), w2.device, (w1.dtype, w2.dtype))

    def share(self, talks: int, all: torch.Tensor) -> None:
        """There may be ``talks`` conversations at once, ``all`` = [talks, stages x rows, width]. In front of the first recording."""
        self.talks, self._all = int(talks), all.view(int(talks), *self.window.shape)
        self.turn_to(self.talk)

    def turn_to(self, talk: int) -> None:
        self.talk, self.window = int(talk), self._all[talk]

    def _whose(self, like: torch.Tensor, talk: Any) -> Any:
        return 0 if self.talks == 1 else torch.full_like(like, self.talk) if talk is None else talk

    def read(self, tapped: torch.Tensor, pos: torch.Tensor, talk: Any = None) -> None:
        """The target's streams ``tapped`` [T, targets x hidden] of the tokens at ``pos`` [T] into the windows of their conversations ``talk`` int64 [T] (an int = all of that one; None = :attr:`talk`)."""
        t, c = self.text, self.text.cfg
        x = D.rms(t.lin("mtp.0.main_proj", tapped), t.get("mtp.0.main_norm.weight"), c.eps)
        rope = t.rope[False]
        cs, places = rope.at(pos), Places(pos, int(self.window.shape[1]), self._whose(pos, talk))
        for i in range(self.stages):
            places.put(self._all[:, i], places.ring, raw_rows(t, f"mtp.{i}.attn.", t.lin(f"mtp.{i}.attn.wkv", x), rope, cs))

    def propose(self, token: torch.Tensor, pos: torch.Tensor, talk: Any = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """(int64 [block]: the tokens behind ``token`` [1], which stands at ``pos`` [1] of conversation ``talk`` [1] (as :meth:`read`); fp32 [block]: how sure the checkpoint's confidence head is that each
        stands, given the ones before it)."""
        t, c = self.text, self.text.cfg
        talk = self._whose(pos, talk)
        h = self.embed(torch.cat([token.to(torch.int64), self.noise])).float()[:, None].repeat(1, c.hc, 1)
        pre = F.one_hot(torch.zeros(self.block, dtype=torch.int64, device=h.device), c.hc).float()
        rope = t.rope[False]
        cs = rope.at(pos + self.ahead)
        for i in range(self.stages):
            h, pre, _x = block(t, f"mtp.{i}.", h, pre, lambda x, y, i=i: self._attention(i, y, pos - 1, rope, cs, talk),
                           lambda x, y, i=i: moe(t, f"mtp.{i}.ffn.", x, y, self.top_k, lambda x, ids, w, shared, i=i: self.experts(i, x, ids, w).float() + shared()))
        last = f"mtp.{self.stages - 1}."
        x = t.collapse(h, pre)
        logits = t.lin("head", D.rms(x, t.get(last + "norm.weight"), c.eps)).float()
        ids, near = self._chain(logits[None], token, talk)
        sure = torch.cat([x, near[0].float()], -1) @ t.get(last + "confidence_head.proj.weight").T
        return ids[0], torch.sigmoid(sure[:, 0])

    def propose_for(self, token: torch.Tensor, pos: torch.Tensor, talk: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """:meth:`propose` for several conversations at once: ``token``, ``pos``, ``talk`` [n] -> [n, block] each."""
        with D.few_rows(int(token.shape[0]) * self.block):
            x, logits = self.heads(token, pos, talk)
            ids, near = self._chain(logits, token, talk)
        sure = torch.cat([x.unflatten(0, logits.shape[:2]), near.float()], -1) @ self.text.get(f"mtp.{self.stages - 1}.confidence_head.proj.weight").T
        return ids, torch.sigmoid(sure[..., 0])

    def heads(self, token: torch.Tensor, pos: torch.Tensor, talk: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """(the rows behind the last block [n x block, hidden], what the head says of them, fp32 [n, block, vocabulary])"""
        t, c, n, B = self.text, self.text.cfg, int(token.shape[0]), self.block
        ids = torch.cat([token.to(torch.int64)[:, None], self.noise[None].expand(n, -1)], 1)
        h = self.embed(ids.flatten()).float()[:, None].repeat(1, c.hc, 1)
        pre = F.one_hot(torch.zeros(n * B, dtype=torch.int64, device=h.device), c.hc).float()
        rope, before = t.rope[False], (pos - 1).repeat_interleave(B, output_size=n * B)
        cs = rope.at((pos[:, None] + self.ahead).flatten())
        for i in range(self.stages):
            h, pre, _x = block(t, f"mtp.{i}.", h, pre, lambda x, y, i=i: self._attention(i, y, before, rope, cs, talk, n),
                           lambda x, y, i=i: moe(t, f"mtp.{i}.ffn.", x, y, self.top_k, lambda x, ids, w, shared, i=i: self.experts(i, x, ids, w).float() + shared()))
        last = f"mtp.{self.stages - 1}."
        x = t.collapse(h, pre)
        return x, t.lin("head", D.rms(x, t.get(last + "norm.weight"), c.eps)).float().unflatten(0, (n, B))

    def _chain(self, logits: torch.Tensor, token: torch.Tensor, talk: Any) -> Tuple[torch.Tensor, torch.Tensor]:
        """One draft after the other: ``logits`` fp32 [n, block, vocabulary] = what the head says of the places behind the known tokens ``token`` [n], each by itself; what follows from the token in front of a place is added
        (``markov_head``: a row of w1 times w2), and the likeliest is the draft. -> (int64 [n, block], the rows of w1 [n, block, rank])

        The product goes over all of w2 for every place: 47 us each on a 5090 and 18 more to look the 129 280 sums through, five times a round. Most of them are nothing. So the tokens are taken in groups of :data:`GROUP`, and
        of each group only the one the head likes best goes into the product. Token j shares its group with j + C, j + 2 C and so on (C = the number of groups): the numbers of a vocabulary go by how often its tokens are, the
        frequent ones lie in groups of their own. Another draft than out of the whole vocabulary comes out where the winner stands in a group with a token the head alone likes better. That may cost a draft, never an answer."""
        last = f"mtp.{self.stages - 1}.markov_head."
        w1, w2 = self.raw(last + "markov_w1.weight"), self.raw(last + "markov_w2.weight")
        n, B, V = logits.shape
        out: List[torch.Tensor] = [token.to(torch.int64)]
        near: List[torch.Tensor] = []
        short = self.short and V % GROUP == 0 and V > GROUP
        draws, whose = self.draws, None
        if draws is not None:
            whose = talk.to(torch.int64).flatten() if torch.is_tensor(talk) else torch.full((n,), int(talk), dtype=torch.int64, device=logits.device)
            if self.keep is not None or short:                   # (what they pick from is not the drafter's distribution, or somebody asks how often the likeliest stand)
                draws.none(whose)
                draws = None
        if self.step is not None and self.keep is None and not short and n <= deepseek_v41_markov.MOST:
            tokens = torch.cat([token.to(torch.int64)[None], token.new_zeros((B, n), dtype=torch.int64)])
            for i in range(B):
                self.step(logits[:, i], w1, w2, tokens[i], tokens[i + 1], draws, whose, i)
            return tokens[1:].T.contiguous(), w1.index_select(0, tokens[:B].T.flatten()).to(w2.dtype).unflatten(0, (n, B))
        if short:
            C = V // GROUP
            top, which = logits.reshape(n, B, GROUP, C).max(2)
            cand = which * C + torch.arange(C, device=logits.device)
        for i in range(B):
            near.append(w1.index_select(0, out[-1]).to(w2.dtype))
            if short:
                few = w2.index_select(0, cand[:, i].flatten()).unflatten(0, (n, C))
                at = (top[:, i] + (few @ near[-1][..., None])[..., 0].float()).argmax(-1, keepdim=True)
                pick = cand[:, i].gather(1, at)[:, 0]
            if not short or self.keep is not None:
                row = logits[:, i] + (near[-1] @ w2.T).float()
                best = row.argmax(-1) if draws is None else draws.pick(row, whose, i)
                if self.keep is not None:
                    self.keep(i, row, talk, pick if short else None)
                pick = best
            out.append(pick)
        return torch.stack(out[1:], 1), torch.stack(near, 1)

    def _attention(self, i: int, x: torch.Tensor, at: torch.Tensor, rope: D.Rope, cs, talk: Any, several: int = 1) -> torch.Tensor:
        t, p = self.text, f"mtp.{i}.attn."
        q, own, _qr = queries(t, p, x, rope, cs)
        if several > 1:                                          # every token sees its own conversation's ring and its own block's rows
            near = torch.cat([self._all[:, i][talk], own.unflatten(0, (several, self.block))], 1)
            return attend(t, p, q, near.repeat_interleave(self.block, 0, output_size=several * self.block), at, None, None, None, rope, cs, tail=self.block)
        near = self._all[:, i].index_select(0, talk)[0] if torch.is_tensor(talk) else self._all[talk, i]
        return attend(t, p, q, torch.cat([near, own]), at, None, None, None, rope, cs, tail=self.block)
