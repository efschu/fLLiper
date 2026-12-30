# SPDX-License-Identifier: Apache-2.0
"""A prompt goes through all five cards into tables that grow (models/deepseek_v41_tables): four processes compute their blocks, what they send home is written ahead of the state, and every address without memory is looked
at afterwards. (Of its own because of the processes: together with another suite they do not fit into 5 GiB.)"""
import functools
import types

import pytest
import test_deepseek_v41_keep_1227 as KT
from test_deepseek_v41_step_1227 import first_of_equals, torch_forms  # noqa: F401
from test_deepseek_v41_tables_1228 import FEW, world  # noqa: F401
from test_formhp_pd_pipe_1228 import asked, cards, model, server, text_of, through  # noqa: F401


@pytest.mark.parametrize("cards", ["float32"], indirect=True)
def test_long_prompts_through_five_cards(monkeypatch, world, server, cards):  # noqa: F811
    """A long one, a short one that gives its memory back, a long one again and its next question."""
    monkeypatch.setattr(KT, "Fixed", functools.partial(KT.Fixed, tables=world.build))
    x = server(width=76)
    t, k = x.s.fixed.tables, x.keeper

    def turn():
        """The scheduler's, behind an answer: the place goes back."""
        k._land(True)
        k.tick(types.SimpleNamespace(waiting_queue=[], running_batch=None))
        t.vf.sound()
        assert k.closed and t.vf.committed_bytes() == 0

    one, two = text_of(300, 11), text_of(280, 12)
    asked(x, one, 5)
    through(x, 300, cards)
    t.vf.sound()
    assert t.there(0) >= 305 and t.late == 0
    turn()
    assert x.middle.count["pieces"] == 0
    x.ask(text_of(12, 13), 5)
    t.vf.sound()
    assert x.middle.count["pieces"] == 1 and len(x.pipe.pieces) == 1                    # (the main card alone has read the short one)
    assert t.there(0) == 2 * FEW and t.given
    turn()
    _cached, said, _t = asked(x, two, 5)
    p = x.pipe
    assert len(p.pieces) == p.line.count["prompts"] == 2 and sum(q[1] for q in p.pieces[1]) == 280 and p.line.count["given up"] == 0 and not p.failed and not p.lead.off
    assert x.middle.count["pieces"] == 1 and all(r.failed == "" and not r.silent for r in p.reports)
    turn()
    cached, _said = x.ask(two + said + text_of(4, 14), 5)
    t.vf.sound()
    assert cached == 284 and t.late == 0
