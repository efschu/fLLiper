# SPDX-License-Identifier: Apache-2.0
"""A switch of the exchange that breaks off in the middle inside a RUN of the decode ends the server: behind it the cards' tables disagree. The RUN has three places that take the exchange on by a step -- behind every
round it has read, at its pause (the held COMMIT goes out there) and at its end -- and each logged a warning and went on. CPU: the RUN's own methods over a cascade that does nothing else."""

import contextlib
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.srt.layers.moe import formhp_control as C
from flliper.srt.speculative import formhp_df_run as D
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class Cascade:
    """What a RUN sees of it: a COMMIT is held, the step that would send it raises."""

    def __init__(self, error):
        self.error, self.steps, self._run_commit_wanted, self._run_hold_commit = error, 0, True, True

    def tick(self, grant=True):
        self.steps += 1
        raise self.error("COMMIT torn after an in-place write")


def run(error):
    st, asked = D.DfRun.__new__(D.DfRun), []
    st.counts, st._said, st.lag, st._len0, st.w = {}, set(), 2, None, types.SimpleNamespace()
    st._note_ended = lambda cur, r: None
    st._first_looked_at = lambda *a: None
    m = types.SimpleNamespace(_epoch=0, _decode_epoch=0, _alloc_ub_total=0, _host_free_lb=1 << 20)
    st.cur = types.SimpleNamespace(gen=0, comps={}, g=None, plan=None, m=m, per_round=1, delta=0, mapper_asked=False, te=None, de=None, ple=None, ak=None, ct=None, swap=Cascade(error), swap_asked=False,
                                   ent=types.SimpleNamespace(driver=types.SimpleNamespace(pause_ms=[1.0], request=asked.append)))
    return st, st.cur.swap, asked


def behind_a_round(st):
    st.cur.mapper_asked = True
    with contextlib.suppress(AttributeError):                # (what a real result has beyond the step)
        st.result(None, types.SimpleNamespace(round=7))


WHERE = {"behind a round": behind_a_round, "at the pause": lambda st: st.boundary(None, 7), "at the end": lambda st: st.cancel(None)}


@pytest.mark.parametrize("what", ["FormhpCommitTorn", "FormhpStampRefused"])
@pytest.mark.parametrize("where", sorted(WHERE))
def test_a_switch_that_breaks_off_in_a_run_ends_the_server(where, what):
    st, cascade, _asked = run(getattr(C, what))
    with pytest.raises(getattr(C, what), match="torn"):
        WHERE[where](st)
    assert cascade.steps == 1


@pytest.mark.parametrize("where", sorted(WHERE))
def test_any_other_error_of_the_exchange_is_its_own(where, caplog):
    st, cascade, asked = run(RuntimeError)
    WHERE[where](st)
    assert cascade.steps == 1 and "raised RuntimeError" in caplog.text
    assert asked == (["swap"] if where == "behind a round" else [])         # (the run goes on behind it)
