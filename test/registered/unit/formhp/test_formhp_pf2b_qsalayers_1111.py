# SPDX-License-Identifier: Apache-2.0
"""pf2b-prefill-1111 review A2 follow-up (review 11.11.): qsa_layers(n) on the stages module.

exec._qsa_layers imports the name from formhp_pf2b_stages and falls back to its own "every 4th layer" list when the name is missing
(the import is inside a try/except). The stages module grew the function on top of families() (the QSA-layer family, the same
id % k == k - 1 rule as p_layer_split.hybrid_families), so the fallback must no longer be the path that answers.

Pinned (CPU):
  * qsa_layers(48) == every 4th layer from the back ((l % 4) == 3), True = QSA/full attention, in layer order;
  * len(qsa_layers(n)) == n for any n;
  * exec._qsa_layers reaches the STAGES function: a recognisable replacement of S.qsa_layers comes through unchanged -- if the
    stages name were missing again, the exec fallback pattern would answer instead and the check would go red.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import pytest

from flliper.srt import formhp_pf2b_stages as S


def test_qsa_layers_is_every_fourth_layer():
    assert S.qsa_layers(48) == [(l % 4) == 3 for l in range(48)]      # True = QSA (full attention), layer order


def test_qsa_layers_length_follows_n():
    for n in (1, 2, 4, 7, 48, 100):
        got = S.qsa_layers(n)
        assert len(got) == n
        assert all(isinstance(x, bool) for x in got)


def test_exec_qsa_layers_goes_through_the_stages_function(monkeypatch):
    from flliper.srt import formhp_pf2b_exec as EX

    assert EX._qsa_layers(48) == S.qsa_layers(48)                     # same list, from the stages function
    monkeypatch.setattr(S, "qsa_layers", lambda n: [i % 2 == 0 for i in range(int(n))])   # recognisable other pattern
    got = EX._qsa_layers(48)
    assert got == [i % 2 == 0 for i in range(48)]                     # handed through: the exec fallback did NOT answer
    assert got != [(l % 4) == 3 for l in range(48)]                   # distinct from the fallback pattern


def test_mutant_broken_stages_function_moves_the_exec_answer():
    """MUTANT: a BROKEN stages function must still move exec's answer (it is read at call time). If exec kept its own copy of the pattern or
    bypassed the stages module, the mutated function would stay invisible and the raises-block would go GREEN against the mutated output -- the
    pytest.raises form catches exactly that. The fallback list [(l % 4) == 3] only answers when the stages call itself raises."""
    from flliper.srt import formhp_pf2b_exec as EX

    orig = S.qsa_layers
    try:
        S.qsa_layers = lambda n: [(l % 2) == 1 for l in range(int(n))]           # a visibly different, working pattern
        assert EX._qsa_layers(48) == [(l % 2) == 1 for l in range(48)]
        with pytest.raises(AssertionError):                                       # the fallback pattern is NOT what answers here
            assert EX._qsa_layers(48) == [(l % 4) == 3 for l in range(48)]

        def _boom(n):
            raise RuntimeError("mutant: stages function broken")

        S.qsa_layers = _boom                                                      # only now exec's own fallback answers
        assert EX._qsa_layers(48) == [(l % 4) == 3 for l in range(48)]
    finally:
        S.qsa_layers = orig
