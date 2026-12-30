# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1222 (found by the line anzeige on the 422B): a further partner's tier (4 = seat 3, a V100) is called peer3 wherever a tier is named.

``TIER_NAME.get(4, 4)`` gave "4": ``.get`` does not reach the class's ``__missing__``, and formhp_swap_cascade's own ``TIER_NAME`` is a plain dict of the v2 four, where ``[4]``
would raise. So moves_by_dir and FORMHP-SWAP-DIR said "4>host". Without a further partner nothing changes."""
import os
import re

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_placement as P  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def test_the_directions_name_every_partner():
    from flliper.srt.layers.moe import formhp_swap_cascade as S

    v2 = [(0, 1, P.TIER_CPU, 0, P.TIER_HOST, 2), (0, 2, P.TIER_PEER1, 1, P.TIER_HOST, 0), (0, 3, P.TIER_HOST, 5, P.TIER_PEER2, 7), (1, 3, P.TIER_HOST, 5, P.TIER_PEER2, 7)]
    out = S.move_directions(v2)
    assert set(out) == set(S.DIRECTIONS) and {k: v for k, v in out.items() if v} == {"cpu>host": 1, "peer1>host": 1, "host>peer2": 2}
    a, b = P.peer_tier(2), P.peer_tier(3)
    assert (a, b) == (4, 5)
    out = S.move_directions(v2 + [(2, 1, a, 0, P.TIER_HOST, 0), (2, 2, P.TIER_HOST, 0, b, 1), (2, 4, a, 0, b, 1), (3, 1, a, 3, P.TIER_HOST, 0)])
    assert {k: v for k, v in out.items() if k not in S.DIRECTIONS} == {"peer3>host": 2, "host>peer4": 1, "peer3>peer4": 1}
    assert S.move_directions([]) == dict.fromkeys(S.DIRECTIONS, 0)


@pytest.mark.parametrize("tier, name", [(0, "host"), (1, "peer1"), (2, "peer2"), (3, "cpu"), (4, "peer3"), (5, "peer4"), (-1, "-1"), ("x", "x"), (None, "None")])
def test_the_label_of_a_tier(tier, name):
    assert P.tier_label(tier) == name


def test_the_label_takes_another_word_for_a_code_without_a_name():
    assert P.tier_label(-1, "tier-1") == "tier-1" and P.tier_label(4, "tier4") == "peer3"
    assert len(P.TIER_NAME) == 4                                                    # naming a partner puts nothing into the table


def test_no_get_on_the_tier_names_is_left():
    root = os.path.dirname(P.__file__)
    left = []
    for d, _, fs in os.walk(root, followlinks=True):
        for f in fs:
            if not f.endswith(".py"):
                continue
            src = open(os.path.join(d, f), encoding="utf-8").read()
            names = {"TIER_NAME", "_TIER_NAME"} | ({"_NAME"} if re.search(r"^_NAME = _TIER_NAME", src, re.M) else set())
            left += [(f, ln + 1) for ln, x in enumerate(src.splitlines()) if re.search(r"\b(?:" + "|".join(names) + r")\.get\(", x) and "wrote" not in x]
    assert not left, left
