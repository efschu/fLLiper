# SPDX-License-Identifier: Apache-2.0
"""Where the vectors of the three-card plan come from, for the tests that pin them.

One expert in every layer costs a card the same wherever it lies: three matrices of 2560 x 640 at 4 bits with an FP8 scale per 16 values, 48 layers = 126.5625 MiB. So a card holds, in every layer, the whole
experts its budget leaves behind its posts, and the CPU has the rest of the 512. :func:`follows` holds a solved plan against that; the vectors themselves stand in the tests, so that a post nobody asked for
moves a number somebody has to explain.

What moved the vectors of 31.10. (``regr-1031``) until 25.12., found by solving the same inputs on 62 states of the tree in between, and what each is in experts:

  =============  ==========  ====================================================================================  =========================================
  43a062a42e     01.11.      the 3080s' ring for cold experts holds a wave of 64 instead of 32 (96 places more)      253.1 MiB on each 3080 = 2.00 experts
  b2d59dba85     06.11.      the copy-ahead's three slot pairs of 32 experts are a post of the 5090's                254 MiB on the 5090 = 2.01
  60c6c2f799     10.11.      the 3080s' recorded prefill pieces are a post, 60 MiB until a start has measured them   60 MiB on each 3080 = 0.47
  4d86573035 ..  Dec.        small posts of the 5090's                                                               18 MiB = 0.14
  =============  ==========  ====================================================================================  =========================================

The 5090 had 0.45 of an expert left over, the 3080s 0.41 and 0.39: 2.15 fewer is two whole ones there, 2.47 is three here. (That is the plan under conftest's settings, which hold later rules off. The one a
server solves has two more steps: test_formhp_load_seams_wp11c_p1025, ``test_plan_is_the_real_solver_plan``.)"""
from __future__ import annotations

EXPERTS = 512
#: MiB of one expert in all 48 layers
EXPERT_MIB = 3 * 2560 * 640 * (1 / 2 + 1 / 16) * 48 / 2**20


def left(boot) -> list:
    """Per card, the experts a layer its budget has room for behind its posts, with the fraction."""
    return [(float(c.budget_mib) - 1024.0 * float(f)) / EXPERT_MIB for c, f in zip(boot.plan.cards, boot.plan.fixed_gib)]


def follows(boot) -> bool:
    """The capacity is what the budgets and the posts leave, in whole experts, and the CPU has the rest."""
    whole = [int(x) for x in left(boot)]
    want = {**dict(enumerate(whole)), len(whole): EXPERTS - sum(whole)}
    assert dict(boot.capacity) == want, (dict(boot.capacity), want, left(boot))
    return True
