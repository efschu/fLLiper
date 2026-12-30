"""formhp-pf2b-runner-1108 S1f part 3: the owner's row -> expert assignment on the card (formhp_pf2b_route.owner_route).

* equal to a plain-Python reference: compacted rows in order, -1 padded; ids / weights masked to the owned experts; per-expert counts;
  the row count;
* shapes depend only on (T, K, E, max_rows), never on the ids (two different windows, same shapes) -- enqueue-able ahead, graph-capturable;
* the module has no host-reading op (.item / .tolist / nonzero / unique / masked_select) -- the named danger direction.
"""

from __future__ import annotations

import ast
import inspect

import torch

from flliper.srt import formhp_pf2b_route as RT
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _ref(ids, w, owner_of, card, max_rows):
    T, K = ids.shape
    rows, rid, rw = [], [], []
    counts = [0] * owner_of.shape[0]
    for t in range(T):
        own = [int(owner_of[int(ids[t, k])]) == card for k in range(K)]
        for k in range(K):
            if own[k]:
                counts[int(ids[t, k])] += 1
        if any(own):
            rows.append(t)
            rid.append([int(ids[t, k]) if own[k] else -1 for k in range(K)])
            rw.append([float(w[t, k]) if own[k] else 0.0 for k in range(K)])
    n = len(rows)
    rows += [-1] * (max_rows - n)
    rid += [[-1] * K] * (max_rows - n)
    rw += [[0.0] * K] * (max_rows - n)
    return rows, rid, rw, counts, n


def test_equals_reference_for_several_owners():
    g = torch.Generator().manual_seed(7)
    T, K, E = 300, 10, 64
    ids = torch.randint(0, E, (T, K), generator=g, dtype=torch.int32)
    w = torch.rand(T, K, generator=g)
    owner_of = torch.randint(0, 5, (E,), generator=g)
    for card in range(5):
        r = RT.owner_route(ids, w, owner_of, card, max_rows=320)
        rows, rid, rw, counts, n = _ref(ids, w, owner_of, card, 320)
        assert r.rows.tolist() == rows and r.ids.tolist() == rid
        assert torch.allclose(r.w, torch.tensor(rw)) and r.counts.tolist() == counts and int(r.n_rows) == n


def test_shapes_do_not_depend_on_the_ids():
    E = 64
    owner_of = torch.arange(E) % 5
    a = RT.owner_route(torch.zeros(128, 10, dtype=torch.int32), torch.ones(128, 10), owner_of, 3, 128)           # nobody hit
    b = RT.owner_route(torch.full((128, 10), 3, dtype=torch.int32), torch.ones(128, 10), owner_of, 3, 128)       # every row hit
    assert all(x.shape == y.shape for x, y in zip(a, b))
    assert int(a.n_rows) == 0 and int(b.n_rows) == 128 and a.rows.tolist() == [-1] * 128


def test_no_host_reading_op_in_the_module():
    tree = ast.parse(inspect.getsource(RT))
    bad = {"item", "tolist", "nonzero", "unique", "masked_select", "cpu", "numpy"}
    used = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)} | {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    assert not (bad & used), bad & used
