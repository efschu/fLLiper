# SPDX-License-Identifier: Apache-2.0
"""PF2b: the first stage pass of a request sends its beginning -- keys and values, indexer keys, states -- to the other cards. If the same pass still loads that beginning out of host RAM, what is sent has to wait for it. CPU only, on
the executor's own harness (test_formhp_pf2b_exec_1109).

A layer's keys and values wait for their step of a load where they are asked for (``get_key_buffer``), a state waits by itself. The rows of a streamed pool come straight out of the host copy and the indexer keys straight out of their
pool: past both."""

import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_pf2b_exec_1109 as XT  # noqa: E402
from flliper.srt import formhp_pf2b_exec as X  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

for _n in [n for n in dir(XT) if type(getattr(XT, n)).__name__ == "FixtureFunctionDefinition"]:
    globals()[_n] = getattr(XT, _n)                    # (the harness's own fixtures: routes, budgets, the executor's reset)


class Pools(XT.FakePools):
    """The harness's pools behind the real question. ``under_way``: the rows come when somebody waits for them."""

    behind_the_load = X.HostPools.behind_the_load

    def __init__(self, under_way):
        super().__init__()
        self.waits = 0
        self.rtp = types.SimpleNamespace(wait_for_hicache_load_complete=self._wait)
        if not under_way:
            self._land()

    def _land(self):
        self.k[:], self.v[:] = 7.0, 8.0

    def _wait(self):
        self.waits += 1
        self._land()


def _sent(monkeypatch, pools, prefix):
    out = []
    monkeypatch.setattr(X, "send_bytes", lambda snd, u, buf, arg, check=None: out.append(buf.clone()))
    ex, ep, *_ = XT.make([("5090", 0, 3), ("3080a", 3, 8)], swap=XT.FakeSwap())
    ep.rest_rows = 100
    env = ex.env_factory()
    env.pools = pools
    ex.env_factory = lambda: env
    assert ex.on_forward(XT.MR, XT.batch([8, 4], prefix=prefix)) is not None
    return out


def test_a_beginning_that_is_still_loaded_is_sent_when_it_has_come(monkeypatch):
    """MUTANT: nobody waits; the other cards compute on what was in the rows before."""
    there, coming = Pools(False), Pools(True)
    a = _sent(monkeypatch, there, [16, 0])
    b = _sent(monkeypatch, coming, [16, 0])
    assert len(a) == len(b) == 1 and torch.equal(a[0], b[0]) and coming.waits == 1


@pytest.mark.parametrize("prefix, waits", [([0, 0], 0), ([16, 0], 1), ([16, 16], 1)])
def test_a_pass_waits_once_and_only_for_a_beginning(monkeypatch, prefix, waits):
    pools = Pools(True)
    assert len(_sent(monkeypatch, pools, prefix)) == sum(p > 0 for p in prefix)
    assert pools.waits == waits


def test_the_hosts_pools_ask_the_state_pool():
    """The real pools: whoever has no such pool (another kind of model) waits for nothing."""
    asked = []
    X.HostPools.behind_the_load(types.SimpleNamespace(rtp=types.SimpleNamespace(wait_for_hicache_load_complete=lambda: asked.append(1))))
    X.HostPools.behind_the_load(types.SimpleNamespace(rtp=object()))
    assert asked == [1]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
