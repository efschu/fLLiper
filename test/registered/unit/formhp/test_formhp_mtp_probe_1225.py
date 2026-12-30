# SPDX-License-Identifier: Apache-2.0
"""nemochonk-422b-1225 (FORMHP-MTP-PROBE): counts and rows of the MTP head for the comparison of other weights."""
import glob
import os
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch  # noqa: E402

from flliper.srt import formhp_mtp_probe as P  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _files(d, n):
    for _ in range(100):
        f = sorted(glob.glob(os.path.join(d, "*.pt")))
        if len(f) >= n and all(os.path.getsize(x) for x in f):
            time.sleep(0.05)
            return f
        time.sleep(0.05)
    raise AssertionError("no file")


def test_counts_add_up(tmp_path):
    p = P.Probe(8, "cpu", str(tmp_path))
    p.routed(torch.tensor([[1, 2], [2, 7]], dtype=torch.int32))
    p.routed(torch.tensor([[2, 0]], dtype=torch.int32))
    assert p.count.tolist() == [1, 1, 3, 0, 0, 0, 0, 1] == p.count_decode.tolist()
    p.routed(torch.full((P.DECODE_ROWS + 1, 1), 5))                             # a prompt's pass
    assert int(p.count[5]) == P.DECODE_ROWS + 1 and int(p.count_decode[5]) == 0


def test_a_row_is_judged_by_the_next_token_of_its_own_request(tmp_path):
    p, ids = P.Probe(4, "cpu", str(tmp_path)), torch.arange(100, 107)
    x = torch.arange(7.0)[:, None]
    assert p.sample(ids, [4, 3], x, -x) == 5
    d = torch.load(_files(str(tmp_path), 1)[0])
    assert d["at"].tolist() == [0, 1, 2, 4, 5] and d["next"].tolist() == [101, 102, 103, 105, 106]      # rows 3 and 6 end their request
    assert d["x0"][:, 0].tolist() == [0, 1, 2, 4, 5] and d["res"][:, 0].tolist() == [0, -1, -2, -4, -5]


def test_limits_and_a_shape_it_does_not_know(tmp_path):
    p = P.Probe(4, "cpu", str(tmp_path))
    n = P.ROWS * 3 + 1
    assert p.sample(torch.arange(n), [n], torch.zeros(n, 2), torch.zeros(n, 2)) <= P.ROWS
    assert p.sample(torch.arange(5), [4], torch.zeros(5, 2), torch.zeros(5, 2)) == 0 and not p.dead
    p.rows = P.MAX_ROWS
    assert p.sample(torch.arange(9), [9], torch.zeros(9, 2), torch.zeros(9, 2)) == 0


def test_off_by_itself(monkeypatch):
    monkeypatch.delenv(P.ENV, raising=False)
    assert not P.on()


def _asked(monkeypatch, n, mode="drop"):
    monkeypatch.setenv(P.KEEP_ENV, str(n))
    monkeypatch.setenv(P.MODE_ENV, mode)


def test_fewer_experts_by_their_uses_and_back(tmp_path, monkeypatch):
    p = P.Probe(4, "cpu", str(tmp_path))
    _asked(monkeypatch, 2)
    assert not p.keep() and p.mul.tolist() == [1, 1, 1, 1]                      # no ranking yet
    p.count += torch.tensor([10, 40000, 5, 30000])
    assert p.keep() and p.mul.tolist() == [0, 1, 0, 1] and p.bar.tolist() == [0, 0, 0, 0] and not p.keep()
    assert p.weigh(torch.tensor([[1, 2]], dtype=torch.int32), torch.tensor([[0.7, 0.3]])).tolist()[0][1] == 0.0
    p.count += torch.tensor([0, 0, 10 ** 6, 0])                                 # counted while two were shut: ranks nothing
    _asked(monkeypatch, 3, "reroute")
    assert p.keep() and p.bar.tolist() == [0, 0, float("-inf"), 0] and p.mul.tolist() == [1, 1, 1, 1]
    _asked(monkeypatch, 0)
    assert p.keep() and p.bar.tolist() == [0] * 4 and p.mul.tolist() == [1] * 4


def test_the_rest_of_the_arena_is_locked_and_a_refusal_is_only_named(monkeypatch):
    from flliper.srt.layers.moe import formhp_cold_stream as CS

    monkeypatch.delenv(CS.LOCK_REST_ENV, raising=False)
    seen = []
    assert CS.lock_rest([(4096, 8192), (16384, 4096)], lambda a, b: seen.append((a, b)) or 0) == 12288 and len(seen) == 2
    assert CS.lock_rest([(4096, 8192), (16384, 4096)], lambda a, b: 12 if a == 4096 else 0) == 4096
    monkeypatch.setenv(CS.LOCK_REST_ENV, "0")
    assert CS.lock_rest([(4096, 8192)], lambda a, b: 1 / 0) == 0
