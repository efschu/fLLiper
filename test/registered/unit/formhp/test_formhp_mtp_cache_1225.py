# SPDX-License-Identifier: Apache-2.0
"""nemochonk-422b-1225 (FORMHP-MTP-CACHE): a part of the MTP head's experts on the card, exchanged behind prompt passes by use."""
import json
import os
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_mtp_cache as MC  # noqa: E402
from flliper.srt.expfmt.kernel_impl import exl3_arena as XA  # noqa: E402
from flliper.srt.models import mistral_large_5 as M  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402
from test_formhp_mtp_exl3_1225 import E, _file, _moe  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def few(monkeypatch, tmp_path):
    monkeypatch.setenv(MC.FILE_ENV, str(tmp_path / "use.json"))
    monkeypatch.setattr(MC, "keep_of", lambda have: min(have, 3))


def _turns(c, until, n=200):
    for _ in range(n):
        c.turn()
        if until():
            return True
        time.sleep(0.01)
    return False


def test_the_wanted_experts_come_with_their_own_bytes(tmp_path):
    f = _file(tmp_path / "a", range(E), 2)
    full, m = _moe(), _moe()
    part = M.mtp_experts_from_exl3(m, f, torch.device("cpu"))
    assert part == 3 and m.experts_x3.num_experts == 3 and int((m.x3_slot >= 0).sum()) == 3
    MC_keep, MC.keep_of = MC.keep_of, lambda have: have
    M.mtp_experts_from_exl3(full, f, torch.device("cpu"))
    MC.keep_of = MC_keep
    c = m.x3_cache
    want = sorted(set(range(E)) - set(c.owner))
    ids = torch.tensor([want] * 40, dtype=torch.int32)
    c.routed(ids)
    assert _turns(c, lambda: sorted(c.owner) == want)                          # MUTANT (no write / no table): the bytes or the slots below differ
    assert not c.dead and c.stats["swaps"] == 3
    for e in range(E):
        s = int(m.x3_slot[e])
        assert (s >= 0) == (e in want)
        if s >= 0:
            assert c.owner[s] == e and all(torch.equal(a[e], b[s]) for a, b in zip(full.experts_x3.tensors(), m.experts_x3.tensors()))


def test_even_use_swings_nothing():
    use = [1 / 6] * 6
    assert MC.plan(use, [0, 1, 2], range(6)) == []
    assert MC.plan([0.0] * 6, [0, 1, 2], range(6)) == []
    assert MC.plan([0.1, 0.2, 0.0, 0.5, 0.0, 0.2], [0, 1, 2], range(6)) == [(2, 3), (0, 5)]


def test_the_next_start_takes_the_ranking(tmp_path):
    p = tmp_path / "use.json"
    p.write_text(json.dumps({"use": [0.0, 0.1, 0.0, 0.5, 0.3, 0.1]}))
    assert MC.choose(range(6), 3, MC.saved_ranking(6)) == [1, 3, 4]
    assert MC.saved_ranking(7) is None and MC.choose(range(6), 3, None) == [0, 2, 4]
    p.write_text("kaputt")
    assert MC.saved_ranking(6) is None


def test_a_failed_read_keeps_what_is_on_the_card(tmp_path):
    slot = torch.tensor([0, 1, -1, -1])
    c = MC.MtpCache(4, [0, 1], range(4), slot, lambda e: 1 / 0, lambda s, t: None)
    c.routed(torch.tensor([[2, 3]] * 20))
    assert _turns(c, lambda: c.dead) and slot.tolist() == [0, 1, -1, -1] and c.turn() == 0


def test_the_plan_books_the_part(tmp_path, monkeypatch):
    from flliper.srt import formhp_construct as FC

    f = _file(tmp_path / "b", range(E), 2)
    monkeypatch.setenv(M.MTP_EXL3_ENV, f)
    assert FC._mtp_exl3_bytes() == -(-os.path.getsize(f) * 3 // E)


def test_keep_of_reads_the_switch(monkeypatch):
    monkeypatch.undo()
    for v, n in (("", 512), ("0", 512), ("256", 256), ("600", 512), ("3", 16), ("x", 512)):
        monkeypatch.setenv(MC.KEEP_ENV, v)
        assert MC.keep_of(512) == n


def test_the_reader_thread_locks_memory_only_through_the_capture_gate(monkeypatch):
    """A page-lock beside a graph recording ended the start. MUTANT (t.pin_memory()): the gate is not asked."""
    from flliper.srt import formhp_capture_gate as CG

    asked = []
    monkeypatch.setattr(CG, "gated_pin", lambda ctor, *a, what="", **kw: asked.append(what) or ctor(*a, **kw))
    t = torch.arange(6, dtype=torch.int16).reshape(2, 3)
    got = MC.on_host(t, True)
    assert asked and torch.equal(got, t) and got.dtype == t.dtype and got.data_ptr() != t.data_ptr()
    src = open(M.__file__).read()
    body = src[src.index("def mtp_experts_from_exl3"):src.index("class MistralLarge5MTP(")]
    assert ".pin_memory()" not in body
