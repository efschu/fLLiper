"""pd-v100 B1 (21.12.2026): the stage hand-over of the V100 prefill group (formhp_pdv100_link): a ring of slots in ONE shared host block,
stage 1 puts a chunk's streams, stage 2 gets them in order -- here two threads over a file-backed block (a second process maps the same
pages the same way). Pinned: every chunk arrives once, in order, with its rows / first position / request / last flag; a producer two
slots ahead waits for the consumer; a ring of one slot works; a full ring times out by name."""

from __future__ import annotations

import threading

import pytest
import torch

from flliper.srt import formhp_pdv100_link as LK
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _chunks(n=7, s=3, d=16):
    g = torch.Generator().manual_seed(2)
    return [(torch.randn(5 + 3 * i, s, d, generator=g).half(), 100 * i) for i in range(n)]


@pytest.mark.parametrize("slots", [1, 2, 4])
def test_chunks_arrive_once_in_order(tmp_path, slots):
    path = str(tmp_path / f"link{slots}.blk")
    prod = LK.Link.create(path, slots, 40, 3, 16)
    cons = LK.Link.attach(path, slots, 40, 3, 16)
    chunks = _chunks()
    got = []

    def consume():
        for _ in chunks:
            got.append(cons.get(timeout=30))

    th = threading.Thread(target=consume)
    th.start()
    for i, (x, first) in enumerate(chunks):
        prod.put(x, first, rid=77, last=(i == len(chunks) - 1), timeout=30)
    th.join(30)
    assert len(got) == len(chunks)
    for (x, first), (y, f2, rid, last) in zip(chunks, got):
        assert torch.equal(x, y) and f2 == first and rid == 77
    assert [g[3] for g in got] == [False] * (len(chunks) - 1) + [True]
    cons.close()
    prod.close()


def test_full_ring_times_out_by_name(tmp_path):
    path = str(tmp_path / "full.blk")
    prod = LK.Link.create(path, 2, 8, 3, 16)
    x = torch.zeros(4, 3, 16).half()
    prod.put(x, 0)
    prod.put(x, 4)
    with pytest.raises(LK.LinkTimeout, match="not FREE"):
        prod.put(x, 8, timeout=0.2)
    prod.close()


def test_streams_too_long_refused(tmp_path):
    prod = LK.Link.create(str(tmp_path / "x.blk"), 1, 8, 3, 16)
    with pytest.raises(ValueError, match="do not fit"):
        prod.put(torch.zeros(9, 3, 16).half(), 0)
    prod.close()


def test_mutant_consumer_never_frees_is_caught(tmp_path, monkeypatch):
    import inspect
    import textwrap

    src = textwrap.dedent(inspect.getsource(LK.Link.get))
    old = "_STATE.pack_into(self._hdr_view(i), 0, FREE)"
    assert old in src
    ns = dict(LK.__dict__)
    exec(compile(src.replace(old, "pass", 1), "<mutant get>", "exec"), ns)
    monkeypatch.setattr(LK.Link, "get", ns["get"])
    path = str(tmp_path / "m.blk")
    prod = LK.Link.create(path, 1, 40, 3, 16)
    cons = LK.Link.attach(path, 1, 40, 3, 16)
    x = torch.zeros(4, 3, 16).half()
    prod.put(x, 0)
    cons.get(timeout=5)
    with pytest.raises(LK.LinkTimeout):
        prod.put(x, 4, timeout=0.3)
    prod.close()
    cons.close()
