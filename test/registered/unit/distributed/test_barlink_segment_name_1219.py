"""The name of a barlink host segment is gone after the bring-up (nemochonk-1219).

Every Form B boot left two 452 988 928 B ``psm_*`` objects in ``/dev/shm``
because the creator unlinked only in ``close()``, which a stopped server never
reaches. ``barlink_segment`` drops the name once every rank is attached; the
transports go through it. CPU only: the segment calls, a real second process
for the stopped-server case, and the transports' source for the call order.
"""

import os
import pathlib
import signal
import subprocess
import sys
import textwrap
import time
from unittest.mock import patch

import pytest

from flliper.srt.distributed.device_communicators import barlink_segment as seg

_DIR = pathlib.Path(seg.__file__).parent


def _in_dev_shm(name: str) -> bool:
    return os.path.exists("/dev/shm/" + name.lstrip("/"))


def test_release_drops_the_name_and_keeps_both_mappings():
    shm = seg.create(1 << 16)
    name = shm.name
    try:
        assert _in_dev_shm(name) and name in seg.pending_names()
        peer = seg.attach(name)
        assert seg.release_name(shm, rank=0, what="t", why="test") is True
        assert not _in_dev_shm(name)
        assert name not in seg.pending_names()
        shm.buf[:4] = b"abcd"
        assert bytes(peer.buf[:4]) == b"abcd"
        peer.buf[4:8] = b"wxyz"
        assert bytes(shm.buf[4:8]) == b"wxyz"
        # Twice, and from close(): never raises, says False.
        assert seg.release_name(shm, rank=0, what="t", why="again") is False
        peer.close()
    finally:
        shm.close()


def test_only_rank_zero_releases():
    shm = seg.create(4096)
    try:
        assert seg.release_name(shm, rank=1, what="t", why="peer") is False
        assert _in_dev_shm(shm.name)
        assert seg.release_name(None, rank=0, what="t", why="none") is False
    finally:
        assert seg.release_name(shm, rank=0, what="t", why="end") is True
        shm.close()


def test_attach_does_not_register_with_the_resource_tracker():
    shm = seg.create(4096)
    try:
        calls = []
        with patch(
            "multiprocessing.resource_tracker.register",
            lambda *a, **k: calls.append(a),
        ):
            peer = seg.attach(shm.name)
        assert calls == []
        peer.close()
    finally:
        seg.release_name(shm, rank=0, what="t", why="end")
        shm.close()


def test_a_bring_up_that_raises_leaves_no_name_behind():
    # The process creates, never reaches the barrier, and ends with an error.
    code = textwrap.dedent(
        """
        from flliper.srt.distributed.device_communicators import barlink_segment as seg
        shm = seg.create(1 << 16)
        print(shm.name, flush=True)
        raise SystemExit(3)
        """
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
    )
    assert out.returncode == 3, out.stderr[-400:]
    name = out.stdout.strip().splitlines()[-1]
    assert name and not _in_dev_shm(name)


@pytest.mark.parametrize("released", [True, False])
def test_a_killed_server_leaves_a_name_only_without_the_release(released):
    # SIGKILL = what the ranks get from `docker stop`: no close(), no exit hook.
    code = textwrap.dedent(
        f"""
        import time
        from flliper.srt.distributed.device_communicators import barlink_segment as seg
        shm = seg.create(1 << 16)
        if {released!r}:
            seg.release_name(shm, rank=0, what="t", why="test")
        print(shm.name, flush=True)
        time.sleep(600)
        """
    )
    p = subprocess.Popen(
        [sys.executable, "-c", code], stdout=subprocess.PIPE, text=True,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), start_new_session=True,
    )
    name = ""
    try:
        name = p.stdout.readline().strip()
        assert name
        # The whole session, the resource tracker included (as in the container).
        os.killpg(p.pid, signal.SIGKILL)
        p.wait(timeout=30)
        time.sleep(0.3)
        assert _in_dev_shm(name) is (not released)
    finally:
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGKILL)
        if name and _in_dev_shm(name):
            os.unlink("/dev/shm/" + name.lstrip("/"))


@pytest.mark.parametrize("module", ["barlink_host.py", "barlink_shm.py"])
def test_both_transports_release_after_the_bring_up_barrier(module):
    src = (_DIR / module).read_text()
    assert "shared_memory.SharedMemory(" not in src
    create = src.index("barlink_segment.create(total)")
    attach = src.index("barlink_segment.attach(name[0])")
    barrier = src.index("bring-up barrier")
    release = src.index("self._name_released = barlink_segment.release_name(")
    assert create < attach < barrier < release
    # close() does not unlink a second time on its own.
    assert "self._shm.unlink()" not in src
