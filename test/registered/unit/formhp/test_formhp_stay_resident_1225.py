# SPDX-License-Identifier: Apache-2.0
"""nemochonk-422b-1225 (FORMHP-STAY-RESIDENT): the front and the detokenizer lock what they use, once, from the first request on."""
import subprocess
import sys

import pytest

from flliper.srt import formhp_stay_resident as SR
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    monkeypatch.setattr(SR, "_N", {})
    monkeypatch.delenv(SR.ENV, raising=False)


def test_locked_once_a_process_and_only_what_is_touched():
    got = []
    for _ in range(70):
        SR.note("front", lambda f: got.append(f) or 0)
    SR.note("detokenizer", lambda f: got.append(f) or 0)
    assert got == [7, 7]                                    # current | future | ONFAULT: without the last one the start's ballast would be read back


def test_off_refused_and_raising_leave_the_request_alone(monkeypatch):
    assert SR.note("a", lambda f: 12) == 12
    assert SR.note("b", lambda f: 1 / 0) is None
    monkeypatch.setenv(SR.ENV, "0")
    assert SR.note("c", lambda f: pytest.fail("locked")) is None


def test_the_real_call_does_not_fault_in_what_nobody_touches():
    code = ("import mmap,sys; from flliper.srt import formhp_stay_resident as S; m=mmap.mmap(-1, 64<<20)\n"
            "rc=S.note('x'); r=lambda: int([l for l in open('/proc/self/status') if l.startswith('VmRSS')][0].split()[1])\n"
            "a=r(); n=mmap.mmap(-1, 64<<20); b=r(); n[:8<<20]=b'x'*(8<<20); print(rc, b-a, r()-b)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    rc, untouched, touched = map(int, out.stdout.split()[-3:])
    if rc != 0:
        pytest.skip(f"this box refuses mlockall (errno {rc})")
    assert untouched < 4096 and touched >= 8 << 10
