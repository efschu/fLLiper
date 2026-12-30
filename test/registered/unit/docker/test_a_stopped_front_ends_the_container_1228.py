# SPDX-License-Identifier: Apache-2.0
"""A server that has stopped ends its container. The front of a P/D server goes on as a process after its STOP and answers 503 to everything; the start script looked at the process alone, so such a server stood there for
good, also under a restart policy.

The script's own last loop runs here, over a front that answers what the front's health page answers (``Front._handle_health_facts``)."""
from __future__ import annotations

import json
import os
import subprocess

import pytest

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "docker", "pdflip-release", "entrypoint.sh")
WHY = "W17 PdFlipGroupDead: group D: /health failed 2x and process_alive=True (a 200 alone is a transport fact)"


def _loop():
    text = open(SCRIPT, encoding="utf-8").read()
    at = text.index("while :; do\n  if ! pgrep -f \"$SUPERVISE_RE\"")
    head = text.rfind("STOPPED=0", 0, at)
    return text[head if head >= 0 else at:]


def _page(state, stop=None):
    return json.dumps({"P": 200, "D": 200 if stop is None else 503, "state": state, "awake": "D", "epoch": 32, "stop": stop, "facts": {"D": {"process_alive": True}}, "unhealthy": {}})


def _run(tmp_path, pages, gone_after=None):
    """The loop; look n finds ``pages[n]`` (the last one from then on; None = no answer), the process is gone after ``gone_after`` looks. -> (rc or None = it still runs, what it said)."""
    for i, p in enumerate(pages):
        if p is not None:
            (tmp_path / f"page{i}").write_text(p)
    pre = f"""
set -Eeuo pipefail
cd {tmp_path}; SUPERVISE_RE=x; SUPERVISE_WHAT=Front; FRONT_PORT=30030; LOGCOPY=/logs; echo 0 > n
say() {{ echo "say $*"; }}
teardown() {{ echo "teardown $1"; }}
pgrep() {{ [ "$(cat n)" -lt {gone_after if gone_after is not None else 10 ** 6} ]; }}
curl() {{ local n; n=$(cat n); [ "$n" -lt {len(pages)} ] || n={len(pages) - 1}; [ -f page$n ] || return 28; cat page$n; }}
sleep() {{ echo $(( $(cat n) + 1 )) > n; [ "$(cat n)" -lt 40 ] || kill -9 $$; }}
"""
    r = subprocess.run(["bash", "-c", pre + _loop()], capture_output=True, text=True, timeout=60)
    return (None if r.returncode < 0 else r.returncode), r.stdout


def test_a_stopped_front_ends_the_container_and_says_why(tmp_path):
    rc, out = _run(tmp_path, [_page("serving")] * 3 + [_page("STOP", WHY)])
    assert rc == 1, "the container stands there for good" if rc is None else out
    assert out.count("teardown front-stopped") == 1 and out.count("SERVER STOPPED") == 2 and WHY in out
    assert "The container ends" in out.splitlines()[-1]


@pytest.mark.parametrize("pages", [[_page("serving")], [_page("flipping")], [_page("warming")], [None], ["not json"], [_page("STOP", WHY), _page("serving")], [_page("STOP", WHY), None]],
                         ids=["serves", "changes", "warms up", "does not answer", "answers something else", "said it once", "said it once and is silent"])
def test_a_front_that_has_not_stopped_goes_on(tmp_path, pages):
    rc, out = _run(tmp_path, pages)
    assert rc is None and out == ""


def test_a_front_that_is_gone_ends_it_as_before(tmp_path):
    rc, out = _run(tmp_path, [_page("serving")], gone_after=3)
    assert rc == 1 and "teardown front-dead" in out and "SERVER STOPPED" not in out


def test_the_page_is_the_fronts_own():
    from flliper.srt.pdflip import front

    text = open(front.__file__, encoding="utf-8").read()
    assert 'results.update({"state": self.state, "awake": self.awake, "epoch": self.epoch,' in text and '"stop": str(self.stop) if self.stop else None' in text
    assert 'self.state = "STOP"' in text
