# SPDX-License-Identifier: Apache-2.0
"""qwen-1224 (pd-v100): the tokenizer manager's process and the detokenizer's freeze what they serve with before the weights are loaded -- no full collection reads it back from the swap in front of somebody's answer."""
import inspect
import os
import subprocess
import sys

import pytest

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")
CODE = """
import gc, logging, sys
logging.basicConfig(stream=sys.stdout, level=20, format="%(message)s")
from flliper.srt.pdflip import gc_instrument as G
keep = [[i] for i in range(200000)]
did = G.freeze_front("tokenizer")
walked = len(gc.get_objects())
ring = []; ring.append(ring); del ring                     # what comes later is collected as ever
print("RESULT", did, gc.get_freeze_count() > 200000, walked < 5000, gc.collect() >= 1, len(keep))
"""


@pytest.mark.parametrize("env,want", [({"FLLIPER_FORMHP": "1"}, "True True True True"), ({"FLLIPER_FORMHP": "1", "FLLIPER_PDFLIP_GC_FREEZE": "0"}, "False False False True"), ({}, "False False False True")])
def test_what_is_there_is_frozen_what_comes_later_is_not(env, want):
    e = {k: v for k, v in os.environ.items() if k not in ("FLLIPER_FORMHP", "FLLIPER_PDFLIP_GC_FREEZE")}
    r = subprocess.run([sys.executable, "-c", CODE], env={**e, **env}, capture_output=True, text=True, timeout=300)
    assert f"RESULT {want} 200000" in r.stdout, r.stdout[-600:] + r.stderr[-1500:]
    assert ("GC-FREEZE frozen=" in r.stdout and "process=tokenizer" in r.stdout) == want.startswith("True")


def test_both_processes_do_it_when_they_hold_what_they_serve_with():
    from flliper.srt.entrypoints import engine
    from flliper.srt.managers import detokenizer_manager as D

    src = inspect.getsource(engine.init_tokenizer_manager)
    assert src.index("initialize_templates(") < src.index('gc_instrument.freeze_front("tokenizer")') < src.index("return tokenizer_manager, template_manager")
    src = inspect.getsource(D.run_detokenizer_process)
    assert src.index("manager = detokenizer_manager_class(server_args, port_args)") < src.index('gc_instrument.freeze_front("detokenizer")') < src.index("manager.event_loop()")
