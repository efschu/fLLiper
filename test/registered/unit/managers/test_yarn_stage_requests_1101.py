"""formhp-yarnstages-1101 (B + D): a request's YaRN stage from its prompt length, the stage in the prefix-cache key from stage 2 on, the
crossing of a stage block found among the running requests. CPU only, no scheduler: the helpers on plain request objects."""

from __future__ import annotations

import os
import types

# fix (3): one lookahead figure for the whole process (ys._LA_CACHE); pin it here so the boundaries below are the ones the
# file prices, whatever another test file left in the environment of a shared session
os.environ.setdefault("FLLIPER_FORMHP_YARN_LOOKAHEAD", "8")

from flliper.srt.layers.rotary_embedding import yarn_staged as ys  # noqa: E402


def _req(prompt, out=0, key=None, finished=False):
    r = types.SimpleNamespace(origin_input_ids=[0] * prompt, output_ids=[0] * out, extra_key=key, rid="r")
    r.finished = lambda: finished
    return r


def _active(on):
    ys._ACTIVE["original"], ys._ACTIVE["stages"] = (100, 4) if on else (None, None)


def test_no_staged_rotary_leaves_requests_untouched():
    _active(False)
    r = _req(350, key="salt")
    ys.init_request_stage(r, 350)
    assert r.rope_stage == 1 and r.extra_key == "salt"
    assert ys.crossing_indices([_req(500)]) == []


def test_stage_from_prompt_and_key_namespace():
    _active(True)
    a, b, c = _req(80, key=None), _req(150, key="salt"), _req(399)
    for r in (a, b, c):
        ys.init_request_stage(r, len(r.origin_input_ids))
    assert (a.rope_stage, a.extra_key) == (1, None)                     # stage 1: the key exactly as it was
    assert (b.rope_stage, b.extra_key) == (2, "salt|rope2")
    assert (c.rope_stage, c.extra_key) == (4, "|rope4")
    ys.set_request_stage(b, 3)
    assert b.extra_key == "salt|rope3"                                   # from the remembered base, not stacked
    _active(False)


def test_crossing_indices_find_the_requests_leaving_their_block():
    _active(True)
    r0, r1, r2, r3 = _req(60, 39), _req(60, 40), _req(250, 49), _req(420, 10)
    for r in (r0, r1, r2, r3):
        ys.init_request_stage(r, len(r.origin_input_ids))
    r2.output_ids = [0] * 50                                              # 300 = 3 x 100: stage 3 ends here
    fin = _req(60, 40, finished=True)
    ys.init_request_stage(fin, 60)
    # fix (3): the crossing fires one lookahead EARLY -- 99 + 8 >= 100 is a crossing, the next verify step would land past the
    # block end; 100 / 300 cross as before; the top stage and a finished request never
    assert ys.crossing_indices([r0, r1, r2, r3, fin]) == [0, 1, 2]
    _active(False)
