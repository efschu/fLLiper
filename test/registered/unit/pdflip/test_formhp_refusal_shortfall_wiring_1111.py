# SPDX-License-Identifier: Apache-2.0
"""formhp-refusal-short-1111 wiring pin (Teil A2): ``formhp_kv_elastic.scheduler_tick`` adds the refusal shortfall to
``incoming`` where ``incoming`` is final -- after the kvfloor decision (``used, incoming = cen_eff.used, cen_eff.incoming``),
before ``ex._need_win.note(...)`` and ``ms.step(...)`` -- and the tick's helper ``_refusal_short`` stands next to it.
This pin travels WITH the formhp_kv_elastic.py change (desk patch patch-kvstage-refusal-1111.diff); without that change it
is red by design -- the behaviour tests of the shortfall itself live on, green alone, in
test_formhp_refusal_shortfall_1111.py."""
import os
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt import formhp_kv_elastic as KE  # noqa: E402


def test_scheduler_tick_adds_the_shortfall_where_incoming_is_final():
    src = Path(KE.__file__).read_text(encoding="utf-8")
    tick = src[src.index("def scheduler_tick("):src.index("\ndef ", src.index("def scheduler_tick("))]
    a = tick.index("cen_eff = formhp_kv_floor.decide")
    b = tick.index("incoming = int(incoming) + _refusal_short(sched)")
    c = tick.index("ex._need_win.note(")
    d = tick.index("ms.step(stands, incoming")      # (``stands``: what runs, or the one conversation that rests while nobody asks)
    assert a < b < c < d                            # after the kvfloor decision, before the note and the step
    assert callable(KE._refusal_short)
