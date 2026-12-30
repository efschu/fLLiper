# SPDX-License-Identifier: Apache-2.0
"""formhp-drvroom-1027: a non-torch mapping (memory saver tms_set_spans: KV grow, FILL, a room give-back) never runs into the
driver's last MiB while torch's allocator cache holds unused VRAM -- the cache is handed back first.

Urgent 27.10.: formb91 (7af1747e2, boot_..._1027_084508) PDFLIP-VRAM-PEAK card_free_mib=67 (20 of 155
samples below 400); log line 3165 "phase=round ... card_free_start_mib=715 ... transient_mib=944" -- a decode round grew torch's
pool, the cache then held the card (free 67 from there on, line 3300 ff.) and every later cuMemCreate of the saver ran beside it.
The hard limit is near-OOM, less than 400 MiB, or an allocation that does not fit.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt.pdflip import d_seat_vram as D
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

MIB = 1 << 20


class _Spans(D.TmsSpans):
    def __init__(self, mapped, free, cache):
        self._mapped, self.free, self.cache, self.trims, self.calls = mapped, free, cache, 0, []
        self._set = lambda *a: 0
        self._info = object()

    def info(self, ptr):
        return D.AllocInfo(1 << 40, self._mapped, 0, True)

    def _driver_free(self):
        return self.free

    def _trim_cache(self):
        self.trims += 1
        self.free += self.cache
        self.cache = 0


def test_formb91_a_mapping_beside_a_full_cache_trims_it_first():
    s = _Spans(mapped=100 * MIB, free=67 * MIB, cache=900 * MIB)
    assert s.set_spans(0x1000, [(0, 300 * MIB)], now=True) == 0  # grows 200 MiB
    assert s.trims == 1 and s.free == 967 * MIB


def test_room_enough_or_a_shrink_never_trims():
    s = _Spans(mapped=100 * MIB, free=2000 * MIB, cache=900 * MIB)
    s.set_spans(0x1000, [(0, 300 * MIB)], now=True)
    assert s.trims == 0
    t = _Spans(mapped=300 * MIB, free=10 * MIB, cache=900 * MIB)
    t.set_spans(0x1000, [(0, 100 * MIB)], now=True)  # an unmap frees: nothing to make room for
    assert t.trims == 0


def test_the_line_is_the_near_oom_400_plus_the_growth():
    assert D.DRIVER_ROOM_MIB == 400
    s = _Spans(mapped=0, free=(400 + 199) * MIB, cache=500 * MIB)
    s.set_spans(0x1000, [(0, 200 * MIB)], now=True)
    assert s.trims == 1
    s2 = _Spans(mapped=0, free=(400 + 200) * MIB, cache=500 * MIB)
    s2.set_spans(0x1000, [(0, 200 * MIB)], now=True)
    assert s2.trims == 0


# ---- formhp-privpool-1102: the kept pass pool is dropped when the trim could not make room (NF 230v OOM) ----
class _SpansPF(_Spans):
    """cache = general cache the trim returns; pool = the kept pass pool's reserved bytes that only release() + trim frees."""
    def __init__(self, mapped, free, cache, pool):
        super().__init__(mapped, free, cache)
        self.pool, self.released = pool, 0

    def _trim_cache(self):
        self.trims += 1
        self.free += self.cache + self.released
        self.cache, self.released = 0, 0


def _install_pool(monkeypatch, spans, pass_active=False):
    from flliper.srt import formhp_pfpool as PP

    def release(why="give-back"):
        if pass_active or not spans.pool:
            return 0
        n, spans.pool = spans.pool, 0
        spans.released = n
        return n
    monkeypatch.setattr(PP, "release", release)


def test_privpool_a_mapping_the_trim_could_not_relieve_drops_the_kept_pass_pool(monkeypatch):
    s = _SpansPF(mapped=0, free=450 * MIB, cache=0, pool=1658 * MIB)           # the 230v shape: free beside the line, nothing returnable in the general cache
    _install_pool(monkeypatch, s)
    assert s.set_spans(0x1000, [(0, 64 * MIB)], now=True) == 0                  # a 64 MiB step of the KV grow
    assert s.trims == 2 and s.pf_releases == 1 and s.free == (450 + 1658) * MIB and s.pool == 0


def test_privpool_nothing_is_dropped_when_the_trim_made_room_or_during_a_pass_or_with_the_notaus(monkeypatch):
    s = _SpansPF(mapped=0, free=450 * MIB, cache=900 * MIB, pool=1658 * MIB)    # the general cache relieves it: the pool stays
    _install_pool(monkeypatch, s)
    s.set_spans(0x1000, [(0, 64 * MIB)], now=True)
    assert s.trims == 1 and getattr(s, "pf_releases", 0) == 0 and s.pool == 1658 * MIB
    p = _SpansPF(mapped=0, free=450 * MIB, cache=0, pool=1658 * MIB)            # a pass in flight: release() answers 0, nothing is dropped (the floor of formhp-drvroom-floor-1109 then refuses:
    _install_pool(monkeypatch, p, pass_active=True)                            # 450 - 64 = 386 MiB < the 400 MiB near-OOM line -- the hard line of the rule 24.10.; review-capgate-1110)
    assert p.set_spans(0x1000, [(0, 64 * MIB)], now=True) == D.ROOM_REFUSED_RC and getattr(p, "pf_releases", 0) == 0 and p.pool == 1658 * MIB
    monkeypatch.setenv("FLLIPER_FORMHP_DRVROOM_RELEASE_PF", "0")
    q = _SpansPF(mapped=0, free=450 * MIB, cache=0, pool=1658 * MIB)
    _install_pool(monkeypatch, q)
    q.set_spans(0x1000, [(0, 64 * MIB)], now=True)
    assert q.pool == 1658 * MIB and getattr(q, "pf_releases", 0) == 0


def test_privpool_an_error_in_the_release_never_raises_and_is_no_check_failure(monkeypatch):
    """review-capgate-1110 (was: ... never_stops_the_mapping, red since the floor of formhp-drvroom-floor-1109): a release error is swallowed IN ``_release_kept_pass_pool`` (it never raises out
    of ``set_spans``) and is no CHECK failure; the release only runs when the mapping stays under the line after the trim, and a failed release frees nothing -> the mapping gets the floor's
    verdict (rc -12, one refusal)."""
    from flliper.srt import formhp_pfpool as PP

    monkeypatch.setattr(PP, "release", lambda why="x": (_ for _ in ()).throw(RuntimeError("no pool")))
    s = _SpansPF(mapped=0, free=450 * MIB, cache=0, pool=1658 * MIB)
    assert s.set_spans(0x1000, [(0, 64 * MIB)], now=True) == D.ROOM_REFUSED_RC
    assert s._pf_rel_err is True and getattr(s, "room_check_failed", 0) == 0 and s.room_refusals == 1
