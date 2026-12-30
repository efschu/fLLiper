"""formhp-nanguard-flag-1105: the nan-guard writes one persistent device flag byte per check site and reads the buffer
back lagged (cadence + round boundary + cascade tick) instead of copy/event/queue/metadata per call.

CPU-only: the device flag buffer, the pinned ring and the CUDA events are faked (same style as
test_nan_guard_async_1102.py); the reduce write (``torch.all(torch.isfinite(t), out=slot)``) is REAL. The parts that only
run on a card (real isfinite reduction on a CUDA tensor, real events, the host-us order of magnitude) are the
``@cuda`` cases below -- they run in the boot window, not on a desktop.
"""
import collections

import pytest
import torch

from flliper.srt.layers import nan_guard as G


class _Ev:
    """Fake CUDA event: starts unfinished, the test flips ``done`` when the 'GPU' has passed the copy."""

    all_created = []

    def __init__(self, done=False):
        self.done = done
        self.recorded = 0
        _Ev.all_created.append(self)

    def record(self):
        self.recorded += 1

    def query(self):
        return self.done

    def synchronize(self):
        self.done = True


def _setup(monkeypatch, arm_every=4):
    """Flag path ON on a faked CUDA: fake events, plain (unpinned) ring on CPU, no capture."""
    G._reset_for_tests(True)
    monkeypatch.delenv("FLLIPER_NAN_GUARD_FLAG", raising=False)
    monkeypatch.delenv("FLLIPER_NAN_GUARD_ASYNC", raising=False)
    monkeypatch.setenv("FLLIPER_NAN_GUARD_FLAG_ARM", str(arm_every))
    monkeypatch.setenv("FLLIPER_NAN_GUARD_SMALL_ROWS", "0")          # qwen-1224: every look, also of the few rows here (which looks a small pass does without: test_formhp_small_pass_costs_1224)
    monkeypatch.setattr(G, "_gated_pin", lambda ctor, *a, what=None, **kw: ctor(*a, **kw))
    monkeypatch.setattr(G.torch.cuda, "Event", _Ev)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    _orig = torch.isfinite
    monkeypatch.setattr(G.torch, "isfinite", lambda x: _orig(x._t) if isinstance(x, _T) else _orig(x))
    _sum = torch.sum
    monkeypatch.setattr(G.torch, "sum", lambda x, **kw: _sum(x._t if isinstance(x, _T) else x, **kw))
    _Ev.all_created = []
    return G


class _T:
    """Fake CUDA tensor: real values on the CPU, is_cuda/device claim the CUDA path."""

    is_cuda = True
    device = torch.device("cpu")

    def __init__(self, values):
        self._t = torch.tensor(values, dtype=torch.float32)

    def numel(self):
        return self._t.numel()

    def dim(self):
        return self._t.dim()

    @property
    def shape(self):
        return self._t.shape


class _FB:
    def __init__(self, n=1, depth=777):
        self.seq_lens_cpu = torch.tensor([depth])
        self.rids = ["r%d" % n]
        self.forward_mode = None


NAN = float("nan")
INF = float("inf")


def _finish_reads():
    """Let every pending fake event 'complete' and read the finished copies."""
    for ev in _Ev.all_created:
        ev.done = True
    G._flag_poll()


def test_nan_on_one_site_reports_that_site_with_its_tag_and_layer(monkeypatch, caplog):
    _setup(monkeypatch)
    fb1, fb2 = _FB(1), _FB(2)
    assert G.check("mlp_out", _T([1.0, NAN]), 7, fb1) is True       # lagged path: the check itself stays True
    assert G.check("mlp_in", _T([1.0]), 8, fb1) is True
    assert G.check("mlp_out", _T([1.0]), 8, fb1) is True            # new fb: the boundary arm reads round 1
    assert G.check("mlp_in", _T([1.0]), 0, fb2) is True
    assert len(G._FP["q"]) >= 1
    with caplog.at_level("ERROR"):
        _finish_reads()
    assert G.hits() == {("mlp_out", 7): 1}                          # right site, not the neighbours
    msg = " ".join(r.getMessage() for r in caplog.records)
    assert "FIRST non-finite mlp_out at layer 7" in msg and "read lagged" in msg
    assert "context depth=777" in msg                               # carried from the round that wrote the flag


def test_inf_is_detected(monkeypatch):
    _setup(monkeypatch)
    fb1, fb2 = _FB(1), _FB(2)
    G.check("mlp_in", _T([2.0, INF]), 3, fb1)
    G.check("mlp_in", _T([1.0]), 4, fb2)                            # boundary arm + read
    _finish_reads()
    assert G.hits() == {("mlp_in", 3): 1}


def test_no_false_alarm_on_a_clean_run(monkeypatch, caplog):
    _setup(monkeypatch, arm_every=2)
    with caplog.at_level("ERROR"):
        for r in range(6):                                          # several rounds, cadence arms + boundaries
            fb = _FB(r)
            for lay in range(4):
                G.check("mlp_in", _T([0.5, -2.0]), lay, fb)
                G.check("mlp_out", _T([1.0, 3.0]), lay, fb)
            _finish_reads()
        G.round_read()
        _finish_reads()
    assert G.hits() == {}
    assert not [r for r in caplog.records if r.levelname == "ERROR"]


def test_slot_attribution_two_bad_sites_at_once(monkeypatch):
    _setup(monkeypatch)
    fb1, fb2 = _FB(1), _FB(2)
    G.check("mlp_in", _T([NAN]), 3, fb1)
    G.check("mlp_out", _T([INF]), 5, fb1)
    G.check("mlp_in", _T([1.0]), 0, fb2)                            # boundary arm over both
    _finish_reads()
    assert set(G.hits()) == {("mlp_in", 3), ("mlp_out", 5)}


def test_revisit_uses_the_registered_slot(monkeypatch):
    """A site ALREADY registered must resolve through the slot dict: the bad byte belongs to ITS slot, not to slot 0.
    (A wrong slot in the registration dict shows up only on the revisit of a site that is not the first registered one.)"""
    _setup(monkeypatch, arm_every=1000)
    fb1, fb2 = _FB(1), _FB(2)
    G.check("mlp_in", _T([1.0]), 3, fb1)                            # registers slot 0, finite
    G.check("mlp_in", _T([1.0]), 4, fb1)                            # registers slot 1, finite
    G.check("mlp_in", _T([NAN]), 4, fb2)                            # REVISIT of slot 1, bad this round
    G.check("mlp_out", _T([1.0]), 9, fb2)                           # new site slot 2, finite
    G._flag_arm(G._FP["meta"])
    _finish_reads()
    assert set(G.hits()) == {("mlp_in", 4)}                         # its own slot -- not the neighbour's, not slot 0


def test_overlapping_pending_arms_report_once(monkeypatch):
    """Two arms copied the same bad byte of the SAME round: dedupe per (slot, round) reports it once (v2)."""
    _setup(monkeypatch, arm_every=100)                              # no cadence; arms by hand
    fb1 = _FB(1)
    G.check("mlp_in", _T([NAN]), 2, fb1)
    G._flag_arm(G._FP["meta"])                                      # arm A: carries the bad byte (round 0)
    G.check("mlp_in", _T([1.0]), 9, fb1)                            # writes slot 9, since=1 again
    G._flag_arm(G._FP["meta"])                                      # arm B: same round, same bad byte
    assert len(G._FP["q"]) == 2
    _finish_reads()
    assert G.hits() == {("mlp_in", 2): 1}                           # reported once, not twice


def test_fresh_hit_after_a_report_reports_again(monkeypatch):
    """v2 mechanics: arms of one round dedupe; the NEXT round's bad write is a NEW (slot, round) and reports again.
    The buffer clear happens once, at the round completion, behind that round's copy."""
    _setup(monkeypatch, arm_every=100)
    fb1, fb2 = _FB(1), _FB(2)
    G.check("mlp_out", _T([NAN]), 4, fb1)                           # round 0: slot bad
    G._flag_arm(G._FP["meta"])
    _finish_reads()
    assert G.hits() == {("mlp_out", 4): 1}
    G._ASYNC["sync_left"] = 0                                       # the report armed the sync window -- close it (test)
    G.check("mlp_out", _T([1.0]), 6, fb1)                           # finite elsewhere, same round
    G._flag_arm(G._FP["meta"])                                      # fresh arm, round 0 still open
    _finish_reads()
    assert G.hits() == {("mlp_out", 4): 1}                          # dedupe: no re-report of the same (slot, round)
    G._ASYNC["sync_left"] = 0                                       # again: close the window this report opened
    G.check("mlp_out", _T([INF]), 4, fb2)                           # boundary: completes round 0 (arm + buffer clear)...
    assert bool(G._FP["buf"][G._FP["slot"][("mlp_out", 6)]])        # ... the cleared buffer shows at a FINITE slot
    G._flag_arm(G._FP["meta"])                                      # arm of round 1: holds THIS round's fresh INF
    _finish_reads()
    assert G.hits() == {("mlp_out", 4): 2}                          # reported again -- with round 1's meta (g1)


def test_report_arms_the_synchronous_window(monkeypatch):
    """After a flag report the next checks run synchronously and return a real verdict (discriminator precondition)."""
    _setup(monkeypatch)
    fb1, fb2 = _FB(1), _FB(2)
    G.check("mlp_out", _T([NAN]), 7, fb1)
    G.check("mlp_in", _T([1.0]), 0, fb2)                            # boundary arm
    _finish_reads()
    assert G._ASYNC["sync_left"] > 0
    assert G.check("mlp_out", _T([NAN]), 7, fb2) is False           # synchronous: the caller may discriminate
    assert G._ASYNC["sync_left"] == G.SYNC_AFTER_HIT - 1


def test_extend_starts_carry_to_the_note(monkeypatch):
    """formhp-nanpurge-1104 payload survives the flag path: note_hit gets the hit forward's rids AND extend starts."""
    _setup(monkeypatch)
    from flliper.srt.layers.moe import formhp_nan_response as nr
    seen = []
    monkeypatch.setattr(nr, "note_hit", lambda layer, tag="", rids=(), starts=None: seen.append((int(layer), str(tag), rids, starts)))
    fb1, fb2 = _FB(1), _FB(2)
    fb1.extend_prefix_lens_cpu = [10, 20]
    fb1.rids = ["ra", "rb"]
    G.check("mlp_out", _T([NAN]), 6, fb1)
    G.check("mlp_in", _T([1.0]), 0, fb2)                            # boundary arm: meta of fb1
    _finish_reads()
    assert len(seen) == 1 and seen[0][0] == 6 and seen[0][1] == "mlp_out"
    assert seen[0][2] == ("ra", "rb") and seen[0][3] == (10, 20)    # rids + poison depths arrive together


class _Wide:
    """The wavefront a range asks for (formhp_pf_overlap.current): one object a pass."""


def _in_ranges(monkeypatch, n, k=3):
    """The forward_batches of one pass in ranges, and the function that lets range i run."""
    from flliper.srt import formhp_pf_overlap as pfo

    wide, out = _Wide(), []
    for i in range(k):
        c = _FB(n)
        c.rids, c.extend_prefix_lens_cpu = [f"r{n}"] + (["next"] if i == k - 1 else []), [4096 * i]      # (a pass with the head of the next prompt: the last range has both requests)
        out.append(c)
    return out, lambda i: monkeypatch.setattr(pfo, "current", lambda: (wide, i))


def test_the_ranges_of_one_pass_are_one_round_and_none_covers_the_others_verdict(monkeypatch):
    """Start 16e, three ranges: every turn was a round of its own -- 144 copies, clears and events a pass, 165 us a check. As one round the second range would have written over the first one's slot."""
    G_ = _setup(monkeypatch, arm_every=1000)
    got = []
    monkeypatch.setattr(G_, "_record_hit", lambda tag, layer, *a, **kw: got.append((tag, layer, kw["rids"], kw["starts"])))
    children, run = _in_ranges(monkeypatch, 1)
    bad = {("mlp_out", 2, 0), ("mlp_in", 3, 2)}
    for layer in range(4):
        for i, fb in enumerate(children):
            run(i)
            for tag in ("mlp_in", "mlp_out"):
                G_.check(tag, _T([1.0, NAN if (tag, layer, i) in bad else 5.0]), layer, fb)
    assert G_._FP["round"] == 0 and not _Ev.all_created
    nxt, run = _in_ranges(monkeypatch, 2)
    run(0)
    G_.check("mlp_in", _T([1.0]), 0, nxt[0])                                                    # the next pass closes this one: one copy
    assert G_._FP["round"] == 1 and len(_Ev.all_created) == 1
    _finish_reads()
    assert sorted(got) == [("mlp_in", 3, ["r1", "next"], [8192]), ("mlp_out", 2, ["r1"], [0])]      # each with the requests and the start of ITS range
    assert G_._FP["sites"][:2] == [("mlp_in", 0), ("mlp_out", 0)] and len(G_._FP["sites"]) == 4 * 2 * 3


def test_a_short_range_of_a_wide_pass_is_watched_everywhere(monkeypatch):
    """main-1224: a pass of up to 1 024 rows does without most looks (test_formhp_small_pass_costs_1224), a site's writes are counted range by range. The second of three ranges short, its looks left out: the third
    one takes the second place in the round's list of requests, and what goes bad in the short range is reported with the third one's requests -- the ones the answer to a hit takes back."""
    G_ = _setup(monkeypatch, arm_every=1000)
    monkeypatch.delenv("FLLIPER_NAN_GUARD_SMALL_ROWS")
    got, looks, real = [], [], G_._check
    monkeypatch.setattr(G_, "_record_hit", lambda tag, layer, *a, **kw: got.append((tag, layer, kw["rids"], kw["starts"])))
    monkeypatch.setattr(G_, "_check", lambda tag, t, layer, fb=None: (looks.append(layer), real(tag, t, layer, fb))[1])
    for n, bad in ((1, None), (2, (4, 2)), (3, (4, 1))):
        children, run = _in_ranges(monkeypatch, n)
        for layer in range(24):
            for i, fb in enumerate(children):
                run(i)
                for tag in ("mlp_in", "mlp_out"):
                    v = NAN if bad is not None and i == bad[1] and layer >= bad[0] else 5.0              # what is not finite stays so to the last layer
                    G_.check(tag, _T([v] * (2 if i == 1 else 1025)), layer, fb)
    G_.round_read()
    _finish_reads()
    named = {(tuple(rids), tuple(starts)) for _tag, _layer, rids, starts in got}
    assert named == {(("r2", "next"), (8192,)), (("r3",), (4096,))}
    assert [min(layer for _t, layer, rids, _s in got if rids[0] == r) for r in ("r2", "r3")] == [4, 4]
    assert len(looks) == 3 * 24 * 2 * 3


def test_a_slot_serves_the_same_range_again_in_the_next_pass(monkeypatch):
    G_ = _setup(monkeypatch, arm_every=1000)
    for n in (1, 2, 3):
        fbs, run = _in_ranges(monkeypatch, n)
        for i, fb in enumerate(fbs):
            run(i)
            G_.check("mlp_in", _T([1.0]), 7, fb)
    assert len(G_._FP["sites"]) == 3 and G_._FP["round"] == 2


def test_a_check_is_one_reduction_into_its_slot(monkeypatch):
    """Two dispatches and a bool tensor of the whole activation before (81 us on the rig); a sum carries NaN, inf and -inf + inf."""
    G_ = _setup(monkeypatch, arm_every=1000)
    calls, real = [], G_.torch.sum
    monkeypatch.setattr(G_.torch, "sum", lambda x, **kw: calls.append(kw["dtype"]) or real(x, **kw))
    monkeypatch.setattr(G_.torch, "isfinite", lambda x: pytest.fail("the whole activation is mapped to bools first"))
    fb = _FB(1)
    for i, v in enumerate(([1.0, 2.0], [NAN, 1.0], [INF, 1.0], [INF, -INF], [-INF], [3e37] * 8)):
        G_.check("mlp_in", _T(v), i, fb)
    assert calls == [torch.float32] * 6
    monkeypatch.undo()
    assert torch.isfinite(G_._FP["buf"][:6]).tolist() == [True, False, False, False, False, True]


def test_round_boundary_arms_once_per_forward_batch(monkeypatch):
    _setup(monkeypatch, arm_every=1000)                             # only boundary arms
    fb1, fb2 = _FB(1), _FB(2)
    G.check("mlp_in", _T([1.0]), 0, fb1)
    G.check("mlp_out", _T([1.0]), 0, fb1)                           # same fb: no arm yet (first write creates the buffer)
    n0 = len(G._FP["q"])
    G.check("mlp_in", _T([1.0]), 0, fb2)                            # boundary: one arm for round 1
    G.check("mlp_out", _T([1.0]), 0, fb2)                           # same fb: no second arm
    assert len(G._FP["q"]) == n0 + 1


def test_cadence_arms_mid_round(monkeypatch):
    _setup(monkeypatch, arm_every=3)
    fb = _FB(1)
    for lay in range(10):                                           # one round, no boundary
        G.check("mlp_in", _T([1.0]), lay, fb)
    assert len(G._FP["q"]) >= 2                                     # armed at 3rd and 6th write, not at every call
    assert len(G._FP["q"]) <= 4


def test_env_off_restores_the_async_queue_path(monkeypatch):
    _setup(monkeypatch)
    monkeypatch.setenv("FLLIPER_NAN_GUARD_FLAG", "0")
    G._FP["on"] = None
    assert G.nan_guard_flag_on() is False
    fb = _FB(1)
    assert G.check("mlp_out", _T([1.0, NAN]), 5, fb) is True        # async Altpfad: queues an entry per call
    assert len(G._ASYNC["q"]) == 1
    assert not G._FP["q"] and G._FP["buf"] is None                  # the flag machinery stayed untouched


def test_registration_is_stable_and_slots_unique(monkeypatch):
    _setup(monkeypatch)
    for i in range(3):
        fb = _FB(i)
        G.check("mlp_in", _T([1.0]), 2, fb)
        G.check("mlp_out", _T([1.0]), 2, fb)
    assert len(G._FP["sites"]) == 2                                 # no new slot per round
    assert G._FP["slot"][("mlp_in", 2)] != G._FP["slot"][("mlp_out", 2)]


def test_round_read_is_free_when_the_path_did_not_run(monkeypatch):
    _setup(monkeypatch)
    G.round_read()                                                  # buffer still None: no-op, no arm, no raise
    assert not G._FP["q"]
    G._reset_for_tests(False)
    G.round_read()                                                  # guard off: no-op


def test_capture_skips_without_writing(monkeypatch):
    _setup(monkeypatch)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    fb = _FB(1)
    assert G.check("mlp_in", _T([1.0]), 0, fb) is True
    assert G._FP["buf"] is None and not G._FP["q"]                  # nothing created, nothing armed


# ---------------------------------------------------------------------------
# device cases: run in the boot window (real CUDA: the reduction, the flag byte, the real events, the host-us order).
# Skipped wherever no card is visible (a desktop, q1 seat).
# ---------------------------------------------------------------------------

cuda_only = pytest.mark.skipif(not torch.cuda.is_available(), reason="boot-window only: needs a real card")


@cuda_only
def test_device_flag_end_to_end_and_host_cost_order():
    G._reset_for_tests(True)
    dev = torch.device("cuda")
    import time

    fb_prev = _FB(0)
    t0 = time.perf_counter()
    N = 2000
    for i in range(N):                                              # a fake 'round' of 8 sites, one bad slot at the end
        fb = _FB(i) if i % 8 == 0 else fb_prev
        if i % 8 == 0:
            fb_prev = fb
        vals = [1.0] * 256
        if i == N - 20:
            vals[7] = float("nan")
        t = torch.tensor(vals, dtype=torch.bfloat16, device=dev).reshape(1, 256)
        G.check("mlp_in" if i % 2 else "mlp_out", t, i % 8, fb)
    per_call = (time.perf_counter() - t0) / N * 1e6
    for _ in range(2000):                                           # drain: read everything finished
        G.round_read()
        if not G._FP["q"]:
            break
    import time as _t

    _t.sleep(0.05)
    G.round_read()
    try:
        assert any(k[1] == (N - 20) % 8 for k in G.hits()), G.hits()   # the planted NaN arrived with its layer
    finally:
        print("nan-guard flag path: %.1f us host per check on %s" % (per_call, torch.cuda.get_device_name(0)))


def test_round_end_clear_stops_phantom_reports_of_stale_slots(monkeypatch):
    """F12 pin (g1 family): a slot NOT rewritten in the next round must not re-alarm under the new round number --
    the round-end buffer clear is what makes every arm see only writes of its OWN round."""
    _setup(monkeypatch, arm_every=1000)
    fb1, fb2 = _FB(1), _FB(2)
    G.check("mlp_in", _T([NAN]), 0, fb1)                           # round 0: slot A bad
    G._flag_arm(G._FP["meta"])
    _finish_reads()
    assert G.hits() == {("mlp_in", 0): 1}
    G._ASYNC["sync_left"] = 0                                       # close the window the report opened (test)
    G.check("mlp_out", _T([1.0]), 1, fb2)                          # boundary completes round 0 (arm + CLEAR); only slot B written, clean
    G._flag_arm(G._FP["meta"])                                     # arm of round 1
    _finish_reads()
    assert G.hits() == {("mlp_in", 0): 1}                          # slot A's stale byte was cleared -- no phantom report


def test_round_read_arms_a_dirty_buffer(monkeypatch):
    """F3 pin: after writes with no fb change and no cadence hit, round_read itself must arm (else a finished
    round's hit waits for the next round)."""
    _setup(monkeypatch, arm_every=1000)
    G.check("mlp_in", _T([1.0]), 0, _FB(1))                         # one write, nothing armed
    n0 = len(_Ev.all_created)
    G.round_read()
    assert len(_Ev.all_created) > n0, "round_read armed nothing"


def test_a_finished_arm_is_read_at_the_next_check(monkeypatch):
    """F4 pin: check() polls finished arms itself -- the hit is read mid-round, not only at round_read/boundary."""
    _setup(monkeypatch, arm_every=1)                                # one arm per write
    G.check("mlp_out", _T([NAN]), 2, _FB(1))
    assert len(G._FP["q"]) >= 1
    for ev in _Ev.all_created:
        ev.done = True
    G.check("mlp_in", _T([1.0]), 3, _FB(1))                         # same round: the check itself drains
    assert G.hits() == {("mlp_out", 2): 1}


def test_slot_cap_keeps_the_synchronous_verdict(monkeypatch):
    """F10 pin: past FLAG_SLOTS_MAX the site falls back to the SYNCHRONOUS check -- real verdict, not True."""
    _setup(monkeypatch)
    monkeypatch.setattr(G, "FLAG_SLOTS_MAX", 1)
    fb = _FB(1)
    G.check("mlp_in", _T([1.0]), 0, fb)                             # site 0 is inside the cap
    assert G.check("mlp_out", _T([NAN]), 1, fb) is False            # past the cap: synchronous False
    assert G.hits() == {("mlp_out", 1): 1}
    assert G._FP["ovf"] == 1


def test_cascade_tick_reads_the_guard_before_the_nan_response(monkeypatch):
    """F2 pin: the hook order inside CascadeSwapDriver.tick is load-bearing -- round_read BEFORE the response tick,
    or the claim 'incident opens at the same round boundary' is untested. Stub driver, order capture."""
    import flliper.srt.layers.nan_guard as _ng
    import flliper.srt.layers.moe.formhp_nan_response as _nr
    import flliper.srt.layers.moe.formhp_swap_cascade as sc

    order = []
    monkeypatch.setattr(_ng, "round_read", lambda: order.append("round_read"))
    monkeypatch.setattr(_nr, "tick", lambda drv: order.append("nan_response"))
    drv = sc.CascadeSwapDriver.__new__(sc.CascadeSwapDriver)
    drv.ticks = 0
    drv.executor = None
    drv.recorder = None
    drv.disabled = True                                             # stop right after the response tick
    drv.tick(grant=False)
    assert order == ["round_read", "nan_response"], order


def test_full_ring_waits_before_reusing_a_row(monkeypatch, caplog):
    """F13 pin (g2 family): with the ring full, the new arm must WAIT for the oldest read -- arming straight into a
    still-pending row corrupts that row and the corruption is reported under the pending arm's round and meta."""
    _setup(monkeypatch, arm_every=1000)
    monkeypatch.setattr(G, "FLAG_PIN_RING", 2)                      # before the first check: the pin gets 2 rows
    fb = _FB(1)
    G.check("mlp_in", _T([NAN]), 1, fb)                             # the round's only write: slot bad, since=1
    for i in range(2):                                              # ring full with two STUCK pending arms on rows 0/1
        G._FP["pin"][i].fill_(True)                                 # the rows are torch.empty until an arm copies
        G._FP["q"].append((_Ev(False), G._FP["pin"][i], 0, "?", -1, None, None))
    with caplog.at_level("ERROR"):
        G.round_read()                                              # correct: waits+reads the stuck rows, THEN arms
        for e in _Ev.all_created:
            e.done = True
        G._flag_poll()
    assert G.hits() == {("mlp_in", 1): 1}                           # exactly the new arm's report -- no phantom, no double
    msg = " ".join(r.getMessage() for r in caplog.records)
    assert "context depth=777" in msg                               # reported with the WRITING round's meta, not "?"/-1
