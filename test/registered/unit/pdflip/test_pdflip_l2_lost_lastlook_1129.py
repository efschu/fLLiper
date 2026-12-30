"""formhp-lastlook-1129 (boot ..._e57d83bbba_1129_122356.D.log, 8 agent sessions, small L2): requests were seated on a match shorter than the one
they had at the intake -- rid 467722af 25344 -> 20928 in 3 s (``FORMHP-REPREFILL ... lost=4416 cause=kvdown_l3drop``), rid 785e2087 23296 -> 18496
in 8 s (``lost=4800 cause=kvdown_l2``) -- with no ``L2-LOST REREAD`` line: the nodes left the tree AFTER the pass's scan (the room another
admission of the same pass made), or between the intake and the request's first scan. Every page was on L3.

``last_look`` re-reads the match just before the loop seats the request (the counter's delta is the bound, no once-a-second wait) and re-issues
the store read; ``note_intake`` makes the intake match the reference (mark + loss baseline)."""
import os
import types
import unittest
from unittest import mock

from flliper.srt.pdflip import l2_lost_reread as l2l

from test_pdflip_l2_lost_refresh_1101 import RID, _req, _sched, _set


class _Env(unittest.TestCase):
    def setUp(self):
        for p in (mock.patch.dict(os.environ, {l2l.ENV: "1", l2l.MIN_TOKENS_ENV: "2048", l2l.MAX_ENV: "4", l2l.REFRESH_ENV: "1",
                                               l2l.LASTLOOK_ENV: "1"}),):
            p.start()
            self.addCleanup(p.stop)
        self.fresh = {}
        self.matches = []

        def _m(tree, req):
            self.matches.append(req.rid)
            _set(req, self.fresh.get(req.rid, 0))

        pm = mock.patch.object(l2l, "_match", _m)
        pm.start()
        self.addCleanup(pm.stop)


class TestLastLook(_Env):
    def test_metal_785e2087_nodes_taken_after_the_scan_of_the_same_pass(self):
        """The scan saw 23296; another admission of the SAME pass evicted 4800 tokens of its tail; the loop is about to seat it. REFRESH_MIN_S
        (1 s) is NOT patched away here: the scan's own refresh is younger than that and the last look must still read the match again."""
        r = _req(0)
        _set(r, 23296)
        s, tree, calls = _sched([r])
        self.assertEqual(l2l.scan(s), frozenset())            # first sight: baseline + mark
        tree._l2l_loss_tokens += 3000                         # an earlier loss the scan refreshed on (sets the request's refresh time)
        self.fresh[RID] = 23296
        self.assertEqual(l2l.scan(s), frozenset())
        tree._l2l_loss_tokens += 4800                         # PDFLIP-LOADBACK-EVICT of another admission, after this pass's scan
        self.fresh[RID] = 18496
        self.assertTrue(l2l.last_look(s, r), "seated on the shorter match: 4800 known tokens computed again")
        self.assertEqual(calls, [RID])
        self.assertEqual(r._rp_l2lost[0], "lastlook")

    def test_without_the_last_look_the_scan_alone_misses_it(self):
        """The mutant: the same sequence, last look off -- nothing is re-issued (the metal)."""
        r = _req(0)
        _set(r, 23296)
        s, tree, calls = _sched([r])
        l2l.scan(s)
        tree._l2l_loss_tokens += 3000
        self.fresh[RID] = 23296
        l2l.scan(s)
        tree._l2l_loss_tokens += 4800
        self.fresh[RID] = 18496
        with mock.patch.dict(os.environ, {l2l.LASTLOOK_ENV: "0"}):
            self.assertFalse(l2l.last_look(s, r))
        self.assertEqual(calls, [])

    def test_no_match_when_the_tree_lost_nothing_since_the_request_was_matched(self):
        """Cost direction: the last look runs for every request the loop considers -- it must not re-match one whose prefix cannot have left."""
        r = _req(0)
        _set(r, 23296)
        s, tree, calls = _sched([r])
        l2l.scan(s)
        n0 = len(self.matches)
        for _ in range(5):
            self.assertFalse(l2l.last_look(s, r))
        tree._l2l_loss_tokens += 1000                         # below the threshold (2048)
        self.assertFalse(l2l.last_look(s, r))
        self.assertEqual(len(self.matches), n0)
        self.assertEqual(calls, [])

    def test_a_loss_elsewhere_in_the_tree_re_matches_but_issues_nothing(self):
        r = _req(0)
        _set(r, 23296)
        s, tree, calls = _sched([r])
        l2l.scan(s)
        tree._l2l_loss_tokens += 9000                         # another session's nodes
        self.fresh[RID] = 23296
        self.assertFalse(l2l.last_look(s, r))
        self.assertEqual(calls, [])
        self.assertFalse(l2l.last_look(s, r), "the same loss is not re-matched twice")
        self.assertEqual(self.matches.count(RID), 1)

    def test_the_budget_per_request_holds(self):
        r = _req(0)
        _set(r, 40000)
        s, tree, calls = _sched([r])
        l2l.scan(s)
        with mock.patch.dict(os.environ, {l2l.MAX_ENV: "1"}):
            tree._l2l_loss_tokens += 5000
            self.fresh[RID] = 35000
            self.assertTrue(l2l.last_look(s, r))
            tree.ongoing_prefetch.clear()                     # that read ended
            _set(r, 40000)                                    # ... and delivered: the depth recovered
            l2l.scan(s)
            tree._l2l_loss_tokens += 5000
            self.fresh[RID] = 35000
            self.assertFalse(l2l.last_look(s, r), "a second re-read beyond FLLIPER_PDFLIP_L2LOST_REREAD_MAX")
        self.assertEqual(calls, [RID])

    def test_a_reading_or_marked_request_is_left_alone(self):
        for case in ("inflight", "deferred", "chunked"):
            r = _req(0, rid=case)
            _set(r, 23296)
            s, tree, calls = _sched([r])
            l2l.scan(s)
            tree._l2l_loss_tokens += 4800
            self.fresh[case] = 18496
            if case == "inflight":
                tree.ongoing_prefetch[case] = object()
            elif case == "deferred":
                r.prefetch_deferred = object()
            else:
                s.chunked_req = r
            self.assertFalse(l2l.last_look(s, r), case)
            self.assertEqual(calls, [], case)

    def test_out_of_scope_changes_nothing(self):
        r = _req(0)
        _set(r, 23296)
        s, tree, calls = _sched([r], world=2)
        l2l.scan(s)
        tree._l2l_loss_tokens += 4800
        self.fresh[RID] = 18496
        self.assertFalse(l2l.last_look(s, r))
        self.assertEqual(calls, [])

    def test_a_failing_last_look_never_breaks_the_admission(self):
        r = _req(0)
        _set(r, 23296)
        s, tree, calls = _sched([r])
        l2l.scan(s)
        with mock.patch.object(l2l, "_one", side_effect=RuntimeError("x")):
            self.assertFalse(l2l.last_look(s, r))


class TestIntakeMark(_Env):
    def test_metal_467722af_the_prefix_left_between_the_intake_and_the_first_scan(self):
        """Intake 25344; before the request's first scan the tree dropped 4416 tokens of it (another request's prefill pass lay between).
        With the intake mark the first scan sees the loss; without it the baseline already holds the loss and nothing is ever re-read."""
        r = _req(0)
        _set(r, 25344)
        s, tree, calls = _sched([r])
        l2l.note_intake(tree, r)
        self.assertEqual(getattr(r, l2l.HWM_ATTR), 25344)
        tree._l2l_loss_tokens += 4416
        self.fresh[RID] = 20928
        with mock.patch.object(l2l, "REFRESH_MIN_S", 0.0):
            self.assertEqual(l2l.scan(s), frozenset({RID}))
        self.assertEqual(calls, [RID])

    def test_without_the_intake_mark_that_loss_is_invisible(self):
        r = _req(0)
        _set(r, 25344)
        s, tree, calls = _sched([r])
        tree._l2l_loss_tokens += 4416                        # no note_intake: the first scan takes the baseline AFTER the loss
        self.fresh[RID] = 20928
        with mock.patch.object(l2l, "REFRESH_MIN_S", 0.0):
            self.assertEqual(l2l.scan(s), frozenset())
            self.assertFalse(l2l.last_look(s, r))
        self.assertEqual(calls, [])

    def test_the_mark_is_set_once_and_never_raises(self):
        r = _req(0)
        _set(r, 25344)
        s, tree, calls = _sched([r])
        l2l.note_intake(tree, r)
        tree._l2l_loss_tokens += 9999
        l2l.note_intake(tree, r)                             # a re-issue's call does not move the baseline
        self.assertEqual(getattr(r, l2l.SEEN_ATTR), 0)
        l2l.note_intake(None, types.SimpleNamespace(rid="x"))   # no match fields: nothing set, nothing raised
        l2l.note_intake(object(), object())

    def test_the_scheduler_calls_both(self):
        import inspect

        from flliper.srt.managers import scheduler as sch

        src = inspect.getsource(sch)
        self.assertIn("_pdflip_l2_lost.note_intake(self.tree_cache, req)", src)
        i_scan = src.index("_l2l_issued = _pdflip_l2_lost.scan(self)")
        i_look = src.index("_pdflip_l2_lost.last_look(self, req)")
        self.assertLess(i_scan, i_look, "the last look comes after the pass's scan, inside the admission loop")


class TestStateLook(_Env):
    """formhp-statelook-1129 (boot ..._dcabe1fb51_1129_130834.D.log, rid 099db58d): the turn end's anchor (depth 50816) was displaced to L3,
    the device state left at the KV stage's demote, the admission matched KV 45248 with NO state
    (``[#928 anchor] REFUSING resume``) and 50989 tokens were prefilled again -- the anchor read never started (it asks the LAST match's depths)."""

    def _world(self, kmd=50816, sad=50816):
        r = _req(0)
        _set(r, kmd)
        r.key_match_depth, r.state_anchor_depth = kmd, sad
        s, tree, calls = _sched([r])
        tree._anchor_release_gen = 0
        self.gen = [0]
        self.after = {}             # what the fresh match says: rid -> (key_match_depth, state_anchor_depth)
        self.pre = []
        self.flow = {"open": True, "got": 0}

        def _m(tree_, req):
            self.matches.append(req.rid)
            k, a = self.after.get(req.rid, (req.key_match_depth, req.state_anchor_depth))
            req.key_match_depth, req.state_anchor_depth = k, a

        def _pre(req):
            self.pre.append(req.rid)
            if self.flow["open"]:
                req._aor_flow = (req.key_match_depth, req.state_anchor_depth)
                tree.__dict__.setdefault("_aor_hold", set()).add(req.rid)
            return self.flow["got"]

        tree.pdflip_aor_prestart = _pre
        for p_ in (mock.patch.object(l2l, "_match", _m), mock.patch.object(l2l, "_state_gen", lambda t: (self.gen[0], int(t._anchor_release_gen)))):
            p_.start()
            self.addCleanup(p_.stop)
        return r, s, tree

    def test_metal_the_state_left_the_card_after_the_intake_the_anchor_read_holds_the_request(self):
        r, s, tree = self._world()
        l2l.note_intake(tree, r)                       # KV 50816, state 50816
        self.assertFalse(l2l.state_look(s, r))         # nothing left since
        self.assertEqual(self.matches, [])
        self.gen[0] += 1                               # The device state of node 270 leaves at the demote
        self.after[RID] = (45248, 0)                   # the fresh match: KV 45248, no state on device or host
        self.assertTrue(l2l.state_look(s, r), "seated on a KV match without state: the whole prefix is prefilled again")
        self.assertEqual(self.pre, [RID])
        self.assertEqual(r._rp_l2lost, ("statelook", "read_pending"))
        self.assertFalse(l2l.state_look(s, r), "the same departure is looked at once")
        self.assertEqual(len(self.matches), 1)

    def test_an_anchor_released_from_the_host_pool_arms_the_look_too(self):
        r, s, tree = self._world()
        l2l.note_intake(tree, r)
        tree._anchor_release_gen += 1                  # MAMBA-ARENA DISPLACE ... copy=L3
        self.after[RID] = (50816, 45248)
        self.assertTrue(l2l.state_look(s, r))

    def test_a_state_that_comes_back_at_once_lets_the_loop_seat_the_request(self):
        r, s, tree = self._world()
        l2l.note_intake(tree, r)
        self.gen[0] += 1
        self.after[RID] = (50816, 45248)
        self.flow.update(open=False, got=50816)        # uncap / the arena slot in place: attached, no read pending
        self.assertFalse(l2l.state_look(s, r))
        self.assertEqual(self.pre, [RID])

    def test_the_state_still_stands_no_read(self):
        r, s, tree = self._world()
        l2l.note_intake(tree, r)
        self.gen[0] += 3                               # other sessions' states left
        self.assertFalse(l2l.state_look(s, r))
        self.assertEqual(self.pre, [])
        self.assertEqual(len(self.matches), 1)

    def test_no_read_possible_is_the_old_path(self):
        r, s, tree = self._world()
        l2l.note_intake(tree, r)
        self.gen[0] += 1
        self.after[RID] = (45248, 0)
        self.flow.update(open=False, got=0)            # memo spent / store has no anchor: nothing started
        self.assertFalse(l2l.state_look(s, r))

    def test_off_reading_chunked_out_of_scope_and_first_look(self):
        r, s, tree = self._world()
        self.assertFalse(l2l.state_look(s, r), "the first look is the baseline")
        self.gen[0] += 1
        self.after[RID] = (45248, 0)
        with mock.patch.dict(os.environ, {l2l.STATELOOK_ENV: "0"}):
            self.assertFalse(l2l.state_look(s, r))
        for case in ("inflight", "deferred", "chunked", "scope"):
            r2, s2, tree2 = self._world()
            l2l.note_intake(tree2, r2)
            self.gen[0] += 1
            self.after[RID] = (45248, 0)
            if case == "inflight":
                tree2.ongoing_prefetch[RID] = object()
            elif case == "deferred":
                r2.prefetch_deferred = object()
            elif case == "chunked":
                s2.chunked_req = r2
            else:
                tree2._attn_reduce_world = lambda: 2
            self.assertFalse(l2l.state_look(s2, r2), case)
            self.assertEqual(self.pre, [], case)

    def test_a_failing_look_never_breaks_the_admission(self):
        r, s, tree = self._world()
        l2l.note_intake(tree, r)
        self.gen[0] += 1
        tree.pdflip_aor_prestart = lambda req: (_ for _ in ()).throw(RuntimeError("x"))
        self.after[RID] = (45248, 0)
        self.assertFalse(l2l.state_look(s, r))

    def test_the_scheduler_asks_the_state_look_in_the_loop(self):
        import inspect

        from flliper.srt.managers import scheduler as sch

        self.assertIn("_pdflip_l2_lost.last_look(self, req) or _pdflip_l2_lost.state_look(self, req)", inspect.getsource(sch))


if __name__ == "__main__":
    unittest.main()
