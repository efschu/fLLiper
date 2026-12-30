# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-sidegate-1125 (228): a stage card's thread never runs further ahead of the host's collect than the plan books.

RECURRING (third time): Z1D18, Z1D25 ("VRAMLEDGER OOM rank=2 ... tried 162 / 642 MiB with 3 / 401 MiB free", the episodes ran on),
Z1D31 (c5a23000d2) -- 206k, the third pass of the episode: both 3080 stages "tried 24 MiB with 3 MiB free", "graph[0.19]=2200/434+1614p
free 150 ... stage_pool" (1614 MiB of home sends freed-but-pending = ten blocks), OutOfMemoryError, the server gone."""

import types

import pytest


class _Ev:
    def __init__(self):
        self.done = False

    def query(self):
        return self.done


def _gate(limit, **kw):
    from flliper.srt import formhp_pf2b_stagesvc as SV

    made = []

    def make():
        ev = _Ev()
        made.append(ev)
        return ev

    return SV, SV.SideGate(limit, make, **kw), made


def test_228_the_thread_waits_for_the_oldest_home_send_and_never_holds_more_blocks_than_the_limit():
    polls = []

    def sleep(_s):
        # the host collects one block per 3 polls: the oldest outstanding send goes through
        polls.append(1)
        if len(polls) % 3 == 0:
            for ev in made:
                if not ev.done:
                    ev.done = True
                    break

    SV, g, made = _gate(4, sleep=sleep)
    seen = []
    for _blk in range(12):
        g.before()
        seen.append(sum(1 for ev in made if not ev.done))      # home sends outstanding when the block starts
        g.after()
    assert max(seen) <= 3 and g.peak <= 4                       # limit - 1 before a block, the limit with its own
    assert g.waits == 12 - 4 and g.wait_ms >= 0.0 and len(polls) == 3 * (12 - 4)
    # nothing outstanding: no wait, no poll
    for ev in made:
        ev.done = True
    n = len(polls)
    assert g.before() == 0.0 and len(polls) == n and not g.q


def test_228_the_wait_ends_by_name_at_the_hosts_end_and_at_the_links_deadline():
    stop = [False]
    SV, g, made = _gate(1, should_stop=lambda: stop[0], sleep=lambda _s: stop.__setitem__(0, True))
    g.after()
    with pytest.raises(SV._PassEnded, match="waited for its home sends"):
        g.before()
    now = [0.0]

    def clock():
        now[0] += 10.0
        return now[0]

    SV, g, made = _gate(2, timeout_s=30.0, sleep=lambda _s: None, clock=clock)
    g.after()
    g.after()
    with pytest.raises(SV.StageServiceError, match="not collected by the host within 30 s"):
        g.before()


def test_228_the_limit_is_what_the_host_runs_behind_plus_one_and_the_switch_reads_a_number(monkeypatch):
    from flliper.srt import formhp_pf2b_exec as EX
    from flliper.srt import formhp_pf2b_stagesvc as SV

    monkeypatch.delenv(SV.SIDE_BEHIND_ENV, raising=False)
    monkeypatch.delenv(EX.COLLECT_BEHIND_ENV, raising=False)
    five = types.SimpleNamespace(plan_segments=lambda: [(EX.HOST, 0, 26), ("v100b", 26, 27), ("3080a", 27, 36), ("v100a", 36, 39), ("3080b", 39, 48)])
    three = types.SimpleNamespace(plan_segments=lambda: [(EX.HOST, 0, 30), ("3080a", 30, 39), ("3080b", 39, 48)])
    assert SV.side_behind_max(five) == 4 and SV.side_behind_max(three) == 2      # behind 3 / 1 (formhp_pf2b_exec.collect_behind_for) + 1
    monkeypatch.setenv(EX.COLLECT_BEHIND_ENV, "1")
    assert SV.side_behind_max(five) == 2
    monkeypatch.setenv(SV.SIDE_BEHIND_ENV, "6")
    assert SV.side_behind_max(five) == 6
    monkeypatch.setenv(SV.SIDE_BEHIND_ENV, "0")
    assert SV.side_behind_max(five) == 0
    SV2, g, made = _gate(0)
    g.after()
    assert g.before() == 0.0 and not made                                         # 0 = no gate: nothing recorded, nothing waited for


def test_228_the_pass_loop_asks_the_gate_before_every_block_and_marks_behind_it():
    from flliper.srt import formhp_pf2b_stagesvc as SV

    log = []

    class Gate:
        limit = 4

        def before(self, keep=None):
            log.append(("before", keep))
            return 1.5

        def after(self):
            log.append(("after",))

    blk = lambda i: types.SimpleNamespace(seq=i, rows=8, segs=(types.SimpleNamespace(req=0, pos0=8 * i, length=8),))  # noqa: E731
    st = types.SimpleNamespace(segs=[types.SimpleNamespace(first=True)], should_stop=None, group=1, clock={}, _gate=Gate(),
                               _state_in=lambda ords: log.append(("state_in",)), _state_out=lambda ords: log.append(("state_out",)),
                               _block=lambda sg, b, pb: log.append(("block", b.seq)))
    st._group_size = lambda: 1
    SV._RealStage.run(st, types.SimpleNamespace(blocks=[blk(0), blk(1), blk(2)]))
    assert log == [("state_in",), ("before", None), ("block", 0), ("after",), ("before", None), ("block", 1), ("after",),
                   ("before", None), ("block", 2), ("after",), ("state_out",)]
    assert st.clock["side_wait_ms"] == 4.5


def test_230_a_home_payload_is_kept_by_a_reference_and_an_event_not_by_record_stream(monkeypatch):
    """RECURRING, fourth time -- Z1D33 (88ed535901), 206k, the third pass: "graph[0.19]=2176/444+1580p"; the census of that OOM: 186
    blocks active_pending_free in the stage pool = the KV_OUT / aux payloads of the 91 blocks the episode had sent (17 MiB a block). The pass
    allocates under a pool route, and while a pool routes torch < 2.13 parks every freed block that has a stream use for the whole route
    (formhp_pendfree, 4.11.). ``_send_bytes`` holds the payload through formhp_pendfree instead: no stream use on the block, the reference goes
    when an event of the side stream passed -- the block is back in the stage pool while the episode runs."""
    from flliper.srt import formhp_pendfree as PF
    from flliper.srt import formhp_pf2b_exec as EX
    from flliper.srt import formhp_pf2b_stagesvc as SV

    events = []

    class Ev:
        def __init__(self, stream):
            self.done = False
            events.append(self)

        def query(self):
            return self.done

    pf = PF.PendFree(event_factory=Ev, capturing=lambda: False)
    monkeypatch.setattr(PF, "_PF", pf)
    monkeypatch.setenv("FLLIPER_FORMHP_PENDFREE", "1")
    recorded, sent = [], []

    class Buf:
        is_cuda = True
        device = "cuda:0"

        def numel(self):
            return 17 << 20

        def element_size(self):
            return 1

        def record_stream(self, st):
            recorded.append(st)

    side = types.SimpleNamespace(wait_stream=lambda cur: None)
    monkeypatch.setattr(SV.torch.cuda, "current_stream", lambda dev=None: "compute")
    monkeypatch.setattr(EX, "send_bytes", lambda snd, use, buf, arg: sent.append(buf))
    monkeypatch.setattr(EX, "byte_puts", lambda n, L: 1)
    wire = types.SimpleNamespace(sender=lambda kind, li, dst, stream=None: types.SimpleNamespace(L=None), next_use=lambda *a: 0)
    st = types.SimpleNamespace(_side=side, wire=wire, clock={})
    bufs = [Buf() for _ in range(5)]
    for b in bufs:
        SV._RealStage._send_bytes(st, "kv", 2, b)
    assert not recorded and len(sent) == 5 and st.clock["send_held"] == 5          # no stream use on any block
    assert pf.queued_bytes() == 5 * (17 << 20) and len(events) == 5
    # the host collected the first three blocks: their events passed -- the next block's poll lets go of exactly those
    for ev in events[:3]:
        ev.done = True
    PF.poll_if_queued()
    assert pf.queued_bytes() == 2 * (17 << 20) and int(pf.stats["freed"]) == 3
    # switched off: the allocator's record_stream, as before
    monkeypatch.setenv("FLLIPER_FORMHP_PENDFREE", "0")
    SV._RealStage._send_bytes(st, "kv", 2, Buf())
    assert recorded == [side]
