# SPDX-License-Identifier: Apache-2.0
"""formhp-prefill-pf2b-1111 review to 02ce9066af, S2: the V100 stage's CREDIT words live in the credit REGION of the boot, not in the first 4 KiB of
its hand window.

Before: V100Stage waited for / wrote credits at ``credit_offset(kind, li)`` inside its own window (the single-window layout of the old V100 half), while the
hand inbox now sits at the route's offset and the boot keeps the credit bands in their OWN region (``formhp_pf2b_boot.credit_route_of`` / ``BootWindows.credit_view``,
ONE 64 B block per (K2 index), written by the RECEIVER into the SENDER's region). Now spec_from_order names the card's outgoing credit blocks (``credit_wait``) and
every flag sits at ``consumed_flag(k)`` from the block start.

Pinned (CPU):
  * make_view_callables resolves a credit ref over the SHARED code's block (credit_route_of(src, dst, credit_index(kind, li)), "bulk" = BULK_BAND + li): own block
    for the sender, mapping of the sender's block for the receiver; distinct (kind, li) never share a block, no two refs of a spec overlap;
  * the V100Stage waits on the credit BLOCK (not on its inbox window): a consumed word in the block lets a re-used slot land; the same word at the legacy
    offset of the window does NOT;
  * a spec with credit_wait but no block for an outgoing byte link is refused by name.
MUTANT (source run): V100Stage._send waiting on inbox_win again -> the block test is red."""

from __future__ import annotations

import importlib.util
import os
import sys
import types

import pytest
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_HERE, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, mod)
    spec.loader.exec_module(mod)
    return mod


T = _load("test_formhp_pf2b_compute_1cat_1110")
B = _load("test_formhp_pf2b_compute_1cat_boot_1110")

from flliper.srt import formhp_pf2b_boot as BT           # noqa: E402
from flliper.srt import formhp_pf2b_compute_1cat as C1   # noqa: E402
from flliper.srt import formhp_pf2b_passes as PS         # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

WORLD = 5


class _BW:
    """BootWindows double that keeps the REAL credit geometry: one credit region per rank; a credit route is written by route.src into route.dst's region."""

    tp_world = WORLD

    def __init__(self):
        self.credit = {r: torch.zeros(BT.CREDIT_BLOCKS * BT.CREDIT_STRIDE, dtype=torch.uint8) for r in range(WORLD)}
        self.sides = []

    def view(self, route, side):
        assert str(route.kind) == "credit"
        self.sides.append((int(route.src), int(route.dst), side))
        return self.credit[int(route.dst)][int(route.offset): int(route.offset) + int(route.nbytes)]


def _fn(me, bw):
    return C1.make_view_callables(bw, types.SimpleNamespace(world=WORLD, routes={}), types.SimpleNamespace(), me)[0]


def _block_of(bw, t):
    """(rank, block index) of a view: which region it slices and at which block."""
    for r, reg in bw.credit.items():
        d = int(t.data_ptr()) - int(reg.data_ptr())
        if 0 <= d < reg.numel():
            return r, d // BT.CREDIT_STRIDE, t.numel()
    raise AssertionError("view of no credit region")


def test_a_credit_ref_resolves_to_the_shared_codes_block_own_for_the_sender_mapped_for_the_receiver():
    bw = _BW()
    me, host, nxt, li = 3, 0, 2, 1
    fn = _fn(me, bw)
    out = fn({"credit": ["hand", me, nxt, li + 1]})          # I send: my OWN block (the receiver writes into MY region)
    assert _block_of(bw, out.t) == (me, C1.credit_index("hand", li + 1), BT.CREDIT_STRIDE) and bw.sides[-1][2] == "dst"
    inn = fn({"credit": ["hand", host, me, li]})              # I receive: I write into the SENDER's block (a mapping of the host's region)
    assert _block_of(bw, inn.t) == (host, C1.credit_index("hand", li), BT.CREDIT_STRIDE) and bw.sides[-1][2] == "src"
    st_in = fn({"credit": ["state", host, me, li]})
    assert _block_of(bw, st_in.t) == (host, C1.credit_index("state", li), BT.CREDIT_STRIDE)
    kv = fn({"credit": ["kv", me, host, li]})
    assert _block_of(bw, kv.t) == (me, C1.credit_index("kv", li), BT.CREDIT_STRIDE)
    bulk = fn({"credit": ["bulk", host, me, li]})             # BULK_BAND + li, in the host's region
    assert _block_of(bw, bulk.t) == (host, BT.BULK_BAND + li, BT.CREDIT_STRIDE)


def test_no_two_credit_refs_of_a_spec_share_a_block():
    bw = _BW()
    me, host, nxt, li = 3, 0, 2, 1
    fn = _fn(me, bw)
    refs = [("hand", me, nxt, li + 1), ("kv", me, host, li), ("state", me, host, li), ("aux", me, host, li), ("hand", host, me, li),
            ("state", host, me, li), ("bulk", host, me, li)]
    seen = {}
    for r in refs:
        key = _block_of(bw, fn({"credit": list(r)}).t)[:2]
        assert key not in seen, f"{r} and {seen.get(key)} share the credit block {key}"
        seen[key] = r


def test_a_rank_that_is_neither_end_of_the_hand_off_is_refused_by_name():
    fn = _fn(3, _BW())
    with pytest.raises(C1.StageRefused, match="neither end"):
        fn({"credit": ["hand", 1, 2, 1]})


def _stage(credit_wait):
    bs, ops, _ad, _fac, _logs = B._boot()
    regs = {"down": types.SimpleNamespace(t=torch.zeros(1 << 20, dtype=torch.uint8)),
            "cw_hand": types.SimpleNamespace(t=torch.zeros(BT.CREDIT_STRIDE, dtype=torch.uint8))}
    d = T.spec_dict(episode=4)
    if credit_wait is not None:
        d["credit_wait"] = credit_wait
    st = bs.acquire(C1.StageSpec.from_dict(d), 0, regions=lambda s: regs[s["name"]],
                    windows=lambda n: types.SimpleNamespace(t=torch.zeros(int(n), dtype=torch.uint8), size=int(n), reply={"kind": "test"}))
    st.open_windows()
    st.land_bulk()
    st.accept()
    ops.phase = "queue"
    return bs, ops, st, regs


def _pb(seq0=0):
    return PS.PassBlocks(pass_no=seq0, blocks=[T.blk(seq0, [(0, 0, 8, 0, 0)], pass_no=seq0),
                                               T.blk(seq0 + 1, [(0, 0, 4, 8, 8), (1, 4, 4, 0, 0)], pass_no=seq0)],
                         logit_rows={seq0: [(0, 7)]}, last=False)


def _flag(t, off, v=16):
    t[off: off + 4].view(torch.int32)[0] = v


def test_the_stage_waits_on_the_credit_block_not_on_its_inbox_window():
    _bs, ops, st, regs = _stage({"hand_out": {"name": "cw_hand"}})
    assert st.credit_blocks["hand_out"] is regs["cw_hand"] and st.out_credit_off == 0
    lay = st.spec.out.layout
    for slot in range(lay.depth):                                            # the downstream consumed its slots: the words land in the credit BLOCK
        _flag(regs["cw_hand"].t, lay.consumed_flag(slot))
    waited = []
    ops.before_wait = lambda buf, off, want: waited.append((buf.data_ptr(), off, want))
    run = C1.OneCatRunner(_bs, st)
    run.run(_pb(0))                                                          # the first use of each slot needs no credit ...
    run.run(_pb(2))                                                          # ... the RE-USE of a slot waits for the downstream's consumed word
    out_waits = [w for w in waited if w[0] == regs["cw_hand"].t.data_ptr()]
    assert out_waits, "the hand-out credit wait must read the credit block"
    assert all(w[1] < BT.CREDIT_STRIDE for w in out_waits)                    # flags are block-relative (consumed_flag(k) from the block start)
    assert st.stats["passes"] == 2


def test_a_consumed_word_at_the_legacy_window_offset_does_not_satisfy_a_region_model_wait():
    _bs, ops, st, regs = _stage({"hand_out": {"name": "cw_hand"}})
    lay = st.spec.out.layout
    for slot in range(lay.depth):                                            # the OLD place: inside the card's own window behind credit_offset
        _flag(st.inbox_win.t, st.out_credit_off + lay.consumed_flag(slot))
    run = C1.OneCatRunner(_bs, st)
    run.run(_pb(0))                                                          # first use of the slots: no credit needed
    with pytest.raises(Exception):                                           # the RE-USE waits on the block, which holds no consumed word: the pass cannot finish
        run.run(_pb(2))


def test_a_byte_link_without_its_credit_block_is_refused_by_name():
    bs, ops, _ad, _fac, _logs = B._boot()
    regs = {"down": types.SimpleNamespace(t=torch.zeros(1 << 20, dtype=torch.uint8)),
            "cw_hand": types.SimpleNamespace(t=torch.zeros(BT.CREDIT_STRIDE, dtype=torch.uint8))}
    d = T.spec_dict(episode=4, kv_link=dict(region={"name": "down"}, offset=4096, nbytes=2048, framed=False, salt=1),
                    credit_wait={"hand_out": {"name": "cw_hand"}})            # no "kv" block named
    with pytest.raises(C1.StageRefused, match="credit block"):
        st = bs.acquire(C1.StageSpec.from_dict(d), 0, regions=lambda s: regs[s["name"]],
                        windows=lambda n: types.SimpleNamespace(t=torch.zeros(int(n), dtype=torch.uint8), size=int(n), reply={"kind": "test"}))
        st.open_windows()
