# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-bulkkeep-1125 (224): the V100 stage cards' dense weights stay on the card between episodes.

Z1D27 / Z1D30, every episode: "PF2B-V100W card=v100a ... bytes=465855744 chunks=28", "card=v100b ... bytes=155285248 chunks=10", host "v100w 91-93" ms,
seat "BULK LANDED rank=3 ... 28 chunk(s) in 187-272 ms" -- the same 592 MiB again, behind the seats' answer to the ARM; the V100's stage layers are fixed
for the boot and a warm ARM never touches the bulk buffer. Pinned here: the host's book (written when a stage pass RAN, emptied by a refusal), the ARM
cell that names the kept ranks (word 2 of the owners cell), and the seat's check (the buffer must hold exactly this payload). CPU only, never -n."""
from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_pf2b_order as OR  # noqa: E402


def _job(card, l0, l1, nbytes):
    return types.SimpleNamespace(card=card, layers=(l0, l1), payload_bytes=nbytes)


@pytest.fixture()
def EX(monkeypatch):
    from flliper.srt import formhp_pf2b_exec as ex

    monkeypatch.delenv(ex.BULK_KEEP_ENV, raising=False)
    ex._BULK_HELD.clear()
    yield ex
    ex._BULK_HELD.clear()


def test_224_the_hosts_book_sent_first_kept_after_a_pass_ran_emptied_by_a_refusal(EX, monkeypatch):
    a, b = _job("v100a", 36, 39, 465855744), _job("v100b", 26, 27, 155285248)
    assert EX.bulk_keep_split([a, b]) == ([a, b], [])                    # a boot's first episode: everything is sent
    EX.bulk_keep_note_ran([a, b])                                        # its first stage pass came home whole
    assert EX.bulk_keep_split([a, b]) == ([], [a, b])
    assert EX._bulk_job_key(a) == (OR.RANKS["v100a"], (36, 39, 465855744))
    # another cut for one card (other layers / other bytes): that card is sent again
    c = _job("v100a", 37, 40, 465855744)
    assert EX.bulk_keep_split([c, b]) == ([c], [b])
    EX.bulk_keep_clear("episode 9 refused: ARM refused by a peer")       # nothing is assumed to stand any more
    assert EX.bulk_keep_split([a, b]) == ([a, b], [])
    EX.bulk_keep_note_ran([a, b])
    monkeypatch.setenv(EX.BULK_KEEP_ENV, "0")                            # the switch: sent at every episode
    assert EX.bulk_keep_split([a, b]) == ([a, b], [])


def test_224_the_arm_names_the_kept_ranks_and_an_arm_without_them_names_none():
    segs = [("5090", 0, 26), ("v100b", 26, 27), ("3080a", 27, 36), ("v100a", 36, 39), ("3080b", 39, 48)]
    job = lambda ep: OR.OP_ARM | (int(ep) << 2)                          # noqa: E731 -- the control record's job word: op | episode << 2 (``decode``)
    kept = tuple(sorted((OR.RANKS["v100a"], OR.RANKS["v100b"])))
    o = OR.order_from_plan(segs, 2048, 2, episode=7, owners=(0, 1, 2, 3, 4), bulk_kept=kept)
    op, ep, back = OR.decode(OR.arm_cells(o), job(7))
    assert op == OR.OP_ARM and ep == 7 and tuple(back.bulk_kept) == kept and tuple(back.owners) == (0, 1, 2, 3, 4)
    assert [(sg.card_rank, sg.l0, sg.l1) for sg in back.segments] == [(sg.card_rank, sg.l0, sg.l1) for sg in o.segments]
    o2 = OR.order_from_plan(segs, 2048, 2, episode=8, owners=(0, 1, 2, 3, 4))
    assert tuple(OR.decode(OR.arm_cells(o2), job(8))[2].bulk_kept) == ()               # as before: every V100 stage gets its weights sent
    o3 = OR.order_from_plan(segs, 2048, 2, episode=9, bulk_kept=(OR.RANKS["v100a"],))  # no owner set stated: the cell is written for the kept mask alone
    back3 = OR.decode(OR.arm_cells(o3), job(9))[2]
    assert tuple(back3.bulk_kept) == (OR.RANKS["v100a"],) and tuple(back3.owners) == ()


def test_224_the_seat_keeps_only_exactly_this_payload():
    from flliper.srt import formhp_pf2b_compute_1cat as C1

    derived = []
    st = C1.BootStage.__new__(C1.BootStage) if hasattr(C1, "BootStage") else None
    cls = type(st) if st is not None else None
    if cls is None or not hasattr(cls, "keep_bulk"):
        cls = next(c for c in vars(C1).values() if isinstance(c, type) and hasattr(c, "keep_bulk"))
        st = cls.__new__(cls)
    st.spec = types.SimpleNamespace(layers=(36, 39), episode=5)
    st.bulk_bytes, st._bulk_buf, st.allocated = 465855744, object(), True
    st.ops = types.SimpleNamespace(stream_ctx=lambda: __import__("contextlib").nullcontext())
    st._derive_weights = lambda: derived.append(1)
    st._bulk_key = None
    assert st.keep_bulk() is False and not derived                       # nothing landed on this stage yet
    st._bulk_key = cls.bulk_key_of(st.spec, st.bulk_bytes)
    assert st.keep_bulk() is True and derived == [1]                     # the same layers, the same bytes: only the episode's derived weights are made
    st.spec = types.SimpleNamespace(layers=(37, 40), episode=6)          # another cut: not this payload
    assert st.keep_bulk() is False
    st.spec = types.SimpleNamespace(layers=(36, 39), episode=7)
    st._bulk_buf = None                                                  # the stage was released: nothing stands
    assert st.keep_bulk() is False


def test_226_the_v100_stage_sends_no_state_out_for_the_padding_scratch_ordinal():
    """Z1D25 / Z1D27: a pass with a short (padded) last block inside an episode -- both V100 stages computed every block, sent a
    STATE_OUT for the scratch ordinal too ("state_out=3" after two passes), stood 30 s on a credit that never came and took the server down. The 3080
    stage has skipped the scratch ordinal since 11.11. (part 4c review C2); the V100 stage does now."""
    import torch

    from flliper.srt import formhp_pf2b_compute_1cat as C1

    cls = next(c for c in vars(C1).values() if isinstance(c, type) and "_state_out" in vars(c) and "_bsend" in dir(c))
    st = cls.__new__(cls)
    sent = []
    st.spec = types.SimpleNamespace(state_out_link=object(), g={})
    st.gdn_layers = [36]
    st.pages = types.SimpleNamespace(slot_of=lambda o: 0 if o >= 0 else 1)
    st.pools = types.SimpleNamespace(conv={36: torch.zeros(2, 4, dtype=torch.float16)}, ssm={36: torch.zeros(2, 4, dtype=torch.float32)})
    st.stats = {"state_out": 0}
    st._bsend = lambda link, payload: sent.append((link, int(payload.numel())))
    orig = C1.kv_payload_spec
    C1.kv_payload_spec = lambda *a, **k: [(f"{C1.WB_SSM}36.0", None, None), (f"{C1.WB_SSM}36.1", None, None)]
    try:
        st._state_out([0, -1])                      # the real request and the padding scratch segment of the short block
    finally:
        C1.kv_payload_spec = orig
    assert st.stats["state_out"] == 1 and len(sent) == 1 and sent[0][0] == "state_out_link"
