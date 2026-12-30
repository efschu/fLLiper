"""nemochonk-422b-1223: a partner card stages a prefill round's streamed experts in two alternating buffers."""
from types import SimpleNamespace as NS

import torch

from flliper.srt.layers.moe import formhp_peer_cold as PC


def _ex(ring_max=64):
    e = object.__new__(PC.PeerColdExecutor)
    e.device, e.cuda, e.ring_max, e._stream = torch.device("cpu"), False, ring_max, NS(_copy_stream=None)
    return e


def test_two_buffers_take_turns_and_the_window_in_use_is_never_written():
    e, S13, S2 = _ex(), (5,), (3,)
    a = e._stage_buf(7, S13, S2)                                    # layer l
    a[0].fill_(1)
    b = e._stage_buf(4, S13, S2)                                    # layer l + 1, staged while l computes
    b[0].fill_(2)
    assert (a[0] == 1).all() and a[0].shape == (7, 5) and b[1].shape == (4, 3)
    c = e._stage_buf(8, S13, S2)                                    # l + 2: the buffer of l (rounded up to 8 rows: it fits)
    assert c[0].data_ptr() == a[0].data_ptr() and (b[0] == 2).all()
    d = e._stage_buf(20, S13, S2)                                   # more rows than the other one holds: it grows, c stays
    assert d[0].data_ptr() != b[0].data_ptr() and d[0].shape[0] == 20 and int(e._bufs[e._buf_i][0].shape[0]) == 24
    assert sum(x is not None for x in e._bufs) == 2
    e._buf_drop(0), e._buf_drop(1)
    assert e._bufs == [None, None]


def test_the_buffer_never_exceeds_the_ring_and_follows_the_shape():
    e = _ex(ring_max=10)
    assert int(e._stage_buf(9, (5,), (3,))[0].shape[0]) == 9 and int(e._bufs[e._buf_i][0].shape[0]) == 10
    e._stage_buf(2, (5,), (3,))
    x = e._stage_buf(9, (6,), (3,))
    assert x[0].shape == (9, 6)


def test_dropping_before_any_window_is_harmless():
    e = _ex()
    e._buf_drop(0)
    e._buf_drop(1)


def test_a_round_takes_its_two_buffers_once_at_the_cards_cap():
    """nacht24: 8, 16, 24 ... rows window after window -- each smaller generation stayed parked behind the copy stream."""
    import numpy as np

    e = _ex(ring_max=64)
    e.card, e.share = 1, NS(stats=np.zeros((3, PC.N_ST)))
    e.share.stats[1, PC.ST_CAP] = 19
    seen = set()
    for n in (3, 5, 9, 12, 17, 19, 18, 4):
        seen.add(e._stage_buf(n, (5,), (3,))[0].data_ptr())
    assert len(seen) == 2 and [int(b[0].shape[0]) for b in e._bufs] == [19, 19] and e._round_held == 19 and "_round_max" not in e.__dict__
    assert e._stage_buf(23, (5,), (3,))[0].shape[0] == 23 and e._round_held == 24      # the split gave more than the cap: it still runs
