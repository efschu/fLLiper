# SPDX-License-Identifier: Apache-2.0
"""FORMHP-LIVE-AUDIT works in bytes of its own (formhp_live_audit.Room).

A look took its buffers on the audit's own stream, where nobody's cached blocks fit: a segment of 20 MiB of the driver that nobody had booked, given back with the next trim of the cache. On a full card it was refused, and the look
did not take place: skipped, among those that are skipped for good reasons.

The real audit over a card as the allocator sees it (test_formhp_allocstamp_1222, with torch's rules for the size of a segment): segments by stream, blocks split and merged, a driver that has nothing left."""

import contextlib
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

import test_formhp_allocstamp_1222 as A  # noqa: E402
import test_formhp_live_audit_slices_1224 as S  # noqa: E402
from flliper.srt import formhp_devorder as devorder  # noqa: E402
from flliper.srt import formhp_plan as fp  # noqa: E402
from flliper.srt import formhp_vram_ledger as vl  # noqa: E402
from flliper.srt.layers.moe import formhp_live_audit as LA  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

bench, torch = S.bench, LA.torch
MIB, MINE, OTHERS = 1 << 20, 0x7A0, A.OWN
#: the fields of one expert as they lie in a slot: the Qwen's (three times in a look), and one that is the file's own bytes (once)
QWEN = ((1638400, 819200, 204800, 102400), 3)
FILE = ((7340032, 3670016, 2048, 1024), 1)


class Card(A.Allocator):
    full = False
    #: the stream a tensor is made on
    now = MINE
    #: torch's segments as they are after the boot: one a stream and size, that grows by whole 20 MiB (by 2 the one for small blocks) and gives back only those in which nothing lives
    grows = False

    def _grow(self, stream, pool, small, size):
        s = next((s for s in self.segs if (s["stream"], s["small"]) == (stream, small)), None)
        if s is None:
            s = {"stream": stream, "pool": pool, "small": small, "blocks": [], "at": (len(self.segs) + 1) << 40}
            self.segs.append(s)
        page = 2 * MIB if small else 20 * MIB
        tail = s["blocks"][-1] if s["blocks"] and s["blocks"][-1]["state"] == "inactive" else None
        more = -(-(size - (tail["size"] if tail else 0)) // page) * page
        if tail:
            tail["size"] += more
        else:
            s["blocks"].append({"state": "inactive", "size": more})
        self._count("allocated", small, segment=1, reserved_bytes=more)

    def malloc(self, size, stream=OTHERS, pool=(0, 0)):
        size = -(-int(size) // 512) * 512
        small = size <= MIB
        fit = [(b["size"], i, s) for s in self.segs if (s["stream"], s["small"]) == (stream, small) for i, b in enumerate(s["blocks"]) if b["state"] == "inactive" and b["size"] >= size]
        if not fit:
            if self.full:
                raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 20.00 MiB.\nThe rest of a long text")
            if self.grows:
                self._grow(stream, pool, small, size)
                return self.malloc(size, stream, pool)
            total = 2 * MIB if small else 20 * MIB if size < 10 * MIB else -(-size // (2 * MIB)) * 2 * MIB
            self.segs.append({"stream": stream, "pool": pool, "small": small, "blocks": [{"state": "inactive", "size": total}], "at": (len(self.segs) + 1) << 40})
            self._count("allocated", small, segment=1, reserved_bytes=total)
            return self.malloc(size, stream, pool)
        _n, i, s = min(fit, key=lambda x: x[:2])
        b = s["blocks"][i]
        if b["size"] > size:
            s["blocks"].insert(i + 1, {"state": "inactive", "size": b["size"] - size})
        b.update(state="active_allocated", size=size)
        self._count("allocated", small, allocation=1, active=1, allocated_bytes=size)
        return b

    def mine(self):
        return [s for s in self.segs if s["stream"] == MINE]

    def mib(self):
        return sum(b["size"] for s in self.mine() for b in s["blocks"]) // MIB

    def idle(self):
        return sum(b["size"] for s in self.mine() for b in s["blocks"] if b["state"] == "inactive")


class Bytes:
    """A tensor of the current stream, as far as the audit's room looks at it."""

    def __init__(self, card, n):
        self.card, self.b = card, card.malloc(n, card.now)

    def data_ptr(self):
        s = self.card._of(self.b)
        return s["at"] + sum(b["size"] for b in s["blocks"][: [b is self.b for b in s["blocks"]].index(True)])

    def __del__(self):
        self.card.free(self.b)


@pytest.fixture(params=[False, True], ids=["whole segments", "segments that grow"])
def w(bench, monkeypatch, request):
    drv, aud = bench
    drv.mover.device = torch.device("cuda", 0)
    card, (fields, copies) = Card(), QWEN
    card.grows = request.param
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_device", lambda *a: None)
    monkeypatch.setattr(torch.cuda, "Stream", lambda *a, **k: types.SimpleNamespace(cuda_stream=OTHERS, synchronize=lambda: None))      # (one of torch's 32: somebody has it already)
    monkeypatch.setattr(devorder, "named_stream", lambda dev, name, **k: types.SimpleNamespace(cuda_stream=MINE, synchronize=lambda: None))

    @contextlib.contextmanager
    def on(stream):
        was, card.now = card.now, stream.cuda_stream
        yield
        card.now = was

    monkeypatch.setattr(torch.cuda, "stream", on)
    monkeypatch.setattr(torch.cuda, "memory_snapshot", lambda include_traces=True: [] if include_traces else card.list())      # (never with the allocator's history)
    monkeypatch.setattr(LA, "_bytes_on", lambda dev, n: Bytes(card, n))
    w = types.SimpleNamespace(drv=drv, aud=aud, card=card, fields=fields, copies=copies, looks=[])
    monkeypatch.setattr(LA, "look_mib", lambda: LA.look_segments(sum(w.fields), w.copies))

    def compare(t, l, e, home, ref=None, later=False):
        held = [Bytes(card, n) for _ in range(w.copies) for n in w.fields]
        w.looks.append((t, e))
        del held
        return "equal", ""

    aud._compare = compare
    return w


def test_on_a_full_card_every_look_takes_place(w, caplog):
    """MUTANT: no room of its own; the driver has nothing, and nobody looks at the experts."""
    S.through(w.aud)                                                              # the first audit, at the first idle boundary: what is booked is there
    n, held = len(w.looks), w.card.mib()
    assert n == 9 and held == w.aud._room.mib
    w.card.full = True
    for _ in range(3):
        w.card.empty_cache()                                                      # .. and a trim between the audits takes nothing of it
        S.through(w.aud)
    assert len(w.looks) > n + 10 and w.aud.no_room == 0 and w.card.mib() == held and "UNBOOKED" not in caplog.text


def test_what_another_one_has_on_its_stream_is_not_counted_as_its_own(w, caplog):
    """Device: a workspace of cuBLAS, 8.125 MiB in a segment of 20, lay on the stream torch gave the audit: "a look took 20 MiB beyond", and the block that keeps the room's segment lay in that one. MUTANT: a stream of torch's 32."""
    theirs = w.card.malloc(8519680, OTHERS)
    S.through(w.aud)
    assert "UNBOOKED" not in caplog.text and w.aud.beyond == 0 and w.card.mib() == w.aud._room.mib
    assert w.aud._room.stay[0].b not in w.card._of(theirs)["blocks"]
    w.card.empty_cache()
    assert w.card.mib() == w.aud._room.mib


def test_between_two_looks_nobody_counts_it_as_free(w):
    S.through(w.aud)
    assert w.card.idle() == 0


@pytest.mark.parametrize("form", [QWEN, FILE, ((3300000, 1650000, 420000, 210000), 3), ((11000000, 5500000, 900000, 450000), 3)], ids=["the Qwen's", "the file's own", "larger", "largest"])
def test_a_look_never_needs_more_than_is_booked_for_it(w, caplog, form):
    """MUTANT: only one segment for small blocks; the second matrix of the Qwen's experts has 0.78 MiB."""
    w.fields, w.copies = form
    S.through(w.aud)
    assert w.card.mib() == w.aud._room.mib == sum(x * y for x, y in zip(LA.look_segments(sum(form[0]), form[1]), (1, 2))) and w.aud.beyond == 0
    assert w.aud._room.mib <= 20 + 8 + 1.4 * form[1] * sum(form[0]) / MIB


def test_a_look_that_takes_more_is_named(w, caplog, monkeypatch):
    monkeypatch.setattr(LA, "look_mib", lambda: (20, 1))
    S.through(w.aud)
    assert w.aud.beyond == w.card.mib() - 22 > 0
    said = [r.getMessage() for r in caplog.records if "UNBOOKED" in r.getMessage()]
    assert len(said) == 1 and f"{w.aud.beyond} MiB beyond the 22" in said[0]


def test_a_look_that_raises_leaves_the_room_as_it_was(w):
    S.through(w.aud)
    held, good = w.card.mib(), w.aud._compare

    def bad(*a, **k):
        held = Bytes(w.card, 1638400)  # noqa: F841 -- alive in the traceback while the room would be taken again
        raise ValueError("a word of the slot could not be read")

    w.aud._compare = bad
    w.card.full = True
    S.through(w.aud)
    w.aud._compare = good
    S.through(w.aud)
    assert w.card.mib() == held and w.card.idle() == 0 and w.aud.no_room == 0


def test_a_look_without_room_is_counted_said_and_made_up_for(w, caplog):
    """Nothing to be had even for the first one. MUTANT: it is skipped like a home without a record, and its turn is over."""
    w.card.full = True
    caplog.set_level("INFO")
    S.through(w.aud)
    n = w.aud.no_room
    assert n > 0 and not [t for t, _e in w.looks if t != 3]
    said = [r for r in caplog.records if "FORMHP-LIVE-AUDIT NO ROOM" in r.getMessage()]
    assert len(said) == 3 and said[0].levelname == "ERROR" and "Tried to allocate 20.00 MiB." in said[0].getMessage() and "The rest" not in said[0].getMessage()
    assert f"no_room={n}" in [r.getMessage() for r in caplog.records if " audit=1 " in r.getMessage()][0]
    w.card.full = False
    S.through(w.aud)
    assert w.aud.no_room == n


def test_a_home_that_could_not_be_looked_at_has_its_turn_in_the_same_round(w, monkeypatch):
    """One home a tier and audit, three on the 5090. MUTANT: the first one's turn is over; it comes when the round begins again."""
    monkeypatch.setenv("FLLIPER_FORMHP_LIVE_AUDIT_BOOT_N", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_LIVE_AUDIT_N", "1")
    for seed in range(4):
        w.aud.rng.seed(seed)
        w.aud.round.clear()
        w.looks.clear()
        w.aud._room, w.card.full = None, True
        w.card.empty_cache()
        S.through(w.aud)
        assert not [1 for t, _e in w.looks if t == 0]
        w.card.full = False
        for _ in range(3):
            S.through(w.aud)
        assert sorted(e for t, e in w.looks if t == 0) == [0, 1, 2]


def test_it_is_booked_where_somebody_will_look(monkeypatch):
    from flliper.srt import formhp_expert_format as ef
    from flliper.srt import formhp_kv_elastic as ke

    real = LA.look_mib()
    assert real == LA.look_segments(fp.expert_layer_bytes(), 3) == (20, 3)
    monkeypatch.setattr(ke, "armed", lambda env=None: True)
    assert fp.live_audit_mib() == 26 and fp.host_post_pool_items_mib()[fp.LIVE_AUDIT_ITEM] == 26 and vl._RUNTIME_ITEM_PHASE[fp.LIVE_AUDIT_ITEM] == "serve"
    monkeypatch.setattr(ke, "armed", lambda env=None: False)                       # nobody opens a storage: the audit says that it is off
    assert fp.live_audit_mib() == 0 and fp.LIVE_AUDIT_ITEM not in fp.host_post_pool_items_mib()
    for form in LA.FILE_FORMS:                                                    # the file's own rows need none
        monkeypatch.setattr(ef, "current", lambda form=form: types.SimpleNamespace(name=form, plan_layer_bytes=lambda h, i, l: 11 << 20))
        assert fp.live_audit_mib() == 24 and LA.look_mib() == (20, 2)
    monkeypatch.setenv("FLLIPER_FORMHP_LIVE_AUDIT", "0")
    assert fp.live_audit_mib() == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
