# SPDX-License-Identifier: Apache-2.0
"""The exact results a start holds its cards against are computed once and read from a file afterwards (gguf_routed.exact_kept, FLLIPER_FORMHP_GGUF_EXACT_KEPT). Each case names the fault it would find:

* a file nobody reads, or numbers that are not the computed ones -> ``second``;
* a key that leaves something out: a new library, kernel, number type or input is held against the old numbers -> ``another``, ``input``;
* two processes of a start, with other threads, that write over each other's file and compute at every start -> ``beside``;
* a damaged file that is believed, or one that is never mended -> ``damaged``;
* a card that is not asked any more, since "the result is there" -> ``asked``;
* a wrong result that is kept and ends every start from then on -> ``wrong``;
* a folder nobody can write to that ends the start -> ``cannot``.
"""

import errno
import glob
import logging
import os
import shutil

import numpy as np
import pytest
import torch

from flliper.srt.expfmt.kernel_impl import gguf_routed as gr
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

H, I, CPU = 512, 256, torch.device("cpu")


@pytest.fixture
def start(tmp_path, monkeypatch):
    """``start(t1, t2, limit)`` = what a new process has from :func:`gr.case`, and how often the exact result was computed for it."""
    monkeypatch.setenv("FLLIPER_FORMHP_GRAPH_LIB_DIR", str(tmp_path / "lib"))
    monkeypatch.delenv(gr.ENV_KEPT, raising=False)
    plain, count = gr.exact, []

    def exact(*a):
        count.append(a[3:5])
        return plain(*a)

    monkeypatch.setattr(gr, "exact", exact)
    monkeypatch.setattr(gr, "_SAID", set())
    monkeypatch.setattr(gr, "_CASES", {})

    def new(t1=19, t2=16, limit=10.0):
        gr._CASES.clear(), gr._SAID.clear(), count.clear()
        made = gr.case(t1, t2, H, I, limit)
        return made, len(count)

    new.plain, new.files = plain, lambda: sorted(glob.glob(str(tmp_path / "lib" / "*")))
    return new


@pytest.mark.parametrize("t1,t2", [(19, 19), (19, 16), (16, 16)])
def test_the_second_start_reads_what_the_first_has_computed(start, t1, t2):
    (*given, first), n = start(t1, t2)
    (*again, second), m = start(t1, t2)
    assert (n, m) == (1, 0) and len(start.files()) == 1
    assert all(torch.equal(a, b) for a, b in zip(given, again))
    assert second.dtype == torch.float64 and torch.equal(first, second) and torch.equal(second, start.plain(*given[:3], t1, t2, *given[3:], 10.0))


def test_switched_off_nothing_is_read_or_written(start, monkeypatch):
    monkeypatch.setenv(gr.ENV_KEPT, "0")
    assert start()[1] == 1 and start()[1] == 1 and start.files() == []


def _source(tmp_path, monkeypatch, which):
    """One of the sources with a byte more."""
    src = gr.__file__ if which < 0 else os.path.join(gr.CSRC, gr.SOURCES[which])
    new = str(tmp_path / os.path.basename(src))
    shutil.copy(src, new)
    with open(new, "a") as f:
        f.write("\n")
    if which < 0:
        monkeypatch.setattr(gr, "__file__", new)
    else:
        monkeypatch.setattr(gr, "SOURCES", (*gr.SOURCES[:which], new, *gr.SOURCES[which + 1:]))


CHANGES = {
    "limit": lambda t, m: None,
    "torch": lambda t, m: m.setattr(torch, "__version__", "0.0"),
    "mathematics library": lambda t, m: m.setattr(torch.__config__, "show", lambda: "another"),
    "threads": lambda t, m: m.setattr(torch, "get_num_threads", lambda: 77),
    "numpy": lambda t, m: m.setattr(np, "__version__", "0.0"),
    "how it is computed": lambda t, m: _source(t, m, -1),
    **{f"kernel {os.path.basename(n)}": lambda t, m, i=i: _source(t, m, i) for i, n in enumerate(gr.SOURCES)},
}


@pytest.mark.parametrize("what", CHANGES)
def test_another_one_is_computed_again(start, tmp_path, monkeypatch, what):
    assert start()[1] == 1 and start()[1] == 0
    CHANGES[what](tmp_path, monkeypatch)
    gr._GRIDS.clear()
    limit = 9.0 if what == "limit" else 10.0
    (*given, new), n = start(limit=limit)
    assert n == 1 and torch.equal(new, start.plain(*given[:3], 19, 16, *given[3:], limit))
    assert start(limit=limit)[1] == 0                                          # (and that one is kept now)


@pytest.mark.parametrize("which", range(5))
def test_one_bit_of_the_input_is_another_input(start, which):
    (*given, first), _n = start()
    given = [v.clone() for v in given]
    raw = given[which].view(-1).view(torch.uint8)
    at = {0: 0, 1: gr.TYPES[19][1] * 40 + 5, 2: gr.TYPES[16][1] * 40 + 5, 3: 0, 4: 2}[which]        # (blocks of an expert somebody asks for, not of place 0; the first row; a weight's higher bits)
    if which in (1, 2):
        at += int(given[which].stride(0))
    raw[at] ^= 2                                                                # (an expert's number: 1 -> 3; place 0 has no numbers)
    new = gr.exact_kept(tuple(given), 19, 16, 10.0)
    assert torch.equal(new, start.plain(*given[:3], 19, 16, *given[3:], 10.0)) and not torch.equal(new, first)
    other = gr.exact_kept((given[0].float(), *given[1:]), 19, 16, 10.0)          # the same numbers in another type: another key as well
    assert torch.equal(other, new) and gr._case_key(tuple(given), 19, 16, 10.0) != gr._case_key((given[0].float(), *given[1:]), 19, 16, 10.0)


def test_two_processes_with_other_threads_keep_one_each_beside_the_other(start, monkeypatch):
    """The first card's process has other threads than the partner cards': none may write over the other's at every start."""
    for expected in (1, 0, 0):
        for threads in (3, 8):
            monkeypatch.setattr(torch, "get_num_threads", lambda n=threads: n)
            assert start()[1] == expected, (expected, threads)
    assert len(start.files()) == 2


def _damaged(kept: bytes, how: str) -> bytes:
    if how == "short":
        return kept[:-1]
    if how == "long":
        return kept + b"\0"
    if how == "empty":
        return b""
    at = {"key": 3, "checksum": 40, "first number": 64, "last number": len(kept) - 1}[how]
    return kept[:at] + bytes([kept[at] ^ 0x10]) + kept[at + 1:]


@pytest.mark.parametrize("how", ["short", "long", "empty", "key", "checksum", "first number", "last number"])
def test_a_damaged_file_is_not_believed_and_is_mended(start, how):
    (*_given, first), _n = start()
    (path,) = start.files()
    with open(path, "rb") as f:
        kept = f.read()
    with open(path, "wb") as f:
        f.write(_damaged(kept, how))
    (*_given, second), n = start()
    assert n == 1 and torch.equal(first, second)
    with open(path, "rb") as f:
        assert f.read() == kept
    assert start()[1] == 0


def test_the_card_is_asked_at_every_start(start):
    """What is kept is what the card is held against: right cards pass, one that is wrong ends the start, with the file as without."""
    asked = []

    def right(x, gu, down, ids, w):
        asked.append(int(x.shape[0]))
        return start.plain(x, gu, down, 19, 16, ids, w, 10.0).float()

    for _ in range(3):
        asked.clear(), gr._CASES.clear(), gr._SAID.clear()
        gr.check_prompt(right, CPU, 19, 16, 10.0, H, I)
        assert asked == [40, 40, 40, 40, 130, 130] and len(start.files()) == 1
    gr._CASES.clear(), gr._SAID.clear()
    with pytest.raises(RuntimeError, match="types 19 / 16 are wrong on cpu"):
        gr.check_prompt(lambda *a: right(*a).roll(1, 0), CPU, 19, 16, 10.0, H, I)


def test_a_wrong_result_does_not_end_every_start_from_then_on(start, monkeypatch):
    """Computed wrong once (a bit of the host's memory), with a checksum that fits: the start it happens in ends, the next one computes it again."""
    right = lambda x, gu, down, ids, w: start.plain(x, gu, down, 19, 16, ids, w, 10.0).float()  # noqa: E731
    with monkeypatch.context() as m:
        m.setattr(gr, "exact", lambda *a: start.plain(*a) * torch.where(torch.arange(130) == 5, 1e6, 1.0).double()[:, None])
        with pytest.raises(RuntimeError, match="wrong on cpu"):
            gr.check_prompt(right, CPU, 19, 16, 10.0, H, I)
    gr._CASES.clear()
    assert start.files() == []
    gr.check_prompt(right, CPU, 19, 16, 10.0, H, I)
    assert len(start.files()) == 1


def test_a_wrong_file_with_a_right_checksum_does_not_end_the_start_that_reads_it(start):
    """The card is held against a result that is computed there and then, and so is everybody else who asks with the same experts. A card that is wrong is still wrong."""
    right = lambda x, gu, down, ids, w: start.plain(x, gu, down, 19, 16, ids, w, 10.0).float()  # noqa: E731
    (*given, first), _n = start()
    (path,) = start.files()

    def spoil():
        with open(path, "rb") as f:
            key, body = (kept := f.read())[:32], bytearray(kept[64:])
        body[8 * H * 5: 8 * H * 6] = np.full(H, 1e6).tobytes()                     # (a whole row of the decode round's)
        with open(path, "wb") as f:
            f.write(key + gr.hashlib.sha256(key + bytes(body)).digest() + bytes(body))

    spoil()
    made, n = start()
    assert n == 0 and not torch.equal(made[-1], first)                             # it is read and believed ..
    far, wrong = gr.distances(right, CPU, 8, *made)
    assert far < 1e-6 and wrong > 5e-2 and torch.equal(made[-1], first) and start.files() == []      # .. until the card says otherwise
    assert gr.distances(right, CPU, 130, *gr.case(19, 16, H, I, 10.0))[0] < 1e-6
    start(), spoil()
    made, n = start()
    far, _wrong = gr.distances(lambda *a: right(*a).roll(1, 0), CPU, 8, *made)
    assert n == 0 and far > 0.5


@pytest.mark.parametrize("why", ["folder", "disk"])
def test_where_it_cannot_be_kept_it_is_computed_and_said_once(start, tmp_path, monkeypatch, caplog, why):
    if why == "folder":
        (tmp_path / "lib").write_text("no folder")
    else:
        def full(a, b):
            raise OSError(errno.ENOSPC, "No space left on device")

        monkeypatch.setattr(gr.os, "replace", full)
    with caplog.at_level(logging.WARNING, logger=gr.__name__):
        for pair in ((19, 16), (16, 16)):
            made = gr.case(*pair, H, I, 10.0)
            assert torch.equal(made[-1], start.plain(*made[:3], *pair, *made[3:5], 10.0))
    assert len([r for r in caplog.records if "cannot be kept" in r.getMessage()]) == 1
    assert why == "folder" or start.files() == []                                # (nothing half written stays)
