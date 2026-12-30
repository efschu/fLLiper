# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1's embedding in a file (models/deepseek_v41_embed), read by the native reader itself: a prompt's rows, a round's, what is kept in memory, and when the table stays in RAM."""
from __future__ import annotations

import json
import os
import random

import numpy as np
import pytest
import torch

from flliper.srt.models import deepseek_v41_embed as E
from flliper.srt.models.qwen4_exp_ple_prefetch import native_reader_lib

pytestmark = pytest.mark.skipif(native_reader_lib() is None, reason="no compiler for the native reader")


def table(rows=300, hidden=5120, seed=0):
    return torch.randn((rows, hidden), generator=torch.Generator().manual_seed(seed)).to(torch.bfloat16)


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.setenv(E.ENV, str(tmp_path))
    return tmp_path


def bits(t):
    return t.view(torch.int16)


@pytest.mark.parametrize("rows,hidden", [(300, 5120), (3000, 32), (70, 4096)])
def test_a_prompt_s_rows_are_the_table_s(folder, rows, hidden):
    t = table(rows, hidden)
    f = E.open_table(t, "")
    assert f is not None and f.shape == t.shape and f.dtype == t.dtype and f.part == min(hidden * 2, 2048 if hidden == 5120 else 4096)
    g = torch.Generator().manual_seed(1)
    for n in (1, 2, 7, 900, 5000):                                             # most of them more than once, in any order
        ids = torch.randint(0, rows, (n,), generator=g)
        assert torch.equal(bits(f[ids]), bits(t[ids])) and torch.equal(bits(f.on(ids, "cpu")), bits(t[ids]))
    got = f[torch.tensor([3, rows, -1, 3, rows + 7])]                          # outside the table: zeros, as the table in RAM has it
    assert torch.equal(bits(got[0]), bits(t[3])) and torch.equal(got[0], got[3]) and not got[[1, 2, 4]].any() and rows not in f.at and -1 not in f.at


def test_a_round_s_rows_and_what_is_kept_of_them(folder):
    t = table(200, 64)
    f = E.EmbedFile(E.open_table(t, "").path, 200, 64, kept=20 * 128)
    assert len(f.held) == 20
    g, last = random.Random(2), []
    for i in range(800):
        ids = [g.randrange(200) if g.random() < 0.3 else g.choice((last or [0])[-12:]) for _ in range(g.randint(1, 6))]
        at_hand, read, kept = f.has(ids), f.count["read"], last[-20:]
        assert np.array_equal(f.take(ids), bits(t[ids]).numpy()), i
        assert at_hand == (f.count["read"] == read) and at_hand == set(ids).issubset(kept)            # those of the last twenty different tokens, no more
        last = [x for x in last if x not in ids] + sorted(dict.fromkeys(ids), key=lambda x: x not in kept)       # (of one call the new ones count as used last)
        assert len(f.at) == min(20, len(last)) and list(f.at) == last[-20:] and sorted(f.at.values()) == list(range(len(f.at))), i
    assert f.count["kept"] > f.count["read"] > 100 and f.said().startswith("embedding rows: ") and f.count == {"kept": 0, "read": 0}
    f[torch.arange(150, 200)], f[torch.arange(150)]                            # a prompt of more tokens than there is room for: its last ones stay
    assert list(f.at) == list(range(130, 150)) and np.array_equal(f.take([149, 131]), bits(t[[149, 131]]).numpy()) and f.count == {"kept": 2, "read": 0}


def test_the_next_start_reads_the_rows_used_last_first(folder, caplog):
    t = table(200, 64)
    f = E.open_table(t, "")
    assert not f.at                                                            # (nothing is known yet)
    f.take([7, 150, 3]), f.take([7]), f.remember()
    g = E.open_table(t, "")
    assert list(g.at) == [150, 3, 7] and g.has([3, 7, 150]) and np.array_equal(g.take([150, 7]), bits(t[[150, 7]]).numpy()) and g.count == {"kept": 2, "read": 0}
    np.arange(-50, 900, dtype=np.int32).tofile(f.path + ".used")               # whatever stands there, the rows are the file's
    g = E.EmbedFile(f.path, 200, 64, kept=20 * 128)
    assert g.recall() == 20 and list(g.at) == list(range(180, 200)) and np.array_equal(g.take(range(180, 200)), bits(t[180:]).numpy())
    g.path = str(folder / "nowhere" / "x")
    with caplog.at_level("WARNING"):
        g.remember(), g.remember()
    assert sum("is not written down" in r.message for r in caplog.records) == 1 and g.recall() == 0


def test_what_is_kept_of_the_real_table_is_64_mib_at_the_most():
    f = E.EmbedFile("nowhere", 129280, 5120, reader=object())
    assert f.held.nbytes <= 64 << 20 and len(f.held) == 6553 and f.part == 2048


def test_the_first_start_writes_the_file_and_every_other_one_takes_it(folder, caplog):
    t = table(120)
    checkpoint = folder / "m"
    checkpoint.mkdir()
    (checkpoint / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"embed.weight": "model-00001.safetensors"}}))
    with caplog.at_level("INFO"):
        assert E.open_table(t, str(checkpoint)) is not None
    path, note = folder / "embed.weight.bf16", json.loads((folder / "embed.weight.json").read_text())
    assert path.read_bytes() == bits(t).numpy().tobytes() and sorted(os.listdir(folder)) == ["embed.weight.bf16", "embed.weight.json", "m"]
    assert (note["rows"], note["hidden"], note["dtype"], note["bytes"]) == (120, 5120, "bfloat16", 120 * 10240) and len(note["sha256"]) == 64
    assert note["from"]["checkpoint"] == str(checkpoint) and note["from"]["shard"] == "model-00001.safetensors" and note["from"]["tensor"] == "embed.weight"
    was = path.stat().st_mtime_ns
    with caplog.at_level("INFO"):
        assert torch.equal(bits(E.open_table(t, str(checkpoint))[torch.arange(120)]), bits(t))
    assert path.stat().st_mtime_ns == was and "written now" in caplog.records[0].message and "as it was" in caplog.records[1].message
    os.unlink(folder / "embed.weight.json")                                    # a start that ended between the file and its note
    path.write_bytes(b"half")
    assert E.open_table(t, "") is not None and path.read_bytes() == bits(t).numpy().tobytes()


def _flip(folder):
    with open(folder / "embed.weight.bf16", "r+b") as f:
        f.seek(777777)
        b = f.read(1)
        f.seek(777777)
        f.write(bytes([b[0] ^ 1]))


WRONG = {"a bit of the file": (_flip, None, "is not what its note says"), "a shorter file": (lambda d: os.truncate(d / "embed.weight.bf16", 5000), None, "is not what its note says"),
         "another checkpoint": (lambda d: None, 1, "is of another table"), "no file": (lambda d: os.unlink(d / "embed.weight.bf16"), None, "No such file"),
         "a note nobody can read": (lambda d: (d / "embed.weight.json").write_text("{"), None, "JSONDecodeError")}


@pytest.mark.parametrize("what", list(WRONG))
def test_what_does_not_fit_leaves_the_table_in_ram(folder, caplog, what):
    spoil, seed, why = WRONG[what]
    assert E.open_table(table(120), "") is not None
    spoil(folder)
    was = {n: (folder / n).read_bytes() for n in os.listdir(folder)}
    with caplog.at_level("INFO"):
        assert E.open_table(table(120, seed=seed or 0), "") is None
    assert "stays in RAM" in caplog.records[-1].message and why in caplog.records[-1].message
    assert was == {n: (folder / n).read_bytes() for n in os.listdir(folder)}   # nobody writes over what is there


def test_no_folder_no_room_no_reader(folder, caplog, monkeypatch):
    t = table(50)

    def says(why):
        with caplog.at_level("INFO"):
            assert E.open_table(t, "") is None
        assert "stays in RAM" in caplog.records[-1].message and why in caplog.records[-1].message, caplog.records[-1].message
        assert not os.path.isdir(folder) or not [n for n in os.listdir(folder) if ".tmp" in n]

    with monkeypatch.context() as m:
        m.setattr(E.os, "fsync", lambda fd: (_ for _ in ()).throw(OSError(28, "No space left on device")))
        says("No space left")
    assert not os.listdir(folder)
    with monkeypatch.context() as m:
        m.setattr(E, "_reader", lambda *a: (_ for _ in ()).throw(RuntimeError("no native reader")))
        says("no native reader")
    monkeypatch.setenv(E.ENV, str(folder / "nicht da"))
    says("is no folder")
    monkeypatch.delenv(E.ENV)
    with caplog.at_level("INFO"):
        assert E.open_table(t, "") is None                                    # nobody asked for a file: no warning, and no word of an error
    said = caplog.records[-1]
    assert said.levelname == "INFO" and "in RAM as asked" in said.message and "Error" not in said.message


def test_the_whole_table_in_ram_after_all(folder):
    t = table(2100, 32)
    back = E.open_table(t, "").in_ram()
    assert type(back).__name__ == "HostTable" and torch.equal(bits(back.t), bits(t))


def test_a_read_that_fails_is_no_row(folder):
    t = table(300)
    f = E.open_table(t, "")
    os.truncate(f.path, 100 * 10240)
    assert torch.equal(bits(f[torch.tensor([99])]), bits(t[[99]]))
    for ask in (lambda: f.take([200]), lambda: f[torch.arange(90, 260)]):
        with pytest.raises(OSError):
            ask()
    assert 200 not in f.at and list(f.at) == [99]
