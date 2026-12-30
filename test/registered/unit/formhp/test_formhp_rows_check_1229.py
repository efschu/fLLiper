# SPDX-License-Identifier: Apache-2.0
"""FORMHP-ROWS-CHECK (the end of a start) and FORMHP-LIVE-AUDIT (the running server) over GGUF experts: a row that is not the checkpoint's is found, whichever card it is on, and named. The
checkpoint (three layers, three sizes), its reader, the arenas and the V100's library are real, the cards are the processor."""

from __future__ import annotations

import inspect
import os
import threading
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import test_formhp_gguf_exchange_1229 as G
import test_formhp_live_audit_exl3_1228 as A
import test_formhp_v100_formats_1107 as FT
import torch
from test_formhp_exl3_onematrix_1222 import ckpt  # noqa: F401

from flliper.srt.expfmt import entry
from flliper.srt.expfmt.formats import gguf as fg
from flliper.srt.expfmt.kernel_impl.gguf_arena import GgufArenaBlock
from flliper.srt.layers.moe import formhp_live_audit as LA
from flliper.srt.layers.moe import formhp_nan_response as NR
from flliper.srt.layers.moe import formhp_rows_check as RC
from flliper.srt.layers.moe import formhp_swap_cascade as SC
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=25, suite="base-a-test-cpu")

L, E = len(G.TYPES), 4
#: [layer][expert] -> who has him: the 5090 (0), a 3080 (1), the RAM (3), a V100 (4). He lies in the row of his number, there is one row more
TIERS = np.array([[0, 1, 3, 4], [3, 0, 4, 1], [4, 3, 1, 0]])
V100 = 4


@pytest.fixture
def start(tmp_path, monkeypatch):
    """``start(wrong={(layer, expert): whose bytes stand in his row})`` -> what every rank has at the end of a start"""
    d, bank = FT._mk_dir(tmp_path, G.TYPES, G.H, G.I, E, 2, fused=False)
    monkeypatch.delenv(RC.ENV, raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_EXPERT_FORMAT", raising=False)
    entry.set_current(entry.FORMATS["gguf"])
    fg.set_boot_checkpoint(d)

    def read(l, e):
        return torch.from_numpy(np.concatenate([bank[l]["gate"][e], bank[l]["up"][e]])), torch.from_numpy(bank[l]["down"][e].copy())

    def block(l, whose):
        rows, (g, u, dn) = [read(l, whose.get(e, 0)) for e in range(E + 1)], (int(t.value) for t in G.TYPES[l])
        return GgufArenaBlock(w2=torch.stack([d_ for _g, d_ in rows]), t1=g, t3=u, t2=dn, w13=torch.stack([g_ for g_, _d in rows]))

    def make(wrong=()):
        wrong = dict(wrong)
        whose = [{e: wrong.get((l, e), e) for e in range(E)} for l in range(L)]
        lib = FT.XG.V100ExpertsGguf(d, {l: list(range(E)) for l in range(L)}, FT.CPU, selection=FT.F.select_for_checkpoint(d), ops=FT.GgmlOpsRef(), log=lambda s: None, prefill_slab_tokens=8)
        for (l, e), other in wrong.items():
            there = lib.read_slot(l, e)
            for f, t in {f: t.clone() for f, t in lib.read_slot(l, other).items()}.items():
                there[f].copy_(t)
        in_ram = TIERS == 3
        return NS(dir=d, tables=NS(num_layers=L, tier_of=TIERS, slot_of=np.where(in_ram, -1, np.arange(E)), cpu_row=np.where(in_ram, np.arange(E), -1)), cards={t: {l: block(l, whose[l]) for l in range(L)} for t in (0, 1)},
                  lib=lib, cpu={l: [fg._GgufOps.cpu_row_view(l, *(p.reshape(-1).clone() for p in read(l, whose[l][e]))) for e in range(E)] for l in range(L)})

    yield make
    entry.set_current(None)
    fg.set_boot_checkpoint(None)


def _ranks(s):
    """The three kinds of rank -> what each says."""
    return [RC.at_start(s.tables, 0, s.dir, blocks=lambda: s.cards[0], cpu=s.cpu), RC.at_start(s.tables, 1, s.dir, blocks=lambda: s.cards[1]), RC.at_start(s.tables, V100, s.dir, lib=s.lib)]


@pytest.mark.parametrize("n", ["", "all", "1"])
def test_the_checkpoints_rows_pass_and_are_counted(start, monkeypatch, n):
    monkeypatch.setenv(RC.ENV, n)
    host, partner, v100 = _ranks(start())
    assert host.startswith("3 on host, 3 on ram: the same bytes") and partner.startswith("3 on peer1:") and v100.startswith("3 on peer3:")


@pytest.mark.parametrize("home", [(0, 0), (1, 0), (2, 2), (2, 0)], ids=["5090", "ram", "3080", "v100"])
def test_the_bytes_of_another_expert_end_the_start(start, monkeypatch, home):
    """Every number in the row is a good one, and no kernel would notice."""
    (l, e), rank = home, {0: 0, 3: 0, 1: 1, 4: 2}[int(TIERS[home])]
    s = start({home: (home[1] + 1) % E})
    asked = [lambda: RC.at_start(s.tables, 0, s.dir, blocks=lambda: s.cards[0], cpu=s.cpu), lambda: RC.at_start(s.tables, 1, s.dir, blocks=lambda: s.cards[1]), lambda: RC.at_start(s.tables, V100, s.dir, lib=s.lib)]
    for i, ask in enumerate(asked):
        if i != rank:
            ask()
            continue
        with pytest.raises(RuntimeError, match=rf"1 row\(s\) are not the checkpoint's: \w+ layer {l} expert {e} row {e}: w"):
            ask()


def test_one_byte_and_the_types_beside_the_rows(start):
    s = start()
    s.cards[1][1].w2[3, 5, 7] ^= 64
    two = int(G.TWO.value)
    at = 5 * s.cards[1][1].w2.shape[2] + 7
    with pytest.raises(RuntimeError, match=rf"peer1 layer 1 expert 3 row 3: w2: 1 of {s.cards[1][1].w2[3].numel()} bytes, the first is byte {at}$"):
        RC.at_start(s.tables, 1, s.dir, blocks=lambda: s.cards[1])
    s.cards[0][2].tt[E, 2] = 19                                              # (nobody lives there yet)
    with pytest.raises(RuntimeError, match=rf"checkpoint's: host layer 2 row 4 says ggml types \[{two}, {two}, 19\], the file's are \[{two}, {two}, {two}\]"):
        RC.at_start(s.tables, 0, s.dir, blocks=lambda: s.cards[0])


@pytest.mark.parametrize("rank, home", [(0, (0, 0)), (1, (2, 2)), (2, (2, 0))], ids=["5090", "3080", "v100"])
def test_the_error_names_the_card_in_the_box(start, monkeypatch, rank, home):
    """Two cards of a kind have the same name, and "peer3" is a number of this server alone: whoever has to look at a card needs its place."""
    (l, e), tier = home, {0: 0, 1: 1, 2: V100}[rank]
    s, file = start({home: (home[1] + 1) % E}), RC.File
    monkeypatch.setattr(torch.cuda, "set_device", lambda d: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda d: NS(name="Tesla X", pci_domain_id=0, pci_bus_id=0x14, pci_device_id=0))
    monkeypatch.setattr(RC, "File", lambda d, pin: file(d))
    where = {0: "host", 1: "peer1", 2: "peer3"}[rank]
    with pytest.raises(RuntimeError, match=rf"1 row\(s\) are not the checkpoint's: {where} \(Tesla X, PCI 0000:14:00\.0\) layer {l} expert {e} row {e}: w.* the first is byte \d+"):
        RC.at_start(s.tables, tier, s.dir, **({"lib": s.lib} if rank == 2 else {"blocks": lambda: s.cards[rank]}), device="card")


def test_how_many(start, monkeypatch):
    s = start()
    s.tables.tier_of = np.zeros_like(TIERS)
    s.tables.slot_of = np.tile(np.arange(E), (L, 1))
    for v, n in (("", L), ("2", 2 * L), ("9", E * L), ("all", E * L)):
        monkeypatch.setenv(RC.ENV, v)
        assert RC.at_start(s.tables, 0, s.dir, blocks=lambda: s.cards[0]).startswith(f"{n} on host:")
    monkeypatch.setenv(RC.ENV, "0")
    assert RC.at_start(s.tables, 0, s.dir, blocks=lambda: 1 / 0) == ""
    monkeypatch.setenv(RC.ENV, "all")
    entry.set_current(entry.FORMATS["nvfp4"])                                     # (its rows are not the file's bytes)
    assert RC.at_start(s.tables, 0, s.dir, blocks=lambda: 1 / 0) == ""


def test_exl3_too(ckpt, monkeypatch):  # noqa: F811
    d, _raw = ckpt
    A.X._boot(d)
    monkeypatch.setenv(RC.ENV, "all")
    drv = A.driver(d)
    blocks = dict(enumerate(drv.store.host.blocks))
    assert RC.at_start(drv.executor.tables, 0, d, blocks=lambda: blocks, cpu=dict(enumerate(drv.store.cpu))).startswith("2 on host, 2 on ram: the same bytes")
    drv = A.driver(d, {(1, 0): 2})
    with pytest.raises(RuntimeError, match="ram layer 1 expert 0 row 0: "):
        RC.at_start(drv.executor.tables, 0, d, blocks=lambda: blocks, cpu=dict(enumerate(drv.store.cpu)))


def test_every_rank_asks_before_its_runtime_is_built():
    from flliper.srt import formhp_construct as FC

    src = inspect.getsource(FC.construct_for_model_runner)
    assert 0 < src.index("fill_deferred(") < src.index("_frk.at_start(boot.tables, TIER_OF_ROLE[role]") < src.index("parts = construct_rank(")


def test_the_running_server_looks_at_gguf_experts(start, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_LIVE_AUDIT_BOOT_N", "9")
    monkeypatch.setattr(SC, "_AUDIT", {"source": None, "why": ""})
    monkeypatch.setattr(NR, "_CONFIRMED", type(NR._CONFIRMED)(maxlen=256))

    def audited(wrong):
        s = start(wrong)
        monkeypatch.setattr(A.RC, "get_server_args", lambda: NS(model_path=s.dir))

        def pull(seat, l, row, rows):
            for f, x in rows.items():
                x.copy_(getattr(s.cards[1][l], f)[row])

        drv = NS(executor=NS(tables=s.tables), mover=NS(device=None), live_map=NS(version=0), store=NS(cpu=s.cpu, host=NS(blocks=s.cards[0])), state="idle", IDLE="idle", disabled=None, _done=threading.Event(),
                 mailbox=NS(bar=NS(paths=NS(ok=lambda reader, seat: seat == 0, pull=pull))))
        drv._done.set()
        src, why = LA.file_rows()
        assert why == ""
        aud = LA.LiveAudit(drv, src)
        assert aud.maybe_start(now=100.0, background=False)
        return aud.last

    got = audited({})
    assert got["findings"] == [] and {n: r["checked"] for n, r in got["res"].items()} == {"host": 3, "peer1": 3, "peer2": 0, "cpu": 3}
    assert A.who(audited({(0, 0): 1, (1, 0): 2, (2, 2): 0})) == ["cpu layer=1 expert=0", "host layer=0 expert=0", "peer1 layer=2 expert=2"]


@pytest.mark.parametrize("wrong", [{}, {(0, 0): 1}])
def test_the_cards_memory_is_given_back(start, monkeypatch, wrong):
    """The start measures what is free on the card next, and nobody has booked what the readers copied there."""
    s, did, file = start(wrong), [], RC.File
    monkeypatch.setattr(RC, "File", lambda d, pin: did.append(f"pin {pin}") or file(d))
    monkeypatch.setattr(torch.cuda, "set_device", lambda d: did.append(d))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: did.append("given back"))
    try:
        RC.at_start(s.tables, 0, s.dir, blocks=lambda: s.cards[0], device="card")
    except RuntimeError:
        assert wrong
    assert did == ["pin True"] + ["card"] * L + ["given back"]
