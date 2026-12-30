# SPDX-License-Identifier: Apache-2.0
"""FORMHP-V100-WINDOWS (formhp_member_windows): what the experts compute with goes from the 5090 to a V100 and back card to card.

The real link selection, transports, exchange and control over memory of this process: five ranks, two 3080s and two V100s. A V100's window is memory a stand-in driver hands out and the host's stand-in maps."""
from __future__ import annotations

import ctypes
import dataclasses
import os
import threading
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import test_formhp_einecode_la10_transport_1113 as la10
import test_formhp_qwen_mixed_inbox_1223 as mixed
import torch

from flliper.srt import formhp_construct as fc
from flliper.srt.layers.moe import formhp_control as ctl
from flliper.srt.layers.moe import formhp_exchange as fx
from flliper.srt.layers.moe import formhp_member_windows as mw
from flliper.srt.layers.moe import formhp_transport as ft
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="stage-a-test-cpu")
H, SUB = la10.H, mixed.SUB


def _rank():
    return int(threading.current_thread().name.removeprefix("rank"))


class Cards:
    """The BAR1 of the V100s: address -> memory. ``no_pin`` / ``no_map`` = ranks whose window cannot be made / mapped, ``shifted`` = ranks whose window the host maps somewhere else."""

    def __init__(self, no_pin=(), no_map=(), shifted=()):
        self.no_pin, self.no_map, self.shifted, self.bars, self.freed, self.unmapped, self.busy, self.most = no_pin, no_map, shifted, {}, [], [], 0, 0

    def drivers(self):
        cards = self

        class Pin:
            def alloc(self, device, size):
                if _rank() in cards.no_pin:
                    raise RuntimeError("NV_ESC_NVV_BAR1_PIN status 81")
                cards.busy += 1
                cards.most = max(cards.most, cards.busy)
                t = torch.zeros(size + 4096, dtype=torch.uint8)
                cards.busy -= 1
                cards.bars[f"card{_rank()}"] = t
                return {"bar1_offset": 1 << 20, "tensor": t[:size], "rank": _rank()}

            def bdf(self, device):
                return f"card{_rank()}"

            def free(self, a):
                cards.freed.append(a["rank"])

        class Reach:
            def map(self, bdf, off, n):
                r = int(bdf[4:])
                if r in cards.no_map:
                    raise RuntimeError("cudaHostRegister(IoMemory) failed")
                return types.SimpleNamespace(dev_ptr=int(cards.bars[bdf].data_ptr()) + (4096 if r in cards.shifted else 0), bar1_offset=off, length=n, r=r)

            def unmap(self, m):
                cards.unmapped.append(m.r)

        class Copies:
            def memcpy_async(self, to, at, n, _stream):
                ctypes.memmove(int(to), int(at), int(n))

        return Pin, Reach, Copies


def _geometry(short=(3, 4), **kw):
    base = la10._geometry((1, 2, 3, 4))
    return ctl.geometry_with_control(dataclasses.replace(base, window_bytes=1, short_windows=short or (), **kw), 64)


def _world(tmp_path, cards, geo, refuse=(), on=True):
    calls, regs, lines = [], {}, []
    links = la10._run_ranks(lambda rv: ft.select_exchange_link(
        rv, geo.window_bytes, group=object(), device=torch.device("cpu"), directory=str(tmp_path), bar1_opener=la10._opener([], regs.setdefault("down", {})),
        bar1_up_opener=mixed._up_opener(calls, regs, refuse), log=lines.append, peers=(1, 2), members=(3, 4), near_bytes=geo.host_part_slot(4, 0), member_windows=on,
        member_bytes=geo.window_bytes_of(3), own_bytes={p: geo.window_bytes_of(p) for p in (1, 2, 3, 4)}, member_drivers=cards.drivers()), 5)
    return links, lines, calls, regs


def test_two_v100s_compute_card_to_card_like_the_3080s(tmp_path):
    cards, geo = Cards(), _geometry()
    links, lines, calls, regs = _world(tmp_path, cards, geo)
    assert all(l.direct == (1, 2, 3, 4) and l.to_host == "bar1" for l in links) and cards.most == 1                  # (one window after the other)
    assert "to_host_path=push_bar1_write:1+2+3+4 members=3:bar1,4:bar1 skipped=-" in lines[0], lines[0]
    assert [ln.split(" why=")[0] for ln in lines if "PARTNER" in ln] == [f"FORMHP-TRANSPORT PARTNER rank={r} answers=push_bar1_write" for r in (1, 2, 3, 4)]
    assert sum("FORMHP-V100-WINDOWS rank=" in ln and "every byte of the window proved" in ln and "GB/s" in ln for ln in lines) == 2
    assert {e for _r, _s, e in calls} == {((1, 0), (2, 0), (3, 0), (4, 0))}                                          # one region of the host card for all
    host, m = links[0].make(0), links[3].make(3)
    assert host.route_names() == {1: "bar1", 2: "bar1", 3: "bar1", 4: "bar1"} and m.route_names()[0] == "bar1" and host.fenced == () and set(host.inboxes) == {1, 2, 3, 4}
    assert isinstance(m.own, ft.Bar1ExchangeTransport) and isinstance(m.routes[0], ft.SplitHostRoute) and m.own.own_at == (1 << 20, cards.bars["card3"].numel() - 4096)
    assert m.local_window(64).data_ptr() == cards.bars["card3"].data_ptr() and host.graph_window_ptr(3) == cards.bars["card3"].data_ptr()
    assert not cards.bars["card3"].any() and not regs[(1, 2, 3, 4)][0].tensor.any()                                   # (the proof leaves zeros)
    for l in links:
        l.close()
    assert sorted(cards.freed) == [3, 4] and sorted(cards.unmapped) == [3, 4]


@pytest.mark.parametrize("device_collect", [False, True], ids=["host thread", "card"])
@pytest.mark.parametrize("short", [(3, 4), (1, 2, 3, 4), ()], ids=["V100s short", "all short", "none short"])
def test_every_partner_is_summed_once_and_nothing_of_it_is_seen_in_the_ram(tmp_path, monkeypatch, device_collect, short):
    cards, geo = Cards(), _geometry(short)
    links, _lines, _calls, regs = _world(tmp_path, cards, geo)
    flag = ft.Bar1ExchangeTransport.flag_word

    def run():
        at = {3: cards.bars["card3"], 4: cards.bars["card4"]}
        out = mixed._run(links, geo, SUB * 4, device_collect=device_collect, monkeypatch=types.SimpleNamespace(
            setenv=monkeypatch.setenv, setattr=lambda o, n, f: monkeypatch.setattr(o, n, (lambda self, dst, off: (int(at[dst].data_ptr()) + int(off), False) if dst in at else f(self, dst, off))
                                                                                   if o is ft.Bar1ExchangeTransport else f)))
        return out

    out, exs, errs = run()
    assert flag is not None and not errs, errs
    assert torch.equal(out[1], torch.cat([torch.full((SUB, H), 10.0 * (k + 1)) for k in range(4)])) and torch.equal(out[2], torch.full((3, H), 10.0))
    ex = exs[0]
    assert ex.near_seats == (0, 1, 2, 3) and ex.fenced_seats == frozenset()
    if device_collect:
        st = ex._dc()
        assert st["on"] and st["chunks"] == 4 and st["fallback_chunks"] == 0 and st["seat_ok"] == {s: True for s in range(4)}, (st["why"], st["seat_why"])
    assert [exs[r].window.numel() for r in (1, 3)] == [geo.window_bytes_of(1), geo.window_bytes_of(3)] and all((geo.window_bytes_of(r) < geo.window_bytes) == (r in short) for r in (1, 2, 3, 4))
    sw = links[0].make(0).own.windows.tensor
    assert not sw[sw != 0].numel()                                                              # requests, answers and their flags: none of them has been in the host's RAM


@pytest.mark.parametrize("what", ["no_pin", "no_map", "shifted"])
def test_one_v100_that_cannot_keeps_the_ram_alone_and_loudly(tmp_path, monkeypatch, caplog, what):
    cards, geo = Cards(**{what: (4,)}), _geometry()
    with caplog.at_level("WARNING", logger=ft.logger.name):
        links, lines, _calls, _regs = _world(tmp_path, cards, geo)
    loud = [r.getMessage() for r in caplog.records if "FORMHP-V100-WINDOWS rank=4" in r.getMessage()]
    assert len(loud) == 1 and "go through the RAM" in loud[0] and {"no_pin": "status 81", "no_map": "does not map its window", "shifted": "are not what rank 0 wrote"}[what] in loud[0], loud
    assert "members=3:bar1,4:host_staged+answers_bar1" in lines[0]
    host, m = links[0].make(0), links[4].make(4)
    assert host.route_names() == {1: "bar1", 2: "bar1", 3: "bar1", 4: "host_staged"} and isinstance(m.own, ft.HostStagedExchangeTransport) and isinstance(m.routes[0], ft.SplitHostRoute)
    assert (4 in cards.freed) == (what == "no_map")
    at = {3: cards.bars["card3"]}
    out, _exs, errs = mixed._run(links, geo, SUB * 4, device_collect=False, monkeypatch=types.SimpleNamespace(setenv=monkeypatch.setenv, setattr=lambda o, n, f: monkeypatch.setattr(
        o, n, (lambda self, dst, off: (int(at[dst].data_ptr()) + int(off), False) if dst in at else f(self, dst, off)) if o is ft.Bar1ExchangeTransport else f)))
    assert not errs and torch.equal(out[1], torch.cat([torch.full((SUB, H), 10.0 * (k + 1)) for k in range(4)]))


@pytest.mark.parametrize("who", [3, 2])
def test_a_card_whose_answers_find_no_way_does_not_take_it_from_the_others(tmp_path, caplog, who):
    """The region of the host card is opened again for the others, once: there is never more than the one the plan has booked."""
    cards, geo = Cards(), _geometry((1, 2, 3, 4))
    with caplog.at_level("WARNING", logger=ft.logger.name):
        links, lines, calls, regs = _world(tmp_path, cards, geo, refuse=(who,))
    others = tuple(r for r in (1, 2, 3, 4) if r != who)
    assert all(l.direct == others for l in links) and set(regs) == {"down", others}              # (what was opened and stands: one region)
    assert ("members=3:bar1+answers_host_staged,4:bar1" if who == 3 else "members=3:bar1,4:bar1") in lines[0]
    assert any(f"PARTNER rank={who} answers=host_staged" in r.getMessage() and "9 of 65536 bytes differ" in r.getMessage() for r in caplog.records)
    host, m = links[0].make(0), links[who].make(who)
    assert set(host.inboxes) == set(others) and not host.pull_partials and isinstance(m.own, ft.Bar1ExchangeTransport)
    assert host.fenced == ((3,) if who == 3 else ()) and (who == 2 or m.routes[0].fenced_flags)


def test_switched_off_the_world_is_as_before(tmp_path, monkeypatch):
    cards, geo = Cards(), _geometry(())
    links, lines, _calls, _regs = _world(tmp_path, cards, geo, on=False)
    assert "members=3:host_staged,4:host_staged" in lines[0] and not cards.bars and links[0].member_ways == () and links[0].make(0).fenced == (3, 4)
    assert mw.on()
    monkeypatch.setenv("FLLIPER_FORMHP_V100_WINDOWS", "0")
    assert not mw.on()
    monkeypatch.setenv(la10.FOREIGN, la10._foreign_env([3, 4])[la10.FOREIGN])
    assert fc._member_windows_of(5) == ()
    monkeypatch.delenv("FLLIPER_FORMHP_V100_WINDOWS")
    assert fc._member_windows_of(5) == (3, 4) and fc._member_windows_of(3) != (3, 4)


def test_a_table_record_is_read_out_of_a_short_window(tmp_path):
    """The host writes the same record into every partner's window; in a short one it lies right behind the request slots, where a long one is empty."""
    geo = _geometry(prefill_sub_chunk_rows=256)
    lay = {r: ctl.ControlLayout.of(geo, 64, r) for r in (1, 3)}
    assert lay[1].inbox_flag == lay[1].base == lay[3].base and geo.required_peer_window_bytes <= lay[3].inbox_flag < lay[3].base - 65536
    assert lay[3].ack_flag(2) == lay[1].ack_flag(2) and lay[3].inbox_end == geo.window_bytes_of(3) and lay[1].inbox_end <= geo.window_bytes
    fabric = ft.InProcessFabric()
    exs = {r: fx.FormhpExchangeV2(ft.FabricTransport(fabric, r), geo, r, dtype=torch.bfloat16) for r in range(5)}
    assert [int(exs[r].window.numel()) for r in (0, 1, 3)] == [geo.window_bytes, geo.window_bytes, geo.window_bytes_of(3)]
    host = ctl.HostControl(exs[0], 64)
    import numpy as np

    cells = np.arange(3 * ctl.CELL_WORDS, dtype=np.int32).reshape(3, ctl.CELL_WORDS)
    host.send(cells, b"12345678", job=7)
    for r in (1, 2, 3, 4):
        at = ctl.ControlLayout.of(geo, 64, r)
        got = exs[r].window[at.inbox_cells: at.inbox_cells + cells.nbytes].view(torch.int32).numpy()
        assert (got == cells.reshape(-1)).all() and exs[r]._read_u32(at.inbox_flag) == host.want
        assert (exs[r].idle_own_window(any_device=True) is None) == (r in (3, 4))              # (nothing of a short one lies idle: a loader that asks gets no control inbox)
    a, _b = exs[0].idle_span_of(geo)
    with pytest.raises(fx.FormhpShapeMismatch, match="of rank 1's window"):
        exs[0]._put_payload(1, torch.zeros(16, dtype=torch.uint8), a)
    with pytest.raises(fx.FormhpShapeMismatch, match="behind the end"):
        exs[0]._put_payload(3, torch.zeros(16, dtype=torch.uint8), geo.window_bytes_of(3) - 8)


def test_an_answer_never_waits_to_be_read_in_a_window_that_has_no_place_for_it():
    fabric = ft.InProcessFabric()

    class Pulls(ft.FabricTransport):
        pull_partials = True

    for short in ((), (3, 4), (1, 2, 3, 4)):
        geo = _geometry(short, prefill_sub_chunk_rows=256)
        exs = {r: fx.FormhpExchangeV2(Pulls(fabric, r), geo, r, dtype=torch.bfloat16) for r in range(5)}
        assert geo.pull_depth >= 1 and {r: exs[r].pull for r in range(1, 5)} == {r: r not in short for r in range(1, 5)}
        assert [exs[0]._pulled(s) for s in range(4)] == [r not in short for r in (1, 2, 3, 4)]


def _booked(fp):
    return fp.member_window_bytes(), fp.member_inbox_mib(), fp.peer_window_saving_mib()


def test_what_a_window_takes_and_what_is_booked_for_it_are_one_number(monkeypatch):
    from flliper.srt import formhp_model_geometry as fmg
    from flliper.srt import formhp_plan as fp
    from flliper.srt import formhp_vram_ledger as fl
    from flliper.srt.layers.moe import formhp_lane

    mib, g = 1 << 20, fmg.boot_geometry()
    slot, part = 16 + 2048 * (g.hidden * 2 + g.top_k * 8), 16 + 2048 * g.hidden * 2
    depth = fc.exchange_buffer_depth()
    monkeypatch.setenv("FLLIPER_FORMHP_PREFILL_FIRST", "1")
    assert not formhp_lane.enabled()
    assert _booked(fp)[:2] == ((0, 0), 0) and _booked(fp)[2] == (2 * depth * part - depth * slot) // mib       # (three cards: no V100, both 3080s have short windows)
    monkeypatch.setenv(la10.FOREIGN, la10._foreign_env([3, 4])[la10.FOREIGN])
    geo = fc.planned_exchange_geometry()
    (own, share), inbox, less = _booked(fp)
    assert geo.short_windows == (1, 2, 3, 4) and own == geo.window_bytes_of(3) == geo.window_bytes_of(1) and depth * slot < own < depth * slot + (64 << 10)
    assert share == depth * part and inbox == -(-2 * share // mib) and less == (geo.window_bytes - own) // mib > 100
    assert fp.v100_member_posts_mib("v100a", 0)[fp.V100_WINDOW_ITEM] == -(-own // mib) and fp.host_post_pool_items_mib()[fp.MEMBER_INBOX_ITEM] == inbox
    assert {fl._TERM_PHASE[k] for k in (fp.PEER_WINDOW_ITEM, fp.V100_WINDOW_ITEM)} == {"capture"}
    monkeypatch.setenv(fp.PEER_SIDE_ENV, "v100:300")
    assert set(fp.v100_member_posts_mib("v100a", 4)) == {fp.PEER_SIDE_MEASURED_ITEM, fp.V100_WINDOW_ITEM, fp.V100_STATION_ITEM}      # (the landing area for the other cards' experts is a post of its own)
    # a prompt's relief lays its block into the empty part of a 3080's window: it stays, and nothing is given away twice
    monkeypatch.setenv("FLLIPER_FORMHP_PF_RELIEF", "3")
    assert fc.planned_exchange_geometry().short_windows == (3, 4) and _booked(fp) == ((own, share), inbox, 0)
    monkeypatch.setenv("FLLIPER_FORMHP_PF_RELIEF", "off")
    monkeypatch.setenv("FLLIPER_FORMHP_SHORT_WINDOWS", "0")
    assert fc.planned_exchange_geometry().short_windows == (3, 4) and _booked(fp)[2] == 0
    monkeypatch.delenv("FLLIPER_FORMHP_SHORT_WINDOWS")
    monkeypatch.setenv("FLLIPER_FORMHP_V100_WINDOWS", "0")
    assert fp.V100_WINDOW_ITEM not in fp.v100_member_posts_mib("v100a", 4) and fp.member_inbox_mib() == 0 and fc.planned_exchange_geometry().short_windows == (1, 2)


def test_with_a_second_lane_every_window_is_whole_and_booked_so(monkeypatch):
    from flliper.srt import formhp_plan as fp
    from flliper.srt.layers.moe import formhp_lane

    monkeypatch.setenv(la10.FOREIGN, la10._foreign_env([3, 4])[la10.FOREIGN])
    monkeypatch.setenv("FLLIPER_FORMHP_PREFILL_FIRST", "1")
    short = fp.member_window_bytes()[0]
    monkeypatch.setenv("FLLIPER_FORMHP_PREFILL_FIRST", "0")
    assert formhp_lane.enabled()
    geo = fc.planned_exchange_geometry()
    assert geo.short_windows == () and fp.member_window_bytes()[0] == geo.window_bytes == geo.window_bytes_of(3) > 3 * short and fp.peer_window_saving_mib() == 0


def test_the_log_says_what_the_way_to_each_seat_takes(tmp_path):
    """The host card's round trip of a seat less that card's own turn, for every seat (devtools/formhp_peerrtt_split.py)."""
    import importlib.util
    import pathlib

    path = pathlib.Path(__file__).resolve().parents[4] / "devtools" / "formhp_peerrtt_split.py"
    if not path.exists():
        pytest.skip("the tree here has no devtools")
    spec = importlib.util.spec_from_file_location("split", path)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    log = tmp_path / "log"
    log.write_text("x FORMHP-GRAPHCLOCK rank=0 seat0_us=190.0/2 seat1_us=300.0/2 detect_us=0.3/1\n"
                   "x FORMHP-PEERSKEW rank=0 layers=3 seats=4 seat0_med_us=180.0,190.0,- seat1_med_us=185.0,185.0,185.0 seat2_med_us=260.0,-,250.0 seat3_med_us=270.0,280.0,275.0 (legend seat9_med_us)\n"
                   + "".join(f"x FORMHP-PEERGRAPH rank={r} seat={r - 1} turn_layer_us={t}/900 readback_us=2.0/3\n" for r, t in ((1, 150.0), (2, 145.0), (3, 180.0), (4, 185.0))))
    got = tool.split(tool.parse(str(log)))["peers"]
    assert {r: d["way_us"] for r, d in got.items()} == {"1": 40.0, "2": 40.0, "3": 80.0, "4": 90.0}


def test_no_way_of_the_exchange_goes_over_the_rams_when_every_v100_can(tmp_path):
    guard = pytest.importorskip("flliper.srt.formhp_way_guard")
    links, _lines, _calls, _regs = _world(tmp_path, Cards(), _geometry())
    ways = [w for r, l in enumerate(links) for w in guard.of_transport(l.make(r), r)]
    assert len(ways) == 8 and not guard.over_ram(ways)
