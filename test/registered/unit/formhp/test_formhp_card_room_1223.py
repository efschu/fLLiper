# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1223: what a card can really still give is ONE figure (formhp_card_room), and nobody works it out as "free + reserved - allocated" again.

  * the 5090 of run 7 (23.12.): 1 600 MiB of torch's cache, 83 of them can go back; the graphs' pools, the kept pass pool and the blocks beside live ones stay where they are;
  * from the list of segments and from the counters alike; what a map thread is about to lay is not free any more; unreadable is said, never guessed;
  * the boot looks of the prompt kernels, the A/B of the fused cold wave, the grouped conversion and the 3080s' cold ring ask it;
  * a new "reserved - allocated" anywhere in flliper.srt is found here, with the place and what to call instead."""
from __future__ import annotations

import ast
import os
import pathlib
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_card_room as CR  # noqa: E402
from flliper.srt import formhp_chunk_fit as CF  # noqa: E402
from flliper.srt import formhp_pfpool as PP  # noqa: E402
from flliper.srt.expfmt.kernel_impl import marlin_grouped_batch as MG  # noqa: E402  (all of them imported before the tests claim a card is there)
from flliper.srt.layers.moe import formhp_peer_cold as PC  # noqa: E402
from flliper.srt.layers.moe import formhp_pffp4 as FP4  # noqa: E402
from flliper.srt.planner import graph_pool_ledger as GPL  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=25, suite="base-a-test-cpu")
MIB, OWN, LANE = 1 << 20, 0x100, 0x200


def _seg(total, live, pool=(0, 0), stream=OWN, device=0, pending=0):
    """A segment of ``total`` MiB with ``live`` MiB in use (``pending`` of the rest still waits for its stream)."""
    blocks = ([{"state": "active_allocated", "size": live * MIB}] if live else []) + ([{"state": "active_pending_free", "size": pending * MIB}] if pending else [])
    blocks.append({"state": "inactive", "size": (total - live - pending) * MIB})
    return {"device": device, "stream": stream, "segment_pool_id": pool, "total_size": total * MIB, "active_size": (live + pending) * MIB, "blocks": blocks}


@pytest.fixture
def card(monkeypatch):
    """general: 83 whole, 440 beside live blocks; graphs 950 free (662 of it split, 288 whole); a kept pass pool with 127 (whole)."""
    segs = [_seg(43, 0), _seg(40, 0, stream=LANE), _seg(500, 60), _seg(20000, 20000), _seg(2662, 2000, pool=(0, 3)), _seg(288, 0, pool=(0, 5)), _seg(127, 0, pool=(0, 77)), _seg(64, 0, device=1)]
    mine = [s for s in segs if s["device"] == 0]
    total, live = sum(s["total_size"] for s in mine), sum(b["size"] for s in mine for b in s["blocks"] if b["state"] == "active_allocated")
    split = sum(b["size"] for s in mine for b in s["blocks"] if b["state"] == "inactive" and s["active_size"])
    free = [856]
    for k, v in dict(is_available=lambda: True, current_device=lambda: 0, mem_get_info=lambda *a: (free[0] * MIB, 32607 * MIB), memory_snapshot=lambda *a, **k: segs,
                     memory_reserved=lambda *a: total, memory_allocated=lambda *a: live,
                     memory_stats=lambda *a: {"reserved_bytes.all.current": total, "allocated_bytes.all.current": live, "inactive_split_bytes.all.current": split}).items():
        monkeypatch.setattr(torch.cuda, k, v)
    monkeypatch.setattr(torch._C, "_cuda_memoryStats", lambda i: {k: {"all": {"current": v}} for k, v in (("reserved_bytes", total), ("allocated_bytes", live), ("inactive_split_bytes", split))}, raising=False)
    monkeypatch.setattr(GPL, "last_private_free_or_none", lambda: 950 * MIB)
    monkeypatch.setattr(GPL, "last_graph_split_free_bytes", lambda: 662 * MIB)
    monkeypatch.setattr(PP, "kept_free_bytes", lambda: 127 * MIB)
    monkeypatch.setattr(PP, "kept_split_free_bytes", lambda: 0)
    monkeypatch.setattr(CF, "ceiling_mapup_pending_bytes", lambda: 0)
    monkeypatch.setattr(CF, "seat_map_pending_bytes", lambda: 0, raising=False)
    assert total - live == 1600 * MIB                                           # what the sum before took for free
    return free


@pytest.mark.parametrize("exact", [True, False])
def test_of_1600_mib_of_cache_83_can_go_back(card, exact):
    assert CR.whole_free_bytes(0, exact) == 83 * MIB
    assert CR.available_bytes("cuda:0", exact) == CR.available_bytes(None, exact) == (856 + 83) * MIB


def test_a_block_that_waits_for_its_stream_keeps_its_segment(card, monkeypatch):
    monkeypatch.setattr(torch.cuda, "memory_snapshot", lambda *a, **k: [_seg(43, 0), _seg(40, 0, pending=8)])
    assert CR.whole_free_bytes(0) == 43 * MIB

    def old(*a):
        return [_seg(20, 0)]
    monkeypatch.setattr(torch.cuda, "memory_snapshot", old)                     # a torch without the keyword
    assert CR.whole_free_bytes(0) == 20 * MIB


def test_without_a_record_of_the_graphs_every_block_beside_a_live_one_is_taken_off(card, monkeypatch):
    """The 3080s and the V100s: 1 600 less 1 102 beside live blocks; the graphs' whole segments cannot be told apart from the counters -- the list can."""
    monkeypatch.setattr(GPL, "last_private_free_or_none", lambda: None)
    assert CR.whole_free_bytes(0, exact=False) == (1600 - 440 - 662) * MIB and CR.whole_free_bytes(0) == 83 * MIB


def test_what_is_on_its_way_is_not_free(card, monkeypatch):
    monkeypatch.setattr(CF, "ceiling_mapup_pending_bytes", lambda: 504 * MIB)
    monkeypatch.setattr(CF, "seat_map_pending_bytes", lambda: 702 * MIB)
    assert CR.on_the_way_bytes() == 1206 * MIB and CR.available_bytes(0) == 0
    monkeypatch.setattr(CF, "seat_map_pending_bytes", lambda: 1 // 0)
    assert CR.on_the_way_bytes() == 0


def test_unreadable_is_said(card, monkeypatch):
    monkeypatch.setattr(torch._C, "_cuda_memoryStats", lambda i: 1 // 0, raising=False)
    assert CR.whole_free_bytes(0, exact=False) == 83 * MIB                       # a torch without the raw reader: the flattened one
    monkeypatch.setattr(torch.cuda, "memory_stats", lambda *a: {})
    assert CR.whole_free_bytes(0, exact=False) is None and CR.available_bytes(0, exact=False) == 856 * MIB      # the driver's own figure stands
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: 1 // 0)
    assert CR.available_bytes(0) is None and CR.available_bytes("cpu") is None
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert CR.available_bytes(0) is None


def test_who_asks_it(card, monkeypatch):
    want = (856 + 83) * MIB
    assert CR.available_bytes("cuda:0") == want
    assert FP4.card_room_bytes("cuda:0") == MG._avail_bytes(torch.device("cuda:0")) == want
    assert FP4.card_room_bytes("cpu") is None and MG._avail_bytes(torch.device("cpu")) is None
    ring = PC.PeerColdExecutor.__new__(PC.PeerColdExecutor)
    ring.mem_fn, ring.cuda, ring.device = None, True, torch.device("cuda:0")
    assert ring._avail_bytes() == want
    ring.cuda = False
    assert ring._avail_bytes() == 0


# ------------------------------------------------------------------------------------------------------------------- nobody works it out again
#: who may take "reserved - allocated", and what it is there. A new place: ask formhp_card_room.available_bytes (or say here what the difference is for).
ALLOWED = {
    "formhp_lend_rows.py": "what torch HOLDS, so that a decode's posts are not kept free a second time -- never as room to give",
    "formhp_card_room.py": "the figure itself",
    "formhp_chunk_fit.py": "a pass's fit: it takes the graphs' share, the kept pools and the blocks beside live ones off by name (pool-booked, graph-private)",
    "formhp_pfpool.py": "an instrument: the cache at a pass's start",
    "formhp_lend_rows.py": "how much of the ledger's cache post torch holds already, measured as the post was; the lend takes no room from it: the driver's free bytes alone are that",
    "formhp_peer_vram.py": "a 3080's own streams take their split blocks again; the width it prices is measured with them",
    "formhp_side_mem.py": "the raw reader (reserved, allocated)",
    "layers/moe/formhp_swap_cascade.py": "alloc_cache_bytes: the raw difference; its readers trim first and count the driver's free",
    "formhp_construct.py": "the load ledger's line (an instrument)",
    "formhp_pf2b_compute_1cat.py": "what stayed cached behind an empty_cache (an instrument)",
    "formhp_pf2b_v100fixed.py": "as above",
    "mem_cache/kv_vmm_backing.py": "whether an empty_cache is worth it; the driver's free is read again behind it",
    "model_executor/model_runner_kv_cache_mixin.py": "the boot's balance: fragmentation as a post of its own, measured before the cache is emptied",
    "planner/residency_census.py": "a census line",
    "speculative/draft_kv_producer.py": "what an empty_cache could not hand out (an instrument)",
    "formhp_pdv100_proc.py": "the V100 process of the 95B: no recorded graphs, its slots are its own",
    "managers/funding_authority.py": "27B: priced by honest_cache_pricing (test_honest_cache_pricing_852)",
    "managers/corridor_admission.py": "27B: as above",
    "managers/phase_flip_runtime.py": "27B: a flip empties the cache first",
    "managers/pdflip_memory_saver.py": "27B: a census line",
    "pdflip/extend_trim.py": "27B: a trim's own line",
    "pdflip/vision_rank_runner.py": "27B: the vision rank's idle cache",
}


def _text(node):
    return ast.unparse(node) if node is not None else ""


def own_calculations(src):
    """Lines of ``src`` that take torch's allocated bytes from its reserved ones (as calls, from the stats' names, or from a name one of them was put into)."""
    tree = ast.parse(src)
    res, alc = {"memory_reserved", "reserved_bytes"}, {"memory_allocated", "allocated_bytes"}
    hits = []
    for fn in [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Module))]:
        names = {"r": set(), "a": set()}
        for n in ast.walk(fn):
            if isinstance(n, ast.Assign) and not isinstance(n.value, ast.BinOp):
                t = _text(n.value)
                if "max_memory" in t:
                    continue
                pairs = list(zip(n.targets[0].elts, n.value.elts)) if isinstance(n.targets[0], ast.Tuple) and isinstance(n.value, ast.Tuple) and len(n.targets[0].elts) == len(n.value.elts) else \
                    [(x, n.value) for x in n.targets]
                for x, v in pairs:
                    vt = _text(v)
                    if isinstance(x, ast.Name):
                        names["r"].add(x.id) if any(k in vt for k in res) and not any(k in vt for k in alc) else None
                        names["a"].add(x.id) if any(k in vt for k in alc) and not any(k in vt for k in res) else None

        def of(node, words, known):
            t = _text(node)
            return "max_memory" not in t and (any(w in t for w in words) or any(isinstance(x, ast.Name) and x.id in known for x in ast.walk(node)))

        for n in ast.walk(fn):
            if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Sub) and of(n.left, res, names["r"]) and of(n.right, alc, names["a"]):
                hits.append(n.lineno)
    return sorted(set(hits))


def test_the_finder_finds_them():
    one = "import torch\ndef f(d):\n    return int(torch.cuda.mem_get_info(d)[0]) + int(torch.cuda.memory_reserved(d)) - int(torch.cuda.memory_allocated(d))\n"
    two = "def f(st):\n    r = st['reserved_bytes.all.current']\n    a = st['allocated_bytes.all.current']\n    return max(0, r - a)\n"
    three = "def f(c):\n    r0, a0 = c.memory_reserved(), c.memory_allocated()\n    return (r0 >> 20) - (a0 >> 20)\n"
    four = "def f(c):\n    r = c.memory_reserved()\n    c.empty_cache()\n    return r - c.memory_reserved(), c.max_memory_reserved() - c.memory_allocated()\n"
    assert own_calculations(one) == [3] and own_calculations(two) == [4] and own_calculations(three) == [3] and own_calculations(four) == []


def test_nobody_new_takes_the_whole_cache_for_free():
    root = pathlib.Path(CR.__file__).parent
    found = {}
    for p in sorted(root.rglob("*.py")):
        src = p.read_text(encoding="utf-8", errors="replace")
        if "memory_reserved" in src or "reserved_bytes" in src:
            lines = own_calculations(src)
            if lines:
                found[p.relative_to(root).as_posix()] = lines
    new = {k: v for k, v in found.items() if k not in ALLOWED}
    assert not new, (f"{new}: reserved - allocated is not what the card can still give (graphs' pools, kept pools and blocks beside live ones are in it). Take formhp_card_room.available_bytes, or name the "
                     "place and what the difference is for in ALLOWED")
    assert len(found) >= 5                                                      # (it still looks)
