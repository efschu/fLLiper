"""Changes from prefill to decode, one behind the other, between six processes (pdflip/direct_legs.py): three stages and three ranks as the 27B has them, each a
process of its own with its own pages. What is not mapped cannot be read or written (mprotect), the lanes' windows and the parcels are memory two processes
share, the credits go over the lanes' own sockets, the ranks of the decode group vote over gloo. The test itself is the front.

The scheduler a rank sees is built like the server's: above all, the drafting worker's ``model_runner`` is the TARGET's, its own is ``draft_model_runner``
(:func:`test_the_drafting_workers_hold_the_targets_runner` reads that in their source)."""
from __future__ import annotations

import collections
import contextlib
import ctypes
import itertools
import json
import mmap
import os
import random
import re
import select
import socket
import struct
import subprocess
import sys
import threading
import time
import traceback
import zlib
from pathlib import Path
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

# the 27B in small: its layers, its shares and its order of the free list; rows of 64 bytes on pages of 4 KiB = 64 rows a page, where the server has 2 048
ATTN = tuple(tuple(range(a, b, 4)) for a, b in ((3, 47), (47, 55), (55, 64)))                        # 11, 2 and 3 attention layers
GDN = ((0, 33), (33, 42), (42, 48))
TOKEN_RATIOS, PREFIX = (10, 11, 11), (0, 10, 21, 32)
PLACEMENT = '{"fill_switch": 0.85, "lookahead": 0.02, "policy": "bandwidth", "reapply_every": 32, "shares": [937.0, 604.0, 604.0]}'
STATE_RATIOS, CELL, PAGE = (2, 1, 1), 64, 4096
P_ROWS, D_ROWS, SLOTS = 4000, 6400, 70                                                               # (so many slots that a layer's states lie on several pages)
SMALL, LARGE = 13, 2900                                                                              # tokens: on the first page of every table, and on up to 20
SLOT_BYTES, RING = 32768, 4
WEIGHTS = 150_000                                                                                    # the bytes of a piece of the weights behind the rows on every lane
DIRECT = "-kv_direct "                                                                               # in what a lane says of a parcel


def pattern(n: int, *key) -> bytes:
    """The bytes a thing has wherever it lies: both groups work them out."""
    return random.Random(zlib.crc32(repr(key).encode())).randbytes(int(n))


# ---------------------------------------------------------------------------------------------------------------------------------------------------
# a rank
# ---------------------------------------------------------------------------------------------------------------------------------------------------
libc = ctypes.CDLL(None, use_errno=True)


class Saver:
    """The memory saver of one process (pdflip/tms_csrc): allocations of a tag whose pages come and go. A page that is not mapped cannot be touched."""

    def __init__(self):
        self.alloc, self.keep, self.hole, self.full = {}, [], None, False

    def table(self, nbytes: int):
        import torch

        size = -(-int(nbytes) // PAGE) * PAGE
        mem = mmap.mmap(-1, size)
        t = torch.frombuffer(mem, dtype=torch.uint8)
        self.alloc[t.data_ptr()] = NS(size=size, mapped=[(0, size)], plan=[], active=True, of=dict.fromkeys(range(0, size, PAGE), 0))      # of: page -> the allocation of the card it is of
        self.keep.append((mem, t))
        return t[:nbytes]

    def info(self, ptr: int):
        a = self.alloc.get(int(ptr))
        n = lambda ranges: sum(e - b for b, e in ranges)  # noqa: E731
        return None if a is None else NS(size=a.size, mapped=n(a.mapped), planned=n(a.plan or [(0, a.size)]), active=a.active)

    def set_spans(self, ptr: int, spans, *, now: bool) -> int:
        a = self.alloc[int(ptr)]
        for (b, e), before in zip(spans, [0] + [e for _b, e in spans]):
            if b % PAGE or e % PAGE or not before <= b < e <= a.size:
                return -3
        a.plan = [] if list(spans) == [(0, a.size)] else list(spans)
        if now and a.active:
            self._map(int(ptr), a, a.plan or [(0, a.size)])
        return 0

    def _map(self, ptr: int, a, want) -> None:
        pages = lambda ranges: {p for b, e in ranges for p in range(b, e, PAGE)}  # noqa: E731
        had, now = pages(a.mapped), pages(want)
        for p in sorted(had ^ now):
            if libc.mprotect(ctypes.c_void_p(ptr + p), ctypes.c_size_t(PAGE), 3):
                raise OSError(ctypes.get_errno(), "mprotect")
            ctypes.memmove(ptr + p, os.urandom(PAGE), PAGE)                                      # a page that comes holds somebody else's bytes
            if p in had and libc.mprotect(ctypes.c_void_p(ptr + p), ctypes.c_size_t(PAGE), 0):
                raise OSError(ctypes.get_errno(), "mprotect")
        a.of = {p: a.of[p] for p in had & now}
        for b, e in want:                                                                        # one for every stretch of pages that come
            new = object()
            for p in range(b, e, PAGE):
                new = new if a.of.setdefault(p, new) is new else object()
        a.mapped = list(want)

    def in_one(self, ptr: int, n: int) -> bool:
        """Do these bytes lie in one allocation of the card? True for what is none of the saver's."""
        for base, a in self.alloc.items():
            if base <= ptr < base + a.size:
                return ptr - base + n <= a.size and len({a.of.get(p) for p in range((ptr - base) // PAGE * PAGE, ptr - base + n, PAGE)}) == 1 and self.has(ptr)
        return True

    def pause(self, _tag=None) -> None:
        for ptr, a in self.alloc.items():
            if a.active:
                self._map(ptr, a, [])
                a.active = False

    def resume_rc(self, tag) -> int:
        """``full``: the card has no room for it, and all of it stays asleep (torch_memory_saver_adapter.resume_rc)."""
        if self.full:
            self.full = False
            return 2
        self.resume(tag)
        return 0

    def resume(self, _tag=None) -> None:
        """``hole``: the table that comes back without its last page, as after a plan that was wrong."""
        for ptr, a in self.alloc.items():
            if not a.active:
                a.active, want = True, a.plan or [(0, a.size)]
                if ptr == self.hole:
                    want, self.hole = want[:-1] + [(want[-1][0], want[-1][1] - PAGE)], None
                self._map(ptr, a, want)

    def tag_bytes(self, _tag=None) -> int:
        return sum(self.info(p).mapped if a.active else self.info(p).planned for p, a in self.alloc.items())

    def has(self, ptr: int) -> bool:
        """Is there a page behind this address? True for what is none of the saver's."""
        for base, a in self.alloc.items():
            if base <= ptr < base + a.size:
                return any(b <= ptr - base < e for b, e in a.mapped)
        return True


class Device:
    """The calls of a card (weight_exchange_transport.DeviceOps) on memory of the host. A copy is under way until its stream is waited for; memory that is closed under one ends the process, as
    it would end the card's context. ``fail``: what to do at the n-th copy from now on that goes through a window, or that does not; ``of``: only of those that read a parcel of this process
    ("mine") or of another one ("opened"), or that write into the pool ("pool")."""

    name = "processes"

    def __init__(self, saver: Saver, folder: str, who: str):
        self.saver, self.folder, self.who, self.mine, self.opened, self.windows = saver, folder, who, {}, {}, []
        self.n, self.fail, self.streams, self.flying = 0, None, itertools.count(1), {}

    def set_device(self, _d):
        pass

    def create_stream(self, _d):
        s = next(self.streams)
        self.flying[s] = []
        return s

    def destroy_stream(self, s):
        self.synchronize(s)                                                                      # the driver lets run to its end what was issued
        del self.flying[s]

    def synchronize(self, s):
        while self.flying[s]:
            ctypes.memmove(*self.flying[s][0])
            del self.flying[s][0]

    def ptr_attrs(self, ptr: int):
        return (0, 2, 0) if self.saver.has(int(ptr)) else (0, 0, -1)

    def _file(self, name: str, n: int = 0):
        import torch

        with open(os.path.join(self.folder, name), "r+b" if not n else "w+b") as f:
            if n:
                f.truncate(n)
            mem = mmap.mmap(f.fileno(), 0)
        return mem, torch.frombuffer(mem, dtype=torch.uint8).data_ptr()

    def raw_malloc(self, _device, n):
        name = f"raw-{self.who}-{len(self.mine)}-{time.monotonic_ns()}"
        mem, ptr = self._file(name, int(n))
        self.mine[ptr] = (name, mem, int(n))
        return ptr

    def raw_free(self, ptr):
        name, _mem, n = self.mine[ptr]
        ctypes.memset(ptr, 0xEE, n)                                                              # whoever still reads it reads this
        self.mine[ptr] = (name, _mem, 0)

    def ipc_get_handle(self, ptr):
        return self.mine[ptr][0].encode().ljust(64, b"\0")

    def ipc_open_handle(self, handle):
        assert len(handle) == 64
        mem, ptr = self._file(handle.rstrip(b"\0").decode())
        self.opened[ptr] = mem
        return ptr

    def ipc_close_handle(self, ptr):
        end = ptr + len(self.opened[ptr])
        if any(ptr <= src < end for copies in list(self.flying.values()) for _dst, src, _n in list(copies)):
            print("a parcel was closed under a copy that reads it", file=sys.stderr, flush=True)
            os._exit(31)
        self.opened[ptr] = None

    def memcpy_async(self, dst, src, n, stream):
        window = any(at <= p < at + size for at, size in self.windows for p in (int(dst), int(src)))
        of = {"mine": lambda: any(at <= int(src) < at + x[2] for at, x in self.mine.items()), "pool": lambda: any(at <= int(dst) < at + a.size for at, a in self.saver.alloc.items()),
              "opened": lambda: any(mem is not None and at <= int(src) < at + len(mem) for at, mem in self.opened.items())}
        self.n += bool(self.fail and self.fail["window"] == window and ("of" not in self.fail or of[self.fail["of"]]()))
        if self.fail and self.n >= self.fail["at"]:
            how, self.fail = self.fail["how"], None
            if how == "error":
                raise RuntimeError("cudaMemcpyAsync: the copy that was to fail")
            time.sleep(float(how))
        for at in {int(p) + k for p in (dst, src) for k in (*range(0, int(n), PAGE), int(n) - 1)}:
            if not self.saver.has(at):
                raise RuntimeError("cudaMemcpyAsync: invalid argument")                          # what the driver says of a range that runs out of its pages
        self.flying[stream].append((int(dst), int(src), int(n)))

    def memcpy2d_async(self, dst, dpitch, src, spitch, width, height, stream):
        """The driver takes a copy with a stride only where everything from its first byte to its last lies in one allocation, at either end. A plain one may go over the edge between two."""
        for at, pitch in ((dst, dpitch), (src, spitch)):
            if not self.saver.in_one(int(at), int(pitch) * (int(height) - 1) + int(width)):
                raise RuntimeError("cudaMemcpy2DAsync rc=1 invalid argument")
        for r in range(height):
            self.memcpy_async(dst + r * dpitch, src + r * spitch, width, stream)


def ram_of(torch, bytes_of, older, state=None):
    """What the check asks of the RAM: pools as the arena's (ArenaMHAHostPool.cells and older_than_mine, ArenaMambaPoolHost.state_of) that hold ``bytes_of(layer number, "k" or "v")`` of one conversation, host row i its
    token i. ``older``: its tokens, as ranges, of which they have an earlier computation than the card."""
    marks = torch.zeros(1 << 13, dtype=torch.bool)
    for a, b in older:
        marks[a:b] = True

    def older_than_mine(rows, all_of_them=False):
        if all_of_them:
            marks[rows] = True
        return marks[rows]
    kv = NS(cells=lambda rows, i, x: bytes_of(i, x.lower())[rows], older_than_mine=older_than_mine, marks=marks)
    return NS(entry_map={"kv": NS(host_pool=kv), **({"mamba": NS(host_pool=NS(state_of=lambda part, _row: state[part]))} if state else {})})


def again(torch, rows, older, first=0):
    """These rows, from token ``first`` on, as a second computation of the tokens in ``older`` leaves them: every number one up or down."""
    out = rows.clone()
    for a, b in older:
        a, b = max(0, a - first), max(0, b - first)
        out[a:b] ^= 1
    return out


def tables(saver: Saver, layers, rows: int, layout, slots: int, one_block: bool = False):
    """What a process keeps of K, V and states, and the pool objects it finds them by, as the server has them. ``one_block``: the table of the requests' tokens and that of the convolutions' inputs lie one
    behind the other in one allocation, as on the cards of group P that hold few layers."""
    import torch

    from flliper.srt.mem_cache.memory_pool import MambaPool

    k = [saver.table(rows * CELL).view(rows, 2, CELL // 2) for _ in layers]
    v = [saver.table(rows * CELL).view(rows, 2, CELL // 2) for _ in layers]
    pool = NS(full_attention_layer_id_mapping={layer: i for i, layer in enumerate(layers)}, full_kv_pool=NS(k_buffer=k, v_buffer=v))
    t, c = layout["t_ext"][0][1], sum(n for _o, n in layout["c_ext"][0])
    shape = (layout["L"], slots + 1)
    states = MambaPool.__new__(MambaPool)
    states.device, states.replayssm_write_pos = "cpu", None
    n = shape[0] * shape[1] * c
    block = saver.table(2 * PAGE + n) if one_block else None
    states.asked, conv = (block[: 2 * PAGE], block[2 * PAGE:]) if one_block else (saver.table(2 * PAGE), saver.table(n))      # (the first of the two is wanted at once)
    states.mamba_cache = MambaPool.State(conv=[conv.view(torch.float16).view(*shape, -1, 2)],
                                         temporal=saver.table(shape[0] * shape[1] * t).view(torch.float32).view(*shape, -1, 2, 2))
    return pool, states


def scheduler(saver: Saver, layers, rows: int, layout, slots: int, one_block: bool = False, **more):
    """The scheduler of a rank as far as the direct way goes into it."""
    import torch

    pool, states = tables(saver, layers, rows, layout, slots, one_block)
    target = NS(token_to_kv_pool=pool)
    draft = [saver.table(3 * PAGE).view(-1, 2, CELL // 2) for _ in range(4)]
    drafting = NS(model_runner=target, draft_model_runner=NS(token_to_kv_pool=NS(k_buffer=draft[:2], v_buffer=draft[2:])), clear_cache_pool=lambda: None)
    small = states.asked.view(torch.int32)                                                       # the requests' own table
    host = NS(_layout=layout)
    controller = NS(mem_pool_host=None, mamba_pool_host=host)
    tree = more.pop("tree_cache", None) or NS()
    tree.cache_controller = controller
    return NS(tp_worker=NS(model_runner=target), draft_worker=drafting, tree_cache=tree, req_to_token_pool=NS(mamba_pool=states), small=small, forward_ct=0, **more)


class Rank:
    """One process of either group."""

    READERS = "D"                                                                                # the groups that take something off the lanes

    def __init__(self, cfg):
        import torch

        from flliper.srt.managers.scheduler_components.weight_updater import SchedulerWeightUpdaterManager as Real
        from flliper.srt.mem_cache.hicache_migrate import MambaBlobSpec, conv_extents, temporal_extents
        from flliper.srt.pdflip import bar1_lanes as b1
        from flliper.srt.pdflip import d_seat_vram, d_token_placement
        from flliper.srt.pdflip import direct_handover as DH
        from flliper.srt.pdflip import direct_legs as DL
        from flliper.srt.managers.pdflip_memory_saver import VramCredit
        from flliper.srt.pdflip import wake_room as WR
        from flliper.srt.pdflip.weight_exchange_region import CROSS_PAIRS

        self.torch, self.b1, self.DH, self.DL, self.WR, self.pairs = torch, b1, DH, DL, WR, CROSS_PAIRS
        self.group, self.r, self.folder = cfg["group"], int(cfg["rank"]), cfg["folder"]
        self.saver = Saver()
        self.ops = Device(self.saver, self.folder, f"{self.group}{self.r}")
        DH._BIG, WR._NEAR_OOM = 2 * PAGE + 1, 0
        d_seat_vram.granule_for, d_seat_vram.tms = (lambda _device: PAGE), (lambda: self.saver)
        torch.cuda.current_device, torch.cuda.set_device = (lambda: 0), (lambda _d: None)
        import flliper.srt.distributed.utils as du

        du.get_cp_token_ratios = lambda: list(TOKEN_RATIOS)
        blob = MambaBlobSpec(num_layers=48, num_heads=16, head_dim=2, state_size=2, conv_dim=48, conv_width=2, key_dim=16, value_dim=16, units=4, temporal_itemsize=4, conv_itemsize=2)

        def layout(ratios, rank, lo, hi):
            t, c = temporal_extents(blob, list(ratios), rank)[lo:hi], conv_extents(blob, list(ratios), rank)[3 * lo: 3 * hi]
            return {"L": hi - lo, "t_ext": t, "c_ext": [c[3 * i: 3 * i + 3] for i in range(hi - lo)]}
        self.whole = layout([1], 0, 0, 48)
        if self.group == "P":
            self.layers, self.gdn = ATTN[self.r], range(*GDN[self.r])
            self.sched = scheduler(self.saver, self.layers, P_ROWS + 1, layout([1], 0, *GDN[self.r]), SLOTS, one_block=self.r > 0, ps=NS(pp_rank=self.r))
            self.sched.token_to_kv_pool_allocator, self.sched.req_to_token_pool.mamba_allocator = NS(size=P_ROWS), NS(size=SLOTS)
        else:
            self.layers, self.gdn = tuple(x for a in ATTN for x in a), range(48)
            self.sched = self._decode(layout(STATE_RATIOS, self.r, 0, 48), d_token_placement)
        self.store = DH.Store.of(self.sched)
        self.book = VramCredit(f"card{self.r}", credit_dir=os.path.join(self.folder, "book"))      # one file a card, both groups' processes write it
        have = {"_pdflip_rank": lambda: self.r, "_pdflip_group_name": lambda: self.group, "_pdflip_free_bytes": lambda: 1 << 40, "_pdflip_corridor_floor_bytes": lambda: 0,
                "_pdflip_credit_reader": lambda epoch: (self.book, epoch),
                "_pdflip_card_uuid": lambda: f"card {self.r}",
                "_pdflip_tag_bytes": self.saver.tag_bytes, "_pdflip_xchg_device_ops": lambda: self.ops, "_pdflip_cocard_peer_alive": lambda: True}
        self.wu = object.__new__(type("Updater", (Real,), {"__slots__": (), **{k: staticmethod(v) for k, v in have.items()}}))
        self.wu._pdflip_flip_index_now = None                                                    # (it is in no leg of the front's: there is no other rank's word that ends one)
        self.wu.scheduler, self.wu.memory_saver_adapter = self.sched, self.saver
        DL._weights = lambda _wu: {"w": WEIGHTS}
        self.lanes = self._lanes()
        self.wu._pdflip_bar1 = self.lanes
        if self.group == "D":
            from flliper.srt import formhp_way_guard as guard

            guard.change = lambda what, ram, room, rank: self.told.append((what, ram, room, rank))
            torch.distributed.init_process_group("gloo", init_method=f"file://{self.folder}/votes", rank=self.r, world_size=3)
            self.wu.tp_cpu_group = torch.distributed.new_group([0, 1, 2], backend="gloo")
            self.saver.pause()

    def _decode(self, layout, placement):
        """A rank of the decode group: the allocators and the pool of requests as model_runner_kv_cache_mixin makes them."""
        lo, hi = PREFIX[self.r], PREFIX[self.r + 1]

        def owned(slots):
            off = slots % PREFIX[-1]
            mask = (off >= lo) & (off < hi)
            return mask, ((slots // PREFIX[-1]) * (hi - lo) + off - lo)[mask]
        self.owned = owned
        sched = scheduler(self.saver, self.layers, (D_ROWS // PREFIX[-1] + 1) * (hi - lo), layout, SLOTS, ps=NS(tp_rank=self.r))
        self._pools(sched, D_ROWS)
        placement.arm_on_allocator(sched.token_to_kv_pool_allocator, placement.PlacementSpec.from_json(PLACEMENT))
        sched.tree_cache.cache_controller._dcp_owned_device_rows = owned
        return sched

    def _pools(self, sched, n: int) -> None:
        """The allocators of ``n`` rows and of the states, and what a wake clears."""
        torch = self.torch
        from flliper.srt.mem_cache.allocator.mamba import MambaSlotAllocator
        from flliper.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
        from flliper.srt.mem_cache.memory_pool import HybridReqToTokenPool, ReqToTokenPool

        rows = PagedTokenToKVPoolAllocator(n, 1, torch.float16, "cpu", None, False)
        pool = HybridReqToTokenPool.__new__(HybridReqToTokenPool)
        ReqToTokenPool.__init__(pool, size=4, max_context_len=16, device="cpu", enable_memory_saver=False)
        nothing = NS(clear=lambda: None)
        vars(pool).update(mamba_allocator=MambaSlotAllocator(SLOTS, "cpu"), mamba_pool=sched.req_to_token_pool.mamba_pool, short_conv_pool=nothing, ngram_pool=nothing,
                          mamba_ckpt_pool=None, req_index_to_mamba_index_mapping=torch.zeros(5, dtype=torch.int32), enable_mamba_extra_buffer=False)
        kv = sched.tp_worker.model_runner.token_to_kv_pool
        sched.req_to_token_pool, sched.token_to_kv_pool_allocator = pool, rows
        sched._kv_pools_for_flush = lambda: [kv.full_kv_pool]
        sched._flush_zero_kv_buffers = lambda: [t.zero_() for t in (*kv.full_kv_pool.k_buffer, *kv.full_kv_pool.v_buffer)]

    # -- the lanes --------------------------------------------------------------------------------------------------------------------------------
    def _lanes(self):
        """The lanes' own object; a window is a file both ends map, the credits' connection is made as serve_window and connect_peer make it."""
        lanes = self.b1.Bar1Lanes("n", self.group, self.r, 0, self.pairs, log=lambda line: print(line, file=sys.stderr, flush=True), root=self.folder)
        lanes.deposit_cycle = lambda own=None: None
        for reader, mine in [(g, True) for g in self.READERS if g == self.group] + [(g, False) for g in self.READERS if g != self.group]:      # first what the others wait for
            for i, (s, d) in enumerate(self.pairs):
                if self.r == (d if mine else s):
                    (self._serve if mine else self._reach)(lanes, f"p{i}", reader)
        lanes._connect_credits = self._connect
        return lanes

    def _serve(self, lanes, key: str, reader: str) -> None:
        mem, ptr = self.ops._file(f"window-{reader}-{key}", SLOT_BYTES * RING)
        self.ops.windows.append((ptr, SLOT_BYTES * RING))
        w = NS(dptr=ptr, slot_bytes=SLOT_BYTES, ring=RING, conn=None, keep=mem)
        lanes.recv[key] = w
        name = f"unix{os.urandom(12).hex()}"
        try:                                                                                     # what the lanes have; how much room it says it has for the next frame is its own
            at = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            at.bind(f"\0{name}")
            at.listen(4)
        except OSError:                                                                          # (a container may refuse unix sockets; both are byte streams)
            at = socket.create_server(("127.0.0.1", 0))
            name = str(at.getsockname()[1])
        port = self._port(key, reader)
        Path(port + ".new").write_text(name)
        os.replace(port + ".new", port)

        def serve():
            while True:
                conn, _ = at.accept()
                old, w.conn = w.conn, conn
                conn.sendall(b"ok")
                if old is not None:
                    old.close()
        threading.Thread(target=serve, daemon=True).start()

    def _reach(self, lanes, key: str, reader: str) -> None:
        end, path = time.monotonic() + 1200, os.path.join(self.folder, f"window-{reader}-{key}")
        while not os.path.exists(path) or not os.path.exists(self._port(key, reader)):
            assert time.monotonic() < end, f"nobody serves {key}"
            time.sleep(0.02)
        mem, ptr = self.ops._file(f"window-{reader}-{key}")
        self.ops.windows.append((ptr, SLOT_BYTES * RING))
        lanes.peers[key] = NS(dev_ptr=ptr, slot_bytes=SLOT_BYTES, ring=RING, sock=self._connect(key), keep=mem)

    def _port(self, key: str, reader: str) -> str:
        return os.path.join(self.folder, f"port-{reader}-{key}")

    def _connect(self, key: str):
        """(a rank gives over a lane to the other group only)"""
        name = Path(self._port(key, "D" if self.group == "P" else "P")).read_text()
        if name.startswith("unix"):
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            s.settimeout(10)
            s.connect(f"\0{name}")
        else:
            s = socket.create_connection(("127.0.0.1", int(name)), timeout=10)
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        assert s.recv(2) == b"ok"
        return s

    # -- the steps of a change --------------------------------------------------------------------------------------------------------------------
    def say(self, _x):
        """D goes to sleep: the flush clears its pools (Scheduler.flush_cache), their pages go, and it says what the next change needs."""
        if getattr(self, "awake", False):
            self.sched.req_to_token_pool.clear()
            self.sched.token_to_kv_pool_allocator.clear()
            self.saver.pause()
        self.awake = False
        return self.DL.given(self.wu, ["kv_cache"])

    def read(self, x):
        """P has read these prompts, and the front's flush names them; the pool goes, what fits is said."""
        self.saver.resume()
        torch, tree, twice = self.torch, self.sched.tree_cache, x["twice"]
        from flliper.srt.mem_cache.unified_cache_components.tree_component import ComponentType

        os.environ["FLLIPER_PDFLIP_SWITCH_FILE"] = os.path.join(self.folder, f"switches.P{self.r}.json")
        Path(os.environ["FLLIPER_PDFLIP_SWITCH_FILE"]).write_text(json.dumps({"FLLIPER_PDFLIP_DIRECT_CHECK": "1" if x["check"] else "0"}))
        older = [(at + a, at + b) for i, (rid, _n) in enumerate(x["prompts"]) for at in [sum(n for _r, n in x["prompts"][:i])] for a, b in (() if x["silent"] else twice.get(rid, ()))]
        tree.cache_controller.mem_pool_host, first = ram_of(torch, None, older), 0                           # the conversations' host rows lie one behind the other
        tree.root_node = NS(parent=None)
        free, slot = torch.randperm(P_ROWS, generator=torch.Generator().manual_seed(int(x["seed"]))) + 1, 1
        for rid, n in x["prompts"]:
            rows, free = free[:n], free[n:]
            node = NS(parent=tree.root_node, key=range(n), get_last_hash_value=lambda rid=rid: f"/{rid}", component_data=[NS(value=rows, host_value=torch.arange(first, first + n)), NS(value=None), NS(value=None)])
            first += n
            node.component_data[ComponentType.MAMBA].value = torch.tensor([slot])
            for i, layer in enumerate(self.layers):
                for kind, tab in (("k", self.store.k), ("v", self.store.v)):
                    tab[i][rows] = again(torch, torch.frombuffer(bytearray(pattern(n * CELL, rid, layer, kind)), dtype=torch.uint8).view(n, 2, CELL // 2), twice.get(rid, ()))
            for i, layer in enumerate(self.gdn):
                for part in ("t", "c"):
                    whole = self.store.state_of(part, slot)[i]
                    whole.copy_(torch.frombuffer(bytearray(pattern(whole.numel(), rid, layer, part)), dtype=torch.uint8))
            self.DH.note(tree, rid, node, n)
            slot += 1
        self.DL.want(self.sched, [rid for rid, _n in x["prompts"]] if x["takers"] else None)
        self.DL.collect(self.sched)
        self.sched.req_to_token_pool.mamba_pool.reset_state()
        before = set(self.ops.mine)                                                              # the lanes keep a little memory of their own for good
        self.DL.pack(self.wu, NS(epoch=f"17.{x['seed']}", direct={"takers": x["takers"]} if x["takers"] else None))
        self.packed = set(self.ops.mine) - before
        self.saver.pause()
        self.DL.pool_gone(self.wu)
        return self.DL.given(self.wu, ["kv_cache"])

    def _weights(self, flip: int, role: str):
        """A piece of the weights on every lane behind the rows, as the legs run it. -> what is wrong."""
        out, threads = {}, []

        def one(key):
            seq = f"{flip}-w"
            if role == "src":
                self.DL.lane_over(self.wu, int(key[1:]))
            mine = self.torch.frombuffer(bytearray(pattern(WEIGHTS, "w", flip, key) if role == "src" else bytes(WEIGHTS)), dtype=self.torch.uint8)
            from flliper.srt.pdflip.weight_exchange import FLAT, XchgDesc

            desc = XchgDesc(tag="w", src_rank=0, dst_rank=0, param_name="w", kind=FLAT, nbytes=WEIGHTS, rows=1, run_bytes=WEIGHTS, spitch=0, dpitch=0,
                            **{f"{role}_ptr": mine.data_ptr()})
            mode = self.lanes.lane_mode(key, role, seq=seq, liveness=lambda: True, timeout_s=600)
            if mode != self.b1.MODE_BAR1:
                out[key] = f"mode {mode}"
                return
            why = self.b1.run_bar1_units([desc], self.ops, lanes=self.lanes, lane_key=key, role=role, seq=seq, phase="deposit" if role == "src" else "collect",
                                         order_key=(flip, 0) if role == "dst" else None, budget_s=600, log=self.lanes.log)
            if why or role == "dst" and mine.numpy().tobytes() != pattern(WEIGHTS, "w", flip, key):
                out[key] = why or "other bytes"
        for key in self.lanes.peers if role == "src" else self.lanes.recv:
            threads.append(threading.Thread(target=one, args=(key,), daemon=True))
            threads[-1].start()
        for t in threads:
            t.join()
        return out

    @contextlib.contextmanager
    def _disturbed(self, fail):
        """``late``: this rank looks at the places of what comes so many seconds longer; ``send``: of each of its parcels that frame does not go out."""
        places, send, sent = self.DL._Places.__call__, self.b1.SocketCredits.send, collections.Counter()

        def late(me):
            time.sleep(fail["s"])
            return places(me)

        def lost(me, kind, g=0, payload=None):
            who = threading.current_thread().name
            if who.startswith("pdflip-direct-give-"):
                sent[who] += 1
                if sent[who] == fail["frame"]:
                    raise OSError("this frame does not go out")
            return send(me, kind, g, payload)
        how = (fail or {}).get("how")
        if how == "late":
            self.DL._Places.__call__ = late
        elif how == "send":
            self.b1.SocketCredits.send = lost
        try:
            yield
        finally:
            self.DL._Places.__call__, self.b1.SocketCredits.send = places, send
        assert how != "send" or sent and min(sent.values()) >= fail["frame"], sent

    def change(self, x):
        with self._disturbed(x["fail"].get(f"{self.group}{self.r}")):
            return self._change(x)

    def _change(self, x):
        """Both legs of the change."""
        flip = int(x["flip"])
        os.environ["FLLIPER_PDFLIP_BAR1_INTEGRITY_SAMPLES"] = str(x["samples"])
        self.DL.BUDGET_S = float(x["budget_s"])
        sent = {**({} if x["sheet"] is None else {"sheet": x["sheet"]}), **({"went_on": x["went_on"], "no_room": []} if self.group == "D" else {})}
        req = NS(epoch=f"17.{flip}", direct=sent or None)
        fail = x["fail"].get(f"{self.group}{self.r}")
        self.saver.hole = self.store.v[-1].data_ptr() if fail and fail["how"] == "page" else None
        self.saver.full = bool(fail) and fail["how"] == "full"
        self.ops.n, self.ops.fail = 0, fail if fail and "window" in fail else None
        if fail and fail["how"] == "alone":
            self.lanes._connect_credits = lambda _lane: (_ for _ in ()).throw(ConnectionRefusedError("nobody listens"))
        t0, freed = time.monotonic(), []
        if self.group == "P":
            self.book.begin_leg(req.epoch)
            self.DL.give(self.wu, req, NS(publish=lambda tag, n: freed.append(n)))
            self.DL.given_first(self.wu)
            weights, lanes = self._weights(flip, "src"), time.monotonic() - t0
            self.DL.given_all(self.wu)
            return {"weights": weights, "lanes": lanes, "waited": time.monotonic() - t0, "freed": sum(freed), "parcels": sum(self.ops.mine[ptr][2] for ptr in self.packed)}
        self.lanes.register_turns((flip, 0))
        self.told = []
        self.DL.count(self.wu, req)
        where, name = {"its store": (self.DH.Store, "of"), "its turns": (self.lanes, "register_turns"), "its places": (self.DH.Sheet, "owned"),
                       "its word, once": (self.DL, "_flag_dir")}.get((fail or {}).get("at"), (self, "group"))
        real = vars(where).get(name)
        calls = []

        def broken(*a):
            calls.append(1)
            return 1 / 0 if "once" not in fail["at"] or len(calls) == 1 else real(*a)
        if fail and fail["how"] == "begin":
            setattr(where, name, broken)
        self.DL.take(self.wu, req)
        out = {"weights": self._weights(flip, "dst")}
        self.DL.weights_over(self.wu)
        self.saver.resume()
        assert self.DL.arrived(self.wu) == ""
        assert self.saver.tag_bytes() == sum(a.size for a in self.saver.alloc.values()), "the pool is not whole"
        self.DL.agreed(self.wu)
        if real is None:
            vars(where).pop(name, None)
        else:
            setattr(where, name, real)
        assert not fail or fail["how"] != "begin" or calls
        self.WR.over(self.wu)
        assert self.wu._pdflip_wake_restore_pools() is True
        self.awake, self.taker = True, getattr(self.sched.tree_cache, "_direct_taker", None)
        return out

    def load(self, x):
        """The conversations are asked for as the tree does (unified_radix_cache.load_back, HybridCacheController.take_over), with the check of every byte against
        the arena or without; what was taken is compared here with what the prompt's bytes are."""
        torch, out = self.torch, {}
        from flliper.srt.mem_cache.hybrid_cache import hybrid_cache_controller as hcc

        os.environ["FLLIPER_PDFLIP_SWITCH_FILE"] = os.path.join(self.folder, f"switches.{self.r}.json")          # its own: three ranks write at once, and a file read half written has no switch in it
        Path(os.environ["FLLIPER_PDFLIP_SWITCH_FILE"]).write_text(json.dumps({"FLLIPER_PDFLIP_DIRECT_CHECK": "1" if x["check"] else "0"}))
        for rid, n in x["prompts"]:
            node = NS(parent=NS(parent=None), key=range(n), get_last_hash_value=lambda rid=rid: f"/{rid}")
            extra = [NS(name="mamba", host_indices=torch.tensor([3]), device_indices=at) for at in (None, torch.tensor([1]))]
            offer = None if self.taker is None else self.taker.offer_node(rid, node, node.parent, n, extra)
            count = self.sched.tree_cache._direct_count                                          # as load_back has it, behind the rows
            if offer is None:
                count.asked(rid, self.sched.token_to_kv_pool_allocator.alloc(n), 1)
                out[rid] = None
                continue
            count.asked(rid, None, 1)
            ctl = hcc.HybridCacheController.__new__(hcc.HybridCacheController)

            def bytes_of(l, kind, rid=rid, n=n):
                return torch.frombuffer(bytearray(pattern(n * CELL, rid, self.layers[l], kind)), dtype=torch.uint8).view(n, 2, CELL // 2)
            slot = int(offer.slot)
            ram = ram_of(torch, bytes_of, (), {part: self.store.state_of(part, slot).clone() for part in "tc"} if self._states(rid, slot, write=False) == 0 else {part: torch.zeros(1, 1) for part in "tc"})
            pairs = lambda h, d: (h[self.owned(d)[0]], self.owned(d)[1])  # noqa: E731
            vars(ctl).update(load_queue=[], _dcp_kv_transfer_pairs=pairs, mem_pool_host=ram)
            rows = ctl.take_over(offer, torch.arange(n), 7, extra)
            mask, mine = self.owned(rows)
            wrong = 0
            for l in range(len(self.layers)):
                for kind, tab in (("k", self.store.k), ("v", self.store.v)):
                    wrong += not torch.equal(tab[l][mine], again(torch, bytes_of(l, kind), x["twice"].get(rid, ()))[mask])
            wrong += self._states(rid, int(extra[0].device_indices), write=False)
            out[rid] = {"wrong": wrong, "rows": int(rows.numel())}
            if x["check"]:
                out[rid]["older"] = self.DH.ranges(ram.entry_map["kv"].host_pool.marks)
        return {"got": out, "count": dict(self.taker.count) if self.taker is not None else None, "why": getattr(self.taker, "why", None), "told": self.told}

    def _states(self, rid: str, slot: int, write: bool) -> int:
        """This rank's part of a conversation's states in ``slot``: written, or compared (-> how many are not right)."""
        torch, bad = self.torch, 0
        for i, layer in enumerate(self.gdn):
            (t, tn), *conv = self.store.extents()[i]
            (t0, tw), *whole = [tuple(self.whole["t_ext"][layer]), *map(tuple, self.whole["c_ext"][layer])]
            whole_t, whole_c, mine_c, at = pattern(tw, rid, layer, "t"), pattern(sum(n for _o, n in whole), rid, layer, "c"), b"", 0
            for (o, n), (o0, n0) in zip(conv, whole):                                            # the convolution's three parts lie one behind the other
                mine_c, at = mine_c + whole_c[at + o - o0: at + o - o0 + n], at + n0
            for part, want in (("t", whole_t[t - t0: t - t0 + tn]), ("c", mine_c)):
                mine = self.store.state_of(part, slot)[i]
                want = torch.frombuffer(bytearray(want), dtype=torch.uint8)
                if write:
                    mine.copy_(want)
                if not torch.equal(mine, want):
                    bad += 1
                    if bad < 3:
                        print(f"{rid} layer {layer} {part}: {mine[:8].tolist()} of {mine.numel()}, wanted {want[:8].tolist()} of {want.numel()}", file=sys.stderr, flush=True)
        return bad


def main(cfg, kind=Rank) -> None:
    out = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)                                                                                # whatever prints goes to the log
    import logging

    logging.basicConfig(level=logging.INFO, stream=sys.stderr, format=f"{cfg['group']}{cfg['rank']} %(message)s")
    rank = None
    for line in sys.stdin:
        step, x = json.loads(line)
        try:
            if rank is None:
                rank = kind(cfg)
            answer = {"ok": getattr(rank, step)(x) if step != "start" else None}
        except BaseException:  # noqa: BLE001 -- the test shows it
            answer = {"error": traceback.format_exc()}
        out.write(json.dumps(answer) + "\n")
        out.flush()


if __name__ == "__main__":
    main(json.loads(sys.argv[1]))
    sys.exit(0)


# ---------------------------------------------------------------------------------------------------------------------------------------------------
# the front
# ---------------------------------------------------------------------------------------------------------------------------------------------------
import pytest  # noqa: E402

from flliper.srt.managers.pdflip_memory_saver import VramCredit  # noqa: E402
from flliper.srt.pdflip.direct_sheet import sheet_of  # noqa: E402


class Front:
    """Six processes and the changes between them."""

    SCRIPT, ENV = __file__, {}

    def __init__(self, folder: Path):
        self.folder, self.flip, self.ranks, self.read = folder, 0, {}, {}
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", GLOO_SOCKET_IFNAME="lo", OMP_NUM_THREADS="1", FLLIPER_PDFLIP_DIRECT_HANDOVER="1", FLLIPER_PDFLIP_SWITCH_FILE="", **self.ENV)
        for g in "DP":
            for r in range(3):
                log = open(folder / f"{g}{r}.log", "w")
                cfg = json.dumps({"group": g, "rank": r, "folder": str(folder)})
                self.ranks[f"{g}{r}"] = subprocess.Popen([sys.executable, self.SCRIPT, cfg], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1,
                                                         env=dict(env, FLLIPER_PDFLIP_GROUP=g))
        self.ask({k: ("start", None) for k in self.ranks})

    def ask(self, what, timeout_s: float = 1200):
        """{rank: (step, its argument)} at once -> {rank: answer}. The time is that of a machine on which six processes have to share one busy core."""
        for k, (step, x) in what.items():
            self.ranks[k].stdin.write(json.dumps([step, x]) + "\n")
        got, end = {}, time.monotonic() + timeout_s
        while len(got) < len(what):
            left = {self.ranks[k].stdout: k for k in what if k not in got}
            ready, _, _ = select.select(list(left), [], [], max(0.0, end - time.monotonic()))
            assert ready, f"no answer from {sorted(left.values())}:\n{self.tail()}"
            for f in ready:
                line = f.readline()
                assert line, f"{left[f]} is dead ({self.ranks[left[f]].wait()}):\n{self.tail()}"
                got[left[f]] = json.loads(line)
        assert not any("error" in a for a in got.values()), "\n".join(f"{k}: {a['error']}" for k, a in sorted(got.items()) if "error" in a) + self.tail()
        return {k: got[k]["ok"] for k in what}                                                   # in the order asked, not in that of the answers

    def tail(self) -> str:
        return "\n".join(f"--- {k}\n" + "\n".join(x[:300] for x in (self.folder / f"{k}.log").read_text().splitlines()[-12:]) for k in sorted(self.ranks))

    def log(self, words: str):
        """What the ranks have said with these words in it since :meth:`from_here`."""
        return [x for k in sorted(self.ranks) for x in (self.folder / f"{k}.log").read_text().splitlines()[self.read.get(k, 0):] if words in x]

    def from_here(self) -> None:
        self.read = {k: len((self.folder / f"{k}.log").read_text().splitlines()) for k in self.ranks}

    def change(self, *prompts, fail=None, check=False, samples=8, direct=True, budget_s=120.0, twice=None, silent=False):
        """P reads ``prompts`` [(name, tokens)], the change, D asks for them. -> (what P says of its leg, what D says of its, what D got). ``twice``: {name: the tokens P has computed although the RAM had them, as ranges}, and
        ``silent``: without knowing it."""
        self.flip += 1
        words = list(self.ask({f"D{r}": ("say", None) for r in range(3)}).values()) if direct else None
        answers = self.ask({f"P{r}": ("read", {"prompts": prompts, "takers": words, "seed": self.flip, "check": check, "twice": twice or {}, "silent": silent}) for r in range(3)})
        self.answers, sent = answers, [{k: v for k, v in (answers[f"P{r}"] or {}).items() if k != "needs"} or None for r in range(3)]          # (what P needs at the next change is not for this one)
        sheet, self.why = sheet_of(sent, words, ["w"])
        legs = self.ask({k: ("change", {"flip": self.flip, "sheet": sheet, "fail": fail or {}, "samples": samples, "budget_s": budget_s,
                                     "went_on": [rid for rid, _n in prompts]})
                         for k in self.ranks})
        got = self.ask({f"D{r}": ("load", {"prompts": prompts, "check": check, "twice": twice or {}}) for r in range(3)})
        for r in range(3):
            state = VramCredit(f"card{r}", credit_dir=str(self.folder / "book")).read()
            assert state["epoch"] == f"17.{self.flip}" and not state.get("posts") and not any(state.get(k) for k in ("staged_bytes", "live_bytes", "overdraw_bytes", "consumed_bytes")), state
        return {k: v for k, v in legs.items() if k[0] == "P"}, {k: v for k, v in legs.items() if k[0] == "D"}, got

    def close(self):
        for p in self.ranks.values():
            p.kill()
            p.wait()


_RUNNING = []


@pytest.fixture
def front(request, tmp_path_factory):
    """The six processes go on from one test to the next, as a server does from change to change, until a test fails: starting them takes longer than all the rest."""
    failed = request.session.testsfailed
    if not _RUNNING:
        _RUNNING.append(Front(tmp_path_factory.mktemp("changes")))
    _RUNNING[0].from_here()
    yield _RUNNING[0]
    if request.session.testsfailed != failed:
        _RUNNING.pop().close()


@pytest.fixture(scope="module", autouse=True)
def _nobody_stays():
    yield
    while _RUNNING:
        _RUNNING.pop().close()


def _all_direct(front, got, *prompts):
    for r, a in got.items():
        assert not a["why"], f"{r} {a}\n{front.tail()}"
        assert {rid: {**it, "older": 0} for rid, it in a["got"].items()} == {rid: {"wrong": 0, "rows": n, "older": 0} for rid, n in prompts}, f"{r} {a}\n{front.tail()}"
        assert a["count"] == {"direct": sum(n for _r, n in prompts), "arena": 0}, (r, a)
        assert a["told"] == [[kind, 0, 0, int(r[1])] for kind in ("weights", "kv", "states")], (r, a)         # the guard hears of every kind at every change


def _lanes_clean(p, d):
    assert not any(x["weights"] for x in (*p.values(), *d.values())), (p, d)
    assert all(x["freed"] > 0 and x["parcels"] == 0 for x in p.values()), p


@pytest.mark.parametrize("check", [False, True], ids=["as it runs", "with the check"])
def test_a_small_change_and_then_a_large_one(front, check):
    """13 tokens lie on the first page of every table, 2 900 do not."""
    for prompts in ([("a", SMALL)], [("b", LARGE)], [("c", SMALL), ("d", 700)], [("e", 1500), ("f", 900)]):
        p, d, got = front.change(*prompts, check=check)
        assert front.why == ""
        _all_direct(front, got, *prompts)
        _lanes_clean(p, d)
    said = front.log("PDFLIP-DIRECT CHECK")
    assert len(said) == (18 if check else 0) and all(x.endswith("are the RAM's") and "ERROR" not in x for x in said), said
    assert not front.log("PDFLIP-DIRECT ERROR")


def test_what_p_computed_a_second_time_is_known_to_the_check(front):
    """P goes on from a state in front of rows the RAM has already and computes them again: 49 of them here, and the first two of another conversation. D takes P's, says which they are and how far they are off, and keeps
    in mind that the RAM has others."""
    twice = {"g": [(1000, 1049)], "h": [(0, 2)]}
    _p, _d, got = front.change(("g", 1500), ("h", 700), check=True, twice=twice)
    _all_direct(front, got, ("g", 1500), ("h", 700))
    assert all({rid: [tuple(x) for x in it["older"]] for rid, it in a["got"].items()} == twice for a in got.values()), got
    said = front.log("PDFLIP-DIRECT CHECK")
    assert len(said) == 6 and all("are the RAM's; " in x and "ERROR" not in x and re.search(r"tables, up to \d+ rows of one, at most 0?\.?\d", x) for x in said if " g: " in x), said
    assert sum(int(re.search(r"; (\d+) of its rows, tokens 10\d\d to 10\d\d, were computed twice", x)[1]) for x in said if " g: " in x) == 49, said


def test_a_row_that_differs_and_was_computed_once_is_an_error(front):
    """The same without a word of P that it has computed them twice."""
    _p, _d, got = front.change(("g", 1500), check=True, twice={"g": [(1000, 1049)]}, silent=True)
    said = front.log("PDFLIP-DIRECT CHECK")
    assert len(said) == 3 and all("CHECK ERROR" in x and "of them computed once" in x for x in said), said
    _all_direct(front, got, ("g", 1500))                                                                      # and D goes on with what came


def _all_from_the_arena(front, got, *prompts):
    for r, a in got.items():
        assert a["got"] == {rid: None for rid, _n in prompts} and a["why"], f"{r} {a}\n{front.tail()}"
        assert a["count"] == {"direct": 0, "arena": sum(n for _r, n in prompts)}, (r, a)
    _over_ram(got, sum(n for _r, n in prompts))


def _over_ram(got, tokens: int):
    """The guard hears it once of each kind: every byte of K/V, each at the rank that owns it, the states, and none of the weights."""
    kv = 0
    for r, a in got.items():
        told = {kind: (ram, room) for kind, ram, room, _rank in a["told"]}
        assert told["weights"] == (0, 0) and all(ram > 0 and room >= ram for ram, room in (told["kv"], told["states"])) and len(a["told"]) == 3, (r, a)
        kv += told["kv"][0]
    assert kv == tokens * 32 * CELL


FAILS = {
    "the parcel on the card": ("D1", {"window": False, "at": 1, "how": "error"}),
    "a copy out of a window": ("D2", {"window": True, "at": 40, "how": "error"}),
    "a copy into a window": ("P0", {"window": True, "at": 5, "how": "error"}),
    "a copy out of a window that takes longer than the bound": ("D0", {"window": True, "at": 30, "how": 7}),
    "a copy into a window that takes longer than the bound": ("P0", {"window": True, "at": 5, "how": 7}),
    "a page that is not there": ("D1", {"how": "page"}),
    "a card without room for the places": ("D0", {"how": "full"}),
    "a rank that cannot even begin": ("D2", {"how": "begin", "at": "its store"}),
    "a rank that gets no turn on its lanes": ("D1", {"how": "begin", "at": "its turns"}),
    "a rank that cannot say how much goes to it": ("D0", {"how": "begin", "at": "its places"}),
}


@pytest.mark.parametrize("what", FAILS)
def test_what_fails_costs_this_change_its_direct_way_and_nothing_else(front, what):
    """On one rank alone, with the lanes full: the weights come over the same lanes, no rank keeps a row, each says so, and the next change is direct again."""
    who, fail = FAILS[what]
    p, d, got = front.change(("a", LARGE), ("b", SMALL), fail={who: fail}, budget_s=3.0 if "bound" in what else 120.0)
    _all_from_the_arena(front, got, ("a", LARGE), ("b", SMALL))
    _lanes_clean(p, d)
    assert front.log("PDFLIP-DIRECT ERROR"), front.tail()
    assert "bound" in what or all(x["waited"] < 60 for x in p.values()), "nobody waits until its patience ends"
    if fail["how"] in ("page", "full", "begin"):
        assert front.log({"page": "bytes of a table are mapped, not the", "full": "the driver says 2", "begin": "ZeroDivisionError"}[fail["how"]])
        copied = [int(re.search(r"way card (\d) -> card \1", x)[1]) for x in front.log("CUDA IPC")]
        assert sorted(copied) == [r for r in range(3) if r != int(who[1])], "found before that rank had written anything"
    for prompts in ([("c", LARGE)], [("d", SMALL)]):
        p, d, got = front.change(*prompts)
        _all_direct(front, got, *prompts)
        _lanes_clean(p, d)


@pytest.mark.parametrize("frame", [1, 2, 4], ids=["the plan", "the first batch", "a later one"])
def test_a_parcel_given_up_before_its_rank_comes_costs_the_weights_nothing(front, frame):
    """The ranks still look at their places when the first stage gives up, and by the time they come the lanes have a new connection, with the weights on it."""
    p, d, got = front.change(("a", LARGE), ("b", SMALL), fail={"P0": {"how": "send", "frame": frame}, "D1": {"how": "late", "s": 1.5}, "D2": {"how": "late", "s": 0.7}})
    _all_from_the_arena(front, got, ("a", LARGE), ("b", SMALL))
    _lanes_clean(p, d)
    assert {re.search(r"ERROR rank (\d): stage 0 ->", x)[1] for x in front.log("its depositor has given it up") if "ERROR rank" in x and ": stage 0 ->" in x[:60]} == {"1", "2"}, front.tail()
    for prompts in ([("c", LARGE)], [("d", SMALL)]):
        p, d, got = front.change(*prompts)
        _all_direct(front, got, *prompts)
        _lanes_clean(p, d)


def test_the_word_that_a_parcel_is_free_is_tried_again(front):
    """The stage on the card waits for it for minutes."""
    p, d, got = front.change(("a", LARGE), fail={"D1": {"how": "begin", "at": "its word, once"}})
    _all_direct(front, got, ("a", LARGE))
    _lanes_clean(p, d)
    assert all(x["waited"] < 60 for x in p.values()) and not front.log("PDFLIP-DIRECT ERROR")


def test_the_other_side_hears_of_a_failure_where_no_sample_of_the_bytes_is_compared(front):
    """What the depositor could not copy is an old window's content to the collector."""
    p, d, got = front.change(("a", LARGE), fail={"P1": {"window": True, "at": 2, "how": "error"}}, samples=0)
    _all_from_the_arena(front, got, ("a", LARGE))
    _lanes_clean(p, d)
    assert any("the depositor: RuntimeError: cudaMemcpyAsync" in x for x in front.log("PDFLIP-DIRECT ERROR rank"))


def test_with_the_direct_way_off_the_guard_hears_what_came_over_ram(front):
    front.ask({f"D{r}": ("say", None) for r in range(3)})
    p, d, got = front.change(("a", 700), ("b", SMALL), direct=False)
    assert front.why == "group P has nothing noted" and not any(x["weights"] for x in (*p.values(), *d.values()))
    assert all(a["got"] == {"a": None, "b": None} and a["why"] is None for a in got.values()), got
    _over_ram(got, 700 + SMALL)
    p, d, got = front.change(("c", 700))
    _all_direct(front, got, ("c", 700))
    _lanes_clean(p, d)


def test_a_parcel_that_is_slow_to_copy_is_waited_for(front):
    """The rank on the parcel's card reads the parcel itself: it goes when that one says so, and not a moment before."""
    p, d, got = front.change(("a", LARGE), fail={"D0": {"window": False, "at": 3, "how": 7}})
    _all_direct(front, got, ("a", LARGE))
    _lanes_clean(p, d)
    assert p["P0"]["waited"] > 6 > p["P0"]["lanes"], "the weights on the lanes do not wait for it, the end of the leg does"


def test_a_lane_without_a_new_connection_goes_on_with_flags(front):
    """(The last one: these lanes stay without.) A credit is missing, and nobody can connect anew: the weights of this change and all of the next ones come over the
    same windows."""
    p, d, got = front.change(("a", LARGE), fail={"D0": {"window": True, "at": 30, "how": 7}, "P1": {"how": "alone"}, "P2": {"how": "alone"}}, budget_s=3.0)
    _all_from_the_arena(front, got, ("a", LARGE))
    _lanes_clean(p, d)
    assert front.log("its credits go by flags"), front.tail()
    for prompts in ([("b", LARGE)], [("c", SMALL), ("d", 700)]):
        p, d, got = front.change(*prompts)
        _all_direct(front, got, *prompts)
        _lanes_clean(p, d)
    assert front.log("credits=file"), front.tail()


def test_the_drafting_workers_hold_the_targets_runner():
    """What the scheduler of a rank here has as ``draft_worker`` is what the server's has."""
    import ast

    import flliper.srt.speculative.dflash_worker_v2 as worker

    tree = ast.parse(Path(worker.__file__).read_text(encoding="utf-8"))
    made = {ast.unparse(t): ast.unparse(n.value) for n in ast.walk(tree) if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Attribute)}
    assert made["self.model_runner"] == "target_worker.model_runner" and "self.draft_model_runner" in made
