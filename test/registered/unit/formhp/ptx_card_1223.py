# SPDX-License-Identifier: Apache-2.0
"""qwen-v100-1223: a card without a card for kernels whose BLOCKS WORK TOGETHER. flliper.test.ptx_emulator runs one block after the other and says itself that it is "no judge of a missing
barrier"; here the blocks of a launch take turns at every access to global memory (by a seed), and an access that nothing orders is an error, whether or not it went wrong this time.

The rules are the PTX memory consistency model's (PTX ISA 9.5, 8.8 / 8.9), held a little tighter:
  * what a thread stored is known to itself at once, to the other threads of its block behind the next bar.sync, to another block only through a counter: a release (atom.acq_rel, or a fence and
    then a strong write) hands over what the block knew at its LAST bar.sync, an acquire (ld.acquire, atom.acq_rel, or a strong read and then a fence) takes it over for the thread, and for the
    block behind the next bar.sync;
  * reading or overwriting a value one does not know of, and overwriting one that a stranger has read, is a race -- in global memory and, between the threads of a block, in shared memory;
  * ld.global.nc and the L2 prefetch may touch only what the launch does not write; nobody writes an input; every block that waits must be waited out: all blocks polling = deadlock.
"""
from __future__ import annotations

import random
import re
import threading

import numpy as np

from flliper.test import ptx_emulator as E


class Race(AssertionError):
    pass


class _Track:
    """Who wrote / read each half word last: block, epoch (count of its bar.syncs), thread."""

    def __init__(self, nbytes):
        n = (nbytes + 1) // 2
        self.wb, self.we, self.wt = np.full(n, -1, np.int32), np.zeros(n, np.int32), np.zeros(n, np.int32)
        self.rb, self.re, self.rt = np.full(n, -1, np.int32), np.zeros(n, np.int32), np.zeros(n, np.int32)
        self.many = np.zeros(n, np.bool_)                   # read by several (blocks; in shared memory: threads of one epoch)


class _Blk:
    def __init__(self, i, blocks, nt, shared):
        self.i, self.nt, self.epoch, self.arrived = i, nt, 0, 0
        self.know = np.zeros(blocks, np.int64)              # [b]: epochs of block b that are known to the whole block
        self.own = np.zeros((nt, blocks), np.int64)         # what a thread has acquired since the last bar.sync
        self.relaxed = np.zeros((nt, blocks), np.int64)     # what a fence would turn into knowledge
        self.fenced = np.full(nt, -1, np.int64)             # epochs of this block a fence of the thread has covered
        self.smem, self.track = np.full(max(16, shared), 0xCD, np.uint8), _Track(max(16, shared))
        self.polls, self.waits_for = None, None


class Card(E.Kernel):
    GLOBAL = re.compile(r"^(ld|st|atom)\.")

    def __init__(self, ptx, entry):
        ptx = re.sub(r"\$_(\d+)", r"_part\1", ptx)                             # nvcc's names for the pieces of a small shared array
        # a 64-bit value taken apart: { .reg .b32 tmp; mov.b64 {tmp, hi}, d; } and { .reg .b32 tmp; mov.b64 {lo, tmp}, d; }; put together: mov.b64 d, {lo, hi};
        ptx = re.sub(r"\{\s*\.reg \.b32 tmp;\s*mov\.b64\s*\{\s*tmp\s*,\s*(%\w+)\s*\}\s*,\s*(%\w+);\s*\}", r"card.hi \1, \2;", ptx)
        ptx = re.sub(r"\{\s*\.reg \.b32 tmp;\s*mov\.b64\s*\{\s*(%\w+)\s*,\s*tmp\s*\}\s*,\s*(%\w+);\s*\}", r"card.lo \1, \2;", ptx)
        ptx = re.sub(r"mov\.b64\s*\{\s*(%\w+)\s*,\s*(%\w+)\s*\}\s*,\s*(%\w+)\s*;", r"card.lo \1, \3;\n card.hi \2, \3;", ptx)
        ptx = re.sub(r"mov\.b64\s+(%\w+)\s*,\s*\{\s*(%\w+)\s*,\s*(%\w+)\s*\}\s*;", r"card.join \1, \2, \3;", ptx)
        super().__init__(ptx, entry)
        self.ops = []
        code = []
        for guard, op, o in self.code:
            f = op.split(".")
            mine = (f[0] in ("ld", "st") and "param" not in f) or f[0] in ("atom", "membar", "fence", "bar", "card") or op.startswith("cp.async.bulk.prefetch")
            if mine:
                self.ops.append(op)
                code.append((guard, f"mbarrier.card.{len(self.ops) - 1}", o))
            else:
                code.append((guard, op, o))
        self._plain = code

    # ---- a launch ---------------------------------------------------------------------------------------------------------------------------------------------
    def launch(self, blocks, threads, args, buffers, inputs=(), seed=0):
        """``buffers``: {name: uint8 array}; ``inputs``: names nobody may write. Blocks take turns by ``seed`` (None: one after the other, a switch only where a block waits)."""
        base, at = {}, 1 << 32
        for nm, b in buffers.items():
            base[nm] = at
            at += (len(b) + (1 << 20)) // 256 * 256 + 256
        self._bufs = [(base[nm], base[nm] + len(b), b, nm) for nm, b in buffers.items()]
        self._args = [base[a] if isinstance(a, str) else a for a in args]
        self._buffers, self._dynamic, self.executed = buffers, 0, 0
        self.inputs, self.tracks = set(inputs), {nm: _Track(len(b)) for nm, b in buffers.items() if nm not in set(inputs)}
        self.counters = {}                                  # {(buffer, offset): [what is handed over [blocks], {block: (epoch, released?) of its last strong access}, the last thread,
                                                            #                      {block: {block: epoch}: the released accesses it has read with an acquire}]}
        self.code = [(g, op, [str(blocks) if t == "%nctaid.x" else t for t in o]) for g, op, o in self._plain]
        self.rng = random.Random(seed) if seed is not None else None
        self.blk = [_Blk(i, blocks, threads, self.shared_bytes) for i in range(blocks)]
        self.live, self.turn, self.failed = set(range(blocks)), threading.local(), None
        self.gates = [threading.Semaphore(0) for _ in range(blocks)]
        self.over = threading.Semaphore(0)
        ths = [threading.Thread(target=self._run_block, args=(i, threads), daemon=True) for i in range(blocks)]
        for t in ths:
            t.start()
        self.gates[self._next(None)].release()
        self.over.acquire()
        for g in self.gates:
            g.release()
        for t in ths:
            t.join(60)
        if self.failed is not None:
            raise self.failed

    def _run_block(self, i, nt):
        self.gates[i].acquire()
        try:
            if self.failed is None:
                self.turn.b = self.blk[i]
                self._block(i, 0, nt)
        except BaseException as e:  # noqa: BLE001
            self.failed = self.failed or e
        self.live.discard(i)
        if self.failed is not None or not self.live:
            self.over.release()
        else:
            try:
                n = self._next(None)
            except BaseException as e:  # noqa: BLE001
                self.failed = e
                self.over.release()
                return
            self.gates[n].release()

    def _next(self, me):
        ready = [i for i in sorted(self.live) if self.blk[i].waits_for is None]
        if not ready:
            raise RuntimeError(f"{self.name}: deadlock: every block waits: { {i: self.blk[i].waits_for for i in sorted(self.live)} }")
        if me in ready and self.rng is None:
            return me
        return self.rng.choice(ready) if self.rng is not None else ready[0]

    def _switch(self):
        b = self.turn.b
        n = self._next(b.i)
        if n != b.i:
            self.gates[n].release()
            self.gates[b.i].acquire()
            if self.failed is not None:
                raise RuntimeError("another block failed")

    # ---- what the threads know ----------------------------------------------------------------------------------------------------------------------------------
    def _judge(self, tr, w, th, write, shared, what):
        """``w`` [n, k]: the half words the ``n`` threads ``th`` touch at the same time."""
        b = self.turn.b
        t = th[:, None]
        mine_w, mine_r = tr.wb[w] == b.i, tr.rb[w] == b.i
        known = lambda blk, ep: ep < np.maximum(b.know[np.maximum(blk, 0)], b.own[t, np.maximum(blk, 0)])  # noqa: E731
        ok = (tr.wb[w] < 0) | np.where(mine_w, (tr.wt[w] == t) | (tr.we[w] < b.epoch), known(tr.wb[w], tr.we[w]))
        if not ok.all():
            i, k = np.argwhere(~ok)[0]
            raise Race(f"{self.name}: {what}: thread {th[i]} of block {b.i} (epoch {b.epoch}) {'overwrites' if write else 'reads'} half word {w[i, k]} of thread {tr.wt[w[i, k]]} of block "
                       f"{tr.wb[w[i, k]]} (epoch {tr.we[w[i, k]]}) it knows nothing of")
        if write:
            ok = (tr.rb[w] < 0) | np.where(mine_r, ((tr.rt[w] == t) & ~tr.many[w]) | (tr.re[w] < b.epoch), ~tr.many[w] & known(tr.rb[w], tr.re[w]))
            if not ok.all():
                i, k = np.argwhere(~ok)[0]
                raise Race(f"{self.name}: {what}: thread {th[i]} of block {b.i} (epoch {b.epoch}) overwrites half word {w[i, k]} that thread {tr.rt[w[i, k]]} of block {tr.rb[w[i, k]]} has read")
            u, c = np.unique(w, return_counts=True)
            if (c > 1).any():
                raise Race(f"{self.name}: {what}: {int((c > 1).sum())} half words written by several threads at once, the first {int(u[c > 1][0])}")
            tr.wb[w], tr.we[w], tr.wt[w] = b.i, b.epoch, np.broadcast_to(t, w.shape)
            tr.rb[w], tr.many[w] = -1, False
        else:
            u, first, c = np.unique(w, return_index=True, return_counts=True)
            other = (tr.rb[u] >= 0) & ((tr.rb[u] != b.i) | ((tr.re[u] == b.epoch) & (tr.rt[u] != np.broadcast_to(t, w.shape).reshape(-1)[first])))
            stale = (tr.rb[u] == b.i) & (tr.re[u] < b.epoch) & ~(tr.many[u] & ~shared)
            tr.many[u] = np.where(stale, False, tr.many[u]) | other | (c > 1)
            tr.rb[u], tr.re[u], tr.rt[u] = b.i, b.epoch, np.broadcast_to(t, w.shape).reshape(-1)[first]

    def _where(self, addr, n, what):
        for lo, hi, buf, nm in self._bufs:
            if lo <= int(addr[0]) < hi:
                off = (addr - np.uint64(lo)).astype(np.int64)
                if (addr < lo).any() or (addr + np.uint64(n) > hi).any():
                    raise IndexError(f"{self.name}: {what}: outside {nm}: offsets {int(off.min())} .. {int(off.max())} + {n} of {hi - lo}")
                return buf, off, nm
        raise IndexError(f"{self.name}: {what}: address {int(addr[0]):#x} in no buffer")

    def _by_buffer(self, addr, th):
        """The threads grouped by the buffer they touch."""
        nm = np.full(len(addr), -1)
        for i, (lo, hi, _b, _n) in enumerate(self._bufs):
            nm[(addr >= lo) & (addr < hi)] = i
        return [np.nonzero(nm == i)[0] for i in np.unique(nm)]

    # ---- the instructions -----------------------------------------------------------------------------------------------------------------------------------------
    def _mbarrier(self, f, o, val, address, put, m, nt, bars, sleep, pc, p):
        if f[1] != "card":
            return super()._mbarrier(f, o, val, address, put, m, nt, bars, sleep, pc, p)
        op, b = self.ops[int(f[2])], self.turn.b
        f, th = op.split("."), np.nonzero(m)[0]
        if f[0] == "card":
            if f[1] == "join":
                put(o[0], val(o[1], "u32").astype(np.uint64) | (val(o[2], "u32").astype(np.uint64) << np.uint64(32)), m)
            else:
                put(o[0], ((val(o[1], "u64") >> np.uint64(32 if f[1] == "hi" else 0)) & np.uint64(0xFFFFFFFF)).astype(np.uint32), m)
            return
        if f[0] == "bar":
            bars.setdefault(-1, [0, 0, 0, 0])
            for t in th:
                sleep[int(t)] = (-1, bars[-1][3] & 1)
            b.arrived += len(th)
            if b.arrived == nt:                              # everybody is here: the next epoch
                bars[-1][3] += 1
                b.arrived, b.epoch = 0, b.epoch + 1
                b.know = np.maximum(b.know, b.own.max(0))
                b.own[:], b.relaxed[:], b.fenced[:] = 0, 0, -1
                self._switch()
            return
        if f[0] in ("membar", "fence"):
            if f[0] == "membar" and f[1] not in ("gl", "sys"):
                raise NotImplementedError(op)
            b.own[th] = np.maximum(b.own[th], b.relaxed[th])
            b.fenced[th] = b.epoch
            return
        if f[0] == "cp":                                     # the L2 prefetch: a hint; only at what nobody writes
            a, n = address(o[0])[th], val(o[1], "u32")[th]
            for i in range(len(th)):
                _buf, off, nm = self._where(a[i:i + 1], int(n[i]), op)
                if nm not in self.inputs or int(n[i]) % 16 or int(off[0]) % 16 or not int(n[i]):
                    raise ValueError(f"{self.name}: {op} at {nm} + {int(off[0])}, {int(n[i])} bytes")
            return
        ty = E._TYPES[f[-1]]
        sz = np.dtype(ty).itemsize
        vec = next((int(x[1:]) for x in f if re.match(r"^v\d$", x)), 1)
        if f[0] == "atom" or "acquire" in f or "relaxed" in f:
            return self._strong(op, f, o, val, address, put, th, nt, ty, sz)
        regs = [x.strip() for x in (o[0] if f[0] == "ld" else o[1]).strip("{} ").split(",")]
        a = address(o[1] if f[0] == "ld" else o[0])[th]
        if (a % np.uint64(sz * vec)).any():
            raise ValueError(f"{self.name}: misaligned {op}")
        shared = "shared" in f
        groups = [np.arange(len(th))] if shared else self._by_buffer(a, th)
        got = np.zeros((len(th), sz * vec), np.uint8)
        data = None if f[0] == "ld" else np.concatenate([np.ascontiguousarray(val(r, f[-1])[th]).view(np.uint8).reshape(len(th), sz) for r in regs], 1)
        for g in groups:
            if shared:
                buf, off, tr = b.smem, a[g].astype(np.int64), b.track
                if off.max() + sz * vec > self.shared_bytes:
                    raise IndexError(f"{self.name}: {op}: past the shared memory")
            else:
                buf, off, nm = self._where(a[g], sz * vec, op)
                tr = self.tracks.get(nm)
                if tr is None and f[0] == "st":
                    raise Race(f"{self.name}: {op} writes the input {nm}")
                if tr is not None and "nc" in f:
                    raise Race(f"{self.name}: {op} reads {nm}, which the launch writes")
            if tr is not None:
                w = np.unique((off[:, None] + np.arange(sz * vec)) >> 1, axis=1) if sz * vec == 1 else (off[:, None] >> 1) + np.arange(sz * vec // 2)
                self._judge(tr, w, th[g], f[0] == "st", shared, op)
                if not shared:
                    self._counter_store(nm, off, th[g], f[0] == "st", op)
            idx = off[:, None] + np.arange(sz * vec)
            if f[0] == "ld":
                got[g] = buf[idx]
            else:
                buf[idx] = data[g]
        if f[0] == "ld":
            for i, r in enumerate(regs):
                v = np.zeros(nt, ty)
                v[th] = np.ascontiguousarray(got[:, i * sz:(i + 1) * sz]).view(ty)[:, 0]
                put(r, v, m)
        if not shared:
            self._switch()

    def _counter_store(self, nm, off, th, store, op):
        """A plain access to a word others count at: everybody's last strong access must be known."""
        b = self.turn.b
        for i, at in enumerate(off):
            c = self.counters.get((nm, int(at)))
            if c is None:
                continue
            for blk, (ep, _rel) in c[1].items():
                if blk != b.i and ep >= max(b.know[blk], b.own[th[i], blk]) and ep > c[3].get(b.i, {}).get(blk, -1) or blk == b.i and ep >= b.epoch and th[i] != c[2]:
                    raise Race(f"{self.name}: {op}: thread {th[i]} of block {b.i} {'resets' if store else 'reads'} {nm} + {int(at)}, where block {blk} has just counted")

    def _strong(self, op, f, o, val, address, put, th, nt, ty, sz):
        b = self.turn.b
        a = address(o[1])[th]
        old = np.zeros(nt, ty)
        arg = val(o[2], f[-1])[th] if f[0] == "atom" else None
        acq, rel = "acquire" in f or "acq_rel" in f, "release" in f or "acq_rel" in f
        poll = None
        for i, t in enumerate(th):
            buf, off, nm = self._where(a[i:i + 1], sz, op)
            if nm in self.inputs:
                raise Race(f"{self.name}: {op} on the input {nm}")
            at = int(off[0])
            cell = buf[at:at + sz].view(ty)
            c = self.counters.setdefault((nm, at), [np.zeros(len(self.blk), np.int64), {}, -1, {}])
            old[t] = cell[0]
            if acq:                                          # an acquire that reads a release knows what came before it, and the releasing access itself (8.9.5: X synchronizes with Y)
                b.own[t] = np.maximum(b.own[t], c[0])
                c[3][b.i] = {k: e for k, (e, r) in c[1].items() if r}
            b.relaxed[t] = np.maximum(b.relaxed[t], c[0])
            if f[0] == "atom":
                k = next(x for x in f if x in ("add", "exch", "or", "max", "min"))
                v = arg[i]
                cell[0] = {"add": lambda: cell[0] + v, "exch": lambda: v, "or": lambda: cell[0] | v, "max": lambda: max(cell[0], v), "min": lambda: min(cell[0], v)}[k]()
                if rel or b.fenced[t] >= 0:                  # hands over what the block knew at its last bar.sync (a fence before that bar.sync covers nothing of the others)
                    gives = np.maximum(b.know, b.own[t])
                    gives[b.i] = b.epoch
                    c[0] = np.maximum(c[0], gives)
                for x in self.blk:                           # whoever looked at this word may look again
                    if x.waits_for == (nm, at):
                        x.waits_for = None
            elif not acq:
                poll = (nm, at, int(old[t]))
            c[1][b.i], c[2] = (b.epoch, rel or (f[0] == "atom" and b.fenced[t] >= 0)), int(t)
        m = np.zeros(nt, np.bool_)
        m[th] = True
        put(o[0], old, m)
        if poll is not None and poll == b.polls:             # the same value again: asleep until somebody counts here
            b.waits_for = poll[:2]
        b.polls = poll if poll is not None else None
        self._switch()
