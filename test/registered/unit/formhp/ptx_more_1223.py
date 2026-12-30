# SPDX-License-Identifier: Apache-2.0
"""qwen-v100-1223: more instructions for flliper.test.ptx_emulator (a subclass; the shared file stays as it is): packed fp16 differences, warp shuffles by index, votes, transposed ldmatrix, 8-byte
asynchronous copies -- as the PTX ISA (9.5) defines them. An asynchronous copy is complete at once, so no judge of a missing cp.async.wait_group; ``late=True`` delivers it only at the wait that
completes its group, and fills its destination with a marker until then."""
from __future__ import annotations

import re

import numpy as np

from flliper.test import ptx_emulator as E


class More(E.Kernel):
    MINE = re.compile(r"^(shfl\.sync\.idx|vote\.sync|sub\.f16x2|ldmatrix\S*\.trans\.|cp\.async\.(ca|cg)\.shared|cp\.async\.(commit|wait)_group|ld\.shared|st\.shared|ldmatrix)")

    def __init__(self, ptx, entry, late=False):
        ptx = re.sub(r"\{\s*\.reg \.f16 low\s*,\s*high\s*;", "{", re.sub(r"\{\s*\.reg \.f16 low\s*;", "{", ptx))
        ptx = re.sub(r"\blow\b", "%h99990", re.sub(r"\bhigh\b", "%h99991", ptx))
        super().__init__(self._flat(ptx), entry)
        self.late, self.ops, code = late, [], []
        for guard, op, o in self.code:
            if self.MINE.match(op):
                self.ops.append(op)
                op = f"mbarrier.more.{len(self.ops) - 1}"
            code.append((guard, op, o))
        self.code = code

    @staticmethod
    def _flat(ptx):
        """An asm statement in braces of its own on one line: the braces go."""
        return re.sub(r"(?m)^\s*\{\s*((?:[a-z][^{};]*(?:\{[^{}]*\}[^{};]*)*;\s*)+)\}?\s*$", lambda m: m.group(1), ptx)

    def _block(self, bx, by, nt):
        self.smem = np.full(max(16, -(-self.shared_bytes // 1024) * 1024 + self._dynamic), 0xCD, np.uint8)
        self.pending = [[] for _ in range(nt)]              # late: a thread's groups of copies not delivered yet
        self.group = [[] for _ in range(nt)]
        super()._block(bx, by, nt)

    def _mbarrier(self, f, o, val, address, put, m, nt, bars, sleep, pc, p):
        if f[1] != "more":
            return super()._mbarrier(f, o, val, address, put, m, nt, bars, sleep, pc, p)
        op = self.ops[int(f[2])]
        f, ln, th = op.split("."), np.arange(nt), np.nonzero(m)[0]
        if op.startswith("shfl"):
            src = (ln // 32) * 32 + (val(o[2], "u32") & np.uint32(31)).astype(np.int64)
            if not m[src[m]].all():
                raise RuntimeError(f"{self.name}: {op} from a thread that does not take part")
            put(o[0].split("|")[0], val(o[1], "u32")[src], m)
        elif op.startswith("vote"):
            neg = o[1].startswith("!")
            v = val(o[1].lstrip("!"), "pred")
            v = (~v if neg else v) & m
            w = v.reshape(-1, 32)
            if f[2] == "ballot":
                put(o[0], np.repeat((w * (np.uint64(1) << np.arange(32, dtype=np.uint64))).sum(1), 32).astype(np.uint32), m)
            else:
                put(o[0], np.repeat({"all": (w | ~m.reshape(-1, 32)).all(1), "any": w.any(1)}[f[2]], 32), m)
        elif op == "sub.f16x2":
            a, b, r = val(o[1], "u32"), val(o[2], "u32"), np.zeros(nt, np.uint32)
            for h in (0, 16):
                x, y = (((t >> np.uint32(h)) & np.uint32(0xFFFF)).astype(np.uint16).view(np.float16).astype(np.float64) for t in (a, b))
                with np.errstate(all="ignore"):
                    r |= (x - y).astype(np.float16).view(np.uint16).astype(np.uint32) << np.uint32(h)
            put(o[0], r, m)
        elif op.startswith("ldmatrix"):
            regs, warps = [x.strip() for x in o[0].strip("{} ").split(",")], m.reshape(-1, 32)
            if not (warps.all(1) | ~warps.any(1)).all() or ".b16" not in op:
                raise RuntimeError(f"{self.name}: {op} on a partial warp / an unknown form")
            ad = address(o[1]).astype(np.int64)
            if (ad[m] % 16).any():
                raise ValueError(f"{self.name}: misaligned {op}")
            for i, r in enumerate(regs):                    # matrix i: row q from the address of lane 8 i + q; lane l gets row l / 4, columns 2 (l % 4) + 0 / 1, transposed: of the transposed one
                base, g, c = (ln // 32) * 32 + 8 * i, (ln % 32) // 4, 2 * (ln % 4)
                v = np.zeros(nt, np.uint32)
                for h in (0, 1):
                    at = ad[base + c + h] + 2 * g if ".trans." in op else ad[base + g] + 2 * (c + h)
                    v[m] |= np.ascontiguousarray(self.smem[at[m][:, None] + np.arange(2)]).view(np.uint16)[:, 0].astype(np.uint32) << np.uint32(16 * h)
                put(r, v, m)
        elif op.startswith("cp.async.wait"):
            keep = int(o[0])
            for t in th:
                while len(self.pending[t]) > keep:
                    for d, data in self.pending[t].pop(0):
                        self.smem[d:d + len(data)] = data
        elif op.startswith("cp.async.commit"):
            for t in th:
                self.pending[t].append(self.group[t])
                self.group[t] = []
        elif op.startswith("cp.async"):                     # [d], [s], bytes, how many of them (the rest zeros)
            size = int(o[2])
            if (f[2], size) not in (("cg", 16), ("ca", 4), ("ca", 8)):
                raise ValueError(f"{self.name}: {op} of {size} bytes")
            d, s, n = address(o[0]).astype(np.int64), address(o[1]), val(o[3], "u32") if len(o) > 3 else np.full(nt, size, np.uint32)
            if (d[m] % size).any() or not np.isin(n[m], (0, size)).all() or d[m].max() + size > len(self.smem):
                raise ValueError(f"{self.name}: {op} {o}")
            for t in th:
                data = np.zeros(size, np.uint8)
                if n[t]:
                    buf, off = self._mem(s[t:t + 1], size)
                    if int(off[0]) % size:
                        raise ValueError(f"{self.name}: misaligned {op}")
                    data[:] = buf[int(off[0]):int(off[0]) + size]
                if self.late:
                    self.smem[d[t]:d[t] + size] = 0x7F      # whoever reads it now reads this
                    self.group[t].append((int(d[t]), data))
                else:
                    self.smem[d[t]:d[t] + size] = data
        else:                                               # ld.shared / st.shared
            ty = E._TYPES[f[-1]]
            sz, vec = np.dtype(ty).itemsize, next((int(x[1:]) for x in f if re.match(r"^v\d$", x)), 1)
            regs = [x.strip() for x in (o[0] if f[0] == "ld" else o[1]).strip("{} ").split(",")]
            a = address(o[1] if f[0] == "ld" else o[0]).astype(np.int64)
            if (a[m] % (sz * vec)).any() or a[m].max() + sz * vec > len(self.smem):
                raise ValueError(f"{self.name}: {op} misaligned or past the shared memory")
            for i, r in enumerate(regs):
                idx = a[m][:, None] + i * sz + np.arange(sz)
                if f[0] == "ld":
                    v = np.zeros(nt, ty)
                    v[m] = np.ascontiguousarray(self.smem[idx]).view(ty)[:, 0]
                    put(r, v, m)
                else:
                    self.smem[idx] = np.ascontiguousarray(val(r, f[-1])[m]).view(np.uint8).reshape(-1, sz)
