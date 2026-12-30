"""nemochonk-1222 (v100 W8A16): a small functional PTX interpreter in numpy -- it executes the PTX nvcc made of a C++ kernel, block by block,
the threads of a block in lock-step by the smallest program counter: the kernel's REAL address, permutation, decode and fold arithmetic checked
without a card (the counterpart of ``triton_compile_check`` for the JIT kernels). Covered: the integer / fp32 / packed bf16 instructions of
csrc/gemm/ml5_w8a16_mmv.cuh, ml5_w8a16_f16gemm.cuh and hc/hc_prompt_basalt.cuh, global and shared memory (bounds and alignment checked), bar.sync, ldmatrix, bulk copies
through 2-D tensor maps (128-byte swizzle, rows past the end read as zeros) with their mbarriers -- a copy completes at once, a thread waiting on a
barrier sleeps until its phase is complete --, and mma m16n8k16 with bf16 / fp16 operands and fp32 or fp16 accumulation (exact products, one
nearest rounding a step) and the block-scaled m16n8k32 with E4M3 operands. Another instruction raises NotImplementedError. Not a performance model, and no judge of a missing barrier.

Fremdprojekte: GPGPU-Sim / Accel-Sim execute PTX functionally but know neither m16n8k16 on bf16 nor packed bf16 arithmetic; ZLUDA translates PTX
for AMD cards (a card again). Hence these few lines."""
import re

import numpy as np

_TYPES = {"u8": np.uint8, "s8": np.int8, "b8": np.uint8, "u16": np.uint16, "s16": np.int16, "b16": np.uint16, "f16": np.float16, "u32": np.uint32,
          "s32": np.int32, "b32": np.uint32, "f32": np.float32, "u64": np.uint64, "s64": np.int64, "b64": np.uint64, "f64": np.float64, "pred": np.bool_}


#: a card's ``.approx`` forms are not the exact value rounded. None = exact, as before; a numpy Generator = every such result is moved by a random number of units in the last place, up to
#: APPROX_UNITS (a generous guess at a card, not a table of one). A check that passes with exact values and fails for this alone is a wrong check (qwen-1223, two card probes of 23.12.)
APPROX = None
APPROX_UNITS = {"ex2": 2, "rsqrt": 2, "rcp": 1}


class TensorMap:
    """What cuTensorMapEncodeTiled was given for a 2-D map of bytes: ``buf`` (a name of ``buffers``), its row length and rows, the box."""

    def __init__(self, buf, k_bytes, rows, box_k, box_rows):
        self.buf, self.k_bytes, self.rows, self.box_k, self.box_rows = buf, int(k_bytes), int(rows), int(box_k), int(box_rows)


def bf16_to_f32(u16):
    return (u16.astype(np.uint32) << 16).view(np.float32)


def e4m3_to_f16(c):
    """E4M3 codes (uint32, 0 .. 255) -> fp16, exact (0x7f / 0xff: NaN)."""
    e, k = (c >> np.uint32(3)) & np.uint32(15), (c & np.uint32(7)).astype(np.float64)
    v = np.where(e == 0, k * 2.0 ** -9, (1.0 + k / 8.0) * 2.0 ** (e.astype(np.float64) - 7))
    v = np.where((c & np.uint32(0x7F)) == 0x7F, np.nan, v)
    return np.where(c & np.uint32(0x80), -v, v).astype(np.float16)


def f32_to_e4m3_satfinite(f):
    """fp32 -> E4M3 codes (uint32), nearest even, beyond 448 the largest finite code, NaN: 0x7f (cvt.rn.satfinite)."""
    v = np.abs(f.astype(np.float64))
    with np.errstate(all="ignore"):
        e = np.clip(np.floor(np.log2(np.where(v > 0, v, 1.0))), -6, 8)
        q = np.rint(np.where(np.isfinite(v), v, 0.0) / 2.0 ** (e - 3))   # the magnitude in units of the last place (np.rint: half to even)
    c = np.where(q < 8, q, (e + 7) * 8 + q - 8)                             # q < 8 only in the subnormal binade; q = 16 carries into the next exponent
    c = np.where(np.isnan(v), 0x7F, np.where(v > 448.0, 0x7E, np.minimum(c, 0x7E)))
    return c.astype(np.uint32) | (np.signbit(f).astype(np.uint32) << np.uint32(7))


def f32_to_bf16_rn(f):
    """fp32 -> bf16 bits, nearest even (subnormals kept)."""
    u = f.astype(np.float32).view(np.uint32).astype(np.uint64)
    r = (u + 0x7FFF + ((u >> np.uint64(16)) & np.uint64(1))) >> np.uint64(16)
    return np.where(np.isnan(f), 0x7FC0, r).astype(np.uint16)


class Kernel:
    def __init__(self, ptx: str, entry: str):
        """``entry``: a substring of the mangled name of exactly one .entry."""
        text = re.sub(r"//[^\n]*", "", ptx)
        text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
        text = re.sub(r"\{\s*\.reg \.b16 tmp;\s*(mov\.b32\s+[^;]*;)\s*\}", lambda m: re.sub(r"\btmp\b", "%rs999999", m.group(1)), text)      # nvcc's half words
        text = re.sub(r"(?m)^\s*[{}]\s*$", lambda m: m.group(0) if self._outer(text, m.start()) else "", text)   # an asm block's own braces
        text = re.sub(r"\bdone\b", "%pdone", text)                                                                # and its local predicate
        ents = [m for m in re.finditer(r"\.entry\s+(\S+?)\s*\(", text) if entry in m.group(1)]
        if len(ents) != 1:
            raise ValueError(f"{len(ents)} entries match {entry!r}")
        self.name = ents[0].group(1)
        p0 = ents[0].end()
        p1 = text.index(")", p0)
        self.params, off = {}, 0
        for decl in text[p0:p1].split(","):
            m = re.search(r"\.param\s+(?:\.align\s+\d+\s+)?\.(\w+)\s+(?:\.ptr\s+(?:\.align\s+\d+\s+)?)?(\w+)(\[\d+\])?\s*$", decl.strip())
            if m:
                self.params[m.group(2)] = ("bytes" if m.group(3) else m.group(1), len(self.params))
        b0 = text.index("{", p1)
        depth, i = 0, b0
        while True:
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        body = text[b0 + 1:i]
        self.shared, self.shared_bytes, self.code, self.labels, self.regs = {}, 0, [], {}, {}
        self.extern = set(re.findall(r"\.extern\s+\.shared\s+\.align\s+\d+\s+\.b8\s+(\w+)\[\]", text))
        for stmt in re.split(r"(?<=;)|(?<=:)\s*\n", body):
            st = stmt.strip()
            if not st:
                continue
            while True:
                m = re.match(r"^(\$?[\w$]+):\s*", st)
                if not m:
                    break
                self.labels[m.group(1)] = len(self.code)
                st = st[m.end():]
            st = st.rstrip(";").strip()
            if not st:
                continue
            m = re.match(r"^\.reg\s+\.(\w+)\s+%(\w+)<(\d+)>", st)
            if m:
                self.regs[m.group(2)] = m.group(1)
                continue
            m = re.match(r"^\.shared\s+(?:\.align\s+(\d+)\s+)?\.(\w+)\s+(\w+)(?:\[(\d+)\])?$", st)
            if m:
                size = np.dtype(_TYPES[m.group(2)]).itemsize
                al, nm, nb = int(m.group(1) or size), m.group(3), size * int(m.group(4) or 1)
                self.shared_bytes = -(-self.shared_bytes // al) * al
                self.shared[nm] = self.shared_bytes
                self.shared_bytes += nb
                continue
            if st.startswith("."):
                continue
            m = re.match(r"^(@!?%\w+)\s+(.*)$", st, flags=re.S)
            guard, st = (m.group(1)[1:], m.group(2)) if m else (None, st)
            op, _, rest = re.sub(r"\s+", " ", st).partition(" ")
            ops, cur, dep = [], "", 0
            for ch in rest.strip():
                if ch in "{[":
                    dep += 1
                if ch in "}]":
                    dep -= 1
                if ch == "," and dep == 0:
                    ops.append(cur.strip())
                    cur = ""
                else:
                    cur += ch
            if cur.strip():
                ops.append(cur.strip())
            self.code.append((guard, op, ops))

    @staticmethod
    def _outer(text, at):
        """Is the brace at ``at`` a function's own (depth 0 before an opening, 1 before a closing one)?"""
        before = text[:at]
        depth = before.count("{") - before.count("}")
        ch = text[at:].lstrip()[0]
        return depth == (0 if ch == "{" else 1)

    # ----------------------------------------------------------------------------------------------------------------------
    def run(self, grid, threads, args, buffers, dynamic_shared=0):
        """Every block of ``grid`` (x, y) with ``threads`` threads. ``args``: the parameters in order (ints; a name of ``buffers`` for a
        pointer; a list of :class:`TensorMap` for a struct of tensor maps). ``buffers``: {name: writable uint8 array}, each placed at a base
        address of its own. ``dynamic_shared``: bytes of the extern shared array."""
        base, at = {}, 1 << 32
        for nm, b in buffers.items():
            base[nm] = at
            at += (len(b) + (1 << 20)) // 256 * 256 + 256
        self._bufs = [(base[nm], base[nm] + len(b), b, nm) for nm, b in buffers.items()]
        self._args = [base[a] if isinstance(a, str) else a for a in args]
        self._buffers, self._dynamic = buffers, int(dynamic_shared)
        self.executed = 0
        for by in range(grid[1]):
            for bx in range(grid[0]):
                self._block(bx, by, threads)

    def _mem(self, addr, nbytes):
        for lo, hi, b, nm in self._bufs:
            if addr.min() >= lo and addr.min() < hi:
                if addr.max() + nbytes > hi:
                    raise IndexError(f"{self.name}: access past {nm}: offset {int(addr.max()) - lo} + {nbytes} of {hi - lo}")
                return b, (addr - np.uint64(lo)).astype(np.int64)
        raise IndexError(f"{self.name}: address {int(addr.min()):#x} in no buffer")

    def _block(self, bx, by, nt):
        R = {}
        kinds = {"rd": np.uint64, "r": np.uint32, "f": np.float32, "rs": np.uint16, "p": np.bool_, "fd": np.float64, "h": np.uint16, "pdone": np.bool_}
        lane = np.arange(nt, dtype=np.uint32)
        special = {"%tid.x": lane, "%ctaid.x": np.full(nt, bx, np.uint32), "%ctaid.y": np.full(nt, by, np.uint32),
                   "%ntid.x": np.full(nt, nt, np.uint32)}
        static = -(-self.shared_bytes // 1024) * 1024
        smem = np.zeros(max(1, static + self._dynamic), np.uint8)
        bars, sleep = {}, {}                                # {address: [count, pending, transactions, phase]}, {thread: (address, parity)}

        def reg(nm):
            if nm not in R:
                kind = re.match(r"%([a-z]+)", nm).group(1)
                R[nm] = np.zeros(nt, kinds[kind])
            return R[nm]

        def val(tok, ty):
            """operand -> array [nt] of numpy type ``ty`` (bits reinterpreted, narrow immediates typed)."""
            dt = _TYPES[ty]
            if tok in special:
                a = special[tok]
            elif tok.startswith("%"):
                a = reg(tok)
            elif tok in self.shared:
                return np.full(nt, self.shared[tok], dt)
            elif tok in self.extern:
                return np.full(nt, static, dt)
            elif tok in self.params:                        # a parameter's address (a struct of tensor maps)
                return np.full(nt, (1 << 60) + (self.params[tok][1] << 32), dt)
            elif tok.startswith("0f"):
                return np.full(nt, np.array([int(tok[2:], 16)], np.uint32).view(np.float32)[0], np.float32)
            else:
                v = int(tok, 0)
                if dt in (np.float32,):
                    return np.full(nt, v, dt)
                bits = np.dtype(dt).itemsize * 8
                return np.full(nt, np.array([v & ((1 << bits) - 1)], np.uint64).astype(f"u{bits // 8}").view(dt)[0], dt)
            if a.dtype == dt:
                return a
            if a.dtype.itemsize == np.dtype(dt).itemsize:
                return a.view(dt)
            if a.dtype.itemsize > np.dtype(dt).itemsize:
                return a.view(f"u{a.dtype.itemsize}").astype(f"u{np.dtype(dt).itemsize}").view(dt)
            return a.view(f"u{a.dtype.itemsize}").astype(f"u{np.dtype(dt).itemsize}").view(dt)

        def put(tok, v, m):
            r = reg(tok)
            if v.dtype != r.dtype:
                if v.dtype.itemsize == r.dtype.itemsize:
                    v = v.view(r.dtype)
                else:                                       # a narrow value in a wider register: extended by its type
                    v = (v.astype(np.int64) if v.dtype.kind == "i" else v.view(f"u{v.dtype.itemsize}").astype(np.uint64)).astype(f"u{r.dtype.itemsize}").view(r.dtype)
            r[m] = v[m]

        def address(tok):
            t = tok.strip()[1:-1].strip()
            m = re.match(r"^(%?[\w$.]+)\s*(?:\+\s*(-?\d+))?$", t)
            nm, off = m.group(1), int(m.group(2) or 0)
            a = (val(nm, "u64") if nm.startswith("%rd") else val(nm, "u32").astype(np.uint64) if nm.startswith("%")
                 else np.full(nt, self.shared[nm] if nm in self.shared else static, np.uint64))
            return (a.astype(np.int64) + off).astype(np.uint64)

        pc = np.zeros(nt, np.int64)
        done = np.zeros(nt, np.bool_)
        wait = np.zeros(nt, np.bool_)
        n_code = len(self.code)
        while not done.all():
            act = ~done & ~wait
            for th, (ad, par) in list(sleep.items()):
                if (bars[ad][3] & 1) != par:
                    del sleep[th]                           # its phase is complete: the thread tries again
                else:
                    act[th] = False
            if not act.any():
                if sleep:
                    raise RuntimeError(f"{self.name}: deadlock: {len(sleep)} threads wait on mbarriers, {int(wait.sum())} on bar.sync")
                wait[:] = False
                continue
            p = int(pc[act].min())
            m = act & (pc == p)
            if p >= n_code:
                done |= m
                continue
            guard, op, o = self.code[p]
            if guard:
                neg = guard.startswith("!")
                g = reg(guard.lstrip("!"))
                m = m & (~g if neg else g)
            adv = act & (pc == p)
            f = op.split(".")
            k = f[0]
            self.executed += 1
            if k == "bra":
                pc[adv] += 1
                pc[m] = self.labels[o[0]]
                continue
            pc[adv] += 1
            if not m.any():
                continue
            if k == "ret":
                done |= m
            elif k == "bar":
                if f[1] != "warp":
                    wait |= m
            elif k in ("griddepcontrol", "fence", "prefetch"):
                pass
            elif k == "mbarrier":
                self._mbarrier(f, o, val, address, put, m, nt, bars, sleep, pc, p)
            elif k == "cp" and "bulk" not in f:              # cp.async.cg.shared.global [d], [s], 16, n (n of the 16 bytes, the rest zeros): complete at once
                if f[2] not in ("commit_group", "wait_group"):
                    d, n = address(o[0]).astype(np.int64), val(o[3], "u32")
                    if op != "cp.async.cg.shared.global" or o[2] != "16" or (d[m] % 16).any() or not np.isin(n[m], (0, 16)).all() or d[m].max() + 16 > len(smem):
                        raise ValueError(f"{self.name}: {op} {o}")
                    smem[d[m][:, None] + np.arange(16)] = 0
                    v = m & (n == 16)
                    if v.any():
                        buf, off = self._mem(address(o[1])[v], 16)
                        if (off % 16).any():
                            raise ValueError(f"{self.name}: misaligned {op}")
                        smem[d[v][:, None] + np.arange(16)] = buf[off[:, None] + np.arange(16)]
            elif k == "cp":
                self._bulk(op, o, val, address, m, smem, bars)
            elif k == "ldmatrix":
                self._ldmatrix(op, o, address, put, m, nt, smem)
            elif k == "shfl":
                a, x_ = val(o[1], "u32"), val(o[2], "u32")
                assert f[2] == "bfly", op
                ln = np.arange(nt)
                put(o[0].split("|")[0], a[(ln // 32) * 32 + ((ln % 32) ^ (x_ & 31).astype(np.int64))], m)
            elif k == "ld" and f[1] == "param":
                nm = o[1].strip()[1:-1]
                ty, i = self.params[nm]
                v = self._args[i]
                if f[-1] == "f32":
                    v = int(np.float32(v).view(np.uint32))
                put(o[0], np.full(nt, v, np.int64).astype(np.uint64).astype(f"u{np.dtype(_TYPES[f[-1]]).itemsize}").view(_TYPES[f[-1]]), m)
            elif k in ("ld", "st"):
                ty = _TYPES[f[-1]]
                vec = next((int(x[1:]) for x in f if re.match(r"^v\d$", x)), 1)
                regs = [x.strip() for x in (o[0] if k == "ld" else o[1]).strip("{} ").split(",")]
                assert len(regs) == vec, (op, o)
                a = address(o[1] if k == "ld" else o[0])
                sz = np.dtype(ty).itemsize
                if "shared" in f:
                    buf, off = smem, a.astype(np.int64)
                    if m.any() and off[m].max() + sz * vec > len(smem):
                        raise IndexError(f"{self.name}: shared access past its end")
                else:
                    buf, off = self._mem(a[m], sz * vec)
                    full = np.zeros(nt, np.int64)
                    full[m] = off
                    off = full
                if (off[m] % (sz * vec)).any():
                    raise ValueError(f"{self.name}: misaligned {op}")
                for i, r in enumerate(regs):
                    idx = off[m][:, None] + i * sz + np.arange(sz)
                    if k == "ld":
                        v = np.zeros(nt, ty)
                        v[m] = np.ascontiguousarray(buf[idx]).view(ty)[:, 0]
                        put(r, v, m)
                    else:
                        buf[idx] = np.ascontiguousarray(val(r, f[-1])[m]).view(np.uint8).reshape(-1, sz)
            elif k == "atom":                               # atom.global.<add | or | max>.<type> d, [a], b: thread by thread
                assert f[1] == "global" and f[2] in ("add", "or", "max"), op
                ty = _TYPES[f[-1]]
                buf, off = self._mem(address(o[1])[m], np.dtype(ty).itemsize)
                b, old = val(o[2], f[-1])[m], np.zeros(nt, ty)
                for i, (at, v, th) in enumerate(zip(off, b, np.nonzero(m)[0])):
                    cell = buf[at:at + b.itemsize].view(ty)
                    old[th] = cell[0]
                    cell[0] = cell[0] + v if f[2] == "add" else cell[0] | v if f[2] == "or" else max(cell[0], v)
                put(o[0], old, m)
            elif k in ("mov", "cvta"):
                if o[0].startswith("{"):                    # mov.b32 {lo, hi}, r
                    lo, hi = [x.strip() for x in o[0].strip("{} ").split(",")]
                    v = val(o[1], "u32")
                    put(lo, (v & np.uint32(0xFFFF)).astype(np.uint16), m)
                    put(hi, (v >> np.uint32(16)).astype(np.uint16), m)
                elif o[1].startswith("{"):
                    lo, hi = [x.strip() for x in o[1].strip("{} ").split(",")]
                    put(o[0], val(lo, "u16").astype(np.uint32) | (val(hi, "u16").astype(np.uint32) << np.uint32(16)), m)
                else:
                    put(o[0], val(o[1], f[-1]), m)
            elif k == "cvt":
                dt, st_ = f[-2], f[-1]
                if dt in ("bf16x2", "f16x2") and st_ == "f32":  # the first source is the upper half
                    hi, lo = val(o[1], "f32"), val(o[2], "f32")
                    to = f32_to_bf16_rn if dt == "bf16x2" else (lambda z: z.astype(np.float16).view(np.uint16))
                    with np.errstate(all="ignore"):
                        put(o[0], to(lo).astype(np.uint32) | (to(hi).astype(np.uint32) << np.uint32(16)), m)
                elif dt == "e4m3x2" and st_ == "f32":
                    assert "satfinite" in f, op
                    put(o[0], (f32_to_e4m3_satfinite(val(o[2], "f32")) | (f32_to_e4m3_satfinite(val(o[1], "f32")) << np.uint32(8))).astype(np.uint16), m)
                elif dt == "f16x2" and st_ == "e4m3x2":
                    v, r = val(o[1], "u16").astype(np.uint32), np.zeros(nt, np.uint32)
                    for h in (0, 1):
                        r |= e4m3_to_f16((v >> np.uint32(8 * h)) & np.uint32(0xFF)).view(np.uint16).astype(np.uint32) << np.uint32(16 * h)
                    put(o[0], r, m)
                elif dt == "bf16" and st_ == "f32":
                    put(o[0], f32_to_bf16_rn(val(o[1], "f32")), m)
                else:
                    put(o[0], val(o[1], st_).astype(_TYPES[dt]), m)
            elif k in ("add", "sub", "mul", "mad", "and", "or", "xor", "shl", "shr", "min", "max", "not", "div", "rem", "neg", "abs"):
                t = f[-1]
                if t == "f16x2":
                    a, b, r = val(o[1], "u32"), val(o[2], "u32"), np.zeros(nt, np.uint32)
                    assert k == "mul"
                    for h in (0, 16):
                        x = ((a >> np.uint32(h)) & np.uint32(0xFFFF)).astype(np.uint16).view(np.float16).astype(np.float64)
                        y = ((b >> np.uint32(h)) & np.uint32(0xFFFF)).astype(np.uint16).view(np.float16).astype(np.float64)
                        with np.errstate(all="ignore"):
                            r |= (x * y).astype(np.float16).view(np.uint16).astype(np.uint32) << np.uint32(h)
                    put(o[0], r, m)
                    continue
                if t == "bf16x2":
                    a, b = val(o[1], "u32"), val(o[2], "u32")
                    r = np.zeros(nt, np.uint32)
                    for h in (0, 16):
                        x = bf16_to_f32(((a >> np.uint32(h)) & np.uint32(0xFFFF)).astype(np.uint16)).astype(np.float64)
                        y = bf16_to_f32(((b >> np.uint32(h)) & np.uint32(0xFFFF)).astype(np.uint16)).astype(np.float64)
                        assert k == "mul"
                        with np.errstate(all="ignore"):
                            r |= f32_to_bf16_rn((x * y).astype(np.float32)).astype(np.uint32) << np.uint32(h)
                    put(o[0], r, m)
                    continue
                a = val(o[1], t)
                with np.errstate(all="ignore"):
                    if k == "not":
                        r = ~a
                    elif k == "neg":
                        r = -a
                    elif k == "abs":
                        r = np.abs(a)
                    elif k in ("shl", "shr"):
                        s = val(o[2], "u32").astype(a.dtype)
                        r = a << s if k == "shl" else a >> s
                    else:
                        b = val(o[2], t)
                        if k == "add":
                            r = a + b
                        elif k == "sub":
                            r = a - b
                        elif k in ("mul", "mad"):
                            if "wide" in f:
                                w = np.int64 if t.startswith("s") else np.uint64
                                r = a.astype(w) * b.astype(w)
                                if k == "mad":
                                    r = r + val(o[3], "s64" if w is np.int64 else "u64")
                            elif "hi" in f:                                   # the upper half of the whole product (a division by a constant)
                                n_ = 8 * a.dtype.itemsize
                                r = np.array([(int(x_) * int(y_) >> n_) & ((1 << n_) - 1) for x_, y_ in zip(a, b)], np.uint64).astype(f"u{n_ // 8}").view(a.dtype)
                                if k == "mad":
                                    r = r + val(o[3], t)
                            else:
                                r = a * b
                                if k == "mad":
                                    r = r + val(o[3], t)
                        elif k == "and":
                            r = a & b
                        elif k == "or":
                            r = a | b
                        elif k == "xor":
                            r = a ^ b
                        elif k in ("div", "rem") and a.dtype.kind in "iu":      # C's division: toward zero, the remainder has the dividend's sign
                            d = np.where(b == 0, 1, b)
                            q = (np.sign(a) * np.sign(d) * (np.abs(a) // np.abs(d))).astype(a.dtype) if a.dtype.kind == "i" else a // d
                            r = q if k == "div" else (a - q * d).astype(a.dtype)
                        elif k == "div":
                            r = a / b
                        elif k == "min":
                            r = np.minimum(a, b)
                        elif k == "max":
                            r = np.maximum(a, b)
                        else:
                            raise NotImplementedError(f"{op} {o}")
                put(o[0], r, m)
            elif k in ("fma", "rsqrt", "rcp", "sqrt", "ex2"):    # the approximate forms (.approx) as the exact value rounded once, or as APPROX says
                assert f[-1] == "f32", op
                x = [val(t_, "f32").astype(np.float64) for t_ in o[1:]]
                with np.errstate(all="ignore"):
                    r = {"fma": lambda: x[0] * x[1] + x[2], "rsqrt": lambda: 1.0 / np.sqrt(x[0]), "rcp": lambda: 1.0 / x[0], "sqrt": lambda: np.sqrt(x[0]),
                         "ex2": lambda: np.exp2(x[0])}[k]()
                    r = r.astype(np.float32)
                    if APPROX is not None and k in APPROX_UNITS and "approx" in f:
                        r = (r * (1.0 + APPROX.integers(-APPROX_UNITS[k], APPROX_UNITS[k] + 1, size=r.shape) * 2.0 ** -23)).astype(np.float32)
                    put(o[0], r, m)
            elif k == "setp":
                a, b = val(o[1], f[-1]), val(o[2], f[-1])
                cmp, un = f[1], a.dtype.kind == "f"
                nan = (np.isnan(a) | np.isnan(b)) if un else np.zeros(nt, np.bool_)
                if un and len(cmp) == 3 and cmp.endswith("u"):  # the unordered forms: true with a NaN
                    cmp, un = cmp[:2], False
                r = nan if cmp == "nan" else ~nan if cmp == "num" else {"lt": a < b, "le": a <= b, "gt": a > b, "ge": a >= b, "eq": a == b,
                                                                       "ne": (a != b) & ~nan}[cmp]
                put(o[0], r | nan if f[1] != cmp else r, m)
            elif k == "selp":
                c = reg(o[3])
                put(o[0], np.where(c, val(o[1], f[-1]), val(o[2], f[-1])), m)
            elif k == "prmt":
                a, b, c = val(o[1], "u32").astype(np.uint64), val(o[2], "u32").astype(np.uint64), val(o[3], "u32")
                both = a | (b << np.uint64(32))
                r = np.zeros(nt, np.uint32)
                for i in range(4):
                    s = (c >> np.uint32(4 * i)) & np.uint32(0xF)
                    by_ = ((both >> (np.uint64(8) * (s & np.uint32(7)).astype(np.uint64))) & np.uint64(0xFF)).astype(np.uint32)
                    by_ = np.where(s & np.uint32(8), np.where(by_ & np.uint32(0x80), 0xFF, 0), by_).astype(np.uint32)
                    r |= by_ << np.uint32(8 * i)
                put(o[0], r, m)
            elif k == "mma":
                self._mma(op, o, val, put, m, nt)
            else:
                raise NotImplementedError(f"{op} {o}")

    def _mbarrier(self, f, o, val, address, put, m, nt, bars, sleep, pc, p):
        th = np.nonzero(m)[0]
        ad = address(o[1] if f[1] in ("arrive", "try_wait") else o[0])
        for i in th:
            a = int(ad[i])
            if f[1] == "init":
                n = int(val(o[1], "u32")[i])
                bars[a] = [n, n, 0, 0]
            elif f[1] == "arrive":
                if f[2] == "expect_tx":
                    bars[a][2] += int(val(o[2], "u32")[i])
                bars[a][1] -= 1
                self._phase(bars[a])
            elif f[1] == "try_wait":
                par = int(val(o[2], "u32")[i]) & 1
                if (bars[a][3] & 1) == par:                 # not complete: the thread sleeps and tries again (its pc stays)
                    sleep[int(i)] = (a, par)
                    pc[i] = p
                else:
                    one = np.zeros(nt, np.bool_)
                    one[i] = True
                    put(o[0], one, one)
            else:
                raise NotImplementedError(".".join(f))

    @staticmethod
    def _phase(b):
        if b[1] == 0 and b[2] == 0:
            b[1], b[3] = b[0], b[3] + 1

    def _bulk(self, op, o, val, address, m, smem, bars):
        for i in np.nonzero(m)[0]:
            dst = int(address(o[0])[i])
            if ".tensor.2d." in op:
                inner = o[1].strip()[1:-1]
                reg, coord = inner.split(",", 1)
                c0, c1 = [int(val(c.strip(), "s32")[i]) for c in coord.strip().strip("{} ").split(",")]
                at = int(val(reg.strip(), "u64")[i]) - (1 << 60)
                tm = self._args[at >> 32][(at & 0xFFFFFFFF) // 128]
                box = np.zeros((tm.box_rows, tm.box_k), np.uint8)
                h, w = max(0, min(tm.box_rows, tm.rows - c1)), max(0, min(tm.box_k, tm.k_bytes - c0))
                if h and w:
                    src = self._buffers[tm.buf].reshape(-1, tm.k_bytes)
                    box[:h, :w] = src[c1:c1 + h, c0:c0 + w]
                if dst % 1024 or tm.box_k != 128:
                    raise ValueError(f"{self.name}: a swizzled box of {tm.box_k} bytes at shared offset {dst}")
                pos = dst + np.arange(tm.box_rows * 128)
                smem[pos ^ (((pos >> 7) & 7) << 4)] = box.reshape(-1)
                n, bar = tm.box_rows * tm.box_k, o[2]
            else:
                n, bar = int(val(o[2], "u32")[i]), o[3]
                src = val(o[1].strip()[1:-1].strip(), "u64")[i:i + 1]
                b, off = self._mem(src, n)
                if (int(off[0]) | dst | n) % 16:
                    raise ValueError(f"{self.name}: a misaligned bulk copy")
                smem[dst:dst + n] = b[int(off[0]):int(off[0]) + n]
            b = bars[int(address(bar)[i])]
            b[2] -= n
            self._phase(b)

    def _ldmatrix(self, op, o, address, put, m, nt, smem):
        regs = [x.strip() for x in o[0].strip("{} ").split(",")]
        warps = m.reshape(-1, 32)
        if not (warps.all(1) | ~warps.any(1)).all() or ".b16" not in op or "transpose" in op:
            raise RuntimeError(f"{self.name}: {op} on a partial warp / an unknown form")
        ad = address(o[1]).astype(np.int64)
        ln = np.arange(nt)
        if (ad[m] % 16).any():
            raise ValueError(f"{self.name}: misaligned {op}")
        for i, r in enumerate(regs):                        # matrix i: row q's address comes from lane 8 i + q; lane l gets row l / 4, words 2 (l % 4) + 0 / 1
            a = ad[(ln // 32) * 32 + 8 * i + (ln % 32) // 4] + 4 * (ln % 4)
            v = np.zeros(nt, np.uint32)
            v[m] = np.ascontiguousarray(smem[a[m][:, None] + np.arange(4)]).view(np.uint32)[:, 0]
            put(r, v, m)

    def _mma_mx(self, op, reg, val, put, m, nt):
        """m16n8k32, E4M3 operands with one UE8M0 scale a row of A and a column of B (scale_vec::1X), FP32 sums. PTX manual: "Block Scaling for
        mma.sync": the byte byte-id of the scale word of ONE thread a quad (B: lane % 4 == thread-id) or of a pair (A: thread-id 0: lanes 0, 1 of the
        quad give the rows g, g + 8)."""
        assert op == "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0", op
        ln = np.arange(nt)
        w, g, t, nw = ln // 32, (ln % 32) // 4, ln % 4, nt // 32
        A, B = np.zeros((nw, 16, 32)), np.zeros((nw, 32, 8))
        for i in range(4):                                  # reg i: row g + 8 (i & 1), columns 4 t + 16 (i >> 1) + {0 .. 3}
            v = val(reg[1][i], "u32")
            for h in range(4):
                A[w, g + 8 * (i & 1), 4 * t + 16 * (i >> 1) + h] = e4m3_to_f16((v >> np.uint32(8 * h)) & np.uint32(0xFF))
        for i in range(2):                                  # reg i: rows 4 t + 16 i + {0 .. 3}, column g
            v = val(reg[2][i], "u32")
            for h in range(4):
                B[w, 4 * t + 16 * i + h, g] = e4m3_to_f16((v >> np.uint32(8 * h)) & np.uint32(0xFF))
        (sa,), (ba, ta), (sb,), (bb, tb) = reg[4], reg[5], reg[6], reg[7]
        sa, sb = val(sa, "u32"), val(sb, "u32")
        ba, ta, bb, tb = (int(val(x, "u16")[m][0]) for x in (ba, ta, bb, tb))
        assert ta in (0, 1) and max(ba, bb, tb) < 4, op
        first = (ln // 4) * 4                               # the quad's first lane

        def scale(word, byte):
            c = ((word >> np.uint32(8 * byte)) & np.uint32(0xFF)).astype(np.float64)
            return np.where(c == 255, np.nan, 2.0 ** (c - 127))
        SA, SB = np.zeros((nw, 16)), np.zeros((nw, 8))
        SA[w, g], SA[w, g + 8] = scale(sa[first + 2 * ta], ba), scale(sa[first + 2 * ta + 1], ba)
        SB[w, g] = scale(sb[first + tb], bb)
        P = np.einsum("wik,wkj->wij", A * SA[:, :, None], B * SB[:, None, :])
        for q in range(4):
            c = val(reg[3][q], "f32").astype(np.float64)
            put(reg[0][q], (c + P[w, g + 8 * (q >> 1), 2 * t + (q & 1)]).astype(np.float32), m)

    def _mma(self, op, o, val, put, m, nt):
        warps = m.reshape(-1, 32)
        if not (warps.all(1) | ~warps.any(1)).all():
            raise RuntimeError(f"{self.name}: {op} on a partial warp")
        reg = [[x.strip() for x in t.strip("{} ").split(",")] for t in o]
        f = op.split(".")
        if "block_scale" in f:
            self._mma_mx(op, reg, val, put, m, nt)
            return
        assert f[3] == "m16n8k16" and len(reg[1]) == 4 and len(reg[2]) == 2, op
        c_ty, a_ty = f[6], f[7]
        ln = np.arange(nt)
        w, g, t = ln // 32, (ln % 32) // 4, ln % 4
        nw = nt // 32
        half = (lambda u: bf16_to_f32(u).astype(np.float64)) if a_ty == "bf16" else (lambda u: u.view(np.float16).astype(np.float64))
        A, B = np.zeros((nw, 16, 16)), np.zeros((nw, 16, 8))
        for i in range(4):                                  # reg i: row g + 8 (i & 1), columns 2 t + 8 (i >> 1) + {0, 1}
            v = val(reg[1][i], "u32")
            for h in (0, 1):
                A[w, g + 8 * (i & 1), 2 * t + 8 * (i >> 1) + h] = half(((v >> np.uint32(16 * h)) & np.uint32(0xFFFF)).astype(np.uint16))
        for i in range(2):                                  # reg i: rows 2 t + 8 i + {0, 1}, column g
            v = val(reg[2][i], "u32")
            for h in (0, 1):
                B[w, 2 * t + 8 * i + h, g] = half(((v >> np.uint32(16 * h)) & np.uint32(0xFFFF)).astype(np.uint16))
        P = np.einsum("wik,wkj->wij", A, B)
        if c_ty == "f32":                                   # reg q: row g + 8 (q >> 1), column 2 t + (q & 1)
            for q in range(4):
                c = val(reg[3][q], "f32").astype(np.float64)
                put(reg[0][q], (c + P[w, g + 8 * (q >> 1), 2 * t + (q & 1)]).astype(np.float32), m)
        else:                                               # fp16 accumulators: reg r: row g + 8 r, columns 2 t + {0, 1}
            for r in range(2):
                v = val(reg[3][r], "u32")
                out = np.zeros(nt, np.uint32)
                for h in (0, 1):
                    c = ((v >> np.uint32(16 * h)) & np.uint32(0xFFFF)).astype(np.uint16).view(np.float16).astype(np.float64)
                    s = (c + P[w, g + 8 * r, 2 * t + h]).astype(np.float16).view(np.uint16)
                    out |= s.astype(np.uint32) << np.uint32(16 * h)
                put(reg[0][r], out, m)
