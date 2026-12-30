# SPDX-License-Identifier: Apache-2.0
"""What ``exllamav3_ext`` is to a GeForce, for a Tesla V100: the calls a prompt's way makes of it, by the same names and with the same arguments (:class:`Ext`; ``exl3_cuda.ext()`` hands it out on such a card). So
``exl3_recon.add_experts``, ``formhp_pd_exl3.Together``, :mod:`exl3_dense` and DeepSeek-V4.1's hyper-connections (``deepseek_v41_kernels.Hyper``) run there as they stand.

WHY NOT THE EXTENSION ITSELF. ExLlamaV3 1.7.5 (MIT) is written for sm_80 and builds down to sm_75: its matrix products want ldmatrix and mma.m16n8k16, which Volta has not got. What it unpacks with needs neither:
``layers/moe/formhp_csrc/formhp_exl3_sm70_kernels.cuh`` holds these kernels as they stand, ``formhp_exl3_sm70.cu`` starts them, the V100's own compiler builds the library (``formhp_v100_launch``: once a version of the
sources, into ``FLLIPER_V100_CACHE``; ``FLLIPER_EXL3_SM70_SO`` names one that is built already).

THE PRODUCTS are cuBLAS', through torch: fp16 factors, sums in fp32, results rounded to fp16 or, where the caller hands over such a tensor, in fp32. A V100 has fp16 tensor cores and no bf16: nothing here takes bf16.
An unpacked matrix' values stay below 2, a product's far below fp16's end (the same matrices go through fp16 on every card).

RIGHT OR NOT AT ALL. The first call of a process on a card unpacks two made-up matrices and holds them against the format's numpy codec, and every other launch against torch (:meth:`Ext.probe`); a card that answers
otherwise is refused by name, and with it the stage: never a wrong sum. Codebook mul1, 1 to 8 bits a value and 1.5 / 2.5 / 3.5."""

from __future__ import annotations

import ctypes
import logging
import os
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from flliper.srt.expfmt.descriptor import FormatStageRefused

logger = logging.getLogger(__name__)
MARK, ENV_SO = "EXL3-SM70", "FLLIPER_EXL3_SM70_SO"
CSRC = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "layers", "moe", "formhp_csrc")
SRC, DEPS = "formhp_exl3_sm70.cu", ("formhp_exl3_sm70_kernels.cuh",)
ABI = 1
_P, _I, _F, _L = ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_longlong
CALLS = {"recon": [_P] * 4 + [_I] * 5 + [_P], "recon_batch": [_P] * 4 + [_I] * 4 + [_P], "rows": [_P] * 5 + [_I] * 3 + [_P], "act": [_I, _P, _P, _P, _L, _F, _P], "route": [_P] * 4 + [_I] * 3 + [_F, _P],
         "hc_chunks": [_I, _I], "hc_mix": [_P] * 4 + [_F, _F, _I, _P, _I] + [_P] * 5 + [_I, _I, _P], "hc_apply": [_P, _P, _I, _P, _P, _I, _I, _P]}
_LOCK = threading.Lock()
_EXT: Any = None


def build(log: Any = None) -> str:
    """The library's path; built if this version of the sources has none yet (what a stage's opening calls, so that no prompt waits for a compiler)."""
    from flliper.srt.layers.moe import formhp_v100_launch as VL

    return VL._build_so(os.path.join(CSRC, SRC), [os.path.join(CSRC, n) for n in DEPS], "libformhp_exl3_sm70", ENV_SO, "unpacking EXL3 and hyper-connections", log)


def build_sim() -> str:
    """The same file over a host simulation of the card's threads (g++, once a version of the sources, in the temp directory): the tests' only."""
    import hashlib
    import shutil
    import subprocess
    import tempfile

    h = hashlib.sha256()
    for n in ("formhp_exl3_sm70_sim.cpp", SRC, *DEPS, "formhp_host_sim.h"):
        with open(os.path.join(CSRC, n), "rb") as f:
            h.update(f.read() + b"\0")
    so = os.path.join(tempfile.gettempdir(), f"libformhp_exl3_sm70_sim_{h.hexdigest()[:16]}.so")
    if not os.path.exists(so):
        cxx = os.environ.get("CXX") or shutil.which("g++")
        if cxx is None:
            raise FormatStageRefused(f"{MARK}: no g++ for the host simulation")
        r = subprocess.run([cxx, "-std=c++17", "-O2", "-Wall", "-Wno-unknown-pragmas", "-Wno-parentheses", "-Wno-unused", "-fno-strict-aliasing", "-pthread", "-fPIC", "-shared", os.path.join(CSRC, "formhp_exl3_sm70_sim.cpp"), "-o",
                            f"{so}.{os.getpid()}"], capture_output=True, text=True)
        if r.returncode:
            raise FormatStageRefused(f"{MARK}: {r.stderr[-3000:]}")
        os.replace(f"{so}.{os.getpid()}", so)
    return so


def serves(device: Any = None) -> bool:
    """Is it a card for this module: compute capability 7.0?"""
    return torch.cuda.is_available() and tuple(torch.cuda.get_device_capability(device)) == (7, 0)


def ext() -> "Ext":
    global _EXT
    with _LOCK:
        if _EXT is None:
            _EXT = Ext(ctypes.CDLL(build(logger.info)))
    return _EXT


def _at(t: Optional[torch.Tensor]) -> Optional[int]:
    if t is None:
        return None
    if not t.is_contiguous():
        raise ValueError(f"{MARK}: a tensor of {tuple(t.shape)} that does not lie in one piece")
    return t.data_ptr()


def _halves(bits: float, mcg: bool, mul1: bool) -> int:
    n = int(round(2 * float(bits)))
    if mcg or not mul1 or n != 2 * float(bits):
        raise ValueError(f"{MARK}: {bits} bits, codebook {'mcg' if mcg else 'mul1' if mul1 else '3inst'}: the V100 unpacks mul1 in steps of half a bit")
    return n


#: ... of a tensor a probe makes up, said at every one: while a server loads a model torch's default is the model's own type
PLAIN: Dict[str, Any] = {"dtype": torch.float32, "device": "cpu"}


def apart(got: torch.Tensor, want: torch.Tensor) -> float:
    """The distance of ``got`` from ``want`` as a part of it; where there is no number, as far as can be: ``max(0.0, nan)`` is 0.0, and the largest of several distances would say that all is well."""
    far = float((got.float().cpu() - want).norm() / want.norm())
    return far if far == far else float("inf")


class Ext:
    """``lib`` = the built library; its launches go onto torch's current stream of the tensors' card."""

    #: ``exl3_cuda.has_act_limit2``: one-matrix experts with a clamped relu^2 are served (:meth:`clamped_relu2_mul`)
    formhp_act_limit2 = True
    #: what :meth:`probe` unpacks (bits a value), how many rows of streams it mixes, and a matrix' sides
    PROBED = (2.5, 3.0, 5.0, 6.0), (5, 40), (256, 512)

    def __init__(self, lib: Any):
        self.lib = lib
        self._sound: Dict[int, Optional[str]] = {}               # a card -> "" its probe was right, None it is under way, else why the card is refused, at every call
        for name, args in CALLS.items():
            fn = getattr(lib, "formhp_exl3_sm70_" + name)
            fn.argtypes, fn.restype = args, ctypes.c_int
        if lib.formhp_exl3_sm70_abi() != ABI:
            raise FormatStageRefused(f"{MARK}: the library's interface is {lib.formhp_exl3_sm70_abi()}, not {ABI}")

    def _go(self, name: str, like: torch.Tensor, *args: Any) -> None:
        dev = like.device
        if not like.is_cuda:                                     # (the host simulation, whose pointers are the host's)
            code = getattr(self.lib, "formhp_exl3_sm70_" + name)(*args, None)
            if code:
                raise RuntimeError(f"{MARK} {name}: arguments the kernel does not take")
            return
        if dev.index not in self._sound:
            self._sound[dev.index] = None                        # (the probe itself comes through here)
            try:
                self.probe(dev)
            except torch.OutOfMemoryError:                       # (says nothing about the kernels: the next call probes again)
                del self._sound[dev.index]
                raise
            except Exception as exc:
                self._sound[dev.index] = f"{type(exc).__name__}: {str(exc)[:600]}"
                raise
            self._sound[dev.index] = ""
        elif self._sound[dev.index]:
            raise FormatStageRefused(f"{MARK}: this card was refused at its first call: {self._sound[dev.index]}")
        with torch.cuda.device(dev):
            code = getattr(self.lib, "formhp_exl3_sm70_" + name)(*args, torch.cuda.current_stream(dev).cuda_stream)
        if code:
            raise RuntimeError(f"{MARK} {name}: " + ("arguments the kernel does not take" if code == -1 else f"CUDA error {code}"))

    # -- unpacking
    def reconstruct_had_slice(self, w: torch.Tensor, trellis: torch.Tensor, suh: torch.Tensor, svh: torch.Tensor, bits: float, mcg: bool, mul1: bool, n_offset: int) -> None:
        """``w`` fp16 [k, n]: the columns from ``n_offset`` on of the packed matrix, ``svh`` beginning at them."""
        k, n, half = int(w.shape[0]), int(w.shape[1]), _halves(bits, mcg, mul1)
        if w.dtype != torch.float16 or tuple(trellis.shape[::2]) != (k // 16, 8 * half) or int(suh.numel()) < k or int(svh.numel()) < n:
            raise ValueError(f"{MARK}: a trellis {tuple(trellis.shape)} of {bits} bits for {k} x {n} values in {w.dtype}")
        self._go("recon", w, _at(w), _at(trellis), _at(suh), _at(svh), k, n, 16 * int(trellis.shape[1]), int(n_offset), half)

    def reconstruct_had_batch(self, w: torch.Tensor, trellis: torch.Tensor, suh: torch.Tensor, svh: torch.Tensor, bits: float, mcg: bool, mul1: bool) -> None:
        """``w`` fp16 [B, k, n] of B whole matrices, their addresses in int64 tables on the card."""
        b, k, n = (int(v) for v in w.shape)
        if w.dtype != torch.float16 or any(t.dtype != torch.int64 or int(t.numel()) < b for t in (trellis, suh, svh)):
            raise ValueError(f"{MARK}: tables of {[int(t.numel()) for t in (trellis, suh, svh)]} addresses for {b} matrices")
        self._go("recon_batch", w, _at(w), _at(trellis), _at(suh), _at(svh), b, k, n, _halves(bits, mcg, mul1))

    # -- products
    def hgemm_recon(self, a: torch.Tensor, w: torch.Tensor, c: torch.Tensor) -> None:
        """``c`` = ``a`` fp16 [T, k] times ``w`` fp16 [k, n], in the type of ``c``."""
        if not c.is_cuda:
            c.copy_(a.float() @ w.float())
        elif c.dtype == torch.float32:
            torch.mm(a, w, out_dtype=torch.float32, out=c)
        else:
            torch.mm(a, w, out=c)

    def hgemm_batched(self, a: torch.Tensor, w: torch.Tensor, c: torch.Tensor) -> None:
        """A matrix each: [B, T, k] times [B, k, n]."""
        if not c.is_cuda:
            c.copy_(a.float() @ w.float())
        elif c.dtype == torch.float32:
            torch.bmm(a, w, out_dtype=torch.float32, out=c)
        else:
            torch.bmm(a, w, out=c)

    def hgemm_ragged(self, a: torch.Tensor, w: torch.Tensor, c: torch.Tensor, counts: Sequence[int]) -> None:
        """Rows that lie back to back, ``counts[b]`` of them for matrix b."""
        at = 0
        for b, n in enumerate(counts):
            if n:
                self.hgemm_recon(a[at: at + n], w[b], c[at: at + n])
            at += n

    # -- an expert's rows and its middle
    def exl3_moe_rows(self, x: torch.Tensor, token: torch.Tensor, start: torch.Tensor, count: torch.Tensor, out: torch.Tensor) -> None:
        self._go("rows", x, _at(x), _at(token), _at(start), _at(count), _at(out), int(out.shape[0]), int(start.shape[0]), int(x.shape[1]))

    def silu_mul(self, g: torch.Tensor, u: torch.Tensor, out: torch.Tensor, limit: float) -> None:
        self._go("act", out, 0, _at(g), _at(u), _at(out), int(out.numel()), float(limit))

    def clamped_relu2_mul(self, _g: torch.Tensor, u: torch.Tensor, out: torch.Tensor, limit: float) -> None:
        self._go("act", out, 1, None, _at(u), _at(out), int(out.numel()), float(limit))

    # -- a block's small arithmetic
    def hc_mix_num_chunks(self, rows: int, row_len: int) -> int:
        return int(self.lib.formhp_exl3_sm70_hc_chunks(int(rows), int(row_len)))

    def hc_mix_carry(self, h, fn, base, scale, rms_eps, hc_eps, iters, partials, post, comb, collapsed, pre_in, pre_out) -> None:
        if int(h.shape[1]) != 4 or int(fn.shape[0]) != 24 or any(t.dtype != torch.float32 for t in (h, fn, base, scale, collapsed)):
            raise ValueError(f"{MARK}: hyper-connections of {tuple(h.shape)} by {tuple(fn.shape)}: four streams in fp32")
        self._go("hc_mix", h, _at(h), _at(fn), _at(base), _at(scale), float(rms_eps), float(hc_eps), int(iters), _at(partials), int(partials.shape[1]), _at(post), _at(comb), _at(collapsed), _at(pre_in), _at(pre_out),
                 int(h.shape[0]), int(h.shape[2]))

    def hc_apply(self, h, y, post, comb, wn=None, xw=None) -> None:
        if wn is not None or xw is not None or comb is None or h.dtype != torch.float32:
            raise ValueError(f"{MARK}: hc_apply with a mixing matrix over streams in fp32, nothing else")
        self._go("hc_apply", h, _at(h), _at(y), int(y.dtype == torch.float16), _at(post), _at(comb), int(h.shape[0]), int(h.shape[2]))

    def route(self, scores: torch.Tensor, bias: torch.Tensor, k: int, scale: float) -> Tuple[torch.Tensor, torch.Tensor]:
        """(int64, fp32) [T, k]: the experts and weights of a router's ``scores`` fp32 [T, E], ``V41Text.route``'s rule. torch's own topk of 384 values took 2.8 us a row on this card."""
        T, E = (int(v) for v in scores.shape)
        ids, w = torch.empty((T, k), dtype=torch.int32, device=scores.device), torch.empty((T, k), dtype=torch.float32, device=scores.device)
        scores, bias = scores.contiguous(), bias.float().contiguous()        # (held here: a card's first call probes it between the address and the launch)
        self._go("route", scores, _at(scores), _at(bias), _at(ids), _at(w), T, E, int(k), float(scale))
        return ids.long(), w

    # -- right?
    def _streams(self, device: torch.device, rows: int, g: torch.Generator) -> Tuple[float, float]:
        """How far a hyper-connection over made-up streams is from ``V41Text``'s torch form: (what a sublayer reads and the three kinds of weights, the streams behind it)."""
        from flliper.srt.models.deepseek_v41 import V41Text

        W, text = 512, V41Text.__new__(V41Text)
        text.cfg = type("C", (), dict(hc=4, eps=1e-6, hc_eps=1e-6, hc_iters=20))()
        made = lambda *shape: torch.randn(shape, generator=g, **PLAIN)  # noqa: E731
        h, pre, fn, scale, base = made(rows, 4, W), torch.rand((rows, 4), generator=g, **PLAIN), made(24, 4 * W) * 0.02, torch.tensor([0.7, 1.3, 0.9], **PLAIN), made(24)
        y = h.flatten(1)
        want = ((pre[..., None] * h).sum(1), *text.balance((y @ fn.T) * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-6), scale, base))
        x, own, post, comb = (torch.empty(t.shape, dtype=torch.float32, device=device) for t in want)
        part = torch.empty((rows, self.hc_mix_num_chunks(rows, 4 * W), 25), dtype=torch.float32, device=device)
        on = [t.to(device) for t in (h, fn, base, scale, pre)]
        self.hc_mix_carry(*on[:4], 1e-6, 1e-6, 20, part, post, comb, x, on[4], own)
        u = made(rows, W)
        after = want[2][..., None] * u[:, None] + torch.einsum("tij,tid->tjd", want[3], h)
        self.hc_apply(on[0], u.to(device), post, comb)
        return max(apart(got, w) for got, w in zip((x, own, post, comb), want)), apart(on[0], after)

    def probe(self, device: torch.device) -> None:
        import numpy as np

        from flliper.srt.expfmt import exl3_codec as codec

        t0, g, off = time.perf_counter(), torch.Generator("cpu").manual_seed(3), {}
        made = lambda *shape: torch.randn(shape, generator=g, **PLAIN)  # noqa: E731
        k, n = self.PROBED[2]
        for bits in self.PROBED[0]:
            tr = torch.randint(-32768, 32768, (2, k // 16, n // 16, int(16 * bits)), dtype=torch.int16, generator=g, device="cpu")
            su, sv = (made(2, m).mul_(0.3).half() for m in (k, n))
            want = torch.stack([torch.from_numpy(np.asarray(codec.reconstruct_weight(tr[b].numpy(), su[b].numpy(), sv[b].numpy(), "mul1"), dtype=np.float32)) for b in range(2)])
            want = want if want.shape[1] == k else want.transpose(1, 2)
            t, u, v = tr.to(device), su.to(device), sv.to(device)
            one, both = torch.empty((k, n // 2), dtype=torch.float16, device=device), torch.empty((2, k, n), dtype=torch.float16, device=device)
            self.reconstruct_had_slice(one, t[1], u[1], v[1, n // 2:].contiguous(), bits, False, True, n // 2)
            self.reconstruct_had_batch(both, *(torch.tensor([int(x[b].data_ptr()) for b in range(2)], device=device) for x in (t, u, v)), bits, False, True)
            off[f"{bits} bits"] = max(apart(one, want[1, :, n // 2:]), apart(both, want))
        a = made(40, k).half()
        c = torch.empty((40, n), dtype=torch.float32, device=device)
        self.hgemm_ragged(a.to(device), both, c, [33, 7])
        off["products"] = apart(c, torch.cat([a[:33].float() @ both[0].float().cpu(), a[33:].float() @ both[1].float().cpu()]))
        s, bias = made(9, 384) * 3, made(384) * 0.1
        p = torch.nn.functional.softplus(s).sqrt()
        ids = (p + bias).topk(6, -1).indices
        want = p.gather(1, ids)
        got_ids, got = self.route(s.to(device), bias.to(device), 6, 1.5)
        off["router"] = apart(got, want / want.sum(-1, keepdim=True) * 1.5) if torch.equal(got_ids.cpu(), ids) else float("inf")
        gate, up, act = a[:8] * 6, a[8:16] * 6, torch.empty((8, k), dtype=torch.float16, device=device)
        self.silu_mul(gate.to(device), up.to(device), act, 10.0)
        off["activation"] = apart(act, torch.nn.functional.silu(gate.float().clamp_max(10.0)) * up.float().clamp(-10.0, 10.0))
        relu = act.clone()
        self.clamped_relu2_mul(relu, up.to(device), relu, 10.0)
        off["activation"] = max(off["activation"], apart(relu, (10.0 * torch.tanh(up.float().relu() / 10.0)).square()))
        x, token, start, count = a.repeat(1, 2), torch.randperm(40, generator=g, device="cpu"), torch.tensor([30, 0, 12], device="cpu"), torch.tensor([5, 9, 2], device="cpu")
        rows = torch.empty((16, 2 * k), dtype=torch.float16, device=device)
        self.exl3_moe_rows(*(t.to(device) for t in (x, token, start, count)), rows)
        off["rows"] = apart(rows, x[torch.cat([token[int(s0): int(s0 + n)] for s0, n in zip(start, count)])].float())
        for many in self.PROBED[1]:                                     # (few rows and many are two launches)
            read, written = self._streams(device, many, g)
            off["streams read"], off["streams written"] = max(off.get("streams read", 0.0), read), max(off.get("streams written", 0.0), written)
        wrong = {k: v for k, v in off.items() if not v < 5e-3}
        said = ", ".join(f"{k} {v:.1e}" for k, v in off.items())
        self.off = off
        if wrong:
            raise FormatStageRefused(f"{MARK} WRONG on {device}: {said}; this card computes no stage")
        logger.info("%s right on %s after %.0f ms: %s from the codec and torch", MARK, device, 1e3 * (time.perf_counter() - t0), said)


def lacks(names: Sequence[str]) -> List[str]:
    return [n for n in names if not callable(getattr(Ext, n, None))]
