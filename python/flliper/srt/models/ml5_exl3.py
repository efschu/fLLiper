# SPDX-License-Identifier: Apache-2.0
"""formhp-422b-1222: the DENSE projections of a Mistral Large 5 checkpoint that ships them as EXL3 (NemoChonk-Flash 422B: 5 bits, head and
indexer query 6) -- they stay packed on the card, like the decided for every EXL3 checkpoint (22.11.).

Seam: the model multiplies every projection through its own ``F.linear`` (models/mistral_large_5._MxFunctional, where MXFP8 hangs). A packed
projection ``w`` [N, K] is therefore an :class:`X3Weight` under the parameter's old name -- ``shape`` / ``device`` / ``dtype`` answer as the model-dtype
weight did -- over three ORDINARY parameters of the module: ``<name>__x3t`` (trellis int16 [K/16, N/16, 16 bits]), ``<name>__x3u`` (suh fp16 [K]),
``<name>__x3v`` (svh fp16 [N]) = the checkpoint's bytes. The materialisation gives them their card, the census counts their bytes, the loader copies.

Products (:func:`linear`):
  * decode rows: ``exl3_gemm`` straight from the packed rows (fp16 activations, fp32 sums);
  * a prefill pass (``FLLIPER_EXL3_DENSE_UNPACK_ROWS``, 512): the weight unpacked into the card's one scratch, a plain fp16 product, the next projection
    overwrites it (in the prefill it may be unpacked for the moment);
  * CPU tensors: the reference -- the codec's weight, a float32 product (tests);
  * v100-1224: the input projections of a GDP mixer's decode step (:class:`X3In`): ONE launch for q | k | v | gate (``exl3_mgemm`` over equal column slices, as ExLlamaV3 runs the
    projections of its own mixers up to 32 rows), or one each; their rows lie one behind the other in one buffer.

Fremdprojekt: ExLlamaV3 (MIT) -- format, ``exl3_gemm``, ``exl3_mgemm``, ``reconstruct_had_slice``, ``hgemm_recon``; called, not copied.
"""

from __future__ import annotations

import os
import types
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn

__all__ = ["X3Weight", "X3In", "SUFFIX", "dense_table", "declare", "split_target", "linear", "products", "X3HeadMethod", "Ml5Exl3Error"]

#: checkpoint part -> what the parameter's name gets
SUFFIX = {"trellis": "__x3t", "suh": "__x3u", "svh": "__x3v"}
HAD = 128


class Ml5Exl3Error(ValueError):
    """A packed projection that is not what the model multiplies -- named."""


class X3Weight:
    """One packed projection [N, K] of ``mod`` (module doc); reads the module's parameters at every use (the materialisation replaces them)."""

    mx = None                                              # (not an MXFP8 view)

    def __init__(self, mod: nn.Module, name: str, rows: int, k: int, bits: int, dtype: torch.dtype):
        self._mod, self.name, self.bits, self.dtype = mod, name, int(bits), dtype
        self.shape = torch.Size((int(rows), int(k)))
        self._ref: Optional[Tuple[int, torch.Tensor]] = None

    def part(self, which: str) -> torch.Tensor:
        return self._mod._parameters[self.name + SUFFIX[which]]

    @property
    def device(self) -> torch.device:
        return self.part("trellis").device

    @property
    def is_cuda(self) -> bool:
        return self.part("trellis").is_cuda

    def dim(self) -> int:
        return 2

    def numel(self) -> int:
        return int(self.shape[0]) * int(self.shape[1])

    def nbytes(self) -> int:
        return sum(int(self.part(p).numel()) * int(self.part(p).element_size()) for p in SUFFIX)

    def dequant(self) -> torch.Tensor:
        """float32 [N, K] by the reference codec (CPU; kept per storage -- tests and checks, never a serving path)."""
        from flliper.srt.expfmt import exl3_codec as codec

        t = self.part("trellis")
        key = int(t.data_ptr())
        if self._ref is None or self._ref[0] != key:
            w = codec.reconstruct_weight(t.detach().cpu().numpy(), self.part("suh").detach().cpu().numpy(), self.part("svh").detach().cpu().numpy(),
                                         "mul1", torch_layout=True)
            self._ref = (key, torch.from_numpy(w.copy()).float())
        return self._ref[1]


def _part_shapes(rows: int, k: int, bits: int) -> Dict[str, Tuple[Tuple[int, ...], torch.dtype]]:
    return {"trellis": ((k // 16, rows // 16, 16 * int(bits)), torch.int16), "suh": ((k,), torch.float16), "svh": ((rows,), torch.float16)}


# ------------------------------------------------------------------------------------------------------------------ the checkpoint's table
def dense_table(model_dir: str, cfg: Any) -> Dict[str, int]:
    """``{model target ("blocks.3.mixer.wq", "lm_head", ...): bits}`` of every dense EXL3 projection of the checkpoint, headers only. The targets are the
    ones the family's own name map gives ``<base>.weight``."""
    from flliper.srt.configs.mistral_large_5 import KIND_PARAM, map_checkpoint_name, sublayer_index
    from flliper.srt.model_loader import exl3_dense as xd

    q = xd.quant_config(model_dir)
    if q is None:
        return {}
    if str(q.get("codebook") or "").lower() != "mul1":
        raise Ml5Exl3Error(f"{model_dir}: EXL3 codebook {q.get('codebook')!r}: the dense products of this family are built for mul1")
    blocks = cfg.blocks
    index = sublayer_index(blocks)
    out: Dict[str, int] = {}
    for fn in xd._index_files(model_dir):
        head, _base = xd._read_header(os.path.join(model_dir, fn))
        for name, ent in head.items():
            sp = xd.split_name(name)
            if sp is None or sp[1] != "trellis" or xd.is_routed_expert(name):
                continue
            a = map_checkpoint_name(sp[0] + ".weight", blocks, index)
            words = int(ent["shape"][-1])
            if a.kind != KIND_PARAM or a.expert is not None or words % 16:
                raise Ml5Exl3Error(f"{name}: a packed tensor of kind {a.kind} / {words} words a tile is not a dense projection of whole bits")
            out[a.target] = words // 16
    return out


def declare(model: nn.Module, table: Dict[str, int]) -> int:
    """Replace the parameters named in ``table`` (built in the model dtype or as MXFP8 storage, on meta) by packed storage at their bit rates.
    Targets of blocks the model does not hold are skipped. -> projections declared."""
    mods = dict(model.named_modules())
    n = 0
    for target, bits in table.items():
        at, _, leaf = target.rpartition(".")
        mod = mods.get(at)
        if mod is None or leaf not in mod._parameters or mod._parameters[leaf] is None:
            if mod is None or isinstance(mod.__dict__.get(leaf), X3Weight):
                continue
            raise Ml5Exl3Error(f"{target}: packed in the checkpoint, the model has no such parameter")
        p = mod._parameters.pop(leaf)
        rows, k = int(p.shape[0]), int(p.shape[1])
        if rows % HAD or k % HAD:
            raise Ml5Exl3Error(f"{target}: [{rows}, {k}] is not a multiple of {HAD} on both sides, EXL3 cannot hold it")
        mod._parameters.pop(leaf + "__mxs", None)              # the MXFP8 storage it was declared as
        for book in ("_mx_rules", "_mx_parts"):
            (mod.__dict__.get(book) or {}).pop(leaf, None)
        dt = getattr(mod, "dtype_", None) or (torch.bfloat16 if p.dtype == torch.uint8 else p.dtype)
        for part, (shape, dtype) in _part_shapes(rows, k, bits).items():
            mod.register_parameter(leaf + SUFFIX[part], nn.Parameter(torch.empty(shape, dtype=dtype, device=p.device), requires_grad=False))
        mod.__dict__[leaf] = X3Weight(mod, leaf, rows, k, bits, dt)
        n += 1
    return n


def split_target(name: str) -> Optional[Tuple[str, Optional[str]]]:
    """``(name the family's map knows, parameter suffix)`` of a checkpoint tensor that is a part of a packed projection; ``(…, None)`` for the codebook
    marker (no data); None = not packed."""
    from flliper.srt.model_loader import exl3_dense as xd

    sp = xd.split_name(name)
    if sp is None:
        return None
    return sp[0] + ".weight", SUFFIX.get(sp[1])


# ------------------------------------------------------------------------------------------------------------------ the product
def _gemm(ext: Any, a: torch.Tensor, w: X3Weight, y: torch.Tensor) -> None:
    """The kernel's launch for few rows: fp16 rows ``a`` [M, K] times the packed ``w`` into the contiguous ``y`` [M, N] (fp16, or float32 = its own sums)."""
    from flliper.srt.layers.quantization import exl3 as q

    ext.exl3_gemm(a, w.part("trellis"), y, w.part("suh"), torch.empty_like(a), w.part("svh"), -1, False, True, q.part_force_sms(a.device, int(w.shape[0])))


def _few_rows(rows: int) -> bool:
    """These rows are multiplied straight from the packed ones (a decode round), not through the unpacked weight (a prefill pass)."""
    from flliper.srt.layers.quantization import exl3 as q

    n_min = q.unpack_min_rows()
    return not n_min or int(rows) < n_min


def products(x: torch.Tensor, ws: Sequence[X3Weight]) -> Tuple[torch.Tensor, List[torch.Tensor]]:
    """v100-1224: few rows ``x`` [M, K] times several packed projections of one width, fp16, a launch each. The kernel writes contiguous rows, so the results lie one block
    [M, N_i] behind the other in ONE buffer and are read there (``gdp_step(gate=...)``): no concatenation, and the rows become fp16 once for all of them.
    -> (the buffer, its blocks)."""
    rows = int(x.shape[0])
    if x.dim() != 2 or any(int(w.shape[1]) != int(x.shape[1]) for w in ws):
        raise Ml5Exl3Error(f"{[w.name for w in ws]}: rows {tuple(x.shape)} against projections of {[tuple(w.shape) for w in ws]}")
    a = (x if x.dtype == torch.float16 else x.to(torch.float16)).contiguous()
    buf = torch.empty(rows * sum(int(w.shape[0]) for w in ws), dtype=torch.float16, device=a.device)
    ext, blocks, off = None, [], 0
    for w in ws:
        n = int(w.shape[0])
        y = buf[off: off + rows * n].view(rows, n)
        off += rows * n
        if w.is_cuda:
            if ext is None:
                from flliper.srt.expfmt.kernel_impl import exl3_cuda

                ext = exl3_cuda.ext()
            _gemm(ext, a, w, y)
        else:
            y.copy_(torch.nn.functional.linear(x.float(), w.dequant().to(x.device)))
        blocks.append(y)
    return buf, blocks


def side_by_side(x: torch.Tensor, ws: Sequence[X3Weight]) -> torch.Tensor:
    """v100-1225: many rows ``x`` [M, K] times several packed projections of one width -> [M, sum N_i] fp16, the products side by side as torch.cat would lay them. :func:`linear`'s own way for many rows
    (the weight unpacked, then the product), each product written into its columns: nothing is there twice, and the rows become fp16 once for all of them."""
    rows = int(x.shape[0])
    if x.dim() != 2 or any(int(w.shape[1]) != int(x.shape[1]) for w in ws):
        raise Ml5Exl3Error(f"{[w.name for w in ws]}: rows {tuple(x.shape)} against projections of {[tuple(w.shape) for w in ws]}")
    a = (x if x.dtype == torch.float16 else x.to(torch.float16)).contiguous()
    y = torch.empty((rows, sum(int(w.shape[0]) for w in ws)), dtype=torch.float16, device=a.device)
    off = 0
    for w in ws:
        n = int(w.shape[0])
        if rows and w.is_cuda:
            _unpacked_gemm(a, w, y[:, off: off + n])
        elif rows:
            y[:, off: off + n] = torch.nn.functional.linear(x.float(), w.dequant().to(x.device)).to(torch.float16)
        off += n
    return y


#: MiB of a dense matrix that are unpacked at once. The 422B's four widest feed-forward layers have matrices of 5 632 x 22 528, 242 MiB in fp16, and the scratch stays on the card once it is made: half a level of lent
#: experts for four layers of forty. In stripes of columns it is no larger than this; each stripe is a launch of its own (some 20 us beside the milliseconds a prompt's rows take in it)
UNPACK_MIB = 96


def columns_at_once(k_in: int) -> int:
    """How many output columns of a matrix with ``k_in`` inputs are unpacked at once: whole blocks of 128, as the output transform has them."""
    from flliper.srt.layers.quantization import exl3 as q

    return min(int(q.UNPACK_SLICE_N), max(128, (UNPACK_MIB << 20) // (2 * int(k_in)) // 128 * 128))


def _unpacked_gemm(a: torch.Tensor, w: X3Weight, y: torch.Tensor) -> None:
    """fp16 rows ``a`` [M, K] times the packed ``w`` unpacked into the scratch, :func:`columns_at_once` columns at a time, into ``y`` [M, N] (fp16, a view with its own row stride)."""
    from flliper.srt.expfmt.kernel_impl import exl3_cuda
    from flliper.srt.layers.quantization import exl3 as q

    ext, n_out, k_in = exl3_cuda.ext(), int(w.shape[0]), int(w.shape[1])
    tr, su, sv = w.part("trellis"), w.part("suh"), w.part("svh")
    if q.dense_int8_on(a.device, float(w.bits), "mul1"):      # 422b-1227: the activations in 8 bits on the INT8 tensor cores (off unless asked for)
        q.int8_product(ext, a, tr, su, sv, float(w.bits), y, 2 * columns_at_once(k_in))
        return
    step = columns_at_once(k_in)
    for n0 in range(0, n_out, step):
        n1 = min(n_out, n0 + step)
        buf = q._unpack_buffer(a.device, k_in * (n1 - n0))[: k_in * (n1 - n0)].view(k_in, n1 - n0)
        ext.reconstruct_had_slice(buf, tr, su, sv[n0:], float(w.bits), False, True, n0)
        ext.hgemm_recon(a, buf, y[:, n0:n1])


ENV_ONE_START = "FLLIPER_ML5_X3_ONE_START"
#: why the four projections keep a launch each although the switch is on (the boot's check), None = they do not
_ONE_OFF: List[Optional[str]] = [None]
#: how much further from the UNPACKED product (the prefill's way of multiplying) the one launch's rows may lie than a launch each does: a factor, and what is added to the largest and to
#: the rms distance (of a row's rms). On the 5090 both forms add their partial sums in fp32 (a slot a block, exl3_gemm_kernel.cuh ``EXL3_SLOT_ARGS``), round the output to fp16 behind the
#: transform and again behind the scale; the sliced form rounds the finished sums once more in front of the transform (``had_hf_r_128_inner<false, true>``). Worked out from these stages
#: with block 0's matrices and this check's rows: 1.01e-2 between the two at the largest (k, row 6, column 2388, a value 6.8 x the row's rms: three half steps of fp16), 3.4e-4 in the rms;
#: the card gave 1.0e-2 on 24.12. To float64 the one lies at most 1.64 x (largest, q) and 1.12 x (rms) as far as a launch each. A limit on the distance between the two (5e-3 until then)
#: says nothing about which of them is off.
ONE_START_TOL = (1.5, 1e-3, 1e-4)
#: columns unpacked at once for that comparison (22 MB at 5632 inputs, with the fp32 copy)
ONE_START_COLS = 640


def one_start_on() -> bool:
    """v100-1224: FLLIPER_ML5_X3_ONE_START (default ON; "0" = a launch each): q | k | v | gate of a packed GDP mixer in ONE launch. Every launch of these kernels has a fixed cost of
    about 11 us beside what it reads (the 422B's own clock, 23.12.: 1.37 TB/s and 11 us a matrix), and four of them read the same rows. Read when a graph is recorded."""
    return _ONE_OFF[0] is None and str(os.environ.get(ENV_ONE_START, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


class _Slabs:
    """What the one launch works in, one set a card and shape: ``flat`` = its results, one block behind the other as :func:`products` lays them; ``had`` = the transformed rows, a slab a
    projection; ``at[r]`` = where every column slice starts in ``flat`` at ``r`` rows. A model's mixers run one after the other on their stream and each reads its rows before the next
    writes, so all share it. 3.4 MiB at the 422B's shape, inside the plan's post for these kernels' buffers (``exl3_cuda.PLAN_BUNDLE_MIB``)."""

    __slots__ = ("flat", "had", "at")

    def __init__(self, dev: torch.device, k_in: int, tables: dict, rows: int):
        widths = tables["widths"]
        before = [sum(widths[:i]) for i in range(len(widths))]
        self.flat = torch.empty(rows * sum(widths), dtype=torch.float16, device=dev)
        self.had = torch.empty(len(widths) * rows * int(k_in), dtype=torch.float16, device=dev)
        base = int(self.flat.data_ptr())
        self.at = torch.tensor([[base + 2 * (r * before[i] + n0) for i, n0 in tables["tgt"]] for r in range(rows + 1)], dtype=torch.long, device=dev)


_SLABS: Dict[tuple, _Slabs] = {}


class X3In:
    """v100-1224: what a GDP mixer with packed projections reads in a decode step: ``heads`` = q, k, v, gate packed; ``tail`` = decay | beta as ONE weight in the model dtype (its
    two parameters are views of it), as in the MXFP8 mixer's ``MxCat``."""

    __slots__ = ("heads", "tail", "_module")

    def __init__(self, heads: Sequence[X3Weight], tail: torch.Tensor):
        self.heads, self.tail = tuple(heads), tail
        self._module: Any = None

    def _together(self) -> Optional[Tuple[Any, dict, _Slabs]]:
        """(the kernel module, this mixer's tables, the shared slabs) of the one launch, or None: switched off, not on a card, projections that do not cut into equal slices, or a
        recording that finds them not made yet (:meth:`prepare`; a table copied to the card while a graph is recorded would be replayed from freed host memory)."""
        from flliper.srt.layers.quantization import exl3 as q

        w = self.heads[0]
        if not (w.is_cuda and one_start_on() and q.bundle_on() and q.bundle_safe(w.device)):
            return None
        from flliper.srt.expfmt.kernel_impl import exl3_cuda

        ext = exl3_cuda.ext()
        if self._module is None or self._module.exl3_trellis_0 is not w.part("trellis"):
            m = types.SimpleNamespace(_exl3_in=int(w.shape[1]), _exl3_parts=tuple((int(h.shape[0]), h.bits, "mul1") for h in self.heads))
            for i, h in enumerate(self.heads):
                for part in SUFFIX:
                    setattr(m, f"exl3_{part}_{i}", h.part(part))
            self._module = m
        tables = q.bundle_tables(self._module, ext)
        if tables is None:
            return None
        key = (str(w.device), int(w.shape[1]), tables["widths"])
        slabs = _SLABS.get(key)
        if slabs is None:
            if q._capturing():
                return None
            slabs = _SLABS[key] = _Slabs(w.device, int(w.shape[1]), tables, q.BUNDLE_MAX_ROWS)
        return ext, tables, slabs

    def prepare(self) -> bool:
        """At load, outside a recording: this mixer's tables and the shared slabs. -> the one launch can run."""
        return self._together() is not None

    def rows(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """(q | k | v one behind the other, flat; the gate [M, H V]), fp16."""
        from flliper.srt.layers.quantization import exl3 as q

        m = int(x.shape[0])
        got = self._together() if 2 <= m <= q.BUNDLE_MAX_ROWS and x.dim() == 2 else None
        if got is None:
            buf, blocks = products(x, self.heads)
            return buf[: buf.numel() - blocks[-1].numel()], blocks[-1]
        ext, t, s = got
        k_in, n_src, hv = int(x.shape[1]), int(t["n_src"]), int(t["widths"][-1])
        if k_in != int(self.heads[0].shape[1]):
            raise Ml5Exl3Error(f"q | k | v | gate: rows of width {k_in} against projections of {[tuple(w.shape) for w in self.heads]}")
        a = (x if x.dtype == torch.float16 else x.to(torch.float16)).contiguous()
        ext.exl3_mgemm(a.view(1, m, k_in), t["tr"], t["carrier"].expand(len(t["tgt"]), m, t["width"]), t["su"], s.had[: n_src * m * k_in].view(n_src, m, k_in), t["sv"], None, None,
                       t["K"], -1, t["mcg"], t["mul1"], -1, -1, q.gemm_force_sms(a.device), 1, t["n_list"], s.at[m], t["strides"], t["srcs"], n_src)
        qkv, end = m * (sum(t["widths"]) - hv), m * sum(t["widths"])
        return s.flat[:qkv], s.flat[qkv:end].view(m, hv)


def _unpacked(x: torch.Tensor, w: X3Weight) -> torch.Tensor:
    """fp16 rows ``x`` [M, K] times the UNPACKED ``w``, float32: the weight as the prefill multiplies it, a few columns at a time."""
    from flliper.srt.expfmt.kernel_impl import exl3_cuda

    ext, k, n_out = exl3_cuda.ext(), int(w.shape[1]), int(w.shape[0])
    out, buf = [], torch.empty(k * ONE_START_COLS, dtype=torch.float16, device=x.device)
    for n0 in range(0, n_out, ONE_START_COLS):
        n = min(ONE_START_COLS, n_out - n0)
        part = buf[: k * n].view(k, n)
        ext.reconstruct_had_slice(part, w.part("trellis"), w.part("suh"), w.part("svh")[n0:], float(w.bits), False, True, n0)
        out.append(x.float() @ part.float())
    return torch.cat(out, 1)


@torch.no_grad()
def one_start_distances(xin: X3In, rows: int, seed: int = 1224) -> torch.Tensor:
    """[projection, (one launch, a launch each), (largest, rms)]: how far each way's rows lie from the unpacked product, in a row's rms, with a mixer's own weights."""
    w = xin.heads[0]
    x = torch.randn(rows, int(w.shape[1]), generator=torch.Generator(device="cpu").manual_seed(seed), dtype=torch.float32).to(w.device, torch.float16)
    got, gate = xin.rows(x)
    got, off, res = torch.cat((got, gate.reshape(-1))), 0, []
    for h, y in zip(xin.heads, products(x, xin.heads)[1]):                                     # (the slabs have been read)
        ref = _unpacked(x, h)
        rms = ref.pow(2).mean(-1, keepdim=True).sqrt()
        d = [(v.float() - ref).abs() / rms for v in (got[off: off + y.numel()].view_as(y), y)]
        off += y.numel()
        res.append(torch.stack([torch.stack((v.max(), v.pow(2).mean().sqrt())) for v in d]))
    return torch.stack(res).cpu()


def one_start_check(xin: X3In, rows: int = 8, seed: int = 1224) -> str:
    """The boot's look at the one launch with a mixer's own weights, at 4 and ``rows`` rows: no further from the unpacked product than a launch each is (ONE_START_TOL). Further off
    (or not finite): a launch each, named; the boot goes on. -> the line's text."""
    if not one_start_on() or xin._together() is None:
        return f"q | k | v | gate a launch each ({ENV_ONE_START}=0, or these projections do not run in one)"
    d = torch.stack([one_start_distances(xin, m, seed) for m in (min(4, rows), rows)])        # [row counts, projections, 2 ways, 2]
    f, add = ONE_START_TOL[0], torch.tensor(ONE_START_TOL[1:])
    ok = bool((d[:, :, 0] <= f * d[:, :, 1] + add).all())                                      # (a NaN is no <=)
    one, each = d[:, :, 0].flatten(0, 1).max(0).values.tolist(), d[:, :, 1].flatten(0, 1).max(0).values.tolist()
    txt = (f"q | k | v | gate, distance to the unpacked product in one launch / a launch each: largest {one[0]:.1e} / {each[0]:.1e}, rms {one[1]:.1e} / {each[1]:.1e} of a row's rms "
           f"(allowed {f} x + {ONE_START_TOL[1]:.0e} and {f} x + {ONE_START_TOL[2]:.0e})")
    if not ok:
        _ONE_OFF[0] = txt
    return txt


def linear(x: torch.Tensor, w: X3Weight, bias: Optional[torch.Tensor] = None, out_dtype: Optional[torch.dtype] = None) -> torch.Tensor:
    """``x @ W^T`` in ``x``'s dtype (module doc), or in ``out_dtype``."""
    out = x.dtype if out_dtype is None else out_dtype
    if int(x.shape[-1]) != int(w.shape[1]):
        raise Ml5Exl3Error(f"{w.name}: rows of width {int(x.shape[-1])} against a projection of {tuple(w.shape)}")
    if not w.is_cuda:
        y = torch.nn.functional.linear(x.float(), w.dequant().to(x.device)).to(out)
        return y if bias is None else y + bias
    from flliper.srt.expfmt.kernel_impl import exl3_cuda

    ext = exl3_cuda.ext()
    lead = x.shape[:-1]
    a = x.reshape(-1, x.shape[-1])
    a = (a if a.dtype == torch.float16 else a.to(torch.float16)).contiguous()
    rows, n_out = int(a.shape[0]), int(w.shape[0])
    fp32 = out == torch.float32                               # (the head: float32 logits straight from the kernel's sums)
    y = torch.empty((rows, n_out), dtype=torch.float32 if fp32 else torch.float16, device=a.device)
    if rows and not _few_rows(rows) and not fp32:
        _unpacked_gemm(a, w, y)
    elif rows:
        _gemm(ext, a, w, y)
    y = y.to(out).view(*lead, n_out)
    return y if bias is None else y + bias


class X3HeadMethod:
    """The ``quant_method`` the logits processor calls for a packed head: the kernel's float32 sums are the logits."""

    def apply(self, layer: Any, x: torch.Tensor, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
        return linear(x.float(), layer.weight, bias)
