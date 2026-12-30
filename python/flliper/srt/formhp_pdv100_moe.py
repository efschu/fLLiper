# SPDX-License-Identifier: Apache-2.0
"""formhp_pdv100_moe -- pd-v100 (21.12.2026): the routed experts of a prefill chunk on a V100 as fp16 GEMMs of cuBLAS (W4A16,
MXFP4 weights x 16-bit activations).

Why (device 21.12., karte/pdv100/out_1221_091147): the 1Cat TurboMind stage loop (one start per expert) computes a whole MoE block of
512 experts for a 32k chunk in 743 ms = 5.6 TFLOPS -- 85 % of a block's time on the V100; the card's fp16 GEMMs run at 76-91 TFLOPS. Main:
"MXFP4 exakt -> fp16 entpacken + gruppiertes cuBLAS je Expertengruppe nach Zeilenzahl sortiert ... Ziel >= 40 TFLOPS bei 32k".

THE WAY: the lanes (token x top-k) sorted by expert; the experts that hold lanes sorted by their lane count, taken ``group`` at a time; per
group the experts' weights decoded EXACTLY to fp16 (code x 2^(e - 127): an e2m1 value times a power of two, the same values the TurboMind
kernel forms in its registers), the group's lanes padded to its longest expert (sorted counts: the padding stays small), ``torch.bmm`` (cuBLAS
strided batched, fp32 accumulation), the model's activation (``clamped_relu2`` with its rounding point in the activation dtype), ``torch.bmm``,
the weighted sum in fp32 by token. The decode is formhp_pdv100_kern.mxfp4_unpack (the sm_70 kernel; its torch reference off the card).

Inputs: the block's experts in the checkpoint form (``w1`` [E, I, H/2] u8 + ``s1`` [E, I, H/32] e8m0, ``w2`` [E, H, I/2] + ``s2`` [E, H, I/32]) --
the streamed slot of a store in that form, or the model's own parameters (``LatentShortcutMoE.experts_w*``).

THE MoE WAY SINCE 21.12. (main):
:func:`routed_tm` -- the block's experts in the TurboMind form of the host store
(class:`TmBlock` = the streamed slot), ONE start per stage over all 512 experts (line v100's
formhp_v100_tm_grouped, after its load check; else 1Cat's loop, by name). Device 21.12. (karte/pdv100/out_1221_093156, both cards):
a 512-expert block at 32k rows 120 ms = 34.3 TFLOPS against this module's bmm 191 ms = 21.6 and 1Cat's loop 361 ms = 11.4.
The conversion checkpoint -> TM form is formhp_v100_experts_tm's own (``Mxfp4Spec.admit`` / ``to_kernel``, 1Cat's ``nvfp4_sm70_prepare``): a dead
unit's scale below the fp16 range is held as an exact 0 (e17); an expert the spec refuses (a LIVE unit with such a scale: one in Mistral
Large 5, line v100 20.12.) is computed beside the stages with its weights decoded exactly in fp32 -- never a rounded scale.
"""
from __future__ import annotations

import dataclasses
import types
from typing import Callable, Dict, Optional, Tuple

import torch
import torch.nn.functional as F

MARK = "PDV100-MOE"
#: formhp_v100_experts_tm.Mxfp4Spec: the stage kind and its scale group (the 32-group's e8m0 scale twice, fp16)
TM_KIND = "mxfp4"
TM_GROUP = 16


def expert_tensors(moe) -> Dict[str, torch.Tensor]:
    """The block's experts in the checkpoint form from the model's module (what a streamed slot holds the same way)."""
    return {"w1": moe.experts_w1_packed, "s1": moe.experts_w1_scale, "w2": moe.experts_w2_packed, "s2": moe.experts_w2_scale}


def routed_bmm(latent: torch.Tensor, ids: torch.Tensor, w: torch.Tensor, experts: Dict[str, torch.Tensor], clamp: float, group: int = 32,
               unpack: Optional[Callable[..., torch.Tensor]] = None, act: Optional[Callable[..., torch.Tensor]] = None) -> torch.Tensor:
    """sum_e w_e W2_e act(W1_e latent) for every token's top-k -> float32 [S, latent]. ``latent`` [S, H] fp16, ``ids`` [S, K], ``w`` [S, K]."""
    from flliper.srt import formhp_pdv100_kern as K

    unpack = unpack or K.mxfp4_unpack
    if act is None:
        from flliper.srt.models.mistral_large_5 import clamped_relu2

        def act(x):
            return clamped_relu2(x, float(clamp), True)
    dev = latent.device
    s_n, k_n = int(ids.shape[0]), int(ids.shape[1])
    n_exp = int(experts["w1"].shape[0])
    h_n = int(latent.shape[1])
    out = torch.zeros(s_n, h_n, dtype=torch.float32, device=dev)
    if s_n == 0:
        return out
    flat = ids.reshape(-1).to(torch.int64)
    skey, sidx = torch.sort(flat, stable=True)
    counts = torch.bincount(skey, minlength=n_exp)
    starts = torch.zeros(n_exp + 1, dtype=torch.int64, device=dev)
    starts[1:] = torch.cumsum(counts, 0)
    tok_of_lane = sidx // k_n                                     # lane (sorted) -> its token
    w_of_lane = w.reshape(-1).index_select(0, sidx).float()
    cnt = counts.tolist()                                         # ONE host read a block (a prefill chunk, never a captured pass)
    st = starts.tolist()
    order = sorted((e for e in range(n_exp) if cnt[e] > 0), key=lambda e: -cnt[e])
    for g0 in range(0, len(order), int(group)):
        es = order[g0:g0 + int(group)]
        g = len(es)
        m = cnt[es[0]]                                            # the group's longest (sorted descending)
        sel = torch.tensor(es, dtype=torch.int64, device=dev)
        w1 = unpack(experts["w1"].index_select(0, sel).contiguous(), experts["s1"].index_select(0, sel).contiguous())   # [g, I, H]
        w2 = unpack(experts["w2"].index_select(0, sel).contiguous(), experts["s2"].index_select(0, sel).contiguous())   # [g, H, I]
        lane = torch.full((g, m), -1, dtype=torch.int64, device=dev)
        for j, e in enumerate(es):
            lane[j, :cnt[e]] = torch.arange(st[e], st[e] + cnt[e], dtype=torch.int64, device=dev)
        valid = lane >= 0
        x = torch.zeros(g, m, h_n, dtype=latent.dtype, device=dev)
        lv = lane[valid]
        x[valid] = latent.index_select(0, tok_of_lane.index_select(0, lv))
        y = act(torch.bmm(x, w1.transpose(1, 2)))
        y = torch.bmm(y, w2.transpose(1, 2))
        out.index_add_(0, tok_of_lane.index_select(0, lv), y[valid].float() * w_of_lane.index_select(0, lv)[:, None])
    return out


# ---------------------------------------------------------------------------------------------------------------------------------------
# the TurboMind way
# ---------------------------------------------------------------------------------------------------------------------------------------
def _tm():
    from flliper.srt.layers.moe import formhp_v100_experts_tm as TM

    return TM


def mx_spec(H: int, I: int):
    """formhp_v100_experts_tm.Mxfp4Spec of the one-matrix kind (Mistral Large 5: ``w1`` = up_proj [I, H], ``w2`` = down_proj [H, I]) without
    a checkpoint probe -- the P store converts records it already holds; ``admit`` / ``to_kernel`` / ``from_kernel`` are the spec's own."""
    TM = _tm()
    spec = TM.Mxfp4Spec.__new__(TM.Mxfp4Spec)
    spec.ckpt, spec.H, spec.I = None, int(H), int(I)
    spec.convention, spec.gated, spec.proj, spec.subs = "ml5", False, TM.PROJ_ONE, ()
    return spec


@dataclasses.dataclass
class TmBlock:
    """One MoE block's routed experts in the TurboMind form, as the streamed slot holds them: per stage the prepared codes and scales of
    every expert ([E, ...], views into the slot), the strided pointer tables over them (1Cat's ``awq_moe_build_strided_ptrs``: made ONCE
    per slot -- a block streamed into the slot later lands at the same addresses), group g -> slot g. ``side``: the experts the spec
    refuses, exactly decoded in fp32 (``w1`` [I, H], ``w2`` [H, I]); ``refused`` bool [E] on the device (None: no such expert)."""
    w13: torch.Tensor
    s13: torch.Tensor
    w2: torch.Tensor
    s2: torch.Tensor
    p13: Tuple[torch.Tensor, torch.Tensor]
    p2: Tuple[torch.Tensor, torch.Tensor]
    ids: torch.Tensor
    H: int
    I: int
    side: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = dataclasses.field(default_factory=dict)
    refused: Optional[torch.Tensor] = None

    @property
    def n_exp(self) -> int:
        return int(self.w13.shape[0])


class _KeepArgs:
    """1Cat's ops with ``build_ptrs`` keeping its weight / scale tensors alive (``kept``): pointer tables must never outlive what they point into."""

    def __init__(self, ops) -> None:
        self._ops = ops
        self.kept: list = []

    def build_ptrs(self, w, s, k_ld, q_ld, n):
        self.kept.append((w, s))
        return self._ops.build_ptrs(w, s, k_ld, q_ld, n)

    def __getattr__(self, name):
        return getattr(self._ops, name)


class TmStage:
    """The TurboMind ops of a P worker: 1Cat's ops (``formhp_v100_experts_tm.TmOps``, or the CPU tests' emulation of their contract), the stage
    geometry measured from ONE prepare per stage shape, and the stage itself -- line v100's grouped call (ONE start over all groups) when it
    passed line v100's own load checks, else 1Cat's loop, by name (``note``)."""

    def __init__(self, ops, H: int, I: int, device, grouped=None, log: Optional[Callable[[str], None]] = None) -> None:
        TM = _tm()
        self.ops, self.H, self.I, self.dev = ops, int(H), int(I), torch.device(device)
        self.log = log or (lambda _m: None)
        self.spec = mx_spec(H, I)
        # the instance line v100's checks read (formhp_v100_experts_tm.V100ExpertsTm: _probe_shapes / _stage_selfcheck / _grouped_selfcheck).
        # Their checks call ``ops.build_ptrs(torch.stack(ws), torch.stack(ss), ...)``: the stacked weights are temporaries, the pointer tables
        # point INTO them -- freed before the stage runs, the allocator may hand their bytes to the check's own x / out (device 21.12.:
        # "computes wrong ... rel 1" on v100b after a routed_bmm, rel 3.6e3 at 64 rows a group; with the stacks kept alive rel 2.1e-4 on both cards,
        # every case). :class:`_KeepArgs` keeps every build_ptrs input alive for the checks' duration (line v100's file untouched, told).
        self._ns = types.SimpleNamespace(spec=self.spec, dev=self.dev, ops=_KeepArgs(ops), group=TM_GROUP, H=self.H, I=self.I, n1=self.I,
                                         fmt="mxfp4", probe=None)
        self._ns.probe = TM.V100ExpertsTm._probe_shapes(self._ns)
        self.probe = self._ns.probe
        self.meta = {k: v["meta"] for k, v in self._ns.probe.items()}
        checked = TM.V100ExpertsTm._stage_selfcheck(self._ns)
        self._grouped = None
        self.note = f"loop (1Cat's op, one start per expert); {checked}"
        if grouped is not None:
            try:
                if isinstance(grouped, str):
                    from flliper.srt.layers.moe import formhp_v100_tm_grouped as TG

                    grouped = TG.open_grouped(self.log)
                gnote = TM.V100ExpertsTm._grouped_selfcheck(self._ns, grouped)
                self._grouped = grouped
                self.note = f"grouped ({getattr(grouped, 'name', '?')}); {checked}; {gnote}"
            except Exception as exc:  # noqa: BLE001 -- a build / symbol / check failure keeps the loop: slower, never wrong
                self.note = f"FALLBACK loop (1Cat's op): grouped {type(exc).__name__}: {str(exc).splitlines()[0][:200] if str(exc) else ''}; {checked}"
        self._ns.ops.kept.clear()
        self.log(f"{MARK} TM stage {self.note}")

    @property
    def grouped(self) -> bool:
        return self._grouped is not None

    def __call__(self, kind: str, out, x, offs, ids, pw, ps, c: int, k: int, n: int, group: int) -> None:
        if self._grouped is not None:
            self._grouped.stage(kind, out, x, offs, ids, pw, ps, c, k, n, group)
        else:
            self.ops.stage(kind, out, x, offs, ids, pw, ps, c, k, n, group)


def open_tm(H: int, I: int, device, log: Optional[Callable[[str], None]] = None) -> TmStage:
    """The P worker's stage on its V100: 1Cat's ops loaded (``formhp_v100_experts_tm.TmOps``), the grouped call tried."""
    return TmStage(_tm().TmOps(), H, I, device, grouped="auto", log=log)


def tm_expert(stage: TmStage, rec: Dict[str, Tuple[torch.Tensor, torch.Tensor]]) -> Optional[Dict[str, torch.Tensor]]:
    """ONE expert's raw record ``{"up_proj": (w1, s1), "down_proj": (w2, s2)}`` (checkpoint form) -> its TurboMind tensors ``w13 / s13 / w2 / s2``
    on the stage's device, plus ``flags`` bool [4] = line v100's permutation checks of the prepared bytes (``Mxfp4Spec.checks``: the nibbles
    and the scales after prepare are the checkpoint's; True = failed). None = the spec refuses the expert (``admit`` / ``to_kernel``)."""
    TM = _tm()
    spec, dev = stage.spec, stage.dev
    rec = {p: (w.to(dev), sc.to(dev)) for p, (w, sc) in rec.items()}
    try:
        low = spec.admit(rec)
        k1 = spec.to_kernel("up_proj", *rec["up_proj"], low.get("up_proj"))
        k2 = spec.to_kernel("down_proj", *rec["down_proj"], low.get("down_proj"))
    except TM.V100ExpertsError:
        return None
    out: Dict[str, torch.Tensor] = {}
    flags = []
    for key, (codes, sc) in (("13", k1), ("2", k2)):
        r = stage.ops.prepare(TM_KIND, codes, sc, TM_GROUP)
        out["w" + key], out["s" + key] = r[0], r[1]
        flags.append(spec.checks(codes, sc, r[0], r[1]).reshape(-1).to(torch.bool))
    out["flags"] = torch.cat(flags)
    return out


def side_weights(experts: Dict[str, torch.Tensor], ids, device) -> Dict[int, Tuple[torch.Tensor, torch.Tensor]]:
    """The experts ``ids`` decoded EXACTLY in fp32 (the model's ``mxfp4_decode``): the side path of the experts the TM form cannot hold."""
    from flliper.srt.models.mistral_large_5 import mxfp4_decode   # only for such an expert (the lean V100 env lacks the model's imports)

    return {int(e): (mxfp4_decode(experts["w1"][int(e)], experts["s1"][int(e)], torch.float32).to(device),
                     mxfp4_decode(experts["w2"][int(e)], experts["s2"][int(e)], torch.float32).to(device)) for e in ids}


def tm_block_from_raw(stage: TmStage, experts: Dict[str, torch.Tensor]) -> TmBlock:
    """A block's experts in the checkpoint form -> the TurboMind form on the stage's device (:func:`tm_expert` an expert: line v100's spec, 1Cat's
    prepare). An expert the spec refuses keeps zero codes in the slot (no lane reaches them) and goes to the fp32 side path. The P store's
    builder (formhp_pdv100_store) writes the same bytes into its file; this form is the tests' and the bench's."""
    ops, dev = stage.ops, stage.dev
    n_exp = int(experts["w1"].shape[0])
    parts: Dict[str, list] = {"w13": [], "s13": [], "w2": [], "s2": []}
    refused_ids = []
    zero = None
    for e in range(n_exp):
        t = tm_expert(stage, {"up_proj": (experts["w1"][e], experts["s1"][e]), "down_proj": (experts["w2"][e], experts["s2"][e])})
        if t is None:
            refused_ids.append(e)
            if zero is None:
                zero = {}
                for key, (k, n) in (("13", (stage.H, stage.I)), ("2", (stage.I, stage.H))):
                    r = ops.prepare(TM_KIND, torch.zeros(k, n, dtype=torch.uint8, device=dev),
                                    torch.ones(k // TM_GROUP, n, dtype=torch.float16, device=dev), TM_GROUP)
                    zero["w" + key], zero["s" + key] = r[0], r[1]
            t = zero
        elif bool(t["flags"].any()):
            raise _tm().V100ExpertsError(f"expert {e}: the prepared bytes are no permutation of the checkpoint's (line v100's check)")
        for name in parts:
            parts[name].append(t[name])
    w13, s13, w2, s2 = (torch.stack(parts[n]) for n in ("w13", "s13", "w2", "s2"))
    m13, m2 = stage.meta["13"], stage.meta["2"]
    p13 = tuple(ops.build_ptrs(w13, s13, m13[0], m13[1], n_exp))
    p2 = tuple(ops.build_ptrs(w2, s2, m2[0], m2[1], n_exp))
    side = side_weights(experts, refused_ids, dev) if refused_ids else {}
    return TmBlock(w13, s13, w2, s2, p13, p2, torch.arange(n_exp, dtype=torch.int32, device=dev), stage.H, stage.I, side,
                   refused_mask(n_exp, refused_ids, dev))


def refused_mask(n_exp: int, ids, device) -> Optional[torch.Tensor]:
    ids = [int(e) for e in ids]
    if not ids:
        return None
    m = torch.zeros(int(n_exp), dtype=torch.bool, device=device)
    m[ids] = True
    return m


def routed_tm(latent: torch.Tensor, ids: torch.Tensor, w: torch.Tensor, blk: TmBlock, act: Callable[[torch.Tensor], torch.Tensor],
              stage: Callable[..., None], slab: Optional[int] = None, act_rows: int = 32768) -> torch.Tensor:
    """sum_e w_e W2_e act(W1_e latent) for every token's top-k -> float32 [S, latent], on the TurboMind stages over ``blk``. ``slab`` = tokens a
    pass (the stages' temporaries scale with it: a 32k pass holds ~4 GB); None = the whole chunk."""
    s_n = int(ids.shape[0])
    out = torch.zeros(s_n, blk.H, dtype=torch.float32, device=latent.device)
    step = int(slab) if slab else max(s_n, 1)
    for a in range(0, s_n, step):
        b = min(s_n, a + step)
        _routed_tm_pass(latent[a:b], ids[a:b], w[a:b], blk, act, stage, act_rows, out[a:b])
    return out


def _routed_tm_pass(latent, ids, w, blk: TmBlock, act, stage, act_rows: int, out: torch.Tensor) -> None:
    dev = latent.device
    s_n, k_n = (int(x) for x in ids.shape)
    if s_n == 0:
        return
    n_exp, H, I = blk.n_exp, blk.H, blk.I
    R = s_n * k_n
    flat = ids.reshape(-1).to(torch.int64)
    # the lanes (token-major) sorted by expert; a refused expert's lanes behind every group (key n_exp), computed beside the stages
    key = flat if blk.refused is None else torch.where(blk.refused.index_select(0, flat), torch.full_like(flat, n_exp), flat)
    skey, sidx = torch.sort(key, stable=True)
    offs = torch.searchsorted(skey, torch.arange(n_exp + 1, dtype=skey.dtype, device=dev)).to(torch.int32)
    nv = R if blk.refused is None else int(offs[n_exp])          # one host read a pass, only for a block with a refused expert
    lat16 = latent.to(torch.float16)
    if nv:
        xs = lat16.index_select(0, sidx[:nv] // k_n)
        gu = torch.empty(nv, I, dtype=torch.float16, device=dev)    # every row lies in a group: the stage writes all of them
        stage(TM_KIND, gu, xs, offs, blk.ids, blk.p13[0], blk.p13[1], n_exp, H, I, TM_GROUP)
        del xs                                                      # y only now: xs and y never live beside gu together
        y = torch.empty(R, H, dtype=torch.float16, device=dev)
        for r0 in range(0, nv, int(act_rows)):                     # the activation back into gu, a bounded temporary at a time
            r1 = min(nv, r0 + int(act_rows))
            gu[r0:r1] = act(gu[r0:r1])
        stage(TM_KIND, y[:nv], gu, offs, blk.ids, blk.p2[0], blk.p2[1], n_exp, I, H, TM_GROUP)
        del gu
    else:
        y = torch.empty(R, H, dtype=torch.float16, device=dev)
    if nv < R:
        lanes = sidx[nv:]
        exp_of = flat.index_select(0, lanes)
        for e in torch.unique(exp_of).tolist():
            sel = torch.nonzero(exp_of == e).flatten()
            w1, w2 = blk.side[int(e)]
            h = F.linear(lat16.index_select(0, lanes.index_select(0, sel) // k_n).float(), w1).to(torch.float16)
            y.index_copy_(0, sel + nv, F.linear(act(h).float(), w2).to(torch.float16))
    inv = torch.empty(R, dtype=torch.int64, device=dev)
    inv.scatter_(0, sidx, torch.arange(R, dtype=torch.int64, device=dev))
    inv = inv.view(s_n, k_n)
    wf = w.float()
    for k in range(k_n):                                             # the weighted sum in fp32, k = 0 .. K-1 in order: deterministic
        out.add_(y.index_select(0, inv[:, k]).float() * wf[:, k:k + 1])
