"""nemochonk-422b-1223: a V100's zero-copy share of the CPU tier (FORMHP-ZC, formhp_zc) -- all five cards compute experts out of host RAM in decode.

The board protocol is ``PeerZc``'s, unchanged (announced round, owner tables, READY word); what differs is the card: no Triton / fat-binary kernel has an sm_70
instance, and this card's gemv walks CONTIGUOUS fields. So a window is: ``zc_split`` (this card's distinct rows), ``zc_stage`` (those rows out of the mapped
shared arena into a small block of the arena's own fields), then ``formhp_v100_exl3.layer_call`` as for a resident expert. Eight launches a layer, captured.

A slow link is a number, not a special case: the activation measures the card's read rate of the arena and publishes it with its ``z`` -- the host's min-max plan
gives the x2 card a row only where that ends the layer earlier."""

from __future__ import annotations

import copy
import logging
import time
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import torch

from flliper.srt.layers.moe import formhp_peer_cold as PC
from flliper.srt.layers.moe import formhp_v100_exl3 as XK
from flliper.srt.layers.moe import formhp_zc as Z

logger = logging.getLogger(__name__)
ENV_Z = "FLLIPER_FORMHP_V100_ZC_ZMAX"
HOLD = "zc v100 stage"


class V100Zc:
    """Same surface as ``PeerZc`` where the peer graph / the serve loop touch it: ``layer`` / ``layer_bf16`` / ``apply_eager`` / ``activate`` / ``ready``."""

    fmt_path = True
    fold_ok = True            # the fp32 share goes into a bf16 partial in one op
    fold_why = "one add"

    def __init__(self, share: Any, x: Any, *, seat: int, max_rows: int, z_max: int = 4):
        from flliper.srt.expfmt.kernel_impl import exl3_arena as xa
        from flliper.srt.expfmt.kernel_impl.exl3_rows import row_layout

        self.share, self.x, self.seat, self.device = share, x, int(seat), x.dev
        if int(share.n_cards) <= PC.N_CARDS or not 0 <= self.seat < Z.ZC_OWNER_SEATS:
            raise Z.ZcUnavailable(f"seat {seat} on a board of {share.n_cards} cards has no owner code / control words for a V100's share")
        self.me = Z.owner_of_seat(self.seat)
        self.L, self.R, self.H, self.k = int(share.L), int(share.R), int(x.H), int(x.K)
        self.max_rows = min(int(max_rows), int(x.work_max.T))
        if int(max_rows) > int(x.work_max.T):
            raise Z.ZcUnavailable(f"decode windows of {max_rows} rows, the card's work area holds {x.work_max.T}")
        self.z_max = max(1, int(z_max))
        self.lib = x.lib
        base = self.lib.devptr(share.base_ptr())
        if not base:
            raise Z.ZcUnavailable("the shared arena is not mapped for this card (cudaHostGetDevicePointer refused: not page-locked?)")
        at = lambda a: base + int(a.ctypes.data) - int(share.base_ptr())   # noqa: E731
        self.p_ring, self.p_owner = at(share.zc_ring), at(share.zc_owner)
        sh = xa.boot_shards()
        self.src: Dict[int, Tuple[int, int, Tuple[int, ...], Tuple[int, int]]] = {}     # layer -> (row 0, pitch, field offsets, bit rates)
        for l, (start, n) in sorted(share.regions().items()):
            if not 0 <= l < self.L or not n:
                continue
            _g, _d, pitch, doff = share.geometry_of(l)
            bits = _bits(l)
            lay = row_layout(self.H, x.I, *bits, sh)
            self.src[l] = (base + int(start), int(pitch), tuple(lay[f][1] + (int(doff) if lay[f][0] == "down" else 0) for f in xa.FIELDS), bits)
        if not self.src:
            raise Z.ZcUnavailable("the shared arena's layout carries no region table: the rows' addresses cannot be planned before the capture")
        shapes = {b: xa.field_shapes(self.H, x.I, *b, sh) for b in {v[3] for v in self.src.values()}}
        size = lambda b, f: int(np.prod(shapes[b][f][0])) * torch.empty(0, dtype=shapes[b][f][1]).element_size()   # noqa: E731
        big = {f: max(size(b, f) for b in shapes) for f in xa.FIELDS}
        mib = (self.z_max * sum(big.values()) + self.max_rows * self.H * 4) / float(1 << 20)
        if self.device.type == "cuda":
            from flliper.srt import formhp_vram_ledger as vl

            if not vl.has_entry(vl.EXL3_ZC_ITEM):                                         # (the plan booked it)
                vl.hold(HOLD, mib)
        self.mib = mib
        raw = {f: torch.zeros(self.z_max * big[f], dtype=torch.uint8, device=self.device) for f in xa.FIELDS}
        self.fields = {b: {f: raw[f][: self.z_max * size(b, f)].view(shapes[b][f][1]).view((self.z_max,) + tuple(shapes[b][f][0])) for f in xa.FIELDS}
                       for b in shapes}                                                  # one block of bytes, a view per bit rate
        self.order = tuple(xa.FIELDS)
        self.geom = {b: XK.check_fields(v, self.H, x.I) for b, v in self.fields.items()}
        i32 = lambda n, v: torch.full((n,), v, dtype=torch.int32, device=self.device)   # noqa: E731
        self.lut = torch.cat([torch.arange(self.z_max, dtype=torch.int32, device=self.device), i32(1, -1)])
        self.ids, self.item_row, self.meta = i32(self.max_rows * self.k, self.z_max), i32(self.z_max, -1), torch.zeros((self.L, 4), dtype=torch.int32, device=self.device)
        self.work = copy.copy(x.work_max)                                               # the resident pass' buffers: it is over when the share starts ...
        self.work.out = torch.zeros_like(x.work_max.out)                                # ... but its result is the partial the share is added to
        self.round_t = torch.zeros(1, dtype=torch.int64, device=self.device)
        self.ready, self.failed = False, None  # type: Tuple[bool, Optional[str]]
        self.rows_mapped = self.last_rows = self.windows = 0
        self.gbps = 0.0

    # ---- one window (capturable) ------------------------------------------------------------------------------------------------------------------
    def _stage(self, layer: int) -> Dict[str, torch.Tensor]:
        src, pitch, off, b = self.src[layer]
        f = self.fields[b]
        self.lib.zc_stage(src, pitch, off, [f[n] for n in self.order], self.item_row, self.z_max)
        return f

    def share_of(self, layer: int, h: torch.Tensor, cpu_slots: torch.Tensor, w: torch.Tensor, round_t: torch.Tensor) -> Optional[torch.Tensor]:
        """fp32 [T, H] of this card's rows (None: the layer has no CPU row in this boot)."""
        l = int(layer)
        if l not in self.src:
            return None
        T = int(h.shape[0])
        cs = cpu_slots.to(torch.int32).contiguous()
        ids = self.ids[: T * self.k]
        self.lib.zc_split(cs, self.R, l, self.L, self.me, self.p_ring, round_t, self.p_owner, self.z_max, ids, self.item_row, self.meta[l])
        f = self._stage(l)
        b = self.src[l][3]
        return XK.layer_call(self.lib, self.work, f, self.lut, h.to(torch.bfloat16).contiguous(), ids.view(T, self.k), w.to(torch.float32).contiguous(),
                             self.x.codebook, self.geom[b])

    def layer(self, layer: int, h, cpu_slots, w, partial, round_t) -> None:
        out = self.share_of(layer, h, cpu_slots, w, round_t)
        if out is not None:
            partial.add_(out)

    layer_bf16 = layer

    def counted(self, layer: int, rows: int):
        """v100-1225 (FORMHP-ROUND-TALLY): what the layer that was computed last was handed, ``[rows, k]``, and the table those entries go through; None: the layer has no such row."""
        return None if int(layer) not in self.src else (self.ids[: rows * self.k].view(rows, self.k), self.lut)

    def apply_eager(self, layer: int, round_no: int, h, cpu_slots, w, partial):
        if not self.ready:
            return partial
        self.round_t.fill_(int(round_no))
        self.layer(layer, h, cpu_slots, w, partial, self.round_t)
        self.windows += 1
        return partial

    # ---- boot -------------------------------------------------------------------------------------------------------------------------------------
    def activate(self, sim=None) -> bool:
        """Once the host published the arena: the card's self-test, its read rate, READY. Idempotent; a failure is named once and final."""
        if self.ready or self.failed is not None:
            return self.ready
        sh = self.share
        if not getattr(sh, "active", False):
            return False
        word = lambda i: Z._seat_word(sh, self.seat, i)   # noqa: E731
        try:
            ok = sh.fmt_rows_ok()
            ok[[l for l in range(self.L) if l not in self.src]] = False
            self.rows_mapped = int(ok.sum())
            if not self.rows_mapped:
                raise Z.ZcUnavailable("no published row sits on the planned lattice")
            good, why = self.selftest(ok)
            if not good:
                raise Z.ZcUnavailable(f"card self-test FAILED: {why}")
            sh.zc_ctl[word(PC.ZC_SEAT_ROWS)] = self.rows_mapped
            sh.zc_ctl[word(PC.ZC_SEAT_ZMAX)] = self.z_max
            sh.zc_ctl[word(PC.ZC_SEAT_LINK)] = max(1, int(self.gbps * 1000.0))
            sh.zc_ctl[word(PC.ZC_SEAT_READY)] = Z.ZC_READY
            self.ready = True
            logger.info("%s V100 seat %d selftest=PASSED %s -> READY: %d rows mapped, <= %d a layer, link %.2f GB/s, %.0f MiB", Z.MARK, self.seat, why,
                        self.rows_mapped, self.z_max, self.gbps, self.mib)
        except Exception as exc:  # noqa: BLE001 -- named once: this card computes no CPU-tier expert, the door keeps them
            self.failed = f"{type(exc).__name__}: {exc}"[:300]
            logger.error("%s V100 seat %d OFF: %s -- the host never plans a CPU row for this card", Z.MARK, self.seat, self.failed)
        return self.ready

    def _sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def selftest(self, ok: np.ndarray, *, tokens: int = 3) -> Tuple[bool, str]:
        """A round of a private board on this card: the split against the reference, the share against the same rows copied by torch, the read rate."""
        from flliper.srt.expfmt.kernel_impl.exl3_rows import fields_of_rows

        l = int(np.argmax(ok.sum(1)))
        rows = [int(r) for r in np.nonzero(ok[l])[0]]
        mine = rows[:: max(1, len(rows) // self.z_max)][: self.z_max]
        T = min(int(tokens), self.max_rows)
        g = torch.Generator().manual_seed(1223)
        pool = mine + [r for r in rows if r not in mine][: self.k] + [-1] * self.k
        slots = torch.stack([torch.tensor(pool)[torch.randperm(len(pool), generator=g)[: self.k]] for _ in range(T)]).to(torch.int32)
        slots[0, 0] = mine[0]
        ring, owner = np.zeros(Z.ZC_RING, np.int64), np.zeros((2, self.L, self.R), np.int8)
        ring[3] = ((3 + 1) << 1) | 1
        owner[1, l, mine] = self.me
        owner[0, l, :] = self.me                                                          # a wrong table pick shows
        d = self.device
        r_d, o_d = torch.from_numpy(ring).to(d), torch.from_numpy(owner).to(d)
        x, w = (torch.randn(T, self.H, generator=g) * 0.5).to(torch.bfloat16).to(d), (torch.rand(T, self.k, generator=g) + 0.05).to(d)
        cs, rt = slots.to(d), torch.full((1,), 4, dtype=torch.int64, device=d)
        saved = (self.p_ring, self.p_owner)
        try:
            self.p_ring, self.p_owner = int(r_d.data_ptr()), int(o_d.data_ptr())
            none = float(self.share_of(l, x, cs, w, rt).abs().max())                       # round 4 was never announced
            n0 = self.meta[l].tolist()
            rt.fill_(3)
            got = self.share_of(l, x, cs, w, rt).clone()
            meta, items = self.meta[l].tolist(), self.item_row.tolist()
        finally:
            self.p_ring, self.p_owner = saved
        ref_s = Z.peer_split_reference(ring, owner, 3, l, slots.numpy(), self.me)
        want = sorted({int(v) for v in ref_s.reshape(-1) if v >= 0})
        if none != 0.0 or n0[2] != 0:
            return False, "a round that was never announced gave this card rows"
        if sorted(i for i in items if i >= 0) != want or meta[:3] != [len(want), 0, int((ref_s >= 0).sum())]:
            return False, f"the split's items {items} meta {meta} differ from the owner table's rows {want}"
        views = [self.share.expert_view(l, r) for r in want]
        b = self.src[l][3]
        f = fields_of_rows(torch.stack([v.gu for v in views]).to(d), torch.stack([v.down for v in views]).to(d), self.H, self.x.I, *b)
        pos = {r: i for i, r in enumerate(want)}
        ids = torch.tensor([[pos.get(int(v), len(want)) for v in row] for row in ref_s], dtype=torch.int32, device=d)
        lut = torch.tensor(list(range(len(want))) + [-1], dtype=torch.int32, device=d)
        ref = XK.layer_call(self.lib, self.work, f, lut, x, ids, w.contiguous(), self.x.codebook, XK.check_fields(f, self.H, self.x.I))
        rel = float((got - ref).abs().max() / ref.abs().max().clamp_min(1e-30))
        if not rel <= Z.FMT_TOL:
            return False, f"layer {l} rows {want}: mapped against copied rows max_rel {rel:.2e}"
        # the read rate: full stages, on this card's own link (other cards may read at the same time: that is the rate it will get)
        self.item_row.copy_(torch.tensor((rows * self.z_max)[: self.z_max], dtype=torch.int32))
        self._sync()
        nb = self.z_max * sum(int(t[0].numel()) * t.element_size() for t in self.fields[b].values())
        best = float("inf")
        for _ in range(3):
            t0 = time.perf_counter()
            self._stage(l)
            self._sync()
            best = min(best, time.perf_counter() - t0)
        self.gbps = nb / best / 1e9
        self.item_row.fill_(-1)
        return True, f"layer {l} rows {want} x {T} tokens max_rel {rel:.1e}"


def _bits(layer: int) -> Tuple[int, int]:
    from flliper.srt.expfmt.formats.exl3 import layer_bits

    return tuple(layer_bits(int(layer)))  # type: ignore[return-value]


def attach(peer: Any, experts: Any) -> Optional[V100Zc]:
    """formhp_construct (a V100 rank, before its graph capture). None = off, named: the host never plans a CPU row for this card."""
    ex = peer.exchange
    g = ex.geometry
    seat = int(g.seat_of(ex.rank))
    why = None
    x = experts if hasattr(experts, "work_max") else getattr(experts, "lib", None)          # the rank's tier wrapper holds the card's library
    if not Z._env_on("FLLIPER_FORMHP_ZC", True) or not Z._env_on("FLLIPER_FORMHP_ZC_PEERS", True) or not Z.peers_enabled(True):
        why = "zc_peers_switch_0"
    elif Z.get_share() is None:
        why = "no_shared_board"
    elif getattr(x, "fmt", "") != "exl3" or not hasattr(x, "work_max"):
        why = "card_profile_1cat"                                                          # another format's V100 library
    if why is None:
        try:
            pz = V100Zc(Z.get_share(), x, seat=seat, max_rows=int(g.max_decode_rows), z_max=Z._env_int(ENV_Z, 4))
        except Exception as exc:  # noqa: BLE001 -- named
            logger.error("%s V100 seat %d off: %s: %s -- the host never plans a CPU row for this card", Z.MARK, seat, type(exc).__name__, exc)
            why = "attach_failed:" + type(exc).__name__
    if why is not None:
        logger.info("%s V100 seat %d: no share (%s)", Z.MARK, seat, why)
        Z._note_peer_early("off:" + why, no_board=Z.get_share() is None)
        return None
    peer.zc = pz
    Z._note_peer_early("attached")
    logger.info("%s V100 seat %d attached: %d layers, <= %d rows a layer staged, %.0f MiB; activates once the host published the shared arena", Z.MARK, seat,
                len(pz.src), pz.z_max, pz.mib)
    return pz
