# SPDX-License-Identifier: Apache-2.0
"""formhp_pdv100_handoff -- pd-v100 B1/B2 (21.12.2026): the hand-off PACKAGE of a request the V100 prefill group finished -- what rank 0
imports into its pools to decode the request.

ONE shared host block a stage and request (formhp_formstore.PinnedBlock in /dev/shm, the stage creates it, rank 0 attaches and pins it):
a 64-KiB JSON header (request, stage, positions, the fields with offsets / shapes / dtypes) and the fields' bytes, 64-B aligned
(formhp_formstore.record_layout). The fields, by name:
  gdp.<block>.S          float32 [H, V, K]          the GDP block's state after the request's last prompt row (the runtime pool's layout)
  gdp.<block>.conv       [C, kernel - 1] pool dtype the conv window (formhp_pdv100_block.state_for_pool)
  anchor.<pos>.<block>.S / .conv                    the state after position ``pos`` (an anchor cut: GDPMixer.extend_pool's track)
  index.<layer>          uint8 [T, row bytes]       the sparse-MQA layer's fp8 index rows of the prompt positions [first, first + T)
  kv.<layer>.k / .v      uint8 [T, 1, row bytes]    the K / V int8 rows -- ONLY when they are not in the shared host copy (variant S
                                                    writes them there directly; the package then names the layer in ``kv_in_host``)
  mtp.index / mtp.k / mtp.v                          the MTP head's own rows of the prompt (formhp_pdv100_block.mtp_prompt_rows)
  last.hidden            [1, D]                      stage 2: the target's final-normed hidden of the last prompt position (the first token
                                                    and the first draft step start from it)
The header's ``complete`` is written LAST; rank 0 takes a package only when it is set.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional, Tuple

import torch

MARK = "PDV100-HANDOFF"
HEADER = 64 << 10


def _fs():
    from flliper.srt.layers.moe import formhp_formstore as FS

    return FS


class HandoffError(RuntimeError):
    pass


def write_package(path: str, tensors: Dict[str, torch.Tensor], meta: Dict[str, Any]):
    """The package of ``tensors`` (any device) at ``path`` -> the PinnedBlock (the creator keeps it until rank 0 took the package)."""
    FS = _fs()
    fields, nbytes, _ = FS.record_layout({k: (tuple(int(s) for s in t.shape), t.dtype) for k, t in tensors.items()})
    total = HEADER + FS._align(nbytes)
    part = path + ".part"                                   # written under another name, renamed when complete: the importer never
    if os.path.exists(part):                                # sees a package that is still being written (device 21.12.: a
        os.unlink(part)                                     # reader opened the file before its header was there)
    blk = FS.PinnedBlock(total, part)
    at = {f["name"]: f for f in fields}
    for name, t in tensors.items():
        f = at[name]
        blk.t[HEADER + f["offset"]:HEADER + f["offset"] + f["nbytes"]].copy_(t.detach().contiguous().view(torch.uint8).reshape(-1).cpu())
    hdr = dict(meta, fields=fields, nbytes=int(nbytes), complete=False, magic=MARK)
    raw = json.dumps(hdr).encode()
    if len(raw) + 64 > HEADER:
        raise HandoffError(f"{MARK}: header of {len(raw)} B does not fit {HEADER} B")
    blk.view(0, len(raw))[:] = raw
    blk.view(len(raw), 1)[:] = b"\0"
    hdr["complete"] = True                                   # the same header with complete = true, written over it LAST
    raw2 = json.dumps(hdr).encode()
    blk.view(0, len(raw2))[:] = raw2
    blk.view(len(raw2), 1)[:] = b"\0"
    os.replace(part, path)
    blk.path = path                                          # the creator's close() unlinks the final name
    return blk


def read_header(blk) -> Dict[str, Any]:
    raw = bytes(blk.view(0, HEADER)).split(b"\0", 1)[0]
    try:
        hdr = json.loads(raw.decode())
    except Exception as exc:  # noqa: BLE001
        raise HandoffError(f"{MARK}: no readable header ({type(exc).__name__})") from exc
    if hdr.get("magic") != MARK:
        raise HandoffError(f"{MARK}: not a hand-off package")
    return hdr


def open_package(path: str) -> Tuple[Any, Dict[str, Any], Dict[str, torch.Tensor]]:
    """Rank 0's side: attach (and pin) the package -> (block, header, {name: tensor view of the shared bytes}). An incomplete package is
    named, never read."""
    FS = _fs()
    size = os.path.getsize(path)
    blk = FS.PinnedBlock.attach(path, size)
    hdr = read_header(blk)
    if not hdr.get("complete"):
        raise HandoffError(f"{MARK}: {path} is not complete")
    views: Dict[str, torch.Tensor] = {}
    for f in hdr["fields"]:
        a = HEADER + int(f["offset"])
        views[f["name"]] = blk.t[a:a + int(f["nbytes"])].view(getattr(torch, f["dtype"])).reshape(f["shape"])
    return blk, hdr, views


def _conv_geometry(shape_of) -> Tuple[int, int]:
    """(kernel - 1, channels) of a GDP block's conv window (formhp_pdv100_block.state_bytes' rule) from its parameters' shapes --
    ``shape_of(path)`` (a P stage's blocks hold placeholders between their runs: the shapes come from the stage's dense layout)."""
    chans = int(shape_of("mixer.wq")[0]) + int(shape_of("mixer.wk")[0]) + int(shape_of("mixer.wv")[0])
    return int(shape_of("mixer.q_conv1d")[1]) - 1, chans


def stage_shapes(stage, b: int):
    """``shape_of`` of block ``b`` of a PStage (its dense layout's fields)."""
    by = {f.path: f.shape for f in stage.lay[b].fields}
    return lambda path: by[path]


def snapshot_positions(bounds, cuts, i: int):
    """The positions of chunk ``i``'s anchor snapshots, in gdp_mixer's order: the chunk's cuts in [0, T] ascending (0 = the state before it)."""
    t_c = int(bounds[i + 1]) - int(bounds[i])
    return [int(bounds[i]) + c for c in sorted({int(c) for c in cuts.get(i, ()) if 0 <= int(c) <= t_c})]


def stage_tensors(job, stage, rows_layers, first: int, t_n: int, conv_dtype: torch.dtype, kv_in_host: bool,
                  mtp: Optional[Any] = None, mtp_layer: Optional[int] = None, last_hidden: Optional[torch.Tensor] = None
                  ) -> Dict[str, torch.Tensor]:
    """A finished StageJob -> the package's tensors: its GDP blocks' final states and anchor snapshots (pool form), its sparse-MQA layers'
    index rows (and K / V rows unless they live in the host copy) of positions [first, first + t_n), the MTP rows, the last hidden."""
    from flliper.srt import formhp_pdv100_block as B

    out: Dict[str, torch.Tensor] = {}
    for b, st in sorted(job.gdp.items()):
        width, chans = _conv_geometry(stage_shapes(stage, b))
        out[f"gdp.{b}.S"], out[f"gdp.{b}.conv"] = B.state_for_pool(st, conv_dtype, width, chans)
    for (i, b), snaps in sorted(job.snaps.items()):
        width, chans = _conv_geometry(stage_shapes(stage, b))
        pos = snapshot_positions(job.bounds, job.cuts, i)
        if len(pos) != len(snaps):
            raise HandoffError(f"{MARK}: chunk {i} block {b}: {len(snaps)} snapshots against {len(pos)} cut positions")
        for p_, sn in zip(pos, snaps):
            out[f"anchor.{p_}.{b}.S"], out[f"anchor.{p_}.{b}.conv"] = B.state_for_pool(sn, conv_dtype, width, chans)
    rows = job.rows
    for L in rows_layers:
        out[f"index.{L}"] = rows.ik[L][first:first + t_n]
        if not kv_in_host:
            out[f"kv.{L}.k"], out[f"kv.{L}.v"] = rows.k[L][first:first + t_n], rows.v[L][first:first + t_n]
    if mtp is not None:
        out["mtp.index"] = mtp.ik[mtp_layer][first:first + t_n]
        out["mtp.k"], out["mtp.v"] = mtp.k[mtp_layer][first:first + t_n], mtp.v[mtp_layer][first:first + t_n]
    if last_hidden is not None:
        out["last.hidden"] = last_hidden.reshape(1, -1)
    return out
