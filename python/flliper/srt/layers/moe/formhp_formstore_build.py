# SPDX-License-Identifier: Apache-2.0
"""formhp_formstore_build -- builds the 1Cat FORM FILE of a checkpoint ONCE, on a V100 (formhp-formstore-1117, variant ii).

Every expert of every layer is written by the SAME code a LAND from the checkpoint runs (``V100Ingest._write_slot`` + check (c)
``_check_slot``) into a small arena-shaped buffer on the card, then copied out as one record of the form file
(``formhp_formstore``: header, crc table, records). An expert whose check (c) fails is named in the header's ``bad`` list and never served
from the file (the serving card converts it the old way). Run under ``nvv`` on a free V100 (no server):

    nvv env PYTHONPATH=<tree>/python <v100env>/bin/python -m flliper.srt.layers.moe.formhp_formstore_build <ckpt> [--device 0] [--out PATH] [--layers 0-47]

The file goes to ``<ckpt>/.formcache/1cat-nvfp4-i<interleaved>-v1.bin`` by default (inside the model directory the container mounts).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zlib
from typing import List, Optional, Sequence

import torch

from flliper.srt.layers.moe import formhp_arena_1cat as A
from flliper.srt.layers.moe import formhp_formstore as FS
from flliper.srt.layers.moe import formhp_v100_experts as X

GROUP = 32


def onecat_tag(interleaved: bool) -> str:
    return f"i{int(bool(interleaved))}"


def _n_layers(ckpt: str) -> int:
    with open(os.path.join(ckpt, "config.json")) as f:
        cfg = json.load(f)
    for c in (cfg, cfg.get("text_config", {}) or {}):
        if "num_hidden_layers" in c:
            return int(c["num_hidden_layers"])
    raise FS.FormStoreError(f"{ckpt}/config.json names no num_hidden_layers")


def build(ckpt: str, device: str = "cuda:0", out: Optional[str] = None, layers: Optional[Sequence[int]] = None, log=print) -> str:
    """Every expert is LANDED into a real arena slot by ``V100Ingest.ingest_native`` (the write + check (c) of a LAND from the checkpoint, one host
    sync each), its slot's bytes copied out as the record, the slot released again -- the record IS what a LAND writes."""
    dev = torch.device(device)
    torch.cuda.set_device(dev)
    L_all = _n_layers(ckpt)
    todo = list(layers) if layers is not None else list(range(L_all))
    lib = X.make_experts(ckpt, {int(L): [0, 1, 2, 3] for L in todo}, dev, spare=GROUP, log=lambda s: None)
    ing = A.V100Ingest(lib, log=lambda s: None)
    if not ing.form_supported():
        raise FS.FormStoreError("the grouped arena form has no 1Cat record: no 1Cat form file")
    ing.warm()
    for L in todo:
        for e in list(ing.holds(int(L))):
            ing.release(int(L), int(e))
    torch.cuda.synchronize(dev)
    fields = ing.form_fields()
    table, rec_bytes, stride = FS.record_layout(fields)
    geo = ing.form_geometry()
    E = int(ing.E)
    path = out or FS.default_path(ckpt, FS.FORM_ONECAT, onecat_tag(geo["interleaved"]))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    hdr = FS.make_header(FS.FORM_ONECAT, geo, table, rec_bytes, stride, L_all, E, FS.checkpoint_fingerprint(ckpt))
    size = int(hdr["data_off"]) + L_all * E * stride
    tmp = path + ".part"
    fd = os.open(tmp, os.O_RDWR | os.O_CREAT, 0o644)
    os.ftruncate(fd, size)
    FS.write_header(fd, hdr)
    crc = [0] * (L_all * E)
    bad: List[List[int]] = []
    nsh = int(ing.X.NSH)
    host = FS.PinnedBlock(GROUP * stride)
    order = list(ing.FORM_FIELD_ORDER)
    offs = {f["name"]: (f["offset"], f["nbytes"]) for f in table}
    t_all = time.perf_counter()
    log(f"[formstore-build] {path}: {len(todo)} layers x {E} experts, record {rec_bytes} B stride {stride}, file {size / 1e9:.1f} GB, geometry {geo}")
    for L in todo:
        L = int(L)
        t0 = time.perf_counter()
        raw = X.load_layer_raw(ckpt, L, list(range(E)))
        t_read = time.perf_counter() - t0
        for g0 in range(0, E, GROUP):
            es = list(range(g0, min(E, g0 + GROUP)))
            landed = []
            for i, e in enumerate(es):
                try:
                    slot = ing.ingest_native(L, e, raw[e])
                except A.V100IngestError as exc:
                    bad.append([L, e])
                    log(f"[formstore-build] layer {L} expert {e}: check (c) refused -> bad record ({str(exc)[:140]})")
                    continue
                v = lib.view(L)
                for k in order:
                    o, nb = offs[k]
                    host.t[i * stride + o: i * stride + o + nb].copy_(v[k][slot * nsh:(slot + 1) * nsh].contiguous().view(torch.uint8).reshape(-1))
                landed.append((i, e))
            torch.cuda.synchronize(dev)
            for i, e in landed:
                mv = host.view(i * stride, stride)
                crc[L * E + e] = zlib.crc32(mv[:rec_bytes]) & 0xFFFFFFFF
                os.pwrite(fd, mv, int(hdr["data_off"]) + (L * E + e) * stride)
                ing.release(L, e)
            torch.cuda.synchronize(dev)
        del raw
        log(f"[formstore-build] layer {L}: {E} experts in {time.perf_counter() - t0:.1f}s (checkpoint read {t_read:.1f}s), bad so far {len(bad)}")
    import array

    os.pwrite(fd, array.array("I", crc).tobytes(), int(hdr["crc_off"]))
    hdr["bad"] = bad
    hdr["complete"] = sorted(todo) == list(range(L_all))
    hdr["build_s"] = round(time.perf_counter() - t_all, 1)
    FS.write_header(fd, hdr)
    os.fsync(fd)
    os.close(fd)
    os.replace(tmp, path)
    log(f"[formstore-build] DONE {path}: {len(todo)} layers in {hdr['build_s']}s, bad records {len(bad)} {bad[:8]}, complete={hdr['complete']}")
    return path


def marlin_codec_and_fields(H: int = 2560, I: int = 640):
    """(the host's swap codec of one NVFP4 expert, the Marlin form file's record table) -- a record IS one mailbox payload (``MarlinPayloadCodec`` layout)."""
    codec = A.marlin_codec(H, I)
    table, rb, stride = FS.record_layout({"payload": ((int(codec.nbytes),), torch.uint8)})
    return codec, table, rb, stride


def marlin_geometry(codec) -> dict:
    return {"payload_bytes": int(codec.nbytes), "fields": [list(map(str, d)) for d in codec.describe()]}


def build_marlin(ckpt: str, device: str = "cuda:0", out: Optional[str] = None, layers: Optional[Sequence[int]] = None, verify_cpu: int = 8, log=print) -> str:
    """The MARLIN form file: per layer the host's own construction (``CheckpointExpertSource`` -> ``native_block`` -> ``nvfp4_expert_layouts.native_to_marlin``,
    the code that builds the 5090 / 3080 arenas at the boot), computed on ``device`` (a GPU: no host CPU work), each expert packed by the host's swap codec
    into the record = the mailbox payload the 5090 would stage for it. ``verify_cpu`` experts of the first layer are computed again on the CPU (the boot's
    own device) and compared byte for byte -- a difference refuses the build."""
    import dataclasses

    from flliper.srt import formhp_construct as fc
    from flliper.srt.expfmt.loaders.modelopt import from_tensors
    from flliper.srt.layers.quantization import nvfp4_expert_layouts as nl
    from flliper.srt.layers.moe import formhp_swap_cascade as scd

    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
    L_all = _n_layers(ckpt)
    todo = list(layers) if layers is not None else list(range(L_all))
    src = fc.CheckpointExpertSource(ckpt)
    first = [src.native_expert(0, e) for e in range(2)]
    nb0 = fc._native_block(first)
    H, I = int(nb0.hidden), int(nb0.inter)
    codec, table, rb, stride = marlin_codec_and_fields(H, I)
    E = 512
    try:
        with open(os.path.join(ckpt, "config.json")) as f:
            cfg = json.load(f)
        for c in (cfg, cfg.get("text_config", {}) or {}):
            if "num_experts" in c:
                E = int(c["num_experts"])
    except Exception:  # noqa: BLE001
        pass
    path = out or FS.default_path(ckpt, FS.FORM_MARLIN)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    hdr = FS.make_header(FS.FORM_MARLIN, marlin_geometry(codec), table, rb, stride, L_all, E, FS.checkpoint_fingerprint(ckpt))
    tmp = path + ".part"
    fd = os.open(tmp, os.O_RDWR | os.O_CREAT, 0o644)
    os.ftruncate(fd, int(hdr["data_off"]) + L_all * E * stride)
    FS.write_header(fd, hdr)
    crc = [0] * (L_all * E)
    host = FS.PinnedBlock(stride)
    t_all = time.perf_counter()
    log(f"[formstore-build] {path}: MARLIN {len(todo)} layers x {E} experts, payload {codec.nbytes} B stride {stride}, device {dev}")

    def to_dev(nb, d):
        return dataclasses.replace(nb, **{f.name: getattr(nb, f.name).to(d) for f in dataclasses.fields(nb) if isinstance(getattr(nb, f.name), torch.Tensor)})

    for L in todo:
        L = int(L)
        t0 = time.perf_counter()
        raw = X.load_layer_raw(ckpt, L, list(range(E)))   # ONE pass over the layer's shards (CheckpointExpertSource reads tensor by tensor: 68 s a layer)
        experts = [fc.NativeExpert(*(from_tensors(raw[e][p]) for p in ("gate_proj", "up_proj", "down_proj"))) for e in range(E)]
        del raw
        if L == todo[0]:
            for e in range(2):   # the bulk reader gives the boot's projections (the reader the 5090's arenas are built with)
                ref_e = src.native_expert(L, e)
                for pa, pb in ((ref_e.gate, experts[e].gate), (ref_e.up, experts[e].up), (ref_e.down, experts[e].down)):
                    if not (torch.equal(pa[0], pb[0]) and torch.equal(pa[1].view(torch.uint8), pb[1].view(torch.uint8)) and float(pa[2]) == float(pb[2])):
                        raise FS.FormStoreError(f"layer {L} expert {e}: the bulk checkpoint read differs from CheckpointExpertSource -- no Marlin form file")
        t_read = time.perf_counter() - t0
        experts_cpu = experts
        experts = [fc.NativeExpert(*((p[0].to(dev), p[1].to(dev), p[2]) for p in (x.gate, x.up, x.down))) for x in experts_cpu]   # stacked ON the card
        nb = fc._native_block(experts)
        blk = nl.native_to_marlin(nb, torch.bfloat16)
        if verify_cpu and L == todo[0]:
            ids = list(range(min(int(verify_cpu), E)))
            ref = nl.native_to_marlin(fc._native_block([experts_cpu[i] for i in ids]), torch.bfloat16)   # the boot's way: CPU tensors
            a, b = torch.zeros(int(codec.nbytes), dtype=torch.uint8), torch.zeros(int(codec.nbytes), dtype=torch.uint8)
            for i in ids:
                codec.pack(scd.block_row_fields(ref, i) if hasattr(scd, "block_row_fields") else {f: getattr(ref, f)[i:i + 1] for f in codec.fields}, scd.block_exact(ref, i), a)
                codec.pack({f: getattr(blk, f)[i:i + 1].cpu() for f in codec.fields}, scd.block_exact(blk, i), b)
                if not torch.equal(a, b):
                    raise FS.FormStoreError(f"layer {L} expert {i}: the {dev} conversion differs from the CPU one (the boot's) -- no Marlin form file from {dev}")
            log(f"[formstore-build] layer {L}: {len(ids)} experts byte-equal to the CPU conversion")
        for e in range(E):
            codec.pack({f: getattr(blk, f)[e:e + 1] for f in codec.fields}, scd.block_exact(blk, e), host.t[:int(codec.nbytes)])
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            mv = host.view(0, stride)
            crc[L * E + e] = zlib.crc32(mv[:rb]) & 0xFFFFFFFF
            os.pwrite(fd, mv, int(hdr["data_off"]) + (L * E + e) * stride)
        del blk, nb, experts, experts_cpu
        src.layer_done(L)
        log(f"[formstore-build] MARLIN layer {L}: {E} experts in {time.perf_counter() - t0:.1f}s (checkpoint read {t_read:.1f}s)")
    import array

    os.pwrite(fd, array.array("I", crc).tobytes(), int(hdr["crc_off"]))
    hdr["complete"] = sorted(todo) == list(range(L_all))
    hdr["build_s"] = round(time.perf_counter() - t_all, 1)
    FS.write_header(fd, hdr)
    os.fsync(fd)
    os.close(fd)
    os.replace(tmp, path)
    log(f"[formstore-build] DONE {path}: MARLIN {len(todo)} layers in {hdr['build_s']}s, complete={hdr['complete']}")
    return path


def marlin_form_of_boot() -> str:
    """The Marlin form name of the boot's expert format (``FS.marlin_form``)."""
    from flliper.srt import formhp_expert_format as ef

    fmt = ef.current()
    return FS.marlin_form(fmt.name, fmt.descriptor.key if fmt.descriptor is not None else "")


def _to_dev(ne, dev):
    """A NativeExpert's projections on ``dev`` (tuples of the line format, ``Projection`` records of the generic layer; a one-matrix
    expert has no gate)."""
    from flliper.srt import formhp_construct as fc

    def mv(p):
        if p is None:
            return None
        vals = [(v.to(dev) if isinstance(v, torch.Tensor) else v) for v in p]
        return type(p)(*vals) if hasattr(p, "_fields") else tuple(vals)

    return fc.NativeExpert(mv(ne.gate), mv(ne.up), mv(ne.down))


def _format_inputs(ckpt: str, source=None, n_layers: Optional[int] = None, n_experts: Optional[int] = None):
    """(expert format, expert source, layers, experts) of a checkpoint whose format has a Marlin arena and is not the line format --
    what :func:`build_marlin_format` and :func:`verify_marlin_format` both start from. ``source`` given = the process's current format
    and the caller's geometry (hermetic tests)."""
    from flliper.srt import formhp_expert_format as ef

    if source is None:
        fmt = ef.activate_from_checkpoint(ckpt)
        from flliper.srt import formhp_model_geometry as fmg
        from flliper.srt.layers.moe.formhp_cpu_store import ThreadShardSource

        geo = fmg.from_checkpoint(ckpt)
        if geo is None:
            raise FS.FormStoreError(f"{ckpt}: no readable model geometry (config.json / params.json)")
        n_layers = int(geo.num_layers) if n_layers is None else int(n_layers)
        n_experts = int(geo.num_experts) if n_experts is None else int(n_experts)
        source = ThreadShardSource(ckpt)
    else:
        fmt = ef.current()
    if fmt.name == "nvfp4":
        raise FS.FormStoreError("the line format's Marlin form file is built by build_marlin (--form marlin)")
    if fmt.arena_kind != ef.ARENA_MARLIN:
        raise FS.FormStoreError(f"expert format {fmt.name}: no Marlin arena, no Marlin form file")
    return fmt, source, int(n_layers), int(n_experts)


def _format_record(fmt, source, layer: int = 0):
    """(form name, the swap codec of one expert's arena slot, payload bytes, record table, record bytes, stride) -- the record layout
    the host opens the file with (``_attach_host_marlin_formstore``: the mailbox codec = ``MarlinPayloadCodec.from_block`` of a
    uniform model's arena block)."""
    from flliper.srt import formhp_construct as fc
    from flliper.srt.layers.moe import formhp_swap_cascade as scd

    form = FS.marlin_form(fmt.name, fmt.descriptor.key if fmt.descriptor is not None else "")
    blk0 = fmt.native_to_marlin(fc._native_block([source.native_expert(int(layer), 0)]), torch.bfloat16)
    codec = scd.MarlinPayloadCodec.from_block(blk0)
    nb = int(codec.nbytes)
    table, rb, stride = FS.record_layout({"payload": ((nb,), torch.uint8)})
    return form, codec, nb, table, rb, stride


def expected_file_bytes(hdr) -> int:
    """The size a form file with this header must have: the records end the file (``data_off + layers x experts x stride``)."""
    return int(hdr["data_off"]) + int(hdr["n_layers"]) * int(hdr["n_experts"]) * int(hdr["stride"])


def verify_marlin_format(ckpt: str, device: str = "cuda:0", path: Optional[str] = None, samples: int = 64, verify_cpu: int = 8,
                         crc: str = "sample", seed: int = 1219, source=None, n_layers: Optional[int] = None,
                         n_experts: Optional[int] = None, log=print):
    """nemochonk-1219 (e6): the CHECK of a finished Marlin form file before a server may open it -- a wrong record is a silently wrong
    expert on a card (the server checks the header and a crc sample; a crc only proves the bytes are the ones the builder wrote).
    -> ``(ok, text)``; every refusal names its reason.

    1. Header: the form of THIS checkpoint's format, complete, the record layout of the host's codec, the checkpoint's fingerprint,
       layers x experts of the model (what the host's ``check_header`` asks, plus the model's geometry).
    2. Size: exactly ``data_off + layers x experts x stride`` bytes (a truncated or over-long file is refused).
    3. ``samples`` records (the first and the last of the file, the rest drawn with ``seed`` over all layers): each read from the
       FILE and compared BYTE FOR BYTE with the record built anew from the checkpoint -- the format's own arena construction
       (``native_to_marlin``) on ``device`` (the card's repack kernel), and the first ``verify_cpu`` of them also from CPU tensors
       (the reference repack: an independent second path); its crc32 against the file's crc table.
    4. ``crc='all'``: every record's crc32 against the table (reads the whole file once)."""
    import numpy as np

    from flliper.srt import formhp_construct as fc
    from flliper.srt.layers.moe import formhp_swap_cascade as scd

    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
    t0 = time.perf_counter()
    fmt, source, L_all, E = _format_inputs(ckpt, source, n_layers, n_experts)
    form, codec, nb, table, rb, stride = _format_record(fmt, source, 0)
    path = path or FS.default_path(ckpt, form)
    if not os.path.exists(path):
        return False, f"{path}: no such file"
    try:
        hdr = FS.read_header(path)
    except FS.FormStoreError as exc:
        return False, str(exc)
    why = FS.check_header(hdr, form, marlin_geometry(codec), table, FS.checkpoint_fingerprint(ckpt), require_complete=True)
    if why:
        return False, f"{path}: {why}"
    if (int(hdr["n_layers"]), int(hdr["n_experts"])) != (L_all, E) or int(hdr["stride"]) != stride or int(hdr["record_bytes"]) != rb:
        return False, (f"{path}: header {hdr['n_layers']} layers x {hdr['n_experts']} experts, record {hdr['record_bytes']} B stride "
                       f"{hdr['stride']} is not the model's {L_all} x {E}, record {rb} B stride {stride}")
    size, want_size = os.path.getsize(path), expected_file_bytes(hdr)
    if size != want_size:
        return False, f"{path}: {size} B on disk, the header's records end at {want_size} B"
    if hdr.get("bad"):
        return False, f"{path}: the header names bad records {hdr['bad'][:8]}"
    rng = np.random.default_rng(int(seed))
    n = max(2, min(int(samples), L_all * E))
    picks = [0, L_all * E - 1] + [int(x) for x in rng.choice(L_all * E, size=n, replace=False)]
    keys = list(dict.fromkeys((i // E, i % E) for i in picks))[:n]
    want = torch.zeros(nb, dtype=torch.uint8)
    layers_seen = set()
    with open(path, "rb") as f:
        f.seek(int(hdr["crc_off"]))
        crc_tab = np.frombuffer(f.read(L_all * E * 4), dtype=np.uint32)
        for j, (l, e) in enumerate(keys):
            f.seek(int(hdr["data_off"]) + (l * E + e) * stride)
            raw = f.read(stride)
            if len(raw) != stride:
                return False, f"{path}: short read of record (layer {l}, expert {e}): {len(raw)} of {stride} B"
            if (zlib.crc32(raw[:rb]) & 0xFFFFFFFF) != int(crc_tab[l * E + e]):
                return False, f"{path}: crc of record (layer {l}, expert {e}) is not the file's table entry"
            rec = torch.frombuffer(bytearray(raw[:nb]), dtype=torch.uint8)
            ne = source.native_expert(l, e)
            ways = [("device " + str(dev), _to_dev(ne, dev))] + ([("cpu", ne)] if j < int(verify_cpu) and dev.type != "cpu" else [])
            for name, x in ways:
                blk = fmt.native_to_marlin(fc._native_block([x]), torch.bfloat16)
                want.zero_()
                codec.pack({fld: getattr(blk, fld)[0:1].cpu() for fld in codec.fields}, scd.block_exact(blk, 0), want)
                if not torch.equal(rec, want):
                    k = int((rec != want).sum())
                    return False, (f"{path}: record (layer {l}, expert {e}) differs from the checkpoint's expert converted on {name} "
                                   f"in {k} of {nb} B -- NOT a file a server may open")
            layers_seen.add(l)
        done = getattr(source, "layer_done", None)
        if callable(done):
            for l in sorted(layers_seen):
                done(l)
        n_crc = 0
        if str(crc) == "all":
            f.seek(int(hdr["data_off"]))
            for i in range(L_all * E):
                raw = f.read(stride)
                if len(raw) != stride or (zlib.crc32(raw[:rb]) & 0xFFFFFFFF) != int(crc_tab[i]):
                    return False, f"{path}: crc of record (layer {i // E}, expert {i % E}) is not the file's table entry (full pass)"
                n_crc += 1
    text = (f"{path}: {form} {L_all} layers x {E} experts, {size} B (= header's records), complete, fingerprint {hdr['fingerprint']}; "
            f"{len(keys)} records over {len(layers_seen)} layers byte-equal to the checkpoint's experts converted on {dev}"
            f"{' and (the first ' + str(min(int(verify_cpu), len(keys))) + ') on the CPU' if dev.type != 'cpu' and verify_cpu else ''}, "
            f"their crc32 = the table's{'; every record' + chr(39) + 's crc32 checked (' + str(n_crc) + ')' if n_crc else ''}; "
            f"{time.perf_counter() - t0:.1f} s")
    log(f"[formstore-verify] OK {text}")
    return True, text


def build_marlin_format(ckpt: str, device: str = "cuda:0", out: Optional[str] = None, layers: Optional[Sequence[int]] = None, verify_cpu: int = 4,
                        threads: int = 16, batch: int = 64, source=None, n_layers: Optional[int] = None, n_experts: Optional[int] = None, log=print) -> str:
    """nemochonk-1219 (e4): the MARLIN form file of ANY expert format with a Marlin arena -- per layer the host's own construction through the format layer
    (the boot's load adapter -> ``ExpertFormat.native_block`` -> ``native_to_marlin``: the code ``build_marlin_arenas`` builds an arena with, what the swap's
    converter self-check compares the loader's bytes against), computed on ``device``, each expert packed by the host's swap codec of ITS block
    (``MarlinPayloadCodec.from_block``) into the record = the mailbox payload the 5090 would stage for it -- the record ``_attach_host_marlin_formstore`` opens.
    The NVFP4 file keeps its builder (:func:`build_marlin`: the bulk shard reader, the file name every boot knows). ``verify_cpu`` experts of the first layer
    are converted again on the CPU and compared byte for byte -- a difference refuses the build. ``source`` / ``n_layers`` / ``n_experts``: injectable for
    hermetic tests (defaults: the checkpoint's reader with per-thread shard handles and the checkpoint's geometry)."""
    from concurrent.futures import ThreadPoolExecutor

    from flliper.srt import formhp_construct as fc
    from flliper.srt import formhp_expert_format as ef
    from flliper.srt.layers.moe import formhp_swap_cascade as scd

    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
    fmt, source, L_all, E = _format_inputs(ckpt, source, n_layers, n_experts)
    todo = [int(x) for x in (layers if layers is not None else range(L_all))]
    form, codec, nb, table, rb, stride = _format_record(fmt, source, todo[0])
    path = out or FS.default_path(ckpt, form)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    hdr = FS.make_header(form, marlin_geometry(codec), table, rb, stride, L_all, E, FS.checkpoint_fingerprint(ckpt))
    tmp = path + ".part"
    fd = os.open(tmp, os.O_RDWR | os.O_CREAT, 0o644)
    os.ftruncate(fd, int(hdr["data_off"]) + L_all * E * stride)
    FS.write_header(fd, hdr)
    crc = [0] * (L_all * E)
    step = max(1, int(batch))
    host = torch.zeros((step, stride), dtype=torch.uint8)
    t_all = time.perf_counter()
    log(f"[formstore-build] {path}: {form} {len(todo)} layers x {E} experts, payload {nb} B stride {stride}, device {dev}, fields "
        f"{[tuple(d[:2]) for d in codec.describe()]}")
    with ThreadPoolExecutor(max_workers=max(1, int(threads)), thread_name_prefix="formstore-read") as pool:
        for L in todo:
            t0 = time.perf_counter()
            experts = list(pool.map(lambda e, L=L: source.native_expert(L, e), range(E)))
            t_read = time.perf_counter() - t0
            for e0 in range(0, E, step):
                part = experts[e0:e0 + step]
                blk = fmt.native_to_marlin(fc._native_block([_to_dev(x, dev) for x in part]), torch.bfloat16)
                if verify_cpu and L == todo[0] and e0 == 0:
                    ids = list(range(min(int(verify_cpu), len(part))))
                    ref = fmt.native_to_marlin(fc._native_block([part[i] for i in ids]), torch.bfloat16)   # the boot's way: CPU tensors
                    a, b = torch.zeros(nb, dtype=torch.uint8), torch.zeros(nb, dtype=torch.uint8)
                    for i in ids:
                        codec.pack({f: getattr(ref, f)[i:i + 1] for f in codec.fields}, scd.block_exact(ref, i), a)
                        codec.pack({f: getattr(blk, f)[i:i + 1].cpu() for f in codec.fields}, scd.block_exact(blk, i), b)
                        if not torch.equal(a, b):
                            raise FS.FormStoreError(f"layer {L} expert {i}: the {dev} conversion differs from the CPU one (the boot's) -- no Marlin form file from {dev}")
                    log(f"[formstore-build] layer {L}: {len(ids)} experts byte-equal to the CPU conversion")
                cpu = {f: getattr(blk, f).cpu() for f in codec.fields}     # ONE D2H per field and batch
                host.zero_()
                for j in range(len(part)):
                    codec.pack({f: cpu[f][j:j + 1] for f in codec.fields}, scd.block_exact(blk, j), host[j, :nb])
                mv = memoryview(host.numpy()).cast("B")
                for j in range(len(part)):
                    crc[L * E + e0 + j] = zlib.crc32(mv[j * stride:j * stride + rb]) & 0xFFFFFFFF
                os.pwrite(fd, mv[:len(part) * stride], int(hdr["data_off"]) + (L * E + e0) * stride)
                del blk, cpu
            done = getattr(source, "layer_done", None)
            if callable(done):
                done(L)
            log(f"[formstore-build] {form} layer {L}: {E} experts in {time.perf_counter() - t0:.1f}s (checkpoint read {t_read:.1f}s)")
            del experts
    import array

    os.pwrite(fd, array.array("I", crc).tobytes(), int(hdr["crc_off"]))
    hdr["complete"] = sorted(todo) == list(range(L_all))
    hdr["build_s"] = round(time.perf_counter() - t_all, 1)
    FS.write_header(fd, hdr)
    os.fsync(fd)
    os.close(fd)
    os.replace(tmp, path)
    log(f"[formstore-build] DONE {path}: {form} {len(todo)} layers in {hdr['build_s']}s, complete={hdr['complete']}")
    return path


def exl3_codec_and_fields(ckpt: str):
    """(the swap payload codec of this EXL3 checkpoint, record table, record bytes, stride, {layer: (K gate/up, K down)}, hidden, inter): the
    table codec over the per-layer field shapes -- field for field the codec the host builds over its arena blocks
    (``MarlinPayloadCodec.from_blocks``) and a V100 member over the same shapes (``formhp_arena_1cat_raw.Exl3Codec``)."""
    from flliper.srt.expfmt.exl3_codec import as_rate
    from flliper.srt.expfmt.kernel_impl import exl3_arena as xa
    from flliper.srt.layers.moe import formhp_swap_codec as SCD
    from flliper.srt.model_loader import exl3_dense as xd

    bits_all = {k[1]: v for k, v in xd.expert_bits(ckpt).items() if k[0] == "lm"}
    if not bits_all:
        raise FS.FormStoreError(f"{ckpt}: no routed EXL3 experts (model.layers.N.mlp.experts.*) -- no form file")
    geo = {(int(v[3]), int(v[4])) for v in bits_all.values()}
    if len(geo) != 1:
        raise FS.FormStoreError(f"{ckpt}: the layers' experts differ in width {sorted(geo)} -- one record table needs one geometry")
    H, I = next(iter(geo))
    bits = {int(l): (as_rate(v[0]), as_rate(v[2])) for l, v in bits_all.items()}
    codec = SCD.MarlinPayloadCodec.from_layer_shapes({l: {f: xa.field_shapes(H, I, k13, k2)[f] for f in xa.FIELDS} for l, (k13, k2) in bits.items()})
    table, rb, stride = FS.record_layout({"payload": ((int(codec.nbytes),), torch.uint8)})
    return codec, table, rb, stride, bits, H, I


def build_exl3_index(ckpt: str, out: Optional[str] = None, verify: int = 3, log=print) -> str:
    """formhp-422b-1222: the form file of an EXL3 checkpoint WITHOUT its records: the header names the checkpoint's own tensors as their holder
    (``FormStore.extents``). The same store, ring and swap as with :func:`build_exl3` -- the 422B's 142 GiB do not exist twice on the NVMe. The record's
    field places come from the codec itself; ``verify`` records are read through the finished store and compared with the built record byte for byte."""
    from flliper.srt.layers.moe import formhp_swap_codec as SCD
    from flliper.srt.layers.moe import formhp_v100_experts_exl3 as XE
    from flliper.srt.model_loader import exl3_dense as xd

    codec, table, rb, stride, bits, H, I = exl3_codec_and_fields(ckpt)
    L_all = max(bits) + 1
    if sorted(bits) != list(range(L_all)) or len(set(bits.values())) != 1:
        raise FS.FormStoreError(f"{ckpt}: an index needs routed experts on layers 0..n at ONE bit rate (layers {len(bits)}, rates {sorted(set(bits.values()))})")
    E = max(k[1] for k in xd.expert_tensor_index(ckpt, [0])) + 1

    def record(L: int, e: int) -> torch.Tensor:
        buf = torch.zeros(stride, dtype=torch.uint8)
        SCD.pack_record(codec.for_layer(L), XE.expert_record(ckpt, L, e, H, I), None, buf[:int(codec.nbytes)])
        return buf

    ref = record(0, 0)
    fields, _exact = SCD.record_views(codec.for_layer(0), ref[:int(codec.nbytes)])
    places = {n: [int(t.data_ptr() - ref.data_ptr()), int(t.numel()) * int(t.element_size())] for n, t in fields.items()}
    fill, at = [], 0
    for off, nb in sorted(places.values()) + [[rb, 0]]:
        if off > at:
            fill.append([at, bytes(ref[at:off].numpy()).hex()])
        at = off + nb
    hdr = FS.make_header(FS.FORM_PAYLOAD_EXL3, marlin_geometry(codec), table, rb, stride, L_all, E, FS.checkpoint_fingerprint(ckpt))
    hdr.update(extents={"fields": places, "fill": fill}, complete=True)
    path = out or FS.default_path(ckpt, FS.FORM_PAYLOAD_EXL3)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd = os.open(path + ".part", os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
    os.ftruncate(fd, int(hdr["data_off"]))
    FS.write_header(fd, hdr)
    os.fsync(fd)
    os.close(fd)
    os.replace(path + ".part", path)
    store = FS.FormStore(path, 64, form=FS.FORM_PAYLOAD_EXL3, geometry=marlin_geometry(codec), fields=table, fingerprint=hdr["fingerprint"], log=log)
    try:
        for i in range(max(1, int(verify))):
            L, e = (i * 17) % L_all, (i * 211) % E
            got = store.get(L, e)
            if got is None or not torch.equal(got[:rb], record(L, e)[:rb]):
                os.unlink(path)
                raise FS.FormStoreError(f"layer {L} expert {e}: the record gathered from the checkpoint differs from the built one -- no index written")
            store.release_now(L, e)
    finally:
        store.ring.release()
    log(f"[formstore-build] INDEX {path}: {L_all} layers x {E} experts of {rb} B stay in the checkpoint; {max(1, int(verify))} records byte-equal")
    return path


def build_exl3(ckpt: str, out: Optional[str] = None, layers: Optional[Sequence[int]] = None, threads: int = 6, verify: int = 2, log=print) -> str:
    """formhp-exl3-1121:
    the form file of an EXL3 checkpoint -- ``payload-exl3``, a record = ONE expert's swap payload = its six row fields as the checkpoint
    ships them (gate | up trellis, down trellis, the sign / scale vectors), nothing converted, the two exact-scale floats NaN (the format
    has none). CPU only: nine preads per expert out of the shards, one pwrite of the record. With it the host's shared ring, the buffer
    swap and the PF2b stage prefill attach as they do for NVFP4; the SAME record lands on a 5090, a 3080 and a V100.

    ``verify`` experts of the first layer are read again through the boot's own projection reader and compared field for field."""
    import array
    from concurrent.futures import ThreadPoolExecutor

    from flliper.srt.layers.moe import formhp_swap_codec as SCD
    from flliper.srt.layers.moe import formhp_v100_experts_exl3 as XE
    from flliper.srt.model_loader import exl3_dense as xd

    codec, table, rb, stride, bits, H, I = exl3_codec_and_fields(ckpt)
    L_all = max(bits) + 1
    if sorted(bits) != list(range(L_all)):
        raise FS.FormStoreError(f"{ckpt}: routed experts on layers {sorted(bits)[:4]}... are not 0..{L_all - 1}")
    todo = [int(l) for l in (layers if layers is not None else range(L_all))]
    idx0 = xd.expert_tensor_index(ckpt, [todo[0]])
    E = max(k[1] for k in idx0) + 1
    path = out or FS.default_path(ckpt, FS.FORM_PAYLOAD_EXL3)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    hdr = FS.make_header(FS.FORM_PAYLOAD_EXL3, marlin_geometry(codec), table, rb, stride, L_all, E, FS.checkpoint_fingerprint(ckpt))
    tmp = path + ".part"
    fd = os.open(tmp, os.O_RDWR | os.O_CREAT, 0o644)
    os.ftruncate(fd, int(hdr["data_off"]) + L_all * E * stride)
    FS.write_header(fd, hdr)
    crc = [0] * (L_all * E)
    t_all = time.perf_counter()
    log(f"[formstore-build] {path}: EXL3 payload {len(todo)} layers x {E} experts, payload {codec.nbytes} B stride {stride} "
        f"({L_all * E * stride / 2**30:.1f} GiB), {H} -> {I}, readers {threads}")

    def one(L: int, e: int) -> None:
        rec = XE.expert_record(ckpt, L, e, H, I)
        buf = torch.zeros(stride, dtype=torch.uint8)
        SCD.pack_record(codec.for_layer(L), rec, None, buf[:int(codec.nbytes)])
        mv = memoryview(buf.numpy())
        crc[L * E + e] = zlib.crc32(mv[:rb]) & 0xFFFFFFFF
        if os.pwrite(fd, mv, int(hdr["data_off"]) + (L * E + e) * stride) != stride:
            raise FS.FormStoreError(f"{tmp}: short write of record (layer {L}, expert {e})")

    def check(L: int, e: int) -> None:
        """The record read back from the FILE against the boot's own reader (the projections the arenas are built from)."""
        from flliper.srt.expfmt.formats import exl3 as FX
        from flliper.srt.expfmt.kernel_impl import exl3_arena as xa

        raw = torch.frombuffer(bytearray(os.pread(fd, int(codec.nbytes), int(hdr["data_off"]) + (L * E + e) * stride)), dtype=torch.uint8)
        fields, _exact = SCD.record_views(codec.for_layer(L), raw)
        ref = xa.block_from_projections([tuple(FX.EXL3.adapter().read(ckpt, L, e, p) for p in ("gate_proj", "up_proj", "down_proj"))])
        for f in xa.FIELDS:
            a, b = fields[f].reshape(-1), getattr(ref, f)[0].reshape(-1)
            if a.dtype != b.dtype or not torch.equal(a.view(torch.uint8), b.contiguous().view(torch.uint8)):
                raise FS.FormStoreError(f"layer {L} expert {e} field {f}: the record differs from the boot's projection reader -- no EXL3 form file")

    with ThreadPoolExecutor(max(1, int(threads)), thread_name_prefix="formstore-build") as pool:
        for n, L in enumerate(todo):
            t0 = time.perf_counter()
            list(pool.map(lambda e, L=L: one(L, e), range(E)))
            if n == 0 and verify:
                for e in sorted({0, E - 1, *range(min(int(verify), E))}):
                    check(L, e)
                log(f"[formstore-build] layer {L}: records byte-equal to the boot's projection reader")
            log(f"[formstore-build] EXL3 layer {L}: {E} experts in {time.perf_counter() - t0:.1f}s")
    os.pwrite(fd, array.array("I", crc).tobytes(), int(hdr["crc_off"]))
    hdr["complete"] = sorted(todo) == list(range(L_all))
    hdr["build_s"] = round(time.perf_counter() - t_all, 1)
    FS.write_header(fd, hdr)
    os.fsync(fd)
    os.close(fd)
    os.replace(tmp, path)
    log(f"[formstore-build] DONE {path}: EXL3 payload {len(todo)} layers in {hdr['build_s']}s, complete={hdr['complete']}")
    return path


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("ckpt")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=None)
    ap.add_argument("--layers", default=None, help="e.g. 0-3 or 5 (default: all)")
    ap.add_argument("--form", default="1cat", choices=("1cat", "marlin", "exl3"))
    ap.add_argument("--index", action="store_true", help="--form exl3: write the header only, the records are read from the checkpoint's own tensors")
    ap.add_argument("--threads", type=int, default=6, help="readers of the EXL3 build (CPU only)")
    ap.add_argument("--verify", action="store_true", help="check a finished Marlin form file of a non-line format instead of building (exit 1 = refused)")
    ap.add_argument("--samples", type=int, default=64, help="--verify: records compared byte for byte with the checkpoint's experts")
    ap.add_argument("--crc", default="sample", choices=("sample", "all"), help="--verify: 'all' = every record's crc32 (reads the whole file)")
    a = ap.parse_args(argv)
    if a.verify:
        ok, text = verify_marlin_format(a.ckpt, a.device, a.out, samples=a.samples, crc=a.crc)
        if not ok:
            print(f"[formstore-verify] REFUSED {text}", flush=True)
        return 0 if ok else 1
    layers = None
    if a.layers:
        lo, _, hi = a.layers.partition("-")
        layers = list(range(int(lo), int(hi or lo) + 1))
    if a.form == "exl3":   # formhp-exl3-1121: the checkpoint's own rows, CPU only
        # formhp-422b-1222: outside a boot nobody has said which expert kind the checkpoint has (one matrix or gate + up) -- the same detection as the boot's
        from flliper.srt.expfmt import entry as _entry

        _entry.set_current(_entry.from_env_or_checkpoint(a.ckpt)[0])
        if a.index:
            build_exl3_index(a.ckpt, a.out)
        else:
            build_exl3(a.ckpt, a.out, layers, threads=a.threads)
    elif a.form == "marlin":
        from flliper.srt import formhp_expert_format as ef

        # nemochonk-1219 (e4): the checkpoint's own expert format decides the builder -- the line format its bulk reader, any other
        # Marlin-arena format the format layer's construction
        if ef.detect(a.ckpt)[0].name == "nvfp4":
            build_marlin(a.ckpt, a.device, a.out, layers)
        else:
            build_marlin_format(a.ckpt, a.device, a.out, layers)
    else:
        build(a.ckpt, a.device, a.out, layers)
    return 0


if __name__ == "__main__":
    sys.exit(main())
