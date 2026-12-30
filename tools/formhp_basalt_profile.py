#!/usr/bin/env python3
"""WP2b: read the expert ranking out of a Basalt pack WITHOUT downloading the pack.

A ``.basalt`` file (Basalt, jesdga95/basalt @ 8d73a39, MIT; layout in ``include/basalt/core/model_format.hpp``
and ``tools/convert/model_sections.py`` there) is a 64 KiB header followed by 2 MiB-aligned sections. The
``profile`` section is "the default expert profile": a ranking of every (layer, expert) pair as learned by
Basalt's adaptive tier (``expert-profile-save``) on the pack's router. Qwen3.8-Flash-Next has ONE router for
all quantisations, so the ranking transfers to our NVFP4 checkpoint as a HEAT PRIOR for the Form B tier map
(nf-formb-design-1025.md 4.2, WP2b). This tool does two HTTP range reads (header: bytes 0-65535, then the
profile section: ~192 KiB) from e.g. HF ``jesdga/Qwen3.8-Flash-Next-Basalt`` and writes a plain JSON file.

Layouts (all little-endian)
  header   char[8] "BASALTMF", u32 version (=1), u32 n_sections, u64 file_bytes, 40 reserved bytes (64 B);
           then n_sections x 128 B: char[64] name (NUL padded), u64 offset, u64 bytes, u8[32] sha256, 16 reserved.
           Offsets are multiples of 2 MiB and >= 64 KiB.
  profile  5 x u32 (version=1, n_layer, n_expert, slots, n_pairs); n_pairs x (u16 layer, u16 expert) in RANK
           order (rank 0 = hottest); then n_layer x n_expert x i32 rank table (-1 = not ranked).
           Basalt's converter builds the order as: routed pairs by descending count, then EVERY OTHER pair
           interleaved expert-major (expert 0 of layers 0..L-1 that are left, then expert 1, ...). So the ranking
           carries information only for the routed prefix; the tail is a fill order, not a heat order.

OUTPUT SCHEMA ``formhp.heat`` (the contract with the WP2a/c placement builder, plain JSON, nothing else in the file)
  {"0": [h_0, h_1, ..., h_{E-1}], "1": [...], ..., "L-1": [...]}
  * keys are the decimal layer index as a string, "0".."L-1", contiguous;
  * each value is a list of E finite floats >= 0, index = LOGICAL expert id (router id, no remapping);
  * HIGHER = HOTTER; heat is only meaningful as an ORDER within a layer and, for the global heat-ordered
    dealing, across layers on the same file (the rank is global). The magnitude is NOT a routing probability.
  * ties (equal values) mean "no information"; the consumer breaks them by expert id, ascending.
  Run metadata (source URL, sha256, routed-prefix length, transform) goes to ``--meta-out`` (a separate JSON file),
  never into the heat file. ``load_heat_json`` below is the reference validator/loader.

Transform ``linear`` (default): for a pair with global rank r inside the routed prefix of n_routed pairs,
heat = (n_routed - r) / n_routed  (in (0, 1], strictly decreasing with the rank); every pair in the fill tail gets
heat 0.0 (a tie). n_routed is ESTIMATED as n_pairs minus the length of the maximal suffix that is strictly increasing in
(expert, layer) -- the signature of the expert-major fill (a few routed pairs at the boundary can be misclassified
as tail by coincidence; the estimate is reported). A genuine routing COUNT is not stored in the profile; use our own
recorders (expert_stats, pool_heat) on the first serving boot to replace this prior.

CPU only. Network is touched only by ``--url`` (urllib, Range requests); everything else (parsing, validation,
transform) is pure and is tested offline on recorded fixtures.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

DEFAULT_URL = "https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt/resolve/main/Qwen3.8-FN-NVFP4.basalt"
HEADER_BYTES = 64 << 10
SECTION_ALIGN = 2 << 20
MAGIC = b"BASALTMF"
FILE_HEADER = struct.Struct("<8sIIQ40x")
SECTION_ENTRY = struct.Struct("<64sQQ32s16x")
PROFILE_HEADER = struct.Struct("<5I")
MAX_SECTIONS = (HEADER_BYTES - FILE_HEADER.size) // SECTION_ENTRY.size  # 511
assert FILE_HEADER.size == 64 and SECTION_ENTRY.size == 128
MAX_PROFILE_BYTES = 64 << 20  # sanity cap for one range read (the real section is 192 KiB)


class BasaltError(ValueError):
    """Anything wrong with a header, a profile, a heat file or a range read."""


# ------------------------------------------------------------------ header
@dataclass(frozen=True)
class Section:
    name: str
    offset: int
    bytes: int
    sha256: str


@dataclass(frozen=True)
class Header:
    version: int
    file_bytes: int
    sections: Tuple[Section, ...]

    def find(self, name: str) -> Section:
        for s in self.sections:
            if s.name == name:
                return s
        raise BasaltError(f"the pack has no '{name}' section (sections: {[s.name for s in self.sections]})")


def parse_header(buf: bytes) -> Header:
    if len(buf) < HEADER_BYTES:
        raise BasaltError(f"header: {len(buf)} bytes, need {HEADER_BYTES}")
    magic, version, n, file_bytes = FILE_HEADER.unpack_from(buf, 0)
    if magic != MAGIC:
        raise BasaltError(f"not a .basalt file (magic {magic!r})")
    if version != 1:
        raise BasaltError(f"unsupported .basalt version {version} (this parser knows 1)")
    if n > MAX_SECTIONS:
        raise BasaltError(f"section table too long ({n} > {MAX_SECTIONS})")
    sections: List[Section] = []
    for i in range(n):
        raw_name, off, nbytes, sha, = SECTION_ENTRY.unpack_from(buf, FILE_HEADER.size + i * SECTION_ENTRY.size)
        name = raw_name.split(b"\0", 1)[0].decode("utf-8", "replace")
        if off % SECTION_ALIGN or off < HEADER_BYTES or off > file_bytes or nbytes > file_bytes - off:
            raise BasaltError(f"section '{name}' lies outside the file or is misaligned (offset {off}, bytes {nbytes})")
        sections.append(Section(name, off, nbytes, sha.hex()))
    names = [s.name for s in sections]
    if len(set(names)) != len(names):
        raise BasaltError("duplicate section names in the table")
    return Header(version, file_bytes, tuple(sections))


# ------------------------------------------------------------------ profile
@dataclass(frozen=True)
class Profile:
    n_layer: int
    n_expert: int
    slots: int
    pairs: Tuple[Tuple[int, int], ...]   # (layer, expert) in rank order
    rank: Tuple[Tuple[int, ...], ...]    # rank[layer][expert], -1 = not ranked
    n_routed: int                        # ESTIMATE, see module docstring


def estimate_routed(pairs: Sequence[Tuple[int, int]]) -> int:
    """n_pairs minus the maximal suffix strictly increasing in (expert, layer) (the expert-major fill tail)."""
    n = len(pairs)
    k = n - 1
    while k > 0 and (pairs[k][1], pairs[k][0]) > (pairs[k - 1][1], pairs[k - 1][0]):
        k -= 1
    return k if n else 0


def parse_profile(blob: bytes, n_layer: Optional[int] = None, n_expert: Optional[int] = None) -> Profile:
    if len(blob) < PROFILE_HEADER.size:
        raise BasaltError("profile: too short to hold a header")
    version, nl, ne, slots, n = PROFILE_HEADER.unpack_from(blob, 0)
    if version != 1:
        raise BasaltError(f"profile: unsupported version {version}")
    if nl == 0 or ne == 0 or nl > 4096 or ne > 65536:
        raise BasaltError(f"profile: implausible geometry {nl}x{ne}")
    if (n_layer is not None and nl != n_layer) or (n_expert is not None and ne != n_expert):
        raise BasaltError(f"profile: {nl}x{ne}, expected {n_layer}x{n_expert}")
    want = PROFILE_HEADER.size + 4 * n + 4 * nl * ne
    if len(blob) != want:
        raise BasaltError(f"profile: {len(blob)} bytes, expected {want} for {n} pairs of {nl}x{ne}")
    flat = struct.unpack_from(f"<{2 * n}H", blob, PROFILE_HEADER.size)
    pairs = tuple((flat[2 * i], flat[2 * i + 1]) for i in range(n))
    table = struct.unpack_from(f"<{nl * ne}i", blob, PROFILE_HEADER.size + 4 * n)
    rank = tuple(tuple(table[l * ne : (l + 1) * ne]) for l in range(nl))
    seen = set()
    for r, (l, e) in enumerate(pairs):
        if l >= nl or e >= ne:
            raise BasaltError(f"profile: pair {r} = ({l}, {e}) outside {nl}x{ne}")
        if (l, e) in seen:
            raise BasaltError(f"profile: pair ({l}, {e}) ranked twice")
        seen.add((l, e))
        if rank[l][e] != r:
            raise BasaltError(f"profile: rank table says {rank[l][e]} for ({l}, {e}), pair list says {r}")
    ranked_in_table = sum(1 for row in rank for v in row if v >= 0)
    if ranked_in_table != n:
        raise BasaltError(f"profile: table ranks {ranked_in_table} pairs, list has {n}")
    return Profile(nl, ne, slots, pairs, rank, estimate_routed(pairs))


# ------------------------------------------------------------------ heat
def heat_from_profile(p: Profile, transform: str = "linear") -> Dict[str, List[float]]:
    """-> {"<layer>": [heat per expert id]}, the ``formhp.heat`` contract. Unranked pairs get 0.0."""
    if transform != "linear":
        raise BasaltError(f"unknown transform {transform!r} (known: linear)")
    heat = {str(l): [0.0] * p.n_expert for l in range(p.n_layer)}
    n_routed = p.n_routed
    for r, (l, e) in enumerate(p.pairs):
        if r < n_routed:
            heat[str(l)][e] = (n_routed - r) / n_routed
    return heat


def validate_heat(heat: object, n_layer: Optional[int] = None, n_expert: Optional[int] = None) -> Dict[int, List[float]]:
    """Reference validator of the ``formhp.heat`` schema. -> {layer(int): [float]}."""
    if not isinstance(heat, dict) or not heat:
        raise BasaltError("heat: not a non-empty object")
    try:
        layers = sorted(int(k) for k in heat)
    except (TypeError, ValueError):
        raise BasaltError("heat: keys must be decimal layer indices") from None
    if layers != list(range(len(layers))) or any(str(int(k)) != k for k in heat):
        raise BasaltError(f"heat: layer keys must be exactly '0'..'{len(layers) - 1}' (canonical decimal strings)")
    if n_layer is not None and len(layers) != n_layer:
        raise BasaltError(f"heat: {len(layers)} layers, expected {n_layer}")
    out: Dict[int, List[float]] = {}
    width: Optional[int] = None
    for l in layers:
        row = heat[str(l)]
        if not isinstance(row, list) or not row:
            raise BasaltError(f"heat: layer {l} is not a non-empty list")
        if width is None:
            width = len(row)
            if n_expert is not None and width != n_expert:
                raise BasaltError(f"heat: {width} experts, expected {n_expert}")
        elif len(row) != width:
            raise BasaltError(f"heat: layer {l} has {len(row)} experts, layer 0 has {width}")
        for v in row:
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
                raise BasaltError(f"heat: layer {l} holds {v!r} (need finite numbers >= 0)")
        out[l] = [float(v) for v in row]
    return out


def load_heat_json(path: str, n_layer: Optional[int] = None, n_expert: Optional[int] = None) -> Dict[int, List[float]]:
    with open(path) as f:
        return validate_heat(json.load(f), n_layer, n_expert)


# ------------------------------------------------------------------ HTTP range reads
def range_read(url: str, start: int, length: int, timeout: float = 60.0, opener=None) -> Tuple[bytes, Optional[int]]:
    """GET bytes [start, start+length) -> (data, total file size from Content-Range or None).
    Redirects (HF -> CDN) are followed by urllib and keep the Range header. A server that ignores Range
    (HTTP 200) is refused: it would stream the whole 122 GiB pack."""
    if length <= 0 or length > MAX_PROFILE_BYTES:
        raise BasaltError(f"refusing a range read of {length} bytes")
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{start + length - 1}", "User-Agent": "formhp-basalt-profile/1"})
    open_ = (opener or urllib.request.urlopen)
    try:
        with open_(req, timeout=timeout) as resp:
            status = getattr(resp, "status", None) or resp.getcode()
            if status != 206:
                raise BasaltError(f"{url}: HTTP {status}, expected 206 Partial Content (server ignores Range)")
            data = resp.read(length + 1)
            cr = resp.headers.get("Content-Range", "")
    except urllib.error.URLError as e:
        raise BasaltError(f"{url}: {e}") from e
    if len(data) != length:
        raise BasaltError(f"{url}: got {len(data)} bytes for a {length} byte range")
    total = None
    if cr.startswith("bytes ") and "/" in cr:
        tail = cr.rsplit("/", 1)[1]
        got_range = cr[6:].split("/", 1)[0]
        if got_range != f"{start}-{start + length - 1}":
            raise BasaltError(f"{url}: Content-Range {cr!r} does not match the request")
        total = int(tail) if tail.isdigit() else None
    return data, total


def fetch_profile(url: str = DEFAULT_URL, opener=None) -> Tuple[Header, bytes, Optional[int]]:
    hdr_bytes, total = range_read(url, 0, HEADER_BYTES, opener=opener)
    header = parse_header(hdr_bytes)
    if total is not None and total != header.file_bytes:
        raise BasaltError(f"header says {header.file_bytes} bytes, server says {total}")
    sec = header.find("profile")
    blob, _ = range_read(url, sec.offset, sec.bytes, opener=opener)
    return header, blob, total


def check_section_sha(sec: Section, blob: bytes) -> None:
    if len(blob) != sec.bytes:
        raise BasaltError(f"profile section: {len(blob)} bytes, header says {sec.bytes}")
    got = hashlib.sha256(blob).hexdigest()
    if got != sec.sha256:
        raise BasaltError(f"profile section sha256 {got} != header {sec.sha256}")


# ------------------------------------------------------------------ CLI
def _read_file(path: str) -> bytes:
    import gzip

    with open(path, "rb") as f:
        raw = f.read()
    return gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--url", default=None, help=f"HTTP range read (default {DEFAULT_URL})")
    src.add_argument("--header-file", help="offline: first 64 KiB of a pack (plain or .gz); needs --profile-file")
    ap.add_argument("--profile-file", help="offline: the profile section bytes (plain or .gz)")
    ap.add_argument("--out", help="write the formhp.heat JSON here")
    ap.add_argument("--meta-out", help="write run metadata JSON here (never mixed into --out)")
    ap.add_argument("--transform", default="linear")
    ap.add_argument("--layers", type=int, default=48, help="expected layer count (refuse otherwise)")
    ap.add_argument("--experts", type=int, default=512, help="expected experts per layer (refuse otherwise)")
    a = ap.parse_args(argv)

    if a.header_file:
        if not a.profile_file:
            ap.error("--header-file needs --profile-file")
        header = parse_header(_read_file(a.header_file))
        blob = _read_file(a.profile_file)
        source = {"header_file": a.header_file, "profile_file": a.profile_file}
    else:
        url = a.url or DEFAULT_URL
        header, blob, total = fetch_profile(url)
        source = {"url": url, "file_bytes": total}
    sec = header.find("profile")
    check_section_sha(sec, blob)
    prof = parse_profile(blob, a.layers, a.experts)
    heat = validate_heat(heat_from_profile(prof, a.transform), a.layers, a.experts)
    meta = {
        "schema": "formhp.heat/1", "transform": a.transform, "source": source, "pack_file_bytes": header.file_bytes,
        "profile_sha256": sec.sha256, "n_layer": prof.n_layer, "n_expert": prof.n_expert, "slots": prof.slots,
        "n_pairs": len(prof.pairs), "n_routed_estimate": prof.n_routed,
        "routed_per_layer_min_max": [
            min(sum(1 for e in range(prof.n_expert) if 0 <= prof.rank[l][e] < prof.n_routed) for l in range(prof.n_layer)),
            max(sum(1 for e in range(prof.n_expert) if 0 <= prof.rank[l][e] < prof.n_routed) for l in range(prof.n_layer)),
        ],
        "note": "heat is rank-derived (order only), not a routing probability; ties = no information",
    }
    if a.out:
        with open(a.out, "w") as f:
            json.dump({str(l): row for l, row in heat.items()}, f)
    if a.meta_out:
        with open(a.meta_out, "w") as f:
            json.dump(meta, f, indent=1)
    print(json.dumps(meta))
    return 0


if __name__ == "__main__":
    sys.exit(main())
