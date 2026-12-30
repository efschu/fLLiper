#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""fetch_parts.py vision|mtp <out.safetensors> [--check] -- the two files NemoChonk-Flash-422B-A24B needs beside its EXL3 checkpoint.

vision  the image part (BF16, 3.2 GiB) out of the last file of the original checkpoint: the EXL3 checkpoint has none.
mtp     the 512 experts of the MTP head at 2.0 / 1.5 bits (EXL3, 2.3 GiB) out of a repository that packed them so: 3.3 GiB less host memory than the checkpoint's own.

Only the tensors are read, by byte ranges; the rest of those files (tens of GiB) is not downloaded. --check: names, types and sizes only, nothing is written.
"""

import argparse
import json
import os
import re
import struct
import sys
import urllib.request

SOURCES = {
    "vision": ("mistralai/NemoChonk-Flash-422B-A24B-Preview", "consolidated-00013-of-00013.safetensors"),
    "mtp": ("jayleaton/NemoChonk-Flash-422B-A24B-EXL3-TensorFold", "head-mtp.safetensors"),
}
VISION = ("vision_encoder.", "patch_merger.", "pre_mm_projector_norm.", "vision_language_adapter.")
MTP = re.compile(r"mtp.*experts\.(\d+)\.(w[12])\.(trellis|suh|svh)$")


def name_of(part, key):
    """The tensor's name in the new file, None = not wanted."""
    if part == "vision":
        return key if key.startswith(VISION) else None
    m = MTP.search(key)
    return f"experts.{m[1]}.{m[2]}.{m[3]}" if m else None


def plan(part, header):
    """-> (the new header, [(from, to)] in the source's data, in the order they are written)."""
    wanted = sorted((v["data_offsets"][0], v["data_offsets"][1], name_of(part, k), v) for k, v in header.items() if k != "__metadata__" and name_of(part, k))
    if not wanted or (part == "mtp" and len(wanted) != 512 * 6):
        raise SystemExit(f"{len(wanted)} tensors found, that is not the file this was written for")
    new, runs, at = {}, [], 0
    if part == "mtp":
        new["__metadata__"] = {"codebook": "mul1", "source": "/".join(SOURCES[part])}
    for a, b, name, v in wanted:
        new[name] = {"dtype": v["dtype"], "shape": v["shape"], "data_offsets": [at, at + b - a]}
        at += b - a
        if runs and runs[-1][1] == a:
            runs[-1][1] = b
        else:
            runs.append([a, b])
    return new, runs, at


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=sorted(SOURCES))
    ap.add_argument("out")
    ap.add_argument("--check", action="store_true")
    o = ap.parse_args()
    url = "https://huggingface.co/{}/resolve/main/{}".format(*SOURCES[o.part])

    def read(a, b):
        r = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "python-urllib", "Range": f"bytes={a}-{b - 1}"}), timeout=60)
        if r.status != 206:
            raise SystemExit(f"the server sends no ranges (HTTP {r.status})")
        return r

    n = struct.unpack("<Q", read(0, 8).read())[0]
    new, runs, total = plan(o.part, json.loads(read(8, 8 + n).read()))
    print(f"{o.part}: {len([k for k in new if k != '__metadata__'])} tensors, {total / 2**30:.2f} GiB in {len(runs)} pieces of {'/'.join(SOURCES[o.part])}", flush=True)
    if o.check:
        return
    head = json.dumps(new).encode()
    head += b" " * (-len(head) % 8)
    done = 0
    with open(o.out + ".part", "wb") as f:
        f.write(struct.pack("<Q", len(head)) + head)
        for a, b in runs:
            r = read(8 + n + a, 8 + n + b)
            while chunk := r.read(1 << 22):
                f.write(chunk)
                done += len(chunk)
    if done != total:
        raise SystemExit(f"{done} of {total} bytes came: {o.out}.part is not complete")
    os.replace(o.out + ".part", o.out)
    print("written:", o.out)


if __name__ == "__main__":
    sys.exit(main())
