#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""docker/add_kernels.sh runs this inside an image: do the kernels it has collected hold there?

FlashInfer and torch ask ninja at every start whether a compiled kernel still holds, and ninja goes by times: a kernel has to be younger than every source it was compiled from. The packages of an image are as
old as its build. So in a newer image every kernel from before counts as old, though not one byte of its sources is another, and the first start compiles them all again.

    sums  <folder> <place>          in the image the models were started with: for every module the checksums of its sources, as JSON. A module older than its sources is not of this image and says so
    stamp <folder> <place> <sums>   in the image the kernels go into: a module whose sources have the same content there gets the time of now. Any other is taken out and named, and the exit code is 1.
                                    A module the image has itself, compiled from its own sources, is taken out without a word: that one stays
    check <place>                   in the finished image: asks ninja itself. Every module it would compile again is named, and the exit code is 1

<folder> holds the kernels now, <place> is where they lie in an image (/root/.cache). The kernels of tvm-ffi and of Triton are not looked at: their names carry the checksum of their sources, and no time counts.

What makes a module another one: a source it was compiled from, headers too (ninja's own list, .ninja_deps), and the Python code of the packages these lie in, which writes the command and some of the sources.
A changed command is seen by ninja as well, it keeps a checksum of it."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

HEAD = b"# ninjadeps\n" + struct.pack("<i", 4)


def modules(cache: Path):
    """The folders with a library that ninja has built."""
    for folder, below, files in os.walk(cache):
        below[:] = sorted(d for d in below if not (Path(folder) == cache and d == "tvm-ffi"))
        if "build.ninja" in files and any(f.endswith(".so") for f in files):
            yield Path(folder)


def read_log(m: Path):
    """The lines of .ninja_log, split: start, end, time, output, checksum of the command."""
    return [x.split("\t") for x in (m / ".ninja_log").read_text().splitlines()]


def read_deps(m: Path):
    """(the bytes of .ninja_deps, [where in them the time of an output stands], {output: its sources}). A record is a path, or an output with its time and sources, all by number; the last one about an output counts."""
    b = (m / ".ninja_deps").read_bytes()
    if not b.startswith(HEAD):
        raise ValueError(".ninja_deps is not of version 4")
    at, paths, times, sources = len(HEAD), [], [], {}
    while at + 4 <= len(b):
        (size,) = struct.unpack_from("<I", b, at)
        at, is_output, size = at + 4, size >> 31, size & 0x7FFFFFFF
        if at + size > len(b):
            break
        if is_output:
            n = struct.unpack_from(f"<{size // 4}I", b, at)
            times.append(at + 4)
            sources[paths[n[0]]] = [paths[i] for i in n[3:]]
        else:
            paths.append(b[at : at + size - 4].rstrip(b"\0").decode())
        at += size
    return b, times, sources


class Image:
    """The files of the image this runs in."""

    def __init__(self):
        self.known = {}

    def sum(self, path: str) -> str:
        """The checksum of a source, or of all Python files of a package (a path that ends on /*.py). Empty if there is none."""
        if path not in self.known:
            h = hashlib.sha256()
            if path.endswith("/*.py"):
                top = Path(path[: -len("/*.py")])
                for f in sorted(top.rglob("*.py")):
                    h.update(f"{f.relative_to(top).as_posix()} {hashlib.sha256(f.read_bytes()).hexdigest()}\n".encode())
            elif os.path.isfile(path):
                h.update(Path(path).read_bytes())
            else:
                h = None
            self.known[path] = h.hexdigest() if h else ""
        return self.known[path]


def outside(sources, m: Path, place: Path):
    """What of ``sources`` belongs to the image. The others lie beside the kernels, FlashInfer and torch write them there."""
    return sorted({p for p in sources if os.path.isabs(p) and not p.startswith(f"{place}/")})


def of_package(path: str):
    head, mark, tail = path.partition("/site-packages/")
    return f"{head}{mark}{tail.split('/')[0]}/*.py" if mark else None


def sums(cache: Path, place: Path) -> dict:
    image, said = Image(), {}
    for m in modules(cache):
        name = m.relative_to(cache).as_posix()
        try:
            log, (_, _, deps) = {x[3]: int(x[2]) for x in read_log(m) if len(x) == 5}, read_deps(m)
        except (OSError, ValueError, IndexError, struct.error) as e:
            said[name] = f"ninja's notes cannot be read: {e}"
            continue
        young = [p for out, ins in deps.items() for p in outside(ins, m, place) if os.path.exists(p) and os.stat(p).st_mtime_ns > log.get(out, 0)]
        if young:
            said[name] = f"it was not compiled in the image the models were started with, or before its last change: {young[0]} is younger there"
            continue
        ins = outside((p for x in deps.values() for p in x), m, place)
        said[name] = {p: image.sum(p) for p in [*ins, *sorted({of_package(p) for p in ins} - {None})]}
    return said


def set_time(m: Path, t: int) -> None:
    """Module ``m`` was finished at second ``t``. ninja wants three times to agree: the file's, the one in .ninja_log and the one in .ninja_deps, which must not be older than the file."""
    ns, lines = t * 10**9, read_log(m)
    for x in lines:
        if len(x) == 5:
            x[2] = str(ns)
            f = m / os.path.basename(x[3])
            if f.exists():
                os.utime(f, ns=(ns, ns))
    (m / ".ninja_log").write_text("".join("\t".join(x) + "\n" for x in lines))
    b, times, _ = read_deps(m)
    b = bytearray(b)
    for at in times:
        struct.pack_into("<Q", b, at, ns)
    (m / ".ninja_deps").write_bytes(b)


def stamp(cache: Path, place: Path, was: dict) -> list:
    image, said, now = Image(), [], int(time.time())
    for name, sources in was.items():
        if any((place / name).glob("*.so")):
            shutil.rmtree(cache / name)
            continue
        why = sources if isinstance(sources, str) else next((f"{p} is {'another one' if image.sum(p) else 'not there'} in the new image" for p, s in sources.items() if image.sum(p) != s), "")
        if why:
            shutil.rmtree(cache / name)
            said.append(f"{name}: {why}")
        else:
            set_time(cache / name, max([now, *(int(os.stat(p).st_mtime) + 1 for p in sources if os.path.exists(p))]))
    return said


def check(place: Path) -> list:
    said = []
    for m in modules(place):
        r = subprocess.run(["ninja", "-n", "-d", "explain", "-C", str(m), "-f", "build.ninja"], capture_output=True, text=True)
        if r.returncode or "no work to do" not in r.stdout:
            lines = (r.stderr + r.stdout).splitlines()
            said.append(f"{m.relative_to(place).as_posix()}: {next((x for x in lines if 'explain' in x), lines[-1] if lines else 'ninja says nothing')}")
    return said


def main(what: str, *args: str) -> int:
    if what == "sums":
        json.dump(sums(Path(args[0]), Path(args[1])), sys.stdout)
        return 0
    said = stamp(Path(args[0]), Path(args[1]), json.loads(Path(args[2]).read_text())) if what == "stamp" else check(Path(args[0]))
    for x in said:
        print("  " + x, file=sys.stderr)
    return int(bool(said))


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
