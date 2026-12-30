#!/usr/bin/env python3
"""kld_a8_make_signed_patch.py -- build the MEASUREMENT-ONLY overlay 'A8i after the signed-scale fix'.

Finding 08.10. (KLD seat): the NF AutoRound checkpoint carries SIGNED int4 group scales; H88 stores them as
int16 = round(s / max * 4096) and the Marlin-A8 kernels read that bit pattern as uint16_t, so every negative
scale becomes 65536 - |v| (output off by ~1e6). This script writes patched COPIES (never the repo, never the
image) that are bind-mounted over the image files inside the measurement container only:
  * marlin_a8_moe/marlin_template.h and marlin_a8/marlin_template.h: uint16_t -> int16_t for the scale read
  * marlin_w4a8_utils.py: the x4096 factor from abs().max() instead of the signed max
Usage: kld_a8_make_signed_patch.py <src jit_kernel dir> <out dir>
"""
import os
import sys

src, out = sys.argv[1], sys.argv[2]
OLD = "(int)reinterpret_cast<uint16_t*>(&frag_s"
NEW = "(int)reinterpret_cast<int16_t*>(&frag_s"
for sub in ("marlin_a8_moe", "marlin_a8"):
    p = os.path.join(src, "csrc", "gemm", sub, "marlin_template.h")
    t = open(p).read()
    n = t.count(OLD)
    assert n == 4, (p, n)
    os.makedirs(os.path.join(out, sub), exist_ok=True)
    open(os.path.join(out, sub, "marlin_template.h"), "w").write(t.replace(OLD, NEW))
    print(f"{sub}/marlin_template.h: {n} reads uint16_t -> int16_t")
p = os.path.join(src, "marlin_w4a8_utils.py")
t = open(p).read()
old = "    smax = sf.max()\n"
assert t.count(old) == 1, "factor line not found exactly once"
open(os.path.join(out, "marlin_w4a8_utils.py"), "w").write(t.replace(old, "    smax = sf.abs().max()\n"))
print("marlin_w4a8_utils.py: factor from abs().max()")
