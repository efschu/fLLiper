# SPDX-License-Identifier: Apache-2.0
"""NF-KORRIDOR 1023: measure P_ACTIVATION_MIB in CARD currency from P logs.

    python -m flliper.srt.pdflip.tools.p_activation_card_record \\
        --chunk 16384 --stages 3 <boot>.P.log [<boot>.P.log ...]

Prints ONE JSON object: the record row for ``profile_records_data/<profile>.json``
(``currency`` = ``card_reserved``, value = per stage the maximum of
``peak_reserved - reserved at the flip resume`` over every awake P phase with a
full chunk, rounded up to 8 MiB) plus the depth table, the allocated-currency
maximum of the same windows (``alloc_value``) and, with ``--check A,B,C``, the
shortfall lines of a record of that value (``activation_record_shortfall``).

The definition lives in ``planner/p_card_chunk.py`` (p_activation_phases,
p_activation_card_record); this is only its command line. PURE: no torch, no CUDA.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from flliper.srt.planner import p_card_chunk as pc


def _boot_tag(path: str) -> str:
    name = os.path.basename(path)
    for suffix in (".P.log", ".log"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
    return name


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("logs", nargs="+", help="group P logs (<boot>.P.log)")
    ap.add_argument("--chunk", type=int, default=16384)
    ap.add_argument("--stages", type=int, default=3)
    ap.add_argument("--check", default="", help="comma vector of a record to test for shortfall")
    ap.add_argument("--check-currency", default="", help="currency of the --check record")
    ns = ap.parse_args(argv)
    boots = []
    for path in ns.logs:
        with open(path, errors="replace") as fh:
            boots.append((_boot_tag(path), fh.read()))
    rec = pc.p_activation_card_record(boots, chunk=ns.chunk, n_stages=ns.stages)
    out = {
        "name": "P_ACTIVATION_MIB",
        "value": list(rec.value),
        "currency": rec.currency,
        "chunk": rec.chunk,
        "by_depth": {str(b): list(v) for b, v in rec.by_depth},
        "max_depth": list(rec.max_depth),
        "alloc_value": list(rec.alloc_value),
        "pcard_value": list(rec.pcard_value),
        "n": rec.n_phases,
        "boots": list(rec.boots),
    }
    if ns.check:
        value = [float(x) for x in ns.check.split(",")]
        lines = []
        for _name, text in boots:
            lines += pc.activation_record_shortfall(value, ns.check_currency,
                                                    pc.p_activation_phases(text, ns.chunk))
        out["check"] = {"value": value, "currency": ns.check_currency, "shortfall": lines}
    json.dump(out, sys.stdout, indent=1)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
