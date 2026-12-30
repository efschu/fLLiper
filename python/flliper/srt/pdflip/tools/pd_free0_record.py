# SPDX-License-Identifier: Apache-2.0
"""H92d: the measured flip start P->D of a boot as record (free0).

    python -m flliper.srt.pdflip.tools.pd_free0_record <boot>.front.log [--append]

Reads ``<boot>.front.log`` and the siblings ``.P.log``/``.D.log``: per wake
P->D (at most the first two: ``/0`` and ``/1``, the positions that
``wake_credit_pd.plan_wake_credit_pd`` computes) ``driver_free`` at flip start,
P's buffer rows and the D seats (``wake_credit_pd.pd_free0_from_logs``). The
form is the one that THIS boot's planner chose itself (``against the
reference fnFL2xNNN/1`` in its own WAKE-CREDIT line), the model is
that of its front log, commit and tag from the file name. Without ``--append`` only
printed; with ``--append`` to the sidecar ``weg2_measured_record.json`` in
the directory of the log (``--record`` overwrites). A boot missing a line
writes NOTHING (a half entry would be an invented headroom)."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from typing import Dict, List

from flliper.srt.pdflip import wake_credit_pd as _wpd

_RX_FORM = re.compile(r"WAKE-CREDIT \(#H14\) P->D \S+: Wake P->D .*?(?:against the reference|gegen die Referenz) (\S+?)/1 ")  # (logs from before the English lines, too)


def records_from_boot(front_log: str, max_flips: int = 2) -> List[Dict[str, object]]:
    from flliper.srt.pdflip import form as _form

    stem = front_log[: -len(".front.log")] if front_log.endswith(".front.log") else front_log
    texts = {}
    for kind in ("front", "P", "D"):
        with open("%s.%s.log" % (stem, kind), errors="replace") as fh:
            texts[kind] = fh.read()
    m = _RX_FORM.search(texts["front"])
    if m is None:
        raise ValueError("%s: no WAKE-CREDIT P->D row with reference -- the form is "
                         "unnamed, no record" % front_log)
    name = _form._FRONT_LOG_RE.match(os.path.basename(stem + ".front.log"))
    tag = name.group("tag") if name else os.path.basename(stem)
    commit = name.group("tip") if name else None
    model = _form.log_identity(stem + ".front.log").model
    out = []
    for flip in range(int(max_flips)):
        try:
            rec = _wpd.pd_free0_from_logs(texts["P"], texts["D"], texts["front"],
                                          source="fnFL2%s/%d" % (tag[len("fnFL2"):], flip)
                                          if tag.startswith("fnFL2") else "%s/%d" % (tag, flip),
                                          flip=flip)
        except ValueError:
            if flip == 0:
                raise
            break
        rec.update(form_key=m.group(1), commit=commit, boot_tag=tag, model=model)
        out.append(rec)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("front_log")
    ap.add_argument("--append", action="store_true")
    ap.add_argument("--record", default=None)
    ns = ap.parse_args(argv)
    recs = records_from_boot(ns.front_log)
    for r in recs:
        print(json.dumps(r, sort_keys=True))
    if ns.append:
        from flliper.srt.pdflip import host_ledger

        path = ns.record or os.path.join(os.path.dirname(os.path.abspath(ns.front_log)),
                                         host_ledger.MEASURED_RECORD_NAME)
        for r in recs:
            host_ledger.append_measured_record(path, r)
        print("appended %d pd_free0 record(s) to %s" % (len(recs), path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
