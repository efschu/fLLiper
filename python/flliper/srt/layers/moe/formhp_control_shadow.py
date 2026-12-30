# SPDX-License-Identifier: Apache-2.0
"""formhp-r4div-1102 FORMHP-CONTROL SHADOW: the host keeps the tier map AS ANNOUNCED -- the boot map plus every map-changing table
record it sent, applied in order -- next to its live map. The peers hold exactly that announced map (they apply the same records with
the same ``apply_cells``), so the difference live - announced is, cell by cell, what the peers were never told.

Why (boot 851a05484 ``boot_weg2_..._1102_203908.D.log``): both peers raised ``FormhpTierMapDivergence: after table record 130 ...``;
the record itself was innocent (a fill of 130 experts). The host map had changed four seconds earlier without a record
(UNMAP-GUARD repair of 279 cells whose publish raised ``FormhpPublishBusy``) and nothing named it -- the analysis had to
rebuild the sequence from 1500 log lines. With the shadow:

* every send compares the host's live map (its host copy, ``ExpertTierMap.host_tables`` -- no device read) against the announced
  map after this record: a difference is named AT ONCE as ``FORMHP-CONTROL UNANNOUNCED record=<seq> cells=<n>`` with the first
  cells (layer / expert, live vs announced) and the last five records (seq, kind, job, cells, fingerprint, the sending call site);
* a peer's fingerprint mismatch (``HostControl.verify``) names the same: ``FORMHP-CONTROL DIVERGENCE``.

Decision-free: it never refuses, repairs or delays a record. ``FLLIPER_FORMHP_CONTROL_SHADOW=0`` = off. Cost: one numpy compare of the
three [L, E] host tables per record (~0.1 ms at 48 x 512), measured as ``check_ms`` in the FEATURE-EFFECT line ``control-shadow``.
"""
from __future__ import annotations

import collections
import logging
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

MARK = "FORMHP-CONTROL"
NAME = "control-shadow"
KEEP_RECORDS = 5
SHOW_CELLS = 8
_KIND_NAME = {0: "COMMIT", 1: "PREPARE", 2: "LAND"}


def shadow_on() -> bool:
    return str(os.environ.get("FLLIPER_FORMHP_CONTROL_SHADOW", "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def _np(t: Any) -> np.ndarray:
    if hasattr(t, "detach"):
        t = t.detach()
        if getattr(t, "device", None) is not None and t.device.type != "cpu":
            t = t.cpu()
        return t.numpy()
    return np.asarray(t)


def _site(skip: int = 3, depth: int = 3) -> str:
    """The sending call site: ``file:line:function`` of the ``depth`` frames above the control (cheap frame walk, no traceback)."""
    out = []
    try:
        f = sys._getframe(skip)
        while f is not None and len(out) < depth:
            out.append(f"{os.path.basename(f.f_code.co_filename)}:{f.f_lineno}:{f.f_code.co_name}")
            f = f.f_back
    except Exception:  # noqa: BLE001 -- an instrument
        pass
    return " <- ".join(out) or "?"


def _verdict(f: Any, win_s: float) -> Tuple[str, str, str]:
    """formhp-fefix-1109 (V74, decision): HARM stays for an unannounced host edit (near-miss of the tier-map race, FormhpTierMapDivergence) as well as
    for a peer divergence -- a watchman signal is never loosened while the defect is open; OK = records ran and every edit rode one; NO_EFFECT only
    for a window with no table record at all (the triggering event did not occur)."""
    from flliper.srt import feature_effect as fe

    c = f.counters
    bad = int(c.get("unannounced_records", 0))
    div = int(c.get("divergences", 0))
    rec = int(c.get("records", 0))
    ck = f.samples.get("check_ms", [])
    extra = (f"records={rec} unannounced_records={bad} unannounced_cells_max="
             f"{int(max(f.samples.get('metric', [0.0]) or [0.0]))} divergences={div} "
             f"check_ms_p90={fe.fmt(fe.pct(ck, 0.9)) if ck else '-'}")
    if bad or div:
        return "HARM", "the host map changed without a table record (peers diverge at the next record)", extra
    if not rec:
        return "NO_EFFECT", "no table record in the window", extra
    return "OK", "every host map edit rode a table record", extra


def _fe():
    try:
        from flliper.srt import feature_effect as fe
    except Exception:  # noqa: BLE001 -- no framework: no line
        return None
    if NAME not in fe._FEATURES:
        verdict = _verdict
        try:
            fe.register(NAME, "unannounced_cells_per_record", 0.0, 0.0,
                        cost="check_ms_per_record_(numpy_compare_of_the_host_copy)",
                        physics_src="an announced map is exact: every host edit rides a record", verdict_fn=verdict)
        except TypeError:  # an older framework without physics_src / verdict_fn
            fe.register(NAME, "unannounced_cells_per_record", 0.0, 0.0)
    return fe


class AnnouncedMap:
    """The announced map of one host control channel (see the module doc)."""

    def __init__(self, tier_map: Any, keep: int = KEEP_RECORDS):
        self.map = tier_map
        live = self._live()
        self.tabs = [np.array(x, copy=True) for x in live]
        self.ring: "collections.deque[Dict[str, Any]]" = collections.deque(maxlen=int(keep))
        self.n_records = 0
        self.n_unannounced = 0
        self.n_div = 0
        self._last_sig: Optional[Tuple[int, int]] = None

    # -- the two maps -------------------------------------------------------------------------------------------------
    def _live(self, device: bool = False) -> List[np.ndarray]:
        m = self.map
        ht = None if device else getattr(m, "host_tables", None)
        tabs = ht() if callable(ht) else (m.tier_of, m.slot_of, m.cpu_row)
        out = [_np(t) for t in tabs]
        # formhp-tiermap-1109 F4: the live map AS ANNOUNCED includes the cells of a record whose host edit is still posted (they ride a record the peers
        # applied; the host's tables take them at the post's confirm) -- a posted land is not "unannounced". Copies; any OTHER difference stays named.
        try:
            from flliper.srt.layers.moe import formhp_control as _fc

            pc = _fc.posted_cells_for(m, ht is not None and callable(ht))
            if pc is not None:
                out = [np.array(x, copy=True) for x in out]
                for col, t in zip((2, 3, 4), out):
                    t[pc[:, 0], pc[:, 1]] = pc[:, col].astype(t.dtype)
        except Exception:  # noqa: BLE001 -- an instrument
            pass
        return out

    def apply(self, cells: np.ndarray) -> None:
        """A map-changing record's cells, applied in order (the last write of a cell wins: ``apply_cells``' ``dedupe_last``)."""
        a = np.asarray(cells, np.int64).reshape(-1, 5)
        if not a.size:
            return
        for col, t in zip((2, 3, 4), self.tabs):
            t[a[:, 0], a[:, 1]] = a[:, col].astype(t.dtype)  # numpy: repeated indices -> the last assignment holds

    def diff(self, device: bool = False) -> List[Tuple[int, int, Tuple[int, int, int], Tuple[int, int, int]]]:
        """Cells where the live host map differs from the announced one: (layer, expert, live (tier, slot, row), announced).
        ``device``: read the device tables (the divergence report: a writer that bypassed the host copy shows too)."""
        lt, ls, lr = self._live(device)
        at, as_, ar = self.tabs
        mask = (lt != at) | (ls != as_) | (lr != ar)
        if not mask.any():
            return []
        out = []
        for l, e in zip(*np.nonzero(mask)):
            l, e = int(l), int(e)
            out.append((l, e, (int(lt[l, e]), int(ls[l, e]), int(lr[l, e])), (int(at[l, e]), int(as_[l, e]), int(ar[l, e]))))
        return out

    # -- hooks ----------------------------------------------------------------------------------------------------------
    def on_send(self, seq: int, kind: int, job: int, cells: np.ndarray, fp_after: bytes) -> None:
        """``HostControl.send`` after the record is numbered, before it is put: the record joins the announced map (COMMIT only),
        the live map is compared. Never raises."""
        t0 = time.perf_counter()
        try:
            a = np.asarray(cells, np.int64).reshape(-1, 5)
            if int(kind) == 0:
                self.apply(a)
            self.n_records += 1
            self.ring.append({"seq": int(seq), "kind": _KIND_NAME.get(int(kind), str(kind)), "job": int(job), "n": int(a.shape[0]),
                              "head": [tuple(int(x) for x in c) for c in a[:3]], "fp": bytes(fp_after).hex(), "site": _site(),
                              "t": time.time()})
            d = self.diff()
            ms = (time.perf_counter() - t0) * 1e3
            fe = _fe()
            if fe is not None:
                fe.count(NAME, "records")
                fe.observe(NAME, float(len(d)))
                fe.observe(NAME, ms, "check_ms")
            if d:
                self._unannounced(seq, d, fe)
            else:
                self._last_sig = None
        except Exception as exc:  # noqa: BLE001 -- an instrument never breaks a record
            logger.debug("%s shadow check failed: %s: %s", MARK, type(exc).__name__, exc)

    def _unannounced(self, seq: int, d: Sequence, fe: Any) -> None:
        sig = (len(d), hash(tuple(d[:SHOW_CELLS])))
        if sig == self._last_sig:
            return  # the same difference as at the record before: named once
        self._last_sig = sig
        self.n_unannounced += 1
        if fe is not None:
            fe.count(NAME, "unannounced_records")
        logger.error("%s UNANNOUNCED record=%d cells=%d: the host map holds cell(s) no table record carried (%s%s) -- the peers hold the "
                     "announced value and diverge at this record's ack; last %d records: %s (n=%d; FLLIPER_FORMHP_CONTROL_SHADOW)",
                     MARK, int(seq), len(d), self._cells_txt(d), " ..." if len(d) > SHOW_CELLS else "", len(self.ring),
                     self.records_txt(), self.n_unannounced)

    def on_divergence(self, seq: int, peer: int, got: bytes, expected: bytes) -> None:
        """``HostControl.verify``: a peer's fingerprint differs from the host's after record ``seq``. Never raises."""
        try:
            self.n_div += 1
            fe = _fe()
            if fe is not None:
                fe.count(NAME, "divergences")
            d = self.diff(device=True)
            logger.error("%s DIVERGENCE record=%d peer=%d peer_fp=%s host_fp=%s: live - announced = %d cell(s)%s%s; last %d records: %s",
                         MARK, int(seq), int(peer), bytes(got).hex(), bytes(expected).hex(), len(d), " (" if d else "",
                         (self._cells_txt(d) + (" ...)" if len(d) > SHOW_CELLS else ")")) if d else
                         " (none: the host map is the announced one -- the peer applied a record differently)",
                         len(self.ring), self.records_txt())
        except Exception as exc:  # noqa: BLE001
            logger.debug("%s divergence report failed: %s: %s", MARK, type(exc).__name__, exc)

    # -- text -----------------------------------------------------------------------------------------------------------
    @staticmethod
    def _cells_txt(d: Sequence) -> str:
        return ", ".join(f"L{l}/e{e} live={lv} announced={an}" for l, e, lv, an in d[:SHOW_CELLS])

    def records_txt(self) -> str:
        return " | ".join(f"#{r['seq']} {r['kind']} job={r['job']} cells={r['n']} head={r['head']} fp={r['fp']} site={r['site']}"
                          for r in self.ring)
