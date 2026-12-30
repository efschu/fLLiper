"""formhp-soloe1-1103 (review 96): the L3-DROP of the DETACHED Form B host takes the plain path with its E1, not the Form A
branch -- measured on its own line and switched on its own, so a boot judges it apart from C-hash.

WHAT CHANGES (unified_radix_cache ``_pdflip_l3_drop``). On the Form B host after the peer detach the R12 shadow still answers
``role() == "host"`` (the role plan stays installed), and the L3-DROP took the Form A branch (``_pdflip_l3_drop_forma``):
group-uniform verdicts, no E1 room check -- an ``l3_present`` device leaf left the device for L3 even with arena room. Here
(a world of one, no group to agree with) the plain L3-DROP runs instead:

* a leaf WITH children or WITH a device anchor (mamba / GDN state) keeps the Form A protection: not dropped here (``protected``)
  -- ``write_backup`` (with ``write_backup_anchor_only`` / ``pdflip_save_anchor_before_tombstone``), the UD-LAST hold of peel
  pass 1, UD-H / UD only in pass 2, exactly as the Form A branch left it (review 96 G1: a turn-end leaf carries a GDN anchor; a
  drop here would put the next turn on a shallower anchor and a long re-prefill);
* a childless leaf without a device anchor: E1 -- with arena room it is DEMOTED into L2 (copy-on-evict from the KV-stream host
  copy, the caller's ``write_backup``; ``demote``), under arena pressure it is dropped to L3 (``drop``).

THE PRICE (the S25 lesson: the arena runs fuller): every demote is a fresh claim. The line counts the fresh-write refusals for a
full arena (``#1421 BACKUP-REFUSED why=arena_claim|arena_room``) next to the demotes and the scheduler-thread ms of the eviction
write of an ``l3_present`` leaf (``copy_on_evict_ms``, from evict_rewrite_effect).

``FEATURE-EFFECT name=solo-e1`` (review 97 I1-I3): metric = PAGES of fresh writes the full arena refused in the window (target 0,
lower is better; written as the window's one sample at the window end, so p50 = p90 = max = the window's total and n = 1 --
never a 0 that only means "not observed"); ``arena_refusals`` (events), ``demote`` / ``demote_pages``, ``drop``, ``protected``
(once per node), copy_on_evict n / p50 / p90 / pages, and ``e1_switch`` -- the refusals are counted on the detached host with the
switch OFF too, so a boot with ``FLLIPER_FORMHP_SOLO_L3DROP_E1=0`` is the comparison base. Verdict IMPL_GAP only when the pages
E1 demoted in the window (the copy-on-evict pages, else the demote pages) COVER the refused pages (the demotes plausibly took the
room the fresh writes needed); a refusal without such demotes is not E1's (``OK``, named).

Switch ``FLLIPER_FORMHP_SOLO_L3DROP_E1`` (default ON); 0 = the Form A branch on the detached host as before."""
from __future__ import annotations

import logging
import os
import weakref
from typing import Any, Tuple

logger = logging.getLogger(__name__)

NAME = "solo-e1"
ENV = "FLLIPER_FORMHP_SOLO_L3DROP_E1"
ROUTES = ("demote", "drop", "protected")
#: review 97 I3: nodes already counted ``protected`` (weak: a node that leaves the tree leaves the set); ids for nodes that take
#: no weakref (bounded)
_PROTECTED = weakref.WeakSet()
_PROTECTED_IDS: set = set()
_PROTECTED_IDS_MAX = 1 << 16


def enabled() -> bool:
    return (os.environ.get(ENV, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def _fe():
    try:
        from flliper.srt import feature_effect as fe

        if NAME not in fe._FEATURES:
            fe.register(NAME, "arena_refusals_per_window", 0.0, None, cost="copy_on_evict_of_l3_present_leaves",
                        lower_is_better=True, physics_src="none(a_count:_fresh_writes_the_full_arena_refused)",
                        verdict_fn=_verdict)
        return fe
    except Exception:  # noqa: BLE001 -- an instrument
        return None


def _pct(v, q: float) -> float:
    v = sorted(v or [])
    if not v:
        return 0.0
    return float(v[min(len(v) - 1, int(q * (len(v) - 1) + 0.5))])


def _verdict(f: Any, win_s: float) -> Tuple[str, str, str]:
    c = f.counters
    ref = int(c.get("arena_refusals", 0))
    ref_pages = int(c.get("arena_refused_pages", 0))
    dem = int(c.get("demote", 0))
    dem_pages = int(c.get("demote_pages", 0))
    ms = f.samples.get("copy_on_evict_ms", [])
    coe_pages = int(sum(f.samples.get("copy_on_evict_pages", []) or [0]))
    # review 97 I1: the window's refused pages ARE the metric -- one sample, written into this window's snapshot before the
    # framework reads p50 / p90 / max / n (evaluate calls the verdict first; the list exists: every event observes it)
    m = f.samples.setdefault("metric", [])
    m[:] = [float(ref_pages)]
    f.seen["metric"] = 1
    covered = coe_pages if coe_pages else dem_pages
    extra = (f"e1_switch={int(enabled())} arena_refusals={ref} arena_refused_pages={ref_pages} demote={dem} demote_pages={dem_pages} "
             f"drop={int(c.get('drop', 0))} protected={int(c.get('protected', 0))} "
             f"copy_on_evict_n={len(ms)} copy_on_evict_ms_p50={_pct(ms, 0.5):.1f} copy_on_evict_ms_p90={_pct(ms, 0.9):.1f} "
             f"copy_on_evict_pages={coe_pages}")
    if ref_pages and covered >= ref_pages:
        return ("IMPL_GAP", f"{ref_pages} refused pages ({ref} fresh writes) for a full arena while E1 demoted {covered} pages "
                "into it -- the demotes cover the refusals", extra)
    if ref_pages:
        return ("OK", f"{ref_pages} refused pages, E1 demoted only {covered}: the refusals are not E1's", extra)
    return ("OK", f"{dem} demotes ({covered} pages), no arena refusal", extra)


def _touch_metric(fe) -> None:
    """Every event creates the window's metric list (one 0.0), which the verdict overwrites with the window total (I1)."""
    fe.observe(NAME, 0.0)


def _pages(node: Any) -> int:
    try:
        return len(getattr(node, "hash_value", None) or ())
    except Exception:  # noqa: BLE001
        return 0


def _first_protected(node: Any) -> bool:
    """review 97 I3: True the first time ``node`` is seen protected."""
    if node is None:
        return True
    try:
        if node in _PROTECTED:
            return False
        _PROTECTED.add(node)
        return True
    except TypeError:   # no weakref: by id, bounded
        k = id(node)
        if k in _PROTECTED_IDS:
            return False
        if len(_PROTECTED_IDS) >= _PROTECTED_IDS_MAX:
            _PROTECTED_IDS.clear()
        _PROTECTED_IDS.add(k)
        return True


def note_route(kind: str, node: Any = None) -> None:
    """``_pdflip_l3_drop`` on the detached host: ``demote`` (E1, room), ``drop`` (pressure), ``protected`` (children / anchor;
    once per node). Never raises."""
    try:
        fe = _fe()
        if fe is None or kind not in ROUTES:
            return
        if kind == "protected" and not _first_protected(node):
            return
        fe.count(NAME, kind)
        if kind == "demote":
            fe.count(NAME, "demote_pages", float(_pages(node)))
        _touch_metric(fe)
    except Exception:  # noqa: BLE001 -- an instrument on the eviction path
        pass


def note_arena_refusal(why: str, node: Any = None) -> None:
    """``UnifiedRadixCache._1421_refused``: a fresh write refused for want of arena room -- counted on the detached host with
    the switch ON and OFF (review 97 I2: a boot with E1 off is the comparison base), events and pages."""
    if str(why).split(":", 1)[0] not in ("arena_claim", "arena_room"):
        return
    try:
        from flliper.srt import formhp_detach as _fd

        if not _fd.host_is_detached():
            return
    except Exception:  # noqa: BLE001
        return
    fe = _fe()
    if fe is not None:
        fe.count(NAME, "arena_refusals")
        fe.count(NAME, "arena_refused_pages", float(_pages(node)))
        _touch_metric(fe)


def note_evict_write(node: Any, ms: float, written: int) -> None:
    """evict_rewrite_effect: the eviction write of an ``l3_present`` leaf on the detached host = a copy-on-evict demote."""
    if not written or not enabled() or not getattr(node, "l3_present", False):
        return
    try:
        from flliper.srt import formhp_detach as _fd

        if not _fd.host_is_detached():
            return
    except Exception:  # noqa: BLE001
        return
    fe = _fe()
    if fe is not None:
        fe.observe(NAME, float(ms), key="copy_on_evict_ms")
        fe.observe(NAME, float(_pages(node)), key="copy_on_evict_pages")
        _touch_metric(fe)
