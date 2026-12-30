# SPDX-License-Identifier: Apache-2.0
"""formhp-slotcost-1026 FORMHP-TIER-COST: what one MoE window costs on each tier (5090 host / 3080 peers / CPU), MEASURED on
the rig that boots, kept across boots, and handed to the next plan's per-layer slot counts (``formhp_layer_slots``).

WHY. The slot planner priced every layer with a SEED of per-lookup costs (formb21 SWAP-TUNE: host 0.9, peer 5.65, cpu 54
us per lookup) and no fixed part; the prior's meta carried no ``cost_lookup_us`` and no boot ever handed one in. formb31
(26.10.) measured a peer turn of ~106 us per layer at 8 rows (PEERGRAPH ``turn_layer_us``), a host-seen peer round
trip of ~121 us (GRAPHCLOCK ``peer_rtt_layer_us``) that barely moves with the rows, and a CPU round trip of ~0.6 ms per
layer (``cpu_rtt_ms`` / L) of which ~0.55 ms is the AVX2 call (``door_tier_us``) for ~6 cold experts -- the planner itself
said "CPU critical in 48 of 48 layers".

THE MODEL (per tier, per layer and decode window of R rows):  ``t = fixed x P(request) + per_expert x D``. ``D`` = the
distinct experts of that tier the window touches (a Marlin / AVX2 pass reads every touched expert once for all rows), ``P``
= the chance the tier has any entry in that window. The planner predicts D and P per layer from the heat prior at the
measured R (``formhp_layer_slots.WindowCurves``).

WHERE THE NUMBERS COME FROM (no hand values; every value names its source):

1. this rig's store -- ``FLLIPER_FORMHP_TIER_COST_FILE`` (default ``$FLLIPER_PDFLIP_EVIDENCE_DIR`` -- else the evidence mount
   /var/lib/htsglang/evidence like the heat dump -- ``/formhp-tier-cost.json``), one
   entry per (model fingerprint, NVML totals of the three cards, CPU model) -- the same keying idea as FORMHP-BOOT-MEASURE
   (wip/formhp-planer-rig-1026 @ 6467ca494: sha256 of config.json + safetensors index, card NVML totals); written by
   the host rank of every boot (below), so the next boot plans with what the last one measured;
2. otherwise ``formhp_layer_slots.branch_costs``: the explicit ``FLLIPER_FORMHP_TIER_COST_US`` override, the prior's meta
   ``cost_lookup_us``, else the formb21 seed (named).

THE MEASUREMENT AT RUNTIME (host rank, ``TierCostRecorder``): the executor observer hands every decode window's routed
counts per layer ([E], the captured window's device heat) -- every ``FLLIPER_FORMHP_GRAPHCLOCK_EVERY``-th decode round is
counted per tier with the LIVE tier table (distinct experts touched per tier and layer, whether the tier had any, the rows).
Every FORMHP-GRAPHCLOCK line hands the per-layer round trips of its sampled replays (``peer_rtt`` / ``cpu_rtt`` per layer,
``host_tier`` per window). Per layer the median time pairs with that layer's mean touched experts over the same interval:
48 points per line with the real per-layer spread of the cold and peer blocks -- a regression ``t = a P + b D``
(non-negative least squares over running sums) separates the fixed part from the per-expert part. The host's ``host_tier`` is
one sum per window: one point per line. A tier whose design has no spread (rank < 2) keeps the previous entry's numbers,
named ``kept``.

THE START VALUE FROM A BOOT LOG (``fit_from_log``, CLI ``python -m flliper.srt.formhp_tier_cost --from-log``): a log written
before this recorder existed has only line medians, so the split there comes from the instruments that already separate
work from overhead -- CPU: per expert = ``door_tier_us`` (the AVX2 call per request) / the measured distinct cold experts
per layer-round (FORMHP-ROUND ``cold_counts``), fixed = ``cpu_rtt`` per layer - ``door_tier_us`` (door, PCIe, flags); peer:
per expert = PEERGRAPH ``compute_layer_us`` / the expected touched experts per peer, fixed = ``peer_rtt_layer_us`` -
``compute_layer_us`` (BAR1 put, flags, write back); host: ``host_tier`` has no overhead instrument, all per expert. Each
named ``log:<how>`` in the entry.

Fremdprojekte: vLLM ``profile_run`` / sglang ``profile_max_num_token`` measure memory, not per-tier compute; Basalt
(jesdga95/basalt, MIT) prices peers by nominal bandwidth (``spread_experts``, taken/gbps) and MoE-Lightning / Fiddler /
HybriMoE (papers) model CPU-vs-GPU expert cost with a per-expert linear term from an offline profile. The linear
fixed + per-expert form is theirs; the per-layer pairing against this boot's own stamps is ours (no library offers it).
"""

from __future__ import annotations

import argparse
import collections
import copy
import hashlib
import json
import logging
import math
import os
import re
import tempfile
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

MARK = "FORMHP-TIER-COST"
TIERS = ("host", "peer", "cpu")
#: F3 (hostslots-flach-1106): the stored fresh-lend samples (MiB) per key -- the newest
LEND_SAMPLES_CAP = 32


# ---------------------------------------------------------------------------------------------------------------------------
# the store
# ---------------------------------------------------------------------------------------------------------------------------
EVIDENCE_MOUNT = "/var/lib/htsglang/evidence"
#: the origins of a store path, in the order :func:`store_path_info` tries them
ORIGIN_FILE, ORIGIN_EVIDENCE_ENV, ORIGIN_EVIDENCE_MOUNT, ORIGIN_TEMP = ("explicit-file", "FLLIPER_PDFLIP_EVIDENCE_DIR", "evidence-mount", "tempdir-FALLBACK")
#: filesystems a container loses with itself (a path on one of them is gone with the next boot's container)
_VOLATILE_FS = ("overlay", "tmpfs", "ramfs", "aufs")
STORE_MARK = "FORMHP-COST-STORE"


def evidence_dir_info(env: Optional[Mapping[str, str]] = None) -> Tuple[str, str]:
    """(dir, origin) of the boot's evidence directory -- the one place the heat dump, FORMHP-BOOT-MEASURE, the room price and the VRAM
    ledger write to: ``$FLLIPER_PDFLIP_EVIDENCE_DIR``, else the evidence mount ``/var/lib/htsglang/evidence`` if it exists, else (origin
    ``tempdir-FALLBACK``: volatile in a container, :func:`volatile_reason` names it loudly) the temp dir. Resolved per call, never cached."""
    env = os.environ if env is None else env
    base = str(env.get("FLLIPER_PDFLIP_EVIDENCE_DIR", "") or "").strip()
    if base:
        return base, ORIGIN_EVIDENCE_ENV
    if os.path.isdir(EVIDENCE_MOUNT):
        return EVIDENCE_MOUNT, ORIGIN_EVIDENCE_MOUNT
    return tempfile.gettempdir(), ORIGIN_TEMP


def store_path_info(env: Optional[Mapping[str, str]] = None, name: str = "formhp-tier-cost.json",
                    file_env: str = "FLLIPER_FORMHP_TIER_COST_FILE") -> Tuple[str, str]:
    """(path, origin) of the store ``name``: the explicit ``file_env`` path if set, else ``name`` in the evidence directory."""
    env = os.environ if env is None else env
    p = str(env.get(file_env, "") or "").strip() if file_env else ""
    if p:
        return p, ORIGIN_FILE
    base, origin = evidence_dir_info(env)
    return os.path.join(base, name), origin


def store_path(env: Optional[Mapping[str, str]] = None) -> str:
    return store_path_info(env)[0]


def _unescape_mount(field: str) -> str:
    """mountinfo writes space, tab, newline and backslash of a mount point as three-digit octal escapes (``\\040``): decode every one."""
    return re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), field)


def _in_container() -> bool:
    return os.path.exists("/.dockerenv") or os.path.exists("/run/.containerenv")      # docker / podman


def _mount_of(path: str, mountinfo: str = "/proc/self/mountinfo") -> Tuple[str, str]:
    """(mount point, fstype) of the longest mount point containing ``path`` ('', '' when unreadable)."""
    try:
        real = os.path.realpath(path)
        best = ("", "")
        with open(mountinfo) as fh:
            for line in fh:
                head, _, tail = line.partition(" - ")
                f = head.split()
                mp = _unescape_mount(f[4]) if len(f) > 4 else ""
                fst = tail.split()[0] if tail.split() else ""
                if mp and (real == mp or real.startswith(mp.rstrip("/") + "/")) and len(mp) >= len(best[0]):
                    best = (mp, fst)
        return best
    except OSError:
        return "", ""


def volatile_reason(path: str, origin: str = "", mountinfo: str = "/proc/self/mountinfo") -> str:
    """'' when ``path`` survives the container (a bind mount / a real filesystem), else why it does not: the tempdir fallback, a path on the
    container's own root overlay or on a tmpfs. An unreadable mount table says '' (nothing is claimed)."""
    if origin == ORIGIN_TEMP:
        return "no evidence directory (FLLIPER_PDFLIP_EVIDENCE_DIR unset, no /var/lib/htsglang/evidence): the temp dir"
    d = os.path.dirname(os.path.abspath(path)) or "."
    mp, fst = _mount_of(d, mountinfo)          # realpath + prefix match: works for a directory that does not exist yet
    if not mp:
        return ""
    if fst in _VOLATILE_FS or (mp == "/" and _in_container()):
        return f"{d} is on {fst or 'the root fs'} mounted at {mp} (a container's own layer / tmpfs dies with it)"
    return ""


def _migrate_orphan_seed(env: Mapping[str, str], new_path: str, emit: Any) -> str:
    """Before formhp-cost-store-1107 the class seed lived BESIDE the tier-cost file. A seed there (a persistent FLLIPER_FORMHP_TIER_COST_FILE) that the
    new location does not have yet is copied once and named; an existing new seed is never overwritten. Returns the old path when migrated, else ''."""
    import shutil

    try:
        tfile = str(env.get("FLLIPER_FORMHP_TIER_COST_FILE", "") or "").strip()
        if not tfile or str(env.get("FLLIPER_FORMHP_CLASS_COST_SEED_FILE", "") or "").strip():
            return ""
        old = os.path.join(os.path.dirname(tfile) or ".", "formhp-class-seed.json")
        if os.path.abspath(old) == os.path.abspath(new_path) or not os.path.isfile(old) or os.path.exists(new_path):
            return ""
        os.makedirs(os.path.dirname(new_path) or ".", exist_ok=True)
        tmp = f"{new_path}.migrate.{os.getpid()}"
        try:
            shutil.copyfile(old, tmp)
            os.replace(tmp, new_path)          # atomic: no truncated seed is ever left at the new path
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
        emit(f"{STORE_MARK} MIGRATED class seed {old} -> {new_path} (the seed no longer lives beside FLLIPER_FORMHP_TIER_COST_FILE)")
        return old
    except Exception as exc:  # noqa: BLE001 -- an instrument
        logger.debug("%s seed migration failed: %s", STORE_MARK, exc)
        return ""


def announce_store(emit: Any = None, env: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """Once per boot (the recorder's arming): where the cost stores live and whether they survive the container. One ON line with the paths
    and their origins; a WARNING-ON line ``FORMHP-COST-STORE EPHEMERAL path=... (fits are lost at the next boot)`` plus a FEATURE-EFFECT
    observation (``cost-store`` key ``ephemeral_stores``, target 0) for every store on a volatile path. Never raises, never gates.
    ``FLLIPER_FORMHP_COST_STORE_GUARD=0`` = emergency brake (no lines)."""
    env = os.environ if env is None else env
    out: Dict[str, Any] = {"stores": {}, "ephemeral": []}
    try:
        if str(env.get("FLLIPER_FORMHP_COST_STORE_GUARD", "1") or "1").strip().lower() in ("0", "false", "no", "off"):
            return out
        emit = emit if emit is not None else logger.info
        from flliper.srt import formhp_class_cost as _cc

        stores = {"tier-cost": store_path_info(env), "class-seed": (_cc.seed_path(env), _cc.seed_origin(env))}
        out["migrated"] = _migrate_orphan_seed(env, stores["class-seed"][0], emit)
        bad = []
        for nm, (p, origin) in stores.items():
            why = volatile_reason(p, origin)
            out["stores"][nm] = {"path": p, "origin": origin, "volatile": why}
            if why:
                bad.append(nm)
                msg = (f"{STORE_MARK} EPHEMERAL path={p} store={nm} origin={origin} ({why}; fits are lost at the next boot -- the next plan "
                       "starts from the initial constants again; put it on the evidence mount: unset FLLIPER_FORMHP_TIER_COST_FILE / "
                       "FLLIPER_FORMHP_CLASS_COST_SEED_FILE or point them under $FLLIPER_PDFLIP_EVIDENCE_DIR)")
                logger.warning(msg)
        out["ephemeral"] = bad
        emit(f"{STORE_MARK} ON: " + "; ".join(f"{nm}={p} [{origin}{', EPHEMERAL' if nm in bad else ', persistent'}]"
                                               for nm, (p, origin) in stores.items())
             + " (the stores of the learned costs: they must survive the container, the next boot's plan reads them; "
               "FLLIPER_FORMHP_COST_STORE_GUARD=0 = no lines)")
        try:
            from flliper.srt import feature_effect as _fe

            _fe.register("cost-store", "ephemeral_stores", 0.0, 0.0, lower_is_better=True,
                         cost="one mount-table read at the recorder's arming; no round-path cost",
                         physics_src="learned_costs_must_survive_the_boot_that_measured_them")
            _fe.observe("cost-store", float(len(bad)))
        except Exception:  # noqa: BLE001 -- an instrument
            pass
    except Exception as exc:  # noqa: BLE001 -- an instrument
        logger.debug("%s announce failed: %s", STORE_MARK, exc)
    return out


def model_fingerprint(model_dir: str, experts: bool = True) -> str:
    """FORMHP-BOOT-MEASURE's recipe, and since nemochonk-1219 (e5) its ONE implementation (``formhp_boot_measure.model_fingerprint``:
    sha256 over the checkpoint's identity files -- ``config.json`` + ``model.safetensors.index.json``, bit-identical to every key
    stored so far; a Mistral-format checkpoint ``params.json`` + ``consolidated.safetensors.index.json``); '' if none."""
    from flliper.srt import formhp_boot_measure as _fbm

    return _fbm.model_fingerprint(model_dir, experts)


def cpu_name(path: str = "/proc/cpuinfo") -> str:
    """The CPU model (``model name`` of /proc/cpuinfo) as a key part: the CPU tier's cost is this CPU's."""
    try:
        with open(path) as fh:
            for line in fh:
                if line.lower().startswith("model name"):
                    return re.sub(r"[^A-Za-z0-9.+-]+", "-", line.split(":", 1)[1].strip()).strip("-")
    except OSError:
        pass
    return "cpu-unknown"


def key_of(model_fp: str, cards_mib: Sequence[int], cpu: str, arith: str = "") -> str:
    """formhp-zca16-1029 (Q1 SOLL 2): ``arith`` = the CPU tier's arithmetic (``w4a16`` / ``q8_0``) -- a cost measured under another
    arithmetic is another key (W4A16 is 17-27 % dearer per expert at T >= 4 than Q8_0, commit 1131d9447). Empty = the old key."""
    base = f"{model_fp}/{'+'.join(str(int(c)) for c in cards_mib)}MiB/{cpu}"
    return f"{base}/{arith}" if arith else base


def cpu_arith() -> str:
    """The CPU tier's arithmetic of this process as a key part (``w4a16`` / ``q8_0``); '' when it cannot be told (bare tests)."""
    try:
        from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as _k

        if _k.tier_kernel() == _k.KERNEL_EXT:  # formhp-expfmt-gguf-1030: a format's own row kernel prices its own key
            return "ext-" + str(_k._cpu_word())
        return "w4a16" if _k.tier_is_w4a16() else "q8_0"
    except Exception:  # noqa: BLE001 -- includes FormhpW4A16Failed: the caller's boot stops elsewhere by name
        return ""


def _load(path: str) -> Dict[str, Any]:
    try:
        with open(path) as fh:
            got = json.load(fh)
    except (OSError, ValueError):
        return {}
    return got if isinstance(got, dict) else {}


def lookup(key: str, path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    ent = _load(path or store_path()).get(key)
    if not isinstance(ent, dict) or not all(isinstance(ent.get(t), dict) for t in TIERS):
        return None
    return ent


def lookup_same_checkpoint_name(key: str, model_dir: str, path: Optional[str] = None
                                ) -> Optional[Tuple[str, Dict[str, Any]]]:
    """An entry of the SAME checkpoint dir name on the same cards and CPU under another fingerprint (the store was seeded
    from a metadata copy of the checkpoint): (its key, entry) or None. Named by the caller, never silent."""
    suffix = key.split("/", 1)[1] if "/" in key else ""
    name = os.path.basename(os.path.normpath(model_dir or ""))
    if not suffix or not name:
        return None
    for k, ent in sorted(_load(path or store_path()).items()):
        if (k != key and k.endswith("/" + suffix) and isinstance(ent, dict)
                and os.path.basename(os.path.normpath(str(ent.get("model", "")))) == name
                and all(isinstance(ent.get(t), dict) for t in TIERS)):
            return k, ent
    return None


def write_entry(key: str, entry: Mapping[str, Any], path: Optional[str] = None) -> bool:
    """Replace ``key``'s entry atomically (tmp + rename); True when written."""
    path = path or store_path()
    data = _load(path)
    data[key] = dict(entry)
    d = os.path.dirname(path) or "."
    try:
        os.makedirs(d, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".formhp-tier-cost-", dir=d)
        with os.fdopen(fd, "w") as fh:
            json.dump(data, fh, indent=1, sort_keys=True)
        os.chmod(tmp, 0o644)  # mkstemp's 0600 would hide the store from a boot running as another user
        os.replace(tmp, path)
    except OSError as exc:
        logger.warning("%s: store %s not written: %s", MARK, path, exc)
        return False
    return True


def entry_unidentified(entry: Mapping[str, Any]) -> str:
    """nemochonk-1219 (e10): '' = the stored entry prices every tier; else why it is no measurement the plan may price with -- a tier
    whose per-expert term is not positive. The fit is ``t = a P + b D`` with ``a, b >= 0``: ``b = 0`` is what the solver returns when
    the points do not tell "per touched expert" from "per request" (every sampled window touched the same few experts), and the FIRST
    write of a key is not held back by the evidence bound (§35: "when nothing is stored: the first measurement"). Device 19.12.2026,
    the first boot of Mistral Large 5 with a key: ``FORMHP-TIER-COST host=92.83+0/expert(fit n=3 ...) peer=168.3+0.2129/expert
    (fit n=84 ...) cpu=316.9+0/expert(fit n=84 ...)`` -- a CPU tier that costs NOTHING per expert; the next boot's layer slots and the
    prefill split would have been priced with it. Every entry of the Qwen operation has three positive terms (e.g. host 45.4+0.2926,
    peer 65.45+0.5545, cpu 118.4+64.52): nothing changes for it."""
    try:
        bad = [t for t in TIERS if not float((entry.get(t) or {}).get("per_expert_us", 0) or 0) > 0.0]
    except (TypeError, ValueError, AttributeError):
        return "unreadable"
    return ("no positive per-expert term for " + " / ".join(
        f"{t} ({float((entry.get(t) or {}).get('fixed_us', 0) or 0):.4g}+{float((entry.get(t) or {}).get('per_expert_us', 0) or 0):.4g}/expert, "
        f"n={float((entry.get(t) or {}).get('n', 0) or 0):g})" for t in bad)) if bad else ""


def card_tiers_without_slope(entry: Mapping[str, Any], num_layers: Optional[int] = None) -> Dict[str, str]:
    """nemochonk-1219 (e18): the CARD tiers ("host" / "peer") of a stored entry whose per-expert term is NOT a measurement, each with
    its reason; {} = both are. A term is measured when it is positive AND told apart from zero by the entry's own evidence: the
    running sums the entry carries (§35) give the term's standard error (:meth:`Fit2.stderr_b`, the points of one GRAPHCLOCK line
    counted as ONE line for the peers -- ``num_layers`` points a line) and it must reach the two-sided 95 % t quantile of its lines
    (``formhp_swap_tune.t_quantile``, the measure the swap tuner resolves two classes' prices with). An entry without sums (written
    before §35), or with sums that give no standard error, is taken at its word: positive = measured, as ever -- a term is named
    only when its own evidence says it is not told apart from zero. The peers' test needs ``num_layers``; without it only the sign
    is asked (the plan passes it).

    The entries this decides (computed 20.12.2026 from the stores): the Qwen operation's of 18.12. -- host 45.4+0.2926 (se 0.071,
    4.1 se), peer 65.45+0.5545 (se 0.142 at 48 layers, 3.9 se): MEASURED, its plan is untouched. Mistral Large 5's of 20.12. --
    host 161.8+0 (the free fit's slope -1.34 +- 1.21 over 18 lines), peer 148.5+0.8625 (0.24 +- 2.18 over 18 lines): neither."""
    out: Dict[str, str] = {}
    for t in ("host", "peer"):
        ent = entry.get(t) if isinstance(entry, Mapping) else None
        if t == "peer" and not (num_layers and int(num_layers) > 0):
            why = slope_unmeasured(ent, None)       # the lines of the peers' points are not known here: the sign alone
        else:
            why = slope_unmeasured(ent, 1.0 if t == "host" else float(int(num_layers)))
        if why:
            out[t] = why
    return out


def slope_unmeasured(ent: Any, per_line: Optional[float]) -> str:
    """nemochonk-1219 (e18, e24): '' when the per-expert term of ONE stored tier / class entry is a measurement, else why not -- positive AND
    told apart from zero by the entry's own sums (``per_line`` points of one GRAPHCLOCK line count as ONE line: 1 for the host, the layers for
    a partner; None = the sign alone). An entry without sums (before §35) or with sums that give no standard error is taken at its word.
    The ONE rule of :func:`card_tiers_without_slope` (the plan) and the buffer swap's heat gate (``formhp_bufswap_exec``)."""
    if not isinstance(ent, Mapping):
        return "no entry for this tier"
    try:
        a, b, n = float(ent.get("fixed_us", 0) or 0), float(ent.get("per_expert_us", 0) or 0), float(ent.get("n", 0) or 0)
    except (TypeError, ValueError):
        return "unreadable"
    if not b > 0.0:
        return f"{a:.4g}+{b:.4g}/expert, n={n:g}: no positive per-expert term"
    f = Fit2.from_list(ent.get("sums")) if ent.get("sums") is not None else None
    if f is None or per_line is None:
        return ""                                   # an entry of before §35 (no sums) / no line count: positive = measured, as ever
    sd = f.stderr_b(float(per_line))
    if sd is None:
        return ""                                   # sums that give no standard error (a kept number beside points without spread): at its word
    from flliper.srt.layers.moe.formhp_swap_tune import t_quantile

    se, df = float(sd[0]), float(sd[1])
    q = float(t_quantile(df))
    if not b >= q * se:
        return (f"{a:.4g}+{b:.4g}/expert, n={n:g}: the per-expert term is not told apart from zero (se {se:.4g} over "
                f"{f.n / float(per_line):.1f} lines, it needs {q:.3g} se)")
    return ""


def costs_from_entry(entry: Mapping[str, Any], key: str = "", path: str = "", num_layers: Optional[int] = None,
                     cpu_seed: Optional[Tuple[float, float]] = None):
    """The plan's costs from a stored entry -- PER TIER (nemochonk-1219, e18; e10 threw the whole entry away when ONE tier had no
    positive per-expert term, and with it the tiers that were measured): the numbers are the entry's; a card tier without a measured
    slope is NAMED in ``unpriced`` (:func:`card_tiers_without_slope` -- the layer-slot planner then keeps the card tiers' rows in
    proportion to the cards, ``formhp_layer_slots.card_split_unpriced``); a CPU tier without a positive per-expert term (a cold
    expert that costs nothing: e10's device case ``cpu=316.9+0/expert``) takes ``cpu_seed`` = (per expert, fixed) when given, named."""
    from flliper.srt.formhp_layer_slots import BranchCosts

    how = ", ".join(f"{t} {entry[t].get('status', '?')}" for t in TIERS)
    bad = card_tiers_without_slope(entry, num_layers)
    cpu_us, cpu_fx = float(entry["cpu"]["per_expert_us"]), float(entry["cpu"]["fixed_us"])
    note = ""
    if not cpu_us > 0.0 and cpu_seed is not None:
        note = (f"; cpu {cpu_fx:.4g}+{cpu_us:.4g}/expert (n={float(entry['cpu'].get('n', 0) or 0):g}) has no positive per-expert term: "
                f"the cpu tier is priced with the seed {float(cpu_seed[1]):.4g}+{float(cpu_seed[0]):.4g}/expert")
        cpu_us, cpu_fx = float(cpu_seed[0]), float(cpu_seed[1])
    return BranchCosts(
        float(entry["host"]["per_expert_us"]), float(entry["peer"]["per_expert_us"]), cpu_us,
        float(entry["host"]["fixed_us"]), float(entry["peer"]["fixed_us"]), cpu_fx,
        f"measured: {MARK} {os.path.basename(path) or 'store'} boot={entry.get('boot', '?')} ({how}){note}",
        max(1, int(round(float(entry.get("rows", 1))))), key, unpriced=tuple(sorted(bad.items())))


#: a stored per-expert cost further than this factor from the format's measured kernel cost is no measurement of that kernel
PLAN_SEED_FACTOR = 4.0


def entry_unfit_for_plan(entry: Mapping[str, Any]) -> Optional[str]:
    """formhp-exl3-1121 (cost 2): why a store entry must NOT price this boot's slot plan -- or None (it may). Only for a boot whose expert FORMAT
    has a measured seed (``formhp_layer_slots.format_seed_costs``: EXL3); every other format plans from its entry as before.

    FINDING boot X3A32 (22.11.): the store set up anew (cost 1) had the entry of X3A30's ONE boot, and the plan was priced with it -- "host
    93.74+0/expert peer 104.4+0.8577/expert ... measured: ... boot=541f89d15353 (host fit, peer fit, cpu fit)", the host's slots spread flat over the
    layers ([118..234], the seed's plan: [112..441]). The runtime fit sees the partners' round trip from the 5090's own clock: a partner that is in
    before the 5090 looked reads as "fixed, 0 an expert" (X3A32's own entry: peer 137.6+0), and the host's fit rests on 13-14 lines of one load. The
    kernels' cost curve is measured on the card (20 us + 1.70 an expert on the 5090, 35 + 4.68 on a 3080: the seed).
      * an entry of ANOTHER code revision prices nothing (§51b's rule for the carried sums, here for the plan: other kernels, other costs);
      * a host or partner cost per expert that is 0 or further than ``PLAN_SEED_FACTOR`` from the seed's is not a measurement of that kernel."""
    try:
        from flliper.srt.formhp_layer_slots import format_seed_costs

        seed = format_seed_costs()
    except Exception:  # noqa: BLE001 -- no seed readable: the entry as before
        seed = None
    if seed is None:
        return None
    mine, theirs = code_rev(), str(entry.get("rev", "") or "")
    if mine and theirs and mine != theirs:
        return f"it is of code revision {theirs}, this boot is {mine}"
    for tier, want in (("host", float(seed.host_us)), ("peer", float(seed.peer_us))):
        try:
            got = float(entry[tier]["per_expert_us"])
            fixed = float(entry[tier]["fixed_us"])
        except Exception:  # noqa: BLE001 -- an entry without the tier: not usable
            return f"it has no {tier} fit"
        if not (want / PLAN_SEED_FACTOR <= got <= want * PLAN_SEED_FACTOR):
            return (f"its {tier} fit {fixed:.4g}+{got:.4g}/expert us is not the kernel's cost (measured on the card: {want:.4g}/expert; a fit outside "
                    f"x{PLAN_SEED_FACTOR:g} of it is the 5090's own clock, not the kernel)")
    return None


def plan_key(model_dir: str, cards_mib: Sequence[int]) -> str:
    fp = model_fingerprint(model_dir) if model_dir else ""
    return key_of(fp, cards_mib, cpu_name(), cpu_arith()) if fp else ""


def _stored_rows_note(ent: Any) -> str:
    """v16: what the store says about its writers' decode rows -- the legacy ``rows`` field (the LAST writer's median) and the per-rows records
    (``by_rows``) -- named next to the plan's rows, never used as them. '' when the entry says nothing."""
    if not isinstance(ent, Mapping):
        return ""
    parts = []
    if ent.get("rows") is not None:
        parts.append(f"the store's last writer ran {ent.get('rows')} rows")
    br = ent.get("by_rows")
    if isinstance(br, Mapping) and br:
        try:
            parts.append("records at " + ", ".join(str(k) for k in sorted(int(k) for k in br)) + " rows (by_rows)")
        except (TypeError, ValueError):
            pass
    return f" ({'; '.join(parts)}: not the plan's)" if parts else ""


def _at_plan_rows(c: Any, rows_hint: Optional[int], rows_how: str = "", ent: Any = None) -> Any:
    """nemochonk-1220 (v16):
    the costs priced at the BOOT's decode rows ``rows_hint`` (``formhp_rows.plan_rows``: the
    launch's seats x verify width), whatever rows the source carried -- a store entry's ``rows`` is the median of the boot that wrote it LAST
    (4 after a quiet boot, 8 after a busier one), a prior meta's the boot that wrote the prior, a seed's its dataclass default 1 (§71 F1). No
    hint (a caller without a boot): the source's rows, as before."""
    import dataclasses

    if rows_hint is None or int(rows_hint) < 1:
        return c
    r = int(rows_hint)
    how = rows_how or f"{r} rows"
    if int(c.rows) == r:
        note = _stored_rows_note(ent)
        return dataclasses.replace(c, source=f"{c.source}; window at {how}{note}") if note else c
    return dataclasses.replace(c, rows=r, source=f"{c.source}; priced at {how}, not at the {int(c.rows)} rows the source carried{_stored_rows_note(ent)}")


def _explicit_rows(env: Mapping[str, str]) -> bool:
    """The operator's ``FLLIPER_FORMHP_TIER_COST_US`` names its rows (the 7th number): his word stands."""
    raw = str(env.get("FLLIPER_FORMHP_TIER_COST_US", "") or "")
    return len([x for x in raw.split(",") if x.strip()]) >= 7


def plan_costs(prior_path: str, model_dir: str, cards_mib: Sequence[int], env: Optional[Mapping[str, str]] = None,
               rows_hint: Optional[int] = None, num_layers: Optional[int] = None, rows_how: str = ""):
    """The costs the slot planner uses: the explicit ``FLLIPER_FORMHP_TIER_COST_US`` override, else this rig's store entry for
    (model, cards, CPU), else the prior meta / the named seed. The result always carries the store key (when the model is
    known), so the host's recorder writes this boot's measurement under it. §71 (hostslots-flach-1106 F1): the SEED carries
    ``rows=1`` by its dataclass default -- the plan then priced every layer at ONE decode row ("cpu-light 48 of 48 layers" in 230dz
    while its own tier-cost fits ran at 8-24 rows, where the CPU tier is critical in every layer). nemochonk-1220 (v16): ``rows_hint``
    (the boot's decode rows, ``formhp_rows.plan_rows`` via ``formhp_construct._plan_rows``; ``rows_how`` its words) prices EVERY source at the
    boot's operating point -- the measured entry too, whose ``rows`` was the last writer's (:func:`_at_plan_rows`); only an explicit override
    that names its rows keeps them."""
    import dataclasses

    from flliper.srt.formhp_layer_slots import branch_costs

    env = os.environ if env is None else env
    key = plan_key(model_dir, cards_mib)
    if str(env.get("FLLIPER_FORMHP_TIER_COST_US", "") or "").strip():
        c = dataclasses.replace(branch_costs(prior_path, env), key=key)
        return c if _explicit_rows(env) else _at_plan_rows(c, rows_hint, rows_how)
    path = store_path(env)
    ent = lookup(key, path) if key else None
    unfit = entry_unfit_for_plan(ent) if ent is not None else None   # formhp-exl3-1121 (cost 2): only a format with its own measured seed (EXL3)
    if unfit is not None:
        # formhp-exl3-1121 (cost 2): the entry exists but must not price this boot's plan -- the format's measured seed does, the reason named in the plan line
        c = branch_costs(prior_path, env)
        if rows_hint is not None and int(rows_hint) > int(c.rows) and str(c.source).startswith("seed"):
            c = dataclasses.replace(c, rows=int(rows_hint), source=f"{c.source}; priced at {int(rows_hint)} rows = the boot's decode window")
        return dataclasses.replace(c, source=f"{c.source}; {MARK} entry of boot {ent.get('boot', '?')} NOT used: {unfit}", key=key)
    thin = ""
    if ent is not None:
        # nemochonk-1219 (e18): the entry prices PER TIER -- a measured tier keeps its numbers whatever the others are; the card tiers
        # without a measured slope are named in ``unpriced`` (no priced card split), a CPU tier without a positive term takes the seed
        try:
            seed = branch_costs(prior_path, env)
            c = costs_from_entry(ent, key, path, num_layers=num_layers, cpu_seed=(float(seed.cpu_us), float(seed.cpu_fixed_us)))
            thin = entry_unidentified(ent)
            if thin:
                c = dataclasses.replace(c, source=f"{c.source}; {thin} -- the recorder goes on under the key")
            return _at_plan_rows(c, rows_hint, rows_how, ent)
        except (KeyError, TypeError, ValueError, AttributeError):
            thin = entry_unidentified(ent) or "unreadable"
    alias = lookup_same_checkpoint_name(key, model_dir, path) if (key and not thin) else None
    if alias is not None and not entry_unidentified(alias[1]):
        other, ent = alias
        c = costs_from_entry(ent, key, path, num_layers=num_layers)
        c = dataclasses.replace(c, source=f"{c.source}; entry {other} = same checkpoint dir name, cards and CPU, other "
                                "fingerprint (config/index bytes differ) -- this boot re-measures under its own key")
        return _at_plan_rows(c, rows_hint, rows_how, ent)
    c = branch_costs(prior_path, env)
    why = (f"the {MARK} entry for {key} in {path} is no measurement yet ({thin}): the plan prices with the seed, the recorder goes on "
           "under the key" if thin else
           f"no {MARK} entry for {key} in {path}" if key else f"no {MARK} key (no checkpoint dir)")
    c = _at_plan_rows(c, rows_hint, rows_how)   # §71 F1: the seed's dataclass default is 1 row; v16: a prior meta's rows are its writer's
    return dataclasses.replace(c, source=f"{c.source}; {why}", key=key)


# ---------------------------------------------------------------------------------------------------------------------------
# the fit: t = a P + b D, a, b >= 0, over running sums
# ---------------------------------------------------------------------------------------------------------------------------
@dataclass
class Fit2:
    """Running sums of ``y = a p + b d`` (no intercept: ``p`` carries the fixed part) and its non-negative least squares."""

    n: float = 0  # float since §35: a carried store fit enters weighted by its age
    spp: float = 0.0
    spd: float = 0.0
    sdd: float = 0.0
    spy: float = 0.0
    sdy: float = 0.0
    syy: float = 0.0
    #: k46e (point 4): the data version box of the recorder whose prices read this fit (not a field: eq / repr / asdict / the store see
    #: the sums only); ``add`` / ``merge`` move it (:meth:`TierCostRecorder.data_key`) AFTER the sums. A box, not the recorder: the clock's
    #: side thread works on a shallow copy of the recorder (``on_clock``) -- the copy and the original share the fits AND the box
    _vbox = None

    def add(self, p: float, d: float, y: float) -> None:
        if not (np.isfinite(p) and np.isfinite(d) and np.isfinite(y)):
            return
        self.n += 1
        self.spp += p * p
        self.spd += p * d
        self.sdd += d * d
        self.spy += p * y
        self.sdy += d * y
        self.syy += y * y
        vb = self._vbox
        if vb is not None:
            vb[0] += 1

    def _sse(self, a: float, b: float) -> float:
        return (self.syy - 2.0 * (a * self.spy + b * self.sdy) + a * a * self.spp + 2.0 * a * b * self.spd
                + b * b * self.sdd)

    def to_list(self) -> List[float]:
        """§35: the running sums for the store (the next boot carries them, weighted by age)."""
        return [round(float(v), 6) for v in (self.n, self.spp, self.spd, self.sdd, self.spy, self.sdy, self.syy)]

    @classmethod
    def from_list(cls, xs: Any, w: float = 1.0) -> Optional["Fit2"]:
        """The store's sums times ``w`` (0 < w <= 1); None for anything that is not seven finite numbers."""
        try:
            v = [float(x) for x in xs]
        except (TypeError, ValueError):
            return None
        if len(v) != 7 or not all(np.isfinite(v)) or v[0] <= 0 or w <= 0:
            return None
        f = cls()
        f.n, f.spp, f.spd, f.sdd, f.spy, f.sdy, f.syy = (x * float(w) for x in v)
        return f

    def merge(self, other: "Fit2") -> None:
        self.n += other.n
        self.spp += other.spp
        self.spd += other.spd
        self.sdd += other.sdd
        self.spy += other.spy
        self.sdy += other.sdy
        self.syy += other.syy
        vb = self._vbox
        if vb is not None:
            vb[0] += 1

    def identified(self) -> bool:
        """At least three points and a design of rank two (``d`` not a multiple of ``p``): numerical rank, no knob."""
        det = self.spp * self.sdd - self.spd * self.spd
        return self.n >= 3 and self.spp > 0 and self.sdd > 0 and det > 1e-9 * self.spp * self.sdd

    def stderr_b(self, per_line: float = 1.0) -> Optional[Tuple[float, float]]:
        """formhp-tiercost-class-1107: ``(se, df)`` of the per-expert term ``b`` of the solution. OLS form ``s^2 spp / det`` with ``s^2`` = residual
        sum of squares / (n - 2), times ``per_line`` and with ``df = n / per_line - 2``: the points of ONE GRAPHCLOCK line are correlated (a peer
        / cpu fit gets one point per layer, 48 per line, from the same replays), so the evidence is the number of LINES, not of points
        (review F3). None for an unidentified fit or fewer than three lines' worth. How far two classes' per-expert costs can be told apart is
        decided by this, not by the sign of a noisy difference."""
        ab = self.solve()
        pl = max(1.0, float(per_line))
        lines = self.n / pl
        if ab is None or self.n <= 2 or lines - 2.0 < 1.0:
            return None
        det = self.spp * self.sdd - self.spd * self.spd
        sse = max(0.0, self._sse(*ab))
        var = sse / (self.n - 2.0) * self.spp / det * pl
        return (float(np.sqrt(var)), lines - 2.0) if np.isfinite(var) and var >= 0 else None

    def solve(self) -> Optional[Tuple[float, float]]:
        if not self.identified():
            return None
        det = self.spp * self.sdd - self.spd * self.spd
        a = (self.spy * self.sdd - self.sdy * self.spd) / det
        b = (self.sdy * self.spp - self.spy * self.spd) / det
        if a >= 0 and b >= 0:
            return a, b
        cands = [(0.0, max(0.0, self.sdy / self.sdd)), (max(0.0, self.spy / self.spp), 0.0)]
        return min(cands, key=lambda ab: self._sse(*ab))


# ---------------------------------------------------------------------------------------------------------------------------
# §35 evidence, age and outliers (230dn: the plan of the next boot is this store's LAST write)
# ---------------------------------------------------------------------------------------------------------------------------
# 230dl -> 230dn (same heat prior 5.373e7 lookups, same host total 5486): the per-layer host slots went from [92..140] to [60..153] and
# cold lookups per bs1 round from 27 to 68-88 (bs1 19.0 -> 23.1 ms) because the store the plan read had moved: host 35.6+4.05/expert ->
# 92.2+2.26, cpu 93.5+23.9 -> 156+34.91. That entry was the last write of a short boot (boot_..._1106_050239: host n=4 points, every
# write REPLACED the whole entry); within one boot the fits swing host 56-112 us fixed / 1.0-3.6 us per expert and cpu 12.7-73 us per
# expert, and a contended minute (06:15-06:17: host_tier 20-37 ms per window against p50 5-7, peer_rtt 0.5-1 ms per layer) enters as
# normal points. Three rules:
#  - evidence: a tier's fit replaces the stored numbers only with at least MIN_LINES lines of points (host one point per line, peer /
#    cpu one per layer and line); below it the stored numbers stay (``kept``), the points are still kept for the next boot;
#  - age: the stored running sums enter the next boot's fit weighted 0.5 ** (age / HALF_LIFE_H), at most CARRY_LINES lines' worth --
#    a short boot moves the model by its share of the evidence, an old measurement fades;
#  - outliers: a point more than OUTLIER_X times above or below the current model (a fit with the evidence, else the stored numbers)
#    is left out and counted (``rejected``) -- a contended minute is not the tier's cost.


def _env_f(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "") or default)
    except ValueError:
        return float(default)


def min_lines() -> float:
    """``FLLIPER_FORMHP_TIER_COST_MIN_LINES`` (8): lines of points before a tier's fit replaces the stored numbers."""
    return max(1.0, _env_f("FLLIPER_FORMHP_TIER_COST_MIN_LINES", 8.0))


def half_life_s() -> float:
    """``FLLIPER_FORMHP_TIER_COST_HALF_LIFE_H`` (12): the stored sums' weight halves per this age (0 = carry nothing)."""
    return max(0.0, _env_f("FLLIPER_FORMHP_TIER_COST_HALF_LIFE_H", 12.0)) * 3600.0


def carry_lines() -> float:
    """``FLLIPER_FORMHP_TIER_COST_CARRY_LINES`` (256; review s35 M2: 64 was below a long boot's 292 lines, alternating load kept ~50 % of the
    swing): at most this many lines' worth of stored points enter a boot's fit."""
    return max(0.0, _env_f("FLLIPER_FORMHP_TIER_COST_CARRY_LINES", 256.0))


def regime_share() -> float:
    """§51b ``FLLIPER_FORMHP_TIER_COST_REGIME_SHARE`` (0.9): a tier whose boot rejected at least this share of its points (with
    ``min_lines`` lines of them) changed regime -- the boot's unfiltered points replace the model (review s35 H1: a shift >= OUTLIER_X
    rejected 100 % of the points against the old model and froze it for good, across boots)."""
    return min(1.0, max(0.0, _env_f("FLLIPER_FORMHP_TIER_COST_REGIME_SHARE", 0.9)))


def _exl3_boot() -> bool:
    try:
        from flliper.srt import formhp_expert_format as _ef

        return str(getattr(_ef.current(), "name", "")) == "exl3"
    except Exception:  # noqa: BLE001 -- no boot format: not EXL3
        return False


def code_rev() -> str:
    """§51b: the code revision of this process ('' = unknown). A stored entry of ANOTHER known revision carries nothing into this boot's
    fit (review s35 H1 c: the key has no image part, a kernel change kept the old profile).

    formhp-exl3-1121 (cost 1): ``FLLIPER_REV`` / ``REV_NF`` first, then what the boots of this rig really set -- ``FLLIPER_FORMHP_VRAMLEDGER_REV``
    (the start scripts' image revision, e.g. 332b77a3d6) and ``HTSGLANG_REVISION_NF``. FINDING (22.11.): neither of the first two is set in
    a served container, every stored entry carries ``rev: ""`` and the rule above never fired -- the EXL3 store carried 49 host lines of
    EVERY image since the first boot (other kernels, Python rounds, the slow CPU kernel) into one fit: "host 46.52+8.886/expert peer
    239.4+0/expert cpu 1.372e+04+0", a plan with 13 layers wholly on the 5090. (``FLLIPER_REVISION_NF`` is not read: it names another tree
    in these containers.) The two later names count for an EXL3 boot alone: the stores of the Qwen and of the 95B hold what many images measured, and their plans stand on it."""
    names = ("FLLIPER_REV", "REV_NF") + (("FLLIPER_FORMHP_VRAMLEDGER_REV", "HTSGLANG_REVISION_NF") if _exl3_boot() else ())
    for name in names:
        v = str(os.environ.get(name, "") or "").strip()
        if v:
            return v[:12]
    return ""


def outlier_x() -> float:
    """``FLLIPER_FORMHP_TIER_COST_OUTLIER_X`` (3): a point beyond this factor of the current model is left out (0 = keep all)."""
    return max(0.0, _env_f("FLLIPER_FORMHP_TIER_COST_OUTLIER_X", 3.0))


# ---------------------------------------------------------------------------------------------------------------------------
# the runtime recorder (host rank)
# ---------------------------------------------------------------------------------------------------------------------------
#: formhp-p1cascade-1107: listeners of the measured per-tier scale (``fn(scale, class_costs)``), called from ``publish`` -- one event per
#: GRAPHCLOCK line that wrote the entry, no timer. The swap cascade subscribes at its construction.
_LISTENERS: List[Any] = []


def _ref(fn: Any) -> Any:
    """A weak reference to a bound method (``WeakMethod``) or the plain callable: a driver that is dropped does not stay alive in the module list."""
    import weakref

    try:
        return weakref.WeakMethod(fn)
    except TypeError:
        return lambda f=fn: f


def subscribe(fn: Any) -> None:
    """formhp-p1cascade-1107: listeners are held WEAKLY (review A3: a bound method in the module-global list kept the whole driver alive)."""
    if fn not in _listeners_alive():
        _LISTENERS.append(_ref(fn))


def unsubscribe(fn: Any) -> None:
    _LISTENERS[:] = [r for r in _LISTENERS if r() is not None and r() != fn]


def _listeners_alive() -> List[Any]:
    """The live listeners; dead weak references are dropped from the list on the way."""
    alive = [(r, r()) for r in _LISTENERS]
    _LISTENERS[:] = [r for r, f in alive if f is not None]
    return [f for _r, f in alive if f is not None]


_ACTIVE: List["TierCostRecorder"] = []


# ---------------------------------------------------------------------------------------------------------------------------
# formhp-classcost-lookup-1107: the class cost PER LOOKUP, fitted on the seats' legs with their censoring
#
# The legs are LEFT-CENSORED at the 5090's wait start (``seat_c``): a seat whose flag was already set when the wait began is stamped at the wait's
# first poll, so its leg only says "arrived before c". The ROOT is that censoring at the source -- a stamp that polls the seats' flags from
# REQ_STORED on in the sampled replays (a %globaltimer per seat) would deliver uncensored arrivals; that is a follow-up package (kernel), not here.
# ---------------------------------------------------------------------------------------------------------------------------
_TOL_US: List[float] = []


def censor_tol_us() -> float:
    """A leg within this many us above the censoring level is censored: ``formhp_graphclock.WAITED_NS`` (the one definition of "the 5090 had
    already started to wait"), in us; 2.0 where the module is not importable."""
    if not _TOL_US:
        try:
            from flliper.srt.formhp_graphclock import WAITED_NS

            _TOL_US.append(float(WAITED_NS) / 1e3)
        except Exception:  # noqa: BLE001
            _TOL_US.append(2.0)
    return _TOL_US[0]


#: the newest points a class's window keeps (replays x layers x seats of ~85 lines)
LK_WINDOW = 4096
#: formhp-tiercost-gate-1109: a class's fit is recomputed once the window took in this share of its lines (new) since the last one; fewer: the last
#: result stands. 0.1 x 16 lines = 1.6: every second clock line at a full window (a line enters per tick), no line = no fit at all.
LK_REFIT_FRAC = 0.1
#: ticks of the lk job whose start / end ns the recorder keeps (a ring, no log line per tick)
LK_RING = 256
#: the effect line's window of tick ms / round meetings never holds more than this many ticks
LK_WIN_MAX = 4096
#: tier codes the per-tier lookup table covers (host 0, peers 1 / 2, cpu 3, V100 4 / 5, spare)
LK_TIERS = 8
#: the lookups per tier are counted on every LK_STRIDE-th SAMPLED round only (they enter as an interval mean per layer window; 230v7c measured the
#: full count at +0.24 ms per sampled round of the host's drain): the weighted bincount is the one extra numpy call of the sampled round
LK_STRIDE = 4
#: the profile likelihood of the upper bound runs on at most this many points (review A2: 430-520 ms at 4096 points held the GIL)
UPPER_MAX_POINTS = 800
NEWTON_ITERS = 60
NEWTON_TOL = 1e-9
#: a class with at least this share of censored legs (or fewer than ``min_lines()`` uncensored points) has no point estimate: ``upper`` bound
UPPER_CENS_SHARE = 0.9
#: v100-1225: the starts whose own fits a class's entry keeps (``lookup_seen``)
LK_SEEN_KEEP = 32
#: one-sided 95 % = chi-square(1) 2.706 on the log-likelihood ratio (twice the drop)
LR_ONE_SIDED_95 = 2.706
_erfc_v = np.vectorize(math.erfc, otypes=[np.float64])
_HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)


def _mills_cf(t: np.ndarray) -> np.ndarray:
    """Mills ratio R(t) = Phi(-t) / phi(t) for t > 3 by its continued fraction 1 / (t + 1 / (t + 2 / (t + 3 / ...))) (40 terms)."""
    r = np.zeros_like(t)
    for k in range(40, 0, -1):
        r = k / (t + r)
    return 1.0 / (t + r)


def log_phi_cdf(v: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """``(log Phi(v), lambda(v) = phi(v) / Phi(v))`` for any v, no underflow (review L1). Review A2: ``torch.special.log_ndtr`` on a float64 CPU tensor --
    vectorised and the GIL is released while it runs (the first version's ``np.vectorize(math.erfc)`` ran element by element in Python on the side
    thread and held the GIL for ~0.5 s per fit); ``lambda = exp(log phi - log Phi)``. Without torch: erfc below / continued fraction above (same values)."""
    v = np.ascontiguousarray(v, dtype=np.float64)
    try:
        import torch

        lp = torch.special.log_ndtr(torch.from_numpy(v)).numpy()
    except Exception:  # noqa: BLE001 -- no torch: the slow, exact fallback
        return _log_phi_cdf_py(v)
    return lp, np.exp(-0.5 * v * v - _HALF_LOG_2PI - lp)


def _log_phi_cdf_py(v: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    lp = np.empty_like(v)
    lam = np.empty_like(v)
    hi = v >= -3.0
    if hi.any():
        cdf = 0.5 * _erfc_v(-v[hi] / math.sqrt(2.0))
        lp[hi] = np.log(np.maximum(cdf, 1e-300))
        lam[hi] = np.exp(-0.5 * v[hi] ** 2 - _HALF_LOG_2PI) / np.maximum(cdf, 1e-300)
    lo = ~hi
    if lo.any():
        t = -v[lo]
        r = _mills_cf(t)
        lp[lo] = -0.5 * t * t - _HALF_LOG_2PI + np.log(r)
        lam[lo] = 1.0 / r
    return lp, lam


def _cens_mask(y: np.ndarray, c: np.ndarray, tol: float) -> np.ndarray:
    """THE censoring rule (review L4: one place): a point is censored iff its level is finite and the leg is not more than ``tol`` above it;
    a NaN level (no replay stamped that layer) says nothing -> uncensored."""
    return np.isfinite(c) & (y <= c + tol)


def _tobit_split(cols: np.ndarray, y: np.ndarray, c: np.ndarray, cens: np.ndarray, w: Optional[np.ndarray] = None) -> Tuple[Any, ...]:
    """The uncensored / censored parts of a problem, split ONCE (review A2: the fancy indexing of every likelihood evaluation was half its cost)."""
    unc = ~cens
    wu = np.ones(int(unc.sum())) if w is None else w[unc]
    wc = np.ones(int(cens.sum())) if w is None else w[cens]
    return cols[unc], y[unc], wu, cols[cens], c[cens], wc, cols.shape[1]


def _tobit_ll(cols: np.ndarray, y: np.ndarray, c: np.ndarray, cens: np.ndarray, th: np.ndarray, g: float, w: Optional[np.ndarray] = None):
    """Olsen parametrisation ``theta = beta / sigma``, ``gamma = 1 / sigma`` (concave): log-likelihood, gradient and Hessian over (theta, gamma).
    ``w`` = optional per-point weights (a subsample standing for its stratum, review A2); None = 1."""
    return _tobit_ll_split(_tobit_split(cols, y, c, cens, w), th, g)


def _tobit_ll_split(d: Tuple[Any, ...], th: np.ndarray, g: float):
    Xu, yu, wu, Xc, cc, wc, k = d
    ll = 0.0
    grad = np.zeros(k + 1)
    hess = np.zeros((k + 1, k + 1))
    if yu.size:
        uu = g * yu - Xu @ th
        wuu = wu * uu
        ll += float(np.dot(wu, math.log(g) - 0.5 * uu * uu - _HALF_LOG_2PI))
        grad[:k] += Xu.T @ wuu
        grad[k] += float(wu.sum() / g - np.dot(wuu, yu))
        hess[:k, :k] -= Xu.T @ (Xu * wu[:, None])
        wy = wu * yu
        hess[:k, k] += Xu.T @ wy
        hess[k, :k] += Xu.T @ wy
        hess[k, k] -= float(wu.sum() / (g * g) + np.dot(wy, yu))
    if cc.size:
        vc = g * cc - Xc @ th
        lp, lam = log_phi_cdf(vc)
        wl = wc * lam
        ww = wl * (vc + lam)
        wwc = ww * cc
        ll += float(np.dot(wc, lp))
        grad[:k] -= Xc.T @ wl
        grad[k] += float(np.dot(wl, cc))
        hess[:k, :k] -= Xc.T @ (Xc * ww[:, None])
        hess[:k, k] += Xc.T @ wwc
        hess[k, :k] += Xc.T @ wwc
        hess[k, k] -= float(np.dot(wwc, cc))
    return ll, grad, hess


def _tobit_newton(cols: np.ndarray, y: np.ndarray, c: np.ndarray, cens: np.ndarray,
                  start: Optional[Tuple[np.ndarray, float]] = None, w: Optional[np.ndarray] = None) -> Optional[Dict[str, Any]]:
    """Newton-Raphson with step halving on the concave Olsen log-likelihood (review H1: the EM of the first version stood still at 80 % censoring,
    b = 4.7 for a true 9). Start: least squares on the uncensored points (a poor start is harmless, the problem is concave). ->
    ``{beta, sigma, ll, converged, iters, cov}`` or None for a singular design."""
    unc = ~cens
    if int(unc.sum()) < max(cols.shape[1], 1):
        return None
    if start is not None:   # a warm start (the previous point of a profile): a few Newton steps instead of a cold run
        th, g = np.asarray(start[0], dtype=np.float64).copy(), float(start[1])
    else:
        if cols.shape[1]:
            sol, *_ = np.linalg.lstsq(cols[unc], y[unc], rcond=None)
        else:
            sol = np.zeros(0)
        res = y[unc] - (cols[unc] @ sol if cols.shape[1] else 0.0)
        sigma = max(1e-3, float(np.sqrt(np.mean(res * res))))
        g = 1.0 / sigma
        th = sol * g
    data = _tobit_split(cols, y, c, cens, w)
    ll, grad, hess = _tobit_ll_split(data, th, g)
    converged = False
    it = 0
    for it in range(1, NEWTON_ITERS + 1):
        try:
            step = np.linalg.solve(hess - 1e-12 * np.eye(hess.shape[0]) * max(1.0, abs(hess).max()), -grad)
        except np.linalg.LinAlgError:
            return None
        if not np.all(np.isfinite(step)):
            return None
        t = 1.0
        ok = False
        for _ in range(40):
            th_n, g_n = th + t * step[:-1], g + t * step[-1]
            if g_n > 1e-9:
                ll_n, grad_n, hess_n = _tobit_ll_split(data, th_n, g_n)
                if np.isfinite(ll_n) and ll_n >= ll - 1e-12:
                    ok = True
                    break
            t *= 0.5
        if not ok:
            break
        dec = float(grad @ step)    # Newton decrement (half, > 0 for a concave ll): small = at the optimum
        th, g, ll, grad, hess = th_n, g_n, ll_n, grad_n, hess_n
        if dec < NEWTON_TOL * max(1.0, abs(ll)):
            converged = True
            break
    try:
        cov = np.linalg.inv(-hess)
    except np.linalg.LinAlgError:
        cov = np.full_like(hess, np.nan)
    return {"beta": th / g, "sigma": 1.0 / g, "ll": ll, "converged": bool(converged), "iters": it, "cov": cov, "theta": th, "gamma": g}


def tobit_line(p: np.ndarray, x: np.ndarray, y: np.ndarray, c: np.ndarray, per_line: float = 1.0, lines: float = 0.0,
               tol: Optional[float] = None) -> Optional[Dict[str, Any]]:
    """formhp-classcost-lookup-1107: ``y = a p + b x + noise`` for a seat leg that is LEFT-CENSORED at ``c`` -- Tobit maximum likelihood by
    Newton-Raphson in the Olsen parametrisation, ``a, b >= 0`` by active set (the concave problem's optimum is the best feasible of {free, a = 0,
    b = 0}). ``se`` = the standard error of ``b`` from the UNCENSORED points alone (OLS form, conservative once beta is right) times
    sqrt(``per_line``), ``df = lines - 2``. None when fewer than ``min_lines()`` uncensored points or no spread of ``x`` among them.
    ``converged`` False = the iteration did not reach its optimum: the caller treats the class as young."""
    tol = censor_tol_us() if tol is None else float(tol)
    p, x, y, c = (np.asarray(v, dtype=np.float64) for v in (p, x, y, c))
    ok = np.isfinite(p) & np.isfinite(x) & np.isfinite(y)
    p, x, y, c = p[ok], x[ok], y[ok], c[ok]
    cens = _cens_mask(y, c, tol)
    unc = ~cens
    if int(unc.sum()) < int(min_lines()) or float(np.ptp(x[unc])) <= 0.0:
        return None
    cs = np.where(np.isfinite(c), c, y)   # a NaN level is never used (those points are uncensored), the value only keeps the arrays finite
    best = None
    free = None     # v100-1225: the slope without its bound at zero: what several starts are averaged from (a value cut off at zero would pull the mean up)
    for keep in ((0, 1), (1,), (0,), ()):   # review B4: the corner a = b = 0 completes the active set
        cols = np.column_stack([p, x])[:, list(keep)]
        r = _tobit_newton(cols, y, cs, cens)
        if r is None:
            continue
        if keep == (0, 1) and r["converged"]:
            free = float(r["beta"][1])
        beta = np.zeros(2)
        beta[list(keep)] = r["beta"]
        if beta.min() < -1e-9:
            continue
        r["full"] = beta
        r["keep"] = keep
        if best is None or r["ll"] > best["ll"]:
            best = r
        if keep == (0, 1) and r["converged"]:
            # formhp-tiercost-gate-1109 (A5): the free solution is feasible (a, b >= 0) and converged. The problem is concave, so it is the optimum over
            # the whole plane and hence over the constrained set; the restricted runs (a = 0, b = 0, both 0) can only reach a log-likelihood at or
            # below it (equal within NEWTON_TOL): their three Newton runs do not change the active set's choice and are not run.
            break
    if best is None:
        return None
    a_, b_ = float(max(best["full"][0], 0.0)), float(max(best["full"][1], 0.0))
    Xu = np.column_stack([p, x])[unc]
    resid = (y - a_ * p - b_ * x)[unc]
    s2 = float((resid ** 2).sum()) / max(1.0, float(unc.sum()) - 2.0)
    try:
        cov = np.linalg.inv(Xu.T @ Xu)
        se = float(np.sqrt(max(0.0, s2 * cov[1, 1]))) * float(np.sqrt(max(1.0, per_line)))
    except np.linalg.LinAlgError:
        return None
    df = float(lines) - 2.0
    lvl = y - c
    fin = np.isfinite(lvl)
    return {"fixed_us": a_, "per_lookup_us": b_, "free_us": b_ if free is None else free, "sigma_us": float(best["sigma"]), "se_us": se if df >= 1.0 else float("nan"), "df": df,
            "n": float(y.size), "n_unc": float(unc.sum()), "cens_share": float(cens.mean()), "converged": bool(best["converged"]),
            "iters": float(best["iters"]), "ll": float(best["ll"]),
            "near_lo": float((fin & (lvl >= 0) & (lvl <= tol)).mean()), "near_hi": float((fin & (lvl > tol) & (lvl <= 3.0 * tol)).mean())}


def tobit_upper(p: np.ndarray, x: np.ndarray, y: np.ndarray, c: np.ndarray, tol: Optional[float] = None, deff: float = 1.0,
                sigma_hint: float = 0.0, warm_b: Optional[float] = None) -> Optional[Dict[str, Any]]:
    """formhp-classcost-lookup-1107: the ONE-SIDED 95 % upper limit ``b_ub`` of the per-lookup cost of a class whose legs are (almost) all
    censored -- the profile likelihood: the largest b whose best-fit (a >= 0, sigma free; same Newton code on ``y - b x``) log-likelihood is within
    ``LR_ONE_SIDED_95 / 2 x deff`` of the maximum over b. The legs say only "not later than c", so the data bound the cost from above and not at all
    from below. ``deff`` = the design effect (review B1): the replays of one line share the same lookups x, so the points are not independent --
    the threshold is multiplied by the replays per line. With fewer than 3 uncensored points nothing identifies sigma (the likelihood is flat in the
    scale, the profile has no edge): then the 5 % quantile of ``(c + tol + 2 sigma_hint) / x`` over the censored points with a = 0 (review B2:
    the ``2 sigma_hint`` surcharge, sigma = the median sigma of the classes that DO have a fit, 0 when none: then the bound is the optimistic
    one and the docs say so). Cost (review A2): 7 bisection steps (the bound is the high end of the last bracket), warm-started Newton, torch ``log_ndtr`` (GIL released); ``warm_b`` = the last
    bound brackets the search. ``{per_lookup_us (= b_ub), fixed_us (a at b_ub), n, n_unc, cens_share, method}`` or None."""
    tol = censor_tol_us() if tol is None else float(tol)
    p, x, y, c = (np.asarray(v, dtype=np.float64) for v in (p, x, y, c))
    ok = np.isfinite(p) & np.isfinite(x) & np.isfinite(y) & (x > 0)
    p, x, y, c = p[ok], x[ok], y[ok], c[ok]
    if y.size < 3:
        return None
    cens = _cens_mask(y, c, tol)
    cs = np.where(np.isfinite(c), c, y)
    if int((~cens).sum()) < 3:
        cap = (cs + tol + 2.0 * max(0.0, float(sigma_hint))) / x
        return {"per_lookup_us": float(np.quantile(cap[cens] if cens.any() else cap, 0.05)), "fixed_us": 0.0, "n": float(y.size),
                "n_unc": float((~cens).sum()), "cens_share": float(cens.mean()), "method": "quantile", "sigma_hint": float(sigma_hint)}
    thr = LR_ONE_SIDED_95 / 2.0 * max(1.0, float(deff))
    n_all, n_unc_all, share_all = float(y.size), float((~cens).sum()), float(cens.mean())
    # review A2: at most UPPER_MAX_POINTS points enter the profile -- every uncensored one up to half of them, the censored ones as a random subset
    # carrying the weight of their stratum (the likelihood is a weighted sum; the LR threshold is unchanged, the bound is a little wider)
    w_all = None
    if y.size > UPPER_MAX_POINTS:
        rng = np.random.default_rng(0x2107)
        iu, ic = np.flatnonzero(~cens), np.flatnonzero(cens)
        nu = min(iu.size, UPPER_MAX_POINTS // 2)
        nc = min(ic.size, UPPER_MAX_POINTS - nu)
        su = rng.choice(iu, size=nu, replace=False) if nu < iu.size else iu
        sc_ = rng.choice(ic, size=nc, replace=False) if nc < ic.size else ic
        sel = np.concatenate([su, sc_])
        wsel = np.concatenate([np.full(su.size, iu.size / max(su.size, 1)), np.full(sc_.size, ic.size / max(sc_.size, 1))])
        p, x, y, c, cs, cens, w_all = p[sel], x[sel], y[sel], c[sel], cs[sel], cens[sel], wsel
    warm: List[Any] = [None, None]   # the last (theta, gamma) of the free-a and the a = 0 candidates

    def prof(b: float) -> Optional[Tuple[float, float]]:
        yy, cc = y - b * x, cs - b * x
        best = None
        r = _tobit_newton(np.ones((y.size, 1)), yy, cc, cens, None if warm[0] is None else (warm[0][0], warm[0][1]), w_all)
        if r is not None:
            warm[0] = (r["theta"], r["gamma"])
            if float(r["beta"][0]) >= 0.0:
                best = (r["ll"], float(r["beta"][0]))
        if best is None:   # the free a went negative: the boundary a = 0 (only sigma is free)
            r0 = _tobit_newton(np.zeros((y.size, 0)), yy, cc, cens, None if warm[1] is None else (warm[1][0], warm[1][1]), w_all)
            if r0 is not None:
                warm[1] = (r0["theta"], r0["gamma"])
                best = (r0["ll"], 0.0)
        return best

    hi = 4.0 * float(np.max((y + tol) / x)) + 1.0
    grid = [0.0] + [hi * (0.5 ** k) for k in range(4, -1, -1)]
    if warm_b is not None and np.isfinite(warm_b) and warm_b > 0:
        grid = sorted(set(grid + [float(warm_b)]))
    pts = [(b, v) for b, v in ((b, prof(b)) for b in grid) if v is not None]
    if len(pts) < 2:
        return None
    llmax = max(v[0] for _b, v in pts)
    bmax = max(b for b, v in pts if v[0] >= llmax - 1e-9)
    lo_b, hi_b = bmax, None
    for b, v in pts:
        if b > bmax and v[0] < llmax - thr:
            hi_b = b
            break
    if hi_b is None:
        ub, a_ub = hi, pts[-1][1][1]
    else:
        for _ in range(7):
            mid = 0.5 * (lo_b + hi_b)
            v = prof(mid)
            if v is None:
                break
            if v[0] >= llmax - thr:
                lo_b = mid
            else:
                hi_b = mid
        ub = hi_b   # the conservative end of the last bracket (an UPPER bound errs high)
        v = prof(lo_b)
        a_ub = v[1] if v else 0.0
    return {"per_lookup_us": float(ub), "fixed_us": float(max(a_ub, 0.0)), "n": n_all, "n_unc": n_unc_all,
            "cens_share": share_all, "method": "profile", "deff": float(deff), "n_fit": float(y.size)}


# ---------------------------------------------------------------------------------------------------------------------------
# v100-1225: what a lookup costs, out of all the starts
#
# One start tells a class's slope badly: its rounds are of one width, so the lookups of a seat hardly differ from layer to layer, and 8 to 16 lines give an error far beyond the value. The Qwen's stores of
# five cards: a 3080 0.11 +- 0.31, 5.2 +- 6.6, 3.7 +- 21, 0.51 +- 2.1 us a lookup in four starts, the V100 on the wide link 0.2 +- 5.9, 9.4 +- 12, 1.4 +- 40, 4.7 +- 16. Each start wrote its own over the last
# one, so the best of them was gone after one short start, and the split between the two V100s went from 1 500 experts on the slow link to 2 227, 2 347 and 2 487 without anything having changed.
# So the store keeps the fits themselves, one a start, and the slope is their mean weighted by 1 / se^2 (the fixed-effect mean of a meta-analysis). The fixed part is NOT averaged: kernels, clocks and the
# load change it from start to start and each start sees its own level well; it is taken from this start's points with the slope held.
# ---------------------------------------------------------------------------------------------------------------------------
def starts_on() -> bool:
    """``FLLIPER_FORMHP_CLASS_COST_STARTS`` (environ.py, default on; read at every fit)."""
    return str(os.environ.get("FLLIPER_FORMHP_CLASS_COST_STARTS", "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def wide_price(e: Any) -> bool:
    """v100-1226: a fit of a class (``per_lookup_us`` with its ``se_us``) whose error is larger than the price itself: it prices nothing, neither the exchange nor the next plan. The store of the Qwen's five
    cards held 3.70 +- 20.9, 1.36 +- 39.8 and 5.11 +- 15.4 us a lookup for 3080, V100 x16 and V100 x4. (What a start measured goes into the mean over the starts all the same, by its error.)"""
    try:
        us, se = float(e["per_lookup_us"]), float(e["se_us"])
    except (KeyError, TypeError, ValueError):
        return False
    return bool(np.isfinite(se)) and se > max(us, 0.0)


def _own_fit(e: Any, boot: Any, t: Any, rev: Any = "") -> Optional[Dict[str, Any]]:
    """One start's own fit of a class as the store keeps it, or None: a bound, a young fit, one without an error or below ``min_lines()`` says nothing about the slope."""
    if not isinstance(e, Mapping) or "fit" not in (e.get("status"), e.get("was")):
        return None
    try:
        us, se, lines = float(e.get("free_us", e.get("per_lookup_us"))), float(e["se_us"]), float(e.get("lines", 0.0))
        when = float(t or 0)
    except (KeyError, TypeError, ValueError):
        return None
    if not (np.isfinite(us) and np.isfinite(se)) or se <= 0.0 or lines < min_lines():
        return None
    return {"boot": str(boot or ""), "t": when, "rev": str(rev or ""), "status": "fit", "free_us": us, "se_us": se, "lines": lines, "fixed_us": e.get("fixed_us"),
            **{k: e[k] for k in ("rows", "judged") if e.get(k)}}


def fits_of_starts(entry: Optional[Mapping[str, Any]], cls: str) -> List[Dict[str, Any]]:
    """The own fits the store entry holds of class ``cls``, one a start, oldest first. A store of before ``lookup_seen`` still has up to one a round width (``by_rows``) besides the last one written."""
    if not isinstance(entry, Mapping):
        return []
    seen = (entry.get("lookup_seen") or {}).get(cls)
    if isinstance(seen, (list, tuple)):
        got = [_own_fit(e, e.get("boot"), e.get("t"), e.get("rev")) for e in seen if isinstance(e, Mapping)]
    else:
        got = []
        for r in (entry.get("by_rows") or {}).values():
            e = (r.get("lookup_classes") or {}).get(cls) if isinstance(r, Mapping) else None
            if isinstance(e, Mapping):
                got.append(_own_fit(e, e.get("boot"), e.get("t"), entry.get("rev")))
        last = (entry.get("lookup_classes") or {}).get(cls)
        got.append(_own_fit(last, entry.get("boot"), entry.get("t"), entry.get("rev")))
    out: Dict[Any, Dict[str, Any]] = {}
    for f in got:
        if f is None:
            continue
        key = (f["free_us"], f["se_us"])        # the same numbers twice are one fit: a kept entry carries them on under the name of a later start
        if key not in out or f["t"] < out[key]["t"]:
            out[key] = f
    by_boot: Dict[str, Dict[str, Any]] = {}
    for f in out.values():
        old = by_boot.get(f["boot"])
        if old is None or f["lines"] >= old["lines"]:
            by_boot[f["boot"]] = f
    return sorted(by_boot.values(), key=lambda f: f["t"])[-LK_SEEN_KEEP:]


def slope_of_starts(fits: Sequence[Mapping[str, Any]]) -> Optional[Dict[str, float]]:
    """One slope out of several starts' own fits: the mean weighted by 1 / se^2, not cut off at zero -> ``{us, se_us, df, starts, lines}``, None without a fit. Where the starts lie further apart than their
    errors allow, the mean's error grows by that ratio (Birge 1932; the scale factor of the Particle Data Group); it is never smaller than the weights say."""
    if not fits:
        return None
    b, se = np.array([float(f["free_us"]) for f in fits]), np.array([max(float(f["se_us"]), 1e-6) for f in fits])
    w = 1.0 / (se * se)
    us, err = float((w * b).sum() / w.sum()), 1.0 / math.sqrt(float(w.sum()))
    if b.size > 1:
        err *= max(1.0, math.sqrt(float((w * (b - us) ** 2).sum()) / (b.size - 1)))
    lines = [float(f["lines"]) for f in fits]
    return {"us": us, "se_us": err, "df": float(sum(x - 2.0 for x in lines)), "starts": float(b.size), "lines": float(sum(lines))}


class LkWindow:
    """formhp-classcost-lookup-1107: one class's newest points ``(p, lookups, leg, censor level)``, kept IN LINES (review A1): the window holds the newest
    ``K = max(2 min_lines, 16)`` GRAPHCLOCK lines, every line thinned at random to at most ``LK_WINDOW / K`` points (one point per replay, layer and
    seat is 768 per line for a 3080 pool: a window cut at a number of POINTS held 5 lines and the evidence of ``min_lines`` lines never came). A
    copy-on-write list so the side thread's fit reads a consistent snapshot while the scheduler thread appends. ``fit`` runs on the SIDE job (never
    in the round path, review H2)."""

    __slots__ = ("chunks", "reps", "_rng", "_ub", "_adds", "_fl", "_nofit", "fits_run", "fits_skipped")

    def __init__(self) -> None:
        self.chunks: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        self.reps: List[float] = []
        self._rng = np.random.default_rng(0x1107)
        self._ub: Optional[Tuple[Dict[str, Any], int, Tuple[float, ...], float]] = None   # (last upper-bound fit, lines added then, fit configuration, noise hint)
        self._adds = 0
        #: formhp-tiercost-gate-1109: the last Tobit LINE fit of this window -- (result or None, lines added at that time, fit configuration)
        self._fl: Optional[Tuple[Optional[Dict[str, Any]], int, Tuple[float, ...]]] = None
        #: (lines added at that time, configuration) of the last upper-bound attempt that gave None (not identified): the same data give None again
        self._nofit: Optional[Tuple[int, Tuple[float, ...]]] = None
        self.fits_run = 0       # Newton / profile fits actually computed (the expensive call)
        self.fits_skipped = 0   # fit() calls that took the last result because the window had not taken in LK_REFIT_FRAC new lines

    @staticmethod
    def max_lines() -> int:
        return int(max(2 * int(min_lines()), 16))

    @staticmethod
    def _cfg(tol: float) -> Tuple[float, ...]:
        """Everything but the data that a fit depends on: a changed switch / tolerance is never answered with the last result."""
        return (float(tol), float(NEWTON_ITERS), float(NEWTON_TOL), float(min_lines()), float(UPPER_MAX_POINTS), float(UPPER_CENS_SHARE))

    @staticmethod
    def _reuse(adds: int, last_adds: int, n_lines: int) -> bool:
        """formhp-tiercost-gate-1109: True = the last result still stands: fewer than ``LK_REFIT_FRAC`` x the window's lines were added since it
        was computed (no add at all is always True). One rule for the bound and the line fit (review A2: "~10 % new lines")."""
        return (int(adds) - int(last_adds)) < LK_REFIT_FRAC * max(1, int(n_lines))

    @property
    def lines(self) -> int:
        return len(self.chunks)

    def points(self) -> int:
        return int(sum(k[2].size for k in self.chunks))

    def add(self, p: np.ndarray, x: np.ndarray, y: np.ndarray, c: np.ndarray, reps: float = 1.0) -> None:
        p, x, y, c = (np.asarray(v, dtype=np.float64) for v in (p, x, y, c))
        keep = np.isfinite(y) & np.isfinite(x) & np.isfinite(p) & (x > 0)
        if not keep.any():
            return
        p, x, y, c = p[keep], x[keep], y[keep], c[keep]
        k = self.max_lines()
        per = max(8, LK_WINDOW // k)
        if y.size > per:
            sel = np.sort(self._rng.choice(y.size, size=per, replace=False))
            p, x, y, c = p[sel], x[sel], y[sel], c[sel]
        self.chunks = (self.chunks + [(p, x, y, c)])[-k:]
        self.reps = (self.reps + [max(1.0, float(reps))])[-k:]
        self._adds += 1   # one reference store each: the side thread's snapshot stays consistent

    def level(self, slope: float) -> Optional[float]:
        """v100-1225: the fixed part the window's points give when the slope is held: the same likelihood, with ``slope x lookups`` taken off the legs and off their censoring levels."""
        ch = list(self.chunks)
        if not ch:
            return None
        p, x, y, c = (np.concatenate([k[i] for k in ch]) for i in range(4))
        cens = _cens_mask(y, c, censor_tol_us())
        r = _tobit_newton(p[:, None], y - slope * x, np.where(np.isfinite(c), c, y) - slope * x, cens)
        return float(max(0.0, r["beta"][0])) if r is not None and r["converged"] else None

    def fit(self, sigma_hint: float = 0.0) -> Optional[Dict[str, Any]]:
        """The class's fit: ``state`` ``fit`` (a point estimate, converged), ``upper`` (>= UPPER_CENS_SHARE censored or too few uncensored points:
        only the one-sided 95 % bound ``per_lookup_us`` = b_ub; recomputed only after the window took in ~10 % new lines, else the last bound is
        reused with the current line count, review A2), ``young`` (not converged / not identified); ``lines`` = lines in the window, ``df`` = lines
        WITH an uncensored point - 2 (review L4). formhp-tiercost-gate-1109: the same gate for the Tobit line fit (``fit`` / ``young``) and for a
        None result: the Newton iteration runs only when the window took in >= LK_REFIT_FRAC of its lines since the last one (``fits_run`` /
        ``fits_skipped`` count both ways)."""
        ch = list(self.chunks)
        reps = list(self.reps)
        if not ch:
            return None
        tol = censor_tol_us()
        cfg = self._cfg(tol)
        adds = self._adds
        p, x, y, c = (np.concatenate([k[i] for k in ch]) for i in range(4))
        cens = _cens_mask(y, c, tol)
        unc_pl = [float((~_cens_mask(k[2], k[3], tol)).sum()) for k in ch]
        lines_unc = float(sum(1 for u in unc_pl if u > 0))
        per_line = max(1.0, float(np.mean([u for u in unc_pl if u > 0])) if lines_unc else 1.0)
        share = float(cens.mean())
        if share >= UPPER_CENS_SHARE or int((~cens).sum()) < int(min_lines()):
            last = self._ub
            nf = self._nofit
            # the profile bound does not depend on the noise hint; the quantile bound does (it is the same bound while the hint is the same)
            if (last is not None and last[2] == cfg and self._reuse(adds, last[1], len(ch))
                    and (last[0].get("method") == "profile" or last[3] == float(sigma_hint))):
                ub = dict(last[0])
                self.fits_skipped += 1
            elif nf is not None and nf[1] == cfg and self._reuse(adds, nf[0], len(ch)):
                self.fits_skipped += 1   # not identified at (almost) these data: the same data are not identified again
                return None
            else:
                self.fits_run += 1
                ub = tobit_upper(p, x, y, c, tol, deff=float(np.mean(reps)) if reps else 1.0, sigma_hint=sigma_hint,
                                 warm_b=last[0]["per_lookup_us"] if last is not None else None)
                if ub is None:
                    self._nofit = (adds, cfg)
                    return None
                self._nofit = None
                self._ub = (dict(ub), adds, cfg, float(sigma_hint))
            ub.update(state="upper", lines=float(len(ch)), df=lines_unc - 2.0, se_us=float("nan"), converged=True, near_lo=share, near_hi=0.0,
                      cens_share=share, n=float(y.size), n_unc=float((~cens).sum()))
            return ub
        # formhp-tiercost-gate-1109: the Tobit line fit is gated like the bound above -- no new line since the last fit, or fewer than
        # LK_REFIT_FRAC of the window's lines new: the last result is taken (counts / df / lines current), the Newton iteration does not run
        fl = self._fl
        new_df = lines_unc - 2.0
        if fl is not None and fl[2] == cfg and self._reuse(adds, fl[1], len(ch)):
            if fl[0] is None:
                self.fits_skipped += 1
                return None
            if (float(fl[0]["df"]) >= 1.0) == (new_df >= 1.0):
                out = dict(fl[0])
                lvl = y - c
                fin = np.isfinite(lvl)
                out.update(df=new_df, lines=float(len(ch)), n=float(y.size), n_unc=float((~cens).sum()), cens_share=share,
                           near_lo=float((fin & (lvl >= 0) & (lvl <= tol)).mean()), near_hi=float((fin & (lvl > tol) & (lvl <= 3.0 * tol)).mean()))
                self.fits_skipped += 1
                return out
        self.fits_run += 1
        out = tobit_line(p, x, y, c, per_line, lines_unc, tol)
        if out is None:
            self._fl = (None, adds, cfg)
            return None
        out["lines"] = float(len(ch))
        out["state"] = "fit" if out["converged"] else "young"
        self._fl = (dict(out), adds, cfg)
        return out


_RG_HIGH = [0]


def _rounds_seen() -> Optional[int]:
    """Decode rounds the round-gap instrument has counted so far (python launches + C++ RUN rounds, each RUN round as ``run_gap`` consumed it), read
    from its existing state. That state resets its window lists BEFORE it bumps ``lines`` (roundgap ``_line`` / ``run_gap``), so a read between the two
    is 64 short: the value returned never goes below the highest one seen (``_RG_HIGH``), a monotone counter (during that moment it stands still: a
    round launched in it is missed, none is invented). None when the instrument is off / not importable: no round source (``rounds_src=off``)."""
    try:
        from flliper.srt import formhp_roundgap as rg

        if not rg.on():
            return None
        st = rg._S
        v = (int(st["lines"]) + int(st["run_lines"])) * rg.EVERY + len(st["gaps"]) + len(st["run_gaps"])
        if v > _RG_HIGH[0]:
            _RG_HIGH[0] = v
        return _RG_HIGH[0]
    except Exception:  # noqa: BLE001 -- an instrument
        return None


class TierCostRecorder:
    """See the module docstring. ``on_row`` runs in the executor observer's drain (one counter test per layer outside the
    sampled rounds); ``on_clock`` runs once per FORMHP-GRAPHCLOCK line."""

    #: k46e (point 4): the data version -- ONE box per recorder, shared with the clock's shallow snapshots (``on_clock``: ``copy.copy``); moved
    #: by every add / merge of an owned fit and by a regime change (it REPLACES a tier's fits). None until ``__init__`` made it
    _verbox: Optional[List[int]] = None

    def __init__(self, key: str, *, layers: int, top_k: int, max_decode_rows: int, every: int,
                 previous: Optional[Mapping[str, Any]] = None, path: Optional[str] = None, boot: str = "",
                 model: str = "", cards_mib: Sequence[int] = (), emit: Any = None,
                 peer_classes: Optional[Mapping[int, str]] = None, class_rank: Optional[Mapping[str, float]] = None):
        self.key = key
        #: formhp-p1cascade-1107 (Plan 5K P1 (3)): partner tier code -> card class name ('3080', 'v100_x16', 'v100_x4' ...). None / one class
        #: = the pooled ``peer`` fit as before (the three-card form). Two or more classes: ``peer`` is the fit of the REFERENCE class (the
        #: class of the first partner tier) and every other class gets a fit of its own ('peer:<class>'), fed by that class's seats'
        #: own layer legs (``on_clock(seat_legs=..)``) against that class's own touched experts -- one pooled fit mixed the 3080s' touched
        #: experts with the V100 seat's late arrival (peer=58.5+5.8/expert for both classes).
        self.peer_classes: Dict[int, str] = {int(t): str(c) for t, c in (peer_classes or {}).items()}
        #: v100cardload-1109 (F3): the partner tiers whose distinct experts per decode round are kept for the FORMHP-CARDLOAD line (peer1 / peer2 always,
        #: every further partner tier the boot's classes name -- the V100 seats' codes 4, 5); the host (tier 0) is counted by ``_host_d``
        self._seat_tiers: Tuple[int, ...] = tuple(sorted({1, 2} | set(self.peer_classes)))
        order: List[str] = []
        for t in sorted(self.peer_classes):
            if self.peer_classes[t] not in order:
                order.append(self.peer_classes[t])
        self.class_order: List[str] = order
        self.multi_class = len(order) > 1
        self.last_host_stats: Optional[Tuple[float, int]] = None
        #: formhp-classcost-lookup-1107: the classes' static link-rate keys (smaller = faster, ``formhp_topology.class_rank_keys``) -- THE order of the monotony rules
        self.class_rank: Optional[Dict[str, float]] = {str(k): float(v) for k, v in class_rank.items()} if class_rank else None
        #: running means of the touched experts / chance of a request per class over the lines so far (EWMA 0.3), the operating point at which
        #: a class's fitted cost is compared (``measured_scale``)
        self._opmean: Dict[str, Tuple[float, float]] = {}
        self.L = int(layers)
        self.top_k = max(1, int(top_k))
        self.cap = self.top_k * max(1, int(max_decode_rows))
        self.every = max(1, int(every))
        self.previous = dict(previous) if previous else None
        self.path = path or store_path()
        self.boot = boot
        self.model = model
        self.cards = [int(c) for c in cards_mib]
        self.emit = emit or logger.info
        #: the fitted keys: the three tiers + (multi-class) 'peer:<class>' of every class beyond the reference one
        self.keys: List[str] = list(TIERS) + [f"peer:{c}" for c in order[1:]] if self.multi_class else list(TIERS)
        self.fits = {t: Fit2() for t in self.keys}
        #: §35: points per line of each tier (host 1, peer / cpu one per layer), the evidence bound, carried / rejected points
        self.per_line = {"host": 1.0, "peer": float(self.L), "cpu": float(self.L), **{k: float(self.L) for k in self.keys[3:]}}
        self.carried = {t: 0.0 for t in self.keys}
        self.rejected = {t: 0 for t in self.keys}
        #: §51b (review s35 H1/M1): this boot's points -- all of them (``raw``, the regime door) and the accepted ones (``fresh``: the evidence
        #: bound and the outlier gate's basis, never the carry); ``regime``: the tier's model was replaced by the boot's unfiltered points
        self.raw = {t: Fit2() for t in self.keys}
        self.fresh = {t: Fit2() for t in self.keys}
        self.regime = {t: False for t in self.keys}
        #: formhp-classcost-lookup-1107: per class the newest points of (request chance, lookups of the class's latest seat, leg, censoring level)
        #: and the host's per-lookup fit (one point per line, no censoring); the fits are cached per GRAPHCLOCK line (``_lk_cache``)
        self.lk: Dict[str, LkWindow] = {c: LkWindow() for c in self.class_order} if self.multi_class else {}
        #: v100-1225: per class the earlier starts' own fits (this start's own is one more, however often it is written) and the last mean made with this start's: (its own slope and error, mean, fixed part)
        self._lk_seen: Dict[str, List[Dict[str, Any]]] = {c: [f for f in fits_of_starts(self.previous, c) if not boot or f["boot"] != boot] for c in self.lk}
        self._lk_mean: Dict[str, Tuple[Tuple[float, float], Dict[str, float], Optional[float]]] = {}
        #: v100-1225 (FORMHP-SEEN-THERE): how the windows' points were told into arrivals and bounds: "look" = by the kernels' own word, "" = by the time since the start of the wait. The two do not mix
        self._lk_judged = ""
        self.lk_host = Fit2()
        self._verbox = [0]
        self._own()
        self._lk_cache: Dict[str, Dict[str, Any]] = {}
        self._lkop: Dict[str, Tuple[float, float]] = {}
        #: formhp-classcost-lookup-1107 (review H2, §3c): the clock path only STASHES a line's raw arrays here (``collections.deque``: append / popleft
        #: are thread safe); the points, the windows and the Tobit fits are built by :meth:`lk_refresh` -- as a job of ``formhp_round_side.SideWorker``
        #: when :meth:`attach_side` registered it (the result is swapped in atomically), else inline as before
        self._lk_k = 0
        self._lk_on = False
        self._lk_pending: "collections.deque" = collections.deque(maxlen=64)
        #: the side job also PUBLISHES (entry + JSON write + the scale event to the planner): ``on_clock`` only asks for it (review A5 / the merge gate: nothing but a stash and
        #: a kick between two RUNs)
        self._pub_req = False
        self.pub_line = ""
        self._clk_pending: "collections.deque" = collections.deque(maxlen=16)   # interval snapshots waiting for the side job
        self._lk_side: Optional[str] = None
        #: formhp-tiercost-gate-1109: the job's own effect numbers (FORMHP-ROUND-SIDE shows results=0 / applies=0 for it BY DESIGN: the tick swaps
        #: ``_lk_cache`` and publishes on the side thread itself, nothing is handed to the scheduler). fits: Newton / bound fits computed vs taken
        #: from the last result (gate ``LK_REFIT_FRAC``); ticks: this job's start / end ns in a small ring (no log line per tick), the tick
        #: ms and whether the tick met a decode round of the round-gap instrument, in windows closed by each count line.
        self.lk_fits_run = 0
        self.lk_fits_skipped = 0
        self.lk_fit_fail = 0
        self.lk_inline = 0          # refreshes that ran INLINE in the scheduler thread's clock path (no side worker: the fallback)
        self.lk_ticks = 0
        self.lk_ticks_in_round = 0
        self._lk_ring: "collections.deque" = collections.deque(maxlen=LK_RING)   # (t0_ns, t1_ns, in_round), time.monotonic_ns
        self._lk_win: List[Tuple[float, bool]] = []                              # (tick ms, met a decode round) since the last count line
        #: the class's partner tiers and seats (precomputed: the sampled round's per-layer work indexes with these)
        self._cls_tiers: Dict[str, Tuple[int, ...]] = {}
        for t_, c_ in self.peer_classes.items():
            self._cls_tiers[c_] = tuple(sorted(self._cls_tiers.get(c_, ()) + (int(t_),)))
        self.carry_reset: Optional[str] = None
        self.host_invalid = 0
        self.carry_w = 0.0
        self.carry_age_h: Optional[float] = None
        self._carry(self.previous)
        self.rows_hist: Dict[int, int] = {}
        #: F3 (hostslots-flach-1106): the chunk room's fresh lends of THIS boot in MiB (note_lend), chained with the stored entry's
        #: ``lend_mib_samples`` in entry() -- the next plan's lend assumption (plan_lend_rows)
        self.lend_mib: List[float] = []
        self.lines = 0
        #: nemochonk-1223: the tiers the last clock line had no price for, and why (:func:`publish_clock`)
        self.held = ""
        self.written = 0
        self._round = -1
        self._sample = False
        self._host_round = 0.0
        self._host_any = 0.0
        self._reset()

    def _reset(self) -> None:
        L = self.L
        self._n = np.zeros(L)
        self._dc = np.zeros(L)
        self._pc = np.zeros(L)
        self._dp = np.zeros(L)
        self._pp = np.zeros(L)
        #: formhp-peerskew-1104 (FIX 2, review 1105): distinct active experts of peer1 / peer2 per layer over the interval
        #: (TIER_PEER1=1, TIER_PEER2=2 of the tier table) -- FORMHP-PEERSKEW count1_med / count2_med, to see whether the
        #: per-layer skew comes from the expert split. Python lists: on_row runs on the host's serial drain before the verify
        #: replay (formhp_construct.counts_all), a numpy scalar += there costs ~200 ns/layer vs ~40 ns for a Python one
        #: (measured +44 us per sampled round on the desktop); np.asarray happens once, here off the hot path.
        self._dp1: List[float] = [0.0] * L
        self._dp2: List[float] = [0.0] * L
        #: formhp-p1cascade-1107: per class (multi-class only) the distinct experts of the class's tiers (max over its tiers, as the pooled
        #: fit takes max(d1, d2)) and the chance the class had any, per layer
        self._dcls: Dict[str, np.ndarray] = {c: np.zeros(L) for c in self.class_order} if self.multi_class else {}
        self._pcls: Dict[str, np.ndarray] = {c: np.zeros(L) for c in self.class_order} if self.multi_class else {}
        #: formhp-classcost-lookup-1107: the routed LOOKUPS (sum of the window's per-expert counts) of the class's latest seat per layer, and the host's
        #: per window -- the regressor of the per-lookup class cost (the same ``row`` the observer already hands over, one weighted bincount)
        self._ltier = np.zeros((L, LK_TIERS)) if self.multi_class else None
        self._nl = np.zeros(L)   # rounds of this interval whose lookups were counted, per layer
        self._host_lk: List[float] = []
        self._host_round_lk = 0.0
        self._host_d: List[float] = []
        self._host_p: List[float] = []
        #: formhp-moewin-1029: distinct host experts per (sampled round, layer) -- FORMHP-GRAPHCLOCK host_experts_med/max
        self._host_l: List[int] = []
        #: v100cardload-1109 (F3): per tracked partner tier (``_seat_tiers`` order) the distinct experts summed over the layers of the sampled round
        #: in progress (``_sr``) and, per finished sampled round, their layer mean (``_seat_d``) -- FORMHP-CARDLOAD experts_per_round / experts_p90.
        #: Plain Python ints / lists: ``on_row`` is the host's serial drain
        self._sr: List[int] = [0] * len(self._seat_tiers)
        self._seat_d: List[List[float]] = [[] for _ in self._seat_tiers]

    # -- §35: carried evidence, the current model, the outlier gate -----------------------------------------------------
    def _carry(self, prev: Optional[Mapping[str, Any]]) -> None:
        """The stored running sums enter this boot's fits weighted by age (at most ``carry_lines`` lines' worth per tier)."""
        if not prev:
            return
        try:
            age = max(0.0, time.time() - float(prev.get("t", 0) or 0))
        except (TypeError, ValueError):
            return
        hl = half_life_s()
        if hl <= 0 or not prev.get("t"):
            return
        mine, theirs = code_rev(), str(prev.get("rev", "") or "")
        if mine and theirs and mine != theirs:
            self.carry_reset = f"rev {theirs[:12]}->{mine[:12]}"  # §51b: another code revision -- its sums are not this code's cost
            return
        w = 0.5 ** (age / hl)
        self.carry_w, self.carry_age_h = w, age / 3600.0
        cap = carry_lines()
        for t in self.keys:
            ent = self._prev_ent(prev, t)
            if not isinstance(ent, dict) or "sums" not in ent:
                continue
            ts = ent.get("t_sums")      # q15: a tier kept over short boots names the time its sums were measured: they age from there, not from the last write
            w_t = 0.5 ** (max(0.0, time.time() - float(ts)) / hl) if isinstance(ts, (int, float)) and ts else w
            f = Fit2.from_list(ent["sums"], w_t)
            if f is None:
                continue
            lim = cap * self.per_line[t]
            if f.n > lim > 0:
                f = Fit2.from_list(f.to_list(), lim / f.n)
            elif lim <= 0:
                f = None
            if f is not None:
                self.fits[t].merge(f)
                self.carried[t] = f.n

    @staticmethod
    def _prev_ent(prev: Optional[Mapping[str, Any]], t: str) -> Any:
        """The stored entry of fit key ``t``: a tier key directly, 'peer:<class>' under ``peer_classes``."""
        if not prev:
            return None
        if t in TIERS:
            return prev.get(t)
        pc = prev.get("peer_classes")
        return pc.get(t.split(":", 1)[1]) if isinstance(pc, dict) else None

    def _blurs(self, t: str, ab: Tuple[float, float], prev_t: Any) -> bool:
        """qwen-uebertrag-1223 (q15): would this boot's fit put a per-expert term that is NOT told apart from zero in the place of one that is? Boot 2639e5248a (43 minutes, 23.12.2026)
        had its 8 lines and wrote peer 83.56+1.22 (se 0.81, 9.7 lines) over 65.45+0.5545 (266 lines); the next plan found "no measured slope" and spread the experts evenly again. Asked with
        the plan's own test (:func:`slope_unmeasured`). A change of regime (the stored model rejected nearly every point) replaces all the same."""
        if self.regime[t] or not isinstance(prev_t, dict) or prev_t.get("sums") is None:
            return False
        per = float(self.per_line[t])
        new = {"fixed_us": ab[0], "per_expert_us": ab[1], "n": self.fits[t].n, "sums": self.fits[t].to_list()}
        return slope_unmeasured(prev_t, per) == "" and slope_unmeasured(new, per) != ""

    def _enough(self, t: str) -> bool:
        """§51b (review s35 M1): this boot's OWN accepted points reach the evidence bound -- the carry never opens it."""
        return self.fresh[t].n >= min_lines() * self.per_line[t]

    def _model(self, t: str) -> Optional[Tuple[float, float]]:
        """(fixed, per expert) the outlier gate compares against: this boot's fit of its own accepted points once it has the evidence (§51b:
        never the carry-mixed fit -- new evidence is judged against itself), else the stored numbers."""
        if self._enough(t) or self.regime[t]:
            ab = self.fresh[t].solve()
            if ab is not None:
                return ab
        prev = self._prev_ent(self.previous, t)
        if isinstance(prev, dict):
            try:
                return float(prev["fixed_us"]), float(prev["per_expert_us"])
            except (KeyError, TypeError, ValueError):
                return None
        return None

    def _add(self, t: str, p: float, d: float, y: float, model: Optional[Tuple[float, float]], k: float) -> None:
        self.raw[t].add(p, d, y)
        if model is not None and k > 0:
            yh = model[0] * p + model[1] * d
            if yh > 0 and (y > k * yh or y * k < yh):
                self.rejected[t] += 1
                return
        self.fits[t].add(p, d, y)
        self.fresh[t].add(p, d, y)

    def _regime_check(self, t: str) -> None:
        """§51b (review s35 H1): the escape door, once per boot and tier -- with ``min_lines`` lines of this boot's points and at least
        ``regime_share`` of them rejected, the tier changed regime (an image / kernel step, a lasting other load): the boot's UNFILTERED points
        become the fit and the gate's basis, the carry leaves this tier (status ``regime_change``)."""
        if self.regime[t] or outlier_x() <= 0:
            return
        raw = self.raw[t]
        if raw.n < min_lines() * self.per_line[t] or raw.n <= 0:
            return
        if self.rejected[t] < regime_share() * raw.n:
            return
        f = Fit2.from_list(raw.to_list())
        g = Fit2.from_list(raw.to_list())
        if f is None or g is None or f.solve() is None:
            return
        self.fits[t], self.fresh[t] = f, g
        self.carried[t] = 0.0
        self.regime[t] = True
        self._own()
        self._verbox[0] += 1

    # -- feeds --------------------------------------------------------------------------------------------------------
    def on_row(self, layer: int, row: Any, tier_row: Any) -> None:
        l = int(layer)
        if l == 0:
            self._round += 1
            self._sample = (self._round % self.every) == 0
            self._host_round = 0.0
            self._host_any = 0.0
            self._host_round_lk = 0.0
            self._sr = [0] * len(self._seat_tiers)   # v100cardload-1109: a new round starts its per-seat sums at zero
            if self._sample:   # the stride counts SAMPLED rounds (a stride of the raw round number would never fire for an ``every`` that is a multiple of it)
                self._lk_k += 1
                self._lk_on = self.multi_class and (self._lk_k % LK_STRIDE) == (1 % LK_STRIDE)
        if not self._sample or not 0 <= l < self.L:
            return
        r = np.asarray(row, dtype=np.float64).reshape(-1)
        tot = float(r.sum())
        if tot <= 0 or tot > self.cap:  # a prefill window (or an empty one): not a decode operating point
            if l == 0:
                self._sample = False
            return
        tiers = np.asarray(tier_row).astype(np.int64)[: r.size]
        d = np.bincount(tiers[r > 0], minlength=4)
        if self.multi_class:   # formhp-p1cascade-1107: per card class, distinct experts (max over the class's tiers)
            for c, ts in self._cls_tiers.items():
                dc = max((int(d[t]) for t in ts if t < d.size), default=0)
                self._dcls[c][l] += dc
                self._pcls[c][l] += 1.0 if dc > 0 else 0.0
            if self._lk_on:   # formhp-classcost-lookup-1107: the lookups per tier, every LK_STRIDE-th sampled round; the side job pools the class's seats
                lk = np.bincount(tiers, weights=r, minlength=LK_TIERS)
                self._ltier[l] += lk[:LK_TIERS]
                self._nl[l] += 1.0
                self._host_round_lk += float(lk[0])
        d1, d2 = int(d[1]), int(d[2])          # formhp-peerskew-1104 FIX 2: the two int() conversions happen ONCE
        self._n[l] += 1
        self._dc[l] += d[3]
        self._pc[l] += 1.0 if d[3] > 0 else 0.0
        dp = max(d1, d2)                        # unchanged, bit-identical to the planner's peer fit
        self._dp[l] += dp
        self._pp[l] += 1.0 if dp > 0 else 0.0
        self._dp1[l] += d1                      # formhp-peerskew-1104: keep the split the fit collapses into max()
        self._dp2[l] += d2
        self._host_round += float(d[0])
        self._host_any += 1.0 if d[0] > 0 else 0.0
        self._host_l.append(int(d[0]))
        nd = d.size                             # v100cardload-1109 (F3): the partners' distinct experts of this layer (store only; the stats are read per line)
        sr = self._sr
        for i, t in enumerate(self._seat_tiers):
            if t < nd:
                sr[i] += int(d[t])
        if l == 0:
            rows = int(round(tot / self.top_k))
            self.rows_hist[rows] = self.rows_hist.get(rows, 0) + 1
        if l == self.L - 1:
            self._host_d.append(self._host_round / self.L)
            self._host_p.append(self._host_any / self.L)
            for i, v in enumerate(self._sr):
                self._seat_d[i].append(v / self.L)
            if self._lk_on:
                self._host_lk.append(self._host_round_lk / self.L)
            self._host_round_lk = 0.0

    def on_rows(self, rows: Any, tier_rows: Any) -> None:
        """formhp-rundenaufwand-1027: one drain (row ``l`` = layer ``l``, ``l = 0 ..``) -- exactly :meth:`on_row` per layer in
        order, but an unsampled round (``every - 1`` of ``every``) stops after layer 0 instead of 47 more no-op calls."""
        n = len(rows)
        for l in range(n):
            self.on_row(l, rows[l], tier_rows[l])
            if not self._sample:
                return

    def _note_operating_point(self) -> None:
        """formhp-p1cascade-1107: per class the interval's mean touched experts and request chance over the sampled layer-windows (EWMA 0.3)."""
        if not self.multi_class:
            return
        n = float(self._n.sum())
        if n <= 0:
            return
        for c in self.class_order:
            d, p = float(self._dcls[c].sum()) / n, float(self._pcls[c].sum()) / n
            old = self._opmean.get(c)
            self._opmean[c] = (d, p) if old is None else (0.7 * old[0] + 0.3 * d, 0.7 * old[1] + 0.3 * p)

    def class_window_costs(self) -> Optional[Dict[str, float]]:
        """formhp-p1cascade-1107: per card class the fitted cost (us) of ONE layer window at its own operating point, ``fixed x P(request) +
        per_expert x D`` -- measured on that class's own seats' legs. None until every class has this boot's evidence (``min_lines``) and a
        fit (the caller then keeps the link-rate scale), or for a one-class form."""
        if not self.multi_class:
            return None
        out: Dict[str, float] = {}
        for i, c in enumerate(self.class_order):
            key = "peer" if i == 0 else f"peer:{c}"
            ab = self.fits[key].solve() if self._enough(key) else None
            op = self._opmean.get(c)
            if ab is None or op is None:
                return None
            out[c] = ab[0] * op[1] + ab[1] * op[0]
        return out

    # -- k46e (point 4):
    # the prices below are read once a settled exchange, once a plan and by the buffer swap's heat gate per
    # candidate (py-spy of ace55ab8ff: tier_costs -> tier_cost_marginal -> marginals / solve / stderr_b / measured_slope), their data
    # moves once a FORMHP-GRAPHCLOCK line (the fits) or a side-job run (the lookup table)
    def _own(self) -> None:
        """Every fit the prices read reports its changes to this recorder's version box (``Fit2._vbox``): a regime change's new fits too --
        also when the change runs on the side thread's snapshot (the box is the original's)."""
        for f in (*self.fits.values(), *self.fresh.values(), self.lk_host):
            f._vbox = self._verbox

    def data_key(self) -> Tuple[Any, ...]:
        """Everything :meth:`marginals`, :meth:`lookup_marginals` and :meth:`measured_slope` read, as a cheap key: the data version
        (``_verbox``: every ``add`` / ``merge`` of an owned fit, a regime change), the regime flags (tests set them in place), the lookup
        table and the stored entry by reference (production swaps both whole) and the table's size (a test drops a class in place),
        the evidence bound (an env read). The same key = the same numbers."""
        lk = self._lk_cache
        return (self._verbox[0], lk, len(lk), self.previous, min_lines(), tuple(self.regime.values()))

    def _memo(self, name: str, fn: Any) -> Any:
        key = self.data_key()
        memo = self.__dict__.get("_k46e_memo")
        if memo is None:
            memo = self.__dict__["_k46e_memo"] = {}
        hit = memo.get(name)
        if hit is not None and hit[0] == key:
            return hit[1]
        val = fn()
        memo[name] = (key, val)
        return val

    def marginals(self) -> Dict[str, Tuple[float, Optional[float], str, Optional[float]]]:
        return dict(self._memo("marginals", self._marginals))

    def _marginals(self) -> Dict[str, Tuple[float, Optional[float], str, Optional[float]]]:
        """formhp-tiercost-class-1107: per fitted key (``host`` / ``peer`` = the reference class / ``cpu`` / ``peer:<class>``) ``(per-expert cost in
        us, its standard error, source, degrees of freedom)``. Source ``fit`` = this boot's NNLS fit with the evidence of the stored entry
        (``_enough``: ``min_lines`` lines of accepted points, or a regime change) -- then ``se`` / ``df`` come from the LINES (review F3); ``young``
        = identified but below that evidence (``tier_cost_marginal`` always took it, so it still counts there; the route gaps do not price from it:
        seed); ``kept`` = the stored entry's number (no se). A key without a positive per-expert term is absent. The swap tuner's route gaps price
        from this -- the planner's class fits, not a second measurement (before: ``tier_cost_marginal`` read ``fits['peer']`` = the 3080 class for
        EVERY partner)."""
        out: Dict[str, Tuple[float, Optional[float], str, Optional[float]]] = {}
        for t in self.keys:
            f = self.fits[t]
            ab = f.solve()
            if ab is not None and ab[1] > 0:
                if self._enough(t) or self.regime[t]:
                    sd = f.stderr_b(self.per_line[t])
                    out[t] = (float(ab[1]), sd[0] if sd else None, "fit", sd[1] if sd else None)
                else:
                    out[t] = (float(ab[1]), None, "young", None)
                continue
            prev = self._prev_ent(self.previous, t)
            pv = float(prev.get("per_expert_us", 0.0)) if isinstance(prev, dict) else 0.0
            if pv > 0:
                out[t] = (pv, None, "kept", None)
        return out

    def measured_slope(self, t: str) -> Tuple[Optional[float], Optional[float], Optional[float], str]:
        return self._memo(f"slope:{t}", lambda: self._measured_slope(t))

    def _measured_slope(self, t: str) -> Tuple[Optional[float], Optional[float], Optional[float], str]:
        """nemochonk-1219 (e24): ``(per-expert us, se, df, '')`` of fit key ``t`` (host / peer / cpu / 'peer:<class>') when its per-expert term
        is a MEASUREMENT by the rule of the plan (:func:`slope_unmeasured`: positive and told apart from zero by its own evidence, the two-sided
        95 % t quantile) -- this boot's fit with the evidence of the store (``marginals`` source ``fit``), else the stored entry it started
        from (``kept``: its sums give se / df); ``(None, None, None, why)`` otherwise (a young fit, no positive term, not told apart). The
        buffer swap's heat gate reads it: no card <-> card move by heat without a measured slope."""
        from flliper.srt.layers.moe.formhp_swap_tune import t_quantile

        if t not in self.keys:
            return None, None, None, f"no fit key {t!r} on this boot"
        m = self.marginals().get(t)
        if m is None:
            why = slope_unmeasured(self._prev_ent(self.previous, t), self.per_line[t])
            return None, None, None, (why or "no positive per-expert term")
        b, se, src, df = m
        if src == "fit":
            if se is not None and df is not None and not float(b) >= float(t_quantile(df)) * float(se):
                return None, None, None, (f"this boot's fit {float(b):.4g} us/expert is not told apart from zero (se {float(se):.4g}, it needs "
                                          f"{float(t_quantile(df)):.3g} se)")
            return float(b), (None if se is None else float(se)), (None if df is None else float(df)), ""
        # ``kept`` / ``young`` (this boot's own points below the evidence bound): the STORED entry decides, by its own sums
        prev_t = self._prev_ent(self.previous, t)
        if not isinstance(prev_t, Mapping):
            return None, None, None, f"{src}: this boot's fit is below the evidence bound ({min_lines():g} lines) and the store has no entry"
        why = slope_unmeasured(prev_t, self.per_line[t])
        if why:
            return None, None, None, "stored: " + why
        sd = None
        try:
            f = Fit2.from_list(prev_t.get("sums")) if prev_t.get("sums") is not None else None
            sd = f.stderr_b(self.per_line[t]) if f is not None else None
        except Exception:  # noqa: BLE001 -- no standard error: the number at its word
            sd = None
        return float(prev_t.get("per_expert_us", 0.0)), (float(sd[0]) if sd else None), (float(sd[1]) if sd else None), ""

    def _prev_lookup(self, c: str) -> Optional[Dict[str, Any]]:
        """The previous boot's per-lookup entry of class ``c`` (or ``'host'``) if it is a real measurement -- ``fit`` / ``upper``, or a ``kept``
        copy of one (``was``); None for a young entry."""
        e = ((self.previous or {}).get("lookup_host") if c == "host" else ((self.previous or {}).get("lookup_classes") or {}).get(c))
        if not isinstance(e, dict):
            return None
        was = e.get("was") if e.get("status") == "kept" else e.get("status")
        if was not in ("fit", "upper") and not (c == "host" and e.get("status") in (None, "fit")):
            return None
        if was == "fit" and wide_price(e):
            return None
        try:
            if float(e["per_lookup_us"]) < 0.0:
                return None
        except (KeyError, TypeError, ValueError):
            return None
        return dict(e, was=was or "fit")

    def lookup_marginals(self) -> Dict[str, Tuple[float, Optional[float], str, Optional[float]]]:
        return dict(self._memo("lookup_marginals", self._lookup_marginals))

    def _lookup_marginals(self) -> Dict[str, Tuple[float, Optional[float], str, Optional[float]]]:
        """formhp-classcost-lookup-1107: per class (and ``'host'``) the cost PER LOOKUP in us -- ``(per-lookup us, se, source, df)`` -- from the
        seats' legs (Tobit with the censoring, :func:`tobit_line`; the one-sided bound for an (almost) all-censored class, :func:`tobit_upper`).
        Source, in this ORDER OF PRECEDENCE (review M1): ``fit`` (this boot, >= ``min_lines`` lines, converged, with se) / ``upper`` (this boot's
        95 % upper bound, no point estimate: the value IS b_ub) > ``kept`` / ``kept-upper`` (the previous boot's measurement, no se) > ``young``
        (this boot below the evidence, or its error larger than the price, :func:`wide_price`: prices nothing). A class with none is ABSENT -- never borrowed from another class."""
        out: Dict[str, Tuple[float, Optional[float], str, Optional[float]]] = {}
        for c in (self.class_order if self.multi_class else ()):
            f = self._lk_cache.get(c)
            enough = f is not None and f.get("lines", 0.0) >= min_lines()
            if f is not None and enough and f.get("state") == "fit" and np.isfinite(f.get("se_us", float("nan"))) and not wide_price(f):
                out[c] = (float(f["per_lookup_us"]), float(f["se_us"]), "fit", float(f["df"]))
            elif f is not None and enough and f.get("state") == "upper":
                out[c] = (float(f["per_lookup_us"]), None, "upper", None)
            else:
                pv = self._prev_lookup(c)
                if pv is not None:
                    out[c] = (float(pv["per_lookup_us"]), None, "kept" if pv["was"] == "fit" else "kept-upper", None)
                elif f is not None:
                    out[c] = (float(f["per_lookup_us"]), None, "young", None)
        ab = self.lk_host.solve()
        if ab is not None and self.lk_host.n >= min_lines():
            sd = self.lk_host.stderr_b(1.0)
            out["host"] = (float(ab[1]), sd[0] if sd else None, "fit", sd[1] if sd else None)
        else:
            pv = self._prev_lookup("host")
            if pv is not None:
                out["host"] = (float(pv["per_lookup_us"]), None, "kept", None)
            elif ab is not None:
                out["host"] = (float(ab[1]), None, "young", None)
        return out

    def lookup_seen(self) -> Dict[str, List[Dict[str, Any]]]:
        """v100-1225: per class the own fits of the starts the entry hands on, this one's last (written anew at every entry of the start, one record a start)."""
        out: Dict[str, List[Dict[str, Any]]] = {}
        for c in self._lk_seen:
            f = self._lk_cache.get(c)
            mine = None if f is None else _own_fit(dict(f, **(f.get("own") or {}), status=f.get("state")), self.boot, int(time.time()), code_rev())
            got = (self._lk_seen[c] + ([dict(mine, rows=self.rows())] if mine is not None else []))[-LK_SEEN_KEEP:]
            if got:
                out[c] = [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in e.items()} for e in got]
        return out

    def lookup_costs(self) -> Dict[str, Dict[str, Any]]:
        """The cached per-class fits of the last side-job run (``state`` / ``fixed_us`` / ``per_lookup_us`` / ``se_us`` / ``df`` / ``n`` / ``n_unc`` /
        ``cens_share`` / ``converged`` / ``lines``) -- for the store entry and the log lines."""
        return dict(self._lk_cache)

    def scale_detail(self) -> Optional[Dict[str, Dict[str, Any]]]:
        """formhp-cascade-x4cost-1107: per class the cascade's speed at EQUAL WORK and what it came from -- ``fixed`` / ``per`` of the class's
        own fit (this boot's NNLS, ``n`` points), its own operating point, the window cost at the common touched-expert count and the A1 floor
        (:func:`flliper.srt.formhp_class_cost.equal_work_speeds`: the plan's class model, one function for both). None until every class has this
        boot's evidence (``min_lines``), for a one-class form, or when a class has no usable operating point / cost: the planner then keeps the
        scale it last had -- the boot's link rates before the first measured one, the last measured one after it (nothing is published)."""
        if not self.multi_class:
            return None
        from flliper.srt import formhp_class_cost as cc

        # formhp-classcost-lookup-1107: the V100 seats are bound by their LOOKUPS (compute grows with rows x top_k, a high fixed part per layer): when
        # every class has this boot's per-lookup evidence the speed is priced per lookup at the common lookup count. A class with only an upper
        # bound (``upper``: its legs are all censored) enters with b_ub; its position in the ORDER counts only when it is resolved against every
        # slower-by-topology fit class (b_ub < b - t x se) -- else the topology order stands and the link-rate scale stays (None).
        lkm = self.lookup_marginals()
        if self._lk_cache and all(c in self._lk_cache and self._lk_cache[c].get("lines", 0.0) >= min_lines() and c in self._lkop
                                  and self._lkop[c][0] > 0 and lkm.get(c, (0, 0, "young"))[2] in ("fit", "upper") for c in self.class_order):
            order = sorted(self.class_order, key=lambda k: (cc.rank_of(list(self.class_order), self.class_rank)[k], k))   # by the cards' link rates
            for i, c in enumerate(order):
                if lkm[c][2] != "upper":
                    continue
                from flliper.srt.layers.moe.formhp_swap_tune import t_quantile

                for c2 in order[i + 1:]:
                    v2 = lkm[c2]
                    if v2[2] == "upper":   # review B4: two ceilings say nothing about their order -> the topology order stands
                        return None
                    if v2[2] == "fit" and v2[1] is not None and not (lkm[c][0] < v2[0] - t_quantile(v2[3]) * v2[1]):
                        return None
            byl = {c: cc.ClassCost(c, self._lk_cache[c]["fixed_us"], self._lk_cache[c]["per_lookup_us"], "lookups", self._lk_cache[c]["n"],
                                   f"{lkm[c][2]} n={self._lk_cache[c]['n']:g} lines={self._lk_cache[c]['lines']:g}",
                                   "upper" if lkm[c][2] == "upper" else "measured") for c in order}
            nl = int(self.L)
            pt = cc.live_prefill_terms(nl)   # the measured prefill price of the compact seats (the plan's PrefillPrice numbers): the cascade's speed carries it too
            got = cc.equal_work_speeds(byl, dict(self._lkop), self.class_rank, {c: v["seat_us_layer"] for c, v in pt.items()} or None)
            if got:
                return got
        # formhp-classcost-lookup-1107: no per-DISTINCT fallback -- without per-lookup evidence for every class the planner keeps the scale it last had
        # (the boot's link rates before the first measured one); the per-expert fits stay in the entry for the tier prices only
        return None

    def measured_scale(self) -> Optional[Dict[int, float]]:
        """formhp-p1cascade-1107 (Plan 5K P1 (3), 230v5m: the x16 sm70 card was the LATEST seat in 68-82 % of the layers from bs3 on):
        ``{partner tier: speed relative to the fastest class}`` (1.0 = the fastest class) -- the cascade's per-partner margin
        (``peer_margin_scale``) and load balance (``peer_bw``) take it in place of the link-rate guess: a heating expert on the slowest seat
        leaves it before an equally hot one on a fast seat.
        formhp-cascade-x4cost-1107 (230v6b: now the x4 was the latest seat in 73-82 %): the speed is the class's cost at EQUAL WORK
        (:meth:`scale_detail`), not the ratio of the window costs at each class's own load -- a card that carries fewer experts is not as fast
        as one that carries more at the same window time."""
        det = self.scale_detail()
        if not det:
            return None
        return {int(t): float(det[c]["speed"]) for t, c in self.peer_classes.items() if c in det}

    def _class_legs(self, seat_legs: Optional[Sequence[Any]]) -> Dict[str, np.ndarray]:
        """formhp-p1cascade-1107: per class the median (over the line's replays) of the class's LATEST seat leg per layer, us (NaN where no
        replay stamped that layer). ``seat_legs`` = one ``legs`` dict per replay (``formhp_graphclock.seat_legs_from_trace``:
        ``seat_n_layers`` / ``seat_n`` = one value per partner SEAT, seat s = tier ``peer_tier(s)``)."""
        from flliper.srt.formhp_placement import peer_seat

        seats_of: Dict[str, List[int]] = {c: [] for c in self.class_order}
        for t, c in self.peer_classes.items():
            st = peer_seat(t)
            if st is not None:
                seats_of[c].append(int(st))
        out: Dict[str, np.ndarray] = {}
        for c, ss in seats_of.items():
            per: List[List[float]] = [[] for _ in range(self.L)]
            for lg in seat_legs or ():
                if not isinstance(lg, dict):
                    continue
                for l, vals in zip(lg.get("seat_n_layers", ()), lg.get("seat_n", ())):
                    got = [vals[s] for s in ss if s < len(vals) and vals[s] is not None]
                    if got and 0 <= int(l) < self.L:
                        per[int(l)].append(float(max(got)))
            out[c] = np.array([float(np.median(x)) if x else np.nan for x in per])
        return out

    # -- formhp-classcost-lookup-1107: the per-lookup fits (side job) -------------------------------------------------------------
    def _lk_stash(self, seat_legs: Sequence[Any]) -> None:
        """Clock path (§3c: nothing but references): one line's interval arrays and its replays' legs, for the side job. ``_reset`` rebinds these
        arrays, so the stashed ones are not touched again."""
        self._lk_pending.append((self._n, self._pcls, self._ltier, self._nl, tuple(seat_legs)))

    def _lk_points(self, item: Tuple[Any, ...]) -> None:
        """One stashed line -> points in every class window and the class operating points. Per REPLAY (review M2) and per SEAT (the seats of a
        class pooled, not the class maximum): a point is (chance the class had a request, the seat's mean lookups per layer window of the interval,
        the seat's leg, the replay's censoring level). The lookups are the interval's mean per tier, not that replay's round (the round number is not
        in the stored legs: documented limit)."""
        from flliper.srt.formhp_placement import peer_seat

        n, pcls, ltier, nl, seat_legs = item
        ok = n > 0
        if not ok.any():
            return
        judged = "look" if any(isinstance(lg, dict) and lg.get("seat_there") is not None for lg in seat_legs) else ""
        if judged != self._lk_judged:   # v100-1225: the switch was turned (or the first line): no window holds points of both kinds
            self._lk_judged, self._lk_mean = judged, {}
            self.lk = {c: LkWindow() for c in self.lk}
        nn = np.where(ok, n, 1.0)
        for c in self.class_order:
            tiers = self._cls_tiers.get(c, ())
            seats = [(t, peer_seat(t)) for t in tiers if peer_seat(t) is not None]
            P: List[float] = []
            X: List[float] = []
            Y: List[float] = []
            C: List[float] = []
            for lg in seat_legs:
                if not isinstance(lg, dict):
                    continue
                there = lg.get("seat_there")
                if (there is not None) != bool(judged):
                    continue
                for i, (l, vals, cen) in enumerate(zip(lg.get("seat_n_layers", ()), lg.get("seat_n", ()), lg.get("seat_c", ()))):
                    l = int(l)
                    if not (0 <= l < self.L) or not ok[l]:
                        continue
                    for t, s_ in seats:
                        if s_ < len(vals) and vals[s_] is not None:
                            P.append(float(pcls[c][l] / nn[l]))
                            X.append(float(ltier[l, t] / nl[l]) if nl[l] > 0 else float("nan"))
                            Y.append(float(vals[s_]))
                            if there is not None:   # an answer that lay there came before its stamp: the leg is its own level
                                C.append(Y[-1] if there[i][s_] else float("nan"))
                            else:
                                C.append(float(cen) if cen is not None else float("nan"))
            if P:
                self.lk[c].add(np.array(P), np.array(X), np.array(Y), np.array(C), reps=sum(1 for lg in seat_legs if isinstance(lg, dict)))
            tot = float(nl.sum())
            if tiers and tot > 0:
                x = float(sum(float(ltier[:, t].sum()) for t in tiers)) / tot / len(tiers)   # mean lookups of one seat of the class per layer window
                tot = float(n.sum())
                p = float(pcls[c].sum()) / tot
                old = self._lkop.get(c)
                self._lkop[c] = (x, p) if old is None else (0.7 * old[0] + 0.3 * x, 0.7 * old[1] + 0.3 * p)

    def lk_refresh(self) -> Dict[str, Dict[str, Any]]:
        """SIDE JOB (review H2): drain the stashed lines into the windows, fit every class (Tobit / upper bound) and return the new cache; the
        caller swaps it in (:meth:`_lk_apply`). 8-10 ms per fit: never in the round path."""
        while True:
            try:
                item = self._lk_pending.popleft()
            except IndexError:
                break
            try:
                self._lk_points(item)
            except Exception as exc:  # noqa: BLE001 -- an instrument
                logger.debug("%s lk points failed: %s", MARK, exc)
        cache: Dict[str, Dict[str, Any]] = {}
        sg = [float(f["sigma_us"]) for f in self._lk_cache.values() if f.get("state") == "fit" and np.isfinite(f.get("sigma_us", float("nan")))]
        hint = float(np.median(sg)) if sg else 0.0   # review B2: the noise level of the classes that have a fit, for the quantile bound of a hidden one
        for c in self.class_order:
            w = self.lk[c]
            r0, s0 = w.fits_run, w.fits_skipped
            try:
                f = w.fit(hint)
            except Exception as exc:  # noqa: BLE001 -- an instrument
                logger.debug("%s lk fit failed: %s", MARK, exc)
                self.lk_fit_fail += 1
                f = None
            self.lk_fits_run += w.fits_run - r0
            self.lk_fits_skipped += w.fits_skipped - s0
            if f is not None:
                cache[c] = self._over_starts(c, dict(f, judged=self._lk_judged) if self._lk_judged else f)
        return cache

    def _over_starts(self, c: str, f: Dict[str, Any]) -> Dict[str, Any]:
        """v100-1225: this start's fit ``f`` of class ``c`` with the slope of all the starts (:func:`slope_of_starts`) and the fixed part this start's points give at it; ``own`` = the fit as it was. An earlier
        start of another known code revision does not count (§51b), nor one whose points were told apart in another way. ``f`` itself while there is no earlier one, below ``min_lines()``, for a bound, or
        switched off."""
        mine = _own_fit(dict(f, status=f.get("state")), self.boot, 0.0, code_rev())
        if mine is None or not starts_on():
            return f
        earlier = [e for e in self._lk_seen.get(c, ()) if not (mine["rev"] and e["rev"] and mine["rev"] != e["rev"]) and e.get("judged", "") == f.get("judged", "")]
        if not earlier:
            return f
        key = (mine["free_us"], mine["se_us"])
        got = self._lk_mean.get(c)
        if got is None or got[0] != key:
            s = slope_of_starts(earlier + [mine])
            got = self._lk_mean[c] = (key, s, self.lk[c].level(max(0.0, s["us"])))
        _key, s, fixed = got
        if fixed is None:
            return f
        return dict(f, fixed_us=fixed, per_lookup_us=max(0.0, s["us"]), se_us=s["se_us"], df=s["df"], starts=s["starts"],
                    own={k: f[k] for k in ("fixed_us", "per_lookup_us", "se_us")})

    def lk_tick(self) -> None:
        """The SIDE JOB body: refresh + swap the cache in (one reference store, here on the side thread) + publish when ``on_clock`` asked (entry, the store write, the
        event to the planner). Returns None: nothing to hand to the scheduler thread."""
        t0_ns, t0_pc = time.monotonic_ns(), time.perf_counter()
        n0 = _rounds_seen()
        try:
            self._clk_side()
            self._lk_apply(self.lk_refresh())
            if self._pub_req:
                self._pub_req = False
                try:
                    self.pub_line = self.publish() or ""
                except Exception as exc:  # noqa: BLE001 -- an instrument
                    logger.debug("%s side publish failed: %s", MARK, exc)
        finally:
            self._lk_tick_note(t0_ns, t0_pc, n0)
        return None

    def _lk_tick_note(self, t0_ns: int, t0_pc: float, n0: Optional[int]) -> None:
        """One tick's start / end ns into the ring and its ms into the window; whether it met a decode round: the round-gap instrument counted a
        launch during the tick, or took a decode result during it (read from its existing state, the round path gets no new hook). Never raises."""
        try:
            t1_ns = time.monotonic_ns()
            n1 = _rounds_seen()
            hit = False
            if n0 is not None and n1 is not None:
                from flliper.srt import formhp_roundgap as _rg

                tr = _rg._S.get("t_res")
                hit = n1 > n0 or (tr is not None and float(tr) >= t0_pc and bool(_rg._S.get("res_decode")))
            self._lk_ring.append((t0_ns, t1_ns, hit))
            if len(self._lk_win) < LK_WIN_MAX:   # a count line far away: the window stops growing (as ``tick_ms`` of the worker)
                self._lk_win.append(((t1_ns - t0_ns) / 1e6, hit))
            self.lk_ticks += 1
            if hit:
                self.lk_ticks_in_round += 1
        except Exception:  # noqa: BLE001 -- an instrument
            pass

    def lk_tick_ring(self) -> List[Tuple[int, int, bool]]:
        """The last ``LK_RING`` ticks of the lk job: (start ns, end ns, met a decode round), ``time.monotonic_ns`` (oldest first)."""
        return list(self._lk_ring)

    def lk_effect(self, reset: bool = True) -> str:
        """The job's part of the FORMHP-ROUND-SIDE count line: ``fits_run`` / ``fits_skipped`` (cumulative; the gate's saving), the window's tick ms
        p90 / max and how many of its ticks met a decode round (``in_round=a/b``, ``rounds_src=roundgap`` -- ``off`` when that instrument is
        switched off: no rounds counted), ``inline`` = refreshes that ran in the scheduler thread (the fallback), ``fit_fail`` = swallowed fit
        exceptions. ``reset`` closes the window."""
        win = list(self._lk_win)
        if reset:
            del self._lk_win[:len(win)]
        ms = sorted(m for m, _h in win)
        p90 = ms[min(len(ms) - 1, int(0.9 * len(ms)))] if ms else 0.0
        src = "roundgap" if _rounds_seen() is not None else "off"
        return (f"fits_run={self.lk_fits_run},fits_skipped={self.lk_fits_skipped},fit_fail={self.lk_fit_fail},inline={self.lk_inline},"
                f"tick_ms_p90={p90:.3f},tick_ms_max={(ms[-1] if ms else 0.0):.3f},in_round={sum(1 for _m, h in win if h)}/{len(win)},rounds_src={src}")

    def _lk_apply(self, cache: Optional[Dict[str, Dict[str, Any]]]) -> None:
        if cache is not None:
            self._lk_cache = cache   # one reference store: readers see the old or the new table, never a half one

    def attach_side(self, name: str = "formhp-tier-cost-lk") -> bool:
        """Register :meth:`lk_refresh` as a job of the round side worker (formhp_round_side): kicked by every clock line, its result is taken at the
        round boundary. False (no worker: ``FLLIPER_FORMHP_ROUND_SIDE=0``): the fits stay inline in :meth:`on_clock` as before."""
        try:
            from flliper.srt import formhp_round_side as _rs

            ok = _rs.register(name, lambda _state: self.lk_tick(), lambda _res: None, period_s=None, state_fn=lambda _sched: None,
                              info_fn=self.lk_effect)
        except Exception:  # noqa: BLE001
            ok = False
        self._lk_side = name if ok else None
        return bool(ok)

    def _lk_request(self) -> None:
        if self._lk_side is not None:
            try:
                from flliper.srt import formhp_round_side as _rs

                _rs.kick(self._lk_side)
                return
            except Exception as exc:  # noqa: BLE001
                logger.warning("%s lk job kick failed (%s: %s): the fits fall back INLINE into the clock path (scheduler thread)", MARK,
                               type(exc).__name__, exc)
                try:
                    _rs.unregister(self._lk_side)   # no side tick may run next to the inline refresh on the same windows
                except Exception:  # noqa: BLE001
                    pass
                self._lk_side = None
        self.lk_inline += 1
        self._lk_apply(self.lk_refresh())

    def on_clock(self, peer_rtt_l: Sequence[Sequence[float]], cpu_rtt_l: Sequence[Sequence[float]],
                 host_tier_ns: Sequence[float], seat_legs: Optional[Sequence[Any]] = None) -> Optional[str]:
        """The GRAPHCLOCK line's event (the scheduler thread's poll). With the side job attached (``attach_side``) this is a SNAPSHOT of the interval (a shallow copy:
        the interval's arrays and lists are the copy's, ``_reset`` gives the recorder fresh ones; the fits are shared) and a kick -- the per-layer accumulation, the
        fits, the entry, the store write and the event to the planner all run on the side thread (:meth:`lk_tick`; the merge gate: nothing but a snapshot and a kick
        between two RUNs). Without a side worker (tests, ``FLLIPER_FORMHP_ROUND_SIDE=0``) everything runs here as before and the entry line is returned."""
        if self._lk_side is None:
            self._on_clock_core(peer_rtt_l, cpu_rtt_l, host_tier_ns, seat_legs)
            self._reset()
            return self.publish()
        iv = copy.copy(self)
        self._reset()
        self._clk_pending.append((iv, peer_rtt_l, cpu_rtt_l, host_tier_ns, seat_legs))
        self._pub_req = True
        self._lk_request()
        return None

    def _clk_side(self) -> None:
        """Side thread: the pending snapshots through :meth:`_on_clock_core` (on the snapshot, whose scalars are copied back)."""
        while True:
            try:
                iv, a, b, c, d = self._clk_pending.popleft()
            except IndexError:
                return
            try:
                inv0 = iv.host_invalid
                iv._on_clock_core(a, b, c, d)
                self.lines += 1                                  # the snapshots' scalars are COUNTED back (each was copied before the earlier ones were processed)
                self.last_host_stats = iv.last_host_stats
                self._p1_fed = bool(getattr(self, "_p1_fed", False) or getattr(iv, "_p1_fed", False))   # formhp-nospare-b5-1113: the snapshot fed the FEATURE-EFFECT
                self.host_invalid += iv.host_invalid - inv0
            except Exception as exc:  # noqa: BLE001 -- an instrument
                logger.debug("%s side clock failed: %s", MARK, exc)

    def _on_clock_core(self, peer_rtt_l: Sequence[Sequence[float]], cpu_rtt_l: Sequence[Sequence[float]],
                       host_tier_ns: Sequence[float], seat_legs: Optional[Sequence[Any]] = None) -> None:
        """One GRAPHCLOCK line's sampled replays (ns): per layer the median round trips against this interval's per-layer
        mean touched experts; the host window sum against the mean host experts per layer.
        formhp-p1cascade-1107: ``seat_legs`` (optional, per replay: the seat legs) feed the per-class fits of a multi-class form; without
        them (or with one class) the pooled ``peer`` fit is the old one."""
        self.lines += 1
        self._note_operating_point()
        self.last_host_stats = self.host_experts_stats()   # the interval's host experts, kept past the reset below (FEATURE-EFFECT swap-cascade-p1)
        if self.last_host_stats is not None:   # formhp-nospare-b5-1113: ONE sample per GRAPHCLOCK interval with data, the event (the summary used to read only the LAST interval)
            try:
                from flliper.srt import feature_effect as _fe

                _fe.observe("swap-cascade-p1", float(self.last_host_stats[0]))   # = formhp_swap_cascade.P1_FE (no import: the cascade imports this module)
                self._p1_fed = True
            except Exception:  # noqa: BLE001 -- an instrument
                pass
        k = outlier_x()
        ok = self._n > 0
        if ok.any() and cpu_rtt_l and (peer_rtt_l or self.held):
            tp = np.median(np.asarray(peer_rtt_l, dtype=np.float64), axis=0)[: self.L] / 1e3 if peer_rtt_l else np.full(self.L, np.nan)
            tc = np.median(np.asarray(cpu_rtt_l, dtype=np.float64), axis=0)[: self.L] / 1e3
            n = np.where(ok, self._n, 1.0)
            mc, mp = self._model("cpu"), self._model("peer")  # §35: one model per line (the points of a line never judge each other)
            legs = self._class_legs(seat_legs) if self.multi_class and seat_legs else {}
            ref = self.class_order[0] if self.multi_class else ""
            mcls = {c: self._model(f"peer:{c}") for c in self.class_order[1:] if c in legs}
            for l in np.flatnonzero(ok):
                self._add("cpu", self._pc[l] / n[l], self._dc[l] / n[l], float(tc[l]), mc, k)
                if ref in legs:   # the reference class's own seats' legs (not the pooled latest-of-all arrival)
                    if np.isfinite(legs[ref][l]):
                        self._add("peer", self._pcls[ref][l] / n[l], self._dcls[ref][l] / n[l], float(legs[ref][l]), mp, k)
                else:
                    self._add("peer", self._pp[l] / n[l], self._dp[l] / n[l], float(tp[l]), mp, k)
                for c, m in mcls.items():
                    if np.isfinite(legs[c][l]):
                        self._add(f"peer:{c}", self._pcls[c][l] / n[l], self._dcls[c][l] / n[l], float(legs[c][l]), m, k)
            self._regime_check("cpu")
            self._regime_check("peer")
            for c in mcls:
                self._regime_check(f"peer:{c}")
            if legs and self._lk_side is None:   # no side worker: the in-path form (inline refresh) as before
                self._lk_stash(seat_legs)
                self._lk_request()
            elif legs:
                self._lk_stash(seat_legs)
        if self._host_d and host_tier_ns:
            # §35: a window without a host stamp (0 / not finite) is no host sample; a line needs half of its windows valid
            hv = np.asarray(host_tier_ns, dtype=np.float64)
            good = hv[np.isfinite(hv) & (hv > 0)]
            if good.size * 2 >= hv.size and good.size:
                th = float(np.median(good)) / max(1, self.L) / 1e3
                self._add("host", float(np.mean(self._host_p)), float(np.mean(self._host_d)), th, self._model("host"), k)
                self._regime_check("host")
                if self._host_lk and float(np.mean(self._host_lk)) > 0:   # formhp-classcost-lookup-1107: the host's cost per lookup
                    self.lk_host.add(float(np.mean(self._host_p)), float(np.mean(self._host_lk)), th)
            else:
                self.host_invalid += 1
        return None

    def host_experts_stats(self) -> Optional[Tuple[float, int]]:
        """formhp-moewin-1029: (median, max) of the distinct host-tier experts per layer over this interval's sampled decode rounds
        (what one host Marlin call of a layer touches); None before the first sampled round of the interval."""
        if not self._host_l:
            return None
        s = sorted(self._host_l)
        n = len(s)
        med = float(s[n // 2]) if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0
        return med, int(s[-1])

    def card_experts_rounds(self) -> Dict[str, List[float]]:
        """v100cardload-1109 (F3): card name (``host`` / ``peer<seat+1>``) -> the distinct experts that card touched per layer of every sampled decode round of
        this interval (a round's mean over the layers), in round order; a card without a finished sampled round is left out ({} before the first one).
        Read BEFORE ``on_clock`` closes the interval (``FormhpGraphClock`` reads it with the other per-interval counts)."""
        from flliper.srt.formhp_placement import tier_name

        out: Dict[str, List[float]] = {}
        if self._host_d:
            out["host"] = list(self._host_d)
        for i, t in enumerate(self._seat_tiers):
            if self._seat_d[i]:
                out[tier_name(t)] = list(self._seat_d[i])
        return out

    def peer_experts_per_layer(self) -> Optional[Tuple[List[float], List[float]]]:
        """formhp-peerskew-1104: the mean distinct active experts of peer1 and peer2 per layer over this interval's sampled decode
        rounds (two layer-aligned lists, NaN where the layer had no sampled round) -- what one peer Marlin call of that layer
        touches, shown side by side so a per-layer time skew can be read against the expert split. None before the first sampled round."""
        ok = self._n > 0
        if not ok.any():
            return None
        n = np.where(ok, self._n, 1.0)
        p1 = np.where(ok, np.asarray(self._dp1, dtype=np.float64) / n, np.nan)   # the list -> array conversion lives HERE (FIX 2)
        p2 = np.where(ok, np.asarray(self._dp2, dtype=np.float64) / n, np.nan)
        return p1.tolist(), p2.tolist()

    # -- the entry ----------------------------------------------------------------------------------------------------
    def rows(self) -> Optional[int]:
        if not self.rows_hist:
            return None
        ks = sorted(self.rows_hist)
        half, acc = sum(self.rows_hist.values()) / 2.0, 0
        for k in ks:
            acc += self.rows_hist[k]
            if acc >= half:
                return int(k)
        return int(ks[-1])

    def by_rows_entry(self, rows: Optional[int]) -> Dict[str, Any]:
        """nemochonk-1220 (v16): the store's
        ``by_rows`` -- per decode-rows value (this boot's: the median of its sampled rounds, :meth:`rows`) the NEWEST OWN measurement of every fit
        key at that value: the tier fits of this boot's accepted points (``fresh``, never the carried pool), the per-lookup class fits with this
        boot's status ``fit`` / ``upper``, the host's per-lookup fit -- each with its ``boot`` and ``t``. The records of every OTHER rows value
        are copied as stored: a writer at 4 rows never overwrites what a writer at 8 rows measured (the single ``rows`` field was the last
        writer's, and the plan priced its window with it); a key this boot did not measure keeps the older record at its own value. The plan
        does not read these (its rows are the boot's decode window, ``formhp_rows.plan_rows``): they are the evidence whether a cost moves with
        the rows. Never raises (an instrument of the store)."""
        prev = (self.previous or {}).get("by_rows")
        out: Dict[str, Any] = ({str(k): dict(v) for k, v in prev.items() if isinstance(v, dict)} if isinstance(prev, dict) else {})
        if rows is None:
            return out
        try:
            now = int(time.time())
            rec = dict(out.get(str(int(rows))) or {})
            tiers = dict(rec.get("tiers") or {})
            for t in self.keys:
                if not (self._enough(t) or self.regime[t]):
                    continue
                ab = self.fresh[t].solve()
                if ab is not None:
                    tiers[t] = {"fixed_us": round(ab[0], 3), "per_expert_us": round(ab[1], 4), "n": round(self.fresh[t].n, 2),
                                "status": "regime_change" if self.regime[t] else "fit", "boot": self.boot, "t": now}
            lkc = dict(rec.get("lookup_classes") or {})
            lkm = self.lookup_marginals() if self.multi_class else {}
            for c, f in self._lk_cache.items():
                src = lkm.get(c, (0, 0, "young", 0))[2]
                if src not in ("fit", "upper"):
                    continue
                f = dict(f, **(f.get("own") or {}))     # v100-1225: what THIS start measured, not the mean over the starts
                lkc[c] = {"fixed_us": round(float(f["fixed_us"]), 3), "per_lookup_us": round(float(f["per_lookup_us"]), 4),
                          "se_us": (round(float(f["se_us"]), 4) if np.isfinite(f.get("se_us", float("nan"))) else None), "n": f.get("n"),
                          "lines": f.get("lines"), "status": src, "boot": self.boot, "t": now}
            ab = self.lk_host.solve()
            if ab is not None and self.lk_host.n >= min_lines():
                rec["lookup_host"] = {"fixed_us": round(ab[0], 3), "per_lookup_us": round(ab[1], 4), "n": self.lk_host.n, "status": "fit",
                                      "boot": self.boot, "t": now}
            rec.update(tiers=tiers, lookup_classes=lkc, rows_hist={str(k): int(v) for k, v in sorted(self.rows_hist.items())},
                       boot=self.boot, t=now)
            out[str(int(rows))] = rec
        except Exception as exc:  # noqa: BLE001 -- the store's per-rows records never cost the entry
            logger.warning("%s: by_rows record of %s rows not built: %s: %s", MARK, rows, type(exc).__name__, exc)
        return out

    def note_lend(self, nbytes: int) -> None:
        """F3: one fresh chunk-room lend landed (``nbytes`` held after the grow). Host thread, a list append; the boot keeps the last
        ``LEND_SAMPLES_CAP`` (a long boot's early lends are the first-prompt ones the plan needs, the cap only bounds the store)."""
        if int(nbytes) <= 0:
            return
        self.lend_mib.append(round(int(nbytes) / float(1 << 20), 1))
        if len(self.lend_mib) > LEND_SAMPLES_CAP:
            del self.lend_mib[0]

    def lend_samples(self) -> List[float]:
        """The stored entry's lend samples chained with this boot's, at most ``LEND_SAMPLES_CAP`` (the newest)."""
        prev = (self.previous or {}).get("lend_mib_samples")
        old = [float(x) for x in prev if isinstance(x, (int, float))] if isinstance(prev, list) else []
        return (old + list(self.lend_mib))[-LEND_SAMPLES_CAP:]

    def entry(self) -> Optional[Dict[str, Any]]:
        out: Dict[str, Any] = {}
        fitted = 0
        for t in self.keys:
            ab = self.fits[t].solve()
            prev_t = self._prev_ent(self.previous, t)
            sums = {"sums": self.fits[t].to_list(), "carried": round(self.carried[t], 2), "rejected": int(self.rejected[t])}
            if ab is not None and (self._enough(t) or self.regime[t] or not isinstance(prev_t, dict)) and not self._blurs(t, ab, prev_t):
                # §35: a fit replaces the stored numbers with the evidence (or when nothing is stored: the first measurement); §51b: the
                # evidence is this boot's own accepted points, a regime change replaces by the boot's unfiltered points
                ent_t = {"fixed_us": round(ab[0], 3), "per_expert_us": round(ab[1], 4),
                         "status": "regime_change" if self.regime[t] else "fit", "n": round(self.fits[t].n, 2), **sums}
                fitted += 1
            elif isinstance(prev_t, dict):
                ent_t = dict(prev_t, status="kept", n=round(self.fits[t].n, 2), **sums)
                ent_t.pop("t_sums", None)
                old = Fit2.from_list(prev_t.get("sums")) if prev_t.get("sums") is not None else None
                if old is not None and old.n > self.fits[t].n:
                    # qwen-uebertrag-1223 (q15): the stored NUMBERS stay (this boot has too few lines of its own), so does the evidence they were measured with. Before, they went on with the
                    # aged sums plus this boot's few points: boot 4ced88539f (11 minutes, 23.12.2026) left the Qwen's host 45.4+0.2926 with 5.85 lines instead of 266 -- the next plan found
                    # "no measured slope" and laid the same number of experts on every layer of the 5090 (5 252 in [109..110] instead of 5 395 in [77..138])
                    ent_t.update(n=round(old.n, 2), sums=old.to_list(), carried=prev_t.get("carried", 0.0), t_sums=prev_t.get("t_sums") or (self.previous or {}).get("t", 0))
                fitted += int(self.fits[t].n > self.carried[t])  # new points of this boot are worth a write (their sums)
            elif t == "cpu" and self.raw[t].spp <= 0.0 and self.raw[t].sdd <= 0.0:
                # (e24d) "no point" = no point with a CPU request: every GRAPHCLOCK line adds a CPU point per layer, on a boot without a CPU
                # expert with p = d = 0 (device 20.12.2026, 40 lines: no entry written, the store stayed empty)
                # nemochonk-1219 (e24): a boot without a CPU expert (Mistral Large 5 on three cards: ``cpu=0/0``) gives the CPU tier no point
                # at all -- the entry was refused for it, the host's and the partners' fits were never stored, and no slope of a CARD tier
                # could grow across boots (the Qwen store's host 0.2926 grew over 1195 lines of an 11-day boot). The tier is written as
                # ABSENT: no per-expert term (the plan prices a CPU tier without one by its named seed, ``costs_from_entry``), no points.
                ent_t = {"fixed_us": 0.0, "per_expert_us": 0.0, "status": "absent", "n": 0.0, **sums}
            elif t in TIERS:
                return None  # a tier with neither a fit nor a previous entry: nothing complete to hand on
            else:
                continue     # formhp-p1cascade-1107: a class not measured yet is simply absent (the planner scales the reference)
            if t in TIERS:
                out[t] = ent_t
            else:   # a further card class: under peer_classes (the three tier keys stay byte-compatible for every old reader)
                out.setdefault("peer_classes", {})[t.split(":", 1)[1]] = ent_t
        if self.multi_class:   # formhp-classcost-lookup-1107: the per-lookup class costs (store keys the old readers never look at)
            lkc: Dict[str, Dict[str, Any]] = {}
            prev_all = (self.previous or {}).get("lookup_classes") or {}
            for c in self.class_order:   # review M1: a previous boot's measurement is carried as ``kept`` (``was`` = its status), never lost
                pv = self._prev_lookup(c)
                if pv is not None:
                    lkc[c] = dict(prev_all[c], status="kept", was=pv["was"])
            lkm = self.lookup_marginals()
            for c, f in self._lk_cache.items():
                src = lkm.get(c, (0, 0, "young", 0))[2]
                if src not in ("fit", "upper") and c in lkc:
                    continue   # fit / upper of this boot > kept > young
                lkc[c] = {"fixed_us": round(f["fixed_us"], 3), "per_lookup_us": round(f["per_lookup_us"], 4),
                          "se_us": (round(f["se_us"], 4) if np.isfinite(f.get("se_us", float("nan"))) else None), "df": f.get("df"), "n": f["n"],
                          "cens_share": round(f["cens_share"], 3), "lines": f["lines"], "converged": bool(f.get("converged", True)),
                          "near_lo": round(f.get("near_lo", 0.0), 3), "near_hi": round(f.get("near_hi", 0.0), 3),
                          "status": src if src in ("fit", "upper") else "young",
                          **({"starts": int(f["starts"]), "own": {k: round(float(v), 4) for k, v in f["own"].items()}} if f.get("own") else {}),
                          **({"judged": f["judged"]} if f.get("judged") else {})}
                fitted += 1
            if lkc:
                out["lookup_classes"] = lkc
            seen = self.lookup_seen()
            if seen:
                out["lookup_seen"] = seen
            ab = self.lk_host.solve()
            if ab is not None and self.lk_host.n >= min_lines():
                out["lookup_host"] = {"fixed_us": round(ab[0], 3), "per_lookup_us": round(ab[1], 4), "n": self.lk_host.n, "status": "fit"}
                fitted += 1
            elif self._prev_lookup("host") is not None:
                out["lookup_host"] = dict((self.previous or {})["lookup_host"], status="kept", was="fit")
        if self.multi_class:
            out["peer_class_of_tier"] = {str(t): c for t, c in sorted(self.peer_classes.items())}
            out["peer_ref_class"] = self.class_order[0]
        if self.lend_mib:
            fitted += 1  # F3: this boot's lends are new evidence worth a write (the plan's next lend assumption)
        if not fitted:
            return None
        rows = self.rows()
        ls = self.lend_samples()
        if ls:  # F3: the measured lends of the stored boots + this one (hostslots-flach-1106)
            out["lend_mib_samples"] = ls
            out["lend_mib_p50"] = round(_med(ls), 1)
        # v16: the legacy field (the median of THIS boot's sampled rounds) stays for the older trees' readers; this tree's plan never reads it
        out["rows"] = rows if rows is not None else (self.previous or {}).get("rows", 1)
        br = self.by_rows_entry(rows)
        if br:
            out["by_rows"] = br
        out.update(boot=self.boot, t=int(time.time()), model=self.model, cards_mib=self.cards, cpu_name=cpu_name(), rev=code_rev(),
                   how="runtime: per-layer GRAPHCLOCK round trips vs per-layer touched experts (NNLS t = a P + b D); §35 sums carried "
                       f"x{self.carry_w:.3f} (half-life {half_life_s() / 3600:.0f} h, <= {carry_lines():.0f} lines), fit with >= "
                       f"{min_lines():.0f} lines, points beyond x{outlier_x():g} of the model left out")
        return out

    def _notify_scale(self) -> None:
        """Hand the measured per-tier scale (and the class window costs) to the listeners; never raises."""
        if not _LISTENERS:
            return
        try:
            scale = self.measured_scale()
            if scale:
                costs = self.class_window_costs() or {}
                for fn in _listeners_alive():
                    fn(scale, costs)
        except Exception as exc:  # noqa: BLE001 -- a listener never breaks the instrument
            logger.debug("%s scale listener failed: %s", MARK, exc)

    @staticmethod
    def _a1_text(ent: Mapping[str, Any]) -> str:
        """formhp-cost-store-1107: the A1 gate verdict (``formhp_class_cost.fit_quality``: n, spread, slope t) of every class fit in the entry --
        the verdict the NEXT plan will apply (``class_costs_for``), shown where the fit is printed. '' for a pooled (one-class) entry."""
        try:
            from flliper.srt import formhp_class_cost as _cc

            segs = []
            pairs = sorted((ent.get("peer_classes") or {}).items())
            if pairs and ent.get("peer_ref_class") and isinstance(ent.get("peer"), dict):
                pairs.insert(0, (str(ent["peer_ref_class"]), ent["peer"]))      # the reference class sits under 'peer'
            for c, e in pairs:
                if isinstance(e, dict) and e.get("sums"):
                    q = _cc.fit_quality(e["sums"])
                    segs.append(f"{c}={'PASS' if q['ok'] else 'REJECT: ' + q['why']}(t={q['t']:.1f} n={q['n']:.0f})")
            return (" A1[" + "; ".join(segs) + "]") if segs else ""
        except Exception:  # noqa: BLE001 -- an instrument
            return ""

    def publish(self) -> Optional[str]:
        ent = self.entry()
        if ent is None:
            return None
        if not write_entry(self.key, ent, self.path):
            return None
        self.written += 1
        self._notify_scale()
        line = (f"{MARK} " + " ".join(
            f"{t}={ent[t]['fixed_us']:.4g}+{ent[t]['per_expert_us']:.4g}/expert({ent[t]['status']} n={ent[t]['n']:g} "
            f"fresh={self.fresh[t].n:g} carried={self.carried[t]:g} rejected={self.rejected[t]}/{self.raw[t].n:g})"
            for t in TIERS)
            + "".join(f" peer[{c}]={e['fixed_us']:.4g}+{e['per_expert_us']:.4g}/expert({e['status']} n={e['n']:g})"
                      for c, e in sorted((ent.get("peer_classes") or {}).items()))
            + "".join(f" lk[{c}]={e['fixed_us']:.4g}+{e['per_lookup_us']:.4g}/lookup(" + (f"se={e['se_us']:.3g} " if e.get("se_us") is not None else "")
                      + f"{e['status']}{'/' + e['was'] if e.get('was') else ''} lines={e.get('lines', 0):g} n={e.get('n', 0):g} "
                      + (f"slope over {e['starts']} starts, this one's own {e['own']['fixed_us']:.4g}+{e['own']['per_lookup_us']:.4g} se={e['own']['se_us']:.3g} " if e.get("own") else "") +
                      f"censored={100 * e.get('cens_share', 0):.0f}% leg-c<=tol {100 * e.get('near_lo', 0):.0f}% tol..3tol {100 * e.get('near_hi', 0):.0f}% "
                      f"conv={int(bool(e.get('converged', True)))}{' NOT USED, the error is larger than the price' if e.get('status') != 'upper' and e.get('was') != 'upper' and wide_price(e) else ''})"
                      for c, e in sorted((ent.get("lookup_classes") or {}).items()))
            + (f" lk[host]={ent['lookup_host']['fixed_us']:.4g}+{ent['lookup_host']['per_lookup_us']:.4g}/lookup({ent['lookup_host'].get('status', 'fit')})"
               if ent.get("lookup_host") else "")
            + self._a1_text(ent)
            + f" rows={ent['rows']} lend_p50={ent.get('lend_mib_p50', '-')} MiB n={len(ent.get('lend_mib_samples', ()))} host_invalid={self.host_invalid} held={self.held or '-'} carry_reset={self.carry_reset or '-'} key={self.key} -> {self.path} "
            "(fixed us per request + us per "
            "touched expert; lk[...] = the same legs per LOOKUP of the seat in the layer window, left-censored legs (the 5090 had started to wait) fitted as such "
            "(Tobit by Newton; upper = >= 90 % of the legs censored: only the one-sided 95 % bound b_ub, a ceiling not an estimate; kept = the previous boot; FORMHP-SWAP-GAPS-CLASS prices from them); the next plan of this model on these cards prices its layer slots with it; §35: carried = the store's "
            "age-weighted points in the fit, rejected = points beyond FLLIPER_FORMHP_TIER_COST_OUTLIER_X of the model, a fit replaces "
            "the stored numbers with >= FLLIPER_FORMHP_TIER_COST_MIN_LINES lines of this boot's own accepted points (fresh); §51b: rejected = of all "
            "this boot's points, regime_change = >= FLLIPER_FORMHP_TIER_COST_REGIME_SHARE of them rejected -> the boot's unfiltered points replace "
            "the model, carry_reset = a stored entry of another code revision carried nothing)")
        try:
            self.emit(line)
        except Exception:  # noqa: BLE001 -- an instrument
            pass
        return line


def arm(recorder: TierCostRecorder) -> None:
    _ACTIVE[:] = [recorder]


def disarm() -> None:
    _ACTIVE.clear()


def active() -> Optional[TierCostRecorder]:
    return _ACTIVE[0] if _ACTIVE else None


def note_lend_to_recorder(nbytes: int) -> None:
    """F3 (hostslots-flach-1106): the chunk room's fresh lend landed (formhp_chunk_fit._lend_landed, ``held <= 0``) -> the armed recorder's
    lend sample. An instrument feed: never raises, no recorder = nothing."""
    for rec in list(_ACTIVE):
        try:
            rec.note_lend(int(nbytes))
        except Exception as exc:  # noqa: BLE001 -- an instrument feed, never a gate
            logger.debug("%s lend feed failed: %s", MARK, exc)


def plan_lend_rows(model_dir: str, cards_mib: Sequence[int], host_units: int, layer_bytes: int,
                   env: Optional[Mapping[str, str]] = None) -> Tuple[int, str]:
    """F3 (hostslots-flach-1106): the expert rows the plan assumes the chunk room lends -> ``(rows, note)``. LEARNED: the median of the
    store entry's measured fresh lends (``lend_mib_samples``, this model / cards / CPU key -- a card change never mixes the history), in MiB over
    the bytes of one expert row, at most the host's rows. No history: ``FLLIPER_FORMHP_LEND_ASSUME_PCT`` % of the host rows when set, else
    0 rows and the reason (the plan as before, named). Never raises."""
    env = os.environ if env is None else env
    try:
        key = plan_key(model_dir, cards_mib)
        path = store_path(env)
        ent = lookup(key, path) if key else None
        if ent is None and key:
            alias = lookup_same_checkpoint_name(key, model_dir, path)
            ent = alias[1] if alias is not None else None
        samples = [float(x) for x in (ent or {}).get("lend_mib_samples", ()) if isinstance(x, (int, float)) and x > 0]
        hu, lb = max(0, int(host_units)), max(1, int(layer_bytes))
        if samples and hu > 0:
            med = _med(samples)
            rows = min(hu, int(round(med * (1 << 20) / lb)))
            return rows, (f"kappa={rows / hu:.3f} (learned: p50 {med:.0f} MiB of {hu * lb / 2**30:.2f} GiB host space, n={len(samples)} "
                          f"lends in the store)")
        try:
            pct = float(str(env.get("FLLIPER_FORMHP_LEND_ASSUME_PCT", "") or 0.0))
        except ValueError:
            pct = 0.0
        if pct > 0 and hu > 0:
            rows = min(hu, int(round(hu * pct / 100.0)))
            return rows, f"assumed={pct:g}% of the host rows (FLLIPER_FORMHP_LEND_ASSUME_PCT, no lend history on this key)"
        return 0, "off (no lend history on this key)" if key else "off (no store key: no checkpoint dir)"
    except Exception as exc:  # noqa: BLE001 -- the plan is never lost for its lend assumption
        return 0, f"off ({type(exc).__name__}: {exc})"


def plan_lend_peak_mib(model_dir: str, cards_mib: Sequence[int], env: Optional[Mapping[str, str]] = None) -> Tuple[float, int, str]:
    """formhp-v100-room-1106: the PEAK of the measured fresh chunk-room lends -> ``(peak_mib, n, note)`` -- the same store entry and the same
    samples ``plan_lend_rows`` prices the plan's lend with (``lend_mib_samples`` of this model / cards / CPU key, else the same-checkpoint
    alias), their maximum instead of their median: the V100 reserve places are sized for the lend's top, not its typical value. No
    history: ``FLLIPER_FORMHP_V100_ROOM_LEND_MIB`` when set, else 0 and the reason. Never raises."""
    env = os.environ if env is None else env
    try:
        key = plan_key(model_dir, cards_mib)
        path = store_path(env)
        ent = lookup(key, path) if key else None
        how = "key"
        if ent is None and key:
            alias = lookup_same_checkpoint_name(key, model_dir, path)
            ent = alias[1] if alias is not None else None
            how = "same-checkpoint alias"
        samples = [float(x) for x in (ent or {}).get("lend_mib_samples", ()) if isinstance(x, (int, float)) and x > 0]
        if samples:
            return (max(samples), len(samples), f"peak {max(samples):.0f} MiB of n={len(samples)} measured lends (p50 {_med(samples):.0f} "
                    f"MiB; FORMHP-TIER-COST store lend_mib_samples, {how})")
        try:
            assumed = float(str(env.get("FLLIPER_FORMHP_V100_ROOM_LEND_MIB", "") or 0.0))
        except ValueError:
            assumed = 0.0
        if assumed > 0:
            return assumed, 0, f"assumed {assumed:.0f} MiB (FLLIPER_FORMHP_V100_ROOM_LEND_MIB, no lend history on this key)"
        return 0.0, 0, "no lend history on this key" if key else "no store key (no checkpoint dir)"
    except Exception as exc:  # noqa: BLE001 -- the plan is never lost for its lend assumption
        return 0.0, 0, f"unreadable ({type(exc).__name__}: {exc})"


def publish_clock(peer_rtt_l: Sequence[Sequence[float]], cpu_rtt_l: Sequence[Sequence[float]],
                  host_tier_ns: Sequence[float], seat_legs: Optional[Sequence[Any]] = None, held: str = "") -> None:
    """Called by ``FormhpGraphClock`` (rank 0) with the per-layer stamps of one line's sampled replays. Never raises.
    ``seat_legs`` (formhp-p1cascade-1107, optional): one ``legs`` dict per replay (``r["legs"]`` of the clock records, carrying
    ``seat_n_layers`` / ``seat_n`` for an N-partner form) -- the per-card-class fits' input.
    ``held`` (nemochonk-1223, formhp_window_fork.prices): the tiers this line has no price for, and why. Their list is empty, their fit gets no point
    and keeps its sums; the line says so."""
    for rec in list(_ACTIVE):
        try:
            rec.held = str(held or "")
            rec.on_clock(peer_rtt_l, cpu_rtt_l, host_tier_ns, seat_legs)
        except Exception as exc:  # noqa: BLE001 -- an instrument feed, never a gate
            logger.debug("%s clock feed failed: %s", MARK, exc)


#: below this measured host <-> card link rate (GB/s) a partner counts as its own class (the same line as the prefill-compact rule:
#: ``formhp_prefill_compact.SLOW_LINK_GBS``)
SLOW_LINK_GBS = 6.0


def card_class(card: Any) -> str:
    """formhp-p1cascade-1107 (Plan 5K P1 (3)): the cost class of a partner card -- generic over the card's properties, no card name:
    ``<kernel>/<act dtype>`` plus ``/slowlink`` when its measured link is below :data:`SLOW_LINK_GBS` (the 3080s -> ``marlin/bf16``, a
    Gen3 x16 sm70 card -> ``sm70_nvfp4_fp16/fp16``, the same card at x4 -> ``sm70_nvfp4_fp16/fp16/slowlink``)."""
    link = float(getattr(card, "link_gbs", 0.0) or 0.0)
    return f"{getattr(card, 'kernel', 'marlin')}/{getattr(card, 'act_dtype', 'bf16')}" + ("/slowlink" if 0.0 < link < SLOW_LINK_GBS else "")


def peer_classes_of(cards: Sequence[Any]) -> Dict[int, str]:
    """partner tier code -> :func:`card_class`, seat order (seat s = tier ``peer_tier(s)``). One class or none -> {} (the pooled fit)."""
    from flliper.srt.formhp_placement import peer_tier

    out = {int(peer_tier(s)): card_class(c) for s, c in enumerate(cards)}
    return out if len(set(out.values())) > 1 else {}


def class_costs(entry: Mapping[str, Any]) -> Dict[str, Tuple[float, float]]:
    """formhp-p1cascade-1107: the measured ``(fixed_us, per_expert_us)`` of every partner card class in a store entry -- the reference
    class (``peer_ref_class``) from ``peer``, the others from ``peer_classes``. {} for an entry without classes (the pooled form)."""
    ref = entry.get("peer_ref_class")
    if not ref or not isinstance(entry.get("peer"), dict):
        return {}
    out = {str(ref): (float(entry["peer"]["fixed_us"]), float(entry["peer"]["per_expert_us"]))}
    for c, e in (entry.get("peer_classes") or {}).items():
        try:
            out[str(c)] = (float(e["fixed_us"]), float(e["per_expert_us"]))
        except (KeyError, TypeError, ValueError):
            continue
    return out


def _classes_from_env(boot: Any) -> Dict[int, str]:
    """The boot's partner classes from FLLIPER_FORMHP_PEER_CARDS (the partners = the budgets beyond the host's); {} when unset / one class
    / unreadable -- the recorder then fits the pooled ``peer`` as before."""
    try:
        from flliper.srt import formhp_topology as _topo

        n = len(tuple(boot.inputs.budgets_mib)) - 1
        if n < 2 or not str(os.environ.get(_topo.PEER_CARDS_ENV, "") or "").strip():
            return {}
        return peer_classes_of(_topo.peer_cards_from_env(n))
    except Exception as exc:  # noqa: BLE001 -- the classes are an refinement; the pooled fit stays
        logger.info("%s: no partner classes (%s: %s) -- the pooled peer fit", MARK, type(exc).__name__, exc)
        return {}


def _class_rank_from_env(boot: Any) -> Dict[str, float]:
    """The link-rate keys of the boot's partner classes (``FLLIPER_FORMHP_PEER_CARDS``); {} when unset / unreadable (the name tie-breaker then)."""
    try:
        from flliper.srt import formhp_topology as _topo

        n = len(tuple(boot.inputs.budgets_mib)) - 1
        if n < 2 or not str(os.environ.get(_topo.PEER_CARDS_ENV, "") or "").strip():
            return {}
        cards = _topo.peer_cards_from_env(n)
        return _topo.class_rank_keys(cards, [card_class(c) for c in cards])
    except Exception:  # noqa: BLE001
        return {}


def recorder_for(boot: Any, *, every: int, emit: Any = None) -> Optional[TierCostRecorder]:
    """The host's recorder for this boot (None: switched off, no key = no checkpoint dir)."""
    from flliper.srt.environ import envs

    if not bool(envs.FLLIPER_FORMHP_TIER_COST_RECORD.get()):
        return None
    lp = getattr(boot, "layer_plan", None)
    costs = getattr(lp, "costs", None)
    inputs = boot.inputs
    key = getattr(costs, "key", "") or plan_key(inputs.model_dir, inputs.budgets_mib)
    if not key:
        return None
    path = store_path()
    rows = tuple(getattr(inputs, "instrument_rows", ()) or ())
    previous = lookup(key, path)
    if previous is None:
        alias = lookup_same_checkpoint_name(key, inputs.model_dir, path)
        previous = alias[1] if alias is not None else None
    rec = TierCostRecorder(key, layers=int(boot.num_layers), top_k=int(inputs.top_k),
                           max_decode_rows=int(rows[0]) if rows else 1, every=every, previous=previous,
                           path=path, boot=os.environ.get("HOSTNAME", ""), model=inputs.model_dir,
                           cards_mib=inputs.budgets_mib, emit=emit, peer_classes=_classes_from_env(boot), class_rank=_class_rank_from_env(boot))
    arm(rec)
    announce_store(emit)   # formhp-cost-store-1107: where the learned costs go and whether they survive the container
    if rec.multi_class:
        rec.attach_side()   # formhp-classcost-lookup-1107 (§3c): the per-lookup Tobit fits run as a job of the round side worker
        (emit or logger.info)(f"{MARK}-CLASSES on: partner tiers {dict(sorted(rec.peer_classes.items()))}; 'peer' = the reference class "
                              f"{rec.class_order[0]!r}, every other class {rec.class_order[1:]} is fitted on its own seats' legs "
                              "(FormhpGraphClock seat legs -> publish_clock(seat_legs=..)); store keys peer_classes/*")
    try:
        (emit or logger.info)(plan_line(lp, rec))
    except Exception:  # noqa: BLE001 -- an instrument
        pass
    return rec


def plan_line(lp: Any, rec: Optional[TierCostRecorder]) -> str:
    """§35 effect line, once per boot: the costs this boot's layer slots were priced with (host / peer / cpu fixed + per expert, their
    source), the per-layer host / cpu slot span they produced, and how much stored evidence this boot's recorder carries (age, weight)."""
    costs = getattr(lp, "costs", None)
    counts = getattr(lp, "counts", None) or {}
    span = []
    for t, name in ((0, "host"), (3, "cpu")):
        c = counts.get(t)
        if c is not None and len(c):
            a = np.asarray(c)
            span.append(f"{name} [{int(a.min())}..{int(a.max())}]")
    car = ""
    if rec is not None:
        car = (f" carried host/peer/cpu={rec.carried['host']:g}/{rec.carried['peer']:g}/{rec.carried['cpu']:g} points weight={rec.carry_w:.3f} "
               f"age_h={'-' if rec.carry_age_h is None else format(rec.carry_age_h, '.1f')}")
    return (f"{MARK}-PLAN costs={costs.describe() if costs is not None else '-'} source={getattr(costs, 'source', '-')} layer-slots "
            f"{' '.join(span) or '-'}{car} (§35: the tier costs this boot's per-layer slots were priced with and the host / cpu slot span "
            "they gave; carried = the store's age-weighted points this boot's fits start from)")


# ---------------------------------------------------------------------------------------------------------------------------
# the start value from a boot log written before the recorder existed
# ---------------------------------------------------------------------------------------------------------------------------
_NUM = r"([-\d.]+)"


def _med(xs: Sequence[float]) -> float:
    return float(np.median(np.asarray(xs, dtype=np.float64))) if len(xs) else float("nan")


def _fields(line: str) -> Dict[str, float]:
    """``key=med/max`` -> med, ``key=value`` -> value (numbers only)."""
    out: Dict[str, float] = {}
    for k, v in re.findall(r"(\w+)=" + _NUM, line):
        try:
            out.setdefault(k, float(v))
        except ValueError:
            continue
    return out


def fit_from_log(log_path: str, heat: np.ndarray, *, top_k: int) -> Dict[str, Any]:
    """The tier costs of a boot from its log lines (see the module docstring, START VALUE). ``heat`` = the prior the boot's
    layer slots were dealt on ([L][E] counts) -- the expected touched experts of host and peer at the boot's rows."""
    from flliper.srt.formhp_layer_slots import WindowCurves

    counts: Dict[str, np.ndarray] = {}
    clocks: List[Dict[str, float]] = []
    peer_lines: List[Dict[str, float]] = []
    cold: List[List[int]] = []
    per_interval: List[Tuple[Dict[str, float], List[List[int]], List[Dict[str, float]]]] = []
    pending_peer: List[Dict[str, float]] = []
    with open(log_path, errors="replace") as fh:
        for line in fh:
            m = re.search(r"FORMHP-PLAN layer-slots (host|peer1|peer2|cpu): ([\d,]+)", line)
            if m:
                counts[m.group(1)] = np.array([int(x) for x in m.group(2).split(",")], np.int64)
                continue
            if "FORMHP-ROUND round=" in line:
                m = re.search(r"cold_counts=([\d,]+)", line)
                if m:
                    cold.append([int(x) for x in m.group(1).split(",")])
                continue
            if "FORMHP-PEERGRAPH rank=" in line:
                f = _fields(line)
                if "compute_layer_us" in f:
                    peer_lines.append(f)
                    pending_peer.append(f)
                continue
            if "FORMHP-GRAPHCLOCK rank=0" in line:
                f = _fields(line)
                clocks.append(f)
                per_interval.append((f, cold, pending_peer))
                cold, pending_peer = [], []
    # formhp-v100-1106: the partner rows by NAME for any number of partners (peer1, peer2, peer3, ...); v2: peer1 + peer2
    _peers = sorted((k for k in counts if k.startswith("peer") and k[4:].isdigit()), key=lambda k: int(k[4:]))
    for t in ("host", "peer1", *_peers[1:]) if _peers else ("host", "peer1", "peer2"):
        if t not in counts:
            raise ValueError(f"{log_path}: no 'FORMHP-PLAN layer-slots {t}:' line (the boot's per-layer counts)")
    if not per_interval:
        raise ValueError(f"{log_path}: no FORMHP-GRAPHCLOCK rank=0 line")
    L = int(counts["host"].size)
    rows = int(round(_med([p["rows"] for p in peer_lines]))) if peer_lines else 1
    curves = -np.sort(-np.asarray(heat, dtype=np.float64), axis=1)
    if curves.shape[0] != L:
        raise ValueError(f"prior has {curves.shape[0]} layers, the log's layer slots {L}")
    wc = WindowCurves(curves, top_k=top_k, rows=rows)
    h = counts["host"]
    g = h + sum(counts[p] for p in _peers)
    i = np.arange(L)
    d_host = float(wc.touch[i, h].mean())
    d_peer = float(((wc.touch[i, g] - wc.touch[i, h]) / float(len(_peers))).mean())
    host_b, peer_a, peer_b, cpu_a, cpu_b, d_cold = [], [], [], [], [], []
    prefill_cap = top_k * rows * L  # a round whose cold experts exceed every routed lookup of a decode window is a prefill
    last_peer: Optional[Dict[str, float]] = None
    for f, rounds, peers in per_interval:
        dec = [r for r in rounds if sum(r) <= prefill_cap]
        if peers:
            last_peer = {"compute_layer_us": _med([p["compute_layer_us"] for p in peers])}
        if "host_tier_ms" in f and d_host > 0:
            host_b.append(f["host_tier_ms"] * 1e3 / L / d_host)
        if last_peer is not None and "peer_rtt_layer_us" in f and d_peer > 0:
            peer_a.append(max(0.0, f["peer_rtt_layer_us"] - last_peer["compute_layer_us"]))
            peer_b.append(last_peer["compute_layer_us"] / d_peer)
        if dec and "door_tier_us" in f and "cpu_rtt_ms" in f:
            dc = float(np.mean(np.asarray(dec, dtype=np.float64)))
            if dc > 0:
                d_cold.append(dc)
                cpu_b.append(f["door_tier_us"] / dc)
                cpu_a.append(max(0.0, f["cpu_rtt_ms"] * 1e3 / L - f["door_tier_us"]))
    if not (host_b and peer_b and cpu_b):
        raise ValueError(f"{log_path}: host {len(host_b)} / peer {len(peer_b)} / cpu {len(cpu_b)} intervals -- one tier unmeasured")
    n = len(clocks)
    return {
        "host": {"fixed_us": 0.0, "per_expert_us": round(_med(host_b), 4), "status": "log:host_tier/expected host experts",
                 "n": len(host_b)},
        "peer": {"fixed_us": round(_med(peer_a), 3), "per_expert_us": round(_med(peer_b), 4),
                 "status": "log:peer_rtt-compute_layer | compute_layer/expected peer experts", "n": len(peer_b)},
        "cpu": {"fixed_us": round(_med(cpu_a), 3), "per_expert_us": round(_med(cpu_b), 4),
                "status": "log:cpu_rtt-door_tier | door_tier/measured cold experts", "n": len(cpu_b)},
        "rows": rows,
        "boot": os.path.basename(log_path),
        "t": int(time.time()),
        "how": (f"log fit over {n} GRAPHCLOCK lines: rows = median PEERGRAPH rows; expected touched experts per layer at those "
                f"rows host {d_host:.1f} peer {d_peer:.1f} (prior + the log's layer slots); measured cold experts per "
                f"layer-round {_med(d_cold):.2f} (FORMHP-ROUND, decode rounds)"),
    }


def _main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=f"{MARK}: the tier costs of a Form B boot log -> this rig's store")
    ap.add_argument("--from-log", required=True)
    ap.add_argument("--prior", required=True, help="the heat prior the boot's layer slots were dealt on")
    ap.add_argument("--model-dir", required=True, help="checkpoint dir (the store key's model fingerprint)")
    ap.add_argument("--cards", required=True, help="NVML totals MiB host,peer1,peer2 (the plan's budgets)")
    ap.add_argument("--top-k", type=int, default=0, help="routed experts per token (default: the checkpoint's config)")
    ap.add_argument("--store", default="", help="store file (default: FLLIPER_FORMHP_TIER_COST_FILE / evidence dir)")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    from flliper.srt.formhp_placement import heat_from_ranking_json

    top_k = a.top_k
    if top_k <= 0:
        with open(os.path.join(a.model_dir, "config.json")) as fh:
            cfg = json.load(fh)
        cfg = cfg.get("text_config", cfg)
        top_k = int(cfg.get("num_experts_per_tok") or cfg.get("moe_top_k") or 0)
        if top_k <= 0:
            raise SystemExit("top-k not in the checkpoint config: pass --top-k")
    cards = [int(x) for x in a.cards.split(",")]
    key = plan_key(a.model_dir, cards)
    if not key:
        raise SystemExit(f"no config.json / safetensors index in {a.model_dir}")
    ent = fit_from_log(a.from_log, heat_from_ranking_json(a.prior), top_k=top_k)
    ent.update(model=a.model_dir, cards_mib=cards, cpu_name=cpu_name())
    path = a.store or store_path()
    print(json.dumps({key: ent}, indent=1, sort_keys=True))
    if a.write:
        print(("written to " if write_entry(key, ent, path) else "NOT written to ") + path)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
