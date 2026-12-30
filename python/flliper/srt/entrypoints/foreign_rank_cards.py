# SPDX-License-Identifier: Apache-2.0
"""formhp-einecode-rangstart-c (12.11.2026, Linie A stage c): the card of a foreign rank, resolved through the driver the card lives under.

The server resolves the cards of its ranks through NVML 595 (``server_args._resolve ...``, ``registry/rank_cards``): NVML 595 does not know the V100 (they hold the
second kernel driver 580 ``nvidia_v``, visible only inside the private mount namespace of ``formhp_v100_container/nvv_c.sh``). This module asks the SAME
namespace the foreign rank will run in -- ``<wrapper> nvidia-smi --query-gpu=...`` (v100_init.sh's gate asks the same way) -- and binds each foreign rank spec to its card BY PCI ADDRESS:
the ordinal INSIDE the namespace (``gpu_id`` of the child), the UUID, the total memory. Identity is the BDF, never an enumeration order (project rule: device
identity via NVML, not torch's order).

What it does NOT do: publish into ``registry/rank_cards`` (that vector is the world's; folding cards of external ranks into it would change the cold-tier link weights of
the 595 ranks) and it sets no memory budget (the VRAM main distributor owns budgets; this module only tells it what the card is).

Pure parts (``parse_smi``, ``normalize_bdf``, ``bind``) are stdlib and tested without a card; ``query_cards`` runs the wrapper through an injectable runner.
A defect is a named :class:`ForeignCardError` (the launch refuses by name; a wrong card must never be started silently).
"""

from __future__ import annotations

import dataclasses
import logging
import os
import re
import subprocess
from typing import Callable, Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)

MARK = "FORMHP-FOREIGN-RANK-CARD"
ENV_DIRECT = "FLLIPER_FORMHP_V100_DIRECT"      # formhp_card_direct.on
ENV_CHECK = "FLLIPER_FOREIGN_RANK_CARD_CHECK"      # default ON; 0 = start without resolving (named in the log, never silent)
QUERY = "index,uuid,pci.bus_id,memory.total,memory.used,name"


class ForeignCardError(RuntimeError):
    """The card of a foreign rank cannot be resolved -- by name."""


@dataclasses.dataclass(frozen=True)
class CardInfo:
    index: int          # the ordinal INSIDE the namespace (what the child's CUDA_VISIBLE_DEVICES / cuda:N means there)
    uuid: str
    bdf: str            # normalised 0000:14:00.0
    total_mib: int
    used_mib: int
    name: str


_BDF = re.compile(r"^(?:([0-9a-fA-F]{4,8}):)?([0-9a-fA-F]{2}):([0-9a-fA-F]{2})\.([0-7])$")


def normalize_bdf(text: str) -> str:
    """``00000000:14:00.0`` (nvidia-smi) and ``0000:14:00.0`` (sysfs) -> ``0000:14:00.0``; a missing domain is 0000."""
    m = _BDF.match(str(text).strip())
    if not m:
        raise ForeignCardError(f"not a PCI address: {text!r}")
    dom = (m.group(1) or "0")[-4:].rjust(4, "0")
    return f"{dom.lower()}:{m.group(2).lower()}:{m.group(3).lower()}.{m.group(4)}"


def parse_smi(text: str) -> List[CardInfo]:
    """The CSV of ``nvidia-smi --query-gpu=<QUERY> --format=csv,noheader,nounits``."""
    out: List[CardInfo] = []
    for ln in text.splitlines():
        if not ln.strip():
            continue
        parts = [p.strip() for p in ln.split(",", 5)]   # the name is the last field and may hold commas itself
        if len(parts) < 6:
            raise ForeignCardError(f"unreadable nvidia-smi line (need {QUERY}): {ln!r}")
        try:
            out.append(CardInfo(index=int(parts[0]), uuid=parts[1], bdf=normalize_bdf(parts[2]), total_mib=int(float(parts[3])),
                                used_mib=int(float(parts[4])), name=parts[5]))
        except ValueError as exc:
            raise ForeignCardError(f"unreadable nvidia-smi line {ln!r}: {exc}") from exc
    return out


Runner = Callable[[Sequence[str]], str]


def _run(argv: Sequence[str]) -> str:
    p = subprocess.run(list(argv), capture_output=True, text=True, timeout=60)
    if p.returncode != 0:
        raise ForeignCardError(f"{' '.join(argv[:3])} failed rc={p.returncode}: {(p.stdout + p.stderr).strip()[:240]}")
    return p.stdout


def query_cards(wrapper: str, runner: Optional[Runner] = None) -> List[CardInfo]:
    """The cards the namespace of ``wrapper`` sees (``""`` = the caller's own world). One short ``nvidia-smi`` call; it touches no CUDA context."""
    argv = ([wrapper] if wrapper else []) + ["nvidia-smi", f"--query-gpu={QUERY}", "--format=csv,noheader,nounits"]
    return parse_smi((runner or _run)(argv))


def bind(spec, cards: Sequence[CardInfo]):
    """The spec bound to its card: ``gpu_id`` = the namespace ordinal, env ``FLLIPER_FOREIGN_RANK_CARD_UUID/_TOTAL_MIB/_BDF`` for the child. Named refusals."""
    if not spec.bdf:
        raise ForeignCardError(f"foreign rank {spec.tp_rank} names no bdf: its card cannot be resolved (identity is the PCI address)")
    want = normalize_bdf(spec.bdf)
    hit = [c for c in cards if c.bdf == want]
    if not hit:
        raise ForeignCardError(
            f"foreign rank {spec.tp_rank}: no card with bdf {want} in the namespace of {spec.wrapper or 'this process'} "
            f"(it sees {[c.bdf for c in cards] or 'no card'})"
        )
    c = hit[0]
    # CUDA_VISIBLE_DEVICES = the card's UUID (boot E4b 13.11.: a rank that sees the other V100 too puts a context on device 0, the other rank's card): the project rule is ONE card per
    # process, cuda:0 unambiguous; identity by UUID, never by an enumeration order (the namespace ordinal ``gpu_id`` only names the card in logs)
    extra = (("CUDA_VISIBLE_DEVICES", c.uuid), ("FLLIPER_FOREIGN_RANK_CARD_UUID", c.uuid), ("FLLIPER_FOREIGN_RANK_CARD_BDF", c.bdf),
             ("FLLIPER_FOREIGN_RANK_CARD_TOTAL_MIB", str(c.total_mib)))
    keep = tuple(kv for kv in spec.env if kv[0] not in dict(extra))
    return dataclasses.replace(spec, gpu_id=c.index, bdf=c.bdf, env=tuple(sorted(keep + extra)))


def beside(spec, others: Sequence[CardInfo], environ: Optional[Dict[str, str]] = None):
    """v100-direkt-1228: the V100s read each other over the NVIDIA driver, peer to peer (``formhp_card_direct.over_nvidia``); the driver opens another card's memory only in a process that
    sees that card. So a rank sees the other foreign ranks' cards too, BEHIND its own one: cuda:0 stays the card of the rank, and what no thread names lands there (the 308 MiB of boot
    E4b came from a rank whose own card was not the first)."""
    e = os.environ if environ is None else environ
    if not others or str(e.get(ENV_DIRECT, "1")).strip().lower() in ("0", "false", "off", "no"):
        return spec
    env = dict(spec.env)
    env["CUDA_VISIBLE_DEVICES"] = ",".join([env["CUDA_VISIBLE_DEVICES"], *(c.uuid for c in others)])
    return dataclasses.replace(spec, env=tuple(sorted(env.items())))


def check_enabled(environ: Optional[Dict[str, str]] = None) -> bool:
    e = os.environ if environ is None else environ
    return str(e.get(ENV_CHECK, "1")).strip().lower() not in ("0", "false", "off", "no")


def resolve_specs(specs: Sequence, runner: Optional[Runner] = None, environ: Optional[Dict[str, str]] = None) -> List:
    """Bind a set of specs to their cards with ONE query per distinct wrapper. Two ranks on one card are refused (a V100 rank owns its card)."""
    if not check_enabled(environ):
        logger.warning("%s %s=0: foreign ranks start WITHOUT resolving their cards (gpu_id as written in the spec)", MARK, ENV_CHECK)
        return list(specs)
    cache: Dict[str, List[CardInfo]] = {}
    out, seen = [], {}
    for s in specs:
        if s.wrapper not in cache:
            cache[s.wrapper] = query_cards(s.wrapper, runner)
        b = bind(s, cache[s.wrapper])
        if b.bdf in seen:
            raise ForeignCardError(f"foreign ranks {seen[b.bdf]} and {s.tp_rank} name the same card {b.bdf}")
        seen[b.bdf] = s.tp_rank
        b = beside(b, [c for c in cache[s.wrapper] if c.bdf != b.bdf and c.bdf in {normalize_bdf(x.bdf) for x in specs if x.bdf and x.wrapper == s.wrapper}], environ)
        logger.info("%s rank %d -> bdf %s namespace ordinal %d uuid %s %d MiB (%d MiB used by others)", MARK, s.tp_rank, b.bdf, b.gpu_id,
                    next(c.uuid for c in cache[s.wrapper] if c.bdf == b.bdf), next(c.total_mib for c in cache[s.wrapper] if c.bdf == b.bdf),
                    next(c.used_mib for c in cache[s.wrapper] if c.bdf == b.bdf))
        out.append(b)
    return out


def bound_specs_from_env(environ: Optional[Dict[str, str]] = None, runner: Optional[Runner] = None) -> Dict[int, object]:
    """``FLLIPER_FOREIGN_RANKS`` resolved against the cards, ``{tp_rank: bound spec}``; ``{}`` (and no query, no subprocess) when the variable is unset or the launch is off
    (the refusal for a launch that is off is the job of ``foreign_rank.spec_for_rank`` / ``external_specs``, which the launch loop calls per rank)."""
    from flliper.srt.entrypoints import foreign_rank as fr

    e = os.environ if environ is None else environ
    specs = fr.parse_specs(e.get(fr.ENV_SPECS))
    if not specs or not fr.launch_enabled(e):
        return {}
    return {b.tp_rank: b for b in resolve_specs(list(specs.values()), runner, e)}


# ---------------------------------------------------------------------------------------------------------------- the foreign cards inside the rank world
FOREIGN_ORDINAL_BASE = 1000     # --rank-gpu-id entry of a rank behind the second driver: 1000 + tp_rank (a CUDA ordinal the host's own driver never has)
_TABLE_CACHE: Dict[str, Dict[int, CardInfo]] = {}


def virtual_ordinal(tp_rank: int) -> int:
    return FOREIGN_ORDINAL_BASE + int(tp_rank)


def is_virtual_ordinal(ordinal: int) -> bool:
    return int(ordinal) >= FOREIGN_ORDINAL_BASE


def foreign_card_table(environ: Optional[Dict[str, str]] = None, runner: Optional[Runner] = None) -> Dict[int, CardInfo]:
    """``{virtual ordinal: CardInfo}`` of the ranks named in ``FLLIPER_FOREIGN_RANKS``: the card of every rank behind the second driver, found by BDF in the namespace of its wrapper
    (one ``nvidia-smi`` per wrapper). ``{}`` and NO subprocess when the variable is unset. The launcher's ``--rank-gpu-id`` validation, the NVML/CUDA identity map and the rank-card vector read it
    (a rank placed on ordinal 1003 is the card of foreign rank 3), so the V100 are resolved like any card of the world. Cached per environment text (the launcher asks several times)."""
    from flliper.srt.entrypoints import foreign_rank as fr

    e = os.environ if environ is None else environ
    key = str(e.get(fr.ENV_SPECS, "") or "")
    if not key.strip():
        return {}
    if runner is None and key in _TABLE_CACHE:
        return _TABLE_CACHE[key]
    specs = fr.parse_specs(key)
    cache: Dict[str, List[CardInfo]] = {}
    out: Dict[int, CardInfo] = {}
    for r, spec in sorted(specs.items()):
        if spec.wrapper not in cache:
            cache[spec.wrapper] = query_cards(spec.wrapper, runner)
        bound = next((c for c in cache[spec.wrapper] if spec.bdf and c.bdf == normalize_bdf(spec.bdf)), None)
        if bound is None:
            raise ForeignCardError(f"foreign rank {r}: no card with bdf {spec.bdf or '<none>'} in the namespace of {spec.wrapper or 'this process'} "
                                   f"(it sees {[c.bdf for c in cache[spec.wrapper]] or 'no card'})")
        out[virtual_ordinal(r)] = bound
    if runner is None:
        _TABLE_CACHE[key] = out
    return out
