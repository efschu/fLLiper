# SPDX-License-Identifier: Apache-2.0
"""FORMHP-ROWS-CHECK: at the end of a start the experts' rows are held against the checkpoint's file, byte for byte: every rank its card's, the host's also those in RAM.

Of a format whose rows ARE the file's bytes (EXL3, GGUF: ``ops.cpu_row_reader``). A row with wrong bytes, or with another expert's, gives answers that are only a little wrong, and no kernel notices. The audit of
the running server (``formhp_live_audit``) gets round to every expert within hours and needs the exchange; this needs neither. What is wrong is named and ends the start.

``FLLIPER_FORMHP_ROWS_CHECK``: experts a layer and home, drawn anew at every start (default 1: 280 MB a card, less than a second); ``all`` = every one, for the first start with a new checkpoint (the whole file
once more); 0 = none."""

from __future__ import annotations

import logging
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Tuple

import numpy as np
import torch

logger = logging.getLogger(__name__)
MARK = "FORMHP-ROWS-CHECK"
ENV = "FLLIPER_FORMHP_ROWS_CHECK"
#: readers of the file: more bring nothing (formhp_formstore.READERS_DEFAULT)
READERS = 4


def wanted() -> Optional[int]:
    """Experts a layer and home; None = every one."""
    v = str(os.environ.get(ENV, "") or "1").strip().lower()
    if v == "all":
        return None
    try:
        return max(0, int(v))
    except ValueError:
        return 0 if v in ("off", "false", "no") else 1


class File:
    """The checkpoint's bytes of an expert, laid out as his row in RAM. One buffer a thread: what is read holds until this thread reads the next one."""

    def __init__(self, model_dir: str, pin: bool = False):
        from flliper.srt import formhp_expert_format as ef

        self.ops, self.pin, self.own = ef.current().ops, bool(pin), threading.local()
        of = getattr(self.ops, "cpu_row_reader", None)
        self.read = of(str(model_dir)) if of is not None else None

    def parts(self, layer: int, expert: int) -> Dict[str, torch.Tensor]:
        """{"gu" / "down": his bytes}"""
        sizes, had = {p: int(torch.Size(s).numel()) for p, s in zip(("gu", "down"), self.ops.cpu_row_geometry(int(layer)))}, self.own.__dict__
        for p, n in sizes.items():
            if p not in had or had[p].numel() < n:
                had[p] = torch.empty(n, dtype=torch.uint8, pin_memory=self.pin)
        out = {p: had[p][:n] for p, n in sizes.items()}
        self.read(int(layer), int(expert), memoryview(out["gu"].numpy()), memoryview(out["down"].numpy()))
        return out

    def fields(self, layer: int, expert: int) -> Dict[str, torch.Tensor]:
        """{field of a card's row: his bytes}"""
        parts = self.parts(layer, expert)
        return {f: parts[p][at:at + nb] for f, (p, at, nb) in self.ops.cpu_row_fields(int(layer)).items()}

    def close(self) -> None:
        self.read.close()


def differing(row: Mapping[str, torch.Tensor], want: Mapping[str, torch.Tensor]) -> str:
    """"" = the same bytes, else which field differs, how much of it and from where on."""
    out = []
    for f, w in want.items():
        got = row[f].contiguous().reshape(-1).view(torch.uint8)
        if got.numel() != w.numel():
            out.append(f"{f}: {got.numel()} bytes, the file has {w.numel()}")
        elif not torch.equal(got, w.to(got.device, non_blocking=True)):
            at = np.flatnonzero(got.cpu().numpy() != w.numpy())
            out.append(f"{f}: {at.size} of {w.numel()} bytes, the first is byte {int(at[0])}")
    return ", ".join(out)


#: where, layer, expert, row, what gives his fields there
Home = Tuple[str, int, int, int, Callable[[int, int], Mapping[str, torch.Tensor]]]


def homes(tables: Any, tier: int, rows: Any, where: str, n: Optional[int], rng: random.Random, at_of: str = "slot_of") -> Iterator[Home]:
    """``n`` experts a layer of those who live on ``tier`` (None = all of them)."""
    tier_of, at = np.asarray(tables.tier_of), np.asarray(getattr(tables, at_of))
    for l in range(int(tier_of.shape[0])):
        es = [int(e) for e in np.flatnonzero((tier_of[l] == tier) & (at[l] >= 0))]
        for e in es if n is None else rng.sample(es, min(n, len(es))):
            yield where, l, e, int(at[l, e]), rows


def look(them: Any, file: File, device: Any = None) -> Tuple[int, List[str]]:
    """-> (how many were looked at, what is wrong)"""
    def one(home: Home) -> str:
        where, l, e, r, rows = home
        if device is not None:
            torch.cuda.set_device(device)
        bad = differing(rows(l, r), file.fields(l, e))
        return bad and f"{where} layer {l} expert {e} row {r}: {bad}"

    with ThreadPoolExecutor(READERS, thread_name_prefix="formhp-rows-check") as pool:
        said = list(pool.map(one, them))
    return len(said), [s for s in said if s]


def ram_fields(layer: int, row: Any) -> Dict[str, torch.Tensor]:
    """A row in RAM, field by field as a card has it (views)."""
    from flliper.srt import formhp_expert_format as ef

    parts = {p: getattr(row, p).reshape(-1).view(torch.uint8) for p in ("gu", "down")}
    return {f: parts[p][at:at + nb] for f, (p, at, nb) in ef.current().ops.cpu_row_fields(int(layer)).items()}


def wrong_types(blocks: Mapping[int, Any], types_of: Callable[[int], Tuple[int, ...]]) -> List[str]:
    """GGUF: the ggml types a kernel takes a layer's bytes for, against the file's. (They are the layer's, made with its block; a copy from card to card does not bring them.)"""
    out = []
    for l, b in blocks.items():
        want = torch.tensor([int(t) for t in types_of(l)], dtype=b.tt.dtype, device=b.tt.device)
        if not bool((b.tt == want).all()):
            r = int((b.tt != want).any(1).nonzero()[0])
            out.append(f"layer {l} row {r} says ggml types {b.tt[r].tolist()}, the file's are {want.tolist()}")
    return out


def card_of(tier: int, device: Any = None) -> str:
    """The card a message is about: its place in this server and, on a card, its name and where it sits in the box (two of a kind have the same name)."""
    from flliper.srt.formhp_placement import tier_name

    if device is None:
        return tier_name(tier)
    p = torch.cuda.get_device_properties(device)
    return f"{tier_name(tier)} ({p.name}, PCI {int(getattr(p, 'pci_domain_id', 0)):04x}:{int(getattr(p, 'pci_bus_id', 0)):02x}:{int(getattr(p, 'pci_device_id', 0)):02x}.0)"


def at_start(tables: Any, tier: int, model_dir: str, *, blocks: Optional[Callable[[], Mapping[int, Any]]] = None, lib: Any = None, cpu: Optional[Mapping[int, Any]] = None, device: Any = None, seed: Optional[int] = None) -> str:
    """This rank's part. ``blocks()`` = its card's arena of every layer, or ``lib`` = a V100's library; ``cpu`` = the rows in RAM (the host's rank). -> what was looked at, "" = nothing. Raises for a wrong row."""
    from flliper.srt import formhp_expert_format as ef
    from flliper.srt.formhp_placement import TIER_CPU, tier_name

    n, fmt = wanted(), ef.current()
    if n == 0 or not model_dir or not os.path.isdir(str(model_dir)) or getattr(fmt.ops, "cpu_row_reader", None) is None:
        return ""
    t0, rng, file = time.monotonic(), random.Random(seed), File(model_dir, pin=device is not None)
    if file.read is None:
        return ""
    said, bad, blocks = [], [], None if blocks is None else blocks()
    try:
        if blocks is not None and fmt.name == "gguf":
            from flliper.srt.expfmt.formats.gguf import _types_of

            bad += [f"{tier_name(tier)} {w}" for w in wrong_types(blocks, _types_of)]
        card = (lambda l, r: {f: getattr(blocks[l], f)[r] for f in fmt.ops.cpu_row_fields(l)}) if blocks is not None else lib.read_slot if lib is not None else None
        for where, rows, at_of, t in ((tier_name(tier), card, "slot_of", tier), ("ram", None if cpu is None else lambda l, r: ram_fields(l, cpu[l][r]), "cpu_row", TIER_CPU)):
            if rows is not None:
                k, wrong = look(homes(tables, t, rows, where, n, rng, at_of), file, device if t != TIER_CPU else None)
                said.append(f"{k} on {where}")
                bad += wrong
    finally:
        file.close()
        if device is not None:
            torch.cuda.empty_cache()                        # (the readers' copies: nobody has booked them, and what is free is measured next)
    if bad:
        here, card = tier_name(tier) + " ", card_of(tier, device) + " "                 # (which of the box's cards it is, not only its number here)
        bad = [card + w[len(here):] if w.startswith(here) else w for w in bad]
        raise RuntimeError(f"{MARK}: {len(bad)} row(s) are not the checkpoint's: " + "; ".join(bad[:5]) + (" ..." if len(bad) > 5 else ""))
    from flliper.srt.layers.moe.gguf_layout import experts_source

    line = f"{', '.join(said)}: the same bytes as in {experts_source(str(model_dir))} ({time.monotonic() - t0:.1f} s; {ENV}={'all' if n is None else n} a layer)"
    logger.info("%s %s", MARK, line)
    return line
