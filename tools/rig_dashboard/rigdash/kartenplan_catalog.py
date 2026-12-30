"""Card planner (item 510): catalog of the graphics cards and the selectable models/profiles.

Pure data plus small check functions, standard library only.  Every number carries
its source:

  * ``NVML-Record``  = measured on the rig (vram_plan.json ``cards`` of the real boots,
                       PCIe widths confirmed, BAR1 from NF_PROFILE.md 5.2)
  * ``Datasheet``   = manufacturer spec (nominal value; NVML reports a few MiB less on
                       foreign cards, that is NOT measured)
  * ``abgeleitet``   = computed from the above specs, computation path in the field ``src``

Never a guessed value without this label.

Preset (``preset``, profile planner plan 06.10. R5): only RTX 5090, RTX 3080 20 GB and RTX 3090.  The remaining cards
stay in the catalog (datasheet, without measured rates) and are shown collapsed in the UI.  Every entry carries its
``origin`` (like ``planner/card_library.py`` ``CardSpec.source``: an entry that cannot prove it was measured
is not measured):

  * ``measured_on_rig``   = the memory size comes from an NVML record of the rig
  * ``Datasheet``        = manufacturer spec, not measured on the rig
  * ``borrowed-unverified`` = a value is borrowed from another variant and not evidenced

``origin_fields`` names the origin per field (vram, mem_bw, pcie); a borrowed field does not make the entry a rig entry.  Turing (sm75) is prepared as a disabled
entry (only after sm75 port into the catalog).
"""

from __future__ import annotations
import os

from typing import Dict, List, Optional

MIB_PER_GB = 1024

ORIGIN_MEASURED = "measured_on_rig"
ORIGIN_DATASHEET = "Datasheet"
ORIGIN_BORROWED = "borrowed-unverified"
ORIGIN_LABELS = {
    ORIGIN_MEASURED: "measured on the rig",
    ORIGIN_DATASHEET: "datasheet (manufacturer value, not measured)",
    ORIGIN_BORROWED: "borrowed from another variant, unverified",
}

#: Reference rig, in NVML order (vram_plan.json cards, boot 27bbf-boot-20261003T090641Z-30ca)
RIG_NVML = {
    "RTX 3080 20GB": {"total_mib": 20480, "driver_reserved_mib": 425},
    "RTX 5090 32GB": {"total_mib": 32607, "driver_reserved_mib": 518},
}

# arch -> (cc, name, bf16, fp8_nativ, nvfp4_nativ)
ARCHS: Dict[str, dict] = {
    "sm120": {"cc": (12, 0), "bf16": True, "fp8_native": True, "nvfp4_native": True},
    "sm89": {"cc": (8, 9), "bf16": True, "fp8_native": True, "nvfp4_native": False},
    "sm86": {"cc": (8, 6), "bf16": True, "fp8_native": False, "nvfp4_native": False},
    "sm75": {"cc": (7, 5), "bf16": False, "fp8_native": False, "nvfp4_native": False},
    # V100 plan (plan-v100-zwei-treiber-1023.md): Volta, proprietary 580 driver in its own node (cu126 image), not in the release image
    "sm70": {"cc": (7, 0), "bf16": False, "fp8_native": False, "nvfp4_native": False},
}

#: driver domain per arch: Turing and newer run on the open 595 module, Volta only on the renamed proprietary 580 module
#: (``nvidia_v``, tools/v100_driver) in a separate container node. Cards of different domains reach each other only over
#: barlink across the driver boundary (plan §5), never over CUDA P2P.
DRIVER_DOMAIN: Dict[str, str] = {"sm120": "open-595", "sm89": "open-595", "sm86": "open-595", "sm75": "open-595",
                                 "sm70": "closed-580-legacy"}


def driver_domain(arch: str) -> str:
    return DRIVER_DOMAIN.get(str(arch), "unknown")


def _card(cid, name, gb, arch, bw, pcie_gen, pcie_lanes, *, usable=None, usable_src=None,
          bw_src="Datasheet", pcie_src="Datasheet", variant="", enabled=True, off_reason="",
          note="", bus_bits=None, nvml_name=None, preset=False, borrowed=()):
    usable_mib = usable if usable is not None else gb * MIB_PER_GB
    return {
        "id": cid, "name": name, "variant": variant, "vram_gb": gb,
        "usable_mib": usable_mib,
        "usable_src": usable_src or "datasheet (nominal GB x 1024; NVML reports foreign cards slightly below, unmeasured)",
        "arch": arch, "cc": list(ARCHS[arch]["cc"]),
        "mem_bw_gbs": bw, "mem_bw_src": bw_src,
        "bus_bits": bus_bits,
        "pcie_native": {"gen": pcie_gen, "lanes": pcie_lanes, "src": pcie_src},
        "nvml_name": nvml_name or ("NVIDIA GeForce " + name),
        "enabled": enabled, "off_reason": off_reason, "note": note,
        "driver_reserved_mib": None,
        "preset": bool(preset), "borrowed": sorted(borrowed),
    }


def _build_catalog() -> List[dict]:
    c: List[dict] = []
    c.append(_card("rtx5090-32", "RTX 5090", 32, "sm120", 1792, 5, 16, usable=32607,
                   usable_src="NVML-Record (Rig, vram_plan.json cards, nvml1)", bus_bits=512, preset=True,
                   note="Reference card of the rig (TP0/PP0, form A host)"))
    c.append(_card("rtx5080-16", "RTX 5080", 16, "sm120", 960, 5, 16, bus_bits=256))
    c.append(_card("rtx5070ti-16", "RTX 5070 Ti", 16, "sm120", 896, 5, 16, bus_bits=256))
    c.append(_card("rtx5070-12", "RTX 5070", 12, "sm120", 672, 5, 16, bus_bits=192))
    c.append(_card("rtx5060ti-16", "RTX 5060 Ti", 16, "sm120", 448, 5, 8, variant="16 GB", bus_bits=128))
    c.append(_card("rtx5060ti-8", "RTX 5060 Ti", 8, "sm120", 448, 5, 8, variant="8 GB", bus_bits=128))

    c.append(_card("rtx4090-24", "RTX 4090", 24, "sm89", 1008, 4, 16, bus_bits=384))
    c.append(_card("rtx4080s-16", "RTX 4080 SUPER", 16, "sm89", 736, 4, 16, bus_bits=256))
    c.append(_card("rtx4080-16", "RTX 4080", 16, "sm89", 716.8, 4, 16, bus_bits=256))
    c.append(_card("rtx4070tis-16", "RTX 4070 Ti SUPER", 16, "sm89", 672, 4, 16, bus_bits=256))
    c.append(_card("rtx4070ti-12", "RTX 4070 Ti", 12, "sm89", 504, 4, 16, bus_bits=192))
    c.append(_card("rtx4070s-12", "RTX 4070 SUPER", 12, "sm89", 504, 4, 16, bus_bits=192))
    c.append(_card("rtx4070-12", "RTX 4070", 12, "sm89", 504, 4, 16, bus_bits=192))
    c.append(_card("rtx4060ti-16", "RTX 4060 Ti", 16, "sm89", 288, 4, 8, variant="16 GB", bus_bits=128))
    c.append(_card("rtx4060ti-8", "RTX 4060 Ti", 8, "sm89", 288, 4, 8, variant="8 GB", bus_bits=128))

    c.append(_card("rtx3090ti-24", "RTX 3090 Ti", 24, "sm86", 1008, 4, 16, bus_bits=384))
    c.append(_card("rtx3090-24", "RTX 3090", 24, "sm86", 936, 4, 16, bus_bits=384, preset=True))
    # Datasheet: 8 GB GDDR6, 256 bit, 448 GB/s, PCIe 4.0 x16 (GA104); Compute Capability 8.6 like the other 30er cards (Ampere), not measured on the rig
    c.append(_card("rtx3070-8", "RTX 3070", 8, "sm86", 448, 4, 16, bus_bits=256))
    c.append(_card("rtx3080ti-12", "RTX 3080 Ti", 12, "sm86", 912, 4, 16, bus_bits=384))
    c.append(_card("rtx3080-12", "RTX 3080", 12, "sm86", 912, 4, 16, variant="12 GB", bus_bits=384))
    c.append(_card("rtx3080-10", "RTX 3080", 10, "sm86", 760, 4, 16, variant="10 GB", bus_bits=320))
    c.append(_card("rtx3080-20", "RTX 3080", 20, "sm86", 760, 4, 16, variant="20 GB (modded)", usable=20480,
                   usable_src="NVML-Record (Rig, vram_plan.json cards, nvml0/nvml2)",
                   bw_src="datasheet of the 10 GB card (same 320-bit board; modded card not measured separately on the rig)",
                   bus_bits=320, note="Modded card, like our rig (2 pieces)", preset=True, borrowed=("mem_bw",)))
    # Turing: prepared, but disabled
    c.append(_card("rtx2080ti-11", "RTX 2080 Ti", 11, "sm75", 616, 3, 16, variant="11 GB", bus_bits=352,
                   enabled=False, off_reason="sm75 (Turing) is not in the image/planner yet: no bf16, no FP8, no NVFP4; "
                   "the image builds only sm86/sm120. Entry prepared, active only after the sm75 port."))
    c.append(_card("rtx2080ti-22", "RTX 2080 Ti", 22, "sm75", 616, 3, 16, variant="22 GB (modded)", bus_bits=352,
                   enabled=False, off_reason="sm75 (Turing) is not in the image/planner yet: no bf16, no FP8, no NVFP4; the image builds only sm86/sm120. Entry prepared, active only after the sm75 port."))
    # Volta: prepared for the V100 plan, disabled until the hardware, the legacy node and the sm_70 kernel set exist
    c.append(_card("tesla-v100-16", "Tesla V100", 16, "sm70", 900, 3, 16, variant="PCIe 16 GB", bus_bits=4096,
                   nvml_name="Tesla V100-PCIE-16GB", enabled=False,
                   off_reason="sm70 (Volta): proprietary 580 driver only (legacy node, cu126 image); no bf16/FP8/NVFP4/INT8 tensor "
                   "cores; the sm_70 kernel set is not built (plan-v100-zwei-treiber-1023.md section 7). Entry prepared."))
    for e in c:
        e["driver_domain"] = driver_domain(e["arch"])
    for e in c:
        rig = e["usable_src"].startswith("NVML-Record")
        e["driver_reserved_mib"] = (518 if e["id"] == "rtx5090-32" else 425) if rig else None
        e["measured_on_rig"] = rig
        # Origin per field and of the entry (source: usable_src/bw_src/pcie_src of the entry, ``borrowed`` explicitly)
        fields = {"vram": ORIGIN_MEASURED if rig else ORIGIN_DATASHEET,
                  "mem_bw": ORIGIN_BORROWED if "mem_bw" in e["borrowed"] else ORIGIN_DATASHEET,
                  "pcie": ORIGIN_DATASHEET if e["pcie_native"]["src"] == "Datasheet" else ORIGIN_MEASURED}
        e["origin_fields"] = fields
        e["origin"] = ORIGIN_MEASURED if rig else (ORIGIN_BORROWED if ORIGIN_BORROWED in fields.values() else ORIGIN_DATASHEET)
    return c


CATALOG: List[dict] = _build_catalog()
_BY_ID = {c["id"]: c for c in CATALOG}


def card(card_id: str) -> Optional[dict]:
    return _BY_ID.get(str(card_id))


def label(entry: dict) -> str:
    v = entry.get("variant") or ""
    return entry["name"] + (" " + v if v else (" %d GB" % entry["vram_gb"]))


def catalog_public(include_disabled: bool = False) -> List[dict]:
    """Catalog for the page. Disabled ones (Turing) only on request."""
    out = []
    for e in CATALOG:
        if not e["enabled"] and not include_disabled:
            continue
        d = dict(e)
        d["label"] = label(e)
        d["origin_label"] = ORIGIN_LABELS[e["origin"]]
        out.append(d)
    return out


def presets() -> List[dict]:
    """The preconfigured cards (RTX 5090, RTX 3080 20 GB, RTX 3090): the visible part of the catalog."""
    return [e for e in CATALOG if e["preset"]]


def _norm_name(text) -> str:
    return " ".join(str(text or "").lower().split())


def match_nvml(name: str, total_mib: Optional[int] = None, cc=None) -> Optional[dict]:
    """The catalog entry for an NVML card (name, size, compute capability) or ``None``.

    The NVML name must be equal (case and whitespace irrelevant), likewise the cc, if it is known.  Multiple entries
    of the same name (RTX 3080 with 10/12/20 GB) are separated by the size: the one with the nearest ``usable_mib`` wins, but only
    within 3 % (foreign cards report NVML-side a few MiB below nominal).  If none fits: ``None``, never guessed."""
    cands = [e for e in CATALOG if _norm_name(e["nvml_name"]) == _norm_name(name)
             and (cc is None or list(cc) == e["cc"])]
    if not cands:
        return None
    if total_mib is None:
        return cands[0] if len(cands) == 1 else None
    best = min(cands, key=lambda e: abs(e["usable_mib"] - total_mib))
    return best if abs(best["usable_mib"] - total_mib) <= 0.03 * best["usable_mib"] else None


def datasheet_of(row: dict) -> dict:
    """Datasheet specs for the hardware profile (``hardware_profile.build(datasheet=...)``): nominal bandwidth and
    catalog card of an NVML row ``{name, total_mib, cc}``, or ``{}``.  The origin stands in the note text of the node."""
    e = match_nvml(row.get("name"), row.get("total_mib"), row.get("cc"))
    if e is None:
        return {}
    why = e["mem_bw_src"] + " [catalog kartenplan_catalog.py: %s]" % e["id"]
    if ORIGIN_BORROWED in e["origin_fields"].values() and e["origin_fields"]["mem_bw"] == ORIGIN_BORROWED:
        why = "BORROWED, unverified: " + why
    return {"mem_bw_gbs": e["mem_bw_gbs"], "bw_note": why,
            "catalog": {"id": e["id"], "label": label(e), "preset": e["preset"], "origin": e["origin"],
                        "origin_label": ORIGIN_LABELS[e["origin"]], "origin_fields": dict(e["origin_fields"])}}


# --------------------------------------------------------------------------- Profile
#: Models/profiles of the card planner.  ``record`` names the
#: Planner record (kartenplan_data/<record>.json); ``release_profile`` the release file
#: under docker/profiles_release, ``boot_profile`` the profile of the reference boot.
PROFILES: List[dict] = [
    {"id": "27b-int8", "label": "27B INT8 (gdncov)", "line": "27b", "format": "int8", "flip": True,
     "release_profile": "27b", "boot_profile": "27b-row-authority-cut43", "record": "27b-int8",
     "note": "Release form: P = PP3 (prefill), D = TP3 (decode), flip; draft DFlash2"},
    {"id": "nf-int4-abl", "label": "NF INT4 (abl)", "line": "nf", "format": "int4", "flip": True,
     "release_profile": "nf-int4", "boot_profile": "nf-int4-h6-abl", "record": "nf-int4-abl",
     "note": "Qwen3.8-Flash-Next (MoE, experts in the host, MTP draft), flip"},
    {"id": "27b-nvfp4-dual", "label": "27B NVFP4 Dual", "line": "27b", "format": "nvfp4", "flip": True,
     "release_profile": "27b-nvfp4-dual", "boot_profile": "27b-nvfp4-dual1m-psleep", "record": "27b-nvfp4-dual",
     "note": "Dual form: P and D alternating, NVFP4 weights"},
    {"id": "27b-fp8", "label": "27B FP8", "line": "27b", "format": "fp8", "flip": True,
     "release_profile": "27b-fp8", "boot_profile": "27b-fp8", "record": "27b-fp8",
     "note": "Hardware evidence only from the Docker boot of 26.09. (before the IPC state), hence without state.json"},
    {"id": "27b-gguf-iq4xs", "label": "27B GGUF UD-IQ4_XS", "line": "27b", "format": "gguf", "flip": True,
     "release_profile": "27b-gguf", "boot_profile": "27b-gguf", "record": "27b-gguf-iq4xs",
     "note": "The only GGUF variant of the 27B booted on the hardware; Q8_K_XL is on disk, was never booted",
     "variants": [{"id": "UD-IQ4_XS", "file": "Qwen3.8-27B-UD-IQ4_XS.gguf",
                   "path": (os.environ.get("FLLIPER_MODELS_DIR", "/models") + "/Qwen3.8-27B-GGUF-unsloth/Qwen3.8-27B-UD-IQ4_XS.gguf"),
                   "size_bytes": 14252845984, "size_src": "ls -l, measured",
                   "boots": ["weg2rc5gg (25.09., RC5)", "weg2rc7gg2 (25.09.)",
                             "dkr27bggufbar109251311 / ...1743 / ...1825 (Docker, 25.09.)",
                             "dkr27bggufbar1final09260238 (Docker, 26.09., serving)"]}]},
]
_PROFILE_BY_ID = {p["id"]: p for p in PROFILES}


def profile(profile_id: str) -> Optional[dict]:
    return _PROFILE_BY_ID.get(str(profile_id))


# --------------------------------------------------------------------------- runnability per card/format
def arch_status(cc: List[int], fmt: str) -> dict:
    """Whether an architecture can carry this image/this format.  ``level``:
    ``metall`` (booted on the rig), ``gesperrt`` (planner/image refused), ``ungebaut``."""
    tup = tuple(cc)
    if tup in ((8, 6), (12, 0)):
        return {"level": "metall", "ok": True,
                "why": "sm%d%d: built in the release image (sgl-kernel wheel 86;120a, JIT prebuild 8.6,12.0); booted on the rig." % tup}
    if tup == (8, 9):
        return {"level": "ungebaut", "ok": False,
                "why": "sm89: the release image contains no sm89 code (wheel 86;120a); the arch gate of the launcher refuses cc 8.9 (HW-ARCH, NF line 7a8f4087a9). The port has landed (item 230: NF ec9e28cfa1, 27B partial state 4c7eda3016; FP8 runs there via the named Marlin fallback FP8-SM89-FALLBACK), the sm89 image build is only staged (item 270, /srv/flliper/gpu-arb/docker/sm89-1002/BUILD_SM89.md), unbuilt and untested on the hardware."}
    if tup == (7, 0):
        return {"level": "gesperrt", "ok": False,
                "why": "sm70 (Volta): runs only in the legacy node (proprietary 580 driver, cu126 image, docker/v100); no bf16, FP8, "
                       "NVFP4 or INT8 tensor cores; NVFP4/FP8 profiles never, INT4/INT8 only after the sm_70 kernel set "
                       "(plan-v100-zwei-treiber-1023.md section 7). The launcher refuses it HW-ARCH unless the legacy node names the card."}
    if tup == (7, 5):
        return {"level": "gesperrt", "ok": False,
                "why": "sm75 (Turing): no bf16, no FP8, no NVFP4; the image builds only for sm86/sm120. Entry disabled until sm75 is added."}
    return {"level": "gesperrt", "ok": False, "why": "Architecture sm%d%d not in the image." % tup}
