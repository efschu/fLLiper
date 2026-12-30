"""formhp-einecode-s5a-1110 (step 2): the CARD PROFILE -- the ONE place where a card's generation decides anything ("Ein Code").

The V100 is a normal rank of the same source tree. What differs is NOT the
code but the runtime under it: driver 580 (595 cannot do sm70), a venv with torch cu128 (CUDA 13 cannot do sm70), the kernel build for sm_70. Every
such difference is one field or one hook of a :class:`CardProfile`, chosen from the process's own ``torch.cuda.get_device_capability()``; no other
module asks "is this a V100?".

  profile  capability  compute dtype  graphs  kernel lib  nvcc arch  region driver (formhp_pf2b_epreg)           arena backend (formhp_peer_rows)
  sm70     (7, 0)      fp16           must    1Cat        sm_70      PinDriver: cuMemAlloc + BAR1 pin 240/241   release (real bytes go back)
  sm86     (8, 6)      bf16           may     sglang      sm_86      CudaDriver: VMM + dma-buf + holders        pool (tail rows lent to an allocator)
  sm120    (12, 0)     bf16           may     sglang      sm_120     CudaDriver                                  pool

Hooks (what a stage service takes from the profile):
  * ``make_region_driver(quiet)`` -- the region driver of ``formhp_pf2b_epreg`` (``quiet(reason)`` = a quiet window of the card's round loop; only a
    card with a persistent round loop passes one),
  * ``stage_builder()`` -- the builder ARM calls (``build(order, svc) -> StageBuild``): sglang layers on sm86 / sm120 (``formhp_pf2b_stagesvc.build_real``),
    the 1Cat compute part on sm70 (``formhp_pf2b_compute_1cat.build_stage``; until that module exists the builder refuses by name),
  * ``graph_required`` -- a stage on this card runs under CUDA graphs (an eager stage is a named refusal),
  * ``dtype()`` -- the compute dtype of the stage.

A LEAF module (stdlib; torch only inside ``dtype()`` / ``current()``): safe in the V100 lean hull.
"""

from __future__ import annotations

import contextlib
import dataclasses
import logging
from typing import Any, Callable, Dict, Optional, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-CARD-PROFILE"


@dataclasses.dataclass(frozen=True)
class CardProfile:
    name: str
    capability: Tuple[int, int]
    dtype_name: str                    # compute dtype of the stage ("float16" / "bfloat16")
    graph_required: bool               # a stage on this card must run under CUDA graphs
    kernel_lib: str                    # "1cat" (sm70 native ops) / "sglang" (the model's own layers)
    nvcc_arch: str                     # the arch the graph / exchange kernels are built for
    region_driver: str                 # "pin" (580: cuMemAlloc + BAR1 pin) / "vmm" (595: VMM + dma-buf + holders)
    arena_backend: str                 # "release" (real bytes back to the driver) / "pool" (rows lent to an allocator)
    pin_ioctls: Tuple[int, ...] = ()   # (NV_ESC_NVV_BAR1_PIN, NV_ESC_NVV_BAR1_UNPIN) of the barlink module, only for region_driver "pin"
    nvcc: str = ""                     # the nvcc this card's kernels build with ("" = the box's default, the Makefile's: CUDA 13 for sm86 / sm120)
    gencode: str = ""                  # the Makefile's ARCH for this card ("" = the Makefile's own list: sm86 + sm120)
    nvcc_env: str = ""                 # the env var that overrides THIS card's own nvcc (SM70: FLLIPER_V100_NVCC); a profile with an own nvcc is never moved by FLLIPER_NVCC
    lane_profile: str = "readback"     # the host's swap-lane profile of a seat of this card (formhp_swap_lane_profile): "readback" = the 3080's lane as it is
                                       # (put + fence + BAR1 read-back); "ringzone" = a write-only peer window (put ring + receiver checksum, UP zone, vis step)
    rank_peer_module: str = ""         # the module a FOREIGN rank of this card runs (``entrypoints/foreign_rank`` starts ``v100_rank.py``, whose rank entry asks here: Ein Code,
                                       # the card profile decides what a rank serves). "" = the profile's ranks are scheduler ranks of the server's own interpreter (sm86 / sm120): no foreign runner

    def make_args(self) -> list:
        """Extra ``make`` arguments of the CUDA libraries for THIS card (formhp_pfcpp.build_library): empty = the Makefile's defaults."""
        import os

        out = []
        # A-R1 (review 12.11., Ein Code): THIS is the one place the build arguments of a card come from (formhp_pfcpp.build_library AND formhp_graph_ops.graph_lib / formhp_peer_graph.peer_lib
        # read it). A profile with its OWN compiler (sm70: CUDA 12.8, the V100 toolchain) takes its override from its own variable (``nvcc_env``), NEVER from FLLIPER_NVCC -- that one is the
        # HOST's nvcc (CUDA 13, no sm_70; v100_init.sh) and serves the profiles without a compiler of their own (sm86 / sm120: the Makefile's default build).
        nvcc = (os.environ.get(self.nvcc_env) if self.nvcc_env else None) or (self.nvcc if self.nvcc else os.environ.get("FLLIPER_NVCC"))
        if nvcc:
            out.append(f"NVCC={nvcc}")
        if self.gencode:
            out.append(f"ARCH={self.gencode}")
        return out

    def cache_suffix(self) -> str:
        """Part of the library's cache file name: empty for the Makefile's defaults (the 3080 / 5090 names stay), else ``_<profile>``."""
        return f"_{self.name}" if (self.nvcc or self.gencode) else ""

    def dtype(self) -> Any:
        import torch

        return getattr(torch, self.dtype_name)

    def make_region_driver(self, quiet: Optional[Callable[[str], Any]] = None, own_bdf: str = "") -> Any:
        """The region driver of this card (``formhp_pf2b_epreg`` seam: alloc / hold / free / map / unmap / fence / read / write_fenced / alias);
        ``own_bdf`` = the BDF the process was told for its own card (a seat's join), where the driver cannot ask the device."""
        from flliper.srt import formhp_pf2b_epreg as EPR

        if self.region_driver == "pin":
            return EPR.PinDriver(quiet, own_bdf=own_bdf)
        return EPR.CudaDriver()

    def stage_builder(self) -> Callable[[Any, Any], Any]:
        """The builder ARM calls on a stage service of this card (``build(order, svc) -> StageBuild``)."""
        from flliper.srt import formhp_pf2b_stagesvc as SS

        if self.kernel_lib == "sglang":
            return SS.build_real
        try:
            from flliper.srt import formhp_pf2b_compute_1cat as C1
        except ImportError:
            C1 = None
        if C1 is not None and hasattr(C1, "build_stage"):
            return C1.build_stage
        name = self.name

        def no_compute(order: Any, svc: Any) -> Any:
            raise SS._ArmRefused(f"{SS.MARK} ARM step compute: the card profile {name} has no stage compute part yet "
                                 "(formhp_pf2b_compute_1cat.build_stage, S5a step 4) -- refused by name")
        return no_compute

    def arena_io(self, *, arenas: Any = None, ingest: Any = None, stream: Any = None, **kw: Any) -> Any:
        """formhp-einecode-s5a-1110 (E): the ARENA HOOK a ``formhp_swap_cascade.PeerSwapData`` of this card runs (how payload rows land in / leave the arena):
        the Marlin block of ``arenas`` on sm86 / sm120 (``MarlinArenaIO``), the 1Cat ingest of sm70 (``formhp_arena_1cat.OneCatArenaIO`` over the card's ``ingest``;
        ``kw`` = its mailbox mode / format / boot buffers / refusal classes)."""
        if self.kernel_lib == "sglang":
            from flliper.srt.layers.moe import formhp_swap_cascade as SC

            return SC.MarlinArenaIO(arenas)
        from flliper.srt.layers.moe import formhp_arena_1cat as AR

        return AR.OneCatArenaIO(ingest, stream=stream, **kw)

    def tier_moe_method(self, layer: Any = None, prefix: str = "") -> Any:
        """formhp-einecode LA9 (plan E1/E2): the ``quant_method`` of this card's TIER ``FusedMoE`` where the stock one (NVFP4-Marlin through the model loader) cannot run: ``None`` on
        ``kernel_lib == "sglang"`` (sm86 / sm120: the stock path, untouched), the 1cat card's :class:`~flliper.srt.layers.moe.formhp_onecat_tier.OneCatTierMoEMethod` (no expert
        fields, no Marlin repack) otherwise. The seam is ``fused_moe_triton/layer.py`` BEFORE ``get_quant_method``."""
        if self.kernel_lib == "sglang":
            return None
        from flliper.srt.layers.moe import formhp_onecat_tier as OT

        return OT.OneCatTierMoEMethod(self)

    def experts_via_model_loader(self) -> bool:
        """Does the model loader read this card's own routed experts into the tier module? True on the Marlin cards; False on a 1cat card, whose library reads them itself from the
        checkpoint after ``load_model`` (``formhp_construct.routed_expert_needed`` is the loader veto)."""
        return self.kernel_lib == "sglang"

    def build_tier_experts(self, model_dir: str, assignment: Any, device: Any, **kw: Any) -> Any:
        """The card's expert library for ONE rank (plan E5), built after ``load_model``: ``None`` on the Marlin cards (their experts are the module's own tensors, wrapped later by
        ``construct_rank``), the 1cat card's ``make_experts`` otherwise. ``kw`` = spare / ladders / log / make (``formhp_onecat_tier.build_onecat_experts``)."""
        if self.kernel_lib == "sglang":
            return None
        from flliper.srt.layers.moe import formhp_onecat_tier as OT

        return OT.build_onecat_experts(model_dir, assignment, device, **kw)

    def swap_codec(self, moe_blocks: Any, expert_format: str = "nvfp4") -> Any:
        """formhp-einecode LA10 (plan E10): the swap payload codec of THIS rank where the stock one (``MarlinPayloadCodec.from_blocks`` over the module's own Marlin fields) cannot be built:
        ``None`` on ``kernel_lib == "sglang"`` (the caller keeps the from-blocks path, untouched); on a 1cat card the NVFP4 codec of the tier modules' declared shape
        (``formhp_arena_1cat.marlin_codec(H, I)``, byte for byte the codec of a real ``MarlinExpertBlock``, pinned by test_formhp_v100_ingest_layout_1106) -- ``H`` / ``I`` from the
        ``OneCatTierMoEMethod.create_weights`` record of every layer (``layer._formhp_onecat_shape``), which must agree. Another expert format on a 1cat card is a named refusal here
        (its raw-format codec rides ``formhp_arena_1cat_raw`` and the later stages). ``moe_blocks`` = ``[(layer_id, mlp)]`` (``form_a_moe_blocks``)."""
        if self.kernel_lib == "sglang":
            return None
        if str(expert_format) == "exl3":
            # formhp-exl3-1121: EXL3 rows are the SAME bytes on every card -- the payload table over the per-layer field shapes (the bit rate may differ
            # per layer), field for field what MarlinPayloadCodec.from_blocks builds over the Marlin cards' Exl3ArenaBlocks (a test pins the equality)
            from flliper.srt.expfmt.formats import exl3 as _fx
            from flliper.srt.expfmt.kernel_impl import exl3_arena as _xa
            from flliper.srt.layers.moe import formhp_swap_codec as _SC

            by_layer = {}
            for lid, mlp in moe_blocks:
                mod = getattr(mlp, "experts", mlp)
                rec = getattr(mod, "_formhp_onecat_shape", None)
                if rec is None:
                    raise ValueError(f"{MARK}: layer {lid} of a {self.name} rank has no OneCatTierMoEMethod record (_formhp_onecat_shape): its tier module is not the card profile's")
                sh = _xa.field_shapes(int(rec[1]), int(rec[2]), *_fx.layer_bits(int(lid)))
                by_layer[int(lid)] = {f: sh[f] for f in _xa.FIELDS}
            if not by_layer:
                raise ValueError(f"{MARK}: no MoE blocks to build the swap codec of profile {self.name} from")
            return _SC.MarlinPayloadCodec.from_layer_shapes(by_layer)
        if str(expert_format) == "gguf":                    # (the same bytes on every card here too: the table over the layers' ggml types)
            from flliper.srt.expfmt.formats import gguf as _fg
            from flliper.srt.layers.moe import formhp_swap_codec as _SC
            from flliper.srt.layers.moe import formhp_v100_gguf as _vg

            return _vg.payload_table(_vg.GgufCheckpoint(_fg._BOOT["model_dir"]), _SC)
        if str(expert_format) != "nvfp4":
            raise ValueError(f"{MARK}: profile {self.name} builds the swap codec for the nvfp4, exl3 and gguf expert formats only, this boot's format is {expert_format!r}")
        shapes = set()
        for lid, mlp in moe_blocks:
            mod = getattr(mlp, "experts", mlp)
            rec = getattr(mod, "_formhp_onecat_shape", None)
            if rec is None:
                raise ValueError(f"{MARK}: layer {lid} of a {self.name} rank has no OneCatTierMoEMethod record (_formhp_onecat_shape): its tier module is not the card profile's")
            shapes.add((int(rec[1]), int(rec[2])))
        if not shapes:
            raise ValueError(f"{MARK}: no MoE blocks to build the swap codec of profile {self.name} from")
        if len(shapes) != 1:
            raise ValueError(f"{MARK}: the layers of a {self.name} rank declare different (hidden, intermediate) shapes {sorted(shapes)}: one swap codec cannot serve them")
        (hidden, inter), = shapes
        from flliper.srt.layers.moe import formhp_arena_1cat as AR

        return AR.marlin_codec(hidden, inter)

    def make_lane_profile(self) -> Any:
        """formhp-lane-profile-1110 (D): the LANE PROFILE the host builds this card's swap lane with (``SwapBar1Lanes(..., profile=...)``): the one place where
        the card decides how its host <-> card halves travel; every other lane fact is the shared lane's."""
        from flliper.srt.layers.moe import formhp_swap_lane_profile as LP

        return LP.by_name(self.lane_profile)

    def describe(self) -> str:
        return (f"profile={self.name} cap={self.capability[0]}.{self.capability[1]} dtype={self.dtype_name} graphs={'must' if self.graph_required else 'may'} "
                f"kernels={self.kernel_lib} nvcc={self.nvcc_arch} region_driver={self.region_driver} arena={self.arena_backend}")


SM70 = CardProfile("sm70", (7, 0), "float16", True, "1cat", "sm_70", "pin", "release", (240, 241),
                   nvcc="/usr/local/cuda-12.8/bin/nvcc", gencode="-gencode arch=compute_70,code=sm_70 -Wno-deprecated-gpu-targets",
                   nvcc_env="FLLIPER_V100_NVCC", lane_profile="ringzone")   # LA14: rank_peer_module is EMPTY -- an sm70 rank is a scheduler rank of the world (foreign_scheduler_main -> run_scheduler_process), no external lean runner
# NAMED DEVIATION from "one code" (arena3, 10.11.): the 3080's expert arena stays FULLY MAPPED (backend "pool", no demand commit, no ack ring written) -- the probe (c) on the 3080 showed that the dma-buf export pins the pages (driver nv-dmabuf.c), so a granule cannot be released while it is exported. Way (a) (one handle + one export per granule; release order: holder, fd, keep-fds, then unmap / release) is built AFTER its device run; until then the 3080 keeps this backend.
SM86 = CardProfile("sm86", (8, 6), "bfloat16", False, "sglang", "sm_86", "vmm", "pool")
SM120 = CardProfile("sm120", (12, 0), "bfloat16", False, "sglang", "sm_120", "vmm", "pool")

PROFILES: Dict[str, CardProfile] = {p.name: p for p in (SM70, SM86, SM120)}


def of_capability(major: int, minor: int = 0) -> CardProfile:
    """The profile of a compute capability: Volta -> sm70; Ampere / Ada / Hopper (8.x - 11.x) -> sm86 (as today); Blackwell (12.x) -> sm120.
    Anything below Volta has no profile (named)."""
    major = int(major)
    if major == 7 and int(minor) == 0:
        return SM70
    if 8 <= major < 12:
        return SM86
    if major >= 12:
        return SM120
    raise ValueError(f"{MARK}: no card profile for compute capability {major}.{int(minor)} (known: {', '.join(PROFILES)})")


def for_peer_kernel(kernel: str) -> CardProfile:
    """The profile of a PARTNER card the host only knows by its expert kernel (``formhp_topology.PeerCard.kernel``: the host has no process of that card to ask
    ``torch.cuda`` about): the sm70 kernel -> sm70, every Marlin card -> sm86 (the 3080 lane's profile)."""
    return SM70 if str(kernel) == "sm70_nvfp4_fp16" else SM86


def by_name(name: str) -> CardProfile:
    try:
        return PROFILES[str(name)]
    except KeyError:
        raise ValueError(f"{MARK}: unknown card profile {name!r} (known: {', '.join(PROFILES)})") from None


def current(device: Any = None) -> CardProfile:
    """The profile of THIS process's card (``torch.cuda.get_device_capability``)."""
    import torch

    cap = torch.cuda.get_device_capability(device) if device is not None else torch.cuda.get_device_capability()
    return of_capability(int(cap[0]), int(cap[1]))


MEMBER_CAPABILITY_ENV = "FLLIPER_FORMHP_V100_MEMBER_CAPABILITY"


def member_capability_exempt(device_id: Any = None) -> Optional["CardProfile"]:
    """formhp-einecode LA12c (boot LA12B5b, TP4: ``RuntimeError("fLLiper only supports sm75 and above.")`` at model_runner.py load_model): the card profile of a Form B RANK-WORLD member
    whose card the server's generic capability walls were never written for -- the profile of THIS process's card when (1) ``--formhp`` is on, (2) the card is the profile's ``kernel_lib == "1cat"`` (the V100, sm70) and
    (3) the switch is not 0; else ``None`` (every other card, every non-Form-B process: the walls stay exactly as they were). The member's experts are NOT run by the model's layers (the tier module's quant
    method is :class:`~flliper.srt.layers.moe.formhp_onecat_tier.OneCatTierMoEMethod`, the 1Cat library computes them -- the V100 peer did the same without any ModelRunner); its dtype is float16
    (``_needs_float16_fallback``). Never raises: unknown = not exempt."""
    import os

    if str(os.environ.get(MEMBER_CAPABILITY_ENV, "1") or "1").strip().lower() in ("0", "false", "no", "off"):
        return None
    try:
        import torch

        if getattr(torch.version, "hip", None) is not None or not torch.cuda.is_available():
            return None
        from flliper.srt.formhp_worker_forward import formhp_active

        if not formhp_active():
            return None
        cap = torch.cuda.get_device_capability(device_id) if device_id is not None else torch.cuda.get_device_capability()
        prof = of_capability(int(cap[0]), int(cap[1]))
        return prof if prof.kernel_lib == "1cat" else None
    except Exception:  # noqa: BLE001 -- unknown = the wall stands
        return None


def no_quiet(_reason: str) -> Any:
    """The quiet window of a card without a persistent round loop: none."""
    return contextlib.nullcontext()


__all__ = ["member_capability_exempt", "MEMBER_CAPABILITY_ENV", "CardProfile", "SM70", "SM86", "SM120", "PROFILES", "of_capability", "for_peer_kernel", "by_name", "current", "no_quiet", "MARK"]
