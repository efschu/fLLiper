"""formhp-pf2b-runner-1108 REAL_RUNNER (part B): the STAGE SERVICE of a 3080 worker -- the PF2b episode on this TP rank, driven by the
host's KIND_STAGE records (formhp_pf2b_order: ARM / GO / END through the control channel, applied at this peer's round boundary).

LIFECYCLE (the host alone decides; this rank follows the records):
  ARM  (op 1, payload StageOrder) -- build the episode: zero this rank's own pf2b windows (nobody writes them between episodes: the chunk /
       hand-off counters restart at 0), the stage layers' shells materialized from the place swap's dense views (dense manifest), the
       stage pools in HOST geometry bound into this worker's pools (formhp_pf2b_pools.StagePools, allocated under formhp_peer_rows.stage_pool:
       StageRefused -> NACK), request / token slots on them (formhp_pf2b_meta.RunnerSlots), a real attention backend for the stage layers, one
       StageWorker per own segment with its hand-off links (formhp_pf2b_link) from the region views, the MoE sender (formhp_pf2b_sender
       .StageMoeSender) and the owner service for every foreign stage sender. Any step that cannot be done is a NACK naming the step -- the
       host then cancels the episode (today's path), nothing half-built stays.
  GO   (op 2, {pass_no, n_blocks, last}) -- the NEXT round of this rank is a stage pass (queued; ``formhp_worker_route`` takes it).
  END  (op 3, {reason}) -- tear down: workers end, pools unbound, slots released, shells back (the stage pool empties for the ROWS RETURN),
       one effect line FORMHP-PF2B-STAGE.

A STAGE PASS (``run_pass``, the worker's forward of that round): the argument blocks from this rank's OWN batch (formhp_pf2b_passes
.pass_reqs_from_batch -> EpisodePasses.pass_blocks: the same derivation as on the host, so every rank numbers the same micro-batches); three
activities side by side, each on its own thread so none waits on another:
  * the stage thread "pf2b-stage": every micro-batch through this card's segments (receive -> layers -> send), the MoE of each layer through
    the sender (thread-local scope);
  * one owner thread per foreign stage sender "pf2b-owner<-s": arms that sender's windows of the pass (device chains on the card -- the
    thread only queues; host chains in tests);
  * the calling thread: the HOST's windows of its own stage layers (FormhpPeerRuntime.serve_layer with the cursor range = the host's
    layers, one round per micro-batch) -- the exchange of today, unchanged.
Then everything is joined with a deadline; a failure is NAMED (FormhpForwardError) -- after GO there is no silent fallback (the host is in
the same pass).

Switch ``FLLIPER_FORMHP_PF2B_STAGESVC`` (default ON; 0 = no service registered: every ARM is refused "no stage service", the host runs
today's path).
"""

from __future__ import annotations

import collections
import contextlib
import dataclasses
import logging
import os
import re
import struct
import threading
import weakref
import time
import types
from typing import Any, Callable, Deque, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

import torch

logger = logging.getLogger(__name__)

MARK = "FORMHP-PF2B-STAGE"
#: hyper-connection stream of the NF model: 4 x 2560 bf16 per row
HC_ROW_BYTES = 4 * 2560 * 2


def enabled() -> bool:
    return str(os.environ.get("FLLIPER_FORMHP_PF2B_STAGESVC", "1") or "1").strip().lower() not in ("0", "false", "no", "off")


#: Z3 (LA14d / LA14f): the env lists with which PF2b NAMES the cards it stages (formhp_pf2b_stages.ORDER_ENV / STAGE_CARDS_ENV, formhp_pf2b_gate.FORCE_CARDS_ENV, formhp_pf2b_bootspec.FIXED_CUT_ENV
#: whose items are ``card:l0-l1``). Unset = PF2b names no V100 here.
PF2B_CARD_ENVS = ("FLLIPER_FORMHP_PF2B_STAGE_ORDER", "FLLIPER_FORMHP_PF2B_STAGE_CARDS", "FLLIPER_FORMHP_PF2B_FORCE_CARDS", "FLLIPER_FORMHP_PF2B_FIXED_CUT")


def pf2b_names_card(card: Optional[str]) -> bool:
    """Is ``card`` (``v100a`` ...) named by one of :data:`PF2B_CARD_ENVS`? Read raw (a malformed list is the planner's ValueError, not this seat's refusal); an item of FIXED_CUT is ``card:l0-l1`` -- the
    name before the colon counts.

    A CIRCLE to know (review a744130b, LA14f): ``formhp_pf2b_gate._force_cards`` (gate.py:359-385) defaults to "every card with a valid stage" when FLLIPER_FORMHP_PF2B_FORCE_CARDS is unset -- a V100 whose
    member sends no stage reply is NOT such a card, so that default can never name a V100 by itself. A forced episode WITH the V100 needs the env set (this function reads the env, not the gate's default)."""
    if not card:
        return False
    for name in PF2B_CARD_ENVS:
        raw = str(os.environ.get(name, "") or "")
        if card.strip().lower() in {x.split(":", 1)[0].strip().lower() for x in raw.split(",") if x.strip()}:
            return True
    return False


#: END2 V3 (review answer 5; ported from the deleted V100 stage frame, the 3080 has the same hazard): an error text that names a STICKY CUDA error -- the
#: context is poisoned, not only this END
_STICKY_RE = re.compile(r"illegal memory access|unspecified launch failure|illegal instruction|misaligned address|device-side assert|hardware stack error|"
                        r"invalid program counter|warp (?:illegal|out-of-range)|uncorrectable|ECC error|LaunchFailure|IllegalAddress|IllegalInstruction|"
                        r"MisalignedAddress|LaunchTimeout|CUDA_ERROR_(?:ILLEGAL_ADDRESS|LAUNCH_FAILED|ILLEGAL_INSTRUCTION|MISALIGNED_ADDRESS|ASSERT|"
                        r"HARDWARE_STACK_ERROR|INVALID_PC|LAUNCH_TIMEOUT)|\bXid\b|"
                        r"\b(?:cuda\s*error|cudaError(?:_t)?|CUresult|error\s*code)\s*[:=(]?\s*(?:700|702|715|716|719)\b", re.I)


def sticky_cuda(text: Any) -> bool:
    """Does this error text name a STICKY CUDA error (the context is poisoned: this card's decode is NOT promised to go on)?"""
    return bool(_STICKY_RE.search(str(text or "")))


class StageServiceError(RuntimeError):
    """A stage pass failed after GO (named; the host is in the same pass)."""


#: (103) the slice of the pass join between two looks at the host's END word
PASS_JOIN_SLICE_S = 0.02
#: formhp-pf2b-abortcheckpoint-1201 (450): a V100 stage's abort word is set AT THE CHECKPOINT that sees the host's ABORT inside a pass (0 = only by
#: the close thread, as (283) did)
ABORT_AT_CHECKPOINT_ENV = "FLLIPER_FORMHP_PF2B_ABORT_AT_CHECKPOINT"


def abort_at_checkpoint_on() -> bool:
    return str(os.environ.get(ABORT_AT_CHECKPOINT_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


#: (132) the slice in which the END's close thread releases the waits of a living stage thread again
ABORT_RELEASE_SLICE_S = 0.05


class _PassEnded(StageServiceError):
    """R1: a checkpoint saw the host's END announced -- the pass unwinds (collected, never raised out of run_pass when the END is seen)."""


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the dense manifest: which bytes of the 3080 arena carry which stage tensor (written by the host next to the place swap)
# ---------------------------------------------------------------------------------------------------------------------------------------------

MANIFEST_MAGIC = 0x4D324650  # "PF2M"
_MH = struct.Struct("<IIq")          # magic, n entries, episode
_ME = struct.Struct("<iqqH")         # arena layer, byte offset in the layer allocation, nbytes, key length; key utf-8 follows (8-aligned)


def pack_manifest(puts: Sequence[Any], episode: int) -> bytes:
    """``puts`` = formhp_pf2b_xfer.DensePut of THIS card (key = "<module path>/<tensor name>")."""
    out = bytearray(_MH.pack(MANIFEST_MAGIC, len(puts), int(episode)))
    for p in puts:
        k = str(p.key).encode()
        out += _ME.pack(int(p.layer), int(p.byte_off), int(p.nbytes), len(k)) + k + b"\0" * ((-len(k) - _ME.size) % 8)
    return bytes(out)


def unpack_manifest(buf: bytes) -> Tuple[int, List[Tuple[str, int, int, int]]]:
    """-> (episode, [(key, layer, byte_off, nbytes)])."""
    magic, n, ep = _MH.unpack_from(buf, 0)
    if magic != MANIFEST_MAGIC:
        raise ValueError(f"dense manifest: magic {magic:#x}")
    o, out = _MH.size, []
    for _ in range(n):
        layer, off, nb, kl = _ME.unpack_from(buf, o)
        o += _ME.size
        key = bytes(buf[o: o + kl]).decode()
        o += kl + ((-kl - _ME.size) % 8)
        out.append((key, int(layer), int(off), int(nb)))
    return int(ep), out


def dense_weights(entries: Sequence[Tuple[str, int, int, int]], base_of: Callable[[int], int], like: torch.Tensor
                  ) -> Dict[str, Dict[str, torch.Tensor]]:
    """{module path: {tensor name: uint8 view}} over this card's arena (``base_of(layer)`` = the born allocation's base pointer). The views
    get their dtype / shape from the built module at load (``_typed``)."""
    from flliper.srt.formhp_kv_elastic import _alias_bytes

    out: Dict[str, Dict[str, torch.Tensor]] = {}
    for key, layer, off, nb in entries:
        path, _, name = key.rpartition("/")
        out.setdefault(path, {})[name] = _alias_bytes(int(base_of(layer)) + int(off), int(nb), like)
    return out


def _typed(module: torch.nn.Module, raw: Mapping[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    own = dict(module.named_parameters())
    own.update(dict(module.named_buffers()))
    out = {}
    for name, b in raw.items():
        d = own.get(name)
        if d is None or b.dtype != torch.uint8:
            out[name] = b
            continue
        need = d.numel() * d.element_size()
        if b.numel() < need:
            raise ValueError(f"dense view {name}: {b.numel()} B < {need} B of the built tensor")
        out[name] = b[:need].view(d.dtype).view(d.shape)
    return out


def _typed_exact(module: torch.nn.Module, raw: Mapping[str, torch.Tensor], what: str) -> Dict[str, torch.Tensor]:
    """:func:`_typed`, but the view must be EXACTLY the built tensor's bytes (a host tensor of another dtype would otherwise load its first bytes)."""
    own = dict(module.named_parameters())
    own.update(dict(module.named_buffers()))
    for name, b in raw.items():
        d = own.get(name)
        if d is not None and b.dtype == torch.uint8 and int(b.numel()) != int(d.numel()) * int(d.element_size()):
            raise ValueError(f"{what}: {name}: the host sent {int(b.numel())} B, the built tensor {tuple(d.shape)} {d.dtype} is "
                             f"{int(d.numel()) * int(d.element_size())} B")
    return _typed(module, raw)


def materialize_moe_dense(model: torch.nn.Module, layers: Sequence[int], raw: Mapping[str, Mapping[str, torch.Tensor]], *, dtype: Any = None,
                          device: Any = None) -> List[Callable[[], None]]:
    """formhp-pf2b-layerbound-1121 (27): the MoE block's dense modules of the stage layers on THIS card, for one episode -- the router (``mlp.gate``), the
    shared expert (``mlp.shared_expert``) and the shared expert's gate (weights only: the module exists on every rank). A Form B peer's block has neither
    router nor shared expert; device Z1B51, the 3080b's stage pass in its first layer: "'NoneType' object is not callable" at ``mlp.gate(h)`` --
    and without the shared expert the layer's output would have been WRONG without any error. Built by the construction site's own constructors
    (``block._pf2b_builds``, models/qwen2_moe.py) under the stage build, loaded from the dense manifest (strict: names, shapes, byte counts).
    -> the undo calls (the block is as a peer's block again). A block that needs one and cannot get it raises (the ARM refuses, today's path runs)."""
    from flliper.srt import formhp_pf2b_meta as MT
    from flliper.srt import formhp_pf2b_shells as SH

    lm = MT.find_layer_model(model)
    by_id = {id(m): n for n, m in model.named_modules()}
    undo: List[Callable[[], None]] = []

    def put(block: Any, name: str, value: Any) -> None:
        setattr(block, name, value)

    try:
        for l in sorted({int(x) for x in layers}):
            block = getattr(lm.layers[l], "mlp", None)
            if block is None or getattr(block, "topk", None) is None:
                continue
            bp = by_id.get(id(block))
            builds = getattr(block, "_pf2b_builds", None) or {}
            for name in ("gate", "shared_expert"):
                if getattr(block, name, None) is not None:
                    continue                              # this rank's block holds it (a host, a Form A worker)
                if name not in builds:
                    if name == "gate":
                        raise SH.StageWeightMismatch(f"layer {l}: the MoE block has no router and no build for one ({type(block).__name__})")
                    continue                              # the model has no separate shared expert
                tens = raw.get(f"{bp}.{name}")
                if not tens:
                    raise SH.StageWeightMismatch(f"layer {l}: the dense manifest names no tensor of {bp}.{name} (the host must send the MoE block's "
                                                 "dense modules: formhp_pf2b_swapbuild.moe_dense_paths)")
                with SH.stage_build(dtype, device):
                    mod = builds[name]()
                SH.load_swapped(mod, _typed_exact(mod, tens, f"{bp}.{name}"))
                put(block, name, mod)
                undo.append(lambda b=block, n=name: put(b, n, None))
            sg = getattr(block, "shared_expert_gate", None)
            tens = raw.get(f"{bp}.shared_expert_gate")
            if sg is not None and tens and getattr(block, "shared_expert", None) is not None:
                SH.load_swapped(sg, _typed_exact(sg, tens, f"{bp}.shared_expert_gate"))     # the host's values; the module stays, a peer never reads it
    except BaseException:
        for u in reversed(undo):
            u()
        raise
    return undo


def stage_stream(table: Any, device: Any, rt: Any = None) -> Any:
    """formhp-pf2b-stagestream-1123 (86): the stream of this card's stage (formhp_pf2b_lbpool.stage_wave) over the shared Marlin ring the card's
    buffer-swap loader maps (formhp_bufswap_peer: the SAME pinned bytes the host's form ring holds -- never a file read here), with the loader's record
    codec; the block is allocated NOW in the stage's pool (the lent rows: formhp_peer_rows.stage_pool) and is like the card's own arena blocks (the
    exact-scale sidecars only where those carry them). Raises by name without an attached ring."""
    from flliper.srt import formhp_peer_rows as PR
    from flliper.srt import formhp_pf2b_lbpool as LBP
    from flliper.srt.layers.moe import formhp_bufswap_peer as BP

    ld = BP.marlin_loader()
    if ld is None:
        raise RuntimeError("no shared Marlin ring attached on this card (formhp_bufswap_peer: FLLIPER_FORMHP_BUFFER_SWAP) -- the stage's stream has no source")
    lays = table.layers()
    like = ld.data.arenas.blocks[int(lays[0])] if lays else None
    side = isinstance(getattr(like, "gs13_f32", None), torch.Tensor)
    mode = getattr(getattr(rt, "experts", None), "mode", None)      # the card's own tier call's form (formhp_construct.MarlinTierExperts)

    def tier_fn(block: Any, h: torch.Tensor, slots: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        from flliper.srt.layers.moe.formhp_marlin_grouped import marlin_masked_moe

        return marlin_masked_moe(h, block, slots.to(torch.int32).contiguous(), w.to(torch.float32).contiguous(), mode=mode).to(torch.float32)

    fw = LBP.stage_wave(ld._ring_block.t, table, ld._codec, device, side=side, pool_ctx=PR.stage_pool, tier_fn=tier_fn)
    logger.info("%s STAGE STREAM card ring %d MiB (pinned=%d): %d experts of %d stage layer(s), block %d experts%s, records of %d B", MARK,
                int(ld._ring_block.nbytes) >> 20, int(getattr(ld._ring_block, "pinned", 0)), int(table.n), len(lays), int(table.block),
                " with exact-scale sidecars" if side else "", int(table.rec))
    return fw


def stage_shared(mlp: Any, h: torch.Tensor) -> Optional[torch.Tensor]:
    """The shared expert's share on a STAGE card: ``sigmoid(gate . h) * shared_expert(h)`` -- the model's own product (``_forward_shared_experts``), without its
    rank rule (the replicated shared expert of an uneven TP contributes on TP rank 0 only; a stage card is another rank and would add NOTHING)."""
    se = getattr(mlp, "shared_expert", None)
    if se is None:
        return None
    out = se(h)
    g = getattr(mlp, "shared_expert_gate", None)
    if g is not None:
        out = torch.sigmoid(g(h)) * out
    return out


def load_dense_by_path(model: torch.nn.Module, paths: Iterable[str], raw: Mapping[str, Mapping[str, torch.Tensor]]) -> int:
    """Copy the dense manifest's tensors (``raw`` = ``dense_weights``: module path -> name -> view) into the stage modules at ``paths`` of the
    worker's model (just materialized from their shells). formhp-pf2bswmm-1110: a site WITHOUT tensors of its own (the RadixAttention at
    <layer>.attn) has no manifest entry -- nothing to load; a module that has tensors and got none is a mismatch, named."""
    from flliper.srt import formhp_pf2b_shells as SH

    mods = dict(model.named_modules())
    n = 0
    for path in paths:
        mod = mods[path]
        if path not in raw:
            if any(True for _ in mod.parameters()) or any(True for _ in mod.buffers()):
                raise SH.StageWeightMismatch(f"the dense manifest names no tensor of {path!r}")
            continue
        SH.load_swapped(mod, _typed(mod, raw[path]))
        n += 1
    return n


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the windows of the opened pf2b regions (formhp_pf2b_boot) as this service needs them
# ---------------------------------------------------------------------------------------------------------------------------------------------


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the built episode
# ---------------------------------------------------------------------------------------------------------------------------------------------


#: (120) the wall ms of the current ARM's named steps on this card (the stage's build runs one at a time per process)
_ARM_MS: Dict[str, float] = {}


@dataclasses.dataclass
class StageBuild:
    order: Any
    passes: Any                                   # formhp_pf2b_passes.EpisodePasses
    workers: List[Any]                            # StageWorker per own segment, in layer order
    out_worker: Optional[Any] = None              # the worker of the plan's LAST segment when it is on this card (sends logit rows)
    sender: Optional[Any] = None                  # StageMoeSender (own segments' MoE)
    owner: Optional[Any] = None                   # OwnerService for the foreign stage senders
    ms: Any = None
    framed_to: Tuple[int, ...] = ()
    sender_layers: Dict[int, List[int]] = dataclasses.field(default_factory=dict)   # foreign sender -> its MoE layers in issue order
    host_layers: List[int] = dataclasses.field(default_factory=list)
    teardown: List[Callable[[], Any]] = dataclasses.field(default_factory=list)
    owner_count: Dict[int, int] = dataclasses.field(default_factory=dict)
    runner: Any = None                            # _RealStage (the real card), None = the simple worker loop (tests)
    wire: Any = None
    seg_ranges: List[Tuple[int, int]] = dataclasses.field(default_factory=list)
    stream_wave: Any = None                       # (86) formhp_pf2b_lbswap.FormWave of the experts this card lands itself (None: every expert a row)
    group_episode: bool = False                   # (91) the manifest carries a stream section (even an empty one): the episode's stage cards run in groups

    def release_waits(self) -> int:
        """formhp-pf2b-end2-1109 O2 (A12.7): free every queued wait of this stage so a thread stuck behind one ends -- receivers over
        ``DevOrderChain.release_pending(timeout_s=0)`` (the chains of the owner service and of the wire's receivers), the credit waits of the
        senders over ``FlagHandoffSender.release()``. Never waits, never raises; returns the number of words released."""
        n = 0
        chains: List[Any] = list((getattr(self.owner, "chains", None) or {}).values())
        senders: List[Any] = []
        framed: List[Any] = []
        for w in (self.wire, getattr(self.runner, "wire", None)):
            for obj in list((getattr(w, "cache", None) or {}).values()):
                if getattr(obj, "chain", None) is not None:
                    chains.append(obj.chain)
                    if callable(getattr(obj, "release_frame", None)):
                        framed.append(obj)
                elif hasattr(obj, "release"):
                    senders.append(obj)
        # formhp-pf2b-framerelease-1124 (167): FIRST the framed receivers' status words -- the receive kernel queued behind a wait must find
        # the frame failed before the wait's release lets it start (FlagHandoffReceiver.release_frame; Z1C73: 22 848 tiles re-read ~2 s each)
        for rc in framed:
            try:
                if rc.release_frame() is not None:
                    n += 1
            except Exception:  # noqa: BLE001 -- a release never raises
                pass
        for wk in self.workers:
            fn = getattr(wk, "release_waits", None)
            if callable(fn):
                try:
                    n += int(fn() or 0)
                except Exception:  # noqa: BLE001 -- a release never raises
                    pass
        for ch in chains:
            try:
                n += int(ch.release_pending(timeout_s=0) or 0)
            except Exception:  # noqa: BLE001
                pass
        for sd in senders:
            try:
                n += int(sd.release() or 0)
            except Exception:  # noqa: BLE001
                pass
            # formhp-pf2b-abortdown-1124 (148): ... and the ARRIVAL words of the links THIS card fills -- the card behind it queued takes for
            # blocks this card will never send. The host does that for the links IT fills (FlagHandoffSender.release_arrivals over
            # Wire.release_peers, R1); a stage card did not, and the card behind an aborting stage card stood in its take until the link's
            # deadline. Z1C59 (afd8dd7a03), a test abort before the pass's second piece, stages 5090 -> 3080b -> 3080a:
            # "PASS-ABORT card=3080b ... the stage threads' waits were released 7 more time(s) until they ended (alive now: 0)", but
            # "card=3080a ... released 192 more time(s) until they ended (alive now: 1)", "STOP card=3080a ... stuck=1 stop=withheld" --
            # py-spy --native 3 s and 20 s after the abort (tmp/dump_z1c59_1a_tp1_nativ.txt / 1b): its stage thread in
            # cudaStreamSynchronize <- _local_scalar_dense_cuda <- bad_rows (formhp_pf2b_meta.py:469) <- _finite_begin <- _block: the read
            # of its first block's input, behind a take whose arrival 3080b never posts; the card's own release of that wait (the word's
            # wanted value, 192 times) did not end it. The host: "the put-back ... waited 10001 ms for the STOP ... missing=[1, 2]",
            # "FORWARD-HANG ... 30.0s", the server gone. The value is the host's (0x7FFFFFF0: words only rise; a framed slot fails its round
            # check by name, the results of an ended pass are discarded).
            ra = getattr(sd, "release_arrivals", None)
            if callable(ra):
                try:
                    n += len(ra() or ())
                except Exception:  # noqa: BLE001 -- a release never raises
                    pass
        return n

    def landing_pending(self) -> bool:
        """formhp-pf2b-landabort-1128 (309): a stage of this build still takes its episode payload off a lane (a V100 stage's weight landing,
        formhp_pf2b_compute_1cat.OneCatRunner.start_bulk_landing) -- no pass of the episode can have run. Never raises."""
        for obj in [self.runner] + list(self.workers):
            fn = getattr(obj, "landing_pending", None)
            if callable(fn):
                try:
                    if fn():
                        return True
                except Exception:  # noqa: BLE001 -- an instrument of the close: no answer = nothing pending
                    pass
        return False

    def abort_waits(self) -> int:
        """formhp-pf2b-abortclose-1126 (283): the waits of a stage that keeps its OWN (a V100 stage: device kernels gated by an abort word,
        formhp_pf2b_compute_1cat.CudaOps) are ended -- :meth:`release_waits` frees the words of the links' objects and does not reach them.
        Only for an episode that ended INSIDE a pass (the caller decides): an aborted stage writes nothing more. -> stages asked. Never raises."""
        n = 0
        for obj in [self.runner] + list(self.workers):
            fn = getattr(obj, "abort_waits", None)
            if callable(fn):
                try:
                    n += int(fn() or 0)
                except Exception:  # noqa: BLE001 -- a release never raises
                    pass
        return n

    def release(self) -> List[str]:
        errs = []
        for fn in reversed(self.teardown):
            try:
                fn()
            except Exception as exc:  # noqa: BLE001 -- every step runs; the line names what failed
                errs.append(f"{type(exc).__name__}: {str(exc)[:120]}")
        self.teardown.clear()
        return errs


def _layers_of(order: Any, rank: int) -> List[int]:
    return [l for s in order.segments if s.card_rank == int(rank) for l in range(s.l0, s.l1)]


def _nack(step: str, exc: BaseException) -> str:
    return f"{MARK} ARM step {step}: {type(exc).__name__}: {str(exc)[:200]}"


class _ArmRefused(RuntimeError):
    pass


def _family(hf_config: Any, L: int) -> List[bool]:
    """layer l is QSA (full attention) -- the config's layer types, else every 4th (formhp_pf2b_regions' default)."""
    lt = getattr(hf_config, "layer_types", None)
    if lt and len(lt) >= L:
        return [str(t).lower() in ("full_attention", "attention", "qsa", "self_attn") for t in lt[:L]]
    return [(l % 4) == 3 for l in range(L)]


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the stage's OWN request / token / GDN-state pools (a Form B worker has no mamba pool and a 0-head KV pool -- follow-up 4, main builder 09.11.)
# ---------------------------------------------------------------------------------------------------------------------------------------------


class BumpTokenAllocator:
    """Token slots of the stage's KV rows [1, tokens) (slot 0 = padding, as the stock allocator): contiguous runs, freed runs re-used. The
    stage's KV buffers (StagePools, ``tokens`` rows) are indexed by exactly these slots -- never by the worker's own allocator."""

    def __init__(self, tokens: int, page_size: int = 1, device: Any = "cpu"):
        self.tokens, self.page_size, self.device = int(tokens), max(1, int(page_size)), device
        self.free_runs: List[Tuple[int, int]] = [(1, self.tokens)]
        #: formhp-pf2b-layerbound-1121 (32): id(tensor) -> (weak ref, first slot, end) of every run handed out -- the run is known HERE, on the host side
        self._runs: Dict[int, Tuple[Any, int, int]] = {}

    def alloc(self, n: int) -> Optional[torch.Tensor]:
        n = int(n)
        for i, (a, z) in enumerate(self.free_runs):
            if z - a >= n:
                self.free_runs[i] = (a + n, z)
                t = torch.arange(a, a + n, dtype=torch.int64, device=self.device)
                self._runs[id(t)] = (weakref.ref(t), a, a + n)
                return t
        return None

    def run_of(self, locs: Any) -> Optional[Tuple[int, int]]:
        """(first slot, end) of a run THIS allocator handed out, without reading the device; None for a tensor it does not know."""
        rec = self._runs.get(id(locs))
        return (rec[1], rec[2]) if rec is not None and rec[0]() is locs else None

    def free(self, locs: torch.Tensor) -> None:
        if locs is None or locs.numel() == 0:
            return
        # (32) device Z1B55, rank 1 (py-spy): the END's close thread stood in ``int(locs.min())`` -- a device read on the DEFAULT stream, the one
        # the card's round loop queues its flag waits on (no deadline): the close waited for the next round, the host waited for the close. The run is
        # known without the card; a tensor of another origin keeps the read.
        run = self.run_of(locs)
        self._runs.pop(id(locs), None)
        a, z = run if run is not None else (int(locs.min()), int(locs.max()) + 1)
        self.free_runs.append((a, z))
        self.free_runs.sort()
        merged: List[Tuple[int, int]] = []
        for x, y in self.free_runs:
            if merged and x <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], y))
            else:
                merged.append((x, y))
        self.free_runs = merged

    def available_size(self) -> int:
        return sum(z - a for a, z in self.free_runs)

    # formhp-pf2b-layerbound-1121 (device Z1B41, both 3080s: "ARM step stage runner: AttributeError: 'BumpTokenAllocator' object has no attribute
    # 'get_kvcache'"): the attention backend of the stage runner asks its allocator for the KV pool and its size, as it asks the stock allocator
    # (layers/attention/flashinfer_backend.py). The pool stays the WORKER's (stage_runner binds it; StagePools' hooks route the stage layers).
    kvcache: Any = None

    def get_kvcache(self) -> Any:
        return self.kvcache

    @property
    def size(self) -> int:
        return int(self.tokens)


class StageStatePool:
    """A MambaPool-shaped GDN state pool of the stage built WITHOUT a template (the host geometry's state fields; ``n_layers`` dense layers x
    ``slots`` request slots): ``mamba_cache`` = MambaPool.State(conv=[...], temporal=...), ``mamba2_layer_cache(j)``, ``clear_slots``."""

    def __init__(self, geo: Any, n_layers: int, slots: int, *, alloc: Callable[[Tuple[int, ...], torch.dtype], torch.Tensor]):
        try:
            from flliper.srt.mem_cache.memory_pool import MambaPool

            State = MambaPool.State
        except Exception:  # noqa: BLE001 -- tests without the pool module: a stand-in with the same two fields
            State = None
        f = {name: (tuple(shape), dt) for name, shape, dt in geo.state_fields}
        if "conv" not in f or "temporal" not in f:
            raise ValueError(f"PF2B-STAGE: the host geometry carries no GDN state fields ({sorted(f)})")
        n, R = max(1, int(n_layers)), int(slots)
        conv = [alloc((n, R) + f["conv"][0], f["conv"][1])]
        temporal = alloc((n, R) + f["temporal"][0], f["temporal"][1])
        self.mamba_cache = State(conv=conv, temporal=temporal) if State is not None else types.SimpleNamespace(conv=conv, temporal=temporal)
        self.size = R

    def mamba2_layer_cache(self, j: int):
        mc = self.mamba_cache
        if hasattr(mc, "at_layer_idx"):
            return mc.at_layer_idx(int(j))
        return types.SimpleNamespace(conv=[c[int(j)] for c in mc.conv], temporal=mc.temporal[int(j)])

    def clear_slots(self, idx: torch.Tensor) -> None:
        for t in list(self.mamba_cache.conv) + [self.mamba_cache.temporal]:
            t[:, idx.to(t.device).long()] = 0


class StageReqPool:
    """The stage's request pool: ``req_to_token`` [slots, max_ctx], alloc / free of request rows, the mamba index = the row (identity), the GDN
    state of the stage layers through :class:`StageStatePool` (layer id -> dense index). What RunnerSlots, the GDN / QSA backends and the
    write-back read of a HybridReqToTokenPool -- self-contained, nothing of the worker's pools."""

    def __init__(self, slots: int, max_ctx: int, *, device: Any, state: Optional[StageStatePool] = None,
                 state_dense: Optional[Mapping[int, int]] = None):
        self.size, self.max_context_len, self.device = int(slots), int(max_ctx), device
        self.req_to_token = torch.zeros((self.size, self.max_context_len), dtype=torch.int32, device=device)
        self.req_index_to_mamba_index_mapping = torch.arange(self.size, dtype=torch.int64, device=device)
        self.mamba_pool = state
        self.state_dense = dict(state_dense or {})
        self.free_rows = list(range(1, self.size))          # row 0 = padding
        self._p_layer_split_state = None

    def alloc(self, reqs: Sequence[Any]) -> Optional[List[int]]:
        if len(reqs) > len(self.free_rows):
            return None
        out = []
        for r in reqs:
            row = self.free_rows.pop(0)
            r.req_pool_idx = row
            out.append(row)
        return out

    def free(self, req: Any) -> None:
        row = int(getattr(req, "req_pool_idx", req))
        if row not in self.free_rows:
            self.free_rows.append(row)

    def get_mamba_indices(self, req_indices: torch.Tensor) -> torch.Tensor:
        return self.req_index_to_mamba_index_mapping[req_indices.long()]

    def translate_mamba_indices(self, idx: torch.Tensor) -> torch.Tensor:
        return idx

    def mamba2_layer_cache(self, layer_id: int):
        if self.mamba_pool is None or int(layer_id) not in self.state_dense:
            raise KeyError(f"PF2B-STAGE: layer {layer_id} has no GDN state on this stage (stage layers {sorted(self.state_dense)})")
        return self.mamba_pool.mamba2_layer_cache(self.state_dense[int(layer_id)])


def int8_shim(shim: Any, kv_geometry: Any) -> Any:
    """The stage's K/V shim in the HOST's cell format int8_g64 (formhp_kvint8): the Form B worker's full KV pool is the plain MHA pool
    (model_runner_kv_cache_mixin: ``_kvi8 = pool_plan(...)`` only ``if not _is_fa_worker()``), so the copied shim would store bf16 K/V into
    the uint8 rows. Re-classed to formhp_kvint8's MHATokenToKVPoolInt8 (its writer packs, the readers dequantise) with the host geometry."""
    from flliper.srt import formhp_kvint8 as K8

    shim.__class__ = K8._pool_class()
    shim.kv_int8_geometry = kv_geometry
    shim.head_num = 1
    shim.head_dim = int(kv_geometry.row_bytes)
    shim.dtype = torch.uint8
    if hasattr(shim, "store_dtype"):
        shim.store_dtype = torch.uint8
    return shim


def own_state_pools(base_cls: Any, kv_geometry: Any = None) -> Any:
    """StagePools whose K/V shim is re-classed to the host's int8_g64 cell (:func:`int8_shim`, when the host geometry is uint8 and
    ``kv_geometry`` is given), whose GDN state is built from the host geometry when the worker's req pool has no mamba template (a Form B worker), and
    which routes the state through a :class:`StageReqPool` (its ``state_shim`` / ``state_dense`` give StagePools.state_of / writeback the
    same buffers)."""

    class _OwnStatePools(base_cls):
        def _kv(self, kv_pool: Any) -> Any:
            shim = super()._kv(kv_pool)
            if kv_geometry is not None and self.geo.kv_dtype == torch.uint8:
                shim = int8_shim(shim, kv_geometry)
            return shim

        def _state(self, req_pool: Any) -> Any:
            mp = getattr(req_pool, "mamba_pool", None)
            if mp is not None and getattr(mp, "mamba_cache", None) is not None and not isinstance(mp, StageStatePool):
                return super()._state(req_pool)
            st = StageStatePool(self.geo, len(self.gdn), max(1, self.requests) + 2, alloc=self.alloc)
            if isinstance(req_pool, StageReqPool):
                req_pool.mamba_pool = st
                req_pool.state_dense = dict(self.state_dense)
            return st

    return _OwnStatePools


#: CREDIT BANDS (K2, binding for A, B and V100 -- Fortsetzer 09.11.): 4 bands x 16 (formhp_pf2b_boot.CREDIT_BLOCKS 64, li < 16): the credit
#: index of a link = its band + li. The same values as formhp_pf2b_exec (HAND_BAND / KV_BAND / AUX_BAND / STATE_BAND; the test compares).
BAND_WIDTH = 16
HAND_BAND = 0
KV_BAND = 16
AUX_BAND = 32
STATE_BAND = 48
BANDS = {"hand": HAND_BAND, "kv": KV_BAND, "aux": AUX_BAND, "state": STATE_BAND}
AUX_KIND = "aux"


def credit_index(kind: str, li: int) -> int:
    """The credit block of link ``(kind, li)``: hand = li, kv = 16 + li, aux = 32 + li, state (in and out) = 48 + li; li < 16."""
    if kind not in BANDS:
        raise ValueError(f"{MARK}: no credit band for link kind {kind!r}")
    if not 0 <= int(li) < BAND_WIDTH:
        raise ValueError(f"{MARK}: link index {li} outside 0..{BAND_WIDTH - 1} (credit band width)")
    return BANDS[kind] + int(li)


def send_clock_text(send_marks: Any, relay_marks: Any) -> str:
    """formhp-pf2b-sendclock-1128 (303): the FRAME line's part about a framed PUT (three events a put on the sender's stream, queued BEHIND the put's credit wait: reached,
    payload through, arrive word through) and about the receiver's copy out of the relay block (two events). '' without marks. Host reads of
    finished events only (an event that is not through is left out); never raises."""
    out = ""
    try:
        sm = [m for m in (send_marks or ()) if len(m) == 3 and all(e.query() for e in m)]
        if sm:
            pay = [float(m[0].elapsed_time(m[1])) for m in sm]
            arr = [float(m[1].elapsed_time(m[2])) for m in sm]
            out += (f" send_ms a put: payload (frame + copy, behind the credit wait) mean {sum(pay) / len(pay):.1f} max {max(pay):.1f} | arrive word "
                    f"mean {sum(arr) / len(arr):.1f} max {max(arr):.1f} (n={len(sm)}; this card's stream, formhp-pf2b-sendclock-1128)")
        rm = [m for m in (relay_marks or ()) if len(m) == 2 and m[0].query() and m[1].query()]
        if rm:
            cp = [float(m[0].elapsed_time(m[1])) for m in rm]
            out += f" relay_copy_ms a hand-off: mean {sum(cp) / len(cp):.1f} max {max(cp):.1f} (n={len(rm)}; out of the pinned host block)"
    except Exception:  # noqa: BLE001 -- an instrument
        pass
    return out


class StageWire:
    """The stage card's links of one episode -- the MIRROR of formhp_pf2b_exec.Wire (one wire format for host, 3080, V100): routes of the
    episode's region plan over the PADDED chain (exec.link_segments, K1), credits ``formhp_pf2b_boot.credit_route_of(src, dst, index, W)``
    with index = :func:`credit_index` (K2: hand li, kv 16 + li, aux 32 + li, state 48 + li), layouts hand = HandoffLayout(W, depth, framed),
    byte links = exec.byte_layout(route.nbytes, depth 2, framed), salts exec._salt(li, writer), one use counter per (kind, li, side)."""

    def __init__(self, order: Any, rp: Any, bw: Any, *, rank: int, tp_world: int, device: Any = None, timeout_s: float = 30.0,
                 credit_of: Optional[Callable[[int, int, int, int], Any]] = None, chain_factory: Optional[Callable[[str], Any]] = None):
        self.order, self.rp, self.bw, self.me, self.W, self.dev = order, rp, bw, int(rank), int(tp_world), device
        from flliper.srt import formhp_pf2b_lbpool as _lbp

        self.timeout_s = _lbp.timeout_s(_lbp.LINK_TIMEOUT_ENV, float(timeout_s))
        if credit_of is None:
            from flliper.srt import formhp_pf2b_boot as _bt

            credit_of = _bt.credit_route_of
        self.credit_of = credit_of
        self.chain_factory = chain_factory or self._chain
        self.cache: Dict[Tuple[str, int, str], Any] = {}
        self.use: Dict[Tuple[str, int, str], int] = {}

    def _chain(self, name: str) -> Any:
        from flliper.srt import formhp_devorder as DO

        ch = DO.DevOrderChain(device=self.dev if getattr(self.dev, "type", None) == "cuda" else None, mode="auto", timeout_s=self.timeout_s,
                              name=name)
        ch.begin()
        return ch

    @staticmethod
    def credit_index(kind: str, li: int) -> int:
        return credit_index(kind, li)

    def layout(self, kind: str, rt: Any):
        from flliper.srt import formhp_pf2b_exec as EX
        from flliper.srt.formhp_pf2b_program import HandoffLayout

        if kind == "hand":
            return HandoffLayout(width=int(self.order.width), depth=int(self.order.depth), framed=bool(rt.framed))
        return EX.byte_layout(int(rt.nbytes), depth=int(getattr(rt, "depth", 2) or 2), framed=bool(rt.framed))      # (255) a kv route carries its depth

    def next_use(self, kind: str, li: int, side: str, n: int = 1) -> int:
        k = (kind, int(li), side)
        u = self.use.get(k, 0)
        self.use[k] = u + int(n)
        return u

    def sender(self, kind: str, li: int, dst: int, *, stream: Any = None) -> Any:
        key = (kind, int(li), "s")
        snd = self.cache.get(key)
        if snd is None:
            from flliper.srt import formhp_pf2b_exec as EX
            from flliper.srt.formhp_pf2b_link import FlagHandoffSender

            rt = self.rp.route(kind, self.me, int(dst), int(li))
            cr = self.credit_of(self.me, int(dst), self.credit_index(kind, li), self.W)
            snd = FlagHandoffSender(self.layout(kind, rt), self.bw.view(rt, "src"), self.bw.view(cr, "dst"), stream=stream,
                                    timeout_s=self.timeout_s, frame_salt=EX._link_salt(kind, li, self.me), episode=int(getattr(self.order, "episode", 0)),
                                    frame_stats=_fstats(f"{kind}{li} {self.me}->{dst}", self.dev) if rt.framed else None)
            if snd.frame_stats is not None and kind == "hand" and _devclock_on():
                try:
                    snd.frame_stats.send_marks = []     # (303) the framed put is timed on this card's stream (formhp_pf2b_link.put)
                except Exception:  # noqa: BLE001 -- an instrument
                    pass
            if kind == "hand" and rt.framed and _card_of_rank(int(dst)).startswith("v100") and not _card_of_rank(int(self.me)).startswith("v100"):
                # into a V100: framed here, one copy of this card's engine into its memory. formhp-pf2b-v100relay-1128 (301), only with the relay's
                # switch on: through the edge's block of pinned host memory once both ends were ready in an earlier episode (formhp_pf2b_relay.edge:
                # the same answer on the V100's end)
                from flliper.srt import formhp_pf2b_relay as _rl

                snd.local = True
                try:
                    snd.relay = _rl.edge("hand", int(self.me), int(dst), int(li), int(rt.nbytes), "src",
                                         int(getattr(self.order, "episode", 0)))
                except _rl.RelayBroken as exc:
                    raise StageServiceError(str(exc)) from None
            if kind == "hand":
                from flliper.srt.formhp_pf2b_relay import say_way

                say_way(self.me, int(dst), getattr(snd, "relay", None))
            self.cache[key] = snd
        return snd

    def receiver(self, kind: str, li: int, src: int) -> Any:
        key = (kind, int(li), "r")
        rcv = self.cache.get(key)
        if rcv is None:
            from flliper.srt import formhp_pf2b_exec as EX
            from flliper.srt.formhp_pf2b_link import FlagHandoffReceiver

            rt = self.rp.route(kind, int(src), self.me, int(li))
            cr = self.credit_of(int(src), self.me, self.credit_index(kind, li), self.W)
            rcv = FlagHandoffReceiver(self.layout(kind, rt), self.bw.view(rt, "dst"), self.bw.view(cr, "src"),
                                      self.chain_factory(f"pf2b-stage{self.me}<-{src}:{kind}{li}"), frame_salt=EX._link_salt(kind, li, src),
                                      episode=int(getattr(self.order, "episode", 0)),
                                      frame_stats=_fstats(f"{kind}{li} {src}->{self.me}", self.dev) if rt.framed else None)
            if kind == "hand" and rt.framed and _card_of_rank(int(src)).startswith("v100") and not _card_of_rank(int(self.me)).startswith("v100"):
                # formhp-pf2b-v100relay-1128 (300): a V100 sends this hand-off through the edge's block of pinned host memory once both ends
                # were ready in an earlier episode (formhp_pf2b_relay.edge: the same answer on the V100's end); None = the mapped slot
                from flliper.srt import formhp_pf2b_relay as _rl

                try:
                    rcv.relay = _rl.edge("hand", int(src), int(self.me), int(li), int(rt.nbytes), "dst",
                                         int(getattr(self.order, "episode", 0)))
                except _rl.RelayBroken as exc:
                    raise StageServiceError(str(exc)) from None
            if rcv.frame_stats is not None and kind == "hand" and _devclock_on():
                try:
                    rcv.frame_stats.marks = []          # (210) the hand link's receive kernel is timed (formhp_pf2b_link.land_framed)
                    rcv.frame_stats.relay_marks = []    # (303) and the copy out of the relay block in front of it
                except Exception:  # noqa: BLE001 -- an instrument
                    pass
            self.cache[key] = rcv
        return rcv

    def open_waits(self) -> List[str]:
        """formhp-pf2b-leftover-1122 (42): the credit waits this card's senders queued and the receiver has NOT answered -- ``kind li: slot credit at <word>,
        waited for <use>``. A stream parked behind such a wait never finishes, and a payload recorded on it (formhp_pf2b_stagesvc._send_bytes:
        ``buf.record_stream``) is never freed: the block stays live in the stage pool with no Python tensor to it. Host reads (the stage is over)."""
        out: List[str] = []
        for (kind, li, way), x in sorted(self.cache.items(), key=lambda kv: str(kv[0])):
            if way != "s":
                continue
            for _addr, (cw, want) in list(getattr(x, "_waits", {}).items()):
                try:
                    cur = int(cw.view) & 0xFFFFFFFF
                except Exception as exc:  # noqa: BLE001 -- an instrument
                    out.append(f"{kind}{li}: unreadable ({type(exc).__name__})")
                    continue
                if ((cur - int(want)) & 0xFFFFFFFF) >= 0x80000000:      # the word is OLDER than the use waited for
                    out.append(f"{kind}{li}: credit at {cur}, waited for {int(want)}")
        return out

    def frame_lines(self, card: str = "", episode: Any = None) -> List[str]:
        """formhp-pf2b-framerecv-1125 (210): what the FRAMED links of this card did in the episode, one line a link -- the tiles taken, how
        many failed their first read (``trailer_bad``) and went through the re-read path (``reread``: barlink's frRecvTile, cache-bypassing
        loads one tile a warp), and for a hand link's receiver the receive kernel's own stream time a hand-off.

        Z1D14 (9b3c4621ba), five cards, the device clock of (205): "card=3080a episode=3 ... waited for its input 241.8 | computed 230.0"
        with the sender's frame built directly AND "270.3 | 231.0" with the frame built locally and copied ((207): K2 42.5 / 43.1 s, K3
        43.6 / 42.8 s) -- the SEND is not what the 3080 waits for. With three cards (no framed link) the same card waited for the 5090
        only. What the wait holds is not said by any line: the arrival, or the receive of a frame whose tiles are re-read. Host reads
        (the stage is over); never raises."""
        out: List[str] = []
        for (kind, li, way), x in sorted(self.cache.items(), key=lambda kv: str(kv[0])):
            st = getattr(x, "frame_stats", None)
            if st is None:
                continue
            try:
                chk = getattr(st, "check", None)
                if chk is not None:
                    chk()
                c = dict(st.c)
                txt = (f"{MARK} FRAME card={card} episode={episode} link={kind}{li}/{way} ({getattr(st, 'link', '-')}) handoffs={c.get('handoffs', 0)} "
                       f"fences={c.get('fences', 0)} tiles={c.get('tiles', 0)} trailer_bad={c.get('trailer_bad', 0)} reread={c.get('reread', 0)} "
                       f"final_bad={c.get('final_bad', 0)}")
                marks = [m for m in (getattr(st, "marks", None) or ()) if m[0].query() and m[1].query()]
                if marks:
                    ms = [float(m[0].elapsed_time(m[1])) for m in marks]
                    txt += (f" recv_kernel_ms a hand-off: mean {sum(ms) / len(ms):.1f} max {max(ms):.1f} (n={len(ms)}; the stream's time "
                            f"from the receive kernel's launch to its end, the arrival wait before it not in it)")
                txt += send_clock_text(getattr(st, "send_marks", None), getattr(st, "relay_marks", None))      # (303)
                out.append(txt + " (formhp-pf2b-framerecv-1125)")
            except Exception as exc:  # noqa: BLE001 -- an instrument
                out.append(f"{MARK} FRAME card={card} episode={episode} link={kind}{li}/{way}: not read ({type(exc).__name__}: {str(exc)[:100]})")
        return out

    def frame_bad(self) -> int:
        n = 0
        for x in self.cache.values():
            st = getattr(x, "frame_stats", None)
            if st is None:
                continue
            chk = getattr(st, "check", None)
            if chk is not None:
                chk()
            n += int(st.c.get("final_bad", 0))
        return n


@dataclasses.dataclass
class _Seg:
    si: int                 # index in the order
    li: int                 # route index over the padded chain
    l0: int
    l1: int
    src: int                # rank feeding it (the host for the input link)
    dst: int                # rank it feeds (the host for the output link)
    attn: List[int]
    gdn: List[int]
    aux: List[int]
    first: bool             # the chain's first segment: its input is the embedding (hidden columns) from the host
    last: bool              # the chain's last segment: only its logit rows go to the host


#: formhp-pf2b-sidegate-1125 (228): blocks whose HOME sends (KV_OUT / the DFLASH rows, on the side stream) may stand uncollected before the
#: stage's thread waits with its next block. "auto" (default) = what the host lets run behind its hand-overs + 1 (formhp_pf2b_exec
#: .collect_behind_for: stage cards - 1) -- the blocks (214) books (formhp_pf2b_lbswap.chain_work_mib); a number = that many; 0 = no gate.
SIDE_BEHIND_ENV = "FLLIPER_FORMHP_PF2B_STAGE_SIDE_BEHIND"


def side_behind_max(order: Any) -> int:
    raw = str(os.environ.get(SIDE_BEHIND_ENV, "auto") or "auto").strip().lower()
    if raw.lstrip("-").isdigit():
        return max(0, int(raw))
    try:
        from flliper.srt import formhp_pf2b_exec as _EX

        cards = {c for c, _a, _b in order.plan_segments() if c != _EX.HOST}
        return int(_EX.collect_behind_for(len(cards))) + 1
    except Exception:  # noqa: BLE001 -- the chain unreadable: the order of before the chain's depth (one block behind) + 1
        return 2


class SideGate:
    """formhp-pf2b-sidegate-1125 (228): the stage's thread never runs further ahead of the host's COLLECT than the plan books.

    What a block sends home (KV_OUT, the DFLASH rows) is put on the side stream and its buffers stay live in the stage pool until the host
    collected the block (``_send_bytes``: ``record_stream``; (214) books them per block behind). Nothing held the stage's THREAD: takes,
    layers and puts are queued, the thread goes on to the next block and allocates its buffers at once -- as many blocks ahead as the pass
    has. The only brake was the allocator's own (a failed cudaMalloc waits for the pending events), and it is no brake where the freed blocks
    are parts of a segment: torch retries cudaMalloc, not its pool.

    RECURRING (third time): Z1D18 "VRAMLEDGER OOM rank=2 ... tried 162 MiB with 3 MiB free" (ran on; (214) booked two blocks more),
    Z1D25 "tried 642 MiB with 401 MiB free" (ran on), Z1D31 (c5a23000d2), 206k, third pass of the episode: BOTH 3080
    stages "tried 24 MiB with 3 MiB free", "OOM-POOLS ... graph[0.19]=2200/434+1614p free 150 ... by formhp_peer_rows.py:1538 stage_pool"
    -- 1614 MiB of the 2200 MiB stage pool freed-but-pending (ten blocks' home sends at 162 MiB), OutOfMemoryError out of the GDN kernel,
    "Scheduler hit an exception" on both ranks, the server gone. Not a missing booking of a need: a number of blocks nobody bounded.

    The gate: one event on the side stream behind every block's home sends; before a block the thread waits until at most ``limit - 1``
    are outstanding. No deadlock: the host collects block k once it has put block k + behind, and a stage that holds ``behind + 1`` blocks
    has taken every block the host must put for that. The wait polls (the END's checkpoint stays live) and ends by name after the link's
    deadline."""

    def __init__(self, limit: int, make_event: Callable[[], Any], *, should_stop: Optional[Callable[[], bool]] = None, timeout_s: float = 30.0,
                 sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.perf_counter):
        self.limit, self.make_event, self.should_stop, self.timeout_s = int(limit), make_event, should_stop, float(timeout_s)
        self._sleep, self._clock = sleep, clock
        self.q: Deque[Any] = collections.deque()
        self.waits, self.wait_ms, self.peak = 0, 0.0, 0

    def _done(self, ev: Any) -> bool:
        try:
            return bool(ev.query())
        except Exception:  # noqa: BLE001 -- an event that cannot be read holds nobody
            return True

    def before(self, keep: Optional[int] = None) -> float:
        """Before a block (``keep`` = how many may stay outstanding; default ``limit - 1``). -> ms waited."""
        if self.limit <= 0:
            return 0.0
        keep = max(0, self.limit - 1 if keep is None else int(keep))
        while self.q and self._done(self.q[0]):
            self.q.popleft()
        if len(self.q) <= keep:
            return 0.0
        t0 = self._clock()
        while len(self.q) > keep:
            ev = self.q[0]
            while not self._done(ev):
                if self.should_stop is not None and self.should_stop():
                    raise _PassEnded(f"{MARK}: the host ended the episode (while this card waited for its home sends to be collected)")
                if self._clock() - t0 > self.timeout_s:
                    raise StageServiceError(f"{MARK}: {len(self.q)} block(s)' home sends (KV_OUT / aux) not collected by the host within "
                                            f"{self.timeout_s:.0f} s -- the stage does not compute further ahead ({SIDE_BEHIND_ENV}={self.limit})")
                self._sleep(0.0002)
            self.q.popleft()
        ms = (self._clock() - t0) * 1e3
        self.waits += 1
        self.wait_ms += ms
        return ms

    def after(self) -> None:
        """Behind a block's home sends."""
        if self.limit <= 0:
            return
        ev = self.make_event()
        if ev is not None:
            self.q.append(ev)
            self.peak = max(self.peak, len(self.q))


def _rope_kw(stage: Any) -> Dict[str, int]:
    """formhp-pf2b-yarnstage-1129 (403): ``run_stage``'s extra argument of a staged-YaRN stage >= 2 (the stage's ``rope_off``, set at the ARM); {} for
    stage 1 and for a stage object that states none -- the call of before, argument for argument."""
    off = int(getattr(stage, "rope_off", 0) or 0)
    return {"rope_offset": off} if off else {}


class _RealStage:
    """The stage card's part of one stage pass in the wire format of formhp_pf2b_exec (see its WIRE section)."""

    #: R1: ``() -> bool`` set by the service per pass (WorkerStageService._end_seen); None = no checkpoint
    should_stop: Any = None
    rope_off: int = 0      # (403) the episode's staged-YaRN row offset, set at the ARM (0 = stage 1: the positions of before)

    def __init__(self, b: StageBuild, segs: List[_Seg], wire: StageWire, pools: Any, slots: Any, metas: Dict[int, Any], srun: Any, lm: Any,
                 *, hc_cols: int, hidden: int, dtype: torch.dtype, ratio: int, device: Any, aux_on: bool):
        self.b, self.segs, self.wire, self.pools, self.slots, self.metas = b, segs, wire, pools, slots, metas
        self.srun, self.lm, self.hc_cols, self.hidden, self.dtype, self.ratio, self.dev = srun, lm, int(hc_cols), int(hidden), dtype, int(ratio), device
        self.aux_on = bool(aux_on)
        self.seen: Dict[int, int] = {}
        self.clock = {"wait_ms": 0.0, "compute_ms": 0.0, "send_ms": 0.0, "kv_out": 0, "state_out": 0, "state_in": 0, "aux_out": 0}
        # (205) the device clock: per block the four marks of :meth:`_dc_mark`; the host thread's ms inside the three puts
        self._dc: List[List[Any]] = []
        self._dc_py = {"hand": 0.0, "kv": 0.0, "aux": 0.0}
        # (33) the finite probe: segments already probed in this episode; card / episode for its line (set by the build)
        self._finite_done: set = set()
        self.card, self.episode = "", -1

    # -- pools of the stage ------------------------------------------------------------------------------------------------------------
    def _qsa_ck(self, l: int):
        q = getattr(self.pools, "qsa_shim", None)
        return None if q is None else q.qsa_compressed_k_buffer_pool[self.pools.kv_dense[int(l)]]

    def _qsa_ks(self, l: int):
        q = getattr(self.pools, "qsa_shim", None)
        return None if q is None else q.qsa_key_state_buffer_pool[self.pools.kv_dense[int(l)]]

    def _ks_depth(self) -> int:
        return int(getattr(getattr(self.pools, "geo", None), "qsa_ks_rows_per_req", 0) or self.ratio or 1)

    def _has_qsa(self) -> bool:
        return getattr(self.pools, "qsa_shim", None) is not None and self.ratio > 0

    def _locs(self, o: int, pos0: int, n: int) -> torch.Tensor:
        return torch.as_tensor(self.slots.loc_of(o, pos0, n), dtype=torch.int64, device=self.dev)

    # -- (33) the finite probe of the first micro-batch -----------------------------------------------------------------------------------
    def _finite_begin(self, sg: Any, blk: Any, x: torch.Tensor) -> Optional[Dict[str, Any]]:
        """Device Z1B54 / Z1B55: the nan-guard on both stage cards, from the first micro-batch on -- 'MoE INPUT already non-finite in 2048 rows' at the
        stage's FIRST layer, nothing on the host. Which of the four things the layer takes is not finite: the stream that came over the link, the
        weights the dense swap loaded, the state STATE_IN wrote, or a step of the layer itself. Once per segment and episode. Never raises."""
        try:
            from flliper.srt import formhp_pf2b_meta as MT

            if not MT.finite_probe_on() or sg.si in self._finite_done:
                return None
            self._finite_done.add(sg.si)
            out: Dict[str, Any] = {"input": f"{MT.bad_rows(x)} {str(x.dtype).replace('torch.', '')}{tuple(x.shape)}"}
            named = []
            for l in range(int(sg.l0), int(sg.l1)):
                lay = self.lm.layers[l]
                for n, t in list(lay.named_parameters()) + list(lay.named_buffers()):
                    if finite_probe_skips(n):
                        continue                               # the card's own expert rows / a derivable RoPE table: not the dense swap's
                    named.append((f"{l}.{n}", t))
            out["weights"] = MT.bad_tensors(named)
            st = []
            for o in {int(s.req) for s in blk.segs if int(s.req) >= 0}:
                sidx = self._state_idx(o)
                for l in sg.gdn:
                    for j, t in enumerate(self.pools.state_of(l)):
                        f = MT.finite(t.index_select(0, sidx.to(t.device)))
                        if f is False:
                            st.append(f"{l}.{j}")
            out["state"] = st
            return out
        except Exception as exc:  # noqa: BLE001 -- an instrument
            logger.warning("%s card=%s FINITE probe not taken (%s: %s)", MARK, self.card, type(exc).__name__, str(exc)[:160])
            return None

    # -- (265) the number probe: what this card computed for a block, as a few numbers a row -------------------------------------------------
    def _fprint_begin(self, sg: Any, blk: Any, x: torch.Tensor) -> Optional[Dict[str, Any]]:
        """The block's input rows (row 0 and the middle row) as sketches, and a note that takes row 0 of every step's result of the segment's FIRST
        layer (formhp_pf2b_meta.FPRINT_STEP_NAMES; ``layer_trace`` hands them over). None = this block is not probed. Never raises."""
        try:
            from flliper.srt import formhp_pf2b_meta as MT

            rows = int(x.shape[0])
            pos0 = min([int(s_.pos0) for s_ in blk.segs if int(s_.req) >= 0] or [-1])
            if getattr(self.lm, "layers", None) is None or not MT.fprint_due(getattr(blk, "seq", -1), pos0, rows):
                return None
            words = [MT.fprint_word("x0", MT.fprint_row(x[0])), MT.fprint_word("xm", MT.fprint_row(x[rows // 2]))]
            l0 = int(sg.l0)

            def note(name: str, r: Any) -> None:
                t = MT.fprint_first(r)
                nm = MT.FPRINT_STEP_NAMES.get(name)
                if t is None or not nm:
                    return
                if int(t.shape[0]) != rows and int(t.shape[0]) % rows == 0:
                    t = t.reshape(rows, -1)              # (266) a result a head a row (the gated norm: [rows * heads, dv]) is a block row again
                if int(t.shape[0]) == rows:
                    words.append(MT.fprint_word(f"L{l0}.{nm}", MT.fprint_row(t[0])))

            return {"words": words, "note": note}
        except Exception as exc:  # noqa: BLE001 -- an instrument
            logger.warning("%s card=%s FPRINT not taken (%s: %s)", MARK, self.card, type(exc).__name__, str(exc)[:160])
            return None

    def _fprint_end(self, sg: Any, blk: Any, fpr: Dict[str, Any], y: torch.Tensor) -> None:
        try:
            from flliper.srt import formhp_pf2b_meta as MT

            rows = int(y.shape[0])
            pos0 = min([int(s_.pos0) for s_ in blk.segs if int(s_.req) >= 0] or [-1])
            words = list(fpr["words"]) + [MT.fprint_word("y0", MT.fprint_row(y[0])), MT.fprint_word("ym", MT.fprint_row(y[rows // 2]))]
            logger.info("%s FPRINT card=%s episode=%s layers=[%d,%d) block=%d pos0=%d rows=%d %s -- %d projections + rms of single rows (x = this "
                        "card's input, L<n>.* = row 0 behind the steps of its first layer, y = its output; row 0 / the middle row); the same "
                        "prompt on another chain logs the same numbers where the same layers ran (formhp-pf2b-fprint-1126; %s=0 = off)",
                        MARK, self.card, getattr(self, "episode", "?"), int(sg.l0), int(sg.l1), int(getattr(blk, "seq", -1)), pos0, rows,
                        " ".join(words), MT.FPRINT_K, MT.FPRINT_ENV)
        except Exception as exc:  # noqa: BLE001
            logger.warning("%s card=%s FPRINT line failed (%s: %s)", MARK, self.card, type(exc).__name__, str(exc)[:160])

    def _card_sync(self) -> None:
        """The timed block's wait (formhp-pf2b-stagetime-1122 (39): one timed block per segment and episode) -- for the stage's OWN stream.

        formhp-pf2b-timesync-1124 (172): it was ``torch.cuda.synchronize(dev)``, a wait for EVERY stream of the card -- also for the round
        loop's pre-armed round, which stands behind a wait for the host's next round (no deadline). Z1C77 (217821e0e1),
        the host's own OOM in the first wide pass: "PASS-ABORT card=3080a ... stage_threads_alive=1", "STOP ... stuck=1 stop=withheld",
        "steps_ms[start 0 | join 10335 | ...]", "PEER-DEAD rank 2: heartbeat silent", the server gone; py-spy --native in the wait
        (tmp/dump_z1c77_1a_tp1_nativ.txt, tp2 alike): the stage thread in cuCtxSynchronize <- cudaDeviceSynchronize <- synchronize <-
        _card_sync <- tick <- run_stage <- _block. No release of the stage's waits ends a wait for another stream; the host's 10-s bound
        did (the circle of (169), through the instrument). The block's time is the time of the stage's stream: that one is waited for."""
        if getattr(self.dev, "type", "cpu") == "cuda":
            torch.cuda.current_stream(self.dev).synchronize()

    def _times_due(self, sg: Any) -> bool:
        from flliper.srt import formhp_pf2b_meta as MT

        done = self.__dict__.setdefault("_times_done", set())
        if sg.si in done or not MT.stage_times_on():
            return False
        done.add(sg.si)
        return True

    def _times_line(self, sg: Any, blk: Any, times: Any, run_ms: float) -> None:
        """One line per stage segment and episode: where ONE block's compute went (an instrument: never raises)."""
        try:
            from flliper.srt import formhp_pf2b_meta as MT

            prefix = max([int(s.pos0) for s in blk.segs if int(s.req) >= 0] or [0])
            logger.info("%s TIMES card=%s episode=%s layers=[%d,%d) block=%d rows=%d pos0=%d run_ms=%.1f %s -- wall ms of ONE block with a card sync behind every "
                        "step (that block is slower than the others); input_wait = the stream waited for the block from the stage before (not this card's work); "
                        "batch / attn_metadata / model_forward = the three parts of the stage call, whole_layer = a layer's "
                        "forward as a whole (minus its steps: what it does between them), model_forward minus layers_ms = the model loop around the layers "
                        "(FLLIPER_FORMHP_PF2B_STAGE_TIMES=0 = no timing)", MARK, getattr(self, "card", "?"), getattr(self, "episode", "?"), int(sg.l0), int(sg.l1),
                        int(getattr(blk, "seq", -1)), int(blk.rows), prefix, float(run_ms), MT.times_words(times))
        except Exception as exc:  # noqa: BLE001 -- an instrument
            logger.warning("%s card=%s TIMES line not written (%s: %s)", MARK, self.card, type(exc).__name__, str(exc)[:160])

    def _finite_end(self, sg: Any, blk: Any, probe: Dict[str, Any], trace: Any, y: torch.Tensor) -> None:
        try:
            from flliper.srt import formhp_pf2b_meta as MT

            n_w, bad_w = probe["weights"]
            logger.info("%s FINITE card=%s episode=%s layers=[%d,%d) block=%d rows=%d: input_stream=%s weights=%s state_in=%s first_layer %d steps "
                        "(in>out) %s output=%s -- 'ok' = every value finite; the first step with in ok and out BAD makes them non-finite "
                        "(%s=0 = no probe)", MARK, self.card, getattr(self, "episode", "?"), sg.l0, sg.l1, int(blk.seq), int(blk.rows),
                        probe["input"], "ok(%d)" % n_w if not bad_w else "BAD%s of %d" % (bad_w, n_w),
                        "ok" if not probe["state"] else "BAD%s" % probe["state"][:8], sg.l0, MT.trace_words(trace or []), MT.bad_rows(y),
                        MT.FINITE_ENV)
        except Exception as exc:  # noqa: BLE001
            logger.warning("%s card=%s FINITE probe line failed (%s: %s)", MARK, self.card, type(exc).__name__, str(exc)[:160])

    def _state_idx(self, o: int) -> torch.Tensor:
        rtp = self.srun.req_to_token_pool   # the stage's StageReqPool (identity: the request row is its state slot)
        row = int(self.slots.req_slot(o))
        dev = rtp.req_index_to_mamba_index_mapping.device
        idx = rtp.get_mamba_indices(torch.tensor([row], dtype=torch.int64, device=dev))
        return rtp.translate_mamba_indices(idx) if hasattr(rtp, "translate_mamba_indices") else idx

    # -- the pass -------------------------------------------------------------------------------------------------------------------------
    def run(self, pb: Any, reqs: Any = None) -> None:
        """One stage pass. The requests (ordinal, pass prefix) come from the blocks themselves (:func:`pass_ordinals`: first appearance =
        the batch's request order) -- the same on a TP-mirror rank and on a DETACHED peer that only has the GO manifest."""
        ords = pass_ordinals(pb.blocks)
        self._state_in(ords)
        chk = self.should_stop
        g = self._group_size()
        gate = _RealStage._side_gate(self)           # (228) unbound: a test's stand-in stage has no such method
        self._snaps = {}                             # (227) block seq -> the state saved behind that block (see :meth:`_snap_take`)
        if g > 1:
            # formhp-pf2b-stagegroup-1123 (87): a stage that lands experts itself runs g micro-batches as ONE group, layer by layer
            blocks = list(pb.blocks)
            for a_ in range(0, len(blocks), g):
                if chk is not None and chk():       # R1 checkpoint (group edge): the host ended the episode
                    raise _PassEnded(f"{MARK}: the host ended the episode")
                if gate is not None:
                    # (228) the host collects a whole group before it puts the next one: what stands from the group before the last is through
                    self.clock["side_wait_ms"] = float(self.clock.get("side_wait_ms", 0.0)) + gate.before(keep=max(g, gate.limit - 1))
                _PFREE.poll_if_queued()              # (230)
                self._group(self.segs[0], blocks[a_: a_ + g], pb)
                if gate is not None:
                    for _ in blocks[a_: a_ + g]:
                        gate.after()
            self._state_out(ords)
            return
        for blk in pb.blocks:
            if chk is not None and chk():           # R1 checkpoint (micro-batch edge): the host ended the episode
                raise _PassEnded(f"{MARK}: the host ended the episode")
            if gate is not None:
                self.clock["side_wait_ms"] = float(self.clock.get("side_wait_ms", 0.0)) + gate.before()
            _PFREE.poll_if_queued()                  # (230) the payloads the host has taken go back to the stage pool
            for sg in self.segs:
                self._block(sg, blk, pb)
            if int(getattr(blk, "flags", 0) or 0) & _PGW.F_SNAP:
                _RealStage._snap_take(self, blk)     # (227) every segment of this card stands at the block's end
            if gate is not None:
                gate.after()
        self._state_out(ords)

    def _side_gate(self) -> Optional["SideGate"]:
        """(228) the gate of this stage's home sends (:class:`SideGate`), made at the first pass; None = off / a stage without the pieces."""
        gate = getattr(self, "_gate", None)
        if gate is not None or getattr(self, "_gate_off", False):
            return gate
        try:
            limit = side_behind_max(getattr(getattr(self, "b", None), "order", None))
            if limit <= 0 or not hasattr(self, "clock"):
                self._gate_off = True
                return None

            def make_event() -> Any:
                side = getattr(self, "_side", None)       # the byte links' stream (made by the first home send)
                if side is None:
                    return None
                ev = torch.cuda.Event()
                ev.record(side)
                return ev

            gate = self._gate = SideGate(limit, make_event, should_stop=lambda: bool(self.should_stop is not None and self.should_stop()),
                                         timeout_s=float(getattr(getattr(self, "wire", None), "timeout_s", 30.0) or 30.0))
            logger.info("%s card=%s episode=%s SIDE-GATE: at most %d block(s)' home sends (KV_OUT / aux) stand uncollected before this card's "
                        "thread waits with its next block (%s=auto: what the host runs behind + 1; 0 = no gate; formhp-pf2b-sidegate-1125)",
                        MARK, getattr(self, "card", "?"), getattr(self, "episode", "?"), limit, SIDE_BEHIND_ENV)
        except Exception as exc:  # noqa: BLE001 -- the gate is a brake, never the reason a pass cannot run
            try:
                self._gate_off = True
            except Exception:  # noqa: BLE001 -- a stand-in without free attributes
                pass
            logger.warning("%s SIDE-GATE not made (%s: %s): the stage runs ahead as before", MARK, type(exc).__name__, str(exc)[:120])
            return None
        return gate

    #: (87) micro-batches a group (set by the build when the stage lands experts itself: formhp_pf2b_lbpool.stage_group; 1 = block by block)
    group: int = 1

    def _group_size(self) -> int:
        """> 1 only where the group order applies: ONE segment on this card, not the chain's first (that one embeds), a model with its layer list."""
        g = int(getattr(self, "group", 1) or 1)
        if g <= 1 or len(self.segs) != 1 or self.segs[0].first:
            return 1
        return g

    def _group(self, sg: _Seg, blks: Sequence[Any], pb: Any) -> None:
        """formhp-pf2b-stagegroup-1123 (87), plan 0a item 9: the micro-batches ``blks`` through the
        segment LAYER BY LAYER -- every block through layer l, then every block through layer l + 1 -- so a layer's experts this card lands itself
        (formhp_pf2b_lbpool.stage_wave) are landed once for the group, not once per block. The order the 5090 runs its own segment in since (54)
        (formhp_pf2b_exec._PassRunner._host_layerwise): K/V, the QSA keys and the GDN state are PER LAYER -- layer l sees block 1, 2, ... in the same
        order as before, and what it reads of block k - 1 it wrote itself. The wire is unchanged: every block is taken in order (the takes are queued:
        their credits flow while the group computes), every block's results are sent in order after the group's last layer; the host collects G - 1
        blocks behind its hand-overs meanwhile (formhp_pf2b_exec._PassRunner._collect_behind). No finite probe / step timing in a group."""
        from flliper.srt import formhp_pf2b_meta as MT

        t0 = time.perf_counter()
        dc = _RealStage._dc_mark(self, None, len(blks)) if hasattr(self, "_dc") else None      # (205) one row for the group
        ins: List[List[Any]] = []
        for blk in blks:
            _RealStage._ended_before_emit(self)            # (132) the block edge: no take for an episode the host ended
            rows = int(blk.rows)
            x = torch.empty(rows, self.hc_cols, dtype=self.dtype, device=self.dev)
            ids = torch.empty(rows, dtype=torch.int32, device=self.dev)
            rcv = self.wire.receiver("hand", sg.li, sg.src)
            rcv.take(self.wire.next_use("hand", sg.li, "r"), rows, x, out_ids=ids)
            _handoff(rcv, x)
            ins.append([blk, x, ids, {}])
        if dc is not None:
            _RealStage._dc_mark(self, dc)
        t1 = time.perf_counter()
        meta = self.metas[sg.si]
        aux = [int(a) for a in (sg.aux if self.aux_on else [])]
        for l in range(int(sg.l0), int(sg.l1)):
            _RealStage._ended_before_emit(self)            # (132) a layer edge: a take the END released delivered nothing to compute on
            for it in ins:
                blk, x, ids, caps = it
                meta.fill(MT.batch_spec(blk, self.slots.req_slot, self.slots.loc_of), input_ids=ids)
                with _aux_capture([a for a in aux if a == l], caps):
                    y = MT.run_stage(self.srun, meta, l, l + 1, x, first=False, last=False, layer_model=self.lm, **_rope_kw(self))
                it[1] = y.reshape(int(blk.rows), -1)
                if int(getattr(blk, "flags", 0) or 0) & _PGW.F_SNAP:
                    # (227) layer by layer the state of layer l stands at this block's end only HERE (the group's later blocks advance it next)
                    _RealStage._snap_take(self, blk, (int(l),))
        t2 = time.perf_counter()
        if dc is not None:
            _RealStage._dc_mark(self, dc)
        if sg.last:
            # the host collects a block as [its output rows, K/V, aux]: the last segment sends in that order, block by block
            for blk, y, ids, caps in ins:
                _RealStage._ended_before_emit(self)        # (127); unbound: a test's stand-in stage has no such method
                self._emit(sg, blk, pb, y, ids, caps)
        else:
            # (91) Z1C13 (5b162b6651), cut 24/12/12, the first group of the first pass HUNG: 3080b in _emit -> put ("hand") ->
            # _framed_payload (an allocation), 3080a in its first layer's metadata (waiting for the group's blocks), the host in _collect -> ck_locs
            # (waiting for 3080a's block 1). A card that is NOT the last sent [hand, K/V, aux] block by block: the host takes a block's K/V only when
            # it collects the block, i.e. after the LAST card delivered it -- which needs the whole group from this card first. The K/V and aux
            # buffers of the blocks already sent stayed live in the stage pool (record_stream on the side stream that waits for the host's credit);
            # with the pool full, torch's allocator waits for exactly those events before it gives up (synchronize_and_free_events) -- inside the
            # hand put of a later block. Circle. So: EVERY hand put of the group first (the next card gets its group whatever the host does), then
            # what goes home.
            for blk, y, ids, _caps in ins:
                _RealStage._ended_before_emit(self)        # (127); unbound: a test's stand-in stage has no such method
                self._emit_hand(sg, blk, pb, y, ids)
            for blk, _y, _ids, caps in ins:
                self._emit_side(sg, blk, caps)
        if dc is not None:
            _RealStage._dc_mark(self, dc)
        t3 = time.perf_counter()
        self.clock["wait_ms"] += (t1 - t0) * 1e3
        self.clock["compute_ms"] += (t2 - t1) * 1e3
        self.clock["send_ms"] += (t3 - t2) * 1e3
        self.clock["groups"] = int(self.clock.get("groups", 0)) + 1

    def _state_in(self, ords: Sequence[Tuple[int, int]]) -> None:
        """STATE_IN + KV_IN of every request new to the episode with a prefix: one combined payload per (request, segment), in batch order."""
        from flliper.srt import formhp_pf2b_exec as EX
        from flliper.srt.formhp_pf2b_pools import apply_home

        for o, prefix in ords:
            r = types.SimpleNamespace(prefix=int(prefix))
            if o in self.seen:
                continue
            self.seen[o] = int(r.prefix)
            if int(r.prefix) <= 0:
                continue
            for sg in self.segs:
                if not sg.attn and not sg.gdn:
                    continue
                locs = self._locs(o, 0, int(r.prefix))
                sidx = self._state_idx(o) if sg.gdn else None
                ck = EX.ck_locs(locs, range(int(r.prefix)), self.ratio) if sg.attn and self._has_qsa() else None
                spec = EX.payload_spec(sg.attn, sg.gdn, self.pools.kv_of, self.pools.state_of, len(locs), 1, gdn_wb=bool(sg.gdn),
                                       qsa_ck=self._qsa_ck if ck is not None else None, n_ck=0 if ck is None else len(ck))
                n = EX.spec_bytes(spec)
                rcv = self.wire.receiver("state", sg.li, 0)
                buf = torch.empty(n, dtype=torch.uint8, device=self.dev)
                recv_bytes(rcv, self.wire.next_use("state", sg.li, "r", EX.byte_puts(n, rcv.L)), n, buf)
                _sync(buf)
                apply_home(EX.unpack_payload(buf, spec), sg.attn, sg.gdn, self.pools.kv_of, self.pools.state_of, locs, sidx,
                           gdn_wb=bool(sg.gdn), qsa_ck=self._qsa_ck if ck is not None else None, ck_loc=ck)
                self.clock["state_in"] += 1

    # -- formhp-pf2b-devclock-1125 (205): where a block's time goes ON THE CARD -----------------------------------------------------------
    def _dc_mark(self, row: Optional[List[Any]] = None, blocks: int = 1) -> Optional[List[Any]]:
        """One timing event on the stage's stream (``row`` None = the first mark of a new block, or of a group of ``blocks``). The stage's own clocks are the host thread's:
        the take is QUEUED (its wait is paid by the forward's first sync and reads as compute), a put may stand in a credit wait. The
        events say what the STREAM did: waited for the input / computed / queued the puts / stood idle until the next block. Z1D06
        (632029ea8d): "compute_ms=19929.3 send_ms=5648.9" for 53 blocks = 483 ms a block against "run_ms=223.4" of the timed one --
        260 ms a block that no line names (three cards, Z1C89: 353 against 220). Never raises; nothing on a CPU device or with the
        switch off."""
        if not _devclock_on() or getattr(self.dev, "type", "cpu") != "cuda":
            return None
        try:
            ev = torch.cuda.Event(enable_timing=True)
            ev.record(torch.cuda.current_stream(self.dev))
        except Exception:  # noqa: BLE001 -- an instrument
            return None
        if row is None:
            row = [int(blocks), ev]
            self._dc.append(row)
        else:
            row.append(ev)
        return row

    def devclock_line(self, card: str = "", episode: Any = None) -> Optional[str]:
        """The effect line of (205) over every block whose four marks are COMPLETE (``query``; no wait: after an abort a stream may stand).
        None = nothing measured."""
        rows = [r for r in self._dc if len(r) == 5]
        tot = {"in": 0.0, "run": 0.0, "out": 0.0, "idle": 0.0}
        n = idle_n = 0
        prev = None
        try:
            for r in rows:
                if not all(e.query() for e in r[1:]):
                    prev = None
                    continue
                tot["in"] += r[1].elapsed_time(r[2])
                tot["run"] += r[2].elapsed_time(r[3])
                tot["out"] += r[3].elapsed_time(r[4])
                if prev is not None:
                    tot["idle"] += prev[4].elapsed_time(r[1])
                    idle_n += int(r[0])
                prev = r
                n += int(r[0])
        except Exception as exc:  # noqa: BLE001 -- an instrument
            return f"{MARK} DEVCLOCK card={card} episode={episode}: not read ({type(exc).__name__}: {str(exc)[:120]})"
        if n == 0:
            return None
        py = self._dc_py
        return (f"{MARK} DEVCLOCK card={card} episode={episode} blocks={n} of {sum(int(r[0]) for r in self._dc)}: the stage's STREAM a block ms -- waited for "
                f"its input {tot['in'] / n:.1f} | computed {tot['run'] / n:.1f} | its puts {tot['out'] / n:.1f} | idle until the next block "
                f"{tot['idle'] / max(1, idle_n):.1f} = {(tot['in'] + tot['run'] + tot['out']) / n + tot['idle'] / max(1, idle_n):.1f}; "
                f"the stage THREAD inside the puts a block ms -- hand {py['hand'] / n:.1f} | kv {py['kv'] / n:.1f} | aux {py['aux'] / n:.1f} "
                f"(sums ms: input {tot['in']:.0f} compute {tot['run']:.0f} puts {tot['out']:.0f} idle {tot['idle']:.0f}; a large input wait "
                f"= the card before this one sets the pace, a large idle = this card's thread stood outside the stream; "
                f"{DEVCLOCK_ENV}=0 = no marks; formhp-pf2b-devclock-1125)")

    def _block_locs(self, blk) -> Tuple[torch.Tensor, List[int]]:
        parts, pos = [], []
        for s in blk.segs:
            if int(s.req) < 0:        # pf2b-prefill-pf2b-1111 part 4c: the padding scratch segment writes no home KV (only the real rows go home)
                continue
            parts.append(self._locs(s.req, s.pos0, s.length))
            pos.extend(range(s.pos0, s.pos0 + s.length))
        return torch.cat(parts), pos

    def _block(self, sg: _Seg, blk, pb: Any) -> None:
        from flliper.srt import formhp_pf2b_exec as EX
        from flliper.srt import formhp_pf2b_meta as MT

        t0 = time.perf_counter()
        _RealStage._ended_before_emit(self)                # (132) the block edge: no take for an episode the host ended
        dc = _RealStage._dc_mark(self) if hasattr(self, "_dc") else None      # (205) the stream reaches this block
        rows = int(blk.rows)
        x = torch.empty(rows, self.hc_cols, dtype=self.dtype, device=self.dev)
        ids = torch.empty(rows, dtype=torch.int32, device=self.dev)
        rcv = self.wire.receiver("hand", sg.li, sg.src)
        rcv.take(self.wire.next_use("hand", sg.li, "r"), rows, x, out_ids=ids)
        _handoff(rcv, x)
        if dc is not None:
            _RealStage._dc_mark(self, dc)                  # (205) its input has landed
        _RealStage._ended_before_emit(self)                # (132) behind the hand-over: a take the END released delivered nothing to compute on
        if sg.first:
            # the input link carries the EMBEDDING rows [rows, hidden] at the start of the HC area: the first segment runs with them as
            # its proxy stream (the model's non-first branch takes pp_proxy["hidden_states"] where the first rank embeds)
            x = x.reshape(-1)[: rows * self.hidden].view(rows, self.hidden)
        t1 = time.perf_counter()
        meta = self.metas[sg.si]
        meta.fill(MT.batch_spec(blk, self.slots.req_slot, self.slots.loc_of), input_ids=ids)
        caps: Dict[int, torch.Tensor] = {}
        probe = self._finite_begin(sg, blk, x)
        fpr = self._fprint_begin(sg, blk, x)      # (265) the number probe: this block's input rows (None = not this block)
        # formhp-pf2b-stagetime-1122: ONE block of this segment per episode -- the first one the finiteness probe does not take -- is timed step by step
        timed = probe is None and getattr(self.lm, "layers", None) is not None and self._times_due(sg)
        with _aux_capture(sg.aux if self.aux_on else [], caps), (MT.layer_trace(self.lm.layers[sg.l0], *((MT.FPRINT_STEPS,) if fpr else ()),
                                                                                note=(fpr["note"] if fpr else None))
                                                                 if (probe is not None or fpr is not None) else contextlib.nullcontext()) as trace, (
                MT.layer_times([self.lm.layers[l] for l in range(int(sg.l0), int(sg.l1))], sync=self._card_sync) if timed else
                contextlib.nullcontext()) as times:
            if timed:
                # (40) the block's input is still LANDING on the stream when Python gets here (take + handoff are queued): the wait for the previous
                # stage belongs to nobody's compute. Z1B59 read it as "batch_ms=11594.6" -- the first sync of the timed block had paid it.
                t_in = time.perf_counter()
                self._card_sync()
                times["run"]["input_wait"] = (time.perf_counter() - t_in) * 1e3
            t_run = time.perf_counter()
            y = MT.run_stage(self.srun, meta, sg.l0, sg.l1, x, first=False, last=False, layer_model=self.lm, **_rope_kw(self),
                             **({"times": times["run"], "sync": self._card_sync} if timed else {}))
            if timed:
                self._card_sync()
                t_run = (time.perf_counter() - t_run) * 1e3
        y = y.reshape(rows, -1)
        if probe is not None:
            self._finite_end(sg, blk, probe, trace, y)
        if fpr is not None:
            self._fprint_end(sg, blk, fpr, y)
        if timed:
            self._times_line(sg, blk, times, t_run)
        t2 = time.perf_counter()
        if dc is not None:
            _RealStage._dc_mark(self, dc)                  # (205) computed
        _RealStage._ended_before_emit(self)        # (127); unbound: a test's stand-in stage has no such method
        self._emit(sg, blk, pb, y, ids, caps)
        if dc is not None:
            _RealStage._dc_mark(self, dc)                  # (205) what its puts queued on this stream is through
        t3 = time.perf_counter()
        self.clock["wait_ms"] += (t1 - t0) * 1e3
        self.clock["compute_ms"] += (t2 - t1) * 1e3
        self.clock["send_ms"] += (t3 - t2) * 1e3

    def _ended_before_emit(self) -> None:
        """formhp-pf2b-abortemit-1124 (127): R1 checkpoint BEFORE a block's results go out -- the host ended the episode while this card computed.

        Z1C36 (fc857b23f0), an abort before the pass's first hand-over ((118) released this card's arrival words): "STOP
        card=3080a ... stop=ok" at once, but the card in front of it "STOP card=3080b ... stuck=1 stop=withheld", "BACK(episode end) ...
        card=rank2 ... wall_ms=31941.4 gib_s=0.42" -- 3080b had woken from its released take, computed the block on whatever its slot held and
        then queued its hand-over: a credit wait for the card behind it, which had stopped and never consumes -- the link's 30 s. The micro-batch
        edge's checkpoint comes only after that. A stage that sees the END here sends nothing and leaves the pass by name."""
        chk = getattr(self, "should_stop", None)
        if chk is not None and chk():
            raise _PassEnded(f"{MARK}: the host ended the episode (before this block's results went out)")

    def _emit(self, sg: _Seg, blk, pb: Any, y: torch.Tensor, ids: torch.Tensor, caps: Dict[int, torch.Tensor]) -> None:
        """What leaves the card for one computed micro-batch of a segment: the stream to the next card (the logit rows from the last segment), KV_OUT,
        the DFLASH aux rows. (The tail of :meth:`_block`, shared with :meth:`_group`.)"""
        _RealStage._ended_before_emit(self)        # (127); unbound: a test's stand-in stage has no such method
        self._emit_hand(sg, blk, pb, y, ids)
        self._emit_side(sg, blk, caps)

    def _emit_hand(self, sg: _Seg, blk, pb: Any, y: torch.Tensor, ids: torch.Tensor) -> None:
        """(91) The block's stream to the NEXT card (the logit rows from the last segment) -- what the card behind this one waits for."""
        t_h = time.perf_counter()
        if sg.last:
            sel = pb.out_select(blk)
            if sel:
                idx = torch.as_tensor(list(sel), dtype=torch.long, device=y.device)
                snd = self.wire.sender("hand", sg.li + 1, sg.dst)
                snd.put(self.wire.next_use("hand", sg.li + 1, "s"), blk.pack(), y[idx], ids=ids[idx])
        else:
            snd = self.wire.sender("hand", sg.li + 1, sg.dst)
            snd.put(self.wire.next_use("hand", sg.li + 1, "s"), blk.pack(), y, ids=ids)
        _dc_py_add(self, "hand", t_h)

    def _emit_side(self, sg: _Seg, blk, caps: Dict[int, torch.Tensor]) -> None:
        """(91) What goes HOME for the block over the byte links: KV_OUT and the DFLASH aux rows. The host takes them when it COLLECTS the block --
        their buffers stay live in the stage pool until then (``record_stream`` on the side stream that waits for the host's credit)."""
        from flliper.srt import formhp_pf2b_exec as EX

        rows = int(blk.rows)
        t_k = time.perf_counter()
        if sg.attn:
            # KV_OUT: one payload per micro-batch (K/V rows + the QSA compressed keys at the block's group starts) -- its own stream, so
            # the compute stream never waits for the host's landing (the host collects one block behind)
            from flliper.srt.pdflip import p_layer_split as PLS
            from flliper.srt.formhp_pf2b_pools import WB_QK

            from flliper.srt.formhp_pf2b_pools import WB_QS

            locs, pos = self._block_locs(blk)
            ck = EX.ck_locs(locs, pos, self.ratio) if self._has_qsa() else None
            # review P8: the raw index keys of the OPEN END GROUP (the stage's own pending ring) travel with the block -- the host's decode closes
            # that group from ITS ring, which nothing else fills for a layer that ran on this card
            tail = EX.ks_tail_positions(blk.segs, self.ratio) if self._has_qsa() else []
            ks = (EX.h2d(torch.as_tensor([EX.ring_slot(self.slots.req_slot(o), p, self._ks_depth()) for o, p in tail], dtype=torch.int64), self.dev)
                  if tail else None)      # (101) page-locked, no host wait behind the stage's stream
            spec = EX.payload_spec(sg.attn, [], self.pools.kv_of, self.pools.state_of, len(locs), 0, gdn_wb=False,
                                   qsa_ck=self._qsa_ck if ck is not None else None, n_ck=0 if ck is None else len(ck),
                                   qsa_ks=self._qsa_ks if ks is not None else None, n_ks=len(tail))
            pay = PLS.writeback_payload(sg.attn, [], self.pools.kv_of, self.pools.state_of, locs, None, False)
            if ck is not None:
                for l in sg.attn:
                    pay[f"{WB_QK}{l}"] = PLS.gather_rows(self._qsa_ck(l), ck)
            if ks is not None:
                for l in sg.attn:
                    pay[f"{WB_QS}{l}"] = PLS.gather_rows(self._qsa_ks(l), ks)
            self._send_bytes("kv", sg.li, EX.pack_payload(pay, spec))
            self.clock["kv_out"] += 1
            _dc_py_add(self, "kv", t_k)
        t_a = time.perf_counter()
        if sg.aux and self.aux_on:
            got = [caps.get(l) for l in sg.aux]
            if any(g is None for g in got):
                raise StageServiceError(f"{MARK}: dflash aux layer(s) {[l for l, g in zip(sg.aux, got) if g is None]} not captured in "
                                        f"segment [{sg.l0},{sg.l1})")
            buf = torch.stack([g.reshape(rows, self.hidden).to(torch.bfloat16) for g in got]).contiguous().view(torch.uint8).reshape(-1)
            self._send_bytes(AUX_KIND, sg.li, buf)
            self.clock["aux_out"] += 1
            _dc_py_add(self, "aux", t_a)

    def _send_bytes(self, kind: str, li: int, buf: torch.Tensor, arg: bytes = b"") -> None:
        from flliper.srt import formhp_pf2b_exec as EX

        stream = None
        tk = None
        if buf.is_cuda:
            # a side stream for the byte links (it waits for the compute stream): a credit wait there never holds the stage's next block
            stream = getattr(self, "_side", None)
            if stream is None:
                stream = self._side = torch.cuda.Stream(device=buf.device)
            stream.wait_stream(torch.cuda.current_stream(buf.device))
            # formhp-pf2b-sendfree-1125 (230): the payload is kept by a REFERENCE until an event of the side stream passed, not by
            # ``record_stream``. The pass allocates in the stage pool (``_pass_pool``: a pool route), and while a pool routes torch < 2.13
            # parks every freed block that has a stream use WITHOUT an event and skips ``process_events`` (formhp_pendfree, 4.11.: the
            # same finding on the host's prefill windows) -- every KV_OUT / aux payload of the EPISODE stayed in the stage pool.
            # RECURRING, fourth time: Z1D18, Z1D25 (ran on), Z1D31 and Z1D33 (88ed535901), 206k, the third pass:
            # "VRAMLEDGER OOM rank=2 ... tried 24 MiB with 3 MiB free", "graph[0.19]=2176/444+1580p" -- the census of that OOM
            # (formhp-oom-pools-1002-1.pickle): 186 blocks active_pending_free in the stage pool, 91 x 10.0 MiB (a block's DFLASH rows:
            # 2048 x 2560 bf16) + 66 x 6.6 + 19 x 7.4 MiB (its K/V payload) = the 91 blocks the episode had sent by then. 17 MiB a
            # block: the 2176 MiB pool is full after ~95 blocks = an episode beyond ~195k tokens; (222b) made the 206k episodes that
            # long. ((228)'s gate never waited there, "side_waits=0 side_peak=2": the host collects in time, the bytes were parked.)
            tk = _PFREE.hold([buf], [stream], rows=0)
            if tk is None:
                buf.record_stream(stream)              # switched off / a capture: the allocator's way, as before
        snd = self.wire.sender(kind, li, 0, stream=stream)
        EX.send_bytes(snd, self.wire.next_use(kind, li, "s", EX.byte_puts(buf.numel(), snd.L)), buf, arg)
        if tk is not None:
            _PFREE.release(tk, poll="head")            # every put of the payload is queued: the event goes onto the side stream here
            self.clock["send_held"] = int(self.clock.get("send_held", 0)) + 1

    def _snap_take(self, blk: Any, layers: Optional[Sequence[int]] = None) -> None:
        """formhp-pf2b-marksnap-1125 (227): behind a block flagged ``F_SNAP`` the GDN state of its last real segment's request is COPIED
        (``layers``: only these -- the group order saves layer by layer; None = every GDN layer of this card's segments). The copy is the
        state at the block's end = the mark the host named (the turn anchor's fork, a track cut inside the pass); it goes home at the pass
        end as one more STATE_OUT payload per segment (:meth:`_state_out`). A copy per card at
        the block edge and a second send."""
        sr = _PGW.snap_request(blk)
        if sr is None:
            return
        from flliper.srt.pdflip import p_layer_split as PLS

        sidx = self._state_idx(int(sr[0]))
        snaps = getattr(self, "_snaps", None)
        if snaps is None:
            snaps = self._snaps = {}
        part = snaps.setdefault(int(blk.seq), {})
        want = None if layers is None else {int(l) for l in layers}
        for sg in self.segs:
            for l in sg.gdn:
                if want is None or int(l) in want:
                    part[int(l)] = [PLS.gather_rows(buf, sidx) for buf in self.pools.state_of(int(l))]

    def _state_out(self, ords: Sequence[Tuple[int, int]]) -> None:
        """STATE_OUT: per GDN segment, one payload per request of the pass in batch order (the host applies it at the request's state slot).
        (227) behind them, per block flagged ``F_SNAP`` in block order: the state saved behind that block, in the same layout."""
        from flliper.srt import formhp_pf2b_exec as EX
        from flliper.srt.pdflip import p_layer_split as PLS

        for sg in self.segs:
            if not sg.gdn:
                continue
            for o, _p in ords:
                if int(o) < 0:        # pf2b-prefill-pf2b-1111 part 4c review C2: the padding scratch ordinal sends no STATE_OUT (the host
                    continue          # receives one payload per REAL request; an extra one shifts every later pass onto request 0 / hangs credits)
                spec = EX.payload_spec([], sg.gdn, self.pools.kv_of, self.pools.state_of, 0, 1, gdn_wb=True)
                pay = PLS.writeback_payload([], sg.gdn, self.pools.kv_of, self.pools.state_of, None, self._state_idx(o), True)
                self._send_bytes("state", sg.li, EX.pack_payload(pay, spec))
                self.clock["state_out"] += 1
            snaps = getattr(self, "_snaps", None) or {}
            for seq in sorted(snaps):                 # (227) the marks of the pass, in block order
                part = snaps[seq]
                miss = [l for l in sg.gdn if int(l) not in part]
                if miss:
                    raise StageServiceError(f"{MARK}: the state behind block {seq} was not saved for GDN layer(s) {miss} of segment "
                                            f"[{sg.l0},{sg.l1}) -- no half snapshot goes home")
                spec = EX.payload_spec([], sg.gdn, self.pools.kv_of, self.pools.state_of, 0, 1, gdn_wb=True)
                pay = {f"{PLS.WB_SSM}{l}.{i}": t for l in sg.gdn for i, t in enumerate(part[int(l)])}
                self._send_bytes("state", sg.li, EX.pack_payload(pay, spec))
                self.clock["snap_out"] = int(self.clock.get("snap_out", 0)) + 1


DEVCLOCK_ENV = "FLLIPER_FORMHP_PF2B_STAGE_DEVCLOCK"


def _devclock_on() -> bool:
    return str(os.environ.get(DEVCLOCK_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def _dc_py_add(stage: Any, key: str, t0: float) -> None:
    """(205) the stage thread's time inside one put (a test's stand-in stage has no clock: nothing)."""
    py = getattr(stage, "_dc_py", None)
    if py is not None:
        py[key] = float(py.get(key, 0.0)) + (time.perf_counter() - t0) * 1e3


def _handoff(receiver: Any, like: torch.Tensor) -> None:
    """The consuming (current) stream waits for everything the receiver's chain queued (its lands) -- a chain stream is not the compute stream."""
    ch = getattr(receiver, "chain", None)
    if ch is not None and like.is_cuda:
        ch.handoff(torch.cuda.current_stream(like.device))


def _sync(t: torch.Tensor) -> None:
    """The landed bytes are read on the host side of the stage thread (apply_home indexes with them): the current stream finishes first."""
    if t.is_cuda:
        torch.cuda.current_stream(t.device).synchronize()


def recv_bytes(receiver: Any, seq0: int, n: int, out: torch.Tensor) -> int:
    """WIRE-IDENTICAL to formhp_pf2b_exec.recv_bytes (ceil(n / row) takes from use ``seq0``), but a piece shorter than the row lands through a
    row-sized scratch: ``FlagHandoffReceiver.take`` copies ``rows x hc_row_bytes`` bytes, so a short last piece (every payload that is not a
    multiple of the row) into ``out[o:o + m]`` raised a size mismatch. The consuming stream then waits for the chain (handoff)."""
    row = int(receiver.L.hc_row_bytes)
    n = int(n)
    k = 0
    tmp = None
    tails = []
    for o in range(0, max(n, 1), row):
        m = min(row, n - o)
        if m == row:
            receiver.take(seq0 + k, 1, out[o: o + row].view(1, -1))
        else:
            if tmp is None:
                tmp = torch.empty(1, row, dtype=torch.uint8, device=out.device)
            receiver.take(seq0 + k, 1, tmp)
            tails.append((o, m))
        k += 1
    _handoff(receiver, out)
    for o, m in tails:
        if m > 0:
            out[o: o + m].copy_(tmp.view(-1)[:m])
    return k


@contextlib.contextmanager
def _aux_capture(ids: Sequence[int], caps: Dict[int, torch.Tensor]):
    """DFLASH: the model loop's capture calls of the segment's aux layers (ascending), the pattern of formhp_pf2b_exec._aux_sink."""
    if not ids:
        yield
        return
    from flliper.srt.models import qwen4_exp as Q

    orig = Q.dflash_completed_layer_capture
    it = iter(sorted(int(i) for i in ids))

    def cap(h, hc, hs):
        y = orig(h, hc, hs)
        try:
            caps[next(it)] = y
        except StopIteration:
            pass
        return y

    Q.dflash_completed_layer_capture = cap
    try:
        yield
    finally:
        Q.dflash_completed_layer_capture = orig


def _manifest_bytes(man: Any) -> bytes:
    """BootWindows.manifest gives bytes; an older / test window may give a uint8 tensor (read once, on the ARM's own stream)."""
    if isinstance(man, (bytes, bytearray, memoryview)):
        return bytes(man)
    return bytes(man.cpu().numpy().tobytes())


def stage_budget(order: Any) -> Tuple[int, int]:
    """(stage KV token rows, context per request) -- from the ARM's episode length (``order.max_ctx`` / ``order.rest_tokens``, cell -9 of C)
    when it carries one, the env ``FLLIPER_FORMHP_PF2B_STAGE_TOKENS`` (default 131072) as the upper limit; the rows hold every request of
    the episode's request at ``max_ctx`` (one request: RunnerSlots takes ``max_ctx`` rows per request; a second request of the episode
    beyond the budget is the named "no free KV token slots" of RunnerSlots) -- V1 is eager, no graph scratch run."""
    cap = int(os.environ.get("FLLIPER_FORMHP_PF2B_STAGE_TOKENS", "131072"))
    mc = int(getattr(order, "max_ctx", 0) or 0)
    if mc <= 0:
        rest = int(getattr(order, "rest_tokens", 0) or 0)
        mc = int(getattr(order, "prefix0", 0) or 0) + rest if rest > 0 else 0
    if mc <= 0:
        mc = int(os.environ.get("FLLIPER_FORMHP_PF2B_STAGE_CTX", str(cap)))
    mc = -(-int(mc) // 64) * 64
    want = mc + max(64, int(getattr(order, "width", 0) or 0)) + 1
    if want > cap:
        raise _ArmRefused(f"{MARK} ARM step stage budget: the episode needs {want} KV token rows on the stage (max_ctx {mc}), the limit "
                          f"FLLIPER_FORMHP_PF2B_STAGE_TOKENS is {cap}")
    return want, mc


def finite_probe_skips(name: str) -> bool:
    """What the stage's finite probe (``_finite_begin``: "the weights the dense swap loaded") does NOT judge: the card's own expert rows, and --
    formhp-pf2b-finiterope-1201 (436) -- a derivable RoPE cos/sin table. The swap brings no such table (formhp_pf2b_shells.is_derivable_rope_buffer);
    the stage layer's table is the worker's lazy reservation (2 621 464 rows x 64 fp32 = 640 MiB of managed memory, written only up to the episode's
    deepest row). The probe's ``torch.isfinite`` read ALL of it: a 640 MiB temporary on the card's normal allocator and the whole table paged onto the
    card. Named by (435) on Z1E63, both 3080: "OOM-STACK tried 642 MiB thread=pf2b-stage: formhp_pf2b_meta.py:493 finite < ... bad_tensors
    < formhp_pf2b_stagesvc.py _finite_begin < _block" -- once per episode since 524k tokens left the card too little room for it."""
    n = str(name)
    if ".experts." in n or n.startswith("experts."):
        return True
    from flliper.srt import formhp_pf2b_shells as _sh436

    return bool(_sh436.is_derivable_rope_buffer(n))


def kv_piece_refusal(tokens: int, kv_row: Sequence[int], kv_dtype: Any, largest: int, n_attn: int, fit_fn: Any = None) -> Optional[str]:
    """formhp-peerrows-merge-1130 (432): the K (and V) buffer of ONE QSA layer is one tensor of ``tokens`` rows -- it must fit ONE contiguous range of the stage
    pool (formhp_peer_rows: first fit over the lent ranges, never a fallback). -> the named reason when it cannot, else None. ``largest`` 0 = unknown (no check).
    Without this the ARM ran into the pool's OutOfMemoryError (Z1E59: 266 MiB at 524k tokens) and the ledger counted an OOM for a question of geometry."""
    if int(n_attn) <= 0 or int(largest) <= 0 or int(tokens) <= 0:
        return None
    import torch as _t

    per = int(_t.empty((), dtype=kv_dtype).element_size())
    for d in kv_row:
        per *= int(d)
    need = int(tokens) * per
    if need <= int(largest):
        # (439) K AND V of every QSA layer, each in one piece: the ranges must hold 2 x layers pieces side by side (Z1E66: one fitted, the second did not)
        want = 2 * int(n_attn)
        have = int(fit_fn(need)) if callable(fit_fn) else want
        if 0 < have < want:
            return (f"the stage needs {want} pieces of {need / (1 << 20):.0f} MiB (K and V of {int(n_attn)} QSA layer(s), {int(tokens)} token rows x "
                    f"{per} B), the stage pool's ranges hold {have} such piece(s) side by side")
        return None
    return (f"the K buffer of one QSA layer needs {need / (1 << 20):.0f} MiB in ONE piece ({int(tokens)} token rows x {per} B), the stage pool's largest "
            f"contiguous range is {int(largest) / (1 << 20):.0f} MiB -- at most {int(largest) // max(1, per)} token rows fit this lend")


def _ensure_stage_rope(layer_model: Any, attn: Sequence[int], max_ctx: int) -> int:
    """pf2b-prefill-1111 part 2: fill the lazy RoPE reserve of the stage's QSA layers up to the episode's deepest position (the ARM's
    ``max_ctx``) -- the event-driven equivalent of the host's ``ModelRunner._ensure_rope_cache_for_batch``. The indexer skips its own growth
    on a lazy reserve (qsa_indexer._rope_fill_needs_device_max) and the fused attention of the same layer reads the same rows without a guard
    of its own, so the cache MUST be filled before the first pass. The indexer shares its layer's rotary_emb (build_qsa_indexer(rotary_emb=
    self.rotary_emb)): one ensure per layer covers both. The fill writes in place, the address stays (rotary_embedding/base.py). The place
    swap brings no cache (formhp_pf2b_shells.is_derivable_rope_buffer). -> number of layers ensured."""
    n = 0
    if int(max_ctx) <= 0:
        return 0
    layers = getattr(layer_model, "layers", None)
    if layers is None:
        return 0
    for l in attn:
        rope = getattr(layers[int(l)], "rotary_emb", None)
        if rope is not None and hasattr(rope, "_ensure_cos_sin_cache_length"):
            _fill_rope_in_steps(rope, int(max_ctx))
            rope._ensure_cos_sin_cache_length(int(max_ctx))
            try:   # (434) the rows this episode reads are filled: the layer's indexer asks no device max and grows nothing (qsa_indexer)
                rope._formhp_stage_filled = int(max_ctx)
            except Exception:  # noqa: BLE001 -- a module that takes no attribute keeps the old read
                pass
            n += 1
    return n


#: (441) rows one build step of a stage's RoPE rows covers: 65 536 rows x 256 B = 16 MiB a table piece, ~5 such pieces alive while it is built
ROPE_STEP_ROWS = 65536


def _fill_rope_in_steps(rope: Any, max_ctx: int, step: int = ROPE_STEP_ROWS) -> int:
    """formhp-pf2b-ropewindow-1201 (441): fill a LAZY reserve up to ``max_ctx`` in steps of ``step`` rows. The lazy branch builds the whole stretch
    ``[filled, max_ctx]`` in ONE call (rotary_embedding/base.py) -- for a stage that is the frequencies, cos, sin and the joined rows of up to
    786 944 rows at once, 480-740 MiB of working tensors on the card's NORMAL allocator, which nobody booked (a 3080 has ~990 MiB free). In steps
    the working tensors are ~80 MiB. A module without a lazy state, a moved buffer, a position past the reservation: nothing here, the caller's
    plain call decides as before. -> steps taken. Never raises."""
    n = 0
    try:
        state = getattr(rope, "_lazy_cos_sin", None)
        if state is None or int(step) <= 0:
            return 0
        top = min(int(max_ctx), int(state.capacity) - 1)
        while int(state.filled) <= top and n < 4096:
            before = int(state.filled)
            rope._ensure_cos_sin_cache_length(min(top, before + int(step) - 1))
            n += 1
            if int(state.filled) <= before or getattr(rope, "_lazy_cos_sin", None) is not state:
                break
    except Exception:  # noqa: BLE001 -- the caller's plain call follows and names what is wrong
        pass
    return n


STAGE_ROPE_WINDOW_ENV = "FLLIPER_FORMHP_PF2B_STAGE_ROPE_WINDOW"


def stage_rope_window_on() -> bool:
    return str(os.environ.get(STAGE_ROPE_WINDOW_ENV, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


class RopeWindow:
    """formhp-pf2b-ropewindow-1201 (441): the stage layers' RoPE tables of ONE episode of a staged-YaRN stage >= 2 -- only the rows the episode reads
    (``[offset, offset + max_ctx]`` of the stage's block), read at positions WITHOUT the offset. ``restore`` puts every module back as it was."""

    def __init__(self) -> None:
        self.saved: List[Tuple[Any, Any, Any, bool, int]] = []
        self.rows = 0
        self.mib = 0.0

    def restore(self) -> None:
        from flliper.srt.layers.rotary_embedding import lazy_cos_sin_cache as LZ

        for rope, orig, state, member, filled in reversed(self.saved):
            rope.cos_sin_cache = orig
            rope._lazy_cos_sin = state
            rope._formhp_stage_filled = int(filled)
            if member:
                LZ._LAZY_MODULES.add(rope)
        self.saved = []
        try:
            LZ._refresh_min_filled()
        except Exception:  # noqa: BLE001 -- an instrument of the lazy cache
            pass


def stage_rope_window(layer_model: Any, attn: Sequence[int], rope_off: int, max_ctx: int, step: int = ROPE_STEP_ROWS) -> Optional[RopeWindow]:
    """(441) Build the episode's window tables (inside the stage pool: the caller holds ``pool_ctx``) and hang them on the stage layers' rotary modules.
    Z1E68, 3080b: ``STAGE ROPE ... rows=2359232 yarn_stage=4`` -- the worker's lazy table was filled from row 0 to offset + max_ctx (576 MiB
    at stage 4, 384 MiB at stage 3; host-preferred rows read over PCIe, built in one piece on the card's normal allocator) although the episode
    reads only its own block's rows; the first pass died with a raw CUDA out-of-memory error and took the server down. The window is
    ``max_ctx + 1`` rows (192 MiB at 786k, 256 MiB at 1M), built in steps of ``step`` rows INTO the one table (the same builder, the same rows).
    None = not built (stage 1, off, a module without the row builder, a builder that returns other rows than asked): the caller fills the lazy
    table as before."""
    if int(rope_off) <= 0 or int(max_ctx) <= 0 or not stage_rope_window_on():
        return None
    layers = getattr(layer_model, "layers", None)
    if layers is None:
        return None
    from flliper.srt.layers.rotary_embedding import lazy_cos_sin_cache as LZ

    w = RopeWindow()
    rows = int(max_ctx) + 1
    done = set()
    try:
        for l in attn:
            rope = getattr(layers[int(l)], "rotary_emb", None)
            if rope is None or id(rope) in done:
                continue
            orig = getattr(rope, "cos_sin_cache", None)
            if orig is None or not hasattr(rope, "_build_cos_sin_rows"):
                raise ValueError(f"layer {int(l)}: the rotary module has no row builder")
            win = torch.empty((rows, int(orig.shape[1])), device=orig.device, dtype=orig.dtype)
            st = max(1, int(step))
            for a in range(0, rows, st):
                e = min(rows, a + st)
                part = rope._build_cos_sin_rows(int(rope_off) + a, int(rope_off) + e, device=orig.device, dtype=orig.dtype)
                if tuple(part.shape) != (e - a, int(orig.shape[1])):
                    raise ValueError(f"layer {int(l)}: the builder returned {tuple(part.shape)} for rows {int(rope_off) + a}..{int(rope_off) + e}")
                win[a:e] = part
                del part
            member = rope in LZ._LAZY_MODULES
            w.saved.append((rope, orig, getattr(rope, "_lazy_cos_sin", None), bool(member), int(getattr(rope, "_formhp_stage_filled", 0) or 0)))
            if member:
                LZ._LAZY_MODULES.discard(rope)     # no per-batch / event fill reaches the window (it would grow it to the absolute row)
            rope._lazy_cos_sin = None
            rope.cos_sin_cache = win
            rope._formhp_stage_filled = int(win.shape[0])   # (434): the indexer reads no device max and grows nothing
            w.rows = int(win.shape[0])
            w.mib += float(win.numel() * win.element_size()) / (1 << 20)
            done.add(id(rope))
        if not w.saved:
            return None
        try:
            LZ._refresh_min_filled()
        except Exception:  # noqa: BLE001
            pass
        return w
    except Exception as exc:  # noqa: BLE001 -- named; the lazy table is filled as before
        w.restore()
        logger.warning("%s STAGE ROPE window not built (%s: %s): the stage fills the lazy table to offset + max_ctx as before", MARK, type(exc).__name__, exc)
        return None


def stage_runner(mr: Any, req_pool: Any, allocator: Any) -> Any:
    """A shallow copy of the worker's model runner over the stage's request pool + token allocator (the KV pool stays the worker's, its
    StagePools hooks route the stage layers), and the attention backend built on THAT copy -- the backend factory of the runner
    (``_get_attention_backend``: the hybrid GDN + QSA backend of the model, as the host builds it) reads the copy's pools at construction.
    form_a_dcp_wiring builds only the QSA full-attention backend on a worker (QwenSparseAttnBackend) -- the stage's GDN layers need the hybrid."""
    import copy

    srun = copy.copy(mr)
    srun.req_to_token_pool = req_pool
    srun.token_to_kv_pool_allocator = allocator
    if getattr(allocator, "kvcache", None) is None and hasattr(allocator, "get_kvcache"):
        try:
            allocator.kvcache = getattr(mr, "token_to_kv_pool", None)
        except Exception:  # noqa: BLE001 -- an allocator that takes no attribute keeps its own answer
            pass
    srun.attn_backend = _stage_attn_backend(srun)
    return srun


#: formhp-pf2b-stageattn-1124 (98): the stage's hybrid GDN + QSA backend is built WITHOUT the stock full-attention backend that the wrapper replaces.
#: Default on; 0 = the runner's own factory, as before.
STAGE_ATTN_DIRECT_ENV = "FLLIPER_FORMHP_PF2B_STAGE_ATTN_DIRECT"


def _stage_attn_backend(srun: Any) -> Any:
    """(98) The attention backend of a stage runner.

    ``ModelRunner._get_attention_backend`` first builds the backend ``--attention-backend`` names (flashinfer: FlashInferAttnBackend, whose __init__
    takes the process's float workspace -- 384 MiB, ``runtime_context.get_buffer("flashinfer_workspace")``, kept for good) and hands it to
    ``attn_backend_wrapper``, which for a hybrid GDN model with QSA REPLACES it at once (``full_attn_backend = QwenSparseAttnBackend(runner)``): the
    stage never calls it. A Form B worker has no such backend before its first stage build ("form_a_dcp_wiring builds only the QSA full-attention
    backend on a worker"), so the first episode of a boot left 384 MiB on every stage card that no plan had booked: "PDFLIP-SLEEP graph scratch TAGGED:
    flashinfer float workspace 384.0 MiB" at the first ARM (TP1 / TP2), "FORMHP-PF2B LEASE-CAP ... live_cap" 573 -> 171 MiB from the second episode of
    every boot since Z1C09, FORMHP-OOM-POOLS "graph[0.9]=384/384". What it cost: the cut 24/12/12 after a first episode -- "LEND refused:
    Bar1Unavailable: ... 4194304 B contiguous of 285021184 B" (Z1C12, three times) -- and the room a stage card's spills had (Z1C14 / Z1C15: the card
    died with 47 / 29 MiB free). An OOM is an allocation nobody booked -- this one is not booked, it is not made.

    Here the wrapper is called without that backend where it is replaced anyway (hybrid GDN + QSA, not a draft worker); every other model takes the
    runner's factory as before."""
    if (os.environ.get(STAGE_ATTN_DIRECT_ENV, "1") or "1").strip() != "0":
        try:
            from flliper.srt.layers.attention.attention_registry import attn_backend_wrapper
            from flliper.srt.layers.attention.qsa.config import is_qwen_qsa

            if (getattr(srun, "hybrid_gdn_config", None) is not None and not getattr(srun, "is_draft_worker", False)
                    and is_qwen_qsa(srun.model_config.hf_config)):
                srun.prefill_attention_backend_str, srun.decode_attention_backend_str = srun.server_args.get_attention_backends()
                srun.init_new_workspace = False
                be = attn_backend_wrapper(srun, None)
                if not getattr(_stage_attn_backend, "_said", False):
                    _stage_attn_backend._said = True     # type: ignore[attr-defined]
                    logger.info("%s STAGE-ATTN DIRECT: the stage's hybrid GDN + QSA backend is built without the stock full-attention backend the "
                                "wrapper replaces (no flashinfer float workspace on this card; %s=0 = the runner's factory)", MARK, STAGE_ATTN_DIRECT_ENV)
                return be
        except Exception as exc:  # noqa: BLE001 -- anything unexpected: the runner's own factory, as before
            logger.info("%s STAGE-ATTN DIRECT not taken (%s: %s): the runner's factory builds the backend", MARK, type(exc).__name__, str(exc)[:160])
    return srun._get_attention_backend()


def stage_segments(order: Any, me: int, fam: Sequence[bool], aux_ids: Sequence[int] = ()) -> List["_Seg"]:
    """K1: this card's segments over the CANONICAL padded chain (formhp_pf2b_exec.link_segments): route index li = si + pad_in, the input
    link of the first segment comes from padded[li - 1] (the host's empty input segment when pad_in), the output of the last goes to
    padded[li + 1] (the host's output segment) -- the same indices the host's Wire and the V100 use."""
    from flliper.srt import formhp_pf2b_exec as EX

    segs = order.plan_segments()
    padded, pad_in = EX.link_segments(segs)
    rk = OR_RANKS()
    n = len(segs)
    out: List[_Seg] = []
    for sg in order.mine(int(me)):
        li = int(sg.idx) + pad_in
        out.append(_Seg(si=int(sg.idx), li=li, l0=int(sg.l0), l1=int(sg.l1), src=int(rk[padded[li - 1][0]]), dst=int(rk[padded[li + 1][0]]),
                        attn=[l for l in range(sg.l0, sg.l1) if fam[l]], gdn=[l for l in range(sg.l0, sg.l1) if not fam[l]],
                        aux=[int(i) for i in aux_ids if sg.l0 <= int(i) < sg.l1], first=int(sg.idx) == 0, last=int(sg.idx) == n - 1))
    return out


_PARTIAL_SAID: set = set()


def _traced_partial(fn: Callable[..., torch.Tensor], svc: Any) -> Callable[..., torch.Tensor]:
    """z1b28-1115: the owner service's tier partial, with the FIRST exception of each kind logged WITH its traceback and the operands (layer, shapes, dtypes) before it goes up (the pass thread's ``guard`` only
    keeps the exception; a member's owner path ran on a V100 never before, so its first failure must have a cause in the log). Behaviour: unchanged."""
    def run(layer: int, h: torch.Tensor, ids: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        try:
            return fn(layer, h, ids, w)
        except BaseException as exc:  # noqa: BLE001
            key = (int(getattr(svc, "rank", -1)), type(exc).__name__, str(exc)[:80])
            if key not in _PARTIAL_SAID:
                _PARTIAL_SAID.add(key)
                logger.error("%s card=%s rank=%s OWNER PARTIAL failed at layer %s (h %s %s, ids %s %s, w %s %s): %s: %s", MARK, getattr(svc, "card", "?"), getattr(svc, "rank", "?"), int(layer),
                             tuple(h.shape), h.dtype, tuple(ids.shape), ids.dtype, tuple(w.shape), w.dtype, type(exc).__name__, str(exc)[:200], exc_info=True)
            raise
    return run


_ARM_TB_SAID: set = set()


def build_real(order: Any, svc: "WorkerStageService") -> StageBuild:
    """:func:`_build_real` under the stage's parallel view (formhp_pf2b_shells.stage_parallel: the host's attention-TP rank for everything the build reads)."""
    from flliper.srt import formhp_pf2b_shells as _SHP

    with _SHP.stage_parallel():
        return _build_real(order, svc)


def _build_real(order: Any, svc: "WorkerStageService") -> StageBuild:
    """The real ARM on a 3080 in formhp_pf2b_exec's wire format (needs the opened regions, the born arena, the place swap's manifest).
    Raises _ArmRefused naming the step."""
    from flliper.srt import formhp_pf2b_exec as EX
    from flliper.srt import formhp_pf2b_meta as MT
    from flliper.srt import formhp_pf2b_passes as PS
    from flliper.srt import formhp_pf2b_program as PG
    from flliper.srt import formhp_pf2b_regions as RG
    from flliper.srt import formhp_pf2b_sender as SD

    rt, mr, me, host = svc.rt, svc.model_runner, svc.rank, svc.host_rank
    if mr is None:
        raise _ArmRefused(f"{MARK} ARM: no model runner seen yet on this rank")
    b = StageBuild(order=order, passes=None, workers=[])

    def step(name: str, fn: Callable[[], Any]) -> Any:
        _t_step = time.perf_counter()
        try:
            try:
                return fn()
            finally:   # (120) the ARM's steps by name: the host waits for the cards' ARMED before its READY ("armwait 1421" ms, Z1C34)
                _ARM_MS[str(name)] = float(_ARM_MS.get(str(name), 0.0)) + (time.perf_counter() - _t_step) * 1e3
        except _ArmRefused:
            raise
        except Exception as exc:  # noqa: BLE001 -- every step is a named refusal
            key = (int(me), str(name), type(exc).__name__)
            if key not in _ARM_TB_SAID:
                # formhp-pf2b-layerbound-1121 (17): the refusal's text names the step, not the line (Z1B42: 'ARM step stage runner: ZeroDivisionError: integer
                # division or modulo by zero' -- where?). The traceback once per rank, step and kind of exception.
                _ARM_TB_SAID.add(key)
                logger.warning("%s card=%s rank=%d ARM step %s raised %s (traceback once per step and kind): %s", MARK, getattr(svc, "card", "?"), int(me), name,
                               type(exc).__name__, str(exc)[:200], exc_info=True)
            raise _ArmRefused(_nack(name, exc)) from exc

    try:
        dev = rt.device
        L = int(rt.exchange.geometry.layers_per_round)
        W = int(getattr(rt.exchange.geometry, "world", svc.tp_world) or svc.tp_world)
        # every owner a sender: THE geometry of the boot regions (formhp_pf2b_boot: BootWindows.ms = all_owner_geometry, the same object
        # exec's env.ms is -- equal offsets on every rank). A MultiSenderGeometry over the live exchange geometry would refuse itself (its
        # window budget check: owner window 170.4 MB > 167.8 MB at depth 4); the boot geometry lifts that budget to the regions.
        # (369) formhp-pfrelief-phaseblock-1129: the normal prefill's relief block of this card (253 MiB once a relieved window ran) goes before the
        # stage takes its room -- the two phases never run at the same time (Z1E14: "VRAMLEDGER OOM rank=1 ... tried 642 MiB with 505 MiB free")
        def _relief_block_back() -> Any:
            try:
                from flliper.srt.layers.moe import formhp_pf_relief as _PRL

                return _PRL.release_blocks(f"a PF2b stage is built on this card (episode {getattr(order, 'episode', '?')})")
            except Exception as exc:  # noqa: BLE001 -- never a reason to refuse the ARM
                logger.warning("%s ARM step relief block: %s: %s (the block stays)", MARK, type(exc).__name__, str(exc)[:160])
                return (0, 0.0)

        step("relief block", _relief_block_back)
        bw = step("boot windows", lambda: svc.windows_factory(order, None, None, me))
        b.ms = ms = getattr(bw, "ms", None)
        if ms is None:
            raise _ArmRefused(f"{MARK} ARM step geometry: the boot windows carry no multi-sender geometry (formhp_pf2b_boot.BootWindows.ms)")
        b.framed_to = tuple(o for o in ms.owners if o != host)
        segs = order.plan_segments()
        padded, pad_in = EX.link_segments(segs)
        fam = EX._qsa_layers(max(bb for _c, _a, bb in segs))
        # S5a (Ein Code): the SAME owners as the host planned with -- the TP group's ranks + every owner the ARM carries parts for (a V100 owner)
        from flliper.srt import formhp_pf2b_boot as _BT

        tpw = int(getattr(_BT.get(), "tp_world", 0) or W)
        owners = tuple(sorted(set(range(tpw)) | {int(p.owner) for p in (getattr(order, "parts", None) or ())}))
        if getattr(order, "owners", None):
            # formhp-pf2b-layerbound-1121 (18): the ARM's owner cell IS the host's owner set (formhp_pf2b_exec._owner_ranks; in the layer-bound form the stage cards
            # only) -- the region plan of this rank is built over the same set, never over a set this rank derives for itself
            owners = tuple(sorted(int(o) for o in order.owners))
        # (18) the aux routes too (device Z1B43, both 3080s: "ARM step route aux li=2: KeyError: 'no aux route 1 -> 0 (segment 2); routes: []'" -- the
        # host plans them with aux_layers = its capture ids (_region_plan), this rank's plan named none; a stage that carries a capture layer could never arm)
        aux_plan = tuple(EX._aux_ids(mr)) if bool(getattr(order, "aux", False)) else ()
        rp = step("regions", lambda: RG.plan_regions(ms, padded, PG.HandoffLayout(width=int(order.width), depth=int(order.depth)),
                                                     ranks=OR_RANKS(), tp_world=tpw, host=EX.HOST, kv_depth=int(order.kv_depth),
                                                     requests=int(order.max_reqs), qsa=fam, aux_layers=aux_plan, owners=owners))
        step("zero windows", lambda: _zero_own(bw))
        b.passes = PS.EpisodePasses(int(order.width), L, episode=int(getattr(order, "episode", 0)), max_reqs=int(order.max_reqs))
        # formhp-pf2b-layerbound-1121: every stage card computes its block ALONE -- this card answers no request of another stage and serves no
        # window of the host's layers (the 5090 computes them itself); its own MoE is StageMoeLocal over its own block + the episode's pool blocks (below)
        from flliper.srt import formhp_pf2b_lbpool as LBP

        lb = LBP.on()
        b.host_layers = [] if lb else _layers_of(order, host)
        stage_senders = [] if lb else sorted({s.card_rank for s in order.segments if s.card_rank not in (host, me)})
        b.sender_layers = {s: _layers_of(order, s) for s in stage_senders}
        b.owner_count = {s: 0 for s in b.sender_layers}
        if lb and not any(k[0] in ("req", "part") for k in rp.routes):
            # formhp-pf2b-regions-1125 (201): a layer-bound plan with a V100 owner carries no exchange windows (formhp_pf2b_regions.
            # exchange_windows) -- this build never used them in that form (no sender to another owner, no owner service)
            owner_views, part_views = {}, {}
        else:
            owner_views, part_views = step("window views", lambda: SD.whole_window_views(bw, rp, ms, me))
        if b.sender_layers:
            b.owner = step("owner service", lambda: SD.make_owner_service(ms, me, bw.own("req"), part_views, _traced_partial(SD.peer_tier_partial(rt), svc),
                                                                          framed_to=set(b.framed_to), device=dev,
                                                                          episode=int(getattr(order, "episode", 0))))
            if b.owner is not None and not order.mine(me):
                logger.info("%s card=%s rank=%d episode=%d OWNER-SERVICE without a stage segment: answers the request rows of senders %s with this card's expert tier (z1b28 owner-only member / an unused TP rank)",
                            MARK, svc.card, int(me), int(getattr(order, "episode", 0)), sorted(b.sender_layers))
        mine = order.mine(me)
        if not mine:
            return b
        # -- the stage layers ---------------------------------------------------------------------------------------------------------
        layers = sorted(_layers_of(order, me))
        from flliper.srt import formhp_peer_rows as PR
        from flliper.srt import formhp_pf2b_episode as EP
        from flliper.srt import formhp_pf2b_pools as PO
        from flliper.srt import formhp_pf2b_shells as SH

        # BootWindows.manifest(rank) -> bytes, None when empty, ValueError when its crc fails (not all bytes landed yet): NACKs by name
        man = step("dense manifest", lambda: bw.manifest(me) if hasattr(bw, "manifest") else None)
        if man is None:
            raise _ArmRefused(f"{MARK} ARM step dense manifest: no manifest of rank {me} (the host writes it next to the place swap)")
        ep_m, entries = step("dense manifest", lambda: unpack_manifest(_manifest_bytes(man)))
        if int(ep_m) != int(order.episode):
            raise _ArmRefused(f"{MARK} ARM step dense manifest: written for episode {ep_m}, this is {order.episode}")
        geo = PR._ST.get("geo") or {}
        raw = step("dense views", lambda: dense_weights(entries, lambda l: int(geo[int(l)][0]), torch.empty(0, device=dev)))
        pool_ctx = step("stage pool", PR.stage_pool)
        tokens, max_ctx = stage_budget(order)
        # formhp-pf2b-yarnstage-1129 (403) step 2: the episode's staged-YaRN stage (ARM cell -9, word 5) -> the row offset this card's QSA layers add
        # to their RoPE positions; a stage this process has no rotary block for is a named refusal of the ARM (the host runs today's way)
        from flliper.srt import formhp_pf2b_meta as _mt399

        rope_stage = max(1, int(getattr(order, "rope_stage", 1) or 1))
        try:
            rope_off = int(_mt399.rope_offset_for_stage(rope_stage))
        except ValueError as exc:
            raise _ArmRefused(f"{MARK} ARM step yarn stage: {exc}")
        # pf2bswmm-1110: the stage modules are built under the model's dtype on this card, as the model's own construction was
        mdtype = getattr(getattr(mr, "model_config", None), "dtype", None) or getattr(mr, "dtype", None)
        stage_ep = EP.StageEpisode(mr.model, layers, cursor=None, dtype=mdtype, device=dev)
        with pool_ctx:
            def materialize() -> int:
                # (120b) the step's two halves by name: building the modules (their constructors, under the model's dtype on this card) and copying
                # the dense manifest's tensors into them -- "shells 407-634" ms of an ARM's 539-815 (Z1C39), which half is unknown
                _tb = time.perf_counter()
                n = EP.materialize_by_path(mr.model, stage_ep.paths, {}, dtype=mdtype, device=dev)
                _tl = time.perf_counter()
                load_dense_by_path(mr.model, stage_ep.paths, raw)
                if getattr(dev, "type", "cpu") == "cuda":
                    torch.cuda.current_stream(dev).synchronize()      # the ARM's own stream (synchronized before the answer anyway)
                _te = time.perf_counter()
                _ARM_MS["shells: build modules"] = float(_ARM_MS.get("shells: build modules", 0.0)) + (_tl - _tb) * 1e3
                _ARM_MS["shells: copy dense"] = float(_ARM_MS.get("shells: copy dense", 0.0)) + (_te - _tl) * 1e3
                return n

            step("shells", materialize)
            b.teardown.append(lambda: SH.dematerialize_shells(mr.model))
            # (27) the router + the shared expert of every stage layer (a peer's MoE block holds neither)
            _moe_undo = step("moe dense", lambda: materialize_moe_dense(mr.model, layers, raw, dtype=mdtype, device=dev))
            b.teardown.append(lambda: [u() for u in reversed(_moe_undo)])
            hgeo = step("host geometry", lambda: PO.host_geometry(mr.model_config.hf_config, mr.server_args))
            attn = [l for l in layers if fam[l]]
            gdn = [l for l in layers if not fam[l]]
            # the stage's OWN request rows / token slots / GDN state (the Form B worker has no mamba pool, its allocator indexes its own
            # 0-head KV pool): StageReqPool + BumpTokenAllocator; the KV rows through StagePools' hooks into the worker's KV pool
            rpool = StageReqPool(int(order.max_reqs) + 2, max_ctx, device=dev)
            talloc = BumpTokenAllocator(tokens, int(getattr(mr, "page_size", 1) or 1), device=dev)
            kvgeo = None
            if hgeo.kv_dtype == torch.uint8:
                from flliper.srt import formhp_kvint8 as K8

                kvgeo = step("kv int8 geometry", lambda: K8.geometry(int(mr.model_config.get_total_num_kv_heads()),
                                                                     int(mr.model_config.head_dim)))
            _why432 = kv_piece_refusal(tokens, hgeo.kv_row, hgeo.kv_dtype, PR.largest_range(), len(attn), getattr(PR, "pieces_that_fit", None))
            if _why432 is not None:
                raise _ArmRefused(f"{MARK} ARM step pools: {_why432}")
            pools = own_state_pools(PO.StagePools, kvgeo)(attn, gdn, hgeo, tokens=tokens, requests=int(order.max_reqs), device=dev)
            step("pools", lambda: pools.bind(mr.token_to_kv_pool, rpool))
            b.teardown.append(pools.unbind)
            srun = step("stage runner", lambda: stage_runner(mr, rpool, talloc))
            slots = MT.RunnerSlots(srun, max_ctx, scratch_rows=int(order.width))   # part 4c: the padding scratch ordinal needs one width, not max_ctx
            b.teardown.append(slots.release)
            scratch = -1    # V1 runs the stage eager (no graph capture): no scratch request row / token run is taken
            lm = step("layer model", lambda: MT.find_layer_model(mr.model))
            # (441) INSIDE the stage pool: the window tables of a staged-YaRN stage >= 2 (they go with the episode: restored and dropped at the teardown)
            _rwin = step("rope window", lambda: stage_rope_window(lm, attn, int(rope_off), int(max_ctx)))
            if _rwin is not None:
                b.teardown.append(_rwin.restore)
        # pf2b-prefill-1111 part 2: the swap brings no RoPE cache (derivable); fill the stage's own lazy reserves to the episode's
        # deepest position BEFORE the first pass reads them (the indexer skips its own growth on a lazy reserve).
        # formhp-pf2b-endorder-1122 (38): OUTSIDE the stage pool. A cache without a lazy reserve is re-allocated by the fill (rotary_embedding/base.py:
        # ``self.cos_sin_cache = torch.cat(...)``) and stays the MODULE's buffer behind the episode -- inside ``pool_ctx`` it lay in the lent rows.
        # Z1B58: "FORMHP-PEER-ROWS tier=1 REFUSED (NACK) RETURN ... the stage pool still holds 22 MiB (2 block(s))", 960 times;
        # the put-back had written experts over it, the layers never came back, the server answered garbage from then on.
        # (403): a stage >= 2 reads its rows at the stage block's offset -- the reserve is filled to offset + max_ctx (yarn_staged: entering stage f
        # commits every lower block whole plus block f's reached depth; host-preferred rows since 24d7044fe)
        n_rope = len(_rwin.saved) if _rwin is not None else step("rope cache", lambda: _ensure_stage_rope(lm, attn, int(max_ctx) + int(rope_off)))
        if _rwin is not None:
            logger.info("%s STAGE ROPE WINDOW card=%s episode=%s tables=%d rows=%d (%.0f MiB in the stage pool) yarn_stage=%d: rows %d..%d of the staged "
                        "table, read without the offset (%s=0 = the lazy table filled to offset + max_ctx)", MARK, svc.card,
                        int(getattr(order, "episode", 0)), n_rope, int(_rwin.rows), float(_rwin.mib), rope_stage, int(rope_off),
                        int(rope_off) + int(_rwin.rows) - 1, STAGE_ROPE_WINDOW_ENV)
        if n_rope and _rwin is None:     # (442) with a window table this line said "rows=offset + max_ctx ... on the card's normal allocator": not so
            logger.info("%s STAGE ROPE card=%s episode=%s layers=%d rows=%d yarn_stage=%d row_offset=%d (the place swap brings no RoPE cache; the stage "
                        "fills its own, on the card's normal allocator: a re-allocated cache outlives the episode)", MARK, svc.card,
                        int(getattr(order, "episode", 0)), n_rope, int(max_ctx) + int(rope_off), rope_stage, int(rope_off))
        inner = getattr(mr.model, "model", lm)
        hidden = int(getattr(inner, "hidden_size", 2560))
        hc_cols = int(getattr(inner, "hc_count", 4)) * hidden
        dtype = getattr(mr, "dtype", torch.bfloat16)
        aux_ids = EX._aux_ids(mr)
        # -- the MoE sender -----------------------------------------------------------------------------------------------------------
        if lb:
            sec = step("pool table", lambda: LBP.unpack_pool(_manifest_bytes(man)))
            if sec is None:
                raise _ArmRefused(f"{MARK} ARM step pool table: the manifest of rank {me} carries no pool section (the host must run the layer-bound form too: "
                                  f"{LBP.ON_ENV})")
            if int(sec[0]) != int(order.episode):
                raise _ArmRefused(f"{MARK} ARM step pool table: written for episode {sec[0]}, this is {order.episode}")
            n_exp = int(rt.tier_map.host_tables()[0].shape[1])
            table = step("pool table", lambda: LBP.PoolTable(sec[1], n_exp))
            # formhp-pf2b-stagestream-1123 (86): the experts of the stage layers that found no row -- this card lands them itself, in waves out of the
            # shared ring it maps (system RAM), into a block of its stage pool
            ssec = step("stream table", lambda: LBP.unpack_stream(_manifest_bytes(man)))
            stable = wave = None
            # (91) the section itself says "this episode's stage cards run in groups" -- the host writes it (empty) for a card that lands nothing
            # itself whenever another card of the episode does: a block-by-block card BEFORE a grouped one would pile its K/V up the same way
            b.group_episode = ssec is not None
            if ssec is not None and len(ssec[1]):
                if int(ssec[0]) != int(order.episode):
                    raise _ArmRefused(f"{MARK} ARM step stream table: written for episode {ssec[0]}, this is {order.episode}")
                stable = step("stream table", lambda: LBP.StreamTable(ssec[1], n_exp, ssec[2], ssec[3]))
                wave = step("stream block", lambda: stage_stream(stable, dev, rt))
                b.teardown.append(lambda: wave.close())
                b.stream_wave = wave
            b.sender = step("sender", lambda: SD.StageMoeLocal(me, census=LBP.pool_census(rt, table, stable),
                                                               parts=LBP.pool_parts(rt, table, wave, stable), hidden=hidden,
                                                               shared_fn=stage_shared, layers=layers, card=svc.card,
                                                               episode=int(getattr(order, "episode", 0))))
            logger.info("%s card=%s rank=%d episode=%d: stage layers %s..%s computed on this card alone -- %d experts in pool rows of %d foreign layer(s), "
                        "%s, no window to another card", LBP.MARK, svc.card, int(me), int(getattr(order, "episode", 0)), layers[0], layers[-1], table.n,
                        len({p for d in table.by.values() for p in d}),
                        "every expert has a row" if stable is None else
                        f"{stable.n} landed by the card itself per layer and piece (block {stable.block} experts, the shared ring in system RAM)")
        else:
            b.sender = step("sender", lambda: SD.StageMoeSender(ms, me, owner_views=owner_views, inbox=bw.own("part"),
                                                                own_partial=SD.peer_tier_partial(rt), framed_to=set(b.framed_to),
                                                                card=svc.card, episode=int(getattr(order, "episode", 0))))
        wire = StageWire(order, rp, bw, rank=me, tp_world=max(int(W), int(getattr(rp, "world", 0) or 0)), device=dev)
        sl = stage_segments(order, me, fam, aux_ids)
        # formhp-pf2b-layerbound-1121 (30): + 1 request -- a micro-batch narrower than the width (a pass's tail) carries ONE scratch segment behind its real
        # rows (formhp_pf2b_passes._pad_block, part 4c) and that is a request of its own in the stage's batch. Device Z1B54, the FIRST pass whose
        # blocks ran through all three cards: blocks 0-2 computed (3080b, 3080a, K/V home), the padded tail died in the metadata fill:
        # "micro-batch of 2048 rows / 2 requests exceeds the static metadata (2048 / 1)". (The host's own segment runs the real rows only.)
        metas: Dict[int, Any] = {x.si: MT.StageMeta(int(order.width), stage_meta_reqs(order), device=dev, scratch_slot=int(scratch)) for x in sl}
        # every route this card's pass needs, checked now (a missing one = a NACK naming it, never a hang later)
        for x in sl:
            step(f"route hand-in li={x.li}", lambda x=x: wire.receiver("hand", x.li, x.src))
            step(f"route hand-out li={x.li + 1}", lambda x=x: wire.sender("hand", x.li + 1, x.dst))
            if x.attn:
                step(f"route kv li={x.li}", lambda x=x: wire.sender("kv", x.li, 0))
            if x.gdn:
                step(f"route state-out li={x.li}", lambda x=x: wire.sender("state", x.li, 0))
            if x.attn or x.gdn:
                step(f"route state-in li={x.li}", lambda x=x: wire.receiver("state", x.li, 0))
            if x.aux and bool(getattr(order, "aux", False)):
                step(f"route aux li={x.li}", lambda x=x: wire.sender(AUX_KIND, x.li, 0))
        ratio = int(getattr(hgeo, "qsa_ratio", 0) or 0)
        b.runner = _RealStage(b, sl, wire, pools, slots, metas, srun, lm, hc_cols=hc_cols, hidden=hidden, dtype=dtype, ratio=ratio,
                              device=dev, aux_on=bool(aux_ids) and bool(getattr(order, "aux", False)))
        b.runner.card, b.runner.episode = svc.card, int(getattr(order, "episode", -1))
        b.runner.rope_off = 0 if _rwin is not None else int(rope_off)   # (403) the row offset every run_stage adds; (441) a window table starts at the offset: 0
        if lb and (getattr(b, "stream_wave", None) is not None or getattr(b, "group_episode", False)):
            # (87) this card lands experts itself: its micro-batches run in groups, layer by layer (the host collects a group at its end);
            # (91) and so does every other stage card of that episode
            from flliper.srt import formhp_pf2b_lbpool as _LBG

            b.runner.group = int(_LBG.stage_group())
            _sw = getattr(b, "stream_wave", None)
            logger.info("%s card=%s episode=%d: the stage runs %d micro-batch(es) a group LAYER BY LAYER (it lands %d experts itself: once per layer and "
                        "group; %s=1 = block by block)", MARK, svc.card, int(getattr(order, "episode", 0)), b.runner.group,
                        int(_sw.store.table.n) if _sw is not None else 0, _LBG.STAGE_GROUP_ENV)
        b.wire = wire
        b.seg_ranges = [(x.l0, x.l1) for x in sl]
        return b
    except BaseException:
        b.release()
        raise


def OR_RANKS() -> Dict[str, int]:
    from flliper.srt import formhp_pf2b_order as OR

    return dict(OR.RANKS)


def _zero_own(bw: Any) -> None:
    """Zero this rank's own pf2b windows (ARM: nobody writes them between episodes; every chunk / hand-off counter restarts at 0)."""
    z = getattr(bw, "zero_own", None)
    if callable(z):
        z()
        return
    for k in ("req", "part", "hand", "kv", "state", "credit"):
        try:
            bw.own(k).zero_()
        except KeyError:
            continue


def _fstats(link: str, dev: Any) -> Any:
    from flliper.srt import formhp_pf2b_frame as _fr

    return _fr.DeviceFrameStats(link, dev) if getattr(dev, "type", str(dev)) == "cuda" else _fr.FrameStats(link)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the service
# ---------------------------------------------------------------------------------------------------------------------------------------------


def _blk_bytes(x: Any) -> bytes:
    if isinstance(x, (bytes, bytearray, memoryview)):
        return bytes(x)
    if hasattr(x, "pack"):
        return bytes(x.pack())
    return bytes(torch.as_tensor(x).cpu().numpy().tobytes())


def _norm_logits(lr: Any) -> Dict[int, List[Tuple[int, int]]]:
    if lr is None:
        return {}
    items = lr.items() if hasattr(lr, "items") else lr
    return {int(k): sorted((int(o), int(r)) for o, r in v) for k, v in items}


def streams_open() -> bool:
    """formhp-pf2b-layerbound-1121 (32): True while THIS rank has a stage episode whose device streams may hold a wait without a deadline -- built and not
    yet closed. A stage's byte links wait on their stream for the consumer's credit; a host that ended the pass early never writes it, and only the END's
    close releases the waits (END2 P3). Until then nothing on the card's ROUND path may synchronize on those streams -- ``torch.cuda.empty_cache`` waits
    for every recorded stream event. Device Z1B55, rank 2 (py-spy): the round loop stood in ``empty_cache`` <- ``trim_general_cache`` <-
    ``formhp_peer_vram.round_start`` after the host had aborted the pass before taking this card's STATE_OUT; the END record is applied by that very
    loop, so the close never ran -- 'heartbeat silent for 5.5 s', the server hung. Never raises."""
    try:
        svc = _SVC.get("svc")
        if svc is None:
            return False
        if getattr(svc, "built", None) is not None:
            return True
        fut = getattr(svc, "close_fut", None)
        return fut is not None and not fut.done()
    except Exception:  # noqa: BLE001
        return False


def stage_meta_reqs(order: Any) -> int:
    """Requests a stage's static metadata holds per micro-batch: the episode's requests + the one scratch segment a padded block adds (30)."""
    return int(order.max_reqs) + 1


def pass_ordinals(blocks: Sequence[Any]) -> List[Tuple[int, int]]:
    """(request ordinal, its prefix in this pass) in order of first appearance over the pass's blocks -- the batch's request order (a pass's
    blocks cut its rows in row order, every request's rows contiguous), exactly the order of the host's ``for r in reqs`` loops."""
    out: List[Tuple[int, int]] = []
    seen = set()
    for b in blocks:
        for sg in b.segs:
            if int(sg.req) not in seen:
                seen.add(int(sg.req))
                out.append((int(sg.req), int(sg.pos0)))
    return out


def manifest_pass(go: Mapping[str, Any]) -> Any:
    """A DETACHED peer (formhp_detach: no scheduler, no batch) runs the pass from the GO manifest alone: PassBlocks(blocks, logit_rows)."""
    from flliper.srt.formhp_pf2b_passes import PassBlocks
    from flliper.srt.formhp_pf2b_program import ArgBlock

    blocks = list(go.get("blocks") or [])
    if not blocks or len(blocks) != int(go.get("n_blocks", len(blocks))):
        raise StageServiceError(f"{MARK}: a detached stage pass needs the GO manifest (n_blocks {go.get('n_blocks')}, blocks {len(blocks)})")
    blocks = [b if isinstance(b, ArgBlock) else ArgBlock.unpack(_blk_bytes(b)) for b in blocks]
    lr = {int(k): [(int(o), int(r)) for o, r in v] for k, v in (go.get("logit_rows") or {}).items()}
    return PassBlocks(pass_no=int(go.get("pass_no", 0)), blocks=blocks, logit_rows=lr, last=bool(go.get("last")))


def manifest_cuts(go: Mapping[str, Any]) -> List[Tuple[int, int]]:
    """(227) (request ordinal, position) of the blocks the host's manifest flags ``F_SNAP`` (formhp_pf2b_program.snap_cuts); [] = none / a
    GO without its manifest. Never raises: an unreadable manifest is found by :func:`manifest_mismatch` right after."""
    try:
        from flliper.srt.formhp_pf2b_program import ArgBlock, snap_cuts

        blocks = go.get("blocks") if hasattr(go, "get") else None
        if not blocks:
            return []
        return snap_cuts([b if isinstance(b, ArgBlock) else ArgBlock.unpack(_blk_bytes(b)) for b in blocks])
    except Exception:  # noqa: BLE001
        return []


def manifest_mismatch(pb: Any, go: Mapping[str, Any]) -> Optional[str]:
    """GO carries the host's pass manifest (``blocks`` = the argument blocks, packed or ArgBlock; ``logit_rows`` = seq -> [(ordinal, row)]):
    the blocks this rank derived from its OWN batch must equal them BYTE for byte -- a different batch is a named error, never a silent
    mismatch of rows. No manifest in the GO (an older order module): only the count was checked."""
    blocks = go.get("blocks") if hasattr(go, "get") else None
    if not blocks and int(go.get("n_blocks", 0) or 0) > 0:
        blocks = None            # a GO without its manifest (formhp_pf2b_order decodes it as []): the count was checked, nothing more
    if blocks is not None:
        mine = [bytes(b.pack()) for b in pb.blocks]
        theirs = [_blk_bytes(b) for b in blocks]
        if len(mine) != len(theirs):
            return f"{len(mine)} micro-batches here, the GO manifest has {len(theirs)}"
        for i, (a, z) in enumerate(zip(mine, theirs)):
            if a != z:
                return f"micro-batch {i} differs from the GO manifest (this rank seq {pb.blocks[i].seq}, rows {pb.blocks[i].rows})"
    lr = go.get("logit_rows") if hasattr(go, "get") else None
    if lr is not None and (blocks is not None or lr) and _norm_logits(lr) != _norm_logits(pb.logit_rows):
        return f"logit rows differ from the GO manifest (here {_norm_logits(pb.logit_rows)}, host {_norm_logits(lr)})"
    return None


def _drain_current() -> None:
    """The stage thread's end: ITS stream (the stage stream, never the peer's round stream) finishes before the pass returns -- the pass's
    buffers may then be freed / re-used (END, the next pass) without a pending kernel still reading them."""
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.current_stream().synchronize()


from flliper.srt import formhp_pf2b_program as _PGW  # noqa: E402 -- formhp-pf2b-world-1121 (stdlib only)
from flliper.srt import formhp_pendfree as _PFREE  # noqa: E402 -- (230) the event-ordered release (stdlib only at import)


def _card_of_rank(rank: int) -> str:
    """formhp-pf2b-world-1121: the world's card of ``rank`` (was ``{1: "3080a", 2: "3080b"}``); a rank the world does not describe keeps the old ``rank<n>`` label."""
    return {int(r): str(c) for c, r in _PGW.RANKS.items()}.get(int(rank), f"rank{int(rank)}")


class WorkerStageService:
    """One per 3080 worker process. ``rt`` = its FormhpPeerRuntime (the host windows, the tier map, the experts); ``build`` = ARM's builder
    (default :func:`build_real`); ``windows_factory(order, ms, rp, rank)`` -> the boot windows (default formhp_pf2b_boot.get())."""

    def __init__(self, rt: Any, *, rank: int, card: str = "", host_rank: int = 0, tp_world: int = 3,
                 build: Optional[Callable[[Any, "WorkerStageService"], StageBuild]] = None,
                 windows_factory: Optional[Callable[..., Any]] = None, timeout_s: float = 120.0, idle_poll_s: float = 2e-4):
        self.rt, self.rank, self.card = rt, int(rank), card or _card_of_rank(int(rank))
        self.host_rank, self.tp_world = int(host_rank), int(tp_world)
        self.build_fn = build or build_real
        self.windows_factory = windows_factory or self._episode_windows
        #: PF2b regions per episode (formhp_pf2b_epreg): {"episode", "own", "maps", "cfg", "t0"} between LEND and END
        self.lent: Optional[Dict[str, Any]] = None
        self.lease_lines: List[str] = []
        self.close_fut: Any = None
        #: formhp-pf2b-end2-1109 O2 (A12.7): stage threads that outlived ``timeout_s`` -- [(episode, [threads], build)]; END2's K frees their waits,
        #: joins them and withholds the STOP word until they ended
        self.stuck: List[Tuple[int, List[threading.Thread], Any]] = []
        #: R1: episodes whose phase 1 (the close thread K) is running -- the later END RECORD of such an episode is only the channel's ack, it must
        #: not write a STOP word ahead of K
        self._end2_open: Dict[int, bool] = {}
        #: end2-v3: episodes whose phase 1 FAILED on this rank (episode -> why) until the next LEND names the reset; the streams of that work are held
        self._end2_failed: Dict[int, str] = {}
        self.retired_maps: List[Any] = []            # mappings into foreign regions of failed episodes: NEVER unmapped (strong refs)
        self._retired_streams: List[Any] = []
        #: review P1.1 / P5: the HIGHEST episode ever handed to the close thread K (or answered "I hold nothing") -- monotone, never emptied: an END
        #: record of an episode <= it is only the channel's ack (no STOP, no FREED, no post), whatever K's phase is
        self._k_given_max = 0
        #: review P4: the events recorded behind the work of a FAILED episode (the drain's per-stream events, the fence events) -- the reset check asks
        #: ONLY these; a failure that left none is clean=0 for good (a never-recorded event answers query() == True)
        self._k_events: List[Any] = []
        self._retired_events: List[Any] = []
        self._retired_unrecorded = False
        #: review P4: the episode whose stage pass runs NOW (set by run_pass, cleared at its end) and the END records that arrived INSIDE it (applied
        #: at a block edge by apply_control): their teardown waits for the pass end -- K never tears the stage down under a running pass
        self._pass_ep: Optional[int] = None
        self._pass_thread: Optional[int] = None
        self.kept_regions: List[Tuple[int, Any]] = []     # review M3: regions of failed episodes, held for the rest of the boot
        self.errors_this_boot = 0
        self._abort_sticky = False        # set when a pass was handed to K: its stuck stage threads keep seeing "ended" until they are joined
        self._host_by_rounds_said = False  # one-time log that a seat without a TP cursor serves its host layers from its own round loop
        self._seat_lock = threading.Lock()
        self._seat_thread: Optional[threading.Thread] = None   # the seat's own pass thread (a seat whose round loop is not the stage's); one at a time
        self._end_due: Optional[Tuple[int, str, bool]] = None
        from flliper.srt import formhp_pf2b_lbpool as _lbp

        self.timeout_s, self.idle_poll_s = _lbp.timeout_s(_lbp.PASS_TIMEOUT_ENV, float(timeout_s)), float(idle_poll_s)   # formhp-pf2b-layerbound-1121 (22): a setting
        self.model_runner: Any = None
        #: S5a (Ein Code): the card profile of this process (formhp_card_profile; install_seat sets it) and the quiet-window factory of the card's round
        #: loop (``quiet(reason)`` -> a context manager; the builder of a card with a persistent round loop allocates / frees inside one)
        self.profile: Any = None
        self.quiet: Callable[[str], Any] = lambda _reason: contextlib.nullcontext()
        #: what the handshake reply tells the host about QSA on this card (formhp_pf2b_qsa.capable_cards reads qsa / qsa_ring / qsa_why): the compute part's
        #: probe where the profile has one (the 1Cat part of a Volta card), else NAMED as absent (the planner then gives this card no QSA layer)
        self.compute_info: Dict[str, Any] = {}              # the compute part's own handshake words (stage_compute / stage_compute_why)
        self.member_prof: Any = None                        # z1b29: the card profile of a V100 world member (None on every other rank)
        self.member_owner: bool = False                     # z1b28-1115: this member answers OWNER-ONLY (see member_owner_on); the first failure of its owner path turns it back to the seatless reply
        self.vram: Dict[str, Any] = {}                      # z1b27-1115 (V100H): this member's ask socket / driver / total for the host's household, or the NAMED reason it has none (``error``)
        self.vramask: Any = None
        self.seatless: str = ""                             # LA14f: a V100 member PF2b names no stage on = its card name here; its reply is the seatless one (pf2b_stage 0, pf2b_unused_ok 1)
        self.stage_bytes: Optional[Dict[str, Any]] = None   # measured stage numbers (graph_need_mib ...) once the compute part reports them
        self.qsa_info: Dict[str, Any] = {"qsa": 0, "qsa_why": "the stage compute part of this card profile is not wired (formhp_pf2b_compute_1cat, S5a step 4)"}
        self.episode: Optional[int] = None
        self.built: Optional[StageBuild] = None
        self.go: Deque[dict] = collections.deque()
        self.clock = {"passes": 0, "mbs": 0, "pass_ms": 0.0, "host_rounds": 0, "owner_windows": 0}
        self.last_line = ""
        self.arm_async = str(os.environ.get("FLLIPER_FORMHP_PF2B_ARM_ASYNC", "1") or "1").strip().lower() not in ("0", "false", "no", "off")
        self.arm_handle: Any = None

    @property
    def armed(self) -> bool:
        return self.built is not None

    def reply_info(self) -> Dict[str, Any]:
        """The handshake reply's ``pf2b_stage_info`` of this seat (a process without a TP group answers the host's join through it)."""
        info = {"card": self.card, "rank": self.rank, "state": "listening",
                "profile": getattr(self.profile, "name", None), "graph_required": bool(getattr(self.profile, "graph_required", False))}
        info.update(self.qsa_info)
        info.update(self.compute_info)
        # the card's stage numbers for the Hauptverteiler (formhp_pf2b_exec reads stage_bytes.graph_need_mib): what the compute part measured, else -- on a card that
        # must run under graphs -- an explicit 0 with its reason (NOT a seed: a stage that cannot be built records no graph); a card without graphs says nothing
        sb = self.stage_bytes
        if sb is None and bool(getattr(self.profile, "graph_required", False)):
            sb = {"graph_need_mib": 0.0, "graph_src": "none: no stage compute on this card profile yet"}
        if sb is not None:
            info["stage_bytes"] = dict(sb)
        return info

    # -- the control records ---------------------------------------------------------------------------------------------------------------
    def handler(self, op: int, episode: int, payload: Any) -> Optional[str]:
        from flliper.srt import formhp_pf2b_order as OR

        if op == OR.OP_LEND:
            # PF2b regions per episode: open the granted region on a thread of its own (alloc + export + holds + the reply into the host's
            # lease slot); the round boundary is not held -- acked / NACKed by PeerControl once it finished (the deferred answer)
            try:   # formhp-pf2b-layerbound-1121 (Z1B39 episodes 5 / 6: "LEND of episode 5 grants rank 3 nothing" -> NACK -> the episode refused):
                # in the layer-bound form a card without a stage takes no part in an episode -- a LEND that grants this rank nothing is not its record: acked unchanged
                from flliper.srt import formhp_pf2b_lbpool as _lbp

                if _lbp.on() and int(payload.grant(int(self.rank))) <= 0:
                    if not getattr(self, "_lb_nopart_said", False):
                        self._lb_nopart_said = True
                        logger.info("%s card=%s rank=%d: the LEND of episode %d grants this rank nothing -- it takes no part in the layer-bound episode (no region, "
                                    "no service; said once)", MARK, self.card, int(self.rank), int(episode))
                    return None
            except Exception:  # noqa: BLE001 -- an unreadable record goes the way it went
                pass
            if self.built is not None:
                self._end(f"re-lent by episode {episode}")
            self._release_lent(f"re-lent by episode {episode}")
            try:   # formhp-pf2b-epbuf-1123 (70): this card takes part -- it attaches the episode's RAM buffer in the background as soon as the host made it
                from flliper.srt import formhp_pf2b_epbuf as _epb

                _epb.peer_preattach()
            except Exception:  # noqa: BLE001 -- the record's META run attaches then
                pass
            h = OR.StageBuild()
            h.pf2b_episode = int(episode)

            def lend_work() -> None:
                try:
                    r = self._lend(payload, episode)
                    if r:
                        member_owner_failed(self, f"LEND of episode {int(episode)}", r)
                    h.finish(r)
                except BaseException as exc:  # noqa: BLE001 -- the deferred answer carries it as a NACK
                    h.error = exc
                    member_owner_failed(self, f"LEND of episode {int(episode)}", exc)
                    h.finish(_nack("lend", exc))

            threading.Thread(target=lend_work, name="pf2b-stage-lend", daemon=True).start()
            return h
        if op == OR.OP_ARM:
            lent = getattr(self, "lent", None)
            if OR.arm_not_for(payload, self.rank, None if lent is None else lent.get("episode")):
                logger.info("%s card=%s episode=%d ARM skipped: rank %d is no owner of this episode and names no segment, no region lent (armskip)", MARK, self.card, int(episode), int(self.rank))
                return None
            if self.built is not None:
                self._end(f"re-armed by episode {episode}")
            self.go.clear()
            if self.arm_async:
                # the deferred answer of formhp_pf2b_order (C's StageBuild: ``done`` event, ``finish(why)``) -- PeerControl holds it in
                # _inflight and acks / NACKs at the first round boundary after the build finished; the boundary is not held by the build
                h = OR.StageBuild()
                h.pf2b_episode = int(episode)

                def work() -> None:
                    try:
                        h.finish(self._arm(payload, episode))
                    except BaseException as exc:  # noqa: BLE001 -- the deferred answer carries it as a NACK
                        h.error = exc
                        h.finish(_nack("build", exc))

                self.arm_handle = h
                threading.Thread(target=work, name="pf2b-stage-arm", daemon=True).start()
                return h
            return self._arm(payload, episode)
        if op == OR.OP_END:
            why = str(payload.get("reason_name", payload.get("reason", "end"))) if isinstance(payload, dict) else "end"
            end2 = bool(isinstance(payload, dict) and payload.get("end2"))
            if self._pass_ep is not None and int(episode) >= int(self._pass_ep):
                # review P4: an END record applied at a block edge INSIDE a stage pass (apply_control at the first host layer of a block): nothing is
                # torn down under the running pass -- the teardown is due at its end; the control ack goes out now (the quittance is the STOP word)
                self._end_due = (int(episode), why, end2)
                return None
            return self._apply_end(int(episode), why, end2)
        if self.built is None or self.episode != int(episode):
            return None                                   # a GO of an episode this rank never armed: ack unchanged
        if op == OR.OP_GO:
            self.go.append(dict(payload))
            return None
        return f"{MARK}: unknown op {op}"

    def _apply_end(self, episode: int, why: str, end2: bool) -> Optional[str]:
        """The END of ``episode`` at a point where no stage pass runs: the two-phase detach (END2 flag + this process's page) or today's synchronous
        teardown (A11)."""
        if end2 and self._end2_ready():
            # formhp-pf2b-end2-1109 A12.4: the two-phase END -- the round thread only DETACHES (O(1), no device call) and the control ack goes at once;
            # the teardown, the fence, the unmap and the STOP word run on the close thread (K)
            return self._end2_apply(int(episode), why)
        if self.built is None or self.episode != int(episode):
            if self.lent is not None and int(self.lent.get("episode", -1)) == int(episode):
                self._release_lent(why)
            return None                                   # an END of an episode this rank never armed: ack unchanged
        try:
            self._end(why)
        finally:
            self._release_lent(why)       # Review F2: the lent region goes back even when the stage's teardown raised (the host's room must not stay occupied)
        return None

    # -- PF2b regions per episode (formhp_pf2b_epreg) --------------------------------------------------------------------------------------
    def _lend(self, payload: Any, episode: int) -> Optional[str]:
        """LEND (own thread): the granted region opened, held as every card, the host's region mapped, the reply in the host's lease slot ->
        None (ack) or the named refusal."""
        from flliper.srt import formhp_pf2b_boot as BT
        from flliper.srt import formhp_pf2b_epreg as EPR

        cfg = BT.get()
        if not getattr(cfg, "per_episode", False):
            return f"{MARK} LEND: this rank has no per-episode region config ({BT.why_not()})"
        if getattr(self, "member_prof", None) is not None:
            member_region_driver(self, cfg)      # z1b29: a V100 world member opens its region through its card profile's driver (pin), not the dma-buf one
        why = self._end2_reset(int(episode))
        if why:
            return why
        prev = self.close_fut
        if prev is not None:
            prev.result(timeout=60.0)     # the last episode's region is freed before this one is allocated (raises by name on a hang)
        t0 = time.perf_counter()
        try:
            own, maps = EPR.peer_open(cfg, payload, me=self.rank)
        except Exception as exc:  # noqa: BLE001 -- the host refuses the episode by name (today's path)
            logger.warning("%s card=%s episode=%d LEND refused: %s: %s", MARK, self.card, int(episode), type(exc).__name__, exc)
            return _nack("lend", exc)
        self.lent = {"episode": int(episode), "own": own, "maps": maps, "cfg": cfg, "t0": time.monotonic(),
                     "open_ms": (time.perf_counter() - t0) * 1e3}
        # formhp-pf2b-lendclock-1126 (256): the LEND's whole time on this card and its parts. Z1D49 (ba4ea04dd3) episode 3: "LEASE card=3080a ... held_s=24.09"
        # against "card=v100a ... held_s=23.25" with "hold_ms=11.7" / "2.0" -- the V100 held its region 0.84 s later ("lendwait 868"; "ACK-LAT record 3168 4:
        # ... seat0=16.6, seat1=16.5, seat2=709.8, seat3=709.1" in Z1D47), and its ARM's "boot windows 674" (the other owners' regions mapped) against the
        # 3080a's "boot windows 20": the time looks like the pin driver's map of a foreign BAR1 slice (276.5 MiB of the 5090 here), not a wait. This says it.
        logger.info("%s card=%s episode=%d LENT region=%.1f MiB hold_ms=%.1f held_as=%s host_mapped=1 open_ms=%.1f (own region %.1f | host map %.1f for %.1f MiB | "
                    "reply %.1f)%s", EPR.MARK, self.card, int(episode), own.nbytes / float(1 << 20), own.hold_ms,
                    ",".join(str(w) for w in sorted(own.offsets)) or "-", float(self.lent["open_ms"]), own.hold_ms, float(getattr(own, "map_ms", 0.0)),
                    float(getattr(own, "map_mib", 0.0)), float(getattr(own, "reply_ms", 0.0)),
                    " [host map KEPT from the episode before, formhp-pf2b-v100mapkeep-1126]" if getattr(own, "map_kept", False) else "")
        return None

    def _end2_reset(self, episode: int) -> Optional[str]:
        """End2-v3 §3 / review P4: a new episode's LEND finds failed episodes of this rank: the SIDE state is reset (never the word: FAILED(e) binds e)
        after a NON-blocking check over the events recorded behind the failed work (O(1) ``query()`` each; never a stream query: a stream carries later
        work, and a never-recorded event answers True). Unfinished or unrecordable -> the LEND is refused by name AND this rank says FAILED(e') on the
        page (kept="freed" = "I hold nothing of e'"): the host counts it per (card, episode) at the end of that episode (a hanging card is out after at
        most 3 episodes). None = go."""
        if not self._end2_failed:
            return None
        from flliper.srt import formhp_pf2b_end2 as E2

        clean = not self._retired_unrecorded
        for ev in self._retired_events:
            try:
                clean = clean and bool(ev.query())
            except Exception:  # noqa: BLE001 -- a poisoned context
                clean = False
        fe = max(self._end2_failed)
        logger.warning("%s ERROR-RESET card=%s rank=%d failed_episode=%d at_episode=%d clean=%d errors_this_boot=%d", "FORMHP-PF2B-END2", self.card,
                       self.rank, fe, int(episode), int(clean), self.errors_this_boot)
        if not clean:
            if int(episode) > self._k_given_max:
                self._k_given_max = int(episode)
            E2.note_failed(int(episode), f"reset refused: episode {fe} work not proven finished", kept="freed")
            return f"{MARK} LEND refused: episode {fe} of this rank still has unfinished work"
        self._end2_failed.clear()
        self._retired_events.clear()
        self._retired_streams.clear()
        return None

    def _release_lent(self, why: str) -> None:
        """END (the round boundary that applies it -- the stage was torn down before): unmap the partners, free the own region; one
        FORMHP-PF2B-LEASE line of this card."""
        lent, self.lent = self.lent, None
        if not lent:
            return
        from flliper.srt import formhp_pf2b_epreg as EPR
        from flliper.srt import formhp_pf2b_lease as LS

        own = lent.get("own")
        held_s = max(0.0, time.monotonic() - float(lent.get("t0", time.monotonic())))

        def close() -> None:
            # never on the round thread: unregister / unmap / free may wait on the device, and the round stream may sit in a flag wait (H1)
            ms, errs = EPR.close_episode(lent["cfg"].driver(), own, lent.get("maps") or {})
            line = (f"{LS.MARK} card={self.card} episode={lent['episode']} mib={own.nbytes / float(1 << 20) if own else 0.0:.1f} "
                    f"hold_ms={getattr(own, 'hold_ms', 0.0):.1f} held_s={held_s:.2f} release_ms={ms:.1f} why={why}"
                    + (f" release_errors={len(errs)} first={errs[0]}" if errs else ""))
            self.lease_lines.append(line)
            logger.info(line)

        self.close_fut = _close_pool().submit(close)

    # -- formhp-pf2b-end2-1109 A12: the two-phase END (STOP -> FREE) on this 3080 ---------------------------------------------------------------
    _end2_said = False

    def _end2_ready(self) -> bool:
        """The END carries the END2 flag: this process needs the END2 page (the board's) registered as THIS rank -- else the A11 path, named once."""
        from flliper.srt import formhp_pf2b_end2 as E2

        if E2.page() is not None and E2.rank() == self.rank:
            return True
        if not self._end2_said:
            self._end2_said = True
            logger.error("%s card=%s rank=%d: the END carries the END2 flag but this process has no END2 page (registered rank %s) -- the A11 path "
                         "of before, END2 is off here", E2.MARK, self.card, self.rank, E2.rank())
        return False

    def _end2_apply(self, episode: int, why: str) -> Optional[str]:
        """END(e) with the END2 flag at the round boundary (the ROUND thread: O(1), no device call): the armed stage and the lent region of ``e`` (or
        older) are detached and handed to the close thread K; a rank with nothing of ``e`` says so through the same pool when K is busy, at once when K
        is idle. An END of an episode <= the highest one ever given to K (a mid-pass END and its later record; a channel resend; a late END after the
        next LEND) is only the channel's ack (review P1.1 / P5): no STOP, no FREED, no post. The handler returns None: the control ack goes out now."""
        from flliper.srt import formhp_pf2b_end2 as E2

        if int(episode) <= self._k_given_max:
            return None
        snap = self._end_detach() if (self.built is not None and (self.episode is None or int(self.episode) <= int(episode))) else None
        lent = None
        if self.lent is not None and int(self.lent.get("episode", -1)) <= int(episode):
            lent, self.lent = self.lent, None
        if snap is None and lent is None:
            if self.close_fut is not None and not self.close_fut.done():
                # I-1 / I-2: K still works on an OLDER episode -- this rank's verdict for ``episode`` must come AFTER its verdict on that one: it goes
                # through the same one-thread pool (FIFO), never straight from the round thread (review P1.2: the shortcut only with K idle)
                self._k_given_max = int(episode)
                E2.begin(int(episode))
                self._end2_open[int(episode)] = True
                self.close_fut = _close_pool().submit(self._end2_foreign, int(episode), why)
                return None
            self._k_given_max = int(episode)
            self._end2_hold_nothing(int(episode), why)
            if self.kept_regions:                 # (451) never on the round thread: the free is a device call
                self.close_fut = _close_pool().submit(self._end2_release_kept, int(episode))
            return None
        stuck, self.stuck = self.stuck, []
        self._k_given_max = int(episode)
        self._end2_open[int(episode)] = True
        E2.begin(int(episode))
        self._k_given_t = time.perf_counter()        # (168) the STOP line names how long the close waited for K
        # formhp-pf2b-abortclose-1126 (283): the build goes to K in a BOX that K empties before its FREE wait -- the pool's work item and K's
        # frames hold the arguments for as long as K runs, and K waits for the quorum of EVERY writer's STOP there
        self.close_fut = _close_pool().submit(self._end2_close, int(episode), why, [snap] if snap is not None else None, lent, stuck)
        return None

    def _end2_hold_nothing(self, episode: int, why: str) -> None:
        """A rank that holds nothing of ``episode`` (never lent / its LEND was NACKed / nothing armed): STOP, and FREED -- "I hold no region of e" (P6)."""
        from flliper.srt import formhp_pf2b_end2 as E2

        # formhp-pf2b-keptlate-1201 (451): a rank with a FAILED episode behind it proves that work finished BEFORE it says STOP for a later
        # episode -- also for one it took no part in (the LEND's reset never ran then). Its STOP of a later episode is what lets every owner
        # free the regions kept for the failed one (formhp_pf2b_end2.late_proven). Not proven: FAILED for this episode (kept="freed"), no STOP.
        if E2.kept_late_on() and self._end2_failed and max(self._end2_failed) < int(episode):
            bad = self._end2_reset(int(episode))
            if bad:
                logger.warning("%s card=%s rank=%d episode=%d: no STOP for an episode this rank holds nothing of -- %s "
                               "(formhp-pf2b-keptlate-1201)", E2.MARK, self.card, self.rank, int(episode), bad)
                return
        if E2.note_stop(int(episode)):
            E2.note_freed(int(episode))
        logger.info("%s STOP card=%s rank=%d episode=%d why=%s drain_ms=0.0 fence_ms=0.0 fenced=0 unmapped=0 stuck=0 stop=ok freed=none", E2.MARK,
                    self.card, self.rank, int(episode), why)

    def _end2_foreign(self, episode: int, why: str) -> None:
        try:
            self._end2_hold_nothing(episode, why)
        except BaseException as exc:  # noqa: BLE001 -- review P3.4: no open episode without a verdict
            self._end2_verdict_or_failed(int(episode), exc, held=False)
            raise
        finally:
            self._end2_open.pop(int(episode), None)
        self._end2_release_kept(int(episode))

    def _end2_release_kept(self, at_episode: int) -> int:
        """formhp-pf2b-keptlate-1201 (451), K: the regions this rank KEPT for failed episodes are freed once EVERY rank of the world has written
        the STOP of a later episode (formhp_pf2b_end2.late_proven: nothing of the failed episode is queued anywhere any more). Asked at the
        end of every later close; not proven yet (a rank's STOP of this episode is still under way): the next close asks again. -> regions
        freed. Never raises."""
        try:
            from flliper.srt import formhp_pf2b_end2 as E2
            from flliper.srt import formhp_pf2b_epreg as EPR

            pg = E2.page()
            if not self.kept_regions or pg is None or not E2.kept_late_on():
                return 0
            ranks = range(int(pg.world))
            stay, n = [], 0
            for ent in list(self.kept_regions):
                e, own = int(ent[0]), ent[1]
                if own is None or e >= int(at_episode) or not E2.late_proven(pg, ranks, e):
                    stay.append(ent)
                    continue
                mib = float(getattr(own, "nbytes", 0) or 0) / float(1 << 20)
                ms, errs = EPR.free_own(own)
                n += 1
                logger.warning("%s KEPT-RELEASED card=%s rank=%d episode=%d at_episode=%d mib=%.1f release_ms=%.1f%s -- every rank wrote the "
                               "STOP of a later episode: nothing of episode %d is queued anywhere, the region is freed (%s=0 = kept for the "
                               "rest of the boot; formhp-pf2b-keptlate-1201)", E2.MARK, self.card, self.rank, e, int(at_episode), mib, ms,
                               f" release_errors={len(errs)} first={errs[0]}" if errs else "", e, E2.KEPT_LATE_ENV)
            self.kept_regions[:] = stay
            return n
        except Exception as exc:  # noqa: BLE001 -- named: the regions stay kept, as before
            logger.warning("%s card=%s: the release of kept regions raised (%s: %s) -- they stay kept", MARK, self.card, type(exc).__name__,
                           str(exc)[:160])
            return 0

    def _end2_verdict_or_failed(self, episode: int, exc: BaseException, held: bool) -> None:
        """Review P3.4: an exception between ``begin(e)`` and the verdict -- if this rank has not given a verdict for ``e`` yet it says FAILED(e) (the
        safe direction; ``held`` = a region of ``e`` stays held, else "I hold nothing"). Never raises."""
        try:
            from flliper.srt import formhp_pf2b_end2 as E2

            p = E2.page()
            if p is not None and E2.rank() == self.rank and max(p.verdict(self.rank)) < int(episode):
                logger.error("%s card=%s rank=%d episode=%d: an exception before the verdict: %s: %s -- FAILED written (never an open episode without a "
                             "verdict)", E2.MARK, self.card, self.rank, int(episode), type(exc).__name__, exc)
                E2.note_failed(int(episode), f"exception: {type(exc).__name__}", kept="kept" if held else "freed")
                self._end2_failed[int(episode)] = f"{type(exc).__name__}: {str(exc)[:120]}"
            elif p is not None and E2.rank() == self.rank and p.freed(self.rank) < int(episode) and p.kept(self.rank) < int(episode):
                # the verdict stands (STOP written) but the owner's answer is missing: a region stays held (KEPT), nothing held says FREED -- J never waits
                (E2.note_kept if held else E2.note_freed)(int(episode))
        except Exception:  # noqa: BLE001
            pass

    # -- R1: a END that arrives INSIDE a stage pass --------------------------------------------------------------------------------------------
    def _end_seen(self) -> bool:
        """The checkpoint read (stage threads, the host-layer loop, the exchange's liveness hook): has the HOST announced an ABORT / CANCEL END of the
        episode whose pass runs now? One CPU load of the END2 page's END_SEQ word -- no device read, no sync, no poll of its own. False without an
        END2 page for this rank, outside a pass, and for a DONE / BREAK END (those find no pass in flight). Reads ``_pass_ep`` (review P4), never the
        ``episode`` a record detach may have cleared."""
        from flliper.srt import formhp_pf2b_end2 as E2

        if self._abort_sticky:
            return True
        p = E2.page()
        e = self._pass_ep if self._pass_ep is not None else self.episode
        return bool(p is not None and e is not None and E2.rank() == self.rank and p.end_seq() >= E2.ep(e) and p.end_abort())

    def _ended_mid_pass(self, episode: int, threads: List[threading.Thread], b: StageBuild, errors: List[BaseException]) -> bool:
        """After the pass body: the host announced an ABORT / CANCEL END and (a) a checkpoint ended a thread of the pass (:class:`_PassEnded` /
        :class:`FormhpPassEnded` among ``errors``) or (b) stage threads still wait -> phase 1 starts NOW from here (O(1) detach; living stage threads
        go to K as ``stuck``: it frees their waits, joins them, drains, fences, unmaps, writes STOP). The END record itself is applied at the next
        round boundary (the pass left the cursor on its boundary) -- nothing is spun on here. A normal pass whose END(DONE) merely arrived while its
        threads join is NOT this (review A2: ``_end_seen`` is False for DONE). True = ended here."""
        from flliper.srt import formhp_pf2b_end2 as E2
        from flliper.srt.layers.moe.formhp_exchange import FormhpPassEnded

        alive = [t for t in threads if t.is_alive()]
        hit = any(isinstance(x, (_PassEnded, FormhpPassEnded)) for x in errors)
        if not (self._end_seen() and (hit or alive)):
            return False
        t0 = time.perf_counter()
        if alive:
            self.stuck.append((int(episode), alive, b))
        self._pass_ep = None                         # the pass is over for the teardown rule (P4): the detach below may run
        self._abort_sticky = True                    # the stage threads handed to K keep seeing "ended" (they stop at their next block edge)
        # formhp-pf2b-abortcheckpoint-1201 (450): the abort word of a stage that keeps its OWN waits (a V100 stage: device kernels gated by a
        # word in pinned HOST memory, CudaOps.request_abort = one host store, no device call) is set HERE, before the close goes to K.
        # Z1E78 (addda16d63) 01.12., v100b had failed its pass (a test's failure), the host ended the pass 53 ms later: v100a
        # "PASS-ABORT ... at=checkpoint stage_threads_alive=1", "1 stage(s) of this card got the abort word", "STOP
        # card=v100a ... steps_ms[start 29777 | join 15 | drain 0 | teardown 2644 ...]" -- the host's put-back waited for that STOP
        # ("SWITCH back ... back_ms=31978.1 [3080<->3080 30063.8 ...]", "FORWARD-HANG ... 30.0s"). Two stack dumps of the rank inside those
        # 30 s: K stood at the FIRST statements of _end2_close_body ("self._k_events = []": the events of the close
        # before go, a device call), the stage thread in _run <- queue_block <- _send <- _framed_payload (a host-to-device copy behind the
        # arrival wait of a block that never comes; the wait kernel's cap is 30 s). (283) sets the word inside K -- behind the statement K
        # stood at. With v100a failed and v100b waiting: "start 1963". Only for an END that found the pass in flight (this method is nothing
        # else); idempotent, K sets it again. A 3080 stage has no such word: 0.
        n_ab = 0
        if abort_at_checkpoint_on():
            try:
                n_ab = int(getattr(b, "abort_waits", lambda: 0)() or 0)
            except Exception:  # noqa: BLE001 -- a release never raises: K sets the word behind its first statements, as before
                n_ab = 0
        self._end2_apply(int(episode), "ended mid-pass (END announced on the board)")
        logger.info("%s PASS-ABORT card=%s rank=%d episode=%d at=checkpoint stage_threads_alive=%d errors=%d handoff_ms=%.2f", E2.MARK, self.card,
                    self.rank, int(episode), len(alive), len(errors), (time.perf_counter() - t0) * 1e3)
        if n_ab:
            logger.info("%s card=%s rank=%d episode=%d PASS-ABORT: %d stage(s) of this card got the abort word AT THE CHECKPOINT -- their queued "
                        "device waits end now, before the close thread's first device call (%s=0 = by the close thread only; "
                        "formhp-pf2b-abortcheckpoint-1201)", E2.MARK, self.card, self.rank, int(episode), n_ab, ABORT_AT_CHECKPOINT_ENV)
        return True

    def _join_or_end(self, episode: int, threads: List[threading.Thread], b: StageBuild, errors: List[BaseException], deadline: float) -> bool:
        """formhp-pf2b-passjoin-1124 (103): wait for the pass's threads -- and see the host's ABORT while waiting. -> True = ended mid-pass here.

        The join was one wait until the pass timeout (FLLIPER_FORMHP_PF2B_PASS_TIMEOUT_S, 900 s on the rig): ``_ended_mid_pass`` was asked ONCE, right
        after the threads started. Z1C21 (12db326583): the host aborted the episode's first pass one second after its GO; both stage cards'
        pass threads stood behind the wait for a block that never came, their main threads in this join -- neither applied the END ("END2 STOP" came
        from the two idle V100 seats only), and the host's put-back waited "90 s" per card for a ROWS answer, the request hung 3 min. Here the join
        runs in slices of 20 ms; between them one CPU load of the END word (``_end_seen``: no device read) -- an announced abort hands the living
        threads to the END's close thread at once (``_ended_mid_pass``: it frees their waits and joins them), as the checkpoint path does."""
        for t in threads:
            while t.is_alive():
                left = deadline - time.monotonic()
                if left <= 0:
                    return False
                t.join(min(left, PASS_JOIN_SLICE_S))
                if t.is_alive() and self._end_seen() and self._ended_mid_pass(int(episode), threads, b, errors):
                    return True
        return False

    @contextlib.contextmanager
    def _end_liveness(self):
        """While the host-layer loop of a stage pass runs, the exchange's spin liveness hook also answers "the host announced an abort of this
        episode" (:class:`PassEndedReason` -> ``FormhpPassEnded``): the blocked spin on the host's next request ends within one liveness slice instead
        of at its deadline. The hook is the existing one; it answers ONLY on the round thread that runs the pass and only about the host
        (review A3: other threads' spins on this exchange are not ended by it)."""
        from flliper.srt.layers.moe.formhp_exchange import PassEndedReason

        ex = getattr(self.rt, "exchange", None)
        if ex is None or not hasattr(ex, "liveness"):
            yield
            return
        prev = ex.liveness
        host = int(getattr(getattr(ex, "geometry", None), "host_rank", 0))
        me = threading.get_ident()

        def live(cp: int) -> Optional[str]:
            if threading.get_ident() == me and int(cp) == host and self._end_seen():
                return PassEndedReason(f"the host ended episode {self._pass_ep} (END2 board word)")
            return prev(cp) if prev is not None else None

        ex.liveness = live
        try:
            yield
        finally:
            ex.liveness = prev

    def _drain_streams(self, b: Optional[StageBuild]) -> List[Any]:
        """Every stream whose queued work may still write into a foreign region: the stage stream, the ARM stream, the owner service's chains, the
        senders' streams AND the RECEIVER chains of the wires (review P2: their streams land arrivals and write CREDITS into the sender's region over
        BAR1; before the fix only ``.stream`` of a cache object was taken, a receiver has ``.chain.stream``). De-duplicated; pure Python."""
        streams: List[Any] = [getattr(self, "_stage_stream", None), getattr(self, "_arm_stream", None)]
        if b is not None:
            streams += [getattr(ch, "stream", None) for ch in (getattr(b.owner, "chains", None) or {}).values()]
            for w in (b.wire, getattr(b.runner, "wire", None)):
                for obj in list((getattr(w, "cache", None) or {}).values()):
                    streams.append(getattr(obj, "stream", None))
                    streams.append(getattr(getattr(obj, "chain", None), "stream", None))
        out, seen = [], set()
        for st in streams:
            if st is not None and id(st) not in seen:
                seen.add(id(st))
                out.append(st)
        return out

    def _sync_streams(self, streams: List[Any]) -> int:
        """An event (blocking) behind everything queued on each stream, synchronized -- no kernel of this rank still writes into a foreign region.

        formhp-pf2b-abortdrain-1124 (132b): ``release`` (the END's close thread: the stage builds' ``release_waits``) is called again and again
        while an event is not through. Z1C52 (6ead2502fb), the host aborted a pass of five pieces (an OOM of its own); py-spy dump
        of the LAST stage card 8 s later (tmp/dump_z1c52_1a_tp2.txt): no stage thread left, "pf2b-region-close_0": synchronize
        (streams.py:254) <- _sync_streams <- _end2_drain <- _end2_close_body -- parked for good behind a device wait the stage thread had
        queued AFTER the close thread's release (a block's results for a host that takes nothing any more: the wait has no deadline but the
        link's 240 s); the first stage card: "STOP ... stop=ok" at once. The host: "the 3080 <-> 3080 way back raised FormhpControlError:
        table record 1763 not acked by every peer 10.0 s", "BACK(episode end) of card 2 incomplete: done 0 of 5259 ... waiting 5195", 90 s.
        The same card position in Z1C45 (3 min) and Z1C36. The bound is the END fence; behind it the blocking wait, as before."""
        if not (torch.cuda.is_available() and torch.cuda.is_initialized()):
            return 0
        evs = []
        for st in streams:
            if not hasattr(st, "cuda_stream"):
                continue
            ev = torch.cuda.Event(blocking=True)
            ev.record(st)
            evs.append(ev)
            self._k_events.append(ev)               # review P4: only RECORDED events are asked at the reset
        n_rel = 0
        release = getattr(self, "_drain_release", None)      # set by the END's close thread around its drain (the methods' signatures stay)
        if release is not None and evs:
            from flliper.srt import formhp_pf2b_exec as EX

            t_end = time.monotonic() + EX.end_fence_s()
            while time.monotonic() < t_end and not all(ev.query() for ev in evs):
                try:
                    release()
                except Exception:  # noqa: BLE001 -- a release never raises
                    pass
                n_rel += 1
                time.sleep(ABORT_RELEASE_SLICE_S)
            if n_rel > 1:
                logger.info("%s card=%s rank=%d: the drain of %d stream(s) released the stage's waits %d time(s) until they were through "
                            "(still open: %d; formhp-pf2b-abortdrain-1124)", MARK, getattr(self, "card", "?"), int(getattr(self, "rank", -1)),
                            len(evs), n_rel, sum(1 for ev in evs if not ev.query()))
        for ev in evs:
            ev.synchronize()
        return len(evs)

    def _end2_drain(self, b: Optional[StageBuild]) -> int:
        """K, STOP step "drain": :meth:`_drain_streams` then :meth:`_sync_streams`. -> streams drained."""
        return self._sync_streams(self._drain_streams(b))

    def _end2_close(self, episode: int, why: str, snap: Any, lent: Optional[Dict[str, Any]], stuck: List[Tuple[int, List[threading.Thread], Any]]) -> None:
        """The K job: :meth:`_end2_close_body` under the P3.4 rule -- an exception that escapes before the verdict is FAILED(e), the region (if any) held."""
        try:
            self._end2_close_body(episode, why, snap, lent, stuck)
        except BaseException as exc:  # noqa: BLE001
            if lent is not None:
                self.kept_regions.append((int(episode), lent.get("own")))
            self._end2_verdict_or_failed(int(episode), exc, held=lent is not None)
            self._end2_open.pop(int(episode), None)
            raise

    def _end2_close_body(self, episode: int, why: str, snap: Any, lent: Optional[Dict[str, Any]], stuck: List[Tuple[int, List[threading.Thread], Any]]) -> None:
        """K (the close thread of this process, never the round thread): phase 1 STOP, then phase 2 FREE (A12.4).

        Order of phase 1: release every queued wait of the stage (P3: ALWAYS, idempotent -- a chain parked on an arrival that never comes would hang the
        drain for ever, cuStreamWaitValue has no deadline) -> join the stuck stage threads -> drain every stream incl. the receiver chains (P2) ->
        teardown -> read-back fence of every mapping -> unmap -> STOP. A failure BEFORE the fence completed WITHHOLDS the STOP word (P7): the owners keep
        their regions, named -- the V100 does the same."""
        from flliper.srt import formhp_pf2b_end2 as E2
        from flliper.srt import formhp_pf2b_epreg as EPR
        from flliper.srt import formhp_pf2b_exec as EX

        # (283) ``snap`` arrives boxed ([(build, episode, clock)]; a bare tuple from an older caller is taken as it is)
        box = snap if isinstance(snap, list) else None
        if box is not None:
            snap = box[0] if box else None
        stuck_n = sum(1 for _e, ths, _b in stuck for t in ths if t.is_alive())
        self._k_events = []
        fenced_ok = False
        drain_ms = fence_ms = 0.0
        fenced, maps, errs = 0, {}, []
        # formhp-pf2b-stopsteps-1124 (168): where the close's time goes. Z1C74 (085ec6a9e0), a test abort with (165) and
        # (167): both 3080 ended their stage at once ("the stage threads' waits were released 1 more time(s) until they ended (alive now:
        # 0)", the stage's summary line) -- and wrote "STOP ... drain_ms=154.5 fence_ms=0.2 ... stuck=1 stop=ok" 10 s later, the
        # host "waited 10001 ms for the STOP of the stage cards [1, 2]". drain and fence are the only steps the line timed.
        _ks = [("queued", float(getattr(self, "_k_given_t", 0.0) or 0.0)), ("start", time.perf_counter())]
        stop_written = False
        try:
            builds = [sb for _e, _ths, sb in stuck]
            if snap is not None and all(snap[0] is not x for x in builds):
                builds.append(snap[0])
            for sb in builds:
                try:
                    sb.release_waits()
                except Exception:  # noqa: BLE001
                    pass
            # formhp-pf2b-landabort-1128 (309): an END while a V100 stage's weight landing still waits on its lane -- the episode was refused /
            # cancelled BEFORE its first pass (the first pass joins the landing), the weights will never come. Z1D80 (d25530bf3b),
            # v100b had refused the ARM, the host cancelled ("FORMHP-PF2B-RUN episode=1 refused: ARM refused by a peer (NACK)", "V100W state
            # ... no sender attached (the job was not started)"): v100a "BULK landing STARTED ... 37 chunk(s)", "BULK landing
            # FAILED rank=3 episode=1 after 29898 ms: AttributeError: 'NoneType' object has no attribute 't' (wait status 1 ...)",
            # "STOP card=v100a ... steps_ms[... teardown 32103 ...]" -- its residents' RETURN ran and the host's
            # forward of today's path ended the server ("the residents of a V100's lent tail are not home within 20.0 s").
            # (283) ended the waits only for an episode that ended INSIDE a pass; nothing of a pass is queued behind a landing's waits.
            landing = False
            for sb in builds:
                try:
                    landing = landing or bool(getattr(sb, "landing_pending", lambda: False)())
                except Exception:  # noqa: BLE001 -- a stand-in build: nothing pending
                    pass
            if int(stuck_n or 0) > 0 or str(why or "").startswith("ended mid-pass") or landing:
                # formhp-pf2b-abortclose-1126 (283): an episode that ended INSIDE a pass -- a V100 stage's own waits end NOW. Z1D66 (b7e98e2b82),
                # the host aborted in a 64-block pass: v100b (the stage the 5090 feeds; its sender stood in the credit wait for
                # the 3080 behind it, which had ended) "STOP card=v100b ... steps_ms[start 1943 | join 15 | drain 0 | teardown 30561 | ...]" --
                # the teardown's stream sync sat out the wait kernel's 30-s cap (CudaOps.wait_s; in every normal episode: "teardown
                # 431-489"). The gate's abort word ends every queued wait at once ("M1"); nobody set it at an END -- only the NEXT episode's
                # start did ((198)). Never at a normal END: the pass's last writes are queued behind its waits.
                n_ab = 0
                for sb in builds:
                    try:        # a build without the call (a stand-in, an older form) has no waits of its own: nothing
                        n_ab += int(getattr(sb, "abort_waits", lambda: 0)() or 0)
                    except Exception:  # noqa: BLE001 -- a release never raises; the teardown's own bound decides
                        pass
                if n_ab:
                    logger.info("%s card=%s rank=%d episode=%d why=%s: %d stage(s) of this card got the abort word -- their queued device waits "
                                "end now instead of at their cap (formhp-pf2b-abortclose-1126%s)", E2.MARK, self.card, self.rank, episode, why, n_ab,
                                "; a weight landing still waited on its lane: formhp-pf2b-landabort-1128" if landing else "")
            threads = [t for _e, ths, _b in stuck for t in ths]
            t_end = time.monotonic() + EX.end_fence_s()
            # formhp-pf2b-abortrelease-1124 (132): the release above frees the waits that are QUEUED now. A stage thread freed from one wait goes
            # on to its next (the block's results: a credit wait for a consumer that has ended; the next block's take: an arrival that never
            # comes) -- and nobody frees that one: it stands until the link's own deadline. Z1C45 (939b7aa07b), the host aborted in
            # the pass's second piece (an OOM of its own): "PASS-ABORT card=3080b ... stage_threads_alive=1" -> "STOP card=3080b ... stuck=1"
            # 41 s later; "PASS-ABORT card=3080a ... stage_threads_alive=1" and no STOP at all in the 3 min after it ("top_thread=pf2b-stage
            # [17920]:0.996", the card idle) -- the host's put-back: "BACK(episode end) of card 1 incomplete: done 0 of 5283", twice 90 s.
            # While a stage thread of the ended pass lives, the waits are released AGAIN every slice (release_waits never waits and is
            # idempotent, P3); the threads see the END at their next checkpoint.
            n_again = 0
            while any(t.is_alive() for t in threads) and time.monotonic() < t_end:
                for t in threads:
                    if t.is_alive():
                        t.join(min(ABORT_RELEASE_SLICE_S, max(0.0, t_end - time.monotonic())))
                        break
                if any(t.is_alive() for t in threads):
                    n_again += 1
                    for sb in builds:
                        try:
                            sb.release_waits()
                        except Exception:  # noqa: BLE001
                            pass
            if n_again:
                logger.info("%s card=%s rank=%d episode=%d why=%s: the stage threads' waits were released %d more time(s) until they ended "
                            "(alive now: %d; formhp-pf2b-abortrelease-1124)", E2.MARK, self.card, self.rank, episode, why, n_again,
                            sum(1 for t in threads if t.is_alive()))
            if any(t.is_alive() for t in threads):
                # (156) WHICH wait holds the thread: every not-finished link of every chain of the ended builds, named with its word's value
                logger.warning("%s card=%s rank=%d episode=%d STUCK-WAITS behind %d release pass(es): %s (formhp-pf2b-stuckwaits-1124)", E2.MARK,
                               self.card, self.rank, episode, n_again, stuck_waits_text(builds))
                logger.warning("%s STOP card=%s rank=%d episode=%d why=%s stuck=%d stop=withheld", E2.MARK, self.card, self.rank, episode, why,
                               sum(1 for t in threads if t.is_alive()))
                for t in threads:
                    t.join()
            t_d = time.perf_counter()
            _ks.append(("join", t_d))

            def _release_all() -> None:      # (132b) every build of the ended episode: the queued waits freed again while the streams drain
                for sb_ in builds:
                    try:
                        sb_.release_waits()
                    except Exception:  # noqa: BLE001
                        pass

            self._drain_release = _release_all
            try:
                self._end2_drain(snap[0] if snap is not None else None)
            finally:
                self._drain_release = None
            drain_ms = (time.perf_counter() - t_d) * 1e3
            _ks.append(("drain", time.perf_counter()))
            if snap is not None:
                try:
                    # (32) on the STAGE's stream: whatever the teardown reads from the card must not queue behind the round loop's flag waits on the
                    # default stream (they have no deadline)
                    with self._stage_stream_ctx()():
                        self._end_teardown(snap[0], why, snap[1], snap[2])
                except Exception as exc:  # noqa: BLE001 -- the release of the stage's own objects: named, the fence below still decides
                    logger.error("%s card=%s rank=%d episode=%d teardown failed: %s: %s", E2.MARK, self.card, self.rank, episode, type(exc).__name__, exc)
            maps = dict((lent or {}).get("maps") or {})
            t_f = time.perf_counter()
            _ks.append(("teardown", t_f))
            if lent is not None and maps:
                cfg = lent["cfg"]
                drv, dev = cfg.driver(), getattr(cfg, "device", None)
                evs = [EPR.fence(drv, m, dev) for _r, m in sorted(maps.items())]
                self._k_events += [ev for ev in evs if ev is not None]
                # (148) the fence waits behind whatever this rank queued through the mapping -- a credit wait of a hand-over the card behind
                # will never take stands there until the link's own deadline: Z1C59 "STOP card=3080b ... drain_ms=0.1
                # fence_ms=9626.4" (its close thread in cuEventSynchronize <- FenceEvent.synchronize, tmp/dump_z1c59_1a_tp2_nativ.txt).
                # The builds' waits are released again while a fence is not through, bounded by the END fence; then the blocking wait.
                live_f = [ev for ev in evs if ev is not None and hasattr(ev, "query")]
                t_fe, n_fr = time.monotonic() + EX.end_fence_s(), 0
                while live_f and time.monotonic() < t_fe:
                    try:
                        if all(ev.query() for ev in live_f):
                            break
                    except Exception:  # noqa: BLE001 -- a fence without a query: the blocking wait below
                        break
                    _release_all()
                    n_fr += 1
                    time.sleep(ABORT_RELEASE_SLICE_S)
                if n_fr > 1:
                    logger.info("%s card=%s rank=%d episode=%d: the fence released the stage's waits %d time(s) until it was through "
                                "(formhp-pf2b-abortdown-1124)", E2.MARK, self.card, self.rank, episode, n_fr)
                for ev in evs:
                    if ev is not None:
                        ev.synchronize()
                        fenced += 1
                fence_ms = (time.perf_counter() - t_f) * 1e3
            fenced_ok = True
            _ks.append(("fence", time.perf_counter()))
            if stop_first_for(why, stuck_n):
                # formhp-pf2b-stopfirst-1124 (169): the STOP word goes out HERE -- behind the completed fence, in front of the unmap.
                E2.note_stop(episode)
                stop_written = True
                _ks.append(("word", time.perf_counter()))
            if lent is not None and maps:
                errs = EPR.unmap_all(drv, maps)
            _ks.append(("unmap", time.perf_counter()))
        except BaseException as exc:  # noqa: BLE001
            if not fenced_ok:
                # review P7 / M3 / end2-v3: the drain / fence did not complete -- NO STOP word; FAILED for THIS episode on the END2 page only (kept="kept"
                # with a region of episode e, else "freed" = "I hold nothing"); NOTHING is unmapped or freed (an unmap under running work is an MMU fault
                # that kills the decode context): the region, the mappings and the streams are held with strong references for the rest of the boot
                logger.error("%s card=%s rank=%d episode=%d STOP step failed BEFORE the fence completed: %s: %s -- STOP WITHHELD (FAILED); this rank's "
                             "own region is KEPT, its mappings are retired", E2.MARK, self.card, self.rank, episode, type(exc).__name__, exc)
                if lent is not None:
                    self.kept_regions.append((int(episode), lent.get("own")))
                    self.retired_maps += list((lent.get("maps") or {}).values())
                try:
                    self._retired_streams += self._drain_streams(snap[0] if snap is not None else None)
                except Exception:  # noqa: BLE001
                    pass
                self._retired_events += list(self._k_events)
                if not self._k_events:
                    self._retired_unrecorded = True          # review P4: no recorded event behind the failed work -> clean=0 for good, named at the reset
                self.errors_this_boot += 1
                self._end2_failed[int(episode)] = f"{type(exc).__name__}: {str(exc)[:120]}"
                E2.note_failed(int(episode), self._end2_failed[int(episode)], kept="kept" if lent is not None else "freed")
                self._end2_open.pop(int(episode), None)
                if sticky_cuda(self._end2_failed[int(episode)]):
                    logger.error("%s FAILED card=%s rank=%d episode=%d kept=%s retired_maps=%d errors_this_boot=%d sticky=1 context_lost (a CUDA error that poisons "
                                 "the context: this card's decode is NOT promised to go on; the host counts the card)", E2.MARK, self.card, self.rank,
                                 int(episode), "kept" if lent is not None else "freed", len(self.retired_maps), self.errors_this_boot)
                else:
                    logger.error("%s FAILED card=%s rank=%d episode=%d kept=%s retired_maps=%d errors_this_boot=%d sticky=0 (decode goes on; the host counts the card)",
                                 E2.MARK, self.card, self.rank, int(episode), "kept" if lent is not None else "freed", len(self.retired_maps), self.errors_this_boot)
                return
            logger.error("%s card=%s rank=%d episode=%d unmap failed after the fence: %s: %s -- STOP written", E2.MARK, self.card, self.rank, episode,
                         type(exc).__name__, exc)
        if not stop_written:
            E2.note_stop(episode)
            _ks.append(("word", time.perf_counter()))
        self._end2_open.pop(int(episode), None)
        logger.info("%s STOP card=%s rank=%d episode=%d why=%s drain_ms=%.1f fence_ms=%.1f fenced=%d unmapped=%d stuck=%d stop=ok%s%s", E2.MARK,
                    self.card, self.rank, episode, why, drain_ms, fence_ms, fenced, len(maps) - len(errs), stuck_n,
                    f" unmap_errors={len(errs)} first={errs[0]}" if errs else "", stop_steps_text(_ks))
        # formhp-pf2b-abortclose-1126 (283): NOTHING of the ended stage is referenced from here on. The FREE below waits for the STOP of every
        # writer of this rank's region -- and this frame (and the pool's work item: the box) held the builds through that wait: their state
        # pool and request pool lie in the lent rows, and the host's ROWS RETURN is refused while a tensor lives there. Z1D66:
        # both 3080 wrote STOP at :37 and stood 22.6 s in the quorum wait for v100b ("FREE card=3080a ... quorum_ms=22578.1") -- 2243 x
        # "PEER-ROWS tier=1 REFUSED (NACK) RETURN: the stage pool still holds 94 MiB (3 block(s))" ("LEFTOVER ... 54.0MiB <- State.temporal |
        # 2.4MiB <- StageReqPool.req_to_token"), the last one in the second of the FREE; the host's 20-s bound ended the server two seconds
        # later ("the partner cards did not take their lent layers back within 20.0 s"). In a normal episode the same hold lasts the 2.3 s of
        # the quorum (one refused RETURN each). The region itself stays K's until the quorum (``lent``): that is what the wait is for.
        sb = snap = None        # noqa: F841 -- the loop's last build and the detached snapshot
        if box is not None:
            del box[:]
        try:
            del builds[:]
            del threads[:]
        except NameError:       # the close failed before they were made
            pass
        del stuck[:]
        if lent is not None:
            self._end2_free(episode, why, lent)
        self._end2_release_kept(int(episode))        # (451) kept regions of EARLIER failed episodes: every rank proved itself clean since?

    def _end2_free(self, episode: int, why: str, lent: Dict[str, Any]) -> None:
        """K, phase 2 FREE: this rank's region is freed when EVERY writer of it shows STOP >= ``episode`` on the page (quorum); a dead writer ->
        the region is KEPT (a hanging process with a live context may still have DMA into it)."""
        import math

        from flliper.srt import formhp_pf2b_end2 as E2
        from flliper.srt import formhp_pf2b_epreg as EPR
        from flliper.srt import formhp_pf2b_exec as EX
        from flliper.srt import formhp_pf2b_lease as LS
        from flliper.srt.layers.moe import formhp_ack_bell as B

        own, page = lent.get("own"), E2.page()
        writers = sorted(own.offsets) if own is not None else []
        t_q = time.perf_counter()

        def pred() -> bool:
            return page.quorum(writers, episode).wake()

        def warn() -> None:
            logger.warning("%s WAIT card=%s rank=%d episode=%d missing=%s after_s=%g", E2.MARK, self.card, self.rank, episode,
                           page.quorum(writers, episode).missing, EX.end_fence_s())

        bell = B.Bell(page.sem_addr(self.rank), keep=page)
        w0 = int(B.TOTALS["wakes"])
        try:
            if not B._wait_until_sem(pred, EX.end_fence_s(), bell):
                warn()
                B._wait_until_sem(pred, math.inf, bell)
        except B.BellBroken:    # the rank bell failed: the poll of before (named), still without an abort
            logger.warning("%s card=%s rank=%d: the rank bell failed -- polling for the quorum", E2.MARK, self.card, self.rank)
            if not EX._wait_until(pred, EX.end_fence_s()):
                warn()
                EX._wait_until(pred, 1e9)
        wakes = int(B.TOTALS["wakes"]) - w0
        quorum_ms = (time.perf_counter() - t_q) * 1e3
        q = page.quorum(writers, episode)
        mib = (own.nbytes / float(1 << 20)) if own is not None else 0.0
        if not q.ok:
            E2.note_kept(episode)
            self.kept_regions.append((int(episode), own))       # strong reference: never freed, never reused
            logger.error("%s KEPT card=%s rank=%d episode=%d dead=%s failed=%s order=%s mib=%.1f -- the region is NOT freed (a writer died or FAILED "
                         "its drain / fence; its work may still write into it)", E2.MARK, self.card, self.rank, episode, q.dead, q.failed, q.order, mib)
            return
        held_s = max(0.0, time.monotonic() - float(lent.get("t0", time.monotonic())))
        ms, errs = EPR.free_own(own)
        E2.note_freed(episode)
        logger.info("%s FREE card=%s rank=%d episode=%d writers=%s quorum_ms=%.1f wakes=%d mib=%.1f", E2.MARK, self.card, self.rank, episode,
                    writers, quorum_ms, wakes, mib)
        line = (f"{LS.MARK} card={self.card} episode={lent['episode']} mib={mib:.1f} hold_ms={getattr(own, 'hold_ms', 0.0):.1f} "
                f"held_s={held_s:.2f} release_ms={ms:.1f} why={why} end2=1 quorum_ms={quorum_ms:.1f}"
                + (f" release_errors={len(errs)} first={errs[0]}" if errs else ""))
        self.lease_lines.append(line)
        logger.info(line)

    def _episode_windows(self, order: Any, ms: Any, rp: Any, rank: int) -> Any:
        """ARM's windows: per episode the lent region + the host's mapping (LEND) + the other TP owners mapped from the ARM's cells; the
        emergency switch (FLLIPER_FORMHP_PF2B_EPISODE_REGIONS=0): the boot windows of before."""
        from flliper.srt import formhp_pf2b_boot as BT
        from flliper.srt import formhp_pf2b_epreg as EPR

        cfg = BT.get()
        if not getattr(cfg, "per_episode", False):
            return _boot_windows(order, ms, rp, rank)
        lent = self.lent
        if lent is None or int(lent.get("episode", -1)) != int(getattr(order, "episode", -2)):
            raise RuntimeError(f"no region lent for episode {getattr(order, 'episode', '?')} (LEND missing or of episode "
                               f"{None if lent is None else lent.get('episode')})")
        return EPR.peer_windows(cfg, order, me=int(rank), own=lent["own"], maps=lent["maps"])

    def _arm(self, payload: Any, episode: int) -> Optional[str]:
        """Build the episode (the round boundary or the thread "pf2b-stage-arm"): None = armed, else the named refusal. On the card the build
        runs on its OWN stream and that stream is synchronized before the answer: zeroing the windows, the weight copies and the pool
        allocations never queue behind the peer's round stream (its flag waits wait for the host), and the stage stream later finds them done."""
        try:
            _t225 = time.perf_counter()
            with self._arm_stream_ctx() as arm_st:
                built = self.build_fn(payload, self)
                _t225b = time.perf_counter()
                if arm_st is not None:
                    arm_st.synchronize()
            _arm_total = ((_t225b - _t225) * 1e3, (time.perf_counter() - _t225b) * 1e3)
        except _ArmRefused as exc:
            logger.warning("%s card=%s episode=%d ARM refused: %s", MARK, self.card, int(episode), exc)
            member_owner_failed(self, f"ARM of episode {int(episode)}", exc)
            return str(exc)
        except Exception as exc:  # noqa: BLE001 -- a builder failure is a refusal, never a dead peer loop
            logger.warning("%s card=%s episode=%d ARM refused: %s", MARK, self.card, int(episode), _nack("build", exc))
            member_owner_failed(self, f"ARM of episode {int(episode)}", exc)
            return _nack("build", exc)
        self.clock = {"passes": 0, "mbs": 0, "pass_ms": 0.0, "host_rounds": 0, "owner_windows": 0}
        if built.sender is not None:
            built.sender.reset()
        self.episode = int(episode)
        self.built = built
        self._abort_sticky = False
        logger.info("%s card=%s episode=%d ARMED segments=%s host_layers=%d foreign_senders=%s async=%d", MARK, self.card, int(episode),
                    [(s.idx, s.l0, s.l1) for s in payload.mine(self.rank)], len(built.host_layers), sorted(built.sender_layers),
                    int(self.arm_handle is not None and getattr(self.arm_handle, "pf2b_episode", None) == int(episode)))
        try:   # formhp-pf2b-v100arm-1125 (225b): the ARM's WHOLE time on every card -- the V100 seats printed no step line at all (Z1D27: the host
            # waited ~2 s for them, a 3080 says "ARM steps ms (sum 78-82)"); the steps below are the 3080 build's, this line is every build's
            logger.info("%s card=%s episode=%d ARM total ms: build %.0f | stream sync %.0f (thread %s; named steps %d)%s", MARK, self.card, int(episode),
                        _arm_total[0], _arm_total[1], threading.current_thread().name, len(_ARM_MS), _card_memory_text())
        except Exception:  # noqa: BLE001
            pass
        try:   # formhp-pf2b-armline-1124 (120): where the ARM's time went, by its named steps (an instrument)
            ms = dict(_ARM_MS)
            _ARM_MS.clear()
            if ms:
                logger.info("%s card=%s episode=%d ARM steps ms (sum %.0f): %s", MARK, self.card, int(episode), sum(ms.values()),
                            " | ".join(f"{k} {v:.0f}" for k, v in sorted(ms.items(), key=lambda kv: -kv[1])[:14]))
        except Exception:  # noqa: BLE001
            pass
        return None

    def _end(self, why: str) -> None:
        snap = self._end_detach()
        if snap is not None:
            self._end_teardown(snap[0], why, snap[1], snap[2])

    def _end_detach(self) -> Optional[Tuple[StageBuild, Optional[int], Dict[str, Any]]]:
        """formhp-pf2b-end2-1109 A12.12: the O(1) half of the END on the ROUND thread -- the armed stage is let go of (no GO is taken any more),
        nothing touches a device. -> (build, episode, clock) for :meth:`_end_teardown`, None = nothing was armed."""
        b, self.built = self.built, None
        self.go.clear()
        if b is None:
            return None
        snap = (b, self.episode, dict(self.clock))
        self.episode = None
        return snap

    def _end_teardown(self, b: StageBuild, why: str, episode: Optional[int], clock: Dict[str, Any]) -> None:
        """The other half (A11: on the round thread right after the detach; END2: on the close thread K): the release of the stage, the effect
        line FORMHP-PF2B-STAGE."""
        fb = 0
        sctx = self._stage_stream_ctx()   # the counter reads (DeviceFrameStats.check: .tolist / .item) sync the STAGE stream, never the round's
        try:
            if b.sender is not None:
                with sctx():
                    fb += b.sender.frame_bad()
        except Exception:  # noqa: BLE001 -- an instrument
            pass
        try:
            # (42) which hand-overs of this stage still wait for the receiver's credit (a parked stream holds its recorded payloads in the stage pool)
            if b.wire is not None and hasattr(b.wire, "open_waits"):
                with sctx():
                    _open = b.wire.open_waits()
                logger.info("%s card=%s episode=%s OPEN CREDIT WAITS at the stage's end: %s", MARK, self.card, episode, "; ".join(_open) if _open else "none")
        except Exception as exc:  # noqa: BLE001 -- an instrument
            logger.warning("%s card=%s OPEN CREDIT WAITS not read (%s: %s)", MARK, self.card, type(exc).__name__, str(exc)[:120])
        try:   # (205) before the release: the events are the stage's
            _dcl = getattr(b.runner, "devclock_line", None)
            _ln = _dcl(self.card, episode) if callable(_dcl) else None
            if _ln:
                logger.info(_ln)
        except Exception as exc:  # noqa: BLE001 -- an instrument
            logger.warning("%s card=%s DEVCLOCK not read (%s: %s)", MARK, self.card, type(exc).__name__, str(exc)[:120])
        try:   # (210) the framed links' counters and the receive kernel's time
            if _devclock_on() and b.wire is not None and hasattr(b.wire, "frame_lines"):
                with sctx():
                    for _fl in b.wire.frame_lines(self.card, episode):
                        logger.info(_fl)
        except Exception as exc:  # noqa: BLE001 -- an instrument
            logger.warning("%s card=%s FRAME lines not read (%s: %s)", MARK, self.card, type(exc).__name__, str(exc)[:120])
        _PFREE.poll_if_queued()          # (230) the last payloads' references go before the build (its pools) is released
        errs = b.release()
        c = clock
        stage = {"wait_ms": 0.0, "compute_ms": 0.0, "send_ms": 0.0}
        extra = ""
        if b.runner is not None:
            for k in stage:
                stage[k] = float(b.runner.clock.get(k, 0.0))
            rc = b.runner.clock
            extra = f" kv_out={rc['kv_out']} state_out={rc['state_out']} state_in={rc['state_in']} aux_out={rc['aux_out']}"
            if int(rc.get("send_held", 0) or 0):
                extra += f" send_held={int(rc['send_held'])}"     # (230) home payloads released by an event, not by record_stream
            if int(rc.get("snap_out", 0) or 0):
                extra += f" snap_out={int(rc['snap_out'])}"       # (227) states saved at a mark inside a pass and sent home
            _g228 = getattr(b.runner, "_gate", None)
            if _g228 is not None:      # (228) how often / how long the card's thread waited for the host's collect, and the most blocks that stood
                extra += f" side_gate={_g228.limit} side_waits={_g228.waits} side_wait_ms={_g228.wait_ms:.0f} side_peak={_g228.peak}"
            try:
                with sctx():
                    fb += int(b.wire.frame_bad()) if b.wire is not None else 0
            except Exception:  # noqa: BLE001 -- an instrument
                pass
        for wk in b.workers:
            for k in stage:
                stage[k] += float(wk.clock.get(k, 0.0))
        ranges = list(b.seg_ranges) or [(wk.l0, wk.l1) for wk in b.workers]
        n_seg = len(ranges)
        lay = "".join(f"[{a},{z})" for a, z in ranges) or "-"
        self.last_line = (f"{MARK} card={self.card} episode={episode} why={why} layers={lay} passes={c['passes']} mbs={c['mbs']} "
                          f"wait_ms={stage['wait_ms']:.1f} compute_ms={stage['compute_ms']:.1f} send_ms={stage['send_ms']:.1f} "
                          f"eager={c['mbs'] * n_seg} graphs=0 host_rounds={c['host_rounds']} owner_windows={c['owner_windows']} "
                          f"frame_bad={fb}{extra} teardown_errors={len(errs)}{(' first=' + errs[0]) if errs else ''}")
        logger.info(self.last_line)
        if b.sender is not None:
            logger.info(b.sender.line(episode or 0))

    # -- the worker's forward --------------------------------------------------------------------------------------------------------------
    def await_pass_kind(self, rt: Any) -> str:
        """At the round start while armed: "stage" when a GO was applied, "today" when the host's first request of a normal round is visible
        (records and windows ride the same ordered link: the GO is applied before the request of its pass becomes visible)."""
        from flliper.srt.formhp_worker_forward import _peer_request_pending

        t0 = time.monotonic()
        while True:
            rt.apply_control()
            if self.go:
                return "stage"
            if self.built is None:
                return "today"
            if _peer_request_pending(rt.exchange, rt._cursor.round, 0, 0):
                rt.apply_control()
                return "stage" if self.go else "today"
            if time.monotonic() - t0 > self.timeout_s:
                return "today"                       # the strict deadline error comes from serve_layer's await
            time.sleep(self.idle_poll_s)

    @contextlib.contextmanager
    def _arm_stream_ctx(self):
        dev = getattr(self.rt, "device", None) if self.rt is not None else None
        try:
            cuda = dev is not None and torch.device(dev).type == "cuda"
        except Exception:  # noqa: BLE001 -- a test double's device
            cuda = False
        if not cuda:
            yield None
            return
        st = getattr(self, "_arm_stream", None)
        if st is None:
            st = self._arm_stream = torch.cuda.Stream(device=dev)
        with torch.cuda.stream(st):
            yield st

    @contextlib.contextmanager
    def _pass_pool(self) -> Iterator[bool]:
        """formhp-pf2b-layerbound-1121 (26): the stage pass allocates in this card's STAGE POOL -- the lent rows (formhp_peer_rows: "the transient stage memory
        of PF2b allocates INTO them"), where the episode booked the stage's working memory. Until now only the BUILD ran under ``stage_pool()``; the pass
        thread allocated on the normal allocator, i.e. in the card's free VRAM (3080 before the episode of Z1B49: free 1077 MiB, floor 400, 384 MiB of it
        the stage backend's flashinfer workspace) while 3.4-3.7 GiB of lent rows stood beside it. ``spill=True`` (the plan line is soft
        at run time): the lent tails first, an allocation beyond them comes from cudaMalloc and is COUNTED -- the POOL line after the episode's first pass
        names live / peak / spills / the largest request. The model forward's own pass pool stays out on this thread (formhp_pfpool.stage_exempt).
        No stage pool on this card (a V100 seat lends by release: its freed VRAM is the normal allocator's; a CPU test) -> the normal allocator, said once.
        -> True when the pass runs in the pool."""
        from flliper.srt import formhp_peer_rows as PR
        from flliper.srt import formhp_pfpool as PFP

        try:
            # (45) stage_pass: the pass pool's small segments (torch: tensors <= 1 MiB) come from cudaMalloc, never from a lent row -- what other modules
            # cache at their first use is born on this thread and outlives the episode (Z1B62 / Z1B64: it refused every RETURN of the last stage's card)
            ctx = PR.stage_pool(spill=True, stage_pass=True)
        except Exception as exc:  # noqa: BLE001 -- StageRefused: no lent rows / no allocator on this card
            if not getattr(self, "_pass_pool_said", False):
                self._pass_pool_said = True
                logger.info("%s card=%s episode=%s the stage pass runs on the normal allocator (%s)", MARK, self.card, self.episode, str(exc)[:160])
            yield False
            return
        try:
            with ctx, PFP.stage_exempt():
                yield True
        finally:
            if int(getattr(self, "_pool_lines", 0)) < 3:      # the first passes of the boot: what the stage really takes
                self._pool_lines = int(getattr(self, "_pool_lines", 0)) + 1
                try:
                    PR.pool_line(f"pf2b stage pass card={self.card} episode={self.episode}")
                except Exception:  # noqa: BLE001 -- an instrument
                    pass

    def _stage_stream_ctx(self) -> Callable[[], Any]:
        """The stage thread's OWN compute stream (review H1): without it the stage ran on the device's default stream --
        the one the peer's round queues its flag waits on -- and ``_sync`` / ``_handoff`` / the side stream's ``wait_stream`` (all on the
        CURRENT stream) would wait for the peer's round, which waits for the host, which waits for this stage: a deadlock after enough
        episodes. One stream per service and device, made once; on the CPU a no-op."""
        dev = getattr(self.rt, "device", None) if self.rt is not None else None
        if dev is None or getattr(torch.device(dev), "type", "cpu") != "cuda":
            return contextlib.nullcontext
        st = getattr(self, "_stage_stream", None)
        if st is None:
            st = self._stage_stream = torch.cuda.Stream(device=dev)
        return lambda: torch.cuda.stream(st)

    # Uebergang, wird durch H4 (Owner unter Graph) ersetzt: this starts a Python thread BESIDE the seat's round loop (GIL: the round must not
    # hang on Python). Allowed for now because the pass is eager today anyway; H4 puts the owner service under the graph and this thread goes away.

    def start_seat_pass(self) -> Optional[threading.Thread]:
        """Run the next queued GO as a stage pass on a thread of its own (a seat: the round loop must go on serving). One at a time; returns the running thread, or None when one runs already / nothing is queued."""
        with self._seat_lock:
            t = self._seat_thread
            if (t is not None and t.is_alive()) or not self.go or self.built is None:
                return None
            t = threading.Thread(target=self._seat_pass_main, name=f"pf2b-seat-pass-{self.card}", daemon=True)
            self._seat_thread = t
            t.start()
            return t

    def _seat_pass_main(self) -> None:
        try:
            self.run_pass(self.model_runner, None)
        except BaseException as exc:  # noqa: BLE001 -- named; the round loop of the seat goes on, the host sees the pass fail through its own checks
            self.errors_this_boot += 1
            logger.error("%s card=%s rank=%d episode=%s seat pass failed: %s: %s", MARK, self.card, self.rank, self.episode, type(exc).__name__, str(exc)[:200])

    def seat_pass_running(self) -> bool:
        """A seat pass thread is alive (or a GO is queued for it): the round loop tags its round times with this (FORMHP-V100-ROUND pass=on|off). One attribute read, no lock."""
        t = self._seat_thread
        return bool(t is not None and t.is_alive()) or bool(self.go and self.built is not None)

    def run_pass(self, model_runner: Any, forward_batch: Any) -> int:
        """One stage pass. ``_pass_ep`` / ``_pass_thread`` mark it for the teardown rule (review P4) and the liveness hook (A3); an END record that was
        applied INSIDE it (``_end_due``) takes effect when it is over."""
        self._pass_ep = self.episode
        self._pass_thread = threading.get_ident()
        try:
            return self._run_pass_body(model_runner, forward_batch)
        except BaseException as exc:  # noqa: BLE001 -- the breaker names it, the pass fails as before
            from flliper.srt.layers.moe.formhp_exchange import FormhpPassEnded

            if not isinstance(exc, (_PassEnded, FormhpPassEnded)):      # the host ending the episode is no failure of the owner path
                member_owner_failed(self, f"pass of episode {self.episode}", exc)
            raise
        finally:
            self._pass_ep = self._pass_thread = None
            due, self._end_due = self._end_due, None
            if due is not None:
                self._apply_end(due[0], due[1], due[2])

    def _run_pass_body(self, model_runner: Any, forward_batch: Any) -> int:
        from flliper.srt import formhp_pf2b_passes as PS
        from flliper.srt import formhp_pf2b_sender as SD

        b = self.built
        if b is None or not self.go:
            raise StageServiceError(f"{MARK} card={self.card}: a stage pass without an armed episode / GO")
        go = self.go.popleft()
        t0 = time.perf_counter()
        if forward_batch is None:
            pb = manifest_pass(go)          # a detached peer: the GO manifest IS the pass
        else:
            # (227) the snapshot cuts are the HOST's (its scheduler's marks): read from its manifest, the blocks stay this rank's own derivation
            pb = b.passes.pass_blocks(PS.pass_reqs_from_batch(forward_batch), last=bool(go.get("last")), cut_ordinals=manifest_cuts(go))
        if len(pb.blocks) != int(go.get("n_blocks", len(pb.blocks))):
            raise StageServiceError(f"{MARK} card={self.card} episode={self.episode}: pass {go.get('pass_no')} has {len(pb.blocks)} micro-batches "
                                    f"on this rank, the host announced {go.get('n_blocks')} (the batches differ)")
        why = manifest_mismatch(pb, go)
        if why:
            raise StageServiceError(f"{MARK} card={self.card} episode={self.episode} pass {go.get('pass_no')}: {why}")
        errors: List[BaseException] = []
        threads: List[threading.Thread] = []

        def guard(fn: Callable[[], Any]) -> Callable[[], None]:
            def run() -> None:
                try:
                    fn()
                except BaseException as exc:  # noqa: BLE001 -- joined and raised by name below
                    errors.append(exc)
            return run

        rows = [int(x.rows) for x in pb.blocks]
        if b.owner is not None:
            for s, layers in sorted(b.sender_layers.items()):
                wins = SD.owner_windows(b.ms, self.rank, s, rows, layers, framed_to=set(b.framed_to), start=b.owner_count[s])
                b.owner_count[s] += len(wins)
                self.clock["owner_windows"] += len(wins)
                threads.append(threading.Thread(target=guard(lambda wins=wins: b.owner.arm(wins)), name=f"pf2b-owner<-{s}", daemon=True))
        reqs = None
        sctx = self._stage_stream_ctx()
        if b.runner is not None:
            b.runner.should_stop = self._end_seen          # R1 checkpoint of the real stage (per micro-batch)

            def real() -> None:
                from flliper.srt import formhp_pf2b_shells as _SHP

                # (17) a thread starts with an empty context: the stage's parallel view is entered HERE; (26) the pass allocates in the card's stage pool
                from flliper.srt import formhp_pf2b_exec as _EXC

                with _SHP.stage_parallel(), sctx(), self._pass_pool(), SD.stage_sender_scope(b.sender):
                    with _EXC.sync_census(f"stage pass card={self.card}", int(getattr(b.order, "episode", -1) or -1)):     # (101) an instrument, off by default
                        pass_fail_inject(self.card)        # (441) a test's failure, where the pass computes (nothing without the switch)
                        b.runner.run(pb, reqs)
                    _drain_current()

            threads.append(threading.Thread(target=guard(real), name="pf2b-stage", daemon=True))
        elif b.workers:
            if b.out_worker is not None:
                b.out_worker.out_select = pb.out_select

            def stage() -> None:
                with sctx(), SD.stage_sender_scope(b.sender):
                    for blk in pb.blocks:
                        if self._end_seen():             # R1 checkpoint (micro-batch edge): one CPU load
                            raise _PassEnded(f"{MARK}: the host ended the episode")
                        for wk in b.workers:
                            wk.run_blocks([blk])
                    _drain_current()

            threads.append(threading.Thread(target=guard(stage), name="pf2b-stage", daemon=True))
        for t in threads:
            t.start()
        try:
            if b.host_layers:
                rt = self.rt
                if getattr(rt, "_cursor", None) is not None and hasattr(rt, "serve_layer"):
                    rt._cursor.set_range(b.host_layers)
                    try:
                        with self._end_liveness():
                            for _ in pb.blocks:
                                if self._end_seen():     # R1 checkpoint (micro-batch edge): one CPU load
                                    raise _PassEnded(f"{MARK}: the host ended the episode")
                                for l in b.host_layers:
                                    rt.serve_layer(l)
                                self.clock["host_rounds"] += 1
                    finally:
                        try:
                            rt._cursor.set_range(None)
                        except Exception:  # noqa: BLE001 -- a broken cursor stays broken; the error below names the pass
                            pass
                else:
                    # this seat's runtime carries no TP cursor: its host layers are served by the seat's own round
                    # loop (Exchange), so the pass only runs the owner / stage work
                    if not self._host_by_rounds_said:
                        self._host_by_rounds_said = True
                        logger.info("%s card=%s rank=%d: the host layers of this seat are served by its own round loop "
                                    "(no TP cursor); the pass runs the owner / stage work only", MARK, self.card, self.rank)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)
        if self._ended_mid_pass(int(self.episode if self.episode is not None else -1), threads, b, errors):
            self.clock["passes"] += 1
            self.clock["pass_ms"] += (time.perf_counter() - t0) * 1e3
            return 0
        deadline = time.monotonic() + self.timeout_s
        if self._join_or_end(int(self.episode if self.episode is not None else -1), threads, b, errors, deadline):
            self.clock["passes"] += 1
            self.clock["pass_ms"] += (time.perf_counter() - t0) * 1e3
            return 0
        alive_t = [t for t in threads if t.is_alive()]
        alive = [t.name for t in alive_t]
        if alive:
            # formhp-pf2b-end2-1109 O2 (A12.7): remembered BEFORE the error is raised -- the END's close thread frees their waits, joins them and
            # withholds the STOP word until they ended (a thread that still touches the regions must not be told "stopped")
            self.stuck.append((int(self.episode if self.episode is not None else -1), alive_t, b))
            errors.append(TimeoutError(f"threads {alive} still run after {self.timeout_s:.0f} s"))
        self.clock["passes"] += 1
        self.clock["mbs"] += len(pb.blocks)
        self.clock["pass_ms"] += (time.perf_counter() - t0) * 1e3
        if errors:
            e = errors[0]
            raise StageServiceError(f"{MARK} card={self.card} episode={self.episode} pass {go.get('pass_no')}: {type(e).__name__}: {e}") from e
        return int(sum(rows))


#: formhp-pf2b-stopfirst-1124 (169): the STOP word is written behind the fence and IN FRONT OF the unmap (default on; 0 = the order of before)
STOP_BEFORE_UNMAP_ENV = "FLLIPER_FORMHP_PF2B_STOP_BEFORE_UNMAP"


def stop_before_unmap_on() -> bool:
    """formhp-pf2b-stopfirst-1124 (169): a stage card's STOP word behind its completed read-back fence, before it unmaps the regions.

    Z1C74 (085ec6a9e0), a test abort, (165) and (167) in the image: both 3080 ended their stage in the second of the
    abort -- and wrote STOP 10 s later, the moment the host's wait for those STOPs ran out ("the put-back (episode end) waited 10001 ms for
    the STOP of the stage cards [1, 2] ... missing=[1, 2]"; the same in Z1C56 and Z1C73). py-spy --native 8 s into the wait
    (tmp/dump_z1c74_1a_tp1_nativ.txt, tp2 alike): the close thread in cuMemHostUnregister <- cudaHostUnregister <- unregister_io <-
    release_mapping <- unmap <- unmap_all <- _end2_close_body; the round thread in formhp_peer_loop_wait <- serve_round_prearmed. The
    driver's unregister waits until the card is idle; the card stands in its pre-armed round's wait for the host's next round; the host
    waits for the card's STOP: a circle that only the host's 10-s bound ended.
    The STOP's precondition was the FENCE already (``fenced_ok``: "unmap failed after the fence ... -- STOP written"): every write through
    the mappings is through and read back, the streams are drained, nothing of this rank touches a region again. The unmap that follows
    releases this rank's own view; it ends with the host's next round. Only for an END inside a pass (:func:`stop_first_for`).
    0 = unmap first, as before."""
    return str(os.environ.get(STOP_BEFORE_UNMAP_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def stop_first_for(why: Any, stuck_n: int) -> bool:
    """(169) the STOP in front of the unmap only for an END that found a pass in flight ("ended mid-pass ...", or stage threads handed
    to the close as stuck) -- the case with the circle (the host waits for this STOP before it goes on). An END at a pass boundary keeps
    the order of before (unmap, then STOP: the host does not wait there, the unmap is through at once)."""
    return bool(stop_before_unmap_on() and (int(stuck_n or 0) > 0 or str(why or "").startswith("ended mid-pass")))


def stop_steps_text(marks: Sequence[Tuple[str, float]]) -> str:
    """(168) " steps_ms[queued 0 | join 1 | drain 155 | teardown 3 | fence 0 | unmap 9870 | word 0]" from the close body's marks -- the time
    each step of the STOP took (``queued`` = from the hand-over to K until K began; 0.0 marks an unknown start and is left out). "" for
    fewer than two marks; never raises."""
    try:
        out, prev = [], None
        for name, t in marks:
            if prev is not None and float(prev) > 0.0:
                out.append(f"{name} {max(0.0, float(t) - float(prev)) * 1e3:.0f}")
            prev = t
        return f" steps_ms[{' | '.join(out)}]" if out else ""
    except Exception:  # noqa: BLE001 -- an instrument
        return ""


_CLOSE: Dict[str, Any] = {"pool": None}


def _close_pool():
    """One thread per process for the episode regions' teardown (in order: a LEND of the next episode never races the free of the last)."""
    import concurrent.futures as _cf

    if _CLOSE["pool"] is None:
        _CLOSE["pool"] = _cf.ThreadPoolExecutor(max_workers=1, thread_name_prefix="pf2b-region-close")
    return _CLOSE["pool"]


def _boot_windows(order: Any, ms: Any, rp: Any, rank: int) -> Any:
    """formhp_pf2b_boot.get() (part C's BootWindows: ``own(kind)``, ``view(route, side)``); the dense manifest of this card comes from
    ``manifest(rank)`` on it (a seam: the host writes it next to the place swap)."""
    from flliper.srt import formhp_pf2b_boot as BT

    boot = BT.get()
    if boot is None:
        raise RuntimeError(f"the pf2b regions were not opened at boot ({BT.why_not()})")
    return boot


# ---------------------------------------------------------------------------------------------------------------------------------------------
# process-global: install with the peer runtime, the seam of formhp_worker_route
# ---------------------------------------------------------------------------------------------------------------------------------------------

_SVC: Dict[str, Optional[WorkerStageService]] = {"svc": None}
#: the model runner of this process (formhp_construct.construct_for_model_runner binds it right after the peer runtime's install): a DETACHED
#: peer never reaches worker_route, so this is where its stage service learns the runner (kept for an install that comes later)
_MR: Dict[str, Any] = {"mr": None}


def bind_model_runner(model_runner: Any) -> None:
    """The process's model runner for the stage service (ARM's builder needs it: the model, the pools' templates, the backend factory).
    Called at construction; an install after it takes it over."""
    _MR["mr"] = model_runner
    svc = _SVC["svc"]
    if svc is not None:
        svc.model_runner = model_runner


def install(rt: Any, **kw: Any) -> Optional[WorkerStageService]:
    """Construct + register this worker's service (formhp_worker_forward.install_formhp_peer_runtime). Switch off / an exchange without a
    TP peer rank: None (every ARM refused "no stage service")."""
    if not enabled():
        _SVC["svc"] = None
        return None
    from flliper.srt import formhp_pf2b_order as OR

    rank = int(getattr(rt.exchange, "rank", -1))
    host = int(getattr(rt.exchange.geometry, "host_rank", 0))
    if rank < 0 or rank == host:
        return None
    svc = WorkerStageService(rt, rank=rank, host_rank=host, **kw)
    _member_seat(svc, rt)        # LA13A: a V100 WORLD MEMBER answers as a stage seat of its card (profile, 1Cat builder, boot capture, owner service, reply to the host)
    return _register(svc, "")


MEMBER_REPLY_NAME = "formhp-pf2b-member-r{rank}.json"   # the member's handshake reply for the host's planner (next to the detach board in FLLIPER_FORMHP_SHM_DIR)


def _read_compute_infos(svc: "WorkerStageService") -> None:
    """The compute part's handshake words (QSA probe, stage_compute, stage_bytes) into the service; a no-op on a card whose profile has no 1Cat part (the helper of install_seat's
    inline block, shared with the V100 member's seat -- LA13A on BASIS17O)."""
    if getattr(svc.profile, "kernel_lib", None) != "1cat":
        return
    try:
        from flliper.srt import formhp_pf2b_compute_1cat as C1

        svc.qsa_info = dict(C1.probe_qsa())
    except (ImportError, AttributeError):
        pass       # the compute part is not there (yet): qsa_info stays the named "not wired"
    try:
        from flliper.srt import formhp_pf2b_compute_1cat as C1

        svc.compute_info = dict(C1.stage_compute_info())
        fn = getattr(C1, "stage_bytes_info", None)
        svc.stage_bytes = dict(fn()) if fn is not None else None
    except (ImportError, AttributeError):
        pass


def _member_profile(rank: int, device: Any) -> Any:
    """The card profile of THIS process when it is a V100 WORLD MEMBER (its rank is named in FLLIPER_FOREIGN_RANKS and the profile's kernel library is the 1Cat one); None for a
    3080 / 5090 rank (their install is unchanged, byte for byte)."""
    try:
        from flliper.srt import formhp_card_profile as CP
        from flliper.srt import formhp_vram_ledger as VL

        if int(rank) not in VL._foreign_cards():
            return None
        prof = CP.current(device)
        return prof if getattr(prof, "kernel_lib", None) == "1cat" else None
    except Exception:  # noqa: BLE001 -- no member: the ordinary install
        return None


MEMBER_OWNER_ENV = "FLLIPER_FORMHP_PF2B_MEMBER_OWNER"


def member_owner_on() -> bool:
    """``FLLIPER_FORMHP_PF2B_MEMBER_OWNER`` (z1b28-1115, default ON): a V100 world member PF2b names no stage on answers OWNER-ONLY (``pf2b_owner`` 1, ``pf2b_lease`` 1 + ``pf2b_lease_ver`` = LEASE_VER, still no stage, no
    capture): the host then takes the rank as an owner of the stage episodes -- it answers the foreign senders' request rows with its tier's partial (the owner service), so the experts it holds are not dropped
    from the MoE sums (formhp_pf2b_boot.uncovered_experts). 0 = the seatless reply of LA14f."""
    try:
        # formhp-pf2b-layerbound-1121 (Z1B39 episode 5: "LEND of episode 5 grants rank 3 nothing" -> NACK -> the episode refused): in the layer-bound form
        # a card without a stage takes no part in an episode -- no owner service, no region. The member answers seatless from the start.
        from flliper.srt import formhp_pf2b_lbpool as _lbp

        if _lbp.on():
            return False
    except Exception:  # noqa: BLE001 -- the switch's own answer below
        pass
    return str(os.environ.get(MEMBER_OWNER_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def member_region_driver(svc: "WorkerStageService", cfg: Any) -> str:
    """z1b29-1115: the region driver of a V100 WORLD MEMBER's per-episode config. ``boot_open`` builds the config of every TP rank with the :class:`CudaDriver` (VMM + dma-buf export); on a V100 under the 580 driver the export is a
    stub (boot Z1B28: ``LEND refused: Bar1Unavailable: NV_ESC_EXPORT_TO_DMABUF_FD ... status=0x00000056``). The member's card profile names its own driver (sm70: ``region_driver="pin"`` = :class:`PinDriver`, cuMemAlloc + the barlink
    module's BAR1 pin) -- the one the V100 seat has used since S5a -- so the config gets it here, once, before the first LEND (the END frees through the same ``cfg.driver()``). One line names the transport per member:
    ``region transport=bar1 driver=pin|vmm rank=N``; the host-shm window path of barlink_host is a COLLECTIVE transport (all_reduce / send / recv) and no window path (see the z1b29 test). -> the driver name. Never raises."""
    prof = getattr(svc, "member_prof", None)
    if prof is None:
        return "vmm"
    try:
        from flliper.srt import formhp_card_profile as CP
        from flliper.srt import formhp_pf2b_epreg as EPR

        want = str(getattr(prof, "region_driver", "vmm"))
        done = getattr(cfg, "_member_driver", None)
        if done is None:
            use = want if (want == "pin" and EPR.member_pin_on()) else "vmm"
            if use == "pin":
                bdf = _member_bdf(svc.rank, getattr(svc.rt, "device", None)) or (getattr(cfg, "bdfs", None) or {}).get(int(svc.rank), "")
                cfg.driver_factory = lambda: prof.make_region_driver(CP.no_quiet, bdf)
                cfg._driver = None
            cfg._member_driver = use
            logger.info("%s region transport=bar1 driver=%s rank=%d card=%s bdf=%s (profile %s region_driver=%s, %s=%s)", MARK, "pin (cuMemAlloc + nvidia_v BAR1 pin 240/241, no dma-buf)" if use == "pin" else "vmm",
                        int(svc.rank), svc.card, _member_bdf(svc.rank, getattr(svc.rt, "device", None)) or "?", getattr(prof, "name", "?"), want, EPR.MEMBER_PIN_ENV, "1" if EPR.member_pin_on() else "0")
            done = use
        return str(done)
    except Exception as exc:  # noqa: BLE001 -- the LEND runs with the config as it is; its own failure is named by the breaker
        logger.warning("%s region transport: the member's region driver could not be set (%s: %s) -- the config keeps its driver", MARK, type(exc).__name__, str(exc)[:200])
        return "vmm"


MEMBER_VRAMASK_ENV = "FLLIPER_FORMHP_V100_MEMBER_VRAMASK"


def member_vramask_on() -> bool:
    """``FLLIPER_FORMHP_V100_MEMBER_VRAMASK`` (z1b27-1115, default ON; 0 = the member opens no ask socket, its reply carries no ``vram``, the host's household of the card has no NVML reading as before)."""
    return str(os.environ.get(MEMBER_VRAMASK_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def _member_bdf(rank: int, device: Any) -> str:
    """The PCI bus id of this member's card: the boot gather's (``formhp_pf2b_boot`` config ``bdfs``, every TP rank's BDF, gathered once at boot), else torch's own device properties. '' = unknown."""
    try:
        from flliper.srt import formhp_pf2b_boot as BT

        b = str((getattr(BT.get(), "bdfs", None) or {}).get(int(rank), "") or "")
        if b:
            return b
    except Exception:  # noqa: BLE001 -- the torch property below
        pass
    try:
        props = torch.cuda.get_device_properties(device if device is not None else torch.cuda.current_device())
        pci = getattr(props, "pci_bus_id", None)
        if pci:
            return str(pci)
        dom, bus, dev = getattr(props, "pci_domain_id", None), getattr(props, "pci_bus_id", None), getattr(props, "pci_device_id", None)
        if dom is not None and bus is not None and dev is not None:
            return f"{int(dom):04x}:{int(bus):02x}:{int(dev):02x}.0"
    except Exception:  # noqa: BLE001
        pass
    return ""


def _member_vram_start(svc: "WorkerStageService", rt: Any, *, lib: Any = None, bdf: str = "", shm_dir: str = "", boot_id: str = "") -> Dict[str, Any]:
    """z1b27-1115 (V100H, Plan step 8): a V100 WORLD MEMBER measures its card's free VRAM ON REQUEST, exactly as the V100 peer of the Z1B17 line did (``formhp_v100_peer._start_vramask`` -> ``formhp_v100_vramask``):
    the host process cannot load the V100's NVML (its 595 driver; the V100 live in their own mount namespace), so a thread of this member's process blocks on a PATH socket in the shared shm dir and answers every ask
    with a fresh ``nvmlDeviceGetMemoryInfo``. The socket's relative name, the NVML driver, the total, the pid and the pid namespace go into the member reply (``vram``); every way it can fail is NAMED in
    ``vram["error"]`` (the host's line names it) -- never a silent absence. -> the ``vram`` dict (also kept on ``svc.vram``). Never raises."""
    vram: Dict[str, Any] = {}
    svc.vram = vram
    try:   # formhp-onecat-lend-1125 (221): the seat's RELEASE geometry (contract v2 5.1: ``vram.geometry``, as the external partner's join carried it) -- whatever the ask socket does
        from flliper.srt.layers.moe import formhp_onecat_tier as _ot221

        _g221 = _ot221.member_geometry()
        if _g221 is not None:
            vram["geometry"] = _g221
    except Exception as exc:  # noqa: BLE001 -- named: the host then counts no room on this card
        logger.warning("%s member rank %s: its release geometry could not be read (%s: %s) -- the host counts no lendable room on this card", MARK, getattr(svc, "rank", "?"), type(exc).__name__, exc)
    if not member_vramask_on():
        vram["error"] = f"{MEMBER_VRAMASK_ENV}=0 (no ask socket on this member)"
        return vram
    try:
        if lib is None:
            from flliper.srt.layers.moe import formhp_v100_vramask as lib
        if not lib.on():
            vram["error"] = f"{lib.ENV}=0 on the member"
            return vram
        from flliper.srt.formhp_detach import board_dir

        shm_dir = shm_dir or board_dir()
        boot_id = boot_id or str(os.environ.get("FLLIPER_BOOT_TAG", "") or "") or f"{os.getpid()}-{time.time_ns()}"
        bdf = bdf or _member_bdf(svc.rank, getattr(rt, "device", None))
        if not bdf:
            vram["error"] = "the member knows no PCI bus id of its card (no boot gather entry, no torch property)"
            return vram
        lib.sweep_dead_sockets(shm_dir, re.compile(lib.VASK_RE % int(svc.rank)), lambda m: logger.info("%s", m))
        path = lib.sock_path(shm_dir, boot_id, svc.rank)
        mem = lib.NvmlMem(bdf)          # raises by name when libnvidia-ml.so.1 does not load / the handle is unknown: the member's NVML of ITS namespace
        free, total = mem.memory()
        svc.vramask = lib.VramAsker(path, mem.memory, lambda: {"stage_mib": 0.0}, log=lambda m: logger.info("%s", m), rank=int(svc.rank), driver=mem.driver).start()
        vram.update(ask_sock=lib.wire_path(path, shm_dir), nvml_driver=str(mem.driver), total_mib=float(total) / float(1 << 20), free_mib_at_start=float(free) / float(1 << 20), bdf=str(bdf),
                    pid=os.getpid())
        try:   # the identity of THIS process's PID namespace: the host compares the inode with its own before it trusts the pid
            vram["pid_ns"] = int(os.stat("/proc/self/ns/pid").st_ino)
        except OSError:
            pass
        logger.info("FORMHP-V100-VRAMASK member ON rank=%d card=%s bdf=%s: driver %s, total %.0f MiB, free %.0f MiB, socket %s", int(svc.rank), svc.card, bdf, mem.driver,
                    vram["total_mib"], vram["free_mib_at_start"], vram["ask_sock"])
        if not str(mem.driver).startswith("580"):
            logger.warning("FORMHP-V100-VRAMASK member rank=%d: the NVML library reports driver %r, the V100's driver is 580.x -- check LD_LIBRARY_PATH of this member's launch", int(svc.rank), mem.driver)
    except Exception as exc:  # noqa: BLE001 -- NAMED, in the log and in the reply: the host's household keeps no NVML figure for the card, and says why
        vram.pop("ask_sock", None)
        vram["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
        logger.warning("FORMHP-V100-VRAMASK member NOT AVAILABLE rank=%d: %s -- the host reads no NVML figure of this card (the reply carries the reason)", int(svc.rank), vram["error"])
    return vram


def _member_seat(svc: "WorkerStageService", rt: Any) -> None:
    """LA13A: what the V100 member lacked so that the host's planner saw "no reply" ('STAGE-CARDS no stage on v100a(no reply),v100b(no reply)', boot LA12B5i4):
    ``install(rt)`` gave a member rank the 3080's service -- card name ``rank3``, no profile (``build_real`` = the sglang layers' builder on a Volta card), no compute infos, no boot capture,
    no expert tier, and NO REPLY at all (the host reads V100 replies only from the external join, ``formhp_v100_host.pf2b_peer_replies``). Now the member does what ``install_seat`` does for an
    external V100 and answers the host through ``<shm>/formhp-pf2b-member-r<rank>.json``. Every failure is NAMED and leaves the service as the ordinary one (the decode rounds are not the stage's)."""
    prof = _member_profile(svc.rank, getattr(rt, "device", None))
    if prof is None:
        return
    svc.member_prof = prof        # z1b29-1115: the region driver of the member's LEND comes from it (member_region_driver)
    _member_vram_start(svc, rt)   # z1b27-1115 (V100H): the member answers the host's free-VRAM asks (named or not named by PF2b -- the household of the card needs the figure either way)
    from flliper.srt import formhp_card_profile as CP
    from flliper.srt import formhp_pf2b_order as OR

    # Z3 (LA14d): a V100 member is a PF2b stage seat only when PF2b NAMES its card
    # (the stage order / stage set / forced set of the planner). Otherwise it is an ordinary scheduler_TP rank: no profile, no stage builder, no boot capture, no owner service, no reply file -- the
    # planner reads "no reply" = "no stage on v100a" (the way of the LA13 boots). The 3080 ranks never get here (``_member_profile`` is None for them).
    card = {int(v): k for k, v in OR.RANKS.items()}.get(int(svc.rank))
    if not pf2b_names_card(card):
        # LA14f (review a744130b of 13c72d3e98): with NO reply at all ``pf2b_peer_replies()`` is None (formhp_v100_host.py:2122-2126) and ``EpisodeRun._v100_check`` (formhp_pf2b_exec.py:2449-2452: seats =
        # len(peers) - 2 at :662) refuses EVERY episode in LEND -- also a 3-card one that touches no V100. So the rank writes a SEATLESS reply: pf2b_stage 0 (the planner reads 'no stage' on this card, as before),
        # pf2b_unused_ok 1 (it takes the broadcast records without a service: ``arm_not_for`` skips an ARM that names no segment of its rank), no profile / builder / capture / owner service.
        svc.seatless = card or svc.card
        svc.member_owner = bool(member_owner_on())
        logger.info("%s MEMBER card=%s rank=%d: PF2b names no stage on this card (%s) -- an ordinary rank: no stage seat, no boot capture, no owner service; only a seatless reply (pf2b_stage=0, "
                    "pf2b_unused_ok=1) so the host's episodes are not refused for want of a reply", MARK, card or svc.card, svc.rank, "/".join(PF2B_CARD_ENVS))
        write_member_reply(svc)
        return

    try:
        svc.card = {int(v): k for k, v in OR.RANKS.items()}.get(int(svc.rank), svc.card)
        svc.profile, svc.quiet, svc.build_fn = prof, CP.no_quiet, prof.stage_builder()
        _read_compute_infos(svc)
        spec = _member_boot_spec(rt, svc.rank)
        logger.info("%s MEMBER card=%s rank=%d: %s", MARK, svc.card, svc.rank, f"boot spec layers={spec.get('layers')}" if spec else "no boot spec -- the boot capture refuses by name, the stage is refused at every ARM")
        _member_expert_tier()
        if prof.graph_required:
            try:
                from flliper.srt import formhp_pf2b_compute_1cat as C1

                hook = getattr(C1, "boot_capture", None)
            except ImportError:
                hook = None
            if hook is not None:
                hook(svc)
                _read_compute_infos(svc)       # the stage numbers once the capture stands (the planner prices the pool from them)
        # formhp-pf2b-v100fixed-1125 (193): the member loads the experts of its stage layers whole, once, HERE:
        # the boot spec is set, the capture stands, the swap data plane is built (the whole-layer probe ran on it in the peer
        # graph's build, before this). Z1C92: without it the first episode's ARM read 512 records a layer (0.6-1.2 s each).
        try:
            from flliper.srt import formhp_pf2b_compute_1cat as _C1fx

            _C1fx.member_boot_fixed(rt, int(svc.rank), getattr(rt, "device", None), log=lambda m: logger.info("%s", m))
        except ImportError:
            pass
    except Exception as exc:  # noqa: BLE001 -- named; the member keeps serving rounds, its stage is refused by name
        logger.warning("%s MEMBER card=%s rank=%d NOT STARTED as a stage seat (%s: %s) -- the decode rounds serve on, every ARM of this card is refused by name", MARK,
                       svc.card, svc.rank, type(exc).__name__, str(exc)[:240])
        write_member_reply(svc, error=f"{type(exc).__name__}: {exc}"[:300])
        return
    write_member_reply(svc)


def _member_boot_spec(rt: Any, rank: int) -> Optional[Mapping[str, Any]]:
    """The member's boot spec: the SAME dict the host writes into an external V100's offer (``formhp_pf2b_boot.pf2b_offer`` -> ``formhp_pf2b_bootspec.boot_spec_for_rank``), computed here from the
    exchange geometry and this launch's environment (the fixed layer split is deterministic: FLLIPER_FORMHP_PF2B_FIXED_CUT / the planner's nominal cut)."""
    from flliper.srt import formhp_pf2b_boot as BT
    from flliper.srt import formhp_pf2b_compute_1cat as C1

    geometry = getattr(getattr(rt, "exchange", None), "geometry", None)
    spec, why = C1.boot_spec_from_offer(BT.pf2b_offer(geometry, int(rank)) if geometry is not None else None)
    C1.set_boot_spec(spec)
    if spec is None:
        logger.info("%s MEMBER rank=%d BOOT-SPEC none (%s)", MARK, int(rank), why)
    return spec


def _member_expert_tier() -> None:
    """The member's OWNER service: the experts of the OTHER stage cards' MoE windows are answered by this card's expert library (the 1Cat tier library of the rank, built by
    formhp_construct.finish_tier_modules) -- the same hook the external V100 peer registers (``set_expert_tier`` -> ``lib.partial``). Resolved at the call: the library may be built later."""
    from flliper.srt import formhp_pf2b_compute_1cat as C1

    def tier(layer: int, h: Any, ids: Any, w: Any) -> Any:
        from flliper.srt import formhp_construct as FC

        lib = FC._ONECAT.get("lib")
        if lib is None:
            raise RuntimeError("the V100 member's expert library is not built (finish_tier_modules did not run)")
        return lib.partial(layer, h, ids, w)

    C1.set_expert_tier(tier)


def member_owner_failed(svc: "WorkerStageService", where: str, why: Any) -> None:
    """z1b28-1115: the owner path of an OWNER-ONLY member failed (LEND, ARM, a pass): the member answers the SEATLESS reply again from now on (the host reads its reply file at every episode: its tier is then
    uncovered again and the episode runs today's path -- the coverage check is what refuses it, named) and the failure is NAMED here, once, with its traceback when it is an exception. The server does not die for
    a member's owner service. Never raises."""
    try:
        if not getattr(svc, "member_owner", False):
            return
        svc.member_owner = False
        txt = f"{type(why).__name__}: {str(why)[:300]}" if isinstance(why, BaseException) else str(why)[:300]
        logger.error("%s MEMBER OWNER-ONLY FAILED card=%s rank=%d at %s: %s -- this member answers the seatless reply from now on (no owner of any later episode this boot; the episodes run today's path)",
                     MARK, svc.card, int(svc.rank), where, txt, exc_info=why if isinstance(why, BaseException) else None)
        write_member_reply(svc)
    except Exception:  # noqa: BLE001 -- the breaker itself never raises
        pass


def member_reply(svc: "WorkerStageService", error: str = "") -> Dict[str, Any]:
    """The member's handshake reply as the host's planner reads it (the keys of an external V100 peer's reply: ``pf2b_stage`` / ``pf2b_lease`` / ``pf2b_lease_ver`` / ``pf2b_end2`` (+ version) /
    ``pf2b_stage_info`` / ``pf2b_owner``). ``error`` = the stage did not start: every flag 0 and the reason in ``pf2b_stage_info``."""
    rep: Dict[str, Any] = {"rank": int(svc.rank), "card": svc.card, "pid": os.getpid(), "boot": str(os.environ.get("FLLIPER_BOOT_TAG", "") or "")}
    if getattr(svc, "vram", None):
        rep["vram"] = dict(svc.vram)    # z1b27-1115 (V100H): the ask socket / driver / total of this member, or the NAMED reason it has none (``error``)
    if getattr(svc, "seatless", ""):     # LA14f: PF2b names no stage on this member's card -- the minimal answer that keeps the host's V100 check satisfied
        rep.update(card=str(svc.seatless), pf2b_stage=0, pf2b_unused_ok=1, pf2b_lease=0, pf2b_end2=0, pf2b_owner=0,
                   pf2b_stage_info={"state": "no_stage_seat", "stage_compute": 0, "stage_compute_why": "PF2b names no stage on this card (" + "/".join(PF2B_CARD_ENVS) + " unset)"})
        if getattr(svc, "member_owner", False):
            # z1b28-1115: OWNER-ONLY -- no stage, no capture, but the rank holds experts of its tier: it opens its region at the LEND and serves the foreign senders' request rows (the owner service,
            # formhp_pf2b_sender.make_owner_service, built at the ARM although no segment is its own). ``pf2b_owner`` 1 is what ``episode_owner_ranks`` / ``uncovered_experts`` read.
            try:
                from flliper.srt import formhp_pf2b_end2 as E2
                from flliper.srt import formhp_pf2b_order as OR

                ready = bool(svc._end2_ready())
                rep.update(pf2b_owner=1, pf2b_lease=1, pf2b_lease_ver=int(OR.LEASE_VER), pf2b_end2=1 if ready else 0, pf2b_end2_ver=int(E2.VERSION))
                rep["pf2b_stage_info"]["state"] = "owner_only"
                rep["pf2b_stage_info"]["stage_compute_why"] = "PF2b names no stage on this card; it serves its experts' partials as an owner (z1b28 owner-only)"
            except Exception as exc:  # noqa: BLE001 -- no owner answer: the seatless one stands (the host refuses by coverage, the Normalweg)
                rep["pf2b_stage_info"]["owner_why"] = f"{type(exc).__name__}: {str(exc)[:120]}"
        return rep
    if error:
        rep.update(pf2b_stage=0, pf2b_lease=0, pf2b_end2=0, pf2b_owner=0, pf2b_stage_info={"state": "error", "error": error})
        return rep
    rep.update(pf2b_stage=1, pf2b_lease=1, pf2b_lease_ver=2)
    try:
        from flliper.srt import formhp_pf2b_end2 as E2

        ready = bool(svc._end2_ready())
        rep["pf2b_end2"] = 1 if ready else 0
        rep["pf2b_end2_ver"] = int(E2.VERSION)
        if not ready:
            rep["pf2b_end2_why"] = "the END2 stage service is not ready on this member (module / page)"
    except Exception as exc:  # noqa: BLE001 -- named through the why
        rep["pf2b_end2"], rep["pf2b_end2_ver"], rep["pf2b_end2_why"] = 0, None, f"{type(exc).__name__}: {exc}"[:200]
    rep["pf2b_stage_info"] = svc.reply_info()
    try:
        from flliper.srt import formhp_pf2b_compute_1cat as C1

        rep[C1.OWNER_FIELD] = int(C1.owner_capability(svc, device=getattr(getattr(svc, "rt", None), "device", None)))
    except Exception:  # noqa: BLE001 -- unknown = not capable
        rep["pf2b_owner"] = 0
    return rep


def _frame_stats_text(rcv: Any) -> str:
    """(161) "tiles=0 trailer_bad=1354 reread=1354 final_bad=0 status=0 handoffs=1" of a framed receiver's device counters (formhp_pf2b_frame
    DeviceFrameStats: cnt[0..3] + status), read on the device's release stream; "" for an unframed receiver / unreadable counters.

    Behind a take's wait stands, on a framed link, ``pf2b_frame_recv_k``: every tile whose trailer does not match is re-read until it does or
    ``CAP_CYCLES`` (3e9) ran out. A released arrival word ends the wait -- but no frame of that round lies in the slot. Z1C68:
    "STUCK-WAITS ... hand/2/r hand k0 u1: wants 1 word=2147483632 released=1" (3080a) and "word=1 released=1" (3080b), the done events never
    fired, the stage threads stood in cudaStreamSynchronize 25 s and longer. The counters say whether the stream stands in that kernel
    (reread > 0, final_bad still 0)."""
    st = getattr(rcv, "frame_stats", None)
    cnt, status = getattr(st, "cnt", None), getattr(st, "status", None)
    if cnt is None:
        return ""
    try:
        import torch

        from flliper.srt import formhp_devorder as DO

        if getattr(cnt, "is_cuda", False):
            with torch.cuda.stream(DO.release_stream(cnt.device)):
                c = [int(x) for x in cnt.reshape(-1)[:4].tolist()]
                sv = int(status.reshape(-1)[0].item()) if status is not None else -1
        else:
            c = [int(x) for x in cnt.reshape(-1)[:4].tolist()]
            sv = int(status.reshape(-1)[0]) if status is not None else -1
        return (f"tiles={c[0]} trailer_bad={c[1]} reread={c[2]} final_bad={c[3]} status={sv} "
                f"handoffs={int(getattr(st, 'n_handoffs', 0) or 0)}")
    except Exception as exc:  # noqa: BLE001 -- an instrument
        return f"unreadable({type(exc).__name__})"


def stuck_waits_text(builds: Sequence[Any], limit: int = 12) -> str:
    """formhp-pf2b-stuckwaits-1124 (156): the waits a stage thread can still stand behind after the abort's releases -- per chain of the builds'
    wires (and owner services) every link whose ``done`` event has not fired: its label, the value it waits for, the word's value NOW (read on
    the device's release stream, never the stage's), whether the chain's release wrote it. "none pending" = no chain knows an open wait: the
    stream stands behind something that is no link (a copy, a credit post into another card's memory). Never raises.

    Z1C59, Z1C64 (stages 5090 -> 3080b -> 3080a, a test abort before the pass's second piece): "card=3080a ... the
    stage threads' waits were released 185 more time(s) until they ended (alive now: 1)", "STOP ... stuck=1 stop=withheld", py-spy --native:
    its stage thread in cudaStreamSynchronize <- bad_rows <- _finite_begin <- _block, the server gone 30 s later -- with (148) and (149) in
    the image. Which wait it is could not be read from the stacks."""
    out: List[str] = []
    try:
        from flliper.srt import formhp_devorder as DO

        for bi, sb in enumerate(builds or ()):
            chains: List[Tuple[str, Any]] = [(f"owner:{k}", c) for k, c in (getattr(getattr(sb, "owner", None), "chains", None) or {}).items()]
            for w in (getattr(sb, "wire", None), getattr(getattr(sb, "runner", None), "wire", None)):
                for key, obj in list((getattr(w, "cache", None) or {}).items()):
                    if getattr(obj, "chain", None) is not None:
                        chains.append(("/".join(str(x) for x in key) if isinstance(key, tuple) else str(key), obj.chain))
                        fs = _frame_stats_text(obj)
                        if fs:      # (161) a framed receiver: what its frame kernel has counted so far (a frame that never comes is re-read, tile by tile)
                            out.append(f"{'/'.join(str(x) for x in key) if isinstance(key, tuple) else key} frame {fs}")
                    elif getattr(obj, "_waits", None):
                        out.append(f"{'/'.join(str(x) for x in key) if isinstance(key, tuple) else key}: {len(obj._waits)} credit wait(s) not released")
            for name, ch in chains:
                for ln in list(getattr(ch, "links", ()) or ()):
                    done = getattr(ln, "done", None)
                    try:
                        if done is None or done.query():
                            continue
                    except Exception:  # noqa: BLE001 -- an event that cannot be asked counts as open
                        pass
                    try:
                        v = ln.flag.view
                        if v.is_cuda:
                            import torch

                            with torch.cuda.stream(DO.release_stream(v.device)):
                                now = int(v.reshape(-1)[0].item())
                        else:
                            now = int(v.reshape(-1)[0])
                    except Exception as exc:  # noqa: BLE001 -- the word cannot be read: named
                        from flliper.srt.formhp_swallowed import note_poison

                        note_poison("formhp_pf2b_stagesvc.stuck_waits_text", exc)
                        now = f"unreadable({type(exc).__name__})"
                    out.append(f"{name} {getattr(ln, 'label', '?')}: wants {int(getattr(ln, 'want', -1))} word={now} "
                               f"released={int(bool(getattr(ln, 'released', False)))} peer={getattr(ln, 'peer', None)}")
                    if len(out) >= int(limit):
                        return "; ".join(out) + "; ..."
    except Exception as exc:  # noqa: BLE001 -- an instrument
        out.append(f"(reading failed: {type(exc).__name__}: {str(exc)[:80]})")
    return "; ".join(out) if out else "none pending in any chain of the ended builds (the stream stands behind something that is no link)"


def member_end2_registered() -> bool:
    """formhp-pf2b-v100stage-1124 (154): this process's END2 page was registered -- a V100 member whose reply said ``pf2b_end2 = 0`` writes
    its reply again. True = rewritten.

    The member's reply is written when its seat is installed (the construction); the board -- and with it the END2 page -- is registered at
    the detach, later in the boot. Z1C61 (86f8a0ce89): "PF2B-END2 card=v100a rank=3: the END carries the END2 flag but this process
    has no END2 page (registered rank None)", "MEMBER REPLY rank=3 ... (pf2b_stage=1 pf2b_owner=1 pf2b_end2=0 ...)", 46 s
    later, "PF2B-END2 ON board=... world=5 page=1408" on the same rank (it then wrote its STOP words: "END2 STOP card=v100a rank=3 episode=8
    ... stop=ok"). The file kept the 0. The host marks an episode END2 only when every V100 seat answers ``pf2b_end2 = 1``
    (formhp_pf2b_order.v100_end2_capable) and an episode with a V100 stage runs only as END2 -- with a V100 as a stage card every episode
    would have been refused by name. A seatless member (no stage, no owner service) answers 0 on purpose and stays as it is."""
    svc = _SVC.get("svc")
    if svc is None or getattr(svc, "member_prof", None) is None:
        return False                           # no member that writes a reply file (the 3080 ranks, the host)
    if getattr(svc, "seatless", "") and not getattr(svc, "member_owner", False):
        return False
    if int(getattr(svc, "_reply_end2", -1)) == 1:
        return False
    try:
        if not svc._end2_ready():
            return False
    except Exception:  # noqa: BLE001 -- not ready: the reply stands
        return False
    logger.info("%s MEMBER card=%s rank=%d: the END2 page is registered now -- the reply is written again (it said pf2b_end2=%s; "
                "formhp-pf2b-v100stage-1124)", MARK, svc.card, int(svc.rank), getattr(svc, "_reply_end2", "-"))
    return write_member_reply(svc) is not None


def write_member_reply(svc: "WorkerStageService", error: str = "") -> Optional[str]:
    """Publish :func:`member_reply` for the host (atomic: tmp + rename; the host reads either the old file or the whole new one). -> the path, None when the write failed (named)."""
    try:
        from flliper.srt.formhp_detach import board_dir
        from flliper.srt.layers.moe import formhp_v100_host as H

        path = os.path.join(board_dir(), MEMBER_REPLY_NAME.format(rank=int(svc.rank)))
        rep = member_reply(svc, error)
        svc._reply_end2 = int(rep.get("pf2b_end2", 0) or 0)       # (154) what the file says: rewritten once the END2 page is registered
        H.write_json_atomic(path, rep)
        logger.info("%s MEMBER REPLY rank=%d card=%s -> %s (pf2b_stage=%s pf2b_owner=%s pf2b_end2=%s stage_compute=%s)", MARK, svc.rank, svc.card, path, rep.get("pf2b_stage"),
                    rep.get("pf2b_owner"), rep.get("pf2b_end2"), (rep.get("pf2b_stage_info") or {}).get("stage_compute"))
        return path
    except Exception as exc:  # noqa: BLE001 -- named: the host then sees 'no reply' for this card
        logger.warning("%s MEMBER REPLY rank=%d not written (%s: %s): the host's planner sees no reply of this card", MARK, int(svc.rank), type(exc).__name__, str(exc)[:200])
        return None


def _register(svc: WorkerStageService, how: str) -> WorkerStageService:
    """The ONE registration of a stage service in its process (the TP worker's :func:`install` and the seat's :func:`install_seat` both end here)."""
    from flliper.srt import formhp_pf2b_order as OR

    if _MR["mr"] is not None:
        svc.model_runner = _MR["mr"]
    OR.register_peer_handler(svc.handler)
    _SVC["svc"] = svc
    logger.info("%s ON card=%s rank=%d%s (the stage service answers the host's ARM / GO / END; FLLIPER_FORMHP_PF2B_STAGESVC=0 refuses every ARM)",
                MARK, svc.card, svc.rank, how)
    return svc


def _read_compute_infos(svc: "WorkerStageService") -> None:
    """The compute part's handshake words (QSA probe, stage_compute, stage_bytes) into the service; a no-op on a card whose profile has no 1Cat part."""
    if getattr(svc.profile, "kernel_lib", None) != "1cat":
        return
    try:
        from flliper.srt import formhp_pf2b_compute_1cat as C1

        svc.qsa_info = dict(C1.probe_qsa())
    except (ImportError, AttributeError):
        pass       # the compute part is not there (yet): qsa_info stays the named "not wired"
    try:
        from flliper.srt import formhp_pf2b_compute_1cat as C1

        svc.compute_info = dict(C1.stage_compute_info())
        fn = getattr(C1, "stage_bytes_info", None)
        svc.stage_bytes = dict(fn()) if fn is not None else None
    except (ImportError, AttributeError):
        pass


def install_seat(*, rank: int, card: str = "", host_rank: int = 0, tp_world: int = 0, device: Any = None, profile: Any = None,
                 geometry: Any = None, bdfs: Optional[Mapping[int, str]] = None, quiet: Optional[Callable[[str], Any]] = None,
                 build: Optional[Callable[[Any, "WorkerStageService"], StageBuild]] = None, model_runner: Any = None,
                 **kw: Any) -> Optional[WorkerStageService]:
    """S5a (Ein Code): the stage service of a process WITHOUT a TP group / peer runtime -- a V100 rank (own process under driver 580). The same
    :class:`WorkerStageService` as :func:`install`; what differs lives in the card profile: the region driver (PinDriver on the 580 driver), the builder
    (1Cat compute part of a Volta card) and the quiet-window factory. ``rank`` / ``host_rank`` come from the caller instead of ``rt.exchange``; the
    process's per-episode region config is installed here from ``geometry`` (the handshake's exchange geometry: a dict of its fields or a
    FormhpExchangeGeometry; formhp_pf2b_boot.install_config) unless the caller installed it already. Switch off (FLLIPER_FORMHP_PF2B_STAGESVC=0)
    -> None."""
    if not enabled():
        _SVC["svc"] = None
        return None
    from flliper.srt import formhp_card_profile as CP
    from flliper.srt import formhp_pf2b_order as OR

    prof = profile if profile is not None else CP.current(device)
    rank, host_rank = int(rank), int(host_rank)
    card = card or {int(v): k for k, v in OR.RANKS.items()}.get(rank, f"rank{rank}")
    tpw = int(tp_world) or tp_world_of(rank)
    q = quiet if quiet is not None else CP.no_quiet
    if geometry is not None:
        from flliper.srt import formhp_pf2b_boot as BT

        BT.install_config(rank=rank, tp_world=tpw, host_rank=host_rank, geometry=geometry, device=device, bdfs=bdfs,
                          driver_factory=lambda: prof.make_region_driver(q, (bdfs or {}).get(rank, "")))
    rt = types.SimpleNamespace(device=device, exchange=None)
    svc = WorkerStageService(rt, rank=rank, card=card, host_rank=host_rank, tp_world=tpw, build=build or prof.stage_builder(), **kw)
    svc.profile, svc.quiet = prof, q
    _read_compute_infos(svc)                                         # before the boot capture: the named "not measured" words
    if model_runner is not None:
        svc.model_runner = model_runner
    logger.info("%s SEAT card=%s rank=%d tp_world=%d %s (no TP group: the host's records reach this service through formhp_pf2b_order.peer_apply)",
                MARK, card, rank, tpw, prof.describe())
    if prof.graph_required:
        # KEINE Graph-Aufzeichnung im laufenden Betrieb -- every capture of the stage happens HERE, at the start of the service (the
        # compute part's ``boot_capture(svc)``), never in an episode. Without that hook the card has nothing captured: named, and the stage refuses (eager
        # is a named refusal on a card that must run under graphs)
        try:
            from flliper.srt import formhp_pf2b_compute_1cat as C1

            hook = getattr(C1, "boot_capture", None)
        except ImportError:
            hook = None
        if hook is not None:
            hook(svc)
            # Review F3 (12.11.): the handshake words were read BEFORE the capture, so the host saw pool_mib = 0 / graph_need_mib = 0 and refused every V100 episode
            # ("graph not measured"); the stage numbers are read AGAIN now that the capture stands
            _read_compute_infos(svc)
        else:
            logger.info("%s BOOT-CAPTURE card=%s: none (the compute part has no boot_capture hook yet -- nothing is captured at the start, and an episode "
                        "records no graph: its ARM is refused by name)", MARK, card)
    return _register(svc, " seat")


def tp_world_of(rank: int) -> int:
    """The TP group's size as the host numbers its ranks: the V100 ranks come right after the TP ranks (formhp_pf2b_order.RANKS: 5090 0, 3080a 1,
    3080b 2, v100a 3, v100b 4)."""
    from flliper.srt import formhp_pf2b_order as OR

    ext = sorted(int(r) for c, r in OR.RANKS.items() if _PGW.is_external(c))     # the ranks outside the TP group (formhp-pf2b-world-1121: by the world, not by the name's spelling)
    return int(ext[0]) if ext else max(int(rank) + 1, 1)


def active() -> Optional[WorkerStageService]:
    return _SVC["svc"]


def reset_for_tests() -> None:
    _SVC["svc"] = None
    _MR["mr"] = None


def peer_apply(cells: Any, job: int) -> Any:
    """The KIND_STAGE record of a process whose control channel is not formhp_control's PeerControl (a V100 seat): formhp_pf2b_order.peer_apply -- None =
    ack, a string = NACK, a StageBuild (``done`` / ``nack_reason`` / ``nack_detail``) = acked at its completion. One import site for the caller."""
    from flliper.srt import formhp_pf2b_order as OR

    return OR.peer_apply(cells, job)


def detached_round(rt: Any) -> Optional[int]:
    """THE SEAM of a detached peer (FormhpPeerRuntime.serve_round, right after each apply_control at the round start): a GO applied ->
    this round is the stage pass from the GO manifest (rows); else None (the round as today). One dict read while nothing is queued."""
    svc = _SVC["svc"]
    if svc is None or not svc.go or svc.built is None:
        return None
    try:
        return svc.run_pass(svc.model_runner, None)
    except StageServiceError as exc:
        return _detached_pass_failed(svc, exc)


#: formhp-pf2b-passfail-1124 (166): a failed stage pass of a detached 3080 ends the EPISODE, not the member -- (166c) DEFAULT OFF (the host hangs
#: without its half); 1 = on
PASS_FAIL_KEEP_ENV = "FLLIPER_FORMHP_PF2B_PASS_FAIL_KEEPS_MEMBER"
#: (441) a TEST's stage pass failure: "<card>#<valid until, epoch seconds>" (switch file) -- the named card's next stage pass raises, once per value
PASS_FAIL_INJECT_ENV = "FLLIPER_FORMHP_PF2B_PASS_FAIL_INJECT"
_INJECT: Dict[str, str] = {"done": ""}


def pass_fail_inject(card: Any, now: Optional[float] = None) -> None:
    """formhp-pf2b-ropewindow-1201 (441): the pass-fail path ((166) / (166d): a stage card's failed pass ends the EPISODE, not the server) was never
    run on the device -- its trigger so far is a real out-of-memory error of a 3080 in a pass (Z1C72, Z1C79, Z1E68). This raises in the named card's
    next stage pass, at the place the pass computes: ``<card>#<epoch seconds>`` fires once per value and only before that time (a value left in
    the switch file lapses by itself and does not fire after the next boot). Anything else: nothing."""
    raw = str(os.environ.get(PASS_FAIL_INJECT_ENV, "") or "").strip()
    if not raw or raw == _INJECT["done"] or "#" not in raw:
        return
    who, until = raw.split("#", 1)
    try:
        limit = float(until)
    except ValueError:
        return
    if who.strip() != str(card) or float(time.time() if now is None else now) >= limit:
        return
    _INJECT["done"] = raw
    raise RuntimeError(f"injected stage pass failure ({PASS_FAIL_INJECT_ENV}={raw}): a test of the pass-fail path, nothing is wrong with the card")


def _detached_pass_failed(svc: "WorkerStageService", exc: BaseException) -> int:
    """formhp-pf2b-passfail-1124 (166): a stage pass of a detached peer FAILED (not: the host ended it) -- named, counted, the episode's
    verdict is FAILED, this card's partners are released, and the round loop goes on. -> 0 rows.

    ``detached_round`` let the error out into ``serve_forever``: the peer wrote ERROR on the board and left, and with a rank gone the whole
    server stops. Z1C72 (60dcd8a02b), a request of 206 478 tokens, stages 5090 0-31 | 3080a 32-39 | 3080b 40-47: "DETACH PEER
    rank 2 ERROR: StageServiceError: FORMHP-PF2B-STAGE card=3080b episode=9 pass 0: AcceleratorError: CUDA error: out of memory" (the GDN
    forward over 206 528 rows of context), "TP2 Scheduler hit an exception", every later request "RemoteDisconnected". A V100 seat's pass
    already ends this way (``_seat_pass_main``: "the round loop of the seat goes on, the host sees the pass fail through its own checks");
    decision: the server stays up, a runtime hitch never stops it. The card's working memory at that context is a BOOKING matter --
     this keeps the server while it is found. What the host sees: the waits this card fed are released (``release_waits``, (148)),
    its own take of this pass ends at its deadline at the latest, its abort's END tears the stage down, and the close writes FAILED."""
    # (166c) DEFAULT OFF since Z1C79 (c6cb7bf3fa), a request of 206 478 tokens, stages 5090 0-30 | 3080b 31-38 | 3080a 39-47: the
    # member's half worked ("card=3080a ... STAGE PASS FAILED: ... OutOfMemoryError: CUDA out of memory. tried 48.00 MiB ... 5.44 MiB is
    # free ... this member serves on; 22 wait(s) / arrival word(s) of its links released | card now: driver-free 5 of 20054 MiB, torch
    # allocated 3254 reserved 4298 MiB") -- and the HOST never learned of it: "FORWARD-HANG rank=pp0-tp0 ... has not moved for 30.0s", its
    # thread in _state_home <- _execute <- _stage_pass, 6 min until the test's request was killed by hand. The card IN FRONT of the failed one
    # waits for the credits the failed card no longer writes and never sends its state home; nobody releases that wait. A server that hangs
    # is worse than a member that stops by name (the host then counts the card dead and ends). (166d) built the three missing parts: (a) the
    # failed card raises the credit words it owes (release_owed_credits), (b) it writes FAILED on the END2 page at once, (c) the host's pass
    # reads that verdict before it applies the state that came home (_PassRunner._stage_verdicts). ON by default only after the device run.
    # (442) DEFAULT ON since the device run: Z1E69 (a99c38b176) 01.12., five cards, 126 243 tokens, the switch file's "1" and an
    # injected failure of the 3080b's pass 0 -- "STAGE PASS FAILED ... this member serves on", 13 s later the host's "stage card(s) of rank [2]
    # FAILED their pass of episode 6 (END2 verdict)", END, no FORWARD-HANG, no dead rank; the request was aborted by name
    # ("WIDE-REFUSED rows=110336 ... aborted"), the next ones ran over PF2b again (96 markers right). 0 = the member stops, as before.
    if str(os.environ.get(PASS_FAIL_KEEP_ENV, "1") or "1").strip().lower() in ("0", "false", "no", "off"):
        # (441) the figures an unbooked allocation is searched with, also when the member stops (Z1E68: nothing said how full the card was)
        logger.error("%s card=%s episode=%s STAGE PASS FAILED, the member stops (%s=0): %s%s", MARK, svc.card, svc.episode, PASS_FAIL_KEEP_ENV,
                     f"{type(exc).__name__}: {str(exc)[:160]}", _card_memory_text())
        raise exc
    ep = int(svc.episode if svc.episode is not None else -1)
    svc.errors_this_boot = int(getattr(svc, "errors_this_boot", 0) or 0) + 1
    why = f"{type(exc).__name__}: {str(exc)[:240]}"
    try:
        svc._end2_failed[ep] = f"stage pass failed: {why}"[:200]          # the close of this episode writes FAILED (the verdict before KEPT / FREED)
    except Exception:  # noqa: BLE001 -- a service without the END2 table: the line below stands
        pass
    n = 0
    try:
        b = svc.built
        if b is not None:
            n = int(b.release_waits() or 0)                               # the card behind this one (and the host's collect) must not stand in a take
            n += int(release_owed_credits(b) or 0)                        # (166d) ... nor the card in FRONT of it in a credit wait
    except Exception:  # noqa: BLE001 -- a release never raises
        pass
    try:   # (166d) the verdict AT ONCE: the host's pass reads it before it applies what came home (formhp_pf2b_exec._PassRunner._stage_verdicts)
        from flliper.srt import formhp_pf2b_end2 as _E2f

        _E2f.note_failed(ep, f"stage pass failed: {type(exc).__name__}", kept="kept")
    except Exception:  # noqa: BLE001 -- no END2 page: the host's own deadlines stand
        pass
    logger.error("%s card=%s rank=%d episode=%d STAGE PASS FAILED: %s -- the EPISODE ends (the host's abort tears the stage down), this member "
                 "serves on; %d wait(s) / arrival word(s) of its links released; errors_this_boot=%d%s (%s=0 = the member stops, as before; "
                 "formhp-pf2b-passfail-1124)", MARK, svc.card, int(svc.rank), ep, why, n, int(svc.errors_this_boot), _card_memory_text(),
                 PASS_FAIL_KEEP_ENV)
    return 0


def release_owed_credits(b: Any) -> int:
    """(166d) every receiver of the build's wires raises the credit words it owes (FlagHandoffReceiver.release_credits). -> words written.
    Never raises."""
    n = 0
    for w in (getattr(b, "wire", None), getattr(getattr(b, "runner", None), "wire", None)):
        for obj in list((getattr(w, "cache", None) or {}).values()):
            fn = getattr(obj, "release_credits", None)
            if not callable(fn):
                continue
            try:
                n += len(fn() or ())
            except Exception:  # noqa: BLE001
                pass
    return n


def _card_memory_text() -> str:
    """(166b) " | card now: driver-free F of T MiB, torch allocated A reserved R MiB" of THIS process's card at a failed stage pass -- the
    figures an unbooked allocation is searched with (an OOM is a booking error; Z1C72: the 3080b's
     came as an AcceleratorError right behind "triton cold module load: chunk_gated_delta_rule_fwd_kernel_h_blockdim64" -- a driver
    refusal outside torch's allocator, which torch's OOM observer never sees). "" off a card; never raises."""
    try:
        import torch

        if not torch.cuda.is_available():
            return ""
        fr, tot = torch.cuda.mem_get_info()
        return (f" | card now: driver-free {int(fr) >> 20} of {int(tot) >> 20} MiB, torch allocated {int(torch.cuda.memory_allocated()) >> 20} "
                f"reserved {int(torch.cuda.memory_reserved()) >> 20} MiB")
    except Exception:  # noqa: BLE001 -- an instrument
        return ""


def detached_round_async(rt: Any) -> Optional[threading.Thread]:
    """THE SEAM of a process whose round loop is NOT the stage's (a seat without a TP cursor): a GO applied -> the pass runs on a thread of its own BESIDE the
    round loop (one pass at a time); the loop keeps serving its rounds (the host's layers come to this seat through the normal exchange). None = nothing to do."""
    svc = _SVC["svc"]
    if svc is None or not svc.go or svc.built is None:
        return None
    return svc.start_seat_pass()


def worker_route(rt: Any, model_runner: Any, forward_batch: Any) -> Optional[int]:
    """The seam of formhp_worker_route: an ARMED service decides this round -- a stage pass (rows) or today's (None). Not armed: None at once."""
    svc = _SVC["svc"]
    if svc is None:
        return None
    svc.model_runner = model_runner
    if not svc.armed:
        return None
    if svc.await_pass_kind(rt) != "stage":
        return None
    return svc.run_pass(model_runner, forward_batch)


try:   # (86) the PF2b switches of the running server follow a file (formhp_pf2b_switches) on the stage cards too
    from flliper.srt import formhp_pf2b_switches as _sw_boot

    _sw_boot.start()
except Exception:  # noqa: BLE001 -- a test aid
    pass
