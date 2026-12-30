# SPDX-License-Identifier: Apache-2.0
"""The routed experts of a card's tier module as GGUF rows whose types are known before anything is loaded: ``w13_qweight`` [slots, 2 I, row bytes] (an expert's gate rows, then its up rows) and ``w2_qweight`` [slots, H, row bytes],
uint8, the checkpoint's blocks as they are.

:class:`flliper.srt.layers.quantization.gguf.GGUFMoEMethod` waits for a GGUF model loader to bring the tensors and builds the parameters around what came. Here the model itself reads its experts out of a GGUF set beside its own
checkpoint (``gguf_layout.experts_source``), so the parameters are born at their size, like the EXL3 rows (``layers/quantization/exl3.Exl3MoEMethod``) -- which is also what the host's rows to lend need, that are views of one
reservation and must not be allocated. The names and the types' parameters are GGUFMoEMethod's: every reader of a GGUF tier module finds what it knows (``expfmt/formats/gguf._GgufOps.marlin_block_from_layer``)."""

from __future__ import annotations

import logging
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch

from flliper.srt.layers.quantization.base_config import FusedMoEMethodBase
from flliper.srt.layers.quantization.gguf import GGUFConfig
from flliper.srt.utils import set_weight_attrs

logger = logging.getLogger(__name__)

#: field of an arena block -> the module's parameter
PARAM_OF = {"w13": "w13_qweight", "w2": "w2_qweight"}


class GgufRowsError(ValueError):
    pass


def row_specs(layer: int, hidden: int, inter: int) -> Dict[str, Tuple[Tuple[int, int], int, int]]:
    """{field: ((rows of a slot with its guard rows, bytes a row), rows without them, ggml type)} of one expert of ``layer``."""
    from flliper.srt.expfmt.formats import gguf as fg
    from flliper.srt.expfmt.formats import gguf_types as gt
    from flliper.srt.expfmt.kernel_impl.gguf_arena import guard_rows

    types = fg.boot_types()
    if int(layer) not in types:
        raise GgufRowsError(f"GGUF experts of block {layer}: the boot's checkpoint has the blocks {sorted(types)[:3]}..{sorted(types)[-1:]}")
    tg, tu, td = types[int(layer)]
    if tg != tu:
        raise GgufRowsError(f"GGUF experts of block {layer}: gate is ggml type {tg}, up {tu} -- one field holds both")
    return {"w13": ((2 * inter + guard_rows(tg, hidden), gt.row_bytes(tg, hidden)), 2 * inter, tg), "w2": ((hidden + guard_rows(td, inter), gt.row_bytes(td, inter)), hidden, td)}


class GgufRowsConfig(GGUFConfig):
    """The quant config of such modules; nothing but the routed experts is built with it."""

    def get_quant_method(self, layer: torch.nn.Module, prefix: str) -> Optional[Any]:
        from flliper.srt.layers.moe.fused_moe_triton.layer import FusedMoE

        return GgufRowsMoEMethod(self) if isinstance(layer, FusedMoE) else None


class GgufRowsMoEMethod(FusedMoEMethodBase):
    def __init__(self, quant_config: GgufRowsConfig):
        self.quant_config, self.fused_experts = quant_config, None

    def create_weights(self, layer: torch.nn.Module, num_experts: int, hidden_size: int, intermediate_size_per_partition: int, params_dtype: torch.dtype, **extra_weight_attrs):
        from flliper.srt import formhp_lend_vmm as _flv
        from flliper.srt import formhp_va_head as _fva
        from flliper.srt.expfmt.kernel_impl import gguf_arena as ga

        slots = int(getattr(layer, "num_local_experts", num_experts))
        layer.intermediate_size_per_partition, layer.params_dtype, layer.quant_config = intermediate_size_per_partition, params_dtype, self.quant_config
        lent = int(getattr(layer, "_formhp_va_rows", 0) or 0)     # (the host's rows behind the plan's: addresses without pages)
        specs = row_specs(int(layer.layer_id), hidden_size, intermediate_size_per_partition)
        if lent > 0:
            born = _flv.current_views()
        else:                                                    # (a partner card's: one allocation the other cards may read and write; None = this card has none)
            from flliper.srt.layers.moe import formhp_swap_direct as _fsd

            born = _fsd.born_for_create(layer, [(f, (slots, *row), torch.uint8) for f, (row, _rows, _t) in specs.items()], in_place=True)
        for field, (row, rows, t) in specs.items():
            if born is None:
                data = ga.alloc_slots(slots, rows, row[1], row[0] - rows)
            else:
                data = born[field]
                if tuple(data.shape) != (slots, *row) or data.dtype != torch.uint8:
                    raise GgufRowsError(f"GGUF experts of block {layer.layer_id}: the reservation's {field} is {tuple(data.shape)} {data.dtype}, the module needs {(slots, *row)} uint8")
                if row[0] > rows:                                # (only what has pages: whoever backs a row later clears its guard, ``gguf_arena.zero_slot_guards``)
                    data[: slots - lent, rows:].zero_()
                    data = ga.tag_slot_guard(data, rows)
            p = torch.nn.Parameter(data, requires_grad=False)
            set_weight_attrs(p, dict(extra_weight_attrs))
            layer.register_parameter(PARAM_OF[field], p)
            kind = torch.nn.Parameter(torch.empty(1, dtype=torch.uint8), requires_grad=False)
            set_weight_attrs(kind, {"is_gguf_weight_type": True, "weight_type": int(t), "ignore_warning": True})
            layer.register_parameter(PARAM_OF[field] + "_type", kind)
        if lent > 0:
            if born is None:
                _fva.disarm("GGUF tier module born with headroom rows but without the lend arena's views")
            else:
                layer._formhp_lend_vmm = True
                _fva._TAIL_BY_PTR[int(layer.w13_qweight.data.data_ptr())] = lent

    def create_moe_runner(self, layer: torch.nn.Module, moe_runner_config: Any):
        self.moe_runner_config = moe_runner_config

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        """Nothing is repacked. The kernels of the module's types are made ready here, never in a round."""
        from flliper.srt.layers.quantization.gguf import iq_mmq_prepare

        if layer.w13_qweight.is_cuda:
            iq_mmq_prepare(layer.w13_qweight_type.weight_type, layer.w2_qweight_type.weight_type)

    def apply(self, layer: torch.nn.Module, dispatch_output: Any) -> Any:
        raise GgufRowsError("a tier module of GGUF rows is computed by the tiers of FORMHP alone")


def fill(checkpoint: Any, modules: Iterable[Tuple[int, torch.nn.Module, List[Tuple[int, int]]]], threads: Optional[int] = None) -> Tuple[int, int]:
    """Reads the experts of a tier into its modules: ``modules`` = (block, its module, [(expert, slot)]); ``checkpoint`` = ``loaders/gguf.GgufCheckpoint``. -> (experts, bytes).

    The files are read by ``threads`` at once (FLLIPER_FORMHP_GGUF_LOAD_THREADS, 8), an expert into page-locked memory and from there to its slot; in the order the experts lie in the files."""
    n = max(1, int(threads or os.environ.get("FLLIPER_FORMHP_GGUF_LOAD_THREADS", "") or 8))
    jobs = [(l, m, e, s) for l, m, places in modules for e, s in sorted(places)]
    if not jobs:
        return 0, 0
    cuda = jobs[0][1].w13_qweight.is_cuda
    room = max(int(m.w13_qweight[0].numel()) + int(m.w2_qweight[0].numel()) for _l, m, _e, _s in jobs)
    import queue

    free: "queue.Queue[torch.Tensor]" = queue.Queue()
    for _ in range(2 * n):
        free.put(torch.empty(room, dtype=torch.uint8, pin_memory=cuda))

    def read(job):
        """One expert's bytes in a staging buffer (gate, up, down)."""
        l, m, e, _s = job
        buf, at = free.get(), 0
        try:
            for proj in ("gate_proj", "up_proj", "down_proj"):
                src = checkpoint.projection_bytes(l, e, proj)
                buf[at: at + src.size].numpy()[:] = src.reshape(-1)
                at += src.size
        except BaseException:
            free.put(buf)
            raise
        return buf, at

    total = 0
    with ThreadPoolExecutor(n, thread_name_prefix="gguf-experts") as pool:
        waiting: List[Any] = []
        it = iter(jobs)

        def more() -> None:
            job = next(it, None)
            if job is not None:
                waiting.append((job, pool.submit(read, job)))

        for _ in range(n):                                      # (never more under way than there are buffers behind them)
            more()
        while waiting:
            (l, m, e, s), got = waiting.pop(0)
            buf, size = got.result()
            a, b = m.w13_qweight.data[s], m.w2_qweight.data[s]
            if int(a.numel()) + int(b.numel()) != size:
                raise GgufRowsError(f"block {l} expert {e}: {size} bytes in the checkpoint, {int(a.numel()) + int(b.numel())} in its slot")
            a.copy_(buf[: a.numel()].view(a.shape)), b.copy_(buf[a.numel(): size].view(b.shape))
            free.put(buf)
            total += size
            more()
    return len(jobs), total
