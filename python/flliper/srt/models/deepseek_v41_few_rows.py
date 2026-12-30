# SPDX-License-Identifier: Apache-2.0
"""The packed products of a round of one to four tokens of DeepSeek-V4.1 through ExLlamaV3's own kernels for few rows, and those of 6, 8 and 12 through one after them (deepseek_v41_exl3_rows).

WHY. A round's products (attention, shared expert, search, head) are 5.5 ms of its 21 (a trace, 249 launches), and the large ones read their weights at 1.05 TB/s where the 5090 has 1.6. ExLlamaV3 has kernels for
few rows (quant/exl3_gemv_fp32.cu: whole bit rates of the mul1 codebook, sums in fp32, plain blocks of 128 columns); it takes them only where the caller leaves the number of blocks open, and ours is fixed
(layers/quantization/exl3.gemm_force_sms), for an open one lets the project's tuner time its shapes in the middle of a prompt. So they were never asked.

WHAT IT DOES. Once, before the rounds are recorded, every product a round has goes both ways for every number of tokens there is a kernel for, over the weights of several blocks (one block's stand in the card's L2 by the second launch): the answers
are compared block by block, with other rows' sums in the answer's place before the second one, so that a launch that writes nothing is seen; the library has to say that these kernels ran (it returns 0 for them, else the
number of a shape); the times are taken, and the faster way is noted for this shape and number of tokens (:func:`settle`). Nothing else ever leaves the number of blocks open: more tokens, other bit rates and a prompt's pieces have
the fixed launch as before, and the tuner is never reached. What goes wrong with the wider kernel leaves its rounds the fixed launch and the others theirs.

THE WORKSPACE of these kernels (16 MiB a card, past torch's allocator) is made by the first call, which must not stand in a recording: the comparison is that call. The plan books it (:func:`booked_mib`).

NEVER TWO OF THEM AT ONCE. They count the parts of their sums in that workspace: two that run side by side on two streams would mix their sums, and nothing would say so. The fixed launch needs every SM of the card and so
never has another one beside it (layers/quantization/exl3.part_force_sms); these do not. In a round they stand one behind the other: the shared expert, on the window's side stream, is met in front of the window's end
(formhp_graph_window ``_join``), the attention of the block behind it comes after that, and the drafter, whose three-bit products have the fixed launch anyway, waits for the round. Whoever moves a product to another stream
has to keep it so. Beside routed experts of ExLlamaV3's own format the shared one keeps the fixed launch: their kernel has another workspace (exl3_moe_coop, more than one row and expert), but nobody would see it if a later
version changed that.

Where a prompt's pieces may be computed on a stream of their own beside a round (layers/moe/formhp_lane, FLLIPER_FORMHP_PREFILL_FIRST=0), a piece of a few tokens could meet a round's product: there none is asked for.

Third-party project: ExLlamaV3 1.7.5 (MIT, turboderp-org), the kernels in the library this tree ships; no code of it is here.

``FLLIPER_DS41_FEW_ROWS`` = 1 (default) | 0: every product by the fixed launch, as before. Read once, at the start. Where the library has no such kernels, or an answer is another one, the fixed launch stays, and a line says
so."""

from __future__ import annotations

import logging
import mmap
import os
import re
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

from flliper.srt.models import deepseek_v41_exl3_rows as wide_rows
from flliper.srt.models.deepseek_v41_small import card_times

logger = logging.getLogger(__name__)
MARK, ENV = "DS41-FEW-ROWS", "FLLIPER_DS41_FEW_ROWS"
#: tokens these kernels take at the most
MOST = 4
#: how far one way's answer may be from the other's: the fixed launch adds up in fp16 in places
APART = 5e-3
#: blocks whose weights a timing goes through: more than the card's L2 (96 MiB) holds of the large ones
BLOCKS = 8
#: ints of the kernels' workspace that are left for partial sums (exl3_devctx.cuh WORKSPACE_SIZE, exl3_gemv_fp32.cu COUNTERS_CAP), and 128 columns of a launch at the most
PARTIALS, COLUMNS = (16 << 20) // 4 - 8192, 8192

#: the shared expert's products, which run beside the routed ones
SHARED = ("w1 + w3", "w2")
#: (values of an input row, columns of each product, words of a tile, tokens, every product has rows of its own) -> True = the kernels for few rows
Key = Tuple[int, Tuple[int, ...], int, int, bool]


def on() -> bool:
    return os.environ.get(ENV, "1").strip().lower() not in ("0", "false", "off", "no")


def _their_switch() -> bool:
    """The library's own switch as it reads it: C's atoi, so a word is a 0."""
    v = os.environ.get("EXL3_FP32_GEMV")
    m = re.match(r"\s*([+-]?\d+)", v or "")
    return v is None or bool(m and int(m[1]))


def unasked() -> str:
    """"" or why no product of this server goes through these kernels, as far as its environment says (the plan reads it, too)."""
    if not on():
        return f"{ENV}=0"
    if not _their_switch():
        return f"EXL3_FP32_GEMV={os.environ['EXL3_FP32_GEMV']}"
    from flliper.srt.layers.moe import formhp_lane

    return "a prompt's pieces may run on a stream of their own beside a round (FLLIPER_FORMHP_PREFILL_FIRST=0), and two of these kernels must not meet" if formhp_lane.enabled() else ""


def booked_mib() -> int:
    """What the host card's plan holds for the kernels' workspaces, the library's and ours (formhp_construct._measure_posts_ds41)."""
    from flliper.srt.formhp_vram_ledger import EXL3_FEW_ROWS_WORKSPACE_MIB

    return 0 if unasked() else EXL3_FEW_ROWS_WORKSPACE_MIB + wide_rows.booked_mib()


def fits(k: int, out: Sequence[int], words: int, tokens: int) -> bool:
    """The conditions under which the library takes these kernels (exl3_gemv_fp32_try_launch, exl3_mgemm_fp32_try_launch). Where they are not met an open number of blocks would lead to the tuner."""
    if not 1 <= tokens <= MOST or words % 16 or not 5 <= words // 16 <= 8 or k % 128 or any(n % 128 for n in out):
        return False
    wide = len(out) * max(out)
    if wide // 128 > COLUMNS:
        return False
    chunks, most = k // 128, 64 // tokens                        # (parts of an input row, and as many as a block takes: the launch cuts the row, and every cut has partial sums)
    return min(chunks, PARTIALS // (tokens * wide), 32) >= -(-chunks // most)


def has_them(ext: Any) -> str:
    """"" or why the library has no such kernels. It does not say what is in it: its file is searched for the kernels' name."""
    path = getattr(ext, "__file__", None)
    if not path or not os.path.exists(path):
        return "the library is no file that could be looked into"
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
        return "" if m.find(b"exl3_mgemm_fp32_try_launch") >= 0 else "this ExLlamaV3 has no kernels for few rows (1.7.5 has)"


def products(cfg: Any, packed: Dict[str, Any], shared: bool = True) -> List[Tuple[str, List[Tuple[str, ...]], bool]]:
    """What a round multiplies: (what it is called, the names of one launch's products block by block, every product has rows of its own); ``shared`` = the shared expert's, too."""
    blocks = lambda *parts: [tuple(f"layers.{l}.{p}" for p in parts) for l in range(cfg.layers) if all(f"layers.{l}.{p}" in packed for p in parts)][:BLOCKS]  # noqa: E731
    got = [("wq_a + wkv", blocks("attn.wq_a", "attn.wkv"), False), ("wq_b", blocks("attn.wq_b"), False), ("wo_a", blocks(*(f"attn.wo_a.slice.{g}" for g in range(cfg.groups))), True), ("wo_b", blocks("attn.wo_b"), False),
           ("w1 + w3", blocks("ffn.shared_experts.w1", "ffn.shared_experts.w3"), False), ("w2", blocks("ffn.shared_experts.w2"), False), ("search", blocks("attn.indexer.wq_b"), False),
           ("head", [("head",)] if "head" in packed else [], False)]
    return [g for g in got if g[1] and (shared or g[0] not in SHARED)]


def key_of(packed: Dict[str, Any], names: Sequence[str], tokens: int, apart: bool) -> Key:
    ps = [packed[n]["trellis"] for n in names]
    return int(ps[0].shape[0]) * 16, tuple(int(p.shape[1]) * 16 for p in ps), int(ps[0].shape[2]), int(tokens), bool(apart)


def settle(trunk: Any, shared: bool = True, times: Optional[Callable[..., List[float]]] = None) -> Dict[Key, bool]:
    """``trunk.few`` for the products of ``trunk`` (deepseek_v41_server._Trunk). Before anything is recorded. ``shared`` = False: the routed experts are ExLlamaV3's, the shared one runs beside them by the fixed launch."""
    trunk.few, trunk.wide = {}, None
    if trunk.home.type != "cuda" and times is None:
        return trunk.few
    why = unasked()
    if why:
        logger.info("%s off (%s): every product of a round by the fixed launch", MARK, why)
        return trunk.few
    t0, theirs, ours = time.perf_counter(), _theirs(trunk), wide_rows.of(trunk.home)
    if ours[0] is not None and (lies := wide_rows.misplaced(trunk.packed)):
        ours = None, lies
    trunk.wide = ours[0]
    said: Dict[str, List[str]] = {}
    table: Dict[Key, bool] = {}
    for name, why, tokens, takes in (("ExLlamaV3's kernels for few rows", theirs, range(1, MOST + 1), fits), ("the kernel after them for more", ours[1], wide_rows.TOKENS, wide_rows.takes)):
        try:
            if why:
                raise _Without(why)
            got: Dict[Key, bool] = {}
            for what, blocks, apart in products(trunk.cfg, trunk.packed, shared):
                for T in tokens:
                    key = key_of(trunk.packed, blocks[0], T, apart)
                    if any(key_of(trunk.packed, names, T, apart) != key for names in blocks) or not takes(*key[:4]) or len(blocks[0]) > 1 and not all(trunk.bundled(names, T, apart) for names in blocks):
                        continue
                    slow, fast = _both(trunk, what, blocks, key, times or card_times)
                    got[key] = trunk.few[key] = fast < slow
                    said.setdefault(what, []).append(f"{T}: {slow:.1f} -> {fast:.1f}{'' if fast < slow else ' (stays)'}")
            table.update(got)
        except Exception as exc:  # noqa: BLE001 -- a start does not end for a faster way: said, and the fixed launch stays
            level = logging.WARNING if isinstance(exc, _Without) else logging.ERROR
            logger.log(level, "%s NOT IN USE: %s: %s; its rounds' products go through the fixed launch, as before", MARK, name, f"{'' if isinstance(exc, _Without) else type(exc).__name__ + ': '}{str(exc).strip()[:300]}")
        trunk.few = dict(table)
    if not any(quick and key[3] > MOST for key, quick in table.items()):
        trunk.wide = None                                    # (its workspaces go back)
    if table:
        logger.info("%s us a launch on the card by the number of tokens, the fixed launch -> a kernel for few rows: %s | %d of %d take the second, %.1f s (%s=0: none, %s=0: up to %d tokens)", MARK,
                    " | ".join(f"{what} {', '.join(v)}" for what, v in said.items()), sum(table.values()), len(table), time.perf_counter() - t0, ENV, wide_rows.ENV, MOST)
    return trunk.few


class _Without(Exception):
    pass


def _theirs(trunk: Any) -> str:
    """"" or why ExLlamaV3's kernels are not to be had."""
    try:
        from flliper.srt.expfmt.kernel_impl import exl3_cuda

        return has_them(exl3_cuda.ext()) or ("a card before Ampere" if trunk.home.type == "cuda" and torch.cuda.get_device_capability(trunk.home) < (8, 0) else "")
    except Exception as exc:  # noqa: BLE001
        return f"{type(exc).__name__}: {str(exc).strip()[:300]}"


@torch.no_grad()
def _both(trunk: Any, what: str, blocks: Sequence[Tuple[str, ...]], key: Key, times: Callable[..., List[float]]) -> List[float]:
    """us a launch by the fixed launch and by the kernels for few rows, whose answers have been compared; an error if they are others."""
    k, _out, _words, T, apart = key
    n, g = len(blocks[0]), torch.Generator("cpu").manual_seed(T)
    x = torch.randn((n, T, k) if apart else (T, k), generator=g, dtype=torch.float32, device="cpu").to(trunk.home, torch.float16)

    def way(quick: bool, some: Sequence[Tuple[str, ...]] = blocks, x: torch.Tensor = x) -> List[torch.Tensor]:
        trunk.few[key] = quick
        for names in some:
            got = trunk.each(names, x) if apart else trunk.many(names, x) if n > 1 else [trunk.lin(names[0], x)]
        return got

    for names in blocks:
        old = [v.float().clone() for v in way(False, [names])]
        way(False, [names], x.flip(-1))                      # (the answer's place holds other sums now)
        new = [v.float() for v in way(True, [names])]
        if trunk.launched != 0:
            raise ValueError(f"{what} for {T} token(s): the library launched another kernel (it says {trunk.launched!r})")
        far = max(float((a - b).norm() / b.norm()) for a, b in zip(new, old))
        if not far <= APART:
            raise ValueError(f"{what} for {T} token(s), {names[0]}: {far:.1e} off the fixed launch's answer")
    return [t / len(blocks) for t in times([lambda: way(False), lambda: way(True)], trunk.home)]
