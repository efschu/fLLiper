# SPDX-License-Identifier: Apache-2.0
"""qwen-v100-1223 (FORMHP-QSA-PROMPT): a prompt's rows attend through Basalt's prompt kernel (jit_kernel/qsa_prompt_rows) instead of the Triton rows kernel, where the boot found it faster.

What ran: ``_sparse_attn_rows_int8_fwd``, one program a (row, K/V head) over 2051 cells in steps of 64, every step widening the codes to fp32, syncing all its warps and waiting for the next: 193 ms of
card time in every pass of 14336 rows over a prefix (PREFILLCLOCK attn_launch, Qwen, 23.12.2026), whatever the prefix -- 45 TFLOPS of products. The new kernel gives every warp cells of its own, loads
the next ones while it works and takes the int8 codes straight into the tensor cores (its head tells how).

THE BOOT JUDGES IT, at the end of the rows kernel's own warm-up (rows_prewarm.run_boot_prewarm, before the server is ready): the kernel is held against an FP64 form of the same attention, beside today's
kernel on the same cells -- full lists, lists with holes, counted lists --, then both are timed ON THE CARD (formhp_card_timer) at some widths. A failure of any kind keeps today's kernel, with an ERROR
line; the boot goes on.

THE SHORT PASSES, TOO. Until then a pass of up to 64 rows kept today's kernel, and those are most of them: 877 of 1355 passes of one server run. Today's kernel rounds the
query times the scale, the cells' values and the probabilities to BF16, which a large score notices: with vectors of the size the Qwen's own norm weights give, an output vector is off by 0.29 % as a rule
(this kernel: 0.17 %, the output's own rounding) and by up to 3.5 % where a score is as large as those weights allow. So the kernel that is exact serves every width, and the boot says what that costs.
Only a RECORDED call of up to 64 rows stays where it was: a round of a model that reads its cells through sparse_attn_rows_triton while decoding, too (the Mistral), whose few rows want their cells shared
out over many blocks. The Qwen's rounds have a reader of their own (verify_direct, union_reader).
``FLLIPER_FORMHP_QSA_PROMPT`` (also in the switch file, read at every call): 1 (default) = the new kernel at every width once it passed | auto = the one that was faster at the width nearest to a call's
| 0 = today's kernel.
"""
from __future__ import annotations

import logging
import os
from typing import Any, List, Optional, Tuple

import torch

from flliper.jit_kernel import qsa_prompt_rows as K
from flliper.srt.layers.hc_read_prompt import Cell, cell_for

logger = logging.getLogger(__name__)

TAG = "FORMHP-QSA-PROMPT"
ENV = "FLLIPER_FORMHP_QSA_PROMPT"
#: rows a recorded round of eight sessions has: up to here a recording keeps today's kernel
ROUND_ROWS = 64
TEST_ROWS = 48
TIME_ROWS = (8, 16, 32, 64, 512, 2048, 8192)
#: cells of the pools the timing attends over (a prefix of that length, every row its own 512 blocks of four and the last three)
TIME_CELLS = 57344
FREE_MIB = 1104
#: the contract: an output may be off by two units in the last bf16 place of what it adds up; the log-sum-exp by this much. Not measured by today's kernel (until 23.12. a quarter more than ITS error
#: passed too: it rounds K to bf16 and is off by 0.26 of the terms where a query is large -- that would have let anything through)
TOL, TOL_LSE = 2.0 ** -6, 1e-3


#: what a start says where the prompts stay with today's kernel, whatever the reason
OLD = "THIS SERVER READS ITS PROMPTS WITH THE OLD KERNEL (slower for a long prompt, and it rounds more)"


class RowsState:
    ok: Optional[bool] = None      # None = not looked at
    why: str = ""
    cells: List[Cell] = []
    launches: int = 0


def way() -> str:
    try:
        from flliper.srt.environ import envs

        v = str(envs.FLLIPER_FORMHP_QSA_PROMPT.get())
    except Exception:  # noqa: BLE001 -- a bare unit context
        v = os.environ.get(ENV, "1")
    v = v.strip().lower()
    return "0" if v in ("0", "off", "false", "no") else "1" if v in ("1", "on", "true", "yes") else "auto"


def _capturing() -> bool:
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def _flat(t: torch.Tensor, dt: torch.dtype, align: int) -> bool:
    return t.dtype == dt and t.is_contiguous() and t.data_ptr() % align == 0


def _on_card(q: torch.Tensor) -> bool:
    return q.is_cuda


def attend(q: torch.Tensor, k_pool: torch.Tensor, v_pool: torch.Tensor, rows: torch.Tensor, scale: float, row_counts: Optional[torch.Tensor], geo) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """(out, lse) of a prompt's rows, or None: today's kernel takes them. ``rows`` / ``row_counts``: int32, contiguous (the launcher of today's kernel made them so)."""
    st = RowsState
    n = int(q.shape[0])
    if st.ok is not True or n == 0 or not _on_card(q) or (n <= ROUND_ROWS and _capturing()):
        return None
    w = way()
    c = cell_for(n, st.cells)
    if w == "0" or (w == "auto" and c is not None and not c.new):
        return None
    if not (_flat(q, torch.bfloat16, 16) and _flat(k_pool, torch.uint8, 16) and _flat(v_pool, torch.uint8, 16) and _flat(rows, torch.int32, 4)) or int(rows.shape[0]) != n \
            or K.unfit(q.device, int(q.shape[1]), int(geo.kv_heads), int(q.shape[2]), int(geo.row_bytes)) is not None:
        return None                                                            # the launcher would raise, in the middle of a pass
    st.launches += 1
    return K.prompt_rows(q, k_pool, v_pool, int(geo.row_bytes), int(geo.kv_heads), rows, float(scale), row_counts)


# ------------------------------------------------------------------------------------------------------------------------------------------- the boot's decision
def _pool(cells: int, geo, device, g) -> torch.Tensor:
    """Packed cells as formhp_kvint8 stores them: a code of every group at full range, scales over a few octaves."""
    kv, hd = int(geo.kv_heads), int(geo.head_dim)
    codes = torch.randint(-127, 128, (cells, kv * hd), generator=g, device=device, dtype=torch.int8)
    scales = (torch.exp(torch.randn((cells, kv * hd // 64), generator=g, device=device)) * 0.01).to(torch.float16)
    out = torch.zeros((cells, int(geo.row_bytes)), dtype=torch.uint8, device=device)
    out[:, :kv * hd] = codes.view(torch.uint8)
    out[:, kv * hd:kv * hd + kv * hd // 32] = scales.view(torch.uint8)
    return out


def _lists(n: int, k: int, cells: int, device, g) -> torch.Tensor:
    """[n, k] int32: every row its own blocks of four cells, ascending, the last cells behind them (qsa: 512 blocks and the tail)."""
    blocks, tail = k // 4, k % 4
    whole = (cells - tail) // 4                                                # the tail's cells are in no whole block
    pick = torch.rand((n, whole), generator=g, device=device).topk(min(blocks, whole), dim=-1).indices.sort(-1).values
    r = (pick[:, :, None] * 4 + torch.arange(4, device=device)).reshape(n, -1)
    if tail:
        r = torch.cat([r, torch.arange(cells - tail, cells, device=device).expand(n, tail)], 1)
    return r.to(torch.int32).contiguous()


def _today(q, k_pool, v_pool, rows, scale, counts, geo, shared: bool = False):
    """Today's kernel. ``shared``: as a pass launches it, few rows' cells shared out over several blocks; else one block a row and K/V head."""
    from flliper.srt.layers.attention.qsa import sparse_attn as sa

    n, cfg = int(q.shape[0]), sa._get_rows_config(int(q.shape[0]))
    splits = sa.rows_splits(n, int(geo.kv_heads), int(rows.shape[-1]), int(cfg[0]), sa._sms(q.device)) if shared else 1
    return sa._sparse_attn_rows_int8(q, k_pool[:, None, :], v_pool[:, None, :], rows, scale, counts, geo, cfg, splits=splits)


def _q(n: int, heads: int, hd: int, device, g) -> torch.Tensor:
    return (torch.randn((n, heads, hd), generator=g, device=device) * torch.exp(torch.randn((n, heads, 1), generator=g, device=device))).to(torch.bfloat16)


def selftest(device, heads: int, k: int, scale: float, geo, n: int = TEST_ROWS) -> Tuple[bool, str]:
    g = torch.Generator(device=device).manual_seed(1223)
    cells = max(2 * k, 256) // 4 * 4 + 4
    kp, vp = _pool(cells, geo, device, g), _pool(cells, geo, device, g)
    q = _q(n, heads, int(geo.head_dim), device, g)
    full = _lists(n, k, cells, device, g)
    holes = torch.where(torch.rand(full.shape, generator=g, device=device) < 0.3, torch.full_like(full, -1), full)
    holes[0] = -1                                                              # a row that attends to nothing
    counts = torch.randint(0, k + 1, (n,), generator=g, device=device, dtype=torch.int32)
    led = torch.where(torch.arange(k, device=device)[None, :] < counts[:, None], full, torch.full_like(full, -1))   # as the server's: -1 behind the count (today's kernel reads on to a multiple of 64)
    said = []
    for what, rows, cnt in (("full", full, None), ("holes", holes, None), ("counted", led, counts)):
        want, want_lse, terms = K.reference(q, kp, vp, int(geo.row_bytes), int(geo.kv_heads), rows, scale, cnt)
        err = lambda out: float(((out.double() - want.double()).abs() / terms.double().clamp_min(1e-30)).max())  # noqa: E731
        got, lse = K.prompt_rows(q, kp, vp, int(geo.row_bytes), int(geo.kv_heads), rows, scale, cnt)
        old, _lse = _today(q, kp, vp, rows, scale, cnt, geo)
        e, e_old = err(got), err(old)
        none = torch.isinf(want_lse)
        d = float((lse - want_lse)[~none].abs().max()) if bool((~none).any()) else 0.0
        if not bool(torch.isfinite(got.float()).all()) or not torch.equal(torch.isinf(lse), none) or bool(got[none].any()):
            return False, f"{what} lists: not finite, or something where nothing is attended"
        if not e <= TOL or not d <= TOL_LSE:
            return False, f"{what} lists: off by {e:.2e} of the terms (allowed {TOL:.2e}, today's kernel {e_old:.2e}), log-sum-exp by {d:.1e}"
        said.append(f"{what} {e:.2e} (today {e_old:.2e})")
    return True, "off by at most, of the terms: " + ", ".join(said)


def _room(device) -> int:
    from flliper.srt.formhp_card_room import available_bytes

    return int(available_bytes(device) or 0)


def timing(device, heads: int, k: int, scale: float, geo, widths=TIME_ROWS, card: Any = None, room: Optional[int] = None) -> Tuple[List[Cell], str]:
    from flliper.srt.formhp_card_room import Trial
    from flliper.srt.layers.formhp_card_timer import TorchCard, launch_us

    card = TorchCard(device) if card is None else card
    trial = Trial(device, 3 * heads * int(geo.head_dim) * 2 + 3 * k * 4 + 8 * heads, FREE_MIB << 20, lambda: _room(device) if room is None else room)
    g = torch.Generator(device=device).manual_seed(5)
    kp = vp = None
    out, said = [], []
    for n in widths:
        pools = 0 if kp is not None and room is None else 2 * TIME_CELLS * int(geo.row_bytes)          # (they stay for every width: a room asked anew is without them)
        if why := trial.refuses(n, pools + (n // 8 + 1) * TIME_CELLS):
            said.append(why)
            continue
        if kp is None:
            kp, vp = _pool(TIME_CELLS, geo, device, g), _pool(TIME_CELLS, geo, device, g)
        q = _q(n, heads, int(geo.head_dim), device, g)
        rows = torch.cat([_lists(m, k, TIME_CELLS, device, g) for m in (n // 8,) * 8])
        reps = 5 if n > 1024 else 9
        old = launch_us(lambda: _today(q, kp, vp, rows, scale, None, geo, True), card, reps=reps, warmup=1)
        new = launch_us(lambda: K.prompt_rows(q, kp, vp, int(geo.row_bytes), int(geo.kv_heads), rows, scale), card, reps=reps, warmup=1)
        out.append(Cell(n, old, new, 0))
        f = lambda v: "?" if v is None else f"{v / 1e3:.3f}"  # noqa: E731
        said.append(f"rows={n} today {f(old)} ms new {f(new)} ms -> {'NEW' if out[-1].new else 'today'}" + (" (NEW all the same: it is exact)" if not out[-1].new and way() == "1" else "") + trial.took())
        del q, rows
    return out, "; ".join(said)


def _reason(text: str) -> str:
    """The line that says why: a compiler puts its command and its paths in front of the error."""
    lines = [x.strip() for x in text.splitlines() if x.strip()] or [text]
    return next((x for x in lines if "error:" in x), lines[0])[:400]


def decide(device, heads: int, k: int, scale: float, geo) -> None:
    """Once a process, outside a capture. Never raises."""
    st = RowsState
    if st.ok is not None:
        return
    try:
        why = K.unfit(device, heads, int(geo.kv_heads), int(geo.head_dim), int(geo.row_bytes))
        if why is not None:
            st.ok, st.why = False, why
            logger.warning("%s %s: the prompt kernel does not serve %s", TAG, OLD, why)
            return
        with torch.no_grad():
            ok, why = selftest(device, heads, k, scale, geo)
            st.why = why
            if ok:
                logger.info("%s self-test PASSED (%s)", TAG, why)
            else:
                logger.error("%s self-test FAILED. %s: %s", TAG, OLD, why)
            if ok:
                cells, said = timing(device, heads, k, scale, geo)
                logger.info("%s one launch of %d heads over %d cells a row, card time: %s", TAG, heads, k, said)
                st.cells = cells if any(c.new_us is not None and c.today_us is not None for c in cells) else []
                if not st.cells:
                    logger.error("%s no width could be timed: the new kernel serves every width UNTIMED (%s=0 = today's kernel)", TAG, ENV)
            st.ok = bool(ok)
            if ok and way() == "0":
                logger.warning("%s %s: %s=0", TAG, OLD, ENV)
    except Exception as exc:  # noqa: BLE001 -- today's kernel is always there
        st.ok, st.why = False, f"{type(exc).__name__}: {exc}"
        logger.error("%s could not be judged. %s: %s", TAG, OLD, _reason(st.why))
        if _reason(st.why) != st.why:
            logger.warning("%s in full: %s", TAG, st.why)
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()                                           # the test's pools go back before the next stage of the boot looks at the card


def decide_for(signatures) -> None:
    """The boot's call: the first signature of the rows kernel's warm-up over int8 cells (rows_prewarm)."""
    for sig in signatures:
        geo = sig.get("kv_int8")
        if geo is not None and sig.get("dtype") == torch.bfloat16:
            decide(sig["k_pool"].device, int(sig["heads"]), int(sig["k"]), int(sig["head_dim"]) ** -0.5, geo)
            return
