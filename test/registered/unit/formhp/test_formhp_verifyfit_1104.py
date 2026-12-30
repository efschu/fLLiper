# SPDX-License-Identifier: Apache-2.0
"""formhp-verifyfit-1104: the per-expert DOWN read-back (e1fix v5a, p2p_check_every_down = 1) held back + want = 2 x k x eb for a whole unit at once
-- 230bh (658d3f7c3, ..._1104_055626.D.log): card 0 NEAR-OOM x7 in decode (free at the peak 11 MiB), round transient 641-782 MiB with alloc_retries
while the swap moved 48 experts per seat on two lanes (2 x 48 x ~2.9 MiB = ~280 MiB per seat). The check now runs in pieces the swap staging room
pays; every expert is still checked. CPU only (the engine's moves job is replaced by a recorder)."""

from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.layers.moe import formhp_swap_cascade as SC  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_direct as SD  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_engine as SE  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

MIB = 1 << 20
EB_FIELD = 3 * MIB // 4          # 4 fields x 0.75 MiB = 3 MiB per expert (the 230bh payload ~2.9 MiB)


@pytest.fixture
def lanes(monkeypatch):
    monkeypatch.setattr(SD, "_fields", lambda: ("w13", "w2", "s13", "s2"))
    monkeypatch.setattr(SD, "moves_routes", lambda: (0, False))
    pieces = []

    def run_moves(dev, host, fields, moves, *, what, **kw):
        pieces.append((what, int(host.shape[0]), int(host.numel())))
        return {"runs": 1, "bytes": int(host.numel())}

    monkeypatch.setattr(SE, "run_moves", run_moves)
    ln = object.__new__(SD.DirectLanes)
    ln.check = {"down_checked": 0, "up_checked": 0, "retry_ok": 0}
    ln._layout = lambda seat, layer: {f: (EB_FIELD, 200) for f in ("w13", "w2", "s13", "s2")}
    ln.ptr = lambda seat, layer, f, k: 0
    blk = types.SimpleNamespace(**{f: torch.zeros((200, 1), dtype=torch.uint8) for f in ("w13", "w2", "s13", "s2")})
    verified = []
    ln._down_verify = lambda seat, job, checks, blocks, dev, sync, bad=None: verified.extend(checks)
    SD._VERIFY_SAID["t"] = -1e18
    return ln, pieces, verified, {l: blk for l in range(48)}


def checks(n):
    return [(l % 48, 100 + l, l, 150 + l) for l in range(n)]          # (layer, expert, 5090 slot, 3080 slot)


def test_the_230bh_unit_is_checked_in_pieces_the_staging_room_pays(lanes, monkeypatch):
    ln, pieces, verified, blocks = lanes
    monkeypatch.setattr(SC, "staging_room_bytes", lambda dev: 85 * MIB)        # the booked 256 MiB room over 3 lanes
    ln._verify_moves(0, 19, checks(48), "cpu", True, blocks)
    assert len(verified) == 48                                                # every expert still checked
    sizes = [rows for _w, rows, _b in pieces]
    assert sum(sizes) == 48 and max(sizes) == 85 * MIB // (2 * 3 * MIB) == 14, sizes
    assert max(b for _w, _r, b in pieces) * 2 <= 85 * MIB                      # back + want per piece inside the room
    assert ln.check["verify_split"] >= 1 and ln.check["verify_piece_max_mib"] <= 85.0


def test_without_room_pressure_one_job_as_before(lanes, monkeypatch):
    ln, pieces, verified, blocks = lanes
    monkeypatch.setattr(SC, "staging_room_bytes", lambda dev: 4096 * MIB)
    ln._verify_moves(0, 19, checks(48), "cpu", True, blocks)
    assert [rows for _w, rows, _b in pieces] == [48] and len(verified) == 48 and "verify_split" not in ln.check


def test_never_below_one_expert_and_the_switch_restores_the_whole_unit(lanes, monkeypatch):
    ln, pieces, verified, blocks = lanes
    monkeypatch.setattr(SC, "staging_room_bytes", lambda dev: 0)
    assert SD.verify_step("cpu", 48, 3 * MIB) == 1
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_VERIFY_FIT", "0")
    assert SD.verify_step("cpu", 48, 3 * MIB) == 48
    monkeypatch.setattr(SC, "staging_room_bytes", lambda dev: None)
    monkeypatch.delenv("FLLIPER_FORMHP_SWAP_VERIFY_FIT")
    assert SD.verify_step("cpu", 48, 3 * MIB) == 48                         # no CUDA device / unreadable room: as before


def test_a_mismatch_in_a_piece_reaches_the_repair_with_its_own_checks(lanes, monkeypatch):
    ln, pieces, verified, blocks = lanes
    monkeypatch.setattr(SC, "staging_room_bytes", lambda dev: 2 * 3 * MIB * 10)
    seen = []
    ln._down_verify = lambda seat, job, cks, blocks, dev, sync, bad=None: seen.append((len(cks), bad))
    ln._verify_moves(1, 20, checks(25), "cpu", True, blocks)
    assert [n for n, _b in seen] == [10, 10, 5] and all(b == [] for _n, b in seen)


def test_the_switch_is_registered_default_on():
    from flliper.srt.environ import envs

    assert bool(envs.FLLIPER_FORMHP_SWAP_VERIFY_FIT.get()) is True
