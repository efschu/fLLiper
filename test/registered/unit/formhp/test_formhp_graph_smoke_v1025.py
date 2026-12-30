# SPDX-License-Identifier: Apache-2.0
"""formhp-v-1025: the GPU smoke script, run in its CPU dry mode (no GPU, no kernels): peer THREADS over the real host-staged window wire,
a dense Python poller over a mapped mailbox, the eager runtime vs the captured program's eager twin; the script's own bookkeeping
(inputs, worlds, comparison, JSON line, exit codes) is exercised here so the GPU window only has to run it."""

from __future__ import annotations

import importlib.util
import json
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

SCRIPT = os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "scripts", "formhp", "formhp_graph_smoke.py")


@pytest.fixture(scope="module")
def smoke():
    spec = importlib.util.spec_from_file_location("formhp_graph_smoke", os.path.abspath(SCRIPT))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # @dataclass resolves its module through sys.modules
    spec.loader.exec_module(mod)
    return mod


def test_cpu_dry_run_matches_eager_and_dense_and_prints_the_json_line(smoke, tmp_path, capsys):
    out = tmp_path / "s.json"
    rc = smoke.main(["--cpu-dry", "--layers", "4", "--experts", "24", "--hidden", "64", "--topk", "3", "--rows", "3", "--rounds", "3",
                     "--out", str(out)])
    assert rc == 0
    line = [l for l in capsys.readouterr().out.splitlines() if l.startswith(smoke.MARKER)][-1]
    rec = json.loads(line[len(smoke.MARKER):])
    assert rec["ok"] and rec["match_eager"] and rec["match_dense"] and rec["eager_matches_dense"]
    assert rec["abort_word"] == 0 and rec["errors"] == [] and rec["cursor_round"] == 3 and rec["door_served"] == 12
    assert rec["ms_per_window_synced"] > 0 and rec["eager_ms_per_window"] > 0
    assert json.load(open(out))["ok"] is True


def test_rows_over_the_door_slot_exit_cleanly(smoke):
    with pytest.raises(SystemExit):
        smoke.main(["--cpu-dry", "--rows", "9"])


def test_the_fake_model_is_exact_so_every_summation_order_agrees(smoke):
    import torch

    m = smoke.Model.build(3, 24, 64, 3)
    h, ids, w, sh = smoke.make_inputs(m, 3, 5, "cpu")
    for layer in range(3):
        tot = 0
        for tier in (smoke.TIER_HOST, smoke.TIER_PEER1, smoke.TIER_PEER2, smoke.TIER_CPU):
            cls = m.tmap.classify(layer, ids[layer])
            src = cls.cpu_row if tier == smoke.TIER_CPU else cls.local_slot
            mask = cls.masks[tier]
            slots = torch.where(mask, src.to(torch.int32), torch.full_like(src, -1, dtype=torch.int32))
            wt = torch.where(mask, w[layer], torch.zeros_like(w[layer]))
            tot = tot + m.tier_fn(tier)(layer, h[layer], slots, wt)
        assert torch.equal(tot, m.dense(layer, h[layer], ids[layer], w[layer]))
