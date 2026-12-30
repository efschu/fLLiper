# SPDX-License-Identifier: Apache-2.0
"""ML5-LOGIT-TAP for the Qwen: the end of the model at chosen positions of a prompt, for the comparison of two ways of adding in the prompt kernels (16-bit partial sums on and off). Through
the real Qwen4ExpModel.forward on the CPU: the rows written are the final mixer's own, at the prompt's positions, behind a cached prefix too; only of the requests whose id asks for it; never of the
drafter's pass over the same prompt; and nothing is asked for, nothing is written while the switch is off."""
from __future__ import annotations

import os
import pathlib
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_mtp_prefill_1224 as P  # noqa: E402
from test_formhp_mtp_prefill_1224 import drafter, small, world  # noqa: E402,F401 -- the model's own class, built by its constructors
from flliper.srt import ml5_logit_tap as T  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

ENV = "FLLIPER_ML5_LOGIT_TAP"


@pytest.fixture
def asked(drafter, small, monkeypatch, tmp_path):  # noqa: F811
    """One pass of two requests, the second behind a cached prefix of 7 tokens: call(switch, rids, drafter's own pass or the model's) -> (files, the final mixer's rows)."""
    monkeypatch.setenv(T.DIR_ENV, str(tmp_path))
    make, mix, seen = P._batch, drafter.model.hyper_connection_mixer.mix, []
    assert drafter.model._is_a_drafter()                            # one layer without a cache of its own: that is why it can run here

    def run(value, rids, own=False):
        monkeypatch.setenv(ENV, value) if value is not None else monkeypatch.delenv(ENV, raising=False)
        monkeypatch.setattr(P, "_batch", lambda *a: (fb := make(*a), setattr(fb, "rids", list(rids)))[0])
        if not own:
            monkeypatch.setattr(drafter.model, "_is_a_drafter", lambda: False)
        monkeypatch.setattr(drafter.model.hyper_connection_mixer, "mix", lambda x: (seen.append(mix(x)), seen[-1])[1])
        for f in tmp_path.iterdir():
            f.unlink()
        P._pass(drafter, monkeypatch, switch=False, **P.CASE)
        return sorted(p.name for p in tmp_path.iterdir()), seen[-1][0]

    return run, tmp_path


def test_the_rows_of_the_named_request_at_its_own_positions(asked):
    run, d = asked
    files, end = run("4:tap-", ["user", "tap-b"])
    assert files == ["tap-b_7.pt"], "the other request is never written"
    got = torch.load(d / files[0], weights_only=True)
    assert got["positions"].tolist() == [7, 11, 15, 19, 23] and got["rows"] == 20 and got["rid"] == "tap-b"
    assert torch.equal(got["hidden"], end[30:][[0, 4, 8, 12, 16]]), "the final mixer's own rows, the request's part of the pass"
    files, end = run("16:tap-", ["tap-a", "tap-b"])
    assert files == ["tap-a_0.pt", "tap-b_7.pt"]
    assert torch.equal(torch.load(d / "tap-a_0.pt", weights_only=True)["hidden"], end[[15]]) and torch.equal(torch.load(d / "tap-b_7.pt", weights_only=True)["hidden"], end[30:][[8]])


def test_the_line_names_the_request_the_rows_and_its_own_time(asked, caplog):
    """What the driver of the comparison reads (karte/v100/summen16/summen16.py): the instrument's time is taken off the reading time."""
    import re

    run, _d = asked
    with caplog.at_level("INFO", logger=T.logger.name):
        run("4:tap-", ["user", "tap-b"])
    lines = [m for m in caplog.messages if "ML5-LOGIT-TAP" in m]
    assert len(lines) == 1
    assert re.findall(r"ML5-LOGIT-TAP (\d+) rows of (\S+) .*? in ([\d.]+) ms", lines[0])[0][:2] == ("5", "tap-b")


def test_the_drafters_own_pass_over_the_prompt_is_not_the_models(asked):
    run, _d = asked
    assert run("4:tap-", ["tap-a", "tap-b"], own=True)[0] == []


@pytest.mark.parametrize("value", [None, "", "0", "4", "0:tap-"])
def test_off_is_off(asked, monkeypatch, value):
    run, _d = asked
    if value in (None, "", "0"):
        monkeypatch.setattr(T, "take_prompt", lambda *a: pytest.fail("asked although the switch is off"))
    assert run(value, ["tap-a", "tap-b"])[0] == []


def _pass_of_two(monkeypatch, tmp_path, value):
    from types import SimpleNamespace

    monkeypatch.setenv(T.DIR_ENV, str(tmp_path))
    monkeypatch.setenv(ENV, value)
    fb = SimpleNamespace(forward_mode=P.ForwardMode.EXTEND, rids=["user", "tap-b"], extend_seq_lens=torch.tensor([10, 20]), extend_prefix_lens=torch.tensor([0, 100]))
    rows = torch.arange(30, dtype=torch.float32)[:, None]
    return fb, rows.expand(30, 4).to(torch.bfloat16), [(rows + 100 * k).expand(30, 6).to(torch.bfloat16) for k in range(1, 4)]                # a drafter's three layers of the target


def test_what_the_drafter_reads_comes_along_at_its_own_positions(monkeypatch, tmp_path):
    """Every captured row of the named request, whatever the step; of a pass that captures only the rows a draft can still read, those."""
    fb, hidden, draft = _pass_of_two(monkeypatch, tmp_path, "8+draft:tap-")
    (f,) = T.take_prompt(hidden, fb, draft, None)
    got = torch.load(f, weights_only=True)
    assert got["positions"].tolist() == [103, 111, 119] and got["hidden"][:, 0].tolist() == [13.0, 21.0, 29.0]
    assert got["draft_positions"].tolist() == list(range(100, 120)) and tuple(got["draft"].shape) == (20, 3, 6)
    assert torch.equal(got["draft"][:, 1, 0].float(), (torch.arange(10, 30) + 200).to(torch.bfloat16).float())
    (f,) = T.take_prompt(hidden, fb, [t[6:25] for t in draft], (6, 25))
    got = torch.load(f, weights_only=True)
    assert got["draft_positions"].tolist() == list(range(100, 115)) and got["draft"][:, 0, 0].tolist() == [float(torch.tensor(100.0 + i).to(torch.bfloat16)) for i in range(10, 25)]
    (f,) = T.take_prompt(hidden, fb, [t[:9] for t in draft], (0, 9))
    assert "draft" not in torch.load(f, weights_only=True), "none of the captured rows is this request's"


def test_features_that_do_not_fit_the_pass_are_named_and_left_out(monkeypatch, tmp_path, caplog):
    fb, hidden, draft = _pass_of_two(monkeypatch, tmp_path, "8+draft:tap-")
    for wrong, said in ((None, "captured none"), ([], "captured none"), (draft[:2] + [draft[2][1:]], "rows for the rows 0 .. 30")):
        caplog.clear()
        with caplog.at_level("WARNING", logger=T.logger.name):
            try:
                (f,) = T.take_prompt(hidden, fb, wrong, None)
            except Exception as exc:  # noqa: BLE001 -- a measuring mode must not end the pass it looks at
                pytest.fail(f"the instrument ended the pass: {type(exc).__name__}: {exc}")
        got = torch.load(f, weights_only=True)
        assert "draft" not in got and got["positions"].tolist() == [103, 111, 119] and said in caplog.text
    fb, hidden, draft = _pass_of_two(monkeypatch, tmp_path, "8:tap-")
    (f,) = T.take_prompt(hidden, fb, draft, None)
    assert "draft" not in torch.load(f, weights_only=True), "not asked for"


def test_a_pass_whose_rows_are_not_its_requests_is_named_not_written(monkeypatch, tmp_path, caplog):
    from types import SimpleNamespace

    monkeypatch.setenv(T.DIR_ENV, str(tmp_path))
    monkeypatch.setenv(ENV, "4:tap-")
    fb = SimpleNamespace(forward_mode=P.ForwardMode.EXTEND, rids=["tap-a"], extend_seq_lens=torch.tensor([10]), extend_prefix_lens=torch.tensor([0]))
    with caplog.at_level("WARNING", logger=T.logger.name):
        assert T.take_prompt(torch.zeros(12, 4), fb) == [] and not list(tmp_path.iterdir())
    assert "ML5-LOGIT-TAP" in caplog.text and "12 rows" in caplog.text
    assert len(T.take_prompt(torch.zeros(10, 4), fb)) == 1


def test_the_switch_reaches_the_running_server():
    from flliper.srt import formhp_pf2b_switches as sw

    assert ENV in sw.NAMES
