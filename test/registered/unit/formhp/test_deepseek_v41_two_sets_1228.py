"""Every length of a DeepSeek-V4.1 round recorded twice in one start, with the shared expert in front of the router and behind the request (FLLIPER_DS41_ROUND_AB, formhp_window_fork.compare_launches): what is recorded
under which label, which set a round replays, what the clock says of it, and what the plan holds for it. (That the second set's order is the one of before: test_deepseek_v41_shared_early_1229.)"""
import logging

import pytest
from test_v100_window_fork_1223 import _RungRunner

from flliper.srt import formhp_window_fork as fk
from flliper.srt.models import deepseek_v41_server as S


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for name in (fk.ENV, fk.ARM_ENV, fk.WINDOW.rank_env, S.ENV_TWO_SETS):
        monkeypatch.delenv(name, raising=False)
    fk.reset_for_tests()
    yield
    fk.reset_for_tests()


class Runner(_RungRunner):
    """What stands in a recording: the window's order, and whether the launches were as before."""

    def capture_one_shape(self, bs, forward, stream_idx=None, label=None):
        super().capture_one_shape(bs, forward, stream_idx, label)
        self.graphs[label] += ("old" if fk.as_before() else "new",)


def test_two_recordings_a_rung_that_differ_in_the_launches_alone(monkeypatch):
    fk.compare_launches()
    r = Runner()
    r.capture((32, 96))
    assert r._fork_orders == {"ctx96": (1, 0), "ctx32": (1, 0)} and not fk.both() and not fk.as_before()
    for arm, of in ((None, "new"), ("0", "old"), ("1", "new")):
        monkeypatch.delenv(fk.ARM_ENV, raising=False) if arm is None else monkeypatch.setenv(fk.ARM_ENV, arm)
        for rung in (32, 96):
            assert r.replay(rung) == (("fork", rung, of), 1)             # (the window forks in both: its clocks and prices go on)
            assert fk.replay_set() == int(of == "new")
    line = fk.say(r._fork_orders)
    assert "SELFTEST OK" in line and "both sets of launches in ctx32,ctx96" in line


def test_the_clock_is_told_each_set_s_own_rank(monkeypatch):
    """The early shared expert runs on the window's side stream, the late one on the stream that goes first: a line about one does not carry what was recorded last."""
    fk.compare_launches()
    fk.note_forked(False)
    with fk.second_scope():
        fk.note_forked(True)
    for arm, first in ((1, 0), (0, 1), (1, 0)):
        fk.note_replay(arm, True)
        assert (fk.replay_set(), fk.replay_arm(), fk.replay_rank()) == (arm, 1, first)


def test_every_window_is_stamped_where_two_sets_are_compared(monkeypatch):
    from flliper.srt.layers.moe import formhp_hostsplit as hs

    monkeypatch.setattr(hs, "HostSplit", lambda layers, device, stride: stride)
    one = hs.hostsplit_from_env(40, "cpu")
    fk.compare_launches()
    assert one > 1 and hs.hostsplit_from_env(40, "cpu") == 1


def test_a_start_without_it_has_one_set(monkeypatch):
    r = Runner()
    r.capture((32,))
    monkeypatch.setenv(fk.ARM_ENV, "0")
    assert r._fork_orders == {"ctx32": (1,)} and r.replay(32) == (("fork", 32, "new"), 1) and fk.replay_set() is None


def test_the_forks_own_comparisons_go_first(monkeypatch):
    fk.compare_launches()
    monkeypatch.setenv(fk.ENV, "ab")
    r = Runner()
    r.capture((32,))
    assert r.graphs[f"ctx32-{fk.INLINE}"] == ("old", 32, "new")
    fk.reset_for_tests(), fk.compare_launches()
    monkeypatch.setenv(fk.ENV, "0")
    assert not fk.two_sets()


def test_a_stray_in_the_second_set_leaves_the_first(caplog):
    fk.compare_launches()
    r = Runner()
    real = r.capture_one_shape

    def strays(bs, forward, stream_idx=None, label=None):
        real(bs, forward, stream_idx, label)
        if fk.as_before():
            fk.guard(2, (1,), (2,))

    r.capture_one_shape = strays
    with caplog.at_level(logging.ERROR):
        r.capture((32,))
    assert r._fork_orders == {"ctx32": (1,)} and "second recording of ctx32" in caplog.text


def test_the_clocks_line_names_the_set():
    assert fk.line_part([dict(arm=1, first=1, set=1)]).startswith("launches=new fork=1") and fk.line_part([dict(arm=1, first=1, set=0)]).startswith("launches=old fork=1")
    assert fk.line_part([dict(arm=1, first=1, set=None)]).startswith("fork=1") and fk.line_part([]).startswith("fork=-")


def test_the_server_asks_for_it_only_with_something_to_compare(monkeypatch, caplog):
    ask = S.DeepseekV41ForCausalLM._compare_rounds
    with caplog.at_level(logging.INFO):
        monkeypatch.setattr(S, "SHARED_EARLY", False)
        ask()
        assert not fk.two_sets() and "does not start early in the first one either" in caplog.text
        monkeypatch.setattr(S, "SHARED_EARLY", True)
        ask()
        assert fk.two_sets() and not fk.as_before() and f"{fk.ARM_ENV}=0 in the switch file replays the second set" in caplog.text
        fk.reset_for_tests(), monkeypatch.setenv(fk.ENV, "ab")
        ask()
        assert "goes first" in caplog.text


def test_the_plan_holds_the_second_set(monkeypatch):
    import flliper.srt.formhp_loader_plan as LP
    import flliper.srt.formhp_model_geometry as MG
    from flliper.srt import formhp_construct as FC
    from flliper.srt.formhp_plan import FormHPPosts
    from flliper.srt.formhp_vram_ledger import DS41_TWO_SETS_MIB

    text = dict(num_hidden_layers=40, sliding_window=128, head_dim=512, index_head_dim=128, compress_ratios=[0, 0] + [2] * 18 + [1] * 20, kv_source_layer_ids=[2, 8, 14, 20], num_nextn_predict_layers=3)
    monkeypatch.setattr(LP, "read_tensor_table", lambda d: []), monkeypatch.setattr(MG, "read_config", lambda d: {"text_config": text})
    mib = lambda: FC._measure_posts_ds41(FormHPPosts.section_2_3(mtp_gib=0.0), "a model")[0].dense_gib * 1024  # noqa: E731
    one = mib()
    assert not S.two_sets()
    monkeypatch.setenv(S.ENV_TWO_SETS, "1")
    assert S.two_sets() and mib() == pytest.approx(one + DS41_TWO_SETS_MIB)
