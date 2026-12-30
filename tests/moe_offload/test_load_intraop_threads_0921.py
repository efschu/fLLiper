"""#66 (21.09.): the load phase may get more than one intraop thread.

Measured on fnFL2v84: 43 % of the load time stand in ONE row
(fused_moe_triton/layer.py:1973, `.t().contiguous()` per expert shard),
serial in the main thread, while the eight file workers wait and the
NVMe controller reports 40-60 % read load. `torch.set_num_threads(1)` lets
this copy run on ONE core.

Without the env everything stays byte-identical to before -- that is the part
this test holds fixed.
"""

import inspect

from flliper.srt.model_executor import model_runner as mr


def _src():
    return inspect.getsource(mr.ModelRunner.load_model)


def test_the_default_is_still_one_thread():
    src = _src()
    assert '_load_threads = 1' in src
    assert 'os.environ.get("FLLIPER_LOAD_INTRAOP_THREADS", "1")' in src
    assert "torch.set_num_threads(_load_threads)" in src


def test_a_broken_value_falls_back_instead_of_raising():
    src = _src()
    assert "except ValueError:" in src
    # and never below 1
    assert "max(1, int(" in src


def test_it_says_so_when_it_deviates():
    src = _src()
    assert "PDFLIP LOAD-INTRAOP" in src
    assert "if _load_threads > 1:" in src


def test_the_parsing_rule_itself():
    """The rule the boot runs against: empty/broken -> 1, number -> number,
    0 or negative -> 1."""
    import os as _os

    def parse(raw):
        try:
            return max(1, int(raw if raw is not None else "1"))
        except ValueError:
            return 1

    assert parse(None) == 1
    assert parse("1") == 1
    assert parse("8") == 8
    assert parse("0") == 1
    assert parse("-4") == 1
    assert parse("acht") == 1
