# SPDX-License-Identifier: Apache-2.0
"""A DeepSeek-V4.1 start for several requests is planned as the one for a single request (formhp_construct.OneConversation): the experts lie where they did, and nothing is booked for a conversation nobody has. What stands from the start on is booked: the recordings
and buffers of rounds wider than one conversation's."""
import dataclasses
import json
import re
import types

import pytest

from flliper.srt import formhp_chunk_auto as CA
from flliper.srt import formhp_construct as fc

ONE = 1048576


def launch(folder, requests, tokens, **kw):
    return types.SimpleNamespace(**{**dict(model_path=str(folder), max_running_requests=requests, max_total_tokens=tokens, context_length=ONE, cuda_graph_bs_decode=[1], speculative_num_draft_tokens=None,
                                           speculative_num_steps=None, rank_user_reserve_mib=None, chunked_prefill_size=8192, disable_radix_cache=False), **kw})


@pytest.fixture
def folder(tmp_path):
    def of(name):
        (tmp_path / "config.json").write_text(json.dumps({"architectures": [name], "text_config": {}}))
        return tmp_path

    return of


def test_the_plan_reads_one_conversation(folder):
    from flliper.srt.models.deepseek_v41_server import round_widths

    d = folder("DeepseekV41ForCausalLM")
    alone = launch(d, 1, ONE)
    assert fc.planned(alone, str(d)) is alone
    for n in (2, 4):
        p = fc.planned(launch(d, n, n * ONE), str(d))
        assert (p.max_running_requests, fc._plan_context_tokens(p), p.chunked_prefill_size) == (1, ONE, 8192)
        from flliper.srt import formhp_rows

        assert formhp_rows.plan_rows(p) == formhp_rows.plan_rows(alone)
        assert (fc.peer_ladder_rungs_for(p), fc.peer_ladder_rungs_for(alone)) == (len(round_widths(n)), len(round_widths(1))) == (13, 11)     # (the partner cards record the rounds this start may have, those that read prompts, too)
    few = fc.planned(launch(d, 4, 4096), str(d))
    assert fc._plan_context_tokens(few) == 4096
    other = launch(folder("MistralLarge5ForCausalLM"), 4, 4 * ONE)
    assert fc.planned(other, str(d)) is other


def test_the_launch_and_the_ranks_plan_alike(folder, monkeypatch):
    """All of what the plan is made from, at the launch; and the ranks' own list takes nothing past it."""
    d = folder("DeepseekV41ForCausalLM")
    from flliper.srt import formhp_expert_format as ef
    from flliper.srt import formhp_model_geometry as geometry

    monkeypatch.setattr(ef, "activate_from_checkpoint", lambda *a: None), monkeypatch.setattr(geometry, "from_checkpoint", lambda *a: None)          # (a folder with a config and no weights)
    monkeypatch.setattr(fc, "vision_built_from_server_args", lambda sa: False)
    one, four = (CA.launch_boot_inputs(launch(d, n, n * ONE), (32607, 20480, 20480)) for n in (1, 4))
    assert (one.talks, four.talks, one.peer_ladder_rungs, four.peer_ladder_rungs) == (None, 4, 11, 13)
    assert dataclasses.replace(four, talks=None, peer_ladder_rungs=11) == one and one.seats == 1 and one.context_tokens == ONE
    for m, start in ((fc, "sp = planned(sa, model_dir)"), (CA, "sp = fc.planned(sa, model_dir)")):
        src = open(m.__file__, encoding="utf-8").read()
        assert src.count(start) == 1
        part = src[src.index(start) + len(start):]
        part = part[: part.index("**_geo_kw," if m is fc else "**geo,")]
        assert not re.findall(r"(?:plan_rows|_plan_context_tokens|_plan_gdn_post|peer_ladder_rungs_for)\(sa\b|\(sa, \"max_", part)
