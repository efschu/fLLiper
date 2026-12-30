"""DeepSeek-V4.1 on the host: the drafter's experts go to their arena rows one by one, whatever order their tensors come in; what outlives a prompt pass is copied out."""
import json
import random
import types

import pytest
import torch

from flliper.srt.expfmt.kernel_impl import exl3_arena as xa
from flliper.srt.models import deepseek_v41 as D
from flliper.srt.models import deepseek_v41_draft_experts as DE
from flliper.srt.models.deepseek_v41_server import DeepseekV41ForCausalLM as M

H, I, K, N = 256, 128, 3, 5


def matrix(n_in, n_out, g):
    return {"trellis": torch.randint(-32768, 32767, (n_in // 16, n_out // 16, 16 * K), dtype=torch.int16, generator=g),
            "suh": torch.randn(n_in, generator=g).half(), "svh": torch.randn(n_out, generator=g).half()}


@pytest.mark.parametrize("asked,keep", [("0", (0, 1, 2, 3, 4)), ("3", (0, 2, 4)), ("9", (0, 1, 2, 3, 4))])
def test_the_drafters_experts_land_in_their_rows(tmp_path, monkeypatch, asked, keep):
    """Those that stay, in ascending order; of the others the loader reads nothing."""
    (tmp_path / "config.json").write_text(json.dumps({"text_config": {"dspark_n_routed_experts": N, "num_nextn_predict_layers": 1, "dspark_num_experts_per_tok": 3}}))
    monkeypatch.setattr(DE, "RANKING", ((4, 0, 2, 1, 3),)), monkeypatch.setattr(DE, "SEEN", ((),)), monkeypatch.setenv(DE.ENV, asked)
    g = torch.Generator().manual_seed(0)
    experts = [{"w1": matrix(H, I, g), "w3": matrix(H, I, g), "w2": matrix(I, H, g)} for _ in range(N)]
    me = types.SimpleNamespace(_draft_raw={}, _draft_blocks={}, _draft_left=0, home=torch.device("cpu"), model_dir=str(tmp_path), host=True)
    me._draft_kept = lambda: M._draft_kept(me)
    parts = [(e, w, p) for e in range(N) for w in ("w1", "w2", "w3") for p in ("trellis", "suh", "svh")]
    random.Random(1).shuffle(parts)
    read = [x for x in parts if M.weight_name_needed(me, "mtp.0.ffn.experts.%d.%s.%s" % x)]
    assert {e for e, _w, _p in read} == set(keep) and len(read) == 9 * len(keep)
    assert M.weight_name_needed(me, "mtp.0.ffn.gate.weight") and M.weight_name_needed(me, "mtp.0.ffn.shared_experts.w1.suh") and not M.weight_name_needed(me, "mtp.0.ffn.experts.0.w1.mul1")
    for e, w, p in read:
        M._place_draft(me, 0, e, w, p, experts[e][w][p])
    want = xa.block_from_projections([tuple(xa.projection(*(experts[e][w][p] for p in ("trellis", "suh", "svh")), "mul1") for w in ("w1", "w3", "w2")) for e in keep])
    assert not me._draft_raw and me._draft_left == 0
    for f in xa.FIELDS:
        assert torch.equal(getattr(me._draft_blocks[0], f), getattr(want, f)), f
    assert xa.check_block(me._draft_blocks[0], H) is None


def test_keep_copies_what_a_pass_left():
    w, o, t = torch.randn(3, 4), (torch.randn(1, 4), torch.randn(1, 4)), torch.randn(5, 4)
    st = D.V41State(window=[None, w], open={2: o, 3: None}, tapped={7: t})
    st.keep()
    for new, old in ((st.window[1], w), (st.open[2][0], o[0]), (st.open[2][1], o[1]), (st.tapped[7], t)):
        assert torch.equal(new, old) and new.data_ptr() != old.data_ptr()
    assert st.window[0] is None and st.open[3] is None
