"""FORMHP-PROJECTION on DeepSeek-V4.1: made-up directions behind the attention (``wo_b``) of two blocks, a strength a request, through the serving class's own prompt pass, decode round
and round of two requests (the small random model of test_deepseek_v41_step_1227). On a card the round is recorded once and replayed under every strength."""
import json
from types import SimpleNamespace as NS

import pytest
import torch

from flliper.srt import projection as prj
from flliper.srt.model_executor.forward_batch_info import ForwardMode
from flliper.srt.models.deepseek_v41_server import DeepseekV41ForCausalLM as M, Pace, RUNG
from flliper.srt.models.deepseek_v41_step import Fixed
from flliper.srt.projection import artifact as art
from test_deepseek_v41_step_1227 import DEV, GROUPS, HID, VOCAB, first_of_equals, model, torch_forms  # noqa: F401

PLACES = (2, 5)
WO_B = "layers.{}.attn.wo_b".format
IDS = torch.randint(0, VOCAB, (80,), generator=torch.Generator().manual_seed(12))


@pytest.fixture(autouse=True)
def _no_card_records_nothing(monkeypatch):
    if DEV == "cpu":
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)      # (it raises on a machine without a card)


def direction(l):
    return torch.nn.functional.normalize(torch.randn(HID, generator=torch.Generator().manual_seed(100 + l)), dim=0).to(DEV)


def weights(edited=False):
    """The small model; the named blocks write a good deal along their direction, unless ``edited``: then nothing."""
    m, emb = model()
    for l in PLACES:
        w, d = m.get(WO_B(l)), direction(l)
        w += torch.randn((w.shape[0], 1), generator=torch.Generator().manual_seed(l)).to(DEV) * d * 0.3
        if edited:
            w -= (w @ d)[:, None] * d
    return m, emb


class Served(M):
    """The serving class around the small model: what the runner calls and the projection asks."""

    def __init__(self, m, emb, wide=0, host=True):
        torch.nn.Module.__init__(self)
        packed = {WO_B(l): {"trellis": torch.empty((GROUPS, HID // 16, 48), dtype=torch.int16)} for l in range(m.cfg.layers)}
        self.trunk = NS(packed=packed, lin=lambda n, x: x if n == "head" else m.lin(n, x), embed=emb) if host else None
        self.text, self.cfg, self.host, self.home = m, m.cfg, host, torch.device(DEV)
        self.fixed = Fixed(m, 256, wide=wide) if wide else None                 # as with one request slot; without it: the sequence form of several
        self.drafter = self.lm_head = self._round = self._ahead_job = None
        self._states, self.clock, self.stats, self._rung, self.pace = {}, {}, {"rounds": 0, "tokens": 0, "rows": 0}, 256 * 16 + 1, Pace([1])
        self.paces = [self.pace]
        self.logits_processor = lambda ids, rows, head, fb: rows
        self.round_ids, self.round_pos, self._ahead, self._along, self.round_talk = (torch.arange(max(wide, 1), device=DEV) for _ in range(5))
        self.round_logits = torch.zeros((max(wide, 1), HID), device=DEV)

    def serve(self, mode, *pieces):
        """``pieces``: (slot, strength, first position, token ids) a request. The scheduler's write and the runner's watch stand before the pass, as in the server."""
        ids, pos = torch.cat([p[3] for p in pieces]).to(DEV), torch.cat([torch.arange(a, a + len(i)) for _n, _s, a, i in pieces]).to(DEV)
        fb = NS(forward_mode=mode, reqs=[NS(projection_scale=s) for _n, s, _a, _i in pieces], batch_size=len(pieces), orig_seq_lens=None, input_ids=ids, positions=pos,
                req_pool_indices=torch.tensor([p[0] for p in pieces]), extend_seq_lens=torch.tensor([len(p[3]) for p in pieces]))
        prj.before_batch(fb), prj.at_launch(fb)
        out = self.forward(ids, pos, fb)
        assert self.text.batch is None                                          # nothing holds the batch behind its pass
        return (out if torch.is_tensor(out) else out.next_token_logits).clone()

    def answer(self, strength, prompt=40, tokens=6, slot=0):
        """The rows of a prompt, then of its tokens one after the other."""
        rows = [self.serve(ForwardMode.EXTEND, (slot, strength, 0, IDS[:prompt]))]
        return torch.cat(rows + [self.serve(ForwardMode.DECODE, (slot, strength, i, IDS[i:i + 1])) for i in range(prompt, prompt + tokens)])


def manifest(folder, layers, **change):
    from safetensors.torch import save_file

    save_file({f"layer_{l:06d}": direction(l).cpu().contiguous() for l in layers}, str(folder / "directions.safetensors"))
    m = weights()[0]
    doc = {"format_version": 1, "projection": {"name": "abl", "tap_point": "sublayer_output_v1", "compute_dtype": "float32", "max_scale": 1.5},
           "model": {"hidden_size": HID, "layer_count": m.cfg.layers}, "calibration": {"method": "checkpoint-delta-rank-1-v1"},
           "layers": [{"layer": l, "site": "mixer", "tensor": f"layer_{l:06d}", "directions": 1, "reference_strength": 1.0,
                       "row_norms": {"wo_b": float((m.get(WO_B(l)) @ direction(l)).norm())}, **change} for l in layers],
           "artifacts": {"tensor_file": "directions.safetensors", "tensor_sha256": art.sha256_file(str(folder / "directions.safetensors"))}}
    (folder / "manifest.json").write_text(json.dumps(doc))
    return str(folder / "manifest.json")


@pytest.fixture
def on(tmp_path, monkeypatch):
    monkeypatch.setenv(prj.MANIFEST_ENV, manifest(tmp_path, PLACES))
    prj.reset_for_tests()
    yield lambda **kw: _attached(Served(*weights(), **kw))
    assert prj.runtime() is None or prj.runtime().counts["wrong"] == 0
    prj.reset_for_tests()


def _attached(me):
    assert prj.attach_model(me) is prj.runtime() is not None and set(prj.runtime().layers) == {(l, "mixer") for l in PLACES}
    return me


def _plain(**kw):
    prj.reset_for_tests(None)                                                   # a server without a manifest
    return Served(*weights(**{k: kw.pop(k) for k in ("edited",) if k in kw}), **kw)


def _off(a, b):
    return ((a - b).norm(dim=-1) / b.norm(dim=-1)).sort().values


def _far(a, b, most=5e-2):
    """The rows of ``a`` that are farther from ``b``'s than rounding makes them."""
    return set(((a - b).norm(dim=-1) / b.norm(dim=-1) > most).nonzero().flatten().tolist())


def _on_an_edge(edited, wide, tries=8):
    """The rows where two experts (or two index blocks) of the edited model are as good as equal: a millionth more or less on its two weights and another one is taken. Nothing is projected here. On the
    5090 row 4 is one (0.1585 off, by the projection and by the first of these alike), the other 45 of 46 stay below 0.005."""
    out = set()
    for seed in range(tries):
        s, g = _plain(edited=True, wide=wide), torch.Generator().manual_seed(seed)
        for l in PLACES:
            w = s.text.get(WO_B(l))
            w *= 1 + 1e-6 * torch.randn(w.shape, generator=g).to(w.device)
        out |= _far(s.answer(0.0), edited)
    return out


def _same(a, b):
    return torch.equal(a, b) if DEV == "cpu" else float(_off(a, b).median()) < 1e-2


@pytest.mark.parametrize("wide", [1, 0], ids=["fixed round", "sequence form"])
@pytest.mark.parametrize("strength", [0.0, 0.5, 1.0])
def test_the_share_of_the_direction(on, wide, strength):
    me, seen = on(wide=wide), []
    real = me.text.projected

    def watched(l, upd, site="mixer"):
        if site != "mixer":
            assert torch.equal(real(l, upd.clone(), site), upd)                 # the manifest names no experts' output
            return upd
        was = upd.clone()
        seen.append((l, was, real(l, upd).clone()))
        return upd

    me.text.projected = watched
    me.answer(strength, tokens=3)
    assert len(seen) == 4 * me.cfg.layers                                       # a prompt and three tokens
    for l, was, got in seen:
        if l not in PLACES or not strength:
            assert torch.equal(got, was), l                                     # every bit
            continue
        d = direction(l)
        assert float((was @ d).norm() / was.norm()) > 0.01                      # there was something to take out, a thousand times what is left below
        assert torch.allclose(got @ d, (1.0 - strength) * (was @ d), atol=1e-5 * float(was.norm())) and torch.allclose(got, was - strength * (was @ d)[:, None] * d, atol=1e-5)


@pytest.mark.parametrize("wide", [1, 0], ids=["fixed round", "sequence form"])
def test_strength_one_is_the_edited_weight_and_zero_the_model_as_it_is(on, wide):
    me = on(wide=wide)
    zero, one = me.answer(0.0), me.answer(1.0)
    plain, edited = _plain(wide=wide).answer(0.0), _plain(wide=wide, edited=True).answer(0.0)
    assert _same(zero, plain)
    off = _off(one, edited)
    assert off[len(off) // 2] < 1e-2 and _off(plain, edited).median() > 0.05, off
    far = _far(one, edited)
    assert not far or far <= _on_an_edge(edited, wide), (far, off)


@pytest.mark.parametrize("strengths", [(0.0, 1.0), (1.0, 0.0), (0.5, 1.0)])
def test_two_requests_of_one_round_have_a_strength_each(on, strengths):
    me = on()
    want = [me.answer(s, prompt=n, slot=5)[n:] for s, n in zip(strengths, (40, 9))]            # each alone
    for slot, (s, n) in enumerate(zip(strengths, (40, 9))):
        me.serve(ForwardMode.EXTEND, (slot, s, 0, IDS[:n]))
    for i in range(6):
        got = me.serve(ForwardMode.DECODE, *((slot, s, n + i, IDS[n + i: n + i + 1]) for slot, (s, n) in enumerate(zip(strengths, (40, 9)))))
        assert _same(got, torch.stack([w[i] for w in want])), i
    assert prj.runtime().seat_values[:2] == list(strengths)


def test_one_recording_serves_every_strength(on, monkeypatch):
    """Recorded at strength 0, before any request, a round of three tokens; on the CPU its body runs again instead of the replay."""
    from flliper.srt.model_executor.runner_utils import capture_mode

    me, rt = on(wide=6), prj.runtime()
    me.serve(ForwardMode.EXTEND, (0, 0.0, 0, IDS[:40]))
    st = me._states[0]
    me.fixed.feed(st, IDS[40:43])
    me.round_ids[:3], me.round_pos[:3], me._rung = IDS[40:43].to(DEV), torch.arange(40, 43), 256 * RUNG + 3
    dummy = NS(forward_mode=ForwardMode.DECODE, reqs=None, batch_size=1)

    def body():
        with monkeypatch.context() as c:
            c.setattr(capture_mode, "get_is_capture_mode", lambda: True)
            with torch.no_grad():
                me.forward(None, None, dummy)

    rt.write_seats([0.0])
    again = body
    if DEV == "cuda":
        body(), body()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            body()
        again = g.replay
    rows = {}
    for s in (0.0, 1.0, 0.5, 0.0, 1.0):
        rt.write_seats([s])
        with torch.no_grad():
            me._round_step(me._rung, dummy)                                     # not recorded: a strength of 0 leaves the step out
            want = me.round_logits[:3].clone()
            me.round_logits.zero_()
            again()
        rows[s] = me.round_logits[:3].clone()
        assert _same(rows[s], want), s
    assert float(_off(rows[1.0], rows[0.0]).median()) > 0.05


def test_a_partner_card_has_none_and_another_place_is_refused(on, tmp_path, monkeypatch):
    assert prj.attach_model(Served(*weights(), host=False)) is None and prj.runtime() is None
    monkeypatch.setenv(prj.MANIFEST_ENV, manifest(tmp_path, PLACES, site="ffn"))
    prj.reset_for_tests()
    with pytest.raises(art.ArtifactError, match="block 2 ffn: no weight 'wo_b' here"):     # the figures of a weight that does not write there are no silent nothing
        prj.attach_model(Served(*weights()))
