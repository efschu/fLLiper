"""A V100's decode round through the five launches (formhp_v100_experts_gguf over gguf_routed, host simulation): the sum over the experts of this card, whatever the other lanes ask for, as the ggml ops give it."""
import shutil

import pytest
import torch

pytest.importorskip("gguf")
from flliper.srt.expfmt.kernel_impl import gguf_routed as gr
from flliper.srt.layers.moe import formhp_v100_experts_gguf as vg, formhp_v100_forms as forms, formhp_v100_gguf as vgg

H, I, E, K, CPU = 1024, 256, 12, 4, torch.device("cpu")
TYPES = [(19, 19), (19, 16), (16, 16)]
HELD = [7, 2, 11, 5]


class Ops:
    """The ggml ops' contract, exactly: every lane of ``ids`` times its expert."""

    needs_sm70, name = False, "exact"

    def __init__(self):
        self.calls = 0

    def dequant(self, w, t, rows, cols):
        return gr.unpack(w, t)

    def moe(self, kind, x, w, ids, t, rows, top_k, tokens):
        self.calls += 1
        xs = x.float().repeat_interleave(top_k, 0)
        return torch.stack([gr.unpack(w[int(e)], t) @ xs[j] for j, e in enumerate(ids.reshape(-1))])


class Bank:
    layers, num_experts = [0, 1, 2], E

    def __init__(self, rows):
        self.rows = rows

    def geometry(self):
        return H, I

    def split_gate_up(self):
        return False

    def check_shapes(self, _layer):
        pass

    def types(self, layer):
        return TYPES[layer][0], TYPES[layer][0], TYPES[layer][1]

    def expert_rows(self, layer, experts):
        gu, down = self.rows[layer]
        return {"w1": gu[experts, :I].contiguous().numpy(), "w3": gu[experts, I:].contiguous().numpy(), "w2": down[experts].contiguous().numpy()}


@pytest.fixture
def seat(monkeypatch, tmp_path_factory):
    if shutil.which("g++") is None or shutil.which("make") is None:
        pytest.skip("needs make and g++")
    monkeypatch.setenv("FLLIPER_FORMHP_GRAPH_LIB_DIR", str(tmp_path_factory.getbasetemp()))
    g = torch.Generator().manual_seed(8)
    rows = [(gr.made(a, E, 2 * I, H, 0.05 if a == 19 else 0.007, g), gr.made(b, E, H, I, 0.02 if b == 19 else 0.006, g)) for a, b in TYPES]
    monkeypatch.setattr(vgg, "GgufCheckpoint", lambda _path: Bank(rows))
    sel = forms.Selection(format="gguf", form="raw", act="q8_1", max_experts_per_layer=E, geometry=forms.Geometry(H, I, E, K, 3))
    v = vg.V100ExpertsGguf("made up", {layer: HELD for layer in range(3)}, CPU, selection=sel, ops=Ops(), log=None, spare=1)
    v.limit = 10.0
    return v, rows


@pytest.mark.parametrize("layer", [0, 1, 2])
def test_a_round_of_the_experts_held(seat, monkeypatch, layer):
    v, rows = seat
    g = torch.Generator().manual_seed(layer)
    h, w = torch.randn((3, H), generator=g).to(torch.bfloat16), torch.rand((3, K), generator=g) + 0.1
    ids = torch.tensor([[2, 0, 7, 9], [1, 3, 4, 6], [5, 2, 8, 11]], dtype=torch.int32)     # held: 2, 7 / none / 5, 2, 11
    here = torch.tensor([[e if e in HELD else -1 for e in r] for r in ids.tolist()], dtype=torch.int32)
    want = gr.exact(h, *rows[layer], *TYPES[layer], here, w, 10.0)
    wk = v.work_for(3)
    old = v.decode_into(wk, layer, h, ids, w).clone()
    assert float((old.double() - want).norm() / want.norm()) < 3e-2 and v.ops.calls       # the ops, one by one (exact ones: what is left is the rows' 8 bits for an IQ1_S matrix)
    seen = []
    monkeypatch.setattr(gr, "takes", lambda *a: seen.append(a) or True)
    v.ops.calls = 0
    wk.out.fill_(3.0)
    got = v.decode_into(wk, layer, h, ids, w)
    assert got is wk.out and len(seen) == 1 and v.ops.calls == 0
    assert float((got.double() - want).norm() / want.norm()) < 3e-2 and not got[1].any()


def test_a_free_place_full_of_no_numbers_is_not_read(seat, monkeypatch):
    v, rows = seat
    monkeypatch.setattr(gr, "takes", lambda *a: True)
    ids, w = torch.tensor([[0, 1, 3, 2]], dtype=torch.int32), torch.ones((1, K))
    h = torch.randn((1, H), generator=torch.Generator().manual_seed(1)).to(torch.bfloat16)
    before = v.decode_into(v.work_for(1), 0, h, ids, w).clone()
    place = HELD.index(7)                                        # place 0, where the lanes of everybody else's experts point
    assert place == 0
    v.f["w13"][0][place], v.w2[0][place] = 255, 255
    assert torch.equal(v.decode_into(v.work_for(1), 0, h, ids, w), before)


def test_without_the_launches_the_ops_serve(seat, monkeypatch):
    v, _rows = seat
    monkeypatch.setattr(gr, "run", lambda *a, **k: pytest.fail("asked although this card has not shown them right"))
    v.decode_into(v.work_for(1), 1, torch.zeros((1, H), dtype=torch.bfloat16), torch.zeros((1, K), dtype=torch.int32), torch.ones((1, K)))
    assert v.ops.calls


class Ggml(Ops):
    """The library's own arithmetic, by the formats' definition: activations in 8 bits, 32 to a scale; the sum an IQ1_S row wants is that of the values as they came."""

    def moe(self, kind, x, w, ids, t, rows, top_k, tokens):
        self.calls += 1
        xs = x.float().repeat_interleave(top_k, 0).view(ids.numel(), -1, 32)
        d = xs.abs().amax(-1, keepdim=True) / 127
        q = torch.where(d == 0, 0.0, (xs / torch.where(d == 0, 1.0, d)).round()) * d
        plus, out = xs.sum(-1) - q.sum(-1), []
        for j, e in enumerate(ids.reshape(-1).tolist()):
            y = gr.unpack(w[e], t) @ q[j].flatten()
            out.append(y + self.steps(w[e], rows) @ plus[j] if t == 19 else y)
        return torch.stack(out)

    @staticmethod
    def steps(b, rows):
        """What an IQ1_S row takes the sum of each of its runs of 32 values times: scale x (delta - 1) [rows, runs], for its grid is kept as 0, 1, 2 and stands for -1, 0, 1."""
        n = b.view(rows, -1, 50)
        qh = n[..., 34:50].contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
        return (n[..., :2].contiguous().view(torch.float16).float() * (2 * (qh >> 12 & 7) + 1) * torch.where((qh & 0x8000) > 0, -1.125, -0.875)).view(rows, -1)


@pytest.mark.parametrize("rows", [40, 9])
@pytest.mark.parametrize("static", [False, True])
def test_a_prompt_takes_the_sums_of_the_others(seat, monkeypatch, rows, static):
    """The library as it computes: with the rows as their codes it comes to what the round's launches come to; as they came it stands some 1e-2 beside them wherever an IQ1_S matrix has a part."""
    v, _made = seat
    v.ops = Ggml()
    g = torch.Generator().manual_seed(3)
    h, w = torch.randn((rows, H), generator=g).to(torch.bfloat16), torch.rand((rows, K), generator=g) + 0.1
    ids = torch.stack([torch.randperm(E, generator=g)[:K] for _ in range(rows)]).to(torch.int32)
    place = torch.full((E,), -1, dtype=torch.int32)
    place[HELD] = torch.arange(len(HELD), dtype=torch.int32)
    before, far = h.clone(), {}
    for on in ("1", "0"):
        monkeypatch.setenv(vg.ENV_CODES, on)
        for layer, (a, b) in enumerate(TYPES):
            want = torch.cat([gr.run(h[i: i + 32], v.f["w13"][layer], v.w2[layer], a, b, place[ids[i: i + 32].long()], w[i: i + 32], v.limit) for i in range(0, rows, 32)])
            got = v.decode_into(v.work_for(rows), layer, h, ids, w) if static else v.partial(layer, h, ids, w)
            far[on, a, b] = float((got - want).norm() / want.norm())
    assert torch.equal(h, before)                                # the caller's rows stay as they are
    assert all(far["1", a, b] < 5e-3 for a, b in TYPES), far
    assert far["0", 19, 19] > 1e-2 and far["0", 19, 16] > 1e-2 and far["0", 16, 16] == far["1", 16, 16], far


def test_the_codes_of_the_codes_are_the_codes():
    g = torch.Generator().manual_seed(5)
    x = (torch.randn((5000, 64), generator=g) * torch.logspace(-3, 3, 5000)[:, None]).half()
    x[7], x[8, :32] = 0.0, 1.0
    raw, y = x.clone(), vg.as_codes_(x.clone(), 19)
    code = lambda v: (v.float().view(-1, 32) / (v.float().view(-1, 32).abs().amax(1, keepdim=True) / 127).clamp_min(1e-30)).round()  # noqa: E731
    assert torch.equal(code(y), code(raw)) and not y[7].any() and torch.equal(y[8, :32], x[8, :32])
    d = raw.float().view(-1, 32).abs().amax(1) / 127
    assert float((y.float().view(-1, 32).sum(1) / d.clamp_min(1e-30) - code(raw).sum(1)).abs().max()) < 0.5
    assert torch.equal(vg.as_codes_(raw.clone(), 19, values=64 * 7), y) and torch.equal(vg.as_codes_(raw.clone(), 19, values=1), y)
    assert vg.as_codes_(x, 16) is x and torch.equal(x, raw)


def test_what_it_takes_beside_the_rows_is_booked(monkeypatch):
    """The largest piece it unpacks to fp32, for the widest slab: within the sums of the same rows, which the slab books and which are not there yet."""
    seen, whole = [], torch.Tensor.float
    monkeypatch.setattr(torch.Tensor, "float", lambda t: seen.append(t.numel()) or whole(t))
    for cols in (5120, 2304):
        vg.as_codes_(torch.zeros((vg.SLAB_TOKENS, cols), dtype=torch.float16), 19)
    assert 4 * max(seen) <= 10 << 20 and sum(seen) == vg.SLAB_TOKENS * (5120 + 2304)
    n = vg.SLAB_TOKENS
    assert vg.slab_bytes(n, 5120, 2304, 6) >= n * 5120 * 2 + n * 5120 * 4 and 11 << 20 < n * 5120 * 4


def test_a_start_asks_a_prompts_call(seat, monkeypatch):
    """8, 40 and 130 rows on made-up experts in this card's own call; one with the other sum is named, one that loses the weights ends the start."""
    v, _made = seat
    v.ops, said = Ggml(), []
    v.log = said.append
    monkeypatch.setattr(gr, "HIDDEN", H), monkeypatch.setattr(gr, "INTER", I)
    monkeypatch.setattr(gr.check_prompt, "__defaults__", (H, I, None))
    monkeypatch.setattr(gr, "_CHECKED", {(0, *t): True for t in TYPES})
    monkeypatch.setattr(gr, "_SAID", set())
    f, asked, whole = v.f, [], vg.V100ExpertsGguf.partial
    monkeypatch.setattr(vg.V100ExpertsGguf, "partial", lambda self, L, x, *a: asked.append(int(x.shape[0])) or whole(self, L, x, *a))
    v._check_prompt(19, 16)
    assert asked == [8, 8, 40, 40, 130, 130] and v.f is f and "the same sums" in said[-1] and "WARNING" not in said[-1]
    monkeypatch.setattr(gr, "_SAID", set())
    monkeypatch.setenv(vg.ENV_CODES, "0")
    v._check_prompt(19, 16)
    assert "WARNING" in said[-1]
    monkeypatch.setattr(gr, "_SAID", set())
    monkeypatch.setattr(vg.V100ExpertsGguf, "partial", lambda self, L, x, ids, w: whole(self, L, x, ids, torch.zeros_like(w)))
    with pytest.raises(RuntimeError, match="are wrong on cpu"):
        v._check_prompt(19, 16)
