# SPDX-License-Identifier: Apache-2.0
"""FORMHP-LIVE-AUDIT over MXFP4 experts (Mistral Large 5): the loading brings the checkpoint's bytes into the cards' order and rounds none, so a slot is held against the file itself, brought into that order on the processor.
Nobody looked at them: no storage is opened for this form, and the audit said that it is off. The checkpoint, its reader, the loading's own repack and the audit are real; the cards are the processor."""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

np = pytest.importorskip("numpy")
import torch  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flliper.srt import formhp_kv_elastic as KE  # noqa: E402
from flliper.srt import formhp_model_geometry as GEO  # noqa: E402
from flliper.srt import formhp_plan as fp  # noqa: E402
from flliper.srt import runtime_context as RC  # noqa: E402
from flliper.srt.expfmt.descriptor import FormatDescriptor  # noqa: E402
from flliper.srt.expfmt.kernel_impl import grouped_cpu as gc  # noqa: E402
from flliper.srt.expfmt.kernel_impl import marlin_grouped as mg  # noqa: E402
from flliper.srt.expfmt.kernel_impl import marlin_grouped_batch as mgb  # noqa: E402
from flliper.srt.expfmt.loaders import mxfp4  # noqa: E402
from flliper.srt.layers.moe import formhp_live_audit as LA  # noqa: E402
from flliper.srt.layers.moe import formhp_nan_response as NR  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as SC  # noqa: E402
from flliper.srt.layers.quantization import marlin_utils_fp4 as mf  # noqa: E402
from flliper.srt.layers.quantization.nvfp4_expert_layouts import MarlinExpertBlock  # noqa: E402

import test_formhp_expert_kind_1219 as K  # noqa: E402
from test_formhp_expert_kind_1219 import ml5_boot  # noqa: E402, F401  (this form as the boot's)

D, H, I, E = K.D, K.H, K.I, 4
FIELDS = {"w13": "w13_weight", "w2": "w2_weight", "s13": "w13_weight_scale", "s2": "w2_weight_scale"}
#: where they live: the host's card 0, the 3080s 1 and 2, the RAM 3, a V100 4; the row has the expert's number
TIERS = [[0, 1, 2, 3], [3, 0, 4, 1]]


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for n in ("", "_S", "_N", "_SWEEP_MIN", "_SLICE"):
        monkeypatch.delenv("FLLIPER_FORMHP_LIVE_AUDIT" + n, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_LIVE_AUDIT_BOOT_N", "9")
    monkeypatch.setattr(SC, "_AUDIT", {"source": None, "why": ""})
    monkeypatch.setattr(LA, "_SAID", {"line": None, "first": None})
    monkeypatch.setattr(NR, "_CONFIRMED", type(NR._CONFIRMED)(maxlen=256))
    monkeypatch.setattr(mf, "gptq_marlin_repack", lambda b_q_weight, perm, size_k, size_n, num_bits: mgb._ref_repack(b_q_weight, perm, size_k, size_n, num_bits), raising=False)
    monkeypatch.setattr(mf, "marlin_make_workspace", lambda dev, n: torch.zeros(4, dtype=torch.int32))


@pytest.fixture
def ckpt(tmp_path, ml5_boot, monkeypatch):  # noqa: F811
    """A made-up checkpoint in this family's names: two layers of four experts, a shard each. -> (its directory, its records)"""
    g, subs, recs, where = torch.Generator().manual_seed(5), (3, 7), {}, {}
    for l, sub in enumerate(subs):
        ts = {}
        for e in range(E):
            recs[l, e] = (None, gc.synthetic_record(D, I, H, g), gc.synthetic_record(D, H, I, g))
            for m, r in (("w1", recs[l, e][1]), ("w2", recs[l, e][2])):
                ts[f"layers.{sub}.experts.{e}.{m}.weight"] = r.codes.clone()
                ts[f"layers.{sub}.experts.{e}.{m}.weight_scale"] = r.scales.view(torch.uint8).clone()
        save_file(ts, str(tmp_path / f"consolidated-{l}.safetensors"))
        where.update({k: f"consolidated-{l}.safetensors" for k in ts})
    (tmp_path / "consolidated.safetensors.index.json").write_text(json.dumps({"weight_map": where}))
    (tmp_path / "params.json").write_text("{}")
    monkeypatch.setattr(mxfp4, "ml5_moe_sublayers", lambda model_dir: subs)
    return str(tmp_path), recs


def loaded(experts, harm=lambda layer: None):
    """One layer's slots as the loading leaves them on a card. ``harm`` = what happens to the tensors on the way there."""
    layer = K._Layer(experts, 1)
    harm(layer)
    mf.prepare_moe_mxfp4_layer_for_marlin_inplace(layer, num_w13_shards=1, reuse_storage=True)
    return MarlinExpertBlock(**{f: getattr(layer, n).data for f, n in FIELDS.items()}, fmt="grouped")


def driver(recs, wrong=(), seats=(0, 1), **harm):
    """``wrong``: {(layer, expert): whose bytes stand in his home instead}; ``seats``: the partner cards the host's reads."""
    wrong = dict(wrong)
    of = lambda l: [recs[l, wrong.get((l, e), e)] for e in range(E)]          # noqa: E731
    cards, tier_of, home = {s: [loaded(of(l), **harm) for l in (0, 1)] for s in (0, 1)}, np.array(TIERS), np.tile(np.arange(E), (2, 1))

    def pull(seat, l, row, rows):
        for f, x in rows.items():
            there = getattr(cards[seat][l], f)[row]
            assert x.is_contiguous() and x.numel() * x.element_size() == there.numel() * there.element_size()
            x.reshape(-1).view(torch.uint8).copy_(there.contiguous().reshape(-1).view(torch.uint8))

    drv = NS(executor=NS(tables=NS(tier_of=tier_of, slot_of=np.where(tier_of == 3, -1, home), cpu_row=np.where(tier_of == 3, home, -1))), mover=NS(device=None), live_map=NS(version=0), cards=cards,
             store=NS(cpu=[[gc.cpu_rows(D, *x) for x in of(l)] for l in (0, 1)], host=NS(blocks=[loaded(of(l), **harm) for l in (0, 1)])),
             mailbox=NS(bar=NS(paths=NS(ok=lambda reader, seat: reader == -1 and seat in seats, pull=pull))), state="idle", IDLE="idle", disabled=None, _done=threading.Event())
    drv._done.set()
    return drv


def audited(drv, d):
    aud = LA.LiveAudit(drv, LA.CardRows(d))
    assert aud.maybe_start(now=100.0, background=False)
    return aud.last


def who(got):
    return sorted(f.split(" home=")[0] for f in got["findings"])


def test_every_home_is_the_files_expert_and_a_wrong_one_is_found(ckpt):
    """The bytes of ANOTHER expert: nothing in the slot says whose they are, no scale is odd, every sum is a number."""
    d, recs = ckpt
    got = audited(driver(recs), d)
    assert got["findings"] == [] and {n: r["checked"] for n, r in got["res"].items()} == {"host": 2, "peer1": 2, "peer2": 1, "cpu": 2}, got
    assert not sum(r["skipped"] for r in got["res"].values())
    assert who(audited(driver(recs, {(0, 0): 1, (1, 3): 2, (0, 2): 0, (1, 0): 3}), d)) == ["cpu layer=1 expert=0", "host layer=0 expert=0", "peer1 layer=1 expert=3", "peer2 layer=0 expert=2"]


@pytest.mark.parametrize("field", FIELDS)
def test_one_bit_of_any_field_is_named_with_its_layer_expert_and_card(ckpt, field):
    d, recs = ckpt
    drv = driver(recs)
    for blk, row in ((drv.store.host.blocks[1], 1), (drv.cards[0][1], 3), (drv.cards[1][0], 2)):
        getattr(blk, field)[row].reshape(-1).view(torch.uint8)[7] ^= 1
    got = audited(drv, d)
    assert who(got) == ["host layer=1 expert=1", "peer1 layer=1 expert=3", "peer2 layer=0 expert=2"] and all(f"{field}: 1 bytes from byte 7 on" in f for f in got["findings"])


@pytest.mark.parametrize("field", FIELDS.values())
def test_what_went_wrong_at_the_loading_is_found(ckpt, field):
    """The home holds what the loading wrote. MUTANT: a sum over the bytes as they were loaded agrees with them for ever."""
    d, recs = ckpt

    def harm(layer):
        getattr(layer, field).data[2, 5, 3] ^= 1

    assert who(audited(driver(recs, harm=harm), d)) == ["peer2 layer=0 expert=2"]


def rounds(drv, until, seconds=20.0):
    """The scheduler's boundaries until the audit's thread has said what it found."""
    end = time.monotonic() + seconds
    while not until() and time.monotonic() < end:
        LA.tick(drv)
        time.sleep(0.002)
    assert until()


def test_the_server_starts_it_by_itself_and_says_how_long_a_round_takes(ckpt, monkeypatch, caplog):
    """One home at a time beside the rounds, though nobody opened a storage. A wrong one is looked at twice before it counts, and nothing is replaced on its word."""
    d, recs = ckpt
    monkeypatch.setattr(RC, "get_server_args", lambda: NS(model_path=d))
    drv = driver(recs, {(1, 3): 0})
    with caplog.at_level("INFO"):
        rounds(drv, lambda: getattr(drv, "_live_audit", None) is not None and drv._live_audit.audits >= 1)
        drv._live_audit.t_last = None                                           # the next one is due: its homes begin a new round
        rounds(drv, lambda: drv._live_audit.audits >= 2)
    drv._live_audit._work.put("end")
    said = [r.getMessage() for r in caplog.records]
    (line,) = [m for m in said if m.startswith(LA.MARK + " O")]
    assert " ON: the live experts of host, peer1, peer2, cpu are held against the checkpoint's file, its bytes brought into the cards' order on the processor; those of 1 static partner card(s) are not looked at (a format of their own)" in line
    assert line.endswith("; a round, in which each has its turn once, takes host 0.5 min, peer1 0.5 min, peer2 0.5 min, cpu 0.5 min")      # (two homes a tier, and an audit of two each half minute)
    assert [m for m in said if "CONFIRMED tier=1 layer=1 expert=3" in m and "named only" in m] and not NR._CONFIRMED
    assert [m for m in said if m.startswith(LA.MARK + " ROUND host: each of the 2 live experts ")]


def test_how_long_a_round_takes_at_the_size_of_this_model():
    """28 layers of 512: seldom enough that nobody notices, 20 ms of a processor each."""
    tier_of = np.repeat([0] * 162 + [1] * 175 + [2] * 175, 28).reshape(512, 28).T
    aud = LA.LiveAudit(NS(executor=NS(tables=NS(tier_of=tier_of)), mailbox=None), LA.CardRows("."))
    assert 110 <= aud.round_min(0) <= 120 and 400 <= aud.round_min(1) == aud.round_min(2) <= 480 and aud.round_min(3) == 0.0
    looks = sum(LA.homes_an_audit(t, int((tier_of == t).sum()), False, aud.slower()) for t in (0, 1, 2)) / LA.period_s()
    assert looks * 0.02 < 0.03                                                   # (of one core)


@pytest.mark.parametrize("form", [D, FormatDescriptor("int-sym", 4, 32, "bfloat16", "ct-pack-quantized")], ids=["mxfp4", "int4"])
@pytest.mark.parametrize("sizes", [(512, 256), (768, 4096), (2560, 640)])
@pytest.mark.parametrize("gated", [False, True])
def test_the_processors_way_gives_the_cards_bytes(form, sizes, gated):
    """.. from any address: a tensor of a file may begin at an odd one."""
    h, i = sizes
    g = torch.Generator().manual_seed(h + gated)
    x = (gc.synthetic_record(form, i, h, g) if gated else None, gc.synthetic_record(form, i, h, g), gc.synthetic_record(form, h, i, g))
    want = mg.native_to_marlin(form, [x])
    raw = torch.empty(x[2].codes.numel() + 3, dtype=torch.uint8)
    raw[3:] = x[2].codes.reshape(-1)
    got = mg.card_bytes(form, x[0], x[1], x[2]._replace(codes=raw[3:].view(x[2].codes.shape)))
    assert mg.card_order(form) and set(got) == set(FIELDS)
    for f, b in got.items():
        assert torch.equal(b.reshape(-1), getattr(want, f)[0].contiguous().reshape(-1).view(torch.uint8)), f


def test_a_form_whose_scales_the_loading_rounds_is_not_held_against_the_file(ml5_boot, monkeypatch):  # noqa: F811
    """Its slots differ from the file for a good reason: they need the packed store."""
    from flliper.srt import formhp_expert_format as ef

    assert LA._file_kind() is LA.CardRows
    form = dict(number="int-sym", bits=4, group_size=128, scale_dtype="bfloat16", act_order=False, second_scale="none")
    for change, held in (({}, True), (dict(scale_dtype="float32"), False), (dict(number="int-zp"), False), (dict(act_order=True), False), (dict(number="fp8-e4m3", bits=8, group_size=-1), False)):
        monkeypatch.setattr(ef, "current", lambda change=change: NS(name="grouped", descriptor=NS(**{**form, **change})))
        assert (LA._file_kind() is LA.CardRows) == held
    assert LA._file_kind() is None and LA.file_rows() == (None, "") and LA.booked_mib() == 0


def test_its_bytes_are_booked(ml5_boot, monkeypatch):  # noqa: F811
    monkeypatch.setattr(GEO, "boot_geometry", lambda: NS(hidden=768, moe_intermediate=4096))
    assert LA.look_mib() == LA.look_segments(fp.expert_layer_bytes(), 1) == (20, 2)
    assert fp.live_audit_mib() == 24 and fp.host_post_pool_items_mib()[fp.LIVE_AUDIT_ITEM] == 24
    monkeypatch.setattr(KE, "armed", lambda env=None: True)                       # a storage will be opened: an expert is three times there in a look
    assert LA.look_mib() == LA.look_segments(fp.expert_layer_bytes(), 3)
    monkeypatch.setenv("FLLIPER_FORMHP_LIVE_AUDIT", "0")
    assert fp.live_audit_mib() == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
