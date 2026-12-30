"""The expert buffer stands in the inventory -- that is, in the manifest and in the plan.

THE FINDING, measured against fnFL2w67 (9a50ccbb34):

    MANIFEST-WRITE group=P rank=0 pieces=1103 bytes=3005657056   (3,0 GB)
    PDFLIP-XCHG-COVER  18 chunk tags, together 3,59 GiB

against 13/20/13 GB card occupancy. The presplit replaces the expert
parameter with a 0-row placeholder and holds the bytes in the
slot buffer; `card_inventory` only ever ran over `named_parameters()` and saw
NOTHING of it. Manifest, cross-group join and plan inherited the gap.

WHY A BUFFER AND NOT PER BAND (w67 disproved that): `_nbytes` measures
the STORAGE, because `covered_storage` covers per storage key -- a view thereby
reports the whole buffer (mib=800.000 for 25 MiB) and the coverage refuses
(W84). A band also cannot be its own tensor, the MoE kernel requires
the stack to be contiguous. The cut across the experts therefore belongs
in the SHARD-ACHSE, which the join reads off from the manifests.
"""
import torch

import pytest

from flliper.srt.managers import pdflip_memory_saver as ms
from flliper.srt.pdflip import weight_exchange_shadow as sh


@pytest.fixture
def chunks(monkeypatch):
    monkeypatch.setenv(ms.WEIGHT_CHUNK_ENV_LAYERS, "3")
    monkeypatch.setenv(ms.WEIGHT_CHUNK_ENV_COUNT, "16")
    monkeypatch.delenv(ms.EXPERT_BAND_ENV_SIZE, raising=False)
    monkeypatch.delenv(ms.EXPERT_BAND_ENV_COUNT, raising=False)


def _model(buffer=None, layer_id=7):
    experts = torch.nn.Module()
    experts.w13_weight_packed = torch.nn.Parameter(
        torch.zeros(0, 4), requires_grad=False)     # the 0-rows placeholder
    if buffer is not None:
        setattr(experts, ms.expert_buffer_attr_name("w13_weight_packed"), buffer)
    mlp = torch.nn.Module(); mlp.experts = experts
    lay = torch.nn.Module(); lay.mlp = mlp
    layers = torch.nn.ModuleList(
        [torch.nn.Module() for _ in range(layer_id)] + [lay])
    model = torch.nn.Module(); model.layers = layers
    root = torch.nn.Module(); root.model = model
    return root


# --- the name seam: one place writes, one reads --------------------

def test_name_and_detection_belong_together():
    n = ms.expert_buffer_attr_name("w13_weight_packed")
    assert n == "pdflip_experts_w13_weight_packed"
    assert ms.is_expert_buffer_attr(n)
    assert ms.is_expert_buffer_attr("model.layers.7.mlp.experts." + n)
    assert not ms.is_expert_buffer_attr("w13_weight_packed")
    assert not ms.is_expert_buffer_attr("model.layers.7.self_attn.qkv_proj.weight")


# --- without buffer: unchanged -------------------------------------------

def test_without_buffer_nothing_changes(chunks):
    inv, skipped, walked, reason = sh.card_inventory(rank=0, model=_model())
    names = [g.name for g, _t in (inv or [])]
    assert not [n for n in names if "pdflip_experts" in n]


# --- with buffer: it is inside, with the RIGHT bytes --------------------

def test_buffer_is_in_inventory_with_real_bytes(chunks):
    # [220 Slots, 160, 2560] int32 -- die Form, die w67 am Metall hatte
    buf = torch.zeros(220, 16, 64, dtype=torch.int32)
    inv, skipped, walked, reason = sh.card_inventory(rank=0, model=_model(buf))
    assert inv, reason
    hits = [g for g, _t in inv if "pdflip_experts" in g.name]
    assert len(hits) == 1, [g.name for g, _t in inv]
    g = hits[0]
    assert g.name == ("model.layers.7.mlp.experts."
                      "pdflip_experts_w13_weight_packed")
    # Layer 7 -> chunk 7//3 = 2. The CHUNK tag, not a band tag: the
    # Granularity comes from the shard axis, not from the name.
    assert g.tag == "weights_2"
    # The bytes are those of the tensor, not those of a storage beside it:
    # StorageGeom flattens [220,16,64] to rows=220*16, cols=64.
    assert g.rows_full * g.cols_full * g.itemsize == buf.numel() * buf.element_size()
    assert g.rows_full == 220 * 16 and g.cols_full == 64


def test_buffer_travels_with_its_tensor(chunks):
    buf = torch.zeros(8, 4, 16, dtype=torch.int32)
    inv, _s, _w, _r = sh.card_inventory(rank=0, model=_model(buf))
    paar = [(g, t) for g, t in inv if "pdflip_experts" in g.name]
    assert len(paar) == 1
    _g, t = paar[0]
    assert t.data_ptr() == buf.data_ptr(), (
        "geometry and tensor must come from the SAME walk step -- "
        "pairing them up afterwards by name would be the second accounting"
    )


def test_empty_buffer_is_not_inventoried(chunks):
    """0 rows = no byte to move; in the inventory it would be a parameter
    without descriptor -> W74 PdFlipXchgSourceMissing.

    TWO SAFEGUARDS, and the mutant run showed this instead of just
    claiming it: the `numel() == 0` check in the loop survives its
    removal, because `ParamGeom.of` refuses the same shape anyway
    ("W68 ... extents (0, 16) itemsize 4 do not describe a tensor") and the
    skip path catches it as `undescribable-W68`. The early check
    stays anyway: it holds an expected shape out of the skip LIST, in
    which otherwise 48 layers x 4 attributes per boot would be counted as a defect.
    This test binds the RESULT, and the next one binds the origin.
    """
    buf = torch.zeros(0, 4, 16, dtype=torch.int32)
    inv, skipped, _w, _r = sh.card_inventory(rank=0, model=_model(buf))
    assert not [g for g, _t in (inv or []) if "pdflip_experts" in g.name]
    assert not [n for n, _why in skipped if "pdflip_experts" in n], (
        "the empty buffer landed in the skip list instead of bailing out early "
        "-- then every boot counts 48x4 expected shapes as defective"
    )


def test_manifest_bytes_match_the_tensor(chunks):
    """Calculated through to the manifest: pieces_from_inventory takes
    rows*cols*itemsize FROM THE GEOMETRY -- exactly the spot where the
    view path (storage) would have computed wrong."""
    from flliper.srt.pdflip import xchg_manifest as xm

    buf = torch.zeros(220, 16, 64, dtype=torch.int32)
    inv, _s, _w, _r = sh.card_inventory(rank=0, model=_model(buf))
    pieces = xm.pieces_from_inventory([g for g, _t in inv])
    mine = [p for p in pieces if "pdflip_experts" in p.param_name]
    assert len(mine) == 1
    assert mine[0].nbytes == buf.numel() * buf.element_size() == 220 * 16 * 64 * 4
    assert mine[0].tag == "weights_2"


# --- BOTH inventories read the same source ---------------------------

def test_plan_and_manifest_see_same_buffer(chunks):
    """fnFL2w68: the manifest carried the experts (43,34 GB instead of 5,19 GB),
    the PLAN did not -- `derive_leg_plan` had its OWN
    `named_parameters()` loop. Coverage holds the plan against the
    alive tensors and reported them as UNCOVERED (W84: 116/32/44
    findings). Two sets of books that diverge at the most expensive
    point -- exactly the class that `card_inventory`'s docstring warns
    about.
    """
    buf = torch.zeros(220, 16, 64, dtype=torch.int32)
    model = _model(buf)
    # The ONE source that both read:
    from_source = dict(sh.expert_buffer_tensors(model))
    assert len(from_source) == 1
    name = next(iter(from_source))
    assert name.endswith("pdflip_experts_w13_weight_packed")
    assert from_source[name].data_ptr() == buf.data_ptr()

    inv, _s, _w, _r = sh.card_inventory(rank=0, model=model)
    in_inventory = {g.name for g, _t in inv}
    assert name in in_inventory, (
        "the manifest inventory does not see the buffer"
    )


def test_helper_is_the_only_site(chunks):
    """Crosscheck against the return of the second accounting: both
    inventories must CALL `expert_buffer_tensors`, not run their own
    loop over `vars(module)`."""
    import inspect

    for fn in (sh.card_inventory, sh.derive_leg_plan):
        # CODE ONLY, no comments: the comments NAME `vars(module)`
        # exactly where they explain why the helper is needed -- a
        # A test that hits the explanatory text measures the prose instead of the seam.
        src = "\n".join(z.split("#")[0] for z in inspect.getsource(fn).split("\n"))
        assert "expert_buffer_tensors(model)" in src, fn.__name__
        # The actual statement: NO own walk over the module dicts.
        # (`is_expert_buffer_attr` may otherwise occur -- this asks
        # in the pair narrowing, whether an entry IS an expert buffer, and
        # this is not a second inventory, but a property question to
        # an entry that the helper provided.)
        assert "vars(module)" not in src, (
            f"{fn.__name__} walks the module dicts itself instead of calling the helper "
            f"calling -- this is the second bookkeeping that w68 has cost"
        )


# --- the narrowing down to the co-located pair -------------------------

def test_expert_buffers_survive_pair_narrowing():
    """fnFL2w69: `reconcile_card_manifest` narrows the plan to the
    intersection of the manifest IDENTITIES of the co-located pair, and an
    identity contains `rows_full`. An expert buffer has a different one per group
    (P stage 0: 188+32 slots, D rank 0: 134+scratch), so the
    identities never meet and the intersection throws it out -- every
    rank reported uncovered=12 AND missing=12 at the same time.

    That they are unequal is the REASON why the flip moves them. This
    test binds the exception to the name, not to an intent: a
    normal tensor MUST keep failing on the geometry.
    """
    import inspect

    src = inspect.getsource(sh.derive_leg_plan)
    i = src.index("kept = [g for g in inventory")
    block = src[i:i + 320]
    assert "is_expert_buffer_attr(g.name)" in block, (
        "the narrowing does not exclude the expert buffers -- they fall "
        "back out again, and the flip once again transports zero experts"
    )
    assert "manifest_entry(" in block, (
        "the geometry check is gone entirely -- it MUST be for every "
        "anderen Tensor stehen bleiben, sonst faengt nichts mehr echte "
        "Divergenz (W80)"
    )


# --- The PLAN-PARAM row sees the buffer ---------------------------

def test_plan_param_line_finds_expert_buffer(chunks):
    """fnFL2w70: THE SAME rank reported the same name as UNCOVERED in THE SAME
    round (same timestamp) -- the walk sees it -- and
    as `verdict=absent live_tag=- shape=[]`. The cause was the filter
    `kind == PARAMETER`: the presplit replaces the expert parameter with
    a 0-row placeholder, the buffer has since been an ATTRIBUTE.
    """
    from flliper.srt.pdflip.weight_exchange import plan_param_lines

    buf = torch.zeros(8, 4, 16, dtype=torch.int32)
    model = _model(buf)
    name = "model.layers.7.mlp.experts.pdflip_experts_w13_weight_packed"
    row_list = plan_param_lines(
        model, rank=0, tag="weights_2",
        planned_bytes_by_tag={"weights_2": {name: buf.numel() * 4}},
    )
    assert row_list, "no line printed"
    z = row_list[0]
    assert "verdict=absent" not in z, (
        f"the buffer is treated as absent, even though the walk delivers it: {z}"
    )
    assert "verdict=here" in z and "live_tag=weights_2" in z, z


def test_ordinary_attribute_stays_out(chunks):
    """The restriction to parameters stays otherwise: a PLAN row prints
    per planned PARAMETER, not per tensor on the module."""
    from flliper.srt.pdflip.weight_exchange import plan_param_lines

    model = _model()
    experts = model.model.layers[7].mlp.experts
    experts.some_buffer = torch.zeros(4, 4)
    name = "model.layers.7.mlp.experts.irgendein_puffer"
    z = plan_param_lines(model, rank=0, tag="weights_2",
                         planned_bytes_by_tag={"weights_2": {name: 64}})[0]
    assert "verdict=absent" in z, (
        f"a plain attribute now counts as a parameter: {z}"
    )


# --- the place that controls the REFUSAL ----------------------------

def test_buffer_counts_as_seen_plan_parameter(chunks):
    """w69/w70/w71 reported unchanged uncovered=12 AND missing=12 -- and
    did not help, because it fixed the PRINT LINE. `seen_names` is only filled
    in the PARAMETER branch, and `missing = planned - seen_names`; a
    planned tensor that lives as an ATTRIBUTE can never arrive there.
    """
    from flliper.srt.pdflip.weight_exchange import arm_coverage

    buf = torch.zeros(8, 4, 16, dtype=torch.int32)
    model = _model(buf)
    name = "model.layers.7.mlp.experts.pdflip_experts_w13_weight_packed"
    vote = arm_coverage(
        model, rank=0,
        planned_bytes_by_tag={"weights_2": {name: buf.numel() * 4}},
        tag_bytes=lambda _t: None, log=lambda _l: None,
    )
    row = vote.rows.get("weights_2")
    assert row is not None, sorted(vote.rows)
    assert not row.missing, f"missing={row.missing}"
    assert not [t for t in row.uncovered if "pdflip_experts" in t.name], (
        f"uncovered={[t.name for t in row.uncovered]}"
    )
    assert row.ok, row
