# SPDX-License-Identifier: Apache-2.0
"""formhp-exl3-1121 (7): the first Form B boot with the EXL3 checkpoint, closed CPU-side on the REAL checkpoint's headers.

A header-only copy of ``turboderp/Qwen3.8-Flash-Next-exl3`` 4.05 bpw (every shard at its true size, the data a hole; skipped where it
is absent): the Form B model of each role built on the META device with the quant config the server resolves from the checkpoint
(``ModelConfig.from_server_args`` -> ``Exl3Config``), the boot plan solved with EXL3's own slot bytes, the tier modules sized to the
plan, and the expert stream in the checkpoint's own names landing through ``load_weights`` -> ``expert_slot_for_load`` ->
``quantization.exl3.load_expert_tensor``: every expert of the tier once in its slot (gate / up / down x trellis / suh / svh), none
of another tier, and the loader's name filter keeps exactly the tensors that land (no codebook marker, no dense part).
"""

from __future__ import annotations

import collections
import contextlib
import os
import re
import socket

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=180, suite="base-a-test-cpu")

SPARSE = os.environ.get("FLLIPER_EXL3_SPARSE_CKPT", "/models/sparse/Qwen3.8-Flash-Next-exl3-4.05bpw")
FORM_ENV = {
    # the profile nf-exl3-b boots with the mixers in int8 (nf-nvfp4-b's form env) and the dense set as unpacked (bf16)
    "FLLIPER_FORMHP": "1", "FLLIPER_HC_MIXER_INT8": "1", "FLLIPER_FORMHP_DENSE_QUANT": "bf16", "FLLIPER_FORMHP_HEAD_QUANT": "bf16",
    "FLLIPER_FORMHP_SHARED_HC_QUANT": "bf16",
    # carried inert by the profile (Form A words the launcher still hands group D)
    "FLLIPER_UNEVEN_MOE_EXPERT_SHARD": "1", "FLLIPER_MOE_RESIDENT_EXPERT_FRACTION": "0.06,0.462,0.389",
    "FLLIPER_MOE_SCRATCH_SLOTS": "66,48,48",
}
CARD_MIB = (32607, 20480, 20480)
SHARD = {"gate_proj": "w1", "up_proj": "w3", "down_proj": "w2"}
_EXPERT = re.compile(r"^model\.language_model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.(\w+)$")
_DT = {"I16": torch.int16, "F16": torch.float16, "I32": torch.int32}

needs_ckpt = pytest.mark.skipif(not os.path.exists(os.path.join(SPARSE, "config.json")), reason=f"header-only checkpoint {SPARSE} absent")


@pytest.fixture(scope="module")
def rig():
    from flliper.srt import formhp_construct as fc
    from flliper.srt import formhp_expert_format as ef
    from flliper.srt.expfmt.formats import exl3 as fx

    st = contextlib.ExitStack()
    # The embedding table's move to host RAM is a boot feature a META probe cannot take: the plan would book the table off the card,
    # the probe build keeps it, and the mismatch ABORTS and writes a persistent marker for the next boot. This test is about the
    # experts: the switch is off for it, the marker path is its own (never the evidence directory's), the cached decision is reset.
    import tempfile

    from flliper.srt import formhp_embed_host as eh

    env = dict(FORM_ENV)
    env["FLLIPER_FORMHP_EMBED_HOST"] = "0"
    env["FLLIPER_FORMHP_EMBED_HOST_MARKER"] = os.path.join(tempfile.mkdtemp(prefix="exl3boot_"), "embed-host-off.json")
    eh.reset_for_tests()
    st.callback(eh.reset_for_tests)
    for k, v in env.items():
        old = os.environ.get(k)
        os.environ[k] = v
        st.callback(lambda k=k, old=old: os.environ.pop(k, None) if old is None else os.environ.__setitem__(k, old))
    old_f = os.environ.pop("FLLIPER_FORMHP_EXPERT_FORMAT", None)
    st.callback(lambda: old_f is not None and os.environ.__setitem__("FLLIPER_FORMHP_EXPERT_FORMAT", old_f))
    from flliper.srt.runtime_context import get_context

    ov = get_context().override_server_args(
        model_path=SPARSE, tokenizer_path=SPARSE, json_model_override_args='{"language_model_only":true}',
        device="cpu", tp_size=3, rank_role=["host", "worker", "worker"], rank_tp_ratio=[1, 0, 0],
        ple_offload_embedding=True, ple_offload_backend="checkpoint",      # the profile nf-exl3-b: the n-gram table is mapped, never loaded
    )
    sa = ov.install()
    st.callback(ov.restore)
    old_cd = torch.cuda.current_device
    torch.cuda.current_device = lambda: torch.device("meta")
    st.callback(lambda: setattr(torch.cuda, "current_device", old_cd))
    old_dt = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    st.callback(lambda: torch.set_default_dtype(old_dt))
    import torch.distributed as dist

    from flliper.srt.distributed import init_distributed_environment, initialize_model_parallel
    from flliper.srt.distributed import parallel_state as ps

    if not dist.is_initialized():
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        init_distributed_environment(backend="gloo", world_size=1, rank=0, local_rank=0,
                                     distributed_init_method=f"tcp://127.0.0.1:{port}")
        initialize_model_parallel(tensor_model_parallel_size=1)
        st.callback(ps.destroy_distributed_environment)
        st.callback(ps.destroy_model_parallel)
    from flliper.srt.configs.load_config import LoadConfig
    from flliper.srt.configs.model_config import ModelConfig
    from flliper.srt.model_loader.loader import _get_quantization_config

    mc = ModelConfig.from_server_args(sa)
    lc = LoadConfig()
    qc = _get_quantization_config(mc, lc)
    ef.activate_from_checkpoint(SPARSE)
    st.callback(lambda: ef.set_current(None))
    st.callback(lambda: fx.set_boot_checkpoint(None))
    boot = fc.solve_boot_plan(fc.BootInputs(budgets_mib=CARD_MIB, vision_built=False, model_dir=SPARSE))
    st.callback(lambda: fc.set_process_boot(None))
    try:
        yield dict(sa=sa, mc=mc, lc=lc, qc=qc, boot=boot)
    finally:
        st.close()


@contextlib.contextmanager
def _rank(rig, rank):
    from flliper.srt import formhp_construct as fc
    from flliper.srt.distributed.utils import set_tp_partition_ratios
    from flliper.srt.managers.scheduler import uneven_family_plans
    from flliper.srt.rank_role import set_form_a_role_plan
    from flliper.srt.runtime_context import get_parallel

    from test_formhp_load_seams_wp11c_p1025 import _parallel_kwargs

    sa = rig["sa"]
    fc.set_process_boot(rig["boot"], fc.ROLES[rank])
    set_tp_partition_ratios(sa.rank_tp_ratio, families=uneven_family_plans(sa) or None, allow_zero=True)
    set_form_a_role_plan(sa.form_a_role_plan(), rank)
    try:
        with get_parallel().override(**_parallel_kwargs(rank)):
            yield
    finally:
        set_tp_partition_ratios(None)
        set_form_a_role_plan(None)
        fc.set_process_boot(None)


def _expert_names():
    """Every routed-expert tensor of the language model in the checkpoint's own names: (name, layer, expert, proj, part, shape, dtype)."""
    from flliper.srt.model_loader import exl3_dense as xd

    out = []
    for fn in sorted(f for f in os.listdir(SPARSE) if f.startswith("model-") and f.endswith(".safetensors")):
        head, _base = xd._read_header(os.path.join(SPARSE, fn))
        for name, ent in head.items():
            m = _EXPERT.match(name)
            if m is not None:
                out.append((name, int(m.group(1)), int(m.group(2)), m.group(3), m.group(4), tuple(ent["shape"]), _DT[ent["dtype"]]))
    return out


@needs_ckpt
def test_the_server_resolves_the_exl3_config_and_the_expert_format(rig):
    from flliper.srt import formhp_expert_format as ef
    from flliper.srt.expfmt.formats import exl3 as fx
    from flliper.srt.layers.quantization.exl3 import Exl3Config

    assert rig["mc"].quantization == "exl3" and isinstance(rig["qc"], Exl3Config) and rig["qc"].codebook == "mul1"
    assert ef.current().name == "exl3" and len(fx.boot_bits()) == 48 and fx.boot_codebook() == "mul1"
    assert rig["qc"].checkpoint_dir() == SPARSE


@needs_ckpt
def test_the_plan_books_every_expert_at_exl3s_own_slot_bytes(rig):
    from flliper.srt import formhp_construct as fc

    boot = rig["boot"]
    t = boot.tables
    placed = collections.Counter(int(x) for row in t.tier_of for x in row)
    assert sum(placed.values()) == 48 * 512
    per_role = {role: sum(int(boot.slots_of(role, i)) for i in range(48)) for role in fc.ROLES}
    assert all(v > 0 for v in per_role.values()), per_role
    print(f"EXL3-BOOT plan: experts per tier {dict(placed)}, slots per role {per_role}")


@needs_ckpt
def test_each_role_builds_exl3_tier_modules_sized_to_the_plan_and_loads_only_its_experts(rig, monkeypatch):
    from flliper.srt import formhp_construct as fc
    from flliper.srt.layers.quantization import exl3 as Q
    from flliper.srt.model_loader import exl3_dense as xd
    from flliper.srt.model_loader.loader import _initialize_model

    boot = rig["boot"]
    t = boot.tables
    names = _expert_names()
    assert len(names) == 48 * 512 * 3 * 4                                           # trellis, suh, svh and the mul1 marker
    land = []
    real = Q.load_expert_tensor

    def spy(param, w, weight_name, shard_id, expert_id):
        if getattr(w, "_fh", None) is not None:
            land.append((w._fh, shard_id, int(expert_id), weight_name))
        return real(param, w, weight_name, shard_id, expert_id)

    monkeypatch.setattr(Q, "load_expert_tensor", spy)
    for rank, role in enumerate(fc.ROLES):
        land.clear()
        with _rank(rig, rank):
            with torch.device("meta"):
                model = _initialize_model(rig["mc"], rig["lc"], rig["qc"])
            for i, layer in enumerate(model.model.layers):
                ex = layer.mlp.experts
                want = int(boot.slots_of(role, i))
                assert isinstance(ex.quant_method, Q.Exl3MoEMethod), (role, i, type(ex.quant_method).__name__)
                assert ex._formhp_tier_module and ex.num_local_experts == want
                assert tuple(ex.w13_trellis.shape) == (want, 2, 160, 40, 64) and ex.w13_trellis.dtype == torch.int16
                assert tuple(ex.w2_trellis.shape) == (want, 40, 160, 64) and tuple(ex.w13_suh.shape) == (want, 2, 2560)
                assert tuple(ex.w13_svh.shape) == (want, 2, 640) and tuple(ex.w2_suh.shape) == (want, 640) and tuple(ex.w2_svh.shape) == (want, 2560)
            flt = xd.compose_filter(getattr(model, "weight_name_needed", None))
            kept = [n for n in names if flt(n[0]) is not False]

            def stream():
                for name, layer, expert, proj, part, shape, dtype in kept:
                    w = torch.empty(shape, dtype=dtype, device="meta")
                    w._fh = (layer, expert, proj, part)
                    yield name, w

            model.load_weights(stream())
        tier = fc.TIER_OF_ROLE[role]
        assert kept and all(part in ("trellis", "suh", "svh") for *_x, part, _s, _d in kept)              # no codebook marker is read
        assert all(int(t.tier_of[ly][e]) == tier for (ly, e, _p, _part), _s, _slot, _n in land), role
        assert all(int(t.slot_of[ly][e]) == slot and SHARD[p] == s for (ly, e, p, _part), s, slot, _n in land), role
        assert {fh for fh, *_x in land} == {(ly, e, p, part) for _n, ly, e, p, part, _s, _d in kept}, role  # what is kept lands, nothing else
        per_slot = collections.Counter((ly, slot) for (ly, _e, _p, _part), _s, slot, _n in land)
        assert set(per_slot.values()) == {9} and len(per_slot) == sum(int(boot.slots_of(role, i)) for i in range(48)), role
        assert len(kept) < len(names) * 3 // 4
        print(f"EXL3-BOOT role {role}: {len(per_slot)} experts in their slots, {len(kept)} of {len(names)} expert tensors read")


@needs_ckpt
def test_the_host_attaches_the_real_ngram_table_on_the_caches_marker(rig, monkeypatch):
    """The dense cache yields a 4-word marker under the table's name and the table's side tensors under the model's buffer names; the
    host's ``load_weights`` maps ``ngram_embedding.safetensors`` (36.4 GiB, here its header-only copy) as the PLE table."""
    from flliper.srt.model_loader import exl3_dense as xd
    from flliper.srt.model_loader.loader import _initialize_model
    from flliper.srt.models.qwen4_exp_ple_exl3 import Exl3MappedPleTable

    pl = xd.plan(SPARSE)
    marker = {n: (dt, shape, raw) for n, dt, shape, raw in pl["literals"]}
    name = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.exl3_table"
    assert list(marker) == [name] and marker[name][1] == [4]
    side = {n for n, *_r in pl["plain"] if ".ple.ple_embedding." in n}
    own = "model.language_model.layers.1.ple.ple_embedding"
    assert side == {own + ".ngram_heads_offsets", own + ".ngram_heads_vocab_sizes", own + ".layer_multipliers"}
    monkeypatch.setattr(torch.cuda, "Stream", lambda device=None: object())    # the PLE module's prefetch stream (no card on this host)
    tc = rig["mc"].hf_text_config
    old = (getattr(tc, "ple_offload_embedding", None), getattr(tc, "ple_offload_backend", None))
    tc.ple_offload_embedding, tc.ple_offload_backend = True, "checkpoint"       # what the model runner copies from the server args
    try:
        _attach_and_check(rig, xd, marker, name)
    finally:
        tc.ple_offload_embedding, tc.ple_offload_backend = old


def _attach_and_check(rig, xd, marker, name):
    from flliper.srt.model_loader.loader import _initialize_model
    from flliper.srt.models.qwen4_exp_ple_exl3 import Exl3MappedPleTable

    with _rank(rig, 0):
        with torch.device("meta"):
            model = _initialize_model(rig["mc"], rig["lc"], rig["qc"])
        embs = [m.ngram_embedding for m in model.modules() if type(m).__name__ == "Qwen4ExpNGramEmbedding"]
        assert len(embs) == 1 and getattr(embs[0], "_ckpt_backend", False), "the PLE table is not on the checkpoint backend"
        flt = xd.compose_filter(getattr(model, "weight_name_needed", None))
        assert flt(name) is not False
        model.load_weights(iter([(name, torch.frombuffer(bytearray(marker[name][2]), dtype=torch.int64))]))
        table = embs[0]._gguf_table
        try:
            assert isinstance(table, Exl3MappedPleTable) and table.total_rows == 320001536 == embs[0].org_vocab_size
            assert embs[0]._ckpt_table.row_bytes == 122 and embs[0]._ckpt_table.shard_files == (os.path.join(SPARSE, "ngram_embedding.safetensors"),)
            print(f"EXL3-BOOT PLE: {table.total_rows} rows x {table.row_bytes} B mapped from {os.path.basename(table.path)}; "
                  f"movers pread={'on' if embs[0]._ckpt_pread is not None else 'off'} stage={'on' if embs[0]._decode_stager is not None else 'off'}")
        finally:
            st = getattr(embs[0], "_decode_stager", None)
            if st is not None:
                st.close()
            table.close()


@needs_ckpt
def test_the_plan_books_the_dense_set_and_the_head_at_the_bytes_the_host_card_holds(rig, monkeypatch):
    """FINDING 21.11. (before the first boot): the plan read the posts off the checkpoint's packed parts while the host card loaded them
    unpacked -- the 5090 was booked 4.2 GiB too small. The posts are read from the loader's table: what the card HOLDS. Since the decision
     of 21.11. the language model's linears and its head stay packed on the card (dense set 3.44 GiB: 2.05 packed + 1.39
    plain; head 0.44 GiB). The cache arm (FLLIPER_EXL3_DENSE_PACKED=0) holds everything unpacked: 6.85 GiB + 1.18 GiB."""
    from flliper.srt import formhp_construct as fc
    from flliper.srt import formhp_plan as fp
    from flliper.srt.model_loader import exl3_dense as xd

    monkeypatch.delenv(xd.ENV_PACKED, raising=False)
    posts, why = fc._measure_posts(fp.FormHPPosts.measured_formb(mtp_gib=2.51), SPARSE)
    assert 3.40 < posts.dense_gib < 3.48, (posts.dense_gib, why)                           # packed linears + plain tensors
    assert 1.62 < posts.embed_head_gib < 1.64, (posts.embed_head_gib, why)                 # embedding 1.184 (the rig keeps it on the card) + packed head 0.444
    assert 0.83 < posts.vision_gib < 0.85, (posts.vision_gib, why)                         # the tower of vision_k6.safetensors, unpacked
    print(f"EXL3-BOOT posts (packed): dense {posts.dense_gib:.3f} GiB, embed+head {posts.embed_head_gib:.3f} GiB, vision {posts.vision_gib:.3f} GiB")
    monkeypatch.setenv(xd.ENV_PACKED, "0")
    arm, why0 = fc._measure_posts(fp.FormHPPosts.measured_formb(mtp_gib=2.51), SPARSE)
    assert 6.80 < arm.dense_gib < 6.90 and 2.36 < arm.embed_head_gib < 2.38, (arm.dense_gib, why0)
    freed = (arm.dense_gib + arm.embed_head_gib) - (posts.dense_gib + posts.embed_head_gib)
    assert 4.1 < freed < 4.2, freed
    print(f"EXL3-BOOT posts (cache arm): dense {arm.dense_gib:.3f} GiB, embed+head {arm.embed_head_gib:.3f} GiB -- the packed default frees "
          f"{freed:.3f} GiB on the host card")


# ---------------------------------------------------------------------------------------------------------------------------------
# the profile nf-exl3-b (tools/profiles/profconv): what the entrypoint sources for an EXL3 boot

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
_PROF = os.path.join(_REPO, "tools", "profiles", "profconv", "nf-exl3-b.env")
_ENTRY = "/srv/flliper/gpu-arb/docker/entrypoint.sh"


def _profile(extra=""):
    import subprocess
    script = ('_form() { echo "FORM $1=$2"; }; say() { :; }; HTSGLANG_TAG=t; ' + extra + ' source "$1" || exit 7; '
              'echo "NAME=$PROFILE_NAME"; echo "FORMAT=$PROFILE_FORMAT"; echo "MODEL=$PROFILE_MODEL"; echo "DRAFT=$PROFILE_DRAFT"; '
              'for r in "${PROFILE_REQUIRED_PATHS[@]}"; do echo "REQ $r"; done; for a in "${PROFILE_ARGS[@]}"; do echo "ARG $a"; done; '
              'profile_form_env')
    return subprocess.run(["bash", "-c", script, "x", _PROF], capture_output=True, text=True, timeout=120,
                          env={**os.environ, "FLLIPER_TREE": _REPO})


def test_the_profile_names_the_exl3_checkpoint_dflash2_and_the_mapped_table():
    p = _profile()
    assert p.returncode == 0, p.stderr[-800:]
    out = p.stdout.splitlines()
    model = "/models/Qwen3.8-Flash-Next-exl3-4.05bpw-turboderp"
    assert "NAME=nf-exl3-b" in out and "FORMAT=exl3" in out and f"MODEL={model}" in out
    assert [l for l in out if l.startswith("DRAFT=")] == ["DRAFT=/models/Qwen3.8-Flash-Next-DFlash2-incoai"]
    req = [l[4:] for l in out if l.startswith("REQ ")]
    assert req[:3] == [model + "/config.json", model + "/ngram_embedding.safetensors",
                       model + "/.formcache/" + os.path.basename(__import__("flliper.srt.model_loader.exl3_dense", fromlist=["x"]).cache_path(model))]
    args = "\n".join(l[4:] for l in out if l.startswith("ARG "))
    assert model in args and "NVFP4-dealignai" not in args and "NVFP4-nvidia" not in args
    assert "--ple-offload-backend checkpoint" in args and "--ple-offload-backend pinned" not in args
    assert "--speculative-algorithm DFLASH" in args and "NEXTN" not in args
    assert "FORM FLLIPER_FORMHP_EXPERT_FORMAT=auto" in out


def test_the_profile_refuses_the_checkpoints_own_mtp_head_by_name():
    p = _profile("NF_FORMB_DRAFTER=mtp;")
    assert p.returncode != 0 and "MTP head is not wired" in p.stderr


@pytest.mark.skipif(not os.path.exists(_ENTRY), reason="the rig's entrypoint is not on this host")
@needs_ckpt
def test_the_entrypoint_reads_exl3_from_the_checkpoint_as_the_profile_expects():
    import subprocess
    p = subprocess.run(["bash", "-c", 'PY=python3; source <(sed -n "/^detect_format() {/,/^}/p" "$1"); detect_format "$2"', "x", _ENTRY, SPARSE],
                       capture_output=True, text=True, timeout=60)
    assert p.returncode == 0 and p.stdout.strip() == "exl3", (p.stdout, p.stderr[-300:])
