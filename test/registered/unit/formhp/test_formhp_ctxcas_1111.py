# SPDX-License-Identifier: Apache-2.0
"""formhp-ctxcas-1111: the peers' CAS release runs on an OWN CUDA CONTEXT (ctx 2), not on a primary-context stream.

The G0 finding (3080 + V100): a CAS launched on a stream of the PRIMARY context shares its hardware queue (CUDA_DEVICE_MAX_CONNECTIONS = 8) with parked
cuStreamWaitValue32 nodes and then never answers inside its deadline. Guaranteed free only with a context of its own: cuCtxCreate on the same device, the flag
window re-mapped into it through the VMM calls (cuMemRetainAllocationHandle + cuMemAddressReserve / cuMemMap / cuMemSetAccess, templates: vmm_utils.py +
ctxcost_g0_1111.py) or, on the plain cuMemAlloc window of the V100, kept as the SAME UVA pointer (the decided alloc way). The CALLER declares which way
(B1: formhp_xchg_peerwait_ctx_path; unset is a refusal, never a guess). Pinned here on the CPU (the driver calls themselves run only on a card): the reason codes
9, 10-14, 16, 17 with their named texts, the source shape of setup + CAS call + map + the CAS code table (N4: -3/-4/2/1000+rc), the named V100 gate, the python
twins -- plus MUTANTS, each a deliberately broken variant the checks must catch.

Runs CPU-only through bash /srv/flliper/gpu-arb/devtools/box_pytest.sh, serial, never -n."""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import py_compile
import subprocess
import types

import pytest

from flliper.srt import formhp_peer_graph as pg
from flliper.srt.layers.moe import formhp_graph_ops as ops
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

CSRC = ops.CSRC_DIR
XCHG_SRC = os.path.join(CSRC, "formhp_xchg_kernels.cu")
MOE = os.path.dirname(CSRC)
PEERMEMOP = os.path.join(MOE, "formhp_peer_memop.py")
DESKQ = "/srv/flliper/work"


def _src(path: str) -> str:
    with open(path) as f:
        return f.read()


def _slice(text: str, start: str, end: str) -> str:
    return text[text.index(start):text.index(end, text.index(start))]


# ------------------------------------------------------------------ U1: ctx 2 in the switch ------------------------------------------------------------------
def test_the_switch_creates_ctx2_with_the_caller_context_restored_in_source():
    src = _src(XCHG_SRC)
    setup = _slice(src, "static int peerwait_ctx_setup(int dev)\n{", "static void peerwait_ctx2_measure(")
    # the pieces of U1/N1, all through dlsym'd DRIVER calls: getCurrent BEFORE create, the create's STACK undone by POP right after it (SetCurrent only as the net), then stream / PORTABLE host slots / PTX module
    assert _setup_restore_ok(setup), setup[:400]
    assert "peerwait_free_primary(dev, &free0)" in setup and setup.index("peerwait_free_primary(dev, &free0)") < setup.index("cuCtxCreate_v2(")   # B2: BEFORE the create ...
    assert setup.index("cuCtxCreate_v2(") < setup.index("cuCtxPopCurrent_v2(&popped)")                                                            # ... and the stack restored right after it
    assert "now != prev" in setup                                                                                                                # the verification net of N1
    assert enable_ctx2_hook(src)
    note = _slice(src, "static void peerwait_ctx2_note(", "// small formatter")                                                                   # the appended measure of U4/B2/B1
    assert '" ctx2="' in note and '" MiB"' in note and 'read-failed(' in note                                                          # a failing cuMemGetInfo is NAMED, not a silent 0
    assert '" map=vmm"' in note and '" map=direct"' in note                                                                            # the declared way rides on the same line (B1)


def enable_ctx2_hook(src: str) -> bool:
    enable = _slice(src, "int formhp_xchg_peerwait_memop_enable(", "int formhp_xchg_peerwait_memop_scope(")
    try:   # B2: AFTER-half measured once the warm-up answered; the SUCCESS line then carries ctx2= and the map way, appended after the fixed text
        return (enable.index("warmed up in ctx 2") < enable.index("peerwait_ctx2_measure(cuda_device)") and
                enable.index("peerwait_ctx2_measure(cuda_device)") < enable.index("peerwait_ctx2_note(why, why_n, cuda_device)") and
                enable.index("peerwait_ctx2_note(why, why_n, cuda_device)") > enable.index("loc=vram CAN_USE_STREAM_WAIT_VALUE_NOR"))
    except ValueError:
        return False


def _setup_restore_ok(setup: str) -> bool:
    """The thread's previous context (torch's) is fetched BEFORE cuCtxCreate and put back RIGHT after it -- by POPPING what cuCtxCreate stacked (N1); SetCurrent is only the net."""
    try:
        i_get = setup.index("cuCtxGetCurrent(&prev)")
        i_create = setup.index("cuCtxCreate_v2(")
        i_pop = setup.index("cuCtxPopCurrent_v2(&popped)")
        i_host = setup.index("cuMemHostAlloc")
    except ValueError:
        return False
    return i_get < i_create < i_pop < i_host


def test_mutant_ctx2_without_restoring_the_previous_context_is_red():
    """MUTANT "ohne Zuruecksetzen": the setup keeps ctx 2 current after cuCtxCreate -- the POP of the create's stack vanishes from between create and the host slots."""
    setup = _slice(_src(XCHG_SRC), "static int peerwait_ctx_setup(int dev)\n{", "static void peerwait_ctx2_measure(")
    assert _setup_restore_ok(setup)
    assert not _setup_restore_ok(setup.replace("if (dr.cuCtxPopCurrent_v2(&popped) != 0 && prev != nullptr) (void) dr.cuCtxSetCurrent(prev);",
                                               "(void) dr.cuCtxSetCurrent(prev);", 1))


# ------------------------------------------------------------------ U2: mapping the flag window ------------------------------------------------------------------
def test_the_window_map_goes_through_the_vmm_calls_in_source():
    src = _src(XCHG_SRC)
    body = _slice(src, "static int peerwait_win_map(", "// The exported twin")
    assert "cuMemGetAddressRange_v2(&base, &size, const_cast<void*>(own_win))" in body     # base+size even when own_win sits INSIDE the allocation
    assert "cuMemRetainAllocationHandle(&hh, base)" in body and "return 10;" in body       # only cuMemCreate memory can be retained -> named code 10
    assert body.index("cuMemAddressReserve") < body.index("cuMemMap") < body.index("cuMemSetAccess")
    assert "cuMemRelease(hh)" in body                                                      # the MAP keeps the memory; the handle drops after it
    exported = _slice(src, "extern \"C\" int formhp_xchg_peerwait_ctx_map(", "\nint formhp_xchg_peerwait_cas(")
    assert "peerwait_win_map(cuda_device, own_win, detail)" in exported                     # the exported twin G0 calls, detail and all


# ------------------------------------------------------------------ U3: CAS over ctx 2 ------------------------------------------------------------------
def _cas_body(src: str) -> str:
    body = src[src.index("int formhp_xchg_peerwait_cas(int cuda_device, void* addr, uint32_t expect, uint32_t desired, uint32_t* old_out, int timeout_ms)\n{"):]
    return body[:body.index("\n}\n")]


def _cas_ok(body: str) -> bool:
    """Launch bracketed by push/pop of ctx 2, the table translation WITH the offset, the unknown address answers 1 BEFORE anything launches -- and no runtime-stream twin."""
    try:
        i_guard = body.index("outside the map")
        i_push = body.index("dr.cuCtxPushCurrent_v2(")
        i_launch = body.index("dr.cuLaunchKernel(")
        i_host = body.index("dr.cuLaunchHostFunc(")
        i_pop = body.index("dr.cuCtxPopCurrent_v2(")
    except ValueError:
        return False
    return (body.count("dr.cuLaunchKernel(") == 1 and i_guard < i_push < i_launch < i_host < i_pop and
            "w->va2 + ((uintptr_t) addr - w->primary_base)" in body and "cudaStreamSynchronize" not in body and "cudaSetDevice" not in body)


def test_the_cas_launch_is_bracketed_by_the_context_and_maps_with_offset_in_source():
    body = _cas_body(_src(XCHG_SRC))
    assert _cas_ok(body)


def test_mutant_cas_falls_back_to_the_old_primary_stream_is_red():
    """MUTANT "Rueckfall auf den Primaerstream": a launch before the push/pop bracket. The bracket + guard-order check must catch it."""
    body = _cas_body(_src(XCHG_SRC))
    mut = body.replace("auto wait = std::make_shared<CasWait>();",
                       "dr.cuLaunchKernel(d.fn, 1, 1, 1, 1, 1, 1, 0u, d.old_stream, params, nullptr); auto wait = std::make_shared<CasWait>();")
    assert _cas_ok(body) and not _cas_ok(mut)


def test_mutant_table_translation_without_offset_is_red():
    """MUTANT "Uebersetzung ohne Offset": every address in a window lands on the first word of the mapping."""
    body = _cas_body(_src(XCHG_SRC))
    mut = body.replace("w->va2 + ((uintptr_t) addr - w->primary_base)", "w->va2")
    assert "w->va2 + ((uintptr_t) addr - w->primary_base)" in body and "w->va2 + ((uintptr_t) addr - w->primary_base)" not in mut


def test_no_runtime_stream_calls_are_left_in_the_cas_way_in_source():
    src = _src(XCHG_SRC)
    assert "cudaStreamCreateWithPriority" not in src and "cudaMallocHost(" not in src       # the old path is REMOVED, not kept as a second choice


# ------------------------------------------------------------------ U4/B1: reason codes with named texts ------------------------------------------------------------------
def test_the_reason_codes_are_named_in_the_switch_in_source():
    enable = _slice(_src(XCHG_SRC), "int formhp_xchg_peerwait_memop_enable(", "int formhp_xchg_peerwait_memop_scope(")
    assert 'if (cr == 9) { say("host slot / stream of the CAS context could not be created"); return cr; }' in enable
    assert 'if (cr == 11) { say("ctx-create failed for the CAS context"); return cr; }' in enable
    assert 'if (cr == 12) { say("module load failed for the CAS PTX"); return cr; }' in enable
    # B1: code 10 distinguishes "nobody declared a way" from "the vmm retain failed", and the RETAIN refusal carries the driver rc in the text
    assert 'if (mr == 10) { peerwait_ctx_down(cuda_device); if (detail == 0) say("ctx path not set"); else peerwait_say_rc(why, why_n, "window is not VMM-backed: memop-ctx needs cuMemCreate memory", detail); return mr; }' in enable
    assert 'if (mr == 13) { peerwait_ctx_down(cuda_device); say("map/access of the window in ctx 2 failed"); return mr; }' in enable
    assert 'if (mr == 16) { peerwait_ctx_down(cuda_device); say("window is VMM-backed but path alloc was requested"); return mr; }' in enable
    assert "peerwait_say_rc(why, why_n," in enable                                               # the rc rides in the why text (formatter, not a silent number)
    assert 'say("ctx-2 view of the window differs from the primary-context read"); return 17;' in enable       # N5
    assert enable.index("peerwait_ctx_setup(cuda_device)") < enable.index("peerwait_win_map(cuda_device, own_win, &detail)")                      # ctx first, then the declared way
    assert enable.index("peerwait_win_map(cuda_device, own_win, &detail)") < enable.index("warmed up in ctx 2")                                     # window mapped before the module-loading warm-up
    assert enable.index("warmed up in ctx 2") < enable.index("the device-side drain switch could not be set")                                       # B3: warm-up BEFORE the drain is armed


def test_the_map_refusals_never_fold_in_source():
    """B1/N3: unset refuses, a mismatch refuses BY NAME, a full table refuses -- no silent fourth-way, no overwrite."""
    body = _slice(_src(XCHG_SRC), "static int peerwait_win_map(int dev, const void* own_win, int* detail)", "// The exported twin")
    assert "if (path == 0) return 10;" in body                                   # unset = refusal with the named "ctx path not set"
    assert "si >= kCasWins) return 13" in body                                   # N3: the DIRECT way refuses a full table too, it does not overwrite
    assert body.count("return 13;") >= 2 and body.count("return 16;") >= 1       # full table on both ways; the alloc-vs-VMM mismatch is its own code
    assert 'g_peerwait_ctx2_map[dev] = 1;' in body and 'g_peerwait_ctx2_map[dev] = 2;' in body   # the way lands in the number, the line names map=vmm / map=direct


def test_ctx_down_resets_the_booked_numbers_in_source():
    body = _slice(_src(XCHG_SRC), "static void peerwait_ctx_down(int dev)", "// Maps the peer's flag window")
    assert "g_peerwait_ctx2_mib[dev] = 0;" in body and "g_peerwait_ctx2_map[dev] = 0;" in body   # ctx_down puts the card's booked numbers back to 0


def _refusal_closes_ctx2(src: str) -> bool:
    """Every refusal AFTER ctx 2 exists (window refused, drain switch, warm-up CAS) closes it: a refused switch must not keep 220-310 MiB of a context nobody uses."""
    enable = _slice(src, "int formhp_xchg_peerwait_memop_enable(", "int formhp_xchg_peerwait_memop_scope(")
    for tail in ('window is not VMM-backed', 'say("map/access of the window in ctx 2 failed"', 'say("window mapping refused"', 'say("ctx path not set")',
                 'say("ctx-2 view of the window differs from the primary-context read")',
                 'say("the device-side drain switch could not be set"', 'say("the compare-and-swap kernel could not be warmed up in ctx 2"'):
        i = enable.find(tail)
        if i < 0 or "peerwait_ctx_down(cuda_device);" not in enable[max(0, i - 120):i]:   # the refusal right in front of the text closes ctx 2 again
            return False
    return "static void peerwait_ctx_down(int dev)" in src and "cas_dev_down(g_cas[dev]);" in src


def test_a_refused_switch_closes_the_second_context_in_source():
    src = _src(XCHG_SRC)
    assert _refusal_closes_ctx2(src)


def test_mutant_refusal_keeps_the_second_context_is_red():
    src = _src(XCHG_SRC)
    mut = src.replace('{ peerwait_ctx_down(cuda_device); say("the compare-and-swap kernel could not be warmed up in ctx 2");', '{ say("the compare-and-swap kernel could not be warmed up in ctx 2");', 1)
    assert mut != src
    assert not _refusal_closes_ctx2(mut)


def test_the_error_paths_keep_the_switch_off_by_name_in_source():
    """Mutant 5 target: the half-built ctx 2 is torn down and g_peerwait_memop_on stays 0 through EVERY refusal."""
    src = _src(XCHG_SRC)
    assert _switch_off_first_ok(src)
    mut = src.replace("    g_peerwait_memop_on = 0;     // host-side flag first", "    g_peerwait_memop_on = 1;     // MUTANT", 1)
    assert mut != src
    assert not _switch_off_first_ok(mut)


def _switch_off_first_ok(src: str) -> bool:
    enable = _slice(src, "int formhp_xchg_peerwait_memop_enable(", "int formhp_xchg_peerwait_memop_scope(")
    try:
        return enable.index("g_peerwait_memop_on = 0;") < enable.index("peerwait_ctx_setup(cuda_device)")
    except ValueError:
        return False


def test_the_module_loads_through_the_warmup_cas_in_source():
    src = _src(XCHG_SRC)
    enable = _slice(src, "int formhp_xchg_peerwait_memop_enable(", "int formhp_xchg_peerwait_memop_scope(")
    assert "CUDA_MODULE_LOADING=LAZY loads the PTX with this first launch" in enable        # lazy load: the warm-up CAS pulls the module code
    assert ".target sm_70" in src and "atom.global.sys.cas.b32" in src and "cuModuleLoadData(&d.mod, kCasPtx)" in src    # the PTX twin of the old __global__ kernel


# ------------------------------------------------------------------ U5/U6: python side ------------------------------------------------------------------
def _lib_stub(rc: int, why: bytes):
    calls = []

    def ctx_path(v):
        calls.append(("path", int(v)))
        return 0

    def enable(dev, win, base, L, M, on, buf, n):
        calls.append((dev, base, L, M, on))
        buf.value = why
        return rc

    def scope(v):
        return 0

    return types.SimpleNamespace(lib=types.SimpleNamespace(formhp_xchg_peerwait_ctx_path=ctx_path, formhp_xchg_peerwait_memop_enable=enable,
                                                           formhp_xchg_peerwait_memop_scope=scope)), calls


def _ep_stub():
    return types.SimpleNamespace(own_win=0x1000, counter_base=5, layers_per_round=48, max_uses_per_window=64)


DEV = types.SimpleNamespace(type="cuda", index=0)


def test_setup_declares_the_path_before_enable_and_names_every_code():
    """B1: the CALLER declares the way (3080: vmm=1; V100: its env value) BEFORE the switch runs -- and an EMPTY why still names the code."""
    from flliper.srt.layers.moe import formhp_peer_memop as mm

    assert mm.CTX_PATH_CODES == {"vmm": 1, "alloc": 2}
    kernels, calls = _lib_stub(0, b"loc=vram ok")
    on, why = pg.peerwait_memop_setup(kernels, _ep_stub(), DEV)                    # default of the shared module: vmm
    assert on and calls[0] == ("path", 1) and calls[1] == (0, 5, 48, 64, 1) and why == "loc=vram ok scope=all"
    kernels, calls = _lib_stub(0, b"loc=vram ok")
    pg.peerwait_memop_setup(kernels, _ep_stub(), DEV, ctx_path="alloc")            # the V100's way
    assert calls[0] == ("path", 2)
    k_bad, _c_bad = _lib_stub(0, b"x")
    with pytest.raises(ValueError, match="ctx_path"):                              # a bad name refuses by name, no silent default
        pg.peerwait_memop_setup(k_bad, _ep_stub(), DEV, ctx_path="hybrid")
    for rc, name in ((9, "host-slot/stream"), (10, "ctx-path/window"), (11, "ctx-create"), (12, "module-ptx"), (13, "map-access/table-full"),
                     (14, "warm-up-cas"), (16, "window-vmm-path-alloc"), (17, "ctx2-view-mismatch")):
        assert mm.CTX_REASON_NAMES[rc] == name
        kernels, calls = _lib_stub(rc, b"")           # a stand-in library that leaves `why` EMPTY: the code still comes named
        on, why = pg.peerwait_memop_setup(kernels, _ep_stub(), DEV)
        assert on is False and why == f"code {rc} ({name})" and calls[-1] == (0, 5, 48, 64, 1)


def test_cas_io_names_every_code_of_the_new_table():
    """N4: each code gets its OWN named text; driver refusals come back offset by 1000 and the text names the real rc."""
    from flliper.srt.layers.moe import formhp_peer_memop as mm

    cases = ((-1, TimeoutError, "no answer within"), (-2, RuntimeError, "dead after"), (-3, RuntimeError, "address not in the memop-ctx map"),
             (-4, RuntimeError, "ctx 2 is not ready"), (2, RuntimeError, "invalid argument"), (1007, RuntimeError, "driver error 7"))
    for rc, exc, text in cases:
        cas = mm.cas_io(types.SimpleNamespace(formhp_xchg_peerwait_cas=lambda *a, rc=rc: rc), 0, 0x1000)
        with pytest.raises(exc, match=text):
            cas(1, 2)


def test_ctx2_mib_reader_reads_the_fourth_slot():
    from flliper.srt.layers.moe import formhp_peer_memop as mm

    def state(out, n):
        out[0], out[1], out[2], out[3] = 1, 2, 0, 221
        return n

    assert mm.peerwait_ctx2_mib(types.SimpleNamespace(lib=types.SimpleNamespace(formhp_xchg_peerwait_memop_state=state))) == 221
    assert mm.peerwait_ctx2_mib(types.SimpleNamespace()) is None


def test_v100_ctx_map_path_validates_by_name():
    from flliper.srt.layers.moe import formhp_peer_memop as mm

    assert mm.v100_ctx_map_path({}) == "alloc"                                   # the DECIDED default (probe ctxcost_g0_1111 on r3 + r4)
    assert mm.v100_ctx_map_path({"FLLIPER_FORMHP_MEMOP_CTX_V100_PATH": ""}) == "alloc"
    assert mm.v100_ctx_map_path({"FLLIPER_FORMHP_MEMOP_CTX_V100_PATH": " UNDECIDED "}) == "undecided"    # explicit bisect value still honors the loop
    assert mm.v100_ctx_map_path({"FLLIPER_FORMHP_MEMOP_CTX_V100_PATH": " VMM "}) == "vmm"
    assert mm.v100_ctx_map_path({"FLLIPER_FORMHP_MEMOP_CTX_V100_PATH": "alloc"}) == "alloc"
    for bad in ("hybrid", "UNDECIDED2"):
        with pytest.raises(ValueError, match="FLLIPER_FORMHP_MEMOP_CTX_V100_PATH"):
            mm.v100_ctx_map_path({"FLLIPER_FORMHP_MEMOP_CTX_V100_PATH": bad})


def _v100_gate_ok(body: str) -> bool:
    """The undecided branch is NAMED and STAYS OFF (False, not True), it runs BEFORE the shared switch; alloc (the decided default) reaches the switch WITH its way declared;
    the vmm placeholder answers by name."""
    try:
        return ('False, "memop-ctx path undecided"' in body and "mm.v100_ctx_map_path()" in body and
                body.index('path == "undecided"') < body.index('mm.peerwait_memop_setup(self.K, self.ep, self.dev, ctx_path="alloc")') and
                "not implemented (code 15)" in body)
    except ValueError:
        return False


def test_the_v100_gate_names_every_path_in_source():
    body = _slice(_src(os.path.join(MOE, "formhp_v100_peer.py")), "    def _memop_setup(self)", "    def _memop_poisoned(")
    assert _v100_gate_ok(body)


def test_mutant_v100_switches_on_at_undecided_is_red():
    """MUTANT "bei undecided einschalten": the undecided branch flips its OFF to ON -> the checker must go red."""
    body = _slice(_src(os.path.join(MOE, "formhp_v100_peer.py")), "    def _memop_setup(self)", "    def _memop_poisoned(")
    mut = body.replace('False, "memop-ctx path undecided"', 'True, "memop-ctx path undecided"', 1)
    assert mut != body and _v100_gate_ok(body) and not _v100_gate_ok(mut)


# ------------------------------------------------------------------ U7: the G0 probe ------------------------------------------------------------------
def test_the_g0_probe_compiles_and_names_the_ctx_steps():
    path = os.path.join(DESKQ, "peerwait_cas_g0_1110.py")
    if not os.path.isfile(path):
        pytest.skip("desk script not in this reach (desk file)")                     # same pattern as test_formhp_bs32_1110's A6 check
    py_compile.compile(path, doraise=True)
    src = _src(path)
    assert '"parked_streams_ctx"' in src and '"parked_streams"' not in src               # the STEP_S entry follows the step's new name
    assert "def alloc_vmm(" in src and '"ctx2=" in why' in src                           # VMM window + the measured context size on the setup line
    assert '--window' in src                                                             # the alloc-diagnosis twin stays
    assert "old == 100" in src and "own context" in src.lower()                          # the CAS must answer over ctx 2 WITH its expectation met
    run = _slice(src, "def run_step(name: str, fn):", "def main()")
    assert "release_parked()" in run                                                     # the release-after-FAIL logic stays


def test_the_g0_wrapper_dry_run_passes():
    sh = os.path.join(DESKQ, "peerwait_cas_g0_1110.sh")
    if not os.path.isfile(sh):
        pytest.skip("desk wrapper not in this reach (desk file)")
    tree = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(pg.__file__))))    # .../<tree>/python/flliper/srt/__init__.py
    r = subprocess.run(["bash", sh, tree, "--dry-run"], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "PEERWAIT-G0 RESULT PASS" in r.stdout and "PEERWAIT-G0 EXIT 0" in r.stdout
