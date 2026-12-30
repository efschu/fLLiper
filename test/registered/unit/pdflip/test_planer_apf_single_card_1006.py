"""AP-F SingleCard (Planner Workflow 06.10.2026, Plan §3 AP-F, R5b): ``pdflip/propose_single.py``.

Acceptance (Plan):
* Laptop profile SYNTHETIC (APU, 25600 MiB addressable, MoE hybrid 35B-A3B; all values "unverified on rig")
  -> the proposal fits;
* Rig SingleCard RTX 5090 (NVML 32607 MiB) + Qwen3.8-27B -> FIT verdict with numbers: NVFP4 fits, INT8 does not fit.

The computation rules are checked against an INDEPENDENT hand computation from the raw profile numbers (not against its own output), and the
ServerArgs parse check runs in the real child process against ``ServerArgs.add_cli_args`` (no GPU access).
"""

import copy
import json
import math
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt.pdflip import model_profile as MP  # noqa: E402
from flliper.srt.pdflip import propose_single as PS  # noqa: E402
from test_planer_apb_model_1006 import dflash2_dir  # noqa: E402

FX = os.path.join(HERE, "fixtures", "planer_apf_1006")
MC = "/models/"
MIB = float(1 << 20)

#: Rig single card: RTX 5090, NVML total memory 32607 MiB.
CARD_5090 = {"name": "NVIDIA GeForce RTX 5090", "total_mib": 32607, "total_src": "Card profile (NVML 32607 MiB per rig rules)"}
#: Laptop example-laptop as example (APU, addressable ceiling 25600 MiB) -- UNOCCUPIED on the rig.
CARD_LAPTOP = {"name": "AMD Radeon 780M (APU, example example-laptop)", "total_mib": 25600, "usable_mib": 25600, "unified": True, "platform": "rocm",
               "total_src": "unverified (addressable ceiling 25600 MiB; torch total memory of the APU not measured)"}


def n(v, src="Index", **kw):
    d = {"v": v, "src": src}
    d.update(kw)
    return d


def synthetic_laptop_profile():
    """flliper.model/1-excerpt for a 35B-A3B hybrid model (10 attention + 30 GDN layers, 2 KV heads x 256).  ALL numbers are assumptions from the
    memory file laptop-example-laptop (75 MB/slot measured on the laptop; weights ~17 GB 'service') or geometry example -> source ``unverified``."""
    U = "unverified"
    return {
        "schema": "flliper.model/1", "path": "/models/synthetic-35b-a3b", "id": "synthetic-laptop",
        "format": n("gguf-q3", U),
        "arch": {"family": n("moe", U), "hybrid": n(True, U), "n_layers": n(40, U), "layer_counts": n({"attn": 10, "gdn": 30, "mamba": 0}, U), "vision": n(False, U)},
        "weights": {"total_bytes": n(17000 * 1 << 20, U), "visual_bytes": n(0, U), "mtp_bytes": n(0, U)},
        "kv": {"attn_layers": n(10, U),
               "variants": {"auto": {"cell_bytes_per_attn_layer_token": n(2048.0, U)}, "fp8_e4m3": {"cell_bytes_per_attn_layer_token": n(1088.0, U)}}},
        "state": {"linear_layers": n(30, U), "per_request_bytes": n(75_000_000, "measured on the laptop (memory), unverified on the rig")},
        "context": {"max_position_embeddings": n(262144, U)},
        "draft": {"mtp_layers": n(0, U)},
    }


def q27(name):
    """Qwen3.8-27B from the real config.json (copy as fixture); weights = geometry formula (deviates from the index by < 0,03 %, checked below)."""
    return MP.estimate(os.path.join(FX, name))


def hand_line_items_nvfp4_fp8(mp, kv_tokens, slots, seats=1, draft=True):
    """INDEPENDENT hand computation (MiB) from the raw profile numbers: weights, draft, KV fp8, Mamba, speculation."""
    w = mp["weights"]
    main = (w["total_bytes"]["v"] - w["mtp_bytes"]["v"] - w["visual_bytes"]["v"]) / MIB
    drf = w["mtp_bytes"]["v"] / MIB if draft else 0.0
    cell = mp["kv"]["variants"]["fp8_e4m3"]["cell_bytes_per_attn_layer_token"]["v"]
    n_attn = mp["kv"]["attn_layers"]["v"]
    kv = kv_tokens * cell * n_attn / MIB
    kv_d = kv_tokens * cell * mp["draft"]["mtp_layers"]["v"] / MIB if draft else 0.0
    per_req = mp["state"]["per_request_bytes"]["v"]
    mamba = slots * per_req / MIB
    spec = (min(seats, slots // 3) * 4 * per_req / MIB) if draft else 0.0
    return main, drf, kv, kv_d, mamba, spec


class TestRules(unittest.TestCase):
    """Building blocks according to server_args.py (file:line in the docstrings)."""

    def test_capacity_tier_classes(self):
        self.assertEqual(PS.capacity_tier(16 * 1024), (2048, 8))
        self.assertEqual(PS.capacity_tier(20480), (2048, 24))        # RTX 3080 20 GiB: 20*1024 not < 20*1024 -> second class
        self.assertEqual(PS.capacity_tier(32607), (2048, 24))        # 5090
        self.assertEqual(PS.capacity_tier(32607, tp_size=4), (2048, 80))
        self.assertEqual(PS.capacity_tier(40 * 1024), (4096, 32))
        self.assertEqual(PS.capacity_tier(80 * 1024), (8192, 256))
        self.assertEqual(PS.capacity_tier(180 * 1024), (16384, 512))
        self.assertEqual(PS.capacity_tier(None), (4096, 160))

    def test_prefill_graph_sizes_und_reserve_handrechnung(self):
        sizes = PS.prefill_graph_sizes(2048)
        # 4..32 step 4 = 8, 48..256 step 16 = 14, 288..512 step 32 = 8, 576..1024 step 64 = 8, 1280..2048 step 256 = 4  -> 42
        self.assertEqual(len(sizes), 42)
        self.assertEqual(sizes[0], 4)
        self.assertEqual(sizes[-1], 2048)
        # 5090: 512 + 2048*1.5 + 1/8*1024 + 1*2 + 42*8 = 512 + 3072 + 128 + 2 + 336 = 4050
        self.assertEqual(PS.reserve_mib(32607, 2048, 1, 42), 4050.0)
        # ROCm (APU): no prefill graph items
        self.assertEqual(PS.reserve_mib(25600, 2048, 2, 42, cuda=False), 512 + 3072 + 128 + 4)
        # over 60 GiB: at least 10 GiB
        self.assertEqual(PS.reserve_mib(80 * 1024, 2048, 1, 42), 10240.0)

    def test_reserve_and_tier_against_real_serverargs(self):
        """Crosscheck in the child process: ``_generate_prefill_cuda_graph_batch_sizes`` and ``_apply_gpu_mem_capacity_defaults`` of the real class."""
        import subprocess
        code = r'''
import json, sys, types
sys.path.insert(0, sys.argv[1])
from flliper.srt.server_args import ServerArgs
out = {"sizes": {str(m): ServerArgs._generate_prefill_cuda_graph_batch_sizes(None, m) for m in (512, 2048, 8192)}, "tier": {}}
for g in (16 * 1024, 20480, 32607, 40 * 1024, 80 * 1024, 180 * 1024):
    for tp in (1, 4):
        me = types.SimpleNamespace(chunked_prefill_size=None, tp_size=tp, cuda_graph_config=types.SimpleNamespace(decode=types.SimpleNamespace(max_bs=None)))
        ServerArgs._apply_gpu_mem_capacity_defaults(me, g)
        out["tier"]["%d/%d" % (g, tp)] = [me.chunked_prefill_size, me.cuda_graph_config.decode.max_bs]
sys.stdout.write("\nJSON:" + json.dumps(out) + "\n")
'''
        cp = subprocess.run([sys.executable, "-c", code, PS._tree_python_dir()], capture_output=True, text=True, timeout=180, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
        line = next((x for x in reversed(cp.stdout.splitlines()) if x.startswith("JSON:")), None)
        if line is None:
            self.skipTest("flliper.srt.server_args nicht importierbar: %s" % cp.stderr[-200:])
        real = json.loads(line[5:])
        for m, sizes in real["sizes"].items():
            self.assertEqual(PS.prefill_graph_sizes(int(m)), sizes, m)
        for key, (cps, bs) in real["tier"].items():
            g, tp = (int(x) for x in key.split("/"))
            self.assertEqual(PS.capacity_tier(g, tp), (cps, bs), key)


class TestRig5090Qwen27(unittest.TestCase):
    """Acceptance: Rig-SingleCard 5090 + 27B -> FIT verdict with numbers."""

    def test_config_fixture_matches_the_index(self):
        mp = q27("q27_nvfp4")
        self.assertEqual(mp["weights"]["total_bytes"]["src"], "geschätzt")
        if os.path.isdir(MC + "Qwen3.8-27B-NVFP4"):
            real = MP.estimate(MC + "Qwen3.8-27B-NVFP4")
            self.assertEqual(real["weights"]["total_bytes"]["src"], "Index")
            rel = abs(real["weights"]["total_bytes"]["v"] - mp["weights"]["total_bytes"]["v"]) / real["weights"]["total_bytes"]["v"]
            self.assertLess(rel, 0.001)
        else:
            self.skipTest("Rig-Modellordner nicht gemountet")

    def test_nvfp4_fits_with_numbers(self):
        mp = q27("q27_nvfp4")
        p = PS.propose_single(mp, CARD_5090)
        self.assertEqual(p["schema"], PS.SCHEMA)
        self.assertEqual(p["form"], "single_card")
        self.assertEqual(p["verdict"]["state"], "passt", p["verdict"]["text"])
        self.assertEqual(p["verdict"]["art"], "Planner calculation")
        flags = {e["flag"]: e for e in p["flags"]}
        # Ladder: Model dtype (bf16) does not fit, fp8 fits; Draft stays
        self.assertEqual([r["schritt"] for r in p["relaxations"]], ["KV dtype fp8_e4m3"])
        self.assertEqual(flags["--kv-cache-dtype"]["value"], "fp8_e4m3")
        self.assertEqual(flags["--no-enable-multimodal"]["value"], True)
        self.assertEqual(flags["--speculative-algorithm"]["value"], "NEXTN")
        self.assertEqual(flags["--context-length"]["value"], 131072)
        self.assertEqual(flags["--max-running-requests"]["value"], 1)
        # Reserve (manual calculation 4050); the runtime applies the fraction to the free memory BEFORE loading (card - context/driver 400):
        # Fraction = floor3((32607 - 400 - 4050) / (32607 - 400))
        pre = 32607 - PS.CONTEXT_OVERHEAD_DEFAULT_MIB
        self.assertAlmostEqual(flags["--mem-fraction-static"]["value"], math.floor((pre - 4050) / pre * 1000) / 1000, places=6)
        self.assertEqual(flags["--mem-fraction-static"]["value"], 0.874)
        budget = 0.874 * pre
        # independent manual computation of the items with the FINAL pool sizes
        kv_tokens = flags["--max-total-tokens"]["value"]
        slots = flags["--max-mamba-cache-size"]["value"]
        main, drf, kv, kv_d, mamba, spec = hand_line_items_nvfp4_fp8(mp, kv_tokens, slots)
        total = main + drf + kv + kv_d + mamba + spec
        self.assertAlmostEqual(p["fit"]["statisch_summe_mib"], total, delta=0.6)
        self.assertLessEqual(total, budget)
        self.assertAlmostEqual(p["fit"]["statisch_budget_mib"], budget, delta=0.1)
        self.assertAlmostEqual(p["fit"]["free_mib"], budget - total, delta=0.7)
        self.assertGreaterEqual(kv_tokens, 131072)               # KV required = target context
        self.assertGreaterEqual(slots, 3)                         # mamba lower bound 3 slots per request
        # the same fraction that the ServerArgs heuristic itself would choose (same formula)
        self.assertEqual(p["fit"]["reserve_bedarf_mib"], 4050.0)
        # The rest is used up: one more mamba slot or 64... tokens no longer fit
        self.assertLess(p["fit"]["free_mib"], mp["state"]["per_request_bytes"]["v"] / MIB + 1.0)
        self.assertGreaterEqual(p["fit"]["max_context_tokens_fit"], 131072)
        self.assertTrue(all(c["ok"] for c in p["fit"]["checks"]))
        # the items carry origin and formula
        for post in p["fit"]["line_items"]:
            self.assertTrue(post["source"] and post["formel"], post)

    def test_int8_does_not_fit_with_numbers(self):
        mp = q27("q27_int8")
        p = PS.propose_single(mp, CARD_5090)
        self.assertEqual(p["verdict"]["state"], "passt nicht")
        self.assertIn("are missing", p["verdict"]["text"])
        # Ladder went all the way to the end: fp8 and Draft removed
        self.assertEqual([r["schritt"] for r in p["relaxations"]], ["KV dtype fp8_e4m3", "Draft omitted"])
        w = mp["weights"]
        main = (w["total_bytes"]["v"] - w["mtp_bytes"]["v"] - w["visual_bytes"]["v"]) / MIB
        flags = {e["flag"]: e for e in p["flags"]}
        main2, drf, kv, kv_d, mamba, spec = hand_line_items_nvfp4_fp8(mp, flags["--max-total-tokens"]["value"], flags["--max-mamba-cache-size"]["value"], draft=False)
        self.assertAlmostEqual(main2, main)
        need = main + kv + mamba
        budget = 0.874 * (32607 - PS.CONTEXT_OVERHEAD_DEFAULT_MIB)
        self.assertGreater(need, budget)
        self.assertAlmostEqual(p["fit"]["missing_mib"], need - budget, delta=0.7)
        self.assertNotIn("free_mib", p["fit"])
        self.assertEqual(p["fit"]["max_context_tokens_fit"], 0)   # after the weights not even the Mamba lower bound + 1 token remains
        for f in ("--max-total-tokens", "--mem-fraction-static", "--max-mamba-cache-size"):
            self.assertEqual(flags[f]["verdict"]["state"], "verweigert", f)
            self.assertEqual(flags[f]["verdict"]["code"], "FIT-STATIC", f)
            self.assertIn("missing", flags[f]["verdict"]["reason"])
        # Flags without matching reference stay "goes" (the card is just too small for the pools)
        self.assertEqual(flags["--kv-cache-dtype"]["verdict"]["state"], "geht")
        self.assertEqual(flags["--model-path"]["verdict"]["state"], "geht")

    def test_int8_am_index_wie_in_der_config(self):
        if not os.path.isdir(MC + "Qwen3.8-27B-INT8-gdncov"):
            self.skipTest("Rig-Modellordner nicht gemountet")
        real = MP.estimate(MC + "Qwen3.8-27B-INT8-gdncov")
        p = PS.propose_single(real, CARD_5090)
        self.assertEqual(p["verdict"]["state"], "passt nicht")
        self.assertIn("Index", p["fit"]["line_items"][0]["source"])
        self.assertAlmostEqual(p["fit"]["line_items"][0]["mib"], (real["weights"]["total_bytes"]["v"] - real["weights"]["mtp_bytes"]["v"] - real["weights"]["visual_bytes"]["v"]) / MIB, delta=0.1)

    def test_explicit_kv_dtype_is_never_silently_changed(self):
        mp = q27("q27_nvfp4")
        p = PS.propose_single(mp, CARD_5090, {"kv_dtype": "auto"})
        flags = {e["flag"]: e for e in p["flags"]}
        self.assertEqual(flags["--kv-cache-dtype"]["value"], "auto")
        self.assertEqual(flags["--kv-cache-dtype"]["source"], "Goal")
        # bf16-KV with target context 131072: weights 20644 + KV 8192 + Mamba >= 28531 -> does not fit; the ladder only takes away the draft
        self.assertEqual([r["schritt"] for r in p["relaxations"]], ["Draft omitted"])
        self.assertEqual(p["verdict"]["state"], "passt nicht")
        main, _, _, _, _, _ = hand_line_items_nvfp4_fp8(mp, 0, 0, draft=False)
        kv_auto = 131072 * mp["kv"]["variants"]["auto"]["cell_bytes_per_attn_layer_token"]["v"] * 16 / MIB
        self.assertAlmostEqual(kv_auto, 8192.0)
        self.assertGreater(main + kv_auto + 3 * mp["state"]["per_request_bytes"]["v"] / MIB, 0.874 * (32607 - PS.CONTEXT_OVERHEAD_DEFAULT_MIB))

    def test_smaller_context_with_bf16_kv_fits(self):
        mp = q27("q27_nvfp4")
        p = PS.propose_single(mp, CARD_5090, {"kv_dtype": "auto", "context_tokens": 65536})
        self.assertEqual(p["verdict"]["state"], "passt", p["verdict"]["text"])
        flags = {e["flag"]: e for e in p["flags"]}
        self.assertEqual(flags["--kv-cache-dtype"]["value"], "auto")
        self.assertEqual(p["relaxations"], [])
        self.assertGreaterEqual(flags["--max-total-tokens"]["value"], 65536)

    def test_draft_off_and_seats(self):
        mp = q27("q27_nvfp4")
        p = PS.propose_single(mp, CARD_5090, {"draft": "off", "seats": 2, "context_tokens": 65536})
        flags = {e["flag"]: e for e in p["flags"]}
        self.assertIsNone(flags["--speculative-algorithm"]["value"])
        self.assertNotIn("--speculative-algorithm", p["argv"])
        self.assertNotIn("--speculative-num-steps", flags)
        self.assertEqual(flags["--max-running-requests"]["value"], 2)
        self.assertEqual(flags["--cuda-graph-max-bs-decode"]["value"], 2)
        self.assertGreaterEqual(flags["--max-mamba-cache-size"]["value"], 6)    # 2 Anfragen x 3 Slots
        self.assertEqual(p["verdict"]["state"], "passt")
        names = [x["name"] for x in p["fit"]["line_items"]]
        self.assertFalse(any("Draft" in x or "Spekulation" in x for x in names))

    def test_hicache_nur_mit_host_budget(self):
        mp = q27("q27_nvfp4")
        none = PS.propose_single(mp, CARD_5090, {"draft": "off", "context_tokens": 65536})
        f0 = {e["flag"]: e for e in none["flags"]}
        self.assertIsNone(f0["--enable-hierarchical-cache"]["value"])
        self.assertEqual(f0["--enable-hierarchical-cache"]["state"], "unverified")
        self.assertNotIn("--hicache-ratio", f0)
        self.assertNotIn("--page-size", f0)
        p = PS.propose_single(mp, CARD_5090, {"draft": "off", "context_tokens": 65536, "host_ram_mib": 32768})
        f = {e["flag"]: e for e in p["flags"]}
        self.assertTrue(f["--enable-hierarchical-cache"]["value"])
        self.assertEqual(f["--page-size"]["value"], 64)
        self.assertEqual(f["--max-total-tokens"]["value"] % 64, 0)
        key = "fp8_e4m3" if f["--kv-cache-dtype"]["value"].startswith("fp8") else "auto"      # without draft and with 65536 context, the model dtype may be enough
        kv_main_mib = f["--max-total-tokens"]["value"] * mp["kv"]["variants"][key]["cell_bytes_per_attn_layer_token"]["v"] * 16 / MIB
        ratio = f["--hicache-ratio"]["value"]
        self.assertLessEqual(ratio * kv_main_mib, 32768 + 1e-6)            # never more host than the budget
        self.assertGreater((ratio + 0.01) * kv_main_mib, 32768 - 1e-6)    # and exhausted to within 0,01
        # discrete card: the hostpool does not count against the card
        self.assertFalse(any("HiCache" in x["name"] for x in p["fit"]["line_items"]))

    def test_override_recomputes_the_fit(self):
        mp = q27("q27_nvfp4")
        base = PS.propose_single(mp, CARD_5090)
        over = PS.propose_single(mp, CARD_5090, overrides={"--max-total-tokens": 400000})
        fo = {e["flag"]: e for e in over["flags"]}
        self.assertEqual(fo["--max-total-tokens"]["value"], 400000)
        self.assertEqual(fo["--max-total-tokens"]["state"], "übersteuert")
        self.assertEqual(fo["--max-total-tokens"]["source"], "overridden")
        self.assertIn("proposed was", fo["--max-total-tokens"]["rationale"])
        self.assertEqual(over["verdict"]["state"], "passt nicht")
        self.assertEqual(fo["--max-total-tokens"]["verdict"]["state"], "verweigert")
        self.assertEqual(fo["--max-total-tokens"]["verdict"]["code"], "FIT-STATIC")
        self.assertEqual(base["verdict"]["state"], "passt")
        # KV-Posten = 400000 Token x 16 Layer x 2176 B (Handrechnung)
        kv = next(x for x in over["fit"]["line_items"] if x["name"] == "KV pool (main model)")
        cell = mp["kv"]["variants"]["fp8_e4m3"]["cell_bytes_per_attn_layer_token"]["v"]
        self.assertAlmostEqual(kv["mib"], 400000 * cell * 16 / MIB, delta=0.1)
        # Flags unknown to the planner: pass-through, unoccupied
        x = PS.propose_single(mp, CARD_5090, overrides={"--attention-backend": "triton"})
        fx = {e["flag"]: e for e in x["flags"]}
        self.assertEqual(fx["--attention-backend"]["value"], "triton")
        self.assertEqual(fx["--attention-backend"]["verdict"]["state"], "unverified")
        self.assertEqual(x["argv"][-2:], ["--attention-backend", "triton"])
        # Deselect draft via override -> speculation items are dropped, fit newly
        y = PS.propose_single(mp, CARD_5090, overrides={"--speculative-algorithm": None})
        self.assertFalse(any("Draft" in z["name"] or "Spekulation" in z["name"] for z in y["fit"]["line_items"]))
        self.assertNotIn("--speculative-algorithm", y["argv"])

    def test_reserve_target_replaces_the_heuristic(self):
        mp = q27("q27_nvfp4")
        p = PS.propose_single(mp, CARD_5090, {"reserve_mib": 2000})
        self.assertEqual(p["fit"]["reserve_bedarf_mib"], 2000.0)
        self.assertEqual(p["fit"]["reserve_herkunft"], "Goal")
        f = {e["flag"]: e for e in p["flags"]}
        pre = 32607 - PS.CONTEXT_OVERHEAD_DEFAULT_MIB
        self.assertEqual(f["--mem-fraction-static"]["value"], math.floor((pre - 2000) / pre * 1000) / 1000)

    def test_deterministic_and_json(self):
        mp = q27("q27_nvfp4")
        a = PS.propose_single(mp, CARD_5090, {"seats": 2})
        b = PS.propose_single(copy.deepcopy(mp), dict(CARD_5090), {"seats": 2})
        self.assertEqual(json.dumps(a, sort_keys=True), json.dumps(b, sort_keys=True))
        for e in a["flags"]:
            self.assertEqual(set(e), {"flag", "value", "source", "state", "rationale", "verdict"})
            self.assertIn(e["state"], ("vorgeschlagen", "übersteuert", "unverified"))
            self.assertEqual(set(e["verdict"]), {"state", "code", "reason", "art", "parse"})
            self.assertEqual(e["verdict"]["art"], "Planner calculation")
            self.assertTrue(e["rationale"])

    def test_card_from_hardware_profile(self):
        hw = {"schema": "flliper.hardware/1", "cards": [{"ord": 0, "name": "NVIDIA GeForce RTX 5090", "vram_total_mib": {"v": 32607, "src": "NVML"},
                                                         "cc": [12, 0], "mem_gbs": {"nameplate": {"v": 1792.0, "src": "Datasheet"}}}]}
        c = PS.card_from_hardware(hw, 0)
        self.assertEqual(c["total_mib"], 32607.0)
        self.assertEqual(c["total_src"], "Card profile (NVML)")
        self.assertEqual(c["bandwidth_gbs"], 1792.0)
        p = PS.propose_single(q27("q27_nvfp4"), c)
        self.assertEqual(p["verdict"]["state"], "passt")
        with self.assertRaises(PS.ProposeSingleError):
            PS.card_from_hardware(hw, 3)


class TestContextDriverBudget(unittest.TestCase):
    """Review finding 1 (FIX-RUNDE 1): the static budget of the runtime is ``fraction x pre_model_load_memory`` (free memory AFTER CUDA context/init,
    model_runner.py:2301; model_runner_kv_cache_mixin.py:959-962, 987-992), not ``fraction x Karte``.  Context + driver count against the budget."""

    def runtime_pool_mib(self, f, pre, weights_mib):
        """Manual computation of the runtime: rest = (pre - weights) - pre x (1 - f) = f x pre - weights."""
        return (pre - weights_mib) - pre * (1.0 - f)

    def test_budget_is_fraction_times_free_before_loading(self):
        mp = q27("q27_nvfp4")
        p = PS.propose_single(mp, CARD_5090)
        f = p["fit"]
        fr = next(e for e in p["flags"] if e["flag"] == "--mem-fraction-static")["value"]
        pre = 32607 - 400.0
        self.assertEqual(f["pre_load_free_mib"], pre)
        self.assertEqual(f["context_driver_mib"], 400.0)
        self.assertTrue(f["kontext_treiber_standard"])
        self.assertAlmostEqual(f["statisch_budget_mib"], fr * pre, delta=0.1)
        self.assertLess(f["statisch_budget_mib"], fr * 32607 - 300)            # NICHT anymore fraction x card
        # reserve = slack of the runtime = pre x (1 - f) (hostpool is dropped on the discrete card)
        self.assertAlmostEqual(f["reserve_gegeben_mib"], pre * (1 - fr), delta=0.1)
        self.assertGreaterEqual(f["reserve_gegeben_mib"], f["reserve_bedarf_mib"])
        # own item, origin not occupied, not in the static sum
        post = next(x for x in f["line_items"] if x["name"].startswith("CUDA context + driver"))
        self.assertEqual(post["mib"], 400.0)
        self.assertIn("unverified", post["source"])
        self.assertAlmostEqual(f["statisch_summe_mib"], sum(x["mib"] for x in f["line_items"] if not x["name"].startswith("CUDA context")), delta=0.6)
        # The pool that the runtime really holds (f x pre - weights), covers KV + mamba of the proposal (rest rule fills against the SAME budget)
        w = f["line_items"][0]["mib"] + next(x for x in f["line_items"] if x["name"].startswith("Weights (draft")) ["mib"]
        pool_need = f["statisch_summe_mib"] - w
        self.assertGreaterEqual(self.runtime_pool_mib(fr, pre, w) + 1e-6, pool_need)
        self.assertLess(self.runtime_pool_mib(fr, pre, w) - pool_need, 100.0)    # and is exhausted down to slot/page granularity

    def test_flags_and_verdict_carry_the_assumption_as_unverified(self):
        p = PS.propose_single(q27("q27_nvfp4"), CARD_5090)
        flags = {e["flag"]: e for e in p["flags"]}
        for fl in ("--mem-fraction-static", "--max-total-tokens", "--max-mamba-cache-size"):
            self.assertEqual(flags[fl]["state"], "unverified", fl)
            self.assertIn("context + driver 400 MiB assumed", flags[fl]["rationale"], fl)
        self.assertIn("context/driver 400 MiB assumed, unverified", p["verdict"]["text"])
        self.assertTrue(any("CUDA context + driver" in u for u in p["unverified"]))
        self.assertTrue(any("Context + driver 400 MiB" in h for h in p["fit"]["notes"]))
        # the old number (budget against the whole card, 88 MiB free, context up to 154837) must no longer occur
        self.assertNotIn("154837", p["verdict"]["text"])
        self.assertNotIn(28531, [round(p["fit"]["statisch_budget_mib"])])

    def test_measured_value_replaces_the_default_and_is_not_unverified(self):
        mp = q27("q27_nvfp4")
        base = PS.propose_single(mp, CARD_5090)
        kv0 = next(e for e in base["flags"] if e["flag"] == "--max-total-tokens")["value"]
        toks = []
        for overhead in (500, 700, 900):
            p = PS.propose_single(mp, CARD_5090, {"pre_load_free_mib": 32607 - overhead})
            self.assertEqual(p["verdict"]["state"], "passt", p["verdict"]["text"])
            f = p["fit"]
            self.assertEqual(f["context_driver_mib"], float(overhead))
            self.assertFalse(f["kontext_treiber_standard"])
            self.assertEqual(f["kontext_treiber_herkunft"], "Goal (pre_load_free_mib)")
            flags = {e["flag"]: e for e in p["flags"]}
            self.assertEqual(flags["--mem-fraction-static"]["state"], "vorgeschlagen")
            self.assertNotIn("angenommen", flags["--max-total-tokens"]["rationale"])
            self.assertFalse(any("CUDA context" in u for u in p["unverified"]))
            pre = 32607 - overhead
            self.assertAlmostEqual(f["statisch_budget_mib"], flags["--mem-fraction-static"]["value"] * pre, delta=0.1)
            toks.append(flags["--max-total-tokens"]["value"])
            self.assertGreaterEqual(flags["--max-total-tokens"]["value"], 131072)
        self.assertEqual(toks, sorted(toks, reverse=True))                      # more context/driver -> less pool
        self.assertLess(toks[-1], kv0)
        with self.assertRaises(PS.ProposeSingleError):
            PS.propose_single(mp, CARD_5090, {"pre_load_free_mib": 40000})
        with self.assertRaises(PS.ProposeSingleError):
            PS.propose_single(mp, CARD_5090, {"pre_load_free_mib": 0})

    def test_edge_case_flips_to_does_not_fit(self):
        """Ein Pool, der gegen ``fraction x Karte`` (alte, zu guenstige Rechnung) noch passte, gegen ``fraction x (Karte - Kontext)`` aber nicht."""
        mp = q27("q27_nvfp4")
        base = PS.propose_single(mp, CARD_5090)
        flags = {e["flag"]: e for e in base["flags"]}
        fr = flags["--mem-fraction-static"]["value"]
        bpt = base["fit"]["kv_bytes_je_token"]
        free_mib = base["fit"]["free_mib"]
        extra = int((free_mib + 0.5 * fr * 400.0) * MIB // bpt)                     # 200 MiB over the old budget edge? -> between new and old budget
        over = PS.propose_single(mp, CARD_5090, overrides={"--max-total-tokens": flags["--max-total-tokens"]["value"] + extra})
        fo = {e["flag"]: e for e in over["flags"]}
        old_budget = fr * 32607
        self.assertLessEqual(over["fit"]["statisch_summe_mib"], old_budget)     # according to the old computation "fits"
        self.assertGreater(over["fit"]["statisch_summe_mib"], over["fit"]["statisch_budget_mib"])
        self.assertEqual(over["verdict"]["state"], "passt nicht")
        self.assertEqual(fo["--max-total-tokens"]["verdict"]["code"], "FIT-STATIC")
        self.assertIn("free memory before loading", fo["--max-total-tokens"]["verdict"]["reason"])

    def test_max_context_fit_against_the_same_budget(self):
        mp = q27("q27_nvfp4")
        p = PS.propose_single(mp, CARD_5090)
        flags = {e["flag"]: e for e in p["flags"]}
        # The computed maximum context stays exactly within the new budget: a pool of this size fits, 3 more pages do not
        mx = p["fit"]["max_context_tokens_fit"]
        ok = PS.propose_single(mp, CARD_5090, overrides={"--max-total-tokens": mx, "--context-length": 4096})
        self.assertTrue(ok["fit"]["passt"], ok["verdict"]["text"])
        no = PS.propose_single(mp, CARD_5090, overrides={"--max-total-tokens": mx + 3000, "--context-length": 4096})
        self.assertFalse(no["fit"]["passt"])

    def test_apu_context_narrows_the_ceiling(self):
        """APU/Hostpool: FIT-CARD computes against ceiling - context/driver - hostpool."""
        p = PS.propose_single(synthetic_laptop_profile(), CARD_LAPTOP, {"seats": 2, "context_tokens": 131072, "host_ram_mib": 2000})
        card = next(c for c in p["fit"]["checks"] if c["code"] == "FIT-CARD")
        self.assertTrue(card["ok"], card["text"])
        self.assertIn("context/driver 400 MiB", card["text"])
        self.assertLessEqual(p["fit"]["statisch_budget_mib"], 25600 - 400 - 2000 + 1e-6)


class TestLaptopSynthetic(unittest.TestCase):
    """Acceptance: laptop profile synthetic (APU 25600 MiB addressable, 35B-A3B-Hybrid) -> the proposal fits; all borrowed is "unverified"."""

    def setUp(self):
        self.mp = synthetic_laptop_profile()
        self.goals = {"seats": 2, "context_tokens": 131072, "host_ram_mib": 2000}
        self.p = PS.propose_single(self.mp, CARD_LAPTOP, self.goals)
        self.f = {e["flag"]: e for e in self.p["flags"]}

    def test_fits_with_numbers(self):
        p = self.p
        self.assertEqual(p["verdict"]["state"], "passt", p["verdict"]["text"])
        # ROCm: Reserve without prefill-graph items, 512 + 3072 + 128 + max_bs(2) x 2 = 3716; host pool 2000 counts against the ceiling (APU)
        self.assertEqual(p["fit"]["reserve_bedarf_mib"], 3716.0)
        pre = 25600 - PS.CONTEXT_OVERHEAD_DEFAULT_MIB       # free memory before loading (standard context/driver, unoccupied)
        fr = math.floor((pre - 2000 - 3716) / pre * 1000) / 1000
        self.assertEqual(self.f["--mem-fraction-static"]["value"], fr)
        budget = fr * pre
        # given reserve = free before loading - budget - hostpool, never below the demand and at most 0,1 % above it (rounding down to 3 places)
        self.assertGreaterEqual(p["fit"]["reserve_gegeben_mib"], 3716.0)
        self.assertLess(p["fit"]["reserve_gegeben_mib"], 3716.0 + 25.6 + 0.1)
        self.assertAlmostEqual(p["fit"]["reserve_gegeben_mib"], pre - budget - 2000, delta=0.1)
        # Posten per Handrechnung
        kv_tokens = self.f["--max-total-tokens"]["value"]
        slots = self.f["--max-mamba-cache-size"]["value"]
        cell = {"auto": 2048.0, "fp8_e4m3": 1088.0}[self.f["--kv-cache-dtype"]["value"]]
        total = 17000.0 + kv_tokens * cell * 10 / MIB + slots * 75_000_000 / MIB
        self.assertAlmostEqual(p["fit"]["statisch_summe_mib"], total, delta=0.6)
        self.assertLessEqual(total, budget)
        self.assertGreaterEqual(kv_tokens, 131072)
        self.assertGreaterEqual(slots, 2 * 3)
        self.assertEqual(self.f["--max-running-requests"]["value"], 2)
        self.assertEqual(self.f["--cuda-graph-max-bs-decode"]["value"], 2)
        self.assertNotIn("--speculative-algorithm", p["argv"])            # no MTP head in the model
        self.assertIn("MoE in the single server", " ".join(p["fit"]["notes"]))
        self.assertIn("APU: device and host share the memory", " ".join(p["fit"]["notes"]))
        host = next(x for x in p["fit"]["line_items"] if x["name"].startswith("HiCache host pool"))
        self.assertEqual(host["mib"], 2000.0)
        # the hostpool does NOT lie in the static item, but narrows the fraction
        self.assertAlmostEqual(p["fit"]["statisch_summe_mib"], sum(x["mib"] for x in p["fit"]["line_items"] if not x["name"].startswith(("HiCache", "CUDA context"))), delta=0.6)

    def test_hicache(self):
        self.assertTrue(self.f["--enable-hierarchical-cache"]["value"])
        self.assertEqual(self.f["--page-size"]["value"], 64)
        cell = {"auto": 2048.0, "fp8_e4m3": 1088.0}[self.f["--kv-cache-dtype"]["value"]]
        kv_mib = self.f["--max-total-tokens"]["value"] * cell * 10 / MIB
        self.assertLessEqual(self.f["--hicache-ratio"]["value"] * kv_mib, 2000 + 1e-6)

    def test_borrowed_is_unverified(self):
        for fl in ("--max-total-tokens", "--mem-fraction-static", "--max-mamba-cache-size", "--kv-cache-dtype"):
            self.assertEqual(self.f[fl]["state"], "unverified", fl)
            self.assertIn("borrowed, unverified", self.f[fl]["rationale"], fl)
        self.assertTrue(all("unverified" in x["source"] for x in self.p["fit"]["line_items"] if x["name"] != "HiCache host pool (same memory)"))
        self.assertTrue(any("APU memory model" in u for u in self.p["unverified"]))
        self.assertTrue(any("__post_init__" in u for u in self.p["unverified"]))

    def test_same_form_on_discrete_card_without_host_line_items(self):
        card = dict(CARD_LAPTOP, unified=False, platform="cuda")
        p = PS.propose_single(self.mp, card, self.goals)
        self.assertFalse(any(x["name"].startswith("HiCache host pool") for x in p["fit"]["line_items"]))
        self.assertEqual(p["fit"]["reserve_bedarf_mib"], 3716.0 + len(PS.prefill_graph_sizes(2048)) * 8)

    def test_too_small_card_does_not_fit(self):
        card = dict(CARD_LAPTOP, total_mib=18000, usable_mib=18000)
        p = PS.propose_single(self.mp, card, self.goals)
        self.assertEqual(p["verdict"]["state"], "passt nicht")
        self.assertGreater(p["fit"]["missing_mib"], 0)
        # Reserve and hostpool alone leave 18000 - 2000 - 3716 = 12284 MiB < weights 17000
        self.assertIn("are missing", p["verdict"]["text"])

    def test_reserve_larger_than_card(self):
        card = dict(CARD_LAPTOP, total_mib=3000, usable_mib=3000)
        p = PS.propose_single(self.mp, card, {"seats": 1})
        self.assertEqual(p["verdict"]["state"], "passt nicht")
        f = {e["flag"]: e for e in p["flags"]}
        self.assertIsNone(f["--mem-fraction-static"]["value"])
        self.assertEqual(f["--mem-fraction-static"]["verdict"]["state"], "verweigert")
        self.assertEqual(f["--mem-fraction-static"]["verdict"]["code"], "FIT-RESERVE")


class TestExternalDraft(unittest.TestCase):
    def test_dflash2_draft_mit_gleitfenster(self):
        mp = q27("q27_nvfp4")
        with tempfile.TemporaryDirectory() as tmp:
            d, _ = dflash2_dir(tmp)
            dp = MP.estimate_draft(d)
            p = PS.propose_single(mp, CARD_5090, {"context_tokens": 65536}, draft_profile=dp)
        f = {e["flag"]: e for e in p["flags"]}
        self.assertEqual(f["--speculative-algorithm"]["value"], "DFLASH")
        self.assertEqual(f["--speculative-draft-model-path"]["value"], dp["path"])
        self.assertEqual(f["--speculative-dflash-block-size"]["value"], 8)
        self.assertNotIn("--speculative-num-steps", f)
        post = {x["name"]: x for x in p["fit"]["line_items"]}
        drf = next(v for k, v in post.items() if k.startswith("Weights (draft"))
        self.assertAlmostEqual(drf["mib"], dp["total_bytes"]["v"] / MIB, delta=0.1)
        kvd = next(v for k, v in post.items() if k.startswith("KV pool (draft"))
        dtype_key = "fp8_e4m3" if f["--kv-cache-dtype"]["value"].startswith("fp8") else "auto"
        cell = dp["kv"]["cell_bytes_per_attn_layer_token"][dtype_key]["v"]
        # Sliding window 2048 x 5 layers: NOT the full context (Plan: AP-B L6)
        self.assertAlmostEqual(kvd["mib"], 2048 * 5 * cell / MIB, delta=0.1)
        self.assertIn("sliding window 2048", kvd["formel"])
        # Speculation state computes with the verification window 8
        sp = post["Mamba intermediate states (speculation)"]
        self.assertAlmostEqual(sp["mib"], 1 * 8 * mp["state"]["per_request_bytes"]["v"] / MIB, delta=0.1)


class TestInputs(unittest.TestCase):
    def test_error_named(self):
        mp = q27("q27_nvfp4")
        with self.assertRaises(PS.ProposeSingleError):
            PS.propose_single(mp, {"name": "x"})
        with self.assertRaises(PS.ProposeSingleError):
            PS.propose_single(mp, CARD_5090, {"unbekanntes_ziel": 1})
        with self.assertRaises(PS.ProposeSingleError):
            PS.propose_single(mp, CARD_5090, {"seats": 0})
        bad = copy.deepcopy(mp)
        del bad["weights"]["total_bytes"]
        with self.assertRaises(PS.ProposeSingleError):
            PS.propose_single(bad, CARD_5090)

    def test_missing_kv_cell_is_unverified_instead_of_guessed(self):
        mp = copy.deepcopy(q27("q27_nvfp4"))
        del mp["kv"]["variants"]
        p = PS.propose_single(mp, CARD_5090)
        self.assertEqual(p["verdict"]["state"], "unverified", p["verdict"]["text"])
        self.assertTrue(any("KV cell" in u for u in p["unverified"]))
        self.assertFalse(p["fit"]["passt"])

    def test_context_over_model_maximum_is_noted(self):
        p = PS.propose_single(q27("q27_nvfp4"), CARD_5090, {"context_tokens": 300000, "kv_dtype": "fp8_e4m3", "draft": "off"})
        self.assertTrue(any("max_position_embeddings" in h for h in p["fit"]["notes"]))


class TestServerArgsParse(unittest.TestCase):
    """Executability: argparse from ``ServerArgs.add_cli_args`` in the child process (no GPU access)."""

    @classmethod
    def setUpClass(cls):
        cls.rig = PS.propose_single(q27("q27_nvfp4"), CARD_5090, {"seats": 2, "host_ram_mib": 16384})
        cls.laptop = PS.propose_single(synthetic_laptop_profile(), CARD_LAPTOP, {"seats": 2, "host_ram_mib": 2000})
        cls.batch = PS.serverargs_parse_batch([
            cls.rig["argv"], cls.laptop["argv"],
            ["--model-path", "/x", "--no-such-flag", "1"],
            ["--model-path", "/x", "--kv-cache-dtype", "bogus"],
            ["--model-path", "/x", "--cuda-graph-max-bs", "8"],
        ])

    def setUp(self):
        if not self.batch.get("available"):
            self.skipTest("ServerArgs nicht importierbar: %s" % self.batch.get("error"))

    def test_parse_proposals(self):
        r = self.batch["results"]
        self.assertTrue(r[0]["ok"], r[0]["error"])
        self.assertTrue(r[1]["ok"], r[1]["error"])
        flags = r[0]["flags"]
        # Round-trip: the parsed value is the suggested
        by = {e["flag"]: e["value"] for e in self.rig["flags"] if e["value"] is not None}
        self.assertEqual(flags["--max-total-tokens"]["value"], by["--max-total-tokens"])
        self.assertEqual(flags["--max-total-tokens"]["dest"], "max_total_tokens")
        self.assertEqual(flags["--kv-cache-dtype"]["value"], "fp8_e4m3")
        self.assertAlmostEqual(flags["--mem-fraction-static"]["value"], by["--mem-fraction-static"])
        self.assertEqual(flags["--max-mamba-cache-size"]["value"], by["--max-mamba-cache-size"])
        self.assertEqual(flags["--max-running-requests"]["value"], 2)
        self.assertEqual(flags["--hicache-ratio"]["value"], by["--hicache-ratio"])
        self.assertEqual(flags["--page-size"]["value"], 64)
        self.assertIs(flags["--enable-hierarchical-cache"]["value"], True)
        self.assertEqual(flags["--no-enable-multimodal"]["dest"], "enable_multimodal")
        self.assertIs(flags["--no-enable-multimodal"]["value"], False)     # --no-enable-multimodal sets the tri-state field to False (server_args.py:1061-1076)
        self.assertEqual(flags["--speculative-algorithm"]["value"], "NEXTN")
        self.assertFalse(any(info["deprecated"] for info in flags.values()), "canonical names, no deprecated alias")

    def test_errors_are_named(self):
        r = self.batch["results"]
        self.assertFalse(r[2]["ok"])
        self.assertIn("--no-such-flag", r[2]["error"])
        self.assertFalse(r[3]["ok"])
        self.assertIn("--kv-cache-dtype", r[3]["error"])

    def test_outdated_alias_is_detected(self):
        row = self.batch["results"][4]
        self.assertTrue(row["ok"], row["error"])
        self.assertTrue(row["flags"]["--cuda-graph-max-bs"]["deprecated"])
        self.assertEqual(row["flags"]["--cuda-graph-max-bs"]["dest"], "cuda_graph_max_bs_decode")

    def test_apply_parse_enters_verdicts(self):
        p = copy.deepcopy(self.rig)
        ok = PS.apply_parse(p, {"available": True, "ok": True, "error": None, "flags": self.batch["results"][0]["flags"]})
        self.assertEqual(ok["verdict"]["art"], "Planner calculation + ServerArgs parse")
        self.assertEqual(ok["verdict"]["state"], "passt")
        for e in ok["flags"]:
            if e["value"] is not None:
                self.assertEqual(e["verdict"]["parse"], "ok", e["flag"])
        bad = copy.deepcopy(self.rig)
        err = "argument --kv-cache-dtype: invalid choice: 'bogus'"
        PS.apply_parse(bad, {"available": True, "ok": False, "error": err, "flags": {}})
        fb = {e["flag"]: e for e in bad["flags"]}
        self.assertEqual(fb["--kv-cache-dtype"]["verdict"]["parse"], "Fehler")
        self.assertEqual(fb["--kv-cache-dtype"]["verdict"]["state"], "verweigert")
        self.assertEqual(fb["--kv-cache-dtype"]["verdict"]["code"], "PARSE")
        self.assertEqual(fb["--max-total-tokens"]["verdict"]["parse"], "nicht geprüft")
        self.assertEqual(bad["verdict"]["state"], "passt nicht")

    def test_check_connects_both(self):
        p = PS.check(PS.propose_single(synthetic_laptop_profile(), CARD_LAPTOP, {"seats": 2}))
        self.assertTrue(p["parse"]["available"])
        self.assertTrue(p["parse"]["ok"], p["parse"]["error"])
        self.assertEqual(p["verdict"]["state"], "passt")


class TestParseNotAvailable(unittest.TestCase):
    def test_no_interpreter_is_not_checked_never_ok(self):
        r = PS.serverargs_parse(["--model-path", "/x"], python="/nonexistent/python3")
        self.assertFalse(r["available"])
        self.assertIsNone(r["ok"])
        p = PS.propose_single(q27("q27_nvfp4"), CARD_5090)
        before = p["verdict"]["art"]
        PS.apply_parse(p, r)
        self.assertEqual(p["verdict"]["art"], before)                     # no "+ ServerArgs parse", if nothing ran
        self.assertTrue(all(e["verdict"]["parse"] == "nicht geprüft" for e in p["flags"] if e["value"] is not None))


if __name__ == "__main__":
    unittest.main()
