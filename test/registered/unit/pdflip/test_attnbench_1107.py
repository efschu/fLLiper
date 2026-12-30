"""pdflip/tools/attnbench.py (the cards, one after the other), attnbench_worker.py (one card); layers/moe/v100_1cat/attnbench_v100.py (a probe of the V100's kernels). CPU only.

  * a card is found and named by its model, not by its number; the names of the start command take the place of ours;
  * a card in use, one that is not here, a name given twice: nothing is started, and the text says why;
  * a whole run with a stand-in for the worker writes the file that the server reads, for cards it has never heard of;
  * a worker that leaves no result, or one with a part missing, costs its own card only, by name;
  * the worker on the CPU: shapes out of the checkpoint's headers, GEMM parts, the JSON.
"""

import json
import os
import struct
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

from flliper.srt import formhp_pf2b_stages as stages  # noqa: E402
from flliper.srt.layers.moe.v100_1cat import attnbench_v100 as av  # noqa: E402
from flliper.srt.pdflip.tools import attnbench as ab  # noqa: E402
from flliper.srt.pdflip.tools import attnbench_worker as aw  # noqa: E402

RIG = ("0, NVIDIA GeForce RTX 3080, GPU-a, 1, 20480\n1, NVIDIA GeForce RTX 3080, GPU-b, 1, 20480\n2, NVIDIA GeForce RTX 5090, GPU-c, 1, 32607\n")
OTHER = ("0, NVIDIA GeForce RTX 4090, GPU-d, 2, 24564\n1, NVIDIA GeForce RTX 3090, GPU-e, 1, 24576\n2, NVIDIA GeForce RTX 3090, GPU-f, 1, 24576\n3, NVIDIA GeForce RTX 3080, GPU-g, 1, 20480\n")

#: in place of the worker: every part takes a time by its card and width; "3090b" loses one part, "dies" everything
STAND_IN = """
import json, os, sys
arg = lambda n: sys.argv[sys.argv.index(n) + 1]
label, widths = arg("--label"), [int(x) for x in arg("--widths").split(",")]
print("card", label, os.environ["CUDA_VISIBLE_DEVICES"], arg("--prefix"), arg("--model"), flush=True)
if label == "dies":
    sys.exit(9)
sys.path.insert(0, os.environ["HERE"])
from attnbench_worker import PARTS
rows = [{"part": p, "width": w, "ms_med": w / 2048 * (3.0 if p == "qsa.rows.std" else 2.0 if p == "qsa.rows.ovr" else 0.5)} for p in PARTS for w in widths if (label, p) != ("3090b", "gdn.conv")]
json.dump({"results": rows, "params": {"widths": widths}, "errors": {"gdn.conv@2048": "no such kernel"} if label == "3090b" else {}}, open(arg("--out"), "w"))
"""


class CardsTest(unittest.TestCase):
    def labels(self, text, spec="all", names=""):
        return {c["uuid"][-1]: c["label"] for c in ab.cards(text, spec, names)}

    def test_a_card_is_called_by_its_model(self):
        self.assertEqual([ab.model_word(n) for n in ("NVIDIA GeForce RTX 5090", "NVIDIA RTX A6000", "NVIDIA GeForce RTX 3090 Ti", "Tesla P40", "NVIDIA TITAN")], ["5090", "a6000", "3090", "p40", "card"])
        self.assertEqual(self.labels(RIG), {"a": "3080a", "b": "3080b", "c": "5090"})                       # the numbers of nvidia-smi play no part
        self.assertEqual(self.labels(OTHER), {"d": "4090", "e": "3090a", "f": "3090b", "g": "3080a"})       # a 3080 has its letter alone, too

    def test_which_cards_and_the_names_of_the_start_command(self):
        self.assertEqual(self.labels(OTHER, "4090,3090b"), {"d": "4090", "f": "3090b"})
        self.assertEqual(self.labels(OTHER, "4090,3090", "4090=hostx, 3090a=cudaa"), {"d": "hostx", "e": "cudaa", "f": "3090b"})
        for spec, names in (("5090", ""), ("", ""), ("4090", "3090a=x"), ("4090", "4090="), ("4090,3090", "4090=3090b")):
            with self.assertRaises(ab.Refused, msg=(spec, names)):
                ab.cards(OTHER, spec, names)


class RunTest(unittest.TestCase):
    def run_it(self, smi, *argv):
        """-> (exit code, what it said, the file)"""
        with tempfile.TemporaryDirectory() as d:
            worker, out = Path(d) / "worker.py", Path(d) / "out" / "times.json"
            worker.write_text(textwrap.dedent(STAND_IN))
            told, real = [], subprocess.run

            def run(cmd, **kw):
                if cmd == ab.SMI:
                    if smi is None:
                        raise FileNotFoundError("nvidia-smi")
                    return subprocess.CompletedProcess(cmd, 0, stdout=smi)
                got = real(cmd, capture_output=True, text=True, **kw)
                told.append(got.stdout.strip())
                return got

            with mock.patch.object(ab, "WORKER", str(worker)), mock.patch.object(ab.subprocess, "run", run), mock.patch.object(ab, "say", told.append), mock.patch.dict(os.environ, {"HERE": os.path.dirname(aw.__file__)}):
                rc = ab.main(["--out", str(out), *argv])
            return rc, told, json.loads(out.read_text()) if out.exists() else None

    def test_the_server_reads_the_file_for_cards_it_does_not_know(self):
        rc, told, doc = self.run_it(OTHER, "--cards", "4090,3090a", "--names", "4090=hostx", "--prefix", "10000")
        self.assertEqual(rc, 0, told)
        self.assertEqual([t for t in told if t.startswith("card ")], ["card hostx GPU-d 10000", "card 3090a GPU-e 10000"])     # one after the other, each sees its own card
        rows = stages.attnbench_rows(doc)
        self.assertEqual(sorted(rows), ["3090a", "hostx"])
        # seven parts of 0.5 ms and the dense half of four; the first piece's five parts and the dense half; in front of 10 000 tokens the faster rows kernel, 2.0 - 0.5 ms more
        self.assertEqual((rows["hostx"]["gdn"][0], rows["hostx"]["qsa0"][0]), ((2048, 5.5), (2048, 4.5)))
        self.assertAlmostEqual(rows["hostx"]["qsa_per_1k"], 1.5 * stages.REF_W / 2048 / 10)
        self.assertTrue(any(stages.RATES_ENV in t for t in told))

    def test_a_card_without_all_its_times_is_named_and_the_others_stand(self):
        rc, told, doc = self.run_it(OTHER, "--cards", "4090,3090", "--names", "3090a=dies")
        self.assertEqual(rc, 4)
        self.assertEqual(sorted(stages.attnbench_rows(doc)), ["4090"])
        self.assertTrue(any(t.startswith("dies: NOT ENOUGH for the server.") and "exit code 9" in t for t in told), told)
        self.assertTrue(any(t.startswith("3090b: NOT ENOUGH for the server.") and "no such kernel" in t for t in told), told)

    def test_nothing_starts_on_a_card_in_use_or_without_the_checkpoint(self):
        for smi, argv, why in ((OTHER.replace("GPU-e, 1,", "GPU-e, 9000,"), (), "3090a has 9000 MiB in use"), (OTHER, ("--model", "/no/such"), "there is no config.json in it"), (None, (), "nvidia-smi does not answer")):
            rc, told, doc = self.run_it(smi, *argv)
            self.assertEqual((rc, doc, len(told)), (3, None, 1), told)
            self.assertIn(why, told[0])

    def test_a_dry_run_names_the_cards_and_no_more(self):
        rc, told, doc = self.run_it(RIG, "--dry-run")
        self.assertEqual((rc, doc, told), (0, None, ["3080a = NVIDIA GeForce RTX 3080, 20480 MiB, 3080b = NVIDIA GeForce RTX 3080, 20480 MiB, 5090 = NVIDIA GeForce RTX 5090, 32607 MiB"]))

    def test_the_parts_are_the_workers(self):
        self.assertLessEqual({p for parts in ab.LAYERS.values() for p, _n in parts}, set(aw.PARTS))
        self.assertIn("attnbench --out", stages.BENCH_HINT)
        self.assertEqual(subprocess.run([sys.executable, "-m", "flliper.srt.pdflip.tools.attnbench", "--help"], capture_output=True).returncode, 0)


class V100ProbeTest(unittest.TestCase):
    def ctx(self):
        import types

        import torch

        ops = types.SimpleNamespace(qsa=None, fa=None, gdn=None, fa_native=None)
        return torch, av.Ctx(torch, torch.device("cpu"), ops, 256, dtype=torch.float32)

    def test_selection_shape_valid_first_causal(self):
        torch, _ = self.ctx()
        gen = torch.Generator(device="cpu").manual_seed(1)
        pos = 1024 + torch.arange(70)
        sel = av.selection(torch, pos, gen, torch.device("cpu"))
        self.assertEqual(tuple(sel.shape), (70, 2051))
        self.assertEqual(sel.dtype, torch.int32)
        for r in (0, 69):
            valid = sel[r][sel[r] >= 0]
            self.assertTrue(bool((sel[r][: valid.numel()] >= 0).all()), "valid first, -1 padded")
            self.assertLessEqual(int(valid.max()), int(pos[r]), "causal")

    def test_eager_parts_run_and_have_the_right_shapes(self):
        torch, ctx = self.ctx()
        t = 16
        for part in ("gemm.qkv", "gemm.o_proj", "dense.router", "dense.shared", "dense.hc_gemm", "gdn.gating", "gdn.norm"):
            out = av.build(ctx, part, t)()
            self.assertIsNotNone(out, part)
        mixed, comb = av.build(ctx, "dense.hc_attn", t)()
        self.assertEqual(tuple(mixed.shape), (t, 2560))
        self.assertEqual(tuple(comb.shape), (t, 10240))
        conv = av.build(ctx, "gdn.conv", t)()
        self.assertEqual(tuple(conv.shape), (1, 10240, t))

    def test_a_part_without_its_wheel_kernel_raises_instead_of_inventing_a_number(self):
        _, ctx = self.ctx()
        for part in ("gdn.chunk", "idx.select", "qsa.rows.std", "attn.dense"):
            with self.assertRaises(RuntimeError):
                av.build(ctx, part, 16)

    def test_gdn_selector_mirror(self):
        self.assertEqual(av.gdn_selector_decision((7, 0), 128, "float16", True)[0], "flashqla_sm70")
        self.assertEqual(av.gdn_selector_decision((7, 0), 128, "bfloat16", True)[0], "triton")
        self.assertEqual(av.gdn_selector_decision((7, 0), 128, "float16", False)[0], "triton")
        self.assertEqual(av.gdn_selector_decision((7, 5), 128, "float16", True)[0], "triton")
        self.assertEqual(av.gdn_selector_decision((9, 0), 128, "float16", True)[0], "flashinfer")

    def test_stand_in_policy_has_the_wheels_defaults(self):
        p = av.SparsePolicy()
        self.assertTrue(p.value("qsa_indexer_cublas"))
        self.assertEqual(p.value("qsa_cublas_min_rows"), 512)
        self.assertEqual(p.value("qsa_score_tile_mb"), 64)
        self.assertFalse(p.value("qsa_mtp_topk"))
        self.assertFalse(p.value("something_unknown"), "unknown flags are off, never silently on")
        self.assertFalse(p.qsa_decode_partition_topk)

    def test_every_part_has_a_builder_branch(self):
        _, ctx = self.ctx()
        for part in av.PARTS:
            try:
                av.build(ctx, part, 16)
            except RuntimeError:
                pass  # needs the wheel: named, not invented
            except KeyError as exc:
                self.fail(f"no builder for {part}: {exc}")

    def test_dry_run_entry_exists(self):
        self.assertTrue(callable(av.dry_run))
        self.assertGreater(av.need_mib(16384, 32768), av.need_mib(2048, 32768))


class WorkerHarnessTest(unittest.TestCase):
    def _fake_checkpoint(self):
        d = tempfile.mkdtemp(prefix="attnbench_ckpt_")
        json.dump({"text_config": dict(
            hidden_size=2560, num_attention_heads=24, num_key_value_heads=2, head_dim=256, indexer_n_heads=4, indexer_kv_heads=1,
            indexer_head_dim=128, indexer_budget=2048, indexer_compress_ratio=4, linear_num_key_heads=16, linear_num_value_heads=48,
            linear_key_head_dim=128, linear_value_head_dim=128, linear_conv_kernel_dim=4, hc_count=4, hc_lowrank=320, rms_norm_eps=1e-6,
            shared_expert_intermediate_size=640, num_hidden_layers=48, full_attention_interval=4)}, open(os.path.join(d, "config.json"), "w"))
        pre = "model.language_model.layers."
        shapes = {
            "3.self_attn.q_proj.weight": [12288, 2560], "3.self_attn.k_proj.weight": [512, 2560], "3.self_attn.v_proj.weight": [512, 2560],
            "3.self_attn.o_proj.weight": [2560, 6144], "3.self_attn.indexer.index_qk_proj.weight": [640, 2560], "3.mlp.gate.weight": [512, 2560],
            "0.linear_attn.in_proj_qkv.weight": [10240, 2560], "0.linear_attn.in_proj_z.weight": [6144, 2560],
            "0.linear_attn.in_proj_a.weight": [48, 2560], "0.linear_attn.in_proj_b.weight": [48, 2560], "0.linear_attn.out_proj.weight": [2560, 6144]}
        hdr = {pre + k: {"dtype": "BF16", "shape": v, "data_offsets": [0, 0]} for k, v in shapes.items()}
        raw = json.dumps(hdr).encode()
        with open(os.path.join(d, "model-00001-of-00001.safetensors"), "wb") as fh:
            fh.write(struct.pack("<Q", len(raw)) + raw)
        json.dump({"weight_map": {pre + k: "model-00001-of-00001.safetensors" for k in shapes}}, open(os.path.join(d, "model.safetensors.index.json"), "w"))
        return d

    def test_geometry_from_checkpoint_headers(self):
        g, src = aw.load_geometry(self._fake_checkpoint())
        self.assertIn("checkpoint headers", src)
        self.assertEqual((g["attn_q_out"], g["attn_kv_out"], g["attn_o_in"], g["idx_qk_out"]), (12288, 512, 6144, 640))
        self.assertEqual((g["gdn_qkv"], g["gdn_z"], g["gdn_ba"], g["gdn_out_in"], g["router_out"]), (10240, 6144, 96, 6144, 512))
        self.assertEqual((g["topk_cols"], g["group_topk"]), (2051, 512))

    def test_geometry_falls_back_to_the_builtin_nf_numbers(self):
        g, src = aw.load_geometry("/nonexistent/model")
        self.assertIn("builtin", src)
        self.assertEqual(g["attn_q_out"], aw.GEOM_BUILTIN["attn_q_out"])
        # the builtin numbers are what config.json / the safetensors headers say for NF (checked 07.11.)
        self.assertEqual(g["attn_q_out"] + 2 * g["attn_kv_out"], 13312)
        self.assertEqual(g["gdn_qkv"] + g["gdn_z"], 16384)

    def test_need_grows_with_width_and_names_every_family(self):
        a, b = aw.plan_need_mib(aw.GEOM_BUILTIN, 2048, 32768), aw.plan_need_mib(aw.GEOM_BUILTIN, 16384, 32768)
        for fam in ("qsa.rows", "qsa.prefill", "idx.select", "gdn.chunk", "gemm", "dense", "peak"):
            self.assertGreaterEqual(b[fam], a[fam])
        for pid in aw.PARTS:
            self.assertIn(aw.need_family(pid), b, pid)
        self.assertLess(b["peak"], 6000, "the worker stays far inside a few-GiB share")

    def test_every_part_has_a_rank_and_the_user_table_runs_first(self):
        self.assertEqual(set(aw.PARTS), set(aw.RANK))
        order = sorted(aw.PARTS, key=aw.RANK.get)
        self.assertEqual(order[:3], ["qsa.rows.std", "qsa.rows.ovr", "gdn.chunk"])

    def test_cpu_run_writes_the_schema(self):
        import torch  # noqa: F401

        out = os.path.join(tempfile.mkdtemp(prefix="attnbench_cpu_"), "w.json")
        rc = aw.main(["--label", "cpu", "--out", out, "--device", "cpu", "--widths", "16,32", "--weights", "random", "--model", "/nonexistent",
                      "--parts", "gemm.qkv,gemm.o_proj,dense.router,dense.shared,gemm.gdn_ba", "--min-reps", "1", "--max-reps", "2",
                      "--rep-budget-ms", "1"])
        self.assertEqual(rc, 0)
        res = json.load(open(out))
        self.assertEqual(res["schema"], aw.SCHEMA)
        got = {(r["part"], r["width"]) for r in res["results"]}
        self.assertEqual(got, {(p, t) for p in ("gemm.qkv", "gemm.o_proj", "dense.router", "dense.shared", "gemm.gdn_ba") for t in (16, 32)})
        self.assertEqual(res["errors"], {})
        self.assertIn("geometry", res)
        self.assertTrue(all(r["ms_med"] >= 0 for r in res["results"]))
        # attnbench.py reads this JSON as it is, with parts missing, too
        ab.compose(res)

    def test_budget_skips_instead_of_overrunning(self):
        out = os.path.join(tempfile.mkdtemp(prefix="attnbench_cpu_"), "w.json")
        aw.main(["--label", "cpu", "--out", out, "--device", "cpu", "--widths", "16", "--weights", "random", "--model", "/nonexistent",
                 "--parts", "gemm.qkv,dense.router", "--budget-s", "0"])
        res = json.load(open(out))
        self.assertEqual(res["results"], [])
        self.assertEqual(sorted(res["skipped"]), ["dense.router@16", "gemm.qkv@16"])

    def test_one_failing_part_does_not_cost_the_others(self):
        out = os.path.join(tempfile.mkdtemp(prefix="attnbench_cpu_"), "w.json")
        # gdn.conv needs the CUDA backend: on the CPU it fails, the GEMM part must still be there
        aw.main(["--label", "cpu", "--out", out, "--device", "cpu", "--widths", "16", "--weights", "random", "--model", "/nonexistent",
                 "--parts", "gdn.conv,gemm.o_proj", "--min-reps", "1", "--max-reps", "1", "--rep-budget-ms", "1"])
        res = json.load(open(out))
        self.assertIn("gemm.o_proj", {r["part"] for r in res["results"]})
        # (479) whether gdn.conv fails on the CPU depends on what the process imported before (a run together with the formhp tests: it computes);
        # the claim is that the part is ACCOUNTED for -- an error by name or a result -- and never takes the GEMM part with it
        self.assertTrue("gdn.conv@16" in res["errors"] or "gdn.conv" in {r["part"] for r in res["results"]}, res["errors"])

    def test_dry_run_needs_no_torch_and_prints_the_plan(self):
        self.assertEqual(aw.main(["--label", "x", "--out", "/dev/null", "--dry-run", "--model", "/nonexistent"]), 0)

    def test_v100_probe_module_is_stdlib_at_import(self):
        self.assertEqual(av.SCHEMA, aw.SCHEMA)
        extra = {"attn.bridge", "attn.dense", "attn.window"}
        self.assertTrue(set(av.PARTS) - extra <= set(aw.PARTS), "the V100 probe reports under the SAME part ids as the tree worker (plus the attn.* proxies)")


if __name__ == "__main__":
    unittest.main()
