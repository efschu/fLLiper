"""PROFIL-EDITOR S4c (item 1433): the edge catalog -- each edge points at something that exists, and has an Evidence.

Pinned:
  * ``kantenkatalog_1004.json`` exists, is schema ``flliper.kanten/1``, and each edge has
    a unique id, vocabulary-valued ``rel``/``calc``, a non-trivial sentence, and an Evidence
    (file:line:anchor) with an existing name on both sides.
  * Names exist in the catalog: curated, launcher parser, ServerArgs, ``environ.py``, or
    the registry's rejection code (as in the S1 curated test).
  * ``value`` (value range): if it is present on a flag with ``choices``, the value must be in it.
  * Evidence resolution (item 2013): the anchor text is searched for in the file (``PC.resolve_edge_evidence_items``); the stored
    line is only a hint. Breaks only on a missing/ambiguous anchor, not on shifted lines. External evidence (absolute paths, e.g. docker/entrypoint.sh) is only checked
    when the file is present -- on machines without a Docker tree the test stays green.
  * Coverage does not drop: minimum number of edges and minimum coverage of the curated core values.
  * ``open_edges.txt``: each edge listed there also points at existing names (no
    invented value in the open stock).
"""

import importlib.util
import json
import os
import re
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
PY = os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", "python"))
PDFLIP = os.path.join(PY, "flliper", "srt", "pdflip")
SRT = os.path.join(PY, "flliper", "srt")
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
KAT = os.path.join(PDFLIP, "kantenkatalog_1004.json")
OFFEN = os.path.join(PDFLIP, "open_edges.txt")

RELS = {"trades", "requires", "excludes", "derived_from", "scales_with"}
CALCS = {"text", "S4"}


#: line probe (module exists, never a sha or a branch name): the Dual form (dual_green.py, dual_d_kv_stage.py ...) is a 27B-line feature
DUAL_LINE = os.path.isfile(os.path.join(PDFLIP, "dual_green.py"))
#: edge endpoints the code of the NF line does not carry (measured 07.10. on 2e68b3f94b: K123 names the Dual ENV, the NF tree has no
#: ``dual_d_kv_stage``): the edge catalog is shared by both lines, so these edges are catalog text without a code behind them on the NF line
ABSENT_ON_NF_LINE = frozenset(("FLLIPER_PDFLIP_DUAL_D_LIVE_YIELD_WAIT_S",))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


PC = _load("t_kanten_catalog", os.path.join(PDFLIP, "profile_catalog.py"))
CU = _load("t_kanten_curated", os.path.join(PDFLIP, "profile_catalog_curated.py"))
RF = _load("t_kanten_refusals", os.path.join(PDFLIP, "refusals.py"))


class Basis:
    @classmethod
    def setUpClass(cls):
        cls.flags = PC.launcher_flags(os.path.join(PDFLIP, "launcher.py"))
        cls.server = PC.server_args_flags(os.path.join(SRT, "server_args.py"))
        cls.envs = PC.environ_fields(os.path.join(SRT, "environ.py"))
        cls.codes = {r.code for r in RF.REGISTER}
        cls.names = set(cls.flags) | set(cls.server) | set(cls.envs) | set(CU.CURATED) | set(cls.codes)
        with open(KAT, encoding="utf-8") as fh:
            cls.cat = json.load(fh)
        cls.kanten = cls.cat["kanten"]

    @classmethod
    def _resolve(cls, file):
        return file if os.path.isabs(file) else os.path.join(REPO_ROOT, file)


class CatalogForm(Basis, unittest.TestCase):
    def test_schema_and_vocabulary(self):
        self.assertEqual(self.cat["schema"], "flliper.kanten/1")
        self.assertEqual(set(self.cat["rel_vokabular"]), RELS)
        self.assertEqual(set(self.cat["calc_vokabular"]), CALCS)
        ids = [k["id"] for k in self.kanten]
        self.assertEqual(len(ids), len(set(ids)))
        for k in self.kanten:
            self.assertIn(k["rel"], RELS, k["id"])
            self.assertIn(k["calc"], CALCS, k["id"])
            self.assertTrue(len(k["satz"]) >= 20 and " " in k["satz"], k["id"])
            self.assertNotEqual(k["von"], k["nach"], k["id"])
            b = k["evidence"]
            self.assertIsInstance(b["zeile"], int)
            self.assertGreaterEqual(b["zeile"], 1)
            self.assertTrue(b["anchor"], k["id"])
            self.assertTrue(b["file"], k["id"])

    def test_every_name_exists_in_the_catalog(self):
        """Names exist: curated, Parser, ServerArgs, environ.py or Registercode."""
        bad = [(k["id"], n) for k in self.kanten for n in (k["von"], k["nach"]) if n not in self.names]
        if DUAL_LINE:
            self.assertEqual(bad, [])
        else:       # NF line: exactly the named endpoints (a new miss is a defect, a stale entry would hide one)
            self.assertEqual(sorted({n for _i, n in bad}), sorted(ABSENT_ON_NF_LINE))

    def test_value_is_within_the_flag_choices(self):
        """Value range: a 'value' must belong to the choices of the flag (if known)."""
        for k in self.kanten:
            w = k.get("value")
            if w is None:
                continue
            entry = self.flags.get(k["von"]) or self.server.get(k["von"])
            if entry and entry.get("choices"):
                self.assertIn(w, entry["choices"], k["id"])


class Evidence(Basis, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.files = {}
        cls.skipped_external = []

    def _lines(self, path):
        if path not in self.files:
            if not os.path.isfile(path):
                self.files[path] = None
                return None
            with open(path, encoding="utf-8") as fh:
                self.files[path] = fh.readlines()
        return self.files[path]

    def test_every_edge_has_a_readable_anchor(self):
        """The ANKER-TEXT is the evidence (order 2013): it must appear in the file and resolve unambiguously.

        A merely shifted line number no longer breaks the test; only a missing (``veraltet``), a
        not resolvable ambiguous (``mehrdeutig``) anchor, or a missing repo file (``datei_fehlt``) breaks it."""
        # Two lines (07.10.): an edge with ``baeume: ["27b"]`` documents code only the 27B line carries (the Dual form) and is ``andere_linie``
        # on the NF tree; every other edge must resolve in THIS tree (the same file holds for both lines).
        res = PC.resolve_edge_evidence_items(self.kanten, REPO_ROOT, "27b" if DUAL_LINE else "nf")
        self.assertEqual(set(res), {k["id"] for k in self.kanten})
        problems = {i: (r["status"], r["file"], r["treffer"]) for i, r in res.items() if r["status"] in PC.ANCHOR_PROBLEM}
        self.assertEqual(problems, {})
        for i, r in res.items():
            if r["status"] == "extern_fehlt":
                self.skipped_external.append(i)
            elif r["status"] in PC.ANCHOR_FOREIGN:
                self.assertFalse(DUAL_LINE, i)                            # the 27B tree checks every edge
                self.assertEqual(next(k for k in self.kanten if k["id"] == i).get("trees"), ["27b"], i)
            else:
                self.assertIn(r["status"], PC.ANCHOR_OK, i)
                self.assertIsInstance(r["zeile"], int, i)

    def test_repo_evidence_items_are_all_verified(self):
        """Repo-internal evidence must never be skipped."""
        internal = [k["id"] for k in self.kanten
                    if not os.path.isabs(k["evidence"]["file"]) and k["id"] in self.skipped_external]
        self.assertEqual(internal, [])


class Coverage(Basis, unittest.TestCase):
    def test_minimum_edge_count(self):
        self.assertGreaterEqual(len(self.kanten), 40)

    def test_coverage_of_the_curated_core(self):
        """Coverage of the core values: share of curated names that occur in >=1 edge."""
        touched = {n for k in self.kanten for n in (k["von"], k["nach"]) if n in CU.CURATED}
        coverage = len(touched) / len(CU.CURATED)
        print(f"1433 KANTENKATALOG: {len(self.kanten)} Kanten, Coverage {len(touched)}/{len(CU.CURATED)} "
              f"Kuraten-Kernwerte ({coverage:.0%})")
        self.assertGreaterEqual(coverage, 0.5)


# AP-G (planner workflow 06.10.): the values that the Catalog newly curates explains (text from argparse help= / environ.py comment),
# and the edges K62ff on it. The pin counts the edges: whoever adds or removes an edge raises it deliberately.
APG_NAMES = (
    "--rank-role", "--rank-kv-ratio", "--dcp-size", "--uneven-dcp", "--uneven-dcp-weighted", "FLLIPER_UNEVEN_TOKEN_VECTOR",
    "--rank-vocab-ratio", "--speculative-draft-placement", "--draft-kv-on-p", "--d-only", "--profile-inventory",
    "--dual-layout", "--dual-share", "--dual-p-overhead-mib", "--dual-d-prefill-tokens", "--dual-p-duty", "--dual-p-sm-pct",
    "--dual-priority", "--dual-d-min-rate-tps", "--dual-p-min-share", "--dual-share-actuators", "--dual-green-ladder",
    "--dual-d-capture-prio", "--dual-p-mps-low-prio", "--dual-p-sleep", "--dual-unified-kv", "--dual-p-kv-max-tokens",
    "--dual-d-kv-max-tokens", "--dual-mps",
)
APG_PAIRS = (
    # C8 D-Seite: --rank-tp-ratio <-> --rank-kv-ratio / --dcp-size / --rank-role, Form A x DCP
    ("--rank-kv-ratio", "--rank-tp-ratio"), ("--rank-kv-ratio", "--dcp-size"),
    ("--dcp-size", "--rank-tp-ratio"), ("--rank-tp-ratio", "--dcp-size"), ("--rank-role", "--rank-tp-ratio"),
    ("--rank-tp-ratio", "--rank-role"), ("--dcp-size", "--rank-role"), ("--rank-role", "--dcp-size"),
    ("--uneven-dcp", "--rank-kv-ratio"), ("--uneven-dcp-weighted", "--rank-kv-ratio"),
    # Draft: placement <-> draft-KV on P <-> host budget
    ("--draft-kv-on-p", "--speculative-draft-placement"), ("--speculative-draft-placement", "--draft-kv-on-p"),
    ("--draft-kv-on-p", "--host-ledger-deviation"), ("--rank-role", "--speculative-draft-placement"),
    # Dual: --dual-share implies --dual-layout, forces resident and idle tp, refuses --pdflip-d-adopt on
    ("--dual-share", "--dual-layout"), ("--flip-weights", "--dual-layout"), ("--idle-layout", "--dual-layout"),
    ("--dual-layout", "--pdflip-d-adopt"),
)
# rel of the mandatory pairs where it is a danger direction (review fix 1/2, 06.10.): a forced value is a derivation, NOT an exclusion;
# only a real raise is schliesst_aus; --rank-kv-ratio never touches the weight split, so there is NO skaliert_mit edge tp-ratio -> kv-ratio.
APG_REL = {
    ("--dual-share", "--dual-layout"): "requires", ("--flip-weights", "--dual-layout"): "derived_from",
    ("--idle-layout", "--dual-layout"): "derived_from", ("--dual-layout", "--pdflip-d-adopt"): "excludes",
    ("--rank-kv-ratio", "--rank-tp-ratio"): "requires",
    # review fix round 3: the code sets these values itself / the env wins, no raise -> abgeleitet_von (von = the forced/overruled flag, as K44)
    ("--tp-prefill-max-tokens", "--dual-d-prefill-tokens"): "derived_from", ("--x-ceiling-tokens", "--dual-d-prefill-tokens"): "derived_from",
    ("--d-short-drain-tokens", "--dual-d-prefill-tokens"): "derived_from", ("--rank-kv-ratio", "FLLIPER_UNEVEN_TOKEN_VECTOR"): "derived_from",
}


class TaskG(Basis, unittest.TestCase):
    def test_edge_count_is_pinned(self):
        self.assertEqual(len(self.kanten), 144)                         # 61 + 47 (K62-K108, AP-G; fix round 1 dropped 2 wrongly typed edges) + 8 (K109-K116, AP-H1: Dual-ENV table) + 15 (K117-K131, Catalog rebuild 07.10.: watchdog envs, D-COMPACT, AUX-SPILL, --x-mode/--x-curves) + 3 (K132-K134, VISION-WEIGHTS AP4 09.10.: --pdflip-vision-place weights requires transient / excludes VISION_ASYNC / kvtail+auto excluded with --dual-layout) + 1 (K135, F0-H round 2: W3 host-leaf spill requires the anchor pool; numbered K132 there, moved behind the vision edges when the lines' edge files were joined, F0-H round 3) + 1 (K136, X-SUM-PRICE 10.10.: DECODE_COLLECT_PREFILL_BUSY requires/scales with DECODE_COLLECT_WINDOW_S; K135 in the old NF chain, K136 here because the W3 edge holds K135) + 2 (K137-K138, RC4: Prio-Lanes L1 lane envs; K136/K137 in the old NF chain) + 1 (K139, RC5: FLLIPER_PDFLIP_PRIO_AS_AGE requires FLLIPER_PDFLIP_LANES, trees nf; K138 in the old NF chain, h16m) + 3 (K140-K142, oldfam port 23.10.: H88-E --moe-act-int8 / FLLIPER_MOE_ACT_INT8 requires --quantization, H88-F --moe-act-int8 scales with --hicache-storage-backend (L3 identity); K132-K134 in the old NF chain) + 2 (K143-K144, oldfam port 23.10.: NF-GGUF G5 --load-format gguf requires --tokenizer-path / --pdflip-vision off; K138-K139 in the old NF chain)
        self.assertEqual([k["id"] for k in self.kanten], ["K%02d" % i for i in range(1, 145)])

    def test_apg_values_are_curated_and_explained_from_the_source(self):
        for n in APG_NAMES:
            self.assertIn(n, CU.CURATED, n)
            c = CU.CURATED[n]
            self.assertGreater(len(c["text"]), 40, n)
            self.assertTrue(c.get("satz_quelle"), n)                    # where the sentence comes from (help= / environ comment)
            # edges of the new values live ONLY in the edge catalog (with evidence): no unproven curated edge is added
            if n != "--draft-kv-on-p":
                self.assertEqual(c["depends"], [], n)

    def test_apg_edges_exist_and_each_one_is_new(self):
        have = {(k["von"], k["nach"]) for k in self.kanten}
        for pair in APG_PAIRS:
            self.assertIn(pair, have, pair)
        pairs = [(k["von"], k["nach"]) for k in self.kanten]
        self.assertEqual(len(pairs), len(set(pairs)))                   # the loader keys edges by (von, nach): a duplicate would be lost silently

    def test_apg_pair_rels_are_pinned(self):
        by = {(k["von"], k["nach"]): k for k in self.kanten}
        for pair, rel in APG_REL.items():
            self.assertEqual(by[pair]["rel"], rel, pair)
        # a forced-and-logged value is never an exclusion: the 'resident' edge names the forced value
        self.assertEqual(by[("--flip-weights", "--dual-layout")]["value"], "resident")
        # the weight split is never affected by --rank-kv-ratio (server_args.py help): no coupling edge in either direction but 'braucht'
        self.assertNotIn(("--rank-tp-ratio", "--rank-kv-ratio"), by)
        # dual-layout may never be 'schliesst_aus' against a flag it merely forces
        self.assertNotIn(("--dual-layout", "--flip-weights"), by)
        self.assertNotIn(("--dual-layout", "--idle-layout"), by)

    def test_every_apg_edge_has_a_repo_anchor_in_a_source_file(self):
        for k in self.kanten[61:]:
            self.assertFalse(os.path.isabs(k["evidence"]["file"]), k["id"])
            self.assertTrue(k["evidence"]["file"].startswith("python/flliper/srt/"), k["id"])


class Open(Basis, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        with open(OFFEN, encoding="utf-8") as fh:
            cls.text = fh.read()

    def test_open_lists_unproven_edges_with_existing_names(self):
        names = re.findall(r"^(\d+)\. (.*?) -> (.*?) \(", self.text, re.M)
        self.assertGreaterEqual(len(names), 8)
        for num, a, b in names:
            self.assertIn(a, self.names, f"offen {num}: {a}")
            self.assertIn(b, self.names, f"offen {num}: {b}")


if __name__ == "__main__":
    unittest.main()
