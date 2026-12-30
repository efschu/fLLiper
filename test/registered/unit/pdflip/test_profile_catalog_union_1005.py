"""Profile editor: ONE catalog over two code trees (27B and NF line) and the os.environ harvest (order 27B line, 05.10.).

The release image carries two code states side by side; the editor catalog came from exactly one tree, switches of the other line were missing.

Pinned:
  * ``build_union_catalog``: each entry names ``trees`` (in which trees it stands); a name only in the second tree is ``["nf"]``, not lost.
  * ``abweichung`` appears exactly when the default or description differ between the trees, and then names each tree.
  * ``source.tree`` says to which tree file:line belongs.
  * The os.environ harvest (``environ_constants``): ``*ENV*`` constant + read site (os.environ.get, Alias.get with the constant, os.getenv, os.environ[...]),
    default only where the call names it literally; a name from ``environ.py`` is not listed twice; a name that only stands in docstring/comment
    or as a never-used constant is NOT a consumer; ``dict.get("FLLIPER_X")`` on a foreign dict does not count.
  * ``build_catalog`` without ``srt_dir`` stays what it was (no os.environ entries).
  * The command line requires both trees together.
"""

import importlib.util
import os
import sys
import tempfile
import textwrap
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
PY = os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", "python"))
PDFLIP = os.path.join(PY, "flliper", "srt", "pdflip")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


PC = _load("t_pc_union", os.path.join(PDFLIP, "profile_catalog.py"))


def _w(root, rel, text):
    path = os.path.join(root, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(textwrap.dedent(text))


def _tree(base, label, environ_lines, flags=(), extra_files=None):
    """A minimal ``<base>/<label>/python`` tree: environ.py, launcher.py (``add_argument``), extra files under srt/."""
    py = os.path.join(base, label, "python")
    srt = os.path.join(py, "flliper", "srt")
    _w(srt, "environ.py", "class Envs:\n" + "".join("    %s\n" % ln for ln in environ_lines))
    _w(srt, "pdflip/launcher.py", "def parser(ap):\n" + "".join("    ap.add_argument(%r, help=%r)\n" % f for f in flags) + "    return ap\n")
    for rel, text in (extra_files or {}).items():
        _w(srt, rel, text)
    return py


class Harvest(unittest.TestCase):
    def test_constant_and_reads(self):
        with tempfile.TemporaryDirectory() as d:
            py = _tree(d, "a", ["FLLIPER_DECLARED = EnvBool(False)  # in environ.py"], extra_files={"pdflip/m.py": '''
                import os
                # carries the clock over a settle
                CARRY_ENV = "FLLIPER_CARRY"
                ALIAS_ENV = "FLLIPER_ALIAS"
                GETENV_ENV = "FLLIPER_VIA_GETENV"
                SUB_ENV = "FLLIPER_VIA_SUB"
                UNUSED_ENV = "FLLIPER_NEVER_USED"
                DECL_ENV = "FLLIPER_DECLARED"

                def f(env=None):
                    env = os.environ if env is None else env
                    a = os.environ.get(CARRY_ENV, "1")
                    b = env.get(ALIAS_ENV, "0")
                    c = os.getenv(GETENV_ENV)
                    d = os.environ[SUB_ENV]
                    e = os.environ.get("FLLIPER_LITERAL", "x")
                    other = {}
                    g = other.get("FLLIPER_NOT_AN_ENV", 1)
                    h = env.get(DECL_ENV)
                    """FLLIPER_ONLY_IN_A_DOCSTRING"""
                    # FLLIPER_ONLY_IN_A_COMMENT
                '''})
            got = PC.environ_constants(os.path.join(py, "flliper", "srt"))
        self.assertEqual(got["FLLIPER_CARRY"]["default"], '"1"')
        self.assertEqual(got["FLLIPER_CARRY"]["comment"], "carries the clock over a settle")
        self.assertEqual(got["FLLIPER_CARRY"]["file"], "pdflip/m.py")
        self.assertEqual(got["FLLIPER_ALIAS"]["default"], '"0"')
        self.assertIn("FLLIPER_VIA_GETENV", got)
        self.assertIn("FLLIPER_VIA_SUB", got)
        self.assertEqual(got["FLLIPER_LITERAL"]["default"], '"x"')
        for not_a_consumer in ("FLLIPER_NEVER_USED", "FLLIPER_NOT_AN_ENV", "FLLIPER_ONLY_IN_A_DOCSTRING", "FLLIPER_ONLY_IN_A_COMMENT"):
            self.assertNotIn(not_a_consumer, got)

    def test_declared_name_is_not_listed_twice_and_single_tree_is_unchanged(self):
        with tempfile.TemporaryDirectory() as d:
            py = _tree(d, "a", ["FLLIPER_DECLARED = EnvBool(False)  # in environ.py"],
                       extra_files={"pdflip/m.py": 'import os\nDECL_ENV = "FLLIPER_DECLARED"\nx = os.environ.get(DECL_ENV)\ny = os.environ.get("FLLIPER_EXTRA", "7")\n'})
            launcher, environ, sargs = PC.find_tree_files(py)
            plain = PC.build_catalog(launcher, environ, {}, "t", sargs, edges_root=PY)
            withsrt = PC.build_catalog(launcher, environ, {}, "t", sargs, edges_root=PY, srt_dir=os.path.join(py, "flliper", "srt"))
        self.assertNotIn("FLLIPER_EXTRA", plain["entries"])
        self.assertEqual(withsrt["entries"]["FLLIPER_EXTRA"]["source"]["kind"], "os.environ")
        self.assertEqual(withsrt["entries"]["FLLIPER_DECLARED"]["source"]["kind"], "environ")


class Union(unittest.TestCase):
    def _build(self, d, a_env, b_env, a_flags=(), b_flags=()):
        a = _tree(d, "a", a_env, a_flags)
        b = _tree(d, "b", b_env, b_flags)
        return PC.build_union_catalog([("27b", a), ("nf", b)], {}, {"27b": "r27", "nf": "rnf"}, edges_root=PY)

    def test_origin_per_entry_and_stats(self):
        with tempfile.TemporaryDirectory() as d:
            cat = self._build(d, ["FLLIPER_ONLY_A = EnvBool(False)", "FLLIPER_BOTH = EnvInt(1)"], ["FLLIPER_BOTH = EnvInt(1)", "FLLIPER_ONLY_B = EnvBool(True)"])
        e = cat["entries"]
        self.assertEqual((e["FLLIPER_ONLY_A"]["trees"], e["FLLIPER_ONLY_B"]["trees"], e["FLLIPER_BOTH"]["trees"]), (["27b"], ["nf"], ["27b", "nf"]))
        self.assertEqual(cat["stats"]["trees"]["nur_27b"], 1)
        self.assertEqual((cat["stats"]["trees"]["nur_nf"], cat["stats"]["trees"]["beide"]), (1, 1))
        self.assertEqual(e["FLLIPER_ONLY_B"]["source"]["tree"], "nf")
        self.assertEqual(cat["trees"]["nf"]["rev"], "rnf")

    def test_deviation_only_when_the_trees_disagree(self):
        with tempfile.TemporaryDirectory() as d:
            cat = self._build(d, ["FLLIPER_SAME = EnvBool(False)  # same", "FLLIPER_DEF = EnvBool(False)", "FLLIPER_HELP = EnvInt(1)  # one"],
                              ["FLLIPER_SAME = EnvBool(False)  # same", "FLLIPER_DEF = EnvBool(True)", "FLLIPER_HELP = EnvInt(1)  # other"])
        e = cat["entries"]
        self.assertNotIn("abweichung", e["FLLIPER_SAME"])
        self.assertEqual({k: v["default"] for k, v in e["FLLIPER_DEF"]["abweichung"].items()}, {"27b": "False", "nf": "True"})
        self.assertEqual({k: v["help"] for k, v in e["FLLIPER_HELP"]["abweichung"].items()}, {"27b": "one", "nf": "other"})
        self.assertEqual(cat["stats"]["trees"]["abweichung"], 2)

    def test_flag_only_in_the_second_tree_is_kept(self):
        with tempfile.TemporaryDirectory() as d:
            cat = self._build(d, [], [], a_flags=[("--both", "h")], b_flags=[("--both", "h"), ("--nf-only", "nf flag")])
        self.assertEqual(cat["entries"]["--nf-only"]["trees"], ["nf"])
        self.assertEqual(cat["entries"]["--both"]["trees"], ["27b", "nf"])

    def test_edge_anchors_are_checked_in_every_tree_and_trees_marks_the_other_lines_code(self):
        """Two lines (NF catalog 07.10.): the catalog names, per tree, whether all edge anchors resolve (``kanten.beleg_aufloesung_baeume``).  An edge with
        ``trees: [27b]`` is in the NF tree ``other_line`` (no problem, file and anchor never searched there), an edge WITHOUT ``trees`` with a missing anchor
        remains a problem of this tree -- ``trees`` is the only way out, never a silent skip."""
        import json
        with tempfile.TemporaryDirectory() as d:
            a = _tree(d, "a", [], [("--x", "hx"), ("--y", "hy"), ("--dualonly", "hd")])
            b = _tree(d, "b", [], [("--x", "hx"), ("--y", "hy")])
            mk = lambda i, von, nach, anchor, **kw: dict({"id": i, "von": von, "nach": nach, "rel": "requires", "calc": "text", "value": None, "satz": "s",
                                                         "evidence": {"file": "python/flliper/srt/pdflip/launcher.py", "zeile": 2, "anchor": anchor}}, **kw)
            edges = {"schema": PC.EDGES_SCHEMA, "kanten": [mk("K1", "--x", "--y", "add_argument('--x'"),
                                                           mk("K2", "--dualonly", "--x", "add_argument('--dualonly'", trees=["27b"]),
                                                           mk("K3", "--y", "--x", "add_argument('--dualonly'")]}
            ep = os.path.join(d, "edges.json")
            with open(ep, "w", encoding="utf-8") as fh:
                json.dump(edges, fh)
            cat = PC.build_union_catalog([("27b", a), ("nf", b)], {}, {"27b": "r27", "nf": "rnf"}, edges_path=ep)
        per = cat["kanten"]["beleg_aufloesung_baeume"]
        self.assertEqual(per["27b"]["problem"], [])
        self.assertEqual(per["nf"]["problem"], ["K3"])                                   # K3: no baeume, anchor missing in the NF tree
        self.assertEqual(per["nf"]["status"], {"eindeutig": 1, "other_line": 1, "veraltet": 1})
        dep = {x["edge"]: x for e in cat["entries"].values() for x in e["depends"]}
        self.assertEqual(dep["K2"]["trees"], ["27b"])
        self.assertNotIn("trees", dep["K1"])
        self.assertEqual(dep["K1"]["evidence"]["aufloesung"], "eindeutig")                    # the shown line is the FIRST tree's (27b)

    def test_output_carries_no_build_path(self):
        """Reproducible build (wish 27B line 05.10.): the same source state yields the same file, regardless of which directory the trees lie in.
        A tree path in the output (``trees.<tree>.python_dir``) made it differ from machine to machine."""
        import json
        with tempfile.TemporaryDirectory() as d:
            cat = self._build(d, ["FLLIPER_A = EnvBool(False)"], ["FLLIPER_A = EnvBool(False)"])
            text = json.dumps(cat, default=str)
            self.assertNotIn(d, text)
        self.assertEqual(sorted(cat["trees"]["27b"]), ["entries", "rev"])

    def test_cli_wants_both_trees(self):
        with self.assertRaises(SystemExit):
            PC.main(["--tree-27b", "/nonexistent"])


REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
#: rename_rigdash.py lies in the tree (docker/pdflip-release/), the renaming kit likewise (tools/release/, F0-A 07.10.);
#: RENAME_RIGDASH or RELEASE_KIT_TOOLS overwrite the paths


if __name__ == "__main__":
    unittest.main()
