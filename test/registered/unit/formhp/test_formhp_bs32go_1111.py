"""formhp-bs32go-1111: the NF Form B profile derives the host's decode graph ladder from ONE source (formhp_rows.seat_ladder), never a dense ``seq``.

Why (the next image starts with 32 seats): the profile patch of formhp-sitze16-1110 (review A4)
was written but never committed, so ``tools/profiles/profconv/nf-nvfp4-b.env`` at 88efc95360 still passed ``--cuda-graph-bs-decode 1 2 ... N`` (dense). With NF_FORMB_SEATS=32 that is
32 host rungs (24 above 8, each a pausable big-pool tag) instead of the designed 15, and a different V100/3080 ladder (every captured bs adds a host window bs x 8).
The profile is evaluated INSIDE the container (entrypoint ``source``), so the ladder comes from the image tree's formhp_rows.py by path (stdlib only).
"""
import importlib.util
import os
import re
import subprocess
import tempfile
import textwrap
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "../../../.."))
PROFILE = os.path.join(ROOT, "tools/profiles/profconv/nf-nvfp4-b.env")
ROWS = os.path.join(ROOT, "python/flliper/srt/formhp_rows.py")


def _rows():
    spec = importlib.util.spec_from_file_location("formhp_rows_bypath_t", ROWS)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _profile_src():
    with open(PROFILE) as f:
        return f.read()


def _ladder_func_src():
    src = _profile_src()
    m = re.search(r"^_fb_seat_ladder\(\) \{.*?^\}\n", src, re.S | re.M)
    assert m, "the profile has no _fb_seat_ladder function (formhp-sitze16-1110 A4 patch not applied)"
    return m.group(0)


def _run_ladder(tree, seats):
    """Run ONLY the profile's ladder function against ``tree`` (the image tree stand-in); returns (rc, stdout)."""
    script = (
        "set -u\n"
        f"FLLIPER_TREE={tree!r}\n"
        "_fb_rows_py=${NF_FORMB_ROWS_PY:-${FLLIPER_TREE:-${HTSGLANG_TREE:-/opt/flliper/src-nf}}/python/flliper/srt/formhp_rows.py}\n"
        + _ladder_func_src()
        + f"_fb_seat_ladder {int(seats)}\n"
    )
    env = {k: v for k, v in os.environ.items() if k != "NF_FORMB_ROWS_PY"}
    p = subprocess.run(["bash", "-c", script], capture_output=True, text=True, env=env)
    return p.returncode, p.stdout.strip()


class TestProfileLadder(unittest.TestCase):
    def test_1_profile_uses_the_function_not_a_dense_seq_in_the_main_branch(self):
        src = _profile_src()
        self.assertIn("_fb_seat_ladder", src)
        # the LONGCTX branch must not build the list any more
        m = re.search(r'if \[ "\$NF_FORMB_LONGCTX" = 1 \]; then\n(.*?)\nfi\n', src, re.S)
        self.assertIsNotNone(m)
        self.assertNotIn("seq -s", m.group(1), "the 1M branch still builds a dense `seq` ladder")
        # the only `seq` left is the named legacy fall-back for an image without seat_ladder
        for ln in src.splitlines():
            if "_fb_seat_list=$(seq" in ln:
                self.assertIn("WARN seat_ladder not in this image", ln)

    def test_2_ladder_equals_formhp_rows_for_6_8_16_32_seats(self):
        rows = _rows()
        for n in (6, 8, 16, 24, 32):
            rc, out = _run_ladder(ROOT, n)
            self.assertEqual(rc, 0, (n, out))
            self.assertEqual(out.split(), [str(b) for b in rows.seat_ladder(n)], n)

    def test_3_32_seats_are_15_rungs_not_32(self):
        rc, out = _run_ladder(ROOT, 32)
        self.assertEqual(rc, 0)
        self.assertEqual(len(out.split()), 15)
        self.assertEqual(out.split()[-1], "32")

    def test_4_an_older_image_without_seat_ladder_gets_exit_3_for_the_legacy_ladder(self):
        with tempfile.TemporaryDirectory() as td:
            d = os.path.join(td, "python/flliper/srt")
            os.makedirs(d)
            with open(os.path.join(d, "formhp_rows.py"), "w") as f:
                f.write("SEAT_LADDER = (1, 2)\n")   # no seat_ladder()
            rc, _ = _run_ladder(td, 16)
            self.assertEqual(rc, 3)
        # and the profile maps exit 3 to a WARN + the dense list (not an abort)
        self.assertRegex(_profile_src(), r"3\) echo \"nf-nvfp4-b: WARN seat_ladder not in this image, legacy ladder")

    def test_5_a_missing_formhp_rows_aborts_the_profile(self):
        with tempfile.TemporaryDirectory() as td:
            rc, _ = _run_ladder(td, 8)
            self.assertEqual(rc, 2)
        self.assertRegex(_profile_src(), r"cannot derive the seat ladder: .* is missing or unreadable \(a broken image\)")

    def test_6_the_image_tree_default_is_the_in_container_path(self):
        # the profile is sourced inside the container where /srv/flliper is not mounted
        self.assertIn("/opt/flliper/src-nf", _profile_src())
        self.assertIn("NF_FORMB_ROWS_PY", _profile_src())

    def test_7_the_profile_still_passes_bash_n(self):
        p = subprocess.run(["bash", "-n", PROFILE], capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr)

    def test_8_max_running_requests_and_d_bs_still_follow_the_seat_count(self):
        src = textwrap.dedent(_profile_src())
        self.assertIn('--max-running-requests $_fb_seats ', src)
        self.assertIn('--cuda-graph-bs-decode $_fb_seat_list ', src)
        self.assertIn('--d-bs ]; then _fb_a=$_fb_seats', src)


if __name__ == "__main__":
    unittest.main()
