"""V100 plan section 12: the prepared profiles (docker/flliper/profiles_vorbereitet) give BOTH forms from one set
(V100_FORM=tp4 default without the 5090 seat card, tp5 with it), stay status 'vorbereitet', pin no ratio/cut (the launcher
solves them) and refuse an unknown form.  Sources the bash profiles in a subprocess; NO GPU.  Run on the remote desk."""

import os
import subprocess
import unittest

TREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
DIR = os.path.join(TREE, "docker", "flliper", "profiles_vorbereitet")
PINNED = ("--pp-stage-ratio", "--pp-attn-stage-ratio", "--rank-tp-ratio", "--rank-kv-ratio", "--user-reserve-mib")


def _source(profile, form):
    script = ('set -e; V100_FORM=%s; source "%s" >/dev/null 2>&1; '
              'printf "%%s\\n" "$PROFILE_NAME" "$PROFILE_CARD_COUNT" "$PROFILE_INVENTORY" "$PROFILE_STATUS" "$V100_NODES"; '
              'printf "ARG:%%s\\n" "${PROFILE_ARGS[@]}"') % (form, os.path.join(DIR, profile))
    out = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=60)
    return out


class Profiles(unittest.TestCase):
    def test_both_forms(self):
        for prof, base in (("27b-int4ar-v100.env", "27b-int4ar-v100"), ("nf-int4-v100.env", "nf-int4-v100")):
            for form, n, inv in (("tp4", "4", "RTX3080,RTX3080,TeslaV100,TeslaV100"),
                                 ("tp5", "5", "RTX5090,RTX3080,RTX3080,TeslaV100,TeslaV100")):
                r = _source(prof, form)
                self.assertEqual(r.returncode, 0, r.stderr)
                lines = r.stdout.splitlines()
                self.assertEqual(lines[0], "%s-%s" % (base, form))
                self.assertEqual(lines[1], n)
                self.assertEqual(lines[2], inv)
                self.assertEqual(lines[3], "vorbereitet")
                self.assertEqual(lines[4], "node0=%d node1=2" % (int(n) - 2))
                args = [x[4:] for x in lines if x.startswith("ARG:")]
                self.assertTrue(args, prof)
                for p in PINNED:
                    self.assertFalse(any(a == p or a.startswith(p + "=") for a in args), (prof, form, p))

    def test_default_is_tp4_without_seat_card(self):
        r = subprocess.run(["bash", "-c", 'unset V100_FORM; source "%s" >/dev/null 2>&1; echo "$PROFILE_INVENTORY"'
                            % os.path.join(DIR, "27b-int4ar-v100.env")], capture_output=True, text=True, timeout=60)
        self.assertEqual(r.stdout.strip(), "RTX3080,RTX3080,TeslaV100,TeslaV100")

    def test_unknown_form_refused(self):
        r = _source("27b-int4ar-v100.env", "tp6")
        self.assertNotEqual(r.returncode, 0)

    def test_no_nvfp4_or_fp8_v100_profile(self):
        names = os.listdir(DIR)
        self.assertFalse([n for n in names if "nvfp4" in n or "fp8" in n])


if __name__ == "__main__":
    unittest.main()
