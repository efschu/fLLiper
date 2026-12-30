#!/usr/bin/env python3
"""Per-position acceptance curve (conditional p[j], like-for-like cap) from SPEC-ACCEPT-PROFILE log lines.

    tools/spec_accept_curve.py '/srv/flliper/docker-acceptance/nf-formb/evidence/boot_*_1026_*.D.log' --by seats,cold
    tools/spec_accept_curve.py <log>... --by prompt --cap 3      # accept as if the block were 4

CPU only. See python/flliper/srt/speculative/accept_curve.py for the definitions.
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "python"))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt.speculative.accept_curve import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
