"""nemochonk-422b-1223: a partner on a far slower link pays for its copies in the prefill split (nacht21: the x2 V100 held every other card up)."""
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np

from flliper.srt.layers.moe import formhp_pfbal as PB
from flliper.srt.layers.moe import formhp_peer_cold as PC


def _tab(h2d):
    t = np.zeros((5, PC.N_ST))
    t[:, PC.ST_N], t[:, PC.ST_CONV], t[:, PC.ST_CET], t[:, PC.ST_RES], t[:, PC.ST_STALL] = 5, 0.01, 1e-5, 1e-4, 0.4
    t[:, PC.ST_H2D] = h2d
    return t


def test_only_the_far_slower_link_pays_for_the_whole_copy(monkeypatch):
    b = PB.PfBal(cuda=False) if hasattr(PB, "PfBal") else next(v for v in vars(PB).values() if isinstance(v, type) and hasattr(v, "terms"))(cuda=False)
    fast = b.terms(_tab([0.5, 1.5, 1.5, 1.5, 1.5]), 2747, None).per_expert
    got = b.terms(_tab([0.5, 1.48, 1.5, 2.79, 5.14]), 2747, None).per_expert
    assert got[:4] == fast[:4] and abs(got[4] - 5.14) < 1e-6                        # the copy's own time, the expert's computing runs beside it (the stall inside it is not paid twice)
    monkeypatch.setenv(PB.COPY_HIDES_ENV, "0")
    old = b.terms(_tab([0.5, 1.48, 1.5, 2.79, 5.14]), 2747, None).per_expert
    assert old[:4] == fast[:4] and abs(old[4] - fast[4] - (5.14 - 0.4)) < 1e-6      # .. one behind the other, as it was
    monkeypatch.delenv(PB.COPY_HIDES_ENV)
    n = _tab([0.5, 1.48, 1.5, 2.79, 5.14])
    n[1:, PC.ST_N] = 0                                                              # nothing measured yet: the seeds price every partner as before
    m = b.terms(n, 2747, None).per_expert
    assert m[4] == m[3]
