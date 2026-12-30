"""The planner oracle reads the decode figures from the launcher's current (English) lines and from the older German
spelling alike: ``D-OWNERSHIP`` round line with ``miss time bs1 per rank`` / ``Cost per row`` / ``ids per step``, and
the ``D-OWNERSHIP WAVES`` fallback line.  Before this fix the parser only matched the German wording, so a live plan
left ``round_bs1_ms`` and ``wave_fallback`` empty."""

from flliper.srt.pdflip import propose_oracle as PO

ROUND_EN = ("T FRACTION-SOLVE D D-EIGENTUM (#239 S3f): --rank-moe-ratio 183,137,168 -> 180,140,168, KV token cut 0/3 (host 0), "
            "FR_D 1.0 at the edge -- miss time bs1 je Rang ['73.84', '73.84', '70.10'] ms (Form A ['57.35', '106.15', '90.00']), "
            "max 73.84 gegen 106.15; x1-Regel: ok; 12 candidates (ownership free in both directions), 3 bearable, "
            "3 budget solutions in 0.4 s; Cost per row 0.21 ms (measured), 48 ids per step, evenly distributed (named)")
ROUND_DE = ("T FRACTION-SOLVE D D-EIGENTUM (#239 S3f): --rank-moe-ratio 183,137,168 -> 180,140,168, ... Fehlgriff-Zeit "
            "bs1 je Rang ['73.84', '73.84', '70.10'] ms (Form A ['57.35', '106.15', '90.00']), ... Kosten je Zeile 0.21 ms "
            "(gemessen), 48 Ids je Schritt")
WAVES_EN = ("T FRACTION-SOLVE D D-OWNERSHIP WAVES (nfblock 1022): no cut form holds the Env waves 2 (40 candidates, 3 at the "
            "hard limits); X=2 is the launcher default, D runs the waves of its form -- Form A needs 6 (max over the ranks): "
            "newly searched with at most 6 waves -> 12 tragbar")
WAVES_EN_NONE = WAVES_EN.replace("-> 12 tragbar", "-> no viable shape (40 candidates, 3 at the hard limits)")


def test_the_english_round_line_is_read():
    f = PO.d_decode_figures([ROUND_EN])
    assert f["round_bs1_ms"] == [73.84, 73.84, 70.10]
    assert f["form_a_round_bs1_ms"] == [57.35, 106.15, 90.0]
    assert f["miss_cost"] is not None


def test_the_german_round_line_is_still_read():
    f = PO.d_decode_figures([ROUND_DE])
    assert f["round_bs1_ms"] == [73.84, 73.84, 70.10]


def test_the_english_wave_fallback_line_is_read():
    f = PO.d_decode_figures([WAVES_EN])
    assert f["wave_fallback"] == {"env_waves": 2, "form_a_waves": 6, "result": "12 tragbar"}
    g = PO.d_decode_figures([WAVES_EN_NONE])
    assert g["wave_fallback"]["result"] == "no viable shape"
