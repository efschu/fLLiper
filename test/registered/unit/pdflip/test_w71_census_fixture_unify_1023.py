"""UNIFY 23.10. (W71 fixture): the exchange residency census the NF / 27B release profiles name by image path is shipped
in the tree (``docker/flliper/profile_data``) and resolved before the rig's own copies, so a dry run of a release profile
is hermetic (the W71 "census file ... does not exist" reds on a box without /srv/flliper). ``/opt/flliper/profiles/``
resolves like ``/srv/flliper/profiles/`` (read fallback for the renamed product directory)."""

import importlib.util
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PDFLIP = os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", "python", "flliper", "srt", "pdflip"))
spec = importlib.util.spec_from_file_location("t_po_w71_1023", os.path.join(PDFLIP, "propose_oracle.py"))
PO = importlib.util.module_from_spec(spec)
spec.loader.exec_module(PO)

CENSUS = ("xchg_census_fnFL2_graph.json", "xchg_census_weg2xsn246_27198a2711.json")


def test_the_tree_ships_the_census_files():
    d = PO.tree_profile_data_dir()
    assert d is not None and d.endswith(os.path.join("docker", "flliper", "profile_data"))
    for name in CENSUS:
        with open(os.path.join(d, name), encoding="utf-8") as fh:
            assert "cards" in json.load(fh), name


def test_the_tree_dirs_come_before_the_rig_dirs():
    dirs = PO.default_asset_dirs()
    assert PO.tree_profile_data_dir() in dirs
    assert dirs.index(PO.tree_profile_data_dir()) < dirs.index(PO.DEFAULT_ASSET_DIRS[0])


def test_both_image_prefixes_resolve_to_the_tree_file():
    d = PO.tree_profile_data_dir()
    for prefix in ("/srv/flliper/profiles/nf/", "/opt/flliper/profiles/nf/"):
        path, found = PO.resolve_image_path("--pdflip-xchg-census=" + prefix + CENSUS[0], (d,))
        assert found and path == "--pdflip-xchg-census=" + os.path.join(d, CENSUS[0]), prefix


def test_box_state_is_not_shipped():
    """The rates of a card TYPE are in the tree (card_library.json); what is kept by a card's UUID belongs to one machine."""
    d = PO.tree_profile_data_dir()
    asked = "/srv/flliper/profiles/nf/card_library.json.by-uuid.json"
    path, found = PO.resolve_image_path(asked, (d,))
    assert not found and path == asked
    assert "GPU-" not in open(os.path.join(d, "card_library.json"), encoding="utf-8").read()
