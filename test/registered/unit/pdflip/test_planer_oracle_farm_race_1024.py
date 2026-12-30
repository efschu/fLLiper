"""The oracle's stand-in checkpoint (``propose_oracle.materialize_checkpoint``) under concurrent callers (24.10.).

Gate c1be34f429 (xdist, 24 workers) showed ``test_planer_h88e_moe_act_int8_1007 TestDryRun`` red with ``W14
PdFlipXchgWidestLayerUnreadable ... /tmp/planer_oracle_models/<name>/model-00008-of-00014.safetensors ...
FileNotFoundError``.  The stand-in is not short of that shard (it carries every header of the real index); the farm path is
FIXED, every worker rebuilt the SAME directory with ``rmtree`` + in-place rebuild, and one worker deleted the files another
worker's launcher was reading.  Contract: whatever a reader finds under the farm path is a COMPLETE stub, always.
"""

from __future__ import annotations

import json
import os
import struct
import tempfile
import threading
import unittest

import pytest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

try:
    from flliper.srt.pdflip import propose_oracle as O
except Exception as exc:  # pragma: no cover
    pytest.skip(f"pdflip oracle unavailable: {exc}", allow_module_level=True)

NAME = "Tiny-Model-race-test"
N_SHARDS = 14


def _make_checkpoint(root: str) -> str:
    src = os.path.join(root, "src", NAME)
    os.makedirs(src)
    with open(os.path.join(src, "config.json"), "w") as fh:
        json.dump({"model_type": "tiny"}, fh)
    wm = {}
    for i in range(1, N_SHARDS + 1):
        fn = "model-%05d-of-%05d.safetensors" % (i, N_SHARDS)
        meta = {"w.%d" % i: {"dtype": "U8", "shape": [64], "data_offsets": [0, 64]}}
        hdr = json.dumps(meta).encode()
        with open(os.path.join(src, fn), "wb") as fh:
            fh.write(struct.pack("<Q", len(hdr)) + hdr + b"\0" * 64)
        wm["w.%d" % i] = fn
    with open(os.path.join(src, "model.safetensors.index.json"), "w") as fh:
        json.dump({"metadata": {"total_size": 64 * N_SHARDS}, "weight_map": wm}, fh)
    snap = os.path.join(root, "snap")
    O.snapshot_checkpoint(src, snap)
    return snap


def _complete(dest: str, snap: str) -> str:
    """'' when ``dest`` is a complete stub of ``snap``, else what is wrong."""
    m = O.read_snapshot_manifest(snap)
    for e in m["files"]:
        p = os.path.join(dest, e["name"])
        try:
            if os.path.getsize(p) != int(e["size"]):
                return "size of %s" % e["name"]
            if e["kind"] == "header":
                with open(p, "rb") as fh:
                    (n,) = struct.unpack("<Q", fh.read(8))
                    json.loads(fh.read(n))
        except (OSError, ValueError, struct.error) as exc:
            return "%s: %s: %s" % (e["name"], type(exc).__name__, exc)
    return ""


class TestMaterializeConcurrent(unittest.TestCase):
    def test_a_reader_never_sees_an_incomplete_stub_while_workers_rebuild_it(self):
        with tempfile.TemporaryDirectory() as root:
            snap = _make_checkpoint(root)
            farm = os.path.join(root, "farm")
            dest = O.materialize_checkpoint(snap, farm)
            self.assertEqual(_complete(dest, snap), "")
            stop = threading.Event()
            bad = []

            def builder():
                for _ in range(60):
                    O.materialize_checkpoint(snap, farm)

            def reader():
                while not stop.is_set():
                    why = _complete(dest, snap)
                    if why:
                        bad.append(why)
                        return

            readers = [threading.Thread(target=reader) for _ in range(3)]
            builders = [threading.Thread(target=builder) for _ in range(4)]
            for t in readers + builders:
                t.start()
            for t in builders:
                t.join()
            stop.set()
            for t in readers:
                t.join()
            self.assertEqual(bad, [])
            self.assertEqual(_complete(dest, snap), "")

    def test_no_build_leftovers_in_the_farm(self):
        with tempfile.TemporaryDirectory() as root:
            snap = _make_checkpoint(root)
            farm = os.path.join(root, "farm")
            ts = [threading.Thread(target=O.materialize_checkpoint, args=(snap, farm)) for _ in range(6)]
            for t in ts:
                t.start()
            for t in ts:
                t.join()
            self.assertEqual(os.listdir(farm), [NAME])

    def test_a_stale_stub_of_the_same_name_is_replaced(self):
        with tempfile.TemporaryDirectory() as root:
            snap = _make_checkpoint(root)
            farm = os.path.join(root, "farm")
            dest = O.materialize_checkpoint(snap, farm)
            os.remove(os.path.join(dest, "model-00008-of-00014.safetensors"))      # the partial stub of the old form
            self.assertNotEqual(_complete(dest, snap), "")
            O.materialize_checkpoint(snap, farm)
            self.assertEqual(_complete(dest, snap), "")
            self.assertEqual(os.listdir(farm), [NAME])

    def test_the_stub_carries_every_shard_header_of_the_index(self):
        with tempfile.TemporaryDirectory() as root:
            snap = _make_checkpoint(root)
            dest = O.materialize_checkpoint(snap, os.path.join(root, "farm"))
            with open(os.path.join(dest, "model.safetensors.index.json")) as fh:
                shards = sorted(set(json.load(fh)["weight_map"].values()))
            self.assertEqual(len(shards), N_SHARDS)
            for fn in shards:
                self.assertEqual(_complete(dest, snap), "")
                self.assertTrue(os.path.isfile(os.path.join(dest, fn)), fn)


if __name__ == "__main__":
    unittest.main()
