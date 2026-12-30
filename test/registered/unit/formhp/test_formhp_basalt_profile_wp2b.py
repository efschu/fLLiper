"""WP2b: Basalt header + profile parser (tools/formhp_basalt_profile.py), offline.

Real data: a recorded 64 KiB header and the recorded 196628-byte `profile` section of
jesdga/Qwen3.8-Flash-Next-Basalt Qwen3.8-FN-NVFP4.basalt (fixtures/, see PROVENANCE). The HTTP path is
tested against a loopback server that honours Range; nothing leaves the machine.
"""

import gzip
import hashlib
import http.server
import importlib.util
import json
import os
import struct
import sys
import threading

import pytest

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="stage-a-test-cpu")

HERE = os.path.dirname(os.path.abspath(__file__))
FIX = os.path.join(HERE, "fixtures")
TOOL = os.path.join(HERE, "..", "..", "..", "..", "tools", "formhp_basalt_profile.py")
_spec = importlib.util.spec_from_file_location("formhp_basalt_profile", os.path.normpath(TOOL))
B = importlib.util.module_from_spec(_spec)
sys.modules["formhp_basalt_profile"] = B
_spec.loader.exec_module(B)


def _gz(name):
    with gzip.open(os.path.join(FIX, name), "rb") as f:
        return f.read()


HDR = _gz("basalt_nvfp4_header_64k.bin.gz")
PROF = _gz("basalt_nvfp4_profile_section.bin.gz")


# ------------------------------------------------------------------ real header
def test_real_header_parses_and_lists_the_sections():
    assert len(HDR) == 64 << 10 and len(HDR) <= 64 * 1024
    h = B.parse_header(HDR)
    assert h.version == 1 and h.file_bytes == 130971045087
    names = [s.name for s in h.sections]
    assert len(names) == 18
    assert {"dense", "experts", "experts.layout", "profile", "meta", "mtp/dense", "vision/mmproj"} <= set(names)
    sec = h.find("profile")
    assert (sec.offset, sec.bytes) == (130040201216, 196628)
    assert sec.offset % (2 << 20) == 0
    assert all(s.offset % (2 << 20) == 0 for s in h.sections)


def test_real_profile_section_matches_header_sha_and_parses():
    h = B.parse_header(HDR)
    sec = h.find("profile")
    B.check_section_sha(sec, PROF)
    assert hashlib.sha256(PROF).hexdigest() == sec.sha256
    p = B.parse_profile(PROF, 48, 512)
    assert (p.n_layer, p.n_expert, len(p.pairs), p.slots) == (48, 512, 24576, 24576)
    # permutation of all pairs
    assert len(set(p.pairs)) == 48 * 512
    # the routed prefix / fill tail split Basalt's converter writes (rank_pairs): estimate sits at 17649
    assert p.n_routed == 17649
    tail = p.pairs[p.n_routed :]
    assert tail == tuple(sorted(tail, key=lambda le: (le[1], le[0])))  # expert-major fill order


def test_wrong_geometry_and_corruption_are_refused():
    with pytest.raises(B.BasaltError, match="expected"):
        B.parse_profile(PROF, 40, 512)
    with pytest.raises(B.BasaltError, match="bytes, expected"):
        B.parse_profile(PROF[:-4], 48, 512)
    bad = bytearray(PROF)
    bad[20:24] = bad[24:28]  # first pair := second pair -> a pair ranked twice
    with pytest.raises(B.BasaltError):
        B.parse_profile(bytes(bad))
    bad = bytearray(PROF)
    struct.pack_into("<i", bad, 20 + 4 * 24576, 5)  # rank table disagrees with the pair list
    with pytest.raises(B.BasaltError, match="rank table"):
        B.parse_profile(bytes(bad))
    with pytest.raises(B.BasaltError, match="sha256"):
        B.check_section_sha(B.parse_header(HDR).find("profile"), PROF[:100] + bytes([PROF[100] ^ 1]) + PROF[101:])
    with pytest.raises(B.BasaltError, match="magic"):
        B.parse_header(b"X" * (64 << 10))
    with pytest.raises(B.BasaltError, match="need"):
        B.parse_header(HDR[:100])
    bad = bytearray(HDR)
    struct.pack_into("<Q", bad, 64 + 64, 12345)  # misaligned first section offset
    with pytest.raises(B.BasaltError, match="misaligned"):
        B.parse_header(bytes(bad))
    bad = bytearray(HDR)
    struct.pack_into("<I", bad, 8, 2)
    with pytest.raises(B.BasaltError, match="version"):
        B.parse_header(bytes(bad))


# ------------------------------------------------------------------ heat contract
def test_heat_schema_on_real_data():
    p = B.parse_profile(PROF, 48, 512)
    heat = B.heat_from_profile(p)
    v = B.validate_heat(heat, 48, 512)
    assert sorted(v) == list(range(48)) and all(len(r) == 512 for r in v.values())
    assert list(heat) == [str(i) for i in range(48)]
    # order: heat strictly decreases with the global rank inside the routed prefix, tail ties at 0.0
    prev = 2.0
    for r, (l, e) in enumerate(p.pairs):
        h = v[l][e]
        if r < p.n_routed:
            assert 0.0 < h < prev or (r == 0 and h == 1.0)
            prev = h
        else:
            assert h == 0.0
    assert v[p.pairs[0][0]][p.pairs[0][1]] == 1.0
    # per layer: number of positive entries == routed pairs of that layer (288..437 on the real pack)
    counts = [sum(1 for x in v[l] if x > 0) for l in range(48)]
    assert min(counts) == 288 and max(counts) == 437 and sum(counts) == p.n_routed


def test_validate_heat_rejects_bad_files():
    ok = {"0": [0.0, 1.0], "1": [0.5, 0.25]}
    assert B.validate_heat(ok, 2, 2) == {0: [0.0, 1.0], 1: [0.5, 0.25]}
    for bad in [
        {}, [], {"0": [1.0], "2": [1.0]}, {"1": [1.0]}, {"0": [1.0], "1": [1.0, 2.0]}, {"0": []},
        {"0": [float("nan")]}, {"0": [-1.0]}, {"0": [True]}, {"0": ["x"]}, {"00": [1.0]}, {"a": [1.0]},
    ]:
        with pytest.raises(B.BasaltError):
            B.validate_heat(bad)
    with pytest.raises(B.BasaltError):
        B.validate_heat(ok, 3, 2)
    with pytest.raises(B.BasaltError):
        B.validate_heat(ok, 2, 3)


def test_estimate_routed_synthetic():
    # routed: (1,0) (0,3) ; fill tail expert-major: (0,0) (2,0) (1,1) ...
    pairs = [(1, 0), (0, 3), (0, 0), (2, 0), (1, 1), (0, 2)]
    # tail strictly increasing in (expert, layer) from index 2? (0,0)->(2,0)->(1,1)->(0,2) yes; (0,3)->(0,0) breaks
    assert B.estimate_routed(pairs) == 2
    assert B.estimate_routed([]) == 0
    assert B.estimate_routed([(0, 0)]) == 0


def _synthetic_profile(nl, ne, routed):
    """Build a profile section exactly like Basalt's build_profile/rank_pairs (model_sections.py)."""
    seen = set(routed)
    ranked = list(routed)
    for e in range(ne):
        for l in range(nl):
            if (l, e) not in seen:
                ranked.append((l, e))
    table = [[-1] * ne for _ in range(nl)]
    for slot, (l, e) in enumerate(ranked):
        table[l][e] = slot
    out = [struct.pack("<5I", 1, nl, ne, len(ranked), len(ranked))]
    out += [struct.pack("<HH", l, e) for l, e in ranked]
    out += [struct.pack("<%di" % ne, *row) for row in table]
    return b"".join(out), ranked


def test_synthetic_profile_roundtrip_and_cli_offline(tmp_path):
    routed = [(1, 2), (0, 0), (2, 3), (0, 3)]
    blob, ranked = _synthetic_profile(3, 4, routed)
    p = B.parse_profile(blob, 3, 4)
    assert list(p.pairs) == ranked and p.n_routed == 4
    heat = B.heat_from_profile(p)
    assert heat["1"][2] == 1.0 and heat["0"][0] == 0.75 and heat["2"][3] == 0.5 and heat["0"][3] == 0.25
    assert heat["0"][1] == 0.0 and heat["2"][0] == 0.0
    # a hand-made 18-section-style header around it, then the CLI on files
    offset = 2 << 20
    entry = struct.pack("<64sQQ32s16x", b"profile", offset, len(blob), hashlib.sha256(blob).digest())
    hdr = struct.pack("<8sIIQ40x", b"BASALTMF", 1, 1, offset + 2 * (1 << 20)) + entry
    hdr = hdr + b"\0" * ((64 << 10) - len(hdr))
    (tmp_path / "h.bin").write_bytes(hdr)
    (tmp_path / "p.bin").write_bytes(blob)
    out, meta = tmp_path / "heat.json", tmp_path / "meta.json"
    rc = B.main(["--header-file", str(tmp_path / "h.bin"), "--profile-file", str(tmp_path / "p.bin"),
                 "--layers", "3", "--experts", "4", "--out", str(out), "--meta-out", str(meta)])
    assert rc == 0
    loaded = B.load_heat_json(str(out), 3, 4)
    assert loaded[1][2] == 1.0
    assert set(json.loads(out.read_text())) == {"0", "1", "2"}  # plain: layers only, no metadata keys
    m = json.loads(meta.read_text())
    assert m["n_routed_estimate"] == 4 and m["schema"] == "formhp.heat/1" and m["profile_sha256"] == hashlib.sha256(blob).hexdigest()


def test_cli_offline_on_real_fixtures(tmp_path):
    out, meta = tmp_path / "heat.json", tmp_path / "meta.json"
    rc = B.main(["--header-file", os.path.join(FIX, "basalt_nvfp4_header_64k.bin.gz"),
                 "--profile-file", os.path.join(FIX, "basalt_nvfp4_profile_section.bin.gz"),
                 "--out", str(out), "--meta-out", str(meta)])
    assert rc == 0
    heat = B.load_heat_json(str(out), 48, 512)
    assert len(heat) == 48
    m = json.loads(meta.read_text())
    assert m["n_routed_estimate"] == 17649 and m["routed_per_layer_min_max"] == [288, 437]


# ------------------------------------------------------------------ HTTP range path (loopback only)
class _RangeHandler(http.server.BaseHTTPRequestHandler):
    blob = b""
    ignore_range = False
    redirect = True
    requests = []

    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path == "/pack" and self.redirect:
            self.send_response(302)
            self.send_header("Location", "/cdn")
            self.end_headers()
            return
        rng = self.headers.get("Range")
        type(self).requests.append((self.path, rng))
        if self.ignore_range or not rng:
            self.send_response(200)
            self.send_header("Content-Length", str(len(self.blob)))
            self.end_headers()
            self.wfile.write(self.blob)
            return
        a, b = rng.split("=")[1].split("-")
        a, b = int(a), int(b)
        data = self.blob[a : b + 1]
        self.send_response(206)
        self.send_header("Content-Range", f"bytes {a}-{a + len(data) - 1}/{len(self.blob)}")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def _fake_pack():
    blob, _ = _synthetic_profile(3, 4, [(1, 2), (0, 0)])
    off = 2 << 20
    entry = struct.pack("<64sQQ32s16x", b"profile", off, len(blob), hashlib.sha256(blob).digest())
    total = off + (2 << 20)
    hdr = struct.pack("<8sIIQ40x", b"BASALTMF", 1, 1, total) + entry
    hdr += b"\0" * ((64 << 10) - len(hdr))
    pack = bytearray(total)
    pack[: len(hdr)] = hdr
    pack[off : off + len(blob)] = blob
    return bytes(pack), blob


@pytest.fixture()
def server():
    pack, blob = _fake_pack()
    handler = type("H", (_RangeHandler,), {"blob": pack, "requests": [], "ignore_range": False, "redirect": True})
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield srv, handler, blob
    srv.shutdown()
    srv.server_close()


def test_http_range_reads_header_then_profile_only(server):
    srv, handler, blob = server
    url = f"http://127.0.0.1:{srv.server_address[1]}/pack"
    header, got, total = B.fetch_profile(url)
    assert got == blob and total == 4 << 20 == header.file_bytes
    ranges = [r for _, r in handler.requests]
    assert ranges == ["bytes=0-65535", f"bytes={2 << 20}-{(2 << 20) + len(blob) - 1}"]  # two reads, nothing else
    B.check_section_sha(header.find("profile"), got)


def test_http_server_ignoring_range_is_refused(server):
    srv, handler, _ = server
    handler.ignore_range = True
    with pytest.raises(B.BasaltError, match="206"):
        B.fetch_profile(f"http://127.0.0.1:{srv.server_address[1]}/pack")


def test_http_size_mismatch_and_refusals(server):
    srv, handler, _ = server
    url = f"http://127.0.0.1:{srv.server_address[1]}/pack"
    with pytest.raises(B.BasaltError, match="refusing"):
        B.range_read(url, 0, B.MAX_PROFILE_BYTES + 1)
    with pytest.raises(B.BasaltError, match="refusing"):
        B.range_read(url, 0, 0)
    # asking past the end yields fewer bytes than requested -> refused, never silently truncated
    with pytest.raises(B.BasaltError):
        B.range_read(url, (4 << 20) - 10, 100)
    with pytest.raises(B.BasaltError):
        B.range_read("http://127.0.0.1:1/none", 0, 10, timeout=2)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
