# SPDX-License-Identifier: Apache-2.0
"""formhp-d2d-1029: the D2D micro-bench script (scripts/formhp/formhp_d2d_bench.py) without a GPU.

Pinned: the PCIe physics (Gen4 x16 raw 31.5 GB/s, posted payload at MPS 256, the 70-% verdict and the slower-than-host verdict), the card
resolution by NVML name + PCI bus (never by index; any other inventory refused), the sysfs / lspci parsers, the host-route join of the two
legs, and the ping-pong kernel compiles for sm_120 and sm_86 (triton.compile from the arguments its launcher passes, in a subprocess
without the interpreter). The measurement itself runs only in a GPU window.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys

import pytest

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
SCRIPT = os.path.join(REPO, "scripts", "formhp", "formhp_d2d_bench.py")


def _mod():
    spec = importlib.util.spec_from_file_location("formhp_d2d_bench", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_physics_gen4_x16_and_verdicts():
    m = _mod()
    raw = m.link_rate_gbs(16.0, 16)
    assert raw == pytest.approx(31.51, abs=0.01)
    assert m.link_rate_gbs(8.0, 16) == pytest.approx(15.75, abs=0.01)
    assert m.link_rate_gbs(5.0, 16) == pytest.approx(8.0)
    posted = m.posted_rate_gbs(raw, 256)
    assert posted == pytest.approx(raw * 256 / 280)
    c = m.path_ceiling([{"gts": 16.0, "width": 16}, {"gts": 32.0, "width": 16}], None)
    assert c["raw_gbs"] == pytest.approx(31.51, abs=0.01) and c["mps_assumed"] and c["posted_gbs"] == pytest.approx(28.81, abs=0.01)
    ceil = c["posted_gbs"]
    assert m.verdict(3.7, ceil, 2_768_240) == "UNTER70"
    assert m.verdict(21.0, ceil, 2_768_240) == "ok"
    assert m.verdict(0.5, ceil, 64) == "ok"  # small sizes are latency, no bandwidth verdict
    assert m.verdict(8.0, ceil, 64 << 20, host_gbs=10.3) == "UNTER70,LANGSAMER_ALS_HOST"


def test_cards_by_name_and_bus_never_by_index():
    m = _mod()
    rows = [(0, "U-a", "NVIDIA GeForce RTX 3080", "00000000:19:00.0"), (1, "U-b", "NVIDIA GeForce RTX 5090", "00000000:15:00.0"),
            (2, "U-c", "NVIDIA GeForce RTX 3080", "00000000:18:00.0")]
    cards = m.resolve_cards(rows)
    assert [c[1] for c in cards] == ["U-b", "U-c", "U-a"]
    assert m.norm_bdf("00000000:15:00.0") == "0000:15:00.0"
    with pytest.raises(SystemExit):
        m.resolve_cards(rows[:2])


def test_parsers(tmp_path):
    """The ceiling comes from what the link TRAINS to (min of the card's and its upstream bridge's MAX), never from the idle current
    value: the 12:32 run read 2.5 GT/s (ASPM, card clocked down) and priced a false 3.66 GB/s ceiling."""
    m = _mod()
    bridge = tmp_path / "pci0000:00" / "0000:13:10.0"
    d = bridge / "0000:15:00.0"
    d.mkdir(parents=True)
    for k, v in {"current_link_speed": "2.5 GT/s PCIe", "current_link_width": "16", "max_link_speed": "32.0 GT/s PCIe",
                 "max_link_width": "16"}.items():
        (d / k).write_text(v + "\n")
    for k, v in {"current_link_speed": "2.5 GT/s PCIe", "current_link_width": "16", "max_link_speed": "16.0 GT/s PCIe",
                 "max_link_width": "16"}.items():
        (bridge / k).write_text(v + "\n")
    root = tmp_path / "devices"
    root.mkdir()
    (root / "0000:15:00.0").symlink_to(d)
    link = m.sysfs_link("0000:15:00.0", root=str(root))
    assert link["gts"] == 16.0 and link["width"] == 16 and link["idle_gts"] == 2.5 and link["bridge"] == "0000:13:10.0"
    assert m.path_ceiling([link, link], None)["posted_gbs"] == pytest.approx(28.81, abs=0.01)
    assert m.load_link("0000:15:00.0", root=str(root)) == "2.5 GT/s x16"
    (d / "max_link_speed").write_text("8.0 GT/s PCIe\n")  # a card that trains lower than its bridge: the card bounds it
    assert m.sysfs_link("0000:15:00.0", root=str(root))["gts"] == 8.0
    txt = "DevCap: MaxPayload 256 bytes\n\t\tDevCtl:\tCorrErr- \n\t\t\tRlxdOrd+ ExtTag+\n\t\t\tMaxPayload 256 bytes, MaxReadReq 512 bytes\n"
    assert m.parse_devctl(txt) == (256, 512)
    assert m.parse_devctl("Capabilities: <access denied>") == (None, None)


def test_host_legs_join_into_one_route_row():
    m = _mod()
    rows = [{"arm": "_host_leg", "src": 0, "dst": 1, "bytes": 1000, "leg": "d2h", "us_med": 10.0},
            {"arm": "_host_leg", "src": 0, "dst": 1, "bytes": 1000, "leg": "h2d", "us_med": 15.0},
            {"arm": "_host_leg", "src": 1, "dst": 0, "bytes": 1000, "leg": "d2h", "us_med": 9.0},
            {"arm": "ce_write", "src": 0, "dst": 1, "bytes": 1000, "us_med": 1.0, "gbs": 1.0}]
    out = m.join_host_legs(rows)
    host = [r for r in out if r["arm"] == "host"]
    assert len(host) == 1 and host[0]["us_med"] == 25.0 and host[0]["gbs"] == pytest.approx(0.04)
    assert any(r["arm"] == "ce_write" for r in out) and not any(r["arm"] == "_host_leg" for r in out)


_CODE = r"""
import importlib.util, sys, torch
sys.path.insert(0, %r)
from flliper.test import triton_compile_check as tcc
spec = importlib.util.spec_from_file_location("formhp_d2d_bench", %r)
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
i32 = lambda n: torch.zeros(n, dtype=torch.int32)
with tcc.capture(m, "_pp_kernel") as rec:
    for init in (True, False):
        for n in (16, 1024, 16384):
            m.launch_pingpong(i32(1), i32(1), i32(n), i32(n), torch.zeros(5, dtype=torch.int64), n, 2000, int(5e8), init)
assert len(rec) == 6, len(rec)
res = tcc.compile_all(rec, cc=120) + tcc.compile_all(rec, cc=86)
bad = [r for r in res if r[1]]
print("COMPILED", len(res), "BAD", bad)
sys.exit(1 if bad or not res else 0)
"""


def test_pingpong_kernel_compiles_for_sm120_and_sm86():
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    env.pop("TRITON_INTERPRET", None)
    p = subprocess.run([sys.executable, "-c", _CODE % (os.path.join(REPO, "python"), SCRIPT)], env=env, capture_output=True, text=True,
                       timeout=900)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-3000:]
    assert "COMPILED" in p.stdout and "BAD []" in p.stdout


RUN_SH = os.path.join(REPO, "scripts", "formhp", "formhp_d2d_bench_run.sh")


def test_run_wrapper_carries_the_barlink_container_pieces(tmp_path):
    """The wrapper (print mode: nothing runs) refuses on a running server / compute process / missing holder, runs the dry run first and
    the measurement under timeout -s KILL 660 in a throwaway container with the server container's barlink flags, kills only the
    container it named, and writes JSON + log to the given directory."""
    assert subprocess.run(["bash", "-n", RUN_SH]).returncode == 0
    env = dict(os.environ, D2D_RUN_PRINT="1", D2D_OUT=str(tmp_path), D2D_SRC=REPO)
    p = subprocess.run(["bash", RUN_SH], env=env, capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stdout + p.stderr
    out = p.stdout
    remotes = [l for l in out.splitlines() if l.startswith("REMOTE: ")]
    pre = out.split("== dry run")[0]
    assert "flliper-nf-formb" in pre and "--query-compute-apps" in pre and "/dev/dmabuf_holder" in pre and "REFUSED" in pre
    assert "PeerMappingOverride" in pre and "nvidia-open-595/$d" in pre
    dry = [l for l in remotes if "--dry-run" in l]
    run = [l for l in remotes if "--timeout-s 600" in l]
    assert len(dry) == 1 and len(run) == 1 and out.index(dry[0]) < out.index(run[0])
    for line in dry + run:
        for flag in ("docker run --name formhp-d2d-bench", "--rm", "--gpus all", "--security-opt apparmor=unconfined", "--cap-add SYS_ADMIN",
                     "--ulimit memlock=-1:-1", "--device /dev/dmabuf_holder", "-v /sys/devices:/sys/devices ",
                     "-v /srv/rootfs/opt/nvidia-open-595:/opt/nvidia-open-595:ro",
                     "-e FLLIPER_BARLINK_BAR1_NV_SOURCE=/opt/nvidia-open-595",
                     f"-v /srv/rootfs{REPO}:/src:ro", "flliper:0.1.0-formb191-cu130",
                     "scripts/formhp/formhp_d2d_bench.py"):
            assert flag in line, (flag, line)
        name = line.split("--name ")[1].split()[0]
        assert f"docker kill {name} " in line  # only the container this run named
    assert run[0].startswith("REMOTE: timeout -s KILL 660 ") and "--out /out/d2d_bench_" in run[0]
    assert f"-v /srv/rootfs{tmp_path}:/out" in run[0]
    assert any(f.name.endswith(".log") for f in tmp_path.iterdir())


def test_barlink_preconditions_name_the_missing_driver_tree(tmp_path, monkeypatch):
    """The 12:32 failure, caught before any child starts: without the open-kernel-module headers the dma-buf export cannot be built."""
    m = _mod()
    monkeypatch.setenv("FLLIPER_BARLINK_BAR1_NV_SOURCE", str(tmp_path / "missing"))
    pre = m.barlink_preconditions()
    assert pre["nv_source"].startswith("FEHLT") and "nvidia-open-595" in pre["nv_source"]
    tree = tmp_path / "tree"
    from flliper.srt.distributed.device_communicators import barlink_bar1_ext as ext

    for sub in ext.NV_INCLUDES:
        (tree / sub).mkdir(parents=True)
    (tree / ext.NV_INCLUDES[1] / "nvos.h").write_text("")
    monkeypatch.setenv("FLLIPER_BARLINK_BAR1_NV_SOURCE", str(tree))
    assert m.barlink_preconditions()["nv_source"].startswith("ok ")


def test_half_rtt_excludes_round_one():
    m = _mod()
    assert m.pp_half_rtt_us(2_000_000, 2001) == 0.5  # 2000 timed rounds of 1 us round trip
    assert m.pp_half_rtt_us(0, 1) is None and m.pp_half_rtt_us(0, 0) is None
