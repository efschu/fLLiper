# SPDX-License-Identifier: Apache-2.0
"""formhp-einecode dma-buf export on the 580 driver (13.11.2026, boot LA6, V100 ranks TP3/TP4): "barlink-bar1 dma-buf export: NV_ESC_CHECK_VERSION_STR: Invalid argument".

Cause (Datei:Zeile): the C++ extension of ``barlink_bar1_ext.py`` (``bar1_export_dmabuf``, :2252 before the fix) reads the driver version from /proc/driver/nvidia/version -- which, inside the
nvv_c.sh namespace, is the 580 module's file (``/proc/driver/nvidia_v`` bind-mounted, nvv_c.sh) -- and looked for the words "for x86_64". The 595 OPEN module says
"NVIDIA UNIX Open Kernel Module for x86_64  595.58.03 ..."; the 580 module says "NVIDIA UNIX x86_64 Kernel Module  580.196.07  Wed Oct  7 ..." (``ssh host cat /proc/driver/nvidia_v/version``):
no "for x86_64", ``versionString`` stayed empty, the RM answered EINVAL. Fixed by taking the first token that starts with a digit and holds a dot. The parser lives in the C++ text between two markers; this
test compiles exactly that text with g++ and feeds it both lines.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from flliper.srt.distributed.device_communicators import barlink_bar1_ext as ext  # noqa: E402

L595 = "NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  595.58.03  Release Build  (root@host)  Wed Nov  4 09:26:47 AM CET 2026\n"
L580 = "NVRM version: NVIDIA UNIX x86_64 Kernel Module  580.196.07  Wed Oct  7 19:57:28 UTC 2026\n"


def _parser_source():
    m = re.search(r"// BEGIN nvParseDriverVersion.*?// END nvParseDriverVersion", ext._DMABUF_SRC, re.S)
    assert m, "the parser markers are gone"
    return m.group(0)


@pytest.mark.skipif(shutil.which("g++") is None, reason="no g++")
def test_the_extracted_parser_reads_the_595_and_the_580_line(tmp_path):
    prog = tmp_path / "t.cpp"
    prog.write_text('#include <cstring>\n#include <cstdio>\n#include <cstddef>\n' + _parser_source() + r'''
int main() {
    const char *cases[] = {"%s", "%s", "NVRM version: nothing here\n", "", "NVRM 7 version 12.5.1 x\n"};
    for (const char *c : cases) {
        char out[64];
        bool ok = nvParseDriverVersion(c, out, sizeof(out));
        std::printf("%%d|%%s\n", ok ? 1 : 0, out);
    }
    char tiny[4];
    std::printf("%%d\n", nvParseDriverVersion("a 580.196.07\n", tiny, sizeof(tiny)) ? 1 : 0);
    return 0;
}
''' % (L595.replace("\n", "\\n"), L580.replace("\n", "\\n")))
    exe = tmp_path / "t"
    subprocess.run(["g++", "-O1", "-o", str(exe), str(prog)], check=True, capture_output=True, timeout=120)
    out = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30, check=True).stdout.split("\n")
    assert out[:5] == ["1|595.58.03", "1|580.196.07", "0|", "0|", "1|12.5.1"], out
    assert out[5] == "0", "a version longer than the buffer is refused, never truncated into a wrong string"


def test_the_handshake_uses_the_parser_and_names_an_unreadable_version():
    s = ext._DMABUF_SRC
    assert "nvParseDriverVersion(buf, ver, sizeof(ver))" in s and 'std::strstr(buf, "for x86_64")' not in s
    assert "no driver version in /proc/driver/nvidia/version" in s, "an unreadable file is a named failure, not an empty string sent to the RM"
    assert s.index("// BEGIN nvParseDriverVersion") < s.index("static int nvIoctl") < s.index("bar1_export_dmabuf(")


def test_the_two_real_lines_are_the_ones_of_the_rig():
    # the strings the test feeds are the verbatim first lines read on the host 13.11. (cat /proc/driver/nvidia/version and /proc/driver/nvidia_v/version)
    assert "Open Kernel Module for x86_64  595.58.03" in L595 and "x86_64 Kernel Module  580.196.07" in L580 and "for x86_64" not in L580
