# SPDX-License-Identifier: Apache-2.0
"""What the container image holds beside this repository: every Python package of its environments and every Ubuntu package, with version, licence and the place of the licence text in the image.

    docker run --rm -i --network none --runtime runc --entrypoint /usr/bin/python3.12 <image> -I - < docker/list_packages.py > licenses/image-packages.txt

It takes what the packages say of themselves and starts nothing. A package can carry a library under another licence than its own: every licence text is searched for the LGPL and the MPL, and the
packages where one of them is named are listed once more. What the search finds has to be read by hand (it may be no more than a mention); NOTICE, section 7, has the outcome.

Before a release: once more, from the very image that is passed on. The Python packages are pinned, the Ubuntu packages are not, the next build may have others."""
import glob
import importlib.metadata as md
import os
import re
import subprocess

SITE = "lib/python3.12/site-packages"
PLACES = (("R", "/opt/venv/" + SITE, "for the RTX cards"), ("V", "/opt/flliper/v100/" + SITE, "for a Tesla V100"), ("P", "/opt/flliper/pictures", "the picture part"))
TEXT = re.compile(r"(^|/)(licen[cs]es?|copying|notice|eula)[^/]*$|/licen[cs]es/[^/]+$", re.I)


COPYLEFT = (("LGPL", re.compile(r"Lesser General Public|Library General Public|\bLGPL")), ("MPL", re.compile(r"Mozilla Public License|\bMPL[- ]?[12]")))


def licence(m) -> str:
    named = [c.split(" :: ")[-1] for c in m.get_all("Classifier") or () if c.startswith("License ::")]
    said = " ".join((m.get("License") or "").split())
    if len(said) > 60:                                                       # (some put the whole text there)
        said = "see its text"
    return m.get("License-Expression") or " / ".join(n for n in named if n != "OSI Approved") or said or "not named"


def python_packages():
    rows = {}
    for mark, path, _what in PLACES:
        for d in md.distributions(path=[path]):
            texts = sorted((str(f) for f in d.files or () if TEXT.search(str(f)) and not str(f).endswith((".py", ".pyc", ".h", ".hpp", ".xml"))), key=lambda f: (".dist-info/" not in f, f.count("/"), f))
            row = rows.setdefault((d.metadata["Name"].lower(), d.version, licence(d.metadata), tuple(texts)), [d.metadata["Name"], ""])
            row[1] += mark
    for (_low, version, lic, texts), (name, marks) in sorted(rows.items()):
        yield f"{name} {version}", marks, lic, (texts[0] + (f" and {len(texts) - 1} more" if len(texts) > 1 else "")) if texts else "none in the package"


def named_inside():
    """(package, "LGPL" or "MPL", where) of every licence text that names one of them, texts of packages inside packages too."""
    out = set()
    for _mark, path, _what in PLACES:
        for d in md.distributions(path=[path]):
            for f in sorted(str(f) for f in d.files or ()):
                if not re.search(r"licen[cs]e|copying|notice|third.?party", f, re.I) or f.endswith((".py", ".pyc", ".h", ".hpp", ".so", ".xml")) or not os.path.isfile(os.path.join(path, f)):
                    continue
                with open(os.path.join(path, f), errors="replace") as text:
                    text = " ".join(text.read().split())
                found = [k for k, p in COPYLEFT if p.search(text)]
                if len(found) == 2 and len(COPYLEFT[0][1].findall(text)) == text.count('"Secondary License" means'):
                    found.remove("LGPL")                                      # (the MPL-2.0 itself names it once)
                out |= {(f"{d.metadata['Name']} {d.version}", k, f) for k in found}
    return sorted(out, key=lambda r: (r[0].lower(), r[1], r[2]))


def ubuntu_packages():
    said = subprocess.run(["dpkg-query", "-W", "-f", "${Package}\t${Version}\n"], capture_output=True, text=True, check=True).stdout
    for line in said.splitlines():
        name, version = line.split("\t")
        path = f"/usr/share/doc/{name}/copyright"
        with open(path, errors="replace") as f:
            text = f.read()
        if text.lstrip().startswith("End User License Agreement") and "NVIDIA" in text[:400]:
            lic = "NVIDIA, End User License Agreement of the CUDA Toolkit"
        else:
            short = {re.split(r"\s+with\s|,|\s{2,}", x.strip())[0] for x in re.findall(r"^License:[ \t]*(\S.*)$", text, re.M)}
            short |= set(re.findall(r"/usr/share/common-licenses/([A-Za-z0-9.-]*[A-Za-z0-9])", text))
            short -= {"Permission", "Redistribution", "This", "none", "probably"}             # (the first word of a text that stands there instead of a name)
            lic = ", ".join(sorted((s for s in short if re.fullmatch(r"[A-Za-z0-9][\w.+/~-]*( and [\w.+-]+)?", s)), key=lambda s: (s.lower(), s))) or "see its text"
        yield f"{name} {version}", lic


def main():
    print(f"Written from the image of revision {os.environ.get('FLLIPER_REVISION', '(it names none)')}.\n")
    print("What the container image of fLLiper holds beside the repository, written by docker/list_packages.py from the image. Each package keeps its own licence; the names here are the ones the\npackage gives, "
          "its licence text counts. NOTICE, section 7, says more about some of them.\n")
    print("Python packages. The letters say where they are, the last column is the licence text below that folder:")
    for mark, path, what in PLACES:
        print(f"  {mark}  {path}  ({what})")
    rows = list(python_packages())
    a, c = max(len(r[0]) for r in rows), 60
    print()
    for name, marks, lic, text in rows:
        print(f"  {name:{a}}  {marks:3}  {lic:{c}}  {text}")
    print("\n\nPython packages with a licence text in which the LGPL or the MPL is named: for a part of them, or only in passing. NOTICE, section 7, says which it is.\n")
    for name, kind, file in named_inside():
        print(f"  {name:{a}}  {kind:4}  {file}")
    rows = list(ubuntu_packages())
    a = max(len(r[0]) for r in rows)
    print("\n\nUbuntu 24.04 packages, and the ones of NVIDIA's archive for it (cuda-*, libnv*). The licence text of <name> is /usr/share/doc/<name>/copyright, the common ones are in\n/usr/share/common-licenses. "
          "Ubuntu's sources, in these versions: apt-get source <name>=<version>\n")
    for name, lic in rows:
        print(f"  {name:{a}}  {lic}")
    print("\n\nWhole files of others outside these packages:\n")
    for path in ["/usr/local/bin/uv", *sorted(glob.glob("/opt/flliper/exl3-ext/*")), *sorted(p for p in glob.glob("/opt/flliper/ffmpeg/lib/*") if not os.path.islink(p)), "/opt/flliper/ffmpeg/LICENSE.txt"]:
        if os.path.exists(path):
            print(f"  {path}")


main()
