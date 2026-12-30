"""the exportable VMM handle -- reader AND writer.

The union arena (500c984795, METALL-BEWIESEN on the 5090) shares a
weight image between the phase processes. So far it only reached its
own arena (1,50 GiB), because `tms_csrc/utils.h` creates each allocation WITHOUT
`requestedHandleTypes` -- then `cuMemExportToShareableHandle`
cannot succeed on it (understand_prior-art.md Sec.5).

The tests bind BOTH sides of the seam: the C++ reader and the env writer
in the launcher. This exact crosscheck was missing twice today.
"""
import pathlib

_ROOT = pathlib.Path(__file__).resolve().parents[2] / "python" / "flliper"
_UTILS_ROH = (_ROOT / "srt/pdflip/tms_csrc/utils.h").read_text()
_LAUNCHER_ROH = (_ROOT / "srt/pdflip/launcher.py").read_text()


def _strip_comments(text: str, marker: str) -> str:
    """Only the CODE. The first version of these tests found every term in
    the EXPLANATORY TEXT and stayed green, while the code did something else -- on
    the same day for the second time (see test_repack_adoption_0922)."""
    return "\n".join(
        z for z in text.split("\n") if not z.lstrip().startswith(marker)
    )


_UTILS = _strip_comments(_UTILS_ROH, "//")
_LAUNCHER = _strip_comments(_LAUNCHER_ROH, "#")

ENV = "FLLIPER_PDFLIP_VMM_EXPORTABLE"


def test_reader_exists():
    assert ENV in _UTILS
    assert "CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR" in _UTILS


def test_writer_exists():
    # The class that occurred ten times today: a reader that nobody serves.
    assert f'xchg_env["{ENV}"]' in _LAUNCHER


def test_env_goes_to_both_groups():
    # xchg_env reaches P and D. If it were in env_p or env_d, the
    # Create owner exportable and have the peer not import it anyway.
    i = _LAUNCHER.index(f'xchg_env["{ENV}"]')
    assert "xchg_env" in _LAUNCHER[i - 200 : i]


def test_default_aus():
    # Without the env the function must be byte-identical to before.
    i = _UTILS.index(ENV)
    block = _UTILS[i : i + 400]
    assert "[0] == '1'" in block, "the Env is not checked against '1'"


def test_refused_export_does_not_kill_the_boot():
    # A feature that cannot be switched on must not be a feature,
    # that does not boot.
    i = _UTILS.index(ENV)
    block = _UTILS[i : i + 1200]
    assert "CUDA_SUCCESS" in block and "falling back" in block
    # and the fallback takes the OLD prop, not the exportable
    assert "cuMemCreate(alloc_handle, size, &prop, 0)" in block
