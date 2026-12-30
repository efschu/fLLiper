# SPDX-License-Identifier: Apache-2.0
"""Loading an image model: a weight file that cannot be read is named and stays where it is, as does the file its link points to. What keeps it from being opened may be gone at the next start.

The loader's file runs here by itself: importing ``flliper.multimodal_gen`` as a whole takes the packages of the image models."""
from __future__ import annotations

import errno
import importlib.util
import logging
import os
import pathlib
import sys
import types

import pytest
import torch
from safetensors.torch import save_file

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

FILE = pathlib.Path(__file__).resolve().parents[4] / "python/flliper/multimodal_gen/runtime/loader/weight_utils.py"
P = "flliper.multimodal_gen"


@pytest.fixture
def loader():
    said = {P: dict(envs=types.SimpleNamespace(FLLIPER_USE_RUNAI_MODEL_STREAMER=False)), f"{P}.runtime.distributed": dict(get_local_torch_device=lambda: "cpu"),
            f"{P}.runtime.loader.weight_load_plan": dict(WeightLoadPlan=object), f"{P}.runtime.utils.logging_utils": dict(init_logger=logging.getLogger)}
    before = {name: sys.modules.get(name) for name in said}
    for name, has in said.items():
        sys.modules[name] = types.ModuleType(name)
        vars(sys.modules[name]).update(has)
    try:
        spec = importlib.util.spec_from_file_location("weight_utils_of_the_image_models", FILE)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        yield module
    finally:
        for name, m in before.items():
            sys.modules.pop(name) if m is None else sys.modules.update({name: m})


def _whole(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({f"w{value}": torch.full((4,), float(value))}, str(path))
    return str(path)


def _load(loader, files):
    return {name: float(w[0]) for name, w in loader.safetensors_weights_iterator(files)}


def _all(top):
    return {str(p.relative_to(top)): (os.readlink(p) if p.is_symlink() else None, p.read_bytes() if p.is_file() else None) for p in sorted(top.rglob("*"))}


def _refused(loader, files, names):
    with pytest.raises(RuntimeError) as e:
        _load(loader, files)
    assert "Nothing was removed" in str(e.value) and all(n in str(e.value) for n in names)


def test_whole_files_are_loaded(loader, tmp_path):
    assert _load(loader, [_whole(tmp_path / "a.safetensors", 1), _whole(tmp_path / "b.safetensors", 2)]) == {"w1": 1.0, "w2": 2.0}


def test_a_broken_file_stays_and_is_named(loader, tmp_path):
    files = [_whole(tmp_path / "a.safetensors", 1), str(tmp_path / "b.safetensors")]
    (tmp_path / "b.safetensors").write_bytes(b"half of a downl")
    (tmp_path / "somebody elses.txt").write_text("mine")
    before = _all(tmp_path)
    for _ in range(2):
        _refused(loader, files, files[1:])
        assert _all(tmp_path) == before


def test_a_link_and_the_file_behind_it_stay(loader, tmp_path):
    """As the Hugging Face cache keeps them, where other models' folders may point to the same file."""
    blob, link, gone = tmp_path / "blobs/0123", tmp_path / "snapshots/1/a.safetensors", tmp_path / "snapshots/1/b.safetensors"
    blob.parent.mkdir()
    blob.write_bytes(b"half of a downl")
    link.parent.mkdir(parents=True)
    link.symlink_to("../../blobs/0123")
    gone.symlink_to("../../blobs/4567")                           # its disk is not mounted
    before = _all(tmp_path)
    _refused(loader, [str(link), str(gone)], [str(link), str(gone)])
    assert _all(tmp_path) == before


def test_a_whole_file_that_cannot_be_opened_just_now_loads_at_the_next_start(loader, tmp_path, monkeypatch):
    files = [_whole(tmp_path / "a.safetensors", 1), _whole(tmp_path / "b.safetensors", 2)]
    before, real = _all(tmp_path), loader.safe_open

    def busy(path, **kw):
        if path == files[1]:
            raise OSError(errno.EMFILE, "Too many open files", path)
        return real(path, **kw)

    monkeypatch.setattr(loader, "safe_open", busy)
    _refused(loader, files, files[1:])
    assert _all(tmp_path) == before
    monkeypatch.setattr(loader, "safe_open", real)
    assert _load(loader, files) == {"w1": 1.0, "w2": 2.0}
