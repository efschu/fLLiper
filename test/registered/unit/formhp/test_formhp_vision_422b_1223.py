"""nemochonk-422b-1223: images on a quantised export without its tower -- the tower's own file, and only backed expert rows are lent to it."""
import os
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt import formhp_lend_vmm as LV
from flliper.srt.pdflip import vision_rank_runner as RR
from flliper.srt.pdflip import vision_victim_formhp as VF


def test_the_towers_own_file_is_read_and_a_missing_one_is_named(tmp_path, monkeypatch):
    f = tmp_path / "vision.safetensors"
    f.write_bytes(b"x")
    monkeypatch.setenv(RR.TOWER_FILE_ENV, str(f))
    assert RR.PIXTRAL_TOWER.find_shard("/no/such/checkpoint") == str(f)
    with pytest.raises(Exception):
        RR.QWEN_TOWER.find_shard("/no/such/checkpoint")                    # another model's tower does not take it
    monkeypatch.setenv(RR.TOWER_FILE_ENV, str(tmp_path / "gone"))
    with pytest.raises(FileNotFoundError, match="no vision tower of its own"):
        RR.PIXTRAL_TOWER.find_shard("/m")
    monkeypatch.delenv(RR.TOWER_FILE_ENV)
    assert RR.tower_file() is None


def test_rows_without_pages_of_their_own_are_never_lent(monkeypatch):
    blocks = {0: NS(w13=torch.zeros(6, 8, dtype=torch.int16), w2=torch.zeros(6, 4, dtype=torch.int16)),
              1: NS(w13=torch.zeros(5, 8, dtype=torch.int16), w2=torch.zeros(5, 4, dtype=torch.int16))}
    src = VF.FormhpHostExpertVictims(blocks=lambda: blocks)
    assert {n: int(v.numel()) for n, v in src._named_storages()} == {"000.w13": 96, "000.w2": 48, "001.w13": 80, "001.w2": 40}
    monkeypatch.setattr(LV, "arena", lambda: NS(mapped_rows=lambda l: {0: 4, 1: 0}[l]))
    assert {n: int(v.numel()) for n, v in src._named_storages()} == {"000.w13": 64, "000.w2": 32}
