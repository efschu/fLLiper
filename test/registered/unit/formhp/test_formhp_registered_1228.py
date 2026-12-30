# SPDX-License-Identifier: Apache-2.0
"""p2p-rest-1228, FORMHP-REGISTERED: what a card's driver has registered is read out of the process's own map, added up in front of the largest registration, and every refusal is an error line."""
import logging
import types

import pytest

from flliper.srt import formhp_registered as R

GIB = 1 << 30
MAPS = b"""\
10000000000-11480000000 rw-s 00000000 00:01 4242                       /memfd:formhp-peercold (deleted)
12000000000-12480000000 rw-s 00000000 00:16 77                         /sys/devices/pci0000:40/0000:40:03.1/0000:42:00.0/resource1_wc
13000000000-13040000000 rw-s 00000000 00:19 5                          /dev/shm/formhp-swaps-1.bufswap-marlin
14000000000-14008000000 rw-s 00000000 00:01 9                          /dev/zero (deleted)
15000000000-15010000000 rw-p 00000000 00:00 0
15f00000000-15f00001000 rw-p 00000000 00:00 0
16000000000-16040000000 r--s 00000000 08:01 5                          /m/model.safetensors
17000000000-17004000000 rw-p 00000000 00:00 0                          [heap]
"""


@pytest.fixture(autouse=True)
def fresh():
    R.forget()
    yield
    R.forget()


def test_the_map_says_what_is_registered_and_what_it_is():
    """82 GiB of the experts of which the driver took all but the last 2, 18 GiB of another card, a ring, CUDA's blocks; the heap is nobody's."""
    asked = []

    def known(p):
        asked.append(p)
        return p < 0x17000000000 and not 0x11400000000 <= p < 0x11480000000

    got = R.look(MAPS, known)
    assert abs(got.pop("the experts in RAM") - 80 * GIB) < 24 << 20, "(82 GiB in 4096 looks: one every 22 MiB)"
    assert got == {"other cards' memory": 18 * GIB, "rings and boards": GIB, "CUDA's own blocks": 128 << 20, "private memory": 256 << 20}
    assert len(asked) < 4 * R.MOST + 1000 and all(p < 0x15F00000000 or p >= 0x17000000000 for p in asked), "neither the small ones nor what nobody writes"


def test_what_comes_is_added_to_what_is_there_before_it_is_asked_for(monkeypatch, caplog):
    monkeypatch.setattr(R, "look", lambda: {"other cards' memory": int(35.5 * GIB), "rings and boards": int(1.3 * GIB), "private memory": 1 << 20})
    monkeypatch.setattr(R, "limit", lambda: int(125.7 * GIB))
    with caplog.at_level(logging.INFO, logger=R.logger.name):
        assert R.before("the experts in RAM", int(81.8 * GIB))
        assert not R.before("the experts in RAM", int(110 * GIB))
    a, b = caplog.records
    assert a.levelno == logging.INFO and a.getMessage() == ("FORMHP-REGISTERED cpu (rank 0): 36.8 GiB so far (other cards' memory 35.5, rings and boards 1.3), now the experts in RAM with 81.8: 118.6 of 125.7 GiB, "
                                                            "7.1 are left")
    assert b.levelno == logging.ERROR and "FORMHP-REGISTERED ERROR cpu (rank 0)" in b.getMessage() and "146.8 of 125.7 GiB: 21.1 more than the driver takes" in b.getMessage()


def test_a_refusal_is_an_error_and_says_how_much_the_driver_takes(monkeypatch, caplog):
    monkeypatch.delenv(R.ENV_LIMIT, raising=False)
    monkeypatch.setattr(R, "_ram", lambda: 128 * GIB)
    monkeypatch.setattr(R, "look", lambda: {"the experts in RAM": 100 * GIB})
    assert R.limit() == 128 * GIB and R.say("now") == []
    with caplog.at_level(logging.INFO, logger=R.logger.name):
        R.refused("the experts in RAM", 2 * GIB, 2, "a copy goes through the driver's buffer")
        R.refused("a ring", GIB // 2, 712)
        assert R.limit() == 102 * GIB, "(another code says nothing about how much)"
        assert R.say("at the end of the start") == [("the experts in RAM", 2 * GIB), ("a ring", GIB // 2)]
    assert [r.levelno for r in caplog.records] == [logging.ERROR] * 3
    assert caplog.records[0].getMessage() == "FORMHP-REGISTERED ERROR cpu (rank 0): the experts in RAM: 2.00 GiB refused (CUDA error 2) with 100.0 GiB registered: a copy goes through the driver's buffer"
    assert caplog.records[2].getMessage().endswith("; REFUSED 2.5 GiB in 2 pieces: a ring, the experts in RAM")
    monkeypatch.setenv(R.ENV_LIMIT, "90.5")
    assert R.limit() == int(90.5 * GIB)


def test_a_card_its_last_driver_no_longer_supports_has_seven_tenths(monkeypatch):
    import torch

    monkeypatch.delenv(R.ENV_LIMIT, raising=False)
    monkeypatch.setattr(R, "_ram", lambda: 100 * GIB), monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a: (7, 0))
    assert R.limit() == 70 * GIB
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a: (12, 0))
    assert R.limit() == 100 * GIB


def test_nothing_of_it_raises(monkeypatch, caplog):
    def no(*_a):
        raise OSError("no /proc")

    monkeypatch.setattr(R, "look", no)
    with caplog.at_level(logging.WARNING, logger=R.logger.name):
        assert R.before("x", 1) is True and R.say("now") == []
        R.refused("a ring", GIB, 2, "it stays pageable")
    assert caplog.records[-1].levelno == logging.ERROR and "a ring: 1.00 GiB refused (CUDA error 2): it stays pageable" in caplog.records[-1].getMessage()


def test_the_experts_in_ram_are_reckoned_before_the_first_of_them_is_asked_for(monkeypatch):
    """Both ways they are registered: by the host's cold stream (register_share), by a partner card when it opens the file."""
    from flliper.srt.layers.moe import formhp_peer_cold as C

    said, size = [], 4 << 20
    share = types.SimpleNamespace(spans=None, size=size, layout={}, base_ptr=lambda: 1 << 40)
    monkeypatch.setattr(R, "before", lambda what, n: said.append((what, n)))
    monkeypatch.setattr(C, "part_mapping", lambda s: [((1 << 40), 1 << 20), ((1 << 40) + (3 << 20), 1 << 20)])
    monkeypatch.setattr(C, "pin_ranges", lambda _l: ([(0, 1 << 20), (3 << 20, 1 << 20)], [(1 << 20, 2 << 20)]))
    monkeypatch.setattr(C, "_available_gib", lambda: 1.0)
    got = C.register_share(share, lambda p, n: said.append(p) or True, lambda p: None)
    assert got == [(0, 1 << 20), (3 << 20, 1 << 20)] and said == [("the experts in RAM", 2 << 20), 1 << 40, (1 << 40) + (3 << 20)]
    C.register_share(share, lambda p, n: 1 / 0)
    assert len(said) == 3, "once"


def test_another_cards_memory_that_is_refused_is_an_error_too(monkeypatch, caplog):
    from flliper.srt.distributed.device_communicators import barlink_bar1 as bb

    cuda = types.SimpleNamespace()

    def no(name, *_a):
        raise bb.Bar1Unavailable(f"{name} -> cudaError 2 (...)")

    cuda._r = no
    with caplog.at_level(logging.ERROR, logger=R.logger.name), pytest.raises(bb.Bar1Unavailable):
        bb._Cuda.register_io(cuda, 1 << 40, 18 * GIB)
    assert "another card's memory: 18.00 GiB refused (CUDA error 2)" in caplog.text
