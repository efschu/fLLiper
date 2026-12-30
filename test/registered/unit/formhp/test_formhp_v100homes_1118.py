"""formhp-v100homes-1118: the partner seats' free homes go to the layers that need them -- same total per seat, kernel cut held, need first."""
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt import formhp_v100_room as VR  # noqa: E402


def test_same_total_need_first_cut_held():
    counts = {2: [90, 90, 60, 60], 3: [100, 100, 100, 100]}
    vecs = {2: [6, 6, 36, 36], 3: [0, 0, 0, 0]}          # bought 96: uniform arena, homes where the own experts are few
    need = [30, 25, 0, 0]                                  # layers 0/1 hold CPU experts the boot could not place
    out = VR.homes_by_need(vecs, counts, {2: 128, 3: 128}, need, [2, 3])
    assert sum(out[2]) == sum(vecs[2]) == 84, "the seat keeps the homes the plan paid for"
    assert out[2][0] >= 30 and out[2][1] >= 25, out[2]
    assert all(c + h <= 128 for c, h in zip(counts[2], out[2])), "the kernel cut per layer"
    assert out[3] == [0, 0, 0, 0]


def test_no_open_need_keeps_the_homes_and_more_need_than_homes_stops_named(monkeypatch):
    base = {2: [6, 6, 36, 36]}
    assert VR.homes_by_need(base, {2: [90, 90, 60, 60]}, {2: 128}, [5, 5, 5, 5], [2]) == {2: [6, 6, 36, 36]}, "covered everywhere: unchanged"
    out = VR.homes_by_need({2: [5, 5]}, {2: [90, 90]}, {2: 128}, [20, 4], [2])
    assert sum(out[2]) == 10 and out[2][1] >= 4 and out[2][0] == 6, out   # layer 1 keeps its own need, the rest goes to layer 0
    spare, per, note = VR.peer_headroom_reserve([0], {0: [90, 90, 60, 60]}, {0: 96}, {0: 128}, None, env={}, need=[30, 25, 0, 0])
    v = list(per.values())[0]
    assert sum(v) == 84 and v[0] >= 30 and v[1] >= 25 and "homes by need" in note
    monkeypatch.setenv("FLLIPER_FORMHP_V100_HOMES_BY_NEED", "0")
    _, per0, _ = VR.peer_headroom_reserve([0], {0: [90, 90, 60, 60]}, {0: 96}, {0: 128}, None, env={}, need=[30, 25, 0, 0])
    assert list(per0.values())[0] == [6, 6, 36, 36], "switch off: the uniform homes as before"
