# SPDX-License-Identifier: Apache-2.0
"""FORMHP-TEXT-REPEAT (flliper/srt/speculative/formhp_text_repeat): proposals out of the text itself. The library is the real one (built here), the text is small enough to look every answer up by hand (:func:`_longest`)."""

import collections

import numpy as np
import pytest

from flliper.srt.speculative import formhp_text_repeat as TR
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


VOCAB = 129280


@pytest.fixture(autouse=True)
def _plain(monkeypatch):
    for name in (TR.ENV, TR.ENV_ALIKE):
        monkeypatch.delenv(name, raising=False)


def _places(text):
    """Every earlier place of the text's end -> how long the repeat there is."""
    n, lens = len(text), {}
    for p in range(2, n - 1):
        k = 0
        while k < TR.MOST and k <= p and text[p - k] == text[n - 1 - k]:
            k += 1
        if k >= TR.LEAST:
            lens[p] = k
    return lens


def _longest(text, want):
    """The longest repeat of the text's end, the newest of equals -> (what followed there, its length)."""
    lens = _places(text)
    at = max(lens, key=lambda p: (lens[p], p), default=None)
    return ([], 0) if at is None else (text[at + 1: at + 1 + want], lens[at])


def _said(text, want):
    """Of every token :func:`_longest` names, what the other places say whose repeat is as long, or eight tokens long."""
    lens = _places(text)
    at = max(lens, key=lambda p: (lens[p], p))
    others, said = [p for p in lens if p != at and lens[p] >= min(8, lens[at])], []
    for j, x in enumerate(text[at + 1: at + 1 + want], 1):
        there = [text[p + j] for p in others if p + j < len(text)]
        said.append(TR.ONE if not there else TR.ALL if set(there) == {x} else TR.SOME)
    return tuple(said)


def _writer(seed, n, words=4000):
    """A text that says things again: new tokens, and pieces of 3 to 60 tokens out of what is there, some with a token changed."""
    r, t = np.random.default_rng(seed), []
    while len(t) < n:
        if len(t) > 80 and r.random() < 0.5:
            a, k = int(r.integers(0, len(t) - 60)), int(r.integers(3, 60))
            piece = t[a: a + k]
            if r.random() < 0.3:
                piece[int(r.integers(0, len(piece)))] = int(r.integers(0, words))
            t += piece
        else:
            t += r.integers(0, words, int(r.integers(1, 30))).tolist()
    return t[:n]


def _known(text):
    """Its last three tokens stand in it eight times at the most: then the tables know every place."""
    return sum(text[i - 2: i + 1] == text[-3:] for i in range(2, len(text))) <= 8


@pytest.mark.parametrize("seed", range(4))
def test_what_followed_the_longest_repeat_is_proposed(seed):
    text, places, found, said = _writer(seed, 1500), 0, 0, collections.Counter()
    for at in range(3, len(text), 7):
        if _known(text[:at]):
            x = TR.Repeats(VOCAB)                                                            # (anew: nothing read before this place counts)
            x.append(text[:at])
            got = x.follow([], 9)
            assert got == _longest(text[:at], 9), at
            if got[1]:
                assert got[1].alike == _said(text[:at], 9), at
                said.update(got[1].alike)
            places, found = places + 1, found + (got[1] >= 16)
    assert places > 120 and found > 20 and min(said[x] for x in (TR.SOME, TR.ONE, TR.ALL)) > 40, said


def test_tokens_nobody_has_taken_in_count_and_leave_nothing_behind():
    """Asked for the text with some more tokens behind it, it says what it says once they are in it, and is the same afterwards."""
    text, r = _writer(9, 1500), np.random.default_rng(1)
    x = TR.Repeats(VOCAB)
    x.append(text[:40])
    at, both = 40, 0
    while at < len(text) - 20:
        n = int(r.integers(1, 9))
        y = TR.Repeats(VOCAB)
        y.append(text[: at + n])
        got = x.follow(text[at: at + n], 12)
        anew, known = y.follow([], 12), _known(text[: at + n])                           # (else the tables have pushed a place out for one of these tokens)
        assert got == anew and len(x) == at and (got == _longest(text[: at + n], 12) and got[1].alike == anew[1].alike or not known)
        both += known and got[1] > 0
        x.append(text[at: at + n])
        at += n
    assert both > 80


def test_an_end_that_is_taken_back_is_as_if_it_had_never_been():
    text, r, n = _writer(5, 1200), np.random.default_rng(2), 0
    x = TR.Repeats(VOCAB)
    x.append(text[:300])
    for at in range(300, 1100, 40):
        x.append(r.integers(0, 4000, 25).tolist() + text[at - 60: at - 30])             # a round that is thrown away, and one more
        x.follow([], 5)
        x.cut(at)
        got, right = x.follow([], 9), _longest(text[:at], 9)
        assert len(x) == at and got[1] <= right[1]
        n += got == right                                                               # (a place of the end that is gone may have pushed an old one out of the tables)
        x.append(text[at: at + 40])
    assert n >= 18
    x.cut(5000), x.cut(-1)
    assert len(x) == 1100


def test_the_next_prompt_is_taken_in_from_where_it_differs():
    text = _writer(3, 1400)
    x = TR.Repeats(VOCAB)
    assert x.become(text[:1000]) == 1000 and x.become(text[:1200]) == 200 and x.become(text[:1200]) == 0
    other = text[:700] + [3999, 3998] + text[100:400]
    assert x.become(other) == len(other) - 700 and len(x) == len(other)
    assert x.follow([], 9) == _longest(other, 9)
    assert x.become([]) == 0 and len(x) == 0 and x.follow([], 9) == ([], 0)


def test_the_next_proposal_reads_on_where_the_last_one_did():
    """Two places have the same end, the newer one goes on in another way soon. Whoever has begun to read at the older one, because its repeat was longer, stays there while the text follows it."""
    a = list(range(100, 200))
    text = a + [1, 2, 3] + a[20:60] + [7, 8, 9] + [5, 6] + a[:50]                       # the longest repeat of the end is in the first ``a``
    x, y = TR.Repeats(VOCAB), TR.Repeats(VOCAB)
    x.append(text)
    got, match = x.follow([], 6)
    assert got == a[50:56] and match == TR.MOST
    for piece in (got, a[56:60]):                                                       # up to where the newer piece ends as well: both are as long as is measured now
        x.append(piece)
    y.append(text + a[50:60])
    assert y.follow([], 3)[0] == [7, 8, 9]                                              # (whoever asks for the first time takes the newer one)
    assert x.follow([], 6)[0] == a[60:66]
    x.append([42])                                                                      # the text goes another way: searched for anew
    assert x.follow([], 6) == ([], 0)
    x.append([1, 2, 3])
    assert x.follow([], 3) == (a[20:23], 3)


def test_the_place_a_proposal_was_read_from_goes_with_the_end_it_was_for():
    one, two, end = list(range(100, 120)), list(range(200, 205)), [7, 8, 9]
    text = one + end + [60, 61] + two + end + [70, 71] + list(range(300, 310)) + one + end
    x = TR.Repeats(VOCAB)
    x.append(text)
    for _ in range(2):
        assert x.follow([], 2) == ([60, 61], 23)
        assert x.follow(two + end, 2) == ([70, 71], 8)                                  # asked with more tokens behind the text: nothing of it is kept
    assert x.follow([], 2) == ([60, 61], 23)
    x.append(two + end)
    assert x.follow([], 2) == ([70, 71], 8)
    x.cut(len(text))                                                                    # and nothing of an end that was taken back
    assert x.follow([], 2) == ([60, 61], 23)


def test_a_text_that_goes_round_in_a_circle_reads_into_its_own_end():
    x = TR.Repeats(VOCAB)
    x.append([1, 2, 3, 4] * 6)
    got, match = x.follow([], 10)
    assert got == [1, 2, 3, 4] and match >= 16                                          # (what is not written yet nobody can read)
    assert x.follow([1, 2], 3)[0][:2] == [3, 4]


def test_what_stands_for_an_image_is_never_proposed():
    """The answer ends as an earlier one did, behind which a message with an image came: the numbers in its place are far above the vocabulary, and a round looks every token up in the embedding."""
    a, image = list(range(100, 130)), [VOCAB, VOCAB + 5, 2 ** 30 + 7, -1]
    for at, number in enumerate(image):
        x = TR.Repeats(VOCAB)
        x.append(a + list(range(1, 1 + at)) + [number] * 50 + [9, 9, 9] + a)
        assert x.follow([], 12) == (list(range(1, 1 + at)), 30)
        assert x.extend(a[-1], [], [], 7)[2] == 0 and x.instead([], 4)[0] is None
    x = TR.Repeats(VOCAB)
    x.append(a + [VOCAB - 1, 0] + image + a)
    assert x.follow([], 12) == ([VOCAB - 1, 0], 30)
    y = TR.Repeats(VOCAB)                                                               # .. nor behind the drafter's proposals, nor in its place
    y.append(a + [VOCAB] * 9 + a[:20])
    assert y.extend(a[20], a[21:26], [0.99] * 5, 15)[0] == a[21:30] and y.instead(a[20:26], 7)[0] is None


def test_the_text_goes_on_behind_the_drafters_proposals():
    a = list(range(200, 260))
    x = TR.Repeats(VOCAB)
    x.append(a + [9, 9, 9] + a[:10])
    known, ids, sure = a[10], a[11:16], [0.97] * 5
    more, how, match = x.extend(known, ids, sure, 11)
    assert more == a[11:22] and how[:5] == sure and how[5:] == x.sure(16, 6) and match == 16
    assert x.extend(known, ids, sure, 7)[0] == a[11:18]
    same = (ids, sure, 0)
    assert x.extend(known, ids, sure, 5) == same                                        # no room behind them
    assert x.extend(known, ids[:3], sure[:3], 11) == (ids[:3], sure[:3], 0)             # too few to follow
    assert x.extend(known, ids, [0.97, 0.97, 0.6, 0.97, 0.97], 11)[2] == 0              # not sure enough of all of them
    assert x.extend(known, a[11:14] + [8, 8], sure, 11)[2] == 0                         # they leave the text
    assert x.extend(8, [8, 9, 9, 9, a[0]], sure, 11) == ([8, 9, 9, 9, *a[:7]], sure + x.sure(4, 6), 4)       # a repeat of four tokens is one
    assert x.extend(8, [8, 8, 8, 9, a[0]], sure, 11)[2] == 0                            # two are none


def test_objects_of_one_form_go_on_from_a_short_repeat(monkeypatch):
    """Numbers part one object from the next, so no repeat is long; what stands between them is the same every time. A drafter that is right about its five tokens, rounds of eight: every other round is eight long, and the rounds are
    longer than with repeats of six tokens at the least."""
    def play(across):
        monkeypatch.setattr(TR, "ACROSS", across)
        x, i, rounds, wide = TR.Repeats(VOCAB), 0, 0, 0
        while i + 8 < len(objects):
            ids, how, match = x.extend(objects[i], objects[i + 1: i + 6], [0.99] * 5, 7)
            k = 5
            while match and k < 7 and ids[k] == objects[i + 1 + k]:
                k += 1
            if match:
                x.heard(match, 2, k - 5)
            x.append(objects[i: i + 1 + k])
            i, rounds, wide = i + 1 + k, rounds + 1, wide + (k == 7)
        return i / rounds, wide / rounds

    objects, now = [], TR.ACROSS
    for k in range(120):
        objects += [1, 2, 1000 + k, 3, 4, 5, 6, 1000 + k, 7, 8, 9, 10, 11 + k % 4, 12, 13, 14, 2000 + 7 * k, 15, 16, 17, 18 + k % 2, 20, 21, 22]
    tokens, wide = play(now)
    assert tokens > 7.1 and wide > 0.45 and tokens > 1.05 * play(6)[0], (tokens, wide, play(6))


def test_the_text_alone_where_the_drafter_does_not_know_better(monkeypatch):
    """What follows the known token in the text, as a round's only proposals: if the drafter begins the same way, however short the repeat is; with another first token only behind a long one, and if the drafter is not sure of its."""
    x = TR.Repeats(VOCAB)
    got, other = [5, 6, 7, 8], [9, 6, 7, 8, 1]
    assert x.alone(got, 3, [5, 1, 1, 1, 1], [0.99] * 5) == (got, x.sure(3, 4))
    assert x.alone(got, 30, other, [0.84, 0.1, 0.1, 0.1, 0.1]) == (got, x.sure(30, 4)) == x.alone(got, 30, [], [])
    assert x.alone(got, 8, other, [0.84] * 5)[0] == got and x.alone(got, 7, other, [0.84] * 5) == ([], []) == x.alone(got, 30, other, [0.85] * 5)
    assert x.alone([], 0, other, [0.1] * 5) == ([], [])
    monkeypatch.setenv(TR.ENV, "0")
    assert x.alone(got, 30, [5, 6], [0.5] * 2) == ([], [])


def test_a_long_repeat_stands_in_for_the_drafter_while_it_can_be_trusted(monkeypatch):
    a = list(range(300, 380))
    x = TR.Repeats(VOCAB)
    x.append(a + [9] + a[:20])
    token, ids, sure, match = x.instead(a[20:26], 7)                                    # the round that goes out now computes these six
    assert (token, ids, match) == (a[26], a[27:34], 26) and sure == x.sure(26, 7)
    assert x.instead(a[20:26], 90) == (None, [], [], 0)                                 # it does not fill the round
    assert x.instead(a[20:25] + [8], 7)[0] is None                                      # that round's last token leaves the text
    y = TR.Repeats(VOCAB)
    y.append(a + [9] + a[:9])
    assert y.sure(15, 1)[0] >= TR.TRUST and y.instead(a[9:15], 7)[0] is None                  # fifteen tokens are no long repeat yet, sixteen are
    assert y.instead(a[9:16], 7)[0] == a[16] and TR.LONG == 16
    for _ in range(3):
        x.heard(26, 7, 0)                                                               # three rounds that went another way at once
    assert x.sure(26, 1)[0] < TR.TRUST and x.instead(a[20:26], 7)[0] is None
    for _ in range(12):
        x.heard(26, 7, 7)
    assert x.instead(a[20:26], 7)[0] == a[26]
    monkeypatch.setenv(TR.ENV, "0")
    assert x.instead(a[20:26], 7) == (None, [], [], 0) and x.extend(a[20], a[21:26], [0.99] * 5, 11)[2] == 0


def test_the_rates_are_those_of_the_length_and_fade(monkeypatch):
    x = TR.Repeats(VOCAB)
    assert [x.sure(m, 1)[0] for m in (3, 6, 12, 24, 32)] == pytest.approx([0.75, 0.88, 0.93, 0.96, 0.96])
    x.heard(13, 7, 7), x.heard(13, 7, 2), x.heard(13, 0, 0)
    assert x.sure(6, 1)[0] == pytest.approx(0.88) and (x.proposed, x.stood) == (14, 9)
    good, bad, f = 0.93 * 4, 0.07 * 4, TR.FADE_TOKEN
    for stood in (*[1] * 9, 0):                                                         # (seven, then two and the one that did not; the four behind it say nothing)
        good, bad = f * good + stood, f * bad + (1 - stood)
    assert x.sure(23, 3) == pytest.approx([good / (good + bad)] * 3)
    monkeypatch.setenv(TR.ENV_ALIKE, "0")                                               # by the round, one rate for all of them, as if nobody had asked the other places
    good, bad = 0.97 * (0.97 * 0.93 * 4 + 7) + 2, 0.97 * 0.97 * 0.07 * 4 + 1
    assert x.sure(23, 3) == x.sure(TR.Match.of(23, (TR.ALL, TR.SOME, TR.ONE)), 3) == pytest.approx([good / (good + bad)] * 3)
    monkeypatch.delenv(TR.ENV_ALIKE)
    for _ in range(400):
        x.heard(13, 7, 7)
    assert x.sure(13, 1)[0] > 0.999                                                     # (what was long ago is forgotten)


def test_two_conversations_know_nothing_of_each_other_and_a_long_one_is_quick():
    import time

    a, b = TR.Repeats(VOCAB), TR.Repeats(VOCAB)
    a.append(list(range(50)) + list(range(20)))
    b.append(list(range(500, 520)))
    assert a.follow([], 3) == ([20, 21, 22], 20) and b.follow([], 3) == ([], 0)
    del a
    long_ = np.random.default_rng(0).integers(0, 129280, 200_000)
    t = time.perf_counter()
    assert b.become(long_) == 200_000
    b.append(long_[1000:1040])
    assert b.follow([], 8) == (long_[1040:1048].tolist(), 32) and time.perf_counter() - t < 5.0


def test_a_class_nobody_asks_comes_back():
    """Thirty rounds of nonsense, and the class is not asked again; while others are taken in its place it goes back to where it began, and no further. The other classes hear nothing of it."""
    x = TR.Repeats(VOCAB)
    first = [x.sure(m, 1)[0] for m in (3, 8, 20, 30)]
    for _ in range(30):
        x.heard(4, 7, 0)
    low, seen = x.sure(3, 1)[0], []
    for _ in range(400):
        x.passed(5)
        seen.append(x.sure(3, 1)[0])
    assert low < 0.1 and seen == sorted(seen) and seen[20] < 0.45 < seen[120] and seen[-1] == pytest.approx(first[0], abs=1e-3) and seen[-1] <= first[0]
    assert [x.sure(m, 1)[0] for m in (8, 20, 30)] == first[1:] and sum(x.rate[0]) == pytest.approx(TR.SEEN, rel=1e-3) and (x.proposed, x.stood) == (210, 0)


def test_every_token_goes_by_what_the_other_places_say_of_it():
    """Four records behind each other: what all of them have is sure, a record's number is not, and what is behind the newest one's end nobody else has seen. What a round teaches goes to the rate its token went by."""
    one = lambda k: [1, 2, 3, 1000 + k, 4, 5, 6, 7, 8, 9, 10, 11, 12]  # noqa: E731
    x = TR.Repeats(VOCAB)
    x.append(one(0) + one(1) + one(2) + [1, 2, 3])
    got, match = x.follow([1003], 3)                                                    # (behind the number nothing is a repeat)
    assert got == [] and match == 0
    got, match = x.follow([1003, 4, 5, 6], 15)
    assert got == [7, 8, 9, 10, 11, 12, 1, 2, 3, 1003, 4, 5, 6] and match == 3          # (it reads into its own end)
    assert match.alike == (*[TR.ALL] * 9, TR.SOME, *[TR.ALL] * 3)
    how = x.sure(match, 13)
    assert how == pytest.approx([0.97] * 9 + [0.40] + [0.97] * 3) and x.sure(match, 15)[13:] == x.sure(3, 2) == pytest.approx([0.75] * 2)
    x.heard(match, 13, 9)                                                               # the number was another one, and what is behind it says nothing
    f = TR.FADE_TOKEN
    assert x.told[TR.SOME][0] == pytest.approx([f * 1.6, f * 2.4 + 1]) and x.told[TR.ALL][0][1] == pytest.approx(f ** 9 * 0.12)
    assert x.told[TR.ONE] == [[q * TR.SEEN, (1 - q) * TR.SEEN] for q in TR.FIRST] and x.sure(match, 13)[9] < 0.35 < 0.975 < x.sure(match, 13)[0]
    low = x.sure(match, 13)[9]
    x.passed(match)
    assert low < x.sure(match, 13)[9] < 0.40 and x.told[TR.ONE][0] == [0.75 * TR.SEEN, 0.25 * TR.SEEN]


def test_a_list_of_records_fills_wide_rounds_up_to_their_numbers(monkeypatch):
    """Rounds of up to sixteen, chosen by what they are worth (ms measured on an RTX 5090), a drafter that is right about its five: with a rate a token the round ends in front of the number, with one rate a copy it goes over it."""
    ms = {1: 14.0, 2: 15.0, 3: 15.8, 4: 17.0, 6: 19.7, 8: 22.2, 12: 26.5, 16: 28.9}
    text = []
    for k in range(150):
        text += [1, 2, 1000 + k, 3, 4, 5, 6, 1000 + k, 7, 8, 9, 10, 11 + k % 4, 12, 13, 14, 2000 + 7 * k, 15, 16, 17, 18 + k % 2, 20, 21, 22]

    def play():
        x, i, all_ms, asked, stood = TR.Repeats(VOCAB), 0, 0.0, 0, 0
        while i + 16 < len(text):
            ids, how, match = x.extend(text[i], text[i + 1: i + 6], [0.995] * 5, 15)
            worth = {n: (1 + sum(np.cumprod(how[: n - 1]))) / ms[n] for n in ms if n <= len(ids) + 1}
            n, k = max(worth, key=worth.get), 0
            while k < n - 1 and ids[k] == text[i + 1 + k]:
                k += 1
            if match and n > 6:
                x.heard(match, n - 6, k - 5)
                asked, stood = asked + n - 6, stood + k - 5
            x.append(text[i: i + 1 + k])
            i, all_ms = i + 1 + k, all_ms + ms[n]
        return 1e3 * i / all_ms, stood / asked

    speed, stood = play()
    monkeypatch.setenv(TR.ENV_ALIKE, "0")
    before, had = play()
    assert speed > 1.08 * before and stood > had + 0.1, (speed, before, stood, had)


def test_the_drafter_is_asked_where_the_other_places_do_not_agree():
    """A long repeat stands in for the drafter only if every token it needs is sure: the lines of a file that is given back are, those of a form with a number of its own in each are not."""
    form = lambda k: [*range(10, 30), 500 + k, *range(30, 50)]  # noqa: E731
    x = TR.Repeats(VOCAB)
    for k in range(4):
        x.append(form(k))
    x.append(form(9)[:10])
    assert x.instead(form(9)[10:16], 7)[0] is None                                      # its number comes among the next eight
    x.append(form(9)[10:21])
    assert x.instead(form(9)[21:27], 7)[0] is None                                      # (the repeat begins behind the number: too short yet)
    x.append(form(9)[21:33])
    token, ids, sure, match = x.instead(form(9)[33:37], 3)
    assert token == form(9)[37] and ids == form(9)[38:41] and match == 16 and match.alike == (TR.ALL,) * 3 == (TR.ALL,) * len(sure)


def test_a_rate_no_round_reaches_comes_back():
    """Behind a list of records the rate of the tokens the places do not agree on is next to nothing, and the rounds end in front of them: nobody would ever hear that it is another text now. Round by round it goes back to where it
    began, and no further; what the round has computed is heard as before."""
    x, m = TR.Repeats(VOCAB), TR.Match.of(10, (TR.ALL, TR.ALL, TR.SOME, TR.ALL, TR.ONE))
    for _ in range(12):
        x.heard(m, 5, 2)
    low, one = x.sure(m, 5)[2], list(x.told[TR.ONE][1])
    assert low < 0.12 and one == [0.88 * TR.SEEN, (1 - 0.88) * TR.SEEN]                 # (behind the token that did not stand nothing says anything)
    seen = []
    for _ in range(300):
        x.heard(m, 2, 2)                                                                # the rounds end in front of it
        seen.append(x.sure(m, 5)[2])
    assert seen == sorted(seen) and seen[20] > 1.5 * low and seen[120] > 0.35 and seen[-1] == pytest.approx(TR.FIRST_SOME, abs=1e-3) and seen[-1] <= TR.FIRST_SOME + 1e-9
    assert x.sure(m, 1)[0] > 0.999 and x.told[TR.ONE][1] == pytest.approx(one) and x.told[TR.ONE][0] == [0.75 * TR.SEEN, 0.25 * TR.SEEN]
    was = [list(r) for r in x.told[TR.SOME]]
    x.heard(m, 5, 5)                                                                    # one was reached: heard, and nothing else
    assert x.told[TR.SOME][0] == pytest.approx([TR.FADE_TOKEN * was[0][0] + 1, TR.FADE_TOKEN * was[0][1]])
