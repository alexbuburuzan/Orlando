"""CPU checks of the signer rules on synthetic detections: frame-0 anchor, joins, fill, zeroing, the drop."""

import signal

import numpy as np
import pytest

from signfuse.preprocessing.pipeline import (CutoutPipeline, fill_signer, people_on_timeline, signer_on_timeline,
                                             signer_track)
from signfuse.preprocessing.segment import BystanderFilter

H = W = 100
BOX = (0, 0, W, H)


def person(x0, y0, x1, y1, conf=0.9):
    m = np.zeros((H, W), bool)
    m[y0:y1, x0:x1] = True
    return np.array([x0, y0, x1, y1], np.float32), m, conf


def frame(*ps):
    if not ps:
        return np.zeros((0, 4), np.float32), np.zeros((0, H, W), bool), np.zeros(0, np.float32)
    return (np.stack([p[0] for p in ps]), np.stack([p[1] for p in ps]), np.array([p[2] for p in ps], np.float32))


def unit(i):
    e = np.zeros(512, np.float32)
    e[i] = 1
    return e


SIGNER, LEFT, RIGHT = person(20, 10, 60, 90), person(5, 10, 45, 90), person(60, 30, 95, 95)


@pytest.fixture(autouse=True)
def no_hang():
    signal.signal(signal.SIGALRM, lambda *_: pytest.fail("signer_track hung"))
    signal.alarm(5)
    yield
    signal.alarm(0)


def test_steady_signer():
    assert signer_track([frame(SIGNER, RIGHT)] * 20, BOX, 0.5) == [0] * 20


def test_duplicates_on_the_last_frame_terminate():
    people = [frame(SIGNER)] * 9 + [frame(SIGNER, person(21, 10, 60, 90, .4), person(20, 11, 59, 90, .4))]
    assert signer_track(people, BOX, 0.5) == [0] * 10


def test_duplicate_split_is_joined_by_box():
    # the box jumps on frame 5 to a duplicate that takes over, as in 5739941612025599643
    people = [frame(SIGNER)] * 5 + [frame(person(20, 10, 60, 90, .46), person(22, 12, 62, 92))] + \
             [frame(person(22, 12, 62, 92))] * 4
    sig = signer_track(people, BOX, 0.5)
    assert all(k >= 0 for k in sig)


def test_frame0_miss_is_not_filled():
    sig = signer_track([frame()] + [frame(SIGNER)] * 9, BOX, 0.5)
    assert sig == [-1] * 10


def test_late_person_is_never_the_signer():
    people = [frame(RIGHT)] * 3 + [frame(RIGHT, SIGNER)] * 7
    sig = signer_track(people, BOX, 0.5)
    assert sig == [0] * 10        # the person on frame 0, though the later one holds more mask


def test_cut_to_someone_else_ends_the_track():
    people = [frame(SIGNER)] * 10 + [frame(RIGHT)] * 10
    emb = {(t, 0): unit(0 if t < 10 else 1) for t in range(0, 20, 2)}
    sig = signer_track(people, BOX, 0.5, face_emb=emb)
    assert sig == [0] * 10 + [-1] * 10


def test_cut_to_the_same_face_is_joined():
    people = [frame(SIGNER)] * 10 + [frame(RIGHT)] * 10       # no box overlap across the cut
    emb = {(t, 0): unit(0) for t in range(0, 20, 2)}
    assert signer_track(people, BOX, 0.5, face_emb=emb) == [0] * 20


def test_face_join_needs_the_signer_back_within_the_gap():
    # 20 frames of someone else between two stretches of the signer: the signer was gone, so the window must drop
    people = [frame(SIGNER)] * 10 + [frame(RIGHT)] * 20 + [frame(LEFT)] * 10
    emb = {(t, 0): unit(0 if t < 10 or t >= 30 else 1) for t in range(0, 40, 2)}
    sig = signer_track(people, BOX, 0.5, face_emb=emb)
    assert sig == [0] * 10 + [-1] * 30
    assert fill_signer(people, sig)[1] == sig


def test_join_then_choose():
    # her track breaks on frame 5 (a 0.46 box starts a new piece); unjoined, the bystander's 10 frames outscore her 5
    her, dup = person(10, 10, 50, 90), person(12, 12, 50, 90)
    by = person(55, 20, 95, 80)
    people = [frame(her, by)] * 5 + [frame(person(10, 10, 50, 90, .46), by, dup)] + [frame(dup, by)] * 4
    sig = signer_track(people, BOX, 0.5)
    assert sig[0] == 0 and all(k >= 0 for k in sig)
    assert all(people[t][0][k][0] < 55 for t, k in enumerate(sig))


def test_fill_bridges_a_short_miss_only_inside_the_span():
    people = [frame(SIGNER)] * 4 + [frame()] * 2 + [frame(SIGNER)] * 4
    sig = signer_track(people, BOX, 0.5)
    assert sig == [0] * 4 + [-1] * 2 + [0] * 4
    filled, sig2 = fill_signer(people, sig)
    assert sig2 == [0] * 10 and all(len(f[2]) == 1 for f in filled)
    _, tail = fill_signer(people, [0] * 4 + [-1] * 6)
    assert tail == [0] * 4 + [-1] * 6


def test_timeline_keeps_the_signer():
    people = [frame(SIGNER, RIGHT), frame(RIGHT, SIGNER), frame(SIGNER)]
    sig = [0, 1, 0]
    line = signer_on_timeline(sig, people, 2)
    timeline = people_on_timeline(people, 2)
    assert len(line) == len(timeline) == 5
    for (b, _, _), k in zip(timeline, line):
        assert tuple(b[k]) == tuple(SIGNER[0])


def test_gone_frames_are_emptied_and_the_window_dropped():
    people = [frame(SIGNER, RIGHT)] * 6
    alpha = np.stack([(SIGNER[1] | RIGHT[1]).astype(np.float32)] * 6)
    out, _ = BystanderFilter().apply([np.zeros((H, W, 3), np.uint8)] * 6, alpha, people=people,
                                     signer=[0, 0, 0, 0, -1, -1])
    assert out[:4].sum() > 0 and out[4:].sum() == 0
    assert not (out[0] * RIGHT[1] * ~SIGNER[1]).any()
    trim = CutoutPipeline.trim_and_hold
    with pytest.raises(RuntimeError, match="2 signer-free frames"):
        trim(None, [np.zeros((H, W, 3), np.uint8)] * 6, out, "x", 8, {})
    cut, a = trim(None, [np.zeros((H, W, 3), np.uint8)] * 4, out[:4], "x", 8, rec := {})
    assert len(cut) == len(a) == 8 and rec["real_frames"] == 4
