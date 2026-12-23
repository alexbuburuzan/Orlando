import csv
import pickle

from signfuse.data.mouthing import MouthingIndex


def _index(tmp_path, rows):
    """One episode ``ep``; ``rows`` = (peak frame, word, interval start, interval end) at 25 fps."""
    pkl, ivs = tmp_path / "m.pkl", tmp_path / "iv.csv"
    with pkl.open("wb") as f:
        pickle.dump({"episode_name": ["ep.mp4"] * len(rows), "annot_word": [r[1] for r in rows],
                     "annot_time": [r[0] / 25 for r in rows], "annot_prob": [0.9] * len(rows)}, f)
    with ivs.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["episode", "peak_frame", "raw", "start_frame", "end_frame"])
        w.writerows([("ep", r[0], r[1], r[2], r[3]) for r in rows])
    return MouthingIndex(pkl, intervals_csv=ivs)


def test_interval_needs_three_quarters_inside_the_window(tmp_path):
    mi = _index(tmp_path, [
        (102, "inside", 100, 110),   # fully inside
        (101, "edge", 97, 108),      # 9 of 12 frames inside: kept with its true bounds
        (101, "mostly", 90, 105),    # 6 of 16 inside: dropped although the peak is inside
        (178, "end", 175, 183),      # 5 of 9 inside [100, 180): dropped
        (150, "offpeak", 160, 170),  # interval misses its peak: dropped
    ])
    got = {m["word"]: m["interval"] for m in mi.annotate("ep", 100, 180, 25.0, [])}
    assert got == {"inside": [0, 10], "edge": [-3, 8]}


def test_caption_span_end_may_pass_the_last_frame():
    from signfuse.data.datasets.spottings import _out_peaks

    got = _out_peaks([{"word": "edge", "frame": 78, "interval": [70, 85]}], speed=2, num_frames=161)
    assert got == [{"word": "edge", "frame": 156, "span": (140, 170)}]


def test_caption_start_is_floored_at_zero_only_after_the_shift():
    from signfuse.data.prompts import _peak_clauses

    m = [{"word": "early", "frame": 2, "span": (-6, 20)}]
    assert _peak_clauses(m) == ['Between frames 0 and 20, say "early".']
    assert _peak_clauses(m, shift=16) == ['Between frames 10 and 36, say "early".']


def _labels(tmp_path, rows):
    """Final per-window labels: (window, word, peak, start, end exclusive, pres)."""
    from signfuse.data.mouthing import WindowMouthings

    p = tmp_path / "labels.csv"
    with p.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["window", "video", "word", "source", "peak", "start", "end", "interval", "fused", "pres"])
        w.writerows([(k, k.split("_")[0], word, "caption", pk, a, b, "localiser", 2.0, pres) for k, word, pk, a, b, pres in rows])
    return WindowMouthings(p, min_pres=1.0, min_pres_outside=4.5)


def test_window_labels_presence_rule_depends_on_the_peak(tmp_path):
    k = "ep_00000100_00000180"
    wm = _labels(tmp_path, [
        (k, "inside", 15, 10, 20, 1.0),    # peak inside, pres at the bar: kept
        (k, "weak", 15, 10, 20, 0.99),     # peak inside, below 1: dropped
        (k, "outside", 30, 10, 20, 4.5),   # peak outside, at the outside bar: kept
        (k, "disagree", 30, 10, 20, 4.4),  # peak outside, below 4.5: dropped
        (k, "endpeak", 20, 10, 20, 2.0),   # peak on the exclusive end: outside, dropped
    ])
    got = {m["word"]: m for m in wm.annotate_window(k, 0, 81, [])}
    assert set(got) == {"inside", "outside"}
    assert got["inside"]["interval"] == [10, 19] and got["inside"]["frame"] == 15 and got["inside"]["start"] == 10


def test_window_labels_shift_into_a_sub_window_with_the_edge_rule(tmp_path):
    k = "ep_00000100_00000180"
    wm = _labels(tmp_path, [
        (k, "in", 35, 30, 40, 5.0),     # sub-window [20, 61) of the parent: [10, 19]
        (k, "edge", 18, 17, 29, 5.0),   # 9 of 12 frames inside: kept, start -3
        (k, "cut", 16, 12, 28, 5.0),    # 8 of 16 inside: dropped
        (k, "before", 5, 0, 10, 5.0),   # outside the sub-window: dropped
        ("ep_00000200_00000280", "other", 35, 30, 40, 5.0),
    ])
    got = {m["word"]: m["interval"] for m in wm.annotate_window(k, 20, 41, [])}
    assert got == {"in": [10, 19], "edge": [-3, 8]}


def _csv_windows(tmp_path, rows, labels, num_frames=81):
    import json
    from types import SimpleNamespace

    from signfuse.data.datasets.spottings import _iter_csv_windows

    p = tmp_path / "windows.csv"
    with p.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "unit", "video_path", "track_id", "fps", "win_start", "win_end", "win_frames", "spots", "extra"])
        for unit, w0, w1, spots, extra in rows:
            w.writerow(["d", unit, f"{unit}.mp4", 0, 25.0, w0, w1, w1 - w0 + 1, json.dumps(spots), json.dumps(extra)])
    src = SimpleNamespace(name="d", language="bsl")
    return list(_iter_csv_windows(p, {r[0] for r in rows}, num_frames, src, slowmo_speed=2, mouthing=labels))


def test_csv_sub_windows_caption_the_parent_labels_in_output_frames(tmp_path):
    from signfuse.data.prompts import DEFAULT_SPEECH

    parent = "ep_00000100_00000180"
    wm = _labels(tmp_path, [(parent, "milk", 35, 30, 40, 5.0)])
    spot = [{"label": "milk", "start": 131, "end": 139, "score": 0.9, "target": True}]
    clips = _csv_windows(tmp_path, [
        # a sub-window of the parent, numbered in the video's own frames (no segment-frame raise for window labels)
        ("ep", 120, 160, spot, {"cutout_key": parent, "cutout_offset": 40, "parent_window": [100, 180],
                                "video_fps": 29.97, "slowmo_speed": 2}),
        ("ep", 300, 340, [{"label": "milk", "start": 310, "end": 320, "score": 0.9, "target": True}], {}),
    ], wm)
    assert [m["interval"] for m in clips[0].extra["mouthings"]] == [[10, 19]]
    assert 'Between frames 20 and 38, say "milk".' in clips[0].text
    assert clips[1].extra["mouthings"] == [] and DEFAULT_SPEECH in clips[1].text


def test_window_labels_refuse_the_per_spotting_path(tmp_path):
    import pytest
    from omegaconf import OmegaConf

    from signfuse.data.datasets.spottings import _iter_windows

    wm = _labels(tmp_path, [])
    with pytest.raises(ValueError, match="window.source: csv"):
        list(_iter_windows(tmp_path / "x.csv", OmegaConf.create({}), set(), 81, {}, None, mouthing=wm))


def test_conditioning_frames_avoid_the_mouthing_interval():
    from signfuse.data.cond_frame import clip_exclusion_spans

    extra = {"spots": [{"start": 5, "end": 9}],
             "mouthings": [{"frame": 30, "start": 10, "interval": [10, 19]}, {"frame": 50, "start": 35}]}
    assert clip_exclusion_spans(extra) == [(5, 9), (10, 19), (35, 50)]
