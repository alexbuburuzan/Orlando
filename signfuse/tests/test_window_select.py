"""Fixed windows (a reused cutout cache) take the targets they hold first; only the rest get new windows."""

from signfuse.data.window_select import Spot, select_windows


def test_fixed_windows_first_then_new_ones():
    a, b, c = Spot(10, 20, "a", 0.9), Spot(30, 40, "b", 0.8), Spot(500, 510, "c", 0.7)
    wins = select_windows([a, b, c], [a, b, c], 81, fixed=[0, 5, 300])
    starts = [w.start for w in wins]
    assert starts[0] == 0 and wins[0].covered == [a, b]  # the first of the two fixed windows holding both
    assert 5 not in starts and 300 not in starts           # nothing left for them
    assert len(wins) == 2 and wins[1].covered == [c] and 430 <= wins[1].start <= 500


def test_no_fixed_windows_is_the_plain_cover():
    spots = [Spot(s, s + 10, f"g{s}", 0.8) for s in (0, 50, 200, 260)]
    assert select_windows(spots, spots, 81) == select_windows(spots, spots, 81, fixed=())


def test_subwindow_takes_most_targets_then_most_signs():
    from signfuse.data.window_select import best_subwindow

    # parent 0..80, sub 41: targets at 0..10 and 50..60 cannot share a sub-window; 60..70 joins the second
    t = [Spot(0, 10, "a", 0.9), Spot(50, 60, "b", 0.9), Spot(62, 70, "c", 0.9)]
    w0 = best_subwindow(t, [], 0, 40, 41, None, seed=0)
    assert w0 <= 50 and w0 + 40 >= 70
    # one target either way: the extras decide
    t = [Spot(30, 40, "a", 0.9)]
    others = [Spot(0, 8, "x", 0.5), Spot(56, 62, "y", 0.5), Spot(64, 70, "z", 0.5)]
    assert best_subwindow(t, others, 0, 40, 41, None, seed=0) == 30  # target + y + z, not x + target
