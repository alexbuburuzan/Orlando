"""Shard claims: every shard goes to one worker, a finished one never again, a stale one to the next."""

import os
import time

from signfuse.utils.claims import Claims


def test_workers_split_the_pool_and_stop_when_done(tmp_path):
    a, b = Claims(tmp_path, 3), Claims(tmp_path, 3)
    got = [a.take(), b.take(), a.take()]
    assert sorted(got) == [0, 1, 2]
    assert b.take() is None  # all held by live workers
    for s in got:
        a.finish(s)
    assert Claims(tmp_path, 3, stale_s=0).take() is None  # done is final, however old


def test_a_stale_claim_is_retaken_once(tmp_path):
    a = Claims(tmp_path, 1)
    assert a.take() == 0
    old = time.time() - 3600
    os.utime(a.held, (old, old))
    b, c = Claims(tmp_path, 1), Claims(tmp_path, 1)
    assert b.take() == 0 and b.held.name == "0.1"
    assert c.take() is None  # b's claim is fresh
    b.beat()
    b.finish(0)
    assert Claims(tmp_path, 1, stale_s=0).take() is None
