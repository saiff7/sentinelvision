import threading
from datetime import UTC, datetime

import numpy as np
import pytest

from sentinelvision.camera.frame_queue import Frame, FrameQueue


def _f(i: int) -> Frame:
    return Frame(1, np.zeros((2, 2, 3), np.uint8), datetime.now(UTC), i)


def test_bounded_drop_oldest():
    q = FrameQueue(2)
    for i in range(10):
        q.put(_f(i))
    assert len(q) == 2
    assert q.stats.dropped == 8
    assert q.get_nowait().seq == 8
    assert q.get_nowait().seq == 9
    assert q.get_nowait() is None
    assert q.stats.high_water == 2


def test_blocking_put_waits_for_space_and_respects_stop():
    q = FrameQueue(1)
    q.put(_f(0))
    stop = threading.Event()
    t = threading.Thread(target=lambda: q.put(_f(1), block=True, stop=stop))
    t.start()
    t.join(0.2)
    assert t.is_alive()  # blocked, nothing dropped
    assert q.get_nowait().seq == 0
    t.join(2)
    assert not t.is_alive()
    assert q.get_nowait().seq == 1
    assert q.stats.dropped == 0
    # stop unblocks a waiting producer
    q.put(_f(2))
    t2 = threading.Thread(target=lambda: q.put(_f(3), block=True, stop=stop))
    t2.start()
    stop.set()
    t2.join(2)
    assert not t2.is_alive()


def test_notify_event_set_on_put():
    ev = threading.Event()
    q = FrameQueue(2, notify=ev)
    q.put(_f(0))
    assert ev.is_set()


def test_invalid_size():
    with pytest.raises(ValueError):
        FrameQueue(0)
