import queue
import sqlite3
import time

from secondlook.core.events import EventBus, ListSink
from secondlook.core.transport import ZmqPublisher, ZmqSubscriber
from secondlook.logging.db import DbWriter


class Boom:
    def put(self, ev):
        raise RuntimeError("sink broken")


def test_broken_sink_does_not_stop_the_bus():
    ls = ListSink()
    bus = EventBus("r1", [Boom(), ls])
    for i in range(3):
        bus.emit("alert", i, message="x", brick=i)   # "brick" may also appear in data
    assert len(ls.events) == 3 and ls.events[0].run_id == "r1"


def test_publisher_never_blocks_without_subscriber():
    pub = ZmqPublisher("tcp://127.0.0.1:55901", hwm=5)
    bus = EventBus("r", [pub])
    t = time.perf_counter()
    for i in range(20000):
        bus.emit("telemetry", i, positions=[0.0] * 6)
    assert time.perf_counter() - t < 5.0
    pub.close()


def test_pub_sub_roundtrip_with_blob():
    pub = ZmqPublisher("tcp://127.0.0.1:55902")
    sub = ZmqSubscriber("tcp://127.0.0.1:55902")
    bus = EventBus("r", [pub])
    got = None
    deadline = time.time() + 5
    while got is None and time.time() < deadline:       # PUB/SUB slow-joiner: resend until received
        bus.emit("frame", 1, _blob=b"\xff\xd8jpeg", view="side")
        got = sub.recv(100)
    assert got is not None and got.type == "frame" and got.blob == b"\xff\xd8jpeg" and got.data["view"] == "side"
    sub.close()
    pub.close()


def test_db_writer_drops_instead_of_blocking(tmp_path):
    w = DbWriter(tmp_path / "x.db", tmp_path / "m")
    w.q = queue.Queue(maxsize=1)          # writer thread still reads the old queue; this one fills at once
    bus = EventBus("r", [w])
    t = time.perf_counter()
    for i in range(100):
        bus.emit("alert", None, message=str(i))
    assert time.perf_counter() - t < 0.5
    assert w.dropped == 99
    w.q = queue.Queue()
    w.close()


def test_db_writer_writes_run_and_events(tmp_path):
    db = tmp_path / "x.db"
    with DbWriter(db, tmp_path / "m") as w:
        bus = EventBus("run-a", [w])
        bus.emit("run_started", None, source="mock", arm_mode="mock", config={"a": 1})
        bus.emit("run_finished", None, status="finished")
    con = sqlite3.connect(db)
    assert con.execute("select source, status from runs").fetchone() == ("mock", "finished")
    assert con.execute("select count(*) from events").fetchone()[0] == 2
