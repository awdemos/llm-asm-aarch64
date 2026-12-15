# SPDX-License-Identifier: MIT
"""One QMP reader per VM, one absolute 25 Hz grid for the whole take."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from time import monotonic


class Take:
    def __init__(self, nodes, record):
        self.record = record
        self.stop = Event()
        self.start = monotonic() + 0.2
        self.pool = ThreadPoolExecutor(3)
        self.record("GOP", self.start, 25)
        self.futures = [self.pool.submit(self.capture, m) for m in nodes.values()]

    def capture(self, m):
        target = Path(m.name + ".gop")
        target.mkdir()
        for i in range(1800):
            due = self.start + i / 25
            if self.stop.wait(max(0, due - monotonic())):
                return i
            frame = target / f"{i:05d}.ppm"
            before = monotonic()
            m.c.command("screendump", filename=str(frame))
            after = monotonic()
            if not i:
                with frame.open("rb") as f:
                    assert f.readline().strip() == b"P6"
                    assert f.readline().strip() == b"1280 800"
            self.record("frame", m.index, i, due, before, after)
        raise TimeoutError("capture deadline")

    def close(self):
        self.stop.set()
        self.pool.shutdown()
        counts = [f.result() for f in self.futures]
        self.record("GOP_END", counts)
        assert min(counts) > 0 and max(counts) - min(counts) <= 1


def verify_notes(nodes, wire):
    for src, m in nodes.items():
        data = bytes(m.tokens["P"])
        assert data and len(data) <= 192
        for dst, peer in nodes.items():
            if src == dst:
                continue
            assert wire.count[(src, dst), "note"] == 1
            assert wire.notes[src, dst] == data
            assert f"SW RX note {src} {data.hex()}".encode() in peer.c.serial
