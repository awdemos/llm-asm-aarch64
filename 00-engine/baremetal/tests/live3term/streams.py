# SPDX-License-Identifier: MIT
import json
import os
import queue
import socket
import subprocess
import threading
import time


class Capture:
    def __init__(self, name, publish):
        self.publish = publish
        self.name = name
        self.serial = bytearray()
        self.errors = []
        self.threads = []

    def attach(self, proc):
        self.pid = proc.pid
        for src, suffix in [(proc.stdout, "serial"), (proc.stderr, "stderr")]:
            th = threading.Thread(target=self.consume, args=(src, suffix))
            th.start()
            self.threads.append(th)

    def consume(self, src, suffix):
        try:
            with (
                src,
                open(self.name + "." + suffix, "xb", buffering=0) as out,
                open(self.name + "." + suffix + ".clock", "x", buffering=1) as stamps,
            ):
                while True:
                    part = os.read(src.fileno(), 65536)
                    if not part:
                        break
                    print(time.monotonic_ns(), out.tell(), len(part), file=stamps)
                    out.write(part)
                    if suffix == "serial":
                        self.publish(part)
                        self.serial.extend(part)
        except BaseException as e:
            self.errors.append(e)

    def join(self):
        for th in self.threads:
            th.join(10)
        assert all(not th.is_alive() for th in self.threads) and not self.errors, (
            self.errors
        )

    def connect(self, proc, tmp, stack, start, check, note):
        self.deadline = start + 900
        self.events = []
        self.end = threading.Event()
        self.replies = queue.Queue()
        sock = stack.enter_context(socket.socket(socket.AF_UNIX))
        self.sock = sock
        while not (tmp / "qmp").exists():
            assert proc.poll() is None and time.monotonic() < self.deadline
            time.sleep(0.05)
        sock.connect(str(tmp / "qmp"))
        self.reader = sock.makefile("rb")
        self.pump = threading.Thread(
            target=self.read_qmp, name="qmp-events", daemon=True
        )
        self.pump.start()
        assert "QMP" in self.reply(150, check)
        note("QMP greeting", time.monotonic() - start)
        sock.sendall(b'{"execute":"qmp_capabilities"}\n')
        assert "return" in self.reply(150, check)
        note("QMP ready", time.monotonic() - start, len(self.serial))

    def read_qmp(self):
        try:
            with self.reader, open(self.name + ".qmp", "x", buffering=1) as log:
                for line in self.reader:
                    m = json.loads(line)
                    print(
                        json.dumps({"ns": time.monotonic_ns(), "message": m}), file=log
                    )
                    if "event" in m:
                        self.events.append(m)
                        if m["event"] in (
                            "RESET",
                            "SHUTDOWN",
                            "GUEST_PANICKED",
                            "WATCHDOG",
                            "BLOCK_IO_ERROR",
                        ):
                            self.end.set()
                    else:
                        self.replies.put(m)
        except ConnectionResetError as e:
            # QEMU can close a Unix socket with ECONNRESET after the final
            # SHUTDOWN frame. Keep the event reason for the caller to check.
            if not any(m["event"] == "SHUTDOWN" for m in self.events):
                self.errors.append(e)
            else:
                print("QMP EOF via ECONNRESET after SHUTDOWN", flush=True)
        except Exception as e:
            self.errors.append(e)
        finally:
            self.end.set()
            self.replies.put(None)

    def reply(self, timeout, check=None):
        until = min(self.deadline, time.monotonic() + timeout)
        while time.monotonic() < until:
            try:
                r = self.replies.get(timeout=min(1, max(until - time.monotonic(), 0)))
            except queue.Empty:
                if check:
                    check()
                continue
            if r is None:
                raise EOFError("QMP ended")
            if "error" in r:
                raise RuntimeError(r["error"])
            return r
        raise TimeoutError("QMP response deadline")

    def command(self, cmd, **args):
        # Only one caller issues commands. The reader routes asynchronous
        # events separately, including events interleaved with replies.
        self.sock.sendall(
            json.dumps(dict(execute=cmd, arguments=args)).encode() + b"\n"
        )
        return self.reply(10)["return"]

    def close(self, proc):
        if proc.poll() is None:
            try:
                self.sock.sendall(b'{"execute":"quit"}\n')
                proc.wait(timeout=20)
            except Exception:
                proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    print(
                        "task VM still alive after QMP quit and TERM",
                        proc.pid,
                        flush=True,
                    )
                    proc.kill()
                    proc.wait(timeout=45)
        self.join()
        if hasattr(self, "pump"):
            self.pump.join(3)
            assert not self.pump.is_alive() and not self.errors, self.errors
