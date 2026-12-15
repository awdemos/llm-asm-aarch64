#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Orchestrate an approved three-GPU window on the designated rig."""

import argparse
import fcntl
import json
import os
import re
import resource
import selectors
import shutil
import signal
import socket
import stat
import subprocess as sp
import sys
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from http.client import HTTPConnection
from pathlib import Path
from time import monotonic as now
from time import sleep

from gop import Take, verify_notes
from host import Card
from streams import Capture
from wire import FIELDS, Wire

here = Path(__file__).resolve().parent
base = Path("/tmp/swarm_3term_stage")
ready, go, done = (base.with_suffix("." + s) for s in ("ready", "go", "done"))
services = ["ruach-studio.service", "comfyui.service"]
cancelled = False


def control(path, content):
    with path.open("x") as out:
        print(content, file=out)


def exists(path):
    if not path.is_symlink() and not path.exists():
        return False
    info = path.lstat()
    assert (
        stat.S_ISREG(info.st_mode) and info.st_uid == os.getuid() and info.st_nlink == 1
    ), path
    return True


class Feed:
    """One receive-only subscriber. No backlog, history or replay."""

    def __init__(self, n, stack):
        self.peer = None
        self.n = n
        self.path = base / f"node{n}.sock"
        self.listener = stack.enter_context(socket.socket(socket.AF_UNIX))
        self.listener.bind(str(self.path))
        stack.callback(self.path.unlink)
        self.listener.listen(1)
        self.listener.setblocking(False)
        stack.callback(self.disconnect)

    def disconnect(self):
        peer, self.peer = self.peer, None
        if peer:
            peer.close()

    def accept(self):
        if self.peer:
            try:
                self.peer.recv(1)
            except BlockingIOError:
                return True
            except OSError:
                pass
            self.disconnect()
        try:
            peer, _ = self.listener.accept()
        except BlockingIOError:
            return False
        peer.setblocking(False)
        self.peer = peer
        record("connected", self.n)
        return True

    def publish(self, data):
        peer = self.peer
        if peer:
            try:
                peer.sendall(data)
            except OSError:
                # A stalled SSH reader must never block guest serial output.
                self.disconnect()


event_lock = threading.Lock()


def record(kind, *data):
    with event_lock:
        print(json.dumps([now(), kind, *data], separators=(",", ":")), file=events)


def checkall():
    for m in nodes.values():
        m.check()


def connected():
    return all([m.feed.accept() for m in nodes.values()])


def send(m, command):
    m.proc.stdin.write(command)
    m.proc.stdin.flush()
    record("COM1", m.index, command.decode())


def online():
    return all(
        m.stats and all(m.stats[-1][f"s{p}"] == 5 for p in nodes if p != n)
        for n, m in nodes.items()
    )


def verify(wire):
    first, last = node3.events[0], node3.events[-1]
    assert first["health"] == ("1" if args.cinema else "2")
    assert first["crc"] == "c88fa686" and first["gen"] == "1"
    assert last["health"] == "4" and last["gen"] == "2" and last["crc"] != first["crc"]
    assert last["tested"] == last["reverse"] == "2501"
    assert first["sha_a"] == last["sha_a"] and last["sha_b"] != first["sha_b"]
    assert last["swaps"] == "1" and last["rollback"] == "0"
    assert int(node2.events[-1]["confirm"]) == int(last["crc"], 16)
    assert wire.fault["bar_pct"] == 0 and wire.fault["gen"] == 1
    if args.cinema:
        verify_notes(nodes, wire)
        assert last["crc"] == "0fb6e337"
    h = wire.healed
    assert h["sample_id"] > wire.fault["sample_id"] and h["gen"] == h["sample_gen"] == 2
    assert (
        h["crc32"] == last["crc"]
        and h["bar_pct"] == min(100, h["tps10"] // 25)
        and h["bar_pct"] > 0
    )
    assert wire.count["patch"] and wire.patch["expr"]
    assert b"SW GO 2475 " in node3.c.serial and b"SW TEST 2501 2501" in node3.c.serial
    assert b"SW VERIFIED 2 " in node2.c.serial
    assert b"SW HEALED " in node3.c.serial
    for kind, src, dst, tag in [
        ("sos", 3, 1, None),
        ("ask", 2, 3, "Q"),
        ("reply", 3, 2, "R"),
    ]:
        a, b, payload = wire.dialog[kind]
        assert (a, b) == (src, dst) and payload
        if tag:
            assert payload == nodes[src].tokens[tag]
        else:
            assert b"x / 2500 * 100" in payload and b"1250:50:0" in payload
        assert f"SW TX {kind} {dst}".encode() in nodes[src].c.serial
        assert f"SW RX {kind} {src} {payload.hex()}".encode() in nodes[dst].c.serial
    assert node3.tokens["B"] and not wire.chat
    diagnosis = node1.tokens["D"].decode().strip()
    assert diagnosis.split("PATCH:")[-1].strip() == wire.patch["expr"]
    assert "PATCH:" in diagnosis and len(diagnosis.split("PATCH:")[0].split()) >= 10
    assert (
        f"SW RX patch 1 {wire.patch['expr'].encode().hex()}".encode() in node3.c.serial
    )
    assert wire.count[(2, 3), "ask"] == wire.count[(3, 2), "reply"] == 1
    record("verified", last, h)
    print("Verified repair and both messages", last["crc"], h["bar_pct"], flush=True)


def transcript():
    with (folder / "transcript.txt").open("x") as f:
        for n, m in nodes.items():
            if not hasattr(m, "tokens"):
                continue
            print("NODE", n, m.bdfs[0], file=f)
            for tag, data in m.tokens.items():
                if data:
                    print(tag, data.decode("utf-8", "backslashreplace"), file=f)
            for line in bytes(m.c.serial).splitlines():
                if line.startswith(
                    (
                        b"SW TX ",
                        b"SW RX ",
                        b"SW GO ",
                        b"SW TEST ",
                        b"SW SWAP ",
                        b"SW HEALED ",
                        b"SW VERIFIED ",
                        b"SW ANSWER ",
                        b"SW COMPILING ",
                    )
                ):
                    print(line.decode(errors="replace"), file=f)


def live(stack):
    wire = Wire(list(nodes), stack, record, cinema=args.cinema)
    for n, m in nodes.items():
        keys = b"".join(
            wire.keys.get(tuple(sorted((n, p))), bytes(32)) for p in [1, 2, 3]
        )
        m.config = (
            b"SWC2"
            + bytes([n, 7, int(n == 3), 4])
            + wire.run
            + wire.key
            + keys
            + bytes(1)
        )
        assert len(m.config) == 153
        m.feed = Feed(n, stack)
        m.c = Capture(m.name, m.feed.publish)
        m.start = now()
        m.proc, m.tmp, sock = m.launch(stack, m.c)
        m.note("started", m.proc.pid, "node", n)
        record("start", n, m.proc.pid, m.bdfs[0], m.uuid, m.start)
        wire.nic[n] = sock
        sock.settimeout(0.5)
        wire.sel.register(sock, selectors.EVENT_READ, n)
        wire.buf[n] = b""
        m.pos = 0
        m.events = []
        m.tokens = {tag: bytearray() for tag in "SPBDQR"}
        m.stats = []
        m.tree = False
    for m in nodes.values():
        m.c.connect(m.proc, m.tmp, stack, m.start, checkall, m.note)
    pool = ThreadPoolExecutor(1)
    monitor = None
    announced = started = success = frozen = subscribed = None
    tick = 0
    panes = []
    take = None
    try:
        while True:
            wire.parse(0.0015)
            t = now()
            if cancelled:
                raise InterruptedError("stage stopped")
            if t > tick and (monitor is None or monitor.done()):
                if monitor:
                    monitor.result()
                monitor = pool.submit(checkall)
                tick = t + 2
            for n, m in nodes.items():
                assert (
                    m.proc.poll() is None and not m.c.errors and not m.c.end.is_set()
                ), (n, m.c.errors, m.c.events)
                raw = m.c.serial
                if not m.tree and b"Loading GGUF" in raw:
                    pci = m.c.command(
                        "human-monitor-command", **{"command-line": "info pci"}
                    )
                    Path(m.name + ".pci").write_text(pci)
                    assert "10de:2204" in pci.lower()
                    m.note(
                        "pinned",
                        re.search(
                            "VmLck:.*",
                            Path("/proc", str(m.proc.pid), "status").read_text(),
                        )[0],
                    )
                    m.tree = True
                while True:
                    j = raw.find(b"\n", m.pos)
                    if j < 0:
                        break
                    line = bytes(raw[m.pos : j]).strip()
                    m.pos = j + 1
                    if any(
                        v in line
                        for v in (b"M0 ERROR", b"EXCEPTION", b"SW NO-GO", b"SW OFFLINE")
                    ):
                        raise RuntimeError((n, line[:180]))
                    if not line.startswith(b"SW "):
                        continue
                    text = line.decode("utf8", "replace")
                    record("serial", n, text)
                    if line.startswith(b"SW READY"):
                        assert (
                            m.tree
                            and line == f"SW READY 8086:100E {n}".encode()
                            and b"SW SMOKE " in raw
                            and b"SW SENSOR " in raw
                        )
                        wire.ready[n] = t
                        m.note("ready", t - m.start)
                    if line.startswith(b"SW TOK "):
                        fields = text.split()
                        if len(fields) == 5:
                            m.tokens[fields[2]].extend(bytes.fromhex(fields[4]))
                    if line.startswith(b"SW STAT "):
                        m.stats.append(dict(zip(FIELDS, map(int, line.split()[2:]))))
                    if line.startswith(b"SW EVENT "):
                        v = text.split()[2:]
                        assert v[0] == wire.run.hex() and int(v[1]) == n
                        e = dict(
                            zip(
                                [
                                    "run",
                                    "node",
                                    "boot",
                                    "event",
                                    "ms",
                                    "health",
                                    "incident",
                                    "attempt",
                                    "gen",
                                    "crc",
                                    "sample",
                                    "swaps",
                                    "rollback",
                                    "tested",
                                    "reverse",
                                    "doc",
                                    "confirm",
                                    "code",
                                    "stack",
                                    "sha_a",
                                    "sha_b",
                                ],
                                v,
                            )
                        )
                        m.events.append(e)
                        if e["health"] == "5":
                            raise RuntimeError(("failed incident", n, e))
            if not announced:
                assert t < node1.start + 900, "boot timeout"
                if (
                    len(wire.ready) != 3
                    or len(wire.status) != 6
                    or (not args.cinema and not wire.fault)
                    or not online()
                ):
                    continue
                assert b"SW TX sos" not in node3.c.serial
                assert not exists(go), "stale go"
                announced = t
                control(ready, "READY_FOR_RECORD")
                print("READY_FOR_RECORD", folder, flush=True)
                record("READY_FOR_RECORD")
                if args.cinema:
                    take = Take(nodes, record)
                if auto:
                    for m in nodes.values():
                        out = stack.enter_context(open(m.name + ".ansi", "xb"))
                        panes.append(
                            sp.Popen(
                                [
                                    sys.executable,
                                    "-Bu",
                                    str(here / "swarm_live_pane.py"),
                                    "--stream",
                                    str(m.feed.path),
                                    "--node",
                                    str(m.index),
                                ],
                                stdout=out,
                            )
                        )
            if not started:
                assert t - announced < 600, "record wait expired"
                if take:
                    if t < take.start + 3.5:
                        continue
                    send(node1, b"g")
                    started = t
                    ready.unlink()
                    continue
                if not connected():
                    subscribed = None
                    continue
                if not subscribed:
                    subscribed = t
                    print("3 COM1 streams connected", flush=True)
                if auto and t - subscribed > 0.6 and not exists(go):
                    control(go, "go")
                if not exists(go) or not online():
                    continue
                send(node3, b"g")
                started = t
                go.unlink()
                ready.unlink()
                continue
            assert t - started < 60, "incident timeout"
            if not frozen and not take and not connected():
                raise RuntimeError("subscriber lost")
            if (
                not success
                and wire.healed
                and b"SW RX reply 3 " in node2.c.serial
                and "reply" in wire.dialog
            ):
                if b"\n" not in node2.c.serial.split(b"SW RX reply 3 ", 1)[1]:
                    continue
                verify(wire)
                success = t
                print("GO to RX reply", t - started, flush=True)
            if success and not frozen and t - success >= (5.8 if args.cinema else 4):
                assert online()
                record("DONE", t - started)
                if take:
                    ended, take = take, None
                    ended.close()
                control(done, "DONE")
                for m in nodes.values():
                    send(m, b"f")
                frozen = t
            if frozen and t - frozen >= 1:
                assert t - frozen < 2.8, "network failed to quiesce"
                if any(wire.queue.values()) or any(wire.buf.values()):
                    continue
                if any(m.stats[-1]["dd"] != wire.sent[n] for n, m in nodes.items()):
                    continue
                for n, m in nodes.items():
                    s = m.stats[-1]
                    print("last", n, s, "sent", wire.sent[n], flush=True)
                    assert s["dd"] == s["frames"] == wire.sent[n]
                    assert s["max_gap"] <= 100 and not any(
                        s[q]
                        for q in (
                            "bad",
                            "overflow",
                            "busy",
                            "residual",
                            "skipped",
                            "missing",
                        )
                    )
                assert (
                    max(wire.latency) < 2000
                    and sorted(wire.latency)[int(0.99 * len(wire.latency))] <= 500
                )
                assert len(wire.requests) == len(wire.responses)
                record("complete", wire.peak, wire.sent, wire.latency)
                break
    finally:
        pool.shutdown(wait=True)
        if take:
            take.close()
        for m in nodes.values():
            m.feed.disconnect()
        for p in panes:
            try:
                assert p.wait(3) == 0
            except sp.TimeoutExpired:
                p.terminate()
                p.wait(5)
                raise
        if monitor:
            monitor.result()


def down():
    # Send local 'q' to all three, and wait for guest-controlled drain.
    fail = []
    live = [m for m in nodes.values() if hasattr(m, "proc")]
    t = now()
    for m in live:
        try:
            if m.proc.poll() is None:
                m.proc.stdin.write(b"q")
                m.proc.stdin.flush()
                m.note("COM1 q", now())
        except Exception as e:
            fail.append(repr(e))
    while any(m.proc.poll() is None for m in live) and now() - t < 40:
        sleep(0.1)
    for m in live:
        try:
            m.c.close(m.proc)
            m.note("exit", m.proc.returncode, m.c.events)
            assert m.proc.returncode == 0
            assert [
                e["data"]["reason"] for e in m.c.events if e["event"] == "SHUTDOWN"
            ] == ["guest-shutdown"]
            assert not any(
                e["event"] in ["WATCHDOG", "GUEST_PANICKED", "BLOCK_IO_ERROR", "RESET"]
                for e in m.c.events
            )
            assert b"SW NO-GO" not in m.c.serial
            for marker in (
                b"WDT OK",
                b"GGUF v3 loaded",
                b"PLE N-gram shard loaded",
                b"SW BAR0",
                b"VBIOS FWSEC PARSED OK",
                b"GSP_INIT_DONE RECEIVED",
                b"M2 PASS:",
                b"SW SMOKE ",
                b"SW READY",
                b"SW DRAIN",
                b"SW FENCES FREE UNLOAD HALTED BME_OFF",
                b"ACPI S5 shutdown",
            ):
                assert marker in m.c.serial, marker
            record("S5", m.bdfs[0], m.c.events)
        except Exception as e:
            traceback.print_exc()
            fail.append(repr(e))
        try:
            assert m.proc.poll() is not None
            errors = [s for s in m.errors() if s not in m.before["errors"]]
            m.note("kernel delta", errors)
            assert not any(
                re.search(
                    "reset.*(fail|timeout)|not ready|fallen off|IO_PAGE_FAULT",
                    s,
                    re.IGNORECASE,
                )
                for s in errors
            )
            if b"SW FENCES FREE UNLOAD HALTED BME_OFF" not in m.c.serial:
                v = m.run("sudo", "-n", "setpci", "-s", m.bdfs[0], "COMMAND")
                m.note("COMMAND", v)
                assert not int(v, 16) & 4
        except Exception as e:
            Path(m.name + ".hold").write_text("unconfirmed release or BME")
            fail.append(repr(e))
    assert not fail, fail


def identity(s):
    return sorted(row.split(",")[:2] for row in s.splitlines())


def transaction():
    changes = []
    fail = []
    baseline = json.loads((folder / "precheck").read_text())
    with ExitStack() as locks:
        for n, m in nodes.items():
            lock = locks.enter_context(
                open("../../m4-" + m.bdfs[0][5:7] + ".lock", "a")
            )
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            m.name = str(folder / f"node{n}")
            m.log = locks.enter_context(open(m.name + ".journal", "x", buffering=1))
            m.before = m.preflight()
            m.note("initial", m.before)
            assert m.before["errors"] == baseline["errors"]
            assert identity(m.before["cards"]) == identity(baseline["cards"])
            m.note(
                "rollback plan: guest COM1 drain, QMP exit, no VFIO fd, drop ACL, release pair, clear both overrides, bind host drivers and enable persistence, confirm UUIDs + compute + kernel"
            )
        try:
            for m in nodes.values():
                checkall()
                changes.append(m)
                m.change()
            with ExitStack() as stack:
                try:
                    live(stack)
                finally:
                    try:
                        down()
                    finally:
                        transcript()
        finally:
            for m in sorted(changes, key=lambda a: {node3: 0, node1: 1, node2: 2}[a]):
                try:
                    fail.extend(m.restore())
                except Exception as e:
                    traceback.print_exc()
                    fail.append((m.name, repr(e)))
            for m in changes:
                try:
                    m.check()
                    assert identity(m.cards()) == identity(m.before["cards"])
                    assert [m.driver(p) for p in m.paths] == m.original
                    result = m.run(
                        "env",
                        "CUDA_VISIBLE_DEVICES=" + m.uuid,
                        "/usr/local/cuda-12.8/extras/demo_suite/vectorAdd",
                    )
                    m.note("vectorAdd", result)
                    assert "Test PASSED" in result
                    m.check()
                except Exception as e:
                    traceback.print_exc()
                    fail.append((m.name, repr(e)))
            sleep(2)
            for m in changes:
                try:
                    after = m.preflight()
                    info = m.read(
                        Path("/proc/driver/nvidia/gpus") / m.bdfs[0] / "information"
                    )
                    assert (
                        int(re.search(r"Device Minor:\s*(\d+)", info)[1])
                        == {node3: 0, node1: 1, node2: 2}[m]
                    )
                    m.note("after", after)
                    m.check()
                    assert identity(after["cards"]) == identity(m.before["cards"])
                    assert not m.group.exists()
                    record("host-verified", m.bdfs[0], m.uuid, after["errors"])
                except Exception as e:
                    traceback.print_exc()
                    fail.append((m.name, repr(e)))
            assert not fail, fail
        for m in changes:
            sp.run(
                [sys.executable, "-B", str(here / "barcheck.py"), m.name], check=True
            )
            m.note("PASS")


def health(idle=False):
    u = node2.units()
    assert u.count("SubState=running") == 2 and u.count("ActiveState=active") == 2, u
    for port, path in [(3003, "/health"), (8188, "/queue")]:
        c = HTTPConnection("127.0.0.1", port, timeout=4)
        try:
            c.request("GET", path)
            r = c.getresponse()
            obj = json.loads(r.read())
            assert r.status == 200 and (
                obj.get("status") == "ok" if port == 3003 else "queue_running" in obj
            )
            if idle and port == 8188:
                assert not obj["queue_running"] and not obj["queue_pending"]
            print(port, path, r.status, flush=True)
            record("health", port, r.status, u)
        finally:
            c.close()


def inventory():
    cards = node2.cards()
    expected = {m.bus: m.uuid for m in nodes.values()}
    expected["01"] = "GPU-87547215-f876-fd2b-9970-f899e1cb5dd5"
    assert len(cards.splitlines()) == 4
    for row in cards.splitlines():
        bdf, uuid, _, pm = row.split(", ")
        bus = bdf.split(":")[1].lower()
        assert uuid == expected.pop(bus) and pm == "Enabled"
        for f, driver in enumerate(node2.original):
            p = Path("/sys/bus/pci/devices") / f"0000:{bus}:00.{f}"
            assert node2.driver(p) == driver, p
    assert not expected
    print(cards, flush=True)
    assert not node2.errors(), node2.errors()
    for m in nodes.values():
        assert not m.group.exists()
        assert all(d["override"] == "(null)" for d in m.snapshot())
    return dict(
        cards=cards,
        errors=node2.errors(),
        aer={k: v for m in nodes.values() for k, v in m.counters().items()},
    )


def idle_check():
    health(True)
    pids = node2.run(
        "systemctl", "--user", "show", *services, "-p", "MainPID", "--value"
    ).split()
    for pid in pids:
        p = Path("/proc") / pid
        print(
            pid,
            (p / "cwd").resolve(),
            (p / "exe").resolve(),
            (p / "cmdline").read_bytes().split(b"\0")[0],
        )
    active = node2.run("docker", "ps", "-q").split()
    if active:
        mounts = node2.run(
            "docker",
            "inspect",
            "--format",
            "{{.Name}} {{range .HostConfig.Devices}}{{.PathOnHost}} {{end}} {{range .Mounts}}{{.Source}} {{end}}",
            *active,
        )
        assert not re.search(r"/dev/(nvidia|vfio|snd|dri)|baremetal-swarm-ci", mounts)
    for _ in range(15):
        if not node2.run(
            "ss", "-Ht", "state", "established", "( sport = :3003 or sport = :8188 )"
        ):
            break
        sleep(0.25)
    else:
        raise RuntimeError("service busy")
    for m in nodes.values():
        for _ in range(10):
            try:
                handles = m.opened()
                if "nvidia-smi" not in handles.values():
                    break
            except FileNotFoundError:
                pass
            sleep(0.15)
        else:
            raise RuntimeError("busy GPU")
        print(m.bus, handles)
        assert sorted(p for p, v in handles.items() if v != "nvidia-persiste") == (
            sorted(pids) if m is node2 else []
        )
    assert (
        int(re.search("MemAvailable: +([0-9]+)", Path("/proc/meminfo").read_text())[1])
        > 280 * 1024 * 1024
    )


def window():
    for path in () if args.check else (go, ready, done):
        if exists(path):
            path.unlink()
    assert not base.exists()
    assert not cancelled
    baseline = inventory()
    idle_check()
    (folder / "precheck").write_text(json.dumps(baseline, indent=2))
    if args.check:
        return
    node1.run(
        "sudo",
        "-n",
        "prlimit",
        "--pid",
        str(os.getpid()),
        "--memlock=85899345920:85899345920",
    )
    assert resource.getrlimit(resource.RLIMIT_MEMLOCK)[0] >= 80 << 30
    record("stop", services, "rollback via systemctl --user start both")
    base.mkdir(mode=0o700)
    try:
        node1.run("systemctl", "--user", "stop", *services)
        for i in range(30):
            used = node2.run(
                "nvidia-smi",
                "-i",
                node2.bdfs[0],
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            )
            if used in ("0", "1"):
                break
            sleep(1)
        assert used in ("0", "1") and not cancelled
        transaction()
    finally:
        record("start-services", services)
        sp.run(["systemctl", "--user", "start", *services], check=True, timeout=120)
        for i in range(90):
            try:
                health()
                break
            except Exception:
                if i == 89:
                    raise
                sleep(2)
        after = inventory()
        (folder / "postcheck").write_text(json.dumps(after, indent=2))
        assert (
            identity(baseline["cards"]) == identity(after["cards"])
            and after["aer"] == baseline["aer"]
        )
        for path in (go, ready):
            if exists(path):
                path.unlink()
        base.rmdir()
        print(
            "RESTORED drivers, UUIDs, persistence, kernel and both HTTP checks",
            flush=True,
        )
    (folder / "pass").write_text("ok\n")
    print("PASS LIVE", folder, flush=True)


def cancel(*_):
    global cancelled
    cancelled = True


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--auto-go",
        action="store_true",
        help="attach three real pane consumers and trigger after LIVE",
    )
    group.add_argument(
        "--cinema", action="store_true", help="SWARM_CINEMA EFI, automatic GOP take"
    )
    group.add_argument(
        "--check", action="store_true", help="preflight only, no service or PCI changes"
    )
    parser.add_argument("--media", type=Path, default=here / "media.json")
    args = parser.parse_args()
    args.media = args.media.resolve()
    auto = args.auto_go
    os.umask(0o077)
    if "RIG_RUN_DIR" not in os.environ:
        os.execvp(
            "rig-task",
            [
                "rig-task",
                "baremetal-swarm-ci",
                "--",
                sys.executable,
                "-Bu",
                str(Path(__file__).resolve()),
                # rig-task changes directory before re-executing us.
                "--media",
                str(args.media),
                *[
                    flag
                    for flag, enabled in (
                        ("--cinema", args.cinema),
                        ("--auto-go", auto),
                        ("--check", args.check),
                    )
                    if enabled
                ],
            ],
        )
    folder = Path(os.environ["RIG_RUN_DIR"]).resolve()
    assert folder.parent == Path("/mnt/nvme/projects/baremetal-swarm-ci/runs")
    assert os.getuid() == 1000
    os.chdir(folder)
    print("RUN", folder, flush=True)
    with (
        open(here / "stage.lock", "a") as lock,
        open(folder / "events.jsonl", "x", buffering=1) as events,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, cancel)
        manifest = json.loads(args.media.read_text())
        if not args.check:
            assert args.cinema == bool(manifest.get("cinema"))
        if args.cinema:
            # Three 1280x800 PPM files per tick through the capture deadline.
            assert shutil.disk_usage(folder).free >= 16 << 30
        iso = Path(manifest["dir"]) / "swarm.iso"
        for name in ["esp.iso", "swarm.iso"]:
            media = iso.parent / name
            assert not media.stat().st_mode & 0o222
            digest = sp.check_output(
                ["openssl", "dgst", "-sha256", "-r", str(media)], text=True
            ).split()[0]
            assert digest == manifest[name]
            record("media", str(media), digest)
        nodes = {n: Card(n, iso) for n in (1, 2, 3)}
        node1, node2, node3 = nodes.values()
        window()
