# SPDX-License-Identifier: MIT
"""Isolated userspace switch. Verify the actual directed SWM1 requests and replies."""

import hashlib
import hmac
import json
import os
import selectors
import struct
from collections import Counter, defaultdict
from time import monotonic as now

FIELDS = [
    "ms",
    "dd",
    "frames",
    "bad",
    "overflow",
    "busy",
    "residual",
    "rechecks",
    "peak",
    "max_gap",
    "probes",
    "last",
    "missing",
    "accepted",
    "rejected",
    "skipped",
    "rendered",
    "stale_age",
    "offline_age",
    "stack",
    "records",
    "tcbs",
    "p99",
]
for node in range(1, 4):
    FIELDS.extend([f"s{node}", f"t{node}", f"q{node}"])


def mac(n):
    return bytes.fromhex("0253570000") + bytes([n])


def ip(n):
    return bytes([10, 77, 0, 10 + n])


def checksum(data):
    x = sum(struct.unpack(f"!{len(data) // 2}H", data))
    while x > 65535:
        x = (x >> 16) + (x & 65535)
    return 65535 - x


class Wire:
    def __init__(self, ids, stack, log_event, cinema=False):
        self.cinema = cinema
        self.log_event = log_event
        self.ids = ids
        self.sel = stack.enter_context(selectors.DefaultSelector())
        self.run = os.urandom(16)
        self.key = os.urandom(32)
        self.keys = {(a, b): os.urandom(32) for a in ids for b in ids if a < b}
        self.ready, self.nic, self.buf, self.seq, self.boot = {}, {}, {}, {}, {}
        self.sent = {n: 0 for n in ids}
        self.fault = self.healed = None
        self.dialog = {}
        self.notes = {}
        self.patch = None
        self.requests, self.responses, self.started = {}, {}, {}
        self.latest, self.last_ask = {}, {}
        self.count = Counter()
        self.latency = []
        self.status_flows = set()
        self.completed = []
        self.max_delay = 0
        self.held = {}
        self.status = {}
        self.chat = set()
        self.cross = set()
        self.frame_times = defaultdict(list)
        self.credit = {}
        self.queue = defaultdict(list)
        self.peak = 0

    def send(self, n, pkt):
        self.nic[n].sendall(struct.pack("!I", len(pkt)) + pkt)
        self.sent[n] += 1

    def http(self, n, p, data, sport, dport):
        header, body = data.split(b"\r\n\r\n")
        assert len(header) + 4 <= 512 and len(body) <= 768 and len(data) <= 1280
        first, *lines = header.split(b"\r\n")
        fields = dict(x.split(b": ", 1) for x in lines)
        assert len(fields) == len(lines) and fields[b"Connection"] == b"close"
        assert not any(x.lower().startswith(b"access-control") for x in fields)
        assert len(body) == int(fields.get(b"Content-Length", 0))
        x = fields[b"X-Swarm"]
        a, b, c, d, e = x.split(b"/")
        src, dst = int(a), int(b)
        assert int(c, 16) == self.boot[src] and int(d, 16) == self.boot[dst]
        seq = int(e, 16)
        key = self.keys[tuple(sorted((src, dst)))]
        pair = src, dst
        obj = json.loads(body) if body else {}
        if dport == 8080:
            assert pair == (n, p)
            method, path, version = first.split()
            assert (
                version == b"HTTP/1.1"
                and fields[b"Host"] == f"10.77.0.1{p}:8080".encode()
            )
            msg = (
                b"SWM1-Q"
                + self.run
                + struct.pack(
                    "!BBQQQBB",
                    n,
                    p,
                    int(c, 16),
                    int(d, 16),
                    seq,
                    {b"GET": 1, b"POST": 2}[method],
                    len(path),
                )
                + path
                + ip(p)
                + struct.pack("!HH", 8080, len(body))
                + body
            )
            tag = hmac.digest(key, msg, "sha256")[:16].hex().encode()
            assert fields[b"Authorization"] == b"Bearer " + tag
            self.record("request", n, p, path, obj, seq)
            record = (hashlib.sha256(msg).digest(), path, obj)
            if x in self.requests:
                assert self.requests[x] == record
                self.count["retry"] += 1
                return
            assert seq == self.latest.get(pair, 0) + 1
            self.latest[pair] = seq
            self.requests[x] = record
            if path == b"/swarm/msg":
                kind = obj["kind"]
                assert (obj["from"], obj["to"]) == pair
                self.count[pair, kind] += 1
                if kind == "ask":
                    assert obj["hops"] == 1 and obj["reply_to"] == 0
                    assert now() - self.last_ask.get(pair, -100) > 4.95
                    self.last_ask[pair] = now()
                    if any(a == p and b == n for a, b, _ in self.chat):
                        self.cross.add(tuple(sorted(pair)))
                    self.chat.add((n, p, obj["id"]))
                elif kind == "reply":
                    assert obj["hops"] == 0
                    self.chat.remove((p, n, obj["reply_to"]))
                else:
                    assert kind in ("sos", "result") or (self.cinema and kind == "note")
            return
        assert sport == 8080 and pair == (p, n)
        digest, path, request = self.requests[x]
        code = int(first.split()[1])
        msg = b"SWM1-R" + digest + struct.pack("!HH", code, len(body)) + body
        assert (
            fields[b"X-Swarm-Auth"]
            == hmac.digest(key, msg, "sha256")[:16].hex().encode()
        )
        if x in self.responses:
            assert self.responses[x] == data
            return
        self.record("response", n, p, path, obj, seq)
        self.responses[x] = data
        if path == b"/swarm/status":
            assert code == 200 and obj["id"] == n and obj["profile"] == "Qwen4-35B-A3B"
            assert (
                not obj["sim"]
                and obj["model_ready"]
                and 0 < obj["die_c"] < 88
                and obj["temp_src"] == "bar0"
            )
            self.status[p, n] = obj
            self.latency.append(1000 * (now() - self.started[p, n, dport]))
            self.status_flows.add((p, n, dport))
        elif path == b"/swarm/msg":
            assert code == 202 and obj == {"id": request["id"], "queued": True}, (
                pair,
                code,
                request["kind"],
            )
            self.count[pair, "accepted"] += 1
        elif path == b"/swarm/patch":
            assert (
                code == 202
                and obj["request_sha"]
                == hashlib.sha256(
                    json.dumps(request, separators=(",", ":")).encode()
                ).hexdigest()
            )
            self.count["patch"] += 1

    def wire(self, n, pkt):
        assert pkt[6:12] == mac(n)
        if pkt[12:14] == b"\x08\x06":
            dest = [p for p in self.nic if p != n]
        elif pkt[23] == 17:
            assert len(pkt) == 122 and pkt[42:46] == b"SWM1"
            boot, seq = struct.unpack_from("!QQ", pkt, 66)
            assert boot == self.boot.setdefault(n, boot) and boot
            assert seq == self.seq.get(n, 0) + 1
            self.seq[n] = seq
            assert (
                pkt[106:]
                == hmac.digest(self.key, b"SWM1-B" + pkt[42:106], "sha256")[:16]
            )
            dest = [p for p in self.nic if p != n]
        else:
            p = pkt[5]
            assert pkt[:6] == mac(p) and p in self.ids and p != n and pkt[23] == 6
            assert pkt[26:34] == ip(n) + ip(p) and not checksum(pkt[14:34])
            tcp = pkt[34 : 14 + int.from_bytes(pkt[16:18], "big")]
            assert not checksum(
                pkt[26:34] + struct.pack("!HH", 6, len(tcp)) + tcp + bytes(len(tcp) % 2)
            )
            sport, dport = struct.unpack_from("!HH", tcp)
            if tcp[13] & 1 and (n, p, sport) in self.status_flows:
                self.completed.append(1000 * (now() - self.started[n, p, sport]))
                self.status_flows.remove((n, p, sport))
            if tcp[13] == 2:
                self.started.setdefault((n, p, sport), now())
            data = tcp[(tcp[12] >> 4) * 4 :]

            if data:
                self.http(n, p, data, sport, dport)
            dest = [p]
        for p in dest:
            self.queue[n, p].append(pkt)
            self.peak = max(self.peak, len(self.queue[n, p]))
        self.drain()

    # Within A4 use the same 100 frames/s, a tighter four-frame burst.
    def drain(self):
        # An earlier VM can emit beacons before a peer has initialized
        # its e1000. Hold them until every RX ring is live.
        if len(self.ready) != 3:
            return 0.005
        wait = 1
        for pair, items in self.queue.items():
            while items:
                t = now()
                prev, credit = self.credit.get(pair, (t, 4))
                credit = min(4, credit + (t - prev) * 100)
                if credit < 1:
                    wait = min(wait, (1 - credit) / 100)
                    break
                self.credit[pair] = (t, credit - 1)
                self.frame_times[pair].append(t)
                self.send(pair[1], items.pop(0))
                self.log_event("delivery", pair, self.sent[pair[1]])
        return wait

    def record(self, kind, n, p, path, obj, seq):
        self.log_event(kind, n, p, path.decode(), obj, seq)
        if kind == "request":
            if path == b"/swarm/patch":
                self.patch = obj
            if path == b"/swarm/msg":
                if obj["kind"] == "note":
                    self.notes[n, p] = bytes.fromhex(obj["text_hex"])
                self.dialog[obj["kind"]] = (n, p, bytes.fromhex(obj["text_hex"]))
        if kind == "response" and path == b"/swarm/status":
            if n == 3 and p == 2:
                if obj["health"] == "FAULT":
                    self.fault = obj
                if obj["health"] == "HEALED":
                    self.healed = obj

    def parse(self, wait):
        for key, mask in self.sel.select(min(wait, self.drain())):
            n = key.data
            part = key.fileobj.recv(65536)
            assert part, ("network closed", n)
            buf = self.buf[n] + part
            while len(buf) >= 4:
                size = int.from_bytes(buf[:4], "big")
                assert 14 <= size <= 1522
                if len(buf) < 4 + size:
                    break
                self.wire(n, buf[4 : 4 + size])
                buf = buf[4 + size :]
            self.buf[n] = buf
        self.drain()
