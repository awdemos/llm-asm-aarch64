#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Render one live UART stream without a playback clock or a file input."""

import argparse
import codecs
import os
import shutil
import socket
import stat
import sys
import unicodedata
from pathlib import Path

ROLES = {1: ("DOCTOR", 2, "81"), 2: ("WITNESS", 1, "41"), 3: ("OWNER", 3, "c5")}
HEALTH = {1: "HEALTHY", 2: "FAULT", 3: "PATCHING", 4: "HEALED", 5: "FAILED"}
TAGS = {
    "D": "DIAGNOSIS",
    "Q": "VERIFICATION QUESTION",
    "R": "RAM PATCH REPORT",
    "S": "SMOKE",
    "B": "LIVE DECODE",
}
RESET = "\033[0m"


def ink(rgb, index):
    r, g, b = bytes.fromhex(rgb)
    return f"\033[38;5;{index}m\033[38;2;{r};{g};{b}m"


ICE = ink("68d6ff", 81)
LIME = ink("57efad", 84)
GOLD = ink("ffcc66", 221)
RED = ink("ff686e", 203)
DIM = ink("92a6be", 109)
TEXT = ink("e8effa", 255)
VIOLET = ink("c1abff", 147)
BOLD = "\033[1m"


def safe(s):
    # Never let a token or network peer control the terminal, including bidi.
    return "".join(c if c == "\n" or c.isprintable() else " " for c in s)


def width(c):
    return (
        0
        if unicodedata.combining(c)
        else 1 + (unicodedata.east_asian_width(c) in ("W", "F"))
    )


def split(s, w, words=False):
    line = ""
    size = 0
    for c in s:
        if c == "\n":
            yield line
            line, size = "", 0
            continue
        if size + width(c) > w:
            cut = line.rfind(" ") + 1 if words and c != " " else 0
            cut = cut or len(line)
            yield line[:cut].rstrip()
            line = line[cut:]
            size = sum(map(width, line))
            if not line and c == " ":
                continue
        line += c
        size += width(c)
    yield line


class Pane:
    def __init__(self, n):
        self.n = n
        self.role, self.gpu, self.bus = ROLES[n]
        self.accent = {1: ICE, 2: VIOLET, 3: GOLD}[n]
        self.rows = []
        self.prior = {}
        self.dec = codecs.getincrementaldecoder("utf-8")("replace")
        self.tag = None
        self.t = None
        self.verified = False
        self.expression = ""
        self.candidate = ""
        self.pass_count = 0
        self.bg = ""
        self.state = ""
        self.tok = 0
        self.complete = False

    def line(self, c, s):
        self.rows.append((c, s))

    def badge(self, c, s):
        self.tag = None
        self.line(c, "")
        self.line(c + BOLD, "[ " + s + " ]")

    def token(self, tag, raw):
        if tag != self.tag:
            self.dec.reset()
            if tag != "B":
                self.badge(self.accent, "QWEN4-35B-A3B  /  " + TAGS[tag])
                self.line(TEXT, "")
            self.tag = tag
        s = safe(self.dec.decode(raw))
        self.tok += 1
        if tag == "B":
            self.bg += s.replace("\n", " ")
        else:
            self.rows[-1] = (TEXT, self.rows[-1][1] + s)

    def record(self, raw):
        if not raw.startswith(b"SW "):
            return
        p = raw.decode("ascii", "replace").split()
        if len(p) < 2:
            return
        k = p[1]
        if k == "TEL":
            assert int(p[2]) == self.n
            self.t = tuple(map(int, p[3:14]))
            self.crc = p[14]
            self.state = HEALTH.get(self.t[1], "BOOT")
            if not self.rows and self.t[0] == 2:
                self.line(self.accent + BOLD, "[ LIVE  /  2 PEERS  /  SIGNED HTTP ]")
        elif k == "GO":
            self.expression = " ".join(p[3:]).partition("return ")[2].partition(";")[0]
            self.badge(RED, "FAULT  /  TPS BAR")
            self.line(TEXT, " ".join(p[3:]))
            self.line(RED, p[2] + " / 2501 inputs failed")
        elif k == "TOK":
            self.token(p[2], bytes.fromhex(p[4]) if len(p) == 5 else b"")
        elif k in ("TX", "RX"):
            kind, peer = p[2].upper(), int(p[3])
            rx = k == "RX"
            color = {"SOS": RED, "PATCH": GOLD, "RESULT": LIME, "REPLY": LIME}.get(
                kind, VIOLET
            )
            label = (
                ("<<< RX " if rx else ">>> TX ")
                + kind
                + ("  <-  " if rx else "  ->  ")
                + f"NODE {peer:02}"
            )
            self.badge(color, label + ("  /  HMAC OK" if rx else ""))
            if rx and len(p) > 4:
                body = safe(bytes.fromhex(p[4]).decode("utf8", "replace"))
                if kind == "PATCH":
                    self.candidate = body
                    self.state = "PATCHING"
                if kind == "SOS":
                    body = body.replace(" x:want:got", "\nx:want:got")
                self.line(TEXT, body)
                if kind == "REPLY":
                    self.complete = True
        elif k == "COMPILING":
            self.badge(GOLD, "PATCHING  /  COMPILING BANK " + p[2])
        elif k == "TEST":
            fwd, rev = map(int, p[2:4])
            passed = fwd == rev == 2501
            if passed:
                self.pass_count = fwd
            self.line(
                LIME if passed else RED,
                f"FORWARD {fwd}/2501   /   REVERSE {rev}/2501    "
                + ("PASS" if passed else "FAIL"),
            )
        elif k == "SWAP":
            self.expression = self.candidate
            self.line(
                ICE + BOLD, f"SWAP  {p[2]} -> {p[3]}   /   CRC32  {p[4]} -> {p[5]}"
            )
        elif k == "HEALED":
            self.state = "HEALED"
            self.badge(
                LIME,
                f"HEALED  /  SAMPLE {p[2]}  /  {int(p[3]) / 10:.1f} tok/s  /  BAR {p[4]}%",
            )
        elif k == "VERIFIED":
            self.verified = True
            self.badge(LIME, "VERIFIED  /  INDEPENDENT HMAC CHECK")
            self.line(
                TEXT,
                f"NODE 03   GEN {p[2]}   CRC32 {p[3]}   {int(p[4]) / 10:.1f} tok/s   BAR {p[5]}%",
            )
        elif k == "ANSWER" and int(p[4]):
            self.badge(RED, "REJECTED  /  " + p[4])
        elif k == "NO-GO":
            self.badge(RED, safe(" ".join(p[1:])))
        else:
            return
        self.draw()

    def view(self, w, h):
        title = f"NODE {self.n:02}  ·  {self.role}   │   GPU {self.gpu}  RTX 3090 ({self.bus}:00.0)   │   UEFI x86-64 ASM  (0% Linux)"
        out = [(self.accent + BOLD, title)]
        if not self.t:
            return out
        peers, health, temp, busy, used, total, tps, bar, sample, age, infer = self.t
        state = "VERIFIED" if self.verified else self.state
        color = (
            RED
            if state in ("FAULT", "FAILED")
            else GOLD
            if state == "PATCHING"
            else LIME
        )
        speed = f"{tps / 10:.1f} tok/s" if infer == 2 else f"last {tps / 10:.1f} tok/s"
        out.append(
            (
                color + BOLD,
                f"{state}  │  DIE {temp}°C  │  VRAM {used / 1024:.1f}/{total / 1024:.1f} GiB  │  {speed}  │  CRC {self.crc}",
            )
        )
        out.append(
            (
                DIM,
                f"PGRAPH {busy:3}%   /   peers {peers}/2   /   sample {sample}   /   age {age} ms   /   COM1",
            )
        )
        if self.n == 3:
            cells = bar // 5
            label = (
                (
                    "LIVE"
                    if self.state == "HEALED"
                    else "SWAP"
                    if self.pass_count
                    else "BUG"
                )
                + "  "
                + self.expression
                if self.expression
                else ""
            )
            if self.pass_count:
                label += f"   {self.pass_count}/2501 PASS"
            out.append(
                (
                    color + BOLD,
                    "TPS BAR  ["
                    + "█" * cells
                    + "░" * (20 - cells)
                    + f"] {bar:3}%   "
                    + label,
                )
            )
        out.append((DIM, "─" * w))
        if self.n == 3:
            out.append((self.accent, "QWEN4-35B-A3B  /  THROUGHPUT DECODE"))
            # Retire whole rows only. Cutting one character off per byte
            # would pan the background sideways during the diagnosis.
            visible = list(split(self.bg, w, words=True))[-3:]
            self.bg = "\n".join(visible)
            out.extend((DIM, line) for line in visible + [""] * (3 - len(visible)))
            out.append((DIM, "─" * w))
        body = [(c, v) for c, s in self.rows for v in split(s, w, words=True)]
        if self.complete:
            body.extend(
                [
                    (LIME, ""),
                    (LIME + BOLD, "[ REPLY AUTHENTICATED  /  DIALOG COMPLETE ]"),
                ]
            )
        count = max(1, h - len(out) - 2)
        out.extend(body[-count:])
        out.extend([(DIM, "")] * (h - 2 - len(out)))
        out.append((DIM, "─" * w))
        out.append(
            (
                self.accent,
                f"Qwen4-35B-A3B   /   {self.tok} tokens received   /   SWM1   /   bare metal",
            )
        )
        return out

    def draw(self):
        w, h = shutil.get_terminal_size((92, 46))
        w = max(1, w - 2)
        pending = []
        for i, (color, s) in enumerate(self.view(w, h)[:h], 1):
            s = next(split(s, w))
            if self.prior.get(i) != (color, s):
                self.prior[i] = (color, s)
                pending.append(f"\033[{i};2H{color}{s}{RESET}\033[K")
        if pending:
            sys.stdout.write("".join(pending))
            sys.stdout.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--node", required=True, type=int, choices=ROLES)
    parser.add_argument("--stream", required=True, type=Path)
    args = parser.parse_args()
    mode = args.stream.stat().st_mode
    if stat.S_ISSOCK(mode):
        stream = socket.socket(socket.AF_UNIX)
        stream.connect(str(args.stream))
    elif stat.S_ISFIFO(mode):
        stream = args.stream.open("rb", buffering=0)
    else:
        parser.error("expected live socket or FIFO")
    pane = Pane(args.node)
    sys.stdout.reconfigure(encoding="utf-8")
    with stream:
        print("\033[?25l\033[2J", end="", flush=True)
        try:
            buf = b""
            while True:
                chunk = os.read(stream.fileno(), 8192)
                if not chunk:
                    break
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    pane.record(line.rstrip(b"\r"))
                if len(buf) > 16384:
                    raise ValueError("COM1 framing")
        finally:
            print(RESET + "\033[?25h", flush=True)


if __name__ == "__main__":
    main()
