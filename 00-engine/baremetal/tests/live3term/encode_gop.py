# SPDX-License-Identifier: MIT
"""Encode all actual GOP samples in a completed run, with lossless RGB."""

import json
import subprocess
import sys
from pathlib import Path


def encode(run):
    events = [
        json.loads(line) for line in (run / "events.jsonl").read_text().splitlines()
    ]
    (counts,) = [e[2] for e in events if e[1] == "GOP_END"]
    for n, count in enumerate(counts, 1):
        stamps = [e[3:] for e in events if e[1:3] == ["frame", n]]
        assert [e[0] for e in stamps] == list(range(count))
        print(
            n,
            count,
            "max late (ms)",
            max(end - due for _, due, _, end in stamps) * 1000,
        )
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-nostdin",
                "-n",
                "-framerate",
                "25",
                "-i",
                str(run / f"node{n}.gop/%05d.ppm"),
                "-frames:v",
                str(count),
                "-c:v",
                "libx264rgb",
                "-threads",
                "8",
                "-crf",
                "0",
                "-preset",
                "veryfast",
                "-movflags",
                "+faststart",
                str(run / f"node{n}_gop.mp4"),
            ],
            check=True,
        )


if __name__ == "__main__":
    encode(Path(sys.argv[1]))
