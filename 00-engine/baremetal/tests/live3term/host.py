# SPDX-License-Identifier: MIT
"""Host-specific allowlist, rollback journal and per-function VFIO transaction."""

import fcntl
import os
import re
import shutil
import socket
import subprocess as sp
import tempfile
import time
from pathlib import Path

root = Path("/sys/bus/pci")
ovmf = Path("/usr/share/OVMF")
original = ["nvidia", "snd_hda_intel"]


class Card:
    original = original

    def __init__(self, index, iso):
        self.index = index
        self.iso = iso
        self.bus, self.parent, g, self.uuid = {
            1: ("81", "0000:80:01.1", 33, "GPU-380969c1-e71b-2045-c193-fd5a8e398a19"),
            2: ("41", "0000:40:03.1", 50, "GPU-88c36ce2-6837-ea9e-d89a-d58def400bba"),
            3: ("c5", "0000:c0:03.1", 18, "GPU-f3f23280-5984-c476-1839-3c58cc305a02"),
        }[index]
        self.group = Path("/dev/vfio") / str(g)
        self.bdfs = tuple(f"0000:{self.bus}:00.{f}" for f in (0, 1))
        self.paths = [root / "devices" / b for b in self.bdfs]
        self.acl = False

    def launch(self, stack, streams):
        disk = self.iso
        tmp = Path(stack.enter_context(tempfile.TemporaryDirectory(dir="/dev/shm")))
        var = shutil.copyfile(ovmf / "OVMF_VARS_4M.fd", tmp / "vars.fd")
        cfg = tmp / "cfg"
        cfg.write_bytes(self.config)
        host, guest = socket.socketpair()
        stack.enter_context(host)
        bootcd = self.iso.parent / "esp.iso"
        for f in (bootcd, disk):
            assert not f.stat().st_mode & 0o222
        cmd = [
            "qemu-system-x86_64",
            "-machine",
            "pc-q35-jammy,accel=kvm",
            "-cpu",
            "host,host-phys-bits=on",
            "-global",
            "q35-pcihost.pci-hole64-size=128G",
            "-fw_cfg",
            "name=opt/ovmf/X-PciMmio64Mb,string=131072",
            "-smp",
            "1",
            "-m",
            "64G",
            "-nodefaults",
            "-display",
            "none",
            "-device",
            "VGA,addr=02.0",
            "-monitor",
            "none",
            "-serial",
            "stdio",
            "-no-reboot",
            "-drive",
            f"if=pflash,format=raw,readonly=on,file={ovmf}/OVMF_CODE_4M.fd",
            "-drive",
            f"if=pflash,format=raw,file={var}",
            "-drive",
            f"file={bootcd},media=cdrom,format=raw,readonly=on,if=ide,index=0",
            "-fw_cfg",
            f"name=opt/swarm,file={cfg}",
            "-netdev",
            f"socket,id=wire,fd={guest.fileno()}",
            "-device",
            f"e1000,romfile=,netdev=wire,mac=02:53:57:00:00:{self.index:02},addr=03.0",
            "-device",
            "pcie-root-port,id=rp1,addr=04.0,chassis=1",
            "-qmp",
            f"unix:{tmp}/qmp,server=on,wait=off",
        ]
        cmd += [
            "-drive",
            f"file={disk},format=raw,readonly=on,if=none,id=payload",
            "-device",
            "virtio-blk-pci,drive=payload,addr=05.0",
        ]
        cmd += [
            "-device",
            f"vfio-pci,host={self.bdfs[0]},bus=rp1,addr=00.0,multifunction=on,rombar=0",
            "-device",
            f"vfio-pci,host={self.bdfs[1]},bus=rp1,addr=00.1",
        ]
        with guest:
            proc = sp.Popen(
                cmd,
                pass_fds=[guest.fileno()],
                stdin=sp.PIPE,
                stdout=sp.PIPE,
                stderr=sp.PIPE,
            )
            streams.attach(proc)
        return (proc, tmp, host)

    def run(self, *args):
        return sp.check_output(args, text=True, timeout=35).strip()

    def read(self, p):
        return p.read_text().strip()

    def driver(self, p):
        return (p / "driver").resolve().name if (p / "driver").exists() else None

    def snapshot(self):
        return [
            dict(
                bdf=p.name,
                driver=self.driver(p),
                override=self.read(p / "driver_override"),
                reset=self.read(p / "reset_method")
                if (p / "reset_method").exists()
                else None,
                resources=self.read(p / "resource").splitlines()[:6],
                group=(p / "iommu_group").resolve().name,
            )
            for p in self.paths
        ]

    def units(self):
        return self.run(
            "systemctl",
            "--user",
            "show",
            "-p",
            "MainPID,SubState,ActiveState",
            "ruach-studio",
            "comfyui",
        )

    def cards(self):
        return self.run(
            "nvidia-smi",
            "--query-gpu=pci.bus_id,uuid,memory.used,persistence_mode",
            "--format=csv,noheader,nounits",
        )

    def errors(self):
        return [
            s
            for s in self.run("sudo", "-n", "dmesg").splitlines()
            if re.search(
                "Xid|AER:|PCIe Bus Error|IO_PAGE_FAULT|AMD-Vi: Event|fallen off the bus|NVRM:.*(error|fail)|vfio.*(fail|error|timeout|not ready)",
                s,
                re.IGNORECASE,
            )
        ]

    def counters(self):
        return {
            str(f): self.read(f)
            for p in self.paths + [self.paths[0].resolve().parent]
            for f in p.glob("aer_*")
        }

    def opened(self):
        info = self.read(
            Path("/proc/driver/nvidia/gpus") / self.bdfs[0] / "information"
        )
        assert self.uuid in info
        minor = re.search("Device Minor:.*?(\\d+)", info)[1]
        files = ["/dev/nvidia" + minor]
        for f in (self.paths[0] / "drm").iterdir():
            if (Path("/dev/dri") / f.name).exists():
                files.append("/dev/dri/" + f.name)
        for card in (self.paths[1] / "sound").glob("card*"):
            files.extend(map(str, Path("/dev/snd").glob("*C" + card.name[4:] + "*")))
        q = sp.run(
            ["sudo", "-n", "fuser", *files], text=True, capture_output=True, timeout=10
        )
        assert q.returncode == 0 or (q.returncode == 1 and (not q.stderr))
        return {
            pid: self.read(Path("/proc") / pid / "comm") for pid in q.stdout.split()
        }

    def preflight(self):
        assert __debug__
        assert not self.iso.stat().st_mode & 0o222
        assert (self.paths[0] / "device").read_text().strip() == "0x2204"
        assert self.read(self.paths[0] / "boot_vga") == "0"
        assert (
            self.read(Path("/sys/module/vfio/parameters/enable_unsafe_noiommu_mode"))
            == "N"
        )
        assert (
            self.read(
                Path("/sys/module/vfio_iommu_type1/parameters/allow_unsafe_interrupts")
            )
            == "N"
        )
        assert "pcie_acs_override" not in self.read(Path("/proc/cmdline"))
        assert (
            int(
                re.search("MemAvailable: +([0-9]+)", self.read(Path("/proc/meminfo")))[
                    1
                ]
            )
            > 136 * 1024 * 1024
        )
        assert set(
            f.name for f in (self.paths[0] / "iommu_group/devices").iterdir()
        ) == set(self.bdfs)
        assert self.paths[0].resolve().parent.name == self.parent
        assert set(
            f.name for f in self.paths[0].resolve().parent.glob("0000:??:??.?")
        ) == set(self.bdfs)
        assert f"secondary={self.bus}, subordinate={self.bus}" in self.run(
            "sudo", "-n", "lspci", "-vv", "-s", self.parent
        )
        assert self.read(self.paths[0] / "reset_method") in ("flr bus", "flr") and (
            not (self.paths[1] / "reset_method").exists()
        )
        s = self.snapshot()
        assert [d["driver"] for d in s] == original
        assert all(
            d["group"] == self.group.name and d["override"] == "(null)" for d in s
        )
        u = self.units()
        assert u.count("SubState=dead") == 2
        c = self.cards()
        assert c.count("GPU-") == 4
        target = self.run(
            "nvidia-smi",
            "-i",
            self.bdfs[0],
            "--query-gpu=uuid,display_active,persistence_mode,memory.used",
            "--format=csv,noheader,nounits",
        )
        assert target in (
            self.uuid + ", Disabled, Enabled, 0",
            self.uuid + ", Disabled, Enabled, 1",
        ), target
        assert self.uuid not in self.run(
            "nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"
        )
        for _ in range(10):
            try:
                handles = self.opened()
                if "nvidia-smi" not in handles.values():
                    break
                assert set(handles.values()) <= {"nvidia-persiste", "nvidia-smi"}, (
                    handles
                )
            except FileNotFoundError:
                pass
            time.sleep(0.15)
        else:
            raise RuntimeError("busy GPU handles")
        assert set(handles.values()) <= {"nvidia-persiste"}, handles
        return dict(
            pci=s,
            units=u,
            cards=c,
            errors=self.errors(),
            counters=self.counters(),
            open=handles,
        )

    def note(self, *args):
        print(time.monotonic(), *args, file=self.log)
        os.fsync(self.log.fileno())
        print(*args, flush=True)

    def write(self, path, value, rollback):
        self.note("WRITE", path, repr(value), "ROLLBACK", rollback)
        sp.run(
            ["sudo", "-n", "tee", str(path)],
            input=value + "\n",
            text=True,
            stdout=sp.DEVNULL,
            check=True,
            timeout=45,
        )

    def pm(self, mode):
        self.note("PM", self.bdfs[0], mode, "ROLLBACK restore enabled after rebind")
        self.note(
            self.run("sudo", "-n", "nvidia-smi", "-i", self.bdfs[0], "-pm", str(mode))
        )

    def check(self):
        if (
            self.errors() != self.before["errors"]
            or self.counters() != self.before["counters"]
        ):
            raise RuntimeError(("kernel event", self.errors(), self.counters()))
        if self.units() != self.before["units"]:
            raise RuntimeError("service changed")

    def driver_change(self, i, to):
        dev = self.paths[i]
        old = self.driver(dev)
        if old == to:
            return
        assert old in (None, original[i], "vfio-pci")
        if old is not None:
            self.write(
                dev / "driver/unbind", dev.name, f"bind {dev.name} to {original[i]}"
            )
            assert not self.driver(dev)
        self.write(
            root / "drivers" / to / "bind",
            dev.name,
            f"restore {dev.name} to {original[i]}",
        )
        assert self.driver(dev) == to

    def free(self):
        for _ in range(20):
            try:
                opened_now = self.opened()
                if not opened_now:
                    return
                assert set(opened_now.values()) <= {"nvidia-persiste", "nvidia-smi"}, (
                    opened_now
                )
            except FileNotFoundError:
                pass
            time.sleep(0.15)
        raise RuntimeError("open handles")

    def change(self):
        self.pm(0)
        self.free()
        if (
            self.bdfs[0] != "0000:c5:00.0"
            and self.read(self.paths[0] / "reset_method") != "flr"
        ):
            self.write(
                self.paths[0] / "reset_method",
                "flr",
                "kernel default after driver rebind",
            )
        assert self.read(self.paths[0] / "reset_method") == "flr"
        for p in self.paths:
            self.write(p / "driver_override", "vfio-pci", "clear override with newline")
        self.free()
        for i in [1, 0]:
            if not i:
                self.free()
                self.note("GPU and DRM handles empty before detachment")
            self.driver_change(i, "vfio-pci")
        self.note("vfio", self.snapshot())
        for _ in range(50):
            if self.group.exists():
                break
            time.sleep(0.1)
        assert self.group.exists()
        self.note(
            "ACL",
            self.group,
            "original",
            self.run("getfacl", "-cp", str(self.group)),
            "ROLLBACK remove temporary entry before unbind",
        )
        assert "user:alexey:" not in self.run("getfacl", "-cp", str(self.group))
        self.run("sudo", "-n", "setfacl", "-m", "u:alexey:rw", str(self.group))
        self.acl = True
        with open(self.group, "rb+", buffering=0) as f:
            import struct

            data = bytearray(struct.pack("II", 8, 0))
            fcntl.ioctl(f, 15207, data)
            flags = struct.unpack("II", data)[1]
            self.note("VFIO_GROUP_GET_STATUS", flags)
            assert flags == 1
        self.check()

    def restore(self):
        failures = []

        def step(label, action):
            self.note("RECOVER", label)
            try:
                action()
            except Exception as e:
                failures.append((label, str(e)))
                self.note("RECOVER error", label, repr(e))

        if self.group.exists():
            q = sp.run(
                ["sudo", "-n", "fuser", str(self.group)], capture_output=True, text=True
            )
            if self.acl:
                step(
                    "remove temporary ACL",
                    lambda: self.run(
                        "sudo", "-n", "setfacl", "-x", "u:alexey", str(self.group)
                    ),
                )
            assert q.returncode == 1 and (not q.stderr), (q.stdout, q.stderr)
            self.note("no group fd", str(self.group))
        if Path(self.name + ".hold").exists():
            raise RuntimeError("unsafe DMA, holding pair isolated")
        for i, p in enumerate(self.paths):
            if self.driver(p) == "vfio-pci":
                step(
                    "release " + p.name,
                    lambda: self.write(
                        p / "driver/unbind", p.name, "restore " + original[i]
                    ),
                )
        for i, p in enumerate(self.paths):
            step(
                "clear " + p.name,
                lambda: self.write(
                    p / "driver_override", "", "empty original override"
                ),
            )
        for i, p in enumerate(self.paths):
            step("rebind " + p.name, lambda: self.driver_change(i, original[i]))
        step("restore persistence", lambda: self.pm(1))
        if self.bdfs[0] != "0000:c5:00.0" and self.before["pci"][0]["reset"] != "flr":
            step(
                "restore kernel default",
                lambda: self.write(
                    self.paths[0] / "reset_method", "default", "kernel reprobe only"
                ),
            )
        current = self.snapshot()
        self.note("post-rebind", current, "recovery errors", failures)
        expected = [dict(row) for row in self.before["pci"]]
        assert current[0]["reset"] in ("flr", expected[0]["reset"])
        expected[0]["reset"] = current[0]["reset"]
        assert current == expected
        assert not self.group.exists()
        self.note("restored", self.cards(), self.units(), self.errors())
        assert self.uuid in self.run(
            "nvidia-smi",
            "-i",
            self.bdfs[0],
            "--query-gpu=uuid",
            "--format=csv,noheader",
        )
        self.check()
        return failures
