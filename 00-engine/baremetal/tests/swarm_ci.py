#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""CPU-only KVM gate. Run from baremetal after make SWARM_SIM=1 NASMFLAGS=-DSWARM_CI."""
import argparse
import contextlib
import hmac
import os
from pathlib import Path
import selectors
import shutil
import socket
import struct
import subprocess as sp
import tempfile
from time import monotonic as now

OVMF = Path('/usr/share/OVMF')
def ovmf_fd(name):
    for cand in (OVMF/f'{name}_4M.fd', OVMF/f'{name}.fd'):
        if cand.exists():
            return cand
    raise FileNotFoundError(name)
BC = bytes([255])*6
FIELDS = ('ms dd frames bad overflow busy residual rechecks peak max_gap probes last missing '
          'accepted rejected skipped rendered stale_age offline_age stack records tcbs p99').split()
for node in range(1,4):
    FIELDS.extend([f's{node}', f't{node}', f'q{node}'])


def mac(n):
    return bytes.fromhex('0253570000') + bytes([n])


def ip(n):
    return bytes([10,77,0,10+n])


def checksum(data):
    x = sum(struct.unpack(f'!{len(data)//2}H', data))
    while x > 65535:
        x = (x >> 16) + (x & 65535)
    return 65535-x


def packet(n, run, key, boot, seq, ident, fault=True):
    slot = n == 3 and fault
    msg = struct.pack('!4sBBBB16sQQ4s6sHHHII', b'SWM1',1,1+slot,n,1+slot,run,boot,seq,
                      ip(n),mac(n),8080,101 if slot else 0,12 if slot else 8,int(slot),
                      0xc88fa686 if slot else 0)
    msg += hmac.digest(key,b'SWM1-B'+msg,'sha256')[:16]
    return frame(n, msg, ident)


def frame(n, msg, ident):
    addr = ip(n) + BC[:4]
    hdr = struct.pack('!BBHHHBBH',69,0,28+len(msg),ident,0x4000,64,17,0)+addr
    hdr = hdr[:10]+struct.pack('!H',checksum(hdr))+addr
    udp = struct.pack('!HHHH',41435,41435,len(msg)+8,0)+msg
    ck = checksum(addr+b'\0\x11'+udp[4:6]+udp) or 65535
    return BC+mac(n)+b'\x08\0'+hdr+udp[:6]+struct.pack('!H',ck)+msg


def stop(proc):
    if proc.poll() is None:
        proc.terminate()
    try:
        rc = proc.wait(5)
    except sp.TimeoutExpired:
        proc.kill()
        proc.wait()
        raise
    print('reaped', proc.pid, rc, flush=True)
    assert rc in (0,-15)


class Lab:
    def __init__(self, order, stack):
        self.ids = order
        self.sel = stack.enter_context(selectors.DefaultSelector())
        self.stack = stack
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory(dir='/dev/shm')))
        self.run = os.urandom(16)
        self.key = os.urandom(32)
        self.keys = {(a,b):os.urandom(32) for a in order for b in order if a<b}
        self.mode = self.case = 0
        self.qmp = {}
        self.console = {}
        self.cpu = 'host'
        self.ready, self.stat, self.nic, self.buf, self.seq, self.boot = {}, {}, {}, {}, {}, {}
        self.start = now()
        self.post = set()
        self.sent = {n:0 for n in order}
        self.pending = {(n,p):[] for n in order for p in order if n != p}
        self.mute = set()
        self.stress = False
        self.probe = dict(self.sent)
        self.esp = self.root/'esp.img'
        with self.esp.open('wb') as f:
            f.truncate(8 << 20)
        sp.run(['mkfs.fat','-F','12',self.esp],check=True,stdout=sp.DEVNULL)
        sp.run(['mmd','-i',self.esp,'::EFI','::EFI/BOOT'],check=True)
        sp.run(['mcopy','-i',self.esp,'build/SWARM_SIM.EFI','::EFI/BOOT/BOOTX64.EFI'],check=True)

    def launch(self,n):
        folder = self.root/str(n)
        folder.mkdir()
        cfg = folder/'cfg'
        keys = b''.join(self.keys.get(tuple(sorted((n,p))), bytes(32)) for p in range(1,4))
        mode = 1 if self.mode == 3 and n != 3 else self.mode
        cfg.write_bytes(b'SWC2'+bytes([n,sum(1<<(k-1) for k in self.ids),int(n==3),mode])
                        +self.run+self.key+keys+bytes([self.case]))
        self.qmp[n] = folder/'control'
        vars_fd = shutil.copyfile(ovmf_fd('OVMF_VARS'),folder/'vars.fd')
        host,guest = socket.socketpair()
        self.nic[n] = self.stack.enter_context(host)
        with guest:
            proc = sp.Popen([
                'qemu-system-x86_64','-machine','q35,accel=kvm','-cpu',self.cpu,
                '-qmp',f'unix:{self.qmp[n]},server=on,wait=off',
                '-smp','1','-m','4096','-nodefaults','-display','none','-device','VGA',
                '-monitor','none','-serial','stdio','-no-reboot',
                '-drive',f'if=pflash,format=raw,readonly=on,file={ovmf_fd("OVMF_CODE")}',
                '-drive',f'if=pflash,format=raw,file={vars_fd}',
                '-drive',f'if=none,id=esp,readonly=on,format=raw,file={self.esp}',
                '-device','virtio-blk-pci,drive=esp,bootindex=1',
                '-fw_cfg',f'name=opt/swarm,file={cfg}',
                '-netdev',f'socket,id=wire,fd={guest.fileno()}',
                '-device',f'e1000,romfile=,netdev=wire,mac={mac(n).hex(":")}'],
                stdin=sp.PIPE, stdout=sp.PIPE, pass_fds=[guest.fileno()])
        self.console[n] = self.stack.enter_context(proc.stdin)
        self.stack.callback(stop,proc)
        host.settimeout(1)
        for fd in (host,proc.stdout):
            self.sel.register(fd,selectors.EVENT_READ,n)
            self.buf[fd] = b''

    def send(self,n,pkt):
        self.nic[n].sendall(struct.pack('!I',len(pkt))+pkt)
        self.sent[n] += 1

    def wire(self,n,pkt):
        assert pkt[6:12] == mac(n)
        if pkt[12:14] == b'\x08\0':
            boot, seq = struct.unpack_from('!QQ',pkt,66)
            assert boot and boot == self.boot.setdefault(n,boot)
            assert len(set(self.boot.values())) == len(self.boot)
            assert seq == self.seq.get(n,0)+1
            self.seq[n] = seq
            assert pkt == packet(n,self.run,self.key,boot,seq,int.from_bytes(pkt[18:20],'big'))
        else:
            assert pkt[12:14] == b'\x08\x06'
        for p in self.nic:
            if p == n or (p,n) in self.mute:
                continue
            if self.stress:
                self.pending[p,n].append(pkt)
            else:
                self.send(p,pkt)

    def serial(self,n,line):
        for secret in (self.key,*self.keys.values()):
            if secret in line or secret.hex().encode() in line.lower():
                raise AssertionError('key material on COM1')
        if b'SW STAT ' in line:
            values = list(map(int,line.split(b'SW STAT ')[1].split()))
            assert len(values) == len(FIELDS)
            row = dict(zip(FIELDS,values))
            assert row[f's{n}'] == 0
            self.stat[n] = row
        elif b'SW READY' in line:
            assert f'SW READY 8086:100E {n}'.encode() in line
            assert n not in self.ready
            self.ready[n] = now()
            print(n,'READY',round(now()-self.start,3),flush=True)
        elif b'SW OFFLINE' in line:
            raise RuntimeError(f'node {n} offline')
        elif b'SWARM CPU_SIM post-EBS' in line:
            self.post.add(n)
            print(n,'post-EBS',flush=True)
        elif b'FAIL' in line or b'EXCEPTION' in line:
            raise RuntimeError(line[:120])

    def pump(self,seconds):
        for key,_ in self.sel.select(max(0,seconds)):
            fd,n = key.fileobj,key.data
            data = os.read(fd.fileno(),65536)
            if not data:
                raise RuntimeError(f'node {n} exited')
            b = self.buf[fd]+data
            if fd is self.nic[n]:
                while len(b)>=4:
                    size = int.from_bytes(b[:4],'big')
                    assert 14<=size<=1518
                    if len(b)<size+4:
                        break
                    self.wire(n,b[4:4+size])
                    b = b[4+size:]
            else:
                while b'\n' in b:
                    line,b = b.split(b'\n',1)
                    self.serial(n,line)
            self.buf[fd] = b

    def until(self,pred,timeout):
        deadline = now()+timeout
        while not pred():
            if now()>=deadline:
                raise TimeoutError((self.ready,self.stat))
            self.pump(deadline-now())

    def discovery(self):
        for n in self.ids:
            self.launch(n)
            self.until(lambda: n in self.ready,45)
        self.until(lambda: all(self.stat.get(n,{}).get(f's{p}') == 1
                               for n in self.ids for p in self.ids if n!=p),3)
        delta = now()-max(self.ready.values())
        assert self.post == set(self.ids)
        assert delta<=3
        assert all(sum(row[f's{k}']==1 for k in range(1,4))==len(self.ids)-1
                   for row in self.stat.values())
        print('SEEN',self.ids,round(delta,4),self.stat,flush=True)

    def liveness(self):
        # Observe the owner from the doctor. Freeze just this direction.
        self.mute.add((1,3))
        frozen = self.seq[3]
        self.until(lambda: self.stat[1]['q3']==frozen,2)
        before = self.stat[1]
        boot = self.boot[3]
        seq = frozen
        good = packet(3,self.run,self.key,boot,seq+100,1)
        broken = good[42:-1] + bytes([good[-1]^1])
        tests = [
            packet(3,self.run,self.key,boot,seq,1),
            packet(3,bytes(16),self.key,boot,seq+100,1),
            good[:6]+mac(2)+good[12:],
            frame(3,good[42:-2],1),
            frame(3,broken,1),
            good[:40]+bytes(2)+good[42:],
            good[:24]+bytes(2)+good[26:],
            packet(1,self.run,self.key,self.boot[1],999,1),
        ]
        for pkt in tests:
            self.send(1,pkt)
        self.until(lambda: self.stat[1]['dd']>=before['dd']+len(tests),2)
        assert self.stat[1]['rejected'] >= before['rejected']+7
        for state, field, limit in [(2,'stale_age',3000),(3,'offline_age',6000)]:
            self.until(lambda: self.stat[1]['s3']==state,4.5)
            row = self.stat[1]
            assert (row['q3'],row['t3']) == (seq,before['t3'])
            assert limit<=row[field]<=limit+row['max_gap']
            print(field,row[field], 'seen_ms unchanged',row['t3'])
        self.mute.clear()
        self.until(lambda: self.stat[1]['s3']==1 and self.stat[1]['q3']>seq,2)
        self.mute.add((1,3))
        last = self.seq[3]
        self.until(lambda: self.stat[1]['q3']==last,2)
        seen = self.stat[1]['t3']
        self.send(1,packet(3,self.run,self.key,boot^1,last+1,1))
        self.until(lambda: self.stat[1]['s3']==4,2)
        row_before = self.stat[1]["dd"]
        self.mute.clear()
        self.until(lambda: self.stat[1]['dd']>row_before+1,3)
        assert (self.stat[1]['s3'],self.stat[1]['q3'],self.stat[1]['t3']) == (4,last,seen)
        print('negative=8 same boot recovered, changed boot REJOIN_REQUIRED',flush=True)

    def numbered(self,n,p):
        self.probe[n] += 1
        return BC+mac(p)+b'\x88\xb5'+struct.pack('<Q',self.probe[n])+bytes(42)

    def fresh(self):
        # No traffic delivered between final burst and the counter snapshot.
        stamps = {n:r['ms'] for n,r in self.stat.items()}
        self.until(lambda: all(self.stat[n]['ms']>stamps[n]+550 for n in self.ids),2)

    def load(self,seconds):
        self.stress = True
        self.fresh()
        base, sent = self.stat.copy(),self.sent.copy()
        start = now()
        bursts = round(seconds/0.16)
        for i in range(bursts):
            due = start+i*0.16
            while now()<due:
                self.pump(due-now())
            assert now()-due<0.1, 'host dispatch late'
            for n in self.ids:
                for p in self.ids:
                    if n == p:
                        continue
                    # Each peer contributes 16 frames/160ms, including real beacons.
                    pending = self.pending[n,p]
                    assert len(pending)<=16
                    for pkt in pending:
                        self.send(n,pkt)
                    for _ in range(16-len(pending)):
                        self.send(n,self.numbered(n,p))
                    pending.clear()
            if (i+1)%375==0:
                print('stress seconds',round(now()-start,2),'bursts',i+1,flush=True)
        while now()<start+seconds:
            self.pump(start+seconds-now())
        elapsed = now()-start
        self.fresh()
        results = [(n,row,self.sent[n]-sent[n],
                    {k:row[k]-base[n][k] for k in FIELDS})
                   for n,row in sorted(self.stat.items())]
        for n,row,count,delta in results:
            print('stress',n,'host_s',round(elapsed,3),'offered',count,'delta',delta,
                  'end',row,flush=True)
        for n,row,count,delta in results:
            assert count == bursts*32 == delta['dd'] == delta['frames']
            assert count == delta['probes'] + delta['accepted']
            assert row['last'] == self.probe[n] == row['probes']
            assert all(row[k]==0 for k in ['bad','overflow','busy','missing','skipped','residual'])
            assert row['max_gap']<=100 and delta['rendered']>0
            assert all(row[f's{p}']==1 for p in self.ids if p!=n)
        self.stress = False
        for (n,p),queue in self.pending.items():
            for pkt in queue:
                self.send(n,pkt)
            queue.clear()

    def overload(self):
        # Offer faster than the socket can accept. Drop at userspace switch
        # on EAGAIN. Never discard a partial stream header.
        n = 1
        sock = self.nic[n]
        sock.setsockopt(socket.SOL_SOCKET,socket.SO_SNDBUF,4096)
        start = self.stat[n]
        drops = 0
        sock.setblocking(False)
        try:
            for _ in range(50000):
                buf = struct.pack('!I',64)+self.numbered(n,3)
                try:
                    written = sock.send(buf)
                except BlockingIOError:
                    drops += 1
                    continue
                assert written==len(buf)
        finally:
            sock.settimeout(1)
        self.send(n,self.numbered(n,3))
        self.until(lambda: self.stat[n]['last']==self.probe[n],5)
        self.until(lambda: self.stat[n]['q3']>start['q3'],3)
        row = self.stat[n]
        lost = 50001 - (row['probes']-start['probes'])
        print('overload offered=50001 hub_drops',drops,'lost',lost,
              'discontinuities',row['missing'],'RXO',row['overflow'],'recovered',row['q3'])
        assert lost>=drops and lost>0 and row['missing']>0 and row['s3']==1


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seconds',type=int,default=600)
    args = parser.parse_args()
    if not __debug__ or args.seconds<1:
        raise SystemExit('Enable assertions and use positive seconds')
    for order in ((3,1),(2,1,3)):
        with contextlib.ExitStack() as stack:
            lab = Lab(order,stack)
            lab.discovery()
            if len(order)==2:
                lab.liveness()
            else:
                lab.load(args.seconds)
                lab.overload()
    print('KVM PASS',args.seconds)
