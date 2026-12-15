#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Observe real SWM1 HTTP exchanges at the socketpair switch."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import hashlib
import hmac
import json
import math
import struct
from swarm_ci import Lab, now, mac, ip, checksum


class Network(Lab):
    def __init__(self, ids, stack, mode=2, case=0):
        super().__init__(ids,stack)
        self.mode, self.case = mode,case
        self.requests, self.responses, self.started = {},{},{}
        self.latest, self.last_ask, self.answers = {},{},{}
        self.count = Counter()
        self.latency = []
        self.status = {}
        self.chat = set()
        self.cross = set()
        self.frame_times = defaultdict(list)
        self.events = []
        self.live = False
        self.block = set()
        self.drop = False
        self.lost = False
        self.quiet = False

    def start_all(self):
        for n in self.ids:
            self.launch(n)
        self.until(lambda: len(self.ready)==len(self.ids),45)
        self.until(lambda: all(self.stat.get(n,{}).get(f's{p}')==5
                               for n in self.ids for p in self.ids if n!=p),5)
        self.live = True
        elapsed = now()-max(self.ready.values())
        assert elapsed<=5 and self.post==set(self.ids)
        print('LIVE',self.ids,round(elapsed,4),flush=True)

    def serial(self,n,line):
        if b'SW EVENT ' in line:
            event = line.split(b'SW EVENT ')[1].decode('ascii')
            self.events.append((now(),n,event))
            print(n,event,flush=True)
            return
        super().serial(n,line)
        if self.live and self.mode==2:
            assert not self.stat[n]['offline_age']
            assert all(self.stat[n][f's{p}']==5 for p in self.ids if p!=n)

    def http(self,n,p,data,sport,dport):
        header,body = data.split(b'\r\n\r\n')
        assert len(header)+4<=512 and len(body)<=768 and len(data)<=1280
        first,*lines = header.split(b'\r\n')
        fields = dict(x.split(b': ',1) for x in lines)
        assert len(fields)==len(lines) and fields[b'Connection']==b'close'
        assert not any(x.lower().startswith(b'access-control') for x in fields)
        assert len(body)==int(fields.get(b'Content-Length',0))
        x = fields[b'X-Swarm']
        a,b,c,d,e = x.split(b'/')
        src,dst = int(a),int(b)
        assert int(c,16)==self.boot[src] and int(d,16)==self.boot[dst]
        seq = int(e,16)
        key = self.keys[tuple(sorted((src,dst)))]
        pair = src,dst
        obj = json.loads(body) if body else {}
        if dport==8080:
            assert pair==(n,p)
            method,path,version = first.split()
            assert version==b'HTTP/1.1' and fields[b'Host']==f'10.77.0.1{p}:8080'.encode()
            msg = (b'SWM1-Q'+self.run+struct.pack('!BBQQQBB',n,p,int(c,16),int(d,16),seq,
                   {b'GET':1,b'POST':2}[method],len(path))+path+ip(p)+struct.pack('!HH',8080,len(body))+body)
            tag = hmac.digest(key,msg,'sha256')[:16].hex().encode()
            assert fields[b'Authorization']==b'Bearer '+tag
            record = (hashlib.sha256(msg).digest(),path,obj)
            if x in self.requests:
                assert self.requests[x]==record
                self.count['retry']+=1
                return
            assert seq==self.latest.get(pair,0)+1
            self.latest[pair]=seq
            self.requests[x]=record
            if path==b'/swarm/msg':
                kind = obj['kind']
                assert (obj['from'],obj['to'])==pair
                self.count[pair,kind]+=1
                if kind=='ask':
                    assert obj['hops']==1 and obj['reply_to']==0
                    assert now()-self.last_ask.get(pair,-100)>4.95
                    self.last_ask[pair]=now()
                    if any(a==p and b==n for a,b,_ in self.chat):
                        self.cross.add(tuple(sorted(pair)))
                    self.chat.add((n,p,obj['id']))
                elif kind=='reply':
                    assert obj['hops']==0
                    self.chat.remove((p,n,obj['reply_to']))
                else:
                    assert self.mode!=2
            return
        assert sport==8080 and pair==(p,n)
        digest,path,request = self.requests[x]
        code = int(first.split()[1])
        msg = b'SWM1-R'+digest+struct.pack('!HH',code,len(body))+body
        assert fields[b'X-Swarm-Auth']==hmac.digest(key,msg,'sha256')[:16].hex().encode()
        if x in self.responses:
            assert self.responses[x]==data
            return
        self.responses[x]=data
        if path==b'/swarm/status':
            assert code==200 and obj['id']==n and obj['profile']=='CPU_SIM'
            assert obj['sim'] and not obj['model_ready'] and obj['die_c'] is None
            self.status[p,n]=obj
            self.latency.append(1000*(now()-self.started[p,n,dport]))
        elif path==b'/swarm/msg':
            assert code==202 and obj=={'id':request['id'],'queued':True}
            self.count[pair,'accepted']+=1
        elif path==b'/swarm/patch':
            assert code==202 and obj['request_sha']==hashlib.sha256(
                json.dumps(request,separators=(',',':')).encode()).hexdigest()
            self.count['patch']+=1

    def wire(self,n,pkt):
        assert pkt[6:12]==mac(n)
        if pkt[12:14]==b'\x08\x06':
            dest = [p for p in self.nic if p!=n]
        elif pkt[23]==17:
            assert len(pkt)==122 and pkt[42:46]==b'SWM1'
            boot,seq = struct.unpack_from('!QQ',pkt,66)
            assert boot==self.boot.setdefault(n,boot) and boot
            assert seq==self.seq.get(n,0)+1
            self.seq[n]=seq
            assert pkt[106:]==hmac.digest(self.key,b'SWM1-B'+pkt[42:106],'sha256')[:16]
            dest = [p for p in self.nic if p!=n]
        else:
            p=pkt[5]
            assert pkt[:6]==mac(p) and p in self.ids and p!=n and pkt[23]==6
            assert pkt[26:34]==ip(n)+ip(p) and not checksum(pkt[14:34])
            tcp=pkt[34:14+int.from_bytes(pkt[16:18],'big')]
            assert not checksum(pkt[26:34]+struct.pack('!HH',6,len(tcp))+tcp+bytes(len(tcp)%2))
            sport,dport=struct.unpack_from('!HH',tcp)
            if tcp[13]==2:
                self.started.setdefault((n,p,sport),now())
            data=tcp[(tcp[12]>>4)*4:]
            if self.drop and n==1 and p==2 and dport==8080 and tcp[13]==16 and not data:
                self.lost = True
                self.drop = False
                return
            if self.quiet:
                return
            if data:
                self.http(n,p,data,sport,dport)
            dest=[p]
        for p in dest:
            if (n,p) not in self.block and p in self.nic:
                self.frame_times[n,p].append(now())
                self.send(p,pkt)

    def isolation(self):
        self.start_all()
        self.drop=True
        self.block.update(((1,3),(3,1)))
        start=len(self.latency)
        initial=self.stat[1]['rendered']
        self.until(lambda: self.lost and self.stat[1]['s3']==3 and self.stat[1]['s2']==5,10)
        assert self.stat[1]['rendered']>initial and len(self.latency)>start
        assert max(self.latency[start:])<=2000
        print('lost handshake ACK, silent #3, #2 LIVE',self.stat[1]['max_gap'])
        # Cut both ways after a SYN so there is real outstanding work.
        self.block.add((2,1))
        self.until(lambda: self.stat[2]['tcbs']>0,12)
        self.quiet=True
        self.block.update(self.pending)
        mark=now()
        initial={n:row['ms'] for n,row in self.stat.items()}
        self.until(lambda: all(not row['tcbs'] and row['ms']-initial[n]>6000
                              for n,row in self.stat.items()),31)
        print('all TCB idle by',round(now()-mark,3),'seconds')

    def exercise(self,rounds):
        self.start_all()
        pairs=list(self.pending)
        self.until(lambda: all(self.count[p,'accepted']>=2*rounds for p in pairs)
                   and all(self.stat[n]['records']>=8*rounds for n in self.ids),rounds*5.6+12)
        print('chat',self.count,'records',[self.stat[n]['records'] for n in self.ids])
        assert not self.chat and not self.count['retry']
        for p in pairs:
            assert self.count[p,'ask']==self.count[p,'reply']==rounds
            assert self.count[p,'accepted']==2*rounds
        assert all(self.stat[n]['records']==8*rounds for n in self.ids)
        lat=sorted(self.latency)
        p99=lat[math.ceil(.99*len(lat))-1]
        print('status',len(lat),'p99',round(p99,3),'max',round(lat[-1],3),'ms')
        assert p99<=500 and lat[-1]<=2000
        for pair,ts in self.frame_times.items():
            tokens=16
            last=ts[0]
            for t in ts:
                tokens=min(16,tokens+(t-last)*100)-1
                assert tokens>=0, pair
                last=t
        print('crossed',sorted(self.cross),'load PASS',self.stat,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--rounds',type=int,default=100)
    parser.add_argument('--isolation',action='store_true')
    args=parser.parse_args()
    if not __debug__:
        raise SystemExit('assertions required')
    if args.isolation:
        with ExitStack() as stack:
            lab=Network((1,2,3),stack,mode=1)
            lab.isolation()
        with ExitStack() as stack:
            lab=Network((1,3),stack,mode=1)
            lab.cpu='host,-rdrand'
            lab.launch(3)
            try:
                lab.until(lambda: lab.ready,25)
            except RuntimeError as err:
                assert str(err)=='node 3 offline' and not lab.ready and not lab.seq
                print('RDRAND absent -> OFFLINE')
            else:
                raise AssertionError('opened without entropy')
        raise SystemExit(0)
    with ExitStack() as stack:
        Network((1,2,3),stack).exercise(args.rounds)
