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
        self.latest, self.last_ask = {},{}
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
        self.events = []
        self.live = False
        self.block = set()
        self.drop = False
        self.lost = False
        self.quiet = False
        self.cut = False
        self.drop_port = self.result_port = None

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
        super().serial(n,line)
        if b'SW EVENT ' in line:
            event = line.split(b'SW EVENT ')[1].decode('ascii')
            self.events.append((now(),n,event))
            print(n,event.strip(),flush=True)
            return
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
            self.status_flows.add((p,n,dport))
        elif path==b'/swarm/msg':
            assert code==202 and obj=={'id':request['id'],'queued':True},(pair,code,request['kind'])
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
            if tcp[13]&1 and (n,p,sport) in self.status_flows:
                self.completed.append(1000*(now()-self.started[n,p,sport]))
                self.status_flows.remove((n,p,sport))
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
                if self.mode==3 and n==3 and p==1:
                    if self.case in (4,5) and not self.cut and b'"vectors":' in data:
                        self.cut=True
                        self.block.update(((1,3),(3,1)))
                        if self.case==5:
                            from swarm_ci import packet
                            self.send(3,packet(1,self.run,self.key,self.boot[1]^1,self.seq[1]+1,1))
                    if self.case==7 and self.drop_port is None and b'"request_sha":' in data:
                        self.drop_port=dport
                if self.case==7 and n==3 and p==1 and b'"kind":"result"' in data:
                    if self.result_port is None:
                        self.result_port=sport
            if n==1 and p==3 and dport==self.result_port and data:
                self.count['lost_result']+=1
                return
            if n==3 and p==1 and self.drop_port==dport:
                self.count['lost_receipt']+=1
                return
            # Rendezvous on first real outbound asks. Neither guest can
            # service the question until its own ask has reached the switch.
            if self.mode==2 and b'"kind":"ask"' in data and self.count[(n,p),'ask']==1:
                if (p,n) not in self.held:
                    self.held[n,p]=(pkt,now())
                    return
                other,t=self.held.pop((p,n))
                self.max_delay=max(self.max_delay,now()-t)
                self.queue[p,n].append(other)
            dest=[p]
        for p in dest:
            if (n,p) not in self.block and p in self.nic:
                if self.mode!=2:
                    self.send(p,pkt)
                    continue
                self.queue[n,p].append(pkt)
                self.peak=max(self.peak,len(self.queue[n,p]))
                self.drain()

    def drain(self):
        # Independent A4 ingress buckets, 100 frames/s, 16-frame burst.
        # Timestamp actual delivery, including ACK, broadcast and ARP.
        wait=1
        for pair,items in self.queue.items():
            while items:
                t=now()
                prev,credit=self.credit.get(pair,(t,16))
                credit=min(16,credit+(t-prev)*100)
                if credit<1:
                    wait=min(wait,(1-credit)/100)
                    break
                self.credit[pair]=(t,credit-1)
                self.frame_times[pair].append(t)
                self.send(pair[1],items.pop(0))
        return wait

    def pump(self,seconds):
        super().pump(min(seconds,self.drain()))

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
        closed=sorted(self.completed)
        print('closed',len(closed),'p99',closed[math.ceil(.99*len(closed))-1],
              'max',closed[-1],'rendezvous',self.max_delay,flush=True)
        assert closed[math.ceil(.99*len(closed))-1]<=500 and closed[-1]<=2000
        assert len(self.cross)==3 and not self.held
        print('crossed',sorted(self.cross),'peak_queue',self.peak,'load PASS',self.stat,flush=True)


class SplitStream(Network):
    """Split one pair's actual status exchange on the private virtual wire."""
    def __init__(self, stack):
        super().__init__((1,2,3),stack,mode=1)
        self.fragments=[]
        self.sizes={}
        self.due=0

    def send(self,n,pkt):
        if pkt[12:14]!=b'\x08\0' or pkt[23]!=6:
            return super().send(n,pkt)
        a=pkt[11]
        direction=a,n
        tcp=pkt[34:14+int.from_bytes(pkt[16:18],'big')]
        body=tcp[20:]
        if (direction in self.sizes or tcp[12]!=80 or
            not ((direction==(2,1) and body.startswith(b'GET /swarm/status ')) or
                 (direction==(1,2) and body.startswith(b'HTTP/1.1 200 ')))):
            return super().send(n,pkt)
        cuts={0,len(body)}
        if a==2:
            cuts.update(range(len(body)))
        else:
            for i in range(len(body)-1):
                if body[i:i+2]==b'\r\n':
                    cuts.update((i,i+1,i+2))
        cuts=sorted(cuts)
        self.sizes[direction]=len(cuts)-1
        for i,j in zip(cuts,cuts[1:]):
            segment=bytearray(tcp[:20]+body[i:j])
            segment[4:8]=((int.from_bytes(tcp[4:8],'big')+i)&0xffffffff).to_bytes(4,'big')
            segment[16:18]=bytes(2)
            check=checksum(pkt[26:34]+struct.pack('!HH',6,len(segment))+segment+bytes(len(segment)%2))
            segment[16:18]=check.to_bytes(2,'big')
            header=bytearray(pkt[14:34])
            header[2:4]=(20+len(segment)).to_bytes(2,'big')
            header[10:12]=bytes(2)
            header[10:12]=checksum(header).to_bytes(2,'big')
            self.fragments.append((n,(pkt[:14]+header+segment).ljust(60,b'\0')))

    def pump(self,seconds):
        if self.fragments:
            if now()>=self.due:
                for _ in range(min(8,len(self.fragments))):
                    super().send(*self.fragments.pop(0))
                self.due=now()+.008
            seconds=min(seconds,max(0,self.due-now()))
        super().pump(seconds)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--rounds',type=int,default=100)
    parser.add_argument('--isolation',action='store_true')
    parser.add_argument('--segments',action='store_true')
    args=parser.parse_args()
    if not __debug__:
        raise SystemExit('assertions required')
    if args.segments:
        with ExitStack() as stack:
            lab=SplitStream(stack)
            lab.start_all()
            assert len(lab.sizes)==2 and not lab.fragments and not lab.count['retry']
            print('KVM segmented exchange PASS',lab.sizes)
        raise SystemExit(0)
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
