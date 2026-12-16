#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Cold-boot repair gate. No guest input via QMP. Capture actual VGA pixels."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import socket
from PIL import Image, ImageDraw, ImageFont
from swarm_rpc import Network, now

NAMES=('first','one-wrong','two-wrong','exhaust','disconnect','rejoin','cancel','lost-ticket','rollback')
ROLES={1:'Doctor',2:'Witness',3:'Owner'}
HEALTH=('BOOT','HEALTHY','FAULT','PATCHING','HEALED','FAILED','DRAIN')
COLORS={1:'#75ee99',2:'#ff6779',3:'#ffbe50',4:'#45ffe1',5:'#ff6779'}


class Screen:
    def __init__(self,lab,n):
        self.path=lab.root/str(n)/'screen.ppm'
        sock=lab.stack.enter_context(socket.socket(socket.AF_UNIX))
        sock.settimeout(3)
        sock.connect(str(lab.qmp[n]))
        self.io=lab.stack.enter_context(sock.makefile('rwb',buffering=0))
        assert 'QMP' in json.loads(self.io.readline())
        self.request('qmp_capabilities')

    def request(self,name,**args):
        self.io.write(json.dumps(dict(execute=name,arguments=args)).encode()+b'\n')
        while True:
            item=json.loads(self.io.readline())
            if 'event' not in item:
                assert 'return' in item,item
                return

    def read(self):
        self.request('screendump',filename=str(self.path))
        with Image.open(self.path) as image:
            assert image.size==(1280,800),image.size
            return image.convert('RGB')


def columns(image):
    pix=image.load()
    colors={(0x13,0xb3,0x96),(0x45,0xff,0xe1)}
    return [[y for y in range(530,576) if pix[840+12*i+4,y] in colors] for i in range(32)]


def compose(folder,name,frames,event,t):
    target=Image.new('RGB',(3840,1080),'#080f1c')
    draw=ImageDraw.Draw(target)
    def font(size):
        for path in ('/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf',
                     '/usr/share/fonts/liberation-mono-fonts/LiberationMono-Bold.ttf',
                     '/usr/share/fonts/adwaita-mono-fonts/AdwaitaMono-Bold.ttf'):
            try:
                return ImageFont.truetype(path,size)
            except OSError:
                continue
        raise OSError('no monospace bold font found')
    for n,image in frames.items():
        x=1280*(n-1)
        target.paste(image,(x,140))
        image.save(folder/f'{name}_node{n}.png')
        draw.text((x+32,46),f'0{n}   {ROLES[n]}',fill='#e6f3ff',font=font(44))
        draw.text((x+900,61),'CPU_SIM   /   KVM',fill='#74baff',font=font(28))
    label=HEALTH[event['health']]
    draw.text((34,984),f'+{t:06.3f}s    #3    {label}',fill=COLORS[event['health']],font=font(38))
    line=('INCIDENT 01     ATTEMPT %d / 3     GEN %d     CRC32 %s     TESTED %d     REVERSE %d'%
          (event['attempt'],event['gen'],event['crc'],event['tested'],event['reverse']))
    draw.text((1278,992),line,fill='#b5c9de',font=font(31))
    target.save(folder/f'{name}_3screen.png')


def decode(line):
    v=line.split()
    out=dict(zip('run node boot event ms health incident attempt gen crc sample swaps rollback tested reverse doc confirm code stack sha_a sha_b'.split(),v))
    return {k:(x if k in ('run','crc','sha_a','sha_b') else int(x)) for k,x in out.items()}


class Repair(Network):
    def __init__(self,ids,stack,case,out):
        super().__init__(ids,stack,3,case)
        self.out=out
        self.screens={}
        self.journal={n:[] for n in ids}
        self.shots={}
        self.captured={}
        self.saw_status=set()

    def capture(self,name,event):
        frames={}
        for n in ((3,1,2) if self.out else (3,)):
            if n not in self.screens:
                self.screens[n]=Screen(self,n)
            frames[n]=self.screens[n].read()
        self.shots[name]=columns(frames[3])
        self.captured[name]=(frames,event,now()-self.start)

    def serial(self,n,line):
        super().serial(n,line)
        if b'SW EVENT ' not in line:
            return
        event=decode(self.events[-1][2])
        assert event['run']==self.run.hex() and event['node']==n
        assert event['event']==len(self.journal[n])+1
        self.journal[n].append(event)
        if n==3:
            if event['health']==3 and not event['swaps'] and '02_patching' not in self.shots:
                if self.case==6:
                    self.console[3].write(b'!')
                    self.console[3].flush()
                self.capture('02_patching',event)

    def http(self,n,p,data,sport,dport):
        super().http(n,p,data,sport,dport)
        if n==3 and sport==8080 and b'"tps10":1250' in data:
            obj=self.status[p,n]
            if obj['health']=='FAULT':
                assert obj['bar_pct']==0 and obj['gen']==1
                self.saw_status.add(p)
                if '01_fault' not in self.shots:
                    self.capture('01_fault',self.journal[3][-1])

    def run_gate(self):
        # A failure scenario may cut the link before a 500 ms stats line.
        for n in self.ids:
            self.launch(n)
        self.until(lambda: len(self.ready)==len(self.ids),45)
        success=self.case in (0,1,2,7)
        self.until(lambda: self.journal[3] and self.journal[3][-1]['health'] in (4,5),24)
        events=self.journal[3]
        base,last=events[0],events[-1]
        assert base['health']==2 and base['crc']=='c88fa686' and base['gen']==1
        assert base['sha_b']==hashlib.sha256(bytes(66048)).hexdigest()
        assert all(e['boot']==self.boot[3] and e['incident']==1 for e in events)
        assert last['health']==(4 if success else 5)
        assert last['attempt']==(1,2,3,3,0,0,1,1,1)[self.case]
        assert last['swaps']==int(success or self.case==8) and last['rollback']==int(self.case==8)
        assert last['gen']==1+last['swaps']+last['rollback']
        assert last['code']==(0,0,0,107,106,106,106,0,105)[self.case]
        assert all(e['sha_a']==base['sha_a'] for e in events if not e['rollback'])
        assert len({e['sha_b'] for e in events if e['swaps']})<=1
        assert not any(self.shots['01_fault'])
        if self.case in (4,5):
            assert self.cut and not self.count['patch']
            self.until(lambda: self.stat[3]['s1']==(3 if self.case==4 else 4),3)
        if last['swaps']:
            assert last['tested']==last['reverse']==2501
            assert last['sha_b']!=base['sha_b']
        if success:
            assert last['crc']!='c88fa686' and last['sample']>base['sample']
            assert self.saw_status==set(self.ids)-{3}
            self.until(lambda: all(self.journal[n][-1]['confirm']==int(last['crc'],16)
                                   for n in self.ids if n!=3),15)
            if self.case==7:
                self.until(lambda: self.count['retry']>=2,10)
                assert self.count['lost_receipt']>=1 and self.count['lost_result']>=1
                assert self.count[(3,1),'result']==1
            for n in self.ids:
                if n==3:
                    continue
                obs=self.status[n,3]
                assert obs['gen']==obs['sample_gen']==2 and obs['crc32']==last['crc']
                assert obs['bar_pct']==50 and obs['tps10']==1250
            self.capture('03_healed',last)
            bars=self.shots['03_healed']
            assert bars[-1]==list(range(553,573)),bars
            assert all(not ys or ys==bars[-1] for ys in bars)
        else:
            assert not any(e['health']==4 for e in events)
            assert last['crc']=='c88fa686'
            if self.case not in (4,5):
                self.until(lambda: self.status.get((1,3),{}).get('health')=='FAILED',8)
                if self.case==3:
                    end=now()+2.2
                    while now()<end:
                        self.pump(.05)
                assert not self.journal[1][-1]['confirm']
                if self.case==8:
                    assert last['sha_a']!=base['sha_a'] and self.status[1,3]['gen']==3
        if self.case not in (4,5):
            assert self.count['patch']==last['attempt']==self.journal[1][-1]['doc']
        if self.out:
            self.out.mkdir(parents=True,exist_ok=True)
            assert set(self.captured)=={'01_fault','02_patching','03_healed'}
            for name,parts in self.captured.items():
                compose(self.out,name,*parts)
        print('PASS',len(self.ids),NAMES[self.case],last['attempt'],last['swaps'],last['rollback'],
              last['gen'],last['crc'],last['sha_a'],last['sha_b'],'stack',max(e['stack'] for e in events),
              'bars',len(self.shots.get('03_healed',[[]])[-1]),'retry',self.count['retry'],flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--nodes',type=int,choices=(2,3),required=True)
    ap.add_argument('--cases',type=int,nargs='+',choices=range(9),default=list(range(9)))
    ap.add_argument('--repeat',type=int,default=1)
    ap.add_argument('--screens',type=Path)
    args=ap.parse_args()
    if not __debug__ or args.repeat<1:
        raise SystemExit('enable assertions and choose positive repetitions')
    if args.screens:
        assert args.nodes==3 and args.cases==[0] and args.repeat==1
    for case in args.cases:
        for i in range(args.repeat):
            with ExitStack() as stack:
                print('START',args.nodes,NAMES[case],i+1,flush=True)
                Repair((1,2,3) if args.nodes==3 else (1,3),stack,case,args.screens).run_gate()
