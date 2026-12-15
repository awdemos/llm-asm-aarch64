# SPDX-License-Identifier: MIT
"""Native test vectors for the private SWM1 listener. No external sockets."""
import ctypes as c
import hmac
import json
import struct
import sys
from swarm_ci import checksum, ip, mac

if not __debug__:
    raise SystemExit('assertions required')
hardware = '--hardware' in sys.argv
lib=c.CDLL('build/libswarm-hw.so' if hardware else 'build/libswarm.so')
if hardware:
    lib.test_prompt.restype=c.c_char_p
    report=b'{"source":"broken return","vectors":[[123,4,0]]}'
    (c.c_char*769).in_dll(lib,'sw_report').value=report
    c.c_uint32.in_dll(lib,'sw_report_len').value=len(report)
    attempt=c.c_uint32.in_dll(lib,'sw_doc_try')
    attempt.value=1
    first=lib.test_prompt()
    assert first.startswith(b'Repair the broken Tiny C') and first.endswith(report)
    attempt.value=2
    (c.c_char*65).in_dll(lib,'sw_doc_expr').value=b'x/100'
    (c.c_char*769).in_dll(lib,'sw_doc_last').value=b'bad output'
    assert lib.test_prompt()==first+b'\nPrevious answer: x/100\nRejected: bad output'
    attempt.value=0
    print('Doctor prompt pointer, byte count and retry context PASS')
    lib.sw_decode_rate.argtypes=[c.c_uint64,c.c_uint64]
    lib.sw_decode_rate.restype=c.c_uint64
    intervals=[36_000_000,112,116,101,37_000_000,94,113]*12
    for i,ticks in enumerate(intervals):
        window=intervals[max(0,i-31):i+1]
        assert lib.sw_decode_rate(ticks,3_000_000)==len(window)*30_000_000_000//sum(window)
    for tps10 in [0,24,25,1290,2499,2500,2525,249559891]:
        assert lib.slot_ref(tps10)==min(100,tps10//25)
    print('MTP decode interval window and full-scale oracle PASS')
    lib.test_ga102_die.argtypes=[c.c_uint32]
    for sample,expected in [(0xc00033c8,51),(0xc0002cf8,44),(0xc0002d20,45),
                            (0xc00057f8,87),(0xc0005800,-1),(0xc0000000,-1),
                            (0xc001ff00,-1),(0xc0023300,-1),(0xffffffff,-1)]:
        assert lib.test_ga102_die(sample)==expected
    for flags in range(8):
        assert lib.test_ga102_die((flags<<29)|0x3300)==(51 if flags==6 else -1)
    print('GA102 thermal status, boundaries and captured samples PASS')
    for name,value in dict(sw_die=64,sw_used=23111,sw_total=24576,sw_pci=256,sw_wait_pct=95).items():
        c.c_uint64.in_dll(lib,name).value=value
    c.c_uint8.in_dll(lib,'sw_infer').value=2
    for data,reason in [(b' \nx / 25\t',0),(b' ' * 10,1),(b'x\0',1),(b'x/1;foo',1),
                        (b'x'*65,2),(b'\x0ex',1),(b'x/25\nextra',1),(b'((x*4)/100)',0)]:
        assert lib.test_extract(data,len(data))==reason
        raw=(c.c_char*65).in_dll(lib,'sw_doc_expr').value
        assert raw==(b'' if reason else data.strip())
    mode=(c.c_uint8*8).in_dll(lib,'sw_cfg')
    mode[7]=4
    attempt.value=1
    assert b'PATCH:' in lib.test_prompt() and lib.test_prompt().endswith(report)
    for prefix in (b'',b'PATCH: ',b'Integer truncation.\nPATCH: '):
        data=prefix+b'(x * 100) / 2500\r\n'
        assert lib.test_extract(data,len(data))==0
        assert (c.c_char*65).in_dll(lib,'sw_doc_expr').value==data[len(prefix):].strip()
    for data in (b'PATCH: x/25\nPATCH: x',b'PATCH: x; bad',b'inline PATCH: x',b'PATCH: ',b'PATCH: x\nmore'):
        assert lib.test_extract(data,len(data))!=0
    mode[7]=0
    attempt.value=0
    print('hardware extraction PASS')
lib.test_net_init()
peer=(c.c_ubyte*384).in_dll(lib,'peer_table')
wire=(c.c_char*1536).in_dll(lib,'sw_wire')
records=c.c_uint64.in_dll(lib,'sw_records')
key=bytes(range(32))
run=bytes(range(16))
(c.c_ubyte*32).in_dll(lib,'sw_keys')[:]=key
(c.c_ubyte*16).in_dll(lib,'sw_run')[:]=run
c.c_uint64.in_dll(lib,'sw_boot').value=30
struct.pack_into('<BB2x4s8xQ',peer,0,1,5,ip(1),10)
seq=0


def request(path=b'/swarm/status', body=b'', pad=0, counter=None, boot=10, src=1, signing_key=key):
    global seq
    if counter is None:
        seq+=1
        counter=seq
    x=f'{src}/3/{boot:016x}/{30:016x}/{counter:016x}'.encode()
    msg=(b'SWM1-Q'+run+struct.pack('!BBQQQBB',src,3,boot,30,counter,1+bool(body),len(path))+
         path+ip(3)+struct.pack('!HH',8080,len(body))+body)
    tag=hmac.digest(signing_key,msg,'sha256')[:16].hex().encode()
    first=(b'POST ' if body else b'GET ')+path+b' HTTP/1.1\r\nHost: 10.77.0.13:8080\r\nConnection: close'
    rest=b'\r\n'
    if body:
        rest+=b'Content-Type: application/json\r\nContent-Length: %d\r\n'%len(body)
    rest+=b'X-Swarm: '+x+b'\r\nAuthorization: Bearer '+tag+b'\r\n\r\n'
    return first+b' '*(pad-len(first)-len(rest))+rest+body


def dispatch(buf,code,handler=lib.test_http):
    n=handler(buf,len(buf))
    out=wire.raw[:n]
    assert 0<n<=1280 and int(out.split()[1])==code,(n,out[:24],code)
    assert b'access-control' not in out.lower()
    return out


def msg(i):
    return json.dumps(dict(v=1,**{'from':1},to=3,id=i,reply_to=0,incident=0,kind='ask',
                           hops=1,text_hex='50494e47'),separators=(',',':')).encode()


assert lib.slot_seed()
for var in ('sw_raw','sw_sample','sw_max'):
    c.c_uint64.in_dll(lib,var).value=(1<<64)-1
maximum=dispatch(request(),200).split(b'\r\n\r\n')[1]
assert len(maximum)<=768
for var in ('tps10','sample_id','max_gap_ms'):
    assert json.loads(maximum)[var]==(1<<64)-1
print('wide status',len(maximum),'bytes')
if hardware:
    obj=json.loads(maximum)
    assert obj['model_ready'] and not obj['sim'] and obj['infer']==2
    assert obj['guest_bdf']==256 and obj['die_c']==64 and obj['gpu_busy_pct']==95
    assert obj['vram_used_mib']==23111 and obj['vram_total_mib']==24576
    assert lib.test_observe(maximum,len(maximum))==1
    # The witness records one fault. Start the independent chat checks at zero.
    assert records.value==1
    records.value=0
    peer[256:384]=bytes(128)
for var in ('sw_raw','sw_sample','sw_max'):
    c.c_uint64.in_dll(lib,var).value=0
q=request(pad=512)
assert len(q)==512
for i in range(len(q)):
    assert lib.test_http(q,i)==0
answer=dispatch(q,200)
assert dispatch(q,200)==answer
assert json.loads(answer.split(b'\r\n\r\n')[1])['crc32']=='c88fa686'
dispatch(request(b'/swarm/msg',msg(1),counter=seq),401)
dispatch(request(counter=seq-1),401)
dispatch(request(counter=0),401)
dispatch(request(boot=11),401)
dispatch(request(pad=513),413)
full=request(b'/swarm/msg',b'0'*768,512)
assert len(full)==1280
dispatch(full,422)
dispatch(full+b'0',413)
dispatch(request(b'/swarm/msg',b'0'*769),413)
q=request(b'/swarm/msg',msg(1))
for a,b,code in [
        (b'0.13:',b'0.12:',400),(b'POST',b'PUT',400),(b'/msg ',b'/msg? ',400),
        (b'application/json',b'text/plain',415),
        (b'Host:',b'Host: bad\r\nHost:',400),
        (b'X-Swarm:',b'X-Swarm: x\r\nX-Swarm:',400),
        (b'Content-Length:',b'Content-Length: 1\r\nContent-Length:',400),
        (b'Content-Length:',b'Transfer-Encoding: chunked\r\nContent-Length:',400),
        (b'Connection:',b'Expect: 100-continue\r\nConnection:',400),
        (b'Content-Length: ',b'Content-Length: 0',400),
        (b'50494e47',b'50494e48',401)]:
    try:
        dispatch(q.replace(a,b),code)
    except AssertionError as error:
        raise AssertionError(a) from error
dispatch(q+b'x',400)
dispatch(q.split(b'Bearer ')[0]+b'Bearer '+b'a'*32+b'\r\n\r\n'+msg(1),401)
# A mutation at every byte of a signed canonical message must never
# admit a second representation or launch a job.
for position in range(len(q)):
    mutated=q[:position]+bytes([q[position]^1])+q[position+1:]
    n=lib.test_http(mutated,len(mutated))
    if n:
        assert int(wire.raw[:n].split()[1])>=400,position
print('single-byte mutation sweep',len(q))
assert not records.value
receipt=dispatch(q,202)
assert receipt==dispatch(q,202)==dispatch(q,202)
dispatch(request(b'/swarm/msg',msg(1)),202)
dispatch(request(b'/swarm/msg',msg(2)),429)
dispatch(q,401)
for text in (b'00',b'ff',b'0',b'c080',b'eda080',b'61'*193):
    dispatch(request(b'/swarm/msg',msg(2).replace(b'50494e47',text)),422)
for body in (msg(2).replace(b'ask',b'reply'),msg(2).replace(b'"id":2',b'"id":2,"id":3'),
             msg(2).replace(b'"id":2',b'"id":18446744073709551616')):
    dispatch(request(b'/swarm/msg',body),422)
assert records.value==1
peer[1]=1
dispatch(request(b'/swarm/msg',msg(3)),409)
peer[1]=5
dispatch(request(b'/swarm/fault'),404)
assert not c.c_uint32.in_dll(lib,'sw_attempt').value
arm=c.c_uint8.in_dll(lib,'sw_arm')
arm.value=1
if hardware:
    c.c_uint64.in_dll(lib,'sw_raw').value=1374
    (c.c_uint32*5).in_dll(lib,'sw_vectors')[:]=[lib.slot_sample(x) for x in (0,25,1250,2499,2500)]
raw_report=dispatch(request(b'/swarm/fault'),200).split(b'\r\n\r\n')[1]
report=json.loads(raw_report)
if hardware:
    assert report['live']==[1374,54,0]
    assert not lib.test_reply(raw_report.replace(b'1374,54',b'1374,55'),len(raw_report))
    assert lib.test_reply(raw_report,len(raw_report))==1
    assert c.c_uint8.in_dll(lib,'sw_doc_state').value==1
    print('dynamic hardware fault report PASS')
patch=json.dumps(dict(v=1,incident=1,slot='tps_bar',base_gen=1,base_crc=report['base_crc'],
                      base_sha=report['base_sha'],attempt=1,expr='x / 25',reject=None),separators=(',',':')).encode()
expiry=c.c_uint64.in_dll(lib,'sw_expiry')
witness_key=bytes(reversed(key))
(c.c_ubyte*96).in_dll(lib,'sw_keys')[32:64]=witness_key
struct.pack_into('<BB2x4s8xQ',peer,128,2,5,ip(2),20)
for path,body in ((b'/swarm/fault',b''),(b'/swarm/patch',patch)):
    dispatch(request(path,body,src=2,boot=20),401,lib.test_http_witness)
    dispatch(request(path,body,src=2,boot=20,signing_key=witness_key),403,lib.test_http_witness)
assert not c.c_uint32.in_dll(lib,'sw_attempt').value
peer[129]=0
expiry.value=1
dispatch(request(b'/swarm/patch',patch),403)
expiry.value=2**63
dispatch(request(b'/swarm/patch',patch.replace(b'c88fa686',b'00000000')),409)
dispatch(request(b'/swarm/patch',patch.replace(b'"attempt":1',b'"attempt":2')),409)
assert not c.c_uint32.in_dll(lib,'sw_attempt').value
dispatch(request(b'/swarm/patch',patch),202)
dispatch(request(b'/swarm/patch',patch),202)
assert c.c_uint32.in_dll(lib,'sw_attempt').value==1 and c.c_uint8.in_dll(lib,'sw_staged').value
print('SWM1 framing, authentication, replay and chat PASS')

# Drive virtual Ethernet in memory, including reuse of the same 4-tuple.
rx=(c.c_ubyte*2048).in_dll(lib,'net_tx_frame_buf')
size=c.c_uint32.in_dll(lib,'captured_len')
tcb=(c.c_ubyte*(32*64)).in_dll(lib,'net_tcp_conns')
c.c_uint64.in_dll(lib,'net_tsc_per_ms').value=1<<44
base=c.c_uint64.in_dll(lib,'net_tsc_base')
base.value=0
struct.pack_into('<Q',peer,80,1<<60)
peer[1]=1  # isolate TCP server from prior chat work


def frame(s,a,flags,body=b'',wnd=2048,src=1):
    tcp=struct.pack('!HHIIBBHHH',50001,8080,s,a,80,flags,wnd,0,0)+body
    addr=ip(src)+ip(3)
    cs=checksum(addr+struct.pack('!HH',6,len(tcp))+tcp+bytes(len(tcp)%2))
    tcp=tcp[:16]+struct.pack('!H',cs)+tcp[18:]
    head=struct.pack('!BBHHHBBH',69,0,len(tcp)+20,1,0x4000,64,6,0)+addr
    raw=mac(3)+mac(1)+b'\x08\0'+head[:10]+struct.pack('!H',checksum(head))+addr+tcp
    raw=raw.ljust(60,b'\0')
    lib.test_tcp_rx(raw,len(raw))
    return bytes(rx[:size.value])


def connect():
    syn=frame(100,0,2)
    assert syn[47]==18
    return struct.unpack_from('!I',syn,38)[0]+1


assert not frame(100,0,2,src=2)
for stride in (1,13,500):
    q=request()
    ack=connect()
    for i in range(0,len(q),stride):
        frame(101+i,ack,24,q[i:i+stride],0)
        lib.test_tick()
        assert not size.value
    frame(101+len(q),ack,16)
    lib.test_tick()
    assert bytes(rx[54:66])==b'HTTP/1.1 200'
    frame(101+len(q),ack,4)
    assert not tcb[0]
ack=connect()
frame(101,ack,17,b'GET /')
lib.test_tick()
assert not tcb[0]
ack=connect()
frame(101,ack,16,b'GET /')
lib.test_tick()
assert tcb[0]==2
# Deterministic logical clock for tick (no wall-time delay).
lib.test_idle()
assert not any(tcb[::64])
print('TCP split, ACK+body, zero window, FIN, RST, reuse, idle tick PASS')
