"""Read a Deflate64 envelope around numericitems.zip with bounded memory.
Run locally. No archive extraction to disk and no study outcomes in projection.
"""
import zipfile, zlib, sys, struct, subprocess, csv, time, os, tempfile, json
from pathlib import Path
import inflate64
os.umask(0o077)
source,work=map(Path,sys.argv[1:3])
work.mkdir(exist_ok=True,parents=True)
def header(b):
    h=struct.unpack('<I5H3I2H',b[:30])
    assert h[0]==67324752 and h[2]==0
    return 30+h[9]+h[10],h
def rows(table):
    with (source/(table+'.csv')).open(encoding='latin1',newline='') as file:
        yield from csv.DictReader(file)
work=work/'numeric'
with (work.parent/'stays.csv').open(newline='') as file:
    anchors={int(r['stay_id']):int(r['anchor_ms']) for r in csv.DictReader(file)}
work.mkdir(exist_ok=True)
with (work/'times').open('w') as f:
    for k,t in anchors.items():print(k,t,t+24*3600000,file=f)
print('enrolled',len(anchors),flush=True)
(work/'items').write_text('6640 6709 6642 6641 6643 8874 12284 12282 12279 6694 12273 12281 12276 12275 12277 12266 12283 8658 8794 13952 16110 9947 9990 12310 9992 9996 10286 9559 13058 12280 9924 9927 9960 9964 13060 9941 6678 9965 6679 6680 10053 11944 9943 6699 13059 8862 8873 8877 11978 11990 17982 8843 8841 8842 9945 13062 8851 7433 6848 6846 6810 8878 9557 9556 9555 8796 8798 21213 21214 6835 6840 6833 6778 6797 8803 6836 6779 6850 6801 8800 9994 12289 12291 9937 6807 6813 19922 19921 14216 19703 12287')
subprocess.run(['cc','-O3',str(Path(__file__).with_name('project.c')),'-o',str(work/'filter')],check=True)
p=source/'numericitems.zip'
z=zipfile.ZipFile(p).getinfo('numericitems.zip')
outer=inflate64.Inflater()
inner=zlib.decompressobj(-15)
start=time.monotonic()
with open(p,'rb') as f, (work/'projected.csv').open('wb') as out:
    f.seek(z.header_offset)
    loc,_=header(f.read(100))
    f.seek(z.header_offset+loc)
    proc=subprocess.Popen([str(work/'filter'),str(work/'times'),str(work/'items')],stdin=subprocess.PIPE,stdout=out,stderr=subprocess.PIPE)
    n=0;v=0;crc=0;crc2=0;remaining=z.compress_size;last=-1
    while remaining:
        block=f.read(min(remaining,262144))
        if not block:raise EOFError
        remaining-=len(block)
        buf=outer.inflate(block);crc=zlib.crc32(buf,crc);v+=len(buf)
        if n==0:
            j,h=header(buf)
            assert h[3]==8 and buf[30:30+h[9]]==b'numericitems.csv'
            length=struct.unpack('<Q',buf[34+h[9]:42+h[9]])[0]
            buf=buf[j:]
        data=inner.decompress(buf)
        crc2=zlib.crc32(data,crc2);n+=len(data)
        if data:proc.stdin.write(data)
        percent=int((1-remaining/z.compress_size)*100)
        if percent>=last+2:
            last=percent
            print(percent,'%',int(time.monotonic()-start),'s',n,'bytes',flush=True)
    proc.stdin.close()
    stats=proc.stderr.read().decode().strip()
    print(stats,flush=True)
    code=proc.wait()
    print('outer',v,z.file_size,crc==z.CRC,'inner',n,length,inner.eof,crc2==h[6])
    assert v==z.file_size and crc==z.CRC and n==length and inner.eof and crc2==h[6]
    report=dict(outer_crc32=hex(crc),inner_crc32=hex(crc2),csv_bytes=n,stats=stats,exit_code=code,unique_anchors=len(anchors))
    Path(sys.argv[3]).write_text(json.dumps(report,indent=2))
    assert code==0
