#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-2-Clause-Patent
"""R41 A840 differential test. Run from r41 or r41b via ../r41/heavy.sh.
Uses the local r40 fixture, NOT third-party drivers. No tablet required.
"""
import hashlib
import os
from pathlib import Path
import struct
import subprocess
import tempfile

root = Path.cwd()
p = root/'NativeMetal/cpp/pm4-a740'
assert __debug__
(root/'tmp').mkdir(exist_ok=True)
out = Path(tempfile.mkdtemp(prefix='r41-parity-',dir=root/'tmp'))
print('output',out,flush=True)
env = dict(os.environ, TMPDIR=str(root/'tmp'))
for k in ('CHECK_RING','FR','BALDUR_A840_ROUTE','NO_VSC_BO','NATIVE_METAL_DISABLE_PASS_SHADOW'):
    env.pop(k,None)

def check(*args):
    subprocess.run([str(a) for a in args],check=True,env=env)

def baseline(name):
    return subprocess.check_output(['git','-C',root/'NativeMetal','show','9aede49:cpp/pm4-a740/src/'+name],env=env)

flags=['-std=c++20','-DNM_V2_HOST_TEST=1','-DNM_V2_TEST_IPAD_CAPS=1',
       '-I'+str(root/'NativeMetal/schema/include'),'-I'+str(p/'include'),
       '-I'+str(p/'third_party/mesa-registers/generated'),'-I'+str(p/'src'),'-I'+str(p/'tests')]
# Baseline, new and falsified emitters link the very same fixture and helpers.
def compile_object(src,obj,opt='-O2'):
    check('clang++',opt,*flags,'-c',src,'-o',obj)
mods=[]
for name in ['descriptors_a740','gmem_a740','ib_writer','sysmem_3d','ubwc_a740']:
    src=p/'src'/(name+'.cpp')
    assert src.read_bytes()==baseline(src.name)
    obj=out/(name+'.o')
    compile_object(src,obj)
    mods.append(obj)
(out/'original.cpp').write_bytes(baseline('emitter.cpp'))
fuzz=(root/'pmtest/route32.cc').read_text()
# Preserve every segment, token, reloc, fence and IB2 patch in addition to the
# original fixture's return status, IB1 and IB2. No hashes used as the oracle.
k='for(const auto*v:{&sb.words,&sb.ib2_words})'
assert fuzz.count(k)==1
fuzz=fuzz.replace(k,'''auto record=[&](const auto&v) {
     uint32_t bytes = st ? 0u : uint32_t(v.size()*sizeof(v[0]));
     fwrite(&bytes,4,1,f);
     if (bytes) fwrite(v.data(),1,bytes,f);
 };
 record(sb.segments);record(sb.bo_refs);record(sb.relocs);record(sb.fences);record(sb.ib2_patches);
 '''+k)
k='nm::pm4::SegmentedBatch sb{};const auto st='
assert fuzz.count(k)==1
fuzz=fuzz.replace(k,'''const char *ring_mode=getenv("CHECK_RING");
if(ring_mode) {
    NmCommandBatchView view{};
    view.feature_bits=1; view.address_space_generation=G;view.batch_id=100;
    view.backend_kind=NM_BACKEND_LINUX_MSM; view.flags=NM_BATCH_FLAG_RELEASE_NO_SAMPLING;
    view.view_flags=NM_PM4_VIEW_FLAG_TRUSTED_INPROCESS;
    view.commands=cmds.data();view.command_count=uint32_t(cmds.size());
    view.resources=r.data();view.resource_count=uint32_t(r.size());
    view.payload=pay.data();view.payload_bytes=uint32_t(pay.size());
    NmPm4EmitConfig cfg{};
    cfg.max_dwords_per_ib=lim.max_dwords_per_ib;cfg.chip_id=kChip;
    cfg.flags=NM_PM4_EMIT_FLAG_GMEM_IB2|NM_PM4_EMIT_FLAG_NO_RELOC_TABLES;
    cfg.lrz_scratch_va=lim.lrz_scratch_va;cfg.lrz_scratch_bytes=lim.lrz_scratch_bytes;
    cfg.lrz_tracker=&tr;cfg.vsc_bo_va=lim.vsc_bo_va;cfg.vsc_bo_bytes=lim.vsc_bo_bytes;
    alignas(64) static uint8_t window[4u<<20]{};
    NmPm4DirectRingTarget ring{window,0x380000000ull,sizeof(window)};
    NmPm4SegmentedResult result{};
    if(*ring_mode=='p')nm_pm4_a740_profile_arm(0x3c0000000ull,2048);
    const auto rc=nm_pm4_a740_emit_batch_view_inprocess_borrowed_with_oq(&view,G,&cfg,nullptr,&ring,&result);
    if(*ring_mode=='p') {
        NmPm4PassProfileEntry prof[512]{};
        uint32_t ns,first,last;
        nm_pm4_a740_profile_take(prof,512,&ns,&first,&last);
    }
    assert(rc==NM_EMIT_OK);
    const uint32_t a=ring.out_direct_used?ring.out_used_bytes:4u*result.word_count;
    const uint32_t b=ring.out_direct_used?0u:4u*result.ib2_word_count;
    const uint32_t record[]={seed,ring.out_direct_used,ring.out_ib1_bytes,ring.out_seg_flags,a,b};
    fwrite(record,1,sizeof(record),f);
    if(a)fwrite(ring.out_direct_used?window:reinterpret_cast<uint8_t*>(result.words),1,a,f);
    if(b)fwrite(result.ib2_words,1,b,f);
    if(!ring.out_direct_used)nm_pm4_a740_release_borrowed();
    return;
}
'''+k)
(out/'jobs.cpp').write_text(fuzz)
compile_object(out/'jobs.cpp',out/'jobs.o','-O0')
actual=p/'src/emitter.cpp'
src=actual.read_text()
needle='if (observer) pass_shadow::process.publish(*observer);'
assert src.count(needle)==1
(out/'corrupted.cpp').write_text(src.replace(needle,needle+' if(observer && !out.words.empty()) out.words[0] ^= 1u;'))
for folder,emitter in [('old',out/'original.cpp'),('new',actual),('bad',out/'corrupted.cpp')]:
    d=out/folder
    d.mkdir(exist_ok=True)
    compile_object(emitter,d/'emitter.o')
    check('clang++',out/'jobs.o',d/'emitter.o',*mods,'-o',d/'jobs')

def compare(a,b):
    if a!=b:
        offset=next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b)))
        raise AssertionError(f'first difference byte {offset} of Golden={len(a)}, candidate={len(b)}')

def run(folder,count,proc='jobs',**kwargs):
    path=out/folder/proc
    if not path.exists():check('cp','-c',out/folder/'jobs',path)
    return subprocess.check_output([path,'0',str(count),'/dev/stdout'],env=dict(env,**kwargs),stderr=subprocess.DEVNULL)

def inspect(buf):
    n=ok=ib1=ib2=off=0
    while off<len(buf):
        magic,seed,status,taglen=struct.unpack_from('<IIII',buf,off);off+=16
        assert magic==0x46555a5a
        n+=1;ok+=not status
        off+=taglen
        for i in range(7):
            count,=struct.unpack_from('<I',buf,off)
            off+=4+count*(4 if i>=5 else 1)
            if i==5:ib1+=count
            if i==6:ib2+=count
    assert off==len(buf) and ok==n==1000 and ib1>0
    return n,ok,ib1,ib2

cases=[('route'+str(i),'jobs',dict(BALDUR_A840_ROUTE=str(i))) for i in range(4)]
cases.extend([('generation','jobs',dict(FR='c')),('no-vsc','jobs',dict(NO_VSC_BO='1',BALDUR_A840_ROUTE='3')),
              ('desktop','backboardd',dict(BALDUR_A840_ROUTE='3',FR='4')),
              ('icons','iconservicesagent',dict(FR='4')),('game','GenshinImpact',{}),('direct','minecraftpe',{})])
total=[0]*4
for label,proc,opts in cases:
    old=run('old',1000,proc,**opts)
    compare(old,run('new',1000,proc,**opts))
    compare(old,run('new',1000,proc,NATIVE_METAL_DISABLE_PASS_SHADOW='1',**opts))
    counts=inspect(old)
    print(label,'jobs=%d ok=%d ib1dw=%d ib2dw=%d'%counts,'sha256',hashlib.sha256(old).hexdigest(),flush=True)
    total=[a+b for a,b in zip(total,counts)]
assert total[3]>0
print('PASS Golden/observed/disabled: jobs=%d ok=%d ib1dw=%d ib2dw=%d'%tuple(total))
try:
    compare(run('old',30),run('bad',30))
except AssertionError as err:print('PASS deliberately changed PM4 word rejected:',err)
else:raise SystemExit('missed PM4 change')

for mode in ('normal','profiled'):
    opts=dict(FR='c',CHECK_RING=mode)
    golden=run('old',300,**opts)
    compare(golden,run('new',300,**opts))
    compare(golden,run('new',300,NATIVE_METAL_DISABLE_PASS_SHADOW='1',**opts))
    direct=off=0
    for seed in range(300):
        job,used,ib1,seg,a,b=struct.unpack_from('<6I',golden,off)
        assert job==seed and (not used or (ib1 and ib1<=a and not b))
        direct+=used
        off+=24+a+b
    assert off==len(golden) and direct
    print('PASS',mode,'batch_view jobs=300 direct_ring=',direct,'bytes=',off,
          'sha256',hashlib.sha256(golden).hexdigest())
