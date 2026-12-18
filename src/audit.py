"""Optional exact subsequence audit. Requires a C compiler (gcc)."""
import subprocess,ctypes as ct,sys,json,os,hashlib
from pathlib import Path
import numpy as np
src=Path(__file__).with_name('overlap.c')
suffix='dll' if os.name=='nt' else 'so'
libpath=Path('analysis')/('overlap.'+suffix)
libpath.parent.mkdir(exist_ok=True)
subprocess.run(['gcc','-std=c11','-O3','-shared','-fPIC',str(src),'-o',str(libpath)],check=True)
lib=ct.CDLL(str(libpath.resolve()))
func=lib.audit
u16=np.ctypeslib.ndpointer(np.uint16,ndim=1,flags='C_CONTIGUOUS')
u8=np.ctypeslib.ndpointer(np.uint8,ndim=1,flags='C_CONTIGUOUS,WRITEABLE')
func.argtypes=[u16,ct.c_int,u16,ct.c_int,u8,u8,ct.POINTER(ct.c_int)]
func.restype=ct.c_int

def audit(t,v):
    mark=np.zeros(len(v),np.uint8)
    tmark=np.zeros(len(t),np.uint8)
    longest=ct.c_int()
    code=func(t,len(t),v,len(v),mark,tmark,ct.byref(longest))
    if code!=0: raise ValueError(code)
    return mark,tmark,longest.value
# A planted 64-token match at every possible offset and negative controls.
for offset in range(32):
    tx=np.arange(1,220,dtype=np.uint16)
    vx=np.full(180,900,dtype=np.uint16)
    vx[offset:offset+64]=tx[38:102]
    ma,mb,ln=audit(tx,vx)
    assert ma.sum()==mb.sum()==ln==64
    vx[offset]=900
    assert audit(tx,vx)[2]==0
    vx[offset:offset+120]=tx[:120]
    vx[offset+60]=256
    assert audit(tx,vx)[2]==0
print('Self tests passed')
t=np.load('data/pool.npy',mmap_mode='r')
result={}
exclude=set()
sids=np.flatnonzero(t==256)
for vname in ('valid_sample','dev','test'):
    v=np.load('data/'+vname+'.npy')
    vm,tm,m=audit(t,v)
    locs=np.flatnonzero(tm)
    idx=np.unique(np.searchsorted(sids,locs))
    exclude.update(int(i) for i in idx)
    result[vname]={'val_tokens_matched':int(vm.sum()),'train_tokens_matched':len(locs),
      'val_stories_matched':len(np.unique(np.searchsorted(np.flatnonzero(v==256),np.flatnonzero(vm)))),
      'train_stories_matched':len(idx),'max_len_at_least_64':m,'val_tokens':len(v)}
    np.save('analysis/overlap_'+vname+'.npy',vm)
    print(vname,result[vname])
    del tm
result['excluded_indices']=sorted(exclude)
Path('analysis/overlap.json').write_text(json.dumps(result,indent=2))
if exclude:
    mask=np.ones(len(t),dtype=bool)
    for i in exclude:
        a=0 if i==0 else sids[i-1]+1
        mask[a:sids[i]+1]=False
    dest=np.lib.format.open_memmap('data/clean.npy',mode='w+',dtype=np.uint16,shape=(int(mask.sum()),))
    j=0
    for s in range(0,len(t),2**22):
        keep=t[s:s+2**22][mask[s:s+2**22]]
        dest[j:j+len(keep)]=keep
        j+=len(keep)
    assert j==len(dest)
    dest.flush()
    print('Filtered',len(exclude),'train stories leaving',len(dest),'tokens')
    del mask,dest
    t=np.load('data/clean.npy',mmap_mode='r')
    r={'clean_tokens':len(t),'clean_stories':len(sids)-len(exclude)}
    with open('data/clean.npy','rb') as f:
        r['sha256']=hashlib.file_digest(f,'sha256').hexdigest()
    for vname in ('valid_sample','dev','test'):
        v=np.load('data/'+vname+'.npy')
        vm,tm,m=audit(t,v)
        assert m==0
        r[vname+'_overlap']=m
        del tm
    Path('analysis/clean.json').write_text(json.dumps(r,indent=2))
    print(r)
