"""Rebuild the cleaned training file from Easy-LLM's public release.
Does not download unless --download was explicitly supplied. No file outside
the chosen experiment directory is modified. Existing data is hash-checked.
"""
import argparse,subprocess,shutil,json,time
from pathlib import Path
import numpy as np
from prepare import TRAIN_SHA,VALID_SHA,sha,prepare

BASE='https://github.com/ddkeeper/easy-llm/releases/download/data-v1/TinyStoriesV2-GPT4-'
POOL='d387755ce9d23f552e51481e1bba56e7efaa07f33fa8c064a763c650dc449eed'
CLEAN='bd9734e35e4ae2e0718b93bd3ccfd3ab264eea15ae9cbb530af25c3b0c457046'
REMOVE=[150033,371525,660757,842225,1501535,2573171] # audited zero-based story IDs in POOL only

def fetch(part,folder,download):
    dst=folder/(part+'.npy')
    digest=TRAIN_SHA if part=='train' else VALID_SHA
    if not dst.exists():
        if not download: raise FileNotFoundError(f'Place {part}.npy in {folder} or use --download')
        curl=shutil.which('curl')
        if not curl: raise RuntimeError('curl is required to download the release.')
        partial=folder/(part+'.npy.part')
        for attempt in range(8):
            code=subprocess.call([curl,'--proto','=https','--proto-redir','=https','-fL','-C','-',
                '--connect-timeout','30','--speed-limit','10000','--speed-time','90','-o',str(partial),BASE+part+'.npy'])
            if not code or (partial.exists() and sha(partial)==digest): break
            time.sleep(3)
        if sha(partial)!=digest: raise ValueError('Incomplete or different file: '+str(partial))
        partial.rename(dst)
    if sha(dst)!=digest: raise ValueError('Unexpected SHA256: '+str(dst))
    return dst

def clean_pool(pool,dest):
    assert sha(pool)==POOL, 'Use the exact audited release to apply the six exclusions.'
    if dest.exists():
        if sha(dest)!=CLEAN: raise ValueError('Different existing file: '+str(dest))
        return
    a=np.load(pool,mmap_mode='r')
    ends=np.flatnonzero(a==256)
    tmp=dest.with_suffix('.part')
    out=np.lib.format.open_memmap(tmp,dtype=np.uint16,mode='w+',shape=(525947987,))
    prev=0
    pos=0
    for i in REMOVE+[len(ends)]:
        left=ends[i-1]+1
        take=left-prev
        out[pos:pos+take]=a[prev:left]
        pos+=take
        if i<len(ends):prev=ends[i]+1
    assert pos==len(out)
    out.flush()
    del out
    if sha(tmp)!=CLEAN: raise ValueError('Clean file digest mismatch')
    tmp.rename(dest)
    print(dest,CLEAN)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('project',type=Path)
    p.add_argument('--out',type=Path,default=Path('data'))
    p.add_argument('--download',action='store_true')
    p.add_argument('--pilot',action='store_true',help='Recreate the first 100M raw-token pool used in A and B')
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    train=fetch('train',a.out,a.download)
    valid=fetch('valid',a.out,a.download)
    if not (a.out/'pool.npy').exists(): prepare(a.project,train,valid,a.out,0)
    else: prepare(a.project,None,valid,a.out,0)
    clean_pool(a.out/'pool.npy',a.out/'clean.npy')
    if a.pilot and not (a.out/'pool100000000.npy').exists():
        prepare(a.project,train,valid,a.out,100000000)
