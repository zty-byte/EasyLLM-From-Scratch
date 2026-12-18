"""Normalize the Easy-LLM release's three-piece EOT to EOT=256, isolate the
unseen validation tail, and de-duplicate full stories. Original validation is immutable.
Run in the experiment directory: python src/prepare.py PROJECT --train data/train.npy.
"""
from pathlib import Path
import argparse, hashlib, json, time, shutil
import numpy as np

TRAIN_SHA='6fd418199b7bf6b1b3bd8577e2c728e11db7835b9a7de37e0fbbeff4ae4e25cd'
VALID_SHA='93583075aa18b82419d457c0b2e8021800a60e7c974e1ecf3050443606b31922'
SAMPLES={'valid':'f0343f2dc92def59e2171fb19fd645bf8089231cf91c379eb9c180350c6873f7','train':'a48b034d01d09ba366fc334dbac26f241ff2e96dfdbe998dded6bcfb449a0cd2'}

def sha(f):
    with open(f,'rb') as h:
        return hashlib.file_digest(h,'sha256').hexdigest()

def stories(a, release=False):
    # Token 376 ('<|') can also appear in a malformed control string.
    # Anchor on the middle token, then verify both neighbors.
    eots=np.flatnonzero(a==(378 if release else 256))
    if release:
        eots=eots-1
        assert np.all(eots>=0) and np.all(a[eots]==376) and np.all(a[eots+2]==375)
    begin=0
    for e in eots.tolist():
        yield a[begin:e]
        begin=e+(3 if release else 1)

def key(s):
    return hashlib.blake2b(s,digest_size=16).digest()

def prepare(project, train, valid, out, prefix):
    out.mkdir(exist_ok=True,parents=True)
    meta={'prefix_raw_tokens':prefix}
    samples={}
    for k in ['train','valid']:
        f=project/f'data/TinyStories-sample/TinyStoriesV2-GPT4-{k}.sample.npy'
        meta[k+'_sha256']=sha(f)
        assert meta[k+'_sha256']==SAMPLES[k], 'Different sample file. Check the evaluation set.'
        if not (out/(k+'_sample.npy')).exists():
            shutil.copyfile(f,out/(k+'_sample.npy'))
        assert sha(out/(k+'_sample.npy'))==SAMPLES[k]
        samples[k]=np.load(f,allow_pickle=False)
        meta[k+'_tokens']=len(samples[k])
        meta[k+'_stories']=int((samples[k]==256).sum())
    path=project/'results/tokenizer/TinyStoriesV2-GPT4-train/vocab.json'
    if not path.exists(): path=project/'tokenizer/vocab.json'
    vocab=json.loads(path.read_text(encoding='utf-8'))
    assert bytes.fromhex(vocab['256'])==b'<|end_of_text|>' and b''.join(bytes.fromhex(vocab[str(i)]) for i in (376,378,375))==b'<|endoftext|>'
    meta['release_valid_sha256']=sha(valid)
    assert meta['release_valid_sha256']==VALID_SHA
    v=np.load(valid,mmap_mode='r')
    meta['release_valid_tokens']=len(v)
    hold_keys={key(x) for x in stories(samples['valid'])}
    train_keys={key(x) for x in stories(samples['train'])}
    orig_keys=hold_keys.copy()
    meta['original_train_val_identical']=len(train_keys&hold_keys)
    tail,dev=[],[]
    n=0
    for i,s in enumerate(stories(v,True)):
        h=key(s)
        n+=1
        if i>=2500 and h not in hold_keys and h not in train_keys and len(s):
            target=dev if i<5000 else tail
            target.extend((s,np.array([256],dtype='<u2')))
        hold_keys.add(h)
    hold_keys.add(key(v[np.flatnonzero(v==376)[-1]+3:]))
    meta['release_valid_complete_segments']=n
    meta['original_valid_found_in_release']=len({key(x) for x in stories(v,True)} & orig_keys)
    meta['hold_keys']=len(hold_keys)
    meta['original_train_release_val_overlap']=len(train_keys&hold_keys)
    for name,lst in [('dev',dev),('test',tail)]:
        arr=np.concatenate(lst)
        meta[name+'_stories']=len(lst)//2
        meta[name+'_tokens']=len(arr)
        f=out/(name+'.npy')
        if f.exists(): assert np.array_equal(np.load(f),arr)
        else: np.save(f,arr)
        meta[name+'_sha256']=sha(f)
    print('Data audit',meta)
    if not train: return
    if prefix:
        with open(train,'rb') as f:
            assert f.read(6)==b'\x93NUMPY'
            f.seek(128)
            a=np.fromfile(f,dtype='<u2',count=prefix)
        assert len(a)==prefix
        meta['prefix_data_sha256']=hashlib.sha256(a).hexdigest()
        name=f'pool{prefix}'
    else:
        meta['release_train_sha256']=sha(train)
        assert meta['release_train_sha256']==TRAIN_SHA
        a=np.load(train,mmap_mode='r')
        name='pool'
    # Write to a flat uint16 stream first, then wrap in an ordinary .npy header.
    meta['release_train_tokens_read']=len(a)
    assert a.dtype==np.dtype('uint16') and a.max()<10000 and not np.any(a==256)
    skip=dups=kept=short=overlap=malformed=0
    seen=set()
    eot=np.uint16(256).tobytes()
    t0=time.time()
    lengths=[]
    raw=out/(name+'.u16')
    with raw.open('wb') as g:
        for i,x in enumerate(stories(a,True)):
            if not len(x):
                short+=1
                continue
            if 376 in x:
                malformed+=1
                continue
            h=key(x)
            if h in hold_keys:
                skip+=1
                if h in orig_keys: overlap+=1
                continue
            if h in seen:
                dups+=1
                continue
            seen.add(h)
            lengths.append(len(x))
            kept+=len(x)+1
            g.write(x)
            g.write(eot)
            if i%500000==0: print('segment',i,'tokens',kept,'elapsed',time.time()-t0)
    print('Heldout matches',skip,'duplicates',dups,'kept',len(seen),kept)
    meta.update({'excluded_val':skip,'excluded_sample_val':overlap,'duplicates':dups,'empty':short,
        'malformed':malformed,'kept_stories':len(seen),'kept_tokens':kept,'p05_p50_p95_max_lengths':np.percentile(lengths,[5,50,95,100]).tolist(),
        'original_train_in_pool':len(seen&train_keys),'partial_trailing_tokens_discarded':len(a)-int(np.flatnonzero(a==376)[-1])-3})
    del lengths,seen
    bio=np.memmap(raw,dtype='<u2',mode='r')
    assert kept==len(bio)
    meta['train_prefix_equal']=bool(np.array_equal(bio[:len(samples['train'])],samples['train']))
    np.save(out/(name+'.npy'),bio)
    del bio
    raw.unlink()
    meta['output_sha256']=sha(out/(name+'.npy'))
    (out/(name+'.json')).write_text(json.dumps(meta,indent=2))
    print(json.dumps(meta,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('project',type=Path)
    p.add_argument('--train',type=Path)
    p.add_argument('--valid',type=Path,default=Path('data/valid.npy'))
    p.add_argument('--out',type=Path,default=Path('data'))
    p.add_argument('--prefix',type=int,default=0,help='For pilot only. Number of raw training tokens before filtering.')
    prepare(**vars(p.parse_args()))
