"""Secondary, non-comparable experiment: train genuine byte-prediction model.
Raw bytes 0..255 with 256 reserved for a one-symbol story boundary. Keeps
identical text, including all validation positions. No change to the BPE data.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np

def main():
    p=argparse.ArgumentParser()
    p.add_argument('project',type=Path)
    p.add_argument('--limit',type=int,default=40000000)
    p.add_argument('--pairs',nargs='+',default=['clean','valid_sample','dev'])
    a=p.parse_args()
    path=a.project/'results/tokenizer/TinyStoriesV2-GPT4-train/vocab.json'
    if not path.exists(): path=a.project/'tokenizer/vocab.json'
    vocab=json.loads(path.read_text(encoding='utf-8'))
    words=[bytes.fromhex(vocab[str(i)]) if i!=256 else b'\x00' for i in range(10000)]
    assert all(words[i]==bytes([i]) for i in range(256))
    lengths=np.array([len(w) for w in words],dtype=np.int16)
    lut=np.full((10000,int(lengths.max())),-1,dtype=np.int16)
    for i,w in enumerate(words):
        lut[i,:len(w)]=np.frombuffer(w,dtype=np.uint8)
    lut[256,0]=256
    stats={}
    for name in a.pairs:
        src=np.load('data/'+name+'.npy',mmap_mode='r')
        if name=='clean' and a.limit:
            src=src[:a.limit]
            src=src[:np.flatnonzero(src==256)[-1]+1]
        count=0
        for i in range(0,len(src),2**20):count+=int(lengths[src[i:i+2**20]].sum())
        dest=Path('data/'+name+'_bytes.npy')
        y=np.lib.format.open_memmap(dest,dtype=np.uint16,mode='w+',shape=(count,))
        j=0
        for i in range(0,len(src),2**18):
            mat=lut[src[i:i+2**18]]
            b=mat[mat>=0]
            y[j:j+len(b)]=b
            j+=len(b)
        assert j==len(y)
        y.flush()
        if name!='clean':
            assert int(lengths[src[0]])==1 or name!='valid_sample'
            dec1=b''.join(words[i] if i!=256 else b'<|end_of_text|>' for i in src)
            dec2=b''.join(words[i] if i!=256 else b'<|end_of_text|>' for i in y)
            assert dec1==dec2
        with dest.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
        stats[name]={'bpe':len(src),'bytes_including_eot':j,'eot':int((src==256).sum()),'sha256':digest,
                     'targets_per_bpe':(j-1)/(len(src)-1)}
        print(name,stats[name])
        del y
    Path('data/byte_data.json').write_text(json.dumps(stats,indent=2))
if __name__=='__main__':main()
