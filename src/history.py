"""Join the historical random-batch SwanLab logs with deterministic re-evaluations."""
from pathlib import Path
import json,sys,csv,math,re
import numpy as np

def get_metrics(folder):
    for file in Path(folder).glob('*.log'):
        for line in file.read_text(encoding='utf-8').splitlines():
            if line.strip():
                record=json.loads(line)
                yield record['index'],record['data']

def main(project):
    rows=list(csv.DictReader(open('analysis/baseline.csv',encoding='utf-8')))
    names={r['name'] for r in rows}
    found={}
    for run in (project/'swanlog').glob('run-*'):
        if not (run/'files/swanlab-metadata.json').is_file(): continue
        meta=json.loads((run/'files/swanlab-metadata.json').read_text(encoding='utf-8'))
        command=meta['runtime']['command']
        name=re.search(r'--run_name\s+([^\s]+)',command)
        if name is None or name[1] not in names: continue
        logs=run/'logs'
        vals=dict(get_metrics(logs/'4'))
        train=dict(get_metrics(logs/'1'))
        if not vals: continue
        table=[{'step':i,'train':train.get(i),'val':vals[i]} for i in sorted(vals)]
        found[name[1]]={'rows':table,'command':command}
    summary={}
    for name,s in sorted(found.items()):
        vals={r['step']:r['val'] for r in s['rows']}
        full={int(r['step']):float(r['val64']) for r in rows if r['name']==name}
        steps=sorted(full.keys()&vals.keys())
        if not steps: continue
        err=np.array([vals[i]-full[i] for i in steps])
        best=min(vals,key=vals.get)
        bestfull=min(full,key=full.get)
        summary[name]=dict(batch_min=vals[best],batch_min_step=best,min_full=full[bestfull],min_full_step=bestfull,
            batch_at_best=vals[bestfull],end_batch=vals[steps[-1]],end_full=full[steps[-1]],n_checkpoints=len(steps),
            mae=float(abs(err).mean()),max_absolute=float(abs(err).max()))
        print(name,summary[name])
    Path('analysis/history.json').write_text(json.dumps(found,indent=2))
    Path('analysis/history_summary.json').write_text(json.dumps(summary,indent=2))

if __name__=='__main__':main(Path(sys.argv[1]))
