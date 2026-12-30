"""Evaluate the frozen program with only the input grid exposed to solve()."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import Counter, defaultdict
import argparse, csv, hashlib, importlib, json, os, random, runpy, sys, zipfile
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'generators.zip'))
PLAN = json.loads((ROOT / 'frozen.json').read_text())
FAMILIES = {row['ordinal']:row['task'] for row in PLAN['families']}
SEED = int((ROOT / 'seed.txt').read_text())
N = PLAN['samples_per_family']

for name, spec in PLAN['solvers'].items():
    raw = (ROOT / name).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == spec['sha256'] and len(raw) == spec['bytes']
with zipfile.ZipFile(ROOT / 'solver.pyz') as z:
    assert z.namelist() == ['__main__.py']
    assert z.read('__main__.py') == (ROOT / 'solver.py').read_bytes()
solve = runpy.run_path(str(ROOT / 'solver.pyz'), run_name='policy')['solve']

def grid_key(g):
    return bytes([len(g),len(g[0])]) + bytes(v for row in g for v in row)

def predict(g):
    try:
        return np.asarray(solve([row[:] for row in g])).tolist()
    except Exception:
        return None

def batch(job):
    t, seed, part, count = job
    mod = importlib.import_module('tasks.task_' + FAMILIES[t])
    if part == -1:
        reference = mod.validate()
        public, dev = [], set()
        for split in ('train', 'test'):
            for item in reference[split]:
                g = item['input']
                dev.add(grid_key(g))
                public.append(predict(g) == item['output'])
        # Conservative development reference. The grading draws use another seed.
        for start, draws in [(490005+t,75),(1000000+t,2500)]:
            random.seed(start)
            for _ in range(draws):
                try:
                    dev.add(grid_key(mod.generate()['input']))
                except Exception:
                    continue
        return t, part, (dev,public)
    start = seed*10000000 + t*10000 + part
    random.seed(start)
    rows, invalid, misses, examples = [], Counter(), [], []
    for j in range(count):
        try:
            item = mod.generate()
        except Exception as exc:
            invalid[type(exc).__name__] += 1
            rows.append((None,False))
            continue
        x, y = item['input'], item['output']
        pred = predict(x)
        ok = pred == y
        if not ok:
            misses.append(dict(block=part,index=j,input=x,output=y,prediction=pred))
        if part == 0 and j < 2:
            examples.append(dict(input=x,output=y,prediction=pred))
        rows.append((grid_key(x),ok))
    return t, part, (rows,invalid,misses,examples)

def merge(t,parts):
    dev,public = parts.pop(-1)
    rows, invalid, misses, examples = [], Counter(), [], []
    for i in sorted(parts):
        r,err,mis,ex = parts[i]
        rows.extend(r)
        invalid.update(err)
        misses.extend(mis)
        examples.extend(ex)
    unique = {}
    for k,ok in rows:
        if k is not None:
            unique.setdefault(k,ok)
    fresh = [ok for k,ok in unique.items() if k not in dev]
    score = dict(task=FAMILIES[t], ordinal=t, pool='ARC-AGI-1' if t<=400 else 'ARC-AGI-2 addition',
                 hits=sum(ok for _,ok in rows), trials=len(rows), generator_errors=sum(invalid.values()),
                 distinct_hits=sum(unique.values()), distinct=len(unique), fresh_hits=sum(fresh),fresh=len(fresh),
                 public_hits=sum(public), public=len(public))
    return score, examples, dict(misses=misses,generator_errors=invalid)

def aggregate(rows):
    sums = {k:sum(r[k] for r in rows) for k in list(rows[0])[3:]}
    return dict(families=len(rows), above_99=sum(r['hits']*100>99*r['trials'] for r in rows),
                all_correct=sum(r['hits']==r['trials'] for r in rows),
                min_hits=min(r['hits'] for r in rows), **sums)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=int,default=SEED)
    parser.add_argument('--n',type=int,default=N)
    parser.add_argument('--workers',type=int,default=min(6,os.cpu_count() or 1))
    parser.add_argument('--out',default='rerun')
    args=parser.parse_args()
    assert 0<args.n<=1000000
    out=Path(args.out)
    out.mkdir(exist_ok=True,parents=True)
    parts,remaining=defaultdict(dict),Counter()
    jobs,results,samples,failures=[],[],{},{}
    for t in sorted(FAMILIES,key=lambda t:(t not in [38,125,303,400,70,161,620],t)):
        size=1000 if t in (38,125) else args.n
        jobs.append((t,args.seed,-1,0))
        for p,k in enumerate(range(0,args.n,size)):
            jobs.append((t,args.seed,p,min(args.n-k,size)))
    for t,_,_,_ in jobs:
        remaining[t]+=1
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for fut in as_completed([pool.submit(batch,j) for j in jobs]):
            t,p,vals=fut.result()
            parts[t][p]=vals
            remaining[t]-=1
            if remaining[t]:
                continue
            score,examples,errors=merge(t,parts.pop(t))
            results.append(score)
            samples[FAMILIES[t]]=examples
            if errors['misses'] or errors['generator_errors']:
                failures[FAMILIES[t]]=errors
            if len(samples)%20==0:
                print(len(samples),'of',len(FAMILIES),flush=True)
    results.sort(key=lambda r:r['ordinal'])
    with (out/'scores.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    stats=aggregate(results)
    stats.update(seed=args.seed,n=args.n,python=sys.version.split()[0],numpy=np.__version__)
    print(json.dumps(stats,indent=2))
    for key,value in [('summary',stats),('examples',samples),('errors',failures)]:
        (out/(key+'.json')).write_bytes(json.dumps(value,indent=2 if key=='summary' else None,sort_keys=True).encode())

if __name__=='__main__':
    main()
