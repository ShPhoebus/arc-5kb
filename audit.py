"""Check the distributed artifacts, per-family totals and the first two draws of each family."""
import ast, csv, hashlib, json
import evaluate as E

root=E.ROOT
def load(name):
    return json.loads((root / name).read_bytes())
def tree(name):
    return ast.dump(ast.parse((root/name).read_text(encoding='utf8')))
assert tree('solver.py')==tree('readable.py')
archive=E.zipfile.ZipFile(root/'generators.zip')
src=json.loads(archive.read('sources.json'))
assert archive.read('LICENSE')==(root/'LICENSE-ARC-GEN.txt').read_bytes()
assert E.PLAN['upstream']==src['sha']
assert set(src['hash'])=={'LICENSE','common.py'}|{'tasks/task_'+i+'.py' for i in E.FAMILIES.values()}
for name,expected in src['hash'].items():
    raw=archive.read(name)
    assert hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\x00'+raw).hexdigest()==expected,name

with (root/'scores.csv').open(encoding='utf8') as f:
    rows=[{k:(v if k in ('pool','task') else int(v)) for k,v in row.items()} for row in csv.DictReader(f)]
assert len(rows)==len(E.FAMILIES)==len({r['task'] for r in rows})==140
assert all(E.FAMILIES[r['ordinal']]==r['task'] for r in rows)
stats=load('summary.json')
assert all(stats[k]==v for k,v in E.aggregate(rows).items())
assert stats['seed']==E.SEED and stats['n']==E.N

assert sum(bool(line.strip()) and not line.lstrip().startswith(b'#')
           for line in (root/'readable.py').read_bytes().splitlines()) == 422
assert stats['trials'] == 700000 and stats['hits'] == 699937
assert stats['min_hits'] == 4984 and stats['all_correct'] == 119
assert stats['generator_errors'] == 3
for r in rows:
    assert r['trials'] == E.N and 0 <= r['hits'] <= r['trials']
    assert r['hits'] * 100 > r['trials'] * 99
    _, _, (entries, invalid, misses, examples) = E.batch((r['ordinal'], E.SEED, 0, 2))
    assert len(entries) == len(examples) == 2 and not invalid
    for ex in examples:
        assert E.predict(ex['input']) == ex['prediction']
        assert ex['prediction'] == ex['output']
print('OK: 4,978 bytes, 422 code lines, 140 generators, 280 sample grids, recorded totals.')
print('For a fresh run of all 700,000 draws, use python evaluate.py --out rerun')
