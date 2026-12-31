from pathlib import Path
from statistics import median
for v in ('pre','post'):
 batches=[[list(map(float,r.split(',')))[1:] for r in Path(f'logs/ab-{n}-{v}.csv').read_text().splitlines()[1:]] for n in range(1,7)]
 assert all(len(b)==1000 for b in batches)
 for name,col in zip(('encode','commit','wait','total'),zip(*(r for b in batches for r in b))):
  print(v,name,*[sorted(col)[i-1] for i in (3000,5700,5940)])
 print('encode',*[round(median(r[0] for r in b),2) for b in batches])
