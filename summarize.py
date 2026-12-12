"""Check benchmark completeness and report relative times without assuming any winner."""
import csv
import math
import sys

with open(sys.argv[1]) as f:
    rows=list(csv.DictReader(f))
cases={}
for r in rows:
    t=float(r['median_ms'])
    lo,hi=float(r['p10_ms']),float(r['p90_ms'])
    if not (math.isfinite(hi) and 0<lo<=t<=hi and math.isfinite(float(r['max_abs_error']))):
        raise ValueError(f'Invalid sample: {r}')
    key=tuple(int(r[x]) for x in ('M','N','K'))
    cases.setdefault(key,{})[r['kernel']]=t
if len(rows)!=30 or len(cases)!=6 or any(len(t)!=5 for t in cases.values()):
    raise ValueError('Expected six shapes and five implementations each')
for shape, t in cases.items():
    print(f"{shape}  strided/tiled {t['strided']/t['tiled']:.3f}x  "
          f"coalesced/tiled {t['coalesced']/t['tiled']:.3f}x  "
          f"cuBLAS/tiled {t['cuBLAS_pedantic']/t['tiled']:.3f}x  "
          f"tiled/blocked {t['tiled']/t['blocked']:.3f}x (time ratios)")
