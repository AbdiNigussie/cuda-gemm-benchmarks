"""Generate source-level warp load vectors, independently count sectors and check RTL replay.

The cases are small on purpose. This enumerates hypothetical load instructions in the
source algorithm, not disassembled instructions, cache lines or measured DRAM traffic.
"""
import csv
import sys
from pathlib import Path

X,Y=32,8
SHAPES=[(32,32,32),(37,65,29),(64,64,64),(1,1,1),(31,31,31),(33,33,33),
        (1,33,65),(33,1,97),(9,17,129),(17,35,71),(3,5,160)]
KINDS=["strided","coalesced","tiled","blocked"]
A_BASE, B_BASE = 0x100000, 0x200000
def accesses(kind,m,n,k):
    def A(i,p):
        return A_BASE + 4*(i*k+p) if i<m and p<k else None
    def B(p,j):
        return B_BASE + 4*(p*n+j) if j<n and p<k else None

    if kind == 'strided':
        for j in range(n):
            for i0 in range(0,m,X):
                for p in range(k):
                    yield [A(i0+x,p) for x in range(X)]
                    yield [B(p,j) if i0+x<m else None for x in range(X)]
    elif kind == 'coalesced':
        for i in range(m):
            for j0 in range(0,n,X):
                for p in range(k):
                    yield [A(i,p) if j0+x<n else None for x in range(X)]
                    yield [B(p,j0+x) for x in range(X)]
    elif kind in ('tiled','blocked'):
        for i0 in range(0,m,Y if kind=='tiled' else 2*Y):
            for j0 in range(0,n,X):
                for p0 in range(0,k,X):
                    for y in range(Y):
                        yield [A(i0+y,p0+x) for x in range(X)]
                        if kind=='blocked':
                            yield [A(i0+y+Y,p0+x) for x in range(X)]
                        for r in range(y,X,Y):
                            yield [B(p0+r,j0+x) for x in range(X)]
    else:
        raise ValueError(kind)

def encode(addrs):
    mask = sum(1<<i for i,a in enumerate(addrs) if a is not None)
    sectors = len({a//32 for a in addrs if a is not None})
    return mask, sectors, ' '.join(str(a or 0) for a in addrs)

def generate():
    Path('results').mkdir(exist_ok=True)
    with open('traces.txt','w') as stream, open('results/model.csv','w',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(['case','requests','sectors','requested_sector_bytes'])
        for m,n,k in SHAPES:
            for kind in KINDS:
                vectors=[]
                total=0
                for addrs in accesses(kind,m,n,k):
                    mask, count, line=encode(addrs)
                    if mask:
                        vectors.append(f'{mask} {line}\n')
                        total+=count
                if m==n==k==32:
                    # Each direct kernel has 32 warps with two loads per reduction step.
                    # Tiled performs 4 blocks x 40 loads, each touching four sectors.
                    assert total=={'strided':33792,'coalesced':5120,'tiled':640,'blocked':384}[kind]
                label=f'{kind}_{m}x{n}x{k}'
                writer.writerow([label,len(vectors),total,total*32])
                stream.write(f'{label} {len(vectors)} {total}\n')
                stream.writelines(vectors)
                print(f'{label:26} {len(vectors):6} requests   {total:7} sectors')

def check(name):
    def read(name):
        with open(f'results/{name}.csv') as f:
            return list(csv.DictReader(f))
    predicted=read('model')
    replay=read(name)
    assert len(predicted)==len(replay)==44==len(SHAPES)*len(KINDS)
    for a,b in zip(predicted,replay):
        assert all(a[k]==b[k] for k in ['case','requests','sectors'])
        if name=='replay': assert int(b['cycles'])==1+int(b['sectors'])
    print(f"PASS: {len(predicted)} load cases matched {name}")

if __name__=='__main__':
    if '--check' in sys.argv: check('replay')
    elif '--host' in sys.argv: check('host')
    else: generate()
