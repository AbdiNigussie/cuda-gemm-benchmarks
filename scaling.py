"""Independent analytical counts for resident GEMMs too large to replay exhaustively."""
import csv
from pathlib import Path

def counts(kind,m,n,k):
    def groups(n):
        return (n+31)//32

    def horizontal(rows,width):
        # Inclusive interval of sector indices. Account for unaligned row starts.
        return sum(((i*width+min(j+32,width)-1)//8-(i*width+j)//8+1)
                   for i in range(rows) for j in range(0,width,32))
    if kind=="strided":
        requests=n*k*groups(m)
        if k>=8:
            a=m*k
        else:
            a=sum(((min(i+32,m)-1)*k+p)//8-(i*k+p)//8+1
                  for i in range(0,m,32) for p in range(k))
        return 2*requests,a*n,requests
    if kind=="coalesced":
        requests=m*k*groups(n)
        return 2*requests,requests,horizontal(k,n)*m
    assert kind in ("tiled","blocked")
    height=8 if kind=="tiled" else 16
    row_tiles=(m+height-1)//height
    return (m*groups(n)*groups(k)+k*groups(n)*row_tiles,
            horizontal(m,k)*groups(n),horizontal(k,n)*row_tiles)


def crosscheck():
    with open("results/model.csv") as f:
        cases=list(csv.DictReader(f))
    assert len(cases)==44
    for row in cases:
        name,shape=row["case"].split("_")
        req,a,b=counts(name,*map(int,shape.split("x")))
        assert (req,a+b)==(int(row["requests"]),int(row["sectors"])),row

def join():
    with open("results/timing.csv") as f:
        rows=list(csv.DictReader(f))
    with Path("results/source_vs_device.csv").open("w",newline="") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(["M","N","K","kernel","model_requests","model_A_sectors",
                         "model_B_sectors","model_total_sectors","measured_median_ms"])
        for row in rows:
            if row["kernel"]=="cuBLAS_pedantic": continue
            shape=[int(row[k]) for k in "MNK"]
            req,a,b=counts(row["kernel"],*shape)
            writer.writerow(shape+[row["kernel"],req,a,b,a+b,row["median_ms"]])

if __name__=="__main__":
    crosscheck()
    if "--timed" in __import__("sys").argv:
        join()
